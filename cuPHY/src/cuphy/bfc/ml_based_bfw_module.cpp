/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "bfw_module.hpp"

#include "cuphy.hpp"
#include "tensor_desc.hpp"
#include "ml_bfw/ml_bfw_runtime.h"
#include "ml_bfw_group_rank.h"
#include "ml_bfw_graph_selection.h"

#include <dlfcn.h>
#if defined(__linux__)
#include "ml_library_path.hpp"
#endif

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

/**
 * The two topologies that get a FUSED fast-path graph by default.
 *
 * Not a general rule but a deployment fact: these are the two shapes the cells
 * this module was tuned for actually run, and they are the two whose latency a
 * canvas would spend. Everything else rides a canvas, which is slower per slot
 * and infinitely more general, and a deployment that finds a third shape hot can
 * buy it a fused graph through `graph_points` without touching this.
 */
constexpr uint16_t kFastUes = 8;
constexpr uint16_t kFastRank = 2;
constexpr uint16_t kWideUes = 16;
constexpr uint16_t kWideRank = 2;

template <typename Function>
Function loadSymbol(void* library, const char* name)
{
    static_assert(sizeof(Function) == sizeof(void*));
    dlerror();
    void* symbol = dlsym(library, name);
    const char* error = dlerror();
    if(error != nullptr || symbol == nullptr)
    {
        throw std::runtime_error(std::string("missing ML-based BFW runtime symbol ") + name);
    }
    Function function{};
    std::memcpy(&function, &symbol, sizeof(function));
    return function;
}

class MlBasedBfwModule final : public IMlBfwModule
{
public:
    MlBasedBfwModule(const cuphyMlBfwConfig_t& config,
                        uint16_t maxGroups,
                        uint16_t maxTotalLayers,
                        uint8_t normalizationSelector,
                        uint8_t compressionBitwidth,
                        float beta,
                        CUstream creationStream)
        : graphMode_(config.executionMode == CUPHY_ML_BFW_EXECUTION_GRAPH),
          capacity_(config.batchCapacity),
          normalizationSelector_(normalizationSelector), compressionBitwidth_(compressionBitwidth),
          beta_(beta), groups_(maxGroups), layers_(maxTotalLayers), ranks_(maxGroups)
    {
        try
        {
            if(config.modelLibrary == nullptr || config.modelLibrary[0] == '\0'
               || capacity_ == 0 || creationStream == nullptr
               || creationStream == CU_STREAM_LEGACY || creationStream == CU_STREAM_PER_THREAD)
            {
                throw std::invalid_argument("invalid ML-based BFW creation configuration");
            }
            if(cuCtxGetCurrent(&ownerContext_) != CUDA_SUCCESS || ownerContext_ == nullptr)
            {
                throw std::runtime_error("ML-based BFW creation requires a current CUDA context");
            }
            library_ = dlopen(config.modelLibrary, RTLD_NOW | RTLD_LOCAL);
            if(library_ == nullptr)
            {
                const char* detail = dlerror();
                throw std::runtime_error(std::string("failed to load ML-based BFW library '")
                                         + config.modelLibrary + "': "
                                         + (detail ? detail : "unknown dynamic-loader error"));
            }

            // Query only during creation. Copy loader-owned text while the
            // handle is open; diagnostics must not turn a successful load into
            // a failure when the platform cannot provide the object's path.
            std::string loadedLibrary{config.modelLibrary};
#if defined(__linux__)
            loadedLibrary = cuphy::detail::loadedLibraryPath(
                library_, config.modelLibrary, dlinfo, dlerror,
                [&config](const char* const detail) {
                    NVLOGW_FMT(NVLOG_BFW,
                               "ML-based BFW library path query failed: configured_library='{}', error={}",
                               config.modelLibrary, detail);
                });
#endif

            create_ = loadSymbol<CreateFn>(library_, "mlBfwCreate");
            configure_ = loadSymbol<ConfigureFn>(library_, "mlBfwConfigure");
            load_ = loadSymbol<LoadFn>(library_, "mlBfwLoad");
            getInfo_ = loadSymbol<GetInfoFn>(library_, "mlBfwGetModelInfo");
            getTopologies_ = loadSymbol<GetTopologiesFn>(library_, "mlBfwGetTopologies");
            [[maybe_unused]] const GetBuffersFn validationBuffersFn =
                loadSymbol<GetBuffersFn>(library_, "mlBfwGetBuffers");
            bind_ = loadSymbol<BindFn>(library_, "mlBfwBind");
            run_ = loadSymbol<RunFn>(library_, "mlBfwRun");
            getError_ = loadSymbol<GetErrorFn>(library_, "mlBfwGetLastError");
            destroy_ = loadSymbol<DestroyFn>(library_, "mlBfwDestroy");

            if(create_(&handle_) != ML_BFW_STATUS_SUCCESS || handle_ == nullptr)
                throw std::runtime_error("failed to create ML-based BFW runtime");
            // 0/0 asks the library for its own default point, which is what a
            // deployment that never set these gets and is the pre-v4 behaviour.
            const mlBfwStaticConfig runtimeConfig{
                .struct_size = sizeof(mlBfwStaticConfig),
                .max_samples_capacity = capacity_,
                .n_ues = config.nBfUes,
                .rank = config.rank};
            require(configure_(handle_, &runtimeConfig), "configure");
            require(load_(handle_), "load");

            mlBfwModelInfo info{};
            require(getInfo_(handle_, &info), "metadata query");
            // The max_* fields are the library's CAPACITY and still have to match
            // the header this module was compiled against -- they fix the layout
            // of the structs crossing the dlopen boundary. What they no longer
            // determine is the geometry a group must have; that comes back in
            // info.streams / n_ues / rank and is what supports() screens on.
            if(info.abi_version != ML_BFW_MODEL_CONTRACT_VERSION
               || info.implementation != ML_BFW_IMPLEMENTATION_ID
               || info.max_streams != ML_BFW_MODEL_MAX_STREAMS
               || info.n_gnb_ant != ML_BFW_MODEL_GNB_ANT
               || info.layers_per_ue != ML_BFW_MODEL_MAX_RANK
               || info.max_ues != ML_BFW_MODEL_MAX_UES
               || info.io_data_type != ML_BFW_MODEL_IO_DATA_TYPE
               || info.batch_capacity != capacity_)
            {
                throw std::runtime_error("incompatible ML-based BFW model metadata");
            }
            if(info.rank == 0 || info.n_ues == 0
               || info.streams != info.n_ues * info.rank)
            {
                throw std::runtime_error("ML-based BFW model reported an inconsistent "
                                         "operating point");
            }
            point_ = info;

            // The routable set, in two calls: how many, then the list. Queried
            // here rather than per slot because it cannot change after
            // configure(), and supports() runs per group on the critical path.
            {
                uint32_t count = 0;
                require(getTopologies_(handle_, nullptr, 0, &count), "topology count");
                if(count == 0)
                    throw std::runtime_error("ML-based BFW model reported no topologies");
                topologies_.resize(count);
                require(getTopologies_(handle_, topologies_.data(), count, &count),
                        "topology query");
                topologies_.resize(count);
                // The configured point has to be among them, or graph mode would
                // capture a shape the library does not claim to route and
                // supports() would screen every group against a phantom.
                const bool hasDefault =
                    std::any_of(topologies_.begin(), topologies_.end(),
                                [&info](const mlBfwTopology& topology) {
                                    return topology.n_ues == info.n_ues
                                        && topology.rank == info.rank;
                                });
                if(!hasDefault)
                    throw std::runtime_error("ML-based BFW model omits its own configured "
                                             "point from the topologies it reports");
            }

            // Preload and warm all kernels/buffers before the critical phase. The empty
            // binding exercises the exact fixed-capacity production topology safely.
            bindEmpty(0, 0, false);
            require(run_(handle_, creationStream, capacity_), "warm-up");
            if(cuStreamSynchronize(creationStream) != CUDA_SUCCESS
               || cuCtxSynchronize() != CUDA_SUCCESS)
                throw std::runtime_error("ML-based BFW warm-up synchronization failed");

            if(graphMode_) captureGraphs(config, info, creationStream);

            // These are model capacities and creation-time settings, not the
            // scheduled UE/rank counts. Captured graphs can serve multiple topologies.
            NVLOGC_FMT(NVLOG_BFW,
                       "ML-based BFW initialized: library='{}', loaded_library='{}', execution_mode={}, "
                       "batch_capacity={}, model_max_streams={}, model_gNB_antennas={}, "
                       "model_max_ues={}, model_max_rank_per_ue={}, "
                       "runtime_initial_topology={}UEsx{}L, advertised_topologies={}, captured_graphs={}",
                       config.modelLibrary, loadedLibrary, graphMode_ ? "graph" : "stream", capacity_,
                       info.max_streams, info.n_gnb_ant, info.max_ues, info.layers_per_ue,
                       info.n_ues, info.rank,
                       topologies_.size(), graphs_.size());
        }
        catch(...)
        {
            cleanup();
            throw;
        }
    }

    ~MlBasedBfwModule() override { cleanup(); }

    [[nodiscard]] cuphy::bfw::RzfFallbackReason
    canServe(const BfwModuleSetup& parameters) const noexcept override
    {
        using Reason = cuphy::bfw::RzfFallbackReason;
        if((parameters.group_count != 0 && parameters.groups == nullptr)
           || parameters.channel_estimates == nullptr || parameters.channel_estimate_count == 0
           || parameters.output_buffers == nullptr || parameters.group_count > groups_.size())
        {
            return Reason::invalidInput;
        }

        // These storage bounds come from the shared static BFW configuration;
        // exceeding them is not an ML-only batch limit that rZF can recover.
        uint32_t layers = 0;
        for(uint16_t index = 0; index < parameters.group_count; ++index)
        {
            const auto& group = parameters.groups[index];
            if(group.pBfLayerPrm == nullptr || group.nPrbGrp == 0
               || group.nBfLayers == 0
               || group.coefBufIdx >= parameters.group_count
               || parameters.output_buffers[group.coefBufIdx] == nullptr)
            {
                return Reason::invalidInput;
            }
            layers += group.nBfLayers;
            if(layers > layers_.size())
            {
                return Reason::invalidInput;
            }
        }

        // Validate every referenced tensor before returning an ML-only limit.
        // rZF also requires complex-FP16 input and a valid SRS origin, so a
        // malformed later group must not be hidden by an earlier fallback.
        for(uint16_t index = 0; index < parameters.group_count; ++index)
        {
            const auto& group = parameters.groups[index];
            for(uint32_t layerIndex = 0; layerIndex < group.nBfLayers; ++layerIndex)
            {
                const auto& layer = group.pBfLayerPrm[layerIndex];
                if(layer.chEstInfoBufIdx >= parameters.channel_estimate_count)
                {
                    return Reason::invalidInput;
                }
                const auto& channel = parameters.channel_estimates[layer.chEstInfoBufIdx];
                if(channel.tChEstBuffer.desc == nullptr || channel.tChEstBuffer.pAddr == nullptr)
                {
                    return Reason::invalidInput;
                }
                const auto& descriptor = static_cast<const tensor_desc&>(*channel.tChEstBuffer.desc);
                if(descriptor.type() != CUPHY_C_16F
                   || cuphy::bfw::classifySrsPrgMapping(group, channel) == Reason::invalidInput)
                {
                    return Reason::invalidInput;
                }
            }
        }

        uint32_t entries = 0;
        for(uint16_t index = 0; index < parameters.group_count; ++index)
        {
            const auto& group = parameters.groups[index];
            for(uint32_t layerIndex = 0; layerIndex < group.nBfLayers; ++layerIndex)
            {
                const auto& channel = parameters.channel_estimates[group.pBfLayerPrm[layerIndex].chEstInfoBufIdx];
                const auto reason = cuphy::bfw::classifySrsPrgMapping(group, channel);
                if(reason != Reason::none)
                {
                    return logCapabilityRejection(reason, &group, index, entries + group.nPrbGrp);
                }
            }
            if(group.nBfUes > ML_BFW_MODEL_MAX_UES)
            {
                return logCapabilityRejection(Reason::tooManyUes, &group, index, entries + group.nPrbGrp);
            }
            // Legacy rZF uses the layer descriptors, not nBfUes. Missing UE
            // metadata therefore makes the ML topology unsupported, not invalid.
            if(!supports(group))
            {
                return logCapabilityRejection(Reason::topologyNotSupported, &group, index, entries + group.nPrbGrp);
            }
            if(group.nPrbGrp > capacity_ - entries)
            {
                return logCapabilityRejection(Reason::batchCapacityExceeded, &group, index, entries + group.nPrbGrp);
            }
            entries += group.nPrbGrp;
        }
        if(graphMode_ && parameters.group_count != 0
           && graphForSlot(parameters.group_count, parameters.groups) == nullptr)
        {
            return logCapabilityRejection(Reason::topologyNotSupported, nullptr, -1, entries);
        }
        return Reason::none;
    }

    cuphyStatus_t setup(const BfwModuleSetup& parameters) noexcept override
    {
        activeEntries_ = 0;
        error_[0] = '\0';
        if((parameters.group_count != 0 && parameters.groups == nullptr)
           || parameters.channel_estimates == nullptr || parameters.channel_estimate_count == 0
           || parameters.output_buffers == nullptr
           || parameters.group_count > groups_.size())
        {
            NVLOGE_FMT(NVLOG_BFW, AERIAL_CUPHY_EVENT,
                       "ML-based BFW setup rejected: groups={} max_groups={} groups_present={} "
                       "channel_estimates_present={} channel_count={} outputs_present={}",
                       parameters.group_count, groups_.size(), parameters.groups != nullptr,
                       parameters.channel_estimates != nullptr, parameters.channel_estimate_count,
                       parameters.output_buffers != nullptr);
            return fail("invalid ML-based BFW setup arguments", CUPHY_STATUS_INVALID_ARGUMENT);
        }

        uint32_t requestedEntries = 0;
        uint32_t requestedLayers = 0;
        for(uint16_t groupIndex = 0; groupIndex < parameters.group_count; ++groupIndex)
        {
            const auto& group = parameters.groups[groupIndex];
            if(!supports(group)
               || group.coefBufIdx >= parameters.group_count
               || parameters.output_buffers[group.coefBufIdx] == nullptr
               || group.nPrbGrp > capacity_ - requestedEntries
               || group.nBfLayers > layers_.size() - requestedLayers)
            {
                NVLOGE_FMT(NVLOG_BFW, AERIAL_CUPHY_EVENT,
                           "ML-based BFW setup rejected: group={} ues={} layers={} antennas={} srs_antennas={} "
                           "coef_buffer_index={} output_count={} requested_entries={} capacity={} requested_layers={} layer_capacity={}",
                           groupIndex, static_cast<unsigned>(group.nBfUes), static_cast<unsigned>(group.nBfLayers),
                           static_cast<unsigned>(group.nRxAnt), static_cast<unsigned>(group.nRxAntSrs),
                           static_cast<unsigned>(group.coefBufIdx), parameters.group_count,
                           requestedEntries + group.nPrbGrp, capacity_, requestedLayers + group.nBfLayers, layers_.size());
                return fail("unsupported, incomplete, or overflowing ML-based BFW input",
                            CUPHY_STATUS_INVALID_ARGUMENT);
            }
            requestedEntries += group.nPrbGrp;
            requestedLayers += group.nBfLayers;
        }

        uint32_t layerOffset = 0;
        for(uint16_t groupIndex = 0; groupIndex < parameters.group_count; ++groupIndex)
        {
            const auto& sourceGroup = parameters.groups[groupIndex];
            mlBfwGroupInput& group = groups_[groupIndex];
            group = mlBfwGroupInput{};
            group.layers = &layers_[layerOffset];
            group.ue_snr_db = sourceGroup.pUeSnrDb;
            group.bfw_comp_coef = parameters.output_buffers[sourceGroup.coefBufIdx];
            group.streams = sourceGroup.nBfLayers;
            group.n_ues = sourceGroup.nBfUes;
            // The rank is what makes the group's topology unambiguous, and it is
            // required since v5: 16 layers is 16x1 or 8x2, and those run
            // different config points, different buffer strides and a different
            // physics instantiation.
            //
            // A group whose UEs do not all carry the same number of layers cannot
            // say that in one number, so it hands over the per-UE array instead
            // and the library lays every UE out in a block as wide as the widest
            // of them. The array is only passed when the ranks actually differ,
            // so a uniform group goes down the path it always did.
            //
            // supports() has already run this same derivation and rejected the
            // group if it failed, so `widest` is positive here.
            std::array<uint8_t, ML_BFW_MODEL_MAX_UES>& ranks = ranks_[groupIndex];
            const int widest = cuphy::mlbf::deriveGroupRanks(sourceGroup, ranks);
            bool uniform = true;
            for(uint32_t ue = 0; ue < sourceGroup.nBfUes; ++ue)
                uniform = uniform && ranks[ue] == ranks[0];
            group.rank = static_cast<uint16_t>(widest);
            group.ue_ranks = uniform ? nullptr : ranks.data();
            group.n_prb_groups = sourceGroup.nPrbGrp;
            group.start_prb = sourceGroup.startPrb;
            group.beam_id_offset = sourceGroup.beamIdOffset;

            for(uint32_t layerIndex = 0; layerIndex < sourceGroup.nBfLayers; ++layerIndex)
            {
                const auto& sourceLayer = sourceGroup.pBfLayerPrm[layerIndex];
                if(sourceLayer.chEstInfoBufIdx >= parameters.channel_estimate_count)
                {
                    return fail("ML-based BFW channel-estimate index is out of range",
                                CUPHY_STATUS_INVALID_ARGUMENT);
                }
                const auto& channel = parameters.channel_estimates[sourceLayer.chEstInfoBufIdx];
                mlBfwSrsLayerInput& layer = layers_[layerOffset + layerIndex];
                layer = mlBfwSrsLayerInput{};
                if(channel.tChEstBuffer.desc == nullptr || channel.tChEstBuffer.pAddr == nullptr)
                    return fail("ML-based BFW received a null SRS tensor", CUPHY_STATUS_INVALID_ARGUMENT);
                const auto& descriptor = static_cast<const tensor_desc&>(*channel.tChEstBuffer.desc);
                if(descriptor.type() != CUPHY_C_16F)
                {
                    NVLOGE_FMT(NVLOG_BFW, AERIAL_CUPHY_EVENT,
                               "ML-based BFW SRS datatype rejected: group={} layer={} actual={} expected={}",
                               groupIndex, layerIndex, static_cast<int>(descriptor.type()), static_cast<int>(CUPHY_C_16F));
                    return fail("ML-based BFW requires complex-FP16 SRS input", CUPHY_STATUS_INVALID_ARGUMENT);
                }
                layer.channel = channel.tChEstBuffer.pAddr;
                for(uint32_t dim = 0; dim < 3; ++dim)
                    layer.strides[dim] = static_cast<int32_t>(descriptor.layout().strides[dim]);
                layer.element_size_bytes = ML_BFW_SRS_COMPLEX_FP16_BYTES;
                layer.ue_layer_index = sourceLayer.ueLayerIndex;
                layer.channel_start_prb_group = channel.startPrbGrp;
                layer.start_valid_prg = channel.startValidPrg;
                layer.n_valid_prg = channel.nValidPrg;
#ifdef CUPHY_ENABLE_FLEXIBLE_BFW_PRB_GRPS
                if(cuphy::bfw::classifySrsPrgMapping(sourceGroup, channel)
                   != cuphy::bfw::RzfFallbackReason::none)
                {
                    NVLOGE_FMT(NVLOG_BFW, AERIAL_CUPHY_EVENT,
                               "ML-based BFW PRG mapping rejected: group={} layer={} bfw_prg_size={} srs_prg_size={} "
                               "bfw_start_prb={} srs_start_prg={}",
                               groupIndex, layerIndex, static_cast<unsigned>(sourceGroup.bfwPrbGrpSize),
                               static_cast<unsigned>(channel.srsPrbGrpSize), static_cast<unsigned>(sourceGroup.startPrb),
                               static_cast<unsigned>(channel.startPrbGrp));
                    return fail("invalid flexible PRG mapping for ML-based BFW", CUPHY_STATUS_INVALID_ARGUMENT);
                }
                layer.prb_group_stride = sourceGroup.bfwPrbGrpSize / channel.srsPrbGrpSize;
                layer.start_prb_group_offset = sourceGroup.startPrb / channel.srsPrbGrpSize
                    + layer.prb_group_stride / 2 - channel.startPrbGrp;
#else
                if(cuphy::bfw::classifySrsPrgMapping(sourceGroup, channel)
                   != cuphy::bfw::RzfFallbackReason::none)
                {
                    NVLOGE_FMT(NVLOG_BFW, AERIAL_CUPHY_EVENT,
                               "ML-based BFW PRG mapping rejected: group={} layer={} srs_start_prg={} bfw_start_prg={}",
                               groupIndex, layerIndex, static_cast<unsigned>(channel.startPrbGrp),
                               static_cast<unsigned>(sourceGroup.startPrbGrp));
                    return fail("invalid PRG mapping for ML-based BFW", CUPHY_STATUS_INVALID_ARGUMENT);
                }
                layer.prb_group_stride = 1;
                layer.start_prb_group_offset = sourceGroup.startPrbGrp - channel.startPrbGrp;
#endif
            }
            layerOffset += sourceGroup.nBfLayers;
        }

        // Graph mode: pick the graph this slot will be replayed on, and name it in
        // the binding so the library lays the slot out to match.
        //
        // TWO KINDS OF GRAPH, tried in this order:
        //
        //   a FUSED graph, when every group of the slot agrees on one topology and
        //     that topology has one. This is the fast path and it is why the order
        //     is this way round: an 8x2 slot keeps the fused body and the per-width
        //     pack, which is the latency the deployment was tuned for.
        //
        //   a CANVAS graph otherwise, which absorbs any mix: the slot's groups are
        //     re-laid as one region of uniform blocks, the narrow ones zero-padded,
        //     and the body runs its masked variant reading each sample's own UE and
        //     stream counts out of the descriptor array. Slower per slot, and the
        //     reason a slot of one hot topology does not take this road.
        //
        // canServe() sends a slot fitting neither to rZF before setup. This
        // includes the N*W > 32 corner: the widest group's UE count times the
        // widest block width above
        // the layout slots a bucket has, which no canvas this build can capture
        // will hold.
        //
        // The choice goes INTO the binding -- the point and the form both -- so the
        // library refuses the slot if its own routing lands anywhere else. That
        // closes the one way this could go wrong quietly: the module picking a
        // graph from its reading of the groups while the library solved them as
        // something else, which would report success over the wrong weights.
        activeGraph_ = nullptr;
        const PointGraph* slotGraph = nullptr;
        if(graphMode_)
        {
            slotGraph = graphForSlot(parameters.group_count, parameters.groups);
            if(slotGraph == nullptr)
            {
                return fail("no ML-based BFW graph holds this slot",
                            CUPHY_STATUS_INVALID_ARGUMENT);
            }
            activeGraph_ = slotGraph->exec;
        }

        const mlBfwBinding binding{
            .struct_size = sizeof(mlBfwBinding),
            .groups = groups_.data(),
            .group_count = parameters.group_count,
            .normalization_selector = normalizationSelector_,
            .compression_bitwidth = compressionBitwidth_,
            .expect_n_ues = static_cast<uint8_t>(slotGraph ? slotGraph->nBfUes : 0),
            .expect_rank = static_cast<uint8_t>(slotGraph ? slotGraph->rank : 0),
            .beta = beta_,
            .expect_collapsed = static_cast<uint8_t>(slotGraph && slotGraph->canvas ? 1 : 0)};
        uint32_t runtimeEntries = 0;
        const auto status = bind_(handle_, &binding, &runtimeEntries);
        if(status != ML_BFW_STATUS_SUCCESS)
        {
            return failRuntime("bind", status);
        }
        if(runtimeEntries != requestedEntries)
        {
            NVLOGE_FMT(NVLOG_BFW, AERIAL_CUPHY_EVENT,
                       "ML-based BFW binding count mismatch: actual={} expected={} capacity={}",
                       runtimeEntries, requestedEntries, capacity_);
            return fail("ML-based BFW binding entry-count mismatch", CUPHY_STATUS_INTERNAL_ERROR);
        }
        activeEntries_ = requestedEntries;
        return CUPHY_STATUS_SUCCESS;
    }

    cuphyStatus_t enqueue(CUstream stream) noexcept override
    {
        if(activeEntries_ == 0) return CUPHY_STATUS_SUCCESS;
        if(stream == nullptr || stream == CU_STREAM_LEGACY || stream == CU_STREAM_PER_THREAD)
            return fail("ML-based BFW requires an explicit stream", CUPHY_STATUS_INVALID_ARGUMENT);
        if(graphMode_)
        {
            // The graph setup() chose for this slot's topology, not one the
            // instance owns: a multi-point instance has one per point.
            if(activeGraph_ == nullptr)
                return fail("ML-based BFW enqueue without a bound graph",
                            CUPHY_STATUS_INVALID_ARGUMENT);
            const CUresult launchStatus = cuGraphLaunch(activeGraph_, stream);
            if(launchStatus != CUDA_SUCCESS)
            {
                NVLOGE_FMT(NVLOG_BFW, AERIAL_CUPHY_EVENT,
                           "ML-based BFW graph launch failed: cuda_status={} active_entries={} capacity={} stream={}",
                           static_cast<int>(launchStatus), activeEntries_, capacity_, reinterpret_cast<void*>(stream));
                return fail("ML-based BFW graph launch failed", CUPHY_STATUS_INTERNAL_ERROR);
            }
        }
        else
        {
            const auto status = run_(handle_, stream, activeEntries_);
            if(status != ML_BFW_STATUS_SUCCESS) return failRuntime("run", status);
        }
        return CUPHY_STATUS_SUCCESS;
    }

    uint32_t activeEntries() const noexcept override { return activeEntries_; }
    const char* name() const noexcept override { return "ML-based"; }
    const char* lastError() const noexcept override { return error_.data(); }

private:
    /** Log each capability rejection reason once per instance. */
    [[nodiscard]] cuphy::bfw::RzfFallbackReason logCapabilityRejection(
        const cuphy::bfw::RzfFallbackReason reason, const cuphyBfwUeGrpPrm_t* group,
        const int index, const uint32_t requestedEntries) const noexcept
    {
        auto& count = rejectionCounts_[static_cast<std::size_t>(reason)];
        if(count != std::numeric_limits<uint64_t>::max())
        {
            ++count;
        }
        if(count == 1)
        {
            if(group == nullptr)
            {
                NVLOGW_FMT(NVLOG_BFW,
                           "ML-based BFW slot graph unavailable: requested_entries={} capacity={} graph_count={} reason_count={}",
                           requestedEntries, capacity_, graphs_.size(), count);
            }
            else
            {
                std::array<uint8_t, ML_BFW_MODEL_MAX_UES> ranks{};
                const int widest = cuphy::mlbf::deriveGroupRanks(*group, ranks);
                NVLOGW_FMT(NVLOG_BFW,
                           "ML-based BFW capability rejected: reason={} group={} ues={} max_ues={} layers={} widest_rank={} max_rank={} "
                           "antennas={} srs_antennas={} expected_antennas={} prgs={} snr_buffer_present={} requested_entries={} capacity={} "
                           "graph_mode={} graph_count={} reason_count={}",
                           cuphy::bfw::fallbackReasonName(reason), index,
                           static_cast<unsigned>(group->nBfUes), ML_BFW_MODEL_MAX_UES,
                           static_cast<unsigned>(group->nBfLayers), widest, ML_BFW_MODEL_MAX_RANK,
                           static_cast<unsigned>(group->nRxAnt), static_cast<unsigned>(group->nRxAntSrs), ML_BFW_MODEL_GNB_ANT,
                           static_cast<unsigned>(group->nPrbGrp), group->pUeSnrDb != nullptr,
                           requestedEntries, capacity_, graphMode_, graphs_.size(), count);
            }
        }
        return reason;
    }

    using CreateFn = decltype(&mlBfwCreate);
    using ConfigureFn = decltype(&mlBfwConfigure);
    using LoadFn = decltype(&mlBfwLoad);
    using GetInfoFn = decltype(&mlBfwGetModelInfo);
    using GetTopologiesFn = decltype(&mlBfwGetTopologies);
    using GetBuffersFn = decltype(&mlBfwGetBuffers);
    using BindFn = decltype(&mlBfwBind);
    using RunFn = decltype(&mlBfwRun);
    using GetErrorFn = decltype(&mlBfwGetLastError);
    using DestroyFn = decltype(&mlBfwDestroy);

    // Screened against the TOPOLOGIES THE LIBRARY REPORTED, not against the
    // library's build constants and no longer against a single configured point.
    // Those three were the same thing until MLBF contract v4, and conflating
    // them is what made 16x1 a rebuild: a library that could serve it would
    // still have been told its own groups were unsupported, because the macros
    // named the 8x2 the build defaulted to.
    //
    // GRAPH MODE IS STILL NARROWER, and this is the one place the difference is
    // visible, but the gap is now the 32 layout slots of a bucket rather than a
    // single configured point. A captured graph bakes the base pointer of every
    // launch, so a slot has to resolve to ONE region starting at the window's
    // origin -- which is what a canvas gives it, whatever topologies it carries.
    // What no canvas gives it is a block width above 4 or more UEs than a bucket's
    // slots hold, so a group above 8 UEs beside a rank-3 one is declined. The
    // library refuses those too, but it would refuse at enqueue(); refusing here
    // keeps the unsupported topology out of ML execution. canServe() requests
    // whole-invocation rZF routing before setup when no captured graph fits.
    bool supports(const cuphyBfwUeGrpPrm_t& group) const noexcept
    {
        if(group.nRxAnt != ML_BFW_MODEL_GNB_ANT
           || group.nRxAntSrs != ML_BFW_MODEL_GNB_ANT
           || group.pBfLayerPrm == nullptr || group.pUeSnrDb == nullptr
           || group.nPrbGrp == 0 || group.nBfUes == 0)
        {
            return false;
        }
        std::array<uint8_t, ML_BFW_MODEL_MAX_UES> ranks{};
        const int widest = cuphy::mlbf::deriveGroupRanks(group, ranks);
        if(widest <= 0) return false;

        // The topology a group routes to is named by its UE count and by the
        // width of the per-UE block it needs, which is the widest rank rounded up
        // to 1, 2 or 4 -- there is no 3-wide block. For a uniform group the width
        // IS the rank and this is the membership test it always was; for a
        // non-uniform one the group's layer count is below the block-padded slot
        // count and only the width can be matched on.
        const uint16_t key = pointKey(group, widest);
        if(graphMode_)
        {
            // A group is servable when SOME captured graph could hold it: its own
            // fused one, or a canvas wide enough. Declining here keeps an
            // unsupported topology out of the execution path.
            //
            // Necessarily a per-group answer to a per-slot question, and so
            // OPTIMISTIC: whether a canvas holds this group depends on what else
            // the slot carries, since the canvas is chosen from the widest group of
            // the slot and a 12-UE group that rides the 2-wide canvas alone cannot
            // ride the 4-wide one a rank-3 neighbour would force. setup() makes the
            // real decision once the slot is known and declines it there.
            if(fusedGraphFor(group.nBfUes, key) != nullptr) return true;
            return canvasGraphFor(static_cast<uint16_t>(cuphy::mlbf::blockWidth(widest)),
                                  group.nBfUes)
                   != nullptr;
        }
        for(const mlBfwTopology& topology : topologies_)
        {
            if(topology.n_ues != group.nBfUes) continue;
            if(topology.streams == group.nBfLayers && topology.rank == widest) return true;
            if(topology.rank == key) return true;
        }
        return false;
    }

    /**
     * The rank a group routes on: its own when uniform, its block width when not.
     *
     * Kept in one place because it is the key three things must agree about --
     * supports(), the graph the slot is launched with, and the expectation the
     * library is held to in the binding. A disagreement between the first two
     * would replay the wrong graph, which is why the third exists.
     */
    [[nodiscard]] static uint16_t pointKey(const cuphyBfwUeGrpPrm_t& group,
                                           int widest) noexcept
    {
        const bool uniform = group.nBfLayers == group.nBfUes * widest;
        return static_cast<uint16_t>(uniform ? widest : cuphy::mlbf::blockWidth(widest));
    }



    void cleanup() noexcept
    {
        const bool ownsCudaResources = handle_ != nullptr || !graphs_.empty();
        bool contextPushed = false;
        if(ownsCudaResources)
        {
            if(ownerContext_ == nullptr || cuCtxPushCurrent(ownerContext_) != CUDA_SUCCESS)
            {
                return;
            }
            contextPushed = true;
        }
        for(PointGraph& point : graphs_)
        {
            if(point.exec) cuGraphExecDestroy(std::exchange(point.exec, nullptr));
            if(point.graph) cuGraphDestroy(std::exchange(point.graph, nullptr));
        }
        graphs_.clear();
        activeGraph_ = nullptr;
        if(handle_ && destroy_) destroy_(std::exchange(handle_, nullptr));
        if(library_)
        {
            dlclose(library_);
            library_ = nullptr;
        }
        if(contextPushed)
        {
            CUcontext popped = nullptr;
            (void)cuCtxPopCurrent(&popped);
        }
    }

    void require(mlBfwStatus_t status, const char* operation)
    {
        if(status == ML_BFW_STATUS_SUCCESS) return;
        const char* detail = handle_ && getError_ ? getError_(handle_) : nullptr;
        throw std::runtime_error(std::string("ML-based BFW ") + operation + " failed: "
                                 + (detail ? detail : "unknown error"));
    }

    /**
     * Lay the whole window out as one topology, with no groups on it.
     *
     * 0/0 means the configured point, which is the warm-up's shape. A named point
     * is how a graph is captured for a topology the instance was not configured
     * for: a capture has to run over a binding, and an empty binding is the only
     * one available before any slot has arrived.
     */
    void bindEmpty(uint16_t nBfUes, uint16_t rank, bool canvas)
    {
        const mlBfwBinding binding{
            .struct_size = sizeof(mlBfwBinding),
            .groups = groups_.data(),
            .group_count = 0,
            .normalization_selector = normalizationSelector_,
            .compression_bitwidth = compressionBitwidth_,
            .expect_n_ues = static_cast<uint8_t>(nBfUes),
            .expect_rank = static_cast<uint8_t>(rank),
            .beta = beta_,
            .expect_collapsed = static_cast<uint8_t>(canvas ? 1 : 0)};
        uint32_t entries = 0;
        require(bind_(handle_, &binding, &entries), "empty binding");
    }

    /** One captured, instantiated graph and the topology it was captured for. */
    struct PointGraph final {
        uint16_t nBfUes = 0;
        uint16_t rank = 0;
        /**
         * Whether this is the point's CANVAS form rather than its fused one.
         *
         * Part of the key, not a property of the point, because the same point has
         * both: a plain 16x2 slot and a folded slot of 4x2 + 8x2 + 16x2 both
         * resolve to 16 UEs at rank 2, but the first runs the fused body and the
         * per-width pack while the second runs the masked body and the kernels
         * that read the stream count per sample. Two node sets, so two graphs, and
         * the binding carries the same bit so the library lays the slot out the
         * way the replayed graph expects.
         */
        bool canvas = false;
        CUgraph graph = nullptr;
        CUgraphExec exec = nullptr;
    };

    /** Use the same host-only graph choice for capability checks and binding. */
    [[nodiscard]] const PointGraph* graphForSlot(
        const uint16_t groupCount, const cuphyBfwUeGrpPrm_t* groups) const noexcept
    {
        bool uniform = true;
        uint16_t slotUes = 0;
        uint16_t slotRank = 0;
        uint16_t widestUes = 0;
        uint16_t widestBlock = 0;
        for(uint16_t index = 0; index < groupCount; ++index)
        {
            const auto& group = groups[index];
            std::array<uint8_t, ML_BFW_MODEL_MAX_UES> ranks{};
            const int widest = cuphy::mlbf::deriveGroupRanks(group, ranks);
            if(widest <= 0)
            {
                return nullptr;
            }
            const uint16_t key = pointKey(group, widest);
            uniform = uniform && std::all_of(
                ranks.begin(), ranks.begin() + group.nBfUes,
                [widest](const uint8_t rank) { return rank == widest; });
            widestUes = std::max(widestUes, static_cast<uint16_t>(group.nBfUes));
            widestBlock = std::max(widestBlock,
                                  static_cast<uint16_t>(cuphy::mlbf::blockWidth(widest)));
            if(index == 0)
            {
                slotUes = group.nBfUes;
                slotRank = key;
            }
            else if(group.nBfUes != slotUes || key != slotRank)
            {
                uniform = false;
            }
        }
        if(uniform)
        {
            for(const PointGraph& point : graphs_)
            {
                if(!point.canvas && point.nBfUes == slotUes && point.rank == slotRank)
                {
                    return &point;
                }
            }
        }
        return canvasGraphFor(widestBlock, widestUes);
    }

    /**
     * Capture one graph per declared point.
     *
     * Each capture runs over an empty binding laid out as its own point, so what
     * is baked is that point's grid shapes, kernel variants and -- because a
     * single-topology slot starts at the window's origin and has all-zero buffer
     * offsets -- base pointers that any later slot on the same point reproduces.
     * The per-slot descriptors reach the replay through the memcpy node the
     * capture already contains, whose source is the library's fixed pinned
     * staging, so nothing about a slot has to be baked.
     *
     * The default set contains both compiled bucket tiers:
     *
     *   fused 8x2 and fused 16x2 -- the two topologies worth a fast path, each
     *     running the bytes it ran before any of this existed;
     *   canvas 8x2 and 16x2 -- slots whose UEs are all rank 1 or 2 use the
     *     narrowest stream bucket that holds their widest group;
     *   canvas 4x4 and 8x4 -- likewise for slots holding rank-3 or rank-4 UEs,
     *     on a build whose feature packing reaches 4 wide.
     *
     * The wide pair is what the 32 layout slots of a bucket allows. A canvas holding
     * 16 UEs cannot present 4-wide blocks (64 slots) and one presenting 4-wide
     * blocks cannot hold more than 8 UEs, so no single canvas covers both, and
     * the two fused graphs exist because collapsing costs the fused body variant.
     * Slots outside all four -- a group above 8 UEs beside a rank-3 one -- are
     * routed to rZF by the host-only capability check before setup.
     *
     * The configured point is captured fused as well, which for the usual
     * deployment is already one of the two. `graph_points` stays ADDITIVE: it
     * buys extra FUSED fast paths for topologies a deployment sees often enough
     * to want off the canvas, and it cannot take the defaults away. Anything the
     * registry does not serve is skipped rather than refused, so one YAML works
     * across a rank-2 and a rank-4 build.
     *
     * Duplicates are dropped rather than captured twice, since a graphExec is not
     * cheap and a YAML that repeats a point means the same thing as one that
     * states it once.
     */
    void captureGraphs(const cuphyMlBfwConfig_t& config,
                       const mlBfwModelInfo& info,
                       CUstream creationStream)
    {
        std::vector<PointGraph> wanted;
        const auto routable = [this](uint16_t nBfUes, uint16_t rank) {
            return std::any_of(topologies_.begin(), topologies_.end(),
                               [nBfUes, rank](const mlBfwTopology& topology) {
                                   return topology.n_ues == nBfUes && topology.rank == rank;
                               });
        };
        const auto want = [&wanted](uint16_t nBfUes, uint16_t rank, bool canvas) {
            for(const PointGraph& already : wanted)
                if(already.nBfUes == nBfUes && already.rank == rank
                   && already.canvas == canvas)
                    return;
            wanted.push_back(PointGraph{nBfUes, rank, canvas, nullptr, nullptr});
        };
        // Skipped silently when the registry does not serve it, unlike a point a
        // deployment named: the default set is this module's own idea of what is
        // worth capturing, so a build that cannot serve one of them has not been
        // misconfigured by anybody.
        const auto wantIfServed = [&](uint16_t nBfUes, uint16_t rank, bool canvas) {
            if(routable(nBfUes, rank)) want(nBfUes, rank, canvas);
        };

        wantIfServed(static_cast<uint16_t>(info.n_ues), static_cast<uint16_t>(info.rank),
                     false);
        wantIfServed(kFastUes, kFastRank, false);
        wantIfServed(kWideUes, kWideRank, false);
        // A topology that exactly fills its reported bucket is a canvas point.
        // Deriving this from the model registry keeps capture in lock-step with
        // compile-time capacities: today this yields 8x2/16x2 and, for PD=4,
        // 4x4/8x4 without spelling those UE counts here.
        for(const mlBfwTopology& topology : topologies_)
        {
            if((topology.rank == 2 || topology.rank == 4)
               && topology.streams == topology.bucket)
            {
                want(topology.n_ues, topology.rank, true);
            }
        }

        if(config.pGraphPoints != nullptr)
        {
            for(uint32_t i = 0; i < config.nGraphPoints; ++i)
            {
                const uint16_t nBfUes = config.pGraphPoints[i].nBfUes;
                const uint16_t rank = config.pGraphPoints[i].rank;
                // A NAMED point that the registry does not serve is an error, and
                // the check is here rather than at the first slot because a
                // deployment should learn at startup that a shape it listed is not
                // served -- not when a cell for it appears.
                if(!routable(nBfUes, rank))
                {
                    throw std::runtime_error("ML-based BFW asked to capture a graph for "
                                             + std::to_string(nBfUes) + "x"
                                             + std::to_string(rank)
                                             + ", which the model does not route");
                }
                want(nBfUes, rank, false);
            }
        }
        else if(config.nGraphPoints != 0)
        {
            throw std::runtime_error("ML-based BFW graph point count without a point list");
        }

        for(PointGraph point : wanted)
        {
            bindEmpty(point.nBfUes, point.rank, point.canvas);
            // Warmed on its own point before capture, because the first launch of
            // a kernel variant this point reaches and the configured one does not
            // would otherwise land inside the capture.
            require(run_(handle_, creationStream, capacity_), "graph warm-up");
            if(cuStreamSynchronize(creationStream) != CUDA_SUCCESS)
                throw std::runtime_error("ML-based BFW graph warm-up failed");

            if(cuStreamBeginCapture(creationStream, CU_STREAM_CAPTURE_MODE_GLOBAL)
               != CUDA_SUCCESS)
                throw std::runtime_error("failed to begin ML-based BFW graph capture");
            const auto runStatus = run_(handle_, creationStream, capacity_);
            const CUresult captureStatus = cuStreamEndCapture(creationStream, &point.graph);
            if(runStatus != ML_BFW_STATUS_SUCCESS
               || captureStatus != CUDA_SUCCESS || point.graph == nullptr)
            {
                if(point.graph != nullptr)
                {
                    (void)cuGraphDestroy(std::exchange(point.graph, nullptr));
                }
                throw std::runtime_error("failed to capture ML-based BFW graph");
            }
#if CUDA_VERSION >= 12000
            const CUresult instantiateStatus = cuGraphInstantiate(&point.exec, point.graph, 0);
#else
            const CUresult instantiateStatus =
                cuGraphInstantiate(&point.exec, point.graph, nullptr, nullptr, 0);
#endif
            // Pushed before the throw so a failure halfway through the list still
            // has everything captured so far to destroy.
            graphs_.push_back(point);
            if(instantiateStatus != CUDA_SUCCESS
               || cuGraphUpload(point.exec, creationStream) != CUDA_SUCCESS
               || cuStreamSynchronize(creationStream) != CUDA_SUCCESS)
                throw std::runtime_error("failed to instantiate ML-based BFW graph");
        }
    }

    /** The FUSED graph for a topology, or null when none was captured for it. */
    [[nodiscard]] CUgraphExec fusedGraphFor(uint16_t nBfUes, uint16_t rank) const noexcept
    {
        for(const PointGraph& point : graphs_)
            if(!point.canvas && point.nBfUes == nBfUes && point.rank == rank)
                return point.exec;
        return nullptr;
    }

    /**
     * The narrowest captured CANVAS that holds a slot of `width`-wide blocks whose
     * widest group carries `nBfUes` UEs, or null when none does.
     *
     * Narrowest rather than first, because a wider canvas is a real cost: every
     * group on it carries the channel and weight columns of the canvas and runs
     * the wider aux and physics over them, whether it needs them or not. A slot of
     * rank-1 and rank-2 groups belongs on the 2-wide canvas even though the 4-wide
     * one would also hold it.
     *
     * A slot can be held by a canvas WIDER than its widest group, which is what
     * puts a slot of rank-1 groups alone on the 2-wide canvas: the default set has
     * no 1-wide canvas, and a rank-1 UE on a 2-wide block is one live lane and one
     * pad. It cannot be held by a NARROWER one, because the block width is a
     * kernel instance rather than a stride.
     */
    [[nodiscard]] const PointGraph* canvasGraphFor(uint16_t width,
                                                  uint16_t nBfUes) const noexcept
    {
        return cuphy::mlbf::findCanvasGraph(graphs_, width, nBfUes);
    }

    cuphyStatus_t fail(const char* message, cuphyStatus_t status) noexcept
    {
        std::snprintf(error_.data(), error_.size(), "%s", message);
        return status;
    }

    cuphyStatus_t failRuntime(const char* operation, const mlBfwStatus_t status) noexcept
    {
        const char* detail = handle_ && getError_ ? getError_(handle_) : "unknown error";
        NVLOGE_FMT(NVLOG_BFW, AERIAL_CUPHY_EVENT,
                   "ML-based BFW runtime failed: operation={} runtime_status={} active_entries={} capacity={} graph_mode={} detail={}",
                   operation, static_cast<int>(status), activeEntries_, capacity_, graphMode_, detail ? detail : "unknown error");
        std::snprintf(error_.data(), error_.size(), "ML-based BFW %s failed: %s", operation,
                      detail ? detail : "unknown error");
        return CUPHY_STATUS_INTERNAL_ERROR;
    }

    void* library_{};
    mlBfwHandle handle_{};
    CreateFn create_{};
    ConfigureFn configure_{};
    LoadFn load_{};
    GetInfoFn getInfo_{};
    GetTopologiesFn getTopologies_{};
    BindFn bind_{};
    RunFn run_{};
    GetErrorFn getError_{};
    DestroyFn destroy_{};
    CUcontext ownerContext_{};
    bool graphMode_{};
    uint32_t capacity_{};
    // The point the library confirmed at configure(). Since v5 it is what graph
    // mode screens against and what the capture was taken over, rather than the
    // only shape a slot may carry.
    mlBfwModelInfo point_{};
    // Every topology the library will route, queried once at construction. Both
    // are filled before any group can arrive.
    std::vector<mlBfwTopology> topologies_;
    uint32_t activeEntries_{};
    uint8_t normalizationSelector_{};
    uint8_t compressionBitwidth_{};
    float beta_{};
    std::vector<mlBfwGroupInput> groups_;
    std::vector<mlBfwSrsLayerInput> layers_;
    // What a non-uniform group's ue_ranks points at. Owned here for the same
    // reason groups_ and layers_ are: bind() keeps the pointers until the slot
    // completes, so the storage has to outlive setup().
    std::vector<std::array<uint8_t, ML_BFW_MODEL_MAX_UES>> ranks_;
    std::array<char, 512> error_{};
    mutable std::array<uint64_t, static_cast<std::size_t>(cuphy::bfw::RzfFallbackReason::count)> rejectionCounts_{};
    // One captured graph per declared point, and the one this slot picked. The
    // list is empty in stream mode.
    std::vector<PointGraph> graphs_;
    CUgraphExec activeGraph_{};
};

} // namespace

std::unique_ptr<IMlBfwModule>
createMlBasedBfwModule(const cuphyBfwStatPrms_t& parameters,
                          const cuphyMlBfwConfig_t& config,
                          CUstream creationStream)
{
    if((config.executionMode != CUPHY_ML_BFW_EXECUTION_STREAM
           && config.executionMode != CUPHY_ML_BFW_EXECUTION_GRAPH)
       || config.modelLibrary == nullptr || config.modelLibrary[0] == '\0'
       || config.batchCapacity == 0)
    {
        throw std::invalid_argument("invalid or unsupported MLBF configuration");
    }
    return std::make_unique<MlBasedBfwModule>(
        config, parameters.nMaxUeGrps, parameters.nMaxTotalLayers,
        parameters.bfwPowerNormAlg_selector, parameters.compressBitwidth,
        parameters.beta, creationStream);
}
