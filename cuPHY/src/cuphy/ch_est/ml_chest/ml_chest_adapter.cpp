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

#include "ml_chest_adapter.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <functional>
#if defined(__linux__)
#include "ml_library_path.hpp"
#endif
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "cuphy.hpp"
#include "ml_chest_interpolation.hpp"
#include "ml_chest_logging.hpp"

namespace {

using Assembler = ch_est::MlBasedBatchAssembler;
static_assert(MLBASED_MODEL_IO_DATA_TYPE == static_cast<uint32_t>(CUPHY_R_16F),
              "ML-based ChEst contract datatype must match CUPHY_R_16F");

#ifdef NVIPC_FMTLOG_ENABLE
enum class AdapterLogSite { invalidRun, streamState };
#endif

void logInvalidRun(const bool initializeOnly)
{
#ifdef NVIPC_FMTLOG_ENABLE
    ch_est::detail::mlBasedLog<AdapterLogSite::invalidRun>(initializeOnly, fmtlog::ERR,
        "[{}] [{}] ML-based ChEst runtime setup was not completed or the CUDA stream changed before run",
        "AERIAL_CUPHY_EVENT", nvlog_get_component_name(NVLOG_PUSCH));
#else
    if (!initializeOnly) {
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT,
                   "ML-based ChEst runtime setup was not completed or the CUDA stream changed before run");
    }
#endif
}

void logStreamState(const bool initializeOnly, const std::string_view reason, const bool runPending)
{
#ifdef NVIPC_FMTLOG_ENABLE
    ch_est::detail::mlBasedLog<AdapterLogSite::streamState>(initializeOnly, fmtlog::ERR,
        "[{}] [{}] ML-based ChEst stream execution unavailable: reason={}, run_pending={}",
        "AERIAL_CUPHY_EVENT", nvlog_get_component_name(NVLOG_PUSCH), reason, runPending);
#else
    if (!initializeOnly) {
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT,
                   "ML-based ChEst stream execution unavailable: reason={}, run_pending={}",
                   reason, runPending);
    }
#endif
}

[[nodiscard]] bool isDefaultCudaStream(const cudaStream_t stream) noexcept
{
    return stream == nullptr || stream == cudaStreamLegacy || stream == cudaStreamPerThread;
}

[[nodiscard]] cuphyStatus_t checkDriver(const CUresult result, const char* const operation)
{
    if (result == CUDA_SUCCESS) {
        return CUPHY_STATUS_SUCCESS;
    }
    const char* detail = nullptr;
    std::ignore = cuGetErrorString(result, &detail);
    NVLOGE_FMT(NVLOG_PUSCH,
               AERIAL_CUPHY_EVENT,
               "ML-based ChEst {} failed: {}",
               operation,
               detail ? detail : "unknown CUDA driver error");
    return result == CUDA_ERROR_OUT_OF_MEMORY ? CUPHY_STATUS_ALLOC_FAILED : CUPHY_STATUS_INTERNAL_ERROR;
}

class StreamCaptureGuard final {
public:
    explicit StreamCaptureGuard(const CUstream stream) noexcept : m_stream(stream) {}

    StreamCaptureGuard(const StreamCaptureGuard&) = delete;
    StreamCaptureGuard& operator=(const StreamCaptureGuard&) = delete;

    ~StreamCaptureGuard()
    {
        if (!m_active) return;
        // captureInto() uses cuStreamBeginCaptureToGraph with an adapter-owned
        // graph. End the capture on failure, but leave graph destruction to the
        // adapter; destroying it here would leave its owner with a stale handle.
        CUgraph captured{};
        std::ignore = cuStreamEndCapture(m_stream, &captured);
    }

    [[nodiscard]] CUresult finish(CUgraph* const graph) noexcept
    {
        const CUresult result = cuStreamEndCapture(m_stream, graph);
        m_active = false;
        return result;
    }

private:
    CUstream m_stream{};
    bool m_active{true};
};

struct DeviceBufferRange final {
    CUdeviceptr address{};
    std::size_t bytes{};
    uint32_t plan{};
    const char* name{};
};

[[nodiscard]] bool hasValidEnd(const DeviceBufferRange& range) noexcept
{
    return range.bytes <= std::numeric_limits<CUdeviceptr>::max() - range.address;
}

[[nodiscard]] bool overlaps(const DeviceBufferRange& lhs,
                            const DeviceBufferRange& rhs) noexcept
{
    return lhs.address < rhs.address + rhs.bytes
        && rhs.address < lhs.address + lhs.bytes;
}

template <typename Function>
[[nodiscard]] bool loadRuntimeSymbol(void* library, const char* name, Function& function)
{
    static_assert(sizeof(function) == sizeof(void*));
    dlerror();
    void* symbol = dlsym(library, name);
    const char* error = dlerror();
    if (error || !symbol) {
        NVLOGE_FMT(NVLOG_PUSCH,
                   AERIAL_CUPHY_EVENT,
                   "ML-based ChEst runtime is missing symbol '{}': {}",
                   name,
                   error ? error : "symbol not found");
        return false;
    }
    std::memcpy(&function, &symbol, sizeof(function));
    return true;
}

/** Drains the caller stream on an initialization failure return once initialization has enqueued work. */
class InitFailureDrain final {
public:
    explicit InitFailureDrain(const CUstream stream) noexcept : m_stream{stream} {}
    ~InitFailureDrain()
    {
        if (m_stream != nullptr) {
            std::ignore = checkDriver(cuStreamSynchronize(m_stream), "ML-based ChEst initialization failure drain");
        }
    }
    InitFailureDrain(const InitFailureDrain&) = delete;
    InitFailureDrain& operator=(const InitFailureDrain&) = delete;
    InitFailureDrain(InitFailureDrain&&) = delete;
    InitFailureDrain& operator=(InitFailureDrain&&) = delete;
    void dismiss() noexcept { m_stream = nullptr; }

private:
    CUstream m_stream{};
};

} // namespace

namespace ch_est {

MlBasedChestAdapter::~MlBasedChestAdapter()
{
    // Teardown is outside slot processing. Drain a pending or failed slot
    // executable before releasing graphs, buffers, events or the runtime library.
    if (setup_stream_ != nullptr && (m_runPending || m_submissionFailed)) {
        std::ignore = checkDriver(cuStreamSynchronize(reinterpret_cast<CUstream>(setup_stream_)),
                                 "caller stream teardown");
    }
    const auto destroyExec = [](SlotExec& slot) {
        if (slot.exec != nullptr) {
            std::ignore = checkDriver(cuGraphExecDestroy(slot.exec), "ML-based ChEst slot executable destruction");
            slot.exec = nullptr;
        }
        if (slot.graph != nullptr) {
            std::ignore = checkDriver(cuGraphDestroy(slot.graph), "ML-based ChEst slot graph destruction");
            slot.graph = nullptr;
        }
    };
    for (auto& phase : m_bucketExecs) {
        for (auto& plan : phase) {
            for (SlotExec& slot : plan) destroyExec(slot);
        }
    }
    for (auto& phase : m_bucketPlans) {
        for (auto& plan : phase) {
            for (CUgraph& graph : plan) {
                if (graph != nullptr) std::ignore = checkDriver(cuGraphDestroy(graph), "ML-based ChEst bucket graph destruction");
                graph = nullptr;
            }
        }
    }
    for (auto& phase : m_slotExecs) {
        for (SlotExec& slot : phase) {
            if (slot.exec != nullptr) {
                std::ignore = checkDriver(cuGraphExecDestroy(slot.exec), "ML-based ChEst slot executable destruction");
                slot.exec = nullptr;
            }
            if (slot.graph != nullptr) {
                std::ignore = checkDriver(cuGraphDestroy(slot.graph), "ML-based ChEst slot graph destruction");
                slot.graph = nullptr;
            }
        }
    }
    for (auto* plans : {&m_fullSlotPlans, &m_earlyHarqPlans}) {
        for (CUgraph& graph : plans->graphs) {
            if (graph != nullptr) {
                std::ignore = checkDriver(cuGraphDestroy(graph), "ML-based ChEst captured graph destruction");
                graph = nullptr;
            }
        }
    }
    if (m_model.handle && m_model.destroy) {
        m_model.destroy(m_model.handle);
    }
    if (m_model.lib) {
        dlclose(m_model.lib);
    }
    if (m_normFactors != nullptr) {
        std::ignore = checkDriver(
            cuMemFree(reinterpret_cast<CUdeviceptr>(m_normFactors)), "norm-factor deallocation");
        m_normFactors = nullptr;
    }
    if (m_completionEvent != nullptr) {
        std::ignore = checkDriver(cuEventDestroy(m_completionEvent), "completion event destruction");
    }
}

cuphyStatus_t MlBasedChestAdapter::checkPreviousRunComplete()
{
    if (m_submissionFailed) {
        logStreamState(false, "submission_failed_recreate_adapter", m_runPending);
        return CUPHY_STATUS_INTERNAL_ERROR;
    }
    if (!m_runPending) return CUPHY_STATUS_SUCCESS;
    // The slot executables end in an event-record node; querying it is the
    // only per-slot synchronization primitive and never blocks. Each graph
    // launch records the event ("Each launch of the graph will record event to
    // capture execution of the node's dependencies", cuGraphAddEventRecordNode):
    // from cuGraphLaunch on, the query reports the pending launch, not the
    // previous completed record, even while the executable has not started
    // (ml_chest_nested_graph_tests: SlotCompletionEventIsPendingFromLaunch...).
    const CUresult result = cuEventQuery(m_completionEvent);
    if (result == CUDA_ERROR_NOT_READY) {
        logStreamState(false, "previous_invocation_pending", m_runPending);
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }
    const auto status = checkDriver(result, "slot completion query");
    if (status != CUPHY_STATUS_SUCCESS) {
        m_submissionFailed = true;
        return status;
    }
    m_runPending = false;
    return CUPHY_STATUS_SUCCESS;
}

cuphyStatus_t MlBasedChestAdapter::loadRuntimeLibrary(const std::string_view runtimeFilename,
                                                   ModelSlot& slot)
{
    if (runtimeFilename.empty()) {
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "ML-based ChEst runtime filename is empty");
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }

    slot.filename = std::string{runtimeFilename};
    slot.lib = dlopen(slot.filename.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!slot.lib) {
        const char* error = dlerror();
        NVLOGE_FMT(NVLOG_PUSCH,
                   AERIAL_CUPHY_EVENT,
                   "Failed to load ML-based ChEst runtime {}: {}",
                   slot.filename,
                   error ? error : "unknown dynamic-loader error");
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }

    if (!loadRuntimeSymbol(slot.lib, MLBASED_RUNTIME_SYMBOL(Create), slot.create)
        || !loadRuntimeSymbol(slot.lib, MLBASED_RUNTIME_SYMBOL(Configure), slot.configure)
        || !loadRuntimeSymbol(slot.lib, MLBASED_RUNTIME_SYMBOL(Load), slot.load)
        || !loadRuntimeSymbol(slot.lib, MLBASED_RUNTIME_SYMBOL(GetModelInfo), slot.getModelInfo)
        || !loadRuntimeSymbol(slot.lib, MLBASED_RUNTIME_SYMBOL(GetBuffers), slot.getBuffers)
        || !loadRuntimeSymbol(slot.lib, MLBASED_RUNTIME_SYMBOL(Run), slot.run)
        || !loadRuntimeSymbol(slot.lib, MLBASED_RUNTIME_SYMBOL(GetLastError), slot.getLastError)
        || !loadRuntimeSymbol(slot.lib, MLBASED_RUNTIME_SYMBOL(Destroy), slot.destroy)) {
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }
    // Optional symbol: runtimes that predate the wrapper hints use the plain window contract.
    dlerror();
    void* const hintsSymbol = dlsym(slot.lib, MLBASED_RUNTIME_SYMBOL(GetWrapperHints));
    static_cast<void>(dlerror());
    if (hintsSymbol != nullptr) {
        std::memcpy(&slot.getWrapperHints, &hintsSymbol, sizeof(slot.getWrapperHints));
    }
#if defined(__linux__)
    // Query during creation while the handle is open; diagnostic failure is nonfatal.
    slot.filename = cuphy::detail::loadedLibraryPath(
        slot.lib, slot.filename, dlinfo, dlerror,
        [&slot](const char* const error) {
            NVLOGW_FMT(NVLOG_PUSCH,
                       "ML-based ChEst library path query failed: configured_library='{}', error={}",
                       slot.filename, error);
        });
#endif
    return CUPHY_STATUS_SUCCESS;
}

cuphyStatus_t MlBasedChestAdapter::reportMlBasedError(const ModelSlot& slot,
                                                const mlbasedStatus_t status,
                                                const char* operation) const
{
    if (status == MLBASED_STATUS_SUCCESS) {
        return CUPHY_STATUS_SUCCESS;
    }

    const char* detail = slot.handle && slot.getLastError ?
        slot.getLastError(slot.handle) : "ML-based ChEst runtime handle was not created";
    NVLOGE_FMT(NVLOG_PUSCH,
               AERIAL_CUPHY_EVENT,
               "ML-based ChEst {} failed with status {} on model {}: {}",
               operation,
               static_cast<int>(status),
               slot.filename,
               detail ? detail : "unknown error");
    switch (status) {
        case MLBASED_STATUS_INVALID_ARGUMENT:
        case MLBASED_STATUS_MODEL_DATA_ERROR:
            return CUPHY_STATUS_INVALID_ARGUMENT;
        case MLBASED_STATUS_UNSUPPORTED:
            return CUPHY_STATUS_NOT_SUPPORTED;
        case MLBASED_STATUS_CUDA_ERROR:
        case MLBASED_STATUS_RUNTIME_ERROR:
            return CUPHY_STATUS_INTERNAL_ERROR;
        case MLBASED_STATUS_SUCCESS:
            break;
    }
    return CUPHY_STATUS_INTERNAL_ERROR;
}

cuphyStatus_t MlBasedChestAdapter::enqueuePlan(const uint32_t planIndex,
                                            const uint32_t batchSize,
                                            const cudaStream_t stream)
{
    return reportMlBasedError(m_model,
                           m_model.run(m_model.handle, stream, planIndex, batchSize),
                           "run frequency plan");
}

cuphyStatus_t MlBasedChestAdapter::init(const std::string_view runtimeFilename,
                                     const std::size_t maxSamples,
                                     const gsl_lite::span<const trt_engine::TrtParams> inputs,
                                     const gsl_lite::span<const trt_engine::TrtParams> outputs,
                                     const cudaStream_t stream)
{
    logInvalidRun(true);
    logStreamState(true, "", 0);
    if (m_completionEvent != nullptr || m_model.lib != nullptr) {
        logStreamState(false, "already_initialized", m_runPending);
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }
    if (!std::in_range<uint32_t>(maxSamples) || maxSamples != MlBasedBatchAssembler::kMaxSamples) {
        NVLOGE_FMT(NVLOG_PUSCH,
                   AERIAL_CUPHY_EVENT,
                   "ML-based ChEst max_batch_size must be exactly {} (got {})",
                   MlBasedBatchAssembler::kMaxSamples,
                   maxSamples);
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }
    if (isDefaultCudaStream(stream)) {
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "ML-based ChEst requires a non-default CUDA stream");
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }
    m_maxSamples = maxSamples;

    // The native-buffer contract carries no tensor declarations: each model exposes
    // its own window buffers and the wrapper adapts cuPHY's tensors to them.
    if (!inputs.empty() || !outputs.empty()) {
        NVLOGE_FMT(NVLOG_PUSCH,
                   AERIAL_CUPHY_EVENT,
                   "ML-based ChEst v{} uses native model windows; remove the YAML inputs/outputs declarations",
                   MLBASED_MODEL_CONTRACT_VERSION);
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }
    // Slot executables are instantiated in the current context; the caller stream must belong to it.
    CUcontext streamContext{};
    CUcontext currentContext{};
    auto status = checkDriver(cuStreamGetCtx(reinterpret_cast<CUstream>(stream), &streamContext),
                              "caller context query");
    if (status != CUPHY_STATUS_SUCCESS) return status;
    status = checkDriver(cuCtxGetCurrent(&currentContext), "current context query");
    if (status != CUPHY_STATUS_SUCCESS) return status;
    if (currentContext != streamContext) {
        logStreamState(false, "initialization_context_mismatch", false);
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }
    status = checkDriver(cuEventCreate(&m_completionEvent, CU_EVENT_DISABLE_TIMING), "completion event creation");
    if (status != CUPHY_STATUS_SUCCESS) return status;
    // Multiplexing is integration metadata only; the reserved runtime field remains FDM.
    mlbasedStaticConfig staticConfig{};
    staticConfig.struct_size = sizeof(staticConfig);
    staticConfig.multiplexing_mode = static_cast<uint32_t>(MLBASED_MUX_FDM);
    staticConfig.max_samples_capacity = static_cast<uint32_t>(m_maxSamples);

    status = loadRuntimeLibrary(runtimeFilename, m_model);
    if (status != CUPHY_STATUS_SUCCESS) {
        return status;
    }
    status = reportMlBasedError(m_model, m_model.create(&m_model.handle), "create");
    if (status != CUPHY_STATUS_SUCCESS) return status;
    status = reportMlBasedError(m_model, m_model.configure(m_model.handle, &staticConfig), "configure");
    if (status != CUPHY_STATUS_SUCCESS) return status;
    // From the model load on, initialization enqueues work on the caller stream (uploads, plan-graph
    // uploads, slot-executable warmup launches). A failure after that drains the stream before returning,
    // so teardown cannot release graphs, buffers or the runtime library still in use. (Initialization
    // is outside the critical phase.)
    InitFailureDrain initDrain{reinterpret_cast<CUstream>(stream)};
    status = reportMlBasedError(m_model, m_model.load(m_model.handle, stream), "load");
    if (status != CUPHY_STATUS_SUCCESS) return status;
    status = reportMlBasedError(
        m_model, m_model.getModelInfo(m_model.handle, &m_model.info), "get model info");
    if (status != CUPHY_STATUS_SUCCESS) return status;
    if (m_model.info.abi_version != MLBASED_MODEL_CONTRACT_VERSION
        || m_model.info.n_syms != MLBASED_MODEL_N_SYMS
        || m_model.info.io_data_type != static_cast<uint32_t>(CUPHY_R_16F)
        || m_model.info.batch_capacity != m_maxSamples
        || m_model.info.plan_count != kMlBasedPlanCount) {
        NVLOGE_FMT(NVLOG_PUSCH,
                   AERIAL_CUPHY_EVENT,
                   "ML-based ChEst model-info mismatch in {}: abi {}, symbols {}, io_type {}, capacity {}, plans {}",
                   m_model.filename,
                   m_model.info.abi_version,
                   m_model.info.n_syms,
                   m_model.info.io_data_type,
                   m_model.info.batch_capacity,
                   m_model.info.plan_count);
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }

    std::array<MlBasedBatchAssembler::PlanSpec, kMlBasedPlanCount> planTable{};
    for (std::size_t plan = 0; plan < planTable.size(); ++plan) {
        planTable[plan].maxPrb = m_model.info.plans[plan].max_prb;
        planTable[plan].frequencyExtent = m_model.info.plans[plan].frequency_extent;
    }
    try {
        m_batchAssembler = std::make_unique<MlBasedBatchAssembler>(m_maxSamples);
    } catch (const cuphy::cuda_exception&) {
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "ML-based ChEst staging allocation failed");
        return CUPHY_STATUS_ALLOC_FAILED;
    }
    status = m_batchAssembler->configurePlanTable(planTable);
    if (status != CUPHY_STATUS_SUCCESS) {
        return status;
    }
    status = m_batchAssembler->initializeUploadGraphs(stream);
    if (status != CUPHY_STATUS_SUCCESS) {
        return status;
    }
    CUdeviceptr normRaw{};
    status = checkDriver(cuMemAlloc(&normRaw,
                                    kMlBasedPlanCount * m_maxSamples * sizeof(float)),
                         "norm-factor allocation");
    if (status != CUPHY_STATUS_SUCCESS) {
        return status;
    }
    m_normFactors = reinterpret_cast<float*>(normRaw);

    // Wire every wrapper branch to a distinct plan-sized native window.
    std::array<MlBasedWrapperPlan, kMlBasedPlanCount> planWindows{};
    std::vector<DeviceBufferRange> mutableRanges;
    mutableRanges.reserve(4 * kMlBasedPlanCount);
    for (uint32_t plan = 0; plan < kMlBasedPlanCount; ++plan) {
        auto& window = planWindows[plan];
        window.capacity = static_cast<uint32_t>(m_maxSamples);
        window.maxPrb = m_batchAssembler->planMaxPrb(plan);
        window.frequencyExtent = m_batchAssembler->planFrequencyExtent(plan);
        window.normFactors = m_normFactors + plan * m_maxSamples;
        status = reportMlBasedError(
            m_model,
            m_model.getBuffers(m_model.handle,
                               plan,
                               &window.input,
                               &window.output,
                               &window.entryFlags),
            "get plan window buffers");
        if (status != CUPHY_STATUS_SUCCESS) return status;
        if (m_model.getWrapperHints != nullptr) {
            mlbasedWrapperHints hints{};
            hints.struct_size = sizeof(hints);
            status = reportMlBasedError(m_model, m_model.getWrapperHints(m_model.handle, plan, &hints),
                                        "get plan wrapper hints");
            if (status != CUPHY_STATUS_SUCCESS) return status;
            window.normOverWindow = hints.norm_over_window != 0;
            window.bandOnlyOutput = hints.band_only_output != 0;
            window.keyMask = static_cast<int2*>(hints.key_mask);
        }
        if (window.input == nullptr || window.output == nullptr || window.entryFlags == nullptr) {
            NVLOGE_FMT(NVLOG_PUSCH,
                       AERIAL_CUPHY_EVENT,
                       "ML-based ChEst runtime {} returned null buffers for plan {}",
                       m_model.filename,
                       plan);
            return CUPHY_STATUS_INTERNAL_ERROR;
        }
        // Wrapper-out reads one FP16 [8] token with an aligned uint4 load.
        static_assert(kMlBasedInterpolationOutputAlignment == alignof(uint4));
        if (!mlBasedInterpolationOutputAligned(window.output)) {
            NVLOGE_FMT(NVLOG_PUSCH,
                       AERIAL_CUPHY_EVENT,
                       "ML-based ChEst runtime {} returned output not aligned to 16 bytes for plan {}",
                       m_model.filename,
                       plan);
            return CUPHY_STATUS_INVALID_ARGUMENT;
        }
        const std::size_t frequencyExtent = window.frequencyExtent;
        const std::size_t capacity = window.capacity;
        const std::array<DeviceBufferRange, 4> currentRanges{{
            {reinterpret_cast<CUdeviceptr>(window.input),
             capacity * frequencyExtent * MLBASED_MODEL_N_SYMS
                 * MLBASED_MODEL_INPUT_CHANNELS * sizeof(uint16_t),
             plan,
             "input"},
            {reinterpret_cast<CUdeviceptr>(window.output),
             capacity * frequencyExtent * MLBASED_MODEL_N_SYMS
                 * MLBASED_MODEL_SIGNAL_CHANNELS * sizeof(uint16_t),
             plan,
             "output"},
            {reinterpret_cast<CUdeviceptr>(window.entryFlags),
             capacity * sizeof(uint32_t),
             plan,
             "entry flags"},
            {reinterpret_cast<CUdeviceptr>(window.keyMask),
             window.keyMask != nullptr ? capacity * sizeof(int2) : 0,
             plan,
             "key mask"},
        }};
        for (const DeviceBufferRange& current : currentRanges) {
            if (!hasValidEnd(current)) {
                NVLOGE_FMT(NVLOG_PUSCH,
                           AERIAL_CUPHY_EVENT,
                           "ML-based ChEst runtime {} returned an invalid {} range for plan {}",
                           m_model.filename,
                           current.name,
                           plan);
                return CUPHY_STATUS_INVALID_ARGUMENT;
            }
            const auto alias = std::find_if(
                mutableRanges.begin(),
                mutableRanges.end(),
                [&current](const DeviceBufferRange& previous) {
                    return overlaps(current, previous);
                });
            if (alias != mutableRanges.end()) {
                NVLOGE_FMT(NVLOG_PUSCH,
                           AERIAL_CUPHY_EVENT,
                           "ML-based ChEst runtime {} overlaps plan {} {} with plan {} {}",
                           m_model.filename,
                           current.plan,
                           current.name,
                           alias->plan,
                           alias->name);
                return CUPHY_STATUS_INVALID_ARGUMENT;
            }
            mutableRanges.push_back(current);
        }
    }
    status = m_wrapper.init(planWindows);
    if (status != CUPHY_STATUS_SUCCESS) {
        return status;
    }
    m_wrapper.setStaging(m_batchAssembler->stagingDevice());
    status = m_earlyHarqWrapper.init(planWindows, MlBasedSamplePhase::firstOccasion);
    if (status != CUPHY_STATUS_SUCCESS) {
        return status;
    }
    m_earlyHarqWrapper.setStaging(m_batchAssembler->stagingDevice());

    // Capture the plan branches once and build the stream-mode slot executables.
    status = capturePlanGraphs(stream);
    if (status != CUPHY_STATUS_SUCCESS) return status;
    status = buildSlotExecs(stream);
    if (status != CUPHY_STATUS_SUCCESS) return status;

    const auto caller = reinterpret_cast<CUstream>(stream);
    status = checkDriver(cuStreamSynchronize(caller), "ML-based ChEst warmup synchronization");
    initDrain.dismiss();   // (drained above, or the synchronization itself failed)
    m_initialized = status == CUPHY_STATUS_SUCCESS;
    m_runPending = false;
    return status;
}

cuphyStatus_t MlBasedChestAdapter::captureInto(const CUstream stream, CUgraph& graph,
                                             const std::vector<CUgraphNode>& dependencies,
                                             const std::function<cuphyStatus_t()>& enqueue,
                                             std::vector<CUgraphNode>& leaves)
{
    // Capture straight into graph behind dependencies; report the capture's leaf nodes.
    if (graph == nullptr) {
        const auto status = checkDriver(cuGraphCreate(&graph, 0), "plan graph creation");
        if (status != CUPHY_STATUS_SUCCESS) return status;
    }
    auto status = checkDriver(cuStreamBeginCaptureToGraph(stream, graph, dependencies.data(), nullptr,
                                                          dependencies.size(), CU_STREAM_CAPTURE_MODE_GLOBAL),
                              "plan graph capture begin");
    if (status != CUPHY_STATUS_SUCCESS) return status;
    StreamCaptureGuard captureGuard(stream);
    try {
        status = enqueue();
    } catch (const cuphy::cuda_driver_exception& error) {
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "ML-based ChEst wrapper capture failed: {}", error.what());
        status = CUPHY_STATUS_INTERNAL_ERROR;
    }
    if (status != CUPHY_STATUS_SUCCESS) return status;
    CUstreamCaptureStatus captureStatus{};
    const CUgraphNode* tail = nullptr;
    std::size_t tailCount = 0;
#if CUDA_VERSION >= 13000
    status = checkDriver(cuStreamGetCaptureInfo(stream, &captureStatus, nullptr, nullptr, &tail, nullptr, &tailCount),
                         "plan capture leaves");
#else
    status = checkDriver(cuStreamGetCaptureInfo_v3(stream, &captureStatus, nullptr, nullptr, &tail, nullptr,
                                                   &tailCount), "plan capture leaves");
#endif
    if (status != CUPHY_STATUS_SUCCESS) return status;
    leaves.assign(tail, tail + tailCount);
    CUgraph captured{};
    return checkDriver(captureGuard.finish(&captured), "plan graph capture end");
}

cuphyStatus_t MlBasedChestAdapter::capturePlanBranch(const uint32_t plan, const uint32_t batch,
                                                  const cudaStream_t stream, CUgraph& full, CUgraph& early)
{
    // wrapper-in -> model chain for `batch` entries -> wrapper-out, captured straight into one graph.
    const CUstream driverStream = reinterpret_cast<CUstream>(stream);
    std::vector<CUgraphNode> wrapperIn;
    std::vector<CUgraphNode> chainTail;
    std::vector<CUgraphNode> wrapperOut;
    auto status = captureInto(driverStream, full, {}, [&] { return m_wrapper.enqueueIn(plan, stream); }, wrapperIn);
    if (status == CUPHY_STATUS_SUCCESS) {
        status = captureInto(driverStream, full, wrapperIn, [&] { return enqueuePlan(plan, batch, stream); }, chainTail);
    }
    if (status == CUPHY_STATUS_SUCCESS) {
        status = captureInto(driverStream, full, chainTail, [&] { return m_wrapper.enqueueOut(plan, stream); },
                             wrapperOut);
    }
    if (status != CUPHY_STATUS_SUCCESS) return status;
    if (wrapperIn.size() != 1 || wrapperOut.size() != 1) {
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT,
                   "ML-based ChEst captured graph is missing wrapper nodes for plan {}", plan);
        return CUPHY_STATUS_INTERNAL_ERROR;
    }
    // Reuse model/PDL topology and buffers: PUSCH orders EH before full slot.
    // The early clone differs only in its wrapper arguments, set once here.
    CUgraphNode earlyPre{};
    CUgraphNode earlyPost{};
    status = checkDriver(cuGraphClone(&early, full), "early plan graph clone");
    if (status == CUPHY_STATUS_SUCCESS) {
        status = checkDriver(cuGraphNodeFindInClone(&earlyPre, wrapperIn[0], early), "early wrapper-in lookup");
    }
    if (status == CUPHY_STATUS_SUCCESS) {
        status = checkDriver(cuGraphNodeFindInClone(&earlyPost, wrapperOut[0], early), "early wrapper-out lookup");
    }
    if (status == CUPHY_STATUS_SUCCESS) {
        status = checkDriver(cuGraphKernelNodeSetParams(
            earlyPre, &m_earlyHarqWrapper.getPreCfg(plan).kernelNodeParamsDriver), "early wrapper-in parameters");
    }
    if (status == CUPHY_STATUS_SUCCESS) {
        status = checkDriver(cuGraphKernelNodeSetParams(
            earlyPost, &m_earlyHarqWrapper.getPostCfg(plan).kernelNodeParamsDriver), "early wrapper-out parameters");
    }
    return status;
}

cuphyStatus_t MlBasedChestAdapter::capturePlanGraphs(const cudaStream_t stream)
{
    // Full-capacity branches (planGraphs(), also embedded by the PUSCH graph) and,
    // for single-plan slot executables, one branch per smaller batch bucket.
    for (uint32_t plan = 0; plan < kMlBasedPlanCount; ++plan) {
        auto status = capturePlanBranch(plan, static_cast<uint32_t>(m_maxSamples), stream,
                                        m_fullSlotPlans.graphs[plan], m_earlyHarqPlans.graphs[plan]);
        for (std::size_t bucket = 0; bucket < kMlBasedBatchBuckets.size() && status == CUPHY_STATUS_SUCCESS; ++bucket) {
            status = capturePlanBranch(plan, std::min(kMlBasedBatchBuckets[bucket], static_cast<uint32_t>(m_maxSamples)),
                                       stream, m_bucketPlans[0][plan][bucket], m_bucketPlans[1][plan][bucket]);
        }
        if (status != CUPHY_STATUS_SUCCESS) return status;
    }
    return CUPHY_STATUS_SUCCESS;
}

cuphyStatus_t MlBasedChestAdapter::buildSlotExec(SlotExec& slot, const std::vector<CUgraph>& branches,
                                              const cudaStream_t stream)
{
    // Parallel plan branches joined by an event-record node; instantiated, warmed and uploaded.
    // Every executable is launched once: uploaded executables that were never launched
    // measured 2-4 us slower graph-mode replays of the PUSCH parent graph.
    auto status = checkDriver(cuGraphCreate(&slot.graph, 0), "slot graph creation");
    if (status != CUPHY_STATUS_SUCCESS) return status;
    std::vector<CUgraphNode> nodes(branches.size());
    for (std::size_t index = 0; index < branches.size(); ++index) {
        status = checkDriver(cuGraphAddChildGraphNode(&nodes[index], slot.graph, nullptr, 0, branches[index]),
                             "slot plan branch");
        if (status != CUPHY_STATUS_SUCCESS) return status;
    }
    CUgraphNode join{};
    status = checkDriver(cuGraphAddEventRecordNode(&join, slot.graph, nodes.data(), nodes.size(), m_completionEvent),
                         "slot completion record node");
    if (status != CUPHY_STATUS_SUCCESS) return status;
#if CUDA_VERSION >= 12000
    status = checkDriver(cuGraphInstantiate(&slot.exec, slot.graph, 0), "slot graph instantiation");
#else
    status = checkDriver(cuGraphInstantiate(&slot.exec, slot.graph, nullptr, nullptr, 0), "slot graph instantiation");
#endif
    if (status != CUPHY_STATUS_SUCCESS) return status;
    const auto caller = reinterpret_cast<CUstream>(stream);
    status = checkDriver(cuGraphLaunch(slot.exec, caller), "ML-based ChEst warmup launch");
    if (status != CUPHY_STATUS_SUCCESS) return status;
    return checkDriver(cuGraphUpload(slot.exec, caller), "slot graph upload");
}

cuphyStatus_t MlBasedChestAdapter::buildSlotExecs(const cudaStream_t stream)
{
    // One executable per phase and non-empty plan mask, selected at launch, so
    // empty plans are absent from the launched graph (disabled nodes still cost
    // device scheduling time). A single-plan mask additionally has one executable
    // per batch bucket: the chain then runs the launch geometry of the smallest
    // bucket covering its samples, as a direct launch with the true batch would.
    // The caller stream orders the launch after LS and any fallback MMSE, and
    // downstream work after the join; no per-plan stream.
    for (const auto phase : {MlBasedSamplePhase::fullSlot, MlBasedSamplePhase::firstOccasion}) {
        const auto index = static_cast<std::size_t>(phase);
        const auto& plans = planGraphs(phase);
        for (uint32_t mask = 1U; mask <= kAllPlanMask; ++mask) {
            std::vector<CUgraph> branches;
            for (uint32_t plan = 0; plan < kMlBasedPlanCount; ++plan) {
                if ((mask & (1U << plan)) != 0) branches.push_back(plans[plan]);
            }
            const auto status = buildSlotExec(m_slotExecs[index][mask], branches, stream);
            if (status != CUPHY_STATUS_SUCCESS) return status;
        }
        for (uint32_t plan = 0; plan < kMlBasedPlanCount; ++plan) {
            for (std::size_t bucket = 0; bucket < kMlBasedBatchBuckets.size(); ++bucket) {
                const auto status = buildSlotExec(m_bucketExecs[index][plan][bucket],
                                                  {m_bucketPlans[index][plan][bucket]}, stream);
                if (status != CUPHY_STATUS_SUCCESS) return status;
            }
        }
    }
    return CUPHY_STATUS_SUCCESS;
}

cuphyStatus_t MlBasedChestAdapter::setup(gsl_lite::span<cuphyPuschRxUeGrpPrms_t> pDrvdUeGrpPrmsCpu,
                                      gsl_lite::span<cuphyPuschRxUeGrpPrms_t> /*pDrvdUeGrpPrmsGpu*/,
                                      const std::size_t nActiveUeGrps,
                                      const cudaStream_t stream)
{
    const auto completionStatus = checkPreviousRunComplete();
    if (completionStatus != CUPHY_STATUS_SUCCESS) return completionStatus;
    invalidateSlot();
    if (pDrvdUeGrpPrmsCpu.size() < nActiveUeGrps || isDefaultCudaStream(stream)) {
        NVLOGE_FMT(NVLOG_PUSCH,
                   AERIAL_CUPHY_EVENT,
                   "ML-based ChEst setup got {} active UE groups with host capacity {} and stream {:#x}",
                   nActiveUeGrps,
                   pDrvdUeGrpPrmsCpu.size(),
                   reinterpret_cast<std::uintptr_t>(stream));
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }
    if (!m_initialized || !m_batchAssembler) {
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "ML-based ChEst BatchAssembler is not initialized");
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }

    const auto status = m_batchAssembler->setup(pDrvdUeGrpPrmsCpu, nActiveUeGrps, stream);
    if (status != CUPHY_STATUS_SUCCESS) {
        return status;
    }
    setup_stream_ = stream;

    // The wrapper kernels read the fixed device staging block; captured node
    // parameters are slot-invariant and need no refresh.
    m_activeBatchSize = m_batchAssembler->activeSampleCount();

    // CE load counts layer/occasion samples and their pilot values across admitted users.
    // TODO(Phase 1): surface both through DataOut and check against a
    // configurable cuPhyCP threshold instead of logging only.
    NVLOGD_FMT(NVLOG_PUSCH,
               "ML-based ChEst CE load: {} layer-samples, {} pilot subcarriers (capacity {}/{})",
               m_activeBatchSize,
               m_batchAssembler->activeTotalSc(),
               Assembler::kMaxSamples,
               Assembler::kMaxTotalSc);
    // A slot may use several frequency plans. Both modes keep four independent
    // branches and disable the kernels of empty plans.
    NVLOGD_FMT(NVLOG_PUSCH, "ML-based ChEst selected bucket mask {:#x} for {} entries",
               m_batchAssembler->activePlanMask(), m_activeBatchSize);
    m_slotConfigured = true;
    return CUPHY_STATUS_SUCCESS;
}

cuphyStatus_t MlBasedChestAdapter::captureGraph(const cudaStream_t stream)
{
    if (!m_initialized || !m_batchAssembler || isDefaultCudaStream(stream)) {
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT,
                   "ML-based ChEst runtime cannot capture before initialization or on the default CUDA stream");
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }
    // Initialization captured the branches it warmed. Capture submits no work;
    // the application owns any context-wide startup barrier.
    return checkPreviousRunComplete();
}

cuphyStatus_t MlBasedChestAdapter::validateRunStream(const cudaStream_t stream) const
{
    if (m_submissionFailed) {
        logStreamState(false, "submission_failed_recreate_adapter", m_runPending);
        return CUPHY_STATUS_INTERNAL_ERROR;
    }
    if (!m_initialized || !m_batchAssembler || !m_slotConfigured || isDefaultCudaStream(stream)
        || stream != setup_stream_) {
        logInvalidRun(false);
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }
    return CUPHY_STATUS_SUCCESS;
}

cuphyStatus_t MlBasedChestAdapter::run(const cudaStream_t stream, const MlBasedSamplePhase phase)
{
    if (const auto status = validateRunStream(stream); status != CUPHY_STATUS_SUCCESS) {
        return status;
    }
    uint32_t planMask = 0;
    for (uint32_t plan = 0; plan < kMlBasedPlanCount; ++plan) {
        planMask |= m_batchAssembler->planSampleCount(plan, phase) != 0 ? 1U << plan : 0U;
    }
    if (planMask == 0) return CUPHY_STATUS_SUCCESS;
    // Policy-compliant slot path: one cuGraphLaunch of the executable selected by
    // the slot's plan mask (and, for a single plan, its batch bucket). Staging, LS and any fallback
    // MMSE writes precede the launch on the caller stream; the previous
    // phase's launch on the same stream serializes shared Early-HARQ/full-slot buffers.
    const auto index = static_cast<std::size_t>(phase);
    const SlotExec* slot = &m_slotExecs[index][planMask];
    if ((planMask & (planMask - 1U)) == 0) {
        const auto plan = static_cast<uint32_t>(__builtin_ctz(planMask));
        const uint32_t count = m_batchAssembler->planSampleCount(plan, phase);
        for (std::size_t bucket = 0; bucket < kMlBasedBatchBuckets.size(); ++bucket) {
            if (count <= kMlBasedBatchBuckets[bucket]) {
                slot = &m_bucketExecs[index][plan][bucket];
                break;
            }
        }
    }
    auto status = CUPHY_STATUS_SUCCESS;
    if (status == CUPHY_STATUS_SUCCESS) {
        status = checkDriver(cuGraphLaunch(slot->exec, reinterpret_cast<CUstream>(stream)), "slot graph launch");
    }
    if (status != CUPHY_STATUS_SUCCESS) {
        // A rejected launch submitted nothing; still drain at teardown and
        // refuse reuse, without late MMSE recovery.
        m_submissionFailed = true;
        invalidateSlot();
        return status;
    }
    m_runPending = true;
    return CUPHY_STATUS_SUCCESS;
}

} // namespace ch_est
