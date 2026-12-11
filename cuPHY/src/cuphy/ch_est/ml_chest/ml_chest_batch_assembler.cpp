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

#include "ml_chest_batch_assembler.hpp"
#include "ml_chest_descriptor_assembly.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <tuple>
#include <utility>

#include <cuda_fp16.h>

#include "cuphy.hpp"
#include "ml_chest_logging.hpp"
#include "ml_chest/ml_chest_plan_config.hpp"

namespace {

constexpr uint64_t kRoutingLogInterval = 1024;

#ifdef NVIPC_FMTLOG_ENABLE
enum class RoutingLogSite { fallback, slot, summary, counter, invalidCount, rejectedGroup };
#endif

/**
 * Register or emit the invalid-group-count diagnostic.
 * @param[in] count Requested active group count.
 * @param[in] hostCapacity Available host descriptor count.
 * @param[in] initializeOnly Register the site without emitting when true.
 */
void logInvalidGroupCount([[maybe_unused]] const std::size_t count,
                          [[maybe_unused]] const std::size_t hostCapacity,
                          [[maybe_unused]] const bool initializeOnly = false)
{
#ifdef NVIPC_FMTLOG_ENABLE
    ch_est::detail::mlBasedLog<RoutingLogSite::invalidCount>(initializeOnly, fmtlog::ERR,
        "[{}] [{}] ML-based ChEst invalid group count: requested={} host_capacity={} pusch_capacity={}",
        "AERIAL_CUPHY_EVENT", nvlog_get_component_name(NVLOG_PUSCH),
        count, hostCapacity, MAX_N_USER_GROUPS_SUPPORTED);
#endif
}

/**
 * Register or emit a malformed conventional-group diagnostic.
 * @param[in] group Descriptor whose metadata is copied for logging.
 * @param[in] index Group index within the active host span.
 * @param[in] reason Rejection reason, copied by the deferred logger.
 * @param[in] status Conventional validation error.
 * @param[in] initializeOnly Register the site without emitting when true.
 */
void logRejectedGroup([[maybe_unused]] const cuphyPuschRxUeGrpPrms_t& group,
                      [[maybe_unused]] const std::size_t index,
                      [[maybe_unused]] const std::string_view reason,
                      [[maybe_unused]] const cuphyStatus_t status,
                      [[maybe_unused]] const bool initializeOnly = false)
{
#ifdef NVIPC_FMTLOG_ENABLE
    // Copy packed descriptor fields before binding them to fmt references.
    const uint32_t cell = group.statCellIdx, slot = group.slotNum;
    const uint32_t layers = group.nLayers, rx = group.nRxAnt, prbs = group.nPrb;
    const uint32_t start = group.startPrb, occasions = static_cast<uint32_t>(group.dmrsAddlnPos) + 1U;
    const uint32_t maxLen = group.dmrsMaxLen, symbols = group.nDmrsSyms;
    const uint32_t mask = group.dmrsSymLocBmsk, gridMask = group.activeDMRSGridBmsk;
    const int grids = group.nDmrsGridsPerPrb;
    ch_est::detail::mlBasedLog<RoutingLogSite::rejectedGroup>(initializeOnly, fmtlog::ERR,
        "[{}] [{}] ML-based ChEst rejected cell={} slot={} group={} reason={} status={} layers={} rx={} "
        "start_prb={} prbs={} dmrs_occasions={} dmrs_max_len={} dmrs_symbols={} "
        "dmrs_bitmap={:#x} grids_per_prb={} grid_mask={:#x}; no MMSE fallback",
        "AERIAL_CUPHY_EVENT", nvlog_get_component_name(NVLOG_PUSCH),
        cell, slot, index, reason, static_cast<int>(status), layers, rx, start, prbs,
        occasions, maxLen, symbols, mask, grids, gridMask);
#endif
}

/**
 * Validate tensor type, address alignment and inferred logical strides.
 * @param[in] tensor Metadata only; tensor storage is not accessed.
 * @param[in] dims Inferred nonzero logical extents because TensorInfo stores no extents.
 * @return True for a supported complex tensor with non-overlapping bounded strides.
 * Singleton axes may have zero strides. This does not validate backing allocation size.
 */
[[nodiscard]] bool validTensor(const cuphyTensorInfo4_t& tensor, const std::array<uint32_t, 4>& dims)
{
    if (tensor.pAddr == nullptr
        || (tensor.elemType != CUPHY_C_32F && tensor.elemType != CUPHY_C_16F)) {
        return false;
    }
    const std::size_t alignment = tensor.elemType == CUPHY_C_32F ? alignof(float2) : alignof(__half2);
    if (reinterpret_cast<std::uintptr_t>(tensor.pAddr) % alignment != 0) {
        return false;
    }
    return ch_est::validMlBasedTensorStrides(
        std::array<int32_t, 4>{tensor.strides[0], tensor.strides[1], tensor.strides[2], tensor.strides[3]}, dims);
}

/**
 * Identify the null, legacy-default and per-thread-default stream handles.
 * @param[in] stream Stream handle to inspect without submitting CUDA work.
 * @return True when an explicit caller-owned stream was not supplied.
 */
[[nodiscard]] bool isDefaultCudaStream(const cudaStream_t stream) noexcept
{
    return stream == nullptr || stream == cudaStreamLegacy || stream == cudaStreamPerThread;
}

/**
 * Translate a CUDA driver result and log failures.
 * @param[in] result Driver result to inspect.
 * @param[in] operation Static operation name included in the error diagnostic.
 * @return CUPHY_STATUS_SUCCESS or CUPHY_STATUS_INTERNAL_ERROR.
 */
[[nodiscard]] cuphyStatus_t reportDriverError(const CUresult result, const char* const operation)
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
    return CUPHY_STATUS_INTERNAL_ERROR;
}

} // namespace

namespace ch_est {

static_assert(kMlBasedPlanCount == kMlBasedRoutingPlanCount);

MlBasedBatchAssembler::MlBasedBatchAssembler(const std::size_t maxSamples) :
    m_maxSamples(maxSamples),
    m_stagingGpu(1),
    m_stagingCpu(kRingSize)
{
    // The wrapper kernels read activeLen from the device staging before the
    // first slot's setup (warmup runs on empty windows), so the fixed device
    // block and both host ring entries start empty. Initialize the full host
    // descriptors because the fixed upload graphs copy each block in full.
    CU_CHECK_EXCEPTION(cuMemsetD8(reinterpret_cast<CUdeviceptr>(m_stagingGpu.addr()),
                                  0,
                                  sizeof(MlBasedSlotStaging)));
    std::fill_n(m_stagingCpu.addr(), kRingSize, MlBasedSlotStaging{});

#ifdef NVIPC_FMTLOG_ENABLE
    // Register validation and routing sites without running validation or
    // enqueueing messages. Restore slot counters before accepting real traffic.
    const cuphyPuschRxUeGrpPrms_t emptyGroup{};
    logInvalidGroupCount(0, 0, true);
    logRejectedGroup(emptyGroup, 0, {}, CUPHY_STATUS_INVALID_ARGUMENT, true);
    m_routes[0].reasons = (1U << kMlBasedFallbackReasonNames.size()) - 1U;
    logRouting({&emptyGroup, 1}, 1, true);
    m_routes[0] = {};
    m_reasonTotals.fill(0);
    m_reasonEmitted.fill(0);
    m_slotSetups = 0;
#endif

    std::size_t createdEvents = 0;
    try {
        for (; createdEvents < kRingSize; ++createdEvents) {
            CU_CHECK_EXCEPTION(cuEventCreate(&m_uploadCompleteEvents[createdEvents], CU_EVENT_DISABLE_TIMING));
        }
    } catch (...) {
        for (std::size_t eventIdx = 0; eventIdx < createdEvents; ++eventIdx) {
            std::ignore = cuEventDestroy(m_uploadCompleteEvents[eventIdx]);
            m_uploadCompleteEvents[eventIdx] = nullptr;
        }
        throw;
    }
}

MlBasedBatchAssembler::~MlBasedBatchAssembler()
{
    for (std::size_t ringIdx = 0; ringIdx < kRingSize; ++ringIdx) {
        CUevent& event = m_uploadCompleteEvents[ringIdx];
        if (event != nullptr && m_uploadPending[ringIdx]) {
            std::ignore = reportDriverError(cuEventSynchronize(event), "staging upload synchronization");
        }
        if (m_uploadGraphExecs[ringIdx] != nullptr) {
            std::ignore = reportDriverError(
                cuGraphExecDestroy(m_uploadGraphExecs[ringIdx]), "staging upload graph-exec destruction");
            m_uploadGraphExecs[ringIdx] = nullptr;
        }
        if (m_uploadGraphs[ringIdx] != nullptr) {
            std::ignore = reportDriverError(
                cuGraphDestroy(m_uploadGraphs[ringIdx]), "staging upload graph destruction");
            m_uploadGraphs[ringIdx] = nullptr;
        }
        if (event != nullptr) {
            std::ignore = reportDriverError(cuEventDestroy(event), "staging upload event destruction");
            event = nullptr;
        }
    }
}

cuphyStatus_t MlBasedBatchAssembler::initializeUploadGraphs(const cudaStream_t stream)
{
    if (isDefaultCudaStream(stream)
        || std::any_of(m_uploadGraphExecs.begin(), m_uploadGraphExecs.end(),
                       [](const CUgraphExec graphExec) { return graphExec != nullptr; })) {
        NVLOGE_FMT(NVLOG_PUSCH,
                   AERIAL_CUPHY_EVENT,
                   "ML-based ChEst upload graphs require one-time initialization on a non-default stream");
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }

    const CUstream driverStream = reinterpret_cast<CUstream>(stream);
    const auto endFailedCapture = [driverStream](const CUresult result, const char* const operation) {
        CUgraph invalidGraph = nullptr;
        std::ignore = cuStreamEndCapture(driverStream, &invalidGraph);
        if (invalidGraph != nullptr) {
            std::ignore = cuGraphDestroy(invalidGraph);
        }
        return reportDriverError(result, operation);
    };

    for (std::size_t ringIdx = 0; ringIdx < kRingSize; ++ringIdx) {
        CUresult result = cuStreamBeginCapture(driverStream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
        if (result != CUDA_SUCCESS) {
            return reportDriverError(result, "staging upload graph capture begin");
        }

        // Every ring entry uploads into the same device block, so wrapper
        // kernel parameters never change between slots.
        result = cuMemcpyHtoDAsync(
            reinterpret_cast<CUdeviceptr>(m_stagingGpu.addr()),
            m_stagingCpu.addr() + ringIdx,
            sizeof(MlBasedSlotStaging),
            driverStream);
        if (result != CUDA_SUCCESS) {
            return endFailedCapture(result, "staging upload graph memcpy capture");
        }

        result = cuEventRecordWithFlags(
            m_uploadCompleteEvents[ringIdx], driverStream, CU_EVENT_RECORD_EXTERNAL);
        if (result != CUDA_SUCCESS) {
            return endFailedCapture(result, "staging upload graph external-event capture");
        }

        result = cuStreamEndCapture(driverStream, &m_uploadGraphs[ringIdx]);
        if (result != CUDA_SUCCESS) {
            return reportDriverError(result, "staging upload graph capture end");
        }

#if CUDA_VERSION >= 12000
        result = cuGraphInstantiate(&m_uploadGraphExecs[ringIdx], m_uploadGraphs[ringIdx], 0);
#else
        result = cuGraphInstantiate(&m_uploadGraphExecs[ringIdx], m_uploadGraphs[ringIdx], 0, 0, 0);
#endif
        if (result != CUDA_SUCCESS) {
            return reportDriverError(result, "staging upload graph instantiation");
        }
    }

    for (const CUgraphExec graphExec : m_uploadGraphExecs) {
        if (const CUresult result = cuGraphUpload(graphExec, driverStream); result != CUDA_SUCCESS) {
            return reportDriverError(result, "staging upload graph preload");
        }
    }
    return CUPHY_STATUS_SUCCESS;
}

cuphyStatus_t MlBasedBatchAssembler::configurePlanTable(const gsl_lite::span<const PlanSpec> table)
{
    if (table.size() != kMlBasedPlanCount) {
        NVLOGE_FMT(NVLOG_PUSCH,
                   AERIAL_CUPHY_EVENT,
                   "ML-based ChEst model must expose exactly {} frequency plans (got {})",
                   kMlBasedPlanCount,
                   table.size());
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }

    for (std::size_t k = 0; k < table.size(); ++k) {
        const PlanSpec& plan = table[k];
        if (plan.maxPrb != mlbased::kPlanMaxPrbs[k]
            || plan.frequencyExtent != mlbased::kPlanFrequencyExtents[k]) {
            NVLOGE_FMT(NVLOG_PUSCH,
                       AERIAL_CUPHY_EVENT,
                       "ML-based ChEst plan {} is invalid: expected {} PRBs/{} rows, got {} PRBs/{} rows",
                       k,
                       mlbased::kPlanMaxPrbs[k],
                       mlbased::kPlanFrequencyExtents[k],
                       plan.maxPrb,
                       plan.frequencyExtent);
            return CUPHY_STATUS_INVALID_ARGUMENT;
        }
        m_planMaxPrb[k] = plan.maxPrb;
        m_planFrequencyExtent[k] = plan.frequencyExtent;
    }

    m_planCount = static_cast<uint32_t>(table.size());
    return CUPHY_STATUS_SUCCESS;
}

cuphyStatus_t MlBasedBatchAssembler::validateGroups(
    const gsl_lite::span<const cuphyPuschRxUeGrpPrms_t> groups, const std::size_t count)
{
    if (groups.size() < count || count > MAX_N_USER_GROUPS_SUPPORTED) {
        logInvalidGroupCount(count, groups.size());
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }
    for (std::size_t index = 0; index < count; ++index) {
        const auto& group = groups[index];
        // Copy descriptor fields before formatting; packed fields cannot bind to fmt references.
        const uint32_t layers = group.nLayers, rx = group.nRxAnt, prbs = group.nPrb;
        const uint32_t start = group.startPrb, occasions = static_cast<uint32_t>(group.dmrsAddlnPos) + 1U;
        const uint32_t maxLen = group.dmrsMaxLen, symbols = group.nDmrsSyms;
        const uint32_t mask = group.dmrsSymLocBmsk, gridMask = group.activeDMRSGridBmsk;
        const int grids = group.nDmrsGridsPerPrb;
        const auto reject = [&](const std::string_view reason, const cuphyStatus_t status) {
            logRejectedGroup(group, index, reason, status);
            return status;
        };
        if (layers == 0 || layers > MAX_N_LAYERS_PUSCH || rx < layers || rx > MAX_N_ANTENNAS_SUPPORTED
            || prbs == 0 || start + prbs > kMaxPrb) {
            return reject("invalid_physical_allocation", CUPHY_STATUS_INVALID_ARGUMENT);
        }
        if ((maxLen != 1 && maxLen != 2) || occasions > CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST
            || occasions * maxLen > N_MAX_DMRS_SYMS || symbols != occasions * maxLen
            || group.dmrsCnt != symbols || (mask >> OFDM_SYMBOLS_PER_SLOT) != 0
            || !std::cmp_equal(__builtin_popcount(mask), symbols)) {
            return reject("invalid_dmrs_metadata", CUPHY_STATUS_INVALID_ARGUMENT);
        }
        for (uint32_t symbol = 0; symbol < symbols; ++symbol) {
            const uint32_t location = group.dmrsSymLoc[symbol];
            if (location >= OFDM_SYMBOLS_PER_SLOT || (mask & (1U << location)) == 0
                || (symbol != 0 && location <= group.dmrsSymLoc[symbol - 1])
                || (maxLen == 2 && (symbol & 1U) != 0 && location != group.dmrsSymLoc[symbol - 1] + 1U)) {
                return reject("invalid_dmrs_locations", CUPHY_STATUS_INVALID_ARGUMENT);
            }
        }
        // kernelSelectL1 has Type-1 specializations only. Do not call a missing
        // conventional kernel a successful fallback for an unsupported DMRS type.
        if (grids == 3 || (maxLen == 1 && layers > 4)) {
            return reject("no_conventional_mmse_kernel", CUPHY_STATUS_NOT_SUPPORTED);
        }
        if (grids != 2) {
            return reject("invalid_dmrs_type", CUPHY_STATUS_INVALID_ARGUMENT);
        }
        uint32_t ports = 0, occupied = 0;
        for (uint32_t layer = 0; layer < layers; ++layer) {
            const uint32_t port = group.dmrsPortIdxs[layer];
            if (port >= maxLen * 4U || (ports & (1U << port)) != 0) {
                return reject("invalid_dmrs_ports", CUPHY_STATUS_INVALID_ARGUMENT);
            }
            ports |= 1U << port;
            occupied |= 1U << ((port >> 1U) & 1U);
        }
        if (gridMask != occupied) {
            return reject("invalid_dmrs_grid_mask", CUPHY_STATUS_INVALID_ARGUMENT);
        }
        if (group.enablePerPrgChEst != 0 && (group.prgSize == 0 || group.prgSize > 4)) {
            return reject("invalid_prg_size", CUPHY_STATUS_INVALID_ARGUMENT);
        }
        const auto& ls = group.tInfoDmrsLSEst;
        const auto& h = group.tInfoHEst;
        if (ls.elemType != CUPHY_C_32F
            || !validTensor(ls, std::array<uint32_t, 4>{prbs * 6U, layers, rx, occasions})
            || !validTensor(h, std::array<uint32_t, 4>{rx, layers, prbs * 12U, occasions})) {
            return reject("invalid_ls_or_hest_tensor", CUPHY_STATUS_INVALID_ARGUMENT);
        }
    }
    return CUPHY_STATUS_SUCCESS;
}

cuphyStatus_t MlBasedBatchAssembler::setup(
    const gsl_lite::span<cuphyPuschRxUeGrpPrms_t> pDrvdUeGrpPrmsCpu,
    const std::size_t nActiveUeGrps,
    const cudaStream_t stream)
{
    if (m_maxSamples != kMaxSamples
        || m_planCount != kMlBasedPlanCount
        || pDrvdUeGrpPrmsCpu.size() < nActiveUeGrps
        || isDefaultCudaStream(stream)) {
        NVLOGE_FMT(NVLOG_PUSCH,
                   AERIAL_CUPHY_EVENT,
                   "ML-based ChEst BatchAssembler requires a slot capacity of {}, a configured plan table, "
                   "a host descriptor span covering all active UE groups, and a non-default stream",
                   kMaxSamples);
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }
    if (const auto status = validateGroups(pDrvdUeGrpPrmsCpu, nActiveUeGrps);
        status != CUPHY_STATUS_SUCCESS) {
        return status;
    }

    // Stage in pinned memory so the pre-instantiated H2D graph remains fully
    // asynchronous. The 2-deep host ring lets a previous slot's copy still be in
    // flight while this slot fills the other entry. The device block is shared:
    // the upload is ordered on the caller stream after the previous slot's ML
    // work, like other PUSCH dynamic descriptors. Window tails beyond activeLen
    // may be stale, but the wrapper never reads them.
    const std::size_t nextRingIdx = (m_ringIdx + 1) % kRingSize;
    if (const auto status = waitForRingEntry(nextRingIdx); status != CUPHY_STATUS_SUCCESS) {
        return status;
    }

    MlBasedSlotStaging& staging = m_stagingCpu.addr()[nextRingIdx];
    AssemblyMetrics metrics{};
    if (const auto status = assembleSlot(pDrvdUeGrpPrmsCpu, nActiveUeGrps, staging, metrics);
        status != CUPHY_STATUS_SUCCESS) {
        return status;
    }
    if (const auto status = launchUpload(nextRingIdx, reinterpret_cast<CUstream>(stream));
        status != CUPHY_STATUS_SUCCESS) {
        return status;
    }

    m_ringIdx = nextRingIdx;
    m_activeSampleCount = metrics.activeSampleCount;
    m_activeTotalSc = metrics.activeTotalSc;
    m_metrics = metrics;
    logRouting(pDrvdUeGrpPrmsCpu, nActiveUeGrps);
    return CUPHY_STATUS_SUCCESS;
}

cuphyStatus_t MlBasedBatchAssembler::assembleSlot(
    const gsl_lite::span<cuphyPuschRxUeGrpPrms_t> pDrvdUeGrpPrmsCpu,
    const std::size_t nActiveUeGrps,
    MlBasedSlotStaging& staging,
    AssemblyMetrics& metrics)
{
    // Route whole groups before expanding their layer/occasion descriptors.
    uint32_t nSamples = 0;
    uint32_t totalSc = 0;
    for (std::size_t ueGrpIdx = 0; ueGrpIdx < nActiveUeGrps; ++ueGrpIdx) {
        const auto& ueGrp = pDrvdUeGrpPrmsCpu[ueGrpIdx];
        const uint32_t sampleSc = static_cast<uint32_t>(ueGrp.nPrb) * kPilotsPerPrb;
        const MlBasedRoutingInput input{
            .layers = ueGrp.nLayers, .rxAntennas = ueGrp.nRxAnt, .prbs = ueGrp.nPrb,
            .dmrsOccasions = static_cast<uint32_t>(ueGrp.dmrsAddlnPos) + 1U,
            .dmrsMaxLen = ueGrp.dmrsMaxLen,
            .dftSOfdm = ueGrp.enableTfPrcd != 0,
            .perPrg = ueGrp.enablePerPrgChEst != 0,
            .fp32Tensors = ueGrp.tInfoDmrsLSEst.elemType == CUPHY_C_32F
                && ueGrp.tInfoHEst.elemType == CUPHY_C_32F};
        auto& route = m_routes[ueGrpIdx];
        route = routeMlBasedGroup(input, m_planMaxPrb,
                                  {.samples = SampleCount{nSamples}, .pilots = PilotCount{totalSc},
                                   .sampleCapacity = SampleCount{kMaxSamples},
                                   .pilotCapacity = PilotCount{kMaxTotalSc}},
                                  mlbased::kPlanRoutingMaxPrbs);
        if (!route.usesMl()) {
            ++metrics.mmseGroups;
            metrics.mmseSamples += ueGrp.nLayers * input.dmrsOccasions;
            for (std::size_t reason = 0; reason < metrics.reasonCounts.size(); ++reason) {
                if ((route.reasons & (1U << reason)) != 0) {
                    ++metrics.reasonCounts[reason];
                }
            }
            continue;
        }
        ++metrics.mlGroups;
        const uint32_t groupSamples = ueGrp.nLayers * input.dmrsOccasions;
        nSamples += groupSamples;
        totalSc += sampleSc * groupSamples;
    }

    const auto status = expandMlBasedDescriptors(
        {pDrvdUeGrpPrmsCpu.data(), nActiveUeGrps}, {m_routes.data(), nActiveUeGrps}, staging);
    if (status != CUPHY_STATUS_SUCCESS) {
        return status;
    }
    metrics.activeSampleCount = nSamples;
    metrics.activeTotalSc = totalSc;
    return CUPHY_STATUS_SUCCESS;
}

void MlBasedBatchAssembler::logRouting(
    [[maybe_unused]] const gsl_lite::span<const cuphyPuschRxUeGrpPrms_t> groups,
    [[maybe_unused]] const std::size_t count,
    [[maybe_unused]] const bool initializeOnly)
{
#ifdef NVIPC_FMTLOG_ENABLE
    ++m_slotSetups;
    for (std::size_t index = 0; index < count; ++index) {
        const auto& route = m_routes[index];
        if (route.usesMl()) {
            continue;
        }
        const auto& group = groups[index];
        const uint32_t cell = group.statCellIdx, slot = group.slotNum, layers = group.nLayers;
        const uint32_t rx = group.nRxAnt, prbs = group.nPrb, start = group.startPrb;
        const uint32_t maxLen = group.dmrsMaxLen, symbols = group.nDmrsSyms;
        const uint32_t occasions = static_cast<uint32_t>(group.dmrsAddlnPos) + 1U;
        const uint32_t bitmap = group.dmrsSymLocBmsk;
        const bool dft = group.enableTfPrcd != 0;
        const bool perPrg = group.enablePerPrgChEst != 0;
        const uint32_t prgSize = group.prgSize, gridMask = group.activeDMRSGridBmsk;
        for (std::size_t reason = 0; reason < m_reasonTotals.size(); ++reason) {
            if ((route.reasons & (1U << reason)) == 0) {
                continue;
            }
            const uint64_t total = ++m_reasonTotals[reason];
            if (total != 1 && total % kRoutingLogInterval != 0) {
                continue;
            }
            ++m_reasonEmitted[reason];
            detail::mlBasedLog<RoutingLogSite::fallback>(initializeOnly, fmtlog::WRN,
                       "[{}] ML-based ChEst fallback: scope=full_slot_admission setup={} cell={} slot={} group={} route=MMSE "
                       "reason={} reason_mask={:#x} total={} suppressed={} "
                       "layers={} ml_limit=2 rx={} ml_required=4 start_prb={} prbs={} plan={} "
                       "dmrs_occasions={} ml_limit=2 dmrs_max_len={} ml_required=1 dmrs_symbols={} "
                       "dmrs_bitmap={:#x} grid_mask={:#x} dft_s_ofdm={} per_prg={} prg_size={} ls_type={} hest_type={} "
                       "admitted_samples={} requested_samples={} capacity={} admitted_pilots={} pilot_capacity={}",
                       nvlog_get_component_name(NVLOG_PUSCH),
                       m_slotSetups, cell, slot, index, kMlBasedFallbackReasonNames[reason], route.reasons,
                       total, total - m_reasonEmitted[reason], layers, rx, start, prbs, route.plan.value_or(kMlBasedPlanCount),
                       occasions, maxLen, symbols, bitmap, gridMask, dft, perPrg, prgSize,
                       static_cast<int>(group.tInfoDmrsLSEst.elemType), static_cast<int>(group.tInfoHEst.elemType),
                       route.admittedSamples.get(), layers * occasions, kMaxSamples, route.admittedPilots.get(), kMaxTotalSc);
        }
    }
    detail::mlBasedLog<RoutingLogSite::slot>(initializeOnly, fmtlog::DBG,
               "[{}] ML-based ChEst routing: scope=full_slot_admission setup={} groups={} ml_admitted_groups={} ml_admitted_samples={} "
               "mmse_routed_groups={} mmse_routed_samples={} active_plans={:#x}",
               nvlog_get_component_name(NVLOG_PUSCH),
               m_slotSetups, count, m_metrics.mlGroups, m_activeSampleCount,
               m_metrics.mmseGroups, m_metrics.mmseSamples, activePlanMask());
    if (m_slotSetups == 1 || m_slotSetups % kRoutingLogInterval == 0) {
        detail::mlBasedLog<RoutingLogSite::summary>(initializeOnly, fmtlog::INF,
                   "[{}] ML-based ChEst routing summary: scope=full_slot_admission setup={} ml_admitted_groups={} ml_admitted_samples={} "
                   "mmse_routed_groups={} mmse_routed_samples={} capacity={} active_plans={:#x}",
                   nvlog_get_component_name(NVLOG_PUSCH),
                   m_slotSetups, m_metrics.mlGroups, m_activeSampleCount,
                   m_metrics.mmseGroups, m_metrics.mmseSamples, kMaxSamples, activePlanMask());
        for (std::size_t reason = 0; reason < m_reasonTotals.size(); ++reason) {
            if (m_reasonTotals[reason] == 0) {
                continue;
            }
            detail::mlBasedLog<RoutingLogSite::counter>(initializeOnly, fmtlog::INF,
                       "[{}] ML-based ChEst fallback counter: scope=full_slot_admission reason={} slot_groups={} "
                       "total_groups={} emitted={} suppressed={}",
                       nvlog_get_component_name(NVLOG_PUSCH),
                       kMlBasedFallbackReasonNames[reason], m_metrics.reasonCounts[reason],
                       m_reasonTotals[reason], m_reasonEmitted[reason],
                       m_reasonTotals[reason] - m_reasonEmitted[reason]);
        }
    }
#endif
}

cuphyStatus_t MlBasedBatchAssembler::waitForRingEntry(const std::size_t ringIdx)
{
    if (!m_uploadPending[ringIdx]) {
        return CUPHY_STATUS_SUCCESS;
    }

    CUresult result = CUDA_ERROR_NOT_READY;
    while (result == CUDA_ERROR_NOT_READY) {
        result = cuEventQuery(m_uploadCompleteEvents[ringIdx]);
    }
    if (const auto status = reportDriverError(result, "staging upload completion query");
        status != CUPHY_STATUS_SUCCESS) {
        return status;
    }
    m_uploadPending[ringIdx] = false;
    return CUPHY_STATUS_SUCCESS;
}

cuphyStatus_t MlBasedBatchAssembler::launchUpload(const std::size_t ringIdx, const CUstream stream)
{
    if (ringIdx >= kRingSize || m_uploadGraphExecs[ringIdx] == nullptr) {
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "ML-based ChEst staging upload graph is not initialized");
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }
    if (const CUresult result = cuGraphLaunch(m_uploadGraphExecs[ringIdx], stream);
        result != CUDA_SUCCESS) {
        return reportDriverError(result, "staging upload graph launch");
    }
    m_uploadPending[ringIdx] = true;
    return CUPHY_STATUS_SUCCESS;
}

} // namespace ch_est
