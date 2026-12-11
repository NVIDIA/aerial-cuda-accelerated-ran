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

#ifndef ML_CHEST_BATCH_ASSEMBLER_HPP
#define ML_CHEST_BATCH_ASSEMBLER_HPP

#include <array>
#include <cstddef>
#include <cstdint>

#include <cuda.h>
#include <gsl-lite/gsl-lite.hpp>

#include "cuphy.h"
#include "cuphy.hpp" // cuphy::buffer, cuphy::device_alloc, cuphy::pinned_alloc

#include "ml_chest/ml_chest_model.h"
#include "ml_chest_sample_desc.hpp"
#include "ml_chest_routing.hpp"
#include "ml_chest_wrapper.hpp" // MlBasedSlotStaging, kMlBasedStagingCapacity

namespace ch_est {

/**
 * BatchAssembler: assigns UE groups to model frequency plans and stages one
 * descriptor per layer-sample for the wrapper kernels.
 *
 * One model sample is one DMRS port at one occasion of one UE group (layers
 * map 1:1 onto ports). Under the native contract, cuPHY's responsibilities are split
 * between this CPU-side assembler and the GPU-side wrapper (ml_chest_wrapper.*):
 * the assembler builds the per-slot MlBasedSampleDesc table — per-group
 * validation, per-group multiplexing derivation, and smallest-covering-plan
 * selection for each UE group. It packs plan-local descriptor ranges into the pinned
 * staging ring and launches a pre-instantiated upload
 * graph for the selected ring entry. The wrapper kernels read the staging
 * directly; entry validity is the slot's activeLen count (no descriptor
 * zero-padding exists).
 */
class MlBasedBatchAssembler final {
public:
    /* Deployment capacity is Aerial-side policy. The model receives the slot
     * capacity through mlbasedStaticConfig, allocates that execution window, and
     * reports it with its frequency-plan table through mlbasedModelInfo. */
    ///< Slot capacity in layer/DMRS-occasion samples across all UE groups/cells —
    ///< e.g. 1 cell x 8 UE groups x 2 layers x 2 occasions;
    ///< grow it together with the YAML max_batch_size when the envelope grows.
    static constexpr uint32_t kMaxSamples = kMlBasedMaxSamples;
    ///< Full-band PRB count and DMRS pilots per PRB (type-1 comb).
    static constexpr uint32_t kMaxPrb = 273;
    static constexpr uint32_t kPilotsPerPrb = 6;
    ///< Largest single sample: one layer spanning the full 273-PRB band.
    static constexpr uint32_t kMaxSampleSc = kMaxPrb * kPilotsPerPrb; // 1638
    static constexpr uint32_t kMaxLayersPerUeGroup = 2;
    ///< Maximum pilot-subcarrier load representable by the layer-sample capacity.
    static constexpr uint32_t kMaxTotalSc = kMaxSamples * kMaxSampleSc; // 52,416
    ///< Output-per-input subcarrier ratio (12 vs 6 per PRB).
    static constexpr uint32_t kOutScPerInSc = 2;

    /**
     * Allocate the staging ring (pinned + device; the device entries
     * are zero-initialized so the wrapper sees empty windows before the first
     * slot's setup).
     * @param maxSamples slot capacity from the YAML (must equal kMaxSamples)
     */
    explicit MlBasedBatchAssembler(std::size_t maxSamples);
    ~MlBasedBatchAssembler();

    MlBasedBatchAssembler(const MlBasedBatchAssembler&) = delete;
    MlBasedBatchAssembler& operator=(const MlBasedBatchAssembler&) = delete;
    MlBasedBatchAssembler(MlBasedBatchAssembler&&) = delete;
    MlBasedBatchAssembler& operator=(MlBasedBatchAssembler&&) = delete;

    /** One model-declared compile-time frequency plan. */
    struct PlanSpec final {
        uint32_t maxPrb{};
        uint32_t frequencyExtent{};
    };

    /**
     * Validate and adopt the model's compile-time frequency-plan table.
     * @param table model-declared plans in ascending maxPrb order
     * @return CUPHY_STATUS_SUCCESS or CUPHY_STATUS_INVALID_ARGUMENT
     */
    [[nodiscard]] cuphyStatus_t configurePlanTable(gsl_lite::span<const PlanSpec> table);

    /**
     * @brief Validate conventional-input metadata before kernel selection or staging upload.
     * @param[in] groups Host descriptors; tensor addresses refer to caller-owned device storage.
     * @param[in] count Requested active prefix length; zero is permitted.
     * @return CUPHY_STATUS_SUCCESS for valid conventional metadata, including groups
     * outside the ML envelope; CUPHY_STATUS_INVALID_ARGUMENT for count exceeding
     * groups.size() or MAX_N_USER_GROUPS_SUPPORTED, malformed dimensions,
     * DMRS/port/PRG metadata or tensor layouts; CUPHY_STATUS_NOT_SUPPORTED for a
     * recognized DMRS configuration with no conventional MMSE specialization.
     * @note No CUDA work is submitted and no tensor storage is accessed or retained.
     * No assembler initialization is required. Caller must keep the host descriptors
     * immutable during validation; independent descriptor spans may be validated concurrently.
     */
    [[nodiscard]] static cuphyStatus_t validateGroups(
        gsl_lite::span<const cuphyPuschRxUeGrpPrms_t> groups, std::size_t count);

    /**
     * Build the slot's packed descriptor window and upload it.
     *
     * Builds one MlBasedSampleDesc per (UE group, layer, DMRS occasion) in stable
     * plan-major, group-major, layer-major, occasion-minor order - LS and tInfoHEst
     * addresses/strides, sample length, layer/port index, DMRS symbol count,
     * the group's port-derived multiplexing mode, and the port's
     * frequency-comb parity — with per-group validation (1-2 layers, 4
     * antennas, <= 2 single-symbol DMRS occasions, and PRB bounds) and envelope checks. The
     * UE group and all its layers are assigned to the smallest covering
     * frequency plan. Valid groups outside the ML envelope or remaining capacity
     * use conventional MMSE; invalid input fails setup. The staging block, including
     * an empty block for an all-MMSE slot, is uploaded through its pre-instantiated
     * CUDA graph; stale descriptors beyond each active prefix are copied but never read.
     * @param pDrvdUeGrpPrmsCpu host UE-group descriptors (carry device tensor addresses)
     * @param nActiveUeGrps number of active UE groups in the current slot
     * @param stream CUDA stream used to upload the staging block
     * @return CUPHY_STATUS_SUCCESS or an argument/CUDA failure
     */
    [[nodiscard]] cuphyStatus_t setup(gsl_lite::span<cuphyPuschRxUeGrpPrms_t> pDrvdUeGrpPrmsCpu,
                                      std::size_t nActiveUeGrps,
                                      cudaStream_t stream);

    /**
     * Capture, instantiate, and upload one fixed H2D graph per host staging-ring
     * entry, each targeting the single device staging block. Must be called
     * during initialization before setup().
     * @param stream non-default initialization stream used for capture and upload
     * @return CUPHY_STATUS_SUCCESS or a CUDA graph failure
     */
    [[nodiscard]] cuphyStatus_t initializeUploadGraphs(cudaStream_t stream);

    /** @return Active layer-sample count mapped by the latest setup(). */
    [[nodiscard]] std::size_t activeSampleCount() const noexcept { return m_activeSampleCount; }

    [[nodiscard]] uint32_t planMaxPrb(uint32_t planIdx) const noexcept
    {
        return m_planMaxPrb[planIdx];
    }
    [[nodiscard]] uint32_t planFrequencyExtent(uint32_t planIdx) const noexcept
    {
        return m_planFrequencyExtent[planIdx];
    }
    /**
     * Return the active sample count for a plan and processing phase.
     * @param[in] planIdx Plan index in [0, kMlBasedPlanCount).
     * @param[in] phase Full-slot or first-occasion descriptor selection.
     * @return planCount for fullSlot, or firstOccasionCount for firstOccasion.
     * @note Read after successful setup(), without concurrent setup or mutation.
     */
    [[nodiscard]] uint32_t planSampleCount(
        uint32_t planIdx, MlBasedSamplePhase phase = MlBasedSamplePhase::fullSlot) const noexcept
    {
        return phase == MlBasedSamplePhase::firstOccasion
            ? hostStaging().firstOccasionCount[planIdx] : hostStaging().planCount[planIdx];
    }
    [[nodiscard]] uint32_t activePlanMask() const noexcept { return hostStaging().activePlanMask; }

    /** @return The fixed device staging block read by the wrapper kernels.
     * Every setup() uploads into this block on its stream, so the address is
     * slot-invariant; consumers must be stream-ordered after that upload. */
    [[nodiscard]] const MlBasedSlotStaging* stagingDevice() const noexcept
    {
        return m_stagingGpu.addr();
    }

    /** @return Total pilot subcarriers mapped by the latest setup() —
     * Sum(ports x PRBs) x kPilotsPerPrb, the CE-load quantity monitored by the
     * control plane. */
    [[nodiscard]] uint32_t activeTotalSc() const noexcept { return m_activeTotalSc; }

    struct AssemblyMetrics final {
        std::size_t activeSampleCount{};
        uint32_t activeTotalSc{};
        uint32_t mlGroups{};
        uint32_t mmseGroups{};
        uint32_t mmseSamples{};
        std::array<uint32_t, kMlBasedFallbackReasonNames.size()> reasonCounts{};
    };

    /**
     * @brief Inspect the routing counters committed by the latest successful setup().
     * @return Borrowed, assembler-owned counters, initially zero. Failed setup()
     * leaves the previous counters intact; it does not publish a new slot's metrics.
     * @note The reference remains valid until assembler destruction, but a later
     * successful setup() replaces its contents. Read on the owning slot thread only,
     * with no concurrent setup() or destruction; copy the counters to retain a snapshot.
     */
    [[nodiscard]] const AssemblyMetrics& routingMetrics() const noexcept { return m_metrics; }

private:
    ///< Host staging ring depth: lets slot N's async H2D copy stay in flight while slot N+1 stages.
    static constexpr std::size_t kRingSize = 2;

    [[nodiscard]] cuphyStatus_t assembleSlot(
        gsl_lite::span<cuphyPuschRxUeGrpPrms_t> pDrvdUeGrpPrmsCpu,
        std::size_t nActiveUeGrps,
        MlBasedSlotStaging& staging,
        AssemblyMetrics& metrics);

    /**
     * Register or emit full-slot admission diagnostics and reason counters.
     * @param[in] groups Immutable metadata corresponding to the stored group routes.
     * @param[in] count Active prefix length within groups.
     * @param[in] initializeOnly Register sites without emitting when true.
     * @note Called on the owning setup thread; normal calls require stored routes
     * from the latest assembly and pre-registered sites. Initialization resets counters.
     */
    void logRouting(gsl_lite::span<const cuphyPuschRxUeGrpPrms_t> groups,
                    std::size_t count, bool initializeOnly = false);

    [[nodiscard]] cuphyStatus_t waitForRingEntry(std::size_t ringIdx);

    [[nodiscard]] cuphyStatus_t launchUpload(std::size_t ringIdx, CUstream stream);

    [[nodiscard]] const MlBasedSlotStaging& hostStaging() const noexcept
    {
        return m_stagingCpu.addr()[m_ringIdx];
    }

    std::size_t m_maxSamples{};
    uint32_t m_planCount{};
    std::array<uint32_t, kMlBasedPlanCount> m_planMaxPrb{};
    std::array<uint32_t, kMlBasedPlanCount> m_planFrequencyExtent{};
    std::size_t m_activeSampleCount{};
    uint32_t m_activeTotalSc{};
    AssemblyMetrics m_metrics{};
    // Routing is sized for the PUSCH group capacity, not the ML sample capacity.
    std::array<MlBasedGroupRoute, MAX_N_USER_GROUPS_SUPPORTED> m_routes{};
    std::array<uint64_t, kMlBasedFallbackReasonNames.size()> m_reasonTotals{};
    std::array<uint64_t, kMlBasedFallbackReasonNames.size()> m_reasonEmitted{};
    uint64_t m_slotSetups{};
    std::size_t m_ringIdx{kRingSize - 1};
    std::array<CUevent, kRingSize> m_uploadCompleteEvents{};
    std::array<CUgraph, kRingSize> m_uploadGraphs{};
    std::array<CUgraphExec, kRingSize> m_uploadGraphExecs{};
    std::array<bool, kRingSize> m_uploadPending{};
    cuphy::buffer<MlBasedSlotStaging, cuphy::device_alloc> m_stagingGpu;
    cuphy::buffer<MlBasedSlotStaging, cuphy::pinned_alloc> m_stagingCpu;
};

} // namespace ch_est

#endif // ML_CHEST_BATCH_ASSEMBLER_HPP
