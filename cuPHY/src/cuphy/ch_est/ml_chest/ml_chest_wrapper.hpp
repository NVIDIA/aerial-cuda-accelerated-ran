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

#ifndef CH_EST_MLBASED_WRAPPER_HPP
#define CH_EST_MLBASED_WRAPPER_HPP

#include <array>
#include <cstddef>
#include <cstdint>

#include "cuphy.h"
#include "cuphy.hpp"

#include "ch_est/ch_est_trtengine_pre_post_conversion.hpp"
#include "ml_chest/ml_chest_model.h" // MLBASED_ENTRY_*, mlbasedModelInfo
#include "ml_chest_slot_staging.hpp"

namespace ch_est {

/**
 * The ML-based ChEst wrapper: integration-owned adaptation between cuPHY's
 * tensors and the model's native FP16 frequency-plan window.
 *
 * Under the native model contract the model never sees descriptors or cuPHY
 * tensors. The wrapper provides the two conversion kernels that occupy the
 * channel-estimation graph's pre/post node slots (the same slots the TRT
 * estimator uses for its tensor conversions):
 *
 *   wrapper-in  (pre node):  per batch entry — read the sample descriptor
 *     from the slot staging, gather the LS estimates (cuComplex FP32, strided,
 *     zero-copy) at the sample's layer/port, apply the /sqrt(2) + power
 *     normalization (factor saved for the output side), place the sample near the selected plan's
 *     centre at a whole-PRB pilot-row boundary with edge-pair replication for CDM
 *     or single-edge replication for FDM/SIMO,
 *     construct eight planar signal channels, and convert
 *     directly into the model's native FP16 input window; write the entry flag
 *     (inactive / active).
 *   wrapper-out (post node): per active entry — read and convert the model's
 *     native FP16 output at the same PRB-aligned sample span, apply x2 Catmull-Rom
 *     subcarrier interpolation with the sample's port parity, de-normalize,
 *     and scatter cuComplex FP32 into tInfoHEst through the descriptor.
 *
 * Each plan's kernels span that plan's full execution capacity in one launch.
 * The plan index and native window are fixed in the captured arguments; its
 * active count and compact descriptor offset are read from the staging header.
 *
 * A model may request two extras through mlbasedWrapperHints: the RMS normalization over the whole padded
 * window (including the selected edge row/pair padding) and the per-entry key mask
 * {start + 1, start + nsc - 2} of the PRB-aligned band ({F, -1} for a 6-pilot sample).
 *
 * Normalization uses the real band unless the model requests the padded window;
 * its multiplicity weights follow the sample's CDM/FDM padding. Other boundary
 * arithmetic remains unchanged: /sqrt(2) scaling, signal-channel
 * zero fill beyond the sample's symbol extent, Catmull-Rom midpoint weights,
 * and even/odd parity mapping. For nsc real pilot rows, both wrappers use
 * start = ((F - nsc) / 12) * 6, matching whole-PRB-aligned PyTorch padding.
 * Rounding down leaves any padding remainder on the right: 273 PRBs in F = 1664
 * have 12 replicated rows on the left and 14 on the right.
 */

/** Select only ready first-occasion samples during Early HARQ. */
enum class MlBasedSamplePhase : uint32_t { fullSlot, firstOccasion };

/** Static wrapper-side view of one plan's independent execution window. */
struct MlBasedWrapperPlan final {
    uint32_t capacity{};
    uint32_t maxPrb{};
    uint32_t frequencyExtent{};
    void* input{};
    void* output{};
    uint32_t* entryFlags{};
    float* normFactors{};
    int2* keyMask{};             ///< Optional model key mask [capacity] {vlo, vhi}, written for active entries; null = none.
    bool normOverWindow{false};  ///< RMS over the whole window, including type-aware padding, instead of the real rows.
    bool bandOnlyOutput{false};  ///< The model writes only the band rows of its output: wrapper-out clamps its stencil at the band ends.
};

/** Complete wrapper kernel argument: one static plan window + the fixed
 * device staging block that every slot's upload overwrites. */
struct MlBasedWrapperArgs final {
    MlBasedWrapperPlan window{};
    const MlBasedSlotStaging* staging{};
    uint32_t planIndex{};
    MlBasedSamplePhase phase{MlBasedSamplePhase::fullSlot};

    /**
     * @brief Select the ready prefix in immutable uploaded slot staging.
     * @return Ready entries in this plan for the selected processing phase.
     * @pre staging is non-null and planIndex is less than kMlBasedPlanCount.
     */
    [[nodiscard]]
#ifdef __CUDACC__
    __host__ __device__
#endif
    uint32_t activeCount() const noexcept
    {
        return phase == MlBasedSamplePhase::firstOccasion
            ? staging->firstOccasionCount[planIndex] : staging->planCount[planIndex];
    }

    /**
     * @brief Map a ready entry to its original staged descriptor.
     * @param[in] entry Phase-local index, less than activeCount().
     * @return Original index in the staged descriptor table.
     */
    [[nodiscard]]
#ifdef __CUDACC__
    __host__ __device__
#endif
    uint32_t descriptorIndex(uint32_t entry) const noexcept
    {
        const uint32_t index = staging->planOffset[planIndex] + entry;
        return phase == MlBasedSamplePhase::firstOccasion ? staging->firstOccasionIndices[index] : index;
    }
};

/**
 * Owns the wrapper launch configurations and kernel arguments.
 *
 * The launch configurations fill the graph manager's pre/post cfg slots
 * (`getPreCfg(plan)/getPostCfg(plan)`). The staging pointer is bound once at
 * initialization (`setStaging`) to the fixed device block, so captured kernel
 * parameters are slot-invariant.
 */
class MlBasedWrapper final {
public:
    using LaunchCfg = ChestPrePostEnqueueTensorConversion::puschPrePostTensorConversionLaunchCfg_t;

    MlBasedWrapper() = default;
    MlBasedWrapper(const MlBasedWrapper&) = delete;
    MlBasedWrapper& operator=(const MlBasedWrapper&) = delete;
    MlBasedWrapper(MlBasedWrapper&&) = delete;
    MlBasedWrapper& operator=(MlBasedWrapper&&) = delete;

    /**
     * Build both launch configurations from the validated plan windows.
     * @param[in] plans model window pointers, geometry, and norm-factor buffers
     * @param[in] phase full-slot samples or the compact first-occasion selection
     * @return CUPHY_STATUS_SUCCESS or a CUDA symbol-resolution failure
     */
    [[nodiscard]] cuphyStatus_t init(
        const std::array<MlBasedWrapperPlan, kMlBasedPlanCount>& plans,
        MlBasedSamplePhase phase = MlBasedSamplePhase::fullSlot);

    /**
     * Bind the fixed device staging block before capture.
     * @param[in] stagingDevice device pointer to the staging block every setup() uploads into
     */
    void setStaging(const MlBasedSlotStaging* stagingDevice) noexcept;

    /**
     * Enqueue wrapper-in (captured into the plan graphs at initialization).
     * @param[in] planIndex frequency-plan index
     * @param[in] stream explicit CUDA stream
     * @return CUPHY_STATUS_SUCCESS; CUDA launch failures throw cuphy::cuda_driver_exception
     */
    [[nodiscard]] cuphyStatus_t enqueueIn(uint32_t planIndex, cudaStream_t stream) const;

    /**
     * Enqueue wrapper-out (captured into the plan graphs at initialization).
     * @param[in] planIndex frequency-plan index
     * @param[in] stream explicit CUDA stream
     * @return CUPHY_STATUS_SUCCESS; CUDA launch failures throw cuphy::cuda_driver_exception
     */
    [[nodiscard]] cuphyStatus_t enqueueOut(uint32_t planIndex, cudaStream_t stream) const;

    /**
     * Return the wrapper-in CUDA kernel configuration.
     * @param[in] planIndex frequency-plan index
     * @return Wrapper-in CUDA kernel configuration (graph pre node)
     */
    [[nodiscard]] const LaunchCfg& getPreCfg(uint32_t planIndex) const noexcept { return m_preCfg[planIndex]; }

    /**
     * Return the wrapper-out CUDA kernel configuration.
     * @param[in] planIndex frequency-plan index
     * @return Wrapper-out CUDA kernel configuration (graph post node)
     */
    [[nodiscard]] const LaunchCfg& getPostCfg(uint32_t planIndex) const noexcept { return m_postCfg[planIndex]; }

private:
    std::array<MlBasedWrapperArgs, kMlBasedPlanCount> m_args{};
    std::array<LaunchCfg, kMlBasedPlanCount> m_preCfg{};
    std::array<LaunchCfg, kMlBasedPlanCount> m_postCfg{};
};

} // namespace ch_est

#endif // CH_EST_MLBASED_WRAPPER_HPP
