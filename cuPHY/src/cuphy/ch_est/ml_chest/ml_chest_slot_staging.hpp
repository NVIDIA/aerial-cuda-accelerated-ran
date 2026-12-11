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

#ifndef CH_EST_ML_CHEST_SLOT_STAGING_HPP
#define CH_EST_ML_CHEST_SLOT_STAGING_HPP

#include <array>
#include <cstdint>

#include "ml_chest_sample_desc.hpp"

namespace ch_est {

/** Number of compile-time-specialized plans exported by one model runtime. */
inline constexpr uint32_t kMlBasedPlanCount = MLBASED_MODEL_PLAN_COUNT;
/** Default one-cell execution capacity in layer/DMRS-occasion samples. */
inline constexpr uint32_t kMlBasedMaxSamples = 32;
/** Compile ceiling for the shared slot staging window. */
inline constexpr uint32_t kMlBasedStagingCapacity = kMlBasedMaxSamples;

/** Per-slot staging block, shared by the pinned/device ring and wrapper kernels. */
struct MlBasedSlotStaging final {
    uint32_t activeLen{};                                      //!< Real samples in this slot.
    uint32_t activePlanMask{};                                 //!< Non-empty plan buckets.
    std::array<uint32_t, kMlBasedPlanCount> planCount{};         //!< Samples per plan bucket.
    std::array<uint32_t, kMlBasedPlanCount> planOffset{};        //!< Descriptor bucket offsets.
    std::array<uint32_t, kMlBasedPlanCount> firstOccasionCount{}; //!< Ready samples per plan.
    std::array<uint32_t, kMlBasedStagingCapacity> firstOccasionIndices{}; /*!< Descriptor indices segmented by planOffset,
                                                                          with firstOccasionCount live entries per plan. */
    std::array<MlBasedSampleDesc, kMlBasedStagingCapacity> descs{}; //!< Per-sample wrapper descriptors.
};

} // namespace ch_est

#endif // CH_EST_ML_CHEST_SLOT_STAGING_HPP
