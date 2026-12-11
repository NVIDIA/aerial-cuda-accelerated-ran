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

#ifndef MLBASED_PLAN_CONFIG_HPP
#define MLBASED_PLAN_CONFIG_HPP

#include <array>
#include <cstddef>
#include <cstdint>

#include "ml_chest_model.h"

#ifndef MLBASED_PLAN_0_MAX_PRB
#define MLBASED_PLAN_0_MAX_PRB 32
#endif
#ifndef MLBASED_PLAN_1_MAX_PRB
#define MLBASED_PLAN_1_MAX_PRB 64
#endif
#ifndef MLBASED_PLAN_2_MAX_PRB
#define MLBASED_PLAN_2_MAX_PRB 128
#endif
#ifndef MLBASED_PLAN_3_MAX_PRB
#define MLBASED_PLAN_3_MAX_PRB 273
#endif

// Routing ceilings (PRBs) per plan; 0 = the default rule (ch_est::mlBasedPlanRoutingMaxPrb: plan ceiling limited to keep a
// replicate margin on each side of the plan window). See ACAR_ML_CHEST_PLAN_ROUTING_MAX_PRBS. The defaults here (no CMake definition)
// are those of the plan table 32;64;128;273: each plan routes up to its physical ceiling.
#ifndef MLBASED_PLAN_0_ROUTING_MAX_PRB
#define MLBASED_PLAN_0_ROUTING_MAX_PRB 32
#endif
#ifndef MLBASED_PLAN_1_ROUTING_MAX_PRB
#define MLBASED_PLAN_1_ROUTING_MAX_PRB 64
#endif
#ifndef MLBASED_PLAN_2_ROUTING_MAX_PRB
#define MLBASED_PLAN_2_ROUTING_MAX_PRB 128
#endif
#ifndef MLBASED_PLAN_3_ROUTING_MAX_PRB
#define MLBASED_PLAN_3_ROUTING_MAX_PRB 273
#endif

namespace mlbased {

static_assert(MLBASED_MODEL_PLAN_COUNT == 4U, "ML-based ChEst compile-time plan configuration expects four plans");

inline constexpr uint32_t kPilotPositionsPerPrb = 6;
inline constexpr uint32_t kFrequencyAlignment = 64;

[[nodiscard]] constexpr uint32_t frequencyExtentForPrb(const uint32_t maxPrb) noexcept
{
    const uint32_t denseFrequency = maxPrb * kPilotPositionsPerPrb;
    return ((denseFrequency + kFrequencyAlignment - 1U) / kFrequencyAlignment)
         * kFrequencyAlignment;
}

inline constexpr std::array<uint32_t, MLBASED_MODEL_PLAN_COUNT> kPlanMaxPrbs{
    MLBASED_PLAN_0_MAX_PRB,
    MLBASED_PLAN_1_MAX_PRB,
    MLBASED_PLAN_2_MAX_PRB,
    MLBASED_PLAN_3_MAX_PRB,
};

/** Routing ceiling override per plan (0 = default rule); a non-zero entry must not exceed the plan's max PRB. */
inline constexpr std::array<uint32_t, MLBASED_MODEL_PLAN_COUNT> kPlanRoutingMaxPrbs{
    MLBASED_PLAN_0_ROUTING_MAX_PRB,
    MLBASED_PLAN_1_ROUTING_MAX_PRB,
    MLBASED_PLAN_2_ROUTING_MAX_PRB,
    MLBASED_PLAN_3_ROUTING_MAX_PRB,
};

inline constexpr auto kPlanFrequencyExtents = [] {
    std::array<uint32_t, MLBASED_MODEL_PLAN_COUNT> extents{};
    for (std::size_t plan = 0; plan < extents.size(); ++plan) {
        extents[plan] = frequencyExtentForPrb(kPlanMaxPrbs[plan]);
    }
    return extents;
}();

static_assert(kPlanMaxPrbs[0] < kPlanMaxPrbs[1]
              && kPlanMaxPrbs[1] < kPlanMaxPrbs[2]
              && kPlanMaxPrbs[2] < kPlanMaxPrbs[3]);
static_assert(kPlanMaxPrbs.front() > 0U);
static_assert(kPlanMaxPrbs.back() <= 273U);
static_assert(kPlanFrequencyExtents[0] < kPlanFrequencyExtents[1]
              && kPlanFrequencyExtents[1] < kPlanFrequencyExtents[2]
              && kPlanFrequencyExtents[2] < kPlanFrequencyExtents[3]);

} // namespace mlbased

#endif // MLBASED_PLAN_CONFIG_HPP
