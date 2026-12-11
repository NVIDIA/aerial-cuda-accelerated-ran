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

#ifndef CUPHY_ML_BFW_MODEL_FUSION_DEFAULTS_H_INCLUDED_
#define CUPHY_ML_BFW_MODEL_FUSION_DEFAULTS_H_INCLUDED_

#include "phase0_sample_schedule.h"

namespace ml_bfw_fusion {

// A request never bypasses the caller's hardware, shape or ownership guards.
// Preserve the explicit-override contract: only the exact string "1" enables.
/**
 * Resolve an opt-out fusion request without relaxing caller eligibility checks.
 * @param[in] value Null for the default, or a null-terminated explicit override.
 * @return True only for null or the exact string "1".
 */
[[nodiscard]] inline bool enabledByDefault(const char* value) noexcept {
    return value == nullptr || (value[0] == '1' && value[1] == '\0');
}

// Resolve defaults once, before allocation/capture, without changing the
// process environment. Any explicit scheduling field keeps legacy semantics.
/**
 * Resolve qualified defaults or parse the explicit capture-time schedule.
 * @param[in] plan Optional partition override.
 * @param[in] canvas Optional canvas override.
 * @param[in] stagger Optional launch milestone override.
 * @param[out] out Resolved policy; unchanged on invalid input.
 * @param[in] map Optional strict per-point map.
 * @return True if the resolved schedule is valid.
 */
[[nodiscard]] inline bool parseSampleSchedule(const char* plan, const char* canvas,
                                               const char* stagger,
                                               ml_bfw_phase0::Policy& out,
                                               const char* map) noexcept {
    // With no override, retain the baseline bucket/SM planner and its events.
    // Extra canvas schedules remain available only through explicit overrides.
    return ml_bfw_phase0::parsePolicy(plan, canvas, stagger, out, map);
}

} // namespace ml_bfw_fusion
#endif // CUPHY_ML_BFW_MODEL_FUSION_DEFAULTS_H_INCLUDED_
