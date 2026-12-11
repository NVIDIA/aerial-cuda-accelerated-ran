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

#ifndef CUPHY_ML_BFW_MODEL_DEVICE_POLICY_H_INCLUDED_
#define CUPHY_ML_BFW_MODEL_DEVICE_POLICY_H_INCLUDED_

namespace ml_bfw::device_policy {

/// Device attributes queried from the model's current CUDA context at initialization.
struct Properties final
{
    int computeMajor{}; //!< CUDA compute capability major version.
    int computeMinor{}; //!< CUDA compute capability minor version.
    int smCount{}; //!< Number of streaming multiprocessors on the device.
};

// Qualification profile, not a claim that CC/SM count uniquely identifies a SKU.
inline constexpr Properties kRtxPro4500Blackwell{12, 0, 82};
inline constexpr int kSingleCellSamples = 136;

/// Immutable after initialization; shared by model scheduling, Body and Physics.
struct Policy final
{
    Properties device{}; //!< Device attributes captured at model initialization.
    bool fusionQualified{}; //!< Whether the device matches a qualified fusion profile.
};

/** @return Qualification policy for the observed device; unknown profiles stay on fallback paths. */
[[nodiscard]] constexpr Policy qualify(Properties device) noexcept
{
    return {device,
            device.computeMajor == kRtxPro4500Blackwell.computeMajor
                && device.computeMinor == kRtxPro4500Blackwell.computeMinor
                && device.smCount == kRtxPro4500Blackwell.smCount};
}

/** @return Stable diagnostic for eligibility; shape/ownership guards still apply at dispatch. */
[[nodiscard]] constexpr const char* fusionReason(const Policy& policy, bool requested,
                                                bool precisionSupported = true) noexcept
{
    return !requested ? "disabled_by_configuration"
         : !policy.fusionQualified ? "gpu_not_qualified"
         : !precisionSupported ? "precision_override"
         : "eligible";
}

/** @return Whether this is a complete native one-cell window, not a subset of a larger model. */
[[nodiscard]] constexpr bool singleCellWindow(const Policy& policy, int capacity,
                                             int origin, int regionCount, int count) noexcept
{
    return policy.fusionQualified && capacity == kSingleCellSamples && origin == 0
        && regionCount == kSingleCellSamples && count == kSingleCellSamples;
}

} // namespace ml_bfw::device_policy

#endif // CUPHY_ML_BFW_MODEL_DEVICE_POLICY_H_INCLUDED_
