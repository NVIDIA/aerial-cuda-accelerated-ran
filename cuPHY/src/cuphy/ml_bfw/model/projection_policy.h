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

#ifndef CUPHY_ML_BFW_PROJECTION_POLICY_H_INCLUDED_
#define CUPHY_ML_BFW_PROJECTION_POLICY_H_INCLUDED_

#include <cstdint>

namespace ml_bfw_1::layers {

struct ProjectionSplitKInput final
{
    int inputWidth{};
    int outputWidth{};
    int referenceRows{};
    int smCount{};
};

/**
 * Select the eight-warp projection's arithmetic split without launching work.
 * @param[in] input Projection dimensions, whole-window row extent and SM count.
 * @return Split factor 1, 2 or 4; invalid or grid-saturating inputs select 1.
 */
[[nodiscard]] constexpr int selectProjectionSplitK(const ProjectionSplitKInput& input) noexcept
{
    if(input.inputWidth <= 16 || input.outputWidth <= 0
       || input.referenceRows <= 0 || input.smCount <= 0)
    {
        return 1;
    }
    const auto tilesK{1 + (input.inputWidth - 1) / 16};
    const auto tilesN{static_cast<std::uint64_t>(1 + (input.outputWidth - 1) / 16)};
    const auto tilesM{static_cast<std::uint64_t>(1 + (input.referenceRows - 1) / 128)};
    const auto blocks{tilesN * tilesM};
    const auto sms{static_cast<std::uint64_t>(input.smCount)};
    if(2 * blocks > sms)
    {
        return 1;
    }
    return tilesK >= 4 && 4 * blocks <= sms ? 4 : 2;
}

} // namespace ml_bfw_1::layers

#endif // CUPHY_ML_BFW_PROJECTION_POLICY_H_INCLUDED_
