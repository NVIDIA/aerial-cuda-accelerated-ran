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

#ifndef GPU3GPPCHAN_SLS_CHAN_MODEL_MATH_CUH_INCLUDED_
#define GPU3GPPCHAN_SLS_CHAN_MODEL_MATH_CUH_INCLUDED_

#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>
#include "../gpu3gppchanDataset.hpp"

namespace gpu3gppchan::detail {

inline constexpr float aerialRmaFastFadingHeightMeters{10.0f};
inline constexpr float aerialUrbanFastFadingHeightMeters{22.5f};
inline constexpr float aerialAlternative3LosKDb{15.0f};

[[nodiscard]] __host__ __device__ constexpr float aerialFastFadingHeightMeters(
    const Scenario scenario) noexcept
{
    return scenario == Scenario::RMa ? aerialRmaFastFadingHeightMeters :
        aerialUrbanFastFadingHeightMeters;
}

[[nodiscard]] __host__ __device__ inline std::uint64_t mixRandomKey(std::uint64_t key) noexcept
{
    key = (key ^ (key >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    key = (key ^ (key >> 27U)) * 0x94d049bb133111ebULL;
    return key ^ (key >> 31U);
}

// Table 7.4.3-3 is link-specific; co-sited sectors use the same site/UT key.
[[nodiscard]] __host__ __device__ inline float legacyO2iLinkLoss(
    std::uint32_t seed, std::uint32_t drop, std::uint32_t site, std::uint32_t ut) noexcept
{
    const auto experiment = (static_cast<std::uint64_t>(drop) << 32U) | seed;
    const auto link = (static_cast<std::uint64_t>(site) << 32U) | ut;
    const auto bits = mixRandomKey(mixRandomKey(experiment ^ 0x4f32494c45474143ULL) ^ link);
    const float uniform = (static_cast<float>(bits >> 40U) + 0.5f) * (1.0f / 16777216.0f);
    return 20.0f + 12.5f * uniform;
}

// TR 38.901 Table 7.4.1-1; distance and frequency are in metres and GHz.
[[nodiscard]] __host__ __device__ inline float rmaLosPathloss(
    float d2d, float d3d, float hBs, float hUt, float frequencyGhz)
{
    constexpr float buildingHeight = 5.0f;
    const float breakpoint = 2.0f * static_cast<float>(M_PI) * hBs * hUt * frequencyGhz / 0.3f;
    const float distance = d2d <= breakpoint ? d3d : breakpoint;
    const float pl1 = 20.0f * log10f(40.0f * static_cast<float>(M_PI) * distance * frequencyGhz / 3.0f) +
        fminf(0.03f * powf(buildingHeight, 1.72f), 10.0f) * log10f(distance) -
        fminf(0.044f * powf(buildingHeight, 1.72f), 14.77f) +
        0.002f * log10f(buildingHeight) * distance;
    return d2d <= breakpoint ? pl1 : pl1 + 40.0f * log10f(d3d / breakpoint);
}

[[nodiscard]] __host__ __device__ inline float umiLosMeanLgZsd(float distance, float hUt, float hBs)
{
    return fmaxf(-0.21f, -14.8f * distance / 1000.0f + 0.01f * fabsf(hUt - hBs) + 0.83f);
}

[[nodiscard]] __host__ __device__ inline float rmaZodOffsetDegrees(float distance)
{
    return (atanf(31.5f / distance) - atanf(33.5f / distance)) *
        (180.0f / static_cast<float>(M_PI));
}

struct ZenithParameters final {
    float meanLgZsd{};
    float sigmaLgZsd{};
    float offsetZodDegrees{};
};

[[nodiscard]] __host__ __device__ inline ZenithParameters rmaZenithParameters(
    float distance, float height, bool isLos, bool isIndoor)
{
    if (isLos && !isIndoor) {
        return {fmaxf(-1.0f, -0.17f * distance / 1000.0f - 0.01f * (height - 1.5f) + 0.22f),
                0.34f, 0.0f};
    }
    return {fmaxf(-1.0f, -0.19f * distance / 1000.0f - 0.01f * (height - 1.5f) + 0.28f),
            0.30f, rmaZodOffsetDegrees(distance)};
}

inline constexpr float RMA_CLUSTER_DELAY_SPREAD_NS = 3.91f;

struct ElementPosition final {
    float y{};
    float z{};
};

// Polarization, column, row, horizontal panel, vertical panel (fastest first).
[[nodiscard]] __host__ __device__ inline ElementPosition antennaElementPosition(
    const AntPanelConfig& panel, std::uint32_t antennaIndex)
{
    const auto element = antennaIndex / panel.antSize[4];
    const auto column = element % panel.antSize[3];
    const auto row = (element / panel.antSize[3]) % panel.antSize[2];
    const auto panelIndex = element / (panel.antSize[2] * panel.antSize[3]);
    const auto horizontalPanel = panelIndex % panel.antSize[1];
    const auto verticalPanel = panelIndex / panel.antSize[1];
    return {static_cast<float>(column) * panel.antSpacing[2] + static_cast<float>(horizontalPanel) * panel.antSpacing[0],
            static_cast<float>(row) * panel.antSpacing[3] + static_cast<float>(verticalPanel) * panel.antSpacing[1]};
}

} // namespace gpu3gppchan::detail
#endif
