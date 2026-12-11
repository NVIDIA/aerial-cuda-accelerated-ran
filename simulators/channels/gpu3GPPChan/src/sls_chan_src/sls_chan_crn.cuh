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

#ifndef GPU3GPPCHAN_SLS_CHAN_CRN_CUH_INCLUDED_
#define GPU3GPPCHAN_SLS_CHAN_CRN_CUH_INCLUDED_

#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>
#include <cuda.h>
#include <cuda_runtime.h>

namespace gpu3gppchan::detail {

enum class CrnCategory : std::uint32_t { nlos, los, indoor };
enum class CrnSpatialConsistency : std::uint8_t {
    independentLinks,
    sharedFloors,
    independentFloors
};

inline constexpr std::uint64_t DEFAULT_GPU_FFT_MEMORY_BUDGET_BYTES = 32ULL * 1024 * 1024 * 1024;

// Classify handle identities without constructing or submitting default streams.
[[nodiscard]] inline bool isImplicitCrnStreamHandle(std::uintptr_t handle) noexcept
{
    return handle == 0 || handle == reinterpret_cast<std::uintptr_t>(CU_STREAM_LEGACY) ||
        handle == reinterpret_cast<std::uintptr_t>(CU_STREAM_PER_THREAD);
}

// Named construction inputs; SpatialCrnFields validates them before use.
struct CrnConfig final {
    float minX{};
    float maxX{};
    float minY{};
    float maxY{};
    std::uint32_t sites{};
    std::array<std::vector<float>, 3> distances{}; //!< NLOS, LOS, indoor parameter distances.
    std::uint32_t seed{};
    bool cpuOnly{};
    CUstream stream{};
    CrnSpatialConsistency consistency{CrnSpatialConsistency::independentFloors};
    std::uint32_t linkPointCount{};
    std::uint64_t gpuFftMemoryBudgetBytes{DEFAULT_GPU_FFT_MEMORY_BUDGET_BYTES};
};

// Built-in terrestrial deployments use 3 m floors, with UT height 1.5 m
// above the floor. External indoor coordinates use the same height convention.
[[nodiscard]] __host__ __device__ inline int indoorFloor(float height) noexcept
{
    return static_cast<int>(floorf(height / 3.0f));
}

// A field's logical identity is independent of generation order and launch shape.
// Site: 16 bits, floor: 11 bits, category: 2 bits, parameter: 3 bits.
[[nodiscard]] __host__ __device__ inline std::uint32_t crnFieldId(
    std::uint32_t site, std::uint32_t floor, CrnCategory category, std::uint32_t parameter) noexcept
{
    return (site << 16U) | (floor << 5U) |
        (static_cast<std::uint32_t>(category) << 3U) | parameter;
}

[[nodiscard]] __host__ __device__ inline std::uint64_t crnNoiseSequence(
    std::uint32_t field, std::uint32_t point) noexcept
{
    return (static_cast<std::uint64_t>(field) << 32U) | point;
}

// Category 3 is reserved for the advancing link RNG, outside all field IDs.
[[nodiscard]] __host__ __device__ inline std::uint64_t linkNoiseSequence(std::uint32_t point) noexcept
{
    return (std::uint64_t{0xffffffffU} << 32U) | point;
}

struct CrnMemoryUsage final {
    std::uint64_t fieldBytes{};
    std::uint64_t workspaceBytes{}; //!< Retained FFT storage; zero outside regeneration.
    std::uint64_t metadataBytes{};
    std::uint64_t pinnedHostBytes{};
    std::uint64_t generationWorkspaceBytes{}; //!< Fixed buffers before generation; includes actual FFT scratch afterward.
                                             //!< Temporary storage is released before generation returns.
};

struct CrnView final {
    const float* const* grids{};
    const int* floors{};
    const float* distances{};
    std::uint32_t floorCount{};
    std::uint32_t nx{};
    std::uint32_t ny{};
    std::uint32_t losCount{};
    std::uint32_t nlosCount{};
    std::uint32_t indoorCount{};
    std::uint32_t linkPointCount{};
    float minX{};
    float minY{};
    CrnSpatialConsistency consistency{CrnSpatialConsistency::independentFloors};

    // Host callers validate floors before submission. Return NaN if an unchecked
    // level-2 request has an invalid height or no prepared floor; never alias layer 0.
    [[nodiscard]] __host__ __device__ float sample(std::uint32_t site, CrnCategory category,
        float height, std::uint32_t parameter, float x, float y,
        std::uint32_t linkPoint = 0) const noexcept
    {
        std::uint32_t layer = 0;
        if (category == CrnCategory::indoor && consistency == CrnSpatialConsistency::independentFloors) {
            if (!(height >= 0.0f && height < 6144.0f)) { return nanf(""); }
            const int floor = indoorFloor(height);
            layer = floorCount;
            for (std::uint32_t i = 0; i < floorCount; ++i) {
                if (floors[i] == floor) { layer = i; break; }
            }
            if (layer == floorCount) { return nanf(""); }
        }
        const auto perSite = losCount + nlosCount + indoorCount * floorCount;
        const auto offset = category == CrnCategory::los ? 0U :
            category == CrnCategory::nlos ? losCount : losCount + nlosCount + layer * indoorCount;
        const auto index = site * perSite + offset + parameter;
        const float* grid = grids[index];
        if (consistency == CrnSpatialConsistency::independentLinks) { return grid[linkPoint]; }
        const float gx = fminf(fmaxf(x - minX, 0.0f), static_cast<float>(nx - 1));
        const float gy = fminf(fmaxf(y - minY, 0.0f), static_cast<float>(ny - 1));
        const auto x0 = static_cast<std::uint32_t>(floorf(gx));
        const auto y0 = static_cast<std::uint32_t>(floorf(gy));
        const auto x1 = x0 + 1 < nx ? x0 + 1 : x0;
        const auto y1 = y0 + 1 < ny ? y0 + 1 : y0;
        const float dx = gx - static_cast<float>(x0);
        const float dy = gy - static_cast<float>(y0);
        const float a = grid[y0 * nx + x0] * (1.0f - dx) + grid[y0 * nx + x1] * dx;
        const float b = grid[y1 * nx + x0] * (1.0f - dx) + grid[y1 * nx + x1] * dx;
        const float distance = distances[index];
        const float c1 = distance > 0.0f ? expf(-1.0f / distance) : 0.0f;
        const float c2 = distance > 0.0f ? expf(-1.4142135623730951f / distance) : 0.0f;
        const float xx = (1.0f - dx) * (1.0f - dx) + dx * dx;
        const float yy = (1.0f - dy) * (1.0f - dy) + dy * dy;
        const float xy = dx * (1.0f - dx);
        const float yx = dy * (1.0f - dy);
        const float variance = xx * yy + 2.0f * (xy * yy + yx * xx) * c1 + 4.0f * xy * yx * c2;
        return (a * (1.0f - dy) + b * dy) / sqrtf(variance);
    }
};

// Owns fields; FFT resources exist only during generation. Configuration/reset
// work is outside CIR/CFR execution; GPU work stays on the caller's stream and
// completes before return.
class SpatialCrnFields final {
public:
    explicit SpatialCrnFields(CrnConfig config);
    ~SpatialCrnFields() noexcept;
    SpatialCrnFields(const SpatialCrnFields&) = delete;
    SpatialCrnFields& operator=(const SpatialCrnFields&) = delete;
    SpatialCrnFields(SpatialCrnFields&&) = delete;
    SpatialCrnFields& operator=(SpatialCrnFields&&) = delete;

    // Prepare every indoor floor before channel updates; this may allocate and
    // regenerate fields. Sampling and validation never grow the field banks.
    // GPU generation requires an explicit stream; sizing-only construction does not.
    void regenerate(std::uint32_t drop, const std::vector<int>& floors);
    void validateFloor(float height) const;
    [[nodiscard]] std::array<float, 8> sample(std::uint32_t site, CrnCategory category,
        float height, float x, float y, std::uint32_t linkPoint = 0) const;
    [[nodiscard]] CrnView deviceView() const;
    [[nodiscard]] CrnMemoryUsage memoryUsage() const noexcept;

private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace gpu3gppchan::detail
#endif
