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

#ifndef GPU3GPPCHAN_SLS_CHAN_ISAC_SELECTION_HPP
#define GPU3GPPCHAN_SLS_CHAN_ISAC_SELECTION_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace gpu3gppchan::detail {

/** Select model paths per target across SPSTs, independently of CIR packing.
 * @param[in] candidates Coupled paths in stable generation order.
 * @param[in] targetForPath Maps each path to its sensing target ID.
 * @param[in] dropThresholdDb Relative power threshold in dB below that target's maximum.
 * @return Model-surviving paths, retaining LOS-LOS paths unconditionally.
 */
template <typename Path, typename TargetForPath>
[[nodiscard]] std::vector<Path> selectIsacTargetModelPaths(
    const std::vector<Path>& candidates, TargetForPath targetForPath,
    float dropThresholdDb)
{
    std::unordered_map<std::uint32_t, float> maxPowerByTarget;
    for (const auto& path : candidates) {
        auto& maximum = maxPowerByTarget[targetForPath(path)];
        maximum = std::max(maximum, path.path_power);
    }
    const float relativeThreshold = std::pow(10.0f, -dropThresholdDb / 10.0f);
    std::vector<Path> survivingPaths;
    survivingPaths.reserve(candidates.size());
    for (const auto& path : candidates) {
        const float threshold = maxPowerByTarget.at(targetForPath(path)) * relativeThreshold;
        if ((path.incident_specular && path.scattered_specular) || path.path_power >= threshold) {
            survivingPaths.push_back(path);
        }
    }
    return survivingPaths;
}

/** One quantized model path, before collisions and sparse-CIR capacity selection. */
struct IsacTargetDelayPath final {
    std::uint16_t delay{};  //!< Rounded delay in samples.
    double pathPower{};     //!< Pre-antenna model path power before pathloss.
    bool requiredLos{};     //!< True for a required LOS-LOS component.
    double pathlossScale{1.0}; //!< Enabled pathloss in linear power units.
};

/** Selected CIR bins and diagnostics; model/calibration paths remain unchanged. */
struct IsacTargetDelaySelection final {
    std::vector<std::uint16_t> delays; //!< Retained sample delays in ascending order.
    std::size_t candidateBinCount{};  //!< Unique delay bins before capacity selection.
    double totalExpectedPower{};     //!< Power of every candidate delay bin.
    double discardedExpectedPower{}; //!< Omitted power, without renormalization.
};

/** Select sparse target CIR bins after model pruning, combining colliding powers.
 * @param[in] paths Quantized model-surviving target paths.
 * @param[in] maxTaps Combined output and target-buffer capacity in delay bins.
 * @param[in] backgroundReserve Bins reserved for background output.
 * @param[in] backgroundDelays Existing background sample delays; shared bins cost no extra capacity.
 * @return Retained delays and power diagnostics; LOS precedes power, then delay breaks ties.
 * @throws std::overflow_error If background or required LOS bins exceed capacity.
 */
[[nodiscard]] inline IsacTargetDelaySelection selectIsacTargetDelayBins(
    const std::vector<IsacTargetDelayPath>& paths, std::uint32_t maxTaps,
    std::uint32_t backgroundReserve, std::vector<std::uint16_t> backgroundDelays)
{
    std::sort(backgroundDelays.begin(), backgroundDelays.end());
    backgroundDelays.erase(std::unique(backgroundDelays.begin(), backgroundDelays.end()),
                           backgroundDelays.end());
    if (backgroundReserve > maxTaps || backgroundDelays.size() > backgroundReserve) {
        throw std::overflow_error("ISAC background exceeds the combined CIR capacity");
    }
    struct DelayBin final {
        std::uint16_t delay{};
        double expectedPower{};
        bool requiredLos{};
    };
    std::map<std::uint16_t, DelayBin> binsByDelay;
    for (const auto& path : paths) {
        auto& bin = binsByDelay[path.delay];
        bin.delay = path.delay;
        bin.expectedPower += path.pathPower * path.pathlossScale;
        bin.requiredLos = bin.requiredLos || path.requiredLos;
    }
    std::vector<DelayBin> rankedBins;
    rankedBins.reserve(binsByDelay.size());
    for (const auto& entry : binsByDelay) {
        rankedBins.push_back(entry.second);
    }
    std::sort(rankedBins.begin(), rankedBins.end(), [](const auto& a, const auto& b) {
        if (a.requiredLos != b.requiredLos) return a.requiredLos;
        if (a.expectedPower != b.expectedPower) return a.expectedPower > b.expectedPower;
        return a.delay < b.delay;
    });
    const std::uint32_t privateTargetCapacity = maxTaps - backgroundReserve;
    std::uint32_t privateTargetCount = 0;
    IsacTargetDelaySelection selection;
    selection.candidateBinCount = rankedBins.size();
    selection.delays.reserve(std::min(rankedBins.size(), static_cast<std::size_t>(maxTaps)));
    for (const auto& bin : rankedBins) {
        selection.totalExpectedPower += bin.expectedPower;
        const bool sharesBackground = std::binary_search(
            backgroundDelays.begin(), backgroundDelays.end(), bin.delay);
        if (sharesBackground || privateTargetCount < privateTargetCapacity) {
            selection.delays.push_back(bin.delay);
            if (!sharesBackground) ++privateTargetCount;
        } else {
            if (bin.requiredLos) {
                throw std::overflow_error("ISAC CIR capacity cannot preserve all LOS-LOS components");
            }
            selection.discardedExpectedPower += bin.expectedPower;
        }
    }
    std::sort(selection.delays.begin(), selection.delays.end());
    if (selection.delays.size() > maxTaps) {
        throw std::overflow_error("ISAC target delay-bin count exceeds its CIR capacity");
    }
    return selection;
}

} // namespace gpu3gppchan::detail

#endif // GPU3GPPCHAN_SLS_CHAN_ISAC_SELECTION_HPP
