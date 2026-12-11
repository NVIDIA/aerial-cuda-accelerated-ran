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

#include "sls_chan_isac_selection.hpp"

#include <cstdio>
#include <string>
#include <string_view>

namespace {
using gpu3gppchan::detail::IsacTargetDelayPath;
using gpu3gppchan::detail::selectIsacTargetDelayBins;
using gpu3gppchan::detail::selectIsacTargetModelPaths;

/** Fail with the case's diagnostic when an expected result differs.
 * @param[in] condition Expected property.
 * @param[in] message Failure description.
 * @throws std::runtime_error If the property does not hold.
 */
void require(bool condition, std::string_view message)
{
    if (!condition) throw std::runtime_error(std::string{message});
}

/** Check that a capacity violation is rejected by the real selector.
 * @param[in] operation Selector invocation with an impossible capacity.
 * @param[in] message Failure description.
 * @throws std::runtime_error If no capacity exception is raised.
 */
template <typename Operation>
void requireOverflow(Operation operation, std::string_view message)
{
    bool rejected = false;
    try { operation(); }
    catch (const std::overflow_error&) { rejected = true; }
    require(rejected, message);
}

/** Check target-wide 10 dB thresholds, equality, stable order and required LOS. */
void modelPruning()
{
    struct Path final {
        std::uint32_t id{};
        std::size_t link_idx{};
        float path_power{};
        bool incident_specular{};
        bool scattered_specular{};
    };
    // Links 0/1 are SPSTs of target 12; links 2/3 belong to target 91.
    const std::vector<std::uint32_t> targetIds{12, 12, 91, 91};
    const std::vector<Path> paths{
        {0, 0, 100.0f, false, false}, {1, 1, 10.0f, false, false},
        {2, 1, 9.0f, false, false}, {3, 1, 0.001f, true, true},
        {4, 1, 0.001f, true, false}, {5, 2, 1.0f, false, false},
        {6, 3, 0.1f, false, false}, {7, 3, 0.09f, false, false}};
    const auto model = selectIsacTargetModelPaths(paths,
        [&](const Path& path) { return targetIds[path.link_idx]; }, 10.0f);
    std::vector<std::uint32_t> ids;
    for (const auto& path : model) ids.push_back(path.id);
    require(ids == std::vector<std::uint32_t>{0, 1, 3, 5, 6},
        "Model pruning must use each target's maximum across SPSTs and preserve only full LOS-LOS");
    require(paths.size() == 8 && paths[2].path_power == 9.0f,
        "Model selection mutated input candidates");
    require(selectIsacTargetModelPaths(std::vector<Path>{},
        [](const Path&) { return 0u; }, 10.0f).empty(), "Empty model did not remain empty");

    // Capacity may omit three surviving bins; calibration's five paths remain.
    std::vector<IsacTargetDelayPath> packed;
    for (const auto& path : model) {
        packed.push_back({static_cast<std::uint16_t>(path.id), static_cast<double>(path.path_power),
                          path.incident_specular && path.scattered_specular});
    }
    require(selectIsacTargetDelayBins(packed, 2, 0, {}).delays ==
        std::vector<std::uint16_t>{0, 3}, "Capacity did not retain LOS before the strongest diffuse bin");
    require(model.size() == 5 && model.back().path_power == 0.1f,
        "Sparse packing changed the independent model/calibration path set");
}

/** Check bin power sums, ranking, deterministic ties and required LOS collisions. */
void collisionsAndRanking()
{
    const auto collision = selectIsacTargetDelayBins({{10, 3, false}, {20, 5, false},
        {10, 3, false}}, 1, 0, {});
    require(collision.delays == std::vector<std::uint16_t>{10},
        "Colliding paths must be ranked by their summed power");
    require(collision.candidateBinCount == 2 && collision.totalExpectedPower == 11 &&
        collision.discardedExpectedPower == 5, "Capacity diagnostics lost or renormalized path power");
    const auto scaled = selectIsacTargetDelayBins({{10, 3, false, 2}, {20, 9, false},
        {10, 1, false, 4}}, 1, 0, {});
    require(scaled.delays == std::vector<std::uint16_t>{10} && scaled.totalExpectedPower == 19 &&
        scaled.discardedExpectedPower == 9, "Collision ranking did not include each link's pathloss scale");
    require(selectIsacTargetDelayBins({{9, 2, false}, {4, 2, false}}, 1, 0, {}).delays ==
        std::vector<std::uint16_t>{4}, "Equal-power bins must use the lower delay");
    require(selectIsacTargetDelayBins({{7, 0.01, true}, {7, 0.02, true},
        {2, 100, false}}, 1, 0, {}).delays == std::vector<std::uint16_t>{7},
        "Colliding LOS components should consume one required bin");
}

/** Check free shared bins, reserved private capacity and impossible LOS budgets. */
void backgroundCapacity()
{
    const std::vector<IsacTargetDelayPath> paths{
        {10, 1, false}, {20, 1, false}, {30, 1, false},
        {40, 4, false}, {50, 100, false}, {60, 0.001, true}};
    const auto shared = selectIsacTargetDelayBins(paths, 4, 3, {30, 10, 20, 10});
    require(shared.delays == std::vector<std::uint16_t>{10, 20, 30, 60},
        "Shared background bins consumed private target capacity");
    require(shared.discardedExpectedPower == 104, "Incorrect omitted private-bin power");
    require(selectIsacTargetDelayBins(paths, 4, 2, {}).delays ==
        std::vector<std::uint16_t>{50, 60}, "Unmaterialized background reserve was ignored");
    require(selectIsacTargetDelayBins({{10, 1, true}, {20, 1, true}}, 2, 2, {10, 20}).delays ==
        std::vector<std::uint16_t>{10, 20}, "Shared LOS bins should fit with zero private capacity");
    requireOverflow([] { (void)selectIsacTargetDelayBins({}, 2, 3, {}); },
        "Background reserve larger than the output was accepted");
    requireOverflow([] { (void)selectIsacTargetDelayBins({}, 2, 1, {10, 20}); },
        "Materialized background exceeded its reserved extent");
    requireOverflow([] { (void)selectIsacTargetDelayBins(
        {{10, 1, true}, {20, 2, true}}, 1, 0, {}); },
        "Insufficient capacity silently discarded a required LOS component");
    const auto empty = selectIsacTargetDelayBins({}, 4, 3, {10, 20, 30});
    require(empty.delays.empty() && empty.candidateBinCount == 0 && empty.totalExpectedPower == 0,
        "Empty model produced target output or diagnostics");
}
} // namespace

/** Run pure selection regressions without loading CUDA or constructing a simulator.
 * @return Zero on success, one with a diagnostic on failure.
 */
int main()
{
    try {
        modelPruning();
        collisionsAndRanking();
        backgroundCapacity();
        std::puts("ISAC model and sparse-CIR selection regressions passed");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
