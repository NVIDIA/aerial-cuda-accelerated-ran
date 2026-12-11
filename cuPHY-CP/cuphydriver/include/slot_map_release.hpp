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

#ifndef SLOT_MAP_RELEASE_HPP
#define SLOT_MAP_RELEASE_HPP

#include <concepts>

namespace nv {

/**
 * A channel aggregator that can be returned to its pool.
 *
 * Templated on the aggregator rather than taking a common base so a unit test
 * can drive the helpers below with a recording fake: the real aggregators need a
 * device to construct.
 */
template <typename T>
concept ReleasableAggregator = requires(T& aggr) {
    aggr.cleanup();
    aggr.release();
};

/**
 * Whether any of the given aggregators is still attached.
 *
 * Kept apart from the caller's cell-count test because the two say different
 * things. An empty cell list with nothing attached is a routine slot carrying
 * beamforming weights and no downlink cells, not an anomaly, so a report
 * conditioned on the cell count alone would fire on a normal slot shape every
 * time it occurs.
 *
 * @param[in] aggrs Aggregator pointers to examine.
 * @return Whether at least one is non-null.
 */
template <typename... Aggrs>
[[nodiscard]] bool anyAttached(const Aggrs*... aggrs) noexcept
{
    return (... || (aggrs != nullptr));
}

/**
 * Return one attached aggregator to its pool and clear the slot map's pointer.
 *
 * Runs whether or not the slot carried cells. An aggregator left attached to a
 * cell-less slot map would otherwise never come back to its pool while the map
 * itself is recycled, so the pool would be one object shallower for the life of
 * the process. Reporting that case is the caller's job, because it holds every
 * pointer at once and can say so in a single diagnostic.
 *
 * Calling this twice on the same pointer is harmless: the first call nulls it and
 * the second returns immediately.
 *
 * @param[in,out] aggr Aggregator to release; null on return.
 */
template <ReleasableAggregator Aggr>
void releaseAttached(Aggr*& aggr)
{
    if (aggr == nullptr)
    {
        return;
    }
    aggr->cleanup();
    aggr->release();
    aggr = nullptr;
}

/**
 * Run the once-per-release timing dump, at most once.
 *
 * Two independent conditions want the dump — the slot carrying cells, and a
 * beamforming-weights aggregator being attached — and either can occur without
 * the other. The flag is what keeps that to one call rather than two.
 *
 * @param[in,out] already_printed Set by the first call; consulted afterwards.
 * @param[in]     print           The timing dump.
 */
template <std::invocable<> Print>
void printTimesOnce(bool& already_printed, Print&& print)
{
    if (already_printed)
    {
        return;
    }
    print();
    already_printed = true;
}

} // namespace nv

#endif // SLOT_MAP_RELEASE_HPP
