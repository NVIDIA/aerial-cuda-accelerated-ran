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

#ifndef CUPHY_ML_BFW_GRAPH_SELECTION_H
#define CUPHY_ML_BFW_GRAPH_SELECTION_H

#include <cstdint>

namespace cuphy::mlbf
{

/**
 * Find the narrowest fitting canvas, then its smallest UE extent.
 * @tparam Graphs Range with value_type exposing canvas, rank and nBfUes.
 * @param[in] graphs Captured graph records; no storage is changed.
 * @param[in] width Widest requested per-UE stream block.
 * @param[in] nBfUes Widest requested UE extent.
 * @return A borrowed record, or nullptr if no canvas fits. Fused records are ignored.
 */
template <typename Graphs>
[[nodiscard]] const typename Graphs::value_type* findCanvasGraph(
    const Graphs& graphs, uint16_t width, uint16_t nBfUes) noexcept
{
    const typename Graphs::value_type* best = nullptr;
    for(const auto& point : graphs)
    {
        if(!point.canvas || point.rank < width || point.nBfUes < nBfUes)
        {
            continue;
        }
        if(best == nullptr || point.rank < best->rank
           || (point.rank == best->rank && point.nBfUes < best->nBfUes))
        {
            best = &point;
        }
    }
    return best;
}

} // namespace cuphy::mlbf

#endif // CUPHY_ML_BFW_GRAPH_SELECTION_H
