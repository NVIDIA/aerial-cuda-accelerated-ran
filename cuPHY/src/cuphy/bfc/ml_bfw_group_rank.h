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

/**
 * Per-UE rank recovery for an ML-based BFW group.
 *
 * Split out of ml_based_bfw_module.cpp so it can be tested on its own. It
 * decides both whether a group is offered to the ML path at all and what shape
 * the library is told it has, and its fallback is the only thing standing
 * between a caller that numbers its layers differently and a wrong rank, so it
 * is worth more than a read-through.
 */

#ifndef CUPHY_ML_BFW_GROUP_RANK_H
#define CUPHY_ML_BFW_GROUP_RANK_H

#include "cuphy.h"

#include <algorithm>
#include <array>
#include <cstdint>

namespace cuphy::mlbf {

/** Widest per-UE rank the ML-based BFW layout can express. */
inline constexpr int kMaxGroupRank = 4;

/** 1, 2 or 4: the narrowest per-UE stream block that holds `rank`. */
[[nodiscard]] inline int blockWidth(int rank) noexcept
{
    return rank <= 1 ? 1 : (rank <= 2 ? 2 : 4);
}

/**
 * Per-UE ranks for a group, from the per-layer UE layer indices.
 *
 * @param[in] group The caller's UE group; pBfLayerPrm must hold nBfLayers entries.
 * @param[out] ranks Filled with nBfUes entries and zeroed beyond them.
 * @return the widest rank present, or 0 when the group cannot be described.
 *
 * cuphyBfwLayerPrm_t::ueLayerIndex is the layer's index WITHIN its UE, so a
 * UE-major layer list restarts it at zero on every UE boundary and the per-UE
 * ranks follow from where those restarts fall. Reading them out of the existing
 * field is what lets a non-uniform group through without adding one to cuPHY's
 * own BFW parameter structs, which every other BFW path shares.
 *
 * The derivation is self-checking, and has to be: it is believed only when the
 * restarts produce exactly nBfUes UEs and the indices inside each UE count up
 * from zero without a gap or a repeat. A caller that numbered its layers
 * globally, or left the field zeroed on a rank-2 group, disagrees with nBfUes
 * and falls back to the uniform rule -- the only rule that existed before, so
 * such a caller is read exactly as it always was.
 *
 * 0 is returned when neither works, which is a group the ML path declines.
 * The host capability check may route an unsupported topology to rZF before
 * setup, provided rZF can serve the complete invocation.
 */
template <std::size_t Capacity>
[[nodiscard]] inline int deriveGroupRanks(const cuphyBfwUeGrpPrm_t& group,
                                          std::array<uint8_t, Capacity>& ranks) noexcept
{
    ranks.fill(0);
    if(group.nBfUes == 0 || group.nBfLayers == 0)
    {
        return 0;
    }
    if(static_cast<std::size_t>(group.nBfUes) > Capacity)
    {
        return 0;
    }
    if(group.pBfLayerPrm == nullptr)
    {
        return 0;
    }

    // Whether the field READS as a per-UE index is a separate question from
    // whether the shape it names can be served, and the two must not be
    // conflated. Only the first licenses the uniform fallback: if the indices are
    // a coherent per-UE numbering, they are the truth about the group, and a
    // truth this layout cannot express has to be declined rather than replaced by
    // a divisible shape the caller never asked for. Reading {5,3} as {4,4} would
    // solve eight layers as two rank-4 UEs and report success.
    uint32_t ue = 0;
    bool perUeIndex = true;
    for(uint32_t layer = 0; layer < group.nBfLayers; ++layer)
    {
        const uint8_t within = group.pBfLayerPrm[layer].ueLayerIndex;
        if(within == 0)
        {
            if(layer != 0)
            {
                ++ue;
            }
            // More UE boundaries than the group declares.
            if(ue >= group.nBfUes)
            {
                perUeIndex = false;
                break;
            }
        }
        // A gap or a repeat inside a UE.
        else if(within != ranks[ue])
        {
            perUeIndex = false;
            break;
        }
        ++ranks[ue];
    }
    // Fewer UE boundaries than declared counts as incoherent too, which is the
    // global-numbering case: 0,1,2,3 on a group declaring 2 UEs.
    perUeIndex = perUeIndex && ue + 1 == group.nBfUes;

    if(perUeIndex)
    {
        int widest = 0;
        for(uint32_t u = 0; u < group.nBfUes; ++u)
        {
            widest = std::max(widest, static_cast<int>(ranks[u]));
        }
        if(widest > kMaxGroupRank)
        {
            ranks.fill(0);
            return 0;
        }
        return widest;
    }

    // The uniform fallback: the field is not a per-UE index, so the group is read
    // by the only rule that existed before it was consulted.
    ranks.fill(0);
    if(group.nBfLayers % group.nBfUes != 0)
    {
        return 0;
    }
    const int rank = group.nBfLayers / group.nBfUes;
    if(rank > kMaxGroupRank)
    {
        return 0;
    }
    for(uint32_t u = 0; u < group.nBfUes; ++u)
    {
        ranks[u] = static_cast<uint8_t>(rank);
    }
    return rank;
}

} // namespace cuphy::mlbf

#endif // CUPHY_ML_BFW_GROUP_RANK_H
