/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#ifndef POLAR_OP_LIST_HOST_HPP
#define POLAR_OP_LIST_HOST_HPP

#include "polar_op_list.hpp"

#include <bit>
#include <cstdint>
#include <vector>

// Host reference for the polar successive-cancellation traversal operation lists.
//
// This is the single source of truth that mirrors the compCwTreeTypes device
// kernel (comp_cwTreeTypes.cu) opList emission. The component example and the
// unit-test fixture both call these instead of re-implementing the algorithm, so
// the three no longer drift; a dedicated unit test byte-compares the device
// kernel output against this reference.
//
// `treeTypes` holds the pruned binary tree for a length-N (power-of-two)
// codeword: internal node types at [2, N), the N leaf types at [N, 2N) -- the
// tree-types region of the buffer described in polar_cw_tree_layout.hpp. Node
// types are 0 = frozen, 1 = info, 2 = parity, 3 = mixed. Each returned byte is
// one visited node in leaf order, packed by makeOpEntry
// (polar_op_list.hpp).
namespace cuphy {
namespace polar {

// Fast-SSC opList: REP subtrees (all leaves frozen except the last, class 4)
// and SPC subtrees (all info except the first, class 5) stay fused as single
// entries. Parity leaves (class 6) block fusion and decode as type-2 leaves.
// `fuseSpc` selects between the two lists: the SC decoder's fuses SPC sub-trees,
// the list decoder's traverses them.
[[nodiscard]] inline std::vector<uint8_t> buildPolarClassOpList(const uint8_t* treeTypes, uint16_t N, bool fuseSpc)
{
    // N is a power of two, so the tree depth is the index of its set bit. Kept
    // as uint8_t to match the kernel's n_cw; the stages it bounds reach 9 at
    // the largest supported N.
    const uint8_t treeDepth = static_cast<uint8_t>(std::bit_width(N) - 1U);

    std::vector<PolarNodeClass> cls(2u * static_cast<size_t>(N), PolarNodeClass::rate0);
    for(uint32_t k = 0; k < N; k++)
    {
        const uint8_t t = treeTypes[N + k];
        cls[N + k] = (t == 2) ? PolarNodeClass::hasParityLeaf : static_cast<PolarNodeClass>(t);
    }
    for(uint16_t s = 1; s < treeDepth; s++)
    {
        const uint32_t rowStart = 1u << (treeDepth - s);
        for(uint32_t k = 0; k < rowStart; k++)
        {
            const PolarNodeClass cL = cls[2 * (rowStart + k)];
            const PolarNodeClass cR = cls[2 * (rowStart + k) + 1];
            PolarNodeClass       c;
            if(cL == PolarNodeClass::rate0 && cR == PolarNodeClass::rate0) { c = PolarNodeClass::rate0; }
            else if(cL == PolarNodeClass::rate1 && cR == PolarNodeClass::rate1) { c = PolarNodeClass::rate1; }
            else if(cL == PolarNodeClass::rate0 && ((s == 1 && cR == PolarNodeClass::rate1) || cR == PolarNodeClass::rep))
            {
                c = PolarNodeClass::rep;
            }
            else if(cR == PolarNodeClass::rate1 && ((s == 2 && cL == PolarNodeClass::rep) || cL == PolarNodeClass::spc))
            {
                c = PolarNodeClass::spc;
            }
            else { c = PolarNodeClass::mixed; }
            cls[rowStart + k] = c;
        }
    }

    std::vector<uint8_t> opList;
    opList.reserve(N);
    uint32_t j = 0;
    while(j < N)
    {
        const PolarNodeClass leafCls =
            (cls[N + j] == PolarNodeClass::hasParityLeaf) ? PolarNodeClass::parityLeaf : cls[N + j];
        uint8_t        stage = 0;
        PolarNodeClass c     = leafCls;
        while(stage < treeDepth - 1)
        {
            const PolarNodeClass pc = cls[(1u << (treeDepth - stage - 1)) + (j >> (stage + 1))];
            if(pc == PolarNodeClass::mixed || pc == PolarNodeClass::hasParityLeaf) { break; }
            c = pc;
            stage++;
        }
        if(!fuseSpc && (c == PolarNodeClass::spc))
        {
            c     = leafCls;
            stage = 0;
            while(stage < treeDepth - 1)
            {
                const PolarNodeClass pc = cls[(1u << (treeDepth - stage - 1)) + (j >> (stage + 1))];
                if(pc == PolarNodeClass::mixed || pc == PolarNodeClass::hasParityLeaf || pc == PolarNodeClass::spc)
                {
                    break;
                }
                c = pc;
                stage++;
            }
        }
        opList.push_back(makeOpEntry(stage, c));
        j += (1u << stage);
    }
    return opList;
}

// Operation list for the LIST decoder: REP sub-trees fused, SPC sub-trees left
// to be traversed. Mirrors the device emission at output offset 2*N.
[[nodiscard]] inline std::vector<uint8_t> buildPolarListOpList(const uint8_t* treeTypes, uint16_t N)
{
    return buildPolarClassOpList(treeTypes, N, false);
}

// Operation list for the SC decoder: REP and SPC sub-trees both fused.
// Mirrors the device emission at output offset 3*N.
[[nodiscard]] inline std::vector<uint8_t> buildPolarFssOpList(const uint8_t* treeTypes, uint16_t N)
{
    return buildPolarClassOpList(treeTypes, N, true);
}

} // namespace polar
} // namespace cuphy

#endif // POLAR_OP_LIST_HOST_HPP
