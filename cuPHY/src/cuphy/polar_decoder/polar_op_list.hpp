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

#ifndef POLAR_OP_LIST_HPP
#define POLAR_OP_LIST_HPP

#include <cstdint>

// Shared definition of an operation-list entry, so the producer
// (comp_cwTreeTypes.cu), the two decoders (polar_decoder.cu) and the host
// reference (polar_op_list_host.hpp) cannot disagree about what is in them.
// Where the two lists sit in the codeword-tree buffer is PolarCwTreeLayout's
// business (polar_cw_tree_layout.hpp); this header is about their contents.
//
// A list holds one byte per visited node, in leaf order, packing the node's
// stage and its class:
//
//      bit   7    6    5    4    3    2    1    0
//          +-------------------+------------------+
//          |       class       |      stage       |
//          +-------------------+------------------+
//                bits[7:4]          bits[3:0]
//
//   stage  the node spans 1 << stage leaves, so 0..9 at the largest N (1024),
//          which is why the class takes the whole upper nibble rather than the
//          three bits its values need
//   class  PolarNodeClass, which decides the node decoder to run; the values
//          below reach 6, so bit 7 reads back 0 today

namespace cuphy {
namespace polar {

// Class of a pruned-tree node. Values 0-3 are the node types the tree-types
// region already carries; 4-6 exist only in the class pass that the operation
// lists are emitted from. The four fusible classes carry their names from the
// fast-SSC literature, and each is what a decoder's node handler is named for.
enum class PolarNodeClass : uint8_t
{
    rate0         = 0, // every leaf frozen               -> R0_decoder
    rate1         = 1, // every leaf an information bit   -> R1_decoder
    parityLeaf    = 2, // PC-polar parity leaf; decodes like a hard-decision leaf
    mixed         = 3, // none of the above, so not fusible: descend
    rep           = 4, // repetition: every leaf frozen but the last  -> REP_decoder
    spc           = 5, // single parity check: every leaf info but the first -> SPC_decoder
    hasParityLeaf = 6, // holds a parity leaf, which blocks fusion above it
};

// Pack a visited node into its entry byte, and read the two fields back.
[[nodiscard]] constexpr uint8_t makeOpEntry(uint8_t stage, PolarNodeClass nodeClass) noexcept
{
    return static_cast<uint8_t>((static_cast<uint8_t>(nodeClass) << 4) | (stage & 0x0Fu));
}

[[nodiscard]] constexpr uint8_t opEntryStage(uint8_t entry) noexcept
{
    return entry & 0x0Fu;
}

[[nodiscard]] constexpr PolarNodeClass opEntryClass(uint8_t entry) noexcept
{
    return static_cast<PolarNodeClass>(entry >> 4);
}

} // namespace polar
} // namespace cuphy

#endif // POLAR_OP_LIST_HPP
