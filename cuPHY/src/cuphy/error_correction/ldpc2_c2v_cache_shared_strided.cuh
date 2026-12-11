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

#if !defined(LDPC2_C2V_CACHE_SHARED_STRIDED_CUH_INCLUDED_)
#define LDPC2_C2V_CACHE_SHARED_STRIDED_CUH_INCLUDED_

#include "ldpc2.cuh"

namespace ldpc2
{

////////////////////////////////////////////////////////////////////////
// c2v_cache_shared_strided
// Check to variable (C2V) messages are stored in shared memory.
// Assumes that all APP variables are in shared memory. Cached C2V data
// will be stored "after" the APP data.
// BG:              Base graph (1 or 2)
// NUM_SMEM_VNODES: Number of APP variable nodes in shared memory
// TC2V:            Check to variable node class
//
// This storage approach spreads the words of a c2V storage structure
// over multiple columns (assuming a column-major interpretation of the
// data).
//                    |<---  C2V data spread over multiple columns -->|
//          c2V "word":     0          1            2     ...
// ---------------------------------------------------------------------
// parity node 0      |     0    |    mb*Z    |    <-- offset from start
//      0      1      |     1    |  mb*Z + 1  |
//             2      |     2    |  mb*Z + 2  |
//             ...    |     |    |            |
//             Z-2    |     |    |            |
//             Z-1    |     v    |
// - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
// parity node 0      |     Z    | (mb+1)*Z   |
//      1      1      |   Z + 1  |(mb+1)*Z +1 |
//             2      |   Z + 2  |    ...     |
//             ...    |          |            |
//             Z-2    |          |            |
//             Z-1    |          |            |
//
// The distance (in words) between two words in the same row is given
// by (num_parity_nodes * Z)
// This layout avoid bank conflicts when loading c2v data. For BG1, it
// can also be used to slightly reduce shared memory requirements. The
// row degree of each of the first 4 nodes in BG1 is 19. The maximum
// row degree for the remaining rows is 10. If the c2v storage structure
// separates the sign values for columns after the 10th column (per row),
// then we can avoid storing (and loading) those values for parity nodes
// after the first 4.
//
//                                         sign bits for parity
//                                         nodes with row_degree > 10
//   0    [ word 0 ] [ word 1] [ word 2 ] [ word 3 ]
//   1    [ word 0 ] [ word 1] [ word 2 ] [ word 3 ]
//   2    [ word 0 ] [ word 1] [ word 2 ] [ word 3 ]
//   3    [ word 0 ] [ word 1] [ word 2 ] [ word 3 ]
//   4    [ word 0 ] [ word 1] [ word 2 ]
//   5    [ word 0 ] [ word 1] [ word 2 ]
//   6    [ word 0 ] [ word 1] [ word 2 ]
//   7    [ word 0 ] [ word 1] [ word 2 ]
//   8    [ word 0 ] [ word 1] [ word 2 ]
// ...

template <int BG,
          int Z,
          int NUM_SMEM_VNODES,
          class TC2V>
struct c2v_cache_shared_strided
{
    //------------------------------------------------------------------
    // C2V message type
    typedef TC2V                  c2v_t;
    typedef typename c2v_t::app_t app_t;
    //------------------------------------------------------------------
    // shared_byte_offset()
    __device__
    constexpr int shared_byte_offset()
    {
        return (NUM_SMEM_VNODES * Z * sizeof(app_t));
    }
    //------------------------------------------------------------------
    // shared_byte_offset()
    __device__
    constexpr int shared_byte_stride()
    {
        // the distance (in words) between two words is
        // (num_parity_nodes * Z).
        return ((NUM_SMEM_VNODES - max_info_nodes<BG>::value) * Z * sizeof(word_t));
    }
    //------------------------------------------------------------------
    //------------------------------------------------------------------
    //------------------------------------------------------------------
    // get_c2v_size_bytes()
    // Return the size, in bytes, required to store the given number of
    // parity nodes.
    static
    uint32_t get_c2v_size_bytes(int num_parity_nodes)
    {
        // The first 4 parity nodes require additional storage because
        // the row degree is much larger.
        return (Z * ( (                    4  * sizeof(typename c2v_t::c2v_storage_t::c2v_large_t)) +
                      ((num_parity_nodes - 4) * sizeof(typename c2v_t::c2v_storage_t::c2v_small_t))
                    )
               );
    }
    //------------------------------------------------------------------
    // Data
    c2v_t c2v_;
};

} // namespace ldpc2

#endif // !defined(LDPC2_C2V_CACHE_SHARED_STRIDED_CUH_INCLUDED_)