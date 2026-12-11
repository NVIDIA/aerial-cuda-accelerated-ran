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

#if !defined(LDPC2_C2V_CACHE_GLOBAL_CUH_INCLUDED_)
#define LDPC2_C2V_CACHE_GLOBAL_CUH_INCLUDED_

#include "ldpc2.cuh"

namespace ldpc2
{

////////////////////////////////////////////////////////////////////////
// c2v_cache_global
// Check to variable (C2V) messages are stored in global memory
//
// BG: Base graph (1 or 2)
// NUM_SMEM_APP_CHECK_NODES: Number of check nodes with APP data in SHMEM
// TC2V: C2V type
//
// NUM_SMEM_APP_CHECK_NODES is used by the C2V class to determine whether
// to load APP data from shared or global memory. The value can be larger
// than the actual number of parity check nodes being used.
template <int   BG_,
          int   NUM_SMEM_APP_CHECK_NODES,
          class TC2V>
struct c2v_cache_global
{
    //------------------------------------------------------------------
    // C2V message type
    typedef TC2V                  c2v_t;
    typedef typename c2v_t::app_t app_t;
    static const int BG = BG_;
    //------------------------------------------------------------------
    //------------------------------------------------------------------
    //------------------------------------------------------------------
    // Data
    c2v_t c2v_;
};

} // namespace ldpc2

#endif // !defined(LDPC2_C2V_CACHE_GLOBAL_CUH_INCLUDED_)