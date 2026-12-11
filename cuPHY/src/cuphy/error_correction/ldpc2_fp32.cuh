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

#if !defined(LDPC2_FP32_CUH_INCLUDED_)
#define LDPC2_FP32_CUH_INCLUDED_

namespace ldpc2
{

////////////////////////////////////////////////////////////////////////
// cC2V_storage<float>
template <> struct cC2V_storage_t<float>
{
    float     min0;
    float     min1;
    uint32_t  signs_index;
};

////////////////////////////////////////////////////////////////////////
// min1_policy_delta
// The difference between min0 and min1 is stored in the min1_or_delta
// field. When retrieving values from a compressed c2v structure, the
// min0 value is used - even for the index that provided min0. After
// updating with the min0 value, a scattered update with (min1 - min0)
// is performed. The advantage is that a per-output comparison with the
// min0 location is not required. However, the read-modify-write of the
// shared memory location for min0 may induce stalls.
template <typename T> struct min1_policy_delta;

template <> struct min1_policy_delta<float>
{
    //------------------------------------------------------------------
    // The min1_or_delta value is added via a write to shared memory,
    // so the min1_or_delta_value does not use the stored signs. We
    // indicate that no other class should set the sign of the min1
    // field.
    static const bool min1_sign_set = true;
    //------------------------------------------------------------------
    // finalize()
    // Update min1_or_delta to have the delta between min1 and min0,
    // taking the destination sign into account. (For a min1_delta
    // approach, the sign application will not be performed.)
    // sign_prod = 0 or 1, can be obtained via popc() & 0x1
    // Note that this function relies on min0 having the sign that it
    // should have AFTER the compressed c2V is expanded.
    static __device__ __inline__
    void finalize(word_t&  min0,
                  word_t&  min1_or_delta,
                  uint32_t sign_prod)
    {
        // We want to determine what to add to min0 to get min1,
        // taking the sign into account.
        // min0 + delta = min1
        // At this point, the sign of min0 is the "correct"
        // sign, i.e. the sign that we want when we expand the
        // compressed C2V value.
        // Note that at this point, min1 may be negative
        // or positive - it will be whatever the value was
        // when encountered during the update() function.
        // If min0 > 0:
        // <------------|---------|------|------->
        //              0       min0  abs(min1)
        //     delta = abs(min1) - min0
        // If min0 < 0:
        // <------------|---------|------|------->
        //        -abs(min1)     min0    0
        //     delta = -abs(min1) - min0
        //           = -(abs(min1) + min0)
        //           = -(abs(min1) - abs(min0))
        // So to handle both cases:
        // delta = [abs(min1) - abs(min0)] * sign(min0)
        //     where sign(min0) = +1 or -1
        min1_or_delta.f32 = fabsf(min1_or_delta.f32) - fabsf(min0.f32);
        min1_or_delta.u32 |= ((sign_prod << 31) ^ word_sign_mask(min0).u32);
    }
    //------------------------------------------------------------------
    // process_row_begin()
    static __device__ __inline__
    void process_row_begin(int min0_loc, const word_t& delta)
    {
        //- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
        // Scatter an update to the min0 value so that it is now min1
        smem_decrement(min0_loc, delta.f32);
    }
    //------------------------------------------------------------------
    // process_row_end()
    static __device__ __inline__
    void process_row_end(int min0_loc, const word_t& delta)
    {
        //- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
        // Scatter an update to the min0 value so that it is now min1
        smem_increment(min0_loc, delta.f32);
    }
    //------------------------------------------------------------------
    // get_update_value()
    static __device__ __inline__
    word_t get_update_value(const word_t& min0,
                            const word_t& min1_or_delta,
                            int           min0_loc,
                            int           index,
                            int           /*loc_unused*/)
    {
        // With min1 delta processing, we always use min0 for the update.
        // We will update the min0 value with the difference as a separate
        // step.
        return min0;
    }
};

////////////////////////////////////////////////////////////////////////
// min1_policy_default
// min1 value determined through normal min search is stored unmodified.
// When expanding the compressed c2V, the location is compared to the
// min0 location, and if they are equal min1 is used. (This approach
// requires comparison to the min0 location at each value.)
template <typename T> struct min1_policy_default;

template <> struct min1_policy_default<float>
{
    static const bool min1_sign_set = false;
    //------------------------------------------------------------------
    // finalize()
    static __device__ __inline__
    void finalize(word_t&  min0,
                  word_t&  min1_or_delta,
                  uint32_t sign_prod)
    {
    }
    //------------------------------------------------------------------
    // process_row_begin()
    static __device__ __inline__
    void process_row_begin(int min0_loc, const word_t& delta) {}
    //------------------------------------------------------------------
    // process_row_end()
    static __device__ __inline__
    void process_row_end(int min0_loc, const word_t& delta) {}
    //------------------------------------------------------------------
    // get_update_value()
    static __device__ __inline__
    word_t get_update_value(const word_t& min0,
                            const word_t& min1_or_delta,
                            int           min0_loc,
                            int           /*index*/,
                            int           loc)
    {
        return (loc == min0_loc) ? min1_or_delta : min0;
    }
};

template <int   BG,
          class TSignManager,
          class TMinSumUpdate>
struct cC2V_index<float, BG, TSignManager, TMinSumUpdate>
{
    typedef TSignManager               sign_mgr_t;
    typedef min1_policy_default<float> min1_t;
    typedef float                      app_t;
    //------------------------------------------------------------------
    // init_row()
    // Initialization function using first two input values
    __device__
    void init_row(word_t v0, int /*address0*/, word_t v1, int /*address1*/)
    {
        min0          = (fabsf(v0.f32) <= fabsf(v1.f32)) ? v0 : v1;
        min1_or_delta = (fabsf(v0.f32) <= fabsf(v1.f32)) ? v1 : v0;
        min0_loc      = (fabsf(v0.f32) <= fabsf(v1.f32)) ? 0  : 1;
        sign_mgr_t::init_row(signs, v0, v1);
    }
    //------------------------------------------------------------------
    // update()
    __device__
    void update(word_t v, int /*address*/, int index)
    {
        if(fabsf(v.f32) < fabsf(min0.f32))
        {
            // Note: storing values for min0 and min1, instead of
            // absolute values
            min1_or_delta = min0;
            min0          = v;
            min0_loc      = index;
        }
        else if(fabsf(v.f32) < fabsf(min1_or_delta.f32))
        {
            // Note: storing encountered value for min1, instead of
            // absolute value
            min1_or_delta = v;
        }
        sign_mgr_t::update(signs, v, index);
    }
    //------------------------------------------------------------------
    // finalize()
    //------------------------------------------------------------------
    // process_row_init()
    // CHECK_IDX: Index of check (parity) node
    // NUM_SMEM_APP_CHECK_NODES: Number of check nodes for which APP
    //                           data is stored in shared memory. (For
    //                           check nodes >= this value, the APP data
    //                           will be fetched from global memory.
    //------------------------------------------------------------------
    // process_row()
    //------------------------------------------------------------------
    // load_global()
    //------------------------------------------------------------------
    // store_global()
    //------------------------------------------------------------------
    // Data
    word_t    min0;
    word_t    min1_or_delta;
    uint32_t  signs;
    int       min0_loc; // location is an index in this case (not an address)
};

////////////////////////////////////////////////////////////////////////
// cC2V_address
// Compressed "check to variable" representation using APP addresses
// instead of index values.
// The APP address for the min0 value is used to write an increment
// to shared memory, instead of checking whether each index matches the
// min0 index.
template <typename                  T,
          int                       BG,
          template <typename> class TMin1Policy,
          class                     TSignManager> struct cC2V_address;

template <int                       BG,
          template <typename> class TMin1Policy,
          class                     TSignManager>
struct cC2V_address<float, BG, TMin1Policy, TSignManager>
{
    typedef TSignManager            sign_mgr_t;
    typedef TMin1Policy<float>      min1_t;
    typedef float                   app_t;
    //------------------------------------------------------------------
    // init_row()
    // Initialization function using first two input values
    __device__
    void init_row(word_t v0, int address0, word_t v1, int address1)
    {
        min0          = (fabsf(v0.f32) <= fabsf(v1.f32)) ? v0       : v1;
        min1_or_delta = (fabsf(v0.f32) <= fabsf(v1.f32)) ? v1       : v0;
        min0_loc      = (fabsf(v0.f32) <= fabsf(v1.f32)) ? address0 : address1;
        sign_mgr_t::init_row(signs, v0, v1);
    }
    //------------------------------------------------------------------
    // init()
    // Initialization function for no-op first iteration 
    __device__
    void init()
    {
        min0.f32          = 0.0f;
        min1_or_delta.f32 = 0.0f;
        min0_loc          = 0;
        sign_mgr_t::init(signs);
    }
    //------------------------------------------------------------------
    // update()
    __device__
    void update(word_t v, int address, int index)
    {
        if(fabsf(v.f32) < fabsf(min0.f32))
        {
            // Note: storing values for min0 and min1, instead of
            // absolute values
            min1_or_delta = min0;
            min0          = v;
            min0_loc      = address;
        }
        else if(fabsf(v.f32) < fabsf(min1_or_delta.f32))
        {
            // Note: storing value for min1, instead of
            // absolute value
            min1_or_delta = v;
        }
        sign_mgr_t::update(signs, v, index);
    }
    //------------------------------------------------------------------
    // finalize()
    //------------------------------------------------------------------
    // process_row_init()
    //------------------------------------------------------------------
    // process_row()
    //------------------------------------------------------------------
    // load_global()
    //------------------------------------------------------------------
    // store_global()
    //------------------------------------------------------------------
    // Data
    word_t    min0;
    word_t    min1_or_delta;
    uint32_t  signs;
    int       min0_loc; // location refers to shmem address here
};

} // namespace ldpc2

#endif // !defined(LDPC2_FP32_CUH_INCLUDED_)
