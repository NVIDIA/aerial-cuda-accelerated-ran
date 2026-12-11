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

#include <algorithm>
#include <array>

#include "ldpc2_box_plus.cuh"
#include "ldpc2_crc_dispatch.cuh"
#include "ldpc2_dec_output.cuh"
#include "ldpc2_desc.cuh"
#include "ldpc2_llr_loader.cuh"
#include "ldpc2_shuffled.hpp"

#define LDPC_DECODE_USE_TB_SCAN 1

using namespace ldpc2;

namespace
{
    // This is a point kernel: the config is fixed at compile time.
    // - Fixing p=4 such that the schedule can be emitted without descriptor lookups:
    //   * 4 check rows, each of degree 19, so 76 edges over 26 columns
    //   * which rows each column touches, and at which position, is known
    // - Fixing Z=384 settles the lane mapping and the addressing
    static constexpr int SHUFFLED_Z               = 384;
    static constexpr int SHUFFLED_BG              = 1;
    static constexpr int SHUFFLED_ALGO62_PARITY   = 4;
    static constexpr int SHUFFLED_ALGO62_NUM_VARS = CUPHY_LDPC_BG1_INFO_NODES + SHUFFLED_ALGO62_PARITY;
    static constexpr int SHUFFLED_MAX_ROW_DEGREE  = 19;

    static constexpr int MAX_THREADS_PER_CTA = SHUFFLED_Z;
    static constexpr int MIN_CTA_PER_SM_ALGO62 = 1;

    typedef llr_loader_variable_batch<__half2, 4, llr_op_clamp> llr_loader_t;
    typedef llr_loader_t::app_buf_t app_buf_t;
    //------------------------------------------------------------------
    __device__ __forceinline__
    int wrap_z_shift(int z, int shift)
    {
        const int u = z + shift;
        return (u >= SHUFFLED_Z) ? (u - SHUFFLED_Z) : u;
    }

    //------------------------------------------------------------------
    __device__ __forceinline__
    word_t box_plus_identity()
    {
        word_t out;
        out.u32 = 0x7BFF7BFFu; // max finite fp16 in both halves
        return out;
    }

    //------------------------------------------------------------------
    __device__ __forceinline__
    word_t box_pair(word_t a, word_t b)
    {
        return box_plus_op::box_plus(a, b);
    }

    //------------------------------------------------------------------
    __device__ __forceinline__
    __half2 half2_from_raw(__half2_raw h)
    {
        return static_cast<__half2>(h);
    }

    //------------------------------------------------------------------
    // h2_fma(): fused a*b + c, single rounding. The stored C2V is the unscaled
    // box result and the norm is folded in here, where the C2V is consumed:
    //   posterior:  APP += norm * c2v_raw  = h2_fma(c2v_raw, +norm, APP)
    //   v2c:        APP  - norm * c2v_raw  = h2_fma(c2v_raw, -norm, APP)
    __device__ __forceinline__
    word_t h2_fma(word_t a, __half2 b, word_t c)
    {
        word_t out;
        out.f16x2 = __hfma2(half2_from_raw(a.f16x2), b, half2_from_raw(c.f16x2));
        return out;
    }

    //------------------------------------------------------------------
    // Split de-interleave APP loader: stages clamp(channel_LLR) into APP as 6
    // CTA-wide LDG chunks of 4 columns, chunk k covering cols 2+4*k .. 5+4*k.
    // - chunks 0-2 (cols 2..13): load, clamp, store, barrier
    // - chunks 3-5 (cols 14..25): issued only, so they are in flight while the
    //   init scan runs over cols 2..13
    // - punctured cols 0,1: written as zero, never loaded
    typedef uint2 split_ldg_t;   // 4 fp16 per codeword per LDG (LDG.64)

    // Loader byte offsets, fixed by Z=384 and the 2 punctured columns.
    // - LD_* index the gmem input, one __half per codeword
    // - ST_* index APP in shared memory, both codewords as one word_t
    // so every ST value is twice its LD counterpart.
    static constexpr int LOADER_COLS_PER_CHUNK = 4;
    static constexpr int LD_PUNCT_BYTES = CUPHY_LDPC_NUM_PUNCTURED_NODES * SHUFFLED_Z * static_cast<int>(sizeof(__half)); // cols 0,1 skipped in gmem
    static constexpr int LD_CHUNK_BYTES = LOADER_COLS_PER_CHUNK * SHUFFLED_Z * static_cast<int>(sizeof(__half));          // gmem stride, one chunk
    static constexpr int ST_PUNCT_BYTES = CUPHY_LDPC_NUM_PUNCTURED_NODES * SHUFFLED_Z * static_cast<int>(sizeof(word_t)); // cols 0,1 region in APP
    static constexpr int ST_CHUNK_BYTES = LOADER_COLS_PER_CHUNK * SHUFFLED_Z * static_cast<int>(sizeof(word_t));          // APP stride, one chunk
    static constexpr int PUNCT_THREADS = ST_PUNCT_BYTES / static_cast<int>(sizeof(uint4));                               // one uint4 each

    // First 3 chunks (cols 2..13): load + interleave/clamp + STS, then barrier.
    __device__ __forceinline__
    void load_channel_first_half(char* dst_smem, const ldpc_dec_loader_params<__half2>& params)
    {
        typedef uint2 ldg_t; typedef uint4 sts_t;
        const char* in0   = static_cast<const char*>(params.src_gmem);
        // Lone-codeword CTA: stride 0 aliases cw1's base onto cw0, so every LDG
        // stays in bounds and cw0 is loaded twice. The second copy lands in
        // APP's .y half (cw1), which the output writer skips on such a CTA.
        const int   stride1_elem = (params.max_cta_cw_index > 0) ? params.src_stride_elements : 0;
        const char* in1   = in0 + (stride1_elem * (int)sizeof(__half));
        const char* in0p  = in0 + LD_PUNCT_BYTES;
        const char* in1p  = in1 + LD_PUNCT_BYTES;
        const int   ldOff = (int)threadIdx.x * (int)sizeof(ldg_t);
        const int   stOff = (int)threadIdx.x * (int)sizeof(sts_t);
        ldg_t r0[3], r1[3];
        #pragma unroll
        for(int ii = 0; ii < 3; ++ii)
        {
            r0[ii] = *reinterpret_cast<const ldg_t*>(in0p + ldOff + (ii * LD_CHUNK_BYTES));
            r1[ii] = *reinterpret_cast<const ldg_t*>(in1p + ldOff + (ii * LD_CHUNK_BYTES));
        }
        #pragma unroll
        for(int ii = 0; ii < 3; ++ii)
        {
            sts_t sv = llr_op_clamp<__half, sts_t>::apply(interleave_llr(r0[ii], r1[ii]), params.clamp_value);
            *reinterpret_cast<sts_t*>(dst_smem + ST_PUNCT_BYTES + stOff + (ii * ST_CHUNK_BYTES)) = sv;
        }
        __syncthreads();
    }

    // Issue the chunks 3-5 (cols 14..25) global loads into registers; NO store,
    // NO barrier, so these cold loads are in flight during init_fwd_upper().
    __device__ __forceinline__
    void prefetch_channel_second_half(const ldpc_dec_loader_params<__half2>& params,
                                      split_ldg_t (&r0)[3], split_ldg_t (&r1)[3])
    {
        typedef uint2 ldg_t;
        const char* in0   = static_cast<const char*>(params.src_gmem);
        // Predicate removal via stride-0 cw1 alias (see load_channel_first_half).
        const int   stride1_elem = (params.max_cta_cw_index > 0) ? params.src_stride_elements : 0;
        const char* in1   = in0 + (stride1_elem * (int)sizeof(__half));
        const char* in0p  = in0 + LD_PUNCT_BYTES;
        const char* in1p  = in1 + LD_PUNCT_BYTES;
        const int   ldOff = (int)threadIdx.x * (int)sizeof(ldg_t);
        #pragma unroll
        for(int ii = 0; ii < 3; ++ii)
        {
            r0[ii] = *reinterpret_cast<const ldg_t*>(in0p + ldOff + ((ii + 3) * LD_CHUNK_BYTES));
            r1[ii] = *reinterpret_cast<const ldg_t*>(in1p + ldOff + ((ii + 3) * LD_CHUNK_BYTES));
        }
    }

    // Store the prefetched chunks 3-5 (cols 14..25) + zero the punctured cols 0,1,
    // then barrier (makes cols 14..25 and 0,1 visible for the init lower scan).
    __device__ __forceinline__
    void store_channel_second_half(char* dst_smem, const ldpc_dec_loader_params<__half2>& params,
                                   const split_ldg_t (&r0)[3], const split_ldg_t (&r1)[3])
    {
        typedef uint4 sts_t;
        const int stOff = (int)threadIdx.x * (int)sizeof(sts_t);
        #pragma unroll
        for(int ii = 0; ii < 3; ++ii)
        {
            sts_t sv = llr_op_clamp<__half, sts_t>::apply(interleave_llr(r0[ii], r1[ii]), params.clamp_value);
            *reinterpret_cast<sts_t*>(dst_smem + ST_PUNCT_BYTES + stOff + ((ii + 3) * ST_CHUNK_BYTES)) = sv;
        }
        // Punctured cols 0,1: write 0, one uint4 each.
        if((int)threadIdx.x < PUNCT_THREADS)
        {
            *reinterpret_cast<sts_t*>(dst_smem + stOff) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
    }

    //------------------------------------------------------------------
    // find_block_tb_token_allwarp(): barrier-free token search. Lane i holds
    // TB i's CTA count, scanned into the running total of the TBs before it,
    // which is what locates the TB owning decode_index. Every warp runs that
    // scan and __shfl-broadcasts within itself; its only inputs, llr_input[]
    // and decode_index, are CTA-uniform, so all warps compute an identical
    // token and no shared hand-off or barrier is needed.
    template <int CW_PER_CTA>
    __device__ __forceinline__
    tb_token find_block_tb_token_allwarp(const cuphyLDPCDecodeDesc_t& decode_desc,
                                         unsigned int                 decode_index)
    {
        static_assert(CUPHY_LDPC_DECODE_DESC_MAX_TB <= 32,
                      "CUPHY_LDPC_DECODE_DESC_MAX_TB must be <= warp size");
        const int    LANEID           = threadIdx.x & 0x1F;
        int          entry_num_cw     = (LANEID < decode_desc.num_tbs)
                                            ? decode_desc.llr_input[LANEID].num_codewords
                                            : 0;
        int          entry_num_blocks = (entry_num_cw + CW_PER_CTA - 1) / CW_PER_CTA;
        int          blocks_sum       = warp_exclusive_scan<int>(entry_num_blocks);
        unsigned int sum_gt           = __ballot_sync(0xFFFFFFFFu, blocks_sum > decode_index);
        unsigned int tb               = sum_gt ? (__ffs(sum_gt) - 2) : 31;
        unsigned int offset           = (decode_index - blocks_sum) * CW_PER_CTA;
        bool         partial          = ((offset + CW_PER_CTA) > entry_num_cw);
        tb_token     tok              = to_token<CW_PER_CTA>(tb, offset, partial);
        // The owning lane 'tb' read the correct TB; broadcast its token to all lanes.
        // Every warp runs this identically, so no CTA barrier is needed.
        return __shfl_sync(0xFFFFFFFFu, tok, tb);
    }


    //------------------------------------------------------------------
    // fwd[ROW][POS] = min-sum of that row's edges at positions after POS, i.e.,
    // a suffix over 18..(POS+1). Below, "e-k" is this row's edge at position k and
    // '+' is min-sum. Counting down from e-18, the edges follow ascending 38.212
    // column order, and the punctured columns the row touches sit at the tail.
    // Every row touches col 0; rows 0, 2 and 3 touch col 1, row 1 does not:
    //   e-18..e-2 are cols 2..23 for row 0, 
    //   e-1 is col 1 and e-0 is col 0. 
    // So POS is not itself a column index. 
    // To read the column off, find the init_fwd_edge<ROW, POS, V, SHIFT> call with that
    // ROW and POS: V is the column, SHIFT is its circulant shift.
    //
    //   POS   fwd[ROW][POS]
    //   ---   -------------
    //    18   box_plus_identity()
    //    17   e18
    //    16   e18 + e17
    //    ...
    //     0   e18 + ... + e1    (all but e0)
    //
    // bwd[ROW] holds the complement, the edges already visited this sub-iteration. 
    // The box_pair(fwd[ROW][POS], bwd[ROW]) is the leave-one-out C2V for the edge at POS, 
    // which is the min-sum of every other edge on that row.
    template <int ROW, int POS, int NUM_ROWS>
    __device__ __forceinline__
    word_t fwd_get(const word_t (&fwd)[NUM_ROWS][SHUFFLED_MAX_ROW_DEGREE])
    {
        return fwd[ROW][POS];
    }

    //------------------------------------------------------------------
    template <int ROW, int POS, int NUM_ROWS>
    __device__ __forceinline__
    void fwd_set(word_t (&fwd)[NUM_ROWS][SHUFFLED_MAX_ROW_DEGREE], word_t v)
    {
        fwd[ROW][POS] = v;
    }

    //------------------------------------------------------------------
    CUDA_BOTH
    int app_words(int num_parity_nodes)
    {
        return (CUPHY_LDPC_BG1_INFO_NODES + num_parity_nodes) * SHUFFLED_Z;
    }

    //------------------------------------------------------------------
    __device__ __forceinline__
    word_t* app_smem(char* smem)
    {
        return reinterpret_cast<word_t*>(smem);
    }

    //------------------------------------------------------------------
    CUDA_BOTH
    int get_shmem_required(int num_parity_nodes)
    {
        int shmem_size = static_cast<int>((app_words(num_parity_nodes) + (num_parity_nodes * SHUFFLED_Z)) * sizeof(word_t));
#if LDPC_DECODE_USE_TB_SCAN
        shmem_size = round_up_to_next(shmem_size, static_cast<int>(alignof(tb_token))) + sizeof(tb_token);
#endif
        return shmem_size;
    }

    //------------------------------------------------------------------
    // Largest size any launch needs: base region plus the ET context appended at the end.
    // The host then calls shmem_size_for_selected_kernel() with the decode flags,
    // which subtracts sizeof(ldpc_et_context_x2_t) when those flags select the lean or dump twin.
    // x2: both codewords go through the shared CLMAD dispatch (ldpc2_crc_dispatch.cuh), same as algo55/algo56.
    int get_shmem_launch_required(int num_parity_nodes)
    {
        return static_cast<int>(ldpc2::shmem_size_with_et_context<ldpc_et_context_x2_t>(
            static_cast<uint32_t>(get_shmem_required(num_parity_nodes))));
    }


#if LDPC_DECODE_USE_TB_SCAN
#endif
    template <int ROW, int POS, int V, int SHIFT, class TFwd>
    __device__ __forceinline__
    word_t init_fwd_edge(word_t* app,
                         int     z,
                         TFwd&   fwd,
                         word_t acc)
    {
        fwd_set<ROW, POS>(fwd, acc);
        const int u = wrap_z_shift(z, SHIFT);
        return box_pair(acc, app[(V * SHUFFLED_Z) + u]);
    }


    //------------------------------------------------------------------
    // init_fwd_upper() / init_fwd_lower(): one forward-suffix scan split in two.
    // Upper walks POS 18..10, reading cols 2..13; lower walks POS 9..0, reading
    // cols 14..25 then 1,0 -- the same column split the loader uses. acc0..3
    // carry the running suffix across, so lower resumes where upper stopped and
    // fwd ends up identical to one unsplit 18..0 scan.
    template <class TFwd>
    __device__
    void init_fwd_upper(char* smem, TFwd& fwd,
                        word_t& acc0, word_t& acc1, word_t& acc2, word_t& acc3)
    {
        word_t* app = app_smem(smem);
        const int z = threadIdx.x;
        acc0 = box_plus_identity(); acc1 = box_plus_identity();
        acc2 = box_plus_identity(); acc3 = box_plus_identity();
        acc0 = init_fwd_edge<0, 18,  2,  50>(app, z, fwd, acc0); acc1 = init_fwd_edge<1, 18,  2,  76>(app, z, fwd, acc1); acc2 = init_fwd_edge<2, 18,  2, 328>(app, z, fwd, acc2); acc3 = init_fwd_edge<3, 18,  3,   0>(app, z, fwd, acc3);
        acc0 = init_fwd_edge<0, 17,  3, 369>(app, z, fwd, acc0); acc1 = init_fwd_edge<1, 17,  3,  73>(app, z, fwd, acc1); acc2 = init_fwd_edge<2, 17,  4, 332>(app, z, fwd, acc2); acc3 = init_fwd_edge<3, 17,  4, 275>(app, z, fwd, acc3);
        acc0 = init_fwd_edge<0, 16,  5, 181>(app, z, fwd, acc0); acc1 = init_fwd_edge<1, 16,  4, 288>(app, z, fwd, acc1); acc2 = init_fwd_edge<2, 16,  5, 256>(app, z, fwd, acc2); acc3 = init_fwd_edge<3, 16,  6, 199>(app, z, fwd, acc3);
        acc0 = init_fwd_edge<0, 15,  6, 216>(app, z, fwd, acc0); acc1 = init_fwd_edge<1, 15,  5, 144>(app, z, fwd, acc1); acc2 = init_fwd_edge<2, 15,  6, 161>(app, z, fwd, acc2); acc3 = init_fwd_edge<3, 15,  7, 153>(app, z, fwd, acc3);
        acc0 = init_fwd_edge<0, 14,  9, 317>(app, z, fwd, acc0); acc1 = init_fwd_edge<1, 14,  7, 331>(app, z, fwd, acc1); acc2 = init_fwd_edge<2, 14,  7, 267>(app, z, fwd, acc2); acc3 = init_fwd_edge<3, 14,  8,  56>(app, z, fwd, acc3);
        acc0 = init_fwd_edge<0, 13, 10, 288>(app, z, fwd, acc0); acc1 = init_fwd_edge<1, 13,  8, 331>(app, z, fwd, acc1); acc2 = init_fwd_edge<2, 13,  8, 160>(app, z, fwd, acc2); acc3 = init_fwd_edge<3, 13, 10, 132>(app, z, fwd, acc3);
        acc0 = init_fwd_edge<0, 12, 11, 109>(app, z, fwd, acc0); acc1 = init_fwd_edge<1, 12,  9, 178>(app, z, fwd, acc1); acc2 = init_fwd_edge<2, 12,  9,  63>(app, z, fwd, acc2); acc3 = init_fwd_edge<3, 12, 11, 305>(app, z, fwd, acc3);
        acc0 = init_fwd_edge<0, 11, 12,  17>(app, z, fwd, acc0); acc1 = init_fwd_edge<1, 11, 11, 295>(app, z, fwd, acc1); acc2 = init_fwd_edge<2, 11, 10, 129>(app, z, fwd, acc2); acc3 = init_fwd_edge<3, 11, 12, 231>(app, z, fwd, acc3);
        acc0 = init_fwd_edge<0, 10, 13, 357>(app, z, fwd, acc0); acc1 = init_fwd_edge<1, 10, 12, 342>(app, z, fwd, acc1); acc2 = init_fwd_edge<2, 10, 13, 200>(app, z, fwd, acc2); acc3 = init_fwd_edge<3, 10, 13, 341>(app, z, fwd, acc3);
    }

    template <class TFwd>
    __device__
    void init_fwd_lower(char* smem, TFwd& fwd,
                        word_t acc0, word_t acc1, word_t acc2, word_t acc3)
    {
        word_t* app = app_smem(smem);
        const int z = threadIdx.x;
        acc0 = init_fwd_edge<0,  9, 15, 215>(app, z, fwd, acc0); acc1 = init_fwd_edge<1,  9, 14, 217>(app, z, fwd, acc1); acc2 = init_fwd_edge<2,  9, 14,  88>(app, z, fwd, acc2); acc3 = init_fwd_edge<3,  9, 14, 212>(app, z, fwd, acc3);
        acc0 = init_fwd_edge<0,  8, 16, 106>(app, z, fwd, acc0); acc1 = init_fwd_edge<1,  8, 15,  99>(app, z, fwd, acc1); acc2 = init_fwd_edge<2,  8, 15,  53>(app, z, fwd, acc2); acc3 = init_fwd_edge<3,  8, 16, 304>(app, z, fwd, acc3);
        acc0 = init_fwd_edge<0,  7, 18, 242>(app, z, fwd, acc0); acc1 = init_fwd_edge<1,  7, 16, 354>(app, z, fwd, acc1); acc2 = init_fwd_edge<2,  7, 17, 131>(app, z, fwd, acc2); acc3 = init_fwd_edge<3,  7, 17, 300>(app, z, fwd, acc3);
        acc0 = init_fwd_edge<0,  6, 19, 180>(app, z, fwd, acc0); acc1 = init_fwd_edge<1,  6, 17, 114>(app, z, fwd, acc1); acc2 = init_fwd_edge<2,  6, 18, 240>(app, z, fwd, acc2); acc3 = init_fwd_edge<3,  6, 18, 271>(app, z, fwd, acc3);
        acc0 = init_fwd_edge<0,  5, 20, 330>(app, z, fwd, acc0); acc1 = init_fwd_edge<1,  5, 19, 331>(app, z, fwd, acc1); acc2 = init_fwd_edge<2,  5, 19, 205>(app, z, fwd, acc2); acc3 = init_fwd_edge<3,  5, 20,  39>(app, z, fwd, acc3);
        acc0 = init_fwd_edge<0,  4, 21, 346>(app, z, fwd, acc0); acc1 = init_fwd_edge<1,  4, 21, 112>(app, z, fwd, acc1); acc2 = init_fwd_edge<2,  4, 20,  13>(app, z, fwd, acc2); acc3 = init_fwd_edge<3,  4, 21, 357>(app, z, fwd, acc3);
        acc0 = init_fwd_edge<0,  3, 22,   1>(app, z, fwd, acc0); acc1 = init_fwd_edge<1,  3, 22,   0>(app, z, fwd, acc1); acc2 = init_fwd_edge<2,  3, 24,   0>(app, z, fwd, acc2); acc3 = init_fwd_edge<3,  3, 22,   1>(app, z, fwd, acc3);
        acc0 = init_fwd_edge<0,  2, 23,   0>(app, z, fwd, acc0); acc1 = init_fwd_edge<1,  2, 23,   0>(app, z, fwd, acc1); acc2 = init_fwd_edge<2,  2, 25,   0>(app, z, fwd, acc2); acc3 = init_fwd_edge<3,  2, 25,   0>(app, z, fwd, acc3);
        acc0 = init_fwd_edge<0,  1,  1,  19>(app, z, fwd, acc0); acc1 = init_fwd_edge<1,  1, 24,   0>(app, z, fwd, acc1); acc2 = init_fwd_edge<2,  1,  1, 250>(app, z, fwd, acc2); acc3 = init_fwd_edge<3,  1,  1,  87>(app, z, fwd, acc3);
        acc0 = init_fwd_edge<0,  0,  0, 307>(app, z, fwd, acc0); acc1 = init_fwd_edge<1,  0,  0,  76>(app, z, fwd, acc1); acc2 = init_fwd_edge<2,  0,  0, 205>(app, z, fwd, acc2); acc3 = init_fwd_edge<3,  0,  0, 276>(app, z, fwd, acc3);
        (void)acc0; (void)acc1; (void)acc2; (void)acc3;
    }

    //------------------------------------------------------------------
    template <int ROW, int POS, class TFwd>
    __device__ __forceinline__
    word_t rebuild_fwd_edge(TFwd& fwd, word_t acc)
    {
        const word_t staged_v2c = fwd_get<ROW, POS>(fwd);
        fwd_set<ROW, POS>(fwd, acc);
        return box_pair(acc, staged_v2c);
    }

    //------------------------------------------------------------------
    template <class TFwd>
    __device__
    void rebuild_fwd_from_staged_v2c_p4(TFwd& fwd)
    {
        // The four rows are independent suffix scans over distinct fwd[ROW]
        // entries and accumulators, so their step-k updates are emitted
        // adjacently: four dependency chains stay in flight, and each box_plus
        // overlaps the other rows' instead of stalling on the previous step.
        word_t acc0 = box_plus_identity();
        word_t acc1 = box_plus_identity();
        word_t acc2 = box_plus_identity();
        word_t acc3 = box_plus_identity();
        acc0 = rebuild_fwd_edge<0, 18>(fwd, acc0); acc1 = rebuild_fwd_edge<1, 18>(fwd, acc1); acc2 = rebuild_fwd_edge<2, 18>(fwd, acc2); acc3 = rebuild_fwd_edge<3, 18>(fwd, acc3);
        acc0 = rebuild_fwd_edge<0, 17>(fwd, acc0); acc1 = rebuild_fwd_edge<1, 17>(fwd, acc1); acc2 = rebuild_fwd_edge<2, 17>(fwd, acc2); acc3 = rebuild_fwd_edge<3, 17>(fwd, acc3);
        acc0 = rebuild_fwd_edge<0, 16>(fwd, acc0); acc1 = rebuild_fwd_edge<1, 16>(fwd, acc1); acc2 = rebuild_fwd_edge<2, 16>(fwd, acc2); acc3 = rebuild_fwd_edge<3, 16>(fwd, acc3);
        acc0 = rebuild_fwd_edge<0, 15>(fwd, acc0); acc1 = rebuild_fwd_edge<1, 15>(fwd, acc1); acc2 = rebuild_fwd_edge<2, 15>(fwd, acc2); acc3 = rebuild_fwd_edge<3, 15>(fwd, acc3);
        acc0 = rebuild_fwd_edge<0, 14>(fwd, acc0); acc1 = rebuild_fwd_edge<1, 14>(fwd, acc1); acc2 = rebuild_fwd_edge<2, 14>(fwd, acc2); acc3 = rebuild_fwd_edge<3, 14>(fwd, acc3);
        acc0 = rebuild_fwd_edge<0, 13>(fwd, acc0); acc1 = rebuild_fwd_edge<1, 13>(fwd, acc1); acc2 = rebuild_fwd_edge<2, 13>(fwd, acc2); acc3 = rebuild_fwd_edge<3, 13>(fwd, acc3);
        acc0 = rebuild_fwd_edge<0, 12>(fwd, acc0); acc1 = rebuild_fwd_edge<1, 12>(fwd, acc1); acc2 = rebuild_fwd_edge<2, 12>(fwd, acc2); acc3 = rebuild_fwd_edge<3, 12>(fwd, acc3);
        acc0 = rebuild_fwd_edge<0, 11>(fwd, acc0); acc1 = rebuild_fwd_edge<1, 11>(fwd, acc1); acc2 = rebuild_fwd_edge<2, 11>(fwd, acc2); acc3 = rebuild_fwd_edge<3, 11>(fwd, acc3);
        acc0 = rebuild_fwd_edge<0, 10>(fwd, acc0); acc1 = rebuild_fwd_edge<1, 10>(fwd, acc1); acc2 = rebuild_fwd_edge<2, 10>(fwd, acc2); acc3 = rebuild_fwd_edge<3, 10>(fwd, acc3);
        acc0 = rebuild_fwd_edge<0,  9>(fwd, acc0); acc1 = rebuild_fwd_edge<1,  9>(fwd, acc1); acc2 = rebuild_fwd_edge<2,  9>(fwd, acc2); acc3 = rebuild_fwd_edge<3,  9>(fwd, acc3);
        acc0 = rebuild_fwd_edge<0,  8>(fwd, acc0); acc1 = rebuild_fwd_edge<1,  8>(fwd, acc1); acc2 = rebuild_fwd_edge<2,  8>(fwd, acc2); acc3 = rebuild_fwd_edge<3,  8>(fwd, acc3);
        acc0 = rebuild_fwd_edge<0,  7>(fwd, acc0); acc1 = rebuild_fwd_edge<1,  7>(fwd, acc1); acc2 = rebuild_fwd_edge<2,  7>(fwd, acc2); acc3 = rebuild_fwd_edge<3,  7>(fwd, acc3);
        acc0 = rebuild_fwd_edge<0,  6>(fwd, acc0); acc1 = rebuild_fwd_edge<1,  6>(fwd, acc1); acc2 = rebuild_fwd_edge<2,  6>(fwd, acc2); acc3 = rebuild_fwd_edge<3,  6>(fwd, acc3);
        acc0 = rebuild_fwd_edge<0,  5>(fwd, acc0); acc1 = rebuild_fwd_edge<1,  5>(fwd, acc1); acc2 = rebuild_fwd_edge<2,  5>(fwd, acc2); acc3 = rebuild_fwd_edge<3,  5>(fwd, acc3);
        acc0 = rebuild_fwd_edge<0,  4>(fwd, acc0); acc1 = rebuild_fwd_edge<1,  4>(fwd, acc1); acc2 = rebuild_fwd_edge<2,  4>(fwd, acc2); acc3 = rebuild_fwd_edge<3,  4>(fwd, acc3);
        acc0 = rebuild_fwd_edge<0,  3>(fwd, acc0); acc1 = rebuild_fwd_edge<1,  3>(fwd, acc1); acc2 = rebuild_fwd_edge<2,  3>(fwd, acc2); acc3 = rebuild_fwd_edge<3,  3>(fwd, acc3);
        acc0 = rebuild_fwd_edge<0,  2>(fwd, acc0); acc1 = rebuild_fwd_edge<1,  2>(fwd, acc1); acc2 = rebuild_fwd_edge<2,  2>(fwd, acc2); acc3 = rebuild_fwd_edge<3,  2>(fwd, acc3);
        acc0 = rebuild_fwd_edge<0,  1>(fwd, acc0); acc1 = rebuild_fwd_edge<1,  1>(fwd, acc1); acc2 = rebuild_fwd_edge<2,  1>(fwd, acc2); acc3 = rebuild_fwd_edge<3,  1>(fwd, acc3);
        acc0 = rebuild_fwd_edge<0,  0>(fwd, acc0); acc1 = rebuild_fwd_edge<1,  0>(fwd, acc1); acc2 = rebuild_fwd_edge<2,  0>(fwd, acc2); acc3 = rebuild_fwd_edge<3,  0>(fwd, acc3);
    }

    //------------------------------------------------------------------
    // Rebuild one row's fwd entries for POS = LAST_POS..0, i.e., a prefix of the
    // POS index range, not a prefix product. tail_suffix seeds the walk with the
    // suffix already covering positions above LAST_POS, so every rebuilt
    // fwd[ROW][POS] again holds the min-sum over that row's positions after POS.
    template <int ROW, int LAST_POS, class TFwd>
    __device__ __forceinline__
    void rebuild_fwd_prefix_row(TFwd& fwd, word_t tail_suffix)
    {
        word_t acc = tail_suffix;
        if constexpr (LAST_POS >= 18) { acc = rebuild_fwd_edge<ROW, 18>(fwd, acc); }
        if constexpr (LAST_POS >= 17) { acc = rebuild_fwd_edge<ROW, 17>(fwd, acc); }
        if constexpr (LAST_POS >= 16) { acc = rebuild_fwd_edge<ROW, 16>(fwd, acc); }
        if constexpr (LAST_POS >= 15) { acc = rebuild_fwd_edge<ROW, 15>(fwd, acc); }
        if constexpr (LAST_POS >= 14) { acc = rebuild_fwd_edge<ROW, 14>(fwd, acc); }
        if constexpr (LAST_POS >= 13) { acc = rebuild_fwd_edge<ROW, 13>(fwd, acc); }
        if constexpr (LAST_POS >= 12) { acc = rebuild_fwd_edge<ROW, 12>(fwd, acc); }
        if constexpr (LAST_POS >= 11) { acc = rebuild_fwd_edge<ROW, 11>(fwd, acc); }
        if constexpr (LAST_POS >= 10) { acc = rebuild_fwd_edge<ROW, 10>(fwd, acc); }
        if constexpr (LAST_POS >=  9) { acc = rebuild_fwd_edge<ROW,  9>(fwd, acc); }
        if constexpr (LAST_POS >=  8) { acc = rebuild_fwd_edge<ROW,  8>(fwd, acc); }
        if constexpr (LAST_POS >=  7) { acc = rebuild_fwd_edge<ROW,  7>(fwd, acc); }
        if constexpr (LAST_POS >=  6) { acc = rebuild_fwd_edge<ROW,  6>(fwd, acc); }
        if constexpr (LAST_POS >=  5) { acc = rebuild_fwd_edge<ROW,  5>(fwd, acc); }
        if constexpr (LAST_POS >=  4) { acc = rebuild_fwd_edge<ROW,  4>(fwd, acc); }
        if constexpr (LAST_POS >=  3) { acc = rebuild_fwd_edge<ROW,  3>(fwd, acc); }
        if constexpr (LAST_POS >=  2) { acc = rebuild_fwd_edge<ROW,  2>(fwd, acc); }
        if constexpr (LAST_POS >=  1) { acc = rebuild_fwd_edge<ROW,  1>(fwd, acc); }
        if constexpr (LAST_POS >=  0) { acc = rebuild_fwd_edge<ROW,  0>(fwd, acc); }
    }

    //------------------------------------------------------------------
    template <int LAST0, int LAST1, int LAST2, int LAST3, class TFwd>
    __device__ __forceinline__
    void rebuild_fwd_visited_prefix_p4(TFwd&  fwd,
                                       word_t tail0,
                                       word_t tail1,
                                       word_t tail2,
                                       word_t tail3)
    {
        rebuild_fwd_prefix_row<0, LAST0>(fwd, tail0);
        rebuild_fwd_prefix_row<1, LAST1>(fwd, tail1);
        rebuild_fwd_prefix_row<2, LAST2>(fwd, tail2);
        rebuild_fwd_prefix_row<3, LAST3>(fwd, tail3);
    }


    //------------------------------------------------------------------
    // compute_local_c2v_raw(): stores and returns the *unscaled* min-sum box result.
    // The norm factor is folded into the downstream FMAs instead (see h2_fma, add_local_edge,
    // publish_v2c_raw), so no per-edge HMUL2 is needed here.
    template <int ROW, int POS, int SHIFT, class TFwd, class TBwd>
    __device__ __forceinline__
    word_t compute_local_c2v_raw(word_t* local_c2v,
                                 int     z,
                                 TFwd&   fwd,
                                 TBwd&   bwd)
    {
        word_t raw_c2v = box_pair(fwd_get<ROW, POS>(fwd), bwd[ROW]);
        if constexpr (SHIFT != 0)
        {
            const int u = wrap_z_shift(z, SHIFT);
            local_c2v[(ROW * SHUFFLED_Z) + u] = raw_c2v;
        }
        return raw_c2v;
    }


    //------------------------------------------------------------------
    // add_local_edge(): adds one edge's C2V into the posterior, choosing the source by shift.
    // This thread computed the C2V for a shift-0 edge itself, so it uses the register copy (lc) and skips the shared load.
    // For any other shift, lane z-SHIFT wrote the value, so it has to come from shared memory.
    // Both give the same bits: lc == local_c2v[ROW*Z+z] when SHIFT == 0.
    template <int ROW, int SHIFT>
    __device__ __forceinline__
    void add_local_edge(word_t& app_v, word_t* local_c2v, int z, word_t lc, __half2 norm)
    {
        if constexpr (ROW >= 0)
        {
            // app_v += norm * c2v_raw  (the stored / register C2V is unscaled now)
            if constexpr (SHIFT == 0) { app_v = h2_fma(lc, norm, app_v); }
            else                      { app_v = h2_fma(local_c2v[(ROW * SHUFFLED_Z) + z], norm, app_v); }
        }
    }


    //------------------------------------------------------------------
    // publish_v2c_raw(): the passed C2V (c2v_raw) is the *unscaled* box result. Applying the norm here via FMA forms
    // the leave-one-out v2c = app_check - norm*c2v_raw in one fused op, folding the per-edge HMUL2 and HSUB2 into a
    // single HFMA2.
    // neg_norm is -norm.
    template <int V, int ROW, int POS, int SHIFT, class TFwd, class TBwd>
    __device__ __forceinline__
    void publish_v2c_raw(word_t  c2v_raw,
                         word_t* app,
                         int     z,
                         TFwd&   fwd,
                         TBwd&   bwd,
                         __half2 neg_norm,
                         word_t  app_self)
    {
        if constexpr (ROW >= 0)
        {
            word_t app_check_domain;
            if constexpr (SHIFT == 0) { app_check_domain = app_self; }
            else                      { app_check_domain = app[(V * SHUFFLED_Z) + wrap_z_shift(z, SHIFT)]; }
            word_t v2c = h2_fma(c2v_raw, neg_norm, app_check_domain);  // APP - norm*c2v_raw
            fwd_set<ROW, POS>(fwd, v2c);
            bwd[ROW] = box_pair(bwd[ROW], v2c);
        }
    }

    //------------------------------------------------------------------
    // publish_v2c_first(): publish for the FIRST column of a sub-iteration, where bwd[ROW] is still the box_plus identity.
    // box_plus(identity, v2c) == v2c, so the backward accumulate is a plain assignment (no HMNMX2).
    template <int V, int ROW, int POS, int SHIFT, class TFwd, class TBwd>
    __device__ __forceinline__
    void publish_v2c_first(word_t  c2v_raw,
                           word_t* app,
                           int     z,
                           TFwd&   fwd,
                           TBwd&   bwd,
                           __half2 neg_norm,
                           word_t  app_self)
    {
        if constexpr (ROW >= 0)
        {
            word_t app_check_domain;
            if constexpr (SHIFT == 0) { app_check_domain = app_self; }
            else                      { app_check_domain = app[(V * SHUFFLED_Z) + wrap_z_shift(z, SHIFT)]; }
            word_t v2c = h2_fma(c2v_raw, neg_norm, app_check_domain);
            fwd_set<ROW, POS>(fwd, v2c);
            bwd[ROW] = v2c;   // box_plus(identity, v2c) == v2c
        }
    }

    //------------------------------------------------------------------
    template <int V, int DEG,
              int R0, int P0, int S0,
              int R1 = -1, int P1 = 0, int S1 = 0,
              int R2 = -1, int P2 = 0, int S2 = 0,
              int R3 = -1, int P3 = 0, int S3 = 0,
              int R4 = -1, int P4 = 0, int S4 = 0,
              int R5 = -1, int P5 = 0, int S5 = 0,
              int R6 = -1, int P6 = 0, int S6 = 0,
              class TFwd>
    __device__ __forceinline__
    void process_clm_fixed(word_t* app,
                           word_t* local_c2v,
                           int     z,
                           __half2 norm,
                           TFwd&   fwd,
                           word_t (&bwd)[SHUFFLED_ALGO62_PARITY],
                           const word_t (&llr_params)[SHUFFLED_ALGO62_NUM_VARS])
    {
        const __half2 neg_norm = __hneg2(norm);  // for the fused v2c = APP - norm*c2v_raw
        word_t lc0 = compute_local_c2v_raw<R0, P0, S0>(local_c2v, z, fwd, bwd);
        word_t lc1;
        word_t lc2;
        word_t lc3;
        word_t lc4;
        word_t lc5;
        word_t lc6;
        if constexpr (DEG >= 2) { lc1 = compute_local_c2v_raw<R1, P1, S1>(local_c2v, z, fwd, bwd); }
        if constexpr (DEG >= 3) { lc2 = compute_local_c2v_raw<R2, P2, S2>(local_c2v, z, fwd, bwd); }
        if constexpr (DEG >= 4) { lc3 = compute_local_c2v_raw<R3, P3, S3>(local_c2v, z, fwd, bwd); }
        if constexpr (DEG >= 5) { lc4 = compute_local_c2v_raw<R4, P4, S4>(local_c2v, z, fwd, bwd); }
        if constexpr (DEG >= 6) { lc5 = compute_local_c2v_raw<R5, P5, S5>(local_c2v, z, fwd, bwd); }
        if constexpr (DEG >= 7) { lc6 = compute_local_c2v_raw<R6, P6, S6>(local_c2v, z, fwd, bwd); }
        __syncthreads();

        word_t app_v = llr_params[V];  // clamped channel_LLR (snapshotted once into registers)
        add_local_edge<R0, S0>(app_v, local_c2v, z, lc0, norm);
        if constexpr (DEG >= 2) { add_local_edge<R1, S1>(app_v, local_c2v, z, lc1, norm); }
        if constexpr (DEG >= 3) { add_local_edge<R2, S2>(app_v, local_c2v, z, lc2, norm); }
        if constexpr (DEG >= 4) { add_local_edge<R3, S3>(app_v, local_c2v, z, lc3, norm); }
        if constexpr (DEG >= 5) { add_local_edge<R4, S4>(app_v, local_c2v, z, lc4, norm); }
        if constexpr (DEG >= 6) { add_local_edge<R5, S5>(app_v, local_c2v, z, lc5, norm); }
        if constexpr (DEG >= 7) { add_local_edge<R6, S6>(app_v, local_c2v, z, lc6, norm); }
        app[(V * SHUFFLED_Z) + z] = app_v;
        __syncthreads();

        publish_v2c_raw<V, R0, P0, S0>(lc0, app, z, fwd, bwd, neg_norm, app_v);
        if constexpr (DEG >= 2) { publish_v2c_raw<V, R1, P1, S1>(lc1, app, z, fwd, bwd, neg_norm, app_v); }
        if constexpr (DEG >= 3) { publish_v2c_raw<V, R2, P2, S2>(lc2, app, z, fwd, bwd, neg_norm, app_v); }
        if constexpr (DEG >= 4) { publish_v2c_raw<V, R3, P3, S3>(lc3, app, z, fwd, bwd, neg_norm, app_v); }
        if constexpr (DEG >= 5) { publish_v2c_raw<V, R4, P4, S4>(lc4, app, z, fwd, bwd, neg_norm, app_v); }
        if constexpr (DEG >= 6) { publish_v2c_raw<V, R5, P5, S5>(lc5, app, z, fwd, bwd, neg_norm, app_v); }
        if constexpr (DEG >= 7) { publish_v2c_raw<V, R6, P6, S6>(lc6, app, z, fwd, bwd, neg_norm, app_v); }
    }

    //------------------------------------------------------------------
    // publish_edge_raw(): publish the produce-order edge EDGE (0..6) through the norm-folded publish_v2c_raw.
    // This is what lets process_clm_fixed_pub reorder the publish phase: each edge writes its own fwd[ROW][POS] and
    // bwd[ROW], and a column visits each check row at most once, so the per-row updates are order-independent.
    template <int V, int EDGE,
              int R0, int P0, int S0,
              int R1, int P1, int S1,
              int R2, int P2, int S2,
              int R3, int P3, int S3,
              int R4, int P4, int S4,
              int R5, int P5, int S5,
              int R6, int P6, int S6,
              class TFwd, class TBwd>
    __device__ __forceinline__
    void publish_edge_raw(word_t lc0, word_t lc1, word_t lc2, word_t lc3,
                          word_t lc4, word_t lc5, word_t lc6,
                          word_t* app, int z, TFwd& fwd, TBwd& bwd,
                          __half2 neg_norm, word_t app_v)
    {
        if      constexpr (EDGE == 0) { publish_v2c_raw<V, R0, P0, S0>(lc0, app, z, fwd, bwd, neg_norm, app_v); }
        else if constexpr (EDGE == 1) { publish_v2c_raw<V, R1, P1, S1>(lc1, app, z, fwd, bwd, neg_norm, app_v); }
        else if constexpr (EDGE == 2) { publish_v2c_raw<V, R2, P2, S2>(lc2, app, z, fwd, bwd, neg_norm, app_v); }
        else if constexpr (EDGE == 3) { publish_v2c_raw<V, R3, P3, S3>(lc3, app, z, fwd, bwd, neg_norm, app_v); }
        else if constexpr (EDGE == 4) { publish_v2c_raw<V, R4, P4, S4>(lc4, app, z, fwd, bwd, neg_norm, app_v); }
        else if constexpr (EDGE == 5) { publish_v2c_raw<V, R5, P5, S5>(lc5, app, z, fwd, bwd, neg_norm, app_v); }
        else if constexpr (EDGE == 6) { publish_v2c_raw<V, R6, P6, S6>(lc6, app, z, fwd, bwd, neg_norm, app_v); }
    }

    //------------------------------------------------------------------
    // process_clm_fixed_pub(): process_clm_fixed publishing its bwd updates in the permutation PB0..PB{DEG-1} instead
    // of produce order, to match what the next column consumes first.
    // Distinct rows, so the APP is unchanged.
    template <int V, int DEG,
              int PB0, int PB1, int PB2, int PB3, int PB4, int PB5, int PB6,
              int R0, int P0, int S0,
              int R1 = -1, int P1 = 0, int S1 = 0,
              int R2 = -1, int P2 = 0, int S2 = 0,
              int R3 = -1, int P3 = 0, int S3 = 0,
              int R4 = -1, int P4 = 0, int S4 = 0,
              int R5 = -1, int P5 = 0, int S5 = 0,
              int R6 = -1, int P6 = 0, int S6 = 0,
              class TFwd>
    __device__ __forceinline__
    void process_clm_fixed_pub(word_t* app,
                               word_t* local_c2v,
                               int     z,
                               __half2 norm,
                               TFwd&   fwd,
                               word_t (&bwd)[SHUFFLED_ALGO62_PARITY],
                               const word_t (&llr_params)[SHUFFLED_ALGO62_NUM_VARS])
    {
        const __half2 neg_norm = __hneg2(norm);  // for the fused v2c = APP - norm*c2v_raw
        word_t lc0 = compute_local_c2v_raw<R0, P0, S0>(local_c2v, z, fwd, bwd);
        // Value-init the unused (DEG..6) entries so the dispatcher's by-value pass is never reading an uninitialized
        // register; lc0..lc{DEG-1} are always assigned below and the PB permutation only selects entries < DEG, so the
        // ptxas removes the dead inits, so the result is bit-identical and issues no extra work.
        word_t lc1{};
        word_t lc2{};
        word_t lc3{};
        word_t lc4{};
        word_t lc5{};
        word_t lc6{};
        if constexpr (DEG >= 2) { lc1 = compute_local_c2v_raw<R1, P1, S1>(local_c2v, z, fwd, bwd); }
        if constexpr (DEG >= 3) { lc2 = compute_local_c2v_raw<R2, P2, S2>(local_c2v, z, fwd, bwd); }
        if constexpr (DEG >= 4) { lc3 = compute_local_c2v_raw<R3, P3, S3>(local_c2v, z, fwd, bwd); }
        if constexpr (DEG >= 5) { lc4 = compute_local_c2v_raw<R4, P4, S4>(local_c2v, z, fwd, bwd); }
        if constexpr (DEG >= 6) { lc5 = compute_local_c2v_raw<R5, P5, S5>(local_c2v, z, fwd, bwd); }
        if constexpr (DEG >= 7) { lc6 = compute_local_c2v_raw<R6, P6, S6>(local_c2v, z, fwd, bwd); }
        __syncthreads();

        word_t app_v = llr_params[V];  // clamped channel_LLR (snapshotted once into registers)
        add_local_edge<R0, S0>(app_v, local_c2v, z, lc0, norm);
        if constexpr (DEG >= 2) { add_local_edge<R1, S1>(app_v, local_c2v, z, lc1, norm); }
        if constexpr (DEG >= 3) { add_local_edge<R2, S2>(app_v, local_c2v, z, lc2, norm); }
        if constexpr (DEG >= 4) { add_local_edge<R3, S3>(app_v, local_c2v, z, lc3, norm); }
        if constexpr (DEG >= 5) { add_local_edge<R4, S4>(app_v, local_c2v, z, lc4, norm); }
        if constexpr (DEG >= 6) { add_local_edge<R5, S5>(app_v, local_c2v, z, lc5, norm); }
        if constexpr (DEG >= 7) { add_local_edge<R6, S6>(app_v, local_c2v, z, lc6, norm); }
        app[(V * SHUFFLED_Z) + z] = app_v;
        __syncthreads();

        // Publish in PB-permuted order (matches next column's produce row order).
        publish_edge_raw<V, PB0, R0,P0,S0, R1,P1,S1, R2,P2,S2, R3,P3,S3, R4,P4,S4, R5,P5,S5, R6,P6,S6>(lc0,lc1,lc2,lc3,lc4,lc5,lc6, app, z, fwd, bwd, neg_norm, app_v);
        if constexpr (DEG >= 2) { publish_edge_raw<V, PB1, R0,P0,S0, R1,P1,S1, R2,P2,S2, R3,P3,S3, R4,P4,S4, R5,P5,S5, R6,P6,S6>(lc0,lc1,lc2,lc3,lc4,lc5,lc6, app, z, fwd, bwd, neg_norm, app_v); }
        if constexpr (DEG >= 3) { publish_edge_raw<V, PB2, R0,P0,S0, R1,P1,S1, R2,P2,S2, R3,P3,S3, R4,P4,S4, R5,P5,S5, R6,P6,S6>(lc0,lc1,lc2,lc3,lc4,lc5,lc6, app, z, fwd, bwd, neg_norm, app_v); }
        if constexpr (DEG >= 4) { publish_edge_raw<V, PB3, R0,P0,S0, R1,P1,S1, R2,P2,S2, R3,P3,S3, R4,P4,S4, R5,P5,S5, R6,P6,S6>(lc0,lc1,lc2,lc3,lc4,lc5,lc6, app, z, fwd, bwd, neg_norm, app_v); }
        if constexpr (DEG >= 5) { publish_edge_raw<V, PB4, R0,P0,S0, R1,P1,S1, R2,P2,S2, R3,P3,S3, R4,P4,S4, R5,P5,S5, R6,P6,S6>(lc0,lc1,lc2,lc3,lc4,lc5,lc6, app, z, fwd, bwd, neg_norm, app_v); }
        if constexpr (DEG >= 6) { publish_edge_raw<V, PB5, R0,P0,S0, R1,P1,S1, R2,P2,S2, R3,P3,S3, R4,P4,S4, R5,P5,S5, R6,P6,S6>(lc0,lc1,lc2,lc3,lc4,lc5,lc6, app, z, fwd, bwd, neg_norm, app_v); }
        if constexpr (DEG >= 7) { publish_edge_raw<V, PB6, R0,P0,S0, R1,P1,S1, R2,P2,S2, R3,P3,S3, R4,P4,S4, R5,P5,S5, R6,P6,S6>(lc0,lc1,lc2,lc3,lc4,lc5,lc6, app, z, fwd, bwd, neg_norm, app_v); }
    }

    //------------------------------------------------------------------
    // process_clm_first_col(): for a sub-iteration's first column only, where init_bwd_p4 has just left bwd[ROW] == identity.
    // Then c2v == fwd[POS] and the accumulate == v2c; eliding both by hand removes 2*DEG HMNMX2.
    template <int V, int DEG,
              int R0, int P0, int S0,
              int R1 = -1, int P1 = 0, int S1 = 0,
              int R2 = -1, int P2 = 0, int S2 = 0,
              int R3 = -1, int P3 = 0, int S3 = 0,
              class TFwd>
    __device__ __forceinline__
    void process_clm_first_col(word_t* app,
                               word_t* local_c2v,
                               int     z,
                               __half2 norm,
                               TFwd&   fwd,
                               word_t (&bwd)[SHUFFLED_ALGO62_PARITY],
                               const word_t (&llr_params)[SHUFFLED_ALGO62_NUM_VARS])
    {
        const __half2 neg_norm = __hneg2(norm);
        // C2V_raw == fwd[ROW][POS] (box with identity bwd elided); store raw for cross-lane (shift != 0) edges, exactly
        // as compute_local_c2v_raw would.
        word_t lc0 = fwd_get<R0, P0>(fwd);
        word_t lc1, lc2, lc3;
        if constexpr (S0 != 0) { local_c2v[(R0 * SHUFFLED_Z) + wrap_z_shift(z, S0)] = lc0; }
        if constexpr (DEG >= 2) { lc1 = fwd_get<R1, P1>(fwd); if constexpr (S1 != 0) { local_c2v[(R1 * SHUFFLED_Z) + wrap_z_shift(z, S1)] = lc1; } }
        if constexpr (DEG >= 3) { lc2 = fwd_get<R2, P2>(fwd); if constexpr (S2 != 0) { local_c2v[(R2 * SHUFFLED_Z) + wrap_z_shift(z, S2)] = lc2; } }
        if constexpr (DEG >= 4) { lc3 = fwd_get<R3, P3>(fwd); if constexpr (S3 != 0) { local_c2v[(R3 * SHUFFLED_Z) + wrap_z_shift(z, S3)] = lc3; } }
        __syncthreads();

        word_t app_v = llr_params[V];
        add_local_edge<R0, S0>(app_v, local_c2v, z, lc0, norm);
        if constexpr (DEG >= 2) { add_local_edge<R1, S1>(app_v, local_c2v, z, lc1, norm); }
        if constexpr (DEG >= 3) { add_local_edge<R2, S2>(app_v, local_c2v, z, lc2, norm); }
        if constexpr (DEG >= 4) { add_local_edge<R3, S3>(app_v, local_c2v, z, lc3, norm); }
        app[(V * SHUFFLED_Z) + z] = app_v;
        __syncthreads();

        publish_v2c_first<V, R0, P0, S0>(lc0, app, z, fwd, bwd, neg_norm, app_v);
        if constexpr (DEG >= 2) { publish_v2c_first<V, R1, P1, S1>(lc1, app, z, fwd, bwd, neg_norm, app_v); }
        if constexpr (DEG >= 3) { publish_v2c_first<V, R2, P2, S2>(lc2, app, z, fwd, bwd, neg_norm, app_v); }
        if constexpr (DEG >= 4) { publish_v2c_first<V, R3, P3, S3>(lc3, app, z, fwd, bwd, neg_norm, app_v); }
    }

    //------------------------------------------------------------------
    __device__ __forceinline__
    void init_bwd_p4(word_t (&bwd)[SHUFFLED_ALGO62_PARITY])
    {
        bwd[0] = box_plus_identity();
        bwd[1] = box_plus_identity();
        bwd[2] = box_plus_identity();
        bwd[3] = box_plus_identity();
    }

    //------------------------------------------------------------------
    // process_clm_identity_deg2(): degree-2 update for the parity columns V=23,24,25, whose two edges both have shift 0.
    // That makes the column intra-lane, so it drops the two per-column publish __syncthreads().
    template <int V, int R0, int P0, int R1, int P1, bool DUMP_APP = true, class TFwd>
    __device__ __forceinline__
    void process_clm_identity_deg2(word_t* app,
                                   int     z,
                                   __half2 norm,
                                   TFwd&   fwd,
                                   word_t (&bwd)[SHUFFLED_ALGO62_PARITY],
                                   const word_t (&ch)[SHUFFLED_ALGO62_NUM_VARS])
    {
        // Same norm-folding as process_clm_fixed: store/keep the unscaled box result and apply norm in the fused posterior/v2c FMAs.
        const __half2 neg_norm = __hneg2(norm);
        word_t lc0 = box_pair(fwd_get<R0, P0>(fwd), bwd[R0]);  // raw c2v
        word_t lc1 = box_pair(fwd_get<R1, P1>(fwd), bwd[R1]);  // raw c2v
        word_t app_v = ch[V];
        app_v = h2_fma(lc0, norm, app_v);
        app_v = h2_fma(lc1, norm, app_v);
        // Dead-store gating for the identity-shift parity columns V=23/24/25.
        // Nothing re-reads their posterior APP[V*Z+z]: each column's publish reads only its own APP[V], rebuild reads
        // fwd, init_fwd runs pre-loop, and the hard-decision writer emits info cols 0..21.
        // The store therefore exists only for the APP dump.
        // v2c below uses the register app_v, so fwd/bwd are the same either way.
        if constexpr (DUMP_APP) { app[(V * SHUFFLED_Z) + z] = app_v; }   // resident for APP dump
        word_t v2c0 = h2_fma(lc0, neg_norm, app_v);
        fwd_set<R0, P0>(fwd, v2c0);
        bwd[R0] = box_pair(bwd[R0], v2c0);
        word_t v2c1 = h2_fma(lc1, neg_norm, app_v);
        fwd_set<R1, P1>(fwd, v2c1);
        bwd[R1] = box_pair(bwd[R1], v2c1);
    }

    //------------------------------------------------------------------
    template <class TFwd>
    __device__ __forceinline__
    void process_algo62_first2(word_t* app,
                               word_t* local_c2v,
                               int     z,
                               __half2 norm,
                               TFwd&   fwd,
                               word_t (&bwd)[SHUFFLED_ALGO62_PARITY],
                               const word_t (&llr_params)[SHUFFLED_ALGO62_NUM_VARS])
    {
        // clm0 is the first column of every sub-iteration, so bwd is identity here and this takes the box-elided
        // first-column path (bit-identical).
        process_clm_first_col< 0, 4, 0,  0, 307, 1,  0,  76, 2,  0, 205, 3,  0, 276>(app, local_c2v, z, norm, fwd, bwd, llr_params);
        process_clm_fixed_pub< 1, 3, 1,2,0,3,4,5,6, 0,  1,  19, 2,  1, 250, 3,  1,  87>(app, local_c2v, z, norm, fwd, bwd, llr_params); // -> V25 reads bwd2 first
    }

    //------------------------------------------------------------------
    template <bool DUMP_APP = true, class TFwd>
    __device__ __forceinline__
    void process_algo62_first8(word_t* app,
                               word_t* local_c2v,
                               int     z,
                               __half2 norm,
                               TFwd&   fwd,
                               word_t (&bwd)[SHUFFLED_ALGO62_PARITY],
                               const word_t (&llr_params)[SHUFFLED_ALGO62_NUM_VARS])
    {
        process_algo62_first2(app, local_c2v, z, norm, fwd, bwd, llr_params);
        // Cols 25/24/23 are fully identity-shift (both edges shift 0): barrier-free intra-lane update (see process_clm_identity_deg2).
        // Nothing reads their posterior back in the ET or _core kernel, so DUMP_APP gates the store.
        process_clm_identity_deg2<25, 2, 2, 3, 2, DUMP_APP>(app, z, norm, fwd, bwd, llr_params);
        process_clm_identity_deg2<24, 1, 1, 2, 3, DUMP_APP>(app, z, norm, fwd, bwd, llr_params);
        process_clm_identity_deg2<23, 0, 2, 1, 2, DUMP_APP>(app, z, norm, fwd, bwd, llr_params);
        process_clm_fixed<22, 3, 0,  3,   1, 1,  3,   0, 3,  3,   1>(app, local_c2v, z, norm, fwd, bwd, llr_params);
        process_clm_fixed_pub<21, 3, 0,2,1,3,4,5,6, 0,  4, 346, 1,  4, 112, 3,  4, 357>(app, local_c2v, z, norm, fwd, bwd, llr_params); // -> V20(0,2,3)
        process_clm_fixed<20, 3, 0,  5, 330, 2,  4,  13, 3,  5,  39>(app, local_c2v, z, norm, fwd, bwd, llr_params);
    }

    //------------------------------------------------------------------
    template <bool DUMP_APP = true, class TFwd>
    __device__ __forceinline__
    void process_algo62_first14(word_t* app,
                                word_t* local_c2v,
                                int     z,
                                __half2 norm,
                                TFwd&   fwd,
                                word_t (&bwd)[SHUFFLED_ALGO62_PARITY],
                                const word_t (&llr_params)[SHUFFLED_ALGO62_NUM_VARS])
    {
        process_algo62_first8<DUMP_APP>(app, local_c2v, z, norm, fwd, bwd, llr_params);
        process_clm_fixed_pub<19, 3, 0,2,1,3,4,5,6, 0,  6, 180, 1,  5, 331, 2,  5, 205>(app, local_c2v, z, norm, fwd, bwd, llr_params); // -> V18(0,2,3)
        process_clm_fixed_pub<18, 3, 1,2,0,3,4,5,6, 0,  7, 242, 2,  6, 240, 3,  6, 271>(app, local_c2v, z, norm, fwd, bwd, llr_params); // -> V17(1,2,3)
        process_clm_fixed_pub<17, 3, 0,2,1,3,4,5,6, 1,  6, 114, 2,  7, 131, 3,  7, 300>(app, local_c2v, z, norm, fwd, bwd, llr_params); // -> V16(0,1,3)
        process_clm_fixed<16, 3, 0,  8, 106, 1,  7, 354, 3,  8, 304>(app, local_c2v, z, norm, fwd, bwd, llr_params);
        process_clm_fixed_pub<15, 3, 1,2,0,3,4,5,6, 0,  9, 215, 1,  8,  99, 2,  8,  53>(app, local_c2v, z, norm, fwd, bwd, llr_params); // -> V14(1,2,3)
        process_clm_fixed_pub<14, 3, 1,2,0,3,4,5,6, 1,  9, 217, 2,  9,  88, 3,  9, 212>(app, local_c2v, z, norm, fwd, bwd, llr_params); // -> V13(0,2,3)
    }

    //------------------------------------------------------------------
    template <bool DUMP_APP = true, class TFwd>
    __device__ __forceinline__
    void process_algo62_full(word_t* app,
                             word_t* local_c2v,
                             int     z,
                             __half2 norm,
                             TFwd&   fwd,
                             word_t (&bwd)[SHUFFLED_ALGO62_PARITY],
                             const word_t (&llr_params)[SHUFFLED_ALGO62_NUM_VARS])
    {
        process_algo62_first14<DUMP_APP>(app, local_c2v, z, norm, fwd, bwd, llr_params);
        process_clm_fixed_pub<13, 3, 0,2,1,3,4,5,6, 0, 10, 357, 2, 10, 200, 3, 10, 341>(app, local_c2v, z, norm, fwd, bwd, llr_params); // -> V12(0,1,3)
        process_clm_fixed<12, 3, 0, 11,  17, 1, 10, 342, 3, 11, 231>(app, local_c2v, z, norm, fwd, bwd, llr_params);
        process_clm_fixed_pub<11, 3, 0,2,1,3,4,5,6, 0, 12, 109, 1, 11, 295, 3, 12, 305>(app, local_c2v, z, norm, fwd, bwd, llr_params); // -> V10(0,2,3)
        process_clm_fixed<10, 3, 0, 13, 288, 2, 11, 129, 3, 13, 132>(app, local_c2v, z, norm, fwd, bwd, llr_params);
        process_clm_fixed_pub< 9, 3, 1,2,0,3,4,5,6, 0, 14, 317, 1, 12, 178, 2, 12,  63>(app, local_c2v, z, norm, fwd, bwd, llr_params); // -> V8(1,2,3)
        process_clm_fixed< 8, 3, 1, 13, 331, 2, 13, 160, 3, 14,  56>(app, local_c2v, z, norm, fwd, bwd, llr_params);
        process_clm_fixed_pub< 7, 3, 1,2,0,3,4,5,6, 1, 14, 331, 2, 14, 267, 3, 15, 153>(app, local_c2v, z, norm, fwd, bwd, llr_params); // -> V6(0,2,3)
        process_clm_fixed< 6, 3, 0, 15, 216, 2, 15, 161, 3, 16, 199>(app, local_c2v, z, norm, fwd, bwd, llr_params);
        process_clm_fixed_pub< 5, 3, 1,2,0,3,4,5,6, 0, 16, 181, 1, 15, 144, 2, 16, 256>(app, local_c2v, z, norm, fwd, bwd, llr_params); // -> V4(1,2,3)
        process_clm_fixed_pub< 4, 3, 0,2,1,3,4,5,6, 1, 16, 288, 2, 17, 332, 3, 17, 275>(app, local_c2v, z, norm, fwd, bwd, llr_params); // -> V3(0,1,3)
        process_clm_fixed< 3, 3, 0, 17, 369, 1, 17,  73, 3, 18,   0>(app, local_c2v, z, norm, fwd, bwd, llr_params);
        process_clm_fixed< 2, 3, 0, 18,  50, 1, 18,  76, 2, 18, 328>(app, local_c2v, z, norm, fwd, bwd, llr_params);
    }


    //------------------------------------------------------------------
    template <bool DUMP_APP = true, class TFwd>
    __device__
    void do_algo62_iteration_p4_scheduled(char*   smem,
                                          __half2 norm,
                                          TFwd&   fwd,
                                          int32_t sub_iter,
                                          const word_t (&llr_params)[SHUFFLED_ALGO62_NUM_VARS],
                                          bool    do_final_rebuild = true)
    {
        word_t* app       = app_smem(smem);
        word_t* local_c2v = app + app_words(SHUFFLED_ALGO62_PARITY);
        const int z       = threadIdx.x;

        word_t bwd[SHUFFLED_ALGO62_PARITY];
        init_bwd_p4(bwd);

        switch(sub_iter & 3)
        {
        case 0:
        {
            const word_t tail0 = fwd_get<0, 1>(fwd);
            const word_t tail1 = fwd_get<1, 0>(fwd);
            const word_t tail2 = fwd_get<2, 1>(fwd);
            const word_t tail3 = fwd_get<3, 1>(fwd);
            process_algo62_first2(app, local_c2v, z, norm, fwd, bwd, llr_params);
            rebuild_fwd_visited_prefix_p4<1, 0, 1, 1>(fwd, tail0, tail1, tail2, tail3);
            break;
        }
        case 1:
        {
            const word_t tail0 = fwd_get<0, 5>(fwd);
            const word_t tail1 = fwd_get<1, 4>(fwd);
            const word_t tail2 = fwd_get<2, 4>(fwd);
            const word_t tail3 = fwd_get<3, 5>(fwd);
            process_algo62_first8<DUMP_APP>(app, local_c2v, z, norm, fwd, bwd, llr_params);
            rebuild_fwd_visited_prefix_p4<5, 4, 4, 5>(fwd, tail0, tail1, tail2, tail3);
            break;
        }
        case 2:
        {
            const word_t tail0 = fwd_get<0, 9>(fwd);
            const word_t tail1 = fwd_get<1, 9>(fwd);
            const word_t tail2 = fwd_get<2, 9>(fwd);
            const word_t tail3 = fwd_get<3, 9>(fwd);
            process_algo62_first14<DUMP_APP>(app, local_c2v, z, norm, fwd, bwd, llr_params);
            rebuild_fwd_visited_prefix_p4<9, 9, 9, 9>(fwd, tail0, tail1, tail2, tail3);
            break;
        }
        default:
            process_algo62_full<DUMP_APP>(app, local_c2v, z, norm, fwd, bwd, llr_params);
            // The trailing fwd rebuild only stages the forward products for the next iteration's sub-iter 0.
            // On the final iteration there is no next pass: the hard-decision output and the per-iteration APP dump
            // both read the posterior from shared APP, already finalized by process_algo62_full above, never from
            // 'fwd'.
            // So skipping it on the last iteration leaves the dumped APP and the decoded bits unchanged, and drops ~76 box_plus.
            if(do_final_rebuild)
            {
                rebuild_fwd_from_staged_v2c_p4(fwd);
            }
            break;
        }
    }

    //------------------------------------------------------------------
    template <bool DUMP_APP = true, class TFwd>
    __device__
    void do_algo62_iteration_p4(char*   smem,
                                __half2 norm,
                                TFwd&   fwd,
                                const word_t (&llr_params)[SHUFFLED_ALGO62_NUM_VARS],
                                bool    is_last_iteration = false)
    {
        do_algo62_iteration_p4_scheduled<DUMP_APP>(smem, norm, fwd, 0, llr_params);
        do_algo62_iteration_p4_scheduled<DUMP_APP>(smem, norm, fwd, 1, llr_params);
        do_algo62_iteration_p4_scheduled<DUMP_APP>(smem, norm, fwd, 2, llr_params);
        do_algo62_iteration_p4_scheduled<DUMP_APP>(smem, norm, fwd, 3, llr_params, /*do_final_rebuild=*/!is_last_iteration);
    }

} // namespace

namespace
{
    template <bool ENABLE_ACCESSORY_FEATURES, bool DUMP_APP>
    __device__ __forceinline__
    void ldpc2_BG1_shuffled_tb_body(cuphyLDPCDecodeDesc_t decodeDesc)
    {
        extern __shared__ char smem[];

        word_t fwd[SHUFFLED_ALGO62_PARITY][SHUFFLED_MAX_ROW_DEGREE];

        // Prologue: find the TB token, stage the channel_LLRs into APP, build
        // the forward-suffix state 'fwd'. The token scan runs on every warp and
        // is __shfl-broadcast, so it needs no shared hand-off or barrier. Output
        // The epilogue builds the output params, keeping their registers off the iteration loop.
        //
        // The load and the init scan are interleaved to reduce latency.
        const tb_token tok = find_block_tb_token_allwarp<2>(decodeDesc, blockIdx.x);
        const ldpc_dec_loader_params<__half2> llr_params(smem, decodeDesc, loader_token(tok));
        load_channel_first_half(smem, llr_params);            // stage cols 2..13 + barrier
        split_ldg_t pf0[3], pf1[3];
        prefetch_channel_second_half(llr_params, pf0, pf1);   // issue cols 14..25 loads
        word_t acc0, acc1, acc2, acc3;
        init_fwd_upper(smem, fwd, acc0, acc1, acc2, acc3);    // reads cols 2..13 (overlaps loads)
        store_channel_second_half(smem, llr_params, pf0, pf1);// stage cols 14..25 + punct + barrier
        init_fwd_lower(smem, fwd, acc0, acc1, acc2, acc3);    // reads cols 14..25, then 1, 0

        // Keep the clamped channel_LLR in registers for columns 23-25, which rebuild their posterior from it on every
        // visit and would otherwise lose it once the loop overwrites APP with posteriors.
        word_t ch_cache[SHUFFLED_ALGO62_NUM_VARS];
        const word_t* ch_src = app_smem(smem);
        #pragma unroll
        for(int V = 0; V < SHUFFLED_ALGO62_NUM_VARS; ++V)
        {
            ch_cache[V] = ch_src[(V * SHUFFLED_Z) + threadIdx.x];
        }

        // norm is config-uniform, so convert it once per decode.
        const cuphyLDPCDecodeConfigDesc_t config = decodeDesc.config;
        const __half2 norm = half2_from_raw(config.norm.f16x2);

        // Early termination exists only in the ET twin.
        // If ENABLE_ACCESSORY_FEATURES is false:
        // - The context, the CRC state and the check below all compile out, and
        // - no ET shmem is reserved.
        // CRC goes through the shared CLMAD x2 dispatch (ldpc2_crc_dispatch.cuh),
        // same as algo55/algo56: one pass covers both codewords per check.
        using et_traits = ldpc2::et_crc_traits<app_buf_t>;
        [[maybe_unused]] ldpc_et_context_x2_t* et_ctx = nullptr;
        if constexpr(ENABLE_ACCESSORY_FEATURES)
        {
            et_ctx = ldpc2::get_et_ctx_ptr<ldpc_et_context_x2_t>(
                smem, static_cast<uint32_t>(get_shmem_required(SHUFFLED_ALGO62_PARITY)));
        }
        ldpc2::early_term_initialize_if_enabled<ENABLE_ACCESSORY_FEATURES, et_traits::cw_per_cta>(
            et_ctx, decodeDesc, blockIdx.x);

        // One iteration is 4 sub-iterations over growing column sets: 0,1 | +25..20 | +19..14 | +13..2
        int32_t iter = 0;
        auto crc = et_traits::failure;
        while(iter < config.max_iterations)
        {
            do_algo62_iteration_p4<DUMP_APP>(smem, norm, fwd, ch_cache,
                /*is_last_iteration=*/((iter + 1) >= config.max_iterations));

            ldpc_dump_app_x2<DUMP_APP>(decodeDesc, tok,
                reinterpret_cast<const app_buf_t*>(smem), iter, app_words(SHUFFLED_ALGO62_PARITY));

            ++iter;

            // CRC every iteration, no bit-flip gate, so ET can exit after iteration 1.
            if(ldpc2::accessory_flag_enabled<ENABLE_ACCESSORY_FEATURES>(
                   decodeDesc.config.flags, CUPHY_LDPC_DECODE_EARLY_TERM))
            {
                crc = ldpc2::should_terminate_early_crc_no_bitflip<SHUFFLED_BG>(
                    decodeDesc,
                    blockIdx.x,
                    reinterpret_cast<const app_buf_t*>(smem),
                    et_ctx,
                    iter - 1);
                if(crc == 0)
                {
                    break;
                }
            }
        }

        // Hard-decision output
        const ldpc_dec_output_params<__half2> hard_out_params(decodeDesc, output_token(tok));
        ldpc_dec_output_x2_all_warps<CUPHY_LDPC_BG1_INFO_NODES>(hard_out_params, reinterpret_cast<const app_buf_t*>(smem));
        if(ldpc2::accessory_flag_enabled<ENABLE_ACCESSORY_FEATURES>(
               decodeDesc.config.flags, CUPHY_LDPC_DECODE_EARLY_TERM))
        {
            ldpc2::ldpc_dec_crc_output(decodeDesc, blockIdx.x, crc);
        }
        if(ldpc2::accessory_flag_enabled<ENABLE_ACCESSORY_FEATURES>(
               decodeDesc.config.flags, CUPHY_LDPC_DECODE_WRITE_ITER_COUNT))
        {
            ldpc2::ldpc_dec_iter_output<app_buf_t>(decodeDesc, blockIdx.x, iter);
        }
    }
} // namespace

////////////////////////////////////////////////////////////////////////
// Two kernel twins share one decode body, and LDPC_LAUNCH_TB_KERNEL picks one
// per launch from the decode flags:
// - ET twin: compiles in the ET check, the CRC writer and the iteration-count
//   writer, and reserves the ET context in shared memory. Each of the three is
//   still gated at run time by its own flag.
// - _core kernel: Reserves no ET context and needs fewer registers.
//
// ldpc2_BG1_shuffled_tb(): the ET twin.
extern "C"
__global__ __launch_bounds__(MAX_THREADS_PER_CTA, MIN_CTA_PER_SM_ALGO62)
void ldpc2_BG1_shuffled_tb(cuphyLDPCDecodeDesc_t decodeDesc)
{
    ldpc2_BG1_shuffled_tb_body<true, false>(decodeDesc);
}

////////////////////////////////////////////////////////////////////////
// ldpc2_BG1_shuffled_tb_core(): the accessory-free core kernel.
extern "C"
__global__ __launch_bounds__(MAX_THREADS_PER_CTA, MIN_CTA_PER_SM_ALGO62)
void ldpc2_BG1_shuffled_tb_core(cuphyLDPCDecodeDesc_t decodeDesc)
{
    ldpc2_BG1_shuffled_tb_body<false, false>(decodeDesc);
}

#if CUPHY_LDPC_SPLIT_DUMP_KERNELS
////////////////////////////////////////////////////////////////////////
// ldpc2_BG1_shuffled_tb_dumpApp()
// ET-free: an early exit would truncate the per-iteration APP the LLR check reads.
extern "C"
__global__ __launch_bounds__(MAX_THREADS_PER_CTA, MIN_CTA_PER_SM_ALGO62)
void ldpc2_BG1_shuffled_tb_dumpApp(cuphyLDPCDecodeDesc_t decodeDesc)
{
    ldpc2_BG1_shuffled_tb_body<false, true>(decodeDesc);
}
#endif

namespace ldpc2
{

////////////////////////////////////////////////////////////////////////
// bg1_shuffled_z384_p4_x2::bg1_shuffled_z384_p4_x2()
bg1_shuffled_z384_p4_x2::bg1_shuffled_z384_p4_x2(ldpc::decoder& dec)
{
    const int MAX_SHMEM_REQUIRED = get_shmem_launch_required(SHUFFLED_ALGO62_PARITY);
    const int MAX_SHMEM        = dec.max_shmem_per_block_optin();

    typedef std::pair<const void*, int> func_attr_t;
    std::array<func_attr_t, CUPHY_LDPC_SPLIT_DUMP_KERNELS ? 3 : 2> func_attrs =
    {
        func_attr_t((const void*)ldpc2_BG1_shuffled_tb, std::min(MAX_SHMEM_REQUIRED, MAX_SHMEM)),
        func_attr_t((const void*)ldpc2_BG1_shuffled_tb_core, std::min(MAX_SHMEM_REQUIRED, MAX_SHMEM))
#if CUPHY_LDPC_SPLIT_DUMP_KERNELS
        ,
        func_attr_t((const void*)ldpc2_BG1_shuffled_tb_dumpApp, std::min(MAX_SHMEM_REQUIRED, MAX_SHMEM))
#endif
    };
    for(func_attr_t f_a : func_attrs)
    {
        cudaError_t e = cudaFuncSetAttribute(f_a.first,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             f_a.second);
        if(cudaSuccess != e)
        {
            throw cuphy_i::cuda_exception(e);
        }
    }
    DEBUG_PRINT_FUNC_ATTRIBUTES(ldpc2_BG1_shuffled_tb);
    DEBUG_PRINT_FUNC_ATTRIBUTES(ldpc2_BG1_shuffled_tb_core);
#if CUPHY_LDPC_SPLIT_DUMP_KERNELS
    DEBUG_PRINT_FUNC_ATTRIBUTES(ldpc2_BG1_shuffled_tb_dumpApp);
#endif
}
////////////////////////////////////////////////////////////////////////
// bg1_shuffled_z384_p4_x2::decode_tb()
cuphyStatus_t bg1_shuffled_z384_p4_x2::decode_tb(ldpc::decoder&               dec,
                                                 const cuphyLDPCDecodeDesc_t& decodeDesc,
                                                 cudaStream_t                 strm)
{
    DEBUG_PRINTF("ldpc2::bg1_shuffled_z384_p4_x2::decode_tb()\n");

    cuphyStatus_t s = CUPHY_STATUS_NOT_SUPPORTED;

    if(decodeDesc.config.llr_type == CUPHY_R_16F && can_decode_config(dec, decodeDesc.config))
    {
        dim3 blkDim(decodeDesc.config.Z);
        dim3 grdDim(ldpc::decoder::get_total_num_codeword_pairs(decodeDesc));

        const uint32_t SHMEM_SIZE = get_shmem_launch_required(SHUFFLED_ALGO62_PARITY);

        const bool dump_app = (0 != (decodeDesc.config.flags & CUPHY_LDPC_DECODE_DUMP_INTERM));
#if CUPHY_LDPC_SPLIT_DUMP_KERNELS
        if(dump_app)
        {
            // The dump twin has no ET context, so it takes the lean size.
            const uint32_t dump_shmem =
                ldpc2::shmem_size_for_selected_kernel<ldpc_et_context_x2_t>(SHMEM_SIZE, 0u);
            DEBUG_PRINT_FUNC_MAX_BLOCKS(ldpc2_BG1_shuffled_tb_dumpApp, blkDim, dump_shmem);
            s = launch_kernel_driver(ldpc2_BG1_shuffled_tb_dumpApp, grdDim, blkDim, dump_shmem, strm, decodeDesc);
        }
        else
#else
        (void)dump_app;
#endif
        {
            DEBUG_PRINT_FUNC_MAX_BLOCKS(ldpc2_BG1_shuffled_tb, blkDim, SHMEM_SIZE);
            s = LDPC_LAUNCH_TB_KERNEL(ldpc2_BG1_shuffled_tb, decodeDesc.config.flags,
                                  grdDim, blkDim, SHMEM_SIZE, strm, decodeDesc);
        }
    }

    return LDPC_DEBUG_SYNC(s);
}
////////////////////////////////////////////////////////////////////////
// bg1_shuffled_z384_p4_x2::get_workspace_size()
std::pair<bool, size_t> bg1_shuffled_z384_p4_x2::get_workspace_size(const ldpc::decoder&,
                                                                    const cuphyLDPCDecodeConfigDesc_t&,
                                                                    int)
{
    return std::pair<bool, size_t>(true, 0);
}
////////////////////////////////////////////////////////////////////////
// bg1_shuffled_z384_p4_x2::can_decode_config()
bool bg1_shuffled_z384_p4_x2::can_decode_config(const ldpc::decoder&               dec,
                                                const cuphyLDPCDecodeConfigDesc_t& cfg)
{
    // Three are correctness preconditions: Kb == 22, since the writer emits 22 * Z bits whatever cfg.Kb says and a
    // smaller Kb overruns the caller's buffer; no soft output, since there is no writer for it; and max_iterations >=
    // 1, since 0 would publish the {1,1} sentinel as a CRC.
    if((cfg.llr_type != CUPHY_R_16F)                             ||
       (cfg.BG != SHUFFLED_BG)                                   ||
       (cfg.Kb != CUPHY_LDPC_BG1_INFO_NODES)                     ||
       (0 != (cfg.flags & CUPHY_LDPC_DECODE_WRITE_SOFT_OUTPUTS)) ||
       (cfg.num_parity_nodes != SHUFFLED_ALGO62_PARITY)          ||
       (cfg.Z != SHUFFLED_Z)                                     ||
       (cfg.max_iterations < 1))
    {
        return false;
    }

    const uint32_t SHMEM_SIZE = get_shmem_launch_required(SHUFFLED_ALGO62_PARITY);
    return (static_cast<int>(SHMEM_SIZE) * MIN_CTA_PER_SM_ALGO62 <= dec.max_shmem_per_block_optin());
}
////////////////////////////////////////////////////////////////////////
// bg1_shuffled_z384_p4_x2::get_launch_config()
cuphyStatus_t bg1_shuffled_z384_p4_x2::get_launch_config(const ldpc::decoder&           dec,
                                                         cuphyLDPCDecodeLaunchConfig_t& launchConfig)
{
    const cuphyLDPCDecodeConfigDesc_t& config = launchConfig.decode_desc.config;
    if(!can_decode_config(dec, config))
    {
        return CUPHY_STATUS_UNSUPPORTED_CONFIG;
    }

#if CUDART_VERSION >= 11000
    launchConfig.kernel_node_params_driver.blockDimX = SHUFFLED_Z;
    launchConfig.kernel_node_params_driver.blockDimY = 1;
    launchConfig.kernel_node_params_driver.blockDimZ = 1;

    launchConfig.kernel_node_params_driver.gridDimX =
        ldpc::decoder::get_total_num_codeword_pairs(launchConfig.decode_desc);
    launchConfig.kernel_node_params_driver.gridDimY = 1;
    launchConfig.kernel_node_params_driver.gridDimZ = 1;

    launchConfig.kernel_node_params_driver.extra        = nullptr;
    launchConfig.kernel_node_params_driver.kernelParams = launchConfig.kernel_args;

    const uint32_t SHMEM_SIZE = get_shmem_launch_required(SHUFFLED_ALGO62_PARITY);
    const bool dump_app = (0 != (config.flags & CUPHY_LDPC_DECODE_DUMP_INTERM));
    // The lean and dump twins carry no ET context, so they take the base size.
    launchConfig.kernel_node_params_driver.sharedMemBytes =
        ldpc2::shmem_size_for_selected_kernel<ldpc_et_context_x2_t>(SHMEM_SIZE, dump_app ? 0u : config.flags);

    cudaFunction_t deviceFunction;
    MemtraceDisableScope md;
#if CUPHY_LDPC_SPLIT_DUMP_KERNELS
    const void* kernel_func = dump_app ?
        (const void*)ldpc2_BG1_shuffled_tb_dumpApp :
        LDPC_TB_KERNEL_SYMBOL(ldpc2_BG1_shuffled_tb, config.flags);
#else
    (void)dump_app;
    const void* kernel_func = LDPC_TB_KERNEL_SYMBOL(ldpc2_BG1_shuffled_tb, config.flags);
#endif
    cudaError_t e = cudaGetFuncBySymbol(&deviceFunction, kernel_func);
    if(e != cudaSuccess)
    {
        return CUPHY_STATUS_INTERNAL_ERROR;
    }
    launchConfig.kernel_node_params_driver.func = static_cast<CUfunction>(deviceFunction);
#endif

    launchConfig.kernel_args[0] = &launchConfig.decode_desc;

    return CUPHY_STATUS_SUCCESS;
}

} // namespace ldpc2
