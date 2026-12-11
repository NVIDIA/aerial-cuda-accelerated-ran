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

#include <array>
#include <utility>

#include "ldpc2_algo103_clm_pairs.cuh"
#include "ldpc2_algo103_clm_pairs.hpp"

namespace
{
namespace algo103_clm_pairs
{
    // Library min-sum scale as an immediate operand, so no register holds it
    // across the BP loop.  For BG1 with mb = 4 parity rows,
    // decoder::set_normalization() stores the table entry 0.79f, i.e., fp16 bits
    // 0x3A52.  Any other config.norm (e.g., cuphy_ex_ldpc -m) launches
    // ldpc2_BG1_algo103_clm_pairs_tb_custom_norm, so the numerics follow
    // config.norm.
    static constexpr uint16_t ALGO103_NORM_F16_BITS = 0x3A52;

    __device__ __forceinline__
    __half2 library_norm()
    {
        __half2_raw r;
        r.x = ALGO103_NORM_F16_BITS;
        r.y = ALGO103_NORM_F16_BITS;
        return half2_from_raw(r);
    }

    bool is_library_norm(const cuphyLDPCDecodeConfigDesc_t& cfg)
    {
        return (cfg.norm.f16x2.x == ALGO103_NORM_F16_BITS) &&
               (cfg.norm.f16x2.y == ALGO103_NORM_F16_BITS);
    }

    // Ballots the hard decisions of column V at physical entry u.  Lane V keeps
    // the 2 votes: codeword 0 in output[0], codeword 1 in output[1].
    template <int V>
    __device__ __forceinline__
    void output_ballot(const word_t* app, int u, int lane, uint32_t (&output)[2])
    {
        const __half2 fp16x2(app[pair_word(pair_base_word(V), u)].f16x2);
        const uint32_t vote0 = __ballot_sync(c_ldpc_full_warp_mask, llr_hard_decision(fp16x2.x));
        const uint32_t vote1 = __ballot_sync(c_ldpc_full_warp_mask, llr_hard_decision(fp16x2.y));
        if(lane == V)
        {
            output[0] = vote0;
            output[1] = vote1;
        }
    }

    template <int... Vs>
    __device__ __forceinline__
    void output_ballots(const word_t* app, int z, int lane, uint32_t (&output)[2],
                        std::integer_sequence<int, Vs...>)
    {
        // Physical entry of logical entry z in column V: (z - RHO[V]) mod Z.  RHO is a
        // compile-time constant here, and a column with RHO = 0 needs no wrap at all.
        (output_ballot<Vs>(app,
                           (pair_rho(Vs) == 0)
                               ? z
                               : ((z >= pair_rho(Vs)) ? (z - pair_rho(Vs))
                                                      : (z + ALGO103_Z - pair_rho(Vs))),
                           lane, output),
         ...);
    }

    //------------------------------------------------------------------
    // output_x2_all_warps()
    // Column-pair version of ldpc_dec_output_x2_all_warps<22>: it writes the
    // same packed words, but assigns them to warps by column.  Thread z reads
    // logical entry z of every systematic column V0..V21 and votes with
    // __ballot_sync, so warp w forms output word V*(Z/32) + w, i.e., bits
    // [V*Z + 32w, V*Z + 32w + 32), of each column V.  Lane V of warp w stores
    // that word for codeword 0, and for codeword 1 when the CTA has 2
    // codewords.  V is a compile-time constant in every ballot, so the
    // column-pair address folds into immediates.
    __device__ __forceinline__
    void output_x2_all_warps(const ldpc_dec_output_params<__half2>& params, const word_t* app)
    {
        constexpr int THREADS_PER_WARP = 32;
        constexpr int WORDS_PER_COL    = ALGO103_Z / THREADS_PER_WARP;
        static_assert((ALGO103_Z % THREADS_PER_WARP) == 0, "warp would straddle a column");
        static_assert(ALGO103_INFO_NODES <= THREADS_PER_WARP, "one storing lane per column");
        const int WARP_IDX = static_cast<int>(threadIdx.x) / THREADS_PER_WARP;
        const int LANE     = static_cast<int>(threadIdx.x) % THREADS_PER_WARP;

        uint32_t output[2] = {0, 0};
        output_ballots(app, static_cast<int>(threadIdx.x), LANE, output,
                       std::make_integer_sequence<int, ALGO103_INFO_NODES>{});
        if(LANE < ALGO103_INFO_NODES)
        {
            const int output_idx = LANE * WORDS_PER_COL + WARP_IDX;
            params.dst_gmem[output_idx] = output[0];
            if(2 == params.num_out_cw)
            {
                params.dst_gmem[output_idx + params.out_stride_words] = output[1];
            }
        }
    }

    //------------------------------------------------------------------
    // load_channel_app_token_nobar()
    // Column-pair version of the loader in ldpc2_algo103.cuh: the barrier-free
    // token search, then algo103_llr_loader_narrow's loads, interleave and
    // clamp, with each 16-byte chunk stored by store_app_chunk into the
    // column-pair layout.  V0/V1 are punctured and not loaded.  A one-codeword
    // pair interleaves zeros as codeword 1.  The trailing CTA barrier publishes
    // V2..V25 before the collapsed first iteration reads them.
    __device__ __forceinline__
    tb_token load_channel_app_token_nobar(char*                        dst_smem,
                                          const cuphyLDPCDecodeDesc_t& decodeDesc,
                                          int                          decodeIndex)
    {
        using loader = algo103_llr_loader_narrow;
        constexpr int LDG_BYTES       = static_cast<int>(sizeof(uint2));
        constexpr int CTA_LDG_BYTES   = ALGO103_Z * LDG_BYTES;
        constexpr int STS_WORDS       = static_cast<int>(sizeof(uint4) / sizeof(word_t));
        constexpr int CTA_STORE_WORDS = ALGO103_Z * STS_WORDS;
        static_assert(loader::PUNCTURED_BYTES + loader::BATCH_SIZE * CTA_LDG_BYTES ==
                          (ALGO103_INFO_NODES + ALGO103_PARITY) * ALGO103_Z *
                              static_cast<int>(sizeof(__half)),
                      "V2..V25 must be exactly six full CTA load batches");
        // store_app_chunk reads c_pair_map at a warp-uniform column.
        static_assert((ALGO103_Z % (32 * STS_WORDS)) == 0,
                      "the 32 chunks of a warp must lie in one column");
        // store_app_chunk writes a parity column's chunk with one STS.128.
        static_assert(((CUPHY_LDPC_NUM_PUNCTURED_NODES * ALGO103_Z) % STS_WORDS) == 0,
                      "every chunk must start on a 16-byte boundary");

        const tb_token                        tok = find_block_tb_token_allwarp<2>(decodeDesc, decodeIndex);
        const ldpc_dec_loader_params<__half2> params(dst_smem, decodeDesc, loader_token(tok));

        const char* input0 = static_cast<const char*>(params.src_gmem);
        const char* input1 = input0 +
                             (params.src_stride_elements * static_cast<int>(sizeof(__half)));
        const int thread_load_offset = loader::PUNCTURED_BYTES + (static_cast<int>(threadIdx.x) * LDG_BYTES);

        uint2 llr0[loader::BATCH_SIZE];
        uint2 llr1[loader::BATCH_SIZE];

        // Launch every useful request before consuming any result.
        #pragma unroll
        for(int ii = 0; ii < loader::BATCH_SIZE; ++ii)
        {
            llr0[ii] = *reinterpret_cast<const uint2*>(input0 + thread_load_offset + (ii * CTA_LDG_BYTES));
        }
        if(params.max_cta_cw_index > 0)
        {
            #pragma unroll
            for(int ii = 0; ii < loader::BATCH_SIZE; ++ii)
            {
                llr1[ii] = *reinterpret_cast<const uint2*>(input1 + thread_load_offset + (ii * CTA_LDG_BYTES));
            }
        }

        #pragma unroll
        for(int ii = 0; ii < loader::BATCH_SIZE; ++ii)
        {
            const uint2 second = (params.max_cta_cw_index > 0) ? llr1[ii] : make_uint2(0u, 0u);
            uint4 store = interleave_llr(llr0[ii], second);
            store = llr_op_clamp<__half, uint4>::apply(store, params.clamp_value);
            // Flat APP word index of this chunk; V2 starts at word 2Z.
            const int word_idx = (CUPHY_LDPC_NUM_PUNCTURED_NODES * ALGO103_Z) +
                                 (static_cast<int>(threadIdx.x) * STS_WORDS) +
                                 (ii * CTA_STORE_WORDS);
            store_app_chunk(params.dst_smem, word_idx, store);
        }
        __syncthreads();
        return tok;
    }

    //------------------------------------------------------------------
    // dump_app_x2()
    // Column-pair version of ldpc_dump_app_x2: the per-iteration APP dump
    // (CUPHY_LDPC_DECODE_DUMP_INTERM) for the --llr_check / --llr_diff
    // harnesses.  Element V*Z + u of each codeword's fp16 array holds logical
    // entry u of column V, as in the flat layout.
    // Thread z writes, for each codeword of the pair:
    //  - V0..V21: logical entry z, read from the column-pair layout;
    //  - V22: entry (z + 1) mod Z from post.p22 (row 3 leaves the shared copy
    //    stale);
    //  - V23..V25: entry z from post.p23..p25.
    // Ends with a CTA barrier, so the next row cannot store to a word that
    // another thread still reads here.
    __device__ __forceinline__
    void dump_app_x2(const cuphyLDPCDecodeDesc_t& decodeDesc,
                     tb_token                     tok,
                     const word_t*                app,
                     const inlane_post_p4_t&      post,
                     int                          itr)
    {
        // offset_from_token is TB-local; ldpc_dec_interm_results indexes
        // decodeDesc-wide, so add the codewords of the preceding TBs.
        const int tb  = tb_from_token(tok);
        int       cw0 = offset_from_token(tok);
        if(nullptr != decodeDesc.interm_results)
        {
            for(int i = 0; (i < tb) && (i < CUPHY_LDPC_DECODE_DESC_MAX_TB); ++i)
            {
                cw0 += decodeDesc.interm_results[i].num_codewords;
            }
        }
        const int num_cw = is_partial_from_token(tok) ? 1 : 2;
        const int z      = static_cast<int>(threadIdx.x);
        for(int cw = 0; cw < num_cw; ++cw)
        {
            const ldpc_dec_interm_results results(decodeDesc, cw0 + cw);
            if((nullptr == results.results_p) || (nullptr == results.results_p->app_addr))
            {
                continue;
            }
            __half* dst = results.get_app_base<__half>(itr);
            for(int v = 0; v < ALGO103_INFO_NODES; ++v)
            {
                const int2    map       = c_pair_map[v];
                const int     base_word = map.x;
                const int     rho       = map.y;
                const __half2 w(app[pair_word(base_word, wrap_z_shift(z, ALGO103_Z - rho))].f16x2);
                dst[(v * ALGO103_Z) + z] = (0 == cw) ? w.x : w.y;
            }
            const int z_next = wrap_z_shift(z, 1);
            const __half2 p22(post.p22.f16x2);
            const __half2 p23(post.p23.f16x2);
            const __half2 p24(post.p24.f16x2);
            const __half2 p25(post.p25.f16x2);
            dst[(22 * ALGO103_Z) + z_next] = (0 == cw) ? p22.x : p22.y;
            dst[(23 * ALGO103_Z) + z]      = (0 == cw) ? p23.x : p23.y;
            dst[(24 * ALGO103_Z) + z]      = (0 == cw) ? p24.x : p24.y;
            dst[(25 * ALGO103_Z) + z]      = (0 == cw) ? p25.x : p25.y;
        }
        __syncthreads();
    }

    //------------------------------------------------------------------
    // ldpc2_BG1_algo103_clm_pairs_tb_body()
    // ldpc2_BG1_algo103_tb_body of ldpc2_algo103.cu, with the column-pair
    // loader, row updates and hard-decision output.  LIBRARY_NORM selects the
    // min-sum scale: the immediate library_norm(), or config.norm.  DUMP adds
    // dump_app_x2 after every iteration.
    template <bool LIBRARY_NORM, bool DUMP = false>
    __device__ __forceinline__
    void ldpc2_BG1_algo103_clm_pairs_tb_body(cuphyLDPCDecodeDesc_t decodeDesc)
    {
        extern __shared__ char smem[];

        const tb_token tok = load_channel_app_token_nobar(smem, decodeDesc, blockIdx.x);

        const cuphyLDPCDecodeConfigDesc_t config = decodeDesc.config;
        const __half2 norm = LIBRARY_NORM ? library_norm() : norm_from_config(config);

        c2v_store_t c2v;
        init_c2v_zero_reg_p4(c2v);

        word_t* const app = app_smem(smem);
        const int       z = threadIdx.x;
        inlane_post_p4_t post;
        load_inlane_post_p4(app, z, post);

        // Iteration 0 runs unconditionally; can_decode_config requires
        // max_iterations >= 1.
        int32_t iter = 0;
        run_layered_rows_iter0_punctured(app, z, norm, c2v, post);
        if constexpr(DUMP) { dump_app_x2(decodeDesc, tok, app, post, iter); }
        iter = 1;
        if(iter < config.max_iterations)
        {
            pf_row0_t pf0 = run_iter_pf_seed(app, z, norm, c2v, post);
            if constexpr(DUMP) { dump_app_x2(decodeDesc, tok, app, post, iter); }
            ++iter;
            while(iter < config.max_iterations)
            {
                pf0 = run_iter_pf_carry(app, z, norm, c2v, post, pf0);
                if constexpr(DUMP) { dump_app_x2(decodeDesc, tok, app, post, iter); }
                ++iter;
            }
        }

        // The final iteration's closing barrier publishes the 22 systematic
        // columns that the hard-decision output reads.  The output parameters
        // are built only here, so their registers are not held across the BP
        // loop.
        const ldpc_dec_output_params<__half2> hard_out_params(decodeDesc, output_token(tok));
        output_x2_all_warps(hard_out_params, app);
    }
} // namespace algo103_clm_pairs
} // namespace

////////////////////////////////////////////////////////////////////////
// ldpc2_BG1_algo103_clm_pairs_tb()
extern "C"
__global__ __launch_bounds__(MAX_THREADS_PER_CTA, MIN_CTA_PER_SM_ALGO103)
void ldpc2_BG1_algo103_clm_pairs_tb(cuphyLDPCDecodeDesc_t decodeDesc)
{
    algo103_clm_pairs::ldpc2_BG1_algo103_clm_pairs_tb_body<true>(decodeDesc);
}

////////////////////////////////////////////////////////////////////////
// ldpc2_BG1_algo103_clm_pairs_tb_custom_norm()
// Same decoder for a caller-supplied normalization: the scale stays a
// runtime operand read from config.norm.
extern "C"
__global__ __launch_bounds__(MAX_THREADS_PER_CTA, MIN_CTA_PER_SM_ALGO103)
void ldpc2_BG1_algo103_clm_pairs_tb_custom_norm(cuphyLDPCDecodeDesc_t decodeDesc)
{
    algo103_clm_pairs::ldpc2_BG1_algo103_clm_pairs_tb_body<false>(decodeDesc);
}

#if CUPHY_LDPC_SPLIT_DUMP_KERNELS
////////////////////////////////////////////////////////////////////////
// ldpc2_BG1_algo103_clm_pairs_tb_dumpApp()
// Per-iteration APP dump twin for the test bench, launched only when the
// caller sets CUPHY_LDPC_DECODE_DUMP_INTERM.  Runtime scale, so it serves every
// config.norm.
extern "C"
__global__ __launch_bounds__(MAX_THREADS_PER_CTA, MIN_CTA_PER_SM_ALGO103)
void ldpc2_BG1_algo103_clm_pairs_tb_dumpApp(cuphyLDPCDecodeDesc_t decodeDesc)
{
    algo103_clm_pairs::ldpc2_BG1_algo103_clm_pairs_tb_body<false, true>(decodeDesc);
}
#endif // CUPHY_LDPC_SPLIT_DUMP_KERNELS

namespace
{
    // The kernel for cfg: the dump twin when the caller asks for the
    // per-iteration APP, otherwise the kernel for cfg's min-sum scale.
    typedef void (*algo103_clm_pairs_kernel_t)(cuphyLDPCDecodeDesc_t);
    algo103_clm_pairs_kernel_t algo103_clm_pairs_kernel(const cuphyLDPCDecodeConfigDesc_t& cfg)
    {
#if CUPHY_LDPC_SPLIT_DUMP_KERNELS
        if(0 != (cfg.flags & CUPHY_LDPC_DECODE_DUMP_INTERM))
        {
            return ldpc2_BG1_algo103_clm_pairs_tb_dumpApp;
        }
#endif
        return algo103_clm_pairs::is_library_norm(cfg) ? ldpc2_BG1_algo103_clm_pairs_tb
                                                            : ldpc2_BG1_algo103_clm_pairs_tb_custom_norm;
    }
} // namespace

namespace ldpc2
{

////////////////////////////////////////////////////////////////////////
// bg1_z384_p4_x2_clm_pairs::bg1_z384_p4_x2_clm_pairs()
bg1_z384_p4_x2_clm_pairs::bg1_z384_p4_x2_clm_pairs(ldpc::decoder& dec) :
    bg1_z384_p4_x2(dec)
{
    const int MAX_SHMEM_ALGO103 = get_shmem_launch_required(ALGO103_PARITY);
    const int MAX_SHMEM        = dec.max_shmem_per_block_optin();
    const int SHMEM            = std::min(MAX_SHMEM_ALGO103, MAX_SHMEM);

    typedef std::pair<const void*, int> func_attr_t;
    std::array<func_attr_t, 2 + (CUPHY_LDPC_SPLIT_DUMP_KERNELS ? 1 : 0)> func_attrs =
    {
        func_attr_t((const void*)ldpc2_BG1_algo103_clm_pairs_tb, SHMEM),
        func_attr_t((const void*)ldpc2_BG1_algo103_clm_pairs_tb_custom_norm, SHMEM)
#if CUPHY_LDPC_SPLIT_DUMP_KERNELS
       ,func_attr_t((const void*)ldpc2_BG1_algo103_clm_pairs_tb_dumpApp, SHMEM)
#endif
    };
    for(func_attr_t f_a : func_attrs)
    {
        ldpc::set_max_dynamic_shmem(f_a.first, f_a.second);
    }
    DEBUG_PRINT_FUNC_ATTRIBUTES(ldpc2_BG1_algo103_clm_pairs_tb);
}
////////////////////////////////////////////////////////////////////////
// bg1_z384_p4_x2_clm_pairs::can_decode_config()
// bg1_z384_p4_x2's checks, plus a refusal of early termination: the
// column-pair kernels have no ET check and would run to max_iterations.
bool bg1_z384_p4_x2_clm_pairs::can_decode_config(const ldpc::decoder&               dec,
                                                 const cuphyLDPCDecodeConfigDesc_t& config)
{
    return (0 == (config.flags & CUPHY_LDPC_DECODE_EARLY_TERM)) &&
           bg1_z384_p4_x2::can_decode_config(dec, config);
}
////////////////////////////////////////////////////////////////////////
// bg1_z384_p4_x2_clm_pairs::decode_tb()
cuphyStatus_t bg1_z384_p4_x2_clm_pairs::decode_tb(ldpc::decoder&               dec,
                                                   const cuphyLDPCDecodeDesc_t& decodeDesc,
                                                   cudaStream_t                 strm)
{
    DEBUG_PRINTF("ldpc2::bg1_z384_p4_x2_clm_pairs::decode_tb()\n");

    cuphyStatus_t s = CUPHY_STATUS_NOT_SUPPORTED;
    // can_decode_config() refuses CUPHY_LDPC_DECODE_WRITE_SOFT_OUTPUTS (this
    // kernel has no soft-LLR writer), so such a request returns NOT_SUPPORTED
    // and the caller falls through to a decoder that has one.
    if(decodeDesc.config.llr_type == CUPHY_R_16F && can_decode_config(dec, decodeDesc.config))
    {
        // Interpret the TB list once per call.  The device body receives the
        // same descriptor shape and uses the derived ranges uniformly for
        // single- and multi-TB lists.
        cuphyLDPCDecodeDesc_t indexedDecodeDesc = decodeDesc;
        prepare_ldpc_tb_pair_index(indexedDecodeDesc);
        dim3 blkDim(decodeDesc.config.Z);
        dim3 grdDim(ldpc::decoder::get_total_num_codeword_pairs(decodeDesc));

        const uint32_t SHMEM_SIZE = get_shmem_launch_required(ALGO103_PARITY);

        DEBUG_PRINT_FUNC_MAX_BLOCKS(ldpc2_BG1_algo103_clm_pairs_tb, blkDim, SHMEM_SIZE);
        s = launch_kernel_driver(algo103_clm_pairs_kernel(decodeDesc.config), grdDim, blkDim, SHMEM_SIZE, strm, indexedDecodeDesc);
    }

    return LDPC_DEBUG_SYNC(s);
}
////////////////////////////////////////////////////////////////////////
// bg1_z384_p4_x2_clm_pairs::get_launch_config()
cuphyStatus_t bg1_z384_p4_x2_clm_pairs::get_launch_config(const ldpc::decoder&           dec,
                                                           cuphyLDPCDecodeLaunchConfig_t& launchConfig)
{
    const cuphyLDPCDecodeConfigDesc_t& config = launchConfig.decode_desc.config;
    if(!can_decode_config(dec, config))
    {
        return CUPHY_STATUS_UNSUPPORTED_CONFIG;
    }

    prepare_ldpc_tb_pair_index(launchConfig.decode_desc);

#if CUDART_VERSION >= 11000
    launchConfig.kernel_node_params_driver.blockDimX = ALGO103_Z;
    launchConfig.kernel_node_params_driver.blockDimY = 1;
    launchConfig.kernel_node_params_driver.blockDimZ = 1;

    launchConfig.kernel_node_params_driver.gridDimX =
        ldpc::decoder::get_total_num_codeword_pairs(launchConfig.decode_desc);
    launchConfig.kernel_node_params_driver.gridDimY = 1;
    launchConfig.kernel_node_params_driver.gridDimZ = 1;

    launchConfig.kernel_node_params_driver.extra        = nullptr;
    launchConfig.kernel_node_params_driver.kernelParams = launchConfig.kernel_args;
    launchConfig.kernel_node_params_driver.sharedMemBytes = get_shmem_launch_required(ALGO103_PARITY);

    cudaFunction_t deviceFunction;
    MemtraceDisableScope md;
    const void* kernel_func = (const void*)algo103_clm_pairs_kernel(config);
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
