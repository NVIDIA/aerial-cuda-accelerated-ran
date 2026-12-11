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

// BG1 / every 38.212 lifting below 32 / p=4..13.
// LDPC_ALGO_BG1_ZLT32_X2 = 211. See ldpc2_algo211.hpp for what the name
// means and why this zone needs a mapping of its own.
//
// WHY THE BAND ENDS AT p=13, and it is a 38.212 fact rather than a budget:
// BG1 below Z=32 requires A > 292, R > 0.67 and 22Z >= A+16, i.e. TBS 296-640
// at rate 0.67-0.92. High rate is exactly what sends a small transport block
// to BG1, so p can never exceed 13 in this lifting zone. Anything deeper is
// not a configuration this decoder can be asked for; it stays on ALGO 33.
//
// SHAPE. Identical to ALGO 212's: a CTA is ONE warp holding floor(32/Z)
// codeword PAIRS along its lanes -- ALGO 33's lane mapping with __half2 on
// top, so a CTA carries 2*floor(32/Z) codewords. The 200-series blockDim == Z mapping cannot
// apply below Z=32 (it would make a sub-warp CTA), and 33's x1 mapping
// leaves half the arithmetic on the table.
//
// C2V STORAGE. Same two row classes as ALGO 212, with the difference BG1
// forces: its core rows are degree 19, so they need the 4-word high-degree
// split rather than BG2's 3-word low-degree form. Extension rows are
// forward-backward box-plus, one word per updated edge. Because the band
// stops at p=13 the whole frame is small -- 4*4 + 59 = 75 words against
// ALGO 212's 135 -- so registers are not the binding resource here.
//
// The kernel is hard-output only and has no early-termination or
// soft-output path; whatever it refuses still routes to ALGO 33.

#include <assert.h>

#include "ldpc2_c2v_x2.cuh"
#include "ldpc2_box_plus_x2.cuh"
#include "ldpc2_c2v_cache_split.cuh"
#include "ldpc2_c2v_cache_register.cuh"
#include "ldpc2_app_address_fp_dp_desc.cuh"
#include "ldpc2_schedule_dynamic_desc.cuh"
#include "nrLDPC_templates.cuh"
#include "ldpc2_desc.cuh"
#include "ldpc2_algo211.hpp"
#include "ldpc2_mixed_band.hpp"

using namespace ldpc2;

namespace
{
    static constexpr int A211_BG                = 1;
    static constexpr int A211_MIN_PARITY        = 4;
    // The band edge, and it is 38.212's rather than a resource bound (see the
    // note at the top of this file).
    static constexpr int A211_MAX_PARITY        = 13;
    // Widest BG1 non-core update_row_degree over rows 4..12 (row 8: 9).
    static constexpr int A211_MAX_BOX_PLUS_WORDS = 9;
    static constexpr int A211_MAX_Z             = 30;   // largest 38.212 lifting below 32
    // __launch_bounds__ maxThreadsPerBlock. The actual launch is
    // a211_threads_per_cta(Z) <= 32; this is the ceiling.
    static constexpr int A211_MAX_THREADS_PER_CTA = 32;
    // __launch_bounds__ minBlocksPerMultiprocessor. A 32-thread CTA gives
    // ptxas no register cap of its own, so this is what sets one: 12 CTAs x 32
    // threads = 65536/384 -> 168 registers, and this kernel lands at 162 with
    // no spill. ALGO 212 has to use 8 here because its p reaches 42 and the
    // C2V frame does not fit 168; this band stops at 13, so it does. Unlike
    // 212's, therefore, the choice is a genuine occupancy trade rather than a
    // spill: a bound of 8 CTAs is also spill-free here, marginally better at
    // w=1 for the deeper half of the band and worse in the throughput regime.
    // Measured both ways; 12 keeps the family's register discipline.
    static constexpr int A211_MIN_CTA_PER_SM    = 12;

    //------------------------------------------------------------------
    typedef sign_mgr_pair_src<false> sign_mgr_t;

    typedef app_loc_address_fp_dp_desc<__half2, A211_BG> app_loc_t;

    template <class TStorage> using row_context_t = cC2V_row_context<__half2,
                                                                     sign_mgr_t,
                                                                     unused,
                                                                     TStorage>;

    template <class TRowContext> using cC2V_row_proc_t = cC2V_row_proc<__half2,
                                                                       TRowContext>;

    // Dispatches each row on its STORAGE type: box-plus rows to the
    // forward-backward processor, the compressed-min-sum core to the one
    // above.
    template <int   BG,
              int   CHECK_IDX,
              class TC2VStorage> using cC2V_row_map_t = hybrid_storage_row_map_x2<BG,
                                                                                  CHECK_IDX,
                                                                                  TC2VStorage,
                                                                                  __half2,
                                                                                  row_context_t,
                                                                                  cC2V_row_proc_t>;

    // Unchecked APP accessors, which is only sound because the launch has no
    // idle lanes: blockDim is pairs*Z, not 32 (see the kernel). Guarding the
    // per-row load/store with a lane predicate instead costs 776 bytes of
    // spill -- the guard keeps every row's APP set live across the branch.
    typedef C2V_row_proc<__half2,
                         A211_BG,
                         cC2V_row_map_t,
                         app_loader,
                         app_writer> C2V_t;

    // C2V is entirely register resident, in two row classes. Core rows 0-3
    // (degree 19) take the 4-word high-degree split. Extension rows hold one
    // word per updated edge, sized per row by c2v_cache_split's noncore chain
    // (BG1 non-core update_row_degree <= 9 over rows 4..12).
    // NUM_REG_C2V_NODES is the full row count, so no C2V ever reaches shared
    // memory -- which matters because this kernel's shared layout is
    // per-codeword-pair planes, not the single plane c2v_cache_split assumes
    // when it places a shared C2V region after the APP buffer.
    typedef c2v_cache_split<A211_BG,
                            A211_MAX_PARITY,
                            C2V_t,
                            core_storage_x2<A211_BG>::type,
                            c2v_storage_x2_box_plus<A211_MAX_BOX_PLUS_WORDS>,
                            cuphyLDPCDecodeConfigDesc_t> c2v_cache_t;

    // PARTIAL_LDG_TAIL on: below Z=32 a codeword is not always a whole number of
    // llr_ldg_t, so the last chunk must be read element-wise (see the header).
    typedef llr_loader_variable_batch<__half2, 4, llr_op_clamp, true> llr_loader_t;
    typedef llr_loader_t::app_buf_t                             app_buf_t;

    // ALGO 212 compiles a second entry point with MIN_PARITY raised to 22, to
    // drop the schedule's IS_LAST_ROW compare for the rows below it. There is
    // no such variant here: this band ends at p=13, so the whole schedule is
    // already inside what that threshold would have covered.
    template <int MIN_PARITY>
    using sched_t = ldpc_schedule_dynamic_desc<A211_BG,
                                               app_loc_t,
                                               c2v_cache_t,
                                               cuphyLDPCDecodeConfigDesc_t,
                                               app_loc_t::bg_desc_t,
                                               MIN_PARITY,
                                               A211_MAX_PARITY>;

    //------------------------------------------------------------------
    // Codeword pairs per CTA, and the shared memory each pair needs. Both
    // are needed on the host (launch sizing) and the device (plane
    // addressing), so they must agree exactly.
    CUDA_BOTH_INLINE
    int a211_pairs_per_cta(int Z)
    {
        return A211_MAX_THREADS_PER_CTA / Z;
    }

    // Threads per CTA. NOT 32: exactly the lanes that own a codeword, so the
    // APP accessors need no lane predicate. The CTA is still one (partial)
    // warp, so this wastes the same lanes the mapping already wastes and
    // costs no occupancy.
    CUDA_BOTH_INLINE
    int a211_threads_per_cta(int Z)
    {
        return a211_pairs_per_cta(Z) * Z;
    }

    CUDA_BOTH_INLINE
    uint32_t a211_pair_bytes(int num_parity_nodes, int Z)
    {
        const uint32_t NUM_VAR_NODES = static_cast<uint32_t>(num_parity_nodes) + 22u;
        return round_up_to_next(shmem_llr_buffer_size(NUM_VAR_NODES,
                                                      static_cast<uint32_t>(Z),
                                                      static_cast<uint32_t>(sizeof(__half2))),
                                static_cast<uint32_t>(sizeof(ldpc_traits<__half2>::llr_sts_t)));
    }

    CUDA_BOTH_INLINE
    uint32_t a211_shmem_required(int num_parity_nodes, int Z)
    {
        return static_cast<uint32_t>(a211_pairs_per_cta(Z)) * a211_pair_bytes(num_parity_nodes, Z);
    }

    //------------------------------------------------------------------
    // a211_num_ctas()
    // Each TB starts on a CTA boundary, so a CTA never mixes transport
    // blocks. Must match prepare_ldpc_tb_group_index() with the same G.
    inline int a211_num_ctas(const cuphyLDPCDecodeDesc_t& decodeDesc)
    {
        const int G = ldpc2::mixed_codewords_per_pair * a211_pairs_per_cta(decodeDesc.config.Z);
        int       n = 0;
        for(int i = 0; i < decodeDesc.num_tbs; ++i)
        {
            n += (decodeDesc.llr_input[i].num_codewords + G - 1) / G;
        }
        return n;
    }

    //------------------------------------------------------------------
    // a211_write_hard_output()
    // The shared x2 writers pack via a 32-lane ballot transpose, which needs
    // a full warp; this CTA is a partial one. Each lane builds whole output
    // words instead, so there is no cross-lane operation at all. Kb*Z <= 300
    // bits here, i.e. at most 10 words per codeword.
    __device__ __forceinline__
    void a211_write_hard_output(const ldpc_dec_output_params<__half2>& params,
                                const __half2*                        app_smem)
    {
        for(int w = threadIdx.x; w < params.out_words_per_cw; w += blockDim.x)
        {
            uint32_t out0 = 0;
            uint32_t out1 = 0;
            for(int b = 0; b < 32; ++b)
            {
                const int idx = (w * 32) + b;
                // Out of range takes the same positive default the shared x2
                // writer uses, so the tail of the last word packs as zeros.
                const __half2 app = (idx < params.num_cw_bits) ?
                                    app_smem[idx]              :
                                    __float2half2_rn(1.0f);
                out0 |= static_cast<uint32_t>(llr_hard_decision(app.x) ? 1u : 0u) << b;
                out1 |= static_cast<uint32_t>(llr_hard_decision(app.y) ? 1u : 0u) << b;
            }
            params.dst_gmem[w] = out0;
            if(2 == params.num_out_cw)
            {
                params.dst_gmem[w + params.out_stride_words] = out1;
            }
        }
    }

    //------------------------------------------------------------------
    // a211_find_tb()
    // Warp-uniform lower-bound search over the per-TB CTA boundaries
    // prepare_ldpc_tb_group_index() left in llr_output[].stride_elements.
    // TB 0 begins at zero by definition, so the sentinel is skipped.
    __device__ __forceinline__
    int a211_find_tb(const cuphyLDPCDecodeDesc_t& decodeDesc, unsigned int cta_index)
    {
        unsigned int lo = 1;
        unsigned int hi = decodeDesc.num_tbs;
        while(lo < hi)
        {
            const unsigned int mid = lo + ((hi - lo) >> 1);
            if(cta_index < static_cast<unsigned int>(decodeDesc.llr_output[mid].stride_elements))
            {
                hi = mid;
            }
            else
            {
                lo = mid + 1;
            }
        }
        return static_cast<int>(lo - 1);
    }

////////////////////////////////////////////////////////////////////////
// a211_decode_tb_body()
// Shared body of both entry points; MIN_PARITY differs only in how much of
// the schedule's per-row runtime completion check survives compilation.
template <int MIN_PARITY, bool MIXED = false, bool MIXED_Z = false>
__device__ __forceinline__
void a211_decode_tb_body(const cuphyLDPCDecodeDesc_t& decodeDesc, const app_loc_t::bg_desc_t& bgdesc)
{
    extern __shared__ char smem[];

    const int shape_tb = MIXED ? a211_find_tb(decodeDesc, blockIdx.x) : 0;
    cuphyLDPCDecodeConfigDesc_t config = decodeDesc.config;
    if constexpr(MIXED)
    {
        config.num_parity_nodes = static_cast<int16_t>(decodeDesc.tb_config[shape_tb].num_parity_nodes);
        config.Z = static_cast<int16_t>(decodeDesc.tb_config[shape_tb].Z);
    }
    const int Z         = MIXED ? config.Z : decodeDesc.config.Z;
    const int NUM_PAIRS = a211_pairs_per_cta(Z);
    const int pair      = threadIdx.x / Z;
    const int z         = threadIdx.x - (pair * Z);

    //------------------------------------------------------------------
    // Which transport block, and which of its codewords, does this CTA own?
    const int tb        = MIXED ? shape_tb : a211_find_tb(decodeDesc, blockIdx.x);
    const int base_cw   = (blockIdx.x - decodeDesc.llr_output[tb].stride_elements) *
                          (ldpc2::mixed_codewords_per_pair * NUM_PAIRS);
    const int tb_num_cw = decodeDesc.llr_input[tb].num_codewords;

    const uint32_t PAIR_BYTES = a211_pair_bytes(MIXED ? config.num_parity_nodes : decodeDesc.config.num_parity_nodes, Z);

    //------------------------------------------------------------------
    // Stage LLRs, one codeword pair at a time. The whole warp loads each
    // pair, so the loop is warp-uniform and its trailing barriers are too.
    for(int i = 0; i < NUM_PAIRS; ++i)
    {
        const int cw = base_cw + (ldpc2::mixed_codewords_per_pair * i);
        if(cw >= tb_num_cw)
        {
            break;
        }
        const tb_token tok = to_token_partial(tb, cw, (cw + 1) >= tb_num_cw);
        ldpc_dec_loader_params<__half2> loader_params(smem + (i * PAIR_BYTES),
                                                      decodeDesc,
                                                      loader_token(tok));
        if constexpr(MIXED) loader_params.num_cw_elements = (22 + config.num_parity_nodes) * Z;
        llr_loader_t::load_sync(loader_params);
    }

    // Pairs with no codeword still run the schedule, so zero their planes
    // rather than leave them uninitialized. Only the last CTA of a transport
    // block can have any, and only when Z <= 16.
    const int NUM_LOADED = (tb_num_cw - base_cw + 1) / 2;
    if(NUM_LOADED < NUM_PAIRS)
    {
        uint4*         plane = reinterpret_cast<uint4*>(smem + (NUM_LOADED * PAIR_BYTES));
        const uint32_t n     = ((NUM_PAIRS - NUM_LOADED) * PAIR_BYTES) / sizeof(uint4);
        for(uint32_t w = threadIdx.x; w < n; w += blockDim.x)
        {
            plane[w] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
    }

    //------------------------------------------------------------------
    // Every lane owns a codeword (blockDim is pairs*Z), so no lane predicate
    // is needed on the APP accesses. A pair whose codewords run past the end
    // of the transport block still decodes (an empty pair decodes its zeroed
    // plane); its output is simply not written.
    // Padded lanes finish staging, then leave before unchecked APP accesses.
    if constexpr(MIXED_Z)
    {
        if(threadIdx.x >= static_cast<unsigned>(NUM_PAIRS * Z)) return;
    }
    const int SMEM_OFFSET = static_cast<int>(__cvta_generic_to_shared(smem)) +
                            (pair * static_cast<int>(PAIR_BYTES));

    sched_t<MIN_PARITY> sched(smem, MIXED ? config : decodeDesc.config, bgdesc, SMEM_OFFSET, z);
    for(int iter = 0; iter < decodeDesc.config.max_iterations; ++iter)
    {
        sched.do_iteration();
    }

    //------------------------------------------------------------------
    // Hard decisions, one pair at a time.
    for(int i = 0; i < NUM_PAIRS; ++i)
    {
        const int cw = base_cw + (ldpc2::mixed_codewords_per_pair * i);
        if(cw >= tb_num_cw)
        {
            break;
        }
        const tb_token tok = to_token_partial(tb, cw, (cw + 1) >= tb_num_cw);
        ldpc_dec_output_params<__half2> out_params(decodeDesc, output_token(tok));
        if constexpr(MIXED_Z)
        {
            out_params.num_cw_bits = config.Kb * Z;
            out_params.out_words_per_cw = (out_params.num_cw_bits + 31) / 32;
        }
        a211_write_hard_output(out_params,
                               reinterpret_cast<const app_buf_t*>(smem + (i * PAIR_BYTES)));
    }
}

////////////////////////////////////////////////////////////////////////
// ldpc2_BG1_zlt32_x2_tb()
extern "C"
__global__ __launch_bounds__(A211_MAX_THREADS_PER_CTA, A211_MIN_CTA_PER_SM)
void ldpc2_BG1_zlt32_x2_tb(cuphyLDPCDecodeDesc_t decodeDesc, app_loc_t::bg_desc_t bgdesc)
{
    a211_decode_tb_body<A211_MIN_PARITY>(decodeDesc, bgdesc);
}


extern "C" __global__ __launch_bounds__(A211_MAX_THREADS_PER_CTA, A211_MIN_CTA_PER_SM)
void ldpc2_BG1_a211_mixed_p(const __grid_constant__ cuphyLDPCDecodeDesc_t desc, app_loc_t::bg_desc_t bg)
{
    a211_decode_tb_body<4, true, false>(desc, bg);
}

extern "C" __global__ __launch_bounds__(A211_MAX_THREADS_PER_CTA, A211_MIN_CTA_PER_SM)
void ldpc2_BG1_a211_mixed_pz(const __grid_constant__ cuphyLDPCDecodeDesc_t desc, const __grid_constant__ ldpc2::mixed_pz_parameters geometry)
{
    const int tb = a211_find_tb(desc, blockIdx.x);
    a211_decode_tb_body<4, true, true>(desc, geometry.bg[geometry.bg_index[tb]]);
}

} // namespace

namespace ldpc2
{

////////////////////////////////////////////////////////////////////////
// bg1_zlt32_x2::bg1_zlt32_x2()
bg1_zlt32_x2::bg1_zlt32_x2(ldpc::decoder&)
{
    for(const void* symbol : {reinterpret_cast<const void*>(ldpc2_BG1_a211_mixed_p),
                             reinterpret_cast<const void*>(ldpc2_BG1_a211_mixed_pz)})
    {
        cudaFunction_t function{};
        const auto result = cudaGetFuncBySymbol(&function, symbol);
        if(result != cudaSuccess) throw cuphy_i::cuda_exception(result);
    }
}

////////////////////////////////////////////////////////////////////////
// bg1_zlt32_x2::decode_tb()
cuphyStatus_t bg1_zlt32_x2::decode_tb(ldpc::decoder&               dec,
                                const cuphyLDPCDecodeDesc_t& decodeDesc,
                                cudaStream_t                 strm)
{
    DEBUG_PRINTF("ldpc2::bg1_zlt32_x2::decode_tb()\n");

    if(!can_decode_config(dec, decodeDesc.config))
    {
        return CUPHY_STATUS_NOT_SUPPORTED;
    }

    // The token search reads the per-TB CTA boundaries that
    // prepare_ldpc_tb_group_index() derives into the descriptor's
    // llr_output[] scalar fields -- see can_decode_config() on why that is
    // safe only for a hard-output-only kernel.
    cuphyLDPCDecodeDesc_t indexedDecodeDesc = decodeDesc;
    prepare_ldpc_tb_group_index(indexedDecodeDesc,
                                ldpc2::mixed_codewords_per_pair * a211_pairs_per_cta(decodeDesc.config.Z));

    const app_loc_t::bg_desc_t* bgdesc = app_loc_t::get_bg_desc_small(decodeDesc.config.Z);
    if(!bgdesc)
    {
        return CUPHY_STATUS_INTERNAL_ERROR;
    }

    dim3           blkDim(a211_threads_per_cta(decodeDesc.config.Z));
    dim3           grdDim(a211_num_ctas(decodeDesc));
    const uint32_t SHMEM_SIZE = a211_shmem_required(decodeDesc.config.num_parity_nodes,
                                                    decodeDesc.config.Z);

    DEBUG_PRINT_FUNC_MAX_BLOCKS(ldpc2_BG1_zlt32_x2_tb, blkDim, SHMEM_SIZE);
    cuphyStatus_t s = launch_kernel_driver(ldpc2_BG1_zlt32_x2_tb, grdDim, blkDim, SHMEM_SIZE, strm, indexedDecodeDesc, *bgdesc);

#if CUPHY_DEBUG
    if((CUPHY_STATUS_SUCCESS == s) && (CUDA_SUCCESS != cuCtxSynchronize()))
    {
        s = CUPHY_STATUS_INTERNAL_ERROR;
    }
#endif
    return s;
}

////////////////////////////////////////////////////////////////////////
// bg1_zlt32_x2::get_workspace_size()
std::pair<bool, size_t> bg1_zlt32_x2::get_workspace_size(const ldpc::decoder&,
                                                   const cuphyLDPCDecodeConfigDesc_t&,
                                                   int)
{
    return std::pair<bool, size_t>(true, 0);
}

////////////////////////////////////////////////////////////////////////
// bg1_zlt32_x2::can_decode_config()
bool bg1_zlt32_x2::can_decode_config(const ldpc::decoder&               dec,
                               const cuphyLDPCDecodeConfigDesc_t& cfg)
{
    // Hard decisions only, and enforced rather than assumed: this kernel has
    // no soft-LLR writer, and prepare_ldpc_tb_group_index() repurposes
    // llr_output[].stride_elements / .num_codewords as the CTA boundary index
    // the token search reads. Those are the fields ldpc2_dec_output.cuh would
    // use to address soft outputs, so accepting the flag would both drop the
    // requested output and corrupt the descriptor it needs.
    //
    // Early termination is refused for the same reason it is absent: the CRC
    // machinery is warp-scoped per codeword, and here several codewords share
    // one warp.
    // Kb bounds the OUTPUT: the writer emits Kb*Z bits into a buffer the
    // caller sized for the Kb 38.212 derived. BG1 is always 22, and accepting
    // anything else would overrun that buffer -- the same gate the rest of the
    // BG1 band decoders spell as Kb == 22, though unlike them this kernel does
    // not TEMPLATE on it (a 32-lane CTA does not tie words-per-warp to Kb).
    if(cfg.Kb != 22)
    {
        return false;
    }
    if((cfg.llr_type != CUPHY_R_16F)                                  ||
       (cfg.BG != A211_BG)                                            ||
       (0 != (cfg.flags & CUPHY_LDPC_DECODE_WRITE_SOFT_OUTPUTS))      ||
       (0 != (cfg.flags & CUPHY_LDPC_DECODE_EARLY_TERM))              ||
       (cfg.Z < 2) || (cfg.Z > A211_MAX_Z)                            ||
       (cfg.num_parity_nodes < A211_MIN_PARITY)                       ||
       (cfg.num_parity_nodes > A211_MAX_PARITY))
    {
        return false;
    }
    // Not every integer below 32 is a 38.212 lifting size; accept exactly the
    // ones that resolve a base graph descriptor.
    if(nullptr == app_loc_t::get_bg_desc_small(cfg.Z))
    {
        return false;
    }
    const uint32_t SHMEM_SIZE = a211_shmem_required(cfg.num_parity_nodes, cfg.Z);
    return (static_cast<int>(SHMEM_SIZE) * A211_MIN_CTA_PER_SM <= dec.max_shmem_per_block_optin());
}

////////////////////////////////////////////////////////////////////////
// bg1_zlt32_x2::get_launch_config()
cuphyStatus_t bg1_zlt32_x2::get_launch_config(const ldpc::decoder&           dec,
                                        cuphyLDPCDecodeLaunchConfig_t& launchConfig)
{
    const cuphyLDPCDecodeConfigDesc_t& config = launchConfig.decode_desc.config;
    if(!can_decode_config(dec, config))
    {
        return CUPHY_STATUS_UNSUPPORTED_CONFIG;
    }

    prepare_ldpc_tb_group_index(launchConfig.decode_desc,
                                ldpc2::mixed_codewords_per_pair * a211_pairs_per_cta(config.Z));

#if CUDART_VERSION >= 11000
    launchConfig.kernel_node_params_driver.blockDimX = a211_threads_per_cta(config.Z);
    launchConfig.kernel_node_params_driver.blockDimY = 1;
    launchConfig.kernel_node_params_driver.blockDimZ = 1;

    launchConfig.kernel_node_params_driver.gridDimX = a211_num_ctas(launchConfig.decode_desc);
    launchConfig.kernel_node_params_driver.gridDimY = 1;
    launchConfig.kernel_node_params_driver.gridDimZ = 1;

    launchConfig.kernel_node_params_driver.extra          = nullptr;
    launchConfig.kernel_node_params_driver.kernelParams   = launchConfig.kernel_args;
    launchConfig.kernel_node_params_driver.sharedMemBytes =
        a211_shmem_required(config.num_parity_nodes, config.Z);

    cudaFunction_t    deviceFunction;
    MemtraceDisableScope md;
    const void* kernel_func = (const void*)ldpc2_BG1_zlt32_x2_tb;
    cudaError_t e = cudaGetFuncBySymbol(&deviceFunction, kernel_func);
    if(e != cudaSuccess)
    {
        return CUPHY_STATUS_INTERNAL_ERROR;
    }
    launchConfig.kernel_node_params_driver.func = static_cast<CUfunction>(deviceFunction);
#endif

    launchConfig.kernel_args[0] = &launchConfig.decode_desc;
    const app_loc_t::bg_desc_t* bgdesc = app_loc_t::get_bg_desc_small(config.Z);
    launchConfig.kernel_args[1] = const_cast<void*>(reinterpret_cast<const void*>(bgdesc));

    return CUPHY_STATUS_SUCCESS;
}

cuphyStatus_t prepare_bg1_algo211_mixed_launch(cuphyLDPCDecoder_t decoder,
                                                  mixed_pz_launch_config& mixed, bool mixed_z)
{
    const auto status = prepare_mixed_band<1>(decoder, mixed, 211, 4, 13, mixed_z,
                                            [](int p, int z) { return a211_shmem_required(p, z); }, 2, 30);
    if(status != CUPHY_STATUS_SUCCESS) return status;
    const void* symbol = mixed_z ? reinterpret_cast<const void*>(ldpc2_BG1_a211_mixed_pz) :
                                  reinterpret_cast<const void*>(ldpc2_BG1_a211_mixed_p);
    cudaFunction_t function{};
    if(cudaGetFuncBySymbol(&function, symbol) != cudaSuccess)
    {
        mixed.launch.kernel_node_params_driver = {};
        return CUPHY_STATUS_INTERNAL_ERROR;
    }
    mixed.launch.kernel_node_params_driver.func = static_cast<CUfunction>(function);
    return CUPHY_STATUS_SUCCESS;
}

} // namespace ldpc2
