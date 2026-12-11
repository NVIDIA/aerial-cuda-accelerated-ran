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

// BG2 / Z in [32, 384] (every 38.212 lifting) / p = 4..42, 2 codewords per
// CTA. LDPC_ALGO_BG2_Z32UP_BP_ALLREG_X2 = 205.
//
// ALGO 203's kernel shape with ALGO 55's BG2 storage plan: compressed min-sum
// C2V for the core rows, box-plus for the extension rows, and all 42 rows in
// registers. BG2 rows are light enough that nothing spills to shared memory,
// so shared memory holds APP only.
//
// Three parity bands, each compiled with its p range as template edges. The
// upper edge sizes the in-register C2V state; the lower edge drops the "is
// this the last row?" test below it. Bands: p = 4..21, 22..29 (the widest
// band from 22 that fits 128 registers without spilling) and 30..42. Each
// band has a Z = 384 variant with immediate addresses and a runtime-Z
// variant; the low and high runtime-Z variants also have a lower-register
// twin (see A205_LOW_BAND_LOWREG). The middle band's Z = 384 variant keeps
// the upper edge at 42: Z = 384 never fits a second CTA, so the smaller
// register footprint buys nothing there and the wider build is faster.
//
// Numerics are ALGO 55's: none of 203's micro-optimization toggles are set.

#include <assert.h>
#include "ldpc2_c2v_x2.cuh"
#include "ldpc2_box_plus_x2.cuh"
#include "ldpc2_app_address_fp_dp_desc.cuh"
#include "ldpc2_app_address_dp_z_imm.cuh"
#include "ldpc2_schedule_dynamic_desc.cuh"
#include "nrLDPC_templates.cuh"
#include "ldpc2_desc.cuh"
#include "ldpc2_algo205.hpp"
#include "ldpc2_mixed_band.hpp"
#include "ldpc2_c2v_cache_split.cuh"

#define LDPC_DECODE_USE_TB_SCAN 1

using namespace ldpc2;

namespace
{
    const int MAX_THREADS_PER_CTA = 384;
    const int MIN_CTA_PER_SM      = 1;

    constexpr int A205_BG = 2;

    static constexpr int A205_MIN_PARITY = 4;
    static constexpr int A205_MID_P      = 22;   // first p of the mid band
    static constexpr int A205_HIGH_P     = 30;   // first p of the high band
    static constexpr int A205_MAX_PARITY = 42;

    static constexpr int A205_Z_MIN = 32;
    static constexpr int A205_Z_MAX = 384;

    // Largest extension-row update degree in BG2.
    static constexpr int BG2_MAX_BOX_PLUS_WORDS = 5;
    typedef c2v_storage_x2_box_plus<BG2_MAX_BOX_PLUS_WORDS> noncore_storage_t;
    typedef typename core_storage_x2<A205_BG>::type         core_storage_t;

    typedef sign_mgr_pair_src<false> sign_mgr_t;

    // Two compiled variants, as in ALGO 203: Z = 384 with every address
    // offset folded to an immediate, and runtime Z for the rest of the zone.
    template <int RT_Z>
    using app_loc_t = std::conditional_t<(RT_Z != 0),
                                         app_loc_address_fp_dp_desc<__half2, A205_BG>,
                                         app_loc_address_dp_z_imm<__half2, A205_BG, A205_Z_MAX>>;

    typedef BG_adj_desc<A205_BG> a205_bg_desc_t;

    const a205_bg_desc_t* a205_get_bg_desc(int Z)
    {
        return get_adj_BG_desc<__half2, A205_BG>(Z);
    }

    template <class TStorage> using row_context_t = cC2V_row_context<__half2,
                                                                     sign_mgr_t,
                                                                     unused,
                                                                     TStorage>;
    template <class TRowContext> using cC2V_row_proc_t = cC2V_row_proc<__half2,
                                                                       TRowContext>;

    //------------------------------------------------------------------
    // Find this CTA's (transport block, codeword offset). Liftings with
    // Z % 32 != 0 leave a short final warp, which must not take part in a
    // full-mask ballot, so they use the serial search.
    template <int CW_PER_CTA, int RT_Z>
    __device__ __forceinline__
    tb_token a205_find_token(const cuphyLDPCDecodeDesc_t& decode_desc,
                             unsigned int                 decode_index)
    {
        // Both the warp scan and the five-bit TB token require this limit.
        static_assert(CUPHY_LDPC_DECODE_DESC_MAX_TB <= 32);
        if(decode_desc.num_tbs == 1)
        {
            const int          num_cw  = decode_desc.llr_input[0].num_codewords;
            const unsigned int offset  = decode_index * CW_PER_CTA;
            const bool partial = ((offset + CW_PER_CTA) > static_cast<unsigned int>(num_cw));
            return to_token<CW_PER_CTA>(0, offset, partial);
        }
        if constexpr(RT_Z)
        {
            if(0 != (blockDim.x & 31))
            {
                return find_block_tb_token_serial<CW_PER_CTA>(decode_desc, decode_index);
            }
        }
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int entry_cw = (lane < decode_desc.num_tbs)
                                 ? decode_desc.llr_input[lane].num_codewords : 0;
        const int entry_blocks = (entry_cw + CW_PER_CTA - 1) / CW_PER_CTA;
        const int blocks_sum = warp_exclusive_scan<int>(entry_blocks);
        const unsigned int sum_gt = __ballot_sync(0xFFFFFFFFu, blocks_sum > decode_index);
        const unsigned int tb = sum_gt ? static_cast<unsigned int>(__ffs(sum_gt) - 2) : 31u;
        const unsigned int offset = (decode_index - blocks_sum) * CW_PER_CTA;
        const bool partial = ((offset + CW_PER_CTA) > static_cast<unsigned int>(entry_cw));
        const tb_token tok = to_token<CW_PER_CTA>(tb, offset, partial);
        return __shfl_sync(0xFFFFFFFFu, tok, tb);
    }

    //------------------------------------------------------------------
    // MIN_P and MAX_P are the band edges. Every row of the band keeps its C2V
    // in registers. The LLR loader's batch size was measured per band.
    template <class TKernelParams, int RT_Z, int MIN_P, int MAX_P>
    struct a205_kernel_config
    {
        typedef TKernelParams kernel_params_t;

        template <int   BG_,
                  int   CHECK_IDX,
                  class TC2VStorage> using cC2V_row_map_t = hybrid_storage_row_map_x2<BG_,
                                                                                       CHECK_IDX,
                                                                                       TC2VStorage,
                                                                                       __half2,
                                                                                       row_context_t,
                                                                                       cC2V_row_proc_t>;
        typedef C2V_row_proc<__half2,
                             A205_BG,
                             cC2V_row_map_t,
                             app_loader,
                             app_writer> C2V_t;
        typedef ldpc2::c2v_cache_split<A205_BG,
                                       MAX_P,
                                       C2V_t,
                                       core_storage_t,
                                       noncore_storage_t,
                                       kernel_params_t> c2v_cache_t;
        static constexpr int LDG_BATCH = (MIN_P >= A205_MID_P) ? 4 : 6;
        typedef ldpc2::llr_loader_variable_batch<__half2, LDG_BATCH, llr_op_clamp> llr_loader_t;
        typedef typename llr_loader_t::app_buf_t                           app_buf_t;
        typedef ldpc2::ldpc_schedule_dynamic_desc<A205_BG,
                                                  app_loc_t<RT_Z>,
                                                  c2v_cache_t,
                                                  kernel_params_t,
                                                  a205_bg_desc_t,
                                                  MIN_P,
                                                  MAX_P> sched_t;
    };

    //------------------------------------------------------------------
    // Shared memory is the APP image only: (10 + p) columns of Z half2.
    CUDA_BOTH
    int get_app_shmem(int num_parity_nodes, int Z)
    {
        const int num_app_nodes = ldpc2::max_info_nodes<A205_BG>::value + num_parity_nodes;
        return static_cast<int>(shmem_llr_buffer_size(num_app_nodes, Z, sizeof(__half2)));
    }

    bool a205_z_supported(int Z)
    {
        return ldpc2::nr_lifting_in_range(Z, A205_Z_MIN, A205_Z_MAX);
    }

    // BG2 transmits Kb in {6, 8, 9, 10} information columns (38.212 5.2.2).
    bool a205_kb_supported(int Kb)
    {
        return (6 == Kb) || (8 == Kb) || (9 == Kb) || (10 == Kb);
    }

    // No early termination, so no ET context after the APP image.
    int get_shmem_required(int num_parity_nodes, int Z)
    {
        return get_app_shmem(num_parity_nodes, Z);
    }

    // Hard-decision writer. When Z % 32 == 0 each warp owns exactly Kb output
    // words, so the unrolled writer takes Kb as its template argument.
    __device__ __forceinline__
    void a205_write_hard_output(const ldpc_dec_output_params<__half2>& params,
                                const __half2*                         app,
                                int                                    Kb,
                                int                                    Z = blockDim.x)
    {
        if(0 != (Z & 31))
        {
            ldpc_dec_output_x2_remainder(params, app, Z / 32);
            return;
        }
        switch(Kb)
        {
        case 6:  ldpc_dec_output_x2_all_warps<6>(params, app);  break;
        case 8:  ldpc_dec_output_x2_all_warps<8>(params, app);  break;
        case 9:  ldpc_dec_output_x2_all_warps<9>(params, app);  break;
        default: ldpc_dec_output_x2_all_warps<10>(params, app); break;
        }
    }
} // namespace

namespace
{
template <int RT_Z, int MIN_P, int MAX_P, bool MIXED = false>
__device__ __forceinline__
void a205_tb_body(const cuphyLDPCDecodeDesc_t& decodeDesc, const a205_bg_desc_t& bgdesc)
{
    extern __shared__ char smem[];

    typedef a205_kernel_config<cuphyLDPCDecodeConfigDesc_t, RT_Z, MIN_P, MAX_P> kernel_config_t;

    tb_token tok;
    cuphyLDPCDecodeConfigDesc_t mixed_config;
    if constexpr(MIXED)
    {
        tok = ldpc2::mixed_pair_token(decodeDesc);
        mixed_config = decodeDesc.config;
        mixed_config.num_parity_nodes = static_cast<int16_t>(decodeDesc.tb_config[tb_from_token(tok)].num_parity_nodes);
        mixed_config.Z = static_cast<int16_t>(decodeDesc.tb_config[tb_from_token(tok)].Z);
    }
    else tok = a205_find_token<2, RT_Z>(decodeDesc, blockIdx.x);
    ldpc_dec_loader_params<__half2> loader_params(smem, decodeDesc, loader_token(tok));
    if constexpr(MIXED) loader_params.num_cw_elements = (10 + mixed_config.num_parity_nodes) * mixed_config.Z;
    kernel_config_t::llr_loader_t::load_sync(loader_params);
    ldpc_dec_output_params<__half2> hard_out_params(decodeDesc, output_token(tok));
    ldpc_dec_soft_output_params<__half2> soft_out_params(decodeDesc, output_token(tok));

    const bool write_soft = (0 != (decodeDesc.config.flags & CUPHY_LDPC_DECODE_WRITE_SOFT_OUTPUTS));
    if constexpr(RT_Z == 2)
    {
        if(threadIdx.x >= static_cast<unsigned>(mixed_config.Z)) return;
    }
    cuphyLDPCDecodeConfigDesc_t config = decodeDesc.config;
    if constexpr(MIXED) config = mixed_config;
    if constexpr(RT_Z == 2)
    {
        hard_out_params.num_cw_bits = config.Kb * config.Z;
        hard_out_params.out_words_per_cw = (hard_out_params.num_cw_bits + 31) / 32;
    }

    typename kernel_config_t::sched_t sched(smem,
                                            config,
                                            bgdesc,
                                            static_cast<int>(__cvta_generic_to_shared(smem)),
                                            threadIdx.x);
    for(int32_t iter = 0; iter < config.max_iterations; ++iter)
    {
        sched.do_iteration();
    }

    const auto* app_out = reinterpret_cast<const typename kernel_config_t::app_buf_t*>(smem);
    a205_write_hard_output(hard_out_params, app_out, config.Kb, RT_Z == 2 ? config.Z : static_cast<int>(blockDim.x));
    if(write_soft)
    {
        ldpc_dec_soft_output(soft_out_params, app_out);
    }
}
} // namespace

////////////////////////////////////////////////////////////////////////
// Kernels: {low, high} parity band x {runtime Z, Z = 384}, plus a runtime-Z
// twin per band built with fewer registers. The twin spills a little, so it
// only pays where the lower register count at least doubles the CTAs that fit
// on an SM, and the grid needs more than one wave of the full kernel to use
// them; a205_kernel() checks both at launch.
static constexpr int A205_LOW_BAND_LOWREG  = 96;
static constexpr int A205_LOW_BAND_FULLREG = 128;
static constexpr int A205_HIGH_BAND_LOWREG = 128;

#define A205_LB __launch_bounds__(MAX_THREADS_PER_CTA, MIN_CTA_PER_SM)
#define A205_KERNEL(NAME, ATTR, RT_Z, MIN_P, MAX_P)                                     \
    extern "C" __global__ ATTR                                                          \
    void NAME(cuphyLDPCDecodeDesc_t decodeDesc, a205_bg_desc_t bgdesc)                  \
    {                                                                                   \
        a205_tb_body<RT_Z, MIN_P, MAX_P>(decodeDesc, bgdesc);                           \
    }
A205_KERNEL(ldpc2_BG2_z32up_bp_allreg_x2_tb,              A205_LB,                            true,  A205_MIN_PARITY, A205_MID_P - 1)
A205_KERNEL(ldpc2_BG2_z32up_bp_allreg_x2_tb_lowreg,       __maxnreg__(A205_LOW_BAND_LOWREG),  true,  A205_MIN_PARITY, A205_MID_P - 1)
A205_KERNEL(ldpc2_BG2_z32up_bp_allreg_x2_tb_z384,         A205_LB,                            false, A205_MIN_PARITY, A205_MID_P - 1)
A205_KERNEL(ldpc2_BG2_z32up_bp_allreg_x2_tb_midp,         __maxnreg__(A205_HIGH_BAND_LOWREG), true,  A205_MID_P,      A205_HIGH_P - 1)
A205_KERNEL(ldpc2_BG2_z32up_bp_allreg_x2_tb_midp_z384,    A205_LB,                            false, A205_MID_P,      A205_MAX_PARITY)
A205_KERNEL(ldpc2_BG2_z32up_bp_allreg_x2_tb_highp,        A205_LB,                            true,  A205_HIGH_P,     A205_MAX_PARITY)
A205_KERNEL(ldpc2_BG2_z32up_bp_allreg_x2_tb_highp_lowreg, __maxnreg__(A205_HIGH_BAND_LOWREG), true,  A205_HIGH_P,     A205_MAX_PARITY)
A205_KERNEL(ldpc2_BG2_z32up_bp_allreg_x2_tb_highp_z384,   A205_LB,                            false, A205_HIGH_P,     A205_MAX_PARITY)

extern "C" __global__ __maxnreg__(A205_LOW_BAND_FULLREG)
void ldpc2_BG2_a205_mixed_p(const __grid_constant__ cuphyLDPCDecodeDesc_t desc, a205_bg_desc_t bg)
{
    a205_tb_body<1, 4, 21, true>(desc, bg);
}

extern "C" __global__ __maxnreg__(A205_LOW_BAND_FULLREG)
void ldpc2_BG2_a205_mixed_pz(const __grid_constant__ cuphyLDPCDecodeDesc_t desc, const __grid_constant__ ldpc2::mixed_bg2_parameters geometry)
{
    const int tb = ldpc2::mixed_tb(desc);
    a205_tb_body<2, 4, 21, true>(desc, geometry.bg[geometry.bg_index[tb]]);
}

extern "C" __global__ __maxnreg__(A205_LOW_BAND_LOWREG)
void ldpc2_BG2_a205_mixed_p_lowreg(const __grid_constant__ cuphyLDPCDecodeDesc_t desc, a205_bg_desc_t bg)
{
    a205_tb_body<1, 4, 21, true>(desc, bg);
}

extern "C" __global__ __maxnreg__(A205_LOW_BAND_LOWREG)
void ldpc2_BG2_a205_mixed_pz_lowreg(const __grid_constant__ cuphyLDPCDecodeDesc_t desc, const __grid_constant__ ldpc2::mixed_bg2_parameters geometry)
{
    const int tb = ldpc2::mixed_tb(desc);
    a205_tb_body<2, 4, 21, true>(desc, geometry.bg[geometry.bg_index[tb]]);
}

extern "C" __global__ A205_LB
void ldpc2_BG2_a205_mixed_p_z384(const __grid_constant__ cuphyLDPCDecodeDesc_t desc, a205_bg_desc_t bg)
{
    a205_tb_body<0, 4, 21, true>(desc, bg);
}

extern "C" __global__ __maxnreg__(A205_HIGH_BAND_LOWREG)
void ldpc2_BG2_a205_mixed_p_midp(const __grid_constant__ cuphyLDPCDecodeDesc_t desc, a205_bg_desc_t bg)
{
    a205_tb_body<1, 22, 29, true>(desc, bg);
}

extern "C" __global__ __maxnreg__(A205_HIGH_BAND_LOWREG)
void ldpc2_BG2_a205_mixed_pz_midp(const __grid_constant__ cuphyLDPCDecodeDesc_t desc, const __grid_constant__ ldpc2::mixed_bg2_parameters geometry)
{
    const int tb = ldpc2::mixed_tb(desc);
    a205_tb_body<2, 22, 29, true>(desc, geometry.bg[geometry.bg_index[tb]]);
}

extern "C" __global__ A205_LB
void ldpc2_BG2_a205_mixed_p_midp_z384(const __grid_constant__ cuphyLDPCDecodeDesc_t desc, a205_bg_desc_t bg)
{
    a205_tb_body<0, 22, 42, true>(desc, bg);
}

extern "C" __global__ A205_LB
void ldpc2_BG2_a205_mixed_p_highp(const __grid_constant__ cuphyLDPCDecodeDesc_t desc, a205_bg_desc_t bg)
{
    a205_tb_body<1, 30, 42, true>(desc, bg);
}

extern "C" __global__ A205_LB
void ldpc2_BG2_a205_mixed_pz_highp(const __grid_constant__ cuphyLDPCDecodeDesc_t desc, const __grid_constant__ ldpc2::mixed_bg2_parameters geometry)
{
    const int tb = ldpc2::mixed_tb(desc);
    a205_tb_body<2, 30, 42, true>(desc, geometry.bg[geometry.bg_index[tb]]);
}

extern "C" __global__ __maxnreg__(A205_HIGH_BAND_LOWREG)
void ldpc2_BG2_a205_mixed_p_highp_lowreg(const __grid_constant__ cuphyLDPCDecodeDesc_t desc, a205_bg_desc_t bg)
{
    a205_tb_body<1, 30, 42, true>(desc, bg);
}

extern "C" __global__ __maxnreg__(A205_HIGH_BAND_LOWREG)
void ldpc2_BG2_a205_mixed_pz_highp_lowreg(const __grid_constant__ cuphyLDPCDecodeDesc_t desc, const __grid_constant__ ldpc2::mixed_bg2_parameters geometry)
{
    const int tb = ldpc2::mixed_tb(desc);
    a205_tb_body<2, 30, 42, true>(desc, geometry.bg[geometry.bg_index[tb]]);
}

extern "C" __global__ A205_LB
void ldpc2_BG2_a205_mixed_p_highp_z384(const __grid_constant__ cuphyLDPCDecodeDesc_t desc, a205_bg_desc_t bg)
{
    a205_tb_body<0, 30, 42, true>(desc, bg);
}

#undef A205_KERNEL
#undef A205_LB

namespace
{
    typedef void (*a205_kernel_t)(cuphyLDPCDecodeDesc_t, a205_bg_desc_t);

    // Returns true when `lowreg` fits at least twice as many CTAs per SM as
    // `full` and `num_ctas` is more than one wave of `full`. Within one wave
    // the extra CTA slots stay empty and only the twin's spill counts. Any
    // query failure keeps the full-register kernel.
    template <class Kernel>
    bool a205_lowreg_pays(Kernel full, Kernel lowreg, int Z, uint32_t shmem, int num_ctas, int sm_count)
    {
        cudaFunction_t f_full = nullptr, f_low = nullptr;
        if((cudaGetFuncBySymbol(&f_full, (const void*)full)  != cudaSuccess) ||
           (cudaGetFuncBySymbol(&f_low,  (const void*)lowreg) != cudaSuccess))
        {
            return false;
        }
        int occ_full = 0, occ_low = 0;
        if((cuOccupancyMaxActiveBlocksPerMultiprocessor(&occ_full, static_cast<CUfunction>(f_full), Z, shmem) != CUDA_SUCCESS) ||
           (cuOccupancyMaxActiveBlocksPerMultiprocessor(&occ_low,  static_cast<CUfunction>(f_low),  Z, shmem) != CUDA_SUCCESS))
        {
            return false;
        }
        return (occ_full > 0) && (occ_low >= 2 * occ_full) && (num_ctas > sm_count * occ_full);
    }

    a205_kernel_t a205_kernel(int Z, int num_parity_nodes, int num_ctas, int sm_count)
    {
        const bool z384  = (A205_Z_MAX == Z);
        const bool highp = (num_parity_nodes >= A205_HIGH_P);
        if(!highp && (num_parity_nodes >= A205_MID_P))
        {
            return z384 ? ldpc2_BG2_z32up_bp_allreg_x2_tb_midp_z384 : ldpc2_BG2_z32up_bp_allreg_x2_tb_midp;
        }
        if(z384)
        {
            return highp ? ldpc2_BG2_z32up_bp_allreg_x2_tb_highp_z384 : ldpc2_BG2_z32up_bp_allreg_x2_tb_z384;
        }
        const a205_kernel_t full   = highp ? ldpc2_BG2_z32up_bp_allreg_x2_tb_highp        : ldpc2_BG2_z32up_bp_allreg_x2_tb;
        const a205_kernel_t lowreg = highp ? ldpc2_BG2_z32up_bp_allreg_x2_tb_highp_lowreg : ldpc2_BG2_z32up_bp_allreg_x2_tb_lowreg;
        const uint32_t      shmem  = get_shmem_required(num_parity_nodes, Z);
        return a205_lowreg_pays(full, lowreg, Z, shmem, num_ctas, sm_count) ? lowreg : full;
    }
} // namespace

namespace ldpc2
{

////////////////////////////////////////////////////////////////////////
// bg2_z32up_bp_allreg_x2::decode_tb()
cuphyStatus_t bg2_z32up_bp_allreg_x2::decode_tb(ldpc::decoder&               dec,
                                                const cuphyLDPCDecodeDesc_t& decodeDesc,
                                                cudaStream_t                 strm)
{
    DEBUG_PRINTF("ldpc2::bg2_z32up_bp_allreg_x2::decode_tb()\n");

    cuphyStatus_t s = CUPHY_STATUS_NOT_SUPPORTED;
    assert((0 == (decodeDesc.config.flags & CUPHY_LDPC_DECODE_WRITE_SOFT_OUTPUTS)) ||
           (decodeDesc.llr_output[0].addr));
    if(can_decode_config(dec, decodeDesc.config))
    {
        const a205_bg_desc_t* bgdesc = a205_get_bg_desc(decodeDesc.config.Z);
        if(bgdesc)
        {
            const dim3     blkDim(decodeDesc.config.Z);
            const dim3     grdDim(ldpc::decoder::get_total_num_codeword_pairs(decodeDesc));
            const uint32_t SHMEM_SIZE = get_shmem_required(decodeDesc.config.num_parity_nodes,
                                                           decodeDesc.config.Z);
            s = launch_kernel_driver(a205_kernel(decodeDesc.config.Z, decodeDesc.config.num_parity_nodes,
                                                 static_cast<int>(grdDim.x), dec.sm_count()),
                                     grdDim, blkDim, SHMEM_SIZE, strm, decodeDesc, *bgdesc);
        }
    }
#if CUPHY_DEBUG
    if((CUPHY_STATUS_SUCCESS == s) && (CUDA_SUCCESS != cuCtxSynchronize()))
    {
        s = CUPHY_STATUS_INTERNAL_ERROR;
    }
#endif
    return s;
}

////////////////////////////////////////////////////////////////////////
// bg2_z32up_bp_allreg_x2::get_workspace_size()
std::pair<bool, size_t> bg2_z32up_bp_allreg_x2::get_workspace_size(const ldpc::decoder&               dec,
                                                                   const cuphyLDPCDecodeConfigDesc_t& config,
                                                                   int                                num_cw)
{
    return std::pair<bool, size_t>(true, 0);
}

////////////////////////////////////////////////////////////////////////
// bg2_z32up_bp_allreg_x2::bg2_z32up_bp_allreg_x2()
bg2_z32up_bp_allreg_x2::bg2_z32up_bp_allreg_x2(ldpc::decoder& dec)
{
    const int MAX_SHMEM_SIZE = std::min(get_shmem_required(A205_MAX_PARITY, A205_Z_MAX),
                                        dec.max_shmem_per_block_optin());
    for(const void* f : {(const void*)ldpc2_BG2_z32up_bp_allreg_x2_tb,
                         (const void*)ldpc2_BG2_z32up_bp_allreg_x2_tb_lowreg,
                         (const void*)ldpc2_BG2_z32up_bp_allreg_x2_tb_z384,
                         (const void*)ldpc2_BG2_z32up_bp_allreg_x2_tb_midp,
                         (const void*)ldpc2_BG2_z32up_bp_allreg_x2_tb_midp_z384,
                         (const void*)ldpc2_BG2_z32up_bp_allreg_x2_tb_highp,
                         (const void*)ldpc2_BG2_z32up_bp_allreg_x2_tb_highp_lowreg,
                         (const void*)ldpc2_BG2_z32up_bp_allreg_x2_tb_highp_z384,
                         (const void*)ldpc2_BG2_a205_mixed_p,
                         (const void*)ldpc2_BG2_a205_mixed_pz,
                         (const void*)ldpc2_BG2_a205_mixed_p_lowreg,
                         (const void*)ldpc2_BG2_a205_mixed_pz_lowreg,
                         (const void*)ldpc2_BG2_a205_mixed_p_z384,
                         (const void*)ldpc2_BG2_a205_mixed_p_midp,
                         (const void*)ldpc2_BG2_a205_mixed_pz_midp,
                         (const void*)ldpc2_BG2_a205_mixed_p_midp_z384,
                         (const void*)ldpc2_BG2_a205_mixed_p_highp,
                         (const void*)ldpc2_BG2_a205_mixed_pz_highp,
                         (const void*)ldpc2_BG2_a205_mixed_p_highp_lowreg,
                         (const void*)ldpc2_BG2_a205_mixed_pz_highp_lowreg,
                         (const void*)ldpc2_BG2_a205_mixed_p_highp_z384})
    {
        ldpc::set_max_dynamic_shmem(f, MAX_SHMEM_SIZE);
    }
    DEBUG_PRINT_FUNC_ATTRIBUTES(ldpc2_BG2_z32up_bp_allreg_x2_tb);
    DEBUG_PRINT_FUNC_ATTRIBUTES(ldpc2_BG2_z32up_bp_allreg_x2_tb_lowreg);
    DEBUG_PRINT_FUNC_ATTRIBUTES(ldpc2_BG2_z32up_bp_allreg_x2_tb_z384);
    DEBUG_PRINT_FUNC_ATTRIBUTES(ldpc2_BG2_z32up_bp_allreg_x2_tb_midp);
    DEBUG_PRINT_FUNC_ATTRIBUTES(ldpc2_BG2_z32up_bp_allreg_x2_tb_midp_z384);
    DEBUG_PRINT_FUNC_ATTRIBUTES(ldpc2_BG2_z32up_bp_allreg_x2_tb_highp);
    DEBUG_PRINT_FUNC_ATTRIBUTES(ldpc2_BG2_z32up_bp_allreg_x2_tb_highp_lowreg);
    DEBUG_PRINT_FUNC_ATTRIBUTES(ldpc2_BG2_z32up_bp_allreg_x2_tb_highp_z384);
}

////////////////////////////////////////////////////////////////////////
// bg2_z32up_bp_allreg_x2::can_decode_config()
bool bg2_z32up_bp_allreg_x2::can_decode_config(const ldpc::decoder&               dec,
                                               const cuphyLDPCDecodeConfigDesc_t& cfg)
{
    if((2 != cfg.BG)                              ||
       !a205_z_supported(cfg.Z)                   ||
       !a205_kb_supported(cfg.Kb)                 ||
       (CUPHY_R_16F != cfg.llr_type)              ||
       (cfg.num_parity_nodes < A205_MIN_PARITY)   ||
       (cfg.num_parity_nodes > A205_MAX_PARITY))
    {
        return false;
    }
    const uint32_t SHMEM_BYTES = get_shmem_required(cfg.num_parity_nodes, cfg.Z);
    return (SHMEM_BYTES <= dec.max_shmem_per_block_optin());
}

////////////////////////////////////////////////////////////////////////
// bg2_z32up_bp_allreg_x2::get_launch_config()
cuphyStatus_t bg2_z32up_bp_allreg_x2::get_launch_config(const ldpc::decoder&           dec,
                                                        cuphyLDPCDecodeLaunchConfig_t& launchConfig)
{
    const cuphyLDPCDecodeConfigDesc_t& cfg = launchConfig.decode_desc.config;
    if(!can_decode_config(dec, cfg))
    {
        return CUPHY_STATUS_UNSUPPORTED_CONFIG;
    }
    const a205_bg_desc_t* bgdesc = a205_get_bg_desc(cfg.Z);
    if(!bgdesc)
    {
        return CUPHY_STATUS_UNSUPPORTED_CONFIG;
    }
    #if CUDART_VERSION >= 11000
    launchConfig.kernel_node_params_driver.blockDimX = cfg.Z;
    launchConfig.kernel_node_params_driver.blockDimY = 1;
    launchConfig.kernel_node_params_driver.blockDimZ = 1;

    launchConfig.kernel_node_params_driver.gridDimX = ldpc::decoder::get_total_num_codeword_pairs(launchConfig.decode_desc);
    launchConfig.kernel_node_params_driver.gridDimY = 1;
    launchConfig.kernel_node_params_driver.gridDimZ = 1;

    launchConfig.kernel_node_params_driver.extra          = nullptr;
    launchConfig.kernel_node_params_driver.kernelParams   = launchConfig.kernel_args;
    launchConfig.kernel_node_params_driver.sharedMemBytes = get_shmem_required(cfg.num_parity_nodes, cfg.Z);

    cudaFunction_t deviceFunction;
    MemtraceDisableScope md;
    const int num_ctas = static_cast<int>(launchConfig.kernel_node_params_driver.gridDimX);
    cudaError_t e = cudaGetFuncBySymbol(&deviceFunction, (const void*)a205_kernel(cfg.Z, cfg.num_parity_nodes, num_ctas, dec.sm_count()));
    if(e != cudaSuccess)
    {
        return CUPHY_STATUS_INTERNAL_ERROR;
    }
    launchConfig.kernel_node_params_driver.func = static_cast<CUfunction>(deviceFunction);
    #endif
    launchConfig.kernel_args[0] = &launchConfig.decode_desc;
    launchConfig.kernel_args[1] = const_cast<void*>(reinterpret_cast<const void*>(bgdesc));
    return CUPHY_STATUS_SUCCESS;
}

cuphyStatus_t prepare_bg2_algo205_mixed_launch(cuphyLDPCDecoder_t decoder,
                                              mixed_bg2_launch_config& mixed, bool mixed_z)
{
    mixed.launch.kernel_node_params_driver = {};
    const auto& d = mixed.launch.decode_desc;
    if(d.num_tbs <= 0 || d.num_tbs > CUPHY_LDPC_DECODE_DESC_MAX_TB) return CUPHY_STATUS_INVALID_ARGUMENT;
    const int p = d.tb_config[0].num_parity_nodes;
    const int lo = p < 22 ? 4 : p < 30 ? 22 : 30;
    const int hi = p < 22 ? 21 : p < 30 ? 29 : 42;
    const auto status = prepare_mixed_band<2>(decoder, mixed, 205, lo, hi, mixed_z,
                                              [](int parity, int z) { return get_shmem_required(parity, z); });
    if(status != CUPHY_STATUS_SUCCESS) return status;
    const auto& params = mixed.launch.kernel_node_params_driver;
    const int z = d.config.Z;
    const int sms = static_cast<ldpc::decoder*>(decoder)->sm_count();
    const void* symbol = nullptr;
    if(!mixed_z)
    {
        if(z == 384)
            symbol = lo == 4 ? reinterpret_cast<const void*>(ldpc2_BG2_a205_mixed_p_z384) :
                     lo == 22 ? reinterpret_cast<const void*>(ldpc2_BG2_a205_mixed_p_midp_z384) :
                                reinterpret_cast<const void*>(ldpc2_BG2_a205_mixed_p_highp_z384);
        else
        {
            if(lo == 22) symbol = reinterpret_cast<const void*>(ldpc2_BG2_a205_mixed_p_midp);
            else
            {
                const auto full = lo == 4 ? ldpc2_BG2_a205_mixed_p : ldpc2_BG2_a205_mixed_p_highp;
                const auto low = lo == 4 ? ldpc2_BG2_a205_mixed_p_lowreg : ldpc2_BG2_a205_mixed_p_highp_lowreg;
                symbol = reinterpret_cast<const void*>(a205_lowreg_pays(full, low, z, params.sharedMemBytes,
                                                                         params.gridDimX, sms) ? low : full);
            }
        }
    }
    else
    {
        if(lo == 22) symbol = reinterpret_cast<const void*>(ldpc2_BG2_a205_mixed_pz_midp);
        else
        {
            const auto full = lo == 4 ? ldpc2_BG2_a205_mixed_pz : ldpc2_BG2_a205_mixed_pz_highp;
            const auto low = lo == 4 ? ldpc2_BG2_a205_mixed_pz_lowreg : ldpc2_BG2_a205_mixed_pz_highp_lowreg;
            symbol = reinterpret_cast<const void*>(a205_lowreg_pays(full, low, z, params.sharedMemBytes,
                                                                     params.gridDimX, sms) ? low : full);
        }
    }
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
