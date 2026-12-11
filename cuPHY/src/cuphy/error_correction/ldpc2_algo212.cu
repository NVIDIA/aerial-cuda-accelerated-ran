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

// BG2 / every 38.212 lifting below 32 / p=4..42.
// LDPC_ALGO_BG2_ZLT32_X2 = 212. See ldpc2_algo212.hpp for what the name
// means and why this zone needs a mapping of its own.
//
// SHAPE. A CTA is ONE warp holding floor(32/Z) codeword PAIRS along its
// lanes -- ALGO 33's lane mapping with __half2 on top, so a CTA carries
// 2*floor(32/Z) codewords. The 200-series blockDim == Z mapping cannot
// apply below Z=32 (it would make a sub-warp CTA), and 33's x1 mapping
// leaves half the arithmetic on the table.
//
// C2V STORAGE. Compressed min-sum for the core rows -- BG2's core is degree
// <= 10, never the 4-word high-degree split BG1's degree-19 rows force --
// and forward-backward box-plus for the extension rows, one word per updated
// edge. That is ALGO 55's plan for BG2 one lifting up, and it is what closes
// the gap to it. The whole frame stays in registers.
//
// The kernel is hard-output only and has no early-termination or
// soft-output path; whatever it refuses still routes to ALGO 33.

#include <assert.h>

#include <array>
#include <utility>

#include "ldpc2_c2v_x2.cuh"
#include "ldpc2_box_plus_x2.cuh"
#include "ldpc2_c2v_cache_split.cuh"
#include "ldpc2_c2v_cache_register.cuh"
#include "ldpc2_app_address_fp_dp_desc.cuh"
#include "ldpc2_schedule_dynamic_desc.cuh"
#include "nrLDPC_templates.cuh"
#include "ldpc2_desc.cuh"
#include "ldpc2_algo212.hpp"
#include "ldpc2_mixed_band.hpp"

using namespace ldpc2;

namespace
{
    static constexpr int A212_BG                = 2;
    static constexpr int A212_MIN_PARITY        = 4;
    static constexpr int A212_MAX_PARITY        = max_parity_nodes<A212_BG>::value; // 42
    // Parity bands. The band edge is what does the work: MAX_PARITY is
    // compile-time, so it sizes the C2V frame and drops every row above the
    // band, which is where the register saving comes from: a shallow band needs
    // materially fewer registers than one reaching the deepest row set, and at
    // 32 threads per CTA that changes how many CTAs go resident. p stays a
    // RUNTIME value inside its band, exactly as ALGO 201 treats p=4..11 -- a
    // band decoder, and the number of compiled kernels is kept small on
    // purpose.
    //
    // THIS TABLE IS THE KNOB FOR KERNEL COUNT: one kernel is compiled per
    // entry, so editing this one line trades compiled variants against speed.
    // Collapsing it to {{4, 42}} yields a single ALGO 212 kernel; the cost is
    // negligible at the shallow end of the range and grows with p, since one
    // band sizes the C2V frame for the deepest row set at every p. Intermediate
    // splits sit in between. If the split is changed, keep 22/23 as a band
    // boundary -- moving it regresses the parity counts just above it. See the
    // commit message and MR description for the measurements behind this.
    static constexpr std::pair<int, int> A212_BANDS[] = {{4, 12}, {13, 22}, {23, 32}, {33, 42}};
    static constexpr int A212_NUM_BANDS = static_cast<int>(sizeof(A212_BANDS) / sizeof(A212_BANDS[0]));
    // Widest BG2 non-core update_row_degree, i.e. the box-plus storage bound.
    static constexpr int A212_BG2_MAX_BOX_PLUS_WORDS = 5;
    static constexpr int A212_MAX_Z             = 30;   // largest 38.212 lifting below 32
    // __launch_bounds__ maxThreadsPerBlock. The actual launch is
    // a212_threads_per_cta(Z) <= 32; this is the ceiling.
    static constexpr int A212_MAX_THREADS_PER_CTA = 32;
    // __launch_bounds__ minBlocksPerMultiprocessor. A 32-thread CTA gives
    // ptxas no register cap of its own, so this is what sets one: 8 CTAs x 32
    // threads = 65536/256 -> 255 registers, and the kernel lands at 234 with
    // no spill. Twelve CTAs would force the 168 the 200-series kernels get
    // from their 384-thread bound, which this body does not fit: it spills,
    // and the spill costs more than the four warps of occupancy buy -- at
    // every point on the w grid, not just at w=1. Measured, not assumed.
    static constexpr int A212_MIN_CTA_PER_SM    = 8;

    //------------------------------------------------------------------
    typedef sign_mgr_pair_src<false> sign_mgr_t;

    typedef app_loc_address_fp_dp_desc<__half2, A212_BG> app_loc_t;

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
                         A212_BG,
                         cC2V_row_map_t,
                         app_loader,
                         app_writer> C2V_t;

    // C2V is entirely register resident, in two row classes. Core rows 0-3
    // (degree 8/10) take the 3-word compressed low-degree storage -- BG2's
    // core is never the 4-word high-degree split BG1's degree-19 rows force.
    // Extension rows hold one word per updated edge, sized per row by
    // c2v_cache_split's noncore chain (BG2 non-core update_row_degree <= 5).
    // NUM_REG_C2V_NODES is the full row count, so no C2V ever reaches shared
    // memory -- which matters because this kernel's shared layout is
    // per-codeword-pair planes, not the single plane c2v_cache_split assumes
    // when it places a shared C2V region after the APP buffer.
    typedef c2v_cache_split<A212_BG,
                            A212_MAX_PARITY,
                            C2V_t,
                            core_storage_x2<A212_BG>::type,
                            c2v_storage_x2_box_plus<A212_BG2_MAX_BOX_PLUS_WORDS>,
                            cuphyLDPCDecodeConfigDesc_t> c2v_cache_t;

    // PARTIAL_LDG_TAIL on: below Z=32 a codeword is not always a whole number of
    // llr_ldg_t, so the last chunk must be read element-wise (see the header).
    typedef llr_loader_variable_batch<__half2, 4, llr_op_clamp, true> llr_loader_t;
    typedef llr_loader_t::app_buf_t                             app_buf_t;

    // MIN/MAX are pinned to the same P by the kernel template below, which
    // makes the schedule fully static; see it for why.
    template <int MIN_PARITY, int MAX_PARITY = A212_MAX_PARITY>
    using sched_t = ldpc_schedule_dynamic_desc<A212_BG,
                                               app_loc_t,
                                               c2v_cache_t,
                                               cuphyLDPCDecodeConfigDesc_t,
                                               app_loc_t::bg_desc_t,
                                               MIN_PARITY,
                                               MAX_PARITY>;

    //------------------------------------------------------------------
    // Codeword pairs per CTA, and the shared memory each pair needs. Both
    // are needed on the host (launch sizing) and the device (plane
    // addressing), so they must agree exactly.
    CUDA_BOTH_INLINE
    int a212_pairs_per_cta(int Z)
    {
        return A212_MAX_THREADS_PER_CTA / Z;
    }

    // Threads per CTA. NOT 32: exactly the lanes that own a codeword, so the
    // APP accessors need no lane predicate. The CTA is still one (partial)
    // warp, so this wastes the same lanes the mapping already wastes and
    // costs no occupancy.
    CUDA_BOTH_INLINE
    int a212_threads_per_cta(int Z)
    {
        return a212_pairs_per_cta(Z) * Z;
    }

    CUDA_BOTH_INLINE
    uint32_t a212_pair_bytes(int num_parity_nodes, int Z)
    {
        const uint32_t NUM_VAR_NODES = static_cast<uint32_t>(num_parity_nodes) + 10u;
        return round_up_to_next(shmem_llr_buffer_size(NUM_VAR_NODES,
                                                      static_cast<uint32_t>(Z),
                                                      static_cast<uint32_t>(sizeof(__half2))),
                                static_cast<uint32_t>(sizeof(ldpc_traits<__half2>::llr_sts_t)));
    }

    CUDA_BOTH_INLINE
    uint32_t a212_shmem_required(int num_parity_nodes, int Z)
    {
        return static_cast<uint32_t>(a212_pairs_per_cta(Z)) * a212_pair_bytes(num_parity_nodes, Z);
    }

    //------------------------------------------------------------------
    // a212_num_ctas()
    // Each TB starts on a CTA boundary, so a CTA never mixes transport
    // blocks. Must match prepare_ldpc_tb_group_index() with the same G.
    inline int a212_num_ctas(const cuphyLDPCDecodeDesc_t& decodeDesc)
    {
        const int G = ldpc2::mixed_codewords_per_pair * a212_pairs_per_cta(decodeDesc.config.Z);
        int       n = 0;
        for(int i = 0; i < decodeDesc.num_tbs; ++i)
        {
            n += (decodeDesc.llr_input[i].num_codewords + G - 1) / G;
        }
        return n;
    }

    //------------------------------------------------------------------
    // a212_write_hard_output()
    // The shared x2 writers pack via a 32-lane ballot transpose, which needs
    // a full warp; this CTA is a partial one. Each lane builds whole output
    // words instead, so there is no cross-lane operation at all. Kb*Z <= 300
    // bits here, i.e. at most 10 words per codeword.
    __device__ __forceinline__
    void a212_write_hard_output(const ldpc_dec_output_params<__half2>& params,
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
    // a212_find_tb()
    // Warp-uniform lower-bound search over the per-TB CTA boundaries
    // prepare_ldpc_tb_group_index() left in llr_output[].stride_elements.
    // TB 0 begins at zero by definition, so the sentinel is skipped.
    __device__ __forceinline__
    int a212_find_tb(const cuphyLDPCDecodeDesc_t& decodeDesc, unsigned int cta_index)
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
// a212_decode_tb_body()
// Shared body of both entry points; MIN_PARITY differs only in how much of
// the schedule's per-row runtime completion check survives compilation.
template <int MIN_PARITY, int MAX_PARITY = A212_MAX_PARITY, bool MIXED = false, bool MIXED_Z = false>
__device__ __forceinline__
void a212_decode_tb_body(const cuphyLDPCDecodeDesc_t& decodeDesc, const app_loc_t::bg_desc_t& bgdesc)
{
    extern __shared__ char smem[];

    const int shape_tb = MIXED ? a212_find_tb(decodeDesc, blockIdx.x) : 0;
    cuphyLDPCDecodeConfigDesc_t config = decodeDesc.config;
    if constexpr(MIXED)
    {
        config.num_parity_nodes = static_cast<int16_t>(decodeDesc.tb_config[shape_tb].num_parity_nodes);
        config.Z = static_cast<int16_t>(decodeDesc.tb_config[shape_tb].Z);
    }
    const int Z         = MIXED ? config.Z : decodeDesc.config.Z;
    const int NUM_PAIRS = a212_pairs_per_cta(Z);
    const int pair      = threadIdx.x / Z;
    const int z         = threadIdx.x - (pair * Z);

    //------------------------------------------------------------------
    // Which transport block, and which of its codewords, does this CTA own?
    const int tb        = MIXED ? shape_tb : a212_find_tb(decodeDesc, blockIdx.x);
    const int base_cw   = (blockIdx.x - decodeDesc.llr_output[tb].stride_elements) *
                          (ldpc2::mixed_codewords_per_pair * NUM_PAIRS);
    const int tb_num_cw = decodeDesc.llr_input[tb].num_codewords;

    const uint32_t PAIR_BYTES = a212_pair_bytes(MIXED ? config.num_parity_nodes : decodeDesc.config.num_parity_nodes, Z);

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
        if constexpr(MIXED) loader_params.num_cw_elements = (10 + config.num_parity_nodes) * Z;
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

    sched_t<MIN_PARITY, MAX_PARITY> sched(smem, MIXED ? config : decodeDesc.config, bgdesc, SMEM_OFFSET, z);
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
        a212_write_hard_output(out_params,
                               reinterpret_cast<const app_buf_t*>(smem + (i * PAIR_BYTES)));
    }
}

////////////////////////////////////////////////////////////////////////
// ldpc2_BG2_zlt32_x2_tb<P>()
// One kernel per parity count. Pinning MIN == MAX == P makes the schedule
// fully static: the per-row IS_LAST_ROW test against the runtime parity count
// disappears, rows above P are never instantiated, and -- what matters most
// here -- the C2V frame is sized to the band instead of to the deepest row
// set. That last effect is worth far more on BG2 than on BG1, because this
// range is 39 parity values wide and the frame at the shallow end is a
// fraction of the deep end's, which is what changes CTA residency.
//
// It also subsumes the earlier high-p twin, which existed only to raise
// MIN_PARITY for p >= 22; a band edge does that and more.
template <int BAND>
__global__ __launch_bounds__(A212_MAX_THREADS_PER_CTA, A212_MIN_CTA_PER_SM)
void ldpc2_BG2_zlt32_x2_tb(cuphyLDPCDecodeDesc_t decodeDesc, app_loc_t::bg_desc_t bgdesc)
{
    a212_decode_tb_body<A212_BANDS[BAND].first, A212_BANDS[BAND].second>(decodeDesc, bgdesc);
}

//------------------------------------------------------------------
// a212_kernel_for(): the kernel serving a parity count, null outside the band.
typedef void (*a212_kernel_t)(cuphyLDPCDecodeDesc_t, app_loc_t::bg_desc_t);

template <int... BS>
std::array<a212_kernel_t, sizeof...(BS)>
a212_make_table(std::integer_sequence<int, BS...>)
{
    return {{ &ldpc2_BG2_zlt32_x2_tb<BS>... }};
}

const std::array<a212_kernel_t, A212_NUM_BANDS> A212_KERNELS =
    a212_make_table(std::make_integer_sequence<int, A212_NUM_BANDS>{});

a212_kernel_t a212_kernel_for(int num_parity_nodes)
{
    for(int b = 0; b < A212_NUM_BANDS; ++b)
    {
        if((num_parity_nodes >= A212_BANDS[b].first) && (num_parity_nodes <= A212_BANDS[b].second))
        {
            return A212_KERNELS[b];
        }
    }
    return nullptr;
}

template <int BAND>
__global__ __launch_bounds__(A212_MAX_THREADS_PER_CTA, A212_MIN_CTA_PER_SM)
void ldpc2_BG2_a212_mixed_p(const __grid_constant__ cuphyLDPCDecodeDesc_t desc, app_loc_t::bg_desc_t bg)
{
    a212_decode_tb_body<A212_BANDS[BAND].first, A212_BANDS[BAND].second, true, false>(desc, bg);
}

template <int BAND>
__global__ __launch_bounds__(A212_MAX_THREADS_PER_CTA, A212_MIN_CTA_PER_SM)
void ldpc2_BG2_a212_mixed_pz(const __grid_constant__ cuphyLDPCDecodeDesc_t desc,
                          const __grid_constant__ ldpc2::mixed_bg2_parameters geometry)
{
    const int tb = a212_find_tb(desc, blockIdx.x);
    a212_decode_tb_body<A212_BANDS[BAND].first, A212_BANDS[BAND].second, true, true>(desc,
        geometry.bg[geometry.bg_index[tb]]);
}

using a212_mixed_pz_kernel_t = void (*)(cuphyLDPCDecodeDesc_t, ldpc2::mixed_bg2_parameters);

template <int... BS>
auto a212_make_mixed_table(std::integer_sequence<int, BS...>)
{
    return std::array<std::pair<a212_kernel_t, a212_mixed_pz_kernel_t>, sizeof...(BS)>{
        std::pair<a212_kernel_t, a212_mixed_pz_kernel_t>{&ldpc2_BG2_a212_mixed_p<BS>,
                                                      &ldpc2_BG2_a212_mixed_pz<BS>}...};
}

const auto A212_MIXED_KERNELS = a212_make_mixed_table(std::make_integer_sequence<int, A212_NUM_BANDS>{});

} // namespace

namespace ldpc2
{

////////////////////////////////////////////////////////////////////////
// bg2_zlt32_x2::bg2_zlt32_x2()
bg2_zlt32_x2::bg2_zlt32_x2(ldpc::decoder&)
{
    for(const auto& kernels : A212_MIXED_KERNELS)
    {
        for(const void* symbol : {reinterpret_cast<const void*>(kernels.first),
                                 reinterpret_cast<const void*>(kernels.second)})
        {
            cudaFunction_t function{};
            const auto result = cudaGetFuncBySymbol(&function, symbol);
            if(result != cudaSuccess) throw cuphy_i::cuda_exception(result);
        }
    }
}

////////////////////////////////////////////////////////////////////////
// bg2_zlt32_x2::decode_tb()
cuphyStatus_t bg2_zlt32_x2::decode_tb(ldpc::decoder&               dec,
                                const cuphyLDPCDecodeDesc_t& decodeDesc,
                                cudaStream_t                 strm)
{
    DEBUG_PRINTF("ldpc2::bg2_zlt32_x2::decode_tb()\n");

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
                                ldpc2::mixed_codewords_per_pair * a212_pairs_per_cta(decodeDesc.config.Z));

    const app_loc_t::bg_desc_t* bgdesc = app_loc_t::get_bg_desc_small(decodeDesc.config.Z);
    if(!bgdesc)
    {
        return CUPHY_STATUS_INTERNAL_ERROR;
    }

    dim3           blkDim(a212_threads_per_cta(decodeDesc.config.Z));
    dim3           grdDim(a212_num_ctas(decodeDesc));
    const uint32_t SHMEM_SIZE = a212_shmem_required(decodeDesc.config.num_parity_nodes,
                                                    decodeDesc.config.Z);

    const a212_kernel_t kernel = a212_kernel_for(decodeDesc.config.num_parity_nodes);
    if(nullptr == kernel)
    {
        return CUPHY_STATUS_UNSUPPORTED_CONFIG;
    }
    cuphyStatus_t s = launch_kernel_driver(kernel, grdDim, blkDim, SHMEM_SIZE, strm, indexedDecodeDesc, *bgdesc);

#if CUPHY_DEBUG
    if((CUPHY_STATUS_SUCCESS == s) && (CUDA_SUCCESS != cuCtxSynchronize()))
    {
        s = CUPHY_STATUS_INTERNAL_ERROR;
    }
#endif
    return s;
}

////////////////////////////////////////////////////////////////////////
// bg2_zlt32_x2::get_workspace_size()
std::pair<bool, size_t> bg2_zlt32_x2::get_workspace_size(const ldpc::decoder&,
                                                   const cuphyLDPCDecodeConfigDesc_t&,
                                                   int)
{
    return std::pair<bool, size_t>(true, 0);
}

////////////////////////////////////////////////////////////////////////
// bg2_zlt32_x2::can_decode_config()
bool bg2_zlt32_x2::can_decode_config(const ldpc::decoder&               dec,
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
    // Kb is a runtime scalar here (a 32-lane CTA does not tie words-per-warp
    // to Kb the way the 200-series' blockDim == Z does), but it still bounds
    // the OUTPUT: the writer emits Kb*Z bits into a buffer the caller sized
    // for the Kb 38.212 derived. Accepting a Kb outside BG2's set would
    // overrun it, which is the same gate the BG1 band decoders spell as
    // Kb == 22.
    if((cfg.Kb != 6) && (cfg.Kb != 8) && (cfg.Kb != 9) && (cfg.Kb != 10))
    {
        return false;
    }
    if((cfg.llr_type != CUPHY_R_16F)                                  ||
       (cfg.BG != A212_BG)                                            ||
       (0 != (cfg.flags & CUPHY_LDPC_DECODE_WRITE_SOFT_OUTPUTS))      ||
       (0 != (cfg.flags & CUPHY_LDPC_DECODE_EARLY_TERM))              ||
       (cfg.Z < 2) || (cfg.Z > A212_MAX_Z)                            ||
       (cfg.num_parity_nodes < A212_MIN_PARITY)                       ||
       (cfg.num_parity_nodes > A212_MAX_PARITY))
    {
        return false;
    }
    // Not every integer below 32 is a 38.212 lifting size; accept exactly the
    // ones that resolve a base graph descriptor.
    if(nullptr == app_loc_t::get_bg_desc_small(cfg.Z))
    {
        return false;
    }
    const uint32_t SHMEM_SIZE = a212_shmem_required(cfg.num_parity_nodes, cfg.Z);
    return (static_cast<int>(SHMEM_SIZE) * A212_MIN_CTA_PER_SM <= dec.max_shmem_per_block_optin());
}

////////////////////////////////////////////////////////////////////////
// bg2_zlt32_x2::get_launch_config()
cuphyStatus_t bg2_zlt32_x2::get_launch_config(const ldpc::decoder&           dec,
                                        cuphyLDPCDecodeLaunchConfig_t& launchConfig)
{
    const cuphyLDPCDecodeConfigDesc_t& config = launchConfig.decode_desc.config;
    if(!can_decode_config(dec, config))
    {
        return CUPHY_STATUS_UNSUPPORTED_CONFIG;
    }

    prepare_ldpc_tb_group_index(launchConfig.decode_desc,
                                ldpc2::mixed_codewords_per_pair * a212_pairs_per_cta(config.Z));

#if CUDART_VERSION >= 11000
    launchConfig.kernel_node_params_driver.blockDimX = a212_threads_per_cta(config.Z);
    launchConfig.kernel_node_params_driver.blockDimY = 1;
    launchConfig.kernel_node_params_driver.blockDimZ = 1;

    launchConfig.kernel_node_params_driver.gridDimX = a212_num_ctas(launchConfig.decode_desc);
    launchConfig.kernel_node_params_driver.gridDimY = 1;
    launchConfig.kernel_node_params_driver.gridDimZ = 1;

    launchConfig.kernel_node_params_driver.extra          = nullptr;
    launchConfig.kernel_node_params_driver.kernelParams   = launchConfig.kernel_args;
    launchConfig.kernel_node_params_driver.sharedMemBytes =
        a212_shmem_required(config.num_parity_nodes, config.Z);

    cudaFunction_t    deviceFunction;
    MemtraceDisableScope md;
    const a212_kernel_t kernel = a212_kernel_for(config.num_parity_nodes);
    if(nullptr == kernel)
    {
        return CUPHY_STATUS_UNSUPPORTED_CONFIG;
    }
    cudaError_t e = cudaGetFuncBySymbol(&deviceFunction, reinterpret_cast<const void*>(kernel));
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

cuphyStatus_t prepare_bg2_algo212_mixed_launch(cuphyLDPCDecoder_t decoder,
                                                  mixed_bg2_launch_config& mixed, bool mixed_z)
{
    mixed.launch.kernel_node_params_driver = {};
    const auto& d = mixed.launch.decode_desc;
    if(d.num_tbs <= 0 || d.num_tbs > CUPHY_LDPC_DECODE_DESC_MAX_TB) return CUPHY_STATUS_INVALID_ARGUMENT;
    int band = -1;
    for(int i = 0; i < A212_NUM_BANDS; ++i)
        if(d.tb_config[0].num_parity_nodes >= A212_BANDS[i].first &&
           d.tb_config[0].num_parity_nodes <= A212_BANDS[i].second) band = i;
    if(band < 0) return CUPHY_STATUS_UNSUPPORTED_CONFIG;
    const auto status = prepare_mixed_band<2>(decoder, mixed, 212, A212_BANDS[band].first,
                                            A212_BANDS[band].second, mixed_z,
                                            [](int p, int z) { return a212_shmem_required(p, z); }, 2, 30);
    if(status != CUPHY_STATUS_SUCCESS) return status;
    const auto& kernels = A212_MIXED_KERNELS[band];
    const void* symbol = mixed_z ? reinterpret_cast<const void*>(kernels.second) :
                                  reinterpret_cast<const void*>(kernels.first);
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
