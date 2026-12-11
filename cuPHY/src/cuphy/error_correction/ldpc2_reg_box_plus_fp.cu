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

//#define CUPHY_DEBUG 1

#include <assert.h>
#include "ldpc2_desc.cuh"
#include "ldpc2_c2v.cuh"
#include "ldpc2_app_address_fp_desc.cuh"
#include "ldpc2_box_plus.cuh"
#include "ldpc2_reg_box_plus_fp.hpp"
#include "cuphy_err.hpp"
#include "ldpc2_schedule_dynamic_desc.cuh"
#include "ldpc2_c2v_cache_register.cuh"
#include "ldpc2_crc_dispatch.cuh"

using namespace ldpc2;

#ifndef CUPHY_LDPC_REVERSE_ROWS
#define CUPHY_LDPC_REVERSE_ROWS 0
#endif

#if CUPHY_LDPC_REVERSE_ROWS
#define CUPHY_LDPC_BOX_PLUS_SCHEDULE ldpc2::ldpc_schedule_dynamic_desc_reverse
#else
#define CUPHY_LDPC_BOX_PLUS_SCHEDULE ldpc2::ldpc_schedule_dynamic_desc
#endif

namespace
{
    // Single set of values for all kernels in this module, for now...
    const int MAX_THREADS_PER_CTA = 384;
    const int MIN_CTA_PER_SM      = 1;

    //------------------------------------------------------------------
    // Maximum number of parity nodes supported by this kernel
    const int MAX_NUM_PARITY_BG1      = 46;
    const int MAX_NUM_PARITY_BG2      = 42;
    const int MIN_PUNCTURED_ROW_START            = 4;
    const int MAX_PUNCTURED_ROW_START            = 12;
    const int PUNCTURED_ROW_END                  = 13;
    const int MIN_NUM_PARITY_BG1_PUNCTURED_ROWS = 36;
    const int MAX_NUM_PARITY_BG1_PUNCTURED_ROWS = 45;

    //------------------------------------------------------------------
    // Number of per-row storage words
    [[maybe_unused]] const int NUM_STORAGE_WORDS_BG1 = 10;
    [[maybe_unused]] const int NUM_STORAGE_WORDS_BG2 = 5;

    // APP address calculation
    // Using floating point instruction APP address calculation
    // sequence
    template <int BG> using app_loc_t = app_loc_address_fp_desc<__half, BG>;

    //------------------------------------------------------------------
    // Alias template for compressed C2V row processors, with a template
    // parameter for the C2V row storage. The sign processor and min
    // sum updater have been chosen to be the "fastest" for some
    // architecture and lifting size combinations.
    //typedef ldpc2::cC2V_row_proc<__half,
    //                             ldpc2::cC2V_row_context<__half,
    //                                                     sign_dst_fp_t,
    //                                                     ldpc2::min_sum_update_half_0,
    //                                                     C2V_storage_t>
    //                            > cC2V_row_proc;
    //------------------------------------------------------------------
    // box_plus_all_row_map_t
    // The C2V_row_proc template requires a row map template with template
    // arguments BG (int), CHECK_IDX (int), TStorage (per-row storage
    // structure. We use simple_row_map to indicate that all rows should
    // use the same template. (Other kernels might choose differently for
    // different rows.)
    template <int   BG,
              int   CHECK_IDX,
              class TC2VStorage> using box_plus_all_row_map_t = simple_row_map<BG,
                                                                               CHECK_IDX,
                                                                               TC2VStorage,
                                                                               box_plus_row_proc<box_plus_op, __half>>;
    //------------------------------------------------------------------
    // Kernel configuration structure, with typedefs for kernel execution
    // BG_: base graph (1 or 2)
    // TKernelParams: Class/struct used for kernel parameters
    // NUM_STORAGE_WORDS: Number of storage words for each parity row
    // MAX_PARITY_ROWS: Maximum number of parity rows supported by the kernel
    template <int   BG_,
              int   NUM_STORAGE_WORDS,
              int   MAX_PARITY_ROWS,
              class TKernelParams,
              int   MIN_PARITY_ROWS_ = 4,
              template <int, class, class, class, class, int, int> class TSchedule = CUPHY_LDPC_BOX_PLUS_SCHEDULE>
    struct ldpc2_reg_box_plus_fp_kernel_config
    {
        static constexpr int BG              = BG_;
        static constexpr int MIN_PARITY_ROWS = MIN_PARITY_ROWS_;

        // C2V per-row storage. Larger storage allows faster row
        // processing, but increases register pressure (and may incur
        // register spills).
        typedef ldpc2::C2V_storage_t<__half, NUM_STORAGE_WORDS> c2v_storage_t;
        typedef TKernelParams                                   kernel_params_t;

        typedef C2V_row_proc<__half,
                             BG,
                             box_plus_all_row_map_t,
                             app_loader,
                             app_writer>                                  C2V_t;
        //- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
        // C2V message cache (register memory here)
        typedef ldpc2::c2v_cache_register<BG,
                                          MAX_PARITY_ROWS,
                                          C2V_t,
                                          c2v_storage_t,
                                          kernel_params_t>                c2v_cache_t;
        //- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
        // LLR loader, used to load LLR data from global to shared memory
        typedef ldpc2::llr_loader_variable_batch<__half, 4, llr_op_clamp> llr_loader_t;
        // Data type in APP shared memory buffer (__half or __half2)
        typedef typename llr_loader_t::app_buf_t                          app_buf_t;
        //- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
        // "Dynamic" schedule, with the number of parity rows not known until runtime.
        typedef TSchedule<BG,
                                                  app_loc_t<BG_>,
                                                  c2v_cache_t,
                                                  kernel_params_t,
                                                  typename app_loc_t<BG_>::bg_desc_t,
                                                  MIN_PARITY_ROWS,
                                                  MAX_PARITY_ROWS> sched_t;
    };
} // namespace


////////////////////////////////////////////////////////////////////////
// ldpc2_BG1_reg_box_plus_fp_tb_impl<ENABLE_ACCESSORY_FEATURES, DUMP>()
// Base graph 1 body, shared by _tb, _tb_core and _tb_dumpApp.
// DUMP adds the ET-free per-iteration APP dump; discarded when false.
template <bool ENABLE_ACCESSORY_FEATURES, bool DUMP>
__device__ __forceinline__
void ldpc2_BG1_reg_box_plus_fp_tb_impl(const cuphyLDPCDecodeDesc_t& decodeDesc, app_loc_t<1>::bg_desc_t bgdesc)
{
    // smem_tb, not smem: a template's extern __shared__ clashes (nvcc #1556)
    // with the non-template kernels in this file.
    extern __shared__ char smem_tb[];

    typedef ldpc2_reg_box_plus_fp_kernel_config<1,
                  NUM_STORAGE_WORDS_BG1,
                  MAX_NUM_PARITY_BG1,
                  cuphyLDPCDecodeConfigDesc_t> kernel_config_t;

    kernel_config_t::llr_loader_t::load_sync(smem_tb, decodeDesc, blockIdx.x);

    kernel_config_t::sched_t sched(decodeDesc.config,
                                   bgdesc,
                                   static_cast<int>(__cvta_generic_to_shared(smem_tb)),
                                   threadIdx.x);
    auto    crc  = ldpc2::et_crc_traits<kernel_config_t::app_buf_t>::failure;
    int32_t iter = 0;
    if constexpr(DUMP)
    {
        for(iter = 0; iter < decodeDesc.config.max_iterations; ++iter)
        {
            sched.do_iteration();
            ldpc_dump_app<true>(decodeDesc,
                reinterpret_cast<const kernel_config_t::app_buf_t*>(smem_tb), iter,
                (max_info_nodes<kernel_config_t::BG>::value + 4) * decodeDesc.config.Z);
        }
    }
    else
    {
        const uint32_t size_before_et = shmem_llr_buffer_size(
            decodeDesc.config.num_parity_nodes + max_info_nodes<1>::value,
            decodeDesc.config.Z,
            sizeof(kernel_config_t::app_buf_t));
        iter = ldpc2::run_tb_iterations_with_early_termination<ENABLE_ACCESSORY_FEATURES, 1>(
            sched, decodeDesc, blockIdx.x,
            reinterpret_cast<const kernel_config_t::app_buf_t*>(smem_tb),
            smem_tb, size_before_et, crc);
    }

    ldpc_dec_output_variable_loop(decodeDesc, reinterpret_cast<const kernel_config_t::app_buf_t*>(smem_tb));
    if constexpr(!DUMP)
    {
        ldpc2::write_early_termination_outputs<ENABLE_ACCESSORY_FEATURES, kernel_config_t::app_buf_t>(decodeDesc, blockIdx.x, crc, iter);
    }
    if(ldpc2::accessory_flag_enabled<ENABLE_ACCESSORY_FEATURES>(decodeDesc.config.flags, CUPHY_LDPC_DECODE_WRITE_SOFT_OUTPUTS))
    {
        ldpc_dec_soft_output(decodeDesc, reinterpret_cast<const kernel_config_t::app_buf_t*>(smem_tb));
    }
}

////////////////////////////////////////////////////////////////////////
// ldpc2_BG2_reg_box_plus_fp_tb_impl<ENABLE_ACCESSORY_FEATURES, DUMP>()
// Base graph 2 body, shared by _tb, _tb_core and _tb_dumpApp.
// DUMP adds the ET-free per-iteration APP dump; discarded when false.
template <bool ENABLE_ACCESSORY_FEATURES, bool DUMP>
__device__ __forceinline__
void ldpc2_BG2_reg_box_plus_fp_tb_impl(const cuphyLDPCDecodeDesc_t& decodeDesc, app_loc_t<2>::bg_desc_t bgdesc)
{
    // smem_tb, not smem: a template's extern __shared__ clashes (nvcc #1556)
    // with the non-template kernels in this file.
    extern __shared__ char smem_tb[];

    typedef ldpc2_reg_box_plus_fp_kernel_config<2,
                  NUM_STORAGE_WORDS_BG2,
                  MAX_NUM_PARITY_BG2,
                  cuphyLDPCDecodeConfigDesc_t> kernel_config_t;

    kernel_config_t::llr_loader_t::load_sync(smem_tb, decodeDesc, blockIdx.x);

    kernel_config_t::sched_t sched(decodeDesc.config,
                                   bgdesc,
                                   static_cast<int>(__cvta_generic_to_shared(smem_tb)),
                                   threadIdx.x);
    auto    crc  = ldpc2::et_crc_traits<kernel_config_t::app_buf_t>::failure;
    int32_t iter = 0;
    if constexpr(DUMP)
    {
        for(iter = 0; iter < decodeDesc.config.max_iterations; ++iter)
        {
            sched.do_iteration();
            ldpc_dump_app<true>(decodeDesc,
                reinterpret_cast<const kernel_config_t::app_buf_t*>(smem_tb), iter,
                (max_info_nodes<kernel_config_t::BG>::value + 4) * decodeDesc.config.Z);
        }
    }
    else
    {
        const uint32_t size_before_et = shmem_llr_buffer_size(
            decodeDesc.config.num_parity_nodes + max_info_nodes<2>::value,
            decodeDesc.config.Z,
            sizeof(kernel_config_t::app_buf_t));
        iter = ldpc2::run_tb_iterations_with_early_termination<ENABLE_ACCESSORY_FEATURES, 2>(
            sched, decodeDesc, blockIdx.x,
            reinterpret_cast<const kernel_config_t::app_buf_t*>(smem_tb),
            smem_tb, size_before_et, crc);
    }

    ldpc_dec_output_variable(decodeDesc, reinterpret_cast<const kernel_config_t::app_buf_t*>(smem_tb));
    if constexpr(!DUMP)
    {
        ldpc2::write_early_termination_outputs<ENABLE_ACCESSORY_FEATURES, kernel_config_t::app_buf_t>(decodeDesc, blockIdx.x, crc, iter);
    }
    if(ldpc2::accessory_flag_enabled<ENABLE_ACCESSORY_FEATURES>(decodeDesc.config.flags, CUPHY_LDPC_DECODE_WRITE_SOFT_OUTPUTS))
    {
        ldpc_dec_soft_output(decodeDesc, reinterpret_cast<const kernel_config_t::app_buf_t*>(smem_tb));
    }
}

////////////////////////////////////////////////////////////////////////
// ldpc2_BG1_reg_box_plus_fp_tb()
// Base graph 1 kernel, transport block interface
extern "C"
__global__ __launch_bounds__(MAX_THREADS_PER_CTA, MIN_CTA_PER_SM)
void ldpc2_BG1_reg_box_plus_fp_tb(const __grid_constant__ cuphyLDPCDecodeDesc_t decodeDesc, app_loc_t<1>::bg_desc_t bgdesc)
{
    ldpc2_BG1_reg_box_plus_fp_tb_impl<true, false>(decodeDesc, bgdesc);
}

extern "C"
__global__ __launch_bounds__(MAX_THREADS_PER_CTA, MIN_CTA_PER_SM)
void ldpc2_BG1_reg_box_plus_fp_tb_core(const __grid_constant__ cuphyLDPCDecodeDesc_t decodeDesc, app_loc_t<1>::bg_desc_t bgdesc)
{
    ldpc2_BG1_reg_box_plus_fp_tb_impl<false, false>(decodeDesc, bgdesc);
}

////////////////////////////////////////////////////////////////////////
// ldpc2_BG1_reg_box_plus_fp_tb_punctured_rows()
// Base graph 1 punctured-row accessory kernel, transport-block interface
template <bool ENABLE_ACCESSORY_FEATURES, bool DUMP>
__device__ __forceinline__
void ldpc2_BG1_reg_box_plus_fp_tb_punctured_rows_impl(
    const cuphyLDPCDecodeDesc_t& decodeDesc,
    app_loc_t<1>::bg_desc_t bgdesc)
{
    extern __shared__ char smem_punctured_rows[];

    typedef ldpc2_reg_box_plus_fp_kernel_config<1,
                                                NUM_STORAGE_WORDS_BG1,
                                                MAX_NUM_PARITY_BG1_PUNCTURED_ROWS,
                                                cuphyLDPCDecodeConfigDesc_t,
                                                MIN_NUM_PARITY_BG1_PUNCTURED_ROWS,
                                                ldpc2::ldpc_schedule_dynamic_desc_punctured_rows> kernel_config_t;

    kernel_config_t::llr_loader_t::load_sync(
        smem_punctured_rows, decodeDesc, blockIdx.x);

    kernel_config_t::sched_t sched(
        decodeDesc.config,
        bgdesc,
        static_cast<int>(__cvta_generic_to_shared(smem_punctured_rows)),
        threadIdx.x);
    auto    crc  = ldpc2::et_crc_traits<kernel_config_t::app_buf_t>::failure;
    int32_t iter = 0;
    if constexpr(DUMP)
    {
        for(iter = 0; iter < decodeDesc.config.max_iterations; ++iter)
        {
            sched.do_iteration();
            ldpc_dump_app<true>(
                decodeDesc,
                reinterpret_cast<const kernel_config_t::app_buf_t*>(
                    smem_punctured_rows),
                iter,
                (max_info_nodes<kernel_config_t::BG>::value + 4) *
                    decodeDesc.config.Z);
        }
    }
    else
    {
        const uint32_t size_before_et = shmem_llr_buffer_size(
            decodeDesc.config.num_parity_nodes + max_info_nodes<1>::value,
            decodeDesc.config.Z,
            sizeof(kernel_config_t::app_buf_t));
        iter = ldpc2::run_tb_iterations_with_early_termination<
            ENABLE_ACCESSORY_FEATURES, 1>(
                sched,
                decodeDesc,
                blockIdx.x,
                reinterpret_cast<const kernel_config_t::app_buf_t*>(
                    smem_punctured_rows),
                smem_punctured_rows,
                size_before_et,
                crc);
    }

    ldpc_dec_output_variable_loop(
        decodeDesc,
        reinterpret_cast<const kernel_config_t::app_buf_t*>(
            smem_punctured_rows));

    if constexpr(!DUMP)
    {
        ldpc2::write_early_termination_outputs<
            ENABLE_ACCESSORY_FEATURES, kernel_config_t::app_buf_t>(
                decodeDesc, blockIdx.x, crc, iter);
    }
    if(ldpc2::accessory_flag_enabled<ENABLE_ACCESSORY_FEATURES>(
           decodeDesc.config.flags, CUPHY_LDPC_DECODE_WRITE_SOFT_OUTPUTS))
    {
        ldpc_dec_soft_output(
            decodeDesc,
            reinterpret_cast<const kernel_config_t::app_buf_t*>(
                smem_punctured_rows));
    }
}

extern "C"
__global__ __launch_bounds__(MAX_THREADS_PER_CTA, MIN_CTA_PER_SM)
void ldpc2_BG1_reg_box_plus_fp_tb_punctured_rows(
    cuphyLDPCDecodeDesc_t decodeDesc,
    app_loc_t<1>::bg_desc_t bgdesc)
{
    ldpc2_BG1_reg_box_plus_fp_tb_punctured_rows_impl<true, false>(
        decodeDesc, bgdesc);
}


////////////////////////////////////////////////////////////////////////
// ldpc2_BG2_reg_box_plus_fp_tb()
// Base graph 2 kernel, transport block interface
extern "C"
__global__ __launch_bounds__(MAX_THREADS_PER_CTA, MIN_CTA_PER_SM)
void ldpc2_BG2_reg_box_plus_fp_tb(const __grid_constant__ cuphyLDPCDecodeDesc_t decodeDesc, app_loc_t<2>::bg_desc_t bgdesc)
{
    ldpc2_BG2_reg_box_plus_fp_tb_impl<true, false>(decodeDesc, bgdesc);
}

extern "C"
__global__ __launch_bounds__(MAX_THREADS_PER_CTA, MIN_CTA_PER_SM)
void ldpc2_BG2_reg_box_plus_fp_tb_core(const __grid_constant__ cuphyLDPCDecodeDesc_t decodeDesc, app_loc_t<2>::bg_desc_t bgdesc)
{
    ldpc2_BG2_reg_box_plus_fp_tb_impl<false, false>(decodeDesc, bgdesc);
}

#if CUPHY_LDPC_SPLIT_DUMP_KERNELS
////////////////////////////////////////////////////////////////////////
// ET-free per-iteration APP dump path (split-dump twins). The ET production
// kernels above are never touched: these are separate __global__ entry points,
// reached only when the caller sets CUPHY_LDPC_DECODE_DUMP_INTERM. Dumps are
// never timed, so one twin per base graph suffices and the timed kernels stay
// dump-free in every build.
////////////////////////////////////////////////////////////////////////
extern "C"
__global__ __launch_bounds__(MAX_THREADS_PER_CTA, MIN_CTA_PER_SM)
void ldpc2_BG1_reg_box_plus_fp_tb_dumpApp(const __grid_constant__ cuphyLDPCDecodeDesc_t decodeDesc, app_loc_t<1>::bg_desc_t bgdesc)
{
    ldpc2_BG1_reg_box_plus_fp_tb_impl<false, true>(decodeDesc, bgdesc);
}
extern "C"
__global__ __launch_bounds__(MAX_THREADS_PER_CTA, MIN_CTA_PER_SM)
void ldpc2_BG1_reg_box_plus_fp_tb_punctured_rows_dumpApp(
    cuphyLDPCDecodeDesc_t decodeDesc,
    app_loc_t<1>::bg_desc_t bgdesc)
{
    ldpc2_BG1_reg_box_plus_fp_tb_punctured_rows_impl<false, true>(
        decodeDesc, bgdesc);
}
extern "C"
__global__ __launch_bounds__(MAX_THREADS_PER_CTA, MIN_CTA_PER_SM)
void ldpc2_BG2_reg_box_plus_fp_tb_dumpApp(const __grid_constant__ cuphyLDPCDecodeDesc_t decodeDesc, app_loc_t<2>::bg_desc_t bgdesc)
{
    ldpc2_BG2_reg_box_plus_fp_tb_impl<false, true>(decodeDesc, bgdesc);
}
#endif // CUPHY_LDPC_SPLIT_DUMP_KERNELS

namespace ldpc2
{


////////////////////////////////////////////////////////////////////////
// reg_box_plus_fp::decode_tb()
cuphyStatus_t reg_box_plus_fp::decode_tb(ldpc::decoder&               dec,
                                         const cuphyLDPCDecodeDesc_t& decodeDesc,
                                         cudaStream_t                 strm)
{
    DEBUG_PRINTF("ldpc2::reg_box_plus_fp::decode_tb()\n");
    const bool skip_punctured_rows =
        0 != (decodeDesc.config.flags & CUPHY_LDPC_DECODE_PUNCTURED_ROW_HOLE);
    if(skip_punctured_rows &&
       ((decodeDesc.config.BG != 1) ||
        (decodeDesc.config.Z != 384) ||
        (decodeDesc.config.num_parity_nodes < MIN_NUM_PARITY_BG1_PUNCTURED_ROWS) ||
        (decodeDesc.config.num_parity_nodes > MAX_NUM_PARITY_BG1_PUNCTURED_ROWS) ||
        (decodeDesc.config.punctured_row_start < MIN_PUNCTURED_ROW_START) ||
        (decodeDesc.config.punctured_row_start > MAX_PUNCTURED_ROW_START) ||
        (decodeDesc.config.punctured_row_end != PUNCTURED_ROW_END)))
    {
        return CUPHY_STATUS_UNSUPPORTED_CONFIG;
    }

    cuphyStatus_t s = CUPHY_STATUS_NOT_SUPPORTED;
    //------------------------------------------------------------------
    // Make sure that at least the first output pointer is non-NULL if
    // writing soft outputs is requested.
    assert((0 == (decodeDesc.config.flags & CUPHY_LDPC_DECODE_WRITE_SOFT_OUTPUTS)) ||
           (decodeDesc.llr_output[0].addr));
    //------------------------------------------------------------------
    dim3 grdDim(ldpc::decoder::get_total_num_codewords(decodeDesc));
    dim3 blkDim(decodeDesc.config.Z);

    if(decodeDesc.config.llr_type == CUPHY_R_16F)
    {
        switch(decodeDesc.config.BG)
        {
        case 1:
            {
                //------------------------------------------------------------------
                // Determine the dynamic amount of shared memory
                const uint32_t SHMEM_SIZE = shmem_size_with_et_context(shmem_llr_buffer_size(decodeDesc.config.num_parity_nodes + max_info_nodes<1>::value, // num shared memory nodes
                                                                  decodeDesc.config.Z,                                           // lifting size
                                                                  sizeof(__half)));                                              // element size

                //------------------------------------------------------------------
                // Retrieve the base graph descriptor
                const app_loc_t<1>::bg_desc_t* bgdesc = app_loc_t<1>::get_bg_desc(decodeDesc.config.Z);
                if(!bgdesc) break;

                //------------------------------------------------------------------
                // Launch the kernel
#if CUPHY_LDPC_SPLIT_DUMP_KERNELS
                if(0 != (decodeDesc.config.flags & CUPHY_LDPC_DECODE_DUMP_INTERM))
                {
                    if(skip_punctured_rows)
                    {
                        DEBUG_PRINT_FUNC_MAX_BLOCKS(
                            ldpc2_BG1_reg_box_plus_fp_tb_punctured_rows_dumpApp,
                            blkDim, SHMEM_SIZE);
                        s = launch_kernel_driver(
                            ldpc2_BG1_reg_box_plus_fp_tb_punctured_rows_dumpApp,
                            grdDim, blkDim, SHMEM_SIZE, strm,
                            decodeDesc, *bgdesc);
                    }
                    else
                    {
                        DEBUG_PRINT_FUNC_MAX_BLOCKS(
                            ldpc2_BG1_reg_box_plus_fp_tb_dumpApp,
                            blkDim, SHMEM_SIZE);
                        s = launch_kernel_driver(
                            ldpc2_BG1_reg_box_plus_fp_tb_dumpApp,
                            grdDim, blkDim, SHMEM_SIZE, strm,
                            decodeDesc, *bgdesc);
                    }
                }
                else
#endif
                if(skip_punctured_rows)
                {
                    DEBUG_PRINT_FUNC_MAX_BLOCKS(
                        ldpc2_BG1_reg_box_plus_fp_tb_punctured_rows,
                        blkDim, SHMEM_SIZE);
                    s = launch_kernel_driver(
                        ldpc2_BG1_reg_box_plus_fp_tb_punctured_rows,
                        grdDim, blkDim, SHMEM_SIZE, strm,
                        decodeDesc, *bgdesc);
                }
                else
                {
                    DEBUG_PRINT_FUNC_MAX_BLOCKS(ldpc2_BG1_reg_box_plus_fp_tb, blkDim, SHMEM_SIZE);
                    s = LDPC_LAUNCH_TB_KERNEL(ldpc2_BG1_reg_box_plus_fp_tb, decodeDesc.config.flags,
                        grdDim, blkDim, SHMEM_SIZE, strm, decodeDesc, *bgdesc);
                }
            }
            break;
        case 2:
            {
                //------------------------------------------------------------------
                // Determine the dynamic amount of shared memory
                const uint32_t SHMEM_SIZE = shmem_size_with_et_context(shmem_llr_buffer_size(decodeDesc.config.num_parity_nodes + max_info_nodes<2>::value, // num shared memory nodes
                                                                  decodeDesc.config.Z,                                           // lifting size
                                                                  sizeof(__half)));                                              // element size

                //------------------------------------------------------------------
                // Retrieve the base graph descriptor
                const app_loc_t<2>::bg_desc_t* bgdesc = app_loc_t<2>::get_bg_desc(decodeDesc.config.Z);
                if(!bgdesc) break;

                //------------------------------------------------------------------
                // Launch the kernel
#if CUPHY_LDPC_SPLIT_DUMP_KERNELS
                if(0 != (decodeDesc.config.flags & CUPHY_LDPC_DECODE_DUMP_INTERM))
                {
                    // Dump requested: launch the ET-free dump twin.
                    DEBUG_PRINT_FUNC_MAX_BLOCKS(ldpc2_BG2_reg_box_plus_fp_tb_dumpApp, blkDim, SHMEM_SIZE);
                    s = launch_kernel_driver(ldpc2_BG2_reg_box_plus_fp_tb_dumpApp, grdDim, blkDim, SHMEM_SIZE, strm, decodeDesc, *bgdesc);
                }
                else
#endif
                {
                    DEBUG_PRINT_FUNC_MAX_BLOCKS(ldpc2_BG2_reg_box_plus_fp_tb, blkDim, SHMEM_SIZE);
                    s = LDPC_LAUNCH_TB_KERNEL(ldpc2_BG2_reg_box_plus_fp_tb, decodeDesc.config.flags,
                        grdDim, blkDim, SHMEM_SIZE, strm, decodeDesc, *bgdesc);
                }
            }
            break;
        default:
            break;
        }
    }
    return LDPC_DEBUG_SYNC(s);
}

////////////////////////////////////////////////////////////////////////
// reg_box_plus_fp::get_workspace_size()
std::pair<bool, size_t> reg_box_plus_fp::get_workspace_size(const ldpc::decoder&               dec,
                                                         const cuphyLDPCDecodeConfigDesc_t& config,
                                                         int                                num_cw)
{
    return std::pair<bool, size_t>(true, 0);
}

////////////////////////////////////////////////////////////////////////
// reg_box_plus_fp::can_decode_config()
bool reg_box_plus_fp::can_decode_config(const ldpc::decoder&               dec,
                                        const cuphyLDPCDecodeConfigDesc_t& config)
{
    if(0 == (config.flags & CUPHY_LDPC_DECODE_PUNCTURED_ROW_HOLE))
    {
        return true;
    }
    return (config.BG == 1) &&
           (config.Z == 384) &&
           (config.num_parity_nodes >= MIN_NUM_PARITY_BG1_PUNCTURED_ROWS) &&
           (config.num_parity_nodes <= MAX_NUM_PARITY_BG1_PUNCTURED_ROWS) &&
           (config.punctured_row_start >= MIN_PUNCTURED_ROW_START) &&
           (config.punctured_row_start <= MAX_PUNCTURED_ROW_START) &&
           (config.punctured_row_end == PUNCTURED_ROW_END);
}

////////////////////////////////////////////////////////////////////////
// reg_box_plus_fp::reg_box_plus_fp()
reg_box_plus_fp::reg_box_plus_fp(ldpc::decoder& desc)
{
    const uint32_t MAX_VAR_NODES_BG1 = ldpc2::max_variable_nodes<1>::value;
    const uint32_t MAX_VAR_NODES_BG2 = ldpc2::max_variable_nodes<2>::value;
    //------------------------------------------------------------------
    // Determine the maximum amount of shared memory that could be used
    // by a kernel
    const int MAX_BG1_SHMEM_SIZE = static_cast<int>(shmem_size_with_et_context(shmem_llr_buffer_size(MAX_VAR_NODES_BG1,           // num shared memory nodes
                                                                          CUPHY_LDPC_MAX_LIFTING_SIZE, // lifting size
                                                                          sizeof(__half))));           // element size
    const int MAX_BG2_SHMEM_SIZE = static_cast<int>(shmem_size_with_et_context(shmem_llr_buffer_size(MAX_VAR_NODES_BG2,           // num shared memory nodes
                                                                          CUPHY_LDPC_MAX_LIFTING_SIZE, // lifting size
                                                                          sizeof(__half))));           // element size

    //------------------------------------------------------------------
    // For each kernel, set the maximum dynamic shared memory size
    typedef std::pair<const void*, int> func_attr_t;
    std::array<func_attr_t, 5 + (CUPHY_LDPC_SPLIT_DUMP_KERNELS ? 3 : 0)> func_attrs =
    {
        func_attr_t((const void*)ldpc2_BG1_reg_box_plus_fp_tb_punctured_rows, MAX_BG1_SHMEM_SIZE),
        func_attr_t((const void*)ldpc2_BG1_reg_box_plus_fp_tb, MAX_BG1_SHMEM_SIZE),
        func_attr_t((const void*)ldpc2_BG1_reg_box_plus_fp_tb_core, MAX_BG1_SHMEM_SIZE),
        func_attr_t((const void*)ldpc2_BG2_reg_box_plus_fp_tb, MAX_BG2_SHMEM_SIZE),
        func_attr_t((const void*)ldpc2_BG2_reg_box_plus_fp_tb_core, MAX_BG2_SHMEM_SIZE)
#if CUPHY_LDPC_SPLIT_DUMP_KERNELS
       ,func_attr_t((const void*)ldpc2_BG1_reg_box_plus_fp_tb_dumpApp, MAX_BG1_SHMEM_SIZE)
       ,func_attr_t((const void*)ldpc2_BG1_reg_box_plus_fp_tb_punctured_rows_dumpApp, MAX_BG1_SHMEM_SIZE)
       ,func_attr_t((const void*)ldpc2_BG2_reg_box_plus_fp_tb_dumpApp, MAX_BG2_SHMEM_SIZE)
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
    //------------------------------------------------------------------
    DEBUG_PRINT_FUNC_ATTRIBUTES(ldpc2_BG1_reg_box_plus_fp_tb_punctured_rows);
    DEBUG_PRINT_FUNC_ATTRIBUTES(ldpc2_BG1_reg_box_plus_fp_tb);
    DEBUG_PRINT_FUNC_ATTRIBUTES(ldpc2_BG2_reg_box_plus_fp_tb);
}

////////////////////////////////////////////////////////////////////////
// reg_box_plus_fp::get_launch_config()
cuphyStatus_t reg_box_plus_fp::get_launch_config(const ldpc::decoder&           dec,
                                                 cuphyLDPCDecodeLaunchConfig_t& launchConfig)
{
    const bool skip_punctured_rows = 0 != (launchConfig.decode_desc.config.flags &
                                           CUPHY_LDPC_DECODE_PUNCTURED_ROW_HOLE);
    const int Z                = launchConfig.decode_desc.config.Z;
    const int BG               = launchConfig.decode_desc.config.BG;
    const int NUM_PARITY_NODES = launchConfig.decode_desc.config.num_parity_nodes;
    const int MAX_PARITY_NODES = (1 == BG)                  ?
                                 max_parity_nodes<1>::value :
                                 max_parity_nodes<2>::value;
    const int NUM_VAR_NODES    = ldpc::decoder::get_num_variable_nodes(BG,
                                                                       NUM_PARITY_NODES);
    if(skip_punctured_rows &&
       ((BG != 1) ||
        (Z != 384) ||
        (NUM_PARITY_NODES < MIN_NUM_PARITY_BG1_PUNCTURED_ROWS) ||
        (NUM_PARITY_NODES > MAX_NUM_PARITY_BG1_PUNCTURED_ROWS) ||
        (launchConfig.decode_desc.config.punctured_row_start < MIN_PUNCTURED_ROW_START) ||
        (launchConfig.decode_desc.config.punctured_row_start > MAX_PUNCTURED_ROW_START) ||
        (launchConfig.decode_desc.config.punctured_row_end != PUNCTURED_ROW_END)))
    {
        return CUPHY_STATUS_UNSUPPORTED_CONFIG;
    }
    //------------------------------------------------------------------
    // Validate input arguments
    if((Z < 2)                              ||
       (Z > CUPHY_LDPC_MAX_LIFTING_SIZE)    ||
       (NUM_PARITY_NODES < 4)               ||
       (NUM_PARITY_NODES > MAX_PARITY_NODES))
    {
        return CUPHY_STATUS_UNSUPPORTED_CONFIG;
    }

    //------------------------------------------------------------------
    // Set up launch geometry and the kernel function (driver)
    #if CUDART_VERSION >= 11000
    launchConfig.kernel_node_params_driver.blockDimX = Z;
    launchConfig.kernel_node_params_driver.blockDimY = 1;
    launchConfig.kernel_node_params_driver.blockDimZ = 1;

    launchConfig.kernel_node_params_driver.gridDimX = ldpc::decoder::get_total_num_codewords(launchConfig.decode_desc);
    launchConfig.kernel_node_params_driver.gridDimY = 1;
    launchConfig.kernel_node_params_driver.gridDimZ = 1;

    launchConfig.kernel_node_params_driver.extra          = nullptr;
    launchConfig.kernel_node_params_driver.kernelParams   = launchConfig.kernel_args;
    launchConfig.kernel_node_params_driver.sharedMemBytes = shmem_size_with_et_context(shmem_llr_buffer_size(NUM_VAR_NODES,   // num shared memory nodes
                                                                                  Z,               // lifting size
                                                                                  sizeof(__half))); // element size

    cudaFunction_t deviceFunction;
    launchConfig.kernel_node_params_driver.sharedMemBytes =
        shmem_size_for_selected_kernel(
            launchConfig.kernel_node_params_driver.sharedMemBytes,
            launchConfig.decode_desc.config.flags);
    MemtraceDisableScope md;
    cudaError_t e;
    if(skip_punctured_rows)
    {
        e = cudaGetFuncBySymbol(&deviceFunction, (void*)ldpc2_BG1_reg_box_plus_fp_tb_punctured_rows);
    }
    else
    {
        e = (BG == 1) ? LDPC_GET_TB_KERNEL_FUNCTION(deviceFunction, ldpc2_BG1_reg_box_plus_fp_tb, launchConfig.decode_desc.config.flags) :
                        LDPC_GET_TB_KERNEL_FUNCTION(deviceFunction, ldpc2_BG2_reg_box_plus_fp_tb, launchConfig.decode_desc.config.flags);
    }
#if CUPHY_LDPC_SPLIT_DUMP_KERNELS
    // Dump requested: preserve the selected row schedule in the dump twin.
    if(cudaSuccess == e && 0 != (launchConfig.decode_desc.config.flags & CUPHY_LDPC_DECODE_DUMP_INTERM))
    {
        if(skip_punctured_rows)
        {
            e = cudaGetFuncBySymbol(
                &deviceFunction,
                (void*)ldpc2_BG1_reg_box_plus_fp_tb_punctured_rows_dumpApp);
        }
        else
        {
            e = (BG == 1) ? cudaGetFuncBySymbol(&deviceFunction, (void*)ldpc2_BG1_reg_box_plus_fp_tb_dumpApp)
                          : cudaGetFuncBySymbol(&deviceFunction, (void*)ldpc2_BG2_reg_box_plus_fp_tb_dumpApp);
        }
    }
#endif
    if (e != cudaSuccess)
    {
        return CUPHY_STATUS_INTERNAL_ERROR;
    }
    launchConfig.kernel_node_params_driver.func = static_cast<CUfunction>(deviceFunction);
    #endif
    //------------------------------------------------------------------
    // Set kernel arguments:
    // arg 0: decode descriptor
    launchConfig.kernel_args[0] = &launchConfig.decode_desc;
    // arg 1: base graph descriptor
    if(1 == BG)
    {
        const app_loc_t<1>::bg_desc_t* bgdesc = app_loc_t<1>::get_bg_desc(Z);
        launchConfig.kernel_args[1] = const_cast<void*>(reinterpret_cast<const void*>(bgdesc));
    }
    else
    {
        const app_loc_t<2>::bg_desc_t* bgdesc = app_loc_t<2>::get_bg_desc(Z);
        launchConfig.kernel_args[1] = const_cast<void*>(reinterpret_cast<const void*>(bgdesc));
    }
    return CUPHY_STATUS_SUCCESS;
}

} // namespace ldpc2
