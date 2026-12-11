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

#if !defined(LDPC2_DESC_CUH_INCLUDED_)
#define LDPC2_DESC_CUH_INCLUDED_

// Functions and kernels supporting an LDPC decoder that uses a descriptor
// structure to provide base graph information. (Other kernels may embed
// base graph info directly into instructions as immediates, resulting in
// a separate kernel for each LDPC configuration.)

#if defined(__CUDACC__)
#include "ldpc2_sign_split.cuh"
#include "nrLDPC_templates.cuh"
#include "ldpc2_llr_loader.cuh"
#include "ldpc2_dec_output.cuh"
#else
#include "cuphy.h"
#endif

////////////////////////////////////////////////////////////////////////
// prepare_ldpc_tb_group_index()
//
// Build the host-side CTA index for algorithms 103/201/211/212, used by their
// TB launch paths and the CB node builder (one descriptor TB per buffer span).
// Requires soft output disabled: llr_output[].stride_elements is repurposed
// as the first CTA belonging to the TB, and num_codewords as its exclusive end.
// Each TB starts on a CTA boundary and uses ceil(num_codewords / cw_per_cta)
// CTAs, so the last CTA may be partly idle. cw_per_cta = 2 gives the pair form.
inline void prepare_ldpc_tb_group_index(cuphyLDPCDecodeDesc_t& decode_desc, int cw_per_cta)
{
    int32_t block_begin = 0;
    for(int i = 0; i < CUPHY_LDPC_DECODE_DESC_MAX_TB; ++i)
    {
        const int32_t num_codewords = (i < decode_desc.num_tbs)
                                          ? decode_desc.llr_input[i].num_codewords
                                          : 0;
        decode_desc.llr_output[i].stride_elements = block_begin;
        block_begin += (num_codewords + cw_per_cta - 1) / cw_per_cta;
        decode_desc.llr_output[i].num_codewords = block_begin;
    }
}

inline void prepare_ldpc_tb_pair_index(cuphyLDPCDecodeDesc_t& decode_desc)
{
    prepare_ldpc_tb_group_index(decode_desc, 2);
}

#if defined(__CUDACC__)
////////////////////////////////////////////////////////////////////////
// Base graph descriptor LDPC decoder kernels
// These kernels use a base graph descriptor, passed as a kernel
// argument, to determine APP addresses. (Alternative approaches are
// to use a constant memory buffer, or to embed the base graph data
// in instruction immediates, with a different kernel for each base
// graph configuration.)
//
//namespace ldpc2
//{
//
////////////////////////////////////////////////////////////////////////
// ldpc2_bg_desc_kernel()
// Kernel for LDPC decoding, using a "base graph descriptor" kernel
// argument to perform APP address calculations.
// Template parameters:
// T:               Data type (__half)
// BG:              Base graph (1 or 2)
// TLoader:         LLR variable loader
// TSched:          Scheduler class
// THREADS_PER_CTA: Number of threads per CTA (used for launch bounds only)
// BLOCKS_PER_SM:   Number of blocks per SM (used for launch bounds only)
////////////////////////////////////////////////////////////////////////
// ldpc2_bg_desc_device_func()
// Device function for LDPC decoding, using a "base graph descriptor"
// argument to perform APP address calculations.
// Template parameters:
// T:               Data type (__half)
// BG:              Base graph (1 or 2)
// TLoader:         LLR variable loader
// TSched:          Scheduler class
// THREADS_PER_CTA: Number of threads per CTA (used for launch bounds only)
// BLOCKS_PER_SM:   Number of blocks per SM (used for launch bounds only)
////////////////////////////////////////////////////////////////////////
// ldpc2_desc_tb_device_func()
// Device function for performing LDPC decode using the "transport
// block" interface, and a base graph descriptor argument.
// Template parameters:
// T:               Data type (__half)
// BG:              Base graph (1 or 2)
// TLoader:         LLR variable loader
// TSched:          Scheduler class
// THREADS_PER_CTA: Number of threads per CTA (used for launch bounds only)
// BLOCKS_PER_SM:   Number of blocks per SM (used for launch bounds only)
//template <typename             T,
//          int                  BG,
//          class                TLoader,
//          class                TSched,
//          template <int> class BGDesc>
//__forceinline__ __device__
//void ldpc2_desc_tb_device_func(const cuphyLDPCDecodeDesc_t& decodeDesc, const BGDesc<BG>& bgdesc)
//{
//    //------------------------------------------------------------------
//    // LLR loader (used to load input from global to shared memory)
//    typedef TLoader                           llr_loader_t;
//    typedef typename llr_loader_t::app_buf_t  app_buf_t;
//    typedef ldpc_dec_output_params<app_buf_t> output_params_t;
//    //------------------------------------------------------------------
//    // Shared memory
//    extern __shared__ char smem[];
//    app_buf_t*             app_smem   = reinterpret_cast<app_buf_t*>(smem);
//    //------------------------------------------------------------------
//    // Load LLR data from global to shared memory
//    llr_loader_t::load_sync(smem, decodeDesc);
//    //------------------------------------------------------------------
//    TSched sched(decodeDesc.config, bgdesc);
//    for(int iter = 0; iter < decodeDesc.config.max_iterations; ++iter)
//    {
//        sched.do_iteration();
//    }
//    //------------------------------------------------------------------
//    // Write output based on APP values
//    ldpc_dec_output_variable(output_params_t(decodeDesc), app_smem);
//}

////////////////////////////////////////////////////////////////////////
// ldpc2_desc_tb_kernel()
// CUDA kernel for performing LDPC decode using the "transport block"
// interface, and a base graph descriptor kernel argument.
// Template parameters:
// T:               Data type (__half)
// BG:              Base graph (1 or 2)
// TLoader:         LLR variable loader
// TSched:          Scheduler class
// THREADS_PER_CTA: Number of threads per CTA (used for launch bounds only)
// BLOCKS_PER_SM:   Number of blocks per SM (used for launch bounds only)
//template <typename             T,
//          int                  BG,
//          class                TLoader,
//          class                TSched,
//          template <int> class BGDesc,
//          int                  THREADS_PER_CTA,
//          int                  BLOCKS_PER_SM>
//__global__ __launch_bounds__(THREADS_PER_CTA, BLOCKS_PER_SM)
//void ldpc2_desc_tb_kernel(cuphyLDPCDecodeDesc_t decodeDesc, BGDesc<BG> bgdesc)
//{
//    //------------------------------------------------------------------
//    // LLR loader (used to load input from global to shared memory)
//    typedef TLoader                           llr_loader_t;
//    typedef typename llr_loader_t::app_buf_t  app_buf_t;
//    typedef ldpc_dec_output_params<app_buf_t> output_params_t;
//    //------------------------------------------------------------------
//    // Shared memory
//    extern __shared__ char smem[];
//    app_buf_t*             app_smem   = reinterpret_cast<app_buf_t*>(smem);
//    //------------------------------------------------------------------
//    // Load LLR data from global to shared memory
//    llr_loader_t::load_sync(smem, decodeDesc);
//    //------------------------------------------------------------------
//    TSched sched(decodeDesc.config, bgdesc);
//    for(int iter = 0; iter < decodeDesc.config.max_iterations; ++iter)
//    {
//        sched.do_iteration();
//    }
//    //------------------------------------------------------------------
//    // Write output based on APP values
//    ldpc_dec_output_variable(output_params_t(decodeDesc), app_smem);
//}

////////////////////////////////////////////////////////////////////////
// launch_reg_bg_desc_kernel_dynamic()
// Kernel launch wrapper function for the LDPC decoder kernel using:
// a.) register storage for cC2V data
// b.) base graph descriptor kernel argument (to allow handling multiple
//     lifting sizes with the same kernel)
// c.) "dynamic" row schedule, i.e. the number of parity check rows is
//     unknown at compile time. The kernel checks the input parameters
//     for the number of parity check rows at the end of each row.
//template <typename             T,
//          int                  BG,
//          class                TC2V,
//          template <int> class BGDesc,
//          class                TAPPLoc,
//          int                  MIN_PARITY_ROWS,
//          int                  MAX_PARITY_ROWS,
//          int                  THREADS_PER_CTA,
//          int                  BLOCKS_PER_SM>
//cuphyStatus_t launch_reg_bg_desc_tb_kernel_dynamic(ldpc::decoder&               dec,
//                                                   const cuphyLDPCDecodeDesc_t& dec_desc,
//                                                   const BGDesc<BG>&            bg_desc,
//                                                   const dim3&                  grdDim,
//                                                   const dim3&                  blkDim,
//                                                   cudaStream_t                 strm)
//{
//    // C2V message cache (register memory here)
//    // Maximum size for worst-case (lowest code rate) scenario
//    //typedef c2v_cache_register<BG, max_parity_nodes<BG>::value, TC2V> c2v_cache_t;
//    typedef c2v_cache_register<BG, MAX_PARITY_ROWS, TC2V, cuphyLDPCDecodeConfigDesc_t> c2v_cache_t;
//
//    //------------------------------------------------------------------
//    // APP "location" manager - calculates location of APP values for
//    // threads based on base graph shift values
//    //typedef TAPPLoc<T, BG, Z> app_loc_t;
//    //typedef app_loc_address_fp_desc<T, BG> app_loc_t;
//    typedef TAPPLoc app_loc_t;
//    
//    //------------------------------------------------------------------
//    // "Dynamic" schedule, with the number of parity rows not known until
//    // runtime.
//    typedef ldpc_schedule_dynamic_desc<BG,
//                                       app_loc_t,
//                                       c2v_cache_t,
//                                       cuphyLDPCDecodeConfigDesc_t,
//                                       BGDesc,
//                                       MIN_PARITY_ROWS,
//                                       MAX_PARITY_ROWS> sched_t;
//    
//    //------------------------------------------------------------------
//    // LLR loader, used to load LLR data from global to shared memory
//    //typedef llr_loader_variable_batch_fixed_cta<T, THREADS_PER_CTA, 4> llr_loader_t;
//    typedef llr_loader_variable_batch<T, 4, llr_op_clamp> llr_loader_t;
//
//    //------------------------------------------------------------------
//    // Determine the dynamic amount of shared memory
//    const uint32_t SHMEM_SIZE = shmem_llr_buffer_size(dec_desc.config.num_parity_nodes + max_info_nodes<BG>::value, // num shared memory nodes
//                                                      dec_desc.config.Z,                                            // lifting size
//                                                      sizeof(T));                                                   // element size
//    cudaError_t e = cudaFuncSetAttribute(ldpc2_desc_tb_kernel<T, BG, llr_loader_t, sched_t, BGDesc, THREADS_PER_CTA, BLOCKS_PER_SM>,
//                                         cudaFuncAttributeMaxDynamicSharedMemorySize,
//                                         SHMEM_SIZE);
//    if(cudaSuccess != e)
//    {
//        return CUPHY_STATUS_INTERNAL_ERROR;
//    }
//    //------------------------------------------------------------------
//    DEBUG_PRINT_FUNC_ATTRIBUTES((ldpc2_desc_tb_kernel<T, BG, llr_loader_t, sched_t, BGDesc, THREADS_PER_CTA, BLOCKS_PER_SM>));
//    DEBUG_PRINT_FUNC_MAX_BLOCKS((ldpc2_desc_tb_kernel<T, BG, llr_loader_t, sched_t, BGDesc, THREADS_PER_CTA, BLOCKS_PER_SM>), blkDim, SHMEM_SIZE);
//    ldpc2_desc_tb_kernel<T,               // LLR data type
//                         BG,              // base graph
//                         llr_loader_t,    // LLR loader type
//                         sched_t,         // row scheduler
//                         BGDesc,          // base graph descriptor
//                         THREADS_PER_CTA, // threads per block
//                         BLOCKS_PER_SM>   // launch bounds
//                         <<<grdDim, blkDim, SHMEM_SIZE, strm>>>(dec_desc, bg_desc);
//    return CUPHY_STATUS_SUCCESS;
//}

////////////////////////////////////////////////////////////////////////
// launch_reg_bg_desc_tb_kernel_dynamic()
// Kernel launch wrapper function for the LDPC decoder kernel using:
// a.) register storage for cC2V data
// b.) base graph descriptor kernel argument (to allow handling multiple
//     lifting sizes with the same kernel)
// c.) "dynamic" row schedule, i.e. the number of parity check rows is
//     unknown at compile time. The kernel checks the input parameters
//     for the number of parity check rows at the end of each row.
// 3.) convert from the source LLR type to a different APP buffer type
//template <typename             T,
//          int                  BG,
//          class                TC2V,
//          template <int> class BGDesc,
//          class                TAPPLoc,
//          int                  MIN_PARITY_ROWS,
//          int                  MAX_PARITY_ROWS,
//          int                  THREADS_PER_CTA,
//          int                  BLOCKS_PER_SM>
//cuphyStatus_t launch_reg_bg_desc_tb_kernel_dynamic_convert(ldpc::decoder&               dec,
//                                                           const cuphyLDPCDecodeDesc_t& dec_desc,
//                                                           const BGDesc<BG>&            bg_desc,
//                                                           const dim3&                  grdDim,
//                                                           const dim3&                  blkDim,
//                                                           cudaStream_t                 strm)
//{
//    // C2V message cache (register memory here)
//    // Maximum size for worst-case (lowest code rate) scenario
//    //typedef c2v_cache_register<BG, max_parity_nodes<BG>::value, TC2V> c2v_cache_t;
//    typedef c2v_cache_register<BG, MAX_PARITY_ROWS, TC2V, cuphyLDPCDecodeConfigDesc_t> c2v_cache_t;
//
//    //------------------------------------------------------------------
//    // APP "location" manager - calculates location of APP values for
//    // threads based on base graph shift values
//    //typedef TAPPLoc<T, BG, Z> app_loc_t;
//    //typedef app_loc_address_fp_desc<T, BG> app_loc_t;
//    typedef TAPPLoc app_loc_t;
//    
//    //------------------------------------------------------------------
//    // "Dynamic" schedule, with the number of parity rows not known until
//    // runtime.
//    typedef ldpc_schedule_dynamic_desc<BG,
//                                       app_loc_t,
//                                       c2v_cache_t,
//                                       cuphyLDPCDecodeConfigDesc_t,
//                                       BGDesc,
//                                       MIN_PARITY_ROWS,
//                                       MAX_PARITY_ROWS> sched_t;
//    
//    //------------------------------------------------------------------
//    // LLR loader, used to load LLR data from global to shared memory
//    //typedef llr_loader_variable_batch_fixed_cta<T, THREADS_PER_CTA, 4> llr_loader_t;
//    typedef llr_loader_variable_batch_convert<T, 4, llr_op_clamp> llr_loader_t;
//    typedef typename llr_loader_t::app_buf_t                      app_buf_t;
//    
//    //------------------------------------------------------------------
//    // Determine the dynamic amount of shared memory
//    const uint32_t SHMEM_SIZE = shmem_llr_buffer_size(dec_desc.config.num_parity_nodes + max_info_nodes<BG>::value, // num shared memory nodes
//                                                      dec_desc.config.Z,                                            // lifting size
//                                                      sizeof(app_buf_t));                                           // element size
//    cudaError_t e = cudaFuncSetAttribute(ldpc2_desc_tb_kernel<T, BG, llr_loader_t, sched_t, BGDesc, THREADS_PER_CTA, BLOCKS_PER_SM>,
//                                         cudaFuncAttributeMaxDynamicSharedMemorySize,
//                                         SHMEM_SIZE);
//    if(cudaSuccess != e)
//    {
//        return CUPHY_STATUS_INTERNAL_ERROR;
//    }
//    //------------------------------------------------------------------
//    DEBUG_PRINT_FUNC_ATTRIBUTES((ldpc2_desc_tb_kernel<T, BG, llr_loader_t, sched_t, BGDesc, THREADS_PER_CTA, BLOCKS_PER_SM>));
//    DEBUG_PRINT_FUNC_MAX_BLOCKS((ldpc2_desc_tb_kernel<T, BG, llr_loader_t, sched_t, BGDesc, THREADS_PER_CTA, BLOCKS_PER_SM>), blkDim, SHMEM_SIZE);
//    ldpc2_desc_tb_kernel<T,               // LLR data type
//                         BG,              // base graph
//                         llr_loader_t,    // LLR loader type
//                         sched_t,         // row scheduler
//                         BGDesc,          // base graph descriptor
//                         THREADS_PER_CTA, // threads per block
//                         BLOCKS_PER_SM>   // launch bounds
//                         <<<grdDim, blkDim, SHMEM_SIZE, strm>>>(dec_desc, bg_desc);
//    return CUPHY_STATUS_SUCCESS;
//}
//
//
//} // namespace ldpc2

#endif // defined(__CUDACC__)
#endif // !defined(LDPC2_DESC_CUH_INCLUDED_)
