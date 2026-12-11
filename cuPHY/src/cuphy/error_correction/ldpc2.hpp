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

#if !defined(LDPC_2_HPP_INCLUDED_)
#define LDPC_2_HPP_INCLUDED_

#include <cuda.h>
#include "cuphy_internal.h"
#include "kernel_launch.hpp"
#include "memtrace.h"
#include "ldpc.hpp"
#include "ldpc2_et_context.cuh"
#include "nrLDPC_templates.cuh"

////////////////////////////////////////////////////////////////////////
// Functions specific to the "LDPC2" family of implementations
namespace ldpc2
{

using cuphy_utils::launch_kernel_driver;

////////////////////////////////////////////////////////////////////////
// debug_sync()
// CUPHY_DEBUG builds only: waits for the kernel launched by decode_tb() and
// reports a fault. Use through LDPC_DEBUG_SYNC().
#if CUPHY_DEBUG
[[nodiscard]] inline cuphyStatus_t debug_sync(cuphyStatus_t s, const char* file, int line)
{
    if(CUPHY_STATUS_SUCCESS != s)
    {
        return s;
    }
    const CUresult r = cuCtxSynchronize();
    if(CUDA_SUCCESS != r)
    {
        const char* msg = nullptr;
        cuGetErrorString(r, &msg);
        DEBUG_PRINTF("CUDA STATUS (%s:%i): %s\n", file, line, msg ? msg : "unknown error");
        return CUPHY_STATUS_INTERNAL_ERROR;
    }
    return s;
}
#define LDPC_DEBUG_SYNC(STATUS) ldpc2::debug_sync((STATUS), __FILE__, __LINE__)
#else
#define LDPC_DEBUG_SYNC(STATUS) (STATUS)
#endif

union word_t
{
    float                 f32;
    uint32_t              u32;
    int32_t               i32;
    __half_raw            f16;
    __half2_raw           f16x2;
    ushort2               u16x2;
    short2                i16x2;
    __nv_fp8x4_e5m2       fp8x4_e5m2;
    __nv_fp8x4_e4m3       fp8x4_e4m3;
};

template <typename T> __device__ T& word_t_as(word_t& w);

template <> inline __device__ float&           word_t_as<float>          (word_t& w) { return w.f32; }
template <> inline __device__ uint32_t&        word_t_as<uint32_t>       (word_t& w) { return w.u32; }
template <> inline __device__ int32_t&         word_t_as<int32_t>        (word_t& w) { return w.i32; }
template <> inline __device__ __half_raw&      word_t_as<__half_raw>     (word_t& w) { return w.f16; }
template <> inline __device__ __half2_raw&     word_t_as<__half2_raw>    (word_t& w) { return w.f16x2; }
template <> inline __device__ ushort2&         word_t_as<ushort2>        (word_t& w) { return w.u16x2; }
template <> inline __device__ short2&          word_t_as<short2>         (word_t& w) { return w.i16x2; }
template <> inline __device__ __nv_fp8x4_e5m2& word_t_as<__nv_fp8x4_e5m2>(word_t& w) { return w.fp8x4_e5m2; }
template <> inline __device__ __nv_fp8x4_e4m3& word_t_as<__nv_fp8x4_e4m3>(word_t& w) { return w.fp8x4_e4m3; }

template <typename T> __device__ const T& word_t_as(const word_t& w);

template <> inline __device__ const float&           word_t_as<float>          (const word_t& w) { return w.f32; }
template <> inline __device__ const uint32_t&        word_t_as<uint32_t>       (const word_t& w) { return w.u32; }
template <> inline __device__ const int32_t&         word_t_as<int32_t>        (const word_t& w) { return w.i32; }
template <> inline __device__ const __half_raw&      word_t_as<__half_raw>     (const word_t& w) { return w.f16; }
template <> inline __device__ const __half2_raw&     word_t_as<__half2_raw>    (const word_t& w) { return w.f16x2; }
template <> inline __device__ const ushort2&         word_t_as<ushort2>        (const word_t& w) { return w.u16x2; }
template <> inline __device__ const short2&          word_t_as<short2>         (const word_t& w) { return w.i16x2; }
template <> inline __device__ const __nv_fp8x4_e5m2& word_t_as<__nv_fp8x4_e5m2>(const word_t& w) { return w.fp8x4_e5m2; }
template <> inline __device__ const __nv_fp8x4_e4m3& word_t_as<__nv_fp8x4_e4m3>(const word_t& w) { return w.fp8x4_e4m3; }

////////////////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////////////////
// shmem_llr_buffer_size()
// Returns the size required to store LLR/APP values in shared memory only.
// For total shared memory including early-termination context, use
// shmem_size_with_et_context(shmem_llr_buffer_size(...)) or add the ET
// context to your kernel's base size (e.g. LLR+C2V) via shmem_size_with_et_context().
CUDA_BOTH_INLINE
uint32_t shmem_llr_buffer_size(uint32_t vnodes, uint32_t Z, uint32_t elem_size)
{
    return vnodes * Z * elem_size;
}

////////////////////////////////////////////////////////////////////////
// shmem_size_with_et_context()
// Given a base shared memory size (e.g. LLR buffer only, or LLR+C2V),
// returns the total size including the early-termination context when
template <typename EtContextT = ldpc_et_context_t>
CUDA_BOTH_INLINE
uint32_t shmem_size_with_et_context(uint32_t base_size)
{
    base_size = round_up_to_next(base_size,
        static_cast<uint32_t>(alignof(EtContextT)));
    base_size += sizeof(EtContextT);
    return base_size;
}

constexpr uint32_t LDPC_ACCESSORY_FEATURE_FLAGS =
    CUPHY_LDPC_DECODE_EARLY_TERM |
    CUPHY_LDPC_DECODE_WRITE_SOFT_OUTPUTS |
    CUPHY_LDPC_DECODE_WRITE_ITER_COUNT |
    CUPHY_LDPC_DECODE_ET_LATENCY_DEBUG |
    CUPHY_LDPC_DECODE_PUNCTURED_ROW_HOLE;

////////////////////////////////////////////////////////////////////////
// use_accessory_kernel()
// Selects the full TB kernel whenever an accessory is requested. The force
// flag selects that kernel without enabling an accessory, for A/B timing.
[[nodiscard]] CUDA_BOTH_INLINE
bool use_accessory_kernel(uint32_t flags)
{
    return 0 != (flags &
        (LDPC_ACCESSORY_FEATURE_FLAGS | CUPHY_LDPC_DECODE_FORCE_ET_KERNEL));
}

template <bool ENABLE_ACCESSORY_FEATURES>
[[nodiscard]] CUDA_BOTH_INLINE
bool accessory_flag_enabled(uint32_t flags, uint32_t flag)
{
    return ENABLE_ACCESSORY_FEATURES && (0 != (flags & flag));
}

template <typename EtContextT = ldpc_et_context_t>
[[nodiscard]] CUDA_BOTH_INLINE
uint32_t shmem_size_for_accessory_kernel(uint32_t base_size, uint32_t flags)
{
    return use_accessory_kernel(flags) ?
        shmem_size_with_et_context<EtContextT>(base_size) : base_size;
}

// TB launch paths already calculate a size that includes the ET context.
// The lean kernel needs only the aligned base region preceding that context.
template <typename EtContextT = ldpc_et_context_t>
[[nodiscard]] CUDA_BOTH_INLINE
uint32_t shmem_size_for_selected_kernel(uint32_t size_with_et_context, uint32_t flags)
{
    return use_accessory_kernel(flags) ?
        size_with_et_context : size_with_et_context - sizeof(EtContextT);
}

// Both macros evaluate to the cuphyStatus_t of the launch.
#define LDPC_LAUNCH_TB_KERNEL(KERNEL, FLAGS, GRID, BLOCK, SHMEM, STREAM, ...)  \
    ldpc2::launch_kernel_driver(                                               \
        ldpc2::use_accessory_kernel(FLAGS) ? KERNEL : KERNEL##_core, \
        GRID, BLOCK, ldpc2::shmem_size_for_selected_kernel(SHMEM, FLAGS),      \
        STREAM, __VA_ARGS__)

#define LDPC_LAUNCH_TB_KERNEL_X2(KERNEL, FLAGS, GRID, BLOCK, SHMEM, STREAM, ...) \
    ldpc2::launch_kernel_driver(                                                 \
        ldpc2::use_accessory_kernel(FLAGS) ? KERNEL : KERNEL##_core,   \
        GRID, BLOCK,                                                             \
        ldpc2::shmem_size_for_selected_kernel<ldpc_et_context_x2_t>(SHMEM, FLAGS), \
        STREAM, __VA_ARGS__)

#define LDPC_TB_KERNEL_SYMBOL(KERNEL, FLAGS)                                   \
    (ldpc2::use_accessory_kernel(FLAGS) ?                                      \
        reinterpret_cast<const void*>(KERNEL) :                               \
        reinterpret_cast<const void*>(KERNEL##_core))

#define LDPC_GET_TB_KERNEL_FUNCTION(FUNCTION, KERNEL, FLAGS)                   \
    cudaGetFuncBySymbol(&(FUNCTION), LDPC_TB_KERNEL_SYMBOL(KERNEL, FLAGS))

////////////////////////////////////////////////////////////////////////
// shmem_size_with_experimental_et_context()
// Same, for decoders whose ET path is compiled only under
// CUPHY_EXPERIMENTAL_LDPC_ET: reserve the context only when that path
// actually exists in the binary.
//
// Decoders that ship an accessory twin must NOT use this. Their ET path is
// compiled unconditionally and selected at runtime by flags, so they size
// through shmem_size_for_accessory_kernel() / shmem_size_for_selected_kernel().
[[nodiscard]] CUDA_BOTH_INLINE
uint32_t shmem_size_with_experimental_et_context(uint32_t base_size)
{
#ifdef CUPHY_EXPERIMENTAL_LDPC_ET
    return shmem_size_with_et_context(base_size);
#else
    return base_size;
#endif
}

////////////////////////////////////////////////////////////////////////
// get_llr_buffer_size_from_parity_nodes()
// Returns the size required to store LLR/APP values in shared memory
template <int BG, typename T>
CUDA_BOTH_INLINE
uint32_t get_llr_buffer_size_from_parity_nodes(uint32_t pnodes, uint32_t Z)
{
    return (max_info_nodes<BG>::value + pnodes) * Z * sizeof(T);
}

template <typename T>
CUDA_BOTH_INLINE
uint32_t get_llr_buffer_size_from_parity_nodes(int BG,
                                               int num_parity_nodes,
                                               int Z)
{
    int info_nodes = (1 == BG) ? max_info_nodes<1>::value : max_info_nodes<2>::value;
    return (info_nodes + num_parity_nodes) * Z * sizeof(T);
}


template <int BG, typename T>
CUDA_BOTH_INLINE
uint32_t get_llr_buffer_size(const cuphyLDPCDecodeConfigDesc_t& cfg)
{
    return (max_info_nodes<BG>::value + cfg.num_parity_nodes) * cfg.Z * sizeof(T);
}


template <typename T>
CUDA_BOTH_INLINE
uint32_t get_llr_buffer_size(const cuphyLDPCDecodeConfigDesc_t& cfg)
{
    int info_nodes = (1 == cfg.BG) ? max_info_nodes<1>::value : max_info_nodes<2>::value;
    return (info_nodes + cfg.num_parity_nodes) * cfg.Z * sizeof(T);
}

////////////////////////////////////////////////////////////////////////
// shmem_llr_buffer_size_padded()
// Returns the size required to store LLR/APP values in shared memory,
// including end padding that may be required by the shared memory
// storage type used by the loader. (For example, if the loader loads
// a uint4 from global memory and stores that to shared memory, we need
// to round up the shared memory so that the end uint4 store targets a
// valid shared memory address.) Note, however, that shared memory is
// allocated in increments of the shared memory unit allocation size,
// which according to the CUDA Occupancy Calculator, is 256. Therefore,
// rounding up as this function does may not be necessary.
template <typename T, typename TStore>
inline
uint32_t shmem_llr_buffer_size_padded(uint32_t vnodes, uint32_t Z)
{
    return round_up_to_next(vnodes * Z * sizeof(T), sizeof(TStore));
}

////////////////////////////////////////////////////////////////////////
// get_device_max_shmem_per_block_option()
// Returns the maximum shared memory per block (optin) values as would
// be returned via a query of the CUDA device properties. Returns -1
// on error.
int32_t get_device_max_shmem_per_block_optin();

} // namespace ldpc2

#endif // !defined(LDPC_2_HPP_INCLUDED_)
