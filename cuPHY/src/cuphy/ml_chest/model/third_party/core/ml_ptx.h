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

#ifndef CUPHY_ML_CHEST_MODEL_CORE_ML_PTX_H
#define CUPHY_ML_CHEST_MODEL_CORE_ML_PTX_H

#include <cuda_fp16.h>
#include <type_traits>

namespace mlbased_core {
namespace detail {
// CUDA half wrappers have a fixed bit representation but inconsistent host type traits.
template <typename T>
inline constexpr bool is_bitcopyable_v = std::is_trivially_copyable_v<std::remove_cv_t<T>>
    || std::is_same_v<std::remove_cv_t<T>, half> || std::is_same_v<std::remove_cv_t<T>, half2>;

// Value bit copy (std::bit_cast semantics, no aliasing, no memory round trip). half / half2 go through
// their trivially copyable __half_raw / __half2_raw views, so every type takes __builtin_bit_cast.
template <typename T>
__host__ __device__ __forceinline__ auto bit_image(const T& value) noexcept
{
    if constexpr (std::is_same_v<T, half>) {
        return static_cast<__half_raw>(value);
    } else if constexpr (std::is_same_v<T, half2>) {
        return static_cast<__half2_raw>(value);
    } else {
        return value;
    }
}

template <typename To, typename From>
__host__ __device__ __forceinline__ std::remove_cv_t<To> bit_copy(const From& value) noexcept
{
    using Result = std::remove_cv_t<To>;
    static_assert(sizeof(Result) == sizeof(From), "bit_copy requires equal-sized types");
    static_assert(is_bitcopyable_v<Result> && is_bitcopyable_v<From>);
    const auto image = bit_image(static_cast<const std::remove_cv_t<From>&>(value));
    if constexpr (std::is_same_v<Result, half>) {
        return Result(__builtin_bit_cast(__half_raw, image));
    } else if constexpr (std::is_same_v<Result, half2>) {
        return Result(__builtin_bit_cast(__half2_raw, image));
    } else {
        return __builtin_bit_cast(Result, image);
    }
}
} // namespace detail

enum class CacheRd {
    // Cache at all coherent levels.
    CA,
    // Cache at global/L2 level only, bypassing L1.
    CG,
    // Streaming load; prefer evict-first cache treatment.
    CS,
    // Last-use load; prefer evict-first treatment after this access.
    LU,
    // Volatile load; refetch from memory and avoid stale cached data.
    CV
};

// Shared-memory fragment loads of the core views (MMAMatrix::load_from_shared, ParamSharedView / MMAAlignedView load_from):
//   Ordered (default): asm volatile ld.shared.v4 with a "memory" clobber, re-reading %laneid (volatile) per tile: kept in program
//                      order against every other memory access and volatile asm;
//   Relaxed:           a plain 16 B C++ load at the lane's (pure, CSE-able) %laneid slot: scheduled like any shared load (hoisted /
//                      interleaved by the compiler); ordering against producers / consumers comes from the surrounding barrier /
//                      mbarrier asm (memory clobbers), exactly as for a hand-written uint4 fragment load.
enum class SharedRd { Ordered, Relaxed };

enum class CacheWr {
    // Write back through all coherent levels.
    WB,
    // Cache at global/L2 level only, bypassing L1.
    CG,
    // Streaming store; prefer evict-first cache treatment.
    CS,
    // Write through to system memory.
    WT
};

#if !defined(__CUDACC__)
    // Host-side C++ TUs may parse device template bodies from layer headers.
    // Provide a no-op declaration so non-CUDA builds can type-check those paths.
    inline void ifence() {}
#endif

#if defined(__CUDACC__)

    template <typename To, typename From>
    __forceinline__ __device__ std::remove_cv_t<To> ml_bitcast(const From& value) noexcept
    {
        return detail::bit_copy<To>(value);
    }


    __forceinline__ __device__ void ifence()
    {
        asm volatile (".pragma \"next knob FenceInterference\";\n" : : : "memory");
    }

    // Using inline PTX as using tiled group to get lane ID fails in Optix
    __forceinline__ __device__ uint32_t _lane_id() {
        uint32_t ret;
        asm volatile("mov.u32 %0, %laneid;" : "=r"(ret));
        return ret;
    }

    // %laneid without volatile: constant per thread, so the compiler may CSE / hoist it (SharedRd::Relaxed view loads)
    __forceinline__ __device__ uint32_t _lane_id_pure() {
        uint32_t ret;
        asm("mov.u32 %0, %%laneid;" : "=r"(ret));
        return ret;
    }

    // Using inline PTX as using tiled group to get lane ID fails in Optix
    __forceinline__ __device__ unsigned _warp_id() {
        uint32_t thread_rank = threadIdx.z * blockDim.y * blockDim.x + threadIdx.y * blockDim.x + threadIdx.x;
        return thread_rank / warpSize;
    }

    // Using inline PTX as movm is not exposed in CUDA
    __forceinline__ __device__ uint32_t _transpose(uint32_t in) {
        uint32_t ret;
        asm ("movmatrix.sync.trans.aligned.m8n8.b16 %0, %1;" : "=r"(ret) : "r"(in));
        return ret;
    }

    __forceinline__ __device__ void _bar_sync(uint32_t barrier_id, uint32_t thread_count) {
        asm volatile("bar.sync %0, %1;" :: "r"(barrier_id), "r"(thread_count) : "memory");
    }

    // Using inline PTX to avoid branches introduced with CUDA atomics for detecting shared memory atomics
    __forceinline__ __device__ void _atomic_addh2(half2* addr, half2 in) {
        const int in_int = ml_bitcast<int>(in);
        asm ("red.relaxed.gpu.global.add.noftz.f16x2 [%0], %1;" :: "l"(addr), "r"(in_int));
    }

    __forceinline__ __device__ void _atomic_addf(float* addr, float in) {
        const int in_int = ml_bitcast<int>(in);
        asm ("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(addr), "r"(in_int));
    }

    // Using inline PTX as movm is not exposed in CUDA
    __forceinline__ __device__ half2 _h2exp2(half2 in) {
        int r;
        const int in_int = ml_bitcast<int>(in);
        asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(in_int));
        return ml_bitcast<half2>(r);
    }

    __forceinline__ __device__ half2 _h2exp(half2 x) {
        return _h2exp2(__hmul2(x, half2(1.442695040888963, 1.442695040888963)));
    }

    template<CacheRd Policy = CacheRd::CA, class T>
    __forceinline__ __device__ T _load_128(T* addr) {
        uint4 out;
        if constexpr (Policy == CacheRd::CA) {
            asm volatile("ld.weak.global.ca.v4.u32 { %0,%1,%2,%3},[%4];"
                : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w) : "l"(addr));
        } else if constexpr (Policy == CacheRd::CG) {
            asm volatile("ld.weak.global.cg.v4.u32 { %0,%1,%2,%3},[%4];"
                : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w) : "l"(addr));
        } else if constexpr (Policy == CacheRd::CS) {
            asm volatile("ld.weak.global.cs.v4.u32 { %0,%1,%2,%3},[%4];"
                : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w) : "l"(addr));
        } else if constexpr (Policy == CacheRd::LU) {
            asm volatile("ld.weak.global.lu.v4.u32 { %0,%1,%2,%3},[%4];"
                : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w) : "l"(addr));
        } else if constexpr (Policy == CacheRd::CV) {
            asm volatile("ld.weak.global.cv.v4.u32 { %0,%1,%2,%3},[%4];"
                : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w) : "l"(addr));
        } else {
            static_assert(Policy == CacheRd::CA, "Unsupported CacheRd");
        }
        return ml_bitcast<T>(out);
    }

    __forceinline__ __device__ uint32_t _shared_addr_u32(const void* ptr) {
        uint32_t addr;
        asm("{ .reg .u64 smem; cvta.to.shared.u64 smem, %1; cvt.u32.u64 %0, smem; }"
            : "=r"(addr)
            : "l"(ptr));
        return addr;
    }

    template<class T>
    __forceinline__ __device__ T _load_128_shared(T* addr) {
        uint4 out;
        asm volatile("ld.shared::cta.v4.u32 { %0,%1,%2,%3},[%4];"
                     : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
                     : "r"(_shared_addr_u32(addr))
                     : "memory");
        return ml_bitcast<T>(out);
    }

    template<class T>
    __forceinline__ __device__ void _store_128_shared(T* addr, T in) {
        const uint4 in_u4 = ml_bitcast<uint4>(in);
        asm volatile("st.shared::cta.v4.u32 [%0], { %1,%2,%3,%4};"
            :: "r"(_shared_addr_u32(addr)), "r"(in_u4.x), "r"(in_u4.y), "r"(in_u4.z), "r"(in_u4.w) : "memory");
    }

    __forceinline__ __device__ void _cp_async_ca_shared_global_4(uint32_t* dst_shared,
                                                                  const uint32_t* src_global) {
        const uint32_t dst = _shared_addr_u32(dst_shared);
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                     :
                     : "r"(dst), "l"(src_global)
                     : "memory");
    }

    __forceinline__ __device__ void _store_zero_shared_u32(uint32_t* dst_shared) {
        const uint32_t dst = _shared_addr_u32(dst_shared);
        const uint32_t zero = 0;
        asm volatile("st.shared.u32 [%0], %1;"
                     :
                     : "r"(dst), "r"(zero)
                     : "memory");
    }

    __forceinline__ __device__ void _cp_async_commit_group() {
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    __forceinline__ __device__ void _cp_async_wait_group_0() {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
    }

    template<CacheWr Policy = CacheWr::WB, class T>
    __forceinline__ __device__ void _store_128(T* addr, T in) {
        const uint4 in_u4 = ml_bitcast<uint4>(in);
        if constexpr (Policy == CacheWr::WB) {
            asm volatile("st.weak.global.wb.v4.u32 [%0], { %1,%2,%3,%4};"
                :: "l"(addr), "r"(in_u4.x), "r"(in_u4.y), "r"(in_u4.z), "r"(in_u4.w) : "memory");
        } else if constexpr (Policy == CacheWr::CG) {
            // Emit a true no-allocate store; st.global.cg did not lower to STG.NA on SM120.
            asm volatile("{ .reg .b128 v; mov.b128 v, {%1,%2,%3,%4}; st.global.L1::no_allocate.b128 [%0], v; }"
                :: "l"(addr), "r"(in_u4.x), "r"(in_u4.y), "r"(in_u4.z), "r"(in_u4.w) : "memory");
        } else if constexpr (Policy == CacheWr::CS) {
            asm volatile("st.weak.global.cs.v4.u32 [%0], { %1,%2,%3,%4};"
                :: "l"(addr), "r"(in_u4.x), "r"(in_u4.y), "r"(in_u4.z), "r"(in_u4.w) : "memory");
        } else if constexpr (Policy == CacheWr::WT) {
            asm volatile("st.weak.global.wt.v4.u32 [%0], { %1,%2,%3,%4};"
                :: "l"(addr), "r"(in_u4.x), "r"(in_u4.y), "r"(in_u4.z), "r"(in_u4.w) : "memory");
        } else {
            static_assert(Policy == CacheWr::WB, "Unsupported CacheWr");
        }
    }

    __forceinline__ __device__ void atomic_add_f16x8_noret(uint32_t* addr128,
                                                            uint32_t x0, uint32_t x1,
                                                            uint32_t x2, uint32_t x3) {
        asm volatile("red.global.v4.f16x2.add.noftz [%0], {%1, %2, %3, %4};"
                     :
                     : "l"(addr128), "r"(x0), "r"(x1), "r"(x2), "r"(x3)
                     : "memory");
    }

    __forceinline__ __device__ uint32_t _cvt_hx4_e4m3x4(uint32_t a, uint32_t b) {
        short2 c;
        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(c.x) : "r"(a));
        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(c.y) : "r"(b));

        return ml_bitcast<uint32_t>(c);
    }

    __forceinline__ __device__ uint32_t _cvt_hx4_e4m3x4_relu(uint32_t a, uint32_t b) {
        short2 c;
        asm("cvt.rn.satfinite.relu.e4m3x2.f16x2 %0, %1;" : "=h"(c.x) : "r"(a));
        asm("cvt.rn.satfinite.relu.e4m3x2.f16x2 %0, %1;" : "=h"(c.y) : "r"(b));

        return ml_bitcast<uint32_t>(c);
    }

    __forceinline__ __device__ uint2 _cvt_e4m3x4_hx4(uint32_t a) {
        uint2 r;
        const short2 ah = ml_bitcast<short2>(a);
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r.x) : "h"(ah.x));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r.y) : "h"(ah.y));
        return r;
    }

    __forceinline__ __device__ uint32_t _cvt_fx4_e4m3x4(uint4 a) {
        short2 c;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(c.x) : "r"(a.y), "r"(a.x));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(c.y) : "r"(a.w), "r"(a.z));

        return ml_bitcast<uint32_t>(c);
    }


    __forceinline__ __device__ uint2 _hmma(uint4& a, uint2& b, uint2& c) {
        uint2 d;
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16  {%0, %1}, \n" \
            "    {%2, %3, %4, %5}, \n" \
            "    {%6, %7}, \n" \
            "    {%8, %9}; \n" \
            : "=r"(d.x), "=r"(d.y)
            : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w)
            , "r"(b.x), "r"(b.y)
            , "r"(c.x), "r"(c.y));
        return d;
    }

    __forceinline__ __device__ uint2 _qmma(uint4& a, uint2& b, uint2& c) {
        uint2 D;
        asm volatile ("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16  {%0, %1}, \n" \
            "    {%2, %3, %4, %5}, \n" \
            "    {%6, %7}, \n" \
            "    {%8, %9}; \n" \
            : "=r"(D.x), "=r"(D.y)
            : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w)
            , "r"(b.x), "r"(b.y)
            , "r"(c.x), "r"(c.y));
        return D;
    }

    // ---------------------------------------------------------------------------
    // TMA (bulk tensor) + mbarrier intrinsics.
    // ---------------------------------------------------------------------------

    __forceinline__ __device__ void ml_mbarrier_init(unsigned long long* barrier, unsigned count) {
        const unsigned smem_int = __cvta_generic_to_shared(barrier);
        asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(smem_int), "r"(count) : "memory");
    }

    __forceinline__ __device__ void ml_mbarrier_arrive_expect_tx(unsigned long long* barrier, unsigned bytes) {
        const unsigned smem_int = __cvta_generic_to_shared(barrier);
        unsigned long long state;   // (a register result operand, as in the pre-review form: keeps the barrier code placement)
        asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 %0, [%1], %2;\n"
                     : "=l"(state)
                     : "r"(smem_int), "r"(bytes)
                     : "memory");
        (void)state;
    }

    __forceinline__ __device__ void ml_mbarrier_arrive(unsigned long long* barrier) {
        const unsigned smem_int = __cvta_generic_to_shared(barrier);
        unsigned long long state;   // (a register result operand, as in the pre-review form: keeps the barrier code placement)
        asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 %0, [%1];\n"
                     : "=l"(state)
                     : "r"(smem_int)
                     : "memory");
        (void)state;
    }

    __forceinline__ __device__ bool ml_mbarrier_try_wait_parity(unsigned long long* barrier, unsigned phase) {
        const unsigned smem_int = __cvta_generic_to_shared(barrier);
        unsigned wait_complete;
        asm volatile("{\n\t"
                     ".reg .pred p;\n\t"
                     "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%1], %2;\n\t"
                     "selp.b32 %0, 1, 0, p;\n\t"
                     "}\n"
                     : "=r"(wait_complete)
                     : "r"(smem_int), "r"(phase)
                     : "memory");
        return wait_complete != 0;
    }

    __forceinline__ __device__ void ml_wait_mbarrier_parity(unsigned long long* barrier, unsigned phase) {
        while (!ml_mbarrier_try_wait_parity(barrier, phase)) {
        }
    }

    __forceinline__ __device__ void ml_cp_async_bulk_tensor_2d(unsigned* smem_dst,
                                                                const void* tensor_map,
                                                                int coord0,
                                                                int coord1,
                                                                unsigned long long* barrier) {
        const unsigned smem_dst_int = __cvta_generic_to_shared(smem_dst);
        const unsigned smem_bar_int = __cvta_generic_to_shared(barrier);
        asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                     "[%0], [%1, {%2, %3}], [%4];\n"
                     :
                     : "r"(smem_dst_int), "l"(tensor_map), "r"(coord0), "r"(coord1), "r"(smem_bar_int)
                     : "memory");
    }

    __forceinline__ __device__ void ml_cp_async_bulk_tensor_3d(unsigned* smem_dst,
                                                                const void* tensor_map,
                                                                int coord0,
                                                                int coord1,
                                                                int coord2,
                                                                unsigned long long* barrier) {
        const unsigned smem_dst_int = __cvta_generic_to_shared(smem_dst);
        const unsigned smem_bar_int = __cvta_generic_to_shared(barrier);
        asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                     "[%0], [%1, {%2, %3, %4}], [%5];\n"
                     :
                     : "r"(smem_dst_int), "l"(tensor_map), "r"(coord0), "r"(coord1), "r"(coord2),
                       "r"(smem_bar_int)
                     : "memory");
    }

    __forceinline__ __device__ void ml_fence_proxy_tensormap_acquire_gpu(const void* tensor_map) {
        asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;\n"
                     :: "l"(tensor_map) : "memory");
    }

    __forceinline__ __device__ void ml_fence_proxy_async_shared_cta() {
        asm volatile("fence.proxy.async.shared::cta;\n" : : : "memory");
    }

    __forceinline__ __device__ void ml_fence_proxy_async_global() {
        asm volatile("fence.proxy.async.global;\n" : : : "memory");
    }

    __forceinline__ __device__ void ml_barrier_arrive_release_gpu(int* barrier, int step = 1) {
        asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" :: "l"(barrier), "r"(step) : "memory");
    }
    __forceinline__ __device__ void ml_barrier_wait_acquire_gpu(const int* barrier, int expected) {
        int found;
        do {
            asm volatile("ld.global.acquire.gpu.b32 %0, [%1];\n" : "=r"(found) : "l"(barrier) : "memory");
        } while (found < expected);
    }

// This makes it so that public PTX instructions are not used. These instructions
// can be used in sass or if they are added to public PTX for some additional speed.
// It was found that disabling these does not change speed significantly, and they
// break forwards compatibility of the snippet dll with future architectures.
#define ALLOW_INTERNAL_PTX_OPTIONS 0

#if ALLOW_INTERNAL_PTX_OPTIONS && __CUDA_ARCH__ >= 890
    // Using inline PTX as movm is not exposed in CUDA
    __forceinline__ __device__ half2 _h2rcp(half2 in) {
        int r;
        const int in_int = ml_bitcast<int>(in);
        asm("rcp.approx.f16x2 %0, %1;" : "=r"(r) : "r"(in_int));
        return ml_bitcast<half2>(r);
    }

    // Using inline PTX as movm is not exposed in CUDA
    __forceinline__ __device__ half2 _h2rsqrt(half2 in) {
        int r;
        const int in_int = ml_bitcast<int>(in);
        asm("rsqrt.approx.f16x2 %0, %1;" : "=r"(r) : "r"(in_int));
        return ml_bitcast<half2>(r);
    }
#else
    __forceinline__ __device__ half2 _h2rcp(half2 in) {
        return h2rcp(in);
    }

    __forceinline__ __device__ half2 _h2rsqrt(half2 in) {
        return h2rsqrt(in);
    }

#endif

#endif
}

#endif // CUPHY_ML_CHEST_MODEL_CORE_ML_PTX_H
