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

#ifndef CUPHY_ML_BFW_MODEL_PTX_H_INCLUDED_
#define CUPHY_ML_BFW_MODEL_PTX_H_INCLUDED_

#include <cuda_fp16.h>
#include <type_traits>

namespace ml_bfw_1 {
#if !defined(__CUDACC__)
    /** Host-only no-op used while parsing device template bodies. */
    inline void ifence() {}
#endif

#if defined(__CUDACC__)


    /** Emit the compiler fence-interference directive. */
    __forceinline__ __device__ void ifence()
    {
        asm volatile (".pragma \"next knob FenceInterference\";\n" : : : "memory");
    }

    /** @param[in] in Half2 exponent. @return Approximate base-2 exponent. */
    __forceinline__ __device__ half2 _h2exp2(half2 in) {
        const uint32_t in_bits = static_cast<uint32_t>(__half_as_ushort(in.x))
                               | (static_cast<uint32_t>(__half_as_ushort(in.y)) << 16U);
        uint32_t out_bits;
        asm("ex2.approx.f16x2 %0, %1;" : "=r"(out_bits) : "r"(in_bits));

        return __halves2half2(
            __ushort_as_half(static_cast<unsigned short>(out_bits)),
            __ushort_as_half(static_cast<unsigned short>(out_bits >> 16U)));
    }

    /** @param[in] x Half2 exponent. @return Approximate natural exponent. */
    __forceinline__ __device__ half2 _h2exp(half2 x) {
        return _h2exp2(__hmul2(x, half2(1.442695040888963, 1.442695040888963)));
    }

    /** Load one aligned 128-bit value from shared memory. */
    template<class T>
    __forceinline__ __device__ T _load_128_shared(T* addr) {
        static_assert(sizeof(T) == sizeof(uint4), "128-bit load requires a 16-byte type");
        static_assert(alignof(T) >= alignof(uint4), "128-bit load requires 16-byte alignment");
        static_assert(std::is_trivially_copyable_v<T>, "128-bit load requires trivial copyability");
        uint4 out;
        // Shared-space addresses fit the 32-bit PTX register operand.
        const auto smem_int{static_cast<unsigned int>(__cvta_generic_to_shared(addr))};
        asm volatile("ld.shared::cta.v4.u32 { %0,%1,%2,%3},[%4];"
            : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
            : "r"(smem_int));
        return __builtin_bit_cast(T, out);
    }

    /** Store one aligned 128-bit value to shared memory. */
    template<class T>
    __forceinline__ __device__ void _store_128_shared(T* addr, T in) {
        static_assert(sizeof(T) == sizeof(uint4), "128-bit store requires a 16-byte type");
        static_assert(alignof(T) >= alignof(uint4), "128-bit store requires 16-byte alignment");
        static_assert(std::is_trivially_copyable_v<T>, "128-bit store requires trivial copyability");
        const uint4 in_u4 = __builtin_bit_cast(uint4, in);
        const auto smem_int{static_cast<unsigned int>(__cvta_generic_to_shared(addr))};
        asm volatile("st.shared::cta.v4.u32 [%0], { %1,%2,%3,%4};"
            :: "r"(smem_int), "r"(in_u4.x), "r"(in_u4.y), "r"(in_u4.z),
               "r"(in_u4.w) : "memory");
    }

    __forceinline__ __device__ unsigned cp_async_16(unsigned* smem_dst, const unsigned* gmem_src) {
        const auto smem_int{static_cast<unsigned int>(__cvta_generic_to_shared(smem_dst))};
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :: "r"(smem_int), "l"(gmem_src) : "memory");
        return 0;
    }

    __forceinline__ __device__ unsigned cp_async_16_zfill(unsigned* smem_dst, const unsigned* gmem_src, unsigned src_bytes) {
        const auto smem_int{static_cast<unsigned int>(__cvta_generic_to_shared(smem_dst))};
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(smem_int), "l"(gmem_src), "r"(src_bytes) : "memory");
        return 0;
    }

    __forceinline__ __device__ unsigned cp_async_commit_group() {
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        return 0;
    }

    template <int N>
    __forceinline__ __device__ unsigned cp_async_wait_group() {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
        return 0;
    }


    __forceinline__ __device__ half2 _h2rcp(half2 in) {
        return h2rcp(in);
    }

    __forceinline__ __device__ half2 _h2rsqrt(half2 in) {
        return h2rsqrt(in);
    }

#endif
}

#endif // CUPHY_ML_BFW_MODEL_PTX_H_INCLUDED_
