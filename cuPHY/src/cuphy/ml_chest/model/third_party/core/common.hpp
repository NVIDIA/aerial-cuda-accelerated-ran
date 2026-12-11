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

#ifndef CUPHY_ML_CHEST_MODEL_CORE_COMMON_HPP
#define CUPHY_ML_CHEST_MODEL_CORE_COMMON_HPP

#include <cuda_fp16.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>
#include <cuda_runtime.h>
#include "ml_ptx.h"

#if defined(__CUDACC__)
#define DEVICE_HOST __device__ __host__
#define DEVICE __device__
#define HOST __host__
#define ML_UNROLL _Pragma("unroll")
#define ML_FORCEINLINE __forceinline__   // (ML ChEst: the on-demand operand tiles of the call sites inline whole)
#else
#define DEVICE_HOST
#define DEVICE
#define HOST
#define ML_UNROLL 
#define ML_FORCEINLINE inline
#endif


namespace mlbased_core {
    #define WARP_SIZE 32

    template <std::size_t Dim, typename... Args>
    concept ExactlyDim = (sizeof...(Args) == Dim);

    namespace detail {
        template <int Start, int Stop, int Step>
        inline constexpr int static_for_count = []() constexpr {
            static_assert(Step != 0, "static_for requires a non-zero step");
            if constexpr (Step > 0) {
                return (Start < Stop) ? (1 + (Stop - Start - 1) / Step) : 0;
            } else {
                return (Start > Stop) ? (1 + (Start - Stop - 1) / (-Step)) : 0;
            }
        }();

        template <int Start, int Step, typename F, int... Is>
        DEVICE_HOST constexpr void static_for_impl(F&& fn, std::integer_sequence<int, Is...>) {
            (fn.template operator()<Start + Is * Step>(), ...);
        }

        template <int Start, int Stop, int Step, typename F>
        DEVICE_HOST constexpr void static_for_range(F&& fn) {
            constexpr int count = static_for_count<Start, Stop, Step>;
            static_for_impl<Start, Step>(std::forward<F>(fn),
                                         std::make_integer_sequence<int, count>{});
        }
    } // namespace detail

    template <int Start, int Stop, int Step, typename F>
    DEVICE_HOST constexpr void static_for(F&& fn) {
        detail::static_for_range<Start, Stop, Step>(std::forward<F>(fn));
    }

    template <int Stop, typename F>
    DEVICE_HOST constexpr void static_for(F&& fn) {
        detail::static_for_range<0, Stop, 1>(std::forward<F>(fn));
    }

    template <int Start, int Stop, typename F>
    DEVICE_HOST constexpr void static_for(F&& fn) {
        detail::static_for_range<Start, Stop, 1>(std::forward<F>(fn));
    }

    template <int NDIMS>
    class IVec {
    public:
        int data[NDIMS] = {};

		static constexpr int rank() { return NDIMS; }

        DEVICE_HOST constexpr int operator[](int index) const {
            index = index < 0 ? NDIMS + index : index;
            return data[index];
        }
        DEVICE_HOST constexpr int& operator[](int index) {
            index = index < 0 ? NDIMS + index : index;
            return data[index];
        }

        // Constraints check: 1. Correct count, 2. All types convert to int
        template <typename... Args>
            requires ExactlyDim<NDIMS, Args...> && (std::is_convertible_v<Args, int> && ...)
        DEVICE_HOST constexpr IVec(Args... args) : data{static_cast<int>(args)...} {}

        constexpr IVec() = default;
        constexpr IVec(const IVec&) = default;
        constexpr IVec& operator=(const IVec&) = default;

        // Arithmetic operators defined via macros below
        #define IVEC_BINARY_OP(OP)                                          \
            DEVICE_HOST constexpr IVec operator OP(const IVec& rhs) const { \
                IVec result{};                                              \
                for (int i = 0; i < NDIMS; ++i)                             \
                    result[i] = (*this)[i] OP rhs[i];                       \
                return result;                                              \
            }

        #define IVEC_COMPOUND_OP(OP)                                        \
            DEVICE_HOST constexpr IVec& operator OP##=(const IVec& rhs) {   \
                for (int i = 0; i < NDIMS; ++i)                             \
                    (*this)[i] OP##= rhs[i];                                \
                return *this;                                               \
            }

        #define IVEC_SCALAR_OP(OP)                                          \
            DEVICE_HOST constexpr IVec operator OP(int scalar) const {      \
                IVec result{};                                              \
                for (int i = 0; i < NDIMS; ++i)                             \
                    result[i] = (*this)[i] OP scalar;                       \
                return result;                                              \
            }

        #define IVEC_SCALAR_COMPOUND_OP(OP)                                 \
            DEVICE_HOST constexpr IVec& operator OP##=(int scalar) {        \
                for (int i = 0; i < NDIMS; ++i)                             \
                    (*this)[i] OP##= scalar;                                \
                return *this;                                               \
            }

        IVEC_BINARY_OP(+)
        IVEC_BINARY_OP(-)
        IVEC_BINARY_OP(*)
        IVEC_BINARY_OP(/)
        IVEC_BINARY_OP(%)

        IVEC_COMPOUND_OP(+)
        IVEC_COMPOUND_OP(-)
        IVEC_COMPOUND_OP(*)
        IVEC_COMPOUND_OP(/)
        IVEC_COMPOUND_OP(%)

        IVEC_SCALAR_OP(+)
        IVEC_SCALAR_OP(-)
        IVEC_SCALAR_OP(*)
        IVEC_SCALAR_OP(/)
        IVEC_SCALAR_OP(%)

        IVEC_SCALAR_COMPOUND_OP(+)
        IVEC_SCALAR_COMPOUND_OP(-)
        IVEC_SCALAR_COMPOUND_OP(*)
        IVEC_SCALAR_COMPOUND_OP(/)
        IVEC_SCALAR_COMPOUND_OP(%)

        #undef IVEC_BINARY_OP
        #undef IVEC_COMPOUND_OP
        #undef IVEC_SCALAR_OP
        #undef IVEC_SCALAR_COMPOUND_OP

        // Unary minus
        DEVICE_HOST constexpr IVec operator-() const {
            IVec result{};
            for (int i = 0; i < NDIMS; ++i)
                result[i] = -(*this)[i];
            return result;
        }
    };

    typedef std::uint32_t uint;

    enum class Access { READ, WRITE };

    enum class DType { F32, F16, F8, F4 };

    enum class WeightSourceFormat { F16, F8 };

    enum class MatrixLayout { A, B, RowMajor, ColMajor };

    enum class InterleaveAxis { Rows, Cols };

    template <MatrixLayout L>
    inline constexpr InterleaveAxis default_interleave_axis_v =
        (L == MatrixLayout::A) ? InterleaveAxis::Rows : InterleaveAxis::Cols;

    constexpr int num_packed_elements(DType type) {
        switch (type) {
        case DType::F32:
            return 1;
        case DType::F16:
            return 2;
        case DType::F8:
            return 4;
        case DType::F4:
            return 8;
        }
        return 0;
    };

    DEVICE_HOST inline int mixed_fp8_a_k_source_index(int packed_k) {
        static constexpr int kHalfPerm[16] = {0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15};
        const int block_base = (packed_k / 32) * 32;
        const int block_off = packed_k % 32;
        const int half_base = (block_off / 16) * 16;
        return block_base + half_base + kHalfPerm[block_off % 16];
    }

    DEVICE_HOST inline int inverse_mixed_fp8_a_k_source_index(int logical_k) {
        static constexpr int kHalfInversePerm[16] = {0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15};
        const int block_base = (logical_k / 32) * 32;
        const int block_off = logical_k % 32;
        const int half_base = (block_off / 16) * 16;
        return block_base + half_base + kHalfInversePerm[block_off % 16];
    }

    struct f16x2 {
        constexpr static DType dtype = DType::F16;
    
        union {
            uint data;
            half2 f2;
        };
    };
    

    template <typename T1, typename T2> DEVICE_HOST T1 bitcast(T2 value) {
        static_assert(sizeof(T1) == sizeof(T2), "bitcast_to_uint: types must be the same size");
        // CUDA half types are not consistently reported as trivially copyable by host compilers.
        static_assert(std::is_trivially_copyable_v<T1> || std::is_same_v<T1, half> || std::is_same_v<T1, half2>);
        static_assert(std::is_trivially_copyable_v<T2> || std::is_same_v<T2, half> || std::is_same_v<T2, half2>);
        return detail::bit_copy<T1>(value);   // (bit_cast semantics, half types via their raw views)
    }

    namespace detail {
        template <typename Fn>
        DEVICE_HOST inline half2 map_half2_unary(half2 in, Fn fn) noexcept {
            return ::make_half2(__float2half_rn(fn(__half2float(in.x))),
                                __float2half_rn(fn(__half2float(in.y))));
        }

        template <typename Fn>
        DEVICE_HOST inline half2 map_half2_binary(half2 a, half2 b, Fn fn) noexcept {
            return ::make_half2(__float2half_rn(fn(__half2float(a.x), __half2float(b.x))),
                                __float2half_rn(fn(__half2float(a.y), __half2float(b.y))));
        }
    } // namespace detail

    #if defined(__CUDA_ARCH__)
    #define ML_DEFINE_HALF2_BINARY(NAME, DEVICE_EXPR, HOST_EXPR)                                  \
        DEVICE_HOST inline half2 NAME(half2 a, half2 b) noexcept { return (DEVICE_EXPR); }
    #define ML_DEFINE_HALF2_UNARY(NAME, DEVICE_EXPR, HOST_EXPR)                                   \
        DEVICE_HOST inline half2 NAME(half2 in) noexcept { return (DEVICE_EXPR); }
    #define ML_DEFINE_HALF2_MATH(NAME, DEVICE_FN, HOST_EXPR)                                      \
        DEVICE_HOST inline half2 ml_h2##NAME(half2 in) noexcept { return DEVICE_FN(in); }
    #else
    #define ML_DEFINE_HALF2_BINARY(NAME, DEVICE_EXPR, HOST_EXPR)                                  \
        DEVICE_HOST inline half2 NAME(half2 a, half2 b) noexcept {                                  \
            return detail::map_half2_binary(a, b, [](float x, float y) noexcept {                   \
                return (HOST_EXPR);                                                                  \
            });                                                                                      \
        }
    #define ML_DEFINE_HALF2_UNARY(NAME, DEVICE_EXPR, HOST_EXPR)                                   \
        DEVICE_HOST inline half2 NAME(half2 in) noexcept {                                          \
            return detail::map_half2_unary(in, [](float x) noexcept {                               \
                return (HOST_EXPR);                                                                  \
            });                                                                                      \
        }
    #define ML_DEFINE_HALF2_MATH(NAME, DEVICE_FN, HOST_EXPR)                                      \
        DEVICE_HOST inline half2 ml_h2##NAME(half2 in) noexcept {                                  \
            return detail::map_half2_unary(in, [](float x) noexcept {                               \
                return (HOST_EXPR);                                                                  \
            });                                                                                      \
        }
    #endif

    ML_DEFINE_HALF2_BINARY(hadd2, __hadd2(a, b), x + y)
    ML_DEFINE_HALF2_BINARY(hsub2, __hsub2(a, b), x - y)
    ML_DEFINE_HALF2_BINARY(hmul2, __hmul2(a, b), x * y)
    ML_DEFINE_HALF2_BINARY(h2div, __h2div(a, b), x / y)
    ML_DEFINE_HALF2_BINARY(hmin2, __hmin2(a, b), ::fminf(x, y))
    ML_DEFINE_HALF2_BINARY(hmax2, __hmax2(a, b), ::fmaxf(x, y))

    ML_DEFINE_HALF2_UNARY(hneg2, __hneg2(in), -x)
    ML_DEFINE_HALF2_UNARY(habs2, __habs2(in), ::fabsf(x))

    DEVICE_HOST inline half hfma1(half a, half b, half c) noexcept {
    #if defined(__CUDA_ARCH__)
        return __hfma(a, b, c);
    #else
        return __float2half_rn(__half2float(a) * __half2float(b) + __half2float(c));
    #endif
    }

    DEVICE_HOST inline half2 fma2(half2 a, half2 b, half2 c) noexcept {
    #if defined(__CUDA_ARCH__)
        return __hfma2(a, b, c);
    #else
        return ::make_half2(__float2half_rn(__half2float(a.x) * __half2float(b.x) + __half2float(c.x)),
                            __float2half_rn(__half2float(a.y) * __half2float(b.y) + __half2float(c.y)));
    #endif
    }

    ML_DEFINE_HALF2_MATH(ceil, h2ceil, ::ceilf(x))
    ML_DEFINE_HALF2_MATH(cos, h2cos, ::cosf(x))
    ML_DEFINE_HALF2_MATH(exp, _h2exp, ::expf(x))
    ML_DEFINE_HALF2_MATH(exp10, h2exp10, ::powf(10.0f, x))
    ML_DEFINE_HALF2_MATH(exp2, _h2exp2, ::exp2f(x))
    ML_DEFINE_HALF2_MATH(floor, h2floor, ::floorf(x))
    ML_DEFINE_HALF2_MATH(log, h2log, ::logf(x))
    ML_DEFINE_HALF2_MATH(log10, h2log10, ::log10f(x))
    ML_DEFINE_HALF2_MATH(log2, h2log2, ::log2f(x))
    ML_DEFINE_HALF2_MATH(rcp, _h2rcp, 1.0f / x)
    ML_DEFINE_HALF2_MATH(rint, h2rint, ::rintf(x))
    ML_DEFINE_HALF2_MATH(rsqrt, _h2rsqrt, 1.0f / ::sqrtf(x))
    ML_DEFINE_HALF2_MATH(sin, h2sin, ::sinf(x))
    ML_DEFINE_HALF2_MATH(sqrt, h2sqrt, ::sqrtf(x))
    ML_DEFINE_HALF2_MATH(tanh, h2tanh, ::tanhf(x))
    ML_DEFINE_HALF2_MATH(tanh_approx, h2tanh_approx, ::tanhf(x))
    ML_DEFINE_HALF2_MATH(trunc, h2trunc, ::truncf(x))

    #undef ML_DEFINE_HALF2_BINARY
    #undef ML_DEFINE_HALF2_UNARY
    #undef ML_DEFINE_HALF2_MATH

    constexpr MatrixLayout toggle_layout(MatrixLayout L) {
        return L == MatrixLayout::A ? MatrixLayout::B :
               L == MatrixLayout::B ? MatrixLayout::A :
                                      L;
    }
    
    // Warp ID accessor used by device code; on host, returns 0.
    DEVICE_HOST inline int get_warp_id() {
        #if defined(__CUDA_ARCH__)
                return threadIdx.y;
        #else
                return 0;
        #endif
    }

    namespace DispatchVars {
    #if !defined(__CUDA_ARCH__)
    inline thread_local int3 grid_id;
    #endif
    } // namespace DispatchVars
    
    DEVICE_HOST inline int3 get_grid_id() {
    #if defined(__CUDA_ARCH__)
        return {
            static_cast<int>(blockIdx.x),
            static_cast<int>(blockIdx.y),
            static_cast<int>(blockIdx.z)};
    #else
        return DispatchVars::grid_id;
    #endif
    }

    DEVICE_HOST inline bool is_cta_leader() {
    #if defined(__CUDA_ARCH__)
        return threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0;
    #else
        return true;
    #endif
    }
    
    template <typename Kernel, typename... Args>
    HOST inline void launch_cpu(Kernel k, int3 grid, Args... args) {
        for (int gz = 0; gz < grid.z; ++gz) {
            for (int gy = 0; gy < grid.y; ++gy) {
                for (int gx = 0; gx < grid.x; ++gx) {
    #if !defined(__CUDA_ARCH__)
                    DispatchVars::grid_id = {gx, gy, gz};
                    k.kernel(args...);
    #endif
                }
            }
        }
    }


} // namespace mlbased_core


#endif // CUPHY_ML_CHEST_MODEL_CORE_COMMON_HPP
