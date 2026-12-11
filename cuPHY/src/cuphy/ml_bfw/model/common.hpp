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

#ifndef CUPHY_ML_BFW_MODEL_COMMON_HPP_INCLUDED_
#define CUPHY_ML_BFW_MODEL_COMMON_HPP_INCLUDED_

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <tuple>
#include <type_traits>
#include <utility>
#include "ml_bfw_ptx.h"

#if defined(__CUDACC__)
#define DEVICE_HOST __device__ __host__
#define DEVICE __device__
#define HOST __host__
#if defined(__CUDACC_RTC__)
#  define TIN_UNROLL      _Pragma("unroll")
#else
#  define TIN_UNROLL      _Pragma("unroll")
#endif
#else
#define DEVICE_HOST
#define DEVICE
#define HOST
#define TIN_UNROLL
#endif


namespace ml_bfw_1 {
    inline constexpr int WARP_SIZE = 32;

    namespace launch_detail {
        inline thread_local CUresult first_error = CUDA_SUCCESS;

        /**
         * Materialize launch arguments with the kernel's declared parameter
         * types. A raw CUDA launch receives only a void** and therefore cannot
         * perform the implicit conversions supplied by <<<...>>>.
         */
        template <typename Kernel>
        struct KernelArguments;

        template <typename Result, typename... Parameters>
        struct KernelArguments<Result (*)(Parameters...)>
        {
            template <typename... Arguments>
            static auto make(Arguments&&... arguments)
            {
                static_assert(sizeof...(Parameters) == sizeof...(Arguments),
                              "CUDA kernel argument count mismatch");
                return std::tuple<std::remove_cv_t<Parameters>...>(
                    std::forward<Arguments>(arguments)...);
            }
        };
    } // namespace launch_detail

    /**
     * Record the first immediate CUDA failure in the current host launch chain.
     *
     * @param[in] result CUDA result to record.
     * @return The supplied result.
     */
    HOST inline CUresult record_launch_result(CUresult result) noexcept
    {
        if(result != CUDA_SUCCESS && launch_detail::first_error == CUDA_SUCCESS)
        {
            launch_detail::first_error = result;
        }
        return result;
    }

    /** Start a new host launch chain. */
    HOST inline void clear_launch_error() noexcept
    {
        launch_detail::first_error = CUDA_SUCCESS;
    }

    /** Return whether the current host launch chain has no immediate failure. */
    HOST inline bool launch_chain_succeeded() noexcept
    {
        return launch_detail::first_error == CUDA_SUCCESS;
    }

    /**
     * Return and clear the first immediate failure from the current launch chain.
     *
     * @return The first recorded CUDA failure, or CUDA_SUCCESS when no failure
     * has been recorded.
     */
    HOST inline CUresult consume_launch_error() noexcept
    {
        return std::exchange(launch_detail::first_error, CUDA_SUCCESS);
    }

    /**
     * Resolve a statically known CUDA kernel for Driver API queries and launches.
     *
     * The fixed per-context cache is shared by all host threads. Model warm-up
     * therefore resolves each reachable kernel once during initialization, and
     * the production worker reuses the same CUfunction without thread-local lazy
     * resolution. Entries are never changed after publication.
     *
     * @tparam Kernel Statically known CUDA kernel symbol.
     * @return The function resolved for the current context, or nullptr when no
     * context is current, resolution fails, or the fixed cache is exhausted.
     */
    template <auto Kernel>
    HOST inline cudaFunction_t kernel_function()
    {
        enum : unsigned int
        {
            CACHE_ENTRY_EMPTY = 0,
            CACHE_ENTRY_READY = 1
        };
        struct ContextFunction final
        {
            std::atomic<unsigned int> state{CACHE_ENTRY_EMPTY};
            CUcontext context{};
            cudaFunction_t function{};
        };
        // Aerial uses a bounded number of CUDA contexts per process. Keeping the
        // registry fixed avoids allocation while model instances initialize in
        // parallel and keeps the launch path to an acquire load plus comparison.
        static constexpr std::size_t MAX_CACHED_CONTEXTS = 64;
        static std::array<ContextFunction, MAX_CACHED_CONTEXTS> cache{};
        static std::mutex cacheMutex{};

        CUcontext current{};
        if(cuCtxGetCurrent(&current) != CUDA_SUCCESS || current == nullptr)
        {
            return nullptr;
        }
        for(const ContextFunction& entry : cache)
        {
            if(entry.state.load(std::memory_order_acquire) == CACHE_ENTRY_READY
               && entry.context == current)
            {
                return entry.function;
            }
        }

        // Only cache misses take the lock. Recheck after acquiring it because
        // another initializer may have published this context while we waited.
        // Warm-up resolves every reachable kernel before the critical phase, so
        // production launches return from the lock-free lookup above.
        const std::lock_guard<std::mutex> lock{cacheMutex};
        for(const ContextFunction& entry : cache)
        {
            if(entry.state.load(std::memory_order_acquire) == CACHE_ENTRY_READY
               && entry.context == current)
            {
                return entry.function;
            }
        }

        cudaFunction_t resolved{};
        if(cudaGetFuncBySymbol(&resolved, reinterpret_cast<const void*>(Kernel)) != cudaSuccess)
        {
            return nullptr;
        }
        for(ContextFunction& entry : cache)
        {
            if(entry.state.load(std::memory_order_relaxed) == CACHE_ENTRY_EMPTY)
            {
                entry.context = current;
                entry.function = resolved;
                // Release publishes both fields; acquire loads above make them
                // visible before a worker reads the immutable cache entry.
                entry.state.store(CACHE_ENTRY_READY, std::memory_order_release);
                return resolved;
            }
        }
        return nullptr;
    }

    /**
     * Launch a statically known CUDA kernel on the stream's current context.
     *
     * The host-linked kernel is resolved once with cudaGetFuncBySymbol(), then
     * launched through cuLaunchKernel on the caller-owned explicit stream.
     * KernelArguments converts every argument to the kernel's declared type
     * before its address enters the raw void** launch array.
     */
    template <auto Kernel, typename... Args>
    HOST inline CUresult launch_kernel(dim3 grid, dim3 block, std::size_t sharedBytes,
                                       cudaStream_t stream, Args&&... args)
    {
        if(stream == nullptr)
        {
            return record_launch_result(CUDA_ERROR_INVALID_HANDLE);
        }
        if(sharedBytes > std::numeric_limits<unsigned int>::max())
        {
            return record_launch_result(CUDA_ERROR_INVALID_VALUE);
        }
        const cudaFunction_t runtimeFunction = kernel_function<Kernel>();
        if(runtimeFunction == nullptr)
        {
            return record_launch_result(CUDA_ERROR_NOT_FOUND);
        }
        auto values = launch_detail::KernelArguments<decltype(Kernel)>::make(
            std::forward<Args>(args)...);
        return record_launch_result(std::apply(
            [&](auto&... value) {
                void* parameters[] = {static_cast<void*>(&value)...};
                return cuLaunchKernel(reinterpret_cast<CUfunction>(runtimeFunction),
                                      grid.x, grid.y, grid.z,
                                      block.x, block.y, block.z,
                                      static_cast<unsigned int>(sharedBytes),
                                      reinterpret_cast<CUstream>(stream),
                                      parameters, nullptr);
            },
            values));
    }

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

    /**
     * Invoke a callable at compile-time indices in [Start, Stop) separated by Step.
     * @tparam Start First index.
     * @tparam Stop Exclusive terminal index.
     * @tparam Step Non-zero index increment.
     * @tparam F Callable type with a templated nullary call operator.
     * @param[in] fn Callable invoked once for every generated index.
     */
    template <int Start, int Stop, int Step, typename F>
    DEVICE_HOST constexpr void static_for(F&& fn) {
        detail::static_for_range<Start, Stop, Step>(std::forward<F>(fn));
    }

    /**
     * Invoke a callable at every compile-time index in [0, Stop).
     * @tparam Stop Exclusive terminal index.
     * @tparam F Callable type with a templated nullary call operator.
     * @param[in] fn Callable invoked once for every generated index.
     */
    template <int Stop, typename F>
    DEVICE_HOST constexpr void static_for(F&& fn) {
        detail::static_for_range<0, Stop, 1>(std::forward<F>(fn));
    }

    /**
     * Invoke a callable at every compile-time index in [Start, Stop).
     * @tparam Start First index.
     * @tparam Stop Exclusive terminal index.
     * @tparam F Callable type with a templated nullary call operator.
     * @param[in] fn Callable invoked once for every generated index.
     */
    template <int Start, int Stop, typename F>
    DEVICE_HOST constexpr void static_for(F&& fn) {
        detail::static_for_range<Start, Stop, 1>(std::forward<F>(fn));
    }

    template <int NDIMS>
    class IVec {
    public:
        int data[static_cast<std::size_t>(NDIMS)]{};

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
        template <typename... Args,
                  std::enable_if_t<sizeof...(Args) == NDIMS
                                       && (std::is_convertible_v<Args, int> && ...),
                                   int> = 0>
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

    using IndexWord = std::uint32_t;

    enum class Access { READ, WRITE };

    enum class DType { F32, F16, F8, F4 };

    enum class WeightSourceFormat { F16, F8 };

    enum class MatrixLayout { A, B };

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

    struct f16x2 {
        constexpr static DType dtype = DType::F16;

        union {
            IndexWord data;
            half2 f2;
        };
    };


    template <typename T1, typename T2> DEVICE_HOST T1 bitcast(T2 value) {
        static_assert(sizeof(T1) == sizeof(T2), "bitcast_to_uint: types must be the same size");
        static_assert(std::is_trivially_copyable_v<T1> && std::is_trivially_copyable_v<T2>,
                      "bitcast requires trivially copyable types");
        return __builtin_bit_cast(T1, value);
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
    #define ML_BFW_DEFINE_HALF2_BINARY(NAME, DEVICE_EXPR, HOST_EXPR)                                  \
        DEVICE_HOST inline half2 NAME(half2 a, half2 b) noexcept { return (DEVICE_EXPR); }
    #define ML_BFW_DEFINE_HALF2_UNARY(NAME, DEVICE_EXPR, HOST_EXPR)                                   \
        DEVICE_HOST inline half2 NAME(half2 in) noexcept { return (DEVICE_EXPR); }
    #define ML_BFW_DEFINE_HALF2_MATH(NAME, DEVICE_FN, HOST_EXPR)                                      \
        DEVICE_HOST inline half2 tin_h2##NAME(half2 in) noexcept { return DEVICE_FN(in); }
    #else
    #define ML_BFW_DEFINE_HALF2_BINARY(NAME, DEVICE_EXPR, HOST_EXPR)                                  \
        DEVICE_HOST inline half2 NAME(half2 a, half2 b) noexcept {                                  \
            return detail::map_half2_binary(a, b, [](float x, float y) noexcept {                   \
                return (HOST_EXPR);                                                                  \
            });                                                                                      \
        }
    #define ML_BFW_DEFINE_HALF2_UNARY(NAME, DEVICE_EXPR, HOST_EXPR)                                   \
        DEVICE_HOST inline half2 NAME(half2 in) noexcept {                                          \
            return detail::map_half2_unary(in, [](float x) noexcept {                               \
                return (HOST_EXPR);                                                                  \
            });                                                                                      \
        }
    #define ML_BFW_DEFINE_HALF2_MATH(NAME, DEVICE_FN, HOST_EXPR)                                      \
        DEVICE_HOST inline half2 tin_h2##NAME(half2 in) noexcept {                                  \
            return detail::map_half2_unary(in, [](float x) noexcept {                               \
                return (HOST_EXPR);                                                                  \
            });                                                                                      \
        }
    #endif

    ML_BFW_DEFINE_HALF2_BINARY(hadd2, __hadd2(a, b), x + y)
    ML_BFW_DEFINE_HALF2_BINARY(hsub2, __hsub2(a, b), x - y)
    ML_BFW_DEFINE_HALF2_BINARY(hmul2, __hmul2(a, b), x * y)
    ML_BFW_DEFINE_HALF2_BINARY(h2div, __h2div(a, b), x / y)
    ML_BFW_DEFINE_HALF2_BINARY(hmin2, __hmin2(a, b), ::fminf(x, y))
    ML_BFW_DEFINE_HALF2_BINARY(hmax2, __hmax2(a, b), ::fmaxf(x, y))

    ML_BFW_DEFINE_HALF2_UNARY(hneg2, __hneg2(in), -x)
    ML_BFW_DEFINE_HALF2_UNARY(habs2, __habs2(in), ::fabsf(x))

    ML_BFW_DEFINE_HALF2_MATH(ceil, h2ceil, ::ceilf(x))
    ML_BFW_DEFINE_HALF2_MATH(cos, h2cos, ::cosf(x))
    ML_BFW_DEFINE_HALF2_MATH(exp, _h2exp, ::expf(x))
    ML_BFW_DEFINE_HALF2_MATH(exp10, h2exp10, ::powf(10.0f, x))
    ML_BFW_DEFINE_HALF2_MATH(exp2, _h2exp2, ::exp2f(x))
    ML_BFW_DEFINE_HALF2_MATH(floor, h2floor, ::floorf(x))
    ML_BFW_DEFINE_HALF2_MATH(log, h2log, ::logf(x))
    ML_BFW_DEFINE_HALF2_MATH(log10, h2log10, ::log10f(x))
    ML_BFW_DEFINE_HALF2_MATH(log2, h2log2, ::log2f(x))
    ML_BFW_DEFINE_HALF2_MATH(rcp, _h2rcp, 1.0f / x)
    ML_BFW_DEFINE_HALF2_MATH(rint, h2rint, ::rintf(x))
    ML_BFW_DEFINE_HALF2_MATH(rsqrt, _h2rsqrt, 1.0f / ::sqrtf(x))
    ML_BFW_DEFINE_HALF2_MATH(sin, h2sin, ::sinf(x))
    ML_BFW_DEFINE_HALF2_MATH(sqrt, h2sqrt, ::sqrtf(x))
    ML_BFW_DEFINE_HALF2_MATH(tanh, h2tanh, ::tanhf(x))
    ML_BFW_DEFINE_HALF2_MATH(tanh_approx, h2tanh_approx, ::tanhf(x))
    ML_BFW_DEFINE_HALF2_MATH(trunc, h2trunc, ::truncf(x))

    #undef ML_BFW_DEFINE_HALF2_BINARY
    #undef ML_BFW_DEFINE_HALF2_UNARY
    #undef ML_BFW_DEFINE_HALF2_MATH

    constexpr MatrixLayout toggle_layout(MatrixLayout L) {
        return L == MatrixLayout::A ? MatrixLayout::B : MatrixLayout::A;
    }

} // namespace ml_bfw_1

#endif // CUPHY_ML_BFW_MODEL_COMMON_HPP_INCLUDED_
