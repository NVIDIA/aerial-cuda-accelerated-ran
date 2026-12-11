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

#ifndef CUMAC_UTILS_H
#define CUMAC_UTILS_H

#include <cmath>
#include <cuComplex.h>

#ifdef __CUDACC__
#define CUMAC_UTIL_INLINE __host__ __device__ __forceinline__
#else
#define CUMAC_UTIL_INLINE inline
#endif

namespace cumac::util {

// Specify the same fused operations on host and device so implicit contraction
// does not change the rounding of intermediate results.
[[nodiscard]] CUMAC_UTIL_INLINE float multiplyAdd(float a, float b, float sum)
{
#ifdef __CUDA_ARCH__
    return __fmaf_rn(a, b, sum);
#else
    return std::fma(a, b, sum);
#endif
}

[[nodiscard]] CUMAC_UTIL_INLINE cuComplex addProduct(cuComplex sum, cuComplex a, cuComplex b)
{
    return {multiplyAdd(a.x, b.x, multiplyAdd(-a.y, b.y, sum.x)),
            multiplyAdd(a.x, b.y, multiplyAdd(a.y, b.x, sum.y))};
}

[[nodiscard]] CUMAC_UTIL_INLINE cuComplex addConjugateLeftProduct(cuComplex sum, cuComplex a, cuComplex b)
{
    return addProduct(sum, {a.x, -a.y}, b);
}

[[nodiscard]] CUMAC_UTIL_INLINE cuComplex addConjugateRightProduct(cuComplex sum, cuComplex a, cuComplex b)
{
    return addProduct(sum, a, {b.x, -b.y});
}

[[nodiscard]] CUMAC_UTIL_INLINE cuComplex subtractProduct(cuComplex sum, cuComplex a, cuComplex b)
{
    return addProduct(sum, {-a.x, -a.y}, b);
}

[[nodiscard]] CUMAC_UTIL_INLINE float reciprocalNorm(cuComplex pivot)
{
    return 1.0 / multiplyAdd(pivot.x, pivot.x, pivot.y * pivot.y);
}

[[nodiscard]] CUMAC_UTIL_INLINE cuComplex normalize(cuComplex value, cuComplex pivot, float inverseNorm)
{
    const auto product = addConjugateRightProduct({0.0f, 0.0f}, value, pivot);
    return {inverseNorm * product.x, inverseNorm * product.y};
}

} // namespace cumac::util

#undef CUMAC_UTIL_INLINE

#endif // CUMAC_UTILS_H
