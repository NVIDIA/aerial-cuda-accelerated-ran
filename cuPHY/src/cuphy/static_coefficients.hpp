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

#ifndef CUPHY_STATIC_COEFFICIENTS_HPP
#define CUPHY_STATIC_COEFFICIENTS_HPP

#include "half_utils.hpp"

#include <cuda/std/complex>
#include <array>
#include <cstddef>
#include <cstdint>

namespace cuphy
{

/** Hold a fixed-size array for constexpr construction and static device initialization.
 * @tparam T Element type.
 * @tparam N Number of elements.
 */
template <typename T, std::size_t N>
struct StaticArray
{
    std::array<T, N> data{}; //!< Contiguous element storage for vectorized loads.
};

/** Hold a fixed-size matrix for constexpr construction and static device initialization.
 * @tparam T Element type.
 * @tparam Rows Number of rows.
 * @tparam Cols Number of columns.
 */
template <typename T, std::size_t Rows, std::size_t Cols>
struct StaticMatrix
{
    std::array<std::array<T, Cols>, Rows> data{}; //!< Contiguous row-major element storage.
};

/** Copy a C array into a fixed-size aggregate.
 * @param[in] src Source array.
 * @return An aggregate containing the source elements in their original order.
 */
template <typename T, std::size_t N>
constexpr StaticArray<T, N> makeStaticArray(const T (&src)[N])
{
    StaticArray<T, N> dst{};
    for(std::size_t i = 0; i < N; ++i)
    {
        dst.data[i] = src[i];
    }
    return dst;
}

/** Copy a C matrix into a fixed-size aggregate.
 * @param[in] src Source matrix.
 * @return An aggregate preserving the source row and column order.
 */
template <typename T, std::size_t Rows, std::size_t Cols>
constexpr StaticMatrix<T, Rows, Cols> makeStaticMatrix(const T (&src)[Rows][Cols])
{
    StaticMatrix<T, Rows, Cols> dst{};
    for(std::size_t row = 0; row < Rows; ++row)
    {
        for(std::size_t col = 0; col < Cols; ++col)
        {
            dst.data[row][col] = src[row][col];
        }
    }
    return dst;
}

/** Pack a complex floating-point value into the bit layout of __half2.
 * @param[in] value Complex value to convert to half precision.
 * @return Packed bits with the real part in the low 16 bits and imaginary part in the high 16 bits.
 */
constexpr uint32_t complexToHalf2Bits(const cuda::std::complex<float>& value)
{
    return static_cast<uint32_t>(floatToHalfBits(value.real())) |
           (static_cast<uint32_t>(floatToHalfBits(value.imag())) << 16);
}

/** Pack a complex array into half-precision complex bit patterns.
 * @param[in] src Source array of complex floating-point values.
 * @return Packed __half2 bit patterns in the original element order.
 */
template <std::size_t N>
constexpr StaticArray<uint32_t, N> packHalf2(const cuda::std::complex<float> (&src)[N])
{
    StaticArray<uint32_t, N> dst{};
    for(std::size_t i = 0; i < N; ++i)
    {
        dst.data[i] = complexToHalf2Bits(src[i]);
    }
    return dst;
}

/** Pack a complex matrix into half-precision complex bit patterns.
 * @param[in] src Source matrix of complex floating-point values.
 * @return Packed __half2 bit patterns preserving the source row and column order.
 */
template <std::size_t Rows, std::size_t Cols>
constexpr StaticMatrix<uint32_t, Rows, Cols> packHalf2(const cuda::std::complex<float> (&src)[Rows][Cols])
{
    StaticMatrix<uint32_t, Rows, Cols> dst{};
    for(std::size_t row = 0; row < Rows; ++row)
    {
        for(std::size_t col = 0; col < Cols; ++col)
        {
            dst.data[row][col] = complexToHalf2Bits(src[row][col]);
        }
    }
    return dst;
}

/** Pack a real-valued matrix into half-precision bit patterns.
 * @param[in] src Source matrix of floating-point values.
 * @return Half-precision bit patterns preserving the source row and column order.
 */
template <std::size_t Rows, std::size_t Cols>
constexpr StaticMatrix<uint16_t, Rows, Cols> packHalf(const float (&src)[Rows][Cols])
{
    StaticMatrix<uint16_t, Rows, Cols> dst{};
    for(std::size_t row = 0; row < Rows; ++row)
    {
        for(std::size_t col = 0; col < Cols; ++col)
        {
            dst.data[row][col] = floatToHalfBits(src[row][col]);
        }
    }
    return dst;
}

} // namespace cuphy

#endif // CUPHY_STATIC_COEFFICIENTS_HPP
