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

#ifndef CUPHY_HALF_UTILS_HPP
#define CUPHY_HALF_UTILS_HPP

#include <cuda/std/bit>

#include <cstdint>

namespace cuphy
{

/**
 * Convert a single-precision floating-point value to its IEEE 754 half representation.
 *
 * @param[in] value Single-precision floating-point value to convert.
 * @return The IEEE 754 half-precision bit representation of @p value.
 */
constexpr uint16_t floatToHalfBits(float value)
{
    const uint32_t bits = cuda::std::bit_cast<uint32_t>(value);
    const uint32_t sign = (bits >> 16) & 0x8000;
    const uint32_t abs  = bits & 0x7FFFFFFF;

    if(abs >= 0x7F800000)
    {
        return static_cast<uint16_t>(sign | ((abs > 0x7F800000) ? 0x7E00 : 0x7C00));
    }
    if(abs > 0x477FEFFF)
    {
        return static_cast<uint16_t>(sign | 0x7C00);
    }
    if(abs < 0x38800000)
    {
        if(abs < 0x33000000)
        {
            return static_cast<uint16_t>(sign);
        }

        const uint32_t mantissa = (abs & 0x007FFFFF) | 0x00800000;
        const uint32_t shift    = 113 - (abs >> 23);
        const uint32_t rounded  =
            (mantissa + ((1U << (shift + 12)) - 1) + ((mantissa >> (shift + 13)) & 1)) >> (shift + 13);
        return static_cast<uint16_t>(sign | rounded);
    }

    const uint32_t rounded = abs + 0xFFF + ((abs >> 13) & 1);
    return static_cast<uint16_t>(sign | ((rounded - 0x38000000) >> 13));
}

} // namespace cuphy

#endif // CUPHY_HALF_UTILS_HPP
