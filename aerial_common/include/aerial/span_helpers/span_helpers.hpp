// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef AERIAL_SPAN_HELPERS_HPP
#define AERIAL_SPAN_HELPERS_HPP

#include <cstddef>
#include <span>

#include <gsl-lite/gsl-lite.hpp>

#include "aerial/casts/casts.hpp"

namespace aerial::span_helpers {

/**
 * Create a byte span from a raw pointer and length
 *
 * @param[in] ptr Raw pointer to data
 * @param[in] length Length of the data in bytes
 * @return Byte span over the data
 */
[[nodiscard]] inline std::span<std::byte> make_buffer_span(void *ptr, const std::size_t length)
{
    gsl_Expects(ptr != nullptr || length == 0);
    return std::span<std::byte>{aerial::casts::assume_cast<std::byte>(ptr), length};
}

/**
 * Create a const byte span from a raw pointer and length
 *
 * @param[in] ptr Raw pointer to data
 * @param[in] length Length of the data in bytes
 * @return Const byte span over the data
 */
[[nodiscard]] inline std::span<const std::byte>
make_const_buffer_span(const void *ptr, const std::size_t length)
{
    gsl_Expects(ptr != nullptr || length == 0);
    return std::span<const std::byte>{aerial::casts::assume_cast<const std::byte>(ptr), length};
}

} // namespace aerial::span_helpers

#endif // AERIAL_SPAN_HELPERS_HPP
