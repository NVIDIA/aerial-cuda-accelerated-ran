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

#ifndef AERIAL_ORAN_ORAN_BUF_HPP
#define AERIAL_ORAN_ORAN_BUF_HPP

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <system_error>

#include <gsl-lite/gsl-lite.hpp>

#include "aerial/casts/casts.hpp"

namespace aerial::oran {

/**
 * Concept for types usable as packet buffers in C-Plane message preparation
 */
template <typename T>
concept CPlaneBuffer = requires(
        T &buf,
        const T &cbuf,
        std::size_t n,
        std::uint64_t ts,
        const void *ext_ptr,
        std::size_t ext_len) {
    { buf.data() } -> std::same_as<std::uint8_t *>;
    { cbuf.data() } -> std::same_as<const std::uint8_t *>;
    { cbuf.size() } -> std::convertible_to<std::size_t>;
    { cbuf.capacity() } -> std::convertible_to<std::size_t>;
    { buf.set_size(n) };
    { buf.set_chained_size(n, n) };
    { buf.set_timestamp(ts) };
    { buf.clear_flags() };
    { buf.attach_external(ext_ptr, ext_len) } -> std::same_as<std::error_code>;
    { buf.attach_padding(ext_len) } -> std::same_as<std::error_code>;
};

/// Concept for types providing mutable byte data with capacity
template <typename T>
concept MutableBufData = requires(T &b) {
    { b.data() } -> std::same_as<std::uint8_t *>;
    { b.capacity() } -> std::convertible_to<std::size_t>;
};

/// Concept for types providing const byte data with capacity
template <typename T>
concept ConstBufData = requires(const T &b) {
    { b.data() } -> std::same_as<const std::uint8_t *>;
    { b.capacity() } -> std::convertible_to<std::size_t>;
};

/**
 * Typed access to buffer data
 * @tparam T Target type
 * @param[in] buf Buffer to access
 * @return Pointer to buffer data cast as type T
 */
template <typename T, MutableBufData Buf> [[nodiscard]] T *data_as(Buf &buf) {
    gsl_Expects(sizeof(T) <= buf.capacity());
    return aerial::casts::assume_cast<T>(buf.data());
}

/**
 * Typed access at byte offset
 * @tparam T Target type
 * @param[in] buf Buffer to access
 * @param[in] offset Byte offset into buffer
 * @return Pointer to buffer data at offset cast as type T
 */
template <typename T, MutableBufData Buf>
[[nodiscard]] T *data_at_offset(Buf &buf, const std::size_t offset) {
    gsl_Expects(offset + sizeof(T) <= buf.capacity());
    const auto byte_offset = gsl_lite::narrow_cast<std::ptrdiff_t>(offset);
    return aerial::casts::assume_cast<T>(std::next(buf.data(), byte_offset));
}

/**
 * Typed access at byte offset (const)
 * @tparam T Target type
 * @param[in] buf Buffer to access
 * @param[in] offset Byte offset into buffer
 * @return Const pointer to buffer data at offset cast as type T
 */
template <typename T, ConstBufData Buf>
[[nodiscard]] const T *data_at_offset(const Buf &buf, const std::size_t offset) {
    gsl_Expects(offset + sizeof(T) <= buf.capacity());
    const auto byte_offset = gsl_lite::narrow_cast<std::ptrdiff_t>(offset);
    return aerial::casts::assume_cast<T>(std::next(buf.data(), byte_offset));
}

} // namespace aerial::oran

#endif // AERIAL_ORAN_ORAN_BUF_HPP
