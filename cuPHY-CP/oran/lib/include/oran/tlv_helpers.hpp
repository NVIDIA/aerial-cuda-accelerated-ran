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

#ifndef AERIAL_ORAN_TLV_HELPERS_HPP
#define AERIAL_ORAN_TLV_HELPERS_HPP

#include <cstddef>
#include <cstring>
#include <span>
#include <string>
#include <string_view>

#include <scf_5g_fapi.h>

#include <fmt/format.h>
#include <tl/expected.hpp>

#include "aerial/casts/casts.hpp"
#include "oran/oran_export.hpp"

namespace aerial::oran {

/// Result of validating a TLV header in a buffer.
/// Header fields are copied via memcpy to avoid misaligned access UB when the
/// TLV sits at an odd byte offset within a packed wire buffer.
struct TlvValidation final {
    std::uint16_t tag{};        //!< TLV tag (copied from header)
    std::uint16_t length{};     //!< TLV value length in bytes (copied from header)
    const std::byte *val_ptr{}; //!< Pointer to TLV value payload (val[0])
    std::size_t tlv_size{};     //!< Total TLV size (header + padded value)
};

/**
 * Validate TLV header fits in buffer and compute its size
 *
 * @param[in] buffer TLV buffer span
 * @param[in] offset Current offset into buffer
 * @param[in] body_len Total buffer length
 * @return TlvValidation on success, error string if bounds check fails
 */
[[nodiscard]] ORAN_EXPORT tl::expected<TlvValidation, std::string>
validate_tlv_header(std::span<const std::byte> buffer, std::size_t offset, std::size_t body_len);

/**
 * Extract value from a validated TLV
 *
 * @tparam T Type to extract from TLV value field
 * @param[in] tlv Validated TLV (header fields already copied safely)
 * @param[in] tag_name Name of the TLV tag for error messages
 * @return Extracted value on success, error string if length is insufficient
 */
template <typename T>
[[nodiscard]] tl::expected<T, std::string>
validated_tlv_value(const TlvValidation &tlv, std::string_view tag_name) {
    if (tlv.length < sizeof(T)) {
        return tl::unexpected(
                fmt::format("{} length {} too small for {}", tag_name, tlv.length, sizeof(T)));
    }
    T result{};
    std::memcpy(&result, tlv.val_ptr, sizeof(T));
    return result;
}

} // namespace aerial::oran

#endif // AERIAL_ORAN_TLV_HELPERS_HPP
