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

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>

#include <scf_5g_fapi.h>

#include <fmt/format.h>
#include <tl/expected.hpp>

#include "aerial/casts/casts.hpp"
#include "oran/tlv_helpers.hpp"

namespace aerial::oran {

tl::expected<TlvValidation, std::string>
validate_tlv_header(std::span<const std::byte> buffer, std::size_t offset, std::size_t body_len) {
    using aerial::casts::assume_cast;

    if (offset > body_len || offset > buffer.size()) {
        return tl::unexpected(fmt::format(
                "TLV offset {} exceeds bounds (body_len={}, buffer_size={})",
                offset,
                body_len,
                buffer.size()));
    }

    const std::size_t remaining = body_len - offset;
    if (remaining < sizeof(scf_fapi_tl_t)) {
        return tl::unexpected(fmt::format(
                "TLV buffer truncated: {} bytes remaining, need {} for header",
                remaining,
                sizeof(scf_fapi_tl_t)));
    }

    // Read tag/length via memcpy to avoid misaligned access UB
    const auto *raw = buffer.subspan(offset).data();
    std::uint16_t tag{};
    std::uint16_t length{};
    std::memcpy(&tag, raw, sizeof(tag));
    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    std::memcpy(&length, raw + sizeof(tag), sizeof(length));

    const std::size_t tlv_size =
            sizeof(scf_fapi_tl_t) + ((static_cast<std::size_t>(length) + 3) / 4) * 4;

    if (tlv_size > remaining) {
        return tl::unexpected(fmt::format(
                "TLV size {} exceeds remaining buffer {} at offset {}",
                tlv_size,
                remaining,
                offset));
    }

    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    const auto *val_ptr = raw + sizeof(scf_fapi_tl_t);
    return TlvValidation{.tag = tag, .length = length, .val_ptr = val_ptr, .tlv_size = tlv_size};
}

} // namespace aerial::oran
