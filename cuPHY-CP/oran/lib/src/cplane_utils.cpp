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

#include <array>
#include <cstdint>
#include <system_error>

#include <aerial-fh-driver/oran.hpp>

#include <tl/expected.hpp>

#include "oran/cplane_utils.hpp"
#include "oran/oran_errors.hpp"
#include "oran_log.hpp"

namespace aerial::oran {

tl::expected<std::uint16_t, std::error_code>
get_cmsg_common_hdr_size(const std::uint8_t section_type) {
    static constexpr std::array<std::uint16_t, 6> COMMON_HDR_SIZES = {
            sizeof(oran_cmsg_sect0_common_hdr), // Section Type 0
            sizeof(oran_cmsg_sect1_common_hdr), // Section Type 1
            std::uint16_t{0},                   // Section Type 2 (not supported)
            sizeof(oran_cmsg_sect3_common_hdr), // Section Type 3
            std::uint16_t{0},                   // Section Type 4 (not supported)
            sizeof(oran_cmsg_sect5_common_hdr), // Section Type 5
    };

    if (section_type >= COMMON_HDR_SIZES.size()) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Section type {} is out of bounds (max {})",
                section_type,
                COMMON_HDR_SIZES.size() - 1);
        return tl::unexpected(make_error_code(OranErrc::UnsupportedSectionType));
    }

    const auto size = COMMON_HDR_SIZES.at(section_type);
    if (size == 0) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Section type {} is not supported",
                section_type);
        return tl::unexpected(make_error_code(OranErrc::UnsupportedSectionType));
    }

    return size;
}

tl::expected<std::uint16_t, std::error_code>
get_cmsg_section_size(const std::uint8_t section_type) {
    static constexpr std::array<std::uint16_t, 6> SECTION_SIZES = {
            sizeof(oran_cmsg_sect0), // Section Type 0
            sizeof(oran_cmsg_sect1), // Section Type 1
            std::uint16_t{0},        // Section Type 2 (not supported)
            sizeof(oran_cmsg_sect3), // Section Type 3
            std::uint16_t{0},        // Section Type 4 (not supported)
            sizeof(oran_cmsg_sect5), // Section Type 5
    };

    if (section_type >= SECTION_SIZES.size()) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Section type {} is out of bounds (max {})",
                section_type,
                SECTION_SIZES.size() - 1);
        return tl::unexpected(make_error_code(OranErrc::UnsupportedSectionType));
    }

    const auto size = SECTION_SIZES.at(section_type);
    if (size == 0) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Section type {} is not supported",
                section_type);
        return tl::unexpected(make_error_code(OranErrc::UnsupportedSectionType));
    }

    return size;
}

} // namespace aerial::oran
