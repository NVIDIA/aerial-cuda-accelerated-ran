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
#include <optional>
#include <span>
#include <system_error>

#include <aerial-fh-driver/oran.hpp>

#include <tl/expected.hpp>

#include "oran/cplane_utils.hpp"
#include "oran/oran_errors.hpp"
#include "oran/ulpi_ext_utils.hpp"

namespace aerial::oran {

namespace {

constexpr unsigned BITS_PER_BYTE = 8U;             //!< Shift that moves one byte
constexpr std::uint16_t LOW_BYTE_MASK = 0xFFU;     //!< Low 8 bits of a 16-bit value
constexpr std::uint16_t LAST_PRB_HIGH_MASK = 0x1U; //!< SE24 lastPrb bit 8 (9-bit field)

struct WireWriter final {
    std::span<std::uint8_t> buf;
    std::size_t offset{};
    bool overflow{};

    void write(const void *src, const std::size_t nbytes) noexcept {
        if (overflow || (offset + nbytes) > buf.size()) {
            overflow = true;
            return;
        }
        std::memcpy(buf.data() + offset, src, nbytes);
        offset += nbytes;
    }
};

[[nodiscard]] std::error_code
validate_layers(const UlpiLayerTable &layers, const std::uint8_t min_layers) noexcept {
    if (layers.num_layers < min_layers ||
        layers.num_layers > static_cast<std::uint8_t>(MAX_ULPI_LAYERS)) {
        return make_error_code(OranErrc::InvalidParameter);
    }
    for (std::uint8_t i = 0; i < layers.num_layers; ++i) {
        const auto &layer = layers.layers.at(i);
        if (layer.port_list_index == 0U ||
            layer.port_list_index > static_cast<std::uint8_t>(MAX_ULPI_LAYERS)) {
            return make_error_code(OranErrc::InvalidParameter);
        }
        if (layer.ue_id >
            ULPI_UEID_MAX) { // also rejects the non-UE sentinel, which is above the max
            return make_error_code(OranErrc::InvalidParameter);
        }
        static constexpr std::uint8_t MAX_DMRS_PORT = 31;
        if (layer.dmrs_port_number > MAX_DMRS_PORT) {
            return make_error_code(OranErrc::InvalidParameter);
        }
    }
    return {};
}

void pad_and_finish(
        WireWriter &writer, const std::size_t padded_body_bytes, std::uint8_t &out_size) noexcept {
    const std::uint8_t zero{};
    while (!writer.overflow && writer.offset < padded_body_bytes) {
        writer.write(&zero, 1U);
    }
    out_size = static_cast<std::uint8_t>(writer.offset);
}

void populate_ulpi_ext_hdr(
        oran_cmsg_ext_hdr &hdr, const bool more_follow, const std::uint8_t ext_type) noexcept {
    // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access) - oran.hpp Bitfield packed-union wire
    // format
    hdr.extType = ext_type;
    hdr.ef = more_follow ? 1U : 0U;
    // NOLINTEND(cppcoreguidelines-pro-type-union-access)
}

} // namespace

std::optional<std::uint16_t> try_allocate_ulpi_base_ue_id(
        const std::uint16_t ue_index,
        const std::uint8_t layer_bits_configured,
        const std::uint16_t max_num_ues_supported) noexcept {
    const auto layer_bits =
            layer_bits_configured != 0U ? layer_bits_configured : ULPI_DEFAULT_UEID_LAYER_BITS;
    if (layer_bits >= ULPI_UEID_BITS) {
        return std::nullopt;
    }
    if (max_num_ues_supported != 0U && ue_index >= max_num_ues_supported) {
        return std::nullopt;
    }
    const auto shifted = static_cast<std::uint32_t>(ue_index) << layer_bits;
    // Reject any base whose largest layer suffix would reach the sentinel: callers derive
    // per-layer ids as `base | layer`, so the whole `[base, base | max_suffix]` span must
    // stay within ULPI_UEID_MAX.
    const auto max_layer_suffix = (std::uint32_t{1} << layer_bits) - 1U;
    if (shifted > static_cast<std::uint32_t>(ULPI_UEID_MAX) - max_layer_suffix) {
        return std::nullopt;
    }
    return static_cast<std::uint16_t>(shifted);
}

void configure_ulpi_ext_headers(
        oran_cmsg_ext_hdr &ext10_hdr, oran_cmsg_ext_hdr &ext24_hdr, const bool has_se10) noexcept {
    if (has_se10) {
        populate_ulpi_ext_hdr(ext10_hdr, true, ORAN_CMSG_SECTION_EXT_TYPE_10);
    } else {
        ext10_hdr = {};
    }
    populate_ulpi_ext_hdr(ext24_hdr, false, ORAN_CMSG_SECTION_EXT_TYPE_24);
}

tl::expected<void, std::error_code>
populate_se10(UlpiExt10Wire &out, const UlpiLayerTable &layers) noexcept {
    out = {};
    if (layers.num_layers < 2U) {
        return tl::unexpected(make_error_code(OranErrc::Ext10BuildFailed));
    }
    if (const auto ec = validate_layers(layers, 2U); ec) {
        return tl::unexpected(make_error_code(OranErrc::Ext10BuildFailed));
    }

    const auto unpadded = se10_unpadded_bytes(layers.num_layers);
    const auto padded = padded_extension_bytes(unpadded);
    const auto body_bytes = padded - sizeof(oran_cmsg_ext_hdr);
    if (body_bytes > out.data.size()) {
        return tl::unexpected(make_error_code(OranErrc::Ext10BuildFailed));
    }

    oran_cmsg_sect_ext_type_10 common{};
    common.extLen = extension_ext_len(unpadded);
    // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access) - oran.hpp Bitfield packed-union wire
    // format
    common.beamGroupType = ORAN_CMSG_SECT_EXT_TYPE_10_BEAM_GROUP_TYPE_11;
    common.numPortc = layers.num_layers;
    // NOLINTEND(cppcoreguidelines-pro-type-union-access)

    oran_cmsg_sect_ext_type_10_bgt11 prefix{};
    prefix.firstPortListIndex = layers.layers.at(0).port_list_index;

    WireWriter writer{
            .buf = std::span{out.data.data(), body_bytes},
    };
    writer.write(&common, sizeof(common));
    writer.write(&prefix, sizeof(prefix));
    for (std::uint8_t i = 1; i < layers.num_layers; ++i) {
        oran_cmsg_sect_ext_type_10_bgt11_member member{};
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access) - Bitfield union
        member.reserved = 0;
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access) - Bitfield union
        member.beamIdOrUeId = layers.layers.at(i).ue_id;
        member.portListIndex = layers.layers.at(i).port_list_index;
        writer.write(&member, sizeof(member));
    }
    pad_and_finish(writer, body_bytes, out.size);
    if (writer.overflow) {
        out = {};
        return tl::unexpected(make_error_code(OranErrc::Ext10BuildFailed));
    }
    return {};
}

tl::expected<void, std::error_code> populate_se24(
        UlpiExt24Wire &out, const UlpiLayerTable &layers, const UlpiExt24Config &config) noexcept {
    out = {};
    if (const auto ec = validate_layers(layers, 1U); ec) {
        return tl::unexpected(make_error_code(OranErrc::Ext24BuildFailed));
    }

    static constexpr std::uint16_t MAX_PRB_9BIT = 511;
    static constexpr std::uint16_t DMRS_SYMBOL_MASK_MAX = 0x3FFF;
    if (config.nscid > 1U || config.dmrs_symbol_mask > DMRS_SYMBOL_MASK_MAX ||
        config.first_prb > MAX_PRB_9BIT || config.last_prb > MAX_PRB_9BIT ||
        config.first_prb > config.last_prb) {
        return tl::unexpected(make_error_code(OranErrc::Ext24BuildFailed));
    }

    const auto unpadded = se24_unpadded_bytes(layers.num_layers);
    const auto padded = padded_extension_bytes(unpadded);
    const auto body_bytes = padded - sizeof(oran_cmsg_ext_hdr);
    if (body_bytes > out.data.size()) {
        return tl::unexpected(make_error_code(OranErrc::Ext24BuildFailed));
    }

    oran_cmsg_sect_ext_type_24 hdr{};
    hdr.extLen = extension_ext_len(unpadded);
    // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access) - oran.hpp Bitfield packed-union wire
    // format
    hdr.aIpnPerSym = 0;
    hdr.antDmrsSnr = 0;
    hdr.reserved = 0;
    hdr.userGroupSize = 0;
    // NOLINTEND(cppcoreguidelines-pro-type-union-access)
    hdr.userGroupId = 0;

    const auto &lead_layer = layers.layers.at(0);
    oran_cmsg_sect_ext_type_24_entry_type_2 lead{};
    // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access) - oran.hpp Bitfield packed-union wire
    // format
    lead.entryType = ORAN_CMSG_SECT_EXT_TYPE_24_ENTRY_TYPE_2;
    lead.dmrsPortNumber = lead_layer.dmrs_port_number;
    lead.ueIdReset = ULPI_SE24_UE_ID_RESET;
    lead.posMeas = 0;
    lead.dmrsSymbolMask = config.dmrs_symbol_mask;
    // NOLINTEND(cppcoreguidelines-pro-type-union-access)
    lead.scrambling = cpu_to_be_16(config.scrambling);
    // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access) - oran.hpp Bitfield packed-union wire
    // format
    lead.nscid = config.nscid;
    lead.dType = 0;
    lead.cdmWithoutData = ULPI_SE24_CDM_WITHOUT_DATA;
    lead.lambda = 0;
    lead.firstPrb = config.first_prb;
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access) oran.hpp Bitfield packed-union wire
    // format
    lead.lastPrbHigh = static_cast<std::uint8_t>(
            (static_cast<std::uint32_t>(config.last_prb) >> BITS_PER_BYTE) & LAST_PRB_HIGH_MASK);
    // NOLINTEND(cppcoreguidelines-pro-type-union-access)
    // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access) - oran.hpp Bitfield packed-union wire
    // format
    lead.lastPrbLow = static_cast<std::uint8_t>(config.last_prb & LOW_BYTE_MASK);
    lead.numUeSym = 0;
    lead.reservedNumUeSym = 0;
    lead.reservedTail = 0;
    // NOLINTEND(cppcoreguidelines-pro-type-union-access)

    WireWriter writer{
            .buf = std::span{out.data.data(), body_bytes},
    };
    writer.write(&hdr, sizeof(hdr));
    writer.write(&lead, sizeof(lead));
    for (std::uint8_t i = 1; i < layers.num_layers; ++i) {
        oran_cmsg_sect_ext_type_24_entry_type_0_1 cont{};
        // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access) - oran.hpp Bitfield packed-union
        // wire format
        cont.entryType = ORAN_CMSG_SECT_EXT_TYPE_24_ENTRY_TYPE_1;
        cont.dmrsPortNumber = layers.layers.at(i).dmrs_port_number;
        // NOLINTEND(cppcoreguidelines-pro-type-union-access)
        writer.write(&cont, sizeof(cont));
    }
    pad_and_finish(writer, body_bytes, out.size);
    if (writer.overflow) {
        out = {};
        return tl::unexpected(make_error_code(OranErrc::Ext24BuildFailed));
    }
    return {};
}

} // namespace aerial::oran
