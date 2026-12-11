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

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

#include <aerial-fh-driver/oran.hpp>
#include <scf_5g_fapi.h>

#include <fmt/format.h>
#include <tl/expected.hpp>

#include "aerial/casts/casts.hpp"
#include "aerial/span_helpers/span_helpers.hpp"
#include "oran/bfw_store.hpp"
#include "oran/bfw_utils.hpp"
#include "oran/cplane_types.hpp"
#include "oran/csi_rs_utils.hpp"
#include "oran/fapi_to_cplane.hpp"
#include "oran/oran_errors.hpp"
#include "oran/pmi_beam_utils.hpp"
#include "oran/tlv_helpers.hpp"
#include "oran_log.hpp"

namespace aerial::oran {

namespace {

// Shared between pack_ext11_flags/pack_ext_len and extract()
constexpr std::size_t EXT11_FLAGS_STRUCT_OFFSET = 2;
constexpr std::size_t EXT11_FLAGS_SIZE = 2;
constexpr std::size_t BFWCOMPHDR_BYTE_OFFSET = 5;
constexpr unsigned BE16_HIGH_BYTE_SHIFT = 8U;
constexpr std::uint8_t BE16_LOW_BYTE_MASK = 0xFFU;
constexpr std::uint8_t BITS_PER_BYTE = 8U;
// Mirror cuPHY's chained dynamic beam-ID reservation:
// CUPHY_BFW_N_MAX_PRB_GRPS = ceil(MAX_N_PRBS_SUPPORTED / CUPHY_BFW_MIN_PRB_GRP_SIZE).
// The chained IQ buffer may contain fewer PRGs for a narrow allocation, but
// beam IDs reserve the full per-layer stride so later layers match kernel/RU
// expectations.
constexpr std::uint16_t DYNAMIC_BFW_MIN_PRB_GROUP_SIZE = 2;
constexpr std::uint16_t DYNAMIC_BFW_RESERVED_PRB_GROUPS_PER_LAYER = static_cast<std::uint16_t>(
        (MAX_PRBS_FR1_100MHZ + DYNAMIC_BFW_MIN_PRB_GROUP_SIZE - 1U) /
        DYNAMIC_BFW_MIN_PRB_GROUP_SIZE);

struct ChainedDynamicBeamBaseParams final {
    std::uint8_t layer_index{};
    std::uint16_t start_prbc{};
    std::uint16_t num_prg_bundles{};
    std::uint16_t dynamic_beam_id_start{};
    std::uint16_t dynamic_beam_id_end{};
};

/// Wire numBundPrb (PRBs per bundle): the PRG size capped at the section span and
/// the 8-bit field max. When the PRG is wider than 255, the section is tiled into
/// ceil(num_prbc/255) bundles that all reference that single wide PRG.
[[nodiscard]] std::uint16_t
wire_num_bund_prb(const std::uint16_t num_prbc, const std::uint16_t prg_size) {
    static constexpr std::uint16_t MAX_NUM_BUND_PRB = 255;
    const auto bundle = (prg_size > 0 && prg_size < num_prbc) ? prg_size : num_prbc;
    return std::min(bundle, MAX_NUM_BUND_PRB);
}

/// Number of ext11 bundles tiling the section: ceil(num_prbc / numBundPrb).
[[nodiscard]] std::uint16_t
wire_num_bundles(const std::uint16_t num_prbc, const std::uint16_t prg_size) {
    const auto bund_prb = wire_num_bund_prb(num_prbc, prg_size);
    return (bund_prb == 0) ? std::uint16_t{0}
                           : static_cast<std::uint16_t>((num_prbc + bund_prb - 1) / bund_prb);
}

/// Pack ext11 header bytes 3-4 (disableBFWs, RAD, numBundPrb).
void pack_ext11_flags(
        std::array<std::uint8_t, BfwExt11Wire::HEADER_SIZE> &header,
        const std::uint16_t num_prbc,
        const std::uint16_t prg_size) {
    oran_cmsg_sect_ext_type_11 ext_hdr{};
    // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
    ext_hdr.disableBFWs = 0;
    ext_hdr.RAD = 0;
    ext_hdr.reserved = 0;
    ext_hdr.numBundPrb = static_cast<std::uint8_t>(wire_num_bund_prb(num_prbc, prg_size));
    // NOLINTEND(cppcoreguidelines-pro-type-union-access)
    // ext_hdr is [extLen(2)][flags(1)][numBundPrb(1)]. Write flags+numBundPrb
    // (struct offset 2-3) into header bytes 3-4.
    std::array<std::uint8_t, sizeof(oran_cmsg_sect_ext_type_11)> ext_bytes{};
    std::memcpy(ext_bytes.data(), &ext_hdr, sizeof(ext_hdr));
    std::memcpy(&header[3], &ext_bytes[EXT11_FLAGS_STRUCT_OFFSET], EXT11_FLAGS_SIZE);
}

/// Pack ext11 header byte 5 (bfwCompHdr).
void pack_comp_hdr(
        std::array<std::uint8_t, BfwExt11Wire::HEADER_SIZE> &header,
        const std::uint8_t comp_meth,
        const std::uint8_t bfw_iq_bitwidth) {
    oran_cmsg_sect_ext_type_11_disableBFWs_0_bfwCompHdr comp_hdr{};
    // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
    comp_hdr.bfwCompMeth = comp_meth;
    comp_hdr.bfwIqWidth = bfw_iq_bitwidth;
    // NOLINTEND(cppcoreguidelines-pro-type-union-access)
    std::memcpy(&header[BFWCOMPHDR_BYTE_OFFSET], &comp_hdr, 1);
}

/// Write extLen (big-endian uint16) into header bytes 1-2.
void pack_ext_len(
        std::array<std::uint8_t, BfwExt11Wire::HEADER_SIZE> &header, const std::uint16_t raw_len) {
    const auto padding = oran_cmsg_se11_disableBFWs_0_padding_bytes(raw_len);
    const auto ext_len_words = static_cast<std::uint16_t>((raw_len + padding) >> 2U);
    header[1] = static_cast<std::uint8_t>(ext_len_words >> BE16_HIGH_BYTE_SHIFT);
    header[2] = static_cast<std::uint8_t>(ext_len_words & BE16_LOW_BYTE_MASK);
}

[[nodiscard]] tl::expected<BfwDbtPduConfig, std::string> make_dbt_pdu_config_from_payload(
        const std::span<const std::uint8_t> payload, const std::string_view source) {
    static constexpr std::size_t DBT_HDR_SIZE = 2 * sizeof(std::uint16_t);
    static constexpr std::size_t IQ_PAIR_BYTES = 2 * sizeof(std::int16_t);

    if (payload.size() < DBT_HDR_SIZE) {
        return tl::unexpected(fmt::format(
                "{} too short: length={}, need at least {}", source, payload.size(), DBT_HDR_SIZE));
    }

    std::uint16_t num_dig_beams{};
    std::uint16_t num_txrus{};
    std::memcpy(&num_dig_beams, payload.data(), sizeof(num_dig_beams));
    std::memcpy(&num_txrus, payload.subspan(sizeof(num_dig_beams)).data(), sizeof(num_txrus));

    const auto per_beam_bytes =
            sizeof(std::uint16_t) + static_cast<std::uint64_t>(num_txrus) * IQ_PAIR_BYTES;
    const auto payload_needed_wide = static_cast<std::uint64_t>(num_dig_beams) * per_beam_bytes;
    if (payload_needed_wide > std::numeric_limits<std::size_t>::max() - DBT_HDR_SIZE) {
        return tl::unexpected(fmt::format(
                "{} payload size overflows size_t (numDigBeams={}, numTXRUs={})",
                source,
                num_dig_beams,
                num_txrus));
    }

    const auto required_size = DBT_HDR_SIZE + static_cast<std::size_t>(payload_needed_wide);
    if (payload.size() < required_size) {
        return tl::unexpected(fmt::format(
                "{} length {} < required {} (numDigBeams={}, numTXRUs={})",
                source,
                payload.size(),
                required_size,
                num_dig_beams,
                num_txrus));
    }

    NVLOGD_FMT(
            log_tag::FAPI,
            "  DBT: source={}, numDigBeams={}, numTXRUs={}",
            source,
            num_dig_beams,
            num_txrus);

    return BfwDbtPduConfig{.payload = std::vector<std::uint8_t>{payload.begin(), payload.end()}};
}

[[nodiscard]] tl::expected<bool, std::string> append_out_of_line_dbt_if_present(
        BfwDbtConfig &out,
        const std::span<const std::uint8_t> data_buf,
        const bool already_consumed) {
    if (data_buf.empty()) {
        return tl::unexpected("CONFIG.request zero-length DBT TLV requires non-empty data_buf");
    }
    if (already_consumed) {
        return tl::unexpected(
                "CONFIG.request has multiple zero-length DBT TLVs sharing one data_buf");
    }

    auto pdu = make_dbt_pdu_config_from_payload(data_buf, "CONFIG.request data_buf DBT");
    if (!pdu.has_value()) {
        return tl::unexpected(std::move(pdu).error());
    }
    out.pdus.push_back(std::move(*pdu));
    return true;
}

} // namespace

tl::expected<std::uint16_t, std::error_code>
dynamic_bfw_source_prg_offset(const DynamicBfwSource &source, const std::uint16_t start_prbc) {
    if (source.prg_size == 0) {
        NVLOGE_FMT(log_tag::CPLANE, AERIAL_ORAN_FH_EVENT, "DynamicBfwSource::prg_size is zero");
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }
    if (start_prbc < source.start_prb) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "start_prbc ({}) < DynamicBfwSource::start_prb ({})",
                start_prbc,
                source.start_prb);
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }

    // Floor: mux and MTU splits can start inside a PRG.
    const auto delta_prb = static_cast<std::uint32_t>(start_prbc - source.start_prb);
    return static_cast<std::uint16_t>(delta_prb / source.prg_size);
}

std::error_code BfwExt11Wire::populate_static(
        const std::uint16_t num_prbc,
        const std::uint16_t prg_size, // NOLINT(bugprone-easily-swappable-parameters)
        const std::uint8_t bfw_iq_bitwidth,
        const std::uint16_t iq_size) {

    if (num_prbc == 0) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "BfwExt11Wire::populate_static: num_prbc is zero");
        return make_error_code(OranErrc::InvalidParameter);
    }

    header[0] = ORAN_CMSG_SECTION_EXT_TYPE_11;
    pack_ext11_flags(header, num_prbc, prg_size);
    pack_comp_hdr(
            header,
            static_cast<std::uint8_t>(UserDataBFWCompressionMethod::NO_COMPRESSION),
            bfw_iq_bitwidth);

    num_bundles = wire_num_bundles(num_prbc, prg_size);

    static constexpr std::size_t BUNDLE_HDR_SIZE =
            sizeof(oran_cmsg_sect_ext_type_11_disableBFWs_0_bundle_uncompressed);
    const auto raw_len =
            static_cast<std::uint16_t>(HEADER_SIZE + (BUNDLE_HDR_SIZE + iq_size) * num_bundles);
    pack_ext_len(header, raw_len);

    bfw_iq = nullptr;
    bfw_iq_size = iq_size;
    static_bfw = true;
    bfw_source_index = std::nullopt;
    return std::error_code{};
}

void BfwExt11Wire::populate_dynamic(
        const std::uint16_t num_prbc,
        const std::uint16_t prg_size, // NOLINT(bugprone-easily-swappable-parameters)
        const std::uint8_t bfw_iq_bitwidth,
        const std::uint16_t iq_size,
        const std::uint16_t num_prg_bundles,
        const std::uint16_t source_index) noexcept {

    header[0] = ORAN_CMSG_SECTION_EXT_TYPE_11;
    pack_ext11_flags(header, num_prbc, prg_size);
    pack_comp_hdr(
            header,
            static_cast<std::uint8_t>(UserDataBFWCompressionMethod::BLOCK_FLOATING_POINT),
            bfw_iq_bitwidth);

    // numBundPrb is 8 bits. A single PRG wider than 255 is tiled into
    // ceil(num_prbc/255) wire bundles that repeat that PRG. Callers pass
    // the source PRG count (1 for a 273-PRB PRG). Two PRGs of 256 stay on
    // their own bundles; the tile at PRB 255 must not reread PRG 0.
    const auto tiled_bundles = wire_num_bundles(num_prbc, prg_size);
    const auto bundles_on_wire = std::max(num_prg_bundles, tiled_bundles);

    static constexpr std::size_t BUNDLE_HDR_SIZE =
            sizeof(oran_cmsg_sect_ext_type_11_disableBFWs_0_bfp_compressed_bundle_hdr);
    const auto raw_len =
            static_cast<std::uint16_t>(HEADER_SIZE + (BUNDLE_HDR_SIZE + iq_size) * bundles_on_wire);
    pack_ext_len(header, raw_len);

    bfw_iq = nullptr;
    bfw_iq_size = iq_size;
    num_bundles = bundles_on_wire;
    static_bfw = false;
    static_bfw_prg_size = prg_size;
    static_bfw_num_prgs = num_prg_bundles;
    bfw_source_index = source_index;
}

BfwExt11Wire::HeaderFields BfwExt11Wire::extract() const noexcept {
    static constexpr std::uint8_t EXT_TYPE_MASK = 0x7FU;
    const auto ext_type = static_cast<std::uint8_t>(header[0] & EXT_TYPE_MASK);
    const auto ext_len = static_cast<std::uint16_t>(
            (static_cast<unsigned>(header[1]) << BE16_HIGH_BYTE_SHIFT) | header[2]);

    oran_cmsg_sect_ext_type_11 ext_hdr{};
    std::array<std::uint8_t, sizeof(oran_cmsg_sect_ext_type_11)> ext_bytes{};
    std::memcpy(&ext_bytes[EXT11_FLAGS_STRUCT_OFFSET], &header[3], EXT11_FLAGS_SIZE);
    std::memcpy(&ext_hdr, ext_bytes.data(), sizeof(ext_hdr));

    // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
    const bool disable = ext_hdr.disableBFWs.get() != 0;
    const auto rad = ext_hdr.RAD.get();
    const auto num_bund_prb = ext_hdr.numBundPrb;
    // NOLINTEND(cppcoreguidelines-pro-type-union-access)

    oran_cmsg_sect_ext_type_11_disableBFWs_0_bfwCompHdr comp_hdr{};
    std::memcpy(&comp_hdr, &header[BFWCOMPHDR_BYTE_OFFSET], 1);

    // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
    return {.ext_type = ext_type,
            .ext_len_words = ext_len,
            .disable_bfws = disable,
            .rad = rad,
            .num_bund_prb = num_bund_prb,
            .bfw_comp_meth = comp_hdr.bfwCompMeth.get(),
            .bfw_iq_width = comp_hdr.bfwIqWidth.get()};
    // NOLINTEND(cppcoreguidelines-pro-type-union-access)
}

tl::expected<BfwDbtConfig, std::string> make_bfw_dbt_config(
        const scf_fapi_config_request_msg_t &config,
        const std::size_t body_len,
        const std::span<const std::uint8_t> data_buf) {

    BfwDbtConfig out{};

    static constexpr std::size_t TLV_OFFSET = offsetof(scf_fapi_config_request_body_t, tlvs);
    if (body_len < TLV_OFFSET) {
        return tl::unexpected(fmt::format(
                "CONFIG.request body_len {} too small (need >= {})", body_len, TLV_OFFSET));
    }
    if (body_len == TLV_OFFSET) {
        if (config.msg_body.num_tlvs == 0) {
            return out;
        }
        return tl::unexpected("CONFIG.request advertises TLVs but body has no TLV bytes");
    }

    const auto tlv_len = body_len - TLV_OFFSET;
    const auto tlv_buffer =
            // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-array-to-pointer-decay,hicpp-no-array-decay)
            aerial::span_helpers::make_const_buffer_span(&config.msg_body.tlvs[0], tlv_len);
    std::uint16_t num_tlvs = config.msg_body.num_tlvs;
    std::size_t tlv_offset = 0;
    bool consumed_out_of_line_dbt = false;

    while (num_tlvs > 0 && tlv_offset < tlv_len) {
        auto validation = validate_tlv_header(tlv_buffer, tlv_offset, tlv_len);
        if (!validation) {
            return tl::unexpected(std::move(validation).error());
        }
        const auto &tlv = *validation;

        if (tlv.tag != CONFIG_TLV_VENDOR_DIGITAL_BEAM_TABLE_PDU) {
            tlv_offset += tlv.tlv_size;
            --num_tlvs;
            continue;
        }

        if (tlv.length == 0) {
            auto consumed =
                    append_out_of_line_dbt_if_present(out, data_buf, consumed_out_of_line_dbt);
            if (!consumed.has_value()) {
                return tl::unexpected(std::move(consumed).error());
            }
            consumed_out_of_line_dbt = consumed_out_of_line_dbt || *consumed;
            tlv_offset += tlv.tlv_size;
            --num_tlvs;
            continue;
        }

        const auto *raw = aerial::casts::assume_cast<const std::uint8_t>(tlv.val_ptr);
        auto pdu = make_dbt_pdu_config_from_payload(
                std::span<const std::uint8_t>{raw, tlv.length}, "inline CONFIG.request DBT TLV");
        if (!pdu.has_value()) {
            return tl::unexpected(std::move(pdu).error());
        }
        out.pdus.push_back(std::move(*pdu));

        tlv_offset += tlv.tlv_size;
        --num_tlvs;
    }
    if (num_tlvs > 0) {
        return tl::unexpected(fmt::format(
                "CONFIG.request advertised {} more TLVs but buffer exhausted", num_tlvs));
    }
    return out;
}

namespace {

/// Resolve one port's beam status and populate bfw_port_info.
/// @return true if this port will carry ext11 BFW data
tl::expected<bool, std::error_code> resolve_static_port(
        BfwStore &store, // cppcheck-suppress constParameterReference; mark_sent mutates
        const std::size_t cell_index,
        const BeamMapping &beam_mapping,
        const std::uint8_t ap_idx,
        PerPortBfwInfo &info) {
    const auto beam_id = beam_id_for_port(beam_mapping, ap_idx);

    const auto status_result = store.get_sent_status(cell_index, beam_id);
    if (!status_result) {
        return tl::unexpected(status_result.error());
    }
    const auto status = *status_result;
    if (status == BfwSentStatus::NotInDbt) {
        info.disable_bfws = true;
        return false;
    }
    if (store.cell_config(cell_index).send_once_per_beam && status == BfwSentStatus::AlreadySent) {
        info.disable_bfws = true;
        return false;
    }

    const auto iq_result = store.get_weights(cell_index, beam_id);
    if (!iq_result) {
        return tl::unexpected(iq_result.error());
    }
    const auto iq = *iq_result;
    if (iq.empty()) {
        info.disable_bfws = true;
        return false;
    }

    info.bundle_beam_id = beam_id;
    info.bfw_iq = iq.data();
    info.bfw_iq_size = static_cast<std::uint16_t>(iq.size());
    info.static_bfw_store = &store;
    info.static_bfw_cell_index = cell_index;
    info.disable_bfws = false;
    return true;
}

[[nodiscard]] std::uint16_t
static_bfw_num_bundles(const std::uint16_t num_prbc, const std::uint16_t prg_size) noexcept {
    return wire_num_bundles(num_prbc, prg_size);
}

[[nodiscard]] std::uint16_t section_effective_num_prbc(
        const std::uint16_t raw_num_prbc,
        const std::uint16_t start_prbc,
        const std::uint16_t bandwidth_prbs) noexcept {
    // A section type 1 numPrbc field of zero represents the remaining carrier
    // span. BFW ext11 sizing needs the effective PRB count, not the raw wire
    // encoding, or full-band sections compute zero bundles.
    if (raw_num_prbc != 0) {
        return raw_num_prbc;
    }
    if (bandwidth_prbs == 0 || start_prbc >= bandwidth_prbs) {
        return 0;
    }
    return static_cast<std::uint16_t>(bandwidth_prbs - start_prbc);
}

[[nodiscard]] std::error_code validate_static_bundle_weights(
        const BfwStore &store,
        const std::size_t cell_index,
        const PerPortBfwInfo &info,
        const std::uint16_t num_bundles) {
    for (std::uint16_t bundle_idx = 0; bundle_idx < num_bundles; ++bundle_idx) {
        const auto beam_id = static_cast<std::uint16_t>(info.bundle_beam_id + bundle_idx);
        const auto iq_result = store.get_weights(cell_index, beam_id);
        if (!iq_result) {
            return iq_result.error();
        }
        if (iq_result->empty()) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "Static BFW: bundle beam ID {} missing from DBT (base={}, bundle={})",
                    beam_id,
                    info.bundle_beam_id,
                    bundle_idx);
            return make_error_code(OranErrc::BfwBeamIdOutOfRange);
        }
        if (iq_result->size() != info.bfw_iq_size) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "Static BFW: bundle beam ID {} IQ size {} != base size {}",
                    beam_id,
                    iq_result->size(),
                    info.bfw_iq_size);
            return make_error_code(OranErrc::InvalidParameter);
        }
    }
    return {};
}

tl::expected<std::uint8_t, std::error_code>
dynamic_layer_index(const DynamicBfwSource &source, const std::uint8_t ap_idx) {
    const auto local_layer_index = source.layer_order.layer_for_port(ap_idx);
    if (local_layer_index >= source.layer_order.num_layers()) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "DynamicBfwSource layer mapping missing active port {}: layer_index={}, "
                "num_layers={}, num_antenna_ports={}",
                ap_idx,
                local_layer_index,
                source.layer_order.num_layers(),
                source.num_antenna_ports);
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }

    const auto group_layer_index =
            static_cast<std::uint16_t>(source.layer_base) + local_layer_index;
    if (group_layer_index >= source.group_num_layers) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "DynamicBfwSource group layer out of range: layer_base={}, local={}, "
                "group_num_layers={}",
                source.layer_base,
                local_layer_index,
                source.group_num_layers);
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }

    return static_cast<std::uint8_t>(group_layer_index);
}

std::uint16_t
bfw_iq_bytes_per_prg(const std::uint16_t num_antenna_ports, const std::uint8_t bfw_iq_bitwidth) {
    const auto total_bits = static_cast<std::uint32_t>(num_antenna_ports) * 2U * bfw_iq_bitwidth;
    return static_cast<std::uint16_t>((total_bits + BITS_PER_BYTE - 1U) / BITS_PER_BYTE);
}

[[nodiscard]] tl::expected<std::uint16_t, std::error_code> validate_dynamic_source_prg_range(
        const DynamicBfwSource &source,
        const std::uint16_t start_prbc,
        const std::uint16_t num_prg_bundles) {
    if (source.num_prgs == 0) {
        NVLOGE_FMT(log_tag::CPLANE, AERIAL_ORAN_FH_EVENT, "DynamicBfwSource::num_prgs is zero");
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }
    const auto source_prg_offset = dynamic_bfw_source_prg_offset(source, start_prbc);
    if (!source_prg_offset) {
        return tl::unexpected(source_prg_offset.error());
    }
    if (*source_prg_offset + num_prg_bundles > source.num_prgs) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Dynamic BFW section range exceeds source PRGs: offset={}, bundles={}, "
                "source.num_prgs={}",
                *source_prg_offset,
                num_prg_bundles,
                source.num_prgs);
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }
    return *source_prg_offset;
}

[[nodiscard]] tl::expected<std::uint16_t, std::error_code> chained_dynamic_beam_base(
        const DynamicBfwSource &source,
        const BfwSlotState &bfw,
        const ChainedDynamicBeamBaseParams &params) {
    const auto source_prg_offset =
            validate_dynamic_source_prg_range(source, params.start_prbc, params.num_prg_bundles);
    if (!source_prg_offset) {
        return tl::unexpected(source_prg_offset.error());
    }

    // Kernel/RU beam IDs use the fixed two-PRB grid: the ID for a bundle is
    // `slot_base + layer * 137 + first_prb_of_that_bundle / 2`. Convert the
    // source PRG index back to PRBs before dividing; adding the index raw
    // under-counts when prg_size is not 2.
    const auto first_prb_of_section_prg = static_cast<std::uint32_t>(source.start_prb) +
                                          (static_cast<std::uint32_t>(*source_prg_offset) *
                                           static_cast<std::uint32_t>(source.prg_size));
    const auto beam_prg_offset = first_prb_of_section_prg / DYNAMIC_BFW_MIN_PRB_GROUP_SIZE;
    const auto slot_base = static_cast<std::uint32_t>(
            bfw.slot_dynamic_beam_id_start != 0 ? bfw.slot_dynamic_beam_id_start : bfw.dyn_beam_id);
    const auto first_beam_id = slot_base +
                               (static_cast<std::uint32_t>(params.layer_index) *
                                DYNAMIC_BFW_RESERVED_PRB_GROUPS_PER_LAYER) +
                               beam_prg_offset;
    const auto last_beam_id = first_beam_id + params.num_prg_bundles - 1U;
    if (first_beam_id < params.dynamic_beam_id_start || last_beam_id > params.dynamic_beam_id_end) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "chained dynamic beam IDs out of range: first={}, requested={}, range=[{}, {}]",
                first_beam_id,
                params.num_prg_bundles,
                params.dynamic_beam_id_start,
                params.dynamic_beam_id_end);
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }

    return static_cast<std::uint16_t>(first_beam_id);
}

[[nodiscard]] tl::expected<LayerOrder, std::error_code> make_dynamic_bfw_layer_order(
        std::uint64_t port_mask,
        const DynamicBfwCompletionRecord &record,
        const std::uint8_t num_layers) {
    std::array<std::uint8_t, MAX_BEAM_MAPPING_PORTS> active_ports{};
    std::size_t active_count = 0;

    while (port_mask != 0 && active_count < active_ports.size()) {
        active_ports.at(active_count) = static_cast<std::uint8_t>(std::countr_zero(port_mask));
        ++active_count;
        port_mask &= port_mask - 1;
    }

    // CVI num_layers is FAPI BFW num_ue_ants (group-antenna count). PDSCH/PUSCH
    // num_of_layers and the DMRS port_mask can differ on mixed 64TR TVs such as
    // nrSim 90612. Map this PDU's DMRS bits; do not require the two counts to
    // match.
    //
    // GPU output layer i is the i-th UE-antenna in CVI parse order.
    // ue_layer_indices[] is the SRS/ch-est antenna id (ueLayerIndex), not that
    // output index. Legacy fh.cpp indexes the same buffer with
    // active_eaxc_ids[ap_idx] from the DMRS-bit walk. Do not permute with uei.
    if (record.num_layers == 0 || record.layer_base + record.num_layers > record.group_num_layers) {
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }
    const auto mapped_layers =
            static_cast<std::uint8_t>(std::min<std::size_t>(num_layers, active_count));
    if (mapped_layers == 0) {
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }

    std::array<std::uint8_t, MAX_BEAM_MAPPING_PORTS> layer_to_port{};
    for (std::uint8_t layer = 0; layer < mapped_layers; ++layer) {
        layer_to_port.at(layer) = active_ports.at(layer);
    }

    return LayerOrder(std::span{layer_to_port.data(), mapped_layers});
}

struct StaticBfwContext final {
    BfwStore *store{};
    OranCPlaneSectionInfo *section{};
    const BeamMapping *beam_mapping{};
    std::size_t cell_index{};
    std::uint64_t port_mask{};
};

struct StaticBfwPortResolution final {
    bool any_ext11{};
    bool all_already_sent{true};
};

[[nodiscard]] tl::expected<StaticBfwPortResolution, std::error_code>
resolve_static_bfw_ports(const StaticBfwContext &ctx) {
    StaticBfwPortResolution result{};
    auto remaining = ctx.port_mask;
    while (remaining != 0) {
        const auto ap_idx = static_cast<std::uint8_t>(std::countr_zero(remaining));
        remaining &= remaining - 1;

        const auto resolved = resolve_static_port(
                *ctx.store,
                ctx.cell_index,
                *ctx.beam_mapping,
                ap_idx,
                ctx.section->bfw_port_info.at(ap_idx));
        if (!resolved) {
            return tl::unexpected(resolved.error());
        }
        if (*resolved) {
            result.any_ext11 = true;
            result.all_already_sent = false;
            continue;
        }

        const auto status = ctx.store->get_sent_status(
                ctx.cell_index, beam_id_for_port(*ctx.beam_mapping, ap_idx));
        if (!status) {
            return tl::unexpected(status.error());
        }
        if (*status == BfwSentStatus::NotInDbt) {
            result.all_already_sent = false;
        }
    }
    return result;
}

[[nodiscard]] tl::expected<std::uint16_t, std::error_code>
validate_static_bfw_iq_sizes(const StaticBfwContext &ctx, const std::uint16_t num_bundles) {
    std::optional<std::uint16_t> iq_size;
    auto scan = ctx.port_mask;
    while (scan != 0) {
        const auto port = static_cast<std::uint8_t>(std::countr_zero(scan));
        scan &= scan - 1;
        const auto &info = ctx.section->bfw_port_info.at(port);
        if (info.disable_bfws) {
            continue;
        }
        if (const auto ec =
                    validate_static_bundle_weights(*ctx.store, ctx.cell_index, info, num_bundles)) {
            return tl::unexpected(ec);
        }
        if (!iq_size.has_value()) {
            iq_size = info.bfw_iq_size;
            continue;
        }
        if (*iq_size != info.bfw_iq_size) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "Static BFW: port {} IQ size {} != section IQ size {}",
                    port,
                    info.bfw_iq_size,
                    *iq_size);
            return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
        }
    }

    if (!iq_size.has_value()) {
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }
    return *iq_size;
}

[[nodiscard]] std::error_code
mark_static_bfw_sent(const StaticBfwContext &ctx, const std::uint16_t num_bundles) {
    if (!ctx.store->cell_config(ctx.cell_index).send_once_per_beam) {
        return {};
    }

    auto remaining = ctx.port_mask;
    while (remaining != 0) {
        const auto ap_idx = static_cast<std::uint8_t>(std::countr_zero(remaining));
        remaining &= remaining - 1;
        if (ctx.section->bfw_port_info.at(ap_idx).disable_bfws) {
            continue;
        }

        const auto base_beam_id = beam_id_for_port(*ctx.beam_mapping, ap_idx);
        for (std::uint16_t bundle_idx = 0; bundle_idx < num_bundles; ++bundle_idx) {
            if (const auto ec = ctx.store->mark_sent(
                        ctx.cell_index, static_cast<std::uint16_t>(base_beam_id + bundle_idx))) {
                return ec;
            }
        }
    }
    return {};
}

[[nodiscard]] tl::expected<std::uint16_t, std::error_code>
dynamic_bfw_num_prg_bundles(const DynamicBfwSource &source, const DynamicBfwExt11Params &params) {
    if (source.prg_size == 0) {
        NVLOGE_FMT(log_tag::CPLANE, AERIAL_ORAN_FH_EVENT, "DynamicBfwSource::prg_size is zero");
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }

    const auto num_prg_bundles =
            static_cast<std::uint16_t>((params.num_prbc + source.prg_size - 1) / source.prg_size);
    if (num_prg_bundles == 0) {
        NVLOGE_FMT(
                log_tag::CPLANE, AERIAL_ORAN_FH_EVENT, "Dynamic BFW section has zero PRG bundles");
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }
    return num_prg_bundles;
}

[[nodiscard]] tl::expected<std::uint16_t, std::error_code>
dynamic_bfw_source_index(const OranCPlaneSectionInfo &section) {
    if (section.dynamic_bfw_source_mode == DynamicBfwSourceMode::None) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "dynamic_bfw_source_mode not set on section");
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }
    if (!section.ext11_wire.bfw_source_index.has_value()) {
        NVLOGE_FMT(log_tag::CPLANE, AERIAL_ORAN_FH_EVENT, "bfw_source_index not set on section");
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }
    return *section.ext11_wire.bfw_source_index;
}

void populate_dynamic_section_header(
        OranCPlaneSectionInfo &section,
        const DynamicBfwSource &source,
        const DynamicBfwExt11Params &params,
        const std::uint16_t num_prg_bundles,
        const std::uint16_t source_index) {
    static constexpr std::uint16_t BEAM_ID_IN_EXTENSION = 0x7FFF;

    section.ext11_wire.populate_dynamic(
            params.num_prbc,
            source.prg_size,
            source.bfw_iq_bitwidth,
            source.bfw_iq_size,
            num_prg_bundles,
            source_index);

    // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
    section.sect_1.beamId = BEAM_ID_IN_EXTENSION;
    section.sect_1.ef = 1;
    // NOLINTEND(cppcoreguidelines-pro-type-union-access)
    section.ext_mask |= SectionExtMask::Ext11;

    if (has_ext(section.ext_mask, SectionExtMask::Ext5)) {
        section.ext5_hdr.ef = 1; // NOLINT(cppcoreguidelines-pro-type-union-access)
    }
}

[[nodiscard]] std::error_code validate_dynamic_bfw_tracking(
        const BfwSlotState &bfw, const std::uint8_t ap_idx, const std::uint16_t start_prbc) {
    if (ap_idx < bfw.port_seen.size() && ap_idx < bfw.port_beam_id.size() &&
        start_prbc < bfw.port_seen.at(ap_idx).size() &&
        start_prbc < bfw.port_beam_id.at(ap_idx).size()) {
        return {};
    }

    NVLOGE_FMT(
            log_tag::CPLANE,
            AERIAL_ORAN_FH_EVENT,
            "port_seen out of bounds: ap_idx={}, start_prbc={}, "
            "port_seen.size={}, port_beam_id.size={}",
            ap_idx,
            start_prbc,
            bfw.port_seen.size(),
            bfw.port_beam_id.size());
    return make_error_code(OranErrc::InvalidParameter);
}

[[nodiscard]] tl::expected<std::uint16_t, std::error_code> allocate_dynamic_beam_base(
        const DynamicBfwSource &source,
        BfwSlotState &bfw,
        const DynamicBfwExt11Params &params,
        const std::uint8_t layer_index,
        const std::uint16_t num_prg_bundles) {
    if (bfw.chaining_enabled) {
        return chained_dynamic_beam_base(
                source,
                bfw,
                ChainedDynamicBeamBaseParams{
                        .layer_index = layer_index,
                        .start_prbc = params.start_prbc,
                        .num_prg_bundles = num_prg_bundles,
                        .dynamic_beam_id_start = params.dynamic_beam_id_start,
                        .dynamic_beam_id_end = params.dynamic_beam_id_end});
    }

    const auto first_beam_id = static_cast<std::uint32_t>(bfw.dyn_beam_id);
    const auto last_beam_id = first_beam_id + num_prg_bundles - 1;
    if (first_beam_id < params.dynamic_beam_id_start || last_beam_id > params.dynamic_beam_id_end) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "dyn_beam_id exhausted or out of range: first={}, requested={}, range=[{}, {}]",
                bfw.dyn_beam_id,
                num_prg_bundles,
                params.dynamic_beam_id_start,
                params.dynamic_beam_id_end);
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }

    const auto beam_base = bfw.dyn_beam_id;
    bfw.dyn_beam_id += num_prg_bundles;
    return beam_base;
}

void mark_dynamic_bfw_prgs_seen(
        BfwSlotState &bfw,
        const std::uint8_t ap_idx,
        const DynamicBfwExt11Params &params,
        const DynamicBfwSource &source,
        const std::uint16_t num_prg_bundles,
        const std::uint16_t beam_base) {
    const auto first_source_prg_offset = dynamic_bfw_source_prg_offset(source, params.start_prbc);
    if (!first_source_prg_offset) {
        return;
    }

    // Mark only each PRG's first PRB. Marking every PRB in the span lets a
    // later overlapping section inherit this source's beam.
    const auto source_end = static_cast<std::uint16_t>(source.start_prb + source.num_prbs);
    const auto section_end = static_cast<std::uint16_t>(params.start_prbc + params.num_prbc);
    const auto claim_end = std::min(source_end, section_end);

    for (std::uint16_t prg = 0; prg < num_prg_bundles; ++prg) {
        const auto source_prg_offset = static_cast<std::uint32_t>(*first_source_prg_offset + prg);
        const auto prg_first = static_cast<std::uint32_t>(source.start_prb) +
                               (source_prg_offset * static_cast<std::uint32_t>(source.prg_size));
        const auto prb = std::max<std::uint32_t>(prg_first, params.start_prbc);
        if (prb < claim_end && prb < bfw.port_seen.at(ap_idx).size()) {
            bfw.port_seen.at(ap_idx).at(prb) = 1;
            bfw.port_beam_id.at(ap_idx).at(prb) = static_cast<std::uint16_t>(beam_base + prg);
        }
    }
}

[[nodiscard]] tl::expected<bool, std::error_code> populate_dynamic_bfw_port(
        const DynamicBfwSource &source,
        OranCPlaneSectionInfo &section,
        BfwSlotState &bfw,
        const DynamicBfwExt11Params &params,
        const std::uint8_t ap_idx,
        const std::uint16_t num_prg_bundles) {
    auto &info = section.bfw_port_info.at(ap_idx);
    const auto layer_index = dynamic_layer_index(source, ap_idx);
    if (!layer_index) {
        return tl::unexpected(layer_index.error());
    }
    info.layer_index = *layer_index;

    if (const auto source_prg_offset =
                validate_dynamic_source_prg_range(source, params.start_prbc, num_prg_bundles);
        !source_prg_offset) {
        return tl::unexpected(source_prg_offset.error());
    }

    if (const auto ec = validate_dynamic_bfw_tracking(bfw, ap_idx, params.start_prbc)) {
        return tl::unexpected(ec);
    }

    if (bfw.port_seen.at(ap_idx).at(params.start_prbc) != 0) {
        info.bundle_beam_id = bfw.port_beam_id.at(ap_idx).at(params.start_prbc);
        info.disable_bfws = true;
        return false;
    }

    const auto beam_base =
            allocate_dynamic_beam_base(source, bfw, params, info.layer_index, num_prg_bundles);
    if (!beam_base) {
        return tl::unexpected(beam_base.error());
    }

    info.bundle_beam_id = *beam_base;
    info.disable_bfws = false;
    mark_dynamic_bfw_prgs_seen(bfw, ap_idx, params, source, num_prg_bundles, *beam_base);
    return true;
}

// RU golden IQ is packed/indexed in current-slot PDSCH/PUSCH walk order. Live CVI
// layer_base follows BFW-PDU UE-group order, which diverges on MU-MIMO TVs such as
// 90153. Re-assign layer_base in TTI walk order per coefficient buffer so Ext11
// matches the RU emulator (and the C-plane TB) without changing the emulator.
[[nodiscard]] tl::expected<std::uint8_t, std::error_code> assign_tti_order_layer_base(
        BfwSlotState &bfw,
        const std::uint8_t *buffer_key,
        const std::uint8_t num_layers,
        const std::uint8_t group_num_layers) {
    if (buffer_key == nullptr) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Dynamic BFW completion record has no coefficient buffer");
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }
    if (num_layers == 0 || num_layers > group_num_layers) {
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }

    for (auto &cursor : bfw.pdsch_order_layer_cursors) {
        if (cursor.buffer != buffer_key) {
            continue;
        }
        const auto base = cursor.next_layer_base;
        if (static_cast<std::uint16_t>(base) + num_layers > group_num_layers) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "TTI-order dynamic BFW layer_base overflow: base={}, num_layers={}, "
                    "group_num_layers={}",
                    base,
                    num_layers,
                    group_num_layers);
            return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
        }
        cursor.next_layer_base = static_cast<std::uint8_t>(base + num_layers);
        return base;
    }

    if (bfw.pdsch_order_layer_cursors.size() == bfw.pdsch_order_layer_cursors.max_size()) {
        return tl::unexpected(make_error_code(OranErrc::InsufficientBuffers));
    }
    bfw.pdsch_order_layer_cursors.push_back(
            BfwSlotState::LayerCursor{.buffer = buffer_key, .next_layer_base = num_layers});
    return std::uint8_t{0};
}

} // namespace

bool dynamic_sources_have_same_ext11_shape(
        const DynamicBfwSource &lhs, const DynamicBfwSource &rhs) noexcept {
    return std::tie(
                   lhs.start_prb,
                   lhs.num_prbs,
                   lhs.start_symbol,
                   lhs.num_symbols,
                   lhs.prg_size,
                   lhs.num_prgs,
                   lhs.bfw_iq_size,
                   lhs.bfw_iq_bitwidth) ==
           std::tie(
                   rhs.start_prb,
                   rhs.num_prbs,
                   rhs.start_symbol,
                   rhs.num_symbols,
                   rhs.prg_size,
                   rhs.num_prgs,
                   rhs.bfw_iq_size,
                   rhs.bfw_iq_bitwidth);
}

namespace {

/// True when [rb_start, rb_start + rb_size) lies fully within record's range.
[[nodiscard]] bool
covers(const DynamicBfwCompletionRecord &record,
       const std::uint16_t rb_start,
       const std::uint16_t rb_size) {
    const auto alloc_end = static_cast<std::uint32_t>(rb_start) + rb_size;
    const auto record_end = static_cast<std::uint32_t>(record.rb_start) + record.rb_size;
    return rb_start >= record.rb_start && alloc_end <= record_end;
}

/// nrSim 90138 leftover pairing: when no RNTI+RB completion record exists for
/// the request, find the single unclaimed leftover record that covers it.
[[nodiscard]] tl::expected<const DynamicBfwCompletionRecord *, std::error_code>
// BFW completion-record matching is inherently branchy; splitting would
// obscure the matching rules.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
find_leftover_completion_record(
        const std::span<const DynamicBfwCompletionRecord> completion_records,
        const DynamicBfwDescriptorRequest &request,
        const std::span<const DynamicBfwAllocationId> slot_allocations) {
    // nrSim 90138: three UEs share RNTI across the BFW CVI and the PUSCH,
    // and the fourth is BFW RNTI 7 vs PUSCH RNTI 8 on the same PRBs.
    // Pair that leftover only. Do not compare pduIndex with the data-PDU
    // ordinal; those spaces diverge, so an equal number can be another UE.
    const std::array<DynamicBfwAllocationId, 1> self_allocation{DynamicBfwAllocationId{
            .rnti = request.rnti, .rb_start = request.rb_start, .rb_size = request.rb_size}};
    const auto allocations = slot_allocations.empty()
                                     ? std::span<const DynamicBfwAllocationId>{self_allocation}
                                     : slot_allocations;
    const auto shares_group = [&](const DynamicBfwAllocationId &alloc) {
        return std::ranges::any_of(completion_records, [&](const auto &record) {
            return covers(record, request.rb_start, request.rb_size) &&
                   covers(record, alloc.rb_start, alloc.rb_size);
        });
    };
    // An allocation claims one record only when that record is its sole
    // RNTI+RB match. A repeated RNTI must not mark every copy claimed.
    const auto unique_claim =
            [&](const DynamicBfwAllocationId &alloc) -> const DynamicBfwCompletionRecord * {
        const DynamicBfwCompletionRecord *found = nullptr;
        std::size_t count = 0;
        for (const auto &record : completion_records) {
            if (record.rnti == alloc.rnti && covers(record, alloc.rb_start, alloc.rb_size)) {
                ++count;
                found = &record;
            }
        }
        return count == 1 ? found : nullptr;
    };
    const auto claimed = [&](const DynamicBfwCompletionRecord &record) {
        for (const auto &alloc : allocations) {
            if (unique_claim(alloc) == &record) {
                return true;
            }
        }
        return false;
    };
    bool group_has_rnti_claim = false;
    std::size_t leftover_count = 0;
    const DynamicBfwCompletionRecord *leftover = nullptr;
    for (const auto &record : completion_records) {
        if (!covers(record, request.rb_start, request.rb_size)) {
            continue;
        }
        if (claimed(record)) {
            group_has_rnti_claim = true;
            continue;
        }
        ++leftover_count;
        if (leftover == nullptr) {
            leftover = &record;
        }
    }
    std::size_t unmatched = 0;
    bool request_listed = false;
    for (const auto &alloc : allocations) {
        if (!shares_group(alloc)) {
            continue;
        }
        const auto matched = std::ranges::any_of(completion_records, [&](const auto &record) {
            return record.rnti == alloc.rnti && covers(record, alloc.rb_start, alloc.rb_size);
        });
        if (matched) {
            continue;
        }
        ++unmatched;
        if (alloc.rnti == request.rnti && alloc.rb_start == request.rb_start &&
            alloc.rb_size == request.rb_size) {
            request_listed = true;
        }
    }
    if (group_has_rnti_claim && leftover_count == 1 && unmatched == 1 && request_listed) {
        return leftover;
    }
    return nullptr;
}

/// Select the completion record matching the request. Prefers RNTI + covering
/// RB range; target_pdu_index disambiguates duplicate RNTI/RB records. When no
/// RNTI match exists, falls back to the nrSim 90138 leftover pairing. Returns
/// an error (after logging) when no record matches or the match is ambiguous.
[[nodiscard]] tl::expected<const DynamicBfwCompletionRecord *, std::error_code>
select_dynamic_bfw_completion_record(
        const std::span<const DynamicBfwCompletionRecord> completion_records,
        const DynamicBfwDescriptorRequest &request,
        const MissingCompletionLogPolicy log_policy,
        const std::span<const DynamicBfwAllocationId> slot_allocations) {
    [[maybe_unused]] const auto requested_end =
            static_cast<std::uint32_t>(request.rb_start) + request.rb_size;
    const DynamicBfwCompletionRecord *rnti_rb_match = nullptr;
    std::size_t rnti_rb_match_count = 0;
    const DynamicBfwCompletionRecord *pdu_index_match = nullptr;
    std::size_t pdu_index_match_count = 0;

    for (const auto &record : completion_records) {
        if (!covers(record, request.rb_start, request.rb_size)) {
            continue;
        }
        if (record.rnti != request.rnti) {
            continue;
        }

        ++rnti_rb_match_count;
        if (rnti_rb_match == nullptr) {
            rnti_rb_match = &record;
        }
        if (record.target_pdu_index == request.target_pdu_index) {
            ++pdu_index_match_count;
            if (pdu_index_match == nullptr) {
                pdu_index_match = &record;
            }
        }
    }

    const DynamicBfwCompletionRecord *match = nullptr;
    if (rnti_rb_match_count == 1) {
        match = rnti_rb_match;
    } else if (rnti_rb_match_count > 1 && pdu_index_match_count == 1) {
        match = pdu_index_match;
    } else if (rnti_rb_match_count > 1 && pdu_index_match_count > 1) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Dynamic BFW completion record is ambiguous: target_pdu_index={}, "
                "rnti={}, rb_range=[{}, {})",
                request.target_pdu_index,
                request.rnti,
                request.rb_start,
                requested_end);
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    } else if (rnti_rb_match_count == 0) {
        const auto leftover =
                find_leftover_completion_record(completion_records, request, slot_allocations);
        if (leftover) {
            match = *leftover;
        }
    }
    if (match == nullptr) {
        if (log_policy == MissingCompletionLogPolicy::LogError) {
            NVLOGD_FMT(
                    log_tag::CPLANE,
                    "Dynamic BFW completion record not found (omit Ext11): target_pdu_index={}, "
                    "rnti={}, rb_range=[{}, {})",
                    request.target_pdu_index,
                    request.rnti,
                    request.rb_start,
                    requested_end);
        }
        return tl::unexpected(make_error_code(OranErrc::DynamicBfwCompletionRecordNotFound));
    }
    return match;
}

} // namespace

// Descriptor assembly walks many per-record fallbacks; splitting would
// obscure the fallback ordering.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
tl::expected<std::uint16_t, std::error_code> append_dynamic_bfw_source_descriptor(
        std::span<const DynamicBfwCompletionRecord> completion_records,
        BfwSlotState &bfw,
        const DynamicBfwDescriptorRequest &request,
        const MissingCompletionLogPolicy log_policy,
        const std::span<const DynamicBfwAllocationId> slot_allocations) {

    if (!bfw.dynamic_bfw_enabled) [[unlikely]] {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Dynamic BFW source requested for a slot without dynamic BFW: rnti={}",
                request.rnti);
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }

    // Live CVI records copy FAPI BFW pduIndex (UE-group order in the previous-slot
    // BFW PDU). convert_* walks PDSCH/PUSCH-only ordinals in current-slot TTI order.
    // Those numbering spaces diverge on MU-MIMO TVs such as nrSim 90153 (BFW UE
    // order 7,10,...,8 vs PDSCH ordinal order 7,8,...). Prefer RNTI + covering
    // CVI RB range; target_pdu_index disambiguates duplicate RNTI/RB records.
    // It is not an identity when the RNTIs differ.
    const auto match_result = select_dynamic_bfw_completion_record(
            completion_records, request, log_policy, slot_allocations);
    if (!match_result) {
        return tl::unexpected(match_result.error());
    }
    const DynamicBfwCompletionRecord *match = *match_result;

    if ((match->host_bfws == nullptr && match->device_bfws == nullptr) || match->num_prgs == 0 ||
        match->prg_size == 0 || match->num_antenna_ports == 0 || match->bfw_iq_bitwidth == 0 ||
        match->group_num_layers == 0 ||
        match->layer_base + match->num_layers > match->group_num_layers) {
        [[maybe_unused]] const auto host_bfws_addr =
                std::bit_cast<std::uintptr_t>(match->host_bfws);
        [[maybe_unused]] const auto device_bfws_addr =
                std::bit_cast<std::uintptr_t>(match->device_bfws);
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Invalid dynamic BFW completion record: host_bfws=0x{:x}, device_bfws=0x{:x}, "
                "num_prgs={}, prg_size={}, num_antenna_ports={}, bfw_iq_bitwidth={}, "
                "layer_base={}, num_layers={}, group_num_layers={}",
                host_bfws_addr,
                device_bfws_addr,
                match->num_prgs,
                match->prg_size,
                match->num_antenna_ports,
                match->bfw_iq_bitwidth,
                match->layer_base,
                match->num_layers,
                match->group_num_layers);
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }

    const auto bfw_iq_size = bfw_iq_bytes_per_prg(match->num_antenna_ports, match->bfw_iq_bitwidth);
    if (bfw_iq_size == 0) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Dynamic BFW completion record has zero IQ bytes per PRG: "
                "num_antenna_ports={}, bfw_iq_bitwidth={}",
                match->num_antenna_ports,
                match->bfw_iq_bitwidth);
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }

    if (bfw.dynamic_source_descriptors.size() == bfw.dynamic_source_descriptor_limit) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Dynamic BFW source descriptor limit reached: limit={}",
                bfw.dynamic_source_descriptor_limit);
        return tl::unexpected(make_error_code(OranErrc::InsufficientBuffers));
    }

    auto layer_order = make_dynamic_bfw_layer_order(request.port_mask, *match, request.num_layers);
    if (!layer_order) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "dyn bfw layer_order failed rnti={} rec_nl={} req_nl={} mask=0x{:x} uei0={} "
                "layer_base={} group_nl={}",
                request.rnti,
                match->num_layers,
                request.num_layers,
                request.port_mask,
                match->ue_layer_indices.front(),
                match->layer_base,
                match->group_num_layers);
        return tl::unexpected(layer_order.error());
    }

    const auto *buffer_key = match->host_bfws != nullptr ? match->host_bfws : match->device_bfws;
    const auto tti_layer_base = assign_tti_order_layer_base(
            bfw, buffer_key, layer_order->num_layers(), match->group_num_layers);
    if (!tti_layer_base) {
        return tl::unexpected(tti_layer_base.error());
    }

    const auto source_index = static_cast<std::uint16_t>(bfw.dynamic_source_descriptors.size());

    bfw.dynamic_source_descriptors.push_back(DynamicBfwSource{
            .host_bfws = match->host_bfws,
            .device_bfws = match->device_bfws,
            .host_bfws_iova = match->host_bfws_iova,
            .device_bfws_iova = match->device_bfws_iova,
            .layer_base = *tti_layer_base,
            .group_num_layers = match->group_num_layers,
            .start_prb = match->rb_start,
            .num_prbs = match->rb_size,
            .start_symbol = request.start_symbol,
            .num_symbols = request.num_symbols,
            .num_prgs = match->num_prgs,
            .prg_size = match->prg_size,
            .bfw_iq_size = bfw_iq_size,
            .num_antenna_ports = match->num_antenna_ports,
            .bfw_iq_bitwidth = match->bfw_iq_bitwidth,
            .layer_order = *layer_order,
    });

    return source_index;
}

tl::expected<std::uint16_t, std::error_code> dynamic_source_index_for_section_port(
        const OranCPlaneSectionInfo &section, const std::uint8_t ap_idx) {
    if (ap_idx >= section.beam_mapping.size()) {
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }
    if (section.dynamic_bfw_source_mode == DynamicBfwSourceMode::PerPort) {
        return section.beam_mapping.at(ap_idx);
    }
    if (section.dynamic_bfw_source_mode == DynamicBfwSourceMode::Scalar) {
        if (!section.ext11_wire.bfw_source_index.has_value()) {
            return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
        }
        return *section.ext11_wire.bfw_source_index;
    }
    return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
}

tl::expected<StaticBfwResult, std::error_code> populate_static_bfw_ext11(
        BfwStore &store,
        const std::size_t cell_index,
        const std::uint64_t port_mask,
        const BeamMapping &beam_mapping,
        OranCPlaneSectionInfo &section,
        const std::uint16_t num_prbc,
        const std::uint16_t prg_size) {

    static constexpr std::uint16_t BEAM_ID_IN_EXTENSION = 0x7FFF;
    static constexpr std::uint8_t STATIC_BFW_IQ_BITWIDTH = 16;
    const StaticBfwContext ctx{
            .store = &store,
            .section = &section,
            .beam_mapping = &beam_mapping,
            .cell_index = cell_index,
            .port_mask = port_mask};

    const auto resolved_ports = resolve_static_bfw_ports(ctx);
    if (!resolved_ports) {
        return tl::unexpected(resolved_ports.error());
    }
    if (!resolved_ports->any_ext11) {
        return resolved_ports->all_already_sent ? StaticBfwResult::AlreadySent
                                                : StaticBfwResult::PredefinedBeam;
    }

    const auto num_bundles = static_bfw_num_bundles(num_prbc, prg_size);
    if (num_bundles == 0) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Static BFW section has zero PRG bundles: num_prbc={}, prg_size={}",
                num_prbc,
                prg_size);
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }

    const auto iq_size = validate_static_bfw_iq_sizes(ctx, num_bundles);
    if (!iq_size) {
        return tl::unexpected(iq_size.error());
    }
    if (const auto ec = mark_static_bfw_sent(ctx, num_bundles)) {
        return tl::unexpected(ec);
    }

    if (const auto ec = section.ext11_wire.populate_static(
                num_prbc, prg_size, STATIC_BFW_IQ_BITWIDTH, *iq_size)) {
        return tl::unexpected(ec);
    }

    // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
    section.sect_1.beamId = BEAM_ID_IN_EXTENSION;
    section.sect_1.ef = 1;
    // NOLINTEND(cppcoreguidelines-pro-type-union-access)
    section.ext_mask |= SectionExtMask::Ext11;

    if (has_ext(section.ext_mask, SectionExtMask::Ext5)) {
        section.ext5_hdr.ef = 1; // NOLINT(cppcoreguidelines-pro-type-union-access)
    }

    return StaticBfwResult::Ext11Populated;
}

tl::expected<bool, std::error_code> populate_dynamic_bfw_ext11(
        const std::uint16_t representative_source_index,
        const DynamicBfwSource &source,
        OranCPlaneSectionInfo &section,
        CPlaneSlotData &slot_data,
        const DynamicBfwExt11Params &params) {
    const auto num_prg_bundles = dynamic_bfw_num_prg_bundles(source, params);
    if (!num_prg_bundles) {
        return tl::unexpected(num_prg_bundles.error());
    }

    section.ext11_wire.bfw_source_index = representative_source_index;
    populate_dynamic_section_header(
            section, source, params, *num_prg_bundles, representative_source_index);

    bool carries_bfw_payload = false;
    auto remaining = params.port_mask;
    while (remaining != 0) {
        const auto ap_idx = static_cast<std::uint8_t>(std::countr_zero(remaining));
        remaining &= remaining - 1;

        const auto source_index = dynamic_source_index_for_section_port(section, ap_idx);
        if (!source_index) {
            return tl::unexpected(source_index.error());
        }

        const DynamicBfwSource *port_source = &source;
        if (*source_index != representative_source_index) {
            if (*source_index >= slot_data.bfw.dynamic_source_descriptors.size()) {
                NVLOGE_FMT(
                        log_tag::CPLANE,
                        AERIAL_ORAN_FH_EVENT,
                        "bfw source index {} out of range (sources size={})",
                        *source_index,
                        slot_data.bfw.dynamic_source_descriptors.size());
                return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
            }
            port_source = &slot_data.bfw.dynamic_source_descriptors[*source_index];
        }

        if (!dynamic_sources_have_same_ext11_shape(source, *port_source)) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "Dynamic BFW source {} is incompatible with representative source {}",
                    *source_index,
                    representative_source_index);
            return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
        }

        auto port_payload = populate_dynamic_bfw_port(
                *port_source, section, slot_data.bfw, params, ap_idx, *num_prg_bundles);
        if (!port_payload) {
            return tl::unexpected(port_payload.error());
        }
        carries_bfw_payload = carries_bfw_payload || *port_payload;
    }
    return carries_bfw_payload;
}

tl::expected<bool, std::error_code> populate_dynamic_bfw_ext11(
        const DynamicBfwSource &source,
        OranCPlaneSectionInfo &section,
        CPlaneSlotData &slot_data,
        const DynamicBfwExt11Params &params) {
    return dynamic_bfw_source_index(section).and_then([&](const std::uint16_t source_index) {
        return populate_dynamic_bfw_ext11(source_index, source, section, slot_data, params);
    });
}

namespace {

/// Try static BFW for a single section.
/// @return true if ext11 was populated, false if skipped, error on failure
tl::expected<bool, std::error_code> try_static_bfw(
        const BfwRuntimeConfig &bfw,
        OranCPlaneMsgInfo &msg_info,
        OranCPlaneSectionInfo &section,
        const std::uint16_t bandwidth_prbs) {
    // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
    const auto raw_num_prbc = static_cast<std::uint16_t>(section.sect_1.numPrbc.get());
    const auto start_prbc = static_cast<std::uint16_t>(section.sect_1.startPrbc.get());
    // NOLINTEND(cppcoreguidelines-pro-type-union-access)
    const auto num_prbc = section_effective_num_prbc(raw_num_prbc, start_prbc, bandwidth_prbs);
    const auto prg_size = section.ext11_wire.static_bfw_prg_size;
    // Sections that don't carry static BFW leave prg_size at its default of 0.
    if (prg_size == 0) {
        return false;
    }
    const auto result = populate_static_bfw_ext11(
            *bfw.store,
            bfw.cell_index,
            msg_info.port_mask,
            section.beam_mapping,
            section,
            num_prbc,
            prg_size);

    if (!result) {
        return tl::unexpected(result.error());
    }
    if (*result == StaticBfwResult::Ext11Populated) {
        msg_info.section_ext_mask |= SectionExtMask::Ext11;
        msg_info.carries_bfw_payload = true;
        return true;
    }
    return false;
}

/// Try dynamic BFW for a single section. Returns error_code on failure.
[[nodiscard]] tl::expected<std::uint16_t, std::error_code> representative_dynamic_source_index(
        const OranCPlaneSectionInfo &section, const std::uint64_t port_mask) {
    if (port_mask == 0) {
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }
    const auto ap_idx = static_cast<std::uint8_t>(std::countr_zero(port_mask));
    return dynamic_source_index_for_section_port(section, ap_idx);
}

[[nodiscard]] bool section_has_dynamic_bfw_source(const OranCPlaneSectionInfo &section) noexcept {
    return section.dynamic_bfw_source_mode != DynamicBfwSourceMode::None;
}

std::error_code try_dynamic_bfw(
        const BfwRuntimeConfig &bfw,
        CPlaneSlotData &slot_data,
        OranCPlaneMsgInfo &msg_info,
        OranCPlaneSectionInfo &section,
        const std::uint16_t bandwidth_prbs) {
    const auto source_index = representative_dynamic_source_index(section, msg_info.port_mask);
    if (!source_index) {
        return source_index.error();
    }
    const auto src_idx = *source_index;
    if (src_idx >= slot_data.bfw.dynamic_source_descriptors.size()) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "bfw_source_index {} out of range (sources size={})",
                src_idx,
                slot_data.bfw.dynamic_source_descriptors.size());
        return make_error_code(OranErrc::InvalidParameter);
    }
    const auto &source = slot_data.bfw.dynamic_source_descriptors[src_idx];

    // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
    const auto raw_num_prbc = static_cast<std::uint16_t>(section.sect_1.numPrbc.get());
    const auto start_prbc = static_cast<std::uint16_t>(section.sect_1.startPrbc.get());
    // NOLINTEND(cppcoreguidelines-pro-type-union-access)
    const auto num_prbc = section_effective_num_prbc(raw_num_prbc, start_prbc, bandwidth_prbs);

    auto payload = populate_dynamic_bfw_ext11(
            src_idx,
            source,
            section,
            slot_data,
            DynamicBfwExt11Params{
                    .port_mask = msg_info.port_mask,
                    .num_prbc = num_prbc,
                    .start_prbc = start_prbc,
                    .dynamic_beam_id_start = bfw.config.dynamic_beam_id_start,
                    .dynamic_beam_id_end = bfw.config.dynamic_beam_id_end});
    if (!payload) {
        return payload.error();
    }

    msg_info.section_ext_mask |= SectionExtMask::Ext11;
    msg_info.carries_bfw_payload = msg_info.carries_bfw_payload || *payload;

    return {};
}

/// Process one section: dynamic source metadata wins over static PRG geometry.
/// @return true if ext11 was populated (caller should continue to next section)
tl::expected<bool, std::error_code> process_section_bfw(
        const BfwRuntimeConfig &bfw,
        CPlaneSlotData &slot_data,
        OranCPlaneMsgInfo &msg_info,
        OranCPlaneSectionInfo &section,
        const std::uint16_t bandwidth_prbs,
        bool has_static,
        bool has_dynamic) {
    if (has_dynamic && section_has_dynamic_bfw_source(section)) {
        if (const auto ec = try_dynamic_bfw(bfw, slot_data, msg_info, section, bandwidth_prbs)) {
            return tl::unexpected(ec);
        }
        return true;
    }

    if (has_static) {
        const auto static_result = try_static_bfw(bfw, msg_info, section, bandwidth_prbs);
        if (!static_result) {
            return tl::unexpected(static_result.error());
        }
        if (*static_result) {
            return true;
        }
    }
    return false;
}

} // namespace

std::error_code
apply_bfw_ext11_to_sections(const OranCPlaneConfig &config, CPlaneSlotData &slot_data) {

    if (!config.bfw.has_value()) {
        return {};
    }
    const auto &bfw = *config.bfw;

    bool has_static = false;
    if (bfw.store != nullptr) {
        const auto configured = bfw.store->is_configured(bfw.cell_index);
        if (!configured) {
            return configured.error();
        }
        has_static = *configured;
    }
    const bool has_dynamic = slot_data.has_dynamic_bfw();
    if (!has_static && !has_dynamic) {
        return {};
    }

    for (auto &msg_info : slot_data.msg_infos) {
        if (msg_info.channel_type == ChannelType::PuschUlpi) {
            continue;
        }
        for (auto &section : slot_data.get_sections_mut(msg_info)) {
            const auto result = process_section_bfw(
                    bfw,
                    slot_data,
                    msg_info,
                    section,
                    config.bandwidth_prbs,
                    has_static,
                    has_dynamic);
            if (!result) {
                return result.error();
            }
        }
    }
    return {};
}

} // namespace aerial::oran
