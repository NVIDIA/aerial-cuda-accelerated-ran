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
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iterator>
#include <optional>
#include <span>
#include <system_error>
#include <vector>

#include <aerial-fh-driver/oran.hpp>
#include <scf_5g_fapi.h>

#include <gsl-lite/gsl-lite.hpp>
#include <tl/expected.hpp>
#include <wise_enum.h>

#include "aerial/casts/casts.hpp"
#include "aerial/span_helpers/span_helpers.hpp"
#include "oran/bfw_utils.hpp"
#include "oran/cplane_types.hpp"
#include "oran/csi_rs_utils.hpp"
#include "oran/fapi_to_cplane.hpp"
#include "oran/modcomp_utils.hpp"
#include "oran/numerology.hpp"
#include "oran/oran_errors.hpp"
#include "oran/pmi_beam_utils.hpp"
#include "oran/prach_utils.hpp"
#include "oran/srs_utils.hpp"
#include "oran_log.hpp"
#include "oran_pool.hpp"

namespace aerial::oran {

using aerial::casts::assume_cast;
using aerial::span_helpers::make_const_buffer_span;
using details::extract_prb_allocation;
using details::validate_prb_allocation;

namespace {

/// Maximum bytes in RA Type 0 bitmap (36 bytes = 288 bits, covers up to 275 PRBs)
constexpr std::size_t RA_TYPE0_BITMAP_SIZE = 36;

/// Read a uint16_t from a potentially unaligned address (e.g. __packed__ struct fields).
[[nodiscard]] std::uint16_t read_packed_u16(const void *ptr) noexcept {
    std::uint16_t val{};
    std::memcpy(&val, ptr, sizeof(val));
    return val;
}

/**
 * Extract beam IDs from a UL RX beamforming struct into a beam mapping.
 *
 * Reads beam IDs from the flexible array into a local buffer and delegates
 * to resolve_beam_mapping for the actual packing. UL channels always use
 * all-ports mask.
 *
 * @param[in] bf RX beamforming struct (flexible array must be backed by valid memory)
 * @param[in] bf_enabled Whether beamforming is enabled at the cell/config level
 * @param[in] num_antenna_ports System antenna port count (must be <= MAX_BEAM_MAPPING_PORTS)
 * @param[in] channel Channel type for resolution path selection
 * @param[in] remaining_bytes Bytes available from &bf to end of PDU (for bounds check)
 * @return Per-port beam mapping (empty if BF disabled or no interfaces)
 */
[[nodiscard]] BeamMapping extract_ul_beam_mapping(
        const scf_fapi_rx_beamforming_t &bf,
        const bool bf_enabled,
        const std::uint16_t num_antenna_ports,
        const ChannelType channel,
        const std::size_t remaining_bytes) {

    gsl_Expects(num_antenna_ports <= MAX_BEAM_MAPPING_PORTS);

    if (!bf_enabled || bf.dig_bf_interfaces == 0 || num_antenna_ports == 0) {
        return BeamMapping{};
    }
    const auto total = static_cast<std::size_t>(bf.num_prgs) * bf.dig_bf_interfaces;
    const std::size_t needed = sizeof(scf_fapi_rx_beamforming_t) + total * sizeof(std::uint16_t);
    if (needed > remaining_bytes) {
        NVLOGW_FMT(
                log_tag::CPLANE,
                "BF beam_idx[{}] requires {} bytes but only {} available",
                total,
                needed,
                remaining_bytes);
        return BeamMapping{};
    }

    const auto beam_count = std::min(total, static_cast<std::size_t>(MAX_BEAM_MAPPING_PORTS));
    std::array<std::uint16_t, MAX_BEAM_MAPPING_PORTS> beams{};
    for (std::size_t i = 0; i < beam_count; ++i) {
        // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-array-to-pointer-decay,hicpp-no-array-decay,cppcoreguidelines-pro-bounds-constant-array-index)
        beams[i] = read_packed_u16(&bf.beam_idx[i]);
    }

    const auto effective_mask = (std::uint64_t{1} << num_antenna_ports) - 1;
    return resolve_beam_mapping(
            std::span{beams.data(), beam_count}, effective_mask, num_antenna_ports, channel);
}

/**
 * Parse PDU header from payload
 *
 * @param[in] payload_ptr Pointer to payload data
 * @param[in] offset Current offset in payload
 * @param[out] pdu_type PDU type read from payload
 * @param[out] pdu_size PDU size read from payload (total size including header)
 * @note Uses make_const_buffer_span and memcpy for unaligned access; header size is
 *       sizeof(std::uint16_t)*2. Returns void.
 */
void parse_pdu_header(
        const std::uint8_t *payload_ptr,
        const std::size_t offset,
        scf_fapi_ul_tti_pdu_type_t &pdu_type,
        std::uint16_t &pdu_size) {
    // Create span from payload to avoid pointer arithmetic
    static constexpr auto HEADER_SIZE = sizeof(std::uint16_t) * 2;
    auto header_span = make_const_buffer_span(payload_ptr, offset + HEADER_SIZE).subspan(offset);

    // Read PDU type (using memcpy for unaligned access)
    std::uint16_t pdu_type_raw{};
    std::memcpy(&pdu_type_raw, header_span.data(), sizeof(std::uint16_t));
    pdu_type = static_cast<scf_fapi_ul_tti_pdu_type_t>(pdu_type_raw);

    // Read PDU size (using memcpy for unaligned access)
    std::memcpy(
            &pdu_size, header_span.subspan(sizeof(std::uint16_t)).data(), sizeof(std::uint16_t));
}

[[nodiscard]] tl::expected<std::uint64_t, std::error_code> calculate_pusch_port_mask(
        const scf_fapi_pusch_pdu_t &pdu,
        const scf_fapi_rx_beamforming_t &bf,
        const OranCPlaneConfig &config) noexcept {
    const auto &port_config = config.port_mask_config;
    if (config.ru_config.section_mode == RuSectionMode::SingleSection ||
        port_config.mimo_mode != MimoMode::MassiveMimo) {
        return PORT_MASK_ALL_PORTS;
    }

    if (bf.dig_bf_interfaces != 0) {
        return port_mask_n_bits(bf.dig_bf_interfaces);
    }

    const std::uint16_t dmrs_ports = pdu.dmrs_ports;
    const auto scid = pdu.scid;
    const auto mask = calculate_dmrs_port_mask(dmrs_ports, scid);
    if (mask == 0) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "PUSCH mMIMO port mask is zero: dmrs_ports=0x{:x} scid={} mimo_mode={}",
                dmrs_ports,
                scid,
                wise_enum::to_string(port_config.mimo_mode));
        return tl::unexpected(make_error_code(OranErrc::PortMaskZeroResult));
    }
    return mask;
}

[[nodiscard]] std::optional<std::uint8_t>
nth_set_dmrs_port(const std::uint16_t dmrs_ports, const std::uint8_t layer) noexcept {
    // Only bits 0-11 of the FAPI dmrs_ports field are port numbers; bit 15 is the
    // extended-range flag (see PortMaskParams). Scanning all 16 bits would return 15 as a
    // DMRS port, or let the flag satisfy the per-layer set-bit count.
    constexpr std::uint8_t DMRS_PORT_BIT_COUNT = 12U;
    std::uint8_t found{};
    for (std::uint8_t port = 0; port < DMRS_PORT_BIT_COUNT; ++port) {
        if ((dmrs_ports & static_cast<std::uint16_t>(1U << port)) == 0U) {
            continue;
        }
        if (found == layer) {
            return port;
        }
        ++found;
    }
    return std::nullopt;
}

[[nodiscard]] std::error_code populate_ulpi_pusch_chunk(
        PrbChunk &chunk,
        const scf_fapi_pusch_pdu_t &pdu,
        const std::uint16_t pusch_ordinal,
        const UlpiCPlaneConfig &ulpi) {
    const auto num_layers = pdu.num_of_layers;
    if (num_layers == 0U || num_layers > MAX_ULPI_LAYERS) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "ULPI-A PUSCH has {} layers, allowed 1..{}",
                num_layers,
                MAX_ULPI_LAYERS);
        return OranErrc::UnsupportedUlpiAContent;
    }
    // Per-layer ids are `base | layer`, so the layer index must fit entirely in the low L
    // bits the ueId format reserves for it. More layers than 2^L would alias into the UE
    // ordinal and hand two different layers the same ueId (CUS 7.5.3.10).
    const auto ueid_layer_bits = ulpi.ueid_layer_bits_configured != 0U
                                         ? ulpi.ueid_layer_bits_configured
                                         : ULPI_DEFAULT_UEID_LAYER_BITS;
    const auto max_layers_for_ueid = std::size_t{1} << ueid_layer_bits;
    if (num_layers > max_layers_for_ueid) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "ULPI-A PUSCH has {} layers, but ueId reserves only L={} layer bits ({} max)",
                num_layers,
                ueid_layer_bits,
                max_layers_for_ueid);
        return OranErrc::UnsupportedUlpiAContent;
    }
    if (pdu.dmrs_config_type != ULPI_DMRS_CONFIG_TYPE_1) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "ULPI-A supports DMRS Type 1 only (dmrs_config_type={})",
                pdu.dmrs_config_type);
        return OranErrc::UnsupportedUlpiAContent;
    }
    if (pdu.num_dmrs_cdm_groups_no_data != ULPI_SE24_CDM_WITHOUT_DATA) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "ULPI-A requires num_dmrs_cdm_groups_no_data={}, got {}",
                ULPI_SE24_CDM_WITHOUT_DATA,
                pdu.num_dmrs_cdm_groups_no_data);
        return OranErrc::UnsupportedUlpiAContent;
    }

    const auto base_ue_id = try_allocate_ulpi_base_ue_id(
            pusch_ordinal, ulpi.ueid_layer_bits_configured, ulpi.max_num_ues_supported);
    if (!base_ue_id.has_value()) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "ULPI-A base ueId allocation failed (ordinal={} L={} max_ues={})",
                pusch_ordinal,
                ueid_layer_bits,
                ulpi.max_num_ues_supported);
        return OranErrc::UnsupportedUlpiAContent;
    }

    UlpiLayerTable table{};
    table.num_layers = num_layers;
    for (std::uint8_t layer = 0; layer < num_layers; ++layer) {
        const auto dmrs_port = nth_set_dmrs_port(pdu.dmrs_ports, layer);
        if (!dmrs_port.has_value()) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "ULPI-A dmrs_ports=0x{:x} does not have {} set bits for {} layers",
                    pdu.dmrs_ports,
                    num_layers,
                    num_layers);
            return OranErrc::UnsupportedUlpiAContent;
        }
        const auto ue_id = static_cast<std::uint16_t>(*base_ue_id | layer);
        if (ue_id > ULPI_UEID_MAX) { // also rejects the non-UE sentinel, which is above the max
            NVLOGE_FMT(
                    log_tag::CPLANE, AERIAL_ORAN_FH_EVENT, "ULPI-A ueId {} is out of range", ue_id);
            return OranErrc::UnsupportedUlpiAContent;
        }
        table.layers.at(layer) = UlpiLayerEntry{
                .ue_id = ue_id,
                .port_list_index = static_cast<std::uint8_t>(layer + 1U),
                .dmrs_port_number = *dmrs_port,
        };
    }

    chunk.ulpi = table;
    chunk.ulpi_ext24 = UlpiExt24Config{
            .dmrs_symbol_mask = pdu.ul_dmrs_sym_pos,
            .scrambling = pdu.ul_dmrs_scrambling_id,
            .nscid = pdu.scid,
    };
    chunk.ulpi_pdu_ordinal = static_cast<std::uint16_t>(pusch_ordinal + 1U);
    return {};
}

/**
 * Extract PUSCH PDU chunk(s)
 *
 * Supports both RA Type 0 (bitmap) and RA Type 1 (contiguous).
 * RA Type 0 may produce multiple chunks from a single PDU.
 *
 * @param[in] payload_ptr Pointer to payload data
 * @param[in] offset Current offset in payload
 * @param[out] chunks Vector to append chunks into
 * @return std::error_code: OranErrc::Success (0) on success; on failure one of
 *         OranErrc::InvalidPrbAllocationRbSizeZero, InvalidPrbAllocationNumSymbolsZero,
 *         InvalidPrbAllocationExceedsSlot, TooManyPdus, or errors from RA Type 0 parsing
 */
[[nodiscard]] std::error_code extract_pusch_chunk(
        const std::uint8_t *payload_ptr,
        const std::size_t offset,
        const std::size_t pdu_config_size,
        const std::uint16_t pusch_ordinal,
        const OranCPlaneConfig &config,
        BfwSlotState &bfw,
        const std::span<const DynamicBfwAllocationId> slot_allocations,
        std::vector<PrbChunk> &chunks) {
    const auto &port_config = config.port_mask_config;
    auto payload_span = make_const_buffer_span(payload_ptr, offset + sizeof(scf_fapi_pusch_pdu_t));
    const auto *pusch_pdu =
            assume_cast<const scf_fapi_pusch_pdu_t>(payload_span.subspan(offset).data());

    // Cell-level all-or-nothing: every PUSCH PDU on an ULPI-on cell is PuschUlpi.
    // FAPI does not participate. PUCCH / PRACH / SRS keep their own extractors.
    const ChannelType pusch_channel =
            config.ulpi_enabled() ? ChannelType::PuschUlpi : ChannelType::Pusch;
    if (config.ulpi_enabled() && pusch_pdu->transform_precoding == 0) {
        // SCF: transform_precoding == 0 enables DFT-s-OFDM. Phase-1 ULPI-A is CP-OFDM only.
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "ULPI-A does not support DFT-s-OFDM PUSCH (transform_precoding=0)");
        return OranErrc::UnsupportedUlpiAContent;
    }

    const PrbChunk base{
            .port_mask = PORT_MASK_ALL_PORTS,
            .rb_start = 0,
            .rb_size = 0,
            .re_mask = RE_MASK_ALL_RES,
            .start_symbol_index = pusch_pdu->start_symbol_index,
            .num_of_symbols = pusch_pdu->num_of_symbols,
            .channel_type = pusch_channel,
    };
    // PUSCH only supports RA Type 1 (contiguous rb_start/rb_size), which always
    // produces exactly one chunk via push_back.
    static constexpr std::uint8_t PUSCH_RA_TYPE = 1;

    const auto result = extract_prb_allocation(
            PUSCH_RA_TYPE,
            std::span{&pusch_pdu->rb_bitmap[0], RA_TYPE0_BITMAP_SIZE},
            pusch_pdu->bwp.bwp_start,
            base,
            pusch_pdu->rb_start,
            pusch_pdu->rb_size,
            chunks);
    if (!result.has_value()) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "PUSCH PRB allocation extraction failed: {}",
                result.error().message());
        return result.error();
    }

    if (config.ulpi_enabled()) {
        // C17: skip BFW/SE11. The RU derives beamforming from SE24 DMRS config.
        return populate_ulpi_pusch_chunk(chunks.back(), *pusch_pdu, pusch_ordinal, *config.ulpi);
    }

    const auto bf_off_result = details::compute_pusch_bf_offset(
            payload_ptr,
            offset,
            pusch_pdu->pdu_bitmap,
            pusch_pdu->transform_precoding,
            pdu_config_size);
    if (!bf_off_result) {
        return bf_off_result.error();
    }
    const auto pusch_bf_off = offset + *bf_off_result;
    const auto bf_remaining = pdu_config_size - *bf_off_result;
    if (bf_remaining < sizeof(scf_fapi_rx_beamforming_t)) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "PUSCH BF header requires {} bytes but only {} available",
                sizeof(scf_fapi_rx_beamforming_t),
                bf_remaining);
        return OranErrc::PduPayloadOutOfBounds;
    }
    const auto *pusch_bf = assume_cast<const scf_fapi_rx_beamforming_t>(
            make_const_buffer_span(payload_ptr, pusch_bf_off + sizeof(scf_fapi_rx_beamforming_t))
                    .subspan(pusch_bf_off)
                    .data());
    const auto pusch_beam_mapping = extract_ul_beam_mapping(
            *pusch_bf,
            port_config.bf_enabled,
            // FAPI BF payload is still UL-antenna sized; ULPI eAxC count is used at ST5 emit.
            port_config.num_ports(ChannelType::Pusch),
            ChannelType::Pusch,
            bf_remaining);
    // RA Type 1 always produces exactly one chunk (pushed above)
    auto &pusch_chunk = chunks.back();
    const auto pusch_mask = calculate_pusch_port_mask(*pusch_pdu, *pusch_bf, config);
    if (!pusch_mask.has_value()) {
        return pusch_mask.error();
    }
    pusch_chunk.port_mask = *pusch_mask;
    pusch_chunk.beam_mapping = pusch_beam_mapping;
    pusch_chunk.bfw.static_prg_size = pusch_bf->prg_size;
    pusch_chunk.bfw.static_num_prgs = pusch_bf->num_prgs;

    const bool dynamic_bfw_requested = config.port_mask_config.mimo_mode == MimoMode::MassiveMimo &&
                                       pusch_bf->dig_bf_interfaces == 0;
    if (dynamic_bfw_requested) {
        if (config.bfw_slot.completion_records.empty()) {
            // Common case: no adjacent completion list. Omit Ext11, no log.
            pusch_chunk.bfw.static_prg_size = 0;
            pusch_chunk.bfw.static_num_prgs = 0;
            return {};
        }

        auto source_index = append_dynamic_bfw_source_descriptor(
                config.bfw_slot.completion_records,
                bfw,
                DynamicBfwDescriptorRequest{
                        .target_pdu_index = pusch_ordinal,
                        .rnti = pusch_pdu->rnti,
                        .rb_start = pusch_chunk.rb_start,
                        .rb_size = pusch_chunk.rb_size,
                        .num_layers = pusch_pdu->num_of_layers,
                        .start_symbol = pusch_chunk.start_symbol_index,
                        .num_symbols = pusch_chunk.num_of_symbols,
                        .port_mask = *pusch_mask},
                MissingCompletionLogPolicy::Suppress,
                slot_allocations);
        if (!source_index) {
            // Mixed static+dynamic UEG (nrSim 90608): prior-slot CVI can cover
            // other UEs while this PUSCH has no record. Legacy omits Ext11 for
            // that UE and still sends the slot.
            if (source_index.error() == OranErrc::DynamicBfwCompletionRecordNotFound) {
                pusch_chunk.bfw.static_prg_size = 0;
                pusch_chunk.bfw.static_num_prgs = 0;
                return {};
            }
            return source_index.error();
        }
        pusch_chunk.bfw.set_scalar_dynamic_source(
                *source_index, bfw.dynamic_source_descriptors[*source_index]);
    }

    return {};
}

[[nodiscard]] tl::expected<std::uint64_t, std::error_code>
calculate_pucch_port_mask(const scf_fapi_rx_beamforming_t &bf, const OranCPlaneConfig &config) {
    const auto &port_config = config.port_mask_config;
    if (config.ru_config.section_mode != RuSectionMode::SingleSection &&
        port_config.mimo_mode == MimoMode::MassiveMimo) {
        if (bf.dig_bf_interfaces == 0) {
            NVLOGE_FMT(
                    log_tag::FAPI,
                    AERIAL_FAPI_EVENT,
                    "Invalid PUCCH MassiveMIMO beamforming: dig_bf_interfaces is zero");
            return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
        }
        return port_mask_n_bits(bf.dig_bf_interfaces);
    }
    return PORT_MASK_ALL_PORTS;
}

[[nodiscard]] bool has_existing_pucch_physical_chunk(
        const PrbChunk &candidate, const std::vector<PrbChunk> &chunks) noexcept {
    // Multiple PUCCH PDUs can describe the same ORAN section when their PRB, symbol, and RE
    // allocation match. PUCCH code-domain fields such as cyclic shift/OCC are multiplexing
    // details within that section and are not part of the C-plane physical grid key, so emit
    // one chunk per allocation. Scan in reverse order because matching PUCCH allocations are
    // expected to arrive adjacent or near-adjacent in FAPI order.
    return std::ranges::any_of(chunks.rbegin(), chunks.rend(), [&candidate](const PrbChunk &chunk) {
        return chunk.channel_type == ChannelType::Pucch && chunk.rb_start == candidate.rb_start &&
               chunk.rb_size == candidate.rb_size && chunk.port_mask == candidate.port_mask &&
               chunk.re_mask == candidate.re_mask &&
               chunk.start_symbol_index == candidate.start_symbol_index &&
               chunk.num_of_symbols == candidate.num_of_symbols;
    });
}

[[nodiscard]] std::error_code
append_pucch_chunk_if_new(std::vector<PrbChunk> &chunks, const PrbChunk &candidate) {
    if (!has_existing_pucch_physical_chunk(candidate, chunks)) {
        if (const auto ec = ensure_vector_capacity(chunks, "chunks")) {
            return ec;
        }
        chunks.emplace_back(candidate);
    }
    return {};
}

/**
 * Extract PUCCH PDU chunk(s) with frequency hopping support
 *
 * Pushes one or two chunks directly into the output vector.
 * When freq_hop_flag != 0, PUCCH transmission hops between two PRB locations:
 * - First hop: Symbols 0 to floor(num_of_symbols/2) - 1 at prb_start
 * - Second hop: Remaining symbols at second_hop_prb
 *
 * @param[in] payload_ptr Pointer to payload data
 * @param[in] offset Current offset in payload (after PDU header)
 * @param[in] pdu_config_size Size of PDU config region
 * @param[in] config ORAN conversion configuration
 * @param[out] chunks Vector to append chunks into
 * @return std::error_code on failure
 */
[[nodiscard]] std::error_code extract_pucch_chunk(
        const std::uint8_t *payload_ptr,
        const std::size_t offset,
        const std::size_t pdu_config_size,
        const OranCPlaneConfig &config,
        std::vector<PrbChunk> &chunks) {
    const auto &port_config = config.port_mask_config;
    auto pdu_span = make_const_buffer_span(payload_ptr, offset + sizeof(scf_fapi_pucch_pdu_t));
    const auto *pdu = assume_cast<const scf_fapi_pucch_pdu_t>(pdu_span.subspan(offset).data());

    const auto abs_rb_start = static_cast<std::uint16_t>(pdu->bwp.bwp_start + pdu->prb_start);

    const auto pucch_bf_off = offset + sizeof(scf_fapi_pucch_pdu_t);
    const auto bf_remaining = pdu_config_size - sizeof(scf_fapi_pucch_pdu_t);
    const auto *pucch_bf = assume_cast<const scf_fapi_rx_beamforming_t>(
            make_const_buffer_span(payload_ptr, pucch_bf_off + sizeof(scf_fapi_rx_beamforming_t))
                    .subspan(pucch_bf_off)
                    .data());
    const auto pucch_beam_mapping = extract_ul_beam_mapping(
            *pucch_bf,
            port_config.bf_enabled,
            port_config.num_ports(ChannelType::Pucch),
            ChannelType::Pucch,
            bf_remaining);
    const auto pucch_port_mask = calculate_pucch_port_mask(*pucch_bf, config);
    if (!pucch_port_mask) {
        return pucch_port_mask.error();
    }

    if (pdu->freq_hop_flag != 0) {
        const auto half_symbols = static_cast<std::uint8_t>(pdu->num_of_symbols / 2);

        if (auto ec = validate_prb_allocation(pdu->prb_size, half_symbols, pdu->start_symbol_index);
            ec) {
            NVLOGW_FMT(
                    log_tag::FAPI,
                    "Invalid PUCCH first hop: rb_size={}, num_symbols={}, start_symbol={}",
                    pdu->prb_size,
                    half_symbols,
                    pdu->start_symbol_index);
            return ec;
        }

        if (const auto ec = append_pucch_chunk_if_new(
                    chunks,
                    PrbChunk{
                            .port_mask = *pucch_port_mask,
                            .beam_mapping = pucch_beam_mapping,
                            .rb_start = abs_rb_start,
                            .rb_size = pdu->prb_size,
                            .re_mask = RE_MASK_ALL_RES,
                            .bfw = {.static_prg_size = pucch_bf->prg_size,
                                    .static_num_prgs = pucch_bf->num_prgs},
                            .start_symbol_index = pdu->start_symbol_index,
                            .num_of_symbols = half_symbols,
                            .channel_type = ChannelType::Pucch,
                    });
            ec) {
            return ec;
        }
        const auto second_start = static_cast<std::uint8_t>(pdu->start_symbol_index + half_symbols);
        const auto second_symbols = static_cast<std::uint8_t>(pdu->num_of_symbols - half_symbols);

        if (auto ec = validate_prb_allocation(pdu->prb_size, second_symbols, second_start); ec) {
            NVLOGW_FMT(
                    log_tag::FAPI,
                    "Invalid PUCCH second hop: rb_size={}, num_symbols={}, start_symbol={}",
                    pdu->prb_size,
                    second_symbols,
                    second_start);
            return ec;
        }

        if (const auto ec = append_pucch_chunk_if_new(
                    chunks,
                    PrbChunk{
                            .port_mask = *pucch_port_mask,
                            .beam_mapping = pucch_beam_mapping,
                            .rb_start = static_cast<std::uint16_t>(
                                    pdu->bwp.bwp_start + pdu->second_hop_prb),
                            .rb_size = pdu->prb_size,
                            .re_mask = RE_MASK_ALL_RES,
                            .bfw = {.static_prg_size = pucch_bf->prg_size,
                                    .static_num_prgs = pucch_bf->num_prgs},
                            .start_symbol_index = second_start,
                            .num_of_symbols = second_symbols,
                            .channel_type = ChannelType::Pucch,
                    });
            ec) {
            return ec;
        }
    } else {
        if (auto ec = validate_prb_allocation(
                    pdu->prb_size, pdu->num_of_symbols, pdu->start_symbol_index);
            ec) {
            NVLOGW_FMT(
                    log_tag::FAPI,
                    "Invalid PUCCH chunk: rb_size={}, num_symbols={}, start_symbol={}",
                    pdu->prb_size,
                    pdu->num_of_symbols,
                    pdu->start_symbol_index);
            return ec;
        }

        if (const auto ec = append_pucch_chunk_if_new(
                    chunks,
                    PrbChunk{
                            .port_mask = *pucch_port_mask,
                            .beam_mapping = pucch_beam_mapping,
                            .rb_start = abs_rb_start,
                            .rb_size = pdu->prb_size,
                            .re_mask = RE_MASK_ALL_RES,
                            .bfw = {.static_prg_size = pucch_bf->prg_size,
                                    .static_num_prgs = pucch_bf->num_prgs},
                            .start_symbol_index = pdu->start_symbol_index,
                            .num_of_symbols = pdu->num_of_symbols,
                            .channel_type = ChannelType::Pucch,
                    });
            ec) {
            return ec;
        }
    }

    return {};
}

/**
 * Extract SRS PDU chunk
 *
 * Matches STORE_REPLAY=OFF calc_start_prb: n_SRS_base from slot timing, then
 * 38.211 accumulation over b = 0..B_SRS (b_hop is not an on/off flag).
 * The UL TTI dispatcher expands the PDU into per-symbol chunks so C-plane
 * matches legacy finalize_srs_slot (numSymbols=1 per OFDM symbol).
 *
 * @param[in] payload_ptr Pointer to payload data
 * @param[in] offset Current offset in payload (after PDU header)
 * @param[in] sfn System frame number
 * @param[in] slot Slot within frame
 * @param[in] mu Numerology (0-4)
 * @param[in] hop_index Intra-slot hop index (0 .. n_hops_in_slot-1)
 * @return PRB chunk or error code
 */
// internal helper; parameter order is fixed by the caller contract
[[nodiscard]] tl::expected<PrbChunk, std::error_code> extract_srs_chunk(
        const std::uint8_t *payload_ptr,
        const std::size_t offset,
        // internal helper; parameter order is fixed by the caller contract
        const std::uint16_t sfn,
        // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
        const std::uint16_t slot,
        const std::uint8_t mu,
        const std::uint8_t hop_index) {
    auto pdu_span = make_const_buffer_span(payload_ptr, offset + sizeof(scf_fapi_srs_pdu_t));
    const auto *pdu = assume_cast<const scf_fapi_srs_pdu_t>(pdu_span.subspan(offset).data());

    // slots_per_frame = 10 * 2^mu (3GPP TS 38.211)
    const auto slots_per_frame = SUBFRAMES_PER_FRAME * (1U << mu);
    const auto absolute_slot = static_cast<std::uint64_t>(sfn) * slots_per_frame + slot;

    const SrsSlotOffsetParams slot_offset_params{
            .absolute_slot = absolute_slot,
            .t_offset = pdu->t_offset,
            .t_srs = pdu->t_srs,
            .num_symbols_idx = pdu->num_symbols,
            .num_repetitions_idx = pdu->num_repetitions,
            .resource_type = pdu->resource_type,
            .frequency_hopping = pdu->frequency_hopping,
    };
    const auto n_srs_base = calculate_srs_slot_offset(slot_offset_params);

    const SrsAllocationParams params{
            .frequency_shift = pdu->frequency_shift,
            .config_index = pdu->config_index,
            .bandwidth_index = pdu->bandwidth_index,
            .frequency_position = pdu->frequency_position,
            .slot_offset = n_srs_base,
            .hop_index = hop_index,
            .frequency_hopping = pdu->frequency_hopping,
    };

    const auto srs_result = calculate_srs_allocation(params);
    if (!srs_result) {
        NVLOGW_FMT(
                log_tag::FAPI,
                "SRS allocation calculation failed: config_index={}, bandwidth_index={}, error={}",
                pdu->config_index,
                pdu->bandwidth_index,
                wise_enum::to_string(srs_result.error()));
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }

    const PrbChunk chunk{
            .port_mask = PORT_MASK_ALL_PORTS,
            .rb_start = static_cast<std::uint16_t>(pdu->bwp.bwp_start + srs_result->rb_start),
            .rb_size = srs_result->rb_size,
            .re_mask = RE_MASK_ALL_RES,
            .start_symbol_index = pdu->time_start_position,
            .num_of_symbols = srs_num_symbols_from_index(pdu->num_symbols),
            .channel_type = ChannelType::Srs,
    };
    if (auto ec = validate_prb_allocation(
                chunk.rb_size, chunk.num_of_symbols, chunk.start_symbol_index);
        ec) {
        NVLOGW_FMT(
                log_tag::FAPI,
                "Invalid SRS chunk: rb_size={}, num_symbols={}, start_symbol={}",
                chunk.rb_size,
                chunk.num_of_symbols,
                chunk.start_symbol_index);
        return tl::unexpected(ec);
    }

    return chunk;
}

[[nodiscard]] tl::expected<std::uint64_t, std::error_code>
calculate_prach_port_mask(const scf_fapi_rx_beamforming_t &bf, const OranCPlaneConfig &config) {
    const auto &port_config = config.port_mask_config;
    if (config.ru_config.section_mode != RuSectionMode::SingleSection &&
        port_config.mimo_mode == MimoMode::MassiveMimo) {
        if (bf.dig_bf_interfaces == 0) {
            NVLOGE_FMT(
                    log_tag::FAPI,
                    AERIAL_FAPI_EVENT,
                    "Invalid PRACH MassiveMIMO beamforming: dig_bf_interfaces is zero");
            return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
        }
        return port_mask_n_bits(bf.dig_bf_interfaces);
    }
    return PORT_MASK_ALL_PORTS;
}

/**
 * Extract PRACH PDU chunk
 *
 * Validates FD occasion index and extracts chunk with Section Type 3 fields.
 *
 * @param[in] payload_ptr Pointer to payload data
 * @param[in] offset Current offset in payload (after PDU header)
 * @param[in] prach_config PRACH configuration with mu and freq_offsets
 * @return PRB chunk or error code
 */
[[nodiscard]] tl::expected<PrbChunk, std::error_code> extract_prach_chunk(
        const std::uint8_t *payload_ptr,
        const std::size_t offset,
        const std::size_t pdu_config_size,
        const OranCPlaneConfig &config,
        const PrachConfig &prach_config) {
    const auto &port_config = config.port_mask_config;
    auto pdu_span = make_const_buffer_span(payload_ptr, offset + sizeof(scf_fapi_prach_pdu_t));
    const auto *pdu = assume_cast<const scf_fapi_prach_pdu_t>(pdu_span.subspan(offset).data());

    const auto fd_occasion_idx = pdu->num_ra;
    if (fd_occasion_idx >= prach_config.num_prach_fd_occasions ||
        fd_occasion_idx >= MAX_PRACH_FD_OCCASIONS) {
        NVLOGW_FMT(
                log_tag::FAPI,
                "PRACH FD occasion index {} out of bounds (configured={}, max={})",
                fd_occasion_idx,
                prach_config.num_prach_fd_occasions,
                MAX_PRACH_FD_OCCASIONS);
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }

    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-constant-array-index) - bounds checked above
    const std::int32_t freq_offset = prach_config.prach_freq_offsets[fd_occasion_idx];

    const PrachPrbParams prb_params{
            .prach_format = pdu->prach_format,
            .mu = prach_config.mu,
    };

    const auto prb_result = calculate_prach_num_prbs(prb_params);
    if (!prb_result) {
        NVLOGW_FMT(
                log_tag::FAPI,
                "PRACH PRB calculation failed: prach_format={}, mu={}, error={}",
                pdu->prach_format,
                prach_config.mu,
                wise_enum::to_string(prb_result.error()));
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }

    const auto format_info = get_prach_format_info(pdu->prach_format);
    if (!format_info) {
        NVLOGW_FMT(
                log_tag::FAPI,
                "PRACH format info lookup failed: prach_format={}",
                pdu->prach_format);
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }

    const auto bf_remaining = pdu_config_size - offsetof(scf_fapi_prach_pdu_t, beam_index);
    const auto prach_beam_mapping = extract_ul_beam_mapping(
            pdu->beam_index,
            port_config.bf_enabled,
            port_config.num_ports(ChannelType::Prach),
            ChannelType::Prach,
            bf_remaining);
    const auto prach_port_mask = calculate_prach_port_mask(pdu->beam_index, config);
    if (!prach_port_mask) {
        return tl::unexpected(prach_port_mask.error());
    }

    return PrbChunk{
            .port_mask = *prach_port_mask,
            .beam_mapping = prach_beam_mapping,
            .prach_freq_offset = freq_offset,
            .rb_start = 0, // PRACH always uses startPrbc=0
            .rb_size = *prb_result,
            .re_mask = RE_MASK_ALL_RES,
            .bfw = {.static_prg_size = pdu->beam_index.prg_size,
                    .static_num_prgs = pdu->beam_index.num_prgs},
            .start_symbol_index = pdu->prach_start_symbol,
            .num_of_symbols = format_info->num_symbols,
            .channel_type = ChannelType::Prach,
            .prach_filter_index = format_info->filter_index,
    };
}

/// Validate that a UL PDU config region is large enough for its type.
/// PUSCH BF offset is data-dependent; only the base struct is checked here.
[[nodiscard]] std::error_code validate_ul_pdu_size(
        const scf_fapi_ul_tti_pdu_type_t pdu_type, const std::size_t pdu_config_size) noexcept {
    std::size_t min_size{};
    switch (pdu_type) {
    case UL_TTI_PDU_TYPE_PUSCH:
        min_size = sizeof(scf_fapi_pusch_pdu_t);
        break;
    case UL_TTI_PDU_TYPE_PUCCH:
        min_size = sizeof(scf_fapi_pucch_pdu_t) + sizeof(scf_fapi_rx_beamforming_t);
        break;
    case UL_TTI_PDU_TYPE_SRS:
        min_size = sizeof(scf_fapi_srs_pdu_t);
        break;
    case UL_TTI_PDU_TYPE_PRACH:
        min_size = sizeof(scf_fapi_prach_pdu_t);
        break;
    default:
        return {};
    }
    if (pdu_config_size < min_size) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "UL PDU config size {} too small for type {} (minimum {})",
                pdu_config_size,
                static_cast<std::uint16_t>(pdu_type),
                min_size);
        return OranErrc::PduPayloadOutOfBounds;
    }
    return {};
}

/**
 * Extract chunk(s) from a single UL PDU
 *
 * Dispatches to the appropriate extraction function based on PDU type.
 * PUSCH with RA Type 0 and PUCCH with hopping may produce multiple chunks.
 *
 * @param[in] pdu_type PDU type enum
 * @param[in] payload_ptr Pointer to payload data
 * @param[in] config_offset Offset to PDU config within payload
 * @param[in] prach_config PRACH configuration (contains mu for SRS)
 * @param[in] sfn System frame number (for SRS hopping)
 * @param[in] slot Slot within frame (for SRS hopping)
 * @param[out] chunks Vector to append chunks into
 * @return Error code on failure
 */
[[nodiscard]] std::error_code extract_ul_pdu_chunk(
        scf_fapi_ul_tti_pdu_type_t pdu_type,
        const std::uint8_t *payload_ptr,
        std::size_t config_offset,
        std::size_t pdu_config_size,
        const OranCPlaneConfig &config,
        const PrachConfig &prach_config,
        std::uint16_t sfn,
        std::uint16_t slot,
        BfwSlotState &bfw,
        std::uint16_t &pusch_ordinal,
        const std::span<const DynamicBfwAllocationId> slot_allocations,
        std::vector<PrbChunk> &chunks) {
    switch (pdu_type) {
    case UL_TTI_PDU_TYPE_PUSCH: {
        const auto current_pusch_ordinal = pusch_ordinal++;
        return extract_pusch_chunk(
                payload_ptr,
                config_offset,
                pdu_config_size,
                current_pusch_ordinal,
                config,
                bfw,
                slot_allocations,
                chunks);
    }

    case UL_TTI_PDU_TYPE_PUCCH:
        return extract_pucch_chunk(payload_ptr, config_offset, pdu_config_size, config, chunks);

    case UL_TTI_PDU_TYPE_SRS: {
        // Match STORE_REPLAY=OFF C-plane from fh.cpp. finalize_srs_slot (OTHER_MODE)
        // allocates a new prb_info_t per occupied OFDM symbol (constructor
        // numSymbols=1) and registers it with update_prb_sym_list(..., numSym=1).
        // FhProxy then walks slot_info.symbols[s][SRS], sets startSymbolId=s,
        // and copies sect.numSymbol from prb_info (always 1 for SRS). Legacy
        // calc_start_prb also assigns a hop PRB group per repetition:
        // hop_idx = symbol_offset / nRepetitions. Recompute allocation per
        // symbol so later hops do not reuse the first hop's rb_start.
        auto pdu_span =
                make_const_buffer_span(payload_ptr, config_offset + sizeof(scf_fapi_srs_pdu_t));
        const auto *pdu =
                assume_cast<const scf_fapi_srs_pdu_t>(pdu_span.subspan(config_offset).data());
        const auto num_syms = srs_num_symbols_from_index(pdu->num_symbols);
        const auto rep_factor = srs_rep_factor_from_index(pdu->num_repetitions);
        if (num_syms == 0) {
            auto result =
                    extract_srs_chunk(payload_ptr, config_offset, sfn, slot, prach_config.mu, 0);
            return result ? make_error_code(OranErrc::InvalidParameter) : result.error();
        }
        for (std::uint8_t i = 0; i < num_syms; ++i) {
            const auto hop_index =
                    (rep_factor == 0) ? std::uint8_t{0} : static_cast<std::uint8_t>(i / rep_factor);
            auto result = extract_srs_chunk(
                    payload_ptr, config_offset, sfn, slot, prach_config.mu, hop_index);
            if (!result) {
                return result.error();
            }
            if (const auto ec = ensure_vector_capacity(chunks, "chunks")) {
                return ec;
            }
            result->start_symbol_index = static_cast<std::uint8_t>(pdu->time_start_position + i);
            result->num_of_symbols = 1;
            chunks.push_back(*result);
        }
        return {};
    }

    case UL_TTI_PDU_TYPE_PRACH: {
        auto result = extract_prach_chunk(
                payload_ptr, config_offset, pdu_config_size, config, prach_config);
        if (!result) {
            return result.error();
        }
        if (const auto ec = ensure_vector_capacity(chunks, "chunks")) {
            return ec;
        }
        chunks.push_back(*result);
        return {};
    }

    default:
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Unknown UL PDU type: {}",
                static_cast<std::uint16_t>(pdu_type));
        return make_error_code(OranErrc::InvalidParameter);
    }
}

// One identity per dynamic-BFW PUSCH. Embedded storage: this walk runs every slot.
inline constexpr std::size_t MAX_DYNAMIC_PUSCH_ALLOCATIONS = 256;
using DynamicPuschAllocationList =
        aerial::static_vector<DynamicBfwAllocationId, MAX_DYNAMIC_PUSCH_ALLOCATIONS>;

/**
 * Collect dynamic-BFW PUSCH allocation identities for one slot.
 *
 * The leftover-RNTI bind needs every co-scheduled allocation, not only the PDU
 * currently being converted. @p allocations is fixed-capacity and is cleared
 * before it is filled.
 *
 * @param[in] request UL_TTI.request payload
 * @param[in] body_len Request body size in bytes
 * @param[in] config UL conversion configuration
 * @param[out] allocations Dynamic-BFW PUSCH identities for this slot
 * @return Empty error code on success, or a parse or capacity error
 */
[[nodiscard]] std::error_code collect_dynamic_pusch_allocations(
        const scf_fapi_ul_tti_req_t &request,
        const std::size_t body_len,
        const OranCPlaneConfig &config,
        DynamicPuschAllocationList &allocations) {
    allocations.clear();
    if (config.ulpi_enabled() || config.port_mask_config.mimo_mode != MimoMode::MassiveMimo ||
        config.bfw_slot.completion_records.empty() || request.num_pdus == 0) {
        return {};
    }

    static constexpr std::size_t REQUEST_HEADER_SIZE =
            offsetof(scf_fapi_ul_tti_req_t, payload) - sizeof(scf_fapi_body_header_t);
    if (body_len < REQUEST_HEADER_SIZE) {
        return {};
    }
    const std::size_t payload_size = body_len - REQUEST_HEADER_SIZE;
    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-array-to-pointer-decay,hicpp-no-array-decay)
    const auto *payload_ptr = request.payload;
    static constexpr std::size_t PDU_HEADER_SIZE = sizeof(std::uint16_t) * 2;
    std::size_t offset{};

    for (std::uint8_t pdu_idx = 0; pdu_idx < request.num_pdus; ++pdu_idx) {
        if (offset + PDU_HEADER_SIZE > payload_size) {
            return OranErrc::PduPayloadOutOfBounds;
        }
        scf_fapi_ul_tti_pdu_type_t pdu_type{};
        std::uint16_t pdu_size{};
        parse_pdu_header(payload_ptr, offset, pdu_type, pdu_size);
        const auto pdu_size_bytes = static_cast<std::size_t>(pdu_size);
        if (pdu_size_bytes < PDU_HEADER_SIZE || offset + pdu_size_bytes > payload_size) {
            return OranErrc::PduPayloadOutOfBounds;
        }
        const std::size_t config_offset = offset + PDU_HEADER_SIZE;
        const std::size_t pdu_config_size = pdu_size_bytes - PDU_HEADER_SIZE;
        offset += pdu_size_bytes;
        if (pdu_type != UL_TTI_PDU_TYPE_PUSCH) {
            continue;
        }
        if (const auto ec = validate_ul_pdu_size(pdu_type, pdu_config_size)) {
            return ec;
        }

        auto payload_span =
                make_const_buffer_span(payload_ptr, config_offset + sizeof(scf_fapi_pusch_pdu_t));
        const auto *pusch_pdu =
                assume_cast<const scf_fapi_pusch_pdu_t>(payload_span.subspan(config_offset).data());
        const auto bf_off_result = details::compute_pusch_bf_offset(
                payload_ptr,
                config_offset,
                pusch_pdu->pdu_bitmap,
                pusch_pdu->transform_precoding,
                pdu_config_size);
        if (!bf_off_result) {
            return bf_off_result.error();
        }
        const auto pusch_bf_off = config_offset + *bf_off_result;
        if (*bf_off_result > pdu_config_size ||
            pdu_config_size - *bf_off_result < sizeof(scf_fapi_rx_beamforming_t)) {
            return OranErrc::PduPayloadOutOfBounds;
        }
        const auto *pusch_bf = assume_cast<const scf_fapi_rx_beamforming_t>(
                make_const_buffer_span(
                        payload_ptr, pusch_bf_off + sizeof(scf_fapi_rx_beamforming_t))
                        .subspan(pusch_bf_off)
                        .data());
        if (pusch_bf->dig_bf_interfaces != 0) {
            continue;
        }
        if (allocations.size() == allocations.capacity()) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "Dynamic PUSCH allocation list is full ({})",
                    allocations.capacity());
            return OranErrc::TooManyPdus;
        }
        const auto rb_start = static_cast<std::uint16_t>(
                static_cast<std::uint32_t>(pusch_pdu->bwp.bwp_start) + pusch_pdu->rb_start);
        allocations.push_back(DynamicBfwAllocationId{
                .rnti = pusch_pdu->rnti, .rb_start = rb_start, .rb_size = pusch_pdu->rb_size});
    }
    return {};
}

} // namespace

tl::expected<std::size_t, std::error_code> details::compute_pusch_bf_offset(
        const std::uint8_t *payload_ptr,
        const std::size_t pdu_offset,
        const std::uint16_t pdu_bitmap,
        const std::uint8_t transform_precoding,
        const std::size_t pdu_config_size) {
    static constexpr std::uint16_t PUSCH_BITMAP_DATA = 0x1U;
    static constexpr std::uint16_t PUSCH_BITMAP_UCI = 0x2U;
    static constexpr std::uint16_t PUSCH_BITMAP_PTRS = 0x4U;
    static constexpr std::uint16_t PUSCH_BITMAP_DFTS_OFDM = 0x8U;

    auto check_bounds = [pdu_config_size](std::size_t offset, std::size_t needed) {
        return offset + needed <= pdu_config_size;
    };

    std::size_t offset = sizeof(scf_fapi_pusch_pdu_t);

    if ((pdu_bitmap & PUSCH_BITMAP_DATA) != 0U) {
        offset += sizeof(scf_fapi_pusch_data_t);
    }
    if ((pdu_bitmap & PUSCH_BITMAP_UCI) != 0U) {
        offset += sizeof(scf_fapi_pusch_uci_t);
    }
    if ((pdu_bitmap & PUSCH_BITMAP_PTRS) != 0U) {
        if (!check_bounds(offset, sizeof(scf_fapi_pusch_ptrs_t))) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "PTRS header at offset {} exceeds PDU bounds",
                    offset);
            return tl::unexpected(make_error_code(OranErrc::PduPayloadOutOfBounds));
        }
        const auto *ptrs = assume_cast<const scf_fapi_pusch_ptrs_t>(
                std::next(payload_ptr, static_cast<std::ptrdiff_t>(pdu_offset + offset)));
        const std::size_t ptrs_size = sizeof(scf_fapi_pusch_ptrs_t) +
                                      static_cast<std::size_t>(ptrs->num_ptrs_ports) *
                                              sizeof(scf_fapi_pusch_ptrs_port_info_t) +
                                      sizeof(scf_fapi_pusch_ptrs_end_t);
        if (!check_bounds(offset, ptrs_size)) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "PTRS section ({} bytes) at offset {} exceeds PDU bounds",
                    ptrs_size,
                    offset);
            return tl::unexpected(make_error_code(OranErrc::PduPayloadOutOfBounds));
        }
        offset += ptrs_size;
    }
    if (transform_precoding == 0 && (pdu_bitmap & PUSCH_BITMAP_DFTS_OFDM) != 0U) {
        offset += sizeof(scf_fapi_pusch_dftsofdm_t);
    }

    return offset;
}

// NOLINTBEGIN(readability-function-cognitive-complexity) inherently branchy low-level UL TTI PDU
// dispatch logic
std::error_code find_contiguous_prb_chunks_ul(
        const scf_fapi_ul_tti_req_t &request,
        const std::size_t body_len,
        const OranCPlaneConfig &config,
        const PrachConfig &prach_config,
        BfwSlotState &bfw,
        std::vector<PrbChunk> &chunks) {
    chunks.clear();

    if (request.num_pdus == 0) {
        return {};
    }

    static constexpr std::size_t REQUEST_HEADER_SIZE =
            offsetof(scf_fapi_ul_tti_req_t, payload) - sizeof(scf_fapi_body_header_t);
    if (body_len < REQUEST_HEADER_SIZE) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Body length {} too small for request header (minimum {})",
                body_len,
                REQUEST_HEADER_SIZE);
        return OranErrc::PduPayloadOutOfBounds;
    }
    const std::size_t payload_size = body_len - REQUEST_HEADER_SIZE;

    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-array-to-pointer-decay,hicpp-no-array-decay)
    const auto *payload_ptr = request.payload;

    DynamicPuschAllocationList slot_allocations;
    if (const auto ec =
                collect_dynamic_pusch_allocations(request, body_len, config, slot_allocations)) {
        return ec;
    }
    const std::span<const DynamicBfwAllocationId> allocation_span{
            slot_allocations.data(), slot_allocations.size()};

    static constexpr std::size_t PDU_HEADER_SIZE = sizeof(std::uint16_t) * 2;
    std::size_t offset{};
    std::uint16_t pusch_ordinal = 0;

    for (std::uint8_t pdu_idx = 0; pdu_idx < request.num_pdus; ++pdu_idx) {
        if (offset + PDU_HEADER_SIZE > payload_size) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "PDU header at offset {} exceeds payload bounds",
                    offset);
            return OranErrc::PduPayloadOutOfBounds;
        }

        scf_fapi_ul_tti_pdu_type_t pdu_type{};
        std::uint16_t pdu_size{};
        parse_pdu_header(payload_ptr, offset, pdu_type, pdu_size);
        const auto pdu_size_bytes = static_cast<std::size_t>(pdu_size);

        // pdu_size includes the 4-byte header. Reject undersized values before
        // unknown-type or disabled-SRS skips; otherwise offset += pdu_size can
        // stall (size 0) or land inside the next header (sizes 1-3).
        if (pdu_size_bytes < PDU_HEADER_SIZE) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "PDU size {} at offset {} smaller than header ({})",
                    pdu_size,
                    offset,
                    PDU_HEADER_SIZE);
            return OranErrc::PduPayloadOutOfBounds;
        }

        if (offset + pdu_size_bytes > payload_size) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "PDU at offset {} exceeds payload bounds",
                    offset);
            return OranErrc::PduPayloadOutOfBounds;
        }

        const std::size_t config_offset = offset + PDU_HEADER_SIZE;

        // Skip unknown PDU types
        if (pdu_type != UL_TTI_PDU_TYPE_PUSCH && pdu_type != UL_TTI_PDU_TYPE_PUCCH &&
            pdu_type != UL_TTI_PDU_TYPE_SRS && pdu_type != UL_TTI_PDU_TYPE_PRACH) {
            offset += pdu_size_bytes;
            continue;
        }

        // Ignore SRS payload processing when L1 SRS is disabled. Header parse
        // and the pdu_size >= header / outer-bound checks above still run so
        // offset advances by a complete PDU.
        if (pdu_type == UL_TTI_PDU_TYPE_SRS && !config.enable_srs) {
            offset += pdu_size_bytes;
            continue;
        }

#ifndef SCF_FAPI_10_04_SRS
        // Single-section SRS sections require SCF_FAPI_10_04_SRS support.
        if (pdu_type == UL_TTI_PDU_TYPE_SRS &&
            config.ru_config.section_mode == RuSectionMode::SingleSection) {
            offset += pdu_size_bytes;
            continue;
        }
#endif

        if (const auto ec = validate_ul_pdu_size(pdu_type, pdu_size_bytes - PDU_HEADER_SIZE)) {
            return ec;
        }

        const std::size_t pdu_config_size = pdu_size_bytes - PDU_HEADER_SIZE;
        if (const auto ec = extract_ul_pdu_chunk(
                    pdu_type,
                    payload_ptr,
                    config_offset,
                    pdu_config_size,
                    config,
                    prach_config,
                    request.sfn,
                    request.slot,
                    bfw,
                    pusch_ordinal,
                    allocation_span,
                    chunks)) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "UL PDU {} extraction failed: type={}, error={}",
                    pdu_idx + 1,
                    static_cast<std::uint16_t>(pdu_type),
                    get_error_name(ec));
            return ec;
        }

        offset += pdu_size_bytes;
    }

    if (!chunks.empty()) {
        const auto merge_result = sort_and_merge_prb_chunks(chunks);
        if (!merge_result) {
            return merge_result.error();
        }
        chunks.resize(*merge_result);
    }

    return {};
}
// NOLINTEND(readability-function-cognitive-complexity)

std::error_code find_contiguous_prb_chunks_ul(
        const scf_fapi_ul_tti_req_t &request,
        const std::size_t body_len,
        const OranCPlaneConfig &config,
        const PrachConfig &prach_config,
        std::vector<PrbChunk> &chunks) {
    BfwSlotState bfw{};
    return find_contiguous_prb_chunks_ul(request, body_len, config, prach_config, bfw, chunks);
}

std::error_code convert_ul_tti_request_to_cplane(
        const scf_fapi_ul_tti_req_t &request,
        const std::size_t body_len,
        const OranCPlaneConfig &config,
        const PrachConfig &prach_config,
        CPlaneSlotData &slot_data) {
    slot_data.clear();

    const OranSlotTiming slot_timing = extract_slot_timing(
            config.sfn_override.value_or(request.sfn),
            request.slot,
            config.numerology.slots_per_subframe);

    const std::error_code chunk_ec = find_contiguous_prb_chunks_ul(
            request, body_len, config, prach_config, slot_data.bfw, slot_data.chunks);
    if (chunk_ec) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "UL chunk extraction failed: {}",
                get_error_name(chunk_ec));
        return chunk_ec;
    }

    if (slot_data.chunks.empty()) {
        return {};
    }

    // Collapse in-place if single section mode (zero allocation)
    if (config.ru_config.section_mode == RuSectionMode::SingleSection) {
        if (config.bandwidth_prbs == 0) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "bandwidth_prbs required for single section mode");
            return OranErrc::InvalidParameter;
        }
        const std::size_t collapsed_count = collapse_to_single_section_mode(
                std::span{slot_data.chunks}, config.bandwidth_prbs, config.ru_config.section);
        slot_data.chunks.resize(collapsed_count);
    }

    SectionIdState section_ids{};
    // Use DIRECTION_UPLINK regardless of config.direction
    auto ul_config = config;
    ul_config.direction = DIRECTION_UPLINK;
    ul_config.ru_config.dl_compression_method = CompressionMethod::None;

    return convert_prb_chunks_to_cplane(
            slot_data.chunks, slot_timing, ul_config, prach_config, section_ids, slot_data);
}

} // namespace aerial::oran
