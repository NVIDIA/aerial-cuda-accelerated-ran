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
#include <cstring>
#include <deque>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>

#include <aerial-fh-driver/oran.hpp>

#include <fmt/format.h>
#include <gsl-lite/gsl-lite.hpp>

#include "aerial/casts/casts.hpp"
#include "aerial/span_helpers/span_helpers.hpp"
#include "fapi_test_helpers.hpp"
#include "oran/bfw_store.hpp"
#include "oran/cplane_generator.hpp"
#include "oran/cplane_utils.hpp"
#include "oran/fapi_to_cplane.hpp"
#include "oran/modcomp_utils.hpp"
#include "oran/oran_common.hpp"
#include "oran/prach_utils.hpp"

namespace aerial::oran::test {

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-type-union-access)

// ============================================================================
// Common Helper Function Implementations
// ============================================================================

OranTxWindows create_test_tx_windows(const std::uint64_t base_time) {
    OranTxWindows windows{};
    windows.tx_window_start = base_time;
    windows.tx_window_bfw_start = 0;
    windows.tx_window_end = base_time + SYMBOL_DURATION_30_KHZ_NS;
    return windows;
}

OranNumerology create_30khz_numerology() { return from_scs(SubcarrierSpacing::Scs30Khz); }

OranNumerology create_numerology(const std::uint8_t mu) {
    switch (mu) {
    case 0:
        return from_scs(SubcarrierSpacing::Scs15Khz);
    case 1:
        return from_scs(SubcarrierSpacing::Scs30Khz);
    case 2:
        return from_scs(SubcarrierSpacing::Scs60Khz);
    case 3:
        return from_scs(SubcarrierSpacing::Scs120Khz);
    case 4:
        return from_scs(SubcarrierSpacing::Scs240Khz);
    default:
        throw std::invalid_argument("Invalid mu value: " + std::to_string(mu));
    }
}

// ============================================================================
// UL Helper Function Implementations
// ============================================================================

scf_fapi_pusch_pdu_t create_basic_pusch_pdu() {
    scf_fapi_pusch_pdu_t pdu{};
    std::memset(&pdu, 0, sizeof(pdu));

    pdu.rnti = 0x1234;
    pdu.handle = 0x5678;
    pdu.bwp.bwp_size = 100;
    pdu.bwp.bwp_start = 0;
    pdu.bwp.scs = 1;
    pdu.bwp.cyclic_prefix = 0;
    pdu.dmrs_ports = 0x0001;
    pdu.num_of_layers = 1;
    pdu.scid = 0;
    pdu.ul_dmrs_sym_pos = 0x08;
    pdu.resource_alloc = 1;
    pdu.rb_start = 0;
    pdu.rb_size = 50;
    pdu.start_symbol_index = 0;
    pdu.num_of_symbols = 14;
    pdu.transform_precoding = 1; // 1 = DFT-s-OFDM disabled; ULPI-A rejects 0
    pdu.dmrs_config_type = 0;    // Type 1
    pdu.num_dmrs_cdm_groups_no_data = 2;

    return pdu;
}

scf_fapi_pusch_pdu_t create_pusch_test_vector_pdu() {
    scf_fapi_pusch_pdu_t pdu{};
    std::memset(&pdu, 0, sizeof(pdu));

    pdu.rnti = 0x0100;
    pdu.handle = 0x000001;
    pdu.bwp.bwp_size = MAX_PRBS_FR1_100MHZ;
    pdu.bwp.bwp_start = 0;
    pdu.bwp.scs = 1;
    pdu.bwp.cyclic_prefix = 0;
    pdu.dmrs_ports = 0x000F;
    pdu.num_of_layers = 1;
    pdu.scid = 0;
    pdu.ul_dmrs_sym_pos = 0x2008;
    pdu.resource_alloc = 1;
    pdu.rb_start = 0;
    pdu.rb_size = 50;
    pdu.start_symbol_index = 0;
    pdu.num_of_symbols = 14;

    return pdu;
}

scf_fapi_pusch_pdu_t create_pusch_pdu_from_config(const PduConfig &config) {
    auto pdu = create_basic_pusch_pdu();
    pdu.bwp.bwp_start = config.bwp_start;
    pdu.rb_start = config.rb_start;
    pdu.rb_size = config.rb_size;
    pdu.start_symbol_index = config.start_symbol_index;
    pdu.num_of_symbols = config.num_of_symbols;
    return pdu;
}

std::error_code convert_single_pusch_pdu_to_cplane(
        const scf_fapi_pusch_pdu_t &pdu,
        const OranSlotTiming &slot_timing,
        const std::uint16_t num_antenna_ports,
        const OranTxWindows &tx_windows,
        const OranNumerology &numerology,
        CPlaneSlotData &slot_data) {
    std::vector<PrbChunk> chunks{};
    reserve_test_chunks(chunks);
    PrbChunk chunk{};
    chunk.rb_start = pdu.rb_start;
    chunk.rb_size = pdu.rb_size;
    chunk.start_symbol_index = pdu.start_symbol_index;
    chunk.num_of_symbols = pdu.num_of_symbols;
    chunks.push_back(chunk);

    auto config = make_ul_test_config(num_antenna_ports);
    config.numerology = numerology;
    config.tx_windows = tx_windows;
    SectionIdState section_ids{};
    reserve_test_slot_data(slot_data);
    return convert_prb_chunks_to_cplane(
            chunks, slot_timing, config, PrachConfig{}, section_ids, slot_data);
}

std::vector<std::uint8_t>
create_ul_tti_request_with_multiple_pusch(const std::vector<scf_fapi_pusch_pdu_t> &pusch_pdus) {
    constexpr std::size_t HEADER_SIZE = sizeof(scf_fapi_ul_tti_req_t);
    constexpr std::size_t PDU_HEADER_SIZE = 2 * sizeof(std::uint16_t);
    constexpr std::size_t PDU_CONFIG_SIZE = sizeof(scf_fapi_pusch_pdu_t);
    constexpr std::size_t BF_SIZE = get_min_ul_bf_size(0);
    constexpr std::size_t PDU_TOTAL_SIZE = PDU_HEADER_SIZE + PDU_CONFIG_SIZE + BF_SIZE;
    const std::size_t total_payload_size = pusch_pdus.size() * PDU_TOTAL_SIZE;
    const std::size_t total_size = HEADER_SIZE + total_payload_size;

    std::vector<std::uint8_t> buffer(total_size, 0);

    auto *request = aerial::casts::assume_cast<scf_fapi_ul_tti_req_t>(buffer.data());
    request->sfn = 200;
    request->slot = 23;
    set_ul_tti_pdu_counts(
            *request,
            static_cast<std::uint16_t>(pusch_pdus.size()),
            0,
            static_cast<std::uint16_t>(pusch_pdus.size()),
            0);

    auto payload_span =
            aerial::span_helpers::make_buffer_span(&request->payload[0], total_payload_size);
    std::size_t offset = 0;
    for (const auto &pusch_pdu : pusch_pdus) {
        const auto pdu_type = UL_TTI_PDU_TYPE_PUSCH;
        std::memcpy(payload_span.subspan(offset).data(), &pdu_type, sizeof(std::uint16_t));
        offset += sizeof(std::uint16_t);

        const auto pdu_size = static_cast<std::uint16_t>(PDU_TOTAL_SIZE);
        std::memcpy(payload_span.subspan(offset).data(), &pdu_size, sizeof(std::uint16_t));
        offset += sizeof(std::uint16_t);

        std::memcpy(payload_span.subspan(offset).data(), &pusch_pdu, PDU_CONFIG_SIZE);
        offset += PDU_CONFIG_SIZE;

        // BF struct: header with prg_size/num_prgs
        write_ul_beamforming_struct(
                std::span{buffer}.subspan(HEADER_SIZE + offset, BF_SIZE),
                0,
                std::span<const std::uint16_t>{});
        offset += BF_SIZE;
    }

    return buffer;
}

std::vector<std::uint8_t> create_ul_tti_request_with_pusch() {
    constexpr std::size_t HEADER_SIZE = sizeof(scf_fapi_ul_tti_req_t);
    constexpr std::size_t PDU_HEADER_SIZE = 2 * sizeof(std::uint16_t);
    constexpr std::size_t PDU_CONFIG_SIZE = sizeof(scf_fapi_pusch_pdu_t);
    constexpr std::size_t BF_SIZE = get_min_ul_bf_size(0);
    constexpr std::size_t PDU_TOTAL_SIZE = PDU_HEADER_SIZE + PDU_CONFIG_SIZE + BF_SIZE;
    const std::size_t total_size = HEADER_SIZE + PDU_TOTAL_SIZE;

    std::vector<std::uint8_t> buffer(total_size, 0);

    auto *request = aerial::casts::assume_cast<scf_fapi_ul_tti_req_t>(buffer.data());
    request->sfn = 200;
    request->slot = 23;
    set_ul_tti_pdu_counts(*request, 1, 0, 1, 0);

    auto payload_span =
            aerial::span_helpers::make_buffer_span(&request->payload[0], PDU_TOTAL_SIZE);
    std::size_t offset = 0;

    const std::uint16_t pdu_type = UL_TTI_PDU_TYPE_PUSCH;
    std::memcpy(payload_span.subspan(offset).data(), &pdu_type, sizeof(std::uint16_t));
    offset += sizeof(std::uint16_t);

    const auto pdu_size = static_cast<std::uint16_t>(PDU_TOTAL_SIZE);
    std::memcpy(payload_span.subspan(offset).data(), &pdu_size, sizeof(std::uint16_t));
    offset += sizeof(std::uint16_t);

    const auto pusch_pdu = create_pusch_test_vector_pdu();
    std::memcpy(payload_span.subspan(offset).data(), &pusch_pdu, PDU_CONFIG_SIZE);
    offset += PDU_CONFIG_SIZE;

    write_ul_beamforming_struct(
            std::span{buffer}.subspan(HEADER_SIZE + offset, BF_SIZE),
            0,
            std::span<const std::uint16_t>{});

    return buffer;
}

scf_fapi_pucch_pdu_t create_pucch_pdu(const PucchPduConfig &cfg) {
    scf_fapi_pucch_pdu_t pdu{};
    std::memset(&pdu, 0, sizeof(pdu));

    pdu.rnti = cfg.rnti;
    pdu.handle = 0x5678;
    pdu.bwp.bwp_size = MAX_PRBS_FR1_100MHZ;
    pdu.bwp.bwp_start = cfg.bwp_start;
    pdu.bwp.scs = 1;
    pdu.bwp.cyclic_prefix = 0;
    pdu.format_type = cfg.format_type;
    pdu.prb_start = cfg.prb_start;
    pdu.prb_size = cfg.prb_size;
    pdu.start_symbol_index = cfg.start_symbol;
    pdu.num_of_symbols = cfg.num_symbols;
    pdu.freq_hop_flag = cfg.freq_hop_flag;
    pdu.second_hop_prb = cfg.second_hop_prb;
    pdu.initial_cyclic_shift = cfg.initial_cyclic_shift;
    pdu.time_domain_occ_idx = cfg.time_domain_occ_idx;

    return pdu;
}

scf_fapi_srs_pdu_t create_srs_pdu(const SrsPduConfig &cfg) {
    scf_fapi_srs_pdu_t pdu{};
    std::memset(&pdu, 0, sizeof(pdu));

    pdu.rnti = 0x1234;
    pdu.handle = 0x5678;
    pdu.bwp.bwp_size = MAX_PRBS_FR1_100MHZ;
    pdu.bwp.bwp_start = cfg.bwp_start;
    pdu.bwp.scs = 1;
    pdu.bwp.cyclic_prefix = 0;
    pdu.config_index = cfg.config_index;
    pdu.bandwidth_index = cfg.bandwidth_index;
    pdu.frequency_position = cfg.frequency_position;
    pdu.frequency_shift = cfg.frequency_shift;
    pdu.time_start_position = cfg.time_start_position;
    pdu.num_symbols = cfg.num_symbols_idx;
    pdu.num_repetitions = cfg.num_repetitions_idx;
    pdu.frequency_hopping = cfg.frequency_hopping;
    pdu.resource_type = cfg.resource_type;
    pdu.t_srs = cfg.t_srs;
    pdu.t_offset = cfg.t_offset;

    return pdu;
}

scf_fapi_prach_pdu_t create_prach_pdu(const PrachPduConfig &cfg) {
    scf_fapi_prach_pdu_t pdu{};
    std::memset(&pdu, 0, sizeof(pdu));

    pdu.phys_cell_id = 100;
    pdu.prach_format = cfg.prach_format;
    pdu.num_ra = cfg.num_ra;
    pdu.prach_start_symbol = cfg.prach_start_symbol;
    pdu.num_prach_ocas = cfg.num_prach_ocas;
    pdu.beam_index.num_prgs = 1;
    pdu.beam_index.prg_size = MAX_PRBS_FR1_100MHZ;
    pdu.beam_index.dig_bf_interfaces = cfg.dig_bf_interfaces;

    return pdu;
}

PrachConfig create_test_prach_config(const PrachConfigParams &params) {
    PrachConfig config{};
    config.mu = params.mu;
    config.num_prach_fd_occasions = params.num_fd_occasions;
    // Copy freq_offsets up to num_fd_occasions
    for (std::size_t i = 0; i < params.num_fd_occasions && i < MAX_PRACH_FD_OCCASIONS; ++i) {
        // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-constant-array-index) - bounds checked
        config.prach_freq_offsets.at(i) = params.freq_offsets.at(i);
    }
    config.sect3_time_offset = params.time_offset;
    config.sect3_frame_structure = compute_frame_structure(params.fft_size, params.mu);
    config.sect3_cp_length = params.cp_length;
    return config;
}

PrachConfig create_test_prach_config(const std::uint8_t mu) {
    return create_test_prach_config(PrachConfigParams{.mu = mu});
}

std::vector<std::uint8_t> create_ul_tti_request_mixed(const MixedPduRequestConfig &cfg) {
    constexpr std::size_t HEADER_SIZE = sizeof(scf_fapi_ul_tti_req_t);
    constexpr std::size_t PDU_HEADER_SIZE = 2 * sizeof(std::uint16_t);

    // Calculate total payload size
    constexpr std::size_t PUSCH_BF_SIZE = get_min_ul_bf_size(0);
    std::size_t total_payload_size = 0;
    total_payload_size += cfg.pusch_pdus.size() *
                          (PDU_HEADER_SIZE + sizeof(scf_fapi_pusch_pdu_t) + PUSCH_BF_SIZE);
    constexpr std::size_t PUCCH_CONFIG_SIZE =
            sizeof(scf_fapi_pucch_pdu_t) + sizeof(scf_fapi_rx_beamforming_t);
    total_payload_size += cfg.pucch_pdus.size() * (PDU_HEADER_SIZE + PUCCH_CONFIG_SIZE);
    total_payload_size += cfg.srs_pdus.size() * (PDU_HEADER_SIZE + sizeof(scf_fapi_srs_pdu_t));
    total_payload_size += cfg.prach_pdus.size() * (PDU_HEADER_SIZE + sizeof(scf_fapi_prach_pdu_t));

    const std::size_t total_size = HEADER_SIZE + total_payload_size;
    std::vector<std::uint8_t> buffer(total_size, 0);

    const gsl_lite::not_null<scf_fapi_ul_tti_req_t *> request{
            aerial::casts::assume_cast<scf_fapi_ul_tti_req_t>(buffer.data())};
    request->sfn = cfg.sfn;
    request->slot = cfg.slot;
    set_ul_tti_pdu_counts(
            *request,
            static_cast<std::uint16_t>(
                    cfg.pusch_pdus.size() + cfg.pucch_pdus.size() + cfg.srs_pdus.size() +
                    cfg.prach_pdus.size()),
            static_cast<std::uint16_t>(cfg.prach_pdus.size()),
            static_cast<std::uint16_t>(cfg.pusch_pdus.size()),
            static_cast<std::uint16_t>(cfg.pucch_pdus.size()),
            static_cast<std::uint16_t>(cfg.srs_pdus.size()));

    auto payload_span =
            aerial::span_helpers::make_buffer_span(&request->payload[0], total_payload_size);
    std::size_t offset = 0;

    // Helper lambda to add PDU to payload
    auto add_pdu = [&payload_span, &offset](std::uint16_t pdu_type, const auto &pdu) {
        const std::size_t pdu_size = sizeof(std::uint16_t) * 2 + sizeof(pdu);
        std::memcpy(payload_span.subspan(offset).data(), &pdu_type, sizeof(std::uint16_t));
        offset += sizeof(std::uint16_t);
        const auto size_val = static_cast<std::uint16_t>(pdu_size);
        std::memcpy(payload_span.subspan(offset).data(), &size_val, sizeof(std::uint16_t));
        offset += sizeof(std::uint16_t);
        std::memcpy(payload_span.subspan(offset).data(), &pdu, sizeof(pdu));
        offset += sizeof(pdu);
    };

    // Add all PDUs
    for (const auto &pdu : cfg.pusch_pdus) {
        const auto pdu_type = static_cast<std::uint16_t>(UL_TTI_PDU_TYPE_PUSCH);
        const auto pdu_total =
                static_cast<std::uint16_t>(PDU_HEADER_SIZE + sizeof(pdu) + PUSCH_BF_SIZE);
        std::memcpy(payload_span.subspan(offset).data(), &pdu_type, sizeof(std::uint16_t));
        offset += sizeof(std::uint16_t);
        std::memcpy(payload_span.subspan(offset).data(), &pdu_total, sizeof(std::uint16_t));
        offset += sizeof(std::uint16_t);
        std::memcpy(payload_span.subspan(offset).data(), &pdu, sizeof(pdu));
        offset += sizeof(pdu);
        write_ul_beamforming_struct(
                std::span{buffer}.subspan(HEADER_SIZE + offset, PUSCH_BF_SIZE),
                0,
                std::span<const std::uint16_t>{});
        offset += PUSCH_BF_SIZE;
    }
    for (const auto &pdu : cfg.pucch_pdus) {
        const auto pdu_type = static_cast<std::uint16_t>(UL_TTI_PDU_TYPE_PUCCH);
        const auto pdu_total = static_cast<std::uint16_t>(PDU_HEADER_SIZE + PUCCH_CONFIG_SIZE);
        std::memcpy(payload_span.subspan(offset).data(), &pdu_type, sizeof(std::uint16_t));
        offset += sizeof(std::uint16_t);
        std::memcpy(payload_span.subspan(offset).data(), &pdu_total, sizeof(std::uint16_t));
        offset += sizeof(std::uint16_t);
        std::memcpy(payload_span.subspan(offset).data(), &pdu, sizeof(pdu));
        offset += sizeof(pdu);
        // Write BF struct after PUCCH PDU
        constexpr std::size_t PUCCH_BF_SIZE = sizeof(scf_fapi_rx_beamforming_t);
        write_ul_beamforming_struct(
                std::span{buffer}.subspan(HEADER_SIZE + offset, PUCCH_BF_SIZE),
                0,
                std::span<const std::uint16_t>{});
        offset += PUCCH_BF_SIZE;
    }
    for (const auto &pdu : cfg.srs_pdus) {
        add_pdu(UL_TTI_PDU_TYPE_SRS, pdu);
    }
    for (const auto &pdu : cfg.prach_pdus) {
        add_pdu(UL_TTI_PDU_TYPE_PRACH, pdu);
    }

    return buffer;
}

std::vector<std::uint8_t> create_ul_tti_request_with_pusch_payload(const PuschPduConfig &cfg) {
    constexpr std::size_t HEADER_SIZE = sizeof(scf_fapi_ul_tti_req_t);
    constexpr std::size_t PDU_HEADER_SIZE = 2 * sizeof(std::uint16_t);

    // Compute per-PDU payload size (fixed struct + optional sections + BF struct)
    std::size_t pdu_config_size = sizeof(scf_fapi_pusch_pdu_t);
    if ((cfg.pdu_bitmap & 0x1U) != 0U) {
        pdu_config_size += sizeof(scf_fapi_pusch_data_t);
    }
    if ((cfg.pdu_bitmap & 0x2U) != 0U) {
        pdu_config_size += sizeof(scf_fapi_pusch_uci_t);
    }
    if ((cfg.pdu_bitmap & 0x4U) != 0U) {
        pdu_config_size += get_pusch_ptrs_size(cfg.num_ptrs_ports);
    }
    if (cfg.transform_precoding == 0 && (cfg.pdu_bitmap & 0x8U) != 0U) {
        pdu_config_size += sizeof(scf_fapi_pusch_dftsofdm_t);
    }
    const std::size_t bf_size = get_min_ul_bf_size(cfg.dig_bf_interfaces);
    pdu_config_size += bf_size;
    const std::size_t pdu_total_size = PDU_HEADER_SIZE + pdu_config_size;
    const std::size_t total_size = HEADER_SIZE + pdu_total_size;

    std::vector<std::uint8_t> buffer(total_size, 0);
    auto *request = aerial::casts::assume_cast<scf_fapi_ul_tti_req_t>(buffer.data());
    request->sfn = 200;
    request->slot = 23;
    set_ul_tti_pdu_counts(*request, 1, 0, 1, 0);

    auto payload_span =
            aerial::span_helpers::make_buffer_span(&request->payload[0], pdu_total_size);
    std::size_t offset = 0;

    // PDU header: type + size
    const auto pdu_type = UL_TTI_PDU_TYPE_PUSCH;
    std::memcpy(payload_span.subspan(offset).data(), &pdu_type, sizeof(std::uint16_t));
    offset += sizeof(std::uint16_t);
    const auto pdu_size_val = static_cast<std::uint16_t>(pdu_total_size);
    std::memcpy(payload_span.subspan(offset).data(), &pdu_size_val, sizeof(std::uint16_t));
    offset += sizeof(std::uint16_t);

    // Fixed PUSCH PDU struct
    auto pdu = create_basic_pusch_pdu();
    pdu.rnti = cfg.rnti;
    pdu.num_of_layers = cfg.num_of_layers;
    pdu.rb_start = cfg.rb_start;
    pdu.rb_size = cfg.rb_size;
    pdu.start_symbol_index = cfg.start_symbol_index;
    pdu.num_of_symbols = cfg.num_of_symbols;
    pdu.dmrs_ports = cfg.dmrs_ports;
    pdu.scid = cfg.scid;
    pdu.pdu_bitmap = cfg.pdu_bitmap;
    pdu.transform_precoding = cfg.transform_precoding;
    pdu.dmrs_config_type = cfg.dmrs_config_type;
    pdu.num_dmrs_cdm_groups_no_data = cfg.num_dmrs_cdm_groups_no_data;
    std::memcpy(payload_span.subspan(offset).data(), &pdu, sizeof(scf_fapi_pusch_pdu_t));
    offset += sizeof(scf_fapi_pusch_pdu_t);

    // Write PTRS header (num_ptrs_ports) at its wire-order offset so production
    // code can parse the variable-length section. Other optional sections are
    // zero-filled by the buffer initialization.
    if ((cfg.pdu_bitmap & 0x4U) != 0U) {
        if ((cfg.pdu_bitmap & 0x1U) != 0U) {
            offset += sizeof(scf_fapi_pusch_data_t);
        }
        if ((cfg.pdu_bitmap & 0x2U) != 0U) {
            offset += sizeof(scf_fapi_pusch_uci_t);
        }
        payload_span[offset] = static_cast<std::byte>(cfg.num_ptrs_ports);
    }

    // BF struct always present — write num_prgs/prg_size even for dig_bf=0
    const std::size_t bf_off = HEADER_SIZE + pdu_total_size - bf_size;
    write_ul_beamforming_struct(
            std::span{buffer}.subspan(bf_off), cfg.dig_bf_interfaces, std::span{cfg.beam_ids});

    return buffer;
}

std::vector<std::uint8_t>
create_ul_tti_request_with_pucch(std::span<const PucchPduConfig> configs) {
    constexpr std::size_t HEADER_SIZE = sizeof(scf_fapi_ul_tti_req_t);
    constexpr std::size_t PDU_HEADER_SIZE = 2 * sizeof(std::uint16_t);

    std::size_t total_payload_size = 0;
    for (const auto &cfg : configs) {
        total_payload_size += PDU_HEADER_SIZE + sizeof(scf_fapi_pucch_pdu_t) +
                              get_min_ul_bf_size(cfg.dig_bf_interfaces);
    }

    std::vector<std::uint8_t> buffer(HEADER_SIZE + total_payload_size, 0);
    auto *request = aerial::casts::assume_cast<scf_fapi_ul_tti_req_t>(buffer.data());
    gsl_Expects(request != nullptr);
    request->sfn = 200;
    request->slot = 23;
    set_ul_tti_pdu_counts(
            *request,
            static_cast<std::uint16_t>(configs.size()),
            0,
            0,
            static_cast<std::uint16_t>(configs.size()));

    auto payload_span =
            aerial::span_helpers::make_buffer_span(&request->payload[0], total_payload_size);
    std::size_t offset = 0;

    for (const auto &cfg : configs) {
        const auto pdu_type = static_cast<std::uint16_t>(UL_TTI_PDU_TYPE_PUCCH);
        const auto bf_size = get_min_ul_bf_size(cfg.dig_bf_interfaces);
        const auto pdu_total_size = static_cast<std::uint16_t>(
                PDU_HEADER_SIZE + sizeof(scf_fapi_pucch_pdu_t) + bf_size);

        std::memcpy(payload_span.subspan(offset).data(), &pdu_type, sizeof(pdu_type));
        offset += sizeof(pdu_type);
        std::memcpy(payload_span.subspan(offset).data(), &pdu_total_size, sizeof(pdu_total_size));
        offset += sizeof(pdu_total_size);

        const auto pucch_pdu = create_pucch_pdu(cfg);
        std::memcpy(payload_span.subspan(offset).data(), &pucch_pdu, sizeof(pucch_pdu));
        offset += sizeof(pucch_pdu);

        write_ul_beamforming_struct(
                std::span{buffer}.subspan(HEADER_SIZE + offset, bf_size),
                cfg.dig_bf_interfaces,
                std::span{cfg.beam_ids});
        offset += bf_size;
    }

    return buffer;
}

std::vector<std::uint8_t> create_ul_tti_request_with_pucch(const PucchPduConfig &cfg) {
    return create_ul_tti_request_with_pucch(std::span<const PucchPduConfig>{&cfg, 1});
}

std::vector<std::uint8_t> create_ul_tti_request_with_prach(
        const PrachPduConfig &cfg, const PrachConfigParams & /*prach_params*/) {
    constexpr std::size_t HEADER_SIZE = sizeof(scf_fapi_ul_tti_req_t);
    constexpr std::size_t PDU_HEADER_SIZE = 2 * sizeof(std::uint16_t);
    // PRACH BF struct is embedded as `beam_index` field within scf_fapi_prach_pdu_t.
    // We need extra space for the beam_idx[] flexible array.
    const std::size_t bf_extra =
            static_cast<std::size_t>(cfg.dig_bf_interfaces) * sizeof(std::uint16_t);
    const std::size_t pdu_config_size = sizeof(scf_fapi_prach_pdu_t) + bf_extra;
    const std::size_t pdu_total_size = PDU_HEADER_SIZE + pdu_config_size;
    const std::size_t total_size = HEADER_SIZE + pdu_total_size;

    std::vector<std::uint8_t> buffer(total_size, 0);
    auto *request = aerial::casts::assume_cast<scf_fapi_ul_tti_req_t>(buffer.data());
    request->sfn = 200;
    request->slot = 23;
    set_ul_tti_pdu_counts(*request, 1, 1, 0, 0);

    auto payload_span =
            aerial::span_helpers::make_buffer_span(&request->payload[0], pdu_total_size);

    const auto pdu_type = UL_TTI_PDU_TYPE_PRACH;
    std::memcpy(payload_span.data(), &pdu_type, sizeof(std::uint16_t));
    const auto pdu_size_val = static_cast<std::uint16_t>(pdu_total_size);
    std::memcpy(
            payload_span.subspan(sizeof(std::uint16_t)).data(),
            &pdu_size_val,
            sizeof(std::uint16_t));

    auto prach_pdu = create_prach_pdu(cfg);
    // The beam_index is a named member inside scf_fapi_prach_pdu_t
    prach_pdu.beam_index.num_prgs = 1;
    prach_pdu.beam_index.prg_size = MAX_PRBS_FR1_100MHZ;
    prach_pdu.beam_index.dig_bf_interfaces = cfg.dig_bf_interfaces;
    std::memcpy(
            payload_span.subspan(PDU_HEADER_SIZE).data(), &prach_pdu, sizeof(scf_fapi_prach_pdu_t));

    // Write beam_idx[] flexible array after the PRACH PDU struct
    if (cfg.dig_bf_interfaces > 0) {
        const std::size_t beam_off = HEADER_SIZE + PDU_HEADER_SIZE + sizeof(scf_fapi_prach_pdu_t);
        for (std::uint8_t i = 0; i < cfg.dig_bf_interfaces && i < cfg.beam_ids.size(); ++i) {
            // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-constant-array-index)
            const auto beam_val = cfg.beam_ids[i];
            std::memcpy(
                    std::span{buffer}
                            .subspan(beam_off + static_cast<std::size_t>(i) * sizeof(std::uint16_t))
                            .data(),
                    &beam_val,
                    sizeof(std::uint16_t));
        }
    }

    return buffer;
}

// ============================================================================
// Config Factory Implementations
// ============================================================================

aerial::oran::OranCPlaneConfig make_dl_test_config(const std::uint16_t num_ap) {
    return aerial::oran::OranCPlaneConfig{
            .numerology = create_30khz_numerology(),
            .tx_windows = create_test_tx_windows(),
            .direction = DIRECTION_DOWNLINK,
            .port_mask_config = aerial::oran::make_uniform_port_mask_config(num_ap),
            .pmi_config = nullptr,
            .bfw = std::nullopt,
            .bfw_slot = {},
            .ulpi = nullptr,
            .sfn_override = std::nullopt,
    };
}

aerial::oran::OranCPlaneConfig make_dl_bf_config(const std::uint16_t num_ap) {
    auto pm = aerial::oran::make_uniform_port_mask_config(num_ap);
    pm.bf_enabled = true;
    return aerial::oran::OranCPlaneConfig{
            .numerology = create_30khz_numerology(),
            .tx_windows = create_test_tx_windows(),
            .direction = DIRECTION_DOWNLINK,
            .port_mask_config = pm,
            .pmi_config = nullptr,
            .bfw = std::nullopt,
            .bfw_slot = {},
            .ulpi = nullptr,
            .sfn_override = std::nullopt,
    };
}

aerial::oran::OranCPlaneConfig
make_dl_precoding_config(const std::uint16_t num_ap, const aerial::oran::PmiConfig *pmi) {
    auto pm = aerial::oran::make_uniform_port_mask_config(num_ap);
    pm.precoding_enabled = true;
    return aerial::oran::OranCPlaneConfig{
            .numerology = create_30khz_numerology(),
            .tx_windows = create_test_tx_windows(),
            .direction = DIRECTION_DOWNLINK,
            .port_mask_config = pm,
            .pmi_config = pmi,
            .bfw = std::nullopt,
            .bfw_slot = {},
            .ulpi = nullptr,
            .sfn_override = std::nullopt,
    };
}

aerial::oran::OranCPlaneConfig make_ul_test_config(const std::uint16_t num_ap) {
    return aerial::oran::OranCPlaneConfig{
            .numerology = create_30khz_numerology(),
            .tx_windows = create_test_tx_windows(),
            .direction = DIRECTION_UPLINK,
            .port_mask_config = aerial::oran::make_uniform_port_mask_config(num_ap),
            .pmi_config = nullptr,
            .bfw = std::nullopt,
            .bfw_slot = {},
            .ulpi = nullptr,
            .sfn_override = std::nullopt,
    };
}

aerial::oran::OranCPlaneConfig make_ul_bf_config(const std::uint16_t num_ap) {
    auto pm = aerial::oran::make_uniform_port_mask_config(num_ap);
    pm.bf_enabled = true;
    return aerial::oran::OranCPlaneConfig{
            .numerology = create_30khz_numerology(),
            .tx_windows = create_test_tx_windows(),
            .direction = DIRECTION_UPLINK,
            .port_mask_config = pm,
            .pmi_config = nullptr,
            .bfw = std::nullopt,
            .bfw_slot = {},
            .ulpi = nullptr,
            .sfn_override = std::nullopt,
    };
}

const aerial::oran::UlpiCPlaneConfig &ulpi_enabled_no_groups_config() {
    static const aerial::oran::UlpiCPlaneConfig cfg{
            .flags = ULPI_CPLANE_FLAGS_ENABLED, .rx_eaxc_id_groups = {}};
    return cfg;
}

// NOLINTBEGIN(bugprone-easily-swappable-parameters) test helper; narrowing changes call semantics
aerial::oran::OranCPlaneConfig make_ulpi_ul_test_config(
        const std::uint16_t num_ap,
        const std::size_t n_groups,
        const std::size_t ports_per_group) { // NOLINT(bugprone-easily-swappable-parameters) test
                                             // helper; narrowing changes call semantics
    // OranCPlaneConfig holds the ULPI config by pointer; deque keeps each entry's address stable.
    static std::deque<aerial::oran::UlpiCPlaneConfig> ulpi_storage;
    auto &ulpi = ulpi_storage.emplace_back();
    auto config = make_ul_test_config(num_ap);
    config.ulpi = &ulpi;
    ulpi.flags = ULPI_CPLANE_FLAGS_ENABLED;
    ulpi.ueid_layer_bits_configured = ULPI_DEFAULT_UEID_LAYER_BITS;
    config.port_mask_config.num_ulpi_ports = static_cast<std::uint16_t>(n_groups);
    static constexpr std::uint16_t FIRST_REPRESENTATIVE_EAXC_ID = 96;
    for (std::size_t group = 0; group < n_groups; ++group) {
        UlpiEaxcGroupConfig eaxc{};
        eaxc.representative_rx_eaxc_id = static_cast<std::uint16_t>(
                FIRST_REPRESENTATIVE_EAXC_ID + (group * ports_per_group));
        for (std::size_t member = 1; member < ports_per_group; ++member) {
            eaxc.member_rx_eaxc_id.push_back(
                    static_cast<std::uint16_t>(eaxc.representative_rx_eaxc_id + member));
        }
        ulpi.rx_eaxc_id_groups.push_back(std::move(eaxc));
    }
    return config;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// ============================================================================
// DL Helper Function Implementations
// ============================================================================

std::size_t get_pdsch_pdu_total_size(
        const std::uint8_t num_codewords,
        const std::uint8_t dig_bf_interfaces,
        const std::uint16_t pdu_bitmap,
        const std::uint8_t num_prgs) {
    const std::size_t ptrs_size =
            aerial::oran::pdsch_has_ptrs(pdu_bitmap) ? sizeof(scf_fapi_pdsch_ptrs_t) : 0;
    return sizeof(scf_fapi_pdsch_pdu_t) +
           (static_cast<std::size_t>(num_codewords) * sizeof(scf_fapi_pdsch_codeword_t)) +
           sizeof(scf_fapi_pdsch_pdu_end_t) + ptrs_size + get_bf_size(num_prgs, dig_bf_interfaces) +
           sizeof(scf_fapi_tx_power_info_t);
}

void write_beamforming_struct(
        std::span<std::uint8_t> buf,
        const std::uint8_t dig_bf_interfaces,
        const std::uint16_t pmi_idx) {
    auto *bf = aerial::casts::assume_cast<scf_fapi_tx_precoding_beamforming_t>(buf.data());
    bf->num_prgs = 1;
    bf->prg_size = MAX_PRBS_FR1_100MHZ;
    bf->dig_bf_interfaces = dig_bf_interfaces;
    if (dig_bf_interfaces > 0) {
        // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-array-to-pointer-decay,hicpp-no-array-decay)
        bf->pm_idx_and_beam_idx[0] = pmi_idx;
    }
    // Beam indices default to 0 (buffer is zero-initialized)
}

void write_dl_beamforming_struct(
        std::span<std::uint8_t> buf,
        const std::uint8_t dig_bf_interfaces,
        const std::uint16_t pmi_idx,
        const std::span<const std::uint16_t> beam_ids) {
    auto *bf = aerial::casts::assume_cast<scf_fapi_tx_precoding_beamforming_t>(buf.data());
    bf->num_prgs = 1;
    bf->prg_size = MAX_PRBS_FR1_100MHZ;
    bf->dig_bf_interfaces = dig_bf_interfaces;
    // Layout: [pmi_idx, beam_ids[0], beam_ids[1], ...] per PRG
    constexpr auto FAM_OFFSET = sizeof(scf_fapi_tx_precoding_beamforming_t);
    auto fam = buf.subspan(FAM_OFFSET);
    std::memcpy(fam.data(), &pmi_idx, sizeof(std::uint16_t));
    for (std::uint8_t i = 0; i < dig_bf_interfaces && i < beam_ids.size(); ++i) {
        std::memcpy(
                fam.subspan((1U + i) * sizeof(std::uint16_t)).data(),
                &beam_ids[i],
                sizeof(std::uint16_t));
    }
}

void write_dl_beamforming_struct_multi_prg(
        std::span<std::uint8_t> buf,
        const std::uint8_t dig_bf_interfaces,
        const std::span<const PrgBeamConfig> prgs) {
    auto *bf = aerial::casts::assume_cast<scf_fapi_tx_precoding_beamforming_t>(buf.data());
    const auto num_prgs = static_cast<std::uint8_t>(prgs.size());
    bf->num_prgs = num_prgs;
    bf->prg_size = MAX_PRBS_FR1_100MHZ;
    bf->dig_bf_interfaces = dig_bf_interfaces;

    const auto stride = static_cast<std::size_t>(1U + dig_bf_interfaces);
    constexpr auto FAM_OFFSET = sizeof(scf_fapi_tx_precoding_beamforming_t);
    auto fam = buf.subspan(FAM_OFFSET);
    for (std::uint8_t prg = 0; prg < num_prgs; ++prg) {
        const auto base = static_cast<std::size_t>(prg) * stride;
        std::memcpy(
                fam.subspan(base * sizeof(std::uint16_t)).data(),
                &prgs[prg].pmi_idx,
                sizeof(std::uint16_t));
        const auto prg_beams = std::span{prgs[prg].beam_ids};
        for (std::uint8_t j = 0; j < dig_bf_interfaces; ++j) {
            std::memcpy(
                    fam.subspan((base + 1 + j) * sizeof(std::uint16_t)).data(),
                    &prg_beams[j],
                    sizeof(std::uint16_t));
        }
    }
}

void write_ul_beamforming_struct(
        std::span<std::uint8_t> buf,
        const std::uint8_t dig_bf_interfaces,
        const std::span<const std::uint16_t> beam_ids) {
    std::memset(buf.data(), 0, buf.size());
    auto *bf = aerial::casts::assume_cast<scf_fapi_rx_beamforming_t>(buf.data());
    bf->num_prgs = 1;
    bf->prg_size = MAX_PRBS_FR1_100MHZ;
    bf->dig_bf_interfaces = dig_bf_interfaces;

    const std::size_t beam_offset = sizeof(scf_fapi_rx_beamforming_t);
    for (std::uint8_t i = 0; i < dig_bf_interfaces && i < beam_ids.size(); ++i) {
        std::memcpy(
                buf.subspan(beam_offset + static_cast<std::size_t>(i) * sizeof(std::uint16_t))
                        .data(),
                &beam_ids[i],
                sizeof(std::uint16_t));
    }
}

void create_basic_pdsch_pdu(std::span<std::uint8_t> buffer, const PdschPduParams &params) {
    // Fill base PDSCH PDU
    auto *pdsch_base = aerial::casts::assume_cast<scf_fapi_pdsch_pdu_t>(buffer.data());
    std::memset(pdsch_base, 0, sizeof(scf_fapi_pdsch_pdu_t));
    pdsch_base->rnti = params.rnti;
    pdsch_base->pdu_index = 0;
    pdsch_base->bwp.bwp_size = MAX_PRBS_FR1_100MHZ;
    pdsch_base->bwp.bwp_start = params.bwp_start;
    pdsch_base->bwp.scs = 1; // 30 kHz
    pdsch_base->num_codewords = params.num_codewords;
    pdsch_base->pdu_bitmap = params.pdu_bitmap;

    // Fill codewords using safe subspan access
    const std::size_t codewords_offset = sizeof(scf_fapi_pdsch_pdu_t);
    for (std::uint8_t i = 0; i < params.num_codewords; ++i) {
        const std::size_t codeword_offset = codewords_offset + (static_cast<std::size_t>(i) *
                                                                sizeof(scf_fapi_pdsch_codeword_t));
        auto *codeword = aerial::casts::assume_cast<scf_fapi_pdsch_codeword_t>(
                buffer.subspan(codeword_offset).data());
        std::memset(codeword, 0, sizeof(scf_fapi_pdsch_codeword_t));
        codeword->mcs_index = 10;
        codeword->tb_size = 1000;
        codeword->qam_mod_order = params.qam_mod_order;
    }

    // Fill PDSCH end structure with allocation info using safe subspan access
    const std::size_t codewords_size =
            static_cast<std::size_t>(params.num_codewords) * sizeof(scf_fapi_pdsch_codeword_t);
    const std::size_t end_offset = codewords_offset + codewords_size;
    auto *pdsch_end =
            aerial::casts::assume_cast<scf_fapi_pdsch_pdu_end_t>(buffer.subspan(end_offset).data());
    std::memset(pdsch_end, 0, sizeof(scf_fapi_pdsch_pdu_end_t));
    pdsch_end->rb_start = params.rb_start;
    pdsch_end->rb_size = params.rb_size;
    pdsch_end->start_sym_index = params.start_sym_index;
    pdsch_end->num_symbols = params.num_symbols;
    pdsch_end->resource_alloc = 1;
    pdsch_end->dmrs_ports = params.dmrs_ports;
    pdsch_end->sc_id = params.scid;
    pdsch_end->num_of_layers = params.num_layers;
    pdsch_end->num_dmrs_cdm_grps_no_data = params.num_dmrs_cdm_grps_no_data;
    pdsch_end->dl_dmrs_sym_pos = params.dl_dmrs_sym_pos;

    // Write beamforming struct after pdsch_end (+ optional PTRS)
    std::size_t bf_offset = end_offset + sizeof(scf_fapi_pdsch_pdu_end_t);
    if (aerial::oran::pdsch_has_ptrs(params.pdu_bitmap)) {
        bf_offset += sizeof(scf_fapi_pdsch_ptrs_t);
    }
    pdsch_end->resource_alloc = params.resource_alloc;
    if (params.resource_alloc == 0) {
        std::memcpy(&pdsch_end->rb_bitmap[0], params.rb_bitmap.data(), params.rb_bitmap.size());
    }
    if (params.num_prgs > 1) {
        write_dl_beamforming_struct_multi_prg(
                buffer.subspan(bf_offset),
                params.dig_bf_interfaces,
                std::span{params.prgs}.first(params.num_prgs));
    } else {
        const bool has_beams = std::ranges::any_of(params.beam_ids, [](auto b) { return b != 0; });
        if (has_beams) {
            write_dl_beamforming_struct(
                    buffer.subspan(bf_offset),
                    params.dig_bf_interfaces,
                    params.pmi_idx,
                    std::span{params.beam_ids});
        } else {
            write_beamforming_struct(
                    buffer.subspan(bf_offset), params.dig_bf_interfaces, params.pmi_idx);
        }
    }

    // Write tx_power_info after BF struct
    const std::size_t tx_pwr_offset =
            bf_offset + get_bf_size(params.num_prgs, params.dig_bf_interfaces);
    auto *tx_pwr = aerial::casts::assume_cast<scf_fapi_tx_power_info_t>(
            buffer.subspan(tx_pwr_offset).data());
    tx_pwr->power_control_offset = params.power_control_offset;
    tx_pwr->power_control_offset_ss = params.power_control_offset_ss;
}

scf_fapi_ssb_pdu_t create_basic_ssb_pdu(const SsbPduParams &params) {
    scf_fapi_ssb_pdu_t pdu{};
    std::memset(&pdu, 0, sizeof(pdu));
    pdu.phys_cell_id = 1;
    pdu.ssb_block_index = params.ssb_block_index;
    pdu.ssb_offset_point_a = params.ssb_offset_point_a;
    pdu.ssb_subcarrier_offset = params.ssb_subcarrier_offset;
    pdu.bch_payload_flag = 0;
    pdu.beta_pss = params.beta_pss;
    return pdu;
}

scf_fapi_csi_rsi_pdu_t create_basic_csirs_pdu(const CsiRsPduParams &params) {
    scf_fapi_csi_rsi_pdu_t pdu{};
    std::memset(&pdu, 0, sizeof(pdu));
    pdu.bwp.bwp_size = MAX_PRBS_FR1_100MHZ;
    pdu.bwp.bwp_start = 0;
    pdu.bwp.scs = 1; // 30 kHz
    pdu.start_rb = params.start_rb;
    pdu.num_of_rbs = params.num_of_rbs;
    pdu.row = params.row;
    pdu.freq_domain = params.freq_domain;
    pdu.sym_l0 = params.sym_l0;
    pdu.sym_l1 = params.sym_l1;
    pdu.csi_type = params.csi_type;
    pdu.cdm_type = 0;
    pdu.freq_density = static_cast<std::uint8_t>(params.csi_rs_density);
    pdu.scrambling_id = 0;
    pdu.tx_power.power_control_offset_ss = params.power_control_offset_ss;
    pdu.pc_and_bf.num_prgs = 1;
    pdu.pc_and_bf.prg_size = MAX_PRBS_FR1_100MHZ;
    pdu.pc_and_bf.dig_bf_interfaces = params.dig_bf_interfaces;
    return pdu;
}

scf_fapi_pdcch_pdu_t create_basic_pdcch_pdu(const PdcchPduParams &params) {
    scf_fapi_pdcch_pdu_t pdu{};
    std::memset(&pdu, 0, sizeof(pdu));
    pdu.bwp.bwp_size = MAX_PRBS_FR1_100MHZ;
    pdu.bwp.bwp_start = params.bwp_start;
    pdu.bwp.scs = 1; // 30 kHz
    pdu.start_sym_index = params.start_sym_index;
    pdu.duration_sym = params.duration_sym;
    std::memcpy(&pdu.freq_domain_resource[0], params.freq_domain_resource.data(), 6);
    pdu.cce_reg_mapping_type = 0;
    pdu.reg_bundle_size = 6;
    pdu.interleaver_size = 2;
    pdu.coreset_type = 0;
    pdu.shift_index = 0;
    pdu.precoder_granularity = 0;
    pdu.num_dl_dci = params.num_dl_dci;
    return pdu;
}

std::vector<std::uint8_t> create_dl_tti_request_with_pdsch(const PdschPduParams &params) {
    constexpr std::size_t HEADER_SIZE = sizeof(scf_fapi_dl_tti_req_t);
    constexpr std::size_t PDU_HEADER_SIZE = 2 * sizeof(std::uint16_t);
    const std::size_t pdu_config_size = get_pdsch_pdu_total_size(
            params.num_codewords, params.dig_bf_interfaces, params.pdu_bitmap, params.num_prgs);
    const std::size_t pdu_total_size = PDU_HEADER_SIZE + pdu_config_size;
    const std::size_t total_size = HEADER_SIZE + pdu_total_size;

    std::vector<std::uint8_t> buffer(total_size, 0);

    auto *request = aerial::casts::assume_cast<scf_fapi_dl_tti_req_t>(buffer.data());
    request->sfn = 100;
    request->slot = 5;
    request->num_pdus = 1;
    request->ngroup = 0;

    auto pdu_header = std::span{buffer}.subspan(HEADER_SIZE);
    const auto pdu_type = static_cast<std::uint16_t>(DL_TTI_PDU_TYPE_PDSCH);
    std::memcpy(pdu_header.data(), &pdu_type, sizeof(std::uint16_t));
    const auto pdu_size_field = static_cast<std::uint16_t>(pdu_total_size);
    std::memcpy(
            pdu_header.subspan(sizeof(std::uint16_t)).data(),
            &pdu_size_field,
            sizeof(std::uint16_t));

    create_basic_pdsch_pdu(std::span{buffer}.subspan(HEADER_SIZE + PDU_HEADER_SIZE), params);

    return buffer;
}

std::vector<std::uint8_t> create_dl_tti_request_with_ssb(const SsbPduParams &params) {
    constexpr std::size_t HEADER_SIZE = sizeof(scf_fapi_dl_tti_req_t);
    constexpr std::size_t PDU_HEADER_SIZE = 2 * sizeof(std::uint16_t);
    constexpr std::size_t PDU_CONFIG_SIZE = sizeof(scf_fapi_ssb_pdu_t);
    const std::size_t bf_size = get_min_bf_size(params.dig_bf_interfaces);
    const std::size_t pdu_total_size = PDU_HEADER_SIZE + PDU_CONFIG_SIZE + bf_size;
    const std::size_t total_size = HEADER_SIZE + pdu_total_size;

    std::vector<std::uint8_t> buffer(total_size, 0);

    auto *request = aerial::casts::assume_cast<scf_fapi_dl_tti_req_t>(buffer.data());
    request->sfn = 100;
    request->slot = 5;
    request->num_pdus = 1;
    request->ngroup = 0;

    auto pdu_header = std::span{buffer}.subspan(HEADER_SIZE);
    const auto pdu_type = static_cast<std::uint16_t>(DL_TTI_PDU_TYPE_SSB);
    std::memcpy(pdu_header.data(), &pdu_type, sizeof(std::uint16_t));
    const auto pdu_size_field = static_cast<std::uint16_t>(pdu_total_size);
    std::memcpy(
            pdu_header.subspan(sizeof(std::uint16_t)).data(),
            &pdu_size_field,
            sizeof(std::uint16_t));

    const auto ssb_pdu = create_basic_ssb_pdu(params);
    std::memcpy(
            std::span{buffer}.subspan(HEADER_SIZE + PDU_HEADER_SIZE).data(),
            &ssb_pdu,
            PDU_CONFIG_SIZE);

    // Write beamforming struct after SSB PDU (into pc_and_bf[0])
    const std::size_t bf_offset = HEADER_SIZE + PDU_HEADER_SIZE + PDU_CONFIG_SIZE;
    const bool has_beams = std::ranges::any_of(params.beam_ids, [](auto b) { return b != 0; });
    if (has_beams) {
        write_dl_beamforming_struct(
                std::span{buffer}.subspan(bf_offset),
                params.dig_bf_interfaces,
                params.pmi_idx,
                std::span{params.beam_ids});
    } else {
        write_beamforming_struct(
                std::span{buffer}.subspan(bf_offset), params.dig_bf_interfaces, params.pmi_idx);
    }

    return buffer;
}

std::vector<std::uint8_t> create_dl_tti_request_with_pdcch(const PdcchPduParams &params) {
    constexpr std::size_t HEADER_SIZE = sizeof(scf_fapi_dl_tti_req_t);
    constexpr std::size_t PDU_HEADER_SIZE = 2 * sizeof(std::uint16_t);
    const std::size_t pdu_config_size = get_pdcch_pdu_total_size(params.num_dl_dci);
    const std::size_t pdu_total_size = PDU_HEADER_SIZE + pdu_config_size;
    const std::size_t total_size = HEADER_SIZE + pdu_total_size;

    std::vector<std::uint8_t> buffer(total_size, 0);

    auto *request = aerial::casts::assume_cast<scf_fapi_dl_tti_req_t>(buffer.data());
    request->sfn = 100;
    request->slot = 5;
    request->num_pdus = 1;
    request->ngroup = 0;

    auto pdu_header = std::span{buffer}.subspan(HEADER_SIZE);
    const auto pdu_type = static_cast<std::uint16_t>(DL_TTI_PDU_TYPE_PDCCH);
    std::memcpy(pdu_header.data(), &pdu_type, sizeof(std::uint16_t));
    const auto pdu_size = static_cast<std::uint16_t>(pdu_total_size);
    std::memcpy(pdu_header.subspan(sizeof(std::uint16_t)).data(), &pdu_size, sizeof(std::uint16_t));

    const std::size_t pdcch_offset = HEADER_SIZE + PDU_HEADER_SIZE;
    const auto pdcch_pdu = create_basic_pdcch_pdu(params);
    std::memcpy(std::span{buffer}.subspan(pdcch_offset).data(), &pdcch_pdu, sizeof(pdcch_pdu));

    if (params.num_dl_dci > 0) {
        const std::size_t dci_offset = pdcch_offset + sizeof(scf_fapi_pdcch_pdu_t);
        auto *dci = aerial::casts::assume_cast<scf_fapi_dl_dci_t>(
                std::span{buffer}.subspan(dci_offset).data());
        std::memset(dci, 0, sizeof(scf_fapi_dl_dci_t));
        dci->rnti = 0x1234;
        dci->aggregation_level = 4;

        const std::size_t bf_offset = dci_offset + sizeof(scf_fapi_dl_dci_t);
        auto *bf = aerial::casts::assume_cast<scf_fapi_tx_precoding_beamforming_t>(
                std::span{buffer}.subspan(bf_offset).data());
        std::memset(bf, 0, sizeof(scf_fapi_tx_precoding_beamforming_t));
        bf->num_prgs = 1;
        bf->prg_size = MAX_PRBS_FR1_100MHZ;
        bf->dig_bf_interfaces = params.dig_bf_interfaces;

        const std::size_t pwr_offset = bf_offset + sizeof(scf_fapi_tx_precoding_beamforming_t);
        auto *pwr = aerial::casts::assume_cast<scf_fapi_pdcch_tx_power_info_t>(
                std::span{buffer}.subspan(pwr_offset).data());
        pwr->beta_pdcch_1_0 = 0;
        set_pdcch_power_control_offset_ss(*pwr, params.power_control_offset_ss);
    }

    return buffer;
}

std::vector<std::uint8_t> create_dl_tti_request_with_csirs(const CsiRsPduParams &params) {
    constexpr std::size_t HEADER_SIZE = sizeof(scf_fapi_dl_tti_req_t);
    constexpr std::size_t PDU_HEADER_SIZE = 2 * sizeof(std::uint16_t);
    constexpr std::size_t PDU_CONFIG_SIZE = sizeof(scf_fapi_csi_rsi_pdu_t);
    // CSI-RS BF is embedded (pc_and_bf member) -- extra buffer for flexible array data.
    // When dig_bf_interfaces == 0, no per-PRG data is written.
    const std::size_t bf_extra = (params.dig_bf_interfaces == 0)
                                         ? 0
                                         : (1 + params.dig_bf_interfaces) * sizeof(std::uint16_t);
    const std::size_t pdu_total_size = PDU_HEADER_SIZE + PDU_CONFIG_SIZE + bf_extra;
    const std::size_t total_size = HEADER_SIZE + pdu_total_size;

    std::vector<std::uint8_t> buffer(total_size, 0);

    auto *request = aerial::casts::assume_cast<scf_fapi_dl_tti_req_t>(buffer.data());
    request->sfn = 100;
    request->slot = 5;
    request->num_pdus = 1;
    request->ngroup = 0;

    auto pdu_header = std::span{buffer}.subspan(HEADER_SIZE);
    const auto pdu_type = static_cast<std::uint16_t>(DL_TTI_PDU_TYPE_CSI_RS);
    std::memcpy(pdu_header.data(), &pdu_type, sizeof(std::uint16_t));
    const auto pdu_size_field = static_cast<std::uint16_t>(pdu_total_size);
    std::memcpy(
            pdu_header.subspan(sizeof(std::uint16_t)).data(),
            &pdu_size_field,
            sizeof(std::uint16_t));

    auto csirs_pdu = create_basic_csirs_pdu(params);
    // Set BF fields on embedded pc_and_bf member
    csirs_pdu.pc_and_bf.num_prgs = 1;
    csirs_pdu.pc_and_bf.prg_size = MAX_PRBS_FR1_100MHZ;
    csirs_pdu.pc_and_bf.dig_bf_interfaces = params.dig_bf_interfaces;
    std::memcpy(
            std::span{buffer}.subspan(HEADER_SIZE + PDU_HEADER_SIZE).data(),
            &csirs_pdu,
            PDU_CONFIG_SIZE);

    // Write flexible array data for BF struct (pm_idx_and_beam_idx extends beyond struct).
    // Only when dig_bf_interfaces > 0; otherwise no per-PRG data is encoded.
    if (params.dig_bf_interfaces > 0) {
        const std::size_t bf_data_offset = HEADER_SIZE + PDU_HEADER_SIZE + PDU_CONFIG_SIZE;
        auto bf_span = std::span{buffer}.subspan(bf_data_offset);
        std::memcpy(bf_span.data(), &params.pmi_idx, sizeof(std::uint16_t));
        const auto beam_span = std::span<const std::uint16_t>{params.beam_ids};
        for (std::uint8_t i = 0; i < params.dig_bf_interfaces && i < beam_span.size(); ++i) {
            const auto beam_val = beam_span[i];
            std::memcpy(
                    bf_span.subspan(
                                   sizeof(std::uint16_t) +
                                   static_cast<std::size_t>(i) * sizeof(std::uint16_t))
                            .data(),
                    &beam_val,
                    sizeof(std::uint16_t));
        }
    }

    return buffer;
}

constexpr std::size_t MULTI_CH_PDU_HDR_SIZE = 2 * sizeof(std::uint16_t);

void write_pdu_header(
        std::span<std::uint8_t> buf,
        const std::size_t offset,
        const std::uint16_t pdu_type,
        const std::uint16_t pdu_size) {
    std::memcpy(buf.subspan(offset).data(), &pdu_type, sizeof(std::uint16_t));
    std::memcpy(
            buf.subspan(offset + sizeof(std::uint16_t)).data(), &pdu_size, sizeof(std::uint16_t));
}

std::size_t compute_pdsch_size(const PdschPduParams &p) {
    return MULTI_CH_PDU_HDR_SIZE +
           get_pdsch_pdu_total_size(p.num_codewords, p.dig_bf_interfaces, p.pdu_bitmap, p.num_prgs);
}

std::size_t compute_ssb_size(const SsbPduParams &p) {
    return MULTI_CH_PDU_HDR_SIZE + sizeof(scf_fapi_ssb_pdu_t) +
           get_min_bf_size(p.dig_bf_interfaces);
}

bool pdcch_has_dci(const PdcchPduParams &p) {
    return p.num_dl_dci > 0 || p.dig_bf_interfaces > 0 || p.pmi_idx > 0;
}

std::size_t compute_pdcch_size(const PdcchPduParams &p) {
    std::size_t dci_size{};
    if (pdcch_has_dci(p)) {
        dci_size = sizeof(scf_fapi_dl_dci_t) + get_min_bf_size(p.dig_bf_interfaces) +
                   sizeof(scf_fapi_pdcch_tx_power_info_t);
    }
    return MULTI_CH_PDU_HDR_SIZE + sizeof(scf_fapi_pdcch_pdu_t) + dci_size;
}

std::size_t compute_csirs_size(const CsiRsPduParams &p) {
    const std::size_t bf_extra =
            (p.dig_bf_interfaces == 0) ? 0 : (1 + p.dig_bf_interfaces) * sizeof(std::uint16_t);
    return MULTI_CH_PDU_HDR_SIZE + sizeof(scf_fapi_csi_rsi_pdu_t) + bf_extra;
}

void write_pdsch_pdu(std::span<std::uint8_t> buf, std::size_t offset, const PdschPduParams &p) {
    const auto total = compute_pdsch_size(p);
    write_pdu_header(
            buf,
            offset,
            static_cast<std::uint16_t>(DL_TTI_PDU_TYPE_PDSCH),
            static_cast<std::uint16_t>(total));
    create_basic_pdsch_pdu(buf.subspan(offset + MULTI_CH_PDU_HDR_SIZE), p);
}

void write_ssb_pdu(std::span<std::uint8_t> buf, std::size_t offset, const SsbPduParams &p) {
    const auto total = compute_ssb_size(p);
    write_pdu_header(
            buf,
            offset,
            static_cast<std::uint16_t>(DL_TTI_PDU_TYPE_SSB),
            static_cast<std::uint16_t>(total));
    const auto ssb_pdu = create_basic_ssb_pdu(p);
    std::memcpy(
            buf.subspan(offset + MULTI_CH_PDU_HDR_SIZE).data(),
            &ssb_pdu,
            sizeof(scf_fapi_ssb_pdu_t));
    const std::size_t bf_off = offset + MULTI_CH_PDU_HDR_SIZE + sizeof(scf_fapi_ssb_pdu_t);
    if (std::ranges::any_of(p.beam_ids, [](auto b) { return b != 0; })) {
        write_dl_beamforming_struct(
                buf.subspan(bf_off), p.dig_bf_interfaces, p.pmi_idx, std::span{p.beam_ids});
    } else {
        write_beamforming_struct(buf.subspan(bf_off), p.dig_bf_interfaces, p.pmi_idx);
    }
}

// NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
void write_pdcch_pdu(std::span<std::uint8_t> buf, std::size_t offset, const PdcchPduParams &p) {
    const auto total = compute_pdcch_size(p);
    write_pdu_header(
            buf,
            offset,
            static_cast<std::uint16_t>(DL_TTI_PDU_TYPE_PDCCH),
            static_cast<std::uint16_t>(total));
    auto pdcch_pdu = create_basic_pdcch_pdu(p);
    if (pdcch_has_dci(p) && pdcch_pdu.num_dl_dci == 0) {
        pdcch_pdu.num_dl_dci = 1;
    }
    std::memcpy(
            buf.subspan(offset + MULTI_CH_PDU_HDR_SIZE).data(),
            &pdcch_pdu,
            sizeof(scf_fapi_pdcch_pdu_t));

    if (!pdcch_has_dci(p)) {
        return;
    }

    const std::size_t dci_off = offset + MULTI_CH_PDU_HDR_SIZE + sizeof(scf_fapi_pdcch_pdu_t);
    auto *dci = aerial::casts::assume_cast<scf_fapi_dl_dci_t>(buf.data() + dci_off);
    std::memset(dci, 0, sizeof(scf_fapi_dl_dci_t));
    dci->rnti = 0x1234;
    dci->aggregation_level = 1;

    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-array-to-pointer-decay,hicpp-no-array-decay)
    const auto bf_span = buf.subspan(dci_off + offsetof(scf_fapi_dl_dci_t, payload));
    if (std::ranges::any_of(p.beam_ids, [](auto b) { return b != 0; })) {
        write_dl_beamforming_struct(bf_span, p.dig_bf_interfaces, p.pmi_idx, std::span{p.beam_ids});
    } else {
        write_beamforming_struct(bf_span, p.dig_bf_interfaces, p.pmi_idx);
    }

    const std::size_t pwr_off =
            dci_off + sizeof(scf_fapi_dl_dci_t) + get_min_bf_size(p.dig_bf_interfaces);
    auto *pwr = aerial::casts::assume_cast<scf_fapi_pdcch_tx_power_info_t>(buf.data() + pwr_off);
    pwr->beta_pdcch_1_0 = 0;
    set_pdcch_power_control_offset_ss(*pwr, p.power_control_offset_ss);
}
// NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)

void write_csirs_pdu(std::span<std::uint8_t> buf, std::size_t offset, const CsiRsPduParams &p) {
    const auto total = compute_csirs_size(p);
    write_pdu_header(
            buf,
            offset,
            static_cast<std::uint16_t>(DL_TTI_PDU_TYPE_CSI_RS),
            static_cast<std::uint16_t>(total));
    auto csirs_pdu = create_basic_csirs_pdu(p);
    csirs_pdu.pc_and_bf.num_prgs = 1;
    csirs_pdu.pc_and_bf.prg_size = MAX_PRBS_FR1_100MHZ;
    csirs_pdu.pc_and_bf.dig_bf_interfaces = p.dig_bf_interfaces;
    std::memcpy(
            buf.subspan(offset + MULTI_CH_PDU_HDR_SIZE).data(),
            &csirs_pdu,
            sizeof(scf_fapi_csi_rsi_pdu_t));

    if (p.dig_bf_interfaces > 0) {
        const std::size_t bf_data_off =
                offset + MULTI_CH_PDU_HDR_SIZE + sizeof(scf_fapi_csi_rsi_pdu_t);
        std::memcpy(buf.subspan(bf_data_off).data(), &p.pmi_idx, sizeof(std::uint16_t));
        const auto beam_span = std::span<const std::uint16_t>{p.beam_ids};
        for (std::uint8_t bi = 0; bi < p.dig_bf_interfaces && bi < beam_span.size(); ++bi) {
            const auto beam_val = beam_span[bi];
            std::memcpy(
                    buf.subspan(
                               bf_data_off + sizeof(std::uint16_t) +
                               static_cast<std::size_t>(bi) * sizeof(std::uint16_t))
                            .data(),
                    &beam_val,
                    sizeof(std::uint16_t));
        }
    }
}

std::vector<std::uint8_t> create_dl_tti_request_multi_channel(const MultiChannelDlRequest &req) {
    static constexpr std::size_t HEADER_SIZE = sizeof(scf_fapi_dl_tti_req_t);

    const std::size_t pdsch_total = req.pdsch ? compute_pdsch_size(*req.pdsch) : 0;
    const std::size_t ssb_total = req.ssb ? compute_ssb_size(*req.ssb) : 0;
    const std::size_t pdcch_total = req.pdcch ? compute_pdcch_size(*req.pdcch) : 0;
    const std::size_t csirs_total = req.csirs ? compute_csirs_size(*req.csirs) : 0;

    std::vector<std::uint8_t> buffer(
            HEADER_SIZE + pdsch_total + ssb_total + pdcch_total + csirs_total, 0);

    auto *request = aerial::casts::assume_cast<scf_fapi_dl_tti_req_t>(buffer.data());
    gsl_Expects(request != nullptr);
    request->sfn = 100;
    request->slot = 5;
    request->ngroup = 0;

    std::uint8_t num_pdus{};
    std::size_t offset = HEADER_SIZE;

    auto emit = [&buffer, &offset, &num_pdus](auto write_fn, auto size, const auto &params) {
        write_fn(std::span{buffer}, offset, params);
        offset += size;
        ++num_pdus;
    };

    if (req.pdsch) {
        emit(write_pdsch_pdu, pdsch_total, *req.pdsch);
    }
    if (req.ssb) {
        emit(write_ssb_pdu, ssb_total, *req.ssb);
    }
    if (req.pdcch) {
        emit(write_pdcch_pdu, pdcch_total, *req.pdcch);
    }
    if (req.csirs) {
        emit(write_csirs_pdu, csirs_total, *req.csirs);
    }

    request->num_pdus = num_pdus;
    return buffer;
}

std::vector<std::uint8_t>
create_empty_dl_tti_request(const std::uint16_t sfn, const std::uint16_t slot) {
    std::vector<std::uint8_t> buffer(sizeof(scf_fapi_dl_tti_req_t), 0);
    auto *request = aerial::casts::assume_cast<scf_fapi_dl_tti_req_t>(buffer.data());
    request->sfn = sfn;
    request->slot = slot;
    request->num_pdus = 0;
    request->ngroup = 0;
    return buffer;
}

std::vector<std::uint8_t>
create_empty_ul_dci_request(const std::uint16_t sfn, const std::uint16_t slot) {
    std::vector<std::uint8_t> buffer(sizeof(scf_fapi_ul_dci_t), 0);
    auto *request = aerial::casts::assume_cast<scf_fapi_ul_dci_t>(buffer.data());
    request->sfn = sfn;
    request->slot = slot;
    request->num_pdus = 0;
    return buffer;
}

std::vector<std::uint8_t> create_ul_dci_request_with_pdcch(
        const PdcchPduParams &params, const std::uint16_t sfn, const std::uint16_t slot) {
    constexpr std::size_t HEADER_SIZE = sizeof(scf_fapi_ul_dci_t);
    constexpr std::size_t PDU_HEADER_SIZE = 2 * sizeof(std::uint16_t);
    constexpr std::size_t PDU_CONFIG_SIZE = sizeof(scf_fapi_pdcch_pdu_t);
    constexpr std::size_t PDU_TOTAL_SIZE = PDU_HEADER_SIZE + PDU_CONFIG_SIZE;
    const std::size_t total_size = HEADER_SIZE + PDU_TOTAL_SIZE;

    std::vector<std::uint8_t> buffer(total_size, 0);

    auto *request = aerial::casts::assume_cast<scf_fapi_ul_dci_t>(buffer.data());
    request->sfn = sfn;
    request->slot = slot;
    request->num_pdus = 1;

    auto pdu_header = std::span{buffer}.subspan(HEADER_SIZE);
    const auto pdu_type = static_cast<std::uint16_t>(DL_TTI_PDU_TYPE_PDCCH);
    std::memcpy(pdu_header.data(), &pdu_type, sizeof(std::uint16_t));
    const auto pdu_size = static_cast<std::uint16_t>(PDU_TOTAL_SIZE);
    std::memcpy(pdu_header.subspan(sizeof(std::uint16_t)).data(), &pdu_size, sizeof(std::uint16_t));

    const auto pdcch_pdu = create_basic_pdcch_pdu(params);
    std::memcpy(
            std::span{buffer}.subspan(HEADER_SIZE + PDU_HEADER_SIZE).data(),
            &pdcch_pdu,
            PDU_CONFIG_SIZE);

    return buffer;
}

std::vector<std::uint8_t>
create_dl_tti_request_with_multiple_pdsch(const std::vector<PdschPduParams> &pdsch_pdus) {
    constexpr std::size_t HEADER_SIZE = sizeof(scf_fapi_dl_tti_req_t);
    constexpr std::size_t PDU_HEADER_SIZE = 2 * sizeof(std::uint16_t);

    std::size_t total_pdu_payload = 0;
    std::vector<std::size_t> pdu_config_sizes;
    pdu_config_sizes.reserve(pdsch_pdus.size());
    for (const auto &p : pdsch_pdus) {
        const auto cfg_size = get_pdsch_pdu_total_size(
                p.num_codewords, p.dig_bf_interfaces, p.pdu_bitmap, p.num_prgs);
        pdu_config_sizes.push_back(cfg_size);
        total_pdu_payload += PDU_HEADER_SIZE + cfg_size;
    }

    const std::size_t total_size = HEADER_SIZE + total_pdu_payload;
    std::vector<std::uint8_t> buffer(total_size, 0);

    auto *request = aerial::casts::assume_cast<scf_fapi_dl_tti_req_t>(buffer.data());
    gsl_Expects(request != nullptr);
    request->sfn = 100;
    request->slot = 5;
    request->num_pdus = static_cast<std::uint8_t>(pdsch_pdus.size());
    request->ngroup = 0;

    std::size_t offset = HEADER_SIZE;
    for (std::size_t i = 0; i < pdsch_pdus.size(); ++i) {
        const auto pdu_total_size =
                static_cast<std::uint16_t>(PDU_HEADER_SIZE + pdu_config_sizes[i]);
        auto pdu_span = std::span{buffer}.subspan(offset);
        const auto pdu_type = static_cast<std::uint16_t>(DL_TTI_PDU_TYPE_PDSCH);
        std::memcpy(pdu_span.data(), &pdu_type, sizeof(std::uint16_t));
        std::memcpy(
                pdu_span.subspan(sizeof(std::uint16_t)).data(),
                &pdu_total_size,
                sizeof(std::uint16_t));
        offset += PDU_HEADER_SIZE;

        create_basic_pdsch_pdu(std::span{buffer}.subspan(offset), pdsch_pdus[i]);
        offset += pdu_config_sizes[i];
    }

    return buffer;
}

aerial::oran::OranCPlaneConfig make_dl_modcomp_config(const std::uint16_t num_ap) {
    auto config = make_dl_test_config(num_ap);
    config.ru_config.dl_compression_method = aerial::oran::CompressionMethod::ModulationCompression;
    config.port_mask_config.mimo_mode = aerial::oran::MimoMode::MassiveMimo;
    return config;
}

EmptyUlDci::EmptyUlDci()
        : buffer(create_empty_ul_dci_request()),
          request(aerial::casts::assume_cast<const scf_fapi_ul_dci_t>(buffer.data())),
          body_len(buffer.size() - sizeof(scf_fapi_body_header_t)) {}

DbtPduBuilder::DbtPduBuilder(
        const std::uint16_t num_beams, // NOLINT(bugprone-easily-swappable-parameters)
        const std::uint16_t num_ports,
        const std::uint16_t beam_id_start) {
    static constexpr std::size_t HDR_SIZE = 4;
    static constexpr std::size_t IQ_PAIR = 2 * sizeof(std::int16_t);
    const auto per_beam = sizeof(std::uint16_t) + num_ports * IQ_PAIR;
    buffer_.resize(HDR_SIZE + num_beams * per_beam, std::byte{});

    auto *hdr = aerial::casts::assume_cast<scf_fapi_dbt_pdu_t>(buffer_.data());
    hdr->numDigBeams = num_beams;
    hdr->numTXRUs = num_ports;

    // IQ data stored big-endian (wire format), matching what store_dbt_pdu expects.
    std::size_t pos = HDR_SIZE;
    for (std::uint16_t b = 0; b < num_beams; ++b) {
        const auto beam_id = static_cast<std::uint16_t>(beam_id_start + b);
        std::memcpy(&buffer_.at(pos), &beam_id, sizeof(beam_id));
        pos += sizeof(beam_id);
        for (std::uint16_t p = 0; p < num_ports; ++p) {
            const auto re = static_cast<std::int16_t>(
                    aerial::oran::cpu_to_be_16(static_cast<std::uint16_t>(beam_id)));
            const auto im = static_cast<std::int16_t>(
                    aerial::oran::cpu_to_be_16(static_cast<std::uint16_t>(p + 1)));
            std::memcpy(&buffer_.at(pos), &re, sizeof(re));
            pos += sizeof(re);
            std::memcpy(&buffer_.at(pos), &im, sizeof(im));
            pos += sizeof(im);
        }
    }
}

const scf_fapi_dbt_pdu_t &DbtPduBuilder::pdu() const {
    return *aerial::casts::assume_cast<const scf_fapi_dbt_pdu_t>(buffer_.data());
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
aerial::oran::BfwDbtConfig make_test_dbt_config(
        const std::uint16_t num_beams,
        const std::uint16_t num_ports,
        const std::uint16_t beam_id_start) {
    const DbtPduBuilder dbt(num_beams, num_ports, beam_id_start);
    const auto *raw = aerial::casts::assume_cast<const std::uint8_t>(&dbt.pdu());
    const auto pdu_size =
            std::size_t{4} +
            std::size_t{num_beams} *
                    (sizeof(std::uint16_t) + std::size_t{num_ports} * 2 * sizeof(std::int16_t));
    const auto payload = std::span<const std::uint8_t>{raw, pdu_size};
    return aerial::oran::BfwDbtConfig{
            .pdus = {aerial::oran::BfwDbtPduConfig{
                    .payload = std::vector<std::uint8_t>{payload.begin(), payload.end()}}}};
}

aerial::oran::CPlaneGeneratorConfig
make_test_generator_config(const std::size_t num_cells, const GeneratorTestConfigParams &params) {
    const auto numerology = aerial::oran::from_scs(aerial::oran::SubcarrierSpacing::Scs30Khz);
    const auto stride = std::max(params.eaxc_base_stride, params.num_antenna_ports);

    aerial::oran::CPlaneGeneratorConfig config{};
    config.cells.reserve(num_cells);
    for (std::size_t i = 0; i < num_cells; ++i) {
        aerial::oran::CPlaneGeneratorCellConfig cell{};
        cell.src_mac = fmt::format("00:11:22:33:44:{:02X}", i);
        cell.dst_mac = fmt::format("00:11:22:33:55:{:02X}", i);
        cell.vlan_tci = static_cast<std::uint16_t>(100 + i);
        const auto base = static_cast<std::uint16_t>(i * stride);
        for (std::uint16_t p = 0; p < params.num_antenna_ports; ++p) {
            const auto id = aerial::oran::AntennaPortId{static_cast<std::uint16_t>(base + p)};
            cell.eaxc.ul.push_back(id);
            cell.eaxc.dl.push_back(id);
            cell.eaxc.prach.push_back(id);
            cell.eaxc.srs.push_back(id);
        }
        cell.mtu = params.mtu;
        cell.bandwidth_prbs = params.bandwidth_prbs;
        cell.numerology = numerology;
        cell.ssb_case = params.ssb_case;
        cell.ssb_subcarrier_spacing = params.ssb_subcarrier_spacing;
        cell.ssb_l_max = params.ssb_l_max;
        cell.port_mask_config =
                aerial::oran::make_uniform_port_mask_config(params.num_antenna_ports);
        config.cells.push_back(std::move(cell));
    }
    return config;
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-type-union-access)

} // namespace aerial::oran::test
