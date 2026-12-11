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
#include <cstdint>
#include <cstring>
#include <span>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

#include <tl/expected.hpp>

#include "oran/bfw_store.hpp"
#include "oran/cplane_utils.hpp"
#include "oran/oran_errors.hpp"
#include "oran_log.hpp"

namespace aerial::oran {

namespace {

constexpr std::size_t DBT_HDR_SIZE = 2 * sizeof(std::uint16_t);
constexpr std::size_t IQ_PAIR_BYTES = 2 * sizeof(std::int16_t);

/// DBT payload header fields parsed from the first 4 bytes of a TLV payload.
struct DbtPayloadHeader final {
    std::uint16_t num_beams{}; //!< numDigBeams from the FAPI DBT TLV
    std::uint16_t num_ports{}; //!< numTXRUs from the FAPI DBT TLV
};

/// Validate a DBT TLV byte payload's advertised size and return its parsed
/// header. Does not mutate any cell state.
[[nodiscard]] tl::expected<DbtPayloadHeader, std::error_code>
validate_dbt_payload(std::span<const std::uint8_t> tlv_payload) {
    if (tlv_payload.size() < DBT_HDR_SIZE) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "DBT payload too small: {} < {}",
                tlv_payload.size(),
                DBT_HDR_SIZE);
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }

    DbtPayloadHeader header{};
    std::memcpy(&header.num_beams, tlv_payload.data(), sizeof(header.num_beams));
    std::memcpy(
            &header.num_ports,
            tlv_payload.data() + sizeof(header.num_beams),
            sizeof(header.num_ports));

    const auto per_beam =
            sizeof(std::uint16_t) + static_cast<std::uint64_t>(header.num_ports) * IQ_PAIR_BYTES;
    const auto needed_payload = static_cast<std::uint64_t>(header.num_beams) * per_beam;
    if (DBT_HDR_SIZE + needed_payload > tlv_payload.size()) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "DBT payload size {} smaller than required {} for numDigBeams={} numTXRUs={}",
                tlv_payload.size(),
                DBT_HDR_SIZE + needed_payload,
                header.num_beams,
                header.num_ports);
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }
    return header;
}

/// Append beam records from a validated DBT payload into the cell's beam map.
/// Caller must validate payload via `validate_dbt_payload` first. The cell's
/// `beam_id_base`, `sent` flags, and `num_txrus` must already be initialized for
/// the active config; this helper only inserts beams.
[[nodiscard]] std::error_code append_dbt_beams(
        BfwStore::CellBfwData &cell,
        std::span<const std::uint8_t> tlv_payload,
        const DbtPayloadHeader &header) {
    const auto iq_bytes_per_beam = static_cast<std::size_t>(header.num_ports) * IQ_PAIR_BYTES;
    std::size_t pos = DBT_HDR_SIZE;
    cell.beams.reserve(cell.beams.size() + header.num_beams);

    for (std::uint16_t i = 0; i < header.num_beams; ++i) {
        std::uint16_t beam_id{};
        std::memcpy(&beam_id, tlv_payload.data() + pos, sizeof(beam_id));
        pos += sizeof(beam_id);

        const auto &config = cell.config;
        if (beam_id < config.static_beam_id_start || beam_id > config.static_beam_id_end) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "DBT beam ID {} out of static range [{}, {}]",
                    beam_id,
                    config.static_beam_id_start,
                    config.static_beam_id_end);
            return make_error_code(OranErrc::BfwBeamIdOutOfRange);
        }

        // FAPI delivers IQ in host byte order. Byte-swap to network order (wire-ready).
        std::vector<std::uint8_t> iq_data(iq_bytes_per_beam);
        std::size_t out_off = 0;
        for (std::uint16_t port = 0; port < header.num_ports; ++port) {
            std::int16_t host_re{};
            std::int16_t host_im{};
            std::memcpy(&host_re, tlv_payload.data() + pos, sizeof(host_re));
            pos += sizeof(host_re);
            std::memcpy(&host_im, tlv_payload.data() + pos, sizeof(host_im));
            pos += sizeof(host_im);

            const auto real =
                    static_cast<std::int16_t>(cpu_to_be_16(static_cast<std::uint16_t>(host_re)));
            const auto imag =
                    static_cast<std::int16_t>(cpu_to_be_16(static_cast<std::uint16_t>(host_im)));
            std::memcpy(&iq_data.at(out_off), &real, sizeof(real));
            out_off += sizeof(real);
            std::memcpy(&iq_data.at(out_off), &imag, sizeof(imag));
            out_off += sizeof(imag);
        }

        cell.beams[beam_id] = BfwStore::BeamData{.iq = std::move(iq_data)};
    }
    return {};
}

[[nodiscard]] std::error_code reset_cell_dbt(BfwStore::CellBfwData &cell);

/// Load @p config into @p cell, clearing that object first. On a parse error the
/// object is left with an empty beam map. Does not touch any other cell.
[[nodiscard]] std::error_code load_dbt_into(
        BfwStore::CellBfwData &cell,
        const BfwDbtConfig &config,
        [[maybe_unused]] const std::size_t cell_index) {
    if (const auto ec = reset_cell_dbt(cell)) {
        return ec;
    }
    if (config.pdus.empty()) {
        return {};
    }

    bool num_txrus_set = false;
    for (std::size_t i = 0; i < config.pdus.size(); ++i) {
        const auto &pdu = config.pdus[i];
        const auto payload = std::span{pdu.payload};

        const auto validation = validate_dbt_payload(payload);
        if (!validation) {
            cell.beams.clear();
            cell.num_txrus = 0;
            return validation.error();
        }
        const auto pdu_num_ports = validation->num_ports;
        if (!num_txrus_set) {
            cell.num_txrus = pdu_num_ports;
            num_txrus_set = true;
        } else if (cell.num_txrus != pdu_num_ports) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "store_dbt_config cell {}: PDU {} numTXRUs {} != cell numTXRUs {}",
                    cell_index,
                    i,
                    pdu_num_ports,
                    cell.num_txrus);
            cell.beams.clear();
            cell.num_txrus = 0;
            return make_error_code(OranErrc::InvalidParameter);
        }

        if (const auto ec = append_dbt_beams(cell, payload, *validation)) {
            cell.beams.clear();
            cell.num_txrus = 0;
            return ec;
        }
    }
    return {};
}

/// Reset a cell's DBT state in preparation for a fresh load. Sized `sent` per
/// `static_beam_id_start..static_beam_id_end`, leaves `num_txrus` zero so that
/// the first appended PDU sets it.
[[nodiscard]] std::error_code reset_cell_dbt(BfwStore::CellBfwData &cell) {
    const auto &config = cell.config;
    if (config.static_beam_id_end < config.static_beam_id_start) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "BfwStore: static_beam_id_end {} < static_beam_id_start {}",
                config.static_beam_id_end,
                config.static_beam_id_start);
        return make_error_code(OranErrc::InvalidParameter);
    }
    cell.beams.clear();
    cell.num_txrus = 0;
    cell.beam_id_base = config.static_beam_id_start;
    const auto range_size =
            static_cast<std::size_t>(config.static_beam_id_end - config.static_beam_id_start) + 1;
    cell.sent.assign(range_size, false);
    return {};
}

} // namespace

void BfwStore::register_cells(std::span<const BfwConfig> cell_configs) {
    cells_.clear();
    cells_.resize(cell_configs.size());
    for (std::size_t i = 0; i < cell_configs.size(); ++i) {
        cells_[i].config = cell_configs[i];
    }
}

void BfwStore::register_cells(const std::size_t num_cells, const BfwConfig &shared_config) {
    cells_.clear();
    cells_.resize(num_cells);
    for (auto &cell : cells_) {
        cell.config = shared_config;
    }
}

std::error_code
BfwStore::update_cell_config(const std::size_t cell_index, const BfwConfig &config) {
    if (cell_index >= cells_.size()) {
        return make_error_code(OranErrc::BfwCellIndexOutOfRange);
    }
    cells_[cell_index].config = config;
    return {};
}

std::error_code
BfwStore::store_dbt_config(const std::size_t cell_index, const BfwDbtConfig &config) {
    if (cell_index >= cells_.size()) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "store_dbt_config: cell_index {} >= registered cells {}",
                cell_index,
                cells_.size());
        return make_error_code(OranErrc::BfwCellIndexOutOfRange);
    }

    return load_dbt_into(cells_[cell_index], config, cell_index);
}

/**
 * Kept as an instance method so it pairs with commit_cell_state in the BfwStore staging API.
 * It does not read the live table today.
 */
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
tl::expected<BfwStore::CellBfwData, std::error_code> BfwStore::make_cell_state(
        const std::size_t cell_index, const BfwConfig &config, const BfwDbtConfig &dbt) const {
    CellBfwData staged{};
    staged.config = config;
    if (const auto ec = load_dbt_into(staged, dbt, cell_index)) {
        return tl::unexpected(ec);
    }
    return staged;
}

std::error_code BfwStore::commit_cell_state(const std::size_t cell_index, CellBfwData state) {
    if (cell_index >= cells_.size()) {
        return make_error_code(OranErrc::BfwCellIndexOutOfRange);
    }
    cells_[cell_index] = std::move(state);
    return {};
}

tl::expected<std::span<const std::uint8_t>, std::error_code>
BfwStore::get_weights(const std::size_t cell_index, const std::uint16_t beam_id) const {
    if (cell_index >= cells_.size()) {
        return tl::unexpected(make_error_code(OranErrc::BfwCellIndexOutOfRange));
    }
    const auto it = cells_[cell_index].beams.find(beam_id);
    if (it == cells_[cell_index].beams.end()) {
        return std::span<const std::uint8_t>{};
    }
    return std::span{it->second.iq};
}

tl::expected<BfwSentStatus, std::error_code>
BfwStore::get_sent_status(const std::size_t cell_index, const std::uint16_t beam_id) const {
    if (cell_index >= cells_.size()) {
        return tl::unexpected(make_error_code(OranErrc::BfwCellIndexOutOfRange));
    }
    const auto &cell = cells_[cell_index];
    if (cell.beams.find(beam_id) == cell.beams.end()) {
        return BfwSentStatus::NotInDbt;
    }
    const auto idx = static_cast<std::size_t>(beam_id - cell.beam_id_base);
    return (idx < cell.sent.size() && cell.sent[idx]) ? BfwSentStatus::AlreadySent
                                                      : BfwSentStatus::NotYetSent;
}

std::error_code BfwStore::mark_sent(const std::size_t cell_index, const std::uint16_t beam_id) {
    if (cell_index >= cells_.size()) {
        return make_error_code(OranErrc::BfwCellIndexOutOfRange);
    }
    auto &cell = cells_[cell_index];
    if (cell.beams.find(beam_id) == cell.beams.end()) {
        return make_error_code(OranErrc::BfwBeamIdOutOfRange);
    }
    const auto idx = static_cast<std::size_t>(beam_id - cell.beam_id_base);
    if (idx >= cell.sent.size()) {
        return make_error_code(OranErrc::BfwBeamIdOutOfRange);
    }
    cell.sent[idx] = true;
    return {};
}

tl::expected<bool, std::error_code> BfwStore::is_configured(const std::size_t cell_index) const {
    if (cell_index >= cells_.size()) {
        return tl::unexpected(make_error_code(OranErrc::BfwCellIndexOutOfRange));
    }
    return !cells_[cell_index].beams.empty();
}

std::error_code BfwStore::reset_sent_flags(const std::size_t cell_index) {
    if (cell_index >= cells_.size()) {
        return make_error_code(OranErrc::BfwCellIndexOutOfRange);
    }
    std::fill(cells_[cell_index].sent.begin(), cells_[cell_index].sent.end(), false);
    return {};
}

tl::expected<std::size_t, std::error_code>
BfwStore::beam_count(const std::size_t cell_index) const noexcept {
    if (cell_index >= cells_.size()) {
        return tl::unexpected(make_error_code(OranErrc::BfwCellIndexOutOfRange));
    }
    return cells_[cell_index].beams.size();
}

tl::expected<bool, std::error_code>
BfwStore::has_sent_flags(const std::size_t cell_index) const noexcept {
    if (cell_index >= cells_.size()) {
        return tl::unexpected(make_error_code(OranErrc::BfwCellIndexOutOfRange));
    }
    return !cells_[cell_index].sent.empty();
}

const BfwConfig &BfwStore::cell_config(const std::size_t cell_index) const {
    return cells_.at(cell_index).config;
}

} // namespace aerial::oran
