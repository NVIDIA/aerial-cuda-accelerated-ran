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
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <aerial-fh-driver/oran.hpp>
#include <aerial-fh-driver/partial_uplane_slot_info.hpp>
#include <rte_errno.h>
#include <rte_ether.h>

#include <NamedType/named_type.hpp>
#include <fmt/format.h>
#include <tl/expected.hpp>
#include <wise_enum.h>

#include "oran/bfw_store.hpp"
#include "oran/bfw_utils.hpp"
#include "oran/cplane_generator.hpp"
#include "oran/cplane_message.hpp"
#include "oran/cplane_to_uplane.hpp"
#include "oran/cplane_types.hpp"
#include "oran/cplane_utils.hpp"
#include "oran/dpdk_buf.hpp" // IWYU pragma: keep
#include "oran/fapi_to_cplane.hpp"
#include "oran/modcomp_utils.hpp"
#include "oran/numerology.hpp"
#include "oran/oran_buf.hpp"
#include "oran/oran_common.hpp"
#include "oran/oran_errors.hpp"
#include "oran/pmi_beam_utils.hpp"
#include "oran/prach_utils.hpp"
#include "oran_log.hpp"

namespace aerial::oran {

PacketHeaderTemplate create_packet_header_template(
        const rte_ether_addr &src_mac,
        const rte_ether_addr &dest_mac,
        const std::uint16_t vlan_tci,
        const std::uint16_t enhanced_antenna_carrier) {

    PacketHeaderTemplate header{};

    // Ethernet header
    // NOLINTBEGIN(cppcoreguidelines-pro-bounds-array-to-pointer-decay,hicpp-no-array-decay)
    std::ranges::copy(src_mac.addr_bytes, header.eth.src_addr.addr_bytes);
    std::ranges::copy(dest_mac.addr_bytes, header.eth.dst_addr.addr_bytes);
    // NOLINTEND(cppcoreguidelines-pro-bounds-array-to-pointer-decay,hicpp-no-array-decay)
    header.eth.ether_type = cpu_to_be_16(RTE_ETHER_TYPE_VLAN);

    // VLAN header
    header.vlan.vlan_tci = cpu_to_be_16(vlan_tci);
    header.vlan.eth_proto = cpu_to_be_16(ETHER_TYPE_ECPRI);

    // eCPRI header template (fixed fields)
    // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
    header.ecpri.ecpriVersion = ORAN_DEF_ECPRI_VERSION;
    header.ecpri.ecpriReserved = ORAN_DEF_ECPRI_RESERVED;
    header.ecpri.ecpriConcatenation = ORAN_ECPRI_CONCATENATION_NO;
    header.ecpri.ecpriMessage = ECPRI_MSG_TYPE_RTC; // C-Plane
    header.ecpri.ecpriPcid = cpu_to_be_16(enhanced_antenna_carrier);
    header.ecpri.ecpriEbit = 1;     // End bit (last/only packet)
    header.ecpri.ecpriSubSeqid = 0; // No sub-sequencing
    // NOLINTEND(cppcoreguidelines-pro-type-union-access)

    return header;
}

[[nodiscard]] bool cplane_debug_enabled() noexcept {
#ifdef NVIPC_FMTLOG_ENABLE
    return fmtlog::DBG >= g_nvlog_component_levels[nvlog_get_component_id(log_tag::CPLANE)];
#else
    return false;
#endif
}

struct CPlaneSlotDebugShape final {
    std::size_t bfw_sections{};
    std::size_t bfw_payload_sections{};
    std::size_t bfw_cached_sections{};
    std::size_t dynamic_bfw_sections{};
    std::size_t static_bfw_sections{};
    std::size_t dynamic_bfw_sources{};
    std::size_t bfw_payload_port_refs{};
    std::size_t bfw_cached_port_refs{};
};

[[nodiscard]] CPlaneSlotDebugShape
collect_cplane_slot_debug_shape(const CPlaneSlotData &slot_data) {
    CPlaneSlotDebugShape shape{};
    shape.dynamic_bfw_sources = slot_data.bfw.dynamic_source_descriptors.size();
    for (const auto &info : slot_data.msg_infos) {
        for (const auto &section : slot_data.get_sections(info)) {
            if (!has_ext(section.ext_mask, SectionExtMask::Ext11)) {
                continue;
            }
            ++shape.bfw_sections;
            if (section.ext11_wire.static_bfw) {
                ++shape.static_bfw_sections;
            } else {
                ++shape.dynamic_bfw_sections;
            }

            bool section_has_payload = false;
            auto remaining = info.port_mask;
            while (remaining != 0) {
                const auto ap_idx = static_cast<std::uint8_t>(std::countr_zero(remaining));
                remaining &= remaining - 1;
                if (section.bfw_port_info.at(ap_idx).disable_bfws) {
                    ++shape.bfw_cached_port_refs;
                } else {
                    ++shape.bfw_payload_port_refs;
                    section_has_payload = true;
                }
            }
            if (section_has_payload) {
                ++shape.bfw_payload_sections;
            } else {
                ++shape.bfw_cached_sections;
            }
        }
    }
    return shape;
}

void log_cplane_prepare_debug_shape(
        [[maybe_unused]] const std::string_view direction_name,
        [[maybe_unused]] const std::size_t cell_index,
        const CPlaneSlotData &slot_data,
        [[maybe_unused]] const CPlanePacketCount &count_result) {
    if (!cplane_debug_enabled()) {
        return;
    }

    [[maybe_unused]] const auto shape = collect_cplane_slot_debug_shape(slot_data);
    NVLOGD_FMT(
            log_tag::CPLANE,
            "{} C-plane cell {}: message_infos={} sections={} chunks={} bfw_sections={} "
            "bfw_payload_sections={} bfw_cached_sections={} dyn_bfw_sections={} "
            "static_bfw_sections={} dyn_bfw_sources={} bfw_payload_ports={} bfw_cached_ports={} "
            "packets={} chains={}",
            direction_name,
            cell_index,
            slot_data.msg_infos.size(),
            slot_data.sections.size(),
            slot_data.chunks.size(),
            shape.bfw_sections,
            shape.bfw_payload_sections,
            shape.bfw_cached_sections,
            shape.dynamic_bfw_sections,
            shape.static_bfw_sections,
            shape.dynamic_bfw_sources,
            shape.bfw_payload_port_refs,
            shape.bfw_cached_port_refs,
            count_result.num_packets,
            count_result.num_chain_mbufs);
}

} // namespace aerial::oran

namespace {

/// Initialize the per-slot dynamic beam-ID counter.
/// The caller-supplied @p slot_dynamic_beam_id_start is the absolute beam ID
/// already selected by the SDK SlotMap.
[[nodiscard]] tl::expected<std::uint16_t, std::error_code> init_dynamic_beam_counter(
        const aerial::oran::BfwRuntimeConfig &bfw, const std::uint16_t slot_dynamic_beam_id_start) {
    if (slot_dynamic_beam_id_start < bfw.config.dynamic_beam_id_start ||
        slot_dynamic_beam_id_start > bfw.config.dynamic_beam_id_end) {
        NVLOGE_FMT(
                aerial::oran::log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Dynamic beam counter init out of range: requested={} range=[{}, {}]",
                slot_dynamic_beam_id_start,
                bfw.config.dynamic_beam_id_start,
                bfw.config.dynamic_beam_id_end);
        return tl::unexpected(make_error_code(aerial::oran::OranErrc::InvalidParameter));
    }

    return slot_dynamic_beam_id_start;
}

/// Validate eAxC flows exist and port count matches for a C-plane message
[[nodiscard]] std::error_code validate_message_flows(
        const std::vector<aerial::oran::OranFlow> &cell_flows,
        const std::uint64_t port_mask,
        [[maybe_unused]] const std::size_t cell_index,
        [[maybe_unused]] const aerial::oran::FlowCategory cat,
        [[maybe_unused]] const aerial::oran::ChannelType channel,
        [[maybe_unused]] const std::size_t msg_count) {
    if (cell_flows.empty()) {
        NVLOGE_FMT(
                aerial::oran::log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "No eAxC flows for cell {} category {} - dropping {} messages",
                cell_index,
                wise_enum::to_string(cat),
                msg_count);
        return std::make_error_code(std::errc::invalid_argument);
    }

    const auto num_ports = static_cast<std::size_t>(std::popcount(port_mask));
    if (num_ports > cell_flows.size()) {
        NVLOGE_FMT(
                aerial::oran::log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Port mask has {} active ports but only {} eAxC flows for cell {} category {}",
                num_ports,
                cell_flows.size(),
                cell_index,
                wise_enum::to_string(cat));
        return std::make_error_code(std::errc::invalid_argument);
    }

    if (port_mask != 0 &&
        std::cmp_greater_equal(std::bit_width(port_mask) - 1, cell_flows.size())) {
        NVLOGE_FMT(
                aerial::oran::log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Port mask 0x{:x} highest bit {} exceeds {} {} eAxC flows for cell {} channel {}",
                port_mask,
                std::bit_width(port_mask) - 1,
                cell_flows.size(),
                wise_enum::to_string(cat),
                cell_index,
                wise_enum::to_string(channel));
        return std::make_error_code(std::errc::invalid_argument);
    }

    return {};
}

/// Iterate port mask bits and prepare C-plane packets for each antenna port
template <aerial::oran::CPlaneBuffer BufferType>
[[nodiscard]] tl::expected<std::uint16_t, std::error_code> prepare_packets_for_ports(
        const aerial::oran::OranCPlaneMsgInfo &msg_info,
        std::span<const aerial::oran::OranCPlaneSectionInfo> sections,
        std::vector<aerial::oran::OranFlow> &cell_flows,
        std::vector<aerial::oran::OranPeer> &cell_peers,
        std::span<BufferType> buffers,
        const std::size_t packets_per_port,
        const std::uint16_t mtu,
        [[maybe_unused]] const aerial::oran::FlowCategory cat,
        const aerial::oran::BfwSerializeContext &bfw) {
    std::uint16_t prepared = 0;
    std::uint64_t remaining_mask = msg_info.port_mask;
    while (remaining_mask != 0) {
        const auto ap_idx = static_cast<std::size_t>(std::countr_zero(remaining_mask));
        remaining_mask &= remaining_mask - 1;

        if (ap_idx >= cell_flows.size()) {
            NVLOGE_FMT(
                    aerial::oran::log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "Invalid antenna port index {} for category {}",
                    ap_idx,
                    wise_enum::to_string(cat));
            continue;
        }

        const auto msg_buffers = buffers.subspan(prepared, packets_per_port);
        const auto result = aerial::oran::prepare_cplane_message(
                msg_info, sections, cell_flows[ap_idx], cell_peers[ap_idx], msg_buffers, mtu, bfw);
        if (!result.has_value()) {
            return tl::unexpected(result.error());
        }
        prepared += *result;
    }
    return prepared;
}

/// Validate that eAxC count does not exceed port count for any antenna category.
/// A category with zero configured ports (ULPI-A unused) may have an empty eAxC list.
/// @throws std::invalid_argument if a category with a non-zero port count has empty eAxC IDs
///         or if the configured port count exceeds the eAxC count for that category.
void validate_eaxc_port_counts(
        const aerial::oran::CPlaneGeneratorCellConfig &cell, const std::size_t cell_index) {
    for (const auto &[cat, name] : wise_enum::range<aerial::oran::FlowCategory>) {
        const auto &eaxc = aerial::oran::get_eaxc_for_category(cell.eaxc, cat);
        const auto port_count = aerial::oran::num_ports(cell.port_mask_config, cat);
        if (eaxc.empty()) {
            if (port_count == 0) {
                continue;
            }
            throw std::invalid_argument(fmt::format(
                    "CPlaneGenerator: cell {} has empty eAxC IDs for {}", cell_index, name));
        }
        if (port_count > eaxc.size()) {
            throw std::invalid_argument(fmt::format(
                    "CPlaneGenerator: cell {} has {} antenna ports for {} but only {} eAxC IDs",
                    cell_index,
                    port_count,
                    name,
                    eaxc.size()));
        }
    }
}

/// Validate one installed cell: MTU, src/dst MAC, and eAxC/port-count.
/// @throws std::invalid_argument if the cell has invalid MTU or src/dst MAC, or
///         eAxC/port-count validation fails.
void validate_one_cell(const aerial::oran::CPlaneGeneratorCellConfig &cell, const std::size_t i) {
    if (cell.mtu == 0) {
        throw std::invalid_argument(fmt::format("CPlaneGenerator: cell {} has zero MTU", i));
    }
    static constexpr std::size_t MIN_UPLANE_PRB_BYTES = 12U * 2U * 2U;
    static constexpr std::size_t MIN_UPLANE_MTU_BYTES = ORAN_IQ_HDR_SZ + MIN_UPLANE_PRB_BYTES;
    if (cell.mtu < MIN_UPLANE_MTU_BYTES) {
        throw std::invalid_argument(fmt::format(
                "CPlaneGenerator: cell {} MTU {} is too small for U-plane payload "
                "(minimum {})",
                i,
                cell.mtu,
                MIN_UPLANE_MTU_BYTES));
    }

    rte_ether_addr tmp{};
    if (rte_ether_unformat_addr(cell.src_mac.c_str(), &tmp) != 0) {
        throw std::invalid_argument(fmt::format(
                "CPlaneGenerator: invalid src MAC for cell {}: {} ({})",
                i,
                cell.src_mac,
                rte_strerror(rte_errno)));
    }
    if (rte_ether_unformat_addr(cell.dst_mac.c_str(), &tmp) != 0) {
        throw std::invalid_argument(fmt::format(
                "CPlaneGenerator: invalid dst MAC for cell {}: {} ({})",
                i,
                cell.dst_mac,
                rte_strerror(rte_errno)));
    }

    validate_eaxc_port_counts(cell, i);
}

/// Validate all cells in the config.
/// @throws std::invalid_argument if cells is empty, a cell has invalid MTU or
///         src/dst MAC, or eAxC/port-count validation fails for any cell.
void validate_cell_configs(const aerial::oran::CPlaneGeneratorConfig &config) {
    if (config.cells.empty()) {
        throw std::invalid_argument("CPlaneGenerator: at least one cell required");
    }
    for (std::size_t i = 0; i < config.cells.size(); ++i) {
        const auto &cell = config.cells.at(i);

        if (!cell.installed) {
            continue;
        }

        validate_one_cell(cell, i);
    }
}

[[nodiscard]] bool same_flow_identity(
        const aerial::oran::CPlaneGeneratorCellConfig &current,
        const aerial::oran::CPlaneGeneratorCellConfig &next) {
    return current.src_mac == next.src_mac && current.dst_mac == next.dst_mac &&
           current.vlan_tci == next.vlan_tci && current.eaxc.ul == next.eaxc.ul &&
           current.eaxc.dl == next.eaxc.dl && current.eaxc.prach == next.eaxc.prach &&
           current.eaxc.srs == next.eaxc.srs && current.eaxc.ulpi == next.eaxc.ulpi;
}

[[nodiscard]] bool
same_dbt_bytes(const aerial::oran::BfwDbtConfig &current, const aerial::oran::BfwDbtConfig &next) {
    return current == next;
}

[[nodiscard]] bool
same_bfw_config(const aerial::oran::BfwConfig &current, const aerial::oran::BfwConfig &next) {
    return current == next;
}

/// Create flows and peers for one cell across all FlowCategories.
void create_cell_flows(
        const aerial::oran::CPlaneGeneratorCellConfig &cell,
        [[maybe_unused]] const std::size_t cell_idx,
        aerial::oran::CPlaneGenerator::ChannelFlowVec &flows,
        aerial::oran::CPlaneGenerator::ChannelPeerVec &peers) {
    rte_ether_addr src_mac{};
    rte_ether_addr dest_mac{};
    rte_ether_unformat_addr(cell.src_mac.c_str(), &src_mac);
    rte_ether_unformat_addr(cell.dst_mac.c_str(), &dest_mac);

    for (const auto &[cat, name] : wise_enum::range<aerial::oran::FlowCategory>) {
        const auto idx = static_cast<std::size_t>(cat);
        const auto &eaxc_ids = aerial::oran::get_eaxc_for_category(cell.eaxc, cat);

        auto &cat_flows = flows.at(idx);
        auto &cat_peers = peers.at(idx);
        cat_flows.reserve(eaxc_ids.size());
        cat_peers.reserve(eaxc_ids.size());

        for (std::size_t port_idx = 0; port_idx < eaxc_ids.size(); ++port_idx) {
            auto header = aerial::oran::create_packet_header_template(
                    src_mac, dest_mac, cell.vlan_tci, eaxc_ids[port_idx].get());
            cat_flows.emplace_back(header, static_cast<std::uint8_t>(port_idx));
            cat_peers.emplace_back();
        }

        NVLOGD_FMT(
                aerial::oran::log_tag::CPLANE,
                "Cell {} category {}: created {} flows (dst={})",
                cell_idx,
                name,
                eaxc_ids.size(),
                cell.dst_mac);
    }
}

/// Estimate message/section capacity and pre-allocate slot data.
void reserve_slot_data(
        const aerial::oran::CPlaneGeneratorConfig &config,
        aerial::oran::CPlaneSlotData &slot_data) {
    if (config.max_dynamic_bfw_groups_per_slot > aerial::oran::MAX_DYNAMIC_BFW_SOURCES_PER_SLOT) {
        throw std::invalid_argument(fmt::format(
                "CPlaneGenerator: max_dynamic_bfw_groups_per_slot {} exceeds {}",
                config.max_dynamic_bfw_groups_per_slot,
                aerial::oran::MAX_DYNAMIC_BFW_SOURCES_PER_SLOT));
    }

    // Modulation compression splits PDSCH chunks by DMRS symbol presence.
    // Typical DMRS patterns (e.g., symbols 2,7,11) produce ~4 sub-chunks per input chunk.
    static constexpr std::size_t PDSCH_DMRS_SYMBOL_SPLIT_FACTOR = 4;
    const std::size_t estimated_pdsch_chunks = aerial::oran::MAX_PDSCH_PDUS_PER_SLOT *
                                               aerial::oran::MAX_RANGES_PER_RA_TYPE0 *
                                               PDSCH_DMRS_SYMBOL_SPLIT_FACTOR;

    const auto max_ap = std::ranges::max(
            config.cells, {}, [](const auto &c) { return c.port_mask_config.max_ports(); });
    const auto max_bw_cell =
            std::ranges::max(config.cells, {}, [](const auto &c) { return c.bandwidth_prbs; });
    const auto max_dynamic_bfw_groups = config.max_dynamic_bfw_groups_per_slot != 0
                                                ? config.max_dynamic_bfw_groups_per_slot
                                                : aerial::oran::MAX_DYNAMIC_BFW_SOURCES_PER_SLOT;
    const aerial::oran::CPlaneSlotData::BfwReserveParams bfw_params{
            .max_ports = max_ap.port_mask_config.max_ports(),
            .bandwidth_prbs = max_bw_cell.bandwidth_prbs,
            .max_dynamic_bfw_groups = max_dynamic_bfw_groups,
    };

    slot_data.reserve(
            aerial::oran::MAX_ORAN_CPLANE_MSGS_PER_SLOT,
            aerial::oran::MAX_ORAN_CPLANE_SECTIONS_PER_SLOT,
            estimated_pdsch_chunks,
            bfw_params);

    NVLOGD_FMT(
            aerial::oran::log_tag::CPLANE,
            "CPlaneGenerator initialized: {} cells, reserved {} message slots, {} sections, "
            "{} pdsch chunks",
            config.cells.size(),
            aerial::oran::MAX_ORAN_CPLANE_MSGS_PER_SLOT,
            aerial::oran::MAX_ORAN_CPLANE_SECTIONS_PER_SLOT,
            estimated_pdsch_chunks);
}

/// Build UplaneConversionParams from generator cell config
[[nodiscard]] UplaneConversionParams
build_uplane_conversion_params(const aerial::oran::CPlaneGeneratorCellConfig &cell) {
    static constexpr std::size_t SUBCARRIERS_PER_PRB = 12;
    static constexpr std::size_t IQ_COMPONENTS = 2;
    static constexpr std::size_t BYTES_PER_SAMPLE_16BIT = 2;
    static constexpr std::size_t PRB_SIZE_16BIT_UNCOMPRESSED =
            SUBCARRIERS_PER_PRB * IQ_COMPONENTS * BYTES_PER_SAMPLE_16BIT;
    static constexpr std::size_t UPLANE_IQ_HDR_BYTES = ORAN_IQ_HDR_SZ;

    UplaneConversionParams params{};
    params.prb_size_upl = PRB_SIZE_16BIT_UNCOMPRESSED;
    params.prbs_per_pkt_upl = (cell.mtu - UPLANE_IQ_HDR_BYTES) / PRB_SIZE_16BIT_UNCOMPRESSED;
    params.oran_hdr_size = UPLANE_IQ_HDR_BYTES;
    params.mtu = cell.mtu;
    params.bandwidth_prbs = cell.bandwidth_prbs;
    params.comm_via_cpu = true;

    params.num_ports = static_cast<std::uint16_t>(cell.eaxc.dl.size());
    params.total_num_flows = params.num_ports;
    for (std::uint16_t i = 0; i < params.num_ports; ++i) {
        params.dl_eaxcid_list.at(i) = cell.eaxc.dl.at(i).get();
        params.dl_flow_index_map.at(i) = i;
    }

    // Timing: zeroed here; caller overrides with real PTP/slot timing.
    params.cell_start_time_ns = 0;
    params.symbol_duration_ns = cell.numerology.symbol_duration_ns;
    params.qp_clock_id = 0;
    params.ts = {};

    return params;
}

} // namespace

namespace aerial::oran {

CPlaneGenerator::CPlaneGenerator(CPlaneGeneratorConfig config) : config_(std::move(config)) {
    if (config_.max_concurrent_transactions == 0) {
        throw std::invalid_argument(
                "CPlaneGenerator: max_concurrent_transactions must be non-zero");
    }
    validate_cell_configs(config_);

    const auto num_cells = config_.cells.size();
    flows_.resize(num_cells);
    peers_.resize(num_cells);
    std::vector<BfwConfig> bfw_configs;
    bfw_configs.reserve(num_cells);
    for (std::size_t i = 0; i < num_cells; ++i) {
        bfw_configs.push_back(config_.cells[i].bfw_config);
        if (!config_.cells[i].installed) {
            continue;
        }
        create_cell_flows(config_.cells[i], i, flows_[i], peers_[i]);
    }

    bfw_store_.register_cells(bfw_configs);

    for (std::size_t cell_index = 0; cell_index < num_cells; ++cell_index) {
        if (!config_.cells[cell_index].installed) {
            continue;
        }
        if (const auto ec = bfw_store_.store_dbt_config(
                    cell_index, config_.cells[cell_index].bfw_dbt_config)) {
            throw std::invalid_argument(fmt::format(
                    "CPlaneGenerator: DBT config load failed for cell {}: {}",
                    cell_index,
                    ec.message()));
        }
    }

    transactions_.resize(config_.max_concurrent_transactions);
    for (auto &tx : transactions_) {
        reserve_slot_data(config_, tx.slot_data);
    }
}

const TddSymbolPattern &CPlaneGenerator::tdd_pattern(const std::size_t cell_index) const noexcept {
    if (cell_index >= config_.cells.size()) {
        static const TddSymbolPattern k_empty{};
        return k_empty;
    }
    return config_.cells[cell_index].tdd_pattern;
}

void CPlaneGenerator::replace_cell(const std::size_t cell_index, CPlaneGeneratorCellConfig cell) {
    if (cell_index >= config_.cells.size()) {
        throw std::invalid_argument(fmt::format(
                "CPlaneGenerator::replace_cell: cell_index {} >= {}",
                cell_index,
                config_.cells.size()));
    }
    cell.installed = true;
    validate_one_cell(cell, cell_index);

    const auto &current = config_.cells[cell_index];
    // An uninstalled cell never built flows or loaded its DBT, so nothing is reusable.
    const bool had_dbt{current.installed && !current.bfw_dbt_config.pdus.empty()};
    const bool has_dbt{!cell.bfw_dbt_config.pdus.empty()};
    const bool flows_unchanged{current.installed && same_flow_identity(current, cell)};
    const bool dbt_unchanged{
            current.installed && same_dbt_bytes(current.bfw_dbt_config, cell.bfw_dbt_config)};
    const bool bfw_unchanged{same_bfw_config(current.bfw_config, cell.bfw_config)};
    const bool reload_dbt{!dbt_unchanged && (has_dbt || had_dbt)};

    ChannelFlowVec new_flows{};
    ChannelPeerVec new_peers{};
    if (!flows_unchanged) {
        create_cell_flows(cell, cell_index, new_flows, new_peers);
    }

    std::optional<aerial::oran::BfwStore::CellBfwData> staged_dbt;
    if (reload_dbt) {
        auto staged = bfw_store_.make_cell_state(cell_index, cell.bfw_config, cell.bfw_dbt_config);
        if (!staged.has_value()) {
            throw std::invalid_argument(fmt::format(
                    "CPlaneGenerator::replace_cell: DBT config load failed for cell {}: {}",
                    cell_index,
                    staged.error().message()));
        }
        staged_dbt = std::move(staged.value());
    }

    // Commit order: BFW store first (the only step after staging that can
    // still report an error), then flows/peers, then the cell config. A
    // failure therefore leaves every published structure on the previous cell.
    if (staged_dbt.has_value()) {
        if (const auto ec = bfw_store_.commit_cell_state(cell_index, std::move(*staged_dbt))) {
            throw std::invalid_argument(fmt::format(
                    "CPlaneGenerator::replace_cell: DBT commit failed for cell {}: {}",
                    cell_index,
                    ec.message()));
        }
    } else if (!bfw_unchanged) {
        if (const auto ec = bfw_store_.update_cell_config(cell_index, cell.bfw_config)) {
            throw std::invalid_argument(fmt::format(
                    "CPlaneGenerator::replace_cell: BFW config update failed for cell {}: {}",
                    cell_index,
                    ec.message()));
        }
    }
    if (!flows_unchanged) {
        flows_[cell_index] = std::move(new_flows);
        peers_[cell_index] = std::move(new_peers);
    }
    config_.cells[cell_index] = std::move(cell);
}

void CPlaneGenerator::update_port_mask_configs(const std::vector<PortMaskConfig> &configs) {
    if (configs.size() != config_.cells.size()) {
        throw std::invalid_argument(fmt::format(
                "update_port_mask_configs: expected {} configs, got {}",
                config_.cells.size(),
                configs.size()));
    }

    for (std::size_t i = 0; i < configs.size(); ++i) {
        config_.cells[i].port_mask_config = configs[i];
        validate_eaxc_port_counts(config_.cells[i], i);
    }

    for (auto &tx : transactions_) {
        reserve_slot_data(config_, tx.slot_data);
    }
}

tl::expected<CPlaneGenerator::TransactionState *, std::error_code>
CPlaneGenerator::transaction(const CPlaneTransactionId tx_id) noexcept {
    if (tx_id.get() >= transactions_.size()) {
        return tl::unexpected(make_error_code(OranErrc::InvalidTransactionId));
    }
    return &transactions_[tx_id.get()];
}

tl::expected<const CPlaneGenerator::TransactionState *, std::error_code>
CPlaneGenerator::transaction(const CPlaneTransactionId tx_id) const noexcept {
    if (tx_id.get() >= transactions_.size()) {
        return tl::unexpected(make_error_code(OranErrc::InvalidTransactionId));
    }
    return &transactions_[tx_id.get()];
}

void CPlaneGenerator::reset_bfw_sent_flags(const std::size_t cell_index) {
    if (const auto ec = bfw_store_.reset_sent_flags(cell_index)) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "reset_bfw_sent_flags failed for cell {}: {}",
                cell_index,
                ec.message());
    }
}

tl::expected<std::size_t, std::error_code>
CPlaneGenerator::beam_count(const std::size_t cell_index) const noexcept {
    return bfw_store_.beam_count(cell_index);
}

tl::expected<bool, std::error_code>
CPlaneGenerator::has_sent_flags(const std::size_t cell_index) const noexcept {
    return bfw_store_.has_sent_flags(cell_index);
}

tl::expected<CPlanePacketCount, std::error_code> CPlaneGenerator::prepare_ul(
        const CPlaneTransactionId tx_id,
        const CPlaneUlRequestView request,
        const std::size_t cell_index,
        const OranTxWindows &tx_windows,
        const RuConfig &ru_config,
        const BfwSlotParams &bfw) {

    const auto tx_result = transaction(tx_id);
    if (!tx_result) {
        return tl::unexpected(tx_result.error());
    }
    auto &tx = **tx_result;
    auto &slot_data = tx.slot_data;
    const auto invalidate_tx = [&slot_data, &tx]() noexcept {
        slot_data.clear();
        tx.direction = TransactionDirection::None;
        tx.prepared = false;
        tx.bandwidth_prbs = 0;
    };

    if (cell_index >= config_.cells.size()) {
        invalidate_tx();
        return tl::unexpected(std::make_error_code(std::errc::invalid_argument));
    }

    if (!config_.cells[cell_index].installed) [[unlikely]] {
        invalidate_tx();
        return tl::unexpected(make_error_code(OranErrc::InvalidCellId));
    }

    const auto &cell = config_.cells.at(cell_index);
    tx.bandwidth_prbs = cell.bandwidth_prbs;
    slot_data.bfw.dynamic_bfw_enabled = (cell.port_mask_config.mimo_mode == MimoMode::MassiveMimo);

    if (request.ul_tti.num_pdus == 0) {
        slot_data.clear();
        tx.cell_index = cell_index;
        tx.direction = TransactionDirection::Uplink;
        tx.prepared = true;
        return CPlanePacketCount{};
    }

    const auto slot_dynamic_beam_id_start = bfw.slot_dynamic_beam_id_start != 0
                                                    ? bfw.slot_dynamic_beam_id_start
                                                    : cell.bfw_config.dynamic_beam_id_start;

    const OranCPlaneConfig ul_config{
            .bandwidth_prbs = cell.bandwidth_prbs,
            .ru_config =
                    {.section_mode = ru_config.section_mode,
                     .dl_compression_method = CompressionMethod::None,
                     .section = ru_config.section},
            .numerology = cell.numerology,
            .tx_windows = tx_windows,
            .direction = DIRECTION_UPLINK,
            .port_mask_config = cell.port_mask_config,
            .pmi_config = &cell.pmi_config,
            .bfw =
                    BfwRuntimeConfig{
                            .config = cell.bfw_config,
                            .store = &bfw_store_,
                            .cell_index = cell_index,
                    },
            .bfw_slot =
                    BfwSlotParams{
                            .completion_records = bfw.completion_records,
                            .slot_dynamic_beam_id_start = slot_dynamic_beam_id_start,
                            .chaining_enabled = bfw.chaining_enabled,
                    },
            .ulpi = &cell.ulpi,
            .sfn_override = request.sfn_override,
            .enable_srs = cell.enable_srs,
    };

    const auto dyn_beam_id = init_dynamic_beam_counter(*ul_config.bfw, slot_dynamic_beam_id_start);
    if (!dyn_beam_id) {
        invalidate_tx();
        return tl::unexpected(dyn_beam_id.error());
    }

    slot_data.bfw.dyn_beam_id = *dyn_beam_id;
    slot_data.bfw.slot_dynamic_beam_id_start = *dyn_beam_id;
    slot_data.bfw.chaining_enabled = bfw.chaining_enabled;

    const std::error_code result = convert_ul_tti_request_to_cplane(
            request.ul_tti, request.body_len, ul_config, cell.prach_config, slot_data);

    if (result) {
        NVLOGW_FMT(
                log_tag::CPLANE,
                "Failed to convert FAPI UL to C-Plane for cell {}: {}",
                cell_index,
                get_error_name(result));
        invalidate_tx();
        return tl::unexpected(result);
    }

    if (slot_data.msg_infos.empty()) {
        tx.cell_index = cell_index;
        tx.direction = TransactionDirection::Uplink;
        tx.prepared = true;
        return CPlanePacketCount{};
    }

    const auto count_result = count_cplane_packets(slot_data, cell.mtu);
    if (!count_result.has_value()) {
        invalidate_tx();
        return tl::unexpected(count_result.error());
    }

    log_cplane_prepare_debug_shape("UL", cell_index, slot_data, *count_result);

    tx.cell_index = cell_index;
    tx.direction = TransactionDirection::Uplink;
    tx.prepared = true;
    return *count_result;
}

tl::expected<CPlanePacketCount, std::error_code> CPlaneGenerator::prepare_dl(
        const CPlaneTransactionId tx_id,
        const CPlaneDlRequestView request,
        const std::size_t cell_index,
        const OranTxWindows &tx_windows,
        const RuConfig &ru_config,
        const BfwSlotParams &bfw) {

    const auto tx_result = transaction(tx_id);
    if (!tx_result) {
        return tl::unexpected(tx_result.error());
    }
    auto &tx = **tx_result;
    auto &slot_data = tx.slot_data;
    const auto invalidate_tx = [&slot_data, &tx]() noexcept {
        slot_data.clear();
        tx.direction = TransactionDirection::None;
        tx.prepared = false;
        tx.bandwidth_prbs = 0;
    };

    if (cell_index >= config_.cells.size()) {
        invalidate_tx();
        return tl::unexpected(std::make_error_code(std::errc::invalid_argument));
    }

    if (!config_.cells[cell_index].installed) [[unlikely]] {
        invalidate_tx();
        return tl::unexpected(make_error_code(OranErrc::InvalidCellId));
    }

    const auto &cell = config_.cells.at(cell_index);
    slot_data.bfw.dynamic_bfw_enabled = (cell.port_mask_config.mimo_mode == MimoMode::MassiveMimo);

    if (request.dl_tti.num_pdus == 0 && request.ul_dci.num_pdus == 0) {
        slot_data.clear();
        tx.cell_index = cell_index;
        tx.direction = TransactionDirection::Downlink;
        tx.prepared = true;
        return CPlanePacketCount{};
    }

    const auto slot_dynamic_beam_id_start = bfw.slot_dynamic_beam_id_start != 0
                                                    ? bfw.slot_dynamic_beam_id_start
                                                    : cell.bfw_config.dynamic_beam_id_start;

    const OranCPlaneConfig dl_config{
            .bandwidth_prbs = cell.bandwidth_prbs,
            .ru_config = ru_config,
            .numerology = cell.numerology,
            .tx_windows = tx_windows,
            .direction = DIRECTION_DOWNLINK,
            .port_mask_config = cell.port_mask_config,
            .pmi_config = &cell.pmi_config,
            .bfw =
                    BfwRuntimeConfig{
                            .config = cell.bfw_config,
                            .store = &bfw_store_,
                            .cell_index = cell_index,
                    },
            .bfw_slot =
                    BfwSlotParams{
                            .completion_records = bfw.completion_records,
                            .slot_dynamic_beam_id_start = slot_dynamic_beam_id_start,
                            .chaining_enabled = bfw.chaining_enabled,
                    },
            .sfn_override = std::nullopt,
    };

    const auto dl_dyn_beam_id =
            init_dynamic_beam_counter(*dl_config.bfw, slot_dynamic_beam_id_start);
    if (!dl_dyn_beam_id) {
        invalidate_tx();
        return tl::unexpected(dl_dyn_beam_id.error());
    }

    slot_data.bfw.dyn_beam_id = *dl_dyn_beam_id;
    slot_data.bfw.slot_dynamic_beam_id_start = *dl_dyn_beam_id;
    slot_data.bfw.chaining_enabled = bfw.chaining_enabled;

    const std::error_code result = convert_dl_tti_request_to_cplane(
            request.dl_tti,
            request.dl_body_len,
            request.ul_dci,
            request.ul_dci_body_len,
            dl_config,
            cell.ssb_case,
            cell.ssb_subcarrier_spacing,
            cell.ssb_l_max,
            slot_data);

    if (result) {
        NVLOGW_FMT(
                log_tag::CPLANE,
                "Failed to convert FAPI DL to C-Plane for cell {}: {}",
                cell_index,
                get_error_name(result));
        invalidate_tx();
        return tl::unexpected(result);
    }

    if (slot_data.msg_infos.empty()) {
        tx.cell_index = cell_index;
        tx.direction = TransactionDirection::Downlink;
        tx.prepared = true;
        return CPlanePacketCount{};
    }

    const auto count_result = count_cplane_packets(slot_data, cell.mtu);
    if (!count_result.has_value()) {
        invalidate_tx();
        return tl::unexpected(count_result.error());
    }

    log_cplane_prepare_debug_shape("DL", cell_index, slot_data, *count_result);

    tx.cell_index = cell_index;
    tx.direction = TransactionDirection::Downlink;
    tx.prepared = true;
    return *count_result;
}

namespace {

/// Serialize C-plane sections from slot data into caller-provided buffers.
template <CPlaneBuffer BufferType>
[[nodiscard]] tl::expected<std::size_t, std::error_code> generate_packets_from_slot_data(
        std::span<BufferType> buffers,
        CPlaneSlotData &slot_data,
        CPlaneGenerator::ChannelFlowVec &cell_flows,
        CPlaneGenerator::ChannelPeerVec &cell_peers,
        const std::uint16_t mtu,
        const std::size_t cell_index) {

    if (slot_data.msg_infos.empty()) {
        return std::size_t{0};
    }

    std::uint16_t packets_prepared = 0;
    for (auto &cplane_info : slot_data.msg_infos) {
        auto sections = slot_data.get_sections(cplane_info);
        const auto packets_per_port_result = count_cplane_packets(
                cplane_info,
                sections,
                mtu,
                slot_data.bfw.chaining_enabled,
                slot_data.bfw.dynamic_source_descriptors);
        if (!packets_per_port_result.has_value()) {
            return tl::unexpected(packets_per_port_result.error());
        }
        const std::size_t packets_per_port = packets_per_port_result->num_packets;

        const auto cat = to_flow_category(cplane_info.channel_type);
        const auto cat_idx = static_cast<std::size_t>(cat);
        auto &flows = cell_flows.at(cat_idx);
        auto &peers = cell_peers.at(cat_idx);

        if (const auto err = validate_message_flows(
                    flows,
                    cplane_info.port_mask,
                    cell_index,
                    cat,
                    cplane_info.channel_type,
                    slot_data.msg_infos.size());
            err) {
            return tl::unexpected(err);
        }

        const auto active_ports = static_cast<std::size_t>(std::popcount(cplane_info.port_mask));
        if (packets_prepared + packets_per_port * active_ports > buffers.size()) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "Packet count overflow: need {} more, only {} available",
                    packets_per_port * active_ports,
                    buffers.size() - packets_prepared);
            return tl::unexpected(make_error_code(OranErrc::InsufficientBuffers));
        }

        const auto port_buffers =
                buffers.subspan(packets_prepared, packets_per_port * active_ports);
        const BfwSerializeContext bfw_ctx{
                .sources = std::span{slot_data.bfw.dynamic_source_descriptors},
                .chaining_enabled = slot_data.bfw.chaining_enabled,
        };
        const auto port_result = prepare_packets_for_ports<BufferType>(
                cplane_info,
                sections,
                flows,
                peers,
                port_buffers,
                packets_per_port,
                mtu,
                cat,
                bfw_ctx);
        if (!port_result.has_value()) {
            return tl::unexpected(port_result.error());
        }
        packets_prepared += *port_result;
    }

    return static_cast<std::size_t>(packets_prepared);
}

} // namespace

template <CPlaneBuffer BufferType>
tl::expected<std::size_t, std::error_code> CPlaneGenerator::generate_ul_packets(
        const CPlaneTransactionId tx_id, std::span<BufferType> buffers) {
    const auto tx_result = transaction(tx_id);
    if (!tx_result) {
        return tl::unexpected(tx_result.error());
    }
    auto &tx = **tx_result;
    if (!tx.prepared) {
        return tl::unexpected(make_error_code(OranErrc::TransactionNotPrepared));
    }
    if (tx.direction != TransactionDirection::Uplink) {
        return tl::unexpected(make_error_code(OranErrc::TransactionDirectionMismatch));
    }
    return generate_packets_from_slot_data(
            buffers,
            tx.slot_data,
            flows_[tx.cell_index],
            peers_[tx.cell_index],
            config_.cells.at(tx.cell_index).mtu,
            tx.cell_index);
}

template <CPlaneBuffer BufferType>
tl::expected<std::size_t, std::error_code> CPlaneGenerator::generate_dl_packets(
        const CPlaneTransactionId tx_id, std::span<BufferType> buffers) {
    const auto tx_result = transaction(tx_id);
    if (!tx_result) {
        return tl::unexpected(tx_result.error());
    }
    auto &tx = **tx_result;
    if (!tx.prepared) {
        return tl::unexpected(make_error_code(OranErrc::TransactionNotPrepared));
    }
    if (tx.direction != TransactionDirection::Downlink) {
        return tl::unexpected(make_error_code(OranErrc::TransactionDirectionMismatch));
    }
    return generate_packets_from_slot_data(
            buffers,
            tx.slot_data,
            flows_[tx.cell_index],
            peers_[tx.cell_index],
            config_.cells.at(tx.cell_index).mtu,
            tx.cell_index);
}

tl::expected<std::span<const ModCompUplaneConfigEntry>, std::error_code>
CPlaneGenerator::convert_dl_cplane_to_uplane(
        const CPlaneTransactionId tx_id,
        const UplaneConversionParams &params,
        PartialUplaneSlotInfo &out) {
    const auto tx_result = transaction(tx_id);
    if (!tx_result) {
        return tl::unexpected(tx_result.error());
    }
    auto &tx = **tx_result;
    if (!tx.prepared) {
        return tl::unexpected(make_error_code(OranErrc::TransactionNotPrepared));
    }
    if (tx.direction != TransactionDirection::Downlink) {
        return tl::unexpected(make_error_code(OranErrc::TransactionDirectionMismatch));
    }
    return fill_partial_uplane_from_cplane(tx.slot_data, params, out);
}

tl::expected<UplaneConversionParams, std::error_code>
CPlaneGenerator::make_uplane_conversion_params(const std::size_t cell_index) const {
    if (cell_index >= config_.cells.size()) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "cell_index {} >= cell count {}",
                cell_index,
                config_.cells.size());
        return tl::unexpected(make_error_code(OranErrc::InvalidCellId));
    }
    return build_uplane_conversion_params(config_.cells[cell_index]);
}

UlOrderPrbSummary summarize_ul_order_prbs(
        const CPlaneSlotData &slot_data, const std::uint16_t bandwidth_prbs) noexcept {
    UlOrderPrbSummary summary{};
    for (const auto &msg : slot_data.msg_infos) {
        std::span<std::uint32_t> per_sym;
        switch (msg.channel_type) {
        case ChannelType::Pusch:
            per_sym = summary.pusch_prbs_per_sym;
            break;
        case ChannelType::Pucch:
            per_sym = summary.pucch_prbs_per_sym;
            break;
        // A new ChannelType must be named here.
        case ChannelType::Srs:
        case ChannelType::Prach:
        case ChannelType::Pdsch:
        case ChannelType::PdschDmrs:
        case ChannelType::CsiRs:
        case ChannelType::Ssb:
        case ChannelType::Pdcch:
        case ChannelType::PuschUlpi:
            continue;
        }

        const auto nports = static_cast<std::uint32_t>(std::popcount(msg.port_mask));
        if (nports == 0U) {
            continue;
        }

        // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
        const auto start_sym = static_cast<std::uint32_t>(
                msg.section_common_hdr.sect_1_common_hdr.radioAppHdr.startSymbolId.get());
        // NOLINTEND(cppcoreguidelines-pro-type-union-access)

        const auto begin = static_cast<std::size_t>(msg.section_pool_offset);
        if (begin > slot_data.sections.size()) {
            continue;
        }
        const auto end = std::min(
                slot_data.sections.size(), begin + static_cast<std::size_t>(msg.num_sections));
        for (auto index = begin; index < end; ++index) {
            const auto &section = slot_data.sections[index];
            // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
            const auto num_prbc = section.sect_1.numPrbc.get();
            const auto num_symbol = static_cast<std::uint32_t>(section.sect_1.numSymbol.get());
            // NOLINTEND(cppcoreguidelines-pro-type-union-access)
            const auto prbs =
                    (num_prbc == 0U) ? static_cast<std::uint32_t>(bandwidth_prbs) : num_prbc;
            const auto contrib = prbs * nports;
            const auto sym_end = std::min(
                    start_sym + num_symbol, static_cast<std::uint32_t>(MAX_SYMBOLS_PER_SLOT));
            for (auto sym = start_sym; sym < sym_end; ++sym) {
                per_sym[sym] += contrib;
            }
        }
    }
    return summary;
}

tl::expected<UlOrderPrbSummary, std::error_code>
CPlaneGenerator::summarize_ul_order_prbs(const CPlaneTransactionId tx_id) const noexcept {
    const auto tx_result = transaction(tx_id);
    if (!tx_result) {
        return tl::unexpected(tx_result.error());
    }
    const auto &tx = **tx_result;
    if (!tx.prepared) {
        return tl::unexpected(make_error_code(OranErrc::TransactionNotPrepared));
    }
    if (tx.direction != TransactionDirection::Uplink) {
        return tl::unexpected(make_error_code(OranErrc::TransactionDirectionMismatch));
    }
    return aerial::oran::summarize_ul_order_prbs(tx.slot_data, tx.bandwidth_prbs);
}

// NOLINTNEXTLINE(cppcoreguidelines-macro-usage)
#define INSTANTIATE_GENERATE_PACKETS(BufferType)                                                   \
    template tl::expected<std::size_t, std::error_code>                                            \
    CPlaneGenerator::generate_ul_packets<BufferType>(                                              \
            CPlaneTransactionId tx_id, std::span<BufferType> buffers);                             \
    template tl::expected<std::size_t, std::error_code>                                            \
    CPlaneGenerator::generate_dl_packets<BufferType>(                                              \
            CPlaneTransactionId tx_id, std::span<BufferType> buffers);

INSTANTIATE_GENERATE_PACKETS(VecBuf)
INSTANTIATE_GENERATE_PACKETS(MBuf)

#undef INSTANTIATE_GENERATE_PACKETS

} // namespace aerial::oran
