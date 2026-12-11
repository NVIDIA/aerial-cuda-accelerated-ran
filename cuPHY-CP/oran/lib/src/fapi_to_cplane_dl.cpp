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
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <system_error>
#include <vector>

#include <aerial-fh-driver/oran.hpp>
#include <scf_5g_fapi.h>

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
#include "oran/pdcch_utils.hpp"
#include "oran/pmi_beam_utils.hpp"
#include "oran/prach_utils.hpp"
#include "oran/ssb_utils.hpp"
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

/// PDU header size (pdu_type + pdu_size, each uint16)
constexpr std::size_t PDU_HEADER_SIZE = sizeof(std::uint16_t) * 2;

/// Read a uint16_t from a potentially unaligned address (e.g. __packed__ struct fields).
[[nodiscard]] std::uint16_t read_packed_u16(const void *ptr) noexcept {
    std::uint16_t val{};
    std::memcpy(&val, ptr, sizeof(val));
    return val;
}

/**
 * Extract beam IDs from a DL TX beamforming struct into a beam mapping.
 *
 * Returns an empty BeamMapping when beamforming is disabled or the struct has no BF interfaces.
 * Otherwise walks pm_idx_and_beam_idx with stride (1 + dig_bf_interfaces),
 * skipping the PMI entry at the start of each PRG.
 *
 * @param[in] bf TX beamforming struct (flexible array must be backed by valid memory)
 * @param[in] bf_enabled Whether beamforming is enabled at the cell/config level
 * @param[in] port_mask Active antenna port bitmask
 * @param[in] num_antenna_ports System antenna port count
 * @param[in] channel Channel type for resolution path selection
 * @return Per-port beam mapping (empty if BF disabled or no interfaces or num_antenna_ports is 0)
 */
[[nodiscard]] BeamMapping extract_dl_beam_mapping(
        const scf_fapi_tx_precoding_beamforming_t &bf,
        const bool bf_enabled,
        const std::uint64_t port_mask,
        const std::uint16_t num_antenna_ports,
        const ChannelType channel) {
    if (!bf_enabled || bf.dig_bf_interfaces == 0 || num_antenna_ports == 0) {
        return BeamMapping{};
    }
    const auto stride = static_cast<std::size_t>(1U + bf.dig_bf_interfaces);
    std::array<std::uint16_t, MAX_BEAM_MAPPING_PORTS> beams{};
    std::size_t beam_count = 0;
    for (std::uint16_t prg = 0; prg < bf.num_prgs && beam_count < MAX_BEAM_MAPPING_PORTS; ++prg) {
        const auto base_idx = static_cast<std::size_t>(prg) * stride + 1;
        for (std::uint8_t j = 0; j < bf.dig_bf_interfaces && beam_count < MAX_BEAM_MAPPING_PORTS;
             ++j) {
            // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-array-to-pointer-decay,hicpp-no-array-decay,cppcoreguidelines-pro-bounds-constant-array-index)
            beams[beam_count++] = read_packed_u16(&bf.pm_idx_and_beam_idx[base_idx + j]);
        }
    }
    return resolve_beam_mapping(
            std::span{beams.data(), beam_count}, port_mask, num_antenna_ports, channel);
}

/// All CSI-RS overlaps for a single PDSCH chunk
struct ChunkOverlaps final {
    std::array<CsiRsOverlap, MAX_OVERLAPS_PER_CHUNK> overlaps{};
    std::size_t count{};

    [[nodiscard]] bool has_any() const { return count > 0; }
};

[[nodiscard]] constexpr QamOrder ssb_region_qam(const SsbSignalRegion signal) noexcept {
    return signal == SsbSignalRegion::PbchDmrsData ? QamOrder::Qpsk : QamOrder::Bpsk;
}

[[nodiscard]] constexpr float
ssb_region_beta(const SsbSignalRegion signal, const float beta_pss) noexcept {
    return signal == SsbSignalRegion::Pss ? beta_pss : 1.0F;
}

struct BaseSsbChunkParams final {
    std::uint64_t port_mask{};
    BeamMapping beam_mapping{};
    std::uint16_t normalized_ssb_f0{};
    std::uint16_t non_modcomp_num_prbs{};
    std::uint16_t static_prg_size{};
    std::uint16_t static_num_prgs{};
    std::uint8_t start_symbol{};
};

[[nodiscard]] PrbChunk make_base_ssb_chunk(const BaseSsbChunkParams &params) noexcept {
    static constexpr std::uint16_t SSB_SUBCARRIERS_PER_PRB = 12;
    static constexpr std::uint8_t SSB_SYMBOL_COUNT = 4;

    PrbChunk chunk{};
    chunk.port_mask = params.port_mask;
    chunk.beam_mapping = params.beam_mapping;
    chunk.rb_start = static_cast<std::uint16_t>(params.normalized_ssb_f0 / SSB_SUBCARRIERS_PER_PRB);
    chunk.rb_size = params.non_modcomp_num_prbs;
    chunk.re_mask = RE_MASK_ALL_RES;
    chunk.bfw.static_prg_size = params.static_prg_size;
    chunk.bfw.static_num_prgs = params.static_num_prgs;
    chunk.start_symbol_index = params.start_symbol;
    chunk.num_of_symbols = SSB_SYMBOL_COUNT;
    chunk.channel_type = ChannelType::Ssb;

    chunk.prach_freq_offset = 0;
    chunk.pdsch_csi_mux_id = 0;
    chunk.freq_density = CsiRsFreqDensity::One;
    chunk.prach_filter_index = 0;
    chunk.qam_order = QamOrder::Qpsk;
    chunk.beta = 1.0F;
    chunk.dmrs_sym_bitmap = 0;
    chunk.dmrs_config = DmrsModcompConfig::None;

    return chunk;
}

[[nodiscard]] std::error_code append_ssb_modcomp_chunks(
        const PrbChunk &base_chunk,
        const std::uint16_t normalized_ssb_f0,
        const float beta_pss,
        std::vector<PrbChunk> &chunks) {
    std::array<SsbModcompPrbSlice, MAX_SSB_MODCOMP_PRB_SLICES> slices{};
    const auto slice_count = get_ssb_modcomp_prb_slices(normalized_ssb_f0, slices);
    for (const auto &slice : std::span{slices}.first(slice_count)) {
        auto chunk = base_chunk;
        chunk.start_symbol_index =
                static_cast<std::uint8_t>(base_chunk.start_symbol_index + slice.symbol_offset);
        chunk.rb_start = slice.rb_start;
        chunk.rb_size = slice.rb_size;
        chunk.re_mask = slice.re_mask;
        chunk.num_of_symbols = 1;
        chunk.qam_order = ssb_region_qam(slice.signal);
        chunk.beta = ssb_region_beta(slice.signal, beta_pss);
        if (const auto ec = ensure_vector_capacity(chunks, "chunks")) {
            return ec;
        }
        chunks.push_back(chunk);
    }
    return {};
}

/// Result of overlap detection
struct OverlapResult final {
    ChunkOverlaps overlaps{};
    std::error_code error;
};

/// Overlap region for a single symbol (multiple CSI-RS merged)
struct SymbolOverlap final {
    std::uint16_t rb_start{};
    std::uint16_t rb_end{}; //!< Exclusive
    std::uint16_t combined_re_mask{};
    std::size_t csirs_idx{};         //!< Representative CSI-RS for pairing
    CsiRsFreqDensity freq_density{}; //!< Frequency density (for alternate PRB handling)
    std::uint64_t csirs_port_mask{}; //!< CSI-RS port mask (OR'd with PDSCH for mux)
};

/// Create symbol mask from start symbol and count
[[nodiscard]] constexpr std::uint16_t
make_symbol_mask(std::uint8_t start, std::uint8_t count) noexcept {
    return static_cast<std::uint16_t>(((1U << count) - 1U) << start);
}

/**
 * Map a CSI-RS port onto the DL eAxC flow that carries it.
 *
 * Ports beyond the cell's flow count wrap around, so several ports can share one flow.
 *
 * @param[in] port         CSI-RS port index, below MAX_CSI_RS_PORTS.
 * @param[in] num_dl_flows Number of DL eAxC flows of the cell; must be non-zero.
 * @return Flow index of @p port, below both @p num_dl_flows and MAX_CSI_RS_PORTS.
 */
[[nodiscard]] constexpr std::size_t
fold_csi_rs_port_to_flow(const std::uint8_t port, const std::uint16_t num_dl_flows) noexcept {
    return static_cast<std::size_t>(port % num_dl_flows);
}

/**
 * Add one DL flow and its RE mask to a symbol's CSI-RS flow groups.
 *
 * A flow whose RE mask matches an existing group joins that group; otherwise it
 * starts a new group. The symbol-wide RE and flow masks are updated either way.
 * MAX_CSI_RS_FLOW_GROUPS covers every mask a CSI-RS row can produce, so a new
 * group always fits.
 *
 * @param[in,out] symbol_groups Flow groups of one symbol.
 * @param[in]     re_mask       RE mask the flow carries on this symbol.
 * @param[in]     flow_bit      Single-bit mask of the flow.
 */
void append_active_csirs_group(
        CsiRsSymbolPortGroups &symbol_groups,
        const std::uint16_t re_mask,
        const std::uint64_t flow_bit) {
    const auto active_groups = std::span{symbol_groups.groups}.first(symbol_groups.count);
    const auto existing_group =
            std::find_if(active_groups.begin(), active_groups.end(), [re_mask](const auto &group) {
                return group.re_mask == re_mask;
            });
    if (existing_group != active_groups.end()) {
        existing_group->port_mask |= flow_bit;
    } else {
        symbol_groups.groups.at(symbol_groups.count++) =
                CsiRsSymbolPortGroup{.re_mask = re_mask, .port_mask = flow_bit};
    }
    symbol_groups.re_mask |= re_mask;
    symbol_groups.port_mask |= flow_bit;
}

/**
 * Group the DL flows active on each symbol by the RE mask they carry.
 *
 * Every CSI-RS port folded onto a flow adds its REs to that flow's mask, so
 * each flow gets one CSI-RS section per symbol whose RE mask is the union of
 * its ports (e.g. Row 16 on 4 flows: ports 0 and 4 share flow 0 and give
 * 0xC00 | 0x0C0). Flows with equal masks share a group. Any flow count works;
 * e.g. Row 9 on 7 flows gives each flow its own group.
 *
 * @param[out] symbol_port_groups Flow groups to populate; must be empty.
 * @param[in]  port_map           Per-port symbol and RE mask of the CSI-RS resource.
 * @param[in]  num_dl_flows       Number of DL eAxC flows of the cell; must be non-zero.
 * @return Mask of every flow that carries a CSI-RS port.
 */
[[nodiscard]] std::uint64_t populate_active_csirs_groups(
        CsiRsFlowGroupsBySymbol &symbol_port_groups,
        const CsiRsPortMap &port_map,
        const std::uint16_t num_dl_flows) {
    const auto ports = std::span{port_map.ports}.first(port_map.num_ports);
    std::uint16_t resource_symbols{};
    for (const auto &tx : ports) {
        resource_symbols = static_cast<std::uint16_t>(resource_symbols | tx.symbol_mask);
    }
    // Row of flow_re_masks for a symbol: its rank among the resource's symbols.
    const auto symbol_row = [resource_symbols](const unsigned symbol) {
        const auto lower_symbols = static_cast<unsigned>(resource_symbols) & ((1U << symbol) - 1U);
        return static_cast<std::size_t>(std::popcount(lower_symbols));
    };

    std::array<std::array<std::uint16_t, MAX_CSI_RS_PORTS>, MAX_CSI_RS_SYMBOLS_PER_RESOURCE>
            flow_re_masks{};
    std::uint64_t folded_port_mask{};
    for (std::uint8_t port = 0; port < port_map.num_ports; ++port) {
        const auto &tx = ports[port];
        const auto flow_idx = fold_csi_rs_port_to_flow(port, num_dl_flows);
        folded_port_mask |= std::uint64_t{1} << flow_idx;

        auto sym_mask = static_cast<unsigned>(tx.symbol_mask);
        while (sym_mask != 0) {
            const auto sym = static_cast<unsigned>(std::countr_zero(sym_mask));
            sym_mask &= sym_mask - 1U;
            auto &flow_re_mask = flow_re_masks.at(symbol_row(sym)).at(flow_idx);
            flow_re_mask = static_cast<std::uint16_t>(flow_re_mask | tx.re_mask);
        }
    }

    const auto num_flows = std::min(
            static_cast<std::size_t>(num_dl_flows), static_cast<std::size_t>(MAX_CSI_RS_PORTS));
    auto sym_mask = static_cast<unsigned>(resource_symbols);
    while (sym_mask != 0) {
        const auto sym = static_cast<unsigned>(std::countr_zero(sym_mask));
        sym_mask &= sym_mask - 1U;
        auto &symbol_groups = symbol_port_groups.add_symbol(static_cast<std::uint8_t>(sym));
        const auto sym_flow_re_masks =
                std::span{flow_re_masks.at(symbol_row(sym))}.first(num_flows);
        for (std::size_t flow_idx = 0; flow_idx < sym_flow_re_masks.size(); ++flow_idx) {
            const auto re_mask = sym_flow_re_masks[flow_idx];
            if (re_mask == 0) {
                continue;
            }
            append_active_csirs_group(symbol_groups, re_mask, std::uint64_t{1} << flow_idx);
        }
    }

    return folded_port_mask;
}

[[nodiscard]] std::span<const CsiRsSymbolPortGroup>
active_csirs_groups_for_symbol(const CsiRsInfo &csirs_info, const std::uint8_t symbol) {
    const auto &symbol_groups = csirs_info.symbol_port_groups.for_symbol(symbol);
    return std::span{symbol_groups.groups}.first(symbol_groups.count);
}

[[nodiscard]] std::uint16_t
symbol_local_re_mask(const CsiRsInfo &csirs_info, const std::uint8_t symbol) {
    const auto &symbol_groups = csirs_info.symbol_port_groups.for_symbol(symbol);
    return (symbol_groups.count == 0) ? csirs_info.re_mask : symbol_groups.re_mask;
}

[[nodiscard]] std::uint64_t
symbol_local_port_mask(const CsiRsInfo &csirs_info, const std::uint8_t symbol) {
    const auto &symbol_groups = csirs_info.symbol_port_groups.for_symbol(symbol);
    return (symbol_groups.count == 0) ? csirs_info.port_mask : symbol_groups.port_mask;
}

[[nodiscard]] bool
same_symbol_port_groups(const CsiRsInfo &lhs, const CsiRsInfo &rhs, const std::uint8_t symbol) {
    const auto &lhs_symbol_groups = lhs.symbol_port_groups.for_symbol(symbol);
    const auto &rhs_symbol_groups = rhs.symbol_port_groups.for_symbol(symbol);
    if (lhs_symbol_groups.count != rhs_symbol_groups.count ||
        lhs_symbol_groups.re_mask != rhs_symbol_groups.re_mask ||
        lhs_symbol_groups.port_mask != rhs_symbol_groups.port_mask) {
        return false;
    }

    const auto lhs_groups = active_csirs_groups_for_symbol(lhs, symbol);
    const auto rhs_groups = active_csirs_groups_for_symbol(rhs, symbol);
    for (std::size_t i = 0; i < lhs_groups.size(); ++i) {
        if (lhs_groups[i].re_mask != rhs_groups[i].re_mask ||
            lhs_groups[i].port_mask != rhs_groups[i].port_mask) {
            return false;
        }
    }
    return true;
}

/// Extract first PRG's PMI index from beamforming struct, validating all PRGs match.
/// Logs a warning if PRGs have different PMI indices (unexpected for 4TR).
/// Returns 0 if num_prgs == 0 or there are no beam IDs (header-only BF).
[[nodiscard]] std::uint16_t extract_pmi_idx(const scf_fapi_tx_precoding_beamforming_t &bf) {
    if ((bf.num_prgs == 0) || (bf.dig_bf_interfaces == 0)) {
        return 0;
    }
    const std::size_t stride = 1 + static_cast<std::size_t>(bf.dig_bf_interfaces);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-array-to-pointer-decay,hicpp-no-array-decay)
    const std::uint16_t first_pmi = read_packed_u16(&bf.pm_idx_and_beam_idx[0]);
    for (std::uint16_t prg = 1; prg < bf.num_prgs; ++prg) {
        const auto prg_offset = static_cast<std::size_t>(prg) * stride;
        // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-array-to-pointer-decay,hicpp-no-array-decay,cppcoreguidelines-pro-bounds-constant-array-index)
        const std::uint16_t prg_pmi = read_packed_u16(&bf.pm_idx_and_beam_idx[prg_offset]);
        if (prg_pmi != first_pmi) {
            NVLOGW_FMT(
                    log_tag::CPLANE,
                    "PRG {} PMI index {} differs from PRG 0 PMI index {}, using first",
                    prg,
                    prg_pmi,
                    first_pmi);
        }
    }
    return first_pmi;
}

/// Result of resolving precoding ports from PmiConfig and beamforming struct.
struct PrecodingPortResolution final {
    std::uint8_t ports{};
    bool fallback_without_ports{};
};

/// Resolve num_precoding_ports from PmiConfig and beamforming struct.
/// Returns 0 ports when precoding is inactive (no pmi_config, no PRGs, no digital BF interfaces,
/// or pm_idx==0). pm_idx==0 means "no precoding" per SCF FAPI convention.
[[nodiscard]] PrecodingPortResolution resolve_precoding_ports(
        const OranCPlaneConfig &config, const scf_fapi_tx_precoding_beamforming_t &bf) {
    if (config.pmi_config == nullptr || bf.num_prgs == 0 || bf.dig_bf_interfaces == 0) {
        return {};
    }
    const auto pmi_idx = extract_pmi_idx(bf);
    if (pmi_idx == 0) {
        return {}; // pm_idx 0 = no precoding
    }
    const auto port_count = config.pmi_config->get_port_count(pmi_idx);
    if (!port_count) {
        NVLOGW_FMT(
                log_tag::CPLANE,
                "PMI index {} not found in PmiConfig, treating as no precoding",
                pmi_idx);
        return {.fallback_without_ports = true};
    }
    return {.ports = *port_count};
}

// Forward declarations for mux processing functions
[[nodiscard]] OverlapResult
find_overlaps_for_chunk(const PrbChunk &chunk, const PdschCsiMuxContext &ctx);

[[nodiscard]] std::error_code emit_pdsch_with_splits(
        const PrbChunk &pdsch_chunk,
        const ChunkOverlaps &overlaps,
        const PdschCsiMuxContext &ctx,
        std::vector<PrbChunk> &output);

[[nodiscard]] std::error_code
emit_standalone_csirs(const CsiRsInfo &cs, std::vector<PrbChunk> &output);

[[nodiscard]] std::error_code process_merged_pdsch_with_mux(
        std::span<const PrbChunk> merged_pdsch,
        PdschCsiMuxContext &ctx,
        std::vector<PrbChunk> &output);

/// Find all CSI-RS overlapping a PDSCH chunk
[[nodiscard]] OverlapResult
find_overlaps_for_chunk(const PrbChunk &chunk, const PdschCsiMuxContext &ctx) {
    OverlapResult result{};

    const auto chunk_rb_end = static_cast<std::uint16_t>(chunk.rb_start + chunk.rb_size);
    const std::uint16_t chunk_sym_mask =
            make_symbol_mask(chunk.start_symbol_index, chunk.num_of_symbols);

    for (std::size_t c = 0; c < ctx.size(); ++c) {
        const auto &cs = ctx.entry(c).info;
        const auto cs_rb_end = static_cast<std::uint16_t>(cs.rb_start + cs.rb_size);

        // PRB overlap
        const std::uint16_t rb_start = std::max(chunk.rb_start, cs.rb_start);
        const std::uint16_t rb_end = std::min(chunk_rb_end, cs_rb_end);
        if (rb_start >= rb_end) {
            continue;
        }

        // Symbol overlap
        const std::uint16_t sym_overlap = chunk_sym_mask & cs.symbol_mask;
        if (sym_overlap == 0) {
            continue;
        }

        // Found overlap - add to result
        if (result.overlaps.count >= MAX_OVERLAPS_PER_CHUNK) {
            NVLOGW_FMT(
                    log_tag::CPLANE,
                    "Too many CSI-RS overlaps for chunk: {} exceeds MAX_OVERLAPS_PER_CHUNK={}",
                    result.overlaps.count + 1,
                    MAX_OVERLAPS_PER_CHUNK);
            result.error = OranErrc::TooManyCsiRsOverlaps;
            return result;
        }

        result.overlaps.overlaps.at(result.overlaps.count++) = {
                .csirs_idx = c,
                .rb_start = rb_start,
                .rb_end = rb_end,
                .csirs_re_mask = cs.re_mask,
                .csirs_symbol_mask = sym_overlap,
                .freq_density = cs.freq_density,
                .csirs_port_mask = cs.port_mask,
        };
    }

    return result; // NRVO
}

/// Compute deterministic mux_id from (symbol, re_mask) so PRB-adjacent chunks can merge
[[nodiscard]] constexpr std::uint16_t
compute_mux_id(std::uint8_t symbol, std::uint16_t csirs_re_mask) noexcept {
    constexpr unsigned SYMBOL_MASK = 0x0FU;
    constexpr unsigned SYMBOL_SHIFT = 12U;
    constexpr unsigned RE_MASK_BITS = 0x0FFFU;
    return static_cast<std::uint16_t>(
            ((static_cast<unsigned>(symbol) & SYMBOL_MASK) << SYMBOL_SHIFT) |
            (static_cast<unsigned>(csirs_re_mask) & RE_MASK_BITS));
}

/// Emit all mux chunks for a contiguous PRB region where PDSCH and CSI-RS overlap.
/// Handles per-CDM-group mux pairs and PDSCH-only ports. CSI-RS ports without
/// PDSCH on these PRBs are emitted by @c emit_csirs_uncovered_ports, which sees
/// every PDSCH chunk and so can resolve coverage per PRB.
[[nodiscard]] std::error_code emit_mux_region(
        std::uint8_t symbol,
        std::uint16_t rb_start,
        std::uint16_t rb_size,
        const CsiRsInfo &csirs_info,
        std::uint16_t combined_re_mask,
        const PrbChunk &pdsch_chunk,
        std::uint64_t csirs_port_mask,
        CsiRsFreqDensity freq_density,
        const BeamMapping &csirs_beam_mapping,
        const bool massive_mimo,
        std::vector<PrbChunk> &output) {
    const auto pdsch_port_mask = pdsch_chunk.port_mask;
    const auto active_groups = active_csirs_groups_for_symbol(csirs_info, symbol);

    const auto complement_re_mask = static_cast<std::uint16_t>(
            (~static_cast<unsigned>(combined_re_mask)) & RE_MASK_ALL_RES);
    const bool zp_csirs = (csirs_info.csi_type == CsiRsType::Zp);
    const auto overlap_port_mask = zp_csirs ? pdsch_port_mask : (pdsch_port_mask & csirs_port_mask);
    const auto pdsch_only_port_mask =
            zp_csirs ? pdsch_port_mask : (pdsch_port_mask & ~csirs_port_mask);

    // Overlapping PDSCH+CSI-RS ports always take the complement remask.
    // Ports without a CSI-RS flow stay in a standalone PDSCH section (single
    // Ext5). 4T4R TVs still rate-match those extra ports. BFP mMIMO extra
    // eAxCs (legacy fh.cpp pdsch_section_only, 90612) keep a full remask.
    // MODCOMP extra eAxCs stay punctured so the RU can look up a TV MSG by
    // remask. ZP has no U-plane, so it still punctures every PDSCH port.
    if (pdsch_only_port_mask != 0) {
        if (const auto ec = ensure_vector_capacity(output, "chunks")) {
            return ec;
        }
        auto &pdsch_only = output.emplace_back(pdsch_chunk);
        pdsch_only.port_mask = pdsch_only_port_mask;
        pdsch_only.rb_start = rb_start;
        pdsch_only.rb_size = rb_size;
        const bool puncture_pdsch_only = zp_csirs || !massive_mimo;
        pdsch_only.re_mask = puncture_pdsch_only ? complement_re_mask : pdsch_chunk.re_mask;
        pdsch_only.pdsch_csi_mux_id = 0;
        pdsch_only.start_symbol_index = symbol;
        pdsch_only.num_of_symbols = 1;
        pdsch_only.freq_density = freq_density;
    }

    // ZP CSI-RS: the PDSCH complement above is the full rate-matching contract.
    // No CSI-RS signal sections accompany it.
    if (zp_csirs) {
        return {};
    }

    // Per-symbol CSI-RS groups, each paired with its own PDSCH complement
    // section. Rows with multiple l_bar values move the active CSI-RS ports
    // between symbols; the precomputed groups keep the mux mask symbol-local.
    // CSI-RS remask is the transmitted TRS/NZP REs only. ZP bits stay in
    // combined_re_mask so PDSCH is punctured, but they are not claimed on the
    // CSI-RS section (ZP has no U-plane IQ).
    for (const auto &group : active_groups) {
        const std::uint16_t group_mux_id = compute_mux_id(symbol, group.re_mask);
        const std::uint64_t group_mux_pm = overlap_port_mask & group.port_mask;
        if (group_mux_pm != 0) {
            if (const auto ec = ensure_vector_capacity(output, "chunks")) {
                return ec;
            }
            auto &pdsch_mux = output.emplace_back(pdsch_chunk);
            pdsch_mux.port_mask = group_mux_pm;
            pdsch_mux.rb_start = rb_start;
            pdsch_mux.rb_size = rb_size;
            pdsch_mux.re_mask = complement_re_mask;
            pdsch_mux.pdsch_csi_mux_id = group_mux_id;
            pdsch_mux.start_symbol_index = symbol;
            pdsch_mux.num_of_symbols = 1;
            pdsch_mux.freq_density = freq_density;

            if (const auto ec = ensure_vector_capacity(output, "chunks")) {
                return ec;
            }
            auto &cdm_chunk = output.emplace_back(PrbChunk{
                    .port_mask = group_mux_pm,
                    .beam_mapping = csirs_beam_mapping,
                    .rb_start = rb_start,
                    .rb_size = rb_size,
                    .re_mask = group.re_mask,
                    .pdsch_csi_mux_id = group_mux_id,
                    .bfw = {.static_prg_size = csirs_info.bfw_prg_size,
                            .static_num_prgs = csirs_info.bfw_num_prgs},
                    .start_symbol_index = symbol,
                    .num_of_symbols = 1,
                    .channel_type = ChannelType::CsiRs,
                    .freq_density = freq_density,
            });
            if (csirs_info.modcomp_enabled) {
                cdm_chunk.qam_order = QamOrder::Qpsk;
                cdm_chunk.beta = csirs_info.beta;
            }
        }
    }
    return {};
}

/// Emit mux chunks for full density CSI-RS (One or Three)
[[nodiscard]] std::error_code emit_full_density_overlap(
        std::uint8_t symbol,
        const SymbolOverlap &ovl,
        const PrbChunk &pdsch_chunk,
        std::uint64_t csirs_port_mask,
        const BeamMapping &csirs_beam_mapping,
        const CsiRsInfo &csirs_info,
        const bool massive_mimo,
        std::vector<PrbChunk> &output) {
    return emit_mux_region(
            symbol,
            ovl.rb_start,
            static_cast<std::uint16_t>(ovl.rb_end - ovl.rb_start),
            csirs_info,
            ovl.combined_re_mask,
            pdsch_chunk,
            csirs_port_mask,
            CsiRsFreqDensity::One,
            csirs_beam_mapping,
            massive_mimo,
            output);
}

/// Complementary every-other-PRB grid. Valid only for Dot5Even / Dot5Odd.
[[nodiscard]] constexpr CsiRsFreqDensity
complementary_alternate_density(const CsiRsFreqDensity density) noexcept {
    return density == CsiRsFreqDensity::Dot5Even ? CsiRsFreqDensity::Dot5Odd
                                                 : CsiRsFreqDensity::Dot5Even;
}

/// Emit mux chunks for alternate-PRB CSI-RS (Dot5Even or Dot5Odd).
/// O-RAN Section Type 1 `rb=1` already means every other PRB, so one mux region
/// covers the CSI-RS grid and one complementary PDSCH covers the other parity —
/// matching cuphydriver/scf_5g_fapi `useAltPrb` (not one section per occupied PRB).
[[nodiscard]] std::error_code emit_alternate_prb_overlap(
        std::uint8_t symbol,
        const SymbolOverlap &ovl,
        const PrbChunk &pdsch_chunk,
        std::uint64_t csirs_port_mask,
        const BeamMapping &csirs_beam_mapping,
        const CsiRsInfo &csirs_info,
        const bool massive_mimo,
        std::vector<PrbChunk> &output) {
    const auto rb_start = ovl.rb_start;
    const auto rb_size = static_cast<std::uint16_t>(ovl.rb_end - ovl.rb_start);
    if (rb_size == 0) {
        return {};
    }

    if (const auto ec = emit_mux_region(
                symbol,
                rb_start,
                rb_size,
                csirs_info,
                ovl.combined_re_mask,
                pdsch_chunk,
                csirs_port_mask,
                ovl.freq_density,
                csirs_beam_mapping,
                massive_mimo,
                output);
        ec) {
        return ec;
    }

    // Contiguous span of 2+ PRBs always includes the complementary parity.
    // Legacy `use_alt_prb && tempnPrb > 2` skipped a 2-PRB overlap; emit it.
    if (rb_size < 2) {
        return {};
    }

    if (const auto ec = ensure_vector_capacity(output, "chunks")) {
        return ec;
    }
    auto &pure_pdsch = output.emplace_back(pdsch_chunk);
    pure_pdsch.rb_start = rb_start;
    pure_pdsch.rb_size = rb_size;
    pure_pdsch.start_symbol_index = symbol;
    pure_pdsch.num_of_symbols = 1;
    pure_pdsch.pdsch_csi_mux_id = 0;
    pure_pdsch.freq_density = complementary_alternate_density(ovl.freq_density);
    return {};
}

/// Can two overlaps merge into a single mux region?
/// Alternate-PRB densities stay separate to preserve parity; ZP stays
/// separate from any other type so its no-signal REs don't leak into a
/// non-ZP combined_re_mask (which would emit a stray CSI-RS section).
[[nodiscard]] bool same_cdm_shape(const CsiRsInfo &lhs, const CsiRsInfo &rhs) {
    if (lhs.num_cdm_groups != rhs.num_cdm_groups) {
        return false;
    }
    for (std::uint8_t i = 0; i < lhs.num_cdm_groups; ++i) {
        const auto &lhs_group = lhs.cdm_groups.at(i);
        const auto &rhs_group = rhs.cdm_groups.at(i);
        if (lhs_group.first_port_index != rhs_group.first_port_index ||
            lhs_group.num_ports_in_group != rhs_group.num_ports_in_group) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] bool can_share_symbol_overlap_identity(
        const CsiRsInfo &candidate, const CsiRsInfo &representative, const std::uint8_t symbol) {
    if (candidate.freq_density != representative.freq_density ||
        candidate.csi_type != representative.csi_type ||
        candidate.port_mask != representative.port_mask ||
        candidate.modcomp_enabled != representative.modcomp_enabled ||
        candidate.beam_mapping != representative.beam_mapping ||
        candidate.bfw_prg_size != representative.bfw_prg_size ||
        candidate.bfw_num_prgs != representative.bfw_num_prgs) {
        return false;
    }
    if (candidate.modcomp_enabled && candidate.beta != representative.beta) {
        return false;
    }
    return same_cdm_shape(candidate, representative) &&
           same_symbol_port_groups(candidate, representative, symbol);
}

[[nodiscard]] bool can_merge_overlaps(
        const CsiRsOverlap &ovl,
        const SymbolOverlap &existing,
        const PdschCsiMuxContext &ctx,
        const std::uint8_t symbol) {
    const auto &candidate = ctx.entry(ovl.csirs_idx).info;
    const auto &representative = ctx.entry(existing.csirs_idx).info;
    if (!can_share_symbol_overlap_identity(candidate, representative, symbol)) {
        return false;
    }
    if (uses_alternate_prb(ovl.freq_density) || uses_alternate_prb(existing.freq_density)) {
        return false;
    }
    if (candidate.csi_type == CsiRsType::Zp || representative.csi_type == CsiRsType::Zp) {
        return false;
    }
    // Overlapping or adjacent PRB ranges
    return ovl.rb_start <= existing.rb_end && ovl.rb_end >= existing.rb_start;
}

/**
 * Collapse overlapping CSI-RS ranges on one symbol into disjoint PRB segments.
 * Each segment's combined_re_mask is the union of every CSI-RS that covers it,
 * so ZP rate-matching punctures PDSCH even where a TRS/NZP section is also
 * present. csirs_idx prefers a signal CSI-RS so emit_mux_region still emits
 * TRS/NZP sections and only uses the union to puncture PDSCH.
 *
 * @param[in] raw Collected symbol overlaps.
 * @param[in] ctx Slot mux context.
 * @param[out] out Storage for flattened segments (sized for up to 2N-1 slices).
 * @return Span of populated flattened segments inside out.
 */
// Inherently branchy low-level range-flattening logic.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
[[nodiscard]] std::span<SymbolOverlap> flatten_overlapping_symbol_ranges(
        std::span<const SymbolOverlap> raw,
        const PdschCsiMuxContext &ctx,
        std::span<SymbolOverlap> out) {
    if (raw.empty()) {
        return out.first(0);
    }

    std::array<std::uint16_t, MAX_OVERLAPS_PER_CHUNK * 2U> edges{};
    std::size_t edge_count{};
    for (const auto &ovl : raw) {
        if (edge_count + 2U > edges.size()) {
            break;
        }
        edges.at(edge_count++) = ovl.rb_start;
        edges.at(edge_count++) = ovl.rb_end;
    }

    for (std::size_t i = 1; i < edge_count; ++i) {
        const auto key = edges.at(i);
        std::size_t j = i;
        while (j > 0U && key < edges.at(j - 1U)) {
            edges.at(j) = edges.at(j - 1U);
            --j;
        }
        edges.at(j) = key;
    }

    std::size_t unique_count{};
    for (std::size_t i = 0; i < edge_count; ++i) {
        if (unique_count == 0 || edges.at(i) != edges.at(unique_count - 1U)) {
            edges.at(unique_count++) = edges.at(i);
        }
    }

    std::size_t out_count{};
    for (std::size_t i = 0; i + 1U < unique_count && out_count < out.size(); ++i) {
        const auto rb_start = edges.at(i);
        const auto rb_end = edges.at(i + 1U);
        if (rb_start >= rb_end) {
            continue;
        }

        std::uint16_t combined_re_mask{};
        std::uint64_t signal_port_mask{};
        const SymbolOverlap *signal = nullptr;
        const SymbolOverlap *zp = nullptr;
        bool covered{};

        for (const auto &ovl : raw) {
            if (ovl.rb_end <= rb_start || ovl.rb_start >= rb_end) {
                continue;
            }
            covered = true;
            combined_re_mask |= ovl.combined_re_mask;
            if (ctx.entry(ovl.csirs_idx).info.csi_type == CsiRsType::Zp) {
                if (zp == nullptr) {
                    zp = &ovl;
                }
            } else {
                signal_port_mask |= ovl.csirs_port_mask;
                if (signal == nullptr) {
                    signal = &ovl;
                }
            }
        }

        if (!covered) {
            continue;
        }

        const auto *repr = (signal != nullptr) ? signal : zp;
        if (repr == nullptr) {
            continue;
        }

        // Keep one representative for PDSCH puncture / mux pairing. Other
        // covering signal CSI-RS are emitted separately so their RE groups,
        // beam mapping, and beta are not dropped (TRS_SameSymbolDifferentREs).
        out[out_count++] = SymbolOverlap{
                .rb_start = rb_start,
                .rb_end = rb_end,
                .combined_re_mask = combined_re_mask,
                .csirs_idx = repr->csirs_idx,
                .freq_density = repr->freq_density,
                .csirs_port_mask = (signal != nullptr) ? signal_port_mask : repr->csirs_port_mask,
        };
    }
    return out.first(out_count);
}

/**
 * Emit CSI-RS groups for one identity on a clipped PRB span, without a second
 * PDSCH complement (the flattened segment already punctured PDSCH by the union).
 *
 * @param[in] symbol OFDM symbol index.
 * @param[in] rb_start Inclusive PRB start.
 * @param[in] rb_size Number of PRBs.
 * @param[in] csirs_info CSI-RS identity to emit.
 * @param[in] pdsch_port_mask Parent PDSCH port mask.
 * @param[in] csirs_port_mask CSI-RS flow/group port mask.
 * @param[in] freq_density Frequency density of this identity.
 * @param[in,out] output Destination chunk list.
 * @return {} on success. Callers must check the [[nodiscard]] result.
 */
[[nodiscard]] std::error_code emit_csirs_groups_on_region(
        const std::uint8_t symbol,
        const std::uint16_t rb_start,
        const std::uint16_t rb_size,
        const CsiRsInfo &csirs_info,
        const std::uint64_t pdsch_port_mask,
        const std::uint64_t csirs_port_mask,
        const CsiRsFreqDensity freq_density,
        std::vector<PrbChunk> &output) {
    if (csirs_info.csi_type == CsiRsType::Zp || rb_size == 0) {
        return {};
    }
    const auto overlap_port_mask = pdsch_port_mask & csirs_port_mask;
    for (const auto &group : active_csirs_groups_for_symbol(csirs_info, symbol)) {
        if (group.port_mask == 0 || group.re_mask == 0) {
            continue;
        }
        const auto group_pm = overlap_port_mask & group.port_mask;
        if (group_pm == 0) {
            continue;
        }
        if (const auto ec = ensure_vector_capacity(output, "chunks")) {
            return ec;
        }
        auto &cdm_chunk = output.emplace_back(PrbChunk{
                .port_mask = group_pm,
                .beam_mapping = csirs_info.beam_mapping,
                .rb_start = rb_start,
                .rb_size = rb_size,
                .re_mask = group.re_mask,
                .bfw = {.static_prg_size = csirs_info.bfw_prg_size,
                        .static_num_prgs = csirs_info.bfw_num_prgs},
                .start_symbol_index = symbol,
                .num_of_symbols = 1,
                .channel_type = ChannelType::CsiRs,
                .freq_density = freq_density,
        });
        if (csirs_info.modcomp_enabled) {
            cdm_chunk.qam_order = QamOrder::Qpsk;
            cdm_chunk.beta = csirs_info.beta;
        }
    }
    return {};
}

/**
 * Flatten keeps one representative CSI-RS per PRB segment. Emit every other
 * covering non-ZP identity so distinct RE masks / beta / beams are not lost.
 * Identities whose flow/group port mask is not already paired in this
 * segment also get PDSCH complement sections. Paired ports accumulate
 * across extras so two additional identities cannot both complement the
 * same leftover port.
 *
 * @param[in] symbol OFDM symbol index.
 * @param[in] segment Flattened PRB segment (representative identity).
 * @param[in] collected Pre-flatten overlaps on this symbol.
 * @param[in] ctx Slot mux context.
 * @param[in] pdsch_chunk Parent PDSCH chunk.
 * @param[in,out] output Destination chunk list.
 * @return {} on success. Callers must check the [[nodiscard]] result.
 */
[[nodiscard]] std::error_code emit_additional_covering_csirs(
        const std::uint8_t symbol,
        const SymbolOverlap &segment,
        std::span<const SymbolOverlap> collected,
        const PdschCsiMuxContext &ctx,
        const PrbChunk &pdsch_chunk,
        std::vector<PrbChunk> &output) {
    std::uint64_t paired_ports = symbol_local_port_mask(ctx.entry(segment.csirs_idx).info, symbol);
    const bool massive_mimo = ctx.massive_mimo && !ctx.modcomp;

    for (const auto &raw : collected) {
        if (raw.csirs_idx == segment.csirs_idx) {
            continue;
        }
        if (raw.rb_end <= segment.rb_start || raw.rb_start >= segment.rb_end) {
            continue;
        }
        const auto &csirs_info = ctx.entry(raw.csirs_idx).info;
        if (csirs_info.csi_type == CsiRsType::Zp) {
            continue;
        }
        const auto rb_start = std::max(raw.rb_start, segment.rb_start);
        const auto rb_end = std::min(raw.rb_end, segment.rb_end);
        if (rb_end <= rb_start) {
            continue;
        }
        const auto rb_size = static_cast<std::uint16_t>(rb_end - rb_start);
        const auto extra_only_ports = raw.csirs_port_mask & ~paired_ports;
        const auto shared_ports = raw.csirs_port_mask & paired_ports;

        if (extra_only_ports != 0) {
            auto extra_pdsch = pdsch_chunk;
            extra_pdsch.port_mask = extra_only_ports;
            const SymbolOverlap extra_ovl{
                    .rb_start = rb_start,
                    .rb_end = rb_end,
                    .combined_re_mask = segment.combined_re_mask,
                    .csirs_idx = raw.csirs_idx,
                    .freq_density = raw.freq_density,
                    .csirs_port_mask = extra_only_ports,
            };
            if (uses_alternate_prb(raw.freq_density)) {
                if (const auto ec = emit_alternate_prb_overlap(
                            symbol,
                            extra_ovl,
                            extra_pdsch,
                            extra_only_ports,
                            csirs_info.beam_mapping,
                            csirs_info,
                            massive_mimo,
                            output);
                    ec) {
                    return ec;
                }
            } else if (const auto ec = emit_full_density_overlap(
                               symbol,
                               extra_ovl,
                               extra_pdsch,
                               extra_only_ports,
                               csirs_info.beam_mapping,
                               csirs_info,
                               massive_mimo,
                               output);
                       ec) {
                return ec;
            }
            paired_ports |= extra_only_ports;
        }

        if (shared_ports == 0) {
            continue;
        }
        if (const auto ec = emit_csirs_groups_on_region(
                    symbol,
                    rb_start,
                    rb_size,
                    csirs_info,
                    pdsch_chunk.port_mask,
                    shared_ports,
                    raw.freq_density,
                    output);
            ec) {
            return ec;
        }
    }
    return {};
}

/// Collect and merge CSI-RS overlaps active on a specific symbol
/// Returns sorted span of merged overlaps
[[nodiscard]] std::span<SymbolOverlap> collect_symbol_overlaps(
        std::uint8_t symbol,
        const ChunkOverlaps &all_overlaps,
        const PdschCsiMuxContext &ctx,
        std::span<SymbolOverlap> sym_overlaps) {
    std::size_t count{};

    for (const auto &ovl : std::span{all_overlaps.overlaps}.first(all_overlaps.count)) {
        if ((ovl.csirs_symbol_mask & (1U << symbol)) == 0) {
            continue;
        }

        const auto &csirs_info = ctx.entry(ovl.csirs_idx).info;
        const auto ovl_re_mask = symbol_local_re_mask(csirs_info, symbol);
        const auto ovl_port_mask = symbol_local_port_mask(csirs_info, symbol);

        // Try to merge with existing range (same or adjacent PRBs, same density type)
        bool merged = false;
        for (auto &existing : sym_overlaps.first(count)) {
            // cppcheck-suppress useStlAlgorithm ; mutating the matched overlap is clearer inline
            if (can_merge_overlaps(ovl, existing, ctx, symbol)) {
                existing.rb_start = std::min(existing.rb_start, ovl.rb_start);
                existing.rb_end = std::max(existing.rb_end, ovl.rb_end);
                existing.combined_re_mask |= ovl_re_mask;
                existing.csirs_port_mask |= ovl_port_mask;
                merged = true;
                break;
            }
        }
        if (!merged) {
            if (count < sym_overlaps.size()) {
                sym_overlaps[count++] = {
                        .rb_start = ovl.rb_start,
                        .rb_end = ovl.rb_end,
                        .combined_re_mask = ovl_re_mask,
                        .csirs_idx = ovl.csirs_idx,
                        .freq_density = ovl.freq_density,
                        .csirs_port_mask = ovl_port_mask,
                };
            } else {
                NVLOGW_FMT(
                        log_tag::CPLANE,
                        "Symbol overlap storage exhausted ({}/{}), overlap dropped",
                        count,
                        sym_overlaps.size());
            }
        }
    }

    for (std::size_t i{1}; i < count; ++i) {
        const SymbolOverlap key{sym_overlaps[i]};
        std::size_t j{i};
        while (j > 0U && key.rb_start < sym_overlaps[j - 1U].rb_start) {
            sym_overlaps[j] = sym_overlaps[j - 1U];
            --j;
        }
        sym_overlaps[j] = key;
    }
    return sym_overlaps.first(count);
}

/// Emit chunks for a single overlap symbol with per-CDM-group support
[[nodiscard]] std::error_code emit_overlap_symbol(
        const PrbChunk &pdsch_chunk,
        std::uint8_t symbol,
        const ChunkOverlaps &all_overlaps,
        const PdschCsiMuxContext &ctx,
        std::vector<PrbChunk> &output) {
    // Collect and merge overlaps active on this symbol, then flatten ZP +
    // TRS/NZP that share PRBs so PDSCH is punctured by the union remask.
    std::array<SymbolOverlap, MAX_OVERLAPS_PER_CHUNK> sym_overlaps_storage{};
    const auto collected = collect_symbol_overlaps(symbol, all_overlaps, ctx, sym_overlaps_storage);
    // Flatten can emit up to 2N-1 disjoint PRB slices from N collected overlaps.
    std::array<SymbolOverlap, MAX_OVERLAPS_PER_CHUNK * 2U> flattened_storage{};
    const auto active_overlaps =
            flatten_overlapping_symbol_ranges(collected, ctx, flattened_storage);

    // Emit chunks for this symbol
    const auto pdsch_rb_end =
            static_cast<std::uint16_t>(pdsch_chunk.rb_start + pdsch_chunk.rb_size);
    std::uint16_t current_rb = pdsch_chunk.rb_start;

    for (const auto &ovl : active_overlaps) {
        // Pure PDSCH before this overlap region (original PDSCH port mask)
        if (current_rb < ovl.rb_start) {
            if (const auto ec = ensure_vector_capacity(output, "chunks")) {
                return ec;
            }
            auto &before = output.emplace_back(pdsch_chunk);
            before.rb_start = current_rb;
            before.rb_size = static_cast<std::uint16_t>(ovl.rb_start - current_rb);
            before.start_symbol_index = symbol;
            before.num_of_symbols = 1;
            before.pdsch_csi_mux_id = 0;
        }

        // Look up CsiRsInfo for per-CDM-group handling
        const auto &csirs_info = ctx.entry(ovl.csirs_idx).info;

        // Pass separate pdsch and csirs port masks for per-CDM derivation
        if (uses_alternate_prb(ovl.freq_density)) {
            if (const auto ec = emit_alternate_prb_overlap(
                        symbol,
                        ovl,
                        pdsch_chunk,
                        ovl.csirs_port_mask,
                        csirs_info.beam_mapping,
                        csirs_info,
                        ctx.massive_mimo && !ctx.modcomp,
                        output);
                ec) {
                return ec;
            }
        } else {
            if (const auto ec = emit_full_density_overlap(
                        symbol,
                        ovl,
                        pdsch_chunk,
                        ovl.csirs_port_mask,
                        csirs_info.beam_mapping,
                        csirs_info,
                        ctx.massive_mimo && !ctx.modcomp,
                        output);
                ec) {
                return ec;
            }
        }

        if (const auto ec = emit_additional_covering_csirs(
                    symbol, ovl, collected, ctx, pdsch_chunk, output);
            ec) {
            return ec;
        }

        current_rb = ovl.rb_end;
    }

    // Pure PDSCH after all overlaps (original PDSCH port mask)
    if (current_rb < pdsch_rb_end) {
        if (const auto ec = ensure_vector_capacity(output, "chunks")) {
            return ec;
        }
        auto &after = output.emplace_back(pdsch_chunk);
        after.rb_start = current_rb;
        after.rb_size = static_cast<std::uint16_t>(pdsch_rb_end - current_rb);
        after.start_symbol_index = symbol;
        after.num_of_symbols = 1;
        after.pdsch_csi_mux_id = 0;
    }
    return {};
}

/// Emit PDSCH with per-symbol splitting around overlap regions
[[nodiscard]] std::error_code emit_pdsch_with_splits(
        const PrbChunk &pdsch_chunk,
        const ChunkOverlaps &overlaps,
        const PdschCsiMuxContext &ctx,
        std::vector<PrbChunk> &output) {
    // Compute union of all overlap symbol masks
    std::uint16_t all_overlap_symbols{};
    for (const auto &ovl : std::span{overlaps.overlaps}.first(overlaps.count)) {
        // cppcheck-suppress useStlAlgorithm ; explicit mask accumulation is clearer here
        all_overlap_symbols |= ovl.csirs_symbol_mask;
    }

    const auto sym_end =
            static_cast<std::uint8_t>(pdsch_chunk.start_symbol_index + pdsch_chunk.num_of_symbols);
    std::uint8_t run_start = pdsch_chunk.start_symbol_index;

    auto pending_overlap_symbols = static_cast<std::uint16_t>(
            all_overlap_symbols &
            make_symbol_mask(pdsch_chunk.start_symbol_index, pdsch_chunk.num_of_symbols));
    while (pending_overlap_symbols != 0) {
        const auto sym = static_cast<std::uint8_t>(std::countr_zero(pending_overlap_symbols));
        const auto remaining_symbols = static_cast<unsigned>(pending_overlap_symbols) &
                                       (static_cast<unsigned>(pending_overlap_symbols) - 1U);
        pending_overlap_symbols = static_cast<std::uint16_t>(remaining_symbols);

        // Emit pure PDSCH run before this symbol
        if (sym > run_start) {
            if (const auto ec = ensure_vector_capacity(output, "chunks")) {
                return ec;
            }
            auto &before = output.emplace_back(pdsch_chunk);
            before.start_symbol_index = run_start;
            before.num_of_symbols = static_cast<std::uint8_t>(sym - run_start);
        }

        // Emit split chunks for this overlap symbol
        if (const auto ec = emit_overlap_symbol(pdsch_chunk, sym, overlaps, ctx, output); ec) {
            return ec;
        }

        run_start = static_cast<std::uint8_t>(sym + 1);
    }

    // Emit trailing pure PDSCH run
    if (run_start < sym_end) {
        if (const auto ec = ensure_vector_capacity(output, "chunks")) {
            return ec;
        }
        auto &trailing = output.emplace_back(pdsch_chunk);
        trailing.start_symbol_index = run_start;
        trailing.num_of_symbols = static_cast<std::uint8_t>(sym_end - run_start);
    }
    return {};
}

/**
 * Emit standalone CSI-RS (no PDSCH overlap).
 *
 * BFP: one section per occupied symbol carrying the union of the symbol's
 * CDM-group RE masks on every flow of standalone_port_mask. Per-CDM-group
 * sections would repeat the symbol and over-deliver REs.
 *
 * MODCOMP: one section per CDM group with that group's remask and folded
 * logical-port bits.
 *
 * @param[in] cs CSI-RS descriptor (standalone vs per-CDM-group masks already resolved)
 * @param[out] output Destination chunk list
 * @return {} on success, or a capacity error from @c ensure_vector_capacity
 */
[[nodiscard]] std::error_code
emit_standalone_csirs(const CsiRsInfo &cs, std::vector<PrbChunk> &output) {
    auto sym_mask = cs.symbol_mask;
    while (sym_mask != 0) {
        const auto sym = static_cast<std::uint8_t>(std::countr_zero(sym_mask));
        const auto remaining_symbols =
                static_cast<unsigned>(sym_mask) & (static_cast<unsigned>(sym_mask) - 1U);
        sym_mask = static_cast<std::uint16_t>(remaining_symbols);

        if (cs.modcomp_enabled) {
            for (const auto &group : active_csirs_groups_for_symbol(cs, sym)) {
                if (group.port_mask == 0 || group.re_mask == 0) {
                    continue;
                }
                if (const auto ec = ensure_vector_capacity(output, "chunks")) {
                    return ec;
                }
                auto &chunk = output.emplace_back(PrbChunk{
                        .port_mask = group.port_mask,
                        .beam_mapping = cs.beam_mapping,
                        .rb_start = cs.rb_start,
                        .rb_size = cs.rb_size,
                        .re_mask = group.re_mask,
                        .bfw = {.static_prg_size = cs.bfw_prg_size,
                                .static_num_prgs = cs.bfw_num_prgs},
                        .start_symbol_index = sym,
                        .num_of_symbols = 1,
                        .channel_type = ChannelType::CsiRs,
                        .freq_density = cs.freq_density,
                });
                chunk.qam_order = QamOrder::Qpsk;
                chunk.beta = cs.beta;
            }
            continue;
        }

        const auto symbol_re_mask = symbol_local_re_mask(cs, sym);
        if (symbol_re_mask == 0) {
            continue;
        }

        if (const auto ec = ensure_vector_capacity(output, "chunks")) {
            return ec;
        }
        output.emplace_back(PrbChunk{
                .port_mask = cs.standalone_port_mask,
                .beam_mapping = cs.beam_mapping,
                .rb_start = cs.rb_start,
                .rb_size = cs.rb_size,
                .re_mask = symbol_re_mask,
                .bfw = {.static_prg_size = cs.bfw_prg_size, .static_num_prgs = cs.bfw_num_prgs},
                .start_symbol_index = sym,
                .num_of_symbols = 1,
                .channel_type = ChannelType::CsiRs,
                .freq_density = cs.freq_density,
        });
    }
    return {};
}

/// Does a chunk's symbol span include @p symbol?
[[nodiscard]] constexpr bool
chunk_covers_symbol(const PrbChunk &chunk, const std::uint8_t symbol) noexcept {
    return symbol >= chunk.start_symbol_index &&
           symbol < chunk.start_symbol_index + chunk.num_of_symbols;
}

/**
 * Emit CSI-RS sections for the PRBs inside the mux span that no PDSCH section
 * covers. One section per symbol-local flow group, so each flow carries one
 * RE mask. BFP precoding that adds antenna ports beyond the logical CDM map
 * (TRS row 1 is one logical port and several eAxC) uses the standalone port
 * mask and the symbol's union RE mask instead. MODCOMP stays per flow group.
 *
 * PDSCH allocations are per-UE, so one CSI-RS PRB range can overlap PDSCH on
 * some PRBs and none on others - a flow carrying PDSCH at the start of the range
 * still needs its own CSI-RS section further up the band. emit_mux_region only
 * pairs CSI-RS with the PDSCH chunk it was called for, so the remainder is
 * resolved here where every PDSCH chunk is visible.
 *
 * @param[in] entry CSI-RS mux entry with its resolved [mux_rb_start, mux_rb_end) span
 * @param[in] merged_pdsch All merged PDSCH chunks for the slot
 * @param[out] output Destination chunk list
 * @return {} on success, or a capacity error from @c ensure_vector_capacity
 */
// Inherently branchy low-level port-coverage emission logic.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
[[nodiscard]] std::error_code emit_csirs_uncovered_ports(
        const PdschCsiMuxContext::Entry &entry,
        std::span<const PrbChunk> merged_pdsch,
        std::vector<PrbChunk> &output) {
    const auto &cs = entry.info;
    const auto csirs_rb_end = static_cast<std::uint16_t>(cs.rb_start + cs.rb_size);
    const auto span_start = std::max(cs.rb_start, entry.mux_rb_start);
    const auto span_end = std::min(csirs_rb_end, entry.mux_rb_end);
    if (span_start >= span_end) {
        return {};
    }

    auto sym_mask = cs.symbol_mask;
    while (sym_mask != 0) {
        const auto symbol = static_cast<std::uint8_t>(std::countr_zero(sym_mask));
        const auto remaining_symbols =
                static_cast<unsigned>(sym_mask) & (static_cast<unsigned>(sym_mask) - 1U);
        sym_mask = static_cast<std::uint16_t>(remaining_symbols);
        const auto groups = active_csirs_groups_for_symbol(cs, symbol);
        std::uint64_t logical_port_mask{};
        for (const auto &group : groups) {
            logical_port_mask |= group.port_mask;
        }
        // Precoding can put the resource on more eAxC than the CDM map. Those
        // extra ports have no per-group section, so the gap is one BFP section
        // on standalone_port_mask. A mask that already matches the CDM groups
        // stays one section per group.
        const bool bfp_precoding_widens =
                !cs.modcomp_enabled && (cs.standalone_port_mask & ~logical_port_mask) != 0;
        const auto symbol_re_mask = symbol_local_re_mask(cs, symbol);

        // Walk the span in runs of constant PDSCH port coverage.
        auto rb_start = span_start;
        while (rb_start < span_end) {
            std::uint64_t covered_port_mask{};
            auto run_end = span_end;
            for (const auto &pdsch : merged_pdsch) {
                const auto pdsch_rb_end =
                        static_cast<std::uint16_t>(pdsch.rb_start + pdsch.rb_size);
                if (!chunk_covers_symbol(pdsch, symbol) || pdsch_rb_end <= rb_start ||
                    pdsch.rb_start >= span_end) {
                    continue;
                }
                if (pdsch.rb_start <= rb_start) {
                    covered_port_mask |= pdsch.port_mask;
                    run_end = std::min(run_end, pdsch_rb_end);
                } else {
                    run_end = std::min(run_end, pdsch.rb_start);
                }
            }

            if (!bfp_precoding_widens) {
                for (const auto &group : groups) {
                    const auto uncovered_port_mask = group.port_mask & ~covered_port_mask;
                    if (uncovered_port_mask == 0 || group.re_mask == 0) {
                        continue;
                    }
                    if (const auto ec = ensure_vector_capacity(output, "chunks")) {
                        return ec;
                    }
                    auto &chunk = output.emplace_back(PrbChunk{
                            .port_mask = uncovered_port_mask,
                            .beam_mapping = cs.beam_mapping,
                            .rb_start = rb_start,
                            .rb_size = static_cast<std::uint16_t>(run_end - rb_start),
                            .re_mask = group.re_mask,
                            .bfw = {.static_prg_size = cs.bfw_prg_size,
                                    .static_num_prgs = cs.bfw_num_prgs},
                            .start_symbol_index = symbol,
                            .num_of_symbols = 1,
                            .channel_type = ChannelType::CsiRs,
                            .freq_density = cs.freq_density,
                    });
                    if (cs.modcomp_enabled) {
                        chunk.qam_order = QamOrder::Qpsk;
                        chunk.beta = cs.beta;
                    }
                }
            } else if (symbol_re_mask != 0) {
                const auto uncovered_port_mask = cs.standalone_port_mask & ~covered_port_mask;
                if (uncovered_port_mask != 0) {
                    if (const auto ec = ensure_vector_capacity(output, "chunks")) {
                        return ec;
                    }
                    output.emplace_back(PrbChunk{
                            .port_mask = uncovered_port_mask,
                            .beam_mapping = cs.beam_mapping,
                            .rb_start = rb_start,
                            .rb_size = static_cast<std::uint16_t>(run_end - rb_start),
                            .re_mask = symbol_re_mask,
                            .bfw = {.static_prg_size = cs.bfw_prg_size,
                                    .static_num_prgs = cs.bfw_num_prgs},
                            .start_symbol_index = symbol,
                            .num_of_symbols = 1,
                            .channel_type = ChannelType::CsiRs,
                            .freq_density = cs.freq_density,
                    });
                }
            }
            rb_start = run_end;
        }
    }
    return {};
}

/// Process merged PDSCH allocations for CSI-RS overlaps
[[nodiscard]] std::error_code process_merged_pdsch_with_mux(
        std::span<const PrbChunk> merged_pdsch,
        PdschCsiMuxContext &ctx,
        std::vector<PrbChunk> &output) {
    for (const auto &chunk : merged_pdsch) {
        const auto [overlaps, error] = find_overlaps_for_chunk(chunk, ctx);
        if (error || !overlaps.has_any()) {
            if (const auto ec = ensure_vector_capacity(output, "chunks")) {
                return ec;
            }
            output.push_back(chunk);
            continue;
        }
        if (const auto ec = emit_pdsch_with_splits(chunk, overlaps, ctx, output); ec) {
            return ec;
        }
        for (const auto &ovl : std::span{overlaps.overlaps}.first(overlaps.count)) {
            auto &entry = ctx.entry(ovl.csirs_idx);
            entry.emitted = true;
            if (ovl.rb_start < entry.mux_rb_start) {
                entry.mux_rb_start = ovl.rb_start;
            }
            if (ovl.rb_end > entry.mux_rb_end) {
                entry.mux_rb_end = ovl.rb_end;
            }
        }
    }

    // The mux spans are final now, so CSI-RS flows without PDSCH coverage inside
    // them can be resolved against every PDSCH chunk at once.
    for (std::size_t c = 0; c < ctx.size(); ++c) {
        const auto &entry = ctx.entry(c);
        if (!entry.emitted || entry.info.csi_type == CsiRsType::Zp) {
            continue;
        }
        if (const auto ec = emit_csirs_uncovered_ports(entry, merged_pdsch, output)) {
            return ec;
        }
    }
    return {};
}

/**
 * Extract SSB PDU chunk
 *
 * Uses aerial::oran::calculate_ssb_symbol() from ssb_utils.hpp
 * to calculate start symbol from ssb_block_index per 3GPP TS 38.213 Table 4.1-1.
 *
 * @param[in] payload_ptr Pointer to payload data
 * @param[in] offset Current offset in payload
 * @param[in] ssb_case SSB case for symbol calculation
 * @param[in] ssb_subcarrier_spacing Explicit SSB subcarrier spacing for f0 normalization
 * @param[in] l_max Maximum SSB blocks per half-frame
 * @param[out] chunks Vector to append chunks into
 * @return Error code on failure
 */
[[nodiscard]] std::error_code extract_ssb_chunk(
        const std::uint8_t *payload_ptr,
        const std::size_t offset,
        const OranCPlaneConfig &config,
        const SsbCase ssb_case,
        const SubcarrierSpacing ssb_subcarrier_spacing,
        const std::uint8_t l_max,
        std::vector<PrbChunk> &chunks) {
    auto payload_span = make_const_buffer_span(payload_ptr, offset + sizeof(scf_fapi_ssb_pdu_t));
    const auto *ssb_pdu =
            assume_cast<const scf_fapi_ssb_pdu_t>(payload_span.subspan(offset).data());

    const SsbParams params{
            .ssb_case = ssb_case, .block_index = ssb_pdu->ssb_block_index, .l_max = l_max};

    const auto ssb_result = calculate_ssb_symbol(params);
    if (!ssb_result.has_value()) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Invalid SSB block index: {} (l_max={})",
                ssb_pdu->ssb_block_index,
                l_max);
        return make_error_code(OranErrc::InvalidSsbBlockIndex);
    }

    // Navigate to beamforming struct (SSB: pc_and_bf[0])
    const std::size_t bf_offset = offset + sizeof(scf_fapi_ssb_pdu_t);
    const auto *bf = assume_cast<const scf_fapi_tx_precoding_beamforming_t>(
            make_const_buffer_span(
                    payload_ptr, bf_offset + sizeof(scf_fapi_tx_precoding_beamforming_t))
                    .subspan(bf_offset)
                    .data());

    const auto precoding_resolution = resolve_precoding_ports(config, *bf);
    const PortMaskParams pm_params{
            .channel = ChannelType::Ssb,
            .section_mode = config.ru_config.section_mode,
            .num_antenna_ports = config.port_mask_config.num_ports(ChannelType::Ssb),
            .config = config.port_mask_config,
            .num_digital_bf_streams = bf->dig_bf_interfaces,
            .num_precoding_ports = precoding_resolution.ports,
    };

    const auto mask_result = calculate_port_mask(pm_params);
    if (!mask_result) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "SSB port mask calculation failed: {}",
                mask_result.error().message());
        return mask_result.error();
    }

    const auto ssb_beam_mapping = extract_dl_beam_mapping(
            *bf,
            config.port_mask_config.bf_enabled,
            *mask_result,
            config.port_mask_config.num_ports(ChannelType::Ssb),
            ChannelType::Ssb);

    static constexpr std::uint16_t SSB_BANDWIDTH_PRBS = 20;
    const auto normalized_ssb_f0 = normalize_ssb_f0(
            ssb_pdu->ssb_offset_point_a, ssb_pdu->ssb_subcarrier_offset, ssb_subcarrier_spacing);
    const auto non_modcomp_num_prbs = static_cast<std::uint16_t>(
            (config.port_mask_config.bf_enabled ? bf->prg_size : SSB_BANDWIDTH_PRBS) +
            (ssb_pdu->ssb_subcarrier_offset > 0 ? 1U : 0U));
    const PrbChunk base_chunk = make_base_ssb_chunk(BaseSsbChunkParams{
            .port_mask = *mask_result,
            .beam_mapping = ssb_beam_mapping,
            .normalized_ssb_f0 = normalized_ssb_f0,
            .non_modcomp_num_prbs = non_modcomp_num_prbs,
            .static_prg_size = bf->prg_size,
            .static_num_prgs = bf->num_prgs,
            .start_symbol = ssb_result->symbol_in_slot,
    });

    if (is_modulation_compression(config.ru_config.dl_compression_method)) {
        if (const auto ec = append_ssb_modcomp_chunks(
                    base_chunk, normalized_ssb_f0, compute_ssb_beta(ssb_pdu->beta_pss), chunks);
            ec) {
            return ec;
        }
    } else {
        if (const auto ec = ensure_vector_capacity(chunks, "chunks")) {
            return ec;
        }
        chunks.push_back(base_chunk);
    }

    return {};
}

/**
 * Extract PDCCH PDU chunk
 *
 * The PDCCH CORESET allocation is defined by freq_domain_resource bitmap
 * where each bit represents 6 RBs. Emits one C-plane section per used CCE/REG
 * run. A PDU with no DCIs emits one chunk covering the CORESET span. A PDU
 * that has DCIs but produces no used-CCE runs returns InvalidParameter.
 *
 * @param[in] payload_ptr Pointer to payload data
 * @param[in] offset Current offset in payload
 * @param[in] pdu_config_size Size of the PDCCH PDU config (excluding pdu_type/pdu_size)
 * @param[out] chunks Vector to append chunks into
 * @return Error code on failure
 */
[[nodiscard]] std::error_code extract_pdcch_chunk(
        const std::uint8_t *payload_ptr,
        std::size_t offset,
        std::size_t pdu_config_size,
        const OranCPlaneConfig &config,
        std::vector<PrbChunk> &chunks);

/**
 * Extract PDCCH chunks from UL_DCI.request
 *
 * UL_DCI.request contains PDCCH PDUs for UL grants. Each PDU uses the same
 * scf_fapi_pdcch_pdu_t structure as DL_TTI.request, so we reuse extract_pdcch_chunk().
 */
[[nodiscard]] std::error_code extract_pdcch_chunks_from_ul_dci(
        const scf_fapi_ul_dci_t &request,
        const std::size_t body_len,
        const OranCPlaneConfig &config,
        std::vector<PrbChunk> &chunks) {
    if (request.num_pdus == 0) {
        return {};
    }

    static constexpr std::size_t REQUEST_HEADER_SIZE =
            offsetof(scf_fapi_ul_dci_t, payload) - sizeof(scf_fapi_body_header_t);
    if (body_len < REQUEST_HEADER_SIZE) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "UL_DCI body length {} too small for request header (minimum {})",
                body_len,
                REQUEST_HEADER_SIZE);
        return OranErrc::PduPayloadOutOfBounds;
    }
    const std::size_t payload_size = body_len - REQUEST_HEADER_SIZE;
    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-array-to-pointer-decay,hicpp-no-array-decay)
    const auto *payload_ptr = request.payload;
    std::size_t offset{};

    for (std::uint8_t pdu_idx = 0; pdu_idx < request.num_pdus; ++pdu_idx) {
        if (offset + PDU_HEADER_SIZE > payload_size) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "UL_DCI PDU header at offset {} exceeds payload bounds",
                    offset);
            return OranErrc::PduPayloadOutOfBounds;
        }

        std::uint16_t pdu_size{};
        auto header_span = make_const_buffer_span(payload_ptr, offset + PDU_HEADER_SIZE);
        std::memcpy(
                &pdu_size,
                header_span.subspan(offset + sizeof(std::uint16_t)).data(),
                sizeof(std::uint16_t));

        if (offset + pdu_size > payload_size) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "UL_DCI PDU at offset {} exceeds payload bounds",
                    offset);
            return OranErrc::PduPayloadOutOfBounds;
        }

        if (pdu_size < PDU_HEADER_SIZE + sizeof(scf_fapi_pdcch_pdu_t)) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "UL_DCI PDCCH PDU {} too small (size {} < minimum {})",
                    pdu_idx + 1,
                    pdu_size,
                    PDU_HEADER_SIZE + sizeof(scf_fapi_pdcch_pdu_t));
            return OranErrc::PduPayloadOutOfBounds;
        }

        // UL_DCI PDUs are always PDCCH - reuse existing extraction
        const std::size_t config_offset = offset + PDU_HEADER_SIZE;
        if (const auto ec = extract_pdcch_chunk(
                    payload_ptr,
                    config_offset,
                    static_cast<std::size_t>(pdu_size) - PDU_HEADER_SIZE,
                    config,
                    chunks);
            ec) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "UL_DCI PDCCH PDU {} extraction failed: {}",
                    pdu_idx + 1,
                    ec.message());
            return ec;
        }
        offset += pdu_size;
    }
    return {};
}

/// Total byte size of scf_fapi_tx_precoding_beamforming_t including variable-length arrays.
/// When dig_bf_interfaces == 0, the L2 does not encode per-PRG beam indices, so only the
/// fixed header (num_prgs + prg_size + dig_bf_interfaces) is present.
[[nodiscard]] std::size_t
compute_tx_precoding_beamforming_size(const scf_fapi_tx_precoding_beamforming_t &bf) noexcept {
    const std::size_t header =
            sizeof(bf.num_prgs) + sizeof(bf.prg_size) + sizeof(bf.dig_bf_interfaces);
    if (bf.dig_bf_interfaces == 0) {
        return header;
    }
    return header + static_cast<std::size_t>(bf.num_prgs) *
                            (1 + static_cast<std::size_t>(bf.dig_bf_interfaces)) *
                            sizeof(std::uint16_t);
}

/// One parsed FAPI DL DCI: CCE allocation plus C-plane radio used to stamp/merge.
struct ParsedPdcchDci final {
    PdcchDciCceAlloc cce{};
    BeamMapping beam_mapping{};
    std::uint64_t port_mask{};
    std::uint16_t prg_size{};
    std::uint16_t num_prgs{};
    std::uint8_t dig_bf_interfaces{};
    std::uint16_t pmi_idx{};
    std::optional<float> beta;
};

[[nodiscard]] tl::expected<std::uint64_t, std::error_code> pdcch_port_mask(
        const OranCPlaneConfig &config,
        const std::uint8_t dig_bf_streams,
        const std::uint8_t precoding_ports) {
    const PortMaskParams pm_params{
            .channel = ChannelType::Pdcch,
            .section_mode = config.ru_config.section_mode,
            .num_antenna_ports = config.port_mask_config.num_ports(ChannelType::Pdcch),
            .config = config.port_mask_config,
            .num_digital_bf_streams = dig_bf_streams,
            .num_precoding_ports = precoding_ports,
    };
    return calculate_port_mask(pm_params);
}

[[nodiscard]] std::optional<float>
pdcch_beta_from_bf(const scf_fapi_tx_precoding_beamforming_t &bf, const OranCPlaneConfig &config) {
    if (!is_modulation_compression(config.ru_config.dl_compression_method)) {
        return std::nullopt;
    }
    const auto bf_size = compute_tx_precoding_beamforming_size(bf);
    const auto required_size = bf_size + sizeof(scf_fapi_pdcch_tx_power_info_t);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
    const auto *dci_payload_base = reinterpret_cast<const std::uint8_t *>(&bf);
    const auto *pdcch_pwr_info = assume_cast<const scf_fapi_pdcch_tx_power_info_t>(
            make_const_buffer_span(dci_payload_base, required_size).subspan(bf_size).data());
#ifdef SCF_FAPI_10_04
    const auto pco_raw = pdcch_pwr_info->power_control_offset_ss_profile_nr;
#else
    const auto pco_raw = pdcch_pwr_info->power_control_offset_ss;
#endif
    if (config.fapi_version == FapiVersion::Scfv1004) {
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)
        return std::pow(10.0F, static_cast<float>(pco_raw) / 20.0F);
    }
    return compute_pdcch_beta(static_cast<std::uint8_t>(pco_raw));
}

[[nodiscard]] std::error_code fill_pdcch_dci_radio(
        ParsedPdcchDci &out,
        const scf_fapi_tx_precoding_beamforming_t *bf,
        const OranCPlaneConfig &config,
        const std::uint64_t fallback_port_mask) {
    out.port_mask = fallback_port_mask;
    if (bf == nullptr) {
        return {};
    }
    out.dig_bf_interfaces = bf->dig_bf_interfaces;
    out.prg_size = bf->prg_size;
    out.num_prgs = bf->num_prgs;
    out.pmi_idx = (bf->dig_bf_interfaces == 0U) ? 0U : extract_pmi_idx(*bf);
    const auto precoding_ports = resolve_precoding_ports(config, *bf).ports;
    const auto mask = pdcch_port_mask(config, bf->dig_bf_interfaces, precoding_ports);
    if (!mask) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "PDCCH DCI port mask calculation failed: {}",
                mask.error().message());
        return mask.error();
    }
    out.port_mask = *mask;
    out.beam_mapping = extract_dl_beam_mapping(
            *bf,
            config.port_mask_config.bf_enabled,
            out.port_mask,
            config.port_mask_config.num_ports(ChannelType::Pdcch),
            ChannelType::Pdcch);
    out.beta = pdcch_beta_from_bf(*bf, config);
    return {};
}

/// Walk packed FAPI DL DCIs once and fill CCE + radio. Stops if the DCI
/// beamforming header, power info, or payload header is not present.
[[nodiscard]] tl::expected<std::uint8_t, std::error_code> parse_pdcch_dcis(
        const std::uint8_t *payload_ptr,
        const std::size_t dci_region_offset,
        const std::size_t dci_region_bytes,
        const std::uint16_t num_dl_dci,
        const OranCPlaneConfig &config,
        const std::uint64_t fallback_port_mask,
        const std::span<ParsedPdcchDci> out) {
    static constexpr std::uint16_t MAX_DCI_PAYLOAD_BITS = 160;
    static constexpr auto K_BF_HEADER_SIZE = sizeof(scf_fapi_tx_precoding_beamforming_t);

    if ((payload_ptr == nullptr) || out.empty() || (num_dl_dci == 0) ||
        (dci_region_bytes < sizeof(scf_fapi_dl_dci_t))) {
        return 0;
    }

    const auto max_dcis = std::min(
            {static_cast<std::size_t>(num_dl_dci), out.size(), MAX_PDCCH_DCIS_PER_CORESET});
    std::size_t cursor = 0;
    std::uint8_t n_dcis = 0;
    auto dci_fallback_mask = fallback_port_mask;
    for (std::size_t i = 0; i < max_dcis; ++i) {
        if ((cursor + sizeof(scf_fapi_dl_dci_t)) > dci_region_bytes) {
            break;
        }
        const auto dci_abs = dci_region_offset + cursor;
        const auto *dci = assume_cast<const scf_fapi_dl_dci_t>(
                make_const_buffer_span(payload_ptr, dci_abs + sizeof(scf_fapi_dl_dci_t))
                        .subspan(dci_abs)
                        .data());
        if ((dci == nullptr) ||
            ((cursor + sizeof(scf_fapi_dl_dci_t) + K_BF_HEADER_SIZE) > dci_region_bytes)) {
            break;
        }
        // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-array-to-pointer-decay,hicpp-no-array-decay)
        const auto *bf = assume_cast<const scf_fapi_tx_precoding_beamforming_t>(dci->payload);
        if (bf == nullptr) {
            break;
        }
        const auto bf_size = compute_tx_precoding_beamforming_size(*bf);
        const auto radio_bytes =
                sizeof(scf_fapi_dl_dci_t) + bf_size + sizeof(scf_fapi_pdcch_tx_power_info_t);
        if ((cursor + radio_bytes) > dci_region_bytes) {
            break;
        }
        auto &parsed = out[n_dcis];
        parsed = ParsedPdcchDci{
                .cce =
                        PdcchDciCceAlloc{
                                .cce_index = dci->cce_index,
                                .aggregation_level = dci->aggregation_level},
                .beta = std::nullopt,
        };
        if (const auto ec = fill_pdcch_dci_radio(parsed, bf, config, dci_fallback_mask); ec) {
            return tl::unexpected(ec);
        }
        if (n_dcis == 0) {
            dci_fallback_mask = parsed.port_mask;
        }
        ++n_dcis;

        auto skip = radio_bytes;
        const auto after_power = cursor + skip;
        if ((after_power + sizeof(scf_fapi_pdcch_dci_payload_t)) > dci_region_bytes) {
            break;
        }
        const auto payload_abs = dci_region_offset + after_power;
        const auto *dci_payload = assume_cast<const scf_fapi_pdcch_dci_payload_t>(
                make_const_buffer_span(
                        payload_ptr, payload_abs + sizeof(scf_fapi_pdcch_dci_payload_t))
                        .subspan(payload_abs)
                        .data());
        const auto bits = dci_payload->payload_size_bits;
        if (bits > MAX_DCI_PAYLOAD_BITS) {
            break;
        }
        static constexpr std::size_t BITS_PER_BYTE = 8U;
        skip += sizeof(scf_fapi_pdcch_dci_payload_t) +
                ((static_cast<std::size_t>(bits) + BITS_PER_BYTE - 1U) / BITS_PER_BYTE);
        if ((cursor + skip) > dci_region_bytes) {
            break;
        }
        cursor += skip;
    }
    return n_dcis;
}

/**
 * Adjacent runs merge when every field stamped on the Type-1 section matches.
 *
 * Beam presence is checked on both sides: a beam-bearing DCI next to a
 * zero-stream DCI stays split. Beta and PRG layout are compared so a merged
 * section cannot apply the first DCI's radio to later PRBs.
 *
 * @param[in] current Current DCI radio metadata
 * @param[in] next Next DCI radio metadata
 * @param[in] config ORAN C-plane configuration
 * @return true if the runs can merge, false if they stay split
 */
[[nodiscard]] bool pdcch_section_radio_matches(
        const ParsedPdcchDci &current, const ParsedPdcchDci &next, const OranCPlaneConfig &config) {
    const bool current_beams_present =
            config.port_mask_config.bf_enabled && (current.dig_bf_interfaces != 0U);
    const bool next_beams_present =
            config.port_mask_config.bf_enabled && (next.dig_bf_interfaces != 0U);
    const bool beams_match =
            (current_beams_present == next_beams_present) &&
            (!current_beams_present || ((current.dig_bf_interfaces == next.dig_bf_interfaces) &&
                                        (current.beam_mapping == next.beam_mapping)));
    const bool prev_prcd = config.port_mask_config.precoding_enabled && (current.pmi_idx != 0U);
    const bool next_prcd = config.port_mask_config.precoding_enabled && (next.pmi_idx != 0U);
    const bool pmi_match =
            (prev_prcd == next_prcd) && ((!prev_prcd) || (current.pmi_idx == next.pmi_idx));
    const bool emitted_radio_match =
            (current.port_mask == next.port_mask) && (current.beta == next.beta) &&
            (current.prg_size == next.prg_size) && (current.num_prgs == next.num_prgs);
    return beams_match && pmi_match && emitted_radio_match;
}

// Inherently branchy low-level PDCCH PDU parsing logic.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
[[nodiscard]] std::error_code extract_pdcch_chunk(
        const std::uint8_t *payload_ptr,
        const std::size_t offset,
        const std::size_t pdu_config_size,
        const OranCPlaneConfig &config,
        std::vector<PrbChunk> &chunks) {
    auto payload_span = make_const_buffer_span(payload_ptr, offset + sizeof(scf_fapi_pdcch_pdu_t));
    const auto *pdcch_pdu =
            assume_cast<const scf_fapi_pdcch_pdu_t>(payload_span.subspan(offset).data());

    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-array-to-pointer-decay,hicpp-no-array-decay)
    const std::array<std::uint8_t, CORESET_FREQ_BITMAP_BYTES> freq_bitmap{
            pdcch_pdu->freq_domain_resource[0],
            pdcch_pdu->freq_domain_resource[1],
            pdcch_pdu->freq_domain_resource[2],
            pdcch_pdu->freq_domain_resource[3],
            pdcch_pdu->freq_domain_resource[4],
            pdcch_pdu->freq_domain_resource[5]};
    const auto coreset_result = parse_coreset_bitmap(freq_bitmap, pdcch_pdu->bwp.bwp_start);
    if (!coreset_result) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "PDCCH CORESET bitmap is empty (no bits set)");
        return make_error_code(OranErrc::InvalidPrbAllocationRbSizeZero);
    }

    if (const auto ec = validate_prb_allocation(
                coreset_result->rb_size, pdcch_pdu->duration_sym, pdcch_pdu->start_sym_index);
        ec) {
        return ec;
    }

    std::array<ParsedPdcchDci, MAX_PDCCH_DCIS_PER_CORESET> dcis{};
    std::uint8_t n_dcis = 0;
    std::array<CoresetPrbRun, MAX_PDCCH_PRB_RUNS> prb_runs{};
    std::size_t n_runs = 0;
    if ((pdcch_pdu->num_dl_dci > 0) && (pdu_config_size > sizeof(scf_fapi_pdcch_pdu_t))) {
        const auto dci_region_offset = offset + sizeof(scf_fapi_pdcch_pdu_t);
        const auto dci_region_bytes = pdu_config_size - sizeof(scf_fapi_pdcch_pdu_t);
        const auto parsed = parse_pdcch_dcis(
                payload_ptr,
                dci_region_offset,
                dci_region_bytes,
                pdcch_pdu->num_dl_dci,
                config,
                std::uint64_t{0},
                std::span<ParsedPdcchDci>{dcis.data(), dcis.size()});
        if (!parsed) {
            return parsed.error();
        }
        n_dcis = *parsed;
    }

    std::uint64_t no_dci_mask = 0;
    if (n_dcis != pdcch_pdu->num_dl_dci) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "PDCCH PDU declared {} DCIs, parsed {}",
                pdcch_pdu->num_dl_dci,
                n_dcis);
        return make_error_code(OranErrc::InvalidParameter);
    }
    if (n_dcis == 0) {
        const auto default_mask = pdcch_port_mask(config, 0, 0);
        if (!default_mask) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "PDCCH port mask calculation failed: {}",
                    default_mask.error().message());
            return default_mask.error();
        }
        no_dci_mask = *default_mask;
        prb_runs.at(0) = CoresetPrbRun{
                .rb_start = coreset_result->rb_start, .rb_size = coreset_result->rb_size};
        n_runs = 1;
    } else {
        std::array<PdcchDciCceAlloc, MAX_PDCCH_DCIS_PER_CORESET> cces{};
        for (std::uint8_t i = 0; i < n_dcis; ++i) {
            cces.at(i) = dcis.at(i).cce;
        }
        n_runs = map_used_cces_to_prb_runs(
                CoresetCceMapParams{
                        .freq_domain_resource = freq_bitmap,
                        .bwp_start = pdcch_pdu->bwp.bwp_start,
                        .n_sym = pdcch_pdu->duration_sym,
                        .bundle_size = pdcch_pdu->reg_bundle_size,
                        .interleaver_size = pdcch_pdu->interleaver_size,
                        .cce_reg_mapping_type = pdcch_pdu->cce_reg_mapping_type,
                        .shift_index = pdcch_pdu->shift_index},
                std::span<const PdcchDciCceAlloc>{cces.data(), n_dcis},
                std::span<CoresetPrbRun>{prb_runs.data(), prb_runs.size()});
        std::size_t n_merged = 0;
        for (std::size_t i = 0; i < n_runs; ++i) {
            const auto &cur = prb_runs.at(i);
            if (n_merged > 0) {
                auto &prev = prb_runs.at(n_merged - 1U);
                const bool contiguous =
                        (static_cast<std::uint32_t>(prev.rb_start) + prev.rb_size) == cur.rb_start;
                const bool same_radio =
                        (prev.dci_index == cur.dci_index) ||
                        ((prev.dci_index < n_dcis) && (cur.dci_index < n_dcis) &&
                         pdcch_section_radio_matches(
                                 dcis.at(prev.dci_index), dcis.at(cur.dci_index), config));
                if (contiguous && same_radio) {
                    prev.rb_size = static_cast<std::uint16_t>(
                            static_cast<std::uint32_t>(prev.rb_size) + cur.rb_size);
                    continue;
                }
            }
            if (n_merged != i) {
                prb_runs.at(n_merged) = cur;
            }
            ++n_merged;
        }
        n_runs = n_merged;
        if (n_runs == 0) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "PDCCH used-CCE mapping produced no Type-1 runs");
            return make_error_code(OranErrc::InvalidParameter);
        }
    }

    if (const auto ec = ensure_vector_capacity(chunks, n_runs, "chunks")) {
        return ec;
    }

    const ParsedPdcchDci *fallback = (n_dcis > 0) ? &dcis.at(0) : nullptr;
    for (std::size_t run_idx = 0; run_idx < n_runs; ++run_idx) {
        const auto &run = prb_runs.at(run_idx);
        if (const auto ec = validate_prb_allocation(
                    run.rb_size, pdcch_pdu->duration_sym, pdcch_pdu->start_sym_index);
            ec) {
            return ec;
        }
        const ParsedPdcchDci *dci =
                ((n_dcis > 0) && (run.dci_index < n_dcis)) ? &dcis.at(run.dci_index) : fallback;
        auto &pdcch_chunk = chunks.emplace_back(PrbChunk{
                .port_mask = (dci != nullptr) ? dci->port_mask : no_dci_mask,
                .beam_mapping = (dci != nullptr) ? dci->beam_mapping : BeamMapping{},
                .rb_start = run.rb_start,
                .rb_size = run.rb_size,
                .re_mask = RE_MASK_ALL_RES,
                .bfw = {.static_prg_size = (dci != nullptr) ? dci->prg_size : std::uint16_t{},
                        .static_num_prgs = (dci != nullptr) ? dci->num_prgs : std::uint16_t{}},
                .start_symbol_index = pdcch_pdu->start_sym_index,
                .num_of_symbols = pdcch_pdu->duration_sym,
                .channel_type = ChannelType::Pdcch,
        });
        if ((dci != nullptr) && dci->beta.has_value()) {
            pdcch_chunk.qam_order = QamOrder::Qpsk;
            pdcch_chunk.beta = *dci->beta;
        }
    }

    return {};
}

/**
 * Validates timing consistency between DL_TTI and UL_DCI requests.
 * @return Success if timing matches or one request is empty, SlotTimingMismatch otherwise.
 */
[[nodiscard]] std::error_code validate_dl_ul_dci_timing(
        const scf_fapi_dl_tti_req_t &dl_request, const scf_fapi_ul_dci_t &ul_dci_request) {
    if (dl_request.num_pdus > 0 && ul_dci_request.num_pdus > 0) {
        if (dl_request.sfn != ul_dci_request.sfn || dl_request.slot != ul_dci_request.slot) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "Slot timing mismatch: DL_TTI SFN={} slot={}, UL_DCI SFN={} slot={}",
                    dl_request.sfn,
                    dl_request.slot,
                    ul_dci_request.sfn,
                    ul_dci_request.slot);
            return OranErrc::SlotTimingMismatch;
        }
    }
    return {};
}

/// Process a single CSI-RS PDU, appending its info to the mux context.
[[nodiscard]] std::error_code process_csirs_pdu(
        const std::uint8_t *payload_ptr,
        const std::size_t config_offset,
        [[maybe_unused]] const std::uint8_t pdu_idx,
        const OranCPlaneConfig &config,
        PdschCsiMuxContext &ctx) {
    auto csirs_span =
            make_const_buffer_span(payload_ptr, config_offset + sizeof(scf_fapi_csi_rsi_pdu_t));
    const auto *csirs_pdu =
            assume_cast<const scf_fapi_csi_rsi_pdu_t>(csirs_span.subspan(config_offset).data());

    // ZP CSI-RS carries no signal but must still rate-match PDSCH via the
    // mux overlap path, so we still populate the mux context. Standalone emission
    // is suppressed downstream by CsiRsType::Zp.
    const auto csi_type = static_cast<CsiRsType>(csirs_pdu->csi_type);

    if (ctx.full()) {
        NVLOGW_FMT(
                log_tag::CPLANE,
                "Too many CSI-RS PDUs: {} exceeds MAX_CSIRS={}",
                ctx.size() + 1,
                MAX_CSIRS);
        return OranErrc::TooManyCsiRs;
    }

    const CsiRsParams params{
            .row = csirs_pdu->row,
            .freq_domain = csirs_pdu->freq_domain,
            .symb_l0 = csirs_pdu->sym_l0,
            .symb_l1 = csirs_pdu->sym_l1};

    const auto csirs_result = compute_csi_rs_re_mask(params);
    if (!csirs_result.has_value()) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Invalid CSI-RS config: row={}",
                csirs_pdu->row);
        return OranErrc::InvalidCsiRsConfig;
    }

    // Compute per-port (symbol, RE mask) map for standalone emission
    const auto port_map = compute_csi_rs_port_map(params);
    if (!port_map.has_value()) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "CSI-RS PDU {}: port map failed, row={}",
                pdu_idx,
                csirs_pdu->row);
        return OranErrc::InvalidCsiRsConfig;
    }

    const auto freq_density = static_cast<CsiRsFreqDensity>(
            static_cast<std::uint8_t>(csirs_pdu->freq_density) & 0x03U);

    const auto &bf = csirs_pdu->pc_and_bf;

    const auto num_dl_flows = config.port_mask_config.num_dl_ports;
    if (num_dl_flows == 0) {
        return OranErrc::InvalidNumAntennaPorts;
    }

    // ZP CSI-RS has no C-plane section. It only punctures PDSCH, and FAPI may
    // advertise dig_bf_interfaces == 0 for that PDU. Building a standalone port
    // mask would reject a legal encoding (regular MIMO, beamforming on).
    std::uint64_t standalone_port_mask = 0;
    BeamMapping csirs_beam_mapping{};
    if (csi_type != CsiRsType::Zp) {
        // Standalone CSI-RS occupies the same eAxC flows as any other DL channel: under
        // digital beamforming every BF interface carries the beamformed resource, so the
        // mask follows the shared precoding > BF-streams > csirs_num_ports policy rather
        // than the logical port map. Massive-MIMO CSI-RS with dig_bf_interfaces == 0
        // falls back to the logical port count inside that policy (legacy num_ap_indices).
        const auto csirs_precoding_ports = resolve_precoding_ports(config, bf).ports;
        const PortMaskParams csirs_pm_params{
                .channel = ChannelType::CsiRs,
                .section_mode = config.ru_config.section_mode,
                .num_antenna_ports = config.port_mask_config.num_ports(ChannelType::CsiRs),
                .config = config.port_mask_config,
                .num_digital_bf_streams = bf.dig_bf_interfaces,
                .num_precoding_ports = csirs_precoding_ports,
                .csirs_num_ports = port_map->num_ports,
        };
        const auto csirs_mask_result = calculate_port_mask(csirs_pm_params);
        if (!csirs_mask_result) {
            return csirs_mask_result.error();
        }
        standalone_port_mask = *csirs_mask_result;
        // Rows can declare more logical ports than the cell has DL eAxC (e.g. 32-port rows on
        // 16 flows), so clamp to the flows that actually exist -- the same bound the folded
        // mask gets from fold_csi_rs_port_to_flow.
        standalone_port_mask &= port_mask_n_bits(num_dl_flows);

        csirs_beam_mapping = extract_dl_beam_mapping(
                bf,
                config.port_mask_config.bf_enabled,
                standalone_port_mask,
                config.port_mask_config.num_ports(ChannelType::CsiRs),
                ChannelType::CsiRs);
    }

    // Fill the new entry in place: CsiRsInfo is large, so building it locally and
    // copying it in would dominate the per-PDU cost. Every check that can fail is
    // above, so the entry is never left half-filled.
    auto &entry = ctx.append_csirs(csirs_pdu->start_rb, csirs_pdu->num_of_rbs);
    auto &csirs_info = entry.info;
    csirs_info.rb_start = csirs_pdu->start_rb;
    csirs_info.rb_size = csirs_pdu->num_of_rbs;
    csirs_info.re_mask = csirs_result->combined_re_mask;
    csirs_info.symbol_mask = csirs_result->symbol_mask;
    csirs_info.freq_density = freq_density;
    // Fold the port map to flow space and build symbol-local groups once. The mux
    // path consumes the precomputed groups instead of rescanning raw CSI-RS
    // port maps for every PDSCH overlap.
    csirs_info.port_mask =
            populate_active_csirs_groups(csirs_info.symbol_port_groups, *port_map, num_dl_flows);
    csirs_info.standalone_port_mask = standalone_port_mask;
    csirs_info.num_cdm_groups = csirs_result->num_cdm_groups;
    csirs_info.cdm_groups = csirs_result->cdm_groups;
    csirs_info.beam_mapping = csirs_beam_mapping;
    csirs_info.csi_type = csi_type;
    csirs_info.bfw_prg_size = bf.prg_size;
    csirs_info.bfw_num_prgs = bf.num_prgs;

    if (is_modulation_compression(config.ru_config.dl_compression_method)) {
        csirs_info.beta = compute_csirs_beta(csirs_pdu->tx_power.power_control_offset_ss);
        csirs_info.modcomp_enabled = true;
    }

    return {};
}

struct PrbBounds {
    std::uint16_t rb_start{};
    std::uint16_t rb_size{};
};

[[nodiscard]] tl::expected<PrbBounds, std::error_code>
prb_bounds(std::span<const PrbChunk> chunks) {
    if (chunks.empty()) {
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }

    std::uint16_t first = chunks.front().rb_start;
    auto last = static_cast<std::uint16_t>(chunks.front().rb_start + chunks.front().rb_size);

    for (const auto &chunk : chunks.subspan(1)) {
        first = std::min(first, chunk.rb_start);
        last = std::max<std::uint16_t>(
                last, static_cast<std::uint16_t>(chunk.rb_start + chunk.rb_size));
    }

    return PrbBounds{.rb_start = first, .rb_size = static_cast<std::uint16_t>(last - first)};
}

struct PdschProcessParams final {
    const std::uint8_t *payload_ptr{};
    std::size_t config_offset{};
    std::uint8_t pdu_idx{};
    std::uint16_t pdsch_ordinal{};
};

struct PdschDynamicBfwSelection final {
    bool suppress_ext11{};
    std::optional<std::uint16_t> source_index;
};

[[nodiscard]] tl::expected<PdschDynamicBfwSelection, std::error_code> select_pdsch_dynamic_bfw(
        const OranCPlaneConfig &config,
        BfwSlotState &bfw,
        const std::uint16_t pdsch_ordinal,
        const scf_fapi_pdsch_pdu_t &pdsch_base,
        const scf_fapi_pdsch_pdu_end_t &pdsch_end,
        const scf_fapi_tx_precoding_beamforming_t &bf,
        const PrbBounds &allocation_bounds,
        const std::uint64_t port_mask) {
    if (config.port_mask_config.mimo_mode != MimoMode::MassiveMimo || bf.dig_bf_interfaces != 0) {
        return PdschDynamicBfwSelection{};
    }

    if (config.bfw_slot.completion_records.empty()) {
        // No completed BFW record: omit ext11 for this PDSCH, keep the slot.
        return PdschDynamicBfwSelection{.suppress_ext11 = true, .source_index = std::nullopt};
    }

    auto source_index = append_dynamic_bfw_source_descriptor(
            config.bfw_slot.completion_records,
            bfw,
            DynamicBfwDescriptorRequest{
                    .target_pdu_index = pdsch_ordinal,
                    .rnti = pdsch_base.rnti,
                    .rb_start = allocation_bounds.rb_start,
                    .rb_size = allocation_bounds.rb_size,
                    .num_layers = pdsch_end.num_of_layers,
                    .start_symbol = pdsch_end.start_sym_index,
                    .num_symbols = pdsch_end.num_symbols,
                    .port_mask = port_mask});
    if (!source_index) {
        // Mixed static+dynamic UEG: CVI for other UEs must not drop this PDSCH.
        // Same policy as an empty previous-slot table — omit Ext11, keep the slot.
        if (source_index.error() == OranErrc::DynamicBfwCompletionRecordNotFound) {
            return PdschDynamicBfwSelection{.suppress_ext11 = true, .source_index = std::nullopt};
        }
        return tl::unexpected(source_index.error());
    }
    return PdschDynamicBfwSelection{.source_index = *source_index};
}

[[nodiscard]] std::error_code
validate_dynamic_chunk_bounds(const PrbChunk &chunk, const DynamicBfwSource &source) {
    if (chunk.rb_start < source.start_prb ||
        chunk.rb_start + chunk.rb_size > source.start_prb + source.num_prbs) {
        return make_error_code(OranErrc::InvalidParameter);
    }
    return {};
}

[[nodiscard]] std::error_code apply_pdsch_bfw_metadata(
        std::span<PrbChunk> chunks,
        const scf_fapi_tx_precoding_beamforming_t &bf,
        const BfwSlotState &bfw,
        const PdschDynamicBfwSelection &dynamic_bfw) {
    for (auto &chunk : chunks) {
        if (dynamic_bfw.suppress_ext11) {
            chunk.bfw.static_prg_size = 0;
            chunk.bfw.static_num_prgs = 0;
        } else {
            // Always carry PRG geometry from the BF PDU for ext11 / PRG-aligned splitting.
            chunk.bfw.static_prg_size = bf.prg_size;
            chunk.bfw.static_num_prgs = bf.num_prgs;
        }

        if (dynamic_bfw.source_index.has_value()) {
            const auto source_index = *dynamic_bfw.source_index;
            const auto &source = bfw.dynamic_source_descriptors[source_index];
            if (const auto ec = validate_dynamic_chunk_bounds(chunk, source)) {
                return ec;
            }
            chunk.bfw.set_scalar_dynamic_source(source_index, source);
        }
    }
    return {};
}

/// Process a single PDSCH PDU, writing allocations directly into the output span.
/// @return Number of chunks written, or error.
// Inherently branchy low-level PDSCH PDU parsing logic.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
[[nodiscard]] std::error_code process_pdsch_pdu(
        const PdschProcessParams &params,
        const OranCPlaneConfig &config,
        BfwSlotState &bfw,
        std::vector<PrbChunk> &output) {
    auto base_span = make_const_buffer_span(
            params.payload_ptr, params.config_offset + sizeof(scf_fapi_pdsch_pdu_t));
    const auto *pdsch_base =
            assume_cast<const scf_fapi_pdsch_pdu_t>(base_span.subspan(params.config_offset).data());

    if (pdsch_base->num_codewords > 1) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "PDSCH PDU with {} codewords not supported (max 1)",
                pdsch_base->num_codewords);
        return make_error_code(OranErrc::MultipleCodewordsNotSupported);
    }

    const std::size_t codewords_size =
            static_cast<std::size_t>(pdsch_base->num_codewords) * sizeof(scf_fapi_pdsch_codeword_t);
    const std::size_t end_offset =
            params.config_offset + sizeof(scf_fapi_pdsch_pdu_t) + codewords_size;
    auto end_span = make_const_buffer_span(
            params.payload_ptr, end_offset + sizeof(scf_fapi_pdsch_pdu_end_t));
    const auto *pdsch_end =
            assume_cast<const scf_fapi_pdsch_pdu_end_t>(end_span.subspan(end_offset).data());

    const PrbChunk base{
            .port_mask = PORT_MASK_ALL_PORTS,
            .rb_start = 0,
            .rb_size = 0,
            .re_mask = RE_MASK_ALL_RES,
            .start_symbol_index = pdsch_end->start_sym_index,
            .num_of_symbols = pdsch_end->num_symbols,
            .channel_type = ChannelType::Pdsch,
    };
    const auto old_size = output.size();
    const auto extract_result = extract_prb_allocation(
            pdsch_end->resource_alloc,
            std::span{&pdsch_end->rb_bitmap[0], RA_TYPE0_BITMAP_SIZE},
            pdsch_base->bwp.bwp_start,
            base,
            pdsch_end->rb_start,
            pdsch_end->rb_size,
            output,
            "pdsch_chunks");
    if (!extract_result.has_value()) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "PDSCH PDU {} PRB allocation extraction failed: {}",
                params.pdu_idx,
                get_error_name(extract_result.error()));
        return extract_result.error();
    }

    std::size_t bf_offset = end_offset + sizeof(scf_fapi_pdsch_pdu_end_t);
    if (pdsch_has_ptrs(pdsch_base->pdu_bitmap)) {
        bf_offset += sizeof(scf_fapi_pdsch_ptrs_t);
    }
    const auto *bf = assume_cast<const scf_fapi_tx_precoding_beamforming_t>(
            make_const_buffer_span(
                    params.payload_ptr, bf_offset + sizeof(scf_fapi_tx_precoding_beamforming_t))
                    .subspan(bf_offset)
                    .data());

    const auto precoding_resolution = resolve_precoding_ports(config, *bf);
    const PortMaskParams pm_params{
            .channel = ChannelType::Pdsch,
            .section_mode = config.ru_config.section_mode,
            .num_antenna_ports = config.port_mask_config.num_ports(ChannelType::Pdsch),
            .config = config.port_mask_config,
            .num_digital_bf_streams = bf->dig_bf_interfaces,
            .dmrs_ports = pdsch_end->dmrs_ports,
            .scid = pdsch_end->sc_id,
            .rnti = pdsch_base->rnti,
            .num_layers = pdsch_end->num_of_layers,
            .num_precoding_ports = precoding_resolution.ports,
            .precoding_fallback_without_ports = precoding_resolution.fallback_without_ports,
    };

    const auto mask_result = calculate_port_mask(pm_params);
    if (!mask_result) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "PDSCH PDU {} port mask failed: {} | dmrs_ports=0x{:x} scid={} rnti=0x{:x} "
                "num_layers={} dig_bf={} precoding_ports={} num_ap={} bf_en={} "
                "precoding_en={} mimo_mode={}",
                params.pdu_idx,
                get_error_name(mask_result.error()),
                pm_params.dmrs_ports,
                pm_params.scid,
                pm_params.rnti,
                pm_params.num_layers,
                pm_params.num_digital_bf_streams,
                pm_params.num_precoding_ports,
                pm_params.num_antenna_ports,
                pm_params.config.bf_enabled,
                pm_params.config.precoding_enabled,
                wise_enum::to_string(pm_params.config.mimo_mode));
        return mask_result.error();
    }

    const auto pdsch_beam_mapping = extract_dl_beam_mapping(
            *bf,
            config.port_mask_config.bf_enabled,
            *mask_result,
            config.port_mask_config.num_ports(ChannelType::Pdsch),
            ChannelType::Pdsch);

    auto emitted_chunks = std::span{output}.subspan(old_size);
    auto allocation_bounds = prb_bounds(emitted_chunks);
    if (!allocation_bounds) {
        return allocation_bounds.error();
    }

    auto dynamic_bfw = select_pdsch_dynamic_bfw(
            config,
            bfw,
            params.pdsch_ordinal,
            *pdsch_base,
            *pdsch_end,
            *bf,
            *allocation_bounds,
            *mask_result);
    if (!dynamic_bfw) {
        return dynamic_bfw.error();
    }
    for (auto &chunk : emitted_chunks) {
        chunk.port_mask = *mask_result;
        chunk.beam_mapping = pdsch_beam_mapping;
    }
    if (const auto ec = apply_pdsch_bfw_metadata(emitted_chunks, *bf, bfw, *dynamic_bfw)) {
        return ec;
    }

    if (is_modulation_compression(config.ru_config.dl_compression_method)) {
        // --- QAM order from first codeword ---
        auto cw_span = make_const_buffer_span(
                params.payload_ptr,
                params.config_offset + sizeof(scf_fapi_pdsch_pdu_t) +
                        sizeof(scf_fapi_pdsch_codeword_t));
        const auto *codeword = assume_cast<const scf_fapi_pdsch_codeword_t>(
                cw_span.subspan(params.config_offset + sizeof(scf_fapi_pdsch_pdu_t)).data());

        const auto qam_result = qam_order_from_fapi(codeword->qam_mod_order);
        if (!qam_result) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "PDSCH PDU {}: unrecognized qam_mod_order {} for modulation compression",
                    params.pdu_idx,
                    codeword->qam_mod_order);
            return make_error_code(OranErrc::InvalidQamModOrder);
        }

        // --- Beta from tx_power_info (immediately after beamforming) ---
        const std::size_t tx_pwr_offset = bf_offset + compute_tx_precoding_beamforming_size(*bf);
        auto tx_pwr_span = make_const_buffer_span(
                params.payload_ptr, tx_pwr_offset + sizeof(scf_fapi_tx_power_info_t));
        const auto *tx_pwr = assume_cast<const scf_fapi_tx_power_info_t>(
                tx_pwr_span.subspan(tx_pwr_offset).data());
        const float beta =
                compute_pdsch_beta(tx_pwr->power_control_offset, tx_pwr->power_control_offset_ss);

        // --- DMRS config ---
        // Common and non-common DMRS ports use complementary RE masks. A single
        // MU-MIMO PDU can contain both groups (for example dmrs_ports=0xF), so
        // keep them in separate chunks before Ext5 generation.
        const bool muxed = (pdsch_end->num_dmrs_cdm_grps_no_data == 1);
        static constexpr std::uint64_t DMRS_COMMON_PORT_MASK = 0x33;
        std::uint64_t common_flow_mask{};
        auto remaining_dmrs_ports = static_cast<std::uint64_t>(pdsch_end->dmrs_ports);
        auto remaining_flow_ports = *mask_result;
        while (remaining_dmrs_ports != 0 && remaining_flow_ports != 0) {
            const auto dmrs_port =
                    static_cast<std::uint8_t>(std::countr_zero(remaining_dmrs_ports));
            const auto flow_port =
                    static_cast<std::uint8_t>(std::countr_zero(remaining_flow_ports));
            if ((DMRS_COMMON_PORT_MASK & (std::uint64_t{1} << dmrs_port)) != 0) {
                common_flow_mask |= std::uint64_t{1} << flow_port;
            }
            remaining_dmrs_ports &= remaining_dmrs_ports - 1;
            remaining_flow_ports &= remaining_flow_ports - 1;
        }

        const auto original_end = output.size();
        for (std::size_t i = old_size; i < original_end; ++i) {
            const auto common_mask = output[i].port_mask & common_flow_mask;
            const auto non_common_mask = output[i].port_mask & ~common_flow_mask;
            if (common_mask != 0 && non_common_mask != 0) {
                if (const auto ec = ensure_vector_capacity(output, "pdsch_chunks")) {
                    return ec;
                }
                auto non_common_chunk = output[i];
                output[i].port_mask = common_mask;
                non_common_chunk.port_mask = non_common_mask;
                output.push_back(non_common_chunk);
            }
        }

        for (std::size_t i = old_size; i < output.size(); ++i) {
            output[i].qam_order = *qam_result;
            output[i].beta = beta;
            output[i].dmrs_sym_bitmap = pdsch_end->dl_dmrs_sym_pos;
            output[i].dmrs_config =
                    make_dmrs_modcomp_config(muxed, (output[i].port_mask & common_flow_mask) != 0);
        }
    }

    return {};
}

/// Validate that a DL PDU's total size is large enough for its type.
[[nodiscard]] std::error_code validate_dl_pdu_size(
        const scf_fapi_dl_tti_pdu_type_t pdu_type, const std::uint16_t pdu_size) noexcept {
    std::size_t min_size{};
    switch (pdu_type) {
    case DL_TTI_PDU_TYPE_CSI_RS:
        min_size = PDU_HEADER_SIZE + sizeof(scf_fapi_csi_rsi_pdu_t);
        break;
    case DL_TTI_PDU_TYPE_PDSCH:
        min_size = PDU_HEADER_SIZE + sizeof(scf_fapi_pdsch_pdu_t);
        break;
    case DL_TTI_PDU_TYPE_SSB:
        min_size = PDU_HEADER_SIZE + sizeof(scf_fapi_ssb_pdu_t);
        break;
    case DL_TTI_PDU_TYPE_PDCCH:
        min_size = PDU_HEADER_SIZE + sizeof(scf_fapi_pdcch_pdu_t);
        break;
    default:
        return {};
    }
    if (pdu_size < min_size) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "DL PDU size {} too small for type {} (minimum {})",
                pdu_size,
                static_cast<std::uint16_t>(pdu_type),
                min_size);
        return OranErrc::PduPayloadOutOfBounds;
    }
    return {};
}

/// Dispatch a single DL_TTI PDU by type. Advances offset past the PDU on success.
[[nodiscard]] std::error_code dispatch_dl_pdu(
        const std::uint8_t *payload_ptr,
        const std::size_t payload_size,
        const std::uint8_t pdu_idx,
        std::size_t &offset,
        const OranCPlaneConfig &config,
        const SsbCase ssb_case,
        const SubcarrierSpacing ssb_subcarrier_spacing,
        const std::uint8_t ssb_l_max,
        PdschCsiMuxContext &ctx,
        BfwSlotState &bfw,
        std::uint16_t &pdsch_ordinal,
        std::vector<PrbChunk> &pdsch_chunks,
        std::vector<PrbChunk> &chunks) {
    if (offset + PDU_HEADER_SIZE > payload_size) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "PDU {} header at offset {} exceeds payload bounds {}",
                pdu_idx,
                offset,
                payload_size);
        return OranErrc::PduPayloadOutOfBounds;
    }

    auto header_span = make_const_buffer_span(payload_ptr, offset + PDU_HEADER_SIZE);
    std::uint16_t pdu_type_raw{};
    std::uint16_t pdu_size{};
    std::memcpy(&pdu_type_raw, header_span.subspan(offset).data(), sizeof(std::uint16_t));
    std::memcpy(
            &pdu_size,
            header_span.subspan(offset + sizeof(std::uint16_t)).data(),
            sizeof(std::uint16_t));

    if (offset + pdu_size > payload_size) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "PDU {} at offset {} (size {}) exceeds payload bounds {}",
                pdu_idx,
                offset,
                pdu_size,
                payload_size);
        return OranErrc::PduPayloadOutOfBounds;
    }

    const std::size_t config_offset = offset + PDU_HEADER_SIZE;
    const auto pdu_type = static_cast<scf_fapi_dl_tti_pdu_type_t>(pdu_type_raw);

    if (const auto ec = validate_dl_pdu_size(pdu_type, pdu_size)) {
        return ec;
    }

    switch (pdu_type) {
    case DL_TTI_PDU_TYPE_CSI_RS:
        if (auto ec = process_csirs_pdu(payload_ptr, config_offset, pdu_idx, config, ctx); ec) {
            return ec;
        }
        break;

    case DL_TTI_PDU_TYPE_PDSCH: {
        const auto current_pdsch_ordinal = pdsch_ordinal++;
        if (auto ec = process_pdsch_pdu(
                    PdschProcessParams{
                            .payload_ptr = payload_ptr,
                            .config_offset = config_offset,
                            .pdu_idx = pdu_idx,
                            .pdsch_ordinal = current_pdsch_ordinal},
                    config,
                    bfw,
                    pdsch_chunks);
            ec) {
            return ec;
        }
        break;
    }

    case DL_TTI_PDU_TYPE_SSB: {
        if (auto ec = extract_ssb_chunk(
                    payload_ptr,
                    config_offset,
                    config,
                    ssb_case,
                    ssb_subcarrier_spacing,
                    ssb_l_max,
                    chunks);
            ec) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "SSB PDU {} extraction failed: error={}",
                    pdu_idx + 1,
                    ec.message());
            return ec;
        }
        break;
    }

    case DL_TTI_PDU_TYPE_PDCCH: {
        if (auto ec = extract_pdcch_chunk(
                    payload_ptr,
                    config_offset,
                    static_cast<std::size_t>(pdu_size) - PDU_HEADER_SIZE,
                    config,
                    chunks);
            ec) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "PDCCH PDU {} extraction failed: error={}",
                    pdu_idx + 1,
                    ec.message());
            return ec;
        }
        break;
    }

    default:
        break;
    }

    offset += pdu_size;
    return {};
}

} // namespace

/// Find end of a contiguous run of symbols with the same DMRS state.
std::uint8_t find_dmrs_run_end(
        const std::uint16_t bitmap, const std::uint8_t run_start, const std::uint8_t end) noexcept {
    const bool state = ((static_cast<unsigned>(bitmap) >> run_start) & 1U) != 0;
    std::uint8_t pos = run_start + 1;
    while (pos < end && (((static_cast<unsigned>(bitmap) >> pos) & 1U) != 0) == state) {
        ++pos;
    }
    return pos;
}

std::error_code split_pdsch_chunks_by_dmrs(std::vector<PrbChunk> &chunks) {
    // Process by index: read from [0, input_size), append split results to the end.
    // Then erase the original range.
    const auto input_size = chunks.size();

    for (std::size_t i = 0; i < input_size; ++i) {
        // Copy src by value — push_back below may invalidate references if capacity is exceeded
        const auto src = chunks[i];

        // Pass through non-PDSCH or chunks with no DMRS config
        if (src.channel_type != ChannelType::Pdsch || src.dmrs_config == DmrsModcompConfig::None ||
            src.dmrs_sym_bitmap == 0) {
            if (const auto ec = ensure_vector_capacity(chunks, "chunks")) {
                return ec;
            }
            chunks.push_back(src);
            continue;
        }

        const std::uint8_t start = src.start_symbol_index;
        const std::uint8_t end = start + src.num_of_symbols;
        const bool muxed = is_dmrs_muxed(src.dmrs_config);
        const std::uint16_t dmrs_re_mask = get_dmrs_re_mask(src.dmrs_config);

        std::uint8_t run_start = start;
        while (run_start < end) {
            const bool has_dmrs =
                    ((static_cast<unsigned>(src.dmrs_sym_bitmap) >> run_start) & 1U) != 0;
            const std::uint8_t run_end = find_dmrs_run_end(src.dmrs_sym_bitmap, run_start, end);

            if (const auto ec = ensure_vector_capacity(chunks, "chunks")) {
                return ec;
            }
            auto &out = chunks.emplace_back(src);
            out.start_symbol_index = run_start;
            out.num_of_symbols = run_end - run_start;

            if (has_dmrs && !muxed) {
                out.channel_type = ChannelType::PdschDmrs;
                out.qam_order = QamOrder::Qpsk;
                out.re_mask = dmrs_re_mask;
            } else if (has_dmrs && muxed) {
                out.re_mask = dmrs_re_mask;
            } else {
                out.dmrs_config = DmrsModcompConfig::None;
            }

            run_start = run_end;
        }
    }

    // Erase original input range, keeping only the split output
    chunks.erase(chunks.begin(), chunks.begin() + static_cast<std::ptrdiff_t>(input_size));

    return {};
}

namespace {

/// Post-process: merge PDSCH, mux with CSI-RS, emit standalone CSI-RS, extract UL_DCI PDCCH.
[[nodiscard]] std::error_code finalize_dl_chunks(
        std::vector<PrbChunk> &pdsch_chunks,
        PdschCsiMuxContext &ctx,
        const scf_fapi_ul_dci_t &ul_dci_request,
        const std::size_t ul_dci_body_len,
        const OranCPlaneConfig &config,
        std::vector<PrbChunk> &chunks) {
    const auto pdsch_merge_result = sort_and_merge_prb_chunks(pdsch_chunks);
    if (!pdsch_merge_result) {
        return pdsch_merge_result.error();
    }
    pdsch_chunks.resize(*pdsch_merge_result);

    if (const auto ec = process_merged_pdsch_with_mux(pdsch_chunks, ctx, chunks); ec) {
        return ec;
    }

    auto emit_csirs = [&chunks](const CsiRsInfo &info) {
        return emit_standalone_csirs(info, chunks);
    };

    for (std::size_t c = 0; c < ctx.size(); ++c) {
        const auto &entry = ctx.entry(c);
        const auto &cs = entry.info;
        if (cs.csi_type == CsiRsType::Zp) {
            continue;
        }

        if (!entry.emitted) {
            if (const auto ec = emit_csirs(cs)) {
                return ec;
            }
            continue;
        }

        // Head: CSI-RS PRBs before the mux overlap region
        if (cs.rb_start < entry.mux_rb_start) {
            CsiRsInfo head = cs;
            head.rb_size = entry.mux_rb_start - cs.rb_start;
            if (const auto ec = emit_csirs(head)) {
                return ec;
            }
        }
        // Tail: CSI-RS PRBs beyond the mux overlap region
        const auto csirs_rb_end = static_cast<std::uint16_t>(cs.rb_start + cs.rb_size);
        if (csirs_rb_end > entry.mux_rb_end) {
            CsiRsInfo tail = cs;
            tail.rb_start = entry.mux_rb_end;
            tail.rb_size = csirs_rb_end - entry.mux_rb_end;
            if (const auto ec = emit_csirs(tail)) {
                return ec;
            }
        }
    }

    if (ul_dci_request.num_pdus > 0) {
        if (auto ec = extract_pdcch_chunks_from_ul_dci(
                    ul_dci_request, ul_dci_body_len, config, chunks);
            ec) {
            return ec;
        }
    }

    const auto merge_result = sort_and_merge_prb_chunks(chunks);
    if (!merge_result) {
        return merge_result.error();
    }
    chunks.resize(*merge_result);
    return {};
}

} // namespace

std::error_code find_contiguous_prb_chunks_dl(
        const scf_fapi_dl_tti_req_t &dl_request,
        const std::size_t dl_body_len,
        const scf_fapi_ul_dci_t &ul_dci_request,
        const std::size_t ul_dci_body_len,
        const OranCPlaneConfig &config,
        const SsbCase ssb_case,
        const SubcarrierSpacing ssb_subcarrier_spacing,
        const std::uint8_t ssb_l_max,
        PdschCsiMuxContext &ctx,
        BfwSlotState &bfw,
        std::vector<PrbChunk> &pdsch_chunks,
        std::vector<PrbChunk> &chunks) {
    chunks.clear();
    pdsch_chunks.clear();
    ctx.clear();
    ctx.massive_mimo = config.port_mask_config.mimo_mode == MimoMode::MassiveMimo;
    ctx.modcomp = is_modulation_compression(config.ru_config.dl_compression_method);

    if (dl_request.num_pdus == 0 && ul_dci_request.num_pdus == 0) {
        return {};
    }

    if (auto ec = validate_dl_ul_dci_timing(dl_request, ul_dci_request); ec) {
        return ec;
    }

    if (dl_request.num_pdus == 0) {
        if (auto ec = extract_pdcch_chunks_from_ul_dci(
                    ul_dci_request, ul_dci_body_len, config, chunks);
            ec) {
            return ec;
        }
        const auto pdcch_merge = sort_and_merge_prb_chunks(chunks);
        if (!pdcch_merge) {
            return pdcch_merge.error();
        }
        chunks.resize(*pdcch_merge);
        return {};
    }

    static constexpr std::size_t REQUEST_HEADER_SIZE =
            offsetof(scf_fapi_dl_tti_req_t, payload) - sizeof(scf_fapi_body_header_t);
    if (dl_body_len < REQUEST_HEADER_SIZE) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "DL_TTI body length {} too small for request header (minimum {})",
                dl_body_len,
                REQUEST_HEADER_SIZE);
        return OranErrc::PduPayloadOutOfBounds;
    }
    const std::size_t payload_size = dl_body_len - REQUEST_HEADER_SIZE;

    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-array-to-pointer-decay,hicpp-no-array-decay)
    const auto *payload_ptr = dl_request.payload;

    std::size_t offset{};
    std::uint16_t pdsch_ordinal = 0;
    for (std::uint8_t pdu_idx = 0; pdu_idx < dl_request.num_pdus; ++pdu_idx) {
        if (auto ec = dispatch_dl_pdu(
                    payload_ptr,
                    payload_size,
                    pdu_idx,
                    offset,
                    config,
                    ssb_case,
                    ssb_subcarrier_spacing,
                    ssb_l_max,
                    ctx,
                    bfw,
                    pdsch_ordinal,
                    pdsch_chunks,
                    chunks);
            ec) {
            return ec;
        }
    }

    return finalize_dl_chunks(pdsch_chunks, ctx, ul_dci_request, ul_dci_body_len, config, chunks);
}

std::error_code find_contiguous_prb_chunks_dl(
        const scf_fapi_dl_tti_req_t &dl_request,
        const std::size_t dl_body_len,
        const scf_fapi_ul_dci_t &ul_dci_request,
        const std::size_t ul_dci_body_len,
        const OranCPlaneConfig &config,
        const SsbCase ssb_case,
        const SubcarrierSpacing ssb_subcarrier_spacing,
        const std::uint8_t ssb_l_max,
        std::vector<PrbChunk> &pdsch_chunks,
        std::vector<PrbChunk> &chunks) {
    BfwSlotState bfw{};
    PdschCsiMuxContext ctx{};
    return find_contiguous_prb_chunks_dl(
            dl_request,
            dl_body_len,
            ul_dci_request,
            ul_dci_body_len,
            config,
            ssb_case,
            ssb_subcarrier_spacing,
            ssb_l_max,
            ctx,
            bfw,
            pdsch_chunks,
            chunks);
}

std::error_code convert_dl_tti_request_to_cplane(
        const scf_fapi_dl_tti_req_t &dl_request,
        const std::size_t dl_body_len,
        const scf_fapi_ul_dci_t &ul_dci_request,
        const std::size_t ul_dci_body_len,
        const OranCPlaneConfig &config,
        const SsbCase ssb_case,
        const SubcarrierSpacing ssb_subcarrier_spacing,
        const std::uint8_t ssb_l_max,
        CPlaneSlotData &slot_data) {
    slot_data.clear();

    // Use timing from whichever request has PDUs (prefer DL)
    const bool use_dl_timing = (dl_request.num_pdus > 0);
    const OranSlotTiming slot_timing = extract_slot_timing(
            use_dl_timing ? dl_request.sfn : ul_dci_request.sfn,
            use_dl_timing ? dl_request.slot : ul_dci_request.slot,
            config.numerology.slots_per_subframe);

    const std::error_code chunk_ec = find_contiguous_prb_chunks_dl(
            dl_request,
            dl_body_len,
            ul_dci_request,
            ul_dci_body_len,
            config,
            ssb_case,
            ssb_subcarrier_spacing,
            ssb_l_max,
            slot_data.pdsch_csi_mux_context,
            slot_data.bfw,
            slot_data.pdsch_chunks,
            slot_data.chunks);
    if (chunk_ec) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "DL chunk extraction failed: {}",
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
        const std::size_t collapsed_count =
                collapse_to_single_section_mode(std::span{slot_data.chunks}, config.bandwidth_prbs);
        slot_data.chunks.resize(collapsed_count);
    }

    SectionIdState section_ids{};
    // Use DIRECTION_DOWNLINK regardless of config.direction
    auto dl_config = config;
    dl_config.direction = DIRECTION_DOWNLINK;

    return convert_prb_chunks_to_cplane(
            slot_data.chunks, slot_timing, dl_config, PrachConfig{}, section_ids, slot_data);
}

} // namespace aerial::oran
