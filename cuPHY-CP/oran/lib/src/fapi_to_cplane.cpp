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

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iterator>
#include <limits>
#include <numbers>
#include <optional>
#include <span>
#include <system_error>
#include <tuple>
#include <vector>

#include <aerial-fh-driver/oran.hpp>

#include <tl/expected.hpp>
#include <wise_enum.h>

#include "oran/bfw_store.hpp"
#include "oran/bfw_utils.hpp"
#include "oran/cplane_types.hpp"
#include "oran/csi_rs_utils.hpp"
#include "oran/fapi_to_cplane.hpp"
#include "oran/modcomp_utils.hpp"
#include "oran/numerology.hpp"
#include "oran/oran_errors.hpp"
#include "oran/prach_utils.hpp"
#include "oran/ulpi_ext_utils.hpp"
#include "oran_log.hpp"
#include "oran_pool.hpp"

namespace aerial::oran {

namespace details {

std::error_code validate_prb_allocation(
        const std::uint16_t rb_size,
        const std::uint8_t num_of_symbols,
        const std::uint8_t start_symbol_index) {
    if (rb_size == 0) {
        NVLOGE_FMT(
                log_tag::CPLANE, AERIAL_ORAN_FH_EVENT, "Invalid PRB allocation: rb_size is zero");
        return OranErrc::InvalidPrbAllocationRbSizeZero;
    }

    if (num_of_symbols == 0) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Invalid PRB allocation: num_of_symbols is zero");
        return OranErrc::InvalidPrbAllocationNumSymbolsZero;
    }

    if (start_symbol_index + num_of_symbols > MAX_SYMBOLS_PER_SLOT) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Invalid PRB allocation: symbol allocation exceeds slot boundary "
                "(start={}, num={}, exceeds {})",
                start_symbol_index,
                num_of_symbols,
                MAX_SYMBOLS_PER_SLOT);
        return OranErrc::InvalidPrbAllocationExceedsSlot;
    }

    return {};
}

std::uint16_t count_sections_for_prbs(const std::uint16_t rb_size) {
    return static_cast<std::uint16_t>((rb_size + MAX_PRBS_PER_SECTION - 1) / MAX_PRBS_PER_SECTION);
}

tl::expected<std::size_t, std::error_code> parse_ra_type0_bitmap(
        const std::span<const std::uint8_t> rb_bitmap,
        const std::uint16_t bwp_start,
        const PrbChunk &base_chunk,
        std::vector<PrbChunk> &chunks,
        const std::string_view pool_name) {

    // Sentinel value indicating no active run in progress
    // NOTE: SCF FAPI rb_bitmap is at PRB granularity (1 bit = 1 PRB), not RBG granularity.
    // The FAPI layer handles any RBG-to-PRB expansion before this interface.
    static constexpr auto NO_ACTIVE_RUN = std::numeric_limits<std::uint16_t>::max();

    auto run_start = NO_ACTIVE_RUN;
    std::uint16_t prb = bwp_start;
    const auto start_size = chunks.size();

    const auto emit =
            [&base_chunk, &run_start, &prb, &chunks, start_size, pool_name]() -> std::error_code {
        if (chunks.size() - start_size >= MAX_RANGES_PER_RA_TYPE0) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "RA Type 0 bitmap exceeds max chunks ({}), count={}",
                    MAX_RANGES_PER_RA_TYPE0,
                    chunks.size() - start_size);
            return make_error_code(OranErrc::TooManyPdus);
        }
        if (const auto ec = ensure_vector_capacity(chunks, pool_name)) {
            return ec;
        }
        chunks.push_back(base_chunk);
        chunks.back().rb_start = run_start;
        // prb >= run_start when ending a run
        chunks.back().rb_size = static_cast<std::uint16_t>(prb - run_start);
        run_start = NO_ACTIVE_RUN;
        return {};
    };

    for (const std::uint8_t byte_val : rb_bitmap) {
        // NOLINTNEXTLINE(hicpp-signed-bitwise) - mask is unsigned, shift result is well-defined
        for (std::uint8_t mask = 1; mask != 0;
             mask = static_cast<std::uint8_t>(mask << 1U), ++prb) {
            const bool bit_set = (byte_val & mask) != 0;

            if (bit_set && run_start == NO_ACTIVE_RUN) {
                run_start = prb; // Start new run
            } else if (!bit_set && run_start != NO_ACTIVE_RUN) {
                if (const auto ec = emit(); ec) { // End run, write chunk
                    return tl::unexpected(ec);
                }
            }
        }
    }

    // Flush final run if bitmap ended with set bits
    if (run_start != NO_ACTIVE_RUN) {
        if (const auto ec = emit(); ec) {
            return tl::unexpected(ec);
        }
    }

    return chunks.size() - start_size;
}

tl::expected<std::size_t, std::error_code> extract_prb_allocation(
        const std::uint8_t resource_alloc,
        const std::span<const std::uint8_t> rb_bitmap,
        const std::uint16_t bwp_start,
        const PrbChunk &base_chunk,
        const std::uint16_t rb_start,
        const std::uint16_t rb_size,
        std::vector<PrbChunk> &chunks,
        const std::string_view pool_name) {

    // RA Type 0: Use bitmap if it has any bits set
    if (resource_alloc == 0) {
        const bool has_bitmap = std::ranges::any_of(rb_bitmap, [](auto b) { return b != 0; });
        if (has_bitmap) {
            return parse_ra_type0_bitmap(rb_bitmap, bwp_start, base_chunk, chunks, pool_name);
        }
        // Fallback: bitmap empty (e.g., aerial_sdk PUSCH doesn't populate it)
    }

    // RA Type 1 or fallback: Single contiguous allocation
    if (const auto ec = validate_prb_allocation(
                rb_size, base_chunk.num_of_symbols, base_chunk.start_symbol_index);
        ec) {
        return tl::unexpected(ec);
    }

    if (const auto ec = ensure_vector_capacity(chunks, pool_name)) {
        return tl::unexpected(ec);
    }
    chunks.push_back(base_chunk);
    chunks.back().rb_start = static_cast<std::uint16_t>(bwp_start + rb_start);
    chunks.back().rb_size = rb_size;

    return std::size_t{1};
}

} // namespace details

namespace {

/// Contiguous range of chunks within a span.
struct ChunkRange final {
    std::span<const PrbChunk> chunks;
    std::size_t start{};
    std::size_t end{};
};

/// Message-level parameters for Section Type 1 emission.
struct MessageEmitParams final {
    std::uint8_t start_symbol{};
    std::uint64_t port_mask{};
    ChannelType channel_type{};
};

/// Per-region field overrides for DMRS symbol splitting.
/// When present, these values replace the corresponding chunk fields during section creation.
struct DmrsRegionOverrides final {
    std::uint8_t start_symbol_index{};
    std::uint8_t num_of_symbols{};
    std::uint16_t re_mask{RE_MASK_ALL_RES};
    std::optional<QamOrder> qam_order; //!< nullopt = keep each chunk's own QAM
    ChannelType channel_type{ChannelType::Pdsch};
    DmrsModcompConfig dmrs_config{DmrsModcompConfig::None};
};

/// Apply DMRS region overrides to a chunk for modcomp calculation.
[[nodiscard]] PrbChunk
apply_dmrs_overrides(const PrbChunk &chunk, const DmrsRegionOverrides &overrides) {
    auto c = chunk;
    c.re_mask = overrides.re_mask;
    c.num_of_symbols = overrides.num_of_symbols;
    if (overrides.qam_order) {
        c.qam_order = *overrides.qam_order;
    }
    c.channel_type = overrides.channel_type;
    c.dmrs_config = overrides.dmrs_config;
    return c;
}

/// Bytewise equality on the fixed-width `beam_mapping` array.
[[nodiscard]] inline bool beam_mapping_eq(const BeamMapping &a, const BeamMapping &b) noexcept {
    return std::memcmp(a.data(), b.data(), sizeof(a)) == 0;
}

[[nodiscard]] bool active_beam_mapping_compatible(
        const BeamMapping &dst,
        const std::uint64_t dst_mask,
        const BeamMapping &src,
        const std::uint64_t src_mask) {
    auto remaining = dst_mask & src_mask;
    while (remaining != 0) {
        const auto ap_idx = static_cast<std::uint8_t>(std::countr_zero(remaining));
        remaining &= remaining - 1;
        if (ap_idx >= dst.size() || ap_idx >= src.size()) {
            return false;
        }
        if (dst.at(ap_idx) != src.at(ap_idx)) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] std::error_code
merge_active_beam_mapping(BeamMapping &dst, const BeamMapping &src, const std::uint64_t src_mask) {
    auto remaining = src_mask;
    while (remaining != 0) {
        const auto ap_idx = static_cast<std::uint8_t>(std::countr_zero(remaining));
        remaining &= remaining - 1;
        if (ap_idx >= dst.size() || ap_idx >= src.size()) {
            return make_error_code(OranErrc::InvalidParameter);
        }
        dst.at(ap_idx) = src.at(ap_idx);
    }
    return {};
}

[[nodiscard]] tl::expected<std::uint8_t, std::error_code>
first_active_port(const std::uint64_t port_mask) {
    if (port_mask == PORT_MASK_ALL_PORTS) {
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }
    const auto ap_idx = static_cast<std::uint8_t>(std::countr_zero(port_mask));
    if (ap_idx >= MAX_BEAM_MAPPING_PORTS) {
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }
    return ap_idx;
}

[[nodiscard]] tl::expected<std::uint16_t, std::error_code>
dynamic_source_index_for_port(const PrbChunk &chunk, const std::uint8_t ap_idx) {
    if (ap_idx >= chunk.beam_mapping.size()) {
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }
    if (chunk.bfw.dynamic_source_mode == DynamicBfwSourceMode::PerPort) {
        return chunk.beam_mapping.at(ap_idx);
    }
    if (chunk.bfw.dynamic_source_mode != DynamicBfwSourceMode::Scalar) {
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }
    return chunk.bfw.dynamic_source_index;
}

[[nodiscard]] std::error_code ensure_dynamic_source_index_per_port(PrbChunk &chunk) {
    if (chunk.bfw.dynamic_source_mode == DynamicBfwSourceMode::PerPort) {
        return {};
    }
    if (chunk.bfw.dynamic_source_mode != DynamicBfwSourceMode::Scalar ||
        chunk.port_mask == PORT_MASK_ALL_PORTS) {
        return make_error_code(OranErrc::InvalidParameter);
    }

    auto remaining = chunk.port_mask;
    while (remaining != 0) {
        const auto ap_idx = static_cast<std::uint8_t>(std::countr_zero(remaining));
        remaining &= remaining - 1;
        if (ap_idx >= chunk.beam_mapping.size()) {
            return make_error_code(OranErrc::InvalidParameter);
        }
        chunk.beam_mapping.at(ap_idx) = chunk.bfw.dynamic_source_index;
    }

    chunk.bfw.dynamic_source_mode = DynamicBfwSourceMode::PerPort;
    chunk.bfw.dynamic_source_index = 0;
    return {};
}

[[nodiscard]] std::error_code merge_dynamic_source_index_maps(PrbChunk &dst, const PrbChunk &src) {
    if ((dst.port_mask & src.port_mask) != 0 || dst.port_mask == PORT_MASK_ALL_PORTS ||
        src.port_mask == PORT_MASK_ALL_PORTS) {
        return make_error_code(OranErrc::InvalidParameter);
    }
    if (const auto ec = ensure_dynamic_source_index_per_port(dst)) {
        return ec;
    }

    auto remaining = src.port_mask;
    while (remaining != 0) {
        const auto ap_idx = static_cast<std::uint8_t>(std::countr_zero(remaining));
        remaining &= remaining - 1;
        if (ap_idx >= dst.beam_mapping.size() || ap_idx >= src.beam_mapping.size()) {
            return make_error_code(OranErrc::InvalidParameter);
        }
        const auto src_idx = dynamic_source_index_for_port(src, ap_idx);
        if (!src_idx) {
            return src_idx.error();
        }
        dst.beam_mapping.at(ap_idx) = *src_idx;
    }
    return {};
}

// PORT_MASK_ALL_PORTS (0) is the "all ports" sentinel; a subset check against it is
// meaningless, so the guards below are real checks, not redundant expressions.
static_assert(PORT_MASK_ALL_PORTS == 0, "sentinel assumption");
[[nodiscard]] bool port_mask_is_subset(const std::uint64_t inner, const std::uint64_t outer) {
    return inner != PORT_MASK_ALL_PORTS && outer != PORT_MASK_ALL_PORTS && (inner | outer) == outer;
}

[[nodiscard]] bool prb_range_is_subset(const PrbChunk &inner, const PrbChunk &outer) {
    const auto inner_end = static_cast<std::uint32_t>(inner.rb_start) + inner.rb_size;
    const auto outer_end = static_cast<std::uint32_t>(outer.rb_start) + outer.rb_size;
    return inner.rb_start >= outer.rb_start && inner_end <= outer_end;
}

/// Antenna-domain MU-MIMO (nrSim 3258): a precoded full-AP PDSCH already carries
/// mixed IQ for an unprecoded UE whose DMRS ports are a subset of those APs.
/// Overlapping port masks cannot OR-merge (beam IDs conflict on the shared AP),
/// so keep the covering chunk and drop the subset instead of emitting a second
/// C-plane/U-plane allocation on the same PRBs.
[[nodiscard]] bool can_absorb_pdsch_port_subset(const PrbChunk &a, const PrbChunk &b) {
    if (a.channel_type != ChannelType::Pdsch || b.channel_type != ChannelType::Pdsch) {
        return false;
    }
    if (a.pdsch_csi_mux_id != 0 || b.pdsch_csi_mux_id != 0) {
        return false;
    }
    if (a.start_symbol_index != b.start_symbol_index || a.num_of_symbols != b.num_of_symbols) {
        return false;
    }
    if (a.re_mask != b.re_mask || a.qam_order != b.qam_order || a.beta != b.beta ||
        a.dmrs_config != b.dmrs_config || a.freq_density != b.freq_density) {
        return false;
    }
    // BFW identity is a merge key. Nested overlapping ports with a different
    // Ext11 source (BfwSourceIndexMergeKey / PortNoMerge_OverlappingPorts)
    // must stay two sections; absorbing would drop that UE's BFW CVI.
    // Do not require full beam_mapping_eq for None/Scalar: nrSim 3258 covering
    // vs subset disagrees on the shared AP. PerPort stores source indices in
    // beam_mapping; compare only ports in both masks so covering-only APs
    // (inactive in the subset) do not block absorb.
    if (a.bfw != b.bfw) {
        return false;
    }
    if (a.bfw.dynamic_source_mode == DynamicBfwSourceMode::PerPort &&
        !active_beam_mapping_compatible(a.beam_mapping, a.port_mask, b.beam_mapping, b.port_mask)) {
        return false;
    }
    if (a.port_mask == b.port_mask) {
        return false;
    }
    if (port_mask_is_subset(a.port_mask, b.port_mask) && prb_range_is_subset(a, b)) {
        return true;
    }
    return port_mask_is_subset(b.port_mask, a.port_mask) && prb_range_is_subset(b, a);
}

/// If @p src is the covering chunk, replace @p dst. If @p src is the subset, drop it.
[[nodiscard]] bool absorb_pdsch_port_subset(PrbChunk &dst, const PrbChunk &src) {
    if (!can_absorb_pdsch_port_subset(dst, src)) {
        return false;
    }
    const bool dst_is_subset = port_mask_is_subset(dst.port_mask, src.port_mask) &&
                               prb_range_is_subset(dst, src) && dst.port_mask != src.port_mask;
    if (dst_is_subset) {
        dst = src;
    }
    return true;
}

/// Check if two chunks from different PDUs can be port-merged. All attributes
/// including the exact RB range must match; port_mask is OR'd, not checked.
[[nodiscard]] bool can_merge_chunks_port(const PrbChunk &current, const PrbChunk &next) {
    if (current.channel_type == ChannelType::Prach || next.channel_type == ChannelType::Prach) {
        return false;
    }
    if (current.port_mask == PORT_MASK_ALL_PORTS || next.port_mask == PORT_MASK_ALL_PORTS) {
        return false;
    }
    if ((current.port_mask & next.port_mask) != 0) {
        return false;
    }
    if (current.pdsch_csi_mux_id != 0 || next.pdsch_csi_mux_id != 0) {
        return false;
    }
    if (current.bfw.has_dynamic_source() != next.bfw.has_dynamic_source()) {
        return false;
    }
    if (current.bfw.has_dynamic_source() && !current.bfw.dynamic_ext11_shape_matches(next.bfw)) {
        return false;
    }

    return chunk_port_merge_prefix(current) == chunk_port_merge_prefix(next) &&
           chunk_port_merge_suffix(current) == chunk_port_merge_suffix(next);
}

[[nodiscard]] std::error_code merge_chunks_port_metadata(PrbChunk &dst, const PrbChunk &src) {
    if (dst.bfw.has_dynamic_source() != src.bfw.has_dynamic_source()) {
        return make_error_code(OranErrc::InvalidParameter);
    }
    if (dst.bfw.has_dynamic_source() || src.bfw.has_dynamic_source()) {
        return merge_dynamic_source_index_maps(dst, src);
    }

    if (dst.bfw != src.bfw) {
        return make_error_code(OranErrc::InvalidParameter);
    }
    if (!active_beam_mapping_compatible(
                dst.beam_mapping, dst.port_mask, src.beam_mapping, src.port_mask)) {
        return make_error_code(OranErrc::InvalidParameter);
    }
    return merge_active_beam_mapping(dst.beam_mapping, src.beam_mapping, src.port_mask);
}

/// Check if two chunks can be frequency-merged: all attributes match and PRB
/// ranges are contiguous or overlapping.
[[nodiscard]] bool can_merge_chunks_freq(const PrbChunk &current, const PrbChunk &next) {
    if (current.channel_type == ChannelType::Prach || next.channel_type == ChannelType::Prach) {
        return false;
    }
    // A mux pair is emitted as one PDSCH and one CSI-RS chunk over the same
    // PRBs, and the CSI-RS section reuses its PDSCH partner's section ID. The
    // halves rarely share a merge key (the PDSCH side carries per-UE QAM and
    // beta), so merging one half would leave the pair announcing different PRB
    // ranges under one section ID.
    if (current.pdsch_csi_mux_id != 0 || next.pdsch_csi_mux_id != 0) {
        return false;
    }
    if (chunk_freq_merge_prefix(current) != chunk_freq_merge_prefix(next) ||
        !beam_mapping_eq(current.beam_mapping, next.beam_mapping) ||
        chunk_freq_merge_suffix(current) != chunk_freq_merge_suffix(next)) {
        return false;
    }
    // Merge if contiguous or overlapping (after sorting, next.rb_start >= current.rb_start).
    const auto current_end = static_cast<std::uint32_t>(current.rb_start) + current.rb_size;
    return next.rb_start <= current_end;
}

[[nodiscard]] bool uses_dmrs_region_collapse(const PrbChunk &chunk) noexcept {
    return chunk.channel_type == ChannelType::Pdsch &&
           chunk.dmrs_config != DmrsModcompConfig::None && chunk.dmrs_sym_bitmap != 0;
}

/**
 * Validate PRB chunk
 *
 * @param[in] chunk PRB chunk to validate
 * @return Error code indicating success or validation error
 */
[[nodiscard]] std::error_code validate_chunk(const PrbChunk &chunk) {
    return details::validate_prb_allocation(
            chunk.rb_size, chunk.num_of_symbols, chunk.start_symbol_index);
}

/**
 * Setup radio application header for Section Type 1 C-plane message
 *
 * @param[out] radio_hdr Radio header to configure
 * @param[in] slot_timing Slot timing information
 * @param[in] start_symbol_id Start symbol for this message
 * @param[in] direction Data direction (DIRECTION_UPLINK or DIRECTION_DOWNLINK)
 */
void setup_radio_header(
        oran_cmsg_radio_app_hdr &radio_hdr,
        const OranSlotTiming &slot_timing,
        const std::uint8_t start_symbol_id,
        const oran_pkt_dir direction) {
    // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
    // Union access required for C API compatibility with aerial-fh-driver SDK
    radio_hdr.payloadVersion = ORAN_DEF_PAYLOAD_VERSION;
    radio_hdr.filterIndex = ORAN_DEF_FILTER_INDEX;
    radio_hdr.frameId = slot_timing.frame_id;
    radio_hdr.subframeId = slot_timing.subframe_id;
    radio_hdr.slotId = slot_timing.slot_id;
    radio_hdr.startSymbolId = start_symbol_id;
    radio_hdr.sectionType = ORAN_CMSG_SECTION_TYPE_1;
    radio_hdr.dataDirection = direction;
    // NOLINTEND(cppcoreguidelines-pro-type-union-access)
}

/**
 * Setup radio application header and common header for Section Type 3 (PRACH)
 *
 * @param[out] sect3_hdr Section Type 3 common header to configure
 * @param[in] slot_timing Slot timing information
 * @param[in] start_symbol_id Start symbol for this message
 * @param[in] direction Data direction (DIRECTION_UPLINK or DIRECTION_DOWNLINK)
 * @param[in] filter_index PRACH filter index (1=long 1.25kHz, 2=long 5kHz, 3=short)
 * @param[in] prach_config PRACH configuration (timeOffset, frameStructure, cpLength)
 */
void setup_prach_radio_header(
        oran_cmsg_sect3_common_hdr &sect3_hdr,
        const OranSlotTiming &slot_timing,
        const std::uint8_t start_symbol_id,
        const oran_pkt_dir direction,
        const std::uint8_t filter_index,
        const PrachConfig &prach_config,
        const std::uint8_t num_sections) {
    // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
    auto &radio_hdr = sect3_hdr.radioAppHdr;
    radio_hdr.payloadVersion = ORAN_DEF_PAYLOAD_VERSION;
    radio_hdr.filterIndex = filter_index;
    radio_hdr.frameId = slot_timing.frame_id;
    radio_hdr.subframeId = slot_timing.subframe_id;
    radio_hdr.slotId = slot_timing.slot_id;
    radio_hdr.startSymbolId = start_symbol_id;
    radio_hdr.sectionType = ORAN_CMSG_SECTION_TYPE_3;
    radio_hdr.dataDirection = direction;
    radio_hdr.numberOfSections = num_sections;

    // Section Type 3 specific fields
    sect3_hdr.timeOffset = prach_config.sect3_time_offset;
    sect3_hdr.frameStructure = prach_config.sect3_frame_structure;
    sect3_hdr.cpLength = prach_config.sect3_cp_length;
    sect3_hdr.udCompHdr = 0; // No compression for PRACH
    // NOLINTEND(cppcoreguidelines-pro-type-union-access)
}

/**
 * Get section ID for a chunk based on channel type and increment the appropriate counter
 *
 * @param[in] channel_type Channel type for the chunk
 * @param[in,out] section_ids Section ID state to update
 * @return Section ID to use for this chunk
 */
[[nodiscard]] std::uint16_t
get_and_increment_section_id(const ChannelType channel_type, SectionIdState &section_ids) {
    switch (channel_type) {
    case ChannelType::Srs:
        return section_ids.section_id_srs++;
    case ChannelType::Prach:
        return section_ids.section_id_prach++;
    case ChannelType::PuschUlpi:
        return section_ids.section_id_ulpi++;
    default:
        // PUSCH, PUCCH, and all DL channels use the main counter
        return section_ids.section_id++;
    }
}

/**
 * Process a single PRACH chunk into Section Type 3
 *
 * @param[in] chunk PRACH chunk to process (prach_info must be set)
 * @param[in] section_id Section ID to use
 * @param[out] slot_data Output container for sections
 */
[[nodiscard]] std::error_code process_prach_chunk_into_section(
        const PrbChunk &chunk, const std::uint16_t section_id, CPlaneSlotData &slot_data) {
    OranCPlaneSectionInfo section{};
    // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
    auto &sect3 = section.sect_3;
    sect3.sectionId = section_id;
    sect3.rb = 0;
    sect3.symInc = 0;
    sect3.startPrbc = chunk.rb_start; // Always 0 for PRACH
    sect3.numPrbc = static_cast<std::uint8_t>(chunk.rb_size);
    sect3.reMask = chunk.re_mask;
    sect3.numSymbol = chunk.num_of_symbols;
    sect3.ef = 0;
    sect3.beamId = 0;
    section.beam_mapping = chunk.beam_mapping;
    // freqOffset is a 24-bit signed value in Section Type 3, stored as unsigned
    sect3.freqOffset = static_cast<std::uint32_t>(chunk.prach_freq_offset);
    // NOLINTEND(cppcoreguidelines-pro-type-union-access)

    if (const auto ec = ensure_vector_capacity(slot_data.sections, "sections")) {
        return ec;
    }
    slot_data.sections.push_back(section);
    return {};
}

[[nodiscard]] bool
has_same_message_constraints(const PrbChunk &first_chunk, const PrbChunk &chunk) noexcept {
    return chunk.start_symbol_index == first_chunk.start_symbol_index &&
           chunk.port_mask == first_chunk.port_mask &&
           chunk.prach_filter_index == first_chunk.prach_filter_index;
}

[[nodiscard]] bool
has_same_mux_identity(const PrbChunk &first_chunk, const PrbChunk &chunk) noexcept {
    const auto first_is_mux = first_chunk.pdsch_csi_mux_id != 0;
    const auto chunk_is_mux = chunk.pdsch_csi_mux_id != 0;
    return first_is_mux == chunk_is_mux && chunk.pdsch_csi_mux_id == first_chunk.pdsch_csi_mux_id;
}

[[nodiscard]] bool
has_compatible_ssb_modcomp_width(const PrbChunk &first_chunk, const PrbChunk &chunk) noexcept {
    if (first_chunk.channel_type != ChannelType::Ssb) {
        return true;
    }
    return get_modcomp_iq_width(chunk.qam_order) == get_modcomp_iq_width(first_chunk.qam_order);
}

[[nodiscard]] bool
has_compatible_pdsch_dmrs_collapse(const PrbChunk &first_chunk, const PrbChunk &chunk) noexcept {
    if (first_chunk.channel_type != ChannelType::Pdsch ||
        chunk.channel_type != ChannelType::Pdsch) {
        return true;
    }
    // Muxed PDSCH/CSI-RS chunks are already 1-symbol and share a section ID.
    // Splitting them by DMRS bitmap leaves CSI-RS in the first UE's message
    // with no PDSCH partner for later PRBs (pattern 89: 0xc0c vs 0x804).
    if (first_chunk.pdsch_csi_mux_id != 0 || chunk.pdsch_csi_mux_id != 0) {
        return true;
    }

    const bool first_uses_dmrs_collapse = uses_dmrs_region_collapse(first_chunk);
    const bool chunk_uses_dmrs_collapse = uses_dmrs_region_collapse(chunk);
    if (first_uses_dmrs_collapse != chunk_uses_dmrs_collapse) {
        return false;
    }

    // Collapsed PDSCH chunks share one radio header; their DMRS/data region walk
    // must therefore produce the same symbol boundaries.
    return !first_uses_dmrs_collapse || (chunk.dmrs_sym_bitmap == first_chunk.dmrs_sym_bitmap &&
                                         chunk.dmrs_config == first_chunk.dmrs_config &&
                                         chunk.num_of_symbols == first_chunk.num_of_symbols);
}

[[nodiscard]] bool
has_compatible_non_mux_fields(const PrbChunk &first_chunk, const PrbChunk &chunk) noexcept {
    if (first_chunk.pdsch_csi_mux_id != 0) {
        return true;
    }
    return chunk.channel_type == first_chunk.channel_type &&
           chunk.freq_density == first_chunk.freq_density;
}

/**
 * Find the end index for a group of chunks that can share a C-plane message
 *
 * For non-mux chunks: grouped by start_symbol_index, channel_type,
 * port_mask, freq_density. For mux chunks: only enforce start_symbol_index
 * and port_mask (channel_type, freq_density, beam_mapping, and DMRS bitmap
 * are per-section fields). PrbChunk sort puts port_mask before channel_type
 * for muxed chunks so a muxed PDSCH/CSI-RS pair with the same port stays
 * adjacent and lands in one message. PRACH chunks are never grouped.
 *
 * @param[in] chunks PRB chunks to search
 * @param[in] group_start Start index of the group
 * @return End index (exclusive) of the group
 */
[[nodiscard]] std::size_t
find_chunk_group_end(const std::vector<PrbChunk> &chunks, const std::size_t group_start) {
    const auto &first_chunk = chunks.at(group_start);

    std::size_t group_end = group_start + 1;
    while (group_end < chunks.size()) {
        const auto &chunk = chunks.at(group_end);

        if (!has_same_message_constraints(first_chunk, chunk)) {
            break;
        }

        if (!has_same_mux_identity(first_chunk, chunk)) {
            break;
        }

        if (!has_compatible_ssb_modcomp_width(first_chunk, chunk)) {
            break;
        }

        if (!has_compatible_pdsch_dmrs_collapse(first_chunk, chunk)) {
            break;
        }

        if (!has_compatible_non_mux_fields(first_chunk, chunk)) {
            break;
        }

        ++group_end;
    }
    return group_end;
}

/**
 * Validate section ID ranges don't overlap (UL only)
 *
 * @param[in] direction Data direction
 * @param[in] section_ids Section ID state to validate
 * @return Error code if overlap detected, Success otherwise
 */
[[nodiscard]] std::error_code
validate_section_id_ranges(const oran_pkt_dir direction, const SectionIdState &section_ids) {
    if (direction != DIRECTION_UPLINK) {
        return {};
    }

    if (section_ids.section_id >= section_ids.section_id_start_srs) {
        NVLOGW_FMT(
                log_tag::FAPI,
                "Section ID overlap: PUSCH/PUCCH {} >= SRS start {}",
                section_ids.section_id,
                section_ids.section_id_start_srs);
        return OranErrc::SectionIdOverlap;
    }

    if (section_ids.section_id_srs >= section_ids.section_id_start_prach) {
        NVLOGW_FMT(
                log_tag::FAPI,
                "Section ID overlap: SRS {} >= PRACH start {}",
                section_ids.section_id_srs,
                section_ids.section_id_start_prach);
        return OranErrc::SectionIdOverlap;
    }

    if (section_ids.section_id_prach >= section_ids.section_id_start_ulpi) {
        NVLOGW_FMT(
                log_tag::FAPI,
                "Section ID overlap: PRACH {} >= ULPI start {}",
                section_ids.section_id_prach,
                section_ids.section_id_start_ulpi);
        return OranErrc::SectionIdOverlap;
    }

    // section_id_ulpi is the *next free* id (get_and_increment_section_id post-increments),
    // so a slot that legitimately emitted MAX_CPLANE_SECTION_ID leaves it one past the
    // ceiling. Only a value beyond that means an id above the 12-bit field was handed out.
    if (section_ids.section_id_ulpi > static_cast<std::uint16_t>(MAX_CPLANE_SECTION_ID + 1U)) {
        NVLOGW_FMT(
                log_tag::FAPI,
                "Section ID overlap: ULPI {} exceeds 12-bit sectionId ceiling {}",
                section_ids.section_id_ulpi,
                MAX_CPLANE_SECTION_ID);
        return OranErrc::SectionIdOverlap;
    }

    return {};
}

/// Result of alternate PRB range adjustment for CSI-RS density 0.5
struct AlternatePrbRange final {
    std::uint16_t rb_start{};
    std::uint16_t rb_size{};
};

/// Compute effective PRB range for alternate PRB addressing (density 0.5)
[[nodiscard]] AlternatePrbRange compute_alternate_prb_range(
        std::uint16_t rb_start, std::uint16_t rb_size, CsiRsFreqDensity density) {
    // Adjust startPrbc if not aligned with even/odd requirement
    // freq_density 0 = even PRBs, freq_density 1 = odd PRBs
    const bool want_even = (density == CsiRsFreqDensity::Dot5Even);
    const bool start_is_even = ((rb_start & 1U) == 0);

    std::uint16_t effective_start = rb_start;
    std::uint16_t effective_size = rb_size;

    if (want_even != start_is_even) {
        effective_start = static_cast<std::uint16_t>(rb_start + 1);
        effective_size = static_cast<std::uint16_t>(rb_size - 1);
    }

    // numPrbc is count of allocated PRBs (half the span)
    effective_size = static_cast<std::uint16_t>((effective_size + 1) / 2);

    return {effective_start, effective_size};
}

/// Entry in the mux registry tracking PDSCH section for CSI-RS lookback
struct MuxEntry final {
    std::uint16_t mux_id{};
    std::uint16_t prb_start{}; //!< PRB range start (to match split sections)
    std::uint64_t port_mask{}; //!< Pair-local flow mask for this mux section
    std::uint16_t section_idx{};
};

/// Registry for tracking PDSCH/CSI-RS multiplexing pairs
struct MuxRegistry final {
    std::array<MuxEntry, MAX_MUX_ENTRIES> entries{};
    std::size_t count{};

    void clear() noexcept { count = 0; }

    /// Find entry by (mux_id, prb_start, port_mask) - needed for PRB section splitting
    [[nodiscard]] std::optional<MuxEntry>
    find(std::uint16_t mux_id, std::uint16_t prb_start, std::uint64_t port_mask) const {
        for (std::size_t i = 0; i < count; ++i) {
            const auto &entry = entries.at(i);
            if (entry.mux_id == mux_id && entry.prb_start == prb_start &&
                entry.port_mask == port_mask) {
                return entry;
            }
        }
        return std::nullopt;
    }

    [[nodiscard]] bool
    insert(std::uint16_t mux_id,
           std::uint16_t prb_start,
           std::uint64_t port_mask,
           std::uint16_t section_idx) {
        if (count >= entries.size()) {
            NVLOGW_FMT(
                    log_tag::CPLANE,
                    "MuxRegistry overflow: {} entries exceeds MAX_MUX_ENTRIES={}",
                    count + 1,
                    MAX_MUX_ENTRIES);
            return false;
        }
        entries.at(count++) = {mux_id, prb_start, port_mask, section_idx};
        return true;
    }
};

/// Result of resolving section ID for mux handling
struct MuxSectionResult final {
    std::uint16_t section_id{};
    std::uint16_t lookback_index{};
    bool is_csirs_of_mux{};
    std::error_code error;
};

/// Resolve section ID for a chunk, handling PDSCH/CSI-RS multiplexing
[[nodiscard]] MuxSectionResult resolve_mux_section_id(
        const PrbChunk &chunk,
        std::uint16_t current_prb,
        std::size_t current_section_idx,
        std::size_t current_message_section_start,
        SectionIdState &section_ids,
        MuxRegistry &mux_registry,
        const std::vector<OranCPlaneSectionInfo> &existing_sections) {

    if (chunk.pdsch_csi_mux_id == 0) {
        // Non-muxed chunk - get new section ID
        return {get_and_increment_section_id(chunk.channel_type, section_ids), 0, false, {}};
    }

    const auto existing = mux_registry.find(chunk.pdsch_csi_mux_id, current_prb, chunk.port_mask);

    if (!existing.has_value()) {
        if (chunk.channel_type != ChannelType::Pdsch) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "CSI-RS mux chunk has no preceding PDSCH pair "
                    "(mux_id={}, prb={}, port=0x{:x})",
                    chunk.pdsch_csi_mux_id,
                    current_prb,
                    chunk.port_mask);
            return {0, 0, false, OranErrc::InvalidParameter};
        }

        // First chunk of mux pair (PDSCH) - record section index
        if (!mux_registry.insert(
                    chunk.pdsch_csi_mux_id,
                    current_prb,
                    chunk.port_mask,
                    static_cast<std::uint16_t>(current_section_idx))) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "PDSCH/CSI-RS mux registry full (mux_id={}, prb={}, port=0x{:x})",
                    chunk.pdsch_csi_mux_id,
                    current_prb,
                    chunk.port_mask);
            return {0, 0, false, OranErrc::TooManyPdschCsiMuxEntries};
        }
        return {get_and_increment_section_id(chunk.channel_type, section_ids), 0, false, {}};
    }

    if (chunk.channel_type != ChannelType::CsiRs) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "PDSCH mux chunk collided with existing mux registry entry "
                "(mux_id={}, prb={}, port=0x{:x})",
                chunk.pdsch_csi_mux_id,
                current_prb,
                chunk.port_mask);
        return {0, 0, false, OranErrc::InvalidParameter};
    }

    if (existing->section_idx < current_message_section_start) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "PDSCH/CSI-RS mux lookback crosses C-plane message boundary "
                "(mux_id={}, prb={}, port=0x{:x}, pdsch_section={}, "
                "message_start={}, current_section={})",
                chunk.pdsch_csi_mux_id,
                current_prb,
                chunk.port_mask,
                existing->section_idx,
                current_message_section_start,
                current_section_idx);
        return {0, 0, false, OranErrc::InvalidParameter};
    }

    // Second chunk of mux pair (CSI-RS) - set lookback and copy section ID
    const auto lookback = static_cast<std::uint16_t>(current_section_idx - existing->section_idx);
    // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
    const auto section_id = static_cast<std::uint16_t>(
            existing_sections[existing->section_idx].sect_1.sectionId.get());
    // NOLINTEND(cppcoreguidelines-pro-type-union-access)
    return {section_id, lookback, true, {}};
}

/// Compute effective PRB range, handling alternate PRB addressing for CSI-RS density 0.5.
[[nodiscard]] tl::expected<AlternatePrbRange, std::error_code>
compute_effective_prb_range(const PrbChunk &chunk) {
    const bool uses_alt = uses_alternate_prb(chunk.freq_density);
    if (!uses_alt) {
        return AlternatePrbRange{chunk.rb_start, chunk.rb_size};
    }
    const auto range =
            compute_alternate_prb_range(chunk.rb_start, chunk.rb_size, chunk.freq_density);
    if (range.rb_size == 0) {
        NVLOGW_FMT(
                log_tag::CPLANE,
                "Alternate PRB range adjusted to zero effective size (rb_start={}, rb_size={})",
                chunk.rb_start,
                chunk.rb_size);
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }
    return range;
}

/// Attach a single-section modcomp SE5 extension to a serialized section.
[[nodiscard]] std::error_code attach_single_modcomp_ext5(
        const PrbChunk &chunk, const float bw_scaler, OranCPlaneSectionInfo &section) {
    auto build_result = build_modcomp_ext5(chunk, bw_scaler);
    if (!build_result) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Failed to build modcomp SE5 for section at rb_start={}, rb_size={}: {}",
                chunk.rb_start,
                chunk.rb_size,
                build_result.error().message());
        return make_error_code(OranErrc::ModCompExt5BuildFailed);
    }

    if (has_ext(section.ext_mask, SectionExtMask::Ext11)) {
        build_result->ext5_hdr.ef = 1; // NOLINT(cppcoreguidelines-pro-type-union-access)
    }

    section.ext5_hdr = build_result->ext5_hdr;
    section.ext5_wire = build_result->ext5_wire;
    section.ext_mask |= SectionExtMask::Ext5;
    section.modcomp_scaling = build_result->scaling;
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access)
    section.sect_1.ef = 1;
    return {};
}

/// Attach modcomp SE5 extension to a section. No-op when modcomp is disabled.
/// For non-muxed sections: builds ext5 from chunk params. For a muxed CSI-RS section:
/// builds the section's own single-group SE5 but with the relative csf derived against the
/// paired (higher-order) PDSCH section. PDSCH and CSI-RS remain separate sections, each
/// describing only its own reMask (O-RAN mcScaleReMask-within-reMask compliance).
[[nodiscard]] std::error_code attach_modcomp_ext5(
        const PrbChunk &chunk,
        const float bw_scaler,
        const bool modcomp_enabled,
        OranCPlaneSectionInfo &section,
        CPlaneSlotData &slot_data) {

    if (!modcomp_enabled) {
        return {};
    }

    if (!section.csirs_of_multiplex_pdsch_csirs) {
        return attach_single_modcomp_ext5(chunk, bw_scaler, section);
    }

    // PDSCH+CSI-RS overlap: keep wire SE5 single-section, but carry the CSI-RS group in
    // paired PDSCH GPU-side metadata for U-plane modcomp.
    if (section.section_id_lookback_index == 0) {
        return attach_single_modcomp_ext5(chunk, bw_scaler, section);
    }

    auto &pdsch_section =
            slot_data.sections.at(slot_data.sections.size() - section.section_id_lookback_index);

    if (!has_ext(pdsch_section.ext_mask, SectionExtMask::Ext5) || !pdsch_section.modcomp_scaling) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "ModComp CSI-RS overlap: paired PDSCH section missing ext5/scaling at rb_start={}",
                chunk.rb_start);
        return make_error_code(OranErrc::ModCompCsiRsOverlapBuildFailed);
    }

    // CSI-RS REs are jointly modulation-compressed with the higher-order PDSCH, so the
    // CSI-RS (lower-order) group takes the relative csf derived against the PDSCH QAM.
    // PDSCH and CSI-RS occupy disjoint REs in separate C-plane sections (reMask ~0x222 vs
    // 0x222), so each wire SE5 must describe only its own reMask: O-RAN requires every
    // mcScaleReMask bit to lie within the section reMask.
    const auto pdsch_qam = pdsch_section.modcomp_scaling->qam_order;
    const auto csf = determine_csf(
            get_modcomp_iq_width(pdsch_qam),
            get_modcomp_iq_width(QamOrder::Qpsk),
            DEFAULT_CSF,
            false);

    if (const auto ec = attach_single_modcomp_ext5(chunk, bw_scaler, section)) {
        return ec;
    }
    if (!section.modcomp_scaling) {
        return make_error_code(OranErrc::ModCompCsiRsOverlapBuildFailed);
    }
    const auto &csirs_scaling = *section.modcomp_scaling;
    [[maybe_unused]] auto [csirs_local, unused_local] = section.ext5_wire.extract();
    csirs_local.csf = csf.csf_curr;
    section.ext5_wire.populate(csirs_local);

    auto &pdsch_scaling = *pdsch_section.modcomp_scaling;
    pdsch_scaling.scaling_value_1 = csirs_scaling.scaling_value_0;
    pdsch_scaling.csf_1 = csirs_local.csf;
    pdsch_scaling.re_mask_1 = csirs_local.re_mask;
    pdsch_scaling.iq_width = calculate_max_iq_width(pdsch_scaling.iq_width, csirs_scaling.iq_width);
    pdsch_scaling.num_sections = 2;
    return {};
}

/// Record the message-level ModComp IQ width (max across modcomp sections) and
/// enable SE5. DL udCompHdr stays 0 (O-RAN: UL-only); width is carried in
/// OranCPlaneMsgInfo::modcomp_iq_width.
void set_modcomp_msg_metadata(
        const CPlaneSlotData &slot_data,
        const std::uint32_t section_pool_offset,
        const std::uint8_t section_count,
        OranCPlaneMsgInfo &msg_info) {
    std::uint8_t max_iq_width = 0;
    for (std::size_t i = section_pool_offset; i < section_pool_offset + section_count; ++i) {
        const auto &scaling = slot_data.sections[i].modcomp_scaling;
        if (scaling.has_value()) {
            max_iq_width = calculate_max_iq_width(max_iq_width, scaling->iq_width);
        }
    }

    if (max_iq_width > 0) {
        msg_info.modcomp_iq_width = max_iq_width;
        msg_info.section_ext_mask |= SectionExtMask::Ext5;
    }
}

/// PRG size for this chunk: dynamic source overrides static.
[[nodiscard]] tl::expected<std::uint16_t, std::error_code>
chunk_prg_size(const PrbChunk &chunk, const CPlaneSlotData &slot_data) noexcept {
    if (chunk.bfw.dynamic_source_mode == DynamicBfwSourceMode::Scalar) {
        const auto idx = chunk.bfw.dynamic_source_index;
        if (idx >= slot_data.bfw.dynamic_source_descriptors.size()) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "chunk_prg_size: dynamic_source_index {} out of range (size={})",
                    idx,
                    slot_data.bfw.dynamic_source_descriptors.size());
            return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
        }
        return slot_data.bfw.dynamic_source_descriptors[idx].prg_size;
    }
    if (chunk.bfw.dynamic_source_mode == DynamicBfwSourceMode::PerPort) {
        const auto first_ap = first_active_port(chunk.port_mask);
        if (!first_ap) {
            return tl::unexpected(first_ap.error());
        }
        const auto source_index = dynamic_source_index_for_port(chunk, *first_ap);
        if (!source_index) {
            return tl::unexpected(source_index.error());
        }
        const auto idx = *source_index;
        if (idx >= slot_data.bfw.dynamic_source_descriptors.size()) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "chunk_prg_size: dynamic_source_index {} out of range (size={})",
                    idx,
                    slot_data.bfw.dynamic_source_descriptors.size());
            return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
        }
        return slot_data.bfw.dynamic_source_descriptors[idx].prg_size;
    }
    return chunk.bfw.static_prg_size;
}

/// PRBs per section. Only dynamic-BFW chunks need PRG-aligned splits;
/// copy_dynamic_bfw_bundle / chain_dynamic_bfw_fragment require
/// `(section_start_prbc - source.start_prb) % prg_size == 0`. Static BFW
/// emits beam IDs per bundle with no PRG-relative offset.
[[nodiscard]] tl::expected<std::uint16_t, std::error_code> compute_prbs_in_section(
        const PrbChunk &chunk,
        const CPlaneSlotData &slot_data,
        const std::uint16_t remaining_prbs,
        const bool full_bw) noexcept {
    if (full_bw) {
        return remaining_prbs;
    }
    if (remaining_prbs <= MAX_PRBS_PER_SECTION) {
        return remaining_prbs;
    }
    if (!chunk.bfw.has_dynamic_source()) {
        return std::min(remaining_prbs, MAX_PRBS_PER_SECTION);
    }
    const auto prg_result = chunk_prg_size(chunk, slot_data);
    if (!prg_result) {
        return tl::unexpected(prg_result.error());
    }
    const auto prg = *prg_result;
    const bool needs_alignment = prg > 0 && prg < MAX_PRBS_PER_SECTION;
    if (needs_alignment) {
        return static_cast<std::uint16_t>((MAX_PRBS_PER_SECTION / prg) * prg);
    }
    return std::min(remaining_prbs, MAX_PRBS_PER_SECTION);
}

[[nodiscard]] std::error_code
propagate_bfw_metadata_to_section(const PrbChunk &chunk, OranCPlaneSectionInfo &section) {
    section.beam_mapping = chunk.beam_mapping;

    if (chunk.bfw.dynamic_source_mode == DynamicBfwSourceMode::PerPort) {
        section.dynamic_bfw_source_mode = DynamicBfwSourceMode::PerPort;
        const auto first_ap = first_active_port(chunk.port_mask);
        if (!first_ap) {
            return first_ap.error();
        }
        const auto first_src = dynamic_source_index_for_port(chunk, *first_ap);
        if (!first_src) {
            return first_src.error();
        }
        section.ext11_wire.bfw_source_index = *first_src;
    } else if (chunk.bfw.dynamic_source_mode == DynamicBfwSourceMode::Scalar) {
        section.dynamic_bfw_source_mode = DynamicBfwSourceMode::Scalar;
        section.ext11_wire.bfw_source_index = chunk.bfw.dynamic_source_index;
    }

    section.ext11_wire.static_bfw_prg_size = chunk.bfw.static_prg_size;
    section.ext11_wire.static_bfw_num_prgs = chunk.bfw.static_num_prgs;
    return {};
}

/// Process a single chunk into one or more sections (splitting by MAX_PRBS_PER_SECTION).
/// For CSI-RS with density 0.5, adjusts startPrbc/numPrbc for alternate PRB.
/// For PDSCH/CSI-RS mux, tracks pairs via section_id_lookback_index.
// NOLINTBEGIN(readability-function-cognitive-complexity) inherently branchy low-level
// chunk-to-section packing logic
[[nodiscard]] tl::expected<std::uint16_t, std::error_code> process_single_chunk(
        const PrbChunk &chunk,
        const std::optional<DmrsRegionOverrides> &overrides,
        SectionIdState &section_ids,
        MuxRegistry &mux_registry,
        CPlaneSlotData &slot_data,
        const std::size_t current_message_section_start,
        const float bw_scaler,
        const bool modcomp_enabled,
        const std::uint16_t bandwidth_prbs) {

    const auto prb_range = compute_effective_prb_range(chunk);
    if (!prb_range) {
        return tl::unexpected(prb_range.error());
    }
    const auto [effective_rb_start, effective_rb_size] = *prb_range;
    const bool uses_alt_prb = uses_alternate_prb(chunk.freq_density);

    // Mux chunks carry per-symbol RE masks (CSI-RS complement for PDSCH, CSI-RS
    // pattern for CSI-RS) that must not be overwritten by DMRS region overrides.
    // Non-mux PDSCH may still have CSI-RS/ZP rate matching applied; combine that
    // chunk mask with the DMRS/data-region mask instead of replacing it.
    auto re_mask = chunk.re_mask;
    if (overrides && chunk.pdsch_csi_mux_id == 0 && chunk.channel_type == ChannelType::Pdsch) {
        re_mask = static_cast<std::uint16_t>(chunk.re_mask & overrides->re_mask);
    }
    const auto num_of_symbols = overrides ? overrides->num_of_symbols : chunk.num_of_symbols;

    std::uint16_t section_count{};
    std::uint16_t remaining_prbs = effective_rb_size;
    std::uint16_t current_prb = effective_rb_start;

    const bool full_bw = (bandwidth_prbs > 0) && (effective_rb_size == bandwidth_prbs);

    // A muxed CSI-RS section must use the PDSCH pair's startPrbc/numPrbc.
    // Dynamic BFW splits PDSCH on a PRG boundary (254 for prg=2) while a
    // static CSI-RS chunk splits at 255, so the second piece never finds
    // its PDSCH partner (90613: prb 255, port 0xc).
    if (chunk.channel_type == ChannelType::CsiRs && chunk.pdsch_csi_mux_id != 0) {
        const auto range_end = static_cast<std::uint32_t>(effective_rb_start) + effective_rb_size;
        for (std::size_t i = 0; i < mux_registry.count; ++i) {
            const auto &entry = mux_registry.entries.at(i);
            if (entry.mux_id != chunk.pdsch_csi_mux_id || entry.port_mask != chunk.port_mask ||
                entry.prb_start < effective_rb_start ||
                static_cast<std::uint32_t>(entry.prb_start) >= range_end) {
                continue;
            }
            const auto &pdsch_section = slot_data.sections.at(entry.section_idx);
            // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
            const auto pdsch_start =
                    static_cast<std::uint16_t>(pdsch_section.sect_1.startPrbc.get());
            const auto pdsch_num = static_cast<std::uint16_t>(pdsch_section.sect_1.numPrbc.get());
            const auto pdsch_rb = static_cast<std::uint8_t>(pdsch_section.sect_1.rb.get());
            // NOLINTEND(cppcoreguidelines-pro-type-union-access)

            const auto mux_result = resolve_mux_section_id(
                    chunk,
                    pdsch_start,
                    slot_data.sections.size(),
                    current_message_section_start,
                    section_ids,
                    mux_registry,
                    slot_data.sections);
            if (mux_result.error) {
                return tl::unexpected(mux_result.error);
            }

            OranCPlaneSectionInfo section{};
            section.section_id_lookback_index = mux_result.lookback_index;
            section.csirs_of_multiplex_pdsch_csirs = mux_result.is_csirs_of_mux;
            // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
            auto &sect = section.sect_1;
            sect.sectionId = mux_result.section_id;
            sect.rb = pdsch_rb;
            sect.symInc = 0;
            sect.startPrbc = pdsch_start;
            sect.numPrbc = static_cast<std::uint8_t>(pdsch_num);
            sect.reMask = re_mask;
            sect.numSymbol = num_of_symbols;
            sect.ef = 0;
            sect.beamId = 0;
            // NOLINTEND(cppcoreguidelines-pro-type-union-access)

            if (const auto ec = propagate_bfw_metadata_to_section(chunk, section)) {
                return tl::unexpected(ec);
            }
            auto modcomp_chunk = overrides ? apply_dmrs_overrides(chunk, *overrides) : chunk;
            modcomp_chunk.re_mask = re_mask;
            if (const auto modcomp_ec = attach_modcomp_ext5(
                        modcomp_chunk, bw_scaler, modcomp_enabled, section, slot_data);
                modcomp_ec) {
                return tl::unexpected(modcomp_ec);
            }
            if (const auto ec = ensure_vector_capacity(slot_data.sections, "sections")) {
                return tl::unexpected(ec);
            }
            slot_data.sections.push_back(section);
            ++section_count;
        }
        if (section_count > 0) {
            return section_count;
        }
    }

    while (remaining_prbs > 0) {
        const auto prbs_result = compute_prbs_in_section(chunk, slot_data, remaining_prbs, full_bw);
        if (!prbs_result) {
            return tl::unexpected(prbs_result.error());
        }
        const std::uint16_t prbs_in_section = *prbs_result;

        const auto mux_result = resolve_mux_section_id(
                chunk,
                current_prb,
                slot_data.sections.size(),
                current_message_section_start,
                section_ids,
                mux_registry,
                slot_data.sections);
        if (mux_result.error) {
            return tl::unexpected(mux_result.error);
        }

        OranCPlaneSectionInfo section{};
        section.section_id_lookback_index = mux_result.lookback_index;
        section.csirs_of_multiplex_pdsch_csirs = mux_result.is_csirs_of_mux;

        // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
        auto &sect = section.sect_1;
        sect.sectionId = mux_result.section_id;
        sect.rb = uses_alt_prb ? 1 : 0;
        sect.symInc = 0;
        sect.startPrbc = current_prb;
        sect.numPrbc = full_bw ? 0 : static_cast<std::uint8_t>(prbs_in_section);
        sect.reMask = re_mask;
        sect.numSymbol = num_of_symbols;
        sect.ef = 0;
        sect.beamId = 0;
        // NOLINTEND(cppcoreguidelines-pro-type-union-access)

        if (const auto ec = propagate_bfw_metadata_to_section(chunk, section)) {
            return tl::unexpected(ec);
        }

        auto modcomp_chunk = overrides ? apply_dmrs_overrides(chunk, *overrides) : chunk;
        modcomp_chunk.re_mask = re_mask;
        const auto modcomp_ec =
                attach_modcomp_ext5(modcomp_chunk, bw_scaler, modcomp_enabled, section, slot_data);
        if (modcomp_ec) {
            return tl::unexpected(modcomp_ec);
        }

        if (const auto ec = ensure_vector_capacity(slot_data.sections, "sections")) {
            return tl::unexpected(ec);
        }
        slot_data.sections.push_back(section);

        current_prb = static_cast<std::uint16_t>(
                current_prb + (uses_alt_prb ? prbs_in_section * 2 : prbs_in_section));
        remaining_prbs -= prbs_in_section;
        ++section_count;
    }

    return section_count;
}
// NOLINTEND(readability-function-cognitive-complexity)

/// Process a range of chunks into sections, optionally applying DMRS overrides.
[[nodiscard]] tl::expected<std::uint16_t, std::error_code> process_chunks_into_sections(
        const ChunkRange &range,
        SectionIdState &section_ids,
        MuxRegistry &mux_registry,
        CPlaneSlotData &slot_data,
        const std::size_t current_message_section_start,
        const OranCPlaneConfig &config,
        const std::optional<DmrsRegionOverrides> &overrides = std::nullopt) {
    std::uint16_t section_count{};
    const bool modcomp_enabled = is_modulation_compression(config.ru_config.dl_compression_method);
    const float bw_scaler =
            modcomp_enabled ? calculate_bandwidth_scaler(config.bandwidth_prbs) : 0.0F;

    for (std::size_t i = range.start; i < range.end; ++i) {
        const auto result = process_single_chunk(
                range.chunks[i],
                overrides,
                section_ids,
                mux_registry,
                slot_data,
                current_message_section_start,
                bw_scaler,
                modcomp_enabled,
                config.bandwidth_prbs);
        if (!result.has_value()) {
            return tl::unexpected(result.error());
        }
        section_count += *result;
    }

    return section_count;
}

} // namespace

namespace {

/// Helper: build a single-section SE5 result from computed section params
// NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
[[nodiscard]] ModCompBuildResult make_single_section_result(
        const std::uint16_t re_mask, const ModCompSectionResult &result, const QamOrder qam_order) {
    ModCompBuildResult out{};
    out.ext5_hdr.extType = ORAN_CMSG_SECTION_EXT_TYPE_5;
    out.ext5_hdr.ef = 0;
    out.ext5_wire.populate(ModCompSectionParams{
            .re_mask = re_mask,
            .scale_offset = result.scale_offset,
            .csf = get_single_section_csf(qam_order)});
    out.scaling = {
            .scaling_value_0 = result.scaling_value,
            .scaling_value_1 = std::nullopt,
            .csf_1 = std::nullopt,
            .re_mask_1 = std::nullopt,
            .iq_width = result.iq_width,
            .num_sections = 1,
            .qam_order = qam_order};
    return out;
}
// NOLINTEND(cppcoreguidelines-pro-type-union-access)

} // namespace

tl::expected<ModCompBuildResult, std::error_code>
build_modcomp_ext5(const PrbChunk &chunk, const float bw_scaler) {

    static constexpr float SQRT_2 = std::numbers::sqrt2_v<float>;

    // Non-muxed DMRS-only (beta * SQRT_2, QPSK, 1-section SE5)
    if (chunk.channel_type == ChannelType::PdschDmrs) {
        const auto result = compute_modcomp_section(chunk.beta * SQRT_2, QamOrder::Qpsk, bw_scaler);
        if (!result) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "ModComp SE5: non-muxed DMRS scaler encoding failed, beta={}, bw_scaler={}",
                    chunk.beta,
                    bw_scaler);
            return tl::unexpected(make_error_code(OranErrc::ModCompScalerEncodingFailed));
        }
        return make_single_section_result(chunk.re_mask, *result, QamOrder::Qpsk);
    }

    // PDCCH under modcomp: cuPHY emits a 2-section SE5 splitting the CORESET REs
    // into DMRS REs and data REs (both QPSK, same beta -> identical scaling). This is done
    // to match the existing TVs. TODO revisit this coalesce into a single mc section once the
    // TVs are updated.
    if (chunk.channel_type == ChannelType::Pdcch) {
        static constexpr std::uint16_t PDCCH_DMRS_RE_MASK = 0x0444;
        const auto result = compute_modcomp_section(chunk.beta, QamOrder::Qpsk, bw_scaler);
        if (!result) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "ModComp SE5: PDCCH scaler encoding failed, beta={}, bw_scaler={}",
                    chunk.beta,
                    bw_scaler);
            return tl::unexpected(make_error_code(OranErrc::ModCompScalerEncodingFailed));
        }
        const ModCompSectionParams section1{
                .re_mask = PDCCH_DMRS_RE_MASK,
                .scale_offset = result->scale_offset,
                .csf = DEFAULT_CSF,
        };
        const ModCompSectionParams section2{
                .re_mask = get_data_re_mask(PDCCH_DMRS_RE_MASK),
                .scale_offset = result->scale_offset,
                .csf = DEFAULT_CSF,
        };
        ModCompBuildResult out{};
        // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
        out.ext5_hdr.extType = ORAN_CMSG_SECTION_EXT_TYPE_5;
        out.ext5_hdr.ef = 0;
        // NOLINTEND(cppcoreguidelines-pro-type-union-access)
        out.ext5_wire.populate(section1, section2);
        out.scaling = {
                .scaling_value_0 = result->scaling_value,
                .scaling_value_1 = result->scaling_value,
                .csf_1 = section2.csf,
                .re_mask_1 = section2.re_mask,
                .iq_width = result->iq_width,
                .num_sections = 2,
                .qam_order = QamOrder::Qpsk};
        return out;
    }

    // Single-modulation (not muxed DMRS)
    if (!is_dmrs_muxed(chunk.dmrs_config)) {
        const auto result = compute_modcomp_section(chunk.beta, chunk.qam_order, bw_scaler);
        if (!result) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "ModComp SE5: scaler encoding failed, qam_order={}, beta={}, bw_scaler={}",
                    wise_enum::to_string(chunk.qam_order),
                    chunk.beta,
                    bw_scaler);
            return tl::unexpected(make_error_code(OranErrc::ModCompScalerEncodingFailed));
        }
        return make_single_section_result(chunk.re_mask, *result, chunk.qam_order);
    }

    // Muxed DMRS+data dual-section
    // Section 1: DMRS (always QPSK)
    const auto dmrs_result = compute_modcomp_section(chunk.beta, QamOrder::Qpsk, bw_scaler);
    if (!dmrs_result) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "ModComp SE5 build failed: DMRS section encoding error, beta={}, bw_scaler={}",
                chunk.beta,
                bw_scaler);
        return tl::unexpected(make_error_code(OranErrc::ModCompScalerEncodingFailed));
    }

    // Section 2: Data (actual QAM order)
    const auto data_result = compute_modcomp_section(chunk.beta, chunk.qam_order, bw_scaler);
    if (!data_result) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "ModComp SE5 build failed: data section encoding error for "
                "qam_order={}, beta={}, bw_scaler={}",
                wise_enum::to_string(chunk.qam_order),
                chunk.beta,
                bw_scaler);
        return tl::unexpected(make_error_code(OranErrc::ModCompScalerEncodingFailed));
    }

    // CSF: second section uses mixed-MCS logic
    const auto csf =
            determine_csf(dmrs_result->iq_width, data_result->iq_width, DEFAULT_CSF, false);

    // RE masks: chunk.re_mask was set to DMRS RE pattern during DMRS split
    const std::uint16_t dmrs_re_mask = chunk.re_mask;
    const std::uint16_t data_re_mask = get_data_re_mask(dmrs_re_mask);

    const ModCompSectionParams section1{
            .re_mask = dmrs_re_mask,
            .scale_offset = dmrs_result->scale_offset,
            .csf = csf.prev_modified ? csf.csf_prev : DEFAULT_CSF,
    };
    const ModCompSectionParams section2{
            .re_mask = data_re_mask,
            .scale_offset = data_result->scale_offset,
            .csf = csf.csf_curr,
    };

    ModCompBuildResult out{};
    // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
    out.ext5_hdr.extType = ORAN_CMSG_SECTION_EXT_TYPE_5;
    out.ext5_hdr.ef = 0;
    // NOLINTEND(cppcoreguidelines-pro-type-union-access)
    out.ext5_wire.populate(section1, section2);
    out.scaling = {
            .scaling_value_0 = dmrs_result->scaling_value,
            .scaling_value_1 = data_result->scaling_value,
            .csf_1 = section2.csf,
            .re_mask_1 = section2.re_mask,
            .iq_width = calculate_max_iq_width(dmrs_result->iq_width, data_result->iq_width),
            .num_sections = 2,
            .qam_order = chunk.qam_order};
    return out;
}

tl::expected<std::size_t, std::error_code> sort_and_merge_prb_chunks(std::span<PrbChunk> chunks) {
    if (chunks.size() < 2) {
        return chunks.size();
    }

    // Single-pass handles the primary MU-MIMO case (same contiguous RB range,
    // different port masks) optimally. For non-contiguous per-UE allocations,
    // some port-merge opportunities may be missed (optimization, not correctness).

    std::sort(chunks.begin(), chunks.end());

    // Two-pointer in-place merge
    std::size_t write_idx = 0;
    for (std::size_t read_idx = 1; read_idx < chunks.size(); ++read_idx) {
        auto &dst = chunks[write_idx];
        const auto &src = chunks[read_idx];

        if (absorb_pdsch_port_subset(dst, src)) {
            continue;
        }
        if (can_merge_chunks_freq(dst, src)) {
            // Merge by computing union of PRB ranges (handles both contiguous and overlapping)
            const auto current_end = static_cast<std::uint32_t>(dst.rb_start) + dst.rb_size;
            const auto next_end = static_cast<std::uint32_t>(src.rb_start) + src.rb_size;
            dst.rb_size =
                    static_cast<std::uint16_t>(std::max(current_end, next_end) - dst.rb_start);
        } else if (can_merge_chunks_port(dst, src)) {
            if (const auto ec = merge_chunks_port_metadata(dst, src)) {
                return tl::unexpected(ec);
            }
            dst.port_mask |= src.port_mask;
        } else {
            ++write_idx;
            if (write_idx != read_idx) {
                chunks[write_idx] = src;
            }
        }
    }

    const auto first_pass_count = write_idx + 1;
    write_idx = 0;
    // The first pass may change RB spans while compacting adjacent frequency ranges. That can
    // expose adjacent port-only merge partners that were not comparable until those spans were
    // normalized. This pass is best-effort: a missed non-adjacent merge affects section count, not
    // correctness.
    for (std::size_t read_idx = 1; read_idx < first_pass_count; ++read_idx) {
        auto &dst = chunks[write_idx];
        const auto &src = chunks[read_idx];
        if (absorb_pdsch_port_subset(dst, src)) {
            continue;
        }
        if (can_merge_chunks_port(dst, src)) {
            if (const auto ec = merge_chunks_port_metadata(dst, src)) {
                return tl::unexpected(ec);
            }
            dst.port_mask |= src.port_mask;
            continue;
        }

        ++write_idx;
        if (write_idx != read_idx) {
            chunks[write_idx] = src;
        }
    }

    return write_idx + 1;
}

namespace {

/// Clamp a section span to the slot; invalid starts map to the full slot.
[[nodiscard]] SingleSectionSpan clamp_section_span(SingleSectionSpan span) noexcept {
    if (span.start_symbol >= MAX_SYMBOLS_PER_SLOT) {
        return {.start_symbol = 0, .num_symbols = MAX_SYMBOLS_PER_SLOT};
    }
    const auto max_num = static_cast<std::uint8_t>(MAX_SYMBOLS_PER_SLOT - span.start_symbol);
    if (span.num_symbols > max_num) {
        span.num_symbols = max_num;
    }
    return span;
}

} // namespace

std::size_t collapse_to_single_section_mode(
        std::span<PrbChunk> chunks, std::uint16_t bandwidth, SingleSectionSpan span) {
    if (chunks.empty()) {
        return 0;
    }

    // Partition: non-PRACH at front, PRACH at end
    auto prach_start = std::partition(chunks.begin(), chunks.end(), [](const PrbChunk &c) {
        return c.channel_type != ChannelType::Prach;
    });

    const auto num_non_prach = static_cast<std::size_t>(std::distance(chunks.begin(), prach_start));
    const auto num_prach = static_cast<std::size_t>(std::distance(prach_start, chunks.end()));

    if (num_non_prach == 0) {
        return chunks.size(); // Only PRACH - nothing to collapse
    }

    SingleSectionSpan collapsed = span;
    if (collapsed.num_symbols == FAPI_ENVELOPE_NUM_SYMBOLS) {
        std::uint32_t min_symbol = chunks[0].start_symbol_index;
        std::uint32_t max_end =
                static_cast<std::uint32_t>(chunks[0].start_symbol_index) + chunks[0].num_of_symbols;
        for (std::size_t i = 1; i < num_non_prach; ++i) {
            min_symbol =
                    std::min(min_symbol, static_cast<std::uint32_t>(chunks[i].start_symbol_index));
            max_end = std::max(
                    max_end,
                    static_cast<std::uint32_t>(chunks[i].start_symbol_index) +
                            chunks[i].num_of_symbols);
        }
        constexpr auto K_U8_MAX =
                static_cast<std::uint32_t>(std::numeric_limits<std::uint8_t>::max());
        collapsed.start_symbol = static_cast<std::uint8_t>(std::min(min_symbol, K_U8_MAX));
        const std::uint32_t num = (max_end > min_symbol) ? (max_end - min_symbol) : 0U;
        collapsed.num_symbols = static_cast<std::uint8_t>(std::min(num, K_U8_MAX));
    }
    collapsed = clamp_section_span(collapsed);

    // Collapse non-PRACH to single full-bandwidth chunk at [0]
    chunks[0].rb_start = 0;
    chunks[0].rb_size = bandwidth;
    chunks[0].re_mask = RE_MASK_ALL_RES;
    chunks[0].start_symbol_index = collapsed.start_symbol;
    chunks[0].num_of_symbols = collapsed.num_symbols;

    // Shift PRACH chunks to positions [1..num_prach]
    const auto non_prach = static_cast<std::ptrdiff_t>(num_non_prach);
    const auto prach_count = static_cast<std::ptrdiff_t>(num_prach);
    std::copy(
            chunks.begin() + non_prach,
            chunks.begin() + non_prach + prach_count,
            chunks.begin() + 1);

    return 1 + num_prach;
}

/// Build a Section Type 1 message header. Pair with `finalize_and_push_section_type1_msg`.
[[nodiscard]] OranCPlaneMsgInfo init_section_type1_msg_info(
        const MessageEmitParams &msg,
        const OranSlotTiming &slot_timing,
        const OranCPlaneConfig &config,
        const std::uint32_t section_pool_offset) {
    OranCPlaneMsgInfo msg_info{};
    msg_info.data_direction = config.direction;
    msg_info.channel_type = msg.channel_type;
    msg_info.section_ext_mask = SectionExtMask::None;
    msg_info.section_pool_offset = section_pool_offset;

    const bool use_configured_timing =
            config.direction == DIRECTION_DOWNLINK &&
            config.ru_config.section_mode == RuSectionMode::SingleSection &&
            config.ru_config.section.num_symbols != FAPI_ENVELOPE_NUM_SYMBOLS;
    const std::uint8_t timing_start_symbol =
            use_configured_timing ? config.ru_config.section.start_symbol : msg.start_symbol;
    const std::uint64_t symbol_time_offset =
            timing_start_symbol * config.numerology.symbol_duration_ns;
    msg_info.tx_window_start = config.tx_windows.tx_window_start + symbol_time_offset;
    msg_info.tx_window_bfw_start = config.tx_windows.tx_window_bfw_start + symbol_time_offset;
    msg_info.tx_window_end = config.tx_windows.tx_window_end + symbol_time_offset;

    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access)
    auto &radio_hdr = msg_info.section_common_hdr.sect_1_common_hdr.radioAppHdr;
    setup_radio_header(radio_hdr, slot_timing, msg.start_symbol, config.direction);

    return msg_info;
}

[[nodiscard]] tl::expected<std::uint8_t, std::error_code>
encode_section_type1_count(const std::uint16_t section_count) {
    if (section_count > MAX_SECTIONS_PER_CPLANE_MESSAGE) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Section Type 1 message has {} sections, exceeds 8-bit header limit {}",
                section_count,
                MAX_SECTIONS_PER_CPLANE_MESSAGE);
        return tl::unexpected(make_error_code(OranErrc::TooManySectionsPerMessage));
    }
    return static_cast<std::uint8_t>(section_count);
}

/// Finalize a Section Type 1 message and push it to slot_data.msg_infos.
[[nodiscard]] std::error_code finalize_and_push_section_type1_msg(
        OranCPlaneMsgInfo &msg_info,
        const std::uint16_t section_count,
        const std::uint32_t section_pool_offset,
        const MessageEmitParams &msg,
        const OranCPlaneConfig &config,
        CPlaneSlotData &slot_data) {
    const auto encoded_section_count = encode_section_type1_count(section_count);
    if (!encoded_section_count.has_value()) {
        return encoded_section_count.error();
    }

    if (is_modulation_compression(config.ru_config.dl_compression_method) &&
        *encoded_section_count > 0) {
        set_modcomp_msg_metadata(slot_data, section_pool_offset, *encoded_section_count, msg_info);
    }

    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access)
    auto &radio_hdr = msg_info.section_common_hdr.sect_1_common_hdr.radioAppHdr;
    radio_hdr.numberOfSections = *encoded_section_count;
    msg_info.num_sections = *encoded_section_count;

    const auto cat_ports = config.port_mask_config.num_ports(msg.channel_type);
    msg_info.port_mask =
            (msg.port_mask == PORT_MASK_ALL_PORTS) ? port_mask_n_bits(cat_ports) : msg.port_mask;
    if (const auto ec = ensure_vector_capacity(slot_data.msg_infos, "msg_infos")) {
        return ec;
    }
    slot_data.msg_infos.push_back(msg_info);
    return {};
}

[[nodiscard]] std::error_code emit_section_type1_message(
        const ChunkRange &range,
        const MessageEmitParams &msg,
        const OranSlotTiming &slot_timing,
        const OranCPlaneConfig &config,
        SectionIdState &section_ids,
        MuxRegistry &mux_registry,
        CPlaneSlotData &slot_data,
        const std::optional<DmrsRegionOverrides> &overrides = std::nullopt) {

    const auto section_pool_offset = static_cast<std::uint32_t>(slot_data.sections.size());
    auto msg_info = init_section_type1_msg_info(msg, slot_timing, config, section_pool_offset);
    mux_registry.clear();

    const auto result = process_chunks_into_sections(
            range, section_ids, mux_registry, slot_data, section_pool_offset, config, overrides);
    if (!result.has_value()) {
        return result.error();
    }

    return finalize_and_push_section_type1_msg(
            msg_info, *result, section_pool_offset, msg, config, slot_data);
}

/// Emit a Section Type 3 PRACH message with one or more sections.
/// PRACH occasions sharing the same symbol, port mask, and filter index are grouped
/// into a single message, each as a separate section with its own freqOffset/PRBs.
[[nodiscard]] std::error_code emit_prach_message(
        const ChunkRange &range,
        const std::uint64_t port_mask,
        const OranSlotTiming &slot_timing,
        const OranCPlaneConfig &config,
        const PrachConfig &prach_config,
        SectionIdState &section_ids,
        CPlaneSlotData &slot_data) {

    const auto &first = range.chunks[range.start];
    const auto section_pool_offset = static_cast<std::uint32_t>(slot_data.sections.size());

    OranCPlaneMsgInfo msg_info{};
    msg_info.data_direction = config.direction;
    msg_info.channel_type = ChannelType::Prach;
    msg_info.section_ext_mask = SectionExtMask::None;
    msg_info.section_pool_offset = section_pool_offset;

    const std::uint64_t symbol_time_offset =
            first.start_symbol_index * config.numerology.symbol_duration_ns;
    msg_info.tx_window_start = config.tx_windows.tx_window_start + symbol_time_offset;
    msg_info.tx_window_bfw_start = config.tx_windows.tx_window_bfw_start;
    msg_info.tx_window_end = config.tx_windows.tx_window_end + symbol_time_offset;

    std::uint8_t section_count = 0;
    for (std::size_t i = range.start; i < range.end; ++i) {
        const auto section_id = get_and_increment_section_id(ChannelType::Prach, section_ids);
        if (const auto ec =
                    process_prach_chunk_into_section(range.chunks[i], section_id, slot_data);
            ec) {
            return ec;
        }
        ++section_count;
    }

    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access)
    auto &sect3_hdr = msg_info.section_common_hdr.sect_3_common_hdr;
    setup_prach_radio_header(
            sect3_hdr,
            slot_timing,
            first.start_symbol_index,
            config.direction,
            first.prach_filter_index,
            prach_config,
            section_count);
    msg_info.num_sections = section_count;
    const auto cat_ports = config.port_mask_config.num_ports(ChannelType::Prach);
    msg_info.port_mask =
            (port_mask == PORT_MASK_ALL_PORTS) ? port_mask_n_bits(cat_ports) : port_mask;
    if (const auto ec = ensure_vector_capacity(slot_data.msg_infos, "msg_infos")) {
        return ec;
    }
    slot_data.msg_infos.push_back(msg_info);
    return {};
}

/// Build the DmrsRegionOverrides for a single bitmap-walk run.
[[nodiscard]] DmrsRegionOverrides make_dmrs_region_overrides(
        const PrbChunk &first_chunk, std::uint8_t run_start, std::uint8_t run_end) {
    const bool has_dmrs =
            ((static_cast<unsigned>(first_chunk.dmrs_sym_bitmap) >> run_start) & 1U) != 0;
    const bool muxed = is_dmrs_muxed(first_chunk.dmrs_config);
    const std::uint16_t dmrs_re_mask = get_dmrs_re_mask(first_chunk.dmrs_config);
    return DmrsRegionOverrides{
            .start_symbol_index = run_start,
            .num_of_symbols = static_cast<std::uint8_t>(run_end - run_start),
            .re_mask = has_dmrs ? dmrs_re_mask : RE_MASK_ALL_RES,
            .qam_order =
                    (has_dmrs && !muxed) ? std::optional<QamOrder>{QamOrder::Qpsk} : std::nullopt,
            .channel_type = (has_dmrs && !muxed) ? ChannelType::PdschDmrs : ChannelType::Pdsch,
            .dmrs_config = (has_dmrs && muxed) ? first_chunk.dmrs_config : DmrsModcompConfig::None,
    };
}

/// Emit Section Type 1 messages for a PDSCH chunk group with deferred DMRS splitting.
/// Walks the DMRS symbol bitmap and emits one message per contiguous symbol region.
[[nodiscard]] std::error_code emit_dmrs_split_messages(
        const ChunkRange &range,
        const PrbChunk &first_chunk,
        const std::uint64_t port_mask,
        const OranSlotTiming &slot_timing,
        const OranCPlaneConfig &config,
        SectionIdState &section_ids,
        MuxRegistry &mux_registry,
        CPlaneSlotData &slot_data) {

    // Invariant: all chunks in this group share the same dmrs_sym_bitmap.
    // MU-MIMO PDUs are co-scheduled only when they share DMRS symbol positions.
    const auto sym_start = first_chunk.start_symbol_index;
    const auto sym_end = static_cast<std::uint8_t>(sym_start + first_chunk.num_of_symbols);

    auto run_start = sym_start;
    while (run_start < sym_end) {
        const auto run_end = find_dmrs_run_end(first_chunk.dmrs_sym_bitmap, run_start, sym_end);
        const auto overrides = make_dmrs_region_overrides(first_chunk, run_start, run_end);

        const MessageEmitParams msg{
                .start_symbol = run_start,
                .port_mask = port_mask,
                .channel_type = overrides.channel_type,
        };
        if (const auto ec = emit_section_type1_message(
                    range,
                    msg,
                    slot_timing,
                    config,
                    section_ids,
                    mux_registry,
                    slot_data,
                    overrides);
            ec) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "DMRS region emission failed at sym={}: {}",
                    run_start,
                    ec.message());
            return ec;
        }
        run_start = run_end;
    }
    return {};
}

/// Validate all chunks in a group and return error on first failure.
[[nodiscard]] std::error_code validate_chunk_group(
        const std::vector<PrbChunk> &chunks,
        const std::size_t group_start,
        const std::size_t group_end) {
    for (std::size_t i = group_start; i < group_end; ++i) {
        if (const std::error_code ec = validate_chunk(chunks.at(i))) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "Chunk {} validation failed (rb_size={}, symbols={}, start_sym={}): {}",
                    i,
                    chunks.at(i).rb_size,
                    chunks.at(i).num_of_symbols,
                    chunks.at(i).start_symbol_index,
                    ec.message());
            return ec;
        }
    }
    return {};
}

void sort_cplane_messages_chronologically(CPlaneSlotData &slot_data) {
    // Deferred DMRS splitting can append later-symbol messages before earlier-symbol
    // messages from a following chunk group. Accurate send scheduling assumes packet
    // timestamps are nondecreasing as msg_infos are serialized, so sort only the
    // message descriptors by the actual packet timestamp. BFW payload messages use
    // the BFW window to match the legacy MMIMO path, which sends the BFW C-plane
    // batch before the non-BFW batch. Each descriptor keeps its
    // section_pool_offset/num_sections span, so the section pool itself is left in
    // emission order.
    const auto effective_tx_window_start = [](const auto &msg) noexcept {
        if (msg.carries_bfw_payload && msg.tx_window_bfw_start != 0U) {
            return msg.tx_window_bfw_start;
        }
        return msg.tx_window_start;
    };
    std::sort(
            slot_data.msg_infos.begin(),
            slot_data.msg_infos.end(),
            [effective_tx_window_start](const auto &lhs, const auto &rhs) {
                const auto lhs_tx = effective_tx_window_start(lhs);
                const auto rhs_tx = effective_tx_window_start(rhs);
                if (lhs_tx != rhs_tx) {
                    return lhs_tx < rhs_tx;
                }
                if (lhs.carries_bfw_payload != rhs.carries_bfw_payload) {
                    return lhs.carries_bfw_payload;
                }
                return false;
            });
}

namespace {

[[nodiscard]] bool same_ulpi_user_group(const PrbChunk &lhs, const PrbChunk &rhs) noexcept {
    return lhs.rb_start == rhs.rb_start && lhs.rb_size == rhs.rb_size &&
           lhs.start_symbol_index == rhs.start_symbol_index &&
           lhs.num_of_symbols == rhs.num_of_symbols;
}

// NOLINTBEGIN(bugprone-easily-swappable-parameters) internal helper; parameter order is fixed by
// the caller contract
[[nodiscard]] std::error_code merge_ulpi_group_layers(
        const std::span<const PrbChunk> chunks,
        const std::size_t group_start,
        const std::size_t group_end,
        const std::size_t yaml_port_list_size,
        UlpiLayerTable &out_layers,
        UlpiExt24Config &out_dmrs) {
    out_layers = {};
    out_dmrs = chunks[group_start].ulpi_ext24;
    for (std::size_t i = group_start; i < group_end; ++i) {
        const auto &chunk = chunks[i];
        if (chunk.ulpi_ext24.dmrs_symbol_mask != out_dmrs.dmrs_symbol_mask ||
            chunk.ulpi_ext24.scrambling != out_dmrs.scrambling ||
            chunk.ulpi_ext24.nscid != out_dmrs.nscid) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "ULPI-A MU-MIMO group has mixed DMRS configuration");
            return OranErrc::UnsupportedUlpiAContent;
        }
        if (static_cast<std::size_t>(out_layers.num_layers) + chunk.ulpi.num_layers >
            MAX_ULPI_LAYERS) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "ULPI-A group has more than {} layers",
                    MAX_ULPI_LAYERS);
            return OranErrc::UnsupportedUlpiAContent;
        }
        for (std::uint8_t layer = 0; layer < chunk.ulpi.num_layers; ++layer) {
            auto entry = chunk.ulpi.layers.at(layer);
            entry.port_list_index = static_cast<std::uint8_t>(out_layers.num_layers + 1U);
            out_layers.layers.at(out_layers.num_layers) = entry;
            ++out_layers.num_layers;
        }
    }
    if (out_layers.num_layers == 0U) {
        NVLOGE_FMT(
                log_tag::CPLANE, AERIAL_ORAN_FH_EVENT, "ULPI-A user group has no scheduled layers");
        return OranErrc::UnsupportedUlpiAContent;
    }
    if (out_layers.num_layers > yaml_port_list_size) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "ULPI-A group needs {} layers but YAML port list has {}",
                out_layers.num_layers,
                yaml_port_list_size);
        return OranErrc::UnsupportedUlpiAContent;
    }
    return {};
}
// NOLINTEND(bugprone-easily-swappable-parameters)

[[nodiscard]] std::error_code attach_ulpi_extensions(
        OranCPlaneSectionInfo &section, const UlpiLayerTable &layers, UlpiExt24Config dmrs) {
    const bool has_se10 = layers.num_layers >= 2U;
    configure_ulpi_ext_headers(section.ext10_hdr, section.ext24_hdr, has_se10);
    if (has_se10) {
        const auto se10 = populate_se10(section.ext10_wire, layers);
        if (!se10.has_value()) {
            return se10.error();
        }
        section.ext_mask |= SectionExtMask::Ext10;
    }
    const auto se24 = populate_se24(section.ext24_wire, layers, dmrs);
    if (!se24.has_value()) {
        return se24.error();
    }
    section.ext_mask |= SectionExtMask::Ext24;
    return {};
}

void setup_ulpi_radio_header(
        oran_cmsg_sect5_common_hdr &hdr,
        const OranSlotTiming &slot_timing,
        const std::uint8_t start_symbol_id,
        const oran_pkt_dir direction,
        const std::uint8_t num_sections) {
    auto &radio_hdr = hdr.radioAppHdr;
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access) O-RAN packed bitfield union member
    radio_hdr.payloadVersion = ORAN_DEF_PAYLOAD_VERSION;
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access) O-RAN packed bitfield union member
    radio_hdr.filterIndex = ORAN_DEF_FILTER_INDEX;
    radio_hdr.frameId = slot_timing.frame_id;
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access) O-RAN packed bitfield union member
    radio_hdr.subframeId = slot_timing.subframe_id;
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access) O-RAN packed bitfield union member
    radio_hdr.slotId = slot_timing.slot_id;
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access) O-RAN packed bitfield union member
    radio_hdr.startSymbolId = start_symbol_id;
    radio_hdr.sectionType = ORAN_CMSG_SECTION_TYPE_5;
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access) O-RAN packed bitfield union member
    radio_hdr.dataDirection = direction;
    radio_hdr.numberOfSections = num_sections;
    hdr.udCompHdr = encode_ud_comp_hdr(ULPI_UDCOMP_IQ_WIDTH, CompressionMethod::BlockFloatingPoint);
    hdr.reserved = 0;
}

[[nodiscard]] std::error_code emit_one_ulpi_user_group(
        const PrbChunk &tf_chunk,
        const UlpiLayerTable &layers,
        const UlpiExt24Config &group_dmrs,
        const std::size_t yaml_group_index,
        const OranSlotTiming &slot_timing,
        const OranCPlaneConfig &config,
        SectionIdState &section_ids,
        CPlaneSlotData &slot_data) {
    const auto section_pool_offset = static_cast<std::uint32_t>(slot_data.sections.size());
    const bool full_bw = (config.bandwidth_prbs > 0) && (tf_chunk.rb_size == config.bandwidth_prbs);

    std::uint16_t remaining_prbs = tf_chunk.rb_size;
    std::uint16_t current_prb = tf_chunk.rb_start;
    std::uint16_t section_count{};

    while (remaining_prbs > 0) {
        const auto prbs_result =
                compute_prbs_in_section(tf_chunk, slot_data, remaining_prbs, full_bw);
        if (!prbs_result) {
            return prbs_result.error();
        }
        const std::uint16_t prbs_in_section = *prbs_result;
        const auto section_id = get_and_increment_section_id(ChannelType::PuschUlpi, section_ids);

        OranCPlaneSectionInfo section{};
        // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
        auto &sect = section.sect_5;
        sect.sectionId = section_id;
        sect.rb = 0;
        sect.symInc = 0;
        sect.startPrbc = current_prb;
        sect.numPrbc = full_bw ? 0 : static_cast<std::uint8_t>(prbs_in_section);
        sect.reMask = RE_MASK_ALL_RES;
        sect.numSymbol = tf_chunk.num_of_symbols;
        sect.ef = 1;
        sect.ueId = layers.layers.at(0).ue_id;
        // NOLINTEND(cppcoreguidelines-pro-type-union-access)

        auto dmrs = group_dmrs;
        dmrs.first_prb = current_prb;
        dmrs.last_prb = static_cast<std::uint16_t>(current_prb + prbs_in_section - 1U);
        if (const auto ec = attach_ulpi_extensions(section, layers, dmrs)) {
            return ec;
        }
        if (const auto ec = ensure_vector_capacity(slot_data.sections, "sections")) {
            return ec;
        }
        slot_data.sections.push_back(section);

        current_prb = static_cast<std::uint16_t>(current_prb + prbs_in_section);
        remaining_prbs = static_cast<std::uint16_t>(remaining_prbs - prbs_in_section);
        ++section_count;
    }

    const auto encoded_section_count = encode_section_type1_count(section_count);
    if (!encoded_section_count.has_value()) {
        return encoded_section_count.error();
    }

    OranCPlaneMsgInfo msg_info{};
    msg_info.data_direction = config.direction;
    msg_info.channel_type = ChannelType::PuschUlpi;
    msg_info.section_ext_mask = layers.num_layers >= 2U
                                        ? (SectionExtMask::Ext10 | SectionExtMask::Ext24)
                                        : SectionExtMask::Ext24;
    msg_info.section_pool_offset = section_pool_offset;
    msg_info.num_sections = *encoded_section_count;
    msg_info.port_mask = port_mask_n_bits(static_cast<std::uint16_t>(1U)) << yaml_group_index;

    const std::uint64_t symbol_time_offset =
            tf_chunk.start_symbol_index * config.numerology.symbol_duration_ns;
    msg_info.tx_window_start = config.tx_windows.tx_window_start + symbol_time_offset;
    msg_info.tx_window_bfw_start = config.tx_windows.tx_window_bfw_start + symbol_time_offset;
    msg_info.tx_window_end = config.tx_windows.tx_window_end + symbol_time_offset;
    // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access) O-RAN packed bitfield union member
    setup_ulpi_radio_header(
            msg_info.section_common_hdr.sect_5_common_hdr,
            slot_timing,
            tf_chunk.start_symbol_index,
            config.direction,
            *encoded_section_count);
    // NOLINTEND(cppcoreguidelines-pro-type-union-access)

    if (const auto ec = ensure_vector_capacity(slot_data.msg_infos, "msg_infos")) {
        return ec;
    }
    slot_data.msg_infos.push_back(msg_info);
    return {};
}

[[nodiscard]] std::error_code emit_ulpi_messages(
        const ChunkRange &range,
        const OranSlotTiming &slot_timing,
        const OranCPlaneConfig &config,
        SectionIdState &section_ids,
        CPlaneSlotData &slot_data,
        std::size_t &yaml_group) {
    if (config.ulpi == nullptr || config.ulpi->rx_eaxc_id_groups.empty()) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "ULPI-A is enabled but rx-eaxc-id-group is empty");
        return OranErrc::UnsupportedUlpiAContent;
    }

    std::size_t i = range.start;
    while (i < range.end) {
        std::size_t j = i + 1;
        while (j < range.end && same_ulpi_user_group(range.chunks[i], range.chunks[j])) {
            ++j;
        }
        const bool is_sdma_group = (j - i) > 1U;
        // j - i > 1 means multiple UEs share the same PRBs (SDMA/MU-MIMO): they occupy
        // distinct portListIndex slots and need a dedicated eAxC group.  SU-MIMO UEs on
        // different PRBs (j - i == 1) all share the same receive antennas and therefore
        // the same eAxC group; yaml_group must not advance between them.
        //
        // eAxC IDs are provisioned per spatial layer, not per UE: a 4T4R cell has four, and
        // the port list in the profile is sized to the layer count. UEs multiplexed in
        // frequency occupy disjoint PRB ranges of those same layers, so they share the eAxC
        // set and are told apart by the section's PRB range. Only UEs that overlap in
        // frequency and are separated spatially (SDMA) need an eAxC group of their own.
        // Advancing yaml_group per user group instead would demand one group per frequency
        // allocation -- e.g. eight for the eight FDM UEs in the pattern-103 TVs -- and
        // reject every slot against a correctly sized 4T4R profile.
        if (yaml_group >= config.ulpi->rx_eaxc_id_groups.size()) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "ULPI-A slot needs more user groups than YAML rx-eaxc-id-group count {}",
                    config.ulpi->rx_eaxc_id_groups.size());
            return OranErrc::UnsupportedUlpiAContent;
        }
        const auto port_list_size = config.ulpi->rx_eaxc_id_groups[yaml_group].port_list_size();
        UlpiLayerTable layers{};
        UlpiExt24Config dmrs{};
        if (const auto ec =
                    merge_ulpi_group_layers(range.chunks, i, j, port_list_size, layers, dmrs)) {
            return ec;
        }
        if (const auto ec = emit_one_ulpi_user_group(
                    range.chunks[i],
                    layers,
                    dmrs,
                    yaml_group,
                    slot_timing,
                    config,
                    section_ids,
                    slot_data)) {
            return ec;
        }
        if (is_sdma_group) {
            ++yaml_group;
        }
        i = j;
    }
    return {};
}

} // namespace

std::error_code convert_prb_chunks_to_cplane(
        const std::vector<PrbChunk> &chunks,
        const OranSlotTiming &slot_timing,
        const OranCPlaneConfig &config,
        const PrachConfig &prach_config,
        SectionIdState &section_ids,
        CPlaneSlotData &slot_data) {

    if (config.port_mask_config.max_ports() == 0) {
        NVLOGE_FMT(log_tag::CPLANE, AERIAL_ORAN_FH_EVENT, "Number of antenna ports cannot be zero");
        return OranErrc::InvalidNumAntennaPorts;
    }

    if (chunks.empty()) {
        return {};
    }

    MuxRegistry mux_registry{};
    const bool modcomp_enabled = is_modulation_compression(config.ru_config.dl_compression_method);

    std::size_t group_start{};
    std::size_t ulpi_yaml_group{};
    while (group_start < chunks.size()) {
        const auto &first = chunks.at(group_start);
        const std::size_t group_end = find_chunk_group_end(chunks, group_start);
        const ChunkRange range{.chunks = chunks, .start = group_start, .end = group_end};

        if (const auto ec = validate_chunk_group(chunks, group_start, group_end); ec) {
            return ec;
        }

        std::error_code ec;
        if (first.channel_type == ChannelType::PuschUlpi) {
            ec = emit_ulpi_messages(
                    range, slot_timing, config, section_ids, slot_data, ulpi_yaml_group);
        } else if (first.channel_type == ChannelType::Prach && first.has_prach_info()) {
            ec = emit_prach_message(
                    range,
                    first.port_mask,
                    slot_timing,
                    config,
                    prach_config,
                    section_ids,
                    slot_data);
        } else if (
                modcomp_enabled && first.channel_type == ChannelType::Pdsch &&
                first.dmrs_config != DmrsModcompConfig::None && first.dmrs_sym_bitmap != 0) {
            ec = emit_dmrs_split_messages(
                    range,
                    first,
                    first.port_mask,
                    slot_timing,
                    config,
                    section_ids,
                    mux_registry,
                    slot_data);
        } else {
            const MessageEmitParams msg{
                    .start_symbol = first.start_symbol_index,
                    .port_mask = first.port_mask,
                    .channel_type = first.channel_type,
            };
            ec = emit_section_type1_message(
                    range, msg, slot_timing, config, section_ids, mux_registry, slot_data);
        }

        if (ec) {
            return ec;
        }
        group_start = group_end;
    }

    if (config.bfw.has_value()) {
        if (const auto ec = apply_bfw_ext11_to_sections(config, slot_data)) {
            return ec;
        }
    }

    sort_cplane_messages_chronologically(slot_data);

    return validate_section_id_ranges(config.direction, section_ids);
}

namespace {

/// Check if channel type is uplink
[[nodiscard]] constexpr bool is_ul_channel(const ChannelType ch) noexcept {
    return ch == ChannelType::Pusch || ch == ChannelType::PuschUlpi || ch == ChannelType::Pucch ||
           ch == ChannelType::Srs || ch == ChannelType::Prach;
}

/// Port mask for the given non-PDSCH DL channel (PDCCH, SSB, CSI-RS).
/// Follows the three-level decision: precoding > BF > fallback.
[[nodiscard]] tl::expected<std::uint64_t, std::error_code>
dl_non_pdsch_zero_stream_policy([[maybe_unused]] const PortMaskParams &params) noexcept {
    NVLOGE_FMT(
            log_tag::CPLANE,
            AERIAL_ORAN_FH_EVENT,
            "Port mask: bf_enabled but dig_bf_streams is 0 for channel {} mimo_mode={}",
            wise_enum::to_string(params.channel),
            wise_enum::to_string(params.config.mimo_mode));
    return tl::unexpected(make_error_code(OranErrc::PortMaskDigBfStreamsZero));
}

[[nodiscard]] tl::expected<std::uint64_t, std::error_code>
dl_non_pdsch_port_mask(const PortMaskParams &params, const bool use_precoding) noexcept {

    if (use_precoding) {
        return port_mask_n_bits(params.num_precoding_ports);
    }

    if (params.config.bf_enabled) {
        if (params.num_digital_bf_streams == 0) {
            // mMIMO CSI-RS advertises dig_bf_interfaces == 0 (dynamic BFW / ZP).
            // fall back to num_ports instead of treating a legal encoding as a port-mask error.
            if (params.channel == ChannelType::CsiRs &&
                params.config.mimo_mode == MimoMode::MassiveMimo) {
                return port_mask_n_bits(params.csirs_num_ports);
            }
            return dl_non_pdsch_zero_stream_policy(params);
        }
        return port_mask_n_bits(params.num_digital_bf_streams);
    }

    // Fallback: CSI-RS uses num_ports, others default to single port
    if (params.channel == ChannelType::CsiRs) {
        return port_mask_n_bits(params.csirs_num_ports);
    }
    return std::uint64_t{1};
}

} // namespace

tl::expected<std::uint64_t, std::error_code>
calculate_port_mask(const PortMaskParams &params) noexcept {

    // Early validation
    if (params.num_antenna_ports == 0) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Port mask: num_antenna_ports is 0 for channel {}",
                wise_enum::to_string(params.channel));
        return tl::unexpected(make_error_code(OranErrc::InvalidNumAntennaPorts));
    }

    const auto all_ports_mask = port_mask_n_bits(params.num_antenna_ports);

    // SingleSection mode: all ports
    if (params.section_mode == RuSectionMode::SingleSection) {
        return all_ports_mask;
    }

    // UL channels: all ports
    if (is_ul_channel(params.channel)) {
        return all_ports_mask;
    }

    // DL channels below
    const bool use_precoding = params.config.precoding_enabled && params.num_precoding_ports > 0;

    std::uint64_t mask{};

    static constexpr std::uint16_t SI_RNTI = 0xFFFF;

    switch (params.channel) {
    case ChannelType::Pdsch: {
        if (use_precoding) {
            mask = port_mask_n_bits(params.num_precoding_ports);
        } else {
            mask = calculate_dmrs_port_mask(params.dmrs_ports, params.scid);
            // SI-RNTI replication (additive with DMRS mask)
            if ((params.config.mimo_mode != MimoMode::MassiveMimo ||
                 params.precoding_fallback_without_ports) &&
                params.rnti == SI_RNTI) {
                mask |= port_mask_n_bits(2U * params.num_layers);
            }
        }
        break;
    }
    case ChannelType::PdschDmrs:
    case ChannelType::Pdcch:
    case ChannelType::Ssb:
    case ChannelType::CsiRs: {
        auto result = dl_non_pdsch_port_mask(params, use_precoding);
        if (!result.has_value()) {
            return result;
        }
        mask = *result;
        break;
    }
    default:
        // UL channels already handled above; this is unreachable
        return all_ports_mask;
    }

    if (mask == 0) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Port mask: computed mask is 0 for channel {} mimo_mode={} bf_enabled={} "
                "dig_bf_streams={} dmrs_ports=0x{:x} scid={}",
                wise_enum::to_string(params.channel),
                wise_enum::to_string(params.config.mimo_mode),
                params.config.bf_enabled,
                params.num_digital_bf_streams,
                params.dmrs_ports,
                params.scid);
        return tl::unexpected(make_error_code(OranErrc::PortMaskZeroResult));
    }

    return mask;
}

} // namespace aerial::oran
