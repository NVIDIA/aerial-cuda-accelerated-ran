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
#include <numeric>
#include <optional>
#include <span>
#include <system_error>
#include <vector>

#include <aerial-fh-driver/oran.hpp>
#include <aerial-fh-driver/partial_uplane_slot_info.hpp>

#include <gsl-lite/gsl-lite.hpp>
#include <tl/expected.hpp>

#include <cuda/std/array>

#include "oran/cplane_to_uplane.hpp"
#include "oran/cplane_types.hpp"
#include "oran/fapi_to_cplane.hpp"
#include "oran/modcomp_utils.hpp"
#include "oran/oran_errors.hpp"
#include "oran_log.hpp"
#include "oran_pool.hpp"

namespace {

/// Pack frame/subframe/slot from radioAppHdr into 18-bit field
// NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
uint32_t pack_frame_subframe_slot(const oran_cmsg_radio_app_hdr &hdr) {
    static constexpr uint32_t SUBFRAME_SLOT_BITS = 10U;
    static constexpr uint32_t SLOT_BITS = 6U;
    return (static_cast<uint32_t>(hdr.frameId) << SUBFRAME_SLOT_BITS) |
           (static_cast<uint32_t>(hdr.subframeId.get()) << SLOT_BITS) |
           static_cast<uint32_t>(hdr.slotId.get());
}
// NOLINTEND(cppcoreguidelines-pro-type-union-access)

/// Initialize all per-symbol section_info fields (timestamps, zero counters).
/// Clears the caller-owned mod_comp_params backing if attached. message_info
/// array slots past num_messages are not read by consumers, so we do not
/// touch them here; num_messages is reset to 0 above.
void init_section_info(PartialUplaneSlotInfo &out, const UplaneConversionParams &params) {
    for (uint32_t sym = 0; sym < PARTIAL_UPLANE_SYMBOLS_PER_SLOT; ++sym) {
        auto &si = gsl_lite::at(out.section_info, sym);
        si.wci = 0;
        si.num_messages = 0;
        si.ptp_ts = params.cell_start_time_ns + sym * params.symbol_duration_ns;
        si.ts = params.ts.at(sym);
        si.num_packets = 0;
        si.cumulative_packets = 0;

        auto *modcomp = gsl_lite::at(out.message_info, sym).mod_comp_params;
        if (modcomp != nullptr) {
            *modcomp = {};
        }
    }
}

/// Initialize flow info for comm_via_cpu path
void init_flow_info(PartialFlowInfoPerSlot_t &flow_info) {
    std::fill(flow_info.flow_eaxcid.begin(), flow_info.flow_eaxcid.end(), -1);
    std::fill(flow_info.flow_packet_count.begin(), flow_info.flow_packet_count.end(), 0);
    flow_info.num_flows = 0;
    for (uint32_t flow = 0; flow < PARTIAL_UPLANE_MAX_FLOWS; ++flow) {
        for (uint32_t sym = 0; sym < PARTIAL_UPLANE_SYMBOLS_PER_SLOT; ++sym) {
            flow_info.sym_flow_packet_count[flow][sym] = 0;
            flow_info.cumulative_sym_flow_packet_count[flow][sym] = 0;
        }
    }
}

/// Adjust numPrbc: 0 means "PRBs from startPrbc to end of bandwidth" per O-RAN CUS-plane spec.
/// Falls back to 256 (uint8 overflow convention) when bandwidth is unknown.
/// Returns InvalidParameter when bandwidth is known but start_prbc is past the
/// end of band (malformed section).
[[nodiscard]] tl::expected<uint16_t, std::error_code>
adjust_prb_count(const uint16_t raw, const uint16_t start_prbc, const uint16_t bandwidth_prbs) {
    if (raw != 0) {
        return raw;
    }
    if (bandwidth_prbs == 0) {
        // Bandwidth unknown — preserve legacy uint8-overflow convention.
        static constexpr uint16_t UINT8_OVERFLOW_PRB_COUNT = 256;
        return UINT8_OVERFLOW_PRB_COUNT;
    }
    if (start_prbc >= bandwidth_prbs) {
        NVLOGE_FMT(
                aerial::oran::log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "numPrbc=0 but start_prbc {} >= bandwidth_prbs {} (malformed section)",
                start_prbc,
                bandwidth_prbs);
        return tl::unexpected(
                aerial::oran::make_error_code(aerial::oran::OranErrc::InvalidParameter));
    }
    return static_cast<uint16_t>(bandwidth_prbs - start_prbc);
}

/// Add this section's packets at the DL U-plane flow index.
/// @pre flow_idx_val < PARTIAL_UPLANE_MAX_FLOWS (validated by caller)
void accumulate_flow(
        PartialFlowInfoPerSlot_t &flow_info,
        const uint16_t eaxcid,
        const uint16_t flow_idx_val,
        const uint16_t symbol_id,
        const uint16_t tmp_packets) {
    flow_info.flow_eaxcid[flow_idx_val] = static_cast<int>(eaxcid);
    flow_info.flow_packet_count[flow_idx_val] += tmp_packets;
    flow_info.sym_flow_packet_count[flow_idx_val][symbol_id] += tmp_packets;
}

/// Packetization result for a single section.
struct SectionPacketization final {
    uint16_t num_prbu{};
    uint16_t num_packets{};
    uint16_t num_bytes{};
    std::size_t prb_size_upl{};
    std::uint8_t modcomp_iq_width{};
};

/// Compute packetization for a single section. Modcomp sections derive
/// prb_size_upl from that section's iq_width * 3 and prbs_per_pkt from the
/// MTU; non-modcomp sections use params.prb_size_upl and params.prbs_per_pkt_upl.
/// Mixed-QAM PDSCH (+ mux CSI-RS) share a C-plane message whose
/// OranCPlaneMsgInfo::modcomp_iq_width is the max, but U-plane udIqWidth and
/// GPU prb_size must follow the section's own Ext5 width (nrSim 90190).
[[nodiscard]] tl::expected<SectionPacketization, std::error_code> compute_section_packetization(
        const aerial::oran::OranCPlaneSectionInfo &section,
        const uint16_t num_prbu,
        const UplaneConversionParams &params) {
    std::size_t prb_size_upl = 0;
    std::size_t prbs_per_pkt = 0;
    std::uint8_t modcomp_iq_width = 0;

    if (section.modcomp_scaling.has_value()) {
        modcomp_iq_width = section.modcomp_scaling->iq_width;
        prb_size_upl = static_cast<std::size_t>(modcomp_iq_width) * 3U;
        if (prb_size_upl == 0 || prb_size_upl > std::numeric_limits<std::uint8_t>::max()) {
            return tl::unexpected(
                    aerial::oran::make_error_code(aerial::oran::OranErrc::InvalidParameter));
        }
        prbs_per_pkt = (params.mtu > params.oran_hdr_size)
                               ? ((params.mtu - params.oran_hdr_size) / prb_size_upl)
                               : 0U;
    } else {
        prb_size_upl = params.prb_size_upl;
        prbs_per_pkt = params.prbs_per_pkt_upl;
    }

    if (prbs_per_pkt == 0) {
        return tl::unexpected(
                aerial::oran::make_error_code(aerial::oran::OranErrc::InvalidPrbsPerPacket));
    }

    // The FH driver (gpu_comm/peer) caps each U-plane packet at MAX_PRBS_PER_SECTION
    // (255) unless a single packet spans the whole carrier, which it emits with the
    // numPrbu=0 "all PRBs" wire sentinel. Mirror that cap when counting packets: a
    // full-carrier section keeps the MTU-only count (so the driver can emit numPrbu=0),
    // while a wider-than-255 sub-carrier section is counted against the 255 cap so the
    // driver's per-packet cap does not truncate its tail.
    const bool is_full_carrier = params.bandwidth_prbs != 0 && num_prbu >= params.bandwidth_prbs;
    const std::size_t per_pkt_prbs =
            is_full_carrier
                    ? prbs_per_pkt
                    : std::min<std::size_t>(prbs_per_pkt, aerial::oran::MAX_PRBS_PER_SECTION);
    const std::size_t packets = (num_prbu + per_pkt_prbs - 1) / per_pkt_prbs;
    const std::size_t bytes =
            packets * params.oran_hdr_size + static_cast<std::size_t>(num_prbu) * prb_size_upl;
    if (packets > std::numeric_limits<uint16_t>::max() ||
        bytes > std::numeric_limits<uint16_t>::max()) {
        return tl::unexpected(
                aerial::oran::make_error_code(aerial::oran::OranErrc::InvalidParameter));
    }

    return SectionPacketization{
            .num_prbu = num_prbu,
            .num_packets = static_cast<uint16_t>(packets),
            .num_bytes = static_cast<uint16_t>(bytes),
            .prb_size_upl = prb_size_upl,
            .modcomp_iq_width = modcomp_iq_width,
    };
}

/// Per-section context carried from the section loop into the per-symbol
/// emit helper: the section, its precomputed packetization, and the flow
/// identity (compact flow index and wire-level eAxC ID) that U-plane
/// messages emitted from this section will carry.
struct SectionEmitContext final {
    const aerial::oran::OranCPlaneSectionInfo *section{};
    const SectionPacketization *pkt{};
    uint16_t flow_idx_val{};
    uint16_t eaxcid{};
};

/// Build the modcomp config record for the message emitted for one
/// (section, symbol) pair. `scaling` is the caller-dereferenced
/// section.modcomp_scaling value.
// NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
[[nodiscard]] aerial::oran::ModCompUplaneConfigEntry make_modcomp_entry(
        const SectionEmitContext &ctx,
        const uint16_t symbol_id,
        const uint16_t start_prbu,
        const aerial::oran::OranCPlaneSectionInfo::ModCompScalingInfo &scaling) noexcept {
    [[maybe_unused]] const auto [ext5_0, unused_ext5_1] = ctx.section->ext5_wire.extract();

    // Second modulation-compression RE group. Read from modcomp_scaling, not wire ext5_1:
    // muxed PDSCH+CSI-RS keeps each C-plane section single-group (O-RAN requires every
    // mcScaleReMask bit within the section reMask), so the PDSCH wire SE5 has no valid
    // group-1. fapi_to_cplane folds the paired CSI-RS mask/csf/scaling into the PDSCH
    // section's GPU-side metadata; dual-group wire sections (e.g. DMRS+data) populate
    // both wire ext5_1 and modcomp_scaling equivalently.
    std::uint8_t csf_1 = 0;
    std::uint16_t re_mask_1 = 0;
    float scaling_1 = 0.0F;
    if (scaling.num_sections == 2) {
        csf_1 = scaling.csf_1.value_or(0);
        re_mask_1 = scaling.re_mask_1.value_or(0);
        scaling_1 = scaling.scaling_value_1.value_or(0.0F);
    }

    return aerial::oran::ModCompUplaneConfigEntry{
            .flow_index = ctx.flow_idx_val,
            .symbol_id = symbol_id,
            .num_prbu = ctx.pkt->num_prbu,
            .start_prbu = start_prbu,
            .iq_width = ctx.pkt->modcomp_iq_width,
            .csf_0 = ext5_0.csf,
            .csf_1 = csf_1,
            .rb = static_cast<std::uint8_t>(ctx.section->sect_1.rb.get()),
            .re_mask_0 = ext5_0.re_mask,
            .re_mask_1 = re_mask_1,
            .scaling_0 = scaling.scaling_value_0,
            .scaling_1 = scaling_1,
    };
}
// NOLINTEND(cppcoreguidelines-pro-type-union-access)

/// Whether later modcomp sections of a message may fold into an earlier
/// message on the same payload span.
enum class ReMaskMerge : std::uint8_t { Disabled, UnionSameSpan };

/// MATLAB folds every CSI-RS port onto a flow and keeps one modcomp message
/// whose RE mask is the OR (genFhMsgParams). Other channels never share a span.
[[nodiscard]] constexpr ReMaskMerge
re_mask_merge_for(const aerial::oran::ChannelType channel) noexcept {
    return channel == aerial::oran::ChannelType::CsiRs ? ReMaskMerge::UnionSameSpan
                                                       : ReMaskMerge::Disabled;
}

/// Standalone CSI-RS sections carry single-group modcomp. A second group comes
/// only from the PDSCH/CSI-RS mux fold, which rides on the PDSCH message, so
/// a dual-group section never merges.
[[nodiscard]] constexpr ReMaskMerge section_re_mask_merge(
        const ReMaskMerge message_merge,
        const aerial::oran::OranCPlaneSectionInfo::ModCompScalingInfo &scaling) noexcept {
    return scaling.num_sections == 1 ? message_merge : ReMaskMerge::Disabled;
}

/// Encoded PRB range of one emitted message on one flow and symbol. Only an
/// identical span can absorb another section's RE mask: rb=1 (alternate-PRB
/// addressing, CSI-RS density 0.5) addresses other PRBs than rb=0 over the
/// same startPrbc/numPrbc, so the two never fold together even though they
/// write shared payload pointers (modcomp_entries_share_prb_pointers()).
struct ModCompSpan final {
    std::uint16_t flow_index{};
    std::uint16_t symbol_id{};
    std::uint16_t start_prbu{};
    std::uint16_t num_prbu{};
    std::uint8_t rb{};
    [[nodiscard]] friend bool operator==(const ModCompSpan &, const ModCompSpan &) = default;
};

/// Group-0 parameters two sections must share to fill one payload.
/// scaling_0 compares bit-exact: every copy comes from the same
/// compute_modcomp_section() result, so equal (beta, QAM, bw_scaler) inputs
/// give identical floats.
struct ModCompGroup0 final {
    std::uint8_t iq_width{};
    std::uint8_t csf_0{};
    float scaling_0{};
    [[nodiscard]] friend bool operator==(const ModCompGroup0 &, const ModCompGroup0 &) = default;
};

[[nodiscard]] constexpr ModCompSpan
span_of(const aerial::oran::ModCompUplaneConfigEntry &e) noexcept {
    return {.flow_index = e.flow_index,
            .symbol_id = e.symbol_id,
            .start_prbu = e.start_prbu,
            .num_prbu = e.num_prbu,
            .rb = e.rb};
}

[[nodiscard]] constexpr ModCompGroup0
group0_of(const aerial::oran::ModCompUplaneConfigEntry &e) noexcept {
    return {.iq_width = e.iq_width, .csf_0 = e.csf_0, .scaling_0 = e.scaling_0};
}

enum class AbsorbResult : std::uint8_t {
    NotAbsorbed,  //!< No mergeable record on this span; emit a new message
    Absorbed,     //!< RE mask folded into an existing record; do not emit
    SpanConflict, //!< A mergeable record shares payload pointers but cannot absorb this one
};

/// Slot-local view of the caller-owned modcomp config records. It remembers
/// which records later sections may fold into, so the merge rule lives in one
/// place and the emitted records carry no conversion bookkeeping.
class ModCompEntryTable final {
public:
    ModCompEntryTable(
            std::vector<aerial::oran::ModCompUplaneConfigEntry> &entries,
            std::vector<std::size_t> &mergeable) noexcept
            : entries_{entries}, mergeable_{mergeable} {}

    /** Disable copy construction; the table stays bound to its original vectors. */
    ModCompEntryTable(const ModCompEntryTable &) = delete;
    /** Disable copy assignment; the table stays bound to its original vectors. */
    ModCompEntryTable &operator=(const ModCompEntryTable &) = delete;
    /** Disable move construction; the table stays bound to its original vectors. */
    ModCompEntryTable(ModCompEntryTable &&) = delete;
    /** Disable move assignment; the table stays bound to its original vectors. */
    ModCompEntryTable &operator=(ModCompEntryTable &&) = delete;
    /** Destroy the view without destroying the caller-owned vectors. */
    ~ModCompEntryTable() = default;

    /// Fold `candidate.re_mask_0` into a mergeable record on the same span
    /// with the same group-0 parameters. Any other mergeable record that
    /// shares payload pointers with `candidate` is a conflict.
    [[nodiscard]] AbsorbResult try_absorb(
            const aerial::oran::ModCompUplaneConfigEntry &candidate,
            const ReMaskMerge merge) noexcept {
        if (merge != ReMaskMerge::UnionSameSpan) {
            return AbsorbResult::NotAbsorbed;
        }
        const auto span = span_of(candidate);
        const auto group0 = group0_of(candidate);
        auto result = AbsorbResult::NotAbsorbed;
        for (const auto idx : mergeable_) {
            auto &entry = entries_[idx];
            if (!aerial::oran::modcomp_entries_share_prb_pointers(entry, candidate)) {
                continue;
            }
            if (span_of(entry) != span || group0_of(entry) != group0) {
                result = AbsorbResult::SpanConflict;
                continue;
            }
            entry.re_mask_0 = static_cast<std::uint16_t>(entry.re_mask_0 | candidate.re_mask_0);
            return AbsorbResult::Absorbed;
        }
        return result;
    }

    /// Append the record for a newly emitted message.
    [[nodiscard]] std::error_code
    append(const aerial::oran::ModCompUplaneConfigEntry &entry, const ReMaskMerge merge) {
        if (const auto ec =
                    aerial::oran::ensure_vector_capacity(entries_, "modcomp_uplane_entries")) {
            return ec;
        }
        if (merge == ReMaskMerge::UnionSameSpan) {
            if (const auto ec = aerial::oran::ensure_vector_capacity(
                        mergeable_, "modcomp_mergeable_entry_indices")) {
                return ec;
            }
            mergeable_.push_back(entries_.size());
        }
        entries_.push_back(entry);
        return {};
    }

private:
    std::vector<aerial::oran::ModCompUplaneConfigEntry> &entries_;
    std::vector<std::size_t> &mergeable_;
};

/// Emit one U-plane message for a (section, symbol_id) pair. Writes basic
/// message fields and clears/populates the modcomp backing as appropriate.
// NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
[[nodiscard]] std::error_code emit_section_at_symbol(
        PartialUplaneSlotInfo &out,
        uint16_t symbol_id,
        const SectionEmitContext &ctx,
        const uint16_t start_prbu,
        const UplaneConversionParams &params,
        uint32_t &syms_with_packets_mask) {
    auto &si = gsl_lite::at(out.section_info, symbol_id);
    const auto msg_idx = si.num_messages;
    if (msg_idx >= TMP_MAX_MESSAGES_PER_SYMBOL) {
        NVLOGE_FMT(
                aerial::oran::log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "too many messages ({}) for symbol {}",
                msg_idx + 1,
                symbol_id);
        return aerial::oran::OranErrc::TooManyMessagesPerSymbol;
    }

    auto &mi = gsl_lite::at(out.message_info, symbol_id);
    gsl_lite::at(mi.num_prbu, msg_idx) = ctx.pkt->num_prbu;
    gsl_lite::at(mi.start_prbu, msg_idx) = start_prbu;
    gsl_lite::at(mi.section_id, msg_idx) =
            static_cast<uint16_t>(ctx.section->sect_1.sectionId.get());
    gsl_lite::at(mi.rb, msg_idx) = static_cast<uint16_t>(ctx.section->sect_1.rb.get());
    gsl_lite::at(mi.flow_index_info, msg_idx) = ctx.flow_idx_val;
    gsl_lite::at(mi.num_packets, msg_idx) = ctx.pkt->num_packets;
    gsl_lite::at(mi.num_bytes, msg_idx) = ctx.pkt->num_bytes;

    if (mi.mod_comp_params != nullptr) {
        gsl_lite::at(mi.mod_comp_params->prb_size_upl, msg_idx) = 0;
        gsl_lite::at(mi.mod_comp_params->mod_comp_enabled, msg_idx) = 0;
    }

    if (ctx.section->modcomp_scaling.has_value()) {
        if (mi.mod_comp_params == nullptr) {
            NVLOGE_FMT(
                    aerial::oran::log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "modcomp section but message_info[{}].mod_comp_params is null",
                    symbol_id);
            return aerial::oran::OranErrc::InvalidParameter;
        }
        gsl_lite::at(mi.mod_comp_params->prb_size_upl, msg_idx) =
                static_cast<std::uint8_t>(ctx.pkt->prb_size_upl);
        gsl_lite::at(mi.mod_comp_params->mod_comp_enabled, msg_idx) = 1;
    }

    si.num_messages += 1;
    out.last_sym_with_packets = std::max(out.last_sym_with_packets, symbol_id);
    syms_with_packets_mask |= (1U << symbol_id);

    if (params.comm_via_cpu) {
        out.ttl_pkts += ctx.pkt->num_packets;
        si.num_packets += ctx.pkt->num_packets;
        accumulate_flow(
                out.flowInfo_slot, ctx.eaxcid, ctx.flow_idx_val, symbol_id, ctx.pkt->num_packets);
    }
    return {};
}

/// Emit one section/symbol message and record its modcomp configuration.
/// A section absorbed into an earlier record does not emit another message.
[[nodiscard]] std::error_code emit_symbol_with_modcomp(
        PartialUplaneSlotInfo &out,
        const uint16_t symbol_id,
        const SectionEmitContext &ctx,
        const uint16_t start_prbu,
        const UplaneConversionParams &params,
        const ReMaskMerge section_merge,
        ModCompEntryTable &entry_table,
        uint32_t &syms_with_packets_mask) {
    const auto &scaling = ctx.section->modcomp_scaling;
    if (!scaling.has_value()) {
        return emit_section_at_symbol(
                out, symbol_id, ctx, start_prbu, params, syms_with_packets_mask);
    }
    const auto entry = make_modcomp_entry(ctx, symbol_id, start_prbu, *scaling);
    // The modulation compressor has one payload pointer per
    // (flow, symbol, PRB). A second message on those PRBs
    // would overwrite the pointer, so the first packet is never
    // filled and the RU rejects it (e.g. two standalone CSI-RS
    // resources in nrSim 90646). Fold this section's RE mask into
    // the message already emitted for the span.
    const auto absorb = entry_table.try_absorb(entry, section_merge);
    if (absorb == AbsorbResult::Absorbed) {
        return {};
    }
    if (absorb == AbsorbResult::SpanConflict) {
        NVLOGE_FMT(
                aerial::oran::log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "CSI-RS modcomp section {} on flow {} symbol {} PRBs "
                "[{}, +{}) rb {} shares payload pointers with an earlier section "
                "but has a different PRB span, rb, or iq_width/csf/scaler; the "
                "compressor fills only one of them",
                static_cast<uint16_t>(ctx.section->sect_1.sectionId.get()),
                ctx.flow_idx_val,
                symbol_id,
                start_prbu,
                ctx.pkt->num_prbu,
                entry.rb);
    }
    if (const auto ec = emit_section_at_symbol(
                out, symbol_id, ctx, start_prbu, params, syms_with_packets_mask)) {
        return ec;
    }
    return entry_table.append(entry, section_merge);
}

/// Process all sections for one port across all their symbols. Writes message
/// entries, accumulates counters, and appends one modcomp config record per
/// emitted message for sections whose modcomp_scaling is populated.
[[nodiscard]] std::error_code process_port_sections(
        PartialUplaneSlotInfo &out,
        const std::span<const aerial::oran::OranCPlaneSectionInfo> sections,
        const uint8_t start_symbol_id,
        const uint16_t flow_idx_val,
        const uint16_t eaxcid,
        const UplaneConversionParams &params,
        const ReMaskMerge merge,
        ModCompEntryTable &entry_table,
        uint32_t &syms_with_packets_mask) {
    // Walk a per-message symbol cursor mirroring the RU's decode of
    // O-RAN-WG4.CUS.0 §5.4.5.3:
    //   symInc=0 → section anchors at the cursor (no advance)
    //   symInc=1 → cursor advances by the PREVIOUS section's numSymbol first
    // The cursor and prev_num_symbol must be updated for every section on the
    // wire (including mux-paired CSI-RS we skip emit for) so we stay in step
    // with the RU on multi-region messages.
    uint16_t symbol_cursor = start_symbol_id;
    uint8_t prev_num_symbol = 0;

    for (const auto &section : sections) {
        const auto sym_inc = section.sect_1.symInc.get();
        const auto section_num_symbol = static_cast<uint8_t>(section.sect_1.numSymbol.get());
        if (sym_inc != 0) {
            symbol_cursor = static_cast<uint16_t>(symbol_cursor + prev_num_symbol);
        }
        prev_num_symbol = section_num_symbol;

        // A CSI-RS-of-mux section never emits its own U-plane message: it shares
        // the paired PDSCH message's PRB span. For modcomp, the paired PDSCH's
        // GPU-side metadata already carries the CSI-RS second group.
        if (section.csirs_of_multiplex_pdsch_csirs) {
            continue;
        }

        if (section.modcomp_scaling.has_value() && flow_idx_val >= params.num_ports) {
            NVLOGE_FMT(
                    aerial::oran::log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "modcomp flow_idx {} >= num_ports {}",
                    flow_idx_val,
                    params.num_ports);
            return aerial::oran::OranErrc::TooManyFlowsPerSlot;
        }

        auto num_prbu_result = adjust_prb_count(
                static_cast<uint16_t>(section.sect_1.numPrbc.get()),
                static_cast<uint16_t>(section.sect_1.startPrbc.get()),
                params.bandwidth_prbs);
        if (!num_prbu_result) {
            return num_prbu_result.error();
        }
        const auto num_prbu = *num_prbu_result;

        // Emit one U-plane message covering the whole section. The FH driver
        // fragments it into wire packets (MTU + the 255-PRB per-section cap) and
        // emits the numPrbu=0 "all PRBs" sentinel for a full-carrier packet.
        const auto pkt_result = compute_section_packetization(section, num_prbu, params);
        if (!pkt_result) {
            return pkt_result.error();
        }
        const auto section_pkt = *pkt_result;
        const auto start_prbu = static_cast<uint16_t>(section.sect_1.startPrbc.get());
        const SectionEmitContext ctx{
                .section = &section,
                .pkt = &section_pkt,
                .flow_idx_val = flow_idx_val,
                .eaxcid = eaxcid,
        };
        const auto section_merge = section.modcomp_scaling.has_value()
                                           ? section_re_mask_merge(merge, *section.modcomp_scaling)
                                           : ReMaskMerge::Disabled;

        for (uint8_t sym_off = 0; sym_off < section_num_symbol; ++sym_off) {
            const auto symbol_id = static_cast<uint16_t>(symbol_cursor + sym_off);
            if (symbol_id >= PARTIAL_UPLANE_SYMBOLS_PER_SLOT) {
                NVLOGE_FMT(
                        aerial::oran::log_tag::CPLANE,
                        AERIAL_ORAN_FH_EVENT,
                        "symbol_id {} exceeds slot boundary (cursor={}, offset={})",
                        symbol_id,
                        symbol_cursor,
                        sym_off);
                return aerial::oran::OranErrc::SymbolIdExceedsSlotBoundary;
            }
            if (const auto ec = emit_symbol_with_modcomp(
                        out,
                        symbol_id,
                        ctx,
                        start_prbu,
                        params,
                        section_merge,
                        entry_table,
                        syms_with_packets_mask)) {
                return ec;
            }
        }
    }
    return {};
}
// NOLINTEND(cppcoreguidelines-pro-type-union-access)

/// Compute prefix-sum cumulative_sym_flow_packet_count across all
/// params.total_num_flows (not just the compact first-N flows), so that sparse
/// mapped flow indices still see correct cumulative counts.
void finalize_cumulative_flow_counts(
        PartialFlowInfoPerSlot_t &flow_info, uint32_t total_num_flows) {
    const auto n = std::min<uint32_t>(total_num_flows, PARTIAL_UPLANE_MAX_FLOWS);
    for (uint32_t flow_i = 0; flow_i < n; ++flow_i) {
        std::exclusive_scan(
                flow_info.sym_flow_packet_count[flow_i].begin(),
                flow_info.sym_flow_packet_count[flow_i].begin() + PARTIAL_UPLANE_SYMBOLS_PER_SLOT,
                flow_info.cumulative_sym_flow_packet_count[flow_i].begin(),
                0U);
    }
}

} // namespace

aerial::oran::PartialUplaneSlotBuffer::PartialUplaneSlotBuffer(const AttachBacking attach) {
    if (attach == AttachBacking::No) {
        return;
    }
    for (std::size_t sym = 0; sym < backing.size(); ++sym) {
        gsl_lite::at(info.message_info, sym).mod_comp_params = &gsl_lite::at(backing, sym);
    }
}

bool aerial::oran::modcomp_entries_share_prb_pointers(
        const ModCompUplaneConfigEntry &lhs, const ModCompUplaneConfigEntry &rhs) noexcept {
    if (lhs.flow_index != rhs.flow_index || lhs.symbol_id != rhs.symbol_id || lhs.num_prbu == 0 ||
        rhs.num_prbu == 0) {
        return false;
    }
    // PRBs {first + stride * k | k < count}.
    struct PrbSet final {
        std::uint32_t first{};
        std::uint32_t count{};
        std::uint32_t stride{};
        [[nodiscard]] constexpr std::uint32_t last() const noexcept {
            return first + (stride * (count - 1U));
        }
    };
    const auto writes = [](const ModCompUplaneConfigEntry &e) {
        return PrbSet{.first = e.start_prbu, .count = e.num_prbu, .stride = e.rb != 0 ? 2U : 1U};
    };
    const auto reads = [](const ModCompUplaneConfigEntry &e) {
        return PrbSet{.first = e.start_prbu, .count = e.num_prbu, .stride = 1U};
    };
    const auto intersects = [](const PrbSet &a, const PrbSet &b) {
        if (a.first > b.last() || b.first > a.last()) {
            return false;
        }
        if (a.stride == b.stride) {
            return a.stride == 1U || (a.first % 2U) == (b.first % 2U);
        }
        const auto &dense = a.stride == 1U ? a : b;
        const auto &sparse = a.stride == 1U ? b : a;
        const auto skip = dense.first > sparse.first ? (dense.first - sparse.first + 1U) / 2U : 0U;
        const auto hit = sparse.first + (2U * skip);
        return hit <= dense.last() && hit <= sparse.last();
    };
    return intersects(writes(lhs), writes(rhs)) || intersects(writes(lhs), reads(rhs)) ||
           intersects(reads(lhs), writes(rhs));
}

[[nodiscard]] tl::expected<std::span<const aerial::oran::ModCompUplaneConfigEntry>, std::error_code>
aerial::oran::fill_partial_uplane_from_cplane(
        CPlaneSlotData &slot_data,
        const UplaneConversionParams &params,
        PartialUplaneSlotInfo &out) {
    if (params.num_ports > PARTIAL_UPLANE_MAX_FLOWS) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "num_ports {} exceeds PARTIAL_UPLANE_MAX_FLOWS ({})",
                params.num_ports,
                PARTIAL_UPLANE_MAX_FLOWS);
        return tl::unexpected(make_error_code(OranErrc::TooManyFlowsPerSlot));
    }

    if (params.comm_via_cpu && params.total_num_flows > PARTIAL_UPLANE_MAX_FLOWS) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "total_num_flows {} exceeds PARTIAL_UPLANE_MAX_FLOWS ({})",
                params.total_num_flows,
                PARTIAL_UPLANE_MAX_FLOWS);
        return tl::unexpected(make_error_code(OranErrc::TooManyFlowsPerSlot));
    }

    slot_data.modcomp_uplane_entries.clear();
    slot_data.modcomp_mergeable_entry_indices.clear();
    ModCompEntryTable entry_table{
            slot_data.modcomp_uplane_entries, slot_data.modcomp_mergeable_entry_indices};

    out.qp_clock_id = params.qp_clock_id;
    out.last_sym_with_packets = 0;
    out.syms_with_packets = 0;
    out.ttl_pkts = 0;
    out.total_num_flows = 0;

    // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
    if (!slot_data.msg_infos.empty()) {
        const auto &hdr = slot_data.msg_infos[0].section_common_hdr.sect_1_common_hdr.radioAppHdr;
        out.frame_8b_subframe_4b_slot_6b = pack_frame_subframe_slot(hdr);
    } else {
        out.frame_8b_subframe_4b_slot_6b = 0;
    }
    // NOLINTEND(cppcoreguidelines-pro-type-union-access)

    init_section_info(out, params);

    if (params.comm_via_cpu) {
        init_flow_info(out.flowInfo_slot);
    }

    uint32_t syms_with_packets_mask = 0;

    for (const auto &msg_info : slot_data.msg_infos) {
        // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
        const auto start_symbol_id =
                msg_info.section_common_hdr.sect_1_common_hdr.radioAppHdr.startSymbolId.get();
        // NOLINTEND(cppcoreguidelines-pro-type-union-access)
        const auto sections = slot_data.get_sections(msg_info);

        auto remaining_mask = msg_info.port_mask;
        while (remaining_mask != 0) {
            const auto port_idx = static_cast<uint16_t>(std::countr_zero(remaining_mask));
            remaining_mask &= remaining_mask - 1;

            if (port_idx >= params.num_ports) {
                NVLOGE_FMT(
                        log_tag::CPLANE,
                        AERIAL_ORAN_FH_EVENT,
                        "port_idx {} >= num_ports {}",
                        port_idx,
                        params.num_ports);
                return tl::unexpected(make_error_code(OranErrc::TooManyFlowsPerSlot));
            }

            const auto flow_idx_val = params.dl_flow_index_map.at(port_idx);
            const auto eaxcid = params.dl_eaxcid_list.at(port_idx);

            if (flow_idx_val >= PARTIAL_UPLANE_MAX_FLOWS) {
                NVLOGE_FMT(
                        log_tag::CPLANE,
                        AERIAL_ORAN_FH_EVENT,
                        "mapped flow_idx {} >= PARTIAL_UPLANE_MAX_FLOWS ({})",
                        flow_idx_val,
                        PARTIAL_UPLANE_MAX_FLOWS);
                return tl::unexpected(make_error_code(OranErrc::TooManyFlowsPerSlot));
            }

            if (params.comm_via_cpu && flow_idx_val >= params.total_num_flows) {
                NVLOGE_FMT(
                        log_tag::CPLANE,
                        AERIAL_ORAN_FH_EVENT,
                        "CPU-comm mapped flow_idx {} >= total_num_flows {}",
                        flow_idx_val,
                        params.total_num_flows);
                return tl::unexpected(make_error_code(OranErrc::TooManyFlowsPerSlot));
            }

            if (const auto ec = process_port_sections(
                        out,
                        sections,
                        static_cast<uint8_t>(start_symbol_id),
                        flow_idx_val,
                        eaxcid,
                        params,
                        re_mask_merge_for(msg_info.channel_type),
                        entry_table,
                        syms_with_packets_mask)) {
                return tl::unexpected(ec);
            }
        }
    }

    if (params.comm_via_cpu) {
        out.syms_with_packets = static_cast<uint16_t>(std::popcount(syms_with_packets_mask));
        out.total_num_flows = params.total_num_flows;
        // Same index space as the flow arrays: every configured flow, idle ones included.
        out.flowInfo_slot.num_flows = params.total_num_flows;
        finalize_cumulative_flow_counts(out.flowInfo_slot, params.total_num_flows);

        const std::span section_info{out.section_info};
        section_info[0].cumulative_packets = 0;
        for (std::size_t sym = 1; sym < section_info.size(); ++sym) {
            // cppcheck-suppress containerOutOfBounds
            section_info[sym].cumulative_packets =
                    section_info[sym - 1].cumulative_packets + section_info[sym - 1].num_packets;
        }
    }

    return std::span<const ModCompUplaneConfigEntry>{slot_data.modcomp_uplane_entries};
}
