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

#ifndef AERIAL_ORAN_CPLANE_TYPES_HPP
#define AERIAL_ORAN_CPLANE_TYPES_HPP

#include <algorithm>
#include <array>
#include <climits>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <tuple>
#include <vector>

#include <aerial-fh-driver/oran.hpp>
#include <aerial/containers/static_vector.hpp>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <gsl-lite/gsl-lite.hpp>
#include <wise_enum.h>

#include "oran/bfw_utils.hpp"
#include "oran/csi_rs_utils.hpp"
#include "oran/modcomp_utils.hpp"
#include "oran/oran_buf.hpp"
#include "oran/oran_errors.hpp"
#include "oran/oran_export.hpp"
#include "oran/ulpi_ext_utils.hpp"
#include "oran/vec_buf.hpp"

static_assert(
        sizeof(aerial::oran::ModCompExt5Wire) == sizeof(oran_cmsg_sect_ext_type_5),
        "ModCompExt5Wire must match SDK oran_cmsg_sect_ext_type_5 size");

namespace aerial::oran {

/// Sentinel value indicating all system antenna ports should be used.
/// Resolved to actual port mask in convert_prb_chunks_to_cplane().
inline constexpr std::uint64_t PORT_MASK_ALL_PORTS = 0;

/// RE mask for all 12 resource elements in a PRB (bits 0-11 set).
inline constexpr std::uint16_t RE_MASK_ALL_RES = 0x0FFF;

/// Channel types for PRB allocations
enum class ChannelType : std::uint8_t {
    // Uplink channels
    Pusch = 0, //!< Physical Uplink Shared Channel
    Pucch,     //!< Physical Uplink Control Channel
    Srs,       //!< Sounding Reference Signal
    Prach,     //!< Physical Random Access Channel
    // Downlink channels
    Pdsch,     //!< Physical Downlink Shared Channel
    PdschDmrs, //!< PDSCH DMRS-only symbols
    CsiRs,     //!< CSI Reference Signal
    Ssb,       //!< Synchronization Signal Block
    Pdcch,     //!< Physical Downlink Control Channel
    /// PUSCH on the ULPI-A (ST5 + SE10 + SE24) path. Appended so existing enumerator
    /// values stay stable. Mapped to FlowCategory::Ulpi, not Ul.
    PuschUlpi,
};

/// Bitmask of section extension types present on a section or message.
enum class SectionExtMask : std::uint8_t {
    None = 0,
    Ext5 = 1U << 0U,
    Ext11 = 1U << 1U,
    Ext10 = 1U << 2U, //!< ULPI-A SE10 (eAxC port list)
    Ext24 = 1U << 3U, //!< ULPI-A SE24 (DMRS configuration table)
};

/// Dynamic BFW source index representation carried by chunks and sections.
///
/// The mode describes how a chunk/section references slot-level DynamicBfwSource
/// entries before ext11 serialization.
enum class DynamicBfwSourceMode : std::uint8_t {
    /// No dynamic BFW source table entry is referenced. Dynamic source lookup must
    /// not be attempted; the chunk/section has no dynamic BFW payload source, such
    /// as no BFW or static BFW metadata.
    None,
    /// One source index applies to the whole chunk/section and all active antenna ports.
    Scalar,
    /// Source index is selected per antenna port. The BeamMapping array stores
    /// DynamicBfwSource indexes rather than beam IDs, and the port mask identifies
    /// active entries. ext11_wire.bfw_source_index may still carry a representative
    /// source for shared Ext11 shape/header metadata.
    PerPort,
};

[[nodiscard]] constexpr SectionExtMask operator|(SectionExtMask lhs, SectionExtMask rhs) noexcept {
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    return static_cast<SectionExtMask>(
            static_cast<std::uint8_t>(lhs) | static_cast<std::uint8_t>(rhs));
}

constexpr SectionExtMask &operator|=(SectionExtMask &lhs, SectionExtMask rhs) noexcept {
    lhs = lhs | rhs;
    return lhs;
}

[[nodiscard]] constexpr bool has_ext(SectionExtMask mask, SectionExtMask flag) noexcept {
    return (static_cast<std::uint8_t>(mask) & static_cast<std::uint8_t>(flag)) != 0;
}

/// RU operating mode for C-plane generation
enum class RuSectionMode : std::uint8_t {
    MultiSection = 0,  //!< Multiple sections with actual PRB ranges (default)
    SingleSection = 1, //!< One section per direction, full bandwidth
};

/// Value selecting a span derived from the FAPI PDU envelope.
inline constexpr std::uint8_t FAPI_ENVELOPE_NUM_SYMBOLS = 0;

/// Time-domain span of a single C-plane section.
struct SingleSectionSpan final {
    std::uint8_t start_symbol{0};
    std::uint8_t num_symbols{FAPI_ENVELOPE_NUM_SYMBOLS};
};

/// Per-call RU configuration passed through send/prepare to OranCPlaneConfig.
/// Groups parameters that vary per-call (as opposed to per-cell config).
struct RuConfig final {
    RuSectionMode section_mode{RuSectionMode::MultiSection};          //!< RU section mode
    CompressionMethod dl_compression_method{CompressionMethod::None}; //!< DL compression method
    SingleSectionSpan section{};                                      //!< Single-section time span
};

/**
 * PRB chunk representing a contiguous allocation in frequency and time
 *
 * Extended fields support DL channels with different RE masks, beam IDs,
 * and port configurations. The port_mask field uses 0 to indicate "all
 * system antenna ports" (determined by num_antenna_ports during conversion).
 *
 * Field order optimized for size. PRACH fields (prach_freq_offset,
 * prach_filter_index) only valid when channel_type == ChannelType::Prach.
 * `ulpi` is valid when channel_type == ChannelType::PuschUlpi; it is not part of
 * the sort/merge key.
 */
struct ORAN_EXPORT PrbChunk final {
    // 8-byte aligned fields first
    std::uint64_t port_mask{PORT_MASK_ALL_PORTS}; //!< Antenna port mask (0 = all system ports)
    /// Per-port beam IDs for normal/static-BFW sections.
    ///
    /// For dynamic-BFW PDSCH chunks with
    /// `bfw.dynamic_source_mode == DynamicBfwSourceMode::PerPort`, this array instead stores the
    /// per-port DynamicBfwSource index. In that mode the active port_mask is the validity mask;
    /// source index 0 is valid, so inactive entries have no sentinel value.
    BeamMapping beam_mapping{};

    // 4-byte aligned fields
    std::int32_t prach_freq_offset{}; //!< PRACH freqOffset (24-bit signed, only for Prach)

    // 2-byte aligned fields
    std::uint16_t rb_start{};               //!< Starting resource block index
    std::uint16_t rb_size{};                //!< Number of resource blocks
    std::uint16_t re_mask{RE_MASK_ALL_RES}; //!< RE mask (default: all 12 REs)
    std::uint16_t pdsch_csi_mux_id{};       //!< Mux ID linking PDSCH/CSI-RS (0 = none)
    /// Distinguishes ULPI-A PUSCH PDUs so sort/merge does not collapse MU-MIMO UEs
    /// that share a time-frequency allocation. 0 = not ULPI-A; pusch_ordinal+1 otherwise.
    std::uint16_t ulpi_pdu_ordinal{};

    /// BFW state carried through sort/merge for ext11 population.
    /// BFW identity in sort/freq/port-merge keys prevents cross-UE-group merging.
    struct BfwChunkState final {
        DynamicBfwSourceMode dynamic_source_mode{
                DynamicBfwSourceMode::None};    //!< Dynamic BFW source representation
        std::uint8_t dynamic_bfw_iq_bitwidth{}; //!< Dynamic Ext11 shared header BFW IQ width
        std::uint16_t dynamic_source_index{};   //!< Valid only in Scalar mode
        std::uint16_t dynamic_prg_size{};       //!< Dynamic Ext11 shared header PRG size
        std::uint16_t dynamic_bfw_iq_size{};    //!< Dynamic Ext11 shared header IQ bytes
        std::uint16_t static_prg_size{};        //!< From FAPI BF PDU prg_size (0 = not set)
        std::uint16_t static_num_prgs{};        //!< From FAPI BF PDU num_prgs
        /// @return true when this chunk references dynamic BFW source data
        [[nodiscard]] bool has_dynamic_source() const noexcept {
            return dynamic_source_mode != DynamicBfwSourceMode::None;
        }
        /// @param[in] other BFW chunk state to compare.
        /// @return true when both chunks can share one dynamic Ext11 section header.
        [[nodiscard]] bool dynamic_ext11_shape_matches(const BfwChunkState &other) const noexcept {
            return std::tie(dynamic_prg_size, dynamic_bfw_iq_bitwidth, dynamic_bfw_iq_size) ==
                   std::tie(
                           other.dynamic_prg_size,
                           other.dynamic_bfw_iq_bitwidth,
                           other.dynamic_bfw_iq_size);
        }
        /// @param[in] source_index Slot-level DynamicBfwSource index.
        /// @param[in] source Dynamic BFW source descriptor referenced by source_index.
        void set_scalar_dynamic_source(
                std::uint16_t source_index, const DynamicBfwSource &source) noexcept {
            dynamic_source_mode = DynamicBfwSourceMode::Scalar;
            dynamic_source_index = source_index;
            dynamic_prg_size = source.prg_size;
            dynamic_bfw_iq_bitwidth = source.bfw_iq_bitwidth;
            dynamic_bfw_iq_size = source.bfw_iq_size;
        }
        /// @return Ordering result
        [[nodiscard]] auto operator<=>(const BfwChunkState &) const = default;
    };
    BfwChunkState bfw{}; //!< BFW ext11 state for this chunk

    // 1-byte fields (packed at end)
    std::uint8_t start_symbol_index{};                    //!< Starting OFDM symbol index
    std::uint8_t num_of_symbols{};                        //!< Number of OFDM symbols
    ChannelType channel_type{ChannelType::Pusch};         //!< Channel type for this allocation
    CsiRsFreqDensity freq_density{CsiRsFreqDensity::One}; //!< CSI-RS density
    std::uint8_t prach_filter_index{};                    //!< PRACH filterIndex (only for Prach)

    // Modulation compression (DL only, populated when modcomp enabled)
    QamOrder qam_order{QamOrder::Qpsk}; //!< QAM modulation order (log2), affects sort/merge
    float beta{1.0F};                   //!< Amplitude scaling factor (linear)
    std::uint16_t dmrs_sym_bitmap{};    //!< FAPI dl_dmrs_sym_pos (14-bit), survives sort/merge
    DmrsModcompConfig dmrs_config{};    //!< DMRS config (survives sort/merge, consumed by split)
    UlpiLayerTable ulpi{};        //!< ULPI-A per-layer table (PuschUlpi only; not a merge key)
    UlpiExt24Config ulpi_ext24{}; //!< SE24 DMRS fields (PRB range filled per ST5 section)

    /**
     * Check if this chunk contains valid PRACH information
     * @return true if channel_type is Prach
     */
    [[nodiscard]] constexpr bool has_prach_info() const noexcept {
        return channel_type == ChannelType::Prach;
    }

    /**
     * @brief Defaulted equality comparison
     * @param[in] other Chunk to compare against
     * @return true if all fields are equal
     */
    [[nodiscard]] bool operator==(const PrbChunk &other) const = default;

    /**
     * @brief Strict-weak ordering used to group sortable/mergeable chunks.
     * @param[in] other Chunk to compare against
     * @return true if this chunk precedes @p other
     */
    [[nodiscard]] bool operator<(const PrbChunk &other) const noexcept;
};

/// Sort key split around `beam_mapping`, which is compared via `std::memcmp`.
static_assert(
        static_cast<std::uint8_t>(ChannelType::Pdsch) <
                static_cast<std::uint8_t>(ChannelType::CsiRs),
        "MuxRegistry requires muxed PDSCH chunks to sort before CSI-RS chunks");

/**
 * MuxRegistry pairs PDSCH+CSI-RS in one C-plane message and requires PDSCH
 * first. Message grouping also keys on port_mask, so muxed chunks must sort by
 * port before channel: otherwise MU-MIMO UEs that share a mux_id (same symbol
 * and RE mask) order as PDSCH 0x3, PDSCH 0xC, CSI-RS 0x3, CSI-RS 0xC and the
 * CSI-RS 0x3 message has no preceding PDSCH pair.
 *
 * Muxed chunks also sort by rb_start before channel_type so each PDSCH fragment
 * is immediately followed by its CSI-RS partner. The RU dlc_tb path skips a
 * CSI-RS section only when the previous section in the same packet has the same
 * section ID; emitting all PDSCH fragments then all CSI-RS fragments (pattern
 * 89: 7 PRB ranges on symbols 5 and 9) lets both halves count, and each CSI-RS
 * symbol completes the slot counter (CSI_RS 5:9). Non-mux chunks keep rb_start
 * in the suffix so the port-merge pass still sees chunks that differ only in
 * port_mask as adjacent.
 *
 * @param[in] c Chunk to encode into the mux sort prefix.
 * @return Sort key tuple (start symbol, mux id, muxed port, muxed rb_start, channel).
 */
[[nodiscard]] inline auto chunk_sort_prefix(const PrbChunk &c) noexcept {
    const std::uint64_t mux_port_key = (c.pdsch_csi_mux_id != 0) ? c.port_mask : 0;
    const std::uint16_t mux_rb_key = (c.pdsch_csi_mux_id != 0) ? c.rb_start : 0;
    return std::make_tuple(
            c.start_symbol_index, c.pdsch_csi_mux_id, mux_port_key, mux_rb_key, c.channel_type);
}
[[nodiscard]] inline auto chunk_sort_suffix(const PrbChunk &c) noexcept {
    // The time-frequency allocation precedes ulpi_pdu_ordinal so that chunks sharing one sort
    // adjacently: emit_ulpi_messages() detects an SDMA user group by adjacency, comparing
    // rb_start, rb_size and num_of_symbols (start_symbol_index is already in the prefix), and
    // ordering by PDU ordinal first separates co-scheduled UEs whenever another UE has an
    // ordinal between them. rb_size and num_of_symbols are keyed for PuschUlpi only and are 0
    // for every other chunk, as ulpi_pdu_ordinal is, so non-ULPI ordering is unchanged.
    const bool is_ulpi = (c.channel_type == ChannelType::PuschUlpi);
    const std::uint16_t ulpi_rb_size = is_ulpi ? c.rb_size : std::uint16_t{0};
    const std::uint8_t ulpi_num_symbols = is_ulpi ? c.num_of_symbols : std::uint8_t{0};
    return std::tuple_cat(
            std::tie(
                    c.dmrs_config,
                    c.beta,
                    c.qam_order,
                    c.freq_density,
                    c.bfw.dynamic_source_mode,
                    c.bfw.dynamic_source_index,
                    c.bfw.static_prg_size,
                    c.bfw.static_num_prgs,
                    c.port_mask,
                    c.rb_start),
            std::make_tuple(ulpi_rb_size, ulpi_num_symbols),
            std::tie(c.ulpi_pdu_ordinal));
}

/// Freq-merge key (all attributes except PRB range). Split around `beam_mapping`.
[[nodiscard]] inline auto chunk_freq_merge_prefix(const PrbChunk &c) noexcept {
    return std::tie(c.channel_type);
}
[[nodiscard]] inline auto chunk_freq_merge_suffix(const PrbChunk &c) noexcept {
    return std::tie(
            c.port_mask,
            c.re_mask,
            c.freq_density,
            c.pdsch_csi_mux_id,
            c.start_symbol_index,
            c.num_of_symbols,
            c.qam_order,
            c.beta,
            c.dmrs_sym_bitmap,
            c.dmrs_config,
            c.bfw.dynamic_source_mode,
            c.bfw.dynamic_source_index,
            c.bfw.static_prg_size,
            c.bfw.static_num_prgs,
            c.ulpi_pdu_ordinal);
}

/// Port-merge key (all attributes except port_mask, including exact PRB range).
[[nodiscard]] inline auto chunk_port_merge_prefix(const PrbChunk &c) noexcept {
    return std::tie(c.channel_type);
}
[[nodiscard]] inline auto chunk_port_merge_suffix(const PrbChunk &c) noexcept {
    return std::tie(
            c.re_mask,
            c.freq_density,
            c.pdsch_csi_mux_id,
            c.start_symbol_index,
            c.num_of_symbols,
            c.qam_order,
            c.beta,
            c.dmrs_sym_bitmap,
            c.dmrs_config,
            c.bfw.static_prg_size,
            c.bfw.static_num_prgs,
            c.ulpi_pdu_ordinal,
            c.rb_start,
            c.rb_size);
}

[[nodiscard]] inline bool PrbChunk::operator<(const PrbChunk &other) const noexcept {
    const auto lhs_prefix = chunk_sort_prefix(*this);
    const auto rhs_prefix = chunk_sort_prefix(other);
    if (lhs_prefix != rhs_prefix) {
        return lhs_prefix < rhs_prefix;
    }
    if (const auto cmp =
                std::memcmp(beam_mapping.data(), other.beam_mapping.data(), sizeof(beam_mapping));
        cmp != 0) {
        return cmp < 0;
    }
    return chunk_sort_suffix(*this) < chunk_sort_suffix(other);
}

/// Default capacity for message pool (per slot)
inline constexpr std::size_t DEFAULT_MSG_POOL_CAPACITY = 512;

/// Default capacity for section pool (per slot)
inline constexpr std::size_t DEFAULT_SECTION_POOL_CAPACITY = 1024;

/// Maximum C-plane messages per slot (14 symbols × 32 antenna ports).
inline constexpr std::size_t MAX_ORAN_CPLANE_MSGS_PER_SLOT = 14 * 32;

/// Maximum C-plane sections per slot (448 messages × 32 sections/message).
inline constexpr std::size_t MAX_ORAN_CPLANE_SECTIONS_PER_SLOT = MAX_ORAN_CPLANE_MSGS_PER_SLOT * 32;

/// Maximum PDSCH PDUs per slot. Kept in sync with
/// `slot_command_api::MAX_ALLOWED_PDSCH_PDUS_PER_SLOT` by a driver static assertion.
#ifdef ENABLE_64C
inline constexpr std::size_t MAX_PDSCH_PDUS_PER_SLOT = 320;
#else
inline constexpr std::size_t MAX_PDSCH_PDUS_PER_SLOT = 256;
#endif

/// Maximum PRBs for FR1 100 MHz @ 30 kHz SCS (3GPP TS 38.101-1 Table 5.3.2-1).
inline constexpr std::uint16_t MAX_PRBS_FR1_100MHZ = 273;

/**
 * Slot timing information
 */
struct ORAN_EXPORT OranSlotTiming final {
    std::uint8_t frame_id{};    //!< Frame ID (0-255)
    std::uint8_t subframe_id{}; //!< Subframe ID (0-9)
    std::uint8_t slot_id{};     //!< Slot ID (depends on numerology)
};

/**
 * Transmission timing windows
 */
struct ORAN_EXPORT OranTxWindows final {
    std::uint64_t tx_window_start{};     //!< Transmission window start timestamp (ns)
    std::uint64_t tx_window_bfw_start{}; //!< Beamforming window start timestamp (ns)
    std::uint64_t tx_window_end{};       //!< Transmission window end timestamp (ns)
};

/**
 * Packet header template for Ethernet + VLAN + eCPRI headers
 */
// The __packed__ attribute is required to match exact network wire format without padding
// This is intentional for network protocol headers that must match byte-for-byte specifications
#ifdef __GNUC__
#ifndef __clang__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpacked-not-aligned"
#endif
#endif
struct ORAN_EXPORT PacketHeaderTemplate final {
    oran_ether_hdr eth;   //!< Ethernet header
    oran_vlan_hdr vlan;   //!< VLAN header
    oran_ecpri_hdr ecpri; //!< eCPRI header
} __attribute__((__packed__));
#ifdef __GNUC__
#ifndef __clang__
#pragma GCC diagnostic pop
#endif
#endif

/**
 * C-plane section common header union
 */
union CPlaneSectionCommonHdr {
    oran_cmsg_sect0_common_hdr sect_0_common_hdr{}; //!< Section type 0 common header
    oran_cmsg_sect1_common_hdr sect_1_common_hdr;   //!< Section type 1 common header
    oran_cmsg_sect3_common_hdr sect_3_common_hdr;   //!< Section type 3 common header
    oran_cmsg_sect5_common_hdr sect_5_common_hdr;   //!< Section type 5 common header
};

/**
 * Cleaned up C-plane section info without pointers
 */
// Wire-format union over O-RAN section types; variant cannot map the packed wire layout.
// NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access)
struct ORAN_EXPORT OranCPlaneSectionInfo final {
    /// @cond HIDE_FROM_DOXYGEN
    union {
        oran_cmsg_sect0 sect_0{}; //!< Section type 0
        oran_cmsg_sect1 sect_1;   //!< Section type 1
        oran_cmsg_sect3 sect_3;   //!< Section type 3
        oran_cmsg_sect5 sect_5;   //!< Section type 5
    };
    /// @endcond

    /// Per-port beam IDs for normal/static-BFW sections.
    ///
    /// For dynamic-BFW sections with
    /// `dynamic_bfw_source_mode == DynamicBfwSourceMode::PerPort`, this array instead stores the
    /// per-port DynamicBfwSource index. Packet serialization must not patch the section header
    /// beamId from this array in that mode.
    BeamMapping beam_mapping{};

    bool csirs_of_multiplex_pdsch_csirs{}; //!< CSI-RS multiplexed with PDSCH flag

    /// Joint PDSCH+CSI-RS fragment span. `startPrbc`/`numPrbc` share one
    /// bitfield word and do not survive the header copies in packet build,
    /// so the fragment loop records the wire span here and the serializer
    /// writes it with `patch_sect1_prbc`.
    bool mux_fragment_span{};           //!< True when this section is a rebuilt mux fragment
    std::uint16_t mux_fragment_start{}; //!< Fragment startPrbc recorded for patch_sect1_prbc
    std::uint16_t mux_fragment_num{};   //!< Fragment numPrbc recorded for patch_sect1_prbc

    /// For multiplexed CSI-RS: distance back to the paired PDSCH section in this message's
    /// section list (computed as current_index - pdsch_index in resolve_mux_section_id).
    /// 0 = not multiplexed. 1 is the common single-chunk case; values >1 occur when PDSCH
    /// is split across multiple C-plane sections before the CSI-RS chunk.
    std::uint16_t section_id_lookback_index{};

    /// Bitmask of extensions present on this section.
    SectionExtMask ext_mask{SectionExtMask::None};

    /// Wire-ready ext5 data (valid when ext_mask includes Ext5).
    oran_cmsg_ext_hdr ext5_hdr{}; //!< Extension common header (ef + extType), 1 byte
    ModCompExt5Wire ext5_wire{};  //!< Extension type 5 body, 11 bytes, network byte order

    /// Wire-ready ULPI-A extensions (valid when ext_mask includes Ext10/Ext24).
    /// Bodies are oran.hpp structs memcpy'd by populate_se10/populate_se24.
    oran_cmsg_ext_hdr ext10_hdr{}; //!< Extension common header (ef + extType), 1 byte
    UlpiExt10Wire ext10_wire{};    //!< SE10 body, network byte order, 4-byte padded with header
    oran_cmsg_ext_hdr ext24_hdr{}; //!< Extension common header (ef + extType), 1 byte
    UlpiExt24Wire ext24_wire{};    //!< SE24 body, network byte order, 4-byte padded with header

    /// Wire-ready ext11 data (valid when ext_mask includes Ext11).
    BfwExt11Wire ext11_wire{};
    DynamicBfwSourceMode dynamic_bfw_source_mode{
            DynamicBfwSourceMode::None}; //!< Dynamic BFW source representation for this section
    /// Per-port BFW data for ext11 (indexed by antenna port).
    std::array<PerPortBfwInfo, MAX_BEAM_MAPPING_PORTS> bfw_port_info{};

    /// Modcomp GPU-side values (populated alongside ext5, consumed by cplane_to_uplane).
    /// Group-1 fields are present iff U-plane must carry a second RE group; this may differ from
    /// the wire SE5 shape for muxed PDSCH+CSI-RS, where the C-plane remains single-group compliant.
    struct ModCompScalingInfo final {
        float scaling_value_0{}; //!< Raw modCompScalingValue for section 0 (= beta * QAM_SCALER)
        std::optional<float> scaling_value_1;   //!< Raw modCompScalingValue for section 1, if any
        std::optional<std::uint8_t> csf_1;      //!< GPU-side CSF for section 1, if any
        std::optional<std::uint16_t> re_mask_1; //!< GPU-side RE mask for section 1, if any
        std::uint8_t iq_width{}; //!< Max IQ width across U-plane modcomp groups (1-5 bits per I/Q)
        std::uint8_t num_sections{}; //!< Number of U-plane modcomp groups (1 or 2)
        QamOrder qam_order{};        //!< QAM order of primary section (for CSI-RS overlap CSF calc)
    };

    std::optional<ModCompScalingInfo> modcomp_scaling; //!< GPU-side modcomp params (DL only)
};

/**
 * Flow state for packet template and sequence generation (value type, no virtual dispatch)
 */
class ORAN_EXPORT OranFlow final {
private:
    PacketHeaderTemplate header_template_{};
    std::uint8_t antenna_port_index_{};
    std::uint8_t seq_id_ul_{};
    std::uint8_t seq_id_dl_{};

public:
    /**
     * Construct flow with packet header template and antenna port index
     * @param[in] template_hdr Packet header template to use
     * @param[in] antenna_port_index Antenna port index for per-port beam ID patching
     */
    OranFlow(const PacketHeaderTemplate &template_hdr, std::uint8_t antenna_port_index)
            : header_template_(template_hdr), antenna_port_index_(antenna_port_index) {}

    /// Antenna port index for per-port beam ID patching
    /// @return Antenna port index
    [[nodiscard]] std::uint8_t antenna_port_index() const noexcept { return antenna_port_index_; }

    /// @return Reference to packet header template
    [[nodiscard]] const PacketHeaderTemplate &get_packet_header_template() const noexcept {
        return header_template_;
    }

    /// @return Next sequence ID for uplink packets
    [[nodiscard]] std::uint8_t next_sequence_id_uplink() { return ++seq_id_ul_; }

    /// @return Next sequence ID for downlink packets
    [[nodiscard]] std::uint8_t next_sequence_id_downlink() { return ++seq_id_dl_; }
};

/**
 * @brief Timestamp domain used for C-plane monotonic timestamp tracking.
 */
enum class CPlaneTimestampDomain : std::uint8_t {
    /// Regular C-plane sections.
    Regular,
    /// C-plane sections carrying BFW IQ payload.
    BfwPayload,
};

/**
 * @brief Peer state for timestamp tracking.
 *
 * OranPeer keeps independent timestamp guards for direction and timestamp
 * domain while remaining a value type with no virtual dispatch.
 */
class ORAN_EXPORT OranPeer final {
private:
    std::uint64_t last_dl_ts_{};
    std::uint64_t last_ul_ts_{};
    std::uint64_t last_dl_bfw_ts_{};
    std::uint64_t last_ul_bfw_ts_{};

public:
    /// @return Reference to last DL timestamp for modification
    [[nodiscard]] std::uint64_t &get_last_dl_timestamp() { return last_dl_ts_; }

    /// @return Reference to last UL timestamp for modification
    [[nodiscard]] std::uint64_t &get_last_ul_timestamp() { return last_ul_ts_; }

    /// @return Reference to last DL timestamp for C-plane messages carrying BFW payload
    [[nodiscard]] std::uint64_t &get_last_dl_bfw_timestamp() { return last_dl_bfw_ts_; }

    /// @return Reference to last UL timestamp for C-plane messages carrying BFW payload
    [[nodiscard]] std::uint64_t &get_last_ul_bfw_timestamp() { return last_ul_bfw_ts_; }

    /// @param[in] is_uplink True for UL, false for DL
    /// @param[in] domain C-plane timestamp domain to update
    /// @return Reference to last timestamp for the selected direction/domain
    [[nodiscard]] std::uint64_t &
    get_last_timestamp(const bool is_uplink, const CPlaneTimestampDomain domain) {
        if (domain == CPlaneTimestampDomain::BfwPayload) {
            return is_uplink ? last_ul_bfw_ts_ : last_dl_bfw_ts_;
        }
        return is_uplink ? last_ul_ts_ : last_dl_ts_;
    }
};

/**
 * Minimal C-plane message info structure
 *
 * This structure uses a "flat pool" pattern where messages contain indices
 * into a shared section pool rather than embedding sections directly.
 * This dramatically reduces memory copy overhead when building message lists.
 * Use CPlaneSlotData::get_sections() to access sections for a message.
 */
// NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access)
struct ORAN_EXPORT OranCPlaneMsgInfo final {
    CPlaneSectionCommonHdr section_common_hdr{};           //!< Radio app header
    oran_pkt_dir data_direction{};                         //!< UL/DL direction
    ChannelType channel_type{ChannelType::Pusch};          //!< Channel type for flow selection
    SectionExtMask section_ext_mask{SectionExtMask::None}; //!< Extension types present in sections
    std::uint8_t modcomp_iq_width{}; //!< Max ModComp IQ width in this message; 0 = not modcomp.
                                     //!< Internal only — not serialized, each section keeps its own
                                     //!< Ext5/udIqWidth.
    std::uint64_t port_mask{};           //!< Bitmask of antenna ports for this message
    std::uint32_t section_pool_offset{}; //!< Start index in section pool
    std::uint8_t num_sections{};         //!< Number of sections for this message
    std::uint64_t tx_window_start{};     //!< Transmission window start timestamp
    std::uint64_t tx_window_bfw_start{}; //!< Beamforming window start timestamp
    std::uint64_t tx_window_end{};       //!< Transmission window end timestamp
    bool carries_bfw_payload{};          //!< True when any section/port carries ext11 BFW IQ
};

/// Maximum dynamic BFW descriptors per slot.
inline constexpr std::size_t MAX_DYNAMIC_BFW_SOURCES_PER_SLOT = 72;

/// Maximum antenna ports tracked for dynamic BFW per slot.
inline constexpr std::size_t MAX_DYN_BFW_TRACKING_PORTS = 64;

/// Per-slot BFW state aggregated into a single sub-struct.
/// Lives on CPlaneSlotData, cleared each slot.
struct ORAN_EXPORT BfwSlotState final {
    /// Parameters for pre-allocating BFW per-slot tracking arrays.
    struct ReserveParams final {
        std::size_t num_ports{};              //!< Maximum antenna ports
        std::size_t max_prbs{};               //!< Maximum PRBs per port
        std::size_t max_dynamic_bfw_groups{}; //!< Maximum dynamic BFW descriptor count
    };

    /// Non-owning descriptors generated from completion records plus current-slot FAPI.
    aerial::static_vector<DynamicBfwSource, MAX_DYNAMIC_BFW_SOURCES_PER_SLOT>
            dynamic_source_descriptors;

    std::size_t dynamic_source_descriptor_limit{MAX_DYNAMIC_BFW_SOURCES_PER_SLOT};

    /// Global chaining mode for this slot (from BfwSlotParams).
    bool chaining_enabled{};

    /// True when this slot's cell can append dynamic BFW sources (massive MIMO).
    /// Set by the caller from the cell's mimo_mode. False skips the per-port
    /// tracking reset in clear() (never read for such cells) and makes
    /// append_dynamic_bfw_source_descriptor reject the slot.
    bool dynamic_bfw_enabled{true};

    /// Per-port PRB seen tracking for dynamic BFW disableBFWs (0 = not seen, 1 = seen).
    std::array<std::array<std::uint8_t, MAX_PRBS_FR1_100MHZ>, MAX_DYN_BFW_TRACKING_PORTS>
            port_seen{};

    /// Per-port PRB beam ID storage for dynamic BFW (parallel to port_seen).
    std::array<std::array<std::uint16_t, MAX_PRBS_FR1_100MHZ>, MAX_DYN_BFW_TRACKING_PORTS>
            port_beam_id{};

    /// Dynamic beam ID counter for this slot.
    std::uint16_t dyn_beam_id{};

    /// Absolute dynamic beam-ID base selected for this slot by the SDK.
    std::uint16_t slot_dynamic_beam_id_start{};

    /// Running PDSCH/PUSCH-walk layer_base per coefficient buffer. Live CVI stores
    /// BFW-PDU UE-group order; RU golden IQ is indexed in TTI PDU order (90153).
    struct LayerCursor final {
        const std::uint8_t *buffer{};   //!< Coefficient buffer identity for this TTI-order cursor
        std::uint8_t next_layer_base{}; //!< Next group-layer index to assign on this buffer
    };
    aerial::static_vector<LayerCursor, MAX_DYNAMIC_BFW_SOURCES_PER_SLOT> pdsch_order_layer_cursors;

    /// Reset per-slot scratch state. Slot-input fields (dyn_beam_id,
    /// slot_dynamic_beam_id_start, chaining_enabled, dynamic_bfw_enabled) are
    /// preserved; callers own them. The per-port tracking arrays (52 KB) are
    /// reset only when dynamic_bfw_enabled.
    void clear() noexcept {
        dynamic_source_descriptors.clear();
        pdsch_order_layer_cursors.clear();

        if (!dynamic_bfw_enabled) {
            return;
        }
        for (auto &per_port : port_seen) {
            std::ranges::fill(per_port, std::uint8_t{0});
        }
        for (auto &per_port : port_beam_id) {
            std::ranges::fill(per_port, std::uint16_t{0});
        }
    }

    /// Clamp the per-slot descriptor cap.
    /// @param[in] params Array and descriptor reserve sizes.
    void reserve(const ReserveParams &params) {
        dynamic_source_descriptor_limit =
                std::min(params.max_dynamic_bfw_groups, MAX_DYNAMIC_BFW_SOURCES_PER_SLOT);
    }
};

/**
 * Container holding C-plane messages and their sections for a slot
 *
 * This structure uses a "flat pool" pattern where messages contain indices
 * into a shared section pool rather than embedding sections directly.
 * This dramatically reduces memory copy overhead when building message lists.
 *
 * Usage:
 * - Caller pre-allocates by calling reserve() once during initialization
 * - Per-slot: call clear() to reset sizes (preserves capacity), then populate
 * - Access sections via get_sections(msg) which returns a span
 */
/**
 * Neutral framework-owned modulation compression config record per emitted
 * U-plane message. Produced by fill_partial_uplane_from_cplane() for sections
 * with modcomp_scaling. Consumed by a cuphydriver-local adapter that packs
 * these records into mod_compression_params. Kept framework-owned so
 * aerial-framework has no dependency on cuphydriver types.
 */
struct ModCompUplaneConfigEntry final {
    std::uint16_t flow_index{}; //!< Compact DL flow index (per dl_flow_index_map)
    std::uint16_t symbol_id{};  //!< OFDM symbol within the slot
    std::uint16_t num_prbu{};   //!< Number of PRBs in the emitted message
    std::uint16_t start_prbu{}; //!< Starting PRB index of the emitted message
    std::uint8_t iq_width{};    //!< SE5 iq_width (1–5 bits per I/Q)
    std::uint8_t csf_0{};       //!< SE5 section-0 csf (constellation shift flag)
    std::uint8_t csf_1{};       //!< SE5 section-1 csf; 0 if single-section SE5
    std::uint8_t rb{};          //!< Section rb flag; 1 = every other PRB of the span
    std::uint16_t re_mask_0{};  //!< SE5 section-0 resource-element mask
    std::uint16_t re_mask_1{};  //!< SE5 section-1 resource-element mask; 0 if single-section
    float scaling_0{};          //!< SE5 section-0 modCompScalingValue (linear)
    float scaling_1{};          //!< SE5 section-1 modCompScalingValue (linear); 0 if single-section
};

/// Per-slot context for PDSCH/CSI-RS mux processing.
/// Lives on CPlaneSlotData so the large CSI-RS arrays are not value-initialized
/// for every DL_TTI conversion.
struct ORAN_EXPORT PdschCsiMuxContext final {
    /// Per-CSI-RS mux state.
    struct Entry final {
        CsiRsInfo info{};             //!< CSI-RS PDU metadata
        std::uint16_t mux_rb_start{}; //!< Min overlap PRB
        std::uint16_t mux_rb_end{};   //!< Max overlap PRB (exclusive)
        bool emitted{};               //!< CSI-RS emitted via overlap
    };

    bool massive_mimo{}; //!< BFP mMIMO extra eAxCs keep a full remask (legacy pdsch_section_only /
                         //!< 90612)
    bool modcomp{};      //!< MODCOMP extra eAxCs stay punctured so RU MSG lookup by remask succeeds

private:
    aerial::static_vector<Entry, MAX_CSIRS> entries_; //!< Active CSI-RS entries for the slot

public:
    /// Reset slot-local state while preserving the backing arrays.
    void clear() noexcept { entries_.clear(); }

    /// @return Number of active CSI-RS entries.
    [[nodiscard]] std::size_t size() const noexcept { return entries_.size(); }

    /// @return True when no CSI-RS entries are active.
    [[nodiscard]] bool empty() const noexcept { return entries_.empty(); }

    /// @return True when no more CSI-RS entries fit in this context.
    [[nodiscard]] bool full() const noexcept { return entries_.size() >= MAX_CSIRS; }

    /**
     * Get an active CSI-RS entry.
     *
     * @param[in] idx Entry index.
     * @return Mutable CSI-RS mux entry.
     */
    [[nodiscard]] Entry &entry(const std::size_t idx) { return entries_[idx]; }

    /**
     * Get an active CSI-RS entry.
     *
     * @param[in] idx Entry index.
     * @return Const CSI-RS mux entry.
     */
    [[nodiscard]] const Entry &entry(const std::size_t idx) const { return entries_[idx]; }

    /**
     * Append and initialize a CSI-RS entry.
     *
     * @param[in] rb_start CSI-RS starting PRB.
     * @param[in] rb_size CSI-RS PRB count.
     * @return Mutable CSI-RS mux entry.
     */
    [[nodiscard]] Entry &append_csirs(const std::uint16_t rb_start, const std::uint16_t rb_size) {
        gsl_Expects(!full());
        auto &new_entry = entries_.emplace_back();
        // Empty-overlap sentinel: start above end until a PDSCH overlap narrows
        // the [mux_rb_start, mux_rb_end) range.
        new_entry.mux_rb_start = static_cast<std::uint16_t>(rb_start + rb_size);
        new_entry.mux_rb_end = 0;
        new_entry.emitted = false;
        return new_entry;
    }
};

/**
 * Container holding C-plane messages and their sections for a slot.
 *
 * Uses a flat-pool pattern where messages index into a shared section pool to
 * minimize copies when building message lists.
 */
struct ORAN_EXPORT CPlaneSlotData final {
    std::vector<OranCPlaneMsgInfo> msg_infos;    //!< Message info pool
    std::vector<OranCPlaneSectionInfo> sections; //!< Section data pool
    std::vector<PrbChunk> chunks;                //!< PRB chunks (intermediate buffer)
    std::vector<PrbChunk> pdsch_chunks;          //!< PDSCH chunks (intermediate buffer)
    std::vector<ModCompUplaneConfigEntry>
            modcomp_uplane_entries; //!< Per-message modcomp config records emitted
                                    //!< by fill_partial_uplane_from_cplane()
    std::vector<std::size_t>
            modcomp_mergeable_entry_indices; //!< fill_partial_uplane_from_cplane() scratch:
                                             //!< modcomp_uplane_entries indices that later
                                             //!< CSI-RS sections may fold into

    /// PDSCH/CSI-RS mux context reused across slots.
    PdschCsiMuxContext pdsch_csi_mux_context;

    /// Aggregated BFW per-slot state.
    BfwSlotState bfw;

    /**
     * Clear all data, preserving allocated capacity
     */
    void clear() {
        msg_infos.clear();
        sections.clear();
        chunks.clear();
        pdsch_chunks.clear();
        modcomp_uplane_entries.clear();
        modcomp_mergeable_entry_indices.clear();
        pdsch_csi_mux_context.clear();
        bfw.clear();
    }

    /// Parameters for pre-allocating BFW per-slot tracking arrays.
    struct BfwReserveParams final {
        std::uint16_t max_ports{};            //!< Maximum antenna ports across all channels
        std::uint16_t bandwidth_prbs{};       //!< Full bandwidth in PRBs for PRB tracking
        std::size_t max_dynamic_bfw_groups{}; //!< Maximum dynamic BFW descriptor count
    };

    /**
     * Reserve capacity for messages and sections
     * @param[in] num_msgs Expected maximum messages per slot
     * @param[in] num_sections_capacity Expected maximum sections per slot
     * @param[in] num_pdsch_chunks Expected maximum PDSCH chunks per slot
     * @param[in] bfw_params Optional BFW reserve parameters
     */
    void
    reserve(std::size_t num_msgs,
            std::size_t num_sections_capacity,
            std::size_t num_pdsch_chunks,
            std::optional<BfwReserveParams> bfw_params = std::nullopt) {
        msg_infos.reserve(num_msgs);
        sections.reserve(num_sections_capacity);
        static constexpr std::size_t CHUNK_CAPACITY_HEADROOM = 4;
        chunks.reserve(std::max(num_sections_capacity, num_pdsch_chunks) * CHUNK_CAPACITY_HEADROOM);
        pdsch_chunks.reserve(num_pdsch_chunks);
        modcomp_uplane_entries.reserve(num_sections_capacity);
        modcomp_mergeable_entry_indices.reserve(num_sections_capacity);
        if (bfw_params.has_value()) {
            bfw.reserve(BfwSlotState::ReserveParams{
                    .num_ports = bfw_params->max_ports,
                    .max_prbs = bfw_params->bandwidth_prbs,
                    .max_dynamic_bfw_groups = bfw_params->max_dynamic_bfw_groups});
        }
    }

    /// @return True if dynamic BFW sources are available for this slot
    [[nodiscard]] bool has_dynamic_bfw() const { return !bfw.dynamic_source_descriptors.empty(); }

    /**
     * Get sections span for a message (const)
     * @param[in] msg Message to get sections for
     * @return Span of sections belonging to this message
     */
    [[nodiscard]] std::span<const OranCPlaneSectionInfo>
    get_sections(const OranCPlaneMsgInfo &msg) const {
        return std::span{sections}.subspan(msg.section_pool_offset, msg.num_sections);
    }

    /**
     * Get sections span for a message (mutable)
     * @param[in] msg Message to get sections for
     * @return Mutable span of sections belonging to this message
     */
    [[nodiscard]] std::span<OranCPlaneSectionInfo> get_sections_mut(const OranCPlaneMsgInfo &msg) {
        return std::span{sections}.subspan(msg.section_pool_offset, msg.num_sections);
    }
};

} // namespace aerial::oran

WISE_ENUM_ADAPT(
        aerial::oran::ChannelType,
        Pusch,
        Pucch,
        Srs,
        Prach,
        Pdsch,
        PdschDmrs,
        CsiRs,
        Ssb,
        Pdcch,
        PuschUlpi)
WISE_ENUM_ADAPT(aerial::oran::DynamicBfwSourceMode, None, Scalar, PerPort)

// cppcheck-suppress functionStatic
template <> struct fmt::formatter<aerial::oran::PrbChunk> {
    /**
     * Accept an empty format spec; no format options are supported.
     *
     * @param[in] ctx Format parse context.
     * @return Iterator to the end of the parsed spec.
     */
    static constexpr auto parse(fmt::format_parse_context &ctx) { return ctx.begin(); }

    /**
     * Format a PrbChunk as `aerial::oran::PrbChunk(ch=..., sym=..., ...)`.
     *
     * @param[in] obj Value to format.
     * @param[in,out] ctx Format context.
     * @return Output iterator past the last character written.
     */
    template <typename FormatContext>
    auto
    format(const aerial::oran::PrbChunk &obj, FormatContext &ctx) const -> decltype(ctx.out()) {
        return fmt::format_to(
                ctx.out(),
                "aerial::oran::PrbChunk("
                "ch={}, sym={}, nsym={}, rb={}, size={}, re=0x{:03x}, port=0x{:x}, "
                "beam={}, mux={}, density={}, qam={}, beta={:.3f}, dmrs_sym=0x{:04x}, dmrs_cfg={}, "
                "bfw=[mode={}, has={}, src={}, prg={}, nprg={}]"
                ")",
                wise_enum::to_string(obj.channel_type),
                obj.start_symbol_index,
                obj.num_of_symbols,
                obj.rb_start,
                obj.rb_size,
                obj.re_mask,
                obj.port_mask,
                obj.beam_mapping,
                obj.pdsch_csi_mux_id,
                wise_enum::to_string(obj.freq_density),
                wise_enum::to_string(obj.qam_order),
                obj.beta,
                obj.dmrs_sym_bitmap,
                wise_enum::to_string(obj.dmrs_config),
                wise_enum::to_string(obj.bfw.dynamic_source_mode),
                obj.bfw.has_dynamic_source(),
                obj.bfw.dynamic_source_index,
                obj.bfw.static_prg_size,
                obj.bfw.static_num_prgs);
    }
};

#endif // AERIAL_ORAN_CPLANE_TYPES_HPP
