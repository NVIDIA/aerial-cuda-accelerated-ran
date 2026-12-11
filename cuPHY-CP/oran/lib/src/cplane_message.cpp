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
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <system_error>
#include <vector>

#include <aerial-fh-driver/oran.hpp>

#include <tl/expected.hpp>

#include "aerial/casts/casts.hpp"
#include "aerial/span_helpers/span_helpers.hpp"
#include "oran/bfw_store.hpp"
#include "oran/bfw_utils.hpp"
#include "oran/cplane_message.hpp"
#include "oran/cplane_types.hpp"
#include "oran/cplane_utils.hpp"
#include "oran/csi_rs_utils.hpp"
#include "oran/dpdk_buf.hpp" // IWYU pragma: keep
#include "oran/modcomp_utils.hpp"
#include "oran/oran_buf.hpp"
#include "oran/oran_errors.hpp"
#include "oran/pmi_beam_utils.hpp"
#include "oran_log.hpp"

namespace aerial::oran {

using aerial::casts::assume_cast;
using aerial::span_helpers::make_buffer_span;

namespace {

inline constexpr std::uint64_t LOG_INITIAL_EVENT_LIMIT = 16;
inline constexpr std::uint64_t LOG_EVENT_INTERVAL = 16384;

[[nodiscard]] bool should_log_rate_limited(std::atomic<std::uint64_t> &counter) noexcept {
    const auto occurrence = counter.fetch_add(1, std::memory_order_relaxed) + 1U;
    return occurrence <= LOG_INITIAL_EVENT_LIMIT || occurrence % LOG_EVENT_INTERVAL == 0U;
}

[[nodiscard]] bool should_log_timestamp_regression() noexcept {
    // Rate-limit repeated monotonic timestamp repairs: log the initial burst
    // for visibility, then sample periodically so a persistent scheduling
    // issue does not flood logs.
    static std::atomic<std::uint64_t> timestamp_regression_count{0};
    return should_log_rate_limited(timestamp_regression_count);
}

[[nodiscard]] bool should_log_mixed_bfw_timing() noexcept {
    static std::atomic<std::uint64_t> mixed_bfw_timing_count{0};
    return should_log_rate_limited(mixed_bfw_timing_count);
}

/**
 * Helper to calculate an offset pointer within a buffer with bounds checking
 *
 * Creates a span for bounds checking, then returns a pointer offset into that buffer.
 * This is a common pattern in C-plane message construction where we need to advance
 * pointers through packet buffers while maintaining safety guarantees.
 *
 * @tparam T Target pointer type
 * @param[in] base_ptr Base pointer to start of buffer
 * @param[in] total_size Total size of the buffer in bytes
 * @param[in] offset Offset in bytes from base_ptr
 * @return Pointer of type T* at base_ptr + offset
 */
template <typename T>
T *offset_within_buffer(void *base_ptr, std::size_t total_size, std::size_t offset) {
    auto span = make_buffer_span(base_ptr, total_size);
    return assume_cast<T>(span.subspan(offset).data());
}

/// Patch startPrbc (10 bits) and numPrbc (8 bits) in a section-type-1 header.
/// The first 4 bytes of oran_cmsg_sect1 are big-endian packed:
///   byte0: sectionId[11:4]
///   byte1: sectionId[3:0] | rb[1] | symInc[1] | startPrbc[9:8]
///   byte2: startPrbc[7:0]
///   byte3: numPrbc[7:0]
/// Writing via the SDK's bit-field unions through a reinterpret_cast'd
/// oran_cmsg_sect1* relies on type-punning that is not stable under all
/// optimization levels; patch the raw bytes directly.
///
/// `num_prbc` is written verbatim into the 8-bit field. Callers must already
/// have applied the O-RAN "all PRBs of the carrier" sentinel: write 0 when the
/// span covers the full carrier (ORAN_MAX_PRB_X_SLOT PRBs).
constexpr std::size_t SECT1_PRBC_PATCH_BYTES = 4;

void patch_sect1_section_id(std::span<std::uint8_t> section, const std::uint16_t section_id) {
    static constexpr std::uint8_t BYTE1_LOW_MASK = 0x0FU;
    static constexpr unsigned SECTION_ID_LOW_SHIFT = 4U;
    static constexpr std::uint16_t SECTION_ID_LOW_MASK = 0x000FU;
    static constexpr unsigned SECTION_ID_HIGH_SHIFT = 4U;
    const auto bytes = section.first<SECT1_PRBC_PATCH_BYTES>();
    bytes[0] = static_cast<std::uint8_t>(section_id >> SECTION_ID_HIGH_SHIFT);
    bytes[1] = static_cast<std::uint8_t>(
            (static_cast<unsigned>(bytes[1]) & BYTE1_LOW_MASK) |
            (static_cast<unsigned>(section_id & SECTION_ID_LOW_MASK) << SECTION_ID_LOW_SHIFT));
}

void patch_sect1_prbc(
        std::span<std::uint8_t> section,
        const std::uint16_t start_prbc,
        const std::uint16_t num_prbc) {
    static constexpr std::uint16_t START_LOW_MASK = 0x00FFU;
    static constexpr std::uint16_t START_HIGH_MASK = 0x0300U;
    static constexpr std::uint8_t BYTE1_UPPER_MASK = 0xFCU; // top 6 bits preserved
    static constexpr std::uint8_t BYTE_MASK = 0xFFU;
    static constexpr unsigned START_HIGH_SHIFT = 8U;
    const auto bytes = section.first<SECT1_PRBC_PATCH_BYTES>();
    const auto preserved = static_cast<unsigned>(bytes[1]) & BYTE1_UPPER_MASK;
    const auto start_hi = static_cast<unsigned>(start_prbc & START_HIGH_MASK) >> START_HIGH_SHIFT;
    bytes[1] = static_cast<std::uint8_t>(preserved | start_hi);
    bytes[2] = static_cast<std::uint8_t>(start_prbc & START_LOW_MASK);
    bytes[3] = static_cast<std::uint8_t>(static_cast<unsigned>(num_prbc) & BYTE_MASK);
}

/// O-RAN encodes a full-carrier span as numPrbc=0; only a full-band section
/// reaches ORAN_MAX_PRB_X_SLOT. Returns the wire numPrbc for a given span.
[[nodiscard]] std::uint16_t wire_numprbc(const std::uint16_t num_prbc) noexcept {
    return (num_prbc == ORAN_MAX_PRB_X_SLOT) ? std::uint16_t{0} : num_prbc;
}

/// PRB geometry of one ext11 section, resolved once per section/AP and shared by
/// the inline and chained emit paths.
///
/// `prbs_per_bundle` is the logical PRB span of one bundle. numBundPrb is 8
/// bits and saturates at 255, so a wider PRG is tiled into several bundles
/// that share one beam ID. Each of those bundles covers numBundPrb PRBs.
struct Ext11PrbSpan final {
    std::uint16_t start_prbc{};      //!< First PRB of the section
    std::uint16_t max_prbc{};        //!< One past the section's last PRB
    std::uint16_t total_bundles{};   //!< Bundles tiling the whole section
    std::uint16_t prbs_per_bundle{}; //!< Logical PRBs covered by one bundle
    bool full_carrier{};             //!< Section arrived with the numPrbc=0 sentinel
};

/// PRBs actually covered by a fragment of `bundles` bundles starting at
/// `frag_start_prbc`, clamped to what the section still owns.
[[nodiscard]] std::uint16_t ext11_fragment_prbs(
        const Ext11PrbSpan &span,
        const std::uint16_t frag_start_prbc,
        const std::uint16_t bundles) noexcept {
    if (frag_start_prbc >= span.max_prbc) {
        return 0;
    }
    const auto requested = static_cast<std::uint32_t>(bundles) * span.prbs_per_bundle;
    const auto available = static_cast<std::uint32_t>(span.max_prbc - frag_start_prbc);
    return static_cast<std::uint16_t>(std::min(requested, available));
}

/// Wire numPrbc for that fragment. A fragment that covers the whole section
/// keeps the section's full-carrier sentinel (numPrbc=0).
[[nodiscard]] std::uint16_t ext11_fragment_numprbc(
        const Ext11PrbSpan &span,
        const std::uint16_t frag_start_prbc,
        const std::uint16_t bundles) noexcept {
    if (bundles == 0) {
        if (span.full_carrier && frag_start_prbc == span.start_prbc) {
            return 0;
        }
        if (frag_start_prbc >= span.max_prbc) {
            return 0;
        }
        return wire_numprbc(static_cast<std::uint16_t>(span.max_prbc - frag_start_prbc));
    }
    const bool covers_section = frag_start_prbc == span.start_prbc && bundles >= span.total_bundles;
    if (span.full_carrier && covers_section) {
        return 0;
    }
    return wire_numprbc(ext11_fragment_prbs(span, frag_start_prbc, bundles));
}

// NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)

struct SectionMetadata final {
    std::uint8_t section_type{};
    std::uint8_t number_of_sections{};
    std::uint16_t common_hdr_size{};
    std::uint16_t section_size{};
    std::uint16_t pkt_section_info_room{};
    std::uint16_t mtu{}; //!< Original MTU; used for data_len = mtu - remaining_capacity
};

/**
 * Packet building state for sections with extensions
 *
 * `chain_bytes` tracks bytes attached as chained mbuf tails (DL dynamic BFW
 * chaining). These must NOT be folded into `pkt_remaining_capacity` or head
 * `data_len`: the head's `data_len` describes the head segment only, while
 * `pkt_len` and the eCPRI payload length describe the full chained packet.
 */
template <typename BufferType> struct PacketBuildState final {
    BufferType *current_buffer{};
    std::uint8_t *common_hdr_ptr{};
    std::uint8_t *section_ptr{};
    std::uint8_t *current_ptr{};
    oran_cmsg_sect_ext_type_11 *current_ext11_ptr{};
    std::uint16_t packet_num{};
    std::uint16_t total_section_info_size{};
    std::uint16_t pkt_remaining_capacity{};
    std::uint16_t current_ext5_len{};
    std::uint16_t current_ulpi_ext_len{}; //!< SE10 + SE24 bytes appended after this section
    std::uint16_t current_ext11_len{};
    std::uint16_t chain_bytes{};
    std::uint8_t sections_generated{};
};

/**
 * Holds calculated sizes for Extension 11 processing
 */
struct Ext11SizeInfo final {
    std::size_t ext11_hdr_size{};
    std::uint16_t bundle_hdr_size{};
    std::uint16_t bfw_iq_size{};
    std::uint16_t bundle_size{};
    std::size_t total_ext_size{};
    bool disable_bfws{};
};

/**
 * Validates section type and extracts basic metadata
 *
 * @param[in] info C-Plane message info
 * @param[in] mtu Maximum transmission unit
 * @return Section metadata
 */
[[nodiscard]] tl::expected<SectionMetadata, std::error_code>
extract_section_metadata(const OranCPlaneMsgInfo &info, const std::uint16_t mtu) {
    const auto &radio_app_hdr = info.section_common_hdr.sect_1_common_hdr.radioAppHdr;
    const std::uint8_t section_type = radio_app_hdr.sectionType;
    const std::uint8_t number_of_sections = radio_app_hdr.numberOfSections;

    // Fast path for section types 1 and 3 (UL/DL C-plane and PRACH)
    std::uint16_t common_hdr_size{};
    std::uint16_t section_size{};
    if (section_type == ORAN_CMSG_SECTION_TYPE_1) {
        common_hdr_size = sizeof(oran_cmsg_sect1_common_hdr);
        section_size = sizeof(oran_cmsg_sect1);
    } else if (section_type == ORAN_CMSG_SECTION_TYPE_3) {
        common_hdr_size = sizeof(oran_cmsg_sect3_common_hdr);
        section_size = sizeof(oran_cmsg_sect3);
    } else {
        const auto hdr_result = get_cmsg_common_hdr_size(section_type);
        if (!hdr_result.has_value()) {
            return tl::unexpected(hdr_result.error());
        }
        const auto sect_result = get_cmsg_section_size(section_type);
        if (!sect_result.has_value()) {
            return tl::unexpected(sect_result.error());
        }
        common_hdr_size = *hdr_result;
        section_size = *sect_result;
    }
    const auto pkt_section_info_room =
            static_cast<std::uint16_t>(mtu - ORAN_CMSG_HDR_OFFSET - common_hdr_size);

    return SectionMetadata{
            .section_type = section_type,
            .number_of_sections = number_of_sections,
            .common_hdr_size = common_hdr_size,
            .section_size = section_size,
            .pkt_section_info_room = pkt_section_info_room,
            .mtu = mtu,
    };
}

/**
 * Counts packets for messages without section extensions
 *
 * @param[in] metadata Section metadata
 * @return Number of packets needed
 */
[[nodiscard]] std::size_t count_packets_without_extensions(const SectionMetadata &metadata) {
    const auto total_section_info_size = metadata.section_size * metadata.number_of_sections;
    const auto num_packets = std::max(
            1UL,
            (static_cast<std::size_t>(total_section_info_size) +
             static_cast<std::size_t>(metadata.pkt_section_info_room) - 1) /
                    static_cast<std::size_t>(metadata.pkt_section_info_room));
    return num_packets;
}

/// Compute ext11 header size and bundle size from BfwExt11Wire.
/// Uses the wire's stored disableBFWs (shared section = BFW-enabled layout).
struct Ext11WireSizes final {
    std::size_t ext11_hdr_size{};
    std::uint16_t bundle_hdr_size{};
    std::uint16_t bundle_size{};
    bool disable_bfws{};
};

[[nodiscard]] Ext11WireSizes ext11_wire_sizes(const BfwExt11Wire &wire) {
    const auto fields = wire.extract();
    const bool disable_bfws = fields.disable_bfws;

    auto hdr_size = static_cast<std::size_t>(BfwExt11Wire::HEADER_SIZE);
    if (disable_bfws) {
        hdr_size -= 1; // No bfwCompHdr byte when disableBFWs=1
    }

    std::uint16_t bundle_hdr_size{};
    if (disable_bfws) {
        bundle_hdr_size =
                static_cast<std::uint16_t>(sizeof(oran_cmsg_sect_ext_type_11_disableBFWs_1_bundle));
    } else if (wire.static_bfw) {
        bundle_hdr_size = static_cast<std::uint16_t>(
                sizeof(oran_cmsg_sect_ext_type_11_disableBFWs_0_bundle_uncompressed));
    } else {
        bundle_hdr_size = static_cast<std::uint16_t>(
                sizeof(oran_cmsg_sect_ext_type_11_disableBFWs_0_bfp_compressed_bundle_hdr));
    }

    const auto bundle_size =
            static_cast<std::uint16_t>(bundle_hdr_size + (disable_bfws ? 0 : wire.bfw_iq_size));

    return {hdr_size, bundle_hdr_size, bundle_size, disable_bfws};
}

/// True when the section's ext11 wire indicates a chained dynamic-BFW emit.
[[nodiscard]] bool is_chained_dyn_bfw(const OranCPlaneSectionInfo &section, bool chaining_enabled) {
    if (!chaining_enabled) {
        return false;
    }
    if (!has_ext(section.ext_mask, SectionExtMask::Ext11)) {
        return false;
    }
    const auto fields = section.ext11_wire.extract();
    return !section.ext11_wire.static_bfw && !fields.disable_bfws;
}

/// Per-AP variant of `is_chained_dyn_bfw`: disabled-BFW on a given AP
/// (either a static-fallback predefined beam or dynamic per-port disableBFWs)
/// makes the emit path non-chained for that AP, even when the shared wire
/// would otherwise chain.
[[nodiscard]] bool is_chained_dyn_bfw_for_ap(
        const OranCPlaneSectionInfo &section, bool chaining_enabled, std::uint8_t ap_idx) {
    if (!is_chained_dyn_bfw(section, chaining_enabled)) {
        return false;
    }
    return !section.bfw_port_info.at(ap_idx).disable_bfws;
}

/// True when this AP takes the static-fallback path: the serializer writes a
/// predefined beam ID directly into the section header with `ef = 0` and
/// emits neither ext5 nor ext11.
[[nodiscard]] bool
is_static_fallback_ap(const OranCPlaneSectionInfo &section, std::uint8_t ap_idx) {
    if (!has_ext(section.ext_mask, SectionExtMask::Ext11)) {
        return false;
    }
    return section.ext11_wire.static_bfw && section.bfw_port_info.at(ap_idx).disable_bfws;
}

constexpr std::size_t EXT5_HDR_SIZE = sizeof(oran_cmsg_ext_hdr) + ModCompExt5Wire::SIZE;

[[nodiscard]] bool has_modcomp_ext(const OranCPlaneSectionInfo &section) {
    return has_ext(section.ext_mask, SectionExtMask::Ext5);
}

[[nodiscard]] std::size_t modcomp_ext_size(const OranCPlaneSectionInfo &section) {
    return has_ext(section.ext_mask, SectionExtMask::Ext5) ? EXT5_HDR_SIZE : 0U;
}

template <typename SpanType>
void append_modcomp_ext(const OranCPlaneSectionInfo &section, SpanType &buffer) {
    std::memcpy(buffer.data(), &section.ext5_hdr, sizeof(oran_cmsg_ext_hdr));
    buffer = buffer.subspan(sizeof(oran_cmsg_ext_hdr));
    std::memcpy(buffer.data(), &section.ext5_wire, ModCompExt5Wire::SIZE);
    buffer = buffer.subspan(ModCompExt5Wire::SIZE);
}

[[nodiscard]] BfwExt11Wire patch_wire_for_port_disable_bfws(const BfwExt11Wire &wire);

/// Section types that may carry C-plane section extensions on this path.
[[nodiscard]] constexpr bool supports_section_extensions(const std::uint8_t section_type) noexcept {
    return section_type == ORAN_CMSG_SECTION_TYPE_1 || section_type == ORAN_CMSG_SECTION_TYPE_5;
}

[[nodiscard]] std::uint8_t
section_ef(const OranCPlaneSectionInfo &section, const std::uint8_t section_type) noexcept {
    switch (section_type) {
    case ORAN_CMSG_SECTION_TYPE_1:
        return static_cast<std::uint8_t>(section.sect_1.ef.get());
    case ORAN_CMSG_SECTION_TYPE_5:
        return static_cast<std::uint8_t>(section.sect_5.ef.get());
    default:
        return 0;
    }
}

[[nodiscard]] std::size_t ulpi_extensions_serialized_bytes(const OranCPlaneSectionInfo &section) {
    std::size_t bytes{};
    if (has_ext(section.ext_mask, SectionExtMask::Ext10)) {
        bytes += sizeof(oran_cmsg_ext_hdr) + section.ext10_wire.size;
    }
    if (has_ext(section.ext_mask, SectionExtMask::Ext24)) {
        bytes += sizeof(oran_cmsg_ext_hdr) + section.ext24_wire.size;
    }
    return bytes;
}

/// Fresh-packet minimum ext-area bytes (after the section header) that prepare
/// actually emits for a specific AP. Unlike a shared-wire minimum, this
/// accounts for per-port patching of `disableBFWs` and the static-fallback
/// path that suppresses ext11 entirely for a predefined-beam port. It also
/// includes the ext11 tail padding for a single-bundle fragment so tight-MTU
/// validators agree with the fragment-emit loop on when the first bundle fits.
///
/// Returns the size of ext5 (if present) + effective ext11 header + one
/// effective bundle + its 4-byte-align padding; for static-fallback ports,
/// returns 0 because the serializer sets `ef = 0` and emits neither ext5 nor
/// ext11 for that AP.
[[nodiscard]] std::size_t
section_effective_ext_min(const OranCPlaneSectionInfo &section, const std::uint8_t ap_idx) {
    const bool has_ext11 = has_ext(section.ext_mask, SectionExtMask::Ext11);

    if (!has_ext11) {
        return modcomp_ext_size(section) + ulpi_extensions_serialized_bytes(section);
    }

    const auto &wire = section.ext11_wire;
    const auto &port_info = section.bfw_port_info.at(ap_idx);

    // Static-fallback: this AP has a predefined beam and the serializer writes
    // beamId directly into the section with `ef = 0`, so neither ext5 nor
    // ext11 is emitted for this AP.
    if (wire.static_bfw && port_info.disable_bfws) {
        return 0;
    }

    // Dynamic per-port disableBFWs: the wire header is patched on the stack
    // to disableBFWs=1 for this AP, which shrinks ext11_hdr and bundle_size.
    const BfwExt11Wire effective_wire = (!wire.static_bfw && port_info.disable_bfws)
                                                ? patch_wire_for_port_disable_bfws(wire)
                                                : wire;
    const auto sizes = ext11_wire_sizes(effective_wire);
    const auto single_block = sizes.ext11_hdr_size + sizes.bundle_size;
    const auto pad =
            oran_cmsg_se11_disableBFWs_0_padding_bytes(static_cast<std::uint32_t>(single_block));
    return modcomp_ext_size(section) + single_block + pad;
}

void repeat_static_beam_across_cap(BfwExt11Wire &wire, const std::uint16_t raw_span);

/// Several wire bundles repeat one dynamic PRG only when that section has a
/// single PRG wider than the 8-bit numBundPrb cap. A 273-PRB PRG is still
/// 255 then 18, both reading PRG 0. Two PRGs of 256 keep bundle i on PRG i:
/// the tile that starts at PRB 255 is PRG 1, not another copy of PRG 0.
[[nodiscard]] bool repeats_one_wide_dynamic_prg(const BfwExt11Wire &wire) noexcept {
    if (wire.static_bfw || wire.static_bfw_num_prgs != 1) {
        return false;
    }
    const auto num_bund_prb =
            static_cast<std::uint16_t>(wire.header.at(BfwExt11Wire::NUM_BUND_PRB_BYTE));
    return num_bund_prb != 0 && wire.static_bfw_prg_size > num_bund_prb;
}

/// Fresh-packet full ext-area bytes for a specific AP. This mirrors the
/// effective ext layout emitted by process_extension_11 and lets placement
/// keep an entire ext11 section together when it would fit in a fresh packet.
[[nodiscard]] std::size_t section_effective_ext_full(
        const OranCPlaneSectionInfo &section,
        const std::uint8_t ap_idx,
        const std::uint16_t *bundle_override = nullptr,
        const std::uint16_t *static_span = nullptr) {
    const bool has_ext11 = has_ext(section.ext_mask, SectionExtMask::Ext11);

    if (!has_ext11) {
        return modcomp_ext_size(section) + ulpi_extensions_serialized_bytes(section);
    }

    const auto &wire = section.ext11_wire;
    const auto &port_info = section.bfw_port_info.at(ap_idx);
    if (wire.static_bfw && port_info.disable_bfws) {
        return 0;
    }

    const BfwExt11Wire effective_wire = (!wire.static_bfw && port_info.disable_bfws)
                                                ? patch_wire_for_port_disable_bfws(wire)
                                                : wire;
    const auto sizes = ext11_wire_sizes(effective_wire);
    // Static CSI-RS multiplexed with PDSCH repeats one beam. The 255 cap on
    // numBundPrb makes a full carrier two wire bundles, the same layout
    // count_ext11_packets and process_extension_11 emit. Pricing the original
    // PRG count would split that CSI-RS half away from PDSCH.
    std::uint16_t bundle_count =
            bundle_override != nullptr ? *bundle_override : effective_wire.num_bundles;
    // One wide dynamic PRG is emitted as one-bundle sections. Pricing both
    // tiles together makes prepare open a fresh packet for tile 0 while
    // count keeps tile 0 in the current packet, and prepare then runs out of
    // mbufs. One tile is the size that actually has to fit. More than one
    // source PRG is priced as written so bundle i stays on PRG i.
    if (bundle_override == nullptr && repeats_one_wide_dynamic_prg(effective_wire)) {
        bundle_count = 1;
    }
    if (section.csirs_of_multiplex_pdsch_csirs && effective_wire.static_bfw) {
        BfwExt11Wire priced = effective_wire;
        // A fit-search candidate passes the fragment span. The original
        // 273-PRB section is two bundles, but each fragment of at most 255
        // PRBs is one bundle, which is what mux_prb_slice emits.
        // Fragment PRB span: prefer the static span, then the mux fragment
        // span, then the sect_1 PRB count.
        // NOLINTBEGIN(readability-avoid-nested-conditional-operator)
        const auto raw_num =
                static_span != nullptr
                        ? *static_span
                        : (section.mux_fragment_span
                                   ? section.mux_fragment_num
                                   : static_cast<std::uint16_t>(section.sect_1.numPrbc.get()));
        // NOLINTEND(readability-avoid-nested-conditional-operator)
        repeat_static_beam_across_cap(priced, raw_num);
        bundle_count = priced.num_bundles;
    }
    const auto ext11_len = static_cast<std::uint32_t>(sizes.ext11_hdr_size) +
                           static_cast<std::uint32_t>(sizes.bundle_size) * bundle_count;
    const auto pad = oran_cmsg_se11_disableBFWs_0_padding_bytes(ext11_len);
    return modcomp_ext_size(section) + ext11_len + pad;
}

/**
 * PDSCH+CSI-RS mux sections rebuilt so each on-wire fragment shares start/num.
 * Empty `owned` means the caller should keep the original section span.
 */
struct MuxExpansion final {
    /// Rebuilt sections. Empty when the caller should keep the original span.
    /// The span refers to fixed per-thread storage and is valid until the next
    /// expansion on this thread.
    std::span<const OranCPlaneSectionInfo> owned;
    std::uint16_t count{}; //!< Sections produced; may exceed what `owned` stores
};

/**
 * Rebuild multiplexed PDSCH and CSI-RS sections so each on-wire fragment
 * shares one PRB span and section id.
 *
 * @param[in] sections Sections for this message
 * @param[in] metadata Section metadata (carries MTU and section size)
 * @param[in] ap_idx Antenna port index this expansion is modeled for
 * @param[in] chaining_enabled Dynamic-BFW chaining mode
 * @param[in] dynamic_bfw Dynamic BFW sources; empty when the message has none
 * @return Rebuilt sections, or empty when the message has no multiplexed pair
 */
[[nodiscard]] MuxExpansion expand_pdsch_csirs_mux_fragments(
        std::span<const OranCPlaneSectionInfo> sections,
        const SectionMetadata &metadata,
        const std::uint8_t ap_idx,
        const bool chaining_enabled,
        std::span<const DynamicBfwSource> dynamic_bfw);

/**
 * Count consecutive PDSCH+CSI-RS sections that share one PRB span.
 *
 * A section that continues a span already started by the previous section
 * returns 1 so that member is not counted as the start of a new run.
 *
 * @param[in] sections Sections for this message
 * @param[in] section_num Index of the first section in the candidate run
 * @return Number of sections in the run
 */
[[nodiscard]] std::uint8_t mux_fragment_run_length(
        std::span<const OranCPlaneSectionInfo> sections, const std::uint8_t section_num) noexcept;

/**
 * On-wire byte count of one mux fragment run.
 *
 * @param[in] sections Sections for this message
 * @param[in] section_num Index of the first section in the run
 * @param[in] run_length Number of sections in the run
 * @param[in] metadata Section metadata (carries the section header size)
 * @param[in] ap_idx Antenna port index this size is modeled for
 * @return Total section bytes for the run
 */
[[nodiscard]] std::size_t mux_fragment_run_bytes(
        std::span<const OranCPlaneSectionInfo> sections,
        const std::uint8_t section_num,
        const std::uint8_t run_length,
        const SectionMetadata &metadata,
        const std::uint8_t ap_idx);

/// Choose the largest bundle count that fits in a chained ext11 fragment's
/// remaining head budget: `bundle_size * N + padding(N) <= room`, with
/// `N <= remaining_bundles`. `room` is the MTU bytes still available (i.e.
/// `mtu - head_used`). Returns 0 if not even one bundle fits.
[[nodiscard]] std::uint16_t chained_fragment_bundles_for_room(
        const std::size_t ext11_hdr_size,
        const std::uint16_t bundle_size,
        const std::uint32_t room,
        const std::uint16_t remaining_bundles) {
    if (bundle_size == 0 || remaining_bundles == 0 || room < bundle_size) {
        return 0;
    }
    auto n = std::min(static_cast<std::uint32_t>(remaining_bundles), room / bundle_size);
    while (n > 0) {
        const auto content = static_cast<std::uint32_t>(ext11_hdr_size) +
                             static_cast<std::uint32_t>(bundle_size) * n;
        const auto pad = oran_cmsg_se11_disableBFWs_0_padding_bytes(content);
        if ((static_cast<std::uint32_t>(bundle_size) * n) + pad <= room) {
            break;
        }
        --n;
    }
    return static_cast<std::uint16_t>(n);
}

[[nodiscard]] std::uint16_t inline_fragment_bundles_for_current_packet(
        std::uint16_t current_ext11_len,
        std::uint16_t bundle_size,
        std::uint16_t total_section_info_size,
        std::uint16_t pkt_section_info_room,
        std::uint16_t remaining_bundles);

/// Count packets and chain mbufs for a chained dynamic-BFW section using
/// the same per-MTU-fragment math as the prepare-path emit loop.
///
/// The boundary rule ensures a chained section always starts in a fresh
/// packet, so the first fragment reuses the packet the caller already
/// incremented. Each additional fragment adds one head packet. Each fragment
/// consumes one chain mbuf for the bundle bytes plus one more when the
/// ext11 tail needs padding.
[[nodiscard]] std::error_code count_chained_dyn_bfw_fragments(
        const OranCPlaneSectionInfo &section_info,
        const SectionMetadata &metadata,
        const std::uint8_t ap_idx,
        std::size_t &section_num_packets,
        std::size_t &section_bfw_mbufs) {
    // Caller guarantees this AP takes the chained path (dynamic BFW,
    // disableBFWs=0 on both shared wire and this port's port_info). No
    // per-port wire patching is needed here.
    (void)ap_idx;
    const auto sizes = ext11_wire_sizes(section_info.ext11_wire);
    const auto ext5_hdr_size = modcomp_ext_size(section_info);
    const auto header_bytes = metadata.section_size + ext5_hdr_size + sizes.ext11_hdr_size;
    const auto min_block_pad = oran_cmsg_se11_disableBFWs_0_padding_bytes(
            static_cast<std::uint32_t>(sizes.ext11_hdr_size + sizes.bundle_size));
    if (metadata.pkt_section_info_room < header_bytes + sizes.bundle_size + min_block_pad) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "MTU {} too small for chained ext11: need section({}) + ext5({}) + "
                "ext11_hdr({}) + bundle({}) + pad({}) <= room({})",
                metadata.mtu,
                metadata.section_size,
                ext5_hdr_size,
                sizes.ext11_hdr_size,
                sizes.bundle_size,
                min_block_pad,
                metadata.pkt_section_info_room);
        return make_error_code(OranErrc::MtuTooSmallForExt11);
    }

    // Per-packet room for chained bundle bytes = MTU - head bytes used
    //   = pkt_section_info_room - section - ext5 - ext11_hdr + (mtu - pkt_section_info_room
    //     part that's already outside room — i.e. ORAN_CMSG_HDR_OFFSET + common_hdr)
    // Simpler: head_used after section+ext5+ext11_hdr = mtu - pkt_section_info_room + header_bytes
    const auto head_used = static_cast<std::uint32_t>(metadata.mtu) -
                           static_cast<std::uint32_t>(metadata.pkt_section_info_room) +
                           static_cast<std::uint32_t>(header_bytes);
    const auto room_for_chain = (metadata.mtu > head_used) ? (metadata.mtu - head_used) : 0U;

    std::uint16_t remaining_bundles = section_info.ext11_wire.num_bundles;
    if (remaining_bundles == 0) {
        return {};
    }
    const bool repeats_wide_prg = repeats_one_wide_dynamic_prg(section_info.ext11_wire);

    std::size_t fragment_count = 0;
    while (remaining_bundles > 0) {
        const auto bundles_that_fit = chained_fragment_bundles_for_room(
                sizes.ext11_hdr_size, sizes.bundle_size, room_for_chain, remaining_bundles);
        const auto bundles_in_frag =
                repeats_wide_prg ? std::min<std::uint16_t>(bundles_that_fit, 1) : bundles_that_fit;
        if (bundles_in_frag == 0) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "MTU {} too small to carry a chained fragment",
                    metadata.mtu);
            return make_error_code(OranErrc::MtuTooSmallForExt11);
        }
        ++fragment_count;
        const auto chain_len = static_cast<std::uint32_t>(sizes.bundle_size) * bundles_in_frag;
        const auto padding = oran_cmsg_se11_disableBFWs_0_padding_bytes(
                static_cast<std::uint32_t>(sizes.ext11_hdr_size) + chain_len);
        section_bfw_mbufs += (padding > 0) ? 2U : 1U;
        remaining_bundles = static_cast<std::uint16_t>(remaining_bundles - bundles_in_frag);
    }

    // The chaining boundary already counted the first packet for this section; each
    // continuation fragment adds one more.
    section_num_packets += fragment_count - 1;
    return {};
}

/**
 * Counts packets needed for extension type 11
 *
 * @param[in] section_info Section information
 * @param[in] metadata Section metadata
 * @param[in] ap_idx Antenna port index this count is modeled for
 * @param[in,out] total_section_info_size Current packet usage
 * @param[in,out] section_num_packets Packet counter
 */
[[nodiscard]] std::error_code count_ext11_packets(
        const OranCPlaneSectionInfo &section_info,
        const SectionMetadata &metadata,
        const std::uint8_t ap_idx,
        std::uint16_t &total_section_info_size,
        std::size_t &section_num_packets) {
    if (!has_ext(section_info.ext_mask, SectionExtMask::Ext11)) {
        return {};
    }
    // Static-fallback APs skip ext11 entirely (serializer sets ef=0 and emits
    // a direct beamId), so they contribute no extension bytes to the packet.
    if (is_static_fallback_ap(section_info, ap_idx)) {
        return {};
    }
    const auto &wire = section_info.ext11_wire;
    const auto &port_info = section_info.bfw_port_info.at(ap_idx);
    // Dynamic per-port disableBFWs patches the wire on the stack; sizes
    // follow that effective layout so count matches prepare for this AP.
    BfwExt11Wire effective_wire = (!wire.static_bfw && port_info.disable_bfws)
                                          ? patch_wire_for_port_disable_bfws(wire)
                                          : wire;
    // Same static CSI-RS mux rule as process_extension_11: one beam, with a
    // second bundle when the 255 cap splits a full carrier.
    if (section_info.csirs_of_multiplex_pdsch_csirs && effective_wire.static_bfw) {
        const auto raw_num =
                section_info.mux_fragment_span
                        ? section_info.mux_fragment_num
                        : static_cast<std::uint16_t>(section_info.sect_1.numPrbc.get());
        repeat_static_beam_across_cap(effective_wire, raw_num);
    }
    const auto sizes = ext11_wire_sizes(effective_wire);
    const bool repeats_wide_dynamic_prg = repeats_one_wide_dynamic_prg(effective_wire);

    const auto ext5_hdr_size = modcomp_ext_size(section_info);

    [[maybe_unused]] const auto total_ext_size =
            ext5_hdr_size + sizes.ext11_hdr_size + static_cast<std::size_t>(sizes.bundle_size);

    NVLOGD_FMT(
            log_tag::CPLANE,
            "COUNT EXT11 SIZE CALC: MTU={}, pkt_section_info_room={}, "
            "section_size={}, "
            "ext11_hdr_size={}, bundle_size={}, total_ext_size={}, "
            "total_needed={}, disableBFWs={}",
            metadata.mtu,
            metadata.pkt_section_info_room,
            metadata.section_size,
            sizes.ext11_hdr_size,
            sizes.bundle_size,
            total_ext_size,
            metadata.section_size + total_ext_size,
            sizes.disable_bfws);

    // A fresh packet must hold section + ext5 + ext11_hdr + ONE bundle + its
    // 4-byte-align padding. Align this minimum with validate_ext11_mtu_sufficiency
    // in the prepare path so count doesn't accept MTUs that prepare later rejects.
    const auto single_block = sizes.ext11_hdr_size + sizes.bundle_size;
    const auto single_bundle_pad =
            oran_cmsg_se11_disableBFWs_0_padding_bytes(static_cast<std::uint32_t>(single_block));
    if (metadata.pkt_section_info_room <
        metadata.section_size + ext5_hdr_size + single_block + single_bundle_pad) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "MTU {} is too small to hold a section with a "
                "single extType 11 bundle, please increase it!",
                metadata.mtu);
        return make_error_code(OranErrc::MtuTooSmallForExt11);
    }

    const auto full_ext11_len =
            static_cast<std::size_t>(sizes.ext11_hdr_size) +
            (static_cast<std::size_t>(sizes.bundle_size) * effective_wire.num_bundles);
    const auto full_ext11_pad =
            oran_cmsg_se11_disableBFWs_0_padding_bytes(static_cast<std::uint32_t>(full_ext11_len));
    const auto full_ext_size = ext5_hdr_size + full_ext11_len + full_ext11_pad;
    if (!repeats_wide_dynamic_prg &&
        metadata.pkt_section_info_room >= metadata.section_size + full_ext_size) {
        if (total_section_info_size + full_ext_size > metadata.pkt_section_info_room) {
            ++section_num_packets;
            total_section_info_size = metadata.section_size;
        }
        total_section_info_size =
                static_cast<std::uint16_t>(total_section_info_size + full_ext_size);
        return {};
    }

    const auto min_ext_size = ext5_hdr_size + single_block + single_bundle_pad;
    if (total_section_info_size + min_ext_size > metadata.pkt_section_info_room) {
        ++section_num_packets;
        total_section_info_size = metadata.section_size;
    }

    total_section_info_size += static_cast<std::uint16_t>(ext5_hdr_size);
    total_section_info_size += static_cast<std::uint16_t>(sizes.ext11_hdr_size);

    auto current_ext11_len = static_cast<std::uint16_t>(sizes.ext11_hdr_size);
    std::uint16_t remaining_bundles = effective_wire.num_bundles;

    while (remaining_bundles > 0) {
        const auto bundles_that_fit = inline_fragment_bundles_for_current_packet(
                current_ext11_len,
                sizes.bundle_size,
                total_section_info_size,
                metadata.pkt_section_info_room,
                remaining_bundles);
        const auto bundles_in_run = repeats_wide_dynamic_prg
                                            ? std::min<std::uint16_t>(bundles_that_fit, 1)
                                            : bundles_that_fit;
        if (bundles_in_run == 0) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "MTU {} too small to carry an inline ext11 fragment",
                    metadata.mtu);
            return make_error_code(OranErrc::MtuTooSmallForExt11);
        }

        const auto run_bytes = static_cast<std::uint16_t>(
                static_cast<std::uint32_t>(sizes.bundle_size) * bundles_in_run);
        total_section_info_size = static_cast<std::uint16_t>(total_section_info_size + run_bytes);
        current_ext11_len = static_cast<std::uint16_t>(current_ext11_len + run_bytes);
        remaining_bundles = static_cast<std::uint16_t>(remaining_bundles - bundles_in_run);

        const auto padding = oran_cmsg_se11_disableBFWs_0_padding_bytes(current_ext11_len);
        if (remaining_bundles > 0) {
            ++section_num_packets;
            total_section_info_size = static_cast<std::uint16_t>(
                    metadata.section_size + ext5_hdr_size + sizes.ext11_hdr_size);
            current_ext11_len = static_cast<std::uint16_t>(sizes.ext11_hdr_size);
        } else {
            total_section_info_size = static_cast<std::uint16_t>(total_section_info_size + padding);
        }
    }
    return {};
}

/// Accumulate count bookkeeping for a non-chained section in
/// `count_packets_with_extensions`: add the section header, possibly cross to
/// the next packet, and extend with ext11 (bundle-fragmented) or ext5.
/// `ap_idx` selects the AP-specific effective layout, so static-fallback APs
/// skip extension accounting and dynamic per-port disableBFWs uses the
/// patched (smaller) ext11 layout.
[[nodiscard]] std::error_code count_non_chained_section(
        const OranCPlaneSectionInfo &section_info,
        const SectionMetadata &metadata,
        const std::uint8_t ap_idx,
        std::uint16_t &total_section_info_size,
        std::size_t &section_num_packets) {

    total_section_info_size =
            static_cast<std::uint16_t>(total_section_info_size + metadata.section_size);
    if (total_section_info_size > metadata.pkt_section_info_room) {
        ++section_num_packets;
        total_section_info_size = metadata.section_size;
    }

    if (section_ef(section_info, metadata.section_type) == 0) {
        return {};
    }

    // Static-fallback APs emit the section header with ef=0, suppressing both
    // ext5 and ext11. Don't add either to the packet accounting for this AP.
    if (is_static_fallback_ap(section_info, ap_idx)) {
        return {};
    }

    if (has_ext(section_info.ext_mask, SectionExtMask::Ext11)) {
        return count_ext11_packets(
                section_info, metadata, ap_idx, total_section_info_size, section_num_packets);
    }
    if (has_modcomp_ext(section_info)) {
        const auto ext5_size = modcomp_ext_size(section_info);
        if (total_section_info_size + ext5_size > metadata.pkt_section_info_room) {
            ++section_num_packets;
            total_section_info_size = metadata.section_size;
        }
        total_section_info_size = static_cast<std::uint16_t>(total_section_info_size + ext5_size);
        return {};
    }

    const auto ulpi_bytes = ulpi_extensions_serialized_bytes(section_info);
    if (ulpi_bytes > 0) {
        // Same limit append_ulpi_extensions() enforces: a section whose header and ULPI
        // extensions cannot fit in an empty packet is rejected here too, so count and
        // prepare never disagree about it.
        if (static_cast<std::size_t>(metadata.section_size) + ulpi_bytes >
            metadata.pkt_section_info_room) {
            return make_error_code(OranErrc::MtuTooSmallForSingleSection);
        }
        if (total_section_info_size + ulpi_bytes > metadata.pkt_section_info_room) {
            ++section_num_packets;
            total_section_info_size = metadata.section_size;
        }
        total_section_info_size = static_cast<std::uint16_t>(total_section_info_size + ulpi_bytes);
    }
    return {};
}

/**
 * Counts packets for messages with section extensions for a specific AP.
 *
 * @param[in] sections Sections span for this message
 * @param[in] metadata Section metadata (carries mtu)
 * @param[in] ap_idx Antenna port index this count is modeled for
 * @param[in] chaining_enabled Dynamic-BFW chaining mode
 * @return Packet count plus chain mbuf count
 */
[[nodiscard]] tl::expected<CPlanePacketCount, std::error_code> count_packets_with_extensions(
        std::span<const OranCPlaneSectionInfo> sections,
        const SectionMetadata &metadata,
        const std::uint8_t ap_idx,
        const bool chaining_enabled,
        const std::span<const DynamicBfwSource> dynamic_bfw) {
    if (metadata.pkt_section_info_room < metadata.section_size) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "MTU {} is too small for {} section header size {}",
                metadata.mtu,
                metadata.section_type,
                metadata.section_size);
        return tl::unexpected(make_error_code(OranErrc::MtuTooSmallForSectionHeader));
    }

    const auto mux_expansion = expand_pdsch_csirs_mux_fragments(
            sections, metadata, ap_idx, chaining_enabled, dynamic_bfw);
    if (mux_expansion.count > std::numeric_limits<std::uint8_t>::max()) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "PDSCH+CSI-RS mux expansion produced {} sections (max {})",
                mux_expansion.count,
                std::numeric_limits<std::uint8_t>::max());
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }
    const bool mux_expanded = mux_expansion.count != 0;
    const auto effective_sections = mux_expanded ? mux_expansion.owned : sections;
    const auto section_count = mux_expanded ? static_cast<std::uint8_t>(effective_sections.size())
                                            : metadata.number_of_sections;

    std::size_t section_num_packets = 1;
    std::size_t section_bfw_mbufs = 0;
    std::uint16_t total_section_info_size{};
    bool prev_section_dyn_bfw = false;

    for (std::uint8_t section_num = 0; section_num < section_count; ++section_num) {
        const auto &section_info = effective_sections[section_num];

        if (!supports_section_extensions(metadata.section_type)) {
            continue;
        }

        // Keep a PDSCH+CSI-RS fragment run in one packet (legacy peer.cpp
        // writes both sides of the pair before the next PRB span).
        if (const auto run = mux_fragment_run_length(effective_sections, section_num); run > 1) {
            const auto run_bytes =
                    mux_fragment_run_bytes(effective_sections, section_num, run, metadata, ap_idx);
            if (total_section_info_size != 0 && run_bytes <= metadata.pkt_section_info_room &&
                static_cast<std::size_t>(total_section_info_size) + run_bytes >
                        metadata.pkt_section_info_room) {
                ++section_num_packets;
                total_section_info_size = 0;
            }
        }

        // Chaining packet-boundary rule: force a new packet when prev or
        // current is dynamic-BFW-chained on this AP (disabled-BFW ports stay
        // on the inline path so they don't trigger a boundary).
        const bool is_chained_dyn_bfw =
                is_chained_dyn_bfw_for_ap(section_info, chaining_enabled, ap_idx);
        if (total_section_info_size != 0 && (prev_section_dyn_bfw || is_chained_dyn_bfw)) {
            ++section_num_packets;
            total_section_info_size = 0;
        }
        prev_section_dyn_bfw = is_chained_dyn_bfw;

        if (is_chained_dyn_bfw) {
            // Chained sections fragment by MTU at prepare time; model the
            // same math here so count stays aligned with prepare.
            if (const auto ec = count_chained_dyn_bfw_fragments(
                        section_info, metadata, ap_idx, section_num_packets, section_bfw_mbufs)) {
                return tl::unexpected(ec);
            }
            // Mark the last fragment's packet as non-empty so the boundary
            // rule fires for the next section. Exact value doesn't matter —
            // the boundary resets total_section_info_size — it just can't be
            // zero.
            total_section_info_size = metadata.section_size;
            continue;
        }

        if (const auto ec = count_non_chained_section(
                    section_info, metadata, ap_idx, total_section_info_size, section_num_packets)) {
            return tl::unexpected(ec);
        }
    }

    return CPlanePacketCount{
            .num_packets = std::max(std::size_t{1}, section_num_packets),
            .num_chain_mbufs = section_bfw_mbufs,
    };
}

/**
 * Finalizes current packet by setting size, sequence ID, and metadata
 *
 * @param[in,out] buffer Current buffer to finalize
 * @param[in,out] flow Flow for sequence ID management
 * @param[in] common_hdr_ptr Pointer to common header
 * @param[in] head_data_len Bytes in the head mbuf (no chained tail bytes)
 * @param[in] chain_bytes Bytes attached as chained mbuf tails (0 for unchained)
 * @param[in] sections_in_packet Number of sections in this packet
 * @param[in] is_uplink Direction flag
 */
template <typename BufferType>
void finalize_packet(
        BufferType &buffer,
        OranFlow &flow,
        std::uint8_t *common_hdr_ptr,
        const std::uint16_t head_data_len,
        const std::uint16_t chain_bytes,
        const std::uint8_t sections_in_packet,
        const bool is_uplink) {
    const auto total_pkt_len = static_cast<std::uint16_t>(head_data_len + chain_bytes);
    if (chain_bytes > 0) {
        buffer.set_chained_size(head_data_len, total_pkt_len);
    } else {
        buffer.set_size(head_data_len);
    }

    auto *data = data_as<PacketHeaderTemplate>(buffer);
    data->ecpri.ecpriSeqid =
            is_uplink ? flow.next_sequence_id_uplink() : flow.next_sequence_id_downlink();
    data->ecpri.ecpriPayload = cpu_to_be_16(
            static_cast<std::uint16_t>(total_pkt_len - sizeof(PacketHeaderTemplate) + 4));

    // Use span to access numberOfSections field without pointer arithmetic
    static constexpr auto SECTIONS_OFFSET = offsetof(oran_cmsg_radio_app_hdr, numberOfSections);
    auto buffer_span = make_buffer_span(common_hdr_ptr, SECTIONS_OFFSET + sizeof(std::uint8_t));
    buffer_span[SECTIONS_OFFSET] = static_cast<std::byte>(sections_in_packet);
}

/**
 * Initializes a new packet buffer with header templates
 *
 * @param[in,out] buffer Buffer to initialize
 * @param[in] flow Flow for packet header template
 * @param[in] info Message info containing common header
 * @param[in] common_hdr_size Size of common header to copy
 * @return Pointer to the start of the common header in the buffer
 */
template <typename BufferType>
[[nodiscard]] std::uint8_t *initialize_new_packet(
        BufferType &buffer,
        const OranFlow &flow,
        const OranCPlaneMsgInfo &info,
        const std::uint16_t common_hdr_size) {
    buffer.clear_flags();
    auto *data = data_as<PacketHeaderTemplate>(buffer);
    std::memcpy(data, &flow.get_packet_header_template(), sizeof(PacketHeaderTemplate));

    auto *common_hdr_ptr = data_at_offset<std::uint8_t>(buffer, sizeof(PacketHeaderTemplate));
    std::memcpy(common_hdr_ptr, &info.section_common_hdr.sect_1_common_hdr, common_hdr_size);

    return common_hdr_ptr;
}

/// Local copy of ext11_prbs_per_bundle so mux expansion can live with the
/// packet-count helpers. Bundles tile at numBundPrb. A dynamic PRG no wider
/// than that cap still spans one whole PRG per bundle.
[[nodiscard]] std::uint16_t mux_ext11_prbs_per_bundle(
        const OranCPlaneSectionInfo &section,
        const std::uint8_t ap_idx,
        const std::span<const DynamicBfwSource> dynamic_bfw) {
    const auto &wire = section.ext11_wire;
    const std::uint16_t wire_num_bund_prb = wire.header.at(BfwExt11Wire::NUM_BUND_PRB_BYTE);
    if (wire.static_bfw) {
        return wire_num_bund_prb;
    }
    const auto source_index = dynamic_source_index_for_section_port(section, ap_idx);
    if (!source_index || *source_index >= dynamic_bfw.size()) {
        return wire_num_bund_prb;
    }
    const auto prg_size = dynamic_bfw[*source_index].prg_size;
    if (prg_size == 0 || (wire_num_bund_prb != 0 && prg_size > wire_num_bund_prb)) {
        return wire_num_bund_prb;
    }
    return prg_size;
}

/// True when this AP writes ext11 inline (not chained, not a static-fallback beam).
[[nodiscard]] bool section_emits_inline_ext11(
        const OranCPlaneSectionInfo &section,
        const std::uint8_t ap_idx,
        const bool chaining_enabled) noexcept {
    if (!has_ext(section.ext_mask, SectionExtMask::Ext11)) {
        return false;
    }
    if (section.sect_1.ef.get() == 0) {
        return false;
    }
    if (is_static_fallback_ap(section, ap_idx)) {
        return false;
    }
    if (is_chained_dyn_bfw_for_ap(section, chaining_enabled, ap_idx)) {
        return false;
    }
    return section.ext11_wire.num_bundles > 0;
}

[[nodiscard]] bool
same_section_span(const OranCPlaneSectionInfo &lhs, const OranCPlaneSectionInfo &rhs) noexcept {
    return lhs.sect_1.sectionId.get() == rhs.sect_1.sectionId.get() &&
           lhs.sect_1.startPrbc.get() == rhs.sect_1.startPrbc.get() &&
           lhs.sect_1.numPrbc.get() == rhs.sect_1.numPrbc.get();
}

[[nodiscard]] std::uint16_t section_span_prbs(const OranCPlaneSectionInfo &section) noexcept {
    const auto num = static_cast<std::uint16_t>(section.sect_1.numPrbc.get());
    return (num == 0) ? static_cast<std::uint16_t>(ORAN_MAX_PRB_X_SLOT) : num;
}

[[nodiscard]] std::size_t section_on_wire_bytes(
        const OranCPlaneSectionInfo &section,
        const SectionMetadata &metadata,
        const std::uint8_t ap_idx) {
    return static_cast<std::size_t>(metadata.section_size) +
           section_effective_ext_full(section, ap_idx);
}

std::uint8_t mux_fragment_run_length(
        std::span<const OranCPlaneSectionInfo> sections, const std::uint8_t section_num) noexcept {
    if (section_num >= sections.size()) {
        return 1;
    }
    if (section_num > 0 && same_section_span(sections[section_num - 1], sections[section_num]) &&
        (sections[section_num - 1].csirs_of_multiplex_pdsch_csirs ||
         sections[section_num].csirs_of_multiplex_pdsch_csirs)) {
        return 1;
    }
    std::uint8_t run = 1;
    while (static_cast<std::size_t>(section_num) + run < sections.size() &&
           same_section_span(sections[section_num], sections[section_num + run]) &&
           (sections[section_num].csirs_of_multiplex_pdsch_csirs ||
            sections[section_num + run].csirs_of_multiplex_pdsch_csirs)) {
        ++run;
    }
    return run;
}

std::size_t mux_fragment_run_bytes(
        std::span<const OranCPlaneSectionInfo> sections,
        const std::uint8_t section_num,
        const std::uint8_t run_length,
        const SectionMetadata &metadata,
        const std::uint8_t ap_idx) {
    std::size_t bytes{};
    for (std::uint8_t offset = 0; offset < run_length; ++offset) {
        bytes += section_on_wire_bytes(sections[section_num + offset], metadata, ap_idx);
    }
    return bytes;
}

/// Source-PRG offset of wire bundle `bundle_idx`.
/// A PRG wider than the 8-bit numBundPrb cap is tiled by several bundles that
/// share that PRG and its beam ID. When prg_size equals numBundPrb, or either
/// is zero, this is `bundle_idx`.
[[nodiscard]] std::uint16_t ext11_bundle_prg_offset(
        const std::uint16_t bundle_idx,
        const std::uint16_t num_bund_prb,
        const std::uint16_t prg_size) noexcept {
    if (num_bund_prb == 0 || prg_size == 0 || prg_size <= num_bund_prb) {
        return bundle_idx;
    }
    return static_cast<std::uint16_t>(
            (static_cast<std::uint32_t>(bundle_idx) * num_bund_prb) / prg_size);
}

/// Beam-id shift so a tail fragment's bundle 0 is the original bundle
/// `bundle_base`. A PRG wider than numBundPrb keeps the same beam on every
/// tile; otherwise the id advances once per bundle.
[[nodiscard]] std::uint16_t
mux_bundle_beam_delta(const BfwExt11Wire &wire, const std::uint16_t bundle_base) noexcept {
    return ext11_bundle_prg_offset(
            bundle_base,
            static_cast<std::uint16_t>(wire.header.at(BfwExt11Wire::NUM_BUND_PRB_BYTE)),
            wire.static_bfw_prg_size);
}

/// RU does not trust our bundle counter. It expands a wire numPrbc of 0 to
/// dlGridSize and then reads ceil(span / numBundPrb) bundles. numBundPrb is
/// 8 bits, so a 273-PRB carrier with the 255 cap is two bundles. Legacy
/// fill_static_section_ext puts the same static beam on every one of them.
/// Writing only the first makes the RU parse the following bytes as bundle 1.
void repeat_static_beam_across_cap(BfwExt11Wire &wire, const std::uint16_t raw_span) {
    const auto span = raw_span == 0 ? static_cast<std::uint16_t>(ORAN_MAX_PRB_X_SLOT) : raw_span;
    const auto bund = std::min(span, std::uint16_t{255});
    if (bund == 0) {
        wire.num_bundles = 1;
        return;
    }
    wire.header.at(BfwExt11Wire::NUM_BUND_PRB_BYTE) = static_cast<std::uint8_t>(bund);
    wire.num_bundles =
            static_cast<std::uint16_t>((static_cast<std::uint32_t>(span) + bund - 1U) / bund);
    // prg_off in copy_ext11_bundle stays 0 while prg_size >= span, so both
    // the 255-PRB bundle and the orphan reuse bundle_beam_id.
    if (wire.static_bfw_prg_size < span) {
        wire.static_bfw_prg_size = span;
    }
}

/// Static CSI-RS multiplexed with PDSCH is one beam repeated on every
/// fragment. Legacy `peer.cpp` sets `numBundPrb` to that fragment's PRB count
/// instead of consuming the single bundle on the first piece. A static PDSCH
/// member is not this case; its bundles stay on the dynamic cursor.
[[nodiscard]] bool static_bundle_repeats(const OranCPlaneSectionInfo &section) noexcept {
    return section.csirs_of_multiplex_pdsch_csirs &&
           has_ext(section.ext_mask, SectionExtMask::Ext11) && section.ext11_wire.static_bfw;
}

struct MuxFragmentBundles {
    std::uint16_t count{};
    std::uint16_t base{};
    bool repeats_static{};
};

// NOLINTBEGIN(bugprone-easily-swappable-parameters) internal helper; parameter order is fixed by
// the caller contract
[[nodiscard]] OranCPlaneSectionInfo mux_prb_slice(
        const OranCPlaneSectionInfo &source,
        const std::uint16_t frag_start,
        const std::uint16_t frag_prbs,
        const bool covers_original,
        const std::uint16_t bundle_base,
        const std::uint16_t bundle_count,
        const std::uint8_t ap_idx,
        const bool chaining_enabled,
        const std::uint16_t section_id) {
    auto slice = source;
    // numPrbc == 0 is the full-carrier sentinel and is only legal from PRB 0.
    // Legacy populate_section_info rejects any other start with that sentinel.
    const std::uint16_t wire_num =
            (frag_start == 0 && (covers_original || frag_prbs == ORAN_MAX_PRB_X_SLOT))
                    ? std::uint16_t{0}
                    : static_cast<std::uint16_t>(std::min<std::uint16_t>(frag_prbs, 255));
    // startPrbc and numPrbc share one 32-bit word. Bitfield assignment of the
    // two members does not leave both values in the bytes memcpy later copies
    // (the same reason patch_sect1_prbc exists). Write the wire bytes directly.
    std::array<std::uint8_t, sizeof(oran_cmsg_sect1)> sect_bytes{};
    std::memcpy(sect_bytes.data(), &slice.sect_1, sect_bytes.size());
    // Legacy peer.cpp assigns one fresh section id per fragment and shares it
    // across the CSI-RS and PDSCH sides. The RU counts PRBs only for the first
    // section of a consecutive same-id run, so later fragments need their own id.
    patch_sect1_section_id(
            std::span<std::uint8_t>{sect_bytes.data(), SECT1_PRBC_PATCH_BYTES}, section_id);
    patch_sect1_prbc(
            std::span<std::uint8_t>{sect_bytes.data(), SECT1_PRBC_PATCH_BYTES},
            frag_start,
            wire_num);
    std::memcpy(&slice.sect_1, sect_bytes.data(), sect_bytes.size());
    slice.mux_fragment_span = true;
    slice.mux_fragment_start = frag_start;
    slice.mux_fragment_num = wire_num;
    if (static_bundle_repeats(source)) {
        repeat_static_beam_across_cap(slice.ext11_wire, frag_prbs);
        return slice;
    }
    if (!section_emits_inline_ext11(source, ap_idx, chaining_enabled)) {
        return slice;
    }
    slice.ext11_wire.num_bundles = bundle_count;
    auto &port = slice.bfw_port_info.at(ap_idx);
    port.bundle_beam_id = static_cast<std::uint16_t>(
            port.bundle_beam_id + mux_bundle_beam_delta(source.ext11_wire, bundle_base));
    return slice;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

[[nodiscard]] std::uint16_t bundles_covering_prbs(
        const OranCPlaneSectionInfo &section,
        const std::uint16_t frag_prbs,
        const std::uint16_t bundles_left,
        const std::uint8_t ap_idx,
        const std::span<const DynamicBfwSource> dynamic_bfw) {
    if (bundles_left == 0 || frag_prbs == 0) {
        return 0;
    }
    const auto prbs_per = mux_ext11_prbs_per_bundle(section, ap_idx, dynamic_bfw);
    if (prbs_per == 0) {
        return std::min(bundles_left, std::uint16_t{1});
    }
    const auto need = static_cast<std::uint16_t>(
            (static_cast<std::uint32_t>(frag_prbs) + prbs_per - 1) / prbs_per);
    return std::min(bundles_left, need);
}

[[nodiscard]] MuxFragmentBundles mux_fragment_bundles(
        const OranCPlaneSectionInfo &member,
        const bool is_driver,
        const std::uint16_t driver_bundles,
        const std::uint16_t frag_prbs,
        const std::uint16_t cursor,
        const std::uint8_t ap_idx,
        const bool chaining_enabled,
        const std::span<const DynamicBfwSource> dynamic_bfw) {
    if (static_bundle_repeats(member)) {
        return {.count = 1, .base = 0, .repeats_static = true};
    }
    if (!section_emits_inline_ext11(member, ap_idx, chaining_enabled)) {
        return {};
    }
    const auto left = static_cast<std::uint16_t>(member.ext11_wire.num_bundles - cursor);
    const auto count =
            is_driver ? driver_bundles
                      : bundles_covering_prbs(member, frag_prbs, left, ap_idx, dynamic_bfw);
    return {.count = count, .base = cursor, .repeats_static = false};
}

// NOLINTBEGIN(readability-function-cognitive-complexity) inherently branchy low-level mux
// fragment expansion logic
MuxExpansion expand_pdsch_csirs_mux_fragments(
        std::span<const OranCPlaneSectionInfo> sections,
        const SectionMetadata &metadata,
        const std::uint8_t ap_idx,
        const bool chaining_enabled,
        const std::span<const DynamicBfwSource> dynamic_bfw) {
    if (metadata.section_type != ORAN_CMSG_SECTION_TYPE_1 || sections.empty()) {
        return {};
    }

    // A message with no multiplexed CSI-RS returns empty below, after copying
    // every section. Skip that heap work on the common ext11 path.
    bool any_mux = false;
    for (const auto &section : sections) {
        if (section.csirs_of_multiplex_pdsch_csirs) {
            any_mux = true;
            break;
        }
    }
    if (!any_mux) {
        return {};
    }

    // numberOfSections is 8 bits. Indexes and the rebuilt sections stay in
    // fixed storage; a mux pair does not allocate.
    constexpr std::size_t MUX_SECTION_CAP = 255;
    if (sections.size() > MUX_SECTION_CAP) {
        return {};
    }
    std::array<std::uint8_t, MUX_SECTION_CAP> consumed{};
    thread_local std::array<OranCPlaneSectionInfo, MUX_SECTION_CAP> scratch{};
    std::uint16_t out_n = 0;
    const auto push_out = [&](const OranCPlaneSectionInfo &section) {
        if (out_n < MUX_SECTION_CAP) {
            // NOLINTBEGIN(cppcoreguidelines-pro-bounds-constant-array-index) bounds are
            // guaranteed by MUX_SECTION_CAP check above
            scratch[out_n] = section;
            // NOLINTEND(cppcoreguidelines-pro-bounds-constant-array-index)
        }
        ++out_n;
    };
    bool rewritten = false;
    // Fragment 0 keeps the section id from FAPI. Later fragments take the next
    // free id, matching peer.cpp nxt_section_id[ap_idx]++.
    std::uint16_t next_fragment_section_id{};
    for (const auto &section : sections) {
        const auto id = static_cast<std::uint16_t>(section.sect_1.sectionId.get());
        const auto after = static_cast<std::uint16_t>((static_cast<unsigned>(id) + 1U) & 0x0FFFU);
        if (next_fragment_section_id <= id) {
            next_fragment_section_id = after;
        }
    }

    for (std::size_t index = 0; index < sections.size(); ++index) {
        // NOLINTBEGIN(cppcoreguidelines-pro-bounds-constant-array-index) bounds are guaranteed
        // by MUX_SECTION_CAP check above
        if (consumed[index] != 0) {
            // NOLINTEND(cppcoreguidelines-pro-bounds-constant-array-index)
            continue;
        }

        std::array<std::size_t, MUX_SECTION_CAP> group{};
        std::size_t group_n = 0;
        bool has_csirs = false;
        bool has_pdsch = false;
        bool has_chained = false;
        for (std::size_t other = 0; other < sections.size(); ++other) {
            // NOLINTBEGIN(cppcoreguidelines-pro-bounds-constant-array-index) bounds are
            // guaranteed by MUX_SECTION_CAP check above
            if (consumed[other] != 0 || !same_section_span(sections[index], sections[other])) {
                // NOLINTEND(cppcoreguidelines-pro-bounds-constant-array-index)
                continue;
            }
            group.at(group_n++) = other;
            has_csirs = has_csirs || sections[other].csirs_of_multiplex_pdsch_csirs;
            has_pdsch = has_pdsch || !sections[other].csirs_of_multiplex_pdsch_csirs;
            has_chained = has_chained ||
                          is_chained_dyn_bfw_for_ap(sections[other], chaining_enabled, ap_idx);
        }

        // Chained dynamic BFW already starts its own packet. Leave that pair
        // on the legacy per-section path.
        if (group_n < 2 || !has_csirs || !has_pdsch || has_chained) {
            push_out(sections[index]);
            continue;
        }

        rewritten = true;
        for (std::size_t gi = 0; gi < group_n; ++gi) {
            consumed.at(group.at(gi)) = 1;
        }

        // PDSCH, then its CSI-RS partner. section_id_lookback_index is the
        // distance back to that PDSCH section; 1 is the single-chunk case.
        std::array<std::size_t, MUX_SECTION_CAP> ordered{};
        std::size_t ordered_n = 0;
        for (std::size_t gi = 0; gi < group_n; ++gi) {
            if (!sections[group.at(gi)].csirs_of_multiplex_pdsch_csirs) {
                ordered.at(ordered_n++) = group.at(gi);
            }
        }
        for (std::size_t gi = 0; gi < group_n; ++gi) {
            if (sections[group.at(gi)].csirs_of_multiplex_pdsch_csirs) {
                ordered.at(ordered_n++) = group.at(gi);
            }
        }

        std::size_t together{};
        for (std::size_t oi = 0; oi < ordered_n; ++oi) {
            together += section_on_wire_bytes(sections[ordered.at(oi)], metadata, ap_idx);
        }
        if (together <= metadata.pkt_section_info_room) {
            for (std::size_t oi = 0; oi < ordered_n; ++oi) {
                push_out(sections[ordered.at(oi)]);
            }
            continue;
        }

        // Legacy peer.cpp drives the split from the PDSCH section. Using the
        // larger CSI-RS extension instead keeps emitting fragments after the
        // PDSCH bundles are used up, and those empty fragments are stored
        // with numPrbc 0.
        std::size_t driver = ordered.at(0);
        for (std::size_t oi = 0; oi < ordered_n; ++oi) {
            const auto member = ordered.at(oi);
            if (!sections[member].csirs_of_multiplex_pdsch_csirs &&
                section_emits_inline_ext11(sections[member], ap_idx, chaining_enabled)) {
                driver = member;
                break;
            }
        }
        if (sections[driver].csirs_of_multiplex_pdsch_csirs) {
            for (std::size_t oi = 0; oi < ordered_n; ++oi) {
                const auto member = ordered.at(oi);
                if (section_emits_inline_ext11(sections[member], ap_idx, chaining_enabled)) {
                    driver = member;
                    break;
                }
            }
        }
        const auto &driver_section = sections[driver];
        const auto driver_prbs_per = mux_ext11_prbs_per_bundle(driver_section, ap_idx, dynamic_bfw);
        if (!section_emits_inline_ext11(driver_section, ap_idx, chaining_enabled) ||
            driver_prbs_per == 0) {
            for (std::size_t oi = 0; oi < ordered_n; ++oi) {
                push_out(sections[ordered.at(oi)]);
            }
            continue;
        }

        const auto origin_start = static_cast<std::uint16_t>(driver_section.sect_1.startPrbc.get());
        const auto origin_prbs = section_span_prbs(driver_section);
        const bool origin_full_carrier = driver_section.sect_1.numPrbc.get() == 0;
        std::array<std::uint16_t, MUX_SECTION_CAP> bundle_cursor{};
        std::uint16_t prb_done{};
        while (prb_done < origin_prbs) {
            const auto remaining = static_cast<std::uint16_t>(origin_prbs - prb_done);
            const auto driver_ord = static_cast<std::size_t>(
                    std::find(
                            ordered.begin(),
                            ordered.begin() + static_cast<std::ptrdiff_t>(ordered_n),
                            driver) -
                    ordered.begin());
            // NOLINTBEGIN(cppcoreguidelines-pro-bounds-constant-array-index) driver_ord is bounded
            // by ordered_n <= MUX_SECTION_CAP
            const auto driver_left = static_cast<std::uint16_t>(
                    driver_section.ext11_wire.num_bundles - bundle_cursor[driver_ord]);
            // NOLINTEND(cppcoreguidelines-pro-bounds-constant-array-index)
            if (driver_left == 0) {
                break;
            }

            const auto slice_bytes = [&](const std::uint16_t driver_bundles) {
                const auto frag_prbs = static_cast<std::uint16_t>(std::min(
                        static_cast<std::uint32_t>(remaining),
                        static_cast<std::uint32_t>(driver_bundles) * driver_prbs_per));
                std::size_t total{};
                for (std::size_t ord = 0; ord < ordered_n; ++ord) {
                    const auto &member = sections[ordered.at(ord)];
                    const auto frag = mux_fragment_bundles(
                            member,
                            ordered.at(ord) == driver,
                            driver_bundles,
                            frag_prbs,
                            bundle_cursor.at(ord),
                            ap_idx,
                            chaining_enabled,
                            dynamic_bfw);
                    // The copy in mux_prb_slice exists to emit the fragment.
                    // Size only needs the fragment bundle count. Static CSI-RS
                    // is priced from frag_prbs, not the original full carrier.
                    // An inline dynamic member uses frag.count.
                    if (static_bundle_repeats(member)) {
                        total += static_cast<std::size_t>(metadata.section_size) +
                                 section_effective_ext_full(member, ap_idx, nullptr, &frag_prbs);
                    } else if (!section_emits_inline_ext11(member, ap_idx, chaining_enabled)) {
                        total += section_on_wire_bytes(member, metadata, ap_idx);
                    } else {
                        total += static_cast<std::size_t>(metadata.section_size) +
                                 section_effective_ext_full(member, ap_idx, &frag.count);
                    }
                }
                return total;
            };

            // Legacy peer.cpp caps a PDSCH+CSI-RS fragment at
            // ORAN_MAX_PRB_X_SECTION. numPrbc 0 is the full-carrier sentinel
            // and is not used for these fragments.
            const auto prb_limit =
                    static_cast<std::uint32_t>(std::min(remaining, std::uint16_t{255}));
            const auto max_fit_for_prbs = static_cast<std::uint16_t>(std::min(
                    static_cast<std::uint32_t>(driver_left),
                    std::max(
                            std::uint32_t{1},
                            (prb_limit + driver_prbs_per - 1) / driver_prbs_per)));

            std::uint16_t fit = 1;
            for (std::uint16_t candidate = max_fit_for_prbs; candidate > 1; --candidate) {
                if (static_cast<std::uint32_t>(candidate) * driver_prbs_per > prb_limit) {
                    continue;
                }
                if (slice_bytes(candidate) <= metadata.pkt_section_info_room) {
                    fit = candidate;
                    break;
                }
            }

            auto frag_prbs = static_cast<std::uint16_t>(
                    std::min(prb_limit, static_cast<std::uint32_t>(fit) * driver_prbs_per));
            if (frag_prbs == 0) {
                break;
            }
            fit = static_cast<std::uint16_t>(std::min(
                    static_cast<std::uint32_t>(fit),
                    (static_cast<std::uint32_t>(frag_prbs) + driver_prbs_per - 1) /
                            driver_prbs_per));
            const auto frag_start = static_cast<std::uint16_t>(origin_start + prb_done);
            const bool covers_original =
                    origin_full_carrier && prb_done == 0 && frag_prbs == origin_prbs;
            const auto frag_section_id =
                    (prb_done == 0)
                            ? static_cast<std::uint16_t>(driver_section.sect_1.sectionId.get())
                            : next_fragment_section_id++;

            for (std::size_t ord = 0; ord < ordered_n; ++ord) {
                const auto &member = sections[ordered.at(ord)];
                const auto frag = mux_fragment_bundles(
                        member,
                        ordered.at(ord) == driver,
                        fit,
                        frag_prbs,
                        bundle_cursor.at(ord),
                        ap_idx,
                        chaining_enabled,
                        dynamic_bfw);
                if (!frag.repeats_static) {
                    bundle_cursor.at(ord) =
                            static_cast<std::uint16_t>(bundle_cursor.at(ord) + frag.count);
                }
                // A non-driver inline member can run out of bundles before the
                // PDSCH span does. Legacy peer.cpp never writes that tail with
                // numBundles 0; skip the member and keep sending the driver.
                if (section_emits_inline_ext11(member, ap_idx, chaining_enabled) &&
                    !frag.repeats_static && frag.count == 0) {
                    continue;
                }
                push_out(mux_prb_slice(
                        member,
                        frag_start,
                        frag_prbs,
                        covers_original,
                        frag.base,
                        frag.count,
                        ap_idx,
                        chaining_enabled,
                        frag_section_id));
            }
            prb_done = static_cast<std::uint16_t>(prb_done + frag_prbs);
        }
    }

    if (!rewritten) {
        return {};
    }
    const auto stored = std::min<std::size_t>(out_n, MUX_SECTION_CAP);
    return MuxExpansion{
            .owned = std::span<const OranCPlaneSectionInfo>{scratch.data(), stored},
            .count = out_n};
}
// NOLINTEND(readability-function-cognitive-complexity)

} // namespace

namespace {

/**
 * Validates basic message parameters
 *
 * @tparam BufferSpanType Type of buffer span
 * @param[in] buffers Buffer span
 * @param[in] metadata Section metadata (carries mtu, pkt_section_info_room, section_size)
 * @param[in] num_sections Number of sections
 */
template <typename BufferSpanType>
[[nodiscard]] std::error_code validate_message_parameters(
        BufferSpanType buffers, const SectionMetadata &metadata, const std::uint8_t num_sections) {
    if (buffers.empty()) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "prepare_cplane_message: No buffers provided - cannot create packets");
        return make_error_code(OranErrc::InvalidBufferArray);
    }

    if (metadata.mtu == 0) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "prepare_cplane_message: MTU cannot be zero");
        return make_error_code(OranErrc::MtuCannotBeZero);
    }

    if (num_sections > 0 && metadata.pkt_section_info_room < metadata.section_size) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "prepare_cplane_message: MTU too small - single section ({} bytes) doesn't fit in "
                "available space ({} bytes)",
                metadata.section_size,
                metadata.pkt_section_info_room);
        return make_error_code(OranErrc::MtuTooSmallForSingleSection);
    }
    return {};
}

/**
 * Advances section pointer and resets extension lengths
 *
 * @param[in,out] state Packet building state
 * @param[in] metadata Section metadata
 */
template <typename BufferType>
void advance_section_ptr_and_reset_extensions(
        PacketBuildState<BufferType> &state, const SectionMetadata &metadata) {
    const std::size_t total_advance = static_cast<std::size_t>(metadata.section_size) +
                                      static_cast<std::size_t>(state.current_ext5_len) +
                                      static_cast<std::size_t>(state.current_ulpi_ext_len) +
                                      static_cast<std::size_t>(state.current_ext11_len);
    state.section_ptr =
            offset_within_buffer<std::uint8_t>(state.section_ptr, total_advance, total_advance);
    state.current_ext5_len = 0;
    state.current_ulpi_ext_len = 0;
}

[[nodiscard]] bool
beam_mapping_patches_section_header(const OranCPlaneSectionInfo &section) noexcept {
    static constexpr BeamMapping EMPTY_BEAM_MAPPING{};
    return section.beam_mapping != EMPTY_BEAM_MAPPING &&
           section.dynamic_bfw_source_mode != DynamicBfwSourceMode::PerPort;
}

/// Copy section data to packet buffer and patch beamId for the given antenna port.
/// When beam_mapping is all-zero (bf_enabled=false or not yet populated), no patching occurs.
void copy_section_to_buffer(
        std::uint8_t *dest,
        const std::uint8_t section_type,
        const OranCPlaneSectionInfo &section,
        const std::uint16_t section_size,
        const std::uint8_t ap_idx) {
    // Patch beamId on a stack copy BEFORE memcpy to avoid store-to-load forwarding
    // stall (memcpy writes 8 bytes, then Bitfield<>::operator= reads back 2 bytes
    // at offset 6, causing a pipeline stall).
    if (beam_mapping_patches_section_header(section)) {
        const auto beam_id = beam_id_for_port(section.beam_mapping, ap_idx);

        switch (section_type) {
        case ORAN_CMSG_SECTION_TYPE_1: {
            // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
            oran_cmsg_sect1 patched = section.sect_1;
            patched.beamId = beam_id;
            // NOLINTEND(cppcoreguidelines-pro-type-union-access)
            std::memcpy(dest, &patched, section_size);
            return;
        }
        case ORAN_CMSG_SECTION_TYPE_3: {
            // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
            oran_cmsg_sect3 patched = section.sect_3;
            patched.beamId = beam_id;
            // NOLINTEND(cppcoreguidelines-pro-type-union-access)
            std::memcpy(dest, &patched, section_size);
            return;
        }
        default:
            NVLOGW_FMT(
                    log_tag::CPLANE,
                    "Unsupported section type {} for beamId patching",
                    section_type);
            break;
        }
    }

    std::memcpy(dest, &section, section_size);
}

/**
 * Creates new packet when section doesn't fit in current packet
 *
 * @tparam BufferSpanType Type of buffer span
 * @param[in] info C-Plane message info
 * @param[in,out] flow Flow for sequence ID management
 * @param[in] buffers Buffer span
 * @param[in] section_num Current section number
 * @param[in] metadata Section metadata
 * @param[in] mtu Maximum transmission unit
 * @param[in] is_uplink Direction flag
 * @param[in,out] state Packet building state
 */
template <typename BufferSpanType>
[[nodiscard]] std::error_code start_new_packet_for_section(
        const OranCPlaneMsgInfo &info,
        OranFlow &flow,
        BufferSpanType buffers,
        const std::uint8_t section_num,
        const SectionMetadata &metadata,
        const bool is_uplink,
        PacketBuildState<typename BufferSpanType::element_type> &state) {
    const std::uint16_t data_len = metadata.mtu - state.pkt_remaining_capacity;
    finalize_packet(
            *state.current_buffer,
            flow,
            state.common_hdr_ptr,
            data_len,
            state.chain_bytes,
            section_num - state.sections_generated,
            is_uplink);
    state.sections_generated = section_num;
    state.chain_bytes = 0;

    if (state.packet_num >= buffers.size()) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Insufficient buffers for fragmentation: need packet "
                "{} but only {} buffers provided",
                state.packet_num,
                buffers.size());
        return make_error_code(OranErrc::InsufficientBuffers);
    }

    state.current_buffer = &buffers[state.packet_num++];
    state.common_hdr_ptr =
            initialize_new_packet(*state.current_buffer, flow, info, metadata.common_hdr_size);

    state.section_ptr = offset_within_buffer<std::uint8_t>(
            state.common_hdr_ptr,
            metadata.common_hdr_size + metadata.section_size,
            metadata.common_hdr_size);

    state.total_section_info_size = 0;
    state.pkt_remaining_capacity = metadata.pkt_section_info_room;
    return {};
}

/**
 * Copies ext5 extension directly from flat wire-ready fields on the section.
 * Handles packet fragmentation if the extension doesn't fit in the current packet.
 */
template <typename BufferSpanType>
[[nodiscard]] std::error_code process_ext5_direct(
        const OranCPlaneMsgInfo &info,
        OranFlow &flow,
        BufferSpanType buffers,
        const std::uint8_t section_num,
        const OranCPlaneSectionInfo &section_info,
        const SectionMetadata &metadata,
        const bool is_uplink,
        const std::size_t ext5_total_size,
        PacketBuildState<typename BufferSpanType::element_type> &state,
        const std::uint8_t ap_idx) {
    if (state.total_section_info_size + ext5_total_size > metadata.pkt_section_info_room) {
        const std::uint16_t data_len = metadata.mtu - state.pkt_remaining_capacity;
        finalize_packet(
                *state.current_buffer,
                flow,
                state.common_hdr_ptr,
                data_len,
                state.chain_bytes,
                static_cast<std::uint8_t>(section_num + 1 - state.sections_generated),
                is_uplink);
        state.sections_generated = section_num;
        state.chain_bytes = 0;

        if (state.packet_num >= buffers.size()) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "Insufficient buffers for ext5 fragmentation: need packet "
                    "{} but only {} buffers provided",
                    state.packet_num,
                    buffers.size());
            return make_error_code(OranErrc::InsufficientBuffers);
        }

        state.current_buffer = &buffers[state.packet_num++];
        state.common_hdr_ptr =
                initialize_new_packet(*state.current_buffer, flow, info, metadata.common_hdr_size);
        state.section_ptr = offset_within_buffer<std::uint8_t>(
                state.common_hdr_ptr,
                metadata.common_hdr_size + metadata.section_size,
                metadata.common_hdr_size);
        state.total_section_info_size = 0;
        state.pkt_remaining_capacity = metadata.pkt_section_info_room;
        copy_section_to_buffer(
                state.section_ptr,
                metadata.section_type,
                section_info,
                metadata.section_size,
                ap_idx);
        state.current_ptr = offset_within_buffer<std::uint8_t>(
                state.section_ptr, state.pkt_remaining_capacity, metadata.section_size);
        state.total_section_info_size += metadata.section_size;
        state.pkt_remaining_capacity -= metadata.section_size;
        state.current_ext5_len = 0;
    }

    auto ext_span = make_buffer_span(state.current_ptr, state.pkt_remaining_capacity);
    append_modcomp_ext(section_info, ext_span);
    state.current_ptr = assume_cast<std::uint8_t>(ext_span.data());
    state.total_section_info_size += static_cast<std::uint16_t>(ext5_total_size);
    state.pkt_remaining_capacity -= static_cast<std::uint16_t>(ext5_total_size);
    state.current_ext5_len = static_cast<std::uint16_t>(ext5_total_size);
    return {};
}

/// Calculate sizes for Extension 11 processing from BfwExt11Wire + section.
[[nodiscard]] Ext11SizeInfo
calculate_ext11_sizes(const BfwExt11Wire &wire, const OranCPlaneSectionInfo &section) {
    const auto sizes = ext11_wire_sizes(wire);

    const auto total_ext_size = modcomp_ext_size(section) + sizes.ext11_hdr_size +
                                static_cast<std::size_t>(sizes.bundle_size * wire.num_bundles);

    return {sizes.ext11_hdr_size,
            sizes.bundle_hdr_size,
            wire.bfw_iq_size,
            sizes.bundle_size,
            total_ext_size,
            sizes.disable_bfws};
}

/**
 * Validates that MTU is sufficient for Extension 11 processing.
 *
 * A fresh packet must hold `section + ext5 (if any) + effective ext11 header
 * + ONE effective bundle`. Per-bundle / per-fragment emission splits the rest
 * across packets. `size_info` is already the effective layout for the AP
 * being serialized (per-port `disableBFWs` patched on stack), so the
 * validator uses it directly instead of recomputing from the shared section
 * wire — otherwise a tight MTU that a disabled-BFW AP can legally emit gets
 * rejected by a BFW-enabled-layout minimum.
 */
[[nodiscard]] std::error_code validate_ext11_mtu_sufficiency(
        const Ext11SizeInfo &size_info,
        const SectionMetadata &metadata,
        const OranCPlaneSectionInfo &section) {
    NVLOGD_FMT(
            log_tag::CPLANE,
            "EXT11 SIZE CALC: MTU={}, pkt_section_info_room={}, "
            "section_size={}, "
            "ext11_hdr_size={}, bundle_size={}, "
            "total_ext_size={}, "
            "total_needed={}, disableBFWs={}",
            metadata.mtu,
            metadata.pkt_section_info_room,
            metadata.section_size,
            size_info.ext11_hdr_size,
            size_info.bundle_size,
            size_info.total_ext_size,
            metadata.section_size + size_info.total_ext_size,
            size_info.disable_bfws);

    const auto ext5_size = modcomp_ext_size(section);
    const auto single_block = size_info.ext11_hdr_size + size_info.bundle_size;
    const auto pad =
            oran_cmsg_se11_disableBFWs_0_padding_bytes(static_cast<std::uint32_t>(single_block));
    const auto min_needed = metadata.section_size + ext5_size + single_block + pad;
    if (metadata.pkt_section_info_room < min_needed) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "MTU {} is too small to hold a section with a single "
                "extType 11 bundle, please increase it!",
                metadata.mtu);
        return make_error_code(OranErrc::MtuTooSmallForExt11);
    }
    return {};
}

/// Copy wire-ready ext11 header bytes into the packet buffer.
/// Writes HEADER_SIZE bytes (or HEADER_SIZE-1 when disableBFWs=1, skipping bfwCompHdr).
template <typename BufferType>
[[nodiscard]] std::error_code initialize_ext11_headers_in_packet(
        const BfwExt11Wire &wire,
        const Ext11SizeInfo &size_info,
        PacketBuildState<BufferType> &state) {
    state.total_section_info_size += static_cast<std::uint16_t>(size_info.ext11_hdr_size);
    state.pkt_remaining_capacity -= static_cast<std::uint16_t>(size_info.ext11_hdr_size);
    state.current_ext11_len = static_cast<std::uint16_t>(size_info.ext11_hdr_size);

    auto buffer_span = make_buffer_span(
            state.current_ptr, state.pkt_remaining_capacity + size_info.ext11_hdr_size);

    // Wire bytes: byte 0 = ext common header, bytes 1-2 = extLen, bytes 3-4 = flags+numBundPrb,
    // byte 5 = bfwCompHdr (present only when disableBFWs=0).
    const auto hdr_bytes = size_info.ext11_hdr_size;
    std::memcpy(buffer_span.data(), wire.header.data(), hdr_bytes);

    // Save pointer to the oran_cmsg_sect_ext_type_11 portion (bytes 1-4 of wire).
    // Serializer patches extLen here at end-of-fragment. The SDK struct layout is
    // [extLen(2)][flags(1)][numBundPrb(1)] = 4 bytes, starting after the ext common header.
    state.current_ext11_ptr =
            assume_cast<oran_cmsg_sect_ext_type_11>(buffer_span.data() + sizeof(oran_cmsg_ext_hdr));

    buffer_span = buffer_span.subspan(hdr_bytes);
    state.current_ptr = assume_cast<std::uint8_t>(buffer_span.data());
    return {};
}

/// Finalize an ext11 fragment: write padding, patch extLen, update section's startPrbc/numPrbc.
template <typename BufferType>
[[nodiscard]] std::error_code finalize_ext11_section(
        const Ext11PrbSpan &span,
        const std::uint16_t bundles_included,
        const std::uint16_t curr_start_prbc,
        PacketBuildState<BufferType> &state) {
    patch_sect1_prbc(
            std::span{state.section_ptr, SECT1_PRBC_PATCH_BYTES},
            curr_start_prbc,
            ext11_fragment_numprbc(span, curr_start_prbc, bundles_included));

    const auto padding = oran_cmsg_se11_disableBFWs_0_padding_bytes(state.current_ext11_len);
    memset(state.current_ptr, 0, padding);
    state.total_section_info_size += static_cast<std::uint16_t>(padding);
    state.pkt_remaining_capacity -= static_cast<std::uint16_t>(padding);
    state.current_ext11_len += static_cast<std::uint16_t>(padding);

    static constexpr auto MASK = std::numeric_limits<std::uint16_t>::max();
    state.current_ext11_ptr->extLen = cpu_to_be_16(static_cast<std::uint16_t>(
            (static_cast<std::uint32_t>(state.current_ext11_len) >> 2U) & MASK));
    return {};
}

/// Static BFW bundle: [beamId(2)] [IQ(N)]. Reads from PerPortBfwInfo.
[[nodiscard]] std::error_code copy_static_bfw_bundle(
        const PerPortBfwInfo &port_info, std::uint16_t beam_id, std::span<std::byte> &buffer_span) {
    if (port_info.disable_bfws) {
        return make_error_code(OranErrc::InvalidParameter);
    }
    static constexpr auto BUNDLE_HDR_SIZE =
            sizeof(oran_cmsg_sect_ext_type_11_disableBFWs_0_bundle_uncompressed);
    auto *bundle_ptr = assume_cast<oran_cmsg_sect_ext_type_11_disableBFWs_0_bundle_uncompressed>(
            buffer_span.data());
    std::memset(bundle_ptr, 0, BUNDLE_HDR_SIZE);
    bundle_ptr->beamId = beam_id;
    buffer_span = buffer_span.subspan(BUNDLE_HDR_SIZE);

    const std::uint8_t *iq_data = port_info.bfw_iq;
    std::size_t iq_size = port_info.bfw_iq_size;
    if (port_info.static_bfw_store != nullptr) {
        const auto iq_result =
                port_info.static_bfw_store->get_weights(port_info.static_bfw_cell_index, beam_id);
        if (!iq_result) {
            return iq_result.error();
        }
        if (iq_result->empty()) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "Static BFW: bundle beam ID {} missing from DBT",
                    beam_id);
            return make_error_code(OranErrc::BfwBeamIdOutOfRange);
        }
        iq_data = iq_result->data();
        iq_size = iq_result->size();
    }

    if (iq_data == nullptr || iq_size == 0) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Static BFW: beam {} IQ pointer/size not set",
                beam_id);
        return make_error_code(OranErrc::Ext11BundleBfwIqNotInitialized);
    }
    if (iq_size != port_info.bfw_iq_size) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Static BFW: beam {} IQ size {} != section IQ size {}",
                beam_id,
                iq_size,
                port_info.bfw_iq_size);
        return make_error_code(OranErrc::InvalidParameter);
    }
    std::memcpy(buffer_span.data(), iq_data, iq_size);
    buffer_span = buffer_span.subspan(iq_size);
    return {};
}

/// disableBFWs=1 bundle: [beamId(2)] only.
[[nodiscard]] std::error_code copy_disabled_bfw_bundle(
        const BfwExt11Wire &wire,
        const PerPortBfwInfo &port_info,
        std::uint16_t bundle_idx,
        std::span<std::byte> &buffer_span) {
    static constexpr auto BUNDLE_SIZE = sizeof(oran_cmsg_sect_ext_type_11_disableBFWs_1_bundle);
    auto *bundle_ptr =
            assume_cast<oran_cmsg_sect_ext_type_11_disableBFWs_1_bundle>(buffer_span.data());
    std::memset(bundle_ptr, 0, BUNDLE_SIZE);
    const auto num_bund_prb =
            static_cast<std::uint16_t>(wire.header.at(BfwExt11Wire::NUM_BUND_PRB_BYTE));
    const auto prg_off =
            repeats_one_wide_dynamic_prg(wire)
                    ? ext11_bundle_prg_offset(bundle_idx, num_bund_prb, wire.static_bfw_prg_size)
                    : bundle_idx;
    bundle_ptr->beamId = static_cast<std::uint16_t>(port_info.bundle_beam_id + prg_off);
    buffer_span = buffer_span.subspan(BUNDLE_SIZE);
    return {};
}

// NOLINTBEGIN(bugprone-easily-swappable-parameters) internal helper; parameter order is fixed by
// the caller contract
void copy_disabled_bfw_bundle_run_raw(
        std::span<std::uint8_t> dst,
        const std::uint16_t base_beam_id,
        const std::uint16_t num_bundles,
        const std::uint16_t num_bund_prb,
        const std::uint16_t prg_size,
        const bool repeat_one_prg) {
    static constexpr auto BUNDLE_SIZE = sizeof(oran_cmsg_sect_ext_type_11_disableBFWs_1_bundle);
    static constexpr std::uint16_t BEAM_ID_MASK = 0x7FFFU;
    static constexpr std::uint16_t LOW_BYTE_MASK = 0x00FFU;
    static constexpr unsigned HIGH_BYTE_SHIFT = 8U;
    static_assert(BUNDLE_SIZE == 2);

    for (std::uint16_t bundle_idx = 0; bundle_idx < num_bundles; ++bundle_idx) {
        const auto prg_off = repeat_one_prg
                                     ? ext11_bundle_prg_offset(bundle_idx, num_bund_prb, prg_size)
                                     : bundle_idx;
        const auto beam_id = static_cast<std::uint16_t>(
                (static_cast<std::uint32_t>(base_beam_id) + prg_off) & BEAM_ID_MASK);
        auto bundle = dst.subspan(static_cast<std::size_t>(bundle_idx) * BUNDLE_SIZE, BUNDLE_SIZE);
        bundle[0] = static_cast<std::uint8_t>(beam_id >> HIGH_BYTE_SHIFT);
        bundle[1] = static_cast<std::uint8_t>(beam_id & LOW_BYTE_MASK);
    }
}
// NOLINTEND(bugprone-easily-swappable-parameters)

template <typename BufferType>
[[nodiscard]] tl::expected<bool, std::error_code> emit_disabled_bfw_no_fragment(
        const PerPortBfwInfo &port_info,
        const std::uint16_t num_bundles,
        const Ext11SizeInfo &size_info,
        const SectionMetadata &metadata,
        const BfwExt11Wire &wire,
        PacketBuildState<BufferType> &state) {
    if (!size_info.disable_bfws) {
        return false;
    }
    static constexpr auto DISABLED_BUNDLE_SIZE =
            sizeof(oran_cmsg_sect_ext_type_11_disableBFWs_1_bundle);
    if (size_info.bundle_size != DISABLED_BUNDLE_SIZE) {
        return false;
    }

    const auto bundle_bytes = static_cast<std::uint32_t>(size_info.bundle_size) * num_bundles;
    const auto final_ext11_len = static_cast<std::uint32_t>(state.current_ext11_len) + bundle_bytes;
    const auto final_padding = oran_cmsg_se11_disableBFWs_0_padding_bytes(final_ext11_len);
    if (static_cast<std::uint32_t>(state.total_section_info_size) + bundle_bytes + final_padding >
        metadata.pkt_section_info_room) {
        return false;
    }

    copy_disabled_bfw_bundle_run_raw(
            std::span{state.current_ptr, static_cast<std::size_t>(bundle_bytes)},
            port_info.bundle_beam_id,
            num_bundles,
            static_cast<std::uint16_t>(wire.header.at(BfwExt11Wire::NUM_BUND_PRB_BYTE)),
            wire.static_bfw_prg_size,
            repeats_one_wide_dynamic_prg(wire));
    state.current_ptr = offset_within_buffer<std::uint8_t>(
            state.current_ptr, state.pkt_remaining_capacity, bundle_bytes);
    state.total_section_info_size =
            static_cast<std::uint16_t>(state.total_section_info_size + bundle_bytes);
    state.pkt_remaining_capacity =
            static_cast<std::uint16_t>(state.pkt_remaining_capacity - bundle_bytes);
    state.current_ext11_len = static_cast<std::uint16_t>(final_ext11_len);
    return true;
}

constexpr auto DYNAMIC_BFW_BUNDLE_HDR_SIZE =
        sizeof(oran_cmsg_sect_ext_type_11_disableBFWs_0_bfp_compressed_bundle_hdr);
static_assert(DYNAMIC_BFW_BUNDLE_HDR_SIZE == 3);

void write_dynamic_bfw_bundle_header(
        std::span<std::uint8_t> dst,
        const std::uint8_t exponent,
        const std::uint16_t beam_id) noexcept {
    static constexpr std::uint8_t EXPONENT_MASK = 0x0FU;
    static constexpr std::uint16_t BEAM_ID_MASK = 0x7FFFU;
    static constexpr std::uint16_t LOW_BYTE_MASK = 0x00FFU;
    static constexpr unsigned HIGH_BYTE_SHIFT = 8U;

    const auto wire_beam_id = static_cast<std::uint16_t>(beam_id & BEAM_ID_MASK);
    dst[0] = static_cast<std::uint8_t>(exponent & EXPONENT_MASK);
    dst[1] = static_cast<std::uint8_t>(wire_beam_id >> HIGH_BYTE_SHIFT);
    dst[2] = static_cast<std::uint8_t>(wire_beam_id & LOW_BYTE_MASK);
}

void copy_dynamic_bfw_bundle_from_raw(
        std::span<std::uint8_t> dst,
        std::span<const std::uint8_t> src,
        const std::uint16_t bfw_iq_size,
        const std::uint16_t beam_id) {
    write_dynamic_bfw_bundle_header(dst, src.front(), beam_id);
    std::memcpy(
            dst.subspan(DYNAMIC_BFW_BUNDLE_HDR_SIZE).data(), src.subspan(1).data(), bfw_iq_size);
}

[[nodiscard]] std::uint16_t inline_fragment_bundles_for_current_packet(
        const std::uint16_t current_ext11_len,
        const std::uint16_t bundle_size,
        const std::uint16_t total_section_info_size,
        const std::uint16_t pkt_section_info_room,
        const std::uint16_t remaining_bundles) {
    if (bundle_size == 0 || remaining_bundles == 0 ||
        total_section_info_size >= pkt_section_info_room) {
        return 0;
    }

    const auto room = static_cast<std::uint32_t>(pkt_section_info_room - total_section_info_size);
    auto n = std::min<std::uint32_t>(remaining_bundles, room / bundle_size);
    while (n > 0) {
        const auto post_add_ext_len = static_cast<std::uint32_t>(current_ext11_len) +
                                      (static_cast<std::uint32_t>(bundle_size) * n);
        const auto padding = oran_cmsg_se11_disableBFWs_0_padding_bytes(post_add_ext_len);
        if ((static_cast<std::uint32_t>(bundle_size) * n) + padding <= room) {
            break;
        }
        --n;
    }
    return static_cast<std::uint16_t>(n);
}

/// Fragment identity for chain_dynamic_bfw_fragment (groups easily-swappable uint16_t params).
struct Ext11ChainFragment final {
    std::uint16_t start_bundle{};       //!< First bundle index in this fragment
    std::uint16_t num_bundles{};        //!< Number of bundles in this fragment
    std::uint16_t section_start_prbc{}; //!< Absolute PRB start of the fragment
};

/// Dynamic BFP bundle: [bfwCompParam(1)] [beamId(2)] [IQ(N)]. Reads from DynamicBfwSource.
/// Inline buffer stride = bfw_iq_size + 1 (exponent + IQ).
[[nodiscard]] std::error_code copy_dynamic_bfw_bundle(
        const BfwExt11Wire &wire,
        const PerPortBfwInfo &port_info,
        const std::uint16_t source_index,
        std::uint16_t bundle_idx,
        std::uint16_t section_start_prbc,
        std::span<const DynamicBfwSource> dynamic_bfw,
        std::span<std::byte> &buffer_span) {
    if (source_index >= dynamic_bfw.size()) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Dynamic BFW: bfw_source_index {} out of range (sources={})",
                source_index,
                dynamic_bfw.size());
        return make_error_code(OranErrc::InvalidParameter);
    }
    const auto &source = dynamic_bfw[source_index];

    const auto prg_offset_in_buffer = dynamic_bfw_source_prg_offset(source, section_start_prbc);
    if (!prg_offset_in_buffer) {
        return prg_offset_in_buffer.error();
    }

    const auto stride = source.inline_stride();
    const auto layer_offset =
            static_cast<std::size_t>(port_info.layer_index) * source.num_prgs * stride;

    const auto num_bund_prb =
            static_cast<std::uint16_t>(wire.header.at(BfwExt11Wire::NUM_BUND_PRB_BYTE));
    // One PRG wider than numBundPrb is tiled, so every tile reads PRG 0.
    // Any other section keeps bundle i on PRG i. floor(bundle*255/256) would
    // send PRG 0 again for the PRBs that belong to PRG 1.
    const auto prg_off =
            repeats_one_wide_dynamic_prg(wire)
                    ? ext11_bundle_prg_offset(bundle_idx, num_bund_prb, source.prg_size)
                    : bundle_idx;
    const auto prg_index = static_cast<std::size_t>(*prg_offset_in_buffer + prg_off);

    if (prg_index >= source.num_prgs) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "prg_index ({}) >= source.num_prgs ({})",
                prg_index,
                source.num_prgs);
        return make_error_code(OranErrc::InvalidParameter);
    }
    if (source.host_bfws == nullptr) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Dynamic BFW inline path: host_bfws is null");
        return make_error_code(OranErrc::Ext11BfwIqNotInitialized);
    }

    const auto bundle_offset = layer_offset + (prg_index * stride);
    // Span view of the source buffer covering at least this bundle's bytes.
    const auto source_span =
            std::span{source.host_bfws, bundle_offset + stride}.subspan(bundle_offset, stride);

    static constexpr auto BUNDLE_HDR_SIZE =
            sizeof(oran_cmsg_sect_ext_type_11_disableBFWs_0_bfp_compressed_bundle_hdr);
    auto *bundle_ptr =
            assume_cast<oran_cmsg_sect_ext_type_11_disableBFWs_0_bfp_compressed_bundle_hdr>(
                    buffer_span.data());
    std::memset(bundle_ptr, 0, BUNDLE_HDR_SIZE);

    bundle_ptr->bfwCompParam.exponent = source_span.front();
    bundle_ptr->bfwCompParam.reserved = 0;
    bundle_ptr->beamId = static_cast<std::uint16_t>(port_info.bundle_beam_id + prg_off);

    buffer_span = buffer_span.subspan(BUNDLE_HDR_SIZE);
    std::memcpy(buffer_span.data(), source_span.subspan(1).data(), wire.bfw_iq_size);
    buffer_span = buffer_span.subspan(wire.bfw_iq_size);
    return {};
}

/// 3-way per-port dispatch. Chaining is handled at the fragment level, NOT here.
[[nodiscard]] std::error_code copy_ext11_bundle(
        const OranCPlaneSectionInfo &section,
        const BfwExt11Wire &wire,
        std::uint8_t ap_idx,
        std::uint16_t bundle_idx,
        std::uint16_t section_start_prbc,
        std::span<const DynamicBfwSource> dynamic_bfw,
        std::span<std::byte> &buffer_span) {
    const auto &port_info = section.bfw_port_info.at(ap_idx);
    if (wire.static_bfw) {
        // Beam ID tracks the source PRG: a PRG wider than numBundPrb (>255) is tiled by
        // several bundles that share its beam ID (and DBT weights), instead of
        // incrementing per bundle. Reduces to bundle_beam_id+bundle_idx when prg==numBundPrb.
        const auto num_bund_prb = wire.header[BfwExt11Wire::NUM_BUND_PRB_BYTE];
        const auto prg_off =
                ext11_bundle_prg_offset(bundle_idx, num_bund_prb, wire.static_bfw_prg_size);
        const auto beam_id = static_cast<std::uint16_t>(port_info.bundle_beam_id + prg_off);
        return copy_static_bfw_bundle(port_info, beam_id, buffer_span);
    }
    if (port_info.disable_bfws) {
        return copy_disabled_bfw_bundle(wire, port_info, bundle_idx, buffer_span);
    }
    const auto source_index = dynamic_source_index_for_section_port(section, ap_idx);
    if (!source_index) {
        return source_index.error();
    }
    return copy_dynamic_bfw_bundle(
            wire,
            port_info,
            *source_index,
            bundle_idx,
            section_start_prbc,
            dynamic_bfw,
            buffer_span);
}

/// Logical PRB span of one ext11 bundle, i.e. how far the section advances per
/// bundle. Bundles tile at the capped `numBundPrb`. A dynamic PRG no wider
/// than that cap still spans the whole PRG; a wider PRG is several bundles
/// of `numBundPrb` PRBs that share one beam ID.
[[nodiscard]] std::uint16_t ext11_prbs_per_bundle(
        const OranCPlaneSectionInfo &section,
        const BfwExt11Wire &wire,
        const std::uint8_t ap_idx,
        std::span<const DynamicBfwSource> dynamic_bfw) {
    const std::uint16_t wire_num_bund_prb = wire.header.at(BfwExt11Wire::NUM_BUND_PRB_BYTE);
    if (wire.static_bfw) {
        return wire_num_bund_prb;
    }
    const auto source_index = dynamic_source_index_for_section_port(section, ap_idx);
    if (!source_index || *source_index >= dynamic_bfw.size()) {
        return wire_num_bund_prb;
    }
    const auto prg_size = dynamic_bfw[*source_index].prg_size;
    if (prg_size == 0 || (wire_num_bund_prb != 0 && prg_size > wire_num_bund_prb)) {
        return wire_num_bund_prb;
    }
    return prg_size;
}

/// Chain all bundles for a fragment in one call (DL dynamic BFW + chaining).
/// Mirrors the SDK's fragment-level chaining path. Chaining buffer stride is
/// bfw_iq_size + 3 (exponent + beamId + IQ).
template <CPlaneBuffer BufferType>
[[nodiscard]] std::error_code chain_dynamic_bfw_fragment(
        const PerPortBfwInfo &port_info,
        const std::uint16_t source_index,
        const Ext11ChainFragment &fragment,
        std::span<const DynamicBfwSource> dynamic_bfw,
        std::size_t padding,
        BufferType &packet_buffer) {
    if (source_index >= dynamic_bfw.size()) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Dynamic BFW chain: bfw_source_index {} out of range (sources={})",
                source_index,
                dynamic_bfw.size());
        return make_error_code(OranErrc::InvalidParameter);
    }
    const auto &source = dynamic_bfw[source_index];

    // Mirror copy_dynamic_bfw_bundle: floor-offset when a mux or MTU split
    // starts inside a PRG.
    const auto prg_offset = dynamic_bfw_source_prg_offset(source, fragment.section_start_prbc);
    if (!prg_offset) {
        return prg_offset.error();
    }
    const auto source_prg_offset = static_cast<std::size_t>(*prg_offset);
    if (source_prg_offset + fragment.start_bundle + fragment.num_bundles > source.num_prgs) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Chained fragment range (prg_offset={} + start_bundle={} + num_bundles={}) "
                "exceeds source.num_prgs ({})",
                source_prg_offset,
                fragment.start_bundle,
                fragment.num_bundles,
                source.num_prgs);
        return make_error_code(OranErrc::InvalidParameter);
    }

    const auto stride = source.chaining_stride();
    const auto layer_offset =
            static_cast<std::size_t>(port_info.layer_index) * source.num_prgs * stride;

    const auto first_bundle_offset =
            layer_offset + ((source_prg_offset + fragment.start_bundle) * stride);
    const auto chain_len = stride * fragment.num_bundles;

    const bool use_device_bfws = source.device_bfws != nullptr;
    const auto *source_base = use_device_bfws ? source.device_bfws : source.host_bfws;
    const auto source_iova = use_device_bfws ? source.device_bfws_iova : source.host_bfws_iova;
    if (source_base == nullptr) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Dynamic BFW chaining: both device and host buffers null");
        return make_error_code(OranErrc::Ext11BfwIqNotInitialized);
    }
    // Span-based view: [first_bundle_offset, first_bundle_offset + chain_len).
    const auto chain_span = std::span{source_base, first_bundle_offset + chain_len}.subspan(
            first_bundle_offset, chain_len);
    const auto attach_ec =
            source_iova != 0 ? packet_buffer.attach_external_iova(
                                       chain_span.data(),
                                       chain_span.size(),
                                       source_iova + first_bundle_offset)
                             : packet_buffer.attach_external(chain_span.data(), chain_span.size());
    if (attach_ec) {
        return attach_ec;
    }

    if (padding > 0) {
        if (const auto ec = packet_buffer.attach_padding(padding)) {
            return ec;
        }
    }
    return {};
}

/// Start a new packet for an ext11 continuation fragment.
/// Re-emits the section header, ext5 (if chained), and ext11 wire header.
template <typename BufferSpanType>
[[nodiscard]] std::error_code start_new_ext11_packet(
        const OranCPlaneMsgInfo &info,
        std::span<const OranCPlaneSectionInfo> sections,
        const OranFlow &flow,
        BufferSpanType buffers,
        const std::uint8_t section_num,
        const SectionMetadata &metadata,
        const std::size_t ext11_hdr_size,
        const BfwExt11Wire &wire,
        PacketBuildState<typename BufferSpanType::element_type> &state,
        const std::uint8_t ap_idx) {
    if (state.packet_num >= buffers.size()) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Insufficient buffers for ext11 fragmentation: need packet "
                "{} but only {} buffers provided",
                state.packet_num,
                buffers.size());
        return make_error_code(OranErrc::InsufficientBuffers);
    }
    state.current_buffer = &buffers[state.packet_num++];
    state.common_hdr_ptr =
            initialize_new_packet(*state.current_buffer, flow, info, metadata.common_hdr_size);

    state.section_ptr = offset_within_buffer<std::uint8_t>(
            state.common_hdr_ptr,
            metadata.common_hdr_size + metadata.section_size,
            metadata.common_hdr_size);

    const auto &section_info = sections[section_num];
    copy_section_to_buffer(
            state.section_ptr, metadata.section_type, section_info, metadata.section_size, ap_idx);

    const std::size_t remaining_capacity = metadata.pkt_section_info_room;
    auto buffer_span = make_buffer_span(state.section_ptr, remaining_capacity);
    buffer_span = buffer_span.subspan(metadata.section_size);

    if (has_modcomp_ext(section_info)) {
        append_modcomp_ext(section_info, buffer_span);
        state.current_ext5_len = static_cast<std::uint16_t>(modcomp_ext_size(section_info));
    } else {
        state.current_ext5_len = 0;
    }

    // Copy ext11 wire header bytes (already in network byte order).
    std::memcpy(buffer_span.data(), wire.header.data(), ext11_hdr_size);
    state.current_ext11_ptr =
            assume_cast<oran_cmsg_sect_ext_type_11>(buffer_span.data() + sizeof(oran_cmsg_ext_hdr));
    buffer_span = buffer_span.subspan(ext11_hdr_size);

    state.current_ptr = assume_cast<std::uint8_t>(buffer_span.data());
    state.current_ext11_len = static_cast<std::uint16_t>(ext11_hdr_size);
    return {};
}

/// Patch a stack copy of the wire header for per-port disableBFWs=1.
/// Sets the flags byte and re-packs extLen for the smaller bundle layout.
[[nodiscard]] BfwExt11Wire patch_wire_for_port_disable_bfws(const BfwExt11Wire &wire) {
    BfwExt11Wire patched = wire;

    // The SDK struct oran_cmsg_sect_ext_type_11 layout is
    // [extLen(2)][flags(1)][numBundPrb(1)]. The flags byte sits at struct offset 2
    // and corresponds to header[3] (after the 1-byte ext common header).
    static constexpr std::size_t FLAGS_OFFSET_IN_STRUCT = 2;
    static constexpr std::size_t FLAGS_BYTE_IN_HEADER = 3;
    std::array<std::uint8_t, sizeof(oran_cmsg_sect_ext_type_11)> ext_bytes{};
    oran_cmsg_sect_ext_type_11 ext_hdr{};
    ext_bytes.at(FLAGS_OFFSET_IN_STRUCT) = patched.header.at(FLAGS_BYTE_IN_HEADER);
    std::memcpy(&ext_hdr, ext_bytes.data(), sizeof(ext_hdr));
    ext_hdr.disableBFWs = 1;
    std::memcpy(ext_bytes.data(), &ext_hdr, sizeof(ext_hdr));
    patched.header.at(FLAGS_BYTE_IN_HEADER) = ext_bytes.at(FLAGS_OFFSET_IN_STRUCT);

    static constexpr auto DISABLED_HDR_SIZE =
            static_cast<std::uint16_t>(BfwExt11Wire::HEADER_SIZE - 1);
    static constexpr std::uint16_t DISABLED_BUNDLE_SIZE = 2; // beamId only
    const auto raw_len = static_cast<std::uint16_t>(
            DISABLED_HDR_SIZE + (DISABLED_BUNDLE_SIZE * wire.num_bundles));
    const auto padding = oran_cmsg_se11_disableBFWs_0_padding_bytes(raw_len);
    const auto ext_len_words = static_cast<std::uint16_t>((raw_len + padding) >> 2U);
    static constexpr unsigned BE16_HIGH_BYTE_SHIFT = 8U;
    static constexpr std::uint16_t BE16_LOW_BYTE_MASK = 0xFFU;
    patched.header.at(1) = static_cast<std::uint8_t>(ext_len_words >> BE16_HIGH_BYTE_SHIFT);
    patched.header.at(2) = static_cast<std::uint8_t>(ext_len_words & BE16_LOW_BYTE_MASK);

    return patched;
}

/// Emit ext5 (flat fields) + ext11 wire header into the current packet.
template <typename BufferType>
[[nodiscard]] std::error_code emit_ext5_then_ext11_header(
        const OranCPlaneSectionInfo &section,
        const BfwExt11Wire &wire,
        const Ext11SizeInfo &size_info,
        PacketBuildState<BufferType> &state) {
    auto buffer_span = make_buffer_span(state.current_ptr, state.pkt_remaining_capacity);

    if (has_modcomp_ext(section)) {
        append_modcomp_ext(section, buffer_span);
        state.current_ptr = assume_cast<std::uint8_t>(buffer_span.data());
        const auto ext5_size = static_cast<std::uint16_t>(modcomp_ext_size(section));
        state.current_ext5_len = ext5_size;
        state.total_section_info_size += ext5_size;
        state.pkt_remaining_capacity -= ext5_size;
    }

    return initialize_ext11_headers_in_packet(wire, size_info, state);
}

/// Handle per-bundle fragmentation: seal current fragment, start new packet, re-emit headers.
template <typename BufferSpanType>
[[nodiscard]] std::error_code fragment_ext11_for_bundle(
        const OranCPlaneMsgInfo &info,
        std::span<const OranCPlaneSectionInfo> sections,
        OranFlow &flow,
        BufferSpanType buffers,
        const std::uint8_t section_num,
        const OranCPlaneSectionInfo &section,
        const SectionMetadata &metadata,
        const Ext11SizeInfo &size_info,
        const BfwExt11Wire &effective_wire,
        const bool is_uplink,
        const std::uint16_t padding,
        const std::uint16_t bundles_included,
        const Ext11PrbSpan &span,
        std::uint16_t &curr_start_prbc,
        PacketBuildState<typename BufferSpanType::element_type> &state,
        const std::uint8_t ap_idx) {
    std::memset(state.current_ptr, 0, padding);
    // extLen counts this 4-byte alignment pad. The sealed length is
    // mtu - pkt_remaining_capacity, so the pad has to come out of that budget
    // or the packet ends short of the length SE11 advertises.
    state.pkt_remaining_capacity -= static_cast<std::uint16_t>(padding);
    const auto ext_len_bytes = static_cast<std::uint32_t>(state.current_ext11_len) +
                               static_cast<std::uint32_t>(padding);
    state.current_ext11_ptr->extLen = cpu_to_be_16(static_cast<std::uint16_t>(ext_len_bytes >> 2U));

    patch_sect1_prbc(
            std::span{state.section_ptr, SECT1_PRBC_PATCH_BYTES},
            curr_start_prbc,
            ext11_fragment_numprbc(span, curr_start_prbc, bundles_included));
    curr_start_prbc = static_cast<std::uint16_t>(
            curr_start_prbc + ext11_fragment_prbs(span, curr_start_prbc, bundles_included));

    const std::uint16_t data_len = metadata.mtu - state.pkt_remaining_capacity;
    finalize_packet(
            *state.current_buffer,
            flow,
            state.common_hdr_ptr,
            data_len,
            state.chain_bytes,
            static_cast<std::uint8_t>(section_num + 1 - state.sections_generated),
            is_uplink);
    state.sections_generated = section_num;
    state.chain_bytes = 0;

    state.total_section_info_size = 0;
    state.current_ext11_len = 0;
    state.pkt_remaining_capacity = metadata.pkt_section_info_room;

    if (const auto ec = start_new_ext11_packet(
                info,
                sections,
                flow,
                buffers,
                section_num,
                metadata,
                size_info.ext11_hdr_size,
                effective_wire,
                state,
                ap_idx)) {
        return ec;
    }

    const auto ext5_size = modcomp_ext_size(section);

    state.total_section_info_size += static_cast<std::uint16_t>(
            metadata.section_size + ext5_size + size_info.ext11_hdr_size);
    state.pkt_remaining_capacity -= static_cast<std::uint16_t>(
            metadata.section_size + ext5_size + size_info.ext11_hdr_size);
    return {};
}

/// Emit a DL dynamic-BFW chained ext11 fragment: attach `num_bundles` bundles
/// starting at absolute PRB `fragment_start_prbc` plus a 4-byte-align padding
/// tail to the head mbuf as chained tails, then patch the section header's
/// startPrbc/numPrbc for this fragment and the ext11 extLen wire field.
///
/// Bundles and padding live in tail segments, so head-only accounting
/// (`data_len`, `pkt_remaining_capacity`, `current_ext11_len`) stays
/// unchanged; only `state.chain_bytes` tracks the attached payload.
///
/// `fragment_start_prbc` is the absolute PRB the fragment begins at. A single
/// wide PRG repeats source PRG 0, so that PRB selects the source. Several
/// wide PRGs use `start_bundle` from the section origin instead, because
/// PRB 255 of a 256-PRB PRG would otherwise select PRG 0 again.
template <typename BufferType>
[[nodiscard]] std::error_code emit_chained_ext11_fragment(
        const PerPortBfwInfo &port_info,
        const Ext11SizeInfo &size_info,
        const std::uint16_t fragment_start_prbc,
        const Ext11PrbSpan &span,
        const std::uint16_t num_bundles,
        const std::uint16_t start_bundle,
        const bool repeats_wide_prg,
        const std::uint16_t source_index,
        std::span<const DynamicBfwSource> dynamic_bfw,
        PacketBuildState<BufferType> &state) {
    const auto wire_num_prbc = ext11_fragment_numprbc(span, fragment_start_prbc, num_bundles);
    // A repeated single wide PRG is always source PRG 0, so the chain index
    // stays 0. Several wide PRGs are addressed by bundle index from the
    // section start: a later fragment that begins at PRB 255 is still PRG 1
    // (255/256 would select PRG 0).
    const bool index_by_bundle = !repeats_wide_prg && source_index < dynamic_bfw.size() &&
                                 span.prbs_per_bundle != 0 &&
                                 dynamic_bfw[source_index].prg_size > span.prbs_per_bundle;
    const Ext11ChainFragment fragment{
            .start_bundle = index_by_bundle ? start_bundle : std::uint16_t{0},
            .num_bundles = num_bundles,
            .section_start_prbc = index_by_bundle ? span.start_prbc : fragment_start_prbc,
    };
    // Headers are stored through the data pointer and do not advance size().
    // VecBuf appends a chained tail at size(), so publish the head length
    // first. Otherwise the tail overwrites byte 0 and the bundle beam ID,
    // which lives just after this header, reads back as zero.
    const auto *const head_begin = state.current_buffer->data();
    if (state.current_ptr != nullptr && state.current_ptr >= head_begin) {
        state.current_buffer->set_size(static_cast<std::size_t>(state.current_ptr - head_begin));
    }
    const auto chain_len = static_cast<std::uint32_t>(size_info.bundle_size) * num_bundles;
    const auto padding = oran_cmsg_se11_disableBFWs_0_padding_bytes(
            static_cast<std::uint32_t>(state.current_ext11_len) + chain_len);
    if (const auto ec = chain_dynamic_bfw_fragment(
                port_info, source_index, fragment, dynamic_bfw, padding, *state.current_buffer)) {
        return ec;
    }

    const auto consumed =
            static_cast<std::uint16_t>(chain_len) + static_cast<std::uint16_t>(padding);
    state.chain_bytes = static_cast<std::uint16_t>(state.chain_bytes + consumed);
    const auto ext11_total_len = static_cast<std::uint32_t>(state.current_ext11_len) +
                                 static_cast<std::uint32_t>(consumed);

    patch_sect1_prbc(
            std::span{state.section_ptr, SECT1_PRBC_PATCH_BYTES},
            fragment_start_prbc,
            wire_num_prbc);
    if (repeats_wide_prg) {
        // Match legacy peer.cpp: split a >255-PRB PRG into one-bundle
        // sections and set numBundPrb to each section's actual 255/18 span.
        const auto bund_prb = wire_num_prbc == 0 ? span.prbs_per_bundle : wire_num_prbc;
        state.current_ext11_ptr->numBundPrb = static_cast<std::uint8_t>(bund_prb);
    }
    static constexpr auto MASK = std::numeric_limits<std::uint16_t>::max();
    state.current_ext11_ptr->extLen =
            cpu_to_be_16(static_cast<std::uint16_t>((ext11_total_len >> 2U) & MASK));
    return {};
}

/// Chained dynamic-BFW emit path: fragments the section across MTU-sized
/// packets. Each fragment is a complete ext11 block (header + N bundles +
/// padding) attached as chained tails of its own head mbuf. The caller must
/// already have committed section + ext5 + ext11 header on the first packet
/// via `emit_ext5_then_ext11_header(...)` so `state.pkt_remaining_capacity`
/// reflects head bytes used.
template <typename BufferSpanType>
[[nodiscard]] std::error_code emit_chained_ext11_fragments_across_mtu(
        const OranCPlaneMsgInfo &info,
        std::span<const OranCPlaneSectionInfo> sections,
        OranFlow &flow,
        BufferSpanType buffers,
        const std::uint8_t section_num,
        const OranCPlaneSectionInfo &section,
        const SectionMetadata &metadata,
        const Ext11SizeInfo &size_info,
        const BfwExt11Wire &effective_wire,
        const PerPortBfwInfo &port_info,
        const bool is_uplink,
        const std::uint8_t ap_idx,
        const Ext11PrbSpan &span,
        const std::uint16_t source_index,
        std::span<const DynamicBfwSource> dynamic_bfw,
        PacketBuildState<typename BufferSpanType::element_type> &state) {
    const auto ext5_size_local = modcomp_ext_size(section);
    const auto header_bytes = static_cast<std::uint16_t>(
            metadata.section_size + ext5_size_local + size_info.ext11_hdr_size);

    auto remaining_bundles = span.total_bundles;
    std::uint16_t cur_frag_start_prbc = span.start_prbc;
    const bool repeats_wide_prg = repeats_one_wide_dynamic_prg(effective_wire);

    while (remaining_bundles > 0) {
        const auto head_used = static_cast<std::uint32_t>(metadata.mtu) -
                               static_cast<std::uint32_t>(state.pkt_remaining_capacity);
        const auto room_for_chain = (metadata.mtu > head_used) ? (metadata.mtu - head_used) : 0U;
        const auto bundles_that_fit = chained_fragment_bundles_for_room(
                size_info.ext11_hdr_size, size_info.bundle_size, room_for_chain, remaining_bundles);
        const auto bundles_in_frag =
                repeats_wide_prg ? std::min<std::uint16_t>(bundles_that_fit, 1) : bundles_that_fit;
        if (bundles_in_frag == 0) {
            NVLOGE_FMT(
                    log_tag::CPLANE,
                    AERIAL_ORAN_FH_EVENT,
                    "MTU {} is too small to carry even one chained ext11 bundle",
                    metadata.mtu);
            return make_error_code(OranErrc::MtuTooSmallForExt11);
        }

        const auto bundle_index =
                static_cast<std::uint16_t>(span.total_bundles - remaining_bundles);
        if (const auto ec = emit_chained_ext11_fragment(
                    port_info,
                    size_info,
                    cur_frag_start_prbc,
                    span,
                    bundles_in_frag,
                    bundle_index,
                    repeats_wide_prg,
                    source_index,
                    dynamic_bfw,
                    state)) {
            return ec;
        }

        cur_frag_start_prbc = static_cast<std::uint16_t>(
                cur_frag_start_prbc +
                ext11_fragment_prbs(span, cur_frag_start_prbc, bundles_in_frag));
        remaining_bundles = static_cast<std::uint16_t>(remaining_bundles - bundles_in_frag);

        if (remaining_bundles == 0) {
            break;
        }

        // More bundles remain: seal this packet and open a continuation.
        const std::uint16_t data_len = metadata.mtu - state.pkt_remaining_capacity;
        finalize_packet(
                *state.current_buffer,
                flow,
                state.common_hdr_ptr,
                data_len,
                state.chain_bytes,
                static_cast<std::uint8_t>(section_num + 1 - state.sections_generated),
                is_uplink);
        state.sections_generated = section_num;
        state.chain_bytes = 0;
        state.total_section_info_size = 0;
        state.pkt_remaining_capacity = metadata.pkt_section_info_room;
        state.current_ext11_len = 0;

        if (const auto ec = start_new_ext11_packet(
                    info,
                    sections,
                    flow,
                    buffers,
                    section_num,
                    metadata,
                    size_info.ext11_hdr_size,
                    effective_wire,
                    state,
                    ap_idx)) {
            return ec;
        }

        state.total_section_info_size = header_bytes;
        state.pkt_remaining_capacity =
                static_cast<std::uint16_t>(metadata.pkt_section_info_room - header_bytes);
    }
    return {};
}

template <typename BufferSpanType>
[[nodiscard]] std::error_code emit_dynamic_inline_ext11_runs(
        const OranCPlaneMsgInfo &info,
        std::span<const OranCPlaneSectionInfo> sections,
        OranFlow &flow,
        BufferSpanType buffers,
        const std::uint8_t section_num,
        const OranCPlaneSectionInfo &section,
        const SectionMetadata &metadata,
        const Ext11SizeInfo &size_info,
        const BfwExt11Wire &effective_wire,
        const PerPortBfwInfo &port_info,
        const bool is_uplink,
        const std::uint8_t ap_idx,
        std::span<const DynamicBfwSource> dynamic_bfw,
        const Ext11PrbSpan &span,
        std::uint16_t &bundles_included,
        std::uint16_t &curr_start_prbc,
        PacketBuildState<typename BufferSpanType::element_type> &state) {
    const auto source_index = dynamic_source_index_for_section_port(section, ap_idx);
    if (!source_index) {
        return source_index.error();
    }
    if (*source_index >= dynamic_bfw.size()) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "Dynamic BFW: bfw source index {} out of range (sources={})",
                *source_index,
                dynamic_bfw.size());
        return make_error_code(OranErrc::InvalidParameter);
    }

    const auto &source = dynamic_bfw[*source_index];
    if (source.host_bfws == nullptr) {
        return make_error_code(OranErrc::Ext11BfwIqNotInitialized);
    }
    if (source.bfw_iq_size != effective_wire.bfw_iq_size) {
        return make_error_code(OranErrc::InvalidParameter);
    }
    const auto prg_offset_in_buffer = dynamic_bfw_source_prg_offset(source, span.start_prbc);
    if (!prg_offset_in_buffer) {
        return prg_offset_in_buffer.error();
    }

    const auto stride = source.inline_stride();
    if (static_cast<std::size_t>(*prg_offset_in_buffer) + span.total_bundles > source.num_prgs) {
        return make_error_code(OranErrc::InvalidParameter);
    }

    const auto layer_offset =
            static_cast<std::size_t>(port_info.layer_index) * source.num_prgs * stride;
    const auto first_bundle_offset =
            layer_offset + (static_cast<std::size_t>(*prg_offset_in_buffer) * stride);
    const auto source_bundles_len = static_cast<std::size_t>(span.total_bundles) * stride;
    const auto source_bundles =
            std::span{source.host_bfws, first_bundle_offset + source_bundles_len}.subspan(
                    first_bundle_offset, source_bundles_len);

    std::uint16_t bundle_idx = 0;
    while (bundle_idx < span.total_bundles) {
        const auto remaining_bundles = static_cast<std::uint16_t>(span.total_bundles - bundle_idx);
        const auto bundles_in_run = inline_fragment_bundles_for_current_packet(
                state.current_ext11_len,
                size_info.bundle_size,
                state.total_section_info_size,
                metadata.pkt_section_info_room,
                remaining_bundles);
        if (bundles_in_run == 0) {
            return make_error_code(OranErrc::MtuTooSmallForExt11);
        }

        const auto run_end = static_cast<std::uint16_t>(bundle_idx + bundles_in_run);
        for (; bundle_idx < run_end; ++bundle_idx) {
            auto dst = std::span{state.current_ptr, state.pkt_remaining_capacity}.first(
                    size_info.bundle_size);
            const auto src =
                    source_bundles.subspan(static_cast<std::size_t>(bundle_idx) * stride, stride);
            const auto beam_id = static_cast<std::uint16_t>(port_info.bundle_beam_id + bundle_idx);
            copy_dynamic_bfw_bundle_from_raw(dst, src, effective_wire.bfw_iq_size, beam_id);
            state.current_ptr = offset_within_buffer<std::uint8_t>(
                    state.current_ptr, state.pkt_remaining_capacity, size_info.bundle_size);
            ++bundles_included;
            state.total_section_info_size = static_cast<std::uint16_t>(
                    state.total_section_info_size + size_info.bundle_size);
            state.pkt_remaining_capacity = static_cast<std::uint16_t>(
                    state.pkt_remaining_capacity - size_info.bundle_size);
            state.current_ext11_len =
                    static_cast<std::uint16_t>(state.current_ext11_len + size_info.bundle_size);
        }

        if (bundle_idx < span.total_bundles) {
            const auto padding =
                    oran_cmsg_se11_disableBFWs_0_padding_bytes(state.current_ext11_len);
            if (const auto ec = fragment_ext11_for_bundle(
                        info,
                        sections,
                        flow,
                        buffers,
                        section_num,
                        section,
                        metadata,
                        size_info,
                        effective_wire,
                        is_uplink,
                        static_cast<std::uint16_t>(padding),
                        bundles_included,
                        span,
                        curr_start_prbc,
                        state,
                        ap_idx)) {
                return ec;
            }
            bundles_included = 0;
        }
    }
    return {};
}

template <typename BufferSpanType>
[[nodiscard]] std::error_code emit_generic_inline_ext11_bundles(
        const OranCPlaneMsgInfo &info,
        std::span<const OranCPlaneSectionInfo> sections,
        OranFlow &flow,
        BufferSpanType buffers,
        const std::uint8_t section_num,
        const OranCPlaneSectionInfo &section,
        const SectionMetadata &metadata,
        const Ext11SizeInfo &size_info,
        const BfwExt11Wire &effective_wire,
        const bool is_uplink,
        const std::uint8_t ap_idx,
        std::span<const DynamicBfwSource> dynamic_bfw,
        const Ext11PrbSpan &span,
        std::uint16_t &bundles_included,
        std::uint16_t &curr_start_prbc,
        PacketBuildState<typename BufferSpanType::element_type> &state) {
    const bool repeats_wide_prg = repeats_one_wide_dynamic_prg(effective_wire);

    for (std::uint16_t bundle_idx = 0; bundle_idx < span.total_bundles; ++bundle_idx) {
        if (repeats_wide_prg && bundle_idx > 0) {
            const auto padding =
                    oran_cmsg_se11_disableBFWs_0_padding_bytes(state.current_ext11_len);
            if (const auto ec = fragment_ext11_for_bundle(
                        info,
                        sections,
                        flow,
                        buffers,
                        section_num,
                        section,
                        metadata,
                        size_info,
                        effective_wire,
                        is_uplink,
                        static_cast<std::uint16_t>(padding),
                        bundles_included,
                        span,
                        curr_start_prbc,
                        state,
                        ap_idx)) {
                return ec;
            }
            bundles_included = 0;
        }

        if (repeats_wide_prg) {
            // Legacy emits one bundle per 255/18-PRB section and reuses source
            // PRG 0. Keep the wire bundle width equal to this fragment's span.
            const auto remaining = static_cast<std::uint32_t>(span.max_prbc) - curr_start_prbc;
            const auto bund_prb =
                    std::min(static_cast<std::uint32_t>(span.prbs_per_bundle), remaining);
            state.current_ext11_ptr->numBundPrb = static_cast<std::uint8_t>(bund_prb);
        }

        const auto post_add_ext_len = static_cast<std::uint32_t>(state.current_ext11_len) +
                                      static_cast<std::uint32_t>(size_info.bundle_size);
        const auto padding_after_bundle =
                oran_cmsg_se11_disableBFWs_0_padding_bytes(post_add_ext_len);
        const auto space_needed = state.total_section_info_size +
                                  static_cast<std::uint32_t>(size_info.bundle_size) +
                                  padding_after_bundle;
        if (space_needed > metadata.pkt_section_info_room) {
            const auto padding =
                    oran_cmsg_se11_disableBFWs_0_padding_bytes(state.current_ext11_len);
            if (const auto ec = fragment_ext11_for_bundle(
                        info,
                        sections,
                        flow,
                        buffers,
                        section_num,
                        section,
                        metadata,
                        size_info,
                        effective_wire,
                        is_uplink,
                        static_cast<std::uint16_t>(padding),
                        bundles_included,
                        span,
                        curr_start_prbc,
                        state,
                        ap_idx)) {
                return ec;
            }
            bundles_included = 0;
        }

        auto bundle_buffer_span = make_buffer_span(state.current_ptr, state.pkt_remaining_capacity);
        if (const auto ec = copy_ext11_bundle(
                    section,
                    effective_wire,
                    ap_idx,
                    bundle_idx,
                    span.start_prbc,
                    dynamic_bfw,
                    bundle_buffer_span)) {
            return ec;
        }
        state.current_ptr = assume_cast<std::uint8_t>(bundle_buffer_span.data());

        ++bundles_included;
        state.total_section_info_size += size_info.bundle_size;
        state.pkt_remaining_capacity -= size_info.bundle_size;
        state.current_ext11_len += size_info.bundle_size;
    }
    return {};
}

/**
 * Process extension 11 handling (refactored: reads from BfwExt11Wire + bfw_port_info).
 */
template <typename BufferSpanType>
// NOLINTBEGIN(readability-function-cognitive-complexity) ext11 bundling/fragmentation state
// machine is inherently branchy; further splitting would obscure the wire-layout walk
[[nodiscard]] std::error_code process_extension_11(
        const OranCPlaneMsgInfo &info,
        std::span<const OranCPlaneSectionInfo> sections,
        OranFlow &flow,
        BufferSpanType buffers,
        const std::uint8_t section_num,
        const SectionMetadata &metadata,
        const bool is_uplink,
        PacketBuildState<typename BufferSpanType::element_type> &state,
        const std::uint8_t ap_idx,
        std::span<const DynamicBfwSource> dynamic_bfw,
        bool chaining_enabled) {
    const auto &section = sections[section_num];
    if (!has_ext(section.ext_mask, SectionExtMask::Ext11)) {
        return {};
    }

    const auto &wire = section.ext11_wire;
    const auto &port_info = section.bfw_port_info.at(ap_idx);

    // Static BFW fallback: if this port's beam is predefined, the static path
    // writes beamId directly into the section header with ef=0. Skip ext11.
    if (wire.static_bfw && port_info.disable_bfws) {
        auto *sect_ptr = assume_cast<oran_cmsg_sect1>(state.section_ptr);
        sect_ptr->ef = 0;
        sect_ptr->beamId = beam_id_for_port(section.beam_mapping, ap_idx);
        // beamId assignment rewrites the section header through the bitfield
        // union. A mux fragment's span lives in plain fields for this reason.
        if (section.mux_fragment_span) {
            patch_sect1_prbc(
                    std::span<std::uint8_t>{state.section_ptr, SECT1_PRBC_PATCH_BYTES},
                    section.mux_fragment_start,
                    section.mux_fragment_num);
        }
        return {};
    }

    // Per-port disableBFWs=1 for dynamic path: patch wire header on stack.
    const bool port_disable_bfws = !wire.static_bfw && port_info.disable_bfws;
    BfwExt11Wire effective_wire = port_disable_bfws ? patch_wire_for_port_disable_bfws(wire) : wire;

    // STORE_REPLAY=OFF prepare_cplane_message_mmimo_dl keeps a multiplexed
    // CSI-RS section on the PDSCH span. Static CSI-RS is one beam
    // (fill_static_section_ext, num_prgs == 1). The RU still reads a second
    // bundle when numBundPrb is capped at 255 and the section is the full
    // 273-PRB carrier, and that bundle has to carry the same beam.
    if (section.csirs_of_multiplex_pdsch_csirs && effective_wire.static_bfw) {
        const auto raw_num = section.mux_fragment_span
                                     ? section.mux_fragment_num
                                     : static_cast<std::uint16_t>(section.sect_1.numPrbc.get());
        repeat_static_beam_across_cap(effective_wire, raw_num);
    }

    const auto size_info = calculate_ext11_sizes(effective_wire, section);
    if (const auto ec = validate_ext11_mtu_sufficiency(size_info, metadata, section)) {
        return ec;
    }

    const bool wideband_dynamic_tile = repeats_one_wide_dynamic_prg(effective_wire);
    const auto num_bund_prb =
            static_cast<std::uint16_t>(effective_wire.header.at(BfwExt11Wire::NUM_BUND_PRB_BYTE));
    const bool use_chaining =
            chaining_enabled && !effective_wire.static_bfw && !size_info.disable_bfws;

    // The main prepare loop's section_min_ext_size precheck guarantees that
    // this packet has room for section + ext5 (if any) + ext11 header + at
    // least one bundle. Per-bundle MTU fragmentation below handles the rest.
    if (const auto ec = emit_ext5_then_ext11_header(section, effective_wire, size_info, state)) {
        return ec;
    }

    const auto num_bundles = effective_wire.num_bundles;
    std::uint16_t bundles_included = 0;
    NVLOGD_FMT(
            log_tag::CPLANE,
            "EXT11 BUNDLE LOOP: Starting with {} bundles, bundle_size={}, "
            "total_section_info_size={}, pkt_section_info_room={}",
            num_bundles,
            size_info.bundle_size,
            state.total_section_info_size,
            metadata.pkt_section_info_room);

    const auto section_start_prbc =
            section.mux_fragment_span ? section.mux_fragment_start
                                      : static_cast<std::uint16_t>(section.sect_1.startPrbc.get());
    const auto section_num_raw = section.mux_fragment_span
                                         ? section.mux_fragment_num
                                         : static_cast<std::uint16_t>(section.sect_1.numPrbc.get());
    const bool section_full_carrier = section_num_raw == 0;
    auto section_num_prbc = section_full_carrier ? static_cast<std::uint16_t>(ORAN_MAX_PRB_X_SLOT)
                                                 : section_num_raw;
    // numPrbc is 8 bits, so a 273-PRB dynamic PRG is stored as 17. The ext11
    // header was built from the real PRG (numBundPrb 255, two bundles). The
    // span follows that PRG, so the sections are 255 PRBs and then 18.
    if (wideband_dynamic_tile && !section.mux_fragment_span && !section_full_carrier &&
        section_start_prbc == 0) {
        static constexpr std::uint32_t NUM_PRBC_MASK = 0xFFU;
        const auto prg = effective_wire.static_bfw_prg_size;
        const auto tiled_bundles = static_cast<std::uint16_t>(
                (static_cast<std::uint32_t>(prg) + num_bund_prb - 1U) / num_bund_prb);
        if (num_bundles == tiled_bundles &&
            section_num_raw == static_cast<std::uint16_t>(prg & NUM_PRBC_MASK) &&
            prg > section_num_prbc) {
            section_num_prbc = prg;
        }
    }
    const auto section_max_prbc = static_cast<std::uint16_t>(section_start_prbc + section_num_prbc);
    std::uint16_t curr_start_prbc = section_start_prbc;

    const Ext11PrbSpan prb_span{
            .start_prbc = section_start_prbc,
            .max_prbc = section_max_prbc,
            .total_bundles = num_bundles,
            .prbs_per_bundle = ext11_prbs_per_bundle(section, effective_wire, ap_idx, dynamic_bfw),
            .full_carrier = section_full_carrier,
    };

    if (use_chaining) {
        const auto source_index = dynamic_source_index_for_section_port(section, ap_idx);
        if (!source_index) {
            return source_index.error();
        }
        return emit_chained_ext11_fragments_across_mtu(
                info,
                sections,
                flow,
                buffers,
                section_num,
                section,
                metadata,
                size_info,
                effective_wire,
                port_info,
                is_uplink,
                ap_idx,
                prb_span,
                *source_index,
                dynamic_bfw,
                state);
    }

    bool bundle_loop_done = false;

    const auto disabled_fast_path =
            wideband_dynamic_tile
                    ? tl::expected<bool, std::error_code>{false}
                    : emit_disabled_bfw_no_fragment(
                              port_info, num_bundles, size_info, metadata, effective_wire, state);
    if (!disabled_fast_path) {
        return disabled_fast_path.error();
    }
    if (*disabled_fast_path) {
        bundles_included = num_bundles;
        bundle_loop_done = true;
    }

    if (!bundle_loop_done && !effective_wire.static_bfw && !size_info.disable_bfws &&
        !wideband_dynamic_tile) {
        if (const auto ec = emit_dynamic_inline_ext11_runs(
                    info,
                    sections,
                    flow,
                    buffers,
                    section_num,
                    section,
                    metadata,
                    size_info,
                    effective_wire,
                    port_info,
                    is_uplink,
                    ap_idx,
                    dynamic_bfw,
                    prb_span,
                    bundles_included,
                    curr_start_prbc,
                    state)) {
            return ec;
        }
        bundle_loop_done = true;
    }

    if (!bundle_loop_done) {
        if (const auto ec = emit_generic_inline_ext11_bundles(
                    info,
                    sections,
                    flow,
                    buffers,
                    section_num,
                    section,
                    metadata,
                    size_info,
                    effective_wire,
                    is_uplink,
                    ap_idx,
                    dynamic_bfw,
                    prb_span,
                    bundles_included,
                    curr_start_prbc,
                    state)) {
            return ec;
        }
    }

    return finalize_ext11_section(prb_span, bundles_included, curr_start_prbc, state);
    // NOLINTEND(readability-function-cognitive-complexity)
}

/**
 * Processes sections without extensions
 *
 * @tparam BufferSpanType Type of buffer span
 * @tparam BufferPtrType Type of buffer pointer
 * @param[in] info C-Plane message info
 * @param[in] sections Sections span for this message
 * @param[in,out] flow Flow for sequence ID management
 * @param[in] buffers Buffer span
 * @param[in] metadata Section metadata with sizing info
 * @param[in] mtu Maximum transmission unit
 * @param[in] is_uplink Direction flag
 * @param[in,out] packet_num Packet counter
 * @param[in,out] current_buffer Current buffer being filled
 * @param[in,out] common_hdr_ptr Pointer to common header in current buffer
 * @param[in,out] section_ptr Pointer to section data in current buffer
 * @param[in,out] pkt_remaining_capacity Remaining capacity in current packet
 * @param[in] ap_idx Antenna port index for per-port beam ID patching
 */
template <typename BufferSpanType, typename BufferPtrType>
[[nodiscard]] std::error_code process_sections_without_extensions(
        const OranCPlaneMsgInfo &info,
        std::span<const OranCPlaneSectionInfo> sections,
        OranFlow &flow,
        BufferSpanType buffers,
        const SectionMetadata &metadata,
        const bool is_uplink,
        std::uint16_t &packet_num,
        BufferPtrType &current_buffer,
        std::uint8_t *&common_hdr_ptr,
        std::uint8_t *&section_ptr,
        std::uint16_t &pkt_remaining_capacity,
        const std::uint8_t ap_idx) {
    std::uint8_t section_num{};
    std::uint8_t sections_generated{};

    while (section_num < metadata.number_of_sections) {
        const std::size_t extension_size{};
        const std::size_t section_size_with_extension = metadata.section_size + extension_size;

        if (section_size_with_extension > pkt_remaining_capacity) {
            NVLOGD_FMT(
                    log_tag::CPLANE,
                    "Fragmenting: section {} ({} bytes) > capacity {}, "
                    "finalizing pkt {} ({} sections) → pkt {}",
                    section_num,
                    section_size_with_extension,
                    pkt_remaining_capacity,
                    packet_num - 1,
                    section_num - sections_generated,
                    packet_num);
            const std::uint16_t data_len = metadata.mtu - pkt_remaining_capacity;
            finalize_packet(
                    *current_buffer,
                    flow,
                    common_hdr_ptr,
                    data_len,
                    /*chain_bytes=*/0,
                    section_num - sections_generated,
                    is_uplink);
            sections_generated = section_num;

            if (packet_num >= buffers.size()) {
                NVLOGE_FMT(
                        log_tag::CPLANE,
                        AERIAL_ORAN_FH_EVENT,
                        "Insufficient buffers for fragmentation: need packet "
                        "{} but only {} buffers provided",
                        packet_num,
                        buffers.size());
                return make_error_code(OranErrc::InsufficientBuffers);
            }

            current_buffer = &buffers[packet_num++];
            common_hdr_ptr =
                    initialize_new_packet(*current_buffer, flow, info, metadata.common_hdr_size);

            // Use span to calculate section_ptr without pointer arithmetic
            section_ptr = offset_within_buffer<std::uint8_t>(
                    common_hdr_ptr,
                    metadata.common_hdr_size + metadata.section_size,
                    metadata.common_hdr_size);
            pkt_remaining_capacity = static_cast<std::uint16_t>(
                    metadata.pkt_section_info_room - section_size_with_extension);
        } else {
            pkt_remaining_capacity -= static_cast<std::uint16_t>(section_size_with_extension);
        }

        copy_section_to_buffer(
                section_ptr,
                metadata.section_type,
                sections[section_num],
                metadata.section_size,
                ap_idx);
        // Advance section_ptr using span instead of pointer arithmetic
        section_ptr = offset_within_buffer<std::uint8_t>(
                section_ptr, pkt_remaining_capacity + metadata.section_size, metadata.section_size);
        section_num++;
    }

    const std::uint16_t data_len = metadata.mtu - pkt_remaining_capacity;
    finalize_packet(
            *current_buffer,
            flow,
            common_hdr_ptr,
            data_len,
            /*chain_bytes=*/0,
            section_num - sections_generated,
            is_uplink);
    return {};
}

/// True when this AP copy uses the BFW_MSG_INFO timing bucket after port
/// aggregation. This is not AP-specific timing math.
[[nodiscard]] bool section_carries_bfw_payload_for_ap(
        const OranCPlaneSectionInfo &section, const std::uint8_t ap_idx) {
    if (!has_ext(section.ext_mask, SectionExtMask::Ext11)) {
        return false;
    }
    const auto &port_info = section.bfw_port_info.at(ap_idx);
    if (port_info.disable_bfws) {
        return false;
    }
    return !section.ext11_wire.extract().disable_bfws;
}

[[nodiscard]] std::uint64_t effective_cplane_tx_window_start(
        const OranCPlaneMsgInfo &info, const bool ap_copy_carries_bfw_payload) noexcept {
    // The framework emits one ordered C-plane packet sequence per AP. If an AP copy
    // mixes sections that carry BFW IQ payload with sections that do not, the
    // whole AP copy uses the BFW window. This preserves monotonic TX ordering
    // without duplicating or bucketizing message descriptors.
    if (info.carries_bfw_payload && ap_copy_carries_bfw_payload && info.tx_window_bfw_start != 0U) {
        return info.tx_window_bfw_start;
    }
    return info.tx_window_start;
}

[[nodiscard]] CPlaneTimestampDomain
cplane_timestamp_domain(const bool carries_bfw_payload) noexcept {
    return carries_bfw_payload ? CPlaneTimestampDomain::BfwPayload : CPlaneTimestampDomain::Regular;
}

void log_mixed_bfw_timing_if_needed(
        const OranCPlaneMsgInfo &info,
        [[maybe_unused]] const SectionMetadata &metadata,
        [[maybe_unused]] const std::uint8_t ap_idx,
        const bool ap_copy_carries_bfw_payload,
        const bool ap_copy_has_non_bfw_section) {
    const bool mixed_timing = info.carries_bfw_payload && ap_copy_carries_bfw_payload &&
                              ap_copy_has_non_bfw_section && info.tx_window_bfw_start != 0U &&
                              info.tx_window_bfw_start != info.tx_window_start;
    if (!mixed_timing || !should_log_mixed_bfw_timing()) {
        return;
    }

    NVLOGD_FMT(
            log_tag::CPLANE,
            "C-plane AP copy mixes BFW and non-BFW sections; using BFW tx window for the "
            "whole AP copy: ap_idx={}, channel={}, sections={}, tx_window_start={}, "
            "tx_window_bfw_start={}",
            ap_idx,
            static_cast<std::uint8_t>(info.channel_type),
            metadata.number_of_sections,
            info.tx_window_start,
            info.tx_window_bfw_start);
}

/// Stamp all packets in [0, count) with a nondecreasing timestamp. Messages in
/// the same symbol can legitimately share the same send time, so equality must
/// still set the DPDK timestamp flag on every packet.
template <typename BufferSpanType>
void stamp_packets_if_newer(
        BufferSpanType buffers,
        const std::uint16_t count,
        const OranCPlaneMsgInfo &info,
        const bool ap_copy_carries_bfw_payload,
        std::uint64_t &last_packet_ts) {
    const auto tx_window_start =
            effective_cplane_tx_window_start(info, ap_copy_carries_bfw_payload);
    auto stamped_ts = tx_window_start;
    if (tx_window_start < last_packet_ts) {
        stamped_ts = last_packet_ts;
        if (should_log_timestamp_regression()) {
            NVLOGW_FMT(
                    log_tag::CPLANE,
                    "C-plane timestamp regression avoided: requested={} last={} channel={}",
                    tx_window_start,
                    last_packet_ts,
                    static_cast<std::uint8_t>(info.channel_type));
        }
    }
    for (std::uint16_t pkt_idx = 0; pkt_idx < count; ++pkt_idx) {
        buffers[pkt_idx].set_timestamp(stamped_ts);
    }
    last_packet_ts = stamped_ts;
}

/// Handles the fast path where no section extensions are present.
template <typename BufferType, std::size_t EXTENT>
[[nodiscard]] tl::expected<std::uint16_t, std::error_code> prepare_no_extension_path(
        const OranCPlaneMsgInfo &info,
        std::span<const OranCPlaneSectionInfo> sections,
        OranFlow &flow,
        std::span<BufferType, EXTENT> buffers,
        const SectionMetadata &metadata,
        const bool is_uplink,
        std::uint16_t &packet_num,
        BufferType *&current_buffer,
        std::uint8_t *&common_hdr_ptr,
        std::uint8_t *&section_ptr,
        std::uint16_t &pkt_remaining_capacity,
        const std::uint8_t ap_idx,
        std::uint64_t &last_packet_ts) {
    if (const auto ec = process_sections_without_extensions(
                info,
                sections,
                flow,
                buffers,
                metadata,
                is_uplink,
                packet_num,
                current_buffer,
                common_hdr_ptr,
                section_ptr,
                pkt_remaining_capacity,
                ap_idx)) {
        return tl::unexpected(ec);
    }

    stamp_packets_if_newer(buffers, packet_num, info, false, last_packet_ts);
    return packet_num;
}

/// Copy one ULPI extension (common header + padded body) into `ext_span`.
void copy_ulpi_extension(
        std::span<std::byte> &ext_span,
        const oran_cmsg_ext_hdr &hdr,
        const std::uint8_t *body,
        const std::uint8_t body_size) {
    std::memcpy(ext_span.data(), &hdr, sizeof(oran_cmsg_ext_hdr));
    ext_span = ext_span.subspan(sizeof(oran_cmsg_ext_hdr));
    if (body_size > 0) {
        std::memcpy(ext_span.data(), body, body_size);
        ext_span = ext_span.subspan(body_size);
    }
}

/// Appends SE10 (if present) then SE24. Neither extension fragments; if the
/// pair does not fit in the current packet, start a new one and recopy the
/// section header, matching `append_ext5`.
template <typename BufferSpanType>
[[nodiscard]] std::error_code append_ulpi_extensions(
        const OranCPlaneMsgInfo &info,
        OranFlow &flow,
        BufferSpanType buffers,
        const std::uint8_t section_num,
        const OranCPlaneSectionInfo &section_info,
        const SectionMetadata &metadata,
        const bool is_uplink,
        PacketBuildState<typename BufferSpanType::element_type> &state,
        const std::uint8_t ap_idx) {
    const bool has_se10 = has_ext(section_info.ext_mask, SectionExtMask::Ext10);
    const bool has_se24 = has_ext(section_info.ext_mask, SectionExtMask::Ext24);
    if (has_se10 && section_info.ext10_wire.size == 0U) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "ULPI-A SE10 mask is set but the wire body is empty");
        return make_error_code(OranErrc::Ext10BuildFailed);
    }
    if (has_se24 && section_info.ext24_wire.size == 0U) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "ULPI-A SE24 mask is set but the wire body is empty");
        return make_error_code(OranErrc::Ext24BuildFailed);
    }

    const auto ulpi_bytes = ulpi_extensions_serialized_bytes(section_info);
    if (ulpi_bytes == 0U) {
        return {};
    }
    if (static_cast<std::size_t>(metadata.section_size) + ulpi_bytes >
        metadata.pkt_section_info_room) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "MTU {} too small for ST5 section ({} bytes) plus ULPI extensions ({} bytes)",
                metadata.mtu,
                metadata.section_size,
                ulpi_bytes);
        return make_error_code(OranErrc::MtuTooSmallForSingleSection);
    }

    if (state.total_section_info_size + ulpi_bytes > metadata.pkt_section_info_room) {
        if (const auto ec = start_new_packet_for_section(
                    info, flow, buffers, section_num, metadata, is_uplink, state)) {
            return ec;
        }
        copy_section_to_buffer(
                state.section_ptr,
                metadata.section_type,
                section_info,
                metadata.section_size,
                ap_idx);
        state.current_ptr = offset_within_buffer<std::uint8_t>(
                state.section_ptr, state.pkt_remaining_capacity, metadata.section_size);
        state.total_section_info_size = metadata.section_size;
        state.pkt_remaining_capacity =
                static_cast<std::uint16_t>(state.pkt_remaining_capacity - metadata.section_size);
        state.current_ulpi_ext_len = 0;
    }

    auto ext_span = make_buffer_span(state.current_ptr, state.pkt_remaining_capacity);
    if (has_se10) {
        copy_ulpi_extension(
                ext_span,
                section_info.ext10_hdr,
                section_info.ext10_wire.data.data(),
                section_info.ext10_wire.size);
    }
    if (has_se24) {
        copy_ulpi_extension(
                ext_span,
                section_info.ext24_hdr,
                section_info.ext24_wire.data.data(),
                section_info.ext24_wire.size);
    }
    state.current_ptr = assume_cast<std::uint8_t>(ext_span.data());
    state.total_section_info_size =
            static_cast<std::uint16_t>(state.total_section_info_size + ulpi_bytes);
    state.pkt_remaining_capacity =
            static_cast<std::uint16_t>(state.pkt_remaining_capacity - ulpi_bytes);
    state.current_ulpi_ext_len = static_cast<std::uint16_t>(ulpi_bytes);
    return {};
}

/// Appends ext5 data to the current packet, fragmenting if it doesn't fit.
template <typename BufferSpanType>
[[nodiscard]] std::error_code append_ext5(
        const OranCPlaneMsgInfo &info,
        OranFlow &flow,
        BufferSpanType buffers,
        const std::uint8_t section_num,
        const OranCPlaneSectionInfo &section_info,
        const SectionMetadata &metadata,
        const bool is_uplink,
        const std::size_t ext5_total_size,
        PacketBuildState<typename BufferSpanType::element_type> &state,
        const std::uint8_t ap_idx) {
    if (state.total_section_info_size + ext5_total_size > metadata.pkt_section_info_room) {
        return process_ext5_direct(
                info,
                flow,
                buffers,
                section_num,
                section_info,
                metadata,
                is_uplink,
                ext5_total_size,
                state,
                ap_idx);
    }
    auto ext_span = make_buffer_span(state.current_ptr, state.pkt_remaining_capacity);
    append_modcomp_ext(section_info, ext_span);
    state.current_ptr = assume_cast<std::uint8_t>(ext_span.data());
    state.total_section_info_size += static_cast<std::uint16_t>(ext5_total_size);
    state.pkt_remaining_capacity -= static_cast<std::uint16_t>(ext5_total_size);
    state.current_ext5_len = static_cast<std::uint16_t>(ext5_total_size);
    return {};
}

} // namespace

template <CPlaneBuffer BufferType, std::size_t EXTENT>

// NOLINTBEGIN(readability-function-cognitive-complexity) inherently branchy low-level C-plane
// message assembly logic
tl::expected<std::uint16_t, std::error_code> prepare_cplane_message(
        const OranCPlaneMsgInfo &info,
        std::span<const OranCPlaneSectionInfo> sections,
        OranFlow &flow,
        OranPeer &peer,
        std::span<BufferType, EXTENT> buffers,
        const std::uint16_t mtu,
        const BfwSerializeContext &bfw) {
    const auto metadata_result = extract_section_metadata(info, mtu);
    if (!metadata_result.has_value()) {
        return tl::unexpected(metadata_result.error());
    }
    const auto &metadata = *metadata_result;
    const auto ap_idx = flow.antenna_port_index();

    if (const auto ec = validate_message_parameters(buffers, metadata, info.num_sections)) {
        return tl::unexpected(ec);
    }

    std::uint16_t packet_num{};

    auto *current_buffer = &buffers[packet_num++];
    current_buffer->clear_flags();
    auto *data = data_as<PacketHeaderTemplate>(*current_buffer);
    std::memcpy(data, &flow.get_packet_header_template(), sizeof(PacketHeaderTemplate));

    auto *common_hdr_ptr =
            data_at_offset<std::uint8_t>(*current_buffer, sizeof(PacketHeaderTemplate));
    std::memcpy(common_hdr_ptr, &info.section_common_hdr, metadata.common_hdr_size);
    const auto direction = static_cast<oran_pkt_dir>(
            info.section_common_hdr.sect_1_common_hdr.radioAppHdr.dataDirection.get());
    const bool is_uplink = (direction == DIRECTION_UPLINK);

    // Use span to calculate section_ptr without pointer arithmetic
    auto *section_ptr = offset_within_buffer<std::uint8_t>(
            common_hdr_ptr,
            metadata.common_hdr_size + metadata.section_size,
            metadata.common_hdr_size);
    std::uint16_t pkt_remaining_capacity = metadata.pkt_section_info_room;

    if (info.section_ext_mask == SectionExtMask::None) {
        auto &last_packet_ts = peer.get_last_timestamp(is_uplink, CPlaneTimestampDomain::Regular);
        return prepare_no_extension_path(
                info,
                sections,
                flow,
                buffers,
                metadata,
                is_uplink,
                packet_num,
                current_buffer,
                common_hdr_ptr,
                section_ptr,
                pkt_remaining_capacity,
                ap_idx,
                last_packet_ts);
    }

    std::uint8_t section_num{};
    PacketBuildState<BufferType> state{};
    state.current_buffer = current_buffer;
    state.common_hdr_ptr = common_hdr_ptr;
    state.section_ptr = section_ptr;
    state.current_ptr = nullptr;
    state.packet_num = packet_num;
    state.total_section_info_size = 0;
    state.pkt_remaining_capacity = pkt_remaining_capacity;
    state.sections_generated = 0;
    const auto sect_size = metadata.section_size;
    const auto room = metadata.pkt_section_info_room;

    // Hot loop counters in registers — synced to state only before function calls.
    auto total_size = state.total_section_info_size;
    auto remaining = state.pkt_remaining_capacity;
    bool prev_section_dyn_bfw = false;
    bool ap_copy_carries_bfw_payload = false;
    bool ap_copy_has_non_bfw_section = false;

    const auto mux_expansion = expand_pdsch_csirs_mux_fragments(
            sections, metadata, ap_idx, bfw.chaining_enabled, bfw.sources);
    if (mux_expansion.count > std::numeric_limits<std::uint8_t>::max()) {
        NVLOGE_FMT(
                log_tag::CPLANE,
                AERIAL_ORAN_FH_EVENT,
                "PDSCH+CSI-RS mux expansion produced {} sections (max {})",
                mux_expansion.count,
                std::numeric_limits<std::uint8_t>::max());
        return tl::unexpected(make_error_code(OranErrc::InvalidParameter));
    }
    const bool mux_expanded = mux_expansion.count != 0;
    const auto effective_sections = mux_expanded ? mux_expansion.owned : sections;
    const auto section_count = mux_expanded ? static_cast<std::uint8_t>(effective_sections.size())
                                            : metadata.number_of_sections;

    for (section_num = 0; section_num < section_count; section_num++) {
        const auto &section_info = effective_sections[section_num];
        const bool section_carries_bfw_payload =
                section_carries_bfw_payload_for_ap(section_info, ap_idx);
        ap_copy_carries_bfw_payload |= section_carries_bfw_payload;
        ap_copy_has_non_bfw_section |= !section_carries_bfw_payload;

        // Legacy peer.cpp writes both sides of a PDSCH+CSI-RS fragment into
        // the same packet. If the run does not fit in the bytes already used,
        // open a fresh packet before the first side.
        if (const auto run = mux_fragment_run_length(effective_sections, section_num); run > 1) {
            const auto run_bytes =
                    mux_fragment_run_bytes(effective_sections, section_num, run, metadata, ap_idx);
            if (total_size != 0 && run_bytes <= room &&
                static_cast<std::size_t>(total_size) + run_bytes > room) {
                state.total_section_info_size = total_size;
                state.pkt_remaining_capacity = remaining;
                if (const auto ec = start_new_packet_for_section(
                            info, flow, buffers, section_num, metadata, is_uplink, state)) {
                    return tl::unexpected(ec);
                }
                total_size = state.total_section_info_size;
                remaining = state.pkt_remaining_capacity;
            }
        }

        // Chaining packet-boundary rule (SDK reference): force a new packet
        // whenever the previous or current section takes the chained path for
        // this AP. A per-port disabled-BFW or static-fallback AP serializes
        // inline, so it must NOT trigger packet isolation — the count path
        // uses the same AP-aware predicate so prepare can match.
        const bool is_dyn_bfw =
                is_chained_dyn_bfw_for_ap(section_info, bfw.chaining_enabled, ap_idx);
        const bool dyn_bfw_boundary = (prev_section_dyn_bfw || is_dyn_bfw) && total_size != 0;
        prev_section_dyn_bfw = is_dyn_bfw;

        // Precheck: section + ext hdrs + one bundle must fit in the current
        // packet. Otherwise we'd leave an orphan section header with ef=1 but
        // no extension in the old packet. Uses the per-port effective layout
        // so a tight MTU that disabled-BFW / static-fallback APs can legally
        // emit does not get rejected by BFW-enabled-layout sizing.
        const auto min_section_needed = sect_size + section_effective_ext_min(section_info, ap_idx);
        const auto full_section_needed =
                sect_size + section_effective_ext_full(section_info, ap_idx);
        const bool full_section_fits_fresh = full_section_needed <= room;
        const bool preserve_full_section = full_section_fits_fresh && total_size != 0 &&
                                           total_size + full_section_needed > room;

        if (dyn_bfw_boundary || total_size + min_section_needed > room || preserve_full_section) {
            state.total_section_info_size = total_size;
            state.pkt_remaining_capacity = remaining;
            if (const auto ec = start_new_packet_for_section(
                        info, flow, buffers, section_num, metadata, is_uplink, state)) {
                return tl::unexpected(ec);
            }
            total_size = state.total_section_info_size;
            remaining = state.pkt_remaining_capacity;
        }
        total_size += sect_size;
        remaining -= sect_size;
        copy_section_to_buffer(
                state.section_ptr, metadata.section_type, section_info, sect_size, ap_idx);
        // Legacy populate_section_info writes the fragment start/num after the
        // header copy. ext11 sections overwrite this from the bundles they send.
        if (section_info.mux_fragment_span && metadata.section_type == ORAN_CMSG_SECTION_TYPE_1) {
            patch_sect1_prbc(
                    std::span<std::uint8_t>{state.section_ptr, SECT1_PRBC_PATCH_BYTES},
                    section_info.mux_fragment_start,
                    section_info.mux_fragment_num);
        }

        // Use span to calculate current_ptr without pointer arithmetic
        state.current_ptr = offset_within_buffer<std::uint8_t>(
                state.section_ptr, remaining + sect_size, sect_size);
        state.current_ext11_len = 0;
        state.current_ulpi_ext_len = 0;

        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access)
        const auto has_extensions = supports_section_extensions(metadata.section_type) &&
                                    (section_ef(section_info, metadata.section_type) != 0);
        if (!has_extensions) {
            advance_section_ptr_and_reset_extensions(state, metadata);
            continue;
        }

        // Extension processing
        if (has_ext(section_info.ext_mask, SectionExtMask::Ext11)) {
            state.total_section_info_size = total_size;
            state.pkt_remaining_capacity = remaining;
            if (const auto ec = process_extension_11(
                        info,
                        effective_sections,
                        flow,
                        buffers,
                        section_num,
                        metadata,
                        is_uplink,
                        state,
                        ap_idx,
                        bfw.sources,
                        bfw.chaining_enabled)) {
                return tl::unexpected(ec);
            }
            total_size = state.total_section_info_size;
            remaining = state.pkt_remaining_capacity;
        } else if (has_modcomp_ext(section_info)) {
            state.total_section_info_size = total_size;
            state.pkt_remaining_capacity = remaining;
            if (const auto ec = append_ext5(
                        info,
                        flow,
                        buffers,
                        section_num,
                        section_info,
                        metadata,
                        is_uplink,
                        modcomp_ext_size(section_info),
                        state,
                        ap_idx)) {
                return tl::unexpected(ec);
            }
            total_size = state.total_section_info_size;
            remaining = state.pkt_remaining_capacity;
        } else if (
                has_ext(section_info.ext_mask, SectionExtMask::Ext10) ||
                has_ext(section_info.ext_mask, SectionExtMask::Ext24)) {
            state.total_section_info_size = total_size;
            state.pkt_remaining_capacity = remaining;
            if (const auto ec = append_ulpi_extensions(
                        info,
                        flow,
                        buffers,
                        section_num,
                        section_info,
                        metadata,
                        is_uplink,
                        state,
                        ap_idx)) {
                return tl::unexpected(ec);
            }
            total_size = state.total_section_info_size;
            remaining = state.pkt_remaining_capacity;
        }
        advance_section_ptr_and_reset_extensions(state, metadata);
    }
    state.total_section_info_size = total_size;
    state.pkt_remaining_capacity = remaining;

    const std::uint16_t data_len = metadata.mtu - state.pkt_remaining_capacity;
    finalize_packet(
            *state.current_buffer,
            flow,
            state.common_hdr_ptr,
            data_len,
            state.chain_bytes,
            section_num - state.sections_generated,
            is_uplink);

    log_mixed_bfw_timing_if_needed(
            info, metadata, ap_idx, ap_copy_carries_bfw_payload, ap_copy_has_non_bfw_section);

    const auto timestamp_domain = cplane_timestamp_domain(ap_copy_carries_bfw_payload);
    auto &last_packet_ts = peer.get_last_timestamp(is_uplink, timestamp_domain);
    stamp_packets_if_newer(
            buffers, state.packet_num, info, ap_copy_carries_bfw_payload, last_packet_ts);

    // NOLINTEND(readability-function-cognitive-complexity)
    return state.packet_num;
}

tl::expected<CPlanePacketCount, std::error_code> count_cplane_packets(
        const OranCPlaneMsgInfo &info,
        std::span<const OranCPlaneSectionInfo> sections,
        const std::uint16_t mtu,
        bool chaining_enabled,
        const std::span<const DynamicBfwSource> dynamic_bfw) {
    const auto metadata_result = extract_section_metadata(info, mtu);
    if (!metadata_result.has_value()) {
        return tl::unexpected(metadata_result.error());
    }
    const auto &metadata = *metadata_result;

    if (info.section_ext_mask == SectionExtMask::None) {
        return CPlanePacketCount{.num_packets = count_packets_without_extensions(metadata)};
    }

    // Only ext11 has per-AP variability (static-fallback APs and per-port
    // disableBFWs). Ext5-only messages produce identical counts across APs,
    // so a single ap_idx=0 call avoids an O(num_ports) walk over every section.
    if (info.port_mask == 0 || !has_ext(info.section_ext_mask, SectionExtMask::Ext11)) {
        return count_packets_with_extensions(sections, metadata, 0, chaining_enabled, dynamic_bfw);
    }

    // Per-AP effective layouts differ when ports take static fallback or
    // dynamic per-port disableBFWs. Count each active AP in `info.port_mask`
    // and take the max so allocation is a true upper bound. Every AP in the
    // mask WILL be serialized, so failing on any of them must propagate —
    // hiding a per-AP error behind another AP's success would let count
    // report "OK" only to have generate fail later on the unfittable port.
    CPlanePacketCount best{};
    std::uint64_t remaining_mask = info.port_mask;
    while (remaining_mask != 0) {
        const auto ap_idx = static_cast<std::uint8_t>(std::countr_zero(remaining_mask));
        remaining_mask &= (remaining_mask - 1);
        const auto result = count_packets_with_extensions(
                sections, metadata, ap_idx, chaining_enabled, dynamic_bfw);
        if (!result.has_value()) {
            return tl::unexpected(result.error());
        }
        best.num_packets = std::max(best.num_packets, result->num_packets);
        best.num_chain_mbufs = std::max(best.num_chain_mbufs, result->num_chain_mbufs);
    }
    return best;
}

tl::expected<CPlanePacketCount, std::error_code>
count_cplane_packets(const CPlaneSlotData &slot_data, const std::uint16_t mtu) {
    CPlanePacketCount total{};

    for (const auto &info : slot_data.msg_infos) {
        const auto sections = slot_data.get_sections(info);
        // Each msg_info template is replicated for each port in port_mask
        const auto num_ports = static_cast<std::size_t>(std::popcount(info.port_mask));
        const auto result = count_cplane_packets(
                info,
                sections,
                mtu,
                slot_data.bfw.chaining_enabled,
                slot_data.bfw.dynamic_source_descriptors);
        if (!result.has_value()) {
            return tl::unexpected(result.error());
        }
        total.num_packets += result->num_packets * num_ports;
        total.num_chain_mbufs += result->num_chain_mbufs * num_ports;
    }

    return total;
}

// NOLINTEND(cppcoreguidelines-pro-type-union-access)

// NOLINTNEXTLINE(cppcoreguidelines-macro-usage)
#define INSTANTIATE_PREPARE_CPLANE_MESSAGE(BufferType)                                             \
    template tl::expected<std::uint16_t, std::error_code>                                          \
    prepare_cplane_message<BufferType, std::dynamic_extent>(                                       \
            const OranCPlaneMsgInfo &info,                                                         \
            std::span<const OranCPlaneSectionInfo> sections,                                       \
            OranFlow &flow,                                                                        \
            OranPeer &peer,                                                                        \
            std::span<BufferType, std::dynamic_extent> buffers,                                    \
            std::uint16_t mtu,                                                                     \
            const BfwSerializeContext &bfw);

// Explicit template instantiations for buffer types
INSTANTIATE_PREPARE_CPLANE_MESSAGE(VecBuf)
INSTANTIATE_PREPARE_CPLANE_MESSAGE(MBuf)

#undef INSTANTIATE_PREPARE_CPLANE_MESSAGE

} // namespace aerial::oran
