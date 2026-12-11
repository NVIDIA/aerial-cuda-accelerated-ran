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

#ifndef AERIAL_ORAN_FAPI_TO_CPLANE_HPP
#define AERIAL_ORAN_FAPI_TO_CPLANE_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <system_error>
#include <vector>

#include <aerial-fh-driver/oran.hpp>
#include <scf_5g_fapi.h>

#include <fmt/format.h>
#include <tl/expected.hpp>
#include <wise_enum.h>

#include "oran/bfw_store.hpp"
#include "oran/bfw_utils.hpp"
#include "oran/cplane_types.hpp"
#include "oran/modcomp_utils.hpp"
#include "oran/numerology.hpp"
#include "oran/oran_export.hpp"
#include "oran/pmi_beam_utils.hpp"
#include "oran/prach_utils.hpp"
#include "oran/ssb_utils.hpp"
#include "oran/ulpi_ext_utils.hpp"

namespace aerial::oran {

/// SCF FAPI version for runtime field-encoding selection
enum class FapiVersion : std::uint8_t {
    Scfv1002 = 0, //!< SCF 222.10.02 (enumerated power_control_offset_ss)
    Scfv1004 = 1, //!< SCF 222.10.04 (signed dB power_control_offset_ss_profile_nr)
};

/// Maximum symbols per slot (normal CP)
inline constexpr std::uint8_t MAX_SYMBOLS_PER_SLOT = 14;

/// Maximum PRBs per C-plane section
inline constexpr std::uint16_t MAX_PRBS_PER_SECTION = 255;

/// Maximum sections in one Section Type 1 C-plane message.
/// O-RAN `radioAppHdr.numberOfSections` is an 8-bit field.
inline constexpr std::uint16_t MAX_SECTIONS_PER_CPLANE_MESSAGE = 255;

/// Maximum PDUs per TTI request (UL or DL)
inline constexpr std::size_t MAX_PDUS_PER_REQUEST = 255;

/// Maximum PRB ranges from a single RA Type 0 bitmap (practical limit)
inline constexpr std::size_t MAX_RANGES_PER_RA_TYPE0 = 16;

/// Maximum CSI-RS overlaps per PDSCH chunk (TRS can have 3+)
inline constexpr std::size_t MAX_OVERLAPS_PER_CHUNK = 8;

/// Maximum PDSCH/CSI-RS mux entries per slot (note: PRB splits increase count)
inline constexpr std::size_t MAX_MUX_ENTRIES = 256;

/// SSB fixed size: 20 RBs (240 subcarriers)
inline constexpr std::uint16_t SSB_NUM_RBS = 20;

/// SSB fixed duration: 4 symbols
inline constexpr std::uint8_t SSB_DURATION_SYMBOLS = 4;

/// Default section ID range start for SRS (aerial SDK pattern)
inline constexpr std::uint16_t DEFAULT_SECTION_ID_START_SRS = 1024;

/// Default section ID range start for PRACH (aerial SDK pattern)
inline constexpr std::uint16_t DEFAULT_SECTION_ID_START_PRACH = 2048;

/// Default section ID range start for ULPI-A PUSCH (ST5). 12-bit sectionId ceiling is 4095.
inline constexpr std::uint16_t DEFAULT_SECTION_ID_START_ULPI = 3072;

/// Maximum C-plane sectionId (CUS 12-bit field).
inline constexpr std::uint16_t MAX_CPLANE_SECTION_ID = 4095;

/// Port-mask policy selector.
enum class MimoMode : std::uint8_t {
    Regular = 0,
    MassiveMimo = 1,
};

/// Section ID state for UL C-plane generation
struct ORAN_EXPORT SectionIdState final {
    std::uint16_t section_id{};                                 //!< Current PUSCH/PUCCH section ID
    std::uint16_t section_id_srs{DEFAULT_SECTION_ID_START_SRS}; //!< Current SRS section ID
    std::uint16_t section_id_prach{DEFAULT_SECTION_ID_START_PRACH}; //!< Current PRACH section ID
    std::uint16_t section_id_ulpi{DEFAULT_SECTION_ID_START_ULPI}; //!< Current ULPI-A ST5 section ID

    /// Range boundaries (for initialization and overlap validation)
    std::uint16_t section_id_start_srs{DEFAULT_SECTION_ID_START_SRS};
    std::uint16_t section_id_start_prach{DEFAULT_SECTION_ID_START_PRACH}; //!< PRACH range start
    std::uint16_t section_id_start_ulpi{DEFAULT_SECTION_ID_START_ULPI};   //!< ULPI-A range start
};

/// Check if PTRS is present from FAPI PDSCH pdu_bitmap (bit 0).
/// NOTE: PUSCH uses a different bitmap layout (PTRS = bit 2). Do not use for PUSCH.
[[nodiscard]] constexpr bool pdsch_has_ptrs(const std::uint16_t pdu_bitmap) noexcept {
    return (static_cast<unsigned>(pdu_bitmap) & 0x1U) != 0U;
}

/// Cell-level port mask configuration flags (static per cell)
struct ORAN_EXPORT PortMaskConfig final {
    bool bf_enabled{}; //!< Beamforming enabled (beam IDs used, dig_bf_interfaces for port count)
    bool precoding_enabled{}; //!< Precoding matrix enabled (PM weights determine port count)
    MimoMode mimo_mode{MimoMode::Regular}; //!< Port-mask policy selector
    std::uint16_t num_ul_ports{4};         //!< UL antenna ports (PUSCH, PUCCH)
    std::uint16_t num_dl_ports{4};         //!< DL antenna ports (PDSCH, PDCCH, SSB, CSI-RS)
    std::uint16_t num_prach_ports{4};      //!< PRACH antenna ports
    std::uint16_t num_srs_ports{4};        //!< SRS antenna ports
    std::uint16_t num_ulpi_ports{};        //!< ULPI-A ports (0 when the cell does not use ULPI-A)

    /// @param[in] ch Channel type to query
    /// @return Port count for the given channel type
    [[nodiscard]] constexpr std::uint16_t num_ports(const ChannelType ch) const noexcept {
        switch (ch) {
        case ChannelType::Pusch:
        case ChannelType::Pucch:
            return num_ul_ports;
        case ChannelType::PuschUlpi:
            return num_ulpi_ports;
        case ChannelType::Prach:
            return num_prach_ports;
        case ChannelType::Srs:
            return num_srs_ports;
        case ChannelType::Pdsch:
        case ChannelType::PdschDmrs:
        case ChannelType::CsiRs:
        case ChannelType::Ssb:
        case ChannelType::Pdcch:
            return num_dl_ports;
        }
        return num_dl_ports; // unreachable
    }

    /// @return Maximum port count across all categories (for buffer pre-allocation)
    [[nodiscard]] constexpr std::uint16_t max_ports() const noexcept {
        return std::max(
                {num_ul_ports, num_dl_ports, num_prach_ports, num_srs_ports, num_ulpi_ports});
    }
};

/// Build a bitmask with the lowest @p n bits set, saturating at 64 bits.
///
/// Avoids undefined behavior from `(1ULL << 64) - 1` when n == 64 (e.g. SRS with 64 antenna
/// ports). Safe for all values: n=0 returns 0, n>=64 returns ~0ULL.
///
/// @param[in] n Number of low bits to set (typically antenna port count)
/// @return Bitmask with bits [0, min(n,64)) set
[[nodiscard]] constexpr std::uint64_t port_mask_n_bits(const std::uint16_t n) noexcept {
    constexpr std::uint16_t MAX_PORT_MASK_BITS = 64;
    return (n >= MAX_PORT_MASK_BITS) ? ~std::uint64_t{0} : (std::uint64_t{1} << n) - 1;
}

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)
static_assert(port_mask_n_bits(0) == 0x0000000000000000ULL);
static_assert(port_mask_n_bits(4) == 0x000000000000000FULL);
static_assert(port_mask_n_bits(63) == 0x7FFFFFFFFFFFFFFFULL);
static_assert(port_mask_n_bits(64) == 0xFFFFFFFFFFFFFFFFULL);
static_assert(port_mask_n_bits(65) == 0xFFFFFFFFFFFFFFFFULL);
// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

/// Make a PortMaskConfig with the same port count for UL/DL/PRACH/SRS.
/// `num_ulpi_ports` stays 0 so baseline cells do not require ULPI-A eAxC IDs.
/// Use designated initializers when categories differ.
[[nodiscard]] constexpr PortMaskConfig
make_uniform_port_mask_config(const std::uint16_t num_ports) noexcept {
    return {.num_ul_ports = num_ports,
            .num_dl_ports = num_ports,
            .num_prach_ports = num_ports,
            .num_srs_ports = num_ports};
}

/**
 * Common ORAN configuration for C-plane conversion
 *
 * Groups parameters that are typically constant per cell/carrier configuration.
 */
struct ORAN_EXPORT OranCPlaneConfig final {
    std::uint16_t bandwidth_prbs{MAX_PRBS_FR1_100MHZ}; //!< Full bandwidth in PRBs
    RuConfig ru_config{};              //!< Per-call RU config (section mode + compression)
    OranNumerology numerology{};       //!< Numerology parameters (SCS, timing)
    OranTxWindows tx_windows{};        //!< Transmission timing windows
    oran_pkt_dir direction{};          //!< Data direction (DIRECTION_UPLINK/DOWNLINK)
    PortMaskConfig port_mask_config{}; //!< Cell-level port mask flags
    const PmiConfig *
            pmi_config{}; //!< From CONFIG.request; must outlive this struct. nullptr = no precoding

    /// Per-carrier BFW runtime state (stable across slots).
    /// nullopt = no BFW configured; the BfwStore (if non-null) must outlive this struct.
    std::optional<BfwRuntimeConfig> bfw;

    /// Per-slot BFW inputs (refreshed every prepare call).
    BfwSlotParams bfw_slot{};

    /// Per-cell ULPI-A C-plane config; must outlive this struct. nullptr = ULPI-A off.
    /// Held by pointer: the config owns vectors, and copying it per UL prepare allocates.
    const UlpiCPlaneConfig *ulpi{};

    [[nodiscard]] bool ulpi_enabled() const noexcept { return ulpi != nullptr && ulpi->enabled(); }

    /// When set, overrides the FAPI sfn field for the ORAN C-plane frameId.
    /// Used by the ULPIA path to supply the real-time ORAN SFN (not the stored TV SFN).
    std::optional<std::uint16_t> sfn_override;

#ifdef SCF_FAPI_10_04
    FapiVersion fapi_version{FapiVersion::Scfv1004}; //!< SCF FAPI version for PDU parsing
#else
    FapiVersion fapi_version{FapiVersion::Scfv1002}; //!< SCF FAPI version for PDU parsing
#endif
    /// When false, skip SRS PDUs after generic header/bounds checks (do not
    /// run SRS-specific size validation or emit SRS C-plane). Default true
    /// preserves existing conversion.
    bool enable_srs{true};
};

namespace details {

/// Validate PRB allocation parameters
[[nodiscard]] ORAN_EXPORT std::error_code validate_prb_allocation(
        std::uint16_t rb_size, std::uint8_t num_of_symbols, std::uint8_t start_symbol_index);

/// Count sections needed for a PRB size
[[nodiscard]] ORAN_EXPORT std::uint16_t count_sections_for_prbs(std::uint16_t rb_size);

/**
 * Parse RA Type 0 bitmap, appending chunks to output vector
 *
 * Scans the bitmap for contiguous runs of set bits, appending each run as a
 * PrbChunk entry. The bitmap is at PRB granularity per SCF FAPI spec
 * (1 bit = 1 PRB, no RBG expansion needed).
 *
 * @param[in] rb_bitmap Raw bitmap bytes (36 bytes, LSB of byte 0 = PRB 0)
 * @param[in] bwp_start BWP start offset to add to PRB indices
 * @param[in] base_chunk Template chunk with common fields (symbol, channel_type, etc.)
 * @param[out] chunks Vector to append PRB chunks into
 * @param[in] pool_name Name used by fail-closed capacity checks (default `"chunks"`)
 * @return Number of chunks appended on success, or error code if limit exceeded
 */
[[nodiscard]] ORAN_EXPORT tl::expected<std::size_t, std::error_code> parse_ra_type0_bitmap(
        std::span<const std::uint8_t> rb_bitmap,
        std::uint16_t bwp_start,
        const PrbChunk &base_chunk,
        std::vector<PrbChunk> &chunks,
        std::string_view pool_name = "chunks");

/**
 * Extract PRB allocation handling RA Type 0/1 with fallback
 *
 * If resource_alloc is 0 (Type 0) and the bitmap contains any set bits,
 * parses the bitmap. Otherwise uses rb_start/rb_size (Type 1 or fallback
 * for incomplete Type 0 implementations like aerial_sdk PUSCH).
 *
 * @param[in] resource_alloc Resource allocation type (0 = bitmap, 1 = contiguous)
 * @param[in] rb_bitmap RA Type 0 bitmap (36 bytes)
 * @param[in] bwp_start BWP start offset
 * @param[in] base_chunk Template chunk with common fields
 * @param[in] rb_start BWP-relative starting PRB for Type 1 / fallback
 * @param[in] rb_size Number of PRBs for Type 1 / fallback
 * @param[out] chunks Vector to append PRB chunks into
 * @param[in] pool_name Name used by fail-closed capacity checks (default `"chunks"`)
 * @return Number of chunks appended on success, or error code on validation failure
 */
[[nodiscard]] ORAN_EXPORT tl::expected<std::size_t, std::error_code> extract_prb_allocation(
        std::uint8_t resource_alloc,
        std::span<const std::uint8_t> rb_bitmap,
        std::uint16_t bwp_start,
        const PrbChunk &base_chunk,
        std::uint16_t rb_start,
        std::uint16_t rb_size,
        std::vector<PrbChunk> &chunks,
        std::string_view pool_name = "chunks");

/// Offset from PUSCH PDU start to rx_beamforming struct.
/// Walks past pdu_bitmap-gated optional sections (including variable-length PTRS).
/// Returns error if any optional section exceeds pdu_config_size.
/// @param[in] payload_ptr      Raw payload pointer (base for offset calculation)
/// @param[in] pdu_offset       Byte offset of the PUSCH PDU within payload_ptr
/// @param[in] pdu_bitmap       PUSCH pdu_bitmap field
/// @param[in] transform_precoding PUSCH transform_precoding field
/// @param[in] pdu_config_size  Total config region size (for bounds checking)
[[nodiscard]] tl::expected<std::size_t, std::error_code> compute_pusch_bf_offset(
        const std::uint8_t *payload_ptr,
        std::size_t pdu_offset,
        std::uint16_t pdu_bitmap,
        std::uint8_t transform_precoding,
        std::size_t pdu_config_size);

} // namespace details

/**
 * Sort PRB chunks and merge contiguous allocations in-place
 *
 * Sorts by (channel_type, beam_id, port_mask, start_symbol_index, rb_start),
 * then merges adjacent chunks that are contiguous in frequency with matching
 * attributes. PRACH chunks are never merged.
 *
 * @param[in,out] chunks PRB chunks to sort and merge
 * @return New count after merging, or error on incompatible port-merge metadata
 */
ORAN_EXPORT [[nodiscard]] tl::expected<std::size_t, std::error_code>
sort_and_merge_prb_chunks(std::span<PrbChunk> chunks);

/**
 * Collapse chunks to single-section mode in place.
 *
 * Non-PRACH chunks are collapsed into one full-bandwidth chunk. PRACH chunks
 * remain unchanged. A zero symbol count derives the time span from the FAPI
 * PDU envelope; otherwise the supplied span is clamped to the slot. An
 * out-of-range start selects the full slot.
 *
 * @param[in,out] chunks Chunks to transform.
 * @param[in] bandwidth Full bandwidth in PRBs.
 * @param[in] span Requested time span; zero symbol count uses the PDU envelope.
 * @return Number of chunks after collapsing.
 */
ORAN_EXPORT [[nodiscard]] std::size_t collapse_to_single_section_mode(
        std::span<PrbChunk> chunks, std::uint16_t bandwidth, SingleSectionSpan span = {});

/**
 * Aggregates contiguous PRBs from UL PDUs in an UL_TTI.request
 *
 * PRBs are considered contiguous and merged into a single chunk if they:
 * 1. Have the same start symbol index (start_symbol_index)
 * 2. Have the same number of symbols (num_of_symbols)
 * 3. Are adjacent in frequency (rb_start + rb_size of one equals rb_start of next)
 * 4. Have the same channel type (PUSCH, PUCCH, SRS - PRACH is never merged)
 *
 * The function extracts PRB allocation information from UL PDUs (PUSCH,
 * PUCCH, SRS, PRACH) in the request, sorts them by channel type, symbol,
 * and frequency, then merges adjacent allocations with matching attributes.
 * SRS PDUs receive generic framing validation but are otherwise skipped when
 * @c config.enable_srs is false. When SCF_FAPI_10_04_SRS is not defined,
 * single-section SRS PDUs are also skipped.
 *
 * The function also validates that for each start_symbol_index, the total
 * number of sections needed does not exceed MAX_CPLANE_SECTIONS (64). If the
 * limit is exceeded, an error is logged and the function returns an error code.
 *
 * @param[in] request UL_TTI.request containing UL PDUs
 * @param[in] body_len Length of message body (from FAPI body_hdr.length or equivalent)
 * @param[in] config OranCPlaneConfig supplying numerology, port-mask config, BFW slot inputs,
 *                   and the SRS conversion policy
 * @param[in] prach_config PRACH configuration (numerology, freqOffset table, Section Type 3
 *            params). Default-constructed config works for PUSCH-only.
 * @param[out] chunks Output PRB chunks (cleared before use). Can use slot_data.chunks directly.
 * @return Error code indicating success or specific error condition
 * @retval OranErrc::Success Operation completed successfully
 * @retval OranErrc::InvalidPrbAllocationRbSizeZero PRB allocation has zero rb_size
 * @retval OranErrc::InvalidPrbAllocationNumSymbolsZero PRB allocation has zero num_of_symbols
 * @retval OranErrc::InvalidPrbAllocationExceedsSlot Symbol allocation exceeds slot boundary
 * @retval OranErrc::TooManySectionsForSymbol Section limit exceeded for a start symbol
 * @retval OranErrc::PduPayloadOutOfBounds PDU parsing exceeded payload bounds
 * @retval OranErrc::InvalidParameter PRACH FD occasion index exceeds configured max
 */
ORAN_EXPORT [[nodiscard]] std::error_code find_contiguous_prb_chunks_ul(
        const scf_fapi_ul_tti_req_t &request,
        std::size_t body_len,
        const OranCPlaneConfig &config,
        const PrachConfig &prach_config,
        std::vector<PrbChunk> &chunks);

/**
 * Convert PRB chunks to C-plane message infos
 *
 * Converts PRB chunks to ORAN C-plane messages. Chunks are grouped by their
 * start_symbol_index, channel_type, beam_id, and port_mask. Each group is
 * converted to one message per antenna port.
 *
 * For UL with PRACH chunks, Section Type 3 messages are generated using
 * prach_config parameters. All other channels use Section Type 1.
 *
 * Section IDs are managed per channel type to avoid collision:
 * - PUSCH/PUCCH/DL: Start from section_ids.section_id (typically 0)
 * - SRS: Start from section_ids.section_id_srs (typically 1024)
 * - PRACH: Start from section_ids.section_id_prach (typically 2048)
 *
 * @param[in] chunks PRB chunks to convert (must be sorted and validated). Can pass slot_data.chunks
 * @param[in] slot_timing Slot timing information (frame, subframe, slot)
 * @param[in] config ORAN configuration (antenna ports, numerology, timing, direction)
 * @param[in] prach_config PRACH configuration (for Section Type 3).
 *            Default-constructed config works for non-PRACH channels.
 * @param[in,out] section_ids Section ID state (persists across calls in same slot)
 * @param[in,out] slot_data Flat pool output container (not cleared, appends to existing data)
 * @return Error code indicating success or specific error condition
 * @retval OranErrc::Success Operation completed successfully
 * @retval OranErrc::InvalidNumAntennaPorts Number of antenna ports is zero
 * @retval OranErrc::SectionIdOverlap Section IDs would overlap between ranges (UL only)
 */
ORAN_EXPORT [[nodiscard]] std::error_code convert_prb_chunks_to_cplane(
        const std::vector<PrbChunk> &chunks,
        const OranSlotTiming &slot_timing,
        const OranCPlaneConfig &config,
        const PrachConfig &prach_config,
        SectionIdState &section_ids,
        CPlaneSlotData &slot_data);

/**
 * Convert FAPI UL_TTI.request to C-plane message infos
 *
 * Processes a complete UL_TTI.request message and converts its PUSCH, PUCCH,
 * PRACH, and enabled SRS PDUs to their corresponding C-plane messages. SRS
 * PDUs are skipped when @c config.enable_srs is false. When SCF_FAPI_10_04_SRS
 * is not defined, single-section SRS PDUs are also skipped.
 * The output container is cleared before processing. Caller should pre-allocate
 * with reserve() for best performance.
 *
 * Uses slot_data.chunks internally as working buffer for PRB chunks.
 *
 * @param[in] request FAPI UL_TTI.request structure
 * @param[in] body_len Length of message body (from FAPI body_hdr.length or equivalent)
 * @param[in] config ORAN configuration and SRS conversion policy
 *                   (direction field ignored, always UL)
 * @param[in] prach_config PRACH configuration (frequency offsets, timing parameters)
 * @param[out] slot_data Output container with messages and sections (cleared before use)
 * @return Error code indicating success or specific error condition
 * @retval OranErrc::Success Operation completed successfully
 * @retval OranErrc::InvalidNumAntennaPorts Number of antenna ports is zero
 * @retval OranErrc::InvalidPrbAllocationRbSizeZero PRB allocation has zero rb_size
 * @retval OranErrc::InvalidPrbAllocationNumSymbolsZero PRB allocation has zero num_of_symbols
 * @retval OranErrc::InvalidPrbAllocationExceedsSlot Symbol allocation exceeds slot boundary
 * @retval OranErrc::TooManySectionsForSymbol Section limit exceeded for a start symbol
 * @retval OranErrc::PduPayloadOutOfBounds PDU parsing exceeded payload bounds
 * @retval OranErrc::InvalidParameter PRACH FD occasion index exceeds configured max
 */
ORAN_EXPORT [[nodiscard]] std::error_code convert_ul_tti_request_to_cplane(
        const scf_fapi_ul_tti_req_t &request,
        std::size_t body_len,
        const OranCPlaneConfig &config,
        const PrachConfig &prach_config,
        CPlaneSlotData &slot_data);

/**
 * Aggregates contiguous PRBs from PDUs in a DL_TTI.request and UL_DCI.request
 *
 * Extracts and merges PRB allocations from PDSCH, CSI-RS, SSB, and PDCCH PDUs.
 * PDCCH from UL_DCI.request (which carries DCI for UL grants) is combined with
 * DL C-Plane processing since PDCCH is transmitted on the downlink.
 * Chunks are merged only within the same channel type with matching beam_id,
 * port_mask, and re_mask.
 *
 * @param[in] dl_request DL_TTI.request containing DL PDUs
 * @param[in] dl_body_len Length of DL_TTI message body
 * @param[in] ul_dci_request UL_DCI.request structure (PDCCH for UL grants)
 * @param[in] ul_dci_body_len Length of UL_DCI message body
 * @param[in] config C-plane configuration (port mask, precoding)
 * @param[in] ssb_case SSB case for symbol calculation (from cell config)
 * @param[in] ssb_subcarrier_spacing SSB/common SCS for f0 normalization
 * @param[in] ssb_l_max Maximum SSB blocks per half-frame (4, 8, or 64)
 * @param[out] pdsch_chunks PDSCH-only chunks before merge (for modcomp section building)
 * @param[out] chunks Output PRB chunks (cleared before use). Can use slot_data.chunks directly.
 * @return Error code indicating success or specific error condition
 */
ORAN_EXPORT [[nodiscard]] std::error_code find_contiguous_prb_chunks_dl(
        const scf_fapi_dl_tti_req_t &dl_request,
        std::size_t dl_body_len,
        const scf_fapi_ul_dci_t &ul_dci_request,
        std::size_t ul_dci_body_len,
        const OranCPlaneConfig &config,
        SsbCase ssb_case,
        SubcarrierSpacing ssb_subcarrier_spacing,
        std::uint8_t ssb_l_max,
        std::vector<PrbChunk> &pdsch_chunks,
        std::vector<PrbChunk> &chunks);

/**
 * Convert FAPI DL_TTI.request and UL_DCI.request to C-plane message infos
 *
 * Processes a complete DL_TTI.request message and UL_DCI.request message and
 * converts all contained PDUs (PDSCH, CSI-RS, SSB, PDCCH) to their corresponding
 * C-plane messages. PDCCH from UL_DCI is combined with DL C-Plane since PDCCH
 * is transmitted on the downlink. The output container is cleared before processing.
 *
 * Uses slot_data.chunks internally as working buffer for PRB chunks.
 *
 * @param[in] dl_request FAPI DL_TTI.request structure
 * @param[in] dl_body_len Length of DL_TTI message body
 * @param[in] ul_dci_request FAPI UL_DCI.request structure (PDCCH for UL grants)
 * @param[in] ul_dci_body_len Length of UL_DCI message body
 * @param[in] config ORAN configuration (direction field ignored, always DL)
 * @param[in] ssb_case SSB case for symbol calculation
 * @param[in] ssb_subcarrier_spacing SSB/common SCS for f0 normalization
 * @param[in] ssb_l_max Maximum SSB blocks per half-frame
 * @param[out] slot_data Output container with messages and sections (cleared before use)
 * @return Error code indicating success or specific error condition
 */
ORAN_EXPORT [[nodiscard]] std::error_code convert_dl_tti_request_to_cplane(
        const scf_fapi_dl_tti_req_t &dl_request,
        std::size_t dl_body_len,
        const scf_fapi_ul_dci_t &ul_dci_request,
        std::size_t ul_dci_body_len,
        const OranCPlaneConfig &config,
        SsbCase ssb_case,
        SubcarrierSpacing ssb_subcarrier_spacing,
        std::uint8_t ssb_l_max,
        CPlaneSlotData &slot_data);

/// Per-PDU inputs for calculate_port_mask()
struct ORAN_EXPORT PortMaskParams final {
    ChannelType channel{};                                   //!< Channel type (PDSCH, PDCCH, etc.)
    RuSectionMode section_mode{RuSectionMode::MultiSection}; //!< RU section mode
    std::uint16_t num_antenna_ports{}; //!< System antenna port count (e.g. 16 for 16TR)
    PortMaskConfig config{};           //!< Cell-level flags

    // Beamforming (DL non-PDSCH: PDCCH, SSB, CSI-RS)
    std::uint8_t num_digital_bf_streams{}; //!< dig_bf_interfaces from FAPI PDU

    // PDSCH-specific
    std::uint16_t
            dmrs_ports{}; //!< Raw FAPI field: bits 0-11 = port bitmask, bit 15 = extended range
    std::uint8_t scid{};  //!< Scrambling ID (0 or 1)
    std::uint16_t rnti{}; //!< UE RNTI (0xFFFF = SI-RNTI)
    std::uint8_t num_layers{}; //!< Number of MIMO layers

    // Precoding: caller pre-resolves from PmiConfig::get_port_count(pmi_idx).
    // 0 = precoding disabled, unavailable, or PMI not found.
    std::uint8_t num_precoding_ports{};      //!< nPorts from PM weight table (0 = inactive)
    bool precoding_fallback_without_ports{}; //!< PMI path attempted but no ports resolved

    // CSI-RS fallback (when neither bf nor precoding)
    std::uint8_t csirs_num_ports{}; //!< num_ports from CSI-RS RRC config
};

/// DMRS-based port mask from raw FAPI dmrs_ports field.
/// Extracts bit 15 (extended range) internally -- caller passes the raw FAPI field directly.
[[nodiscard]] constexpr std::uint64_t
calculate_dmrs_port_mask(const std::uint16_t dmrs_ports, const std::uint8_t scid) noexcept {
    constexpr std::uint16_t PORT_BITS_MASK = 0x0FFFU;
    constexpr unsigned EXTENDED_RANGE_BIT = 15U;
    constexpr unsigned SCID_SHIFT = 8U;
    constexpr unsigned EXTENDED_RANGE_SHIFT = 16U;

    const auto port_bmsk =
            static_cast<unsigned>(dmrs_ports) & static_cast<unsigned>(PORT_BITS_MASK);
    const auto extended_range = (static_cast<unsigned>(dmrs_ports) >> EXTENDED_RANGE_BIT) & 0x01U;
    return (static_cast<std::uint64_t>(port_bmsk) << (static_cast<unsigned>(scid) * SCID_SHIFT))
           << (EXTENDED_RANGE_SHIFT * extended_range);
}

/// Calculate port mask for any channel type
/// @param[in] params Per-PDU port mask parameters
/// @return Port mask (uint64 bitmask of active antenna ports) on success, std::error_code on
/// failure
[[nodiscard]] ORAN_EXPORT tl::expected<std::uint64_t, std::error_code>
calculate_port_mask(const PortMaskParams &params) noexcept;

/// Find end of a contiguous run of symbols with the same DMRS state.
/// @param[in] bitmap 14-bit DMRS symbol bitmap
/// @param[in] run_start Start position to scan from
/// @param[in] end End position (exclusive)
/// @return Position where the run ends
[[nodiscard]] ORAN_EXPORT std::uint8_t
find_dmrs_run_end(std::uint16_t bitmap, std::uint8_t run_start, std::uint8_t end) noexcept;

/// Split PDSCH chunks by DMRS symbol presence after sort/merge.
/// Callers must pre-reserve capacity (production: `CPlaneSlotData::reserve`;
/// tests: explicit `chunks.reserve(...)`). Hot-path appends are fail-closed.
/// @param[in,out] chunks PDSCH chunks to split (modified in place)
/// @return Error code on failure, empty on success
[[nodiscard]] ORAN_EXPORT std::error_code split_pdsch_chunks_by_dmrs(std::vector<PrbChunk> &chunks);

/// Result of building a modulation compression SE5 extension
struct ORAN_EXPORT ModCompBuildResult final {
    oran_cmsg_ext_hdr ext5_hdr{};                        //!< Extension common header (ef + extType)
    ModCompExt5Wire ext5_wire{};                         //!< SE5 body in network byte order
    OranCPlaneSectionInfo::ModCompScalingInfo scaling{}; //!< GPU-side scaling values
};

/// Build modulation compression SE5 extension from a PrbChunk.
/// Handles three cases: non-muxed DMRS, muxed DMRS+data, single-modulation.
/// @param[in] chunk PRB chunk with modcomp fields populated
/// @param[in] bw_scaler Bandwidth scaler (1/sqrt(num_prb*12))
/// @return ModCompBuildResult on success, error code on failure
[[nodiscard]] ORAN_EXPORT tl::expected<ModCompBuildResult, std::error_code>
build_modcomp_ext5(const PrbChunk &chunk, float bw_scaler);

} // namespace aerial::oran

WISE_ENUM_ADAPT(aerial::oran::MimoMode, Regular, MassiveMimo)

/// @cond HIDE_FROM_DOXYGEN
// cppcheck-suppress functionStatic
template <> struct fmt::formatter<aerial::oran::PortMaskConfig> {
    /**
     * Accept an empty format spec; no format options are supported.
     *
     * @param[in] ctx Format parse context.
     * @return Iterator to the end of the parsed spec.
     */
    static constexpr auto parse(fmt::format_parse_context &ctx) { return ctx.begin(); }

    /**
     * Format a PortMaskConfig as `aerial::oran::PortMaskConfig(bf=..., precoding=..., ...)`.
     *
     * @param[in] obj Value to format.
     * @param[in,out] ctx Format context.
     * @return Output iterator past the last character written.
     */
    template <typename FormatContext>
    auto format(const aerial::oran::PortMaskConfig &obj, FormatContext &ctx) const
            -> decltype(ctx.out()) {
        return fmt::format_to(
                ctx.out(),
                "aerial::oran::PortMaskConfig("
                "bf={}, precoding={}, mimo_mode={}, ul_ports={}, dl_ports={}, prach_ports={}, "
                "srs_ports={}"
                ")",
                obj.bf_enabled,
                obj.precoding_enabled,
                wise_enum::to_string(obj.mimo_mode),
                obj.num_ul_ports,
                obj.num_dl_ports,
                obj.num_prach_ports,
                obj.num_srs_ports);
    }
};
/// @endcond

#endif // AERIAL_ORAN_FAPI_TO_CPLANE_HPP
