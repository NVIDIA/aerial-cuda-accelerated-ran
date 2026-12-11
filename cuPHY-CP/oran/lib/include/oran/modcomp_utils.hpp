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

#ifndef AERIAL_ORAN_MODCOMP_UTILS_HPP
#define AERIAL_ORAN_MODCOMP_UTILS_HPP

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <utility>

#include <tl/expected.hpp>
#include <wise_enum.h>

#include "oran/oran_export.hpp"

namespace aerial::oran {

// ============================================================================
// Enums
// ============================================================================

/// QAM order (cuPHY convention: log2 of constellation size)
enum class [[nodiscard]] QamOrder : std::uint8_t {
    Bpsk = 1,     //!< BPSK (2-QAM)
    Qpsk = 2,     //!< QPSK (4-QAM)
    Qam16 = 4,    //!< 16-QAM
    Qam64 = 6,    //!< 64-QAM
    Qam256 = 8,   //!< 256-QAM
    Qam1024 = 10, //!< 1024-QAM
};

/// Modulation compression error codes
enum class [[nodiscard]] ModCompError : std::uint8_t {
    InvalidQamOrder, //!< Unrecognized QAM order or FAPI modulation order
    ScaleOutOfRange, //!< Scale value not in (0, 1) for encoding
};

/// User data compression method (O-RAN fronthaul)
enum class [[nodiscard]] CompressionMethod : std::uint8_t {
    None = 0,                      //!< No compression
    BlockFloatingPoint = 1,        //!< Block floating point
    BlockScaling = 2,              //!< Block scaling
    ULaw = 3,                      //!< mu-law
    ModulationCompression = 4,     //!< Modulation compression
    BfpSelectiveReSending = 5,     //!< BFP with selective RE sending
    ModCompSelectiveReSending = 6, //!< Modulation compression with selective RE sending
};

/// DMRS modulation compression configuration
/// Encodes muxed/non-muxed × common/non-common in one value.
/// Stored on PrbChunk, survives sort/merge, consumed by DMRS split.
enum class [[nodiscard]] DmrsModcompConfig : std::uint8_t {
    None = 0,              //!< No DMRS splitting (non-PDSCH or modcomp disabled)
    MuxedCommon = 1,       //!< nDmrsCdmGrpsNoData == 1, common ports (RE mask 0xAAA)
    MuxedNonCommon = 2,    //!< nDmrsCdmGrpsNoData == 1, non-common ports (RE mask 0x555)
    NonMuxedCommon = 3,    //!< nDmrsCdmGrpsNoData > 1, common ports (RE mask 0xAAA)
    NonMuxedNonCommon = 4, //!< nDmrsCdmGrpsNoData > 1, non-common ports (RE mask 0x555)
};

// ============================================================================
// Constants
// ============================================================================

/// Maximum modulation compression sections per PRB (O-RAN FH CUS 7.7.5.5, SE5 carries exactly 2)
inline constexpr std::uint8_t MAX_MODCOMP_SECTIONS = 2;

/// Default constellation shift flag (1 = shifted)
inline constexpr std::uint8_t DEFAULT_CSF = 1;

/// BPSK constellation shift flag (0 = unshifted)
inline constexpr std::uint8_t BPSK_CSF = 0;

// ============================================================================
// Structs
// ============================================================================

/// Result of constellation shift flag determination
struct CsfResult final {
    std::uint8_t csf_prev{}; //!< Updated CSF for previous section (0 or 1)
    std::uint8_t csf_curr{}; //!< CSF for current section (0 or 1)
    bool prev_modified{};    //!< Whether prev section's CSF was changed
};

/// Parameters for one modulation compression section in SE5
struct ModCompSectionParams final {
    std::uint16_t re_mask{};      //!< 12-bit RE mask (mcScaleReMask)
    std::uint16_t scale_offset{}; //!< 15-bit encoded modCompScaler (mcScaleOffset)
    std::uint8_t csf{};           //!< Constellation shift flag (0 or 1)
};

/// Computed modulation compression section result
struct ModCompSectionResult final {
    float scaling_value{};        //!< Raw beta * QAM_SCALER (for GPU)
    std::uint16_t scale_offset{}; //!< 15-bit encoded wire format (for SE5)
    std::uint8_t iq_width{};      //!< Bits per I/Q component
};

/// SE5 extension body stored in network byte order (O-RAN FH CUS 7.7.5.5).
/// Replaces oran_cmsg_sect_ext_type_5 (which uses C bitfields requiring a
/// runtime byte-swap at serialization). This struct packs fields into big-endian order
/// at populate time, so copy_extension_5() is a single memcpy with no byte-swap.
///
/// Wire layout (bytes 0-10, big-endian bit numbering within the 64-bit field):
///   byte 0:      extLen (uint8_t)
///   bytes 1-8:   64-bit field:
///     [63:52] mcScaleReMask_1   (12 bits)
///     [51]    csf_1             (1 bit)
///     [50:36] mcScaleOffset_1   (15 bits)
///     [35:24] mcScaleReMask_2   (12 bits)
///     [23]    csf_2             (1 bit)
///     [22:8]  mcScaleOffset_2   (15 bits)
///     [7:0]   zero_padding      (8 bits)
///   bytes 9-10:  extra_zero_padding (uint16_t)
// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)
struct ModCompExt5Wire final {
    static constexpr std::size_t SIZE = 11;          //!< Total wire size in bytes
    static constexpr std::size_t BITFIELD_BYTES = 8; //!< Packed bitfield payload size
    static constexpr std::size_t PADDING_BYTES = 2;  //!< Trailing zero padding size

    std::uint8_t ext_len{}; //!< extLen in 32-bit words // NOLINT(readability-identifier-naming)
    std::array<std::uint8_t, BITFIELD_BYTES> data{};         //!< 64-bit field in network byte order
    std::array<std::uint8_t, PADDING_BYTES> extra_padding{}; //!< trailing zero padding

    /// Populate a single-section SE5 extension, packing directly into network byte order.
    /// @param[in] section1 Modcomp section parameters
    void populate(const ModCompSectionParams &section1) noexcept { pack(section1, std::nullopt); }

    /// Populate a dual-section SE5 extension, packing directly into network byte order.
    /// @param[in] section1 First section parameters
    /// @param[in] section2 Second section parameters
    void
    populate(const ModCompSectionParams &section1, const ModCompSectionParams &section2) noexcept {
        pack(section1, section2);
    }

    /// Extract section parameters from the network-order representation.
    /// @return Pair of (section1, section2) parameters decoded from wire format
    [[nodiscard]] std::pair<ModCompSectionParams, ModCompSectionParams> extract() const noexcept {
        const auto val = static_cast<std::uint64_t>(data[0]) << 56U |
                         static_cast<std::uint64_t>(data[1]) << 48U |
                         static_cast<std::uint64_t>(data[2]) << 40U |
                         static_cast<std::uint64_t>(data[3]) << 32U |
                         static_cast<std::uint64_t>(data[4]) << 24U |
                         static_cast<std::uint64_t>(data[5]) << 16U |
                         static_cast<std::uint64_t>(data[6]) << 8U |
                         static_cast<std::uint64_t>(data[7]);

        return {
                ModCompSectionParams{
                        .re_mask = static_cast<std::uint16_t>((val >> 52U) & 0xFFFU),
                        .scale_offset = static_cast<std::uint16_t>((val >> 36U) & 0x7FFFU),
                        .csf = static_cast<std::uint8_t>((val >> 51U) & 1U)},
                ModCompSectionParams{
                        .re_mask = static_cast<std::uint16_t>((val >> 24U) & 0xFFFU),
                        .scale_offset = static_cast<std::uint16_t>((val >> 8U) & 0x7FFFU),
                        .csf = static_cast<std::uint8_t>((val >> 23U) & 1U)},
        };
    }

private:
    /// Shared packing helper for single- and dual-section populate overloads.
    void
    pack(const ModCompSectionParams &section1,
         const std::optional<ModCompSectionParams> section2) noexcept {
        ext_len = (SIZE + 3) / 4; // extLen in 32-bit words

        // Pack into a uint64_t in big-endian bit layout, then store big-endian.
        auto val = static_cast<std::uint64_t>(section1.re_mask & 0xFFFU) << 52U |
                   static_cast<std::uint64_t>(section1.csf & 1U) << 51U |
                   static_cast<std::uint64_t>(section1.scale_offset & 0x7FFFU) << 36U;

        if (section2.has_value()) {
            val |= static_cast<std::uint64_t>(section2->re_mask & 0xFFFU) << 24U |
                   static_cast<std::uint64_t>(section2->csf & 1U) << 23U |
                   static_cast<std::uint64_t>(section2->scale_offset & 0x7FFFU) << 8U;
        }

        // Store as big-endian bytes
        data[0] = static_cast<std::uint8_t>(val >> 56U);
        data[1] = static_cast<std::uint8_t>(val >> 48U);
        data[2] = static_cast<std::uint8_t>(val >> 40U);
        data[3] = static_cast<std::uint8_t>(val >> 32U);
        data[4] = static_cast<std::uint8_t>(val >> 24U);
        data[5] = static_cast<std::uint8_t>(val >> 16U);
        data[6] = static_cast<std::uint8_t>(val >> 8U);
        data[7] = static_cast<std::uint8_t>(val);

        extra_padding[0] = 0;
        extra_padding[1] = 0;
    }
};

static_assert(
        sizeof(ModCompExt5Wire) == ModCompExt5Wire::SIZE,
        "ModCompExt5Wire must be exactly 11 bytes");
// Cross-check with SDK struct is in cplane_types.hpp (which includes both headers).
// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

// ============================================================================
// Constexpr functions (inline implementations)
// ============================================================================

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

/**
 * Convert QamOrder to FAPI modulation order
 * @param[in] qam QAM order enum
 * @return FAPI modulation order (1=BPSK, 2=QPSK, 4=16QAM, 6=64QAM, 8=256QAM, 10=1024QAM)
 */
[[nodiscard]] constexpr std::uint8_t qam_order_to_fapi(const QamOrder qam) noexcept {
    return static_cast<std::uint8_t>(qam);
}

/**
 * Get IQ width (bits per I or Q component) for modulation compression
 * @param[in] qam QAM order
 * @return Bits per I or Q component
 */
[[nodiscard]] constexpr std::uint8_t get_modcomp_iq_width(const QamOrder qam) noexcept {
    switch (qam) {
    case QamOrder::Bpsk:
        return 2;
    case QamOrder::Qpsk:
        return 1;
    case QamOrder::Qam16:
        return 2;
    case QamOrder::Qam64:
        return 3;
    case QamOrder::Qam256:
        return 4;
    case QamOrder::Qam1024:
        return 5;
    }
    return 0;
}

/**
 * Get constellation shift flag for a single-section modulation compression SE5.
 * @param[in] qam QAM order
 * @return BPSK_CSF for BPSK, DEFAULT_CSF otherwise
 */
[[nodiscard]] constexpr std::uint8_t get_single_section_csf(const QamOrder qam) noexcept {
    return qam == QamOrder::Bpsk ? BPSK_CSF : DEFAULT_CSF;
}

/**
 * Get bits per RE (IQ pair) for modulation compression
 * @param[in] qam QAM order
 * @return Bits per RE (2 * IQ width)
 */
[[nodiscard]] constexpr std::uint8_t get_modcomp_bits_per_re(const QamOrder qam) noexcept {
    return static_cast<std::uint8_t>(2 * get_modcomp_iq_width(qam));
}

/**
 * Get 3GPP constellation normalization factor for a QAM order
 * @param[in] qam QAM order
 * @return Constellation scaler
 */
[[nodiscard]] constexpr float get_qam_constellation_scaler(const QamOrder qam) noexcept {
    switch (qam) {
    case QamOrder::Bpsk:
    case QamOrder::Qpsk:
        return 1.0F;
    case QamOrder::Qam16:
        return 0.89442719F; // 4/sqrt(20)
    case QamOrder::Qam64:
        return 0.87287156F; // 8/sqrt(84)
    case QamOrder::Qam256:
        return 0.86772184F; // 16/sqrt(340)
    case QamOrder::Qam1024:
        return 0.86644858F; // 32/sqrt(1364)
    }
    return 1.0F;
}

/**
 * Decode 16-bit modCompScaler to float
 *
 * Format: bits[14:11] = 4-bit exponent, bits[10:0] = 11-bit mantissa.
 * Value = mantissa / (2048 << exponent).
 *
 * @param[in] encoded 16-bit encoded modCompScaler
 * @return Decoded float value
 */
[[nodiscard]] constexpr float decode_modcomp_scaler(const std::uint16_t encoded) noexcept {
    const auto exponent = (static_cast<unsigned>(encoded) >> 11U) & 0xFU;
    const auto mantissa = static_cast<unsigned>(encoded) & 0x7FFU;
    return static_cast<float>(mantissa) / static_cast<float>(2048U << exponent);
}

/**
 * Encode udCompHdr byte from IQ width and compression method
 * @param[in] iq_width IQ sample bit width (upper nibble)
 * @param[in] method Compression method (lower nibble)
 * @return Encoded byte
 */
[[nodiscard]] constexpr std::uint8_t
encode_ud_comp_hdr(const std::uint8_t iq_width, const CompressionMethod method) noexcept {
    return static_cast<std::uint8_t>(
            (static_cast<unsigned>(iq_width) << 4U) | static_cast<unsigned>(method));
}

/**
 * Decode udCompHdr byte to IQ width and compression method
 * @param[in] hdr Encoded udCompHdr byte
 * @return Pair of {iq_width, compression_method}
 */
[[nodiscard]] constexpr std::pair<std::uint8_t, CompressionMethod>
decode_ud_comp_hdr(const std::uint8_t hdr) noexcept {
    return {static_cast<std::uint8_t>(hdr >> 4U), static_cast<CompressionMethod>(hdr & 0x0FU)};
}

/**
 * Check if a compression method is modulation compression
 * @param[in] method Compression method
 * @return true if modulation compression
 */
[[nodiscard]] constexpr bool is_modulation_compression(const CompressionMethod method) noexcept {
    return method == CompressionMethod::ModulationCompression ||
           method == CompressionMethod::ModCompSelectiveReSending;
}

/**
 * Calculate compressed PRB size in bytes
 * @param[in] iq_width Bits per I/Q component
 * @return Bytes per compressed PRB (12 REs * 2 components * iq_width bits / 8)
 */
[[nodiscard]] constexpr std::uint8_t
calculate_modcomp_prb_size_bytes(const std::uint8_t iq_width) noexcept {
    return static_cast<std::uint8_t>(iq_width * 3);
}

/**
 * Construct DmrsModcompConfig from FAPI fields
 * @param[in] muxed true if nDmrsCdmGrpsNoData == 1 (DMRS muxed with data in same REs)
 * @param[in] common_ports true if DMRS ports include common ports (dmrs_ports & 0x33) != 0
 * @return DmrsModcompConfig enum value
 */
[[nodiscard]] constexpr DmrsModcompConfig
make_dmrs_modcomp_config(const bool muxed, const bool common_ports) noexcept {
    if (muxed) {
        return common_ports ? DmrsModcompConfig::MuxedCommon : DmrsModcompConfig::MuxedNonCommon;
    }
    return common_ports ? DmrsModcompConfig::NonMuxedCommon : DmrsModcompConfig::NonMuxedNonCommon;
}

/**
 * Check if DMRS config indicates muxed DMRS+data (nDmrsCdmGrpsNoData == 1)
 * @param[in] config DMRS modcomp configuration
 * @return true if muxed
 */
[[nodiscard]] constexpr bool is_dmrs_muxed(const DmrsModcompConfig config) noexcept {
    return config == DmrsModcompConfig::MuxedCommon || config == DmrsModcompConfig::MuxedNonCommon;
}

/**
 * Get DMRS RE mask from modcomp config
 * @param[in] config DMRS modcomp configuration
 * @return 12-bit DMRS RE mask (0x0AAA for common, 0x0555 for non-common, 0 for None)
 */
[[nodiscard]] constexpr std::uint16_t get_dmrs_re_mask(const DmrsModcompConfig config) noexcept {
    switch (config) {
    case DmrsModcompConfig::MuxedCommon:
    case DmrsModcompConfig::NonMuxedCommon:
        return 0x0AAA; // odd-numbered bit positions: 1,3,5,7,9,11
    case DmrsModcompConfig::MuxedNonCommon:
    case DmrsModcompConfig::NonMuxedNonCommon:
        return 0x0555; // even-numbered bit positions: 0,2,4,6,8,10
    case DmrsModcompConfig::None:
        return 0;
    }
    return 0;
}

/**
 * Get data RE mask (complement of DMRS mask within 12-bit range)
 * @param[in] dmrs_re_mask DMRS RE mask
 * @return Data RE mask
 */
[[nodiscard]] constexpr std::uint16_t get_data_re_mask(const std::uint16_t dmrs_re_mask) noexcept {
    return static_cast<std::uint16_t>(~static_cast<unsigned>(dmrs_re_mask) & 0x0FFFU);
}

/**
 * Calculate max IQ width across two sections
 * @param[in] width_a IQ width of first section
 * @param[in] width_b IQ width of second section
 * @return Maximum IQ width
 */
[[nodiscard]] constexpr std::uint8_t
calculate_max_iq_width(const std::uint8_t width_a, const std::uint8_t width_b) noexcept {
    return std::max(width_a, width_b);
}

/**
 * Compute SSB beta from FAPI beta_pss field
 *
 * Enumerated: beta_pss=0 -> 1.0 (0 dB), beta_pss=1 -> ~1.4125 (3 dB).
 *
 * @param[in] beta_pss FAPI SSB beta_pss value
 * @return Linear amplitude scale factor
 */
[[nodiscard]] constexpr float compute_ssb_beta(const std::uint8_t beta_pss) noexcept {
    if (beta_pss == 1) {
        return 1.4125375F; // pow(10, 3.0/20.0)
    }
    return 1.0F;
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

// ============================================================================
// Non-constexpr function declarations
// ============================================================================

/**
 * Convert FAPI modulation order to QamOrder
 * @param[in] fapi_mod_order FAPI modulation order (1=BPSK, 2=QPSK, 4=16QAM, 6=64QAM, 8=256QAM)
 * @return QamOrder on success, ModCompError::InvalidQamOrder on failure
 */
[[nodiscard]] ORAN_EXPORT tl::expected<QamOrder, ModCompError>
qam_order_from_fapi(std::uint8_t fapi_mod_order) noexcept;

/**
 * Calculate bandwidth scaler for modulation compression
 * @param[in] num_prb Number of PRBs (0 returns 0.0)
 * @return 1.0 / sqrt(num_prb * 12), or 0.0 if num_prb is 0
 */
[[nodiscard]] ORAN_EXPORT float calculate_bandwidth_scaler(std::uint16_t num_prb) noexcept;

/**
 * Calculate raw modulation compression scaling value (for GPU kernel)
 * @param[in] beta Linear amplitude scale from FAPI power control
 * @param[in] qam QAM order
 * @return beta * constellation_scaler(qam)
 */
[[nodiscard]] ORAN_EXPORT float calculate_modcomp_scaling_value(float beta, QamOrder qam) noexcept;

/**
 * Encode float scale to 16-bit modCompScaler wire format
 *
 * Uses 4-bit exponent + 11-bit mantissa with neighboring-exponent search
 * for best approximation.
 *
 * @param[in] scale Float in (0, 1)
 * @return Encoded 16-bit value, or ModCompError::ScaleOutOfRange
 */
[[nodiscard]] ORAN_EXPORT tl::expected<std::uint16_t, ModCompError>
encode_modcomp_scaler(float scale) noexcept;

/**
 * Determine constellation shift flags for two modcomp sections
 * @param[in] prev_iq_width IQ width of previous section
 * @param[in] curr_iq_width IQ width of current section
 * @param[in] prev_csf Current CSF of previous section
 * @param[in] is_first_section true if this is the first section
 * @return CsfResult with updated CSF values
 */
[[nodiscard]] ORAN_EXPORT CsfResult determine_csf(
        std::uint8_t prev_iq_width,
        std::uint8_t curr_iq_width,
        std::uint8_t prev_csf,
        bool is_first_section) noexcept;

/**
 * Compute PDSCH beta from FAPI power control fields
 *
 * Formula: 10^(((pco - 8) + (pco_ss - 1) * 3) / 20)
 *
 * @param[in] power_control_offset FAPI power_control_offset
 * @param[in] power_control_offset_ss FAPI power_control_offset_ss
 * @return Linear amplitude scale factor
 */
[[nodiscard]] ORAN_EXPORT float compute_pdsch_beta(
        std::uint8_t power_control_offset, std::uint8_t power_control_offset_ss) noexcept;

/**
 * Compute PDCCH beta from FAPI power control field
 *
 * Formula: 10^((pco_ss - 1) * 3 / 20)
 *
 * @param[in] power_control_offset_ss FAPI power_control_offset_ss
 * @return Linear amplitude scale factor
 */
[[nodiscard]] ORAN_EXPORT float compute_pdcch_beta(std::uint8_t power_control_offset_ss) noexcept;

/**
 * Compute CSI-RS beta from FAPI power control field
 *
 * Same formula as PDCCH: 10^((pco_ss - 1) * 3 / 20)
 *
 * @param[in] power_control_offset_ss FAPI power_control_offset_ss
 * @return Linear amplitude scale factor
 */
[[nodiscard]] ORAN_EXPORT float compute_csirs_beta(std::uint8_t power_control_offset_ss) noexcept;

/**
 * Compute all modulation compression parameters for one section
 *
 * Combines: constellation scaler -> scaling value -> encode scaler -> IQ width.
 *
 * @param[in] beta Linear amplitude scale from FAPI power control
 * @param[in] qam QAM order
 * @param[in] bw_scaler Bandwidth scaler (1/sqrt(num_prb*12))
 * @return ModCompSectionResult on success, ModCompError on failure
 */
[[nodiscard]] ORAN_EXPORT tl::expected<ModCompSectionResult, ModCompError>
compute_modcomp_section(float beta, QamOrder qam, float bw_scaler) noexcept;

} // namespace aerial::oran

// Enable wise_enum reflection (at global namespace scope for ADL)
WISE_ENUM_ADAPT(aerial::oran::QamOrder, Bpsk, Qpsk, Qam16, Qam64, Qam256, Qam1024)
WISE_ENUM_ADAPT(aerial::oran::ModCompError, InvalidQamOrder, ScaleOutOfRange)
WISE_ENUM_ADAPT(
        aerial::oran::CompressionMethod,
        None,
        BlockFloatingPoint,
        BlockScaling,
        ULaw,
        ModulationCompression,
        BfpSelectiveReSending,
        ModCompSelectiveReSending)
WISE_ENUM_ADAPT(
        aerial::oran::DmrsModcompConfig,
        None,
        MuxedCommon,
        MuxedNonCommon,
        NonMuxedCommon,
        NonMuxedNonCommon)

#endif // AERIAL_ORAN_MODCOMP_UTILS_HPP
