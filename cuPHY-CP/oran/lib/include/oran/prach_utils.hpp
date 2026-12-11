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

#ifndef AERIAL_ORAN_PRACH_UTILS_HPP
#define AERIAL_ORAN_PRACH_UTILS_HPP

#include <array>
#include <cstdint>
#include <string>

#include <scf_5g_fapi.h>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <tl/expected.hpp>
#include <wise_enum.h>

#include "oran/numerology.hpp"
#include "oran/oran_export.hpp"

namespace aerial::oran {

/// Maximum number of PRACH FD occasions (from 3GPP spec)
inline constexpr std::uint8_t MAX_PRACH_FD_OCCASIONS = 8;

/// PRACH configuration for C-plane generation
struct ORAN_EXPORT PrachConfig final {
    std::uint8_t mu{}; //!< Cell numerology (0-4)

    /// PRACH freqOffset table (indexed by FD occasion from pdu->num_ra)
    std::array<std::int32_t, MAX_PRACH_FD_OCCASIONS> prach_freq_offsets{};
    std::uint8_t num_prach_fd_occasions{}; //!< Number of valid freqOffset entries

    /// Section Type 3 timing parameters
    std::uint16_t sect3_time_offset{};    //!< From M-plane/cell config
    std::uint8_t sect3_frame_structure{}; //!< (fft_exponent << 4) | mu
    std::uint16_t sect3_cp_length{};      //!< CP length in samples (typically 0)
};

/// PRACH error codes
enum class [[nodiscard]] PrachError : std::uint8_t {
    InvalidFormat,    //!< PRACH format index out of range (must be 0-13)
    InvalidNumerology //!< Numerology (mu) out of supported range
};

/// PRACH format information (layout optimized for minimal padding)
struct PrachFormatInfo final {
    std::uint16_t preamble_length{}; //!< L_RA (839 or 139)
    std::uint8_t num_symbols{};      //!< Duration in OFDM symbols
    std::uint8_t filter_index{};     //!< O-RAN filterIndex value (1, 2, or 3)
    std::uint32_t prach_scs_hz{};    //!< PRACH subcarrier spacing in Hz
};

/// Input parameters for PRACH PRB calculation
struct PrachPrbParams final {
    std::uint8_t prach_format{}; //!< FAPI prach_format value (0-13)
    std::uint8_t mu{};           //!< Cell numerology (0-4)
};

/**
 * Get PRACH format information from FAPI prach_format field
 *
 * @param[in] prach_format FAPI prach_format value (0-13)
 * @return PrachFormatInfo on success, PrachError::InvalidFormat if format is unknown
 */
[[nodiscard]] ORAN_EXPORT tl::expected<PrachFormatInfo, PrachError>
get_prach_format_info(std::uint8_t prach_format) noexcept;

/**
 * Calculate number of PRBs occupied by PRACH
 *
 * Formula: ceil((L_RA / 12) * (delta_f_RA / delta_f))
 *
 * @note The mu (numerology) parameter is clamped to the valid range [0,4]
 *       rather than validated. Out-of-range mu values use 240 kHz SCS.
 *
 * @param[in] params PRACH PRB calculation parameters
 * @return Number of PRBs on success, PrachError::InvalidFormat if prach_format
 *         is out of range (must be 0-13)
 */
[[nodiscard]] ORAN_EXPORT tl::expected<std::uint16_t, PrachError>
calculate_prach_num_prbs(const PrachPrbParams &params) noexcept;

/**
 * Get data subcarrier spacing in Hz from numerology (mu)
 *
 * @param[in] mu Numerology index (0-4)
 * @return SCS in Hz (15000, 30000, 60000, 120000, or 240000), clamped if out of range
 */
[[nodiscard]] ORAN_EXPORT std::uint32_t get_scs_hz_from_mu(std::uint8_t mu) noexcept;

/**
 * Compute frameStructure byte for Section Type 3 (PRACH)
 *
 * O-RAN WG4 encoding:
 * - Bits [7:4]: FFT size exponent (log2(nfft), except 1536 -> 0x0D)
 * - Bits [3:0]: mu (numerology/SCS index 0-4)
 *
 * @param[in] nfft FFT size (512, 1024, 1536, 2048, 4096)
 * @param[in] mu   Numerology (0=15kHz, 1=30kHz, 2=60kHz, 3=120kHz)
 * @return frameStructure byte
 */
[[nodiscard]] ORAN_EXPORT std::uint8_t
compute_frame_structure(std::uint32_t nfft, std::uint8_t mu) noexcept;

/**
 * Calculate PRACH freqOffset from k1 TLV value
 *
 * Formula: 2 * (halfBW_kHz + guardBW_kHz + (k1 * scs_kHz * 12) + scs_kHz/2) / scs_kHz
 *
 * @param[in] k1 K1 value from CONFIG.request TLV
 * @param[in] scs Subcarrier spacing (type-safe, avoids parameter swapping)
 * @param[in] half_bw_khz Half of carrier bandwidth in kHz
 * @param[in] guard_bw_khz Guard band in kHz
 * @return freqOffset value for prach_freq_offsets[] array
 */
[[nodiscard]] ORAN_EXPORT constexpr std::int32_t calculate_prach_freq_offset(
        const std::int32_t k1,
        const SubcarrierSpacing scs,
        const std::uint32_t half_bw_khz,
        const std::uint32_t guard_bw_khz) noexcept {
    const auto scs_khz = static_cast<std::int32_t>(scs);
    // Formula from O-RAN/aerial SDK (k1 can be negative)
    const std::int32_t k1_offset_khz = k1 * scs_khz * 12;
    return 2 *
           (static_cast<std::int32_t>(half_bw_khz) + static_cast<std::int32_t>(guard_bw_khz) +
            k1_offset_khz + scs_khz / 2) /
           scs_khz;
}

/**
 * Extract PrachConfig from CONFIG.request TLVs
 *
 * Parses PRACH-related TLVs and builds a complete PrachConfig.
 * Returns an error string if required TLVs are missing or invalid.
 *
 * Required TLVs:
 * - CONFIG_TLV_NUM_PRACH_FD_OCCASIONS - one per FD occasion (acts as delimiter)
 * - CONFIG_TLV_K1 - one per FD occasion (follows its delimiter)
 * - CONFIG_TLV_UL_BANDWIDTH
 * - CONFIG_TLV_PRACH_SUBC_SPACING
 * - CONFIG_TLV_PRACH_SEQ_LEN
 *
 * Derived values (not from FAPI TLVs):
 * - sect3_time_offset: set to 484 (ORAN M-plane config)
 * - sect3_cp_length: set to 0
 *
 * @param[in] config CONFIG.request message
 * @param[in] body_len Body length for bounds checking
 * @return PrachConfig on success, error string on failure
 */
[[nodiscard]] ORAN_EXPORT tl::expected<PrachConfig, std::string>
make_prach_config(const scf_fapi_config_request_msg_t &config, std::size_t body_len);

} // namespace aerial::oran

// Enable wise_enum reflection (at global namespace scope for ADL)
WISE_ENUM_ADAPT(aerial::oran::PrachError, InvalidFormat, InvalidNumerology)

// fmt formatter for PrachConfig, so it can be passed directly to log calls.
// cppcheck-suppress functionStatic
template <> struct fmt::formatter<aerial::oran::PrachConfig> {
    /**
     * Accept an empty format spec; no format options are supported.
     *
     * @param[in] ctx Format parse context.
     * @return Iterator to the end of the parsed spec.
     */
    static constexpr auto parse(fmt::format_parse_context &ctx) { return ctx.begin(); }

    /**
     * Format a PrachConfig as `aerial::oran::PrachConfig(mu=..., num_fd_occasions=..., ...)`.
     *
     * @param[in] obj Value to format.
     * @param[in,out] ctx Format context.
     * @return Output iterator past the last character written.
     */
    template <typename FormatContext>
    auto
    format(const aerial::oran::PrachConfig &obj, FormatContext &ctx) const -> decltype(ctx.out()) {
        return fmt::format_to(
                ctx.out(),
                "aerial::oran::PrachConfig("
                "mu={}, num_fd_occasions={}, freq_offsets={}, sect3_time_offset={}, "
                "sect3_frame_structure=0x{:02x}, sect3_cp_length={}"
                ")",
                obj.mu,
                obj.num_prach_fd_occasions,
                obj.prach_freq_offsets,
                obj.sect3_time_offset,
                obj.sect3_frame_structure,
                obj.sect3_cp_length);
    }
};

#endif // AERIAL_ORAN_PRACH_UTILS_HPP
