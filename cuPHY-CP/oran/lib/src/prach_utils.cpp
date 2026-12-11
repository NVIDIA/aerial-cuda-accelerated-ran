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

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <utility>

#include <aerial-fh-driver/oran.hpp>
#include <scf_5g_fapi.h>

#include <fmt/format.h>
#include <tl/expected.hpp>

#include "oran/numerology.hpp"
#include "oran/prach_utils.hpp"
#include "oran/tlv_helpers.hpp"
#include "oran_log.hpp"

namespace aerial::oran {

namespace {

/// Maximum supported PRACH format index
constexpr std::uint8_t MAX_FORMAT_INDEX = 13;

/// Subcarriers per PRB (used in PRB calculation)
constexpr std::uint8_t SUBCARRIERS_PER_PRB = 12;

/// PRACH preamble length for long formats (0-3)
constexpr std::uint16_t LONG_PREAMBLE_LENGTH = 839;

/// PRACH preamble length for short formats (A1-C2)
constexpr std::uint16_t SHORT_PREAMBLE_LENGTH = 139;

/// PRACH SCS values in Hz
constexpr std::uint32_t SCS_1_25_KHZ = 1250;
constexpr std::uint32_t SCS_5_KHZ = 5000;
constexpr std::uint32_t SCS_15_KHZ = 15000;
constexpr std::uint32_t SCS_30_KHZ = 30000;
constexpr std::uint32_t SCS_60_KHZ = 60000;
constexpr std::uint32_t SCS_120_KHZ = 120000;
constexpr std::uint32_t SCS_240_KHZ = 240000;

/// O-RAN filterIndex values for PRACH
constexpr std::uint8_t FILTER_INDEX_LONG_1_25_KHZ = 1;
constexpr std::uint8_t FILTER_INDEX_LONG_5_KHZ = 2;
constexpr std::uint8_t FILTER_INDEX_SHORT = 3;

/// PRACH format table entry
struct PrachFormatTableEntry final {
    std::uint16_t preamble_length{};
    std::uint32_t prach_scs_hz{};
    std::uint8_t num_symbols{};
    std::uint8_t filter_index{};
};

/// PRACH format table indexed by FAPI prach_format value
/// Format mapping per convertPrachFormatToSCF.m:
/// 0-3 = long formats, 4-13 = short formats (A1, A2, A3, B1, B4, C0, C2, A1/B1, A2/B2, A3/B3)
// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)
constexpr std::array<PrachFormatTableEntry, MAX_FORMAT_INDEX + 1> PRACH_FORMAT_TABLE = {{
        {LONG_PREAMBLE_LENGTH, SCS_1_25_KHZ, 14, FILTER_INDEX_LONG_1_25_KHZ}, // Format 0
        {LONG_PREAMBLE_LENGTH, SCS_1_25_KHZ, 14, FILTER_INDEX_LONG_1_25_KHZ}, // Format 1
        {LONG_PREAMBLE_LENGTH, SCS_1_25_KHZ, 14, FILTER_INDEX_LONG_1_25_KHZ}, // Format 2
        {LONG_PREAMBLE_LENGTH, SCS_5_KHZ, 14, FILTER_INDEX_LONG_5_KHZ},       // Format 3
        {SHORT_PREAMBLE_LENGTH, SCS_15_KHZ, 2, FILTER_INDEX_SHORT},           // Format A1
        {SHORT_PREAMBLE_LENGTH, SCS_15_KHZ, 4, FILTER_INDEX_SHORT},           // Format A2
        {SHORT_PREAMBLE_LENGTH, SCS_15_KHZ, 6, FILTER_INDEX_SHORT},           // Format A3
        {SHORT_PREAMBLE_LENGTH, SCS_30_KHZ, 2, FILTER_INDEX_SHORT},           // Format B1
        {SHORT_PREAMBLE_LENGTH, SCS_30_KHZ, 12, FILTER_INDEX_SHORT},          // Format B4
        {SHORT_PREAMBLE_LENGTH, SCS_60_KHZ, 2, FILTER_INDEX_SHORT},           // Format C0
        {SHORT_PREAMBLE_LENGTH, SCS_60_KHZ, 4, FILTER_INDEX_SHORT},           // Format C2
        {SHORT_PREAMBLE_LENGTH, SCS_120_KHZ, 2, FILTER_INDEX_SHORT},          // Format A1/B1
        {SHORT_PREAMBLE_LENGTH, SCS_120_KHZ, 4, FILTER_INDEX_SHORT},          // Format A2/B2
        {SHORT_PREAMBLE_LENGTH, SCS_120_KHZ, 6, FILTER_INDEX_SHORT},          // Format A3/B3
}};

/// Data SCS table indexed by numerology (mu)
constexpr std::array<std::uint32_t, 5> DATA_SCS_HZ_TABLE = {
        SCS_15_KHZ,  // mu = 0
        SCS_30_KHZ,  // mu = 1
        SCS_60_KHZ,  // mu = 2
        SCS_120_KHZ, // mu = 3
        SCS_240_KHZ, // mu = 4
};
// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

} // namespace

tl::expected<PrachFormatInfo, PrachError>
get_prach_format_info(const std::uint8_t prach_format) noexcept {
    if (prach_format > MAX_FORMAT_INDEX) {
        return tl::unexpected{PrachError::InvalidFormat};
    }

    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-constant-array-index)
    const auto &entry = PRACH_FORMAT_TABLE[prach_format];
    return PrachFormatInfo{
            .preamble_length = entry.preamble_length,
            .num_symbols = entry.num_symbols,
            .filter_index = entry.filter_index,
            .prach_scs_hz = entry.prach_scs_hz,
    };
}

tl::expected<std::uint16_t, PrachError>
calculate_prach_num_prbs(const PrachPrbParams &params) noexcept {
    return get_prach_format_info(params.prach_format)
            .and_then(
                    [&params](const PrachFormatInfo &info)
                            -> tl::expected<std::uint16_t, PrachError> {
                        const auto data_scs_hz = get_scs_hz_from_mu(params.mu);

                        // Formula: ceil((L_RA / 12) * (delta_f_RA / delta_f))
                        const auto l_ra = static_cast<double>(info.preamble_length);
                        const auto scs_ratio = static_cast<double>(info.prach_scs_hz) /
                                               static_cast<double>(data_scs_hz);

                        return static_cast<std::uint16_t>(
                                std::ceil((l_ra / SUBCARRIERS_PER_PRB) * scs_ratio));
                    });
}

std::uint32_t get_scs_hz_from_mu(const std::uint8_t mu) noexcept {
    if (mu >= DATA_SCS_HZ_TABLE.size()) {
        return DATA_SCS_HZ_TABLE.back(); // Clamp to max (240 kHz)
    }
    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-constant-array-index)
    return DATA_SCS_HZ_TABLE[mu];
}

std::uint8_t compute_frame_structure(const std::uint32_t nfft, const std::uint8_t mu) noexcept {
    // Special case: 1536 -> 0x0D, otherwise use log2(nfft) via std::countr_zero
    static constexpr std::uint32_t FFT_1536 = 1536;
    static constexpr std::uint8_t FFT_1536_EXPONENT = 0x0D;
    static constexpr std::uint8_t MU_MASK = 0x0F;
    static constexpr std::uint8_t FFT_SHIFT = 4;

    const auto fft_exp = static_cast<std::uint32_t>(
            (nfft == FFT_1536) ? FFT_1536_EXPONENT
                               : static_cast<std::uint8_t>(std::countr_zero(nfft)));
    const auto mu_masked = static_cast<std::uint32_t>(mu & MU_MASK);
    return static_cast<std::uint8_t>((fft_exp << FFT_SHIFT) | mu_masked);
}

namespace {

/// Parameters parsed from CONFIG.request TLVs
struct ParsedPrachParams {
    std::array<std::int32_t, MAX_PRACH_FD_OCCASIONS> k1_values{};
    std::uint32_t ul_bandwidth_mhz{};
    std::uint8_t mu{};
    std::uint8_t prach_seq_length{};
    std::uint8_t num_fd_occasions{};
};

/**
 * Build PrachConfig from parsed TLV parameters
 *
 * @param[in] params Parsed parameters from CONFIG.request
 * @return PrachConfig on success, error string on failure
 */
[[nodiscard]] tl::expected<PrachConfig, std::string>
build_prach_config(const ParsedPrachParams &params) {
    PrachConfig result{};
    result.mu = params.mu;
    result.num_prach_fd_occasions = params.num_fd_occasions;

    const auto scs_khz = get_scs_hz_from_mu(params.mu) / 1000;
    const auto scs_opt = from_khz(scs_khz);
    if (!scs_opt.has_value()) {
        return tl::unexpected(fmt::format("Invalid mu={} in CONFIG.request", params.mu));
    }
    const auto scs = *scs_opt;
    const std::uint32_t half_bw_khz = params.ul_bandwidth_mhz * 1000 / 2;

    const auto guard_bw_raw =
            getGuardband(static_cast<int>(scs_khz), static_cast<int>(params.ul_bandwidth_mhz));
    if (guard_bw_raw < 0) {
        return tl::unexpected(fmt::format(
                "Invalid SCS/bandwidth combination: scs_khz={}, ul_bandwidth_mhz={}",
                scs_khz,
                params.ul_bandwidth_mhz));
    }
    const auto guard_bw_khz = static_cast<std::uint32_t>(guard_bw_raw);

    for (std::uint8_t i = 0; i < result.num_prach_fd_occasions; ++i) {
        result.prach_freq_offsets.at(i) =
                calculate_prach_freq_offset(params.k1_values.at(i), scs, half_bw_khz, guard_bw_khz);
    }

    static constexpr std::uint32_t PRACH_SHORT_FORMAT_FFT{256};
    static constexpr std::uint32_t PRACH_LONG_FORMAT_FFT{1024};
    const std::uint32_t fft_size =
            (params.prach_seq_length == 1) ? PRACH_SHORT_FORMAT_FFT : PRACH_LONG_FORMAT_FFT;

    static constexpr std::uint16_t DEFAULT_SECT3_TIME_OFFSET{484};
    result.sect3_time_offset = DEFAULT_SECT3_TIME_OFFSET;
    result.sect3_frame_structure = compute_frame_structure(fft_size, params.mu);
    result.sect3_cp_length = 0;

    NVLOGD_FMT(
            log_tag::FAPI,
            "build_prach_config: SUCCESS - half_bw_khz={}, guard_bw_khz={}, fft_size={}, result={}",
            half_bw_khz,
            guard_bw_khz,
            fft_size,
            fmt::format("{}", result));

    return result;
}

/// Intermediate state accumulated during TLV parsing
struct PrachTlvState final {
    std::array<std::int32_t, MAX_PRACH_FD_OCCASIONS> k1_values{};
    std::uint32_t ul_bandwidth_mhz{};
    std::uint8_t mu{};
    std::uint8_t prach_seq_length{};
    std::uint8_t num_fd_occasions{};
    std::size_t k1_count{};
    bool found_ul_bandwidth{};
    bool found_scs{};
    bool found_prach_seq_len{};
};

/**
 * Process a single TLV relevant to PRACH config.
 * Returns unexpected on malformed TLVs; irrelevant tags are silently ignored.
 */
[[nodiscard]] tl::expected<void, std::string>
process_prach_tlv(const TlvValidation &tlv, PrachTlvState &state) {
    switch (tlv.tag) {
    case CONFIG_TLV_NUM_PRACH_FD_OCCASIONS: {
        auto result = validated_tlv_value<std::uint8_t>(tlv, "CONFIG_TLV_NUM_PRACH_FD_OCCASIONS");
        if (!result) {
            return tl::unexpected(std::move(result).error());
        }
        state.num_fd_occasions = *result;
        NVLOGD_FMT(log_tag::FAPI, "  TLV NUM_PRACH_FD_OCCASIONS: value={}", state.num_fd_occasions);
        break;
    }
    case CONFIG_TLV_K1: {
        auto result = validated_tlv_value<std::int16_t>(tlv, "CONFIG_TLV_K1");
        if (!result) {
            return tl::unexpected(std::move(result).error());
        }
        NVLOGD_FMT(log_tag::FAPI, "  TLV K1: fd_index={}, k1={}", state.k1_count, *result);
        if (state.k1_count < MAX_PRACH_FD_OCCASIONS) {
            state.k1_values.at(state.k1_count) = *result;
        }
        ++state.k1_count;
        break;
    }
    case CONFIG_TLV_UL_BANDWIDTH: {
        auto result = validated_tlv_value<std::uint16_t>(tlv, "CONFIG_TLV_UL_BANDWIDTH");
        if (!result) {
            return tl::unexpected(std::move(result).error());
        }
        state.ul_bandwidth_mhz = *result;
        state.found_ul_bandwidth = true;
        NVLOGD_FMT(log_tag::FAPI, "  TLV UL_BANDWIDTH: {} MHz", state.ul_bandwidth_mhz);
        break;
    }
    case CONFIG_TLV_PRACH_SUBC_SPACING: {
        auto result = validated_tlv_value<std::uint8_t>(tlv, "CONFIG_TLV_PRACH_SUBC_SPACING");
        if (!result) {
            return tl::unexpected(std::move(result).error());
        }
        state.mu = *result;
        state.found_scs = true;
        NVLOGD_FMT(log_tag::FAPI, "  TLV PRACH_SUBC_SPACING: mu={}", state.mu);
        break;
    }
    case CONFIG_TLV_PRACH_SEQ_LEN: {
        auto result = validated_tlv_value<std::uint8_t>(tlv, "CONFIG_TLV_PRACH_SEQ_LEN");
        if (!result) {
            return tl::unexpected(std::move(result).error());
        }
        state.prach_seq_length = *result;
        state.found_prach_seq_len = true;
        NVLOGD_FMT(log_tag::FAPI, "  TLV PRACH_SEQ_LEN: {}", state.prach_seq_length);
        break;
    }
    default:
        break;
    }
    return {};
}

} // namespace

tl::expected<PrachConfig, std::string>
make_prach_config(const scf_fapi_config_request_msg_t &config, const std::size_t body_len) {
    NVLOGD_FMT(
            log_tag::FAPI,
            "make_prach_config: body_len={}, num_tlvs={}",
            body_len,
            config.msg_body.num_tlvs);

    PrachTlvState state{};

    // body_len covers the entire msg_body; subtract the num_tlvs field to get the TLV-only length
    const auto tlv_len = body_len - offsetof(scf_fapi_config_request_body_t, tlvs);

    // Parse TLVs using span to avoid pointer arithmetic
    const std::span<const std::byte> tlv_buffer{
            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
            reinterpret_cast<const std::byte *>(&config.msg_body.tlvs[0]),
            tlv_len};
    std::uint16_t num_tlvs = config.msg_body.num_tlvs;
    std::size_t tlv_offset = 0;

    while (num_tlvs > 0 && tlv_offset < tlv_len) {
        auto validation = validate_tlv_header(tlv_buffer, tlv_offset, tlv_len);
        if (!validation) {
            return tl::unexpected(std::move(validation).error());
        }
        if (auto result = process_prach_tlv(*validation, state); !result) {
            return tl::unexpected(std::move(result).error());
        }
        tlv_offset += validation->tlv_size;
        --num_tlvs;
    }

    // Validate num_fd_occasions does not exceed compile-time limit
    if (state.num_fd_occasions > MAX_PRACH_FD_OCCASIONS) {
        return tl::unexpected(fmt::format(
                "num_fd_occasions {} exceeds MAX_PRACH_FD_OCCASIONS {}",
                state.num_fd_occasions,
                MAX_PRACH_FD_OCCASIONS));
    }

    NVLOGD_FMT(
            log_tag::FAPI,
            "make_prach_config: parsed num_fd_occasions={}, ul_bw={}, scs={}, prach_seq_len={}",
            state.num_fd_occasions,
            state.found_ul_bandwidth ? state.ul_bandwidth_mhz : 0,
            state.found_scs ? state.mu : 255,
            state.found_prach_seq_len ? state.prach_seq_length : 255);

    // Validate all required TLVs are present (including K1 per FD occasion)
    const bool missing_tlvs = state.num_fd_occasions == 0 || !state.found_ul_bandwidth ||
                              !state.found_scs || !state.found_prach_seq_len ||
                              state.k1_count != static_cast<std::size_t>(state.num_fd_occasions);
    if (missing_tlvs) {
        NVLOGD_FMT(
                log_tag::FAPI,
                "make_prach_config: MISSING REQUIRED TLVs - fd_occasions={}, ul_bandwidth={}, "
                "scs={}, prach_seq_len={}, k1_count={}",
                state.num_fd_occasions > 0,
                state.found_ul_bandwidth,
                state.found_scs,
                state.found_prach_seq_len,
                state.k1_count);
        return tl::unexpected(fmt::format(
                "Missing required TLVs: fd_occasions={}, ul_bandwidth={}, scs={}, "
                "prach_seq_len={}, k1_count={}/{}",
                state.num_fd_occasions > 0,
                state.found_ul_bandwidth,
                state.found_scs,
                state.found_prach_seq_len,
                state.k1_count,
                state.num_fd_occasions));
    }

    // Build PrachConfig from parsed parameters
    return build_prach_config(ParsedPrachParams{
            .k1_values = state.k1_values,
            .ul_bandwidth_mhz = state.ul_bandwidth_mhz,
            .mu = state.mu,
            .prach_seq_length = state.prach_seq_length,
            .num_fd_occasions = state.num_fd_occasions,
    });
}

} // namespace aerial::oran
