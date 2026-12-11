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
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <scf_5g_fapi.h>

#include <gtest/gtest.h>
#include <tl/expected.hpp>
#include <wise_enum.h>

#include "aerial/casts/casts.hpp"
#include "oran/numerology.hpp"
#include "oran/prach_utils.hpp"

namespace {

using aerial::oran::calculate_prach_freq_offset;
using aerial::oran::calculate_prach_num_prbs;
using aerial::oran::compute_frame_structure;
using aerial::oran::get_prach_format_info;
using aerial::oran::get_scs_hz_from_mu;
using aerial::oran::make_prach_config;
using aerial::oran::MAX_PRACH_FD_OCCASIONS;
using aerial::oran::PrachError;
using aerial::oran::PrachPrbParams;
using aerial::oran::SubcarrierSpacing;

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

// ============================================================================
// Test Data Structures
// ============================================================================

struct FormatInfoTestCase final {
    std::string_view description;
    std::uint8_t prach_format{};
    std::uint16_t expected_preamble_length{};
    std::uint32_t expected_scs_hz{};
    std::uint8_t expected_num_symbols{};
    std::uint8_t expected_filter_index{};
    bool expect_error{};
};

struct PrbCalculationTestCase final {
    std::string_view description;
    PrachPrbParams params;
    std::uint16_t expected_num_prbs{};
    bool expect_error{};
};

struct ScsFromMuTestCase final {
    std::uint8_t mu{};
    std::uint32_t expected_scs_hz{};
};

// ============================================================================
// Format Info Tests
// ============================================================================

constexpr std::array FORMAT_INFO_TEST_CASES = {
        // Long formats (preamble = 839)
        FormatInfoTestCase{"Format0_Long_1.25kHz", 0, 839, 1250, 14, 1, false},
        FormatInfoTestCase{"Format1_Long_1.25kHz", 1, 839, 1250, 14, 1, false},
        FormatInfoTestCase{"Format2_Long_1.25kHz", 2, 839, 1250, 14, 1, false},
        FormatInfoTestCase{"Format3_Long_5kHz", 3, 839, 5000, 14, 2, false},

        // Short formats (preamble = 139)
        FormatInfoTestCase{"FormatA1_Short_15kHz", 4, 139, 15000, 2, 3, false},
        FormatInfoTestCase{"FormatA2_Short_15kHz", 5, 139, 15000, 4, 3, false},
        FormatInfoTestCase{"FormatA3_Short_15kHz", 6, 139, 15000, 6, 3, false},
        FormatInfoTestCase{"FormatB1_Short_30kHz", 7, 139, 30000, 2, 3, false},
        FormatInfoTestCase{"FormatB4_Short_30kHz", 8, 139, 30000, 12, 3, false},
        FormatInfoTestCase{"FormatC0_Short_60kHz", 9, 139, 60000, 2, 3, false},
        FormatInfoTestCase{"FormatC2_Short_60kHz", 10, 139, 60000, 4, 3, false},
        FormatInfoTestCase{"FormatA1B1_Short_120kHz", 11, 139, 120000, 2, 3, false},
        FormatInfoTestCase{"FormatA2B2_Short_120kHz", 12, 139, 120000, 4, 3, false},
        FormatInfoTestCase{"FormatA3B3_Short_120kHz", 13, 139, 120000, 6, 3, false},

        // Invalid formats
        FormatInfoTestCase{"InvalidFormat_14", 14, 0, 0, 0, 0, true},
        FormatInfoTestCase{"InvalidFormat_255", 255, 0, 0, 0, 0, true},
};

TEST(PrachFormatInfo, TableDriven) {
    for (const auto &tc : FORMAT_INFO_TEST_CASES) {
        SCOPED_TRACE(tc.description);

        const auto result = get_prach_format_info(tc.prach_format);

        if (tc.expect_error) {
            ASSERT_FALSE(result.has_value()) << "Expected error but got success";
            EXPECT_EQ(result.error(), PrachError::InvalidFormat);
        } else {
            ASSERT_TRUE(result.has_value())
                    << "Expected success but got error: " << wise_enum::to_string(result.error());
            EXPECT_EQ(result->preamble_length, tc.expected_preamble_length);
            EXPECT_EQ(result->prach_scs_hz, tc.expected_scs_hz);
            EXPECT_EQ(result->num_symbols, tc.expected_num_symbols);
            EXPECT_EQ(result->filter_index, tc.expected_filter_index);
        }
    }
}

// ============================================================================
// PRB Calculation Tests
// ============================================================================

// Formula: ceil((L_RA / 12) * (delta_f_RA / delta_f))
constexpr std::array PRB_CALCULATION_TEST_CASES = {
        // Long format, mu=0 (15 kHz data SCS)
        // ceil((839/12) * (1250/15000)) = ceil(69.92 * 0.0833) = ceil(5.82) = 6
        PrbCalculationTestCase{"LongFormat0_Mu0", {.prach_format = 0, .mu = 0}, 6, false},

        // Long format, mu=1 (30 kHz data SCS)
        // ceil((839/12) * (1250/30000)) = ceil(69.92 * 0.0417) = ceil(2.91) = 3
        PrbCalculationTestCase{"LongFormat0_Mu1", {.prach_format = 0, .mu = 1}, 3, false},

        // Long format 3, mu=0 (5 kHz PRACH SCS, 15 kHz data SCS)
        // ceil((839/12) * (5000/15000)) = ceil(69.92 * 0.333) = ceil(23.3) = 24
        PrbCalculationTestCase{"LongFormat3_Mu0", {.prach_format = 3, .mu = 0}, 24, false},

        // Short format A1, mu=0 (15 kHz PRACH SCS, 15 kHz data SCS)
        // ceil((139/12) * (15000/15000)) = ceil(11.58 * 1) = 12
        PrbCalculationTestCase{"ShortFormatA1_Mu0", {.prach_format = 4, .mu = 0}, 12, false},

        // Short format B1, mu=1 (30 kHz PRACH SCS, 30 kHz data SCS)
        // ceil((139/12) * (30000/30000)) = ceil(11.58 * 1) = 12
        PrbCalculationTestCase{"ShortFormatB1_Mu1", {.prach_format = 7, .mu = 1}, 12, false},

        // Short format C0, mu=2 (60 kHz PRACH SCS, 60 kHz data SCS)
        // ceil((139/12) * (60000/60000)) = ceil(11.58) = 12
        PrbCalculationTestCase{"ShortFormatC0_Mu2", {.prach_format = 9, .mu = 2}, 12, false},

        // Short format, mu=0 (15 kHz data SCS, 30 kHz PRACH SCS)
        // ceil((139/12) * (30000/15000)) = ceil(11.58 * 2) = ceil(23.17) = 24
        PrbCalculationTestCase{"ShortFormatB1_Mu0", {.prach_format = 7, .mu = 0}, 24, false},

        // Error: invalid format
        PrbCalculationTestCase{"InvalidFormat", {.prach_format = 255, .mu = 0}, 0, true},
};

TEST(PrachPrbCalculation, TableDriven) {
    for (const auto &tc : PRB_CALCULATION_TEST_CASES) {
        SCOPED_TRACE(tc.description);

        const auto result = calculate_prach_num_prbs(tc.params);

        if (tc.expect_error) {
            ASSERT_FALSE(result.has_value()) << "Expected error but got success";
            EXPECT_EQ(result.error(), PrachError::InvalidFormat);
        } else {
            ASSERT_TRUE(result.has_value())
                    << "Expected success but got error: " << wise_enum::to_string(result.error());
            EXPECT_EQ(*result, tc.expected_num_prbs);
        }
    }
}

// ============================================================================
// SCS from Mu Tests
// ============================================================================

constexpr std::array SCS_FROM_MU_TEST_CASES = {
        ScsFromMuTestCase{0, 15000},
        ScsFromMuTestCase{1, 30000},
        ScsFromMuTestCase{2, 60000},
        ScsFromMuTestCase{3, 120000},
        ScsFromMuTestCase{4, 240000},
        ScsFromMuTestCase{5, 240000},   // Clamped to max
        ScsFromMuTestCase{255, 240000}, // Clamped to max
};

TEST(ScsFromMu, TableDriven) {
    for (const auto &tc : SCS_FROM_MU_TEST_CASES) {
        SCOPED_TRACE("mu=" + std::to_string(tc.mu));
        EXPECT_EQ(get_scs_hz_from_mu(tc.mu), tc.expected_scs_hz);
    }
}

// ============================================================================
// Frame Structure Tests
// ============================================================================

struct FrameStructureTestCase final {
    std::string_view description;
    std::uint32_t nfft{};
    std::uint8_t mu{};
    std::uint8_t expected{};
};

// O-RAN frameStructure encoding: (fft_exponent << 4) | mu
// FFT exponent = log2(nfft), except 1536 -> 0x0D
constexpr std::array FRAME_STRUCTURE_TEST_CASES = {
        // Standard FFT sizes with mu=0
        FrameStructureTestCase{"FFT_512_Mu0", 512, 0, 0x90},   // log2(512)=9 -> 0x90
        FrameStructureTestCase{"FFT_1024_Mu0", 1024, 0, 0xA0}, // log2(1024)=10 -> 0xA0
        FrameStructureTestCase{"FFT_2048_Mu0", 2048, 0, 0xB0}, // log2(2048)=11 -> 0xB0
        FrameStructureTestCase{"FFT_4096_Mu0", 4096, 0, 0xC0}, // log2(4096)=12 -> 0xC0

        // Special case: 1536 -> 0x0D
        FrameStructureTestCase{"FFT_1536_Mu0", 1536, 0, 0xD0}, // Special: 0x0D << 4 = 0xD0
        FrameStructureTestCase{"FFT_1536_Mu1", 1536, 1, 0xD1}, // 0xD0 | 1 = 0xD1

        // Different numerologies with 4096
        FrameStructureTestCase{"FFT_4096_Mu1", 4096, 1, 0xC1}, // 0xC0 | 1
        FrameStructureTestCase{"FFT_4096_Mu2", 4096, 2, 0xC2}, // 0xC0 | 2
        FrameStructureTestCase{"FFT_4096_Mu3", 4096, 3, 0xC3}, // 0xC0 | 3
        FrameStructureTestCase{"FFT_4096_Mu4", 4096, 4, 0xC4}, // 0xC0 | 4

        // Edge cases for mu masking (only lower 4 bits used)
        FrameStructureTestCase{"FFT_4096_Mu15", 4096, 15, 0xCF},   // 0xC0 | 0x0F
        FrameStructureTestCase{"FFT_4096_Mu16", 4096, 16, 0xC0},   // 0xC0 | (16 & 0x0F) = 0xC0
        FrameStructureTestCase{"FFT_4096_Mu255", 4096, 255, 0xCF}, // 0xC0 | (255 & 0x0F) = 0xCF
};

TEST(ComputeFrameStructure, TableDriven) {
    for (const auto &tc : FRAME_STRUCTURE_TEST_CASES) {
        SCOPED_TRACE(tc.description);
        EXPECT_EQ(compute_frame_structure(tc.nfft, tc.mu), tc.expected);
    }
}

TEST(PrachUtils, WiseEnumReflection) {
    // Verify wise_enum works for PrachError
    EXPECT_EQ(wise_enum::to_string(PrachError::InvalidFormat), "InvalidFormat");
    EXPECT_EQ(wise_enum::to_string(PrachError::InvalidNumerology), "InvalidNumerology");

    // Verify enum size
    EXPECT_EQ(wise_enum::size<PrachError>, 2U);
}

// ============================================================================
// calculate_prach_freq_offset Tests
// ============================================================================

struct FreqOffsetTestCase final {
    std::string_view description;
    std::int32_t k1{};
    SubcarrierSpacing scs{SubcarrierSpacing::Scs30Khz};
    std::uint32_t half_bw_khz{};
    std::uint32_t guard_bw_khz{};
    std::int32_t expected_freq_offset{};
};

constexpr std::array FREQ_OFFSET_TEST_CASES = {
        FreqOffsetTestCase{
                .description = "K1_0_30kHz_100MHz",
                .k1 = 0,
                .scs = SubcarrierSpacing::Scs30Khz,
                .half_bw_khz = 50000,
                .guard_bw_khz = 0,
                .expected_freq_offset = 3334, // 2*(50000+0+0+15)/30
        },
        FreqOffsetTestCase{
                .description = "K1_1_30kHz_100MHz",
                .k1 = 1,
                .scs = SubcarrierSpacing::Scs30Khz,
                .half_bw_khz = 50000,
                .guard_bw_khz = 0,
                .expected_freq_offset = 3358, // 2*(50000+0+360+15)/30
        },
        FreqOffsetTestCase{
                .description = "K1_Negative",
                .k1 = -1,
                .scs = SubcarrierSpacing::Scs30Khz,
                .half_bw_khz = 50000,
                .guard_bw_khz = 0,
                .expected_freq_offset = 3310, // 2*(50000+0-360+15)/30
        },
        FreqOffsetTestCase{
                .description = "15kHz_SCS",
                .k1 = 0,
                .scs = SubcarrierSpacing::Scs15Khz,
                .half_bw_khz = 50000,
                .guard_bw_khz = 0,
                .expected_freq_offset = 6667, // 2*(50000+0+0+7)/15 = 100014/15
        },
        FreqOffsetTestCase{
                .description = "WithGuardBand",
                .k1 = 0,
                .scs = SubcarrierSpacing::Scs30Khz,
                .half_bw_khz = 50000,
                .guard_bw_khz = 845,          // 100 MHz @ 30 kHz from Table 5.3.3-1
                .expected_freq_offset = 3390, // 2*(50000+845+0+15)/30 = 101720/30
        },
};

TEST(CalculatePrachFreqOffset, TableDriven) {
    for (const auto &tc : FREQ_OFFSET_TEST_CASES) {
        SCOPED_TRACE(tc.description);

        const auto result =
                calculate_prach_freq_offset(tc.k1, tc.scs, tc.half_bw_khz, tc.guard_bw_khz);

        EXPECT_EQ(result, tc.expected_freq_offset);
    }
}

// ============================================================================
// make_prach_config Tests
// ============================================================================

/// Builds synthetic FAPI CONFIG.request messages for testing
class ConfigRequestBuilder {
public:
    struct Result {
        const scf_fapi_config_request_msg_t *msg{};
        std::size_t body_len{};
    };

    ConfigRequestBuilder() : buffer_(1024, std::byte{}) {}

    template <typename T> void add_tlv(std::uint16_t tag, T value) {
        auto tlv_span = std::span{buffer_}.subspan(offset_);
        auto *tlv = aerial::casts::assume_cast<scf_fapi_tl_t>(tlv_span.data());
        tlv->tag = tag;
        tlv->length = sizeof(T);
        // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-array-to-pointer-decay,hicpp-no-array-decay)
        std::memcpy(tlv->val, &value, sizeof(T));
        offset_ += sizeof(scf_fapi_tl_t) + ((sizeof(T) + 3) / 4) * 4;
        ++num_tlvs_;
    }

    [[nodiscard]] Result build() {
        auto *msg = aerial::casts::assume_cast<scf_fapi_config_request_msg_t>(buffer_.data());
        msg->msg_body.num_tlvs = num_tlvs_;
        return {msg, offset_ + sizeof(std::uint8_t)}; // body_len = num_tlvs + TLVs
    }

private:
    std::vector<std::byte> buffer_;
    std::size_t offset_{sizeof(scf_fapi_config_request_msg_t)};
    std::uint8_t num_tlvs_{};
};

struct MakePrachConfigTestCase {
    std::string_view description;
    std::optional<std::uint16_t> ul_bw_mhz;
    std::optional<std::uint8_t> mu;
    std::optional<std::uint8_t> seq_len;
    std::array<std::int16_t, MAX_PRACH_FD_OCCASIONS> k1s{};
    std::uint8_t num_fd_occasions{}; // how many FD occasion TLVs to emit
    std::uint8_t num_k1s{};          // how many K1 TLVs to emit (normally == num_fd_occasions)
    bool expect_error{};
    std::uint8_t expected_mu{};
    std::uint8_t expected_fd_occasions{};
    std::array<std::int32_t, MAX_PRACH_FD_OCCASIONS> expected_freq_offsets{};
};

// NOLINTBEGIN(misc-include-cleaner)
constexpr std::array MAKE_PRACH_CONFIG_TEST_CASES = {
        // Valid configurations
        MakePrachConfigTestCase{"Valid_1FD_100MHz_Mu1", 100, 1, 1, {0}, 1, 1, false, 1, 1, {3390}},
        MakePrachConfigTestCase{
                "Valid_2FD_100MHz_Mu1", 100, 1, 1, {0, 12}, 2, 2, false, 1, 2, {3390, 3678}},
        MakePrachConfigTestCase{"Valid_20MHz_Mu0", 20, 0, 1, {0}, 1, 1, false, 0, 1, {1394}},
        MakePrachConfigTestCase{
                "Valid_4FD_100MHz_Mu1",
                100,
                1,
                1,
                {0, 12, 24, 36},
                4,
                4,
                false,
                1,
                4,
                {3390, 3678, 3966, 4254}},

        // Missing required TLVs
        MakePrachConfigTestCase{"Missing_UL_BANDWIDTH", {}, 1, 1, {0}, 1, 1, true, 0, 0},
        MakePrachConfigTestCase{"Missing_PRACH_SCS", 100, {}, 1, {0}, 1, 1, true, 0, 0},
        MakePrachConfigTestCase{"Missing_PRACH_SEQ_LEN", 100, 1, {}, {0}, 1, 1, true, 0, 0},
        MakePrachConfigTestCase{"No_FD_Occasions", 100, 1, 1, {}, 0, 0, true, 0, 0},

        // Invalid SCS/bandwidth combinations (getGuardband returns negative)
        MakePrachConfigTestCase{"Invalid_GuardBand_5MHz_Mu3", 5, 3, 1, {0}, 1, 1, true, 0, 0},
        MakePrachConfigTestCase{"Invalid_GuardBand_10MHz_Mu3", 10, 3, 1, {0}, 1, 1, true, 0, 0},

        // Missing K1 for FD occasion (2 FD occasions but only 1 K1)
        MakePrachConfigTestCase{"Missing_K1_For_FD_Occasion", 100, 1, 1, {0}, 2, 1, true, 0, 0},
};
// NOLINTEND(misc-include-cleaner)

TEST(MakePrachConfig, TableDriven) {
    for (const auto &tc : MAKE_PRACH_CONFIG_TEST_CASES) {
        SCOPED_TRACE(tc.description);

        ConfigRequestBuilder builder;
        if (tc.ul_bw_mhz) {
            builder.add_tlv<std::uint16_t>(CONFIG_TLV_UL_BANDWIDTH, *tc.ul_bw_mhz);
        }
        if (tc.mu) {
            builder.add_tlv<std::uint8_t>(CONFIG_TLV_PRACH_SUBC_SPACING, *tc.mu);
        }
        if (tc.seq_len) {
            builder.add_tlv<std::uint8_t>(CONFIG_TLV_PRACH_SEQ_LEN, *tc.seq_len);
        }
        // Emit single NUM_PRACH_FD_OCCASIONS TLV with count, then K1 per occasion
        if (tc.num_fd_occasions > 0) {
            builder.add_tlv<std::uint8_t>(CONFIG_TLV_NUM_PRACH_FD_OCCASIONS, tc.num_fd_occasions);
        }
        for (std::uint8_t i = 0; i < tc.num_k1s; ++i) {
            builder.add_tlv<std::int16_t>(CONFIG_TLV_K1, tc.k1s.at(i));
        }

        const auto [msg, body_len] = builder.build();
        const auto result = make_prach_config(*msg, body_len);

        if (tc.expect_error) {
            EXPECT_FALSE(result.has_value()) << "Expected error for: " << tc.description;
        } else {
            ASSERT_TRUE(result.has_value()) << result.error();
            EXPECT_EQ(result->mu, tc.expected_mu);
            EXPECT_EQ(result->num_prach_fd_occasions, tc.expected_fd_occasions);
            EXPECT_EQ(result->prach_freq_offsets, tc.expected_freq_offsets);
        }
    }
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

} // namespace
