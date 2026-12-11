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
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <ios>
#include <memory>
#include <numbers>
#include <string_view>

#include <fmt/format.h>
#include <gtest/gtest.h>
#include <tl/expected.hpp>
#include <wise_enum.h>

#include "oran/modcomp_utils.hpp"

namespace {

using aerial::oran::CompressionMethod;
using aerial::oran::compute_csirs_beta;
using aerial::oran::compute_modcomp_section;
using aerial::oran::compute_pdcch_beta;
using aerial::oran::compute_pdsch_beta;
using aerial::oran::compute_ssb_beta;
using aerial::oran::decode_modcomp_scaler;
using aerial::oran::decode_ud_comp_hdr;
using aerial::oran::determine_csf;
using aerial::oran::DmrsModcompConfig;
using aerial::oran::encode_modcomp_scaler;
using aerial::oran::encode_ud_comp_hdr;
using aerial::oran::get_data_re_mask;
using aerial::oran::get_dmrs_re_mask;
using aerial::oran::get_qam_constellation_scaler;
using aerial::oran::is_dmrs_muxed;
using aerial::oran::make_dmrs_modcomp_config;
using aerial::oran::ModCompError;
using aerial::oran::ModCompExt5Wire;
using aerial::oran::ModCompSectionParams;
using aerial::oran::qam_order_from_fapi;
using aerial::oran::qam_order_to_fapi;
using aerial::oran::QamOrder;

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

TEST(ModcompUtils, QamOrderConversion) {
    struct TestCase final {
        std::string_view description;
        std::uint8_t fapi_mod_order{};
        bool expect_error{};
        QamOrder expected_qam{};
        std::uint8_t expected_fapi_roundtrip{};
    };

    static constexpr std::array CASES = {
            TestCase{"BPSK_1", 1, false, QamOrder::Bpsk, 1},
            TestCase{"QPSK_2", 2, false, QamOrder::Qpsk, 2},
            TestCase{"16QAM_4", 4, false, QamOrder::Qam16, 4},
            TestCase{"64QAM_6", 6, false, QamOrder::Qam64, 6},
            TestCase{"256QAM_8", 8, false, QamOrder::Qam256, 8},
            TestCase{"1024QAM_10", 10, false, QamOrder::Qam1024, 10},
            TestCase{"Zero", 0, true, {}, 0},
            TestCase{"Three", 3, true, {}, 0},
            TestCase{"Five", 5, true, {}, 0},
            TestCase{"Seven", 7, true, {}, 0},
            TestCase{"Nine", 9, true, {}, 0},
            TestCase{"16", 16, true, {}, 0},
            TestCase{"255", 255, true, {}, 0},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        const auto result = qam_order_from_fapi(tc.fapi_mod_order);

        if (tc.expect_error) {
            ASSERT_FALSE(result.has_value()) << "Expected error but got success";
            EXPECT_EQ(result.error(), ModCompError::InvalidQamOrder);
        } else {
            ASSERT_TRUE(result.has_value())
                    << "Expected success but got error: " << wise_enum::to_string(result.error());
            EXPECT_EQ(*result, tc.expected_qam);
            EXPECT_EQ(qam_order_to_fapi(*result), tc.expected_fapi_roundtrip);
        }
    }
}

TEST(ModcompUtils, EncodeModcompScaler) {
    struct TestCase final {
        std::string_view description;
        float scale{};
        bool expect_error{};
        std::uint16_t expected_encoded{};
    };

    static constexpr std::array CASES = {
            TestCase{"Half_0.5", 0.5F, false, 0x0400},
            TestCase{"Quarter_0.25", 0.25F, false, 0x0C00},
            TestCase{"Eighth_0.125", 0.125F, false, 0x1400},
            TestCase{"ExactPowerOf2_0.0625", 0.0625F, false, 0x1C00}, // zero error, early exit
            TestCase{"NearOne_0.999", 0.999F, false, 0x07FE},
            TestCase{"SmallScale_0.01", 0.01F, false, 0x351F},
            TestCase{"NearZero_0.001", 0.001F, false, 0x4C19},
            TestCase{"VerySmall_1e-5", 1e-5F, false, 0x7FFF}, // custom_exp clamped to 15
            TestCase{"Zero", 0.0F, true, 0},
            TestCase{"Negative", -0.5F, true, 0},
            TestCase{"One", 1.0F, true, 0},
            TestCase{"GreaterThanOne", 1.5F, true, 0},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        const auto result = encode_modcomp_scaler(tc.scale);

        if (tc.expect_error) {
            ASSERT_FALSE(result.has_value()) << "Expected error but got success";
            EXPECT_EQ(result.error(), ModCompError::ScaleOutOfRange);
        } else {
            ASSERT_TRUE(result.has_value())
                    << "Expected success but got error: " << wise_enum::to_string(result.error());
            EXPECT_EQ(*result, tc.expected_encoded);
        }
    }
}

// Verify encode produces optimal encoding: the decoded value has minimal error vs the input.
// Tests every power-of-2 boundary, exponent transition, and realistic modcomp scales.
TEST(ModcompUtils, EncodeModcompScalerEdgeCases) {
    // Every exact power-of-2 from 2^-1 to 2^-15
    for (int e = 1; e <= 15; ++e) {
        const float scale = std::ldexp(1.0F, -e);
        if (scale <= 0.0F || scale >= 1.0F) {
            continue;
        }
        SCOPED_TRACE(fmt::format("power_of_2 exp=-{}", e));
        const auto result = encode_modcomp_scaler(scale);
        ASSERT_TRUE(result.has_value());

        // Decode and verify round-trip error
        const float decoded = decode_modcomp_scaler(*result);
        EXPECT_NEAR(decoded, scale, 1e-3F) << "encoded=0x" << std::hex << *result;
    }

    // Values just above and below each power-of-2 boundary (exponent transitions)
    for (int e = 1; e <= 14; ++e) {
        const float boundary = std::ldexp(1.0F, -e);
        for (const float offset : {-1e-6F, 1e-6F, -1e-4F, 1e-4F}) {
            const float scale = boundary + offset;
            if (scale <= 0.0F || scale >= 1.0F) {
                continue;
            }
            SCOPED_TRACE(fmt::format("boundary exp=-{} offset={}", e, offset));
            const auto result = encode_modcomp_scaler(scale);
            ASSERT_TRUE(result.has_value());

            const float decoded = decode_modcomp_scaler(*result);
            // Max quantization error: 0.5 / scale_factor for the chosen exponent.
            // At exp=15 boundary, error can be large since we clamp to max representable.
            const unsigned enc_exp = static_cast<unsigned>(*result) >> 11U;
            if (enc_exp < 15) {
                const auto sf = static_cast<float>(2048U << enc_exp);
                const float max_error = 0.5F / sf + 1e-7F;
                EXPECT_NEAR(decoded, scale, max_error)
                        << "encoded=0x" << std::hex << *result << " decoded=" << decoded;
            }
            // enc_exp==15 is the saturation region — error can be arbitrarily large
        }
    }

    // Realistic modcomp scale values: beta * qam_scaler * bw_scaler
    // beta ∈ [0.1, 3.0], qam_scaler for QPSK..1024QAM, bw_scaler = 1/sqrt(N*12)
    static constexpr std::array QAM_SCALERS = {
            1.0F, 0.89442719F, 0.87287156F, 0.86772184F, 0.86644858F};
    static constexpr std::array BANDWIDTHS = {25U, 52U, 106U, 273U};

    for (const auto bw : BANDWIDTHS) {
        const float bw_scaler = 1.0F / std::sqrt(static_cast<float>(bw) * 12.0F);
        for (const auto qam_s : QAM_SCALERS) {
            for (const float beta : {0.1F, 0.5F, 1.0F, 1.5F, 2.0F}) {
                const float scale = beta * qam_s * bw_scaler;
                if (scale <= 0.0F || scale >= 1.0F) {
                    continue;
                }
                SCOPED_TRACE(fmt::format("bw={} qam={} beta={} scale={}", bw, qam_s, beta, scale));
                const auto result = encode_modcomp_scaler(scale);
                ASSERT_TRUE(result.has_value());

                const float decoded = decode_modcomp_scaler(*result);
                const unsigned enc_exp = static_cast<unsigned>(*result) >> 11U;
                const auto sf = static_cast<float>(2048U << enc_exp);
                const float max_error = 0.5F / sf + 1e-7F;
                EXPECT_NEAR(decoded, scale, max_error)
                        << "encoded=0x" << std::hex << *result << " decoded=" << decoded;
            }
        }
    }
}

// Brute-force: verify encode produces optimal encoding for a dense sweep.
// For every value, confirm no neighboring exponent gives a closer decoded value.
TEST(ModcompUtils, EncodeModcompScalerOptimality) {
    // Sweep 10000 values across the valid range on a log scale
    for (int i = 1; i < 10000; ++i) {
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)
        const float scale = std::ldexp(1.0F, -1) *
                            std::pow(std::ldexp(1.0F, -14), static_cast<float>(i) / 10000.0F);
        if (scale <= 0.0F || scale >= 1.0F) {
            continue;
        }

        const auto result = encode_modcomp_scaler(scale);
        ASSERT_TRUE(result.has_value()) << "scale=" << scale;

        const auto encoded_exp = *result >> 11U;
        const auto encoded_mantissa = *result & 0x7FFU;
        const float decoded = decode_modcomp_scaler(*result);
        const float our_error = std::fabs(decoded - scale);

        // Check neighboring exponents to verify optimality
        for (int e = std::max(0, encoded_exp - 1); e <= std::min(15, encoded_exp + 1); ++e) {
            const auto sf = static_cast<float>(2048U << static_cast<unsigned>(e));
            const int m = std::clamp(static_cast<int>(std::lround(scale * sf)), 0, 0x7FF); // NOLINT
            const float alt_decoded = static_cast<float>(m) / sf;
            const float alt_error = std::fabs(alt_decoded - scale);

            // Our encoding should be at least as good as any neighbor
            // (allow equality — ties are fine, we just can't be strictly worse)
            EXPECT_LE(our_error, alt_error + 1e-9F)
                    << "scale=" << scale << " our_exp=" << encoded_exp
                    << " our_m=" << encoded_mantissa << " alt_exp=" << e << " alt_m=" << m
                    << " our_err=" << our_error << " alt_err=" << alt_error;
        }
    }
}

TEST(ModcompUtils, DecodeModcompScaler) {
    struct TestCase final {
        std::string_view description;
        std::uint16_t encoded{};
        float expected{};
    };

    static constexpr std::array CASES = {
            TestCase{"Exp0_Mant1024_half", 0x0400, 0.5F},
            TestCase{"Exp1_Mant512_eighth", 0x0A00, 0.125F},
            TestCase{"Exp0_Mant2047_max", 0x07FF, 2047.0F / 2048.0F},
            TestCase{"Exp0_Mant1_tiny", 0x0001, 1.0F / 2048.0F},
            TestCase{"AllZero", 0x0000, 0.0F},
            TestCase{"Exp15_Mant2047", 0x7FFF, 2047.0F / (2048.0F * 32768.0F)},
            TestCase{"Exp2_Mant1000", 0x13E8, 1000.0F / (2048.0F * 4.0F)},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        EXPECT_FLOAT_EQ(decode_modcomp_scaler(tc.encoded), tc.expected);
    }
}

TEST(ModcompUtils, ModcompScalerRoundTrip) {
    struct TestCase final {
        std::string_view description;
        float scale{};
    };

    static constexpr std::array CASES = {
            TestCase{"0.001", 0.001F}, TestCase{"0.005", 0.005F}, TestCase{"0.01", 0.01F},
            TestCase{"0.02", 0.02F},   TestCase{"0.05", 0.05F},   TestCase{"0.1", 0.1F},
            TestCase{"0.15", 0.15F},   TestCase{"0.2", 0.2F},     TestCase{"0.25", 0.25F},
            TestCase{"0.3", 0.3F},     TestCase{"0.4", 0.4F},     TestCase{"0.5", 0.5F},
            TestCase{"0.6", 0.6F},     TestCase{"0.7", 0.7F},     TestCase{"0.75", 0.75F},
            TestCase{"0.8", 0.8F},     TestCase{"0.9", 0.9F},     TestCase{"0.95", 0.95F},
            TestCase{"0.99", 0.99F},   TestCase{"0.999", 0.999F}, TestCase{"1e-5", 1e-5F},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        const auto encoded = encode_modcomp_scaler(tc.scale);
        ASSERT_TRUE(encoded.has_value())
                << "Encoding failed: " << wise_enum::to_string(encoded.error());

        const float decoded = decode_modcomp_scaler(*encoded);
        // 11-bit mantissa gives max quantization error of 0.5/2048 ≈ 2.44e-4
        constexpr float QUANTIZATION_TOLERANCE = 3e-4F;
        EXPECT_NEAR(decoded, tc.scale, QUANTIZATION_TOLERANCE);
    }
}

TEST(ModcompUtils, DetermineCsf) {
    struct TestCase final {
        std::string_view description;
        std::uint8_t prev_iq_width{};
        std::uint8_t curr_iq_width{};
        std::uint8_t prev_csf{};
        bool is_first_section{};
        std::uint8_t expected_csf_prev{};
        std::uint8_t expected_csf_curr{};
        bool expected_prev_modified{};
    };

    static constexpr std::array CASES = {
            // First section: always DEFAULT_CSF, no prev modification
            TestCase{"FirstSection_Qpsk", 1, 0, 0, true, 0, 1, false},
            TestCase{"FirstSection_Qam64", 3, 0, 0, true, 0, 1, false},

            // BPSK prev (prev_csf=0, prev_iq_width=2): curr gets csf=0
            TestCase{"BpskPrev_DataQpsk", 2, 1, 0, false, 0, 0, false},
            TestCase{"BpskPrev_DataQam64", 2, 3, 0, false, 0, 0, false},

            // Mixed MCS: higher IQ width gets csf=1, lower gets csf=0
            TestCase{"LowerPrev_HigherCurr_1v3", 1, 3, 1, false, 0, 1, true},
            TestCase{"LowerPrev_HigherCurr_1v4", 1, 4, 1, false, 0, 1, true},
            TestCase{"LowerPrev_HigherCurr_2v3", 2, 3, 1, false, 0, 1, true},
            TestCase{"HigherPrev_LowerCurr_3v1", 3, 1, 1, false, 1, 0, false},
            TestCase{"HigherPrev_LowerCurr_4v1", 4, 1, 1, false, 1, 0, false},
            TestCase{"HigherPrev_LowerCurr_3v2", 3, 2, 1, false, 1, 0, false},

            // Equal IQ widths: curr=1, prev unchanged
            TestCase{"EqualWidth_1v1", 1, 1, 1, false, 1, 1, false},
            TestCase{"EqualWidth_3v3", 3, 3, 1, false, 1, 1, false},
            TestCase{"EqualWidth_4v4", 4, 4, 1, false, 1, 1, false},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        const auto result =
                determine_csf(tc.prev_iq_width, tc.curr_iq_width, tc.prev_csf, tc.is_first_section);

        EXPECT_EQ(result.csf_prev, tc.expected_csf_prev);
        EXPECT_EQ(result.csf_curr, tc.expected_csf_curr);
        EXPECT_EQ(result.prev_modified, tc.expected_prev_modified);
    }
}

TEST(ModcompUtils, PopulateExtractExt5) {
    struct TestCase final {
        std::string_view description;
        ModCompSectionParams section1;
        bool has_section2{};
        ModCompSectionParams section2;
    };

    static constexpr std::array CASES = {
            TestCase{
                    "SingleSection_AllREs",
                    {.re_mask = 0x0FFF, .scale_offset = 0x0400, .csf = 1},
                    false,
                    {}},
            TestCase{
                    "SingleSection_DmrsCommon",
                    {.re_mask = 0x0AAA, .scale_offset = 0x0200, .csf = 0},
                    false,
                    {}},
            TestCase{
                    "DualSection_MuxedDmrsData",
                    {.re_mask = 0x0AAA, .scale_offset = 0x0100, .csf = 0},
                    true,
                    {.re_mask = 0x0555, .scale_offset = 0x0300, .csf = 1}},
            TestCase{
                    "DualSection_PdschCsiRs",
                    {.re_mask = 0x0F0F, .scale_offset = 0x0400, .csf = 1},
                    true,
                    {.re_mask = 0x00F0, .scale_offset = 0x0200, .csf = 0}},
            TestCase{
                    "MaxScaleOffset",
                    {.re_mask = 0x0FFF, .scale_offset = 0x7FFF, .csf = 1},
                    false,
                    {}},
            TestCase{
                    "ZeroScaleOffset",
                    {.re_mask = 0x0FFF, .scale_offset = 0x0000, .csf = 0},
                    false,
                    {}},
            TestCase{
                    "ZeroReMask", {.re_mask = 0x0000, .scale_offset = 0x0400, .csf = 0}, false, {}},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        ModCompExt5Wire ext5{};
        if (tc.has_section2) {
            ext5.populate(tc.section1, tc.section2);
        } else {
            ext5.populate(tc.section1);
        }

        const auto [s1, s2] = ext5.extract();

        EXPECT_EQ(s1.re_mask, tc.section1.re_mask);
        EXPECT_EQ(s1.scale_offset, tc.section1.scale_offset);
        EXPECT_EQ(s1.csf, tc.section1.csf);

        if (tc.has_section2) {
            EXPECT_EQ(s2.re_mask, tc.section2.re_mask);
            EXPECT_EQ(s2.scale_offset, tc.section2.scale_offset);
            EXPECT_EQ(s2.csf, tc.section2.csf);
        } else {
            EXPECT_EQ(s2.re_mask, 0);
            EXPECT_EQ(s2.scale_offset, 0);
            EXPECT_EQ(s2.csf, 0);
        }
    }
}

TEST(ModcompUtils, EncodeDecodeUdCompHdr) {
    struct TestCase final {
        std::string_view description;
        std::uint8_t iq_width{};
        CompressionMethod method;
        std::uint8_t expected_byte{};
    };

    static constexpr std::array CASES = {
            TestCase{"ModComp_Width4", 4, CompressionMethod::ModulationCompression, 0x44},
            TestCase{"ModComp_Width3", 3, CompressionMethod::ModulationCompression, 0x34},
            TestCase{"ModComp_Width2", 2, CompressionMethod::ModulationCompression, 0x24},
            TestCase{"ModComp_Width1", 1, CompressionMethod::ModulationCompression, 0x14},
            TestCase{"BFP_Width9", 9, CompressionMethod::BlockFloatingPoint, 0x91},
            TestCase{"BFP_Width14", 14, CompressionMethod::BlockFloatingPoint, 0xE1},
            TestCase{"None_Width0", 0, CompressionMethod::None, 0x00},
            TestCase{"ULaw_Width8", 8, CompressionMethod::ULaw, 0x83},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        const auto encoded = encode_ud_comp_hdr(tc.iq_width, tc.method);
        EXPECT_EQ(encoded, tc.expected_byte);

        const auto [width, method] = decode_ud_comp_hdr(encoded);
        EXPECT_EQ(width, tc.iq_width);
        EXPECT_EQ(method, tc.method);
    }
}

TEST(ModcompUtils, ComputePdschBeta) {
    struct TestCase final {
        std::string_view description;
        std::uint8_t power_control_offset{};
        std::uint8_t power_control_offset_ss{};
        float expected{};
    };

    static constexpr std::array CASES = {
            TestCase{"Neutral_0dB_pco8_ss1", 8, 1, 1.0F},
            TestCase{"Plus3dB_pco8_ss2", 8, 2, 1.4125F},
            TestCase{"Plus3dB_pco11_ss1", 11, 1, 1.4125F},
            TestCase{"Minus3dB_pco8_ss0", 8, 0, 0.7079F},
            TestCase{"Minus8dB_pco0_ss1", 0, 1, 0.3981F},
            TestCase{"Plus12dB_pco14_ss3", 14, 3, 3.9811F},
            TestCase{"Plus6dB_pco8_ss3", 8, 3, 1.9953F},
            TestCase{"Minus6dB_pco5_ss0", 5, 0, 0.5012F},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        EXPECT_NEAR(
                compute_pdsch_beta(tc.power_control_offset, tc.power_control_offset_ss),
                tc.expected,
                1e-3F);
    }
}

TEST(ModcompUtils, ComputeSsbBeta) {
    struct TestCase final {
        std::string_view description;
        std::uint8_t beta_pss{};
        float expected{};
    };

    static constexpr std::array CASES = {
            TestCase{"0dB_betaPss0", 0, 1.0F},
            TestCase{"3dB_betaPss1", 1, 1.4125F},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        EXPECT_NEAR(compute_ssb_beta(tc.beta_pss), tc.expected, 1e-3F);
    }
}

TEST(ModcompUtils, ComputePdcchAndCsirsBeta) {
    struct TestCase final {
        std::string_view description;
        std::uint8_t power_control_offset_ss{};
        float expected{};
    };

    static constexpr std::array CASES = {
            TestCase{"ss0_minus3dB", 0, 0.7079F},
            TestCase{"ss1_0dB", 1, 1.0F},
            TestCase{"ss2_3dB", 2, 1.4125F},
            TestCase{"ss3_6dB", 3, 1.9953F},
            TestCase{"ss4_9dB", 4, 2.8184F},
            TestCase{"ss5_12dB", 5, 3.9811F},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        EXPECT_NEAR(compute_pdcch_beta(tc.power_control_offset_ss), tc.expected, 1e-3F);
        EXPECT_NEAR(compute_csirs_beta(tc.power_control_offset_ss), tc.expected, 1e-3F);
    }
}

TEST(ModcompUtils, ComputeModcompSection) {
    struct TestCase final {
        std::string_view description;
        float beta{};
        QamOrder qam;
        float bw_scaler{};
        bool expect_error{};
        float expected_scaling_value{};
        std::uint8_t expected_iq_width{};
    };

    // bw_scaler uses sqrt, so this array cannot be constexpr
    static const std::array cases = {
            TestCase{
                    "Pdsch_64Qam_273prb",
                    1.0F,
                    QamOrder::Qam64,
                    1.0F / std::sqrt(273.0F * 12),
                    false,
                    0.8729F,
                    3},
            TestCase{
                    "Pdsch_Qpsk_273prb",
                    1.0F,
                    QamOrder::Qpsk,
                    1.0F / std::sqrt(273.0F * 12),
                    false,
                    1.0F,
                    1},
            TestCase{
                    "Pdsch_256Qam_3dBboost",
                    1.4125F,
                    QamOrder::Qam256,
                    1.0F / std::sqrt(273.0F * 12),
                    false,
                    1.4125F * get_qam_constellation_scaler(QamOrder::Qam256),
                    4},
            TestCase{
                    "Pdsch_1024Qam_52prb",
                    1.0F,
                    QamOrder::Qam1024,
                    1.0F / std::sqrt(52.0F * 12),
                    false,
                    get_qam_constellation_scaler(QamOrder::Qam1024),
                    5},
            TestCase{
                    "Dmrs_NonMuxed_273prb",
                    std::numbers::sqrt2_v<float>,
                    QamOrder::Qpsk,
                    1.0F / std::sqrt(273.0F * 12),
                    false,
                    std::numbers::sqrt2_v<float>,
                    1},
            TestCase{
                    "Ssb_Qpsk_20prb",
                    1.0F,
                    QamOrder::Qpsk,
                    1.0F / std::sqrt(20.0F * 12),
                    false,
                    1.0F,
                    1},
            TestCase{
                    "Pdcch_Qpsk_132prb",
                    1.9953F,
                    QamOrder::Qpsk,
                    1.0F / std::sqrt(132.0F * 12),
                    false,
                    1.9953F,
                    1},
            TestCase{
                    "Pdsch_16Qam_66prb",
                    1.0F,
                    QamOrder::Qam16,
                    1.0F / std::sqrt(66.0F * 12),
                    false,
                    0.8944F,
                    2},
            // BPSK path: scaler=1.0, iq_width=2
            TestCase{
                    "Pdsch_Bpsk_273prb",
                    1.0F,
                    QamOrder::Bpsk,
                    1.0F / std::sqrt(273.0F * 12),
                    false,
                    1.0F,
                    2},
            // 1-PRB boundary (large bw_scaler)
            TestCase{
                    "Pdsch_Qpsk_1prb",
                    1.0F,
                    QamOrder::Qpsk,
                    1.0F / std::sqrt(1.0F * 12),
                    false,
                    1.0F,
                    1},
            // Error: wire_scale >= 1.0 triggers ScaleOutOfRange
            TestCase{
                    "Error_HighBeta_FewPrbs",
                    10.0F,
                    QamOrder::Qpsk,
                    1.0F / std::sqrt(4.0F * 12),
                    true,
                    0.0F,
                    0},
    };

    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.description);

        const auto result = compute_modcomp_section(tc.beta, tc.qam, tc.bw_scaler);

        if (tc.expect_error) {
            ASSERT_FALSE(result.has_value()) << "Expected error but got success";
        } else {
            ASSERT_TRUE(result.has_value())
                    << "Expected success but got error: " << wise_enum::to_string(result.error());
            EXPECT_NEAR(result->scaling_value, tc.expected_scaling_value, 1e-3F);
            EXPECT_EQ(result->iq_width, tc.expected_iq_width);

            // Verify scale_offset round-trips: decoded should be close to scaling_value * bw_scaler
            const float wire_scale = tc.expected_scaling_value * tc.bw_scaler;
            const float decoded = decode_modcomp_scaler(result->scale_offset);
            const float tolerance = wire_scale * 1e-3F + 1e-6F;
            EXPECT_NEAR(decoded, wire_scale, tolerance);
        }
    }
}

TEST(ModcompUtils, DmrsConfigHelpers) {
    struct TestCase final {
        std::string_view description;
        bool muxed{};
        bool common_ports{};
        DmrsModcompConfig expected_config{};
        bool expected_is_muxed{};
        std::uint16_t expected_re_mask{};
        std::uint16_t expected_data_mask{};
    };

    static constexpr std::array CASES = {
            TestCase{
                    "MuxedCommon",
                    true,
                    true,
                    DmrsModcompConfig::MuxedCommon,
                    true,
                    0x0AAA,
                    0x0555},
            TestCase{
                    "MuxedNonCommon",
                    true,
                    false,
                    DmrsModcompConfig::MuxedNonCommon,
                    true,
                    0x0555,
                    0x0AAA},
            TestCase{
                    "NonMuxedCommon",
                    false,
                    true,
                    DmrsModcompConfig::NonMuxedCommon,
                    false,
                    0x0AAA,
                    0x0555},
            TestCase{
                    "NonMuxedNonCommon",
                    false,
                    false,
                    DmrsModcompConfig::NonMuxedNonCommon,
                    false,
                    0x0555,
                    0x0AAA},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        const auto config = make_dmrs_modcomp_config(tc.muxed, tc.common_ports);
        EXPECT_EQ(config, tc.expected_config);
        EXPECT_EQ(is_dmrs_muxed(config), tc.expected_is_muxed);

        const auto dmrs_mask = get_dmrs_re_mask(config);
        const auto data_mask = get_data_re_mask(dmrs_mask);
        EXPECT_EQ(dmrs_mask, tc.expected_re_mask);
        EXPECT_EQ(data_mask, tc.expected_data_mask);
        EXPECT_EQ(static_cast<std::uint16_t>(dmrs_mask | data_mask), 0x0FFF);
    }

    // None config: not muxed, zero RE mask
    EXPECT_FALSE(is_dmrs_muxed(DmrsModcompConfig::None));
    EXPECT_EQ(get_dmrs_re_mask(DmrsModcompConfig::None), 0);
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

} // namespace
