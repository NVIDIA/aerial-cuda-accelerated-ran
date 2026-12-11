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
#include <bit>
#include <cmath>
#include <cstdint>

#include <tl/expected.hpp>

#include "oran/modcomp_utils.hpp"

namespace aerial::oran {

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

tl::expected<QamOrder, ModCompError>
qam_order_from_fapi(const std::uint8_t fapi_mod_order) noexcept {
    switch (fapi_mod_order) {
    case 1:
        return QamOrder::Bpsk;
    case 2:
        return QamOrder::Qpsk;
    case 4:
        return QamOrder::Qam16;
    case 6:
        return QamOrder::Qam64;
    case 8:
        return QamOrder::Qam256;
    case 10:
        return QamOrder::Qam1024;
    default:
        return tl::unexpected{ModCompError::InvalidQamOrder};
    }
}

float calculate_bandwidth_scaler(const std::uint16_t num_prb) noexcept {
    if (num_prb == 0) {
        return 0.0F;
    }
    return 1.0F / std::sqrt(static_cast<float>(num_prb) * 12.0F);
}

float calculate_modcomp_scaling_value(const float beta, const QamOrder qam) noexcept {
    return beta * get_qam_constellation_scaler(qam);
}

/// Encode a float scale value into the O-RAN 16-bit modCompScaler format.
///
/// Format (O-RAN FH CUS 7.7.5.5):
///   bits [15]      : reserved (0)
///   bits [14:11]   : 4-bit exponent (0..15)
///   bits [10:0]    : 11-bit mantissa (0..2047)
///   decoded value  = mantissa / (2048 << exponent)
///   representable range: [1/67108864, 2047/2048] ≈ [1.49e-8, 0.9995]
///
/// Algorithm:
///   1. Derive the encoding exponent directly from the IEEE 754 float bits.
///      An IEEE single stores scale = 1.frac * 2^(biased-127). The encoding
///      exponent that places the mantissa in [1024, 2047] is -ieee_exp - 1,
///      where ieee_exp = biased - 127. Clamped to [0, 15].
///
///   2. Compute mantissa = round(scale * (2048 << exp)), clamped to [0, 2047].
///      For most inputs this is the optimal encoding in a single step — the
///      exponent from step 1 guarantees the mantissa lands in [1024, 2047],
///      well within the 11-bit range.
///
///   3. Power-of-2 boundary guard: if mantissa saturates at 2047, the input
///      is near an exponent boundary (e.g. scale=0.0625 = 2^-4). In this
///      case, exp-1 with mantissa≈1024 may decode closer to the input. We
///      check this one neighbor and pick whichever has smaller error.
///
///   4. Saturation: when the exponent clamps to 15 (scale < ~3e-5), the
///      value is too small to represent accurately. Returns the maximum
///      encoding (exp=15, mantissa=2047).
///
tl::expected<std::uint16_t, ModCompError> encode_modcomp_scaler(const float scale) noexcept {
    if (!std::isfinite(scale) || scale <= 0.0F || scale >= 1.0F) {
        return tl::unexpected{ModCompError::ScaleOutOfRange};
    }

    // Derive encoding exponent from IEEE 754 bits: biased_exp = bits[30:23],
    // ieee_exp = biased_exp - 127, encoding_exp = -ieee_exp - 1 = 126 - biased_exp.
    const auto bits = std::bit_cast<std::uint32_t>(scale);
    const int ieee_exp = static_cast<int>((bits >> 23U) & 0xFFU) - 127;
    const int exp = std::clamp(-ieee_exp - 1, 0, 15);

    // Saturation: return max representable value.
    if (exp == 15) {
        return static_cast<std::uint16_t>(15U << 11U | 0x7FFU);
    }

    // Compute mantissa = round(scale * scale_factor), clamped to 11 bits.
    const auto scale_factor = static_cast<float>(2048U << static_cast<unsigned>(exp));
    const auto mantissa = std::clamp(static_cast<int>(std::lround(scale * scale_factor)), 0, 0x7FF);

    // Power-of-2 boundary guard: when mantissa saturates at 2047, exp-1 with
    // mantissa≈1024 may decode closer. Example: scale=0.0625 (2^-4) gives
    // exp=4/m=2047 → decoded=0.06274, but exp=3/m=1024 → decoded=0.0625 (exact).
    if (mantissa == 0x7FF && exp > 0) {
        const auto alt_sf = static_cast<float>(2048U << static_cast<unsigned>(exp - 1));
        const auto alt_m = std::clamp(static_cast<int>(std::lround(scale * alt_sf)), 0, 0x7FF);
        const float err = std::fabs(static_cast<float>(mantissa) / scale_factor - scale);
        const float alt_err = std::fabs(static_cast<float>(alt_m) / alt_sf - scale);
        if (alt_err < err) {
            return static_cast<std::uint16_t>(
                    static_cast<unsigned>(exp - 1) << 11U | static_cast<unsigned>(alt_m));
        }
    }

    return static_cast<std::uint16_t>(
            static_cast<unsigned>(exp) << 11U | static_cast<unsigned>(mantissa));
}

CsfResult determine_csf(
        const std::uint8_t prev_iq_width,
        const std::uint8_t curr_iq_width,
        const std::uint8_t prev_csf,
        const bool is_first_section) noexcept {
    constexpr std::uint8_t BPSK_IQ_WIDTH = 2;

    if (is_first_section) {
        return {.csf_prev = prev_csf, .csf_curr = DEFAULT_CSF, .prev_modified = false};
    }

    // BPSK prev detection: prev has csf=0 and iq_width=2.
    // Note: QAM16 also has iq_width=2, but this is safe in the SE5 two-entry flow
    // because the first entry always starts with csf=DEFAULT_CSF (1), so QAM16
    // never reaches here with csf=0. If this function is reused outside the
    // SE5 two-entry flow, consider passing QamOrder directly instead of iq_width.
    if (prev_csf == BPSK_CSF && prev_iq_width == BPSK_IQ_WIDTH) {
        return {.csf_prev = prev_csf, .csf_curr = 0, .prev_modified = false};
    }

    // Mixed MCS: higher IQ width gets csf=1, lower gets csf=0
    if (prev_iq_width < curr_iq_width) {
        return {.csf_prev = 0, .csf_curr = 1, .prev_modified = true};
    }
    if (prev_iq_width > curr_iq_width) {
        return {.csf_prev = prev_csf, .csf_curr = 0, .prev_modified = false};
    }

    // Equal IQ widths
    return {.csf_prev = prev_csf, .csf_curr = 1, .prev_modified = false};
}

float compute_pdsch_beta(
        const std::uint8_t power_control_offset,
        const std::uint8_t power_control_offset_ss) noexcept {
    const float exponent_db = (static_cast<float>(power_control_offset) - 8.0F) +
                              (static_cast<float>(power_control_offset_ss) - 1.0F) * 3.0F;
    return std::pow(10.0F, exponent_db / 20.0F);
}

float compute_pdcch_beta(const std::uint8_t power_control_offset_ss) noexcept {
    const float exponent_db = (static_cast<float>(power_control_offset_ss) - 1.0F) * 3.0F;
    return std::pow(10.0F, exponent_db / 20.0F);
}

float compute_csirs_beta(const std::uint8_t power_control_offset_ss) noexcept {
    const float exponent_db = (static_cast<float>(power_control_offset_ss) - 1.0F) * 3.0F;
    return std::pow(10.0F, exponent_db / 20.0F);
}

tl::expected<ModCompSectionResult, ModCompError>
compute_modcomp_section(const float beta, const QamOrder qam, const float bw_scaler) noexcept {
    const float scaling_value = calculate_modcomp_scaling_value(beta, qam);
    const float wire_scale = scaling_value * bw_scaler;

    return encode_modcomp_scaler(wire_scale).map([scaling_value, qam](const std::uint16_t encoded) {
        return ModCompSectionResult{
                .scaling_value = scaling_value,
                .scale_offset = encoded,
                .iq_width = get_modcomp_iq_width(qam),
        };
    });
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

} // namespace aerial::oran
