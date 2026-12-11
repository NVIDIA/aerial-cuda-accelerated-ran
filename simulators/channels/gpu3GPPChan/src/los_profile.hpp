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

#ifndef GPU3GPPCHAN_LOS_PROFILE_HPP_INCLUDED_
#define GPU3GPPCHAN_LOS_PROFILE_HPP_INCLUDED_

#include <charconv>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace gpu3gppchan::detail {

/**
 * Apply TR 38.901 7.7.6 to an interleaved LOS profile on the CPU.
 * @param[in] profile Rows beginning with normalized delay and power in dB;
 *                   row zero is specular, all subsequent rows are diffuse.
 * @param[in] rowWidth Scalars per row (two for TDL, six for CDL).
 * @param[in] kFactorDb Desired LOS-to-total-diffuse power ratio in dB.
 * @return A private profile with unit total power and unit RMS delay spread.
 * @throws std::invalid_argument For invalid or numerically unrepresentable input.
 */
[[nodiscard]] inline std::vector<float> scaleLosProfile(
    std::vector<float> profile, const std::size_t rowWidth, const float kFactorDb)
{
    if (!std::isfinite(kFactorDb) || std::abs(kFactorDb) > 100.0f) {
        throw std::invalid_argument("K-factor must be finite and within [-100, 100] dB");
    }
    if (rowWidth < 2 ||
        profile.size() % rowWidth != 0 || profile.size() / rowWidth < 2) {
        throw std::invalid_argument("K-factor requires a finite value and a specular/diffuse profile");
    }
    const auto rows{profile.size() / rowWidth};
    std::vector<float> powers(rows);
    for (std::size_t row{}; row < rows; ++row) {
        powers[row] = std::pow(10.0f, profile[row * rowWidth + 1] / 10.0f);
    }
    const float diffusePower{std::accumulate(powers.begin() + 1, powers.end(), 0.0f)};
    // The implementation's bounded K range keeps this ratio representable in float.
    const float requestedK{std::pow(10.0f, kFactorDb / 10.0f)};
    const float diffuseFraction{1.0f / (1.0f + requestedK)};
    powers[0] = requestedK * diffuseFraction;
    for (std::size_t row{1}; row < rows; ++row) {
        powers[row] = (powers[row] / diffusePower) * diffuseFraction;
    }
    float meanDelay{};
    for (std::size_t row{}; row < rows; ++row) {
        if (!std::isfinite(powers[row]) || powers[row] <= 0.0f) {
            throw std::invalid_argument("K-factor produces powers outside the supported floating-point range");
        }
        meanDelay += powers[row] * profile[row * rowWidth];
    }
    float variance{};
    for (std::size_t row{}; row < rows; ++row) {
        const float centeredDelay{profile[row * rowWidth] - meanDelay};
        variance += powers[row] * centeredDelay * centeredDelay;
    }
    const float rmsDelay{std::sqrt(variance)};
    if (!std::isfinite(rmsDelay) || rmsDelay <= 0.0f) {
        throw std::invalid_argument("K-factor produces an invalid RMS delay spread");
    }
    for (std::size_t row{}; row < rows; ++row) {
        const float delay{profile[row * rowWidth] / rmsDelay};
        if (!std::isfinite(delay)) {
            throw std::invalid_argument("K-factor produces delays outside the supported floating-point range");
        }
        profile[row * rowWidth] = delay;
        profile[row * rowWidth + 1] = 10.0f * std::log10(powers[row]);
    }
    return profile;
}

/**
 * Check that stored LOS/diffuse amplitudes retain the requested K-factor.
 * @pre At least two amplitudes and a nonzero diffuse ray count.
 * @param[in] amplitudes First entry is LOS; other entries are per-ray diffuse amplitudes.
 * @param[in] diffuseRays Number of rays/sinusoids per diffuse component.
 * @param[in] kFactorDb Requested whole-channel K-factor in dB.
 * @throws std::invalid_argument If amplitudes are unrepresentable or K differs by over 1e-4 dB.
 */
inline void validateLosAmplitudes(const std::vector<float>& amplitudes,
                                  const unsigned diffuseRays, const float kFactorDb)
{
    for (const float amplitude : amplitudes) {
        if (!std::isfinite(amplitude) || amplitude <= 0.0f) {
            throw std::invalid_argument("K-factor produces amplitudes outside the supported floating-point range");
        }
    }
    float diffusePower{};
    for (auto it = amplitudes.begin() + 1; it != amplitudes.end(); ++it) {
        diffusePower += *it * *it;
    }
    diffusePower *= static_cast<float>(diffuseRays);
    const float actualK{10.0f * std::log10(amplitudes[0] * amplitudes[0] / diffusePower)};
    if (!std::isfinite(actualK) || std::abs(actualK - kFactorDb) > 1.0e-4f) {
        throw std::invalid_argument("K-factor cannot be represented within 1e-4 dB by the channel amplitudes");
    }
}

/**
 * Format a round-trippable delay spread for an H5 dump filename.
 * @param[in] delaySpreadNs Finite, nonnegative RMS delay spread in nanoseconds.
 * @return Spread text; exact integer spreads retain their decimal integer spelling.
 * @throws std::runtime_error If formatting fails.
 */
[[nodiscard]] inline std::string delaySpreadDumpString(const float delaySpreadNs)
{
    // Canonicalize negative zero to preserve the legacy "0" spelling.
    const float value{delaySpreadNs == 0.0f ? 0.0f : delaySpreadNs};
    char buffer[64];
    const auto result = std::trunc(value) == value
        ? std::to_chars(buffer, buffer + sizeof(buffer), value, std::chars_format::fixed, 0)
        : std::to_chars(buffer, buffer + sizeof(buffer), value);
    if (result.ec != std::errc{}) {
        throw std::runtime_error("Could not format delay spread for H5 filename");
    }
    return std::string(buffer, result.ptr);
}

/**
 * Format a round-trippable K-factor suffix for an H5 dump filename.
 * @param[in] kFactorDb Finite K-factor in dB.
 * @return Filename suffix beginning with "_K".
 * @throws std::runtime_error If formatting fails.
 */
[[nodiscard]] inline std::string kFactorDumpSuffix(const float kFactorDb)
{
    char buffer[64];
    const auto result = std::to_chars(buffer, buffer + sizeof(buffer), kFactorDb,
                                      std::chars_format::general, std::numeric_limits<float>::max_digits10);
    if (result.ec != std::errc{}) {
        throw std::runtime_error("Could not format K-factor for H5 filename");
    }
    return "_K" + std::string(buffer, result.ptr);
}

} // namespace gpu3gppchan::detail

#endif // GPU3GPPCHAN_LOS_PROFILE_HPP_INCLUDED_
