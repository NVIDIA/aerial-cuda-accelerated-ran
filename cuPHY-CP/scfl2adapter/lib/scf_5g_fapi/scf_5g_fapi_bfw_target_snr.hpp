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

#ifndef SCF_5G_FAPI_BFW_TARGET_SNR_HPP_INCLUDED_
#define SCF_5G_FAPI_BFW_TARGET_SNR_HPP_INCLUDED_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>

namespace scf_5g_fapi::bfw_target_snr {

inline constexpr float kMinDb{-64.0F};
inline constexpr float kMaxDb{63.0F};
inline constexpr float kStepDb{0.5F};
inline constexpr uint8_t kNotProvidedCode{255U};
inline constexpr uint32_t kHandleMask{0xFF000000U};
inline constexpr uint32_t kPresenceMask{0x00000001U};
inline constexpr uint32_t kHandleLowerBitsMask{~kHandleMask};

/**
 * Encode target SNR into the FAPI handle's 8-bit wire representation.
 *
 * @param[in] snrDb Optional per-UE target in dB; finite values are clipped to
 * [-64, 63] and rounded to the nearest 0.5 dB.
 * @return Wire code 0..254, or 255 for absent/non-finite input.
 */
[[nodiscard]] inline uint8_t encode(const std::optional<float> snrDb) noexcept
{
    if(!snrDb.has_value() || !std::isfinite(*snrDb))
    {
        return kNotProvidedCode;
    }

    const float clamped = std::clamp(*snrDb, kMinDb, kMaxDb);
    return static_cast<uint8_t>(std::lround((clamped - kMinDb) / kStepDb));
}

/**
 * Decode the wire representation of target SNR.
 *
 * @param[in] code Eight-bit SNR code.
 * @return Target in dB for codes 0..254; std::nullopt for code 255.
 */
[[nodiscard]] inline std::optional<float> decode(const uint8_t code) noexcept
{
    if(code == kNotProvidedCode)
    {
        return std::nullopt;
    }
    return kMinDb + static_cast<float>(code) * kStepDb;
}

/**
 * Extract the SNR code independently of the presence flag.
 *
 * @param[in] handle BFW handle containing the SNR code in bits 24..31.
 * @return The raw eight-bit code; use decodeFromHandle() to check presence too.
 */
[[nodiscard]] inline uint8_t codeFromHandle(const uint32_t handle) noexcept
{
    return static_cast<uint8_t>((handle & kHandleMask) >> 24U);
}

/**
 * Replace only bits 24..31, preserving the SRS ChEst index and reserved bits.
 *
 * @param[in] handle Original BFW handle.
 * @param[in] code Replacement eight-bit wire code.
 * @return Updated handle; the presence flag is unchanged.
 */
[[nodiscard]] inline uint32_t setCodeInHandle(const uint32_t handle, const uint8_t code) noexcept
{
    return (handle & kHandleLowerBitsMask) | (static_cast<uint32_t>(code) << 24U);
}

/**
 * Replace the target-SNR code and its presence flag.
 *
 * @param[in] handle Original BFW handle.
 * @param[in] snrDb Optional target SNR in dB, encoded by encode().
 * @return Updated handle preserving all bits other than the SNR byte and
 * presence flag; absent/non-finite input clears the presence flag.
 */
[[nodiscard]] inline uint32_t setInHandle(const uint32_t handle,
                                          const std::optional<float> snrDb) noexcept
{
    const uint8_t code = encode(snrDb);
    const uint32_t encodedHandle = setCodeInHandle(handle, code);
    return code == kNotProvidedCode
        ? encodedHandle & ~kPresenceMask
        : encodedHandle | kPresenceMask;
}

/**
 * Test whether the handle explicitly carries a target SNR.
 *
 * @param[in] handle BFW handle containing the target-SNR presence flag.
 * @return true when the presence flag is set; false when it is clear.
 */
[[nodiscard]] inline bool isPresentInHandle(const uint32_t handle) noexcept
{
    return (handle & kPresenceMask) != 0U;
}

/**
 * Decode the optional target SNR carried by a BFW handle.
 *
 * @param[in] handle BFW handle containing the presence flag and target-SNR code.
 * @return The decoded target SNR when the presence flag is set and the code is 0..254;
 *         std::nullopt when the presence flag is clear or the code is 255.
 */
[[nodiscard]] inline std::optional<float> decodeFromHandle(const uint32_t handle) noexcept
{
    if(!isPresentInHandle(handle))
    {
        return std::nullopt;
    }
    return decode(codeFromHandle(handle));
}

} // namespace scf_5g_fapi::bfw_target_snr

#endif // SCF_5G_FAPI_BFW_TARGET_SNR_HPP_INCLUDED_
