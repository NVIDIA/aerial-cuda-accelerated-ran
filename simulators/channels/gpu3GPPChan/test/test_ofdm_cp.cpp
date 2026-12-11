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

#include "ofdmCommonFunc.h"

#include <array>
#include <functional>
#include <stdexcept>
#include <string>

namespace {

/**
 * Fail this independent CP oracle when its condition is false.
 * @param[in] condition Expected invariant to check.
 * @throws std::runtime_error If the condition is false.
 */
void require(bool condition)
{
    if (!condition) {
        throw std::runtime_error("OFDM CP regression failed");
    }
}

/**
 * Check rejection by the public helper, rather than duplicating validation.
 * @param[in] operation Invalid-carrier operation expected to reject its input.
 * @throws std::runtime_error If the operation accepts its input.
 */
void rejects(const std::function<void()>& operation)
{
    try {
        operation();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Invalid OFDM carrier was accepted");
}

/** Check tabulated CP samples and subframe closure over all supported slots. */
void checkPrefixes()
{
    // TS 38.211 5.3.1, normalized to a 256-point FFT. These are independent
    // expected sample counts and long-prefix positions, not the helper formula.
    constexpr std::array<unsigned, 7> extraSamples{2, 4, 8, 16, 32, 64, 128};
    constexpr std::array<unsigned, 7> secondLongSlot{0, 1, 2, 4, 8, 16, 32};
    constexpr std::array<unsigned, 7> secondLongSymbol{7, 0, 0, 0, 0, 0, 0};
    unsigned configurations = 0;
    for (const uint16_t fft : std::array<uint16_t, 5>{256, 512, 1024, 2048, 4096}) {
        for (uint16_t mu = 0; mu <= 6; ++mu) {
            uint64_t subframeSamples = 0;
            for (uint16_t slot = 0; slot < (1u << mu); ++slot) {
                cuphyCarrierPrms_t carrier;
                carrier.N_FFT = fft;
                carrier.N_sc = fft;
                carrier.mu = mu;
                carrier.id_slot = slot;
                carrier.f_samp = 15000u * (1u << mu) * fft;
                const auto actual = makeOfdmCpInfo(&carrier);
                require(actual.size() == 28);
                unsigned cumulative = 0;
                for (unsigned symbol = 0; symbol < 14; ++symbol) {
                    const bool longPrefix = (slot == 0 && symbol == 0) ||
                        (slot == secondLongSlot[mu] && symbol == secondLongSymbol[mu]);
                    const unsigned expected = (18u + (longPrefix ? extraSamples[mu] : 0u)) * (fft / 256u);
                    cumulative += expected;
                    require(actual[symbol] == expected);
                    require(actual[symbol + 14] == cumulative);
                    subframeSamples += fft + expected;
                }
                ++configurations;
            }
            require(subframeSamples == uint64_t{15000} * (1u << mu) * fft / 1000u);
        }
        for (uint16_t slot = 0; slot < 4; ++slot) {
            cuphyCarrierPrms_t carrier;
            carrier.N_FFT = fft;
            carrier.N_sc = fft;
            carrier.mu = 2;
            carrier.id_slot = slot;
            carrier.cpType = 1;
            carrier.N_symbol_slot = 12;
            carrier.f_samp = 60000u * fft;
            const auto actual = makeOfdmCpInfo(&carrier);
            require(actual.size() == 24);
            for (unsigned symbol = 0; symbol < 12; ++symbol) {
                require(actual[symbol] == fft / 4u);
                require(actual[symbol + 12] == (symbol + 1u) * fft / 4u);
            }
            ++configurations;
        }
    }
    require(configurations == 655);
}

/** Check unsupported inputs independently of any OFDM allocation or GPU. */
void checkInvalidCarriers()
{
    rejects([] { (void)makeOfdmCpInfo(nullptr); });
    const std::array<std::function<void(cuphyCarrierPrms_t&)>, 19> invalid{{
        [](auto& cfg) { cfg.mu = 7; },
        [](auto& cfg) { cfg.cpType = 2; },
        [](auto& cfg) { cfg.cpType = 1; },
        [](auto& cfg) { cfg.N_symbol_slot = 12; },
        [](auto& cfg) { cfg.id_slot = 2; },
        [](auto& cfg) { cfg.N_FFT = 128; },
        [](auto& cfg) { cfg.N_FFT = 768; },
        [](auto& cfg) { cfg.N_FFT = 8192; },
        [](auto& cfg) { cfg.N_sc = 0; },
        [](auto& cfg) { cfg.N_sc = 4095; },
        [](auto& cfg) { cfg.N_sc = 4098; },
        [](auto& cfg) { cfg.N_bsLayer = 0; },
        [](auto& cfg) { cfg.N_ueLayer = 0; },
        [](auto& cfg) { cfg.f_samp = 1; },
        [](auto& cfg) { cfg.f_c = 1; },
        [](auto& cfg) { cfg.kappa_bits = 5; },
        [](auto& cfg) { cfg.mu = 2; cfg.cpType = 1; cfg.N_symbol_slot = 14; },
        [](auto& cfg) { cfg.ofdmWindowLen = std::numeric_limits<uint32_t>::max(); },
        [](auto& cfg) { cfg.ofdmWindowLen = 4; cfg.rolloffFactor = std::numeric_limits<float>::quiet_NaN(); }
    }};
    for (const auto& invalidate : invalid) {
        cuphyCarrierPrms_t carrier;
        invalidate(carrier);
        rejects([&] { (void)makeOfdmCpInfo(&carrier); });
    }
}

} // namespace

/** Run CPU-only CP checks; return zero on success and one on failure. */
int main()
{
    try {
        checkPrefixes();
        checkInvalidCarriers();
        std::cout << "655 valid CP configurations and 20 invalid carriers passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
