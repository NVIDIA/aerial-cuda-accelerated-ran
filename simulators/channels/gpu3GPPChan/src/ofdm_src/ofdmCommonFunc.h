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

#if !defined(OFDM_COMMON_FUNC_H_INCLUDED_)
#define OFDM_COMMON_FUNC_H_INCLUDED_

#define USE_MEMOERY_FFT_SHIFT_ // use fft shift in memeory or multiplication
#define OFDM_FFTs_PER_BLOCK_CONST_ 2 // FFTs per block in ofdm modulation and demodulation, changing this will affect run times, should be a divisor of OFDM_SYMBOLS_PER_SLOT (14)

#include <algorithm>
#include <cuda.h>
#include <limits>
#include <vector>
#include <iostream>
#include <numeric>
#include <random>
#include <cuComplex.h>
#include <cuda_fp16.h>
#include <cmath>
#include "../gpu3gppchanCommon.h"

/**
 * @brief the carriers parameters with default values
 * 
 */
typedef struct cuphyCarrierPrms
{
    uint16_t N_sc = 3276; // 12 * num of RBs
    uint16_t N_FFT = 4096;  // also N_IFFT
    uint16_t N_bsLayer = 4; 
    uint16_t N_ueLayer = 4;
    uint16_t id_slot = 0;  // per sub frame
    uint16_t id_subFrame = 0; // per frame
    uint16_t mu = 1; // numerology
    uint16_t cpType = 0; // 0 for normal CP, 1 for extended CP
    uint32_t f_c = 480e3 * 4096; // Fixed TS 38.211 reference rate; retained in the carrier API.
    float T_c = 5.0863e-10; // PRACH timing metadata; normal/extended CP uses f_c.
    uint32_t f_samp = 15e3 * 8192; // 15e3 * 2^mu * Nfft
    uint16_t N_symbol_slot = 14; // 14 OFDMs per slot per normal CP and 12 for extended CP
    uint16_t k_const = 64;  // kappa = 64 (2^6); constants defined in 38.211
    uint16_t kappa_bits = 6; // kappa in bits
    uint32_t ofdmWindowLen = 0; // ofdm windowing
    float rolloffFactor = 0.5; // rolloff factor for rcos in windowing
    uint32_t N_samp_slot = 61440; // PRACH input stride; normal/extended CP derives its slot length.

    // PRACH parameters
    uint32_t N_u_mu = 65536;
    uint32_t startRaSym = 0;
    uint32_t delta_f_RA = 30000;
    uint32_t N_CP_RA = 29952;
    uint32_t K = 1;
    int32_t  k1 = -1638;
    uint32_t kBar = 2;
    uint32_t N_u = 786432;
    uint32_t L_RA = 139;
    uint32_t n_slot_RA_sel = 0;
    uint32_t N_rep = 12;
} cuphyCarrierPrms_t;

/**
 * CP lengths and cumulative CP offsets in samples, per TS 38.211 5.3.1.
 *
 * @param[in] carrier Carrier parameters validated before OFDM resource allocation.
 * @return A vector of 2 * symbolCount entries: CP lengths in the first half and
 *         cumulative CP offsets, including each current symbol, in the second half.
 * @throws std::invalid_argument If carrier is null, its configuration is unsupported,
 *         or CP sample lengths exceed descriptor capacity.
 */
[[nodiscard]] inline std::vector<uint16_t> makeOfdmCpInfo(const cuphyCarrierPrms_t* carrier)
{
    if (carrier == nullptr)
    {
        throw std::invalid_argument("OFDM carrier parameters must not be null");
    }
    const auto& cfg = *carrier;
    if (cfg.mu > 6 || cfg.cpType > 1 || (cfg.cpType == 1 && cfg.mu != 2))
    {
        throw std::invalid_argument("OFDM supports numerologies 0..6; extended CP requires numerology 2");
    }
    const uint32_t symbolCount = cfg.cpType == 0 ? 14 : 12;
    if (cfg.N_symbol_slot != symbolCount || cfg.id_slot >= (1u << cfg.mu))
    {
        throw std::invalid_argument("OFDM symbol count or slot index is inconsistent with numerology and CP type");
    }
    if (cfg.N_FFT < 256 || cfg.N_FFT > 4096 || (cfg.N_FFT & (cfg.N_FFT - 1)) != 0 ||
        cfg.N_sc == 0 || cfg.N_sc > cfg.N_FFT || cfg.N_sc % 2 != 0 ||
        cfg.N_bsLayer == 0 || cfg.N_ueLayer == 0)
    {
        throw std::invalid_argument("OFDM requires a supported FFT size, even active-subcarrier count, and positive layer counts");
    }
    if (cfg.ofdmWindowLen > 3 &&
        (cfg.ofdmWindowLen > 1024u / symbolCount || !std::isfinite(cfg.rolloffFactor) ||
         cfg.rolloffFactor < 0.0f || cfg.rolloffFactor > 1.0f))
    {
        throw std::invalid_argument("OFDM window length exceeds launch capacity or rolloff is invalid");
    }
    // f_c and kappa_bits encode fixed TS 38.211 units, not tunable timing.
    const uint64_t expectedSampleRate = uint64_t{15000} * (1u << cfg.mu) * cfg.N_FFT;
    if (cfg.f_samp != expectedSampleRate || cfg.f_c != 1966080000u || cfg.kappa_bits != 6)
    {
        throw std::invalid_argument("OFDM sample rate or reference time unit is inconsistent with numerology and FFT size");
    }

    // Multiply before division: 144 >> mu loses fractional reference samples
    // for mu=5/6, although the CP is integral at the configured sample rate.
    const uint64_t scale = (uint64_t{1} << cfg.kappa_bits) * cfg.f_samp;
    const uint64_t denominator = uint64_t{cfg.f_c} << cfg.mu;
    constexpr uint64_t normalCpReferenceLength = 144;
    constexpr uint64_t extendedCpReferenceLength = 512;
    constexpr uint64_t longCpReferenceExtension = 16;
    const uint64_t baseNumerator = (cfg.cpType == 0 ? normalCpReferenceLength : extendedCpReferenceLength) * scale;
    const uint64_t extraNumerator = longCpReferenceExtension * scale;
    // Every supported power-of-two FFT yields integral CP samples under the
    // validated TS 38.211 reference constants and sample rate.
    const uint64_t baseCp = baseNumerator / denominator;
    const uint64_t extraCp = cfg.cpType == 0 ? extraNumerator / cfg.f_c : 0;
    std::vector<uint16_t> cpInfo(2 * symbolCount);
    uint64_t accumulatedCp = 0;
    for (uint32_t symbol = 0; symbol < symbolCount; ++symbol)
    {
        const uint32_t subframeSymbol = cfg.id_slot * symbolCount + symbol;
        const bool longCp = cfg.cpType == 0 &&
            (subframeSymbol == 0 || subframeSymbol == (7u << cfg.mu));
        const uint64_t cp = baseCp + (longCp ? extraCp : 0);
        accumulatedCp += cp;
        if (cp == 0 || cp > cfg.N_FFT || accumulatedCp > std::numeric_limits<uint16_t>::max())
        {
            throw std::invalid_argument("OFDM CP length exceeds supported FFT or descriptor capacity");
        }
        cpInfo[symbol] = static_cast<uint16_t>(cp);
        cpInfo[symbol + symbolCount] = static_cast<uint16_t>(accumulatedCp);
    }
    return cpInfo;
}

/**
 * @brief launch configuration structure, includes driver info and kernel input variables
 * 
 */
typedef struct {
    CUDA_KERNEL_NODE_PARAMS kernelNodeParamsDriver;
    void*                   kernelArgs[2];
} ofdmLaunchCfg_t;


#endif // !defined(OFDM_COMMON_FUNC_H_INCLUDED_)