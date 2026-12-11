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

#ifndef PUSCH_ULPI_SPLIT_H
#define PUSCH_ULPI_SPLIT_H

#include <cstddef>
#include <cstdint>
#include <span>

namespace nv {

inline constexpr int kNrTonesPerPrb        = 12;  //!< Subcarriers per PRB
inline constexpr int kNrOfdmSymbolsPerSlot = 14;  //!< OFDM symbols per slot
/**
 * Max DMRS symbols (ReeInv NH). Matches N_MAX_DMRS_SYMS / MAX_N_DMRSSYMS_SUPPORTED
 * in cuphy.h. This header cannot include cuphy.h (test_cuphydriver include path);
 * phypusch_aggr.cpp static_asserts the match.
 * Do not substitute CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST (channel-est time instants).
 */
inline constexpr int kMaxDmrsSymbols       = 4;

/// Tensor geometry for ULPI-A equalized IQ (pTX_ULPIA): (NF, ND, N_LAYERS).
struct PuschUlpiaIqGeom final
{
    int n_freq;    //!< Frequency bins (PRB stride × kNrTonesPerPrb)
    int n_sym;     //!< OFDM symbols (kNrOfdmSymbolsPerSlot)
    int n_layers;  //!< Layer count
};

/// A cell's ULPI-A layout for one slot, from the slot command.
struct PuschUlpiaSlotLayout final
{
    std::uint32_t n_layers;     //!< Scheduled layer count: the layer extent of pTX_ULPIA / pTReeInv_ULPIA
    std::uint32_t n_dmrs_syms;  //!< Scheduled DMRS-symbol count: the NH extent of pTReeInv_ULPIA
    std::uint32_t st9_prbs;     //!< Unique (layer, PRB) pairs that the slot's ST9 reports cover
    std::uint32_t st10_ues;     //!< UEs (PUSCH PDUs) of the cell: each sends one ST10
};

/// Tensor geometry for ULPI-A ReeInv (pTReeInv_ULPIA): (N_SC, N_LAYERS, N_PRB, NH).
struct PuschUlpiaReeInvGeom final
{
    int n_sc;      //!< Subcarriers per PRB (kNrTonesPerPrb)
    int n_layers;  //!< Layer count
    int n_prb;     //!< Cell PRB axis; same units as getUlpiaPrbStride() / IQ prb_stride
    int n_h;       //!< DMRS-symbol count (NH)
};

/**
 * Compute ULPI-A equalized-IQ tensor dimensions.
 *
 * @param[in] prb_stride Ordered-buffer PRB count along the frequency axis
 *                       (Cell::getUlpiaPrbStride(); not a byte offset).
 * @param[in] n_layers   Layer count.
 * @return Geometry (NF, ND, N_LAYERS).
 */
[[nodiscard]] constexpr PuschUlpiaIqGeom pusch_ulpia_iq_geom(int prb_stride, int n_layers) noexcept
{
    return PuschUlpiaIqGeom{
        .n_freq   = prb_stride * kNrTonesPerPrb,
        .n_sym    = kNrOfdmSymbolsPerSlot,
        .n_layers = n_layers};
}

/**
 * Byte size of a ULPI-A equalized-IQ buffer. CUPHY_C_16F is 4 bytes per element.
 *
 * @param[in] prb_stride Ordered-buffer PRB count along the frequency axis
 *                       (Cell::getUlpiaPrbStride(); not a byte offset).
 * @param[in] n_layers   Layer count.
 * @return Buffer size in bytes.
 */
[[nodiscard]] constexpr std::size_t pusch_ulpia_iq_buf_bytes(int prb_stride, int n_layers) noexcept
{
    PuschUlpiaIqGeom const g = pusch_ulpia_iq_geom(prb_stride, n_layers);
    return static_cast<std::size_t>(g.n_freq) * static_cast<std::size_t>(g.n_sym)
         * static_cast<std::size_t>(g.n_layers) * sizeof(std::uint32_t);
}

/**
 * Compute ULPI-A ReeInv tensor dimensions.
 *
 * N_PRB is the same ordered-buffer PRB count as pusch_ulpia_iq_geom()'s prb_stride
 * so that n_prb * kNrTonesPerPrb == IQ NF.
 *
 * @param[in] prb_stride Ordered-buffer PRB count along the frequency axis
 *                       (Cell::getUlpiaPrbStride(); not a byte offset).
 * @param[in] n_layers   Layer count.
 * @param[in] n_h        DMRS-symbol count (NH).
 * @return Geometry (N_SC, N_LAYERS, N_PRB, NH).
 */
[[nodiscard]] constexpr PuschUlpiaReeInvGeom pusch_ulpia_reeinv_geom(int prb_stride, int n_layers, int n_h) noexcept
{
    return PuschUlpiaReeInvGeom{
        .n_sc     = kNrTonesPerPrb,
        .n_layers = n_layers,
        .n_prb    = prb_stride,
        .n_h      = n_h};
}

/**
 * Byte size of a ULPI-A ReeInv buffer. CUPHY_R_32F is 4 bytes per element.
 *
 * @param[in] prb_stride Ordered-buffer PRB count along the frequency axis
 *                       (Cell::getUlpiaPrbStride(); not a byte offset).
 * @param[in] n_layers   Layer count.
 * @param[in] n_h        DMRS-symbol count (NH).
 * @return Buffer size in bytes.
 */
[[nodiscard]] constexpr std::size_t pusch_ulpia_reeinv_buf_bytes(int prb_stride, int n_layers, int n_h) noexcept
{
    PuschUlpiaReeInvGeom const g = pusch_ulpia_reeinv_geom(prb_stride, n_layers, n_h);
    return static_cast<std::size_t>(g.n_sc) * static_cast<std::size_t>(g.n_layers)
         * static_cast<std::size_t>(g.n_prb) * static_cast<std::size_t>(g.n_h) * sizeof(float);
}

/// One PUSCH UE group of a cell, as the O-RU sends its equalized U-plane.
struct PuschUlpiaUplaneGroup final
{
    std::uint32_t n_prb;     //!< PRBs of the group
    std::uint32_t n_sym;     //!< PUSCH symbols of the group
    std::uint32_t n_layers;  //!< Sum of the group's UE layers: the O-RU sends each on its own eAxC
};

/**
 * U-plane PRBs that the O-RU sends for a cell's slot: the sum over the cell's UE groups of
 * PRBs x symbols x layers. The ULPI-A order kernel adds the PRBs of every packet it orders, so
 * this is its completion target. A UE group's layer count is the sum of its UEs' layers: in an
 * SDMA group each UE has its own layers.
 *
 * @param[in] groups The cell's PUSCH UE groups this slot.
 * @return Must be checked. U-plane PRBs that complete the cell's slot; 0 without groups.
 */
[[nodiscard]] constexpr std::uint32_t pusch_ulpia_expected_uplane_prbs(std::span<const PuschUlpiaUplaneGroup> groups) noexcept
{
    std::uint32_t prbs = 0;
    for (const PuschUlpiaUplaneGroup& g : groups)
    {
        prbs += g.n_prb * g.n_sym * g.n_layers;
    }
    return prbs;
}

}  // namespace nv

#endif  // PUSCH_ULPI_SPLIT_H
