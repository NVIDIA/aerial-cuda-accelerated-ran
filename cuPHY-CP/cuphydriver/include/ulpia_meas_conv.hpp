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

/**
 * @file ulpia_meas_conv.hpp
 * ULPI-A: convert the O-RU's Section Type 10 values into the PUSCH measurements.
 *
 * On a ULPI-A cell cuPHY does not produce TA, RSRP, RSSI or CFO, so the driver writes them into the
 * PUSCH output buffers that the L2 adapter reads, in cuPHY's units (O-RAN CUS 7.5.3.60 to
 * 7.5.3.63, 9.2.2):
 * - TA (us)   = ueTae x 2^(1-mu) x Tc, Tc = 1 / (480 kHz x 4096); positive means late, as in cuPHY.
 * - CFO (Hz)  = ueFreqOffset x 2^(mu-2).
 * - RSRP (dB) = 10 log10(sum over the UE's layers of P_lin / (12 x N_ant)) + ul_gain_calibration,
 *   with P_lin the layer power per PRB in mW (ueLayerPower in 0.1 dBm, summed over the array
 *   elements). cuPHY's RSRP is the per-RE, per-antenna power summed over the layers.
 * - RSSI (dB) = 10 log10(nPrb x sum over the group's UEs and layers of P_lin) + ul_gain_calibration,
 *   per UE group: cuPHY sums the received power over the allocated subcarriers and antennas. The
 *   interference-plus-noise report is not used yet, which at the test SNRs changes RSSI by less
 *   than 0.01 dB.
 * The L2 adapter subtracts ul_gain_calibration from the raw RSRP and RSSI again.
 *
 * A missing, invalid (0x8000) or reserved value gives a fixed default, so no older slot's value
 * reaches FAPI.
 *
 * Known limits (they need changes outside the ULPI-A code):
 * - ul_gain_calibration is the cell's value at creation. An OAM update reaches the L2 adapter but
 *   not the driver, so after such an update RSRP and RSSI are off by the change.
 * - The k-th UE of a cell takes ST10 record k. When the L2 adapter drops a PUSCH PDU after it gave
 *   the PDU its ordinal (UE group full), the cell's later UEs take their neighbour's record.
 */

#ifndef ULPIA_MEAS_CONV_H
#define ULPIA_MEAS_CONV_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>

#include "slot_command/slot_command.hpp"
#include "ulpia_st10_rx.hpp"

/// TA when the UE's TAE is missing or invalid: no correction.
inline constexpr float ULPIA_MEAS_DEFAULT_TA_US = 0.0F;

/// CFO when the UE's frequency offset is missing or invalid.
inline constexpr float ULPIA_MEAS_DEFAULT_CFO_HZ = 0.0F;

/// RSRP / RSSI in dBm when no valid layer power arrived: below every value FAPI can report, so the
/// L2 adapter reports its lowest value. The raw buffer value adds ul_gain_calibration, which the L2
/// adapter subtracts.
inline constexpr float ULPIA_MEAS_NO_POWER_DBM = -200.0F;

/// Raw post-EQ noise (dB) of a UE whose UE group has no noise value from ST9: the value that the L2
/// adapter reported for a ULPI-A cell before the noise came from ST9.
inline constexpr float ULPIA_MEAS_DEFAULT_NOISE_DB = 0.0F;

/// Largest TA magnitude the L2 adapter can hold: it converts TA to int16 nanoseconds. At mu = 0
/// ueTae reaches about 33.3 us.
inline constexpr float ULPIA_MEAS_TA_MAX_US = 32.767F;

/// ueLayerPower range (CUS 7.5.3.62): values outside it are reserved.
inline constexpr int16_t ULPIA_MEAS_LAYER_POWER_MIN = -2048;
inline constexpr int16_t ULPIA_MEAS_LAYER_POWER_MAX = 2047;

/// ueFreqOffset magnitude limit (CUS 7.5.3.63): larger values are reserved.
inline constexpr int16_t ULPIA_MEAS_FREQ_OFFSET_MAX = 30000;

/// The cell values that the conversion needs.
struct ulpia_meas_cell final
{
    uint16_t cell_dyn_idx{};             ///< The cell's cuPHY dynamic-parameter index this slot
    uint8_t  mu{};                       ///< Numerology
    uint16_t num_rx_ant{};               ///< Receive antennas (N_ant)
    float    ul_gain_calibration_db{};   ///< The cell's ul_gain_calibration
};

/// The PUSCH output buffers that the L2 adapter reads. TA, CFO and RSRP per cell-group UE; RSSI
/// per cell-group UE group. Entries past a buffer's length are not written.
struct ulpia_pusch_meas_out final
{
    float*   ta_us{};
    float*   cfo_hz{};
    float*   rsrp_db{};
    float*   rssi_db{};
    uint32_t num_ta{};    ///< Length of ta_us
    uint32_t num_cfo{};   ///< Length of cfo_hz
    uint32_t num_rsrp{};  ///< Length of rsrp_db
    uint32_t num_rssi{};  ///< Length of rssi_db
};

/**
 * TA from ueTae.
 *
 * @param[in] ue_tae The received ueTae; 0x8000 is invalid.
 * @param[in] mu     Numerology.
 * @return Must be checked. TA in microseconds, within +-ULPIA_MEAS_TA_MAX_US, or
 *         ULPIA_MEAS_DEFAULT_TA_US for an invalid value.
 */
[[nodiscard]] inline float ulpia_ta_us(const int16_t ue_tae, const uint8_t mu) noexcept
{
    if (!oran_cmsg_meas_value_is_valid(ue_tae))
    {
        return ULPIA_MEAS_DEFAULT_TA_US;
    }
    constexpr double kTcUs = 1.0e6 / (480.0e3 * 4096.0);
    const double     ta_us = static_cast<double>(ue_tae) * std::ldexp(kTcUs, 1 - static_cast<int>(mu));
    return static_cast<float>(std::clamp(ta_us, -static_cast<double>(ULPIA_MEAS_TA_MAX_US),
                                         static_cast<double>(ULPIA_MEAS_TA_MAX_US)));
}

/**
 * CFO from ueFreqOffset.
 *
 * @param[in] ue_freq_offset The received ueFreqOffset; 0x8000 is invalid, beyond +-30000 reserved.
 * @param[in] mu             Numerology.
 * @return Must be checked. CFO in Hz, or ULPIA_MEAS_DEFAULT_CFO_HZ for an invalid or reserved value.
 */
[[nodiscard]] inline float ulpia_cfo_hz(const int16_t ue_freq_offset, const uint8_t mu) noexcept
{
    if (!oran_cmsg_meas_value_is_valid(ue_freq_offset) || ue_freq_offset > ULPIA_MEAS_FREQ_OFFSET_MAX ||
        ue_freq_offset < -ULPIA_MEAS_FREQ_OFFSET_MAX)
    {
        return ULPIA_MEAS_DEFAULT_CFO_HZ;
    }
    return static_cast<float>(std::ldexp(static_cast<double>(ue_freq_offset), static_cast<int>(mu) - 2));
}

/**
 * Sum of the UE's layer powers, in mW per PRB.
 *
 * @param[in] meas     The UE's record.
 * @param[in] n_layers The UE's layer count; the record may hold padding values after them.
 * @return Must be checked. The sum, or nothing when the record has no valid layer power.
 */
[[nodiscard]] inline std::optional<double> ulpia_layer_power_sum_mw(const ulpia_st10_ue_meas& meas,
                                                                    const uint32_t            n_layers) noexcept
{
    if ((meas.reports & (1U << ORAN_CMSG_MEAS_TYPE_UE_LAYER_POWER)) == 0)
    {
        return std::nullopt;
    }
    const uint32_t layers = (n_layers < meas.num_layer_power) ? n_layers : meas.num_layer_power;
    double         sum    = 0.0;
    bool           valid  = false;
    for (uint32_t l = 0; l < layers; ++l)
    {
        // 0x8000 (invalid) is below the range, so the range check also drops it.
        if (meas.layer_power[l] >= ULPIA_MEAS_LAYER_POWER_MIN && meas.layer_power[l] <= ULPIA_MEAS_LAYER_POWER_MAX)
        {
            sum += std::pow(10.0, static_cast<double>(meas.layer_power[l]) / 100.0);  // 0.1 dBm -> mW
            valid = true;
        }
    }
    return valid ? std::optional<double>{sum} : std::nullopt;
}

/**
 * Raw RSRP of one UE.
 *
 * @param[in] layer_power_sum_mw The UE's layer powers summed, mW per PRB.
 * @param[in] cell               The cell values.
 * @return Must be checked. RSRP in dB, ul_gain_calibration included.
 */
[[nodiscard]] inline float ulpia_rsrp_db(const double layer_power_sum_mw, const ulpia_meas_cell& cell) noexcept
{
    const double per_re_per_ant = layer_power_sum_mw / (12.0 * static_cast<double>(cell.num_rx_ant));
    return static_cast<float>(10.0 * std::log10(per_re_per_ant)) + cell.ul_gain_calibration_db;
}

/**
 * Raw RSSI of one UE group.
 *
 * @param[in] group_power_sum_mw The group's layer powers summed over its UEs, mW per PRB.
 * @param[in] n_prb              The group's PRBs.
 * @param[in] cell               The cell values.
 * @return Must be checked. RSSI in dB, ul_gain_calibration included.
 */
[[nodiscard]] inline float ulpia_rssi_db(const double group_power_sum_mw, const uint16_t n_prb,
                                         const ulpia_meas_cell& cell) noexcept
{
    return static_cast<float>(10.0 * std::log10(static_cast<double>(n_prb) * group_power_sum_mw)) +
           cell.ul_gain_calibration_db;
}

/**
 * Number of UEs of one cell in the slot's PUSCH parameters.
 *
 * @param[in] params       The slot's PUSCH parameters (cell group).
 * @param[in] cell_dyn_idx The cell's cuPHY dynamic-parameter index.
 * @return Must be checked. The cell's UE count.
 */
[[nodiscard]] inline uint32_t ulpia_cell_num_ues(const slot_command_api::pusch_params& params,
                                                 const uint16_t                       cell_dyn_idx) noexcept
{
    const uint32_t n_ues = (params.cell_grp_info.nUes < slot_command_api::MAX_PUSCH_UE_PER_TTI)
                               ? params.cell_grp_info.nUes
                               : static_cast<uint32_t>(slot_command_api::MAX_PUSCH_UE_PER_TTI);
    uint32_t count = 0;
    for (uint32_t ue = 0; ue < n_ues; ++ue)
    {
        const cuphyPuschUePrm_t& ue_prm = params.ue_info[ue];
        if (ue_prm.pUeGrpPrm != nullptr && ue_prm.pUeGrpPrm->pCellPrm != nullptr &&
            ue_prm.pUeGrpPrm->pCellPrm->cellPrmDynIdx == cell_dyn_idx)
        {
            ++count;
        }
    }
    return count;
}

/**
 * Writes TA, CFO and RSRP of every UE of one cell, and RSSI of every UE group of the cell.
 *
 * The cell's k-th UE in the slot command has ST10 record k: the O-DU numbers each cell's PUSCH
 * PDUs in UL_TTI.request order and builds the ueId from that ordinal. UEs without a record (no
 * ST10, k past ULPIA_ST10_MAX_UES, or records == nullptr) get the defaults.
 *
 * @param[in]  params  The slot's PUSCH parameters (cell group).
 * @param[in]  cell    The cell values.
 * @param[in]  records The cell's ULPIA_ST10_MAX_UES records, or nullptr when the slot has none.
 * @param[out] out     The PUSCH output buffers, indexed by cell-group UE and UE group.
 * @return Must be checked. The number of UEs of the cell.
 */
[[nodiscard]] inline uint32_t ulpia_fill_pusch_meas(const slot_command_api::pusch_params& params,
                                                    const ulpia_meas_cell&               cell,
                                                    const ulpia_st10_ue_meas*            records,
                                                    const ulpia_pusch_meas_out&          out) noexcept
{
    // Layer power per cell-group UE, for the group RSSI below. Fixed size: no allocation per slot.
    std::array<std::optional<double>, slot_command_api::MAX_PUSCH_UE_PER_TTI> ue_power{};
    const uint32_t n_ues = (params.cell_grp_info.nUes < slot_command_api::MAX_PUSCH_UE_PER_TTI)
                               ? params.cell_grp_info.nUes
                               : static_cast<uint32_t>(slot_command_api::MAX_PUSCH_UE_PER_TTI);
    const float no_power_db = ULPIA_MEAS_NO_POWER_DBM + cell.ul_gain_calibration_db;
    uint32_t    k           = 0;
    for (uint32_t ue = 0; ue < n_ues; ++ue)
    {
        const cuphyPuschUePrm_t& ue_prm = params.ue_info[ue];
        if (ue_prm.pUeGrpPrm == nullptr || ue_prm.pUeGrpPrm->pCellPrm == nullptr ||
            ue_prm.pUeGrpPrm->pCellPrm->cellPrmDynIdx != cell.cell_dyn_idx)
        {
            continue;
        }
        const ulpia_st10_ue_meas* meas =
            (records != nullptr && k < ULPIA_ST10_MAX_UES && records[k].reports != 0) ? &records[k] : nullptr;
        ++k;
        // A report that is missing gives the default; so does one that its own bit does not mark.
        const bool has_tae = meas != nullptr && (meas->reports & (1U << ORAN_CMSG_MEAS_TYPE_UE_TAE)) != 0;
        const bool has_fo  = meas != nullptr && (meas->reports & (1U << ORAN_CMSG_MEAS_TYPE_UE_FREQ_OFFSET)) != 0;
        if (meas != nullptr)
        {
            ue_power[ue] = ulpia_layer_power_sum_mw(*meas, ue_prm.nUeLayers);
        }
        if (ue < out.num_ta)
        {
            out.ta_us[ue] = has_tae ? ulpia_ta_us(meas->ue_tae, cell.mu) : ULPIA_MEAS_DEFAULT_TA_US;
        }
        if (ue < out.num_cfo)
        {
            out.cfo_hz[ue] = has_fo ? ulpia_cfo_hz(meas->ue_freq_offset, cell.mu) : ULPIA_MEAS_DEFAULT_CFO_HZ;
        }
        if (ue < out.num_rsrp)
        {
            out.rsrp_db[ue] = ue_power[ue].has_value() ? ulpia_rsrp_db(*ue_power[ue], cell) : no_power_db;
        }
    }

    const uint32_t n_grps = (params.cell_grp_info.nUeGrps < slot_command_api::MAX_PUSCH_UE_GROUPS)
                                ? params.cell_grp_info.nUeGrps
                                : static_cast<uint32_t>(slot_command_api::MAX_PUSCH_UE_GROUPS);
    for (uint32_t g = 0; g < n_grps; ++g)
    {
        const cuphyPuschUeGrpPrm_t& grp = params.ue_grp_info[g];
        if (grp.pCellPrm == nullptr || grp.pCellPrm->cellPrmDynIdx != cell.cell_dyn_idx)
        {
            continue;
        }
        double sum   = 0.0;
        bool   valid = false;
        for (uint16_t u = 0; u < grp.nUes && grp.pUePrmIdxs != nullptr; ++u)
        {
            const uint16_t ue = grp.pUePrmIdxs[u];
            if (ue < n_ues && ue_power[ue].has_value())
            {
                sum += *ue_power[ue];
                valid = true;
            }
        }
        if (g < out.num_rssi)
        {
            out.rssi_db[g] = valid ? ulpia_rssi_db(sum, grp.nPrb, cell) : no_power_db;
        }
    }
    return k;
}

/**
 * Raw post-equalization noise (dB) that the L2 adapter turns into the PE noise report: 10 log10 of the
 * noise variance, with no gain offset, as cuPHY reports it on 7.2a.
 *
 * @param[in] noise_var Linear post-EQ noise variance of the UE group (ulpia_post_eq_noise_var()).
 * @return Must be checked. The noise in dB, or ULPIA_MEAS_DEFAULT_NOISE_DB when there is no value.
 */
[[nodiscard]] inline float ulpia_post_eq_noise_db(const float noise_var) noexcept
{
    return (noise_var > 0.0F) ? 10.0F * std::log10(noise_var) : ULPIA_MEAS_DEFAULT_NOISE_DB;
}

/**
 * Writes the post-EQ noise (dB) of every UE of one cell: the noise of the UE's group.
 *
 * @param[in]  params        The slot's PUSCH parameters (cell group).
 * @param[in]  cell_dyn_idx  The cell's cuPHY dynamic-parameter index.
 * @param[in]  noise_var_grp Linear noise per UE group, indexed like params.ue_grp_info, or nullptr
 *                           when the slot has none: every UE then gets the default.
 * @param[out] noise_db      Noise per cell-group UE.
 * @param[in]  num_noise     Length of noise_db.
 * @return Must be checked. The number of UEs of the cell.
 */
[[nodiscard]] inline uint32_t ulpia_fill_pusch_noise(const slot_command_api::pusch_params& params,
                                                     const uint16_t cell_dyn_idx, const float* noise_var_grp,
                                                     float* noise_db, const uint32_t num_noise) noexcept
{
    const uint32_t n_ues = (params.cell_grp_info.nUes < slot_command_api::MAX_PUSCH_UE_PER_TTI)
                               ? params.cell_grp_info.nUes
                               : static_cast<uint32_t>(slot_command_api::MAX_PUSCH_UE_PER_TTI);
    uint32_t k = 0;
    for (uint32_t ue = 0; ue < n_ues; ++ue)
    {
        const cuphyPuschUePrm_t& ue_prm = params.ue_info[ue];
        if (ue_prm.pUeGrpPrm == nullptr || ue_prm.pUeGrpPrm->pCellPrm == nullptr ||
            ue_prm.pUeGrpPrm->pCellPrm->cellPrmDynIdx != cell_dyn_idx)
        {
            continue;
        }
        ++k;
        if (noise_db == nullptr || ue >= num_noise)
        {
            continue;
        }
        const uint32_t grp = ue_prm.ueGrpIdx;
        const float    noise_var =
            (noise_var_grp != nullptr && grp < static_cast<uint32_t>(slot_command_api::MAX_PUSCH_UE_GROUPS))
                ? noise_var_grp[grp] : 0.0F;
        noise_db[ue] = ulpia_post_eq_noise_db(noise_var);
    }
    return k;
}

#endif // ULPIA_MEAS_CONV_H
