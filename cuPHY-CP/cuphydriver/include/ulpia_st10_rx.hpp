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
 * @file ulpia_st10_rx.hpp
 * Section Type 10 (RRM measurement) decode for the ULPI-A order kernel.
 *
 * The O-RU sends, per UE, one section with the ueId of one of the UE's layers, then chained
 * measurement reports (O-RAN CUS 7.4.12, 9.2.2). The kernel stores the raw report values of each
 * UE in a per-UE record; the driver converts them to the PUSCH measurements later. The helpers
 * are header-only so that the unit tests run them on the host. Device code: C++17, no STL.
 */

#ifndef ULPIA_ST10_RX_H
#define ULPIA_ST10_RX_H

#include <cstdint>
#include <type_traits>

#include "aerial-fh-driver/oran.hpp"
#include "ulpia_st9_rx.hpp"

/// UE records per cell and slot. A UE's record index is ueId >> L, the UE's ordinal among the
/// cell's PUSCH PDUs of the slot. The order kernel drops an ST10 whose index is not below the
/// slot's PUSCH PDU count (at most this value).
inline constexpr uint32_t ULPIA_ST10_MAX_UES = 64;

/// Layer power values a record holds (the 1/Ree tensor's layer extent).
inline constexpr uint32_t ULPIA_ST10_MAX_LAYERS = ULPIA_REEINV_MAX_LAYERS;

/// Bytes of the ST10 section fields: sectionId, rb, startPrbc, numPrbc (4); reMask, numSymbol
/// (2); ef, ueId (2).
inline constexpr uint32_t ULPIA_ST10_SECTION_BYTES = 8;

/// Bytes of a measurement report header: mf, measTypeId (1); reserved (1); measDataSize (2).
inline constexpr uint32_t ULPIA_ST10_REPORT_HDR_BYTES = 4;

/// Raw ST10 values of one UE for one slot. Trivial, because it lives in device memory that the
/// host maps.
struct ulpia_st10_ue_meas final
{
    uint16_t reports;                             ///< Bit (1 << measTypeId) for each report with a value; 0: none
    int16_t  ue_tae;                              ///< MEAS-UE-TAE: ueTae
    int16_t  ue_freq_offset;                      ///< MEAS-UE-FREQ-OFFSET: ueFreqOffset
    uint8_t  num_layer_power;                     ///< Values received in MEAS-UE-LAYER-POWER, padding included
    uint8_t  reserved;                            ///< Keeps the layer powers 2-byte aligned
    int16_t  layer_power[ULPIA_ST10_MAX_LAYERS];  ///< MEAS-UE-LAYER-POWER: ueLayerPower per layer
};

/// ueId that IF-7 reserves for a report of no single UE. Equals ULPI_UEID_NON_UE_SENTINEL in
/// ulpi_profile.hpp; cell.cpp static_asserts it, because device code does not include that header.
inline constexpr uint16_t ULPIA_ST10_NON_UE_ID = 0x7FFF;

static_assert(std::is_trivial_v<ulpia_st10_ue_meas>, "ulpia_st10_ue_meas lives in host-mapped device memory");

/// 32-bit words of the per-cell bitmap over the UE records.
inline constexpr uint32_t ULPIA_ST10_UE_BITMAP_WORDS = (ULPIA_ST10_MAX_UES + 31U) / 32U;

/// Bytes from the start of the frame to the first ST10 section.
inline constexpr uint32_t ULPIA_ST10_FIRST_SECTION_OFFSET = ORAN_CMSG_SECT10_FIELDS_OFFSET;

/**
 * Reads one ST10 section and its reports.
 *
 * Reports other than TAE, layer power and frequency offset, and reports without a value, are
 * skipped. The reports end at the first one with mf = 0.
 *
 * @param[in]  pkt         Start of a frame that ulpia_classify_rx_msg() classified as st10.
 * @param[in]  offset      Byte offset of the section: ULPIA_ST10_FIRST_SECTION_OFFSET, then the
 *                         previous section's next offset.
 * @param[in]  layer_bits  L: the low L bits of ueId hold the layer, already resolved from the
 *                         profile (never 0).
 * @param[in]  frame_bytes Bytes of RX buffer that hold the frame; see ulpia_cplane_msg_end().
 * @param[out] ue_index    ueId >> L; valid only when the function returns true.
 * @param[out] meas        The UE's values; valid only when the function returns true.
 * @param[out] next_offset Byte offset after the section's last report.
 * @return Must be checked. False when the section or a report runs past the message, the
 *         section has extensions (ef = 1), mf promises a report that is not there, or ueId is the
 *         non-UE identifier.
 */
[[nodiscard]] F_TYPE bool ulpia_st10_read_section(uint8_t* pkt, const uint32_t offset, const uint8_t layer_bits,
                                                  const uint32_t frame_bytes, uint32_t& ue_index,
                                                  ulpia_st10_ue_meas& meas, uint32_t& next_offset)
{
    const uint32_t msg_end = ulpia_cplane_msg_end(pkt, frame_bytes);
    if (offset + ULPIA_ST10_SECTION_BYTES > msg_end)
    {
        return false;
    }
    const uint8_t*  section = pkt + offset;
    const bool      ef      = (section[6] & 0x80U) != 0;
    const uint16_t  ue_id   = static_cast<uint16_t>((uint32_t{section[6] & 0x7FU} << 8U) | section[7]);
    if (ef || ue_id == ULPIA_ST10_NON_UE_ID)
    {
        return false;
    }
    meas = ulpia_st10_ue_meas{};
    uint32_t report = offset + ULPIA_ST10_SECTION_BYTES;
    bool     more   = true;
    while (more)
    {
        if (report + ULPIA_ST10_REPORT_HDR_BYTES > msg_end)
        {
            return false;
        }
        const uint32_t size = oran_cmsg_sect10_meas_size_bytes(pkt + report);
        if (size < ULPIA_ST10_REPORT_HDR_BYTES || report + size > msg_end)
        {
            return false;
        }
        const uint8_t  type = oran_cmsg_sect10_meas_type(pkt + report);
        const uint8_t* data = oran_cmsg_sect10_meas_data(pkt + report);
        const uint32_t data_bytes = size - ULPIA_ST10_REPORT_HDR_BYTES;
        if (type == ORAN_CMSG_MEAS_TYPE_UE_TAE && data_bytes >= 2U)
        {
            meas.ue_tae = oran_cmsg_get_meas_value(data);
            meas.reports |= static_cast<uint16_t>(1U << type);
        }
        else if (type == ORAN_CMSG_MEAS_TYPE_UE_FREQ_OFFSET && data_bytes >= 2U)
        {
            meas.ue_freq_offset = oran_cmsg_get_meas_value(data);
            meas.reports |= static_cast<uint16_t>(1U << type);
        }
        else if (type == ORAN_CMSG_MEAS_TYPE_UE_LAYER_POWER && data_bytes >= 2U)
        {
            const uint32_t values = data_bytes / 2U;
            const uint32_t kept   = (values < ULPIA_ST10_MAX_LAYERS) ? values : ULPIA_ST10_MAX_LAYERS;
            for (uint32_t l = 0; l < kept; ++l)
            {
                meas.layer_power[l] = oran_cmsg_get_meas_value(data + 2U * l);
            }
            meas.num_layer_power = static_cast<uint8_t>(kept);
            meas.reports |= static_cast<uint16_t>(1U << type);
        }
        more = oran_cmsg_sect10_meas_more(pkt + report);
        report += size;
    }
    ue_index    = uint32_t{ue_id} >> layer_bits;
    next_offset = report;
    return true;
}

#endif // ULPIA_ST10_RX_H
