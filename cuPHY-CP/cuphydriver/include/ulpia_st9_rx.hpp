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
 * @file ulpia_st9_rx.hpp
 * Section Type 9 (post-equalization SINR) decode for the ULPI-A order kernel.
 *
 * The O-RU reports one sinrValue per layer and PRB. The O-DU turns each value into the 1/Ree that
 * cuPHY's ULPI-A demapper reads (pTReeInv_ULPIA) and writes it to the PRB's 12 subcarriers and to
 * every DMRS position of the slot. The helpers are header-only so that the unit tests run them on
 * the host. Device code: C++17, no STL.
 */

#ifndef ULPIA_ST9_RX_H
#define ULPIA_ST9_RX_H

#include <cstdint>

#include "aerial-fh-driver/oran.hpp"
#include "ulpia_cplane_rx.hpp"

/// 1/Ree that the ULPI-A demapper uses where ST9 gives no value: the 5GModel reference value,
/// 10000.0f (40 dB). Held as IEEE-754 bits for cuMemsetD32.
inline constexpr uint32_t ULPIA_REEINV_SEED_BITS = 0x461C4000U;

/// Subcarriers per PRB: the fastest axis of the 1/Ree tensor.
inline constexpr uint32_t ULPIA_REEINV_SC_PER_PRB = 12;

/// PRB axis of the 1/Ree tensor, as PhyPuschAggr describes it (ORAN_MAX_PRB).
inline constexpr uint32_t ULPIA_REEINV_NUM_PRB = 273;

/// Bytes from the start of the frame to the first ST9 section: Ethernet, VLAN, eCPRI header with
/// RTC ID and sequence ID, then the 8-byte ST9 common header.
inline constexpr uint32_t ULPIA_ST9_FIRST_SECTION_OFFSET = ORAN_CMSG_SECT9_FIELDS_OFFSET;

/// One decoded Section Type 9 section.
struct ulpia_st9_section final
{
    uint16_t start_prb;    ///< First PRB of the section
    uint16_t num_prb;      ///< PRB count; numPrbu = 0 already expanded to the whole carrier
    uint32_t sinr_offset;  ///< Byte offset from the start of the frame to the first sinrValue
    uint32_t next_offset;  ///< Byte offset from the start of the frame to the next section
};

/**
 * Index of one element of the slot's 1/Ree tensor (N_SC, N_LAYERS, N_PRB, NH), packed tight as
 * PhyPuschAggr::setup() describes it. The slot's scheduled layer count is the layer stride.
 *
 * @param[in] sc       Subcarrier in the PRB, below ULPIA_REEINV_SC_PER_PRB.
 * @param[in] layer    Layer, below @p n_layers.
 * @param[in] prb      PRB, below ULPIA_REEINV_NUM_PRB.
 * @param[in] h        DMRS position, below the slot's DMRS position count.
 * @param[in] n_layers The slot's scheduled layer count for the cell.
 * @return Must be checked. Element index, in floats.
 */
[[nodiscard]] F_TYPE constexpr uint32_t ulpia_reeinv_index(const uint32_t sc, const uint32_t layer, const uint32_t prb,
                                                           const uint32_t h, const uint32_t n_layers)
{
    return sc + ULPIA_REEINV_SC_PER_PRB * (layer + n_layers * (prb + ULPIA_REEINV_NUM_PRB * h));
}

/**
 * 1/Ree from one sinrValue. The O-RU sends round(SINR x 10^(-ref/10)), so the reference level is
 * one LSB and SINR = sinrValue x 10^(ref/10). A value of 0 or below gives 0: the PRB then adds
 * no weight to the LLRs.
 *
 * @param[in] sinr_value The received sinrValue.
 * @param[in] scale      10^(ref/10), with ref the profile's sinr-reference-level in dB.
 * @return Must be checked. Linear SINR, which the demapper reads as 1/Ree.
 */
[[nodiscard]] F_TYPE constexpr float ulpia_st9_reeinv(const int16_t sinr_value, const float scale)
{
    return (sinr_value > 0) ? static_cast<float>(sinr_value) * scale : 0.0F;
}

/**
 * Reads one big-endian sinrValue.
 *
 * @param[in] pkt    Start of the frame.
 * @param[in] offset Byte offset of the value.
 * @return Must be checked. The two's-complement value.
 */
[[nodiscard]] F_TYPE int16_t ulpia_st9_sinr_value(const uint8_t* pkt, const uint32_t offset)
{
    return static_cast<int16_t>(static_cast<uint16_t>((uint32_t{pkt[offset]} << 8U) | uint32_t{pkt[offset + 1U]}));
}

/// Bytes of RX buffer that the live ULPI-A queue gives each packet: aerial-fh creates its DOCA RX
/// queues with MAX_PKT_SIZE (8192) per packet. A frame never extends past its buffer.
inline constexpr uint32_t ULPIA_RX_PKT_BUF_BYTES = 8192;

/**
 * Byte offset of the end of the message: the eCPRI payload starts after the 4-byte eCPRI common
 * header. The payload length is a wire value, so the end is capped at the packet's RX buffer.
 *
 * @param[in] pkt         Start of the frame.
 * @param[in] frame_bytes Bytes of RX buffer that hold the frame (ULPIA_RX_PKT_BUF_BYTES live, the
 *                        capture's packet size in TB replay).
 * @return Must be checked. Offset of the first byte after the message.
 */
[[nodiscard]] F_TYPE uint32_t ulpia_cplane_msg_end(uint8_t* pkt, const uint32_t frame_bytes)
{
    const uint32_t declared = static_cast<uint32_t>(ORAN_CMSG_HDR_OFFSET) - ULPIA_ECPRI_RTC_ID_SEQ_ID_BYTES +
                              uint32_t{oran_umsg_get_ecpri_payload(pkt)};
    return (declared < frame_bytes) ? declared : frame_bytes;
}

/**
 * Checks the ST9 common header that the O-DU can decode: one uncompressed value per PRB
 * (numSinrPerPrb 0), a start symbol inside the slot, at least one section, and a message long
 * enough for the common header.
 *
 * @param[in] pkt         Start of a frame that ulpia_classify_rx_msg() classified as st9.
 * @param[in] frame_bytes Bytes of RX buffer that hold the frame; see ulpia_cplane_msg_end().
 * @return Must be checked. The number of sections, or 0 when the header cannot be decoded.
 */
[[nodiscard]] F_TYPE uint32_t ulpia_st9_num_sections(uint8_t* pkt, const uint32_t frame_bytes)
{
    if (ulpia_cplane_msg_end(pkt, frame_bytes) < ULPIA_ST9_FIRST_SECTION_OFFSET)
    {
        return 0;
    }
    // numSinrPerPrb is the top 3 bits of the common header's seventh byte (O-RAN CUS 7.4.11).
    const uint8_t num_sinr_per_prb = static_cast<uint8_t>(pkt[ORAN_CMSG_HDR_OFFSET + 6U] >> 5U);
    if (oran_cmsg_sect9_sinr_values_per_prb(num_sinr_per_prb) != 1U || oran_umsg_get_symbol_id(pkt) >= ORAN_ALL_SYMBOLS)
    {
        return 0;
    }
    return oran_cmsg_get_number_of_sections(pkt);
}

/**
 * Reads the section at @p offset and checks it against the message and the 1/Ree tensor.
 *
 * @param[in]  pkt             Start of the frame.
 * @param[in]  offset          Byte offset of the section: ULPIA_ST9_FIRST_SECTION_OFFSET, then
 *                             the previous section's next_offset.
 * @param[in]  carrier_num_prb The cell's uplink PRBs: what numPrbu = 0 stands for.
 * @param[in]  frame_bytes     Bytes of RX buffer that hold the frame; see ulpia_cplane_msg_end().
 * @param[out] section         The decoded section; valid only when the function returns true.
 * @return Must be checked. False when the section fields or its values run past the message, or
 *         its PRBs run past the carrier or the tensor's PRB axis.
 */
[[nodiscard]] F_TYPE bool ulpia_st9_read_section(uint8_t* pkt, const uint32_t offset, const uint16_t carrier_num_prb,
                                                 const uint32_t frame_bytes, ulpia_st9_section& section)
{
    const uint32_t msg_end = ulpia_cplane_msg_end(pkt, frame_bytes);
    if (offset + static_cast<uint32_t>(sizeof(oran_cmsg_sect9)) > msg_end)
    {
        return false;
    }
    uint8_t* const section_buf = pkt + offset;
    const uint8_t  num_prbu    = oran_umsg_get_num_prb_from_section_buf(section_buf);
    // numPrbu = 0 means all PRBs of the carrier, and the receiver ignores startPrbu.
    const uint16_t start_prb = (num_prbu == ORAN_CMESG_ALL_PRBC) ? uint16_t{0}
                                                                  : oran_umsg_get_start_prb_from_section_buf(section_buf);
    const uint16_t num_prb   = oran_cmsg_sect9_num_prb(num_prbu, carrier_num_prb);
    const uint32_t size      = oran_cmsg_sect9_section_size_uncompressed(num_prb, 1U);
    const uint32_t end_prb   = uint32_t{start_prb} + uint32_t{num_prb};
    if (offset + size > msg_end || end_prb > uint32_t{carrier_num_prb} || end_prb > ULPIA_REEINV_NUM_PRB)
    {
        return false;
    }
    section.start_prb   = start_prb;
    section.num_prb     = num_prb;
    section.sinr_offset = offset + static_cast<uint32_t>(sizeof(oran_cmsg_sect9));
    section.next_offset = offset + size;
    return true;
}

/// 32-bit words of a per-layer PRB bitmap over the tensor's PRB axis.
inline constexpr uint32_t ULPIA_ST9_PRB_BITMAP_WORDS = (ULPIA_REEINV_NUM_PRB + 31U) / 32U;

/**
 * The ULPI-A slot is complete: every expected U-plane PRB is ordered, every expected ST9
 * (layer, PRB) pair is written and every expected UE's ST10 is stored. An expected count of 0
 * needs nothing.
 *
 * @param[in] ordered_prbs  U-plane PRBs ordered so far.
 * @param[in] expected_prbs U-plane PRBs of the slot.
 * @param[in] st9_prbs      Unique ST9 (layer, PRB) pairs written so far.
 * @param[in] expected_st9  ST9 (layer, PRB) pairs of the slot; 0 when the cell does not decode ST9.
 * @param[in] st10_ues      Unique UEs whose ST10 is stored so far.
 * @param[in] expected_st10 UEs of the slot; 0 when the cell does not decode ST10.
 * @return Must be checked. True when the kernel can exit with the PRB condition.
 */
[[nodiscard]] F_TYPE constexpr bool ulpia_slot_complete(const uint32_t ordered_prbs, const uint32_t expected_prbs,
                                                        const uint32_t st9_prbs, const uint32_t expected_st9,
                                                        const uint32_t st10_ues, const uint32_t expected_st10)
{
    return ordered_prbs >= expected_prbs && st9_prbs >= expected_st9 && st10_ues >= expected_st10;
}

/// Layer extent of the 1/Ree tensor's allocation (MAX_ULPI_LAYERS).
inline constexpr uint32_t ULPIA_REEINV_MAX_LAYERS = 8;

/// DMRS-position extent of the 1/Ree tensor's allocation (nv::kMaxDmrsSymbols).
inline constexpr uint32_t ULPIA_REEINV_MAX_DMRS_SYMS = 4;

/**
 * Whether the slot's 1/Ree layout fits the tensor's allocation. The extents come from the slot
 * command (FAPI), so the O-DU checks them before it writes.
 *
 * @param[in] n_layers    The slot's scheduled layer count for the cell.
 * @param[in] n_dmrs_syms The slot's DMRS-position count for the cell.
 * @return Must be checked. False when ST9 must not be decoded this slot.
 */
[[nodiscard]] F_TYPE constexpr bool ulpia_reeinv_layout_fits(const uint32_t n_layers, const uint32_t n_dmrs_syms)
{
    return n_layers >= 1U && n_layers <= ULPIA_REEINV_MAX_LAYERS && n_dmrs_syms >= 1U &&
           n_dmrs_syms <= ULPIA_REEINV_MAX_DMRS_SYMS;
}

/// One PUSCH PRB range of a cell and the layers that its ST9 reports cover: layers 0 to
/// n_layers - 1, as the O-DU numbers the ports of a UE group from 1 across all its UEs. Each
/// range is one UE group of the slot.
struct ulpia_st9_range final
{
    uint16_t start_prb;   ///< First PRB
    uint16_t num_prb;     ///< PRB count
    uint8_t  n_layers;    ///< Layers of the range
    uint16_t ue_grp_idx;  ///< The UE group's index in the slot's PUSCH parameters (cell group)
};

/// UE groups of one cell for which the order kernel computes the post-equalization noise. A cell
/// has at most one UE group per UE; groups past this many get no noise value.
inline constexpr uint32_t ULPIA_NOISE_MAX_RANGES = 64;

/**
 * Index of the range (UE group) that holds a whole ST9 section of one layer.
 *
 * @param[in] ranges    The cell's ranges.
 * @param[in] n_ranges  Number of ranges.
 * @param[in] start_prb First PRB of the section.
 * @param[in] num_prb   PRBs of the section.
 * @param[in] layer     Layer of the section.
 * @return Must be checked. The range index, or -1 when no range holds the whole section: its values
 *         then add to no noise value.
 */
[[nodiscard]] F_TYPE constexpr int ulpia_st9_range_of(const ulpia_st9_range* ranges, const uint32_t n_ranges,
                                                      const uint32_t start_prb, const uint32_t num_prb,
                                                      const uint32_t layer)
{
    for (uint32_t r = 0; r < n_ranges; ++r)
    {
        const uint32_t first = ranges[r].start_prb;
        const uint32_t end   = first + ranges[r].num_prb;
        if (layer < ranges[r].n_layers && start_prb >= first && start_prb + num_prb <= end)
        {
            return static_cast<int>(r);
        }
    }
    return -1;
}

/**
 * Post-equalization noise variance (linear) of a UE group from the 1/Ree values that its ST9 gave:
 * the number of values over their sum, which is the formula that cuPHY applies to its own 1/Ree on
 * 7.2a (pusch_rssi.cu). Each value counts once per (layer, PRB): ST9 carries one value per PRB.
 *
 * @param[in] n_values   (layer, PRB) values received.
 * @param[in] reeinv_sum Sum of those 1/Ree values.
 * @return Must be checked. The noise variance, or 0 when no value or no positive sum arrived. 0
 *         keeps cuPHY's UCI DTX gate closed, as it is when no noise value exists.
 */
[[nodiscard]] F_TYPE constexpr float ulpia_post_eq_noise_var(const uint32_t n_values, const float reeinv_sum)
{
    return (n_values > 0U && reeinv_sum > 0.0F) ? static_cast<float>(n_values) / reeinv_sum : 0.0F;
}

/**
 * Unique (layer, PRB) pairs that the slot's ST9 reports of one cell cover. Ranges that overlap in
 * layers and PRBs count once, as the kernel counts them. Host only.
 *
 * @param[in] ranges   The cell's PUSCH ranges this slot.
 * @param[in] n_ranges Number of ranges.
 * @return Must be checked. The ST9 coverage that completes the cell's slot. Pairs past the
 *         tensor's layer or PRB extent are not counted: the kernel cannot write them.
 */
[[nodiscard]] inline uint32_t ulpia_st9_expected_prbs(const ulpia_st9_range* ranges, const uint32_t n_ranges)
{
    constexpr uint32_t kWords = (ULPIA_REEINV_NUM_PRB + 63U) / 64U;
    uint64_t           covered[ULPIA_REEINV_MAX_LAYERS][kWords]{};
    for (uint32_t r = 0; r < n_ranges; ++r)
    {
        const uint32_t layers = (ranges[r].n_layers < ULPIA_REEINV_MAX_LAYERS) ? ranges[r].n_layers : ULPIA_REEINV_MAX_LAYERS;
        const uint32_t end    = uint32_t{ranges[r].start_prb} + ranges[r].num_prb;
        for (uint32_t layer = 0; layer < layers; ++layer)
        {
            for (uint32_t prb = ranges[r].start_prb; prb < end && prb < ULPIA_REEINV_NUM_PRB; ++prb)
            {
                covered[layer][prb / 64U] |= uint64_t{1} << (prb % 64U);
            }
        }
    }
    uint32_t pairs = 0;
    for (const auto& layer_words : covered)
    {
        for (const uint64_t word : layer_words)
        {
            pairs += static_cast<uint32_t>(__builtin_popcountll(word));
        }
    }
    return pairs;
}

#endif // ULPIA_ST9_RX_H
