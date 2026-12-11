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

#ifndef PUSCH_TB_FAPI_PACK_HPP
#define PUSCH_TB_FAPI_PACK_HPP

#include <cstdint>

namespace pusch_tb_fapi_pack {

/**
 * TS 38.212 §7.2.1: TB CRC-16 for A ≤ 3824 bits, CRC-24 otherwise.
 */
inline constexpr uint32_t TB_CRC16_MAX_INFO_BITS = 3824;

/**
 * One payload-only D2H into a FAPI-tight host buffer.
 */
struct TbD2hCopy
{
    uint32_t dst_off{};  //!< Host destination offset in the FAPI-tight buffer.
    uint32_t src_off{};  //!< Device source offset in the [payload|CRC|pad] layout.
    uint32_t nbytes{};   //!< Number of payload bytes to copy (no CRC or pad).
};

/**
 * Convert TB size in bits to payload bytes.
 *
 * @param[in] tb_size_bits  Transport-block size in bits.
 * @return Payload size in bytes. Must be used.
 */
[[nodiscard]] inline constexpr uint32_t payload_bytes(uint32_t tb_size_bits) noexcept
{
    return tb_size_bits / 8U;
}

/**
 * TB CRC length in bytes per TS 38.212 §7.2.1.
 *
 * @param[in] tb_size_bits  Transport-block size in bits.
 * @return 2 if A ≤ 3824 bits, otherwise 3. Must be used.
 */
[[nodiscard]] inline constexpr uint8_t crc_size_bytes(uint32_t tb_size_bits) noexcept
{
    return (tb_size_bits > TB_CRC16_MAX_INFO_BITS) ? uint8_t{3} : uint8_t{2};
}

/**
 * Device TB stride: payload + TB CRC + pad so the next TB is 4-byte aligned.
 *
 * @param[in] tb_size_bits  Transport-block size in bits.
 * @return Stride in bytes to the next TB on the device. Must be used.
 */
[[nodiscard]] inline constexpr uint32_t device_stride_bytes(uint32_t tb_size_bits) noexcept
{
    uint32_t const tb_size_bytes = payload_bytes(tb_size_bits) + crc_size_bytes(tb_size_bits);
    uint32_t const pad =
        (static_cast<uint32_t>(sizeof(uint32_t)) - (tb_size_bytes % sizeof(uint32_t))) %
        sizeof(uint32_t);
    return tb_size_bytes + pad;
}

/**
 * Next payload-only copy into a running FAPI-tight host offset.
 *
 * @param[in,out] tight_off       Host write offset; advanced by @p payload_nbytes.
 * @param[in]     src_off         Device offset of this UE's payload.
 * @param[in]     payload_nbytes  Payload size in bytes (no CRC or pad).
 * @return Copy descriptor for one D2H. Must be used.
 */
[[nodiscard]] inline constexpr TbD2hCopy take_copy(uint32_t& tight_off,
                                                   uint32_t src_off,
                                                   uint32_t payload_nbytes) noexcept
{
    TbD2hCopy const copy{tight_off, src_off, payload_nbytes};
    tight_off += payload_nbytes;
    return copy;
}

/**
 * Dest index after walking one UE in cell-grouped order. Call for every UE,
 * including non-ULSCH, so an empty middle cell still consumes a dest slot.
 */
struct PackCellDestStep
{
    bool     ok{true};     //!< False when @c dest_idx would exceed the dest count.
    uint32_t dest_idx{0};  //!< Per-cell dest index for this UE when @c ok is true.
};

/**
 * Advance the per-cell dest index when the UE's cell changes.
 *
 * @param[in]     cell_dyn_idx       This UE's @c cellPrmDynIdx.
 * @param[in,out] prev_cell_dyn_idx  Previous UE's cell index; -1 on the first UE.
 * @param[in,out] cell_idx           Dest slot; incremented on each cell change after the first.
 * @param[in]     n_dests            Number of per-cell host dests.
 * @return Dest step; @c ok is false if @p cell_idx >= @p n_dests. Must be used.
 */
[[nodiscard]] inline PackCellDestStep step_pack_cell_dest(int      cell_dyn_idx,
                                                          int&     prev_cell_dyn_idx,
                                                          uint32_t& cell_idx,
                                                          uint32_t  n_dests) noexcept
{
    if(cell_dyn_idx != prev_cell_dyn_idx)
    {
        if(prev_cell_dyn_idx != -1)
        {
            ++cell_idx;
        }
        prev_cell_dyn_idx = cell_dyn_idx;
    }
    PackCellDestStep step{};
    if(cell_idx >= n_dests)
    {
        step.ok = false;
        return step;
    }
    step.dest_idx = cell_idx;
    return step;
}

/**
 * Sentinel dest for a non-ULSCH UE in @c dest_by_ue[].
 */
inline constexpr uint32_t NO_PACK_D2H_DEST = ~uint32_t{0};

/**
 * FAPI-tight per-cell dest walk: every UE updates dest; only ULSCH UEs
 * (`pdu_bitmap & 1`) are passed to @p on_ulsch_ue as (ue_idx, dest_idx).
 *
 * @tparam GetCellDynIdx  Callable `int(uint16_t ue_idx)`. Unused when @p per_cell is false.
 * @tparam GetPduBitmap   Callable convertible to `uint8_t(uint16_t ue_idx)`.
 * @tparam OnUlschUe      Callable `void(uint16_t ue_idx, uint32_t dest_idx)`.
 * @param[in] n_ues        Number of UEs in the cell group.
 * @param[in] cell_dyn_idx Per-UE cell index getter.
 * @param[in] pdu_bitmap   Per-UE PDU bitmap getter.
 * @param[in] per_cell     True to walk per-cell dests; false uses dest 0 (single buffer).
 * @param[in] n_dests      Number of dests when @p per_cell is true.
 * @param[in] on_ulsch_ue  Invoked for each ULSCH UE.
 * @return False if dest would exceed @p n_dests. Must be used.
 */
template <typename GetCellDynIdx, typename GetPduBitmap, typename OnUlschUe>
[[nodiscard]] inline bool for_each_pack_d2h_ue(uint16_t        n_ues,
                                               GetCellDynIdx&& cell_dyn_idx,
                                               GetPduBitmap&&  pdu_bitmap,
                                               bool            per_cell,
                                               uint32_t        n_dests,
                                               OnUlschUe&&     on_ulsch_ue)
{
    int      prev_cell_dyn_idx = -1;
    uint32_t cell_idx          = 0;
    for(uint16_t ue_idx = 0; ue_idx < n_ues; ++ue_idx)
    {
        uint32_t dest_idx = 0;
        if(per_cell)
        {
            PackCellDestStep const step =
                step_pack_cell_dest(cell_dyn_idx(ue_idx), prev_cell_dyn_idx, cell_idx, n_dests);
            if(!step.ok)
            {
                return false;
            }
            dest_idx = step.dest_idx;
        }
        if((static_cast<uint8_t>(pdu_bitmap(ue_idx)) & 1U) != 0U)
        {
            on_ulsch_ue(ue_idx, dest_idx);
        }
    }
    return true;
}

/**
 * Array form of @c for_each_pack_d2h_ue.
 *
 * @param[in]  n_ues        Number of UEs in the cell group.
 * @param[in]  cell_dyn_idx Per-UE @c cellPrmDynIdx; unused when @p per_cell is false.
 * @param[in]  pdu_bitmap   Per-UE PDU bitmap.
 * @param[in]  per_cell     True to walk per-cell dests; false uses dest 0.
 * @param[in]  n_dests      Number of dests when @p per_cell is true.
 * @param[out] dest_by_ue   Dest for ULSCH UEs; @c NO_PACK_D2H_DEST otherwise.
 * @return False if dest would exceed @p n_dests. Must be used.
 */
[[nodiscard]] inline bool map_pack_d2h_dests(uint16_t       n_ues,
                                             [[maybe_unused]] int const* cell_dyn_idx,
                                             uint8_t const* pdu_bitmap,
                                             bool           per_cell,
                                             uint32_t       n_dests,
                                             uint32_t*      dest_by_ue)
{
    for(uint16_t u = 0; u < n_ues; ++u)
    {
        dest_by_ue[u] = NO_PACK_D2H_DEST;
    }
    return for_each_pack_d2h_ue(
        n_ues,
        [cell_dyn_idx](uint16_t u) { return cell_dyn_idx[u]; },
        [pdu_bitmap](uint16_t u) { return pdu_bitmap[u]; },
        per_cell,
        n_dests,
        [dest_by_ue](uint16_t u, uint32_t dest) { dest_by_ue[u] = dest; });
}

}  // namespace pusch_tb_fapi_pack

#endif // PUSCH_TB_FAPI_PACK_HPP
