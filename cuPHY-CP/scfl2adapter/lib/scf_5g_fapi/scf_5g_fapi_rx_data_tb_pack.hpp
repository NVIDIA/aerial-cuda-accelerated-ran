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

#ifndef SCF_5G_FAPI_RX_DATA_TB_PACK_HPP
#define SCF_5G_FAPI_RX_DATA_TB_PACK_HPP

#include <cstdint>
#include <cstring>

namespace scf_5g_fapi::rx_data_tb {

/**
 * Cursors over a payload-only nvIPC buffer.
 *
 * `src_off` visits every ULSCH UE; `dst_off` visits CRC-pass UEs only.
 */
struct PackCursor
{
    uint32_t src_off{};  //!< Byte offset of the next source TB payload.
    uint32_t dst_off{};  //!< Byte offset of the next compacted CRC-pass payload.
};

/**
 * Advance the source cursor over one ULSCH TB payload.
 *
 * @param[in]     buf            nvIPC payload buffer.
 * @param[in,out] cursor         Source offset is advanced by @p payload_bytes.
 * @param[in]     payload_bytes  TB payload size in bytes (no CRC or pad).
 * @return Pointer to this UE's payload in @p buf. Must be used.
 */
[[nodiscard]] inline uint8_t* take_src(uint8_t* buf, PackCursor& cursor, uint32_t payload_bytes) noexcept
{
    uint8_t* const src = buf + cursor.src_off;
    cursor.src_off += payload_bytes;
    return src;
}

/**
 * Place a CRC-pass TB at the destination cursor; memmove only when a CRC-fail
 * UE left a gap.
 *
 * @param[in,out] buf            nvIPC payload buffer.
 * @param[in,out] cursor         Destination offset is advanced by @p payload_bytes.
 * @param[in]     src            Payload returned by take_src for this UE.
 * @param[in]     payload_bytes  TB payload size in bytes.
 */
inline void place_crc_pass(uint8_t* buf,
                           PackCursor& cursor,
                           uint8_t const* src,
                           uint32_t payload_bytes) noexcept
{
    uint8_t* const dst = buf + cursor.dst_off;
    if (src != dst)
    {
        std::memmove(dst, src, payload_bytes);
    }
    cursor.dst_off += payload_bytes;
}

}  // namespace scf_5g_fapi::rx_data_tb

#endif // SCF_5G_FAPI_RX_DATA_TB_PACK_HPP
