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
 * @file ulpia_cplane_rx.hpp
 * The O-RU's uplink C-plane messages in the ULPI-A RX queue.
 *
 * When the ULPI-A profile enables Section Type 9 or 10, the NIC steers the O-RU's eCPRI real-time
 * control messages on the ULPI-A eAxCs into the ULPI-A RX queue, next to the equalized U-plane.
 * The ULPI-A order kernel classifies each received packet with these helpers. They are header-only
 * so that the unit tests run them on the host.
 */

#ifndef ULPIA_CPLANE_RX_H
#define ULPIA_CPLANE_RX_H

#include <cstdint>

#include "aerial-fh-driver/oran.hpp"

/// What one packet in the ULPI-A RX queue carries.
enum class ulpia_rx_msg_kind : uint8_t
{
    uplane,  ///< eCPRI IQ data: equalized layer IQ
    st9,     ///< eCPRI real-time control, Section Type 9: post-equalization SINR
    st10,    ///< eCPRI real-time control, Section Type 10: RRM measurement reports
    other,   ///< Another eCPRI message type or section type, or a C-plane message shorter than its common header
};

/// The counter that one received C-plane message adds to.
enum class ulpia_cplane_rx_counter : uint8_t
{
    st9,             ///< Section Type 9 of the kernel's slot
    st10,            ///< Section Type 10 of the kernel's slot
    next_slot_st9,   ///< Section Type 9 of a later slot; the next kernel counts it as its own
    next_slot_st10,  ///< Section Type 10 of a later slot
    dropped,         ///< Not a report of this slot or a later one: an earlier slot, or a kind other than ST9/ST10
};

/// Bytes that ecpriPayload counts before the radio application message of a real-time control
/// message: RTC ID and sequence ID. ecpriPayload does not count the 4-byte eCPRI common header.
inline constexpr uint16_t ULPIA_ECPRI_RTC_ID_SEQ_ID_BYTES = 4;

/// Smallest eCPRI payload of a real-time control message that holds the radio application common
/// header up to sectionType.
inline constexpr uint16_t ULPIA_CPLANE_MIN_ECPRI_PAYLOAD =
    static_cast<uint16_t>(ULPIA_ECPRI_RTC_ID_SEQ_ID_BYTES + sizeof(struct oran_cmsg_radio_app_hdr));
static_assert(sizeof(struct oran_cmsg_radio_app_hdr) == 6U, "radio application common header ends with sectionType");

/**
 * Classifies one received packet by its eCPRI message type and, for real-time control, by its
 * section type. Reads only the eCPRI header and the radio application common header.
 *
 * @param[in] pkt Start of the Ethernet frame, as the RX queue stores it.
 * @return Must be checked. What the packet carries.
 */
[[nodiscard]] F_TYPE ulpia_rx_msg_kind ulpia_classify_rx_msg(uint8_t* pkt)
{
    const uint8_t msg_type = oran_msg_get_message_type(pkt);
    if (msg_type == ECPRI_MSG_TYPE_IQ)
    {
        return ulpia_rx_msg_kind::uplane;
    }
    if (msg_type != ECPRI_MSG_TYPE_RTC || oran_umsg_get_ecpri_payload(pkt) < ULPIA_CPLANE_MIN_ECPRI_PAYLOAD)
    {
        return ulpia_rx_msg_kind::other;
    }
    switch (oran_cmsg_get_section_type(pkt))
    {
    case ORAN_CMSG_SECTION_TYPE_9:
        return ulpia_rx_msg_kind::st9;
    case ORAN_CMSG_SECTION_TYPE_10:
        return ulpia_rx_msg_kind::st10;
    default:
        return ulpia_rx_msg_kind::other;
    }
}

/**
 * Picks the counter for one received C-plane message.
 *
 * @param[in] kind      What the message carries; uplane is not a C-plane message and gives dropped.
 * @param[in] slot_diff The message's slot minus the kernel's slot (calculate_slot_difference()).
 * @return Must be checked. The counter that the message adds to.
 */
[[nodiscard]] F_TYPE constexpr ulpia_cplane_rx_counter ulpia_cplane_rx_counter_for(const ulpia_rx_msg_kind kind,
                                                                                   const int32_t slot_diff)
{
    if (slot_diff < 0 || (kind != ulpia_rx_msg_kind::st9 && kind != ulpia_rx_msg_kind::st10))
    {
        return ulpia_cplane_rx_counter::dropped;
    }
    if (slot_diff == 0)
    {
        return (kind == ulpia_rx_msg_kind::st9) ? ulpia_cplane_rx_counter::st9 : ulpia_cplane_rx_counter::st10;
    }
    return (kind == ulpia_rx_msg_kind::st9) ? ulpia_cplane_rx_counter::next_slot_st9
                                            : ulpia_cplane_rx_counter::next_slot_st10;
}

/**
 * Whether a C-plane message belongs to a later slot's kernel, so the kernel that receives it must
 * not release its RX batch. A dropped message holds nothing back: its slot fields may not even be
 * slot fields.
 *
 * @param[in] counter The counter that ulpia_cplane_rx_counter_for() chose for the message.
 * @return Must be checked. True for a later slot's Section Type 9 or 10.
 */
[[nodiscard]] F_TYPE constexpr bool ulpia_cplane_rx_is_later_slot(const ulpia_cplane_rx_counter counter)
{
    return counter == ulpia_cplane_rx_counter::next_slot_st9 || counter == ulpia_cplane_rx_counter::next_slot_st10;
}

#endif // ULPIA_CPLANE_RX_H
