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

#ifndef AERIAL_ORAN_CPLANE_MESSAGE_HPP
#define AERIAL_ORAN_CPLANE_MESSAGE_HPP

#include <cstddef>
#include <cstdint>
#include <span>
#include <system_error>

#include <tl/expected.hpp>

#include "oran/bfw_utils.hpp"
#include "oran/cplane_types.hpp"
#include "oran/cplane_utils.hpp"
#include "oran/oran_buf.hpp"
#include "oran/oran_export.hpp"

namespace aerial::oran {

/// Counting result: header packets + extra chain mbufs for dynamic BFW.
struct ORAN_EXPORT CPlanePacketCount final {
    std::size_t num_packets{};     //!< Header mbufs (one per C-plane packet)
    std::size_t num_chain_mbufs{}; //!< Extra chain mbufs for BFW chaining
};

/// BFW serialization context: dynamic BFW sources + global chaining flag.
/// Mirrors `BfwSlotState::dynamic_source_descriptors` + `chaining_enabled`; grouped
/// here so the serializer takes a single "BFW state" argument instead of two
/// correlated parameters.
///
/// @pre `sources` and every `DynamicBfwSource` it references (including the
///      memory they point at via `host_bfws`/`device_bfws`) must remain valid
///      for the full duration of the `prepare_cplane_message` call; the
///      serializer only reads them and does not extend their lifetime.
struct ORAN_EXPORT BfwSerializeContext final {
    std::span<const DynamicBfwSource> sources; //!< Caller-owned dynamic BFW sources
    bool chaining_enabled{};                   //!< Dynamic-BFW chaining enabled
};

/**
 * Prepare C-plane message packets
 *
 * Creates C-plane packets from message information, handling fragmentation
 * across multiple packets when sections don't fit in MTU.
 *
 * @tparam BufferType Type satisfying CPlaneBuffer concept
 * @tparam Extent Span extent (static or dynamic)
 * @param[in] info Message information containing headers and section pool offset
 * @param[in] sections Span of sections for this message (from CPlaneSlotData::get_sections)
 * @param[in,out] flow Flow for packet templates and sequence IDs
 * @param[in,out] peer Peer for timestamp tracking
 * @param[in,out] buffers Span of buffer objects to fill
 * @param[in] mtu Maximum transmission unit size in bytes
 * @param[in] bfw BFW serialization context (sources + chaining flag; defaults to empty/off)
 * @return Number of packets created, or error code
 */
template <CPlaneBuffer BufferType, std::size_t EXTENT = std::dynamic_extent>
[[nodiscard]] tl::expected<std::uint16_t, std::error_code> prepare_cplane_message(
        const OranCPlaneMsgInfo &info,
        std::span<const OranCPlaneSectionInfo> sections,
        OranFlow &flow,
        OranPeer &peer,
        std::span<BufferType, EXTENT> buffers,
        std::uint16_t mtu,
        const BfwSerializeContext &bfw = {});

/**
 * Count required C-plane packets for a single message
 *
 * Calculates how many packets will be needed for one C-plane message,
 * accounting for MTU limitations and section fragmentation.
 *
 * @param[in] info Message information
 * @param[in] sections Sections for this message (from CPlaneSlotData::get_sections)
 * @param[in] mtu Maximum transmission unit size in bytes
 * @param[in] chaining_enabled Dynamic-BFW chaining mode (adds chain-mbuf count)
 * @param[in] dynamic_bfw Dynamic BFW sources for bundle sizing. An empty span
 *            means the message has no dynamic BFW.
 * @return Packet + chain mbuf count, or error code
 */
[[nodiscard]] ORAN_EXPORT tl::expected<CPlanePacketCount, std::error_code> count_cplane_packets(
        const OranCPlaneMsgInfo &info,
        std::span<const OranCPlaneSectionInfo> sections,
        std::uint16_t mtu,
        bool chaining_enabled = false,
        std::span<const DynamicBfwSource> dynamic_bfw = {});

/**
 * Count required C-plane packets
 *
 * Calculates how many packets will be needed to send the given C-plane
 * messages, accounting for MTU limitations and section fragmentation.
 *
 * @param[in] slot_data Container with messages and sections
 * @param[in] mtu Maximum transmission unit size in bytes
 * @return Total packet + chain mbuf count, or error code
 */
[[nodiscard]] ORAN_EXPORT tl::expected<CPlanePacketCount, std::error_code>
count_cplane_packets(const CPlaneSlotData &slot_data, std::uint16_t mtu);

} // namespace aerial::oran

#endif // AERIAL_ORAN_CPLANE_MESSAGE_HPP
