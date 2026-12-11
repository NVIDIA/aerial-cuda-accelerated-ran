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

#ifndef NV_CELL_ID_TYPES_HPP_INCLUDED_
#define NV_CELL_ID_TYPES_HPP_INCLUDED_

#include <cstdint>
#include <optional>
#include <type_traits>
#include <unordered_map>

#include <NamedType/named_type.hpp>

namespace nv {

//! Per-L2-instance cell index (0..cell_num-1); what L2 puts in nv_ipc_msg_t::cell_id.
using MacCellId =
        fluent::NamedType<std::int32_t, struct MacCellIdTag, fluent::Comparable, fluent::Hashable>;

//! L1-global cell index; what cuphydriver and the FAPI handle_id use.
using PhyCellId =
        fluent::NamedType<std::int32_t, struct PhyCellIdTag, fluent::Comparable, fluent::Hashable>;

static_assert(sizeof(MacCellId) == sizeof(std::int32_t));
static_assert(sizeof(PhyCellId) == sizeof(std::int32_t));
static_assert(std::is_default_constructible_v<MacCellId>);
static_assert(std::is_default_constructible_v<PhyCellId>);
static_assert(std::is_standard_layout_v<MacCellId>, "MacCellId must be standard-layout");
static_assert(std::is_standard_layout_v<PhyCellId>, "PhyCellId must be standard-layout");
static_assert(std::is_trivially_copyable_v<MacCellId>, "MacCellId must stay trivially copyable (NVLOG/fmtlog queues decayed copies)");
static_assert(std::is_trivially_copyable_v<PhyCellId>, "PhyCellId must stay trivially copyable (NVLOG/fmtlog queues decayed copies)");
// NamedType() = default exists (joboccara/NamedType@76668abe, named_type_impl.hpp:63),
// but the underlying `T value_;` has no NSDMI (line 121): a bare `MacCellId x;`
// is DEFAULT-initialized and holds an indeterminate value. Rule for this
// change: never declare a bare cell id — always value-initialize
// (`MacCellId x{};`) or construct from a raw value.

using mac_to_phy_cell_map = std::unordered_map<MacCellId, PhyCellId>; //!< keyed by MAC id
using phy_to_mac_cell_map = std::unordered_map<PhyCellId, MacCellId>; //!< keyed by PHY id

/**
 * @brief Look up the PHY cell id for a given MAC cell id.
 *
 * Pure map lookup — the map is always used. An unmapped key yields
 * std::nullopt ('not found' is distinct from 'cell 0'). Callers that want
 * the legacy 0-on-miss value should unwrap with .value_or(PhyCellId{0}).
 *
 * The identity (single-L2) case — where MAC and PHY ids are numerically
 * identical — is a one-liner at the call site (PhyCellId{mac_cell_id.get()})
 * and does not belong here.
 *
 * @param[in] map          The MAC→PHY cell-id map.
 * @param[in] mac_cell_id  The MAC cell id to look up.
 *
 * @return The PHY cell id, or std::nullopt if @p mac_cell_id is not in @p map.
 */
[[nodiscard]] inline std::optional<PhyCellId> lookup_phy_cell_id(
        const mac_to_phy_cell_map &map,
        const MacCellId mac_cell_id) noexcept {
    const auto it = map.find(mac_cell_id);
    return (it != map.end()) ? std::optional<PhyCellId>{it->second} : std::nullopt;
}

/**
 * @brief Look up the MAC cell id for a given PHY cell id.
 *
 * Mirror of lookup_phy_cell_id(): pure map lookup, no mode parameter.
 * An unmapped key yields std::nullopt ('not found' is distinct from 'cell 0').
 *
 * @param[in] map          The PHY→MAC cell-id map.
 * @param[in] phy_cell_id  The PHY cell id to look up.
 *
 * @return The MAC cell id, or std::nullopt if @p phy_cell_id is not in @p map.
 */
[[nodiscard]] inline std::optional<MacCellId> lookup_mac_cell_id(
        const phy_to_mac_cell_map &map,
        const PhyCellId phy_cell_id) noexcept {
    const auto it = map.find(phy_cell_id);
    return (it != map.end()) ? std::optional<MacCellId>{it->second} : std::nullopt;
}

} // namespace nv

#endif // NV_CELL_ID_TYPES_HPP_INCLUDED_
