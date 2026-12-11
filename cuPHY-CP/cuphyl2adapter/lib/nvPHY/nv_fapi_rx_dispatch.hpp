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

#if !defined(NV_FAPI_RX_DISPATCH_HPP_INCLUDED_)
#define NV_FAPI_RX_DISPATCH_HPP_INCLUDED_

// Pure FCIS cores backing PHY_module::process_fapi_messages() and its
// dispatch helpers (nv_phy_slot_dispatch.cpp). Split into this standalone,
// dependency-light header -- rather than declared inline in nv_phy_module.hpp
// -- so they are independently unit-testable (e.g. from
// tests/test_nvphy_fapi_tasks.cpp) without pulling in PHY_module's full
// transitive dependency set (CUDA/cuphydriver/OAM/yaml headers).

#include <algorithm>
#include <cstdint>
#include <optional>

#include <wise_enum/wise_enum.h>

#include "scf_5g_fapi.h"

namespace nv
{

/**
 * Outcome of PHY_module::try_drop_stale_direct_cplane_payload() for one
 * payload-lane message.
 */
WISE_ENUM_CLASS((StaleCplaneOutcome, std::uint8_t),
    Keep,     //!< Fresh enough -- proceed to store_slot_message().
    Dropped); //!< Later than allowed_fapi_latency; message released (ERROR.indication per late_fapi_error_code()).

/**
 * Outcome of PHY_module::store_slot_message() for one payload-lane message.
 */
WISE_ENUM_CLASS((StoreSlotOutcome, std::uint8_t),
    Stored,                  //!< Retained in slot storage.
    Dropped,                 //!< Released; the slot's payload is degraded.
    DroppedL1NotRunning,     //!< Released on purpose: L1 is in recovery or exit, payload is shed.
    DroppedUncommittedCell); //!< Released; the cell is outside the slot's fixed committed snapshot.

/// Which PHY_module::process_fapi_messages() lane a received FAPI message
/// belongs to. Composes the is_immediate_non_slot_msg() / is_parallel_nonslot_msg()
/// / is_control_lane_msg() classifiers with the SFN_SLOT_INVALID check so the
/// drain loop dispatches on one closed set instead of an if/else chain.
WISE_ENUM_CLASS((FapiRxLane, std::uint8_t),
    Immediate,       //!< Bypasses slot storage entirely (PARAM).
    ParallelNonSlot, //!< CONFIG/START/STOP/CV mem-bank config offloaded to the nonslot_lp worker.
    StoredNonSlot,   //!< Other non-slot messages: store + drain via on_msg().
    ControlLane,     //!< SLOT.ind / SLOT.resp / ERROR.ind -- processed inline, no slot storage.
    Payload);        //!< DL_TTI/UL_TTI/TX_DATA etc. -- slot-ring storage + EOM dispatch.

// classify_fapi_rx_lane() (msg_id + decoded SFN/slot -> FapiRxLane) is defined
// with internal linkage in the anonymous namespace of nv_phy_slot_dispatch.cpp,
// its only caller -- not declared here. Two reasons it isn't inline in this
// header like the pure predicates below: (1) it depends on
// is_nonslot_lp_message(), which lives in nv_phy_non_slot_dispatch.cpp, part of
// the nvphy static library -- pulling that in risks a duplicate-symbol conflict
// with the lightweight nv-only test targets that stub out
// nv_phy_driver_proxy.cpp's l2a_cpu_tracing_mode(); and (2) that same
// dependency means it cannot be constexpr. This also means it has no unit
// test in tests/test_nvphy_fapi_tasks.cpp (documented follow-up).

/**
 * Pure predicate: has every active cell reported EOM for this ring slot?
 * Defined inline here (fully self-contained -- no external calls) so it is
 * independently unit-testable without transport or GPU, and without pulling
 * in any additional link dependency.
 *
 * @param[in] store_eom_bitmap Per-ring accumulated EOM bitmap (one bit per cell).
 * @param[in] active_snapshot  Active-cell bitmap snapshotted for this ring slot.
 * @return true when @p active_snapshot is non-zero and every active-cell bit
 *         is also set in @p store_eom_bitmap. Return value must be checked.
 */
[[nodiscard]] inline bool eom_bitmap_complete(const uint64_t store_eom_bitmap, const uint64_t active_snapshot) noexcept
{
    return active_snapshot != 0U && ((store_eom_bitmap & active_snapshot) == active_snapshot);
}

/**
 * Pure decision for PHY_module::try_drop_stale_direct_cplane_payload(): keep a
 * direct-C-plane payload or drop it as late. Same rule as the legacy
 * phy::check_sfn_slot(): a message later than allowed_fapi_latency is rejected.
 * A late payload never ends L1. Defined inline here (fully self-contained) for
 * the same testability reason as eom_bitmap_complete() above.
 *
 * @param[in] slot_interval        FAPI latency for this slot (get_fapi_latency()).
 * @param[in] allowed_fapi_latency Configured allowed_fapi_latency, in slots.
 * @return StaleCplaneOutcome::Keep when @p slot_interval <= @p allowed_fapi_latency;
 *         Dropped otherwise. Return value must be checked.
 */
[[nodiscard]] inline StaleCplaneOutcome stale_direct_cplane_decision(
    const uint32_t slot_interval,
    const uint32_t allowed_fapi_latency) noexcept
{
    return slot_interval <= allowed_fapi_latency ? StaleCplaneOutcome::Keep : StaleCplaneOutcome::Dropped;
}

/**
 * Latency limit for the direct-C-plane payload gate: allowed_fapi_latency,
 * capped at the EOM limit. A payload later than the EOM limit is dropped at
 * EOM anyway, without ERROR.indication, so it is rejected at ingress instead.
 *
 * @param[in] allowed_fapi_latency Configured allowed_fapi_latency, in slots.
 * @param[in] eom_limit            Latest slot interval EOM still launches, in slots.
 * @return The smaller of the two.
 */
[[nodiscard]] inline uint32_t direct_cplane_max_latency(
    const uint32_t allowed_fapi_latency,
    const uint32_t eom_limit) noexcept
{
    return std::min(allowed_fapi_latency, eom_limit);
}

/**
 * ERROR.indication code for a payload dropped as late. Same mapping as the
 * legacy phy::check_sfn_slot().
 *
 * @param[in] msg_id FAPI message id of the dropped payload.
 * @return SFN_OUT_OF_SYNC for DL_TTI/UL_TTI, MSG_INVALID_SFN for UL_DCI/TX_DATA,
 *         std::nullopt for other messages (no ERROR.indication).
 */
[[nodiscard]] inline std::optional<scf_fapi_error_codes_t> late_fapi_error_code(const uint8_t msg_id) noexcept
{
    switch (msg_id)
    {
    case SCF_FAPI_DL_TTI_REQUEST:
    case SCF_FAPI_UL_TTI_REQUEST:
        return SCF_ERROR_CODE_SFN_OUT_OF_SYNC;
    case SCF_FAPI_UL_DCI_REQUEST:
    case SCF_FAPI_TX_DATA_REQUEST:
        return SCF_ERROR_CODE_MSG_INVALID_SFN;
    default:
        return std::nullopt;
    }
}

/**
 * Pure predicate for PHY_module::close_unbound_slot_at_eom(): has the ring
 * already been rebound to a different, still-live slot? If so, the caller
 * must not release_stored_slot_messages() -- that call resolves by ring
 * index, not by tracked slot, and would release the other slot's buffers.
 * Defined inline here (fully self-contained) for the same testability reason
 * as eom_bitmap_complete() above.
 *
 * @param[in] has_slot     FapiSlotMessageStorage::has_slot() for this ring.
 * @param[in] tracked_slot FapiSlotMessageStorage::tracked_slot() for this ring;
 *                         only meaningful when @p has_slot is true.
 * @param[in] ss_msg_u32   SFN/slot the caller is trying to close.
 * @return true when @p has_slot is true and @p tracked_slot differs from
 *         @p ss_msg_u32. Return value must be checked.
 */
[[nodiscard]] inline bool ring_rebound_to_other_slot(const bool has_slot, const uint32_t tracked_slot, const uint32_t ss_msg_u32) noexcept
{
    return has_slot && tracked_slot != ss_msg_u32;
}

/**
 * Pure predicate for PHY_module::dispatch_payload_msg(): release a UL_BFW_CVI.req
 * at ingest instead of storing it? ULPI-A cells send no UL BFW C-plane, so the
 * request is released without an error indication. Defined inline here (fully
 * self-contained) for the same testability reason as eom_bitmap_complete() above.
 *
 * @param[in] is_ul_bfw_cvi_req  True when the message is UL_BFW_CVI.req.
 * @param[in] cell_id            Message cell index; negative or >= 64 never matches.
 * @param[in] ulpi_a_cell_bitmap PHY_module::ulpi_a_cell_bitmap() (one bit per cell).
 * @return true when @p is_ul_bfw_cvi_req is true and the bit for @p cell_id is set.
 *         Return value must be checked.
 */
[[nodiscard]] inline bool release_ul_bfw_for_ulpi_a_cell(const bool is_ul_bfw_cvi_req, const int32_t cell_id, const uint64_t ulpi_a_cell_bitmap) noexcept
{
    return is_ul_bfw_cvi_req && cell_id >= 0 && cell_id < 64 &&
           ((ulpi_a_cell_bitmap >> static_cast<uint32_t>(cell_id)) & 1ULL) != 0ULL;
}

} // namespace nv

#endif // NV_FAPI_RX_DISPATCH_HPP_INCLUDED_
