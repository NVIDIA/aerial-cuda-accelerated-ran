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

// nv_phy_slot_dispatch.cpp
//
// Store-and-dispatch slot path for NvPhyModule.
// Compiled only when ENABLE_FAPI_STORE_REPLAY=ON (see CMakeLists.txt).
// No #ifdef ENABLE_FAPI_STORE_REPLAY guards inside this file.

#include "nv_phy_module.hpp"
#include "nv_l2a_task_tracing.hpp"
#include "nv_phy_driver_proxy.hpp"
#include "nv_phy_l1_recovery.hpp"
#include "nv_scope_exit.hpp"
#include "aerial/casts/casts.hpp"
#include "scf_5g_fapi.h"
#include "scf_5g_fapi_msg_helpers.hpp"
#include "nv_dl_aggr_tasks.hpp"
#include "nv_ul_aggr_tasks.hpp"
#include "oran_utils/conversion.hpp"
#include <algorithm>
#include <task_instrumentation/task_instrumentation_v3.hpp>
#include "nv_tx_data_h2d_helpers.hpp"
#include "nv_fapi_message_storage.hpp"
#include "nv_fapi_pdu_utils.hpp"
#include "enum_utils.hpp"
#include "scf_5g_fapi_message_context.hpp"
#include <atomic>
#include "nv_fapi_rx_dispatch.hpp"
#include <bit>
#include <cassert>
#include <cstddef>
#include <exception>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

#define TAG (NVLOG_TAG_BASE_L2_ADAPTER + 6) // "L2A.MODULE"
// Mirrors the canonical definition in nv_phy_module.cpp:34 — kept here so
// publish_slot_command can emit the same per-slot diagnostic line as
// process_phy_commands. Keep the two definitions in sync.
#define TAG_PROCESSING_TIMES (NVLOG_TAG_BASE_L2_ADAPTER + 11) // "L2A.PROCESSING_TIMES"

namespace nv
{

namespace {
constexpr uint32_t CH_UL_PUSCH = static_cast<uint32_t>(nv::UlChMask::PUSCH);
constexpr uint32_t CH_UL_PRACH = static_cast<uint32_t>(nv::UlChMask::PRACH);
constexpr uint32_t CH_UL_PUCCH = static_cast<uint32_t>(nv::UlChMask::PUCCH);
constexpr uint32_t CH_UL_SRS   = static_cast<uint32_t>(nv::UlChMask::SRS);
constexpr uint32_t CH_PDCCH      = 1U << DL_TTI_PDU_TYPE_PDCCH;
constexpr uint32_t CH_PDSCH      = 1U << DL_TTI_PDU_TYPE_PDSCH;
constexpr uint32_t CH_CSIRS      = 1U << DL_TTI_PDU_TYPE_CSI_RS;
constexpr uint32_t CH_SSB        = 1U << DL_TTI_PDU_TYPE_SSB;
constexpr uint32_t CH_DL_TTI_ALL = CH_PDCCH | CH_PDSCH | CH_CSIRS | CH_SSB;

// Allow a short burst of ring-reuse drops for startup / mixed DL+UL latency slips,
// but keep a fatal escape hatch for a permanently stuck task.
constexpr uint32_t kMaxConsecutiveRingReuseDrops = 8U;

// Direct C-plane timing is checked against the slot-map reference timestamp.
// If FAPI store-replay delivers a slot more than kMaxDirectCplaneStaleSlotInterval
// behind the current SLOT.ind, that slot cannot be recovered by workers; drop it
// before allocating C-plane slot maps. Keep a bounded guard so a permanent
// producer/consumer skew still fails loudly. The first
// kStartupDirectCplaneWarmupSfns SFNs still use that stale check, but consecutive
// stale drops in the window do not consume the fatal budget (boot transients).
// On-time slots in the window are launched.
// Late payloads at ingress follow the legacy phy::check_sfn_slot() instead:
// ERROR.indication to L2, and no count toward the fatal budget.
constexpr uint32_t kMaxDirectCplaneStaleSlotInterval = 1U;
constexpr uint32_t kMaxDirectCplaneConsecutiveStaleDrops = 80U;
constexpr uint16_t kStartupDirectCplaneWarmupSfns = 4U;

[[nodiscard]] bool is_startup_direct_cplane_warmup_slot(uint32_t slot_u32)
{
    const sfn_slot_t ss{.u32 = slot_u32};
    return ss.u16.sfn < kStartupDirectCplaneWarmupSfns;
}

[[nodiscard]] std::chrono::nanoseconds slot_dispatch_now_ns()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch());
}

/**
 * @brief Number of even-split C-plane batches for @p pending_cells and pool size @p pool_size.
 *
 * @param[in] pending_cells Pending cell count for this direction (@c CplaneBatchAccum::n_pending).
 * @param[in] pool_size     Cached C-plane worker-pool size for this direction.
 * @return 0 if @p pending_cells is 0; otherwise @c min(pending_cells, pool_size_eff),
 *         where @c pool_size_eff is 1 if @p pool_size is 0 else @p pool_size.
 */
[[nodiscard]] uint8_t cplane_num_batches(const uint8_t pending_cells, const uint8_t pool_size) noexcept
{
    if (pending_cells == 0U)
    {
        return 0U;
    }
    const uint8_t pool_size_eff = (pool_size == 0U) ? 1U : pool_size;
    return pending_cells < pool_size_eff ? pending_cells : pool_size_eff;
}

/**
 * @brief Cell count for even-split batch @p batch_index of @p num_batches covering @p pending_cells.
 *
 * First @c pending_cells % num_batches batches are one cell larger. Caller must pass
 * @p num_batches > 0 (the planner returns early when @c pending_cells == 0, so
 * @c cplane_num_batches never yields 0 at this call site).
 *
 * @param[in] pending_cells Pending cell count for this direction.
 * @param[in] num_batches   Batch count from @c cplane_num_batches; must be > 0.
 * @param[in] batch_index   Batch index in @c [0, num_batches).
 * @return Cells assigned to batch @p batch_index; sizes differ by at most one.
 */
[[nodiscard]] uint8_t cplane_batch_size(
    const uint8_t pending_cells, const uint8_t num_batches, const uint8_t batch_index) noexcept
{
    const auto base = static_cast<uint8_t>(pending_cells / num_batches);
    const auto rem  = static_cast<uint8_t>(pending_cells % num_batches);
    return static_cast<uint8_t>(base + (batch_index < rem ? 1U : 0U));
}
} // namespace

slot_command_api::slot_info_t*
PHY_module::ul_order_scratch_sym_prb_info(uint32_t ring_idx, uint32_t channel_idx, uint32_t cell_idx)
{
#ifdef ENABLE_FAPI_STORE_REPLAY
    if (ring_idx >= SLOT_STORAGE_DEPTH || channel_idx >= kUlOrderScratchChannels
        || cell_idx >= total_cell_num) [[unlikely]]
    {
        return nullptr;
    }

    // Every scratch entry is pre-allocated at init (PHY_module ctor) and re-armed per
    // slot by reset_ul_order_scratch, so the live worker path must not allocate here: a
    // make_unique would heap-alloc on the hot path and throw across
    // resolve_ul_order_scratch's noexcept boundary. Return the pre-allocated entry, or
    // nullptr if unexpectedly absent (callers null-check).
    return ul_order_scratch_[ring_idx][channel_idx][cell_idx].get();
#else
    static_cast<void>(ring_idx);
    static_cast<void>(channel_idx);
    static_cast<void>(cell_idx);
    return nullptr;
#endif
}

void PHY_module::prealloc_ul_order_scratch()
{
#ifdef ENABLE_FAPI_STORE_REPLAY
    // total_cell_num is initialized from the configured cell_group_num and remains
    // fixed for the lifetime of PHY_module; runtime cell-count reconfiguration is
    // not supported. Allocate UL order-scratch entries for that fixed configured-cell
    // range. Per-slot reset and worker-side lookup paths never allocate on live
    // traffic. An entry that fails to allocate stays null; merge, reset and resolve
    // all treat a null entry as empty.
    for (auto& by_ring : ul_order_scratch_)
    {
        for (auto& by_cell : by_ring)
        {
            for (uint32_t cell_idx = 0; cell_idx < total_cell_num; ++cell_idx)
            {
                auto& scratch = by_cell[cell_idx];
                if (scratch != nullptr)
                {
                    continue;
                }
                try
                {
                    scratch = std::make_unique<slot_command_api::slot_info_t>();
                }
                catch (...)
                {
                    // Fail fast: a missing configured-cell scratch entry would drop
                    // that cell/channel's UL order PRBs and wedge the order kernel.
                    NVLOGF_FMT(TAG, AERIAL_L2ADAPTER_EVENT,
                               "prealloc_ul_order_scratch: failed to allocate a UL order scratch entry; cannot run UL ordering");
                }
            }
        }
    }
#endif
}

void PHY_module::clear_direct_cplane_task_args_for_ring(RingIdx ring_idx) noexcept
{
    if (ring_idx.get() >= SLOT_STORAGE_DEPTH) [[unlikely]]
    {
        return;
    }

    constexpr auto NUM_CELLS = static_cast<uint32_t>(MAX_CELLS_PER_SLOT);
    const uint32_t arg_base  = ring_idx.get() * NUM_CELLS;
    for (uint32_t cell_idx = 0; cell_idx < NUM_CELLS; ++cell_idx)
    {
        task_pool_.dlc_task_args[arg_base + cell_idx]       = {};
        task_pool_.ulc_task_args[arg_base + cell_idx]       = {};
        task_pool_.dlc_batch_task_args[arg_base + cell_idx] = {};
        task_pool_.ulc_batch_task_args[arg_base + cell_idx] = {};
    }
}

void PHY_module::reset_ul_order_scratch(RingIdx ring_idx) noexcept
{
#ifdef ENABLE_FAPI_STORE_REPLAY
    if (ring_idx.get() >= SLOT_STORAGE_DEPTH) [[unlikely]]
    {
        return;
    }

    // Entries are pre-allocated once by prealloc_ul_order_scratch() at construction, so
    // this per-slot path only clears them - it never allocates. A null entry (a
    // construction-time allocation that failed) is skipped and stays null.
    // Clear the previous occupant's state even when the incoming slot is DL-only:
    // merge_ul_order_scratch() also runs for DL slots and copies nonempty entries
    // without consuming them. Skipping known-clean entries is possible, but requires
    // tracking scratch use across ring reuse/recovery; incoming slot type alone does
    // not establish that this storage is clean.
    for (auto& by_cell : ul_order_scratch_[ring_idx.get()])
    {
        for (uint32_t cell_idx = 0; cell_idx < total_cell_num; ++cell_idx)
        {
            auto& scratch = by_cell[cell_idx];
            if (scratch != nullptr)
            {
                // UL parsers and merge never consume the DL overlap array.
                // Keep all provisioned entries reset; only omit that array sweep.
                scratch->reset_ul_order_scratch();
            }
        }
    }
#else
    static_cast<void>(ring_idx);
#endif
}

void PHY_module::merge_ul_order_scratch(RingIdx ring_idx) noexcept
{
#ifdef ENABLE_FAPI_STORE_REPLAY
    if (ring_idx.get() >= SLOT_STORAGE_DEPTH) [[unlikely]]
    {
        return;
    }

    const auto slot_cmd_idx = task_pool_.ul_aggr_task_args[ring_idx.get()].slot_cmd_idx.get();
    if (slot_cmd_idx >= slot_command_array.size()) [[unlikely]]
    {
        NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT,
                   "merge_ul_order_scratch: slot_cmd_idx={} out of range size={} ring_idx={}",
                   slot_cmd_idx, slot_command_array.size(), ring_idx);
        return;
    }

    auto& slot_cmd = slot_command_array[slot_cmd_idx];
    std::array<bool, MAX_CELLS_PER_SLOT> shared_pusch_pucch_merged{};
    for (std::size_t channel_idx = 0; channel_idx < kUlOrderScratchChannels; ++channel_idx)
    {
        const auto scratch_channel = static_cast<UlOrderScratchChannel>(channel_idx);
        const bool is_shared_pusch_pucch =
            scratch_channel == UlOrderScratchChannel::Pusch
            || scratch_channel == UlOrderScratchChannel::Pucch;
        for (uint32_t cell_idx = 0; cell_idx < MAX_CELLS_PER_SLOT && cell_idx < slot_cmd.cells.size(); ++cell_idx)
        {
            const auto& scratch_ptr = ul_order_scratch_[ring_idx.get()][channel_idx][cell_idx];
            if (scratch_ptr == nullptr || scratch_ptr->prbs_size == 0u)
            {
                continue;
            }

            auto* const dst = slot_cmd.cells[cell_idx].sym_prb_info();
            if (dst == nullptr) [[unlikely]]
            {
                continue;
            }
            const auto& src = *scratch_ptr;

            // Single-section PUSCH and PUCCH share one full-bandwidth U-plane
            // section. Keep the first merged entry; PRACH and SRS remain independent.
            bool single_section = false;
            if (is_shared_pusch_pucch && shared_pusch_pucch_merged[cell_idx])
            {
                // If RU configuration is unavailable, preserve the shared-section
                // invariant instead of concatenating duplicate full-band entries.
                single_section = true;
                try
                {
                    single_section = PHYDriverProxy::getInstance().getMPlaneConfig(
                        static_cast<int32_t>(cell_idx)).ru == SINGLE_SECT_MODE;
                }
                catch (const std::exception& ex)
                {
                    NVLOGW_FMT(TAG,
                               "merge_ul_order_scratch: getMPlaneConfig(cell_idx={}) failed; "
                               "keeping the first shared PUSCH/PUCCH section: {}",
                               cell_idx, ex.what());
                }
            }
            if (!should_merge_ul_order_scratch(
                    scratch_channel, shared_pusch_pucch_merged[cell_idx],
                    SingleSection{single_section}))
            {
                continue;
            }

            const auto base = dst->prbs_size;
            const auto add = src.prbs_size;
            constexpr auto max_prb_info = static_cast<decltype(base)>(MAX_PRB_INFO);
            if (base > max_prb_info || add > (max_prb_info - base)) [[unlikely]]
            {
                NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT,
                           "merge_ul_order_scratch: sym_prb_info overflow ring_idx={} cell_idx={} "
                           "channel_idx={} base={} add={} capacity={}; dropping scratch entries",
                           ring_idx, cell_idx, channel_idx, base, add, max_prb_info);
                continue;
            }

            for (std::size_t prb_idx = 0; prb_idx < add; ++prb_idx)
            {
                dst->prbs[base + prb_idx] = src.prbs[prb_idx];
            }
            dst->prbs_size = base + add;

            for (std::size_t sym_idx = 0; sym_idx < src.symbols.size(); ++sym_idx)
            {
                for (std::size_t ch = 0; ch < src.symbols[sym_idx].size(); ++ch)
                {
                    auto& dst_list = dst->symbols[sym_idx][ch];
                    for (const auto src_prb_idx : src.symbols[sym_idx][ch])
                    {
                        // Never grow past the construction reserve: a reallocation here
                        // would be a heap allocation on the per-slot merge path. Drop and
                        // log the overflow instead (matches the prbs[] capacity guard above).
                        if (dst_list.size() >= dst_list.capacity()) [[unlikely]]
                        {
                            NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT,
                                       "merge_ul_order_scratch: symbol-index list full (capacity={}) "
                                       "ring_idx={} cell_idx={} channel_idx={} sym_idx={} ch={}; dropping remaining entries",
                                       dst_list.capacity(), ring_idx, cell_idx, channel_idx, sym_idx, ch);
                            break;
                        }
                        dst_list.push_back(base + src_prb_idx);
                    }
                }
            }

            if (is_shared_pusch_pucch)
            {
                shared_pusch_pucch_merged[cell_idx] = true;
            }

            if (src.start_symbol_ul != 0u || dst->start_symbol_ul == 0u)
            {
                dst->start_symbol_ul = src.start_symbol_ul;
            }
        }
    }
#else
    static_cast<void>(ring_idx);
#endif
}

namespace
{

constexpr int IPC_NOTIFY_VALUE = 1;

/// @brief Returns true if @p msg_id identifies a message that must be
///        processed immediately, bypassing slot storage entirely.
[[nodiscard]] bool is_immediate_non_slot_msg(uint8_t msg_id)
{
    switch(msg_id)
    {
    case SCF_FAPI_PARAM_REQUEST:
        return true;
    default:
        return false;
    }
}

/// @brief Returns true if @p msg_id belongs to the control lane.
[[nodiscard]] bool is_control_lane_msg(uint8_t msg_id)
{
    switch(msg_id)
    {
    case SCF_FAPI_SLOT_INDICATION:
    case SCF_FAPI_SLOT_RESPONSE:
    case SCF_FAPI_ERROR_INDICATION:
        return true;
    default:
        return false;
    }
}

[[nodiscard]] bool is_parallel_nonslot_msg(const uint8_t msg_id)
{
    // Single source of truth for the worker-owned routing set lives in nv_phy_non_slot_dispatch
    // (is_nonslot_lp_message); delegate so this dispatch gate and the executor filter stay in sync.
    return is_nonslot_lp_message(msg_id);
}

void send_nonslot_error_indication(PHY_module& module,
                                   uint16_t cell_id,
                                   scf_fapi_message_id_e request_id,
                                   scf_fapi_error_codes_t error_code)
{
    auto& transport = module.transport(cell_id);
    phy_mac_msg_desc msg_desc{};
    if (transport.tx_alloc(msg_desc) < 0)
    {
        NVLOGE_FMT(TAG,
                   AERIAL_NVIPC_API_EVENT,
                   "{}: failed to allocate ERROR.ind for cell_id={} msg_id=0x{:02X} err_code=0x{:02X}",
                   __func__, cell_id, +request_id, +error_code);
        return;
    }

    auto* fapi = scf_5g_fapi::add_scf_fapi_hdr<scf_fapi_error_ind_t>(msg_desc, SCF_FAPI_ERROR_INDICATION, cell_id, false);
    auto* rsp = aerial::casts::assume_cast<scf_fapi_error_ind_t>(fapi);
    rsp->sfn = 0;
    rsp->slot = 0;
    rsp->msg_id = request_id;
    rsp->err_code = error_code;
    transport.tx_send(msg_desc);
    transport.notify(IPC_NOTIFY_VALUE);
}

/**
 * Answer a rejected CV_MEM_BANK_CONFIG.req with a CV_MEM_BANK_CONFIG.resp carrying an error code.
 * The MAC has no ERROR.ind contract for this request and counts the responses to know when its CV
 * burst for a cell is complete, so a rejection must complete the request the same way every
 * failure path of the handler does.
 * @param[in] module     PHY module whose transport for @p cell_id carries the response.
 * @param[in] cell_id    Cell the rejected request was addressed to; must be a valid cell index.
 * @param[in] error_code Error code reported in the response body.
 * @thread_safety Called from the msg-processing thread only.
 */
void send_cv_mem_bank_error_response(PHY_module& module,
                                     uint16_t cell_id,
                                     scf_fapi_error_codes_t error_code)
{
    auto& transport = module.transport(cell_id);
    phy_mac_msg_desc msg_desc{};
    if (transport.tx_alloc(msg_desc) < 0)
    {
        NVLOGE_FMT(TAG,
                   AERIAL_NVIPC_API_EVENT,
                   "{}: failed to allocate CV_MEM_BANK_CONFIG.resp for cell_id={} err_code=0x{:02X}",
                   __func__, cell_id, +error_code);
        return;
    }

    auto* fapi = scf_5g_fapi::add_scf_fapi_hdr<scf_fapi_generic_response_msg_t>(msg_desc, CV_MEM_BANK_CONFIG_RESPONSE, cell_id, false);
    auto* rsp = aerial::casts::assume_cast<scf_fapi_generic_response_msg_t>(fapi);
    rsp->msg_body.error_code = error_code;
    transport.tx_send(msg_desc);
    transport.notify(IPC_NOTIFY_VALUE);
}

/**
 * Convert a SlotTypeMask + timing into a slot_command_api::slot_info.
 *
 * @param[in] mask  Slot-type bitmask snapshotted at EOM.
 * @param[in] sfn   System frame number extracted from the EOM sfn_slot.
 * @param[in] slot  Slot number extracted from the EOM sfn_slot.
 * @return          slot_info with type derived from mask and slot_3gpp set to {sfn, slot, 0}.
 *                  Return value must be checked.
 */
[[nodiscard]] inline slot_command_api::slot_info
slot_type_from_mask(const SlotTypeMask mask, const uint16_t sfn, const uint16_t slot) noexcept
{
    const auto m      = to_underlying(mask);
    const bool has_dl = (m & to_underlying(SlotTypeMask::DL)) != 0u;
    const bool has_ul = (m & to_underlying(SlotTypeMask::UL)) != 0u;
    return {
        (has_dl && has_ul) ? slot_command_api::SLOT_SPECIAL :
        has_dl             ? slot_command_api::SLOT_DOWNLINK :
        has_ul             ? slot_command_api::SLOT_UPLINK :
                             slot_command_api::SLOT_NONE,
        slot_command_api::slot_indication{sfn, slot, 0u}};
}

[[nodiscard]] bool has_real_phy_driver()
{
    auto* proxy = PHYDriverProxy::getInstancePtr();
    return proxy && proxy->get_driver() != nullptr;
}

// ---------------------------------------------------------------------------
// classify_fapi_rx_lane: the one pure core NOT defined inline in
// nv_fapi_rx_dispatch.hpp (see the comment above is_parallel_nonslot_msg()
// for why -- is_nonslot_lp_message() pulls in nv_phy_non_slot_dispatch.cpp).
// eom_bitmap_complete() and stale_direct_cplane_decision() are fully
// self-contained and defined directly in that header instead. File-local
// (internal linkage): its only caller is process_fapi_messages() below, in
// this same translation unit.
// ---------------------------------------------------------------------------

[[nodiscard]] FapiRxLane classify_fapi_rx_lane(const uint8_t msg_id, const uint32_t ss_msg_u32) noexcept
{
    if (is_immediate_non_slot_msg(msg_id)) { return FapiRxLane::Immediate; }
    if (ss_msg_u32 == SFN_SLOT_INVALID)
    {
        return is_parallel_nonslot_msg(msg_id) ? FapiRxLane::ParallelNonSlot
                                                : FapiRxLane::StoredNonSlot;
    }
    return is_control_lane_msg(msg_id) ? FapiRxLane::ControlLane : FapiRxLane::Payload;
}

} // namespace

// ---------------------------------------------------------------------------
// process_fapi_messages — drain transport RX queue, classify all FAPI
// messages (slot and non-slot) into ring storage; triggers EOM-complete and
// per-slot task dispatch.  Renamed from recv_msg_to_store.
// ---------------------------------------------------------------------------

/**
 * @brief Drain the transport receive queue, classify each message, and
 *        place it in the appropriate storage (slot or non-slot). Returns once
 *        the receive ring is empty.
 * @note  Replaces recv_msg() under the ENABLE_FAPI_STORE_REPLAY
 *        build flag.  Triggers EOM-complete and slot-boundary reset
 *        logic internally.
 * @note  Split into named dispatch helpers below, one per FapiRxLane. This
 *        function is now an orchestrator: recv loop + classify + dispatch.
 * @thread_safety Called exclusively from the msg-processing thread.
 */
void PHY_module::process_fapi_messages()
{
    tti_event_count++;

    phy_mac_msg_desc smsg;
    if (transport_wrapper().rx_recv(smsg) < 0)
        return;

    // One "L2A Msg Thread" record per slot, on its first drain (~480 us, clear of the slot
    // tick). A record per drain put some anchor captures on the tick, where timer_thread
    // preempts this thread on a shared core ("anchor synchronization gap large").
    std::optional<TaskInstrumentation> msg_ti;
    if (ss_curr.u32 != msg_ti_traced_slot_)
    {
        msg_ti_traced_slot_ = ss_curr.u32;
        const TaskInstrumentationContext msg_ti_ctx(
            nv::detail::l2a_cpu_tracing_mode(), static_cast<uint64_t>(ss_curr.u32),
            ss_curr.u16.sfn, ss_curr.u16.slot);
        msg_ti.emplace(msg_ti_ctx, "L2A Msg Thread", 8);
        msg_ti->add("Start Task");
    }

    do {
        simulated_cpu_stall_checkpoint(L2A_MSG_THREAD, 0);
        const sfn_slot_t ss_msg = nv_ipc_get_sfn_slot(&smsg);
        NVLOGD_FMT(TAG,
                   "process_fapi_messages: rx msg_id=0x{:02X} cell_id={} ss=0x{:08X}",
                   smsg.msg_id,
                   smsg.cell_id,
                   ss_msg.u32);

        switch (classify_fapi_rx_lane(smsg.msg_id, ss_msg.u32))
        {
        case FapiRxLane::Immediate:
            process_immediate_non_slot_msg(smsg);
            break;
        case FapiRxLane::ParallelNonSlot:
            dispatch_parallel_nonslot_rx(smsg);
            break;
        case FapiRxLane::StoredNonSlot:
            dispatch_stored_nonslot_rx(smsg, ss_msg);
            break;
        case FapiRxLane::ControlLane:
            dispatch_control_lane_msg(smsg, ss_msg);
            break;
        case FapiRxLane::Payload:
            fapi_msg_rx_window_.on_slot_message(ss_msg.u32);
            dispatch_payload_msg(smsg, ss_msg);
            break;
        }
    } while (transport_wrapper().rx_recv(smsg) >= 0);

    if (msg_ti)
    {
        msg_ti->add("End Task");
    }
}

/**
 * Handle a CONFIG/START/STOP/CV_MEM_BANK_CONFIG message offloaded to the nonslot_lp worker.
 * @param[in,out] smsg Non-slot message descriptor; ownership is transferred to
 *                     the worker on success (see enqueue_nonslot_lp_work()), or
 *                     released here on rejection (rx_release after an ERROR.ind, or after a
 *                     CV_MEM_BANK_CONFIG.resp carrying the error code for a CV request, which the
 *                     MAC waits for instead of an ERROR.ind).
 * @note Decrements tti_event_count in non-per-slot sync mode -- non-slot
 *       CONFIG/START/STOP must not consume the per-cell slot-sync budget.
 * @thread_safety Called from the msg-processing thread only.
 */
void PHY_module::dispatch_parallel_nonslot_rx(phy_mac_msg_desc& smsg)
{
    if (ipc_sync_mode != SYNC_MODE_PER_SLOT)
    {
        // Non-slot CONFIG/START/STOP/CV-mem-bank must not consume per-cell slot-sync budget.
        tti_event_count--;
    }

    if (!enqueue_nonslot_lp_work(smsg))
    {
        auto release_rx_desc = nv::make_scope_exit([&] {
            transport_wrapper().rx_release(smsg);
        });
        if (smsg.cell_id >= 0 && static_cast<std::size_t>(smsg.cell_id) < phy_refs_.size())
        {
            const auto cell_id = static_cast<uint16_t>(smsg.cell_id);
            if (smsg.msg_id == CV_MEM_BANK_CONFIG_REQUEST)
            {
                send_cv_mem_bank_error_response(*this, cell_id, SCF_ERROR_CODE_NON_SLOT_OFFLOAD_REJECTED);
            }
            else
            {
                send_nonslot_error_indication(*this,
                                              cell_id,
                                              static_cast<scf_fapi_message_id_e>(smsg.msg_id),
                                              SCF_ERROR_CODE_NON_SLOT_OFFLOAD_REJECTED);
            }
        }
    }
}

/**
 * @brief Store a non-slot message not handled by the parallel offload path,
 *        then drain any non-slot messages now pending for its cell.
 * @param[in,out] smsg Message descriptor received from the transport layer.
 * @param[in] ss_msg   Slot identifier; expected to equal SFN_SLOT_INVALID.
 * @thread_safety Called from the msg-processing thread only.
 */
void PHY_module::dispatch_stored_nonslot_rx(phy_mac_msg_desc& smsg, const sfn_slot_t ss_msg)
{
    if (store_non_slot_message(smsg, ss_msg))
    {
        process_pending_non_slot_messages(static_cast<uint16_t>(smsg.cell_id));
    }
}

/**
 * @brief Validate the sending cell, then dispatch a control-lane message
 *        (SLOT.ind / SLOT.resp / ERROR.ind) inline -- no on_msg() needed.
 * @param[in,out] smsg Message descriptor; released here (Path B never places
 *                     control-lane messages in slot storage).
 * @param[in] ss_msg   SFN/slot decoded from @p smsg.
 * @note run_slot_boundary_reset() is invoked here (after rx_release), not
 *       inside handle_slot_indication()/handle_slot_response_eom(), so its
 *       ordering relative to the release stays identical for both message
 *       types.
 * @thread_safety Called from the msg-processing thread only.
 */
void PHY_module::dispatch_control_lane_msg(phy_mac_msg_desc& smsg, const sfn_slot_t ss_msg)
{
    if (smsg.cell_id < 0)
    {
        NVLOGW_FMT(TAG, "process_fapi_messages: invalid cell_id={} msg_id=0x{:02X}", smsg.cell_id, smsg.msg_id);
        transport_wrapper().rx_release(smsg);
        return;
    }
    const auto cell_id = static_cast<std::size_t>(smsg.cell_id);
    if (cell_id >= phy_refs_.size() || cell_id >= static_cast<std::size_t>(MAX_CELLS_PER_SLOT))
    {
        // The MAX_CELLS_PER_SLOT bound matters even when phy_refs_.size() would
        // otherwise allow cell_id through: handle_slot_response_eom() below
        // shifts task_pool_.store_eom_bitmap by cell_id (uint64_t{1} << cell_id),
        // and other cell_id-indexed task_pool_ arrays are sized to
        // MAX_CELLS_PER_SLOT, not phy_refs_.size().
        NVLOGW_FMT(TAG, "process_fapi_messages: invalid cell_id={} msg_id=0x{:02X}", smsg.cell_id, smsg.msg_id);
        transport_wrapper().rx_release(smsg);
        return;
    }

    // Path B: handle control-lane messages directly — no on_msg() needed.
    // SLOT.IND and SLOT.RESP contributions are trivially inlined here.
    // ERROR.IND uses ring-buffer-aware recovery instead of Path A cuphydriver reset.
    switch (smsg.msg_id)
    {
    case SCF_FAPI_SLOT_INDICATION:
        handle_slot_indication(cell_id, ss_msg);
        break;
    case SCF_FAPI_SLOT_RESPONSE:
    {
        fapi_msg_rx_window_.on_slot_message(ss_msg.u32);
        // Per-ring last_fapi_msg_tick stamp.
        slot_telemetry_[ring_idx_from_slot(PackedSlot{ss_msg.u32}).get()].last_fapi_msg_tick =
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::system_clock::now().time_since_epoch());
        NVLOGD_FMT(TAG, "process_fapi_messages: SLOT.resp cell_id={} ss={}.{}",
                   cell_id, ss_msg.u16.sfn, ss_msg.u16.slot);
        // EOM bitmap + enqueue logic follows immediately below.
        break;
    }
    case SCF_FAPI_ERROR_INDICATION:
        handle_error_ind_path_b(cell_id, ss_msg);
        transport_wrapper().rx_release(smsg);
        return;
    default:
        // is_control_lane_msg() only returns true for the three IDs above, so this
        // branch is unreachable today.  Log a warning if that ever changes.
        NVLOGW_FMT(TAG, "process_fapi_messages: unhandled control-lane msg_id=0x{:X} cell_id={} ss={}.{}", smsg.msg_id, cell_id, ss_msg.u16.sfn, ss_msg.u16.slot);
        break;
    }
    transport_wrapper().rx_release(smsg);

    if (smsg.msg_id == SCF_FAPI_SLOT_RESPONSE)
    {
        handle_slot_response_eom(cell_id, ss_msg);
    }
    else if (smsg.msg_id == SCF_FAPI_SLOT_INDICATION)
    {
        // SLOT.ind always triggers slot-boundary reset path.
        run_slot_boundary_reset(false /*SlotIndication*/);
    }
}

/**
 * @brief SLOT.indication body: deferred prior-slot finalize, advance
 *        ss_curr, commit the staged active-cell bitmap, and drain the
 *        offload PRACH reconfig handover.
 * @param[in] cell_id Validated sending cell (only used for logging here).
 * @param[in] ss_msg  SFN/slot decoded from the SLOT.ind message.
 * @thread_safety Called from the msg-processing thread only.
 */
void PHY_module::handle_slot_indication([[maybe_unused]] const std::size_t cell_id, const sfn_slot_t ss_msg)
{
    // Slot-boundary backstop: complete the prior slot if its active-cell
    // EOM never fired, before advancing ss_curr. Deferred by one SLOT.ind
    // so slot N is finalized at SLOT.ind for N+2, giving late-arriving
    // messages within the widened lag > 2 acceptance window time to
    // complete before ring reuse.
    finalize_slot_on_boundary(deferred_prior_slot_u32_);
    deferred_prior_slot_u32_ = ss_curr.u32;

    // ss_msg already holds sfn/slot from nv_ipc_get_sfn_slot — use directly.
    set_curr_sfn_slot(ss_msg);
    last_slot_ind_ = ss_msg;
    // timer_thread writes current_tick_list_ before sending this loopback SLOT.ind; the
    // nvIPC ring enqueue/dequeue orders that write before this read (as for l1_slot_ind_tick_).
    fapi_msg_rx_window_.on_slot_indication(current_tick_list_.at(ss_msg.u16.slot % current_tick_list_.size()), ss_msg.u32);
    commit_staged_active_cell_bitmap();
    // Drain the offload PRACH reconfig handover. Runs once per slot: the
    // loopback SLOT.ind is emitted once per tick (send_slot_indication on a
    // single cell), not per cell. tryCommit() is a single atomic-load fast
    // path when nothing is armed; it takes the handover + aggregator locks
    // and swaps idle aggregators' handles only while a handover is armed.
    PHYDriverProxy::getInstance().l1_try_commit_prach_offload_handover();
    NVLOGD_FMT(TAG, "process_fapi_messages: SLOT.ind cell_id={} ss={}.{}",
               cell_id, ss_msg.u16.sfn, ss_msg.u16.slot);

    // Only consulted while recovering; running L1 skips the scan.
    const bool l2a_drained = pExitHandler.get_l1_state() != exit_handler::l1_state::L1_RECOVERY ||
                             std::ranges::all_of(task_pool_.ring_reuse_consecutive_drops,
                                                 [](const uint32_t drops) { return drops == 0U; });
    const auto recovery = step_l1_recovery(PHYDriverProxy::getInstance(), pExitHandler, l2a_drained);
    const bool in_recovery = recovery != L1RecoveryStep::None ||
                             pExitHandler.get_l1_state() == exit_handler::l1_state::L1_RECOVERY;
    if(in_recovery && l1_recovery_slots_++ == 0)
    {
        NVLOGC_FMT(TAG, "[L1_RECOVERY] ACTIVE SFN {}.{}: shedding slot payload until cuPHY objects are free",
                   static_cast<unsigned>(ss_msg.u16.sfn), static_cast<unsigned>(ss_msg.u16.slot));
    }
    if(recovery == L1RecoveryStep::LimitExceeded)
    {
        NVLOGC_FMT(TAG, "[L1_RECOVERY] EXIT SFN {}.{} after {} slots: recovery limit exceeded",
                   static_cast<unsigned>(ss_msg.u16.sfn), static_cast<unsigned>(ss_msg.u16.slot), l1_recovery_slots_);
        EXIT_L1(EXIT_FAILURE);
    }
    else if(recovery == L1RecoveryStep::Resumed)
    {
        NVLOGC_FMT(TAG, "[L1_RECOVERY] RESUMED SFN {}.{} after {} slots: L1 running",
                   static_cast<unsigned>(ss_msg.u16.sfn), static_cast<unsigned>(ss_msg.u16.slot), l1_recovery_slots_);
        l1_recovery_slots_ = 0;
    }
}

/**
 * @brief SLOT.response EOM-complete gate: ring-rebound/ring-reuse/straggler
 *        checks, sentinel arm, DLC accumulate, EOM-bitmap update, and dispatch
 *        to enqueue_channel_tasks() (store ready) or close_unbound_slot_at_eom()
 *        (store not ready) when all active cells have reported.
 * @param[in] cell_id Validated sending cell.
 * @param[in] ss_msg  SFN/slot decoded from the SLOT.resp message.
 * @thread_safety Called from the msg-processing thread only.
 */
void PHY_module::handle_slot_response_eom(const std::size_t cell_id, const sfn_slot_t ss_msg)
{
    // The FAPI rx window already gave this slot up: this cell's SLOT.response came after
    // the next tick + EOM_GRACE. Name the cell; the message itself is handled as usual.
    if (fapi_msg_rx_window_.is_given_up(ss_msg.u32)) [[unlikely]]
    {
        ++rx_late_eom_count_;
        if (rx_late_eom_count_ % RX_EOM_LOG_INTERVAL == 1)
        {
            const unsigned sfn  = ss_msg.u16.sfn;
            const unsigned slot = ss_msg.u16.slot;
            NVLOGW_FMT(TAG,
                       "FAPI rx window: late EOM from cell {} for SFN {}.{}, after next tick + {} us (count={})",
                       cell_id, sfn, slot, FapiMsgRxWindow::EOM_GRACE.count(), rx_late_eom_count_);
        }
    }

    // Derive ring slot directly from the message's SFN/slot — no rollback of
    // ss_curr needed because store_eom_bitmap is indexed per ring slot.
    const auto ring_idx_sr = ring_idx_from_slot(PackedSlot{ss_msg.u32});

    // Ring-rebound guard -- checked first, before any state mutation below.
    // A late SLOT.resp for ss_msg whose ring has already been rebound to a
    // newer, still-live slot must not OR its cell bit into that other slot's
    // EOM bitmap, nor overwrite last_finalized_slot/payload_dropped_slot for
    // it. Fetched once here and threaded through to
    // close_unbound_slot_at_eom() below -- single-threaded on the
    // msg-processing thread, so it cannot be rebound again before use.
    auto&      msg_slot_store = slot_message_storage(ss_msg.u32);
    const bool has_slot       = msg_slot_store.has_slot();
    if (ring_rebound_to_other_slot(has_slot, has_slot ? msg_slot_store.tracked_slot() : SFN_SLOT_INVALID, ss_msg.u32))
    {
        NVLOGD_FMT(TAG,
                   "task_framework: ignoring late SLOT.resp for slot=0x{:08X}; ring_idx={} is "
                   "already bound to slot=0x{:08X}",
                   ss_msg.u32,
                   ring_idx_sr,
                   msg_slot_store.tracked_slot());
        return;
    }

    if (task_pool_.ring_reuse_dropped_slot[ring_idx_sr.get()] == ss_msg.u32)
    {
        NVLOGD_FMT(TAG,
                   "task_framework: ignoring SLOT.resp for dropped ring-reuse slot "
                   "slot=0x{:08X} cell_id={} ring_idx={} consecutive_slot_drops={} "
                   "total_ring_drops={}",
                   ss_msg.u32,
                   cell_id,
                   ring_idx_sr,
                   task_pool_.ring_reuse_consecutive_drops[ring_idx_sr.get()],
                   task_pool_.ring_reuse_total_drops[ring_idx_sr.get()]);
        return;
    }

    // Arm sentinel for this ring slot if not already armed -- but NOT for a
    // straggler SLOT.resp whose slot was just finalized at this ring. That
    // happens with deferred commit: a newly-joined cell's first produced slot
    // is not yet committed, so the established cells' EOM closes the slot, and
    // the new cell's late SLOT.resp must not re-arm it (re-arming would
    // re-finalize and double-submit). The straggler is dropped; its stored data
    // is overwritten when the ring is reused by a later slot.
    if (task_pool_.tasks_in_flight[ring_idx_sr.get()].load(std::memory_order_acquire) == 0 &&
        ss_msg.u32 != task_pool_.last_finalized_slot[ring_idx_sr.get()])
    {
        reset_for_slot(ss_msg.u32);
    }

    // Accumulate DLC C-plane task for this cell. Fire if DL_TTI.req is present
    // (DL/S slots) OR if UL_DCI.req is present (UL DCI in a DL-looking slot).
    // Reuses msg_slot_store fetched above (same ss_msg.u32 lookup) instead of
    // re-fetching; only const accessors are called here.
    if (msg_slot_store.dl_tti_count() > 0 || msg_slot_store.ul_dci_count() > 0)
    {
        accumulate_dlc_for_cell(static_cast<uint32_t>(cell_id), ss_msg);
    }

    // Update per-ring-slot EOM bitmap directly — Path B never calls update_eom_rcvd_bitmap.
    task_pool_.store_eom_bitmap[ring_idx_sr.get()] |= (uint64_t{1} << cell_id);

    const auto active_snapshot = task_pool_.active_cell_bitmap_snapshot[ring_idx_sr.get()];
    const bool eom_complete_trigger = eom_bitmap_complete(task_pool_.store_eom_bitmap[ring_idx_sr.get()], active_snapshot);
    NVLOGD_FMT(TAG,
        "task_framework: EOM decision - SLOT.resp cell_id={} ss=0x{:08X} ring_idx={} "
        "store_eom_bitmap=0x{:X} active_cell_bitmap=0x{:X} eom_trigger={} "
        "tasks_in_flight={}",
        cell_id,
        ss_msg.u32,
        ring_idx_sr,
        task_pool_.store_eom_bitmap[ring_idx_sr.get()],
        active_cell_bitmap,
        eom_complete_trigger,
        task_pool_.tasks_in_flight[ring_idx_sr.get()].load(std::memory_order_acquire));
    if (!eom_complete_trigger)
    {
        return;
    }

    // has_slot implies tracked_slot() == ss_msg.u32 here: the rebound guard
    // above already ruled out has_slot() being true for any other slot.
    const bool store_ready = has_slot;
    NVLOGD_FMT(TAG,
               "task_framework: EOM triggered ss=0x{:08X} ring_idx={} store_ready={}",
               ss_msg.u32, ring_idx_sr, store_ready);
    // EOM markers disabled for now: the "L2A Msg Thread" record is taken once per slot on its
    // first drain, and EOM can land in a later drain that has no record to mark.
    // msg_ti.add("EOM Complete");
    fapi_msg_rx_window_.on_eom_complete(ss_msg.u32);
    // enqueue_channel_tasks handles EOM — fires C-plane batch tasks
    // and pushes channel-aggr tasks. Sentinel drop + slot publish +
    // release are handled by the task drain path.
    if (store_ready)
    {
        msg_slot_store.set_ready(true);
        // msg_ti.add("Enqueue Tasks Start");
        enqueue_channel_tasks(ss_msg);
        // msg_ti.add("Enqueue Tasks End");
    }
    else
    {
        close_unbound_slot_at_eom(ring_idx_sr, ss_msg, msg_slot_store);
    }
    // msg_ti.add("Post Enqueue processing");
    task_pool_.store_eom_bitmap[ring_idx_sr.get()] = 0;
    // Mark this slot finalized at its ring so a later straggler SLOT.resp
    // for the same slot (deferred-commit join) cannot re-arm/re-submit it.
    task_pool_.last_finalized_slot[ring_idx_sr.get()] = ss_msg.u32;
    // Cleared here: reset_for_slot() runs at SLOT.resp before classification.
    task_pool_.payload_dropped_slot[ring_idx_sr.get()] = SFN_SLOT_INVALID;
    if (task_pool_.late_payload_dropped_slot[ring_idx_sr.get()] == ss_msg.u32)
    {
        task_pool_.late_payload_dropped_slot[ring_idx_sr.get()] = SFN_SLOT_INVALID;
    }
    run_slot_boundary_reset(true /*EomComplete*/);
}

/**
 * @brief Close an EOM-complete ring slot whose message store isn't ready
 *        (empty slot, or degraded from a dropped/ring-collided payload).
 * @param[in] ring_idx_sr    Ring index for this slot (ring_idx_from_slot(ss_msg.u32)).
 * @param[in] ss_msg         SFN/slot being closed.
 * @param[in,out] msg_slot_store Slot's message storage entry (already fetched
 *                               by the caller for the store-ready check).
 * @note No-ops (leaves cleanup to the completion path) when the ring is
 *       still owned by draining tasks from an older occupant, or when it has
 *       already been rebound to a newer, still-live slot.
 * @thread_safety Called from the msg-processing thread only.
 */
void PHY_module::close_unbound_slot_at_eom(const RingIdx ring_idx_sr, const sfn_slot_t ss_msg, FapiSlotMessageStorage& msg_slot_store)
{
    // Defense in depth: handle_slot_response_eom() already returns before
    // calling here when the ring is rebound, so this cannot trigger today.
    // Kept because release_stored_slot_messages() below
    // resolves by ring index, not by tracked slot, and a future caller of
    // this function must not be allowed to release another slot's buffers.
    const bool has_slot = msg_slot_store.has_slot();
    if (ring_rebound_to_other_slot(has_slot, has_slot ? msg_slot_store.tracked_slot() : SFN_SLOT_INVALID, ss_msg.u32))
    {
        NVLOGD_FMT(TAG,
                   "task_framework: ignoring late EOM for slot=0x{:08X}; ring_idx={} is "
                   "already bound to slot=0x{:08X}",
                   ss_msg.u32,
                   ring_idx_sr,
                   msg_slot_store.tracked_slot());
        return;
    }

    // Unbound and unowned store (has_slot() is always false past the guard above):
    // truly empty slot, or degraded by a dropped payload. Distinguish via drop
    // markers below.
    const bool payload_dropped =
        task_pool_.payload_dropped_slot[ring_idx_sr.get()] == ss_msg.u32 ||
        task_pool_.direct_cplane_stale_dropped_slot[ring_idx_sr.get()] == ss_msg.u32;

    // If the ring still has live tasks, they belong to an older occupant —
    // leave cleanup to its completion path.
    const int32_t cur_in_flight =
        task_pool_.tasks_in_flight[ring_idx_sr.get()].load(std::memory_order_acquire);
    if (cur_in_flight != 0 && !nv::SlotTaskPool::is_sentinel(cur_in_flight))
    {
        NVLOGW_FMT(TAG,
                   "task_framework: dropping degraded slot at EOM - ring_idx={} still "
                   "owned by draining tasks (tasks_in_flight={}); leaving ring state to "
                   "its completion path ss=0x{:08X}",
                   ring_idx_sr, cur_in_flight, ss_msg.u32);
        return;
    }

    if (payload_dropped)
    {
        NVLOGW_FMT(TAG,
                   "task_framework: dropping degraded slot at EOM - payload lost "
                   "before slot storage (see the ingest drop reason logged for this "
                   "slot) ss=0x{:08X} ring_idx={}",
                   ss_msg.u32,
                   ring_idx_sr);
    }
    else
    {
        NVLOGD_FMT(TAG,
                   "task_framework: closing empty slot at EOM - SLOT.resp carried no "
                   "DL/UL payload, nothing to aggregate ss=0x{:08X} ring_idx={}",
                   ss_msg.u32, ring_idx_sr);
    }
    msg_slot_store.set_ready(true);
    reset_txdata_h2d_state_for_ring(ring_idx_sr.get());
    release_stored_slot_messages(ss_msg.u32);
    // Idle (0) or this slot's sentinel — safe to clear for next occupant.
    task_pool_.tasks_in_flight[ring_idx_sr.get()].store(0, std::memory_order_release);
    task_pool_.channel_tasks_in_flight[ring_idx_sr.get()].store(0, std::memory_order_release);
    task_pool_.dlc_batch_accum[ring_idx_sr.get()].reset();
    task_pool_.ulc_batch_accum[ring_idx_sr.get()].reset();
    task_pool_.dlc_accumulated_bitmap[ring_idx_sr.get()] = 0;
    task_pool_.ulc_accumulated_bitmap[ring_idx_sr.get()] = 0;
    clear_direct_cplane_task_args_for_ring(ring_idx_sr);
}

/**
 * @brief Payload-lane dispatch: direct-C-plane stale gate, store_slot_message(),
 *        ingest telemetry, and UL_TTI/TX_DATA post-store side effects.
 * @param[in,out] smsg Message descriptor received from the transport layer.
 * @param[in] ss_msg   SFN/slot decoded from @p smsg.
 * @thread_safety Called from the msg-processing thread only.
 */
void PHY_module::dispatch_payload_msg(phy_mac_msg_desc& smsg, const sfn_slot_t ss_msg)
{
    // TODO: temporary fix — uncomment the block below if L2A.PROCESSING_TIMES
    // instrumentation is required (l2a_start_time will be 0 otherwise).
    // This will be removed once a complete fix is done.
    //
    // if (new_slot_ &&
    //     (smsg.msg_id == SCF_FAPI_DL_TTI_REQUEST ||
    //      smsg.msg_id == SCF_FAPI_UL_TTI_REQUEST))
    // {
    //     new_slot_ = false;
    //     l2a_start_tick_ = std::chrono::duration_cast<std::chrono::nanoseconds>(
    //         std::chrono::system_clock::now().time_since_epoch());
    // }
    // ULPI-A cells send no UL BFW C-plane: release UL_BFW_CVI.req here, before the stale-payload gate,
    // so an ignored request is never stored, replayed, or counted as a stale drop.
    if (release_ul_bfw_for_ulpi_a_cell(smsg.msg_id == SCF_FAPI_UL_BFW_CVI_REQUEST, smsg.cell_id, ulpi_a_cell_bitmap()))
    {
        NVLOGD_FMT(TAG,
                   "dispatch_payload_msg: ULPI-A cell, UL_BFW_CVI.req released SFN {}.{} cell_id={}",
                   static_cast<unsigned>(ss_msg.u16.sfn),
                   static_cast<unsigned>(ss_msg.u16.slot),
                   smsg.cell_id);
        transport_wrapper().rx_release(smsg);
        return;
    }

    const auto ring_idx_payload = ring_idx_from_slot(PackedSlot{ss_msg.u32});
    auto* proxy = PHYDriverProxy::getInstancePtr();
    const auto payload_driver = (proxy != nullptr) ? proxy->get_driver() : nullptr;
    const auto direct_cplane_payload =
        payload_driver != nullptr &&
        l1_is_fapi_to_cplane_direct(payload_driver);
    if (direct_cplane_payload &&
        try_drop_stale_direct_cplane_payload(smsg, ss_msg, ring_idx_payload) == StaleCplaneOutcome::Dropped)
    {
        return;
    }

    // Keep one payload per cell for the current slot. A second DL_TTI, UL_TTI,
    // UL_DCI, TX_DATA, DL_BFW_CVI, or UL_BFW_CVI for that cell is logged and released.
    if (smsg.cell_id >= 0)
    {
        const auto& tracked = slot_message_storage(ss_msg.u32);
        if (tracked.is_current_tracked_slot(ss_msg.u32))
        {
            if (const char* dup = tracked.stored_duplicate_name(smsg.msg_id, smsg.cell_id)) [[unlikely]]
            {
                NVLOGW_FMT(TAG,
                           "dispatch_payload_msg: Duplicate {} received SFN {}.{} cell_id={}",
                           dup,
                           static_cast<unsigned>(ss_msg.u16.sfn),
                           static_cast<unsigned>(ss_msg.u16.slot),
                           smsg.cell_id);
                transport_wrapper().rx_release(smsg);
                return;
            }
        }
    }

    switch (store_slot_message(smsg, ss_msg))
    {
    case StoreSlotOutcome::Stored:
        break;
    case StoreSlotOutcome::DroppedUncommittedCell:
        // Not a degraded slot: the cell is not expected at EOM for this slot.
        return;
    case StoreSlotOutcome::DroppedL1NotRunning:
        // Expected shedding while L1 recovers: mark the slot, no per-message warning.
        task_pool_.payload_dropped_slot[ring_idx_payload.get()] = ss_msg.u32;
        return;
    case StoreSlotOutcome::Dropped:
        // So EOM can tell dropped-payload apart from an empty slot.
        task_pool_.payload_dropped_slot[ring_idx_payload.get()] = ss_msg.u32;
        NVLOGW_FMT(TAG,
                   "process_fapi_messages: failed to store slot msg msg_id=0x{:02X} cell_id={}",
                   smsg.msg_id,
                   smsg.cell_id);
        return;
    }

    // Per-ring telemetry stamp at ingestion (store path bypasses the
    // SCF dispatcher for payload msgs). CSI-RS presence comes from the
    // store-time sidecar — no payload walk. dl_tti_has_csirs_pdu() bounds-checks
    // its index internally, so no separate empty-store guard is needed here.
    bool has_csirs = false;
    if (smsg.msg_id == SCF_FAPI_DL_TTI_REQUEST)
    {
        const auto& store = slot_message_storage(ss_msg.u32);
        has_csirs = store.dl_tti_has_csirs_pdu(static_cast<uint16_t>(store.dl_tti_count() - 1));
    }
    stamp_ring_telemetry_on_ingest(ss_msg, smsg.msg_id, has_csirs);

    if (smsg.msg_id == SCF_FAPI_UL_TTI_REQUEST && smsg.cell_id >= 0)
    {
        ingest_ul_tti_cplane(smsg, ss_msg);
    }
    else if (smsg.msg_id == SCF_FAPI_TX_DATA_REQUEST && smsg.cell_id >= 0)
    {
        // Real driver stages on ingest. L2SA has no GPU TB buffer; skip the
        // proxy call that returns CUPHY_STATUS_INVALID_ARGUMENT.
        if (payload_driver != nullptr) [[likely]]
        {
            // A tick retire can run between store_slot_message() and here: stage
            // under the same lock, and only while this slot still owns the lane.
            const std::lock_guard entry_lock{ring_entry_mutex(ss_msg.u32)};
            if (slot_message_storage(ss_msg.u32).accepts_tx_data_for(ss_msg.u32))
            {
                const auto ring_idx_tx = ring_idx_from_slot(PackedSlot{ss_msg.u32});
                stage_tx_data_h2d(static_cast<uint32_t>(smsg.cell_id), smsg, ring_idx_tx, ss_msg);
            }
        }
    }
}

/**
 * @brief Direct-C-plane late-payload gate for one payload-lane message.
 *
 * Same handling as the legacy phy::check_sfn_slot(): a message later than
 * allowed_fapi_latency is dropped and reported to L2 with ERROR.indication.
 * Once one payload of a slot is dropped, every later payload of that slot is
 * dropped and reported too (it can only be later). L1 keeps running: these
 * drops never count toward the EOM fatal budget.
 * @param[in,out] smsg Message descriptor; released here on Dropped.
 * @param[in] ss_msg   SFN/slot decoded from @p smsg.
 * @param[in] ring_idx_payload ring_idx_from_slot(ss_msg.u32), precomputed by the caller.
 * @return Keep to proceed to store_slot_message(); Dropped to skip to the
 *         next message. Return value must be checked.
 * @thread_safety Called from the msg-processing thread only.
 */
[[nodiscard]] StaleCplaneOutcome PHY_module::try_drop_stale_direct_cplane_payload(
    phy_mac_msg_desc& smsg, const sfn_slot_t ss_msg, const RingIdx ring_idx_payload)
{
    const auto ring = ring_idx_payload.get();

    uint32_t slot_interval = 0;
    sfn_slot_t ss_tick_snapshot{};
    {
        const std::lock_guard<std::mutex> lock(tick_lock);
        ss_tick_snapshot = ss_tick.load();
        slot_interval = get_fapi_latency(ss_msg);
    }

    const uint32_t max_latency = direct_cplane_max_latency(allowed_fapi_latency, kMaxDirectCplaneStaleSlotInterval);
    const bool slot_already_dropped = task_pool_.direct_cplane_stale_dropped_slot[ring] == ss_msg.u32;
    if (!slot_already_dropped &&
        stale_direct_cplane_decision(slot_interval, max_latency) == StaleCplaneOutcome::Keep)
    {
        task_pool_.direct_cplane_stale_slot_drops[ring] = 0;
        task_pool_.direct_cplane_stale_dropped_slot[ring] = SFN_SLOT_INVALID;
        return StaleCplaneOutcome::Keep;
    }

    if (!slot_already_dropped)
    {
        ++task_pool_.direct_cplane_total_stale_drops[ring];
        task_pool_.direct_cplane_stale_dropped_slot[ring] = ss_msg.u32;
    }
    // reset_for_slot() clears the stale marker at SLOT.resp; these survive to EOM,
    // so the slot is seen as degraded and not counted toward the fatal budget.
    task_pool_.payload_dropped_slot[ring] = ss_msg.u32;
    task_pool_.late_payload_dropped_slot[ring] = ss_msg.u32;
    const uint64_t payload_drops = ++task_pool_.direct_cplane_stale_payload_drops[ring];

    const std::optional<scf_fapi_error_codes_t> error_code = late_fapi_error_code(smsg.msg_id);
    NVLOGW_FMT(TAG,
               "DIRECT_CPLANE_STALE_PAYLOAD_DROP: FAPI msg dropped due to latency SFN {}.{} cell_id={} "
               "msg_id=0x{:02X} latency={} allowed_fapi_latency={} max_latency={} ss_tick={}.{} ring_idx={} "
               "total_slot_drops={} payload_drops={} error_ind=0x{:02X}",
               static_cast<unsigned>(ss_msg.u16.sfn),
               static_cast<unsigned>(ss_msg.u16.slot),
               smsg.cell_id,
               smsg.msg_id,
               slot_interval,
               allowed_fapi_latency,
               max_latency,
               static_cast<unsigned>(ss_tick_snapshot.u16.sfn),
               static_cast<unsigned>(ss_tick_snapshot.u16.slot),
               ring_idx_payload,
               task_pool_.direct_cplane_total_stale_drops[ring],
               payload_drops,
               error_code ? static_cast<unsigned>(*error_code) : 0U);

    if (error_code && smsg.cell_id >= 0 && std::cmp_less(smsg.cell_id, phy_refs_.size()))
    {
        phy_refs_[static_cast<std::size_t>(smsg.cell_id)].get().send_fapi_error_indication(
            static_cast<scf_fapi_message_id_e>(smsg.msg_id), *error_code, ss_msg.u16.sfn, ss_msg.u16.slot);
    }
    transport_wrapper().rx_release(smsg);
    return StaleCplaneOutcome::Dropped;
}

/**
 * @brief Validate a stored UL_TTI.request's minimum length, and -- when it
 *        carries at least one PDU -- arm the ring sentinel if needed and
 *        accumulate its ULC C-plane task.
 * @param[in] smsg   Already-stored UL_TTI.request descriptor.
 * @param[in] ss_msg SFN/slot decoded from @p smsg.
 * @thread_safety Called from the msg-processing thread only.
 */
void PHY_module::ingest_ul_tti_cplane(const phy_mac_msg_desc& smsg, const sfn_slot_t ss_msg)
{
    if (smsg.msg_buf == nullptr) { return; }
    static constexpr std::size_t MIN_UL_TTI_NUM_PDUS =
        offsetof(scf_fapi_ul_tti_req_t, num_pdus) +
        sizeof(scf_fapi_ul_tti_req_t::num_pdus);
    if (smsg.msg_len < sizeof(scf_fapi_header_t) + MIN_UL_TTI_NUM_PDUS)
    {
        NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT, "process_fapi_messages: UL_TTI msg_len={} too small (need {}), slot=0x{:08X}", smsg.msg_len, sizeof(scf_fapi_header_t) + MIN_UL_TTI_NUM_PDUS, ss_msg.u32);
        return;
    }
    const auto* ul_tti = aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(
        static_cast<const char*>(smsg.msg_buf) + sizeof(scf_fapi_header_t));
    if (ul_tti->num_pdus == 0) { return; }
    const auto ring_idx_ul = ring_idx_from_slot(PackedSlot{ss_msg.u32});
    if (task_pool_.tasks_in_flight[ring_idx_ul.get()].load(std::memory_order_acquire) == 0)
    {
        reset_for_slot(ss_msg.u32);
    }
    accumulate_ulc_for_cell(static_cast<uint32_t>(smsg.cell_id), ss_msg);
}

// ---------------------------------------------------------------------------

/**
 * @brief Perform slot-boundary housekeeping on SLOT.ind or EOM-complete.
 *
 * On SLOT.indication (@p slot_end_rcvd = false): arms a new ring entry via
 * @c reset_for_slot(). If early payload already opened the same slot and armed
 * C-plane work, preserves its state and refreshes the active-cell snapshot
 * instead. An open, unarmed, non-finalized slot is armed normally. The EOM
 * bitmap is left untouched because a later slot's loopback 0x82 can arrive
 * while the current slot's SLOT.resp messages are still accumulating —
 * premature reset would prevent EOM from firing.
 *
 * On EOM-complete (@p slot_end_rcvd = true): @c store_eom_bitmap[ring_idx] is already
 * reset inline in @c process_fapi_messages before this call; clears per-slot state flags.
 *
 * @param slot_end_rcvd  @c true on EOM-complete, @c false on SLOT.indication.
 */
void PHY_module::run_slot_boundary_reset(bool slot_end_rcvd)
{
    // Slot command submission is handled by publish_slot_command() on the completing
    // DL worker — not from this thread.  On SLOT.indication, arm the ring sentinel for
    // the incoming slot.  On EOM-complete (Path B), store_eom_bitmap[ring_idx] is already
    // cleared inline in process_fapi_messages before this call.
    if(!slot_end_rcvd)
    {
        const RingIdx ring_idx = ring_idx_from_slot(PackedSlot{ss_curr.u32});
        auto& slot_store = slot_message_storage(ss_curr.u32);
        const bool same_slot_already_open = slot_store.is_current_tracked_slot(ss_curr.u32);

        if (!same_slot_already_open)
        {
            reset_for_slot(ss_curr.u32);
        }
        else if (task_pool_.is_armed_unfired(ring_idx.get()))
        {
            // Payload for this slot arrived before SLOT.indication. Keep the
            // payload and its accumulated C-plane state. SLOT.indication has
            // just committed the cells expected to send SLOT.response, so
            // refresh only that EOM snapshot.
            snapshot_active_cell_state(PackedSlot{ss_curr.u32});
            NVLOGD_FMT(TAG,
                       "task_framework: SLOT.ind preserved early payload slot=0x{:08X} ring_idx={} "
                       "ulc_bitmap=0x{:X}",
                       ss_curr.u32,
                       ring_idx,
                       task_pool_.ulc_accumulated_bitmap[ring_idx.get()]);
        }
        else if (task_pool_.tasks_in_flight[ring_idx.get()].load(std::memory_order_acquire) == 0 &&
                 ss_curr.u32 != task_pool_.last_finalized_slot[ring_idx.get()])
        {
            // Payload opened the slot but no C-plane work armed it. Preserve
            // the historical boundary behavior so the EOM backstop can clean
            // up this slot if SLOT.response never completes.
            reset_for_slot(ss_curr.u32);
        }
        // Otherwise this ring entry belongs to a finalized slot or to work
        // submitted to workers. A duplicate SLOT.indication must not reset its
        // state or replace its expected-cell snapshot.
    }
    else
    {
        // Path B: store_eom_bitmap[ring_idx] already reset inline before this call.
        // Path A: never calls this function — fapi_eom_rcvd_bitmap reset is in recv_msg().
    }
    tti_event_count = 0;
    new_slot_       = true;
    is_ul_slot_     = false;
    is_dl_slot_     = false;
    is_csirs_slot_  = false;
    reset_l1_limit_errors();
}

// ---------------------------------------------------------------------------

/**
 * Slot-boundary backstop: finalize the prior slot when its active-cell EOM never fired.
 *
 * Acts only if the slot still holds a pure SLOT_TASK_SENTINEL (armed but never fired);
 * the active-cell EOM replaces the sentinel with the real task count on fire, so an
 * already-finalized slot is skipped here and never double-fired.
 * @param[in] prior_slot_u32 Packed SFN/slot of the slot whose window just closed.
 */
void PHY_module::report_given_up_slot(const uint32_t slot_u32)
{
    const RingIdx  ring_idx = ring_idx_from_slot(PackedSlot{slot_u32});
    const uint64_t expected = task_pool_.active_cell_bitmap_snapshot.at(ring_idx.get());
    const uint64_t received = task_pool_.store_eom_bitmap.at(ring_idx.get());
    const uint64_t missing  = expected & ~received;
    sfn_slot_t     ss{};
    ss.u32              = slot_u32;
    const unsigned sfn  = ss.u16.sfn;
    const unsigned slot = ss.u16.slot;
    if (missing == 0)
    {
        // No committed cell is missing: the slot had no committed cell yet (cell startup,
        // commit on first message) or its state was already reset (stale message). The
        // slot-boundary backstop treats both as expected, so this is not an L2 violation.
        NVLOGI_FMT(TAG,
                   "FAPI rx window: gave up SFN {}.{} without EOM, no committed cell missing "
                   "(expected 0x{:X}, received 0x{:X})",
                   sfn, slot, expected, received);
        return;
    }
    ++rx_missing_eom_count_;
    if (rx_missing_eom_count_ % RX_EOM_LOG_INTERVAL != 1)
    {
        return;
    }
    NVLOGW_FMT(TAG,
               "FAPI rx window: no EOM for SFN {}.{} by next tick + {} us, waiting for cell {} "
               "(missing mask 0x{:X}, expected 0x{:X}, count={}); every active cell must send "
               "SLOT.response every slot",
               sfn, slot, FapiMsgRxWindow::EOM_GRACE.count(), std::countr_zero(missing), missing, expected,
               rx_missing_eom_count_);
}

void PHY_module::finalize_slot_on_boundary(const uint32_t prior_slot_u32)
{
    if(prior_slot_u32 == SFN_SLOT_INVALID)
    {
        return;
    }
    // The slot is closed from here on (finalized below or already handled), so the
    // FAPI rx window stops waiting for its EOM.
    fapi_msg_rx_window_.on_slot_closed(prior_slot_u32);

    const RingIdx ring_idx = ring_idx_from_slot(PackedSlot{prior_slot_u32});

    // Only act on a slot still holding a pure sentinel: armed by reset_for_slot() but its
    // active-cell EOM never completed (silent just-started cell, empty/stale startup
    // snapshot). The EOM path replaces the sentinel with the real task count (fetch_sub)
    // the moment it fires, so anything else means the slot was already handled (or drained,
    // or never armed) — skip it to avoid a double-fire. (is_armed_unfired centralizes the
    // sentinel comparison on SlotTaskPool.)
    if(!task_pool_.is_armed_unfired(ring_idx.get()))
    {
        return;
    }

    // Pick the log level by why the slot stranded:
    //  - empty snapshot: no committed cell was ever expected for this slot. A just-STARTed
    //    cell stays out of the snapshot until its first message (commit-on-first-message), so
    //    the EOM trigger (which requires a non-empty snapshot) can never fire. This is the
    //    expected cell-startup transient -> INFO, not a warning.
    //  - non-empty snapshot: a committed, producing cell missed the boundary. Keep this at
    //    INFO to avoid noisy logs during transient startup/mixed-load recovery.
    const uint64_t active_snapshot = task_pool_.active_cell_bitmap_snapshot[ring_idx.get()];
    if(active_snapshot == 0)
    {
        NVLOGI_FMT(TAG,
                   "task_framework: SLOT.ind backstop - slot=0x{:08X} ring_idx={} no committed "
                   "active cell for this slot (cell startup, pre-first-message); dropping degraded slot",
                   prior_slot_u32, ring_idx);
    }
    else
    {
        NVLOGI_FMT(TAG,
                   "task_framework: SLOT.ind backstop - slot=0x{:08X} ring_idx={} active-cell EOM "
                   "did not complete before slot boundary (expected=0x{:X}); dropping degraded slot",
                   prior_slot_u32, ring_idx, active_snapshot);
    }

    // Missing active-cell EOM means the slot is degraded. Do not enqueue partial
    // channel work here: launching a partial backstop batch can keep a task live
    // until the ring wraps, tripping reset_for_slot's UAF guard. Drop the slot and
    // reset the ring state; complete slots still publish through the normal EOM path.
    auto& store = slot_message_storage(prior_slot_u32);
    store.set_ready(true);
    reset_txdata_h2d_state_for_ring(ring_idx.get());
    release_stored_slot_messages(prior_slot_u32);
    task_pool_.tasks_in_flight[ring_idx.get()].store(0, std::memory_order_release);
    task_pool_.channel_tasks_in_flight[ring_idx.get()].store(0, std::memory_order_release);
    task_pool_.dlc_batch_accum[ring_idx.get()].reset();
    task_pool_.ulc_batch_accum[ring_idx.get()].reset();
    task_pool_.dlc_accumulated_bitmap[ring_idx.get()] = 0;
    task_pool_.ulc_accumulated_bitmap[ring_idx.get()] = 0;
    clear_direct_cplane_task_args_for_ring(ring_idx);
    reset_ul_order_scratch(ring_idx);
    task_pool_.store_eom_bitmap[ring_idx.get()] = 0;
    // Mark this slot finalized at its ring so a later straggler SLOT.resp for the same slot
    // (deferred-commit join) cannot re-arm/re-submit it.
    task_pool_.last_finalized_slot[ring_idx.get()] = prior_slot_u32;
    // Clear this slot's payload-dropped marker on the backstop path too, mirroring the
    // EOM-complete clear. Slot-conditional so a newer slot's marker on the same ring
    // (the slot-keyed-equality invariant) is preserved.
    if(task_pool_.payload_dropped_slot[ring_idx.get()] == prior_slot_u32)
    {
        task_pool_.payload_dropped_slot[ring_idx.get()] = SFN_SLOT_INVALID;
    }
    if(task_pool_.late_payload_dropped_slot[ring_idx.get()] == prior_slot_u32)
    {
        task_pool_.late_payload_dropped_slot[ring_idx.get()] = SFN_SLOT_INVALID;
    }
}

/**
 * @brief Path B ring-buffer-aware ERROR.ind recovery.
 *
 * Steps, in order:
 *   1. Reset task bookkeeping for the errored slot N.
 *   2. Release stored FAPI payload messages for slot N so the IPC buffers are
 *      returned to the transport.
 *   3. Run slot-boundary housekeeping after the release. The slot is no longer
 *      open, so it follows the normal reset path rather than the early-payload
 *      preservation path.
 *   4. Advance @c ss_curr to N+2 so stale post-error payload messages are
 *      dropped by @c store_slot_message's lag/lead window check.
 *
 * The bookkeeping reset and slot release affect separate state, but the release
 * must occur before slot-boundary housekeeping so the latter cannot preserve an
 * errored, still-open slot. Resets must occur before step 4 because
 * @c reset_for_slot reads @c ss_curr internally — if @c ss_curr were advanced
 * to N+2 first, the reset would target
 * ring_idx(N+2), which aliases an earlier live slot (mod SLOT_STORAGE_DEPTH),
 * potentially corrupting that slot's in-flight counter.
 *
 * @param cell_id Cell that sent the ERROR.ind.
 * @param ss_msg  SFN/slot of the errored slot.
 */
void PHY_module::handle_error_ind_path_b(std::size_t cell_id, sfn_slot_t ss_msg)
{
    const RingIdx ring_idx = ring_idx_from_slot(PackedSlot{ss_msg.u32});
    const int32_t  cur      = task_pool_.tasks_in_flight[ring_idx.get()].load(std::memory_order_acquire);
    if(cur == 0)
    {
        NVLOGW_FMT(TAG,
                   "handle_error_ind_path_b: ignoring late ERROR.ind cell_id={} ss={}.{} "
                   "ring_idx={} - EOM already completed (tasks_in_flight=0)",
                   cell_id,
                   ss_msg.u16.sfn,
                   ss_msg.u16.slot,
                   ring_idx);
        return;
    }

    NVLOGW_FMT(TAG,
               "process_fapi_messages: ERROR.ind cell_id={} ss={}.{} ring_idx={} "
               "tasks_in_flight={} - resetting Path B ring slot",
               cell_id,
               ss_msg.u16.sfn,
               ss_msg.u16.slot,
               ring_idx,
               cur);

    // Reset only if the ring slot still holds a sentinel (tasks not yet drained).
    // When tasks_in_flight is already 0, the slot has fully drained and re-arming
    // the sentinel would cause a FATAL on the next slot that maps to this ring index.
    {
        const RingIdx ring_idx = ring_idx_from_slot(PackedSlot{ss_msg.u32});
        const int32_t cur = task_pool_.tasks_in_flight[ring_idx.get()].load(std::memory_order_acquire);
        if (cur != 0)
        {
            reset_for_slot(ss_msg.u32);
        }
    }

    // Release all stored FAPI payload messages for this slot so IPC buffers are returned.
    // Uses the PHY_module-level method — not a method on the slot store object returned
    // by slot_message_storage(). Order-independent w.r.t. the boundary reset below:
    // release_stored_slot_messages only touches per-ring slot storage entries, not the
    // tasks_in_flight / accumulator / snapshot state cleared inside reset_for_slot().
    reset_txdata_h2d_state_for_ring(ring_idx.get());
    release_stored_slot_messages(ss_msg.u32);
    // ss_curr skips to N+2 below, so N never reaches finalize_slot_on_boundary(): close it
    // in the FAPI rx window here.
    fapi_msg_rx_window_.on_slot_closed(ss_msg.u32);

    // Run slot-boundary housekeeping after releasing the errored slot's payload.
    // The store is no longer open, so this uses the normal reset path. ss_curr
    // is still errored slot N here (see the Doxygen ordering rationale above),
    // so the reset targets N's ring entry.
    //
    // Pre-condition: EOM has not fired for the errored slot — tasks_in_flight is 0 or
    // SENTINEL (no worker tasks have been enqueued yet for this ring slot).
    // ERROR.IND arrives when L1 fails to process the slot, before EOM completes, so this
    // is safe to call unconditionally.
    run_slot_boundary_reset(false /*force boundary reset — not EOM*/);

    // Advance ss_curr to N+2 AFTER the boundary reset so that store_slot_message's
    // lag/lead window check (lag > 1) drops any stale payload messages for the
    // errored slot that arrive after the reset.
    // Note: SFN_SLOT_INVALID cannot be used — the window check is bypassed when
    // ss_curr == SFN_SLOT_INVALID, which would allow stale messages through.
    sfn_slot_t ss_skip = get_next_sfn_slot(ss_msg);
    ss_skip            = get_next_sfn_slot(ss_skip);
    set_curr_sfn_slot(ss_skip);
}

// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// reset_for_slot
// ---------------------------------------------------------------------------

/**
 * @brief Arm the per-ring-slot in-flight sentinel for a new slot.
 *
 * Stores @c nv::SlotTaskPool::SLOT_TASK_SENTINEL into @c task_pool_.tasks_in_flight[ring_idx], marking the
 * ring slot as "owned" by @p slot_u32.  All subsequent task enqueues increment
 * from this base; when the last task completes the counter drops to zero and
 * @c release_stored_slot_messages() is triggered.
 *
 * Safe to call when the counter is already at @c nv::SlotTaskPool::SLOT_TASK_SENTINEL (stale
 * sentinel from a UL-only slot that received no EOM).  Logs a debug message in
 * that case and overwrites the stale value.  If live tasks are still in flight
 * (counter != 0 and != sentinel), drops the incoming slot; once the drops pass
 * the guard threshold it also enters L1_RECOVERY, which exits L1 if the ring is
 * still held when recovery reaches its limit.
 *
 * @param slot_u32  Packed SFN/slot for the incoming slot.
 *
 * Deliberately does not clear @c slot_telemetry_[ring_idx]: the per-ring
 * telemetry snapshot is owned by bind_ring_slot(), which re-zeroes it on every
 * FreshBind/Rebound. Every slot that reaches publish stores its first message
 * through store_slot_message, whose rebind path runs bind_ring_slot() when the
 * ring is empty or holds a different slot - so the snapshot is always reset
 * before the new slot stamps or the worker reads it. A prior slot's telemetry
 * (is_csirs_slot, per-channel counters) can therefore never leak into a
 * later slot's snapshot, even though the EOM / error reset paths route here.
 */
void PHY_module::reset_for_slot(const uint32_t slot_u32)
{
    const RingIdx ring_idx = ring_idx_from_slot(PackedSlot{slot_u32});

    // Latch out of the startup window the first time a slot at or past it is armed,
    // so the stale-drop fatal-budget exemption never re-triggers on SFN rollover.
    const sfn_slot_t ss_arm{.u32 = slot_u32};
    if(!startup_boot_complete_ && ss_arm.u16.sfn >= kStartupDirectCplaneWarmupSfns)
    {
        startup_boot_complete_ = true;
    }

    const int32_t cur = task_pool_.tasks_in_flight[ring_idx.get()].load(std::memory_order_acquire);
    if(nv::SlotTaskPool::is_sentinel(cur))
    {
        // Stale sentinel: prior slot at this ring_idx received no EOM (e.g. UL-only slot).
        // No tasks were enqueued so there is no UAF risk — reclaim safely.
        NVLOGD_FMT(TAG,
                   "task_framework: reset_for_slot: ring_idx={} slot=0x{:08X} - stale sentinel "
                   "reclaimed (prior slot had no EOM); overwriting with fresh sentinel",
                   ring_idx,
                   slot_u32);
    }
    else if(cur != 0)
    {
        const uint64_t total_drops       = ++task_pool_.ring_reuse_total_drops[ring_idx.get()];
        const uint32_t consecutive_drops = ++task_pool_.ring_reuse_consecutive_drops[ring_idx.get()];
        if(consecutive_drops <= kMaxConsecutiveRingReuseDrops)
        {
            NVLOGW_FMT(TAG,
                       "reset_for_slot: ring_idx={} slot=0x{:08X} tasks_in_flight={} != 0 "
                       "- dropping incoming slot to avoid UAF consecutive_drops={}/{} "
                       "total_ring_drops={} payload_drops={}",
                       ring_idx,
                       slot_u32,
                       cur,
                       consecutive_drops,
                       kMaxConsecutiveRingReuseDrops,
                       total_drops,
                       task_pool_.ring_reuse_payload_drops[ring_idx.get()]);
            task_pool_.ring_reuse_dropped_slot[ring_idx.get()] = slot_u32;
            return;
        }

        // Prior-slot tasks outlived the drop budget: a stall, not yet a hang. Hand over to
        // L1_RECOVERY, which sheds payload and exits L1 if the ring is still held at its limit
        // (resume waits for every ring to drain). Keep dropping: the ring entry is still live.
        if(consecutive_drops == kMaxConsecutiveRingReuseDrops + 1U)
        {
            NVLOGW_FMT(TAG,
                       "reset_for_slot: ring_idx={} slot=0x{:08X} tasks_in_flight={} != 0 "
                       "- prior slot tasks still live after {} consecutive ring-reuse drops "
                       "(total_ring_drops={} payload_drops={}); entering L1 recovery",
                       ring_idx,
                       slot_u32,
                       cur,
                       consecutive_drops,
                       total_drops,
                       task_pool_.ring_reuse_payload_drops[ring_idx.get()]);
        }
        ENTER_L1_RECOVERY_CAUSE(TAG, "L2A_RING_REUSE_STALL ring_idx={} slot=0x{:08X} tasks_in_flight={} consecutive_drops={}",
                                ring_idx, slot_u32, cur, consecutive_drops);
        task_pool_.ring_reuse_dropped_slot[ring_idx.get()] = slot_u32;
        return;
    }
    task_pool_.ring_reuse_consecutive_drops[ring_idx.get()] = 0;
    task_pool_.ring_reuse_dropped_slot[ring_idx.get()] = SFN_SLOT_INVALID;
    task_pool_.direct_cplane_stale_dropped_slot[ring_idx.get()] = SFN_SLOT_INVALID;
    task_pool_.tasks_in_flight[ring_idx.get()].store(nv::SlotTaskPool::SLOT_TASK_SENTINEL, std::memory_order_release);
    task_pool_.channel_tasks_in_flight[ring_idx.get()].store(nv::SlotTaskPool::SLOT_TASK_SENTINEL, std::memory_order_release);

    // Reset batch accumulators and duplicate-cell bitmaps for this ring slot.
    task_pool_.dlc_batch_accum[ring_idx.get()].reset();
    task_pool_.ulc_batch_accum[ring_idx.get()].reset();
    task_pool_.dlc_accumulated_bitmap[ring_idx.get()] = 0;
    task_pool_.ulc_accumulated_bitmap[ring_idx.get()] = 0;
    clear_direct_cplane_task_args_for_ring(ring_idx);
    // Defensive clear: store_eom_bitmap is also reset inline in process_fapi_messages
    // immediately after EOM fires (before this function is called via run_slot_boundary_reset).
    // This second reset handles the edge case where no EOM was received for this ring slot
    // (e.g. slot dropped / ring overflow) so the bitmap is clean for the next occupant.
    task_pool_.store_eom_bitmap[ring_idx.get()] = 0;
    snapshot_active_cell_state(PackedSlot{slot_u32});
    task_pool_.fapi_first_arrival_ts[ring_idx.get()] = std::chrono::nanoseconds::zero();
    task_pool_.enqueue_phy_work_done[ring_idx.get()].store(false, std::memory_order_release);
    reset_ul_order_scratch(ring_idx);
    l1_admission_[ring_idx.get()].reset();
}

// ---------------------------------------------------------------------------
// Batched DLC/ULC policy push_task implementations and fire helper
// ---------------------------------------------------------------------------

[[nodiscard]] bool PHY_module::DlcBatchPolicy::push_task(
    uint64_t ts, l1_task_work_fn_t fn, void* arg, worker_id wid)
{
    return PHYDriverProxy::getInstance()
        .l1_push_new_dl_task(ts, "task_dlc_batch", fn, arg, 0, 1, 1, wid);
}

[[nodiscard]] bool PHY_module::UlcBatchPolicy::push_task(
    uint64_t ts, l1_task_work_fn_t fn, void* arg, worker_id /*wid*/)
{
    return PHYDriverProxy::getInstance()
        .l1_push_new_ul_task(ts, "task_ulc_batch", fn, arg, 0, 1, 1, INVALID_WORKER_ID);
}

/**
 * @brief Fill one CplaneBatchTaskArg and push it onto the direction TaskList.
 *
 * Does not split cells. The caller (@c plan_and_fire_eom_batches) already
 * wrote @c n_cells / @c cell_ids for @p local_batch_idx. Increments
 * @c tasks_in_flight by 1 before the push.
 *
 * @param[in] ring_idx          Ring-buffer index for the current slot.
 * @param[in] ss_curr           Packed SFN/slot being fired.
 * @param[in,out] accums        Per-ring @c CplaneBatchAccum span.
 * @param[in,out] batch_pool    Per-ring @c CplaneBatchTaskArg pool.
 * @param[in] local_batch_idx   Index within this slot's batches (storage key).
 * @param[in] n_cells_in_batch  Cells in this batch.
 * @param[in] batch_id          0-based batch id written into the task arg.
 * @param[in] total_batches     Planned batch count for this direction+slot.
 * @param[in] task_ts_ns        Execution timestamp forwarded to @c push_task.
 * @thread_safety Must be called from the PHY_module message-processing thread only.
 */
template <CplaneBatchPolicy Policy>
void PHY_module::fire_cplane_batch(
    RingIdx                           ring_idx,
    sfn_slot_t                        ss_curr,
    std::span<nv::CplaneBatchAccum>   accums,
    std::span<nv::CplaneBatchTaskArg> batch_pool,
    uint8_t local_batch_idx,
    uint8_t n_cells_in_batch,
    uint8_t batch_id,
    uint8_t total_batches,
    uint64_t task_ts_ns)
{
    auto& accum = accums[ring_idx.get()];
    if (n_cells_in_batch == 0) { return; }

    const uint32_t batch_idx =
        ring_idx.get() * static_cast<uint32_t>(MAX_CELLS_PER_SLOT) + local_batch_idx;
    if (batch_idx >= batch_pool.size())
    {
        NVLOGF_FMT(TAG, AERIAL_L2ADAPTER_EVENT,
                   "fire_cplane_batch: batch_idx={} out of range [0,{}) ring_idx={} - "
                   "logic error (local_batch_idx={} n_cells={}); dropping batch",
                   batch_idx, batch_pool.size(), ring_idx,
                   local_batch_idx, n_cells_in_batch);
        accum.batch_count = 0;
        return;
    }
    auto& barg        = batch_pool[batch_idx];
    barg.phy_module   = this;
    barg.ring_idx     = ring_idx;
    barg.packed_slot  = PackedSlot{ss_curr.u32};
    barg.n_cells      = n_cells_in_batch;
    barg.process_cell = Policy::process_cell_fn();
    barg.on_complete  = &PHY_module::s_done;
    barg.slot_map     = Policy::get_slot_map(this, ring_idx, barg.cell_ids[0]);
    barg.post_batch   = (barg.slot_map != nullptr) ? Policy::post_batch_fn() : nullptr;
    barg.on_batch_error = (barg.slot_map != nullptr) ? Policy::on_batch_error_fn() : nullptr;
    const bool is_dl_direction = std::is_same_v<Policy, DlcBatchPolicy>;
    barg.direction    = is_dl_direction
        ? nv::CplaneBatchDirection::DOWNLINK
        : nv::CplaneBatchDirection::UPLINK;
    barg.batch_id     = batch_id;
    barg.total_batches = total_batches;
    const std::size_t max_num_dl_batches = config_options_.cplane_max_num_dl_batches;

    // Direction ranges are disjoint within one slot: DL uses
    // [0, max_num_dl_batches), UL is offset by max_num_dl_batches.
    // The same batch_id is reused every slot, so slot N and slot N+1
    // batch k share a CPlaneGenerator workspace if both are in flight
    // (pinning hides this for affinity-ON DL only; UL never pins).
    barg.transaction_id = is_dl_direction
        ? batch_id
        : max_num_dl_batches + batch_id;

    // Increment BEFORE push_task to prevent premature zero-crossing: a concurrent
    // on_slot_channel_task_complete() could otherwise see the counter reach 0 between
    // the push and the first on_complete callback, triggering an early slot release.
    // Policy::on_drop() undoes this increment if push_task fails.
    task_pool_.tasks_in_flight[ring_idx.get()].fetch_add(1, std::memory_order_acq_rel);

    worker_id wid = INVALID_WORKER_ID;
    if constexpr (std::is_same_v<Policy, DlcBatchPolicy>)
    {
        wid = PHYDriverProxy::getInstance().l1_get_dl_cplane_worker_id(static_cast<int>(batch_id));
    }
    const bool push_ok = Policy::push_task(task_ts_ns, task_work_fn_cplane_batch, &barg, wid);
    if(!push_ok)
    {
        Policy::on_drop(this, ring_idx, PackedSlot{ss_curr.u32});
        NVLOGW_FMT(TAG, "fire_cplane_batch: ring_idx={} n_cells={} slot=0x{:08X} - "
                   "push_task() failed; batch dropped",
                   ring_idx, n_cells_in_batch, ss_curr.u32);
    }
    else
    {
        NVLOGD_FMT(TAG, "task_framework: fired cplane_batch ring_idx={} n_cells={} "
                   "batch_id={} slot=0x{:08X} tasks_in_flight={}",
                   ring_idx, n_cells_in_batch, batch_id, ss_curr.u32,
                   task_pool_.tasks_in_flight[ring_idx.get()].load());
    }
    if (push_ok)
    {
        ++accum.batch_count;
    }

    // Stash the running batch count on the slot map so cuphydriver-side task bodies
    // (Compression, GPU Comm TX, BufCleanup, Debug on DL; Order Kernel, PUCCH+PUSCH,
    // Early UCI Ind, UL3 on UL) can read a path-aware contributor count via
    // SlotMap{Dl,Ul}::getNum{Dlc,Ulc}Tasks() instead of recomputing from worker count.
    // Updated on every fire so the slot map holds the final count once all
    // batches for this slot have been scheduled.  No-op
    // when slot_map is null (e.g., partial dispatch failure paths).
    if (barg.direction == nv::CplaneBatchDirection::DOWNLINK) {
        l1_set_num_dlc_tasks_for_slot(barg.slot_map, static_cast<int>(accum.batch_count));
    } else {
        l1_set_num_ulc_tasks_for_slot(barg.slot_map, static_cast<int>(accum.batch_count));
    }
}

// ---------------------------------------------------------------------------

/**
 * @brief Accumulate a per-cell DL C-plane entry for EOM batch scheduling.
 *
 * Called from the msg-processing thread on each SLOT.response, before
 * the global EOM gate. Locates this cell's DL_TTI.req and UL_DCI.req,
 * sets @c dlc_accumulated_bitmap (including PDU-empty deliveries, as a
 * duplicate-SLOT.resp guard), stores per-cell data in
 * @c dlc_task_args[ring_idx * MAX_CELLS_PER_SLOT + cell_id], and appends
 * @p cell_id onto @c CplaneBatchAccum in arrival order.
 *
 * EOM planning in @c enqueue_channel_tasks even-splits pending cells
 * into @c min(N, W_dl) DL batches. @c tasks_in_flight is incremented
 * by 1 per batch in @c fire_cplane_batch, not here.
 *
 * @param[in] cell_id FAPI cell identifier (0 … MAX_CELLS_PER_SLOT-1).
 * @param[in] ss_curr Packed SFN/slot of the current slot.
 * @thread_safety Must be called from the PHY_module message-processing thread only.
 */
void PHY_module::accumulate_dlc_for_cell(uint32_t cell_id, sfn_slot_t ss_curr)
{
    if(cell_id >= MAX_CELLS_PER_SLOT)
    {
        NVLOGW_FMT(TAG, "accumulate_dlc_for_cell: cell_id={} out of range slot=0x{:08X}", cell_id, ss_curr.u32);
        return;
    }
    if (!has_real_phy_driver())
    {
        return;
    }

    const RingIdx ring_idx = ring_idx_from_slot(PackedSlot{ss_curr.u32});
    const uint32_t arg_idx = ring_idx.get() * static_cast<uint32_t>(MAX_CELLS_PER_SLOT) + cell_id;

    // Duplicate-cell guard: skip if this cell's SLOT.resp was already accumulated
    // for this ring slot (e.g. duplicate FAPI delivery).
    const uint64_t cell_bit = uint64_t{1} << cell_id;
    if(task_pool_.dlc_accumulated_bitmap[ring_idx.get()] & cell_bit)
    {
        NVLOGW_FMT(TAG,
                   "accumulate_dlc_for_cell: cell_id={} slot=0x{:08X} - "
                   "duplicate SLOT.resp for this ring slot, skipping",
                   cell_id,
                   ss_curr.u32);
        return;
    }
    task_pool_.dlc_accumulated_bitmap[ring_idx.get()] |= cell_bit;
    // Bitmap is set here, BEFORE the early-exit PDU check below, intentionally:
    // a SLOT.resp with no DL_TTI/UL_DCI PDUs for this cell is still a valid delivery.
    // Marking the bit now ensures a duplicate SLOT.resp for the same ring slot is
    // suppressed even when no batch task is enqueued for this cell.

    auto& slot_store = slot_message_storage(ss_curr.u32);

    // Locate this cell's DL_TTI.req and UL_DCI.req in one pass over the ring store.
    phy_mac_msg_desc* dl_tti     = nullptr;
    phy_mac_msg_desc* ul_dci     = nullptr;
    uint16_t          dl_tti_idx = 0;

    const uint16_t n_dl = slot_store.dl_tti_count();
    const uint16_t n_ul = slot_store.ul_dci_count();

    for(uint16_t i = 0; i < std::max(n_dl, n_ul); ++i)
    {
        if(dl_tti == nullptr && i < n_dl &&
           static_cast<uint32_t>(slot_store.dl_tti_messages()[i].cell_id) == cell_id)
        {
            dl_tti     = &slot_store.dl_tti_messages()[i];
            dl_tti_idx = i;
        }
        if(ul_dci == nullptr && i < n_ul &&
           static_cast<uint32_t>(slot_store.ul_dci_messages()[i].cell_id) == cell_id)
        {
            ul_dci = &slot_store.ul_dci_messages()[i];
        }
        if(dl_tti != nullptr && ul_dci != nullptr)
        {
            break;
        }
    }

    // Gate on a non-zero PDU count so that a DL_TTI.req with no PDUs does not
    // fire a degenerate batch (matches the channel mask scan in
    // enqueue_channel_tasks). Uses the store-time sidecar — no payload walk.
    const bool has_dl_pdus =
        (dl_tti != nullptr) && slot_store.dl_tti_pdu_counts(dl_tti_idx).any_channel();
    const bool has_ul_dcis = (ul_dci != nullptr);

    if(!has_dl_pdus && !has_ul_dcis)
    {
        task_pool_.dlc_task_args[arg_idx] = {};
        return;
    }

    // Store per-cell data in ring-indexed storage — no cross-slot aliasing possible.
    // Accessed by s_process_dlc_cell inside the batch worker.
    auto& arg = task_pool_.dlc_task_args[arg_idx];
    arg       = {&PHY_instances()[cell_id].get(), dl_tti, ul_dci};

    auto& accum = task_pool_.dlc_batch_accum[ring_idx.get()];
    if (accum.n_pending >= CPLANE_BATCH_CELL_LIMIT)
    {
        NVLOGF_FMT(TAG, AERIAL_L2ADAPTER_EVENT,
                   "accumulate_dlc_for_cell: n_pending={} at limit {} ring_idx={} "
                   "slot=0x{:08X} cell_id={}",
                   accum.n_pending, CPLANE_BATCH_CELL_LIMIT, ring_idx,
                   ss_curr.u32, cell_id);
        return;
    }
    accum.cell_ids[accum.n_pending] = static_cast<uint8_t>(cell_id);
    ++accum.n_pending;

    NVLOGD_FMT(TAG,
               "task_framework: accumulated DLC cell_id={} slot=0x{:08X} ring_idx={} "
               "has_dl_pdus={} has_ul_dcis={} n_pending={}",
               cell_id, ss_curr.u32, ring_idx, has_dl_pdus, has_ul_dcis,
               accum.n_pending);
}

/**
 * @brief Drop a direct C-plane slot whose FAPI input arrived too late to launch.
 *
 * A slot is dropped only when @p slot_interval exceeds
 * @c kMaxDirectCplaneStaleSlotInterval. On-time slots in the startup SFN window
 * are launched. Consecutive stale drops inside that window do not consume the
 * fatal budget. On a drop the ring is fully reset (both counters zeroed,
 * accumulators/bitmaps cleared, stored FAPI released, TX_DATA H2D reset) so the
 * next occupant arms cleanly. After @c kMaxDirectCplaneConsecutiveStaleDrops consecutive
 * non-startup drops the ring is left untouched and a fatal is logged so a genuinely stuck
 * input is not masked by silent resets.
 *
 * Must be called before any C-plane batch is fired for the slot, so zeroing the counters
 * cannot race an in-flight task completion.
 *
 * @param ss_curr            Packed SFN/slot reaching EOM.
 * @param ring_idx           Ring index for @p ss_curr.
 * @param slot_interval      FAPI latency (in slots) snapshotted under @c tick_lock.
 * @param ss_tick_snapshot   SFN/slot tick snapshot, for diagnostics only.
 * @param curr_tick_snapshot current_tick_ snapshot, for diagnostics only.
 * @return @c true if the slot was dropped and the caller must return; @c false to proceed.
 */
[[nodiscard]] bool PHY_module::try_drop_stale_direct_cplane_slot(const sfn_slot_t               ss_curr,
                                                                 const RingIdx                   ring_idx,
                                                                 const uint32_t                 slot_interval,
                                                                 const sfn_slot_t               ss_tick_snapshot,
                                                                 const std::chrono::nanoseconds curr_tick_snapshot)
{
    if(slot_interval <= kMaxDirectCplaneStaleSlotInterval)
    {
        return false;
    }

    const bool in_startup_warmup =
        !startup_boot_complete_ && is_startup_direct_cplane_warmup_slot(ss_curr.u32);

    const auto now_ns = slot_dispatch_now_ns();
    // Warmup drops must not consume the fatal consecutive-drop budget (mirrors the
    // ring-reuse startup-tolerance path): only genuine stale drops increment it, so
    // the abort threshold measures steady-state lateness, not boot transients.
    // A slot with a payload already dropped at ingress does not count: L2 got
    // ERROR.indication for it and, as in the legacy path, late FAPI never ends L1.
    // late_payload_dropped_slot is checked too because reset_for_slot() clears
    // direct_cplane_stale_dropped_slot at SLOT.resp, before EOM gets here. Other
    // payload drops (payload_dropped_slot) still count.
    const bool already_counted =
        task_pool_.direct_cplane_stale_dropped_slot[ring_idx.get()] == ss_curr.u32 ||
        task_pool_.late_payload_dropped_slot[ring_idx.get()] == ss_curr.u32;
    const uint32_t consecutive_drops = (in_startup_warmup || already_counted)
        ? task_pool_.direct_cplane_stale_slot_drops[ring_idx.get()]
        : ++task_pool_.direct_cplane_stale_slot_drops[ring_idx.get()];
    const uint64_t total_drops = ++task_pool_.direct_cplane_total_stale_drops[ring_idx.get()];
    const int64_t slot_age_ns =
        static_cast<int64_t>(slot_interval) * static_cast<int64_t>(mu_to_ns(tick_updater_.mu_highest_));

    if(!in_startup_warmup && consecutive_drops > kMaxDirectCplaneConsecutiveStaleDrops)
    {
        NVLOGF_FMT(TAG,
                   AERIAL_L2ADAPTER_EVENT,
                   "DIRECT_CPLANE_STALE_DROP slot=0x{:08X} sfn={} slot={} ring_idx={} "
                   "slot_interval={} max_interval={} slot_age_ns={} ss_tick={}.{} "
                   "current_tick_ns={} now_ns={} consecutive_drops={} total_drops={} "
                   "- direct C-plane FAPI input remains too late; exiting",
                   ss_curr.u32,
                   ss_curr.u16.sfn,
                   ss_curr.u16.slot,
                   ring_idx,
                   slot_interval,
                   kMaxDirectCplaneStaleSlotInterval,
                   slot_age_ns,
                   ss_tick_snapshot.u16.sfn,
                   ss_tick_snapshot.u16.slot,
                   curr_tick_snapshot.count(),
                   now_ns.count(),
                   consecutive_drops,
                   total_drops);
        return true;
    }

    if(in_startup_warmup)
    {
        NVLOGD_FMT(TAG,
                   "DIRECT_CPLANE_STARTUP_WARMUP_DROP slot=0x{:08X} sfn={} slot={} "
                   "ring_idx={} warmup_sfns={} slot_interval={} slot_age_ns={} "
                   "ss_tick={}.{} current_tick_ns={} now_ns={} total_slot_drops={} "
                   "- dropping stale startup direct C-plane slot before task launch",
                   ss_curr.u32,
                   ss_curr.u16.sfn,
                   ss_curr.u16.slot,
                   ring_idx,
                   kStartupDirectCplaneWarmupSfns,
                   slot_interval,
                   slot_age_ns,
                   ss_tick_snapshot.u16.sfn,
                   ss_tick_snapshot.u16.slot,
                   curr_tick_snapshot.count(),
                   now_ns.count(),
                   total_drops);
    }
    else
    {
        NVLOGD_FMT(TAG,
                   "DIRECT_CPLANE_STALE_DROP slot=0x{:08X} sfn={} slot={} ring_idx={} "
                   "slot_interval={} max_interval={} slot_age_ns={} ss_tick={}.{} "
                   "current_tick_ns={} now_ns={} consecutive_drops={}/{} total_drops={} "
                   "- dropping expired direct C-plane slot before task launch",
                   ss_curr.u32,
                   ss_curr.u16.sfn,
                   ss_curr.u16.slot,
                   ring_idx,
                   slot_interval,
                   kMaxDirectCplaneStaleSlotInterval,
                   slot_age_ns,
                   ss_tick_snapshot.u16.sfn,
                   ss_tick_snapshot.u16.slot,
                   curr_tick_snapshot.count(),
                   now_ns.count(),
                   consecutive_drops,
                   kMaxDirectCplaneConsecutiveStaleDrops,
                   total_drops);
    }

    auto& store = slot_message_storage(ss_curr.u32);
    store.set_ready(true);
    reset_txdata_h2d_state_for_ring(ring_idx.get());
    release_stored_slot_messages(ss_curr.u32);
    task_pool_.tasks_in_flight[ring_idx.get()].store(0, std::memory_order_release);
    task_pool_.channel_tasks_in_flight[ring_idx.get()].store(0, std::memory_order_release);
    task_pool_.dlc_batch_accum[ring_idx.get()].reset();
    task_pool_.ulc_batch_accum[ring_idx.get()].reset();
    task_pool_.dlc_accumulated_bitmap[ring_idx.get()] = 0;
    task_pool_.ulc_accumulated_bitmap[ring_idx.get()] = 0;
    clear_direct_cplane_task_args_for_ring(ring_idx);
    task_pool_.store_eom_bitmap[ring_idx.get()] = 0;
    task_pool_.last_finalized_slot[ring_idx.get()] = ss_curr.u32;
    task_pool_.direct_cplane_stale_dropped_slot[ring_idx.get()] = ss_curr.u32;
    reset_ul_order_scratch(ring_idx);
    return true;
}

namespace {

/**
 * @brief C++20 zero-size type tag pairing a channel-mask bit with a
 *        @c cell_group_command member function pointer via @c auto NTTP.
 *
 * All members are @c static @c constexpr; the type has no runtime storage.
 *
 * @tparam Bit  Bitmask value (e.g. @c CH_PDSCH) that enables this channel.
 * @tparam MFn  Pointer to the @c cell_group_command getter (e.g.
 *              @c &cell_group_command::get_pdsch_params) invoked when
 *              @c bit is set in the active channel mask.
 */
template <uint32_t Bit, auto MFn>
struct Ch final {
    static constexpr uint32_t bit = Bit;
    static constexpr auto      fn = MFn;
};

/**
 * @brief For each tag type @c Cs whose bit is set in @p mask, invokes
 *        @c (grp.*Cs::fn)() to register the corresponding channel in @p grp.
 *
 * Return values from the getters are intentionally discarded; the call is
 * made solely for the @c create_if side-effect that populates
 * @c cell_group_command::channel_idx[].
 *
 * @tparam Cs   Pack of @c Ch<Bit,MFn> tag types to evaluate.
 * @param  grp  @c cell_group_command whose @c channel_idx[] will be populated.
 * @param  mask Bitmask of active channels; a getter is called only when
 *              the corresponding @c Cs::bit is set.
 */
template <typename... Cs>
void prime_channels_from_mask(
    slot_command_api::cell_group_command& grp,
    uint32_t mask) noexcept
{
    auto prime_one = [&](auto channel) noexcept {
        using C = decltype(channel);
        if (mask & C::bit) {
            std::invoke(C::fn, grp);
        }
    };

    (prime_one(Cs{}), ...);
}

/**
 * @brief Registers all active slot channels in @p grp on the message thread,
 *        before any worker reads @c cell_group_command::channel_idx[].
 *
 * DL_TTI PDCCH and UL_DCI both feed the DL PDCCH aggregate path, and both
 * register the shared PDCCH params once, as PDCCH_DL.  PDCCH_UL is never
 * registered and the cuphydriver PDCCH_UL aggregate pool does not exist.
 * All other DL and UL channels are registered
 * via @c prime_channels_from_mask using the bit constants passed as NTTPs.
 *
 * Side effects: may invoke @c cg_t::get_pdcch_params, @c get_pdsch_params,
 * @c get_csirs_params, @c get_pbch_params, @c get_pusch_params,
 * @c get_prach_params, @c get_pucch_params, and @c get_srs_params.
 *
 * @tparam ChPdsch      Bit value for PDSCH in the DL mask.
 * @tparam ChCsirs      Bit value for CSI-RS in the DL mask.
 * @tparam ChSsb        Bit value for SSB/PBCH in the DL mask.
 * @tparam ChPusch      Bit value for PUSCH in the UL mask.
 * @tparam ChPrach      Bit value for PRACH in the UL mask.
 * @tparam ChPucch      Bit value for PUCCH in the UL mask.
 * @tparam ChSrs        Bit value for SRS in the UL mask.
 * @param  grp          @c cell_group_command to populate.
 * @param  dl_mask      Active DL channel bitmask (excluding PDCCH).
 * @param  ul_mask      Active UL channel bitmask.
 * @param  has_pdcch_dl @c true if a DL_TTI.req contained PDCCH PDUs.
 * @param  has_ul_dci   @c true if a UL_DCI.req is present for this slot.
 */
template <uint32_t ChPdsch, uint32_t ChCsirs, uint32_t ChSsb,
          uint32_t ChPusch, uint32_t ChPrach, uint32_t ChPucch, uint32_t ChSrs>
void
prime_slot_command_channel_params(
    slot_command_api::cell_group_command& grp,
    const uint32_t dl_mask,
    const uint32_t ul_mask,
    const bool has_pdcch_dl,
    const bool has_ul_dci) noexcept
{
    using cg_t = slot_command_api::cell_group_command;

    if (has_pdcch_dl || has_ul_dci) {
        grp.ensure_pdcch_params(slot_command_api::PDCCH_DL);
    }

    prime_channels_from_mask<
        Ch<ChPdsch, &cg_t::get_pdsch_params>,
        Ch<ChCsirs, &cg_t::get_csirs_params>,
        Ch<ChSsb,   &cg_t::get_pbch_params>
    >(grp, dl_mask);

    prime_channels_from_mask<
        Ch<ChPusch, &cg_t::get_pusch_params>,
        Ch<ChPrach, &cg_t::get_prach_params>,
        Ch<ChPucch, &cg_t::get_pucch_params>,
        Ch<ChSrs,   &cg_t::get_srs_params>
    >(grp, ul_mask);
}

} // namespace

/**
 * @brief EOM path: fire C-plane batches, then enqueue DL/UL channel-aggr tasks.
 *
 * Called from the msg-processing thread once the EOM gate fires (all
 * active cells have delivered SLOT.response). Order:
 *
 *   1. Wire early C-plane DL/UL slot maps. @c plan_and_fire_eom_batches
 *      even-splits pending cells into @c min(N, W) batches;
 *      @c fire_cplane_batch pushes each batch (DL C-plane onto the DL
 *      TaskList, optionally pinned; UL C-plane onto the UL TaskList,
 *      never pinned).
 *   2. @c arm_tx_data_h2d (CPU count + arm; no CUDA).
 *   3. Push one worker task per active DL channel (PDSCH, CSI-RS, PDCCH,
 *      SSB, DL_BFW) onto the DL pool, then push UL L2A channel-aggr
 *      (PUSCH, PRACH, PUCCH, SRS, UL_BFW) onto the same DL pool with
 *      @c INVALID_WORKER_ID. UL C-plane batches stay on the UL pool.
 *   4. Drop both sentinels. Channel-aggr count is added to
 *      @c tasks_in_flight (already includes C-plane batches) and to
 *      @c channel_tasks_in_flight.
 *
 * When @c channel_tasks_in_flight drains, @c publish_slot_command
 * enqueues U-plane work independent of C-plane. When @c tasks_in_flight
 * drains, @c finalize_slot_cleanup releases stored FAPI. Either step
 * runs inline here if its set already drained, else from the last
 * completing task. No serial replay runs on the msg thread.
 *
 * @param[in] ss_curr Packed SFN/slot of the slot that just reached EOM.
 * @thread_safety Must be called from the PHY_module message-processing thread only.
 */
void PHY_module::enqueue_channel_tasks(sfn_slot_t ss_curr)
{
    const RingIdx ring_idx = ring_idx_from_slot(PackedSlot{ss_curr.u32});

    if (!has_real_phy_driver()) [[unlikely]]
    {
        // kTestTypeL2AdapterStandalone is l2adapter standalone. A null driver
        // with any other test_type (normal, tick unit test, init) still drops the slot.
        if (test_type == kTestTypeL2AdapterStandalone)
        {
            complete_standalone_slot(ss_curr);
            return;
        }

        NVLOGW_FMT(TAG,
                   "task_framework: dropping slot at EOM - no real PHY driver "
                   "(test/init condition) ss=0x{:08X} ring_idx={}",
                   ss_curr.u32, ring_idx);
        release_stored_slot_messages(ss_curr.u32);
        // RELEASE: pairs with the acquire load in handle_slot_response_eom()
        // and run_slot_boundary_reset(), which call reset_for_slot() only when
        // tasks_in_flight == 0. reset_for_slot() then rearms both counters.
        task_pool_.tasks_in_flight[ring_idx.get()].store(0, std::memory_order_release);
        task_pool_.channel_tasks_in_flight[ring_idx.get()].store(0, std::memory_order_release);
        task_pool_.dlc_batch_accum[ring_idx.get()].reset();
        task_pool_.ulc_batch_accum[ring_idx.get()].reset();
        task_pool_.dlc_accumulated_bitmap[ring_idx.get()] = 0;
        task_pool_.ulc_accumulated_bitmap[ring_idx.get()] = 0;
        clear_direct_cplane_task_args_for_ring(ring_idx);
        task_pool_.direct_cplane_stale_slot_drops[ring_idx.get()] = 0;
        task_pool_.direct_cplane_stale_dropped_slot[ring_idx.get()] = SFN_SLOT_INVALID;
        return;
    }

    // Defense-in-depth: the sentinel must already be armed by reset_for_slot().
    // Check it before any counter-modifying work (slot-map setup is counter-neutral,
    // but the C-plane batch fire below increments tasks_in_flight). Catching a
    // missing/leaked sentinel here prevents fired batches from masking an off-by-k
    // counter (SENTINEL - k + n_batches >= SENTINEL) and avoids firing tasks into a
    // corrupt slot.
    if(task_pool_.tasks_in_flight[ring_idx.get()].load(std::memory_order_acquire) < nv::SlotTaskPool::SLOT_TASK_SENTINEL)
    {
        NVLOGF_FMT(TAG, AERIAL_L2ADAPTER_EVENT, "enqueue_channel_tasks: sentinel missing at ring_idx={} slot=0x{:08X} "
                                                "tasks_in_flight_={} - sentinel corrupted or reset_for_slot() guard missed",
                   ring_idx,
                   ss_curr.u32,
                   task_pool_.tasks_in_flight[ring_idx.get()].load());
        return;
    }

    uint64_t ul_cplane_task_ts_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());

    // Direct FAPI-to-C-plane is the only mode: always wire up the early C-plane slot maps.
    {
        auto& slot_cmd = slot_command_array.at(current_slot_cmd_index);
        uint32_t slot_interval = 0;
        sfn_slot_t ss_tick_snapshot{};
        std::chrono::nanoseconds curr_tick_snapshot{};
        {
            const std::lock_guard<std::mutex> lock(tick_lock);
            ss_tick_snapshot = ss_tick.load();
            slot_interval = get_fapi_latency(ss_curr);
            curr_tick_snapshot = current_tick_;
            slot_cmd.tick_original =
                curr_tick_snapshot -
                std::chrono::nanoseconds(slot_interval * mu_to_ns(tick_updater_.mu_highest_));
        }

        if(try_drop_stale_direct_cplane_slot(ss_curr, ring_idx, slot_interval,
                                             ss_tick_snapshot, curr_tick_snapshot))
        {
            return;
        }

        task_pool_.direct_cplane_stale_slot_drops[ring_idx.get()] = 0;
        task_pool_.direct_cplane_stale_dropped_slot[ring_idx.get()] = SFN_SLOT_INVALID;

        const auto t0 = std::chrono::nanoseconds(
            sfn_to_tai(ss_curr.u16.sfn, ss_curr.u16.slot,
                       slot_cmd.tick_original.count() + AppConfig::getInstance().getTaiOffset(),
                       gps_alpha_, gps_beta_, tick_updater_.mu_highest_) -
            AppConfig::getInstance().getTaiOffset());

        // UL_DCI-only cells also need a DL output buffer: PDCCH carries the UL
        // grant on the downlink and writes IQ samples into the DL output tensor.
        // The raw accumulated bitmaps are duplicate-delivery guards; early slot maps
        // must only count cells that have current C-plane work and a live task arg.
        uint64_t dl_cplane_cell_bitmap = 0;
        uint64_t ul_cplane_cell_bitmap = 0;
        for (uint32_t cid = 0; cid < total_cell_num; ++cid)
        {
            const uint64_t cell_bit = uint64_t{1} << cid;
            const uint32_t arg_idx = ring_idx.get() * static_cast<uint32_t>(MAX_CELLS_PER_SLOT) + cid;

            if ((task_pool_.dlc_accumulated_bitmap[ring_idx.get()] & cell_bit) != 0)
            {
                const auto& dl_arg = task_pool_.dlc_task_args[arg_idx];
                if (dl_arg.phy_inst != nullptr && (dl_arg.dl_tti != nullptr || dl_arg.ul_dci != nullptr))
                {
                    dl_cplane_cell_bitmap |= cell_bit;
                }
            }

            if ((task_pool_.ulc_accumulated_bitmap[ring_idx.get()] & cell_bit) != 0)
            {
                const auto& ul_arg = task_pool_.ulc_task_args[arg_idx];
                if (ul_arg.phy_inst != nullptr && ul_arg.ul_tti != nullptr)
                {
                    ul_cplane_cell_bitmap |= cell_bit;
                }
            }
        }

        const auto slot_maps = l1_setup_early_cplane_slot_maps(
            PHYDriverProxy::getInstance().get_driver(),
            ss_curr.u16.sfn,
            ss_curr.u16.slot,
            t0,
            dl_cplane_cell_bitmap,
            ul_cplane_cell_bitmap);

        if (dl_cplane_cell_bitmap != 0 && slot_maps.dl == nullptr)
        {
            NVLOGW_FMT(TAG,
                       "enqueue_channel_tasks: direct C-plane DL slot map unavailable "
                       "slot=0x{:08X} ring_idx={} dl_bitmap=0x{:X}",
                       ss_curr.u32, ring_idx, dl_cplane_cell_bitmap);
        }
        if (ul_cplane_cell_bitmap != 0 && slot_maps.ul == nullptr)
        {
            NVLOGW_FMT(TAG,
                       "enqueue_channel_tasks: direct C-plane UL slot map unavailable "
                       "slot=0x{:08X} ring_idx={} ul_bitmap=0x{:X}",
                       ss_curr.u32, ring_idx, ul_cplane_cell_bitmap);
        }

        for (uint32_t cid = 0; cid < total_cell_num; ++cid)
        {
            const uint64_t cell_bit = uint64_t{1} << cid;
            if (dl_cplane_cell_bitmap & cell_bit)
            {
                task_pool_.dlc_task_args[ring_idx.get() * MAX_CELLS_PER_SLOT + cid].slot_map_dl =
                    slot_maps.dl;
            }
            if (ul_cplane_cell_bitmap & cell_bit)
            {
                task_pool_.ulc_task_args[ring_idx.get() * MAX_CELLS_PER_SLOT + cid].slot_map_ul =
                    slot_maps.ul;
            }
        }
    }

    // EOM planner: even-split pending cell_ids across the direction worker pool.
    const auto plan_and_fire_eom_batches =
        [ring_idx, slot_u32 = ss_curr.u32](auto& accum,
                                           auto& batch_pool,
                                           uint8_t w,
                                           std::string_view direction_tag,
                                           auto&& fire_batch) {
            const uint8_t n_total_cells = accum.n_pending;
            if (n_total_cells == 0) { return; }

            const uint8_t total_batches = cplane_num_batches(n_total_cells, w);

            const uint32_t batch_base = ring_idx.get() * static_cast<uint32_t>(MAX_CELLS_PER_SLOT);
            uint8_t cell_cursor = 0;

            for (uint8_t local_batch_idx = 0; local_batch_idx < total_batches; ++local_batch_idx)
            {
                const uint32_t batch_idx = batch_base + local_batch_idx;
                if (batch_idx >= batch_pool.size())
                {
                    NVLOGF_FMT(TAG, AERIAL_L2ADAPTER_EVENT,
                               "enqueue_channel_tasks: {} batch_idx={} out of range [0,{}) "
                               "ring_idx={} slot=0x{:08X} - dropping remaining EOM batches",
                               direction_tag, batch_idx, batch_pool.size(), ring_idx, slot_u32);
                    accum.reset();
                    return;
                }
                const uint8_t n_cells_this_batch =
                    cplane_batch_size(n_total_cells, total_batches, local_batch_idx);
                if (n_cells_this_batch == 0)
                {
                    NVLOGF_FMT(TAG, AERIAL_L2ADAPTER_EVENT,
                               "enqueue_channel_tasks: {} batch_idx={} has zero cells "
                               "ring_idx={} slot=0x{:08X} - dropping remaining EOM batches",
                               direction_tag, batch_idx, ring_idx, slot_u32);
                    accum.reset();
                    return;
                }
                auto& batch_arg = batch_pool[batch_idx];
                batch_arg.n_cells = n_cells_this_batch;
                for (uint8_t k = 0; k < n_cells_this_batch; ++k)
                {
                    batch_arg.cell_ids[k] = accum.cell_ids[cell_cursor];
                    ++cell_cursor;
                }
                fire_batch(local_batch_idx, local_batch_idx, total_batches, n_cells_this_batch);
            }
            accum.n_pending = 0;
        };
    // Fire all planned DL C-plane batch tasks for this slot.
    const uint64_t dl_cplane_task_ts_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());
    plan_and_fire_eom_batches(task_pool_.dlc_batch_accum[ring_idx.get()],
                              task_pool_.dlc_batch_task_args,
                              config_options_.num_dl_cplane_workers,
                              "DL",
                              [this, ring_idx, ss_curr, dl_cplane_task_ts_ns](uint8_t local_batch_idx,
                                                                              uint8_t batch_id,
                                                                              uint8_t total_batches,
                                                                              uint8_t n_cells_in_batch) {
                                  fire_cplane_batch<DlcBatchPolicy>(ring_idx, ss_curr,
                                                                    task_pool_.dlc_batch_accum,
                                                                    task_pool_.dlc_batch_task_args,
                                                                    local_batch_idx,
                                                                    n_cells_in_batch,
                                                                    batch_id,
                                                                    total_batches,
                                                                    dl_cplane_task_ts_ns);
                              });
    // Fire all planned UL C-plane batch tasks for this slot.
    plan_and_fire_eom_batches(task_pool_.ulc_batch_accum[ring_idx.get()],
                              task_pool_.ulc_batch_task_args,
                              config_options_.num_ul_cplane_workers,
                              "UL",
                              [this, ring_idx, ss_curr, ul_cplane_task_ts_ns](uint8_t local_batch_idx,
                                                                              uint8_t batch_id,
                                                                              uint8_t total_batches,
                                                                              uint8_t n_cells_in_batch) {
                                  fire_cplane_batch<UlcBatchPolicy>(ring_idx, ss_curr,
                                                                    task_pool_.ulc_batch_accum,
                                                                    task_pool_.ulc_batch_task_args,
                                                                    local_batch_idx,
                                                                    n_cells_in_batch,
                                                                    batch_id,
                                                                    total_batches,
                                                                    ul_cplane_task_ts_ns);
                              });
    const SlotChannelScan scan = scan_and_prime_slot_channels(ss_curr);
    const uint32_t active_dl_ch_mask = scan.active_dl_ch_mask;
    const uint32_t active_ul_ch_mask = scan.active_ul_ch_mask;
    const bool has_dl_bfw = scan.has_dl_bfw;
    const bool has_ul_bfw = scan.has_ul_bfw;
    const nv::SlotTypeMask slot_type = scan.slot_type;

    const int32_t n_dl_tasks =
        static_cast<int32_t>(std::popcount(active_dl_ch_mask)) + (has_dl_bfw ? 1 : 0);

    const int32_t n_ul_tasks =
        static_cast<int32_t>(std::popcount(active_ul_ch_mask)) + (has_ul_bfw ? 1 : 0);

    const int32_t n_total = n_dl_tasks + n_ul_tasks;

    NVLOGD_FMT(TAG,
               "task_framework: enqueue_channel_tasks slot=0x{:08X} ring_idx={} "
               "active_dl_ch_mask=0x{:X} active_ul_ch_mask=0x{:X} "
               "has_dl_bfw={} has_ul_bfw={} n_dl_tasks={} n_ul_tasks={} n_total={}",
               ss_curr.u32,
               ring_idx,
               active_dl_ch_mask,
               active_ul_ch_mask,
               has_dl_bfw,
               has_ul_bfw,
               n_dl_tasks,
               n_ul_tasks,
               n_total);

    // -----------------------------------------------------------------------
    // Two-counter publish path: channel-aggr tasks share channel_tasks_in_flight[ring_idx]
    // (publish gate) and, with C-plane batches, tasks_in_flight[ring_idx] (cleanup gate).
    // Push one worker task per active channel. When the channel counter drains,
    // publish_slot_command enqueues U-plane work (independent of C-plane); when the all-tasks
    // counter drains, finalize_slot_cleanup releases stored FAPI messages. Either runs inline
    // below if its set already drained before the sentinels drop, else from the last
    // completing task (channel -> on_slot_channel_aggr_complete, C-plane ->
    // on_slot_channel_task_complete). publish_slot_command applies the direct C-plane skip
    // mask (C-plane already published by the batch tasks) and handles the empty-slot
    // (channel_array_size == 0) case itself.
    // No serial replay runs on the msg thread.
    //
    // Capture the submitted slot command index, then advance to the next buffer.
    // Slot maps keep aggr_slot_info pointers into slot_command_array[slot_cmd_idx],
    // so do not reset that submitted buffer here or in the completion callback.
    // Reset the newly-current buffer instead so the next replay starts cleanly.
    // -----------------------------------------------------------------------
    const uint32_t slot_cmd_idx = current_slot_cmd_index;
    update_slot_cmds_indexes();
    // Next-slot buffer reset is deferred until after channel-task push. It
    // targets the advanced current_slot_cmd_index, distinct from the captured
    // slot_cmd_idx the pushed tasks read, so it need not gate the push.
    // Reset deferred to on_slot_channel_task_complete()

    // Initialise slot type and timing on the captured slot-command entry before
    // any worker tasks are enqueued.  cell_groups.slot and every cell_sub_command
    // .slot mirror the same slot_info so per-cell code sees consistent timing.
    // slot_cmd_idx is always valid: update_slot_cmds_indexes() wraps it modulo
    // slot_command_array.size(), so an out-of-range index is impossible unless
    // the array is empty (caught below).
    assert(slot_cmd_idx < slot_command_array.size());
    const auto slot_info = slot_type_from_mask(slot_type, ss_curr.u16.sfn, ss_curr.u16.slot);
    auto& slot_cmd_entry = slot_command_array[slot_cmd_idx];
    slot_cmd_entry.cell_groups.slot = slot_info;
    // cells is built once at construction with exactly phy_instances_.size()
    // entries (lockstep with phy_refs_ / PHY_instances()), and is never resized,
    // so iterate the vector directly — no bounds-checked .at() needed.
    for(auto& cell : slot_cmd_entry.cells)
    {
        cell.slot = slot_info;
    }

    // Snapshot per-slot diagnostic state and stamp tick_original on the msg
    // thread BEFORE any worker can run. publish_slot_command will read these
    // values from slot_telemetry_[ring_idx] without re-reading singleton
    // scalars that the msg thread may have already overwritten for the next
    // in-flight slot.
    stash_slot_telemetry_for_worker_publish(ring_idx, ss_curr, slot_cmd_idx);

    // ORDERING CONTRACT: dl/ul_aggr_task_args[ring_idx] must be fully visible
    // to any worker thread that executes the tasks enqueued below.  Visibility is
    // guaranteed by the mutex inside l1_push_task_dl / l1_push_task_ul (TaskList
    // lock/unlock), which provides acquire/release ordering between this write and
    // the worker's read.  Do not change the push mechanism without re-establishing
    // this guarantee.
    // .base is intentionally omitted — C++20 designated init leaves it
    // default-initialized to {TaskArgType::DL_AGGR} / {TaskArgType::UL_AGGR}
    // from the default member initializer in the struct definition.
    // arm_tx_data_h2d() (count + arm, no CUDA) makes the staged GPU TB pointers
    // visible before the PDSCH worker is pushed; l1_submit_tb_h2d CUDA (DriverH2D)
    // runs in process_aggr_pdsch_channel on the L2A PDSCH aggr worker (reads the
    // ring). The TX_DATA nvIPC buffers stay in the slot store until the ring entry
    // is reused (retire_tx_data_locked).
    //
    // Until tasks_in_flight below rises above the sentinel, a tick retire sees this
    // slot as drained. Holding the entry lock from the ownership check to that
    // increment means a retire either ran first (lane retired: skip the staged TBs
    // so PDSCH reads no released buffer) or runs after and holds the lane.
    std::unique_lock entry_lock{ring_entry_mutex(ss_curr.u32)};
    if(slot_message_storage(ss_curr.u32).accepts_tx_data_for(ss_curr.u32))
    {
        arm_tx_data_h2d(ss_curr, ring_idx);
    }
    else
    {
        NVLOGW_FMT(TAG,
                   "enqueue_channel_tasks: TX_DATA of slot 0x{:08X} ring_idx={} already retired "
                   "before EOM - PDSCH will be skipped",
                   ss_curr.u32,
                   ring_idx);
        reset_txdata_h2d_state_for_ring(ring_idx.get());
    }
    task_pool_.dl_aggr_task_args[ring_idx.get()] = {
        .phy_module         = this,
        .dispatch           = &DL_DISPATCH_TABLE,
        .packed_slot        = PackedSlot{ss_curr.u32},
        .ring_idx           = ring_idx,
        .active_ch_mask     = active_dl_ch_mask,
        .slot_cmd_idx       = nv::SlotCommandIdx{slot_cmd_idx},
        .slot_type_mask     = slot_type,
        .fapi_to_cplane_direct = true,  // mandatory mode
        .staged_tb_ptrs        = tx_data_ring_.gpu_ptrs(ring_idx.get()),
        .staged_tx_msg_bufs    = tx_data_ring_.msg_bufs(ring_idx.get())};
    task_pool_.ul_aggr_task_args[ring_idx.get()] = {
        .phy_module        = this,
        .dispatch          = &UL_DISPATCH_TABLE,
        .packed_slot       = PackedSlot{ss_curr.u32},
        .ring_idx          = ring_idx,
        .active_ul_ch_mask = active_ul_ch_mask,
        .slot_cmd_idx      = nv::SlotCommandIdx{slot_cmd_idx},
        .slot_type_mask    = slot_type,
        .fapi_to_cplane_direct = true,  // mandatory mode
    };

    // Add the channel task count on top of the sentinel (and on top of any DLC/ULC
    // C-plane batch tasks already fired by plan_and_fire_eom_batches above, which
    // incremented the counter at fire time).
    task_pool_.tasks_in_flight[ring_idx.get()].fetch_add(n_total, std::memory_order_acq_rel);
    // Channel-only counter: counts channel-aggr tasks only, not C-plane batches.
    // Its 0-crossing fires publish independent of C-plane completion.
    task_pool_.channel_tasks_in_flight[ring_idx.get()].fetch_add(n_total, std::memory_order_acq_rel);
    entry_lock.unlock();
    NVLOGD_FMT(TAG,
               "task_framework: EOM fetch_add slot=0x{:08X} ring_idx={} n_total_added={}",
               ss_curr.u32,
               ring_idx,
               n_total);

    // OPT-2: Capture a single timestamp shared by all tasks in this slot batch.
    // All DL and UL channel tasks for this EOM event use the same ts_exec_ns,
    // eliminating repeated system_clock::now() vDSO calls inside the loop.
    const uint64_t ts_exec_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());

    // -----------------------------------------------------------------------
    // OPT-1: Batch-enqueue DL channel tasks under a single TaskList lock.
    // Split-phase: arm_tx_data_h2d already froze staged GPU TB pointers.
    // -----------------------------------------------------------------------
    TaskSpec dl_specs[TaskSpec::BULK_MAX];
    int      n_dl_specs = 0;

    if (active_dl_ch_mask & CH_PDSCH)
    {
        dl_specs[n_dl_specs++] = {"task_aggr_pdsch", task_work_fn_aggr_pdsch, &task_pool_.dl_aggr_task_args[ring_idx.get()], INVALID_WORKER_ID};
    }
    if (active_dl_ch_mask & CH_CSIRS)
    {
        dl_specs[n_dl_specs++] = {"task_aggr_csirs", task_work_fn_aggr_csirs, &task_pool_.dl_aggr_task_args[ring_idx.get()], INVALID_WORKER_ID};
    }
    if (active_dl_ch_mask & CH_PDCCH)
    {
        dl_specs[n_dl_specs++] = {"task_aggr_pdcch", task_work_fn_aggr_pdcch, &task_pool_.dl_aggr_task_args[ring_idx.get()], INVALID_WORKER_ID};
    }
    if (active_dl_ch_mask & CH_SSB)
    {
        dl_specs[n_dl_specs++] = {"task_aggr_ssb", task_work_fn_aggr_ssb, &task_pool_.dl_aggr_task_args[ring_idx.get()], INVALID_WORKER_ID};
    }
    if (has_dl_bfw)
    {
        dl_specs[n_dl_specs++] = {"task_aggr_dlbfw", task_work_fn_aggr_dlbfw, &task_pool_.dl_aggr_task_args[ring_idx.get()], INVALID_WORKER_ID};
    }

    const int n_dl_pushed =
        (n_dl_specs > 0) ? PHYDriverProxy::getInstance().l1_push_new_dl_tasks_bulk(ts_exec_ns, {dl_specs, static_cast<std::size_t>(n_dl_specs)}) : 0;

    // For any DL task that could not be allocated, fire the completion callback
    // directly so that on_slot_channel_task_complete() can still release the slot.
    for(int i = n_dl_pushed; i < n_dl_specs; ++i)
    {
        NVLOGW_FMT(TAG, "enqueue_channel_tasks: DL task '{}' ring_idx={} dropped; "
                        "calling completion callback",
                   dl_specs[i].name,
                   ring_idx);
        on_slot_channel_aggr_complete(ring_idx, task_pool_.dl_aggr_task_args[ring_idx.get()].packed_slot);
    }

    NVLOGD_FMT(TAG, "task_framework: pushed {} of {} DL specs ring_idx={} slot=0x{:08X}", n_dl_pushed, n_dl_specs, ring_idx, ss_curr.u32);

    // -----------------------------------------------------------------------
    // Batch-enqueue UL L2A channel-aggr onto the DL TaskList (generic
    // affinity). UL C-plane batches remain on the UL TaskList.
    // -----------------------------------------------------------------------
    TaskSpec ul_specs[TaskSpec::BULK_MAX];
    int      n_ul_specs = 0;

    if (active_ul_ch_mask & CH_UL_PUSCH)
    {
        ul_specs[n_ul_specs++] = {"task_aggr_pusch", task_work_fn_aggr_pusch, &task_pool_.ul_aggr_task_args[ring_idx.get()], INVALID_WORKER_ID};
    }
    if (active_ul_ch_mask & CH_UL_PRACH)
    {
        ul_specs[n_ul_specs++] = {"task_aggr_prach", task_work_fn_aggr_prach, &task_pool_.ul_aggr_task_args[ring_idx.get()], INVALID_WORKER_ID};
    }
    if (active_ul_ch_mask & CH_UL_PUCCH)
    {
        ul_specs[n_ul_specs++] = {"task_aggr_pucch", task_work_fn_aggr_pucch, &task_pool_.ul_aggr_task_args[ring_idx.get()], INVALID_WORKER_ID};
    }
    if (active_ul_ch_mask & CH_UL_SRS)
    {
        ul_specs[n_ul_specs++] = {"task_aggr_srs", task_work_fn_aggr_srs, &task_pool_.ul_aggr_task_args[ring_idx.get()], INVALID_WORKER_ID};
    }
    if (has_ul_bfw)
    {
        ul_specs[n_ul_specs++] = {"task_aggr_ulbfw", task_work_fn_aggr_ulbfw, &task_pool_.ul_aggr_task_args[ring_idx.get()], INVALID_WORKER_ID};
    }

    const int n_ul_pushed =
        (n_ul_specs > 0) ? PHYDriverProxy::getInstance().l1_push_new_dl_tasks_bulk(ts_exec_ns, {ul_specs, static_cast<std::size_t>(n_ul_specs)}) : 0;

    for(int i = n_ul_pushed; i < n_ul_specs; ++i)
    {
        NVLOGW_FMT(TAG, "enqueue_channel_tasks: UL task '{}' ring_idx={} dropped; "
                        "calling completion callback",
                   ul_specs[i].name,
                   ring_idx);
        on_slot_channel_aggr_complete(ring_idx, task_pool_.ul_aggr_task_args[ring_idx.get()].packed_slot);
    }

    NVLOGD_FMT(TAG, "task_framework: pushed {} of {} UL specs ring_idx={} slot=0x{:08X}", n_ul_pushed, n_ul_specs, ring_idx, ss_curr.u32);

    // Drop BOTH sentinels. Publish is gated on the channel-only counter (fires as soon
    // as all channel-aggr tasks drain, independent of C-plane); cleanup (release) is gated on
    // the all-tasks counter (waits for C-plane too, the last stored-FAPI reader). If either
    // set already drained before its sentinel-drop, that step runs inline here; otherwise the
    // last completing task fires it (channel task -> on_slot_channel_aggr_complete;
    // C-plane -> on_slot_channel_task_complete). Publish before cleanup is guaranteed because
    // all >= channel at all times.
    const int32_t after_ch =
        task_pool_.channel_tasks_in_flight[ring_idx.get()].fetch_sub(
            nv::SlotTaskPool::SLOT_TASK_SENTINEL, std::memory_order_acq_rel)
        - nv::SlotTaskPool::SLOT_TASK_SENTINEL;
    if (after_ch == 0)
    {
        NVLOGD_FMT(TAG, "task_framework: publish inline (channel drained) ring_idx={} slot=0x{:08X}",
                   ring_idx, ss_curr.u32);
        merge_ul_order_scratch(ring_idx);
        on_slot_channels_parsed(ring_idx);
    }
    // Ordering invariant: drop the all-tasks sentinel only AFTER publish returns.
    // Until this drop, tasks_in_flight stays >= SENTINEL, so finalize_slot_cleanup
    // (release_stored_slot_messages) cannot fire on any thread while publish runs.
    // Keep this fetch_sub below on_slot_channels_parsed.
    const int32_t after =
        task_pool_.tasks_in_flight[ring_idx.get()].fetch_sub(
            nv::SlotTaskPool::SLOT_TASK_SENTINEL, std::memory_order_acq_rel)
        - nv::SlotTaskPool::SLOT_TASK_SENTINEL;
    NVLOGD_FMT(TAG,
               "task_framework: sentinel dropped slot=0x{:08X} ring_idx={} after_ch={} after_all={}",
               ss_curr.u32, ring_idx, after_ch, after);
    if (after == 0)
    {
        NVLOGD_FMT(TAG,
                   "task_framework: cleanup inline (all drained) slot=0x{:08X} ring_idx={}",
                   ss_curr.u32, ring_idx);
        finalize_slot_cleanup(ring_idx, PackedSlot{ss_curr.u32});
    }

    // Reset the next-slot buffer last (off the publish path). Targets the advanced
    // current_slot_cmd_index, distinct from the captured slot_cmd_idx workers/submit
    // read — different slot_command_array entries, so no race with a concurrent
    // worker submit in the after_val > 0 case.
    reset_group_command();
    for(uint32_t i = 0; i < static_cast<uint32_t>(phy_refs_.size()); ++i)
    {
        reset_cell_sub_command(i);
    }
}

/**
 * @brief Scan stored FAPI counts, plan the slot's L1-limit admission, prime the
 *        current slot command, and classify the slot.
 *
 * Primes slot_command_array[current_slot_cmd_index]. Does not advance that index.
 *
 * @param[in] ss_curr Packed SFN/slot of the slot that just reached EOM.
 * @return Masks after the channel_idx re-read, the BFW flags, and slot_type.
 *         Discarding the result enqueues or parses the wrong channels.
 * @thread_safety Must be called from the PHY_module message-processing thread only.
 */
[[nodiscard]] PHY_module::SlotChannelScan
PHY_module::scan_and_prime_slot_channels(const sfn_slot_t ss_curr)
{
    auto& slot_store = slot_message_storage(ss_curr.u32);
    plan_l1_admission(ring_idx_from_slot(PackedSlot{ss_curr.u32}), slot_store);

    // -----------------------------------------------------------------------
    // DL channel mask scan — counts come from the store-time sidecar
    // (populated in store_message); no payload walk / nPDUsOfEachType[] read.
    // -----------------------------------------------------------------------
    uint32_t active_dl_ch_mask = 0;
    bool has_pdcch_dl = false;

    for(uint16_t i = 0;
        i < slot_store.dl_tti_count() && active_dl_ch_mask != CH_DL_TTI_ALL;
        ++i)
    {
        const NvDlTtiPduCounts counts = slot_store.dl_tti_pdu_counts(i);
        if(counts.by_type[DL_TTI_NPDUS_IDX_PDCCH] > 0)
        {
            active_dl_ch_mask |= CH_PDCCH;
            has_pdcch_dl = true;
        }
        if(counts.by_type[DL_TTI_NPDUS_IDX_PDSCH] > 0)
        {
            active_dl_ch_mask |= CH_PDSCH;
        }
        if(counts.by_type[DL_TTI_NPDUS_IDX_CSI_RS] > 0)
        {
            active_dl_ch_mask |= CH_CSIRS;
        }
        if(counts.by_type[DL_TTI_NPDUS_IDX_SSB] > 0)
        {
            active_dl_ch_mask |= CH_SSB;
        }
    }

    // DlDCIs consistency check -- kept out of the mask scan above, which
    // early-exits once all channel types are seen and would skip later cells.
    // Index 4 (DlDCIs) is an aggregate DCI count across PDCCH PDUs, not a PDU
    // type: non-zero with a PDCCH PDU present is normal (DCIs are parsed per-PDU
    // via num_dl_dci). Warn only on DlDCIs with no PDCCH PDU to carry them --
    // malformed FAPI. No-op on 10.02 (the sidecar never sets index 4).
    for(uint16_t i = 0; i < slot_store.dl_tti_count(); ++i)
    {
        const NvDlTtiPduCounts counts = slot_store.dl_tti_pdu_counts(i);
        if(counts.by_type[DL_TTI_NPDUS_IDX_DlDCIs] != 0 &&
           counts.by_type[DL_TTI_NPDUS_IDX_PDCCH] == 0)
        {
            NVLOGW_FMT(TAG,
                       "enqueue_channel_tasks: DlDCIs={} without a PDCCH PDU; "
                       "slot=0x{:08X}",
                       counts.by_type[DL_TTI_NPDUS_IDX_DlDCIs],
                       ss_curr.u32);
        }
    }

    // UL_DCI.req presence alone requires a PDCCH task (carries DL-DCI payloads).
    // No #ifdef: this TU is compiled only under ENABLE_FAPI_STORE_REPLAY (CMake-gated).
    const bool has_ul_dci = slot_store.ul_dci_count() > 0;
    if(has_ul_dci)
    {
        // PDCCH carries uplink grants on the downlink, so a UL_DCI needs a PDCCH
        // task. Registration itself is done once, as PDCCH_DL, by
        // prime_slot_command_channel_params — which already tests has_ul_dci and
        // already allocates the shared storage.
        active_dl_ch_mask |= CH_PDCCH;
    }

    bool has_dl_bfw = slot_store.dl_bfw_count() > 0;

    // -----------------------------------------------------------------------
    // UL channel mask scan — PUCCH task is enqueued if either F01 or F234
    // PDUs are present; both format groups are handled by process_aggr_pucch_channel.
    // Counts come from the store-time sidecar (same as the DL scan above).
    // UL_TTI_NPDUS_IDX_MsgA_PUSCH is always 0 by contract; not considered here.
    // SRS registration also follows the per-message RU and compiled SRS feature policy.
    // -----------------------------------------------------------------------
    const bool srs_enabled = detail::query_l1_srs_enabled();
    UlChMaskScan ul_fold{};
    const auto* ul_tti_messages = slot_store.ul_tti_messages();
    for (uint16_t i = 0; i < slot_store.ul_tti_count(); ++i)
    {
        const auto counts = slot_store.ul_tti_pdu_counts(i);
        if (!srs_enabled || counts.srs() == 0u)
        {
            accumulate_ul_ch_mask(
                ul_fold, counts, SrsEnabled{srs_enabled}, SingleSection{false});
            continue;
        }

        // Use the compile-time SRS policy fallback if RU configuration is unavailable.
#ifndef SCF_FAPI_10_04_SRS
        ru_type ru = SINGLE_SECT_MODE;
#else
        ru_type ru = OTHER_MODE;
#endif
        try
        {
            ru = PHYDriverProxy::getInstance().getMPlaneConfig(ul_tti_messages[i].cell_id).ru;
        }
        catch (const std::exception& ex)
        {
            NVLOGW_FMT(TAG,
                       "scan_and_prime_slot_channels: getMPlaneConfig(cell_id={}) failed ({}); "
#ifndef SCF_FAPI_10_04_SRS
                       "SCF_FAPI_10_04_SRS is disabled; bypassing SRS",
#else
                       "SCF_FAPI_10_04_SRS is enabled; retaining SRS",
#endif
                       ul_tti_messages[i].cell_id, ex.what());
        }
        accumulate_ul_ch_mask(
            ul_fold, counts, SrsEnabled{srs_enabled}, SingleSection{ru == SINGLE_SECT_MODE});
    }
    uint32_t active_ul_ch_mask = ul_fold.mask;
    if (ul_fold.disabled_srs_present)
    {
        NVLOGI_FMT(TAG,
                   "scan_and_prime_slot_channels: slot=0x{:08X} received SRS while enable_srs=false - "
                   "not registering the channel",
                   ss_curr.u32);
    }

    bool has_ul_bfw = slot_store.ul_bfw_count() > 0;
    if(has_dl_bfw && has_ul_bfw)
    {
        NVLOGW_FMT(TAG,
                   "enqueue_channel_tasks: DL_BFW and UL_BFW are both present in slot=0x{:08X}; "
                   "skipping BFW parallel aggregation for this slot",
                   ss_curr.u32);
        has_dl_bfw = false;
        has_ul_bfw = false;
    }

    // Prime all active channel entries on the message thread before any worker
    // reads cell_groups. Grouping the channel_idx writes here (after both scan
    // loops) instead of inline inside the loops means all writes hit the same
    // cell_group_command object consecutively — one cache-coherent pass.
    prime_slot_command_channel_params<CH_PDSCH, CH_CSIRS, CH_SSB,
                                      CH_UL_PUSCH, CH_UL_PRACH, CH_UL_PUCCH, CH_UL_SRS>(
        slot_command_array[current_slot_cmd_index].cell_groups,
        active_dl_ch_mask,
        active_ul_ch_mask,
        has_pdcch_dl,
        has_ul_dci);

    // Re-derive channel masks from slot_command.channel_idx so that task counts and
    // slot_type reflect what was actually registered, not raw FAPI PDU counts.
    {
        const auto& ch_idx = slot_command_array[current_slot_cmd_index].cell_groups.channel_idx;
        constexpr auto NONE = slot_command_api::channel_type::NONE;

        active_dl_ch_mask = 0;
        if(ch_idx[slot_command_api::PDCCH_DL] != NONE) { active_dl_ch_mask |= CH_PDCCH; }
        if(ch_idx[slot_command_api::PDSCH]  != NONE) { active_dl_ch_mask |= CH_PDSCH; }
        if(ch_idx[slot_command_api::CSI_RS] != NONE) { active_dl_ch_mask |= CH_CSIRS; }
        if(ch_idx[slot_command_api::PBCH]   != NONE) { active_dl_ch_mask |= CH_SSB; }

        active_ul_ch_mask = 0;
        if(ch_idx[slot_command_api::PUSCH] != NONE) { active_ul_ch_mask |= CH_UL_PUSCH; }
        if(ch_idx[slot_command_api::PRACH] != NONE) { active_ul_ch_mask |= CH_UL_PRACH; }
        if(ch_idx[slot_command_api::PUCCH] != NONE) { active_ul_ch_mask |= CH_UL_PUCCH; }
        if(ch_idx[slot_command_api::SRS]   != NONE) { active_ul_ch_mask |= CH_UL_SRS; }
    }

    // Derive slot_type from the already-computed channel masks rather than the
    // Path-A-only is_dl_slot_ / is_ul_slot_ / is_csirs_slot_ flags (which are
    // never set in the store-and-replay path). CSI-RS is a downlink channel, so
    // any DL channel (CSI-RS included) or DL BFW makes this a DL slot — mirroring
    // legacy, which set is_dl_slot on every DL_TTI and is_csirs_slot as a separate
    // supplementary marker. The CSIRS bit is set in addition to DL, not instead of
    // it: slot_type_from_mask() classifies on DL/UL, so excluding CSI-RS from the
    // DL bit would misclassify CSI-RS-only slots as SLOT_NONE and drop the work.
    const nv::SlotTypeMask slot_type =
        static_cast<nv::SlotTypeMask>(
            (((active_dl_ch_mask != 0) || has_dl_bfw) ? to_underlying(nv::SlotTypeMask::DL) : 0u) |
            (((active_ul_ch_mask != 0) || has_ul_bfw) ? to_underlying(nv::SlotTypeMask::UL) : 0u) |
            (((active_dl_ch_mask & CH_CSIRS) != 0) ? to_underlying(nv::SlotTypeMask::CSIRS) : 0u));

    return SlotChannelScan{
        .active_dl_ch_mask = active_dl_ch_mask,
        .active_ul_ch_mask = active_ul_ch_mask,
        .has_dl_bfw        = has_dl_bfw,
        .has_ul_bfw        = has_ul_bfw,
        .slot_type         = slot_type};
}

void PHY_module::plan_l1_admission(const RingIdx ring_idx, const FapiSlotMessageStorage& slot_store) noexcept
{
    auto& admission = l1_admission_[ring_idx.get()];
    admission.begin_slot(nv::TxNotificationHelper::getEnableTxNotification());
    if (!admission.enabled())
    {
        return;
    }

    const phy_mac_msg_desc* const dl_tti = slot_store.dl_tti_messages();
    for (uint16_t i = 0; i < slot_store.dl_tti_count(); ++i)
    {
        admission.add_dl_tti(i, nv::PhyCellId{dl_tti[i].cell_id}, slot_store.dl_tti_pdu_counts(i));
    }

    // UL_DCI PDCCH draws on each cell's CORESET budget after DL_TTI. A message
    // too short to hold its header gets no quota.
    constexpr std::size_t MIN_UL_DCI_MSG_LEN = sizeof(scf_fapi_header_t) + sizeof(scf_fapi_ul_dci_t);
    const phy_mac_msg_desc* const ul_dci = slot_store.ul_dci_messages();
    for (uint16_t i = 0; i < slot_store.ul_dci_count(); ++i)
    {
        const phy_mac_msg_desc& msg = ul_dci[i];
        if (msg.msg_buf == nullptr || std::cmp_less(msg.msg_len, MIN_UL_DCI_MSG_LEN))
        {
            continue;
        }
        const auto* const req = aerial::casts::assume_cast<const scf_fapi_ul_dci_t>(
            static_cast<const uint8_t*>(msg.msg_buf) + sizeof(scf_fapi_header_t));
        admission.add_ul_dci(i, nv::PhyCellId{msg.cell_id}, req->num_pdus);
    }

    // A cell's PRACH capacity is its configured FD occasions; 0 for a cell
    // without a PHY instance.
    const auto prach_occasions = [this](const int32_t cell_id) noexcept -> uint16_t {
        if (cell_id < 0 || std::cmp_greater_equal(cell_id, phy_refs_.size()))
        {
            return 0U;
        }
        const auto& phy =
            static_cast<const scf_5g_fapi::phy&>(phy_refs_[static_cast<std::size_t>(cell_id)].get());
        return phy.get_phy_config().prach_config_.num_prach_fd_occasions;
    };
    const phy_mac_msg_desc* const ul_tti = slot_store.ul_tti_messages();
    for (uint16_t i = 0; i < slot_store.ul_tti_count(); ++i)
    {
        const int32_t cell_id = ul_tti[i].cell_id;
        admission.add_ul_tti(i, nv::PhyCellId{cell_id}, slot_store.ul_tti_pdu_counts(i),
                             prach_occasions(cell_id));
    }
}

/**
 * @brief Finish an L2SA slot on the message thread.
 *
 * Called only when driver_ == nullptr and test_type == kTestTypeL2AdapterStandalone.
 * Parses every active channel into the captured slot command, publishes that command
 * into SimulatePhyDriver, releases stored FAPI, and stores tasks_in_flight as 0.
 *
 * @param[in] ss_curr Packed SFN/slot of the slot that just reached EOM.
 * @thread_safety Must be called from the PHY_module message-processing thread only.
 */
void PHY_module::complete_standalone_slot(const sfn_slot_t ss_curr)
{
    struct DlProcessStep final
    {
        uint32_t        bit;
        dl_channel_fn_t fn;
    };
    struct UlProcessStep final
    {
        uint32_t        bit;
        ul_channel_fn_t fn;
    };
    static constexpr DlProcessStep kDlSteps[] = {
        {.bit = CH_PDSCH, .fn = DL_DISPATCH_TABLE.process_pdsch},
        {.bit = CH_CSIRS, .fn = DL_DISPATCH_TABLE.process_csirs},
        {.bit = CH_PDCCH, .fn = DL_DISPATCH_TABLE.process_pdcch},
        {.bit = CH_SSB,   .fn = DL_DISPATCH_TABLE.process_ssb},
    };
    static constexpr UlProcessStep kUlSteps[] = {
        {.bit = CH_UL_PUSCH, .fn = UL_DISPATCH_TABLE.process_pusch},
        {.bit = CH_UL_PRACH, .fn = UL_DISPATCH_TABLE.process_prach},
        {.bit = CH_UL_PUCCH, .fn = UL_DISPATCH_TABLE.process_pucch},
        {.bit = CH_UL_SRS,   .fn = UL_DISPATCH_TABLE.process_srs},
    };

    const SlotChannelScan scan     = scan_and_prime_slot_channels(ss_curr);
    const RingIdx         ring_idx = ring_idx_from_slot(PackedSlot{ss_curr.u32});
    const uint32_t        slot_cmd_idx = current_slot_cmd_index;
    update_slot_cmds_indexes();

    const auto slot_info = slot_type_from_mask(scan.slot_type, ss_curr.u16.sfn, ss_curr.u16.slot);
    auto& slot_cmd_entry = slot_command_array[slot_cmd_idx];
    slot_cmd_entry.cell_groups.slot = slot_info;
    for (auto& cell : slot_cmd_entry.cells)
    {
        cell.slot = slot_info;
    }

    // publish_slot_command reads snap.ss, current_tick, l1_slot_ind_tick, and
    // slot_interval from this snapshot. Ingest does not write those fields.
    stash_slot_telemetry_for_worker_publish(ring_idx, ss_curr, slot_cmd_idx);

    task_pool_.dl_aggr_task_args[ring_idx.get()] = {
        .packed_slot  = PackedSlot{ss_curr.u32},
        .ring_idx     = ring_idx,
        .slot_cmd_idx = nv::SlotCommandIdx{slot_cmd_idx}};
    const UlAggrTaskArg ul_arg{
        .packed_slot  = PackedSlot{ss_curr.u32},
        .ring_idx     = ring_idx,
        .slot_cmd_idx = nv::SlotCommandIdx{slot_cmd_idx}};

    const TaskInstrumentationContext ti_ctx(
        TracingMode::FULL_TRACING,
        static_cast<uint64_t>(ss_curr.u32),
        ss_curr.u16.sfn,
        ss_curr.u16.slot,
        nullptr);
    // Five standalone markers plus the two PDSCH ti.add calls. formatSubtask drops past this cap.
    static constexpr int kStandaloneTiMaxSubtasks = 8;
    TaskInstrumentation ti(ti_ctx, "L2A standalone", kStandaloneTiMaxSubtasks);
    ti.add("Slot Stamp");

    if ((scan.active_dl_ch_mask != 0U) || scan.has_dl_bfw)
    {
        const DlAggrTaskArg& dl_arg = task_pool_.dl_aggr_task_args[ring_idx.get()];
        ti.add("DL Parse");
        for (const DlProcessStep& step : kDlSteps)
        {
            if ((scan.active_dl_ch_mask & step.bit) != 0U)
            {
                step.fn(this, dl_arg, ti);
            }
        }
        if (scan.has_dl_bfw)
        {
            DL_DISPATCH_TABLE.process_dlbfw(this, dl_arg, ti);
        }
    }

    ti.add("UL Parse");
    for (const UlProcessStep& step : kUlSteps)
    {
        if ((scan.active_ul_ch_mask & step.bit) != 0U)
        {
            step.fn(this, ul_arg);
        }
    }
    if (scan.has_ul_bfw)
    {
        UL_DISPATCH_TABLE.process_ulbfw(this, ul_arg);
    }

    ti.add("Publish");
    on_slot_channels_parsed(ring_idx);
    ti.add("Release");
    release_stored_slot_messages(ss_curr.u32);
    // RELEASE: pairs with the acquire load in handle_slot_response_eom()
    // and run_slot_boundary_reset(), which call reset_for_slot() only when
    // tasks_in_flight == 0. reset_for_slot() then rearms the sentinel.
    task_pool_.tasks_in_flight[ring_idx.get()].store(0, std::memory_order_release);

    reset_group_command();
    for (uint32_t i = 0; i < static_cast<uint32_t>(phy_refs_.size()); ++i)
    {
        reset_cell_sub_command(i);
    }
}

/**
 * @brief Called by every C-plane batch task and EOM channel-aggr task on completion.
 *
 * Atomically decrements @c task_pool_.tasks_in_flight[ring_idx]. When the counter
 * reaches zero every task (channel-aggr + C-plane) is done, so @c finalize_slot_cleanup
 * releases stored FAPI messages. The U-plane command was already published by
 * @c publish_slot_command when the channel-only counter drained (independent of C-plane);
 * publish applied the direct C-plane skip mask, so the C-plane already published by the
 * batch tasks was not re-enqueued. The driver may still consume aggr_slot_info pointers into
 * that command buffer; the per-slot buffer reset happens when the ring advances to the next
 * slot command. If every task drained before the
 * sentinel was dropped, the msg thread already published inline in
 * enqueue_channel_tasks and this callback does not fire for that slot.
 *
 * Must be called exactly once per task, from the task's work function, after the
 * task has finished writing to shared structures.
 *
 * @param ring_idx  Index into @c task_pool_.tasks_in_flight (slot % SLOT_STORAGE_DEPTH).
 * @param packed_slot  Packed SFN/slot — passed to release helpers for logging.
 */
void PHY_module::on_slot_channel_task_complete(RingIdx ring_idx, PackedSlot packed_slot)
{
    // C-plane batch completion path: decrements the all-tasks counter ONLY. It must never
    // touch channel_tasks_in_flight (that would re-fire publish). Reaching 0 means every
    // task (channel + C-plane) is done -> finalize_slot_cleanup (release stored FAPI).
    const int32_t remaining =
        task_pool_.tasks_in_flight[ring_idx.get()].fetch_sub(1, std::memory_order_acq_rel) - 1;
    if (remaining < 0) {
        NVLOGF_FMT(TAG, AERIAL_L2ADAPTER_EVENT,
                   "task_framework: tasks_in_flight underflow ring_idx={} slot=0x{:08X} remaining={}"
                   " - double-completion bug; ignoring",
                   ring_idx, packed_slot, remaining);
        return;
    }
    if (remaining == 0)
    {
        NVLOGD_FMT(TAG, "task_framework: all tasks complete (C-plane last) ring_idx={} slot=0x{:08X}",
                   ring_idx, packed_slot);
        finalize_slot_cleanup(ring_idx, packed_slot);
    }
}

void PHY_module::on_slot_channel_aggr_complete(RingIdx ring_idx, PackedSlot packed_slot)
{
    // Channel-aggr completion path: decrement BOTH counters. Channel 0-crossing publishes
    // (independent of C-plane); all-tasks 0-crossing finalizes. all >= channel at all times,
    // so if this task crosses both it publishes then finalizes in order.
    const int32_t ch_remaining =
        task_pool_.channel_tasks_in_flight[ring_idx.get()].fetch_sub(1, std::memory_order_acq_rel) - 1;
    if (ch_remaining < 0) {
        NVLOGF_FMT(TAG, AERIAL_L2ADAPTER_EVENT,
                   "task_framework: channel_tasks_in_flight underflow ring_idx={} slot=0x{:08X} remaining={}"
                   " - double-completion bug; ignoring channel counter",
                   ring_idx, packed_slot, ch_remaining);
    }
    else if (ch_remaining == 0)
    {
        NVLOGD_FMT(TAG, "task_framework: channel tasks complete ring_idx={} slot=0x{:08X}; publishing",
                   ring_idx, packed_slot);
        merge_ul_order_scratch(ring_idx);
        on_slot_channels_parsed(ring_idx);
    }

    // Ordering invariant: this task keeps its +1 on tasks_in_flight until AFTER publish
    // returns, so the counter stays >= 1 for the whole publish call and finalize_slot_cleanup
    // (release_stored_slot_messages) cannot fire on any thread while publish runs. Keep this
    // decrement below on_slot_channels_parsed.
    const int32_t remaining =
        task_pool_.tasks_in_flight[ring_idx.get()].fetch_sub(1, std::memory_order_acq_rel) - 1;
    if (remaining < 0) {
        NVLOGF_FMT(TAG, AERIAL_L2ADAPTER_EVENT,
                   "task_framework: tasks_in_flight underflow ring_idx={} slot=0x{:08X} remaining={}"
                   " - double-completion bug; ignoring",
                   ring_idx, packed_slot, remaining);
        return;
    }
    if (remaining == 0)
    {
        NVLOGD_FMT(TAG, "task_framework: all tasks complete (channel last) ring_idx={} slot=0x{:08X}",
                   ring_idx, packed_slot);
        finalize_slot_cleanup(ring_idx, packed_slot);
    }
}

void PHY_module::finalize_slot_cleanup(RingIdx ring_idx, PackedSlot packed_slot)
{
    // All tasks (channel + C-plane) are done. C-plane was the last reader of the stored FAPI,
    // so releasing storage is now safe. Per-PHY reset_slot(false) belongs here too once
    // implemented (GT-11913); today submit's success path does no reset_slot.
    NVLOGD_FMT(TAG, "task_framework: finalize_slot_cleanup ring_idx={} slot=0x{:08X}", ring_idx, packed_slot);
    const std::lock_guard lock{ring_entry_mutex(packed_slot.get())};
    if(!release_stored_slot_messages_locked(packed_slot.get()))
    {
        // The collision path already released this slot and rebound the entry;
        // its staging now belongs to the new slot.
        return;
    }
    // The PDSCH task, the only reader of the staged TB pointers, has finished:
    // clear staging so the next slot at this ring index starts from zero.
    reset_txdata_h2d_state_for_ring(ring_idx.get());
}

// ---------------------------------------------------------------------------
// UL task framework — accumulate_ulc_for_cell
// ---------------------------------------------------------------------------

/**
 * @brief Accumulate a per-cell UL C-plane entry for EOM batch scheduling.
 *
 * Called from @c process_fapi_messages() on UL_TTI.req arrival, before
 * EOM. Guards duplicates via @c ulc_accumulated_bitmap, stores per-cell
 * data in @c ulc_task_args[ring_idx * MAX_CELLS_PER_SLOT + cell_id], and
 * appends @p cell_id onto @c CplaneBatchAccum in arrival order.
 *
 * EOM planning in @c enqueue_channel_tasks even-splits pending cells
 * into @c min(N, W_ul) UL batches. @c tasks_in_flight is incremented
 * by 1 per batch in @c fire_cplane_batch, not here.
 *
 * @param[in] cell_id Cell index from the UL_TTI.req message.
 * @param[in] ss_curr Packed SFN/slot of the current slot.
 * @thread_safety Must be called from the PHY_module message-processing thread only.
 */
void PHY_module::accumulate_ulc_for_cell(uint32_t cell_id, sfn_slot_t ss_curr)
{
    if(cell_id >= MAX_CELLS_PER_SLOT)
    {
        NVLOGW_FMT(TAG, "accumulate_ulc_for_cell: cell_id={} out of range slot=0x{:08X}", cell_id, ss_curr.u32);
        return;
    }
    if (!has_real_phy_driver())
    {
        NVLOGD_FMT(TAG, "accumulate_ulc_for_cell: cell_id={} slot=0x{:08X} no real PHY driver, skipping C-plane batch",
                   cell_id, ss_curr.u32);
        return;
    }

    const RingIdx ring_idx = ring_idx_from_slot(PackedSlot{ss_curr.u32});
    const uint32_t arg_idx = ring_idx.get() * static_cast<uint32_t>(MAX_CELLS_PER_SLOT) + cell_id;

    // Duplicate-cell guard: skip if this cell's UL_TTI.req was already accumulated
    // for this ring slot (e.g. duplicate FAPI delivery).
    const uint64_t cell_bit = uint64_t{1} << cell_id;
    if(task_pool_.ulc_accumulated_bitmap[ring_idx.get()] & cell_bit)
    {
        NVLOGW_FMT(TAG,
                   "accumulate_ulc_for_cell: cell_id={} slot=0x{:08X} - "
                   "duplicate UL_TTI.req for this ring slot, skipping",
                   cell_id,
                   ss_curr.u32);
        return;
    }
    task_pool_.ulc_accumulated_bitmap[ring_idx.get()] |= cell_bit;
    // Bitmap is set before the early-exit PDU check below, intentionally:
    // a UL_TTI.req with no PDUs for this cell is still a valid delivery.
    // Marking the bit now ensures a duplicate UL_TTI.req for the same ring slot is
    // suppressed even when no batch task is enqueued for this cell.

    auto& slot_store = slot_message_storage(ss_curr.u32);

    // Locate this cell's UL_TTI.req in the ring store.
    phy_mac_msg_desc* ul_tti     = nullptr;
    uint16_t          ul_tti_idx = 0;
    const uint16_t    n_ul       = slot_store.ul_tti_count();
    for(uint16_t i = 0; i < n_ul; ++i)
    {
        if(slot_store.ul_tti_messages()[i].cell_id == static_cast<int>(cell_id))
        {
            ul_tti     = &slot_store.ul_tti_messages()[i];
            ul_tti_idx = i;
            break;
        }
    }

    if(ul_tti == nullptr)
    {
        // UL_TTI.req not yet stored or has no entry for this cell — skip accumulation.
        // Bitmap already set above so a duplicate delivery is still suppressed.
        // This guards against storing {nullptr} in ulc_task_args and firing a batch
        // task that would call build_and_send_ul_cplane(nullptr).
        NVLOGW_FMT(TAG,
                   "accumulate_ulc_for_cell: cell_id={} slot=0x{:08X} ring_idx={} - "
                   "UL_TTI.req not found in ring store; skipping batch accumulation",
                   cell_id,
                   ss_curr.u32,
                   ring_idx);
        task_pool_.ulc_task_args[arg_idx] = {};
        return;
    }

    // Gate on raw FAPI occupancy so that a UL_TTI.req with no PDUs does not
    // fire a degenerate batch. Per-feature filtering, including disabled SRS,
    // occurs in C-plane conversion. Uses the store-time sidecar — no payload walk.
    {
        const auto ulc_pdu_counts = slot_store.ul_tti_pdu_counts(ul_tti_idx);
        if(!ulc_pdu_counts.any_channel())
        {
            NVLOGC_FMT(TAG, "accumulate_ulc_for_cell: cell_id={} slot=0x{:08X} ring_idx={} "
                       "all UL PDU counts zero — skipping C-plane batch accumulation",
                       cell_id, ss_curr.u32, ring_idx);
            task_pool_.ulc_task_args[arg_idx] = {};
            return;
        }
    }

    // Store per-cell data in ring-indexed storage — no cross-slot aliasing possible.
    // Accessed by su_process_ulc_cell inside the batch worker.
    auto& arg = task_pool_.ulc_task_args[arg_idx];
    arg       = {&PHY_instances()[cell_id].get(), ul_tti};

    auto& accum = task_pool_.ulc_batch_accum[ring_idx.get()];
    if (accum.n_pending >= CPLANE_BATCH_CELL_LIMIT)
    {
        NVLOGF_FMT(TAG, AERIAL_L2ADAPTER_EVENT,
                   "accumulate_ulc_for_cell: n_pending={} at limit {} ring_idx={} "
                   "slot=0x{:08X} cell_id={}",
                   accum.n_pending, CPLANE_BATCH_CELL_LIMIT, ring_idx,
                   ss_curr.u32, cell_id);
        return;
    }
    accum.cell_ids[accum.n_pending] = static_cast<uint8_t>(cell_id);
    ++accum.n_pending;

    NVLOGD_FMT(TAG,
               "task_framework: accumulated ULC cell_id={} ring_idx={} slot=0x{:08X} "
               "n_pending={}",
               cell_id, ring_idx, ss_curr.u32,
               accum.n_pending);
}

// ---------------------------------------------------------------------------
// store_slot_message — ring-buffer slot binding for incoming slot messages.
// Moved from nv_phy_module.cpp; only called from process_fapi_messages().

// ---------------------------------------------------------------------------

/**
 * @brief Store a slot-scoped message with per-slot ring tracking.
 *
 * Only current-slot and next-slot (early-arrival cache) messages are accepted.
 * Messages beyond that window are dropped. On ring index collision with a
 * different tracked slot, the old slot is force-released, the entry is rebound,
 * and processing continues with the incoming message. SLOT.indication and
 * SLOT.response are control-only in store-first mode and are not stored as
 * payload. The NVIPC buffer is released
 * on failure/drop via a scope guard, and retained only when payload storage
 * succeeds.
 *
 * @return Stored when retained; DroppedL1NotRunning when L1 is in recovery or
 *         exit; DroppedUncommittedCell when the cell is not in the slot's fixed
 *         committed snapshot; Dropped on any other drop/failure.
 */
[[nodiscard]] StoreSlotOutcome PHY_module::store_slot_message(phy_mac_msg_desc& smsg, sfn_slot_t ss_msg)
{
    auto release_guard = make_scope_exit([this, &smsg]() {
        transport_wrapper().rx_release(smsg);
    });

    // Not running (L1_RECOVERY / L1_EXIT): shed slot payload so in-flight work can drain.
    if(pExitHandler.get_l1_state() != exit_handler::l1_state::L1_RUNNING)
    {
        return StoreSlotOutcome::DroppedL1NotRunning;
    }

    if(smsg.cell_id < 0 || std::cmp_greater_equal(smsg.cell_id, phy_refs_.size())) [[unlikely]]
    {
        NVLOGW_FMT(TAG, "store_slot_message: invalid cell_id={} msg_id=0x{:02X}", smsg.cell_id, smsg.msg_id);
        return StoreSlotOutcome::Dropped;
    }
    const auto cell_id = static_cast<std::size_t>(smsg.cell_id);

    // Accept messages in a 4-slot window [curr-2, curr-1, curr, curr+1]:
    //   lag  = slots ss_msg is BEHIND ss_curr  (0 = current, 1 = one slot old)
    //   lead = slots ss_msg is AHEAD  of ss_curr (0 = current, 1 = one slot early)
    // get_slot_interval() is wrap-aware and already handles SFN 1023->0 rollover.
    //
    // The one-slot backward tolerance (lag <= 1) mirrors the prev_slot acceptance in
    // check_sfn_slot() (scf_5g_fapi_phy.cpp:222-226) used by the non-store-replay path.
    // It is needed because ss_curr advances on the first SLOT.indication received from
    // any cell, so late-arriving payload messages from high-numbered cells (e.g. cell 18)
    // for the previous slot would otherwise be dropped as too_old, preventing EOM and
    // causing ring slot collisions.
    //
    // When ss_msg == ss_curr: lag=0, lead=0 -> condition false -> accepted.
    // drop_reason tie-break (lead==lag, i.e. ~half-hyperframe away, ~500 ms for mu=1):
    //   labels "too_future" — unreachable in practice.
    //
    // Note: a late curr-1 message accepted here after release_stored_slot_messages()
    // has already run for that slot will trigger a fresh ring allocation for curr-1.
    // Ring reuse only aliases at lag >= SLOT_STORAGE_DEPTH. The lag window below is
    // stricter than that: it is an operational tolerance, not a collision bound, so it
    // deliberately does not track the depth.
    const uint32_t sfn_slot_u32 = ss_msg.u32;
    const RingIdx ring_idx_msg = ring_idx_from_slot(PackedSlot{sfn_slot_u32});
    if(ss_curr.u32 != SFN_SLOT_INVALID)
    {
        // Accept window: kAcceptLag slots behind ss_curr through kAcceptLead ahead.
        constexpr uint32_t kAcceptLag  = 2U;
        constexpr uint32_t kAcceptLead = 1U;
        static_assert(kAcceptLag + kAcceptLead + 1U <= SLOT_STORAGE_DEPTH,
                      "accept window must fit in the ring");
        const uint32_t lag  = get_slot_interval(ss_msg, ss_curr);
        const uint32_t lead = get_slot_interval(ss_curr, ss_msg);
        if(lag > kAcceptLag && lead > kAcceptLead)
        {
            const char* drop_reason = (lead <= lag) ? "too_future" : "too_old";
            NVLOGW_FMT(TAG,
                       "store_slot_message: drop out-of-window slot message reason={} cell_id={} msg_id=0x{:02X} sfn={} slot={} curr=0x{:08X} lag={} lead={}",
                       drop_reason,
                       smsg.cell_id,
                       smsg.msg_id,
                       ss_msg.u16.sfn,
                       ss_msg.u16.slot,
                       ss_curr.u32,
                       lag,
                       lead);
            return StoreSlotOutcome::Dropped;
        }

        // A just-started cell commits only at the SLOT.indication after its first produced
        // message, so a slot whose snapshot is already fixed has no DL/UL buffers bound for
        // it and its payload must not reach channel aggregation. The snapshot is fixed once
        // this slot's SLOT.indication has run, i.e. the slot is at or behind the last
        // SLOT.indication. ss_curr alone is not enough: ERROR.ind moves it to N+2 without a
        // SLOT.indication, so those rings still hold an older slot's snapshot. Early payload
        // passes while its snapshot is still provisional. Must precede the ring rebind below.
        // The drop still counts as produced so the cell commits at the next SLOT.indication.
        // An empty snapshot (startup, no cell committed yet) drops nothing.
        const bool snapshot_final =
            lag <= kAcceptLag && last_slot_ind_.u32 != SFN_SLOT_INVALID &&
            get_slot_interval(ss_msg, last_slot_ind_) <= kAcceptLag;
        const uint64_t active_snapshot = task_pool_.active_cell_bitmap_snapshot[ring_idx_msg.get()];
        if(uncommitted_cell_payload_must_drop(snapshot_final, active_snapshot, cell_id))
        {
            NVLOGW_FMT(TAG,
                       "store_slot_message: dropping payload of cell_id={} not committed for slot "
                       "sfn={} slot={} msg_id=0x{:02X} ring_idx={} active_snapshot=0x{:X}",
                       smsg.cell_id, ss_msg.u16.sfn, ss_msg.u16.slot, smsg.msg_id,
                       ring_idx_msg, active_snapshot);
            mark_cell_produced(static_cast<uint16_t>(cell_id));
            return StoreSlotOutcome::DroppedUncommittedCell;
        }
    }

    if(task_pool_.ring_reuse_dropped_slot[ring_idx_msg.get()] == sfn_slot_u32)
    {
        const uint64_t payload_drops = ++task_pool_.ring_reuse_payload_drops[ring_idx_msg.get()];
        NVLOGW_FMT(TAG,
                   "store_slot_message: dropping message for previously dropped ring-reuse slot "
                   "slot=0x{:08X} msg_id=0x{:02X} cell_id={} ring_idx={} payload_drops={} "
                   "consecutive_slot_drops={} total_ring_drops={}",
                   sfn_slot_u32,
                   smsg.msg_id,
                   smsg.cell_id,
                   ring_idx_msg,
                   payload_drops,
                   task_pool_.ring_reuse_consecutive_drops[ring_idx_msg.get()],
                   task_pool_.ring_reuse_total_drops[ring_idx_msg.get()]);
        return StoreSlotOutcome::Dropped;
    }

    // Held through the store so the binding and TX_DATA lane cannot change under
    // the timer thread's retire or a worker's finalize.
    const std::lock_guard entry_lock{ring_entry_mutex(sfn_slot_u32)};
    auto&          slot_store   = slot_message_storage(sfn_slot_u32);
    if(!slot_store.is_current_tracked_slot(sfn_slot_u32))
    {
        if(slot_store.is_released_owner(sfn_slot_u32))
        {
            // The slot was already finalized or dropped; a straggler can no longer be
            // processed, and rebinding for it would clear the TX_DATA it still holds.
            NVLOGW_FMT(TAG,
                       "store_slot_message: late message for already released slot 0x{:08X} "
                       "msg_id=0x{:02X} cell_id={} ring_idx={} - dropping",
                       sfn_slot_u32,
                       smsg.msg_id,
                       smsg.cell_id,
                       ring_idx_msg);
            return StoreSlotOutcome::Dropped;
        }
        if(slot_store.has_slot())
        {
            const uint32_t old_tracked_slot_u32 = slot_store.tracked_slot();
            // old_ring_idx == ring_idx_from_slot(sfn_slot_u32) by construction:
            // both slots hash to the same ring entry, which is why we collided.
            const RingIdx old_ring_idx = ring_idx_from_slot(PackedSlot{old_tracked_slot_u32});
            const int32_t  in_flight =
                task_pool_.tasks_in_flight[old_ring_idx.get()].load(std::memory_order_acquire);

            NVLOGC_FMT(TAG,
                       "store_slot_message: ring slot collision check old=0x{:08X} new=0x{:08X} "
                       "ring_idx={} tasks_in_flight={} is_sentinel={} is_zero={}",
                       old_tracked_slot_u32,
                       sfn_slot_u32,
                       old_ring_idx,
                       in_flight,
                       nv::SlotTaskPool::is_sentinel(in_flight),
                       (in_flight == 0));

            if(in_flight != 0)
            {
                const uint64_t payload_drops = ++task_pool_.ring_reuse_payload_drops[old_ring_idx.get()];
                NVLOGW_FMT(TAG,
                           "store_slot_message: ring slot collision old=0x{:08X} new=0x{:08X} "
                           "msg_id=0x{:02X} ring_idx={} tasks_in_flight={} is_sentinel={} - "
                           "dropping incoming message to avoid UAF payload_drops={} "
                           "consecutive_slot_drops={} total_ring_drops={}",
                           old_tracked_slot_u32,
                           sfn_slot_u32,
                           smsg.msg_id,
                           old_ring_idx,
                           in_flight,
                           nv::SlotTaskPool::is_sentinel(in_flight),
                           payload_drops,
                           task_pool_.ring_reuse_consecutive_drops[old_ring_idx.get()],
                           task_pool_.ring_reuse_total_drops[old_ring_idx.get()]);
                return StoreSlotOutcome::Dropped;
            }

            // tasks_in_flight == 0: old slot fully drained, safe to release and rebind.
            NVLOGW_FMT(TAG,
                       "store_slot_message: ring slot collision old=0x{:08X} new=0x{:08X} "
                       "msg_id=0x{:02X} ring_idx={} - old slot drained, force releasing",
                       old_tracked_slot_u32,
                       sfn_slot_u32,
                       smsg.msg_id,
                       old_ring_idx);
            reset_txdata_h2d_state_for_ring(old_ring_idx.get());
            [[maybe_unused]] const bool released = release_stored_slot_messages_locked(old_tracked_slot_u32);
            assert(released && "collision path releases the slot it found bound");
            task_pool_.ring_reuse_consecutive_drops[old_ring_idx.get()] = 0;
            task_pool_.ring_reuse_dropped_slot[old_ring_idx.get()] = SFN_SLOT_INVALID;
        }
        // The bind below clears every lane, so the previous owner's TX_DATA must be
        // returned first. Hold cannot happen here (an entry is unbound only after its
        // tasks drain, and the bound case returned above), but refuse rather than leak.
        if(retire_tx_data_locked(sfn_slot_u32) == TxDataRetireAction::Hold)
        {
            return StoreSlotOutcome::Dropped;
        }
        //NVLOGD_FMT(TAG,
        //           "trace store_slot_message: bind ring slot old=0x{:08X} new=0x{:08X}",
        //           slot_store.has_slot() ? slot_store.tracked_slot() : 0xFFFFFFFFU,
        //           sfn_slot_u32);
        // Storage rebind + telemetry-snapshot reset in one owner (cannot desync).
        // The enclosing "slot changed" branch plus the collision-safety above
        // (tasks_in_flight eviction) guarantee a state change here, so the outcome
        // is FreshBind or Rebound - never AlreadyBound. Assert it so a future refactor
        // that reaches this site with the same slot bound fails loudly instead of
        // silently skipping the coupled storage + telemetry reset.
        [[maybe_unused]] const auto bind_outcome = bind_ring_slot(sfn_slot_u32);
        assert(bind_outcome != FapiSlotMessageStorage::BindOutcome::AlreadyBound &&
               "store_slot_message rebind must transition state (FreshBind/Rebound)");

        const RingIdx ring_idx_new = ring_idx_from_slot(PackedSlot{sfn_slot_u32});
        task_pool_.fapi_first_arrival_ts[ring_idx_new.get()] =
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::system_clock::now().time_since_epoch());
    }

    if(smsg.msg_id == SCF_FAPI_TX_DATA_REQUEST && !slot_store.accepts_tx_data_for(sfn_slot_u32))
    {
        NVLOGW_FMT(TAG,
                   "store_slot_message: TX_DATA for slot 0x{:08X} arrived after its lane was retired "
                   "cell_id={} ring_idx={} - dropping",
                   sfn_slot_u32,
                   smsg.cell_id,
                   ring_idx_msg);
        return StoreSlotOutcome::Dropped;
    }

    const bool stored = phy_refs_[cell_id].get().on_msg_to_store(smsg, ss_msg.u32);
    if(!stored)
    {
        NVLOGW_FMT(TAG, "store_slot_message: message not stored cell_id={} msg_id=0x{:02X}", smsg.cell_id, smsg.msg_id);
        return StoreSlotOutcome::Dropped;
    }

    // Defer-commit: record that this staged cell has produced a slot message. The cell is
    // committed (enters the EOM expectation) at the NEXT SLOT.IND -- not here -- so established
    // cells never wait on a not-yet-producing cell, and the per-slot snapshot is fixed for the
    // whole slot (a late first-slot message cannot reopen an already-finalized slot). See
    // ActiveCellMask: committed = staged & produced.
    mark_cell_produced(static_cast<uint16_t>(cell_id));

    release_guard.release();
    return StoreSlotOutcome::Stored;
}

// ---------------------------------------------------------------------------
// release_stored_slot_messages — return ring-slot IPC buffers to transport.

// ---------------------------------------------------------------------------

void PHY_module::release_stored_slot_messages(uint32_t slot_u32)
{
    const std::lock_guard lock{ring_entry_mutex(slot_u32)};
    std::ignore = release_stored_slot_messages_locked(slot_u32);
}

bool PHY_module::release_stored_slot_messages_locked(uint32_t slot_u32)
{
    const RingIdx idx = ring_idx_from_slot(PackedSlot{slot_u32});

    auto& store = slot_message_storage_[idx.get()];
    if(store.has_slot() && !store.is_current_tracked_slot(slot_u32))
    {
        NVLOGD_FMT(TAG,
                   "task_framework: release_stored_slot_messages slot=0x{:08X} ring_idx={} - "
                   "entry already rebound to 0x{:08X}, nothing to release",
                   slot_u32,
                   idx,
                   store.tracked_slot());
        return false;
    }
    NVLOGD_FMT(TAG,
               "task_framework: release_stored_slot_messages slot=0x{:08X} ring_idx={} "
               "dl_tti={} ul_tti={} ul_dci={} tx_data_kept={} dl_bfw={} ul_bfw={}",
               slot_u32,
               idx,
               store.dl_tti_count(),
               store.ul_tti_count(),
               store.ul_dci_count(),
               store.tx_data_count(),
               store.dl_bfw_count(),
               store.ul_bfw_count());

    using MT = FapiSlotMessageStorage::MsgType;
    auto& tw = transport_wrapper();
    store.release_lane(MT::DL_TTI, tw);
    store.release_lane(MT::UL_TTI, tw);
    store.release_lane(MT::UL_DCI, tw);
    store.release_lane(MT::DL_BFW, tw);
    store.release_lane(MT::UL_BFW, tw);
    // TX_DATA stays: retire_tx_data_locked() returns it when the entry is reused.
    store.unbind();
    return true;
}

// ---------------------------------------------------------------------------
// submit_slot_command / submit_slot_command_empty — slot command dispatch.

// ---------------------------------------------------------------------------

// Thin wrapper around nv::stamp_ring_telemetry.
void PHY_module::stamp_ring_telemetry_on_ingest(sfn_slot_t ss_msg,
                                                int32_t    msg_id,
                                                bool       has_csirs)
{
    const auto now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                         std::chrono::system_clock::now().time_since_epoch());
    nv::stamp_ring_telemetry(slot_telemetry_[ring_idx_from_slot(PackedSlot{ss_msg.u32}).get()],
                             now, msg_id, has_csirs);
}

FapiSlotMessageStorage::BindOutcome PHY_module::bind_ring_slot(uint32_t slot_u32)
{
    // Single owner of the coupled ring-slot rebind: the storage binding and the
    // per-ring telemetry snapshot transition together so they cannot desync. The
    // snapshot is cleared on any bind that changes state (FreshBind/Rebound),
    // mirroring the storage's own clear-on-(re)bind in bind_to_slot().
    const auto outcome = slot_message_storage(slot_u32).bind_to_slot(slot_u32);
    if (outcome != FapiSlotMessageStorage::BindOutcome::AlreadyBound)
    {
        slot_telemetry_[ring_idx_from_slot(PackedSlot{slot_u32}).get()] = nv::SlotTelemetrySnapshot{};
    }
    return outcome;
}

/**
 * @brief Stash EOM-derived per-slot fields into @c slot_telemetry_[ring_idx].
 *
 * Ingestion-time fields are populated by @c stamp_ring_telemetry_on_ingest
 * and the SLOT.RESP per-ring stamp, so they are not touched here.
 */
void PHY_module::stash_slot_telemetry_for_worker_publish(RingIdx    ring_idx,
                                                         sfn_slot_t ss_curr,
                                                         uint32_t   slot_cmd_idx)
{
    // Locking: tick_lock only synchronises current_tick_ <-> ss_tick. The
    // per-slot-mod-10 arrays (current_tick_list_, l1_slot_ind_tick_) are
    // written by the tick thread without holding tick_lock, so reading them
    // here lock-free matches process_phy_commands(). Only get_fapi_latency()
    // touches state mutated under tick_lock, hence the narrow critical
    // section below. Msg-thread only — a future move off this thread must
    // reconsider visibility of the singleton scalars read below.
    auto& snap = slot_telemetry_[ring_idx.get()];
    snap.ss               = ss_curr;
    snap.l1_slot_ind_tick = l1_slot_ind_tick_[ss_curr.u16.slot % 10];
    snap.current_tick     = current_tick_list_[ss_curr.u16.slot % 10];
    snap.l2a_end_tick     = std::chrono::nanoseconds{};
    // Ingestion-time fields populated by stamp_ring_telemetry_on_ingest + SLOT.RESP.

    // tick_original mirrors process_phy_commands (nv_phy_module.cpp:1188): use
    // the singleton current_tick_ under tick_lock, NOT snap.current_tick (the
    // per-slot current_tick_list_[slot%10] entry). The two normally agree, but
    // diverge if the tick thread has advanced past the slot being processed —
    // in which case current_tick_ holds the next slot's tick while the list
    // entry still holds this slot's. process_phy_commands uses the singleton
    // for tick_original and the per-slot list for the downstream
    // L2A.PROCESSING_TIMES timestamps; we keep that exact split.
    std::chrono::nanoseconds curr_tick{};
    {
        const std::lock_guard lock(tick_lock);
        snap.slot_interval = get_fapi_latency(ss_curr);
        curr_tick          = current_tick_;
    }

    // mu_highest_ is set once at config init and never mutated thereafter,
    // so it is read lock-free.
    assert(slot_cmd_idx < slot_command_array.size());
    auto& slot_cmd = slot_command_array[slot_cmd_idx];
    slot_cmd.tick_original =
        curr_tick - std::chrono::nanoseconds(
                        static_cast<int64_t>(snap.slot_interval * mu_to_ns(tick_updater_.mu_highest_)));
}

/**
 * @brief Submit the completed slot command (DL + UL) to the PHY driver.
 *
 * Called at last-task drain (from @c on_slot_channel_task_complete, or inline in
 * @c enqueue_channel_tasks when all tasks drained before the sentinel-drop). Uses the
 * slot command index captured at EOM in @c task_pool_.dl_aggr_task_args[ring_idx].slot_cmd_idx
 * rather than @c current_slot_cmd_index, which has already been advanced by the time this runs.
 *
 * fapi-to-cplane-direct is mandatory, so @c l1_enqueue_phy_work() is always called with
 * the direct skip mask (SKIP_DL_FHCB | SKIP_DL_CPLANE | SKIP_UL_CPLANE |
 * SKIP_DL_GPU_COMM_PREPARE): the DL/UL C-plane was already published by the batch tasks,
 * so this enqueues only U-plane work. Handles the empty-slot (channel_array_size == 0) case.
 *
 * @param ring_idx  Ring slot index used to look up slot_cmd_idx and slot_u32.
 */
void PHY_module::publish_slot_command(RingIdx ring_idx)
{
    const auto& ctx = task_pool_.dl_aggr_task_args[ring_idx.get()];
    assert(ctx.slot_cmd_idx.get() < slot_command_array.size());
    auto& slot_cmd  = slot_command_array[ctx.slot_cmd_idx.get()];
    auto& group_cmd = slot_cmd.cell_groups;

    // Per-slot telemetry: read from the EOM-time snapshot populated by the
    // msg thread inside enqueue_channel_tasks. tick_original was already
    // stamped there, so this path no longer needs tick_lock.
    // Telemetry is computed/emitted up-front so the channel_array_size == 0
    // skip path still produces one slot_latency + one L2A.PROCESSING_TIMES
    // line per publish_slot_command invocation (stub-era channel-aggr tasks
    // are no-ops and leave channel_array_size at 0, but the L2A latency for
    // the slot is still meaningful and worth reporting).
    //
    // Value-copy slot_telemetry_[ring_idx] for body-local consistency. The msg-thread
    // writers of this element (EOM stash + rebind reset in store_slot_message) cannot
    // race this read: the completing task holds its +1 on tasks_in_flight[ring_idx]
    // until AFTER publish_slot_command returns (the ordering invariant in
    // on_slot_channel_aggr_complete and the inline-drained path), and store_slot_message
    // only rebinds/resets a ring whose tasks_in_flight == 0 - it drops the incoming
    // message otherwise. So no rebind can fire while this worker reads the snapshot.
    nv::SlotTelemetrySnapshot snap   = slot_telemetry_[ring_idx.get()];
    const std::size_t cells_size = slot_cmd.cells.size();
    const uint64_t    mu_ns      = mu_to_ns(tick_updater_.mu_highest_);

    const auto l2a_end = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch());
    snap.l2a_end_tick = l2a_end;
    int64_t latency =
        (l2a_end - snap.current_tick).count() + static_cast<int64_t>(snap.slot_interval * mu_ns);
    {
        // stat_log_add() does unlocked RMW on min/max/sum/carry/counter
        // (cuPHY/nvlog/src/stat_log.c:252). Multiple cuphydriver workers
        // can land here concurrently for different ring slots, so the
        // mutex is required even though contention is rare.
        const std::lock_guard lock(slot_latency_mu_);
        slot_latency->add(slot_latency, latency);
    }

    // Tick-advance / per-slot duration components shared by the skipped and
    // full branches. SFN/slot are taken from snap.ss (populated by the msg
    // thread at EOM in enqueue_channel_tasks), which is identical to
    // slot_cmd.cell_groups.slot.slot_3gpp.* once written by the same code
    // path but is valid even when channel_array_size == 0.
    const std::chrono::nanoseconds current_t0_timestamp(
        sfn_to_tai(snap.ss.u16.sfn, snap.ss.u16.slot,
                   snap.current_tick.count() + AppConfig::getInstance().getTaiOffset(),
                   gps_alpha_, gps_beta_, tick_updater_.mu_highest_)
        - AppConfig::getInstance().getTaiOffset());
    const auto tick_advance      = current_t0_timestamp - snap.current_tick;
    const auto l1_slot_ind_delay = snap.l1_slot_ind_tick   - snap.current_tick;
    const auto l2_estimate       = snap.last_fapi_msg_tick - snap.l1_slot_ind_tick;
    const auto fapi_proc_dur     = snap.l2a_end_tick       - snap.l2a_start_tick;

    // A PUSCH channel left with no UE (every PUSCH PDU rejected by L1-limit
    // admission, or a failed parse) must not reach PhyPuschAggr;
    // l1_enqueue_phy_work walks channels[]. Channel tasks read the channel
    // registry concurrently, so it is changed only here, after every channel
    // task of the slot has finished.
    if (group_cmd.pusch != nullptr && group_cmd.pusch->cell_grp_info.nUes == 0u
        && group_cmd.unregister_if(slot_command_api::channel_type::PUSCH))
    {
        NVLOGD_FMT(TAG, "publish_slot_command: slot=0x{:08X} no PUSCH UE; PUSCH channel unregistered",
                   ctx.packed_slot.get());
    }

    // Likewise a PDCCH group that ended the slot with no CORESET (every PDCCH PDU
    // rejected by L1-limit admission, or a PDU that failed to parse after the group
    // was registered) must not reach PhyPdcchAggr, which cuPHY rejects for zero
    // CORESETs. The legacy path registers PDCCH only together with the CORESET of an
    // accepted PDU. DL_TTI and UL_DCI PDUs share one pdcch_group_params, so both
    // registrations go.
    bool pdcch_group_unregistered = false;
    if (group_cmd.pdcch != nullptr && group_cmd.pdcch->csets_group.nCoresets == 0u)
    {
        const bool dl_removed = group_cmd.unregister_if(slot_command_api::channel_type::PDCCH_DL);
        const bool ul_removed = group_cmd.unregister_if(slot_command_api::channel_type::PDCCH_UL);
        if (dl_removed || ul_removed)
        {
            // The group keeps had_ul_dci until the enqueue: the driver copies it onto the slot
            // map straight from the group, as the channel is no longer registered, so that a
            // slot still publishing PDSCH or SSB reports its errors against UL_DCI.request when
            // it carried one. Slot reset clears only registered channels, so the group is
            // cleared right after the enqueue (or the skip below), not left for the next slot.
            pdcch_group_unregistered = true;
            NVLOGD_FMT(TAG, "publish_slot_command: slot=0x{:08X} no PDCCH CORESET; PDCCH channel unregistered",
                       ctx.packed_slot.get());
        }
    }
    const auto clear_unregistered_pdcch_group = [&group_cmd, pdcch_group_unregistered]() noexcept {
        if (pdcch_group_unregistered)
        {
            group_cmd.pdcch->reset();
        }
    };

    // Early C-plane slot maps of the slot, from the C-plane batch args. The full path hands
    // them to l1_enqueue_phy_work; the skip path below releases them itself.
    void* slot_map_dl = nullptr;
    void* slot_map_ul = nullptr;
    for (uint32_t cid = 0; cid < total_cell_num; ++cid)
    {
        const uint64_t cell_bit = uint64_t{1} << cid;
        const auto idx = ring_idx.get() * MAX_CELLS_PER_SLOT + cid;
        if (slot_map_dl == nullptr && (task_pool_.dlc_accumulated_bitmap[ring_idx.get()] & cell_bit) != 0)
        {
            slot_map_dl = task_pool_.dlc_task_args[idx].slot_map_dl;
        }
        if (slot_map_ul == nullptr && (task_pool_.ulc_accumulated_bitmap[ring_idx.get()] & cell_bit) != 0)
        {
            slot_map_ul = task_pool_.ulc_task_args[idx].slot_map_ul;
        }
        if (slot_map_dl != nullptr && slot_map_ul != nullptr)
        {
            break;
        }
    }

    if (group_cmd.channel_array_size == 0)
    {
        // No channels built — skip driver enqueue, but still emit
        // slot_latency + L2A.PROCESSING_TIMES with cells=cmd_size=0,
        // L1 Enqueue Dur=0, and skipped=1 so the per-slot worker telemetry
        // remains 1:1 with publish_slot_command invocations. This is the
        // common path during the current stub era of
        // process_aggr_{pdsch,pusch,...}_channel(); once channel-aggr
        // workers populate cell_groups.channel_array, this branch becomes
        // rare. Reporting cells=0 (instead of slot_cmd.cells.size()) avoids
        // making a no-channel skip look like a full-cell command in the log.
        const std::size_t skipped_cells = 0;
        NVLOGI_FMT(TAG, "SFN {}.{} {} cells={} cmd_size={} slot_latency={} skipped=1",
                   snap.ss.u16.sfn, snap.ss.u16.slot, __func__,
                   skipped_cells, skipped_cells, latency);

        NVLOGI_FMT(TAG_PROCESSING_TIMES,
            "SFN {}.{} {}: cells={} cmd_size={} Tick Advance={}ns L1 Slot Ind Delay={}ns L2 Estimate={}ns FAPI Proc Dur={}ns L1 Enqueue Dur={}ns l1_slot_ind_tick={} l2a_start_time={} l2a_end_time={} last_fapi_msg_tick={} l1_enqueue_complete_time={} UL={} DL={} CSIRS={} skipped=1",
            snap.ss.u16.sfn, snap.ss.u16.slot, __func__,
            skipped_cells, skipped_cells,
            tick_advance.count(),
            l1_slot_ind_delay.count(),
            l2_estimate.count(),
            fapi_proc_dur.count(),
            int64_t{0},                              // L1 Enqueue Dur — nothing enqueued
            snap.l1_slot_ind_tick.count(), snap.l2a_start_tick.count(), snap.l2a_end_tick.count(),
            snap.last_fapi_msg_tick.count(), snap.l2a_end_tick.count(),
            snap.is_ul_slot ? 1 : 0, snap.is_dl_slot ? 1 : 0, snap.is_csirs_slot ? 1 : 0);

        NVLOGD_FMT(TAG,
                   "task_framework: publish_slot_command skipped (channel_array_size=0) "
                   "slot=0x{:08X} ring_idx={} slot_cmd_idx={} (stub-era channel-aggr no-op)",
                   ctx.packed_slot.get(), ctx.ring_idx.get(), ctx.slot_cmd_idx.get());
        // No channel task runs for this slot, so nothing else releases the early C-plane
        // maps leased for it: hand them back here, as l1_enqueue_phy_work's error path does.
        PHYDriverProxy::getInstance().l1_release_unused_early_slot_maps(slot_map_dl, slot_map_ul);
        clear_unregistered_pdcch_group();
        for (auto& phy : phy_refs_)
        {
            phy.get().reset_slot(false /*partial_cmd*/);
        }
        return;
    }
    // Full publish path: emit the slot_latency INFO line with real cell counts.
    NVLOGI_FMT(TAG, "SFN {}.{} {} cells={} cmd_size={} slot_latency={}",
               snap.ss.u16.sfn, snap.ss.u16.slot, __func__,
               cells_size, cells_size, latency);

    // Bracket l1_enqueue_phy_work with start/end timestamps so the
    // l1_enqueue_phy_work and L2A.PROCESSING_TIMES diagnostic lines below
    // can report the same fields as process_phy_commands.
    const auto start_process_command_time =
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch());

    // Re-anchor l2a_end_tick to the enqueue boundary so l1_enqueue_duration and
    // fapi_proc_dur exclude the telemetry-compute overhead above (stat_log add,
    // sfn_to_tai derivations, slot_latency emit), matching process_phy_commands'
    // anchor in nv_phy_module.cpp. The skipped branch above keeps the function-entry
    // stamp - it has no l1_enqueue_phy_work, so the anchor difference does not apply.
    snap.l2a_end_tick = start_process_command_time;
    const auto fapi_proc_dur_enqueue = snap.l2a_end_tick - snap.l2a_start_tick;

    // publish_slot_command handles U-plane work only (see comment at top of function).
    // UL C-plane is delivered by: (a) the batch tasks fired in enqueue_channel_tasks when
    // the framework C-plane service is active, or (b) the legacy emit_ul_cplane task
    // scheduled exclusively by process_phy_commands() when the service is inactive (stub).
    const auto skip = EnqueueSkipMask::SKIP_DL_FHCB
                      | EnqueueSkipMask::SKIP_DL_CPLANE
                      | EnqueueSkipMask::SKIP_UL_CPLANE
                      | EnqueueSkipMask::SKIP_DL_GPU_COMM_PREPARE;
    const int ret = PHYDriverProxy::getInstance().l1_enqueue_phy_work(slot_cmd, skip, slot_map_dl, slot_map_ul);
    clear_unregistered_pdcch_group();

    const auto end_process_command_time =
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch());
    const auto diff = end_process_command_time - start_process_command_time;

    NVLOGI_FMT(TAG,
        "SFN {}.{} {}: l1_enqueue_phy_work after status = {} slot cmd size ={}  phy_refs : size = {} l1_enqueue_phy_work start: {} l1_enqueue_phy_work duration: {} ns UL {} DL {} direct={} skip_mask=0x{:X}",
        snap.ss.u16.sfn, snap.ss.u16.slot, __func__, ret,
        cells_size, phy_refs_.size(),
        start_process_command_time.count(), diff.count(),
        snap.is_ul_slot ? 1 : 0, snap.is_dl_slot ? 1 : 0,
        1, static_cast<uint32_t>(skip));

    // L2A.PROCESSING_TIMES diagnostic — mirrors nv_phy_module.cpp:1234-1254
    // but reads per-slot fields from snap (no cross-thread races).
    // tick_advance / l1_slot_ind_delay / l2_estimate / fapi_proc_dur were
    // computed once above and are reused here so the skipped branch reports
    // the same sfn_to_tai()-derived values as this branch.
    const auto l1_enqueue_duration = end_process_command_time - snap.l2a_end_tick;

    NVLOGI_FMT(TAG_PROCESSING_TIMES,
        "SFN {}.{} {}: cells={} cmd_size={} Tick Advance={}ns L1 Slot Ind Delay={}ns L2 Estimate={}ns FAPI Proc Dur={}ns L1 Enqueue Dur={}ns l1_slot_ind_tick={} l2a_start_time={} l2a_end_time={} last_fapi_msg_tick={} l1_enqueue_complete_time={} UL={} DL={} CSIRS={}",
        snap.ss.u16.sfn, snap.ss.u16.slot, __func__,
        cells_size, cells_size,
        tick_advance.count(),
        l1_slot_ind_delay.count(),
        l2_estimate.count(),
        fapi_proc_dur_enqueue.count(),
        l1_enqueue_duration.count(),
        snap.l1_slot_ind_tick.count(), snap.l2a_start_tick.count(), snap.l2a_end_tick.count(),
        snap.last_fapi_msg_tick.count(), end_process_command_time.count(),
        snap.is_ul_slot ? 1 : 0, snap.is_dl_slot ? 1 : 0, snap.is_csirs_slot ? 1 : 0);

    if (ret != 0)
    {
        NVLOGW_FMT(TAG,
                   "publish_slot_command: l1_enqueue_phy_work failed "
                   "ret={} slot=0x{:08X} - resetting PHY instances",
                   ret,
                   ctx.packed_slot.get());
        if(auto* srs_params = group_cmd.srs.get(); srs_params && ret != L1_ENQUEUE_ERR_UL_QUEUED)
        {
            release_srs_indication_buffers(*srs_params, group_cmd.slot.slot_3gpp);
        }
        for(auto& phy : phy_refs_)
        {
            phy.get().reset_slot(true /*partial_cmd*/);
        }
        // Failure branch: the slot was never enqueued. Clear the TX_DATA
        // staging; the buffers themselves are retired with the ring entry.
        reset_txdata_h2d_state_for_ring(ring_idx.get());
        if (ret == L1_ENQUEUE_ERR_OBJ_UNAVAILABLE)
        {
            send_l1_enqueue_error_indications(group_cmd.slot.slot_3gpp, snap.is_ul_slot);
        }
    }
    else
    {
        NVLOGD_FMT(TAG,
                   "task_framework: publish_slot_command success slot=0x{:08X} slot_cmd_idx={} channel_array_size={}",
                   ctx.packed_slot,
                   ctx.slot_cmd_idx.get(),
                   group_cmd.channel_array_size);
    }

    // TODO(GT-11913): handler-specific cleanup deferred to task handler implementation phase:
    //       DL TB buffer lifecycle handoff, UL TB buffer lifecycle, per-cell reset_slot().
}

void PHY_module::on_slot_channels_parsed(const RingIdx ring_idx)
{
    publish_slot_command(ring_idx);

    const sfn_slot_t ss{.u32 = task_pool_.dl_aggr_task_args[ring_idx.get()].packed_slot.get()};
    l1_admission_[ring_idx.get()].for_each_report([this, ss](const scf_5g_fapi::L1LimitReport& report) noexcept {
        const int32_t cell_id = report.cell().get();
        if (cell_id < 0 || std::cmp_greater_equal(cell_id, phy_refs_.size()))
        {
            NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT,
                       "on_slot_channels_parsed: slot=0x{:08X} cell_id={} has no PHY instance; "
                       "L1-limit ERROR.indication not sent",
                       ss.u32, cell_id);
            return;
        }
        phy_refs_[static_cast<std::size_t>(cell_id)].get().send_l1_limit_error_indication(
            report, ss.u16.sfn, ss.u16.slot);
    });
}

/**
 * @brief Perform housekeeping for a slot with no channel tasks (DL or UL).
 *
 * Called when both n_dl_tasks and n_ul_tasks are zero at EOM.
 * Resets each PHY instance's per-slot state without submitting a driver command.
 *
 * @param slot_u32  Packed SFN/slot (unused; retained for future logging).
 */
void PHY_module::submit_slot_command_empty(uint32_t /*slot_u32*/)
{
    for(auto& phy : phy_refs_)
    {
        phy.get().reset_slot(false /*partial_cmd*/);
    }
}

// ---------------------------------------------------------------------------
// stage_tx_data_h2d / arm_tx_data_h2d — TX_DATA stage and PDSCH-count arm
// (no CUDA here).
// Moved from nv_phy_dl_channels.cpp.

// ---------------------------------------------------------------------------

void PHY_module::stage_tx_data_h2d(uint32_t                cell_id,
                                   const phy_mac_msg_desc& smsg,
                                   RingIdx                 ring_idx,
                                   sfn_slot_t              ss_msg)
{
    if(ring_idx.get() >= SLOT_STORAGE_DEPTH)
    {
        return;
    }
    if(smsg.cell_id < 0 || smsg.data_buf == nullptr)
    {
        NVLOGW_FMT(TAG,
                   "stage_tx_data_h2d: invalid TX_DATA cell_id={} data_buf={}",
                   smsg.cell_id,
                   static_cast<void*>(smsg.data_buf));
        return;
    }
    if(cell_id >= MAX_CELLS_PER_SLOT || cell_id >= PHY_instances().size())
    {
        NVLOGW_FMT(TAG,
                   "stage_tx_data_h2d: cell_id={} out of range [0,{})",
                   cell_id,
                   std::min(static_cast<std::size_t>(MAX_CELLS_PER_SLOT),
                            PHY_instances().size()));
        return;
    }
    const bool tb_on_gpu =
        PHYDriverProxy::getInstance().l1_pdsch_tb_source() == PdschTbSource::L2StagedGpuData;
    const bool gpu_pool  = (smsg.data_pool == NV_IPC_MEMPOOL_GPU_DATA);
    if(tb_on_gpu != gpu_pool)
    {
        // Latch once: otherwise this fires per TX_DATA × cell every slot.
        static std::atomic<bool> mismatch_logged{false};
        if(!mismatch_logged.exchange(true))
        {
            // Config coupling invariant (fapi_tb_loc / pdsch_tb_source / gpu_data pool)
            // violated — fail the run rather than soft-warn forever.
            NVLOGF_FMT(TAG, AERIAL_L2ADAPTER_EVENT,
                       "stage_tx_data_h2d: FATAL config mismatch pdsch_tb_source={} gpu_pool={} data_pool={} "
                       "cell_id={} ring_idx={} slot=0x{:08X}",
                       tb_on_gpu,
                       gpu_pool,
                       static_cast<int>(smsg.data_pool),
                       cell_id,
                       ring_idx,
                       ss_msg.u32);
        }
        return;
    }

    uint8_t* gpu_ptr = nullptr;
    if(tb_on_gpu)
    {
        gpu_ptr = static_cast<uint8_t*>(smsg.data_buf);
        // TBs already on device: no host source for l1_submit_tb_h2d.
        // pack_h2d_copies skips null host / zero len.
        tx_data_ring_.stage(ring_idx.get(), cell_id, gpu_ptr, nullptr, 0U, smsg.msg_buf);
        return;
    }

    const uint16_t phy_cell_id = PHY_instances()[cell_id].get().get_phy_cell_id();
    const uint8_t  tb_slot     = tx_data_h2d::tb_gpu_buffer_index(ss_msg.u32);

    const int st = PHYDriverProxy::getInstance().l1_stage_tb_h2d(
        phy_cell_id,
        std::span<const uint8_t>{static_cast<const uint8_t*>(smsg.data_buf),
                                 static_cast<std::size_t>(smsg.data_len)},
        tb_slot,
        &gpu_ptr);

    if(st == static_cast<int>(CUPHY_STATUS_SUCCESS) && gpu_ptr != nullptr)
    {
        tx_data_ring_.stage(ring_idx.get(), cell_id, gpu_ptr,
                            static_cast<const uint8_t*>(smsg.data_buf),
                            static_cast<uint32_t>(smsg.data_len),
                            smsg.msg_buf);
        NVLOGD_FMT(TAG,
                   "stage_tx_data_h2d: OK cell_id={} pci={} ring_idx={} slot=0x{:08X} "
                   "gpu_ptr={} cell_count={} tb_slot={}",
                   cell_id,
                   phy_cell_id,
                   ring_idx,
                   ss_msg.u32,
                   static_cast<void*>(gpu_ptr),
                   tx_data_ring_.staged_count(ring_idx.get()),
                   tb_slot);
    }
    else
    {
        NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT, "stage_tx_data_h2d: l1_stage_tb_h2d failed ring_idx={} cell_id={} pci={} st={} - "
                                                "Phase 2 count mismatch will skip PDSCH for this slot",
                   ring_idx,
                   cell_id,
                   phy_cell_id,
                   static_cast<int>(st));
    }
}

void PHY_module::arm_tx_data_h2d(sfn_slot_t ss_curr, RingIdx ring_idx)
{
    auto&   slot_store           = slot_message_storage(ss_curr.u32);
    uint8_t expected_pdsch_cells = 0;
    for(uint16_t i = 0; i < slot_store.dl_tti_count(); ++i)
    {
        if(slot_store.dl_tti_has_pdsch_pdu(i))
        {
            ++expected_pdsch_cells;
        }
    }

    // Save staged count BEFORE arm() — arm() calls reset() on failure, zeroing cell_count.
    const uint8_t staged = tx_data_ring_.staged_count(ring_idx.get());

    if(expected_pdsch_cells == 0U)
    {
        if(staged > 0U)
        {
            NVLOGW_FMT(TAG,
                       "arm_tx_data_h2d: no DL_TTI PDSCH but "
                       "TX_DATA staged cell_count={} ring_idx={} slot=0x{:08X}",
                       staged,
                       ring_idx,
                       ss_curr.u32);
        }
        tx_data_ring_.reset(ring_idx.get());
        return;
    }

    if(!tx_data_ring_.arm(ring_idx.get(), expected_pdsch_cells))
    {
        NVLOGE_FMT(TAG,
                   AERIAL_L2ADAPTER_EVENT,
                   "arm_tx_data_h2d: TX_DATA vs DL_TTI PDSCH "
                   "count mismatch expected={} staged={} ring_idx={} slot=0x{:08X} - "
                   "clearing split-phase state; PDSCH will be skipped (pTbInput null)",
                   expected_pdsch_cells,
                   staged,
                   ring_idx,
                   ss_curr.u32);
        // arm() already reset the ring on failure.
        return;
    }

    NVLOGD_FMT(TAG,
               "arm_tx_data_h2d: Phase2 PDSCH-vs-TX_DATA verified OK "
               "expected_pdsch={} staged_tx_data={} ring_idx={} slot=0x{:08X}",
               expected_pdsch_cells,
               staged,
               ring_idx,
               ss_curr.u32);
}

// ---------------------------------------------------------------------------
// Split-phase TX_DATA H2D helpers
// ---------------------------------------------------------------------------

void PHY_module::reset_txdata_h2d_state_for_ring(std::size_t ring_idx)
{
    if(ring_idx >= SLOT_STORAGE_DEPTH)
    {
        return;
    }
    tx_data_ring_.reset(static_cast<uint32_t>(ring_idx));
}

bool PHY_module::use_split_phase_txdata_h2d() noexcept
{
#ifdef ENABLE_FAPI_STORE_REPLAY
    return true;
#else
    return false;
#endif
}

// ---------------------------------------------------------------------------
// TX_DATA release: one owner (the slot store), one release point. A slot's
// TX_DATA is returned to nvIPC when the next slot mapping to its ring entry
// arrives, at that slot's SLOT.indication tick (retire_tx_data_at_tick) or at
// the bind of its first message when L2 runs one slot early (store_slot_message).
// ---------------------------------------------------------------------------

std::mutex& PHY_module::ring_entry_mutex(const uint32_t slot_u32) noexcept
{
    return task_pool_.ring_entry_mutex[ring_idx_from_slot(PackedSlot{slot_u32}).get()];
}

TxDataRetireAction PHY_module::retire_tx_data_locked(const uint32_t incoming_slot)
{
    const RingIdx  ring_idx = ring_idx_from_slot(PackedSlot{incoming_slot});
    auto&          store    = slot_message_storage_[ring_idx.get()];
    const auto     owner    = store.tx_data_owner();
    const uint16_t held     = store.tx_data_count();
    const auto     action   = store.retire_tx_data(
        incoming_slot, OwnerTasksDrained{task_pool_.tasks_drained(ring_idx.get())}, transport_wrapper());
    switch(action)
    {
    case TxDataRetireAction::Release:
        NVLOGD_FMT(TAG,
                   "retire_tx_data: released {} TX_DATA owner=0x{:08X} incoming=0x{:08X} ring_idx={}",
                   held,
                   owner.value_or(SFN_SLOT_INVALID),
                   incoming_slot,
                   ring_idx);
        break;
    case TxDataRetireAction::Hold:
        NVLOGW_FMT(TAG,
                   "retire_tx_data: owner=0x{:08X} still has L2A tasks in flight - keeping {} TX_DATA, "
                   "incoming=0x{:08X} ring_idx={}",
                   owner.value_or(SFN_SLOT_INVALID),
                   held,
                   incoming_slot,
                   ring_idx);
        break;
    case TxDataRetireAction::None:
        break;
    }
    return action;
}

void PHY_module::retire_tx_data_at_tick(const sfn_slot_t tick_slot)
{
    const std::lock_guard lock{ring_entry_mutex(tick_slot.u32)};
    // A Hold leaves the entry bound to the old slot; the collision guard in
    // store_slot_message() then drops the incoming slot's messages.
    std::ignore = retire_tx_data_locked(tick_slot.u32);
}

// ---------------------------------------------------------------------------
// Non-slot message helpers and slot payload helpers.
// Moved from nv_phy_module.cpp; all callers are in process_fapi_messages().

// ---------------------------------------------------------------------------

/**
 * @brief Dispatch a message that bypasses slot storage entirely.
 *
 * Called for messages identified by is_immediate_non_slot_msg().  Adjusts
 * tti_event_count in non-per-slot sync mode, validates cell_id, invokes
 * on_msg(), and releases the NVIPC buffer when the PHY does not retain it.
 *
 * @param msg Message descriptor received from transport.
 */
void PHY_module::process_immediate_non_slot_msg(phy_mac_msg_desc& msg)
{
    // Messages selected by is_immediate_non_slot_msg() are always
    // processed immediately and never queued in deferred storage.
    if(ipc_sync_mode != SYNC_MODE_PER_SLOT)
    {
        tti_event_count--;
    }
    if(msg.cell_id < 0)
    {
        NVLOGW_FMT(TAG, "process_immediate_non_slot_msg: invalid cell_id={} msg_id=0x{:02X}", msg.cell_id, msg.msg_id);
        transport_wrapper().rx_release(msg);
        return;
    }
    const auto cell_id = static_cast<std::size_t>(msg.cell_id);
    if(cell_id >= phy_refs_.size())
    {
        NVLOGW_FMT(TAG, "process_immediate_non_slot_msg: invalid cell_id={} msg_id=0x{:02X}", msg.cell_id, msg.msg_id);
        transport_wrapper().rx_release(msg);
        return;
    }
    if(phy_refs_[cell_id].get().on_msg(msg))
    {
        transport_wrapper().rx_release(msg);
    }
}

/**
 * @brief Store a non-slot message via the per-cell storage path.
 *
 * Validates cell_id, delegates storage to the PHY instance, and releases the
 * NVIPC buffer on failure (RAII guard). Returns true only when the message is
 * successfully stored.
 *
 * @return true if stored, false otherwise.
 */
bool PHY_module::store_non_slot_message(phy_mac_msg_desc& smsg, sfn_slot_t ss_msg)
{
    auto release_guard = make_scope_exit([this, &smsg]() {
        transport_wrapper().rx_release(smsg);
    });

    if(ipc_sync_mode != SYNC_MODE_PER_SLOT)
    {
        tti_event_count--;
    }

    if(smsg.cell_id < 0)
    {
        NVLOGW_FMT(TAG, "store_non_slot_message: invalid cell_id={} msg_id=0x{:02X}", smsg.cell_id, smsg.msg_id);
        return false;
    }
    const auto cell_id = static_cast<std::size_t>(smsg.cell_id);
    if(cell_id >= phy_refs_.size())
    {
        NVLOGW_FMT(TAG, "store_non_slot_message: invalid cell_id={} msg_id=0x{:02X}", smsg.cell_id, smsg.msg_id);
        return false;
    }

    const bool stored = phy_refs_[cell_id].get().on_msg_to_store(smsg, ss_msg.u32);
    if(!stored)
    {
        NVLOGW_FMT(TAG, "store_non_slot_message: non-slot message not stored cell_id={} msg_id=0x{:02X}", smsg.cell_id, smsg.msg_id);
        return false;
    }

    release_guard.release();
    return true;
}

void PHY_module::process_pending_non_slot_messages(uint16_t cell_id)
{
    if(const auto sz = phy_refs_.size(); cell_id >= sz)
    {
        NVLOGW_FMT(TAG,
                   "process_pending_non_slot_messages: cell_id={} out of range (size={})",
                   cell_id,
                   sz);
        return;
    }
    auto& storage     = non_slot_message_storage(cell_id);
    auto  process_one = [this, cell_id](phy_mac_msg_desc* stored_msg) {
        if(stored_msg == nullptr)
        {
            return;
        }
        if(phy_refs_[cell_id].get().on_msg(*stored_msg))
        {
            transport_wrapper().rx_release(*stored_msg);
        }
    };

    process_one(storage.config_request_mut());
    process_one(storage.start_request_mut());
    process_one(storage.stop_request_mut());

    // Messages handled in this pass should not be processed again.
    storage.clear();
}

RingIdx PHY_module::ring_idx_from_slot(PackedSlot packed_slot) const noexcept
{
    return RingIdx{static_cast<uint32_t>(
        slot_index_from_u32(packed_slot.get(), nv::mu_to_slot_in_sf(tick_updater_.mu_highest_)) % SLOT_STORAGE_DEPTH)};
}

FapiSlotMessageStorage& PHY_module::slot_message_storage(uint32_t slot_u32)
{
    return slot_message_storage_[ring_idx_from_slot(PackedSlot{slot_u32}).get()];
}

bool PHY_module::store_message(const phy_mac_msg_desc& msg, uint32_t slot_u32)
{
    if(slot_u32 == SFN_SLOT_INVALID)
    {
        if(msg.cell_id < 0)
        {
            NVLOGE_FMT(TAG,
                       AERIAL_L2ADAPTER_EVENT,
                       "store_message: invalid cell_id={} max_cells={}",
                       msg.cell_id,
                       nonslot_dispatch_state_.message_storage.size());
            return false;
        }
        const auto cell_id = static_cast<std::size_t>(msg.cell_id);
        if (const auto sz = nonslot_dispatch_state_.message_storage.size(); cell_id >= sz)
        {
            NVLOGE_FMT(TAG,
                       AERIAL_L2ADAPTER_EVENT,
                       "store_message: invalid cell_id={} max_cells={}",
                       msg.cell_id,
                       sz);
            return false;
        }
        return non_slot_message_storage(cell_id)
            .store_message(msg, transport_wrapper());
    }

    const StoreResult result = slot_message_storage(slot_u32).store_message(msg);
    return result == StoreResult::Stored;
}

} // namespace nv
