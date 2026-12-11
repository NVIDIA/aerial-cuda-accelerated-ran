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
 * @file nv_phy_ul_channels.cpp
 * @brief UL channel aggregation handlers for PHY_module.
 *
 * Implements PHY_module::process_aggr_*_channel for the UL path (PUSCH,
 * PRACH, PUCCH, SRS, UL-BFW). Each function is invoked by a worker thread
 * via the UlChannelDispatch table wired up in nv_phy_module.hpp and
 * populated at EOM in enqueue_channel_tasks().
 *
 * Anonymous-namespace helpers encapsulate common FAPI iteration patterns
 * so each channel handler contains only its channel-specific logic.
 * @see nv_phy_dl_channels.cpp for the symmetric DL path.
 */

#include "nv_phy_module.hpp"
#include "nv_fapi_pdu_utils.hpp"
#include "nv_ul_aggr_tasks.hpp"
#include "scf_5g_fapi_ul_slot_processor.hpp"
#include "scf_5g_fapi_message_context.hpp"
#include "scf_5g_slot_commands_common.hpp"

#include <cstddef>
#include <span>
#include <type_traits>

static_assert(std::is_standard_layout_v<scf_fapi_ul_bfw_cvi_request_t>,
              "scf_fapi_ul_bfw_cvi_request_t must be standard-layout for reinterpret_cast from raw FAPI buffer");
static_assert(std::is_standard_layout_v<scf_fapi_ul_bfw_group_config_t>,
              "scf_fapi_ul_bfw_group_config_t must be standard-layout for reinterpret_cast from raw FAPI buffer");

namespace {
/// Minimum `phy_mac_msg_desc::msg_len` for a UL BFW CVI request after `scf_fapi_header_t`
/// (fixed `scf_fapi_ul_bfw_cvi_request_t` prefix; `config_pdu[]` is not counted in sizeof).
constexpr std::size_t kUlBfwCviMsgMinBytes =
    sizeof(scf_fapi_header_t) + sizeof(scf_fapi_ul_bfw_cvi_request_t);

/// Internal POD (anonymous namespace) referencing one ring's UL ordering-scratch state.
struct UlOrderScratchContext final
{
    nv::PHY_module*       owner{};    //!< Non-owning; must outlive this context.
    uint32_t              ring_idx{}; //!< Index into the ordering-scratch ring.
    nv::UlOrderScratchChannel channel{}; //!< Associated UL ordering-scratch channel.
};

/// Order-kernel scratch resolver: maps (@p ctx, @p cell_idx) to the per-ring,
/// per-channel UL ordering sym_prb_info scratch slot. Used as a callback pointer.
/// @return Scratch slot_info for the cell, or nullptr if @p ctx or its owner is null.
[[nodiscard]] slot_command_api::slot_info_t* resolve_ul_order_scratch(void* ctx, uint32_t cell_idx) noexcept
{
    auto* scratch_ctx = static_cast<UlOrderScratchContext*>(ctx);
    if (scratch_ctx == nullptr || scratch_ctx->owner == nullptr)
    {
        return nullptr;
    }
    return scratch_ctx->owner->ul_order_scratch_sym_prb_info(
        scratch_ctx->ring_idx, static_cast<uint32_t>(scratch_ctx->channel), cell_idx);
}
} // namespace

#define TAG (NVLOG_TAG_BASE_L2_ADAPTER + 14) // "L2A.UL_CHANNELS"

namespace nv {

// ---------------------------------------------------------------------------
// UL channel aggregation handlers
// ---------------------------------------------------------------------------

void PHY_module::process_aggr_pusch_channel(const UlAggrTaskArg& ctx)
{
    const FapiSlotMessageStorage& slot_store = slot_message_storage_[ctx.ring_idx.get()];

    NVLOGD_FMT(TAG, "process_aggr_pusch: slot=0x{:08X} ring_idx={} ul_tti_msgs={}",
               ctx.packed_slot.get(), ctx.ring_idx.get(), slot_store.ul_tti_count());

    const phy_mac_msg_desc* msgs = slot_store.ul_tti_messages();
    const uint16_t          n    = slot_store.ul_tti_count();
    if (msgs == nullptr && n > 0u) [[unlikely]] {
        NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT,
                   "process_aggr_pusch: slot=0x{:08X} ring_idx={} msgs=nullptr but n={} - skipping",
                   ctx.packed_slot.get(), ctx.ring_idx.get(), n);
        return;
    }
    if (n != 0u) [[likely]] {
        UlOrderScratchContext order_scratch_ctx{this, ctx.ring_idx.get(), UlOrderScratchChannel::Pusch};
        scf_5g_fapi::PhyModuleView::LimitErrors limit_errors{};
        scf_5g_fapi::PhyModuleView module_view{*this, detail::query_l1_mmimo_enabled(),
                                               detail::query_l1_srs_enabled(), ctx.slot_cmd_idx.get(), limit_errors,
                                               resolve_ul_order_scratch, &order_scratch_ctx};
        auto* grp_cmd = module_view.group_command();
        if (!grp_cmd || !grp_cmd->pusch) [[unlikely]] {
            // Reached only when PUSCH PDUs are present (task_aggr_pusch is enqueued
            // solely for a non-zero PUSCH count), so a missing slot sub-command
            // here drops live PUSCH — never silent.
            NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT,
                       "process_aggr_pusch: slot=0x{:08X} ring_idx={} dropping the PUSCH of {} UL_TTI message(s): {}",
                       ctx.packed_slot, ctx.ring_idx, n,
                       !grp_cmd ? "group_command=nullptr"
                                : "cell_group.pusch unset (no PUSCH slot sub-command)");
            return;
        }

        // The processor skips messages without PUSCH, using the store-time counts.
        scf_5g_fapi::ULSlotProcessor<scf_5g_fapi::PhyModuleView> processor{module_view};
        if (auto const result = processor.process<UL_TTI_PDU_TYPE_PUSCH>(
                std::span{msgs, n},
                std::span<const NvUlTtiPduCounts>{slot_store.ul_tti_pdu_counts_data(), n},
                &l1_admission_[ctx.ring_idx.get()]);
            !result.has_value())
        {
            // Log-only by design: the aggregation task must still run to completion
            // (task_work_fn_aggr_pusch returns 0 + on_complete) or tasks_in_flight
            // deadlocks. There is no actionable per-slot recovery for a parse failure,
            // so the error is surfaced via the log/NVLOG event, not the (void) return.
            const auto& err = result.error();
            NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT,
                        "process_aggr_pusch: slot=0x{:08X} ULSlotProcessor failed code={} sfn={} slot={}",
                        ctx.packed_slot,
                        scf_5g_fapi::to_string(err.code),
                        err.sfn,
                        err.slot);
            // A PUSCH channel left with no UE is dropped by publish_slot_command(),
            // once every channel task of the slot has finished.
        }
    }
}

void PHY_module::process_aggr_prach_channel(const UlAggrTaskArg& ctx)
{
    const FapiSlotMessageStorage& slot_store = slot_message_storage_[ctx.ring_idx.get()];

    NVLOGD_FMT(TAG, "process_aggr_prach: slot=0x{:08X} ring_idx={} ul_tti_msgs={}",
               ctx.packed_slot.get(), ctx.ring_idx.get(), slot_store.ul_tti_count());

    const phy_mac_msg_desc* msgs = slot_store.ul_tti_messages();
    const uint16_t          n    = slot_store.ul_tti_count();
    if (msgs == nullptr && n > 0u) [[unlikely]] {
        NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT,
                   "process_aggr_prach: slot=0x{:08X} ring_idx={} msgs=nullptr but n={} - skipping",
                   ctx.packed_slot.get(), ctx.ring_idx.get(), n);
        return;
    }
    if (n != 0u) [[likely]] {
        UlOrderScratchContext order_scratch_ctx{this, ctx.ring_idx.get(), UlOrderScratchChannel::Prach};
        scf_5g_fapi::PhyModuleView::LimitErrors limit_errors{};
        scf_5g_fapi::PhyModuleView module_view{*this, detail::query_l1_mmimo_enabled(),
                                               detail::query_l1_srs_enabled(), ctx.slot_cmd_idx.get(), limit_errors,
                                               resolve_ul_order_scratch, &order_scratch_ctx};
        auto* const grp_cmd = module_view.group_command();
        if (grp_cmd == nullptr || grp_cmd->get_prach_params() == nullptr) [[unlikely]] {
            NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT,
                       "process_aggr_prach: slot=0x{:08X} ring_idx={} no work scheduled "
                       "(group_command or prach_params unavailable)",
                       ctx.packed_slot.get(), ctx.ring_idx.get());
            return;
        }

        // The processor skips messages without PRACH, using the store-time counts.
        scf_5g_fapi::ULSlotProcessor<scf_5g_fapi::PhyModuleView> processor{module_view};
        const auto result = processor.process<UL_TTI_PDU_TYPE_PRACH>(
            std::span{msgs, n},
            std::span<const NvUlTtiPduCounts>{slot_store.ul_tti_pdu_counts_data(), n},
            &l1_admission_[ctx.ring_idx.get()]);
        if (!result.has_value())
        {
            const auto& err = result.error();
            NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT,
                       "process_aggr_prach: slot=0x{:08X} ULSlotProcessor failed code={} sfn={} slot={}",
                       ctx.packed_slot,
                       scf_5g_fapi::to_string(err.code),
                       err.sfn,
                       err.slot);
        }
    }
}

void PHY_module::process_aggr_pucch_channel(const UlAggrTaskArg& ctx)
{
    const FapiSlotMessageStorage& slot_store = slot_message_storage_[ctx.ring_idx.get()];
    const auto* msgs = slot_store.ul_tti_messages();
    const auto  n    = slot_store.ul_tti_count();

    NVLOGD_FMT(TAG, "process_aggr_pucch: slot=0x{:08X} ring_idx={} ul_tti_msgs={}",
               ctx.packed_slot.get(), ctx.ring_idx.get(), n);

    if (msgs == nullptr && n > 0u) [[unlikely]]
    {
        NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT,
                   "process_aggr_pucch: slot=0x{:08X} ring_idx={} msgs=nullptr but n={} - skipping",
                   ctx.packed_slot.get(), ctx.ring_idx.get(), n);
        return;
    }

    if (n != 0u) [[likely]]
    {
        UlOrderScratchContext order_scratch_ctx{this, ctx.ring_idx.get(), UlOrderScratchChannel::Pucch};
        scf_5g_fapi::PhyModuleView::LimitErrors limit_errors{};
        scf_5g_fapi::PhyModuleView module_view{
            *this, detail::query_l1_mmimo_enabled(), detail::query_l1_srs_enabled(), ctx.slot_cmd_idx.get(), limit_errors,
            resolve_ul_order_scratch, &order_scratch_ctx};
        const auto* grp_cmd = module_view.group_command();
        if (!grp_cmd)
        {
            // Slot-command buffer must be non-null at this point; mirrors the SRS
            // sibling check at process_aggr_srs_channel.  Log loudly and drop the
            // slot — the dispatcher is upstream of the parser, so retrying without
            // a buffer would just hit the same condition.
            NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT,
                       "process_aggr_pucch: slot=0x{:08X} ring_idx={} group_command()==nullptr "
                       "- dropping slot (invariant violation)",
                       ctx.packed_slot.get(), ctx.ring_idx.get());
            return;
        }

        scf_5g_fapi::ULSlotProcessor<scf_5g_fapi::PhyModuleView> processor{module_view};

        // PUCCH F0/1 and F2/3/4 share the UL_TTI_PDU_TYPE_PUCCH wire type; PucchPduParser
        // (parse_pucch_pdu_common) handles all formats via format_type, and its expected
        // count spans both F01+F234 sidecar lanes (NvUlTtiPduCounts::pucch()). The
        // processor skips messages without PUCCH, using the store-time counts.
        const auto result = processor.process<UL_TTI_PDU_TYPE_PUCCH>(
            std::span{msgs, n},
            std::span<const NvUlTtiPduCounts>{slot_store.ul_tti_pdu_counts_data(), n},
            &l1_admission_[ctx.ring_idx.get()]);
        if (!result.has_value())
        {
            const auto& err = result.error();
            NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT,
                       "process_aggr_pucch: slot=0x{:08X} ULSlotProcessor failed code={} sfn={} slot={}",
                       ctx.packed_slot.get(), scf_5g_fapi::to_string(err.code), err.sfn, err.slot);
        }
    }
}

void PHY_module::process_aggr_srs_channel(const UlAggrTaskArg& ctx)
{
    const FapiSlotMessageStorage& slot_store = slot_message_storage_[ctx.ring_idx.get()];

    NVLOGD_FMT(TAG, "process_aggr_srs: slot=0x{:08X} ring_idx={} ul_tti_msgs={}",
               ctx.packed_slot.get(), ctx.ring_idx.get(), slot_store.ul_tti_count());

    const phy_mac_msg_desc* msgs = slot_store.ul_tti_messages();
    const uint16_t          n    = slot_store.ul_tti_count();
    if (msgs == nullptr && n > 0u) [[unlikely]] {
        NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT,
                   "process_aggr_srs: slot=0x{:08X} ring_idx={} msgs=nullptr but n={} - skipping",
                   ctx.packed_slot.get(), ctx.ring_idx.get(), n);
        return;
    }

    if (n != 0u) [[likely]] {
        const bool srs_enabled = detail::query_l1_srs_enabled();
        if (!srs_enabled) [[unlikely]]
        {
            NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT,
                       "process_aggr_srs: enable_srs=false but task_aggr_srs ran "
                       "slot=0x{:08X} (scan gate bypassed) - skipping SRS processing",
                       ctx.packed_slot.get());
            return;
        }
        UlOrderScratchContext order_scratch_ctx{this, ctx.ring_idx.get(), UlOrderScratchChannel::Srs};
        scf_5g_fapi::PhyModuleView::LimitErrors limit_errors{};
        scf_5g_fapi::PhyModuleView module_view{*this, detail::query_l1_mmimo_enabled(),
                                               srs_enabled, ctx.slot_cmd_idx.get(), limit_errors,
                                               resolve_ul_order_scratch, &order_scratch_ctx};
        auto* grp_cmd = module_view.group_command();
        if (!grp_cmd || !grp_cmd->srs) [[unlikely]] {
            NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT,
                       "process_aggr_srs: slot=0x{:08X} ring_idx={} grp_cmd_null={} srs_null={} - "
                       "invariant violation, skipping SRS UL dispatch",
                       ctx.packed_slot, ctx.ring_idx,
                       grp_cmd == nullptr,
                       grp_cmd == nullptr || grp_cmd->srs.get() == nullptr);
            return;
        }

        scf_5g_fapi::ULSlotProcessor<scf_5g_fapi::PhyModuleView> processor{module_view};
        if (auto const result = processor.process<UL_TTI_PDU_TYPE_SRS>(
                std::span{msgs, n},
                std::span<const NvUlTtiPduCounts>{slot_store.ul_tti_pdu_counts_data(), n},
                &l1_admission_[ctx.ring_idx.get()]);
            !result.has_value())
        {
            const auto& err = result.error();
            NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT,
                       "process_aggr_srs: slot=0x{:08X} ULSlotProcessor failed code={} sfn={} slot={}",
                       ctx.packed_slot,
                       scf_5g_fapi::to_string(err.code),
                       err.sfn,
                       err.slot);
        }
        NVLOGD_FMT(TAG,
                   "process_aggr_srs: slot=0x{:08X} ring_idx={} ul_tti_msgs={} nCells={} nSrsUes={}",
                   ctx.packed_slot,
                   ctx.ring_idx,
                   n,
                   grp_cmd->srs->cell_grp_info.nCells,
                   grp_cmd->srs->cell_grp_info.nSrsUes);
    }
}

void PHY_module::process_aggr_ulbfw_channel(const UlAggrTaskArg& ctx)
{
    const FapiSlotMessageStorage& slot_store = slot_message_storage_[ctx.ring_idx.get()];

    auto& slot_cmd_entry = slot_command_array[ctx.slot_cmd_idx.get()];
    auto* grp_cmd = &slot_cmd_entry.cell_groups;

    dispatch_ul_bfw_messages(slot_store, phy_refs_.size(),
        [this, &slot_cmd_entry, grp_cmd, slot_u32 = ctx.packed_slot.get(), fapi_to_cplane_direct = ctx.fapi_to_cplane_direct](
            const int cell_id, const phy_mac_msg_desc& msg) {

            if (msg.msg_buf == nullptr) {
                NVLOGW_FMT(TAG, "process_aggr_ulbfw: msg_buf=nullptr cell_id={} slot=0x{:08X}",
                           cell_id, slot_u32);
                return;
            }

            if (msg.msg_len < 0) {
                NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT,
                           "process_aggr_ulbfw: negative msg_len={} cell_id={} slot=0x{:08X}",
                           msg.msg_len, cell_id, slot_u32);
                return;
            }
            if (static_cast<std::size_t>(msg.msg_len) < kUlBfwCviMsgMinBytes) {
                NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT,
                           "process_aggr_ulbfw: msg_len={} < min={} (fapi_hdr + cvi_req fixed) cell_id={} slot=0x{:08X}",
                           msg.msg_len, kUlBfwCviMsgMinBytes, cell_id, slot_u32);
                return;
            }

            const auto* req = reinterpret_cast<const scf_fapi_ul_bfw_cvi_request_t*>(
                static_cast<const char*>(msg.msg_buf) + sizeof(scf_fapi_header_t));

            NVLOGD_FMT(TAG, "  ul_bfw: cell_id={} sfn={} slot={} npdus={}",
                       cell_id, req->sfn, req->slot, req->npdus);

            if (!phy_refs_[cell_id].get().is_ul_bfw_cvi_feature_allowed())
            {
                NVLOGW_FMT(TAG,
                           "process_aggr_ulbfw: UL BFW CVI rejected (SRS or mMIMO disabled) cell_id={} "
                           "slot=0x{:08X} sfn={} slot={}",
                           cell_id, slot_u32, req->sfn, req->slot);
                phy_refs_[cell_id].get().reject_ul_bfw_cvi_feature_disabled(
                    req->msg_hdr.type_id, req->sfn, req->slot);
                return;
            }

            auto& cell_cmd = slot_cmd_entry.cells[cell_id];

            slot_command_api::slot_indication slot_ind{req->sfn, req->slot, /*tick=*/0};

            const std::size_t available_bytes =
                static_cast<std::size_t>(msg.msg_len) - kUlBfwCviMsgMinBytes;
            const uint8_t* data = aerial::casts::assume_cast<const uint8_t>(req->config_pdu);

            auto* const bfw_info = acquire_free_bfw_coeff_buff(
                BfwCoeffBuffKey{
                    .cell_index = static_cast<uint32_t>(cell_id),
                    .slot_store_index = static_cast<uint8_t>(req->slot % MAX_BFW_COFF_STORE_INDEX),
                },
                fapi_to_cplane_direct ? BfwCoeffReclaimPolicy::KeepOwner
                                      : BfwCoeffReclaimPolicy::Force);
            if (bfw_info == nullptr)
            {
                const uint32_t n_present =
                    count_present_bfw_group_pdus(data, available_bytes, req->npdus);
                NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT,
                           "process_aggr_ulbfw: refusing to overwrite live direct-C-plane BFW buffer "
                           "cell_id={} sfn={} slot={} npdus={} present={}",
                           cell_id, req->sfn, req->slot, req->npdus, n_present);
                phy_refs_[cell_id].get().send_bfw_error_indications(
                    req->msg_hdr.type_id, req->sfn, req->slot, n_present);
                return;
            }
            std::size_t offset = 0;
            uint32_t droppedPdu = 0;

            for (uint8_t p = 0; p < req->npdus; ++p) {
                if (offset > available_bytes ||
                    available_bytes - offset < sizeof(scf_fapi_ul_bfw_group_config_t)) {
                    NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT,
                               "process_aggr_ulbfw: pdu[{}] header truncated offset={} available={} "
                               "cell_id={} slot=0x{:08X} - aborting PDU loop",
                               p, offset, available_bytes, cell_id, slot_u32);
                    break;
                }
                const auto& pdu = *reinterpret_cast<const scf_fapi_ul_bfw_group_config_t*>(
                    data + offset);
                const uint16_t pdu_size = pdu.pdu_size;
                if (pdu_size == 0) {
                    NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT,
                                 "process_aggr_ulbfw: pdu[{}] has pdu_size=0 cell_id={} slot=0x{:08X} - aborting PDU loop",
                                 p, cell_id, slot_u32);
                    break;
                }
                NVLOGD_FMT(TAG, "    pdu[{}]: pdu_size={}", p, pdu_size);
                if (pdu_size > available_bytes - offset) {
                    NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT,
                               "process_aggr_ulbfw: pdu[{}] pdu_size={} exceeds remaining={} "
                               "offset={} available={} cell_id={} slot=0x{:08X} - aborting PDU loop",
                               p, pdu_size, available_bytes - offset,
                               offset, available_bytes, cell_id, slot_u32);
                    break;
                }
                phy_refs_[cell_id].get().apply_ul_bfw_pdu(
                    pdu, slot_ind, grp_cmd, cell_cmd, bfw_info, droppedPdu);
                offset += pdu_size;
            }

            // Send ERROR IND for each dropped UL BFW PDU
            if (droppedPdu > 0) {
                NVLOGW_FMT(TAG,
                    "process_aggr_ulbfw: cell_id={} sfn={} slot={} dropped={}/{} PDUs - sending error indications",
                    cell_id, req->sfn, req->slot, droppedPdu, req->npdus);
                phy_refs_[cell_id].get().send_bfw_error_indications(
                    req->msg_hdr.type_id, req->sfn, req->slot, droppedPdu);
            }
        },
        ctx.packed_slot.get(), ctx.ring_idx.get());
}

} // namespace nv
