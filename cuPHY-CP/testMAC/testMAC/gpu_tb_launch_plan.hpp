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

#ifndef GPU_TB_LAUNCH_PLAN_HPP
#define GPU_TB_LAUNCH_PLAN_HPP

#include <cstdint>
#include <chrono>
#include <optional>

//! Slot budget used by Mode-B GPU_DATA H2D scheduling (matches builder/mac_sched).
inline constexpr int64_t GPU_TB_SLOT_TIME_BOUNDARY_NS = 500000;

/**
 * Mode-B launch decision for @c plan_gpu_tb_launch.
 */
enum class GpuTbLaunchAction : uint8_t
{
    Launch = 0, //!< Proceed with H2D (optionally after sleep_ns).
    Skip        //!< Do not launch (target or now_ns at/after slot deadline).
};

/**
 * Result of Mode-B timing policy for one GPU_DATA TB commit.
 */
struct GpuTbLaunchPlan final
{
    GpuTbLaunchAction action{GpuTbLaunchAction::Launch}; //!< Launch or Skip
    int64_t          sleep_ns{0}; //!< Nanoseconds to wait before launch when action is Launch
};

/**
 * Pure Mode-B timing policy (no CUDA).
 *
 * Mode A / missing tick (@p offset empty or @p t0 empty): launch now, sleep_ns=0.
 * Mode B: target = t0 + offset, deadline = t0 + 500 us. Sleep until target when
 * now_ns < target; Skip when target or now_ns is at/after the deadline so H2D
 * does not run into the next SLOT.ind.
 *
 * @param[in] offset  Scheduled delay from SLOT.ind; empty means Mode A (launch immediately).
 * @param[in] t0      SLOT.ind timestamp in nanoseconds when set (same clock domain as @p now_ns).
 * @param[in] now_ns  Current time in nanoseconds.
 * @return Plan the caller must check: @c action is @c Launch (default, possibly with
 *         @c sleep_ns > 0) or @c Skip when the target or @p now_ns is at/after the slot deadline.
 */
[[nodiscard]] inline GpuTbLaunchPlan plan_gpu_tb_launch(
    std::optional<std::chrono::nanoseconds> offset, std::optional<int64_t> t0, int64_t now_ns)
{
    GpuTbLaunchPlan plan;
    if(!offset.has_value() || !t0.has_value())
    {
        return plan;
    }
    const int64_t t0_ns     = *t0;
    const int64_t offset_ns = offset->count();
    const int64_t target    = t0_ns + offset_ns;
    const int64_t deadline  = t0_ns + GPU_TB_SLOT_TIME_BOUNDARY_NS;
    if(target >= deadline)
    {
        plan.action = GpuTbLaunchAction::Skip;
        return plan;
    }
    if(now_ns >= deadline)
    {
        plan.action = GpuTbLaunchAction::Skip;
        return plan;
    }
    if(now_ns < target)
    {
        plan.sleep_ns = target - now_ns;
    }
    return plan;
}

/**
 * Ring-reuse action for @c gpu_tb_ring_reuse / @c GpuTbCopy::wait_idle.
 */
enum class GpuTbRingReuse : uint8_t
{
    Idle = 0,   //!< No in-flight H2D (empty ring or event already complete).
    Unlaunched, //!< Copies exist but no event was recorded; nothing to synchronize.
    WaitEvent   //!< Event recorded and not complete; synchronize before reuse.
};

/**
 * Occupancy facts for @c gpu_tb_ring_reuse (one ring).
 */
struct GpuTbRingOccupancy final
{
    int  ncopy{};            //!< Staged/launched copy count.
    bool event_recorded{};   //!< true when a completion event was recorded (@c ready_).
    bool event_complete{};   //!< @c eventQuery result; ignored unless @c ncopy > 0 and recorded.
};

/**
 * What @c GpuTbCopy::wait_idle / @c begin must do before resetting a ring.
 * @param[in] occ Ring occupancy: copy count, whether an event was recorded, @c eventQuery.
 * @return @c Idle if the ring may be reset now; @c Unlaunched if copies never hit the GPU;
 *         @c WaitEvent if the caller must synchronize before reset/tx_release.
 */
[[nodiscard]] inline GpuTbRingReuse gpu_tb_ring_reuse(GpuTbRingOccupancy occ) noexcept
{
    if(occ.ncopy <= 0)
    {
        return GpuTbRingReuse::Idle;
    }
    if(!occ.event_recorded)
    {
        return GpuTbRingReuse::Unlaunched;
    }
    return occ.event_complete ? GpuTbRingReuse::Idle : GpuTbRingReuse::WaitEvent;
}

/**
 * Whether the builder cache sweep may @c tx_release a GPU_DATA TX_DATA descriptor.
 * @param[in] gpu_data_path_active true when the descriptor is an NVIPC GPU_DATA TB.
 * @param[in] h2d_idle             true when that ring's H2D is complete or never launched.
 * @return false if release would recycle a destination the GPU may still be writing.
 */
[[nodiscard]] inline bool gpu_tb_allow_cache_sweep_release(bool gpu_data_path_active,
                                                           bool h2d_idle) noexcept
{
    return !gpu_data_path_active || h2d_idle;
}

/**
 * Whether mac_sched will attempt TX_DATA again after the first ts_offset=0 pass.
 * @param[in] schedule_total_time_ns Per-slot YAML @c schedule_total_time (nanoseconds).
 * @param[in] fapi_tx_deadline_enable true when deadline-based sending is on.
 * @return true when a later @c schedule_fapi_reqs pass can send cached TX_DATA.
 */
[[nodiscard]] inline bool gpu_tb_has_later_tx_data_send_pass(
    const int32_t schedule_total_time_ns, const bool fapi_tx_deadline_enable) noexcept
{
    return fapi_tx_deadline_enable || schedule_total_time_ns > 0;
}

/**
 * Choose commit-vs-ready publish order for GPU_DATA TB.
 * @param[in] has_scheduled_offset true for Mode B (YAML offset set).
 * @param[in] has_later_send_pass  true when STT>0 or deadline gives a later send pass.
 * @return true if commit must run on the builder before @c fapi_sched_ready.
 *         False: post ready only and queue H2D on mac_tb_h2d (Mode B with a
 *         later TX_DATA pass). Callers must check.
 */
[[nodiscard]] inline bool gpu_tb_commit_before_sched_ready(bool has_scheduled_offset,
                                                          bool has_later_send_pass) noexcept
{
    return !has_scheduled_offset || !has_later_send_pass;
}

/**
 * TX_DATA send gate when the GPU_DATA path may be active.
 * @param[in] gpu_data_path_active true when @c GpuTbCopy is in use for this run.
 * @param[in] gpu_query_ok         Result of @c GpuTbCopy::query for the slot.
 * @return true if TX_DATA may be sent; false if send must be skipped (H2D incomplete).
 *         Callers must check — false is fail-closed. Do not @c tx_release the GPU_DATA
 *         buffer on false; see @c gpu_tb_release_on_send_gate_fail.
 */
[[nodiscard]] inline bool gpu_tb_allow_tx_data_send(bool gpu_data_path_active,
                                                    bool gpu_query_ok) noexcept
{
    return !gpu_data_path_active || gpu_query_ok;
}

/**
 * Whether a failed TX_DATA send gate may return the NVIPC GPU_DATA buffer to the pool.
 * @return Always false — callers must check this value ([[nodiscard]]). The buffer may still be an
 *         in-flight H2D destination; keep it cached until a later successful send or the builder
 *         ring-reset sweep after @c GpuTbCopy::wait_idle.
 */
[[nodiscard]] inline bool gpu_tb_release_on_send_gate_fail() noexcept
{
    return false;
}

/**
 * Whether the builder must skip @c commit / @c eventRecord / H2D enqueue after
 * @c wait_idle. Ready is still posted so mac_sched is not blocked.
 * @param[in] h2d_idle Result of @c GpuTbCopy::wait_idle for this occupancy.
 * @return true when H2D completion is unknown (do not publish copies).
 *         Callers must check ([[nodiscard]]).
 */
[[nodiscard]] inline bool gpu_tb_skip_h2d_publish(const bool h2d_idle) noexcept
{
    return !h2d_idle;
}

/**
 * After @c wait_idle fails: drop prior-occupant build/sent counts so mac_sched
 * does not emit SLOT.resp from stale counters. Do not @c fapi_sched.reset() —
 * that would drop GPU_DATA descriptors without @c tx_release.
 * @param[in,out] fapi_build_num  Occupancy build count.
 * @param[in,out] fapi_sent_num   Occupancy send count.
 * @param[in,out] slot_resp_sent  Occupancy SLOT.resp flag.
 */
inline void gpu_tb_clear_sched_counts_keep_gpu_data(int32_t& fapi_build_num,
                                                    int32_t& fapi_sent_num,
                                                    bool&    slot_resp_sent) noexcept
{
    fapi_build_num = 0;
    fapi_sent_num  = 0;
    slot_resp_sent = false;
}

#endif // GPU_TB_LAUNCH_PLAN_HPP
