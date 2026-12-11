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

#ifndef GPU_TB_COPY_HPP
#define GPU_TB_COPY_HPP

#include "gpu_tb_cuda_ops.hpp"
#include "gpu_tb_launch_plan.hpp"

#include "fapi_defines.hpp"

#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>

//! Same depth as @c fapi_handler::fapi_scheds so H2D ring index matches scheduler buffering.
inline constexpr int GPU_TB_RING_SIZE = FAPI_SCHED_BUFFER_SIZE;
static_assert(std::has_single_bit(static_cast<unsigned>(GPU_TB_RING_SIZE)),
              "GPU_TB_RING_SIZE must be a power of two for slot & (N-1) indexing");
//! Staging capacity: one H2D per PDSCH TX_DATA fapi_req in the slot (all cells).
inline constexpr std::size_t GPU_TB_MAX_STAGED =
    static_cast<std::size_t>(MAX_CELLS_PER_SLOT) * static_cast<std::size_t>(PDSCH_MAX_UES_PER_CELL);

/**
 * GPU_DATA TB H2D ring for testMAC (fapi_tb_loc=3).
 *
 * The builder pre-builds the next slot ~500 us before SLOT.ind. TX_DATA is staged
 * then, but PHY does not need the TB until PDSCH in the indicated slot. YAML
 * @c offset_to_start_gpu_batched_copy_ns chooses when the copy actually starts.
 *
 * YAML -> runtime (see @c test_mac_configs parse):
 * - missing or -1 -> @c offset_ empty (Mode A)
 * - 0             -> @c offset_ = 0 ns (Mode B, launch at commit with no sleep)
 * - 1..250000     -> @c offset_ = that delay (Mode B, launch at SLOT.ind + offset)
 *
 * Mode A (no scheduled offset):
 * - Production backend issues one cudaMemcpyAsync per staged segment immediately
 *   in @c commit (no batch helper, no sleep).
 * - @c commit runs *before* @c fapi_sched_ready so TX_DATA query cannot race
 *   a not-yet-launched copy.
 *
 * Mode B (scheduled offset present) *and* a later TX_DATA send pass
 * (@c schedule_total_time > 0 or @c fapi_tx_deadline_enable):
 * - After SLOT.ind(N-1) the builder stages slot N and posts @c fapi_sched_ready.
 * - @c mac_tb_h2d (same CPU as @c fapi_builder, lower FIFO) waits
 *   @c offset_to_start_gpu_batched_copy_ns then launches the batch.
 * - Slot N STT: TX_DATA send queries that the N-1 copy finished.
 *
 * Mode B with no later send pass (STT 0 and deadline off): same publish order as
 * Mode A. Ready must not be visible until the copy is launched, or the only
 * send pass skips TX_DATA. Sleep stays on the builder in that config only.
 *
 * Ring reuse: @c begin / @c wait_idle poll the prior occupancy's copy event and
 * synchronize if it is still in flight, so the builder cache sweep does not
 * @c tx_release NVIPC GPU_DATA while H2D is writing.
 *
 * CUDA / clock / sleep go through @c GpuTbCudaOps so unit tests can run headless.
 */
struct GpuTbCopy final
{
    /**
     * Construct a GPU_DATA TB copy ring with injected CUDA/clock ops.
     * @param[in] offset_in Batched-copy delay from SLOT.ind when set; empty selects
     *                      immediate per-TB cudaMemcpyAsync in the production backend.
     * @param[in] ops_in Non-null CUDA/memcpy/clock backend (takes ownership).
     */
    GpuTbCopy(std::optional<std::chrono::nanoseconds> offset_in,
              std::unique_ptr<GpuTbCudaOps>           ops_in);
    GpuTbCopy(const GpuTbCopy&)            = delete;
    GpuTbCopy& operator=(const GpuTbCopy&) = delete;
    GpuTbCopy(GpuTbCopy&&)                 = delete;
    GpuTbCopy& operator=(GpuTbCopy&&)      = delete;
    /** Destroy stream/event resources via @c GpuTbCudaOps. */
    ~GpuTbCopy();

    /**
     * Report whether timed/immediate batched copy is configured.
     * @return true when @c offset_to_start_gpu_batched_copy_ns is set.
     */
    [[nodiscard]] bool has_scheduled_offset() const { return offset_.has_value(); }

    /**
     * Record a warmup CUDA event and clear sticky ready[0] from that warmup.
     */
    void warmup();

    /**
     * Block until prior H2D on @p slot's ring is complete (no-op if idle or never launched).
     * Call before @c begin / cache-sweep @c tx_release so GPU_DATA is not recycled mid-copy.
     * @param[in] slot Slot index; ring index is @c slot & (GPU_TB_RING_SIZE - 1).
     * @return true if the ring is idle (or wait succeeded); false if synchronize failed.
     */
    [[nodiscard]] bool wait_idle(uint16_t slot);

    /**
     * Reset ring state for @p slot and clear staged copies.
     * Waits for in-flight H2D on this ring first (see @c wait_idle).
     * @param[in] slot Slot index; ring index is @c slot & (GPU_TB_RING_SIZE - 1).
     */
    void begin(uint16_t slot);

    /**
     * Stage one H2D segment for the current ring (overflow marks the slot dropped).
     * @param[in] dst Device destination pointer.
     * @param[in] src Host source pointer.
     * @param[in] n   Byte count.
     */
    void stage(void* dst, const void* src, std::size_t n);

    /**
     * Launch staged copies for the current ring (@c begin's slot).
     *
     * Mode A (@c offset_ empty): launch immediately, no sleep.
     * Mode B (@c offset_ set and @p t0 set): @c plan_gpu_tb_launch may sleep on
     * this thread until SLOT.ind + offset, or skip if past the 500 us slot deadline.
     * Production Mode B with a later send pass calls @c commit_slot from mac_tb_h2d
     * (same CPU as fapi_builder). Callers that publish FAPI must use
     * @c gpu_tb_finish_slot_publish so Mode A/B vs fapi_sched_ready stay consistent.
     *
     * @param[in] t0 SLOT.ind timestamp when set (same clock as @c GpuTbCudaOps::nowNs);
     *              empty means no tick yet (launch immediately, no Mode B sleep).
     *              No default: a missing tick must be @c std::nullopt at the call site.
     */
    void commit(std::optional<int64_t> t0);

    /**
     * Launch staged copies for @p slot's ring (Mode B worker / overlapping begin).
     * Same timing rules as @c commit; uses the ring for @p slot, not @c ring_.
     * @param[in] slot Slot whose staged segments to launch.
     * @param[in] t0   SLOT.ind timestamp when set; empty means no tick (no default).
     */
    void commit_slot(uint16_t slot, std::optional<int64_t> t0);

    /**
     * Query whether H2D for @p slot is complete (and not overflow-dropped).
     * @param[in] slot Slot index; ring index is @c slot & (GPU_TB_RING_SIZE - 1).
     * @return true when there are no copies, or the copy event has completed.
     */
    [[nodiscard]] bool query(uint16_t slot);

private:
    struct Staged final
    {
        void*       dst{}; //!< Device destination
        const void* src{}; //!< Host source
        std::size_t n{};   //!< Byte count
    };

    std::unique_ptr<GpuTbCudaOps>                      ops_;
    std::optional<std::chrono::nanoseconds>            offset_;
    std::mutex                                         ops_mu_;
    std::array<std::atomic<bool>, GPU_TB_RING_SIZE>    ready_{};
    std::array<std::atomic<bool>, GPU_TB_RING_SIZE>    dropped_{};
    std::array<std::atomic<int>, GPU_TB_RING_SIZE>     copies_{};
    int                                                ring_{0};
    std::array<std::array<Staged, GPU_TB_MAX_STAGED>, GPU_TB_RING_SIZE> staged_{};
    std::array<std::size_t, GPU_TB_RING_SIZE>          nstaged_{};

    void commit_ring(int ring, std::optional<int64_t> t0);
};

/**
 * Publish one built slot to mac_sched, then/before launching GPU_DATA H2D.
 *
 * Mode A, or Mode B with no later send pass: @c commit then @p post. Ready must
 * not be visible until the copies are launched.
 * Mode B with a later send pass (STT>0 or deadline): @p post only. Builder
 * then queues @c commit_slot on mac_tb_h2d (SLOT.ind(N-1) + offset).
 *
 * Shared by builder_thread_func and unit tests so ordering stays one code path.
 * @tparam    PostReady Callable invoked to post @c fapi_sched_ready (no arguments).
 * @param[in,out] copy    Copy ring to commit (order vs @p post depends on Mode A/B).
 * @param[in]     t0      SLOT.ind timestamp when set; empty means no tick (no default).
 * @param[in]     has_later_send_pass true when mac_sched will retry TX_DATA after
 *                the first ts_offset=0 pass (see @c gpu_tb_has_later_tx_data_send_pass).
 * @param[in]     post    Invoked once to publish sched-ready (moved/forwarded).
 */
template <typename PostReady>
void gpu_tb_finish_slot_publish(GpuTbCopy&            copy,
                                std::optional<int64_t> t0,
                                bool                   has_later_send_pass,
                                PostReady&&            post)
{
    if(gpu_tb_commit_before_sched_ready(copy.has_scheduled_offset(), has_later_send_pass))
    {
        copy.commit(t0);
        std::forward<PostReady>(post)();
    }
    else
    {
        std::forward<PostReady>(post)();
    }
}

#endif // GPU_TB_COPY_HPP
