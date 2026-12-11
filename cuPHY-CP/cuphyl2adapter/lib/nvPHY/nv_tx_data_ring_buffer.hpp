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
 * @file nv_tx_data_ring_buffer.hpp
 * @brief TxDataSlotState and TxDataRingBuffer — cohesive ring-buffer for
 *        split-phase TX_DATA H2D staging state (Phase 1 Option A).
 *
 * Replaces scattered per-ring arrays that were members of PHY_module:
 *   - expected_tx_data_count_[]
 *   - TxDataBatchState tx_batch_state_[]
 *   - txdata_staged_gpu_ptr_[][]
 *   - txdata_staged_msg_buf_[][]
 *
 * Depends on compile-time constants:
 *   - MAX_CELLS_PER_SLOT  — maximum cell index (from cuphy.h or CMake definition)
 */

#ifndef NV_TX_DATA_RING_BUFFER_HPP_
#define NV_TX_DATA_RING_BUFFER_HPP_

#include "nv_slot_ring_depth.hpp"  // SLOT_STORAGE_DEPTH

#include <array>
#include <cstdint>
#include <span>

namespace nv
{

/// Cache-line size for false-sharing prevention.
/// Defined as a compile-time constant to avoid GCC -Werror=interference-size,
/// which rejects std::hardware_destructive_interference_size because its value
/// can vary with -mtune/-mcpu.  Both ARM Grace and x86-64 use 64-byte lines.
inline constexpr std::size_t k_cpu_cache_line_size = 64;

/**
 * Per-slot staging state for split-phase TX_DATA H2D copy.
 *
 * Aligned to k_cpu_cache_line_size so that each ring slot starts on a
 * separate cache line, preventing false sharing between the message thread
 * (which writes via stage()) and worker threads (which read via gpu_ptrs()
 * / msg_bufs() in the adjacent slot).
 */
struct alignas(k_cpu_cache_line_size) TxDataSlotState
{
    uint8_t                                     cell_count{};     //!< Cells staged via stage(); reset by reset().
    uint8_t                                     expected_cells{}; //!< Set by arm() on success; 0 after reset().
    std::array<uint8_t*, MAX_CELLS_PER_SLOT>    gpu_ptr{};        //!< GPU TB pointers indexed by cell_id.
    std::array<const uint8_t*, MAX_CELLS_PER_SLOT> host_src{};     //!< Host TB source pointers indexed by cell_id.
    std::array<uint32_t, MAX_CELLS_PER_SLOT>    nbytes{};         //!< Host TB lengths indexed by cell_id.
    std::array<const void*, MAX_CELLS_PER_SLOT> msg_buf{};        //!< TX_DATA FAPI msg_buf ptrs indexed by cell_id.

    /**
     * Reset staging state to zero (cell_count, expected_cells, all pointers).
     * Staging only: the TX_DATA nvIPC buffers are owned by the slot store.
     */
    void reset() noexcept
    {
        cell_count     = 0;
        expected_cells = 0;
        gpu_ptr.fill(nullptr);
        host_src.fill(nullptr);
        nbytes.fill(0);
        msg_buf.fill(nullptr);
    }

    /**
     * True when the slot has been successfully armed (expected_cells > 0).
     *
     * @return true when armed; false after construction, reset(), or failed arm().
     *         Return value must be checked.
     */
    [[nodiscard]] bool valid() const noexcept { return expected_cells > 0; }
};

/**
 * Ring buffer of TxDataSlotState entries for SLOT_STORAGE_DEPTH concurrent slots.
 *
 * Lifecycle per slot:
 *   1. stage() — called once per TX_DATA.req on the message thread.
 *   2. arm()   — called at EOM; validates staged count == expected PDSCH cells.
 *   3. gpu_ptrs() / msg_bufs() — read by the PDSCH worker via DlAggrTaskArg snapshot.
 *   4. reset() — called after slot release (reset_txdata_h2d_state_for_ring).
 */
class TxDataRingBuffer {
public:
    /// One live TB H2D copy extracted from a sparse per-cell_id ring slot.
    struct PackedH2dCopy final
    {
        uint8_t*       dst{}; //!< Device destination pointer.
        const uint8_t* src{}; //!< Host source pointer.
        uint32_t       len{}; //!< Copy length in bytes.
    };
    /**
     * Stage one cell's GPU pointer and FAPI msg_buf for the given ring slot.
     *
     * @param[in] ring_idx  Ring slot index in [0, SLOT_STORAGE_DEPTH).
     * @param[in] cell_id   Physical cell ID; must be < MAX_CELLS_PER_SLOT.
     * @param[in] gpu       GPU TB pointer returned by l1_stage_tb_h2d().
     * @param[in] host      Host TB source (nvipc data_buf); must remain valid until DMA completes.
     * @param[in] len       Host TB length in bytes.
     * @param[in] fapi_msg  TX_DATA.req msg_buf pointer from the NVIPC descriptor.
     */
    void stage(uint32_t        ring_idx,
               uint32_t        cell_id,
               uint8_t*        gpu,
               const uint8_t*  host,
               uint32_t        len,
               const void*     fapi_msg) noexcept
    {
        // Bounds guard — out-of-range indices would silently corrupt adjacent
        // memory in the fixed-size ring_ / gpu_ptr / msg_buf arrays.
        if (ring_idx >= SLOT_STORAGE_DEPTH || cell_id >= MAX_CELLS_PER_SLOT) [[unlikely]] { return; }
        auto& s = ring_[ring_idx];

        // Idempotent on duplicate cell_id: only bump cell_count on the
        // empty→non-empty transition so the count tracks DISTINCT cells.
        // A duplicate TX_DATA.req for the same cell_id silently overwrites
        // the prior gpu/host/len/msg_buf (last-write-wins) without inflating
        // cell_count — keeps arm()'s `cell_count == expected_pdsch` check
        // honest even if upstream re-stages.
        const bool first_stage_for_cell = (s.gpu_ptr[cell_id] == nullptr);
        s.gpu_ptr[cell_id]  = gpu;
        s.host_src[cell_id] = host;
        s.nbytes[cell_id]   = len;
        s.msg_buf[cell_id]  = fapi_msg;
        if (first_stage_for_cell)
        {
            ++s.cell_count;
        }
    }

    /**
     * Validate staged count and arm the slot for downstream readers.
     *
     * Returns false and resets the slot when @p expected_pdsch == 0 or when
     * the staged count does not match @p expected_pdsch.  Callers must save
     * staged_count() BEFORE calling arm() because reset() zeroes cell_count.
     *
     * @param[in] ring_idx       Ring slot index.
     * @param[in] expected_pdsch Expected PDSCH cell count (from DL_TTI scan).
     * @return true on success; false when validation failed (slot reset internally).
     *         Return value must be checked.
     */
    [[nodiscard]] bool arm(uint32_t ring_idx, uint8_t expected_pdsch) noexcept
    {
        auto& s = ring_[ring_idx];
        if(expected_pdsch == 0 || s.cell_count != expected_pdsch) [[unlikely]]
        {
            s.reset();
            return false;
        }
        s.expected_cells = expected_pdsch;
        return true;
    }

    /**
     * GPU TB pointer view for the slot; empty when not armed.
     *
     * @param[in] ring_idx  Ring slot index.
     * @return Span of gpu_ptr[] when is_valid(), empty otherwise.
     *         Return value must be checked.
     */
    [[nodiscard]] std::span<uint8_t* const> gpu_ptrs(uint32_t ring_idx) const noexcept
    {
        return armed_span(ring_[ring_idx].gpu_ptr, ring_[ring_idx].valid());
    }

    /**
     * TX_DATA msg_buf view for the slot; empty when not armed.
     *
     * @param[in] ring_idx  Ring slot index.
     * @return Span of msg_buf[] when is_valid(), empty otherwise.
     *         Return value must be checked.
     */
    [[nodiscard]] std::span<const void* const> msg_bufs(uint32_t ring_idx) const noexcept
    {
        return armed_span(ring_[ring_idx].msg_buf, ring_[ring_idx].valid());
    }

    /**
     * Host TB source view for the slot; empty when not armed.
     *
     * @param[in] ring_idx  Ring slot index.
     * @return Span of host_src[] when is_valid(), empty otherwise.
     */
    [[nodiscard]] std::span<const uint8_t* const> host_srcs(uint32_t ring_idx) const noexcept
    {
        return armed_span(ring_[ring_idx].host_src, ring_[ring_idx].valid());
    }

    /**
     * Host TB length view for the slot; empty when not armed.
     *
     * @param[in] ring_idx  Ring slot index.
     * @return Span of nbytes[] when is_valid(), empty otherwise.
     */
    [[nodiscard]] std::span<const uint32_t> nbytes(uint32_t ring_idx) const noexcept
    {
        return armed_span(ring_[ring_idx].nbytes, ring_[ring_idx].valid());
    }

    /**
     * Pack live (gpu, host, len) triples into a dense copy list.
     *
     * Skips a cell_id when gpu, host, or len is empty. Unarmed slots write nothing.
     * @p dest is a mutable std::array or std::span of aggregates with
     * `{dst, src, len}` (PackedH2dCopy or l1_tb_h2d_copy).
     *
     * @param[in]  ring_idx  Ring slot index.
     * @param[out] dest      Destination; writes at most dest.size() entries.
     * @return Number of copies written.
     */
    template<typename Dest>
    [[nodiscard]] std::size_t pack_h2d_copies(uint32_t ring_idx, Dest&& dest) const noexcept
    {
        auto        out = std::span{dest};
        using Copy      = typename decltype(out)::element_type;
        if(out.empty())
        {
            return 0;
        }
        const auto& s = ring_[ring_idx];
        if(!s.valid())
        {
            return 0;
        }
        std::size_t n = 0;
        for(std::size_t i = 0; i < MAX_CELLS_PER_SLOT && n < out.size(); ++i)
        {
            if(s.gpu_ptr[i] == nullptr || s.host_src[i] == nullptr || s.nbytes[i] == 0U)
            {
                continue;
            }
            out[n] = Copy{.dst = s.gpu_ptr[i], .src = s.host_src[i], .len = s.nbytes[i]};
            ++n;
        }
        return n;
    }

    /**
     * Number of cells staged for the slot (0 after construction or reset()).
     *
     * @param[in] ring_idx  Ring slot index.
     * @return Cell count; 0 when not staged or after reset.
     *         Return value must be checked.
     */
    [[nodiscard]] uint8_t staged_count(uint32_t ring_idx) const noexcept
    {
        return ring_[ring_idx].cell_count;
    }

    /**
     * True after a successful arm(); false after construction, reset(), or failed arm().
     *
     * @param[in] ring_idx  Ring slot index.
     * @return true when the slot is armed and gpu_ptrs()/msg_bufs() are non-empty.
     *         Return value must be checked.
     */
    [[nodiscard]] bool is_valid(uint32_t ring_idx) const noexcept
    {
        return ring_[ring_idx].valid();
    }

    /**
     * Reset all staging fields in the given ring slot (valid, staged, pointers).
     *
     * @param[in] ring_idx  Ring slot index.
     */
    void reset(uint32_t ring_idx) noexcept
    {
        ring_[ring_idx].reset();
    }

private:
    /**
     * Full array span when the slot is armed; empty otherwise.
     *
     * @param[in] a      Slot-state array to view.
     * @param[in] valid  True when the ring slot is armed.
     * @return Span over @p a if @p valid; empty span otherwise.
     *         Return value must be checked.
     */
    template<typename T, std::size_t N>
    [[nodiscard]] static std::span<const T> armed_span(const std::array<T, N>& a, bool valid) noexcept
    {
        return valid ? std::span<const T>{a} : std::span<const T>{};
    }

    std::array<TxDataSlotState, SLOT_STORAGE_DEPTH> ring_{};
};

} // namespace nv

#endif // NV_TX_DATA_RING_BUFFER_HPP_
