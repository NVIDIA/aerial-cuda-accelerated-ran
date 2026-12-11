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

#ifndef GPU_TB_CUDA_OPS_HPP
#define GPU_TB_CUDA_OPS_HPP

#include <cstddef>
#include <cstdint>
#include <memory>

/**
 * CUDA / memcpy / clock seam for @c GpuTbCopy.
 * Production: @c GpuTbCudaOpsFactory::create().
 * Unit tests: stubs under tests/cuda_stub/ (e.g. @c RecordingGpuTbCudaOps).
 */
class GpuTbCudaOps
{
public:
    virtual ~GpuTbCudaOps() = default;

    /**
     * Allocate stream/events (or stub equivalents) for the copy ring.
     * @param[in] nevents Number of completion events (typically @c GPU_TB_RING_SIZE).
     */
    virtual void createResources(int nevents) = 0;

    /**
     * Release resources from @c createResources; safe if never created.
     */
    virtual void destroyResources() = 0;

    /**
     * Ensure the calling thread is bound to the backend CUDA context (no-op in stubs).
     */
    virtual void ensureContext() = 0;

    /**
     * Warm the copy path (record + sync event 0); must not leave sticky ready state.
     */
    virtual void warmupRecordAndSync() = 0;

    /**
     * Clear pending batched-memcpy parameters / recorded copy list.
     */
    virtual void memcpyReset() = 0;

    /**
     * Append one H2D copy to the current batch (or record it in a stub).
     * @param[in] dst Device destination pointer.
     * @param[in] src Host source pointer.
     * @param[in] n   Byte count.
     */
    virtual void memcpyAdd(void* dst, const void* src, std::size_t n) = 0;

    /**
     * Report errors accumulated since the last @c memcpyReset.
     * Non-const because @c cuphyBatchedMemcpyHelper::getErrorCount is non-const.
     * @return Error count; callers must check — non-zero means skip launch.
     */
    [[nodiscard]] virtual int memcpyErrorCount() = 0;

    /**
     * Launch the pending batched memcpy (or accept recorded copies in a stub).
     * @return true on success; callers must check — false means abort commit.
     */
    [[nodiscard]] virtual bool memcpyLaunch() = 0;

    /**
     * Record completion for ring @p ring after a successful launch.
     * @param[in] ring Ring index in @c [0, nevents).
     * @return true if the event was recorded; callers must check.
     */
    [[nodiscard]] virtual bool eventRecord(int ring) = 0;

    /**
     * Poll whether the copy for ring @p ring has completed.
     * @param[in] ring Ring index in @c [0, nevents).
     * @return true if complete; callers must check before allowing TX_DATA send.
     */
    [[nodiscard]] virtual bool eventQuery(int ring) = 0;

    /**
     * Block until the copy for ring @p ring has completed.
     * Used before ring reuse / cache sweep so NVIPC GPU_DATA is not recycled mid-H2D.
     * @param[in] ring Ring index in @c [0, nevents).
     * @return true if the event completed; callers must check — false means do not reset
     *         the ring or @c tx_release the GPU_DATA destination.
     */
    [[nodiscard]] virtual bool eventSynchronize(int ring) = 0;

    /**
     * Current time for Mode B scheduling (same clock domain as SLOT.ind @c t0).
     * @return Nanoseconds timestamp; callers must use the value for plan/deadline checks.
     */
    [[nodiscard]] virtual int64_t nowNs() = 0;

    /**
     * Sleep until Mode B target time (real sleep or stub clock advance).
     * @param[in] ns Duration to wait in nanoseconds.
     */
    virtual void sleepNs(int64_t ns) = 0;
};

/**
 * Production @c GpuTbCudaOps factory.
 *
 * Selects Mode A vs Mode B on one Driver-API object via @c cuphyBatchedMemcpyHelper:
 * Mode A (@c PerCopyAsync): one H2D per staged segment.
 * Mode B (@c Batched): queue copies for @c cuMemcpyBatchAsync.
 */
struct GpuTbCudaOpsFactory
{
    enum class MemcpyMode : std::uint8_t
    {
        PerCopyAsync, //!< Mode A: one Driver H2D per staged segment
        Batched       //!< Mode B: cuMemcpyBatchAsync
    };

    /**
     * Create the production CUDA Driver-API backend for @c GpuTbCopy.
     * @param[in] mode Chooses Mode A vs Mode B on the Driver-API helper (batched flag).
     * @return Owned ops instance sized for @c GPU_TB_MAX_STAGED copies; callers must
     *         inject the pointer into @c GpuTbCopy (never null on success).
     */
    [[nodiscard]] static std::unique_ptr<GpuTbCudaOps> create(MemcpyMode mode);
};

#endif // GPU_TB_CUDA_OPS_HPP
