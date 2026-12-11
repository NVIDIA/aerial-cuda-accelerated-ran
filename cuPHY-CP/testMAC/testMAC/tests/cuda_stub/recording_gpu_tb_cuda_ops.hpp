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

#ifndef CUDA_STUB_RECORDING_GPU_TB_CUDA_OPS_HPP
#define CUDA_STUB_RECORDING_GPU_TB_CUDA_OPS_HPP

/**
 * Headless GpuTbCudaOps for GpuDataTb unit tests.
 *
 * Add further CUDA stubs for testMAC suites in this directory
 * (tests/cuda_stub/) rather than next to production sources.
 */

#include "gpu_tb_copy.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

/**
 * Headless @c GpuTbCudaOps that records copies and clock for GpuDataTb unit tests.
 */
struct RecordingGpuTbCudaOps final : GpuTbCudaOps
{
    /**
     * One recorded H2D segment from @c memcpyAdd.
     */
    struct CopyOp
    {
        void*       dst{}; //!< Device destination
        const void* src{}; //!< Host source
        std::size_t n{};   //!< Byte count
    };

    std::vector<CopyOp>                copies;              //!< Copies recorded since last @c memcpyReset
    int                                error_count{};       //!< Stub @c memcpyErrorCount return
    bool                               launch_ok{true};     //!< Stub @c memcpyLaunch return
    int64_t                            now_ns{};            //!< Stub clock (ns)
    int64_t                            slept_ns{};          //!< Accumulated @c sleepNs
    bool                               complete_on_record{true}; //!< If true, @c eventRecord marks the ring done
    std::array<bool, GPU_TB_RING_SIZE> event_done{};        //!< Per-ring completion flags
    int                                event_sync_count{};  //!< @c eventSynchronize call count
    bool                               event_sync_ok{true}; //!< Stub @c eventSynchronize return

    /**
     * No-op resource create (headless).
     * @param[in] nevents Unused ring event count.
     */
    void createResources(int /*nevents*/) override {}
    /**
     * No-op resource destroy (headless).
     */
    void destroyResources() override {}
    /**
     * No-op CUDA context bind (headless).
     */
    void ensureContext() override {}
    /**
     * No-op warmup record/sync (headless).
     */
    void warmupRecordAndSync() override {}

    /**
     * Clear @c copies.
     */
    void memcpyReset() override { copies.clear(); }
    /**
     * Record one H2D segment in @c copies.
     * @param[in] dst Device destination pointer.
     * @param[in] src Host source pointer.
     * @param[in] n   Byte count.
     */
    void memcpyAdd(void* dst, const void* src, std::size_t n) override
    {
        copies.push_back(CopyOp{dst, src, n});
    }
    /**
     * Return the stub error count.
     * @return @c error_count.
     */
    [[nodiscard]] int memcpyErrorCount() override { return error_count; }
    /**
     * Return the stub launch result.
     * @return @c launch_ok.
     */
    [[nodiscard]] bool memcpyLaunch() override { return launch_ok; }

    /**
     * Optionally mark ring @p ring complete when @c complete_on_record is true.
     * @param[in] ring Ring index.
     * @return Always true.
     */
    [[nodiscard]] bool eventRecord(int ring) override
    {
        if(ring >= 0 && ring < GPU_TB_RING_SIZE && complete_on_record)
        {
            event_done[static_cast<std::size_t>(ring)] = true;
        }
        return true;
    }
    /**
     * Report whether ring @p ring is marked complete.
     * @param[in] ring Ring index.
     * @return true if in range and @c event_done[ring] is set.
     */
    [[nodiscard]] bool eventQuery(int ring) override
    {
        return ring >= 0 && ring < GPU_TB_RING_SIZE &&
               event_done[static_cast<std::size_t>(ring)];
    }

    /**
     * Mark ring @p ring complete (headless stand-in for @c cuEventSynchronize).
     * @param[in] ring Ring index.
     * @return true if @p ring is in range.
     */
    [[nodiscard]] bool eventSynchronize(int ring) override
    {
        ++event_sync_count;
        if(!event_sync_ok || ring < 0 || ring >= GPU_TB_RING_SIZE)
        {
            return false;
        }
        event_done[static_cast<std::size_t>(ring)] = true;
        return true;
    }

    /**
     * Return the stub clock.
     * @return @c now_ns.
     */
    [[nodiscard]] int64_t nowNs() override { return now_ns; }
    /**
     * Advance the stub clock and accumulate sleep.
     * @param[in] ns Duration in nanoseconds.
     */
    void sleepNs(int64_t ns) override
    {
        slept_ns += ns;
        now_ns += ns;
    }

    /**
     * Force ring @p ring completion for send-gate tests.
     * @param[in] ring Ring index.
     * @param[in] done Completion flag to store.
     */
    void force_event_complete(int ring, bool done)
    {
        if(ring >= 0 && ring < GPU_TB_RING_SIZE)
        {
            event_done[static_cast<std::size_t>(ring)] = done;
        }
    }
};

#endif // CUDA_STUB_RECORDING_GPU_TB_CUDA_OPS_HPP
