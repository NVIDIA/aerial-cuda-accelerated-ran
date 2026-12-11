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

#include "gpu_tb_copy.hpp"

#include "cuda_driver_utils/cuda_driver_utils.hpp"
#include "cuphy.hpp"
#include "nvlog.hpp"

#include <cerrno>
#include <chrono>
#include <ctime>
#include <memory>
#include <vector>

#define TAG (NVLOG_TAG_BASE_TEST_MAC + 4) // "MAC.SCF"

namespace
{

/**
 * Production CUDA Driver-API backend for @c GpuTbCopy.
 * Mode A vs Mode B is a ctor flag on @c cuphyBatchedMemcpyHelper (@c MemcpyMode).
 */
class DriverGpuTbCudaOps final : public GpuTbCudaOps
{
public:
    /**
     * Construct the memcpy helper for up to @p max_staged H2D copies.
     * @param[in] max_staged Maximum staged copies per commit (typically @c GPU_TB_MAX_STAGED).
     * @param[in] mode       @c PerCopyAsync: one Driver H2D per add; @c Batched: queue for
     *                      @c cuMemcpyBatchAsync. Converted to the helper's @c bool here.
     */
    DriverGpuTbCudaOps(const std::size_t                     max_staged,
                       const GpuTbCudaOpsFactory::MemcpyMode mode)
        : helper_(max_staged,
                 batchedMemcpySrcHint::srcIsHost,
                 batchedMemcpyDstHint::dstIsDevice,
                 mode == GpuTbCudaOpsFactory::MemcpyMode::Batched)
    {
        NVLOGI_FMT(TAG, "DriverGpuTbCudaOps: use_batched_memcpy={} requested_batched={}",
                   helper_.useBatchedMemcpy(),
                   mode == GpuTbCudaOpsFactory::MemcpyMode::Batched);
    }
    /**
     * Capture current CUDA context and create stream plus @p nevents completion events.
     * @param[in] nevents Number of ring events to allocate (typically @c GPU_TB_RING_SIZE).
     */
    void createResources(const int nevents) override
    {
        CUDA_DRIVER_CHECK(cuCtxGetCurrent(&ctx_));
        CUDA_DRIVER_CHECK(cuStreamCreate(&stream_, CU_STREAM_NON_BLOCKING));
        ev_.assign(static_cast<std::size_t>(nevents), nullptr);
        for(int i = 0; i < nevents; i++)
        {
            CUDA_DRIVER_CHECK(cuEventCreate(&ev_[static_cast<std::size_t>(i)], CU_EVENT_DISABLE_TIMING));
        }
    }

    /** Destroy events and stream; safe if createResources was never called. */
    void destroyResources() override
    {
        ensureContext();
        for(CUevent& e : ev_)
        {
            if(e)
            {
                CUDA_DRIVER_CHECK_NON_FATAL(cuEventDestroy(e));
                e = nullptr;
            }
        }
        if(stream_)
        {
            CUDA_DRIVER_CHECK_NON_FATAL(cuStreamDestroy(stream_));
            stream_ = nullptr;
        }
    }

    /** Bind this thread to @c ctx_ (no per-thread cache). */
    void ensureContext() override
    {
        CUDA_DRIVER_CHECK(cuCtxSetCurrent(ctx_));
    }

    /** Record and synchronize event 0 to warm the stream/path. */
    void warmupRecordAndSync() override
    {
        if(ev_.empty() || !stream_)
        {
            return;
        }
        if(cuEventRecord(ev_[0], stream_) == CUDA_SUCCESS)
        {
            CUDA_DRIVER_CHECK_NON_FATAL(cuEventSynchronize(ev_[0]));
        }
    }

    /** Clear pending memcpy parameters / recorded copy list. */
    void memcpyReset() override { helper_.reset(); }

    /**
     * Append one H2D copy (immediate async or queued, depending on helper mode).
     * @param[in] dst Device destination.
     * @param[in] src Host source.
     * @param[in] n   Byte count.
     */
    void memcpyAdd(void* dst, const void* src, const std::size_t n) override
    {
        cudaStream_t helper_stream = static_cast<cudaStream_t>(stream_);
        helper_.updateMemcpy(dst, const_cast<void*>(src), n, cudaMemcpyHostToDevice, helper_stream);
    }

    /**
     * Report memcpy helper error count since last reset.
     * @return Non-zero if any update/launch error was recorded.
     */
    [[nodiscard]] int memcpyErrorCount() override { return helper_.getErrorCount(); }

    /**
     * Mode A: copies already issued in @c memcpyAdd; nothing to flush.
     * Mode B: launch the pending batched memcpy.
     * @return true on success.
     */
    [[nodiscard]] bool memcpyLaunch() override
    {
        if(!helper_.useBatchedMemcpy())
        {
            return true;
        }
        cudaStream_t helper_stream = static_cast<cudaStream_t>(stream_);
        return helper_.launchBatchedMemcpy(helper_stream) == CUPHY_STATUS_SUCCESS;
    }

    /**
     * Record completion of the current launch on ring @p ring.
     * @param[in] ring Ring index into @c ev_.
     * @return true if @c cuEventRecord succeeded.
     */
    [[nodiscard]] bool eventRecord(const int ring) override
    {
        if(ring < 0 || static_cast<std::size_t>(ring) >= ev_.size())
        {
            return false;
        }
        return cuEventRecord(ev_[static_cast<std::size_t>(ring)], stream_) == CUDA_SUCCESS;
    }

    /**
     * Poll completion of the event for ring @p ring.
     * @param[in] ring Ring index into @c ev_.
     * @return true if the event has completed (@c CUDA_SUCCESS).
     */
    [[nodiscard]] bool eventQuery(const int ring) override
    {
        if(ring < 0 || static_cast<std::size_t>(ring) >= ev_.size())
        {
            return false;
        }
        return cuEventQuery(ev_[static_cast<std::size_t>(ring)]) == CUDA_SUCCESS;
    }

    /**
     * Block until the event for ring @p ring has completed.
     * @param[in] ring Ring index into @c ev_.
     * @return true if @c cuEventSynchronize succeeded.
     */
    [[nodiscard]] bool eventSynchronize(const int ring) override
    {
        if(ring < 0 || static_cast<std::size_t>(ring) >= ev_.size())
        {
            return false;
        }
        return cuEventSynchronize(ev_[static_cast<std::size_t>(ring)]) == CUDA_SUCCESS;
    }

    /**
     * Current wall-clock time for Mode B scheduling.
     * @return Nanoseconds since epoch (@c system_clock).
     */
    [[nodiscard]] int64_t nowNs() override
    {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::system_clock::now().time_since_epoch())
            .count();
    }

    /**
     * Sleep for Mode B target offset (real nanosleep).
     * Restarts on @c EINTR so @c commit_ring does not launch before the YAML offset.
     * @param[in] ns Duration to sleep in nanoseconds.
     */
    void sleepNs(const int64_t ns) override
    {
        if(ns <= 0)
        {
            return;
        }
        constexpr int64_t ns_per_sec{1'000'000'000LL};
        struct timespec ts  = {ns / ns_per_sec, ns % ns_per_sec};
        struct timespec rem{};
        while(nanosleep(&ts, &rem) != 0)
        {
            if(errno != EINTR)
            {
                return;
            }
            ts = rem;
        }
    }

private:
    cuphyBatchedMemcpyHelper helper_; //!< Host-to-device memcpy helper
    CUstream                 stream_{nullptr}; //!< Non-blocking stream for H2D + events
    CUcontext                ctx_{nullptr}; //!< CUDA context captured at createResources
    std::vector<CUevent>     ev_; //!< Per-ring completion events
};

} // namespace

std::unique_ptr<GpuTbCudaOps> GpuTbCudaOpsFactory::create(const MemcpyMode mode)
{
    return std::make_unique<DriverGpuTbCudaOps>(GPU_TB_MAX_STAGED, mode);
}
