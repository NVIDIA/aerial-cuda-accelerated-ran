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

#include "nvlog.hpp"

#define TAG (NVLOG_TAG_BASE_TEST_MAC + 4) // "MAC.SCF"

namespace
{

[[nodiscard]] int gpu_tb_ring_index(const uint16_t slot) noexcept
{
    return static_cast<int>(static_cast<unsigned>(slot) &
                            (static_cast<unsigned>(GPU_TB_RING_SIZE) - 1U));
}

} // namespace

GpuTbCopy::GpuTbCopy(std::optional<std::chrono::nanoseconds> offset_in,
                     std::unique_ptr<GpuTbCudaOps>           ops_in)
    : ops_(std::move(ops_in))
    , offset_(std::move(offset_in))
{
    if(!ops_)
    {
        NVLOGF_FMT(TAG, AERIAL_INVALID_PARAM_EVENT,
                   "GpuTbCopy: GpuTbCudaOps is null (driver or test stub factory failed)");
        return;
    }
    ops_->createResources(GPU_TB_RING_SIZE);
}

GpuTbCopy::~GpuTbCopy()
{
    if(ops_)
    {
        std::lock_guard lock(ops_mu_);
        ops_->destroyResources();
    }
}

void GpuTbCopy::warmup()
{
    std::lock_guard lock(ops_mu_);
    ops_->ensureContext();
    ops_->warmupRecordAndSync();
    ready_[0].store(false, std::memory_order_relaxed);
}

bool GpuTbCopy::wait_idle(const uint16_t slot)
{
    std::lock_guard lock(ops_mu_);
    ops_->ensureContext();
    const int  i        = gpu_tb_ring_index(slot);
    const int  ncopy    = copies_[i].load(std::memory_order_acquire);
    const bool ready    = ready_[i].load(std::memory_order_acquire);
    const bool query_ok = (ncopy > 0 && ready) ? ops_->eventQuery(i) : false;
    if(gpu_tb_ring_reuse({.ncopy = ncopy, .event_recorded = ready, .event_complete = query_ok}) !=
       GpuTbRingReuse::WaitEvent)
    {
        return true;
    }
    NVLOGW_FMT(TAG, "GPU_TB wait ring={} slot={} before reuse (H2D not complete)", i, slot);
    if(!ops_->eventSynchronize(i))
    {
        NVLOGE_FMT(TAG, AERIAL_CUDA_API_EVENT,
                   "GPU_TB eventSynchronize failed ring={} slot={}", i, slot);
        return false;
    }
    return true;
}

void GpuTbCopy::begin(const uint16_t slot)
{
    if(!wait_idle(slot))
    {
        return;
    }
    ring_ = gpu_tb_ring_index(slot);
    ready_[ring_].store(false, std::memory_order_relaxed);
    dropped_[ring_].store(false, std::memory_order_relaxed);
    copies_[ring_].store(0, std::memory_order_release);
    nstaged_[static_cast<std::size_t>(ring_)] = 0;
}

void GpuTbCopy::stage(void* const dst, const void* const src, const std::size_t n)
{
    std::size_t& nstaged = nstaged_[static_cast<std::size_t>(ring_)];
    if(nstaged >= GPU_TB_MAX_STAGED)
    {
        NVLOGE_FMT(TAG, AERIAL_CUDA_API_EVENT,
                   "GPU_TB stage overflow nstaged={} max={}", nstaged, GPU_TB_MAX_STAGED);
        dropped_[ring_].store(true, std::memory_order_release);
        return;
    }
    staged_[static_cast<std::size_t>(ring_)][nstaged] = {dst, src, n};
    nstaged++;
    copies_[ring_].fetch_add(1, std::memory_order_release);
}

void GpuTbCopy::commit(const std::optional<int64_t> t0)
{
    commit_ring(ring_, t0);
}

void GpuTbCopy::commit_slot(const uint16_t slot, const std::optional<int64_t> t0)
{
    commit_ring(gpu_tb_ring_index(slot), t0);
}

void GpuTbCopy::commit_ring(const int ring, const std::optional<int64_t> t0)
{
    const auto iring = static_cast<std::size_t>(ring);
    if(copies_[ring].load(std::memory_order_relaxed) == 0)
    {
        nstaged_[iring] = 0;
        return;
    }
    // Sleep before taking the CUDA lock so fapi_builder wait_idle/query is not blocked.
    if(offset_.has_value() && t0.has_value())
    {
        int64_t               now  = ops_->nowNs();
        const GpuTbLaunchPlan plan = plan_gpu_tb_launch(offset_, t0, now);
        if(plan.action == GpuTbLaunchAction::Skip)
        {
            std::lock_guard lock(ops_mu_);
            nstaged_[iring] = 0;
            ops_->memcpyReset();
            return;
        }
        if(plan.sleep_ns > 0)
        {
            ops_->sleepNs(plan.sleep_ns);
            now = ops_->nowNs();
        }
        if(now >= *t0 + GPU_TB_SLOT_TIME_BOUNDARY_NS)
        {
            NVLOGE_FMT(TAG, AERIAL_CUDA_API_EVENT, "GPU batched copy late vs next SLOT.ind; skip launch");
            std::lock_guard lock(ops_mu_);
            nstaged_[iring] = 0;
            ops_->memcpyReset();
            return;
        }
    }
    std::lock_guard lock(ops_mu_);
    ops_->ensureContext();
    ops_->memcpyReset();
    const std::size_t nstaged = nstaged_[iring];
    for(std::size_t i = 0; i < nstaged; i++)
    {
        const Staged& op = staged_[iring][i];
        ops_->memcpyAdd(op.dst, op.src, op.n);
    }
    nstaged_[iring] = 0;
    if(ops_->memcpyErrorCount() != 0)
    {
        NVLOGE_FMT(TAG, AERIAL_CUDA_API_EVENT,
                   "GPU_TB COPY_EVENT skip launch ring={} copies={} error_count={}",
                   ring, copies_[ring].load(std::memory_order_relaxed), ops_->memcpyErrorCount());
        ops_->memcpyReset();
        return;
    }
    if(!ops_->memcpyLaunch())
    {
        return;
    }
    const bool recorded = ops_->eventRecord(ring);
    ready_[ring].store(recorded, std::memory_order_release);
    NVLOGD_FMT(TAG, "GPU_TB COPY_EVENT ring={} copies={} ready={} offset_ns={}",
               ring, copies_[ring].load(std::memory_order_relaxed), recorded,
               offset_.has_value() ? offset_->count() : static_cast<int64_t>(-1));
}

bool GpuTbCopy::query(const uint16_t slot)
{
    const int i = gpu_tb_ring_index(slot);
    if(dropped_[i].load(std::memory_order_acquire))
    {
        return false;
    }
    const int ncopy = copies_[i].load(std::memory_order_acquire);
    if(ncopy == 0)
    {
        return true;
    }
    if(!ready_[i].load(std::memory_order_acquire))
    {
        return false;
    }
    std::lock_guard lock(ops_mu_);
    ops_->ensureContext();
    return ops_->eventQuery(i);
}
