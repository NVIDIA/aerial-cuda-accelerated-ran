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

#define TAG (NVLOG_TAG_BASE_CUPHY_DRIVER + 49) // "DRV.H2D_MGR"

#include <algorithm>

#include "pdsch_h2d_copy_manager.hpp"
#include "mps.hpp"
#include "nvlog.hpp"

PdschH2DCopyManager::PdschH2DCopyManager(null_object_t) noexcept
    : m_mpsCtx{nullptr}
    , m_useBatchedMemcpy{false}
    , m_batchedMemcpyHelpers{makeBatchedMemcpyHelpers(0, false)}
    , m_threadEnable{false}
    , m_copyWaitThNs{0}
{
}

PdschH2DCopyManager::PdschH2DCopyManager(MpsCtx*  mpsCtx,
                                         bool     useBatchedMemcpy,
                                         uint32_t copyWaitThNs,
                                         bool     threadEnable,
                                         uint32_t paceChunkBytes,
                                         uint32_t paceGapNs,
                                         uint16_t paceSlotMask)
    : m_mpsCtx(mpsCtx),
      m_useBatchedMemcpy(useBatchedMemcpy),
      m_batchedMemcpyHelpers{makeBatchedMemcpyHelpers(
          DL_MAX_CELLS_PER_SLOT,
          useBatchedMemcpy && (CUPHYDRIVER_PDSCH_USE_BATCHED_COPY == 1))},
      m_threadEnable(threadEnable),
      m_copyWaitThNs(copyWaitThNs)
{
    m_mpsCtx->setCtx();

    CUDA_CHECK(cudaStreamCreateWithPriority(&m_stream, cudaStreamNonBlocking, -4));

    for (int i = 0; i < MAX_PDSCH_TB_CPY_CUDA_EVENTS; i++)
    {
        CUDA_CHECK(cudaEventCreate(&m_startEvents[i]));
        CUDA_CHECK(cudaEventCreate(&m_completeEvents[i]));
    }

    std::fill(m_doneCurSlotIdx.begin(), m_doneCurSlotIdx.end(), -1);
    std::fill(m_cudaEventRecDone.begin(), m_cudaEventRecDone.end(), false);

    resetPreponeInfo();

    if (const cuphyCopyPacingCfg pace{paceChunkBytes, paceGapNs}; pace.enabled() && ((paceSlotMask & PDSCH_TB_H2D_PACE_SLOT_MASK_ALL) != 0U))
    {
        // Configured after setCtx() so the delay kernel handle belongs to the H2D stream's context.
        // Helpers start inactive: only submitTbCopies paces, per slot mask. The other
        // users of these helpers (legacy prepone paths) stay unpaced.
        bool paced = true;
        for (auto& helper : m_batchedMemcpyHelpers)
        {
            paced = helper.configurePacing(pace) && paced;
            helper.setPacingActive(false);
        }
        if (!paced)
        {
            // Never pace only some of the per-slot helpers.
            for (auto& helper : m_batchedMemcpyHelpers)
            {
                static_cast<void>(helper.configurePacing({}));
            }
        }
        m_paceSlotMask = paced ? static_cast<std::uint16_t>(paceSlotMask & PDSCH_TB_H2D_PACE_SLOT_MASK_ALL) : std::uint16_t{0};
        NVLOGC_FMT(TAG, "PDSCH TB H2D pacing: chunk {} B, gap {} ns, slot%10 mask 0x{:03x}, {}",
                   pace.chunkBytes, pace.gapNs, paceSlotMask & PDSCH_TB_H2D_PACE_SLOT_MASK_ALL,
                   paced ? "enabled" : "delay kernel unresolved (pacing disabled)");
    }
    else if ((paceChunkBytes != 0U) || (paceGapNs != 0U) || (paceSlotMask != 0U))
    {
        NVLOGW_FMT(TAG, "PDSCH TB H2D pacing disabled: chunk {} B, gap {} ns and slot%10 mask 0x{:03x} must all be non-zero",
                   paceChunkBytes, paceGapNs, paceSlotMask);
    }

    NVLOGD_FMT(TAG,
               "PdschH2DCopyManager: created — stream={} threadEnable={} "
               "useBatchedMemcpy={} copyWaitThNs={} maxEvents={}",
               static_cast<void*>(m_stream), m_threadEnable,
               m_useBatchedMemcpy, m_copyWaitThNs, MAX_PDSCH_TB_CPY_CUDA_EVENTS);
}

PdschH2DCopyManager::~PdschH2DCopyManager()
{
    NVLOGD_FMT(TAG,
               "PdschH2DCopyManager: destroying — stream={} threadEnable={}",
               static_cast<void*>(m_stream), m_threadEnable);

    // Stop and join the copy worker BEFORE tearing down CUDA stream/events.
    // The worker references those handles every loop iteration; detaching
    // (the prior behaviour) left it free to use destroyed handles → UAF.
    stopThread();

    try {
        for (int i = 0; i < MAX_PDSCH_TB_CPY_CUDA_EVENTS; i++)
        {
            // Null handles occur in the null-object construction path
            // (minimal PhyDriverCtx). cudaEventDestroy(nullptr) would return
            // cudaErrorInvalidResourceHandle and trigger spurious error logs.
            if (m_startEvents[i] != nullptr) {
                CUDA_CHECK(cudaEventDestroy(m_startEvents[i]));
            }
            if (m_completeEvents[i] != nullptr) {
                CUDA_CHECK(cudaEventDestroy(m_completeEvents[i]));
            }
        }
    } catch (const std::exception& e) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                   "EXCEPTION in cudaEventDestroy for H2D copy events: {}", e.what());
    }

    try {
        if (m_stream != nullptr) {
            cudaStreamDestroy(m_stream);
        }
    } catch (const std::exception& e) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                   "EXCEPTION in cudaStreamDestroy for H2D stream: {}", e.what());
    }
}

void PdschH2DCopyManager::setCtx()
{
    // Null-object instances have no MPS context — nothing to set.
    if (m_mpsCtx == nullptr) [[unlikely]] {
        return;
    }
    m_mpsCtx->setCtx();
}

void PdschH2DCopyManager::updateBatchedMemcpyInfo(uint8_t slot, void* dst, const void* src, std::size_t count)
{
    // Null-object instances have no CUDA stream; the helper's fallback path
    // would otherwise issue a real cudaMemcpyAsync on the default stream.
    if (m_stream == nullptr) [[unlikely]] {
        return;
    }
    // const_cast is safe: this is an H2D-only path (cudaMemcpyHostToDevice is
    // hardcoded below) and the downstream cudaMemcpyAsync signature already
    // takes `const void* src`. cuphyBatchedMemcpyHelper::updateMemcpy stores
    // src in std::vector<void*> purely as an internal forwarding mechanism —
    // it never writes through the pointer. If updateMemcpy is ever extended
    // to mutate src (or to support D2H/H2H copies that could), this cast
    // must be revisited.
    batchedMemcpyHelper(slot).updateMemcpy(dst, const_cast<void*>(src), count,
                                           cudaMemcpyHostToDevice, m_stream);
}

cuphyStatus_t PdschH2DCopyManager::performBatchedMemcpy(uint8_t slot)
{
    return batchedMemcpyHelper(slot).launchBatchedMemcpy(m_stream);
}

cuphyStatus_t PdschH2DCopyManager::submitTbCopies(uint8_t slot, std::span<const l1_tb_h2d_copy> copies)
{
    // Pacing (chunking + GPU gaps) is done by the batched memcpy helper; this only
    // selects whether this batch is paced and scopes that choice to this batch.
    // Both setPacingActive calls are no-ops when pacing is not configured.
    auto& helper = batchedMemcpyHelper(slot);
    helper.setPacingActive(((m_paceSlotMask >> (slot % PDSCH_TB_H2D_PACE_SLOT_PERIOD)) & 1U) != 0U);
    for (const auto& copy : copies)
    {
        updateBatchedMemcpyInfo(slot, copy.dst, copy.src, static_cast<std::size_t>(copy.len));
    }
    const cuphyStatus_t status = performBatchedMemcpy(slot);
    helper.setPacingActive(false);
    return status;
}

void PdschH2DCopyManager::resetBatchedMemcpyBatches(uint8_t slot)
{
    batchedMemcpyHelper(slot).reset();
}

void PdschH2DCopyManager::resetBatchedMemcpyBatches()
{
    for (auto& helper : m_batchedMemcpyHelpers)
    {
        helper.reset();
    }
}

void PdschH2DCopyManager::resetPreponeInfo()
{
    std::fill(m_preponeRing.begin(), m_preponeRing.end(), h2d_copy_prepone_info_t{});
}

void PdschH2DCopyManager::stopThread()
{
    if (!m_threadEnable)
    {
        return;
    }
    // Request cooperative cancellation via jthread's built-in stop_source,
    // then join. The worker observes st.stop_requested() on its next loop
    // iteration and returns; ~jthread()'s implicit request_stop + join is
    // therefore a no-op (idempotent — already stopped and joined here).
    m_copyThread.request_stop();
    try {
        if (m_copyThread.joinable()) {
            m_copyThread.join();
        }
    } catch (const std::exception& e) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                   "EXCEPTION joining H2D copy thread: {}", e.what());
    }
    m_threadEnable = false;
}
