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

#include <iostream>
#include <stdio.h>
#include <stdlib.h>
#include <fstream>
#include <string>
#include <filesystem>
#include <vector>
#include <algorithm>
#include <cmath>
#include <functional>
#include <unistd.h>  /* For SYS_xxx definitions */
#include <syscall.h> /* For SYS_xxx definitions */
#include <sched.h>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <cstring>
#include <memory>
#include <stdexcept>
#include "nvlog.hpp"


#include "cuda_profiler_api.h"
#include "cuphy.h"
#include "cuphy.hpp"
#include "cuphy_hdf5.hpp"
#include "util.hpp"

#include "datasets.hpp"
#include "pusch_rx_test.hpp"
#include "hdf5hpp.hpp"


#define OUTPUT_TB_FNAME ("outputBits")


template <typename T>
using ms = std::chrono::milliseconds;
template <typename T>
using us = std::chrono::microseconds;

namespace
{
// Junk for the host run outputs: as a float it reads 3.4e38 and as a CRC it is
// nonzero (a failure), so no checked result can match it by accident.
constexpr int RUN_OUTPUT_JUNK_BYTE = 0x7F;
} // namespace

PuschRunIntegrity::PuschRunIntegrity(DynApiDataset& dataset, cudaStream_t strm) :
    m_outputs(dataset.runOutputRegions())
{
    size_t total = 0;
    for(const auto& region : m_outputs)
    {
        if(region.addr == static_cast<void*>(dataset.DataOut.pTbCrcs))
        {
            m_tbCrcOffset = total;
            m_nTbCrcs     = region.bytes / sizeof(uint32_t);
        }
        total += region.bytes;
    }
    m_snapshot      = cuphy::buffer<uint8_t, cuphy::pinned_alloc>(total);
    m_decoySnapshot = cuphy::buffer<uint8_t, cuphy::pinned_alloc>(total);

    // Received samples, plus the ULPIA split's equalized samples and Ree inverses
    // (entries with no tensor are skipped).
    m_rx.reserve(dataset.tPrmDataRxVec.size() + dataset.tPrmXVec.size() + dataset.tPrmReeInvVec.size());
    for(const auto* tensors : {&dataset.tPrmDataRxVec, &dataset.tPrmXVec, &dataset.tPrmReeInvVec})
    {
        for(const auto& tensor : *tensors)
        {
            addSamples(tensor, strm);
        }
    }
    CUDA_CHECK_EXCEPTION(cudaStreamSynchronize(strm));
}

void PuschRunIntegrity::addSamples(const cuphyTensorPrm_t& tensor, cudaStream_t strm)
{
    if(tensor.pAddr == nullptr || tensor.desc == nullptr)
    {
        return;
    }
    size_t bytes = 0;
    if(CUPHY_STATUS_SUCCESS != cuphyGetTensorSizeInBytes(tensor.desc, &bytes) || bytes == 0)
    {
        throw std::runtime_error("PuschRunIntegrity: cannot size an input sample tensor");
    }
    RxSamples samples;
    samples.addr      = tensor.pAddr;
    samples.bytes     = bytes;
    samples.original  = cuphy::buffer<uint8_t, cuphy::device_alloc>(bytes);
    samples.scrambled = cuphy::buffer<uint8_t, cuphy::device_alloc>(bytes);
    const auto* src   = static_cast<const uint8_t*>(tensor.pAddr);
    CUDA_CHECK_EXCEPTION(cudaMemcpyAsync(samples.original.addr(), src, bytes, cudaMemcpyDeviceToDevice, strm));
    // The scrambled copy is the same samples rotated by 7919 (a prime) times 8
    // bytes, which keeps every element whole (4 or 8 bytes) but moves antenna,
    // symbol and PRB boundaries and the DMRS positions: the same statistics, but
    // nothing in it decodes to the slot's data. (A rotation by half the buffer
    // only swaps antennas, which still decodes.)
    const size_t shift = ((size_t{7919} * 8) % bytes) & ~size_t{7};
    if(shift == 0)
    {
        CUDA_CHECK_EXCEPTION(cudaMemsetAsync(samples.scrambled.addr(), 0x5A, bytes, strm));
    }
    else
    {
        CUDA_CHECK_EXCEPTION(cudaMemcpyAsync(samples.scrambled.addr(), src + shift, bytes - shift, cudaMemcpyDeviceToDevice, strm));
        CUDA_CHECK_EXCEPTION(cudaMemcpyAsync(samples.scrambled.addr() + (bytes - shift), src, shift, cudaMemcpyDeviceToDevice, strm));
    }
    m_rx.push_back(std::move(samples));
}

void PuschRunIntegrity::poisonOutputs()
{
    for(const auto& region : m_outputs)
    {
        memset(region.addr, RUN_OUTPUT_JUNK_BYTE, region.bytes);
    }
}

void PuschRunIntegrity::snapshotOutputs(cudaStream_t strm, Pass pass)
{
    uint8_t* dst    = (pass == Pass::DECOY) ? m_decoySnapshot.addr() : m_snapshot.addr();
    size_t   offset = 0;
    for(const auto& region : m_outputs)
    {
        CUDA_CHECK_EXCEPTION(cudaMemcpyAsync(dst + offset, region.addr, region.bytes, cudaMemcpyHostToHost, strm));
        offset += region.bytes;
    }
    ((pass == Pass::DECOY) ? m_decoySnapshotTaken : m_snapshotTaken) = true;
}

uint32_t PuschRunIntegrity::checkDecoyTbCrcs() const
{
    if(!m_decoySnapshotTaken || !m_snapshotTaken)
    {
        throw std::runtime_error("Run output check FAILED: the decoy or the validated pass took no snapshot");
    }
    uint32_t checked = 0;
    uint32_t decoded = 0;
    for(size_t tb = 0; tb < m_nTbCrcs; ++tb)
    {
        uint32_t validCrc = 0;
        uint32_t decoyCrc = 0;
        memcpy(&validCrc, m_snapshot.addr() + m_tbCrcOffset + tb * sizeof(uint32_t), sizeof(uint32_t));
        memcpy(&decoyCrc, m_decoySnapshot.addr() + m_tbCrcOffset + tb * sizeof(uint32_t), sizeof(uint32_t));
        if(validCrc != 0) // fails in the validated pass, or not reported: nothing to compare
        {
            continue;
        }
        ++checked;
        if(decoyCrc == 0)
        {
            ++decoded;
        }
    }
    if(decoded > 0)
    {
        throw std::runtime_error("Run output check FAILED: " + std::to_string(decoded) + " of the " + std::to_string(checked) +
                                 " TBs that pass their CRC also passed it in the decoy pass, run on scrambled samples, "
                                 "so they were not decoded from the samples");
    }
    return checked;
}

void PuschRunIntegrity::checkOutputsMatchSnapshot(const char* when) const
{
    if(!m_snapshotTaken)
    {
        throw std::runtime_error(std::string("Run output check FAILED (") + when + "): no snapshot was taken at the end of the last iteration");
    }
    size_t offset = 0;
    for(const auto& region : m_outputs)
    {
        const auto* now  = static_cast<const uint8_t*>(region.addr);
        const auto* then = m_snapshot.addr() + offset;
        const auto  diff = std::mismatch(now, now + region.bytes, then);
        if(diff.first != now + region.bytes)
        {
            throw std::runtime_error(std::string("Run output check FAILED (") + when + "): " + region.name +
                                     " changed after the last iteration's Run-P3 ended (first difference at byte " +
                                     std::to_string(diff.first - now) + " of " + std::to_string(region.bytes) + ")");
        }
        offset += region.bytes;
    }
}

void PuschRunIntegrity::scrambleRxSamples(cudaStream_t strm)
{
    for(auto& samples : m_rx)
    {
        CUDA_CHECK_EXCEPTION(cudaMemcpyAsync(samples.addr, samples.scrambled.addr(), samples.bytes, cudaMemcpyDeviceToDevice, strm));
    }
}

void PuschRunIntegrity::restoreRxSamples(cudaStream_t strm)
{
    for(auto& samples : m_rx)
    {
        CUDA_CHECK_EXCEPTION(cudaMemcpyAsync(samples.addr, samples.original.addr(), samples.bytes, cudaMemcpyDeviceToDevice, strm));
    }
}

PuschRxTest::PuschRxTest(std::string const& name, uint32_t nPuschRxInst, bool useCuCtxs, cudaStream_t& delayCuStrm, std::vector<int>& cuStrmPrios, bool& startSyncPt, std::mutex& cvStartSyncPtMutex, std::condition_variable& cvStartSyncPt, std::atomic<std::uint32_t>& atmSyncPtWaitCnt, std::vector<uint32_t>& mpsActiveThrdPcts, uint32_t harq_attempts, uint32_t ldpcLaunchMode, uint32_t nMaxLdpcHetConfigs, bool drmDebug, bool debug, bool debugEqualizer, bool useGreenCtxs, uint8_t nMaxTbPerNode, uint8_t openRanFunctionalSplitMode, uint8_t kernelSelMode, uint8_t uciKernelSelMode, uint32_t delayUs, uint32_t subSlotDelayUs, PuschRxTestOptions options) :
    m_name(name),
    m_nPuschRxInst(nPuschRxInst),
    m_useCuCtxs(useCuCtxs),
    m_useGreenCtxs(useGreenCtxs),
    m_cuCtxs(nPuschRxInst),
    m_wrkrThrds(nPuschRxInst),
    m_wrkrThrdMutexes(nPuschRxInst),
    m_startSyncPt(startSyncPt),
    m_cvStartSyncPtMutex(cvStartSyncPtMutex),
    m_cvStartSyncPt(cvStartSyncPt),
    m_atmSyncPtWaitCnt(atmSyncPtWaitCnt),
    m_eStartProcRecorded(false),
    m_mpsActiveThrdPcts(mpsActiveThrdPcts),
    m_ldpcLaunchMode(static_cast<cuphyPuschLdpcKernelLaunch_t>(ldpcLaunchMode)),
    m_nMaxLdpcHetConfigs(nMaxLdpcHetConfigs),
    m_nMaxTbPerNode(nMaxTbPerNode),
    m_useCbLdpc(options.useCbLdpc),
    m_earlySchCbDecodeMode(options.earlySchCbDecodeMode),
    m_debug(debug),
    m_enableNvProf(false),
    m_nIterations(0),
    m_descramblingOn(true),
    m_delayMs(0),
    m_sleepDurationUs(0),
    m_harqAttempts(harq_attempts),
    m_drmDebug(drmDebug),
    m_debugEqualizer(debugEqualizer),
    m_validateFrontend(options.validateFrontend),
    m_warmupSkipCount(options.warmupSkipCount),
    m_checkRunOutputs(options.checkRunOutputs),
    m_delayCuStrm(delayCuStrm),
    m_atmEndProcCnt(0),
    m_evtTmrsSetup(nPuschRxInst),
    m_evtTmrsRun(nPuschRxInst),
    m_elapsedEvtTimeUsSetup(nPuschRxInst),
    m_elapsedEvtTimeUsRun(nPuschRxInst),
    m_elapsedTimesUsSetup(nPuschRxInst),
    m_elapsedTimesUsRun(nPuschRxInst),
    m_openRanFunctionalSplitMode(openRanFunctionalSplitMode),
    m_kernelSelMode(kernelSelMode),
    m_uciKernelSelMode(uciKernelSelMode),
    m_delayUs(delayUs),
    m_subSlotDelayUs(subSlotDelayUs),
    m_timingSeriesRecords(nPuschRxInst),
    m_timingJsonPath(std::move(options.timingJsonPath)),
    m_dbgTimePts0(nPuschRxInst),
    m_dbgTimePts1(nPuschRxInst),
    m_dbgTimePts2(nPuschRxInst),
    m_outputFileNameVec(nPuschRxInst)
{
    // Create streams
    for(const int& cuStrmPrio : cuStrmPrios) 
    {
        m_cuphyStrms.emplace_back(cudaStreamNonBlocking, cuStrmPrio);
    }
    if(m_cuphyStrms.size() != nPuschRxInst)
    {
        std::string err = "Number of cuPHY stream priorities " + std::to_string(m_cuphyStrms.size()) + " do not match number of PUSCH instances " + std::to_string(nPuschRxInst);
        throw std::runtime_error(err);
    }

    // CUDA_CHECK(cudaEventCreateWithFlags(&m_eStartProc, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&m_eStartProc, cudaEventBlockingSync));
    CUDA_CHECK(cudaEventCreateWithFlags(&m_eEndProc, cudaEventBlockingSync));
}

PuschRxTest::~PuschRxTest()
{
    CUDA_CHECK_NO_THROW(cudaEventDestroy(m_eStartProc));
    CUDA_CHECK_NO_THROW(cudaEventDestroy(m_eEndProc));

    for(uint32_t instIdx = 0; instIdx < m_nPuschRxInst; ++instIdx)
    {
        if(m_useCuCtxs)
        {
            CU_CHECK(cuCtxDestroy(m_cuCtxs[instIdx]));
        }
    }
}

void PuschRxTest::Setup(uint32_t                               nIterations,
                        bool                                   enableNvProf,
                        int                                    descramblingOn,
                        uint32_t                               delayMs,
                        uint32_t                               sleepDurationUs,
                        std::vector<int> const&                cpuIds,
                        std::vector<int> const&                thrdSchdPolicies,
                        std::vector<int> const&                thrdPrios,
                        std::vector<int> const&                gpuIds,
                        std::vector<std::vector<std::string>>& inputFileNameVec,
                        std::vector<std::string>&              outputFileNameVec,
                        uint64_t                               procModeBmsk,
                        uint32_t                               fp16Mode,
                        std::string                            trtYamlInput,
                        const cuphy::cudaGreenContext&         greenCtx)

{
    if(nIterations == 0)
    {
        throw std::invalid_argument("PUSCH test requires at least one iteration");
    }

    // timing parameters
    m_nIterations     = nIterations;
    m_enableNvProf    = enableNvProf;
    m_delayMs         = delayMs;
    m_sleepDurationUs = sleepDurationUs;

    m_wrkrThrdSchdPolicies = thrdSchdPolicies;
    m_wrkrThrdPrios        = thrdPrios;

    m_cpuIds = cpuIds;
    m_gpuIds = gpuIds;

    m_eStartProcRecorded = false;
    m_atmEndProcCnt      = 0;
    for(auto& pipelineRecords : m_timingSeriesRecords)
    {
        pipelineRecords.clear();
    }

    //pipeline parameters
    m_descramblingOn    = descramblingOn;
    m_procModeBmsk      = procModeBmsk;
    m_fp16Mode          = fp16Mode;
    m_inputFileNameVec  = inputFileNameVec;
    m_outputFileNameVec = outputFileNameVec;

    // Allocate
    m_dbgStartTimePt.resize(m_nIterations);    
    for(uint32_t instIdx = 0; instIdx < m_nPuschRxInst; ++instIdx)
    {
        m_elapsedEvtTimeUsSetup[instIdx].resize(m_nIterations);
        m_elapsedEvtTimeUsRun[instIdx].resize(m_nIterations);
        m_elapsedTimesUsSetup[instIdx].resize(m_nIterations);
        m_elapsedTimesUsRun[instIdx].resize(m_nIterations);
        m_dbgTimePts0[instIdx].resize(m_nIterations);
        m_dbgTimePts1[instIdx].resize(m_nIterations);
        m_dbgTimePts2[instIdx].resize(m_nIterations);
    }
    
    // Open output file
    if(!m_outputFileNameVec[0].empty())
    {
        m_debugFile.reset(new hdf5hpp::hdf5_file(hdf5hpp::hdf5_file::create(m_outputFileNameVec[0].c_str())));
    }

    SpawnPipelineWrkrThrds(trtYamlInput, greenCtx);
}

void PuschRxTest::SpawnPipelineWrkrThrds(const std::string& trtYamlInput, const cuphy::cudaGreenContext& greenCtx)
{
    // Launch CPU worker threads which will wait for run condition
    uint32_t instIdx = 0;
    for(auto& wrkrThrd : m_wrkrThrds)
    {
        wrkrThrd = std::thread(&PuschRxTest::PipelineWrkrEntry,
                               this,
                               instIdx,
                               trtYamlInput,
                               std::cref(greenCtx));
        instIdx++;
    }
}

void PuschRxTest::runTest(uint32_t instIdx, uint32_t transmission, uint32_t iterIdx, cuphy::pusch_rx &puschRxPipe, StaticApiDataset &staticApiDataset, DynApiDataset &dynApiDataset, PuschRunIntegrity *runIntegrity, bool decoy)
{
    cuphy::stream& cuphyStrm      = m_cuphyStrms[instIdx];
    cudaStream_t cuStrm           = cuphyStrm.handle();
    auto& evtTmrSetup             = m_evtTmrsSetup[instIdx];
    auto& evtTmrRun               = m_evtTmrsRun[instIdx];
    auto& elapsedEvtTimeUsSetup   = m_elapsedEvtTimeUsSetup[instIdx][iterIdx];
    auto& elapsedEvtTimeUsRun     = m_elapsedEvtTimeUsRun[instIdx][iterIdx]; 

    std::array<TimePoint, PUSCH_SETUP_MAX_PHASES> timePtStartSetup, timePtStopSetup;
    std::array<TimePoint, PUSCH_RUN_MAX_PHASES> timePtStartRun, timePtStopRun;
    duration<float, std::micro> elpasedTimeDurationUs;    

    auto& elapsedTimeUsSetup = m_elapsedTimesUsSetup[instIdx][iterIdx];
    auto& elapsedTimeUsRun   = m_elapsedTimesUsRun[instIdx][iterIdx];
    
    // dummy settings (updated when batching and multi-slot processing added)
    uint64_t procModeBmsk0 = 0; // unused         
    cuphyPuschBatchPrmHndl_t batchPrmHndl0 = nullptr;

    //-------------------------------------------------------------------
    // setup pipeline - phase 1
    cuphyPuschSetupPhase_t puschSetupPhase = PUSCH_SETUP_PHASE_1;
    dynApiDataset.puschDynPrm.setupPhase = puschSetupPhase;

    evtTmrSetup[puschSetupPhase].record_begin(cuStrm);

    timePtStartSetup[puschSetupPhase] = Clock::now();
    puschRxPipe.setup(dynApiDataset.puschDynPrm, batchPrmHndl0);
    timePtStopSetup[puschSetupPhase] = Clock::now();

    evtTmrSetup[puschSetupPhase].record_end(cuStrm);

#if 0    
    //-------------------------------------------------------------------    
    // Allocate HARQ buffers based on the calculated requirements from setupPhase 1
    // @todo: for first transmission, this results in a memory allocation on host and device side
    // consider moving this section out of critical path by pre-allocating
    if (transmission == 0)
    {
        m_harqBuffers.clear();
        m_harqBuffers.resize(dynApiDataset.DataOut.totNumTbs); 
    }
    
    // Reuse previously allocated HARQ buffers for retransmissions
    for (int k=0; k<dynApiDataset.DataOut.totNumTbs; k++)
    {
        if (transmission == 0)
        {
            m_harqBuffers[k] = std::move(cuphy::buffer<uint8_t, cuphy::device_alloc>(dynApiDataset.DataOut.h_harqBufferSizeInBytes[k]));
            // Make sure punctured LLRs are set to zero
            CUDA_CHECK(cudaMemsetAsync(m_harqBuffers[k].addr(), 0, dynApiDataset.DataOut.h_harqBufferSizeInBytes[k], cuStrm));
            // printf("tb[%d] allocated HARQ buffer of size %lu at %p\n", k, dynApiDataset.DataOut.h_harqBufferSizeInBytes[k], m_harqBuffers[k].addr());
        }                
        dynApiDataset.DataInOut.pHarqBuffersInOut[k] = m_harqBuffers[k].addr();
    }
#endif    
    
    //-------------------------------------------------------------------
    // setup pipeline - phase 2
    puschSetupPhase = PUSCH_SETUP_PHASE_2;
    dynApiDataset.puschDynPrm.setupPhase = puschSetupPhase;

    evtTmrSetup[puschSetupPhase].record_begin(cuStrm);

    timePtStartSetup[puschSetupPhase] = Clock::now(); 
    puschRxPipe.setup(dynApiDataset.puschDynPrm, batchPrmHndl0);
    timePtStopSetup[puschSetupPhase] = Clock::now();
    evtTmrSetup[puschSetupPhase].record_end(cuStrm);

    // Outside the timed windows: the slot's samples arrive only after setup, as
    // in cuphydriver (see PuschRunIntegrity). A decoy pass keeps the scrambled ones.
    if(runIntegrity != nullptr && !decoy)
    {
        runIntegrity->restoreRxSamples(cuStrm);
    }
    
    //-------------------------------------------------------------------
    // Run Pipeline - sub-slot processing phase
    cuphyPuschRunPhase_t puschRunPhase = PUSCH_RUN_SUB_SLOT_PROC;
    evtTmrRun[puschRunPhase].record_begin(cuStrm);

    timePtStartRun[puschRunPhase] = Clock::now();
    puschRxPipe.run(puschRunPhase);
    timePtStopRun[puschRunPhase] = Clock::now();

    // With --check-run-outputs, Run-P1 ends when the library's sub-slot work has
    // completed, on whichever stream it ran: the library records
    // subSlotCompletedEvent after copying the early-HARQ results to the host.
    // Waiting on an event that was never recorded (no sub-slot work) returns at once.
    if(runIntegrity != nullptr && staticApiDataset.puschStatPrms.subSlotCompletedEvent != nullptr)
    {
        CUDA_CHECK_EXCEPTION(cudaStreamWaitEvent(cuStrm, staticApiDataset.puschStatPrms.subSlotCompletedEvent, 0));
    }

    // printf("%s Pipeline[%d]: End processing\n", m_name.c_str(), instIdx);
    evtTmrRun[puschRunPhase].record_end(cuStrm);
    
    // copy early-HARQ results
    if(dynApiDataset.DataOut.isEarlyHarqPresent == 1)
    {
        if (staticApiDataset.puschStatPrms.openRanFunctionalSplitOption!=PUSCH_ULPIA)
        {
            CUDA_CHECK_EXCEPTION(cudaMemcpyAsync(dynApiDataset.evalHarqDetectionStatus, dynApiDataset.DataOut.HarqDetectionStatus, dynApiDataset.totNumUes, cudaMemcpyHostToHost, cuStrm));
            CUDA_CHECK_EXCEPTION(cudaMemcpyAsync(dynApiDataset.evalUciCrcFlags, dynApiDataset.DataOut.pUciCrcFlags, dynApiDataset.nUciSegs, cudaMemcpyHostToHost, cuStrm));
            CUDA_CHECK_EXCEPTION(cudaMemcpyAsync(dynApiDataset.evalPreEqSinrEhq, dynApiDataset.DataOut.pSinrPreEq, sizeof(float)*dynApiDataset.cellGrpDynPrm.nUes, cudaMemcpyHostToHost, cuStrm));
            CUDA_CHECK_EXCEPTION(cudaMemcpyAsync(dynApiDataset.evalRsrpEhq, dynApiDataset.DataOut.pRsrp, sizeof(float)*dynApiDataset.cellGrpDynPrm.nUes, cudaMemcpyHostToHost, cuStrm));
            CUDA_CHECK_EXCEPTION(cudaMemcpyAsync(dynApiDataset.evalRssiEhq, dynApiDataset.DataOut.pRssi, sizeof(float)*dynApiDataset.cellGrpDynPrm.nUeGrps, cudaMemcpyHostToHost, cuStrm));
        }

        CUDA_CHECK_EXCEPTION(cudaMemcpyAsync(dynApiDataset.evalUciPayloads, dynApiDataset.DataOut.pUciPayloads, dynApiDataset.nUciPayloadBytes, cudaMemcpyHostToHost, cuStrm));
    }

    //-------------------------------------------------------------------
    // Run Pipeline - full-slot processing phase
    puschRunPhase = PUSCH_RUN_FULL_SLOT_PROC;
    evtTmrRun[puschRunPhase].record_begin(cuStrm);

    timePtStartRun[puschRunPhase] = Clock::now();
    puschRxPipe.run(puschRunPhase);
#if 0 // For local testing to force a change in the workCancel condition (host pinned memory location) after the graph has been launched; sleep delays were set experimentally for the yaml/config tested
    if (iterIdx == 1) {
        //std::this_thread::sleep_for(std::chrono::microseconds(1200)); // 1st DGL runs, 2nd and 3rd don't
        std::this_thread::sleep_for(std::chrono::microseconds(1500)); // 1st and 2nd DGL run but 3rd one doesn't for my in flux case
        staticApiDataset.setWorkCancelValue((uint8_t)1);
    } else if (iterIdx > 1) {
        staticApiDataset.setWorkCancelValue((uint8_t)0);
    }
#endif
    timePtStopRun[puschRunPhase] = Clock::now();

    // printf("%s Pipeline[%d]: End processing\n", m_name.c_str(), instIdx);
    evtTmrRun[puschRunPhase].record_end(cuStrm);
    //-------------------------------------------------------------------

    // Run Pipeline - D2H mem copy of full-slot processing phase
    puschRunPhase = PUSCH_RUN_FULL_SLOT_COPY;
    evtTmrRun[puschRunPhase].record_begin(cuStrm);

    timePtStartRun[puschRunPhase] = Clock::now();
    puschRxPipe.run(puschRunPhase);
    timePtStopRun[puschRunPhase] = Clock::now();

    // printf("%s Pipeline[%d]: End processing\n", m_name.c_str(), instIdx);
    evtTmrRun[puschRunPhase].record_end(cuStrm);
    //-------------------------------------------------------------------

    // Outside the timed windows: what the last iteration's host outputs hold when
    // its Run-P3 ends, for the decoy and the validated pass. Validation later
    // requires the outputs to still match the validated pass's snapshot.
    if(runIntegrity != nullptr && iterIdx + 1 == m_nIterations)
    {
        runIntegrity->snapshotOutputs(cuStrm, decoy ? PuschRunIntegrity::Pass::DECOY : PuschRunIntegrity::Pass::VALIDATED);
    }

    // Some updates including potentially expensive atomic increment before GPU completes
    m_atmEndProcCnt++;
    uint32_t tstCnt = m_nPuschRxInst;
    uint32_t newCnt = 0;
    m_dbgTimePts2[instIdx][iterIdx] = timePtStartRun[PUSCH_RUN_SUB_SLOT_PROC];

    evtTmrSetup[PUSCH_SETUP_PHASE_1].synchronize();
    evtTmrSetup[PUSCH_SETUP_PHASE_2].synchronize();
    evtTmrRun[PUSCH_RUN_SUB_SLOT_PROC].synchronize();
    evtTmrRun[PUSCH_RUN_FULL_SLOT_PROC].synchronize();
    evtTmrRun[PUSCH_RUN_FULL_SLOT_COPY].synchronize();
    cuphyStrm.synchronize();
    
    if(m_kernelSelMode != PUSCH_ALL || m_uciKernelSelMode != PUSCH_UCI_ALL)
    {
        // Measure UCI-on-PUSCH completion time (from full-slot run start to UCI completion)
        float uciOnPuschElapsedMs = 0.0f;
        CUDA_CHECK_EXCEPTION(cudaEventElapsedTime(&uciOnPuschElapsedMs,
                          evtTmrRun[PUSCH_RUN_FULL_SLOT_PROC].begin_event_handle(),
                          staticApiDataset.puschStatPrms.uciOnPuschCompletedEvent));
        float uciOnPuschElapsedUs = uciOnPuschElapsedMs * 1000.0f;
    
        NVLOGD_FMT(NVLOG_PUSCH, "UCI-on-PUSCH execution time {}us", uciOnPuschElapsedUs);
    }

    // timePtStopRun = Clock::now();          // ?? try wall clock here too

    //------------------------------------------------------------------
    // Record an event at the end of last pipeline completion
    // m_atmEndProcCnt.compare_exchange_strong(tstCnt, newCnt)) returns true if (tstCnt == m_atmEndProcCnt)
    // if (tstCnt != m_atmEndProcCnt) => tstCnt = m_atmEndProcCnt
    // if (tstCnt == m_atmEndProcCnt) => m_atmEndProcCnt = newCnt
    if(m_atmEndProcCnt.compare_exchange_strong(tstCnt, newCnt))
    {
#if 0
        CUDA_CHECK(cudaEventRecord(m_eEndProc, cuStrm));

        printf("%s Pipeline[%d]: End processing recorded, profile end time (wall clock) %lu\n",
            m_name.c_str(),
            instIdx,
            std::chrono::duration_cast<std::chrono::microseconds>(m_stopTimePts[instIdx].time_since_epoch()).count());
#endif            
    }
    uint32_t atmEndProcCnt = m_atmEndProcCnt.load();

    elapsedEvtTimeUsSetup[PUSCH_SETUP_PHASE_1] = evtTmrSetup[PUSCH_SETUP_PHASE_1].elapsed_time_ms()*1000;
    elapsedEvtTimeUsSetup[PUSCH_SETUP_PHASE_2] = evtTmrSetup[PUSCH_SETUP_PHASE_2].elapsed_time_ms()*1000;
    
    elapsedEvtTimeUsRun[PUSCH_RUN_SUB_SLOT_PROC] = evtTmrRun[PUSCH_RUN_SUB_SLOT_PROC].elapsed_time_ms()*1000;
    elapsedEvtTimeUsRun[PUSCH_RUN_FULL_SLOT_PROC]  = evtTmrRun[PUSCH_RUN_FULL_SLOT_PROC].elapsed_time_ms()*1000;
    elapsedEvtTimeUsRun[PUSCH_RUN_FULL_SLOT_COPY]  = evtTmrRun[PUSCH_RUN_FULL_SLOT_COPY].elapsed_time_ms()*1000;

    elpasedTimeDurationUs = timePtStopSetup[PUSCH_SETUP_PHASE_1] - timePtStartSetup[PUSCH_SETUP_PHASE_1];
    elapsedTimeUsSetup[PUSCH_SETUP_PHASE_1] = elpasedTimeDurationUs.count();
    elpasedTimeDurationUs = timePtStopSetup[PUSCH_SETUP_PHASE_2] - timePtStartSetup[PUSCH_SETUP_PHASE_2];
    elapsedTimeUsSetup[PUSCH_SETUP_PHASE_2] = elpasedTimeDurationUs.count();

    elpasedTimeDurationUs = timePtStopRun[PUSCH_RUN_SUB_SLOT_PROC] - timePtStartRun[PUSCH_RUN_SUB_SLOT_PROC];
    elapsedTimeUsRun[PUSCH_RUN_SUB_SLOT_PROC] = elpasedTimeDurationUs.count();
    elpasedTimeDurationUs = timePtStopRun[PUSCH_RUN_FULL_SLOT_PROC] - timePtStartRun[PUSCH_RUN_FULL_SLOT_PROC];
    elapsedTimeUsRun[PUSCH_RUN_FULL_SLOT_PROC] = elpasedTimeDurationUs.count();
    elpasedTimeDurationUs = timePtStopRun[PUSCH_RUN_FULL_SLOT_COPY] - timePtStartRun[PUSCH_RUN_FULL_SLOT_COPY];
    elapsedTimeUsRun[PUSCH_RUN_FULL_SLOT_COPY] = elpasedTimeDurationUs.count();
}

void PuschRxTest::PipelineWrkrEntry(uint32_t instIdx, const std::string& trtYamlInput, const cuphy::cudaGreenContext& puschGreenCtx)
{
    try
    {
        int gpuId = m_gpuIds[instIdx];

        //------------------------------------------------------------------
        // Create and bind CUDA sub-context to current pipeline worker thread
        if(m_useCuCtxs)
        {
            {
                std::lock_guard<std::mutex> mpsActiveThrdPctEnvVarMutexGuard(m_mpsActiveThrdPctEnvVarMutex);

    #if 0
                setenv("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", std::to_string(m_mpsActiveThrdPcts[instIdx]).c_str(), true);
                char* pMpsActiveThrdPcts = getenv("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE");
                if(nullptr != pMpsActiveThrdPcts) printf("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE: %s\n", pMpsActiveThrdPcts);
    #elif 1
                char* pMpsServerPid = getenv("MPS_SERVER_PID");
                if(nullptr != pMpsServerPid) printf("MPS_SERVER_PID: %s\n", pMpsServerPid);

                std::string cmd = "echo set_active_thread_percentage " + std::string(pMpsServerPid) + " " + std::to_string(m_mpsActiveThrdPcts[instIdx]) + " | nvidia-cuda-mps-control";
                printf("PuschRx Pipeline[%d]: command %s\n", instIdx, cmd.c_str());

                if(0 != system(cmd.c_str())) printf("Error in setting active thread percentage\n");
    #endif

                int deviceCount = 0;
                CUDA_CHECK(cudaGetDeviceCount(&deviceCount));

                CUdevice device;
                CU_CHECK(cuDeviceGet(&device, gpuId));

                int smCount = 0;
                CU_CHECK(cuDeviceGetAttribute(&smCount, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device));

                printf("PuschRx Pipeline[%d]: GPU ordinal %d (gpuId %d, gpuCount %d), SM usage %d\n", instIdx, static_cast<int>(device), gpuId, deviceCount, smCount);

#if CUDA_VERSION >= 13000
                CUctxCreateParams params{};
                CU_CHECK(cuCtxCreate(&m_cuCtxs[instIdx], &params, CU_CTX_SCHED_AUTO | CU_CTX_MAP_HOST, device));
#else
                CU_CHECK(cuCtxCreate(&m_cuCtxs[instIdx], CU_CTX_SCHED_AUTO | CU_CTX_MAP_HOST, device));
#endif
                CU_CHECK(cuCtxSetCurrent(m_cuCtxs[instIdx]));
            }
        }

        //------------------------------------------------------------------
        int cpuId  = m_cpuIds[instIdx];
        int policy = m_wrkrThrdSchdPolicies[instIdx]; // SCHED_FIFO // SCHED_RR
        int prio   = m_wrkrThrdPrios[instIdx];

        // Bump up prio
        pid_t       pid = (pid_t)syscall(SYS_gettid);
        sched_param schdPrm;
        schdPrm.sched_priority = prio;

        // pid_t pid = (pid_t) syscall(SYS_gettid);
        int schdSetRet = sched_setscheduler(pid, policy, &schdPrm);
        if(0 == schdSetRet)
        {
            printf("%s Pipeline[%d]: pid %d policy %d prio %d\n", m_name.c_str(), instIdx, pid, policy, prio);
        }
        else
        {
            printf("%s Pipeline[%d]: Failed to set scheduling algo pid %d, prio %d, return code %d: err %s\n",
                m_name.c_str(),
                instIdx,
                pid,
                prio,
                schdSetRet,
                strerror(errno));
        }

        //------------------------------------------------------------------
        // Set thread affinity to specified CPU

        cpu_set_t cpuSet;
        CPU_ZERO(&cpuSet);
        CPU_SET(cpuId, &cpuSet);
        // printf("%s Pipeline[%d]: setting affinity of pipeline %d (pid %d) to CPU Id %d\n", m_name.c_str(), instIdx, pid, cpuId);

        int affinitySetRet = sched_setaffinity(pid, sizeof(cpuSet), &cpuSet);
        if(0 == affinitySetRet)
        {
            printf("%s Pipeline[%d]: pid %d set affinity to CPU %d\n", m_name.c_str(), instIdx, pid, cpuId);
        }
        else
        {
            printf("%s Pipeline[%d]: failed to set affinity pid %d to CPU %d, return code %d err %s\n",
                m_name.c_str(),
                instIdx,
                pid,
                cpuId,
                affinitySetRet,
                strerror(errno));
        }

        // Make sure no cudaSetDevice call happens *after* the puschGreenCtx.bind() is called, because the cudaSetDevice binds the primary context to the calling thread.
        CUDA_CHECK(cudaSetDevice(gpuId));

        if(m_useGreenCtxs)
        {
#if CUDA_VERSION >= 12040
            puschGreenCtx.bind();
            printf("%s Pipeline[%d]: green context will have access to %d SMs.\n", m_name.c_str(), instIdx, puschGreenCtx.getSmCount());
#endif
        }


        //------------------------------------------------------------------
        // Load datasets from h5 file
        cuphy::stream& cuphyStrm = m_cuphyStrms[instIdx];
        cudaStream_t cuStrm = cuphyStrm.handle();
        StaticApiDataset staticApiDataset(m_inputFileNameVec[0], cuStrm, m_outputFileNameVec[instIdx], m_descramblingOn, 0, true, nullptr, m_ldpcLaunchMode, m_openRanFunctionalSplitMode, m_kernelSelMode, m_uciKernelSelMode, m_delayUs, m_subSlotDelayUs);
        staticApiDataset.puschStatPrms.nMaxLdpcHetConfigs = m_nMaxLdpcHetConfigs;
        staticApiDataset.puschStatPrms.nMaxTbPerNode = m_nMaxTbPerNode;
        staticApiDataset.puschStatPrms.useCbLdpcDecoder = m_useCbLdpc;
        staticApiDataset.puschStatPrms.earlySchCbDecodeMode = m_earlySchCbDecodeMode;
        CUDA_CHECK(cudaStreamSynchronize(cuStrm));
        
        if (not trtYamlInput.empty()) {
            if (not std::filesystem::exists(trtYamlInput)) {
                NVLOGE_FMT(NVLOG_PUSCH,
                           AERIAL_CUPHY_EVENT,
                           "Chest factory YAML config file:{} - no such file",
                           trtYamlInput);
            }
            else
            {
                NVLOGC_FMT(NVLOG_PUSCH, "Chest factory YAML config file:{}, size {}", trtYamlInput, trtYamlInput.size());
                staticApiDataset.puschStatPrms.puschrxChestFactorySettingsFilename = trtYamlInput.c_str();
            }
        }

        //------------------------------------------------------------------
        // Create PuschRx pipeline

        staticApiDataset.puschStatPrms.enableDebugEqOutput = (m_debugEqualizer) ? 1 : 0;
        cuphy::pusch_rx puschRxPipe(staticApiDataset.puschStatPrms, cuStrm);

        //------------------------------------------------------------------
        // Wait for syncpoint
        {
            printf("%s Pipeline[%d]: Wait for start-sync point\n", m_name.c_str(), instIdx);
            m_atmSyncPtWaitCnt++;
            std::unique_lock<std::mutex> cvStartSyncPtMutexLock(m_cvStartSyncPtMutex);
            m_cvStartSyncPt.wait(cvStartSyncPtMutexLock, [this] { return m_startSyncPt; });
        }
        printf("%s Pipeline[%d]: start-syncpoint hit\n", m_name.c_str(), instIdx);

        if(m_enableNvProf)
        {
            cudaProfilerStart();
        }

        //--------------------------------------------------------------------------
        // Setup and run pipeline tests
        size_t numSlots = m_inputFileNameVec.size();

        for (uint32_t transmissions = 0; transmissions < m_harqAttempts; transmissions++)
        {
            for (uint32_t slotIdx = 0; slotIdx < numSlots; slotIdx++)
            {
                int filenameLen = m_inputFileNameVec[slotIdx][instIdx].length();
                if (transmissions != 0) m_inputFileNameVec[slotIdx][instIdx][filenameLen-6]='0'+transmissions;
                std::cout << "PuschRx Pipeline[" << instIdx << "]: For transmission " << transmissions+1 << " using filename " << m_inputFileNameVec[slotIdx][instIdx] << std::endl;

                //-------------------------------------------------------------------
                // Setup datasets
                DynApiDataset dynApiDataset(m_inputFileNameVec[slotIdx], cuStrm, m_procModeBmsk, true, m_fp16Mode, 0, m_drmDebug, m_openRanFunctionalSplitMode);
                EvalDataset   evalDataset(m_inputFileNameVec[slotIdx], cuStrm, 0, m_drmDebug);
                std::unique_ptr<PuschRunIntegrity> runIntegrity;
                if(m_checkRunOutputs)
                {
                    runIntegrity = std::make_unique<PuschRunIntegrity>(dynApiDataset, cuStrm);
                }
                //-------------------------------------------------------------------
                // Pre-allocate HARQ buffers based on the calculated requirements from setupPhase 1
                // Note: to avoid HARQ buffer allocation in critical path (requires memory allocation on host and device side) invoke a dummy
                // PUSCH_SETUP_PHASE_1 and pre-allocate
                
                if (transmissions == 0)
                {
                    m_foCompensationBuffer.clear();
                    m_foCompensationBuffer.resize(dynApiDataset.cellGrpDynPrm.nUes);
                }
                
                for (int k=0; k < dynApiDataset.cellGrpDynPrm.nUes; k++)
                {
                    if (transmissions == 0)
                    { 
                        m_foCompensationBuffer[k] = std::move(cuphy::buffer<float, cuphy::device_alloc>(2));
                        CUDA_CHECK(cudaMemsetAsync(m_foCompensationBuffer[k].addr(), 0, 2*sizeof(float), cuStrm));
                    }
                    dynApiDataset.DataInOut.pFoCompensationBuffersInOut[k] = m_foCompensationBuffer[k].addr();
                }
                    
                // With --check-run-outputs, setup never sees the slot's samples, this call included
                if(runIntegrity)
                {
                    runIntegrity->scrambleRxSamples(cuStrm);
                    cuphyStrm.synchronize();
                }

                // Dummy call to setup pipeline - phase 1 to pre-allocate HARQ buffer
                dynApiDataset.puschDynPrm.setupPhase = PUSCH_SETUP_PHASE_1;
                cuphyStatus_t s = puschRxPipe.setup(dynApiDataset.puschDynPrm, nullptr);
                if(CUPHY_STATUS_SUCCESS != s)
                {
                    if((dynApiDataset.puschDynPrm.pStatusOut->status == cuphyPuschStatusType_t::CUPHY_PUSCH_STATUS_UNSUPPORTED_MAX_ER_PER_CB)||(dynApiDataset.puschDynPrm.pStatusOut->status == cuphyPuschStatusType_t::CUPHY_PUSCH_STATUS_TBSIZE_MISMATCH))
                    {
                        // only for cuPHY unit test purpose
                        printf("Cell # 0 : TbIdx: 0 Metric - Block Error Rate      : 1.0000 (Error CBs 1, Mismatched CBs 0, MismatchedCRC CBs 0, Total CBs 1)\n");
                        printf("Cell # 0 :          Metric - TB CRC Error      :(MismatchedCRC TBs 0, Total TBs 1)\n");
                        return;
                    }
                }

                // Allocate HARQ buffers based on the calculated requirements from setupPhase 1
                if (transmissions == 0)
                {
                    m_harqBuffers.clear();
                    m_harqBuffers.resize(dynApiDataset.cellGrpDynPrm.nUes);
                }

                // Reuse previously allocated HARQ buffers for retransmissions
                for (int k=0; k < dynApiDataset.cellGrpDynPrm.nUes; k++)
                {
                    if (transmissions == 0)
                    {
                        m_harqBuffers[k] = std::move(cuphy::buffer<uint8_t, cuphy::device_alloc>(dynApiDataset.DataOut.h_harqBufferSizeInBytes[k]));
                        // printf("TB[%d] HARQ buffer address: %p size %d bytes\n", k, m_harqBuffers[k].addr(), dynApiDataset.DataOut.h_harqBufferSizeInBytes[k]);

                        // For 1st transmission invalidate the entire HARQ buffer to test if its correctly initialized internally in cuPHY
                        if(dynApiDataset.uePrmsVec[k].ndi)
                        {
                            CUDA_CHECK(cudaMemsetAsync(m_harqBuffers[k].addr(), 0xFF, dynApiDataset.DataOut.h_harqBufferSizeInBytes[k], cuStrm));
                        }
                    }
                    dynApiDataset.DataInOut.pHarqBuffersInOut[k] = m_harqBuffers[k].addr();
                }

                // With --check-run-outputs: state that legitimately carries over
                // from slot to slot, i.e., the weighted-average CFO buffers and,
                // for retransmissions (ndi=0), the soft-combining HARQ buffers.
                // It is saved before the decoy pass and restored after it, so the
                // decoy changes nothing the validated pass may read. The decoy
                // starts from zeroed ndi=0 HARQ buffers, so it cannot decode from
                // the soft bits of earlier transmissions either.
                struct CarriedState
                {
                    void*  addr;
                    size_t bytes;
                    bool   harq;
                };
                std::vector<CarriedState> carriedState;
                for (int k=0; runIntegrity && k < dynApiDataset.cellGrpDynPrm.nUes; k++)
                {
                    carriedState.push_back({m_foCompensationBuffer[k].addr(), 2 * sizeof(float), false});
                    if(!dynApiDataset.uePrmsVec[k].ndi && dynApiDataset.DataOut.h_harqBufferSizeInBytes[k] > 0)
                    {
                        carriedState.push_back({m_harqBuffers[k].addr(), dynApiDataset.DataOut.h_harqBufferSizeInBytes[k], true});
                    }
                }
                size_t carriedStateBytes = 0;
                for(const auto& region : carriedState)
                {
                    carriedStateBytes += region.bytes;
                }
                cuphy::buffer<uint8_t, cuphy::device_alloc> carriedStateBackup;
                if(carriedStateBytes > 0)
                {
                    carriedStateBackup = cuphy::buffer<uint8_t, cuphy::device_alloc>(carriedStateBytes);
                }
                auto copyCarriedState = [&](bool save) {
                    size_t offset = 0;
                    for(const auto& region : carriedState)
                    {
                        uint8_t* backup = carriedStateBackup.addr() + offset;
                        CUDA_CHECK_EXCEPTION(cudaMemcpyAsync(save ? backup : region.addr, save ? region.addr : backup, region.bytes, cudaMemcpyDeviceToDevice, cuStrm));
                        if(save && region.harq)
                        {
                            CUDA_CHECK_EXCEPTION(cudaMemsetAsync(region.addr, 0, region.bytes, cuStrm));
                        }
                        offset += region.bytes;
                    }
                    cuphyStrm.synchronize();
                };

                cuphyStrm.synchronize();

                //------------------------------------------------------------------
                // m_nIterations timed passes. With --check-run-outputs, also a
                // decoy pass on the scrambled samples just before the last one;
                // it reuses the last pass's index, so the validated pass
                // overwrites its timing (see PuschRunIntegrity).
                const uint32_t nPasses = runIntegrity ? (m_nIterations + 1) : m_nIterations;
                for(uint32_t pass = 0; pass < nPasses; ++pass)
                {
                    const bool     decoy = runIntegrity && (pass + 1 == m_nIterations);
                    const uint32_t i     = std::min(pass, m_nIterations - 1);

                    // Outside the timed windows: junk in the host run outputs, and
                    // the scrambled samples until setup has finished.
                    if(runIntegrity)
                    {
                        runIntegrity->poisonOutputs();
                        runIntegrity->scrambleRxSamples(cuStrm);
                        cuphyStrm.synchronize();
                    }
                    if(decoy)
                    {
                        copyCarriedState(true);
                    }

                    //------------------------------------------------------------------
                    // First pipeline instance special handling to synchronize multiple pipelines
                    if(0 == instIdx)
                    {
                        // Sync whole GPU and start clean
                        CUDA_CHECK(cudaDeviceSynchronize());

                        // Launch a delay kernel to keep GPU busy until the CPU bursts out kernel launches (for all pipelines)
                        if(m_delayMs)
                        {
                            gpu_ms_delay(m_delayMs, gpuId, cuStrm);
                            m_delayCuStrm = cuStrm;
                        }

                        // Place a start event on the first stream which all other streams will wait on. This is used to
                        // model concurrent workload submission from all streams (i.e. pipelines) as close to each other
                        // in time as possible
                        CUDA_CHECK(cudaEventRecord(m_eStartProc, m_delayCuStrm));

                        // Notify all other worker threads that m_eStartProc is recorded
                        {
                            std::lock_guard<std::mutex> cvStartProcRecMutexGuard(m_cvStartProcRecMutex);
                            m_eStartProcRecorded = true;
                        }

                        m_dbgStartTimePt[i] = Clock::now();
                        m_cvStartProcRec.notify_all();
                    }

                    //------------------------------------------------------------------
                    // Ensure pipeline 0 has recorded the start event before ungating other threads
                    if(0 != instIdx)
                    {
                        std::unique_lock<std::mutex> cvStartProcRecMutexLock(m_cvStartProcRecMutex);
                        m_cvStartProcRec.wait(cvStartProcRecMutexLock, [this] { return m_eStartProcRecorded; });
                    }

                    m_dbgTimePts0[instIdx][i] = Clock::now();

                    // To launch the pipelines as close to each other as possible, all other pipeline streams wait for
                    // a cuda event from the first pipeline stream. Since a cuda event can be waited on after it is
                    // recorded, the first pipeline waits for run signal from main thread after recording the cuda
                    // event and all other pipelines wait for cuda event wait after receiving the run signal from
                    // main thread.
                    CUDA_CHECK(cudaStreamWaitEvent(cuStrm, m_eStartProc, 0));

                    m_dbgTimePts1[instIdx][i] = Clock::now();

                    if(m_sleepDurationUs)
                    {
                        std::this_thread::sleep_for(std::chrono::microseconds(m_sleepDurationUs));
                    }

                    //------------------------------------------------------------------
                    runTest(instIdx, transmissions, i, puschRxPipe, staticApiDataset, dynApiDataset, runIntegrity.get(), decoy);
                    if(decoy)
                    {
                        copyCarriedState(false);
                    }
                }

                // With --check-run-outputs: everything validated below must be what
                // the last pass's host outputs held when its Run-P3 ended, and every
                // TB that passes must have failed in the decoy pass.
                uint32_t decoyCheckedTbs = 0;
                if(runIntegrity)
                {
                    runIntegrity->checkOutputsMatchSnapshot("after the timing loop");
                    decoyCheckedTbs = runIntegrity->checkDecoyTbCrcs();
                }

                //---------------------------------------------------------------------------
                // Display timing and TB/CB/UCI Bler
                DisplayTiming(instIdx, slotIdx, transmissions, evalDataset.nBytesVec[0], m_debug);
                DisplayBler(evalDataset, staticApiDataset, dynApiDataset, instIdx, m_debug, m_drmDebug);
                if(staticApiDataset.puschStatPrms.uciKernelSelOption == PUSCH_UCI_ALL && staticApiDataset.puschStatPrms.kernelSelOption != PUSCH_NO_SD_DERATE_MATCHING_FEC)
                {
                    evalDataset.computeNumUciCbErrors(dynApiDataset, true, staticApiDataset.puschStatPrms.openRanFunctionalSplitOption);
                }
                //  evalDataset.reportPuschCrcErrors(dynApiDataset.puschDynPrm);

                //----------------------------------------------------------------------------
                //  Copy receiver and debug output from GPU to CPU. Print parameters.
                puschRxPipe.writeDbgSynch(cuStrm);
                cuphyStrm.synchronize();

                //---------------------------------------------------------------------------
                // Verify internal pipeline probes
                if(staticApiDataset.puschStatPrms.openRanFunctionalSplitOption!=PUSCH_ULPIA)
                {
                    evalDataset.evalPuschRx(m_outputFileNameVec[instIdx], staticApiDataset, dynApiDataset, cuStrm);
                }

                //---------------------------------------------------------------------------
                // Frontend correctness: compare EQ coefficients and LLRs against TV references.
                if(m_validateFrontend)
                {
                    const bool frontendPassed =
                        ValidateFrontendCorrectness(m_outputFileNameVec[instIdx], evalDataset);
                    if(!frontendPassed)
                    {
                        NVLOGE_FMT(NVLOG_PUSCH,
                                   AERIAL_CUPHY_EVENT,
                                   "Frontend correctness validation FAILED");
                    }
                }

                if(runIntegrity)
                {
                    runIntegrity->checkOutputsMatchSnapshot("after validation");
                    printf("Run output check: PASS (%zu bytes of host run outputs, junk-filled before every pass, unchanged "
                           "from the end of the last iteration's Run-P3 through validation; samples scrambled during setup; "
                           "%u TBs that pass their CRC failed it in a decoy pass on scrambled samples)\n",
                           runIntegrity->outputBytes(),
                           decoyCheckedTbs);
                }

                if(m_useCuCtxs) CU_CHECK(cuCtxSynchronize());
            }
        }
        if(m_enableNvProf)
        {
            cudaProfilerStop();
        }
    }
    catch(std::exception& e)
    {
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT,  "EXCEPTION: {}", e.what());
        exit(1);
    }
    catch(...)
    {
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT,  "UNKNOWN EXCEPTION");
        exit(1);
    }

}

void PuschRxTest::WaitForCompletion()
{
    // Join all threads
    uint32_t instIdx = 0;
    for(auto& wrkrThrd : m_wrkrThrds)
    {
        wrkrThrd.join();
        printf("%s Pipeline[%d]: Joining worker thread\n", m_name.c_str(), instIdx);
        instIdx++;
    }
    WriteTimingJson();
}

void PuschRxTest::WriteTimingJson() const
{
    if(m_timingJsonPath.empty())
    {
        return;
    }

    cuphy::examples::timing::TimingReport report("cuphy_ex_pusch_rx_multi_pipe");
    report.add_metadata("iterations", static_cast<int64_t>(m_nIterations));
    report.add_metadata("warmup_skip_count", static_cast<int64_t>(m_warmupSkipCount));
    report.add_metadata("pipelines", static_cast<int64_t>(m_nPuschRxInst));
    report.add_metadata("delay_ms", static_cast<int64_t>(m_delayMs));
    report.add_metadata("harq_attempts", static_cast<int64_t>(m_harqAttempts));
    report.add_metadata("proc_mode_bmsk", static_cast<int64_t>(m_procModeBmsk));
    report.add_metadata("ldpc_launch_mode", static_cast<int64_t>(m_ldpcLaunchMode));
    report.add_metadata("max_ldpc_het_configs", static_cast<int64_t>(m_nMaxLdpcHetConfigs));
    report.add_metadata("max_tb_per_node", static_cast<int64_t>(m_nMaxTbPerNode));
    report.add_metadata("use_cb_ldpc", static_cast<int64_t>(m_useCbLdpc));
    report.add_metadata("early_sch_cb_decode_mode", static_cast<int64_t>(m_earlySchCbDecodeMode));
    report.add_metadata("use_cuda_contexts", m_useCuCtxs);
    report.add_metadata("use_green_contexts", m_useGreenCtxs);

    for(const auto& pipelineRecords : m_timingSeriesRecords)
    {
        for(const auto& record : pipelineRecords)
        {
            report.add_series(record.series, record.tags);
        }
    }

    report.write_json(m_timingJsonPath, cuphy::examples::timing::ReportOptions{});
}


void PuschRxTest::DisplayTiming(uint32_t instIdx, uint32_t slotIdx, uint32_t transmissionIdx, uint32_t nBytes, bool debug, bool throughput, bool execTime)
{
    namespace timing = cuphy::examples::timing;

    auto summaryValue = [](const std::optional<double>& value)
    {
        return value.value_or(0.0);
    };

    //-------------------------------------------------------------------------------------------        
    auto& instElapsedEvtTimeUsSetup = m_elapsedEvtTimeUsSetup[instIdx];
    auto& instElapsedTimeUsSetup    = m_elapsedTimesUsSetup[instIdx];

    auto& instElapsedEvtTimeUsRun   = m_elapsedEvtTimeUsRun[instIdx]; 
    auto& instElapsedTimeUsRun      = m_elapsedTimesUsRun[instIdx];

    auto makeTags = [instIdx, slotIdx, transmissionIdx](const std::string& backend, const std::string& stage, const std::string& phase)
    {
        return std::vector<std::pair<std::string, std::string>>{
            {"backend", backend},
            {"stage", stage},
            {"phase", phase},
            {"pipeline", std::to_string(instIdx)},
            {"slot", std::to_string(slotIdx)},
            {"transmission", std::to_string(transmissionIdx)}};
    };

    auto summarizeAndRecord = [this, instIdx](timing::SampleSeries series, std::vector<std::pair<std::string, std::string>> tags)
    {
        timing::SummaryStats stats = series.summary();
        if(!m_timingJsonPath.empty())
        {
            m_timingSeriesRecords[instIdx].push_back({std::move(series), std::move(tags)});
        }
        return stats;
    };

    auto makeSetupSeries = [this](const std::string& name, const auto& samples, uint32_t phase)
    {
        timing::SampleSeries series(name);
        for(uint32_t iterIdx = m_warmupSkipCount; iterIdx < m_nIterations; ++iterIdx)
        {
            series.add_sample(samples[iterIdx][phase]);
        }
        return series;
    };

    auto makeRunSeries = makeSetupSeries;

    auto makeTotalSeries = [this](const std::string& name, const auto& setupSamples, const auto& runSamples)
    {
        timing::SampleSeries series(name);
        for(uint32_t iterIdx = m_warmupSkipCount; iterIdx < m_nIterations; ++iterIdx)
        {
            series.add_sample(setupSamples[iterIdx][PUSCH_SETUP_PHASE_1] +
                              setupSamples[iterIdx][PUSCH_SETUP_PHASE_2] +
                              runSamples[iterIdx][PUSCH_RUN_SUB_SLOT_PROC] +
                              runSamples[iterIdx][PUSCH_RUN_FULL_SLOT_PROC] +
                              runSamples[iterIdx][PUSCH_RUN_FULL_SLOT_COPY]);
        }
        return series;
    };

    std::array<timing::SummaryStats, PUSCH_SETUP_MAX_PHASES> evtSetupStats;
    std::array<timing::SummaryStats, PUSCH_RUN_MAX_PHASES>   evtRunStats;
    std::array<timing::SummaryStats, PUSCH_SETUP_MAX_PHASES> cpuSetupStats;
    std::array<timing::SummaryStats, PUSCH_RUN_MAX_PHASES>   cpuRunStats;

    evtSetupStats[PUSCH_SETUP_PHASE_1] =
        summarizeAndRecord(makeSetupSeries("gpu.setup.phase_1", instElapsedEvtTimeUsSetup, PUSCH_SETUP_PHASE_1),
                           makeTags("cuda_event", "setup", "phase_1"));
    evtSetupStats[PUSCH_SETUP_PHASE_2] =
        summarizeAndRecord(makeSetupSeries("gpu.setup.phase_2", instElapsedEvtTimeUsSetup, PUSCH_SETUP_PHASE_2),
                           makeTags("cuda_event", "setup", "phase_2"));
    evtRunStats[PUSCH_RUN_SUB_SLOT_PROC] =
        summarizeAndRecord(makeRunSeries("gpu.run.sub_slot_proc", instElapsedEvtTimeUsRun, PUSCH_RUN_SUB_SLOT_PROC),
                           makeTags("cuda_event", "run", "sub_slot_proc"));
    evtRunStats[PUSCH_RUN_FULL_SLOT_PROC] =
        summarizeAndRecord(makeRunSeries("gpu.run.full_slot_proc", instElapsedEvtTimeUsRun, PUSCH_RUN_FULL_SLOT_PROC),
                           makeTags("cuda_event", "run", "full_slot_proc"));
    evtRunStats[PUSCH_RUN_FULL_SLOT_COPY] =
        summarizeAndRecord(makeRunSeries("gpu.run.full_slot_copy", instElapsedEvtTimeUsRun, PUSCH_RUN_FULL_SLOT_COPY),
                           makeTags("cuda_event", "run", "full_slot_copy"));

    cpuSetupStats[PUSCH_SETUP_PHASE_1] =
        summarizeAndRecord(makeSetupSeries("cpu.setup.phase_1", instElapsedTimeUsSetup, PUSCH_SETUP_PHASE_1),
                           makeTags("cpu_clock", "setup", "phase_1"));
    cpuSetupStats[PUSCH_SETUP_PHASE_2] =
        summarizeAndRecord(makeSetupSeries("cpu.setup.phase_2", instElapsedTimeUsSetup, PUSCH_SETUP_PHASE_2),
                           makeTags("cpu_clock", "setup", "phase_2"));
    cpuRunStats[PUSCH_RUN_SUB_SLOT_PROC] =
        summarizeAndRecord(makeRunSeries("cpu.run.sub_slot_proc", instElapsedTimeUsRun, PUSCH_RUN_SUB_SLOT_PROC),
                           makeTags("cpu_clock", "run", "sub_slot_proc"));
    cpuRunStats[PUSCH_RUN_FULL_SLOT_PROC] =
        summarizeAndRecord(makeRunSeries("cpu.run.full_slot_proc", instElapsedTimeUsRun, PUSCH_RUN_FULL_SLOT_PROC),
                           makeTags("cpu_clock", "run", "full_slot_proc"));
    cpuRunStats[PUSCH_RUN_FULL_SLOT_COPY] =
        summarizeAndRecord(makeRunSeries("cpu.run.full_slot_copy", instElapsedTimeUsRun, PUSCH_RUN_FULL_SLOT_COPY),
                           makeTags("cpu_clock", "run", "full_slot_copy"));

    timing::SummaryStats evtTotalStats =
        summarizeAndRecord(makeTotalSeries("gpu.total", instElapsedEvtTimeUsSetup, instElapsedEvtTimeUsRun),
                           makeTags("cuda_event", "total", "all"));
    timing::SummaryStats cpuTotalStats =
        summarizeAndRecord(makeTotalSeries("cpu.total", instElapsedTimeUsSetup, instElapsedTimeUsRun),
                           makeTags("cpu_clock", "total", "all"));
    const uint32_t statsCount = m_nIterations - m_warmupSkipCount;

    printf("slot %u ---------------------------------------------------------------\n", slotIdx);
    //------------------------------------------------------------------------------------------------------
    // Display throughput:
    if(throughput)
    {
        // Note: the throughput calculation assumes GPU Run time (i.e. slot processing time) only under the assumption that the 
        // CPU time (Setup/Run API host processing) and GPU setup time (CPU to GPU transfers and any other setup work on GPU) can be 
        // pipelined with GPU processing time
        size_t nEncodedBits = nBytes * 8;
        const double avgGpuRunUs = summaryValue(evtRunStats[PUSCH_RUN_SUB_SLOT_PROC].mean) +
                                   summaryValue(evtRunStats[PUSCH_RUN_FULL_SLOT_PROC].mean) +
                                   summaryValue(evtRunStats[PUSCH_RUN_FULL_SLOT_COPY].mean);
        printf("PuschRx Pipeline[%02d]: Metric - Throughput (w/ GPU runtime only): %07.4f Gbps (encoded input bits %lu) \n",
               instIdx,
               (static_cast<float>(nEncodedBits) / (avgGpuRunUs * 1e-6)) / 1e9,
               nEncodedBits);
    }

    //-------------------------------------------------------------------------------------------
    // Display timing:
    if(execTime)
    {
        const std::vector<std::string> gpuTimingLines = timing::format_phase_summary_table_lines({
            {"Run-P1", evtRunStats[PUSCH_RUN_SUB_SLOT_PROC]},
            {"Run-P2", evtRunStats[PUSCH_RUN_FULL_SLOT_PROC]},
            {"Run-P3", evtRunStats[PUSCH_RUN_FULL_SLOT_COPY]},
            {"Setup-P1", evtSetupStats[PUSCH_SETUP_PHASE_1]},
            {"Setup-P2", evtSetupStats[PUSCH_SETUP_PHASE_2]},
            {"Total", evtTotalStats}});
        printf("%s Pipeline[%02d]: Metric - GPU Time usec (using CUDA events, over %04d runs)\n",
               m_name.c_str(),
               instIdx,
               statsCount);
        for(const std::string& line : gpuTimingLines)
        {
            printf("%s Pipeline[%02d]:   %s\n", m_name.c_str(), instIdx, line.c_str());
        }

        const std::vector<std::string> cpuTimingLines = timing::format_phase_summary_table_lines({
            {"Run-P1", cpuRunStats[PUSCH_RUN_SUB_SLOT_PROC]},
            {"Run-P2", cpuRunStats[PUSCH_RUN_FULL_SLOT_PROC]},
            {"Run-P3", cpuRunStats[PUSCH_RUN_FULL_SLOT_COPY]},
            {"Setup-P1", cpuSetupStats[PUSCH_SETUP_PHASE_1]},
            {"Setup-P2", cpuSetupStats[PUSCH_SETUP_PHASE_2]},
            {"Total", cpuTotalStats}});
        printf("%s Pipeline[%02d]: Metric - CPU Time usec (using wall clock w/ %u ms delay kernel, over %04d runs)\n",
               m_name.c_str(),
               instIdx,
               m_delayMs,
               statsCount);
        for(const std::string& line : cpuTimingLines)
        {
            printf("%s Pipeline[%02d]:   %s\n", m_name.c_str(), instIdx, line.c_str());
        }

        // if(debug)
        {
            auto updateAccumMinMaxVals = [](float instVal, float& accumVal, float& maxVal, float& minVal)
            {
                accumVal += instVal;
                maxVal    = std::max(instVal, maxVal);
                minVal    = std::min(instVal, minVal);
            };
            float accumCpuThrdNotifyDelayUs = 0.0f, accumIdealDelayKernelTimeUs = 0.0f;
            float maxCpuThrdNotifyDelayUs = std::numeric_limits<float>::min(), maxIdealDelayKernelTimeUs = std::numeric_limits<float>::min();
            float minCpuThrdNotifyDelayUs = std::numeric_limits<float>::max(), minIdealDelayKernelTimeUs = std::numeric_limits<float>::max();
            for(uint32_t iterIdx = m_warmupSkipCount; iterIdx < m_nIterations; ++iterIdx)
            {                
                // Start-event record to notify delay: delay in CPU thread signaling 
                duration<float, std::micro> diff = m_dbgTimePts0[instIdx][iterIdx] - m_dbgStartTimePt[iterIdx];
                float cpuThrdNotifyDelayUs = diff.count();

                updateAccumMinMaxVals(cpuThrdNotifyDelayUs,
                                      accumCpuThrdNotifyDelayUs,
                                      maxCpuThrdNotifyDelayUs,
                                      minCpuThrdNotifyDelayUs);

                // Start-event notify to pipelne Run start delay: this should be the delay kernel time
                diff = m_dbgTimePts2[instIdx][iterIdx] - m_dbgStartTimePt[iterIdx];
                float idealDelayKernelTimeUs = diff.count();

                updateAccumMinMaxVals(idealDelayKernelTimeUs,
                                      accumIdealDelayKernelTimeUs,
                                      maxIdealDelayKernelTimeUs,
                                      minIdealDelayKernelTimeUs);
            }

            printf("%s Pipeline[%02d]: Debug - start-event record to notify delay in usec (wall clock) %07.3f (%07.3f, %07.3f)\n",
                   m_name.c_str(),
                   instIdx,
                   accumCpuThrdNotifyDelayUs/statsCount,
                   minCpuThrdNotifyDelayUs,
                   maxCpuThrdNotifyDelayUs);

            printf("%s Pipeline[%02d]: Debug - start-event notify to pipelne launch start delay in usec (wall clock) %07.3f (%07.3f, %07.3f)\n",
                   m_name.c_str(),
                   instIdx,
                   accumIdealDelayKernelTimeUs/statsCount,
                   minIdealDelayKernelTimeUs,
                   maxIdealDelayKernelTimeUs);
        }
    }
}


//-------------------------------------------------------------------------------------
// function computes and displays codeblock and CRC errors

void DisplayBler(EvalDataset& evalDataset, StaticApiDataset const& staticApiDataset, DynApiDataset const& dynApiDataset, uint32_t instIdx, bool debug, bool drmDebug)
{
    // output of Rx pipeline:
    uint32_t* pCbCrcs                 = dynApiDataset.DataOut.pCbCrcs;
    uint32_t* pTbCrcs                 = dynApiDataset.DataOut.pTbCrcs;
    uint8_t*  pEstTbBytes             = dynApiDataset.DataOut.pTbPayloads;

    if(staticApiDataset.puschStatPrms.kernelSelOption == PUSCH_ALL)
    {
        // compute SCH Bler
        uint32_t nCbErrors =  evalDataset.computeNumCbErrors(dynApiDataset);
        NVLOGD_FMT(NVLOG_PUSCH,  "The number of CB errors {} for PUSCH.", nCbErrors);
    }
    if(staticApiDataset.puschStatPrms.uciKernelSelOption == PUSCH_UCI_ALL && staticApiDataset.puschStatPrms.kernelSelOption != PUSCH_NO_SD_DERATE_MATCHING_FEC)
    {
        // compute UCI BLER
        evalDataset.computeNumUciCbErrors(dynApiDataset, false, staticApiDataset.puschStatPrms.openRanFunctionalSplitOption);
    }
    // uint32_t nUciCbs, nUciCbErrors, nSchCbs, nSchCbErrors;
    // evalDataset.computeNumUciCbErrors(dynApiDataset, nUciCbErrors, nUciCbs);

    // display UCI BLER
    // if(nUciCbs>0)
    // {
    //     printf("Cell # %d : Metric - UCI Block Error Rate           : %4.4f (Error CBs %d, Mismatched CBs %d, Total CBs %d)\n",
    //             instIdx,
    //             static_cast<float>(nUciCbErrors) / static_cast<float>(nUciCbs),
    //             nUciCbErrors,
    //             nUciCbErrors,
    //             nUciCbs);
    // }
    // else if(nUciCbs==0)
    // {
    //     printf("Cell # %d : Metric - UCI Block Error Rate           : %4.4f (Error CBs %d, Mismatched CBs %d, Total CBs %d)\n",
    //             instIdx,
    //             0.0,
    //             nUciCbErrors,
    //             nUciCbErrors,
    //             nUciCbs);
    // }
    

    // Display CRC/Byte errors if any
    if (debug)
    {
        for(int i = 0; i < evalDataset.nCbs; i++)
        {
            if(pCbCrcs[i] != 0)
            {
                printf("ERROR: PuschRx Pipeline[%d]: CRC of code block [%d] failed!\n", instIdx, i);
            }
            else
            {
                printf("PuschRx Pipeline[%d]: CRC of code block [%d] pass!\n", instIdx, i);
            }
        }
        for(int i = 0; i < evalDataset.nTbs; i++)
        {
            if(pTbCrcs[i] != 0)
            {
                printf("ERROR: PuschRx Pipeline[%d]: CRC of transport block [%d] failed!\n", instIdx, i);
            }
            else
            {
                printf("PuschRx Pipeline[%d]: CRC of transport block [%d] pass!\n", instIdx, i);
            }
        }
#if 0
        for(int j = 0; j < evalDataset.nBytes; j++)
        {
            if(pTrueTbBytes[j] != pEstTbBytes[j])
            {
                printf("ERROR in PuschRx pipeline %d: output byte at position %d: %x != %x\n", instIdx, j, pTrueTbBytes[j], pEstTbBytes[j]);
            }
        }
#else
        uint32_t estTbBytesCount = 0;
        for(int j = 0; j < evalDataset.nBytesVec.size(); j++)
        {
            // true TB bytes:
            uint8_t*  pTrueTbBytes = static_cast<uint8_t*> (evalDataset.tTrueTbBytesVec[j].addr());
            for(int k = 0; k < evalDataset.nBytesVec[j]; k++)
            {
                if(pTrueTbBytes[k] != pEstTbBytes[estTbBytesCount++])
                {
                    printf("PuschRx pipeline %d: Error byteIdx[%d] Ref 0x%02x Gpu 0x%02x\n", instIdx, j, pTrueTbBytes[j], pEstTbBytes[j]);
                }
                else
                {
                    printf("PuschRx pipeline %d: byteIdx[%d] Ref 0x%02x Gpu 0x%02x\n", instIdx, j, pTrueTbBytes[j], pEstTbBytes[j]);
                }
            }
        }
#endif
    }

    // Look at de-rate-match index buffer
    if (drmDebug)
    {
        uint32_t *pRef = static_cast<uint32_t*> (evalDataset.tReference_derateCbsIndices.addr());
        uint32_t *pRefSizes = static_cast<uint32_t*> (evalDataset.tReference_derateCbsIndicesSizes.addr());
        uint32_t cb_tot = 0;
        bool errorFlag = false;

        for (int n=0; n<evalDataset.nTbs; n++) // loop over TBs
        {
            uint32_t *buf = dynApiDataset.uePrmsVec[n].debug_d_derateCbsIndices;

            for (int cb=0; cb<evalDataset.nCbsPerTbVec[n]; cb++) // loop over CBs for this TB
            {
                for (int k=0; k<pRefSizes[cb_tot]; k++)
                {
                    uint32_t refIdx = *pRef++;
                    uint32_t dutIdx = *buf++;
                    if (refIdx != dutIdx)
                    {
                        printf("De-rate-match indexing error in TB %d CB %d Position %d: actual %u != %u expected\n",n,cb,k,dutIdx,refIdx);
                        errorFlag = true;
                    }
                }
                cb_tot++;
            }
        }
        if (errorFlag)
        {
            exit(1);
        }
    }
}


bool ValidateFrontendCorrectness(const std::string& outputHdf5Path, EvalDataset& evalDataset)
{
    static constexpr double SNR_THRESH_EQCOEFF = 65.0;
    static constexpr double SNR_THRESH_SOFTDEMAPPER = 61.0;

    if(outputHdf5Path.empty())
    {
        printf("Frontend Validation: INCOMPLETE (no output HDF5 file specified)\n");
        return false;
    }
    if(!std::filesystem::exists(outputHdf5Path))
    {
        printf("Frontend Validation: INCOMPLETE (output HDF5 file not found: %s)\n",
               outputHdf5Path.c_str());
        return false;
    }

    hdf5hpp::hdf5_file outFile = hdf5hpp::hdf5_file::open(outputHdf5Path.c_str(), true);
    bool allPassed = true;
    size_t validatedCount = 0;

    const size_t nUeGrps = evalDataset.chEqCoefRef.size();
    printf("Frontend Validation: checking %zu UE groups against test-vector references\n", nUeGrps);

    for(size_t i = 0; i < nUeGrps; ++i)
    {
        const std::string coefName = "EqCoeff" + std::to_string(i);
        const std::string llrName = "LLR" + std::to_string(i);

        if(H5Lexists(outFile.id(), coefName.c_str(), H5P_DEFAULT) <= 0)
        {
            printf("  UE group %zu: %s not found in output -- FAIL\n", i, coefName.c_str());
            allPassed = false;
        }
        else
        {
            auto& refCoef = evalDataset.chEqCoefRef[i];
            hdf5hpp::hdf5_dataset coefDataset = outFile.open_dataset(coefName.c_str());
            auto gpuCoef =
                cuphy::typed_tensor_from_dataset<CUPHY_C_32F, cuphy::pinned_alloc>(coefDataset);

            const double coefSnr = computeChEqCoefSnr(gpuCoef, refCoef);
            const bool coefPassed = !std::isnan(coefSnr) && (coefSnr >= SNR_THRESH_EQCOEFF);
            printf("  UE group %zu: EqCoef SNR = %.3f dB (threshold %.1f) -- %s\n",
                   i,
                   coefSnr,
                   SNR_THRESH_EQCOEFF,
                   coefPassed ? "PASS" : "FAIL");
            allPassed = allPassed && coefPassed;
            ++validatedCount;
        }

        if(i >= evalDataset.eqOutLLRsRef.size())
        {
            continue;
        }
        if(H5Lexists(outFile.id(), llrName.c_str(), H5P_DEFAULT) <= 0)
        {
            printf("  UE group %zu: %s not found in output -- FAIL\n", i, llrName.c_str());
            allPassed = false;
        }
        else
        {
            auto& refLlr = evalDataset.eqOutLLRsRef[i];
            hdf5hpp::hdf5_dataset llrDataset = outFile.open_dataset(llrName.c_str());
            auto gpuLlr =
                cuphy::typed_tensor_from_dataset<CUPHY_R_16F, cuphy::pinned_alloc>(llrDataset);

            const double llrSnr = computeChEqLLRSnr(gpuLlr, refLlr);
            const bool llrPassed =
                !std::isnan(llrSnr) && (llrSnr >= SNR_THRESH_SOFTDEMAPPER);
            printf("  UE group %zu: LLR SNR = %.3f dB (threshold %.1f) -- %s\n",
                   i,
                   llrSnr,
                   SNR_THRESH_SOFTDEMAPPER,
                   llrPassed ? "PASS" : "FAIL");
            allPassed = allPassed && llrPassed;
            ++validatedCount;
        }
    }

    if(validatedCount == 0)
    {
        printf("Frontend Validation: INCOMPLETE (no data validated -- check output HDF5 contents)\n");
        return false;
    }

    printf("Frontend Validation: %s (%zu checks)\n",
           allPassed ? "ALL PASSED" : "FAILED",
           validatedCount);
    return allPassed;
}
