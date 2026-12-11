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

#if !defined(PUSCH_RX_TEST_HPP_INCLUDED_)
#define PUSCH_RX_TEST_HPP_INCLUDED_

#include <stdio.h>
#include <stdlib.h>
#include <vector>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <string>
#include <utility>

#include <chrono>
#include "pusch_rx.hpp"
#include "cuphy_channels.hpp"
#include "datasets.hpp"
#include "timing.hpp"


using Clock     = std::chrono::high_resolution_clock;
using TimePoint = std::chrono::time_point<Clock>;

/** Optional PUSCH receiver test features configured at construction. */
struct PuschRxTestOptions
{
    /** Enables code-block LDPC decoding instead of transport-block decoding. */
    uint8_t useCbLdpc{0};
    /** Selects the early-SCH code-block decoding mode. */
    cuphyPuschEarlySchCbDecodeMode_t earlySchCbDecodeMode{PUSCH_EARLY_SCH_CB_DECODE_DISABLED};
    /** Writes timing samples to this JSON path when nonempty. */
    std::string timingJsonPath{};
    /** Validates equalizer coefficients and soft-demapper LLRs against the TV references. */
    bool validateFrontend{false};
    /** Number of initial iterations to execute but exclude from timing statistics. */
    uint32_t warmupSkipCount{1};
    /** Checks that validated results come from the last iteration's timed run phases (see PuschRunIntegrity). */
    bool checkRunOutputs{false};
};

/**
 * With --check-run-outputs: checks that the results validated after the
 * timing loop come from the timed run phases of the last iteration, and keeps
 * the received samples out of setup. Its own work runs outside the timed
 * windows; inside them, Run-P1 ends at subSlotCompletedEvent, and Run-P3
 * reads about 2 us higher, likely because the copy lands in host buffers the
 * CPU has just junk-filled. Only the last iteration's results are validated;
 * the other passes are timed but not checked.
 *
 * - Before every pass the host run outputs are overwritten with junk, so a
 *   result can only pass if the pass that is checked wrote it.
 * - Run-P1 ends at subSlotCompletedEvent (see PuschRxTest::runTest).
 * - When the last pass's Run-P3 ends, a copy of the host run outputs is taken
 *   once the stream's earlier work has completed; the run fails if the outputs
 *   differ from it during validation, i.e., if any result arrived after the
 *   timed window.
 * - During setup the received samples (and, for the ULPIA split, the
 *   equalized samples and Ree inverses) hold a scrambled copy of themselves,
 *   as in cuphydriver, where setup runs before the slot's samples arrive.
 *   They are restored between Setup-P2 and Run-P1.
 * - A decoy pass runs the last iteration once on the scrambled samples
 *   before the validated pass, so state left over from earlier passes
 *   (device buffers included) is wrong rather than a correct stale answer.
 *   Every TB whose CRC passes in the validated pass must fail its CRC in the
 *   decoy: a TB that decodes from scrambled samples was not decoded from them.
 *   The decoy comparison covers TBs only, not UCI or measurements.
 */
class PuschRunIntegrity final
{
public:
    enum class Pass
    {
        DECOY,
        VALIDATED
    };

    PuschRunIntegrity(DynApiDataset& dataset, cudaStream_t strm);
    PuschRunIntegrity(PuschRunIntegrity const&)            = delete;
    PuschRunIntegrity& operator=(PuschRunIntegrity const&) = delete;

    /** Overwrites the host run outputs with junk. No library work may be in flight. */
    void poisonOutputs();
    /** Copies the host run outputs, as the given pass's snapshot, once the work
     *  queued on strm has completed. A host-to-host cudaMemcpyAsync blocks the
     *  CPU until then, as for the early-HARQ captures in runTest. */
    void snapshotOutputs(cudaStream_t strm, Pass pass);
    /** Throws std::runtime_error if the host run outputs differ from the validated pass's snapshot. */
    void checkOutputsMatchSnapshot(const char* when) const;
    /**
     * Throws std::runtime_error if a TB whose CRC passes in the validated pass
     * also passes in the decoy. Returns the number of TBs checked.
     */
    uint32_t checkDecoyTbCrcs() const;
    /** Enqueues the scrambled samples into the input sample tensors. */
    void scrambleRxSamples(cudaStream_t strm);
    /** Enqueues the original samples into the input sample tensors. */
    void restoreRxSamples(cudaStream_t strm);
    /** Total bytes of host run outputs covered by the checks. */
    [[nodiscard]] size_t outputBytes() const { return m_snapshot.size(); }

private:
    struct RxSamples
    {
        void*                                        addr{nullptr};
        size_t                                       bytes{0};
        cuphy::buffer<uint8_t, cuphy::device_alloc> original{};
        cuphy::buffer<uint8_t, cuphy::device_alloc> scrambled{};
    };
    void addSamples(const cuphyTensorPrm_t& tensor, cudaStream_t strm);

    std::vector<DynApiDataset::OutputRegion>     m_outputs{};
    cuphy::buffer<uint8_t, cuphy::pinned_alloc> m_snapshot{};
    cuphy::buffer<uint8_t, cuphy::pinned_alloc> m_decoySnapshot{};
    bool                                         m_snapshotTaken{false};
    bool                                         m_decoySnapshotTaken{false};
    size_t                                       m_tbCrcOffset{0}; // of the TB CRCs within a snapshot
    size_t                                       m_nTbCrcs{0};
    std::vector<RxSamples>                       m_rx{};
};

class PuschRxTest {
public:
    void Setup(uint32_t                               nIterations,
               bool                                   enableNvprof,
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
               const cuphy::cudaGreenContext&         greenCtx);

    void SetupPipelines(std::vector<std::string>& inputFileNameVec,
                        std::vector<std::string>& outputFileNameVec,
                        int                       descramblingOn,
                        uint32_t                  fp16Mode);

    void PipelineWrkrEntry(uint32_t instIdx, const std::string& trtYamlInput, const cuphy::cudaGreenContext& puschGreenCtx);
    void WaitForCompletion();
    void DisplayMetricsApi(bool debug = false, bool throughput = false, bool bler = true, bool execTime = true);

    /**
     * Constructs a multi-pipeline PUSCH receiver test.
     *
     * @param[in] options Optional code-block decoding and timing-report settings.
     */
    PuschRxTest(std::string const& name, uint32_t nPuschRxInst, bool useCuCtxs, cudaStream_t& delayCuStrm, std::vector<int>& cuStrmPrios,
                bool& startSyncPt, std::mutex& cvStartSyncPtMutex, std::condition_variable& cvStartSyncPt, std::atomic<std::uint32_t>& atmSyncPtWaitCnt,
                std::vector<uint32_t>& mpsActiveThrdPcts, uint32_t harq_attempts, uint32_t ldpcLaunchMode, uint32_t nMaxLdpcHetConfigs, bool drmDebug,
                bool debug, bool debugEqualizer, bool useGreenCtx, uint8_t nMaxTbPerNode, uint8_t openRanFunctionalSplitMode, uint8_t kernelSelMode, uint8_t uciKernelSelMode, uint32_t delayUs, uint32_t subSlotDelayUs, PuschRxTestOptions options = {});
    PuschRxTest(PuschRxTest const&) = delete;
    PuschRxTest& operator=(PuschRxTest const&) = delete;
    ~PuschRxTest();

    static constexpr uint32_t N_SLOT_DATA_BUF = 1;

private:
    void SpawnPipelineWrkrThrds(const std::string& trtYamlInput, const cuphy::cudaGreenContext& greenCtx);
    /**
     * Runs one setup + run iteration. runIntegrity is null unless
     * --check-run-outputs is set; with decoy set, the run phases see the
     * scrambled samples and the snapshot is the decoy's (see PuschRunIntegrity).
     */
    void runTest(uint32_t instIdx, uint32_t transmission, uint32_t iterIdx, cuphy::pusch_rx &puschRxPipe, StaticApiDataset &staticApiDataset, DynApiDataset &dynApiDataset, PuschRunIntegrity *runIntegrity, bool decoy);

    /** Records and optionally displays one pipeline timing sample. */
    void DisplayTiming(uint32_t instIdx, uint32_t slotIdx, uint32_t transmissionIdx, uint32_t nBytes, bool debug = false, bool throughput = true, bool execTime = true);
    /** Writes accumulated timing samples in the configured JSON format. */
    void WriteTimingJson() const;

    std::string                               m_name;
    std::vector<std::vector<std::string>>     m_inputFileNameVec;
    uint32_t                                  m_nPuschRxInst;
    bool                                      m_useCuCtxs;
    bool                                      m_useGreenCtxs;
    std::vector<CUcontext>                    m_cuCtxs;
    std::vector<std::thread>                  m_wrkrThrds;
    std::vector<std::mutex>                   m_wrkrThrdMutexes;

    // Condition variable and supporting mutex to issue sync point from signal from main thread to all threads
    // and pipelines
    bool&                       m_startSyncPt;
    std::mutex&                 m_cvStartSyncPtMutex;
    std::condition_variable&    m_cvStartSyncPt;
    std::atomic<std::uint32_t>& m_atmSyncPtWaitCnt;

    // Condition variable and supporting mutex to signal from pipeline 0 back to main thread
    bool                    m_eStartProcRecorded = false;
    std::mutex              m_cvStartProcRecMutex, m_mpsActiveThrdPctEnvVarMutex;
    std::condition_variable m_cvStartProcRec;

    std::vector<int> m_wrkrThrdSchdPolicies;
    std::vector<int> m_wrkrThrdPrios;
    std::vector<uint32_t> m_mpsActiveThrdPcts;

    std::vector<int> m_cpuIds;
    std::vector<int> m_gpuIds;

    cuphyPuschLdpcKernelLaunch_t m_ldpcLaunchMode;
    uint32_t m_nMaxLdpcHetConfigs;
    uint8_t  m_nMaxTbPerNode   = 1;
    uint8_t  m_useCbLdpc       = 0;
    cuphyPuschEarlySchCbDecodeMode_t m_earlySchCbDecodeMode = PUSCH_EARLY_SCH_CB_DECODE_DISABLED;

    bool     m_debug           = false;
    bool     m_enableNvProf    = false;
    uint32_t m_nIterations     = 0;
    int      m_descramblingOn  = true;
    uint32_t m_delayMs         = 0;
    uint32_t m_sleepDurationUs = 0;
    uint32_t m_fp16Mode        = 1;
    uint32_t m_procModeBmsk    = 0;
    uint32_t m_harqAttempts    = 1;
    bool     m_drmDebug        = false;
    bool     m_debugEqualizer  = false;
    bool     m_validateFrontend = false;
    uint32_t m_warmupSkipCount  = 1;
    bool     m_checkRunOutputs  = false;

    cudaStream_t  m_delayCuStrm = 0; // CUDA stream on which the delay kernel is launched
    cudaEvent_t   m_eStartProc;
    cudaEvent_t   m_eEndProc;

    std::atomic<std::uint32_t> m_atmEndProcCnt;

    std::vector<cuphy::buffer<uint8_t, cuphy::device_alloc>> m_harqBuffers;
    
    std::vector<cuphy::buffer<float, cuphy::device_alloc>> m_foCompensationBuffer;

    struct TimingSeriesRecord
    {
        cuphy::examples::timing::SampleSeries              series;  ///< Recorded samples for one timing metric.
        std::vector<std::pair<std::string, std::string>>   tags;    ///< Stable tags associated with @ref series.
    };

    template <typename T, typename unit>
    using duration = std::chrono::duration<T, unit>;
    
    // Stream for workload submission
    std::vector<cuphy::stream> m_cuphyStrms;
    
    // Event timers to measure timing
    std::vector<std::array<cuphy::event_timer, PUSCH_SETUP_MAX_PHASES>> m_evtTmrsSetup;
    std::vector<std::array<cuphy::event_timer, PUSCH_RUN_MAX_PHASES>> m_evtTmrsRun;

    // Elapsed times measured with events and CPU clocks
    std::vector<std::vector<std::array<float, PUSCH_SETUP_MAX_PHASES>>> m_elapsedEvtTimeUsSetup;
    std::vector<std::vector<std::array<float, PUSCH_RUN_MAX_PHASES>>> m_elapsedEvtTimeUsRun;
    std::vector<std::vector<std::array<float, PUSCH_SETUP_MAX_PHASES>>> m_elapsedTimesUsSetup;
    std::vector<std::vector<std::array<float, PUSCH_RUN_MAX_PHASES>>> m_elapsedTimesUsRun;
    
    // for O-RAN functional split mode
    std::uint8_t m_openRanFunctionalSplitMode{};
    std::uint8_t m_kernelSelMode{};
    std::uint8_t m_uciKernelSelMode{};
    std::uint32_t m_delayUs{};
    std::uint32_t m_subSlotDelayUs{};

    std::vector<std::vector<TimingSeriesRecord>> m_timingSeriesRecords;
    std::string m_timingJsonPath;

    // For debug
    std::vector<TimePoint> m_dbgStartTimePt;
    std::vector<std::vector<TimePoint>> m_dbgTimePts0, m_dbgTimePts1, m_dbgTimePts2;
    std::vector<std::string> m_outputFileNameVec;
    std::unique_ptr<hdf5hpp::hdf5_file> m_debugFile;
};

void DisplayBler(EvalDataset& evalDataset, StaticApiDataset const& staticApiDataset, DynApiDataset const& dynApiDataset, uint32_t instIdx = 0, bool debug = false, bool drmDebug = false);
/**
 * Validates equalizer coefficients and soft-demapper LLRs against the TV references.
 *
 * @param[in] outputHdf5Path Debug-output HDF5 file written by the PUSCH receiver.
 * @param[in] evalDataset Evaluation dataset holding the reference tensors.
 * @return true only if at least one check ran and every UE group met the SNR thresholds;
 *         false if any check failed or the output file or a required dataset is missing.
 */
[[nodiscard]] bool ValidateFrontendCorrectness(const std::string& outputHdf5Path, EvalDataset& evalDataset);

#endif // !defined(PUSCH_RX_TEST_HPP_INCLUDED_)
