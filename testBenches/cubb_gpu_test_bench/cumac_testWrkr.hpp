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

#if !defined(CUMAC_TESTWRKR_HPP_INCLUDED_)
#define CUMAC_TESTWRKR_HPP_INCLUDED_

#include <exception>
#include <stdexcept>
#include <type_traits>

// test bench common header
#include "testbench_common.hpp"
#include "timeline_events.hpp"

// Convert CMake flag to compile-time constant
#ifdef AERIAL_CUMAC_ENABLE
constexpr bool cumac_enabled = true;
#else
constexpr bool cumac_enabled = false;
#endif

// Forward declarations
class CuMACTestWorkerImpl;
class NullCuMACTestWorker;

// Max supported MAC slots per pattern (15 for mode 6 DDDSUUDDDD+DDDSU)
constexpr uint8_t kMaxMacSlotsPerPattern = 15;

/// cuMAC options configurable from YAML (see cumac_options in config YAML)
struct CumacOptions
{
    uint8_t modules_called[4] = {1, 1, 1, 1}; //!< UE selection, PRG allocation, layer selection, MCS selection: 0 disable, 1 enable
    int     cumac_light_weight_flag[kMaxMacSlotsPerPattern] = {1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2}; //!< Per-slot kernel weight: 0 heavy, 1 light (SRS comp), 2 light (SRS load)
    float   perc_sm_num_thrd_blk[kMaxMacSlotsPerPattern] = {6.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f}; //!< Per-slot SM/thread-block percentage for light-weight kernels
    uint8_t half_precision = 0;    //!< Precision mode: 0 float32, 1 half
    uint8_t sch_alg = 1;           //!< Scheduling algorithm: 0 round-robin, 1 proportional fair
    uint8_t hetero_ue_sel_cells = 0; //!< Heterogeneous UE selection across cells: 0 disabled, 1 enabled
    uint8_t config_slot_count = 0; //!< Length of per-slot arrays from YAML (0 = not from YAML). Must match nMacSlots when set.

    // --- AI-RAN inference mode (cumac_options.airan in YAML) ---
    // When airan_infer = 1 the cuMAC worker runs model inference
    // (cumac_ml::cumacAiranSubcontext) instead of the scheduler kernels, to test
    // GPU sharing between cuPHY and cuMAC AI-RAN inference: trtEngine by default,
    // or with airan_model_kind "airan_inference" the cumacAiranInference module.
    // Requires the test bench to be built with -DENABLE_CUMAC_AIRAN=ON
    // (AERIAL_CUMAC_AIRAN_ENABLE).
    uint8_t     airan_infer           = 0;        //!< 0 = scheduler pipes, 1 = trtEngine inference pipes
    std::string airan_model_path;                 //!< model file (.onnx/.engine/.pt) for the inference pipes
    std::string airan_input_name      = "obs";    //!< model graph input tensor name
    std::string airan_output_name     = "logits"; //!< model graph output tensor name
    int         airan_obs_dim         = 487;       //!< input feature dimension
    int         airan_action_dim      = 28;        //!< output dimension
    int         airan_batch_size      = 16;        //!< inference batch size (scheduled UEs per forward pass)
    int         airan_max_batch_size  = 16;        //!< max batch for the dynamic optimization profile
    uint8_t     airan_use_cuda_graph  = 1;         //!< capture + replay the enqueue with a CUDA Graph
    int         airan_builder_opt_level = 5;       //!< TensorRT builder optimization level (<0 = TRT default)
    std::string airan_model_kind;                  //!< empty = trtEngine; "airan_inference" = cumacAiranInference
    std::string airan_inference_backend;           //!< airan_inference engine: "tensorrt" (default) or "cuda"
    std::string airan_io_mode;                     //!< airan_inference I/O mode: "host" (default), "device" or "gdr"
};

/// The inference TV that a worker named `workerName` writes in its working directory in AI-RAN inference mode.
inline std::string cumacAiranTvPath(std::string const& workerName)
{
    return "airan_tv_" + workerName + ".h5";
}

// cuMAC-specific includes and message payloads (only when cuMAC is enabled)
#ifdef AERIAL_CUMAC_ENABLE
// cuMAC header
#include "cumac.h"

// AI-RAN trtEngine inference subcontext (opt-in: -DENABLE_CUMAC_AIRAN=ON).
#ifdef AERIAL_CUMAC_AIRAN_ENABLE
#include "cumacAiranSubcontext.h"
#endif

//----------------------------------------------------------------------------------------------------------
// cuMAC test worker message payloads for testWrkrMsg

// CUMAC_TEST_WRKR_CMD_MSG_MAC_RUN payload
struct cuMACTestMacRunMsgPayload
{
    bool                       rsp;
    cudaEvent_t                startEvent;
    std::vector<cuphy::event>* externalInterSlotEventVec; // external events for sync up with pattern
};

// CUMAC_TEST_WRKR_RSP_MSG_MAC_RUN payload
struct cuMACTestMacRunRspMsgPayload
{
    uint32_t                      workerId;
    std::shared_ptr<cuphy::event> shPtrStopEvent;
    std::exception_ptr failure;
};

// CUMAC_TEST_WRKR_RSP_MSG_CLOSE_TIMELINE payload
struct cuMACTestTimelineCloseRspMsgPayload
{
    std::exception_ptr failure;
};

// CUMAC_TEST_WRKR_CMD_MSG_MAC_INIT payload
struct cuMACTestMacInitMsgPayload : commnTestInitMsgPayload
{
    std::vector<CUipcEventHandle> slotBoundaryIpcHandles;
};

// CUMAC_TEST_WRKR_RSP_MSG_MAC_INIT payload
struct cuMACTestMacInitRspMsgPayload : commnTestRspMsgPayload
{
    std::exception_ptr failure;
};

// CUMAC_TEST_WRKR_CMD_MSG_MAC_SETUP payload
struct cuMACTestMacSetupMsgPayload
{
    enum class Intent { Prepare, RestoreCurrentTrial };
    bool                       rsp = true;
    std::vector<std::string>   inFileNamesMac;
    std::vector<uint8_t>       macSlotRunFlag;  // Slot configuration for MAC
    setup_replay::SetupPolicy policy = setup_replay::SetupPolicy::Full;
    Intent intent = Intent::Prepare;
};

struct cuMACTestMacSetupRspMsgPayload
{
    uint32_t workerId{};
    setup_replay::PreparationResult result;
    std::exception_ptr failure;
};
#endif // AERIAL_CUMAC_ENABLE

//----------------------------------------------------------------------------------------------------------
// CuMACTestWorkerImpl - Real implementation when cuMAC is enabled
//----------------------------------------------------------------------------------------------------------
#ifdef AERIAL_CUMAC_ENABLE
class CuMACTestWorkerImpl : public testWorker{
public:
    CuMACTestWorkerImpl(std::string const& name, uint32_t workerId, int cpuId, int gpuId, int cpuThrdSchdPolicy, int cpuThrdPrio, uint32_t mpsSubctxSmCount, std::shared_ptr<testWrkrCmdQ>& cmdQ, std::shared_ptr<testWrkrRspQ>& rspQ, int uldlMode, uint32_t debugMessageLevel, bool useGreenContexts, const cuphy::cudaGreenContext& greenCtx);

    CuMACTestWorkerImpl(CuMACTestWorkerImpl const&) = delete;
    CuMACTestWorkerImpl& operator=(CuMACTestWorkerImpl const&) = delete;
    CuMACTestWorkerImpl(CuMACTestWorkerImpl&&) = default;
    CuMACTestWorkerImpl& operator=(CuMACTestWorkerImpl&&) = delete;
    virtual ~CuMACTestWorkerImpl();

    void init(uint32_t nStrms, uint32_t nItrsPerStrm, uint32_t nTimingItrs, std::map<std::string, int>& cuStrmPrioMap, std::shared_ptr<cuphy::buffer<uint32_t, cuphy::pinned_alloc>>& shPtrCpuGpuSyncFlag, bool waitRsp = true, uint32_t longPattern = 0, bool internalTimer = false, uint8_t lightWeightFlagOffset = 0);
    void macInit(std::vector<std::string> inFileNamesMac, uint32_t nMacSlots, bool ref_check_mac, bool waitRsp = true, const std::vector<CUipcEventHandle>& slotBoundaryIpcHandles = {});
    void macSetup(std::vector<std::string> inFileNamesMac, std::vector<uint8_t> macSlotRunFlag = {}, bool waitRsp = true);
    /** Queue adapters; all policies currently use full scheduler/inference setup. */
    [[nodiscard]] setup_replay::PreparationResult prepare(
            const setup_replay::PreparationRequest& request, bool waitRsp = true);
    [[nodiscard]] setup_replay::PreparationResult restoreCurrentTrial(bool waitRsp = true);
    /** Caller must serialize owner-local operations on this worker's CUDA context. */
    [[nodiscard]] setup_replay::PreparationResult prepareChannel(
            const setup_replay::PreparationRequest& request);
    [[nodiscard]] setup_replay::PreparationResult restoreChannelCurrentTrial();
    void macRun(cudaEvent_t startEvent, std::shared_ptr<cuphy::event>& shPtrStopEvent, bool waitRsp, std::vector<cuphy::event>* pdschInterSlotEventVec);
    /**
     * @brief Apply cuMAC configuration options to this worker.
     * @param opts cuMAC options (scheduler modules, kernel weights, precision, algorithm, etc.) typically parsed from YAML.
     */
    void setCumacOptions(const CumacOptions& opts);
    /** Drain the owning context and release imported events before the exporter exits. */
    void closeTimeline();

    [[nodiscard]] std::optional<std::vector<float>> getTotMACSlotStartTime();
    [[nodiscard]] std::optional<std::vector<float>> getTotMacSlotEndTime();
    [[nodiscard]] std::optional<std::vector<cuphy::event>*> getMacInterSlotEventVecPtr();

private:
    void msgProcess(std::shared_ptr<testWrkrCmdMsg>& shPtrMsg); // reference to shared_ptr optional (used for performance)
    void initHandler(std::shared_ptr<void>& shPtrPayload);
    void macInitHandler(std::shared_ptr<void>& shPtrPayload);
    void initMac(cuMACTestMacInitMsgPayload const& initMsgPayload); // the work of macInitHandler(); throws on failure
    void rollBackMacInit(std::size_t streamsBefore, std::size_t stopEventsBefore); // releases what a failed initMac() created
    void closeTimelineHandler(std::shared_ptr<void>& shPtrPayload);
    void exitHandler(std::shared_ptr<void>& shPtrPayload);
    void macSetupHandler(std::shared_ptr<void>& shPtrPayload);
    void applyFullSetup();
    void checkPreparationContext() const;
    void validatePreparation(const setup_replay::PreparationRequest& request) const;
    [[nodiscard]] setup_replay::PreparationResult dispatchPreparation(
            std::shared_ptr<cuMACTestMacSetupMsgPayload> payload, bool waitRsp);
    void macRunHandler(std::shared_ptr<void>& shPtrPayload);
    void setWaitValHandler(std::shared_ptr<void>& shPtrPayload);
    void evalHandler(std::shared_ptr<void>& shPtrPayload);
    void printHandler(std::shared_ptr<void>& shPtrPayload);
    void resetEvalHandler(std::shared_ptr<void>& shPtrPayload);
    void readSmIdsHandler(std::shared_ptr<void>& shPtrPayload);

    void run(const cuphy::cudaGreenContext& my_green_context);
    void createCuOrGreenCtx(const cuphy::cudaGreenContext& my_green_context); // also calls testWorker::createCuCtx() or testWorker::createCuGreenCtx() under the hood

    CUcontext m_ownerContext{};
    bool m_macInitialized = false;
    bool m_prepared = false;
    bool m_selectedValid = false;
    setup_replay::PreparationRequest m_selectedRequest;
    std::exception_ptr m_preparationFailure;

    uint32_t m_nStrmsMac = 0;       // number of parallel streams to execute mac workload, currently fix to 1
    uint32_t m_nItrsPerStrmMac = 0;       // number of iteration per stream
    uint32_t m_nMacSlots = 0; // number of cuMAC slots per pattern, currently 0 or 8
    // m_nMacSlots = m_nStrmsMac * m_nItrsPerStrmMac

    // Stream PRIOs
    uint32_t m_cuStrmPrioMac;

    // streams. Dim: m_nStrms
    std::vector<cuphy::stream> m_cuStrmsMac;

    // Pipeline handles. Dim: m_nStrms x 1
    std::vector<std::unique_ptr<cumac::cumacSubcontext>> m_macPipes; // Dim: m_nMacSlots = m_nStrmsMac * m_nItrsPerStrmMac
    std::vector<std::unique_ptr<cumac::cumacSubcontext>> m_macPipes_cpuRef; // Dim: m_nMacSlots = m_nStrmsMac * m_nItrsPerStrmMac

    std::unique_ptr<cuphy::event>  m_uqPtrMacIterStopEvent;

    std::vector<cuphy::event> m_stopEvents;       // Dim: m_nStrms * 8
    std::vector<cuphy::event> m_macInterSlotStartEventVec;  // Physical mask span + 1; provisioned during owner preparation.
    cubb::timeline::ImportedEvents m_slotBoundaryIpcEvents;
    cuphy::buffer<uint64_t, cuphy::device_alloc> m_timelineStartTimestamps_d;
    bool m_timelineDebugTimestamps = false;
    bool m_skipTimelineMacCompute = false;
    uint32_t m_timelineStartDelayUs = 0;
    uint64_t m_timelineDebugFrameId = 0;

    // start event
    std::unique_ptr<cuphy::event> m_uqPtrTimeStartEvent;
    // multiple MAC slots
    std::vector<cuphy::event>              m_timeMacSlotStartEvents;
    std::vector<cuphy::event>              m_timeMacSlotEndEvents;

    // timing objects.
    std::vector<float>                           m_totMacSlotStartTime; // Dim: nItrsPerStrm,  from common start event  -> each cuMAC slot start
    std::vector<float>                           m_totMacSlotEndTime; // Dim: nItrsPerStrm, from common start event  -> each cuMAC slot end

    // variable delay memory pointer
    bool m_internalTimer = false; // true: using internal timer, false: using external timer
    cuphy::buffer<uint64_t, cuphy::device_alloc> m_GPUtime_d;

    // evaluation objects
    std::vector<std::vector<uint32_t>> m_maxNumCbErrors; // Dim: m_nStrms x m_nItrsPerStrm
    uint32_t                           m_nTimingItrs;

    // mac configurations
    bool                                         m_ref_check_mac;
    uint32_t                                     m_fp16Mode;
    bool                                         m_runMac;
    bool                                         m_macCtx;
    uint8_t                                      m_lightWeightFlagOffset;
    std::vector<uint8_t>                         m_macSlotRunFlag;  // Slot configuration for MAC

    // cuMAC kernel configurations, more details in cuMAC/src/cumacSubcontext.h (defaults; overridable via setCumacOptions from YAML)
    uint8_t m_modulesCalled[4] = {1, 1, 1, 1}; // UE selection, PRG allocation, layer selection, MCS selection: 0 disable, 1 enable
    int     m_cumacLightWeightFlag[kMaxMacSlotsPerPattern] = {1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2}; // 0 heavy; 1 light (SRS comp); 2 light (SRS load) per slot
    float   m_percSmNumThrdBlk[kMaxMacSlotsPerPattern] = {6.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f}; // percentage of SMs for thread blocks in light-weight kernels
    uint8_t m_halfPrecision = 0;      // 0 float32, 1 half
    uint8_t m_schAlg = 1;             // 0 RR, 1 PF
    uint8_t m_heteroUeSelCells = 0;   // 0 disabled, 1 heterogeneous UE selection across cells

    // AI-RAN trtEngine inference configuration (mirrors CumacOptions::airan_*).
    // m_airanInfer/config are always present so setCumacOptions can store them;
    // the inference pipes themselves only exist when AERIAL_CUMAC_AIRAN_ENABLE.
    uint8_t     m_airanInfer          = 0;
    std::string m_airanModelPath;
    std::string m_airanInputName      = "obs";
    std::string m_airanOutputName     = "logits";
    int         m_airanObsDim         = 487;
    int         m_airanActionDim      = 28;
    int         m_airanBatchSize      = 16;
    int         m_airanMaxBatchSize   = 16;
    uint8_t     m_airanUseCudaGraph   = 1;
    int         m_airanBuilderOptLevel = 5;
    std::string m_airanModelKind;
    std::string m_airanInferenceBackend;
    std::string m_airanIoMode;
#ifdef AERIAL_CUMAC_AIRAN_ENABLE
    // AI-RAN inference pipes (one per MAC slot), the inference-mode analogue of
    // m_macPipes. Driven through the same init/setup/run lifecycle.
    std::vector<std::unique_ptr<cumac_ml::cumacAiranSubcontext>> m_airanPipes; // Dim: m_nMacSlots
    std::string                                                  m_airanTvPath; // generated AI-RAN TV for this worker
    /**
     * @brief Create an AI-RAN test-vector file from the configured inference options.
     *
     * Sets m_airanTvPath to the generated file used to initialize the inference pipes.
     */
    void createAiranTvFromOptions();
#endif
};
#else
// Stub class when cuMAC is disabled - only declaration needed
class CuMACTestWorkerImpl : public testWorker {
public:
    CuMACTestWorkerImpl(std::string const& name, uint32_t workerId, int cpuId, int gpuId, int cpuThrdSchdPolicy, int cpuThrdPrio, uint32_t mpsSubctxSmCount, std::shared_ptr<testWrkrCmdQ>& cmdQ, std::shared_ptr<testWrkrRspQ>& rspQ, int uldlMode, uint32_t debugMessageLevel, bool useGreenContexts, const cuphy::cudaGreenContext& greenCtx) 
        : testWorker(name, workerId, cpuId, gpuId, cpuThrdSchdPolicy, cpuThrdPrio, mpsSubctxSmCount, cmdQ, rspQ, uldlMode, debugMessageLevel, useGreenContexts) {}
    
    void init(uint32_t, uint32_t, uint32_t, std::map<std::string, int>&, std::shared_ptr<cuphy::buffer<uint32_t, cuphy::pinned_alloc>>&, bool = true, uint32_t = 0, bool = false, uint8_t = 0) {}
    void macInit(std::vector<std::string>, uint32_t, bool, bool = true, const std::vector<CUipcEventHandle>& = {}) {}
    void macSetup(std::vector<std::string> files, std::vector<uint8_t> flags = {}, bool waitRsp = true) {
        (void)prepare({std::move(files), setup_replay::SetupPolicy::Full, std::move(flags)}, waitRsp);
    }
    [[nodiscard]] setup_replay::PreparationResult prepare(
            const setup_replay::PreparationRequest&, bool = true) {
        throw std::runtime_error("cuMAC preparation is unavailable in this build");
    }
    [[nodiscard]] setup_replay::PreparationResult restoreCurrentTrial(bool = true) {
        throw std::runtime_error("cuMAC trial restoration is unavailable in this build");
    }
    [[nodiscard]] setup_replay::PreparationResult prepareChannel(
            const setup_replay::PreparationRequest& request) { return prepare(request); }
    [[nodiscard]] setup_replay::PreparationResult restoreChannelCurrentTrial() {
        return restoreCurrentTrial();
    }

    void macRun(cudaEvent_t, std::shared_ptr<cuphy::event>&, bool, std::vector<cuphy::event>*) {}
    void setCumacOptions(const CumacOptions&) {}
    void closeTimeline() {}
    [[nodiscard]] std::optional<std::vector<float>> getTotMACSlotStartTime() { return std::nullopt; }
    [[nodiscard]] std::optional<std::vector<float>> getTotMacSlotEndTime() { return std::nullopt; }
    [[nodiscard]] std::optional<std::vector<cuphy::event>*> getMacInterSlotEventVecPtr() { return std::nullopt; }
};
#endif

//----------------------------------------------------------------------------------------------------------
// NullCuMACTestWorker - Null Object implementation when cuMAC is disabled
//----------------------------------------------------------------------------------------------------------
class NullCuMACTestWorker : public testWorker
{
public:
    NullCuMACTestWorker(std::string const& name, uint32_t workerId, int cpuId, int gpuId, int cpuThrdSchdPolicy, int cpuThrdPrio, uint32_t mpsSubctxSmCount, std::shared_ptr<testWrkrCmdQ>& cmdQ, std::shared_ptr<testWrkrRspQ>& rspQ, int uldlMode, uint32_t debugMessageLevel, bool useGreenContexts, const cuphy::cudaGreenContext& greenCtx)
        : testWorker(name, workerId, cpuId, gpuId, cpuThrdSchdPolicy, cpuThrdPrio, mpsSubctxSmCount, cmdQ, rspQ, uldlMode, debugMessageLevel, useGreenContexts) 
    {
        NVLOGW_FMT(NVLOG_TESTBENCH_MAC, "cuMAC support disabled - using null cuMACTestWorker implementation");
    }

    NullCuMACTestWorker(NullCuMACTestWorker const&) = delete;
    NullCuMACTestWorker& operator=(NullCuMACTestWorker const&) = delete;
    NullCuMACTestWorker(NullCuMACTestWorker&&) = default;
    NullCuMACTestWorker& operator=(NullCuMACTestWorker&&) = delete;
    virtual ~NullCuMACTestWorker() = default;
    
    // No-op implementations with identical signatures to CuMACTestWorkerImpl
    void init(uint32_t nStrms, uint32_t nItrsPerStrm, uint32_t nTimingItrs, std::map<std::string, int>& cuStrmPrioMap, std::shared_ptr<cuphy::buffer<uint32_t, cuphy::pinned_alloc>>& shPtrCpuGpuSyncFlag, bool waitRsp = true, uint32_t longPattern = 0, bool internalTimer = false, uint8_t lightWeightFlagOffset = 0) 
    {
        // No-op implementation
    }

    void macInit(std::vector<std::string> inFileNamesMac, uint32_t nMacSlots, bool ref_check_mac, bool waitRsp = true, const std::vector<CUipcEventHandle>& slotBoundaryIpcHandles = {})
    {
        // No-op implementation
    }

    void macSetup(std::vector<std::string> files, std::vector<uint8_t> flags = {}, bool waitRsp = true)
    {
        (void)prepare({std::move(files), setup_replay::SetupPolicy::Full, std::move(flags)}, waitRsp);
    }
    [[nodiscard]] setup_replay::PreparationResult prepare(
            const setup_replay::PreparationRequest&, bool = true) {
        throw std::runtime_error("cuMAC preparation is unavailable in this build");
    }
    [[nodiscard]] setup_replay::PreparationResult restoreCurrentTrial(bool = true) {
        throw std::runtime_error("cuMAC trial restoration is unavailable in this build");
    }
    [[nodiscard]] setup_replay::PreparationResult prepareChannel(
            const setup_replay::PreparationRequest& request) { return prepare(request); }
    [[nodiscard]] setup_replay::PreparationResult restoreChannelCurrentTrial() {
        return restoreCurrentTrial();
    }


    void macRun(cudaEvent_t startEvent, std::shared_ptr<cuphy::event>& shPtrStopEvent, bool waitRsp, std::vector<cuphy::event>* pdschInterSlotEventVec) 
    {
        // No-op implementation
    }

    void setCumacOptions(const CumacOptions&) {}
    void closeTimeline() {}

    [[nodiscard]] std::optional<std::vector<float>> getTotMACSlotStartTime() 
    { 
        return std::nullopt; 
    }

    [[nodiscard]] std::optional<std::vector<float>> getTotMacSlotEndTime() 
    { 
        return std::nullopt; 
    }

    [[nodiscard]] std::optional<std::vector<cuphy::event>*> getMacInterSlotEventVecPtr() 
    { 
        return std::nullopt; 
    }

private:
    void run(const cuphy::cudaGreenContext& my_green_context) 
    {
        // No-op implementation
    }
};

//----------------------------------------------------------------------------------------------------------
// Type selection using std::conditional_t
//----------------------------------------------------------------------------------------------------------
using CuMACTestWorkerType = std::conditional_t<cumac_enabled, CuMACTestWorkerImpl, NullCuMACTestWorker>;

// Alias for backward compatibility
using cuMACTestWorker = CuMACTestWorkerType;

#endif // !defined(CUMAC_TESTWRKR_HPP_INCLUDED_)
