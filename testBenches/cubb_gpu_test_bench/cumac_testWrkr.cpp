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

#include "cumac_testWrkr.hpp"
#include "timeline_ipc.hpp"

#include <charconv>

#ifdef AERIAL_CUMAC_ENABLE
// Real cuMAC implementation when enabled
#include "tvLoadingTest.h" // for comparing GPU and CPU results if ref_check_mac enabled

CuMACTestWorkerImpl::CuMACTestWorkerImpl(std::string const& name, uint32_t workerId, int cpuId, int gpuId, int cpuThrdSchdPolicy, int cpuThrdPrio, uint32_t mpsSubctxSmCount, std::shared_ptr<testWrkrCmdQ>& cmdQ, std::shared_ptr<testWrkrRspQ>& rspQ, int uldlMode, uint32_t debugMessageLevel, bool useGreenContexts, const cuphy::cudaGreenContext& greenCtx) :
    testWorker(name, workerId, cpuId, gpuId, cpuThrdSchdPolicy, cpuThrdPrio, mpsSubctxSmCount, cmdQ, rspQ, uldlMode, debugMessageLevel, useGreenContexts),
    m_nStrmsMac(0),
    m_runMac(false),
    m_fp16Mode(1),
    m_ref_check_mac(false)
{
    // Default cuMAC config (overridable via setCumacOptions from YAML)
    CumacOptions def;
    setCumacOptions(def);
    // Start worker thread
    m_thrd = std::thread(&CuMACTestWorkerImpl::run, this, std::cref(greenCtx));
}

void CuMACTestWorkerImpl::setCumacOptions(const CumacOptions& opts)
{
    for(int i = 0; i < 4; i++)
        m_modulesCalled[i] = opts.modules_called[i];
    for(int i = 0; i < kMaxMacSlotsPerPattern; i++)
    {
        m_cumacLightWeightFlag[i] = opts.cumac_light_weight_flag[i];
        m_percSmNumThrdBlk[i]     = opts.perc_sm_num_thrd_blk[i];
    }
    m_halfPrecision     = opts.half_precision;
    m_schAlg            = opts.sch_alg;
    m_heteroUeSelCells = opts.hetero_ue_sel_cells;

    // AI-RAN trtEngine inference options
    m_airanInfer          = opts.airan_infer;
    m_airanModelPath      = opts.airan_model_path;
    m_airanInputName      = opts.airan_input_name;
    m_airanOutputName     = opts.airan_output_name;
    m_airanObsDim         = opts.airan_obs_dim;
    m_airanActionDim      = opts.airan_action_dim;
    m_airanBatchSize      = opts.airan_batch_size;
    m_airanMaxBatchSize   = opts.airan_max_batch_size;
    m_airanUseCudaGraph   = opts.airan_use_cuda_graph;
    m_airanBuilderOptLevel = opts.airan_builder_opt_level;
    m_airanModelKind       = opts.airan_model_kind;
    m_airanInferenceBackend = opts.airan_inference_backend;
    m_airanIoMode          = opts.airan_io_mode;

#ifndef AERIAL_CUMAC_AIRAN_ENABLE
    if(m_airanInfer)
    {
        printf("ERROR: cumac_options.airan.infer=1 requires the test bench to be built with -DENABLE_CUMAC_AIRAN=ON\n");
        exit(1);
    }
#endif
}

#ifdef AERIAL_CUMAC_AIRAN_ENABLE
void CuMACTestWorkerImpl::createAiranTvFromOptions()
{
    if(m_airanModelPath.empty())
    {
        printf("ERROR: cumac_options.airan.infer=1 but airan.model_path is empty\n");
        exit(1);
    }

    cumac_ml::airanTvParams p;
    p.modelPath       = m_airanModelPath;
    p.inputName       = m_airanInputName;
    p.outputName      = m_airanOutputName;
    p.obsDim          = m_airanObsDim;
    p.actionDim       = m_airanActionDim;
    p.batchSize       = m_airanBatchSize;
    p.maxBatchSize    = m_airanMaxBatchSize;
    p.precision       = m_halfPrecision; // reuse the cuMAC precision flag (0 fp32, 1 fp16)
    p.useCudaGraph    = m_airanUseCudaGraph;
    p.builderOptLevel = m_airanBuilderOptLevel;
    p.modelKind        = m_airanModelKind;
    p.inferenceBackend = m_airanInferenceBackend;

    // One self-contained AI-RAN TV per worker (reused for all of its slots).
    m_airanTvPath = cumacAiranTvPath(m_name);
    cumac_ml::createAiranTv(m_airanTvPath, p);
    printf("cuMAC AI-RAN inference: wrote TV %s (model %s, model kind %s)\n", m_airanTvPath.c_str(),
           m_airanModelPath.c_str(), m_airanModelKind.empty() ? "trtEngine" : m_airanModelKind.c_str());
}
#endif

CuMACTestWorkerImpl::~CuMACTestWorkerImpl()
{
    // implicit call destructor of testWorker::~testWorker()
}

void CuMACTestWorkerImpl::createCuOrGreenCtx(const cuphy::cudaGreenContext& my_green_context)
{
    if (m_useGreenContexts)
    {
#if CUDA_VERSION >= 12040
        //createCuGreenCtx is a misnomer as the context has already been created.
        //Here we just set it for a given thread; each thread only has a single green context set as current
        testWorker::createCuGreenCtx(my_green_context);
#endif
    }
    else
    {
        testWorker::createCuCtx();
    }

    CU_CHECK(cuCtxGetCurrent(&m_ownerContext));
    m_uqPtrMacIterStopEvent     = std::make_unique<cuphy::event>(cudaEventDisableTiming);
    
    printf("\n--> Runs %d stream(s) in parallel", m_nStrmsMac);
    if(m_name.compare("MacTestWorker") == 0)
    {
        printf("\n--> Each stream processes %d cuMAC test-vector(s) in series\n\n", m_nItrsPerStrmMac);
    }
}

void CuMACTestWorkerImpl::run(const cuphy::cudaGreenContext& my_green_context)
{
    createCuOrGreenCtx(std::cref(my_green_context));

    DEBUG_TRACE("%s [tid %s][wrkrCtxId 0x%0lx currCtxId 0x%0lx]: Enter run loop for worker %d\n", m_name.c_str(), getThreadIdStr().c_str(), getCuCtxId(), getCurrCuCtxId(), m_wrkrId);
    for(;;)
    {
        std::shared_ptr<testWrkrCmdMsg> shPtrCmd;
        DEBUG_TRACE("%s id %d [tid %s][wrkrCtxId 0x%0lx currCtxId 0x%0lx]: run loop for worker\n", m_name.c_str(), m_wrkrId, getThreadIdStr().c_str(), getCuCtxId(), getCurrCuCtxId());
        // DEBUG_TRACE("Thread %s: Begin message receive\n", m_name.c_str());
        m_shPtrCmdQ->receive(shPtrCmd, m_wrkrId);
        DEBUG_TRACE("%s id %d [tid %s][wrkrCtxId 0x%0lx currCtxId 0x%0lx]: Received message: %s\n", m_name.c_str(), m_wrkrId, getThreadIdStr().c_str(), getCuCtxId(), getCurrCuCtxId(), TEST_WRKR_CMD_MSG_TO_STR[shPtrCmd->type]);

        // DEBUG_TRACE("Thread %s: Begin message processing: %s\n", m_name.c_str(), TEST_WRKR_CMD_MSG_TO_STR[shPtrMsg->type];
        msgProcess(shPtrCmd);
        if(COMMON_TEST_WRKR_CMD_MSG_EXIT == shPtrCmd->type) break;

        // DEBUG_TRACE("Thread %s: Processed message: %s\n", m_name.c_str(), TEST_WRKR_CMD_MSG_TO_STR[shPtrMsg->type]);
    }
    DEBUG_TRACE("%s [tid %s][wrkrCtxId 0x%0lx currCtxId 0x%0lx]: Exit run loop for worker %d\n", m_name.c_str(), getThreadIdStr().c_str(), getCuCtxId(), getCurrCuCtxId(), m_wrkrId);
}

// Start of sending receiving message functions
void CuMACTestWorkerImpl::init(uint32_t nStrms, uint32_t nItrsPerStrm, uint32_t nTimingItrs, std::map<std::string, int>& cuStrmPrioMap, std::shared_ptr<cuphy::buffer<uint32_t, cuphy::pinned_alloc>>& shPtrCpuGpuSyncFlag, bool waitRsp, uint32_t longPattern, bool internalTimer, uint8_t lightWeightFlagOffset)
{
    m_nStrmsMac             = nStrms;
    m_nItrsPerStrmMac       = nItrsPerStrm;
    m_nTimingItrs           = nTimingItrs; 
    m_longPattern           = longPattern;
    m_internalTimer         = internalTimer;
    m_lightWeightFlagOffset = lightWeightFlagOffset;

    if(m_longPattern < 0 || m_longPattern > 8)
    {
        NVLOGF_FMT(NVLOG_TESTBENCH_MAC, AERIAL_TESTBENCH_EVENT, "Invalid longPattern value in cuMACTestWorker : {}\n", m_longPattern);
    }
    
    // send init message
    auto shPtrPayload                 = std::make_shared<commnTestInitMsgPayload>();
    shPtrPayload->rsp                 = true;
    shPtrPayload->shPtrCpuGpuSyncFlag = shPtrCpuGpuSyncFlag;
    shPtrPayload->cuStrmPrioMap       = cuStrmPrioMap;
    
    auto shPtrMsg = std::make_shared<testWrkrCmdMsg>(COMMON_TEST_WRKR_CMD_MSG_INIT, m_wrkrId, shPtrPayload);
    DEBUG_TRACE("MainThread [tid %s][currCtxId 0x%0lx]: Sending message: %s\n", getThreadIdStr().c_str(), getCurrCuCtxId(), TEST_WRKR_CMD_MSG_TO_STR[shPtrMsg->type]);
    m_shPtrCmdQ->send(shPtrMsg);

    // response
    if(waitRsp)
    {
        std::shared_ptr<testWrkrRspMsg> shPtrRsp;
        m_shPtrRspQ->receive(shPtrRsp, COMMON_TEST_WRKR_RSP_MSG_INIT, m_wrkrId);
    }
}

void CuMACTestWorkerImpl::macInit(std::vector<std::string> inFileNamesMac, uint32_t nMacSlots, bool ref_check_mac, bool waitRsp, const std::vector<CUipcEventHandle>& slotBoundaryIpcHandles)
{
    if (nMacSlots > kMaxMacSlotsPerPattern) {
        printf("ERROR: nMacSlots (%u) exceeds kMaxMacSlotsPerPattern (%u)\n", nMacSlots, kMaxMacSlotsPerPattern);
        exit(1);
    }
    m_nMacSlots         = nMacSlots;
    m_ref_check_mac     = ref_check_mac;
    
    // Send initialization message
    auto shPtrPayload         = std::make_shared<cuMACTestMacInitMsgPayload>();
    shPtrPayload->rsp         = true;
    shPtrPayload->inFileNames = inFileNamesMac;
    shPtrPayload->slotBoundaryIpcHandles = slotBoundaryIpcHandles;

    if(inFileNamesMac.size() == 0)
    {
        m_runMac = false;
        return;
    }
    m_runMac    = true;
    auto shPtrMsg = std::make_shared<testWrkrCmdMsg>(CUMAC_TEST_WRKR_CMD_MSG_MAC_INIT, m_wrkrId, shPtrPayload);
    DEBUG_TRACE("MainThread [tid %s][currCtxId 0x%0lx]: Sending message: %s\n", getThreadIdStr().c_str(), getCurrCuCtxId(), TEST_WRKR_CMD_MSG_TO_STR[shPtrMsg->type]);
    m_shPtrCmdQ->send(shPtrMsg);
    // wait for response
    if(waitRsp)
    {
        std::shared_ptr<testWrkrRspMsg> shPtrRsp;
        m_shPtrRspQ->receive(shPtrRsp, CUMAC_TEST_WRKR_RSP_MSG_MAC_INIT, m_wrkrId);
        const auto& outcome = *std::static_pointer_cast<cuMACTestMacInitRspMsgPayload>(shPtrRsp->payload);
        if(outcome.failure)
            std::rethrow_exception(outcome.failure);
    }
}

void CuMACTestWorkerImpl::macSetup(std::vector<std::string> files,
        std::vector<uint8_t> flags, bool waitRsp)
{
    (void)prepare({std::move(files), setup_replay::SetupPolicy::Full, std::move(flags)}, waitRsp);
}

setup_replay::PreparationResult CuMACTestWorkerImpl::dispatchPreparation(
        std::shared_ptr<cuMACTestMacSetupMsgPayload> payload, bool waitRsp)
{
    payload->rsp = waitRsp;
    auto message = std::make_shared<testWrkrCmdMsg>(
            CUMAC_TEST_WRKR_CMD_MSG_MAC_SETUP, m_wrkrId, payload);
    m_shPtrCmdQ->send(message);
    if (!waitRsp)
        return {};
    std::shared_ptr<testWrkrRspMsg> response;
    m_shPtrRspQ->receive(response, CUMAC_TEST_WRKR_RSP_MSG_MAC_SETUP, m_wrkrId);
    const auto& outcome = *std::static_pointer_cast<cuMACTestMacSetupRspMsgPayload>(response->payload);
    if (outcome.failure)
        std::rethrow_exception(outcome.failure);
    return outcome.result;
}

setup_replay::PreparationResult CuMACTestWorkerImpl::prepare(
        const setup_replay::PreparationRequest& request, bool waitRsp)
{
    auto payload = std::make_shared<cuMACTestMacSetupMsgPayload>();
    payload->inFileNamesMac = request.files;
    payload->macSlotRunFlag = request.slot_run_flags;
    payload->policy = request.policy;
    return dispatchPreparation(std::move(payload), waitRsp);
}

setup_replay::PreparationResult CuMACTestWorkerImpl::restoreCurrentTrial(bool waitRsp)
{
    auto payload = std::make_shared<cuMACTestMacSetupMsgPayload>();
    payload->intent = cuMACTestMacSetupMsgPayload::Intent::RestoreCurrentTrial;
    return dispatchPreparation(std::move(payload), waitRsp);
}

void CuMACTestWorkerImpl::closeTimeline()
{
    auto message = std::make_shared<testWrkrCmdMsg>(
            CUMAC_TEST_WRKR_CMD_MSG_CLOSE_TIMELINE, m_wrkrId);
    m_shPtrCmdQ->send(message);
    std::shared_ptr<testWrkrRspMsg> response;
    m_shPtrRspQ->receive(response, CUMAC_TEST_WRKR_RSP_MSG_CLOSE_TIMELINE, m_wrkrId);
    const auto& outcome = *std::static_pointer_cast<cuMACTestTimelineCloseRspMsgPayload>(response->payload);
    if(outcome.failure)
        std::rethrow_exception(outcome.failure);
}

void CuMACTestWorkerImpl::macRun(cudaEvent_t startEvent, std::shared_ptr<cuphy::event>& shPtrStopEvent, bool waitRsp, std::vector<cuphy::event>* externalInterSlotEventVec)
{
    auto shPtrPayload                       = std::make_shared<cuMACTestMacRunMsgPayload>();
    shPtrPayload->rsp                       = true;
    shPtrPayload->startEvent                = startEvent;
    shPtrPayload->externalInterSlotEventVec = externalInterSlotEventVec; // external events for sync up on 500 us, not used if m_internalTimer = true

    auto shPtrMsg = std::make_shared<testWrkrCmdMsg>(CUMAC_TEST_WRKR_CMD_MSG_MAC_RUN, m_wrkrId, shPtrPayload);
    DEBUG_TRACE("MainThread [tid %s][currCtxId 0x%0lx]: Sending message: %s\n", getThreadIdStr().c_str(), getCurrCuCtxId(), TEST_WRKR_CMD_MSG_TO_STR[shPtrMsg->type]);

    m_shPtrCmdQ->send(shPtrMsg);

    if(waitRsp)
    {
        std::shared_ptr<testWrkrRspMsg> shPtrRsp;
        m_shPtrRspQ->receive(shPtrRsp, CUMAC_TEST_WRKR_RSP_MSG_MAC_RUN, m_wrkrId);
        cuMACTestMacRunRspMsgPayload& MacRunRspMsgPayload = *std::static_pointer_cast<cuMACTestMacRunRspMsgPayload>(shPtrRsp->payload);
        if (MacRunRspMsgPayload.failure)
            std::rethrow_exception(MacRunRspMsgPayload.failure);
        shPtrStopEvent                                            = MacRunRspMsgPayload.shPtrStopEvent;
    }
}

// End of sending receiving message functions
void CuMACTestWorkerImpl::msgProcess(std::shared_ptr<testWrkrCmdMsg>& shPtrMsg) // reference to shared_ptr optional (used for performance)
{
 using msgHandler_t = void (CuMACTestWorkerImpl::*)(std::shared_ptr<void> & shPtrPayload);

    static constexpr std::array<std::pair<testWrkrCmdMsgType, msgHandler_t>, 11> CUMAC_MSG_HANDLER_LUT{
        {{COMMON_TEST_WRKR_CMD_MSG_INIT, &CuMACTestWorkerImpl::initHandler},
         {COMMON_TEST_WRKR_CMD_MSG_EVAL, &CuMACTestWorkerImpl::evalHandler},
         {COMMON_TEST_WRKR_CMD_MSG_PRINT, &CuMACTestWorkerImpl::printHandler},
         {COMMON_TEST_WRKR_CMD_MSG_RESET_EVAL, &CuMACTestWorkerImpl::resetEvalHandler},
         {COMMON_TEST_WRKR_CMD_MSG_SET_WAIT_VAL, &CuMACTestWorkerImpl::setWaitValHandler},
         {COMMON_TEST_WRKR_CMD_MSG_READ_SM_IDS, &CuMACTestWorkerImpl::readSmIdsHandler},
         {COMMON_TEST_WRKR_CMD_MSG_EXIT, &CuMACTestWorkerImpl::exitHandler},
         {CUMAC_TEST_WRKR_CMD_MSG_MAC_INIT, &CuMACTestWorkerImpl::macInitHandler},
         {CUMAC_TEST_WRKR_CMD_MSG_MAC_SETUP, &CuMACTestWorkerImpl::macSetupHandler},
         {CUMAC_TEST_WRKR_CMD_MSG_MAC_RUN, &CuMACTestWorkerImpl::macRunHandler},
         {CUMAC_TEST_WRKR_CMD_MSG_CLOSE_TIMELINE, &CuMACTestWorkerImpl::closeTimelineHandler}}};
    const auto handler = std::find_if(CUMAC_MSG_HANDLER_LUT.begin(), CUMAC_MSG_HANDLER_LUT.end(),
            [&](const auto& entry) { return entry.first == shPtrMsg->type; });
    if (handler == CUMAC_MSG_HANDLER_LUT.end())
        throw std::invalid_argument("Message type is unsupported by the cuMAC worker");
    (this->*handler->second)(shPtrMsg->payload);
}

// Start of handler functions // TODO clean up init
void CuMACTestWorkerImpl::initHandler(std::shared_ptr<void>& shPtrPayload)
{
DEBUG_TRACE("%s id %d [tid %s][wrkrCtxId 0x%0lx currCtxId 0x%0lx]: initHandler\n", m_name.c_str(), m_wrkrId, getThreadIdStr().c_str(), getCuCtxId(), getCurrCuCtxId());

    commnTestInitMsgPayload const& initMsgPayload = *std::static_pointer_cast<commnTestInitMsgPayload>(shPtrPayload);

    m_thrdId = std::this_thread::get_id();
    setThrdProps();

    m_uqPtrTimeStartEvent = std::make_unique<cuphy::event>();

    // cuMAC timing vectors
    m_timeMacSlotStartEvents.resize(m_nItrsPerStrmMac);
    m_timeMacSlotEndEvents.resize(m_nItrsPerStrmMac);

    m_totMacSlotStartTime.resize(m_nItrsPerStrmMac);
    m_totMacSlotEndTime.resize(m_nItrsPerStrmMac);

    auto& cuStrmPrioMap = initMsgPayload.cuStrmPrioMap;
    m_cuStrmPrioMac   = (cuStrmPrioMap.find("MAC") != cuStrmPrioMap.end()) ? cuStrmPrioMap.at("MAC") : 0;
    printf("CUDA stream prios: MAC %d\n", m_cuStrmPrioMac);
#if 1
    m_shPtrGpuStartSyncFlag = initMsgPayload.shPtrCpuGpuSyncFlag;
    CU_CHECK(cuMemHostGetDevicePointer(&m_ptrGpuStartSyncFlag, m_shPtrGpuStartSyncFlag->addr(), 0));
#else
    static std::mutex syncFlagWriteMutex;
    {
        std::lock_guard<std::mutex> syncFlagWriteMutexLock(syncFlagWriteMutex);

        m_shPtrGpuStartSyncFlag = initMsgPayload.shPtrCpuGpuSyncFlag;
        CU_CHECK(cuMemHostGetDevicePointer(&m_ptrGpuStartSyncFlag, m_shPtrGpuStartSyncFlag->addr(), 0));
        CU_CHECK(cuStreamWriteValue32(reinterpret_cast<CUstream>(m_cuStrms[0].handle()), (CUdeviceptr)m_ptrGpuStartSyncFlag, m_wrkrId, 0));
        m_cuStrms[0].synchronize();
        printf("shPtrGpuStartSyncFlag %d, wrkrId %d\n", (*m_shPtrGpuStartSyncFlag)[0], m_wrkrId);
    }
#endif

    // send response
    if(initMsgPayload.rsp)
    {
        // Send init done response
        auto shPtrRspPayload      = std::make_shared<commnTestRspMsgPayload>();
        shPtrRspPayload->workerId = m_wrkrId;

        auto shPtrRsp = std::make_shared<testWrkrRspMsg>(COMMON_TEST_WRKR_RSP_MSG_INIT, m_wrkrId, shPtrRspPayload);
        m_shPtrRspQ->send(shPtrRsp);
    }
}

void CuMACTestWorkerImpl::macInitHandler(std::shared_ptr<void>& shPtrPayload)
{
    DEBUG_TRACE("%s id %d [tid %s][wrkrCtxId 0x%0lx currCtxId 0x%0lx]: macInitHandler\n", m_name.c_str(), m_wrkrId, getThreadIdStr().c_str(), getCuCtxId(), getCurrCuCtxId());

    // unpack message
    cuMACTestMacInitMsgPayload const& initMsgPayload  = *std::static_pointer_cast<cuMACTestMacInitMsgPayload>(shPtrPayload);
    // A failure, such as an inference backend this host cannot run, goes back to macInit(), which rethrows it on the
    // caller's thread: an exception escaping this worker thread would terminate the process.
    auto outcome      = std::make_shared<cuMACTestMacInitRspMsgPayload>();
    outcome->workerId = m_wrkrId;
    const std::size_t streamsBefore    = m_cuStrmsMac.size();
    const std::size_t stopEventsBefore = m_stopEvents.size();
    try
    {
        initMac(initMsgPayload);
    }
    catch(...)
    {
        outcome->failure = std::current_exception();
        m_runMac         = false;
        m_macInitialized = false;
        rollBackMacInit(streamsBefore, stopEventsBefore);
    }
    m_prepared = false;
    m_selectedValid = false;
    m_preparationFailure = nullptr;
    if(initMsgPayload.rsp)
    {
        auto shPtrRsp = std::make_shared<testWrkrRspMsg>(CUMAC_TEST_WRKR_RSP_MSG_MAC_INIT, m_wrkrId, outcome);
        m_shPtrRspQ->send(shPtrRsp);
    }
}

void CuMACTestWorkerImpl::initMac(cuMACTestMacInitMsgPayload const& initMsgPayload)
{
    std::vector<std::string>       inFileNamesMac  = initMsgPayload.inFileNames;

    // CUDA-DET-3.2: violation not fixed — this test intentionally exercises
    // cross-process slot alignment with CUDA IPC events. Removing IPC events
    // would change the test's coverage/behavior.
    m_slotBoundaryIpcEvents = cubb::timeline::ImportedEvents::open(
        initMsgPayload.slotBoundaryIpcHandles);
    const char* timelineDebug = std::getenv("CUBB_TIMELINE_DEBUG_TIMESTAMPS");
    m_timelineDebugTimestamps =
        !m_slotBoundaryIpcEvents.empty() && timelineDebug != nullptr &&
        std::string_view(timelineDebug) == "1";
    const char* skipTimelineMacCompute =
        std::getenv("CUBB_TIMELINE_SKIP_CUMAC_COMPUTE");
    m_skipTimelineMacCompute =
        !m_slotBoundaryIpcEvents.empty() && skipTimelineMacCompute != nullptr &&
        std::string_view(skipTimelineMacCompute) == "1";
    if(const char* timelineStartDelay =
           std::getenv("CUBB_TIMELINE_CUMAC_START_DELAY_US");
       !m_slotBoundaryIpcEvents.empty() && timelineStartDelay != nullptr)
    {
        const std::string_view delay_text(timelineStartDelay);
        uint32_t delayUs{};
        const auto parsed = std::from_chars(
            delay_text.data(), delay_text.data() + delay_text.size(), delayUs);
        if(parsed.ec != std::errc{} || parsed.ptr != delay_text.data() + delay_text.size() ||
           delayUs >= static_cast<uint32_t>(time_slot_duration))
        {
            throw std::runtime_error(
                "CUBB_TIMELINE_CUMAC_START_DELAY_US must be less than one slot");
        }
        m_timelineStartDelayUs = static_cast<uint32_t>(delayUs);
        NVLOGC_FMT(
            NVLOG_TAG_BASE_TESTBENCH,
            "Timeline control mode: cuMAC starts {} us after each imported slot boundary",
            m_timelineStartDelayUs);
    }
    if(m_skipTimelineMacCompute)
    {
        NVLOGW_FMT(
            NVLOG_TAG_BASE_TESTBENCH,
            "Timeline control mode: cuMAC setup is retained but timed cuMAC compute is disabled");
    }
    if(!m_slotBoundaryIpcEvents.empty())
    {
        // The last element records our local timing origin for clock correction.
        m_timelineStartTimestamps_d =
            cuphy::buffer<uint64_t, cuphy::device_alloc>(m_slotBoundaryIpcEvents.size() + 1);
    }

    if(inFileNamesMac.size() == 0)
    {
        m_runMac = false;
    }
    else
    {
        m_runMac = true;
#ifdef AERIAL_CUMAC_AIRAN_ENABLE
        if(m_airanInfer)
        {
            // AI-RAN inference mode does not use the cuMAC scheduler TVs or a CPU
            // reference; author the inference TV that drives every pipe.
            m_ref_check_mac = false;
            createAiranTvFromOptions();
        }
#endif

        // cuMAC runs in a single slot in DDDSUUDDDD patterns
        for(uint32_t strmIdx = 0; strmIdx < m_nStrmsMac; ++strmIdx)
        {
            m_stopEvents.emplace_back(cudaEventDisableTiming);
            m_cuStrmsMac.emplace_back(cudaStreamNonBlocking, m_cuStrmPrioMac);
        }

        // Packed active indices follow file order, independently of physical slots.
#ifdef AERIAL_CUMAC_AIRAN_ENABLE
        if (m_airanInfer)
            m_airanPipes.resize(m_nMacSlots);
        else
#endif
        {
            m_macPipes.resize(m_nMacSlots);
            if (m_ref_check_mac)
                m_macPipes_cpuRef.resize(m_nMacSlots);
        }
        // Resize timing events to m_nMacSlots (one per MAC run); initHandler may have used m_nItrsPerStrmMac
        m_timeMacSlotStartEvents.resize(m_nMacSlots);
        m_timeMacSlotEndEvents.resize(m_nMacSlots);
        m_totMacSlotStartTime.resize(m_nMacSlots);
        m_totMacSlotEndTime.resize(m_nMacSlots);
        for(uint32_t strmIdx = 0; strmIdx < m_nStrmsMac; ++strmIdx)
        {
            for(uint32_t itrPerStrmIdx = 0; itrPerStrmIdx < m_nItrsPerStrmMac; itrPerStrmIdx ++)
            {
                uint32_t macSlotIdx = itrPerStrmIdx * m_nStrmsMac + strmIdx;

#ifdef AERIAL_CUMAC_AIRAN_ENABLE
                if(m_airanInfer)
                {
                    // AI-RAN inference pipe (alternative to the cuMAC scheduler pipe).
                    m_airanPipes[macSlotIdx] = std::make_unique<cumac_ml::cumacAiranSubcontext>(m_airanTvPath, 1/*using GPU*/, m_halfPrecision/*precision*/, m_cuStrmsMac[strmIdx].handle(), m_airanIoMode);
                    continue; // no CPU reference for inference pipes
                }
#endif

                m_macPipes[macSlotIdx] = std::make_unique<cumac::cumacSubcontext>(inFileNamesMac[macSlotIdx], 1/*using GPU*/, m_halfPrecision/*using half precision*/, 0/*no RI-based layer selection*/, 0/*not Asim*/, m_heteroUeSelCells/*UE selection config*/, m_schAlg/*scheduling algorithm*/, m_modulesCalled /*UE selection, PRG allocation, layer selection, and MCS selection*/, m_cuStrmsMac[strmIdx].handle()); // using cumac::cumacSubcontext class,

                if(m_ref_check_mac)
                {
                    m_macPipes_cpuRef[macSlotIdx] = std::make_unique<cumac::cumacSubcontext>(inFileNamesMac[macSlotIdx], 0/*using CPU*/, m_halfPrecision/*using half precision*/, 0/*no RI-based layer selection*/, 0/*not Asim*/, m_heteroUeSelCells/*UE selection config*/, m_schAlg/*scheduling algorithm*/, m_modulesCalled /*UE selection, PRG allocation, layer selection, and MCS selection*/, m_cuStrmsMac[strmIdx].handle()); // using cumac::cumacSubcontext class,

                    // TODO: GPU and CPU per slot solution might not match if using half precision on GPU
                    if(m_halfPrecision)
                    {
                        printf("Warning: Using half precision, per-slot reference check may fail!\n"); // long-term performance matach
                    }
                }
            }
        }

        for(uint32_t strmIdx = 0; strmIdx < m_nStrmsMac; ++strmIdx)
        {
            CUDA_CHECK(cudaStreamSynchronize(m_cuStrmsMac[strmIdx].handle())); // sync steams for data copy
        }
    }
    m_macInitialized = !inFileNamesMac.empty();
}

void CuMACTestWorkerImpl::rollBackMacInit(std::size_t streamsBefore, std::size_t stopEventsBefore)
{
    // The attempt's pipes may still have uploads queued on its streams.
    for(std::size_t strmIdx = streamsBefore; strmIdx < m_cuStrmsMac.size(); ++strmIdx)
    {
        (void)cuStreamSynchronize(m_cuStrmsMac[strmIdx].handle());
    }
    // The pipes run on the streams [0, m_nStrmsMac): they go before the attempt's streams when they use them.
    if(streamsBefore < m_nStrmsMac)
    {
#ifdef AERIAL_CUMAC_AIRAN_ENABLE
        m_airanPipes.clear();
#endif
        m_macPipes.clear();
        m_macPipes_cpuRef.clear();
    }
    while(m_cuStrmsMac.size() > streamsBefore)
    {
        m_cuStrmsMac.pop_back();
    }
    while(m_stopEvents.size() > stopEventsBefore)
    {
        m_stopEvents.pop_back();
    }
}

void CuMACTestWorkerImpl::closeTimelineHandler([[maybe_unused]] std::shared_ptr<void>& shPtrPayload)
{
    auto outcome = std::make_shared<cuMACTestTimelineCloseRspMsgPayload>();
    try
    {
        checkPreparationContext();
        m_slotBoundaryIpcEvents.close();
        m_timelineDebugTimestamps = false;
        m_prepared = false;
        m_selectedValid = false;
    }
    catch(...)
    {
        outcome->failure = std::current_exception();
    }
    auto response = std::make_shared<testWrkrRspMsg>(
            CUMAC_TEST_WRKR_RSP_MSG_CLOSE_TIMELINE, m_wrkrId, outcome);
    m_shPtrRspQ->send(response);
}

void CuMACTestWorkerImpl::exitHandler(std::shared_ptr<void>& shPtrPayload)
{
    DEBUG_TRACE("%s id %d [tid %s][wrkrCtxId 0x%0lx currCtxId 0x%0lx]: exitHandler\n", m_name.c_str(), m_wrkrId, getThreadIdStr().c_str(), getCuCtxId(), getCurrCuCtxId());

    commnTestExitMsgPayload const& exitMsgPayload = *std::static_pointer_cast<commnTestExitMsgPayload>(shPtrPayload);
    if(exitMsgPayload.rsp)
    {
        // Send exit done response
        auto shPtrRspPayload      = std::make_shared<commnTestRspMsgPayload>();
        shPtrRspPayload->workerId = m_wrkrId;

        auto shPtrRsp = std::make_shared<testWrkrRspMsg>(COMMON_TEST_WRKR_RSP_MSG_EXIT, m_wrkrId, shPtrRspPayload);
        m_shPtrRspQ->send(shPtrRsp);
    }
}

void CuMACTestWorkerImpl::checkPreparationContext() const
{
    CUcontext current{};
    CU_CHECK(cuCtxGetCurrent(&current));
    if (!m_ownerContext || current != m_ownerContext)
        throw std::logic_error("cuMAC preparation requires its owning CUDA context");
}

void CuMACTestWorkerImpl::validatePreparation(const setup_replay::PreparationRequest& request) const
{
    switch (request.policy) {
    case setup_replay::SetupPolicy::Reuse:
    case setup_replay::SetupPolicy::Restore:
    case setup_replay::SetupPolicy::Full: break;
    default: throw std::invalid_argument("Invalid cuMAC preparation policy");
    }
    if (request.slot_run_flags.size() > kMaxMacSlotsPerPattern ||
        std::any_of(request.slot_run_flags.begin(), request.slot_run_flags.end(),
                [](uint8_t enabled) { return enabled > 1; }))
        throw std::invalid_argument("cuMAC slot flags must contain at most 15 binary entries");
    if (!m_slotBoundaryIpcEvents.empty() &&
        request.slot_run_flags.size() > m_slotBoundaryIpcEvents.size())
        throw std::invalid_argument("cuMAC slot mask exceeds imported cuPHY timeline");
    if (request.files.empty())
        return;
    if (!m_macInitialized || m_nStrmsMac == 0 || m_nItrsPerStrmMac == 0 ||
        m_nMacSlots == 0 || m_nMacSlots > kMaxMacSlotsPerPattern ||
        static_cast<uint64_t>(m_nStrmsMac) * m_nItrsPerStrmMac != m_nMacSlots ||
        request.files.size() != m_nMacSlots || m_cuStrmsMac.size() != m_nStrmsMac)
        throw std::invalid_argument("cuMAC preparation must match its initialized stream/instance shape");
    const auto active_slots = std::count(request.slot_run_flags.begin(), request.slot_run_flags.end(), uint8_t{1});
    if (active_slots != 0 && static_cast<size_t>(active_slots) != request.files.size())
        throw std::invalid_argument("cuMAC enabled slot count must match its selected input/instance count");
#ifdef AERIAL_CUMAC_AIRAN_ENABLE
    if (m_airanInfer) {
        if (m_airanPipes.size() != m_nMacSlots)
            throw std::logic_error("cuMAC inference instances do not match initialized shape");
        return;
    }
#endif
    if (m_macPipes.size() != m_nMacSlots ||
        (m_ref_check_mac && m_macPipes_cpuRef.size() != m_nMacSlots))
        throw std::logic_error("cuMAC scheduler instances do not match initialized shape");
}

setup_replay::PreparationResult CuMACTestWorkerImpl::prepareChannel(
        const setup_replay::PreparationRequest& request)
{
    m_prepared = false;
    m_selectedValid = false;
    try {
        checkPreparationContext();
        auto selection = request;
        if (selection.slot_run_flags.empty()) {
            const size_t slots = selection.files.empty() && !m_macSlotRunFlag.empty()
                    ? m_macSlotRunFlag.size() : m_nMacSlots;
            selection.slot_run_flags.assign(slots, selection.files.empty() ? 0 : 1);
        }
        validatePreparation(selection);
        CU_CHECK(cuCtxSynchronize());
        if (m_internalTimer) {
            if (m_GPUtime_d.size() == 0)
                m_GPUtime_d = cuphy::buffer<uint64_t, cuphy::device_alloc>(1);
            const size_t clock_events = selection.slot_run_flags.size() + 1;
            while (m_macInterSlotStartEventVec.size() > clock_events)
                m_macInterSlotStartEventVec.pop_back();
            m_macInterSlotStartEventVec.reserve(clock_events);
            while (m_macInterSlotStartEventVec.size() < clock_events)
                m_macInterSlotStartEventVec.emplace_back(cudaEventDisableTiming);
        }
        m_selectedRequest = std::move(selection);
        m_macSlotRunFlag = m_selectedRequest.slot_run_flags;
        m_runMac = !m_selectedRequest.files.empty() &&
                std::any_of(m_macSlotRunFlag.begin(), m_macSlotRunFlag.end(),
                        [](uint8_t enabled) { return enabled != 0; });
        applyFullSetup();
        setup_replay::PreparationResult result{};
        result.reusable = !m_runMac;
        result.resources_changed = m_runMac;
        result.bindings_changed = m_runMac;
        result.dataset_loads = m_runMac ? 1 : 0;
        result.pipeline_setups = m_runMac ? 1 : 0;
        m_selectedValid = true;
        m_prepared = true;
        m_preparationFailure = nullptr;
        return result;
    } catch (...) {
        m_preparationFailure = std::current_exception();
        throw;
    }
}

setup_replay::PreparationResult CuMACTestWorkerImpl::restoreChannelCurrentTrial()
{
    const bool was_prepared = m_prepared;
    m_prepared = false;
    try {
        checkPreparationContext();
        if (m_preparationFailure)
            std::rethrow_exception(m_preparationFailure);
        if (!m_selectedValid || !was_prepared)
            throw std::logic_error("cuMAC restoration requires successful preparation");
        validatePreparation(m_selectedRequest);
        CU_CHECK(cuCtxSynchronize());
        applyFullSetup();
        setup_replay::PreparationResult result{};
        result.reusable = !m_runMac;
        result.bindings_changed = m_runMac;
        result.dataset_loads = m_runMac ? 1 : 0;
        result.pipeline_setups = m_runMac ? 1 : 0;
        result.buffer_restores = m_runMac ? 1 : 0;
        m_prepared = true;
        m_preparationFailure = nullptr;
        return result;
    } catch (...) {
        m_preparationFailure = std::current_exception();
        throw;
    }
}

void CuMACTestWorkerImpl::macSetupHandler(std::shared_ptr<void>& shPtrPayload)
{
    const auto& payload = *std::static_pointer_cast<cuMACTestMacSetupMsgPayload>(shPtrPayload);
    auto outcome = std::make_shared<cuMACTestMacSetupRspMsgPayload>();
    outcome->workerId = m_wrkrId;
    try {
        outcome->result = (payload.intent == cuMACTestMacSetupMsgPayload::Intent::RestoreCurrentTrial)
                ? restoreChannelCurrentTrial()
                : prepareChannel({payload.inFileNamesMac, payload.policy, payload.macSlotRunFlag});
    } catch (...) {
        outcome->failure = std::current_exception();
    }
    if (payload.rsp) {
        auto response = std::make_shared<testWrkrRspMsg>(
                CUMAC_TEST_WRKR_RSP_MSG_MAC_SETUP, m_wrkrId, outcome);
        m_shPtrRspQ->send(response);
    }
}

void CuMACTestWorkerImpl::applyFullSetup()
{
    const auto& inFileNamesMac = m_selectedRequest.files;
    if(m_runMac)
    {
        uint32_t runIdx = 0;
        const uint32_t nSlotConfig = static_cast<uint32_t>(m_macSlotRunFlag.size());
        for(uint32_t slotIdx = 0; slotIdx < nSlotConfig; ++slotIdx)
        {
            if(m_macSlotRunFlag[slotIdx] != 0)
            {
                const uint32_t strmIdx = runIdx % m_nStrmsMac;

#ifdef AERIAL_CUMAC_AIRAN_ENABLE
                if(m_airanInfer)
                {
                    if(runIdx < m_airanPipes.size())
                    {
                        // Bind the engine I/O for this inference pipe and prime it
                        // once (also triggers CUDA Graph capture when enabled).
                        m_airanPipes[runIdx]->setup(m_airanTvPath, m_cuStrmsMac[strmIdx].handle());
                        m_airanPipes[runIdx]->run(m_cuStrmsMac[strmIdx].handle());
                    }
                    runIdx++;
                    continue;
                }
#endif

                if(runIdx >= m_macPipes.size() || runIdx >= inFileNamesMac.size())
                {
                    throw std::logic_error("cuMAC setup exceeded its validated instance shape");
                }

                const uint32_t lwSlot = (slotIdx + nSlotConfig - (m_lightWeightFlagOffset % nSlotConfig)) % nSlotConfig;
                m_macPipes[runIdx]->setup(inFileNamesMac[runIdx], m_cumacLightWeightFlag[lwSlot], m_percSmNumThrdBlk[lwSlot], m_cuStrmsMac[strmIdx].handle());

                if(m_cumacLightWeightFlag[lwSlot] <= 2)
                {
                    m_macPipes[runIdx]->run(m_cuStrmsMac[strmIdx].handle());
                }

                if(m_ref_check_mac)
                {
                    m_macPipes_cpuRef[runIdx]->setup(inFileNamesMac[runIdx], m_cumacLightWeightFlag[lwSlot], m_percSmNumThrdBlk[lwSlot], m_cuStrmsMac[strmIdx].handle());
                }
                runIdx++;
            }
        }

        for(uint32_t strmIdx = 0; strmIdx < m_nStrmsMac; ++strmIdx)
        {
            CUDA_CHECK(cudaStreamSynchronize(m_cuStrmsMac[strmIdx].handle())); // sync steams for data copy
        }
    }
}

// Run func and record time
void CuMACTestWorkerImpl::macRunHandler(std::shared_ptr<void>& shPtrPayload)
{
    DEBUG_TRACE("%s id %d [tid %s][wrkrCtxId 0x%0lx currCtxId 0x%0lx]: macRunHandler\n", m_name.c_str(), m_wrkrId, getThreadIdStr().c_str(), getCuCtxId(), getCurrCuCtxId());

    cuMACTestMacRunMsgPayload& macRunMsgPayload = *std::static_pointer_cast<cuMACTestMacRunMsgPayload>(shPtrPayload);

    if (!m_prepared) {
        if (macRunMsgPayload.rsp) {
            auto outcome = std::make_shared<cuMACTestMacRunRspMsgPayload>();
            outcome->workerId = m_wrkrId;
            outcome->failure = m_preparationFailure ? m_preparationFailure :
                    std::make_exception_ptr(std::logic_error("cuMAC execution requires a prepared workload"));
            auto response = std::make_shared<testWrkrRspMsg>(
                    CUMAC_TEST_WRKR_RSP_MSG_MAC_RUN, m_wrkrId, outcome);
            m_shPtrRspQ->send(response);
        }
        return;
    }

    if (!m_runMac) {
        // A disabled selection is prepared successfully. Publish completion for
        // this trial and retain the slot clock consumed by a coupled MAC2 worker.
        const CUstream stream = m_uqPtrWrkrCuStrm->handle();
        CU_CHECK(cuStreamWaitEvent(stream, macRunMsgPayload.startEvent, 0));
        if (m_internalTimer && !m_macInterSlotStartEventVec.empty()) {
            get_gpu_time(m_GPUtime_d.addr(), m_uqPtrWrkrCuStrm->handle());
            for (size_t slot = 0; slot < m_macInterSlotStartEventVec.size(); ++slot) {
                if (slot != 0) {
                    gpu_ns_delay_until(m_GPUtime_d.addr(),
                            static_cast<uint64_t>(slot) * time_slot_duration * NS_PER_US,
                            m_uqPtrWrkrCuStrm->handle());
                }
                CU_CHECK(cuEventRecord(m_macInterSlotStartEventVec[slot].handle(), stream));
            }
        }
        CU_CHECK(cuEventRecord(m_shPtrStopEvent->handle(), stream));
    }

    if(m_runMac)
    {
        if (m_uldlMode == 5 || m_uldlMode == 6)
        {
        #if USE_NVTX
            nvtxRangePush("MAC");
        #endif

            // place holder to run cuMAC functions
            // common starting point, same with the first PDSCH
            CUDA_CHECK(cudaStreamWaitEvent(m_cuStrmsMac[0].handle(), macRunMsgPayload.startEvent, 0));
            if(!m_slotBoundaryIpcEvents.empty())
            {
                // Anchor timing to the publisher's slot zero, even when the
                // first enabled MAC slot is later in the physical pattern.
                CU_CHECK(cuStreamWaitEvent(
                    reinterpret_cast<CUstream>(m_cuStrmsMac[0].handle()),
                    m_slotBoundaryIpcEvents.front(),
                    0));
            }
            if(!m_slotBoundaryIpcEvents.empty())
            {
                get_gpu_time(m_timelineStartTimestamps_d.addr() + m_slotBoundaryIpcEvents.size(),
                             m_cuStrmsMac[0].handle());
            }
            CUDA_CHECK(cudaEventRecord(m_uqPtrTimeStartEvent->handle(), m_cuStrmsMac[0].handle()));
            
            if(m_internalTimer)
            {
                get_gpu_time(m_GPUtime_d.addr(), m_cuStrmsMac[0].handle()); // record start of time slot
                CUDA_CHECK(cudaEventRecord(m_macInterSlotStartEventVec[0].handle(), m_cuStrmsMac[0].handle()));
                // note: no initial delay is introduced in cuMAC internal timer
            } 

#if USE_NVTX
            static constexpr const char* macSlotRangeNames[] = {
                "MAC_SLOT_0", "MAC_SLOT_1", "MAC_SLOT_2", "MAC_SLOT_3", "MAC_SLOT_4",
                "MAC_SLOT_5", "MAC_SLOT_6", "MAC_SLOT_7", "MAC_SLOT_8", "MAC_SLOT_9"};
#endif
            const uint32_t nSlotConfig = static_cast<uint32_t>(m_macSlotRunFlag.size());
            uint32_t runIdx = 0;
            for(uint32_t slotIdx = 0; slotIdx < nSlotConfig; ++slotIdx)
            {
                if(m_macSlotRunFlag[slotIdx] != 0)
                {
                    const uint32_t macSlotIdx = runIdx; // contiguous enabled-run index
                    const uint32_t strmIdx = macSlotIdx % m_nStrmsMac;

#if USE_NVTX
                    nvtxRangePush(macSlotRangeNames[slotIdx % 10]);
#endif
                    if(strmIdx != 0)
                    {
                        CUDA_CHECK(cudaStreamWaitEvent(m_cuStrmsMac[strmIdx].handle(), macRunMsgPayload.startEvent, 0));
                    }

                    if(m_internalTimer)
                    {
                        CUDA_CHECK(cudaStreamWaitEvent(m_cuStrmsMac[strmIdx].handle(), m_macInterSlotStartEventVec[slotIdx].handle(), 0)); // wait for slot boundaries
                    }
                    else if(macRunMsgPayload.externalInterSlotEventVec != nullptr)
                    {
                        if(slotIdx < macRunMsgPayload.externalInterSlotEventVec->size())
                        {
                            CUDA_CHECK(cudaStreamWaitEvent(m_cuStrmsMac[strmIdx].handle(), (*macRunMsgPayload.externalInterSlotEventVec)[slotIdx].handle(), 0));
                        }
                        else
                        {
                            printf("WARNING: externalInterSlotEventVec out of bounds (slotIdx=%u, size=%zu), skipping wait\n", slotIdx, macRunMsgPayload.externalInterSlotEventVec->size());
                        }
                    }
                    else if(!m_slotBoundaryIpcEvents.empty())
                    {
                        if(slotIdx < m_slotBoundaryIpcEvents.size())
                        {
                            CU_CHECK(cuStreamWaitEvent(
                                reinterpret_cast<CUstream>(m_cuStrmsMac[strmIdx].handle()),
                                m_slotBoundaryIpcEvents[slotIdx],
                                0));
                        }
                        else
                        {
                            throw std::logic_error("cuMAC execution exceeded its validated imported timeline");
                        }
                    }

                    if(!m_slotBoundaryIpcEvents.empty() &&
                       m_timelineStartDelayUs > 0)
                    {
                        // CUDA-DET-3.1: violation not fixed — this test-only
                        // delay intentionally matches the existing PDSCH GPU
                        // delay primitive; changing it would alter the
                        // experiment's timing behavior. Suppress or fix in a
                        // follow-up production architecture.
                        gpu_us_delay(
                            m_timelineStartDelayUs,
                            0,
                            m_cuStrmsMac[strmIdx].handle(),
                            1);
                    }

                    if(m_timelineDebugTimestamps &&
                       slotIdx < m_timelineStartTimestamps_d.size())
                    {
                        // Debug-only perturbation: this sample executes only
                        // after the imported cuPHY event releases this stream.
                        get_gpu_time(
                            m_timelineStartTimestamps_d.addr() + slotIdx,
                            m_cuStrmsMac[strmIdx].handle());
                    }
                    CUDA_CHECK(cudaEventRecord(m_timeMacSlotStartEvents[macSlotIdx].handle(), m_cuStrmsMac[strmIdx].handle()));

                    if(!m_skipTimelineMacCompute)
                    {
#ifdef AERIAL_CUMAC_AIRAN_ENABLE
                        if(m_airanInfer)
                        {
                            if(macSlotIdx < m_airanPipes.size())
                            {
                                // run trtEngine inference for this slot (GPU sharing with cuPHY)
                                m_airanPipes[macSlotIdx]->run(m_cuStrmsMac[strmIdx].handle());
                            }
                            else
                            {
                                printf("ERROR: macRunHandler macSlotIdx (%u) out of bounds (m_airanPipes=%zu)\n",
                                       macSlotIdx, m_airanPipes.size());
                            }
                        }
                        else
#endif
                        {
                            // run multi cell schedulers
                            m_macPipes[macSlotIdx]->run(m_cuStrmsMac[strmIdx].handle());
                        }
                    }

                    CUDA_CHECK(cudaEventRecord(m_timeMacSlotEndEvents[macSlotIdx].handle(), m_cuStrmsMac[strmIdx].handle()));
#if USE_NVTX
                    nvtxRangePop();
#endif
                    
                    if(m_ref_check_mac && !m_skipTimelineMacCompute)
                    {
                        m_macPipes_cpuRef[macSlotIdx]->run(m_cuStrmsMac[strmIdx].handle());
                                
                        bool pass = compareCpuGpuAllocSol(m_macPipes[macSlotIdx].get(), m_macPipes_cpuRef[macSlotIdx].get(), m_modulesCalled);

                        if(macSlotIdx == 0) // change this to any slot index from 0~7
                        {
                            saveToH5("gpuResultsTv.h5",
                            m_macPipes[macSlotIdx]->cellGrpUeStatusGpu.get(),
                            m_macPipes[macSlotIdx]->cellGrpPrmsGpu.get(),
                            m_macPipes[macSlotIdx]->schdSolGpu.get());
                            // CPU
                            saveToH5_CPU("cpuResultsTv.h5",
                            m_macPipes_cpuRef[macSlotIdx]->cellGrpUeStatusCpu.get(),
                            m_macPipes_cpuRef[macSlotIdx]->cellGrpPrmsCpu.get(),
                            m_macPipes_cpuRef[macSlotIdx]->schdSolCpu.get());
                        }
                        if (pass) 
                        {
                            printf("cuMAC REFERENCE CHECK at slot %d: PASSED, CPU and GPU scheduler solutions match! \n", macSlotIdx);
                        } 
                        else 
                        {
                            printf("cuMAC REFERENCE CHECK at slot %d: FAILED, CPU and GPU scheduler solutions do not match! \n", macSlotIdx);
                        }
                    }

                    runIdx++;
                }

                if(m_internalTimer && (slotIdx + 1) < m_macInterSlotStartEventVec.size())
                {
                    // record next slot boundary (end of this iteration)
                    uint64_t gpu_slot_start_time_offset_ns = static_cast<uint64_t>(slotIdx + 1) * (time_slot_duration * NS_PER_US);
                    gpu_ns_delay_until(m_GPUtime_d.addr(), gpu_slot_start_time_offset_ns, m_cuStrmsMac[0].handle());
                    CUDA_CHECK(cudaEventRecord(m_macInterSlotStartEventVec[slotIdx + 1].handle(), m_cuStrmsMac[0].handle()));
                }
            }

            // Join secondary streams after submission so clock progression can overlap their work.
            for(uint32_t strmIdx = 1; strmIdx < m_nStrmsMac; ++strmIdx)
            {
                CU_CHECK(cuEventRecord(m_stopEvents[strmIdx].handle(), m_cuStrmsMac[strmIdx].handle()));
                CU_CHECK(cuStreamWaitEvent(m_cuStrmsMac[0].handle(), m_stopEvents[strmIdx].handle(), 0));
            }
            // send GPU response message
            CUDA_CHECK(cudaEventRecord(m_shPtrStopEvent->handle(), m_cuStrmsMac[0].handle()));
        #if USE_NVTX
            nvtxRangePop();
        #endif
        }
        else
        {
            printf("cuMAC currently can only be run with long pattern ");
        }
    }   

    // send CPU response message
    if(macRunMsgPayload.rsp)
    {
        auto shPtrRspPayload            = std::make_shared<cuMACTestMacRunRspMsgPayload>();
        shPtrRspPayload->workerId       = m_wrkrId;
        shPtrRspPayload->shPtrStopEvent = m_shPtrStopEvent;

        auto shPtrRsp = std::make_shared<testWrkrRspMsg>(CUMAC_TEST_WRKR_RSP_MSG_MAC_RUN, m_wrkrId, shPtrRspPayload);
        m_shPtrRspQ->send(shPtrRsp);
    }
}

void CuMACTestWorkerImpl::setWaitValHandler(std::shared_ptr<void>& shPtrPayload)
{
    DEBUG_TRACE("%s id %d [tid %s][wrkrCtxId 0x%0lx currCtxId 0x%0lx]: setWaitValHandler\n", m_name.c_str(), m_wrkrId, getThreadIdStr().c_str(), getCuCtxId(), getCurrCuCtxId());

    commnTestSetWaitValCmdMsgPayload& setWaitValCmdMsgPayload = *std::static_pointer_cast<commnTestSetWaitValCmdMsgPayload>(shPtrPayload);

    // Wait on device value for all streams
    for(auto& cuStrm : m_cuStrmsMac)
    {

        CU_CHECK(cuStreamWaitValue32(cuStrm.handle(), m_ptrGpuStartSyncFlag, setWaitValCmdMsgPayload.syncFlagVal, CU_STREAM_WAIT_VALUE_GEQ));
    }

    if(setWaitValCmdMsgPayload.rsp)
    {
        // Send run completion response
        auto shPtrRspPayload      = std::make_shared<commnTestRspMsgPayload>();
        shPtrRspPayload->workerId = m_wrkrId;

        auto shPtrRsp = std::make_shared<testWrkrRspMsg>(COMMON_TEST_WRKR_RSP_MSG_SET_WAIT_VAL, m_wrkrId, shPtrRspPayload);
        m_shPtrRspQ->send(shPtrRsp);
    }
}

void CuMACTestWorkerImpl::evalHandler(std::shared_ptr<void>& shPtrPayload)
{
    DEBUG_TRACE("%s id %d [tid %s][wrkrCtxId 0x%0lx currCtxId 0x%0lx]: evalHandler\n", m_name.c_str(), m_wrkrId, getThreadIdStr().c_str(), getCuCtxId(), getCurrCuCtxId());
    commnTestEvalMsgPayload& evalMsgPayload = *std::static_pointer_cast<commnTestEvalMsgPayload>(shPtrPayload);

    float origin_correction_ms{};
    if(m_runMac && evalMsgPayload.timeline_origin_ns)
    {
        uint64_t local_origin{};
        CU_CHECK(cuMemcpyDtoH(&local_origin,
            reinterpret_cast<CUdeviceptr>(m_timelineStartTimestamps_d.addr() + m_slotBoundaryIpcEvents.size()),
            sizeof(local_origin)));
        origin_correction_ms = cubb::timeline::origin_correction_ms(
            local_origin, *evalMsgPayload.timeline_origin_ns);
    }

    if(m_runMac)
    {
        float       elapsedTimeMs = 0.0f;
        for(int macSlotIdx = 0; macSlotIdx < m_nMacSlots; macSlotIdx ++) // calculate MAC time among slots
        {
            // from common start event  -> each cuMAC slot end
            cudaError_t e = cudaEventElapsedTime(&elapsedTimeMs,
                                             m_uqPtrTimeStartEvent->handle(),
                                             m_timeMacSlotEndEvents[macSlotIdx].handle());

            if(cudaSuccess != e) throw cuphy::cuda_exception(e);

            m_totMacSlotEndTime[macSlotIdx] += elapsedTimeMs + origin_correction_ms; // Fixme: m_totMacSlotEndTime[macSlotIdx] = 0 when executing this

            // from common start event  -> each cuMAC slot start
            e             = cudaEventElapsedTime(&elapsedTimeMs,
                                    m_uqPtrTimeStartEvent->handle(),
                                    m_timeMacSlotStartEvents[macSlotIdx].handle());

            if(cudaSuccess != e) throw cuphy::cuda_exception(e);

            m_totMacSlotStartTime[macSlotIdx] += elapsedTimeMs + origin_correction_ms; // Fixme: m_totMacSlotStartTime[macSlotIdx] = 0 when executing this
        }
    }

    if(m_timelineDebugTimestamps && m_timelineStartTimestamps_d.size() > 0)
    {
        const cuphy::buffer<uint64_t, cuphy::pinned_alloc> timestamps_h(
            m_timelineStartTimestamps_d);
        for(size_t slotIdx = 0; slotIdx < timestamps_h.size(); ++slotIdx)
        {
            if(slotIdx >= m_macSlotRunFlag.size() || m_macSlotRunFlag[slotIdx] == 0)
            {
                continue;
            }
            printf("[TIMELINE_GPU_TS] role=cuMAC frame=%llu slot=%zu gpu_ns=%llu\n",
                   static_cast<unsigned long long>(m_timelineDebugFrameId),
                   slotIdx,
                   static_cast<unsigned long long>(timestamps_h[slotIdx]));
        }
        ++m_timelineDebugFrameId;
    }

    // send response
    if(evalMsgPayload.rsp)
    {
        // Send run completion response
        auto shPtrRspPayload      = std::make_shared<commnTestRspMsgPayload>();
        shPtrRspPayload->workerId = m_wrkrId;

        auto shPtrRsp = std::make_shared<testWrkrRspMsg>(COMMON_TEST_WRKR_RSP_MSG_EVAL, m_wrkrId, shPtrRspPayload);
        m_shPtrRspQ->send(shPtrRsp);
    }
}

void CuMACTestWorkerImpl::printHandler(std::shared_ptr<void>& shPtrPayload)
{
    DEBUG_TRACE("%s id %d [tid %s][wrkrCtxId 0x%0lx currCtxId 0x%0lx]: printHandler\n", m_name.c_str(), m_wrkrId, getThreadIdStr().c_str(), getCuCtxId(), getCurrCuCtxId());

    printf("\n%s worker # %d\n", m_name.c_str(), m_wrkrId);

    commnTestPrintMsgPayload& printMsgPayload = *std::static_pointer_cast<commnTestPrintMsgPayload>(shPtrPayload);

    // TODO: what do we need to print for cuMAC results

    // send response
    if(printMsgPayload.rsp)
    {
        // Send run completion response
        auto shPtrRspPayload      = std::make_shared<commnTestRspMsgPayload>();
        shPtrRspPayload->workerId = m_wrkrId;

        auto shPtrRsp = std::make_shared<testWrkrRspMsg>(COMMON_TEST_WRKR_RSP_MSG_PRINT, m_wrkrId, shPtrRspPayload);
        m_shPtrRspQ->send(shPtrRsp);
    }
}

void CuMACTestWorkerImpl::resetEvalHandler(std::shared_ptr<void>& shPtrPayload)
{
    DEBUG_TRACE("%s id %d [tid %s][wrkrCtxId 0x%0lx currCtxId 0x%0lx]: resetEvalHandler\n", m_name.c_str(), m_wrkrId, getThreadIdStr().c_str(), getCuCtxId(), getCurrCuCtxId());

    commnTestResetEvalMsgPayload& resetEvalPayload = *std::static_pointer_cast<commnTestResetEvalMsgPayload>(shPtrPayload);

    // reset timers (one per MAC run)
    for(uint32_t itrIdx = 0; itrIdx < m_nMacSlots; ++itrIdx)
    {
        m_totMacSlotStartTime[itrIdx] = 0;
        m_totMacSlotEndTime[itrIdx]   = 0;
    }

    // send response
    if(resetEvalPayload.rsp)
    {
        // Send run completion response
        auto shPtrRspPayload      = std::make_shared<commnTestRspMsgPayload>();
        shPtrRspPayload->workerId = m_wrkrId;

        auto shPtrRsp = std::make_shared<testWrkrRspMsg>(COMMON_TEST_WRKR_RSP_MSG_RESET_EVAL, m_wrkrId, shPtrRspPayload);
        m_shPtrRspQ->send(shPtrRsp);
    }
}

void CuMACTestWorkerImpl::readSmIdsHandler(std::shared_ptr<void>& shPtrPayload)
{
    DEBUG_TRACE("%s id %d [tid %s][wrkrCtxId 0x%0lx currCtxId 0x%0lx]: readSmIdsHandler\n", m_name.c_str(), m_wrkrId, getThreadIdStr().c_str(), getCuCtxId(), getCurrCuCtxId());

    readSmIds();

    commnTestReadSmIdsCmdMsgPayload& readSmIdsCmdMsgPayload = *std::static_pointer_cast<commnTestReadSmIdsCmdMsgPayload>(shPtrPayload);
    if(readSmIdsCmdMsgPayload.rsp)
    {
        // Send run completion response
        auto shPtrRspPayload            = std::make_shared<commnTestReadSmIdsRspMsgPayload>();
        shPtrRspPayload->workerId       = m_wrkrId;
        shPtrRspPayload->shPtrWaitEvent = m_shPtrRdSmIdWaitEvent;

        auto shPtrRsp = std::make_shared<testWrkrRspMsg>(COMMON_TEST_WRKR_RSP_MSG_READ_SM_IDS, m_wrkrId, shPtrRspPayload);
        m_shPtrRspQ->send(shPtrRsp);
    }
}

std::optional<std::vector<float>> CuMACTestWorkerImpl::getTotMACSlotStartTime()
{
    return m_totMacSlotStartTime;
}
std::optional<std::vector<float>> CuMACTestWorkerImpl::getTotMacSlotEndTime()
{
    return m_totMacSlotEndTime;
}
std::optional<std::vector<cuphy::event>*> CuMACTestWorkerImpl::getMacInterSlotEventVecPtr()
{
    return &m_macInterSlotStartEventVec;
}

#endif // AERIAL_CUMAC_ENABLE
