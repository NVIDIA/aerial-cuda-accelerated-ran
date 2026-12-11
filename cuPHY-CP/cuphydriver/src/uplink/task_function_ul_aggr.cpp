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

#define TAG (NVLOG_TAG_BASE_CUPHY_DRIVER + 25) // "DRV.FUNC_UL"

#include "cuphydriver_api.hpp"
#include "cuda_driver_utils/cuda_driver_utils.hpp"
#include <cstdio>
#include "app_config.hpp"
#include "constant.hpp"
#include "context.hpp"
#include "time.hpp"
#include "task.hpp"
#include "cell.hpp"
#include "slot_map_dl.hpp"
#include "worker.hpp"
#include "nvlog.hpp"
#include "exceptions.hpp"
#include "order_entity.hpp"
#include "aerial/casts/casts.hpp"
#include "ulpia_st9_rx.hpp"
#include "ulpia_st10_rx.hpp"
#include <algorithm>
#include <limits>
#include <unordered_map>
#include "aerial-fh-driver/oran.hpp"
#include <sched.h>
#include "task_instrumentation/task_instrumentation_v3.hpp"
#include "task_instrumentation/factories/task_instrumentation_v3_factories.hpp"
#include "memtrace.h"
#include "nvlog_fmt.hpp"
#include "cuphy_pti.hpp"
#include "cupti_helper.hpp"
#include <optional>
#include "scf_5g_fapi.h"
#include "cuphyoam.hpp"
#include "ul_pcap_capture_thread.hpp"

namespace {

enum class EarlyHarq : uint8_t { Unknown, Absent, Present };

/**
 * Publish early-HARQ flags, then release-store PUSCH setup done.
 *
 * The three flags are stored before setSetupStatus(CH_SETUP_DONE_NO_ERROR).
 * early_harq_state() reads them only after that status is visible.
 *
 * @param[in,out] slot_map Receives the early-HARQ, early-SCH, and front-loaded DMRS flags
 * @param[in,out] pusch Source of those flags, and the setup-status store
 */
void publish_pusch_setup_done(SlotMapUl& slot_map, PhyPuschAggr& pusch)
{
    const auto* const out = pusch.getPuschDynParams()->pDataOut;
    slot_map.setIsEarlyHarqPresent(out->isEarlyHarqPresent);
    slot_map.setIsEarlySchCbDecodePresent(out->isEarlySchCbDecodePresent);
    slot_map.setIsFrontLoadedDmrsPresent(out->isFrontLoadedDmrsPresent);
    // RELEASE (setSetupStatus): pairs with the acquire in early_harq_state().
    pusch.setSetupStatus(CH_SETUP_DONE_NO_ERROR);
}

/**
 * Classify early HARQ from the PUSCH setup and run status.
 *
 * channels_ended is used only while setup is CH_SETUP_NOT_DONE.
 *
 * @param[in] slot_map Read for the early-HARQ-present flag
 * @param[in] pusch Read for setup status and run status
 * @param[in] channels_ended True once every channel task has ended
 * @return EarlyHarq::Unknown when setup is CH_SETUP_NOT_DONE and
 *         channels_ended is false, or when setup is CH_SETUP_DONE_NO_ERROR,
 *         early HARQ is present, and run status is CH_RUN_NOT_DONE
 * @return EarlyHarq::Absent when setup is CH_SETUP_NOT_DONE and
 *         channels_ended is true, when setup is CH_SETUP_DONE_ERROR, or
 *         when setup is CH_SETUP_DONE_NO_ERROR and early HARQ is not present
 * @return EarlyHarq::Present when setup is CH_SETUP_DONE_NO_ERROR, early
 *         HARQ is present, and run status is not CH_RUN_NOT_DONE
 */
[[nodiscard]] EarlyHarq early_harq_state(SlotMapUl& slot_map, PhyPuschAggr& pusch, const bool channels_ended)
{
    // ACQUIRE (getSetupStatus): pairs with the release in publish_pusch_setup_done().
    const ch_setup_status_t setup = pusch.getSetupStatus();
    if(setup == CH_SETUP_NOT_DONE)
    {
        // Every channel task ended without a PUSCH setup: setup was skipped.
        return channels_ended ? EarlyHarq::Absent : EarlyHarq::Unknown;
    }
    if(setup == CH_SETUP_DONE_ERROR || slot_map.getIsEarlyHarqPresent() != 1)
    {
        return EarlyHarq::Absent;
    }
    // ACQUIRE (getRunStatus): pairs with the release in setRunStatus() after run(PUSCH_RUN_SUB_SLOT_PROC).
    return (pusch.getRunStatus() == CH_RUN_NOT_DONE) ? EarlyHarq::Unknown : EarlyHarq::Present;
}

/**
 * Order entity ordinals [first, last) covering the task's cells [first_cell, end_cell).
 *
 * @param[in] slot_map Slot map that owns the cell ordinals.
 * @param[in] first_cell First cell in the task range.
 * @param[in] end_cell End of the task cell range.
 * @return [0, 0) when no cell is ordered. Otherwise, [first, last).
 */
std::pair<int, int> task_order_ordinal_span(const SlotMapUl* slot_map, const int first_cell, const int end_cell)
{
    int first = static_cast<int>(UL_MAX_CELLS_PER_SLOT);
    int last  = 0;
    for(int ii = first_cell; ii < end_cell; ii++)
    {
        const int ord = slot_map->getOrderOrdinal(ii);
        if(ord >= 0)
        {
            first = std::min(first, ord);
            last  = std::max(last, ord + 1);
        }
    }
    return (first < last) ? std::pair{first, last} : std::pair{0, 0};
}
} // namespace

int task_work_function_ul_aggr_bfw(Worker* worker, void* param, int first_cell, int num_cells, int num_ul_tasks)
{
    auto ctx = makeInstrumentationContextUL(param, worker);
    TaskInstrumentation ti(ctx, "UL Task BFW", 13);
    ti.add("Start Task");
    int                                                                          ret = 0;
    SlotMapUl*                                                                   slot_map = (SlotMapUl*)param;
    PhyDriverCtx*                                                                pdctx    = StaticConversion<PhyDriverCtx>(slot_map->getPhyDriverHandler()).get();
    t_ns                                                                         start_t_1, start_t_2, start_tx;
    t_ns end_time;
    int                                                                          sfn = 0, slot = 0;
    PhyUlBfwAggr* ulbfw = slot_map->aggr_ulbfw;
    sfn = slot_map->getSlot3GPP().sfn_;
    slot = slot_map->getSlot3GPP().slot_;
    std::optional<CuphyCuptiScopedExternalId> cuphy_cupti_scoped_external_id;
    if (pdctx->cuptiTracingEnabled()) {
        cuphy_cupti_scoped_external_id.emplace(slot_map->getSlot3GPP().t0_);
    }
    struct slot_command_api::ul_slot_callbacks ul_cb;
    std::array<uint32_t,UL_MAX_CELLS_PER_SLOT> cell_idx_list={};
    int cell_count=0;
    uint32_t cpu;
    ret = getcpu(&cpu, nullptr);
    if(ret != 0)
    {
        NVLOGE_FMT(TAG,AERIAL_CUPHYDRV_API_EVENT,"getcpu failed for {}", __FUNCTION__);
        goto exit_error;
    }

    if(ulbfw == nullptr) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "No ulbfw in SlotMap UL");
        goto exit_error;
    }

    NVLOGI_FMT(TAG,"UL Task (BFW) started CPU {} for Map {}, SFN slot ({},{})", cpu, slot_map->getId(), sfn, slot);

    start_t_1 = Time::nowNs();

    /////////////////////////////////////////////////////////////////////////////////////
    //// cuPHY Setup + Run
    /////////////////////////////////////////////////////////////////////////////////////

    PUSH_RANGE_PHYDRV((std::string("UL BFW") + std::to_string(slot_map->getId())).c_str(), 2);
    slot_map->timings.start_t_ul_bfw_cuda[0] = Time::nowNs();
    if (ulbfw) {
        try
        {
            ti.add("Cuda Setup");
            if (ulbfw->setup(slot_map->aggr_cell_list))
            {
                NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "UL BFW Setup returned error for Map {}",slot_map->getId());
                ulbfw->setSetupStatus(CH_SETUP_DONE_ERROR);
                //goto exit_error;
            }
            else
                ulbfw->setSetupStatus(CH_SETUP_DONE_NO_ERROR);

            slot_map->timings.start_t_ul_bfw_run[0] = Time::nowNs();

            ti.add("Cuda Run");
            if(ulbfw->run())
            {
                NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "UL BFW run returned error for Map {}",slot_map->getId());
                ulbfw->setRunStatus(CH_RUN_DONE_ERROR);
                slot_map->getCellMplaneIdxList(cell_idx_list,&cell_count);
                if(pdctx->getUlCb(ul_cb))
                {
                    NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Calling ul_tx_error_fn {}\n",__LINE__);
                    ul_cb.ul_tx_error_fn(ul_cb.ul_tx_error_fn_context, slot_map->getSlot3GPP(),SCF_FAPI_UL_BFW_CVI_REQUEST, SCF_ERROR_CODE_L1_UL_CH_ERROR,cell_idx_list,cell_count, false);
                }
                //goto exit_error;
            }
            else
                ulbfw->setRunStatus(CH_RUN_DONE_NO_ERROR);

            ti.add("Signal Completion");
            if(ulbfw->signalRunCompletionEvent(ulbfw->getStream(),false))
            {
                NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "ULBFW signalCompletion returned error");
                goto exit_error;
            }
            pdctx->recordUlBFWCompletion(sfn, slot);
        }
        PHYDRIVER_CATCH_EXCEPTIONS_FATAL_EXIT()
    }
    slot_map->timings.end_t_ul_bfw_cuda[0] = Time::nowNs();
    POP_RANGE_PHYDRV

    slot_map->setUlBfwEndTask();
    slot_map->addChannelEndTask();
    slot_map->addSlotEndTask();
    start_t_2 = Time::nowNs();

    ti.add("End Task");

    return 0;

//FIXME: abort the whole DL slot in case of error
exit_error:
    return -1;
}

int task_work_function_ul_aggr_1_pucch_pusch(Worker* worker, void* param, int first_cell, int num_cells, int num_ul_tasks) {
    auto ctx = makeInstrumentationContextUL(param, worker);
    TaskInstrumentation ti(ctx, "UL Task PUCCH and PUSCH", 20);
    ti.add("Start Task");
    SlotMapUl*                                                                   slot_map = (SlotMapUl*)param;
    int                                                                          ret = 0, i = 0;
    PhyPuschAggr* pusch = slot_map->aggr_pusch;
    PhyPuschAggr* const pusch_st1 = (pusch != nullptr && !pusch->isUlpiaSplit()) ? pusch : nullptr;
    PhyPucchAggr* pucch = slot_map->aggr_pucch;
    struct slot_command_api::slot_indication slot_ind = slot_map->getSlot3GPP();
    struct slot_command_api::oran_slot_ind slot_oran_ind = slot_command_api::to_oran_slot_format(slot_ind);
    Cell * cell_ptr = nullptr;
    OrderEntity * oentity = slot_map->aggr_order_entity;
    ULInputBuffer * ulbuf_st1 = nullptr;
    struct slot_command_api::ul_slot_callbacks ul_cb;
    std::array<uint32_t,UL_MAX_CELLS_PER_SLOT> cell_idx_list={};
    int cell_count=0;
    PhyDriverCtx* pdctx = StaticConversion<PhyDriverCtx>(slot_map->getPhyDriverHandler()).get();

    //Only run after ULC tasks have completed
    ti.add("ULC Tasks Complete Wait");
    int num_ulc_tasks = slot_map->getNumUlcTasks();
    ret = slot_map->waitULCTasksComplete(num_ulc_tasks);
    if(ret != 0)
    {
        NVLOGW_FMT(TAG,"task_work_function_ul_aggr_1_pucch_pusch timeout waiting for ULC Tasks, Slot Map {}",slot_map->getId());

        ti.add("Signal Channel End Task");
        slot_map->addChannelEndTask();
        slot_map->addSlotEndTask();

        ti.add("End Task");

        return 0;
    }

    //Check abort condition
    ti.add("Check Task Abort");
    if(slot_map->tasksAborted())
    {
        NVLOGW_FMT(TAG,"task_work_function_ul_aggr_1_pucch_pusch Task aborted for Slot Map {}",slot_map->getId());

        ti.add("Signal Channel End Task");
        slot_map->addChannelEndTask();
        slot_map->addSlotEndTask();

        ti.add("End Task");

        return 0;
    }

#ifdef ENABLE_FAPI_STORE_REPLAY
    // In replay mode with ULPI-A as the sole UL channel, Orderkernel1 is not enqueued
    // (skipped in emit_ul_order_kernel) and no regular IQ arrives.  When neither regular
    // PUSCH nor PUCCH is scheduled there is nothing for this task to do.
    // addChannelEndTask() is intentionally NOT called: task_work_function_ul_aggr_3
    // already excludes this task from num_non_ulc_tasks_to_ignore in ulpia_slot mode.
    if (pusch_st1 == nullptr && pucch == nullptr) {
        ti.add("End Task");
        slot_map->addSlotEndTask();
        return 0;
    }
#endif

    //Determine current sfn/slot
    int sfn, slot;
    sfn = slot_map->getSlot3GPP().sfn_;
    slot = slot_map->getSlot3GPP().slot_;

    std::optional<CuphyCuptiScopedExternalId> cuphy_cupti_scoped_external_id;
    if (pdctx->cuptiTracingEnabled()) {
        cuphy_cupti_scoped_external_id.emplace(slot_map->getSlot3GPP().t0_);
    }

    //Determine PUSCH Phase1, PUSCH Phase1, and PUCCH stream
    cudaStream_t* pusch_streams = pdctx->getUlOrderStreamsPusch();
    cudaStream_t* pucch_streams = pdctx->getUlOrderStreamsPucch();
    cudaStream_t phase1_stream;
    cudaStream_t phase2_stream;
    cudaStream_t pucch_stream;
    bool serialize_pucch_pusch = pdctx->serializePucchPusch();
    if(pdctx->splitUlCudaStreamsEnabled()) //Revisit for TDD pattern, Assume DDDSUUDDDD pattern
    {
        phase1_stream = ((slot % 10 == 3) || (slot % 10 == 4))? pusch_streams[PHASE1_SPLIT_STREAM1] : pusch_streams[PHASE1_SPLIT_STREAM2];
        phase2_stream = ((slot % 10 == 3) || (slot % 10 == 4))? pusch_streams[PHASE2_SPLIT_STREAM1] : pusch_streams[PHASE2_SPLIT_STREAM2];

        pucch_stream = ((slot % 10 == 3) || (slot % 10 == 4))? pucch_streams[0] : pucch_streams[1];
    }
    else
    {
        phase1_stream = pusch_streams[PHASE1_SPLIT_STREAM1];
        phase2_stream = pusch_streams[PHASE2_SPLIT_STREAM1];

        pucch_stream = pucch_streams[0];
    }

    //Determine current cpu
    uint32_t cpu;
    ret = getcpu(&cpu, nullptr);
    if(ret != 0)
    {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "getcpu failed for {}", __FUNCTION__);
        goto error_next;
    }


    ////PUCCH SETUP
    if(pucch != nullptr) {
        PUSH_RANGE_PHYDRV("UL_CUPHY_PUCCH_SETUP", 1);
        slot_map->timings.start_t_ul_pucch_cuda[0] = Time::nowNs();
        try {
            ti.add("PUCCH Cuda Setup");
            if(pucch->setup(slot_map->aggr_cell_list, slot_map->aggr_ulbuf_st1, pucch_stream))
            {
                NVLOGW_FMT(TAG,"PUCCH setup returned error for Map {}",slot_map->getId());
                pucch->setSetupStatus(CH_SETUP_DONE_ERROR);
            }
            else
                pucch->setSetupStatus(CH_SETUP_DONE_NO_ERROR);
        }
        PHYDRIVER_CATCH_EXCEPTIONS_FATAL_EXIT()
        POP_RANGE_PHYDRV
    }


    ////PUSCH SETUP
    if(pusch_st1 != nullptr) {
        PUSH_RANGE_PHYDRV("UL_CUPHY_PUSCH_SETUP", 1);
        slot_map->timings.start_t_ul_pusch_cuda[0] = Time::nowNs();
        try {
            ti.add("PUSCH Cuda Setup");
            if(pusch->setup(slot_map->aggr_cell_list, slot_map->aggr_ulbuf_st1, slot_map->aggr_ulbuf_tx_ulpia, slot_map->aggr_ulbuf_reeinv, phase1_stream, phase2_stream))
            {
                NVLOGW_FMT(TAG, "PUSCH setup returned error for Map {}",slot_map->getId());
                pusch->setSetupStatus(CH_SETUP_DONE_ERROR);
            }
            else
            {
                publish_pusch_setup_done(*slot_map, *pusch);
            }

        }
        PHYDRIVER_CATCH_EXCEPTIONS_FATAL_EXIT()
        POP_RANGE_PHYDRV
    }


    ////Pause CPU until order kernel is launched
    ti.add("Wait for Order Launch");
    if(!oentity->getOrderLaunchedStatus()){
        if(oentity->waitOrderLaunched(1*NS_X_MS))
        {
            NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "{}: waitOrderLaunched returned error for Map {}",__func__,slot_map->getId());
            goto error_next;
        }
    }

    ti.add("PUSCH Stream Wait");
    if(pusch_st1 != nullptr) {
            // Wait on Order kernel completion when PUSCH has no subslot work.
            if(!slot_map->hasPuschSubSlotWork()){
                oentity = slot_map->aggr_order_entity;
                pusch->waitToStartGPUEvent(oentity->getRunCompletionEvt(), phase1_stream);
            }
    }

    ////PUSCH RUN1
    if(pusch_st1 != nullptr) {
        PUSH_RANGE_PHYDRV("UL_CUPHY_PUSCH_RUN1", 1);
        slot_map->timings.start_t_ul_pusch_run[0] = Time::nowNs();
        try {

            ti.add("PUSCH Cuda Run");

            //Run call ordering used when running with PUSCH EH
            //PUSCH_RUN_EARLY_HARQ_PROC  = 1, // processing sub-slot OFDMs in early-HARQ + D2H copies of early-HARQ result
            //                                Note - runs on phase1_stream
            //PUSCH_RUN_FULL_SLOT_PROC   = 2, // processing full-slot OFDMs (aka non-early-HARQ)
            //                                Note - runs on phase1_stream
            //PUSCH_RUN_FULL_SLOT_COPY   = 3, // copying output of PUSCH_RUN_FULL_SLOT_PROC from GPU to CPU
            //                                Note - runs on phase2_stream

            //Run call ordering used when running without PUSCH EH
            //PUSCH_RUN_ALL_PHASES       = 4, // PUSCH_RUN_EARLY_HARQ_PROC + PUSCH_RUN_FULL_SLOT_PROC + PUSCH_RUN_FULL_SLOT_COPY
            //                                Note - this phase is just running all PUSCH run phases on both streams
            //                                PUSCH_RUN_EARLY_HARQ_PROC and PUSCH_RUN_FULL_SLOT_PROC still run on phase1_stream, PUSCH_RUN_FULL_SLOT_COPY still runs on phase2_stream
            if(slot_map->hasPuschSubSlotWork())
            {
                if(pusch->run(cuphyPuschRunPhase_t::PUSCH_RUN_SUB_SLOT_PROC))
                {
                    NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "PUSCH run phase PUSCH_RUN_SUB_SLOT_PROC returned error for Map {}",slot_map->getId());
                    pusch->setRunStatus(CH_RUN_DONE_ERROR);
                    slot_map->getCellMplaneIdxList(cell_idx_list,&cell_count);
                    if(pdctx->getUlCb(ul_cb))
                    {
                        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Calling ul_tx_error_fn {}\n",__LINE__);
                        ul_cb.ul_tx_error_fn(ul_cb.ul_tx_error_fn_context, slot_map->getSlot3GPP(),SCF_FAPI_UL_TTI_REQUEST, SCF_ERROR_CODE_L1_UL_CH_ERROR,cell_idx_list,cell_count, false);
                    }
                    //goto error_next;
                }
                else
                    pusch->setRunStatus(CH_RUN_DONE_NO_ERROR);
            }
        }
        PHYDRIVER_CATCH_EXCEPTIONS_FATAL_EXIT()
        POP_RANGE_PHYDRV
    }

    ////Pause pucch stream
    ti.add("PUCCH Stream Wait");
    if(pucch != nullptr) {
        oentity = slot_map->aggr_order_entity;
        pucch->waitToStartGPUEvent(oentity->getRunCompletionEvt(), pucch_stream);
    }

    ////PUCCH RUN
    if(pucch != nullptr) {
        PUSH_RANGE_PHYDRV("UL_CUPHY_PUCCH_RUN", 1);
        slot_map->timings.start_t_ul_pucch_run[0] = Time::nowNs();
        try {

            //If pusch eh enabled, have pucch stream wait on pusch eh
            if(serialize_pucch_pusch && pusch_st1 != nullptr)
            {
                if(slot_map->hasPuschSubSlotWork())
                {
                    pucch->waitToStartGPUEvent(pusch->getPuschStatParams()->subSlotCompletedEvent,pucch_stream);
                }
            }

            ti.add("PUCCH Cuda Run");
            if(pucch->run())
            {
                NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "PUCCH run returned error for Map {}",slot_map->getId());
                pucch->setRunStatus(CH_RUN_DONE_ERROR);
                slot_map->getCellMplaneIdxList(cell_idx_list,&cell_count);
                if(pdctx->getUlCb(ul_cb))
                {
                    NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Calling ul_tx_error_fn {}\n",__LINE__);
                    ul_cb.ul_tx_error_fn(ul_cb.ul_tx_error_fn_context, slot_map->getSlot3GPP(), SCF_FAPI_UL_TTI_REQUEST, SCF_ERROR_CODE_L1_UL_CH_ERROR,cell_idx_list,cell_count, false);
                }
                //goto error_next;
            }
            else
                pucch->setRunStatus(CH_RUN_DONE_NO_ERROR);

            ti.add("PUCCH Signal Completion");
            if(pucch->signalRunCompletionEvent(pucch_stream,false))
            {
                NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "PUCCH signalRunCompletionEvent returned error");
                goto error_next;
            }
        }
        PHYDRIVER_CATCH_EXCEPTIONS_FATAL_EXIT()
        slot_map->timings.end_t_ul_pucch_cuda[0] = Time::nowNs();
        POP_RANGE_PHYDRV
    }

    ////PUSCH RUN2
    if(pusch_st1 != nullptr) {
        PUSH_RANGE_PHYDRV("UL_CUPHY_PUSCH_RUN2", 1);
        try {

            //If pucch is enabled, have pusch stream wait on pucch
            if(serialize_pucch_pusch && pucch != nullptr) {
                pusch->waitToStartGPUEvent(pucch->getRunCompletionEvent(),phase1_stream);
            }

            if(slot_map->hasPuschSubSlotWork())
            {

                //NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Is this hit?");
#if 0
                // Potential test case 1 - periodically set the early exit flag to 1 for specific slot.
                //if ((sfn == 4) && (slot == 14)) {
                if (slot == 14) {
                   NVLOGC_FMT(TAG, "Will set slot early exit flag for sfn {} slot {} (one of EH or FL DMRS is present)", sfn, slot);
                   pusch->setWorkCancelFlag();
                }
#endif
                if(pusch->run(cuphyPuschRunPhase_t::PUSCH_RUN_FULL_SLOT_PROC))
                {
                    NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "PUSCH run phase PUSCH_RUN_FULL_SLOT_PROC returned error for Map {}",slot_map->getId());
                    pusch->setRunStatus(CH_RUN_DONE_ERROR);
                    slot_map->getCellMplaneIdxList(cell_idx_list,&cell_count);
                    if(pdctx->getUlCb(ul_cb))
                    {
                        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Calling ul_tx_error_fn {}\n",__LINE__);
                        ul_cb.ul_tx_error_fn(ul_cb.ul_tx_error_fn_context, slot_map->getSlot3GPP(), SCF_FAPI_UL_TTI_REQUEST, SCF_ERROR_CODE_L1_UL_CH_ERROR,cell_idx_list,cell_count, false);
                    }
                    //goto error_next;
                }
                else
                    pusch->setRunStatus(CH_RUN_DONE_NO_ERROR);
            }
            else
            {

                //Note: PUCCH gets to run before all phases of PUSCH if running non-EH
                //This is to accomodate (d) variant where all early UCI is on PUCCH
#if 0
                // Potential test case 1 - periodically set the early exit flag to 1 for specific slot.
                //if ((sfn == 4) && (slot == 14)) {
                if (slot == 14) { // randomly selected
                   NVLOGC_FMT(TAG, "Will set slot early exit flag for sfn {} slot {}, neither EH nor FL DMRS present", sfn, slot);
                   pusch->setWorkCancelFlag();
                }
#endif
                if(pusch->run(cuphyPuschRunPhase_t::PUSCH_RUN_ALL_PHASES))
                {
                    NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "PUSCH run phase PUSCH_RUN_ALL_PHASES returned error for Map {}",slot_map->getId());
                    pusch->setRunStatus(CH_RUN_DONE_ERROR);
                    slot_map->getCellMplaneIdxList(cell_idx_list,&cell_count);
                    if(pdctx->getUlCb(ul_cb))
                    {
                        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Calling ul_tx_error_fn {}\n",__LINE__);
                        ul_cb.ul_tx_error_fn(ul_cb.ul_tx_error_fn_context, slot_map->getSlot3GPP(), SCF_FAPI_UL_TTI_REQUEST, SCF_ERROR_CODE_L1_UL_CH_ERROR,cell_idx_list,cell_count, false);
                    }
                    //goto error_next;
                }
                else
                    pusch->setRunStatus(CH_RUN_DONE_NO_ERROR);

                ti.add("PUSCH Signal Completion");
                if(pusch->signalRunCompletionEvent(phase2_stream,false))
                {
                    NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "PUSCH signalRunCompletionEvent returned error");
                    goto error_next;
                }
            }

            if((slot_map->getIsEarlyHarqPresent()==0) && slot_map->hasPuschSubSlotWork())
            {
                if(pusch->run(cuphyPuschRunPhase_t::PUSCH_RUN_FULL_SLOT_COPY))
                {
                    NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "PUSCH run phase PUSCH_RUN_FULL_SLOT_COPY returned error for Map {}",slot_map->getId());
                    pusch->setRunStatus(CH_RUN_DONE_ERROR);
                    slot_map->getCellMplaneIdxList(cell_idx_list,&cell_count);
                    if(pdctx->getUlCb(ul_cb))
                    {
                        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Calling ul_tx_error_fn {}\n",__LINE__);
                        ul_cb.ul_tx_error_fn(ul_cb.ul_tx_error_fn_context, slot_map->getSlot3GPP(),SCF_FAPI_UL_TTI_REQUEST, SCF_ERROR_CODE_L1_UL_CH_ERROR,cell_idx_list,cell_count, false);
                    }
                //goto error_next;
                }
                else
                    pusch->setRunStatus(CH_RUN_DONE_NO_ERROR);

                ti.add("Signal Completion");
                if(pusch->signalRunCompletionEvent(phase2_stream,false))
                {
                    NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "PUSCH signalRunCompletionEvent returned error");
                    goto error_next;
                }
            }

#ifdef EARLY_UCI_CUBB_CALLFLOW_TEST
            CUDA_DRIVER_CHECK(cuEventRecord(pusch->getPuschStatParams()->subSlotCompletedEvent, phase1_stream));
#endif
        }
        PHYDRIVER_CATCH_EXCEPTIONS_FATAL_EXIT()
        slot_map->timings.end_t_ul_pusch_cuda[0] = Time::nowNs();
        POP_RANGE_PHYDRV
    }

    ti.add("Signal Channel End Task");
    slot_map->addChannelEndTask();
    slot_map->addSlotEndTask();
    
    ti.add("End Task");

    return 0;

    error_next:
    ////////////////////////////////////////////////////////////////////////
    ///// Currently we do not support pipeline recovery from CUDA/FH errors
    ////////////////////////////////////////////////////////////////////////
    NVLOGF_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "{} line {}: pipeline failed, exit", __func__, __LINE__);
    EXIT_L1(EXIT_FAILURE);

    slot_map->abortTasks();
    NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Task ul_aggr_1_pucch_pusch aborted the tasklist for an error");
    return -1;
}

// UL1-ULPI: ULPI-A PUSCH setup and run for the slot's ULPI-A cells. Waits until the ULPI-A
// order kernel (Orderkernel3) is launched, then gates PUSCH on its completion event
// (getUlpiaRunCompletionEvt). It does not wait on the legacy order kernel's end event.
int task_work_function_ul_aggr_1_ulpia(Worker* worker, void* param, [[maybe_unused]] int first_cell, [[maybe_unused]] int num_cells, [[maybe_unused]] int num_ul_tasks) {
    auto ctx = makeInstrumentationContextUL(param, worker);
    TaskInstrumentation ti(ctx, "UL Task ULPI PUSCH", 16);
    ti.add("Start Task");
    auto* slot_map = static_cast<SlotMapUl*>(param);
    int ret = 0;
    PhyPuschAggr* pusch = slot_map->aggr_pusch;
    OrderEntity* oentity = slot_map->aggr_order_entity;
    struct slot_command_api::ul_slot_callbacks ul_cb;
    std::array<uint32_t,UL_MAX_CELLS_PER_SLOT> cell_idx_list={};
    int cell_count=0;
    PhyDriverCtx* pdctx = StaticConversion<PhyDriverCtx>(slot_map->getPhyDriverHandler()).get();

    ti.add("Check Task Abort");
    if(slot_map->tasksAborted())
    {
        NVLOGW_FMT(TAG,"task_work_function_ul_aggr_1_ulpia Task aborted for Slot Map {}",slot_map->getId());

        ti.add("Signal Channel End Task");
        slot_map->addChannelEndTask();
        slot_map->setUlpiaUl1ChannelEnd();
        slot_map->addSlotEndTask();

        ti.add("End Task");
        return 0;
    }

    int slot = slot_map->getSlot3GPP().slot_;

    std::optional<CuphyCuptiScopedExternalId> cuphy_cupti_scoped_external_id;
    if (pdctx->cuptiTracingEnabled()) {
        cuphy_cupti_scoped_external_id.emplace(slot_map->getSlot3GPP().t0_);
    }

    cudaStream_t* pusch_streams = pdctx->getUlOrderStreamsPusch();
    cudaStream_t phase1_stream{};
    cudaStream_t phase2_stream{};
    if(pdctx->splitUlCudaStreamsEnabled())
    {
        phase1_stream = ((slot % 10 == 3) || (slot % 10 == 4))? pusch_streams[PHASE1_SPLIT_STREAM1] : pusch_streams[PHASE1_SPLIT_STREAM2];
        phase2_stream = ((slot % 10 == 3) || (slot % 10 == 4))? pusch_streams[PHASE2_SPLIT_STREAM1] : pusch_streams[PHASE2_SPLIT_STREAM2];
    }
    else
    {
        phase1_stream = pusch_streams[PHASE1_SPLIT_STREAM1];
        phase2_stream = pusch_streams[PHASE2_SPLIT_STREAM1];
    }

    uint32_t cpu{};
    ret = getcpu(&cpu, nullptr);
    if(ret != 0)
    {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "getcpu failed for {}", __FUNCTION__);
        goto error_next;
    }

    if(pusch == nullptr)
    {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "ULPI PUSCH aggr is NULL");
        goto error_next;
    }

    // Wait for the launch -- and take the drop path if it never happened -- BEFORE
    // PUSCH setup. Setup allocates HARQ buffers; a slot dropped after setup never returns them,
    // and repeated drops exhaust the pool ("pullBuffer error", "bucketAllocateBuffer returned
    // error"). Nothing in setup depends on the launch, so the reorder costs nothing.
    ////Pause CPU until ULPI order kernel is launched. If 5687 has no getOrderLaunchedStatusUlpia(), call waitOrderLaunchedUlpia directly.
    ti.add("Wait for Order Launch");
    if(!oentity->getOrderLaunchedStatusUlpia()){
        if(oentity->waitOrderLaunchedUlpia(1*NS_X_MS))
        {
            NVLOGW_FMT(TAG, "{}: waitOrderLaunchedUlpia timed out for Map {} — Orderkernel3 not launched (cascade drop), ending slot cleanly",__func__,slot_map->getId());
            // Tell L2A the slot failed before ending it. Ending the slot alone leaves
            // the UL_TTI FAPI buffers unreleased, and nvIPC then throws from rx_release
            // ("rx_release: error: ... msg_id=0x84") and aborts the process. The PUSCH error
            // path below does exactly this; this path must too.
            slot_map->getCellMplaneIdxList(cell_idx_list, &cell_count);
            if(pdctx->getUlCb(ul_cb))
            {
                ul_cb.ul_tx_error_fn(ul_cb.ul_tx_error_fn_context, slot_map->getSlot3GPP(),
                                     SCF_FAPI_UL_TTI_REQUEST, SCF_ERROR_CODE_L1_UL_CH_ERROR,
                                     cell_idx_list, cell_count, false);
            }
            slot_map->addChannelEndTask();
            slot_map->setUlpiaUl1ChannelEnd();
            slot_map->addSlotEndTask();
            return 0;
        }
    }

    ////PUSCH SETUP — do not copy EH / FL-DMRS flags (Early UCI would wait a sub-slot event ALL_PHASES never records)
    PUSH_RANGE_PHYDRV("UL_CUPHY_PUSCH_SETUP", 1);
    slot_map->timings.start_t_ul_pusch_cuda[0] = Time::nowNs();
    try {
        ti.add("PUSCH Cuda Setup");
        // The UCI DTX noise of this slot from the ULPI-A order kernel; PUSCH waits for that kernel.
        pusch->setUlpiaNoiseVarGrp(oentity->getUlpiaNoiseVarGrpD());
        if(pusch->setup(slot_map->aggr_cell_list, slot_map->aggr_ulbuf_st1, slot_map->aggr_ulbuf_tx_ulpia, slot_map->aggr_ulbuf_reeinv, phase1_stream, phase2_stream))
        {
            NVLOGW_FMT(TAG, "PUSCH setup returned error for Map {}",slot_map->getId());
            pusch->setSetupStatus(CH_SETUP_DONE_ERROR);
        }
        else
        {
            pusch->setSetupStatus(CH_SETUP_DONE_NO_ERROR);
        }
    }
    PHYDRIVER_CATCH_EXCEPTIONS_FATAL_EXIT()
    POP_RANGE_PHYDRV


    // No CPU wait here. This task used to block until the ULPI-A order kernel finished
    // (up to ~2.2 ms, parking a UL worker), which was the only thing serialising ULPI-A -- and
    // only while no worker was free, so it broke at three UL workers. Ordering now comes from the
    // single ULPI-A stream, PUSCH is gated below by the GPU-side completion event exactly as
    // legacy PUSCH is, and exit conditions are handled in the AGGR3 task like legacy PUSCH.

    ti.add("PUSCH Stream Wait");
    pusch->waitToStartGPUEvent(oentity->getUlpiaRunCompletionEvt(), phase1_stream);

    ////PUSCH RUN ALL_PHASES (ULPI-A has no EH split in this MR)
    PUSH_RANGE_PHYDRV("UL_CUPHY_PUSCH_RUN2", 1);
    slot_map->timings.start_t_ul_pusch_run[0] = Time::nowNs();
    try {
        ti.add("PUSCH Cuda Run");
        if(pusch->run(cuphyPuschRunPhase_t::PUSCH_RUN_ALL_PHASES))
        {
            NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "PUSCH run phase PUSCH_RUN_ALL_PHASES returned error for Map {}",slot_map->getId());
            pusch->setRunStatus(CH_RUN_DONE_ERROR);
            slot_map->getCellMplaneIdxList(cell_idx_list,&cell_count);
            if(pdctx->getUlCb(ul_cb))
            {
                NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Calling ul_tx_error_fn {}\n",__LINE__);
                ul_cb.ul_tx_error_fn(ul_cb.ul_tx_error_fn_context, slot_map->getSlot3GPP(), SCF_FAPI_UL_TTI_REQUEST, SCF_ERROR_CODE_L1_UL_CH_ERROR,cell_idx_list,cell_count, false);
            }
        }
        else
        {
            pusch->setRunStatus(CH_RUN_DONE_NO_ERROR);
        }

        ti.add("PUSCH Signal Completion");
        if(pusch->signalRunCompletionEvent(phase2_stream,false))
        {
            NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "PUSCH signalRunCompletionEvent returned error");
            goto error_next;
        }
    }
    PHYDRIVER_CATCH_EXCEPTIONS_FATAL_EXIT()
    slot_map->timings.end_t_ul_pusch_cuda[0] = Time::nowNs();
    POP_RANGE_PHYDRV

    ti.add("Signal Channel End Task");
    slot_map->addChannelEndTask();
    slot_map->setUlpiaUl1ChannelEnd();
    slot_map->addSlotEndTask();

    ti.add("End Task");
    return 0;

    error_next:
    NVLOGF_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "{} line {}: pipeline failed, exit", __func__, __LINE__);
    EXIT_L1(EXIT_FAILURE);

    slot_map->abortTasks();
    NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Task ul_aggr_1_ulpia aborted the tasklist for an error");
    return -1;
}


int task_work_function_ul_aggr_1_pusch(Worker* worker, void* param, int first_cell, int num_cells,int num_ul_tasks)
{
    auto ctx = makeInstrumentationContextUL(param, worker);
    TaskInstrumentation ti(ctx, "UL Task PUSCH", 12);
    ti.add("Start Task");
    SlotMapUl*                                                                   slot_map = (SlotMapUl*)param;
    int                                                                          ret = 0, i = 0;
    t_ns                                                                         start_t_1, start_t_3, start_tx;
    int                                                                          sfn = 0, slot = 0;
    PhyPuschAggr* pusch = slot_map->aggr_pusch;
    struct slot_command_api::slot_indication slot_ind = slot_map->getSlot3GPP();
    struct slot_command_api::oran_slot_ind slot_oran_ind = slot_command_api::to_oran_slot_format(slot_ind);
    Cell * cell_ptr = nullptr;
    OrderEntity * oentity = slot_map->aggr_order_entity;
    ULInputBuffer * ulbuf_st1 = nullptr;
    t_ns t1, t2, t3;
    struct slot_command_api::ul_slot_callbacks ul_cb;
    std::array<uint32_t,UL_MAX_CELLS_PER_SLOT> cell_idx_list={};
    int cell_count=0;
    PhyDriverCtx* pdctx = StaticConversion<PhyDriverCtx>(slot_map->getPhyDriverHandler()).get();

    //Only run after ULC tasks have completed
    ti.add("ULC Tasks Complete Wait");
    int num_ulc_tasks = slot_map->getNumUlcTasks();
    ret = slot_map->waitULCTasksComplete(num_ulc_tasks);
    if(ret != 0)
    {
        NVLOGW_FMT(TAG,"task_work_function_ul_aggr_1_pusch timeout waiting for ULC Tasks, Slot Map {}",slot_map->getId());

        ti.add("Signal Channel End Task");
        slot_map->addChannelEndTask();
        slot_map->addSlotEndTask();

        ti.add("End Task");

        return 0;
    }

    //Check abort condition
    ti.add("Check Task Abort");
    if(slot_map->tasksAborted())
    {
        NVLOGW_FMT(TAG,"task_work_function_ul_aggr_1_pusch Task aborted for Slot Map {}",slot_map->getId());

        ti.add("Signal Channel End Task");
        slot_map->addChannelEndTask();
        slot_map->addSlotEndTask();

        ti.add("End Task");

        return 0;
    }

    cudaStream_t* streams = pdctx->getUlOrderStreamsPusch();
    cudaStream_t phase1_stream;
    cudaStream_t phase2_stream;

    sfn = slot_map->getSlot3GPP().sfn_;
    slot = slot_map->getSlot3GPP().slot_;
    std::optional<CuphyCuptiScopedExternalId> cuphy_cupti_scoped_external_id;
    if (pdctx->cuptiTracingEnabled()) {
        cuphy_cupti_scoped_external_id.emplace(slot_map->getSlot3GPP().t0_);
    }
    uint32_t cpu;
    ret = getcpu(&cpu, nullptr);
    if(ret != 0)
    {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "getcpu failed for {}", __FUNCTION__);
        goto error_next;
    }
    //NVLOGI_FMT(TAG,"UL Task 1(PUSCH) started on CPU {} for Map {}, SFN slot ({},{})", cpu, slot_map->getId(), sfn, slot);

/*
    if(slot_map->waitChannelStartTask() < 0) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "waitChannelStartTask returned error");
        goto error_next;
    }
*/
    start_t_1 = Time::nowNs();
    if(pusch == nullptr)
    {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "PUSCH Aggr is NULL");
        goto error_next;
    }

    //NVLOGC_FMT(TAG, "Size of occasion array = {}", slot_map->num_prach_occa.size());

    PUSH_RANGE_PHYDRV("UL_CUPHY_PUSCH", 1);
    ////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
    ///////// cuPHY UL PUSCH Channel
    ////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
    if(pdctx->splitUlCudaStreamsEnabled()) //Revisit for TDD pattern, Assume DDDSUUDDDD pattern
    {
        phase1_stream = ((slot % 10 == 3) || (slot % 10 == 4))? streams[PHASE1_SPLIT_STREAM1] : streams[PHASE1_SPLIT_STREAM2];
        phase2_stream = ((slot % 10 == 3) || (slot % 10 == 4))? streams[PHASE2_SPLIT_STREAM1] : streams[PHASE2_SPLIT_STREAM2];
    }
    else
    {
        phase1_stream = streams[PHASE1_SPLIT_STREAM1];
        phase2_stream = streams[PHASE2_SPLIT_STREAM1];
    }

    slot_map->timings.start_t_ul_pusch_cuda[0] = Time::nowNs();
    if(pusch != nullptr)
    {
        try {
            ti.add("Cuda Setup");
            if(pusch->setup(slot_map->aggr_cell_list, slot_map->aggr_ulbuf_st1, slot_map->aggr_ulbuf_tx_ulpia, slot_map->aggr_ulbuf_reeinv, phase1_stream, phase2_stream))
            {
                NVLOGW_FMT(TAG, "PUSCH setup returned error for Map {}",slot_map->getId());
                pusch->setSetupStatus(CH_SETUP_DONE_ERROR);
            }
            else
            {
                publish_pusch_setup_done(*slot_map, *pusch);
            }

            t1 = Time::nowNs();

            ti.add("Wait for Order Launch");
            if(!oentity->getOrderLaunchedStatus()){
                if(oentity->waitOrderLaunched(1*NS_X_MS))
                {
                    NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "{}: waitOrderLaunched returned error for Map {}",__func__,slot_map->getId());
                    goto error_next;
                }
            }

            ti.add("Wait To Start GPU");
            // Wait on Order kernel completion when PUSCH has no subslot work.
            if(!slot_map->hasPuschSubSlotWork()){
                oentity = slot_map->aggr_order_entity;
                pusch->waitToStartGPUEvent(oentity->getRunCompletionEvt(), phase1_stream);
            }

            // t2 = Time::nowNs();
            slot_map->timings.start_t_ul_pusch_run[0] = Time::nowNs();

            ti.add("Cuda Run");
            //PUSCH_RUN_EARLY_HARQ_PROC  = 1, // processing sub-slot OFDMs in early-HARQ + D2H copies of early-HARQ result
            //                                  Note - runs on phase1_stream
            //PUSCH_RUN_FULL_SLOT_PROC   = 2, // processing full-slot OFDMs (aka non-early-HARQ)
            //                                  Note - runs on phase1_stream
            //PUSCH_RUN_FULL_SLOT_COPY   = 3, // copying output of PUSCH_RUN_FULL_SLOT_PROC from GPU to CPU
            //                                  Note - runs on phase2_stream
            //PUSCH_RUN_ALL_PHASES       = 4, // PUSCH_RUN_EARLY_HARQ_PROC + PUSCH_RUN_FULL_SLOT_PROC + PUSCH_RUN_FULL_SLOT_COPY
            if(!slot_map->hasPuschSubSlotWork())
            {
                if(pusch->run(cuphyPuschRunPhase_t::PUSCH_RUN_ALL_PHASES))
                {
                    NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "PUSCH run phase 3 returned error for Map {}",slot_map->getId());
                    pusch->setRunStatus(CH_RUN_DONE_ERROR);
                    slot_map->getCellMplaneIdxList(cell_idx_list,&cell_count);
                    if(pdctx->getUlCb(ul_cb))
                    {
                        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Calling ul_tx_error_fn {}\n",__LINE__);
                        ul_cb.ul_tx_error_fn(ul_cb.ul_tx_error_fn_context, slot_map->getSlot3GPP(),SCF_FAPI_UL_TTI_REQUEST,SCF_ERROR_CODE_L1_UL_CH_ERROR,cell_idx_list,cell_count, false);
                    }
                    //goto error_next;
                }
                else
                    pusch->setRunStatus(CH_RUN_DONE_NO_ERROR);

                // t3 = Time::nowNs();
                ti.add("Signal Completion");
                if(pusch->signalRunCompletionEvent(phase2_stream,false))
                {
                    NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "PUSCH signalRunCompletionEvent returned error");
                    goto error_next;
                }
            }
            else
            {
                if(pusch->run(cuphyPuschRunPhase_t::PUSCH_RUN_SUB_SLOT_PROC))
                {
                    NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "PUSCH run phase PUSCH_RUN_SUB_SLOT_PROC returned error for Map {}",slot_map->getId());
                    pusch->setRunStatus(CH_RUN_DONE_ERROR);
                    slot_map->getCellMplaneIdxList(cell_idx_list,&cell_count);
                    if(pdctx->getUlCb(ul_cb))
                    {
                        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Calling ul_tx_error_fn {}\n",__LINE__);
                        ul_cb.ul_tx_error_fn(ul_cb.ul_tx_error_fn_context, slot_map->getSlot3GPP(),SCF_FAPI_UL_TTI_REQUEST,SCF_ERROR_CODE_L1_UL_CH_ERROR,cell_idx_list,cell_count, false);
                    }
                    //goto error_next;
                }
                else
                    pusch->setRunStatus(CH_RUN_DONE_NO_ERROR);

                if(pusch->run(cuphyPuschRunPhase_t::PUSCH_RUN_FULL_SLOT_PROC))
                {
                    NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "PUSCH run phase PUSCH_RUN_FULL_SLOT_PROC returned error for Map {}",slot_map->getId());
                    pusch->setRunStatus(CH_RUN_DONE_ERROR);
                    slot_map->getCellMplaneIdxList(cell_idx_list,&cell_count);
                    if(pdctx->getUlCb(ul_cb))
                    {
                        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Calling ul_tx_error_fn {}\n",__LINE__);
                        ul_cb.ul_tx_error_fn(ul_cb.ul_tx_error_fn_context, slot_map->getSlot3GPP(),SCF_FAPI_UL_TTI_REQUEST,SCF_ERROR_CODE_L1_UL_CH_ERROR,cell_idx_list,cell_count, false);
                    }
                    //goto error_next;
                }
                else
                    pusch->setRunStatus(CH_RUN_DONE_NO_ERROR);
            }

            if((slot_map->getIsEarlyHarqPresent()==0) && slot_map->hasPuschSubSlotWork())
            {
                if(pusch->run(cuphyPuschRunPhase_t::PUSCH_RUN_FULL_SLOT_COPY))
                {
                    NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "PUSCH run phase PUSCH_RUN_FULL_SLOT_COPY returned error for Map {}",slot_map->getId());
                    pusch->setRunStatus(CH_RUN_DONE_ERROR);
                    slot_map->getCellMplaneIdxList(cell_idx_list,&cell_count);
                    if(pdctx->getUlCb(ul_cb))
                    {
                        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Calling ul_tx_error_fn {}\n",__LINE__);
                        ul_cb.ul_tx_error_fn(ul_cb.ul_tx_error_fn_context, slot_map->getSlot3GPP(),SCF_FAPI_UL_TTI_REQUEST, SCF_ERROR_CODE_L1_UL_CH_ERROR,cell_idx_list,cell_count, false);
                    }
                //goto error_next;
                }
                else
                    pusch->setRunStatus(CH_RUN_DONE_NO_ERROR);

                ti.add("Signal Completion");
                if(pusch->signalRunCompletionEvent(phase2_stream,false))
                {
                    NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "PUSCH signalRunCompletionEvent returned error");
                    goto error_next;
                }
            }

#ifdef EARLY_UCI_CUBB_CALLFLOW_TEST
            CUDA_DRIVER_CHECK(cuEventRecord(pusch->getPuschStatParams()->subSlotCompletedEvent, phase1_stream));
#endif
        }
        PHYDRIVER_CATCH_EXCEPTIONS_FATAL_EXIT()
    }
    slot_map->timings.end_t_ul_pusch_cuda[0] = Time::nowNs();
    POP_RANGE_PHYDRV

    ti.add("Signal Channel End Task");
    slot_map->addChannelEndTask();
    slot_map->addSlotEndTask();
    start_t_3 = Time::nowNs();

    ti.add("End Task");

    return 0;

    error_next:
    ////////////////////////////////////////////////////////////////////////
    ///// Currently we do not support pipeline recovery from CUDA/FH errors
    ////////////////////////////////////////////////////////////////////////
    NVLOGF_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "{} line {}: pipeline failed, exit", __func__, __LINE__);
    EXIT_L1(EXIT_FAILURE);

    slot_map->abortTasks();
    NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Task ul_aggr_1_pusch aborted the tasklist for an error");
    return -1;
}

int task_work_function_ul_aggr_1_pucch(Worker* worker, void* param, int first_cell, int num_cells,int num_ul_tasks)
{
    auto ctx = makeInstrumentationContextUL(param, worker);
    TaskInstrumentation ti(ctx, "UL Task PUCCH", 10);
    ti.add("Start Task");
    SlotMapUl*                                                                   slot_map = (SlotMapUl*)param;
    int                                                                          ret = 0, i = 0;
    t_ns                                                                         start_t_1, start_t_3, start_tx;
    int                                                                          sfn = 0, slot = 0;
    PhyPucchAggr* pucch = slot_map->aggr_pucch;
    struct slot_command_api::slot_indication slot_ind = slot_map->getSlot3GPP();
    struct slot_command_api::oran_slot_ind slot_oran_ind = slot_command_api::to_oran_slot_format(slot_ind);
    Cell * cell_ptr = nullptr;
    OrderEntity * oentity = slot_map->aggr_order_entity;
    ULInputBuffer * ulbuf_st1 = nullptr;
    t_ns t1, t2, t3;
    struct slot_command_api::ul_slot_callbacks ul_cb;
    std::array<uint32_t,UL_MAX_CELLS_PER_SLOT> cell_idx_list={};
    int cell_count=0;
    PhyDriverCtx* pdctx = StaticConversion<PhyDriverCtx>(slot_map->getPhyDriverHandler()).get();
    cudaStream_t* streams = pdctx->getUlOrderStreamsPucch();
    cudaStream_t stream;

    //Only run after ULC tasks have completed
    ti.add("ULC Tasks Complete Wait");
    int num_ulc_tasks = slot_map->getNumUlcTasks();
    ret = slot_map->waitULCTasksComplete(num_ulc_tasks);
    if(ret != 0)
    {
        NVLOGW_FMT(TAG,"task_work_function_ul_aggr_1_pucch timeout waiting for ULC Tasks, Slot Map {}",slot_map->getId());

        ti.add("Signal Channel End Task");
        slot_map->addChannelEndTask();
        slot_map->addSlotEndTask();

        ti.add("End Task");

        return 0;
    }

    //Check abort condition
    ti.add("Check Task Abort");
    if(slot_map->tasksAborted())
    {
        NVLOGW_FMT(TAG,"task_work_function_ul_aggr_1_pucch Task aborted for Slot Map {}",slot_map->getId());

        ti.add("Signal Channel End Task");
        slot_map->addChannelEndTask();
        slot_map->addSlotEndTask();

        ti.add("End Task");

        return 0;
    }

    sfn = slot_map->getSlot3GPP().sfn_;
    slot = slot_map->getSlot3GPP().slot_;
    std::optional<CuphyCuptiScopedExternalId> cuphy_cupti_scoped_external_id;
    if (pdctx->cuptiTracingEnabled()) {
        cuphy_cupti_scoped_external_id.emplace(slot_map->getSlot3GPP().t0_);
    }

    uint32_t cpu;
    ret = getcpu(&cpu, nullptr);
    if(ret != 0)
    {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "getcpu failed for {}", __FUNCTION__);
        goto error_next;
    }

    //NVLOGI_FMT(TAG,"UL Task 1(PUCCH) started on CPU {} for Map {}, SFN slot ({},{})", cpu, slot_map->getId(), sfn, slot);

/*
    if(slot_map->waitChannelStartTask() < 0) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "waitChannelStartTask returned error");
        goto error_next;
    }
*/
    start_t_1 = Time::nowNs();
    if(pucch == nullptr)
    {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "PUCCH Aggr is NULL");
        goto error_next;
    }

    //NVLOGC_FMT(TAG, "Size of occasion array = {}", slot_map->num_prach_occa.size());

    PUSH_RANGE_PHYDRV("UL_CUPHY_PUCCH", 1);
    ////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
    ///////// cuPHY UL PUCCH Channel
    ////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
    if(pdctx->splitUlCudaStreamsEnabled()) //Revisit for TDD pattern, Assume DDDSUUDDDD pattern
    {
        stream = ((slot % 10 == 3) || (slot % 10 == 4))? streams[0] : streams[1];
    }
    else
    {
        stream = streams[0];
    }

    slot_map->timings.start_t_ul_pucch_cuda[0] = Time::nowNs();
    if(pucch != nullptr)
    {
        try {
            ti.add("Cuda Setup");
            if(pucch->setup(slot_map->aggr_cell_list, slot_map->aggr_ulbuf_st1, stream))
            {
                NVLOGW_FMT(TAG,"PUCCH setup returned error for Map {}",slot_map->getId());
                pucch->setSetupStatus(CH_SETUP_DONE_ERROR);
            }
            else
                pucch->setSetupStatus(CH_SETUP_DONE_NO_ERROR);

            t1 = Time::nowNs();

            ti.add("Wait for Order Launch");
            if(!oentity->getOrderLaunchedStatus()){
                if(oentity->waitOrderLaunched(1*NS_X_MS))
                {
                    NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "{}: waitOrderLaunched returned error for Map {}",__func__,slot_map->getId());
                    goto error_next;
                }
            }
            ti.add("Wait To Start GPU");
            oentity = slot_map->aggr_order_entity;
            pucch->waitToStartGPUEvent(oentity->getRunCompletionEvt(), stream);

            // t2 = Time::nowNs();
            slot_map->timings.start_t_ul_pucch_run[0] = Time::nowNs();

            ti.add("Cuda Run");
            if(pucch->run())
            {
                NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "PUCCH run returned error for Map {}",slot_map->getId());
                pucch->setRunStatus(CH_RUN_DONE_ERROR);
                slot_map->getCellMplaneIdxList(cell_idx_list,&cell_count);
                if(pdctx->getUlCb(ul_cb))
                {
                    NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Calling ul_tx_error_fn {}\n",__LINE__);
                    ul_cb.ul_tx_error_fn(ul_cb.ul_tx_error_fn_context, slot_map->getSlot3GPP(),SCF_FAPI_UL_TTI_REQUEST,SCF_ERROR_CODE_L1_UL_CH_ERROR,cell_idx_list,cell_count, false);
                }
                //goto error_next;
            }
            else
                pucch->setRunStatus(CH_RUN_DONE_NO_ERROR);

            // t3 = Time::nowNs();

            ti.add("Signal Completion");
            if(pucch->signalRunCompletionEvent(stream,false))
            {
                NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "PUCCH signalRunCompletionEvent returned error");
                goto error_next;
            }
        }
        PHYDRIVER_CATCH_EXCEPTIONS_FATAL_EXIT()
    }
    slot_map->timings.end_t_ul_pucch_cuda[0] = Time::nowNs();
    POP_RANGE_PHYDRV

    ti.add("Signal Channel End Task");
    slot_map->addChannelEndTask();
    slot_map->addSlotEndTask();
    start_t_3 = Time::nowNs();

    ti.add("End Task");

    return 0;

    error_next:
    ////////////////////////////////////////////////////////////////////////
    ///// Currently we do not support pipeline recovery from CUDA/FH errors
    ////////////////////////////////////////////////////////////////////////
    NVLOGF_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "{} line {}: pipeline failed, exit", __func__, __LINE__);
    EXIT_L1(EXIT_FAILURE);

    slot_map->abortTasks();
    NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Task ul_aggr_1_pucch aborted the tasklist for an error");
    return -1;
}

int task_work_function_ul_aggr_1_prach(Worker* worker, void* param, int first_cell, int num_cells,int num_ul_tasks)
{
    auto ctx = makeInstrumentationContextUL(param, worker);
    TaskInstrumentation ti(ctx, "UL Task PRACH", 10);
    ti.add("Start Task");
    SlotMapUl*                                                                   slot_map = (SlotMapUl*)param;
    int                                                                          ret = 0, i = 0;
    t_ns                                                                         start_t_1, start_t_3, start_tx;
    int                                                                          sfn = 0, slot = 0;
    PhyPrachAggr* prach = slot_map->aggr_prach;
    struct slot_command_api::slot_indication slot_ind = slot_map->getSlot3GPP();
    struct slot_command_api::oran_slot_ind slot_oran_ind = slot_command_api::to_oran_slot_format(slot_ind);
    Cell * cell_ptr = nullptr;
    OrderEntity * oentity = slot_map->aggr_order_entity;
    ULInputBuffer * ulbuf_st1 = nullptr;
    t_ns t1, t2, t3;
    struct slot_command_api::ul_slot_callbacks ul_cb;
    std::array<uint32_t,UL_MAX_CELLS_PER_SLOT> cell_idx_list={};
    int cell_count=0;

    PhyDriverCtx* pdctx = StaticConversion<PhyDriverCtx>(slot_map->getPhyDriverHandler()).get();
    cudaStream_t* streams = pdctx->getUlOrderStreamsPrach();
    cudaStream_t stream;

    //Only run after ULC tasks have completed
    ti.add("ULC Tasks Complete Wait");
    int num_ulc_tasks = slot_map->getNumUlcTasks();
    ret = slot_map->waitULCTasksComplete(num_ulc_tasks);
    if(ret != 0)
    {
        NVLOGW_FMT(TAG,"task_work_function_ul_aggr_1_prach timeout waiting for ULC Tasks, Slot Map {}",slot_map->getId());

        ti.add("Signal Channel End Task");
        slot_map->addChannelEndTask();
        slot_map->addSlotEndTask();

        ti.add("End Task");

        return 0;
    }

    //Check abort condition
    ti.add("Check Task Abort");
    if(slot_map->tasksAborted())
    {
        NVLOGW_FMT(TAG,"task_work_function_ul_aggr_1_prach Task aborted for Slot Map {}",slot_map->getId());

        ti.add("Signal Channel End Task");
        slot_map->addChannelEndTask();
        slot_map->addSlotEndTask();

        ti.add("End Task");

        return 0;
    }

    sfn = slot_map->getSlot3GPP().sfn_;
    slot = slot_map->getSlot3GPP().slot_;
    std::optional<CuphyCuptiScopedExternalId> cuphy_cupti_scoped_external_id;
    if (pdctx->cuptiTracingEnabled()) {
        cuphy_cupti_scoped_external_id.emplace(slot_map->getSlot3GPP().t0_);
    }

    uint32_t cpu;
    ret = getcpu(&cpu, nullptr);
    if(ret != 0)
    {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "getcpu failed for {}", __FUNCTION__);
        goto error_next;
    }

    //NVLOGI_FMT(TAG,"UL Task 1(PRACH) started on CPU {} for Map {}, SFN slot ({},{})", cpu, slot_map->getId(), sfn, slot);

/*
    if(slot_map->waitChannelStartTask() < 0) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "waitChannelStartTask returned error");
        goto error_next;
    }
*/
    if(pdctx->splitUlCudaStreamsEnabled()) //Revisit for TDD pattern, Assume DDDSUUDDDD pattern
    {
        stream = ((slot % 10 == 3) || (slot % 10 == 4))? streams[0] : streams[1];
    }
    else
    {
        stream = streams[0];
    }

    start_t_1 = Time::nowNs();
    if(prach == nullptr)
    {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "PRACH Aggr is NULL");
        goto error_next;
    }

    //NVLOGC_FMT(TAG, "Size of occasion array = {}", slot_map->num_prach_occa.size());

    PUSH_RANGE_PHYDRV("UL_CUPHY_PRACH", 1);

    slot_map->timings.start_t_ul_prach_cuda[0] = Time::nowNs();
    if(prach != nullptr)
    {
        try
        {
            ti.add("Cuda Setup");
            if(prach->setup(slot_map->aggr_cell_list, slot_map->aggr_ulbuf_st3, stream))
            {
                NVLOGW_FMT(TAG, "PRACH setup returned error for Map {}",slot_map->getId());
                prach->setSetupStatus(CH_SETUP_DONE_ERROR);
            }
            else
                prach->setSetupStatus(CH_SETUP_DONE_NO_ERROR);

            t1 = Time::nowNs();

            ti.add("Wait for Order Launch");
            if(!oentity->getOrderLaunchedStatus()){
                if(oentity->waitOrderLaunched(1*NS_X_MS))
                {
                    NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "{}: waitOrderLaunched returned error for Map {}",__func__,slot_map->getId());
                    goto error_next;
                }
            }
            ti.add("Wait To Start GPU");
            oentity = slot_map->aggr_order_entity;
            prach->waitToStartGPUEvent(oentity->getRunCompletionEvt(), stream);
            // t2 = Time::nowNs();
            slot_map->timings.start_t_ul_prach_run[0] = Time::nowNs();

            ti.add("Cuda Run");
            if(prach->run())
            {
                NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "PRACH run returned error for Map {}",slot_map->getId());
                prach->setRunStatus(CH_RUN_DONE_ERROR);
                slot_map->getCellMplaneIdxList(cell_idx_list,&cell_count);
                if(pdctx->getUlCb(ul_cb))
                {
                    NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Calling ul_tx_error_fn {}\n",__LINE__);
                    ul_cb.ul_tx_error_fn(ul_cb.ul_tx_error_fn_context, slot_map->getSlot3GPP(),SCF_FAPI_UL_TTI_REQUEST,SCF_ERROR_CODE_L1_UL_CH_ERROR,cell_idx_list,cell_count, false);
                }
                //goto error_next;
            }
            else
                prach->setRunStatus(CH_RUN_DONE_NO_ERROR);
            // t3 = Time::nowNs();

            ti.add("Signal Completion");
            if(prach->signalRunCompletionEvent(stream,false))
            {
                NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "PRACH signalRunCompletionEvent returned error");
                goto error_next;
            }
        }
        PHYDRIVER_CATCH_EXCEPTIONS_FATAL_EXIT()
    }
    slot_map->timings.end_t_ul_prach_cuda[0] = Time::nowNs();
    POP_RANGE_PHYDRV

    ti.add("Signal Channel End Task");
    slot_map->addChannelEndTask();
    slot_map->addSlotEndTask();
    start_t_3 = Time::nowNs();

    ti.add("End Task");

    return 0;

    error_next:
    ////////////////////////////////////////////////////////////////////////
    ///// Currently we do not support pipeline recovery from CUDA/FH errors
    ////////////////////////////////////////////////////////////////////////
    NVLOGF_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "{} line {}: pipeline failed, exit", __func__, __LINE__);
    EXIT_L1(EXIT_FAILURE);

    slot_map->abortTasks();
    NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Task ul_aggr_1_prach aborted the tasklist for an error");
    return -1;
}

int task_work_function_ul_aggr_1_srs(Worker* worker, void* param, int first_cell, int num_cells,int num_ul_tasks)
{
    auto ctx = makeInstrumentationContextUL(param, worker);
    TaskInstrumentation ti(ctx, "UL Task SRS", 10);
    ti.add("Start Task");
    SlotMapUl*                                                                   slot_map = (SlotMapUl*)param;
    int                                                                          ret = 0, i = 0;
    t_ns                                                                         start_t_1, start_t_3, start_tx;
    int                                                                          sfn = 0, slot = 0;
    PhySrsAggr* srs = slot_map->aggr_srs;
    struct slot_command_api::slot_indication slot_ind = slot_map->getSlot3GPP();
    struct slot_command_api::oran_slot_ind slot_oran_ind = slot_command_api::to_oran_slot_format(slot_ind);
    Cell * cell_ptr = nullptr;
    OrderEntity * oentity = slot_map->aggr_order_entity;
    ULInputBuffer * ulbuf_st1 = nullptr;
    t_ns t1, t2, t3;
    struct slot_command_api::ul_slot_callbacks ul_cb;
    std::array<uint32_t,UL_MAX_CELLS_PER_SLOT> cell_idx_list={};
    int cell_count=0;
    PhyDriverCtx* pdctx = StaticConversion<PhyDriverCtx>(slot_map->getPhyDriverHandler()).get();
    bool phy_range_pushed = false;

    sfn = slot_map->getSlot3GPP().sfn_;
    slot = slot_map->getSlot3GPP().slot_;
    std::optional<CuphyCuptiScopedExternalId> cuphy_cupti_scoped_external_id;
    if (pdctx->cuptiTracingEnabled()) {
        cuphy_cupti_scoped_external_id.emplace(slot_map->getSlot3GPP().t0_);
    }

    //Only run after ULC tasks have completed
    ti.add("ULC Tasks Complete Wait");
    int num_ulc_tasks = slot_map->getNumUlcTasks();
    ret = slot_map->waitULCTasksComplete(num_ulc_tasks);
    if(ret != 0)
    {
        NVLOGW_FMT(TAG,"task_work_function_ul_aggr_1_srs timeout waiting for ULC Tasks, Slot Map {}",slot_map->getId());
        if(srs)
            srs->finishSubmission(false);

        ti.add("Signal Channel End Task");
        slot_map->addChannelEndTask();
        slot_map->addSlotEndTask();

        ti.add("End Task");

        return 0;
    }

    //Check abort condition
    ti.add("Check Task Abort");
    if(slot_map->tasksAborted())
    {
        NVLOGW_FMT(TAG,"task_work_function_ul_aggr_1_srs Task aborted for Slot Map {}",slot_map->getId());
        if(srs)
            srs->finishSubmission(false);

        ti.add("Signal Channel End Task");
        slot_map->addChannelEndTask();
        slot_map->addSlotEndTask();

        ti.add("End Task");

        return 0;
    }
    uint32_t cpu;
    ret = getcpu(&cpu, nullptr);
    if(ret != 0)
    {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "getcpu failed for {}", __FUNCTION__);
        goto error_next;
    }

    start_t_1 = Time::nowNs();
    if(srs == nullptr)
    {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "srs Aggr is NULL");
        goto error_next;
    }



    PUSH_RANGE_PHYDRV("UL_CUPHY_SRS", 1);
    phy_range_pushed = true;
    ////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
    ///////// cuPHY UL SRS Channel
    ////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
    slot_map->timings.start_t_ul_srs_cuda[0] = Time::nowNs();
    if(srs != nullptr)
    {
        try {
            ti.add("Cuda Setup");
            if(srs->setup(slot_map->aggr_cell_list, slot_map->aggr_ulbuf_st2))
            {
                NVLOGW_FMT(TAG, "SRS setup returned error for Map {}",slot_map->getId());
                srs->setSetupStatus(CH_SETUP_DONE_ERROR);
            }
            else
                srs->setSetupStatus(CH_SETUP_DONE_NO_ERROR);

            t1 = Time::nowNs();

            ti.add("Wait for Order Launch");
            if(!oentity->getOrderLaunchedStatusSrs()){
                if(oentity->waitOrderLaunchedSrs(1*NS_X_MS))
                {
                    NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "{}: waitOrderLaunched returned error for Map {}",__func__,slot_map->getId());
                    goto error_next;
                }
            }

            ti.add("Wait To Start GPU");
            oentity = slot_map->aggr_order_entity;
            if(pdctx->get_ru_type_for_srs_proc() == SINGLE_SECT_MODE) {
                srs->waitToStartGPUEvent(oentity->getRunCompletionEvt());
            } else {
                srs->waitToStartGPUEvent(oentity->getSrsRunCompletionEvt());
	    }

            // t2 = Time::nowNs();
            slot_map->timings.start_t_ul_srs_run[0] = Time::nowNs();

            ti.add("Cuda Run");
            if(srs->run())
            {
                NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "SRS run returned error for Map {}",slot_map->getId());
                srs->setRunStatus(CH_RUN_DONE_ERROR);
                slot_map->getCellMplaneIdxList(cell_idx_list,&cell_count);
                if(pdctx->getUlCb(ul_cb))
                {
                    NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Calling ul_tx_error_fn {}\n",__LINE__);
                    ul_cb.ul_tx_error_fn(ul_cb.ul_tx_error_fn_context, slot_map->getSlot3GPP(),SCF_FAPI_UL_TTI_REQUEST,SCF_ERROR_CODE_L1_UL_CH_ERROR,cell_idx_list,cell_count, false);
                }
                //goto error_next;
            }
            else
                srs->setRunStatus(CH_RUN_DONE_NO_ERROR);
            // t3 = Time::nowNs();

            ti.add("Signal Completion");
            if(srs->signalRunCompletionEvent(srs->getStream(),false))
            {
                NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "SRS signalRunCompletionEvent returned error");
                goto error_next;
            }
            // Events are reused. Publish only after this slot's record succeeds.
            srs->finishSubmission(true);
        }
        PHYDRIVER_CATCH_EXCEPTIONS_FATAL_EXIT()
    }
    slot_map->timings.end_t_ul_srs_cuda[0] = Time::nowNs();
    POP_RANGE_PHYDRV
    phy_range_pushed = false;

    ti.add("Signal Channel End Task");
    slot_map->addChannelEndTask();
    slot_map->addSlotEndTask();
    start_t_3 = Time::nowNs();

    ti.add("End Task");

    return 0;

    error_next:
    // Do not terminate L1 on SRS FH/CUDA errors. RU/link loss may abort the
    // SRS pipeline while other cells are still healthy; mirror the PUSCH/PUCCH
    // graceful degradation path and let the completion task release the slot.
    if (phy_range_pushed)
    {
        POP_RANGE_PHYDRV
        phy_range_pushed = false;
    }
    slot_map->abortTasks();
    NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Task ul_aggr_1_srs aborted the tasklist for an error");
    if(srs)
        srs->finishSubmission(false);

    ti.add("Signal Channel End Task");
    slot_map->addChannelEndTask();
    slot_map->addSlotEndTask();

    ti.add("End Task");
    return -1;
}


int task_work_function_ul_aggr_1_cplane(Worker* worker, void* param,int task_num,int first_cell, int num_tasks)
{
    char name[64];
    sprintf(name, "UL Task CPlane %d", task_num + 1);
    auto ctx = makeInstrumentationContextUL(param, worker);
    TaskInstrumentation ti(ctx, name, 40);
    ti.add("Start Task");
    SlotMapUl*                                                                   slot_map = (SlotMapUl*)param;
    PhyDriverCtx*                                                                pdctx    = StaticConversion<PhyDriverCtx>(slot_map->getPhyDriverHandler()).get();
    int                                                                          ret = 0, i = 0;
    Cell * cell_ptr = nullptr;
    t_ns                                                                         start_t_1,start_tx,t_start_ul_channel_tasks;
    FhProxy*                                                                     fhproxy = pdctx->getFhProxy();
    struct slot_command_api::slot_indication slot_ind = slot_map->getSlot3GPP();
    struct slot_command_api::oran_slot_ind slot_oran_ind = slot_command_api::to_oran_slot_format(slot_ind);
    uint32_t cpu;
    uint8_t send_Cplane_error=SEND_CPLANE_NO_ERROR;
    int                                                                          sfn = 0, slot = 0;
    PhyPuschAggr* pusch= slot_map->aggr_pusch;
    PhyPucchAggr* pucch= slot_map->aggr_pucch;
    PhyPrachAggr* prach= slot_map->aggr_prach;
    PhySrsAggr* srs = slot_map->aggr_srs;
    struct slot_command_api::ul_slot_callbacks ul_cb;
    std::array<uint32_t,UL_MAX_CELLS_PER_SLOT> cplane_tx_err_cell_idx_list={};
    int cplane_tx_err_cell_count=0;

    start_t_1 = Time::nowNs();
    sfn = slot_map->getSlot3GPP().sfn_;
    slot = slot_map->getSlot3GPP().slot_;
    std::optional<CuphyCuptiScopedExternalId> cuphy_cupti_scoped_external_id;
    if (pdctx->cuptiTracingEnabled()) {
        cuphy_cupti_scoped_external_id.emplace(slot_map->getSlot3GPP().t0_);
    }

    ret = getcpu(&cpu, nullptr);
    if(ret != 0)
    {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "getcpu failed for {}", __FUNCTION__);
        goto error_next;
    }

    if(pusch||pucch||prach||srs) //Run ULC-PLane Tx only if one or more of these channels are enabled in the slot map
    {
        /////////////////////////////////////////////////////////////////////////////////////
        //// C-Plane
        /////////////////////////////////////////////////////////////////////////////////////
        if (!pdctx->isCPlaneDisabled())
        {
            PUSH_RANGE_PHYDRV("UL CPlane", 1);
            try
            {

                ti.add("Wait ULBFW Completion");
                t_start_ul_channel_tasks = slot_map->getTaskTsExec(1);
                int prevSlotUlBfwCompStatus = 1;
                if(pdctx->getmMIMO_enable() && task_num < slot_map->getNumCells())
                {
                    // Determine which slot to check for previous slot UL BFW completion
                    int previous_slot = (slot_oran_ind.osfid_*2 + slot_oran_ind.oslotid_ -1 +  SLOTS_PER_FRAME)%SLOTS_PER_FRAME;

                    //Perform wait based on first cell's T1aMaxCpUlNs
                    t_ns current_time = Time::nowNs();
                    cell_ptr = slot_map->aggr_cell_list[task_num];
                    int exec_slot_ahead = cell_ptr->getSlotAhead() - 1;
                    start_tx = slot_map->getSlotRefTs() + t_ns(Cell::getTtiNsFromMu(cell_ptr->getMu()) * exec_slot_ahead) - t_ns(cell_ptr->getT1aMaxCpUlNs());
                    t_ns deadline_time = start_tx - t_ns(pdctx->getSendCPlane_ulbfw_backoff_th_ns());
                    prevSlotUlBfwCompStatus = pdctx->queryUlBFWCompletion(previous_slot);
                    while(!prevSlotUlBfwCompStatus)
                    {
                        current_time = Time::nowNs();
                        if(current_time >= deadline_time)
                        {
                                // UL BFW pipeline is not completed before deadline
                                NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "ERROR: Previous slot ULBFW pipeline is not complete! oframe_id_ {} osfid_ {} oslotid_ {}",
                                                                            slot_oran_ind.oframe_id_, slot_oran_ind.osfid_, slot_oran_ind.oslotid_);
                                break;
                        }
                        prevSlotUlBfwCompStatus = pdctx->queryUlBFWCompletion(previous_slot);
                    }
                }
                
                ti.add("CPlane Prepare");
                for(int i = task_num; i < slot_map->getNumCells(); i += num_tasks)
                {
                    cell_ptr = slot_map->aggr_cell_list[i];
                    if(cell_ptr == nullptr) continue;
                    // ULPIA cells send C-plane via FrameworkCPlaneService (ST5+SE10+SE24),
                    // not via the legacy FH prepareCPlaneInfo path (txq_cplane=false).
                    if(cell_ptr->isUlpiaEnabled())
                    {
                        continue;
                    }

                    // The exec time is already 1 slot ahead (see cuphydriver_api.cpp) so account for that here.
                    int exec_slot_ahead = cell_ptr->getSlotAhead() - 1;
                    start_tx = slot_map->getSlotRefTs() + t_ns(Cell::getTtiNsFromMu(cell_ptr->getMu()) * exec_slot_ahead) - t_ns(cell_ptr->getT1aMaxCpUlNs());
                    slot_map->timings.start_t_ul_cplane[i] = Time::nowNs();
                    uint8_t frameStruct = 0;

                    PhyPrachAggr * prach = slot_map->aggr_prach;
                    if(prach != nullptr)
                    {
                        //Note: FrameStructure is the same for all the rach[]
                        slot_command_api::prach_params* prachparams = prach->getDynParams();
                        uint8_t oran_fft    = prachparams->nfft == 1536 ? 0x0D: __builtin_ctz(prachparams->nfft);
                        //NVLOGC_FMT(TAG, "FFT = {} , mu = {}", prachparams->nfft, prachparams->mu);
                        frameStruct = oran_fft << 4 | prachparams->mu;
                    }

                    uint8_t* bfw_header = nullptr;
                    uint8_t count = 0;
                  
                    // tis facilitates nested calls to add additional subtask TIs
                    ti_subtask_info tis{}; 
                    
                    // To ease any pressure in NIC w/ C-Plane BFW packets - the TX start time is offset by 
                    // (cell_ID * (TX_WINDOW) / NUM_CELLS). 
                    uint64_t tx_cell_start_ofs_ns = pdctx->getFhProxy()->getUlcBfwEnableDividePerCell() ? 
                                   i * ((cell_ptr->getT1aMaxCpUlNs() - cell_ptr->getT1aMinCpUlNs()) / slot_map->getNumCells()) :
                                   0; 
                    if(slot_map->aggr_slot_info[i])
                    {
                        if((ret=fhproxy->prepareCPlaneInfo(
                            cell_ptr->getIdx(),
                            cell_ptr->getRUType(),
                            cell_ptr->getPeerId(),
                            cell_ptr->getDLCompMeth(),
                            start_tx,
                            tx_cell_start_ofs_ns,
                            DIRECTION_UPLINK,
                            slot_oran_ind, //it_ulchannels.second.slot_oran_ind,
                            *(slot_map->aggr_slot_info[i]), //*slot_info,
                            cell_ptr->getSection3TimeOffset(),
                            slot_map->getDynBeamIdOffset(),
                            frameStruct,
                            0,&bfw_header,
                            t_start_ul_channel_tasks,
                            prevSlotUlBfwCompStatus,
                            tis))!=SEND_CPLANE_NO_ERROR)
                        {
                            cplane_tx_err_cell_idx_list[cplane_tx_err_cell_count++]=cell_ptr->getIdx();

                            NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "UL C-plane prepare error for cell index {},error type {} Map {} Abort UL Tasks!\n",i,ret,slot_map->getId());
                            send_Cplane_error|=ret; //OR the ret code in order to prevent overwriting of the errorneous ret state if any from previous interations of the loop
                            slot_map->atom_ul_cplane_info_for_uplane_rdy_count.fetch_add(1);
                            //TODO: we should really keep track of the following:
                            //1.) cplane failures on per cell basis - abort only cells that failed
                            //2.) partial cplane send - right now we only deal with complete or partial failures
                            //How does order kernel deal with these additional edge cases? (Is data thrown away during another slot?)

                            //Leaving original dispatch for reference
                            // if(ret==SEND_CPLANE_TIMING_ERROR_NO_ABORT_TASKS)
                            // {
                            //     NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "UL C-plane send timing error for cell index {} error type {} Map {},Error detection too late. No UL Task Abort!",i,ret,slot_map->getId());
                            //     send_Cplane_error=ret;
                            // }
                            // else
                            // {
                            //     NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "UL C-plane send error for cell index {},error type {} Map {} Abort UL Tasks!\n",i,ret,slot_map->getId());
                            //     send_Cplane_error=ret;
                            //     goto error_next;
                            // }
                        }

                        if (ret == SEND_CPLANE_NO_ERROR && pdctx->getmMIMO_enable()) 
                        {
                            // First, prepare and enqueue the BFW packets into the NIC as they have a stricter deadline. 
                            int ret1 = fhproxy->sendCPlaneMMIMO (true /* isBFW */, cell_ptr->getIdx(), cell_ptr->getPeerId(), DIRECTION_UPLINK, tis);  
                            // Next, prepare and enqueue the non-BFW packets into the NIC. 
                            int ret2 = fhproxy->sendCPlaneMMIMO (false /* isBFW */, cell_ptr->getIdx(), cell_ptr->getPeerId(), DIRECTION_UPLINK, tis);  
                            if (ret1 != SEND_CPLANE_NO_ERROR || ret2 != SEND_CPLANE_NO_ERROR) 
                            {
                                cplane_tx_err_cell_idx_list[cplane_tx_err_cell_count++]=cell_ptr->getIdx();
                                NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "UL C-plane send error for cell index {},error type BFW:{} nonBFW:{} Map {} Abort UL Tasks!\n",i,ret1,ret2,slot_map->getId());
                            }
                            slot_map->aggr_slot_info[i]->section_id_ready.store(true);
                            slot_map->atom_ul_cplane_info_for_uplane_rdy_count.fetch_add(1);
                        }
                        // Appends any subtask instrumentation added by the sendCPlane call.
                        ti.appendList(tis); 
                    }
                    if(pdctx->getUlCb(ul_cb))
                    {
                        if(bfw_header != nullptr)
                        {
                            ul_cb.fh_bfw_coeff_usage_done_fn(ul_cb.fh_bfw_coeff_usage_done_fn_context, bfw_header);
                        }
                    }
                    slot_map->timings.end_t_ul_cplane[i] = Time::nowNs();
                }
            }
            PHYDRIVER_CATCH_EXCEPTIONS();
            POP_RANGE_PHYDRV
        } // if (!pdctx->isCPlaneDisabled)
    }

    ti.add("Cplane error check");
    if(send_Cplane_error) {
        //Abort the rest of the pipeline on any cplane error

        if(pdctx->getUlCb(ul_cb))
        {
            NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Calling ul_tx_error_fn {}\n",__LINE__);
            ul_cb.ul_tx_error_fn(ul_cb.ul_tx_error_fn_context, slot_ind,SCF_FAPI_UL_TTI_REQUEST,SCF_ERROR_CODE_L1_UL_CPLANE_TX_ERROR,cplane_tx_err_cell_idx_list,cplane_tx_err_cell_count, false);
        }
        slot_map->abortTasks();
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Task ul_aggr_1_cplane {} aborted the tasklist for an error", task_num);
    }

    //Increment completion counters
    ti.add("Signal completion");
    slot_map->addULCTasksComplete();
    slot_map->addSlotEndTask();

    ti.add("End Task");

    return 0;
    error_next:
        ////////////////////////////////////////////////////////////////////////
        ///// Currently we do not support pipeline recovery from CUDA/FH errors
        ////////////////////////////////////////////////////////////////////////
        NVLOGF_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "%s line %d: pipeline failed, exit", __func__, __LINE__);
        EXIT_L1(EXIT_FAILURE);

        return 0;
}

int task_work_function_ul_aggr_1_orderKernel(Worker* worker, void* param, int first_cell, int ok_task_num,int isSrs)
{
    char name[64];
    sprintf(name, "UL Task Order Kernel %d", ok_task_num);    
    auto ctx = makeInstrumentationContextUL(param, worker);
    TaskInstrumentation ti(ctx, name, 10);
    ti.add("Start Task");
    SlotMapUl*                                                                   slot_map = (SlotMapUl*)param;
    PhyDriverCtx*                                                                pdctx    = StaticConversion<PhyDriverCtx>(slot_map->getPhyDriverHandler()).get();
    int                                                                          task_num = 1, ret = 0, i = 0;
    uint16_t                                                                     numPrbPuschPucch[UL_MAX_CELLS_PER_SLOT] = {0}, numPrbPrach[UL_MAX_CELLS_PER_SLOT] = {0};
    uint32_t                                                                     numPrbSrs[UL_MAX_CELLS_PER_SLOT] = {0};
    uint8_t *buf_st_1[UL_MAX_CELLS_PER_SLOT]={nullptr},*buf_st_2[UL_MAX_CELLS_PER_SLOT]={nullptr}, *buf_st_3_o0[UL_MAX_CELLS_PER_SLOT]={nullptr},*buf_st_3_o1[UL_MAX_CELLS_PER_SLOT]={nullptr},*buf_st_3_o2[UL_MAX_CELLS_PER_SLOT]={nullptr},*buf_st_3_o3[UL_MAX_CELLS_PER_SLOT]={nullptr};
    uint8_t *buf_pcap_capture[UL_MAX_CELLS_PER_SLOT]={nullptr};
    uint8_t *buf_pcap_capture_ts[UL_MAX_CELLS_PER_SLOT]={nullptr};
    std::array<t_ns,UL_MAX_CELLS_PER_SLOT> slot_start;
    std::array<uint32_t,UL_MAX_CELLS_PER_SLOT> ta4_min_ns,ta4_max_ns;
    std::array<uint32_t,UL_MAX_CELLS_PER_SLOT> ta4_min_ns_srs,ta4_max_ns_srs;
    const uint8_t num_order_cells = slot_map->aggr_order_cell_count;
    uint8_t non_srs_launch = 0;
    FhProxy*                                                                     fhproxy = pdctx->getFhProxy();
    t_ns                                                                         start_t_1, start_t_3;
    int                                                                          sfn = 0, slot = 0;
    int num_prach_occasions = 0;
    int start_ro = 0;
    struct slot_command_api::slot_indication slot_ind = slot_map->getSlot3GPP();
    struct slot_command_api::oran_slot_ind slot_oran_ind = slot_command_api::to_oran_slot_format(slot_ind);
    Cell * cell_ptr = nullptr;
    OrderEntity * oentity = nullptr;
    ULInputBuffer * ulbuf_st1 = nullptr;
    ULInputBuffer * ulbuf_st2 = nullptr;
    ULInputBuffer * ulbuf_pcap_capture = nullptr;
    ULInputBuffer * ulbuf_pcap_capture_ts = nullptr;
    std::vector<ULInputBuffer*>& ulbuf_st3_v = slot_map->aggr_ulbuf_st3;
    ULInputBuffer * prach_ul_buf[PRACH_MAX_OCCASIONS];
    slot_command_api::slot_info_t * slot_info = nullptr;
    slot_command_api::srs_params* srs_pparms = nullptr;
    PhyPuschAggr* pusch= slot_map->aggr_pusch;
    // ULPI-A PUSCH arrives already equalized on the dedicated ULPI-A RXQ, never as
    // antenna-domain IQ, so it takes no part in this kernel. PUCCH and PRACH are
    // unaffected and still order through here as usual.
    PhyPuschAggr* const pusch_st1 = (pusch != nullptr && !pusch->isUlpiaSplit()) ? pusch : nullptr;
    PhyPucchAggr* pucch= slot_map->aggr_pucch;
    PhyPrachAggr* prach= slot_map->aggr_prach;
    PhySrsAggr* srs = slot_map->aggr_srs;
    std::array<uint8_t,UL_MAX_CELLS_PER_SLOT> srs_start_symbol{};
    t_ns t1, t2, t3,t_start_ul_channel_tasks;
    uint32_t cpu;
    uint32_t srsMask = 0;
    uint32_t nonSrsUlMask = 0;
    uint8_t pusch_prb_non_zero=0;
    std::array<uint32_t,UL_MAX_CELLS_PER_SLOT*ORAN_PUSCH_SYMBOLS_X_SLOT> pusch_prb_symbol_map;
    std::array<uint32_t,UL_MAX_CELLS_PER_SLOT*ORAN_PUSCH_SYMBOLS_X_SLOT> pucch_prb_symbol_map;
    std::array<uint32_t,ORAN_PUSCH_SYMBOLS_X_SLOT> num_order_cells_sym_mask_arr;
    std::fill(pusch_prb_symbol_map.begin(),pusch_prb_symbol_map.end(),0);
    std::fill(pucch_prb_symbol_map.begin(),pucch_prb_symbol_map.end(),0);
    std::fill(num_order_cells_sym_mask_arr.begin(),num_order_cells_sym_mask_arr.end(),0);

    //Only run after ULC tasks have completed
    ti.add("ULC Tasks Complete Wait");
    int num_ulc_tasks = slot_map->getNumUlcTasks();
    ret = slot_map->waitULCTasksComplete(num_ulc_tasks);
    if(ret != 0)
    {
        NVLOGW_FMT(TAG,"task_work_function_ul_aggr_1_orderKernel timeout waiting for ULC Tasks, Slot Map {}",slot_map->getId());

        slot_map->addSlotEndTask();

        ti.add("End Task");

        return 0;
    }

    //Check abort condition
    ti.add("Check Task Abort");
    if(slot_map->tasksAborted())
    {
        NVLOGW_FMT(TAG,"task_work_function_ul_aggr_1_orderKernel Task aborted for Slot Map {}",slot_map->getId());

        slot_map->addSlotEndTask();

        ti.add("End Task");

        return 0;
    }

    start_t_1 = Time::nowNs();

    sfn = slot_map->getSlot3GPP().sfn_;
    slot = slot_map->getSlot3GPP().slot_;
    std::optional<CuphyCuptiScopedExternalId> cuphy_cupti_scoped_external_id;
    if (pdctx->cuptiTracingEnabled()) {
        cuphy_cupti_scoped_external_id.emplace(slot_map->getSlot3GPP().t0_);
    }

    ret = getcpu(&cpu, nullptr);
    if(ret != 0)
    {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "getcpu failed for {}", __FUNCTION__);
        goto error_next;
    }

    //NVLOGI_FMT(TAG,"UL Task 1(Order kernel) started on CPU {} for Map {}, SFN slot ({},{})", cpu, slot_map->getId(), sfn, slot);

    // No cell has an ST1, ST2, or PRACH buffer, so there is no OrderEntity to launch.
    // UL-BFW-only slots are expected to land here. A scheduled PUSCH, PUCCH, PRACH,
    // or SRS channel with no buffer is the error case.
    if(num_order_cells == 0)
    {
        if(pusch || pucch || prach || srs)
        {
            NVLOGF_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "SFN {}.{} Map {} has no UL buffers to order", sfn, slot, slot_map->getId());
            goto error_next;
        }
        ti.add("Unlock Next Task");
        if(slot_map->unlockNextTask(task_num, slot_map->getNumCells()) == false)
        {
            NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Task {} cant activate the next one", task_num);
            goto error_next;
        }
        slot_map->addSlotEndTask();
        ti.add("End Task");
        return 0;
    }

    //NVLOGC_FMT(TAG, "Size of occasion array = {}", slot_map->num_prach_occa.size());
    if(pusch||pucch||prach||srs) //Run Order kernel only if one or more of these channels are enabled in the slot map
    {
#ifdef CUPHY_PTI_ENABLE_TRACING
        if (0) if (((sfn % 128) == 64) && (slot == 4))
        {
            pdctx->getUlCtx()->setCtx();
            cuphy_pti_calibrate_gpu_timer(pdctx->get_stream_timing_ul());
        }
#endif

        ti.add("Run Order");
        if(srs)
        {
            srs_pparms = srs->getDynParams();
        }
        for(uint8_t ord = static_cast<uint8_t>(first_cell); ord < num_order_cells; ++ord)
        {
            const uint8_t i = slot_map->aggr_order_src_idx[ord];
            cell_ptr    = slot_map->aggr_cell_list[i];
            ulbuf_st1   = slot_map->aggr_ulbuf_st1[i];
            ulbuf_st2   = slot_map->aggr_ulbuf_st2[i];
            ulbuf_pcap_capture   = slot_map->aggr_ulbuf_pcap_capture[i];
            ulbuf_pcap_capture_ts   = slot_map->aggr_ulbuf_pcap_capture_ts[i];
            buf_st_1[ord]=(ulbuf_st1 == nullptr? nullptr : ulbuf_st1->getBufD());
            buf_st_2[ord] = (ulbuf_st2 == nullptr? nullptr : ulbuf_st2->getBufD());
            // Always use device PCAP rings for order-kernel writes (HBM). Host-mapped
            // byte copies under heavy UL can blow the order-kernel deadline; dump path
            // D2H syncs via ul_pcap_sync_device_to_host before reading getBufH().
            buf_pcap_capture[ord] =
                (ulbuf_pcap_capture == nullptr ? nullptr : ulbuf_pcap_capture->getBufD());
            buf_pcap_capture_ts[ord] =
                (ulbuf_pcap_capture_ts == nullptr ? nullptr : ulbuf_pcap_capture_ts->getBufD());
            num_prach_occasions = slot_map->num_prach_occa[i];
            if(ulbuf_st2 != nullptr && cell_ptr->getRUType() != SINGLE_SECT_MODE) {
                if(isSrs==1)
                {
                    srsMask |= (1U << ord);
                }
            }
            //SRS cell_dyn_info is packed over cells with SRS this slot, so slot-map index i is not a valid index.
            //Map by phy cell id. Skip cells that are not ordering SRS; mixed-slot non-SRS order kernel
            //only needs this for SINGLE_SECT_MODE, where PUSCH and SRS share the same kernel.
            const bool needsSrsStartSymbol =
                (srsMask & (1U << ord)) ||
                (cell_ptr != nullptr && cell_ptr->getRUType() == SINGLE_SECT_MODE);
            if(needsSrsStartSymbol && srs_pparms != nullptr && cell_ptr != nullptr)
            {
                const auto& srs_phy_cells = srs_pparms->phy_cell_index_list;
                const auto it = std::find(srs_phy_cells.begin(), srs_phy_cells.end(),
                                          static_cast<int32_t>(cell_ptr->getPhyId()));
                if(it != srs_phy_cells.end())
                {
                    srs_start_symbol[ord] = srs_pparms->cell_dyn_info[it - srs_phy_cells.begin()].srsStartSym;
                }
                else if((srsMask & (1U << ord)) ||
                        (cell_ptr->getRUType() == SINGLE_SECT_MODE && ulbuf_st2 != nullptr))
                {
                    //Cell has SRS this slot but L2 sent no matching SRS cell params. Bounds check will drop the PRBs.
                    //srsMask covers the dedicated SRS kernel; SINGLE_SECT uses the same kernel as PUSCH so it never sets srsMask.
                    NVLOGW_FMT(TAG,"SFN {}.{} Task UL {} Map {} Cell {} has no SRS dynamic params entry, using srs_start_symbol 0",
                        sfn, slot, task_num, slot_map->getId(), cell_ptr->getPhyId());
                }
            }

            if(cell_ptr == nullptr)
                continue;

            //NVLOGC_FMT(TAG, "Number of occasions = {}", num_prach_occasions);
            for(int idx = 0; idx < PRACH_MAX_OCCASIONS; idx++)
            {
                if(idx < num_prach_occasions)
                {
                    prach_ul_buf[idx] = ulbuf_st3_v[idx + start_ro];
                    //NVLOGC_FMT(TAG, "Addr {} = {}", idx, prach_ul_buf[idx]);
                }
                else
                    prach_ul_buf[idx] = nullptr;
            }
            start_ro += num_prach_occasions;

            buf_st_3_o0[ord]=(prach_ul_buf[0] == nullptr? nullptr : prach_ul_buf[0]->getBufD());
            buf_st_3_o1[ord]=(prach_ul_buf[1] == nullptr? nullptr : prach_ul_buf[1]->getBufD());
            buf_st_3_o2[ord]=(prach_ul_buf[2] == nullptr? nullptr : prach_ul_buf[2]->getBufD());
            buf_st_3_o3[ord]=(prach_ul_buf[3] == nullptr? nullptr : prach_ul_buf[3]->getBufD());

            const bool has_prach_buffer = num_prach_occasions != 0;
            const bool orders_non_srs = (isSrs == 0 && ulbuf_st1 != nullptr) || has_prach_buffer;
            if(orders_non_srs)
            {
                nonSrsUlMask |= (1U << ord);
            }

            if(slot_map->aggr_slot_info[i])
            {
                const auto ul_summary = slot_map->findUlOrderPrbSummary(i, static_cast<uint16_t>(sfn),
                                                                        static_cast<uint16_t>(slot));
                const auto from_cplane = ul_summary.has_value();
                if(orders_non_srs)
                {
                    if(from_cplane)
                    {
                        const bool count_pusch = (pusch_st1 != nullptr);
                        uint32_t total = 0;
                        for(uint32_t sym = 0; sym < ORAN_PUSCH_SYMBOLS_X_SLOT; ++sym)
                        {
                            const uint32_t pusch_sym = count_pusch ? ul_summary->pusch_prbs_per_sym[sym] : 0U;
                            const uint32_t sym_total = pusch_sym + ul_summary->pucch_prbs_per_sym[sym];
                            if(pusch_sym > 0U)
                            {
                                pusch_prb_non_zero = 1;
                            }
                            pusch_prb_symbol_map[ord * ORAN_PUSCH_SYMBOLS_X_SLOT + sym] = sym_total;
                            if(sym_total > 0U)
                            {
                                num_order_cells_sym_mask_arr[sym] |= (0x1 << non_srs_launch);
                            }
                            total += sym_total;
                        }
                        if(total > std::numeric_limits<uint16_t>::max())
                        {
                            NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "SFN {}.{} Cell {} PUSCH/PUCCH C-plane count {} exceeds 65535; runOrder() stores the low 16 bits", sfn, slot, cell_ptr->getPhyId(), total);
                        }
                        numPrbPuschPucch[ord] = static_cast<uint16_t>(total);
                    }
                    else
                    {
                        numPrbPuschPucch[ord] = fhproxy->countPuschPucchPrbs(*(slot_map->aggr_slot_info[i]), (pusch_st1 == nullptr) ? 0 : cell_ptr->geteAxCNumPusch(), cell_ptr->geteAxCNumPucch(),&pusch_prb_symbol_map[ord*ORAN_PUSCH_SYMBOLS_X_SLOT],&pucch_prb_symbol_map[ord*ORAN_PUSCH_SYMBOLS_X_SLOT],&num_order_cells_sym_mask_arr[0],non_srs_launch,pusch_prb_non_zero,param);
                    }
                }
                numPrbPrach[ord] = fhproxy->countPrachPrbs(*(slot_map->aggr_slot_info[i]), cell_ptr->geteAxCNumPrach(), param);
                numPrbSrs[ord] = fhproxy->countSrsPrbs(*(slot_map->aggr_slot_info[i]), cell_ptr->geteAxCNumSrs());
                // SRS is already absent from a C-plane summary. Subtract it only
                // from the FAPI full-band count used in single-section mode.
                if(!from_cplane && orders_non_srs && cell_ptr->getRUType() == SINGLE_SECT_MODE) {
                    numPrbPuschPucch[ord] -= numPrbSrs[ord]; // We can't know ahead of time how many SRS prbs there will be, so we set PUSCH to be all of them, then subtract the SRS prbs from the PUSCH prbs
                    //Handles use case where slot contains PUCCH PDU followed by PUSCH PDU. In this case pusch_prb_non_zero will be 0 as PUSCH symbol map is empty
                    //so to handle this use case, we need to set pusch_prb_non_zero to 1 if there are PUSCH PRBs in the slot
                    if(numPrbPuschPucch[ord] > 0 && pusch_st1 != nullptr)
                    {
                        pusch_prb_non_zero = 1;
                    }
                }

                NVLOGI_FMT(TAG, "SFN {}.{} Task UL {} Map {} Cell {} requesting {} PUSCH/PUCCH ({}) {} PRACH {} SRS PRBs", sfn, slot, task_num,slot_map->getId(),cell_ptr->getPhyId(),numPrbPuschPucch[ord], (from_cplane && orders_non_srs) ? "cplane" : "fapi", numPrbPrach[ord],numPrbSrs[ord]);
            }
            slot_start[ord]=slot_map->getSlotRefTs() + t_ns(AppConfig::getInstance().getTaiOffset()) + t_ns(Cell::getTtiNsFromMu(cell_ptr->getMu()) * (cell_ptr->getSlotAhead()-1)); //getSlotRefTs() is L2A slot tick + 1
            ta4_min_ns[ord]=cell_ptr->getTa4MinNs();
            ta4_max_ns[ord]=cell_ptr->getTa4MaxNs();
            ta4_min_ns_srs[ord]=cell_ptr->getTa4MinNsSrs();
            ta4_max_ns_srs[ord]=cell_ptr->getTa4MaxNsSrs();
            if(orders_non_srs)
            {
                ++non_srs_launch;
            }
            if(pdctx->ru_health_check_enabled() && (cell_ptr->isHealthy() == false) && (nonSrsUlMask != 0))
            {
                cell_ptr->num_consecutive_unhealthy_slots++;
                NVLOGI_FMT(TAG,"SFN {}.{} Task UL {} Map {} Cell {} is unhealthy. Order kernel processing will be skipped",sfn, slot, task_num,slot_map->getId(),cell_ptr->getPhyId());
            }
            if(pdctx->ru_health_check_enabled() && (cell_ptr->isHealthySrs() == false) && (srsMask != 0))
            {
                cell_ptr->num_consecutive_unhealthy_slots_srs++;
                NVLOGI_FMT(TAG,"SFN {}.{} Task UL {} Map {} Cell {} is unhealthy. SRS Order kernel processing will be skipped",sfn, slot, task_num,slot_map->getId(),cell_ptr->getPhyId());
            }            
        }
        NVLOGD_FMT(TAG,"Slot Map ({}), num_ordered_cells({})",slot_map->getId(),num_order_cells);

        ////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
        ///////// Order Kernel
        ////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
        oentity     = slot_map->aggr_order_entity;
        slot_map->timings.start_t_ul_order_cuda = Time::nowNs();
        if(oentity == nullptr)
        {
            NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "No OrderEntity for Map {}", slot_map->getId());
            goto error_next;
        }
        ret = oentity->runOrder(slot_oran_ind,
                        numPrbPuschPucch, //FIXME: this should be numPrbPusch + numPrbPucch
                        buf_st_1,
                        buf_pcap_capture,
                        buf_pcap_capture_ts,
                        numPrbPrach,
                        buf_st_3_o0,
                        buf_st_3_o1,
                        buf_st_3_o2,
                        buf_st_3_o3,
                        pdctx->getStartSectionIdPrach(),
                        pdctx->getStartSectionIdPrach()+1,
                        pdctx->getStartSectionIdPrach()+2,
                        pdctx->getStartSectionIdPrach()+3,
                        numPrbSrs,
                        buf_st_2,
                        slot_start,
                        ta4_min_ns,
                        ta4_max_ns,
                        ta4_min_ns_srs,
                        ta4_max_ns_srs,
                        num_order_cells,
                        srsMask,
                        srs_start_symbol,
                        nonSrsUlMask,
                        ((pusch_st1==nullptr)?nullptr:pusch_st1->getSymOrderSigDoneGpuFlag(0)),
                        pusch_prb_symbol_map,
                        num_order_cells_sym_mask_arr,pusch_prb_non_zero,(uint32_t)slot_map->getId()
        );
        if(ret != 0)
        {
            NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "runOrder failed with {} for Map {}", ret, slot_map->getId());
            goto error_next;
        }
        slot_map->timings.end_t_ul_order_cuda = Time::nowNs();
    }

    ti.add("Unlock Next Task");
    if(slot_map->unlockNextTask(task_num, slot_map->getNumCells()) == false)
    {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Task {} can't activate the next one", task_num);
        goto error_next;
    }

    slot_map->addSlotEndTask();

    start_t_3 = Time::nowNs();

    ti.add("End Task");

    return 0;

error_next:
    ////////////////////////////////////////////////////////////////////////
    ///// Currently we do not support pipeline recovery from CUDA/FH errors
    ////////////////////////////////////////////////////////////////////////
    NVLOGF_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "%s line %d: pipeline failed, exit", __func__, __LINE__);
    EXIT_L1(EXIT_FAILURE);

    slot_map->abortTasks();
    NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Task ul_aggr_1_orderKernel aborted the tasklist for an error");
    return -1;
}

int task_work_function_ul_aggr_ulpia_orderKernel(Worker* worker, void* param, int first_cell, [[maybe_unused]] int ok_task_num, int /*unused*/)
{
    auto ctx = makeInstrumentationContextUL(param, worker);
    TaskInstrumentation ti(ctx, "UL Task ULPI-A Order Kernel", 10);
    ti.add("Start Task");

    auto*         slot_map = static_cast<SlotMapUl*>(param);
    PhyDriverCtx* pdctx    = StaticConversion<PhyDriverCtx>(slot_map->getPhyDriverHandler()).get();

    OrderEntity* oentity = slot_map->aggrGetOrderEntity();
    if (oentity == nullptr) {
        // Task 2 gates on this increment and, on an ULPI-A-only slot, no legacy order
        // kernel runs to supply it. Every exit path must unlock exactly once, as the
        // launch path below does, or the UL pipeline stalls until AGGR3 times out.
        slot_map->unlockNextTask(1, slot_map->getNumCells());
        slot_map->setUlpiaUl1ChannelEnd();
        slot_map->addSlotEndTask();
        return 0;
    }

    struct slot_command_api::slot_indication slot_ind_ulpia = slot_map->getSlot3GPP();
    struct slot_command_api::oran_slot_ind slot_oran_ind = slot_command_api::to_oran_slot_format(slot_ind_ulpia);

    std::array<t_ns,      UL_MAX_CELLS_PER_SLOT> slot_start{};
    std::array<uint64_t,  UL_MAX_CELLS_PER_SLOT> ta4_min_ns_ulpia{};
    std::array<uint64_t,  UL_MAX_CELLS_PER_SLOT> ta4_max_ns_ulpia{};
    uint32_t ulpiaNumPrb[UL_MAX_CELLS_PER_SLOT] = {0};
    uint8_t* buf_ulpia[UL_MAX_CELLS_PER_SLOT]   = {nullptr};
    std::array<ulpia_cplane_slot_inputs, UL_MAX_CELLS_PER_SLOT> cplane_inputs{};
    uint8_t  num_order_cells = 0;
    uint32_t ulpiaCellMask   = 0;
    FhProxy* fhproxy = pdctx->getFhProxy();
    // Scratch for countPuschPucchPrbs; the per-symbol maps are not consumed by this kernel.
    std::array<uint32_t, UL_MAX_CELLS_PER_SLOT * ORAN_PUSCH_SYMBOLS_X_SLOT> ulpia_prb_symbol_map{};
    std::array<uint32_t, UL_MAX_CELLS_PER_SLOT * ORAN_PUSCH_SYMBOLS_X_SLOT> ulpia_pucch_symbol_map{};
    std::array<uint32_t, ORAN_PUSCH_SYMBOLS_X_SLOT> ulpia_sym_mask_arr{};


    for (uint8_t ord = static_cast<uint8_t>(first_cell); ord < slot_map->aggr_order_cell_count; ++ord)
    {
        const uint8_t src = slot_map->aggr_order_src_idx[ord];
        Cell* cell_ptr = slot_map->aggr_cell_list[src];
        ULInputBuffer* tx_ulpia = (src < slot_map->aggr_ulbuf_tx_ulpia.size())
                                  ? slot_map->aggr_ulbuf_tx_ulpia[src] : nullptr;
        if (cell_ptr == nullptr || !cell_ptr->isUlpiaEnabled() || tx_ulpia == nullptr)
        {
            continue;
        }

        // ord is the OrderEntity index reserve() used for cell_id[] and the ULPI GDR
        // arrays. src is the early-map index of the buffers and slot_info. Those differ
        // when store/replay kept a UL_TTI that produced no uplink buffer.
        slot_start[ord]       = slot_map->getSlotRefTs()
                                     + t_ns(AppConfig::getInstance().getTaiOffset())
                                     + t_ns(Cell::getTtiNsFromMu(cell_ptr->getMu()) * (cell_ptr->getSlotAhead() - 1));
        ta4_min_ns_ulpia[ord] = cell_ptr->getTa4MinNsUlpia();
        ta4_max_ns_ulpia[ord] = cell_ptr->getTa4MaxNsUlpia();
        // ULPI-A is layer-domain: the O-RU returns one equalized stream per layer of a UE group,
        // one layer per eAxC. So the completion gate is each UE group's PRBs x symbols x layers,
        // with the group's layers the sum of its UEs' layers: in an SDMA group each UE has its own
        // layers. A UE spread over disjoint PRB ranges is one UE group per range, so each range
        // counts its own PRBs once.
        //
        // Slot-command params, NOT the cuPHY dyn prms. getPuschDynParams() is only populated by
        // PhyPuschAggr::setup(), which runs in AGGR1 after this order-kernel task.
        // getPuschUlpiaExpectedUplanePrbs() reads the slot command's pusch_params, filled at FAPI
        // parse time, the same source the ULPI-A C-plane uses.
        if (slot_map->aggr_pusch != nullptr)
        {
            ulpiaNumPrb[ord] = slot_map->aggr_pusch->getPuschUlpiaExpectedUplanePrbs(cell_ptr->getPhyId());
        }
        // Without UE groups for the cell, fall back to the slot's PUSCH PRB count from
        // countPuschPucchPrbs rather than a zero target, which would complete the slot
        // instantly. It already sums numPrbc*numSymbols across symbols, so its result is the
        // whole-slot total. The PUCCH eAxC count is 0, so no PUCCH PRB is counted, on mMIMO
        // cells too: this kernel orders only the equalized ULPI-A layers.
        if (ulpiaNumPrb[ord] == 0 && src < UL_MAX_CELLS_PER_SLOT && slot_map->aggr_slot_info[src])
        {
            const size_t ulpia_eaxc_count = cell_ptr->geteAxCIdsUlpia().size();
            uint8_t ulpia_prb_non_zero = 0;
            ulpiaNumPrb[ord] = fhproxy->countPuschPucchPrbs(
                *(slot_map->aggr_slot_info[src]),
                ulpia_eaxc_count,
                0,
                &ulpia_prb_symbol_map[ord * ORAN_PUSCH_SYMBOLS_X_SLOT],
                &ulpia_pucch_symbol_map[ord * ORAN_PUSCH_SYMBOLS_X_SLOT],
                ulpia_sym_mask_arr.data(),
                ord,
                ulpia_prb_non_zero,
                param);
        }
        // The order kernel writes the cell's equalized IQ into its ULPI-A TX buffer (pTX_ULPIA).
        buf_ulpia[ord] = tx_ulpia->getBufD();
        // ST9: the order kernel writes the slot's 1/Ree tensor with the extents that PUSCH setup
        // gives cuPHY, which runs after this task.
        ULInputBuffer* reeinv = (src < slot_map->aggr_ulbuf_reeinv.size())
                                ? slot_map->aggr_ulbuf_reeinv[src] : nullptr;
        const bool decode_st9  = cell_ptr->isUlpiaSt9DecodeEnabled() && reeinv != nullptr;
        const bool decode_st10 = cell_ptr->isUlpiaSt10DecodeEnabled();
        if ((decode_st9 || decode_st10) && slot_map->aggr_pusch != nullptr)
        {
            const nv::PuschUlpiaSlotLayout layout = slot_map->aggr_pusch->getPuschUlpiaSlotLayout(cell_ptr->getPhyId());
            ulpia_cplane_slot_inputs& in = cplane_inputs[ord];
            if (decode_st10)
            {
                in.st10_decode = true;
                // The kernel keeps ULPIA_ST10_MAX_UES records and drops UEs beyond them, so it
                // cannot wait for more.
                in.expected_st10_ues = std::min(layout.st10_ues, ULPIA_ST10_MAX_UES);
                in.ueid_layer_bits   = cell_ptr->getUlpiaUeIdLayerBits();
            }
            // The extents come from FAPI. Outside the tensor's allocation the cell keeps the seed
            // this slot, and the exit gate does not wait for ST9.
            if (decode_st9)
            {
                if (ulpia_reeinv_layout_fits(layout.n_layers, layout.n_dmrs_syms))
                {
                    in.reeinv          = aerial::casts::assume_cast<float>(static_cast<void*>(reeinv->getBufD()));
                    in.n_layers        = layout.n_layers;
                    in.n_dmrs_syms     = layout.n_dmrs_syms;
                    in.expected_prbs   = layout.st9_prbs;
                    in.sinr_scale      = cell_ptr->getUlpiaSt9SinrScale();
                    in.carrier_num_prb = cell_ptr->getUlpiaCarrierNumPrb();
                    // The cell's UE groups: the kernel sums each group's ST9 into its post-EQ noise.
                    in.n_noise_ranges  = slot_map->aggr_pusch->getPuschUlpiaSt9Ranges(
                        cell_ptr->getPhyId(), std::span<ulpia_st9_range>(in.noise_ranges));
                }
                else
                {
                    const unsigned log_layers = layout.n_layers;
                    const unsigned log_syms   = layout.n_dmrs_syms;
                    NVLOGW_FMT(TAG, "[ULPI-A] Cell {} slot layout {} layers x {} DMRS positions exceeds the 1/Ree tensor; "
                               "ST9 is not decoded this slot", cell_ptr->getPhyId(), log_layers, log_syms);
                }
            }
        }

        ulpiaCellMask |= (1U << ord);
        num_order_cells++;
    }

    if (ulpiaCellMask == 0) {
        // Same gate as the oentity == nullptr path above: unlock before leaving.
        slot_map->unlockNextTask(1, slot_map->getNumCells());
        slot_map->setUlpiaUl1ChannelEnd();
        slot_map->addSlotEndTask();
        return 0;
    }

    ti.add("Launch ULPI-A order kernel");
    int ret = oentity->runOrderUlpia(
        slot_oran_ind,
        ulpiaNumPrb,
        buf_ulpia,
        slot_start,
        ta4_min_ns_ulpia,
        ta4_max_ns_ulpia,
        cplane_inputs,
        num_order_cells,
        ulpiaCellMask);


    if (ret != 0)
    {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
            "ULPI-A order kernel launch failed for slot {}", slot_map->getId());
    }

    // Unblock task 2 (PUCCH/PRACH/UL-aggr) — mirrors the regular order kernel path.
    // task_work_function_ul_aggr_2 spins on checkCurrentTask(2) which requires
    // task_current_number >= num_cells; unlockNextTask(1, ...) provides that increment.
    ti.add("Unlock Next Task");
    slot_map->unlockNextTask(1, slot_map->getNumCells());

    slot_map->setUlpiaUl1ChannelEnd();
    slot_map->addSlotEndTask();
    return ret;
}

int task_work_function_ul_aggr_2(Worker* worker, void* param, int first_cell, int num_cells,int num_ul_tasks)
{
    auto ctx = makeInstrumentationContextUL(param, worker);
    TaskInstrumentation ti(ctx, "UL Task UL AGGR 2", 10);
    ti.add("Start Task");
    int                                                                          task_num = 2, ret_task = 0, ret_order = 0, completed_cells = 0;
    int                                                                          ret_rx = 0;
    SlotMapUl*                                                                   slot_map = (SlotMapUl*)param;
    PhyDriverCtx*                                                                pdctx    = StaticConversion<PhyDriverCtx>(slot_map->getPhyDriverHandler()).get();
    int                                                                          printed = 0, totMsg = 0, num_msgs = 0; //, umsg_index=0;
    t_ns                                                                         start_t_1, start_t_2, start_t_3, start_free_t, start_rx;
    t_ms                                                                         thresholdms_t(1);
    std::array<enum ul_status, UL_MAX_CELLS_PER_SLOT>                            ul_status_index = {UL_INIT};
    t_ns                                                                         ul_start_t[UL_MAX_CELLS_PER_SLOT]={};
    int                                                                          sfn = 0, slot = 0, ret = 0;
    FhProxy*                                                                     fhproxy = pdctx->getFhProxy();
    PhyPuschAggr*                                                                pusch = slot_map->aggr_pusch;
    PhyPucchAggr*                                                                pucch = slot_map->aggr_pucch;
    PhyPrachAggr*                                                                prach = slot_map->aggr_prach;
    OrderEntity*                                                                 oentity  = slot_map->aggr_order_entity;
    int num_ulc_tasks = slot_map->getNumUlcTasks();

    /////////////////////////////////////////////////////////////////////////////////////
    //// Wait completion previous task
    /////////////////////////////////////////////////////////////////////////////////////
    uint32_t cpu;
    ret = getcpu(&cpu, nullptr);
    if(ret != 0)
    {
        NVLOGE(TAG, "getcpu failed for %s\n", __FUNCTION__);
        goto error_next;
    }
    sfn = slot_map->getSlot3GPP().sfn_;
    slot = slot_map->getSlot3GPP().slot_;

    //NVLOGI(TAG,"UL Task 2 started on CPU %u for Map %d, SFN slot (%d,%d)\n", cpu, slot_map->getId(), sfn, slot);
    start_t_1 = Time::nowNs();

    //Only run after ULC tasks have completed
    ti.add("ULC Tasks Complete Wait");
    ret = slot_map->waitULCTasksComplete(num_ulc_tasks);
    if(ret != 0)
    {
        NVLOGW_FMT(TAG,"task_work_function_ul_aggr_2 timeout waiting for ULC Tasks, Slot Map {}",slot_map->getId());
        goto error_next;
    }
    
    ti.add("Wait Current Task");
    while(1)
    {

        //Check abort condition and whether we can move forward in the task
        ret_task = slot_map->checkCurrentTask(task_num, slot_map->getNumCells());
        if(ret_task == -1)
        {
            NVLOGI(TAG, "Task UL %d Map %u got SlotMapUl abort notification\n", task_num, slot_map->getId());
            goto error_next;
        }
        else if(ret_task == 1)
            break;
        else
        {
            if(printed == 0 && Time::getDifferenceNowToNs(start_t_1) > thresholdms_t)
            { //1ms
                NVLOGI(TAG, "Previous task %d Map %u is taking more than %u ms\n", task_num - 1 ,slot_map->getId(), thresholdms_t.count());
                printed = 1;
            }
        }
    }

    start_t_2 = Time::nowNs();

    ti.add("RX Data");
    PUSH_RANGE_PHYDRV("UL RX", 1);
    // while(completed_cells < slot_map->getNumCells()) // Add time constraints? E.g. // Time::getDifferenceNsToNow(slot_map->getTaskTsExec(task_num)) < t_ns(Cell::getTtiNsFromMu(MU_SUPPORTED))
    while(completed_cells < num_cells)
    {
        for(int i = first_cell; i < first_cell + num_cells && i < slot_map->getNumCells(); i++)
        {
            Cell*     cell_ptr    = slot_map->aggr_cell_list[i];           

            ////////////////////////////////////////////////////////////////////////////////////////
            //// FIXME: Temporary condition in case of PUCCH only
            ////////////////////////////////////////////////////////////////////////////////////////
            if(pucch == nullptr && pusch == nullptr && prach == nullptr)
            {
                ul_status_index[i] = UL_ORDERED;
                completed_cells++;
                continue;
            }
            ////////////////////////////////////////////////////////////////////////////////////////

            /*
            * No need to RX packets from cells connected to this PUSCH object because
            * the Order Kernel has already completed
            */
            if(ul_status_index[i] == UL_ORDERED)
            {
                // NVLOGE(TAG, AERIAL_CUPHYDRV_API_EVENT, "UL2 skip cell %d\n", cell_ptr->getPhyId());
                continue;
            }

            /*
             * Intialization: lock RX queues
             * Cell will be immediately used in the switch
             */
            if(ul_status_index[i] == UL_INIT)
            {
                cell_ptr->lockRxQueue();
                ul_status_index[i] = UL_SETUP;
                ul_start_t[i] = Time::nowNs();
            }

            /* Setup: Wait to start Order Kernel */
            if(ul_status_index[i] == UL_SETUP)
            {
                start_rx = Time::nowNs();
                ret_rx = fhproxy->UserPlaneReceivePackets(cell_ptr->getPeerId());
                if(ret_rx < 0)
                {
                    NVLOGE(TAG, AERIAL_CUPHYDRV_API_EVENT, "Task UL %d Map %lu cell %u rxUplane failed -1",task_num,slot_map->getId(),cell_ptr->getPhyId());
                    goto error_next;
                }

                /* Process U-plane packet for PUSCH and/or PRACH */
                if(ret_rx > 0 || fhproxy->UserPlaneCheckMsg(cell_ptr->getPeerId()))
                {
                    // Enable Order Kernel
                    oentity->enableOrder(i,ORDER_KERNEL_START);

                    // Update timers
                    slot_map->timings.start_t_ul_order   = Time::nowNs();
                    slot_map->timings.start_t_ul_rx_pkts[i] = start_rx;
                    slot_map->timings.end_t_ul_rx_pkts[i]   = Time::nowNs();
                    NVLOGI(TAG, "SFN %d.%d Task UL %d Map %lu Cell %u received %d packets during UL_SETUP state\n",sfn,slot,task_num,slot_map->getId(),cell_ptr->getPhyId(),ret_rx);
                    
                    // Move forward
                    ul_status_index[i]              = UL_START;
                    continue;
                }
                /* CPU timeout per cell: Prevent any deadlock if no U-plane packet arrives */
                else if ((Time::nowNs() - ul_start_t[i]).count() > pdctx->getUlOrderTimeoutCPU())
                {
                    // Abort Order Kernel
                    oentity->enableOrder(i,ORDER_KERNEL_ABORT);

                    // Update timers
                    slot_map->timings.start_t_ul_order   = Time::nowNs();
                    slot_map->timings.start_t_ul_rx_pkts[i] = start_rx;
                    slot_map->timings.end_t_ul_rx_pkts[i]   = Time::nowNs();

                    // Move forward
                    ul_status_index[i]              = UL_START;

                    NVLOGI(TAG, "SFN %d.%d Task UL %d Map %lu Cell %u is not receiving U-plane. Abort Order kernel\n",sfn,slot,task_num,slot_map->getId(),cell_ptr->getPhyId());
                    continue;
                }
            }

            if(ul_status_index[i] == UL_START)
            {
                /* Check Order Kernel completion */
                ret_order = oentity->checkOrderCPU(false);

                /* Order Kernel IS completed. RX other packets */
                if(ret_order == 1)
                {
                    slot_map->timings.end_t_ul_order     = Time::nowNs();

                    // Free Umsgs
                    slot_map->timings.start_t_ul_freemsg[i] = slot_map->timings.end_t_ul_order;
                    // cell_ptr->freeUmsg();
                    fhproxy->UserPlaneFreeMsg(cell_ptr->getPeerId());
                    slot_map->timings.end_t_ul_freemsg[i]   = Time::nowNs();

                    // Move forward
                    ul_status_index[i] = UL_ORDERED;
                    completed_cells++;

                    cell_ptr->unlockRxQueue();                    
                    NVLOGI(TAG, "SFN %d.%d Task UL %d Map %lu Cell %u transitioned to UL_ORDERED state\n",sfn,slot,task_num,slot_map->getId(),cell_ptr->getPhyId());

                    // NVLOGE(TAG, AERIAL_CUPHYDRV_API_EVENT, "ORDER %ld completed at %ld\n", oentity->getId(), Time::nowNs().count());
                    // NVSLOGI(TAG)     << "Task UL " << task_num << " Map " << slot_map->getId() << " ORDER " << oentity->getId() << " COMPLETED cell " << cell_ptr->getPhyId();
                                    // << " free time is " << Time::NsToUs(slot_map->timings.end_t_ul_freemsg[i] - slot_map->timings.start_t_ul_freemsg[i]).count() << " us";

                    continue;
                }
                /* Order Kernel IS NOT completed. RX other packets */
                else if(ret_order == 0)
                {
                    ret_rx = fhproxy->UserPlaneReceivePackets(cell_ptr->getPeerId());
                    if(ret_rx < 0)
                    {
                        NVLOGE(TAG, AERIAL_CUPHYDRV_API_EVENT, "Task UL %d Map %lu cell %u rxUplane failed -1",task_num,slot_map->getId(),cell_ptr->getPhyId());
                        goto error_next;
                    }

                    if(ret_rx > 0)
                    {
                        NVLOGI(TAG, "SFN %d.%d Task UL %d Map %lu Cell %u received %d packets during UL_START state\n",sfn,slot,task_num,slot_map->getId(),cell_ptr->getPhyId(),ret_rx);
                        slot_map->timings.end_t_ul_rx_pkts[i] = Time::nowNs();
                        //F13 use-case requires cleanup during the slot
                        // cell_ptr->freeUmsg();
                        fhproxy->UserPlaneFreeMsg(cell_ptr->getPeerId());
                    }
                }
                /* Internal error */
                else
                {
                    NVLOGE(TAG, AERIAL_CUPHYDRV_API_EVENT, " Map %lu cell %u returned checkOrder %d\n",slot_map->getId(),cell_ptr->getPhyId(),ret_order);
                    goto error_next;
                }
            }
        }
    }
    POP_RANGE_PHYDRV

    slot_map->addSlotEndTask();

    start_t_3 = Time::nowNs();

    ti.add("Unlock Next Task");
    if(slot_map->unlockNextTask(task_num, num_cells) == false)
    {
        NVLOGE(TAG, AERIAL_CUPHYDRV_API_EVENT, "Task %d can't activate the next one\n", task_num );
        return -1;
    }

    ti.add("End Task");

    return 0;

error_next:
    ////////////////////////////////////////////////////////////////////////
    ///// Currently we do not support pipeline recovery from CUDA/FH errors
    ////////////////////////////////////////////////////////////////////////
    NVLOGF(TAG, AERIAL_CUPHYDRV_API_EVENT, "%s line %d: pipeline failed, exit\n", __func__, __LINE__);
    EXIT_L1(EXIT_FAILURE);

    slot_map->abortTasks();
    NVLOGE(TAG, AERIAL_CUPHYDRV_API_EVENT, "Task ul_aggr_2 aborted the tasklist for an error\n");
    return -1;
}

namespace {

constexpr t_ns k_early_uci_wait(5 * NS_X_MS);

// Result of one early-UCI poll pass. Done and Failed are terminal and are kept in EarlyUciPhase::terminal.
// Pending: try again next pass. The PUCCH query is still outstanding, it completed on this pass, or the sub-slot event is not complete.
// Subslot: poll_pucch_run did not query and the PUCCH wait is already satisfied. The caller runs finish_subslot().
// Done:    terminal. deliver_early_uci returned. A missing UL callback skips the callback, the copy, and the signal. The AGGR3 loop opens the PUSCH gate.
// Failed:  terminal. A wait timed out, or the full-slot copy or completion signal failed. The callback has already run in those two failures.
enum class EarlyUciStep : uint8_t { Pending, Subslot, Done, Failed };

struct EarlyUciPhase {
    EarlyUciStep terminal{EarlyUciStep::Pending}; //!< Done or Failed once ended. Else keep polling.
    bool pucch_done{false}; //!< PUCCH wait is done. Next pass returns Subslot and skips the query.
    bool pucch_clock{false}; //!< True after the PUCCH Wait checkpoint is added.
    bool subslot_clock{false}; //!< True after the UCI Det Completion WAIT checkpoint is added.
    bool copy_queued{false}; //!< True after PUSCH_RUN_FULL_SLOT_COPY has been launched.
    bool completion_signaled{false}; //!< True only after signalRunCompletionEvent() records run_completion.
    t_ns pucch_start{}; //!< First PUCCH query time. The 5 ms timeout starts here.
    t_ns subslot_start{}; //!< First sub-slot query time. The 5 ms timeout starts here.
};

/**
 * Open the early-UCI record and add its first checkpoints.
 *
 * The record name stays "UL Task AGGR3 Early UCI IND". aerial_postproc reads
 * "Signal Completion" and "Run PUSCH_RUN_FULL_SLOT_COPY", added by later
 * helpers, for EH detection and t0_to_pusch_eh_completion. Full Task starts
 * at the first checkpoint, added here. On the early-HARQ path that call is
 * the first pass after phase open. On the absent, ULC-timeout, and abort
 * paths it is the time of that event.
 *
 * @param[out] early_ti Receives the new record
 * @param[in] ctx Instrumentation context copied into the record
 */
void begin_early_uci_trace(std::optional<TaskInstrumentation>& early_ti, const TaskInstrumentationContext& ctx)
{
    early_ti.emplace(ctx, "UL Task AGGR3 Early UCI IND", 10);
    early_ti->add("Start Task");
    early_ti->add("ULC Tasks Complete Wait");
    early_ti->add("Check Task Abort");
}

/**
 * Add End Task and drop the early-UCI record.
 *
 * Does nothing when early_ti is empty.
 *
 * @param[in,out] early_ti Record to close. Left empty.
 */
void close_early_uci_trace(std::optional<TaskInstrumentation>& early_ti)
{
    if(!early_ti.has_value())
    {
        return;
    }
    early_ti->add("End Task");
    early_ti.reset();
}

/**
 * Latch the early-UCI phase as failed.
 *
 * @param[in,out] phase terminal is set to EarlyUciStep::Failed
 * @return EarlyUciStep::Failed
 */
[[nodiscard]] EarlyUciStep fail_early_uci(EarlyUciPhase& phase)
{
    phase.terminal = EarlyUciStep::Failed;
    return EarlyUciStep::Failed;
}

/**
 * Take one non-blocking step of the PUCCH completion wait.
 *
 * Queries the PUCCH run event at most once. The pass that sees the event
 * complete sets pucch_done and returns Pending. The next pass returns
 * Subslot and does not query. A timeout does not open the PUSCH gate.
 *
 * @param[in,out] phase PUCCH wait clocks and the latched terminal
 * @param[in] slot_map Used for the timeout log
 * @param[in] pucch PUCCH aggregation. Null skips the event query
 * @param[in] pucch_waiter Host waiter. WAIT_STATE_COMPLETED skips the query
 * @param[in,out] early_ti Receives the PUCCH Wait checkpoint
 * @param[in] now Time of this pass
 * @return EarlyUciStep::Pending while the query is outstanding, and on the
 *         pass that sees the event complete
 * @return EarlyUciStep::Subslot when this pass does not query because the
 *         PUCCH wait is already satisfied
 * @return EarlyUciStep::Failed when the wait exceeds 5 ms
 * @return The latched Done or Failed when phase.terminal is no longer Pending
 */
[[nodiscard]] EarlyUciStep poll_pucch_run(
    EarlyUciPhase& phase,
    SlotMapUl& slot_map,
    PhyPucchAggr* pucch,
    PhyWaiter& pucch_waiter,
    TaskInstrumentation& early_ti,
    t_ns now)
{
    if(phase.terminal != EarlyUciStep::Pending)
    {
        return phase.terminal;
    }
    if(phase.pucch_done || pucch == nullptr || pucch_waiter.getState() == WAIT_STATE_COMPLETED)
    {
        if(!phase.pucch_clock)
        {
            early_ti.add("PUCCH Wait");
            phase.pucch_clock = true;
        }
        phase.pucch_done = true;
        return EarlyUciStep::Subslot;
    }
    if(!phase.pucch_clock)
    {
        early_ti.add("PUCCH Wait");
        phase.pucch_start = now;
        phase.pucch_clock = true;
    }
    const bool finished = (pucch->waitRunCompletionEventNonBlocking() == 1);
    if(now - phase.pucch_start > k_early_uci_wait)
    {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "ERROR: AGGR 3 Early UCI IND task waiting for PUCCH run completion event more than {} ns for Slot Map {}",
                k_early_uci_wait.count(), slot_map.getId());
        return fail_early_uci(phase);
    }
    if(finished)
    {
        phase.pucch_done = true;
    }
    return EarlyUciStep::Pending;
}

/**
 * Run the early-UCI callback, the full-slot copy, and the completion signal.
 *
 * A missing UL callback returns Pending and skips the copy and the signal.
 * It does not latch Failed. Copy or signal failure latches Failed. Success
 * returns Pending. finish_subslot() is what latches Done.
 *
 * @param[in,out] phase Latches Failed when the copy or the signal fails
 * @param[in] slot_map Supplies the slot-map id and t0 for the callback
 * @param[in] pdctx Supplies the UL callback and the phase-2 stream
 * @param[in,out] pusch Runs the copy and signals completion
 * @param[in,out] early_ti Receives the callback, copy, and signal checkpoints
 * @param[in] slot_ind Slot indication passed to the callback
 * @param[in] slot Slot number used to pick the phase-2 stream
 * @return EarlyUciStep::Pending when the UL callback is missing, or when the
 *         callback, copy, and signal all succeed
 * @return EarlyUciStep::Failed when the full-slot copy or the completion
 *         signal fails
 */
[[nodiscard]] EarlyUciStep deliver_early_uci(
    EarlyUciPhase& phase,
    SlotMapUl& slot_map,
    PhyDriverCtx* pdctx,
    PhyPuschAggr& pusch,
    TaskInstrumentation& early_ti,
    const slot_command_api::slot_indication& slot_ind,
    int slot)
{
    NVLOGI_FMT(TAG, "Triggering Early UCI Indication Callback to L2A for Slot Map {}", slot_map.getId());
    slot_command_api::ul_slot_callbacks ul_cb;
    if(!pdctx->getUlCb(ul_cb))
    {
        return EarlyUciStep::Pending;
    }

    early_ti.add("Early UCI Callback");
    ul_cb.callback_fn_early_uci(ul_cb.callback_fn_early_uci_context, slot_ind, *pusch.getDynParams(), pusch.getPuschDynParams()->pDataOut, pusch.getPuschStatParams(), slot_map.get_t0());

    early_ti.add("Run PUSCH_RUN_FULL_SLOT_COPY");
    if(!phase.copy_queued)
    {
        if(pusch.run(cuphyPuschRunPhase_t::PUSCH_RUN_FULL_SLOT_COPY))
        {
            NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "PUSCH run phase PUSCH_RUN_FULL_SLOT_COPY returned error");
            return fail_early_uci(phase);
        }
        phase.copy_queued = true;
    }

    cudaStream_t* streams = pdctx->getUlOrderStreamsPusch();
    cudaStream_t phase2_stream;
    if(pdctx->splitUlCudaStreamsEnabled())
    {
        phase2_stream = ((slot % 10 == 3) || (slot % 10 == 4)) ? streams[PHASE2_SPLIT_STREAM1] : streams[PHASE2_SPLIT_STREAM2];
    }
    else
    {
        phase2_stream = streams[PHASE2_SPLIT_STREAM1];
    }

    early_ti.add("Signal Completion");
    if(pusch.signalRunCompletionEvent(phase2_stream, false))
    {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "PUSCH signalRunCompletionEvent returned error");
        return fail_early_uci(phase);
    }
    phase.completion_signaled = true;
    return EarlyUciStep::Pending;
}

/**
 * Record PUSCH completion when early UCI will not.
 *
 * With early HARQ, the PUSCH task launches FULL_SLOT_PROC and leaves the
 * completion event to deliver_early_uci(). A PUCCH or sub-slot timeout
 * returns Failed before that call, so the event is never recorded, the
 * PUSCH waiter stays STARTED, and AGGR3 exits at the 10 ms channel timeout.
 * Launch the same copy and signal, without the early-UCI callback.
 * A copy already queued by deliver_early_uci() is not launched again.
 *
 * @param[in,out] phase copy_queued skips a second copy. completion_signaled is set only after the record succeeds.
 * @param[in] pdctx Supplies the phase-2 stream
 * @param[in,out] pusch Runs the copy and signals completion
 * @param[in] slot Slot number used to pick the phase-2 stream
 * @return true when run_completion was already recorded, or this call records it
 * @return false when setup/run is not clean, the copy fails, or cuEventRecord fails
 */
[[nodiscard]] bool signal_pusch_after_early_uci_failure(EarlyUciPhase& phase, PhyDriverCtx* pdctx, PhyPuschAggr& pusch, int slot)
{
    if(phase.completion_signaled)
    {
        return true;
    }
    if(pusch.getSetupStatus() != CH_SETUP_DONE_NO_ERROR || pusch.getRunStatus() != CH_RUN_DONE_NO_ERROR)
    {
        return false;
    }
    if(!phase.copy_queued)
    {
        if(pusch.run(cuphyPuschRunPhase_t::PUSCH_RUN_FULL_SLOT_COPY))
        {
            NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "PUSCH run phase PUSCH_RUN_FULL_SLOT_COPY returned error after early UCI failure");
            return false;
        }
        phase.copy_queued = true;
    }

    cudaStream_t* streams = pdctx->getUlOrderStreamsPusch();
    cudaStream_t phase2_stream;
    if(pdctx->splitUlCudaStreamsEnabled())
    {
        phase2_stream = ((slot % 10 == 3) || (slot % 10 == 4)) ? streams[PHASE2_SPLIT_STREAM1] : streams[PHASE2_SPLIT_STREAM2];
    }
    else
    {
        phase2_stream = streams[PHASE2_SPLIT_STREAM1];
    }
    if(pusch.signalRunCompletionEvent(phase2_stream, false))
    {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "PUSCH signalRunCompletionEvent returned error after early UCI failure");
        return false;
    }
    phase.completion_signaled = true;
    return true;
}

/**
 * Wait for the PUSCH sub-slot event, then deliver early UCI.
 *
 * The first call starts the 5 ms clock. When the event is complete, any
 * deliver_early_uci() result other than Failed latches Done, including a
 * missing UL callback. A timeout latches Failed. setWorkCancelFlag() runs
 * only when setup and run are both done with no error.
 *
 * @param[in,out] phase Sub-slot clock and the latched terminal
 * @param[in] slot_map Supplies the slot-map id for the timeout log
 * @param[in] pdctx Passed through to deliver_early_uci()
 * @param[in,out] pusch Sub-slot event, and the cancel flag on timeout
 * @param[in,out] early_ti Receives the UCI wait and End Task checkpoints
 * @param[in] slot_ind Passed through to deliver_early_uci()
 * @param[in] sfn SFN logged when the pre-HARQ wait kernel times out
 * @param[in] slot Slot number passed through to deliver_early_uci()
 * @param[in] now Time of this pass
 * @return EarlyUciStep::Pending while the sub-slot event is incomplete and
 *         the wait is inside 5 ms
 * @return EarlyUciStep::Done after deliver_early_uci() returns anything
 *         other than Failed
 * @return EarlyUciStep::Failed when delivery fails or the wait exceeds 5 ms
 * @return The latched Done or Failed when phase.terminal is no longer Pending
 */
[[nodiscard]] EarlyUciStep finish_subslot(
    EarlyUciPhase& phase,
    SlotMapUl& slot_map,
    PhyDriverCtx* pdctx,
    PhyPuschAggr& pusch,
    TaskInstrumentation& early_ti,
    const slot_command_api::slot_indication& slot_ind,
    int sfn,
    int slot,
    t_ns now)
{
    if(phase.terminal != EarlyUciStep::Pending)
    {
        return phase.terminal;
    }
    if(!phase.subslot_clock)
    {
        early_ti.add("UCI Det Completion WAIT");
        phase.subslot_start = now;
        phase.subslot_clock = true;
    }

    const bool complete = (pusch.waitEventNonBlocking(pusch.getPuschStatParams()->subSlotCompletedEvent) == 1);
    if(complete)
    {
        if(pusch.getPreEarlyHarqWaitKernelStatus() == PUSCH_RX_WAIT_KERNEL_STATUS_TIMEOUT)
        {
#ifdef ENABLE_FAPI_STORE_REPLAY
            NVLOGE_FMT(TAG, AERIAL_CUPHY_API_EVENT,
                       "SFN {}.{} Slot Map {} PUSCH Pre Early Harq Wait kernel timeout! "
                       "setup_status={} run_status={} pre_wait_status={} post_wait_status={}",
                       sfn, slot, slot_map.getId(),
                       pusch.getSetupStatus(), pusch.getRunStatus(),
                       +pusch.getPreEarlyHarqWaitKernelStatus(),
                       +pusch.getPostEarlyHarqWaitKernelStatus());
#else
            NVLOGE_FMT(TAG, AERIAL_CUPHY_API_EVENT, "SFN {}.{} Slot Map {} PUSCH Pre Early Harq Wait kernel timeout!", sfn, slot, slot_map.getId());
#endif
        }
        const EarlyUciStep delivered = deliver_early_uci(phase, slot_map, pdctx, pusch, early_ti, slot_ind, slot);
        if(delivered == EarlyUciStep::Failed)
        {
            return EarlyUciStep::Failed;
        }
        early_ti.add("End Task");
        phase.terminal = EarlyUciStep::Done;
        return EarlyUciStep::Done;
    }

    if(now - phase.subslot_start > k_early_uci_wait)
    {
        if(pusch.getSetupStatus() == CH_SETUP_DONE_NO_ERROR && pusch.getRunStatus() == CH_RUN_DONE_NO_ERROR)
        {
            pusch.setWorkCancelFlag();
        }
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "ERROR: AGGR 3 Early UCI IND task waiting for UCI Detected event more than {} ns for Slot Map {}, attempting PUSCH pipeline termination only if no PUSCH setup or run errors",
               k_early_uci_wait.count(), slot_map.getId());
        return fail_early_uci(phase);
    }
    return EarlyUciStep::Pending;
}

} // namespace

static bool flush_aborted_srs(SlotMapUl& slot_map, TaskInstrumentation& ti,
                              bool submitters_done, bool gpu_completed)
{
    ti.add("Callback SRS (abort flush)");
    slot_map.timings.start_t_ul_srs_cb[0] = Time::nowNs();
    if(!submitters_done || !slot_map.aggr_srs->flushAborted(gpu_completed))
    {
        // Do not recycle nvIPC or the slot's GPU state while a late copy may still run.
        ENTER_L1_RECOVERY_CAUSE(TAG, "UL_SRS_ABORT_NOT_DRAINED Map {} submitters_done={}",
                                slot_map.getId(), submitters_done);
        return false;
    }
    slot_map.timings.end_t_ul_srs_cb[0] = Time::nowNs();
    return true;
}

int task_work_function_ul_aggr_3(Worker* worker, void* param, int first_cell, int num_cells,int num_ul_tasks)
{
    auto ctx = makeInstrumentationContextUL(param, worker);
    TaskInstrumentation ti(ctx, "UL Task UL AGGR 3", 34);
    ti.add("Start Task");


    int                                                                          task_num = 3, ret_task = 0;
    SlotMapUl*                                                                     slot_map = (SlotMapUl*)param;
    PhyDriverCtx*                                                                pdctx    = StaticConversion<PhyDriverCtx>(slot_map->getPhyDriverHandler()).get();
    // Total UL task count is published on the slot map (setTasksTs) before tasks
    // are pushed; read it here rather than relying on the init() argument.
    num_ul_tasks = slot_map->getNumTasks();
    PhyPuschAggr * pusch = nullptr;
    PhyPucchAggr * pucch = nullptr;
    PhyPrachAggr * prach = nullptr;
    PhyUlBfwAggr * ulbfw = nullptr;
    PhySrsAggr * srs = nullptr;
    bool pusch_early_exit = false;

    pusch = slot_map->aggr_pusch;
    pucch = slot_map->aggr_pucch;
    prach = slot_map->aggr_prach;
    ulbfw = slot_map->aggr_ulbfw;
    srs = slot_map->aggr_srs;
    const bool en_orderKernel_tb = pdctx->enableOKTb();
    // The order-kernel testbench does not schedule a dedicated SRS task.
    const bool owns_srs = srs != nullptr && (en_orderKernel_tb || pdctx->get_ru_type_for_srs_proc() == SINGLE_SECT_MODE);
    bool const ulpia_slot = (pusch != nullptr && pusch->isUlpiaSplit());
    // ULPI-A order-kernel completion is handled in this task, like legacy PUSCH, rather
    // than by blocking the CPU in the ULPI-A channel task. Declared here, ahead of the goto
    // cleanup paths below, so no jump crosses its initialisation.
    bool ulpia_order_pending = ulpia_slot;
    PhyPuschAggr* const pusch_st1 = ulpia_slot ? nullptr : pusch;
    bool isSrsOnly = ((srs != nullptr) && (pusch==nullptr) && (pucch==nullptr) && (prach==nullptr));

    ULInputBuffer * ulbuf_st1 = nullptr;
    ULInputBuffer * ulbuf_st2 = nullptr;

    PhyWaiter pusch_waiter(pusch);
    PhyWaiter pucch_waiter(pucch);
    PhyWaiter prach_waiter(prach);
    PhyWaiter srs_waiter(srs);

    NVLOGD_FMT(TAG,"{}:Slot ID {} pusch {} pucch {} prach {} srs {}",__func__,slot_map->getId(),(void*)pusch,(void*)pucch,(void*)prach,(void*)srs);

    // Decided in run_early_uci_pass() once PUSCH has queued this slot's sub-slot work.
    EarlyHarq early_harq = (pusch == nullptr) ? EarlyHarq::Absent : EarlyHarq::Unknown;
    bool early_uci_task_complete = (early_harq == EarlyHarq::Absent);
    // Done on this stack. The loop copies it into early_uci_task_complete and adds Wait EarlyUCITaskEnd.
    // Failed sets it only after signal_pusch_after_early_uci_failure() records run_completion.
    bool early_uci_done = false;
    bool gpu_early_harq_timeout = false;
    bool srs_callback_pending = false;
    bool srs_callback_done = false;
    bool srs_no_event = false;
    bool still_waiting;
    uint8_t isWaitFullSlotComplete=0;

    t_ns timeout_thresh_t(10*NS_X_MS); //10ms wait on the UL cuPHY pipelines
    t_ns order_wait_thresh_t(2*NS_X_MS); //1ms wait on the order kernel
    t_ns start_t;
    int                                                                          printed  = 0;
    t_ms                                                                         thresholdms_t(1);
    int                                                                          sfn = 0, slot = 0, ret = 0;
    int num_ulc_tasks = slot_map->getNumUlcTasks();
    int num_ul_tasks_to_wait{};
    int srs_task_offset = 0;

    OrderEntity* oentity = nullptr;
    if(pusch||pucch||prach||(srs && pdctx->get_ru_type_for_srs_proc() == SINGLE_SECT_MODE)) {
        oentity = slot_map->aggr_order_entity;
    }
    OrderWaiter order_waiter(oentity);

    std::array<uint32_t,UL_MAX_CELLS_PER_SLOT> cell_idx_list={};
    std::array<uint8_t,UL_MAX_CELLS_PER_SLOT> cell_timeout_list={};
    std::array<bool,UL_MAX_CELLS_PER_SLOT> srs_order_cell_timeout_list = {false};
    std::array<uint32_t,UL_MAX_CELLS_PER_SLOT> cell_error_list={};
    uint32_t cell_error_count=0;

    int cell_count=0;
    int num_non_ulc_tasks_to_ignore = 0;
    struct slot_command_api::ul_slot_callbacks ul_cb;

    /*
     * Wait completion of Task 2 before starting with Task 3
     */
    const slot_command_api::slot_indication slot_ind = slot_map->getSlot3GPP();
    sfn = slot_ind.sfn_;
    slot = slot_ind.slot_;
    const t_ns phase_open_at(slot_ind.t0_
        + UL_TASK3_EARLY_UCI_IND_OFFSET_FROM_T0_NS
        - TIME_THRESHOLD_NS_TASK_ACCEPT);
    EarlyUciPhase early_phase{};
    std::optional<TaskInstrumentation> early_ti;
    auto run_early_uci_pass = [&](t_ns now) {
        if(early_harq == EarlyHarq::Unknown)
        {
            const bool channels_ended = slot_map->ulChannelEndReached(num_ul_tasks_to_wait);
            early_harq = early_harq_state(*slot_map, *pusch, channels_ended);
            if(early_harq == EarlyHarq::Absent)
            {
                early_uci_task_complete = true;
                begin_early_uci_trace(early_ti, ctx);
                close_early_uci_trace(early_ti);
            }
        }
        if(early_harq == EarlyHarq::Present && !early_uci_task_complete)
        {
            const bool phase_open = slot_ind.t0_valid_ && (now >= phase_open_at);
            if(phase_open && !early_ti.has_value() && early_phase.terminal == EarlyUciStep::Pending)
            {
                begin_early_uci_trace(early_ti, ctx);
            }
            if(early_ti.has_value() && early_phase.terminal == EarlyUciStep::Pending)
            {
                EarlyUciStep step = poll_pucch_run(early_phase, *slot_map, pucch, pucch_waiter, *early_ti, now);
                if(step == EarlyUciStep::Subslot)
                {
                    step = finish_subslot(early_phase, *slot_map, pdctx, *pusch, *early_ti, slot_ind, sfn, slot, now);
                }
                if(step == EarlyUciStep::Failed)
                {
                    // A failed record leaves the previous slot's run_completion in place.
                    // Do not open the PUSCH gate on that stale event.
                    if(signal_pusch_after_early_uci_failure(early_phase, pdctx, *pusch, slot))
                    {
                        early_uci_done = true;
                    }
                }
                if(step == EarlyUciStep::Done)
                {
                    early_uci_done = true;
                }
                if(step == EarlyUciStep::Done || step == EarlyUciStep::Failed)
                {
                    early_ti.reset();
                }
            }
        }
    };
    bool log_once = false;
    bool ulpia_channel_end_logged = false;
    bool pusch_reorder_kernel_timeout_state = false;
    bool pusch_terminating_state = false;
    std::optional<CuphyCuptiScopedExternalId> cuphy_cupti_scoped_external_id;
    if (pdctx->cuptiTracingEnabled()) {
        cuphy_cupti_scoped_external_id.emplace(slot_ind.t0_);
    }

    uint32_t cpu;
    ret = getcpu(&cpu, nullptr);
    if(ret != 0)
    {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "getcpu failed for {}", __FUNCTION__);
        ret_task=-1;
        goto cleanup;
    }
    NVLOGD_FMT(TAG,"UL Task 3 started on CPU {} for Map {}, SFN slot ({},{})", cpu, slot_map->getId(), sfn, slot);
    std::fill(cell_timeout_list.begin(),cell_timeout_list.end(),ORDER_KERNEL_EXIT_PRB);

    //Only run after ULC tasks have completed
    ti.add("ULC Tasks Complete Wait");
    ret = slot_map->waitULCTasksComplete(num_ulc_tasks);
    if(ret != 0)
    {
        NVLOGW_FMT(TAG,"task_work_function_ul_aggr_3 timeout waiting for ULC Tasks, Slot Map {}",slot_map->getId());
        if(!en_orderKernel_tb && pusch != nullptr)
        {
            begin_early_uci_trace(early_ti, ctx);
            NVLOGW_FMT(TAG,"task_work_function_ul_aggr_3 early UCI not delivered: ULC Tasks timeout, Slot Map {}",slot_map->getId());
            close_early_uci_trace(early_ti);
        }
        ret_task=-1;
        goto cleanup;//Note: we still need to release slot map
    }

    //Check abort condition
    ti.add("Check Task Abort");
    if(slot_map->tasksAborted())
    {
        NVLOGW_FMT(TAG,"task_work_function_ul_aggr_3 Task aborted for Slot Map {}",slot_map->getId());
        if(!en_orderKernel_tb && pusch != nullptr)
        {
            begin_early_uci_trace(early_ti, ctx);
            NVLOGW_FMT(TAG,"task_work_function_ul_aggr_3 early UCI not delivered: tasks aborted, Slot Map {}",slot_map->getId());
            close_early_uci_trace(early_ti);
        }
        ret_task=-1;
        goto cleanup;//Note: we still need to release slot map
    }

    // An ULPI-A slot cannot make progress without its reserved OrderEntity. The
    // producer normally guarantees this before enqueueing the task list, but keep
    // completion safe if that invariant is ever broken.
    if(ulpia_order_pending && oentity == nullptr)
    {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                   "ULPI-A OrderEntity is null for Slot Map {}", slot_map->getId());
        slot_map->abortTasks();
        ret_task=-1;
        goto cleanup;
    }

    if(pdctx->cpuCommEnabled())
    {
        order_waiter.setState(WAIT_STATE_COMPLETED);
    }

    if (ulpia_slot &&
        pucch == nullptr &&
        prach == nullptr &&
        (srs == nullptr || pdctx->get_ru_type_for_srs_proc() != SINGLE_SECT_MODE))
    {
        // No regular/combined Orderkernel1 is scheduled. Separate SRS and ULPI-A use
        // Orderkernel2 and Orderkernel3, neither of which writes start_cuphy_cpu_h.
        // SINGLE_SECT_MODE still schedules the combined Orderkernel1 and waits here.
        order_waiter.setState(WAIT_STATE_COMPLETED);
    }

    if(pdctx->get_ru_type_for_srs_proc() != SINGLE_SECT_MODE)
    {
        srs_task_offset = (srs?1:0);
    }

    if(pdctx->cpuCommEnabled())
    {
        num_non_ulc_tasks_to_ignore = 3 + srs_task_offset;
    }
    else
    {
        num_non_ulc_tasks_to_ignore = 2 + srs_task_offset;
    }

    if(ulbfw)
    {
        num_non_ulc_tasks_to_ignore += 1;
    }

    if (ulpia_slot)
    {
        // Orderkernel3 does not addChannelEndTask. 5687 has not counted it in ignore yet.
        num_non_ulc_tasks_to_ignore += 1;
    }

    num_ul_tasks_to_wait = num_ul_tasks - num_non_ulc_tasks_to_ignore - num_ulc_tasks;

    if(srs && pdctx->get_ru_type_for_srs_proc() != SINGLE_SECT_MODE)
    {
        if(!isSrsOnly)
        {
            num_ul_tasks_to_wait -= 1;
        }
    }



    if(pdctx->gpuCommEnabledViaCpu())
    {
        order_wait_thresh_t = t_ns(6*NS_X_MS);
    }

    if(!en_orderKernel_tb)
    {
        /*Channel-end still gates cuEventSynchronize on the full-slot completion events.
          Early HARQ polls subSlotCompletedEvent, which the PUSCH task records before
          addChannelEndTask, so those polls run during this wait.*/
        ti.add("Wait Channel End Task");
        const int channel_end_ret = (!early_uci_task_complete && pusch != nullptr)
            ? slot_map->waitChannelEndTask(num_ul_tasks_to_wait, [&]() {
                  run_early_uci_pass(Time::nowNs());
              })
            : slot_map->waitChannelEndTask(num_ul_tasks_to_wait);
        if(channel_end_ret < 0) {
            NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "waitChannelEndTask returned error for Slot Map {} num_ul_tasks={} num_ulc_tasks={} num_ul_tasks_to_wait={}",slot_map->getId(),num_ul_tasks,num_ulc_tasks,num_ul_tasks_to_wait);
            ret_task=-1;
            goto cleanup;
        }
    }

    ti.add("Wait Loop");
    start_t = Time::nowNs();
    slot_map->timings.start_t_ul_pusch_compl[0] = Time::nowNs();
    slot_map->timings.start_t_ul_pucch_compl[0] = Time::nowNs();
    slot_map->timings.start_t_ul_prach_compl[0] = Time::nowNs();
    slot_map->timings.start_t_ul_srs_compl[0] = Time::nowNs();
    do {
        const t_ns now = Time::nowNs();
        wait_action wa;

#ifdef ENABLE_FAPI_STORE_REPLAY
        if(slot_map->tasksAborted())
        {
            NVLOGW_FMT(TAG, "{} Task aborted while waiting for PHY channels, Slot Map {}", __func__, slot_map->getId());
            if(early_ti.has_value())
            {
                if(!early_phase.pucch_done)
                {
                    NVLOGW_FMT(TAG, "{} early UCI aborted while waiting for PUCCH run completion, Slot Map {}",
                            __func__, slot_map->getId());
                }
                else
                {
                    NVLOGW_FMT(TAG, "{} early UCI aborted while waiting for UCI detected event, Slot Map {}",
                            __func__, slot_map->getId());
                }
                close_early_uci_trace(early_ti);
            }
            ret_task=-1;
            goto cleanup;
        }
#endif

        if(!(pdctx->cpuCommEnabled()) && (pusch||pucch||prach))
        {
            //ORDER Wait Processing
            wa = order_waiter.checkAction(false);
            bool ok_timeout = false;
            if(wa == WAIT_ACTION_COMPLETED) {

                ti.add("Wait Order");
                
                // Add Order Kernel timing measurement
                int64_t duration = now.count() - slot_ind.t0_;
                pdctx->order_kernel_timing_tracker.addValue(duration, sfn, slot);

                ti.add("Order Metrics");
                // One bulk read of this task's exit conditions, indexed by order ordinal, instead of a GDR
                // round trip per cell; the order kernel has exited, so the values are final.
                const OrderEntity::ExitConds order_exit_conds = [&] {
                    const auto [ord_first, ord_last] = task_order_ordinal_span(
                        slot_map, first_cell, std::min(first_cell + num_cells, slot_map->getNumCells()));
                    return oentity->readExitConditions(OrderEntity::ExitCondKind::Pusch, ord_first, ord_last - ord_first);
                }();
                for(int ii = first_cell; ii < first_cell + num_cells && ii < slot_map->getNumCells(); ii++)
                {
                    Cell* const cell_ptr = slot_map->aggr_cell_list[ii];
                    if(cell_ptr == nullptr)
                    {
                        continue;
                    }
                    ulbuf_st1 = slot_map->aggr_ulbuf_st1[ii];
                    cell_idx_list[cell_count++] = cell_ptr->getIdx();
                    const int ord = slot_map->getOrderOrdinal(ii);
                    const bool has_prach = ii < static_cast<int>(slot_map->num_prach_occa.size()) &&
                                           slot_map->num_prach_occa[ii] != 0;
                    if(ord < 0 || (ulbuf_st1 == nullptr && !has_prach))
                    {
                        NVLOGI_FMT(TAG, "No non-SRS order work for cell {}", cell_ptr->getPhyId());
                        continue;
                    }
                    const uint32_t order_exit_condition = order_exit_conds[static_cast<std::size_t>(ord)];
                    cell_ptr->updateMetric(CellMetric::kUlSlotsTotal, 1);
                    if(order_exit_condition!=ORDER_KERNEL_EXIT_PRB && cell_ptr->getPuschDynPrmIndex(slot) != -1)
                    {
                        // Mixed ULPI-A slots: Orderkernel1 carries only PUCCH/PRACH.
                        // Do not CRC-fail the ULPI-A PUSCH TB or cancel that pipeline.
                        if(!ulpia_slot)
                        {
                            cell_timeout_list[cell_ptr->getPuschDynPrmIndex(slot)]=order_exit_condition;
                            if(pusch_st1 && pusch_st1->getSetupStatus() == CH_SETUP_DONE_NO_ERROR && pusch_st1->getRunStatus() == CH_RUN_DONE_NO_ERROR)
                            {
                                pusch_terminating_state = true;
                                pusch_st1->setWorkCancelFlag();
                            }
                        }
                        // On a mixed ULPI-A slot this waiter is PUCCH/PRACH only, so a timeout
                        // here does not terminate the ULPI-A PUSCH pipeline.
                        const char* pusch_term_msg = ulpia_slot
                            ? "Not attempting PUSCH pipeline termination; PUSCH is ordered by the ULPI-A kernel"
                            : (pusch_terminating_state
                                ? "Attempting PUSCH pipeline termination"
                                : "Not attempting PUSCH pipeline termination due to PUSCH cuPHY setup and/or channel error");
                        NVLOGE_FMT(TAG, AERIAL_CUPHY_API_EVENT, "SFN {}.{} Slot Map {} Order kernel timeout error (exit condition {}) for cell index {} Dyn index {}! {}",
                            sfn, slot, slot_map->getId(), order_exit_condition, ii, cell_ptr->getPuschDynPrmIndex(slot),
                            pusch_term_msg);
                        ok_timeout = true;
                        cell_error_list[cell_error_count++]=cell_ptr->getIdx();
                    }
                    if(pdctx->ru_health_check_enabled())
                    {
                        if(cell_ptr->isHealthy() &&
                           ((order_exit_condition == ORDER_KERNEL_EXIT_TIMEOUT_RX_PKT) ||
                            (order_exit_condition == ORDER_KERNEL_EXIT_TIMEOUT_NO_PKT)))
                        {
                            cell_ptr->num_consecutive_ok_timeout++;
                            uint32_t ok_timeout = cell_ptr->num_consecutive_ok_timeout.load();
                            if(ok_timeout >= pdctx->getAggr_obj_non_avail_th()/2)
                            {
                                NVLOGE_FMT(TAG,AERIAL_CUPHY_API_EVENT,"SFN {}.{} Slot Map {} cell index {} Dyn index {} setting as unhealthy!",sfn,slot,slot_map->getId(),ii,cell_ptr->getPuschDynPrmIndex(slot));
                                cell_ptr->setUnhealthy();
                            }
                        }
                        else
                        {
                            cell_ptr->num_consecutive_ok_timeout = 0;
                            if(cell_ptr->isHealthy() == false)
                            {
                                if(ulbuf_st1 && cell_ptr->getPuschDynPrmIndex(slot) != -1 && !ulpia_slot)
                                {
                                    // If cell was marked as unhealthty, order kernel did not wait for UL traffic on this cell and exited early with ORDER_KERNEL_EXIT_PRB to avoid
                                    // impacing other cells. However, we need to mark the tbCrc for this cell as CRC_FAIL. Hence set the error condition for this cell in cell_timeout_list.
                                    // Skipped on ULPI-A slots: this waiter is PUCCH/PRACH only and must not CRC-fail PUSCH.
                                    cell_timeout_list[cell_ptr->getPuschDynPrmIndex(slot)]=ORDER_KERNEL_EXIT_TIMEOUT_RX_PKT;
                                    NVLOGI_FMT(TAG, "SFN {}.{} Slot Map {} cell index {} Dyn index {} add to cell_timeout error_code={}",
                                        sfn,slot,slot_map->getId(),ii,cell_ptr->getPuschDynPrmIndex(slot), +ORDER_KERNEL_EXIT_TIMEOUT_RX_PKT);
                                    if(ok_timeout == false)
                                        cell_error_list[cell_error_count++]=cell_ptr->getIdx();
                                }
                                uint32_t unhealthy_slots = cell_ptr->num_consecutive_unhealthy_slots.load();
                                if(unhealthy_slots >= pdctx->get_max_ru_unhealthy_slots())
                                {
                                    NVLOGE_FMT(TAG,AERIAL_CUPHY_API_EVENT,"SFN {}.{} Slot Map {} cell index {} Dyn index {} setting as healthy!",sfn,slot,slot_map->getId(),ii,cell_ptr->getPuschDynPrmIndex(slot));
                                    cell_ptr->setHealthy();
                                    cell_ptr->num_consecutive_unhealthy_slots = 0;
                                }
                            }
                        }
                    }
                }
            }
        }

        if(!en_orderKernel_tb)
        {
            run_early_uci_pass(now);

            if((!early_uci_task_complete) || (!isWaitFullSlotComplete)) 
            {
                //Early UCI Task Wait Processing
                if(!early_uci_task_complete){
                    early_uci_task_complete = early_uci_done;
                    if(early_uci_task_complete){
                        ti.add("Wait EarlyUCITaskEnd");
                    }
                }
                
                if(early_uci_task_complete){  
                    // check waitCompletedFullSlotEvent only if the PUSCH early-HARQ processing is enabled and early-HARQ bits are present
                    if((slot_map->getIsEarlyHarqPresent()==1) && pusch_st1){
                        if(!isWaitFullSlotComplete){
                            isWaitFullSlotComplete=pusch_st1->waitEventNonBlocking(pusch_st1->getPuschStatParams()->waitCompletedFullSlotEvent);
                        }
                        
                        // waitCompletedFullSlotEvent event can assure the full-slot wait kernel is done and the corresponding status is for the current slot (not the stale status from the previous slot). 
                        if(isWaitFullSlotComplete){
                            if(pusch_st1->getPostEarlyHarqWaitKernelStatus()==PUSCH_RX_WAIT_KERNEL_STATUS_TIMEOUT) {
                                //Set force CRC error flag to true
#ifdef ENABLE_FAPI_STORE_REPLAY
                                NVLOGE_FMT(TAG,AERIAL_CUPHY_API_EVENT,
                                           "SFN {}.{} Slot Map {} PUSCH Post Early Harq Wait kernel timeout! "
                                           "setup_status={} run_status={} pre_wait_status={} post_wait_status={}",
                                           sfn,slot,slot_map->getId(),
                                           pusch->getSetupStatus(), pusch->getRunStatus(),
                                           +pusch->getPreEarlyHarqWaitKernelStatus(),
                                           +pusch->getPostEarlyHarqWaitKernelStatus());
#else
                                NVLOGE_FMT(TAG,AERIAL_CUPHY_API_EVENT,"SFN {}.{} Slot Map {} PUSCH Post Early Harq Wait kernel timeout!",sfn,slot,slot_map->getId());
#endif
                                gpu_early_harq_timeout = true;
                            } else {
                                gpu_early_harq_timeout = false;
                            }
                        }
                    }
                    else{
                        gpu_early_harq_timeout = false;
                    }
                }
            }

            // ULPI-A PUSCH order completion. This is a peer of the legacy order-waiter
            // block above: mixed slots use the legacy kernel for PUCCH/PRACH and this
            // kernel for PUSCH. ULPI-A-only slots skip Orderkernel1.
            // It runs before the PUSCH waiter so cell_timeout_list is populated before
            // pusch->validate()/callback() consume it -- that is what marks a timed-out ULPI-A
            // cell's TB CRC_FAIL. The kernel is guaranteed finished once PUSCH completes, since
            // PUSCH waits on the ULPI-A completion event on the GPU, and the entity is not
            // released until this task ends, so its exit conditions are safe to read here.
            //
            // Deliberately not mirrored from the legacy block: setWorkCancelFlag(), which cancels
            // the whole PUSCH pipeline and would turn one late cell into a slot-wide CRC failure,
            // and RU-health tracking, which is keyed on isHealthy() rather than isHealthyUlpia().
            if(ulpia_order_pending)
            {
                if(slot_map->ulpiaUl1ChannelEnd() && !oentity->getOrderLaunchedStatusUlpia())
                {
                    // The kernel was never launched: the channel task took its drop path and has
                    // already reported the slot to L2A. PUSCH was never set up either, so its
                    // start event will never fire -- stop waiting for both.
                    ulpia_order_pending = false;
                    pusch_waiter.setState(WAIT_STATE_COMPLETED);
                }
                else if(oentity->checkOrderUlpiaCPU() == 1)
                {
                    ulpia_order_pending = false;
                    ti.add("Wait ULPI-A Order");
                    // One bulk read of this task's ULPI-A exit conditions instead of a GDR round trip per cell.
                    const OrderEntity::ExitConds ulpia_exit_conds = [&] {
                        const auto [ord_first, ord_last] = task_order_ordinal_span(
                            slot_map, first_cell, std::min(first_cell + num_cells, slot_map->getNumCells()));
                        return oentity->readExitConditions(OrderEntity::ExitCondKind::Ulpia, ord_first, ord_last - ord_first);
                    }();
                    for(int ii = first_cell; ii < first_cell + num_cells && ii < slot_map->getNumCells(); ii++)
                    {
                        Cell* const cell_ptr = slot_map->aggr_cell_list[ii];
                        const int ord = slot_map->getOrderOrdinal(ii);
                        const bool has_ulpia_buffer = ii < static_cast<int>(slot_map->aggr_ulbuf_tx_ulpia.size()) &&
                                                      slot_map->aggr_ulbuf_tx_ulpia[ii] != nullptr;
                        if(cell_ptr == nullptr || ord < 0 || !cell_ptr->isUlpiaEnabled() || !has_ulpia_buffer)
                        {
                            continue;
                        }
                        const uint32_t ec  = ulpia_exit_conds[static_cast<std::size_t>(ord)];
                        const int      dyn = cell_ptr->getPuschDynPrmIndex(slot);
                        if(ec != ORDER_KERNEL_EXIT_PRB && dyn != -1)
                        {
                            cell_timeout_list[dyn] = ec;
                            uint32_t rx_early   = 0;
                            uint32_t rx_on_time = 0;
                            uint32_t rx_late    = 0;
                            uint32_t rx_total   = 0;
                            oentity->getOrderUlpiaRxStats(ord, rx_early, rx_on_time, rx_late, rx_total);
                            NVLOGE_FMT(TAG, AERIAL_CUPHY_API_EVENT,
                                       "SFN {}.{} Slot Map {} ULPI-A order kernel timeout error (exit condition {}) "
                                       "for cell index {} Dyn index {}! rx total={} on_time={} early={} late={}",
                                       sfn, slot, slot_map->getId(), ec, ii, dyn,
                                       rx_total, rx_on_time, rx_early, rx_late);
                            cell_error_list[cell_error_count++] = cell_ptr->getIdx();
                        }
                        // ST10 gives the PUSCH measurements and ST9 the post-EQ noise, which cuPHY does
                        // not produce on a ULPI-A cell. Each fills its own part; with ST10 on, a cell
                        // without this slot's ST10 records (not launched) gets the defaults.
                        if((cell_ptr->isUlpiaSt9DecodeEnabled() || cell_ptr->isUlpiaSt10DecodeEnabled()) &&
                           slot_map->aggr_pusch != nullptr)
                        {
                            slot_map->aggr_pusch->fillUlpiaMeasurements(*cell_ptr, oentity->getOrderUlpiaSt10Meas(ord),
                                                                         oentity->getUlpiaNoiseVarGrpH());
                        }
                    }
                }
            }

            //PUSCH Wait Processing - (only check completion if early UCI task is complete)
            bool run_pusch_waiter = true;
            if (ulpia_slot)
            {
                if (!slot_map->ulpiaUl1ChannelEnd() || ulpia_order_pending)
                {
                    run_pusch_waiter = false;
                }
                else
                {
                    if (!ulpia_channel_end_logged)
                    {
                        ti.add("Wait UL1-ULPI Channel End");
                        ulpia_channel_end_logged = true;
                    }
                    if (slot_map->tasksAborted())
                    {
                        pusch_waiter.setState(WAIT_STATE_COMPLETED);
                        run_pusch_waiter = false;
                    }
                }
            }
            if (run_pusch_waiter &&
                (pusch_waiter.getState() != WAIT_STATE_STARTED ||
                 (pusch_waiter.getState() == WAIT_STATE_STARTED && early_uci_task_complete)))
            {
                wa = pusch_waiter.checkAction();
                switch(wa) {
                    case WAIT_ACTION_STARTED:
                        ti.add("Started PUSCH");
                        break;
                    case WAIT_ACTION_COMPLETED:
                        slot_map->timings.end_t_ul_pusch_compl[0] = Time::nowNs();

                        ti.add("Validate PUSCH");
                        if(pusch->validate(cell_timeout_list, gpu_early_harq_timeout, slot_map->aggr_cell_list,
                                           slot_map->aggr_ulbuf_pcap_capture, slot_map->aggr_ulbuf_pcap_capture_ts) != 0)
                        {
                            NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "PUSCH validation failed for Slot Map {}", slot_map->getId());
                            ret_task = -1;
                        }

                        ti.add("Callback PUSCH");
                        slot_map->timings.start_t_ul_pusch_cb[0] = Time::nowNs();
                        pusch->callback(cell_timeout_list,gpu_early_harq_timeout);
                        slot_map->timings.end_t_ul_pusch_cb[0] = Time::nowNs();

                        ti.add("Done PUSCH");
                        break;
                }
            }

            //PUCCH Wait Processing
            wa = pucch_waiter.checkAction();
            switch(wa) {
                case WAIT_ACTION_STARTED:
                    ti.add("Started PUCCH");
                    break;
                case WAIT_ACTION_COMPLETED:
                    slot_map->timings.end_t_ul_pucch_compl[0] = Time::nowNs();

                    ti.add("Validate PUCCH");
                    pucch->validate();

                    ti.add("Callback PUCCH");
                    slot_map->timings.start_t_ul_pucch_cb[0] = Time::nowNs();
                    pucch->callback();
                    slot_map->timings.end_t_ul_pucch_cb[0] = Time::nowNs();

                    ti.add("Done PUCCH");
                    break;
            }

            //PRACH Wait Processing
            wa = prach_waiter.checkAction();
            switch(wa) {
                case WAIT_ACTION_STARTED:
                    ti.add("Started PRACH");
                    break;
                case WAIT_ACTION_COMPLETED:
                    slot_map->timings.end_t_ul_prach_compl[0] = Time::nowNs();

                    ti.add("Validate PRACH");
                    prach->validate();

                    ti.add("Callback PRACH");
                    slot_map->timings.start_t_ul_prach_cb[0] = Time::nowNs();
                    prach->callback();
                    slot_map->timings.end_t_ul_prach_cb[0] = Time::nowNs();

                    ti.add("Done PRACH");
                    break;
            }

            if(owns_srs && !srs_no_event && srs_waiter.stillWaiting())
            {
                switch(srs->submission())
                {
                    case PhySrsAggr::Submission::Pending:
                        break;
                    case PhySrsAggr::Submission::NoEvent:
                        // Stop polling for a nonexistent event without marking GPU work complete.
                        srs_no_event = true;
                        break;
                    case PhySrsAggr::Submission::Recorded:
                        wa = srs_waiter.checkAction();
                        if(wa == WAIT_ACTION_STARTED)
                        {
                            ti.add("Started SRS");
                        }
                        if(wa == WAIT_ACTION_COMPLETED)
                        {
                            // Failed SRS setup/run is flushed at slot end, without
                            // cutting short the PUSCH, PUCCH or PRACH waiters.
                            srs_callback_pending = srs->outputReady();
                        }
                        break;
                }
            }

            if(srs_callback_pending && !srs_callback_done && srs != nullptr &&
               !order_waiter.stillWaiting())
            {
                slot_map->timings.end_t_ul_srs_compl[0] = Time::nowNs();
                // SINGLE_SECT shares the Pusch exit word with PUSCH/PRACH, so do not treat
                // non-EXIT_PRB as an SRS timeout (that would null healthy SRS on UL packet
                // loss, and spuriously time out SRS-only cells whose exit stays IDLE).
                // cpuComm also leaves that word on the IDLE/START/EXIT state machine, so
                // only the launch-time unhealthy skip snapshot drives SRS timeout here.
                if(oentity != nullptr && pdctx->get_ru_type_for_srs_proc() == SINGLE_SECT_MODE)
                {
                    const slot_command_api::srs_params* srs_pparms = srs->getDynParams();
                    for(int ii = first_cell; ii < first_cell + num_cells && ii < slot_map->getNumCells(); ii++)
                    {
                        Cell* const cell_ptr = slot_map->aggr_cell_list[ii];
                        ULInputBuffer* const ulbuf_st2 =
                            (ii < static_cast<int>(slot_map->aggr_ulbuf_st2.size())) ? slot_map->aggr_ulbuf_st2[ii] : nullptr;
                        const int ord = slot_map->getOrderOrdinal(ii);
                        if(cell_ptr == nullptr || ulbuf_st2 == nullptr || ord < 0)
                        {
                            continue;
                        }
                        int srs_dyn = -1;
                        if(srs_pparms != nullptr)
                        {
                            const auto& phy_cells = srs_pparms->phy_cell_index_list;
                            const auto it = std::find(phy_cells.begin(), phy_cells.end(),
                                                      static_cast<int32_t>(cell_ptr->getPhyId()));
                            if(it != phy_cells.end())
                            {
                                const auto dyn_i = static_cast<std::size_t>(it - phy_cells.begin());
                                if(dyn_i < std::size(srs_pparms->cell_dyn_info))
                                {
                                    srs_dyn = static_cast<int>(srs_pparms->cell_dyn_info[dyn_i].cellPrmDynIdx);
                                }
                            }
                        }
                        if(srs_dyn < 0)
                        {
                            continue;
                        }
                        if(oentity->srsLaunchedUnhealthy(ord))
                        {
                            srs_order_cell_timeout_list[srs_dyn] = true;
                        }
                    }
                }

                ti.add("Validate SRS");
                srs->validate();

                ti.add("Callback SRS");
                slot_map->timings.start_t_ul_srs_cb[0] = Time::nowNs();
                srs->callback(srs_order_cell_timeout_list);
                slot_map->timings.end_t_ul_srs_cb[0] = Time::nowNs();

                ti.add("Done SRS");
                srs_callback_done = true;
                srs_callback_pending = false;
            }

            ////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
            ///////// PUSCH UL capture debug to capture on CRC error
            ////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
            if(pdctx->get_ul_pcap_capture_enable())
            {
                CuphyOAM *oam = CuphyOAM::getInstance();
                auto pcap_capture_cell_bitmask = oam->ul_pcap_arm_cell_bitmask.load();
                auto pcap_flush_cell_bitmask = oam->ul_pcap_flush_cell_bitmask.load();
                // If the cell is in the flush bitmask, also capture the PCAP for the cell
                uint64_t capture_cells = pcap_flush_cell_bitmask & pcap_capture_cell_bitmask;
                for (std::size_t src = 0; src < slot_map->aggr_cell_list.size(); ++src)
                {
                    Cell* const cell = slot_map->aggr_cell_list[src];
                    if(cell == nullptr)
                    {
                        continue;
                    }
                    const uint32_t configured_idx = static_cast<uint32_t>(cell->getIdx());
                    const uint64_t cell_mask = 1ULL << configured_idx;
                    if((capture_cells & cell_mask) == 0 ||
                       src >= slot_map->aggr_ulbuf_pcap_capture.size() ||
                       src >= slot_map->aggr_ulbuf_pcap_capture_ts.size())
                    {
                        continue;
                    }
                    ULInputBuffer* const data_buf = slot_map->aggr_ulbuf_pcap_capture[src];
                    ULInputBuffer* const ts_buf = slot_map->aggr_ulbuf_pcap_capture_ts[src];
                    if(data_buf == nullptr || ts_buf == nullptr ||
                       !ul_pcap_sync_device_to_host(data_buf, ts_buf))
                    {
                        continue;
                    }
                    auto& capture_info = pdctx->ul_pcap_capture_context_info.ul_pcap_capture_info[pdctx->ul_pcap_capture_context_info.ul_pcap_capture_write_idx];
                    capture_info.mtu = pdctx->get_ul_pcap_capture_mtu();
                    capture_info.buffer_pointer = static_cast<uint8_t*>(data_buf->getBufH());
                    capture_info.buffer_pointer_ts = static_cast<uint8_t*>(ts_buf->getBufH());
                    capture_info.cell_id = configured_idx;
                    capture_info.sfn = sfn;
                    capture_info.slot = slot;
                    pdctx->ul_pcap_capture_context_info.ul_pcap_capture_write_idx = (pdctx->ul_pcap_capture_context_info.ul_pcap_capture_write_idx + 1) % UL_MAX_CELLS_PER_SLOT;
                    // A cell absent from this slot map is deliberately left armed.
                    oam->ul_pcap_flush_cell_bitmask.fetch_and(~cell_mask, std::memory_order_release);
                    oam->ul_pcap_arm_cell_bitmask.fetch_and(~cell_mask, std::memory_order_release);
                    NVLOGC_FMT(TAG, "SFN {}.{} Cell {} Trigger Pcap flush", sfn, slot, configured_idx);
                }
            }
        }

        if(!pusch && !pucch && !prach)
        {
            wa = order_waiter.checkAction(true);
        }

        /* NVLOGI_FMT(TAG, "Waiting states before, timer: {} state values:{} {}",
                   (Time::nowNs() - start_t).count(), order_waiter.getState(), order_waiter_srs.getState()); */

        //Determine if we need to keep running
        if(!en_orderKernel_tb)
        {
            still_waiting = (order_waiter.stillWaiting() || (!early_uci_task_complete) ||
                            pusch_waiter.stillWaiting() || pucch_waiter.stillWaiting() || prach_waiter.stillWaiting() ||
                            ulpia_order_pending);
            if(pdctx->get_ru_type_for_srs_proc() == SINGLE_SECT_MODE)
            {
                still_waiting = still_waiting || (!srs_no_event && srs_waiter.stillWaiting()) || srs_callback_pending;
            }
        }
        else
        {
            still_waiting = order_waiter.stillWaiting();
        }

        /* NVLOGI_FMT(TAG, "Waiting states after, timer: {} state values:{} {} {} {} {} {} {}",
                    (Time::nowNs() - start_t).count(),
                    order_waiter.getState(), order_waiter_srs.getState(),
                    pusch_waiter.getState(),pucch_waiter.getState(),prach_waiter.getState(),srs_waiter.getState(),ulbfw_waiter.getState()); */
        
        //Attempt pusch pipeline termination if order kernel is still waiting more than 2ms from the start of the task 3 
        //And if early work termination is enabled.
        if((order_waiter.stillWaiting())&&(now - start_t > order_wait_thresh_t) && pusch_st1)
        {
            bool terminate_pusch = false;
            if(pusch_st1->getSetupStatus() == CH_SETUP_DONE_NO_ERROR && pusch_st1->getRunStatus() == CH_RUN_DONE_NO_ERROR)
            {
                terminate_pusch = true;
                pusch_st1->setWorkCancelFlag();
            }

            // Print ERR log only when PUSCH timeout state changes or when terminating state changes
            if (pusch_reorder_kernel_timeout_state != true || pusch_terminating_state != terminate_pusch)
            {
                // Update PUSCH timeout state and terminating state
                pusch_reorder_kernel_timeout_state = true;
                pusch_terminating_state = terminate_pusch;
                NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "ERROR: SFN {}.{} AGGR 3 task waiting for order kernel for more than {} ns for Slot Map {}. {}",
                            sfn, slot, order_wait_thresh_t.count(), slot_map->getId(),
                            pusch_terminating_state ? "Attempting PUSCH pipeline termination" : "Not attempting PUSCH pipeline termination due to PUSCH cuPHY setup and/or channel error");
            }
        }
        else
        {
            // Reset PUSCH timeout state when waiting for order kernel is done
            if (pusch_reorder_kernel_timeout_state == true)
            {
                pusch_reorder_kernel_timeout_state = false;
                NVLOGC_FMT(TAG, "SFN {}.{} AGGR 3 task PUSCH order kernel timeout waiting finished", sfn, slot);
            }
        }

//In flux..
#if 0
        if ((!pusch_early_exit) && pusch_waiter.stillWaiting() && (Time::nowNs() - start_t > timeout_thresh_t/4)) {
#if 1
            NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "ERROR: AGGR 3 task waiting for PUSCH for more than {} ns for Slot Map {}; will set early exit flag",
                        timeout_thresh_t.count()/4, slot_map->getId());
            pusch->setWorkCancelFlag();
#else
            NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "ERROR: AGGR 3 task waiting for PUSCH for more than {} ns for Slot Map {} but won't do anything",
                        timeout_thresh_t.count()/4, slot_map->getId()); // used to check if we crash
#endif

/*
Example output log (last entry for 100K slots):
- default code (no delay)
  15:45:15.680486 WRN 47581 0 [MAC.FAPI] Cell 19 | DL 1469.14 Mbps 1400 Slots | UL  196.70 Mbps  400 Slots | Prmb  700 | HARQ 9600 | SR    0 | CSI1 2400 | CSI2 2400 | SRS    0 | ERR    0 | INV    0 | Slots 98000
  15:45:16.680015 WRN 47581 0 [MAC.FAPI] Finished running 100000 slots test. slot_counter=100000 restart_interval=0


- Without early exit and with delay in cfo kernel:
  15:28:01.440486 WRN 44427 0 [MAC.FAPI] Cell 19 | DL 1469.14 Mbps 1400 Slots | UL  121.20 Mbps  323 Slots | Prmb  418 | HARQ 7716 | SR    0 | CSI1 1938 | CSI2 1938 | SRS    0 | ERR  156 | INV 1218 | Slots 98000
  15:28:02.440017 WRN 44427 0 [MAC.FAPI] Finished running 100000 slots test. slot_counter=100000 restart_interval=0

- With early exit and with delay in cfo kernel
  15:37:04.160483 WRN 45637 0 [MAC.FAPI] Cell 19 | DL 1469.14 Mbps 1400 Slots | UL  108.21 Mbps  400 Slots | Prmb  700 | HARQ 9600 | SR    0 | CSI1 2400 | CSI2 2400 | SRS    0 | ERR    0 | INV 3600 | Slots 98000
  15:37:05.160015 WRN 45637 0 [MAC.FAPI] Finished running 100000 slots test. slot_counter=100000 restart_interval=0
*/
            pusch_early_exit = true;
        }
#endif

        if(still_waiting && (now - start_t > timeout_thresh_t)) {
            if(!log_once) {
                    NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "ERROR: AGGR 3 task waiting for PHY Channels more than {} ns for Slot Map {}, state values: {} {} {} {} {} {}",
                        timeout_thresh_t.count(),
                        slot_map->getId(),
                        +order_waiter.getState(),
                        early_uci_task_complete,
                        +pusch_waiter.getState(), +pucch_waiter.getState(), +prach_waiter.getState(), +srs_waiter.getState());
                log_once = true;
            }
            /* Do not exit the while(still_waiting) loop. Need to keep spinning here to avoid freeing the slot map and other resources within the slot map while L1 is in recovery.
            If this while loop does not exit before the L1 recovery ends, then L1_Recovery will trigger a EXIT_L1
            If while loop exits during the L1 recovery, then the GPU process would have completed and the slotmap is correctly freed.*/
            ENTER_L1_RECOVERY_CAUSE(TAG, "UL_AGGR3_CHANNEL_WAIT_TIMEOUT SFN {}.{} Map {} timeout_ns={} order={} early_uci_done={} pusch={} pucch={} prach={} srs={}",
                                    static_cast<unsigned>(slot_map->getSlot3GPP().sfn_), static_cast<unsigned>(slot_map->getSlot3GPP().slot_), slot_map->getId(), timeout_thresh_t.count(),
                                    +order_waiter.getState(), early_uci_task_complete,
                                    +pusch_waiter.getState(), +pucch_waiter.getState(), +prach_waiter.getState(), +srs_waiter.getState());
        }
        //std::this_thread::sleep_for(std::chrono::microseconds(20); //FIXME could consider adding a delay here to avoid doing back to back event queries for large durations (e.g., even 1ms)
    } while(still_waiting);

    cleanup:
    if(owns_srs && !srs_callback_done &&
       (ret_task == -1 || (!en_orderKernel_tb && srs->submission() == PhySrsAggr::Submission::Pending)))
    {
        slot_map->abortTasks();
    }
    if(early_ti.has_value())
    {
        early_ti.reset();
    }

    slot_map->addSlotEndTask();
    if(cell_error_count>0)
    {
        if(pdctx->getUlCb(ul_cb))
        {
            NVLOGI_FMT(TAG, "Calling ul_tx_error_fn {}\n",__LINE__);
            ul_cb.ul_tx_error_fn(ul_cb.ul_tx_error_fn_context, slot_ind,SCF_FAPI_UL_TTI_REQUEST,SCF_ERROR_CODE_L1_MISSING_UL_IQ,cell_error_list,cell_error_count,true);
        }
    }


    //Make sure that all UL tasks have run to completion here and release the slot map if SRS is not present or FX RU
    if(!srs || owns_srs)
    {
        ti.add("Wait Slot End Task");
        const bool submitters_done = slot_map->waitSlotEndTask(num_ul_tasks) == 0;
        if(!submitters_done)
        {
            NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "waitSlotEnd returned error Map {} target={}",
                       slot_map->getId(), num_ul_tasks);
            if(pdctx->getUlCb(ul_cb))
            {
                NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Calling ul_tx_error_fn {}\n",__LINE__);
                ul_cb.ul_tx_error_fn(ul_cb.ul_tx_error_fn_context, slot_ind,SCF_FAPI_ERROR_INDICATION,SCF_ERROR_CODE_L1_UL_CPU_TASK_ERROR,cell_idx_list,cell_count,false);
            }
        }

        if(owns_srs && !srs_callback_done &&
           !flush_aborted_srs(*slot_map, ti,
                              submitters_done || en_orderKernel_tb || srs->submission() != PhySrsAggr::Submission::Pending,
                              !srs_waiter.stillWaiting()))
        {
            return -1;
        }

        ti.add("Slot Map Release");
        PUSH_RANGE_PHYDRV("UL CLEAN", 1);
        if(ret_task==-1)
            slot_map->release(num_cells,false);
        else
            slot_map->release(num_cells,true);
        POP_RANGE_PHYDRV
    }

    ti.add("End Task");

    return 0;
}

int task_work_function_ul_aggr_3_srs(Worker* worker, void* param, int first_cell, int num_cells,int num_ul_tasks)
{
    auto ctx = makeInstrumentationContextUL(param, worker);
    TaskInstrumentation ti(ctx, "UL Task UL AGGR 3 SRS", 10);
    ti.add("Start Task");

    SlotMapUl* slot_map = (SlotMapUl*)param;
    PhyDriverCtx* pdctx = StaticConversion<PhyDriverCtx>(slot_map->getPhyDriverHandler()).get();
    // Total UL task count is published on the slot map (setTasksTs) before tasks
    // are pushed; read it here rather than relying on the init() argument.
    num_ul_tasks = slot_map->getNumTasks();
    PhySrsAggr* srs = slot_map->aggr_srs;
    OrderEntity* oentity = nullptr;
    int ret_task = 0;
    bool log_once = false;
    bool srs_callback_pending = false;
    bool srs_callback_done = false;
    struct slot_command_api::ul_slot_callbacks ul_cb;

    t_ns timeout_thresh_t(10*NS_X_MS); //10ms wait on the UL cuPHY pipelines
    t_ns start_t;
    int sfn = 0, slot = 0, ret = 0;
    int num_ulc_tasks = slot_map->getNumUlcTasks();

    if(srs) {
        oentity = slot_map->aggr_order_entity;
    }
    OrderWaiter order_waiter_srs(oentity);
    PhyWaiter srs_waiter(srs);

    std::array<uint32_t,UL_MAX_CELLS_PER_SLOT> cell_idx_list={};
    std::array<bool,UL_MAX_CELLS_PER_SLOT> srs_order_cell_timeout_list = {false};
    int cell_count=0;

    sfn = slot_map->getSlot3GPP().sfn_;
    slot = slot_map->getSlot3GPP().slot_;

    std::optional<CuphyCuptiScopedExternalId> cuphy_cupti_scoped_external_id;
    if (pdctx->cuptiTracingEnabled()) {
        cuphy_cupti_scoped_external_id.emplace(slot_map->getSlot3GPP().t0_);
    }

    uint32_t cpu;
    ret = getcpu(&cpu, nullptr);
    if(ret != 0) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "getcpu failed for {}", __FUNCTION__);
        ret_task=-1;
        goto cleanup;
    }

    //Only run after ULC tasks have completed
    ti.add("ULC Tasks Complete Wait");
    ret = slot_map->waitULCTasksComplete(num_ulc_tasks);
    if(ret != 0) {
        NVLOGW_FMT(TAG,"task_work_function_ul_aggr_3_srs timeout waiting for ULC Tasks, Slot Map {}",slot_map->getId());
        ret_task=-1;
        goto cleanup;
    }

    //Check abort condition
    ti.add("Check Task Abort");
    if(slot_map->tasksAborted()) {
        NVLOGW_FMT(TAG,"task_work_function_ul_aggr_3_srs Task aborted for Slot Map {}",slot_map->getId());
        ret_task=-1;
        goto cleanup;
    }

    if(pdctx->cpuCommEnabled()) {
        order_waiter_srs.setState(WAIT_STATE_COMPLETED);
    }

    ti.add("Wait Loop");
    start_t = Time::nowNs();
    slot_map->timings.start_t_ul_srs_compl[0] = Time::nowNs();
    bool still_waiting;
    
    do {
        wait_action wa;

        // SRS task 1 can abort on FH loss before launching/recording events.
        // Exit promptly so the slot map can be released by cleanup.
        if(slot_map->tasksAborted()) {
            NVLOGW_FMT(TAG,"task_work_function_ul_aggr_3_srs Task aborted while waiting for Slot Map {}",slot_map->getId());
            ret_task=-1;
            goto cleanup;
        }

        if(!(pdctx->cpuCommEnabled()) && srs) {
            wa = order_waiter_srs.checkAction(true);
            if(wa == WAIT_ACTION_COMPLETED) {
                ti.add("Wait SRS Order");

                // One bulk read of this task's SRS exit conditions instead of a GDR round trip per cell.
                const OrderEntity::ExitConds srs_exit_conds = [&] {
                    const auto [ord_first, ord_last] = task_order_ordinal_span(
                        slot_map, first_cell, std::min(first_cell + num_cells, slot_map->getNumCells()));
                    return oentity->readExitConditions(OrderEntity::ExitCondKind::Srs, ord_first, ord_last - ord_first);
                }();
                // Dyn indices from this slot's SRS params — Cell::getSrsDynPrmIndex() can change
                // if a later slot's setup runs before this AGGR3 collects Order results.
                const slot_command_api::srs_params* srs_pparms = srs ? srs->getDynParams() : nullptr;
                auto srs_dyn_idx_for_cell = [srs_pparms, sfn, slot](Cell* const cell_ptr) -> int {
                    if(cell_ptr == nullptr)
                    {
                        return -1;
                    }
                    if(srs_pparms != nullptr)
                    {
                        const auto& phy_cells = srs_pparms->phy_cell_index_list;
                        const auto it = std::find(phy_cells.begin(), phy_cells.end(),
                                                  static_cast<int32_t>(cell_ptr->getPhyId()));
                        if(it != phy_cells.end())
                        {
                            const auto dyn_i = static_cast<std::size_t>(it - phy_cells.begin());
                            if(dyn_i < std::size(srs_pparms->cell_dyn_info))
                            {
                                return static_cast<int>(srs_pparms->cell_dyn_info[dyn_i].cellPrmDynIdx);
                            }
                        }
                    }
                    NVLOGW_FMT(TAG, "SFN {}.{} SRS cell phy {} has no slot SRS dyn-params entry",
                               sfn, slot, cell_ptr->getPhyId());
                    return -1;
                };
                for(int ii = first_cell; ii < first_cell + num_cells && ii < slot_map->getNumCells(); ii++) {
                    Cell* const cell_ptr = slot_map->aggr_cell_list[ii];
                    if(cell_ptr == nullptr)
                        continue;
                    ULInputBuffer* const ulbuf_st2 = slot_map->aggr_ulbuf_st2[ii];
                    cell_idx_list[cell_count++] = cell_ptr->getIdx();
                    const int ord = slot_map->getOrderOrdinal(ii);
                    if(ord < 0 || ulbuf_st2 == nullptr)
                        continue;
                    const uint32_t order_srs_exit_condition = srs_exit_conds[static_cast<std::size_t>(ord)];
                    const int srs_dyn = srs_dyn_idx_for_cell(cell_ptr);
                    if(order_srs_exit_condition!=ORDER_KERNEL_EXIT_PRB) {
                        if(srs_dyn >= 0)
                        {
                            srs_order_cell_timeout_list[srs_dyn] = true;
                        }
                        NVLOGE_FMT(TAG,AERIAL_CUPHY_API_EVENT,"SFN {}.{} Slot Map {} SRS Order kernel timeout error (exit condition {}) for cell index {}! srs_cell_dyn_index {}",
                            sfn,slot,slot_map->getId(),order_srs_exit_condition,ii, srs_dyn);
                    }
                    else if((oentity != nullptr) && oentity->srsLaunchedUnhealthy(ord) && srs_dyn >= 0)
                    {
                        // EXIT_PRB from an unhealthy launch skip — force null SRS.IND even if
                        // health was restored before collection (independent of ru_health_check).
                        srs_order_cell_timeout_list[srs_dyn] = true;
                        NVLOGI_FMT(TAG, "SFN {}.{} Slot Map {} SRS cell index {} Dyn index {} add to srs_order_cell_timeout (launched_unhealthy exit_condition={})",
                            sfn, slot, slot_map->getId(), ii, srs_dyn, order_srs_exit_condition);
                    }
                    if(pdctx->ru_health_check_enabled())
                    {
                        if(cell_ptr->isHealthySrs() &&
                           ((order_srs_exit_condition == ORDER_KERNEL_EXIT_TIMEOUT_RX_PKT) ||
                            (order_srs_exit_condition == ORDER_KERNEL_EXIT_TIMEOUT_NO_PKT)))
                        {
                            cell_ptr->num_consecutive_ok_timeout_srs++;
                            uint32_t ok_timeout = cell_ptr->num_consecutive_ok_timeout_srs.load();
                            if(ok_timeout >= pdctx->getAggr_obj_non_avail_th()/2)
                            {
                                NVLOGE_FMT(TAG,AERIAL_CUPHY_API_EVENT,"SFN {}.{} Slot Map {} SRS cell index {} Dyn index {} setting as unhealthy!",sfn,slot,slot_map->getId(),ii,srs_dyn);
                                cell_ptr->setUnhealthySrs();
                            }
                        }
                        else
                        {
                            cell_ptr->num_consecutive_ok_timeout_srs = 0;
                            if(cell_ptr->isHealthySrs() == false)
                            {
                                uint32_t unhealthy_slots = cell_ptr->num_consecutive_unhealthy_slots_srs.load();
                                if(unhealthy_slots >= pdctx->get_max_ru_unhealthy_slots())
                                {
                                    NVLOGE_FMT(TAG,AERIAL_CUPHY_API_EVENT,"SFN {}.{} Slot Map {} SRS cell index {} Dyn index {} setting as healthy!",sfn,slot,slot_map->getId(),ii,srs_dyn);
                                    cell_ptr->setHealthySrs();
                                    cell_ptr->num_consecutive_unhealthy_slots_srs = 0;
                                }
                            }
                        }
                    }                    
                }
            }
        }

        //SRS Wait Processing
        const auto submission = srs ? srs->submission() : PhySrsAggr::Submission::NoEvent;
        if(submission == PhySrsAggr::Submission::NoEvent)
        {
            goto cleanup;
        }
        wa = submission == PhySrsAggr::Submission::Recorded ? srs_waiter.checkAction() : WAIT_ACTION_NONE;
        switch(wa) {
            case WAIT_ACTION_STARTED:
                ti.add("Started SRS");
                break;
            case WAIT_ACTION_COMPLETED:
                // Defer callback until Order exit conditions (and unhealthy force-timeout
                // flags) are known — SRS GPU can finish before Order on some paths.
                srs_callback_pending = true;
                break;
        }

        if(srs_callback_pending && !srs_callback_done && !order_waiter_srs.stillWaiting()) {
            if(!srs->outputReady())
                goto cleanup;
            slot_map->timings.end_t_ul_srs_compl[0] = Time::nowNs();

            ti.add("Validate SRS");
            srs->validate();

            ti.add("Callback SRS");
            slot_map->timings.start_t_ul_srs_cb[0] = Time::nowNs();
            srs->callback(srs_order_cell_timeout_list);
            slot_map->timings.end_t_ul_srs_cb[0] = Time::nowNs();

            ti.add("Done SRS");
            srs_callback_done = true;
            srs_callback_pending = false;
        }

        still_waiting = (order_waiter_srs.stillWaiting() || srs_waiter.stillWaiting() || srs_callback_pending);

        if(still_waiting && (Time::nowNs() - start_t > timeout_thresh_t)) {
            if(!log_once) {
                NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "ERROR: AGGR 3 SRS task waiting for PHY Channels more than {} ns for Slot Map {}, state values: {} {}",
                           timeout_thresh_t.count(),
                           slot_map->getId(),
                           +order_waiter_srs.getState(),
                           +srs_waiter.getState());
                log_once = true;
            }
            ENTER_L1_RECOVERY_CAUSE(TAG, "UL_AGGR3_SRS_WAIT_TIMEOUT SFN {}.{} Map {} timeout_ns={} order_srs={} srs={}",
                                    static_cast<unsigned>(slot_map->getSlot3GPP().sfn_), static_cast<unsigned>(slot_map->getSlot3GPP().slot_), slot_map->getId(), timeout_thresh_t.count(),
                                    +order_waiter_srs.getState(), +srs_waiter.getState());
        }

        // Add 10us sleep if we need to keep waiting
        if(still_waiting) {
            std::this_thread::sleep_for(std::chrono::microseconds(10));
        }
    } while(still_waiting);

cleanup:
    if(srs != nullptr && !srs_callback_done &&
       (ret_task == -1 || srs->submission() == PhySrsAggr::Submission::Pending))
    {
        slot_map->abortTasks();
    }
    slot_map->addSlotEndTask();

    ti.add("Wait Slot End Task");
    const bool submitters_done = slot_map->waitSlotEndTask(num_ul_tasks) == 0;
    if(!submitters_done)
    {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "waitSlotEnd returned error");
        if(pdctx->getUlCb(ul_cb))
        {
            NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Calling ul_tx_error_fn {}\n",__LINE__);
            ul_cb.ul_tx_error_fn(ul_cb.ul_tx_error_fn_context, slot_map->getSlot3GPP(),SCF_FAPI_UL_TTI_REQUEST,SCF_ERROR_CODE_L1_UL_CPU_TASK_ERROR,cell_idx_list,cell_count, false);
        }
    }

    if(srs != nullptr && !srs_callback_done &&
       !flush_aborted_srs(*slot_map, ti, submitters_done || srs->submission() != PhySrsAggr::Submission::Pending,
                         srs_callback_pending))
        return -1;

    // A ULC timeout can skip SRS submission while the independently scheduled
    // Order kernel still launches. Check after the slot-end barrier.
    if(ret_task == 0 && srs != nullptr && srs->submission() == PhySrsAggr::Submission::NoEvent)
    {
        if(!submitters_done)
        {
            ENTER_L1_RECOVERY_CAUSE(TAG, "UL_AGGR3_SRS_SLOT_END_TIMEOUT Map {}", slot_map->getId());
            return -1;
        }
        const auto deadline = Time::nowNs() + timeout_thresh_t;
        while(order_waiter_srs.stillWaiting() && oentity->getOrderLaunchedStatusSrs())
        {
            if(order_waiter_srs.checkAction(true) == WAIT_ACTION_COMPLETED)
            {
                break;
            }
            if(Time::nowNs() >= deadline)
            {
                ENTER_L1_RECOVERY_CAUSE(TAG, "UL_AGGR3_SRS_ORDER_DRAIN_TIMEOUT Map {}", slot_map->getId());
                return -1;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(10));
        }
    }

    ti.add("Slot Map Release");
    PUSH_RANGE_PHYDRV("UL CLEAN", 1);
    if(ret_task==-1)
        slot_map->release(num_cells,false);
    else
        slot_map->release(num_cells,true);
    POP_RANGE_PHYDRV    

    ti.add("End Task");

    return ret_task;
}

int task_work_function_ul_aggr_3_ulbfw(Worker* worker, void* param, int first_cell, int num_cells, int num_ul_tasks)
{
    auto ctx = makeInstrumentationContextUL(param, worker);
    TaskInstrumentation ti(ctx, "UL Task UL AGGR 3 ULBFW",  13);
    ti.add("Start Task");
    int ret = 0;
    SlotMapUl* slot_map = (SlotMapUl*)param;
    PhyDriverCtx* pdctx = StaticConversion<PhyDriverCtx>(slot_map->getPhyDriverHandler()).get();
    PhyUlBfwAggr* ulbfw = slot_map->aggr_ulbfw;
    uint32_t cpu;
    t_ns start_t;
    bool log_once = false;
    bool still_waiting;
    t_ns timeout_thresh_t(2*NS_X_MS); //2ms wait on the ULBFW cuPHY pipeline
    PhyWaiter ulbfw_waiter(ulbfw);
    wait_action wa;

    ret = getcpu(&cpu, nullptr);
    if(ret != 0)
    {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "getcpu failed for {}", __FUNCTION__);
        goto cleanup;
    }

    if(ulbfw == nullptr) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "No ulbfw in SlotMap UL");
        goto cleanup;
    }

    NVLOGI_FMT(TAG, "UL Task 3 (ULBFW) started CPU {} for Map {}, SFN slot ({},{})", 
               cpu, slot_map->getId(), slot_map->getSlot3GPP().sfn_, slot_map->getSlot3GPP().slot_);

    ti.add("Wait ULBFW End Task");
    if(slot_map->waitUlBfwEndTask() < 0) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "ULBFW task timed out for Slot Map {}", slot_map->getId());
        goto cleanup;
    }

    ti.add("Wait Loop");
    start_t = Time::nowNs();
    slot_map->timings.start_t_ul_bfw_compl[0] = Time::nowNs();
    do {
        //ULBFW Wait Processing
        wa = ulbfw_waiter.checkAction();
        switch(wa) {
            case WAIT_ACTION_STARTED:
                ti.add("Started ULBFW");
                break;
            case WAIT_ACTION_COMPLETED:
                slot_map->timings.end_t_ul_bfw_compl[0] = Time::nowNs();

                ti.add("Validate ULBFW");
                ulbfw->validate();

                ti.add("Callback ULBFW");
                slot_map->timings.start_t_ul_bfw_cb[0] = Time::nowNs();
                ulbfw->callback();
                slot_map->timings.end_t_ul_bfw_cb[0] = Time::nowNs();
                ti.add("Done ULBFW");
                break;
        }
        still_waiting = ulbfw_waiter.stillWaiting();
        if(still_waiting && (Time::nowNs() - start_t > timeout_thresh_t)) {
            if(!log_once) {
                NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "ERROR: AGGR 3 ULBFW task waiting for PHY Channels more than {} ns for Slot Map {}, state values: {}",
                           timeout_thresh_t.count(),
                           slot_map->getId(),
                           +ulbfw_waiter.getState());
                log_once = true;
            }
            ENTER_L1_RECOVERY_CAUSE(TAG, "UL_AGGR3_ULBFW_WAIT_TIMEOUT SFN {}.{} Map {} timeout_ns={} ulbfw={}",
                                    static_cast<unsigned>(slot_map->getSlot3GPP().sfn_), static_cast<unsigned>(slot_map->getSlot3GPP().slot_), slot_map->getId(), timeout_thresh_t.count(), +ulbfw_waiter.getState());
        }

        if(still_waiting) {
            std::this_thread::sleep_for(std::chrono::microseconds(10));
        }
    }while(still_waiting);

cleanup:
    slot_map->addSlotEndTask();

    ti.add("End Task");

    return ret;
}
