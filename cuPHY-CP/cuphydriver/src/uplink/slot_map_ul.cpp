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

#define TAG (NVLOG_TAG_BASE_CUPHY_DRIVER + 24) // "DRV.MAP_UL"
#define TAG_VERBOSE (NVLOG_TAG_BASE_CUPHY_DRIVER + 41) // "DRV.MAP_UL_VERBOSE"
#define TAG_SYMBOL_TIMINGS (NVLOG_TAG_BASE_CUPHY_DRIVER + 36) // "DRV.SYMBOL_TIMINGS"
#define TAG_PACKET_TIMINGS (NVLOG_TAG_BASE_CUPHY_DRIVER + 37) // "DRV.PACKET_TIMINGS"
#define TAG_SYMBOL_TIMINGS_SRS (NVLOG_TAG_BASE_CUPHY_DRIVER + 45) // "DRV.SYMBOL_TIMINGS_SRS"
#define TAG_PACKET_TIMINGS_SRS (NVLOG_TAG_BASE_CUPHY_DRIVER + 46) // "DRV.PACKET_TIMINGS_SRS"

#include "slot_map_ul.hpp"
#include "context.hpp"
#include "nvlog_fmt.hpp"
#include <atomic>
#include <chrono>
#include <cstddef>
#include <mutex>

#define ENABLE_RX_TS_LOGGING

namespace {

/// True when NVLOGI_FMT(Tag, ...) would emit. Values computed only for a log line (CUDA event
/// queries in particular) are skipped when it is off.
template <int Tag>
bool nvlogInfoEnabled()
{
#ifdef NVIPC_FMTLOG_ENABLE
    constexpr int component_idx = nvlog_get_component_id(Tag);
    return fmtlog::INF >= g_nvlog_component_levels[component_idx];
#else
    return false;
#endif
}

} // namespace

SlotMapUl::SlotMapUl(phydriver_handle _pdh, uint64_t _id) :
    pdh(_pdh),
    id(_id)
{
    empty        = Time::zeroNs();
    PhyDriverCtx* pdctx = StaticConversion<PhyDriverCtx>(this->getPhyDriverHandler()).get();

    aggr_pusch = nullptr;
    aggr_pucch = nullptr;
    aggr_prach = nullptr;
    aggr_srs   = nullptr;
    aggr_ulbfw = nullptr;
    aggr_slot_params = nullptr;
    aggr_order_entity=nullptr;

    num_prach_occa.reserve(UL_MAX_CELLS_PER_SLOT);
    num_prach_occa.clear();
    aggr_cell_list.reserve(UL_MAX_CELLS_PER_SLOT);
    aggr_ulbuf_st1.reserve(UL_MAX_CELLS_PER_SLOT);
    aggr_ulbuf_st2.reserve(UL_MAX_CELLS_PER_SLOT);
    aggr_ulbuf_st3.reserve(UL_MAX_CELLS_PER_SLOT * PRACH_MAX_OCCASIONS);
    aggr_ulbuf_tx_ulpia.reserve(UL_MAX_CELLS_PER_SLOT);
    aggr_ulbuf_reeinv.reserve(UL_MAX_CELLS_PER_SLOT);
    aggr_ulbuf_pcap_capture.reserve(UL_MAX_CELLS_PER_SLOT);
    aggr_ulbuf_pcap_capture_ts.reserve(UL_MAX_CELLS_PER_SLOT);

    for(int i = 0; i < UL_MAX_CELLS_PER_SLOT; i++)
    {
        aggr_slot_info[i]=nullptr;
    }
    aggr_src_to_ord.fill(-1);

    cleanupTimes();
    task_current_number     = 0;
    atom_active             = false;
    run_order_done          = false;
    ulbfw_task_done         = false;
    ulpia_ul1_channel_end   = false;
    atom_num_cells          = 0;
    atom_ul_channel_end_threads=0;
    atom_ul_end_threads     = 0;
    atom_ulc_tasks_complete = 0;
    numUlcTasks_            = 0;
    slotRefTs_            = t_ns{};
    tasks_num=0;
    tasks_ts_exec={};
    tasks_ts_enq={};
    isEarlyHarqPresent=0;
    isEarlySchCbDecodePresent=0;
    isFrontLoadedDmrsPresent=0;
    atom_ul_cplane_info_for_uplane_rdy_count.store(0);

    mf.init(_pdh, std::string("SlotMapUl"), sizeof(SlotMapUl));
}

SlotMapUl::~SlotMapUl(){
    // delete ul_si;
    // delete dl_si;
};

int SlotMapUl::reserve()
{
    if(atom_active.load() == true)
        return -1;

    // An error path (timeout, abort, failed enqueue) can let a late signal land after
    // release(). Only such a map is tainted; normal flow does one relaxed load here.
    const t_ns::rep tainted_at_ns = atom_tainted_at_ns.load(std::memory_order_relaxed);
    if(tainted_at_ns != 0) [[unlikely]]
    {
        // Quarantine: a task late from that error may still signal this map. The pool
        // moves on to the next map.
        if(Time::nowNs().count() - tainted_at_ns < kTaintQuarantineNs)
        {
            return -1;
        }
        NVLOGW_FMT(TAG, "reserve: UL Map {} tainted by an error path (ulc={} slot_end={} task={}); counters cleared",
                   getId(), atom_ulc_tasks_complete.load(), atom_ul_end_threads.load(), task_current_number.load());
        // Every per-slot completion signal release() clears: a late one would satisfy this slot's wait.
        atom_ulc_tasks_complete     = 0;
        atom_ul_end_threads         = 0;
        atom_ul_channel_end_threads = 0;
        task_current_number         = 0;
        run_order_done              = false;
        ulbfw_task_done             = false;
        ulpia_ul1_channel_end       = false;
        atom_ul_cplane_info_for_uplane_rdy_count.store(0);
        atom_tainted_at_ns.store(0, std::memory_order_relaxed);
    }

    // Drop a summary published after the previous release(). An idle map can
    // otherwise keep that SFN/slot until the 1024-frame wrap.
    ul_order_prb_summary_.fill({});
    atom_active = true;
    return 0;
}

void SlotMapUl::releaseAfterCplaneBatches()
{
    markTainted();
    // Failed after aggrSetPhy: the caller returns those aggregators to their pools right
    // away, so a later release here could hand back aggregators another slot now holds.
    // Release now, as before; reserve() clears any late batch count (map is tainted).
    if(ownsPhyAggr())
    {
        release(UL_MAX_CELLS_PER_SLOT, false);
        return;
    }
    // Hand the map to its C-plane batches: the bias marks it abandoned on the slot-end
    // counter, which each batch increments as its last access to the map. Exactly one
    // operation brings it to fired + bias and releases; no batch touches the map after.
    const int before = std::atomic_fetch_add(&atom_ul_end_threads, kCplaneAbandonBias);
    if(before == cplane_batches_fired_)
    {
        release(UL_MAX_CELLS_PER_SLOT, false);
    }
}

void SlotMapUl::releaseAbandonedAfterLastBatch(const int count_after)
{
    if(count_after == kCplaneAbandonBias + cplane_batches_fired_)
    {
        release(UL_MAX_CELLS_PER_SLOT, false);
    }
}

int SlotMapUl::release(int num_cells, bool enable_task_run_times)
{
    PhyDriverCtx* pdctx = StaticConversion<PhyDriverCtx>(this->getPhyDriverHandler()).get();

    //////////////////////////////////////////////////////////////////
    //// Only last thread releases the slot map objects
    //////////////////////////////////////////////////////////////////
    int n_active = static_cast<int>(aggr_cell_list.size());
    int prev_cells = std::atomic_fetch_add(&(atom_num_cells), num_cells);
    if((n_active > 0) && (prev_cells + num_cells < n_active))
        return 0;

    // The ORDER timing queries below are skipped when their log line is off. This is the
    // runtime-error line those queries used to emit, on this same thread, once per release.
    if(aggr_order_entity != nullptr)
    {
        aggr_order_entity->logPendingCudaRuntimeError();
    }

    // Read once and shared by the timing log and the order entity cleanup: each GDR read is a
    // PCIe round trip on hosts where GDR is a BAR mapping.
    OrderEntity::RxCounts rx_counts{};

    bool isSrs = false;
    bool isNonSrsUl = false;
    bool isUlpia = false;
    bool ulBfwPrinted = false;

    if(n_active > 0)
    {
        if(aggr_order_entity != nullptr)
        {
            rx_counts = aggr_order_entity->readRxCounts(n_active);
        }

        if(enable_task_run_times)
        {
            // ULPI-A PUSCH is ordered by its own kernel, so it must not be counted as
            // non-SRS UL -- the non-SRS order events are never recorded on an ULPI slot.
            if((aggr_pusch != nullptr && !aggr_pusch->isUlpiaSplit()) || aggr_pucch != nullptr || aggr_prach != nullptr)
            {
                isNonSrsUl = true;
            }
            if(aggr_pusch != nullptr && aggr_pusch->isUlpiaSplit())
            {
                isUlpia = true;
            }
            if(aggr_srs)
                isSrs = true;

            printTimes(isNonSrsUl, isSrs, isUlpia, rx_counts);
            ulBfwPrinted = true;
            //printTimes();
        }

        if(aggr_pusch != nullptr)
        {
            aggr_pusch->clearUciFlags(false);
            aggr_pusch->cleanup();
            aggr_pusch->release();
        }
        aggr_pusch = nullptr;

        if(aggr_pucch != nullptr)
        {
            aggr_pucch->clearUciFlags();
            aggr_pucch->cleanup();
            aggr_pucch->release();
        }
        aggr_pucch = nullptr;

        if(aggr_prach != nullptr)
        {
            aggr_prach->cleanup();
            aggr_prach->release();
        }
        aggr_prach = nullptr;
        if(aggr_srs != nullptr)
        {
            aggr_srs->cleanup();
            aggr_srs->release();
        }
        aggr_srs = nullptr;

        if(aggr_order_entity != nullptr)
        {
            aggr_order_entity->cleanup(rx_counts);
            aggr_order_entity->release();
        }
        aggr_order_entity = nullptr;

        for(int idx = 0; idx < aggr_ulbuf_st1.size(); idx++)
        {
            if(aggr_ulbuf_st1[idx] != nullptr)
            {
                aggr_ulbuf_st1[idx]->release();
            }
        }
        aggr_ulbuf_st1.clear();

        for(auto* buf : aggr_ulbuf_tx_ulpia)
        {
            if(buf != nullptr)
            {
                buf->release();
            }
        }
        aggr_ulbuf_tx_ulpia.clear();

        for(auto* buf : aggr_ulbuf_reeinv)
        {
            if(buf != nullptr)
            {
                buf->release();
            }
        }
        aggr_ulbuf_reeinv.clear();

        for(int idx = 0; idx < aggr_ulbuf_st3.size(); idx++)
        {
            if(aggr_ulbuf_st3[idx] != nullptr)
            {
                aggr_ulbuf_st3[idx]->release();
            }
        }
        aggr_ulbuf_st3.clear();

        for(int idx = 0; idx < aggr_ulbuf_st2.size(); idx++)
        {
            if(aggr_ulbuf_st2[idx] != nullptr)
            {
                aggr_ulbuf_st2[idx]->release();
            }
        }
        aggr_ulbuf_st2.clear();


        for(int idx = 0; idx < aggr_ulbuf_pcap_capture.size(); idx++)
        {
            if(aggr_ulbuf_pcap_capture[idx] != nullptr)
            {
                aggr_ulbuf_pcap_capture[idx]->release();
            }
        }
        aggr_ulbuf_pcap_capture.clear();

        for(int idx = 0; idx < aggr_ulbuf_pcap_capture_ts.size(); idx++)
        {
            if(aggr_ulbuf_pcap_capture_ts[idx] != nullptr)
            {
                aggr_ulbuf_pcap_capture_ts[idx]->release();
            }
        }
        aggr_ulbuf_pcap_capture_ts.clear();


        num_prach_occa.clear();

        for(int idx = 0; idx < aggr_cell_list.size(); idx++)
        {
	    if(aggr_slot_params) {
		//in case aggr pusch object is not available, aggr_slot_params is null and slot map release is called
                aggr_cell_list[idx]->setPuschDynPrmIndex(aggr_slot_params->si->slot_, -1);
	    }
        }

        aggr_cell_list.clear();
        aggr_slot_params = nullptr;
    }

    if(aggr_ulbfw != nullptr){
        if(!ulBfwPrinted)
        {
            printTimes(isNonSrsUl, isSrs, isUlpia, rx_counts);
        }
        aggr_ulbfw->cleanup();
        aggr_ulbfw->release();
    }
    aggr_ulbfw = nullptr;

    task_current_number = 0; //1
    cleanupTimes();
    aggr_order_cell_count = 0;
    aggr_order_src_idx.fill(0);
    aggr_src_to_ord.fill(-1);
    atom_num_cells = 0;
    atom_active    = false;
    run_order_done = false;
    ulbfw_task_done = false;
    ulpia_ul1_channel_end = false;
    atom_ul_channel_end_threads=0;
    atom_ul_end_threads     = 0;
    atom_ulc_tasks_complete = 0;
    ul_order_prb_summary_.fill({});
    numUlcTasks_            = 0;
    cplane_batches_fired_   = 0;
    slotRefTs_            = t_ns{};
    isEarlyHarqPresent=0;
    isEarlySchCbDecodePresent=0;
    isFrontLoadedDmrsPresent=0;
    atom_ul_cplane_info_for_uplane_rdy_count.store(0);
    return 0;
}

void SlotMapUl::getCellMplaneIdxList(std::array<uint32_t,UL_MAX_CELLS_PER_SLOT>& cell_idx_list, int *pcellCount)
{
    for(auto &c : aggr_cell_list)
    {
        cell_idx_list[*pcellCount]=c->getMplaneId()-1;
        (*pcellCount)++;
    }
}

int SlotMapUl::aggrSetCells(Cell* c, slot_command_api::phy_slot_params * _phy_slot_params, ULInputBuffer * ulbuf_st1,
                            ULInputBuffer * ulbuf_st2,std::array<ULInputBuffer*, PRACH_MAX_OCCASIONS> ul_bufst3_v,
                            const uint32_t rach_occasion, ULInputBuffer * ulbuf_pcap, ULInputBuffer * ulbuf_pcap_ts,
                            ULInputBuffer * ulbuf_tx_ulpia, ULInputBuffer * ulbuf_reeinv)
{
    if(c == nullptr || (ulbuf_st1 == nullptr && ulbuf_st2 == nullptr && rach_occasion == 0))
        return EINVAL;

    if(static_cast<int>(aggr_cell_list.size()) >= UL_MAX_CELLS_PER_SLOT)
        return ENOMEM;

    aggr_ulbuf_st1.push_back(ulbuf_st1);
    aggr_ulbuf_st2.push_back(ulbuf_st2);
    aggr_ulbuf_tx_ulpia.push_back(ulbuf_tx_ulpia);
    aggr_ulbuf_reeinv.push_back(ulbuf_reeinv);
    aggr_ulbuf_pcap_capture.push_back(ulbuf_pcap);
    aggr_ulbuf_pcap_capture_ts.push_back(ulbuf_pcap_ts);

    num_prach_occa.push_back(rach_occasion);

    for(int i = 0; i < rach_occasion; i++)
    {
        aggr_ulbuf_st3.push_back(ul_bufst3_v[i]);
    }

    aggr_cell_list.push_back(c);
    // slot_params* curr_slot_params
    // aggr_slot_params.push_back(curr_slot_params);
    aggr_slot_info[aggr_cell_list.size() - 1] = _phy_slot_params->sym_prb_info.get();

    return 0;
}

int SlotMapUl::aggrSetOrderEntity(OrderEntity* oentity)
{
    aggr_order_entity=oentity;
    return 0;
}
OrderEntity* SlotMapUl::aggrGetOrderEntity()
{
    return aggr_order_entity;
}

int SlotMapUl::getOrderOrdinal(int src) const
{
    if(src < 0 || src >= static_cast<int>(UL_MAX_CELLS_PER_SLOT))
    {
        return -1;
    }
    return aggr_src_to_ord[static_cast<std::size_t>(src)];
}

int SlotMapUl::aggrSetPhy(PhyPuschAggr* pusch, PhyPucchAggr* pucch, PhyPrachAggr* prach, PhySrsAggr* srs ,PhyUlBfwAggr* ulbfw,slot_params_aggr * _aggr_slot_params)
{
    //For now let's use and order kernel per cell
    if((pusch == nullptr) && (pucch == nullptr) && (prach == nullptr) && (srs==nullptr) && (ulbfw==nullptr)) // || oentity == nullptr)
        return EINVAL;

    aggr_pusch = pusch;
    aggr_pucch = pucch;
    aggr_prach = prach;
    aggr_srs = srs;
    aggr_ulbfw = ulbfw;
    // aggr_oentity = nullptr; //oentity;
    aggr_slot_params = _aggr_slot_params;
    return 0;
}


int SlotMapUl::getNumCells()
{
    return static_cast<int>(aggr_cell_list.size());
}

phydriver_handle SlotMapUl::getPhyDriverHandler(void) const
{
    return pdh;
}

uint64_t SlotMapUl::getId() const
{
    return id;
}

int SlotMapUl::setTasksTs(int _tasks_num, const std::array<t_ns, TASK_MAX_PER_SLOT + 1> _tasks_ts_exec, t_ns _tasks_ts_enq)
{
    tasks_num           = _tasks_num;
    tasks_ts_exec       = _tasks_ts_exec;
    tasks_ts_enq        = _tasks_ts_enq;

    return 0;
}

t_ns& SlotMapUl::getTaskTsExec(int task_num)
{
    if(task_num < TASK_MAX_PER_SLOT + 1)
        return tasks_ts_exec[task_num];
    return empty;
}

t_ns& SlotMapUl::getTaskTsEnq()
{
    return tasks_ts_enq;
}

int SlotMapUl::checkCurrentTask(int task_number, int tot_cells)
{
    int current = task_current_number.load();
    if(current == -1)
        //This represents an abort
        return -1;
    if(current >= (tot_cells * (task_number-1)))
    {
        // NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "task {} current {} tot_cells {}", task_number, current, tot_cells);
        return 1;
    }

    return 0;
}

bool SlotMapUl::unlockNextTask(int task_number, int num_cells)
{
    bool ret      = true;
    // int  expected = task_number;
    // ret           = std::atomic_compare_exchange_strong(&task_current_number, &expected, task_number + 1);
    task_current_number.fetch_add(num_cells);
    // NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Task {} add {} cells tot is {}", task_number, num_cells, task_current_number.load());

    return ret;
}

bool SlotMapUl::unlockChannelTask()
{
    bool ret      = true;
    run_order_done.store(true);

    return ret;
}

int SlotMapUl::waitChannelStartTask()
{
    t_ns start_wait;

    start_wait = Time::nowNs();
    do{
        if(Time::getDifferenceNowToNs(start_wait).count() > (GENERIC_WAIT_THRESHOLD_NS * 2))
        {
            NVLOGI_FMT(TAG, "Wait for UL channel start for Map {} is taking more than {} ns", getId(), (GENERIC_WAIT_THRESHOLD_NS * 2));
            return -1;
        }

        // NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Wait end Map {} num_active_cells = {} atomvar = {} ",
        //                 getId(), num_active_cells, atom_dl_end_threads.load());

    } while(run_order_done.load() != true);

    return 0;
}

int SlotMapUl::addChannelEndTask() {
    std::atomic_fetch_add(&(atom_ul_channel_end_threads),1);
    return 0;
}

bool SlotMapUl::ulChannelEndReached(int num_channels) const noexcept {
    return atom_ul_channel_end_threads.load() == num_channels;
}

bool SlotMapUl::channelEndWaitExpired(t_ns& start_wait)
{
    if(Time::getDifferenceNowToNs(start_wait).count() > (GENERIC_WAIT_THRESHOLD_NS * 2))
    {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Wait UL channel threads for Map {} is taking more than {} ns", getId(), (GENERIC_WAIT_THRESHOLD_NS * 2));
        markTainted();
        return true;
    }
    return false;
}

int SlotMapUl::waitChannelEndTask(int num_channels) {
    return waitChannelEndTask(num_channels, []() {});
}

int SlotMapUl::addULCTasksComplete() {
    std::atomic_fetch_add(&(atom_ulc_tasks_complete),1);
    return 0;
}

int SlotMapUl::waitULCTasksComplete(int num_tasks) {
    t_ns start_wait;
    PhyDriverCtx* pdctx = StaticConversion<PhyDriverCtx>(getPhyDriverHandler()).get();

    start_wait = Time::nowNs();
    do{
        if(Time::getDifferenceNowToNs(start_wait).count() > (GENERIC_WAIT_THRESHOLD_NS * 2))
        {
            NVLOGW_FMT(TAG, "waitULCTasksComplete for Map {} is taking more than {} ns (target={} current={})",
                       getId(), (GENERIC_WAIT_THRESHOLD_NS * 2), num_tasks, atom_ulc_tasks_complete.load());
            markTainted();
            return -1;
        }
    } while(atom_ulc_tasks_complete != num_tasks);

    return 0;
}

int SlotMapUl::addSlotEndTask() {
    return std::atomic_fetch_add(&(atom_ul_end_threads),1) + 1;
}

int SlotMapUl::waitSlotEndTask(int num_tasks) {
    t_ns start_wait;
    PhyDriverCtx* pdctx = StaticConversion<PhyDriverCtx>(getPhyDriverHandler()).get();

    start_wait = Time::nowNs();
    do{
        if(Time::getDifferenceNowToNs(start_wait).count() > (GENERIC_WAIT_THRESHOLD_NS * 2))
        {
            NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Wait UL threads for Map {} is taking more than {} ns (target={} current={})",
                       getId(), (GENERIC_WAIT_THRESHOLD_NS * 2), num_tasks, atom_ul_end_threads.load());
            markTainted();
            return -1;
        }
    } while(atom_ul_end_threads != num_tasks);

    return 0;
}

void SlotMapUl::setUlpiaUl1ChannelEnd()
{
    ulpia_ul1_channel_end = true;
}

bool SlotMapUl::ulpiaUl1ChannelEnd() const noexcept
{
    return ulpia_ul1_channel_end;
}

int SlotMapUl::setUlBfwEndTask() {
    ulbfw_task_done=true;
    return 0;
}

int SlotMapUl::waitUlBfwEndTask() {
    t_ns start_wait;

    start_wait = Time::nowNs();
    do{
        if(Time::getDifferenceNowToNs(start_wait).count() > (GENERIC_WAIT_THRESHOLD_NS * 2))
        {
            NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "waitUlBfwEndTask for Map {} is taking more than {} ns", getId(), (GENERIC_WAIT_THRESHOLD_NS * 2));
            return -1;
        }
    } while(ulbfw_task_done != true);

    return 0;
}

void SlotMapUl::abortTasks()
{
    markTainted();
    task_current_number.store(-1);
}

bool SlotMapUl::tasksAborted()
{
    return task_current_number.load()==-1;
}

//void SlotMapUl::printTimes()
void SlotMapUl::printTimes(bool isNonSrsUl, bool isSrs, bool isUlpia, const OrderEntity::RxCounts& rx_counts)
{
    PhyDriverCtx* pdctx = StaticConversion<PhyDriverCtx>(this->getPhyDriverHandler()).get();
    Cell* cell_ptr = nullptr;
    OrderEntity* oentity = nullptr;
    int sfn = 0, slot = 0;

    if(aggr_slot_params) {
        sfn = aggr_slot_params->si->sfn_;
        slot = aggr_slot_params->si->slot_;
    }
    oentity = aggr_order_entity;
    
    // Static variables for frame-based warmup tracking
    static int32_t last_sfn{-1};
    static int32_t transition_count{0};
    static std::mutex warmup_mutex;
    
    static bool warmup_completed{false};
    uint32_t warmup_frame_count = pdctx->getUlWarmupFrameCount();
    bool in_warmup_period = false;
    
    // Only track warmup if warmup_frame_count > 0 and we haven't completed warmup yet
    if (warmup_frame_count > 0 && !warmup_completed) {
        // Use lock to ensure thread-safe frame transition detection
        std::lock_guard<std::mutex> lock(warmup_mutex);

        // Establish the last SFN on the first UL slot encountered
        if (last_sfn == -1) {
            last_sfn = sfn;
            in_warmup_period = true;

        } else {

            // Calculate wrapped SFN difference (handles 1024 wrap-around)
            int sfn_diff = ((sfn - last_sfn + 512) % 1024) - 512;
            if (sfn_diff > 0) {
                transition_count++;
                last_sfn = sfn;

                in_warmup_period = (transition_count < warmup_frame_count);
                warmup_completed = (transition_count >= warmup_frame_count);
            } else {
                in_warmup_period = true;
            }

        }
    }
    
    // Avoid calling the same getGPU*Time* function multiple times for the same object, as this results in many unnecessary CUDA event queries and other API calls under the hood.
    // When a single order kernel is used, call the appropriate getGPU*Time* function once instead of calling it once per cell.
    // Each getGPU*Time call is two CUDA driver calls; the values only feed the ORDER log lines below,
    // so skip them when neither of those lines is emitted. The cuEventElapsedTime warning is logged
    // only when these queries run. The pending runtime error is logged from release().
    const bool log_order = nvlogInfoEnabled<TAG>() || nvlogInfoEnabled<TAG_VERBOSE>();
    float gpu_order_idle = (oentity != nullptr && log_order && isNonSrsUl) ? oentity->getGPUIdleTime() : 0;
    float gpu_order_run = (oentity != nullptr && log_order && isNonSrsUl) ? oentity->getGPUOrderTime() : 0;
    float gpu_order_idle_srs = (oentity != nullptr && log_order && isSrs) ? oentity->getGPUIdleTimeSrs() : 0;
    float gpu_order_run_srs = (oentity != nullptr && log_order && isSrs) ? oentity->getGPUOrderTimeSrs() : 0;
    float gpu_order_run_ulpia = (oentity != nullptr && log_order && isUlpia) ? oentity->getGPUOrderTimeUlpia() : 0;
    for(int i = 0; i < getNumCells(); i++)
    {
        cell_ptr = aggr_cell_list[i];
        const int ord = getOrderOrdinal(i);
        NVLOGI_FMT(TAG_VERBOSE, "[PHYDRV] SFN {}.{} UL Communication Tasks Cell {} Map {} times ===> "
            "[C-plane] {{ START: {} END: {} DURATION: {} us }} \n",
            sfn, slot, cell_ptr->getPhyId(), getId(),
            timings.start_t_ul_cplane[i].count(), timings.end_t_ul_cplane[i].count(), Time::NsToUs(timings.end_t_ul_cplane[i] - timings.start_t_ul_cplane[i]).count()
        );

        if(oentity != nullptr && ord >= 0)
        {
            const nv::PuschCellCounters& counts = rx_counts.pusch[static_cast<std::size_t>(ord)];
            const nv::SrsCellCounters& counts_srs = rx_counts.srs[static_cast<std::size_t>(ord)];
            auto early=0,ontime=0,late=0;
            if(!(pdctx->cpuCommEnabled())||(pdctx->cpuCommEnabled()&&pdctx->getUlRxPktTracingLevel()>=1))
            {
                early = counts.early;
                ontime = counts.on_time;
                late = counts.late;
            }
            uint32_t earlySRS=0,ontimeSRS=0,lateSRS=0;
            if(isSrs){
                earlySRS = counts_srs.early;
                ontimeSRS = counts_srs.on_time;
                lateSRS = counts_srs.late;
                cell_ptr->update_peer_rx_metrics(counts_srs.rx_packets[0], counts_srs.rx_bytes[0]);
            }
            uint32_t earlyUlpia    = 0;
            uint32_t ontimeUlpia   = 0;
            uint32_t lateUlpia     = 0;
            uint32_t totalUlpia    = 0;
            uint32_t nextSlotUlpia = 0;
            uint32_t droppedUlpia  = 0;
            ulpia_cplane_rx_counts cplaneRxUlpia{};
            if(isUlpia){
                oentity->getOrderUlpiaRxStats(ord, earlyUlpia, ontimeUlpia, lateUlpia, totalUlpia);
                oentity->getOrderUlpiaSlotAlign(ord, nextSlotUlpia, droppedUlpia);
                cplaneRxUlpia = oentity->getOrderUlpiaCplaneRx(ord);
            }

            if(ord == 0) {
                NVLOGI_FMT(TAG, "[PHYDRV] SFN {}.{} ORDER {:x} Cell {} Map {} times ===> "
                "[CPU CUDA time] {{ START: {} END: {} DURATION: {} us }} "
                "[CPU RX U-plane] {{ START: {} END: {} DURATION: {} us }} "
                "[CPU Free U-plane] {{ START: {} END: {} DURATION: {} us }} "
                "[CPU Order Run] {{ START: {} END: {} DURATION: {} us}} "
                "[GPU Order Idle] {{ DURATION: {:.2f} us }} "
                "[GPU Order Run] {{ DURATION: {:.2f} us Exit Condition {} }} "
                "[GPU Order Idle SRS] {{ DURATION: {:.2f} us }} "
                "[GPU Order Run SRS] {{ DURATION: {:.2f} us Exit Condition {} }} "
                "[GPU Order Run ULPI] {{ DURATION: {:.2f} us Exit Condition {} }} "
                "[RX Packet Times] {{ EARLY: {} ONTIME: {} LATE: {} }} "
                "[SRS RX Packet Times] {{ EARLY: {} ONTIME: {} LATE: {} }}"
                "[ULPI RX Packet Times] {{ EARLY: {} ONTIME: {} LATE: {} TOTAL: {} }} "
                "[RX Packet Dropped Count] {{ {} }} "
                "[SRS RX Packet Dropped Count] {{ {} }} "
                "[ULPI RX Packet Dropped Count] {{ {} NEXT_SLOT: {} }} "
                "[ULPI RX C-plane] {{ ST9: {} ST10: {} ST9_PRBS: {} ST10_UES: {} }} "
                "\n",
                sfn, slot, oentity->getId(), cell_ptr->getPhyId(), getId(),
                timings.start_t_ul_order_cuda.count(), timings.end_t_ul_order_cuda.count(), Time::NsToUs(timings.end_t_ul_order_cuda - timings.start_t_ul_order_cuda).count(),
                timings.start_t_ul_rx_pkts[i].count(), timings.end_t_ul_rx_pkts[i].count(), Time::NsToUs(timings.end_t_ul_rx_pkts[i] - timings.start_t_ul_rx_pkts[i]).count(),
                timings.start_t_ul_freemsg[i].count(), timings.end_t_ul_freemsg[i].count(), Time::NsToUs(timings.end_t_ul_freemsg[i] - timings.start_t_ul_freemsg[i]).count(),
                timings.start_t_ul_order.count(), timings.end_t_ul_order.count(), Time::NsToUs(timings.end_t_ul_order - timings.start_t_ul_order).count(),
                gpu_order_idle, gpu_order_run, (isNonSrsUl)?oentity->getOrderExitCondition(ord):0,
                gpu_order_idle_srs, gpu_order_run_srs, (isSrs)?oentity->getOrderSrsExitCondition(ord):0,
                gpu_order_run_ulpia, (isUlpia)?oentity->getOrderUlpiaExitCondition(ord):0,
                early,
                ontime,
                late,
                earlySRS,
                ontimeSRS,
                lateSRS,
                earlyUlpia,
                ontimeUlpia,
                lateUlpia,
                totalUlpia,
                counts.dropped,
                (isSrs)?counts_srs.dropped:0,
                droppedUlpia,
                nextSlotUlpia,
                cplaneRxUlpia.st9,
                cplaneRxUlpia.st10,
                cplaneRxUlpia.st9_prbs,
                cplaneRxUlpia.st10_ues);
            }

            NVLOGI_FMT(TAG_VERBOSE, "[PHYDRV] SFN {}.{} ORDER {:x} Cell {} Map {} times ===> "
                "[CPU CUDA time] {{ START: {} END: {} DURATION: {} us }} "
                "[CPU RX U-plane] {{ START: {} END: {} DURATION: {} us }} "
                "[CPU Free U-plane] {{ START: {} END: {} DURATION: {} us }} "
                "[CPU Order Run] {{ START: {} END: {} DURATION: {} us}} "
                "[GPU Order Idle] {{ DURATION: {:.2f} us }} "
                "[GPU Order Run] {{ DURATION: {:.2f} us Exit Condition {} }} "
                "[GPU Order Idle SRS] {{ DURATION: {:.2f} us }} "
                "[GPU Order Run SRS] {{ DURATION: {:.2f} us Exit Condition {} }} "
                "[GPU Order Run ULPI] {{ DURATION: {:.2f} us Exit Condition {} }} "
                "[RX Packet Times] {{ EARLY: {} ONTIME: {} LATE: {} }} "
                "[SRS RX Packet Times] {{ EARLY: {} ONTIME: {} LATE: {} }}"
                "[ULPI RX Packet Times] {{ EARLY: {} ONTIME: {} LATE: {} TOTAL: {} }} "
                "[RX Packet Dropped Count] {{ {} }} "
                "[SRS RX Packet Dropped Count] {{ {} }} "
                "[ULPI RX Packet Dropped Count] {{ {} NEXT_SLOT: {} }} "
                "[ULPI RX C-plane] {{ ST9: {} ST10: {} ST9_PRBS: {} ST10_UES: {} }} "
                "\n",
                sfn, slot, oentity->getId(), cell_ptr->getPhyId(), getId(),
                timings.start_t_ul_order_cuda.count(), timings.end_t_ul_order_cuda.count(), Time::NsToUs(timings.end_t_ul_order_cuda - timings.start_t_ul_order_cuda).count(),
                timings.start_t_ul_rx_pkts[i].count(), timings.end_t_ul_rx_pkts[i].count(), Time::NsToUs(timings.end_t_ul_rx_pkts[i] - timings.start_t_ul_rx_pkts[i]).count(),
                timings.start_t_ul_freemsg[i].count(), timings.end_t_ul_freemsg[i].count(), Time::NsToUs(timings.end_t_ul_freemsg[i] - timings.start_t_ul_freemsg[i]).count(),
                timings.start_t_ul_order.count(), timings.end_t_ul_order.count(), Time::NsToUs(timings.end_t_ul_order - timings.start_t_ul_order).count(),
                gpu_order_idle, gpu_order_run, (isNonSrsUl)?oentity->getOrderExitCondition(ord):0,
                gpu_order_idle_srs, gpu_order_run_srs, (isSrs)?oentity->getOrderSrsExitCondition(ord):0,
                gpu_order_run_ulpia, (isUlpia)?oentity->getOrderUlpiaExitCondition(ord):0,
                early,
                ontime,
                late,
                earlySRS,
                ontimeSRS,
                lateSRS,
                earlyUlpia,
                ontimeUlpia,
                lateUlpia,
                totalUlpia,
                counts.dropped,
                (isSrs)?counts_srs.dropped:0,
                droppedUlpia,
                nextSlotUlpia,
                cplaneRxUlpia.st9,
                cplaneRxUlpia.st10,
                cplaneRxUlpia.st9_prbs,
                cplaneRxUlpia.st10_ues);

            // Only gather UL packet statistics after warmup period
            if (!in_warmup_period) {
                auto frame_slots = ORAN_MAX_SLOT_X_SUBFRAME_ID;
                auto frame_cycle = MAX_LAUNCH_PATTERN_SLOTS / frame_slots;
                auto slot_80 = (sfn % frame_cycle) * frame_slots + slot;
                
                pdctx->getULPacketStatistics()->increment_counter(i, Packet_Statistics::timing_type::EARLY, slot_80, early);
                pdctx->getULPacketStatistics()->increment_counter(i, Packet_Statistics::timing_type::ONTIME, slot_80, ontime);
                pdctx->getULPacketStatistics()->increment_counter(i, Packet_Statistics::timing_type::LATE, slot_80, late);
                pdctx->getULPacketStatistics()->set_active_slot(slot_80);

                if(isSrs)
                {
                    pdctx->getSRSPacketStatistics()->increment_counter(i, Packet_Statistics::timing_type::EARLY, slot_80, earlySRS);
                    pdctx->getSRSPacketStatistics()->increment_counter(i, Packet_Statistics::timing_type::ONTIME, slot_80, ontimeSRS);
                    pdctx->getSRSPacketStatistics()->increment_counter(i, Packet_Statistics::timing_type::LATE, slot_80, lateSRS);
                    pdctx->getSRSPacketStatistics()->set_active_slot(slot_80);
                }

                // ULPI-A gets its own statistics object, exactly as SRS does. Summing it into
                // ul_stats would make PUCCH/PRACH and equalized-PUSCH arrivals indistinguishable,
                // and the two are scored against different Ta4 windows by different kernels, so a
                // combined late count could not be attributed to either.
                if(isUlpia)
                {
                    pdctx->getULPIAPacketStatistics()->increment_counter(i, Packet_Statistics::timing_type::EARLY, slot_80, static_cast<int>(earlyUlpia));
                    pdctx->getULPIAPacketStatistics()->increment_counter(i, Packet_Statistics::timing_type::ONTIME, slot_80, static_cast<int>(ontimeUlpia));
                    pdctx->getULPIAPacketStatistics()->increment_counter(i, Packet_Statistics::timing_type::LATE, slot_80, static_cast<int>(lateUlpia));
                    pdctx->getULPIAPacketStatistics()->set_active_slot(slot_80);
                }
            }
            size_t slot_packets_count = 0;
            size_t slot_bytes_count = 0;

            if((!pdctx->cpuCommEnabled()&&pdctx->getUlRxPktTracingLevel() >=2)||(pdctx->cpuCommEnabled()&&pdctx->getUlRxPktTracingLevel()>=3))
            {          
                if(isNonSrsUl)
                {
                    int packet_counts[ORAN_PUSCH_SYMBOLS_X_SLOT];
                    for(int sym_idx=0;sym_idx<ORAN_PUSCH_SYMBOLS_X_SLOT;sym_idx++){
                        char packet_times_str[1024];
                        int packet_times_offset = 0;

                        uint64_t min_packet_time = 0;
                        uint64_t max_packet_time = 0;

                        packet_times_offset += sprintf(&packet_times_str[packet_times_offset], "Sym%i ",sym_idx);

                        packet_counts[sym_idx] = oentity->getRxPacketCount(ord, sym_idx);
                        slot_packets_count += packet_counts[sym_idx];
                        slot_bytes_count += oentity->getRxByteCount(ord, sym_idx);
                        for(int pkt_idx=0;pkt_idx<packet_counts[sym_idx];pkt_idx++) {
                            uint64_t current_time = oentity->getRxPacketTs(ord,sym_idx,pkt_idx);
                            if(pkt_idx == 0) {
                                max_packet_time = current_time;
                                min_packet_time = current_time;
                            }
                            if(current_time > max_packet_time) {
                                max_packet_time = current_time;
                            }
                            if(current_time < min_packet_time) {
                                min_packet_time = current_time;
                            }

                            packet_times_offset += sprintf(&packet_times_str[packet_times_offset], "%lu ", current_time);
                        }
                        NVLOGI_FMT(TAG_PACKET_TIMINGS,"SFN {}.{} Cell {} ts per packet: {}",sfn,slot,cell_ptr->getPhyId(),packet_times_str);
                    }

                    cell_ptr->update_peer_rx_metrics(slot_packets_count, slot_bytes_count);

                    NVLOGI_FMT(TAG_PACKET_TIMINGS,"SFN {}.{} Cell {} packet counts: {} {} {} {} {} {} {} {} {} {} {} {} {} {}",sfn,slot,cell_ptr->getPhyId(),
                    packet_counts[0],
                    packet_counts[1],
                    packet_counts[2],
                    packet_counts[3],
                    packet_counts[4],
                    packet_counts[5],
                    packet_counts[6],
                    packet_counts[7],
                    packet_counts[8],
                    packet_counts[9],
                    packet_counts[10],
                    packet_counts[11],
                    packet_counts[12],
                    packet_counts[13]);
                }
            }
            if(!pdctx->cpuCommEnabled() && pdctx->getUlRxPktTracingLevelSrs() >=2)
            {
                if(isSrs)
                {
                    int packet_counts[ORAN_SRS_SYMBOLS_X_SLOT];
                    for(int sym_idx=0;sym_idx<ORAN_SRS_SYMBOLS_X_SLOT;sym_idx++){
                        char packet_times_str[65536];
                        int packet_times_offset = 0;

                        uint64_t min_packet_time = 0;
                        uint64_t max_packet_time = 0;

                        packet_times_offset += sprintf(&packet_times_str[packet_times_offset], "Sym%i ",sym_idx);

                        packet_counts[sym_idx] = oentity->getRxPacketCountPerSymSRS(ord,sym_idx);
                        for(int pkt_idx=0;pkt_idx<packet_counts[sym_idx];pkt_idx++) {
                            uint64_t current_time = oentity->getRxPacketTsSRS(ord,sym_idx,pkt_idx);
                            if(pkt_idx == 0) {
                                max_packet_time = current_time;
                                min_packet_time = current_time;
                            }
                            if(current_time > max_packet_time) {
                                max_packet_time = current_time;
                            }
                            if(current_time < min_packet_time) {
                                min_packet_time = current_time;
                            }

                            packet_times_offset += sprintf(&packet_times_str[packet_times_offset], "%lu ", current_time);
                        }
                        NVLOGI_FMT(TAG_PACKET_TIMINGS_SRS,"[SRS] SFN {}.{} Cell {} ts per packet: {}",sfn,slot,cell_ptr->getPhyId(),packet_times_str);
                    }

                    NVLOGI_FMT(TAG_PACKET_TIMINGS_SRS,"[SRS] SFN {}.{} Cell {} packet counts: {} {} {} {} {} {} {} {} {} {} {} {} {} {}",sfn,slot,cell_ptr->getPhyId(),
                    packet_counts[0],
                    packet_counts[1],
                    packet_counts[2],
                    packet_counts[3],
                    packet_counts[4],
                    packet_counts[5],
                    packet_counts[6],
                    packet_counts[7],
                    packet_counts[8],
                    packet_counts[9],
                    packet_counts[10],
                    packet_counts[11],
                    packet_counts[12],
                    packet_counts[13]);
                }
            }            

            if((!pdctx->cpuCommEnabled()&&pdctx->getUlRxPktTracingLevel() >=1)||(pdctx->cpuCommEnabled()&&pdctx->getUlRxPktTracingLevel()>=2))
            {
                if(isNonSrsUl) {

                    uint64_t earliest_times[ORAN_PUSCH_SYMBOLS_X_SLOT];
                    uint64_t latest_times[ORAN_PUSCH_SYMBOLS_X_SLOT];
                    for(int sym_idx=0;sym_idx<ORAN_PUSCH_SYMBOLS_X_SLOT;sym_idx++){
                        earliest_times[sym_idx] = oentity->getRxPacketTsEarliest(ord,sym_idx);
                        latest_times[sym_idx] = oentity->getRxPacketTsLatest(ord,sym_idx);
                    }
                    NVLOGI_FMT(TAG_SYMBOL_TIMINGS,"SFN {}.{} Cell {} early/late ts per sym: {}:{} {}:{} {}:{} {}:{} {}:{} {}:{} {}:{} {}:{} {}:{} {}:{} {}:{} {}:{} {}:{} {}:{}",
                    sfn,slot,cell_ptr->getPhyId(),
                    earliest_times[0],latest_times[0],
                    earliest_times[1],latest_times[1],
                    earliest_times[2],latest_times[2],
                    earliest_times[3],latest_times[3],
                    earliest_times[4],latest_times[4],
                    earliest_times[5],latest_times[5],
                    earliest_times[6],latest_times[6],
                    earliest_times[7],latest_times[7],
                    earliest_times[8],latest_times[8],
                    earliest_times[9],latest_times[9],
                    earliest_times[10],latest_times[10],
                    earliest_times[11],latest_times[11],
                    earliest_times[12],latest_times[12],
                    earliest_times[13],latest_times[13]
                    );

                }
            }
            if(!pdctx->cpuCommEnabled()&&pdctx->getUlRxPktTracingLevelSrs() >=1)
            {
                if(isSrs)
                {
                    uint64_t earliest_times[ORAN_SRS_SYMBOLS_X_SLOT];
                    uint64_t latest_times[ORAN_SRS_SYMBOLS_X_SLOT];
                    for(int sym_idx=0;sym_idx<ORAN_SRS_SYMBOLS_X_SLOT;sym_idx++){
                        earliest_times[sym_idx] = oentity->getRxPacketTsEarliestSRS(ord,sym_idx);
                        latest_times[sym_idx] = oentity->getRxPacketTsLatestSRS(ord,sym_idx);
                    }
                    NVLOGI_FMT(TAG_SYMBOL_TIMINGS_SRS,"[SRS] SFN {}.{} Cell {} early/late ts per sym: {}:{} {}:{} {}:{} {}:{} {}:{} {}:{} {}:{} {}:{} {}:{} {}:{} {}:{} {}:{} {}:{} {}:{}",
                    sfn,slot,cell_ptr->getPhyId(),
                    earliest_times[0],latest_times[0],
                    earliest_times[1],latest_times[1],
                    earliest_times[2],latest_times[2],
                    earliest_times[3],latest_times[3],
                    earliest_times[4],latest_times[4],
                    earliest_times[5],latest_times[5],
                    earliest_times[6],latest_times[6],
                    earliest_times[7],latest_times[7],
                    earliest_times[8],latest_times[8],
                    earliest_times[9],latest_times[9],
                    earliest_times[10],latest_times[10],
                    earliest_times[11],latest_times[11],
                    earliest_times[12],latest_times[12],
                    earliest_times[13],latest_times[13]
                    );                    
                }
            }
        }
    }

    if(aggr_pusch != nullptr)
    {
        // Avoid calling the same getGPU*Time function more than once, as this performs multiple CUDA event queries under the hood.
        // Only the two PUSCH log lines below use these; skip the event queries when they are off.
        const bool log_pusch = nvlogInfoEnabled<TAG>();
        float pusch_gpu_setup_ph1 = (log_pusch && aggr_pusch->getSetupStatus()==CH_SETUP_DONE_NO_ERROR)?aggr_pusch->getGPUSetupPh1Time():0;
        float pusch_gpu_setup_ph2 = (log_pusch && aggr_pusch->getSetupStatus()==CH_SETUP_DONE_NO_ERROR)?aggr_pusch->getGPUSetupPh2Time():0;
        float pusch_gpu_run_time  = (log_pusch && aggr_pusch->getRunStatus()==CH_RUN_DONE_NO_ERROR)?aggr_pusch->getGPURunTime():0;

        NVLOGI_FMT(TAG, "[PHYDRV] SFN {}.{} PUSCH Aggr {:x} Map {} times ===> "
            "[CPU CUDA Setup] {{ START: {} END: {} DURATION: {} us Setup STATUS: {} }} "
            "[CPU CUDA Run] {{ START: {} END: {} DURATION: {} us Run STATUS: {} }} "
            "[GPU Setup Ph1] {{ DURATION: {:.2f} us }} "
            "[GPU Setup Ph2] {{ DURATION: {:.2f} us }} "
            "[GPU Run] {{ DURATION: {:.2f} us }} "
            "[GPU Run EH] {{ DURATION: {:.2f} us }} "
            "[GPU Run Post EH] {{ DURATION: {:.2f} us }} "
            "[GPU Run Phase 2] {{ DURATION: {:.2f} us }} "
            "[GPU Run Gap] {{ DURATION: {:.2f} us }} "
            "[Max GPU Time] {{ START: {} END: {} DURATION: {} us }} "
            "[CPU wait GPU Time] {{ START: {} END: {} DURATION: {} us }} "
            "[Callback] {{ START: {} END: {} DURATION: {} us }}\n",
            sfn, slot,
            aggr_pusch->getId(), getId(),
            timings.start_t_ul_pusch_cuda[0].count(), timings.start_t_ul_pusch_run[0].count(), Time::NsToUs(timings.start_t_ul_pusch_run[0] - timings.start_t_ul_pusch_cuda[0]).count(), +aggr_pusch->getSetupStatus(),
            timings.start_t_ul_pusch_run[0].count(), timings.end_t_ul_pusch_cuda[0].count(), Time::NsToUs(timings.end_t_ul_pusch_cuda[0] - timings.start_t_ul_pusch_run[0]).count(), +aggr_pusch->getRunStatus(),
            pusch_gpu_setup_ph1, pusch_gpu_setup_ph2,
            pusch_gpu_run_time,
            (aggr_pusch->getRunStatus()==CH_RUN_DONE_NO_ERROR && aggr_pusch->isEarlyHarqPresent())?aggr_pusch->getGPURunSubSlotTime():0,
            (aggr_pusch->getRunStatus()==CH_RUN_DONE_NO_ERROR && aggr_pusch->isEarlyHarqPresent())?aggr_pusch->getGPURunPostSubSlotTime():0,
            (aggr_pusch->getRunStatus()==CH_RUN_DONE_NO_ERROR && aggr_pusch->isEarlyHarqPresent())?aggr_pusch->getGPUPhaseRunTime(cuphyPuschRunPhase_t::PUSCH_RUN_FULL_SLOT_COPY):0,
            (aggr_pusch->getRunStatus()==CH_RUN_DONE_NO_ERROR && aggr_pusch->isEarlyHarqPresent())?aggr_pusch->getGPURunGapTime():0,
            timings.start_t_ul_pusch_cuda[0].count(), timings.end_t_ul_pusch_compl[0].count(), Time::NsToUs(timings.end_t_ul_pusch_compl[0] - timings.start_t_ul_pusch_cuda[0]).count(),
            timings.start_t_ul_pusch_compl[0].count(), timings.end_t_ul_pusch_compl[0].count(), Time::NsToUs(timings.end_t_ul_pusch_compl[0] - timings.start_t_ul_pusch_compl[0]).count(),
            timings.start_t_ul_pusch_cb[0].count(), timings.end_t_ul_pusch_cb[0].count(), Time::NsToUs(timings.end_t_ul_pusch_cb[0] - timings.start_t_ul_pusch_cb[0]).count()
        );

        NVLOGI_FMT(TAG, "[PHYDRV] SFN {}.{} PUSCH Aggr {:x} Map {} times ===> "
            "[CPU CUDA Setup] {{ START: {} END: {} DURATION: {} us Setup STATUS: {} }} "
            "[CPU CUDA Run] {{ START: {} END: {} DURATION: {} us Run STATUS: {} }} "
            "[GPU Setup Ph1] {{ DURATION: {:.2f} us }} "
            "[GPU Setup Ph2] {{ DURATION: {:.2f} us }} "
            "[GPU Run] {{ DURATION: {:.2f} us }} "
            "[GPU Run Front-loaded DMRS] {{ DURATION: {:.2f} us }} "
            "[GPU Run Post Front-loaded DMRS] {{ DURATION: {:.2f} us }} "
            "[GPU Run Phase 2] {{ DURATION: {:.2f} us }} "
            "[GPU Run Gap] {{ DURATION: {:.2f} us }} "
            "[Max GPU Time] {{ START: {} END: {} DURATION: {} us }} "
            "[CPU wait GPU Time] {{ START: {} END: {} DURATION: {} us }} "
            "[Callback] {{ START: {} END: {} DURATION: {} us }}\n",
            sfn, slot,
            aggr_pusch->getId(), getId(),
            timings.start_t_ul_pusch_cuda[0].count(), timings.start_t_ul_pusch_run[0].count(), Time::NsToUs(timings.start_t_ul_pusch_run[0] - timings.start_t_ul_pusch_cuda[0]).count(), +aggr_pusch->getSetupStatus(),
            timings.start_t_ul_pusch_run[0].count(), timings.end_t_ul_pusch_cuda[0].count(), Time::NsToUs(timings.end_t_ul_pusch_cuda[0] - timings.start_t_ul_pusch_run[0]).count(), +aggr_pusch->getRunStatus(),
            pusch_gpu_setup_ph1, pusch_gpu_setup_ph2,
            pusch_gpu_run_time,
            (aggr_pusch->getRunStatus()==CH_RUN_DONE_NO_ERROR && aggr_pusch->isFrontLoadedDmrsPresent() && (!aggr_pusch->isEarlyHarqPresent()))?aggr_pusch->getGPURunSubSlotTime():0,
            (aggr_pusch->getRunStatus()==CH_RUN_DONE_NO_ERROR && aggr_pusch->isFrontLoadedDmrsPresent() && (!aggr_pusch->isEarlyHarqPresent()))?aggr_pusch->getGPURunPostSubSlotTime():0,
            (aggr_pusch->getRunStatus()==CH_RUN_DONE_NO_ERROR && aggr_pusch->isFrontLoadedDmrsPresent() && (!aggr_pusch->isEarlyHarqPresent()))?aggr_pusch->getGPUPhaseRunTime(cuphyPuschRunPhase_t::PUSCH_RUN_FULL_SLOT_COPY):0,
            (aggr_pusch->getRunStatus()==CH_RUN_DONE_NO_ERROR && aggr_pusch->isFrontLoadedDmrsPresent() && (!aggr_pusch->isEarlyHarqPresent()))?aggr_pusch->getGPURunGapTime():0,
            timings.start_t_ul_pusch_cuda[0].count(), timings.end_t_ul_pusch_compl[0].count(), Time::NsToUs(timings.end_t_ul_pusch_compl[0] - timings.start_t_ul_pusch_cuda[0]).count(),
            timings.start_t_ul_pusch_compl[0].count(), timings.end_t_ul_pusch_compl[0].count(), Time::NsToUs(timings.end_t_ul_pusch_compl[0] - timings.start_t_ul_pusch_compl[0]).count(),
            timings.start_t_ul_pusch_cb[0].count(), timings.end_t_ul_pusch_cb[0].count(), Time::NsToUs(timings.end_t_ul_pusch_cb[0] - timings.start_t_ul_pusch_cb[0]).count()
        );
    }

    if(aggr_pucch != nullptr)
    {
        NVLOGI_FMT(TAG, "[PHYDRV] SFN {}.{} PUCCH Aggr {:x} Map {} times ===> "
            "[CPU CUDA Setup] {{ START: {} END: {} DURATION: {} us Setup STATUS: {} }} "
            "[CPU CUDA Run] {{ START: {} END: {} DURATION: {} us Run STATUS: {} }}"
            "[GPU Setup] {{ DURATION: {:.2f} us }} "
            "[GPU Run] {{ DURATION: {:.2f} us }} "
            "[Max GPU Time] {{ START: {} END: {} DURATION: {} us }} "
            "[CPU wait GPU Time] {{ START: {} END: {} DURATION: {} us }} "
            "[Callback] {{ START: {} END: {} DURATION: {} us }}\n",
            sfn, slot,
            aggr_pucch->getId(), getId(),
            timings.start_t_ul_pucch_cuda[0].count(), timings.start_t_ul_pucch_run[0].count(), Time::NsToUs(timings.start_t_ul_pucch_run[0] - timings.start_t_ul_pucch_cuda[0]).count(), +aggr_pucch->getSetupStatus(),
            timings.start_t_ul_pucch_run[0].count(), timings.end_t_ul_pucch_cuda[0].count(), Time::NsToUs(timings.end_t_ul_pucch_cuda[0] - timings.start_t_ul_pucch_run[0]).count(), +aggr_pucch->getRunStatus(),
            (aggr_pucch->getSetupStatus()==CH_SETUP_DONE_NO_ERROR)?aggr_pucch->getGPUSetupTime():0, (aggr_pucch->getSetupStatus()==CH_SETUP_DONE_NO_ERROR)?aggr_pucch->getGPURunTime():0,
            timings.start_t_ul_pucch_cuda[0].count(), timings.end_t_ul_pucch_compl[0].count(), Time::NsToUs(timings.end_t_ul_pucch_compl[0] - timings.start_t_ul_pucch_cuda[0]).count(),
            timings.start_t_ul_pucch_compl[0].count(), timings.end_t_ul_pucch_compl[0].count(), Time::NsToUs(timings.end_t_ul_pucch_compl[0] - timings.start_t_ul_pucch_compl[0]).count(),
            timings.start_t_ul_pucch_cb[0].count(), timings.end_t_ul_pucch_cb[0].count(), Time::NsToUs(timings.end_t_ul_pucch_cb[0] - timings.start_t_ul_pucch_cb[0]).count()
        );
    }

    if(aggr_prach != nullptr)
    {
        NVLOGI_FMT(TAG, "[PHYDRV] SFN {}.{} PRACH Aggr {:x} Map {} times ===> "
            "[CPU CUDA Setup] {{ START: {} END: {} DURATION: {} us Setup STATUS: {} }} "
            "[CPU CUDA Run] {{ START: {} END: {} DURATION: {} us Run STATUS: {} }} "
            "[GPU Setup] {{ DURATION: {:.2f} us }} "
            "[GPU Run] {{ DURATION: {:.2f} us }} "
            "[Max GPU Time] {{ START: {} END: {} DURATION: {} us }} "
            "[CPU wait GPU Time] {{ START: {} END: {} DURATION: {} us }} "
            "[Callback] {{ START: {} END: {} DURATION: {} us }}\n",
            sfn, slot,
            aggr_prach->getId(), getId(),
            timings.start_t_ul_prach_cuda[0].count(), timings.start_t_ul_prach_run[0].count(), Time::NsToUs(timings.start_t_ul_prach_run[0] - timings.start_t_ul_prach_cuda[0]).count(), +aggr_prach->getSetupStatus(),
            timings.start_t_ul_prach_run[0].count(), timings.end_t_ul_prach_cuda[0].count(), Time::NsToUs(timings.end_t_ul_prach_cuda[0] - timings.start_t_ul_prach_run[0]).count(), +aggr_prach->getRunStatus(),
            (aggr_prach->getSetupStatus()==CH_SETUP_DONE_NO_ERROR)?aggr_prach->getGPUSetupTime():0, (aggr_prach->getSetupStatus()==CH_SETUP_DONE_NO_ERROR)?aggr_prach->getGPURunTime():0,
            timings.start_t_ul_prach_cuda[0].count(), timings.end_t_ul_prach_compl[0].count(), Time::NsToUs(timings.end_t_ul_prach_compl[0] - timings.start_t_ul_prach_cuda[0]).count(),
            timings.start_t_ul_prach_compl[0].count(), timings.end_t_ul_prach_compl[0].count(), Time::NsToUs(timings.end_t_ul_prach_compl[0] - timings.start_t_ul_prach_compl[0]).count(),
            timings.start_t_ul_prach_cb[0].count(), timings.end_t_ul_prach_cb[0].count(), Time::NsToUs(timings.end_t_ul_prach_cb[0] - timings.start_t_ul_prach_cb[0]).count()
        );
    }

    if(aggr_srs != nullptr)
    {
        NVLOGI_FMT(TAG, "[PHYDRV] SFN {}.{} SRS Aggr {:x} Map {} times ===> "
            "[CPU CUDA Setup] {{ START: {} END: {} DURATION: {} us Setup STATUS: {} }} "
            "[CPU CUDA Run] {{ START: {} END: {} DURATION: {} us Run STATUS: {} }} "
            "[GPU Setup] {{ DURATION: {:.2f} us }} "
            "[GPU Run] {{ DURATION: {:.2f} us }} "
            "[Max GPU Time] {{ START: {} END: {} DURATION: {} us }} "
            "[CPU wait GPU Time] {{ START: {} END: {} DURATION: {} us }} "
            "[Callback] {{ START: {} END: {} DURATION: {} us }}\n",
            sfn, slot,
            aggr_srs->getId(), getId(),
            timings.start_t_ul_srs_cuda[0].count(), timings.start_t_ul_srs_run[0].count(), Time::NsToUs(timings.start_t_ul_srs_run[0] - timings.start_t_ul_srs_cuda[0]).count(), +aggr_srs->getSetupStatus(),
            timings.start_t_ul_srs_run[0].count(), timings.end_t_ul_srs_cuda[0].count(), Time::NsToUs(timings.end_t_ul_srs_cuda[0] - timings.start_t_ul_srs_run[0]).count(), +aggr_srs->getRunStatus(),
            (aggr_srs->getSetupStatus()==CH_SETUP_DONE_NO_ERROR)?aggr_srs->getGPUSetupTime():0, (aggr_srs->getSetupStatus()==CH_SETUP_DONE_NO_ERROR)?aggr_srs->getGPURunTime():0,
            timings.start_t_ul_srs_cuda[0].count(), timings.end_t_ul_srs_compl[0].count(), Time::NsToUs(timings.end_t_ul_srs_compl[0] - timings.start_t_ul_srs_cuda[0]).count(),
            timings.start_t_ul_srs_compl[0].count(), timings.end_t_ul_srs_compl[0].count(), Time::NsToUs(timings.end_t_ul_srs_compl[0] - timings.start_t_ul_srs_compl[0]).count(),
            timings.start_t_ul_srs_cb[0].count(), timings.end_t_ul_srs_cb[0].count(), Time::NsToUs(timings.end_t_ul_srs_cb[0] - timings.start_t_ul_srs_cb[0]).count()
        );
    }

    if(aggr_ulbfw != nullptr)
    {
        NVLOGI_FMT(TAG, "[PHYDRV] SFN {}.{} UL_BFW Aggr {:x} Map {} times ===> "
            "[CPU CUDA Setup] {{ START: {} END: {} DURATION: {} us Setup STATUS: {} }} "
            "[CPU CUDA Run] {{ START: {} END: {} DURATION: {} us Run STATUS: {} }} "
            "[GPU Setup] {{ DURATION: {:.2f} us }} "
            "[GPU Run] {{ DURATION: {:.2f} us }} "
            "[Max GPU Time] {{ START: {} END: {} DURATION: {} us }} "
            "[CPU wait GPU Time] {{ START: {} END: {} DURATION: {} us }} "
            "[Callback] {{ START: {} END: {} DURATION: {} us }}\n",
            sfn, slot,
            aggr_ulbfw->getId(), getId(),
            timings.start_t_ul_bfw_cuda[0].count(), timings.start_t_ul_bfw_run[0].count(), Time::NsToUs(timings.start_t_ul_bfw_run[0] - timings.start_t_ul_bfw_cuda[0]).count(), +aggr_ulbfw->getSetupStatus(),
            timings.start_t_ul_bfw_run[0].count(), timings.end_t_ul_bfw_cuda[0].count(), Time::NsToUs(timings.end_t_ul_bfw_cuda[0] - timings.start_t_ul_bfw_run[0]).count(), +aggr_ulbfw->getRunStatus(),
            (aggr_ulbfw->getSetupStatus()==CH_SETUP_DONE_NO_ERROR)?aggr_ulbfw->getGPUSetupTime():0, (aggr_ulbfw->getSetupStatus()==CH_SETUP_DONE_NO_ERROR)?aggr_ulbfw->getGPURunTime():0,
            timings.start_t_ul_bfw_cuda[0].count(), timings.end_t_ul_bfw_compl[0].count(), Time::NsToUs(timings.end_t_ul_bfw_compl[0] - timings.start_t_ul_bfw_cuda[0]).count(),
            timings.start_t_ul_bfw_compl[0].count(), timings.end_t_ul_bfw_compl[0].count(), Time::NsToUs(timings.end_t_ul_bfw_compl[0] - timings.start_t_ul_bfw_compl[0]).count(),
            timings.start_t_ul_bfw_cb[0].count(), timings.end_t_ul_bfw_cb[0].count(), Time::NsToUs(timings.end_t_ul_bfw_cb[0] - timings.start_t_ul_bfw_cb[0]).count()
        );
    }
}

void SlotMapUl::setSlot3GPP(slot_command_api::slot_indication si) {
    slot_3gpp.sfn_ = si.sfn_;
    slot_3gpp.slot_ = si.slot_;
    slot_3gpp.tick_ = si.tick_;
    slot_3gpp.t0_valid_ = si.t0_valid_;
    slot_3gpp.t0_ = si.t0_;
}

int16_t SlotMapUl::getDynBeamIdOffset() const
{
    return dyn_beam_id_offset;
}

void SlotMapUl::setDynBeamIdOffset(int16_t beam_id_offset)
{
    dyn_beam_id_offset = beam_id_offset;
}

struct slot_command_api::slot_indication SlotMapUl::getSlot3GPP() const {
    return slot_3gpp;
}

void SlotMapUl::cleanupTimes()
{
    memset(&timings, 0, sizeof(struct ul_slot_timings));
}
