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

#define TAG (NVLOG_TAG_BASE_CUPHY_DRIVER + 8) // "DRV.PHYCH"

#include "phychannel.hpp"
#include "cuda_driver_utils/cuda_driver_utils.hpp"
#include "cuphydriver_api.hpp"
#include "context.hpp"
#include "nvlog.hpp"
#include "exceptions.hpp"
#include "cuda_events.hpp"
#include <typeinfo>

/////////////////////////////////////////////////////////////
//// Generic PhyChannel
/////////////////////////////////////////////////////////////

PhyChannel::PhyChannel(phydriver_handle _pdh, GpuDevice* _gDev, cell_id_t _cell_id, cudaStream_t _s_channel, MpsCtx * _mpsCtx) :
    pdh(_pdh),
    gDev(_gDev),
    cell_id(_cell_id),
    s_channel(_s_channel),
    mpsCtx(_mpsCtx)
{
    active              = false;
    setup_status     = CH_SETUP_NOT_DONE;
    run_status     = CH_RUN_NOT_DONE;
    id                  = get_ns();
    current_slot_params = nullptr;
    buf_sz              = 0;
    buf_d               = nullptr;
    buf_h               = nullptr;
    pCuphyTracker       = nullptr;
    cuphy_tracker.pMemoryFootprint = nullptr;

    // For debug: assign a different this_id for each instance
    static int instance_id = 0;
    this_id = instance_id++;

    PhyDriverCtx * pdctx = StaticConversion<PhyDriverCtx>(pdh).get();

    setCtx();

    if(!resolve_kernel_write_handle(&kernel_write_func_))
    {
        PHYDRIVER_THROW_EXCEPTIONS(EINVAL, "Failed to resolve kernel_write CUfunction handle");
    }
    if(!resolve_kernel_wait_eq_handle(&kernel_wait_eq_func_))
    {
        PHYDRIVER_THROW_EXCEPTIONS(EINVAL, "Failed to resolve kernel_wait_eq CUfunction handle");
    }
    if(!resolve_warmup_kernel_handle(&warmup_kernel_func_))
    {
        PHYDRIVER_THROW_EXCEPTIONS(EINVAL, "Failed to resolve warmup_kernel CUfunction handle");
    }

    // Initialize memory footprint tracker for base class, name can be overridden by derived classes
    mf.init(pdh, std::string("PhyChannelBase"), 0);

    channel_complete_h.reset(new host_buf(1 * sizeof(uint32_t), gDev));
    channel_complete_h->clear();
    mf.addCpuPinnedSize(1 * sizeof(uint32_t));

    channel_complete_gdr.reset(gDev->newGDRbuf(1 * sizeof(uint32_t)));
    ((uint32_t*)channel_complete_gdr->addrh())[0] = 0;
    mf.addGpuPinnedSize(channel_complete_gdr->size_alloc);

    CUDA_DRIVER_CHECK(cuEventCreate(&start_run, CU_EVENT_DEFAULT));
    CUDA_DRIVER_CHECK(cuEventCreate(&end_run, CU_EVENT_DEFAULT));
    CUDA_DRIVER_CHECK(cuEventCreate(&start_setup, CU_EVENT_DEFAULT));
    CUDA_DRIVER_CHECK(cuEventCreate(&end_setup, CU_EVENT_DEFAULT));

    CUDA_DRIVER_CHECK(cuEventCreate(&run_completion, CU_EVENT_DISABLE_TIMING));

    cellStatPrm.phyCellId  = 0;
    cellStatPrm.nRxAnt     = 0;
    cellStatPrm.nRxAntSrs  = 0;
    cellStatPrm.nTxAnt     = 0;
    cellStatPrm.nPrbUlBwp  = 0;
    cellStatPrm.nPrbDlBwp  = 0;
    cellStatPrm.mu         = 0;
    // cellStatPrm.beta_dmrs  = 0;
    // cellStatPrm.beta_qam   = 0;

    channel_type = slot_command_api::channel_type::NONE;

    cnt_used = 0;

};

PhyChannel::~PhyChannel()
{
    CUDA_DRIVER_CHECK_NON_FATAL(cuEventDestroy(start_run));
    CUDA_DRIVER_CHECK_NON_FATAL(cuEventDestroy(end_run));
    CUDA_DRIVER_CHECK_NON_FATAL(cuEventDestroy(start_setup));
    CUDA_DRIVER_CHECK_NON_FATAL(cuEventDestroy(end_setup));

    CUDA_DRIVER_CHECK_NON_FATAL(cuEventDestroy(run_completion));

    active = false;
    setup_status     = CH_SETUP_NOT_DONE;
    run_status     = CH_RUN_NOT_DONE;

};

phydriver_handle PhyChannel::getPhyDriverHandler(void) const
{
    return pdh;
}

uint64_t PhyChannel::getId() const
{
    return id;
}

void PhyChannel::setActive()
{
    active = true;
}

void PhyChannel::setInactive()
{
    active = false;
}

bool PhyChannel::isActive()
{
    return active.load();
}

void PhyChannel::setSetupStatus(const ch_setup_status_t status) noexcept
{
    // RELEASE: pairs with the acquire in getSetupStatus().
    setup_status.store(status, std::memory_order_release);
}

void PhyChannel::setRunStatus(const ch_run_status_t status) noexcept
{
    // RELEASE: pairs with the acquire in getRunStatus().
    run_status.store(status, std::memory_order_release);
}

ch_setup_status_t PhyChannel::getSetupStatus() const noexcept
{
    // ACQUIRE: pairs with the release in setSetupStatus().
    return setup_status.load(std::memory_order_acquire);
}

ch_run_status_t PhyChannel::getRunStatus() const noexcept
{
    // ACQUIRE: pairs with the release in setRunStatus().
    return run_status.load(std::memory_order_acquire);
}


static int get_channel_count(slot_params* params)
{
    int channels = 0;

    if(params->slot_phy_prms.pusch != nullptr)
        channels++;
    if(params->slot_phy_prms.pdsch != nullptr)
        channels++;
    if(params->slot_phy_prms.pdcch_ul != nullptr)
        channels++;
    if(params->slot_phy_prms.pdcch_dl != nullptr)
        channels++;
    if(params->slot_phy_prms.pbch != nullptr)
        channels++;
    if(params->slot_phy_prms.csi_rs != nullptr)
        channels++;
    if(params->slot_phy_prms.prach != nullptr)
        channels++;

    return channels;
}


int PhyChannel::setDynParams(slot_params* curr_slot_params) //struct slot_command_api::slot_indication si, slot_command_api::phy_slot_params& slot_phy_prms)
{
    NVLOGD_FMT(TAG, "{}: {} count={} current_slot_params {} ==> {}", __FUNCTION__, channel_name.c_str(), get_channel_count(curr_slot_params), reinterpret_cast<void*>(current_slot_params), reinterpret_cast<void*>(curr_slot_params));
    current_slot_params = curr_slot_params; //new slot_params(si, &slot_phy_prms);
    return 0;
}

int PhyChannel::setDynAggrParams(slot_params_aggr* _aggr_slot_params) //struct slot_command_api::slot_indication si, slot_command_api::phy_slot_params& slot_phy_prms)
{
    NVLOGI_FMT(TAG, "phychannel{}: setDynAggrParams: _aggr_slot_params={}", this_id, reinterpret_cast<void*>(_aggr_slot_params));
    aggr_slot_params = _aggr_slot_params;
    return 0;
}

void PhyChannel::cleanupDynParams()
{
    // PUSCH_ULPI has no slot_phy_prms entry of its own and does not own current_slot_params:
    // the paired PUSCH PhyChannel allocates and frees it. If PUSCH cleaned up first the
    // pointer is already dangling, so release the reference before anything dereferences it
    // -- including the entry log below, which reads it via get_channel_count().
    if(channel_type == slot_command_api::channel_type::PUSCH_ULPI)
    {
        current_slot_params = nullptr;
        return;
    }

    NVLOGD_FMT(TAG, "{}: {} count={} current_slot_params={}", __FUNCTION__, channel_name.c_str(), get_channel_count(current_slot_params), reinterpret_cast<void*>(current_slot_params));
    if(current_slot_params)
    {
        switch(channel_type)
        {
        case slot_command_api::channel_type::PUSCH:
            current_slot_params->slot_phy_prms.pusch = nullptr;
            break;
        case slot_command_api::channel_type::PDSCH:
            current_slot_params->slot_phy_prms.pdsch = nullptr;
            break;
        case slot_command_api::channel_type::PDCCH_DL:
            current_slot_params->slot_phy_prms.pdcch_dl = nullptr;
            break;
        case slot_command_api::channel_type::PDCCH_UL:
            current_slot_params->slot_phy_prms.pdcch_ul = nullptr;
            break;
        case slot_command_api::channel_type::PBCH:
            current_slot_params->slot_phy_prms.pbch = nullptr;
            break;
        case slot_command_api::channel_type::CSI_RS:
            current_slot_params->slot_phy_prms.csi_rs = nullptr;
            break;
        case slot_command_api::channel_type::PRACH:
            current_slot_params->slot_phy_prms.prach = nullptr;
            break;
        default:
            break;
        }

        if(get_channel_count(current_slot_params) == 0)
        {
            delete current_slot_params;
        }
        current_slot_params = nullptr;
    }
}

cell_id_t PhyChannel::getCellId()
{
    return cell_id;
}

slot_command_api::oran_slot_ind PhyChannel::getOranSlotIndication()
{
    // slot_command_api::oran_slot_ind oran_ind = slot_command_api::to_oran_slot_format(current_slot_params.si);
    // return std::move(oran_ind);
    return slot_command_api::to_oran_slot_format(current_slot_params->si);
}

slot_command_api::oran_slot_ind PhyChannel::getOranAggrSlotIndication()
{
    // slot_command_api::oran_slot_ind oran_ind = slot_command_api::to_oran_slot_format(current_slot_params.si);
    // return std::move(oran_ind);
    return slot_command_api::to_oran_slot_format(*(aggr_slot_params->si));
}

const slot_command_api::slot_info_t& PhyChannel::getOranSlotInfo()
{
    return *current_slot_params->slot_phy_prms.sym_prb_info.get();
}

struct slot_command_api::cell_group_command * PhyChannel::getCellGroupCommand()
{
    return aggr_slot_params->cgcmd;
}

void PhyChannel::configureCtx(MpsCtx * _mpsCtx)
{
    mpsCtx = _mpsCtx;
}

MpsCtx * PhyChannel::getCtx()
{
    return mpsCtx;
}

void PhyChannel::setCtx()
{
    mpsCtx->setCtx();
}

uint8_t * PhyChannel::getBufD() const {
    return buf_d;
}

uint8_t * PhyChannel::getBufH() const {
    return buf_h;
}

size_t PhyChannel::getBufSize() const {
    return buf_sz;
}

cudaStream_t PhyChannel::getStream() const {
    return s_channel;
}

int PhyChannel::cleanup()
{
    PhyDriverCtx* pdctx = StaticConversion<PhyDriverCtx>(pdh).get();

    ACCESS_ONCE(*((uint32_t*)channel_complete_h->addr())) = 0;
    ACCESS_ONCE(*((uint32_t*)channel_complete_gdr->addrh())) = 0;

    return 0;
}

int PhyChannel::waitToStartCPU(uint32_t * wait_addr_h) {
    setCtx();
    launch_kernel_wait_eq(kernel_wait_eq_func_, s_channel, wait_addr_h, 1);
    return 0;
}

int PhyChannel::waitToStartGPU(uint32_t * wait_addr_d) {
    setCtx();
    launch_kernel_wait_eq(kernel_wait_eq_func_, s_channel, wait_addr_d, 1);
    return 0;
}

int PhyChannel::waitToStartGPU(uint32_t * wait_addr_d, cudaStream_t stream_) {
    setCtx();
    launch_kernel_wait_eq(kernel_wait_eq_func_, stream_, wait_addr_d, 1);
    return 0;
}

int PhyChannel::waitToStartGPUEvent(cudaEvent_t event) {
    setCtx();
    CUDA_DRIVER_CHECK(cuStreamWaitEvent(s_channel, event, CU_EVENT_WAIT_DEFAULT));
    return 0;
}

int PhyChannel::waitToStartGPUEvent(cudaEvent_t event, cudaStream_t stream_) {
    setCtx();
    CUDA_DRIVER_CHECK(cuStreamWaitEvent(stream_, event, CU_EVENT_WAIT_DEFAULT));
    return 0;
}

// Blocking wait on externally specified CUDA event (cuEventSynchronize)
int PhyChannel::waitEvent(cudaEvent_t event) {
    CUDA_DRIVER_CHECK(cuEventSynchronize(event));
    return 0;
}

// Non-blocking wait on externally specified CUDA event (cuEventQuery).
// Returns 1 only when cuEventQuery reports CUDA_SUCCESS. CUDA_ERROR_NOT_READY
// and any other status return 0 so a query failure is not treated as complete.
// run_completion is reused across slots; a non-success query must not look done.
int PhyChannel::waitEventNonBlocking(cudaEvent_t event) {
    const CUresult cuStatus = cuEventQuery(event);
    if(cuStatus == CUDA_SUCCESS)
    {
        return 1;
    }
    if(cuStatus != CUDA_ERROR_NOT_READY)
    {
        const char* err = nullptr;
        cuGetErrorString(cuStatus, &err);
        NVLOGE_FMT(TAG, AERIAL_CUDA_API_EVENT, "cuEventQuery failed: {} ({})",
                   static_cast<unsigned>(cuStatus), err != nullptr ? err : "");
    }
    return 0;
}

int PhyChannel::waitStartRunEvent()
{
    return waitEvent(start_run);
}

//Returns 1 if run completion event has been triggered
int PhyChannel::waitStartRunEventNonBlocking()
{
    return waitEventNonBlocking(start_run);
}

//Signals the completion of the phychannel run through both a host buffer write
// and a device buffer write
int PhyChannel::signalRunCompletion()
{
    setCtx();

    launch_kernel_write(kernel_write_func_, s_channel, reinterpret_cast<uint32_t*>(channel_complete_h->addr()), 1);
    launch_kernel_write(kernel_write_func_, s_channel, reinterpret_cast<uint32_t*>(channel_complete_gdr->addrd()), 1);

    return 0;
}

/**
 * Record run_completion on the channel stream.
 *
 * Optionally also signals via host buffer write.
 *
 * @param[in] trigger_write_kernel When true, also write the host completion flag before the record
 * @return 0 when cuEventRecord succeeds
 * @return -1 when cuEventRecord fails. The previous record of run_completion stays in place.
 */
int PhyChannel::signalRunCompletionEvent(bool trigger_write_kernel)
{
    setCtx();

    if(trigger_write_kernel){
        launch_kernel_write(kernel_write_func_, s_channel, reinterpret_cast<uint32_t*>(channel_complete_h->addr()), 1);
    }

    const CUresult record = cuEventRecord(run_completion, s_channel);
    if(record != CUDA_SUCCESS)
    {
        const char* err = nullptr;
        cuGetErrorString(record, &err);
        NVLOGE_FMT(TAG, AERIAL_CUDA_API_EVENT, "cuEventRecord(run_completion) failed: {} ({})",
                   static_cast<unsigned>(record), err != nullptr ? err : "");
        return -1;
    }
    return 0;
}

/**
 * Record run_completion on the given stream.
 *
 * Optionally also signals via host buffer write.
 *
 * @param[in] stream_ Stream that records run_completion
 * @param[in] trigger_write_kernel When true, also write the host completion flag before the record
 * @return 0 when cuEventRecord succeeds
 * @return -1 when cuEventRecord fails. The previous record of run_completion stays in place.
 */
int PhyChannel::signalRunCompletionEvent(cudaStream_t stream_, bool trigger_write_kernel)
{
    setCtx();

    if(trigger_write_kernel){
        launch_kernel_write(kernel_write_func_, stream_, reinterpret_cast<uint32_t*>(channel_complete_h->addr()), 1);
    }

    const CUresult record = cuEventRecord(run_completion, stream_);
    if(record != CUDA_SUCCESS)
    {
        const char* err = nullptr;
        cuGetErrorString(record, &err);
        NVLOGE_FMT(TAG, AERIAL_CUDA_API_EVENT, "cuEventRecord(run_completion) failed: {} ({})",
                   static_cast<unsigned>(record), err != nullptr ? err : "");
        return -1;
    }
    return 0;
}

//Block a CPU thread until run completion
int PhyChannel::waitRunCompletion(int wait_ns)
{
    t_ns          threshold_t(wait_ns), start_t = Time::nowNs();
    PhyDriverCtx* pdctx = StaticConversion<PhyDriverCtx>(pdh).get();

    if(!isActive())
        return -1;

    while(ACCESS_ONCE(*((uint32_t*)channel_complete_h->addr())) == 0)
    {
        if(Time::nowNs() - start_t > threshold_t)
        {
            NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "ERROR: {} Object {} Cell {} waiting for GPU task more than {} ns",
                channel_name.c_str(), getId(), cell_id, wait_ns);
            return -1;
        }
    }

    return 0;
}

int PhyChannel::waitRunCompletionEvent()
{
    return waitEvent(run_completion);
}

//Returns 1 if run completion event has been triggered
int PhyChannel::waitRunCompletionEventNonBlocking()
{
    return waitEventNonBlocking(run_completion);
}

//Block a GPU stream until run completion (using wait kernel).
//Uses the caller's CUfunction and stream, not the channel's own context.
int PhyChannel::waitRunCompletionGPU(CUfunction wait_eq_func, cudaStream_t stream_)
{
    launch_kernel_wait_eq(wait_eq_func, stream_, reinterpret_cast<uint32_t*>(channel_complete_gdr->addrd()), 1);
    return 0;
}

//Block a GPU stream until run completion (using event)
int PhyChannel::waitRunCompletionGPUEvent(cudaStream_t stream_, MpsCtx * mpsCtx_)
{
    mpsCtx_->setCtx();
    MemtraceDisableScope md;
    CUDA_DRIVER_CHECK(cuStreamWaitEvent(stream_, run_completion, CU_EVENT_WAIT_DEFAULT));
    return 0;
}

int PhyChannel::reserve(uint8_t * _buf_d, uint8_t * _buf_h, size_t _buf_sz)
{
    PhyDriverCtx* pdctx = StaticConversion<PhyDriverCtx>(pdh).get();
    int ret = 0;

    if(_buf_sz == 0 || _buf_d == nullptr) //_buf_h is just for debug purposes
    {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Error reserving obj {}: invalid params", getId());
        ret = EINVAL;
        goto exit;
    }

    // Atomically check if already active and set to active if not
    // exchange() returns the old value and sets the new value atomically
    if(active.exchange(true) == true)
    {
        ret = -1;  // Was already active, cannot reserve
    }

    if(ret == 0)
    {
        buf_d = _buf_d;
        buf_h = _buf_h;
        buf_sz = _buf_sz;
    }
exit:
    return ret;
}

int PhyChannel::reserve(uint8_t * _buf_d, size_t _buf_sz, cuphy::tensor_device* _tx_tensor)
{
    PhyDriverCtx* pdctx = StaticConversion<PhyDriverCtx>(pdh).get();
    int           ret   = 0;

    if(_buf_sz == 0 || _buf_d == nullptr || _tx_tensor == nullptr)
    {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Error reserving obj {}: invalid params", getId());
        ret = EINVAL;
        goto exit;
    }

    // Atomically check if already active and set to active if not
    // exchange() returns the old value and sets the new value atomically
    if(active.exchange(true) == true)
    {
        ret = -1;  // Was already active, cannot reserve
    }

    if(ret == 0)
    {
        buf_sz      = _buf_sz;
        buf_d       = _buf_d;
        tx_tensor   = _tx_tensor;
    }

exit:
    return ret;
}

int PhyChannel::reserveCellGroup()
{
    PhyDriverCtx* pdctx = StaticConversion<PhyDriverCtx>(pdh).get();
    int ret = 0;

    // Atomically check if already active and set to active if not
    // exchange() returns the old value and sets the new value atomically
    if(active.exchange(true) == true)
    {
        ret = -1;  // Was already active, cannot reserve
    }

exit:
    return ret;
}


int PhyChannel::release()
{
    active = false;
    setup_status = CH_SETUP_NOT_DONE;
    run_status = CH_RUN_NOT_DONE;
    return 0;
}

float PhyChannel::getGPUSetupTime() {
    return 1000.0f * GetCudaEventElapsedTime(start_setup, end_setup, __func__, getId());
}

float PhyChannel::getGPURunTime() {
    return 1000.0f * GetCudaEventElapsedTime(start_run, end_run, __func__, getId());
}


void PhyChannel::printGpuMemoryFootprint() {
    if (pCuphyTracker) {
        // TODO
        // cuphyMf.printGpuMemoryFootprint();
        //pCuphyTracker->printMemoryFootprint(); // for stdout
        // Can expand as needed
    }
}

void PhyChannel::updateMemoryTracker() {
    if (pCuphyTracker) {
        // TODO
        // cuphyMf.addGpuRegularSize(pCuphyTracker->getGpuRegularSize());
        //FIXME can easily expand to track host pinned memory etc.
    }
}

size_t PhyChannel::getGpuMemoryFootprint() {
    return (pCuphyTracker) ? pCuphyTracker->getGpuRegularSize() : 0;
}

void PhyChannel::checkPhyChannelObjCreationError(cuphyStatus_t errorStatus, const std::string& phyChannelName)
{    
    MemtraceDisableScope md;
    std::string error_msg;
    if(errorStatus != CUPHY_STATUS_SUCCESS)
    {
        switch(errorStatus)
        {
            case CUPHY_STATUS_INTERNAL_ERROR:
                error_msg = phyChannelName + " returned CUPHY_STATUS_INTERNAL_ERROR";
                PHYDRIVER_THROW_EXCEPTIONS(-1, error_msg);
                break;
            case CUPHY_STATUS_NOT_SUPPORTED:
                error_msg = phyChannelName + " returned CUPHY_STATUS_NOT_SUPPORTED";
                PHYDRIVER_THROW_EXCEPTIONS(-1, error_msg);
                break;
            case CUPHY_STATUS_INVALID_ARGUMENT:
                error_msg = phyChannelName + " returned CUPHY_STATUS_INVALID_ARGUMENT";
                PHYDRIVER_THROW_EXCEPTIONS(-1, error_msg);
                break;
            case CUPHY_STATUS_ARCH_MISMATCH:
                error_msg = phyChannelName + " returned CUPHY_STATUS_ARCH_MISMATCH";
                PHYDRIVER_THROW_EXCEPTIONS(-1, error_msg);
                break;
            case CUPHY_STATUS_ALLOC_FAILED:
                error_msg = phyChannelName + " returned CUPHY_STATUS_ALLOC_FAILED";
                PHYDRIVER_THROW_EXCEPTIONS(-1, error_msg);
                break;
            case CUPHY_STATUS_SIZE_MISMATCH:
                error_msg = phyChannelName + " returned CUPHY_STATUS_SIZE_MISMATCH";
                PHYDRIVER_THROW_EXCEPTIONS(-1, error_msg);
                break;
            case CUPHY_STATUS_MEMCPY_ERROR:
                error_msg = phyChannelName + " returned CUPHY_STATUS_MEMCPY_ERROR";
                PHYDRIVER_THROW_EXCEPTIONS(-1, error_msg);
                break;
            case CUPHY_STATUS_INVALID_CONVERSION:
                error_msg = phyChannelName + " returned CUPHY_STATUS_INVALID_CONVERSION";
                PHYDRIVER_THROW_EXCEPTIONS(-1, error_msg);
                break;
            case CUPHY_STATUS_UNSUPPORTED_TYPE:
                error_msg = phyChannelName + " returned CUPHY_STATUS_UNSUPPORTED_TYPE";
                PHYDRIVER_THROW_EXCEPTIONS(-1, error_msg);
                break;
            case CUPHY_STATUS_UNSUPPORTED_LAYOUT:
                error_msg = phyChannelName + " returned CUPHY_STATUS_UNSUPPORTED_LAYOUT";
                PHYDRIVER_THROW_EXCEPTIONS(-1, error_msg);
                break;
            case CUPHY_STATUS_UNSUPPORTED_CONFIG:
                error_msg = phyChannelName + " returned CUPHY_STATUS_UNSUPPORTED_CONFIG";
                PHYDRIVER_THROW_EXCEPTIONS(-1, error_msg);
                break;
            case CUPHY_STATUS_UNSUPPORTED_ALIGNMENT:
                error_msg = phyChannelName + " returned CUPHY_STATUS_UNSUPPORTED_ALIGNMENT";
                PHYDRIVER_THROW_EXCEPTIONS(-1, error_msg);
                break;
            case CUPHY_STATUS_VALUE_OUT_OF_RANGE:
                error_msg = phyChannelName + " returned CUPHY_STATUS_VALUE_OUT_OF_RANGE";
                PHYDRIVER_THROW_EXCEPTIONS(-1, error_msg);
                break;
            case CUPHY_STATUS_UNSUPPORTED_RANK:
                error_msg = phyChannelName + " returned CUPHY_STATUS_UNSUPPORTED_RANK";
                PHYDRIVER_THROW_EXCEPTIONS(-1, error_msg);
                break;
            default:
                error_msg = phyChannelName + " returned CUPHY_STATUS_UNKNOWN";
                PHYDRIVER_THROW_EXCEPTIONS(-1, error_msg);
                break;
       }       
    }    
}

//redundant change
slot_command_api::pm_group* PhyChannel::getPmGroup()
{
    return aggr_slot_params->cgcmd->get_pm_group();
}
