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

#define TAG (NVLOG_TAG_BASE_CUPHY_DRIVER + 33) // "DRV.DLBFW"

#include "phychannel.hpp"
#include "cuda_driver_utils/cuda_driver_utils.hpp"
#include "cuphydriver_api.hpp"
#include "context.hpp"
#include "nvlog.hpp"
#include "exceptions.hpp"
#include "phydlbfw_aggr.hpp"
#include "ml_bfw_config_loader.hpp"
#define getName(var)  #var

//#define DLBFW_H5DUMP

PhyDlBfwAggr::PhyDlBfwAggr(
    phydriver_handle _pdh,
    GpuDevice*       _gDev,
    cudaStream_t     _s_channel,
    MpsCtx * _mpsCtx
    ) :
    PhyChannel(_pdh, _gDev, 0, _s_channel, _mpsCtx)
{
    cuphyStatus_t status;
    PhyDriverCtx* pdctx                  = StaticConversion<PhyDriverCtx>(pdh).get();

    mf.init(_pdh, std::string("PhyDlBfw"), sizeof(PhyDlBfwAggr));
    cuphyMf.init(_pdh, std::string("cuphyDlBfwTx"), 0);

    channel_type = slot_command_api::channel_type::BFW; //TODO :Assign DLBFW equivalent
    channel_name.assign("DL_BFW");//TODO :Assign DLBFW equivalent

    data_in.pChEstInfo = (cuphySrsChEstBuffInfo_t*) calloc(slot_command_api::MAX_SRS_CHEST_BUFFERS, sizeof(cuphySrsChEstBuffInfo_t));
    data_in.nChEstInfo = slot_command_api::MAX_SRS_CHEST_BUFFERS;
    for(int i = 0; i < slot_command_api::MAX_SRS_CHEST_BUFFERS; i++)
    {
        #if 0
        dlBfwChEstBuffInfo[i] = std::move(cuphy::tensor_device(nullptr, CUPHY_C_32F, CV_NUM_PRBG, 
                                                        MAX_AP_PER_SLOT_SRS,
                                                        CV_NUM_UE_LAYER, 
                                                        cuphy::tensor_flags::align_tight));
        data_in.pChEstInfo[i].tChEstBuffer.desc = dlBfwChEstBuffInfo[i].desc().handle();
        #endif
        data_in.pChEstInfo[i].tChEstBuffer.pAddr = nullptr;
    }    

    std::memset(&dyn_params, 0, sizeof(cuphyBfwDynPrms_t));

    try
    {
        handle = std::make_unique<cuphyBfwTxHndl_t>();
        mf.addCpuRegularSize(sizeof(cuphyBfwTxHndl_t));

        if(pdctx->isValidation())
            ref_check = true;

    }
    PHYDRIVER_CATCH_THROW_EXCEPTIONS();

};
int PhyDlBfwAggr::createPhyObj()
{
    PhyDriverCtx * pdctx = StaticConversion<PhyDriverCtx>(pdh).get();
    Cell* cell_list[MAX_CELLS_PER_SLOT];
    uint32_t cellCount = 0;
    pdctx->getCellList(cell_list,&cellCount);
    if(cellCount == 0)
        return EINVAL;

    setCtx();

    //TODO : Remove hardcoding and read params from global DBs
    stat_params.lambda = 0;
    stat_params.nMaxGnbAnt = MAX_AP_PER_SLOT_SRS;
    stat_params.nMaxPrbGrps = slot_command_api::MAX_NUM_PRGS_DBF;
    stat_params.nMaxUeGrps = slot_command_api::MAX_PDSCH_UE_GROUPS;
    // BFW per-UE-group MIMO-layer cap is static (cuPHY validates against the same value); see bfc.cu.
    stat_params.nMaxTotalLayers = slot_command_api::MAX_PDSCH_UE_GROUPS * slot_command_api::BFW_COEF_COMP_N_MAX_LAYERS_PER_USER_GRP;
    stat_params.compressBitwidth = 9;
    stat_params.beta = pdctx->get_bfw_beta_prescaler();
    stat_params.bfwPowerNormAlg_selector = pdctx->get_bfw_power_normalization_alg_selector();
    stat_params.useKernelCopy = pdctx->gpuCommEnabledViaCpu() ? 1 : 0;    
    NVLOGD_FMT(TAG, "PhyDlBfwAggr::bfwPowerNormAlg_selector: {}", stat_params.bfwPowerNormAlg_selector);

    stat_params.pDbg = &dlBfwDbgPrms;
    stat_params.pStatDbg = &dlBfwStatDbgPrms;
    stat_params.pOutInfo = &cuphy_tracker;

#ifdef DLBFW_H5DUMP
    //std::string dbg_output_file = std::string("DLBFW_Debug") + std::to_string(id) + std::string(".h5");
    //debugFileH.reset(new hdf5hpp::hdf5_file(hdf5hpp::hdf5_file::create(dbg_output_file.c_str())));
    //stat_params.pDbg->pOutFileName             = dbg_output_file.c_str();
    std::string stat_dbg_output_file = std::string("DLBFW_Stat_Debug") + std::to_string(id) + std::string(".h5");
    debugFileH.reset(new hdf5hpp::hdf5_file(hdf5hpp::hdf5_file::create(stat_dbg_output_file.c_str())));
    stat_params.pStatDbg->pOutFileName             = stat_dbg_output_file.c_str();
    stat_params.pStatDbg->enableApiLogging = 0;
#else
    stat_params.pDbg->pOutFileName = nullptr;
    stat_params.pStatDbg->pOutFileName = nullptr;
    stat_params.pStatDbg->enableApiLogging = 0;
#endif

    stat_params.enableBatchedMemcpy = pdctx->getUseBatchedMemcpy();

    // Startup resolves and validates the optional configuration once. Keep object
    // creation free of file I/O and use the immutable driver-context snapshot.
    const nv::MlBfwConfig& ml_bfw_config = pdctx->getMlBfwConfig();
    const auto graph_mode = pdctx->getEnableDlCuphyGraphs() != 0
        ? nv::DlBfwGraphMode::graph : nv::DlBfwGraphMode::stream;
    const nv::BfwCreationPlan bfw_plan = nv::planBfwCreation(ml_bfw_config, graph_mode);
    stat_params.dlBfwModule = bfw_plan.module;
    stat_params.mlBfw = bfw_plan.apiConfig();

    NVLOGI_FMT(TAG, "DL BFW module selected: {}", bfw_plan.usesMlbf() ? "MLBF" : "rZF");
    if(bfw_plan.usesMlbf())
    {
        NVLOGI_FMT(TAG, "MLBF configuration: model_lib_path={}, batch_capacity={}",
                   bfw_plan.model_library, bfw_plan.batch_capacity);
    }
    const auto status{nv::createDlBfwTx(bfw_plan,
        [&] { return cuphyCreateBfwTx(handle.get(), &stat_params, s_channel); },
        [](const std::string_view library, const std::string_view advice) {
            NVLOGE_FMT(TAG, AERIAL_CUPHY_API_EVENT,
                       "ML-BFW creation failed for model_lib_path='{}'. {}", library, advice);
        })};
    const std::string cuphy_ch_create_name = "cuphyCreateBfwTx";
    checkPhyChannelObjCreationError(status,cuphy_ch_create_name);

    //pCuphyTracker = (const cuphyMemoryFootprint*)cuphyGetMemoryFootprintTrackerPrachRx(handle);
    pCuphyTracker = reinterpret_cast<const cuphyMemoryFootprint*>(stat_params.pOutInfo->pMemoryFootprint);
    //pCuphyTracker->printMemoryFootprint();

    return 0;
}

PhyDlBfwAggr::~PhyDlBfwAggr(){
    if(*handle)
    {
        const cuphyStatus_t status = cuphyDestroyBfwTx(*handle);
        if(status != CUPHY_STATUS_SUCCESS)
        {
            NVLOGE_FMT(TAG, AERIAL_CUPHY_API_EVENT, "Error! cuphyDestroyBfwTx = {}", cuphyGetErrorString(status));
            // PHYDRIVER_THROW_EXCEPTIONS(-1, "cuphyDestroyBfwTx");
        }
    }
};

//TODO :Create equivalent for BFW once available
slot_command_api::bfw_params* PhyDlBfwAggr::getDynParams()
{
    return aggr_slot_params->cgcmd->bfw.get();
}

int PhyDlBfwAggr::setup(std::vector<Cell *>& aggr_cell_list)
{
    PhyDriverCtx* pdctx = StaticConversion<PhyDriverCtx>(pdh).get();
    cuphyStatus_t status;

    setCtx();

    slot_command_api::bfw_params* pparms = getDynParams();
    if(pparms == nullptr)
    {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Error getting Dynamic DLBFW params from Slot Command");
        return -1;
    }


    dyn_params.pDynPrm = &pparms->bfw_dyn_info;
    dyn_params.cuStream = s_channel;
    NVLOGD_FMT(TAG, "DL prevUeGrpChEstInfoBufIdx={}", pparms->prevUeGrpChEstInfoBufIdx);
    for(int i = 0; i < pparms->prevUeGrpChEstInfoBufIdx; i++)
    {
        data_in.pChEstInfo[i].tChEstBuffer.desc =pparms->dataIn.pChEstInfo[i].tChEstBuffer.desc;
        data_in.pChEstInfo[i].tChEstBuffer.pAddr=pparms->dataIn.pChEstInfo[i].tChEstBuffer.pAddr;
        data_in.pChEstInfo[i].startPrbGrp       =pparms->dataIn.pChEstInfo[i].startPrbGrp;
        data_in.pChEstInfo[i].srsPrbGrpSize     =pparms->dataIn.pChEstInfo[i].srsPrbGrpSize;
        data_in.pChEstInfo[i].startValidPrg     =pparms->dataIn.pChEstInfo[i].startValidPrg;
        data_in.pChEstInfo[i].nValidPrg         =pparms->dataIn.pChEstInfo[i].nValidPrg;
    }
    dyn_params.pDataIn = &data_in;
    dyn_params.pDataOut = (pdctx->getFhProxy()->getBfwCPlaneChainingMode() == aerial_fh::BfwCplaneChainingMode::GPU_CHAINING) ? &pparms->dataOutD : &pparms->dataOutH;
    dyn_params.pDynDbg = &dlBfwDynDbgPrms;
    dyn_params.pDynDbg->enableApiLogging=0;
    dyn_params.procModeBmsk=pdctx->getEnableDlCuphyGraphs() ? BFW_PROC_MODE_WITH_GRAPH : BFW_PROC_MODE_NO_GRAPH;
    //TODO : Populate Input and Output buffers
    
    CUDA_DRIVER_CHECK(cuEventRecord(start_setup, s_channel));
    //if(dyn_params_num > 0)
    {
        status = cuphySetupBfwTx(*handle, &dyn_params);
        if(status != CUPHY_STATUS_SUCCESS)
        {
            NVLOGE_FMT(TAG, AERIAL_CUPHY_API_EVENT, "{}:cuphySetupBfwTx(): {}",__FUNCTION__, cuphyGetErrorString(status));
            CUDA_DRIVER_CHECK(cuEventRecord(end_setup, s_channel));
            return -1;
        }
    }
    CUDA_DRIVER_CHECK(cuEventRecord(end_setup, s_channel));
    struct slot_command_api::slot_indication* si = aggr_slot_params->si;
    NVLOGD_FMT(TAG, "DL PhyBfwAggr{} SFN {}.{} setup", this_id, si->sfn_, si->slot_);
    return 0;
}

int PhyDlBfwAggr::run()
{
    cuphyStatus_t status;
    int ret=0;

    CUDA_DRIVER_CHECK(cuEventRecord(start_run, s_channel));
    //if(dyn_params_num > 0)
    if(getSetupStatus() == CH_SETUP_DONE_NO_ERROR)
    {
        PhyDriverCtx* pdctx = StaticConversion<PhyDriverCtx>(pdh).get();
        uint64_t procModeBmsk=pdctx->getEnableDlCuphyGraphs() ? BFW_PROC_MODE_WITH_GRAPH : BFW_PROC_MODE_NO_GRAPH;
        status = cuphyRunBfwTx(*handle,procModeBmsk);
        if (status != CUPHY_STATUS_SUCCESS) {
            NVLOGE_FMT(TAG, AERIAL_CUPHY_API_EVENT, "Error! cuphyRunBfwTx(): {}", cuphyGetErrorString(status));
            ret=-1;
        }
    }
    {
        MemtraceDisableScope md;
        CUDA_DRIVER_CHECK(cuEventRecord(end_run, s_channel));
    }
    struct slot_command_api::slot_indication* si = aggr_slot_params->si;
    NVLOGD_FMT(TAG, "DL PhyBfwAggr{} SFN {}.{} run", this_id, si->sfn_, si->slot_);

    return ret;
}

int PhyDlBfwAggr::callback()
{
    struct slot_command_api::slot_indication* si = aggr_slot_params->si;
    NVLOGD_FMT(TAG,"DLBFW pipeline {} SFN {}.{} callback entered",this_id, si->sfn_, si->slot_);
    return 0;
}


int PhyDlBfwAggr::validate() {
    int ret = 0;
#ifdef DLBFW_H5DUMP
        bool triggerH5Dump = true;
        if(triggerH5Dump)
        {
            NVLOGC_FMT(TAG, "SFN {}.{} Generating H5 Debug DLBFW file {}", aggr_slot_params->si->sfn_, aggr_slot_params->si->slot_, std::to_string(id).c_str());
            auto& stream = s_channel;
            CUDA_DRIVER_CHECK(cuStreamSynchronize(stream));
            cuphyStatus_t debugStatus = cuphyWriteDbgBufSynchBfw(*(handle.get()), stream);
            if(debugStatus != CUPHY_STATUS_SUCCESS)
            {
                NVLOGE_FMT(TAG, AERIAL_CUPHY_API_EVENT, "cuphyWriteDbgBufSynchBfw returned error {}", debugStatus);
                return -1;
            }
            CUDA_DRIVER_CHECK(cuStreamSynchronize(stream));
            debugFileH.get()->close();
            debugFileH.reset();
            EXIT_L1(EXIT_FAILURE);
        }
#endif        
    return ret;
}
