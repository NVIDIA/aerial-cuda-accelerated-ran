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

#include <string>
#include "cuphy_api.h"
#include "cuphy_internal.h"
#include "cuphy.hpp"
#include "bfw_tx.hpp"
#include "bfc/bfw_module.hpp"
#include <span>
#include <algorithm>
#include <unordered_set>

BfwTx::BfwTx(cuphyBfwStatPrms_t const* pStatPrm,
             cudaStream_t cuStrm)
:   m_bundleSize((2 * pStatPrm->compressBitwidth * pStatPrm->nMaxGnbAnt + 7)/8 + 1 + 2),
    m_bundleSizeRun(0),
    m_LinearAlloc(getBufferSize(pStatPrm), &m_memoryFootprint),
    m_compressBitwidth(pStatPrm->compressBitwidth),
    m_nMaxGnbAnt(pStatPrm->nMaxGnbAnt),
    m_cuStrm(cuStrm),
    m_batchedMemcpyHelperD2H(pStatPrm->nMaxUeGrps * getNoOfMemcopies(),
                          batchedMemcpySrcHint::srcIsDevice, 
                          batchedMemcpyDstHint::dstIsHost, 
                          (BFW_TX_USE_BATCHED_MEMCPY == 1) && (pStatPrm->enableBatchedMemcpy == 1)),
    m_useKernelCopy(pStatPrm->useKernelCopy == 1)                          
{   
    // update static parameter field that points to the cuphyMemoryFootprintTracker object for this channel
    pStatPrm->pOutInfo->pMemoryFootprint = &m_memoryFootprint;

    const bool enableLegacyBatchedMemcpy =
        (BFW_TX_USE_BATCHED_MEMCPY == 1) && (pStatPrm->enableBatchedMemcpy == 1);
    m_bfwModule = createBfwModule(*pStatPrm,
                                  &m_memoryFootprint,
                                  reinterpret_cast<CUstream>(cuStrm),
                                  enableLegacyBatchedMemcpy);
    if(m_bfwModule == nullptr)
    {
        throw std::runtime_error("BFW module creation failed");
    }
    // All per-slot output-pointer storage is reserved at creation time.
    m_bfwComppVec.reserve(pStatPrm->nMaxUeGrps);

    m_debugOutputFlag = false;
    if(nullptr != pStatPrm->pStatDbg)
    {
        if(pStatPrm->pStatDbg->pOutFileName != nullptr)
        {
            m_debugOutputFlag = true;
            m_outHdf5File     = hdf5hpp::hdf5_file::open(pStatPrm->pStatDbg->pOutFileName);
        }
    }

    // print memory info
    if (PRINT_GPU_MEMORY_CUPHY_CHANNEL == 1) 
    {
        m_memoryFootprint.printMemoryFootprint(this, "BFW");
    }
}

uint32_t BfwTx::activeMlEntries() const noexcept
{
    return m_bfwModule->activeEntries();
}

size_t BfwTx::getBufferSize(cuphyBfwStatPrms_t const* pStatPrms)
{
    size_t nBytesBuffer = 0;
    size_t nMaxBytesPerLayer = 0;
    nMaxBytesPerLayer += static_cast<uint32_t>(m_bundleSize * pStatPrms->nMaxPrbGrps);
    nMaxBytesPerLayer += LINEAR_ALLOC_PAD_BYTES; // TODO: is the extra padding for alignment needed here?
    nBytesBuffer += nMaxBytesPerLayer * pStatPrms->nMaxTotalLayers;
    return nBytesBuffer;
}

const void* BfwTx::getMemoryTracker()
{
    return &m_memoryFootprint;
}

BfwTx::~BfwTx() = default;

cuphyStatus_t BfwTx::setup(cuphyBfwDynPrms_t* pDynPrms)
{
    PUSH_RANGE("cuphySetupBfwTx", 1);
    m_pDynPrms = pDynPrms;

    // Check output buffer
    uint8_t** bfw_coef_out_buffers = pDynPrms->pDataOut->pBfwCoef;
    cudaPointerAttributes attr;
    CUDA_CHECK_EXCEPTION(cudaPointerGetAttributes(&attr, *bfw_coef_out_buffers));
    if(attr.type == cudaMemoryTypeUnregistered)
    {
        NVLOGE_FMT(NVLOG_BFW, AERIAL_CUPHY_EVENT, "pDataOut->pBfwCoef is an unregistered pointer");
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }
    m_hostOutputBuffer = ((attr.type == cudaMemoryTypeManaged) || (attr.type == cudaMemoryTypeHost));

    cuphyBfwDynPrm_t const& dynPrm = *(pDynPrms->pDynPrm);
    m_cuStrm = pDynPrms->cuStream;

    m_LinearAlloc.reset();

    // Determine runtime bundle size based on whether beam IDs are present in this run.
    // Assumption: all or none of the bundles include beam IDs; check a single UE group.
    bool beamsPacked = false;
    if (dynPrm.nUeGrps > 0) {
        beamsPacked = (dynPrm.pUeGrpPrms[0].beamIdOffset >= 0);
    }
    m_bundleSizeRun = static_cast<size_t>((2 * m_compressBitwidth * m_nMaxGnbAnt + 7) / 8 + 1 + (beamsPacked ? 2 : 0));

    if(m_hostOutputBuffer)
    {
        m_bfwComppVec.resize(dynPrm.nUeGrps);
        bfw_coef_out_buffers = m_bfwComppVec.data();
        for (int i=0; i < dynPrm.nUeGrps; i++)
        {
            cuphyBfwUeGrpPrm_t const& ueGrpPrm = dynPrm.pUeGrpPrms[i];
            size_t nBytes = m_bundleSize * ueGrpPrm.nPrbGrp * ueGrpPrm.nBfLayers;
            m_bfwComppVec[i] = static_cast<uint8_t*>(m_LinearAlloc.alloc(static_cast<uint32_t>(nBytes)));
        }
    }


    const BfwModuleSetup moduleSetup{
        .group_count = dynPrm.nUeGrps,
        .groups = dynPrm.pUeGrpPrms,
        .channel_estimates = pDynPrms->pDataIn->pChEstInfo,
        .channel_estimate_count = pDynPrms->pDataIn->nChEstInfo,
        .output_buffers = bfw_coef_out_buffers,
        .proc_mode_bmsk = pDynPrms->procModeBmsk,
        .stream = reinterpret_cast<CUstream>(m_cuStrm)};
    const cuphyStatus_t moduleStatus = m_bfwModule->setup(moduleSetup);
    if(moduleStatus != CUPHY_STATUS_SUCCESS)
    {
        NVLOGE_FMT(NVLOG_BFW, AERIAL_CUPHY_EVENT, "{} BFW setup failed: {}",
                   m_bfwModule->name(), m_bfwModule->lastError());
        if(pDynPrms->pStatusOut != nullptr)
        {
            pDynPrms->pStatusOut->status =
                cuphyBfwStatusType_t::CUPHY_BFW_STATUS_COEF_COMP_SETUP_ERROR;
            pDynPrms->pStatusOut->ueIdx = MAX_UINT16;
            pDynPrms->pStatusOut->cellPrmStatIdx = MAX_UINT16;
        }
        POP_RANGE
        return moduleStatus;
    }
    POP_RANGE
    return CUPHY_STATUS_SUCCESS;
}

cuphyStatus_t BfwTx::run(uint64_t /*procModeBmsk*/)
{
    PUSH_RANGE("cuphyRunBfwTx", 1);
    cuphyStatus_t status = CUPHY_STATUS_SUCCESS;

    const cuphyStatus_t moduleStatus =
        m_bfwModule->enqueue(reinterpret_cast<CUstream>(m_cuStrm));
    if(moduleStatus != CUPHY_STATUS_SUCCESS)
    {
        NVLOGE_FMT(NVLOG_BFW, AERIAL_CUPHY_EVENT, "{} BFW execution failed: {}",
                   m_bfwModule->name(), m_bfwModule->lastError());
        POP_RANGE
        return moduleStatus;
    }
    if(m_hostOutputBuffer)
    {
        if(m_useKernelCopy)
        {
            for(int i = 0; i < m_bfwComppVec.size(); i++)
            {
                uint8_t* pBfwCoef = m_pDynPrms->pDataOut->pBfwCoef[i];
                cuphyBfwUeGrpPrm_t const& ueGrpPrm = m_pDynPrms->pDynPrm->pUeGrpPrms[i];
                std::size_t nCompressBytes = static_cast<std::size_t>(m_bundleSizeRun) * ueGrpPrm.nPrbGrp * ueGrpPrm.nBfLayers;
                cuphyStatus_t st = cuphylaunchKernelCopy(static_cast<void*>(m_bfwComppVec[i]),
                                                        static_cast<void*>(pBfwCoef),
                                                        nCompressBytes,
                                                        cudaMemcpyDeviceToHost,
                                                        m_cuStrm);
                if(st != CUPHY_STATUS_SUCCESS)
                {
                    NVLOGE_FMT(NVLOG_BFW, AERIAL_CUPHY_EVENT, "Kernel copy for UE group {} failed with status {}", i, st);
                    status = st;
                }
            }    
        }
        else
        {
            m_batchedMemcpyHelperD2H.reset(); // reset for upcoming batch of updateMemcpy calls

            for(int i = 0; i < m_bfwComppVec.size(); i++)
            {
                uint8_t* pBfwCoef = m_pDynPrms->pDataOut->pBfwCoef[i];
                cuphyBfwUeGrpPrm_t const& ueGrpPrm = m_pDynPrms->pDynPrm->pUeGrpPrms[i];
                uint32_t nCompressBytes = static_cast<uint32_t>(m_bundleSizeRun * ueGrpPrm.nPrbGrp * ueGrpPrm.nBfLayers);
                m_batchedMemcpyHelperD2H.updateMemcpy(pBfwCoef, m_bfwComppVec[i], nCompressBytes, cudaMemcpyDeviceToHost, m_cuStrm);
            }
    
            // Launch all batched copies
            status = m_batchedMemcpyHelperD2H.launchBatchedMemcpy(m_cuStrm);
            if(status != CUPHY_STATUS_SUCCESS)
            {
                NVLOGE_FMT(NVLOG_BFW, AERIAL_CUPHY_EVENT, "Launching batched memcpy for BFW returned an error");
            }    
        }
    }
    
    POP_RANGE
    return status;
}

template <fmtlog::LogLevel log_level>
void BfwTx::printStaticApiPrms(cuphyBfwStatPrms_t const* pStaticPrms)
{
    NVLOG_FMT(log_level, NVLOG_BFW,"============={}=============",__FUNCTION__);
    NVLOG_FMT(log_level, NVLOG_BFW,"lambda: {}", pStaticPrms->lambda);
    NVLOG_FMT(log_level, NVLOG_BFW,"nMaxUeGrps: {}", pStaticPrms->nMaxUeGrps);
    NVLOG_FMT(log_level, NVLOG_BFW,"nMaxTotalLayers: {}", pStaticPrms->nMaxTotalLayers);
    NVLOG_FMT(log_level, NVLOG_BFW,"compressBitwidth: {}", pStaticPrms->compressBitwidth);
    NVLOG_FMT(log_level, NVLOG_BFW,"nMaxPrbGrps: {}",pStaticPrms->nMaxPrbGrps);
    NVLOG_FMT(log_level, NVLOG_BFW,"nMaxGnbAnt: {}", pStaticPrms->nMaxGnbAnt);
    NVLOG_FMT(log_level, NVLOG_BFW,"beta: {}", pStaticPrms->beta);
    NVLOG_FMT(log_level, NVLOG_BFW,"bfwPowerNormAlg_selector: {}", pStaticPrms->bfwPowerNormAlg_selector);

    NVLOG_FMT(log_level, NVLOG_BFW,"===============================================\n");
}

template <fmtlog::LogLevel log_level>
void BfwTx::printDynApiPrms(cuphyBfwDynPrms_t const* pDynPrms)
{
    NVLOG_FMT(log_level, NVLOG_BFW,"==============={}=================",__FUNCTION__);
    NVLOG_FMT(log_level, NVLOG_BFW,"procModeBmsk: {}", pDynPrms->procModeBmsk);

    cuphyBfwUeGrpPrm_t const* pUeGrpPrms = pDynPrms->pDynPrm->pUeGrpPrms;
    uint16_t                  nUeGrps    = pDynPrms->pDynPrm->nUeGrps;
    NVLOG_FMT(log_level, NVLOG_BFW,"nUeGrps: {}", nUeGrps);
    NVLOG_FMT(log_level, NVLOG_BFW,"===============================================");
    for (uint16_t ueGrpIdx = 0 ; ueGrpIdx < nUeGrps; ueGrpIdx++)
    {
        NVLOG_FMT(log_level, NVLOG_BFW,"-->ueGrp[{}]", ueGrpIdx);
        NVLOG_FMT(log_level, NVLOG_BFW,"startPrb: {}", pUeGrpPrms[ueGrpIdx].startPrb);
        NVLOG_FMT(log_level, NVLOG_BFW,"bfwPrbGrpSize: {}", pUeGrpPrms[ueGrpIdx].bfwPrbGrpSize);
        NVLOG_FMT(log_level, NVLOG_BFW,"nPrbGrp: {}", pUeGrpPrms[ueGrpIdx].nPrbGrp);
        NVLOG_FMT(log_level, NVLOG_BFW,"nRxAnt: {}", pUeGrpPrms[ueGrpIdx].nRxAnt);
        NVLOG_FMT(log_level, NVLOG_BFW,"nBfLayers: {}", pUeGrpPrms[ueGrpIdx].nBfLayers);
        NVLOG_FMT(log_level, NVLOG_BFW,"coefBufIdx: {}", pUeGrpPrms[ueGrpIdx].coefBufIdx);
        for(int layerIdx = 0; layerIdx < pUeGrpPrms[ueGrpIdx].nBfLayers; ++layerIdx)
        {
            NVLOG_FMT(log_level, NVLOG_BFW,"chEstInfoBufIdx[{}]: {}", layerIdx, pUeGrpPrms[ueGrpIdx].pBfLayerPrm[layerIdx].chEstInfoBufIdx);
            NVLOG_FMT(log_level, NVLOG_BFW,"ueLayerIndex[{}]: {}", layerIdx, pUeGrpPrms[ueGrpIdx].pBfLayerPrm[layerIdx].ueLayerIndex);
        }
    }
    NVLOG_FMT(log_level, NVLOG_BFW,"===============================================");
}

void BfwTx::writeDbgBufSynch(cudaStream_t cuStream)
{
    if(m_debugOutputFlag)
    {
        using cpuCuPhyBufU32_t = cuphy::buffer<uint32_t, cuphy::pinned_alloc>;
        using cpuCuPhyBufInt_t = cuphy::buffer<int, cuphy::pinned_alloc>;

        // init ueGrp paramaters:
        uint16_t nUeGrps = m_pDynPrms->pDynPrm->nUeGrps;
        uint16_t maxNumLayersPerUeGrp = 16;
        cpuCuPhyBufU32_t  startPrb   = std::move(cuphy::buffer<uint32_t, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufU32_t  nPrbGrp    = std::move(cuphy::buffer<uint32_t, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufU32_t  nRxAnt     = std::move(cuphy::buffer<uint32_t, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufU32_t  nBfLayers  = std::move(cuphy::buffer<uint32_t, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufU32_t  coefBufIdx = std::move(cuphy::buffer<uint32_t, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufInt_t  chEstInfoBufIdx0 = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufInt_t  chEstInfoBufIdx1 = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufInt_t  chEstInfoBufIdx2 = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufInt_t  chEstInfoBufIdx3 = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufInt_t  chEstInfoBufIdx4 = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufInt_t  chEstInfoBufIdx5 = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufInt_t  chEstInfoBufIdx6 = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufInt_t  chEstInfoBufIdx7 = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufInt_t  chEstInfoBufIdx8 = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufInt_t  chEstInfoBufIdx9 = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufInt_t  chEstInfoBufIdx10 = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufInt_t  chEstInfoBufIdx11 = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufInt_t  chEstInfoBufIdx12 = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufInt_t  chEstInfoBufIdx13 = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufInt_t  chEstInfoBufIdx14 = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufInt_t  chEstInfoBufIdx15 = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufInt_t  ueLayerIndex0 = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufInt_t  ueLayerIndex1 = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufInt_t  ueLayerIndex2 = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufInt_t  ueLayerIndex3 = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufInt_t  ueLayerIndex4 = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufInt_t  ueLayerIndex5 = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufInt_t  ueLayerIndex6 = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufInt_t  ueLayerIndex7 = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufInt_t  ueLayerIndex8 = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufInt_t  ueLayerIndex9 = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufInt_t  ueLayerIndex10 = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufInt_t  ueLayerIndex11 = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufInt_t  ueLayerIndex12 = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufInt_t  ueLayerIndex13 = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufInt_t  ueLayerIndex14 = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(nUeGrps));
        cpuCuPhyBufInt_t  ueLayerIndex15 = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(nUeGrps));

        // copy ueGrp paramaters:
        cuphyBfwUeGrpPrm_t const* pUeGrpPrms = m_pDynPrms->pDynPrm->pUeGrpPrms;
        for(int ueGrpIdx = 0; ueGrpIdx < nUeGrps; ++ueGrpIdx)
        {
            startPrb[ueGrpIdx] = pUeGrpPrms[ueGrpIdx].startPrb;
            nPrbGrp[ueGrpIdx] = pUeGrpPrms[ueGrpIdx].nPrbGrp;
            nRxAnt[ueGrpIdx] = pUeGrpPrms[ueGrpIdx].nRxAnt;
            nBfLayers[ueGrpIdx] = pUeGrpPrms[ueGrpIdx].nBfLayers;
            coefBufIdx[ueGrpIdx] = pUeGrpPrms[ueGrpIdx].coefBufIdx;

            // Preserve the legacy 16 columns while retaining every native layer.
            const auto scratchLayers = std::max<uint16_t>(maxNumLayersPerUeGrp, pUeGrpPrms[ueGrpIdx].nBfLayers);
            cpuCuPhyBufInt_t ueGrpChEstInfoBufIdxs = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(scratchLayers));
            cpuCuPhyBufInt_t ueGrpChEstUeLayerIdxs = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(scratchLayers));

            for(int layerIdx = 0; layerIdx < maxNumLayersPerUeGrp; ++layerIdx)
            {
                ueGrpChEstInfoBufIdxs[layerIdx] = -1;
                ueGrpChEstUeLayerIdxs[layerIdx] = -1;
            }
            for(int layerIdx = 0; layerIdx < pUeGrpPrms[ueGrpIdx].nBfLayers; ++layerIdx)
            {
                ueGrpChEstInfoBufIdxs[layerIdx] = pUeGrpPrms[ueGrpIdx].pBfLayerPrm[layerIdx].chEstInfoBufIdx;
                ueGrpChEstUeLayerIdxs[layerIdx] = pUeGrpPrms[ueGrpIdx].pBfLayerPrm[layerIdx].ueLayerIndex;
            }
            // Keep the complete native mapping alongside the legacy 16-column schema.
            const auto bufferName = fmt::format("ueGrpChEstInfoBufIdx{}", ueGrpIdx);
            const auto layerName = fmt::format("ueGrpChEstUeLayerIdx{}", ueGrpIdx);
            cuphy::write_HDF5_dataset(m_outHdf5File, bufferName.c_str(), CUPHY_R_32I,
                                     pUeGrpPrms[ueGrpIdx].nBfLayers, ueGrpChEstInfoBufIdxs.addr());
            cuphy::write_HDF5_dataset(m_outHdf5File, layerName.c_str(), CUPHY_R_32I,
                                     pUeGrpPrms[ueGrpIdx].nBfLayers, ueGrpChEstUeLayerIdxs.addr());
            chEstInfoBufIdx0[ueGrpIdx] = ueGrpChEstInfoBufIdxs[0];
            chEstInfoBufIdx1[ueGrpIdx] = ueGrpChEstInfoBufIdxs[1];
            chEstInfoBufIdx2[ueGrpIdx] = ueGrpChEstInfoBufIdxs[2];
            chEstInfoBufIdx3[ueGrpIdx] = ueGrpChEstInfoBufIdxs[3];
            chEstInfoBufIdx4[ueGrpIdx] = ueGrpChEstInfoBufIdxs[4];
            chEstInfoBufIdx5[ueGrpIdx] = ueGrpChEstInfoBufIdxs[5];
            chEstInfoBufIdx6[ueGrpIdx] = ueGrpChEstInfoBufIdxs[6];
            chEstInfoBufIdx7[ueGrpIdx] = ueGrpChEstInfoBufIdxs[7];
            chEstInfoBufIdx8[ueGrpIdx] = ueGrpChEstInfoBufIdxs[8];
            chEstInfoBufIdx9[ueGrpIdx] = ueGrpChEstInfoBufIdxs[9];
            chEstInfoBufIdx10[ueGrpIdx] = ueGrpChEstInfoBufIdxs[10];
            chEstInfoBufIdx11[ueGrpIdx] = ueGrpChEstInfoBufIdxs[11];
            chEstInfoBufIdx12[ueGrpIdx] = ueGrpChEstInfoBufIdxs[12];
            chEstInfoBufIdx13[ueGrpIdx] = ueGrpChEstInfoBufIdxs[13];
            chEstInfoBufIdx14[ueGrpIdx] = ueGrpChEstInfoBufIdxs[14];
            chEstInfoBufIdx15[ueGrpIdx] = ueGrpChEstInfoBufIdxs[15];

            ueLayerIndex0[ueGrpIdx] = ueGrpChEstUeLayerIdxs[0];
            ueLayerIndex1[ueGrpIdx] = ueGrpChEstUeLayerIdxs[1];
            ueLayerIndex2[ueGrpIdx] = ueGrpChEstUeLayerIdxs[2];
            ueLayerIndex3[ueGrpIdx] = ueGrpChEstUeLayerIdxs[3];
            ueLayerIndex4[ueGrpIdx] = ueGrpChEstUeLayerIdxs[4];
            ueLayerIndex5[ueGrpIdx] = ueGrpChEstUeLayerIdxs[5];
            ueLayerIndex6[ueGrpIdx] = ueGrpChEstUeLayerIdxs[6];
            ueLayerIndex7[ueGrpIdx] = ueGrpChEstUeLayerIdxs[7];
            ueLayerIndex8[ueGrpIdx] = ueGrpChEstUeLayerIdxs[8];
            ueLayerIndex9[ueGrpIdx] = ueGrpChEstUeLayerIdxs[9];
            ueLayerIndex10[ueGrpIdx] = ueGrpChEstUeLayerIdxs[10];
            ueLayerIndex11[ueGrpIdx] = ueGrpChEstUeLayerIdxs[11];
            ueLayerIndex12[ueGrpIdx] = ueGrpChEstUeLayerIdxs[12];
            ueLayerIndex13[ueGrpIdx] = ueGrpChEstUeLayerIdxs[13];
            ueLayerIndex14[ueGrpIdx] = ueGrpChEstUeLayerIdxs[14];
            ueLayerIndex15[ueGrpIdx] = ueGrpChEstUeLayerIdxs[15];
        }


        // write user grp paramaters to H5:
        cuphy::write_HDF5_dataset(m_outHdf5File, "startPrb", CUPHY_R_32U, nUeGrps, startPrb.addr());
        cuphy::write_HDF5_dataset(m_outHdf5File, "nPrbGrp", CUPHY_R_32U, nUeGrps, nPrbGrp.addr());
        cuphy::write_HDF5_dataset(m_outHdf5File, "nRxAnt", CUPHY_R_32U, nUeGrps, nRxAnt.addr());
        cuphy::write_HDF5_dataset(m_outHdf5File, "nBfLayers", CUPHY_R_32U, nUeGrps, nBfLayers.addr());
        cuphy::write_HDF5_dataset(m_outHdf5File, "coefBufIdx", CUPHY_R_32U, nUeGrps, coefBufIdx.addr());

        cuphy::write_HDF5_dataset(m_outHdf5File, "chEstInfoBufIdx0", CUPHY_R_32I, nUeGrps,    chEstInfoBufIdx0.addr());
        cuphy::write_HDF5_dataset(m_outHdf5File, "chEstInfoBufIdx1", CUPHY_R_32I, nUeGrps,    chEstInfoBufIdx1.addr());
        cuphy::write_HDF5_dataset(m_outHdf5File, "chEstInfoBufIdx2", CUPHY_R_32I, nUeGrps,    chEstInfoBufIdx2.addr());
        cuphy::write_HDF5_dataset(m_outHdf5File, "chEstInfoBufIdx3", CUPHY_R_32I, nUeGrps,    chEstInfoBufIdx3.addr());
        cuphy::write_HDF5_dataset(m_outHdf5File, "chEstInfoBufIdx4", CUPHY_R_32I, nUeGrps,    chEstInfoBufIdx4.addr());
        cuphy::write_HDF5_dataset(m_outHdf5File, "chEstInfoBufIdx5", CUPHY_R_32I, nUeGrps,    chEstInfoBufIdx5.addr());
        cuphy::write_HDF5_dataset(m_outHdf5File, "chEstInfoBufIdx6", CUPHY_R_32I, nUeGrps,    chEstInfoBufIdx6.addr());
        cuphy::write_HDF5_dataset(m_outHdf5File, "chEstInfoBufIdx7", CUPHY_R_32I, nUeGrps,    chEstInfoBufIdx7.addr());
        cuphy::write_HDF5_dataset(m_outHdf5File, "chEstInfoBufIdx8", CUPHY_R_32I, nUeGrps,    chEstInfoBufIdx8.addr());
        cuphy::write_HDF5_dataset(m_outHdf5File, "chEstInfoBufIdx9", CUPHY_R_32I, nUeGrps,    chEstInfoBufIdx9.addr());
        cuphy::write_HDF5_dataset(m_outHdf5File, "chEstInfoBufIdx10", CUPHY_R_32I, nUeGrps,    chEstInfoBufIdx10.addr());
        cuphy::write_HDF5_dataset(m_outHdf5File, "chEstInfoBufIdx11", CUPHY_R_32I, nUeGrps,    chEstInfoBufIdx11.addr());
        cuphy::write_HDF5_dataset(m_outHdf5File, "chEstInfoBufIdx12", CUPHY_R_32I, nUeGrps,    chEstInfoBufIdx12.addr());
        cuphy::write_HDF5_dataset(m_outHdf5File, "chEstInfoBufIdx13", CUPHY_R_32I, nUeGrps,    chEstInfoBufIdx13.addr());
        cuphy::write_HDF5_dataset(m_outHdf5File, "chEstInfoBufIdx14", CUPHY_R_32I, nUeGrps,    chEstInfoBufIdx14.addr());
        cuphy::write_HDF5_dataset(m_outHdf5File, "chEstInfoBufIdx15", CUPHY_R_32I, nUeGrps,    chEstInfoBufIdx15.addr());

        cuphy::write_HDF5_dataset(m_outHdf5File, "ueLayerIndex0", CUPHY_R_32I, nUeGrps,    ueLayerIndex0.addr());
        cuphy::write_HDF5_dataset(m_outHdf5File, "ueLayerIndex1", CUPHY_R_32I, nUeGrps,    ueLayerIndex1.addr());
        cuphy::write_HDF5_dataset(m_outHdf5File, "ueLayerIndex2", CUPHY_R_32I, nUeGrps,    ueLayerIndex2.addr());
        cuphy::write_HDF5_dataset(m_outHdf5File, "ueLayerIndex3", CUPHY_R_32I, nUeGrps,    ueLayerIndex3.addr());
        cuphy::write_HDF5_dataset(m_outHdf5File, "ueLayerIndex4", CUPHY_R_32I, nUeGrps,    ueLayerIndex4.addr());
        cuphy::write_HDF5_dataset(m_outHdf5File, "ueLayerIndex5", CUPHY_R_32I, nUeGrps,    ueLayerIndex5.addr());
        cuphy::write_HDF5_dataset(m_outHdf5File, "ueLayerIndex6", CUPHY_R_32I, nUeGrps,    ueLayerIndex6.addr());
        cuphy::write_HDF5_dataset(m_outHdf5File, "ueLayerIndex7", CUPHY_R_32I, nUeGrps,    ueLayerIndex7.addr());
        cuphy::write_HDF5_dataset(m_outHdf5File, "ueLayerIndex8", CUPHY_R_32I, nUeGrps,    ueLayerIndex8.addr());
        cuphy::write_HDF5_dataset(m_outHdf5File, "ueLayerIndex9", CUPHY_R_32I, nUeGrps,    ueLayerIndex9.addr());
        cuphy::write_HDF5_dataset(m_outHdf5File, "ueLayerIndex10", CUPHY_R_32I, nUeGrps,    ueLayerIndex10.addr());
        cuphy::write_HDF5_dataset(m_outHdf5File, "ueLayerIndex11", CUPHY_R_32I, nUeGrps,    ueLayerIndex11.addr());
        cuphy::write_HDF5_dataset(m_outHdf5File, "ueLayerIndex12", CUPHY_R_32I, nUeGrps,    ueLayerIndex12.addr());
        cuphy::write_HDF5_dataset(m_outHdf5File, "ueLayerIndex13", CUPHY_R_32I, nUeGrps,    ueLayerIndex13.addr());
        cuphy::write_HDF5_dataset(m_outHdf5File, "ueLayerIndex14", CUPHY_R_32I, nUeGrps,    ueLayerIndex14.addr());
        cuphy::write_HDF5_dataset(m_outHdf5File, "ueLayerIndex15", CUPHY_R_32I, nUeGrps,    ueLayerIndex15.addr());

        // Copy beamforming weights (output) to H5:
        for(int ueGrpIdx = 0; ueGrpIdx < nUeGrps; ++ueGrpIdx)
        {
            cuphyBfwUeGrpPrm_t const& ueGrpPrm = pUeGrpPrms[ueGrpIdx];
            // Use the appropriate buffer based on whether host output buffer is enabled
            uint8_t* pBfwCoefBuf{};
            if(m_hostOutputBuffer && ueGrpIdx < static_cast<int>(m_bfwComppVec.size()))
            {
                pBfwCoefBuf = m_bfwComppVec[ueGrpIdx];
            }
            else
            {
                pBfwCoefBuf = m_pDynPrms->pDataOut->pBfwCoef[ueGrpIdx];
            }
            cuphy::tensor_ref tRefBfwCompCoef;
            tRefBfwCompCoef.desc().set(CUPHY_R_8U, m_bundleSizeRun ? m_bundleSizeRun : m_bundleSize, ueGrpPrm.nPrbGrp, ueGrpPrm.nBfLayers, cuphy::tensor_flags::align_tight);
            cuphyTensorPrm_t tPrmBfwCompCoef;
            tPrmBfwCompCoef.desc  = tRefBfwCompCoef.desc().handle();
            tPrmBfwCompCoef.pAddr = pBfwCoefBuf;
            cuphy::write_HDF5_dataset(m_outHdf5File, tPrmBfwCompCoef, std::string("bfwComp" + std::to_string(ueGrpIdx)).c_str(), cuStream);
        }

        // determine unique chEstInfoBufIdxs
        std::vector<uint16_t> uniqueChestInfoBufIdxs;
        std::unordered_set<uint16_t> uniqueChestInfoBufIdxsSet;
        uint16_t maxChestInfoBufIdx = 0;
        std::span<const cuphyBfwUeGrpPrm_t> ueGrpSpan{pUeGrpPrms,nUeGrps};
        for(auto& ueGrp : ueGrpSpan)
        {
            std::span<cuphyBfwLayerPrm_t> bfLayerSpan{ueGrp.pBfLayerPrm, ueGrp.nBfLayers};
            for(auto& layerPrms : bfLayerSpan)
            {
                uint16_t chEstInfoBufIdx = layerPrms.chEstInfoBufIdx;
                if(chEstInfoBufIdx > maxChestInfoBufIdx)
                {
                    maxChestInfoBufIdx = chEstInfoBufIdx;
                }
                if(uniqueChestInfoBufIdxsSet.insert(chEstInfoBufIdx).second)
                {
                    uniqueChestInfoBufIdxs.emplace_back(chEstInfoBufIdx);
                }
            }
        }

        // save called ChEst buffers and start Prbs:
        cpuCuPhyBufInt_t  chEstBuffsStartPrbGrps = std::move(cuphy::buffer<int, cuphy::pinned_alloc>(maxChestInfoBufIdx + 1));
        std::fill_n(chEstBuffsStartPrbGrps.addr(), maxChestInfoBufIdx, -1);

        for(auto& chestInfoBufIdx : uniqueChestInfoBufIdxs)
        {
            cuphySrsChEstBuffInfo_t chEstInfo = m_pDynPrms->pDataIn->pChEstInfo[chestInfoBufIdx];

            chEstBuffsStartPrbGrps[chestInfoBufIdx] = chEstInfo.startPrbGrp;
            cuphy::write_HDF5_dataset(m_outHdf5File, chEstInfo.tChEstBuffer, std::string("chEstBuff" + std::to_string(chestInfoBufIdx)).c_str(), cuStream);
        }
        cuphy::write_HDF5_dataset(m_outHdf5File, "chEstBuffsStartPrbGrps", CUPHY_R_32I, maxChestInfoBufIdx + 1,  chEstBuffsStartPrbGrps.addr());
    }
}


////////////////////////////////////////////////////////////////////////
// Pipeline API functions

namespace {

cuphyStatus_t createBfwTxImpl(cuphyBfwTxHndl_t* pBfwTxHndl,
                              cuphyBfwStatPrms_t const* pStatPrms,
                              cudaStream_t cuStream)
{
    if(!pBfwTxHndl || !pStatPrms || !cuStream)
    {
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }
    *pBfwTxHndl = nullptr;
    return cuphy::tryCallableAndCatch([&]
    {
        if (pStatPrms->pStatDbg->enableApiLogging) { 
            BfwTx::printStaticApiPrms(pStatPrms);
        }
        *pBfwTxHndl = static_cast<cuphyBfwTxHndl_t>(
            new BfwTx(pStatPrms, cuStream));
    });
}

} // namespace

cuphyStatus_t CUPHYWINAPI cuphyCreateBfwTx(cuphyBfwTxHndl_t* pBfwTxHndl,
                                           cuphyBfwStatPrms_t const* pStatPrms,
                                           cudaStream_t cuStream)
{
    return createBfwTxImpl(pBfwTxHndl, pStatPrms, cuStream);
}

cuphyStatus_t CUPHYWINAPI cuphySetupBfwTx(cuphyBfwTxHndl_t   bfwTxHndl, 
                                          cuphyBfwDynPrms_t* pDynPrms)
{
    if(!bfwTxHndl || !pDynPrms)
    {
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }

    return cuphy::tryCallableAndCatch([&]
    {
        if (pDynPrms->pDynDbg->enableApiLogging) { 
            BfwTx::printDynApiPrms(pDynPrms);
        }
        auto* p = static_cast<BfwTx*>(bfwTxHndl);
        return p->setup(pDynPrms);
    });
 
}

cuphyStatus_t CUPHYWINAPI cuphyRunBfwTx(cuphyBfwTxHndl_t bfwTxHndl, 
                                        uint64_t         procModeBmsk)
{
    if(!bfwTxHndl)
    {
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }
    
    return cuphy::tryCallableAndCatch([&]
    {
        auto* p = static_cast<BfwTx*>(bfwTxHndl);
        return p->run(procModeBmsk);
    });
}

cuphyStatus_t CUPHYWINAPI cuphyDestroyBfwTx(cuphyBfwTxHndl_t bfwTxHndl)
{
    if(!bfwTxHndl)
    {
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }
    auto* p = static_cast<BfwTx*>(bfwTxHndl);
    delete p;

    return CUPHY_STATUS_SUCCESS;
}

 //////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// cuphyWriteDbgBufSynch()

cuphyStatus_t CUPHYWINAPI cuphyWriteDbgBufSynchBfw(cuphyBfwTxHndl_t bfwTxHndl, cudaStream_t cuStream)
{
    if(!bfwTxHndl)
    {
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }

    return cuphy::tryCallableAndCatch([&]
    {
        auto* p = static_cast<BfwTx*>(bfwTxHndl);
        p->writeDbgBufSynch(cuStream);
        //p->printInfo();
    });
}
