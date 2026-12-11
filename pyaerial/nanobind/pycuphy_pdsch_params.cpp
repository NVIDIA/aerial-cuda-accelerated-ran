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

#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/complex.h>
#include <nanobind/ndarray.h>

#include "cuphy.h"
#include "cuphy.hpp"
#include "cuphy_api.h"
#include "pycuphy_util.hpp"
#include "pycuphy_params.hpp"
#include "pycuphy_csirs_util.hpp"

namespace nb = nanobind;

namespace pycuphy {


void printPdschStatPrms(const cuphyPdschStatPrms_t& statPrms) {

    int nCells = statPrms.nCells;
    printf("======================================\n");
    printf("PDSCH static parameters for %d cells\n", nCells);
    printf("======================================\n");

    // Parameters common across all cells
    printf("read_TB_CRC:           %4d\n", statPrms.read_TB_CRC);
    printf("pipeline_processing_mode :  %4d\n", statPrms.pipeline_processing_mode);
    printf("delayUs :              %4d\n", statPrms.delayUs);
    printf("stream_priority:       %4d\n", statPrms.stream_priority);
    printf("nMaxCellsPerSlot:      %4d\n", statPrms.nMaxCellsPerSlot);
    printf("nMaxUesPerCellGroup:   %4d\n", statPrms.nMaxUesPerCellGroup);
    printf("nMaxCBsPerTB:          %4d\n", statPrms.nMaxCBsPerTB);
    printf("nMaxPrb:               %4u\n", statPrms.nMaxPrb);

    // Cell specific parameters
    printf("PDSCH static parameters for %d cells\n", nCells);
    cuphyCellStatPrm_t* cellStatPrms = statPrms.pCellStatPrms;
    cuphyPdschDbgPrms_t* cellDbgPrms = statPrms.pDbg;
    for (int cellIdx = 0; cellIdx < nCells; cellIdx++) {
        printf("  ------------------------------------\n");
        printf("  Cell %d\n", cellIdx);
        printf("  ------------------------------------\n");
        printf("  phyCellId:      %4d\n", cellStatPrms[cellIdx].phyCellId);
        printf("  nRxAnt:         %4d\n", cellStatPrms[cellIdx].nRxAnt);
        printf("  nTxAnt:         %4d\n", cellStatPrms[cellIdx].nTxAnt);
        printf("  nPrbUlBwp:      %4d\n", cellStatPrms[cellIdx].nPrbUlBwp);
        printf("  nPrbDlBwp:      %4d\n", cellStatPrms[cellIdx].nPrbDlBwp);
        printf("  mu:             %4d\n", cellStatPrms[cellIdx].mu);
        // Debug fields
        if(cellDbgPrms) {
            printf("\n  DBG:\n");
            printf("  pCfgFileName:             %s\n", cellDbgPrms[cellIdx].pCfgFileName);
            printf("  checkTbSize:              %d\n", cellDbgPrms[cellIdx].checkTbSize);
            printf("  refCheck:                 %d\n", cellDbgPrms[cellIdx].refCheck);
            printf("  cfgIdenticalLdpcEncCfgs:  %d\n", cellDbgPrms[cellIdx].cfgIdenticalLdpcEncCfgs);
        }
        printf("\n");
    }
    printf("======================================\n\n");
}


void printPdschDynPrms(const cuphyPdschDynPrms_t& dynPrms) {

    printf("======================================\n");
    printf("\nPDSCH dynamic parameters\n\n");
    printf("======================================\n");

    const cuphyPdschCellGrpDynPrm_t* cellGrpDynPrm = dynPrms.pCellGrpDynPrm;

    printf("procModeBmsk:       %4lu\n", dynPrms.procModeBmsk);

    // PDSCH data input buffers
    if (dynPrms.pDataIn == nullptr)
        printf("pDataIn:      %p\n", dynPrms.pDataIn);
    else {
        printf("pDataIn.pBufferType:   %s\n", (dynPrms.pDataIn->pBufferType == cuphyPdschDataIn_t::CPU_BUFFER) ? "CPU_BUFFER" : "GPU_BUFFER");
        printf("pDataIn.pTbInput:      {");
        for (int i = 0; i <  cellGrpDynPrm->nCells; i++) {
            if (i != 0) printf(", ");
            printf("%p", dynPrms.pDataIn->pTbInput[i]);
        }
        printf("}\n");
    }

    // PDSCH TB-CRC
    if (dynPrms.pTbCRCDataIn == nullptr)
        printf("pTbCRCDataIn:      %p\n", dynPrms.pTbCRCDataIn);
    else {
        printf("pTbCRCDataIn.pBufferType:   %s\n", (dynPrms.pTbCRCDataIn->pBufferType == cuphyPdschDataIn_t::CPU_BUFFER) ? "CPU_BUFFER" : "GPU_BUFFER");
        if (dynPrms.pTbCRCDataIn->pTbInput == nullptr) {
            printf("pTbCRCDataIn.pTbInput:      %p\n", dynPrms.pTbCRCDataIn->pTbInput);
        }
        else {
            printf("pTbCRCDataIn.pTbInput:     {");
            for (int i = 0; i <  cellGrpDynPrm->nCells; i++) {
                if (i != 0) printf(", ");
                printf("%p", dynPrms.pTbCRCDataIn->pTbInput[i]);
            }
            printf("}\n");
        }
    }

    if (dynPrms.pPostFecDataIn == nullptr) {
        printf("pPostFecDataIn:      %p\n", dynPrms.pPostFecDataIn);
    } else {
        printf("pPostFecDataIn: unsupported in pyaerial\n");
    }

    // PDSCH data output buffers
    if (dynPrms.pDataOut == nullptr)
        printf("pDataOut:      %p\n", dynPrms.pDataOut);
    else {
        printf("pDataOut.pTDataTx[i].pAddr:    {"); //TODO could add descriptor info too
        for (int i = 0; i < cellGrpDynPrm->nCells; i++) {
            if (i != 0) printf(", ");
            printf("%p", dynPrms.pDataOut->pTDataTx[i].pAddr);
        }
        printf("}\n");
        printf("\n");
    }

    printPdschCellGrpDynPrms(*cellGrpDynPrm);
    printf("======================================\n\n");
}


void printPdschCellGrpDynPrms(const cuphyPdschCellGrpDynPrm_t& cellGrpDynPrms) {

    // Print information for all cells
    int nCells = cellGrpDynPrms.nCells;
    printf("PDSCH cell group dynamic parameters for %d cells\n", nCells);

    cuphyPdschCellDynPrm_t* pdschCellDynPrms = cellGrpDynPrms.pCellPrms;

    for (int cellId = 0; cellId < nCells; cellId++) {
        printf("  ------------------------------------\n");
        printf("  Cell %d\n", cellId);
        printf("  ------------------------------------\n");

        printf("  cellPrmStatIdx:  %4d\n", pdschCellDynPrms[cellId].cellPrmStatIdx);
        printf("  cellPrmDynIdx:   %4d\n", pdschCellDynPrms[cellId].cellPrmDynIdx);

        printf("  slotNum:         %4d\n", pdschCellDynPrms[cellId].slotNum);
        printf("  nCsiRsPrms:      %4d\n", pdschCellDynPrms[cellId].nCsiRsPrms);
        printf("  csiRsPrmsOffset: %4d\n", pdschCellDynPrms[cellId].csiRsPrmsOffset);
        printf("  testModel:       %4d\n", pdschCellDynPrms[cellId].testModel);

        // NB: pdschStartSym, nPdschSym and dmrsSymLocBmsk may be provided in UE group instead.
        // If so, the values here will be 0.
        printf("  pdschStartSym:   %4d\n", pdschCellDynPrms[cellId].pdschStartSym);
        printf("  nPdschSym:       %4d\n", pdschCellDynPrms[cellId].nPdschSym);
        printf("  dmrsSymLocBmsk:  %4d\n", pdschCellDynPrms[cellId].dmrsSymLocBmsk);
        printf("\n");
    }

    // Print information for all UE groups
    int numUeGrps = cellGrpDynPrms.nUeGrps;
    printf("PDSCH cell group dynamic parameters for %d UE groups\n", numUeGrps);
    cuphyPdschUeGrpPrm_t* ueGrpPrms = cellGrpDynPrms.pUeGrpPrms;

    for (int ueGroupId = 0; ueGroupId < numUeGrps; ueGroupId++) {
        printf("  ------------------------------------\n");
        printf("  UE group %d\n", ueGroupId);
        printf("  ------------------------------------\n");

        printf("  resourceAlloc:   %4d\n", ueGrpPrms[ueGroupId].resourceAlloc);
        uint32_t* rbBitmap = reinterpret_cast<uint32_t*>(ueGrpPrms[ueGroupId].rbBitmap);
        for (int i = 0; i < MAX_RBMASK_UINT32_ELEMENTS && (ueGrpPrms[ueGroupId].resourceAlloc==0); i++) {
            printf(" 0x%X\n",rbBitmap[i]);
        }
        printf("  startPrb:        %4d\n", ueGrpPrms[ueGroupId].startPrb);
        printf("  nPrb:            %4d\n", ueGrpPrms[ueGroupId].nPrb);

        // NB: pdschStartSym, nPdschSym and dmrsSymLocBmsk may be provided in the cell instead, and thus be common across all UE groups.
        // If so, the values here will be 0.
        printf("  pdschStartSym:   %4d\n", ueGrpPrms[ueGroupId].pdschStartSym);
        printf("  nPdschSym:       %4d\n", ueGrpPrms[ueGroupId].nPdschSym);
        printf("  dmrsSymLocBmsk:  %4d\n", ueGrpPrms[ueGroupId].dmrsSymLocBmsk);

        printf("  nUes:            %4d\n", ueGrpPrms[ueGroupId].nUes);

        // Indices to pUePrms array
        printf("  pUePrmIdxs:      {");
        for (int i = 0; i <  ueGrpPrms[ueGroupId].nUes; i++) {
            if (i != 0) printf(", ");
            printf("%d", ueGrpPrms[ueGroupId].pUePrmIdxs[i]);
        }
        printf("}\n");

        // pDmrsDynPrm -> pointer to DMRS info
        printf("  nDmrsCdmGrpsNoData:  %4d\n", ueGrpPrms[ueGroupId].pDmrsDynPrm->nDmrsCdmGrpsNoData);

        // pCellPrm -> pointer to parent group's dynamic params.
        printf("  UE group's parent static cell Idx:    %4d\n", ueGrpPrms[ueGroupId].pCellPrm->cellPrmStatIdx);
        printf("  UE group's parent dynamic cell Idx:   %4d\n", ueGrpPrms[ueGroupId].pCellPrm->cellPrmDynIdx);

        printf("\n");
    }
    printf("\n");

    // Print information for all UEs
    int numUes = cellGrpDynPrms.nUes;
    printf("PDSCH cell group dynamic parameters for %d UEs\n", numUes);

    cuphyPdschUePrm_t* uePrms = cellGrpDynPrms.pUePrms;

    for (int ueId = 0; ueId <  numUes; ueId++) {
        printf("  ------------------------------------\n");
        printf("  UE %d\n", ueId);
        printf("  ------------------------------------\n");

        printf("  scid:         %4d\n", uePrms[ueId].scid);
        printf("  dmrsScrmId:   %4d\n", uePrms[ueId].dmrsScrmId);
        printf("  nUeLayers:    %4d\n", uePrms[ueId].nUeLayers);
        printf("  dmrsPortBmsk: %4d\n", uePrms[ueId].dmrsPortBmsk);
        printf("  refPoint:     %4d\n", uePrms[ueId].refPoint);
        printf("  BWPStart:     %4d\n", uePrms[ueId].BWPStart);
        printf("  beta_drms:     %f\n", uePrms[ueId].beta_dmrs);
        printf("  beta_qam:      %f\n", uePrms[ueId].beta_qam);
        printf("  rnti:         %4d\n", uePrms[ueId].rnti);
        printf("  dataScramId:  %4d\n", uePrms[ueId].dataScramId);
        printf("  nCw:          %4d\n", uePrms[ueId].nCw);

        // Indices to pCwPrms array
        printf("  pCwIdxs: {");
        for (int i = 0; i <  uePrms[ueId].nCw; i++) {
            if (i != 0) printf(", ");
            printf("%d", uePrms[ueId].pCwIdxs[i]);
        }
        printf("}\n");

        // Precoding parameters
        printf("  enablePrcdBf: %4d\n", uePrms[ueId].enablePrcdBf);
        printf("  pmwPrmIdx:    %4d\n", uePrms[ueId].pmwPrmIdx);
        printf("  nlAbove16:    %4d\n", uePrms[ueId].nlAbove16);

        // Add pointer to parent UE group
        bool found = false;
        int ueGroupId = 0;
        while ((!found) && (ueGroupId < numUeGrps)) {
            if (uePrms[ueId].pUeGrpPrm == &ueGrpPrms[ueGroupId]) {
              found = true;
          }
          ueGroupId += 1;
        }
        printf("  Parent UE group: %4d\n", found ? (ueGroupId - 1) : -1);
    }
    printf("\n");

    // Print information for all CWs
    int numCws = cellGrpDynPrms.nCws;
    printf("PDSCH cell group dynamic parameters for %d CWs\n", numCws);

    cuphyPdschCwPrm_t* cwPrms = cellGrpDynPrms.pCwPrms;

    for (int cwId = 0; cwId < numCws; cwId++) {
        printf("  ------------------------------------\n");
        printf("  CW %d\n", cwId);
        printf("  ------------------------------------\n");

        printf("  mcsTableIndex:         %4d\n", cwPrms[cwId].mcsTableIndex);
        printf("  mcsIndex:              %4d\n", cwPrms[cwId].mcsIndex);
        printf("  targetCodeRate:        %4d\n", cwPrms[cwId].targetCodeRate);
        printf("  qamModOrder:           %4d\n", cwPrms[cwId].qamModOrder);
        printf("  rv:                    %4d\n", cwPrms[cwId].rv);
        printf("  tbStartOffset:         %4d\n", cwPrms[cwId].tbStartOffset);
        printf("  tbSize:                %4d\n", cwPrms[cwId].tbSize);
        printf("  n_PRB_LBRM:            %4d\n", cwPrms[cwId].n_PRB_LBRM);
        printf("  maxLayers:             %4d\n", cwPrms[cwId].maxLayers);
        printf("  maxQm:                 %4d\n", cwPrms[cwId].maxQm);

        // FIXME pointer to parent UE
        bool found = false;
        int ueId = 0;
        while ((!found) && (ueId < numUes)) {
            if (cwPrms[cwId].pUePrm == &uePrms[ueId]) {
              found = true;
          }
          ueId += 1;
        }
        printf("  Parent UE:             %4d\n", found ? (ueId - 1): -1);
    }
    printf("\n");

    // Print information for all CSI-RS
    int numCsiRs = cellGrpDynPrms.nCsiRsPrms;
    printf("PDSCH cell group dynamic parameters for %d CSI-RS params\n", numCsiRs);

    _cuphyCsirsRrcDynPrm* csiRsPrms = cellGrpDynPrms.pCsiRsPrms;

    for (int csiRsIdx = 0; csiRsIdx <  numCsiRs; csiRsIdx++) {
        printf("  ------------------------------------\n");
        printf("  CSI RS %d\n", csiRsIdx);
        printf("  ------------------------------------\n");

        printf("  startRb:               %4d\n", csiRsPrms[csiRsIdx].startRb);
        printf("  nRb:                   %4d\n", csiRsPrms[csiRsIdx].nRb);
        printf("  freqDomain:            %4d\n", csiRsPrms[csiRsIdx].freqDomain);
        printf("  row:                   %4d\n", csiRsPrms[csiRsIdx].row);
        printf("  symbL0:                %4d\n", csiRsPrms[csiRsIdx].symbL0);
        printf("  symbL1:                %4d\n", csiRsPrms[csiRsIdx].symbL1);
        printf("  freqDensity:           %4d\n", csiRsPrms[csiRsIdx].freqDensity);
    }
    printf("\n");

    // Print precoding information
    int numPmw = cellGrpDynPrms.nPrecodingMatrices;
    printf("PDSCH cell group dynamic parameters for %d precoding params\n", numPmw);

    cuphyPmW_t* pmwPrms = cellGrpDynPrms.pPmwPrms;
    for (int precodingIdx = 0; precodingIdx < numPmw; precodingIdx++) {
        printf("  ------------------------------------\n");
        printf("  Precoding matrix %d\n", precodingIdx);
        printf("  ------------------------------------\n");

        uint8_t numPorts = pmwPrms[precodingIdx].nPorts;
        printf("  nPorts:                 %4d\n", numPorts);
        printf("  W:\n");
        for (int layerIdx = 0; layerIdx < MAX_DL_LAYERS_PER_TB; layerIdx++) { // Not all layers used
            for (int portIdx = 0; portIdx < numPorts; portIdx++) {
                __half2 val = pmwPrms[precodingIdx].matrix[layerIdx * numPorts + portIdx];
                printf("{%5.5f, %5.5f} ", float(val.x), float(val.y));
            }
            printf("\n");
        }
        printf("\n");
    }
    printf("\n");


}

PdschParams::PdschParams(const nb::object& statPrms) {

    const nb::list cellStatPrmList = statPrms.attr("cellStatPrms");
    uint16_t nCells = cellStatPrmList.size();
    m_pdschStatPrms.nCells = nCells;

    m_pdschStatPrms.read_TB_CRC          = nb::cast<bool>(statPrms.attr("read_TB_CRC"));
    m_pdschStatPrms.pipeline_processing_mode = nb::cast<bool>(statPrms.attr("full_slot_processing")) ? cuphyPdschPipelineMode_t::PDSCH_FULL_PROCESSING : cuphyPdschPipelineMode_t::PDSCH_AAS_PROCESSING; // no support for PDSCH_POST_FEC_PROCESSING mode
    m_pdschStatPrms.delayUs              = 0; // Only relevant for PDSCH_POST_FEC_PROCESSING mode, which is not supported in pyaerial
    m_pdschStatPrms.stream_priority      = nb::cast<int>(statPrms.attr("stream_priority"));
    m_pdschStatPrms.nMaxCellsPerSlot     = nb::cast<uint16_t>(statPrms.attr("nMaxCellsPerSlot"));
    m_pdschStatPrms.nMaxUesPerCellGroup  = nb::cast<uint16_t>(statPrms.attr("nMaxUesPerCellGroup"));
    m_pdschStatPrms.nMaxCBsPerTB         = nb::cast<uint16_t>(statPrms.attr("nMaxCBsPerTB"));
    m_pdschStatPrms.nMaxPrb              = nb::cast<uint16_t>(statPrms.attr("nMaxPrb"));

    m_dbgPrm.resize(nCells);
    m_dbgFilenames.resize(nCells);
    m_cellStatPrms.resize(nCells);

    for (int cellIdx = 0; cellIdx < nCells; cellIdx++) {
        const nb::object cellStatPrm = cellStatPrmList[cellIdx];

        m_cellStatPrms[cellIdx].phyCellId    = nb::cast<uint16_t>(cellStatPrm.attr("phyCellId"));
        m_cellStatPrms[cellIdx].nRxAnt       = nb::cast<uint16_t>(cellStatPrm.attr("nRxAnt"));
        m_cellStatPrms[cellIdx].nTxAnt       = nb::cast<uint16_t>(cellStatPrm.attr("nTxAnt"));
        m_cellStatPrms[cellIdx].nPrbUlBwp    = nb::cast<uint16_t>(cellStatPrm.attr("nPrbUlBwp"));
        m_cellStatPrms[cellIdx].nPrbDlBwp    = nb::cast<uint16_t>(cellStatPrm.attr("nPrbDlBwp"));
        m_cellStatPrms[cellIdx].mu           = nb::cast<uint8_t>(cellStatPrm.attr("mu"));
        if (m_cellStatPrms[cellIdx].mu > 1) {
            throw std::runtime_error("Unsupported numerology value!");
        }
    }

    const nb::object pyDbg = statPrms.attr("dbg");
    if (!pyDbg.is_none()) {
        const nb::list dbg = nb::cast<nb::list>(pyDbg);

        for (int cellIdx = 0; cellIdx < nCells; cellIdx++) {
            const nb::object dbgPrms = dbg[cellIdx];
            const nb::object cfgFilename = dbgPrms.attr("cfgFilename");
            m_dbgFilenames[cellIdx] = cfgFilename.is_none()
                    ? ""
                    : nb::cast<std::string>(cfgFilename);
            if (m_dbgFilenames[cellIdx].empty())
                m_dbgPrm[cellIdx].pCfgFileName = "";
            else
                m_dbgPrm[cellIdx].pCfgFileName = m_dbgFilenames[cellIdx].c_str();
            m_dbgPrm[cellIdx].refCheck = nb::cast<bool>(dbgPrms.attr("refCheck"));
            m_dbgPrm[cellIdx].checkTbSize = nb::cast<uint8_t>(dbgPrms.attr("checkTbSize"));
            m_dbgPrm[cellIdx].cfgIdenticalLdpcEncCfgs = nb::cast<bool>(dbgPrms.attr("cfgIdenticalLdpcEncCfgs"));
        }

    }
    else {
        for (int cellIdx = 0; cellIdx < nCells; cellIdx++) {
             // If nullptr, it will cause pipeline broken by
             // hdf5_filename = static_params->pDbg->pCfgFileName in pdsch_tx.cpp.
            m_dbgPrm[cellIdx].pCfgFileName = "";
            m_dbgPrm[cellIdx].checkTbSize = 0;
            m_dbgPrm[cellIdx].refCheck = false;
            m_dbgPrm[cellIdx].cfgIdenticalLdpcEncCfgs = 1;
        }
    }

    m_tracker.pMemoryFootprint = nullptr;

    m_pdschStatPrms.pCellStatPrms = m_cellStatPrms.data();
    m_pdschStatPrms.pDbg = m_dbgPrm.data();
    m_pdschStatPrms.pOutInfo = &m_tracker;

    // Allocate memory for dynamic parameters. Note: Only one cell group here.
    m_cellDynPrms.resize(nCells);
    m_cellMetrics.resize(nCells);
    m_ueGrpPrms.resize(PDSCH_MAX_UE_GROUPS_PER_CELL_GROUP);
    m_uePrms.resize(PDSCH_MAX_UES_PER_CELL_GROUP);
    m_cwPrms.resize(PDSCH_MAX_CWS_PER_CELL_GROUP);
    m_pmwPrms.resize(PDSCH_MAX_UES_PER_CELL_GROUP);
    m_pdschDmrsPrms.resize(PDSCH_MAX_UE_GROUPS_PER_CELL_GROUP);

    m_pdschDynPrms.pCellGrpDynPrm = &m_cellGrpDynPrms;
    m_cellGrpDynPrms.pCellPrms  = m_cellDynPrms.data();
    m_cellGrpDynPrms.pCellMetrics  = m_cellMetrics.data();
    m_cellGrpDynPrms.pUeGrpPrms = m_ueGrpPrms.data();
    m_cellGrpDynPrms.pUePrms    = m_uePrms.data();
    m_cellGrpDynPrms.pCwPrms    = m_cwPrms.data();
    m_cellGrpDynPrms.pPmwPrms   = m_pmwPrms.data();

    for (int i = 0; i < PDSCH_MAX_UE_GROUPS_PER_CELL_GROUP; i++) {
        m_cellGrpDynPrms.pUeGrpPrms[i].rbBitmap = new uint8_t[MAX_RBMASK_BYTE_SIZE];
        m_cellGrpDynPrms.pUeGrpPrms[i].pUePrmIdxs = new uint16_t[PDSCH_MAX_UES_PER_CELL_GROUP];
        m_cellGrpDynPrms.pUeGrpPrms[i].pDmrsDynPrm = &m_pdschDmrsPrms[i];
    }

    for (int i = 0; i < PDSCH_MAX_UES_PER_CELL_GROUP; i++) {
        m_cellGrpDynPrms.pUePrms[i].pCwIdxs = new uint16_t[2];
    }

    m_dataTxTensor.resize(nCells);
    m_tbInputPtr.resize(nCells);
    m_outputStatus.resize(1);
    m_outputTensorPrm.resize(nCells);

    m_pdschDynPrms.pDataOut           = &m_outputData;
    m_pdschDynPrms.pDataOut->pTDataTx = m_outputTensorPrm.data();
    m_pdschDynPrms.pStatusInfo        = m_outputStatus.data();

}


PdschParams::~PdschParams() {
    for (int i = 0; i < PDSCH_MAX_UE_GROUPS_PER_CELL_GROUP; i++){
        delete[] m_cellGrpDynPrms.pUeGrpPrms[i].rbBitmap;
        delete[] m_cellGrpDynPrms.pUeGrpPrms[i].pUePrmIdxs;
    }

    for (int i = 0; i < PDSCH_MAX_UES_PER_CELL_GROUP; i++){
        delete[] m_cellGrpDynPrms.pUePrms[i].pCwIdxs;
    }
}


void PdschParams::setDynPrms(const nb::object& dynPrms) {

    cudaStream_t cuStream               = reinterpret_cast<cudaStream_t>(nb::cast<uint64_t>(dynPrms.attr("cuStream")));
    m_pdschDynPrms.cuStream             = cuStream;
    m_pdschDynPrms.procModeBmsk         = nb::cast<uint64_t>(dynPrms.attr("procModeBmsk"));

    const nb::object cellGrpDynPrm      = dynPrms.attr("cellGrpDynPrm");
    const nb::object dataIn             = dynPrms.attr("dataIn");
    const nb::object dataOut            = dynPrms.attr("dataOut");
    const nb::list cellPrmsList         = cellGrpDynPrm.attr("cellPrms");
    const nb::list ueGrpPrmsList        = cellGrpDynPrm.attr("ueGrpPrms");
    const nb::list uePrmsList           = cellGrpDynPrm.attr("uePrms");
    const nb::list cwPrmsList           = cellGrpDynPrm.attr("cwPrms");

    nb::list csiRsPrmsList;
    const nb::object pyCsiRsPrms = cellGrpDynPrm.attr("csiRsPrms");
    if (!pyCsiRsPrms.is_none()) {
        csiRsPrmsList = nb::cast<nb::list>(pyCsiRsPrms);
    }

    nb::list pmwPrmsList;
    const nb::object pyPmwPrms = cellGrpDynPrm.attr("pmwPrms");
    if (!pyPmwPrms.is_none()) {
        pmwPrmsList = nb::cast<nb::list>(pyPmwPrms);
    }

    // Cell dynamic parameters.
    uint16_t nCells = cellPrmsList.size();
    m_cellGrpDynPrms.nCells = nCells;
    for (int cellIdx = 0; cellIdx < nCells; cellIdx++) {
        const nb::object cellDynPrms = cellPrmsList[cellIdx];

        m_cellGrpDynPrms.pCellPrms[cellIdx].nCsiRsPrms      = nb::cast<uint16_t>(cellDynPrms.attr("nCsiRsPrms"));
        m_cellGrpDynPrms.pCellPrms[cellIdx].csiRsPrmsOffset = nb::cast<uint16_t>(cellDynPrms.attr("csiRsPrmsOffset"));
        m_cellGrpDynPrms.pCellPrms[cellIdx].cellPrmStatIdx  = nb::cast<uint16_t>(cellDynPrms.attr("cellPrmStatIdx"));
        m_cellGrpDynPrms.pCellPrms[cellIdx].cellPrmDynIdx   = nb::cast<uint16_t>(cellDynPrms.attr("cellPrmDynIdx"));
        m_cellGrpDynPrms.pCellPrms[cellIdx].slotNum         = nb::cast<uint16_t>(cellDynPrms.attr("slotNum"));
        m_cellGrpDynPrms.pCellPrms[cellIdx].pdschStartSym   = nb::cast<uint8_t>(cellDynPrms.attr("pdschStartSym"));
        m_cellGrpDynPrms.pCellPrms[cellIdx].nPdschSym       = nb::cast<uint8_t>(cellDynPrms.attr("nPdschSym"));
        m_cellGrpDynPrms.pCellPrms[cellIdx].dmrsSymLocBmsk  = nb::cast<uint16_t>(cellDynPrms.attr("dmrsSymLocBmsk"));
        m_cellGrpDynPrms.pCellPrms[cellIdx].testModel       = nb::cast<uint8_t>(cellDynPrms.attr("testModel"));
    }

    // UE group parameters.
    uint16_t nUeGrps = ueGrpPrmsList.size();
    m_cellGrpDynPrms.nUeGrps = nUeGrps;
    for (int ueGroupIdx = 0; ueGroupIdx < nUeGrps; ueGroupIdx++) {
        const nb::object ueGrpPrms = ueGrpPrmsList[ueGroupIdx];

        int cellPrmIdx = nb::cast<int>(ueGrpPrms.attr("cellPrmIdx"));
        m_cellGrpDynPrms.pUeGrpPrms[ueGroupIdx].pCellPrm = &m_cellGrpDynPrms.pCellPrms[cellPrmIdx];
        m_cellGrpDynPrms.pUeGrpPrms[ueGroupIdx].resourceAlloc = nb::cast<uint8_t>(ueGrpPrms.attr("resourceAlloc"));
        const nb::list rbBitmap = ueGrpPrms.attr("rbBitmap");
        for (int idx = 0; idx < rbBitmap.size(); idx++) {
            m_cellGrpDynPrms.pUeGrpPrms[ueGroupIdx].rbBitmap[idx] = nb::cast<uint8_t>(rbBitmap[idx]);
        }
        m_cellGrpDynPrms.pUeGrpPrms[ueGroupIdx].startPrb = nb::cast<uint16_t>(ueGrpPrms.attr("startPrb"));
        m_cellGrpDynPrms.pUeGrpPrms[ueGroupIdx].nPrb = nb::cast<uint16_t>(ueGrpPrms.attr("nPrb"));
        m_cellGrpDynPrms.pUeGrpPrms[ueGroupIdx].dmrsSymLocBmsk = nb::cast<uint16_t>(ueGrpPrms.attr("dmrsSymLocBmsk"));
        m_cellGrpDynPrms.pUeGrpPrms[ueGroupIdx].pdschStartSym = nb::cast<uint8_t>(ueGrpPrms.attr("pdschStartSym"));
        m_cellGrpDynPrms.pUeGrpPrms[ueGroupIdx].nPdschSym = nb::cast<uint8_t>(ueGrpPrms.attr("nPdschSym"));

        nb::list uePrmIdxs = ueGrpPrms.attr("uePrmIdxs");
        uint16_t nUes = uePrmIdxs.size();
        m_cellGrpDynPrms.pUeGrpPrms[ueGroupIdx].nUes = nUes;
        for (int idx = 0; idx < nUes; idx++) {
            m_cellGrpDynPrms.pUeGrpPrms[ueGroupIdx].pUePrmIdxs[idx] = nb::cast<uint16_t>(uePrmIdxs[idx]);
        }

        cuphyPdschDmrsPrm_t* pDmrsDynPrm = m_cellGrpDynPrms.pUeGrpPrms[ueGroupIdx].pDmrsDynPrm;
        pDmrsDynPrm->nDmrsCdmGrpsNoData = nb::cast<uint8_t>(ueGrpPrms.attr("nDmrsCdmGrpsNoData"));
    }

    // UE parameters.
    uint16_t nUes = uePrmsList.size();
    m_cellGrpDynPrms.nUes = nUes;
    for (int ueIdx = 0; ueIdx < nUes; ueIdx++) {
        const nb::object uePrms = uePrmsList[ueIdx];

        int ueGrpPrmIdx                                    = nb::cast<int>(uePrms.attr("ueGrpPrmIdx"));
        m_cellGrpDynPrms.pUePrms[ueIdx].pUeGrpPrm          = &m_cellGrpDynPrms.pUeGrpPrms[ueGrpPrmIdx];
        m_cellGrpDynPrms.pUePrms[ueIdx].scid               = nb::cast<uint8_t>(uePrms.attr("scid"));
        m_cellGrpDynPrms.pUePrms[ueIdx].dmrsScrmId         = nb::cast<uint16_t>(uePrms.attr("dmrsScrmId"));
        m_cellGrpDynPrms.pUePrms[ueIdx].nUeLayers          = nb::cast<uint8_t>(uePrms.attr("nUeLayers"));
        m_cellGrpDynPrms.pUePrms[ueIdx].dmrsPortBmsk       = nb::cast<uint16_t>(uePrms.attr("dmrsPortBmsk"));
        m_cellGrpDynPrms.pUePrms[ueIdx].BWPStart           = nb::cast<uint16_t>(uePrms.attr("BWPStart"));
        m_cellGrpDynPrms.pUePrms[ueIdx].refPoint           = nb::cast<uint8_t>(uePrms.attr("refPoint"));
        m_cellGrpDynPrms.pUePrms[ueIdx].beta_dmrs          = nb::cast<float>(uePrms.attr("beta_dmrs"));
        m_cellGrpDynPrms.pUePrms[ueIdx].beta_qam           = nb::cast<float>(uePrms.attr("beta_qam"));
        m_cellGrpDynPrms.pUePrms[ueIdx].rnti               = nb::cast<uint16_t>(uePrms.attr("rnti"));
        m_cellGrpDynPrms.pUePrms[ueIdx].dataScramId        = nb::cast<uint16_t>(uePrms.attr("dataScramId"));
        m_cellGrpDynPrms.pUePrms[ueIdx].enablePrcdBf       = nb::cast<uint8_t>(uePrms.attr("enablePrcdBf"));

        if (m_cellGrpDynPrms.pUePrms[ueIdx].enablePrcdBf)
            m_cellGrpDynPrms.pUePrms[ueIdx].pmwPrmIdx      = nb::cast<uint16_t>(uePrms.attr("pmwPrmIdx"));
        else
            m_cellGrpDynPrms.pUePrms[ueIdx].pmwPrmIdx      = 0;

        m_cellGrpDynPrms.pUePrms[ueIdx].nlAbove16          = 0; // Not supported 32 layer PDSCH yet

        nb::list cwIdxs                                    = uePrms.attr("cwIdxs");
        uint8_t nCw                                        = cwIdxs.size();
        m_cellGrpDynPrms.pUePrms[ueIdx].nCw                = nCw;
        for (int cwIdx = 0; cwIdx < nCw; cwIdx++ ){
            m_cellGrpDynPrms.pUePrms[ueIdx].pCwIdxs[cwIdx] = nb::cast<uint16_t>(cwIdxs[cwIdx]);
        }
    }


    // Codeword parameters.
    uint16_t nCws = cwPrmsList.size();
    m_cellGrpDynPrms.nCws = nCws;
    for (int cwIdx = 0; cwIdx < nCws; cwIdx++) {
        const nb::object cwPrms = cwPrmsList[cwIdx];
        int uePrmIdx                                      = nb::cast<int>(cwPrms.attr("uePrmIdx"));
        m_cellGrpDynPrms.pCwPrms[cwIdx].pUePrm            = &m_cellGrpDynPrms.pUePrms[uePrmIdx];
        m_cellGrpDynPrms.pCwPrms[cwIdx].mcsTableIndex     = nb::cast<uint8_t>(cwPrms.attr("mcsTableIndex"));
        m_cellGrpDynPrms.pCwPrms[cwIdx].mcsIndex          = nb::cast<uint8_t>(cwPrms.attr("mcsIndex"));
        m_cellGrpDynPrms.pCwPrms[cwIdx].targetCodeRate    = nb::cast<uint16_t>(cwPrms.attr("targetCodeRate"));
        m_cellGrpDynPrms.pCwPrms[cwIdx].qamModOrder       = nb::cast<uint8_t>(cwPrms.attr("qamModOrder"));
        m_cellGrpDynPrms.pCwPrms[cwIdx].rv                = nb::cast<uint8_t>(cwPrms.attr("rv"));
        m_cellGrpDynPrms.pCwPrms[cwIdx].tbStartOffset     = nb::cast<uint32_t>(cwPrms.attr("tbStartOffset"));
        m_cellGrpDynPrms.pCwPrms[cwIdx].tbSize            = nb::cast<uint32_t>(cwPrms.attr("tbSize"));
        m_cellGrpDynPrms.pCwPrms[cwIdx].n_PRB_LBRM        = nb::cast<uint16_t>(cwPrms.attr("n_PRB_LBRM"));
        m_cellGrpDynPrms.pCwPrms[cwIdx].maxLayers         = nb::cast<uint8_t>(cwPrms.attr("maxLayers"));
        m_cellGrpDynPrms.pCwPrms[cwIdx].maxQm             = nb::cast<uint8_t>(cwPrms.attr("maxQm"));
    }

    // CSI-RS parameters.
    uint16_t nCsiRsPrms = csiRsPrmsList.size();
    m_csirsPrms.resize(nCsiRsPrms);
    for(int csiRsPrmIdx = 0; csiRsPrmIdx < nCsiRsPrms; csiRsPrmIdx++) {
        const nb::object& pyCsiRsRrcDynPrms = csiRsPrmsList[csiRsPrmIdx];
        readCsiRsRrcDynPrms(pyCsiRsRrcDynPrms, m_csirsPrms[csiRsPrmIdx]);
    }
    m_cellGrpDynPrms.nCsiRsPrms = nCsiRsPrms;
    m_cellGrpDynPrms.pCsiRsPrms = m_csirsPrms.data();

    // Precoding parameters.
    uint16_t nPrecodingMatrices = pmwPrmsList.size();
    m_cellGrpDynPrms.nPrecodingMatrices = nPrecodingMatrices;
    if (nPrecodingMatrices > 0) {
        for (int pmwIdx = 0; pmwIdx < nPrecodingMatrices; pmwIdx++) {
            nb::object pmwPrms = pmwPrmsList[pmwIdx];
            auto pmwArray = asHostArray<std::complex<float>>(pmwPrms.attr("w"));
            readPrecodingMatrix(pmwArray, m_cellGrpDynPrms.pPmwPrms[pmwIdx].matrix, m_cellGrpDynPrms.pPmwPrms[pmwIdx].nPorts);
        }
    }

    // Data input.
    nb::list tbInputList = dataIn.attr("tbInput");
    if( (uint16_t)tbInputList.size() != nCells) {
        throw std::runtime_error("Cell number for tbInput does not match cellPrms!");
    }

    for (int cellIdx = 0; cellIdx < nCells; cellIdx++) {
        const cuda_array_t<uint8_t>& tbInput = nb::cast<cuda_array_t<uint8_t>>(tbInputList[cellIdx]);
        m_tbInputPtr[cellIdx] = static_cast<uint8_t*>(tbInput.get_device_ptr());
    }
    m_dataIn = {m_tbInputPtr.data(), cuphyPdschDataIn_t::GPU_BUFFER};
    m_pdschDynPrms.pDataIn = &m_dataIn;
    m_pdschDynPrms.pPostFecDataIn = nullptr;

    // Optional TB CRC data input.
    nb::object pyTbCrcDataIn;
    const nb::object tbCrcDataIn = dynPrms.attr("tbCRCDataIn");
    if (!tbCrcDataIn.is_none()) {
        pyTbCrcDataIn = tbCrcDataIn;

        nb::list tbCrcInput = pyTbCrcDataIn.attr("tbInput");
        if( (uint16_t)tbCrcInput.size() != nCells) {
            throw std::runtime_error("Cell number for tbCRCInput does not match cellPrms!");
        }
        std::vector<uint8_t*> tbCrcInputPtr(nCells);
        for (int cellIdx = 0; cellIdx < nCells; cellIdx ++) {
            const cuda_array_t<uint8_t>& tbCrcInputBuff = nb::cast<cuda_array_t<uint8_t>>(tbCrcInput[cellIdx]);
            tbCrcInputPtr[cellIdx] = static_cast<uint8_t*>(tbCrcInputBuff.get_device_ptr());
        }

        m_tbCrcDataIn               = {tbCrcInputPtr.data(), cuphyPdschDataIn_t::GPU_BUFFER};
        m_pdschDynPrms.pTbCRCDataIn = &m_tbCrcDataIn;
    }
    else {
        m_tbCrcDataIn               = {nullptr, cuphyPdschDataIn_t::GPU_BUFFER};
        m_pdschDynPrms.pTbCRCDataIn = &m_tbCrcDataIn;
    }


    // Data output.
    nb::list dataTx = dataOut.attr("dataTx");
    if( (uint16_t)dataTx.size() != nCells) {
        throw std::runtime_error("Cell number for dataTx does not match cellPrms!");
    }

    for (int cellIdx = 0; cellIdx < nCells; cellIdx++) {
        nb::object tensorDesc = dataTx[cellIdx];
        nb::list dimensions = tensorDesc.attr("dimensions");
        if (dimensions.size() != 3) {
            throw std::runtime_error("DataOut tensor is not 3 dimensions!");
        }

        int dim0 = nb::cast<int>(dimensions[0]);
        int dim1 = nb::cast<int>(dimensions[1]);
        int dim2 = nb::cast<int>(dimensions[2]);
        uint64_t pAddr = nb::cast<uint64_t>(tensorDesc.attr("pAddr"));
        cuphyDataType_t type = nb::cast<cuphyDataType_t>(tensorDesc.attr("dataType"));
        if (type != CUPHY_C_32F) {  // CUPHY_C_16F not supported with the Python interface.
            throw std::runtime_error("DataOut type should be CUPHY_C_32F!");
        }
        m_dataTxTensor[cellIdx] = cuphy::tensor_device((void*)pAddr, type, dim0, dim1, dim2, cuphy::tensor_flags::align_tight);
        m_pdschDynPrms.pDataOut->pTDataTx[cellIdx].desc = m_dataTxTensor[cellIdx].desc().handle();
        m_pdschDynPrms.pDataOut->pTDataTx[cellIdx].pAddr = m_dataTxTensor[cellIdx].addr();
    }
}


void PdschParams::printStatPrms() const {
    printPdschStatPrms(m_pdschStatPrms);
}


void PdschParams::printDynPrms() const {
    printPdschDynPrms(m_pdschDynPrms);
}

}
