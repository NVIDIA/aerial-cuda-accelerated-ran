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

#include "cuphy.h"
#include "tensor_desc.hpp"
#include "cuphy_api.h"

struct cuphyPucchF3Csi2Ctrl
{};

struct pucchF3Csi2ToBuffersMap_t 
{
    // Indicies used to look up parameters:
    uint16_t uciIdx;                    
    uint16_t statCellIdx; 

    // Offset for finding users decoded csi1Payload within pUciPayloads:
    uint32_t csi1PayloadByteOffset;    

    // Offset for where to store computed numCsi2Bits within pNumCsi2Bits:
    uint16_t numCsi2BitsOffset;
};

struct pucchF3Csi2CtrlDynDescr_t{

    uint16_t nCsi2Ucis;

    // UCI payload buffer:
    uint8_t* pUciPayloads;

    // CSI-P2 size buffer:
    uint16_t* pNumCsi2Bits;

    // Parameter buffers:
    cuphyPucchCellStatPrm_t* pPucchCellStatPrms;
    cuphyPucchUciPrm_t*      pPerUciPrms;
    cuphyPolarCwPrm_t*       pPolCwPrms;
    cuphyPolarUciSegPrm_t*   pPolSegPrms;
    cuphySimplexCwPrm_t*     pSpxCwPrms;
    cuphyRmCwPrm_t*          pRmCwPrms;

    // Per CSI-P2 parameters (trailing FAM, runtime-sized):
    pucchF3Csi2ToBuffersMap_t   csi2ToBuffersMap[];
};

//  pucchF3Csi2Ctrl kernel arguments (supplied via descriptors)
struct pucchF3Csi2CtrlKernelArgs_t
{
    pucchF3Csi2CtrlDynDescr_t*  pDynDescr;
};

class pucchF3Csi2Ctrl : public cuphyPucchF3Csi2Ctrl
{
public:
    pucchF3Csi2Ctrl(uint16_t nMaxUcis);
    ~pucchF3Csi2Ctrl()                           = default;
    pucchF3Csi2Ctrl(pucchF3Csi2Ctrl const&)      = delete;
    pucchF3Csi2Ctrl& operator=(pucchF3Csi2Ctrl const&) = delete;

    void setup(uint16_t                             nCsi2Ucis,                 
               uint16_t*                            pCsi2UciIdxsCpu,
               cuphyPucchUciPrm_t*                  pUciPrmsCpu,                   
               cuphyPucchUciPrm_t*                  pUciPrmsGpu,
               cuphyPucchCellStatPrm_t*             pCellStatPrmsGpu,
               cuphyPucchF234OutOffsets_t*          pPucchF3OutOffsetsCpu,    
               uint8_t*                             pUciPayloadsGpu,              
               uint16_t*                            pNumCsi2BitsGpu,               
               cuphyPolarUciSegPrm_t*               pCsi2PolarSegPrmsGpu,          
               cuphyPolarCwPrm_t*                   pCsi2PolarCwPrmsGpu,          
               cuphyRmCwPrm_t*                      pCsi2RmCwPrmsGpu,            
               cuphySimplexCwPrm_t*                 pCsi2SpxCwPrmsGpu,                  
               pucchF3Csi2CtrlDynDescr_t*           pCpuDynDesc,
               void*                                pGpuDynDesc,
               bool                                 enableCpuToGpuDescrAsyncCpy,
               cuphyPucchF3Csi2CtrlLaunchCfg_t*     pLaunchCfg,
               cudaStream_t                         strm);

    void kernelSelect(uint16_t                            nCsi2Ucis,
                      cuphyPucchF3Csi2CtrlLaunchCfg_t*    pLaunchCfg);


    // Capacity-aware sizing: descriptor sized for nMaxUcis UCI entries.
    static void getDescrInfo(uint16_t nMaxUcis, size_t& dynDescrSizeBytes, size_t& dynDescrAlignBytes);

    pucchF3Csi2CtrlKernelArgs_t m_kernelArgs;

    // Configured aggregate max F3 UCIs per slot (fixed at creation from
    // cuphyPucchStatPrms_t::nMaxF3Ucis; 0 = F3 disabled). Shared pool across
    // all cells of the group; NOT derived from cell count. Bounds the H2D copy size.
    uint16_t m_nMaxUcis{0};
};
