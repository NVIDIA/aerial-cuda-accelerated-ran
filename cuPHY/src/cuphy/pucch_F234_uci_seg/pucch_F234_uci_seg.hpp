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
#include "cuphy_api.h"
#include "tensor_desc.hpp"

#pragma once
static constexpr uint16_t F234_UCI_SEG_UCI_PER_Block    = 18;
static constexpr uint16_t F234_UCI_SEG_THREAD_PER_UCI   = 54; // ceil(1706/32), where 1706 is the maximum BitLengthHarq and BitLengthCsiPart1 size
static constexpr uint16_t F234_UCI_SEG_THREAD_PER_BLOCK = 972; // F234_UCI_SEG_UCI_PER_Block * F234_UCI_SEG_THREAD_PER_UCI

struct cuphyPucchF234UciSeg
{};

struct perUciPrmsF234UciSeg
{
    uint16_t bitLenHarq;
    uint16_t bitLenSr;
    uint16_t bitLenCsiPart1;

    uint32_t uciSeg1PayloadByteOffset;
    uint32_t harqPayloadByteOffset;
    uint32_t srPayloadByteOffset;
    uint32_t csi1PayloadByteOffset;
};
typedef struct perUciPrmsF234UciSeg perUciPrmsF234UciSeg_t;

struct pucchF234UciSegDynDescr
{
    uint16_t nF2Ucis;
    uint16_t nF3Ucis;

    // Configured F2 capacity (fixed at creation). The kernel uses this to compute
    // the F3 partition offset within uciPrmsArray: F2 entries occupy
    // [0..nF2MaxUcis), F3 entries occupy [nF2MaxUcis..nF2MaxUcis+nF3MaxUcis).
    uint16_t nF2MaxUcis;

    uint8_t*  pUciPayloadsGpu;

    // Trailing FAM partitioned into F2 then F3 (runtime-sized).
    perUciPrmsF234UciSeg_t uciPrmsArray[];
};
typedef struct pucchF234UciSegDynDescr pucchF234UciSegDynDescr_t;

struct pucchF234UciSegKernelArgs
{
    pucchF234UciSegDynDescr_t*  pDynDescr;
};
typedef struct pucchF234UciSegKernelArgs pucchF234UciSegKernelArgs_t;

class pucchF234UciSeg : public cuphyPucchF234UciSeg
{
public:
    pucchF234UciSeg(uint16_t nF2MaxUcis, uint16_t nF3MaxUcis);
    ~pucchF234UciSeg() = default;
    pucchF234UciSeg(pucchF234UciSeg const&)            = delete;
    pucchF234UciSeg& operator=(pucchF234UciSeg const&) = delete;
    
    void setup(uint16_t                         nF2Ucis,
               uint16_t                         nF3Ucis,
               cuphyPucchUciPrm_t*              F2UciPrms,
               cuphyPucchUciPrm_t*              F3UciPrms,
               cuphyPucchF234OutOffsets_t*&     F2OutOffsetsCpu,
               cuphyPucchF234OutOffsets_t*&     F3OutOffsetsCpu,
               uint8_t*                         uciPayloadsGpu,
               pucchF234UciSegDynDescr_t*       pCpuDynDesc,
               void*                            pGpuDynDesc,
               bool                             enableCpuToGpuDescrAsyncCpy,
               cuphyPucchF234UciSegLaunchCfg_t* pLaunchCfg,
               cudaStream_t                     strm);
               
    void kernelSelect(uint16_t                         nF2Ucis,
                      uint16_t                         nF3Ucis,
                      cuphyPucchF234UciSegLaunchCfg_t* pLaunchCfg);

    // Capacity-aware sizing: descriptor sized for nF2MaxUcis + nF3MaxUcis entries.
    static void getDescrInfo(uint16_t nF2MaxUcis, uint16_t nF3MaxUcis,
                               size_t& dynDescrSizeBytes, size_t& dynDescrAlignBytes);

    pucchF234UciSegKernelArgs_t m_kernelArgs;

    // Runtime maximum F2/F3 UCI counts (fixed at creation from nMaxCellsPerSlot).
    uint16_t m_nF2MaxUcis{0};
    uint16_t m_nF3MaxUcis{0};
};
