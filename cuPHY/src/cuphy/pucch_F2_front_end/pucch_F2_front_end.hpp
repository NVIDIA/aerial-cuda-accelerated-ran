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
#include <mutex>

#pragma once

static constexpr uint32_t F2_CG_SIZE        = 64;
static constexpr uint32_t F2_MAX_SYMS       = 2;
static constexpr uint32_t F2_MAX_RX_ANTENNA = 4;
static_assert(F2_CG_SIZE > F2_MAX_SYMS * F2_MAX_RX_ANTENNA); // certain loops in pucchF2RxKernel() are based on this assumption
static constexpr uint32_t F2_UCIS_PER_BLOCK = 1;

static constexpr float    defF2DTXthreshold = -3.0;

// Implementation of the PUCCH F2 receiver interface exposed as an opaque data type to abstract out implementation
// details (PUCCH F2 receiver C++ class). The PUCCH F2 receiver is implemented as a C++ class which inherits
// from this interface structure defiend as an empty shell (opaque type is a struct since the interface is C
// compatible). Pointer to the opaque type is also exposed in the interface as a handle to the underlying
// implementation
struct cuphyPucchF2Rx
{};

struct pucchF2UciPrms
{
    uint8_t  freqHopFlag;
    uint16_t bwpStart;
    uint8_t  startSym;
    uint16_t startPrb;
    uint8_t  nSym;
    uint16_t secondHopPrb;
    uint8_t  prbSize;
    float    noiseVar;
    uint16_t uciOutputIdx;
    uint16_t E_seg1;
    float    DTXthreshold;
    uint16_t rnti;
    uint16_t dataScramblingId;
    uint16_t DmrsScramblingId;
    uint32_t randomSeqScrm[16];
    uint16_t cellIdx;
    
    uint16_t nUplinkStreams;
};
typedef struct pucchF2UciPrms pucchF2UciPrms_t;

// Per-UCI entry bundling the UCI parameters with its descrambled-LLR output address.
// Bundling the two former parallel arrays into a single entry keeps the descriptor as
// one trailing FAM and avoids multi-array offset/relocation complexity.
struct pucchF2UciEntry
{
    pucchF2UciPrms_t params;
    __half*         pDescramLLRaddr;
};
typedef struct pucchF2UciEntry pucchF2UciEntry_t;

// Pucch F2 receiver dynamic descriptor.
// uciEntries is a trailing flexible array member whose runtime length is the
// configured capacity (pucchF2Rx::m_nMaxUcis, derived from nMaxCellsPerSlot).
// The host-side H2D copy transfers offsetof(uciEntries) +
// numUcis*sizeof(pucchF2UciEntry_t) bytes, not sizeof(pucchF2RxDynDescr_t).
// The kernel indexes uciEntries[i].params and uciEntries[i].pDescramLLRaddr.
struct pucchF2RxDynDescr
{
    cuphyPucchCellPrm_t* pCellPrms;                                // RX Antennas, slot num , hopping id and input slot buffer
    uint8_t*             pDTXflags;
    float*               pRssi;
    float*               pRsrp;
    float*               pSinr;
    float*               pInterf;
    float*               pNoiseVar;
    float*               pTaEst;
    uint16_t             numUcis;
    uint8_t              enableUlRxBf;
    pucchF2UciEntry_t    uciEntries[];                             // per-UCI entries (trailing FAM, runtime-sized)
};
typedef struct pucchF2RxDynDescr pucchF2RxDynDescr_t;

// PUCCH format 2 kernel arguments (supplied via descriptors)
typedef struct 
{
    pucchF2RxDynDescr_t*  pDynDescr;  
} pucchF2KernelArgs_t;

// Class implementation of PUCCH F2 reciver 
class pucchF2Rx : public cuphyPucchF2Rx 
{
public:
    pucchF2Rx(uint16_t nMaxUcis, cudaStream_t strm);
    ~pucchF2Rx()                           = default;
    pucchF2Rx(pucchF2Rx const&)            = delete;
    pucchF2Rx& operator=(pucchF2Rx const&) = delete;

    void InitConstantMem(cudaStream_t strm);

    // setup object state and dynamic component descriptor in prepration towards execution
    void setup(cuphyTensorPrm_t*          pDataRx,
               __half**                   pDescramLLRaddrs,
               uint8_t*                   pDTXflags,
               float*                     pSinr,
               float*                     pRssi,
               float*                     pRsrp,
               float*                     pInterf,
               float*                     pNoiseVar,
               float*                     pTaEst,
               uint16_t                   nCells,                          // number of cells
               uint16_t                   nF2Ucis,
               uint8_t                    enableUlRxBf,
               cuphyPucchUciPrm_t*        pF2UciPrms,
               cuphyPucchCellPrm_t*       pCmnCellPrms,                    // number of antennas, slot number, hopping idx and input slot buffer
               bool                       enableCpuToGpuDescrAsyncCpy,
               pucchF2RxDynDescr_t*       pCpuDynDesc,                     // pointer to descriptor in cpu
               void*                      pGpuDynDesc,                     // pointer to descriptor in gpu
               cuphyPucchF2RxLaunchCfg_t* pLaunchCfg,                      // pointer to launch configuration
               cudaStream_t               strm);                           // stream to perform copy

    void kernelSelect(uint16_t                   nUcis,
                      int                        nSym,
                      int                        prbSize,
                      int                        numRxAnt,
                      cuphyPucchF2RxLaunchCfg_t* pLaunchCfg);

    // Capacity-aware sizing: descriptor sized for nMaxUcis UCI entries.
    static void getDescrInfo(uint16_t nMaxUcis, size_t& dynDescrSizeBytes, size_t& dynDescrAlignBytes);

    pucchF2KernelArgs_t m_kernelArgs;

    // Configured aggregate max F2 UCIs per slot (fixed at creation from
    // cuphyPucchStatPrms_t::nMaxF2Ucis; 0 = F2 disabled). Shared pool across
    // all cells of the group; NOT derived from cell count. Bounds the host-side
    // overflow guard in setup() and the H2D copy size.
    uint16_t m_nMaxUcis{0};

    private:
      static bool isConstMemInited;
      static std::mutex m_mutexConstMemInit;
};
