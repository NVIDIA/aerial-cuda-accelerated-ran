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

// Threads per PUCCH F3 CTA. One CTA still handles one UCI, but the block is sized so that the
// widest phases (tone x DMRS symbol x antenna, and tone x data symbol) are covered in a single
// pass and so that a CTA presents enough warps per SM to hide its own memory latency.
static constexpr uint32_t F3_CG_SIZE = 256;
// Occupancy hint used by __launch_bounds__ for the F3 receive kernel.
static constexpr uint32_t F3_MIN_BLOCKS_PER_SM = 4;
static constexpr uint32_t F3_MAX_SYMS = 14;
static constexpr uint32_t F3_MAX_PRBS = CUPHY_PUCCH_F3_MAX_PRBS;
static constexpr uint32_t MAX_DATA_SYMS_F3 = 12;
static constexpr uint32_t MAX_DMRS_SYMS_F3 = 4;
static constexpr uint32_t F3_UCIS_PER_BLOCK = 2;
static constexpr uint32_t F3_GROUPS_PER_BLOCK = 1;
static constexpr uint32_t F3_MAX_RX_ANTENNA = 4;
static constexpr uint32_t F3_DATA_FETCH_SCS = 4 * 12;

static constexpr float    defF3DTXthreshold = -3.0;

// Implementation of the PUCCH F3 receiver interface exposed as an opaque data type to abstract out implementation
// details (PUCCH F3 receiver C++ class). The PUCCH F3 receiver is implemented as a C++ class which inherits
// from this interface structure defiend as an empty shell (opaque type is a struct since the interface is C
// compatible). Pointer to the opaque type is also exposed in the interface as a handle to the underlying
// implementation
struct cuphyPucchF3Rx
{};

// Parameters for a single PUCCH F3 UCI
struct pucchF3UciPrms
{
    uint8_t  freqHopFlag;
    uint16_t bwpStart;
    uint8_t  startSym;
    uint16_t startPrb;
    uint8_t  nSym;
    uint8_t  groupHopFlag;
    uint8_t  sequenceHopFlag;
    uint16_t secondHopPrb;
    uint8_t  pi2Bpsk;
    uint8_t  prbSize;
    uint8_t  AddDmrsFlag;
    float    noiseVar;
    uint8_t  nSym_data;
    uint8_t  nSym_dmrs;
    uint8_t  SetSymData[12];
    uint8_t  SetSymDmrs[4];
    uint16_t uciOutputIdx;
    uint16_t E_tot;
    float    DTXthreshold;
    uint16_t dataScramblingId;
    uint16_t rnti;
    uint16_t slotNum;
    uint16_t pucchHoppingId;

    uint16_t nUplinkStreams;
    cuphyPucchCellPrm_t cellPrm; //!< Stored by-value per UCI to reduce pointer chasing at kernel entry.
};
typedef struct pucchF3UciPrms pucchF3UciPrms_t;

// Per-UCI entry bundling the UCI parameters with its descrambled-LLR output address.
// Bundling the two former parallel arrays into a single entry keeps the descriptor as
// one trailing FAM and avoids multi-array offset/relocation complexity.
struct pucchF3UciEntry
{
    pucchF3UciPrms_t params;
    __half*         pDescramLLRaddr;
};
typedef struct pucchF3UciEntry pucchF3UciEntry_t;

// Pucch F3 receiver dynamic descriptor.
// uciEntries is a trailing flexible array member whose runtime length is the
// configured capacity (pucchF3Rx::m_nMaxUcis, derived from nMaxCellsPerSlot).
// The host-side H2D copy transfers offsetof(uciEntries) +
// numUcis*sizeof(pucchF3UciEntry_t) bytes, not sizeof(pucchF3RxDynDescr_t).
// The kernel indexes uciEntries[i].params and uciEntries[i].pDescramLLRaddr.
struct pucchF3RxDynDescr
{
    uint8_t*             pDTXflags;
    float*               pSinr;
    float*               pRssi;
    float*               pRsrp;
    float*               pInterf;
    float*               pNoiseVar;
    float*               pTaEst;
    uint16_t             numUcis;
    uint8_t              enableUlRxBf;
    pucchF3UciEntry_t    uciEntries[];                             // per-UCI entries (trailing FAM, runtime-sized)
};
typedef struct pucchF3RxDynDescr pucchF3RxDynDescr_t;

// PUCCH format 3 kernel arguments (supplied via descriptors)
typedef struct 
{
    pucchF3RxDynDescr_t*  pDynDescr;  
} pucchF3KernelArgs_t;

struct UciShape
{
    int nPrb;
    int nSymDmrs;
    int nSymData;
    int nAnt;
};
typedef UciShape UciShape_t;

// Class implementation of PUCCH F3 reciver 
class pucchF3Rx : public cuphyPucchF3Rx 
{
public:
    pucchF3Rx(uint16_t nMaxUcis, cudaStream_t strm);
    ~pucchF3Rx()                           = default;
    pucchF3Rx(pucchF3Rx const&)            = delete;
    pucchF3Rx& operator=(pucchF3Rx const&) = delete;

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
               uint16_t                   nCells,                         // number of cells
               uint16_t                   nF3Ucis,
               uint8_t                    enableUlRxBf,
               cuphyPucchUciPrm_t*        pF3UciPrms,
               cuphyPucchCellPrm_t*       pCmnCellPrms,                   // number of antennas, slot number, hopping idx and input slot buffer
               bool                       enableCpuToGpuDescrAsyncCpy,
               pucchF3RxDynDescr_t*       pCpuDynDesc,                     // pointer to descriptor in cpu
               void*                      pGpuDynDesc,                     // pointer to descriptor in gpu
               cuphyPucchF3RxLaunchCfg_t* pLaunchCfg,                      // pointer to launch configuration
               cudaStream_t               strm);                           // stream to perform copy

    void kernelSelect(uint16_t                   nUcis,
                      UciShape_t&                maxUshape,
                      cuphyPucchF3RxLaunchCfg_t* pLaunchCfg);

    // Capacity-aware sizing: descriptor sized for nMaxUcis UCI entries.
    static void getDescrInfo(uint16_t nMaxUcis, size_t& dynDescrSizeBytes, size_t& dynDescrAlignBytes);

    pucchF3KernelArgs_t m_kernelArgs;

    // Configured aggregate max F3 UCIs per slot (fixed at creation from
    // cuphyPucchStatPrms_t::nMaxF3Ucis; 0 = F3 disabled). Shared pool across
    // all cells of the group; NOT derived from cell count. Bounds the host-side
    // overflow guard in setup() and the H2D copy size. (F4 has its own
    // nMaxF4Ucis; it does not reuse F3 capacity.)
    uint16_t m_nMaxUcis{0};

    // Internal accessor for the configured F3 UCI capacity; used by the
    // public cuphySetupPucchF3Rx() to clamp the validation loop to the
    // instance capacity rather than the compile-time upper bound.
    uint16_t maxUcis() const { return m_nMaxUcis; }
    
};
