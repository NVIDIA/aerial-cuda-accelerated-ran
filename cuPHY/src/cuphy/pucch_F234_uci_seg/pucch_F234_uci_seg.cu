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

#include "pucch_F234_uci_seg.hpp"

static __device__ __constant__ uint32_t bitMaskF234UciSeg[31] = {0x7FFFFFFF, 0x3FFFFFFF, 0x1FFFFFFF, 0x0FFFFFFF, 0x07FFFFFF, 0x03FFFFFF, 0x01FFFFFF, 0x00FFFFFF, 0x007FFFFF, 0x003FFFFF, 0x001FFFFF, 0x000FFFFF, 0x0007FFFF, 0x0003FFFF, 0x0001FFFF, 0x0000FFFF, 0x00007FFF, 0x00003FFF, 0x00001FFF, 0x00000FFF, 0x000007FF, 0x000003FF, 0x000001FF, 0x000000FF, 0x0000007F, 0x0000003F, 0x0000001F, 0x0000000F, 0x00000007, 0x00000003, 0x00000001};

__global__ void pucchF234UciSegKernel(pucchF234UciSegDynDescr_t* pDesc)
{
    const uint16_t uciIdxinBlock = threadIdx.x / F234_UCI_SEG_THREAD_PER_UCI;
    const uint16_t uciIdx        = blockIdx.x * F234_UCI_SEG_UCI_PER_Block + uciIdxinBlock;
    const uint16_t nF2Ucis       = pDesc->nF2Ucis;
    const uint16_t nF3Ucis       = pDesc->nF3Ucis;
    const uint16_t totNumUcis    = nF2Ucis + nF3Ucis;

    if (uciIdx >= totNumUcis) {
        return;
    }

    bool isF2UCI = true; // Currently only consider PF2 and PF3 UCIs: isF2UCI == false means the current thread processes a PF2 UCI
    const uint16_t F2UciIdx = uciIdx;
    uint16_t F3UciIdx;
    if (uciIdx >= nF2Ucis) {
        isF2UCI = false;
        F3UciIdx = uciIdx - nF2Ucis;
    }

    perUciPrmsF234UciSeg_t PerUciPrms;
    if (isF2UCI) {
        PerUciPrms = pDesc->uciPrmsArray[F2UciIdx];
    } else {
        PerUciPrms = pDesc->uciPrmsArray[pDesc->nF2MaxUcis + F3UciIdx];
    }

    const uint16_t bitLenHarq               = PerUciPrms.bitLenHarq;
    const uint16_t bitLenSr                 = PerUciPrms.bitLenSr;
    const uint16_t bitLenCsiPart1           = PerUciPrms.bitLenCsiPart1;
    const uint32_t uciSeg1PayloadByteOffset = PerUciPrms.uciSeg1PayloadByteOffset;
    const uint32_t harqPayloadByteOffset    = PerUciPrms.harqPayloadByteOffset;
    const uint32_t srPayloadByteOffset      = PerUciPrms.srPayloadByteOffset;
    const uint32_t csi1PayloadByteOffset    = PerUciPrms.csi1PayloadByteOffset;

    const uint16_t uciWordIdx               = threadIdx.x - (threadIdx.x / F234_UCI_SEG_THREAD_PER_UCI) * F234_UCI_SEG_THREAD_PER_UCI; 
    void*          uciPayloadVoid           = static_cast<void*>(pDesc->pUciPayloadsGpu + uciSeg1PayloadByteOffset);
    uint32_t*      uciPayload               = static_cast<uint32_t*>(uciPayloadVoid);
    void*          harqPayloadVoid          = static_cast<void*>(pDesc->pUciPayloadsGpu + harqPayloadByteOffset);
    uint32_t*      harqPayload              = static_cast<uint32_t*>(harqPayloadVoid);
    void*          srPayloadVoid            = static_cast<void*>(pDesc->pUciPayloadsGpu + srPayloadByteOffset);
    uint32_t*      srPayload                = static_cast<uint32_t*>(srPayloadVoid);
    void*          csi1PayloadVoid          = static_cast<void*>(pDesc->pUciPayloadsGpu + csi1PayloadByteOffset);
    uint32_t*      csi1Payload              = static_cast<uint32_t*>(csi1PayloadVoid);

    int            numWords;
    if (bitLenHarq > 0) {
        numWords = div_round_up(bitLenHarq, static_cast<uint16_t>(32));

        if (uciWordIdx < numWords) {
            harqPayload[uciWordIdx] = uciPayload[uciWordIdx];
        
            int remainingNumBits = bitLenHarq - (bitLenHarq/32) * 32;
            if ((remainingNumBits > 0) && (uciWordIdx == (numWords - 1))) {
                harqPayload[uciWordIdx] = harqPayload[uciWordIdx] & bitMaskF234UciSeg[31-remainingNumBits];
            }
        }
    }
    if (bitLenSr > 0) {
        if (uciWordIdx == 0) {
            int firstWordIdx    = bitLenHarq/32;
            int firstWordBitIdx = bitLenHarq - firstWordIdx*32;
            if (firstWordBitIdx == 0) {
                srPayload[0] = uciPayload[firstWordIdx] & bitMaskF234UciSeg[31-bitLenSr];
            } else {
                int firstWordNumBits = 32 - firstWordBitIdx;
                if (bitLenSr <= firstWordNumBits) {
                    srPayload[0] = (uciPayload[firstWordIdx] >> firstWordBitIdx) & bitMaskF234UciSeg[31-bitLenSr];
                } else {
                    srPayload[0] = (uciPayload[firstWordIdx] >> firstWordBitIdx) & bitMaskF234UciSeg[31-firstWordNumBits];
                    uint32_t temp = uciPayload[firstWordIdx+1] & bitMaskF234UciSeg[31-(bitLenSr-firstWordNumBits)];
                    srPayload[0] += temp << firstWordNumBits;
                }
            }
        }
    }
    if (bitLenCsiPart1 > 0) {
        numWords = div_round_up(bitLenCsiPart1, static_cast<uint16_t>(32));
        if (uciWordIdx < numWords) {
            int firstWordIdx    = (bitLenHarq + bitLenSr)/32;
            int firstWordBitIdx = bitLenHarq + bitLenSr - firstWordIdx*32;
            if (firstWordBitIdx == 0) {
                csi1Payload[uciWordIdx] = uciPayload[uciWordIdx + firstWordIdx];

                int remainingNumBits = bitLenCsiPart1 - (bitLenCsiPart1/32) * 32;
                if ((remainingNumBits > 0) && (uciWordIdx == (numWords - 1))) {
                    csi1Payload[uciWordIdx] = csi1Payload[uciWordIdx] & bitMaskF234UciSeg[31-remainingNumBits];
                }
            } else {
                int firstWordNumBits = 32 - firstWordBitIdx;
                if (bitLenCsiPart1 <= firstWordNumBits) { // implies numWords == 1
                    csi1Payload[uciWordIdx] = (uciPayload[uciWordIdx + firstWordIdx] >> firstWordBitIdx) & bitMaskF234UciSeg[31-bitLenCsiPart1];
                } else {
                    csi1Payload[uciWordIdx] = (uciPayload[uciWordIdx + firstWordIdx] >> firstWordBitIdx) & bitMaskF234UciSeg[31-firstWordNumBits];
                    uint32_t temp = uciPayload[uciWordIdx + firstWordIdx + 1] & bitMaskF234UciSeg[31-firstWordBitIdx];
                    csi1Payload[uciWordIdx] += temp << firstWordNumBits;

                    int remainingNumBits = bitLenCsiPart1 - (bitLenCsiPart1/32) * 32;   
                    if ((remainingNumBits > 0) && (uciWordIdx == (numWords - 1))) {
                        csi1Payload[uciWordIdx] = csi1Payload[uciWordIdx] & bitMaskF234UciSeg[31-remainingNumBits];
                    }
                }
            }
        }  
    }
    __syncthreads();
}

pucchF234UciSeg::pucchF234UciSeg(uint16_t nF2MaxUcis, uint16_t nF3MaxUcis) : m_nF2MaxUcis(nF2MaxUcis), m_nF3MaxUcis(nF3MaxUcis)
{}

void pucchF234UciSeg::kernelSelect(uint16_t                         nF2Ucis,
                                   uint16_t                         nF3Ucis,
                                   cuphyPucchF234UciSegLaunchCfg_t* pLaunchCfg)
{
// launch geometry
uint16_t nThreadBlocks  = div_round_up(static_cast<uint16_t>(nF2Ucis + nF3Ucis), static_cast<uint16_t>(F234_UCI_SEG_UCI_PER_Block));
uint16_t threadPerBlock = F234_UCI_SEG_THREAD_PER_BLOCK;
dim3 blockDim(threadPerBlock); 
dim3 gridDim(nThreadBlocks);  

// kernel (only one kernel option for now)
void* kernelFunc = reinterpret_cast<void*>(pucchF234UciSegKernel);
cudaGetFuncBySymbol(&pLaunchCfg->kernelNodeParamsDriver.func, kernelFunc);

// populate kernel parameters
CUDA_KERNEL_NODE_PARAMS& kernelNodeParamsDriver = pLaunchCfg->kernelNodeParamsDriver;

kernelNodeParamsDriver.blockDimX                = blockDim.x;
kernelNodeParamsDriver.blockDimY                = blockDim.y;
kernelNodeParamsDriver.blockDimZ                = blockDim.z;

kernelNodeParamsDriver.gridDimX                 = gridDim.x;
kernelNodeParamsDriver.gridDimY                 = gridDim.y;
kernelNodeParamsDriver.gridDimZ                 = gridDim.z;

kernelNodeParamsDriver.extra                    = nullptr;
kernelNodeParamsDriver.sharedMemBytes           = 0;
}


void pucchF234UciSeg::getDescrInfo(uint16_t nF2MaxUcis, uint16_t nF3MaxUcis,
                                     size_t& dynDescrSizeBytes, size_t& dynDescrAlignBytes)
{
   dynDescrSizeBytes  = offsetof(pucchF234UciSegDynDescr_t, uciPrmsArray) +
                       static_cast<size_t>(nF2MaxUcis + nF3MaxUcis) * sizeof(perUciPrmsF234UciSeg_t);
   dynDescrAlignBytes = alignof(pucchF234UciSegDynDescr_t);
}

void pucchF234UciSeg::setup(uint16_t                         nF2Ucis,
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
                            cudaStream_t                     strm)
{
    if(m_nF2MaxUcis < nF2Ucis)
    {
        nF2Ucis = m_nF2MaxUcis;
    }
    if(m_nF3MaxUcis < nF3Ucis)
    {
        nF3Ucis = m_nF3MaxUcis;
    }
    pCpuDynDesc->nF2Ucis = nF2Ucis;
    pCpuDynDesc->nF3Ucis = nF3Ucis;
    pCpuDynDesc->nF2MaxUcis = m_nF2MaxUcis;

    pCpuDynDesc->pUciPayloadsGpu = uciPayloadsGpu;

    for(int uciIdx = 0; uciIdx < nF2Ucis; ++uciIdx)
    {
        pCpuDynDesc->uciPrmsArray[uciIdx].bitLenHarq               = F2UciPrms[uciIdx].bitLenHarq;
        pCpuDynDesc->uciPrmsArray[uciIdx].bitLenSr                 = F2UciPrms[uciIdx].bitLenSr;
        pCpuDynDesc->uciPrmsArray[uciIdx].bitLenCsiPart1           = F2UciPrms[uciIdx].bitLenCsiPart1;
        pCpuDynDesc->uciPrmsArray[uciIdx].uciSeg1PayloadByteOffset = F2OutOffsetsCpu[uciIdx].uciSeg1PayloadByteOffset;
        pCpuDynDesc->uciPrmsArray[uciIdx].harqPayloadByteOffset    = F2OutOffsetsCpu[uciIdx].harqPayloadByteOffset;
        pCpuDynDesc->uciPrmsArray[uciIdx].srPayloadByteOffset      = F2OutOffsetsCpu[uciIdx].srPayloadByteOffset;
        pCpuDynDesc->uciPrmsArray[uciIdx].csi1PayloadByteOffset    = F2OutOffsetsCpu[uciIdx].csi1PayloadByteOffset;
    }

    for(int uciIdx = 0; uciIdx < nF3Ucis; ++uciIdx)
    {
        const uint16_t dstIdx = m_nF2MaxUcis + uciIdx;
        pCpuDynDesc->uciPrmsArray[dstIdx].bitLenHarq               = F3UciPrms[uciIdx].bitLenHarq;
        pCpuDynDesc->uciPrmsArray[dstIdx].bitLenSr                 = F3UciPrms[uciIdx].bitLenSr;
        pCpuDynDesc->uciPrmsArray[dstIdx].bitLenCsiPart1           = F3UciPrms[uciIdx].bitLenCsiPart1;
        pCpuDynDesc->uciPrmsArray[dstIdx].uciSeg1PayloadByteOffset = F3OutOffsetsCpu[uciIdx].uciSeg1PayloadByteOffset;
        pCpuDynDesc->uciPrmsArray[dstIdx].harqPayloadByteOffset    = F3OutOffsetsCpu[uciIdx].harqPayloadByteOffset;
        pCpuDynDesc->uciPrmsArray[dstIdx].srPayloadByteOffset      = F3OutOffsetsCpu[uciIdx].srPayloadByteOffset;
        pCpuDynDesc->uciPrmsArray[dstIdx].csi1PayloadByteOffset    = F3OutOffsetsCpu[uciIdx].csi1PayloadByteOffset;
    }

    pucchF234UciSegKernelArgs_t& kernelArgs = m_kernelArgs;

    kernelArgs.pDynDescr = reinterpret_cast<pucchF234UciSegDynDescr_t*>(pGpuDynDesc);

    // Optional descriptor copy to GPU memory. Copy the full configured descriptor
    // (header + F2 capacity + F3 capacity entries) so the F3 partition at
    // [nF2MaxUcis..nF2MaxUcis+nF3Ucis) is always transferred, even when the
    // current slot's nF2Ucis is below the configured F2 capacity.
    if(enableCpuToGpuDescrAsyncCpy)
    {
        const size_t descrBytes = offsetof(pucchF234UciSegDynDescr_t, uciPrmsArray) +
                                 static_cast<size_t>(m_nF2MaxUcis + m_nF3MaxUcis) * sizeof(perUciPrmsF234UciSeg_t);
        CUDA_CHECK(cudaMemcpyAsync(pGpuDynDesc, pCpuDynDesc, descrBytes, cudaMemcpyHostToDevice, strm));
    }

    // select kernel (includes launch geometry). Populate launchCfg.
    kernelSelect(nF2Ucis, nF3Ucis, pLaunchCfg);
    pLaunchCfg->kernelArgs[0] = &m_kernelArgs.pDynDescr;
    pLaunchCfg->kernelNodeParamsDriver.kernelParams   = &(pLaunchCfg->kernelArgs[0]);
}
