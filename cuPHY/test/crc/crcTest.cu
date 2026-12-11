/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <gtest/gtest.h>
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#include "crc.hpp"
#include "crc.cuh"
#include "cuphy.h"
#include "cuphy.hpp"
#include "cuphy_internal.h"
#include "crc_decode.hpp"
#include "crc_encode.hpp"

using namespace crc;
using namespace cuphy_i;

// utility function for unit test
template <typename baseType>
unsigned long equalCount(baseType* a, baseType* b, unsigned long nElements, const std::string& label = "")
{
    unsigned long popCount = 0;
    for(unsigned long i = 0; i < nElements; i++)
    {
        popCount += a[i] != b[i];
        if(a[i] != b[i])
        {
            std::cout << label << "NOT EQUAL (" << std::dec << i << ") a: " << std::hex << a[i]
                      << " b: " << std::hex << b[i] << "\n";
        }
    }
    return popCount == 0;
}

template <typename baseType>
void linearToCoalesced(baseType*     coalescedData,
                       baseType*     linearData,
                       unsigned long nElements,
                       unsigned long elementSize,
                       unsigned long stride)
{
    for(unsigned long i = 0; i < nElements; i++)
    {
        for(unsigned long j = 0; j < elementSize; j++)
            coalescedData[j * stride + i] = linearData[i * elementSize + j];
    }
}

class PuschCrcDecodeHandle {
public:
    explicit PuschCrcDecodeHandle(int reverseBytes)
        : m_status(cuphyCreatePuschRxCrcDecode(&m_handle, reverseBytes))
    {
    }

    ~PuschCrcDecodeHandle()
    {
        if(m_handle != nullptr)
        {
            cuphyDestroyPuschRxCrcDecode(m_handle);
        }
    }

    PuschCrcDecodeHandle(PuschCrcDecodeHandle const&)            = delete;
    PuschCrcDecodeHandle& operator=(PuschCrcDecodeHandle const&) = delete;

    cuphyStatus_t status() const
    {
        return m_status;
    }

    bool valid() const
    {
        return m_status == CUPHY_STATUS_SUCCESS && m_handle != nullptr;
    }

    cuphyPuschRxCrcDecodeHndl_t get() const
    {
        return m_handle;
    }

private:
    cuphyPuschRxCrcDecodeHndl_t m_handle = nullptr;
    cuphyStatus_t               m_status = CUPHY_STATUS_SUCCESS;
};

cuphyStatus_t runPuschCrcDecode(uint32_t*    h_cbCRCs,
                                uint32_t*    h_tbCRCs,
                                uint8_t*     h_transportBlocks,
                                const uint8_t* h_codeBlocks,
                                const PerTbParams* h_tbPrmsArray,
                                uint32_t     nTBs,
                                uint32_t     totalByteSize,
                                uint32_t     totalNCodeBlocks,
                                uint32_t     totalTBPaddedByteSize,
                                int          reverseBytes,
                                bool         compareCompatibilityScan = false)
{
    try
    {
        PuschCrcDecodeHandle puschDecoder(reverseBytes);
        if(!puschDecoder.valid())
        {
            return puschDecoder.status();
        }
        cuphy::stream crcStream(cudaStreamNonBlocking);

        size_t puschDescSize = 0;
        size_t puschDescAlign = 0;
        cuphyStatus_t status = cuphyPuschRxCrcDecodeGetDescrInfo(&puschDescSize, &puschDescAlign);
        if(status != CUPHY_STATUS_SUCCESS)
        {
            return status;
        }

        cuphy::unique_pinned_ptr<uint8_t> h_puschDesc = cuphy::make_unique_pinned<uint8_t>(puschDescSize);
        cuphy::unique_device_ptr<uint8_t>     d_puschDesc       = cuphy::make_unique_device<uint8_t>(puschDescSize);
        cuphy::unique_device_ptr<uint8_t>     d_inputCodeBlocks = cuphy::make_unique_device<uint8_t>(totalByteSize);
        cuphy::unique_device_ptr<PerTbParams> d_puschTbParams   = cuphy::make_unique_device<PerTbParams>(nTBs);
        cuphy::unique_device_ptr<uint32_t>    d_decodeCBCRCs    = cuphy::make_unique_device<uint32_t>(totalNCodeBlocks);
        cuphy::unique_device_ptr<uint32_t>    d_decodeTBCRCs    = cuphy::make_unique_device<uint32_t>(nTBs);
        cuphy::unique_device_ptr<uint8_t>     d_decodedTBs      = cuphy::make_unique_device<uint8_t>(totalTBPaddedByteSize);

        CU_CHECK_EXCEPTION(cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(d_inputCodeBlocks.get()),
                                             h_codeBlocks,
                                             totalByteSize,
                                             crcStream.handle()));
        CU_CHECK_EXCEPTION(cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(d_puschTbParams.get()),
                                             h_tbPrmsArray,
                                             sizeof(PerTbParams) * nTBs,
                                             crcStream.handle()));

        std::vector<uint16_t> schUserIdxs(nTBs);
        for(uint32_t i = 0; i < nTBs; ++i)
        {
            schUserIdxs[i] = static_cast<uint16_t>(i);
        }

        cuphyPuschRxCrcDecodeLaunchCfg_t cbCrcLaunchCfg = {};
        cuphyPuschRxCrcDecodeLaunchCfg_t tbCrcLaunchCfg = {};
        status = cuphySetupPuschRxCrcDecode(puschDecoder.get(),
                                            nTBs,
                                            schUserIdxs.data(),
                                            d_decodeCBCRCs.get(),
                                            d_decodedTBs.get(),
                                            reinterpret_cast<uint32_t*>(d_inputCodeBlocks.get()),
                                            d_decodeTBCRCs.get(),
                                            h_tbPrmsArray,
                                            d_puschTbParams.get(),
                                            h_puschDesc.get(),
                                            d_puschDesc.get(),
                                            1,
                                            &cbCrcLaunchCfg,
                                            &tbCrcLaunchCfg,
                                            crcStream.handle());
        if(status != CUPHY_STATUS_SUCCESS)
        {
            return status;
        }

        CU_CHECK_EXCEPTION(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(d_decodeCBCRCs.get()), 0x5A,
                                           sizeof(uint32_t) * totalNCodeBlocks, crcStream.handle()));
        CU_CHECK_EXCEPTION(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(d_decodeTBCRCs.get()), 0x5A,
                                           sizeof(uint32_t) * nTBs, crcStream.handle()));
        CU_CHECK_EXCEPTION(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(d_decodedTBs.get()), 0x5A,
                                           totalTBPaddedByteSize, crcStream.handle()));
        CUresult status_k1 = launch_kernel(cbCrcLaunchCfg.kernelNodeParamsDriver, crcStream.handle());
        CUresult status_k2 = launch_kernel(tbCrcLaunchCfg.kernelNodeParamsDriver, crcStream.handle());
        if((status_k1 != CUDA_SUCCESS) || (status_k2 != CUDA_SUCCESS))
        {
            return CUPHY_STATUS_INTERNAL_ERROR;
        }
        CU_CHECK_EXCEPTION(cuMemcpyDtoHAsync(h_cbCRCs, reinterpret_cast<CUdeviceptr>(d_decodeCBCRCs.get()),
                                             sizeof(uint32_t) * totalNCodeBlocks, crcStream.handle()));
        CU_CHECK_EXCEPTION(cuMemcpyDtoHAsync(h_tbCRCs, reinterpret_cast<CUdeviceptr>(d_decodeTBCRCs.get()),
                                             sizeof(uint32_t) * nTBs, crcStream.handle()));
        CU_CHECK_EXCEPTION(cuMemcpyDtoHAsync(h_transportBlocks, reinterpret_cast<CUdeviceptr>(d_decodedTBs.get()),
                                             totalTBPaddedByteSize, crcStream.handle()));
        CU_CHECK_EXCEPTION(cuStreamSynchronize(crcStream.handle()));

        if(compareCompatibilityScan)
        {
            const std::vector<uint32_t> precomputedCbCRCs(h_cbCRCs, h_cbCRCs + totalNCodeBlocks);
            const std::vector<uint32_t> precomputedTbCRCs(h_tbCRCs, h_tbCRCs + nTBs);
            const std::vector<uint8_t> precomputedTBs(h_transportBlocks, h_transportBlocks + totalTBPaddedByteSize);
            uint32_t maxNCBsPerTB = 0;
            uint32_t maxTBByteSize = 0;
            for(uint32_t tb = 0; tb < nTBs; ++tb)
            {
                maxNCBsPerTB = std::max(maxNCBsPerTB, h_tbPrmsArray[tb].num_CBs);
                maxTBByteSize = std::max(maxTBByteSize, h_tbPrmsArray[tb].nDataBytes);
            }
            CU_CHECK_EXCEPTION(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(d_decodeCBCRCs.get()), 0xA5,
                                               sizeof(uint32_t) * totalNCodeBlocks, crcStream.handle()));
            CU_CHECK_EXCEPTION(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(d_decodeTBCRCs.get()), 0xA5,
                                               sizeof(uint32_t) * nTBs, crcStream.handle()));
            CU_CHECK_EXCEPTION(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(d_decodedTBs.get()), 0xA5,
                                               totalTBPaddedByteSize, crcStream.handle()));
            status = cuphyCRCDecode(d_decodeCBCRCs.get(),
                                    d_decodeTBCRCs.get(),
                                    d_decodedTBs.get(),
                                    reinterpret_cast<uint32_t*>(d_inputCodeBlocks.get()),
                                    d_puschTbParams.get(),
                                    nTBs,
                                    maxNCBsPerTB,
                                    maxTBByteSize,
                                    reverseBytes,
                                    0,
                                    1,
                                    0,
                                    crcStream.handle());
            if(status != CUPHY_STATUS_SUCCESS)
            {
                return status;
            }
            CU_CHECK_EXCEPTION(cuMemcpyDtoHAsync(h_cbCRCs, reinterpret_cast<CUdeviceptr>(d_decodeCBCRCs.get()),
                                                 sizeof(uint32_t) * totalNCodeBlocks, crcStream.handle()));
            CU_CHECK_EXCEPTION(cuMemcpyDtoHAsync(h_tbCRCs, reinterpret_cast<CUdeviceptr>(d_decodeTBCRCs.get()),
                                                 sizeof(uint32_t) * nTBs, crcStream.handle()));
            CU_CHECK_EXCEPTION(cuMemcpyDtoHAsync(h_transportBlocks, reinterpret_cast<CUdeviceptr>(d_decodedTBs.get()),
                                                 totalTBPaddedByteSize, crcStream.handle()));
            CU_CHECK_EXCEPTION(cuStreamSynchronize(crcStream.handle()));
            if(!std::equal(precomputedCbCRCs.begin(), precomputedCbCRCs.end(), h_cbCRCs) ||
               !std::equal(precomputedTbCRCs.begin(), precomputedTbCRCs.end(), h_tbCRCs) ||
               !std::equal(precomputedTBs.begin(), precomputedTBs.end(), h_transportBlocks))
            {
                return CUPHY_STATUS_INTERNAL_ERROR;
            }
        }

        return CUPHY_STATUS_SUCCESS;
    }
    catch(const std::exception& e)
    {
        return CUPHY_STATUS_INTERNAL_ERROR;
    }
}

static inline void fillRandomBytes(uint8_t* dst, size_t numBytes)
{
    for(size_t i = 0; i < numBytes; ++i)
    {
        dst[i] = static_cast<uint8_t>(rand());
    }
}

int CRC_GPU_UPLINK_PUSCH_TEST(bool timeIt, bool compareCompatibilityScan = false)
{
    (void)timeIt;
    const uint32_t nTBs = MAX_N_TBS_SUPPORTED;
    std::vector<uint32_t> nCodeBlocks(nTBs);
    std::vector<uint32_t> codeBlockByteSizes(nTBs);
    std::vector<uint32_t> codeBlockDataByteSizes(nTBs);
    std::vector<uint32_t> CBPaddingByteSizes(nTBs);
    std::vector<uint32_t> crcByteSizes(nTBs);
    std::vector<uint32_t> totalCodeBlockByteSizes(nTBs);
    std::vector<uint32_t> tbPaddedByteSizes(nTBs);
    uint32_t totalByteSize         = 0;
    uint32_t totalNCodeBlocks      = 0;
    uint32_t totalTBPaddedByteSize = 0;
    // Same CRC value for each code block, code blocks are all the same
    // linear input layout : cb1|crc1, cb2|crc2, ...

    for(int i = 0; i < nTBs; i++)
    {
        if(i == 1)
        {
            nCodeBlocks[i]        = 1;
            crcByteSizes[i]       = 2;
            codeBlockByteSizes[i] = 333;
        }
        else if(i == 2)
        {
            nCodeBlocks[i]        = 1;
            crcByteSizes[i]       = 3;
            codeBlockByteSizes[i] = 945;
        }

        else
        {
            codeBlockByteSizes[i] = 1007;
            nCodeBlocks[i]        = 6;
            crcByteSizes[i]       = 3;
        }
        totalNCodeBlocks += nCodeBlocks[i];
        codeBlockDataByteSizes[i]  = codeBlockByteSizes[i] - crcByteSizes[i];
        CBPaddingByteSizes[i]      = (MAX_BYTES_PER_CODE_BLOCK - (codeBlockByteSizes[i] % MAX_BYTES_PER_CODE_BLOCK)) % MAX_BYTES_PER_CODE_BLOCK;
        totalCodeBlockByteSizes[i] = codeBlockByteSizes[i] + CBPaddingByteSizes[i];
        totalByteSize += totalCodeBlockByteSizes[i] * nCodeBlocks[i];
        tbPaddedByteSizes[i] = (codeBlockDataByteSizes[i] + (nCodeBlocks[i] == 1 ? crcByteSizes[i] : 0)) * nCodeBlocks[i] +
                               (4 - (nCodeBlocks[i] * (codeBlockDataByteSizes[i] + (nCodeBlocks[i] == 1 ? crcByteSizes[i] : 0)) % 4)) % 4;
        totalTBPaddedByteSize += tbPaddedByteSizes[i];
    }

    std::vector<PerTbParams> tbPrmsArray(nTBs);
    std::vector<uint8_t>     linearInput(totalByteSize, 0);
    std::vector<uint32_t>    goldenCRCs(totalNCodeBlocks, 0);
    std::vector<uint8_t>     goldenTransportBlocks(totalTBPaddedByteSize, 0);
    std::vector<uint8_t>     transportBlocks(totalTBPaddedByteSize, 0);
    uint8_t*                 codeBlocks = linearInput.data();
    std::vector<uint32_t>    crcs(totalNCodeBlocks, 0);
    std::vector<uint32_t>    tbCRCs(nTBs, 0);
    memset(tbPrmsArray.data(), 0, sizeof(PerTbParams) * tbPrmsArray.size());
    uint32_t tbBytes      = 0;
    uint32_t totalCBBytes = 0;
    uint32_t totalCBs     = 0;
    for(int t = 0; t < nTBs; t++)
    {
        // Build transport block
        uint32_t cbBytes = 0;

        for(int i = 0; i < nCodeBlocks[t]; i++)
        {
            fillRandomBytes(goldenTransportBlocks.data() + tbBytes + cbBytes,
                            codeBlockDataByteSizes[t]);
            cbBytes += codeBlockDataByteSizes[t];
        }

        // last code block contains TB CRC in the last 3 bytes
        if(nCodeBlocks[t] > 1)
        {
            uint32_t golden_tbCRC = computeCRC<uint32_t, 24>(goldenTransportBlocks.data() + tbBytes,
                                                             codeBlockDataByteSizes[t] * nCodeBlocks[t] - crcByteSizes[t],
                                                             G_CRC_24_A,
                                                             0,
                                                             1);
            for(int j = 0; j < crcByteSizes[t]; j++)
                goldenTransportBlocks[tbBytes + nCodeBlocks[t] * codeBlockDataByteSizes[t] - crcByteSizes[t] + j] =
                    (golden_tbCRC >> (crcByteSizes[t] - 1 - j) * 8) & 0xFF;
        }
        // compute CB crcs
        for(int i = 0; i < nCodeBlocks[t]; i++)
        {
            uint8_t* cbPtr  = linearInput.data() + i * totalCodeBlockByteSizes[t] + totalCBBytes;
            uint8_t* crcPtr = (cbPtr + codeBlockDataByteSizes[t]);
            memcpy(cbPtr,
                   goldenTransportBlocks.data() + i * codeBlockDataByteSizes[t] + tbBytes,
                   codeBlockDataByteSizes[t]);
            uint32_t crc;
            if(nCodeBlocks[t] == 1)
            {
                if(codeBlockDataByteSizes[t] <= MAX_SMALL_A_BYTES)
                {
                    crc = computeCRC<uint32_t, 16>((uint8_t*)cbPtr,
                                                   codeBlockDataByteSizes[t],
                                                   G_CRC_16,
                                                   0,
                                                   1);
                }
                else
                    crc = computeCRC<uint32_t, 24>((uint8_t*)cbPtr,
                                                   codeBlockDataByteSizes[t],
                                                   G_CRC_24_A,
                                                   0,
                                                   1);
                for(int j = 0; j < crcByteSizes[t]; j++)
                    goldenTransportBlocks[tbBytes + nCodeBlocks[t] * codeBlockDataByteSizes[t] /*- crcByteSizes[t]*/ + j] =
                        (crc >> (crcByteSizes[t] - 1 - j) * 8) & 0xFF;
            }

            else

                crc = computeCRC<uint32_t, 24>((uint8_t*)cbPtr,
                                               codeBlockDataByteSizes[t],
                                               G_CRC_24_B,
                                               0,
                                               1);

            for(int j = 0; j < crcByteSizes[t]; j++)
                crcPtr[j] = (crc >> (crcByteSizes[t] - 1 - j) * 8) & 0xFF;
            goldenCRCs[totalCBs] = 0;
            totalCBs++;
            memset(cbPtr + codeBlockByteSizes[t], 0, CBPaddingByteSizes[t]);
        }
        tbPrmsArray[t].num_CBs             = nCodeBlocks[t];
        tbPrmsArray[t].K                   = codeBlockByteSizes[t] * 8;
        tbPrmsArray[t].F                   = 0;
        tbPrmsArray[t].firstCodeBlockIndex = 0;
        tbPrmsArray[t].nDataBytes          = tbPaddedByteSizes[t];
        tbBytes += tbPaddedByteSizes[t];
        totalCBBytes += nCodeBlocks[t] * totalCodeBlockByteSizes[t];
    }

#if 0
    std::cout << "CBs:\n";
    for (int i = 0; i < totalByteSize; i++)
        std::cout << std::hex << (unsigned short)linearInput[i] << ",";
    std::cout << "\n";

    std::cout << "TB:\n";
    for (int i = 0; i < totalTBPaddedByteSize; i++)
        std::cout << std::hex << (unsigned short)goldenTransportBlocks[i] << ",";
    std::cout << "\n";
#endif

    cuphyStatus_t status = runPuschCrcDecode(crcs.data(),
                                             tbCRCs.data(),
                                             transportBlocks.data(),
                                             codeBlocks,
                                             tbPrmsArray.data(),
                                             nTBs,
                                             totalByteSize,
                                             totalNCodeBlocks,
                                             totalTBPaddedByteSize,
                                             0,
                                             compareCompatibilityScan);

    int passed = 0;

    if(status != CUPHY_STATUS_SUCCESS)
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT,  "CRC: CUPHY ERROR");
    else
    {
        passed = equalCount(crcs.data(), goldenCRCs.data(), totalNCodeBlocks, "CB CRC ");
        passed &= equalCount(transportBlocks.data(), goldenTransportBlocks.data(), totalTBPaddedByteSize, "TB DATA");

        for(int i = 0; i < nTBs; i++)
        {
            passed &= (tbCRCs[i] == 0);
            if(tbCRCs[i] != 0)
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT,  "TB[{}] CRC not equal to 0: {}", i, tbCRCs[i]);
        }
    }

    return passed;
}

// pyAerial CrcEncoder entry point (cuphySetupCrcEncode, inputIsBitRev = 1):
// inputIsBitRev=true => producesAlignedBitRevBuffer is always false; the TB kernel takes the raw-fallback path.
//   numCBs > 1                                           -> per-CB CRC24B + per-TB CRC24A
//   numCBs == 1, payload  > MAX_CB_BYTE_SIZE_FOR_CRC16   -> single CRC24A, no separate TB CRC
//   numCBs == 1, payload <= MAX_CB_BYTE_SIZE_FOR_CRC16   -> single CRC16,  no separate TB CRC
//     Only this path reaches G_CRC_16_X16_P_LUT; the Direct path's aligned CB kernel has its own CRC16 branch
//     (its own useCrc16 branch), so the two entry points exercise different CRC16 code.
int CRC_GPU_DOWNLINK_PDSCH(bool timeIt, uint32_t numCBs = 2, uint32_t cbByteSize = 1056)
{
    const uint32_t nTBs = 2;
    const bool     singleCb  = (numCBs == 1);
    const uint32_t crcBytes  = (singleCb && (cbByteSize <= MAX_CB_BYTE_SIZE_FOR_CRC16))
                                   ? SMALL_L_BYTES
                                   : LARGE_L_BYTES;
    std::vector<uint32_t> nCodeBlocks(nTBs);
    std::vector<uint32_t> crcByteSizes(nTBs);
    std::vector<uint32_t> codeBlockByteSizes(nTBs);
    std::vector<uint32_t> codeBlockDataByteSizes(nTBs);
    std::vector<uint32_t> cbPaddingByteSizes(nTBs);
    std::vector<uint32_t> fillerByteSizes(nTBs);
    std::vector<uint32_t> tensorStrideByteSizes(nTBs);
    std::vector<uint32_t> totalCodeBlockByteSizes(nTBs);
    std::vector<uint32_t> tbPaddedByteSizes(nTBs);
    uint32_t totalNCodeBlocks    = 0;
    uint32_t totalInTBByteSize   = 0;
    uint32_t totalOutTBByteSizes = 0;
    uint32_t ratio               = sizeof(uint32_t) / sizeof(uint8_t);

    for(int i = 0; i < nTBs; i++)
    {
        codeBlockByteSizes[i]    = cbByteSize;
        crcByteSizes[i]          = crcBytes;
        nCodeBlocks[i]           = numCBs;
        fillerByteSizes[i]       = 0;
        tensorStrideByteSizes[i] = 0;

        codeBlockDataByteSizes[i] = codeBlockByteSizes[i] - crcByteSizes[i] - fillerByteSizes[i];
        totalNCodeBlocks += nCodeBlocks[i];
        tbPaddedByteSizes[i] = codeBlockDataByteSizes[i] * nCodeBlocks[i] +
                               (singleCb ? crcByteSizes[i] : 0);
        tbPaddedByteSizes[i] += (4 - (tbPaddedByteSizes[i] % 4)) % 4;
        totalInTBByteSize += tbPaddedByteSizes[i];
        totalCodeBlockByteSizes[i] = codeBlockByteSizes[i] + tensorStrideByteSizes[i];
        cbPaddingByteSizes[i]      = (4 - totalCodeBlockByteSizes[i] % 4) % 4;
        totalCodeBlockByteSizes[i] += cbPaddingByteSizes[i];
        totalOutTBByteSizes += totalCodeBlockByteSizes[i] * nCodeBlocks[i]; // should be a multiple of 4
    }

    std::vector<PdschPerTbParams> tbPrmsArray(nTBs);
    std::vector<uint8_t>  goldenTransportBlocks(totalInTBByteSize, 0);
    std::vector<uint32_t> crcs(totalNCodeBlocks, 0);
    std::vector<uint32_t> tbCRCs(nTBs, 0);
    std::vector<uint32_t> goldenTBCRCs(nTBs, 0);
    std::vector<uint32_t> goldenCRCs(totalNCodeBlocks, 0);
    std::vector<uint8_t>  codeBlocks(totalOutTBByteSizes, 0);
    memset(tbPrmsArray.data(), 0, sizeof(PdschPerTbParams) * tbPrmsArray.size());

    uint32_t tbOutBytes = 0;
    uint32_t tbBytes    = 0;
    uint8_t* outputs    = codeBlocks.data();
    for(int t = 0; t < nTBs; t++)
    {
        uint32_t cbBytes    = 0;
        uint32_t cbOutBytes = 0;
        for(int i = 0; i < nCodeBlocks[t]; i++)
        {
            // Set the input
            fillRandomBytes(goldenTransportBlocks.data() + tbBytes + cbBytes,
                            codeBlockDataByteSizes[t]);
            memcpy(outputs + tbOutBytes + cbOutBytes,
                   goldenTransportBlocks.data() + tbBytes + cbBytes,
                   codeBlockDataByteSizes[t]);
            cbBytes += codeBlockDataByteSizes[t];
            cbOutBytes += totalCodeBlockByteSizes[t];
        }
        tbPrmsArray[t].num_CBs             = nCodeBlocks[t];
        tbPrmsArray[t].K                   = codeBlockByteSizes[t] * 8;
        tbPrmsArray[t].F                   = 0;
        tbPrmsArray[t].firstCodeBlockIndex = 0;
        // Add tbSize, tbStartOffset and paddingBytes fields
        tbPrmsArray[t].tbSize        = singleCb
                                           ? (codeBlockDataByteSizes[t] + crcByteSizes[t])
                                           : (codeBlockDataByteSizes[t] * nCodeBlocks[t] - 3);
        tbPrmsArray[t].tbStartOffset = (t == 0) ? 0 : (tbPrmsArray[t - 1].tbStartOffset + tbPrmsArray[t - 1].tbSize);
        tbPrmsArray[t].tbStartAddr   = nullptr; // not used in CRC encode
        //tbPrmsArray[t].paddingBytes  = tbPaddedByteSizes[t] - tbPrmsArray[t].tbSize;
        tbPrmsArray[t].cumulativeTbSizePadding =  tbPaddedByteSizes[t] + ((t == 0) ? 0 : tbPrmsArray[t-1].cumulativeTbSizePadding);
        tbPrmsArray[t].testModel               =  0; // Assume no cell is in testing mode

        // Zero the CRC placeholder
        if(singleCb)
        {
            memset(goldenTransportBlocks.data() + tbBytes + codeBlockDataByteSizes[t],
                   0,
                   crcByteSizes[t]);
        }
        else
        {
            memset(goldenTransportBlocks.data() + tbBytes +
                       nCodeBlocks[t] * codeBlockDataByteSizes[t] - 3,
                   0,
                   3);
            memset(outputs + tbOutBytes + (nCodeBlocks[t] - 1) * totalCodeBlockByteSizes[t] +
                       codeBlockDataByteSizes[t] - 3,
                   0,
                   3);
        }
        tbBytes += tbPaddedByteSizes[t];
        tbOutBytes += totalCodeBlockByteSizes[t] * nCodeBlocks[t];
    }

    //input
    cuphy::unique_device_ptr<uint32_t>    d_transportBlocks = cuphy::make_unique_device<uint32_t>(totalInTBByteSize / ratio);
    cuphy::unique_device_ptr<PdschPerTbParams> d_tbPrmsArray     = cuphy::make_unique_device<PdschPerTbParams>(nTBs);

    //output

    cuphy::unique_device_ptr<uint32_t> d_CBCRCs     = cuphy::make_unique_device<uint32_t>(nTBs * nCodeBlocks[0]);
    cuphy::unique_device_ptr<uint32_t> d_TBCRCs     = cuphy::make_unique_device<uint32_t>(nTBs);
    cuphy::unique_device_ptr<uint8_t>  d_codeBlocks = cuphy::make_unique_device<uint8_t>(totalOutTBByteSizes);

    cudaMemcpy(d_transportBlocks.get(), reinterpret_cast<uint32_t*>(goldenTransportBlocks.data()), totalInTBByteSize, cudaMemcpyHostToDevice);

    //cudaMemcpy(d_codeBlocks.get(), (uint8_t*)codeBlocks, totalOutTBByteSizes, cudaMemcpyHostToDevice);

    CUDA_CHECK(cudaMemcpy(d_tbPrmsArray.get(), tbPrmsArray.data(), sizeof(PdschPerTbParams) * nTBs, cudaMemcpyHostToDevice));

    // Allocate launch config struct.
    std::unique_ptr<cuphyCrcEncodeLaunchConfig> crc_hndl = std::make_unique<cuphyCrcEncodeLaunchConfig>();

    // Allocate descriptors and setup rate matching component
    uint8_t       desc_async_copy = 1; // Copy descriptor to the GPU during setup. And set TB-CRCs to 0.
    size_t        desc_size = 0, alloc_size = 0;
    cuphyStatus_t status = cuphyCrcEncodeGetDescrInfo(&desc_size, &alloc_size);
    if(status != CUPHY_STATUS_SUCCESS)
    {
        printf("cuphyCrcEncodeGetDescrInfo error %d\n", status);
        return 0;
    }
    cuphy::unique_device_ptr<uint8_t> d_crc_encode_desc = cuphy::make_unique_device<uint8_t>(desc_size);
    cuphy::unique_pinned_ptr<uint8_t> h_crc_encode_desc = cuphy::make_unique_pinned<uint8_t>(desc_size);

    cudaStream_t cuda_strm = 0;

    status = cuphySetupCrcEncode(crc_hndl.get(),
                                 d_CBCRCs.get(),
                                 d_TBCRCs.get(),
                                 d_transportBlocks.get(),
                                 1,
                                 d_codeBlocks.get(),
                                 d_tbPrmsArray.get(),
                                 nTBs,
                                 nCodeBlocks[0],
                                 tbPaddedByteSizes[0],
                                 0,
                                 false,
                                 h_crc_encode_desc.get(),
                                 d_crc_encode_desc.get(),
                                 desc_async_copy,
                                 cuda_strm);

    if(status != CUPHY_STATUS_SUCCESS)
    {
        throw std::runtime_error("Invalid argument(s) for cuphySetupCrcEncode");
    }

    // CRC has 2 kernels right now
    CUresult status_k1 = launch_kernel(crc_hndl.get()->m_kernelNodeParams[0], cuda_strm);
    CUresult status_k2 = launch_kernel(crc_hndl.get()->m_kernelNodeParams[1], cuda_strm);
    if((status_k1 != CUDA_SUCCESS) ||
       (status_k2 != CUDA_SUCCESS))
    {
        throw std::runtime_error("CRC Encode error(s)");
    }

    CUDA_CHECK(cudaStreamSynchronize(cuda_strm));

    CUDA_CHECK(cudaMemcpy(crcs.data(), d_CBCRCs.get(), totalNCodeBlocks * sizeof(uint32_t), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy(tbCRCs.data(), d_TBCRCs.get(), nTBs * sizeof(uint32_t), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy(codeBlocks.data(), d_codeBlocks.get(), totalOutTBByteSizes, cudaMemcpyDeviceToHost));

    tbOutBytes = 0;
    tbBytes    = 0;

    int passed = 1;

    for(int t = 0; t < nTBs; t++)
    {
        if(!singleCb)
        {
            // compute TB crcs
            uint32_t tbcrc  = computeCRC<uint32_t, 24>(goldenTransportBlocks.data() + tbBytes,
                                                      codeBlockDataByteSizes[t] * nCodeBlocks[t] - 3,
                                                      G_CRC_24_A,
                                                      0,
                                                      1);
            goldenTBCRCs[t] = tbcrc;

            // Compare standalone per-TB CRC w/ per-TB CRC inserted in code blocks buffer
            // Compute pointer to per-TB CRC in the CB buffer. Subtract 6 because of 3B for per-TB CRC
            // and 3 for per-CB CRC.
            // Anchor on codeBlockByteSizes[t], not totalCodeBlockByteSizes[t]: cbPaddingByteSizes pads the latter
            // to a word and the kernel writes the TB CRC before that padding. They differ when cbByteSize % 4 != 0.
            uint8_t* tmp           = codeBlocks.data() + (nCodeBlocks[t] - 1) * totalCodeBlockByteSizes[t] +
                                     codeBlockByteSizes[t] + tbOutBytes - 6;
            uint32_t gpu_perTB_crc = 0;
            for(int byte_id = 0; byte_id < 3; byte_id++)
            {
                gpu_perTB_crc |= ((*(tmp + byte_id)) << (byte_id * 8)); // Assume CRC written least significant byte of 24bits first (lower addr)
            }

            if(tbcrc != gpu_perTB_crc)
            {
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "TB {}: Standalone per-TB CRC {} mismatch w/ CRC inserted in CB buffer {}", t, tbcrc, gpu_perTB_crc);
                passed = 0;
            }
        }

        // compute CB crcs
        for(int i = 0; i < nCodeBlocks[t]; i++)
        {
            uint8_t* cbPtr = codeBlocks.data() + i * totalCodeBlockByteSizes[t] + tbOutBytes;
            // TODO It'd be better not to use the buffer (pointed by cbPtr) w/ the GPU generated CRCs to compute the CPU CRCs.
            uint32_t crc;
            if(singleCb)
            {
                crc = (codeBlockDataByteSizes[t] <= MAX_SMALL_A_BYTES)
                          ? computeCRC<uint32_t, 16>((uint8_t*)cbPtr,
                                                     codeBlockDataByteSizes[t],
                                                     G_CRC_16,
                                                     0,
                                                     1)
                          : computeCRC<uint32_t, 24>((uint8_t*)cbPtr,
                                                     codeBlockDataByteSizes[t],
                                                     G_CRC_24_A,
                                                     0,
                                                     1);
            }
            else
            {
                crc = computeCRC<uint32_t, 24>((uint8_t*)cbPtr,
                                               codeBlockDataByteSizes[t],
                                               G_CRC_24_B,
                                               0,
                                               1);
            }

            goldenCRCs[t * nCodeBlocks[t] + i] = crc;

            // Also compare the per-CB CRCs CRC written in the CB buffer w/ the standalone per-CB CRC.
            uint8_t* tmp           = cbPtr + codeBlockDataByteSizes[t];
            uint32_t gpu_perCB_crc = 0;
            for(uint32_t byte_id = 0; byte_id < crcByteSizes[t]; byte_id++)
            {
                gpu_perCB_crc |= ((*(tmp + byte_id)) << (byte_id * 8)); // Assume CRC written least significant byte of 24bits first (lower addr)
            }
            if(crc != gpu_perCB_crc)
            {
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "TB {}, CB {}: Standalone per-CB CRC {} mismatch w/ CRC inserted in CB buffer {}", t, i, crc, gpu_perCB_crc);
                passed = 0;
            }
        }
        tbBytes += tbPaddedByteSizes[t];
        tbOutBytes += nCodeBlocks[t] * totalCodeBlockByteSizes[t];
    }

    if(status != CUPHY_STATUS_SUCCESS)
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT,  "CRC: CUPHY ERROR");
    else
    {
        // uint32_t* gt = (uint32_t*)goldenTransportBlocks;
        passed &= equalCount(crcs.data(), goldenCRCs.data(), totalNCodeBlocks, "CB CRC ");
        // passed &= equalCount(transportBlocks, gt, totalTBPaddedByteSize / ratio, "TB DATA");

        for(int i = 0; i < nTBs; i++)
        {
            passed &= (tbCRCs[i] == goldenTBCRCs[i]);
            if(tbCRCs[i] != goldenTBCRCs[i])
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT,  "TB[{}] CRC: {} not equal to goldenTBCRCs: {}", i, tbCRCs[i], goldenTBCRCs[i]);
        }
    }

    return passed;
}

// --- Terminology used from here down (CRC_GPU_DOWNLINK_PDSCH_DIRECT and the CrcDirectPathSweep tests) ---
// "data"    = CB bytes excluding CRC, matching crc.cu's numCbDataBytes and this file's codeBlockDataByteSizes/tbDataByteSize.
// "payload" = crc.cu's numPayloadBits (K - F), which INCLUDES the CRC bits.
// "REF"     = the expected value computed on the host; "DUT" = what the kernels actually produced.
static inline uint8_t bitRevByte(uint8_t b)
{
    b = static_cast<uint8_t>(((b & 0xF0u) >> 4) | ((b & 0x0Fu) << 4));
    b = static_cast<uint8_t>(((b & 0xCCu) >> 2) | ((b & 0x33u) << 2));
    b = static_cast<uint8_t>(((b & 0xAAu) >> 1) | ((b & 0x55u) << 1));
    return b;
}

// reverses the order of the low numBits bits of a 32-bit value (bit 0 swaps with bit numBits-1, bit 1 with numBits-2, and so on)
static inline uint32_t bitRevWord(uint32_t v, uint32_t numBits)
{
    uint32_t r = 0;
    for(uint32_t i = 0; i < numBits; i++) {
        if(v & (1u << i)) {
            r |= 1u << (numBits - 1 - i);
        }
    }
    return r;
}

struct CrcEncodeReusedState
{
    std::unique_ptr<cuphyCrcEncodeLaunchConfig> cfg;
    cuphy::unique_device_ptr<uint8_t>           d_desc;
    cuphy::unique_pinned_ptr<uint8_t>           h_desc;
};

// This func exercises cuphySetupCrcEncode with inputIsBitRev = 0
// (CRC_GPU_DOWNLINK_PDSCH covers inputIsBitRev = 1).
// We test crc.cu's producesAlignedBitRevBuffer path, which gives test coverage on "TB kernel" and "aligned CB kernel".
// The general CB kernel is covered by the CRC_GPU_DOWNLINK_PDSCH tests above instead.
//
// Test options on padding and alignment:
// - "misalignByteSizesPerTb" to test a non-word-aligned tbStartOffset for TB.
// - per-TB numCBsPerTb/cbByteSizesPerTb vectors build heterogeneous multi-TB configs.
//
// Steps:
//   1. Derive each TB's CB sizes, word counts, and input/output byte totals.
//   2. Build the host-side input: random data per CB, last CB's tail zeroed as the TB-CRC placeholder.
//   3. Allocate device buffers, H2D-copy the input (one TB at a time), then call cuphySetupCrcEncode and launch its TB and CB kernels.
//   4. D2H-copy the TB-CRC registers and CB output bytes.
//   5. Compute the REF CRCs from that same input (TB: CRC24A; per-CB: CRC24B, or CRC24A/CRC16 when single-CB),
//      then compare them plus every CB data byte against what the kernels produced.
//
// To detect Out-Of-Bound (OOB) read at the end of each TB, we make one exact-sized allocation per TB.
// Reason: If all TBs are allocated in one memory alloc, a read past tbSize will land in the next TB, 
//         not triggering memcheck error in compute-sanitizer.
// Separate allocations only help while the allocator leaves a gap after each TB. Pass "--padding" to
// compute-sanitizer to guarantee one: without it, detection is missed whenever tbSize is a multiple of
// the cudaMalloc granularity.
//
// On REF:
// - REF is derived only from the host input, never from d_codeBlocks, so a corrupted data byte fails both the byte check and the CRC check.
// - REF is computed here, not in step 2, so REF and its comparison share one nested TB/CB loop and its cbRawPtr/cbOutPtr offsets.
int CRC_GPU_DOWNLINK_PDSCH_DIRECT(bool timeIt,
                                  const std::vector<uint32_t>& numCBsPerTb,
                                  const std::vector<uint32_t>& cbByteSizesPerTb,
                                  const std::vector<uint32_t>& misalignByteSizesPerTb,
                                  uint32_t                     fillerBits = 0,
                                  bool                         perTbDeviceAllocs = false,
                                  CrcEncodeReusedState*        reusedState = nullptr,
                                  std::optional<bool>          expectedAlignedTbPath = std::nullopt)
{
    (void)timeIt;
    if(numCBsPerTb.size() != cbByteSizesPerTb.size()) {
        throw std::runtime_error("numCBsPerTb and cbByteSizesPerTb must be the same length");
    }
    if(misalignByteSizesPerTb.size() != numCBsPerTb.size()) {
        throw std::runtime_error("misalignByteSizesPerTb and numCBsPerTb must be the same length");
    }

    // Step 1: Derive each TB's sizes and offsets.
    const uint32_t nTBs = static_cast<uint32_t>(numCBsPerTb.size());
    std::vector<uint32_t> codeBlockDataByteSizes(nTBs);
    std::vector<uint32_t> numCbWords(nTBs);
    std::vector<uint32_t> paddedCbByteSizes(nTBs);
    std::vector<uint32_t> tbPaddedByteSizes(nTBs);
    std::vector<uint32_t> crcOutputWordOffset(nTBs);
    std::vector<bool>     singleCbPerTb(nTBs);
    std::vector<uint32_t> crcByteSizesPerTb(nTBs);
    uint32_t totalInTBByteSize = 0;
    uint32_t totalOutCbByteSize = 0;
    uint32_t maxTBByteSize = 0;
    const uint32_t maxNCBsPerTB = *std::max_element(numCBsPerTb.begin(), numCBsPerTb.end()); // for cuphySetupCrcEncode's grid sizing

    // Derive each TB's CB sizes, word counts, and output-buffer/input-buffer byte totals.
    for(uint32_t t = 0; t < nTBs; t++) {
        singleCbPerTb[t] = (numCBsPerTb[t] == 1);
        crcByteSizesPerTb[t] = (singleCbPerTb[t] && (cbByteSizesPerTb[t] <= MAX_CB_BYTE_SIZE_FOR_CRC16)) ? SMALL_L_BYTES : LARGE_L_BYTES;
        const uint32_t K          = cbByteSizesPerTb[t] * 8;
        const uint32_t numCrcBits = crcByteSizesPerTb[t] * 8;
        // K' % 8 == 0 always (TBS quantization in 38.214) and F = K - K', so F % 8 == K % 8.
        if((fillerBits % 8) != (K % 8)) {
            throw std::invalid_argument("fillerBits must match K mod 8");
        }
        // K - F - CRC is the CB's payload. Checked before uint subtraction.
        if(K <= fillerBits + numCrcBits) {
            throw std::invalid_argument("fillerBits leaves no CB data bytes");
        }
        // Mirrors crc.cu's numCodeBlockDataBytes derivation; identical to cbByteSize - crcBytes when fillerBits == 0.
        codeBlockDataByteSizes[t] = div_round_up<uint32_t>(K - fillerBits - numCrcBits, 8);
        numCbWords[t] = div_round_up<uint32_t>(cbByteSizesPerTb[t], sizeof(uint32_t));

        // Pad each CB according to logic of crc.cu's CB kernels (aligned CB kernel and general CB kernel have the same padding).
        paddedCbByteSizes[t] = numCbWords[t] * sizeof(uint32_t);
        crcOutputWordOffset[t] = (t == 0) ? 0
                                          : (crcOutputWordOffset[t - 1] +
                                             (paddedCbByteSizes[t - 1] * numCBsPerTb[t - 1]) / sizeof(uint32_t));
        totalOutCbByteSize += paddedCbByteSizes[t] * numCBsPerTb[t];
        uint32_t tbPadded = codeBlockDataByteSizes[t] * numCBsPerTb[t] + (singleCbPerTb[t] ? crcByteSizesPerTb[t] : 0);
        tbPadded += (sizeof(uint32_t) - (tbPadded % sizeof(uint32_t))) % sizeof(uint32_t);
        tbPaddedByteSizes[t] = tbPadded;
        totalInTBByteSize += tbPadded;
        const uint32_t tbSizeBytes = singleCbPerTb[t]
                                         ? (codeBlockDataByteSizes[t] + crcByteSizesPerTb[t])
                                         : (codeBlockDataByteSizes[t] * numCBsPerTb[t] - LARGE_L_BYTES);
        maxTBByteSize = std::max(maxTBByteSize, tbSizeBytes);
        totalInTBByteSize += misalignByteSizesPerTb[t];
    }

    // Step 2: build the host-side REF input buffer (random data + zeroed TB-CRC placeholder).
    std::vector<PdschPerTbParams> tbPrmsArray(nTBs);
    std::vector<uint8_t>  rawInputBytes(totalInTBByteSize, 0);
    std::vector<uint32_t> tbCRCs(nTBs, 0);
    std::vector<uint32_t> goldenTBCRCs(nTBs, 0);
    std::vector<uint8_t>  codeBlocksOut(totalOutCbByteSize, 0);
    memset(tbPrmsArray.data(), 0, sizeof(PdschPerTbParams) * tbPrmsArray.size());

    // Fill rawInputBytes with random data per TB, zeroing the last CB's TB-CRC placeholder.
    uint32_t tbBytes = 0;
    for(uint32_t t = 0; t < nTBs; t++) {
        tbBytes += misalignByteSizesPerTb[t];
        uint32_t cbBytes = 0;
        // Randomize this CB's own data bytes.
        for(uint32_t i = 0; i < numCBsPerTb[t]; i++) {
            fillRandomBytes(rawInputBytes.data() + tbBytes + cbBytes, codeBlockDataByteSizes[t]);
            cbBytes += codeBlockDataByteSizes[t];
        }
        // Zero the last CB's final 3 bytes (multi-CB only): the TB-CRC placeholder the CB kernel later splices in.
        if(!singleCbPerTb[t]) {
            memset(rawInputBytes.data() + tbBytes + cbBytes - LARGE_L_BYTES, 0, LARGE_L_BYTES);
        }
        tbPrmsArray[t].num_CBs = numCBsPerTb[t];
        tbPrmsArray[t].K = cbByteSizesPerTb[t] * 8;
        tbPrmsArray[t].F = fillerBits;
        tbPrmsArray[t].firstCodeBlockIndex = 0;
        tbPrmsArray[t].tbSize = singleCbPerTb[t]
                                    ? (codeBlockDataByteSizes[t] + crcByteSizesPerTb[t])
                                    : (codeBlockDataByteSizes[t] * numCBsPerTb[t] - LARGE_L_BYTES);
        tbPrmsArray[t].tbStartOffset = tbBytes; // "tbBytes" here included this TB's own misalignByteSizesPerTb, see above
        tbPrmsArray[t].tbStartAddr = nullptr;
        tbPrmsArray[t].cumulativeTbSizePadding = tbPaddedByteSizes[t] + ((t == 0) ? 0 : tbPrmsArray[t - 1].cumulativeTbSizePadding);
        tbPrmsArray[t].testModel = 0;
        tbPrmsArray[t].crcOutputWordOffset = crcOutputWordOffset[t];
        tbBytes += tbPaddedByteSizes[t];
    }

    // Step 3: allocate device buffers, H2D-copy the input, then call cuphySetupCrcEncode and launch its TB and CB kernels.
    // Input (note: totalInTBByteSize may not be a multiple of 4)
    cuphy::unique_device_ptr<uint32_t> d_inputOrigTBs =
        cuphy::make_unique_device<uint32_t>(div_round_up<uint32_t>(totalInTBByteSize, sizeof(uint32_t)));

    // memory alloc one TB at a time to allow reliable memcheck at each TB's end
    std::vector<cuphy::unique_device_ptr<uint8_t>> d_perTbInputs;
    if(perTbDeviceAllocs) {
        d_perTbInputs.reserve(nTBs);
        for(uint32_t t = 0; t < nTBs; t++) {
            d_perTbInputs.push_back(cuphy::make_unique_device<uint8_t>(tbPrmsArray[t].tbSize));
        }
    }
    cuphy::unique_device_ptr<PdschPerTbParams> d_tbPrmsArray = cuphy::make_unique_device<PdschPerTbParams>(nTBs);

    // Output
    cuphy::unique_device_ptr<uint32_t> d_TBCRCs = cuphy::make_unique_device<uint32_t>(nTBs);
    cuphy::unique_device_ptr<uint8_t> d_codeBlocks = cuphy::make_unique_device<uint8_t>(totalOutCbByteSize);
    
    CUDA_CHECK(cudaMemcpy(d_inputOrigTBs.get(), rawInputBytes.data(), totalInTBByteSize, cudaMemcpyHostToDevice));
    // H2D copy: one TB at a time
    if(perTbDeviceAllocs) {
        for(uint32_t t = 0; t < nTBs; t++) {
            CUDA_CHECK(cudaMemcpy(d_perTbInputs[t].get(),
                                  rawInputBytes.data() + tbPrmsArray[t].tbStartOffset,
                                  tbPrmsArray[t].tbSize, cudaMemcpyHostToDevice));
            tbPrmsArray[t].tbStartAddr = d_perTbInputs[t].get();
            // directInputTbAddress, used by both the TB and CB kernels, reads tbStartAddr here and
            // ignores tbStartOffset. Keep tbStartOffset populated anyway.
        }
    }
    CUDA_CHECK(cudaMemcpy(d_tbPrmsArray.get(), tbPrmsArray.data(), sizeof(PdschPerTbParams) * nTBs, cudaMemcpyHostToDevice));

    uint8_t       desc_async_copy = 1;
    size_t        desc_size = 0, alloc_size = 0;
    cuphyStatus_t status = cuphyCrcEncodeGetDescrInfo(&desc_size, &alloc_size);
    if(status != CUPHY_STATUS_SUCCESS) {
        printf("cuphyCrcEncodeGetDescrInfo error %d\n", status);
        return 0;
    }

    CrcEncodeReusedState  ownedState;
    CrcEncodeReusedState& state = (reusedState != nullptr) ? *reusedState : ownedState;
    if(!state.cfg) {
        state.cfg    = std::make_unique<cuphyCrcEncodeLaunchConfig>();
        state.d_desc = cuphy::make_unique_device<uint8_t>(desc_size);
        state.h_desc = cuphy::make_unique_pinned<uint8_t>(desc_size);
    }

    cudaStream_t cuda_strm = 0;

    status = cuphySetupCrcEncode(state.cfg.get(),
                                 nullptr, // d_cbCRCs: nullptr is required to select useAlignedBitRevTbBuffer
                                 d_TBCRCs.get(),
                                 perTbDeviceAllocs ? nullptr : d_inputOrigTBs.get(),
                                 0,
                                 d_codeBlocks.get(),
                                 d_tbPrmsArray.get(),
                                 nTBs,
                                 maxNCBsPerTB,
                                 maxTBByteSize,
                                 1, // reverseBytes
                                 false, // codeBlocksOnly
                                 state.h_desc.get(),
                                 state.d_desc.get(),
                                 desc_async_copy,
                                 cuda_strm);

    if(status != CUPHY_STATUS_SUCCESS) {
        throw std::runtime_error("Invalid argument(s) for cuphySetupCrcEncode");
    }

    // expectedAlignedTbPath:
    // - true: expect TB aligned-path eligibility.
    // - false: expect TB fallback-path eligibility.
    // - nullopt: skip the eligibility check.
    if(expectedAlignedTbPath.has_value()) {
        const auto& desc = *reinterpret_cast<const crcEncodeDescr_t*>(state.h_desc.get());
        EXPECT_TRUE(desc.useAlignedBitRevTbBuffer);
        EXPECT_TRUE(desc.reverseBytes);
        EXPECT_FALSE(desc.inputIsBitRev);
        EXPECT_FALSE(desc.codeBlocksOnly);
        const auto& launch = state.cfg->m_kernelNodeParams[0];
        const uint32_t interiorCapacity =
            (launch.gridDimX > 0) ? (launch.gridDimX - 1) * launch.blockDimX : 0;
        for(uint32_t t = 0; t < nTBs; ++t) {
            SCOPED_TRACE(t);
            EXPECT_EQ(tbPrmsArray[t].testModel, 0u);
            const uint32_t numGroupsPerCb = numCbWords[t] / PDSCH_TB_WORDS_PER_THREAD;
            const uint32_t fragmentBytes =
                (numCbWords[t] % PDSCH_TB_WORDS_PER_THREAD) * sizeof(uint32_t);
            const uint32_t numFullGroupsPerCb =
                (codeBlockDataByteSizes[t] > fragmentBytes)
                    ? (codeBlockDataByteSizes[t] - fragmentBytes) / BYTES_PER_GRP
                    : 0;
            const uint32_t numFullGroups = numCBsPerTb[t] * numFullGroupsPerCb;
            const uint32_t numEdgeGroups = (numFullGroups >= 2) ? 2 : 0;
            const auto* output = desc.d_codeBlocks +
                                 tbPrmsArray[t].crcOutputWordOffset * sizeof(uint32_t);
            // Use the kernel's predicate with the configured launch and allocated output address.
            EXPECT_EQ(isPdschTbPartitionEligible(
                          numCbWords[t], numGroupsPerCb - numFullGroupsPerCb, numEdgeGroups,
                          numFullGroups - numEdgeGroups, interiorCapacity, output),
                      *expectedAlignedTbPath);
        }
    }

    CUresult status_k1 = launch_kernel(state.cfg.get()->m_kernelNodeParams[0], cuda_strm);
    CUresult status_k2 = launch_kernel(state.cfg.get()->m_kernelNodeParams[1], cuda_strm);
    if((status_k1 != CUDA_SUCCESS) || (status_k2 != CUDA_SUCCESS)) {
        throw std::runtime_error("CRC Encode Direct error(s)");
    }

    CUDA_CHECK(cudaStreamSynchronize(cuda_strm));

    // Step 4: D2H-copy the TB-CRC registers and CB output bytes.
    CUDA_CHECK(cudaMemcpy(tbCRCs.data(), d_TBCRCs.get(), nTBs * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(codeBlocksOut.data(), d_codeBlocks.get(), totalOutCbByteSize, cudaMemcpyDeviceToHost));

    // Step 5: check every TB-CRC register and CB output byte against REF.
    int passed = 1;
    tbBytes = 0;
    uint32_t tbOutBytes = 0;
    // Check each TB's CRC register and every CB's output bytes against REF.
    for(uint32_t t = 0; t < nTBs; t++) {
        tbBytes += misalignByteSizesPerTb[t]; // mirrors the build loop above

        // TB data including the embedded TB-CRC hole (last CB)
        uint32_t tbDataByteSize = codeBlockDataByteSizes[t] * numCBsPerTb[t];
        goldenTBCRCs[t] = 0;
        // d_TBCRCs register: full-width bit-reversal of the standard CRC, not the value; also feeds the last CB's splice below.
        uint32_t expectedTbCrcReg = 0;
        if(!singleCbPerTb[t]) {
            goldenTBCRCs[t] = computeCRC<uint32_t, 24>(rawInputBytes.data() + tbBytes,
                                                       tbDataByteSize - LARGE_L_BYTES,
                                                       G_CRC_24_A,
                                                       0,
                                                       1);
            expectedTbCrcReg = bitRevWord(goldenTBCRCs[t], LARGE_L_BYTES * 8);
            if(tbCRCs[t] != expectedTbCrcReg) {
                NVLOGE_FMT(NVLOG_PDSCH, AERIAL_CUPHY_EVENT, "TB[{}] Direct CRC: {} not equal to expected {}", t, tbCRCs[t], expectedTbCrcReg);
                passed = 0;
            }
        }

        // Check this CB's data, embedded TB-CRC (if last CB), and own CRC bytes.
        for(uint32_t i = 0; i < numCBsPerTb[t]; i++) {
            const bool isLastCb = (i == numCBsPerTb[t] - 1);
            const bool appendTbCrc = (!singleCbPerTb[t]) && isLastCb;
            const uint32_t numInputDataBytes = codeBlockDataByteSizes[t] - (appendTbCrc ? LARGE_L_BYTES : 0);
            uint8_t* cbOutPtr = codeBlocksOut.data() + tbOutBytes + i * paddedCbByteSizes[t];
            const uint8_t* cbRawPtr = rawInputBytes.data() + tbBytes + i * codeBlockDataByteSizes[t];

            // Data bytes: per-byte bit-reversed copy of the raw input, address order preserved.
            for(uint32_t j = 0; j < numInputDataBytes; j++) {
                const uint8_t expected = bitRevByte(cbRawPtr[j]);
                if(cbOutPtr[j] != expected) {
                    NVLOGE_FMT(NVLOG_PDSCH, AERIAL_CUPHY_EVENT, "TB[{}] CB[{}] data byte {}: GPU {:#x} != expected bitrev {:#x}", t, i, j, cbOutPtr[j], expected);
                    passed = 0;
                }
            }

            // Embedded TB CRC (last CB of a multi-CB TB): full-width bit-reversed
            // bytes (see bitRevWord's comment above).
            if(appendTbCrc) {
                const uint32_t reversedTbCrc = bitRevWord(goldenTBCRCs[t], LARGE_L_BYTES * 8);
                for(uint32_t byteId = 0; byteId < LARGE_L_BYTES; byteId++) {
                    const uint8_t expected = static_cast<uint8_t>(reversedTbCrc >> (byteId * 8));
                    if(cbOutPtr[numInputDataBytes + byteId] != expected) {
                        NVLOGE_FMT(NVLOG_PDSCH, AERIAL_CUPHY_EVENT, "TB[{}] CB[{}] embedded TB CRC byte {}: GPU {:#x} != expected {:#x}", t, i, byteId, cbOutPtr[numInputDataBytes + byteId], expected);
                        passed = 0;
                    }
                }
            }

            // Per-CB CRC over raw (non-reversed) CB data, last CB's final 3 bytes replaced by the TB-CRC value, MSB-first.
            // Not the reflected-register splice crc.cu's spliceTbCrcIntoWord appears to do: its inputs are already per-byte bit-reversed
            // and its output reversed once more, so they cancel; the engine's effective stream is [raw data][MSB-first TB CRC].
            std::vector<uint8_t> cbLogicalBytes(cbRawPtr, cbRawPtr + codeBlockDataByteSizes[t]);
            if(appendTbCrc) {
                // Splice the REF TB-CRC bytes in, MSB-first, before computing this CB's own REF CRC.
                for(uint32_t byteId = 0; byteId < LARGE_L_BYTES; byteId++) {
                    cbLogicalBytes[numInputDataBytes + byteId] =
                        static_cast<uint8_t>(goldenTBCRCs[t] >> ((LARGE_L_BYTES - 1 - byteId) * 8));
                }
            }
            uint32_t goldenCbCrc;
            uint32_t crcBitLen;
            if(singleCbPerTb[t]) {
                if(codeBlockDataByteSizes[t] <= MAX_SMALL_A_BYTES) {
                    goldenCbCrc = computeCRC<uint32_t, 16>(cbLogicalBytes.data(), codeBlockDataByteSizes[t], G_CRC_16, 0, 1);
                }
                else {
                    goldenCbCrc = computeCRC<uint32_t, 24>(cbLogicalBytes.data(), codeBlockDataByteSizes[t], G_CRC_24_A, 0, 1);
                }
                crcBitLen = crcByteSizesPerTb[t];
            }
            else {
                goldenCbCrc = computeCRC<uint32_t, 24>(cbLogicalBytes.data(), codeBlockDataByteSizes[t], G_CRC_24_B, 0, 1);
                crcBitLen = LARGE_L_BYTES;
            }
            const uint32_t reversedCbCrc = bitRevWord(goldenCbCrc, crcBitLen * 8);
            // Check per-CB CRC byte
            for(uint32_t byteId = 0; byteId < crcBitLen; byteId++) {
                const uint8_t expected = static_cast<uint8_t>(reversedCbCrc >> (byteId * 8));
                if(cbOutPtr[codeBlockDataByteSizes[t] + byteId] != expected) {
                    NVLOGE_FMT(NVLOG_PDSCH, AERIAL_CUPHY_EVENT, "TB[{}] CB[{}] per-CB CRC byte {}: GPU {:#x} != expected {:#x}", t, i, byteId, cbOutPtr[codeBlockDataByteSizes[t] + byteId], expected);
                    passed = 0;
                }
            }
        }

        tbBytes += tbPaddedByteSizes[t];
        tbOutBytes += paddedCbByteSizes[t] * numCBsPerTb[t];
    }

    return passed;
}

// Thin wrapper for the common 2-TB case where both TBs share one (numCBs, cbByteSize) pair.
int CRC_GPU_DOWNLINK_PDSCH_DIRECT(bool timeIt, uint32_t numCBs = 2, uint32_t cbByteSize = 1056)
{
    return CRC_GPU_DOWNLINK_PDSCH_DIRECT(
        timeIt, std::vector<uint32_t>{numCBs, numCBs}, std::vector<uint32_t>{cbByteSize, cbByteSize},
        std::vector<uint32_t>{0, 0});
}

int CRC_PUSCH_DECODE_LOOPBACK_TEST(bool corruptEncodedCodeBlock)
{
    const uint32_t nTBs                  = 2;
    const uint32_t nCodeBlocksPerTb      = 2;
    const uint32_t totalNCodeBlocks      = nTBs * nCodeBlocksPerTb;
    const uint32_t codeBlockByteSize     = MAX_BYTES_PER_CODE_BLOCK;
    const uint32_t codeBlockDataByteSize = codeBlockByteSize - LARGE_L_BYTES;
    const uint32_t tbPayloadByteSize     = codeBlockDataByteSize * nCodeBlocksPerTb - LARGE_L_BYTES;
    const uint32_t decodedTbByteSize     = codeBlockDataByteSize * nCodeBlocksPerTb;
    const uint32_t decodedTbPaddedBytes  = decodedTbByteSize + ((sizeof(uint32_t) - (decodedTbByteSize % sizeof(uint32_t))) % sizeof(uint32_t));
    const uint32_t totalTbPaddedBytes    = nTBs * decodedTbPaddedBytes;
    const uint32_t totalCodeBlockBytes   = totalNCodeBlocks * codeBlockByteSize;

    std::vector<uint8_t>  inputCodeBlocks(totalCodeBlockBytes, 0);
    std::vector<uint8_t>  expectedTransportBlocks(totalTbPaddedBytes, 0);
    std::vector<uint8_t>  decodedTransportBlocks(totalTbPaddedBytes, 0);
    std::vector<uint32_t> decodedCBCRCs(totalNCodeBlocks, 0);
    std::vector<uint32_t> decodedTBCRCs(nTBs, 0);
    std::vector<PerTbParams> puschTbParams(nTBs);

    for(uint32_t t = 0; t < nTBs; ++t)
    {
        const uint32_t tbOffset = t * decodedTbPaddedBytes;
        for(uint32_t byteIdx = 0; byteIdx < tbPayloadByteSize; ++byteIdx)
        {
            expectedTransportBlocks[tbOffset + byteIdx] = static_cast<uint8_t>((17 * byteIdx + 31 * t + 7) & 0xff);
        }

        uint32_t tbCRC = computeCRC<uint32_t, 24>(expectedTransportBlocks.data() + tbOffset,
                                                  tbPayloadByteSize,
                                                  G_CRC_24_A,
                                                  0,
                                                  1);
        for(uint32_t byteIdx = 0; byteIdx < LARGE_L_BYTES; ++byteIdx)
        {
            expectedTransportBlocks[tbOffset + tbPayloadByteSize + byteIdx] =
                (tbCRC >> ((LARGE_L_BYTES - 1 - byteIdx) * 8)) & 0xff;
        }

        const uint32_t tbCodeBlockOffset = t * nCodeBlocksPerTb * codeBlockByteSize;
        for(uint32_t cbIdx = 0; cbIdx < nCodeBlocksPerTb; ++cbIdx)
        {
            uint8_t* codeBlock = inputCodeBlocks.data() + tbCodeBlockOffset + cbIdx * codeBlockByteSize;
            memcpy(codeBlock,
                   expectedTransportBlocks.data() + tbOffset + cbIdx * codeBlockDataByteSize,
                   codeBlockDataByteSize);

            uint32_t cbCRC = computeCRC<uint32_t, 24>(codeBlock,
                                                      codeBlockDataByteSize,
                                                      G_CRC_24_B,
                                                      0,
                                                      1);
            for(uint32_t byteIdx = 0; byteIdx < LARGE_L_BYTES; ++byteIdx)
            {
                codeBlock[codeBlockDataByteSize + byteIdx] =
                    (cbCRC >> ((LARGE_L_BYTES - 1 - byteIdx) * 8)) & 0xff;
            }
        }

        puschTbParams[t].num_CBs             = nCodeBlocksPerTb;
        puschTbParams[t].K                   = codeBlockByteSize * 8;
        puschTbParams[t].F                   = 0;
        puschTbParams[t].firstCodeBlockIndex = 0;
        puschTbParams[t].nDataBytes          = decodedTbByteSize;
    }

    if(corruptEncodedCodeBlock)
    {
        inputCodeBlocks[0] ^= 0x1;
    }

    cuphyStatus_t status = runPuschCrcDecode(decodedCBCRCs.data(),
                                             decodedTBCRCs.data(),
                                             decodedTransportBlocks.data(),
                                             inputCodeBlocks.data(),
                                             puschTbParams.data(),
                                             nTBs,
                                             totalCodeBlockBytes,
                                             totalNCodeBlocks,
                                             totalTbPaddedBytes,
                                             0);
    if(status != CUPHY_STATUS_SUCCESS)
    {
        return 0;
    }

    const bool cbCrcFailure = std::any_of(decodedCBCRCs.begin(), decodedCBCRCs.end(), [](uint32_t crc) { return crc != 0; });
    const bool tbCrcFailure = std::any_of(decodedTBCRCs.begin(), decodedTBCRCs.end(), [](uint32_t crc) { return crc != 0; });

    if(corruptEncodedCodeBlock)
    {
        return (cbCrcFailure && tbCrcFailure) ? 1 : 0;
    }

    if(cbCrcFailure || tbCrcFailure)
    {
        return 0;
    }

    return equalCount(decodedTransportBlocks.data(),
                      expectedTransportBlocks.data(),
                      totalTbPaddedBytes,
                      "PUSCH LOOPBACK TB DATA ") ? 1 : 0;
}

int CRC_SINGLE_CB_GPU_UPLINK_PUSCH_TEST(bool timeIt)
{
    (void)timeIt;
    const uint32_t nTBs        = MAX_N_TBS_SUPPORTED;
    const uint32_t crcByteSize = 3; // 24 bits
    std::vector<uint32_t> nCodeBlocks(nTBs);
    std::vector<uint32_t> codeBlockByteSizes(nTBs);
    std::vector<uint32_t> codeBlockDataByteSizes(nTBs);
    std::vector<uint32_t> CBPaddingByteSizes(nTBs);
    std::vector<uint32_t> totalCodeBlockByteSizes(nTBs);
    std::vector<uint32_t> tbPaddedByteSizes(nTBs);
    uint32_t totalByteSize         = 0;
    uint32_t totalNCodeBlocks      = 0;
    uint32_t totalTBPaddedByteSize = 0;
    // Same CRC value for each code block, code blocks are all the same
    // linear input layout : cb1|crc1, cb2|crc2, ...

    for(int i = 0; i < nTBs; i++)
    {
        if(i == 2)
        {
            codeBlockByteSizes[i] = 1056;
            nCodeBlocks[i]        = 1;
        }
        else
        {
            codeBlockByteSizes[i] = 1000;
            nCodeBlocks[i]        = 1;
        }
        totalNCodeBlocks += nCodeBlocks[i];
        codeBlockDataByteSizes[i]  = codeBlockByteSizes[i] - crcByteSize;
        CBPaddingByteSizes[i]      = (MAX_BYTES_PER_CODE_BLOCK - (codeBlockByteSizes[i] % MAX_BYTES_PER_CODE_BLOCK)) % MAX_BYTES_PER_CODE_BLOCK;
        totalCodeBlockByteSizes[i] = codeBlockByteSizes[i] + CBPaddingByteSizes[i];
        totalByteSize += totalCodeBlockByteSizes[i] * nCodeBlocks[i];
        tbPaddedByteSizes[i] = (codeBlockDataByteSizes[i] + (nCodeBlocks[i] == 1 ? crcByteSize : 0)) * nCodeBlocks[i] +
                               (4 - (nCodeBlocks[i] * (codeBlockDataByteSizes[i] + (nCodeBlocks[i] == 1 ? crcByteSize : 0)) % 4)) % 4;
        totalTBPaddedByteSize += tbPaddedByteSizes[i];
    }

    std::vector<PerTbParams> tbPrmsArray(nTBs);
    std::vector<uint8_t>     linearInput(totalByteSize, 0);
    std::vector<uint32_t>    goldenCRCs(totalNCodeBlocks, 0);
    std::vector<uint8_t>     goldenTransportBlocks(totalTBPaddedByteSize, 0);
    std::vector<uint8_t>     transportBlocks(totalTBPaddedByteSize, 0);
    uint8_t*                 codeBlocks = linearInput.data();
    std::vector<uint32_t>    crcs(totalNCodeBlocks, 0);
    std::vector<uint32_t>    tbCRCs(nTBs, 0);
    memset(tbPrmsArray.data(), 0, sizeof(PerTbParams) * tbPrmsArray.size());
    uint32_t tbBytes      = 0;
    uint32_t totalCBBytes = 0;
    for(int t = 0; t < nTBs; t++)
    {
        // Build transport block
        uint32_t cbBytes = 0;
        for(int i = 0; i < nCodeBlocks[t]; i++)
        {
            fillRandomBytes(goldenTransportBlocks.data() + tbBytes + cbBytes,
                            codeBlockDataByteSizes[t]);
            cbBytes += codeBlockDataByteSizes[t];
        }

        // just compute CB crcs using TB polynomial, as TBs contain only one CB
        for(int i = 0; i < nCodeBlocks[t]; i++)
        {
            uint8_t* cbPtr  = linearInput.data() + i * totalCodeBlockByteSizes[t] + totalCBBytes;
            uint8_t* crcPtr = (cbPtr + codeBlockDataByteSizes[t]);
            memcpy(cbPtr,
                   goldenTransportBlocks.data() + i * codeBlockDataByteSizes[t] + tbBytes,
                   codeBlockDataByteSizes[t]);
            uint32_t crc = computeCRC<uint32_t, 24>((uint8_t*)cbPtr,
                                                    codeBlockDataByteSizes[t],
                                                    G_CRC_24_A,
                                                    0,
                                                    1);
            for(int j = 0; j < crcByteSize; j++)
                crcPtr[j] = (crc >> (crcByteSize - 1 - j) * 8) & 0xFF;
            for(int j = 0; j < crcByteSize; j++)
                goldenTransportBlocks[tbBytes + nCodeBlocks[t] * codeBlockDataByteSizes[t] /*- crcByteSizes[t]*/ + j] =
                    (crc >> (crcByteSize - 1 - j) * 8) & 0xFF;

            goldenCRCs[t * nCodeBlocks[t] + i] = 0;
            memset(cbPtr + codeBlockByteSizes[t], 0, CBPaddingByteSizes[t]);
        }
        tbPrmsArray[t].num_CBs             = nCodeBlocks[t];
        tbPrmsArray[t].K                   = codeBlockByteSizes[t] * 8;
        tbPrmsArray[t].F                   = 0;
        tbPrmsArray[t].firstCodeBlockIndex = 0;
        tbPrmsArray[t].nDataBytes          = tbPaddedByteSizes[t];
        tbBytes += tbPaddedByteSizes[t];
        totalCBBytes += nCodeBlocks[t] * totalCodeBlockByteSizes[t];
    }
#if 0
    std::cout << "CBs:\n";
    for (int i = 0; i < totalByteSize; i++)
        std::cout << std::hex << (unsigned short)linearInput[i] << ",";
    std::cout << "\n";

    std::cout << "TB:\n";
    for (int i = 0; i < totalTBPaddedByteSize; i++)
        std::cout << std::hex << (unsigned short)goldenTransportBlocks[i] << ",";
    std::cout << "\n";
#endif
    cuphyStatus_t status = runPuschCrcDecode(crcs.data(),
                                             tbCRCs.data(),
                                             transportBlocks.data(),
                                             codeBlocks,
                                             tbPrmsArray.data(),
                                             nTBs,
                                             totalByteSize,
                                             totalNCodeBlocks,
                                             totalTBPaddedByteSize,
                                             0);

    int passed = 0;
    if(status != CUPHY_STATUS_SUCCESS)
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT,  "CRC: CUPHY ERROR");
    else
    {
        passed = equalCount(crcs.data(), goldenCRCs.data(), totalNCodeBlocks, "CB CRC ");
        passed &= equalCount(transportBlocks.data(), goldenTransportBlocks.data(), totalTBPaddedByteSize, "TB DATA ");

        for(int i = 0; i < nTBs; i++)
        {
            passed &= (tbCRCs[i] == 0);
            if(tbCRCs[i] != 0)
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT,  "TB[{}] CRC not equal to 0: {}", i, tbCRCs[i]);
        }
    }

    return passed;
}

int CRC_SINGLE_SMALL_CB_GPU_UPLINK_PUSCH_TEST(bool timeIt)
{
    (void)timeIt;
    const uint32_t nTBs        = MAX_N_TBS_SUPPORTED;
    const uint32_t crcByteSize = 2;
    std::vector<uint32_t> nCodeBlocks(nTBs);
    std::vector<uint32_t> codeBlockByteSizes(nTBs);
    std::vector<uint32_t> codeBlockDataByteSizes(nTBs);
    std::vector<uint32_t> CBPaddingByteSizes(nTBs);
    std::vector<uint32_t> totalCodeBlockByteSizes(nTBs);
    std::vector<uint32_t> tbPaddedByteSizes(nTBs);
    uint32_t totalByteSize         = 0;
    uint32_t totalNCodeBlocks      = 0;
    uint32_t totalTBPaddedByteSize = 0;
    // Same CRC value for each code block, code blocks are all the same
    // linear input layout : cb1|crc1, cb2|crc2, ...

    for(int i = 0; i < nTBs; i++)
    {
        if(i == 2)
        {
            codeBlockByteSizes[i] = 333;
            nCodeBlocks[i]        = 1;
        }
        else
        {
            codeBlockByteSizes[i] = 476;
            nCodeBlocks[i]        = 1;
        }
        totalNCodeBlocks += nCodeBlocks[i];
        codeBlockDataByteSizes[i]  = codeBlockByteSizes[i] - crcByteSize;
        CBPaddingByteSizes[i]      = (MAX_BYTES_PER_CODE_BLOCK - (codeBlockByteSizes[i] % MAX_BYTES_PER_CODE_BLOCK)) % MAX_BYTES_PER_CODE_BLOCK;
        totalCodeBlockByteSizes[i] = codeBlockByteSizes[i] + CBPaddingByteSizes[i];
        totalByteSize += totalCodeBlockByteSizes[i] * nCodeBlocks[i];
        tbPaddedByteSizes[i] = (codeBlockDataByteSizes[i] + (nCodeBlocks[i] == 1 ? crcByteSize : 0)) * nCodeBlocks[i] +
                               (4 - (nCodeBlocks[i] * (codeBlockDataByteSizes[i] + (nCodeBlocks[i] == 1 ? crcByteSize : 0)) % 4)) % 4;
        totalTBPaddedByteSize += tbPaddedByteSizes[i];
    }

    std::vector<PerTbParams> tbPrmsArray(nTBs);
    std::vector<uint8_t>     linearInput(totalByteSize, 0);
    std::vector<uint32_t>    goldenCRCs(totalNCodeBlocks, 0);
    std::vector<uint8_t>     goldenTransportBlocks(totalTBPaddedByteSize, 0);
    std::vector<uint8_t>     transportBlocks(totalTBPaddedByteSize, 0);
    uint8_t*                 codeBlocks = linearInput.data();
    std::vector<uint32_t>    crcs(totalNCodeBlocks, 0);
    std::vector<uint32_t>    tbCRCs(nTBs, 0);
    memset(tbPrmsArray.data(), 0, sizeof(PerTbParams) * tbPrmsArray.size());

    uint32_t tbBytes      = 0;
    uint32_t totalCBBytes = 0;
    for(int t = 0; t < nTBs; t++)
    {
        // Build transport block
        uint32_t cbBytes = 0;
        for(int i = 0; i < nCodeBlocks[t]; i++)
        {
            fillRandomBytes(goldenTransportBlocks.data() + tbBytes + cbBytes,
                            codeBlockDataByteSizes[t]);
            cbBytes += codeBlockDataByteSizes[t];
        }

        // just compute CB crcs using TB polynomial, as TBs contain only one CB
        for(int i = 0; i < nCodeBlocks[t]; i++)
        {
            uint8_t* cbPtr  = linearInput.data() + i * totalCodeBlockByteSizes[t] + totalCBBytes;
            uint8_t* crcPtr = (cbPtr + codeBlockDataByteSizes[t]);
            memcpy(cbPtr,
                   goldenTransportBlocks.data() + i * codeBlockDataByteSizes[t] + tbBytes,
                   codeBlockDataByteSizes[t]);
            uint32_t crc = computeCRC<uint32_t, 16>((uint8_t*)cbPtr,
                                                    codeBlockDataByteSizes[t],
                                                    G_CRC_16,
                                                    0,
                                                    1);
            for(int j = 0; j < crcByteSize; j++)
                crcPtr[j] = (crc >> (crcByteSize - 1 - j) * 8) & 0xFF;
            for(int j = 0; j < crcByteSize; j++)
                goldenTransportBlocks[tbBytes + nCodeBlocks[t] * codeBlockDataByteSizes[t] /*- crcByteSizes[t]*/ + j] =
                    (crc >> (crcByteSize - 1 - j) * 8) & 0xFF;
            goldenCRCs[t * nCodeBlocks[t] + i] = 0;
            memset(cbPtr + codeBlockByteSizes[t], 0, CBPaddingByteSizes[t]);
        }

        tbPrmsArray[t].num_CBs             = nCodeBlocks[t];
        tbPrmsArray[t].K                   = codeBlockByteSizes[t] * 8;
        tbPrmsArray[t].F                   = 0;
        tbPrmsArray[t].firstCodeBlockIndex = 0;
        tbPrmsArray[t].nDataBytes          = tbPaddedByteSizes[t];
        tbBytes += tbPaddedByteSizes[t];
        totalCBBytes += nCodeBlocks[t] * totalCodeBlockByteSizes[t];
    }
#if 0
    std::cout << "CBs:\n";
    for (int i = 0; i < totalByteSize; i++)
        std::cout << std::hex << (unsigned short)linearInput[i] << ",";
    std::cout << "\n";

    std::cout << "TB:\n";
    for (int i = 0; i < totalTBPaddedByteSize; i++)
        std::cout << std::hex << (unsigned short)goldenTransportBlocks[i] << ",";
    std::cout << "\n";
#endif
    cuphyStatus_t status = runPuschCrcDecode(crcs.data(),
                                             tbCRCs.data(),
                                             transportBlocks.data(),
                                             codeBlocks,
                                             tbPrmsArray.data(),
                                             nTBs,
                                             totalByteSize,
                                             totalNCodeBlocks,
                                             totalTBPaddedByteSize,
                                             0);

    int passed = 0;
    if(status != CUPHY_STATUS_SUCCESS)
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT,  "CRC: CUPHY ERROR");
    else
    {
        passed = equalCount(crcs.data(), goldenCRCs.data(), totalNCodeBlocks, "CB CRC ");
        passed &= equalCount(transportBlocks.data(), goldenTransportBlocks.data(), totalTBPaddedByteSize, "TB DATA ");

        for(int i = 0; i < nTBs; i++)
        {
            passed &= (tbCRCs[i] == 0);
            if(tbCRCs[i] != 0)
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT,  "TB[{}] CRC not equal to 0: {}", i, tbCRCs[i]);
        }
    }

    return passed;
}

int TestPuschRxCrcDecodeSetup()
{
    PuschCrcDecodeHandle decoder(1);
    if(!decoder.valid())
    {
        return 0;
    }

    try {
        const uint16_t nSchUes = 2;
        uint16_t       schUserIdxs[2] = {1, 0};

        cuphy::unique_device_ptr<uint32_t> d_outputCBCRCs = cuphy::make_unique_device<uint32_t>(nSchUes * 3);
        cuphy::unique_device_ptr<uint8_t>  d_outputTBs = cuphy::make_unique_device<uint8_t>(nSchUes * 2048);
        cuphy::unique_device_ptr<uint32_t> d_inputCodeBlocks = cuphy::make_unique_device<uint32_t>(nSchUes * 3 * 512);
        cuphy::unique_device_ptr<uint32_t> d_outputTBCRCs = cuphy::make_unique_device<uint32_t>(nSchUes);

        PerTbParams tbParams[2] = {};
        tbParams[0].num_CBs = 2;
        tbParams[0].K = 1000 * 8;
        tbParams[0].F = 0;
        tbParams[0].nDataBytes = 1000;
        tbParams[0].firstCodeBlockIndex = 0;

        tbParams[1].num_CBs = 3;
        tbParams[1].K = 1500 * 8;
        tbParams[1].F = 0;
        tbParams[1].nDataBytes = 1500;
        tbParams[1].firstCodeBlockIndex = 2;

        cuphy::unique_device_ptr<PerTbParams> d_tbParams = cuphy::make_unique_device<PerTbParams>(nSchUes);
        CUDA_CHECK(cudaMemcpy(d_tbParams.get(), tbParams, sizeof(PerTbParams) * nSchUes, cudaMemcpyHostToDevice));

        size_t descrSize = 0, descrAlign = 0;
        cuphyStatus_t status = cuphyPuschRxCrcDecodeGetDescrInfo(&descrSize, &descrAlign);
        if(status != CUPHY_STATUS_SUCCESS)
        {
            return 0;
        }

        cuphy::unique_device_ptr<uint8_t> d_desc = cuphy::make_unique_device<uint8_t>(descrSize);
        cuphy::unique_pinned_ptr<uint8_t> h_desc = cuphy::make_unique_pinned<uint8_t>(descrSize);

        cuphyPuschRxCrcDecodeLaunchCfg_t cbCrcLaunchCfg = {};
        cuphyPuschRxCrcDecodeLaunchCfg_t tbCrcLaunchCfg = {};

        status = cuphySetupPuschRxCrcDecode(
            decoder.get(),
            nSchUes,
            schUserIdxs,
            d_outputCBCRCs.get(),
            d_outputTBs.get(),
            d_inputCodeBlocks.get(),
            d_outputTBCRCs.get(),
            tbParams,
            d_tbParams.get(),
            h_desc.get(),
            d_desc.get(),
            1,
            &cbCrcLaunchCfg,
            &tbCrcLaunchCfg,
            0);

        const puschRxCrcDecodeDescr_t* desc = reinterpret_cast<const puschRxCrcDecodeDescr_t*>(h_desc.get());
        const bool passed = status == CUPHY_STATUS_SUCCESS &&
                            desc->pOutputCBCRCs == d_outputCBCRCs.get() &&
                            desc->pOutputTBs == d_outputTBs.get() &&
                            desc->pInputCodeBlocks == d_inputCodeBlocks.get() &&
                            desc->pOutputTBCRCs == d_outputTBCRCs.get() &&
                            desc->pTbPrmsArray == d_tbParams.get() &&
                            desc->reverseBytes &&
                            desc->usePrecomputedOffsets &&
                            desc->schUserIdxs[0] == schUserIdxs[0] &&
                            desc->schUserIdxs[1] == schUserIdxs[1] &&
                            desc->tbOutputByteOffsets[0] == 0 &&
                            desc->tbOutputByteOffsets[1] == 4492 &&
                            desc->precedingCodeBlocks[0] == 0 &&
                            desc->precedingCodeBlocks[1] == 3 &&
                            cbCrcLaunchCfg.kernelNodeParamsDriver.gridDimX == 3 &&
                            cbCrcLaunchCfg.kernelNodeParamsDriver.gridDimY == nSchUes &&
                            tbCrcLaunchCfg.kernelNodeParamsDriver.gridDimY == nSchUes;

        return passed ? 1 : 0;
    }
    catch (const std::exception& e) {
        return 0;
    }
}

int TestPrepareCRCEncodeSetup()
{
    // Test parameters
    uint32_t nTBs = 2;
    uint32_t maxNCBsPerTB = 6;
    uint32_t maxTbSizeBytes = 1024; // 1KB per TB

    // Get descriptor size
    size_t descrSize, descrAlign;
    cuphyStatus_t status = cuphyPrepareCrcEncodeGetDescrInfo(&descrSize, &descrAlign);
    if(status != CUPHY_STATUS_SUCCESS)
    {
        return 0;
    }

    // Allocate descriptors
    cuphy::unique_device_ptr<uint8_t> d_desc = cuphy::make_unique_device<uint8_t>(descrSize);
    cuphy::unique_pinned_ptr<uint8_t> h_desc = cuphy::make_unique_pinned<uint8_t>(descrSize);

    // Create device memory for input/output
    cuphy::unique_device_ptr<uint32_t> d_inputTBs = cuphy::make_unique_device<uint32_t>(nTBs * maxTbSizeBytes / sizeof(uint32_t));
    cuphy::unique_device_ptr<uint32_t> d_inputTBsTM = cuphy::make_unique_device<uint32_t>(nTBs * maxTbSizeBytes / sizeof(uint32_t));

    // Create TB parameters
    PdschPerTbParams tbParams[2];
    tbParams[0].num_CBs = 2;
    tbParams[0].K = 1000 * 8; // 1000 bytes * 8 bits
    tbParams[0].F = 0;
    tbParams[0].firstCodeBlockIndex = 0;
    tbParams[0].tbSize = 1000;
    tbParams[0].tbStartOffset = 0;
    tbParams[0].tbStartAddr = nullptr;
    tbParams[0].cumulativeTbSizePadding = 1024;
    tbParams[0].testModel = 0;

    tbParams[1].num_CBs = 3;
    tbParams[1].K = 1500 * 8; // 1500 bytes * 8 bits
    tbParams[1].F = 0;
    tbParams[1].firstCodeBlockIndex = 2;
    tbParams[1].tbSize = 1500;
    tbParams[1].tbStartOffset = 1024;
    tbParams[1].tbStartAddr = nullptr;
    tbParams[1].cumulativeTbSizePadding = 2048;
    tbParams[1].testModel = 0;

    cuphy::unique_device_ptr<PdschPerTbParams> d_tbParams = cuphy::make_unique_device<PdschPerTbParams>(nTBs);
    cudaMemcpy(d_tbParams.get(), tbParams, sizeof(PdschPerTbParams) * nTBs, cudaMemcpyHostToDevice);

    // Create launch config
    cuphyPrepareCrcEncodeLaunchConfig prepareCrcEncodeLaunchCfg = {};

    // Test setup function
    try {
        status = cuphySetupPrepareCRCEncode(
            &prepareCrcEncodeLaunchCfg,
            nullptr,
            d_inputTBs.get(),
            d_inputTBsTM.get(),
            d_tbParams.get(),
            nTBs,
            maxNCBsPerTB,
            maxTbSizeBytes,
            0, // prepareTestModelTbsOnly
            h_desc.get(),
            d_desc.get(),
            1, // enable_desc_async_copy
            0  // stream
        );
        const prepareCrcEncodeDescr_t* desc = reinterpret_cast<const prepareCrcEncodeDescr_t*>(h_desc.get());
        const bool passed = status == CUPHY_STATUS_SUCCESS &&
                            desc->d_inputOrigTBs == nullptr &&
                            desc->d_inputTBs == d_inputTBs.get() &&
                            desc->d_inputTBsTM == d_inputTBsTM.get() &&
                            desc->d_tbPrmsArray == d_tbParams.get() &&
                            prepareCrcEncodeLaunchCfg.m_kernelNodeParams.gridDimY == nTBs;
        return passed ? 1 : 0;
    }
    catch (const std::exception& e) {
        return 0;
    }
}

int TestCrcEncodeSetupMatchesPdschTxUsage()
{
    const uint32_t nTBs = 2;
    const uint32_t maxNCBsPerTB = 3;
    const uint32_t maxTbSizeBytes = 2048;

    size_t descrSize = 0, descrAlign = 0;
    cuphyStatus_t status = cuphyCrcEncodeGetDescrInfo(&descrSize, &descrAlign);
    if(status != CUPHY_STATUS_SUCCESS)
    {
        return 0;
    }

    try {
        cuphy::unique_device_ptr<uint8_t>  d_desc = cuphy::make_unique_device<uint8_t>(descrSize);
        cuphy::unique_device_ptr<uint32_t> d_tbCRCs = cuphy::make_unique_device<uint32_t>(nTBs);
        cuphy::unique_device_ptr<uint32_t> d_inputTBs = cuphy::make_unique_device<uint32_t>((nTBs * maxTbSizeBytes) / sizeof(uint32_t));
        cuphy::unique_device_ptr<uint8_t>  d_codeBlocks = cuphy::make_unique_device<uint8_t>(nTBs * maxTbSizeBytes);

        PdschPerTbParams tbParams[2] = {};
        tbParams[0].num_CBs = 2;
        tbParams[0].K = 1056 * 8;
        tbParams[0].F = 0;
        tbParams[0].tbSize = 2103;
        tbParams[0].cumulativeTbSizePadding = maxTbSizeBytes;

        tbParams[1].num_CBs = 3;
        tbParams[1].K = 1056 * 8;
        tbParams[1].F = 0;
        tbParams[1].tbSize = 3156;
        tbParams[1].cumulativeTbSizePadding = 2 * maxTbSizeBytes;

        cuphy::unique_device_ptr<PdschPerTbParams> d_tbParams = cuphy::make_unique_device<PdschPerTbParams>(nTBs);
        CUDA_CHECK(cudaMemcpy(d_tbParams.get(), tbParams, sizeof(PdschPerTbParams) * nTBs, cudaMemcpyHostToDevice));
        cuphy::unique_pinned_ptr<uint8_t> h_desc = cuphy::make_unique_pinned<uint8_t>(descrSize);

        cuphyCrcEncodeLaunchConfig crcEncodeLaunchCfg = {};
        status = cuphySetupCrcEncode(
            &crcEncodeLaunchCfg,
            nullptr,
            d_tbCRCs.get(),
            d_inputTBs.get(),
            0,
            d_codeBlocks.get(),
            d_tbParams.get(),
            nTBs,
            maxNCBsPerTB,
            maxTbSizeBytes,
            1,
            0,
            h_desc.get(),
            d_desc.get(),
            1,
            0);

        const crcEncodeDescr_t* desc = reinterpret_cast<const crcEncodeDescr_t*>(h_desc.get());
        const bool passed = status == CUPHY_STATUS_SUCCESS &&
                            desc->d_cbCRCs == nullptr &&
                            desc->useAlignedBitRevTbBuffer &&
                            !desc->inputIsBitRev &&
                            !desc->codeBlocksOnly &&
                            desc->d_tbCRCs == d_tbCRCs.get() &&
                            desc->d_inputTransportBlocks == d_inputTBs.get() &&
                            desc->d_codeBlocks == d_codeBlocks.get() &&
                            desc->d_tbPrmsArray == d_tbParams.get() &&
                            desc->reverseBytes &&
                            crcEncodeLaunchCfg.m_kernelNodeParams[0].gridDimY == nTBs &&
                            crcEncodeLaunchCfg.m_kernelNodeParams[1].gridDimY == nTBs;

        return passed ? 1 : 0;
    }
    catch (const std::exception& e) {
        return 0;
    }
}

// Helper function to create minimal TB parameters
PerTbParams createMinimalTbParams(uint32_t num_CBs = 1) {
    PerTbParams params;
    memset(&params, 0, sizeof(params));
    params.num_CBs = num_CBs;
    params.K = 8;
    params.F = 0;
    params.firstCodeBlockIndex = 0;
    params.nDataBytes = 1;
    return params;
}

// Helper function to test production PUSCH CRC setup boundary conditions
bool testBoundaryCondition(
    uint16_t nSchUes,
    uint32_t numCBs,
    uint32_t nDataBytes,
    const char* errorMessage) {

    try {
        PuschCrcDecodeHandle decoder(0);
        if(!decoder.valid())
        {
            return false;
        }

        size_t descrSize = 0, descrAlign = 0;
        cuphyStatus_t status = cuphyPuschRxCrcDecodeGetDescrInfo(&descrSize, &descrAlign);
        if(status != CUPHY_STATUS_SUCCESS)
        {
            return false;
        }

        const uint32_t tbParamCount = (nSchUes > MAX_N_TBS_PER_CELL_GROUP_SUPPORTED) ? 1 : nSchUes;
        std::vector<uint16_t> schUserIdxs(std::max<uint32_t>(nSchUes, 1));
        std::vector<PerTbParams> tbParams(std::max<uint32_t>(tbParamCount, 1));
        for(uint32_t i = 0; i < schUserIdxs.size(); ++i)
        {
            schUserIdxs[i] = static_cast<uint16_t>(i < tbParams.size() ? i : 0);
        }
        for(uint32_t i = 0; i < tbParams.size(); ++i)
        {
            tbParams[i] = createMinimalTbParams(numCBs);
            tbParams[i].nDataBytes = nDataBytes;
        }

        cuphy::unique_device_ptr<uint32_t> d_CBCRCs = cuphy::make_unique_device<uint32_t>(1);
        cuphy::unique_device_ptr<uint32_t> d_TBCRCs = cuphy::make_unique_device<uint32_t>(1);
        cuphy::unique_device_ptr<uint8_t> d_TBs = cuphy::make_unique_device<uint8_t>(1);
        cuphy::unique_device_ptr<uint32_t> d_codeBlocks = cuphy::make_unique_device<uint32_t>(1);
        cuphy::unique_device_ptr<PerTbParams> d_tbParams = cuphy::make_unique_device<PerTbParams>(tbParams.size());
        cuphy::unique_device_ptr<uint8_t> d_desc = cuphy::make_unique_device<uint8_t>(descrSize);
        cuphy::unique_pinned_ptr<uint8_t> h_desc = cuphy::make_unique_pinned<uint8_t>(descrSize);
        CUDA_CHECK(cudaMemcpy(d_tbParams.get(), tbParams.data(), sizeof(PerTbParams) * tbParams.size(), cudaMemcpyHostToDevice));

        cuphyPuschRxCrcDecodeLaunchCfg_t cbCrcLaunchCfg = {};
        cuphyPuschRxCrcDecodeLaunchCfg_t tbCrcLaunchCfg = {};
        status = cuphySetupPuschRxCrcDecode(decoder.get(),
                                            nSchUes,
                                            schUserIdxs.data(),
                                            d_CBCRCs.get(),
                                            d_TBs.get(),
                                            d_codeBlocks.get(),
                                            d_TBCRCs.get(),
                                            tbParams.data(),
                                            d_tbParams.get(),
                                            h_desc.get(),
                                            d_desc.get(),
                                            1,
                                            &cbCrcLaunchCfg,
                                            &tbCrcLaunchCfg,
                                            0);

        if (status != CUPHY_STATUS_NOT_SUPPORTED) {
            printf("%s\n", errorMessage);
            return false;
        }
    }
    catch (const std::exception& e) {
        return false;
    }

    return true;
}

// Helper function to test setup boundary condition for cuphySetupCrcEncode
bool testSetupCrcEncodeBoundaryCondition(
    uint32_t nTBs,
    uint32_t maxNCBsPerTB,
    uint32_t maxTbSizeBytes,
    uint32_t* d_tbCRCs,
    uint32_t* d_inputTransportBlocks,
    uint8_t* d_codeBlocks,
    PdschPerTbParams* d_tbPrmsArray,
    uint8_t* cpu_desc,
    uint8_t* gpu_desc,
    const char* errorMessage) {

    // Get descriptor size
    size_t descrSize, descrAlign;
    cuphyStatus_t status = cuphyCrcEncodeGetDescrInfo(&descrSize, &descrAlign);
    if(status != CUPHY_STATUS_SUCCESS)
    {
        return false;
    }

    // Create device memory for input/output
    cuphy::unique_device_ptr<uint32_t> d_CBCRCs = cuphy::make_unique_device<uint32_t>(nTBs * maxNCBsPerTB);

    // Create launch config
    std::unique_ptr<cuphyCrcEncodeLaunchConfig> crc_hndl = std::make_unique<cuphyCrcEncodeLaunchConfig>();

    try {
        status = cuphySetupCrcEncode(
            crc_hndl.get(),
            d_CBCRCs.get(),
            d_tbCRCs,
            d_inputTransportBlocks,
            1,
            d_codeBlocks,
            d_tbPrmsArray,
            nTBs,
            maxNCBsPerTB,
            maxTbSizeBytes,
            0,
            false,
            cpu_desc,
            gpu_desc,
            1, // enable_desc_async_copy
            0  // stream
        );

        if (d_tbCRCs == nullptr || d_inputTransportBlocks == nullptr || d_codeBlocks == nullptr ||
            d_tbPrmsArray == nullptr || cpu_desc == nullptr || gpu_desc == nullptr) {
            // For null pointer checks, expect INVALID_ARGUMENT
            if (status != CUPHY_STATUS_INVALID_ARGUMENT) {
                printf("%s\n", errorMessage);
                return false;
            }
        } else {
            // For boundary condition checks, expect NOT_SUPPORTED
            if (status != CUPHY_STATUS_NOT_SUPPORTED) {
                printf("%s\n", errorMessage);
                return false;
            }
        }
        return true;
    }
    catch (const std::exception& e) {
        return false;
    }
}

TEST(CRC_GPU_UPLINK_PUSCH, 24B_24A)
{
    EXPECT_EQ(CRC_GPU_UPLINK_PUSCH_TEST(false), 1);
}

TEST(CRC_GPU_UPLINK_PUSCH, CompatibilityMatchesPrecomputed)
{
    EXPECT_EQ(CRC_GPU_UPLINK_PUSCH_TEST(false, true), 1);
}

TEST(CRC_SINGLE_CB_GPU_UPLINK_PUSCH, 24A)
{
    EXPECT_EQ(CRC_SINGLE_CB_GPU_UPLINK_PUSCH_TEST(false), 1);
}

TEST(CRC_SINGLE_SMALL_CB_GPU_UPLINK_PUSCH, 16)
{
    EXPECT_EQ(CRC_SINGLE_SMALL_CB_GPU_UPLINK_PUSCH_TEST(false), 1);
}

//int cb_num_array[20] = {51, 44, 26, 18, 10, 383, 330, 195, 135, 75, 501, 429, 251, 174, 91, 752, 644, 377, 261, 137};
TEST(CRC_GPU_DOWNLINK_PDSCH, 24B_24A)
{
    /*for (int i = 0; i < 20; i++){
        EXPECT_EQ(CRC_GPU_DOWNLINK_PDSCH(false, cb_num_array[i]), 1); // FIXME the 2nd argument is not used.
    }*/
    EXPECT_EQ(CRC_GPU_DOWNLINK_PDSCH(false), 1);
}

// Downlink CRC16 path: single code block with K - F <= MAX_SMALL_A_BITS + SMALL_L_BITS (3840), the gate crc.cu uses to
// pick CRC16 over CRC24A. 400-byte CBs give K - F = 3200 bits, within that limit. Only coverage of G_CRC_16_X16_P_LUT.
TEST(CRC_GPU_DOWNLINK_PDSCH, SingleCB_16)
{
    EXPECT_EQ(CRC_GPU_DOWNLINK_PDSCH(false, /*numCBs=*/1, /*cbByteSize=*/400), 1);
}

// Single code block above the CRC16 gate: 1056-byte CBs give K - F = 8448 bits, over MAX_SMALL_A_BITS + SMALL_L_BITS
// (3840), so crc.cu picks CRC24A. Still no separate per-TB CRC. Covers the branch between the two single-CB cases.
TEST(CRC_GPU_DOWNLINK_PDSCH, SingleCB_24A)
{
    EXPECT_EQ(CRC_GPU_DOWNLINK_PDSCH(false, /*numCBs=*/1, /*cbByteSize=*/1056), 1);
}

// Tests raw-fallback TB-CRC path's word-shift/CB-count arithmetic
// (1) numCbWords % 4 != 0 (K=88 => 3 words/CB)
// (2) numCbWords=9 (K=264 => ceil(264/32)=9) instead of 3, to vary the non-aligned remainder.
TEST(CRC_GPU_DOWNLINK_PDSCH, NonWordAlignedNumCbWords_3Words)
{
    EXPECT_EQ(CRC_GPU_DOWNLINK_PDSCH(false, /*numCBs=*/4, /*cbByteSize=*/11), 1);
}
TEST(CRC_GPU_DOWNLINK_PDSCH, NonWordAlignedNumCbWords_9Words)
{
    EXPECT_EQ(CRC_GPU_DOWNLINK_PDSCH(false, /*numCBs=*/2, /*cbByteSize=*/33), 1);
}

// End-to-end sanity check of the direct-input path at a word-aligned CB size (K=1024 => numCbWords=32, %4==0).
TEST(CRC_GPU_DOWNLINK_PDSCH_DIRECT, 24B_24A)
{
    EXPECT_EQ(CRC_GPU_DOWNLINK_PDSCH_DIRECT(false, /*numCBs=*/2, /*cbByteSize=*/128), 1);
}

// numCbDataBytes=30. 30 >= 16 keeps the boundary-crossing CB k+1 prefix load vectorized (case 4 in TB kernel).
// cbByteSize=33 => K=264, numCbWords=9
TEST(CRC_GPU_DOWNLINK_PDSCH_DIRECT, MultiCbBoundary_Case4)
{
    EXPECT_EQ(CRC_GPU_DOWNLINK_PDSCH_DIRECT(false, /*numCBs=*/2, /*cbByteSize=*/33), 1);
}

struct ResetupSlot { uint32_t nTBs; uint32_t numCBs; uint32_t cbByteSize; };

int CRC_GPU_DOWNLINK_PDSCH_DIRECT_RESETUP(const ResetupSlot& first, const ResetupSlot& second)
{
    CrcEncodeReusedState state;
    for(const ResetupSlot& slot : {first, second}) {
        const std::vector<uint32_t> numCBsPerTb(slot.nTBs, slot.numCBs);
        const std::vector<uint32_t> cbByteSizesPerTb(slot.nTBs, slot.cbByteSize);
        const std::vector<uint32_t> misalignByteSizesPerTb(slot.nTBs, 0);
        if(CRC_GPU_DOWNLINK_PDSCH_DIRECT(false, numCBsPerTb, cbByteSizesPerTb, misalignByteSizesPerTb,
                                         /*fillerBits=*/0, /*perTbDeviceAllocs=*/false, &state) != 1) {
            return 0;
        }
    }
    return 1;
}

// Purpose: the driver reuses one PDSCH object across slots, so check that setting the same launch
// config up again for a slot on the other TB-kernel dispatch path still produces correct output.
TEST(CRC_GPU_DOWNLINK_PDSCH_DIRECT, ResetupFastThenFallback)
{
    EXPECT_EQ(CRC_GPU_DOWNLINK_PDSCH_DIRECT_RESETUP({2, 2, 1056}, {3, 5, 572}), 1);
}

TEST(CRC_GPU_DOWNLINK_PDSCH_DIRECT, ResetupFallbackThenFast)
{
    EXPECT_EQ(CRC_GPU_DOWNLINK_PDSCH_DIRECT_RESETUP({3, 5, 572}, {2, 2, 1056}), 1);
}

// Ensure that the last interior group of a TB does not read past the TB.
// Needs two things no other PDSCH unit test has: 
// - fillerBits != 0 (such that numCbDataBytes stops tracking cbByteSize);
// - per-TB allocations (such that memcheck can apply --padding option to reliably detect out-of-bound read of each TB)
//
//   3 TBs x 2 CBs x 45 B, F=72 (BG2 Zc=36) -> numCbDataBytes 33, 2 groups/CB
//   last interior group: CB 1, offset 33 (1 mod 16) -> reads [32, 64) vs tbSize 63
//
// It is best for memcheck to have --padding, e.g.,
//   compute-sanitizer --tool memcheck --padding 256 ./crcTest --gtest_filter=*InteriorGroup*
// (Without --padding, cuda memory alloc still creates a gap between TBs if TB size is not a multiple of malloc granularity).
TEST(CRC_GPU_DOWNLINK_PDSCH_DIRECT, InteriorGroupOobDetectionAtTbEnd)
{
    constexpr uint32_t numCBs      = 2;
    constexpr uint32_t cbByteSize  = 45;
    constexpr uint32_t fillerBits  = 72;

    const uint32_t numCbDataBytes = div_round_up<uint32_t>(cbByteSize * 8 - fillerBits - LARGE_L_BYTES * 8, 8);
    const uint32_t tbSize         = numCBs * numCbDataBytes - LARGE_L_BYTES;

    // Mirror crc.cu's interior-group walk. Groups 0 and numFullGrps-1 are edge groups, so the last interior group is numFullGrps - 2.
    const uint32_t numFullGrpsPerCb = numCbDataBytes / BYTES_PER_GRP;
    const uint32_t lastInteriorGrp  = numCBs * numFullGrpsPerCb - 2;
    const uint32_t cbId             = lastInteriorGrp / numFullGrpsPerCb;
    const uint32_t lastInteriorOffset = cbId * numCbDataBytes + (lastInteriorGrp - cbId * numFullGrpsPerCb) * BYTES_PER_GRP;

    ASSERT_EQ(numCbDataBytes, 33u) << "geometry drifted; the group below is no longer the straddling one";
    ASSERT_EQ(lastInteriorOffset, 33u);
    ASSERT_NE(lastInteriorOffset % BYTES_PER_GRP, 0u) << "group must be unaligned to take the two-load path";
    ASSERT_GT(lastInteriorOffset + 2 * BYTES_PER_GRP, tbSize) << "group no longer reaches past the TB";

    EXPECT_EQ(CRC_GPU_DOWNLINK_PDSCH_DIRECT(false,
                                            std::vector<uint32_t>{numCBs, numCBs, numCBs},
                                            std::vector<uint32_t>{cbByteSize, cbByteSize, cbByteSize},
                                            std::vector<uint32_t>{0, 0, 0},
                                            fillerBits,
                                            /*perTbDeviceAllocs=*/true),
              1);
}

// ========================================================
// PDSCH TB aligned/fallback eligibility tests.
// ========================================================

// Check CRC results for code blocks (CBs) with numCbWords % 4 = 2, including Zc = 352 and 288.
struct TbAlignedPathTwoWordRemainderParams
{
    uint32_t    numCBs;
    uint32_t    cbByteSize;
    uint32_t    fillerBits;
    const char* name;
};

constexpr TbAlignedPathTwoWordRemainderParams tbAlignedPathTwoWordRemainderCases[] = {
    // One full and one terminal group per CB.
    {5,  40,  0, "Smallest"},

    // Check the zero-data fragment load in loadDirectInputRawGroupWithBoundaryCheck.
    // Input per CB: 44 bytes of data. Output per even CB: 14 words (56 bytes):
    //   words 0..10: [44 B data]  word 11: [3 B CB CRC][0]  words 12..13: [8 B zeros]
    // The even CB's fragment starts past the data, so cbBytesRemaining = 0.
    {3,  56, 72, "FragPastData"},

    // BG1 Zc=352 (K=7744, numCbWords=242), sweeping num_CBs 1..4
    {1, 968,  0, "Zc352Bg1_1cb"},
    {2, 968,  0, "Zc352Bg1_2cb"},
    {3, 968,  0, "Zc352Bg1_3cb"},
    {4, 968,  0, "Zc352Bg1_4cb"},

    {3, 792,  0, "Zc288Bg1"},
    {4, 440,  0, "Zc352Bg2"},
    {5, 360,  0, "Zc288Bg2"},
};

class TbAlignedPathTwoWordRemainderTest : public ::testing::TestWithParam<TbAlignedPathTwoWordRemainderParams>
{
};

TEST_P(TbAlignedPathTwoWordRemainderTest, Correct)
{
    const TbAlignedPathTwoWordRemainderParams& p = GetParam();
    const uint32_t numCbDataBytes   = div_round_up<uint32_t>(p.cbByteSize * 8 - p.fillerBits - LARGE_L_BYTES * 8, 8);
    const uint32_t numCbWords       = div_round_up<uint32_t>(p.cbByteSize * 8, 32);
    const uint32_t cbFragmentWords  = numCbWords % PDSCH_TB_WORDS_PER_THREAD;
    const uint32_t numGrpsPerCb     = numCbWords / PDSCH_TB_WORDS_PER_THREAD;
    const uint32_t cbFragBytes      = cbFragmentWords * sizeof(uint32_t);
    const uint32_t numFullGrpsPerCb = (numCbDataBytes > cbFragBytes) ? ((numCbDataBytes - cbFragBytes) / BYTES_PER_GRP) : 0;
    ASSERT_EQ(cbFragmentWords, 2u) << "This test case needs numCbWords % 4 = 2";
    ASSERT_GT(numGrpsPerCb - numFullGrpsPerCb, 0u) << "numTermGrpsPerCb must be > 0 to be eligible for the aligned TB path";
    ASSERT_GE(p.numCBs * numFullGrpsPerCb, 2u) << "numEdgeGrps must be 2 to be eligible for the aligned TB path";
    EXPECT_EQ(CRC_GPU_DOWNLINK_PDSCH_DIRECT(false,
                                            std::vector<uint32_t>{p.numCBs},
                                            std::vector<uint32_t>{p.cbByteSize},
                                            std::vector<uint32_t>{0},
                                            p.fillerBits,
                                            /*perTbDeviceAllocs=*/false,
                                            /*reusedState=*/nullptr,
                                            /*expectedAlignedTbPath=*/true),
              1);
}

INSTANTIATE_TEST_SUITE_P(
    CrcPartialGroup,
    TbAlignedPathTwoWordRemainderTest,
    ::testing::ValuesIn(tbAlignedPathTwoWordRemainderCases),
    [](const ::testing::TestParamInfo<TbAlignedPathTwoWordRemainderParams>& info) { return std::string(info.param.name); });

// Check CRC results for shapes rejected by the TB aligned path: numCbWords % 4 = {1, 3}.
// - BG1 Zc=240 (numCbWords=165, remainder 1)
// - BG1 Zc=208 (numCbWords=143, remainder 3)
TEST(CrcPartialGroup, TbFallbackPathOneOrThreeWordRemainder)
{
    for(const uint32_t cbByteSize : {660u, 572u}) {
        const uint32_t numCbWords = div_round_up<uint32_t>(cbByteSize * 8, 32);
        ASSERT_NE(numCbWords % 2u, 0u) << "partitionEligible is false if numCbWords is odd";
        EXPECT_EQ(CRC_GPU_DOWNLINK_PDSCH_DIRECT(false,
                                                std::vector<uint32_t>{2},
                                                std::vector<uint32_t>{cbByteSize},
                                                std::vector<uint32_t>{0},
                                                /*fillerBits=*/0,
                                                /*perTbDeviceAllocs=*/false,
                                                /*reusedState=*/nullptr,
                                                /*expectedAlignedTbPath=*/false),
                  1);
    }
}

// Three fixed TBs, each with its own (numCBs, cbByteSize), in all 6 memory orders -- so every TB sits at cascade
// depth 0, 1 and 2, and order is the only variable: a failure isolates to position rather than shape. The two orders
// ending in the 1-CB TB put a single-CB TB (CRC16, no separate TB CRC) last, which the sweep's 5-CB TB2 cannot reach.
constexpr struct { uint32_t numCBs; uint32_t cbByteSize; } threeTbOrderTbs[3] = {
    {4, 11}, {1, 13}, {5, 33},
};

// 6 orderings from permuting the order of 3 TBs
struct ThreeTbOrderParams { uint32_t order[3]; };
constexpr ThreeTbOrderParams threeTbOrders[6] = {
    {{0, 1, 2}}, {{0, 2, 1}}, {{1, 0, 2}}, {{1, 2, 0}}, {{2, 0, 1}}, {{2, 1, 0}},
};

class ThreeTbOrderTest : public ::testing::TestWithParam<ThreeTbOrderParams>
{
};

TEST_P(ThreeTbOrderTest, MatchesRef)
{
    const uint32_t* order = GetParam().order;
    const auto&     a     = threeTbOrderTbs[order[0]];
    const auto&     b     = threeTbOrderTbs[order[1]];
    const auto&     c     = threeTbOrderTbs[order[2]];
    EXPECT_EQ(CRC_GPU_DOWNLINK_PDSCH_DIRECT(false,
                                            std::vector<uint32_t>{a.numCBs, b.numCBs, c.numCBs},
                                            std::vector<uint32_t>{a.cbByteSize, b.cbByteSize, c.cbByteSize},
                                            std::vector<uint32_t>{0, 1, 2}),
              1);
}

// Cases are named with the order of numCBs; numCB uniquely identifies each TB.
INSTANTIATE_TEST_SUITE_P(
    ThreeTbOrder,
    ThreeTbOrderTest,
    ::testing::ValuesIn(threeTbOrders),
    [](const ::testing::TestParamInfo<ThreeTbOrderParams>& info) {
        const uint32_t* order = info.param.order;
        return std::to_string(threeTbOrderTbs[order[0]].numCBs) + "_" +
               std::to_string(threeTbOrderTbs[order[1]].numCBs) + "_" +
               std::to_string(threeTbOrderTbs[order[2]].numCBs);
    });

// To provide code coverage in the direct path CRC kernels, we need to have value = {0,1,2,3} in 4 axes:
//   - Axis 1  numCbWordsRemainder          = numCbWords % 4          -> crc.cu's per-CB word-count remainder
//   - Axis 2  numTbShiftBytes                                        -> message-length word-padding
//   - Axis 3  crcOutputWordOffsetRemainder = crcOutputWordOffset % 4 -> word offset in d_codeBlocks
//   - Axis 4  tbStartOffsetRemainder       = tbStartOffset % 4       -> byte offset into d_inputOrigTBs
// Total, 256 combinations.
//
// However, these 256 combinations are not directly settable. We design heterogeneous 3-TB configs so that TB2,
// the TB under test, lands on each of them; TB0 and TB1 are properly set up to help achieve this goal.
//
// 3 TBs are stored in memory as TB0, then TB1, then TB2:
// - TB0 and TB1 precede TB2, so their sizes set TB2's offsets;
// - TB0 keeps numCBs=1, varying cbByteSize; see "crcDirectPathSweepTb0CbByteSizeByPhase"
// - TB1 varies {numCBs, cbByteSize}; see "crcDirectPathSweepTb1Shapes"
// - TB2 keeps numCBs=5, varying cbByteSize to realize each (numCbWordsRemainder, numTbShiftBytes) pair; see "crcDirectPathSweepTb2SizeTable"
// That is to say,
// - TB2's cbByteSize            -> axes 1 + 2
// - TB0's cbByteSize            -> axis 3
// - TB2's misalignment          -> axis 4  (tb2Axes.tbStartOffsetRemainder passed as misalignByteSizesPerTb[2])
// - TB1's shape                 -> no axis; it varies the predecessor shape TB2 accumulates through
//
// Axis 4 is free because every TB is padded to a word boundary, so predecessors contribute 0 mod 4 to tbStartOffset;
// axis 3 is not, because crcOutputWordOffset accumulates word counts, which land anywhere mod 4.
//
// TODO: every TB sets F = 0; non-zero F would decouple numCbDataBytes from numCbWords and reach more cases.
struct TbAxes
{
    uint32_t numCbWordsRemainder;          // axis 1: numCbWords % 4
    uint32_t numTbShiftBytes;              // axis 2: message-length word padding
    uint32_t crcOutputWordOffsetRemainder; // axis 3: crcOutputWordOffset % 4
    uint32_t tbStartOffsetRemainder;       // axis 4: tbStartOffset % 4
};

// Index 0/1/2 is the TB's memory order, matching the engine's per-TB vectors
struct CrcDirectPathSweepParams
{

    TbAxes   tb2Axes;
    uint32_t numCBs[3];  // TB0 is always 1 and TB2 always crcDirectPathSweepTb2NumCBs; only TB1 varies
    uint32_t cbByteSize[3];
};

constexpr uint32_t crcDirectPathSweepTb2NumCBs = 5;

// Smallest TB2 cbByteSize per (numCbWordsRemainder, numTbShiftBytes) pair, at numCBs=5, keeping
// numCbDataBytes >= LARGE_L_BYTES so the last CB can hold the spliced TB CRC. That floor is why the
// {1,3} and {2,2} rows are 20 and 21 rather than the 4 and 5 the axis arithmetic alone would allow.
constexpr struct { uint32_t numCbWordsRemainder; uint32_t numTbShiftBytes; uint32_t cbByteSize; } crcDirectPathSweepTb2SizeTable[16] = {
    {0, 0, 15}, {0, 1, 14}, {0, 2, 13}, {0, 3, 16},
    {1, 0, 19}, {1, 1, 18}, {1, 2, 17}, {1, 3, 20},
    {2, 0,  7}, {2, 1,  6}, {2, 2, 21}, {2, 3,  8},
    {3, 0, 11}, {3, 1, 10}, {3, 2,  9}, {3, 3, 12},
};

// Single-CB TB0 cbByteSize, indexed by the target crcOutputWordOffsetRemainder. TB0's word count is picked
// to complement TB1's, so crcOutputWordOffset[2] = numCbWords0 * numCBs[0] + numCbWords1 * numCBs[1] lands
// on that remainder. These sizes give word counts {4,1,2,3}, i.e. remainders {0,1,2,3}.
constexpr uint32_t crcDirectPathSweepTb0CbByteSizeByPhase[4] = {13, 3, 5, 9};

// TB1 shapes, cycled across cells so TB2's offset accumulates through differently-shaped predecessors.
constexpr struct { uint32_t numCBs; uint32_t cbByteSize; } crcDirectPathSweepTb1Shapes[4] = {
    {1, 13}, {4, 11}, {5, 7}, {2, 9},
};

std::vector<CrcDirectPathSweepParams> BuildCrcDirectPathSweepParams()
{
    std::vector<CrcDirectPathSweepParams> params;
    params.reserve((sizeof(crcDirectPathSweepTb2SizeTable) / sizeof(crcDirectPathSweepTb2SizeTable[0])) * 4 * 4);
    // Build the set product of axis1..axis4
    for(const auto& row : crcDirectPathSweepTb2SizeTable) {
        for(uint32_t phase = 0; phase < 4; phase++) {
            for(uint32_t tbOff = 0; tbOff < 4; tbOff++) {
                const auto tb1 = crcDirectPathSweepTb1Shapes[tbOff];
                const uint32_t tb1WordContrib =
                    div_round_up<uint32_t>(tb1.cbByteSize, sizeof(uint32_t)) * tb1.numCBs;
                const uint32_t tb0Remainder = (phase + 4 - (tb1WordContrib % 4)) % 4;
                params.push_back(CrcDirectPathSweepParams{
                    {row.numCbWordsRemainder, row.numTbShiftBytes, phase, tbOff},
                    {1, tb1.numCBs, crcDirectPathSweepTb2NumCBs},
                    {crcDirectPathSweepTb0CbByteSizeByPhase[tb0Remainder], tb1.cbByteSize, row.cbByteSize}});
            }
        }
    }
    return params;
}

class CrcDirectPathSweepTest : public ::testing::TestWithParam<CrcDirectPathSweepParams>
{
};

TEST_P(CrcDirectPathSweepTest, Correct)
{
    const CrcDirectPathSweepParams& p = GetParam();

    // Self-check that this config's sizing inputs really produce the 4 claimed axis values, using the same host-side
    // arithmetic CRC_GPU_DOWNLINK_PDSCH_DIRECT uses. crc.cu's device-side logic is checked by the REF comparison there.
    constexpr uint32_t crcBytesMultiCb = 3; // LARGE_L_BYTES, fixed for any TB2 (numCBs=5 > 1)
    const uint32_t numCbDataBytes2 = p.cbByteSize[2] - crcBytesMultiCb;
    const uint32_t numCbWords2 = div_round_up<uint32_t>(p.cbByteSize[2], sizeof(uint32_t));
    const uint32_t numTbDataBytes2 = p.numCBs[2] * numCbDataBytes2;
    const uint32_t actualShift = (sizeof(uint32_t) - (numTbDataBytes2 % sizeof(uint32_t))) % sizeof(uint32_t);
    ASSERT_EQ(numCbWords2 % 4, p.tb2Axes.numCbWordsRemainder) << "TB2 cbByteSize doesn't land on the claimed numCbWordsRemainder";
    ASSERT_EQ(actualShift, p.tb2Axes.numTbShiftBytes) << "TB2 cbByteSize doesn't land on the claimed numTbShiftBytes";

    const uint32_t numCbWords0 = div_round_up<uint32_t>(p.cbByteSize[0], sizeof(uint32_t));
    const uint32_t numCbWords1 = div_round_up<uint32_t>(p.cbByteSize[1], sizeof(uint32_t));
    const uint32_t crcOutputWordOffset2 = numCbWords0 * p.numCBs[0] + numCbWords1 * p.numCBs[1];
    ASSERT_EQ(crcOutputWordOffset2 % 4, p.tb2Axes.crcOutputWordOffsetRemainder) << "TB0 cbByteSize lands TB2 on the wrong phase";

    EXPECT_EQ(CRC_GPU_DOWNLINK_PDSCH_DIRECT(false,
                                            std::vector<uint32_t>{p.numCBs[0], p.numCBs[1], p.numCBs[2]},
                                            std::vector<uint32_t>{p.cbByteSize[0], p.cbByteSize[1], p.cbByteSize[2]},
                                            std::vector<uint32_t>{0, 0, p.tb2Axes.tbStartOffsetRemainder}),
              1);
}

INSTANTIATE_TEST_SUITE_P(
    CrcDirectPathSweep,
    CrcDirectPathSweepTest,
    ::testing::ValuesIn(BuildCrcDirectPathSweepParams()),
    [](const ::testing::TestParamInfo<CrcDirectPathSweepParams>& info) {
        const CrcDirectPathSweepParams& p = info.param;
        return "cbrem" + std::to_string(p.tb2Axes.numCbWordsRemainder) +
               "_shift" + std::to_string(p.tb2Axes.numTbShiftBytes) +
               "_owrem" + std::to_string(p.tb2Axes.crcOutputWordOffsetRemainder) +
               "_tboffrem" + std::to_string(p.tb2Axes.tbStartOffsetRemainder);
    });

TEST(CRCTest, PuschDecodeLoopbackPasses)
{
    EXPECT_EQ(CRC_PUSCH_DECODE_LOOPBACK_TEST(false), 1) << "PUSCH CRC decode loopback failed";
}

TEST(CRCTest, PuschDecodeLoopbackDetectsCorruption)
{
    EXPECT_EQ(CRC_PUSCH_DECODE_LOOPBACK_TEST(true), 1) << "PUSCH CRC decode did not detect corrupted encoded CRC input";
}

TEST(CRCTest, PuschSetupBoundaryCondition)
{
    int result = 0;
    // Test each boundary condition separately
    // 1. Test nTBs > MAX_N_TBS_PER_CELL_GROUP_SUPPORTED
    result = testBoundaryCondition(
        MAX_N_TBS_PER_CELL_GROUP_SUPPORTED + 1,  // Exceed max TBs
        2,  // Small value for numCBs
        1024,  // Small value for maxTbSizeBytes
        "nTBs > MAX_N_TBS_PER_CELL_GROUP_SUPPORTED check failed"
    ) ? 1 : 0;
    EXPECT_EQ(result, 1) << "nTBs boundary condition test failed";

    // 2. Test num_CBs > MAX_N_CBS_PER_TB_SUPPORTED
    result = testBoundaryCondition(
        2,  // Small value for nTBs
        MAX_N_CBS_PER_TB_SUPPORTED + 1,  // Exceed max CBs per TB
        1024,  // Small value for maxTbSizeBytes
        "num_CBs > MAX_N_CBS_PER_TB_SUPPORTED check failed"
    ) ? 1 : 0;
    EXPECT_EQ(result, 1) << "num_CBs boundary condition test failed";

    // 3. Test maxTBByteSize > MAX_BYTES_PER_TRANSPORT_BLOCK
    result = testBoundaryCondition(
        2,  // Small value for nTBs
        2,  // Small value for numCBs
        MAX_BYTES_PER_TRANSPORT_BLOCK + 1,  // Exceed max TB size
        "maxTBByteSize > MAX_BYTES_PER_TRANSPORT_BLOCK check failed"
    ) ? 1 : 0;
    EXPECT_EQ(result, 1) << "maxTBByteSize boundary condition test failed";
}

TEST(PuschRxCrcDecodeTest, SetupFunction)
{
    EXPECT_EQ(TestPuschRxCrcDecodeSetup(), 1) << "Setup function test failed";
}

TEST(CRCTest, PrepareCRCEncodeSetup)
{
    EXPECT_EQ(TestPrepareCRCEncodeSetup(), 1) << "Prepare CRC encode setup test failed";
}

TEST(CRCTest, CrcEncodeSetupMatchesPdschTxUsage)
{
    EXPECT_EQ(TestCrcEncodeSetupMatchesPdschTxUsage(), 1) << "CRC encode setup test failed";
}

TEST(CRCTest, SetupCrcEncodeBoundaryConditions)
{
    bool result = 0;

    // Test null pointer check for d_tbCRCs
    result = testSetupCrcEncodeBoundaryCondition(
        2,  // nTBs
        6,  // maxNCBsPerTB
        1024,  // maxTbSizeBytes
        nullptr,  // d_tbCRCs is nullptr
        nullptr,  // d_inputTransportBlocks
        nullptr,  // d_codeBlocks
        nullptr,  // d_tbPrmsArray
        nullptr,  // cpu_desc
        nullptr,  // gpu_desc
        "d_tbCRCs nullptr check failed in cuphySetupCrcEncode"
    );
    EXPECT_TRUE(result) << "d_tbCRCs nullptr check test failed for cuphySetupCrcEncode";

    // Test null pointer check for d_inputTransportBlocks
    result = testSetupCrcEncodeBoundaryCondition(
        2,  // nTBs
        6,  // maxNCBsPerTB
        1024,  // maxTbSizeBytes
        (uint32_t*)0x1,  // d_tbCRCs is non-nullptr
        nullptr,  // d_inputTransportBlocks is nullptr
        nullptr,  // d_codeBlocks
        nullptr,  // d_tbPrmsArray
        nullptr,  // cpu_desc
        nullptr,  // gpu_desc
        "d_inputTransportBlocks nullptr check failed in cuphySetupCrcEncode"
    );
    EXPECT_TRUE(result) << "d_inputTransportBlocks nullptr check test failed for cuphySetupCrcEncode";

    // Test null pointer check for d_codeBlocks
    result = testSetupCrcEncodeBoundaryCondition(
        2,  // nTBs
        6,  // maxNCBsPerTB
        1024,  // maxTbSizeBytes
        (uint32_t*)0x1,  // d_tbCRCs is non-nullptr
        (uint32_t*)0x1,  // d_inputTransportBlocks is non-nullptr
        nullptr,  // d_codeBlocks is nullptr
        nullptr,  // d_tbPrmsArray
        nullptr,  // cpu_desc
        nullptr,  // gpu_desc
        "d_codeBlocks nullptr check failed in cuphySetupCrcEncode"
    );
    EXPECT_TRUE(result) << "d_codeBlocks nullptr check test failed for cuphySetupCrcEncode";

    // Test null pointer check for d_tbPrmsArray
    result = testSetupCrcEncodeBoundaryCondition(
        2,  // nTBs
        6,  // maxNCBsPerTB
        1024,  // maxTbSizeBytes
        (uint32_t*)0x1,  // d_tbCRCs is non-nullptr
        (uint32_t*)0x1,  // d_inputTransportBlocks is non-nullptr
        (uint8_t*)0x1,   // d_codeBlocks is non-nullptr
        nullptr,  // d_tbPrmsArray is nullptr
        nullptr,  // cpu_desc
        nullptr,  // gpu_desc
        "d_tbPrmsArray nullptr check failed in cuphySetupCrcEncode"
    );
    EXPECT_TRUE(result) << "d_tbPrmsArray nullptr check test failed for cuphySetupCrcEncode";

    // Test null pointer check for cpu_desc
    result = testSetupCrcEncodeBoundaryCondition(
        2,  // nTBs
        6,  // maxNCBsPerTB
        1024,  // maxTbSizeBytes
        (uint32_t*)0x1,  // d_tbCRCs is non-nullptr
        (uint32_t*)0x1,  // d_inputTransportBlocks is non-nullptr
        (uint8_t*)0x1,   // d_codeBlocks is non-nullptr
        (PdschPerTbParams*)0x1,  // d_tbPrmsArray is non-nullptr
        nullptr,  // cpu_desc is nullptr
        nullptr,  // gpu_desc
        "cpu_desc nullptr check failed in cuphySetupCrcEncode"
    );
    EXPECT_TRUE(result) << "cpu_desc nullptr check test failed for cuphySetupCrcEncode";

    // Test null pointer check for gpu_desc
    result = testSetupCrcEncodeBoundaryCondition(
        2,  // nTBs
        6,  // maxNCBsPerTB
        1024,  // maxTbSizeBytes
        (uint32_t*)0x1,  // d_tbCRCs is non-nullptr
        (uint32_t*)0x1,  // d_inputTransportBlocks is non-nullptr
        (uint8_t*)0x1,   // d_codeBlocks is non-nullptr
        (PdschPerTbParams*)0x1,  // d_tbPrmsArray is non-nullptr
        (uint8_t*)0x1,   // cpu_desc is non-nullptr
        nullptr,  // gpu_desc is nullptr
        "gpu_desc nullptr check failed in cuphySetupCrcEncode"
    );
    EXPECT_TRUE(result) << "gpu_desc nullptr check test failed for cuphySetupCrcEncode";

    // Test boundary condition for nTBs > PDSCH_MAX_UES_PER_CELL_GROUP
    result = testSetupCrcEncodeBoundaryCondition(
        PDSCH_MAX_UES_PER_CELL_GROUP + 1,  // nTBs exceeds maximum
        6,  // maxNCBsPerTB
        1024,  // maxTbSizeBytes
        (uint32_t*)0x1,  // d_tbCRCs is non-nullptr
        (uint32_t*)0x1,  // d_inputTransportBlocks is non-nullptr
        (uint8_t*)0x1,   // d_codeBlocks is non-nullptr
        (PdschPerTbParams*)0x1,  // d_tbPrmsArray is non-nullptr
        (uint8_t*)0x1,   // cpu_desc is non-nullptr
        (uint8_t*)0x1,   // gpu_desc is non-nullptr
        "nTBs > PDSCH_MAX_UES_PER_CELL_GROUP check failed in cuphySetupCrcEncode"
    );
    EXPECT_TRUE(result) << "nTBs boundary condition test failed for cuphySetupCrcEncode";

    // Test boundary condition for maxNCBsPerTB > MAX_N_CBS_PER_TB_SUPPORTED
    result = testSetupCrcEncodeBoundaryCondition(
        2,  // nTBs
        MAX_N_CBS_PER_TB_SUPPORTED + 1,  // maxNCBsPerTB exceeds maximum
        1024,  // maxTbSizeBytes
        (uint32_t*)0x1,  // d_tbCRCs is non-nullptr
        (uint32_t*)0x1,  // d_inputTransportBlocks is non-nullptr
        (uint8_t*)0x1,   // d_codeBlocks is non-nullptr
        (PdschPerTbParams*)0x1,  // d_tbPrmsArray is non-nullptr
        (uint8_t*)0x1,   // cpu_desc is non-nullptr
        (uint8_t*)0x1,   // gpu_desc is non-nullptr
        "maxNCBsPerTB > MAX_N_CBS_PER_TB_SUPPORTED check failed in cuphySetupCrcEncode"
    );
    EXPECT_TRUE(result) << "maxNCBsPerTB boundary condition test failed for cuphySetupCrcEncode";

    // Test boundary condition for maxTBByteSize > MAX_BYTES_PER_TRANSPORT_BLOCK
    result = testSetupCrcEncodeBoundaryCondition(
        2,  // nTBs
        6,  // maxNCBsPerTB
        MAX_BYTES_PER_TRANSPORT_BLOCK + 1,  // maxTbSizeBytes exceeds maximum
        (uint32_t*)0x1,  // d_tbCRCs is non-nullptr
        (uint32_t*)0x1,  // d_inputTransportBlocks is non-nullptr
        (uint8_t*)0x1,   // d_codeBlocks is non-nullptr
        (PdschPerTbParams*)0x1,  // d_tbPrmsArray is non-nullptr
        (uint8_t*)0x1,   // cpu_desc is non-nullptr
        (uint8_t*)0x1,   // gpu_desc is non-nullptr
        "maxTBByteSize > MAX_BYTES_PER_TRANSPORT_BLOCK check failed in cuphySetupCrcEncode"
    );
    EXPECT_TRUE(result) << "maxTBByteSize boundary condition test failed for cuphySetupCrcEncode";
}

int main(int argc, char** argv)
{
    testing::InitGoogleTest(&argc, argv);

    int result = RUN_ALL_TESTS();
    return result;
}
