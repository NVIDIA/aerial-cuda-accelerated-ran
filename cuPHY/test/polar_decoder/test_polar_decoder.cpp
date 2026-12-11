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
#include <cuda.h> // for cuLaunchKernel / CUresult
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "cuphy_api.h"
#include "cuphy.h"
#include <vector>
#include <memory>
#include <string>
#include <cstring>  // for memset
#include <cstdlib>
#include <algorithm> // for std::copy
#include "polar_cw_tree_layout.hpp" // codeword-tree buffer regions
#include "polar_op_list_host.hpp" // shared host reference for the SC/fast-SSC operation lists

// Define CUDA_CHECK macro for error checking
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error in file '%s' in line %i : %s.\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            return CUPHY_STATUS_INTERNAL_ERROR; \
        } \
    } while(0)

// Test configuration structure
struct PolarTestConfig {
    const char* description;
    uint16_t nPolCws;
    uint8_t nPolLists;
    uint16_t N_cw;
    uint16_t A_cw;
    uint8_t nCrcBits;
    uint8_t nCbsInUciSeg;
    bool enableAsync;
    bool zeroInsertFlag;
    uint8_t exitFlag;
    uint8_t en_CrcStatus;
    cuphyStatus_t expectedStatus;
};

// LLR pattern types
enum class LLRPattern {
    REALISTIC,      // Mix of positive/negative realistic values
    WEAK,          // Very weak values to trigger list decoder
    STRONG,        // Strong values for reliable decoding
    ALTERNATING,   // Alternating strong/weak pattern
    ULTRA_WEAK,    // Extremely weak values
    CORRUPTED      // Pseudo-random weak values
};

// Tree type patterns
enum class TreePattern {
    STANDARD,           // Standard frozen/info/mixed pattern
    COMPLEX,            // Complex mix with all types
    INFO_HEAVY,         // Many info bits
    MINIMAL,            // Minimal pattern for small sizes
    ALTERNATING,        // Alternating pattern
    FROZEN_HALF_INFO_HALF // Lower half frozen, upper half info: the SC-list
                          // traversal decodes [0,N/2) as one stage-(n-1) R0 node
                          // (no path split, numPaths stays 1) then hits [N/2,N)
                          // as a single stage-(n-1) rate-1 node while numPaths==1,
                          // which is the only shape that reaches the R1_decoder
                          // keep-all branch at numPath==1. Used by the
                          // R1_decoder child-slot regression test.
};

// ---------------------------------------------------------------------------
// Small host-side polar helpers used only by the R1_decoder child-slot
// regression test (see TEST_F R1Decoder_NumPathOne_KeepAll... below).
// These mirror the uplink/UCI conventions the decoder assumes:
//   - natural (non-bit-reversed) Arikan butterfly  d = u * G_N, G2=[1 0;1 1]
//   - gCRC11 = D^11+D^10+D^9+D^5+1, MSB-first, init 0, appended after payload
//   - LLR > 0  <=>  bit == 0
// The transform is involutory, so the same butterfly encodes u->codeword and,
// in the decoder, maps a node's codeword estimate back to u.
// ---------------------------------------------------------------------------

/**
 * In-place natural-order Arikan butterfly transform for polar encoding.
 *
 * The transform is involutory, so it maps message bits u to the codeword and,
 * applied again, maps a node's codeword estimate back to u.
 *
 * @param[in,out] x Bits in natural order; overwritten in place with the transform result.
 * @param[in] N Transform length (power of two).
 */
static inline void PolarButterflyEncodeInPlace(std::vector<uint8_t>& x, const uint32_t N)
{
    for(uint32_t s = 1; s < N; s <<= 1) {
        for(uint32_t start = 0; start < N; start += 2 * s) {
            for(uint32_t k = 0; k < s; k++) {
                x[start + k] = static_cast<uint8_t>(x[start + k] ^ x[start + k + s]);
            }
        }
    }
}

/**
 * Compute MSB-first gCRC11 (3GPP TS 38.212) over the payload bits.
 *
 * @param[in] payload Message bits MSB-first (payload[0] is the most-significant bit).
 * @return The 11 CRC bits MSB-first.
 */
static inline std::vector<uint8_t> PolarCrc11(const std::vector<uint8_t>& payload)
{
    // gCRC11 = x^11+x^10+x^9+x^5+1. Feedback taps below x^11 are x^10,x^9,x^5,x^0,
    // i.e. bits x^10..x^0 = 110 0010 0001b = 0x621.
    constexpr uint32_t GEN = 0x621u;
    uint32_t reg = 0;
    const size_t A = payload.size();
    for(size_t i = 0; i < A + 11; i++) {
        const uint32_t bit = (i < A) ? (payload[i] & 1u) : 0u;
        const uint32_t top = (reg >> 10) & 1u;
        reg = ((reg << 1) | bit) & 0x7FFu;      // 11-bit shift register (x^10..x^0)
        if(top) { reg ^= (GEN & 0x7FFu); }
    }
    std::vector<uint8_t> crc(11);
    for(uint32_t i = 0; i < 11; i++) { crc[i] = static_cast<uint8_t>((reg >> (10 - i)) & 1u); }
    return crc;
}

// Test fixture for Polar Decoder testing
class PolarDecoderTest : public ::testing::Test {
protected:
    // cuPHY polar decoder indexes pCwTreeTypes like a binary tree array:
    // node_idx = (1 << (n - stage)) + sub_idx, where n = floor(log2(N_cw)).
    // NOTE: in `singlePolarDecoder()` the code decrements `stage` before first `get_type()`,
    // so the top-most query uses `stage = n-1`, which maps to `node_idx = 2`.
    // This implies indices [2 .. 2*N_tree-1] are used (0 and 1 are unused),
    // with leaves at [N_tree .. 2*N_tree-1], where N_tree = 1<<n.
    static uint16_t ComputeTreeLeafCount(uint16_t N_cw) {
        if (N_cw <= 1) return 1;
        uint16_t n = 0;
        uint16_t tmp = N_cw;
        while (tmp > 1) {
            tmp >>= 1;
            ++n;
        }
        return static_cast<uint16_t>(1u << n);
    }

    void SetUp() override {
        // Initialize CUDA
        int deviceCount;
        ASSERT_EQ(cudaSuccess, cudaGetDeviceCount(&deviceCount));
        ASSERT_GT(deviceCount, 0);
        ASSERT_EQ(cudaSuccess, cudaSetDevice(0));

        // Create CUDA stream
        ASSERT_EQ(cudaSuccess, cudaStreamCreate(&cuStream));

        // Get descriptor sizes
        ASSERT_EQ(CUPHY_STATUS_SUCCESS, cuphyPolarDecoderGetDescrInfo(&dynDescrSizeBytes, &dynDescrAlignBytes));
        
        // Allocate buffers for descriptors
        ASSERT_EQ(cudaSuccess, cudaMallocHost(&dynDescrBufCpu, dynDescrSizeBytes));
        ASSERT_EQ(cudaSuccess, cudaMalloc(&dynDescrBufGpu, dynDescrSizeBytes));

        // Create polar decoder handle
        ASSERT_EQ(CUPHY_STATUS_SUCCESS, cuphyCreatePolarDecoder(&polarDecoderHndl));

        // Initialize pointers to nullptr
        ResetTestData();
    }

    static inline uint8_t GetPackedBit(const uint8_t* bytes, uint32_t bitIdx)
    {
        return static_cast<uint8_t>((bytes[bitIdx >> 3] >> (bitIdx & 7u)) & 1u);
    }

    static inline uint8_t GetPackedBitMsb(const uint8_t* bytes, uint32_t bitIdx)
    {
        const uint32_t byteIdx = bitIdx >> 3;
        const uint32_t bitInByte = bitIdx & 7u;
        return static_cast<uint8_t>((bytes[byteIdx] >> (7u - bitInByte)) & 1u);
    }

    static inline void SetPackedBit(uint8_t* bytes, uint32_t bitIdx, uint8_t bit)
    {
        const uint32_t byteIdx = bitIdx >> 3;
        const uint32_t shift   = bitIdx & 7u;
        const uint8_t  mask    = static_cast<uint8_t>(1u << shift);
        if(bit) bytes[byteIdx] = static_cast<uint8_t>(bytes[byteIdx] | mask);
        else bytes[byteIdx] = static_cast<uint8_t>(bytes[byteIdx] & ~mask);
    }

    static inline uint8_t GetWordBit(const uint32_t* words, uint32_t bitIdx)
    {
        return static_cast<uint8_t>((words[bitIdx >> 5] >> (bitIdx & 31u)) & 1u);
    }

    static inline uint8_t GetWordBitMsb(const uint32_t* words, uint32_t bitIdx)
    {
        const uint32_t wordIdx = bitIdx >> 5;
        const uint32_t bitInWord = bitIdx & 31u;
        return static_cast<uint8_t>((words[wordIdx] >> (31u - bitInWord)) & 1u);
    }

    void TearDown() override {
        FreeResources();
        if(cuStream) {
            cudaStreamSynchronize(cuStream);
            cudaStreamDestroy(cuStream);
            cuStream = nullptr;
        }
        cudaDeviceSynchronize();
    }

    // Reset all test data pointers
    void ResetTestData() {
        cwPrmsCpu = nullptr;
        cwPrmsGpu = nullptr;
        cwTreeLLRsAddrs = nullptr;
        polCbEstAddrs = nullptr;
        listPolScratchAddrs = nullptr;
        polCrcErrorFlags = nullptr;
    }

    // Generate LLR values based on pattern type
    std::vector<__half> GenerateLLRs(size_t size, LLRPattern pattern, int seed = 0) {
        std::vector<__half> llrs(size);
        
        switch(pattern) {
            case LLRPattern::REALISTIC:
                for(size_t i = 0; i < size; i++) {
                    float val = (i % 2 == 0) ? 2.5f : -1.8f;
                    llrs[i] = __float2half(val);
                }
                break;

            case LLRPattern::WEAK:
                for(size_t i = 0; i < size; i++) {
                    float val = ((i + seed) % 3 == 0) ? 0.1f : -0.1f;
                    llrs[i] = __float2half(val);
                }
                break;

            case LLRPattern::STRONG:
                for(size_t i = 0; i < size; i++) {
                    float val = (i % 2 == 0) ? 5.0f : -5.0f;
                    llrs[i] = __float2half(val);
                }
                break;

            case LLRPattern::ALTERNATING:
                for(size_t i = 0; i < size; i++) {
                    if(i % 4 < 2) {
                        float val = (i % 2 == 0) ? 5.0f : -5.0f;  // Strong
                        llrs[i] = __float2half(val);
                    } else {
                        float val = (i % 2 == 0) ? 0.2f : -0.2f;  // Weak
                        llrs[i] = __float2half(val);
                    }
                }
                break;

            case LLRPattern::ULTRA_WEAK:
                for(size_t i = 0; i < size; i++) {
                    float val = ((i * 7 + seed) % 13 < 6) ? 0.01f : -0.01f;
                    llrs[i] = __float2half(val);
                }
                break;

            case LLRPattern::CORRUPTED:
                for(size_t i = 0; i < size; i++) {
                    float val = ((i * 17 + seed) % 7 == 0) ? 0.05f : -0.05f;
                    llrs[i] = __float2half(val);
                }
                break;
        }

        return llrs;
    }

    // Generate tree types based on pattern
    std::vector<uint8_t> GenerateTreeTypes(size_t size, TreePattern pattern) {
        // 'size' is passed as N_cw in this test. The device code uses a power-of-two
        // leaf count derived from floor(log2(N_cw)).
        const uint16_t N_cw = static_cast<uint16_t>(size);
        const uint16_t N_tree = ComputeTreeLeafCount(N_cw);

        // Full tree array layout: indices [2 .. 2*N_tree-1] used, 0 and 1 unused,
        // then the two operation-list regions (see polar_cw_tree_layout.hpp).
        std::vector<uint8_t> types(cuphy::polar::PolarCwTreeLayout::sizeBytes(N_tree), 0);

        // Build leaf types at indices [N_tree .. 2*N_tree-1].
        // Keep leaves mostly {0,1}. Internal nodes are derived bottom-up to be consistent.
        switch(pattern) {
            case TreePattern::STANDARD:
                for(uint16_t i = 0; i < N_tree; i++) {
                    if(i < N_tree/4) types[N_tree + i] = 0;           // frozen
                    else if(i < (3*N_tree)/4) types[N_tree + i] = 1;  // info
                    else types[N_tree + i] = static_cast<uint8_t>((i & 1) ? 0 : 1); // mixed tail
                }
                break;

            case TreePattern::COMPLEX:
                for(uint16_t i = 0; i < N_tree; i++) {
                    // leaves: 0/1 mix, with occasional 1 to create diversity
                    if(i < N_tree/8) types[N_tree + i] = 0;
                    else if(i < N_tree/4) types[N_tree + i] = 1;
                    else types[N_tree + i] = static_cast<uint8_t>((i * 3u) & 1u);
                }
                break;

            case TreePattern::INFO_HEAVY:
                for(uint16_t i = 0; i < N_tree; i++) {
                    if(i < N_tree/8) types[N_tree + i] = 0;
                    else if(i < (7*N_tree)/8) types[N_tree + i] = 1;
                    else types[N_tree + i] = static_cast<uint8_t>((i & 1) ? 0 : 1);
                }
                break;

            case TreePattern::MINIMAL:
                for(uint16_t i = 0; i < N_tree; i++) {
                    if(i < N_tree/3) types[N_tree + i] = 0;
                    else if(i < (2*N_tree)/3) types[N_tree + i] = 1;
                    else types[N_tree + i] = static_cast<uint8_t>((i & 1) ? 0 : 1);
                }
                break;

            case TreePattern::ALTERNATING:
                // This pattern is intentionally constructed so that:
                // - leaf 0 is an info bit (type 1), enabling the (type==1 && stage==0) path
                // - all ancestors remain mixed (type 3), preventing early pruning at stage>0
                //   and ensuring we reach stage 0 during traversal.
                for(uint16_t i = 0; i < N_tree; i++) {
                    types[N_tree + i] = static_cast<uint8_t>((i & 1) ? 0 : 1); // 1,0,1,0,...
                }
                break;

            case TreePattern::FROZEN_HALF_INFO_HALF:
                // Lower half frozen (type 0), upper half info (type 1). The node
                // covering [0,N/2) is a uniform stage-(n-1) R0 node and [N/2,N) a
                // uniform stage-(n-1) rate-1 node; their common parent (the root)
                // is mixed, so the SC-list opList visits exactly these two nodes.
                for(uint16_t i = 0; i < N_tree; i++) {
                    types[N_tree + i] = static_cast<uint8_t>((i < N_tree / 2) ? 0 : 1);
                }
                break;
        }

        // Derive internal node types bottom-up:
        // 0 if both children are 0, 1 if both children are 1, otherwise 3 (mixed).
        for(int32_t node = static_cast<int32_t>(N_tree) - 1; node >= 2; --node) {
            const uint8_t l = types[static_cast<size_t>(2 * node)];
            const uint8_t r = types[static_cast<size_t>(2 * node + 1)];
            types[static_cast<size_t>(node)] = (l == r && (l == 0 || l == 1)) ? l : 3;
        }

        // Append the SC and fast-SSC operation lists in their own regions using
        // the shared host reference -- the single source of truth that mirrors
        // the compCwTreeTypes device kernel (see polar_op_list_host.hpp).
        {
            using Layout = cuphy::polar::PolarCwTreeLayout;
            const std::vector<uint8_t> scOpList  = cuphy::polar::buildPolarListOpList(types.data(), N_tree);
            const std::vector<uint8_t> fssOpList = cuphy::polar::buildPolarFssOpList(types.data(), N_tree);
            std::copy(scOpList.begin(),  scOpList.end(),  types.begin() + static_cast<std::ptrdiff_t>(Layout::scOpListOffset(N_tree)));
            std::copy(fssOpList.begin(), fssOpList.end(), types.begin() + static_cast<std::ptrdiff_t>(Layout::fssOpListOffset(N_tree)));
        }

        return types;
    }

    // Setup test configuration with specified parameters
    void SetupTestConfiguration(const PolarTestConfig& config) {
        FreeTestData();

        // Allocate memory for codeword parameters
        ASSERT_EQ(cudaSuccess, cudaMallocHost(&cwPrmsCpu, config.nPolCws * sizeof(cuphyPolarCwPrm_t)));
        ASSERT_EQ(cudaSuccess, cudaMalloc(&cwPrmsGpu, config.nPolCws * sizeof(cuphyPolarCwPrm_t)));

        // Allocate memory for LLR addresses
        ASSERT_EQ(cudaSuccess, cudaMallocHost(&cwTreeLLRsAddrs, config.nPolCws * sizeof(__half*)));
        
        // Allocate memory for estimated codeblocks
        ASSERT_EQ(cudaSuccess, cudaMallocHost(&polCbEstAddrs, config.nPolCws * sizeof(uint32_t*)));

        // Allocate memory for list polar scratch (only if list size > 1)
        if(config.nPolLists > 1) {
            ASSERT_EQ(cudaSuccess, cudaMallocHost(&listPolScratchAddrs, config.nPolCws * sizeof(bool*)));
        }

        // Allocate memory for CRC error flags
        ASSERT_EQ(cudaSuccess, cudaMalloc(&polCrcErrorFlags, config.nPolCws * sizeof(uint8_t)));
        ASSERT_EQ(cudaSuccess, cudaMemset(polCrcErrorFlags, 0, config.nPolCws * sizeof(uint8_t)));

        // Initialize each codeword
        for(uint16_t i = 0; i < config.nPolCws; i++) {
            SetupSingleCodeword(i, config);
        }

        // Copy initialized parameters to GPU
        ASSERT_EQ(cudaSuccess, cudaMemcpy(cwPrmsGpu, cwPrmsCpu, config.nPolCws * sizeof(cuphyPolarCwPrm_t), cudaMemcpyHostToDevice));
        ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
    }

    // Setup a single codeword with specified configuration
    void SetupSingleCodeword(uint16_t cwIdx, const PolarTestConfig& config) {
        // Clear the structure
        memset(&cwPrmsCpu[cwIdx], 0, sizeof(cuphyPolarCwPrm_t));

        // Set basic parameters
        cwPrmsCpu[cwIdx].N_cw = config.N_cw;
        cwPrmsCpu[cwIdx].nCrcBits = config.nCrcBits;
        cwPrmsCpu[cwIdx].A_cw = config.A_cw;
        cwPrmsCpu[cwIdx].exitFlag = config.exitFlag;
        cwPrmsCpu[cwIdx].nCbsInUciSeg = config.nCbsInUciSeg;
        cwPrmsCpu[cwIdx].cbIdxWithinUciSeg = cwIdx;
        cwPrmsCpu[cwIdx].zeroInsertFlag = config.zeroInsertFlag ? (cwIdx == 0 ? 1 : 0) : 0;
        cwPrmsCpu[cwIdx].en_CrcStatus = config.en_CrcStatus;

        // Allocate and setup LLR buffer
        size_t llrSize = 2 * config.N_cw;
        ASSERT_EQ(cudaSuccess, cudaMalloc(&cwTreeLLRsAddrs[cwIdx], llrSize * sizeof(__half)));

        // Allocate estimation buffer
        size_t estSize = (config.A_cw + 31) / 32; // Round up to words
        ASSERT_EQ(cudaSuccess, cudaMalloc(&polCbEstAddrs[cwIdx], estSize * sizeof(uint32_t)));
        ASSERT_EQ(cudaSuccess, cudaMemset(polCbEstAddrs[cwIdx], 0, estSize * sizeof(uint32_t)));

        // Allocate list scratch if needed
        if(listPolScratchAddrs && config.nPolLists > 1) {
            ASSERT_EQ(cudaSuccess, cudaMalloc(&listPolScratchAddrs[cwIdx], 8192 * sizeof(bool)));
            ASSERT_EQ(cudaSuccess, cudaMemset(listPolScratchAddrs[cwIdx], 0, 8192 * sizeof(bool)));
        }

        // Set pointers
        cwPrmsCpu[cwIdx].pCwTreeLLRs = cwTreeLLRsAddrs[cwIdx];
        cwPrmsCpu[cwIdx].pCwLLRs = cwTreeLLRsAddrs[cwIdx];
        cwPrmsCpu[cwIdx].pCbEst = polCbEstAddrs[cwIdx];

        // Allocate CRC status buffer
        uint8_t* tempCrcStatus;
        ASSERT_EQ(cudaSuccess, cudaMalloc(&tempCrcStatus, sizeof(uint8_t)));
        ASSERT_EQ(cudaSuccess, cudaMemset(tempCrcStatus, 0, sizeof(uint8_t)));
        cwPrmsCpu[cwIdx].pCrcStatus = tempCrcStatus;

        // Allocate CRC status 1 buffer if needed
        if(config.en_CrcStatus & 0x80) {
            uint8_t* tempCrcStatus1;
            ASSERT_EQ(cudaSuccess, cudaMalloc(&tempCrcStatus1, sizeof(uint8_t)));
            ASSERT_EQ(cudaSuccess, cudaMemset(tempCrcStatus1, 0, sizeof(uint8_t)));
            cwPrmsCpu[cwIdx].pCrcStatus1 = tempCrcStatus1;
        } else {
            cwPrmsCpu[cwIdx].pCrcStatus1 = nullptr;
        }

        // Allocate UCI segment estimation buffer if needed
        if(config.nCbsInUciSeg > 1) {
            uint32_t* tempUciSegEst;
            size_t uciSize = config.nCbsInUciSeg * estSize;
            ASSERT_EQ(cudaSuccess, cudaMalloc(&tempUciSegEst, uciSize * sizeof(uint32_t)));
            ASSERT_EQ(cudaSuccess, cudaMemset(tempUciSegEst, 0, uciSize * sizeof(uint32_t)));
            cwPrmsCpu[cwIdx].pUciSegEst = tempUciSegEst;
        } else {
            cwPrmsCpu[cwIdx].pUciSegEst = nullptr;
        }

        // Allocate and setup tree types
        uint8_t* tempTreeTypes;
        auto hostTreeTypes = GenerateTreeTypes(config.N_cw, TreePattern::STANDARD);
        ASSERT_EQ(cudaSuccess, cudaMalloc(&tempTreeTypes, hostTreeTypes.size() * sizeof(uint8_t)));
        ASSERT_EQ(cudaSuccess, cudaMemcpy(tempTreeTypes, hostTreeTypes.data(), hostTreeTypes.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
        cwPrmsCpu[cwIdx].pCwTreeTypes = tempTreeTypes;
    }

    // Setup LLRs with specified pattern
    void SetupLLRs(const PolarTestConfig& config, LLRPattern pattern, int seed = 0) {
        for(uint16_t i = 0; i < config.nPolCws; i++) {
            size_t llrSize = 2 * config.N_cw;
            auto hostLLRs = GenerateLLRs(llrSize, pattern, seed + i);
            ASSERT_EQ(cudaSuccess, cudaMemcpy(cwTreeLLRsAddrs[i], hostLLRs.data(), llrSize * sizeof(__half), cudaMemcpyHostToDevice));
        }
    }

    // Setup tree types with specified pattern
    void SetupTreeTypes(const PolarTestConfig& config, TreePattern pattern) {
        for(uint16_t i = 0; i < config.nPolCws; i++) {
            auto hostTreeTypes = GenerateTreeTypes(config.N_cw, pattern);
            ASSERT_EQ(cudaSuccess, cudaMemcpy((void*)cwPrmsCpu[i].pCwTreeTypes, hostTreeTypes.data(), 
                hostTreeTypes.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
        }
    }

    // Run polar decoder with current configuration
    cuphyStatus_t RunPolarDecoder(const PolarTestConfig& config) {
        cuphyPolarDecoderLaunchCfg_t launchCfg = {};

        cuphyStatus_t status = cuphySetupPolarDecoder(
            polarDecoderHndl,
            config.nPolCws,
            cwTreeLLRsAddrs,
            cwPrmsGpu,
            cwPrmsCpu,
            polCbEstAddrs,
            listPolScratchAddrs,
            config.nPolLists,
            polCrcErrorFlags,
            config.enableAsync,
            dynDescrBufCpu,
            dynDescrBufGpu,
            cwTreeLLRsAddrs,
            polCbEstAddrs,
            listPolScratchAddrs,
            &launchCfg,
            cuStream);

        if(status == CUPHY_STATUS_SUCCESS) {
            if(!config.enableAsync) {
                CUDA_CHECK(cudaMemcpyAsync(cwPrmsGpu, cwPrmsCpu, 
                    config.nPolCws * sizeof(cuphyPolarCwPrm_t), 
                    cudaMemcpyHostToDevice, cuStream));
                
                CUDA_CHECK(cudaMemcpyAsync(dynDescrBufGpu, dynDescrBufCpu, 
                    dynDescrSizeBytes, cudaMemcpyHostToDevice, cuStream));

                CUDA_CHECK(cudaStreamSynchronize(cuStream));
            }

            if(launchCfg.kernelNodeParamsDriver.func != nullptr) {
                CUresult runStatus = cuLaunchKernel(
                    launchCfg.kernelNodeParamsDriver.func,
                    launchCfg.kernelNodeParamsDriver.gridDimX,
                    launchCfg.kernelNodeParamsDriver.gridDimY,
                    launchCfg.kernelNodeParamsDriver.gridDimZ,
                    launchCfg.kernelNodeParamsDriver.blockDimX,
                    launchCfg.kernelNodeParamsDriver.blockDimY,
                    launchCfg.kernelNodeParamsDriver.blockDimZ,
                    launchCfg.kernelNodeParamsDriver.sharedMemBytes,
                    static_cast<CUstream>(cuStream),
                    launchCfg.kernelNodeParamsDriver.kernelParams,
                    launchCfg.kernelNodeParamsDriver.extra);

                if(runStatus != CUDA_SUCCESS) {
                    const char* errorStr;
                    cuGetErrorString(runStatus, &errorStr);
                    fprintf(stderr, "CUDA driver error in kernel launch: %s\n", errorStr);
                    return CUPHY_STATUS_INTERNAL_ERROR;
                }

                CUDA_CHECK(cudaStreamSynchronize(cuStream));
            }
        }

        return status;
    }

    void VerifyOutputs(const PolarTestConfig& config)
    {
        // Basic sanity invariants on decoded output + CRC flag buffers.
        // This does not assume any particular correctness for synthetic LLR/tree patterns,
        // but it ensures we read back results and that buffers are consistent/clean.

        std::vector<uint8_t> crcErr(config.nPolCws, 0);
        ASSERT_EQ(cudaSuccess, cudaMemcpy(crcErr.data(), polCrcErrorFlags, config.nPolCws * sizeof(uint8_t), cudaMemcpyDeviceToHost));
        for(uint16_t cw = 0; cw < config.nPolCws; ++cw)
        {
            EXPECT_TRUE(crcErr[cw] == 0u || crcErr[cw] == 1u) << "CRC error flag not boolean at cw=" << cw;
        }

        for(uint16_t cw = 0; cw < config.nPolCws; ++cw)
        {
            const uint32_t nWords = static_cast<uint32_t>((config.A_cw + 31u) / 32u);
            std::vector<uint32_t> est(nWords, 0xFFFFFFFFu);
            ASSERT_EQ(cudaSuccess,
                      cudaMemcpy(est.data(), polCbEstAddrs[cw], nWords * sizeof(uint32_t), cudaMemcpyDeviceToHost));

            // For exitFlag tests, the kernel should early-return and leave outputs unchanged (we memset to 0).
            if(config.exitFlag != 0)
            {
                for(uint32_t w = 0; w < nWords; ++w)
                {
                    EXPECT_EQ(0u, est[w]) << "exitFlag set but output changed, cw=" << cw << " word=" << w;
                }
            }

            // CRC status bytes should remain within a small range when enabled.
            if(config.en_CrcStatus != 0 && cwPrmsCpu && cwPrmsCpu[cw].pCrcStatus)
            {
                uint8_t st = 0xFF;
                ASSERT_EQ(cudaSuccess, cudaMemcpy(&st, cwPrmsCpu[cw].pCrcStatus, sizeof(uint8_t), cudaMemcpyDeviceToHost));
                EXPECT_LE(st, 3u) << "Unexpected CRC status value, cw=" << cw;
            }
            if(cwPrmsCpu && cwPrmsCpu[cw].pCrcStatus1)
            {
                uint8_t st1 = 0xFF;
                ASSERT_EQ(cudaSuccess, cudaMemcpy(&st1, cwPrmsCpu[cw].pCrcStatus1, sizeof(uint8_t), cudaMemcpyDeviceToHost));
                EXPECT_LE(st1, 3u) << "Unexpected CRC status1 value, cw=" << cw;
            }
        }
    }

    // Test a configuration and verify result
    void TestConfiguration(const PolarTestConfig& config, LLRPattern llrPattern = LLRPattern::REALISTIC, 
                          TreePattern treePattern = TreePattern::STANDARD) {
        printf("Testing: %s\n", config.description);
        
        SetupTestConfiguration(config);
        SetupLLRs(config, llrPattern);
        if(treePattern != TreePattern::STANDARD) {
            SetupTreeTypes(config, treePattern);
        }

        cuphyStatus_t status = RunPolarDecoder(config);
        EXPECT_EQ(config.expectedStatus, status) << "Failed for: " << config.description;

        if(status == CUPHY_STATUS_SUCCESS)
        {
            VerifyOutputs(config);
        }

        FreeTestData();
    }

    void FreeTestData() {
        if(cwTreeLLRsAddrs) {
            for(uint16_t i = 0; i < maxPolCws; i++) {
                if(cwTreeLLRsAddrs[i]) {
                    cudaFree(cwTreeLLRsAddrs[i]);
                    cwTreeLLRsAddrs[i] = nullptr;
                }
            }
            cudaFreeHost(cwTreeLLRsAddrs);
            cwTreeLLRsAddrs = nullptr;
        }

        if(polCbEstAddrs) {
            for(uint16_t i = 0; i < maxPolCws; i++) {
                if(polCbEstAddrs[i]) {
                    cudaFree(polCbEstAddrs[i]);
                    polCbEstAddrs[i] = nullptr;
                }
            }
            cudaFreeHost(polCbEstAddrs);
            polCbEstAddrs = nullptr;
        }

        if(listPolScratchAddrs) {
            for(uint16_t i = 0; i < maxPolCws; i++) {
                if(listPolScratchAddrs[i]) {
                    cudaFree(listPolScratchAddrs[i]);
                    listPolScratchAddrs[i] = nullptr;
                }
            }
            cudaFreeHost(listPolScratchAddrs);
            listPolScratchAddrs = nullptr;
        }

        if(polCrcErrorFlags) {
            cudaFree(polCrcErrorFlags);
            polCrcErrorFlags = nullptr;
        }

        if(cwPrmsCpu) {
            // Free individual allocated buffers
            for(uint16_t i = 0; i < maxPolCws; i++) {
                if(cwPrmsCpu[i].pCrcStatus) cudaFree((void*)cwPrmsCpu[i].pCrcStatus);
                if(cwPrmsCpu[i].pCrcStatus1) cudaFree((void*)cwPrmsCpu[i].pCrcStatus1);
                if(cwPrmsCpu[i].pUciSegEst) cudaFree((void*)cwPrmsCpu[i].pUciSegEst);
                if(cwPrmsCpu[i].pCwTreeTypes) cudaFree((void*)cwPrmsCpu[i].pCwTreeTypes);
            }
            cudaFreeHost(cwPrmsCpu);
            cwPrmsCpu = nullptr;
        }

        if(cwPrmsGpu) {
            cudaFree(cwPrmsGpu);
            cwPrmsGpu = nullptr;
        }
    }

    void FreeResources() {
        FreeTestData();

        if(polarDecoderHndl) {
            cuphyDestroyPolarDecoder(polarDecoderHndl);
            polarDecoderHndl = nullptr;
        }

        if(dynDescrBufCpu) {
            cudaFreeHost(dynDescrBufCpu);
            dynDescrBufCpu = nullptr;
        }
        if(dynDescrBufGpu) {
            cudaFree(dynDescrBufGpu);
            dynDescrBufGpu = nullptr;
        }
    }

    // Test parameters and resources
    cudaStream_t cuStream;
    const uint16_t maxPolCws = 273;

    // Descriptor information
    size_t dynDescrSizeBytes = 0;
    size_t dynDescrAlignBytes = 0;

    // Memory resources
    void* dynDescrBufCpu = nullptr;
    void* dynDescrBufGpu = nullptr;
    cuphyPolarCwPrm_t* cwPrmsCpu = nullptr;
    cuphyPolarCwPrm_t* cwPrmsGpu = nullptr;
    __half** cwTreeLLRsAddrs = nullptr;
    uint32_t** polCbEstAddrs = nullptr;
    bool** listPolScratchAddrs = nullptr;
    uint8_t* polCrcErrorFlags = nullptr;

    // Handle
    cuphyPolarDecoderHndl_t polarDecoderHndl = nullptr;
};

// Comprehensive basic functionality test
TEST_F(PolarDecoderTest, ComprehensiveBasicFunctionalityTest) {
    std::vector<PolarTestConfig> configs = {
        {"Basic functionality", 1, 1, 1024, 512, 24, 1, false, false, 0, 1, CUPHY_STATUS_SUCCESS},
        {"Multiple codewords", 4, 1, 1024, 512, 24, 1, false, false, 0, 1, CUPHY_STATUS_SUCCESS},
        {"List decoding size 2", 1, 2, 1024, 512, 24, 1, false, false, 0, 1, CUPHY_STATUS_SUCCESS},
        {"List decoding size 4", 1, 4, 1024, 512, 24, 1, false, false, 0, 1, CUPHY_STATUS_SUCCESS},
        {"List decoding size 8", 1, 8, 1024, 512, 24, 1, false, false, 0, 1, CUPHY_STATUS_SUCCESS},
        {"Async copy enabled", 1, 1, 1024, 512, 24, 1, true, false, 0, 1, CUPHY_STATUS_SUCCESS},
        {"Maximum codewords", maxPolCws, 1, 1024, 512, 24, 1, false, false, 0, 1, CUPHY_STATUS_SUCCESS},
        {"Small codeword", 1, 1, 64, 32, 8, 1, false, false, 0, 1, CUPHY_STATUS_SUCCESS},
        {"Large codeword", 1, 1, 1024, 768, 16, 1, false, false, 0, 1, CUPHY_STATUS_SUCCESS},
        {"Minimum parameters", 1, 1, 32, 16, 0, 1, false, false, 0, 1, CUPHY_STATUS_SUCCESS},
        // Exit-flag early return in the non-list kernel
        {"Exit flag set", 1, 1, 1024, 512, 24, 1, false, false, 1, 1, CUPHY_STATUS_SUCCESS},
        // Exit-flag early return in the list-decoder kernel (`listPolarDecoderKernel`)
        {"Exit flag set (list size 2)", 1, 2, 1024, 512, 24, 1, false, false, 1, 1, CUPHY_STATUS_SUCCESS}
    };

    for(const auto& config : configs) {
        TestConfiguration(config);
    }
}

// Comprehensive CRC and validation test
TEST_F(PolarDecoderTest, ComprehensiveCrcAndValidationTest) {
    std::vector<uint8_t> crcSizes = {0, 2, 4, 6, 8, 11, 16, 24};
    std::vector<uint8_t> crcStatusFlags = {1, 0xC0, 0xFF};
    
    for(uint8_t crcSize : crcSizes) {
        for(uint8_t statusFlag : crcStatusFlags) {
            PolarTestConfig config = {
                "CRC test", 1, 1, 1024, 512, crcSize, 1, false, false, 0, statusFlag, CUPHY_STATUS_SUCCESS
            };
            TestConfiguration(config, LLRPattern::REALISTIC);
        }
    }

    // Test CRC success path with strong LLRs
    PolarTestConfig strongConfig = {
        "CRC success path", 1, 1, 32, 16, 8, 1, false, false, 0, 0xC0, CUPHY_STATUS_SUCCESS
    };
    TestConfiguration(strongConfig, LLRPattern::STRONG);
}

// Deterministic correctness check for existing decoder cases:
// If *all* leaf LLRs are strongly positive, the hard decision is 0 for every visited bit, so the
// decoded payload must be all-zeros (independent of tree pruning details).
TEST_F(PolarDecoderTest, Deterministic_StrongPositiveLLRs_ProduceZeroPayload) {
    constexpr uint16_t N_cw     = 512;
    constexpr uint16_t A_cw     = 58;
    constexpr uint8_t  nCrcBits = 6;
    constexpr uint16_t K_cw     = static_cast<uint16_t>(A_cw + nCrcBits);

    PolarTestConfig cfg = {
        "Deterministic zeros from +LLR", // description
        1,                                // nPolCws
        1,                                // nPolLists
        N_cw,                              // N_cw
        A_cw,                              // A_cw
        nCrcBits,                          // nCrcBits
        1,                                // nCbsInUciSeg
        false,                            // enableAsync
        false,                            // zeroInsertFlag
        0,                                // exitFlag
        0,                                // en_CrcStatus
        CUPHY_STATUS_SUCCESS              // expectedStatus
    };

    SetupTestConfiguration(cfg);

    // Compute cwTreeTypes using compCwTreeTypes kernel for a single UCI segment.
    cuphyPolarUciSegPrm_t hSegPrm{};
    hSegPrm.nCbs           = 1;
    hSegPrm.childCbIdxs[0] = 0;
    hSegPrm.childCbIdxs[1] = 0;
    hSegPrm.zeroInsertFlag = 0;
    hSegPrm.nCrcBits       = nCrcBits;
    hSegPrm.K_cw           = K_cw;
    hSegPrm.N_cw           = N_cw;
    hSegPrm.E_seg          = 0;
    hSegPrm.E_cw           = 0;
    hSegPrm.n_cw           = 9; // log2(512)

    cuphyPolarUciSegPrm_t* dSegPrm = nullptr;
    ASSERT_EQ(cudaSuccess, cudaMalloc(&dSegPrm, sizeof(cuphyPolarUciSegPrm_t)));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(dSegPrm, &hSegPrm, sizeof(cuphyPolarUciSegPrm_t), cudaMemcpyHostToDevice));

    size_t compDynSz = 0, compDynAlign = 0;
    ASSERT_EQ(CUPHY_STATUS_SUCCESS, cuphyCompCwTreeTypesGetDescrInfo(&compDynSz, &compDynAlign));
    (void)compDynAlign;

    void* compDynCpu = nullptr;
    void* compDynGpu = nullptr;
    ASSERT_EQ(cudaSuccess, cudaMallocHost(&compDynCpu, compDynSz));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&compDynGpu, compDynSz));

    void* compDynCpuTreeAddrs = nullptr;
    ASSERT_EQ(cudaSuccess, cudaMallocHost(&compDynCpuTreeAddrs, sizeof(uint8_t*) * 1));

    cuphyCompCwTreeTypesHndl_t compHndl = nullptr;
    ASSERT_EQ(CUPHY_STATUS_SUCCESS, cuphyCreateCompCwTreeTypes(&compHndl));

    cuphyCompCwTreeTypesLaunchCfg_t compLaunchCfg{};
    std::vector<uint8_t*> cwTreeTypesAddrsCpu(1);
    cwTreeTypesAddrsCpu[0] = reinterpret_cast<uint8_t*>(cwPrmsCpu[0].pCwTreeTypes);

    const bool enableDescrAsync = false;
    ASSERT_EQ(CUPHY_STATUS_SUCCESS,
              cuphySetupCompCwTreeTypes(compHndl,
                                       /*nPolUciSegs*/ 1,
                                       &hSegPrm,
                                       dSegPrm,
                                       cwTreeTypesAddrsCpu.data(),
                                       compDynCpu,
                                       compDynGpu,
                                       compDynCpuTreeAddrs,
                                       enableDescrAsync,
                                       &compLaunchCfg,
                                       cuStream));
    ASSERT_EQ(cudaSuccess, cudaMemcpyAsync(compDynGpu, compDynCpu, compDynSz, cudaMemcpyHostToDevice, cuStream));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(cuStream));

    {
        const CUDA_KERNEL_NODE_PARAMS& p = compLaunchCfg.kernelNodeParamsDriver;
        ASSERT_NE(nullptr, p.func);
        const CUresult runStatus = cuLaunchKernel(p.func,
                                                  p.gridDimX, p.gridDimY, p.gridDimZ,
                                                  p.blockDimX, p.blockDimY, p.blockDimZ,
                                                  p.sharedMemBytes,
                                                  static_cast<CUstream>(cuStream),
                                                  p.kernelParams,
                                                  p.extra);
        ASSERT_EQ(CUDA_SUCCESS, runStatus);
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(cuStream));
    }

    ASSERT_EQ(CUPHY_STATUS_SUCCESS, cuphyDestroyCompCwTreeTypes(compHndl));
    cudaFree(dSegPrm);
    cudaFreeHost(compDynCpu);
    cudaFree(compDynGpu);
    cudaFreeHost(compDynCpuTreeAddrs);

    // Leaf LLRs: all strongly positive => decoded payload must be all zeros.
    constexpr float L = 8.0f;
    std::vector<__half> hLLRs(N_cw, __float2half(+L));
    ASSERT_EQ(cudaSuccess, cudaMemset(cwTreeLLRsAddrs[0], 0, 2u * static_cast<size_t>(N_cw) * sizeof(__half)));
    ASSERT_EQ(cudaSuccess,
              cudaMemcpy(reinterpret_cast<void*>(cwTreeLLRsAddrs[0] + N_cw),
                         hLLRs.data(),
                         N_cw * sizeof(__half),
                         cudaMemcpyHostToDevice));

    ASSERT_EQ(CUPHY_STATUS_SUCCESS, RunPolarDecoder(cfg));

    const uint32_t outWords = (A_cw + 31u) / 32u;
    std::vector<uint32_t> hEst(outWords, 0xFFFFFFFFu);
    ASSERT_EQ(cudaSuccess, cudaMemcpy(hEst.data(), polCbEstAddrs[0], outWords * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    for(uint32_t w = 0; w < outWords; ++w)
    {
        ASSERT_EQ(0u, hEst[w]) << "Expected all-zero payload word, word=" << w;
    }

    FreeTestData();
}

// Targeted test to cover `validate_crc()` CRC16 path (nCrcBits == 11) in the list-decoder finalize stage.
// `validate_crc()` is only executed when list decoding runs, which requires:
// - nPolLists > 1 (launch list kernel)
// - initial single-pass CRC check fails (so list decoder is invoked)
//
// We use multiple codewords and a corrupted LLR pattern to make CRC failure extremely likely for at least
// one codeword (sufficient for statement/branch coverage).
TEST_F(PolarDecoderTest, CoversValidateCrcCrc16PathInListDecoder) {
    PolarTestConfig cfg = {
        "validate_crc CRC16 (list decoder)", // description
        64,                                  // nPolCws
        2,                                   // nPolLists
        128,                                 // N_cw
        63,                                  // A_cw
        11,                                  // nCrcBits (CRC16 LUT path + maskCrc=0xFFF)
        1,                                   // nCbsInUciSeg
        false,                               // enableAsync
        false,                               // zeroInsertFlag
        0,                                   // exitFlag
        1,                                   // en_CrcStatus
        CUPHY_STATUS_SUCCESS                 // expectedStatus
    };
    TestConfiguration(cfg, LLRPattern::CORRUPTED, TreePattern::INFO_HEAVY);
}

// Targeted test to exercise the tail-word path in `xorBits()` (bit copy that crosses a 32-bit boundary).
// This happens in `append_and_validate_crc()` when appending CRC bits at a payload bit index that is not
// 32-bit aligned and the CRC length exceeds the remaining head bits in that destination word.
TEST_F(PolarDecoderTest, CoversXorBitsTailWordWhenAppendingCrc) {
    PolarTestConfig cfg = {
        "Misaligned payload crosses word", // description
        1,                                 // nPolCws
        1,                                 // nPolLists
        128,                               // N_cw
        63,                                // A_cw (bitIdxDst=63 => bIdx_d=31 => only 1 head bit left)
        13,                                // nCrcBits (sz=13 > numHeadBits=1 => triggers tail-word copy)
        1,                                 // nCbsInUciSeg
        false,                             // enableAsync
        false,                             // zeroInsertFlag
        0,                                 // exitFlag
        1,                                 // en_CrcStatus
        CUPHY_STATUS_SUCCESS               // expectedStatus
    };
    TestConfiguration(cfg, LLRPattern::STRONG, TreePattern::INFO_HEAVY);
}

// Targeted test to exercise the "partial tail-word" block in `resetBits()`.
// `resetBits(estBits, A_cw, nCrcBits)` is called in the list-polar decoder finalize stage.
// We choose A_cw such that (A_cw % 32) is large (few head bits left) and nCrcBits spills into
// the next word but not a full word, which forces:
//   num_head_bits < sz  and  num_tail_bits > 0
// inside `resetBits()`.
TEST_F(PolarDecoderTest, CoversResetBitsPartialTailWordWhenClearingCrc) {
    PolarTestConfig cfg = {
        "Misaligned CRC clear crosses word", // description
        1,                                   // nPolCws
        4,                                   // nPolLists (enable list decoder path)
        128,                                 // N_cw (> 31 required by list decoder)
        63,                                  // A_cw (bitIdx=63 => bIdx=31 => num_head_bits=1)
        13,                                  // nCrcBits (13 > 1 and 12 tail bits => hits partial tail-word)
        1,                                   // nCbsInUciSeg
        false,                               // enableAsync
        false,                               // zeroInsertFlag
        0,                                   // exitFlag
        1,                                   // en_CrcStatus
        CUPHY_STATUS_SUCCESS                 // expectedStatus
    };

    // Using nCrcBits != {6,11} makes CRC checking unconditionally fail in the current implementation,
    // guaranteeing the list-decoder finalize path (and `resetBits()`) executes deterministically.
    TestConfiguration(cfg, LLRPattern::STRONG, TreePattern::INFO_HEAVY);
}

// Comprehensive UCI segment test
TEST_F(PolarDecoderTest, ComprehensiveUciSegmentTest) {
    std::vector<PolarTestConfig> configs = {
        {"Two CBs in UCI", 2, 1, 1024, 512, 24, 2, false, true, 0, 1, CUPHY_STATUS_SUCCESS},
        // Covers the `zeroInsertFlag == 0` branch in `updateUciSegEstForTwoCbsInUciSeg()` (CB0 path).
        {"Two CBs in UCI (no zero insert)", 2, 1, 1024, 512, 24, 2, false, false, 0, 1, CUPHY_STATUS_SUCCESS},
        // Covers the `updateUciSegEstForTwoCbsInUciSeg()` call site in the list-decoder path
        // (`listPolarDecoder()`), which is only executed when list decoding is enabled and the
        // initial single-pass CRC check fails.
        // Using nCrcBits != {6,11} makes the current CRC check deterministically fail, so the
        // list decoder runs every time.
        {"Two CBs in UCI (list decode)", 2, 2, 1024, 512, 13, 2, false, false, 0, 1, CUPHY_STATUS_SUCCESS},
        {"Three CBs in UCI", 3, 1, 1024, 512, 24, 3, false, true, 0, 1, CUPHY_STATUS_SUCCESS},
        {"Zero insertion flag", 2, 1, 1024, 512, 24, 2, false, true, 0, 1, CUPHY_STATUS_SUCCESS}
    };
    
    for(const auto& config : configs) {
        TestConfiguration(config);
    }
}

// Comprehensive list decoder test
TEST_F(PolarDecoderTest, ComprehensiveListDecoderTest) {
    std::vector<uint8_t> listSizes = {2, 4, 8};
    std::vector<LLRPattern> patterns = {LLRPattern::WEAK, LLRPattern::ULTRA_WEAK, LLRPattern::CORRUPTED, LLRPattern::ALTERNATING};
    
    for(uint8_t listSize : listSizes) {
        for(LLRPattern pattern : patterns) {
            PolarTestConfig config = {
                "List decoder test", 1, listSize, 1024, 512, 24, 1, false, false, 0, 1, CUPHY_STATUS_SUCCESS
            };
            TestConfiguration(config, pattern);
        }
    }
    
    // Test with maximum codewords and list decoding
    PolarTestConfig maxConfig = {
        "Max codewords list", maxPolCws, 2, 1024, 512, 24, 1, false, false, 0, 1, CUPHY_STATUS_SUCCESS
    };
    TestConfiguration(maxConfig, LLRPattern::WEAK);
}

// Comprehensive kernel function test
TEST_F(PolarDecoderTest, ComprehensiveKernelFunctionTest) {
    std::vector<PolarTestConfig> configs = {
        // Test different sizes to trigger various kernel functions
        {"Very small kernel", 1, 4, 4, 2, 1, 1, false, false, 0, 1, CUPHY_STATUS_SUCCESS},
        {"Small kernel", 1, 2, 16, 8, 4, 1, false, false, 0, 1, CUPHY_STATUS_SUCCESS},
        {"Medium kernel", 1, 4, 64, 32, 8, 1, false, false, 0, 1, CUPHY_STATUS_SUCCESS},
        {"Large kernel", 1, 8, 256, 128, 16, 1, false, false, 0, 1, CUPHY_STATUS_SUCCESS},
        {"Cooperative kernel", 1, 8, 128, 64, 8, 1, false, false, 0, 1, CUPHY_STATUS_SUCCESS}
    };
    
    std::vector<TreePattern> treePatterns = {TreePattern::COMPLEX, TreePattern::INFO_HEAVY, TreePattern::ALTERNATING};
    
    for(const auto& config : configs) {
        for(TreePattern pattern : treePatterns) {
            TestConfiguration(config, LLRPattern::WEAK, pattern);
        }
    }
}

// Comprehensive bit manipulation test
TEST_F(PolarDecoderTest, ComprehensiveBitManipulationTest) {
    std::vector<PolarTestConfig> configs = {
        {"Bit manipulation 8", 1, 2, 8, 4, 2, 1, false, false, 0, 1, CUPHY_STATUS_SUCCESS},
        {"Bit manipulation 32", 1, 2, 32, 16, 4, 1, false, false, 0, 1, CUPHY_STATUS_SUCCESS},
        {"Bit manipulation 64", 1, 2, 64, 32, 8, 1, false, false, 0, 1, CUPHY_STATUS_SUCCESS},
        {"Word extraction", 1, 1, 96, 48, 12, 1, false, false, 0, 1, CUPHY_STATUS_SUCCESS},
        {"Bit shifting", 1, 1, 80, 40, 10, 1, false, false, 0, 1, CUPHY_STATUS_SUCCESS}
    };
    
    for(const auto& config : configs) {
        TestConfiguration(config, LLRPattern::ULTRA_WEAK, TreePattern::INFO_HEAVY);
    }
}

// Comprehensive edge case test
TEST_F(PolarDecoderTest, ComprehensiveEdgeCaseTest) {
    std::vector<PolarTestConfig> configs = {
        {"Minimal size", 1, 1, 2, 1, 0, 1, false, false, 0, 1, CUPHY_STATUS_SUCCESS},
        {"Single bit", 1, 4, 4, 2, 1, 1, false, false, 0, 1, CUPHY_STATUS_SUCCESS},
        {"Edge size 48", 1, 1, 48, 24, 6, 1, false, false, 0, 1, CUPHY_STATUS_SUCCESS},
        {"Complex tree", 1, 8, 64, 32, 6, 1, false, false, 0, 1, CUPHY_STATUS_SUCCESS}
    };
    
    for(const auto& config : configs) {
        TestConfiguration(config, LLRPattern::ULTRA_WEAK, TreePattern::COMPLEX);
    }
}

// Error handling test
TEST_F(PolarDecoderTest, ErrorHandlingTest) {
    cuphyPolarDecoderLaunchCfg_t launchCfg = {};
    
    // Test zero codewords
    cuphyStatus_t status = cuphySetupPolarDecoder(
        polarDecoderHndl, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 1, nullptr, false,
        dynDescrBufCpu, dynDescrBufGpu, nullptr, nullptr, nullptr, &launchCfg, cuStream);
    EXPECT_NE(CUPHY_STATUS_SUCCESS, status);

    // Test null handle
    status = cuphySetupPolarDecoder(
        nullptr, 1, nullptr, nullptr, nullptr, nullptr, nullptr, 1, nullptr, false,
        dynDescrBufCpu, dynDescrBufGpu, nullptr, nullptr, nullptr, &launchCfg, cuStream);
    EXPECT_EQ(CUPHY_STATUS_INVALID_ARGUMENT, status);

    // Test descriptor info with null parameter
    size_t sizeBytes = 0;
    status = cuphyPolarDecoderGetDescrInfo(&sizeBytes, nullptr);
    EXPECT_NE(CUPHY_STATUS_SUCCESS, status);

    // Test descriptor info normal case
    size_t alignBytes = 0;
    status = cuphyPolarDecoderGetDescrInfo(&sizeBytes, &alignBytes);
    EXPECT_EQ(CUPHY_STATUS_SUCCESS, status);
    EXPECT_GT(sizeBytes, 0);
    EXPECT_GT(alignBytes, 0);
}

// Regression: R1_decoder keep-all child-slot mapping at numPath==1.
//
// The list decoder's R1_decoder keep-all branch (4*numPath <= LIST_SZ) must copy
// candidate word `j` of path `p` into logical child slot `j*numPath + p` so that
// downstream (content-addressed by CRC) reads it. The seemingly equivalent
// `2*j + p` agrees only when numPath==2; at numPath==1 it scatters the 4
// candidates to slots 0,2,4,6 while the surviving logical paths 0..3 read slots
// 0,1,2,3 -- so candidates 2 (flip 2nd-weakest) and 3 (flip both) are dropped and
// paths 1,3 read never-written words.
//
// This vector makes candidate 3 (flip BOTH least-reliable node LLRs) the unique
// CRC-valid answer, so a correct decoder recovers the payload and a decoder with
// the old slot mapping loses it (drops slot 6 / reads garbage at slot 3):
//   - Tree: N=128, lower half frozen, upper half a single stage-6 rate-1 node.
//     The frozen half decodes as one R0 node without splitting paths, so the
//     rate-1 node is reached with numPaths==1 -> keep-all branch.
//   - The frozen-half channel LLRs are set to 0, so the G-combine collapses to
//     node_LLR[i] = L[i] + L[N/2+i] = L[N/2+i]; we place evidence directly in the
//     node domain. Two node positions are given weak, sign-inverted LLRs so the
//     ML hard decision is wrong at both and only flipping both recovers the word.
//   - LIST_SZ=8 keeps the buggy writes in-bounds, isolating the failure to the
//     mis-mapping (not an OOB) so the assertion is a clean output check.
TEST_F(PolarDecoderTest, R1Decoder_NumPathOne_KeepAll_RecoversFlipBothCandidate) {
    constexpr uint16_t N_cw     = 128;
    constexpr uint8_t  nCrcBits = 11;
    constexpr uint16_t A_cw     = 53;                       // K_cw = 64 = the info half
    constexpr uint16_t K_cw     = static_cast<uint16_t>(A_cw + nCrcBits);
    static_assert(K_cw == N_cw / 2, "info half must carry exactly K_cw bits");

    PolarTestConfig cfg = {
        "R1 numPath==1 keep-all (flip-both)", // description
        1,                                    // nPolCws
        1,                                    // nPolLists (overridden per decode below)
        N_cw,                                  // N_cw
        A_cw,                                  // A_cw
        nCrcBits,                              // nCrcBits
        1,                                    // nCbsInUciSeg
        false,                                // enableAsync
        false,                                // zeroInsertFlag
        0,                                    // exitFlag
        0,                                    // en_CrcStatus
        CUPHY_STATUS_SUCCESS                  // expectedStatus
    };

    // --- Build the transmitted info word u_local = [payload | crc] (natural order).
    std::vector<uint8_t> payload(A_cw);
    for(uint16_t i = 0; i < A_cw; i++) { payload[i] = static_cast<uint8_t>((i * 5u + 1u) & 1u); }
    const std::vector<uint8_t> crc = PolarCrc11(payload);

    constexpr uint16_t nodeN = N_cw / 2;                    // size of the rate-1 node
    std::vector<uint8_t> uLocal(nodeN, 0);
    for(uint16_t i = 0; i < A_cw; i++)     { uLocal[i]         = payload[i]; }
    for(uint16_t i = 0; i < nCrcBits; i++) { uLocal[A_cw + i]  = crc[i];     }

    // Node codeword dR = butterfly(uLocal); the decoder hard-decides this then
    // maps back to uLocal via the same (involutory) butterfly.
    std::vector<uint8_t> dR = uLocal;
    PolarButterflyEncodeInPlace(dR, nodeN);

    // Two least-reliable node positions get weak, SIGN-INVERTED LLRs so the ML
    // decision is wrong at both; only candidate 3 (flip both) yields dR again.
    constexpr uint16_t iA = 3;   // becomes shLrbIdx0 (weakest, |0.4|)
    constexpr uint16_t iB = 9;   // becomes shLrbIdx1 (2nd weakest, |0.6|)
    static_assert(iA < nodeN && iB < nodeN && iA != iB, "distinct in-node indices");

    std::vector<float> nodeLLR(nodeN);
    for(uint16_t i = 0; i < nodeN; i++) {
        const float correctSign = (dR[i] == 0) ? +1.0f : -1.0f; // LLR>0 <=> bit 0
        float mag  = 8.0f;
        float sign = correctSign;
        if(i == iA) { mag = 0.4f; sign = -correctSign; }
        else if(i == iB) { mag = 0.6f; sign = -correctSign; }
        nodeLLR[i] = sign * mag;
    }

    // Channel LLR buffer (length 2*N_cw). Received LLRs live in [N_cw, 2*N_cw).
    // Frozen half -> 0 (collapses the G-combine); info half -> node LLRs.
    std::vector<__half> hLLRs(2u * N_cw, __float2half(0.0f));
    for(uint16_t i = 0; i < nodeN; i++) {
        hLLRs[N_cw + nodeN + i] = __float2half(nodeLLR[i]);
    }
    // Decode hLLRs with the given list size; returns the CRC error flag.
    auto decodeWithListSize = [&](uint8_t nPolLists) -> uint8_t {
        cfg.nPolLists = nPolLists;
        SetupTestConfiguration(cfg);
        // Custom tree types (frozen lower half, info upper half) + matching opLists.
        SetupTreeTypes(cfg, TreePattern::FROZEN_HALF_INFO_HALF);
        EXPECT_EQ(cudaSuccess, cudaMemcpy(cwTreeLLRsAddrs[0], hLLRs.data(),
                                          2u * static_cast<size_t>(N_cw) * sizeof(__half),
                                          cudaMemcpyHostToDevice));
        EXPECT_EQ(CUPHY_STATUS_SUCCESS, RunPolarDecoder(cfg));
        uint8_t crcErr = 0xFF;
        EXPECT_EQ(cudaSuccess, cudaMemcpy(&crcErr, polCrcErrorFlags, sizeof(uint8_t), cudaMemcpyDeviceToHost));
        return crcErr;
    };

    // Premise of the regression: the single-pass SC decode must FAIL CRC (its ML
    // decision is wrong at iA and iB). Assert it rather than assume it -- if a
    // later change lets the SC pass recover the payload on its own, the list
    // decoder is never entered and the keep-all branch below stops being covered
    // while this test still passes.
    ASSERT_NE(0u, decodeWithListSize(1)) << "SC-only decode unexpectedly succeeded; this vector no "
                                            "longer reaches the list decoder, so the keep-all "
                                            "branch is not covered";

    // With list decoding enabled the flip-both candidate must recover `payload`.
    EXPECT_EQ(0u, decodeWithListSize(8)) << "list decoder failed to recover the flip-both candidate "
                                            "(regression: R1_decoder keep-all dropped candidate 3 at numPath==1)";

    const uint32_t outWords = (A_cw + 31u) / 32u;
    std::vector<uint32_t> hEst(outWords, 0u);
    ASSERT_EQ(cudaSuccess, cudaMemcpy(hEst.data(), polCbEstAddrs[0], outWords * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    for(uint16_t i = 0; i < A_cw; i++) {
        EXPECT_EQ(payload[i], GetWordBit(hEst.data(), i)) << "payload bit mismatch at " << i;
    }

    FreeTestData();
}

// Regression: R1_decoder's hard-decision packing at list size 2.
//
// The R1 scan packs VEC decisions per lane into ONE 32-bit word at bit offset
// `iBase & 31`, so a round must not cover more than a word: VEC * TSZ <= 32,
// with TSZ = 32 / LIST_SZ. At LIST_SZ == 2 the tile is 16 lanes wide, so a
// fixed VEC = 4 made a round span 64 bits: lanes 8..15 wrapped in that shift and
// aliased lanes 0..7, and `baseW[base >> 5]` skipped every odd word. Nodes of
// 64+ bits therefore decoded from corrupt hard decisions (shorter ones leave the
// high lanes with nothing valid to contribute, which is why the other list-size-2
// fixture, on the same N_cw, never saw it -- it only checks a status code).
//
// Same tree as the keep-all fixture above (N=128, frozen lower half, upper half
// one stage-6 rate-1 node), so the node is exactly 64 bits = the smallest size
// that triggers the aliasing. Exactly ONE node position gets a weak,
// sign-inverted LLR, so:
//   - the single-pass SC decode is wrong at that position and fails CRC, which
//     is what gets the list decoder entered at all; and
//   - of the four R1 candidates the two cheapest are {no flip, flip weakest},
//     so the correct word survives a list that keeps only 2 -- unlike the
//     flip-both vector above, whose answer is the most expensive candidate.
TEST_F(PolarDecoderTest, R1Decoder_ListSizeTwo_PacksWholeNodeWords) {
    constexpr uint16_t N_cw     = 128;
    constexpr uint8_t  nCrcBits = 11;
    constexpr uint16_t A_cw     = 53;                       // K_cw = 64 = the info half
    constexpr uint16_t K_cw     = static_cast<uint16_t>(A_cw + nCrcBits);
    static_assert(K_cw == N_cw / 2, "info half must carry exactly K_cw bits");
    static_assert(N_cw / 2 >= 64, "node must be >= 64 bits to trigger the aliasing");

    PolarTestConfig cfg = {
        "R1 packing at list size 2",          // description
        1,                                    // nPolCws
        1,                                    // nPolLists (overridden per decode below)
        N_cw,                                  // N_cw
        A_cw,                                  // A_cw
        nCrcBits,                              // nCrcBits
        1,                                    // nCbsInUciSeg
        false,                                // enableAsync
        false,                                // zeroInsertFlag
        0,                                    // exitFlag
        0,                                    // en_CrcStatus
        CUPHY_STATUS_SUCCESS                  // expectedStatus
    };

    std::vector<uint8_t> payload(A_cw);
    for(uint16_t i = 0; i < A_cw; i++) { payload[i] = static_cast<uint8_t>((i * 7u + 3u) & 1u); }
    const std::vector<uint8_t> crc = PolarCrc11(payload);

    constexpr uint16_t nodeN = N_cw / 2;
    std::vector<uint8_t> uLocal(nodeN, 0);
    for(uint16_t i = 0; i < A_cw; i++)     { uLocal[i]         = payload[i]; }
    for(uint16_t i = 0; i < nCrcBits; i++) { uLocal[A_cw + i]  = crc[i];     }

    std::vector<uint8_t> dR = uLocal;
    PolarButterflyEncodeInPlace(dR, nodeN);

    // iA is the weakest position AND the only wrong one -> "flip iA" is the
    // second-cheapest candidate and the CRC-valid one. iB is merely the
    // second-weakest (correct sign) so the (value,index) ordering is unambiguous.
    constexpr uint16_t iA = 40;  // >= 32: its word is the one the old packing dropped
    constexpr uint16_t iB = 5;
    static_assert(iA < nodeN && iB < nodeN && iA != iB, "distinct in-node indices");

    std::vector<float> nodeLLR(nodeN);
    for(uint16_t i = 0; i < nodeN; i++) {
        const float correctSign = (dR[i] == 0) ? +1.0f : -1.0f; // LLR>0 <=> bit 0
        float mag  = 8.0f;
        float sign = correctSign;
        if(i == iA)      { mag = 0.4f; sign = -correctSign; }   // weakest AND wrong
        else if(i == iB) { mag = 0.6f; }                        // weakest-but-one, correct
        nodeLLR[i] = sign * mag;
    }

    std::vector<__half> hLLRs(2u * N_cw, __float2half(0.0f));
    for(uint16_t i = 0; i < nodeN; i++) {
        hLLRs[N_cw + nodeN + i] = __float2half(nodeLLR[i]);
    }

    auto decodeWithListSize = [&](uint8_t nPolLists) -> uint8_t {
        cfg.nPolLists = nPolLists;
        SetupTestConfiguration(cfg);
        SetupTreeTypes(cfg, TreePattern::FROZEN_HALF_INFO_HALF);
        EXPECT_EQ(cudaSuccess, cudaMemcpy(cwTreeLLRsAddrs[0], hLLRs.data(),
                                          2u * static_cast<size_t>(N_cw) * sizeof(__half),
                                          cudaMemcpyHostToDevice));
        EXPECT_EQ(CUPHY_STATUS_SUCCESS, RunPolarDecoder(cfg));
        uint8_t crcErr = 0xFF;
        EXPECT_EQ(cudaSuccess, cudaMemcpy(&crcErr, polCrcErrorFlags, sizeof(uint8_t), cudaMemcpyDeviceToHost));
        return crcErr;
    };

    // Premise: SC alone must fail, otherwise the list decoder is never entered.
    ASSERT_NE(0u, decodeWithListSize(1)) << "SC-only decode unexpectedly succeeded; this vector no "
                                            "longer reaches the list decoder";

    EXPECT_EQ(0u, decodeWithListSize(2)) << "list size 2 failed to recover the payload "
                                            "(regression: R1 scan packed a 64-bit round into one word)";

    const uint32_t outWords = (A_cw + 31u) / 32u;
    std::vector<uint32_t> hEst(outWords, 0u);
    ASSERT_EQ(cudaSuccess, cudaMemcpy(hEst.data(), polCbEstAddrs[0], outWords * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    for(uint16_t i = 0; i < A_cw; i++) {
        EXPECT_EQ(payload[i], GetWordBit(hEst.data(), i)) << "payload bit mismatch at " << i;
    }

    FreeTestData();
}

// Validate that the compCwTreeTypes device kernel emits the same SC and
// fast-SSC operation lists as the shared host
// reference (polar_op_list_host.hpp). The other fixtures feed a host-built
// opList to the decoder and never check the device kernel's own [2N,3N)/[3N,4N)
// output; this closes that gap across a range of (N_cw, K_cw) that exercise the
// REP/SPC/pair fusion classes.
TEST_F(PolarDecoderTest, CompCwTreeTypes_DeviceOpListMatchesHostReference) {
    struct Cfg { uint16_t N_cw; uint16_t A_cw; uint8_t nCrcBits; uint8_t n_cw; };
    const std::vector<Cfg> cfgs = {
        {128, 32, 11, 7},
        {256, 100, 11, 8},
        {512, 58, 6, 9},
        {1024, 200, 11, 10},
    };

    for(const Cfg& c : cfgs) {
        const uint16_t K_cw = static_cast<uint16_t>(c.A_cw + c.nCrcBits);

        PolarTestConfig cfg = {
            "compCwTreeTypes opList vs host ref",
            1, 1, c.N_cw, c.A_cw, c.nCrcBits, 1,
            false, false, 0, 0, CUPHY_STATUS_SUCCESS
        };
        SetupTestConfiguration(cfg);

        cuphyPolarUciSegPrm_t hSegPrm{};
        hSegPrm.nCbs           = 1;
        hSegPrm.childCbIdxs[0] = 0;
        hSegPrm.childCbIdxs[1] = 0;
        hSegPrm.zeroInsertFlag = 0;
        hSegPrm.nCrcBits       = c.nCrcBits;
        hSegPrm.K_cw           = K_cw;
        hSegPrm.N_cw           = c.N_cw;
        hSegPrm.E_seg          = 0;
        hSegPrm.E_cw           = 0;
        hSegPrm.n_cw           = c.n_cw;

        cuphyPolarUciSegPrm_t* dSegPrm = nullptr;
        ASSERT_EQ(cudaSuccess, cudaMalloc(&dSegPrm, sizeof(cuphyPolarUciSegPrm_t)));
        ASSERT_EQ(cudaSuccess, cudaMemcpy(dSegPrm, &hSegPrm, sizeof(cuphyPolarUciSegPrm_t), cudaMemcpyHostToDevice));

        size_t compDynSz = 0, compDynAlign = 0;
        ASSERT_EQ(CUPHY_STATUS_SUCCESS, cuphyCompCwTreeTypesGetDescrInfo(&compDynSz, &compDynAlign));
        (void)compDynAlign;

        void* compDynCpu = nullptr;
        void* compDynGpu = nullptr;
        ASSERT_EQ(cudaSuccess, cudaMallocHost(&compDynCpu, compDynSz));
        ASSERT_EQ(cudaSuccess, cudaMalloc(&compDynGpu, compDynSz));
        void* compDynCpuTreeAddrs = nullptr;
        ASSERT_EQ(cudaSuccess, cudaMallocHost(&compDynCpuTreeAddrs, sizeof(uint8_t*) * 1));

        cuphyCompCwTreeTypesHndl_t compHndl = nullptr;
        ASSERT_EQ(CUPHY_STATUS_SUCCESS, cuphyCreateCompCwTreeTypes(&compHndl));

        cuphyCompCwTreeTypesLaunchCfg_t compLaunchCfg{};
        std::vector<uint8_t*> cwTreeTypesAddrsCpu(1);
        cwTreeTypesAddrsCpu[0] = reinterpret_cast<uint8_t*>(cwPrmsCpu[0].pCwTreeTypes);

        ASSERT_EQ(CUPHY_STATUS_SUCCESS,
                  cuphySetupCompCwTreeTypes(compHndl, /*nPolUciSegs*/ 1, &hSegPrm, dSegPrm,
                                            cwTreeTypesAddrsCpu.data(),
                                            compDynCpu, compDynGpu, compDynCpuTreeAddrs,
                                            /*enableDescrAsync*/ false, &compLaunchCfg, cuStream));
        ASSERT_EQ(cudaSuccess, cudaMemcpyAsync(compDynGpu, compDynCpu, compDynSz, cudaMemcpyHostToDevice, cuStream));
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(cuStream));

        const CUDA_KERNEL_NODE_PARAMS& p = compLaunchCfg.kernelNodeParamsDriver;
        ASSERT_NE(nullptr, p.func);
        ASSERT_EQ(CUDA_SUCCESS, cuLaunchKernel(p.func, p.gridDimX, p.gridDimY, p.gridDimZ,
                                               p.blockDimX, p.blockDimY, p.blockDimZ,
                                               p.sharedMemBytes, static_cast<CUstream>(cuStream),
                                               p.kernelParams, p.extra));
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(cuStream));

        // Read back the full device-produced codeword-tree buffer.
        std::vector<uint8_t> devOut(cuphy::polar::PolarCwTreeLayout::sizeBytes(c.N_cw), 0);
        ASSERT_EQ(cudaSuccess, cudaMemcpy(devOut.data(), cwPrmsCpu[0].pCwTreeTypes,
                                          devOut.size(), cudaMemcpyDeviceToHost));

        // Host reference opLists computed from the device's OWN tree types [0,2N),
        // then byte-compared against the device's emitted [2N,3N)/[3N,4N) regions.
        const std::vector<uint8_t> hostSc  = cuphy::polar::buildPolarListOpList(devOut.data(), c.N_cw);
        const std::vector<uint8_t> hostFss = cuphy::polar::buildPolarFssOpList(devOut.data(), c.N_cw);
        ASSERT_LE(hostSc.size(),  static_cast<size_t>(c.N_cw));
        ASSERT_LE(hostFss.size(), static_cast<size_t>(c.N_cw));

        for(size_t i = 0; i < hostSc.size(); ++i) {
            EXPECT_EQ(hostSc[i], devOut[cuphy::polar::PolarCwTreeLayout::scOpListOffset(c.N_cw) + i])
                << "SC opList mismatch at entry " << i << " for N_cw=" << c.N_cw;
        }
        for(size_t i = 0; i < hostFss.size(); ++i) {
            EXPECT_EQ(hostFss[i], devOut[cuphy::polar::PolarCwTreeLayout::fssOpListOffset(c.N_cw) + i])
                << "fast-SSC operation list mismatch at entry " << i << " for N_cw=" << c.N_cw;
        }

        ASSERT_EQ(CUPHY_STATUS_SUCCESS, cuphyDestroyCompCwTreeTypes(compHndl));
        cudaFree(dSegPrm);
        cudaFreeHost(compDynCpu);
        cudaFree(compDynGpu);
        cudaFreeHost(compDynCpuTreeAddrs);
        FreeTestData();
    }
}

// main()
int main(int argc, char* argv[]) {
    testing::InitGoogleTest(&argc, argv);
    int result = RUN_ALL_TESTS();

    return result;
}