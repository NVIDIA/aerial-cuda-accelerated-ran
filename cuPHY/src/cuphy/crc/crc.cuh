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

#if !defined(CRC_CUH_INCLUDED_)
#define CRC_CUH_INCLUDED_

#include <cstddef>
#include <cstdint>
#include "crc.hpp"
#include "cuphy.h"
#include "cuphy_clmad_util.cuh"
#include "cuphy_internal.h"

#define TABLE 1

namespace crc
{
// A group is one contiguous 16-byte chunk: one uint4 load/store per thread.
constexpr std::size_t BYTES_PER_GRP = sizeof(uint4);
static_assert(BYTES_PER_GRP == alignof(uint4), "CRC group size must match uint4 alignment");

// Eligibility for the direct-input TB kernel's aligned partition.
__host__ __device__ __forceinline__ bool isPdschTbPartitionEligible(
    uint32_t numCbWords,
    uint32_t numTermGrpsPerCb,
    uint32_t numEdgeGrps,
    uint32_t numInteriorGrps,
    uint32_t interiorCapacity,
    const void* output)
{
    return ((numCbWords % 2) == 0) &&
           (numTermGrpsPerCb > 0) &&
           (numEdgeGrps == 2) &&
           (numInteriorGrps <= interiorCapacity) &&
           ((reinterpret_cast<uintptr_t>(output) & (BYTES_PER_GRP - 1)) == 0);
}

/// swap endianess
template <int bitsize>
static __device__ inline uint32_t swap(uint32_t val)
{
    int size = bitsize >> 3;
    switch(size)
    {
    case 4:
	  return __byte_perm(val, 0, 0x0123);
    case 3:
        return ((val & 0xFF) << 16) + (val & 0xFF00) + ((val & 0xFF0000) >> 16);
    case 2:
        return ((val & 0xFF) << 8) + ((val & 0xFF00) >> 8);
    default:
        return val;
    }
}

const int LUT_SIZE = 256;
// CRC polynomial type uintCRC_t has to be an unsigned int type and
// uintCRCBitLength at most the bit size of the unsigned int type stride is in
// bytes

// CRC polynomial type uintCRC_t has to be an unsigned int type and
// uintCRCBitLength at most the bit size of the unsigned int type stride is in
// bytes

#define FULL_MASK UINT32_MAX

// XOR warp level reduction
template <typename uintCRC_t>
__inline__ __device__ uintCRC_t warpReduceSum(uintCRC_t val)
{
    for(int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
        val ^= __shfl_down_sync(FULL_MASK, val, offset, WARP_SIZE);
    return val;
}

// Shared memory XOR reduction
template <typename uintCRC_t>
__device__ inline uintCRC_t xorReductionWarpShared(uintCRC_t  input,
                                                   uintCRC_t* shared)
{
    int lane = threadIdx.x % WARP_SIZE;
    int wid  = threadIdx.x / WARP_SIZE;

    input =
        warpReduceSum<uintCRC_t>(input); // Each warp performs partial reduction

    if(lane == 0) shared[wid] = input; // Write reduced value to shared memory

    __syncthreads(); // Wait for all partial reductions

    // read from shared memory only if that warp existed
    input = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0;

    if(wid == 0)
        input = warpReduceSum<uintCRC_t>(input); // Final reduce within first warp

    return input;
}

template <typename T, uint32_t size>
__device__ T mulModPoly(T a, T b, T poly)
{
    T prod;
#pragma unroll
    for(int i = 0; i < size; i++)
    {
        prod ^= (b & 1) ? a : 0;
        a = (a << 1) ^ ((a & (1 << (size - 1))) ? poly : 0);
        b >>= 1;
    }
    return prod;
}

#if CUPHY_CLMAD_AVAILABLE

// Deferred-reduction design (downlink CRC)
//
// xDegreeAtPosition comes from a table built at host build time
// (gen_crc_LUTs.cpp, etc.), indexed one entry per 32-bit word position in
// the block: position = 0..39942 for CRC24A, 0..263 for CRC24B, 0..119 for
// CRC16. Each entry is x^k mod G, already reduced below 2^T, where T is
// 16 or 24.
//
// This function is shared by all three downlink CRC variants (CRC16,
// CRC24A, CRC24B); different callers pass different-width table values --
// up to 16 bits for CRC16, up to 24 for CRC24A/24B. We compute one word's
// raw contribution as a carry-less (GF(2)) product: input word a (up to 32
// bits) times xDegreeAtPosition. A carry-less product's width is the sum of
// its operands' widths. In the 24-bit case, the carry-less product needs to
// hold 32+24 bits, which is within uint64.
//
// The product is deliberately left unreduced. Polynomial reduction mod G is
// linear over XOR, and XOR never grows bit width, so we can XOR-accumulate
// every word's raw product across the block. The running sum stays within
// 64 bits no matter how many words and reduce only once in the end.

[[nodiscard]] CUDA_INLINE uint64_t rawWordProduct(
    uint32_t a,
    uint32_t xDegreeAtPosition)
{
    const uint32_t a_rev = __byte_perm(a, 0, 0x0123);
    return cuphy_clmad::clmul_lo(static_cast<uint64_t>(a_rev),
                                 static_cast<uint64_t>(xDegreeAtPosition));
}

// Q (Barrett-reduction "quotient" magic constant)
// GSTAR (G*: generator polynomial for Barrett-reduction)
// Reduce one carry-less product mod G: keep its low T bits, reduce the rest, XOR them back
// together. W is the width opt_reduction sees in the high part: 32 when the product came from a
// 32-bit input word, T when it came from an already-reduced T-bit CRC.
template <uint32_t W, uint32_t T, uint64_t QPLUS, uint32_t GSTAR>
[[nodiscard]] CUDA_INLINE uint32_t reduceCrcProduct(uint64_t rawProduct)
{
    constexpr uint32_t lsbMask = (1u << T) - 1u;
    cuphy_clmad::u64_u32x2 product;
    product.u64 = rawProduct;

    const uint32_t low  = product.u32[0] & lsbMask;
    const uint32_t high = __funnelshift_rc(product.u32[0], product.u32[1], T);

    return cuphy_clmad::opt_reduction<W, T, QPLUS, GSTAR>(high) ^ low;
}

[[nodiscard]] CUDA_INLINE uint32_t reduceCRC24AProduct(uint64_t rawProduct)
{
    return reduceCrcProduct<32,
        LARGE_L_BITS, cuphy_clmad::qplusCRC_24_A, cuphy_clmad::gcrc24aastrX>(rawProduct);
}

[[nodiscard]] CUDA_INLINE uint32_t reduceCRC24BProduct(uint64_t rawProduct)
{
    return reduceCrcProduct<32,
        LARGE_L_BITS, cuphy_clmad::qplusCRC_24_B, cuphy_clmad::gcrc24bastrX>(rawProduct);
}

[[nodiscard]] CUDA_INLINE uint32_t reduceCRC16Product(uint64_t rawProduct)
{
    return reduceCrcProduct<32,
        SMALL_L_BITS, cuphy_clmad::qplusCRC_16, cuphy_clmad::gcrc16astrX>(rawProduct);
}

// Block-wide XOR-reduction of every thread's raw 64-bit product.
// 2 steps via __reduce_xor_sync (warp-wide XOR, broadcast to every lane in the warp):
//   - Each warp reduces its own 32-bit high and low halves independently,
//     then lane 0 writes that warp's (low, high) pair to shared memory.
//   - After a barrier, one warp reduces the per-warp partials from shared
//     memory, then does a final redux-xor of the 32-bit low and high. Only
//     thread 0 returns the result; every other thread returns 0.
// (The caller will use the result for one polynomial reduction.)
[[nodiscard]] CUDA_INLINE uint64_t xorReductionRawProducts(
    uint64_t  input,
    uint32_t* shared)
{
    cuphy_clmad::u64_u32x2 product;
    product.u64 = input;

    const uint32_t low  = __reduce_xor_sync(FULL_MASK, product.u32[0]);
    const uint32_t high = __reduce_xor_sync(FULL_MASK, product.u32[1]);
    const uint32_t lane = threadIdx.x % WARP_SIZE;
    const uint32_t warpId  = threadIdx.x / WARP_SIZE;

    if(lane == 0) {
        shared[2 * warpId + 0] = low;
        shared[2 * warpId + 1] = high;
    }
    __syncthreads();

    cuphy_clmad::u64_u32x2 blockProduct;
    blockProduct.u64 = 0;
    if(warpId == 0) {
        const uint32_t numWarps = blockDim.x / WARP_SIZE;
        const uint32_t warpLow  = (lane < numWarps) ? shared[2 * lane + 0] : 0;
        const uint32_t warpHigh = (lane < numWarps) ? shared[2 * lane + 1] : 0;
        blockProduct.u32[0] = __reduce_xor_sync(FULL_MASK, warpLow);
        blockProduct.u32[1] = __reduce_xor_sync(FULL_MASK, warpHigh);
    }
    return (threadIdx.x == 0) ? blockProduct.u64 : 0;
}

template <uint32_t T, uint64_t QPLUSCRC, uint32_t QPLUSX, uint32_t GSTAR>
__device__ __forceinline__ uint32_t mulModCRCPoly_CRC_CLMAD(uint32_t a, uint32_t b)
{
    const uint32_t aR  = __byte_perm(a, 0, 0x0123);
    const uint32_t crc = cuphy_clmad::opt_reduction<32, T, QPLUSCRC, GSTAR>(aR);
    const uint64_t abX = cuphy_clmad::clmul_lo(static_cast<uint64_t>(crc), static_cast<uint64_t>(b));

    return reduceCrcProduct<T, T, QPLUSX, GSTAR>(abX);
}

__device__ __forceinline__ uint32_t mulModCRCPoly_CRC16_CLMAD(uint32_t a, uint32_t b)
{
    return mulModCRCPoly_CRC_CLMAD<16,
                                   cuphy_clmad::qplusCRC_16,
                                   cuphy_clmad::qplusX_16,
                                   cuphy_clmad::gcrc16astrX>(a, b);
}

__device__ __forceinline__ uint32_t mulModCRCPoly_CRC24_POLYA_CLMAD(uint32_t a, uint32_t b)
{
    return mulModCRCPoly_CRC_CLMAD<24,
                                   cuphy_clmad::qplusCRC_24_A,
                                   cuphy_clmad::qplusX_24_A,
                                   cuphy_clmad::gcrc24aastrX>(a, b);
}

__device__ __forceinline__ uint32_t mulModCRCPoly_CRC24_POLYB_CLMAD(uint32_t a, uint32_t b)
{
    return mulModCRCPoly_CRC_CLMAD<24,
                                   cuphy_clmad::qplusCRC_24_B,
                                   cuphy_clmad::qplusX_24_B,
                                   cuphy_clmad::gcrc24bastrX>(a, b);
}
#endif

template <typename T, uint32_t size>
__device__ uint32_t mulModCRCPolyLUT(uint32_t a,
                                     T        b,
                                     uint32_t LUT[4][256],
                                     T        poly)
{
    T prod = 0;
    T crc  = LUT[3][static_cast<uint8_t>(a)] ^ LUT[2][static_cast<uint8_t>(a >> 8)] ^ LUT[1][static_cast<uint8_t>(a >> 16)] ^ LUT[0][static_cast<uint8_t>(a >> 24)];

/*	uint32_t shift = 1;
	for(int i = 0; i < 32; i++)
	{
	         if(pow & 1)
                 shift = mulModPoly<T, size>(shift, b, poly);
		 shift = mulModPoly<T, size>(shift, shift, poly);
		 pow >>= 1;
}
*/
#pragma unroll
    for(int i = 0; i < size; i++)
    {
        prod ^= (crc & 1) ? b : 0;
        b = (b << 1) ^ (b & (1 << (size - 1)) ? poly : 0);
        crc >>= 1;
    }
    return prod;
}

// Big-endian 32-bit Modular GF2 polynomial multiplication by monomials
// using coalesced precomputed x^{32i}, x^{32i +8}, x^{32i + 16}, x^{32i + 24}
// values
template <typename uintCRC_t, int uintCRCBitLength>
CUDA_BOTH uintCRC_t mulModCRCPoly32_1Coalesced(const uint32_t   a,
                                               const uintCRC_t* table,
                                               uint32_t         tableCoalescedOffset,
                                               uintCRC_t        poly)
{
    uintCRC_t    prod    = 0;
    uintCRC_t    msbMask = (1 << (uintCRCBitLength - 1));
    unsigned int offset  = 0;
    // need to take care of little-endiannes within a byte
    uint32_t step = BITS_PROCESSED_PER_LUT_ENTRY > 8 ? BITS_PROCESSED_PER_LUT_ENTRY : 8;
    for(int bitsProcessed = sizeof(uint32_t) * 8 - step; bitsProcessed >= 0; bitsProcessed -= step)
    {
        // take care of byte level little-endiannes for BIT windows smaller than 8-bits
        for(int bStep = bitsProcessed; bStep < bitsProcessed + 8; bStep += BITS_PROCESSED_PER_LUT_ENTRY)
        {
            uint8_t inputByte = a >> (bStep);
            for(unsigned bit = 0; bit < BITS_PROCESSED_PER_LUT_ENTRY; bit++)
            {
                uintCRC_t pred  = ((inputByte >> bit) & 1);
                uintCRC_t pprod = table[(offset)] * pred;
                for(unsigned shift = 0; shift < bit; shift++)
                {
                    uintCRC_t pred = (pprod & msbMask) != 0;
                    pprod <<= 1;
                    pprod ^= (poly * pred);
                }
                prod ^= pprod;
            }
            offset += tableCoalescedOffset;
        }
    }
    return prod;
}

// Little-endian 32-bit Modular GF2 polynomial multiplication
template <typename uintCRC_t, int uintCRCBitLength>
CUDA_BOTH uintCRC_t mulModCRCPoly32LR(const uint32_t  a,
                                      const uintCRC_t b,
                                      uintCRC_t       poly,
                                      int             msb = 3)
{
    uintCRC_t prod        = 0;
    uintCRC_t msbMask     = (1 << (uintCRCBitLength));
    uintCRC_t allOnesMask = -1;
    allOnesMask >>= (sizeof(uintCRC_t) * 8 - uintCRCBitLength - 1);
    for(int byte = 0; byte < msb; byte++)
    {
        uint8_t inputByte = a >> (8 * (byte));
        for(int bit = 0; bit < 8; bit++)
        {
            uintCRC_t pred  = ((inputByte >> bit) & 1) == 0;
            uintCRC_t pprod = (b & (pred + allOnesMask));
            int       s     = (byte)*8;
            for(int shift = 0; shift < s + bit; shift++)
            {
                pprod <<= 1;
                uintCRC_t pred = (pprod & msbMask) == 0;
                pprod ^= (poly & (pred + allOnesMask));
            }
            prod ^= pprod;
        }
    }
    return prod;
}

// Little-endian 32-bit Modular GF2 polynomial multiplication by monomials using
// coalesced precomputed x^{32i}, x^{32i + 8}, x^{32i + 16}, x^{32i + 24} values
template <typename uintCRC_t, int uintCRCBitLength>
CUDA_BOTH uintCRC_t mulModCRCPoly32_1LR(const uint32_t   a,
                                        const uintCRC_t* table,
                                        uintCRC_t        poly,
                                        int              msB = 3)
{
    uintCRC_t prod        = 0;
    uintCRC_t msbMask     = (1 << (uintCRCBitLength - 1));
    uintCRC_t allOnesMask = -1;
    allOnesMask >>= (sizeof(uintCRC_t) * 8 - uintCRCBitLength - 1);
    int byte = 0;
    for(int bitsProcessed = 0; bitsProcessed < msB * 8; bitsProcessed += BITS_PROCESSED_PER_LUT_ENTRY)
    {
        uint8_t inputByte = a >> (bitsProcessed);
        for(int bit = 0; bit < BITS_PROCESSED_PER_LUT_ENTRY; bit++)
        {
            uintCRC_t pred  = ((inputByte >> bit) & 1);
            uintCRC_t pprod = table[(byte)] * pred;
            for(int shift = 0; shift < bit; shift++)
            {
                uintCRC_t pred = (pprod & msbMask) != 0;
                pprod <<= 1;
                pprod ^= (poly * pred);
            }
            prod ^= pprod;
        }
        byte++;
        // printf("prod:%x \n", prod);
    }
    return prod;
}

// Big-endian 32-bit Modular GF2 polynomial multiplication by monomials
// using contiguous precomputed x^{32i}, x^{33i}, x^{34i}, x^{35i} values
template <typename uintCRC_t, int uintCRCBitLength>
__device__ uintCRC_t mulModCRCPoly32_1(const uint32_t   a,
                                       const uintCRC_t* table,
                                       uintCRC_t        poly,
                                       int              msB = 3)
{
    uintCRC_t prod        = 0;
    uintCRC_t msbMask     = (1 << (uintCRCBitLength - 1));
    uintCRC_t allOnesMask = -1;
    allOnesMask >>= (sizeof(uintCRC_t) * 8 - uintCRCBitLength - 1);

    for(int byte = msB; byte >= 0; byte--)
    {
        uint8_t inputByte = a >> (8 * byte);
        for(int bit = 0; bit < 8; bit++)
        {
            uintCRC_t pred  = ((inputByte >> bit) & 1) == 0;
            uintCRC_t pprod = (table[(3 - byte)] & (pred + allOnesMask));
            for(int shift = 0; shift < bit; shift++)
            {
                uintCRC_t pred = (pprod & msbMask) == 0;
                pprod <<= 1;
                pprod ^= (poly & (pred + allOnesMask));
            }
            prod ^= pprod;
        }
    }
    return prod;
}
} // namespace crc
#endif
