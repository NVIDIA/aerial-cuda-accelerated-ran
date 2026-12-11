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

#include <cuda_runtime.h>
#include <stdio.h>
#include <vector>
#include "G_CRC_16_P_LUT.h"
#include "G_CRC_24_A_P_LUT.h"
#include "G_CRC_24_B_P_LUT.h"
#include "crc.cuh"
#include "crc.hpp"
#include "cuphy.h"
#include "alignment_check.hpp"
#include "cuphy.hpp"
#include "cuphy_internal.h"
#include "CRC_256_LUTS.h"
#include "crc_decode.hpp"
#include "crc_encode.hpp"
#define _WITH_LARGE_RADIX_TABLE_ 0

#include <cooperative_groups.h>

#if((__CUDACC_VER_MAJOR__ >= 12) || (__CUDACC_VER_MAJOR__ == 11 && (__CUDACC_VER_MINOR__ >= 1)))
#include <cooperative_groups/memcpy_async.h>
#endif

#define BIT_FLIP 1

namespace cg = cooperative_groups;

using namespace cuphy_i;

namespace crc
{
// 5G spec 24-bit polynomial a (Transport Block) and b (Code Block)
__constant__ uint32_t POLY_A[1]  = {G_CRC_24_A};
__constant__ uint32_t POLY_B[1]  = {G_CRC_24_B};
__constant__ uint32_t POLY_16[1] = {G_CRC_16};
__device__ uint32_t   NTBS[1];

static_assert(G_CRC_24_A_X24_P_LUT_SIZE ==
                  G_CRC_24_A_X24_SHIFT8_P_LUT_SIZE &&
              G_CRC_24_A_X24_P_LUT_SIZE ==
                  G_CRC_24_A_X24_SHIFT16_P_LUT_SIZE &&
              G_CRC_24_A_X24_P_LUT_SIZE ==
                  G_CRC_24_A_X24_SHIFT24_P_LUT_SIZE,
              "CRC24A shifted position tables must have equal extents");
#if CUPHY_CLMAD_BUILD_ENABLED
static __device__ __constant__ uint32_t const*
    CRC24A_SHIFTED_POSITION_TABLES_DOWNLINK[4] = {
        G_CRC_24_A_X24_P_LUT,
        G_CRC_24_A_X24_SHIFT8_P_LUT,
        G_CRC_24_A_X24_SHIFT16_P_LUT,
        G_CRC_24_A_X24_SHIFT24_P_LUT};
#endif


// The loaders below read the DirectInput/BitRevInput buffers. For the format definitions and the
// buffer-layout diagram, see crcEncodeDescr in crc_encode.hpp.

// Load one native byte-order word directly from a byte-aligned TB.
// The boundary/misaligned path stays byte-exact and never reads outside the TB.
CUDA_INLINE uint32_t loadDirectInputRawWord(const uint8_t* tbAddr,
                                            uint32_t       byteOffset,
                                            uint32_t       numTbBytes)
{
    const uint8_t* address = tbAddr + byteOffset;
    const uint32_t addressMisalignment =
        static_cast<uint32_t>(reinterpret_cast<uintptr_t>(address) & (alignof(uint32_t) - 1));

    if((byteOffset + sizeof(uint32_t) <= numTbBytes) && (addressMisalignment == 0)) {
        return *reinterpret_cast<const uint32_t*>(address);
    }

    // For an interior misaligned word, combine 2 aligned loads. Adjacent
    // threads share those cache lines, avoiding 4 byte transactions and
    // 4 independent bit reversals per word.
    const bool insideTb = (byteOffset >= addressMisalignment) &&
                          (byteOffset + (2 * sizeof(uint32_t) - addressMisalignment) <= numTbBytes);
    if(insideTb) {
        const uint32_t* aligned = reinterpret_cast<const uint32_t*>(address - addressMisalignment);
        const uint32_t lo = aligned[0];
        const uint32_t hi = aligned[1];

        //    addressMisalignment | selector | source bytes selected
        //   ---------------------|----------|-----------------------
        //   0                    | 0x3210   | lo[0,1,2,3]
        //   ---------------------|----------|-----------------------
        //   1                    | 0x4321   | lo[1,2,3], hi[0]
        //   ---------------------|----------|-----------------------
        //   2                    | 0x5432   | lo[2,3], hi[0,1]
        //   ---------------------|----------|-----------------------
        //   3                    | 0x6543   | lo[3], hi[0,1,2]
        const uint32_t raw = __byte_perm(lo,
                                         hi,
                                         static_cast<uint32_t>(0x3210 + addressMisalignment * 0x1111));
        return raw;
    }

    uint32_t raw = 0;
#pragma unroll
    for(uint32_t byte = 0; byte < sizeof(uint32_t); ++byte) {
        if(byteOffset + byte < numTbBytes) {
            raw |= static_cast<uint32_t>(tbAddr[byteOffset + byte]) << (byte * 8);
        }
    }
    return raw;
}

// One output word per adjacent input pair: (w0,w1), (w1,w2), (w2,w3), (w3,w4).
CUDA_INLINE uint4 funnelQuad(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4,
                             uint32_t bitOffset)
{
    return make_uint4(__funnelshift_r(w0, w1, bitOffset), __funnelshift_r(w1, w2, bitOffset),
                      __funnelshift_r(w2, w3, bitOffset), __funnelshift_r(w3, w4, bitOffset));
}

// Extracts a 16-byte window starting byteOffset bytes into the 32-byte region [lo, hi], treated as
// one contiguous 8-word stream. Each output word is a funnel-shift of two adjacent stream words.
// Example:
//   lo = bytes [0..15] of the aligned 32-byte region, hi = bytes [16..31].
//   Assume byteOffset = 1; then the desired window is bytes [1..16].
//
//   out.x needs bytes [1,2,3,4]     -- all inside lo   (lo.x=[0-3], lo.y=[4-7])
//   out.y needs bytes [5,6,7,8]     -- all inside lo   (lo.y=[4-7], lo.z=[8-11])
//   out.z needs bytes [9,10,11,12]  -- all inside lo   (lo.z=[8-11], lo.w=[12-15])
//   out.w needs bytes [13,14,15,16] -- bytes 13,14,15 from lo.w; byte 16 from hi.x
//
//   __funnelshift_r(w0, w1, bitOffset) drops w0's low bitOffset bits, shifts the rest down, and
//   fills the vacated top bits from w1's low bits.
// The switch below keeps all 8 words in registers; indexing an array with the runtime
// byteOffset would put them in local memory.
CUDA_INLINE uint4 realignUint4Pair(uint4 lo,
                                   uint4 hi,
                                   uint32_t byteOffset)
{
    const uint32_t bitOffset = (byteOffset & 3u) * 8;
    switch(byteOffset >> 2)
    {
    case 0:  return funnelQuad(lo.x, lo.y, lo.z, lo.w, hi.x, bitOffset);
    case 1:  return funnelQuad(lo.y, lo.z, lo.w, hi.x, hi.y, bitOffset);
    case 2:  return funnelQuad(lo.z, lo.w, hi.x, hi.y, hi.z, bitOffset);
    default: return funnelQuad(lo.w, hi.x, hi.y, hi.z, hi.w, bitOffset);
    }
}

// Use 128-bit load for a faster load.
//   - If the starting address is 16-byte aligned: one direct LDG.128.
//   - If not: round down to the nearest 16-byte boundary and issue two
//     adjacent LDG.128s, low and high.
//     Shift and splice low/high to extract the exact window.
//
// Safe read:
// (1) Read is bounds-checked against the full TB allocation (tbBegin/tbEnd)
//     before either load executes. 
// (2) Near the beginning or end of the TB, the function returns false
//     and the caller falls back to a byte-safe partial read.
//
// Returns true with raw holding the 16 bytes at tbAddr + byteOffset; 
// Returns false with raw left unwritten.
CUDA_INLINE bool loadDirectInputRawGroupWide(
    const uint8_t* __restrict__ tbAddr,
    uint32_t                    byteOffset,
    uint32_t                    numTbBytes,
    uint4&                      raw)
{
    if(byteOffset + BYTES_PER_GRP > numTbBytes) {
        return false;
    }
    const uintptr_t sourceValue = reinterpret_cast<uintptr_t>(tbAddr + byteOffset);
    if((sourceValue & (alignof(uint4) - 1)) == 0) {
        raw = *reinterpret_cast<const uint4*>(sourceValue);
        return true;
    }
    const uintptr_t alignedValue = sourceValue & ~(static_cast<uintptr_t>(alignof(uint4)) - 1);
    const uintptr_t tbBegin = reinterpret_cast<uintptr_t>(tbAddr);
    const uintptr_t tbEnd = tbBegin + numTbBytes;
    if((alignedValue < tbBegin) || (alignedValue + 2 * sizeof(uint4) > tbEnd)) {
        return false;
    }
    const uint4 low = *reinterpret_cast<const uint4*>(alignedValue);
    const uint4 high = *reinterpret_cast<const uint4*>(alignedValue + sizeof(uint4));
    raw = realignUint4Pair(low, high, static_cast<uint32_t>(sourceValue - alignedValue));
    return true;
}

// Loads 16 bytes from addr via a 128-bit load (LDG.128) for high throughput.
// If addr is 16-byte aligned, one direct load. If not, issues one load at the
// next lower aligned address and one at the next higher aligned address, then
// composes the desired 16-byte word from those two. The caller must ensure
// both loads stay in-bounds.
CUDA_INLINE uint4 loadDirectInputRawInteriorGroup(
    const uint8_t* __restrict__ address)
{
    const uintptr_t sourceValue = reinterpret_cast<uintptr_t>(address);
    if((sourceValue & (alignof(uint4) - 1)) == 0) {
        return *reinterpret_cast<const uint4*>(sourceValue);
    }
    const uintptr_t alignedValue = sourceValue & ~(static_cast<uintptr_t>(alignof(uint4)) - 1);
    const uint4 low = *reinterpret_cast<const uint4*>(alignedValue);
    const uint4 high = *reinterpret_cast<const uint4*>(alignedValue + sizeof(uint4));
    return realignUint4Pair(low, high, static_cast<uint32_t>(sourceValue - alignedValue));
}

// DirectInput word -> BitRevInput word: reverse the byte order, then reverse all 32 bits,
// which leaves each byte's bits reversed in its original byte position.
CUDA_INLINE uint32_t bitRevInputWord(uint32_t word)
{
    return __brev(__byte_perm(word, 0, 0x0123));
}

CUDA_INLINE uint4 prepareRawGroup(uint4 raw)
{
    return make_uint4(
        bitRevInputWord(raw.x),
        bitRevInputWord(raw.y),
        bitRevInputWord(raw.z),
        bitRevInputWord(raw.w));
}

#if CUPHY_CLMAD_AVAILABLE

// Fold 4 complete source words that are before the final word of the TB.
CUDA_INLINE uint64_t rawCRC24AInteriorGroup4Product(
    uint4    raw,
    uint32_t sourceByteOffset,
    uint32_t numTbShiftBytes,
    uint32_t numTbWords)
{
    const uint32_t b = numTbShiftBytes + sourceByteOffset;
    const uint32_t wordIdx = b / sizeof(uint32_t);
    const uint32_t bitShift = (b & (sizeof(uint32_t) - 1)) * 8;
    const uint32_t* positionTable = CRC24A_SHIFTED_POSITION_TABLES_DOWNLINK[bitShift >> 3];
    const int positionIndex = G_CRC_24_A_X24_P_LUT_SIZE - numTbWords + wordIdx + 1;
    return rawWordProduct(raw.x, positionTable[positionIndex + 0]) ^
           rawWordProduct(raw.y, positionTable[positionIndex + 1]) ^
           rawWordProduct(raw.z, positionTable[positionIndex + 2]) ^
           rawWordProduct(raw.w, positionTable[positionIndex + 3]);
}
#endif

// Loads "numValidBytes" of bytes, starting at byteOffset. 
// Supports both partial and full words.
// This function does not check bounds; the caller ensures the read is safe.
CUDA_INLINE uint32_t loadDirectInputRawPartialWord(
    const uint8_t* __restrict__ tbAddr,
    uint32_t                    byteOffset,
    uint32_t                    numTbBytes,
    uint32_t                    numValidBytes) // In {1,2,3,4}
{
    if(numValidBytes == sizeof(uint32_t)) {
        return loadDirectInputRawWord(tbAddr, byteOffset, numTbBytes);
    }
    const uint8_t* p = tbAddr + byteOffset;
    uint32_t value = 0;
    if((numValidBytes >= sizeof(uint16_t)) &&
       ((reinterpret_cast<uintptr_t>(p) & (alignof(uint16_t) - 1)) == 0)) {
        value = *reinterpret_cast<const uint16_t*>(p);
        if(numValidBytes == 3) {
            value |= static_cast<uint32_t>(p[2]) << 16;
        }
    } else {
        value = p[0];
        if(numValidBytes > 1) {
            value |= static_cast<uint32_t>(p[1]) << 8;
        }
        if(numValidBytes > 2) {
            value |= static_cast<uint32_t>(p[2]) << 16;
        }
    }
    return value;
}

// Load one BitRevInput word
CUDA_INLINE uint32_t loadBitRevInputWord(const uint8_t* tbAddr,
                                         uint32_t       byteOffset,
                                         uint32_t       numTbBytes)
{
    const uint32_t raw = loadDirectInputRawWord(tbAddr, byteOffset, numTbBytes);
    return bitRevInputWord(raw);
}

constexpr uint32_t WORDS_PER_GRP = PDSCH_TB_WORDS_PER_THREAD;

/**
 * @brief Return the words before a CB's first 4-word group on the aligned TB path.
 * @pre numCbWords is even and the TB output base is 16-byte aligned.
 * Remainders 1 and 3 use the fallback path and never call this helper.
 *
 * The fragment precedes the 4-word groups in odd CBs and follows them in even CBs,
 * keeping every uint4 store 16-byte aligned:
 *   even CB: [uint4]...[uint4][frag]   lead-in = 0
 *   odd CB:  [frag][uint4]...[uint4]   lead-in = cbFragmentWords
 * The fragment is absent when cbFragmentWords is 0; when it is 2, uint2 stores
 * write the fragment on 8-byte boundaries.
 *
 * @param[in] cbId             CB index within the TB, starting at 0.
 * @param[in] cbFragmentWords  numCbWords % WORDS_PER_GRP; only 0 or 2 supported.
 * @return 0 for even CBs, cbFragmentWords for odd CBs.
 */
CUDA_INLINE uint32_t cbLeadInWords(uint32_t cbId, uint32_t cbFragmentWords)
{
    return (cbId & 1u) * cbFragmentWords;
}

// Loads a 16-Byte group, and if at boundary, read it word-by-word.
// Duplicate this func at edge-group call site, we can save 3 registers on sm120 but not on sm90.
// However it does not affect SM occupancy of this kernel, which is currently thread-bound.
CUDA_INLINE uint4 loadDirectInputRawGroupWithBoundaryCheck(const uint8_t* __restrict__ tbAddr,
                                                           uint32_t                    byteOffset,
                                                           uint32_t                    cbByteOffset,
                                                           uint32_t                    numCbDataBytes,
                                                           uint32_t                    numTbBytes)
{
    // Fast path: one wide 16B load, available only when the whole group is within CB's data.
    uint4          raw              = make_uint4(0, 0, 0, 0);
    const uint32_t cbBytesRemaining = (cbByteOffset < numCbDataBytes) ? (numCbDataBytes - cbByteOffset) : 0;
    if((cbBytesRemaining >= BYTES_PER_GRP) && loadDirectInputRawGroupWide(tbAddr, byteOffset, numTbBytes, raw)) {
        return raw;
    }

    // Slow path: fill word by word, byte-granular at the tail, zeroing what is not available.
    const uint32_t tbBytesRemaining = (byteOffset < numTbBytes) ? (numTbBytes - byteOffset) : 0;
    uint32_t       bytesToLoad      = (cbBytesRemaining < tbBytesRemaining) ? cbBytesRemaining : tbBytesRemaining;
    bytesToLoad                     = (bytesToLoad < BYTES_PER_GRP) ? bytesToLoad : BYTES_PER_GRP;

    uint32_t words[WORDS_PER_GRP] = {0, 0, 0, 0};
#pragma unroll
    for(uint32_t word = 0; word < WORDS_PER_GRP; ++word) {
        const uint32_t consumed = word * sizeof(uint32_t);
        if(bytesToLoad <= consumed) {
            break;
        }
        const uint32_t remaining = bytesToLoad - consumed;
        const uint32_t valid     = (remaining < sizeof(uint32_t)) ? remaining : sizeof(uint32_t);
        words[word] = loadDirectInputRawPartialWord(tbAddr, byteOffset + consumed, numTbBytes, valid);
    }
    return make_uint4(words[0], words[1], words[2], words[3]);
}

// Load "cbWordId" of 32-bit words from a CB (located by tbAddr and cbId).
// Input to this function is BitRevInput type; CBs are contiguously stored.
// Notes:
//   (1) If the caller asks for a word index beyond the CB's actual data
//       length, the function returns 0.
//   (2) The underlying load can read up to 4 bytes, which may spill into the
//       next CB, where a mask is used to ensure a safe read.
CUDA_INLINE uint32_t loadBitRevSegmentWord(
    const uint8_t* __restrict__ tbAddr,
    uint32_t                    numTbBytes,
    uint32_t                    cbId,
    uint32_t                    cbWordId,
    uint32_t                    numCbDataBytes)
{
    const uint32_t cbByteOffset = cbWordId * sizeof(uint32_t);
    if(cbByteOffset >= numCbDataBytes) {
        return 0;
    }
    uint32_t value = loadBitRevInputWord(tbAddr, cbId * numCbDataBytes + cbByteOffset, numTbBytes);
    const uint32_t remaining = numCbDataBytes - cbByteOffset;
    if(remaining < sizeof(uint32_t)) {
        value &= (1u << (remaining * 8)) - 1u;
    }
    return value;
}

#if CUPHY_CLMAD_AVAILABLE

CUDA_INLINE uint64_t preparedSegmentWordCRC24AProduct(
    uint32_t preparedWord,
    uint32_t sourceByteOffset,
    uint32_t numValidBytes,
    uint32_t numTbShiftBytes,
    uint32_t numTbWords)
{
    if(numValidBytes == 0) {
        return 0;
    }
    uint32_t rawWord = swap<32>(__brev(preparedWord));
    if(numValidBytes < sizeof(uint32_t)) {
        rawWord &= (1u << (numValidBytes * 8)) - 1u;
    }

    const uint32_t streamByte = numTbShiftBytes + sourceByteOffset;
    const uint32_t wordIdx = streamByte / sizeof(uint32_t);
    const uint32_t bitShift = (streamByte & (sizeof(uint32_t) - 1)) * 8;

    if((numValidBytes == sizeof(uint32_t)) && (wordIdx + 1 < numTbWords)) {
        const int offset = G_CRC_24_A_P_LUT_SIZE - numTbWords + wordIdx;
        const uint32_t xkModG = CRC24A_SHIFTED_POSITION_TABLES_DOWNLINK[bitShift >> 3][offset + 1];
        return rawWordProduct(rawWord, xkModG);
    }

    const uint32_t low = rawWord << bitShift;
    const uint32_t high = (bitShift == 0) ? 0 : (rawWord >> (32 - bitShift));
    uint64_t product = 0;

    if(low != 0) {
        uint32_t inVal = low;
        uint32_t xkModG;
        if(wordIdx == numTbWords - 1) {
            inVal <<= LARGE_L_BITS;
            xkModG = cuphy_clmad::gcrc24aastrX;
        } else {        
            const int offset = G_CRC_24_A_P_LUT_SIZE - numTbWords + wordIdx;
            xkModG = G_CRC_24_A_X24_P_LUT[offset + 1];
        }
        product ^= rawWordProduct(inVal, xkModG);
    }
    if((high != 0) && (wordIdx + 1 < numTbWords)) {
        uint32_t inVal = high;
        uint32_t xkModG;
        if(wordIdx + 1 == numTbWords - 1) {
            inVal <<= LARGE_L_BITS;
            xkModG = cuphy_clmad::gcrc24aastrX;
        } else {
            const int offset = G_CRC_24_A_P_LUT_SIZE - numTbWords + wordIdx + 1;
            xkModG = G_CRC_24_A_X24_P_LUT[offset + 1];
        }
        product ^= rawWordProduct(inVal, xkModG);
    }
    return product;
}
#endif

// Takes one 32-bit word (a part of the output buffer, located by "wordIdx"),
// then overwrites only the bytes that fall within the 3-byte TB-CRC region,
// leaving every other byte of word untouched.
CUDA_INLINE uint32_t spliceTbCrcIntoWord(
    uint32_t word,
    uint32_t wordIdx,
    uint32_t inputByteIdx,
    uint32_t tbCrc)
{
    const uint32_t outputByteOffset = wordIdx * sizeof(uint32_t);
#pragma unroll
    for(uint32_t byte = 0; byte < sizeof(uint32_t); ++byte) {
        const uint32_t k = outputByteOffset + byte;
        const bool inTbCrcRegion = (inputByteIdx <= k) && (k < inputByteIdx + LARGE_L_BYTES);
        if(inTbCrcRegion) {
            const uint32_t shift = byte * 8;
            const uint32_t crcByte = (tbCrc >> ((k - inputByteIdx) * 8)) & 0xffu; // uint subtraction is safe
            word = (word & (~(0xffu << shift))) | (crcByte << shift);
        }
    }
    return word;
}

#if CUPHY_CLMAD_AVAILABLE

CUDA_INLINE uint32_t alignedCrcInputWord(
    uint32_t payload,
    uint32_t previous,
    uint32_t numShiftBits,
    bool     reverseBytes)
{
    uint32_t input = (numShiftBits == 0) ? payload : ((payload << numShiftBits) | (previous >> (32 - numShiftBits)));
    if(reverseBytes) {
        input = __brev(input);
        input = swap<32>(input);
    }
    return input;
}

template <uint32_t LBits, uint32_t GStar, typename LutElem>
CUDA_INLINE uint64_t alignedWordProduct(
    uint32_t       inputWord,
    uint32_t       wordIdx,
    uint32_t       numWords,
    const LutElem* xLut,
    uint32_t       lutSize)
{
    uint32_t xkModG;
    if(wordIdx == numWords - 1) {
        inputWord <<= LBits;
        xkModG = GStar;
    } else {
        xkModG = xLut[lutSize - numWords + wordIdx + 1];
    }
    return rawWordProduct(inputWord, xkModG);
}

CUDA_INLINE uint64_t alignedCRC24BWordProduct(
    uint32_t inputWord,
    uint32_t wordIdx,
    uint32_t numWords)
{
    return alignedWordProduct<LARGE_L_BITS, cuphy_clmad::gcrc24bastrX>(
        inputWord, wordIdx, numWords, G_CRC_24_B_X24_P_LUT, G_CRC_24_B_P_LUT_SIZE);
}

CUDA_INLINE uint64_t alignedCRC24AWordProduct(
    uint32_t inputWord,
    uint32_t wordIdx,
    uint32_t numWords)
{
    return alignedWordProduct<LARGE_L_BITS, cuphy_clmad::gcrc24aastrX>(
        inputWord, wordIdx, numWords, G_CRC_24_A_X24_P_LUT, G_CRC_24_A_P_LUT_SIZE);
}

CUDA_INLINE uint64_t alignedCRC16WordProduct(
    uint32_t inputWord,
    uint32_t wordIdx,
    uint32_t numWords)
{
    return alignedWordProduct<SMALL_L_BITS, cuphy_clmad::gcrc16astrX>(
        inputWord, wordIdx, numWords, G_CRC_16_X16_P_LUT, G_CRC_16_P_LUT_SIZE);
}
#endif

CUDA_INLINE const uint8_t* directInputTbAddress(const crcEncodeDescr_t& desc,
                                                const PdschPerTbParams& tbParams)
{
    return (desc.d_inputTransportBlocks == nullptr)
               ? tbParams.tbStartAddr
               : reinterpret_cast<const uint8_t*>(desc.d_inputTransportBlocks) + tbParams.tbStartOffset;
}

// Loads one word (index "wordIdx") of a CB's AlignedBitRevBuffer data
// (inputDataByteSize long, at byte-alignment "inputByteAlignment" within
// alignedBitRevWords).
//
// Local staging buffer (alignedBitRevWords, passed as shmemBuf by this
// function's only caller), unlike the global prebuilt buffer in
// crc_encode.hpp: word 0 is floor-aligned to srcFloorByte =
// CB_id*numCbDataBytes - inputByteAlignment, not to CB_id's actual data start.
//
//   +---------+---------+---------+---------+---------+---------+---------+---------+
//   |              shmemBuf[0]              |              shmemBuf[1]              |
//   +---------+---------+---------+---------+---------+---------+---------+---------+
//   |    b0   |    b1   |    b2   |    b3   |    b4   |    b5   |    b6   |    b7   |
//   +---------+---------+---------+---------+---------+---------+---------+---------+
//                            ^
//                            CB_id's real data starts here
//                            (inputByteAlignment=2 bytes into shmemBuf[0], example)
//
// inputByteAlignment is this residual byte shift; __funnelshift_r splices
// alignedBitRevWords[wordIdx]/[wordIdx+1] to recover the correctly-shifted word.
//
// Notes:
//   (1) If inputByteAlignment=0, direct word read; otherwise __funnelshift_r
//       joins alignedBitRevWords[wordIdx] and [wordIdx+1] to extract the
//       correctly shifted word. The tail word is masked to inputDataByteSize.
//   (2) If appendTbCrc, the 3-byte TB CRC appended right after the data is
//       OR'd into its 3-byte place -- because the tail-word mask already
//       zeroed those exact bit positions.
CUDA_INLINE uint32_t loadAlignedBitRevCbPayloadWord(
    const uint32_t* __restrict__ alignedBitRevWords,
    uint32_t                     wordIdx,
    uint32_t                     inputByteAlignment,
    uint32_t                     inputDataByteSize,
    bool                         appendTbCrc,
    uint32_t                     tbCrc)
{
    const uint32_t outputByteOffset = wordIdx * sizeof(uint32_t);
    uint32_t value = 0;

    if(outputByteOffset < inputDataByteSize) {
        const uint32_t lo = alignedBitRevWords[wordIdx];
        if(inputByteAlignment == 0) {
            value = lo;
        } else {
            const uint32_t hi = alignedBitRevWords[wordIdx + 1];
            value = __funnelshift_r(lo, hi, inputByteAlignment * 8);
        }

        const uint32_t numRemainingBytes = inputDataByteSize - outputByteOffset;
        if(numRemainingBytes < sizeof(uint32_t)) {
            value &= (1u << (numRemainingBytes * 8)) - 1u;
        }
    }

    if(appendTbCrc) {
        const int32_t crcByteOffset =
            static_cast<int32_t>(outputByteOffset) - static_cast<int32_t>(inputDataByteSize);
        if((crcByteOffset >= -3) && (crcByteOffset <= 2)) {
            value |= (crcByteOffset <= 0) ? (tbCrc << (-crcByteOffset * 8)) : (tbCrc >> (crcByteOffset * 8));
        }
    }
    return value;
}

__host__ __device__ __forceinline__ uint32_t puschCbOutputBytes(const PerTbParams& tbParams)
{
    const uint32_t cbCrcBits = tbParams.num_CBs > 1 ? LARGE_L_BITS : 0;
    return (tbParams.K - tbParams.F - cbCrcBits + 7) / 8;
}

// KERNEL computing CRC of Code Blocks and assembling the Transport Block
__global__ void crcUplinkPuschCodeBlocksKernel(const __grid_constant__ puschRxCrcDecodeDescr_t desc)
{
    uint32_t*          outputCBCRCs    = desc.pOutputCBCRCs;
    uint8_t*           outputTBs       = desc.pOutputTBs;
    const uint32_t*    inputCodeBlocks = desc.pInputCodeBlocks;
    uint32_t*          outputTBCRCs    = desc.pOutputTBCRCs;
    const PerTbParams* tbPrmsArray     = desc.pTbPrmsArray;
    bool               reverseBytes    = desc.reverseBytes;
    uint16_t           ueIdx           = desc.schUserIdxs[blockIdx.y];

    // exit if blockIdx.x is less than number of code blocks for current transport block
    uint32_t codeBlockIdx = blockIdx.x + tbPrmsArray[ueIdx].firstCodeBlockIndex;
    if(blockIdx.x >= tbPrmsArray[ueIdx].num_CBs)
        return;

    // Shared memory for CRC xor-based reduction of partial results
    extern __shared__ uint32_t shmemBuf[];

    // CB CRC kernel removes CB CRC as part of CB desegmentation. The TB CRC kernel does not remove the TB CRC.
    // However the TB CRC kernel does not run if the TB has a single CB.
    // Consequently, if nCBs in a TB are > 1, TB payload = TB data + TB CRC
    // To force the same behavior (i.e. TB payload = TB data + CRC) for nCBs = 1, do not skip CB CRC
    uint32_t codeBlockDataByteSize = puschCbOutputBytes(tbPrmsArray[ueIdx]);
    int      tid                   = threadIdx.x;
    uint32_t size                  = (tbPrmsArray[ueIdx].K - tbPrmsArray[ueIdx].F + 32 - 1) / 32; // pad to 32-bit boundary

    // base addresses for transport block and code block for block y
    uint32_t tbBase         = 0;
    uint32_t nCodeBlocksSum = 0;
    if(desc.usePrecomputedOffsets)
    {
        tbBase         = desc.tbOutputByteOffsets[blockIdx.y];
        nCodeBlocksSum = desc.precedingCodeBlocks[blockIdx.y];
    }
    else
    {
        for(int i = 1; i <= blockIdx.y; i++)
        {
            const uint16_t prevUeIdx = desc.schUserIdxs[i - 1];
            const PerTbParams& prevTb = tbPrmsArray[prevUeIdx];
            tbBase += prevTb.num_CBs * puschCbOutputBytes(prevTb);
            tbBase += (sizeof(uint32_t) - tbBase % sizeof(uint32_t)) % sizeof(uint32_t);
            nCodeBlocksSum += prevTb.num_CBs;
        }
    }

    // 1) Compute CRCs of code blocks; assume size of code block data + crc +
    // right zero padding (in bytes) bytes is divisible by 4. Also Assemble
    // Transport Block
    uint32_t inVal = 0;
    uint32_t crc   = 0;

    uint8_t* tb = (uint8_t*)outputTBs;
    tb += tbBase;

    while(tid < size)
    {
        // CRC "map"

        inVal = inputCodeBlocks[(nCodeBlocksSum + codeBlockIdx) * MAX_WORDS_PER_CODE_BLOCK + tid];
        if(reverseBytes)
        {
            inVal = __brev(inVal);
            inVal = swap<32>(inVal);
        }
        // if(((12 == blockIdx.y) || (13 == blockIdx.y) || (14 == blockIdx.y) || (15 == blockIdx.y)) && (0 == blockIdx.x) && (0 == threadIdx.x)) printf("blockIdx (x,y) (%d,%d) tid %d size %d tbVal[%d] 0x%08x\n", blockIdx.x, blockIdx.y, tid, size, cbBase + codeBlockIdx * MAX_WORDS_PER_CODE_BLOCK + tid, inVal);

        // If transport block is small (single code block) compute CRC using TB polynomial and skip TB CRC computation in next kernel
        if(tbPrmsArray[ueIdx].num_CBs <= 1)
        {
            // for CBs of size less than 3808 bits use 16-bit CRC
            if(codeBlockDataByteSize <= MAX_CB_BYTE_SIZE_FOR_CRC16)
            {
#if CUPHY_CLMAD_AVAILABLE
                crc ^= mulModCRCPoly_CRC16_CLMAD(inVal,
                                                    G_CRC_16_P_LUT[(tid)]);
#else
                crc ^= mulModCRCPolyLUT<uint16_t, 16>(inVal,
                                                      G_CRC_16_P_LUT[(tid)],
                                                      G_CRC_16_256_LUT,
                                                      *POLY_16);
#endif
            }
            else
            {
#if CUPHY_CLMAD_AVAILABLE
                crc ^= mulModCRCPoly_CRC24_POLYA_CLMAD(inVal,
                                                          G_CRC_24_A_P_LUT[(tid)]);
#else
                crc ^= mulModCRCPolyLUT<uint32_t, 24>(inVal,
                                                      G_CRC_24_A_P_LUT[(tid)],
                                                      G_CRC_24_A_256_LUT,
                                                      *POLY_A);
#endif
            }
        }
        else
        {
#if CUPHY_CLMAD_AVAILABLE
            crc ^= mulModCRCPoly_CRC24_POLYB_CLMAD(inVal,
                                                      G_CRC_24_B_P_LUT[tid]);
#else
            crc ^= mulModCRCPolyLUT<uint32_t, 24>(inVal,
                                                  G_CRC_24_B_P_LUT[tid],
                                                  G_CRC_24_B_256_LUT,
                                                  *POLY_B);
#endif
        }

        // Transport Block assembly
        if((tid * 4) < codeBlockDataByteSize)
            tb[codeBlockIdx * codeBlockDataByteSize + 4 * tid] = (uint8_t)inVal & 0xFF;
        if((tid * 4 + 1) < codeBlockDataByteSize)
            tb[codeBlockIdx * codeBlockDataByteSize + 4 * tid + 1] = (uint8_t)(inVal >> 8) & 0xFF;
        if((tid * 4 + 2) < codeBlockDataByteSize)
            tb[codeBlockIdx * codeBlockDataByteSize + 4 * tid + 2] = (uint8_t)(inVal >> 16) & 0xFF;
        if((tid * 4 + 3) < codeBlockDataByteSize)
            tb[codeBlockIdx * codeBlockDataByteSize + 4 * tid + 3] = (uint8_t)(inVal >> 24) & 0xFF;

        tid += blockDim.x;
    }

    crc = xorReductionWarpShared<uint32_t>(crc, shmemBuf);
    // zero pad TB up to bytesize divsible by 4
    if(threadIdx.x == 0)
    {
        *(outputCBCRCs + nCodeBlocksSum + codeBlockIdx) = crc;
        if(blockIdx.x == 0)
        {
            // zero out TB crc array for next kernel
            outputTBCRCs[blockIdx.y] = tbPrmsArray[ueIdx].num_CBs == 1 ? crc : 0;
            int rem4                 = (codeBlockDataByteSize * tbPrmsArray[ueIdx].num_CBs) % 4;
            if(rem4)
            {
                for(int i = 0; i < 4 - rem4; i++)
                {
                    tb[codeBlockDataByteSize * tbPrmsArray[ueIdx].num_CBs + i] = 0;
                }
            }
        }
    }
}

// KERNEL computing CRC of transport block; two levels (block and grid) of
__global__ void crcUplinkPuschTransportBlockKernel(const __grid_constant__ puschRxCrcDecodeDescr_t desc)
{
    const uint32_t*    inputTBs     = (uint32_t*)desc.pOutputTBs;
    uint32_t*          outputTBCRCs = desc.pOutputTBCRCs;
    const PerTbParams* tbPrmsArray  = desc.pTbPrmsArray;
    uint16_t           ueIdx        = desc.schUserIdxs[blockIdx.y];

    // Do nothing in the single code block per transport block case
    if(tbPrmsArray[ueIdx].num_CBs == 1)
    {
        return;
    }

    uint32_t codeBlockDataByteSize = puschCbOutputBytes(tbPrmsArray[ueIdx]);

    uint32_t tbSize = tbPrmsArray[ueIdx].num_CBs * codeBlockDataByteSize;
    tbSize += (sizeof(uint32_t) - tbSize % sizeof(uint32_t)) % sizeof(uint32_t);
    tbSize /= sizeof(uint32_t);

    extern __shared__ uint32_t shmemBuf[];
    int                        tid = blockDim.x * blockIdx.x + threadIdx.x;

    uint32_t tbBase = 0;

    if(desc.usePrecomputedOffsets)
    {
        tbBase = desc.tbOutputByteOffsets[blockIdx.y];
    }
    else
    {
        for(int i = 1; i <= blockIdx.y; i++)
        {
            const uint16_t prevUeIdx = desc.schUserIdxs[i - 1];
            const PerTbParams& prevTb = tbPrmsArray[prevUeIdx];
            tbBase += prevTb.num_CBs * puschCbOutputBytes(prevTb);
            tbBase += (sizeof(uint32_t) - tbBase % sizeof(uint32_t)) % sizeof(uint32_t);
        }
    }
    // Word size
    tbBase /= sizeof(uint32_t);

    int crc = 0;

    if(tid < tbSize)
    {
#if CUPHY_CLMAD_AVAILABLE
        crc = mulModCRCPoly_CRC24_POLYA_CLMAD(inputTBs[tbBase + tid],
                                                 G_CRC_24_A_P_LUT[(tid)]);
#else
        crc = mulModCRCPolyLUT<uint32_t, 24>(inputTBs[tbBase + tid],
                                             G_CRC_24_A_P_LUT[(tid)],
                                             G_CRC_24_A_256_LUT,
                                             *POLY_A);
#endif
    }

    crc = xorReductionWarpShared<uint32_t>(crc, shmemBuf);

    // reduction
    if(threadIdx.x == 0)
    {
        atomicXor(&outputTBCRCs[blockIdx.y], crc);
    }
}

cuphyStatus_t launch(
    uint32_t*          d_cbCRCs,
    uint32_t*          d_tbCRCs,
    uint8_t*           d_transportBlocks,
    const uint32_t*    d_inputCodeBlocks,
    const PerTbParams* d_tbPrmsArray,
    uint32_t           nTBs,
    uint32_t           maxNCBsPerTB,
    uint32_t           maxTBByteSize,
    bool               reverseBytes,
    bool               timeIt,
    uint32_t           NRUNS,
    bool               codeBlocksOnly,
    cudaStream_t       strm)
{
    cuphyStatus_t status = CUPHY_STATUS_SUCCESS;
    if(nTBs > MAX_N_TBS_PER_CELL_GROUP_SUPPORTED)
    {
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Maximum number of Transport Blocks supported is {}", __FUNCTION__, MAX_N_TBS_PER_CELL_GROUP_SUPPORTED);
        return CUPHY_STATUS_NOT_SUPPORTED;
    }

    if(maxNCBsPerTB > MAX_N_CBS_PER_TB_SUPPORTED)
    {
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Maximum number of Code Blocks per Transport Block supported is {}", __FUNCTION__, MAX_N_CBS_PER_TB_SUPPORTED);
        return CUPHY_STATUS_NOT_SUPPORTED;
    }

    if(maxTBByteSize > MAX_BYTES_PER_TRANSPORT_BLOCK)
    {
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Transport Block size = {}. Maximum Transport Block size in bytes supported is {}", __FUNCTION__, maxTBByteSize, MAX_BYTES_PER_TRANSPORT_BLOCK);
        return CUPHY_STATUS_NOT_SUPPORTED;
    }

    const uint32_t crcPolyDegree = 24;
    const uint32_t blockSize     = GLOBAL_BLOCK_SIZE;
    uint32_t       gridSizeCBX   = maxNCBsPerTB;
    uint32_t       gridSizeCBY   = nTBs;
    uint32_t       tbSize        = (maxTBByteSize + sizeof(uint32_t) - 1) / sizeof(uint32_t);
    dim3           gCBSize(gridSizeCBX, gridSizeCBY);
    uint32_t       gridSizeTBX = (tbSize + blockSize - 1) / blockSize;
    uint32_t       gridSizeTBY = nTBs;
    dim3           gTBSize(gridSizeTBX, gridSizeTBY);

    uint8_t* descb;

    size_t descSize       = 0;
    size_t descAlignBytes = 0;

    status = cuphyPuschRxCrcDecodeGetDescrInfo(&descSize, &descAlignBytes);
    if(CUPHY_STATUS_SUCCESS != status)
    {
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: status is {}", __FUNCTION__, cuphyGetErrorString(status));
        return status;
    }

    unique_device_ptr<uint8_t> d_desc = make_unique_device<uint8_t>(descSize);
    CUDA_CHECK(cudaHostAlloc((void**)&descb, descSize, cudaHostAllocDefault));

    puschRxCrcDecodeDescr_t& desc = *(static_cast<puschRxCrcDecodeDescr_t*>((void*)descb));

    desc.pOutputCBCRCs        = d_cbCRCs;
    desc.pOutputTBs           = d_transportBlocks;
    desc.pInputCodeBlocks     = d_inputCodeBlocks;
    desc.pOutputTBCRCs        = d_tbCRCs;
    desc.pTbPrmsArray         = d_tbPrmsArray;
    desc.reverseBytes         = reverseBytes;
    desc.usePrecomputedOffsets = false;
    for(uint32_t i = 0; i < nTBs; ++i)
    {
        desc.schUserIdxs[i] = static_cast<uint16_t>(i);
    }

    // Because the kernel is now grid constant, we do not need to copy the descriptor to GPU memory

    crcUplinkPuschCodeBlocksKernel<<<gCBSize, blockSize, sizeof(uint32_t) * WARP_SIZE, strm>>>(desc);

    if(!codeBlocksOnly)
    {
        crcUplinkPuschTransportBlockKernel<<<gTBSize, blockSize, sizeof(uint32_t) * WARP_SIZE, strm>>>(desc);
    }

    if(timeIt)
    {
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);

        float time1 = 0.0;
        float time2 = 0.0;
        cudaEventRecord(start);

        for(int i = 0; i < NRUNS; i++)
        {
            crcUplinkPuschCodeBlocksKernel<<<gCBSize, blockSize, sizeof(uint32_t) * WARP_SIZE, strm>>>(desc);
        }
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&time1, start, stop);

        if(!codeBlocksOnly)
        {
            cudaEventRecord(start);
            for(int i = 0; i < NRUNS; i++)
            {
                crcUplinkPuschTransportBlockKernel<<<gTBSize, blockSize, sizeof(uint32_t) * WARP_SIZE, strm>>>(desc);
            }
            cudaEventRecord(stop);
            cudaEventSynchronize(stop);
            cudaEventElapsedTime(&time2, start, stop);
        }
        cudaEventDestroy(start);
        cudaEventDestroy(stop);

        time1 /= NRUNS;
        time2 /= NRUNS;

        NVLOGI_FMT(NVLOG_PUSCH, "{}: CB KERNEL GRID_SIZE_X {}", __FUNCTION__, gridSizeCBX);
        if(!codeBlocksOnly)
            NVLOGI_FMT(NVLOG_PUSCH, "{}: TB KERNEL GRID_SIZE_X {}", __FUNCTION__, gridSizeTBX);

        NVLOGI_FMT(NVLOG_PUSCH, "{}: Kernel 1: Code blocks CRC and TB assembly({}-bit crc): {} us", __FUNCTION__, crcPolyDegree, time1 * 1000);

        if(!codeBlocksOnly)
            NVLOGI_FMT(NVLOG_PUSCH, "{}: Kernel 2: TB CRC({}-bit crc): {} us", __FUNCTION__, crcPolyDegree, time2 * 1000);
    }
    return status;
}

// There are 2 CB kernels:
// (1) general CB is the original downlink CB-CRC kernel.
//     PyAerial path (inputIsBitRev=true), codeBlocksOnly mode, externally-supplied TB CRCs, 
//     and CLMAD-unavailable devices all arrive here.
// (2) aligned CB is the fast path that runs when both AlignedBitRevBuffer and CLMAD are available.
//     The PDSCH fast path arrives here, unless one of the general-CB conditions applies.
// GF(2) math are the same in general and aligned CB kernels (XOR-then-mod, deferred reduction).
// See the buffer/kernel table in crc_encode.hpp for exactly when each one runs.

// KERNEL Aligned CB based on CLMAD (on the PDSCH fast path)
//
// Math: crc = (XOR_i [m_i(x) * P_i(x)]) mod G(x), i.e., XOR then mod, where:
//   - i is the 32-bit word index
//   - G is the CRC generator polynomial
//   - L is the CRC length, 16 or 24
//   - m_i is a 32-bit message word
//   - N is the number of 32-bit message words in the CB
//   - P_i(x) = x^(32(N-1-i)+L) mod G(x), the precomputed position-table
//     entry for word i
// Equivalent to XOR_i ([m_i(x) * P_i(x)] mod G(x)), but reducing once at the
// end (deferred) is far cheaper than reducing every word.
//
// Dot-product form: at 32-bit word level, denote ceil(K'/32) by W. Then
// crc = H * m, where m is the W-entry message vector, H is the precomputed
// W-entry vector whose i-th entry is P_i(x) above. Carryless MAD (CLMAD) is
// used to compute crc = H * m.
//
// Terminology: "payload" = data + CRC
//  - numPayloadBits: K' = K - F, where F is the number of filler bits.
//  - numDataBits = K' - L, where L is the number of CB CRC bits.
//
// Example: K = 8448 (BG1 max CB size), F = 0, multi-CB TB (CRC24B, L = 24):
//   - numPayloadBits = K' = K - F = 8448
//   - numCrcWords = ceil(numPayloadBits/32) = 8448/32 = 264 (divides cleanly)
//   - Message vector m: 8448x1 bits = 264x1 words
//   - Generator matrix H: 24x8448 bits = 1x264 words
//   - Output CRC vector c: 24x1 bits
//
// Work distribution:
//   - 1 CB per warp, assuming C > 1 (multi-CB TB). crcDownlinkPdschTransportBlockKernel
//     has already written each CB's word-aligned, bit-reversed data. Multiple
//     independent CB warps share a CTA to remove the architectural
//     one-warp-block occupancy limit.
//   - 1 lane per 4 words (128 words/warp/batch = 32 lanes x 4 words),
//     manually unrolled (not a nested loop).
//
// Optimizations:
//   (1) All four words are prefetched per lane before their shuffle
//       dependency chains are consumed.
//   (2) When one lane needs to process more than 4 words (numCrcWords > 128),
//       the batch loop runs more than 1 iteration. Then the register-carried
//       boundaryWord avoids the historical lane-zero reload at the start of
//       each subsequent batch.
__global__ void crcDownlinkPdschAlignedCodeBlocksKernel(const __grid_constant__ crcEncodeDescr_t desc)
{
    // Guard the body; cudaGetFuncBySymbol references this kernel unconditionally.
#if CUPHY_CLMAD_AVAILABLE
    const uint32_t tbId = blockIdx.y;
    const uint32_t warp = threadIdx.x / WARP_SIZE;
    const uint32_t lane = threadIdx.x % WARP_SIZE;
    const uint32_t cbId = blockIdx.x * PDSCH_ALIGNED_CB_WARPS_PER_BLOCK + warp;
    const PdschPerTbParams& tbParams = desc.d_tbPrmsArray[tbId];
    const uint32_t numCodeBlocks = tbParams.num_CBs;
    if((cbId >= numCodeBlocks) || (tbParams.testModel != 0)) {
        return;
    }

    const uint32_t K = tbParams.K;
    const uint32_t F = tbParams.F;
    const uint32_t numCbWords = div_round_up<uint32_t>(K, 32);
    const uint32_t numPayloadBits = K - F;
    const uint32_t numCrcBits = ((numPayloadBits > (MAX_SMALL_A_BITS + SMALL_L_BITS)) || (numCodeBlocks > 1)) ? LARGE_L_BITS : SMALL_L_BITS;
    const uint32_t numCodeBlockDataBytes = div_round_up<uint32_t>(numPayloadBits - numCrcBits, 8);
    const uint32_t numShiftBits = padding_to_next(numPayloadBits, 32u);
    const uint32_t numCrcWords = (numPayloadBits + numShiftBits) >> 5;
    const bool appendTbCrc = (numCodeBlocks > 1) && (cbId == numCodeBlocks - 1);
    const uint32_t numInputDataBytes = numCodeBlockDataBytes - (appendTbCrc ? LARGE_L_BYTES : 0);
    const uint32_t tbCrc = appendTbCrc ? (desc.d_tbCRCs[tbId] & 0x00FFFFFFu) : 0;

    uint8_t* __restrict__ cbOutputBytes = desc.d_codeBlocks + (tbParams.crcOutputWordOffset + cbId * numCbWords) * sizeof(uint32_t);
    const uint32_t* __restrict__ cbOutputWords = reinterpret_cast<const uint32_t*>(cbOutputBytes);

    uint64_t rawProduct = 0;
    uint32_t boundaryWord = 0;
    if(numCodeBlocks > 1) {
        for(uint32_t base = 0; base < numCrcWords; base += 4 * WARP_SIZE) {
            const uint32_t wordIdx0 = base + lane;
            const uint32_t wordIdx1 = wordIdx0 + WARP_SIZE;
            const uint32_t wordIdx2 = wordIdx1 + WARP_SIZE;
            const uint32_t wordIdx3 = wordIdx2 + WARP_SIZE;
            const bool valid0 = wordIdx0 < numCrcWords;
            const bool valid1 = wordIdx1 < numCrcWords;
            const bool valid2 = wordIdx2 < numCrcWords;
            const bool valid3 = wordIdx3 < numCrcWords;

            uint32_t payload0 = valid0 ? cbOutputWords[wordIdx0] : 0;
            uint32_t payload1 = valid1 ? cbOutputWords[wordIdx1] : 0;
            uint32_t payload2 = valid2 ? cbOutputWords[wordIdx2] : 0;
            uint32_t payload3 = valid3 ? cbOutputWords[wordIdx3] : 0;
            if(appendTbCrc) {
                payload0 = spliceTbCrcIntoWord(payload0, wordIdx0, numInputDataBytes, tbCrc);
                payload1 = spliceTbCrcIntoWord(payload1, wordIdx1, numInputDataBytes, tbCrc);
                payload2 = spliceTbCrcIntoWord(payload2, wordIdx2, numInputDataBytes, tbCrc);
                payload3 = spliceTbCrcIntoWord(payload3, wordIdx3, numInputDataBytes, tbCrc);
            }

            uint32_t previous0 = __shfl_up_sync(FULL_MASK, payload0, 1);
            uint32_t previous1 = __shfl_up_sync(FULL_MASK, payload1, 1);
            uint32_t previous2 = __shfl_up_sync(FULL_MASK, payload2, 1);
            uint32_t previous3 = __shfl_up_sync(FULL_MASK, payload3, 1);
            const uint32_t lastPayload0 = __shfl_sync(FULL_MASK, payload0, WARP_SIZE - 1);
            const uint32_t lastPayload1 = __shfl_sync(FULL_MASK, payload1, WARP_SIZE - 1);
            const uint32_t lastPayload2 = __shfl_sync(FULL_MASK, payload2, WARP_SIZE - 1);
            if(lane == 0) {
                previous0 = boundaryWord;
                previous1 = lastPayload0;
                previous2 = lastPayload1;
                previous3 = lastPayload2;
            }

            if(valid0) {
                const uint32_t input0 = alignedCrcInputWord(payload0, previous0, numShiftBits, desc.reverseBytes);
                rawProduct ^= alignedCRC24BWordProduct(input0, wordIdx0, numCrcWords);
            }
            if(valid1) {
                const uint32_t input1 = alignedCrcInputWord(payload1, previous1, numShiftBits, desc.reverseBytes);
                rawProduct ^= alignedCRC24BWordProduct(input1, wordIdx1, numCrcWords);
            }
            if(valid2) {
                const uint32_t input2 = alignedCrcInputWord(payload2, previous2, numShiftBits, desc.reverseBytes);
                rawProduct ^= alignedCRC24BWordProduct(input2, wordIdx2, numCrcWords);
            }
            if(valid3) {
                const uint32_t input3 = alignedCrcInputWord(payload3, previous3, numShiftBits, desc.reverseBytes);
                rawProduct ^= alignedCRC24BWordProduct(input3, wordIdx3, numCrcWords);
            }
            boundaryWord = __shfl_sync(FULL_MASK, payload3, WARP_SIZE - 1);
        }
    } else {
        // one CB case
        const bool useCrc16 = numCodeBlockDataBytes <= MAX_SMALL_A_BYTES;
        for(uint32_t base = 0; base < numCrcWords; base += 2 * WARP_SIZE) {
            const uint32_t wordIdx0 = base + lane;
            const uint32_t wordIdx1 = wordIdx0 + WARP_SIZE;
            const bool valid0 = wordIdx0 < numCrcWords;
            const bool valid1 = wordIdx1 < numCrcWords;
            const uint32_t payload0 = valid0 ? cbOutputWords[wordIdx0] : 0;
            const uint32_t payload1 = valid1 ? cbOutputWords[wordIdx1] : 0;
            uint32_t previous0 = __shfl_up_sync(FULL_MASK, payload0, 1);
            uint32_t previous1 = __shfl_up_sync(FULL_MASK, payload1, 1);
            const uint32_t lastPayload0 = __shfl_sync(FULL_MASK, payload0, WARP_SIZE - 1);
            if(lane == 0) {
                previous0 = boundaryWord;
                previous1 = lastPayload0;
            }
            if(valid0) {
                const uint32_t input0 = alignedCrcInputWord(payload0, previous0, numShiftBits, desc.reverseBytes);
                rawProduct ^= useCrc16 
                    ? alignedCRC16WordProduct(input0, wordIdx0, numCrcWords)
                    : alignedCRC24AWordProduct(input0, wordIdx0, numCrcWords);
            }
            if(valid1) {
                const uint32_t input1 = alignedCrcInputWord(payload1, previous1, numShiftBits, desc.reverseBytes);
                rawProduct ^= useCrc16 
                    ? alignedCRC16WordProduct(input1, wordIdx1, numCrcWords)
                    : alignedCRC24AWordProduct(input1, wordIdx1, numCrcWords);
            }
            boundaryWord = __shfl_sync(FULL_MASK, payload1, WARP_SIZE - 1);
        }
    }

    cuphy_clmad::u64_u32x2 threadProduct;
    cuphy_clmad::u64_u32x2 warpProduct;
    threadProduct.u64 = rawProduct;
    warpProduct.u32[0] = __reduce_xor_sync(FULL_MASK, threadProduct.u32[0]);
    warpProduct.u32[1] = __reduce_xor_sync(FULL_MASK, threadProduct.u32[1]);

    if(lane == 0) {
        uint32_t crc;
        if(numCodeBlocks > 1) {
            crc = reduceCRC24BProduct(warpProduct.u64);
        } else {
            crc = (numCodeBlockDataBytes <= MAX_SMALL_A_BYTES)
                      ? reduceCRC16Product(warpProduct.u64)
                      : reduceCRC24AProduct(warpProduct.u64);
        }
        if(desc.reverseBytes) {
            crc = __brev(crc) >> (32 - numCrcBits);
        }
        if(appendTbCrc) {
            cbOutputBytes[numInputDataBytes + 0] = static_cast<uint8_t>(tbCrc);
            cbOutputBytes[numInputDataBytes + 1] = static_cast<uint8_t>(tbCrc >> 8);
            cbOutputBytes[numInputDataBytes + 2] = static_cast<uint8_t>(tbCrc >> 16);
        }
        cbOutputBytes[numCodeBlockDataBytes + 0] = static_cast<uint8_t>(crc);
        cbOutputBytes[numCodeBlockDataBytes + 1] = static_cast<uint8_t>(crc >> 8);
        if(numCrcBits == LARGE_L_BITS) {
            cbOutputBytes[numCodeBlockDataBytes + 2] = static_cast<uint8_t>(crc >> 16);
        }
    }
#endif
}


// Non-CLMAD fallback counterpart to alignedWordProduct: same terminal-word-vs-LUT
// selection, reduced via the byte-LUT-based mulModCRCPolyLUT instead of a raw
// carry-less product.
template <uint32_t LBits, uint32_t Size, typename T, typename LutElem>
CUDA_INLINE uint32_t fallbackWordProduct(
    uint32_t       inVal,
    uint32_t       wordIdx,
    uint32_t       numCrcWords,
    const LutElem* xLut,
    uint32_t       lutSize,
    uint32_t       lut256[4][256],
    T              poly)
{
    T tabVal;
    if(wordIdx == numCrcWords - 1) {
        inVal <<= LBits;
        tabVal = 1;
    } else {
        tabVal = xLut[lutSize - numCrcWords + wordIdx + 1];
    }
    return mulModCRCPolyLUT<T, Size>(inVal, tabVal, lut256, poly);
}

// KERNEL general CB (not on the PDSCH fast path)
//
// Work distribution:
//   - 1 CTA per CB (vs. 1 warp per CB in alignedCb kernel). 
//     - if useAlignedBitRevTbBuffer, 1 warp per CTA 
//     - otherwise, PDSCH_GENERAL_CB_THREADS_PER_CTA
//   - 1 word per thread per loop iteration (vs. 4 words/lane in alignedCb kernel)
// Unlike alignedCb kernel, this kernel still has the historical lane-zero reload.
//
// Source-data path (see crc_encode.hpp's buffer table for the full picture):
//   - consumeSegmentsFromTbKernel: reads AlignedBitRevBuffer directly, no staging. 
//     Only reachable on CLMAD-off builds in practice.
//   - inputIsBitRev: bulk-copies PackedBitRevBuffer into stagedSharedMem (pyAerial's CrcEncoder).
//   - otherwise: computes stagedSharedMem word-by-word from the Original TB buffer via 
//     loadBitRevInputWord ("externally supplied TB-CRC mode intentionally omits the TB kernel").
__global__ void crcDownlinkPdschCodeBlocksKernel(const __grid_constant__ crcEncodeDescr_t desc)
{
    uint32_t* __restrict__ outputCBCRCs = desc.useAlignedBitRevTbBuffer ? nullptr : desc.d_cbCRCs;
    const PdschPerTbParams* __restrict__ tbPrmsArray = desc.d_tbPrmsArray;
    const uint32_t* __restrict__ tbCRCs = desc.d_tbCRCs;
    const bool reverseBytes = desc.reverseBytes;

    const uint32_t TB_id = blockIdx.y;
    const uint32_t CB_id = blockIdx.x;
    const uint32_t firstCodeBlockIndex = tbPrmsArray[TB_id].firstCodeBlockIndex;
    const uint32_t numCodeBlocks       = tbPrmsArray[TB_id].num_CBs;
    const uint32_t K                   = tbPrmsArray[TB_id].K;
    const uint32_t F                   = tbPrmsArray[TB_id].F;
    const uint32_t tbByteSize          = tbPrmsArray[TB_id].tbSize;
    const uint8_t testModel            = tbPrmsArray[TB_id].testModel;
    const uint32_t codeBlockIdx        = CB_id + firstCodeBlockIndex;

    // Note: If useAlignedBitRevTbBuffer = true, both inputIsBitRev and codeBlocksOnly are false (not vice versa).    
    const bool consumeSegmentsFromTbKernel = desc.useAlignedBitRevTbBuffer;

    if((CB_id >= numCodeBlocks) || (testModel != 0)) {
        return;
    }

    extern __shared__ uint32_t shmemBuf[];
    __shared__ uint32_t sh_dstTbBaseOffset;
    __shared__ uint32_t sh_numPrecedingCbs;
    
    // Direct PDSCH setup uploads the final-output prefix with the per-TB descriptor. Compatibility paths retain the descriptor scan.
    uint32_t dstTbBaseOffset = 0;
    uint32_t numPrecedingCBs = 0;
    if(consumeSegmentsFromTbKernel) {
        dstTbBaseOffset = tbPrmsArray[TB_id].crcOutputWordOffset * sizeof(uint32_t);
        
    } else {
        // Warp 0 does extra work: sum up output bytes (dstTbBaseOffset) and CB count over TBs before TB_id
        if(threadIdx.x < WARP_SIZE) {
            uint32_t scannedDstTbBaseOffset = 0;
            uint32_t numScannedCBs = 0;
            for(uint32_t i = threadIdx.x; i < TB_id; i += WARP_SIZE) {
                const uint32_t nCBs = tbPrmsArray[i].num_CBs;
                scannedDstTbBaseOffset += div_round_up<uint32_t>(tbPrmsArray[i].K, 32) * sizeof(uint32_t) * nCBs;
                numScannedCBs += nCBs;
            }
#pragma unroll
            for(int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
                scannedDstTbBaseOffset += __shfl_down_sync(FULL_MASK, scannedDstTbBaseOffset, offset);
                numScannedCBs += __shfl_down_sync(FULL_MASK, numScannedCBs, offset);
            }
            if(threadIdx.x == 0) {
                sh_dstTbBaseOffset = scannedDstTbBaseOffset;
                sh_numPrecedingCbs = numScannedCBs;
            }
        }
        __syncthreads();
        // All warps come here
        dstTbBaseOffset = sh_dstTbBaseOffset;
        numPrecedingCBs = sh_numPrecedingCbs;
    }

    const uint32_t numCrcBytesPerCb = (numCodeBlocks == 1) ? 0 : LARGE_L_BYTES;
    const uint32_t numCbWords = div_round_up<uint32_t>(K, 32);
    const uint32_t numTotalCbBytes = numCbWords * sizeof(uint32_t);
    const uint32_t numCbDataBytes = div_round_up<uint32_t>(K - F, 8) - numCrcBytesPerCb;
    const bool isLastCodeBlock = (CB_id == numCodeBlocks - 1);
    const bool appendTbCrc = (numCodeBlocks > 1) && isLastCodeBlock;
    const uint32_t numInputDataBytes = numCbDataBytes - (appendTbCrc ? numCrcBytesPerCb : 0);
    const uint32_t inputByteAlignment = (CB_id * numCbDataBytes) & (sizeof(uint32_t) - 1);
    const uint32_t numInputWords = (inputByteAlignment + numInputDataBytes + sizeof(uint32_t) - 1) / sizeof(uint32_t);
    const uint32_t srcTbBaseOffset = (TB_id == 0) ? 0 : tbPrmsArray[TB_id - 1].cumulativeTbSizePadding;

    const bool inputIsBitRev = desc.inputIsBitRev;
    const uint32_t* alignedTransportBlocks = desc.d_inputTransportBlocks;
    const uint32_t* cbInputWords =
        inputIsBitRev
            ? alignedTransportBlocks + ((srcTbBaseOffset + CB_id * numCbDataBytes) / sizeof(uint32_t))
            : nullptr;

#if((__CUDACC_VER_MAJOR__ >= 12) || (__CUDACC_VER_MAJOR__ == 11 && (__CUDACC_VER_MINOR__ >= 1)))
    if(!consumeSegmentsFromTbKernel && inputIsBitRev) {
        auto group = cg::this_thread_block();
        cg::memcpy_async(group, shmemBuf, cbInputWords, sizeof(uint32_t) * numInputWords);
        cg::wait(group);
    } else
#endif
    {
        if(consumeSegmentsFromTbKernel) {
            // Data and filler bytes are already in final LDPC layout.
        } else if(inputIsBitRev) {
            for(uint32_t w = threadIdx.x; w < numInputWords; w += blockDim.x) {
                shmemBuf[w] = cbInputWords[w];
            }
        } else {
            // At this point, no TB kernel is called. We now assemble this CB's data here.
            const uint8_t* directInputTbAddr = directInputTbAddress(desc, tbPrmsArray[TB_id]);
            const uint32_t srcFloorByte = CB_id * numCbDataBytes - inputByteAlignment;
            for(uint32_t w = threadIdx.x; w < numInputWords; w += blockDim.x) {
                shmemBuf[w] = loadBitRevInputWord(directInputTbAddr, srcFloorByte + w * sizeof(uint32_t), tbByteSize);
            }
        }
        if(!consumeSegmentsFromTbKernel) {
            __syncthreads();
        }
    }

    uint8_t* __restrict__ cbOutputBytes = desc.d_codeBlocks + dstTbBaseOffset + CB_id * numTotalCbBytes;
    uint32_t* __restrict__ cbOutputWords = reinterpret_cast<uint32_t*>(cbOutputBytes);

    const uint32_t numPayloadBits = K - F;
    const uint32_t numCrcBits =
        (numPayloadBits > (MAX_SMALL_A_BITS + SMALL_L_BITS)) || (numCodeBlocks > 1)
            ? LARGE_L_BITS
            : SMALL_L_BITS;
    const uint32_t numCodeBlockDataBytes = div_round_up<uint32_t>(numPayloadBits - numCrcBits, 8);
    const uint32_t numShiftBits = padding_to_next(numPayloadBits, 32u);
    const uint32_t numCrcWords = (numPayloadBits + numShiftBits) >> 5;
    const uint32_t tbCrc = appendTbCrc ? (tbCRCs[TB_id] & 0x00FFFFFFu) : 0;
#if CUPHY_CLMAD_AVAILABLE
    uint64_t rawCrcProduct = 0;
#else
    uint32_t crc = 0;
#endif

    // This loop is formed as such to avoid partial warp (There is a FULL_MASK shfl).
    // This loop works for both blockDim.x > numCbWords and blockDim.x <= numCbWords cases.
    for(uint32_t baseWord = 0; baseWord < numCbWords; baseWord += blockDim.x) {
        const uint32_t wordIdx = baseWord + threadIdx.x;
        const bool validWord = wordIdx < numCbWords;
        uint32_t payloadWord = 0;
        if(validWord) {
            if(consumeSegmentsFromTbKernel) {
                payloadWord = cbOutputWords[wordIdx];
                if(appendTbCrc) {
                    payloadWord = spliceTbCrcIntoWord(payloadWord, wordIdx, numInputDataBytes, tbCrc);
                }
            } else {
                payloadWord = loadAlignedBitRevCbPayloadWord(shmemBuf, wordIdx, inputByteAlignment, numInputDataBytes, appendTbCrc, tbCrc);
                cbOutputWords[wordIdx] = payloadWord;
            }
        }

        const uint32_t shuffledPrevious = (numShiftBits != 0) ? __shfl_up_sync(FULL_MASK, payloadWord, 1) : 0;
        if(wordIdx < numCrcWords) {
            uint32_t inVal = payloadWord;
            if(numShiftBits != 0) {
                uint32_t previous = shuffledPrevious;
                if((threadIdx.x % WARP_SIZE) == 0) {
                    if(wordIdx == 0) {
                        previous = 0;
                    } else if(consumeSegmentsFromTbKernel) {
                        previous = cbOutputWords[wordIdx - 1];
                        if(appendTbCrc) {
                            previous = spliceTbCrcIntoWord(previous, wordIdx - 1, numInputDataBytes, tbCrc);
                        }
                    } else {
                        previous = loadAlignedBitRevCbPayloadWord(shmemBuf, wordIdx - 1, inputByteAlignment, numInputDataBytes, appendTbCrc, tbCrc);
                    }
                }
                inVal = (payloadWord << numShiftBits) | (previous >> (32 - numShiftBits));
            }

            if(reverseBytes) {
                inVal = __brev(inVal);
                inVal = swap<32>(inVal);
            }

#if CUPHY_CLMAD_AVAILABLE
            if(numCodeBlocks <= 1) {
                if(numCodeBlockDataBytes <= MAX_SMALL_A_BYTES) {
                    rawCrcProduct ^= alignedWordProduct<SMALL_L_BITS, cuphy_clmad::gcrc16astrX>(
                        inVal, wordIdx, numCrcWords, G_CRC_16_X16_P_LUT, G_CRC_16_P_LUT_SIZE);
                } else {
                    rawCrcProduct ^= alignedWordProduct<LARGE_L_BITS, cuphy_clmad::gcrc24aastrX>(
                        inVal, wordIdx, numCrcWords, G_CRC_24_A_X24_P_LUT, G_CRC_24_A_P_LUT_SIZE);
                }
            } else {
                rawCrcProduct ^= alignedWordProduct<LARGE_L_BITS, cuphy_clmad::gcrc24bastrX>(
                    inVal, wordIdx, numCrcWords, G_CRC_24_B_X24_P_LUT, G_CRC_24_B_P_LUT_SIZE);
            }
#else
            if(numCodeBlocks <= 1) {
                if(numCodeBlockDataBytes <= MAX_SMALL_A_BYTES) {
                    crc ^= fallbackWordProduct<SMALL_L_BITS, 16, uint16_t>(
                        inVal, wordIdx, numCrcWords, G_CRC_16_P_LUT, G_CRC_16_P_LUT_SIZE, G_CRC_16_256_LUT, static_cast<uint16_t>(*POLY_16));
                } else {
                    crc ^= fallbackWordProduct<LARGE_L_BITS, 24, uint32_t>(
                        inVal, wordIdx, numCrcWords, G_CRC_24_A_P_LUT, G_CRC_24_A_P_LUT_SIZE, G_CRC_24_A_256_LUT, *POLY_A);
                }
            } else {
                crc ^= fallbackWordProduct<LARGE_L_BITS, 24, uint32_t>(
                    inVal, wordIdx, numCrcWords, G_CRC_24_B_P_LUT, G_CRC_24_B_P_LUT_SIZE, G_CRC_24_B_256_LUT, *POLY_B);
            }
#endif
        }
    }

#if CUPHY_CLMAD_AVAILABLE
    uint64_t ctaCrcProduct;
    if(consumeSegmentsFromTbKernel) {
        cuphy_clmad::u64_u32x2 threadProduct;
        cuphy_clmad::u64_u32x2 warpProduct;
        threadProduct.u64 = rawCrcProduct;
        warpProduct.u32[0] = __reduce_xor_sync(FULL_MASK, threadProduct.u32[0]);
        warpProduct.u32[1] = __reduce_xor_sync(FULL_MASK, threadProduct.u32[1]);
        ctaCrcProduct = (threadIdx.x == 0) ? warpProduct.u64 : 0;
    } else {
        ctaCrcProduct = xorReductionRawProducts(rawCrcProduct, &shmemBuf[MAX_WORDS_PER_CODE_BLOCK + 1]);
    }
    uint32_t crc = 0;
    if(threadIdx.x == 0) {
        if(numCodeBlocks <= 1) {
            crc = (numCodeBlockDataBytes <= MAX_SMALL_A_BYTES)
                      ? reduceCRC16Product(ctaCrcProduct)
                      : reduceCRC24AProduct(ctaCrcProduct);
        } else {
            crc = reduceCRC24BProduct(ctaCrcProduct);
        }
    }
#else
    crc = xorReductionWarpShared<uint32_t>(crc, &shmemBuf[MAX_WORDS_PER_CODE_BLOCK + 1]);
#endif

    if(threadIdx.x == 0) {
        if(reverseBytes) {
            crc = __brev(crc) >> (32 - numCrcBits);
        }
        if(outputCBCRCs != nullptr) {
            outputCBCRCs[numPrecedingCBs + codeBlockIdx] = crc;
        }
        if(consumeSegmentsFromTbKernel && appendTbCrc) {
            cbOutputBytes[numInputDataBytes] = static_cast<uint8_t>(tbCrc);
            cbOutputBytes[numInputDataBytes + 1] = static_cast<uint8_t>(tbCrc >> 8);
            cbOutputBytes[numInputDataBytes + 2] = static_cast<uint8_t>(tbCrc >> 16);
        }
        cbOutputBytes[numCodeBlockDataBytes] = static_cast<uint8_t>(crc);
        cbOutputBytes[numCodeBlockDataBytes + 1] = static_cast<uint8_t>(crc >> 8);
        if(numCrcBits == LARGE_L_BITS) {
            cbOutputBytes[numCodeBlockDataBytes + 2] = static_cast<uint8_t>(crc >> 16);
        }
    }
}

// KERNEL
// TBkernel serves 2 purposes:
//   - computes the TB-level CRC (CRC24A);
//   - builds AlignedBitRevBuffer from DirectInput, for alignedCb kernels to consume (and
//     therefore run faster than generalCb kernels). Each CB's own region at output (data +
//     CB CRC + padding, if any) is called a "segment".
//
// When calculating TB CRC, GF(2) math is the same as in CB kernel (see alignedCb's comments).
// The "atomicXor" is still used to combine per-tile contributions across CTAs of the same TB, not
// eliminated by deferred reduction, less frequent because we now use less CTAs due to 4
// words/thread.
//
// 2 specializations via FromDirectInput, which fixes the source format at compile time:
//   - true: the payload is DirectInput, so reverseBytes is true and inputIsBitRev false.
//     Selected by useDirectAlignedBitRevProducer, so it needs inputIsBitRev = 0.
//     - aligned path if partitionEligible = true;
//     - general path otherwise.
//   - false: the source format is only known at runtime, from desc. Covers pyAerial's CrcEncoder,
//     externally-supplied-TB-CRC mode and CLMAD-off; no CTA work partitioning.
//
// Work distribution (PDSCH_TB_THREADS_PER_CTA = 128 for now):
//   - 1 CTA = 128 threads, 4 words/thread.
//   - A "tile" is one CTA's word range: 512 words/CTA.
//   - grid.y = number of TBs
//   - grid.x = tiles per TB (e.g. a 4096-word TB needs ceil(4096/512) = 8 tiles, so grid.x = 8).
//
// foldTbFromSegments:
//   It means TB CRC is folded (XOR-combined) while walking AlignedBitRevBuffer's padded, per-CB segments. 
//   CRC math is position-sensitive, so the code reconstructs each byte's true TB position (without the padding).
template <bool FromDirectInput>
__global__ void crcDownlinkPdschTransportBlockKernel(const __grid_constant__ crcEncodeDescr_t desc)
{
    uint32_t* __restrict__ outputTBCRCs = desc.d_tbCRCs;
    const uint32_t* __restrict__ inputTBs = desc.d_inputTransportBlocks;
    const PdschPerTbParams* __restrict__ tbPrmsArray = desc.d_tbPrmsArray;
    const bool reverseBytes = FromDirectInput ? true : desc.reverseBytes;
    const bool inputIsBitRev = FromDirectInput ? false : desc.inputIsBitRev;
    const uint32_t tbId = blockIdx.y;
    const uint32_t tileRank = blockIdx.x;
    const PdschPerTbParams& tbParams = tbPrmsArray[tbId];

    const uint32_t numPayloadBits = tbParams.K - tbParams.F;
    const uint32_t numCrcBits =
        (numPayloadBits > (MAX_SMALL_A_BITS + SMALL_L_BITS)) || (tbParams.num_CBs > 1)
            ? LARGE_L_BITS
            : SMALL_L_BITS;
    const uint32_t numCbDataBytes = div_round_up<uint32_t>(numPayloadBits - numCrcBits, 8);
    const uint32_t numTbDataBytes = tbParams.num_CBs * numCbDataBytes;
    const uint32_t numTbShiftBytes = padding_to_next(numTbDataBytes, static_cast<uint32_t>(sizeof(uint32_t)));
    const uint32_t numTbWords = div_round_up<uint32_t>(numTbDataBytes, sizeof(uint32_t));
    const uint32_t numCbWords = div_round_up<uint32_t>(tbParams.K, 32);

    extern __shared__ uint32_t shmemBuf[];

    static_assert(PDSCH_TB_WORDS_PER_THREAD == 4, "one 128-bit uint4 load/store per thread requires exactly 4 words/thread");
    const uint32_t startWordIdInTile =
        blockDim.x * PDSCH_TB_WORDS_PER_THREAD * tileRank + 
        PDSCH_TB_WORDS_PER_THREAD * threadIdx.x; // range: [0, numCbWords * numCBs - 1]
    const uint32_t preparedByteBase = (tbId == 0) ? 0 : tbPrmsArray[tbId - 1].cumulativeTbSizePadding;
    const uint32_t preparedWordBase = preparedByteBase / sizeof(uint32_t);
    const uint8_t* directInputTbAddr = inputIsBitRev ? nullptr : directInputTbAddress(desc, tbParams);

    // producesAlignedBitRevBuffer can be true for both aligned and fallback TB paths.
    const bool isTestModel = (tbParams.testModel != 0);
    const bool hasCodeBlocks = (tbParams.num_CBs >= 1);
    const bool producesAlignedBitRevBuffer = !isTestModel && hasCodeBlocks && (FromDirectInput || desc.useAlignedBitRevTbBuffer);

#if CUPHY_CLMAD_AVAILABLE
    const bool foldTbFromSegments = FromDirectInput ? (tbParams.num_CBs > 1) : (producesAlignedBitRevBuffer && reverseBytes && (tbParams.num_CBs > 1));
    uint64_t tbProduct = 0;
#endif

#if CUPHY_CLMAD_AVAILABLE
    if constexpr(FromDirectInput) {
        if(producesAlignedBitRevBuffer) {
            // A group is a contiguous 16-byte chunk (note that WORDS_PER_GRP = 4).
            //
            // "Partition" scheme is to split a TB's groups into 2 categories:
            //  - interior groups (without boundary checks);
            //  - irregular groups (handled by rank-0 CTA, with boundary check).
            //
            // Input is the TB payload, in which one CB's data (K - F - L bits) are split into groups:
            //   +--------+--------+--------+--------+-----+
            //   |  full  |  full  |  full  |  full  | term|
            //   | (16 B) | (16 B) | (16 B) | (16 B) | <16B|
            //   +--------+--------+--------+--------+-----+
            //   |-----------------------------------|-----|
            //         numFullGrpsPerCb = 4          numTermGrpsPerCb = 1
            //
            // Here is an example of a whole TB's layout:
            //    CB 0                        CB 1                        CB 2 (last)
            //   +----+----+----+----+----+  +----+----+----+----+----+  +----+----+----+----+----+
            //   |full|full|full|full|term|  |full|full|full|full|term|  |full|full|full|full|term|
            //   +----+----+----+----+----+  +----+----+----+----+----+  +----+----+----+----+----+
            //    ^                                                                        ^
            //    |                                                                        |
            //   EDGE: 1st full group                                       EDGE: last full group
            //   in the whole TB                                                  in the whole TB
            //
            //   full      = every "full" box in each CB                 (numFullGrps)
            //   edge      = ONLY the very first + very last full box    (numEdgeGrps = 2)
            //   terminal  = every CB's own trailing "term" box          (numTermGrps)
            //   fragment  = the cbFragmentWords words per CB            (numFragGrps)
            //               absent when numCbWords % WORDS_PER_GRP == 0
            //
            //   interior  = full MINUS the 2 edge boxes                 (numInteriorGrps)
            //   irregular = terminal (all CBs) + edge (2) + fragment (all CBs)
            //             = numTermGrps + numEdgeGrps + numFragGrps  (numIrregGrps)
            //
            // Output is d_code_blocks (desc.d_codeBlocks), in which a CB occupies numCbWords words.
            // numCbWords is not always a whole number of groups:
            //   cbFragmentWords = numCbWords % WORDS_PER_GRP is 0 or 2 on the aligned TB path.
            // For cbFragmentWords = 2, the output layout is:
            //   even CB: [full][full]...[term][frag]
            //   odd CB:  [frag][full][full]...[term]
            // Each full/term group occupies 4 words; frag occupies 2 words.
            //
            uint8_t* __restrict__ partitionedOutput = desc.d_codeBlocks + tbParams.crcOutputWordOffset * sizeof(uint32_t);
            uint32_t* __restrict__ partitionedOutputWords = reinterpret_cast<uint32_t*>(partitionedOutput);

            const uint32_t cbFragmentWords = numCbWords % WORDS_PER_GRP;

            const uint32_t numGrpsPerCb = numCbWords / WORDS_PER_GRP;
            const uint32_t cbFragBytes = cbFragmentWords * sizeof(uint32_t);
            const uint32_t numFullGrpsPerCb =
                (numCbDataBytes > cbFragBytes) ? ((numCbDataBytes - cbFragBytes) / BYTES_PER_GRP) : 0;
            const uint32_t numTermGrpsPerCb = numGrpsPerCb - numFullGrpsPerCb;

            const uint32_t numFullGrps = tbParams.num_CBs * numFullGrpsPerCb;
            const uint32_t numTermGrps = tbParams.num_CBs * numTermGrpsPerCb;
            const uint32_t numFragGrps = (cbFragmentWords != 0) ? tbParams.num_CBs : 0;
            const uint32_t numEdgeGrps = (numFullGrps >= 2) ? 2 : 0;
            const uint32_t numIrregGrps = numTermGrps + numEdgeGrps + numFragGrps;
            const uint32_t numInteriorGrps = numFullGrps - numEdgeGrps;

            const uint32_t tileCount = gridDim.x;
            const uint32_t interiorCapacity = (tileCount > 0) ? (tileCount - 1) * blockDim.x : 0;

            // "partitionEligible":
            // - if true: aligned path in TB kernel.
            // - if false: fallback path (slower) in TB kernel.
            // - The TB kernel's aligned/fallback choice is independent of the CB kernel's aligned/general choice.
            //
            // The first condition "(numCbWords % 2 == 0)" is satisfied, for example, at:
            // - BG1 & BG2, Zc values {64, 128, 192, 256, 288, 320, 352, 384}.
            // - BG1, smaller Zc values {5, 11, 22, 28, 40, 52, 104} because numCbWords is ceil(K/32).
            // - BG2, some small Zc values depending on Kb = {6, 8, 9, 10}.
            //
            const bool partitionEligible = isPdschTbPartitionEligible(
                numCbWords, numTermGrpsPerCb, numEdgeGrps, numInteriorGrps,
                interiorCapacity, partitionedOutputWords);

            if(partitionEligible) {
                // Rank-0 CTA handles all irregular groups for this TB.
                if(tileRank == 0) {
                    for(uint32_t irregularRank = threadIdx.x; irregularRank < numIrregGrps;
                        irregularRank += blockDim.x) {
                        // map irregularRank to one of three irregular kinds:
                        // - terminal groups
                        // - the 2 edge groups
                        // - 1 fragment per CB
                        // All three are described by the following fields.
                        uint32_t cbId = 0;
                        uint32_t cbWordInCb = 0;
                        uint32_t numWordsToStore = WORDS_PER_GRP;
                        if(irregularRank < numTermGrps) {
                            cbId = irregularRank / numTermGrpsPerCb;
                            const uint32_t cbGroupId = numFullGrpsPerCb + irregularRank - cbId * numTermGrpsPerCb;
                            cbWordInCb = cbLeadInWords(cbId, cbFragmentWords) + cbGroupId * WORDS_PER_GRP;
                        } else if(irregularRank < (numTermGrps + numEdgeGrps)) {
                            const uint32_t edgeRank = irregularRank - numTermGrps;
                            const uint32_t fullGrpId = (edgeRank == 0) ? 0 : (numFullGrps - 1);
                            cbId = fullGrpId / numFullGrpsPerCb;
                            const uint32_t cbGroupId = fullGrpId - cbId * numFullGrpsPerCb;
                            cbWordInCb = cbLeadInWords(cbId, cbFragmentWords) + cbGroupId * WORDS_PER_GRP;
                        } else {
                            // Fragment location: first 2 words of odd CBs, last 2 words of even CBs.
                            cbId = irregularRank - numTermGrps - numEdgeGrps;
                            cbWordInCb = (cbId & 1u) ? 0 : (numGrpsPerCb * WORDS_PER_GRP);
                            numWordsToStore = cbFragmentWords;
                        }

                        const uint32_t cbByteOffset = cbWordInCb * sizeof(uint32_t);
                        const uint32_t srcByteOffset = cbId * numCbDataBytes + cbByteOffset;
                        const uint4 raw = loadDirectInputRawGroupWithBoundaryCheck(
                            directInputTbAddr, srcByteOffset, cbByteOffset, numCbDataBytes, tbParams.tbSize);

                        const uint4 prepared = prepareRawGroup(raw);
                        const uint32_t outputWordOffset = cbId * numCbWords + cbWordInCb;
                        if(numWordsToStore == WORDS_PER_GRP) {
                            *reinterpret_cast<uint4*>(partitionedOutputWords + outputWordOffset) = prepared;
                        } else {
                            *reinterpret_cast<uint2*>(partitionedOutputWords + outputWordOffset) =
                                make_uint2(prepared.x, prepared.y);
                        }

                        if(foldTbFromSegments) {
#pragma unroll
                            for(uint32_t word = 0; word < WORDS_PER_GRP; ++word) {
                                const uint32_t offset = cbByteOffset + word * sizeof(uint32_t);
                                const uint32_t numValidBytes =
                                    ((word >= numWordsToStore) || (offset >= numCbDataBytes))
                                        ? 0
                                        : ((numCbDataBytes - offset < sizeof(uint32_t))
                                               ? (numCbDataBytes - offset)
                                               : sizeof(uint32_t));
                                const uint32_t preparedWord =
                                    (word == 0)
                                        ? prepared.x
                                        : ((word == 1)
                                               ? prepared.y
                                               : ((word == 2) ? prepared.z : prepared.w));
                                tbProduct ^= preparedSegmentWordCRC24AProduct(
                                    preparedWord, cbId * numCbDataBytes + offset,
                                    numValidBytes, numTbShiftBytes, numTbWords);
                            }
                        }
                    }
                } else {
                    const uint32_t interiorRank = (tileRank - 1) * blockDim.x + threadIdx.x;
                    if(interiorRank < numInteriorGrps) {
                        // +1 skips fullGrpId 0; numInteriorGrps excludes the last one.
                        // Both TB edges are absent from this path.
                        const uint32_t fullGrpId = interiorRank + 1;
                        const uint32_t cbId = fullGrpId / numFullGrpsPerCb;
                        const uint32_t cbGroupId = fullGrpId - cbId * numFullGrpsPerCb;
                        const uint32_t cbWordInCb = cbLeadInWords(cbId, cbFragmentWords) + cbGroupId * WORDS_PER_GRP;
                        const uint32_t cbByteOffset = cbWordInCb * sizeof(uint32_t);
                        const uint32_t srcByteOffset = cbId * numCbDataBytes + cbByteOffset;
                        // Last interior group may straddle the TB end
                        const bool wideSpanFits = ((srcByteOffset + 2 * BYTES_PER_GRP) <= tbParams.tbSize);
                        const uint4 raw =
                            wideSpanFits
                                ? loadDirectInputRawInteriorGroup(directInputTbAddr + srcByteOffset)
                                : loadDirectInputRawGroupWithBoundaryCheck(
                                      directInputTbAddr, srcByteOffset, cbByteOffset,
                                      numCbDataBytes, tbParams.tbSize);
                        if(foldTbFromSegments) {
                            tbProduct = rawCRC24AInteriorGroup4Product(raw, srcByteOffset, numTbShiftBytes, numTbWords);
                        }

                        const uint4 prepared = prepareRawGroup(raw);
                        const uint32_t outputWordOffset = cbId * numCbWords + cbWordInCb;
                        *reinterpret_cast<uint4*>(partitionedOutputWords + outputWordOffset) = prepared;
                    }
                }

                if(foldTbFromSegments) {
                    const uint64_t tileTbProduct = xorReductionRawProducts(tbProduct, shmemBuf);
                    if(threadIdx.x == 0) {
                        uint32_t tbCrc = reduceCRC24AProduct(tileTbProduct);
                        tbCrc = __brev(tbCrc) >> 8;
                        atomicXor(&outputTBCRCs[tbId], tbCrc);
                    }
                }
                return; // TB kernel aligned path exit
            }
        }
    }
#endif

    // fallback path: 4 words per thread.
    //
    // Five cases decide how CB CRC-byte positions and padding are zero-initialized (preparedWords[] is a uint32_t[4], zero-initialized).
    // Each case does one of:
    //   - implicit (cases 2, 4, and part of case 3): never write that word, relying on preparedWords[]'s zero-init.
    //   - explicit (cases 5, and part of case 3): mask or bounds-check it, forcing a zero.
    //
    //   +----+-----------------------------------------+-------------------------------------+
    //   |Case|                Condition                |         CRC/padding handling        |
    //   +----+-----------------------------------------+-------------------------------------+
    //   | 1  |            vectorLoad (clean)           |   N/A - never reaches CRC/padding   | <== hit by most of threads
    //   | 2  |            terminalDataGroup            |      implicit zero (unwritten)      | <== 2nd frequent hit
    //   | 3  |      crossesCbBoundary, carriesData     |      mixed:                         |
    //   |    |                                         |   touched word(s) explicit          |
    //   |    |                                         |   skipped word(s) implicit zero     |
    //   | 4  | crossesCbBoundary, !carriesData, vector |      implicit zero (unwritten)      |
    //   | 5  | crossesCbBoundary, !carriesData, scalar |   explicit (loadBitRevSegmentWord)  |
    //   +----+-----------------------------------------+-------------------------------------+
    //
    // Terms:
    //   - CB k is current CB; CB k+1 is next CB.
    //   - crossesCbBoundary: this thread's 4-word window straddles a CB boundary.
    //   - carriesData: CB k still has real data left at this thread's 4-word window.
    //   - touched / skipped: see the "switch" statement below for details.
    //   - vector: CB k+1's prefix loaded via one wide uint4 load.
    //   - scalar: the final per-word fallback.
    if(producesAlignedBitRevBuffer) {
        uint8_t* __restrict__ segmentedOutput = desc.d_codeBlocks + tbParams.crcOutputWordOffset * sizeof(uint32_t);
        uint32_t* __restrict__ segmentedOutputWords = reinterpret_cast<uint32_t*>(segmentedOutput);
        const uint32_t numTotalOutputWords = tbParams.num_CBs * numCbWords;
        uint32_t preparedWords[PDSCH_TB_WORDS_PER_THREAD] = {};
        const bool fullOutputGroup = (startWordIdInTile + PDSCH_TB_WORDS_PER_THREAD) <= numTotalOutputWords;

        if(startWordIdInTile < numTotalOutputWords) {
            const uint32_t cbId = startWordIdInTile / numCbWords;            
            const uint32_t tailStartWordId = startWordIdInTile - cbId * numCbWords;
            const uint32_t srcByteOffset = cbId * numCbDataBytes + tailStartWordId * sizeof(uint32_t);

            // A vector load must stay within one CB's data and within the TB. Misaligned groups are reconstructed from two aligned loads.
            const bool fullSourceGroup =
                ((tailStartWordId + PDSCH_TB_WORDS_PER_THREAD) <= numCbWords) &&
                ((tailStartWordId * sizeof(uint32_t) + BYTES_PER_GRP) <= numCbDataBytes) &&
                ((srcByteOffset + BYTES_PER_GRP) <= tbParams.tbSize);
            uint4 raw;
            const bool vectorLoad = fullSourceGroup && 
                loadDirectInputRawGroupWide(directInputTbAddr, srcByteOffset, tbParams.tbSize, raw);

            if(vectorLoad) {
                // case 1 (cleanest): no crc, no padding
                const uint4 prepared = prepareRawGroup(raw);
                preparedWords[0] = prepared.x;
                preparedWords[1] = prepared.y;
                preparedWords[2] = prepared.z;
                preparedWords[3] = prepared.w;
            } else {
                // Operation:
                //   Split one thread's 4-word window across a CB boundary, filling in only the parts that are real data,
                //   and leaving everything else at zero.
                //
                // Input:
                //   CB k, in bytes ("directInputTbAddr"). CBs are packed with no gap: CB k's data ends exactly at numCbDataBytes.
                //
                //   +------------------+--------------------------+-------------------+
                //   |  earlier bytes   |      tail data bytes     |  CB k+1 data ...  |
                //   |  (multiple of 4) |                          |                   |
                //   +------------------+--------------------------+-------------------+
                //                      |<--- boundaryRaw (16 bytes) --->|  (start of boundaryRaw is not necessarily 4byte-aligned)
                //
                //   - numTailDataBytes: how many CB-k data bytes are left from tailStartByteOffset
                //     (start of "tail data bytes") to numCbDataBytes (where CB k+1 begins).                
                //   - Each CTA has at least one CB-to-CB transition since K_max = 8448 bits (264 words).
                //
                // Output: 
                //   CB k, in words 
                //   - In "partitionedOutputWords" on the aligned TB path, numCbWords total, data+CRC+padding;
                //   - In "segmentedOutputWords" if fallback path;
                //   - These two buffers point to the same addr, given different names to emphasize their different execution paths.
                //
                //   |<--------------------- CB k ---------------->|
                //   +------------------+--------------------------+-------------------+
                //   |  earlier words   |      boundary word(s)    |     CB k+1 ...    |
                //   |                  |    (1, 2, or 3 words)    |                   |
                //   +------------------+--------------------------+-------------------+
                //
                // boundaryRaw vs boundary words:                
                // - "boundaryRaw" is about input: one 16-byte load at tail start, no crc positions, no possible padding
                // - "boundary words" is about output: points to the same byte position as boundary raw, but including crc and possible padding
                //   - boundary words are the word(s) sitting right at the CB k / CB k+1 boundary, 
                //     where a single thread's fixed 4-word output window happens to straddle across into the next CB.
                //   - Only exists when numCbWords % 4 != 0 (otherwise: all 4 words are still inside CB k).
                //   
                // Note:
                // - Padding to each CB is to have #bytes in CB is a multiple of 4;
                // - Boundary word is introduced to ensure the 4-word/thread scheme work.                
                const uint32_t numBoundaryWords = numCbWords - tailStartWordId;
                const uint32_t tailStartByteOffset = tailStartWordId * sizeof(uint32_t);
                const uint32_t numTailDataBytes = (tailStartByteOffset < numCbDataBytes) ? (numCbDataBytes - tailStartByteOffset) : 0;
                const bool terminalDataGroup = fullOutputGroup &&
                    (tailStartWordId + PDSCH_TB_WORDS_PER_THREAD <= numCbWords) &&
                    (numTailDataBytes > 0) && (numTailDataBytes < BYTES_PER_GRP);
                if(terminalDataGroup) {
                    // case 2: skip writing for bytes beyond numAvailBytes, implicitly reserving CB CRC and zero-padding
                    const uint32_t numTbAvailBytes = (srcByteOffset < tbParams.tbSize) ? (tbParams.tbSize - srcByteOffset) : 0;
                    const uint32_t numAvailBytes = (numTailDataBytes < numTbAvailBytes) ? numTailDataBytes : numTbAvailBytes;
#pragma unroll
                    for(uint32_t word = 0; word < PDSCH_TB_WORDS_PER_THREAD; ++word) {
                        const uint32_t wordByteOffset = word * sizeof(uint32_t);
                        if(wordByteOffset < numAvailBytes) {                            
                            const uint32_t remaining = numAvailBytes - wordByteOffset;
                            const uint32_t valid = (remaining < sizeof(uint32_t)) ? remaining : sizeof(uint32_t);
                            const uint32_t rawWord = loadDirectInputRawPartialWord(directInputTbAddr, srcByteOffset + wordByteOffset, tbParams.tbSize, valid);
                            preparedWords[word] = bitRevInputWord(rawWord);
                        }
                    }
                } else {                    
                    const bool crossesCbBoundary = fullOutputGroup && (numBoundaryWords < PDSCH_TB_WORDS_PER_THREAD) && (cbId + 1 < tbParams.num_CBs);
                    const bool carriesData = crossesCbBoundary && (tailStartByteOffset < numCbDataBytes);
                    uint4 boundaryRaw;

                    // true means:
                    // - CB k still has real data left at this point, and
                    // - the 16-byte boundaryRaw load succeeded (stayed within the TB's bounds).
                    const bool vectorDataBoundary =
                        carriesData && loadDirectInputRawGroupWide(directInputTbAddr, srcByteOffset,
                                                                   tbParams.tbSize, boundaryRaw);

                    if(vectorDataBoundary) {
                        // case 3: a boundary word is touched by the switch below when its index < numDataWords,
                        // skipped entirely when numDataWords < numBoundaryWords.
                        
                        // Part 1: place data of CB(k), crc, padding into "preparedWords".
                        const uint32_t numDataWords = div_round_up<uint32_t>(numTailDataBytes, sizeof(uint32_t));
                        const uint4 currentBitRev = prepareRawGroup(boundaryRaw);
                        switch(numDataWords) {
                        case 3:
                            preparedWords[2] = currentBitRev.z;
                            [[fallthrough]];
                        case 2:
                            preparedWords[1] = currentBitRev.y;
                            [[fallthrough]];
                        default:
                            preparedWords[0] = currentBitRev.x;
                            break;
                        }
                        const uint32_t numPartialBytes = numTailDataBytes & (sizeof(uint32_t) - 1);
                        if(numPartialBytes != 0) {
                            const uint32_t partialMask = (1u << (numPartialBytes * 8)) - 1u;
                            switch(numDataWords) {
                            case 3:
                                preparedWords[2] &= partialMask;
                                break;
                            case 2:
                                preparedWords[1] &= partialMask;
                                break;
                            default:
                                preparedWords[0] &= partialMask;
                                break;
                            }
                        }

                        // Part 2: place data of CB(k+1) into "preparedWords":
                        // 1) "realignUint4Pair" concatenates a 16-byte "boundaryRaw" and a 16-byte "zeros", 
                        //    and then extract 16-byte starting at offset numTailDataBytes, which points to 1st byte in next CB
                        // 2) "prepareRawGroup" bit-reverses each byte in "nextRaw" to have "nextBitRev"
                        // 3) The switch selects valid words in "nextBitRev", ignoring the zero tail:
                        //   numBoundaryWords | preparedWords filled | nextBitRev words read
                        //  ------------------|-----------------------|------------------------
                        //         1          | [1], [2], [3]         | .x, .y, .z  (all real)
                        //         2          | [2], [3]              | .x, .y      (all real)
                        //         3          | [3]                   | .x          (all real)
                        const uint4 zeros = make_uint4(0, 0, 0, 0);
                        const uint4 nextRaw = realignUint4Pair(boundaryRaw, zeros, numTailDataBytes);
                        const uint4 nextBitRev = prepareRawGroup(nextRaw);
                        switch(numBoundaryWords)
                        {
                        case 1:
                            preparedWords[1] = nextBitRev.x;
                            preparedWords[2] = nextBitRev.y;
                            preparedWords[3] = nextBitRev.z;
                            break;
                        case 2:
                            preparedWords[2] = nextBitRev.x;
                            preparedWords[3] = nextBitRev.y;
                            break;
                        default:
                            preparedWords[3] = nextBitRev.x;
                            break;
                        }
                    } else {

                        // When CB(k) contributes only zero padding, load CB(k+1)'s first 4 words directly
                        const bool crossesPaddingBoundary = crossesCbBoundary && !carriesData && (numCbDataBytes >= BYTES_PER_GRP);
                        uint4 nextRaw;
                        const bool vectorPaddingBoundary = crossesPaddingBoundary &&
                            loadDirectInputRawGroupWide(directInputTbAddr, (cbId + 1) * numCbDataBytes, tbParams.tbSize, nextRaw);
                        if(vectorPaddingBoundary) {
                            // case 4:
                            const uint4 nextBitRev = prepareRawGroup(nextRaw);
                            switch(numBoundaryWords) {
                            case 1:
                                preparedWords[1] = nextBitRev.x;
                                preparedWords[2] = nextBitRev.y;
                                preparedWords[3] = nextBitRev.z;
                                break;
                            case 2:
                                preparedWords[2] = nextBitRev.x;
                                preparedWords[3] = nextBitRev.y;
                                break;
                            default:
                                preparedWords[3] = nextBitRev.x;
                                break;
                            }
                        } else {
                            // case 5:
#pragma unroll
                            for(uint32_t word = 0; word < PDSCH_TB_WORDS_PER_THREAD; ++word) {
                                const uint32_t outputWordOffset = startWordIdInTile + word;
                                if(outputWordOffset < numTotalOutputWords) {
                                    const uint32_t cbId = outputWordOffset / numCbWords;
                                    const uint32_t cbWordId = outputWordOffset - cbId * numCbWords;
                                    preparedWords[word] = loadBitRevSegmentWord(directInputTbAddr, tbParams.tbSize, cbId, cbWordId, numCbDataBytes);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Store: one aligned 16B write of preparedWords[], or a scalar per-word write.
        if(fullOutputGroup && ((reinterpret_cast<uintptr_t>(segmentedOutputWords + startWordIdInTile) & (BYTES_PER_GRP - 1)) == 0)) {
            *reinterpret_cast<uint4*>(segmentedOutputWords + startWordIdInTile) =
                make_uint4(preparedWords[0], preparedWords[1], preparedWords[2], preparedWords[3]);
        } else {
#pragma unroll
            for(uint32_t word = 0; word < PDSCH_TB_WORDS_PER_THREAD; ++word) {
                if(startWordIdInTile + word < numTotalOutputWords) {
                    segmentedOutputWords[startWordIdInTile + word] = preparedWords[word];
                }
            }
        }

        // Fold: independently derive each word's valid-byte count from cbByteOffset vs numCbDataBytes,
        // then XOR its contribution into the running per-CB-segmented TB CRC (tbProduct).
#if CUPHY_CLMAD_AVAILABLE
#pragma unroll
        for(uint32_t word = 0; word < PDSCH_TB_WORDS_PER_THREAD; ++word) {
            const uint32_t outputWordOffset = startWordIdInTile + word;
            if(foldTbFromSegments && outputWordOffset < numTotalOutputWords) {
                const uint32_t cbId = outputWordOffset / numCbWords;
                const uint32_t cbWordId = outputWordOffset - cbId * numCbWords;
                const uint32_t cbByteOffset = cbWordId * sizeof(uint32_t);
                const uint32_t numValidBytes =
                    (cbByteOffset >= numCbDataBytes)
                        ? 0
                        : ((numCbDataBytes - cbByteOffset < sizeof(uint32_t)) ? (numCbDataBytes - cbByteOffset) : sizeof(uint32_t));
                tbProduct ^= preparedSegmentWordCRC24AProduct(preparedWords[word], cbId * numCbDataBytes + cbByteOffset, numValidBytes,
                                                                numTbShiftBytes, numTbWords);
            }
        }
#endif
    }

#if CUPHY_CLMAD_AVAILABLE
    if(foldTbFromSegments) {
        const uint64_t tileTbProduct = xorReductionRawProducts(tbProduct, shmemBuf);
        if(threadIdx.x == 0) {
            uint32_t tbCrc = reduceCRC24AProduct(tileTbProduct);
            tbCrc = __brev(tbCrc) >> 8;
            atomicXor(&outputTBCRCs[tbId], tbCrc);
        }
        return;
    }
#endif

    // Fallback: compute the TB CRC directly from raw input words (CLMAD unavailable, or foldTbFromSegments didn't return above).
    const bool computeTbCrc = (tbParams.num_CBs > 1) && (tbParams.testModel == 0);
    if(!computeTbCrc) {
        return;
    }

    const uint32_t inputWordBase = inputIsBitRev ? preparedWordBase : 0;
    const bool directRawInput = FromDirectInput ? true : (!inputIsBitRev && reverseBytes);
    const uint32_t shift = numTbShiftBytes * 8;
    uint32_t currentWords[PDSCH_TB_WORDS_PER_THREAD] = {};
    if(startWordIdInTile < numTbWords) {
        if(inputIsBitRev) {
#pragma unroll
            for(uint32_t word = 0; word < PDSCH_TB_WORDS_PER_THREAD; ++word) {
                if(startWordIdInTile + word < numTbWords) {
                    currentWords[word] = inputTBs[inputWordBase + startWordIdInTile + word];
                }
            }
        } else {
            const uint8_t* sourceAddress = directInputTbAddr + startWordIdInTile * sizeof(uint32_t);
            const bool vectorLoad = startWordIdInTile + PDSCH_TB_WORDS_PER_THREAD <= numTbWords &&
                                     startWordIdInTile * sizeof(uint32_t) + BYTES_PER_GRP <= tbParams.tbSize &&
                                     ((reinterpret_cast<uintptr_t>(sourceAddress) & (BYTES_PER_GRP - 1)) == 0);
            if(vectorLoad) {
                const uint4 raw = *reinterpret_cast<const uint4*>(sourceAddress);
                currentWords[0] = raw.x;
                currentWords[1] = raw.y;
                currentWords[2] = raw.z;
                currentWords[3] = raw.w;
            } else {
#pragma unroll
                for(uint32_t word = 0; word < PDSCH_TB_WORDS_PER_THREAD; ++word) {
                    if(startWordIdInTile + word < numTbWords) {
                        currentWords[word] = loadDirectInputRawWord(directInputTbAddr, (startWordIdInTile + word) * sizeof(uint32_t),
                                                                     tbParams.tbSize);
                    }
                }
            }
            if(!directRawInput) {
#pragma unroll
                for(uint32_t word = 0; word < PDSCH_TB_WORDS_PER_THREAD; ++word) {
                    currentWords[word] = bitRevInputWord(currentWords[word]);
                }
            }
        }
    }

    uint32_t previousFirstWord = 0;
    if((shift != 0) && (startWordIdInTile != 0) && (startWordIdInTile < numTbWords)) {
        previousFirstWord =
            inputIsBitRev
                ? inputTBs[inputWordBase + startWordIdInTile - 1]
                : (directRawInput
                       ? loadDirectInputRawWord(directInputTbAddr, (startWordIdInTile - 1) * sizeof(uint32_t), tbParams.tbSize)
                       : loadBitRevInputWord(directInputTbAddr, (startWordIdInTile - 1) * sizeof(uint32_t), tbParams.tbSize));
    }

    const int positionBase = G_CRC_24_A_P_LUT_SIZE - numTbWords + 1;
#if CUPHY_CLMAD_AVAILABLE
    uint64_t rawCrcProduct = 0;
#else
    uint32_t crc = 0;
#endif

#pragma unroll
    for(uint32_t word = 0; word < PDSCH_TB_WORDS_PER_THREAD; ++word) {
        const uint32_t wordIdx = startWordIdInTile + word;
        if(wordIdx >= numTbWords) {
            continue;
        }
        const uint32_t previous = (word == 0) ? previousFirstWord : currentWords[word - 1];
        uint32_t inVal = (shift == 0) ? currentWords[word] : __funnelshift_r(previous, currentWords[word], 32 - shift);
        if(reverseBytes && inputIsBitRev) {
            inVal = __brev(inVal);
            inVal = swap<32>(inVal);
        }
        uint32_t position;
        if(wordIdx == numTbWords - 1) {
            inVal <<= LARGE_L_BITS;
#if CUPHY_CLMAD_AVAILABLE
            position = cuphy_clmad::gcrc24aastrX;
#else
            position = 1;
#endif
        } else {
#if CUPHY_CLMAD_AVAILABLE
            position = G_CRC_24_A_X24_P_LUT[positionBase + wordIdx];
#else
            position = G_CRC_24_A_P_LUT[positionBase + wordIdx];
#endif
        }
#if CUPHY_CLMAD_AVAILABLE
        rawCrcProduct ^= rawWordProduct(inVal, position);
#else
        crc ^= mulModCRCPolyLUT<uint32_t, LARGE_L_BITS>(inVal, position, G_CRC_24_A_256_LUT, *POLY_A);
#endif
    }

#if CUPHY_CLMAD_AVAILABLE
    const uint64_t ctaCrcProduct = xorReductionRawProducts(rawCrcProduct, shmemBuf);
    uint32_t crc = 0;
    if(threadIdx.x == 0) {
        crc = reduceCRC24AProduct(ctaCrcProduct);
    }
#else
    crc = xorReductionWarpShared<uint32_t>(crc, shmemBuf);
#endif

    // reduction
    if(threadIdx.x == 0) {
        if(reverseBytes) { //FIXME might not be related to reverseBytes
            crc = __brev(crc) >> 8;
        }

        // Per-TB CRC needs to be atomically updated for every TB.
        //Separate TB-CRCs are used by CB kernel.
        atomicXor(&outputTBCRCs[tbId], crc);
    }
}

} // namespace crc

// Setup behind cuphySetupCrcEncode:
// validates args, fills crcEncodeDescr_t, builds the 2-kernel (TBkernel + CB kernel) launch config
static cuphyStatus_t setupCrcEncodeImpl(cuphyCrcEncodeLaunchConfig_t crcEncodeLaunchConfig,
                                        uint32_t*                    d_cbCRCs,
                                        uint32_t*                    d_tbCRCs,
                                        const uint32_t*              d_inputTransportBlocks,
                                        uint8_t*                     d_codeBlocks,
                                        const PdschPerTbParams*      d_tbPrmsArray,
                                        uint32_t                     nTBs,
                                        uint32_t                     maxNCBsPerTB,
                                        uint32_t                     maxTBByteSize,
                                        uint8_t                      reverseBytes,
                                        uint8_t                      codeBlocksOnly,
                                        void*                        cpu_desc,
                                        void*                        gpu_desc,
                                        uint8_t                      enable_desc_async_copy,
                                        cudaStream_t                 strm,
                                        bool                         inputIsBitRev)
{
    if(d_tbCRCs == nullptr)
    {
        NVLOGE_FMT(NVLOG_PDSCH, AERIAL_CUPHY_EVENT, "{}: d_tbCRCs is equal to nullptr", __FUNCTION__);
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }

    if(inputIsBitRev && (d_inputTransportBlocks == nullptr))
    {
        NVLOGE_FMT(NVLOG_PDSCH, AERIAL_CUPHY_EVENT, "{}: d_inputTransportBlocks is equal to nullptr", __FUNCTION__);
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }

    if(d_codeBlocks == nullptr)
    {
        NVLOGE_FMT(NVLOG_PDSCH, AERIAL_CUPHY_EVENT, "{}: d_codeBlocks is equal to nullptr", __FUNCTION__);
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }

    if(d_tbPrmsArray == nullptr)
    {
        NVLOGE_FMT(NVLOG_PDSCH, AERIAL_CUPHY_EVENT, "{}: d_tbPrmsArray is equal to nullptr", __FUNCTION__);
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }

    if(cpu_desc == nullptr)
    {
        NVLOGE_FMT(NVLOG_PDSCH, AERIAL_CUPHY_EVENT, "{}: cpu_desc is equal to nullptr", __FUNCTION__);
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }

    if(gpu_desc == nullptr)
    {
        NVLOGE_FMT(NVLOG_PDSCH, AERIAL_CUPHY_EVENT, "{}: gpu_desc is equal to nullptr", __FUNCTION__);
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }

    if(nTBs > PDSCH_MAX_UES_PER_CELL_GROUP) //FIXME Increase limit when grouping - maybe pass a batching param
    {
        NVLOGE_FMT(NVLOG_PDSCH, AERIAL_CUPHY_EVENT, "{}: Maximum number of Transport Blocks supported is {}", __FUNCTION__, PDSCH_MAX_UES_PER_CELL_GROUP);
        return CUPHY_STATUS_NOT_SUPPORTED; // As this limit might change in the future, return a NOT SUPPORTED error
    }

    if(maxNCBsPerTB > MAX_N_CBS_PER_TB_SUPPORTED)
    {
        NVLOGE_FMT(NVLOG_PDSCH, AERIAL_CUPHY_EVENT, "{}: Maximum number of Code Blocks per Transport Block supported is {}", __FUNCTION__, MAX_N_CBS_PER_TB_SUPPORTED);
        return CUPHY_STATUS_NOT_SUPPORTED;
    }

    if(maxTBByteSize > MAX_BYTES_PER_TRANSPORT_BLOCK)
    {
        NVLOGE_FMT(NVLOG_PDSCH, AERIAL_CUPHY_EVENT, "{}: Transport Block size = {}. Maximum Transport Block size in bytes supported is {}", __FUNCTION__, maxTBByteSize, MAX_BYTES_PER_TRANSPORT_BLOCK);
        return CUPHY_STATUS_NOT_SUPPORTED;
    }

    // All 2 kernels will share the same descriptor as kernel argument
    crcEncodeLaunchConfig->m_kernelArgs[0]                    = cpu_desc;
    crcEncodeLaunchConfig->m_kernelNodeParams[0].extra        = nullptr;
    crcEncodeLaunchConfig->m_kernelNodeParams[0].kernelParams = &(crcEncodeLaunchConfig->m_kernelArgs[0]);

    crcEncodeLaunchConfig->m_kernelNodeParams[1].extra        = nullptr;
    crcEncodeLaunchConfig->m_kernelNodeParams[1].kernelParams = &(crcEncodeLaunchConfig->m_kernelArgs[0]);

    //Set up CPU descriptor. Assumes it has been pre-allocated.
    crcEncodeDescr_t& desc      = *(static_cast<crcEncodeDescr_t*>(cpu_desc));
    const bool useAlignedBitRevTbBuffer =
        !inputIsBitRev && (codeBlocksOnly == 0) && (d_cbCRCs == nullptr);
    desc.d_cbCRCs               = d_cbCRCs;
    desc.d_tbCRCs               = d_tbCRCs;
    desc.d_inputTransportBlocks = d_inputTransportBlocks;
    desc.d_codeBlocks           = d_codeBlocks;
    desc.d_tbPrmsArray          = d_tbPrmsArray;
    desc.reverseBytes           = (reverseBytes == 1);
    desc.inputIsBitRev        = inputIsBitRev;
    desc.codeBlocksOnly         = (codeBlocksOnly != 0);
    desc.useAlignedBitRevTbBuffer         = useAlignedBitRevTbBuffer;

    // Optional descriptor copy to GPU memory
    // When running as part of a pipeline, it's better to do a single copy of all descriptors in the pipeline,
    // so the code below won't be exercised. The pipeline will also memset the TB-CRCs as needed.
    if(enable_desc_async_copy)
    {
        CUDA_CHECK(cudaMemcpyAsync(gpu_desc, cpu_desc, sizeof(crcEncodeDescr_t), cudaMemcpyHostToDevice, strm));
        if(!codeBlocksOnly)
        {
            CUDA_CHECK(cudaMemsetAsync(d_tbCRCs, 0, sizeof(uint32_t) * nTBs, strm));
        }
    }
    crcEncodeLaunchConfig->m_desc = static_cast<crcEncodeDescr_t*>(cpu_desc);

    // Every build combination (all targeted architectures are SM 8.0 or newer):
    //   A  CLMAD on, CUDA >= 13.3   -> alignedCb
    //   B  CUPHY_ENABLE_CLMAD=OFF   -> generalCb
    //   C  CUDA < 13.3              -> generalCb
    // Handling B and C is needed because alignedCb's body is CLMAD-only with no fallback:
    // dispatching to it when CUPHY_CLMAD_AVAILABLE is 0 runs an empty kernel and writes no CB CRCs.
#if CUPHY_CLMAD_BUILD_ENABLED
    const bool useAlignedCbKernel = useAlignedBitRevTbBuffer;
#else
    const bool useAlignedCbKernel = false;
#endif
    const uint32_t tbBlockDim = crc::PDSCH_TB_THREADS_PER_CTA;
    const uint32_t cbBlockDim =
        useAlignedCbKernel ? crc::PDSCH_ALIGNED_CB_THREADS_PER_CTA
                           : (useAlignedBitRevTbBuffer ? crc::WARP_SIZE
                                             : crc::PDSCH_GENERAL_CB_THREADS_PER_CTA);
    uint32_t       gridSizeCBX =
        useAlignedCbKernel
            ? (maxNCBsPerTB + crc::PDSCH_ALIGNED_CB_WARPS_PER_BLOCK - 1) /
                  crc::PDSCH_ALIGNED_CB_WARPS_PER_BLOCK
            : maxNCBsPerTB;
    uint32_t       gridSizeCBY = nTBs;
    dim3           gCBSize(gridSizeCBX, gridSizeCBY);
    uint32_t       tbSize = (maxTBByteSize + sizeof(uint32_t) - 1) / sizeof(uint32_t);

    constexpr uint32_t TB_WORDS_PER_TILE =
        crc::PDSCH_TB_THREADS_PER_CTA * crc::PDSCH_TB_WORDS_PER_THREAD;
    const uint32_t maxSegmentedWords = maxNCBsPerTB * crc::MAX_WORDS_PER_CODE_BLOCK;

    // +1 tile of slack, provably sufficient: 
    // - Theory: for any TB i, numFullGrpsPerCb_i <= 66 (numCbWords capped at MAX_WORDS_PER_CODE_BLOCK=264 words) and 
    //   C_i <= maxNCBsPerTB (M) by definition, so numInteriorGrps_i <= 66M - 2. 
    //   The "interiorCapacity" with 0 extra tiles >= 66M - 128, so the worst-case shortfall is <= 126 groups, 
    //   which is  always less than one tile's 128. 
    // - Simulation: A 1000-sample randomized heterogeneous multi-UE sweep (273 PRB fully split, 8 layers/UE, MCS 27 table 2): 
    //   0 extra tiles violated interiorCapacity in 27.2% of samples (worst shortfall -62 groups); 
    //   +1 tile gave 0 violations.
    const uint32_t cbSegmentedGridSizeTBX =
        div_round_up<uint32_t>(maxSegmentedWords, TB_WORDS_PER_TILE) + 1;

    const uint32_t inputGridSizeTBX = div_round_up<uint32_t>(tbSize, TB_WORDS_PER_TILE);
    uint32_t gridSizeTBX = useAlignedBitRevTbBuffer ? std::max(inputGridSizeTBX, cbSegmentedGridSizeTBX) : inputGridSizeTBX;
    uint32_t gridSizeTBY = nTBs;
    dim3     gTBSize(gridSizeTBX, gridSizeTBY);

    // The producer carries only one raw TB product per lane.
    const uint32_t tbReductionWords =
        2 * (tbBlockDim / crc::WARP_SIZE);
    uint32_t shmem_size = sizeof(uint32_t) * tbReductionWords;

    cudaFunction_t TB_device_function, CB_device_function;

    // Select a producer whose source/layout flags are compile-time constants
    // for the direct PDSCH pipeline. The general specialization preserves all
    // prepared-input, code-block-only and reverse-byte variants. Resolve the
    // symbols on every setup because a launch configuration may legally move
    // between these source classes.
    const bool useDirectAlignedBitRevProducer =
        useAlignedBitRevTbBuffer && desc.reverseBytes;
    if(useDirectAlignedBitRevProducer)
    {
        {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&TB_device_function, reinterpret_cast<void*>(crc::crcDownlinkPdschTransportBlockKernel<true>)));}
    }
    else
    {
        {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&TB_device_function, reinterpret_cast<void*>(crc::crcDownlinkPdschTransportBlockKernel<false>)));}
    }
    if(useAlignedCbKernel)
    {
        {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&CB_device_function, reinterpret_cast<void*>(crc::crcDownlinkPdschAlignedCodeBlocksKernel)));}
    }
    else
    {
        {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&CB_device_function, reinterpret_cast<void*>(crc::crcDownlinkPdschCodeBlocksKernel)));}
    }

    crcEncodeLaunchConfig->m_kernelNodeParams[0].func = TB_device_function;
    crcEncodeLaunchConfig->m_kernelNodeParams[1].func = CB_device_function;

    // For crcDownlinkPdschTransportBlockKernel. Should be launched only if (!codeBlocksOnly)
    crcEncodeLaunchConfig->m_kernelNodeParams[0].blockDimX      = tbBlockDim;
    crcEncodeLaunchConfig->m_kernelNodeParams[0].blockDimY      = 1;
    crcEncodeLaunchConfig->m_kernelNodeParams[0].blockDimZ      = 1;
    crcEncodeLaunchConfig->m_kernelNodeParams[0].gridDimX       = gTBSize.x;
    crcEncodeLaunchConfig->m_kernelNodeParams[0].gridDimY       = gTBSize.y;
    crcEncodeLaunchConfig->m_kernelNodeParams[0].gridDimZ       = gTBSize.z;
    crcEncodeLaunchConfig->m_kernelNodeParams[0].sharedMemBytes = shmem_size;

    // For crcDownlinkPdschCodeBlocksKernel
    crcEncodeLaunchConfig->m_kernelNodeParams[1].blockDimX = cbBlockDim;
    crcEncodeLaunchConfig->m_kernelNodeParams[1].blockDimY = 1;
    crcEncodeLaunchConfig->m_kernelNodeParams[1].blockDimZ = 1;
    crcEncodeLaunchConfig->m_kernelNodeParams[1].gridDimX  = gCBSize.x;
    crcEncodeLaunchConfig->m_kernelNodeParams[1].gridDimY  = gCBSize.y;
    crcEncodeLaunchConfig->m_kernelNodeParams[1].gridDimZ  = gCBSize.z;
    // The PDSCH path consumes the per-CB segments directly.
    const uint32_t numStagedCbWords =
        useAlignedCbKernel ? 0 : (crc::MAX_WORDS_PER_CODE_BLOCK + 1);
    crcEncodeLaunchConfig->m_kernelNodeParams[1].sharedMemBytes =
        useAlignedCbKernel
            ? 0
            : (numStagedCbWords +
               2 * (cbBlockDim / crc::WARP_SIZE)) *
                  sizeof(uint32_t);

    return CUPHY_STATUS_SUCCESS;
}

cuphyStatus_t CUPHYWINAPI cuphySetupCrcEncode(cuphyCrcEncodeLaunchConfig_t crcEncodeLaunchConfig,
                                              uint32_t*                    d_cbCRCs,
                                              uint32_t*                    d_tbCRCs,
                                              const uint32_t*              d_inputTransportBlocks,
                                              uint8_t                      inputIsBitRev,
                                              uint8_t*                     d_codeBlocks,
                                              const PdschPerTbParams*      d_tbPrmsArray,
                                              uint32_t                     nTBs,
                                              uint32_t                     maxNCBsPerTB,
                                              uint32_t                     maxTBByteSize,
                                              uint8_t                      reverseBytes,
                                              uint8_t                      codeBlocksOnly,
                                              void*                        cpu_desc,
                                              void*                        gpu_desc,
                                              uint8_t                      enable_desc_async_copy,
                                              cudaStream_t                 strm)
{
    return setupCrcEncodeImpl(crcEncodeLaunchConfig,
                              d_cbCRCs,
                              d_tbCRCs,
                              d_inputTransportBlocks,
                              d_codeBlocks,
                              d_tbPrmsArray,
                              nTBs,
                              maxNCBsPerTB,
                              maxTBByteSize,
                              reverseBytes,
                              codeBlocksOnly,
                              cpu_desc,
                              gpu_desc,
                              enable_desc_async_copy,
                              strm,
                              inputIsBitRev != 0);
}

cuphyStatus_t cuphyCRCDecode(
    /* DEVICE MEMORY*/
    uint32_t*          d_outputCBCRCs,
    uint32_t*          d_outputTBCRCs,
    uint8_t*           d_outputTransportBlocks,
    const uint32_t*    d_inputCodeBlocks,
    const PerTbParams* d_tbPrmsArray,
    /* END DEVICE MEMORY*/
    uint32_t     nTBs,
    uint32_t     maxNCBsPerTB,  // Maximum number of code blocks per transport block for current launch
    uint32_t     maxTBByteSize, // Maximum size in bytes of transport block for current launch
    int          reverseBytes,
    int          timeIt,
    uint32_t     NRUNS,
    uint32_t     codeBlocksOnly, // Only compute CRC of code blocks. Skip transport block CRC computation
    cudaStream_t strm)
{
    if(!cuphy::is_aligned_for<PerTbParams>(d_tbPrmsArray))
    {
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }
    cuphyStatus_t status = crc::launch(
        d_outputCBCRCs,
        d_outputTBCRCs,
        d_outputTransportBlocks,
        d_inputCodeBlocks,
        d_tbPrmsArray,
        nTBs,
        maxNCBsPerTB,
        maxTBByteSize,
        reverseBytes,
        timeIt,
        NRUNS,
        codeBlocksOnly,
        strm);
    return status;
}

#if 1
//Support only BIT_FLIP
/* The prepare_crc_buffers kernel is part of PDSCH setup and it prepares the PDSCH input so it is in the format
   expected by the PDSCH CRC kernel(s): crcDownlinkPdschTransportBlockKernel (optional if TB-CRC provided) and crcDownlinkPdschCodeBlocksKernel.
   Currently the CRC kernel(s) expect the starting address of each transport block (TB) to be 32-bit aligned and to have some additional padding.
   They also require some bit manipulations. However, the PDSCH API only ensures that each TB is byte-aligned.

   There are two ways to do this processing without changing the cuPHY API or the CRC kernels:
   (a) perform H2D copies before calling the prepare_crc_buffers kernel and then have this kernel
   operate on (read) device memory directly or (b) have this kernel read host pinned memory directly.
   Option (a) needs multiple H2D copies when there are multiple cells in a cell group, as the TBs of each cell reside in separate buffers based on cuPHY API.
   Note that the number of H2D copies, which will be seralized, scales with the number of cells.

   Currently, pdsch_tx.cpp has a REVERT_TO_ASYNC_COPIES flag to determine if there will be H2D copies (set to 1, default) or not (set to 0).
   The kernel is exercised no matter the value of REVERT_TO_ASYNC_COPIES. If it's 1, then this kernel accesses device memory and does a form of D2D copy
   with extra processing. H2D copies, one per cell, are called before that. If it's 0, then this kernel accesses host pinned memory directly.

   Some preliminary PDSCH-only benchmarking had shown that avoiding the H2D copies was beneficial; the duration of the prepare_crc_buffers would "absorb"
   the H2D copies. However, when running PDSCH with PUSCH, H2D copies appeared to be better as the former resulted in dropped packets due to PCI-e pressure.

   The kernel has since been updated so each thread does one 32-bit read in the common case with some exceptions. The reduced number of requests
   can be beneficial irrespective the REVERT_TO_ASYNC_COPIES value.
   TODO: it is worth exploring whether setting REVERT_TO_ASYNC_COPIES to 0 after the kernel change performs better when PUSCH is also running.

   See prepare_crc_buffers_testing_mode for the variant that prepares only the TM ones and leaves the rest untouched.
*/
__global__ void prepare_crc_buffers(prepareCrcEncodeDescr_t* p_desc)
{
    prepareCrcEncodeDescr_t& desc = *p_desc;
    const uint32_t* __restrict__ d_inputOrigTBs = desc.d_inputOrigTBs;
    const PdschPerTbParams* __restrict__ cfg_workspace = desc.d_tbPrmsArray;

    uint32_t           TB_id     = blockIdx.y;
    const PdschPerTbParams* TB_params = &cfg_workspace[TB_id];
    uint32_t           tb_size   = TB_params->tbSize;
    uint32_t           tb_offset = TB_params->tbStartOffset; //might not be divisible by sizeof(uint32_t)
    const uint8_t* __restrict__    TB_addr   = (d_inputOrigTBs == nullptr) ? TB_params->tbStartAddr : ((uint8_t*)d_inputOrigTBs + tb_offset);
    const bool         not_in_testing_mode = (TB_params->testModel == 0);

    // For TBs in cells in testing mode, the input payload (bits from PN23 sequence) should be copied to a different output buffer,
    // the one used as input for the fused rate-matching and modulation kernel.
    uint32_t* d_inputTBs = not_in_testing_mode ? desc.d_inputTBs : desc.d_inputTBsTM;
    // The desc.offset array has valid values only for TM TBs
    uint32_t total_src_tb_offset = (TB_id == 0) ? 0 : (not_in_testing_mode ? cfg_workspace[TB_id-1].cumulativeTbSizePadding >> 2 : desc.offset[TB_id] >> 2);
    uint32_t tb_size_plus_padding_bytes =  TB_params->cumulativeTbSizePadding - ((TB_id == 0) ? 0 : cfg_workspace[TB_id-1].cumulativeTbSizePadding);
    uint32_t CB_element_offset = blockIdx.x * blockDim.x + threadIdx.x;

    int addr_modulo_4 = reinterpret_cast<uintptr_t>(TB_addr) & 0x3;
#if 0
    int  element_offset_general_case = (CB_element_offset < (tb_size >> 2)) ? 1 : 0;
#else
    //only relevant if addr_modulo_4 != 0. And there, there's a difference between cases where original tb_size % 4 == 0 and tb_size % 4 != 0.
    int  element_offset_general_case = (CB_element_offset < ((tb_size - addr_modulo_4 - (tb_size & 0x3))>> 2)) ? 1 : 0;
#endif
    int pred = 0;
    unsigned int match_mask = __match_all_sync(FULL_MASK, element_offset_general_case, &pred);

    if ((match_mask != 0) && (element_offset_general_case == 1)) {
        if (addr_modulo_4 == 0) {
            const uint32_t* ptr = (uint32_t*)TB_addr + CB_element_offset;
            uint32_t temp_value = *ptr;
            uint32_t value = __byte_perm(temp_value, 0, 0x0123); //preferable
            //uint32_t value = ((temp_value >> 24) & 0xFF) | ((temp_value >> 8) & 0xFF00) | ((temp_value << 8) & 0xFF0000) | ((temp_value << 24) & 0xFF000000);
            d_inputTBs[total_src_tb_offset + CB_element_offset] = __brev(value);
        } else {
            const uint32_t* ptr = (uint32_t*)(TB_addr + (CB_element_offset << 2) - addr_modulo_4);
            uint32_t temp_value = *ptr;
            uint32_t new_value  = __shfl_down_sync(FULL_MASK, temp_value, 1);
            if ((threadIdx.x % 32) == 31) {
                // The element_offset_general_case computation above has been updated to ensure all bytes of this uint32_t have been initialized.
                // Before this update, i.e., when code was: int  element_offset_general_case = (CB_element_offset < (tb_size >> 2)) ? 1 : 0;
                // the 32-bit value read below could contain uninitialized bytes which can trigger an initcheck error. Please note that these bytes were never actually used though.
                new_value = *(ptr + 1);
            }
            // perm_mask used should be 0x5670 or 0x6701 or 0x7012 for addr_modulo_4 equal to 1, 2 or 3 respectively.
            uint32_t perm_mask = (0x5670123 >> ((4 - addr_modulo_4)*4)) & 0xffff;
            uint32_t value = __byte_perm(new_value, temp_value, perm_mask);
            d_inputTBs[total_src_tb_offset + CB_element_offset] = __brev(value);
        }
    } else { // FIXME still byte reads in the first two clauses
        if(CB_element_offset < (tb_size >> 2)) // could be misaligned; still byte reads
        {
            const uint8_t* ptr = TB_addr + (CB_element_offset << 2);
            uint32_t value = 0;

            for(int byte_id = 0; byte_id < 4; byte_id++)
            {
                value |= (ptr[byte_id] << (3 - byte_id) * 8);
            }
            d_inputTBs[total_src_tb_offset + CB_element_offset] = __brev(value);
        }
        else if(CB_element_offset < div_round_up<uint32_t>(tb_size, 4)) //still byte reads
        {
            uint32_t value = 0;
            const uint8_t* ptr = TB_addr + (CB_element_offset << 2);
            for(int byte_id = 0; byte_id < (tb_size & 0x3U); byte_id++)
            {
                value |= (ptr[byte_id] << (3 - byte_id) * 8);
            }
            d_inputTBs[total_src_tb_offset + CB_element_offset] = __brev(value);
        }
        else if(CB_element_offset< tb_size_plus_padding_bytes >> 2) // just writes the padding; no reads
        {
            if (not_in_testing_mode) // No need for extra padding in TM as there won't be any CRC inserted
                d_inputTBs[total_src_tb_offset + CB_element_offset] = 0;
        }
    }
}

// KERNEL (not on the PDSCH fast path)
// Non-TM TBs return early (handled by TBkernel instead). TM TBs
// get bit-reversed and copied to their dedicated rate-matching input.
__global__ void prepare_crc_buffers_testing_mode(prepareCrcEncodeDescr_t* p_desc)
{
    prepareCrcEncodeDescr_t& desc = *p_desc;
    const uint32_t tbId = blockIdx.y;
    const PdschPerTbParams& tbParams = desc.d_tbPrmsArray[tbId];

    if(tbParams.testModel == 0)
    {
        return;
    }

    const uint8_t* tbAddr = (desc.d_inputOrigTBs == nullptr)
                                ? tbParams.tbStartAddr
                                : reinterpret_cast<const uint8_t*>(desc.d_inputOrigTBs) + tbParams.tbStartOffset;
    uint32_t* output = desc.d_inputTBsTM + (desc.offset[tbId] >> 2);
    const uint32_t num_words = div_round_up<uint32_t>(tbParams.tbSize, sizeof(uint32_t));

    for(uint32_t word = blockIdx.x * blockDim.x + threadIdx.x; word < num_words; word += blockDim.x * gridDim.x)
    {
        output[word] = crc::loadBitRevInputWord(tbAddr,
                                                  word * sizeof(uint32_t),
                                                  tbParams.tbSize);
    }
}
#else
__global__ void prepare_crc_buffers(const uint32_t* __restrict__ d_inputOrigTBs,
                                    uint32_t* d_inputTBs,
                                    const PdschPerTbParams* __restrict__ cfg_workspace)
{
    uint32_t           TB_id     = blockIdx.y;
    const PdschPerTbParams* TB_params = &cfg_workspace[TB_id];
    uint32_t           tb_size   = TB_params->tbSize;
    uint32_t           tb_offset = TB_params->tbStartOffset; //might not be divisible by sizeof(uint32_t)
    const uint8_t* __restrict__    TB_addr   = (d_inputOrigTBs == nullptr) ? TB_params->tbStartAddr : ((uint8_t*)d_inputOrigTBs + tb_offset);

    //temp. read value
    uint32_t total_src_tb_offset = 0;
    // todo read global offset
    for(int i = 0; i < TB_id; i++)
    {
        total_src_tb_offset += ((cfg_workspace[i].tbSize + cfg_workspace[i].paddingBytes) >> 2);
    }
    uint32_t CB_element_offset = blockIdx.x * blockDim.x + threadIdx.x;

    uint32_t value = 0;
#if BIT_FLIP
    if(CB_element_offset < (tb_size >> 2))
    {
        const uint8_t* ptr = TB_addr + (CB_element_offset << 2);
        for(int byte_id = 0; byte_id < 4; byte_id++)
        {
            value |= (ptr[byte_id] << (3 - byte_id) * 8);
        }
        d_inputTBs[total_src_tb_offset + CB_element_offset] = __brev(value);
    }
    else if(CB_element_offset < div_round_up<uint32_t>(tb_size, 4))
    {
        const uint8_t* ptr = TB_addr + (CB_element_offset << 2);
        for(int byte_id = 0; byte_id < (tb_size & 0x3U); byte_id++)
        {
            value |= (ptr[byte_id] << (3 - byte_id) * 8);
        }
        d_inputTBs[total_src_tb_offset + CB_element_offset] = __brev(value);
    }
    else if(CB_element_offset<(tb_size + TB_params->paddingBytes) >> 2)
    {
        d_inputTBs[total_src_tb_offset + CB_element_offset] = 0;
    }
#else
    if(CB_element_offset < (tb_size >> 2))
    {
        const uint8_t* ptr = TB_addr + (CB_element_offset << 2);
        for(int byte_id = 0; byte_id < 4; byte_id++)
        {
            value |= (ptr[byte_id] << byte_id * 8);
        }
        d_inputTBs[total_src_tb_offset + CB_element_offset] = value;
    }
    else if(CB_element_offset < div_round_up<uint32_t>(tb_size, 4))
    {
        const int8_t* ptr = TB_addr + (CB_element_offset << 2);
        for(int byte_id = 0; byte_id < (tb_size & 0x3U); byte_id++)
        {
            value |= (ptr[byte_id] << byte_id * 8);
        }
        d_inputTBs[total_src_tb_offset + CB_element_offset] = value;
    }
    else if(CB_element_offset<(tb_size + TB_params->paddingBytes)> > 2)
    {
        d_inputTBs[total_src_tb_offset + CB_element_offset] = 0;
    }
#endif
}
#endif

cuphyStatus_t cuphySetupPrepareCRCEncode(
    cuphyPrepareCrcEncodeLaunchConfig_t prepareCrcEncodeLaunchConfig,
    const uint32_t* d_inputOrigTBs, // Array containing input, if set to nullptr the d_tbPrmsArray->tbStartAddr (pinned host memory is used)
    uint32_t*       d_inputTBs,     // Array containing input after preparation
    uint32_t*       d_inputTBsTM,     // Array containing input after preparation for TBs of cells in testing mode

    const PdschPerTbParams* d_tbPrmsArray, // array of PerTbParams structs describing each input transport block
    uint32_t           nTBs,          // total number of input transport blocks
    uint32_t           maxNCBsPerTB,  // Maximum number of code blocks per transport block for current launch // FIXME not currently used
    uint32_t           maxTbSizeBytes,
    uint8_t            prepareTestModelTbsOnly, // non-zero: prepare only testModel != 0 TBs; zero: prepare all TBs
    void*              cpu_desc,
    void*              gpu_desc,
    uint8_t            enable_desc_async_copy,
    cudaStream_t       strm)
{
    // Need a sanity check here because prepare_crc_buffers_testing_mode writes every TM TB
    // through d_inputTBsTM without checking it.
    if(prepareTestModelTbsOnly && (d_inputTBsTM == nullptr))
    {
        NVLOGE_FMT(NVLOG_PDSCH, AERIAL_CUPHY_EVENT, "{}: d_inputTBsTM is equal to nullptr", __FUNCTION__);
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }

    prepareCrcEncodeLaunchConfig->m_kernelArgs[0] = &(prepareCrcEncodeLaunchConfig->m_desc);
    prepareCrcEncodeLaunchConfig->m_kernelNodeParams.extra = nullptr;
    prepareCrcEncodeLaunchConfig->m_kernelNodeParams.kernelParams = &(prepareCrcEncodeLaunchConfig->m_kernelArgs[0]);

    //Set up CPU descriptor. Assumes it has been pre-allocated.
    prepareCrcEncodeDescr_t& desc = *(static_cast<prepareCrcEncodeDescr_t*>(cpu_desc));
    desc.d_inputOrigTBs = d_inputOrigTBs;
    desc.d_inputTBs     = d_inputTBs;
    desc.d_inputTBsTM   = d_inputTBsTM;
    desc.d_tbPrmsArray  = d_tbPrmsArray;

    // Optional descriptor copy to GPU memory
    // When running as part of a pipeline, it's better to do a single copy of all descriptors in the pipeline.
    if (enable_desc_async_copy) {
        cudaError_t res = cudaMemcpyAsync(gpu_desc, cpu_desc, sizeof(prepareCrcEncodeDescr_t), cudaMemcpyHostToDevice, strm);
        if (res != cudaSuccess) {
            return CUPHY_STATUS_MEMCPY_ERROR;
        }
    }

    prepareCrcEncodeLaunchConfig->m_desc = static_cast<prepareCrcEncodeDescr_t*>(gpu_desc);

    cudaFunction_t prepare_crc_kernel_device_function;
    {
    MemtraceDisableScope md;
    cudaError_t res = prepareTestModelTbsOnly
                          ? cudaGetFuncBySymbol(&prepare_crc_kernel_device_function, reinterpret_cast<void*>(prepare_crc_buffers_testing_mode))
                          : cudaGetFuncBySymbol(&prepare_crc_kernel_device_function, reinterpret_cast<void*>(prepare_crc_buffers));
    if (res != cudaSuccess) { // Currently cudaGetFuncBySymbol only returns cudaSuccess.
        return CUPHY_STATUS_INTERNAL_ERROR;
    }
    }
    prepareCrcEncodeLaunchConfig->m_kernelNodeParams.func = prepare_crc_kernel_device_function;

    const uint32_t threads         = 256;
    // Per-TB padding (cumulativeTbSizePadding) is at most 6 bytes, so a padded TB spans at most
    // one uint32_t beyond the TB payload; prepare_crc_buffers must reach it to zero it.
    uint32_t       max_TB_elements = div_round_up<uint32_t>(maxTbSizeBytes, sizeof(uint32_t)) + 1;
    prepareCrcEncodeLaunchConfig->m_kernelNodeParams.blockDimX = threads;
    prepareCrcEncodeLaunchConfig->m_kernelNodeParams.blockDimY = 1;
    prepareCrcEncodeLaunchConfig->m_kernelNodeParams.blockDimZ = 1;
    prepareCrcEncodeLaunchConfig->m_kernelNodeParams.gridDimX = div_round_up<uint32_t>(max_TB_elements, threads);
    prepareCrcEncodeLaunchConfig->m_kernelNodeParams.gridDimY = nTBs;
    prepareCrcEncodeLaunchConfig->m_kernelNodeParams.gridDimZ = 1;
    prepareCrcEncodeLaunchConfig->m_kernelNodeParams.sharedMemBytes = 0;

    return CUPHY_STATUS_SUCCESS;
}


void puschRxCrcDecode::getDescrInfo(size_t& descrSizeBytes, size_t& descrAlignBytes)
{
    descrSizeBytes  = sizeof(puschRxCrcDecodeDescr_t);
    descrAlignBytes = alignof(puschRxCrcDecodeDescr_t);
}

void puschRxCrcDecode::init(int reverseBytes)
{
    m_reverseBytes = static_cast<bool>(reverseBytes);
    {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&m_cbCrcKernelFunc, reinterpret_cast<void*>(crc::crcUplinkPuschCodeBlocksKernel)));}
    {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&m_tbCrcKernelFunc, reinterpret_cast<void*>(crc::crcUplinkPuschTransportBlockKernel)));}
}

cuphyStatus_t puschRxCrcDecode::setup(uint16_t                          nSchUes,
                                       uint16_t*                         pSchUserIdxsCpu,
                                       uint32_t*                         pOutputCBCRCs,
                                       uint8_t*                          pOutputTBs,
                                       const uint32_t*                   pInputCodeBlocks,
                                       uint32_t*                         pOutputTBCRCs,
                                       const PerTbParams*                pTbPrmsCpu,
                                       const PerTbParams*                pTbPrmsGpu,
                                       void*                             pCpuDesc,
                                       void*                             pGpuDesc,
                                       uint8_t                           enableCpuToGpuDescrAsyncCpy,
                                       cuphyPuschRxCrcDecodeLaunchCfg_t* pCbCrcLaunchCfg,
                                       cuphyPuschRxCrcDecodeLaunchCfg_t* pTbCrcLaunchCfg,
                                       cudaStream_t                      strm)
{
    if(nSchUes > MAX_N_TBS_PER_CELL_GROUP_SUPPORTED) [[unlikely]]
    {
        NVLOGE_FMT(NVLOG_PUSCH,
                   AERIAL_CUPHY_EVENT,
                   "{}: nSchUes {} exceeds MAX_N_TBS_PER_CELL_GROUP_SUPPORTED {}",
                   __FUNCTION__,
                   nSchUes,
                   MAX_N_TBS_PER_CELL_GROUP_SUPPORTED);
        return CUPHY_STATUS_NOT_SUPPORTED;
    }

    // setup CPU descriptor
    puschRxCrcDecodeDescr_t& desc = *(static_cast<puschRxCrcDecodeDescr_t*>(pCpuDesc));

    desc.pOutputCBCRCs        = pOutputCBCRCs;
    desc.pOutputTBs           = pOutputTBs;
    desc.pInputCodeBlocks     = pInputCodeBlocks;
    desc.pOutputTBCRCs        = pOutputTBCRCs;
    desc.pTbPrmsArray         = pTbPrmsGpu;
    desc.reverseBytes         = m_reverseBytes;
    desc.usePrecomputedOffsets = true;

    // Because the kernel is now grid constant, we do not need to copy the descriptor to GPU memory

    // Setup Launch Geometry
    uint32_t nTbs               = nSchUes;
    uint32_t maxNCBsPerTB       = 0;
    uint32_t maxTBByteSize      = 0;
    uint32_t tbOutputByteOffset = 0;
    uint32_t precedingCbs      = 0;

    for(uint32_t i = 0; i < nTbs; ++i)
    {
        uint16_t ueIdx = pSchUserIdxsCpu[i];
        if(ueIdx >= MAX_N_TBS_PER_CELL_GROUP_SUPPORTED) [[unlikely]]
        {
            return CUPHY_STATUS_INVALID_ARGUMENT;
        }

        const PerTbParams& tbParams = pTbPrmsCpu[ueIdx];
        if(tbParams.num_CBs > MAX_N_CBS_PER_TB_SUPPORTED) [[unlikely]]
        {
            return CUPHY_STATUS_NOT_SUPPORTED;
        }

        if(tbParams.nDataBytes > MAX_BYTES_PER_TRANSPORT_BLOCK) [[unlikely]]
        {
            return CUPHY_STATUS_NOT_SUPPORTED;
        }

        desc.schUserIdxs[i] = ueIdx;
        desc.tbOutputByteOffsets[i] = tbOutputByteOffset;
        desc.precedingCodeBlocks[i] = precedingCbs;

        tbOutputByteOffset += tbParams.num_CBs * crc::puschCbOutputBytes(tbParams);
        tbOutputByteOffset += (sizeof(uint32_t) - tbOutputByteOffset % sizeof(uint32_t)) % sizeof(uint32_t);
        precedingCbs += tbParams.num_CBs;

        maxNCBsPerTB        = tbParams.num_CBs > maxNCBsPerTB ? tbParams.num_CBs : maxNCBsPerTB;
        maxTBByteSize       = tbParams.nDataBytes > maxTBByteSize ? tbParams.nDataBytes : maxTBByteSize;
    }

    uint32_t tbSize = (maxTBByteSize + sizeof(uint32_t) - 1) / sizeof(uint32_t);

    dim3 cbCrcGridDim(maxNCBsPerTB, nTbs, 1);
    dim3 cbCrcBlockDim(crc::GLOBAL_BLOCK_SIZE, 1, 1);

    // printf("CB CRC: grid (x y z) (%d %d %d), block (x y z) (%d %d %d)\n", cbCrcGridDim.x, cbCrcGridDim.y, cbCrcGridDim.z, cbCrcBlockDim.x, cbCrcBlockDim.y, cbCrcBlockDim.z);

    pCbCrcLaunchCfg->desc                                  = pGpuDesc;
    pCbCrcLaunchCfg->kernelArgs[0]                         = &desc;
    pCbCrcLaunchCfg->kernelNodeParamsDriver.gridDimX       = cbCrcGridDim.x;
    pCbCrcLaunchCfg->kernelNodeParamsDriver.gridDimY       = cbCrcGridDim.y;
    pCbCrcLaunchCfg->kernelNodeParamsDriver.gridDimZ       = cbCrcGridDim.z;
    pCbCrcLaunchCfg->kernelNodeParamsDriver.blockDimX      = cbCrcBlockDim.x;
    pCbCrcLaunchCfg->kernelNodeParamsDriver.blockDimY      = cbCrcBlockDim.y;
    pCbCrcLaunchCfg->kernelNodeParamsDriver.blockDimZ      = cbCrcBlockDim.z;
    pCbCrcLaunchCfg->kernelNodeParamsDriver.func           = m_cbCrcKernelFunc;
    pCbCrcLaunchCfg->kernelNodeParamsDriver.kernelParams   = &(pCbCrcLaunchCfg->kernelArgs[0]);
    pCbCrcLaunchCfg->kernelNodeParamsDriver.sharedMemBytes = sizeof(uint32_t) * crc::WARP_SIZE;
    pCbCrcLaunchCfg->kernelNodeParamsDriver.extra          = nullptr;

    dim3 tbCrcGridDim((tbSize + crc::GLOBAL_BLOCK_SIZE - 1) / crc::GLOBAL_BLOCK_SIZE, nTbs, 1);
    dim3 tbCrcBlockDim(crc::GLOBAL_BLOCK_SIZE, 1, 1);

    // printf("TB CRC: grid (x y z) (%d %d %d), block (x y z) (%d %d %d)\n", tbCrcGridDim.x, tbCrcGridDim.y, tbCrcGridDim.z, tbCrcBlockDim.x, tbCrcBlockDim.y, tbCrcBlockDim.z);

    pTbCrcLaunchCfg->desc                                  = pGpuDesc;
    pTbCrcLaunchCfg->kernelArgs[0]                         = &desc;
    pTbCrcLaunchCfg->kernelNodeParamsDriver.gridDimX       = tbCrcGridDim.x;
    pTbCrcLaunchCfg->kernelNodeParamsDriver.gridDimY       = tbCrcGridDim.y;
    pTbCrcLaunchCfg->kernelNodeParamsDriver.gridDimZ       = tbCrcGridDim.z;
    pTbCrcLaunchCfg->kernelNodeParamsDriver.blockDimX      = tbCrcBlockDim.x;
    pTbCrcLaunchCfg->kernelNodeParamsDriver.blockDimY      = tbCrcBlockDim.y;
    pTbCrcLaunchCfg->kernelNodeParamsDriver.blockDimZ      = tbCrcBlockDim.z;
    pTbCrcLaunchCfg->kernelNodeParamsDriver.func           = m_tbCrcKernelFunc;
    pTbCrcLaunchCfg->kernelNodeParamsDriver.kernelParams   = &(pTbCrcLaunchCfg->kernelArgs[0]);
    pTbCrcLaunchCfg->kernelNodeParamsDriver.sharedMemBytes = sizeof(uint32_t) * crc::WARP_SIZE;
    pTbCrcLaunchCfg->kernelNodeParamsDriver.extra          = nullptr;
    return CUPHY_STATUS_SUCCESS;
}
