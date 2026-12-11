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

// The direct CUDA engine of cumacAiranInference: a multilayer perceptron (airanMlp.h) in FP16 on tensor cores
// (mma.sync m16n8k16, FP32 accumulation; compute capability 8.0 or newer). Widths are padded to 16 with zero weights, so
// the padded activations stay zero. Weights are uploaded once. Two paths (CudaKernelPath):
//
//  * fused: one kernel per slot, one thread block per 16 rows. The block copies every layer's weights, bias and LayerNorm
//    parameters into shared memory with cp.async at its start (one commit group per layer, so later layers arrive while
//    earlier ones compute), converts its input rows to FP16 in shared memory, runs every layer on tensor cores with
//    ldmatrix operands and the activations in shared memory, computes a LayerNorm from the accumulators in registers,
//    writes the output tensor, and writes the result block (row status, argmax, header) as launchResultKernel() does. It
//    needs the weights, the parameters, two activation tiles and the row reductions to fit in the shared memory of one
//    block, and every layer at most FUSED_MAX_WIDTH wide. The kernel is instantiated per number of column-tile pairs a
//    warp holds, and the smallest instantiation that fits the model runs: small models run a small kernel.
//  * per-layer: a pack kernel converts the input tensor into a zero-padded FP16 activation buffer, then one kernel per
//    layer computes y = act(W x + b) for 16-row tiles and 8-column tiles (one warp each); the last layer writes the output
//    tensor. A layer with a LayerNorm writes W x + b in FP32 instead, and a second kernel (one warp per row) normalizes it
//    over the layer's width and applies the activation. Every ring entry has its own activations in device memory.

#include <algorithm>
#include <string>
#include <vector>

#include <cuda_fp16.h>

#include "airanEngine.h"
#include "airanLaunch.cuh"
#include "airanMlp.h"
#include "airanUtil.h"

namespace cumac_ml::airan {

namespace {

constexpr uint32_t PAD          = 16;  // row tile and padding of every width
constexpr uint32_t LAYER_WARPS  = 4;   // 8-column tiles per block
constexpr uint32_t NORM_WARPS   = 4;   // rows per block of the LayerNorm kernel
constexpr uint32_t PACK_THREADS = 256;

[[nodiscard]] constexpr uint32_t padded(uint32_t v) noexcept
{
    return (v + PAD - 1U) / PAD * PAD;
}

struct LayerArgs {
    const __half* x      = nullptr;  ///< [rowsPad, inPad]
    const __half* w      = nullptr;  ///< [outPad, inPad]
    const float*  bias   = nullptr;  ///< [outPad]
    __half*       y      = nullptr;  ///< [rowsPad, outPad]; nullptr for the last layer
    float*        z      = nullptr;  ///< [rowsPad, outPad]: W x + b of a layer with a LayerNorm (then y and out unused)
    void*         out    = nullptr;  ///< Last layer: the output tensor [rows, outWidth]
    uint32_t      outType    = 0;    ///< ScalarType of `out`
    uint32_t      rows       = 0;
    uint32_t      inPad      = 0;
    uint32_t      outPad     = 0;
    uint32_t      outWidth   = 0;
    uint32_t      activation = 0;    ///< Activation
};

struct NormArgs {
    const float* z     = nullptr;  ///< [rowsPad, outPad]
    const float* gamma = nullptr;  ///< [outPad]
    const float* beta  = nullptr;  ///< [outPad]
    __half*      y     = nullptr;  ///< [rowsPad, outPad]; nullptr for the last layer
    void*        out   = nullptr;  ///< Last layer: the output tensor [rows, outWidth]
    uint32_t     outType    = 0;
    uint32_t     rows       = 0;
    uint32_t     rowsPad    = 0;
    uint32_t     outPad     = 0;
    uint32_t     outWidth   = 0;   ///< the statistics run over these values of a row
    uint32_t     activation = 0;
};

__device__ __forceinline__ float activate(uint32_t activation, float x)
{
    if (activation == static_cast<uint32_t>(Activation::Relu)) {
        return fmaxf(x, 0.0F);
    }
    if (activation == static_cast<uint32_t>(Activation::Silu)) {
        return x / (1.0F + __expf(-x));
    }
    return x;
}

__device__ __forceinline__ uint32_t load2(const __half* p)
{
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ void storeOutput(void* out, uint32_t outType, uint64_t i, float v)
{
    if (outType == static_cast<uint32_t>(ScalarType::F16)) {
        static_cast<__half*>(out)[i] = __float2half_rn(v);
    } else {
        static_cast<float*>(out)[i] = v;
    }
}

__device__ __forceinline__ float warpSum(float v)
{
    for (uint32_t offset = 16; offset > 0; offset >>= 1U) {
        v += __shfl_xor_sync(0xFFFFFFFFU, v, static_cast<int>(offset));
    }
    return v;
}

__global__ void packKernel(const void* in, uint32_t inType, uint32_t rows, uint32_t width, __half* x, uint32_t rowsPad,
                           uint32_t inPad)
{
    const uint64_t total = static_cast<uint64_t>(rowsPad) * inPad;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
        const uint64_t r = i / inPad;
        const uint64_t k = i % inPad;
        __half         v = __float2half_rn(0.0F);
        if (r < rows && k < width) {
            const uint64_t src = r * width + k;
            v = inType == static_cast<uint32_t>(ScalarType::F16) ? static_cast<const __half*>(in)[src]
                                                                  : __float2half_rn(static_cast<const float*>(in)[src]);
        }
        x[i] = v;
    }
}

__global__ void layerKernel(LayerArgs a)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t warp  = threadIdx.x / 32U;
    const uint32_t lane  = threadIdx.x % 32U;
    const uint32_t n0    = (blockIdx.y * LAYER_WARPS + warp) * 8U;
    if (n0 >= a.outPad) {
        return;
    }
    const uint32_t row0 = blockIdx.x * PAD;
    const uint32_t g    = lane >> 2U;
    const uint32_t t    = lane & 3U;
    const __half*  xa   = a.x + static_cast<uint64_t>(row0 + g) * a.inPad + 2U * t;
    const __half*  xb   = xa + static_cast<uint64_t>(8U) * a.inPad;
    const __half*  wr   = a.w + static_cast<uint64_t>(n0 + g) * a.inPad + 2U * t;
    float          c0 = 0.0F, c1 = 0.0F, c2 = 0.0F, c3 = 0.0F;
    for (uint32_t k0 = 0; k0 < a.inPad; k0 += 16U) {
        const uint32_t a0 = load2(xa + k0);
        const uint32_t a1 = load2(xb + k0);
        const uint32_t a2 = load2(xa + k0 + 8U);
        const uint32_t a3 = load2(xb + k0 + 8U);
        const uint32_t b0 = load2(wr + k0);
        const uint32_t b1 = load2(wr + k0 + 8U);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};\n"
                     : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    const uint32_t col  = n0 + 2U * t;
    const uint32_t rowA = row0 + g;
    const uint32_t rowB = rowA + 8U;
    const float    z[4] = {c0 + a.bias[col], c1 + a.bias[col + 1U], c2 + a.bias[col], c3 + a.bias[col + 1U]};
    if (a.z != nullptr) {
        *reinterpret_cast<float2*>(a.z + static_cast<uint64_t>(rowA) * a.outPad + col) = make_float2(z[0], z[1]);
        *reinterpret_cast<float2*>(a.z + static_cast<uint64_t>(rowB) * a.outPad + col) = make_float2(z[2], z[3]);
        return;
    }
    const float v[4] = {activate(a.activation, z[0]), activate(a.activation, z[1]), activate(a.activation, z[2]),
                        activate(a.activation, z[3])};
    if (a.y != nullptr) {
        *reinterpret_cast<__half2*>(a.y + static_cast<uint64_t>(rowA) * a.outPad + col) = __floats2half2_rn(v[0], v[1]);
        *reinterpret_cast<__half2*>(a.y + static_cast<uint64_t>(rowB) * a.outPad + col) = __floats2half2_rn(v[2], v[3]);
        return;
    }
    for (uint32_t j = 0; j < 4U; ++j) {
        const uint32_t row = j < 2U ? rowA : rowB;
        const uint32_t c   = col + (j & 1U);
        if (row < a.rows && c < a.outWidth) {
            storeOutput(a.out, a.outType, static_cast<uint64_t>(row) * a.outWidth + c, v[j]);
        }
    }
#else
    (void)a;
    __trap();
#endif
}

__global__ void normKernel(NormArgs a)
{
    const uint32_t row  = blockIdx.x * NORM_WARPS + threadIdx.x / 32U;
    const uint32_t lane = threadIdx.x % 32U;
    if (row >= a.rowsPad) {
        return;
    }
    const float* zr  = a.z + static_cast<uint64_t>(row) * a.outPad;
    float        sum = 0.0F;
    for (uint32_t c = lane; c < a.outWidth; c += 32U) {
        sum += zr[c];
    }
    const float mean = warpSum(sum) / static_cast<float>(a.outWidth);
    float       sq   = 0.0F;
    for (uint32_t c = lane; c < a.outWidth; c += 32U) {
        const float d = zr[c] - mean;
        sq += d * d;
    }
    const float rstd = rsqrtf(warpSum(sq) / static_cast<float>(a.outWidth) + MLP_LAYER_NORM_EPS);
    for (uint32_t c = lane; c < a.outPad; c += 32U) {
        const float v =
            c < a.outWidth ? activate(a.activation, (zr[c] - mean) * rstd * a.gamma[c] + a.beta[c]) : 0.0F;
        if (a.y != nullptr) {
            a.y[static_cast<uint64_t>(row) * a.outPad + c] = __float2half_rn(v);
        } else if (row < a.rows && c < a.outWidth) {
            storeOutput(a.out, a.outType, static_cast<uint64_t>(row) * a.outWidth + c, v);
        }
    }
}

// ------------------------------------------------------------------------------------------------- fused path

constexpr uint32_t FUSED_WARPS     = 8;
constexpr uint32_t FUSED_THREADS   = FUSED_WARPS * 32U;
constexpr uint32_t FUSED_MAX_PAIRS = 8;  // pairs of 8-column tiles a warp holds in registers per layer (at most)
constexpr uint32_t FUSED_MAX_WIDTH = FUSED_WARPS * FUSED_MAX_PAIRS * 16U;  // padded output width of a layer
constexpr uint32_t SMEM_ROW_PAD    = 8;  // halves after every shared-memory row: the 8 rows of an ldmatrix hit distinct banks
constexpr unsigned FULL_MASK       = 0xFFFFFFFFU;

struct FusedLayer {
    const __half* w           = nullptr;  ///< [outPad, inPad] in device memory
    const float*  bias        = nullptr;  ///< [outPad]
    const float*  gamma       = nullptr;  ///< [outPad] with a LayerNorm, else nullptr
    const float*  beta        = nullptr;
    uint32_t      inPad       = 0;
    uint32_t      outPad      = 0;
    uint32_t      outWidth    = 0;
    uint32_t      activation  = 0;
    uint32_t      smemWeights = 0;  ///< byte offset of [outPad, inPad + SMEM_ROW_PAD] in shared memory
    uint32_t      smemParams  = 0;  ///< byte offset of bias [outPad], then with a LayerNorm gamma and beta, in FP32
};

struct FusedArgs {
    FusedLayer       layers[MLP_MAX_LAYERS];
    uint32_t         numLayers   = 0;
    const void*      input       = nullptr;  ///< [rows, inputWidth]
    uint32_t         inputType   = 0;
    uint32_t         inputWidth  = 0;
    void*            output      = nullptr;  ///< [rows, outputWidth]
    uint32_t         outputType  = 0;
    uint32_t         outputWidth = 0;
    uint32_t         rows        = 0;  ///< rows of the tensors (the row capacity)
    uint32_t         actStride   = 0;  ///< halves per row of the two activation tiles
    uint32_t         smemAct     = 0;  ///< byte offset of the activation tiles, 2 x [PAD, actStride]
    uint32_t         smemScratch = 0;  ///< byte offset of the FusedScratch
    ResultKernelArgs result{};         ///< resultRows == nullptr: the caller writes the result block
};
static_assert(sizeof(FusedArgs) <= 4096, "kernel parameters are limited to 4 KB");

/// Row reductions of a block (16 rows).
struct FusedScratch {
    float sum[2][PAD][FUSED_WARPS];     ///< LayerNorm: each warp's part of a row's sum, then of its squared deviations
    float bestValue[PAD][FUSED_WARPS];  ///< each warp's argmax candidate of a row
    int   bestIndex[PAD][FUSED_WARPS];
    int   inputBad[PAD];                ///< the row has a non-finite input value
    int   outputBad[PAD];               ///< the row has a non-finite output value
};

__device__ __forceinline__ uint32_t smemAddress(const void* p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ldmatrixX4(uint32_t (&r)[4], uint32_t address)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(address));
#else
    (void)r;
    (void)address;
#endif
}

__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)c;
    (void)a;
    (void)b0;
    (void)b1;
#endif
}

__device__ __forceinline__ void copyAsync16(uint32_t smemDst, const void* globalSrc)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smemDst), "l"(globalSrc) : "memory");
#else
    (void)smemDst;
    (void)globalSrc;
#endif
}

__device__ __forceinline__ void commitAsyncCopies()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

/// Waits until at most `pending` of this thread's cp.async groups are outstanding (the PTX count is an immediate).
__device__ __forceinline__ void waitAsyncCopies(uint32_t pending)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define AIRAN_WAIT_GROUP(n)                                         \
    case n: asm volatile("cp.async.wait_group " #n ";\n" ::: "memory"); break;
    switch (pending) {
        AIRAN_WAIT_GROUP(0)
        AIRAN_WAIT_GROUP(1)
        AIRAN_WAIT_GROUP(2)
        AIRAN_WAIT_GROUP(3)
        AIRAN_WAIT_GROUP(4)
        AIRAN_WAIT_GROUP(5)
        AIRAN_WAIT_GROUP(6)
        AIRAN_WAIT_GROUP(7)
        AIRAN_WAIT_GROUP(8)
        AIRAN_WAIT_GROUP(9)
        AIRAN_WAIT_GROUP(10)
        AIRAN_WAIT_GROUP(11)
        AIRAN_WAIT_GROUP(12)
        AIRAN_WAIT_GROUP(13)
        AIRAN_WAIT_GROUP(14)
    default: asm volatile("cp.async.wait_all;\n" ::: "memory"); break;
    }
#undef AIRAN_WAIT_GROUP
#else
    (void)pending;
#endif
}

/// Per pair of 8-column tiles of a warp, c0..c3 of its two mma tiles. The kernel is instantiated for P = 1, 2, 4 and 8
/// pairs, so that a small model runs a kernel of a fraction of the code: every loop over the pairs is unrolled.
template <uint32_t P>
using FusedAcc = float[P][2][4];

/// LayerNorm of the block's 16 rows over `layer.outWidth` values, from the accumulators of every warp, with `gamma` and
/// `beta` in shared memory; padded columns become 0. Every thread of the block calls it (it holds two barriers).
template <uint32_t P>
__device__ __forceinline__ void normalizeRows(FusedAcc<P>& acc, const FusedLayer& layer, const float* gamma, const float* beta,
                                              uint32_t pairs, uint32_t warp, uint32_t g, uint32_t t, FusedScratch& s)
{
    const float width   = static_cast<float>(layer.outWidth);
    float       mean[2] = {0.0F, 0.0F};  // rows g and g + 8
    float       rstd[2] = {0.0F, 0.0F};
#pragma unroll
    for (uint32_t pass = 0; pass < 2U; ++pass) {
        float part[2] = {0.0F, 0.0F};
#pragma unroll
        for (uint32_t i = 0; i < P; ++i) {
            const uint32_t p = warp + i * FUSED_WARPS;
            if (p < pairs) {
#pragma unroll
                for (uint32_t h = 0; h < 2U; ++h) {
#pragma unroll
                    for (uint32_t j = 0; j < 4U; ++j) {
                        const uint32_t col = p * 16U + h * 8U + 2U * t + (j & 1U);
                        if (col < layer.outWidth) {
                            const float d = acc[i][h][j] - mean[j / 2U];
                            part[j / 2U] += pass == 0 ? acc[i][h][j] : d * d;
                        }
                    }
                }
            }
        }
#pragma unroll
        for (uint32_t r = 0; r < 2U; ++r) {
            part[r] += __shfl_xor_sync(FULL_MASK, part[r], 1);
            part[r] += __shfl_xor_sync(FULL_MASK, part[r], 2);
        }
        if (t == 0) {
            s.sum[pass][g][warp]      = part[0];
            s.sum[pass][g + 8U][warp] = part[1];
        }
        __syncthreads();
        float total[2] = {0.0F, 0.0F};
#pragma unroll
        for (uint32_t w = 0; w < FUSED_WARPS; ++w) {
            total[0] += s.sum[pass][g][w];
            total[1] += s.sum[pass][g + 8U][w];
        }
#pragma unroll
        for (uint32_t r = 0; r < 2U; ++r) {
            if (pass == 0) {
                mean[r] = total[r] / width;
            } else {
                rstd[r] = rsqrtf(total[r] / width + MLP_LAYER_NORM_EPS);
            }
        }
    }
#pragma unroll
    for (uint32_t i = 0; i < P; ++i) {
        const uint32_t p = warp + i * FUSED_WARPS;
        if (p < pairs) {
#pragma unroll
            for (uint32_t h = 0; h < 2U; ++h) {
#pragma unroll
                for (uint32_t j = 0; j < 4U; ++j) {
                    const uint32_t col = p * 16U + h * 8U + 2U * t + (j & 1U);
                    acc[i][h][j] =
                        col < layer.outWidth ? (acc[i][h][j] - mean[j / 2U]) * rstd[j / 2U] * gamma[col] + beta[col] : 0.0F;
                }
            }
        }
    }
}

__device__ __forceinline__ bool betterCandidate(float value, int index, float bestValue, int bestIndex)
{
    return value > bestValue || (value == bestValue && index < bestIndex);
}

template <uint32_t P>
__global__ void __launch_bounds__(FUSED_THREADS) fusedKernel(FusedArgs a)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) uint8_t smem[];
    FusedScratch&  scratch = *reinterpret_cast<FusedScratch*>(smem + a.smemScratch);
    const uint32_t warp    = threadIdx.x / 32U;
    const uint32_t lane    = threadIdx.x % 32U;
    const uint32_t g       = lane >> 2U;
    const uint32_t t       = lane & 3U;
    const uint32_t row0    = blockIdx.x * PAD;

    // The result metadata, loaded now and used at the end: the row record of row threadIdx.x and the slot's header.
    const bool writeResults = a.result.resultRows != nullptr;
    RowRecord  record{};
    uint32_t   numRows = 0;
    if (writeResults && threadIdx.x < PAD) {
        numRows = a.result.header->numRows;
        if (row0 + threadIdx.x < a.result.rowCapacity) {
            record = a.result.rows[row0 + threadIdx.x];
        }
    }
    uint64_t slotId = 0, slotGeneration = 0, slotModelVersion = 0;
    if (writeResults && blockIdx.x == 0 && threadIdx.x == 0) {
        slotId           = a.result.header->slotId;
        slotGeneration   = a.result.header->generation;
        slotModelVersion = a.result.header->modelVersion;
    }

    // Every layer's weights and FP32 parameters: one cp.async group per layer, all issued now, so that later layers arrive
    // while earlier ones compute. [outPad, inPad] is contiguous in device memory; each shared-memory row has SMEM_ROW_PAD
    // more halves (16 B), so 16-byte chunk c of weight row n goes to byte (c + n) * 16.
    for (uint32_t l = 0; l < a.numLayers; ++l) {
        const FusedLayer& layer    = a.layers[l];
        const uint32_t    perRow   = layer.inPad / 8U;
        const uint32_t    rowsStep = FUSED_THREADS / perRow;
        const uint32_t    remStep  = FUSED_THREADS % perRow;
        const uint32_t    base     = smemAddress(smem + layer.smemWeights);
        uint32_t          n        = threadIdx.x / perRow;
        uint32_t          k        = threadIdx.x % perRow;
        for (uint32_t c = threadIdx.x; c < layer.outPad * perRow; c += FUSED_THREADS) {
            copyAsync16(base + (c + n) * 16U, layer.w + static_cast<uint64_t>(c) * 8U);
            n += rowsStep;
            k += remStep;
            if (k >= perRow) {
                k -= perRow;
                ++n;
            }
        }
        const uint32_t params = smemAddress(smem + layer.smemParams);
        const uint32_t vector = layer.outPad / 4U;  // 16-byte chunks of one FP32 [outPad] vector
        for (uint32_t c = threadIdx.x; c < vector; c += FUSED_THREADS) {
            copyAsync16(params + c * 16U, layer.bias + c * 4U);
            if (layer.gamma != nullptr) {
                copyAsync16(params + (vector + c) * 16U, layer.gamma + c * 4U);
                copyAsync16(params + (2U * vector + c) * 16U, layer.beta + c * 4U);
            }
        }
        commitAsyncCopies();
    }

    // The input rows, converted to FP16 and zero-padded, into activation tile 0: two rows per warp.
    __half* const act0 = reinterpret_cast<__half*>(smem + a.smemAct);  // the two activation tiles
    __half* const act1 = act0 + PAD * a.actStride;
    const uint32_t inPad = a.layers[0].inPad;
    for (uint32_t r = warp; r < PAD; r += FUSED_WARPS) {
        bool bad = false;
        for (uint32_t c = lane; c < inPad; c += 32U) {
            __half v = __float2half_rn(0.0F);
            if (row0 + r < a.rows && c < a.inputWidth) {
                const uint64_t src = static_cast<uint64_t>(row0 + r) * a.inputWidth + c;
                float          f   = 0.0F;
                if (a.inputType == static_cast<uint32_t>(ScalarType::F16)) {
                    v = static_cast<const __half*>(a.input)[src];
                    f = __half2float(v);
                } else {
                    f = static_cast<const float*>(a.input)[src];
                    v = __float2half_rn(f);
                }
                bad = bad || !isfinite(f);
            }
            act0[r * a.actStride + c] = v;
        }
        bad = __any_sync(FULL_MASK, bad) != 0;
        if (lane == 0) {
            scratch.inputBad[r]  = bad ? 1 : 0;
            scratch.outputBad[r] = 0;
        }
    }

    float bestValue[2] = {-INFINITY, -INFINITY};  // this thread's argmax candidates of rows g and g + 8
    int   bestIndex[2] = {INT32_MAX, INT32_MAX};
    for (uint32_t l = 0; l < a.numLayers; ++l) {
        const FusedLayer& layer = a.layers[l];
        const bool        last  = l + 1 == a.numLayers;
        const __half*     x     = l % 2U == 0 ? act0 : act1;
        __half* const     y     = l % 2U == 0 ? act1 : act0;
        waitAsyncCopies(a.numLayers - 1U - l);
        __syncthreads();  // every thread's copies of layer l, and the previous layer's activations
        const uint32_t pairs  = layer.outPad / 16U;
        const uint32_t stride = layer.inPad + SMEM_ROW_PAD;
        const uint32_t aAddr  = smemAddress(x + (lane % 16U) * a.actStride + (lane / 16U) * 8U);
        const uint32_t bAddr  = smemAddress(smem + layer.smemWeights) +
                               ((((lane >> 4U) << 3U) + (lane & 7U)) * stride + ((lane >> 3U) & 1U) * 8U) * 2U;
        const float* const params = reinterpret_cast<const float*>(smem + layer.smemParams);  // bias, gamma, beta
        FusedAcc<P>        acc    = {};
        for (uint32_t k0 = 0; k0 < layer.inPad; k0 += 16U) {
            uint32_t af[4];
            ldmatrixX4(af, aAddr + k0 * 2U);
#pragma unroll
            for (uint32_t i = 0; i < P; ++i) {
                const uint32_t p = warp + i * FUSED_WARPS;
                if (p < pairs) {
                    uint32_t bf[4];
                    ldmatrixX4(bf, bAddr + (p * 16U * stride + k0) * 2U);
                    mma16816(acc[i][0], af, bf[0], bf[1]);
                    mma16816(acc[i][1], af, bf[2], bf[3]);
                }
            }
        }
#pragma unroll
        for (uint32_t i = 0; i < P; ++i) {
            const uint32_t p = warp + i * FUSED_WARPS;
            if (p < pairs) {
#pragma unroll
                for (uint32_t h = 0; h < 2U; ++h) {
                    const uint32_t col = p * 16U + h * 8U + 2U * t;
                    const float    b0  = params[col];
                    const float    b1  = params[col + 1U];
                    acc[i][h][0] += b0;
                    acc[i][h][1] += b1;
                    acc[i][h][2] += b0;
                    acc[i][h][3] += b1;
                }
            }
        }
        if (layer.gamma != nullptr) {
            normalizeRows(acc, layer, params + layer.outPad, params + 2U * layer.outPad, pairs, warp, g, t, scratch);
        }
#pragma unroll
        for (uint32_t i = 0; i < P; ++i) {
            const uint32_t p = warp + i * FUSED_WARPS;
            if (p < pairs) {
#pragma unroll
                for (uint32_t h = 0; h < 2U; ++h) {
                    const uint32_t col  = p * 16U + h * 8U + 2U * t;
                    const float    v[4] = {activate(layer.activation, acc[i][h][0]), activate(layer.activation, acc[i][h][1]),
                                           activate(layer.activation, acc[i][h][2]), activate(layer.activation, acc[i][h][3])};
                    if (!last) {
                        *reinterpret_cast<__half2*>(y + g * a.actStride + col)        = __floats2half2_rn(v[0], v[1]);
                        *reinterpret_cast<__half2*>(y + (g + 8U) * a.actStride + col) = __floats2half2_rn(v[2], v[3]);
                        continue;
                    }
#pragma unroll
                    for (uint32_t j = 0; j < 4U; ++j) {
                        const uint32_t r = j < 2U ? g : g + 8U;
                        const uint32_t c = col + (j & 1U);
                        if (c >= a.outputWidth) {
                            continue;
                        }
                        const float stored = a.outputType == static_cast<uint32_t>(ScalarType::F16)
                                                 ? __half2float(__float2half_rn(v[j]))
                                                 : v[j];
                        if (row0 + r < a.rows) {
                            storeOutput(a.output, a.outputType, static_cast<uint64_t>(row0 + r) * a.outputWidth + c, v[j]);
                        }
                        if (!isfinite(stored)) {
                            (void)atomicOr_block(&scratch.outputBad[r], 1);  // other lanes may flag the same row
                        }
                        if (betterCandidate(stored, static_cast<int>(c), bestValue[j / 2U], bestIndex[j / 2U])) {
                            bestValue[j / 2U] = stored;
                            bestIndex[j / 2U] = static_cast<int>(c);
                        }
                    }
                }
            }
        }
    }

    if (!writeResults) {
        return;
    }
#pragma unroll
    for (uint32_t r = 0; r < 2U; ++r) {
        for (int offset = 1; offset < 4; offset <<= 1) {
            const float otherValue = __shfl_xor_sync(FULL_MASK, bestValue[r], offset);
            const int   otherIndex = __shfl_xor_sync(FULL_MASK, bestIndex[r], offset);
            if (betterCandidate(otherValue, otherIndex, bestValue[r], bestIndex[r])) {
                bestValue[r] = otherValue;
                bestIndex[r] = otherIndex;
            }
        }
    }
    if (t == 0) {
        scratch.bestValue[g][warp]      = bestValue[0];
        scratch.bestIndex[g][warp]      = bestIndex[0];
        scratch.bestValue[g + 8U][warp] = bestValue[1];
        scratch.bestIndex[g + 8U][warp] = bestIndex[1];
    }
    __syncthreads();
    if (threadIdx.x < PAD && row0 + threadIdx.x < numRows && row0 + threadIdx.x < a.result.rowCapacity) {
        const uint32_t r     = threadIdx.x;
        float          value = -INFINITY;
        int            index = INT32_MAX;
#pragma unroll
        for (uint32_t w = 0; w < FUSED_WARPS; ++w) {
            if (betterCandidate(scratch.bestValue[r][w], scratch.bestIndex[r][w], value, index)) {
                value = scratch.bestValue[r][w];
                index = scratch.bestIndex[r][w];
            }
        }
        const RowRecord& rec    = record;
        RowStatus        status = RowStatus::Ok;
        if ((rec.flags & ROW_FLAG_ACTIVE) == 0) {
            status = RowStatus::Inactive;
        } else if (scratch.inputBad[r] != 0) {
            status = RowStatus::NonFiniteInput;
        } else if (scratch.outputBad[r] != 0) {
            status = RowStatus::NonFiniteOutput;
        }
        RowResult out{};
        out.contextId  = rec.contextId;
        out.generation = rec.generation;
        out.groupId    = rec.groupId;
        out.argmax = static_cast<int16_t>(status == RowStatus::Ok && a.result.argmaxOutput >= 0 ? index : NO_ARGMAX);
        out.status = static_cast<uint16_t>(status);
        a.result.resultRows[row0 + r] = out;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        ResultHeader h{};
        h.abiVersion   = ABI_VERSION;
        h.rowCount     = numRows;
        h.status       = 0;
        h.reserved     = 0;
        h.slotId       = slotId;
        h.generation   = slotGeneration;
        h.modelVersion = slotModelVersion;
        *a.result.resultHeader = h;
    }
#else
    (void)a;
    __trap();
#endif
}

// ------------------------------------------------------------------------------------------------- engine

struct DeviceLayer {
    uint32_t inPad       = 0;
    uint32_t outPad      = 0;
    uint32_t outWidth    = 0;
    uint32_t activation  = 0;
    uint32_t smemWeights = 0;  ///< fused path: byte offset of the layer's weights in shared memory
    uint32_t smemParams  = 0;  ///< fused path: byte offset of its bias, gamma and beta
    __half*  w           = nullptr;
    float*   b           = nullptr;
    float*   gamma       = nullptr;  ///< with a LayerNorm, else nullptr
    float*   beta        = nullptr;
};

struct EntryBuffers {
    const void* input  = nullptr;
    void*       output = nullptr;
    __half*     act[3] = {nullptr, nullptr, nullptr};  ///< packed input, then two buffers the layers alternate between
    float*      z      = nullptr;                      ///< W x + b of the layers with a LayerNorm
};

class CudaMlpEngine final : public InferenceEngine {
public:
    CudaMlpEngine() = default;
    ~CudaMlpEngine() override { release(); }
    CudaMlpEngine(const CudaMlpEngine&)            = delete;
    CudaMlpEngine& operator=(const CudaMlpEngine&) = delete;

    [[nodiscard]] Status load(const ModelSpec& spec, uint32_t rows, const std::vector<EngineTensors>& entries,
                              CUstream stream) noexcept override
    {
        try {
            const Status st = loadImpl(spec, rows, entries, stream);
            if (st != Status::OK) {
                release();
            }
            return st;
        } catch (const std::exception& e) {
            AIRAN_LOGE("CUDA engine: {}", e.what());
            release();
            return Status::INVALID_INPUT;
        }
    }

    [[nodiscard]] CUresult enqueue(uint32_t entry, CUstream stream) noexcept override
    {
        if (fused_) {
            if (entry >= fusedArgs_.size()) {
                return CUDA_ERROR_INVALID_VALUE;
            }
            return launchKernel(fusedKernel_, dim3(rowsPad_ / PAD), dim3(FUSED_THREADS), fusedSmemBytes_, stream,
                                fusedArgs_[entry]);
        }
        if (entry >= entries_.size()) {
            return CUDA_ERROR_INVALID_VALUE;
        }
        const EntryBuffers& e     = entries_[entry];
        const uint64_t      total = static_cast<uint64_t>(rowsPad_) * layers_.front().inPad;
        const uint32_t      packBlocks =
            static_cast<uint32_t>(std::min<uint64_t>((total + PACK_THREADS - 1U) / PACK_THREADS, 1024U));
        CUresult err = launchKernel(packKernel, dim3(packBlocks), dim3(PACK_THREADS), 0, stream, e.input,
                                    static_cast<uint32_t>(inputType_), rows_, inputWidth_, e.act[0], rowsPad_,
                                    layers_.front().inPad);
        for (std::size_t l = 0; err == CUDA_SUCCESS && l < layers_.size(); ++l) {
            const DeviceLayer& layer = layers_[l];
            const bool         last  = l + 1 == layers_.size();
            const bool         norm  = layer.gamma != nullptr;
            __half*            y     = last ? nullptr : e.act[1 + l % 2];
            void*              out   = last ? e.output : nullptr;
            LayerArgs          a;
            a.x          = e.act[l == 0 ? 0 : 1 + (l + 1) % 2];
            a.w          = layer.w;
            a.bias       = layer.b;
            a.y          = norm ? nullptr : y;
            a.z          = norm ? e.z : nullptr;
            a.out        = norm ? nullptr : out;
            a.outType    = static_cast<uint32_t>(outputType_);
            a.rows       = rows_;
            a.inPad      = layer.inPad;
            a.outPad     = layer.outPad;
            a.outWidth   = outputWidth_;
            a.activation = layer.activation;
            const dim3 grid(rowsPad_ / PAD, (layer.outPad / 8U + LAYER_WARPS - 1U) / LAYER_WARPS);
            err = launchKernel(layerKernel, grid, dim3(LAYER_WARPS * 32U), 0, stream, a);
            if (err == CUDA_SUCCESS && norm) {
                NormArgs n;
                n.z          = e.z;
                n.gamma      = layer.gamma;
                n.beta       = layer.beta;
                n.y          = y;
                n.out        = out;
                n.outType    = static_cast<uint32_t>(outputType_);
                n.rows       = rows_;
                n.rowsPad    = rowsPad_;
                n.outPad     = layer.outPad;
                n.outWidth   = layer.outWidth;
                n.activation = layer.activation;
                err = launchKernel(normKernel, dim3(rowsPad_ / NORM_WARPS), dim3(NORM_WARPS * 32U), 0, stream, n);
            }
        }
        return err;
    }

    [[nodiscard]] uint64_t deviceBytes() const noexcept override { return deviceBytes_; }
    [[nodiscard]] const std::string& modelSha256() const noexcept override { return sha_; }

    [[nodiscard]] bool writesResults(const std::vector<ResultKernelArgs>& results) noexcept override
    {
        if (!fused_ || results.size() != fusedArgs_.size()) {
            return false;
        }
        for (std::size_t e = 0; e < results.size(); ++e) {
            fusedArgs_[e].result = results[e];
        }
        return true;
    }

    [[nodiscard]] const char* variantName() const noexcept override
    {
        return layers_.empty() ? "" : (fused_ ? "fused kernel" : "per-layer kernels");
    }

    void release() noexcept override
    {
        fused_          = false;
        fusedSmemBytes_ = 0;
        fusedArgs_.clear();
        uint32_t failed = 0;
        const auto freeDevice = [&failed](auto*& p) {
            if (p != nullptr && cuMemFree(reinterpret_cast<CUdeviceptr>(p)) != CUDA_SUCCESS) {
                ++failed;
            }
            p = nullptr;
        };
        for (DeviceLayer& layer : layers_) {
            freeDevice(layer.w);
            freeDevice(layer.b);
            freeDevice(layer.gamma);
            freeDevice(layer.beta);
        }
        layers_.clear();
        for (EntryBuffers& e : entries_) {
            for (__half*& p : e.act) {
                freeDevice(p);
            }
            freeDevice(e.z);
        }
        entries_.clear();
        if (failed != 0) {
            AIRAN_LOGE("CUDA engine: freeing {} device buffers failed; they are dropped", failed);
        }
        deviceBytes_ = 0;
    }

private:
    template <typename T>
    [[nodiscard]] Status deviceAlloc(T** ptr, uint64_t count)
    {
        CUdeviceptr d = 0;
        if (cuMemAlloc(&d, static_cast<size_t>(count * sizeof(T))) != CUDA_SUCCESS) {
            *ptr = nullptr;
            return Status::CUDA_ERROR;
        }
        *ptr = reinterpret_cast<T*>(d);
        deviceBytes_ += count * sizeof(T);
        return Status::OK;
    }

    /// Copies a host vector into device memory on `stream`; the caller synchronizes the stream before the vector goes.
    template <typename T>
    [[nodiscard]] static bool upload(T* dst, const std::vector<T>& src, CUstream stream) noexcept
    {
        return cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(dst), src.data(), src.size() * sizeof(T), stream) ==
               CUDA_SUCCESS;
    }

    [[nodiscard]] Status loadImpl(const ModelSpec& spec, uint32_t rows, const std::vector<EngineTensors>& entries,
                                  CUstream stream)
    {
        release();
        CUdevice device{};
        int      major = 0;
        if (cuCtxGetDevice(&device) != CUDA_SUCCESS ||
            cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device) != CUDA_SUCCESS) {
            return Status::CUDA_ERROR;
        }
        if (major < 8) {
            AIRAN_LOGE("CUDA engine: compute capability {}.x; the engine needs 8.0 or newer", major);
            return Status::UNSUPPORTED_PROFILE;
        }
        if (rows == 0 || rows > MAX_ROWS || entries.empty() || spec.inputs.size() != 1 || spec.outputs.size() != 1) {
            AIRAN_LOGE("CUDA engine: the model takes one input and one output tensor of 1 to {} rows", MAX_ROWS);
            return Status::INVALID_INPUT;
        }
        const auto supported = [](ScalarType t) { return t == ScalarType::F16 || t == ScalarType::F32; };
        if (!supported(spec.inputs[0].type) || !supported(spec.outputs[0].type)) {
            AIRAN_LOGE("CUDA engine: the input and the output must be FP16 or FP32");
            return Status::INVALID_INPUT;
        }
        std::vector<uint8_t> file;
        if (readFile(spec.modelPath, &file) != Status::OK) {
            AIRAN_LOGE("CUDA engine: cannot read {}", spec.modelPath);
            return Status::IO_ERROR;
        }
        sha_ = sha256Hex(file.data(), file.size());
        std::string expected = spec.sha256;
        std::transform(expected.begin(), expected.end(), expected.begin(),
                       [](unsigned char c) { return static_cast<char>(c >= 'A' && c <= 'F' ? c - 'A' + 'a' : c); });
        if (!expected.empty() && expected != sha_) {
            AIRAN_LOGE("CUDA engine: {} has the SHA-256 {}, not the expected {}", spec.modelPath, sha_, spec.sha256);
            return Status::INVALID_INPUT;
        }
        MlpModel model;
        if (!isMlpFile(file.data(), file.size()) || parseMlp(file.data(), file.size(), &model) != Status::OK) {
            AIRAN_LOGE("CUDA engine: {} is not an MLP file", spec.modelPath);
            return Status::INVALID_INPUT;
        }
        if (spec.inputs[0].width != model.inputWidth() || spec.outputs[0].width != model.outputWidth()) {
            AIRAN_LOGE("CUDA engine: the MLP is [{} -> {}], the spec [{} -> {}]", model.inputWidth(), model.outputWidth(),
                       spec.inputs[0].width, spec.outputs[0].width);
            return Status::INVALID_INPUT;
        }
        rows_        = rows;
        rowsPad_     = padded(rows);
        inputWidth_  = model.inputWidth();
        outputWidth_ = model.outputWidth();
        inputType_   = spec.inputs[0].type;
        outputType_  = spec.outputs[0].type;

        uint32_t maxPad  = 0;
        uint32_t normPad = 0;
        for (const MlpLayer& layer : model.layers) {
            DeviceLayer d;
            d.inPad      = padded(layer.inWidth);
            d.outPad     = padded(layer.outWidth);
            d.outWidth   = layer.outWidth;
            d.activation = static_cast<uint32_t>(layer.activation);
            maxPad       = std::max(maxPad, d.outPad);
            std::vector<__half> w(static_cast<std::size_t>(d.outPad) * d.inPad, __float2half_rn(0.0F));
            std::vector<float>  b(d.outPad, 0.0F);
            std::vector<float>  gamma(layer.layerNorm() ? d.outPad : 0U, 0.0F);
            std::vector<float>  beta(gamma.size(), 0.0F);
            for (uint32_t o = 0; o < layer.outWidth; ++o) {
                for (uint32_t i = 0; i < layer.inWidth; ++i) {
                    w[static_cast<std::size_t>(o) * d.inPad + i] =
                        __float2half_rn(layer.weights[static_cast<std::size_t>(o) * layer.inWidth + i]);
                }
                b[o] = layer.bias[o];
                if (layer.layerNorm()) {
                    gamma[o] = layer.gamma[o];
                    beta[o]  = layer.beta[o];
                }
            }
            layers_.push_back(d);
            DeviceLayer& placed = layers_.back();
            // The copies read the host vectors of this iteration: the stream is drained before they go.
            bool uploaded = deviceAlloc(&placed.w, w.size()) == Status::OK &&
                            deviceAlloc(&placed.b, b.size()) == Status::OK && upload(placed.w, w, stream) &&
                            upload(placed.b, b, stream);
            if (uploaded && layer.layerNorm()) {
                normPad  = std::max(normPad, d.outPad);
                uploaded = deviceAlloc(&placed.gamma, gamma.size()) == Status::OK &&
                           deviceAlloc(&placed.beta, beta.size()) == Status::OK && upload(placed.gamma, gamma, stream) &&
                           upload(placed.beta, beta, stream);
            }
            if (cuStreamSynchronize(stream) != CUDA_SUCCESS || !uploaded) {
                return Status::CUDA_ERROR;
            }
        }
        const Status path = choosePath(spec.cudaPath, device);
        if (path != Status::OK) {
            return path;
        }
        for (const EngineTensors& tensors : entries) {
            if (tensors.inputs[0] == nullptr || tensors.outputs[0] == nullptr) {
                return Status::INVALID_INPUT;
            }
            if (fused_) {
                FusedArgs args = fusedBase_;
                args.input     = tensors.inputs[0];
                args.output    = tensors.outputs[0];
                fusedArgs_.push_back(args);
                continue;
            }
            EntryBuffers e;
            e.input  = tensors.inputs[0];
            e.output = tensors.outputs[0];
            entries_.push_back(e);
            EntryBuffers& placed = entries_.back();
            if (deviceAlloc(&placed.act[0], static_cast<uint64_t>(rowsPad_) * layers_.front().inPad) != Status::OK ||
                deviceAlloc(&placed.act[1], static_cast<uint64_t>(rowsPad_) * maxPad) != Status::OK ||
                deviceAlloc(&placed.act[2], static_cast<uint64_t>(rowsPad_) * maxPad) != Status::OK ||
                (normPad != 0 && deviceAlloc(&placed.z, static_cast<uint64_t>(rowsPad_) * normPad) != Status::OK)) {
                return Status::CUDA_ERROR;
            }
        }
        return Status::OK;
    }

    /// Lays out the fused kernel's shared memory into fusedBase_; returns the bytes a block needs (0 when a layer is too
    /// wide for the fused kernel).
    [[nodiscard]] uint64_t planFused()
    {
        uint64_t bytes  = 0;
        uint32_t maxPad = layers_.front().inPad;
        for (DeviceLayer& d : layers_) {
            if (d.outPad > FUSED_MAX_WIDTH) {
                return 0;
            }
            d.smemWeights = static_cast<uint32_t>(std::min<uint64_t>(bytes, UINT32_MAX));
            bytes += static_cast<uint64_t>(d.outPad) * (d.inPad + SMEM_ROW_PAD) * sizeof(__half);
            d.smemParams = static_cast<uint32_t>(std::min<uint64_t>(bytes, UINT32_MAX));
            bytes += static_cast<uint64_t>(d.outPad) * sizeof(float) * (d.gamma != nullptr ? 3U : 1U);
            maxPad = std::max(maxPad, d.outPad);
        }
        const uint32_t actStride = maxPad + SMEM_ROW_PAD;
        const uint64_t act       = bytes;
        bytes += 2ULL * PAD * actStride * sizeof(__half);
        bytes = (bytes + 15U) / 16U * 16U;
        const uint64_t scratch = bytes;
        bytes += sizeof(FusedScratch);
        if (bytes > UINT32_MAX) {
            return 0;
        }

        FusedArgs& f  = fusedBase_;
        f             = FusedArgs{};
        f.numLayers   = static_cast<uint32_t>(layers_.size());
        f.inputType   = static_cast<uint32_t>(inputType_);
        f.inputWidth  = inputWidth_;
        f.outputType  = static_cast<uint32_t>(outputType_);
        f.outputWidth = outputWidth_;
        f.rows        = rows_;
        f.actStride   = actStride;
        f.smemAct     = static_cast<uint32_t>(act);
        f.smemScratch = static_cast<uint32_t>(scratch);
        for (std::size_t l = 0; l < layers_.size(); ++l) {
            const DeviceLayer& d = layers_[l];
            f.layers[l] = FusedLayer{d.w,      d.b,      d.gamma,      d.beta,       d.inPad,
                                     d.outPad, d.outWidth, d.activation, d.smemWeights, d.smemParams};
        }
        return bytes;
    }

    /// Selects the fused or the per-layer kernels for `requested` on `device`.
    [[nodiscard]] Status choosePath(CudaKernelPath requested, CUdevice device)
    {
        int limit = 0;
        if (cuDeviceGetAttribute(&limit, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, device) != CUDA_SUCCESS) {
            return Status::CUDA_ERROR;
        }
        const uint64_t needed = planFused();
        const bool     fits   = needed != 0 && needed <= static_cast<uint64_t>(limit);
        const auto     reason = [&]() {
            return needed == 0 ? fmt::format("a layer has more than {} outputs", FUSED_MAX_WIDTH)
                                   : fmt::format("it needs {} B of shared memory per block, the device has {} B", needed,
                                                 limit);
        };
        if (requested == CudaKernelPath::Fused && !fits) {
            AIRAN_LOGE("CUDA engine: the model does not fit the fused kernel: {}", reason());
            return Status::UNSUPPORTED_PROFILE;
        }
        fused_ = fits && requested != CudaKernelPath::PerLayer;
        if (!fused_) {
            if (requested == CudaKernelPath::Auto) {
                AIRAN_LOGI("CUDA engine: per-layer kernels, the model does not fit the fused kernel: {}", reason());
            }
            return Status::OK;
        }
        // The instantiation for the most pairs of 8-column tiles a warp holds in one layer.
        uint32_t pairs = 1;
        for (const DeviceLayer& d : layers_) {
            pairs = std::max(pairs, (d.outPad / 16U + FUSED_WARPS - 1U) / FUSED_WARPS);
        }
        fusedKernel_ = pairs <= 1U ? fusedKernel<1> : pairs <= 2U ? fusedKernel<2> : pairs <= 4U ? fusedKernel<4> : fusedKernel<8>;
        // The largest size the device allows, so that engines of other models in this context keep launching.
        CUfunction fused = nullptr;
        if (kernelFunction(fusedKernel_, &fused) != CUDA_SUCCESS ||
            cuFuncSetAttribute(fused, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, limit) != CUDA_SUCCESS) {
            return Status::CUDA_ERROR;
        }
        fusedSmemBytes_ = static_cast<std::size_t>(needed);
        return Status::OK;
    }

    std::vector<DeviceLayer>  layers_;
    std::vector<EntryBuffers> entries_;
    std::vector<FusedArgs>    fusedArgs_;
    FusedArgs                 fusedBase_{};
    void                      (*fusedKernel_)(FusedArgs) = nullptr;
    std::size_t               fusedSmemBytes_ = 0;
    bool                      fused_          = false;
    std::string               sha_;
    uint64_t                  deviceBytes_ = 0;
    uint32_t                  rows_        = 0;
    uint32_t                  rowsPad_     = 0;
    uint32_t                  inputWidth_  = 0;
    uint32_t                  outputWidth_ = 0;
    ScalarType                inputType_   = ScalarType::F16;
    ScalarType                outputType_  = ScalarType::F32;
};

}  // namespace

std::unique_ptr<InferenceEngine> makeCudaMlpEngine()
{
    return std::make_unique<CudaMlpEngine>();
}

}  // namespace cumac_ml::airan
