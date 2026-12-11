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

#include "airanKernels.h"

#include <cuda_fp16.h>

#include "airanLaunch.cuh"

namespace cumac_ml::airan {

namespace {

constexpr uint32_t COPY_THREADS          = 128;
constexpr uint32_t COPY_PER_THREAD       = 2;  // 16-byte loads issued together before any store
constexpr uint32_t COPY_CHUNKS_PER_BLOCK = COPY_THREADS * COPY_PER_THREAD;
constexpr uint32_t MAX_COPY_BLOCKS       = 65535;

constexpr uint32_t RESULT_WARPS   = 4;
constexpr uint32_t RESULT_THREADS = RESULT_WARPS * 32U;
constexpr unsigned FULL_MASK      = 0xFFFFFFFFU;

__global__ void hostCopyKernel(uint8_t* dst, const uint8_t* src, uint32_t chunks, uint32_t tailWords)
{
    const uint4* in  = reinterpret_cast<const uint4*>(src);
    uint4*       out = reinterpret_cast<uint4*>(dst);
    uint4        v[COPY_PER_THREAD];
    const uint32_t first = blockIdx.x * COPY_CHUNKS_PER_BLOCK + threadIdx.x;
#pragma unroll
    for (uint32_t k = 0; k < COPY_PER_THREAD; ++k) {
        const uint32_t i = first + k * COPY_THREADS;
        if (i < chunks) {
            v[k] = __ldcv(in + i);  // fetched again every time: the CPU rewrites the host buffer between launches
        }
    }
#pragma unroll
    for (uint32_t k = 0; k < COPY_PER_THREAD; ++k) {
        const uint32_t i = first + k * COPY_THREADS;
        if (i < chunks) {
            out[i] = v[k];
        }
    }
    if (blockIdx.x == 0 && threadIdx.x < tailWords) {
        const uint32_t* tailIn  = reinterpret_cast<const uint32_t*>(src + static_cast<uint64_t>(chunks) * 16U);
        uint32_t*       tailOut = reinterpret_cast<uint32_t*>(dst + static_cast<uint64_t>(chunks) * 16U);
        tailOut[threadIdx.x]    = __ldcv(tailIn + threadIdx.x);
    }
}

__device__ __forceinline__ float loadValue(const DeviceTensor& t, uint64_t index)
{
    if (t.type == static_cast<uint32_t>(ScalarType::F16)) {
        return __half2float(static_cast<const __half*>(t.data)[index]);
    }
    return static_cast<const float*>(t.data)[index];
}

/// Whether every value of row `row` of `t` is finite (warp-wide; every lane gets the answer).
__device__ __forceinline__ bool rowFinite(const DeviceTensor& t, uint32_t row, uint32_t lane)
{
    bool           bad  = false;
    const uint64_t base = static_cast<uint64_t>(row) * t.width;
    for (uint32_t c = lane; c < t.width; c += 32U) {
        bad = bad || !isfinite(loadValue(t, base + c));
    }
    return __any_sync(FULL_MASK, bad) == 0;
}

__global__ void resultKernel(ResultKernelArgs args)
{
    const uint32_t warp    = threadIdx.x / 32U;
    const uint32_t lane    = threadIdx.x % 32U;
    const uint32_t row     = blockIdx.x * RESULT_WARPS + warp;
    const uint32_t numRows = args.header->numRows;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        ResultHeader h{};
        h.abiVersion   = ABI_VERSION;
        h.rowCount     = numRows;
        h.status       = 0;
        h.reserved     = 0;
        h.slotId       = args.header->slotId;
        h.generation   = args.header->generation;
        h.modelVersion = args.header->modelVersion;
        *args.resultHeader = h;
    }
    if (row >= numRows || row >= args.rowCapacity) {
        return;
    }
    const RowRecord rec = args.rows[row];
    RowStatus       status = RowStatus::Ok;
    int32_t         best   = NO_ARGMAX;
    if ((rec.flags & ROW_FLAG_ACTIVE) == 0) {
        status = RowStatus::Inactive;
    } else {
        for (uint32_t i = 0; i < args.numInputs && status == RowStatus::Ok; ++i) {
            if (!rowFinite(args.inputs[i], row, lane)) {
                status = RowStatus::NonFiniteInput;
            }
        }
        for (uint32_t i = 0; i < args.numOutputs && status == RowStatus::Ok; ++i) {
            if (!rowFinite(args.outputs[i], row, lane)) {
                status = RowStatus::NonFiniteOutput;
            }
        }
        if (status == RowStatus::Ok && args.argmaxOutput >= 0) {
            const DeviceTensor& t    = args.outputs[args.argmaxOutput];
            const uint64_t      base = static_cast<uint64_t>(row) * t.width;
            float   bestValue = -INFINITY;
            int32_t bestIndex = INT32_MAX;
            for (uint32_t c = lane; c < t.width; c += 32U) {
                const float v = loadValue(t, base + c);
                if (v > bestValue) {
                    bestValue = v;
                    bestIndex = static_cast<int32_t>(c);
                }
            }
            // Largest value, the lowest index among equal values.
            for (int offset = 16; offset > 0; offset /= 2) {
                const float   otherValue = __shfl_down_sync(FULL_MASK, bestValue, offset);
                const int32_t otherIndex = __shfl_down_sync(FULL_MASK, bestIndex, offset);
                if (otherValue > bestValue || (otherValue == bestValue && otherIndex < bestIndex)) {
                    bestValue = otherValue;
                    bestIndex = otherIndex;
                }
            }
            best = __shfl_sync(FULL_MASK, bestIndex, 0);
        }
    }
    if (lane == 0) {
        RowResult r{};
        r.contextId  = rec.contextId;
        r.generation = rec.generation;
        r.groupId    = rec.groupId;
        r.argmax     = static_cast<int16_t>(status == RowStatus::Ok ? best : NO_ARGMAX);
        r.status     = static_cast<uint16_t>(status);
        args.resultRows[row] = r;
    }
}

}  // namespace

CUresult launchHostCopy(CUstream stream, uint8_t* dst, const uint8_t* src, uint64_t bytes)
{
    if (dst == nullptr || src == nullptr || bytes == 0 || bytes % 4U != 0 || reinterpret_cast<uintptr_t>(dst) % 16U != 0 ||
        reinterpret_cast<uintptr_t>(src) % 16U != 0 ||
        bytes / 16U > static_cast<uint64_t>(MAX_COPY_BLOCKS) * COPY_CHUNKS_PER_BLOCK) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const uint32_t chunks    = static_cast<uint32_t>(bytes / 16U);
    const uint32_t tailWords = static_cast<uint32_t>((bytes % 16U) / 4U);
    const uint32_t blocks    = chunks == 0 ? 1U : (chunks + COPY_CHUNKS_PER_BLOCK - 1U) / COPY_CHUNKS_PER_BLOCK;
    return launchKernel(hostCopyKernel, dim3(blocks), dim3(COPY_THREADS), 0, stream, dst, src, chunks, tailWords);
}

CUresult launchResultKernel(const ResultKernelArgs& args, CUstream stream)
{
    if (args.header == nullptr || args.rows == nullptr || args.resultHeader == nullptr || args.resultRows == nullptr ||
        args.rowCapacity == 0 || args.numInputs > KERNEL_MAX_TENSORS || args.numOutputs == 0 ||
        args.numOutputs > KERNEL_MAX_TENSORS || args.argmaxOutput >= static_cast<int32_t>(args.numOutputs)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const uint32_t blocks = (args.rowCapacity + RESULT_WARPS - 1U) / RESULT_WARPS;
    return launchKernel(resultKernel, dim3(blocks), dim3(RESULT_THREADS), 0, stream, args);
}

}  // namespace cumac_ml::airan
