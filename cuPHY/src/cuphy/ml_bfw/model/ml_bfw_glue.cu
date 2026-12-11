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

#include "ml_bfw_glue.h"
#include "ml_bfw_model.h"
#include "common.hpp"

#include <algorithm>

namespace ml_bfw::glue {

namespace {

// Grid is (x = element chunks, y = batch). Most entries are active, so the
// early return leaves this kernel proportional to the number of padding
// entries rather than to the window.
constexpr int kThreads = 256;
constexpr int kMaxChunks = 64;

__global__ void kSanitizeInactive(float2* __restrict__ channel,
                                  float* __restrict__ snr,
                                  const uint32_t* __restrict__ flags,
                                  int nAnt,
                                  int nStreams,
                                  int nUe,
                                  float nominalSnr)
{
    const int b = blockIdx.y;
    if (flags[b] != ML_BFW_ENTRY_INACTIVE) return;
    const int elements = nAnt * nStreams;
    const size_t base = static_cast<size_t>(b) * elements;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < elements;
         e += gridDim.x * blockDim.x) {
        const int antenna = e / nStreams;
        const int stream = e - antenna * nStreams;
        channel[base + e] = make_float2(antenna == stream ? 1.0f : 0.0f, 0.0f);
    }
    for (int u = blockIdx.x * blockDim.x + threadIdx.x; u < nUe;
         u += gridDim.x * blockDim.x) {
        snr[static_cast<size_t>(b) * nUe + u] = nominalSnr;
    }
}

__global__ void kMaskInactiveWeights(float2* __restrict__ weights,
                                     const uint32_t* __restrict__ flags,
                                     int nAnt,
                                     int nStreams)
{
    const int b = blockIdx.y;
    if (flags[b] != ML_BFW_ENTRY_INACTIVE) return;
    const int elements = nAnt * nStreams;
    const size_t base = static_cast<size_t>(b) * elements;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < elements;
         e += gridDim.x * blockDim.x) {
        weights[base + e] = make_float2(0.0f, 0.0f);
    }
}

[[nodiscard]] dim3 gridFor(int batch, int nAnt, int nStreams)
{
    const int elements = nAnt * nStreams;
    return dim3(std::min((elements + kThreads - 1) / kThreads, kMaxChunks), batch);
}

} // namespace

CUresult sanitizeInactive(float2* channel, float* snr, const uint32_t* flags, int batch, int nAnt,
                          int nStreams, int nUe, float nominalSnr, cudaStream_t stream)
{
    return ml_bfw_1::launch_kernel<kSanitizeInactive>(
        gridFor(batch, nAnt, nStreams), dim3(kThreads), 0, stream,
        channel, snr, flags, nAnt, nStreams, nUe, nominalSnr);
}

CUresult maskInactiveWeights(float2* weights, const uint32_t* flags, int batch, int nAnt,
                             int nStreams, cudaStream_t stream)
{
    return ml_bfw_1::launch_kernel<kMaskInactiveWeights>(
        gridFor(batch, nAnt, nStreams), dim3(kThreads), 0, stream,
        weights, flags, nAnt, nStreams);
}

} // namespace ml_bfw::glue
