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

#include "ml_chest_dgl_test_kernel.hpp"

namespace {

__global__ void mlbasedDglTestKernel(const cudaGraphExec_t graphExec)
{
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        cudaGraphLaunch(graphExec, cudaStreamGraphFireAndForget);
    }
}

__global__ void mlbasedCheckedDglTestKernel(const cudaGraphExec_t graphExec,
                                          unsigned int* launchStatus)
{
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        // CUDA-DET-CE.1: test-only device launch has no Driver API equivalent.
        // A host launch would remove the nested-DGL behavior under test.
        *launchStatus = static_cast<unsigned int>(
            cudaGraphLaunch(graphExec, cudaStreamGraphFireAndForget));
    }
}

__global__ void mlbasedNestedGraphSentinelKernel(const unsigned int* input,
                                                unsigned int* output)
{
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *output = *input + 1U;
    }
}

} // namespace

cudaError_t mlbasedGetDglTestKernel(CUfunction* const function) noexcept
{
    if (function == nullptr) {
        return cudaErrorInvalidValue;
    }
    return cudaGetFuncBySymbol(function, reinterpret_cast<const void*>(mlbasedDglTestKernel));
}

cudaError_t mlbasedGetNestedGraphSentinelKernel(CUfunction* const function) noexcept
{
    if (function == nullptr) {
        return cudaErrorInvalidValue;
    }
    return cudaGetFuncBySymbol(
        function, reinterpret_cast<const void*>(mlbasedNestedGraphSentinelKernel));
}

cudaError_t ml_based_get_checked_dgl_test_kernel(CUfunction* const function) noexcept
{
    if (function == nullptr) {
        return cudaErrorInvalidValue;
    }
    return cudaGetFuncBySymbol(
        function, reinterpret_cast<const void*>(mlbasedCheckedDglTestKernel));
}
