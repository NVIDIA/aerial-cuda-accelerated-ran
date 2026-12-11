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

#ifndef CUPHY_MLBASED_DGL_TEST_KERNEL_HPP
#define CUPHY_MLBASED_DGL_TEST_KERNEL_HPP

#include <cuda.h>
#include <cuda_runtime_api.h>

/**
 * Resolve the CUDA test kernel that launches a device graph fire-and-forget.
 * @param[out] function receives the resolved kernel function
 * @return cudaSuccess, cudaErrorInvalidValue when function is null, or the
 * status returned by cudaGetFuncBySymbol
 */
[[nodiscard]] cudaError_t mlbasedGetDglTestKernel(CUfunction* function) noexcept;

/**
 * @brief Resolve the test kernel that writes one more than its input sentinel.
 * @param[out] function Receives the resolved kernel function on success.
 * @return cudaErrorInvalidValue when function is null; otherwise the status
 * returned by cudaGetFuncBySymbol, including cudaSuccess on success.
 */
[[nodiscard]] cudaError_t mlbasedGetNestedGraphSentinelKernel(CUfunction* function) noexcept;

/**
 * @brief Resolve the test kernel taking (graphExec, launchStatus). It records the
 * device-side cudaGraphLaunch return value in caller-owned device storage.
 * @param[out] function Receives the resolved kernel function when successful.
 * @return cudaSuccess, cudaErrorInvalidValue when function is null, or the
 * status returned by cudaGetFuncBySymbol.
 */
[[nodiscard]] cudaError_t ml_based_get_checked_dgl_test_kernel(CUfunction* function) noexcept;

#endif // CUPHY_MLBASED_DGL_TEST_KERNEL_HPP
