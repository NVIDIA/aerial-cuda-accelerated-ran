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

#ifndef CUMAC_AIRAN_INFERENCE_LAUNCH_CUH_
#define CUMAC_AIRAN_INFERENCE_LAUNCH_CUH_

// Kernel launch helper: kernels run through cuLaunchKernel() with explicit arguments, not the <<<>>> syntax. A kernel's
// driver handle comes from cudaGetFuncBySymbol(), the CE.1 exception for kernels compiled into the host binary.

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <tuple>
#include <utility>

namespace cumac_ml::airan {

/**
 * The driver handle of a kernel of this binary in the current context.
 *
 * @param[in]  kernel the kernel
 * @param[out] fn     its handle
 * @return CUDA_SUCCESS; CUDA_ERROR_NOT_FOUND when the lookup fails
 */
template <typename... KernelArgs>
[[nodiscard]] CUresult kernelFunction(void (*kernel)(KernelArgs...), CUfunction* fn) noexcept
{
    cudaFunction_t found = nullptr;
    if (cudaGetFuncBySymbol(&found, reinterpret_cast<const void*>(kernel)) != cudaSuccess || found == nullptr) {
        return CUDA_ERROR_NOT_FOUND;
    }
    *fn = found;
    return CUDA_SUCCESS;
}

/**
 * Enqueues `kernel` on `stream` with cuLaunchKernel(). The handle is looked up on every call because a handle belongs to the
 * context it was looked up in. Not a critical-phase call: on the slot path the stage's prebuilt graphs replay the kernels.
 *
 * @param[in] kernel      the kernel
 * @param[in] grid        grid dimensions
 * @param[in] block       block dimensions
 * @param[in] sharedBytes dynamic shared memory per block
 * @param[in] stream      an explicit stream
 * @param[in] args        the kernel's arguments, each converted to the kernel's declared parameter type first
 * @return the launch status, which the caller must check; CUDA_SUCCESS means that the kernel is enqueued, not that it ran
 */
template <typename... KernelArgs, typename... Args>
[[nodiscard]] CUresult launchKernel(void (*kernel)(KernelArgs...), dim3 grid, dim3 block, std::size_t sharedBytes,
                                    CUstream stream, Args&&... args)
{
    static_assert(sizeof...(KernelArgs) == sizeof...(Args), "argument count does not match the kernel signature");
    CUfunction     fn    = nullptr;
    const CUresult found = kernelFunction(kernel, &fn);
    if (found != CUDA_SUCCESS) {
        return found;
    }
    std::tuple<KernelArgs...> params{std::forward<Args>(args)...};
    return std::apply(
        [&](auto&... p) {
            void* ptrs[sizeof...(KernelArgs) + 1] = {static_cast<void*>(&p)..., nullptr};
            return cuLaunchKernel(fn, grid.x, grid.y, grid.z, block.x, block.y, block.z,
                                  static_cast<unsigned int>(sharedBytes), stream, ptrs, nullptr);
        },
        params);
}

}  // namespace cumac_ml::airan

#endif  // CUMAC_AIRAN_INFERENCE_LAUNCH_CUH_
