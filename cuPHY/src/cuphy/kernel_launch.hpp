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

#if !defined(KERNEL_LAUNCH_HPP_INCLUDED_)
#define KERNEL_LAUNCH_HPP_INCLUDED_

#include <array>
#include <tuple>
#include <utility>
#include <cuda.h>
#include <cuda_runtime.h>
#include "cuphy.h"
#include "cuphy_internal.h"
#include "memtrace.h"

namespace cuphy_utils
{

////////////////////////////////////////////////////////////////////////
// launch_kernel_driver()
// Launches a kernel with cuLaunchKernel(). Arguments are converted to the
// kernel's parameter types first, allowing only the implicit conversions
// that <<<>>> allows.
template <typename... Params, typename... Args>
[[nodiscard]] cuphyStatus_t launch_kernel_driver(void (*kernel)(Params...),
                                                 dim3         grid,
                                                 dim3         block,
                                                 uint32_t     shmem,
                                                 cudaStream_t strm,
                                                 Args&&...    args)
{
    static_assert(sizeof...(Params) == sizeof...(Args), "kernel argument count mismatch");
    std::tuple<Params...> params = {std::forward<Args>(args)...};

    cudaFunction_t func;
    {
        MemtraceDisableScope md;
        const cudaError_t e = cudaGetFuncBySymbol(&func, reinterpret_cast<const void*>(kernel));
        if(cudaSuccess != e)
        {
            DEBUG_PRINTF("cudaGetFuncBySymbol failed: cudaError_t %d\n", static_cast<int>(e));
            return CUPHY_STATUS_INTERNAL_ERROR;
        }
    }
    return std::apply(
        [&](auto&... p) {
            std::array<void*, sizeof...(p)> kernel_args = {static_cast<void*>(&p)...};

            const CUresult r = cuLaunchKernel(static_cast<CUfunction>(func),
                                              grid.x, grid.y, grid.z,
                                              block.x, block.y, block.z,
                                              shmem,
                                              static_cast<CUstream>(strm),
                                              kernel_args.data(),
                                              nullptr);
            if(CUDA_SUCCESS != r)
            {
                const char* msg = nullptr;
                cuGetErrorString(r, &msg);
                DEBUG_PRINTF("cuLaunchKernel failed: %s\n", msg ? msg : "unknown error");
                return CUPHY_STATUS_INTERNAL_ERROR;
            }
            return CUPHY_STATUS_SUCCESS;
        },
        params);
}

} // namespace cuphy_utils

#endif // !defined(KERNEL_LAUNCH_HPP_INCLUDED_)
