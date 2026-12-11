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

#ifndef GPU3GPPCHAN_MEX_CUDA_CONTEXT_HPP
#define GPU3GPPCHAN_MEX_CUDA_CONTEXT_HPP

#include "mex.h"

#include <cuda.h>

#include <stdexcept>
#include <string>

namespace gpu3gppchan::matlab {

/**
 * Throws a C++ exception for a failed CUDA Driver API call.
 *
 * @param[in] result CUDA Driver API result to check.
 * @param[in] file Source file containing the checked call.
 * @param[in] line Source line containing the checked call.
 */
inline void checkCudaResult(CUresult result, const char* file, int line)
{
    if (result == CUDA_SUCCESS) {
        return;
    }

    const char* error = "unknown CUDA driver error";
    (void)cuGetErrorString(result, &error);
    throw std::runtime_error(
        "CUDA error (" + std::string{file} + ':' + std::to_string(line) + "): " + error);
}

#define GPU3GPPCHAN_MEX_CUDA_CHECK(call)                                    \
    ::gpu3gppchan::matlab::checkCudaResult((call), __FILE__, __LINE__)

/**
 * CUDA context state owned or borrowed by a MEX wrapper.
 */
struct CudaContext {
    CUcontext handle{};          //!< Current or retained CUDA context.
    CUdevice device{};           //!< Device associated with a retained primary context.
    bool retained_primary{};     //!< Whether this wrapper retained the primary context.
    bool established_current{};  //!< Whether this wrapper made the context current.
};

/**
 * Acquires a usable CUDA context for a MEX wrapper.
 *
 * Reuses an external current context without taking ownership. When the current
 * context is the device primary context, every handle retains its own matching
 * primary-context reference. Otherwise, retains the first CUDA-visible device's
 * primary context and makes it current.
 * `CUDA_VISIBLE_DEVICES` remaps this ordinal before the Driver API sees it.
 *
 * @param[out] context Context state populated by this function.
 */
inline void acquireCudaContext(CudaContext& context)
{
    GPU3GPPCHAN_MEX_CUDA_CHECK(cuInit(0));
    GPU3GPPCHAN_MEX_CUDA_CHECK(cuCtxGetCurrent(&context.handle));
    if (context.handle != nullptr) {
        GPU3GPPCHAN_MEX_CUDA_CHECK(cuCtxGetDevice(&context.device));
        CUcontext primaryContext{};
        GPU3GPPCHAN_MEX_CUDA_CHECK(
            cuDevicePrimaryCtxRetain(&primaryContext, context.device));
        if (primaryContext == context.handle) {
            context.retained_primary = true;
        } else {
            (void)cuDevicePrimaryCtxRelease(context.device);
        }
        return;
    }

    GPU3GPPCHAN_MEX_CUDA_CHECK(cuDeviceGet(&context.device, 0));
    GPU3GPPCHAN_MEX_CUDA_CHECK(
        cuDevicePrimaryCtxRetain(&context.handle, context.device));
    context.retained_primary = true;
    GPU3GPPCHAN_MEX_CUDA_CHECK(cuCtxSetCurrent(context.handle));
    context.established_current = true;
}

/**
 * Makes a previously acquired CUDA context current.
 *
 * @param[in] context Context state returned by acquireCudaContext().
 */
inline void makeCudaContextCurrent(const CudaContext& context)
{
    if (context.handle != nullptr) {
        GPU3GPPCHAN_MEX_CUDA_CHECK(cuCtxSetCurrent(context.handle));
    }
}

/**
 * Releases a primary context retained by acquireCudaContext().
 *
 * A current-context binding established by this wrapper is cleared. Borrowed
 * current-context bindings are left unchanged. The supplied state is reset in
 * all cases.
 *
 * @param[in,out] context Context state to release and reset.
 */
inline void releaseCudaContext(CudaContext& context) noexcept
{
    if (context.established_current) {
        CUcontext current_context{};
        if (cuCtxGetCurrent(&current_context) == CUDA_SUCCESS &&
            current_context == context.handle) {
            (void)cuCtxSetCurrent(nullptr);
        }
    }
    if (context.retained_primary) {
        (void)cuDevicePrimaryCtxRelease(context.device);
    }
    context = {};
}

} // namespace gpu3gppchan::matlab

#endif // GPU3GPPCHAN_MEX_CUDA_CONTEXT_HPP
