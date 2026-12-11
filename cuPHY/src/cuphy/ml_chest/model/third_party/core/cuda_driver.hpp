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

#ifndef CUPHY_ML_CHEST_MODEL_CORE_CUDA_DRIVER_HPP
#define CUPHY_ML_CHEST_MODEL_CORE_CUDA_DRIVER_HPP

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace mlc {

// Internal launch/staging interfaces retain Runtime status types, not Runtime execution APIs.
inline cudaError_t to_runtime(CUresult result) noexcept {
    switch (result) {
        case CUDA_SUCCESS: return cudaSuccess;
        case CUDA_ERROR_INVALID_VALUE: return cudaErrorInvalidValue;
        case CUDA_ERROR_OUT_OF_MEMORY: return cudaErrorMemoryAllocation;
        case CUDA_ERROR_NOT_INITIALIZED: return cudaErrorInitializationError;
        case CUDA_ERROR_DEINITIALIZED: return cudaErrorCudartUnloading;
        case CUDA_ERROR_NO_DEVICE: return cudaErrorNoDevice;
        case CUDA_ERROR_INVALID_DEVICE: return cudaErrorInvalidDevice;
        case CUDA_ERROR_INVALID_CONTEXT: return cudaErrorDeviceUninitialized;
        case CUDA_ERROR_INVALID_HANDLE: return cudaErrorInvalidResourceHandle;
        case CUDA_ERROR_NOT_READY: return cudaErrorNotReady;
        case CUDA_ERROR_NOT_SUPPORTED: return cudaErrorNotSupported;
        case CUDA_ERROR_INVALID_IMAGE: return cudaErrorInvalidKernelImage;
        case CUDA_ERROR_NO_BINARY_FOR_GPU: return cudaErrorNoKernelImageForDevice;
        case CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES: return cudaErrorLaunchOutOfResources;
        case CUDA_ERROR_LAUNCH_FAILED: return cudaErrorLaunchFailure;
        case CUDA_ERROR_LAUNCH_TIMEOUT: return cudaErrorLaunchTimeout;
        case CUDA_ERROR_ILLEGAL_ADDRESS: return cudaErrorIllegalAddress;
        case CUDA_ERROR_ASSERT: return cudaErrorAssert;
        case CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED: return cudaErrorStreamCaptureUnsupported;
        case CUDA_ERROR_STREAM_CAPTURE_INVALIDATED: return cudaErrorStreamCaptureInvalidated;
        default: return cudaErrorUnknown;
    }
}

inline const char* driver_error_string(CUresult result) noexcept {
    const char* text = nullptr;
    return cuGetErrorString(result, &text) == CUDA_SUCCESS && text ? text : "CUDA Driver error";
}

class CudaInitError final : public std::runtime_error {
public:
    CudaInitError(CUresult result, const char* operation)
        : std::runtime_error(std::string(operation) + ": " + driver_error_string(result)), status(to_runtime(result)) {}
    CudaInitError(cudaError_t result, const char* operation)
        : std::runtime_error(std::string(operation) + ": CUDA status " + std::to_string(static_cast<int>(result))), status(result) {}
    const cudaError_t status;
};

inline void check(CUresult result, const char* operation) {
    if (result != CUDA_SUCCESS) throw CudaInitError(result, operation);
}
inline void check(cudaError_t result, const char* operation) {
    if (result != cudaSuccess) throw CudaInitError(result, operation);
}

template <class T>
inline CUresult device_alloc(T** out, size_t bytes) noexcept {
    CUdeviceptr ptr = 0;
    const CUresult result = cuMemAlloc(&ptr, bytes);
    if (result == CUDA_SUCCESS) *out = reinterpret_cast<T*>(ptr);
    return result;
}
inline CUresult device_free(const void* ptr) noexcept {
    return ptr ? cuMemFree(reinterpret_cast<CUdeviceptr>(ptr)) : CUDA_SUCCESS;
}

inline bool explicit_stream(CUstream stream) noexcept {
    return stream && stream != CU_STREAM_LEGACY && stream != CU_STREAM_PER_THREAD;
}

// Init waits spin without changing the caller's stream policy after initialization.
class StreamSpinScope final {
public:
    explicit StreamSpinScope(CUstream stream) : m_stream(stream) {
        if (!explicit_stream(stream)) throw CudaInitError(CUDA_ERROR_INVALID_VALUE, "explicit init stream required");
        // An unset policy can be reported as -1, which cuStreamSetAttribute rejects.
        // Preserve the attributes verbatim, including that inherited/default state.
        check(cuStreamCreate(&m_saved, CU_STREAM_NON_BLOCKING), "create init stream attribute snapshot");
        CUresult result = cuStreamCopyAttributes(m_saved, stream);
        CUstreamAttrValue spin{};
        spin.syncPolicy = CU_SYNC_POLICY_SPIN;
        if (result == CUDA_SUCCESS) {
            result = cuStreamSetAttribute(stream, CU_STREAM_ATTRIBUTE_SYNCHRONIZATION_POLICY, &spin);
        }
        if (result != CUDA_SUCCESS) {
            (void)cuStreamDestroy(m_saved);
            check(result, "save init stream attributes/set spin policy");
        }
    }
    ~StreamSpinScope() {
        (void)cuStreamCopyAttributes(m_stream, m_saved);
        (void)cuStreamDestroy(m_saved);
    }
    StreamSpinScope(const StreamSpinScope&) = delete;
    StreamSpinScope& operator=(const StreamSpinScope&) = delete;
private:
    CUstream m_stream;
    CUstream m_saved{};
};

// Retain the caller's current context, including execution-affinity/green partitions.
class ContextScope final {
public:
    explicit ContextScope(CUcontext context) noexcept : m_status(cuCtxPushCurrent(context)) {}
    ~ContextScope() { if (m_status == CUDA_SUCCESS) { CUcontext popped{}; (void)cuCtxPopCurrent(&popped); } }
    ContextScope(const ContextScope&) = delete;
    ContextScope& operator=(const ContextScope&) = delete;
    CUresult status() const noexcept { return m_status; }
private:
    CUresult m_status;
};

} // namespace mlc

#endif // CUPHY_ML_CHEST_MODEL_CORE_CUDA_DRIVER_HPP
