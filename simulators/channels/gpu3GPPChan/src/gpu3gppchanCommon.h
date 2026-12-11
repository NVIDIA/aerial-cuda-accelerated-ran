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

#if !defined(GPU3GPPCHAN_COMMON_INCLUDED_)
#define GPU3GPPCHAN_COMMON_INCLUDED_

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdio.h>
#include <iostream>
#include <stdexcept>
#include <string>
#include "hdf5.h"
#include "cuda.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "cuComplex.h"
#include <curand.h>

// copied function generate_native_HDF5_fp16_type() from aerial_sdk/cuPHY/src/cuphy_hdf5/cuphy_hdf5.cpp, which creates __half to be used in saving to hdf5
////////////////////////////////////////////////////////////////////////
// generate_native_HDF5_fp16_type()
// Note: caller should call H5Tclose() on the returned type
hid_t generate_native_HDF5_fp16_type();

/**
 * @brief helper function to write a dataset to hdf5 file
 * 
 * @tparam T data type of the data, used to copy from GPU to CPU
 * @param[in] fileId Caller-owned HDF5 file identifier.
 * @param[in] datasetName Name of the dataset to create.
 * @param[in] dataType HDF5 datatype matching T.
 * @param[in] dataGpu Device data to copy to the dataset.
 * @param[in] dims Dataset dimensions.
 * @param[in] rank Number of dimensions.
 */
template <typename T>
void writeHdf5DatasetFromGpu(hid_t & fileId, const char * datasetName, hid_t & dataType, void * dataGpu, hsize_t * dims, uint8_t & rank);

namespace gpu3gppchan::detail {

//! Maximum number of links whose random uploads share one host staging buffer.
inline constexpr uint32_t randomStagingLinkCapacity = 8;

// Keeps HDF5 ownership local when an output operation throws.
class ScopedHdf5Handle final
{
public:
    /**
     * Take ownership of a valid HDF5 handle.
     * @param[in] handle Owned HDF5 resource identifier.
     * @param[in] closeFunction HDF5 close function matching the resource kind.
     * @throws std::runtime_error If handle is negative.
     */
    explicit ScopedHdf5Handle(hid_t handle, herr_t (*closeFunction)(hid_t)) :
        m_handle(handle), m_closeFunction(closeFunction)
    {
        if (handle < 0)
        {
            throw std::runtime_error("Failed to create HDF5 resource");
        }
    }
    /** Release the owned handle through its close function without throwing. */
    ~ScopedHdf5Handle() noexcept
    {
        if (m_closeFunction(m_handle) < 0)
        {
            fprintf(stderr, "HDF5 cleanup error: failed to close handle %lld\n",
                    static_cast<long long>(m_handle));
        }
    }
    ScopedHdf5Handle(const ScopedHdf5Handle&) = delete;
    ScopedHdf5Handle& operator=(const ScopedHdf5Handle&) = delete;
    ScopedHdf5Handle(ScopedHdf5Handle&&) = delete;
    ScopedHdf5Handle& operator=(ScopedHdf5Handle&&) = delete;

private:
    hid_t m_handle{-1};
    herr_t (*m_closeFunction)(hid_t){};
};

} // namespace gpu3gppchan::detail

#define CHECK_CURESULT(status) \
    do { \
        CUresult cuStatus = (status); \
        if (cuStatus != CUDA_SUCCESS) { \
            const char* cuErrorString = nullptr; \
            (void)cuGetErrorString(cuStatus, &cuErrorString); \
            throw std::runtime_error( \
                std::string("CUDA driver error: ") + \
                (cuErrorString != nullptr ? cuErrorString : "unknown CUDA error") + \
                " at line " + std::to_string(__LINE__) + " in file " + __FILE__); \
        } \
    } while (0)

// Destructors must not throw. Cleanup failures are reported without terminating
// the embedding process or masking an exception already in flight.
#define CHECK_CURESULT_NOEXCEPT(status) \
    do { \
        CUresult cuStatus = (status); \
        if (cuStatus != CUDA_SUCCESS) { \
            const char* cuErrorString = nullptr; \
            (void)cuGetErrorString(cuStatus, &cuErrorString); \
            fprintf(stderr, "CUDA cleanup error: %s at line %d in file %s\n", \
                    cuErrorString != nullptr ? cuErrorString : "unknown CUDA error", \
                    __LINE__, __FILE__); \
        } \
    } while (0)

#define CHECK_CUDAERROR(status) \
    do { \
        cudaError_t cudaStatus = (status); \
        if (cudaStatus != cudaSuccess) { \
            throw std::runtime_error( \
                std::string("CUDA runtime error: ") + cudaGetErrorString(cudaStatus) + \
                " at line " + std::to_string(__LINE__) + " in file " + __FILE__); \
        } \
    } while (0)

#define CHECK_CURANDERROR(status) \
    do { \
        curandStatus_t curandStatus = (status); \
        if (curandStatus != CURAND_STATUS_SUCCESS) { \
            throw std::runtime_error( \
                std::string("cuRAND error: status ") + \
                std::to_string(static_cast<int>(curandStatus)) + \
                " at line " + std::to_string(__LINE__) + " in file " + __FILE__); \
        } \
    } while (0)

// Retain Runtime context initialization for callers using CUDA Runtime pointers.
#define CHECK_CUDAERROR_NOEXCEPT(status) \
    do { \
        const cudaError_t cudaStatus = (status); \
        if (cudaStatus != cudaSuccess) { \
            fprintf(stderr, "CUDA cleanup error: %s at line %d in file %s\n", \
                    cudaGetErrorString(cudaStatus), __LINE__, __FILE__); \
        } \
    } while (0)

#define CHECK_HDF5(status) \
    do { \
        if ((status) < 0) { \
            throw std::runtime_error(std::string("HDF5 error: ") + #status + \
                " at line " + std::to_string(__LINE__) + " in file " + __FILE__); \
        } \
    } while (0)

namespace gpu3gppchan::detail {

/**
 * Finish local asynchronous uploads before their host staging storage is released.
 */
class ScopedStreamCompletion final
{
public:
    /**
     * Keep a stream completion check armed during local-buffer ownership.
     * @param[in] stream Explicit stream whose pending work references local storage.
     */
    explicit ScopedStreamCompletion(cudaStream_t stream) : m_stream(stream) {}
    /** Complete pending work without replacing an exception already in flight. */
    ~ScopedStreamCompletion() noexcept
    {
        if (m_pending)
        {
            CHECK_CURESULT_NOEXCEPT(cuStreamSynchronize(m_stream));
        }
    }
    ScopedStreamCompletion(const ScopedStreamCompletion&) = delete;
    ScopedStreamCompletion& operator=(const ScopedStreamCompletion&) = delete;
    /** Complete queued uploads, propagating errors while keeping unwind cleanup armed. */
    void complete()
    {
        CHECK_CURESULT(cuStreamSynchronize(m_stream));
        m_pending = false;
    }
private:
    cudaStream_t m_stream;
    bool m_pending{true};
};

/**
 * Validate a device-indexed element count before multiplying or allocating it.
 * @param[in] dimensions Positive factors in the element count.
 * @param[in] elementSize Size in bytes of one element.
 * @return A count representable by the channel's uint32 indices and host allocation size.
 * @throws std::invalid_argument If an element or byte count would overflow.
 */
inline uint32_t checkedElementCount(std::initializer_list<uint32_t> dimensions, size_t elementSize)
{
    uint32_t count = 1;
    for (const uint32_t dimension : dimensions)
    {
        if (dimension == 0 || count > std::numeric_limits<uint32_t>::max() / dimension)
        {
            throw std::invalid_argument("Channel element count exceeds uint32_t range");
        }
        count *= dimension;
    }
    if (elementSize != 0 && count > std::numeric_limits<size_t>::max() / elementSize)
    {
        throw std::invalid_argument("Channel allocation exceeds host byte-count capacity");
    }
    return count;
}

/**
 * Write host data while retaining ownership of the caller's HDF5 file.
 * @param[in] fileId Caller-owned file handle.
 * @param[in] datasetName Dataset name to create.
 * @param[in] dataType Memory and dataset datatype.
 * @param[in] data Host data; may be null only for an empty dataset.
 * @param[in] dims Dataset dimensions.
 * @param[in] rank Number of dimensions.
 * @throws std::invalid_argument If arguments are invalid.
 * @throws std::runtime_error If HDF5 creation or writing fails.
 */
void writeHdf5DatasetFromHost(hid_t fileId, const char* datasetName, hid_t dataType,
                            const void* data, const hsize_t* dims, uint8_t rank);

/**
 * Release an owned device allocation and clear its pointer, reporting cleanup errors.
 * @param[in,out] pointer Device allocation to free; null pointers are ignored.
 */
template <typename T>
void releaseDevice(T*& pointer) noexcept
{
    if (pointer != nullptr)
    {
        CHECK_CUDAERROR_NOEXCEPT(cudaFree(pointer));
        pointer = nullptr;
    }
}

/**
 * Release a buffer allocated through the Driver API and clear its pointer.
 * @param[in,out] pointer Driver allocation to free; null pointers are ignored.
 */
template <typename T>
void releaseDriverDevice(T*& pointer) noexcept
{
    if (pointer != nullptr)
    {
        CHECK_CURESULT_NOEXCEPT(cuMemFree(reinterpret_cast<CUdeviceptr>(pointer)));
        pointer = nullptr;
    }
}

} // namespace gpu3gppchan::detail

// Public configuration checks must propagate to callers, including Python.
#define ASSERT(condition, message) \
    do { \
        if (!(condition)) { \
            throw std::invalid_argument( \
                std::string("Assertion failed: (") + #condition + "), " + (message) + \
                ", file: " + __FILE__ + ", line: " + std::to_string(__LINE__)); \
        } \
    } while (0)

static uint32_t getCudaDeviceArch() {
    int device;
    CHECK_CUDAERROR(cudaGetDevice(&device));

    int major = 0;
    int minor = 0;
    CHECK_CUDAERROR(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    CHECK_CUDAERROR(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));

    return static_cast<uint32_t>(major) * 100 + static_cast<uint32_t>(minor) * 10;
}

#endif // !defined(GPU3GPPCHAN_COMMON_INCLUDED_)
