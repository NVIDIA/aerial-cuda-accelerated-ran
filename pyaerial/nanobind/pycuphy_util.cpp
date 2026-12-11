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

#include <algorithm>
#include <cstring>
#include <functional>
#include <iterator>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/complex.h>
#include <nanobind/ndarray.h>

#include "cuphy.h"
#include "cuphy.hpp"
#include "cuphy_api.h"
#include "utils.cuh"
#include "pycuphy_util.hpp"
#include "tensor_desc.hpp"
#include "cuda_array_interface.hpp"

namespace nb = nanobind;

namespace pycuphy {


template <typename T>
numpy_array<T> deviceToNumpy(uint64_t deviceAddr,
                             uint64_t hostAddr,
                             const nb::list& dimensions,
                             uint64_t cuStream) {
    int nDim = dimensions.size();

    // T needs to be either std::complex<float> or float.
    // TODO: Fix this hack where we need to determine types based on T as it restricts
    // the use of this function.
    cuphyDataType_t deviceDataType, hostDataType;
    if(std::is_same<T, std::complex<float>>::value) {
        deviceDataType = CUPHY_C_16F;
        hostDataType = CUPHY_C_32F;
    }
    else if(std::is_same<T, float>::value) {
        deviceDataType = CUPHY_R_32F;
        hostDataType = CUPHY_R_32F;
    }
    else {
        throw std::runtime_error("deviceToNumpy: Unsupported data type!");
    }

    if(nDim == 2) {
        int dim0 = nb::cast<int>(dimensions[0]);
        int dim1 = nb::cast<int>(dimensions[1]);

        cuphy::tensor_device deviceTensor = cuphy::tensor_device((void*)deviceAddr, deviceDataType, dim0, dim1, cuphy::tensor_flags::align_tight);
        cuphy::tensor_pinned hostTensor = cuphy::tensor_pinned((void*)hostAddr, hostDataType, dim0, dim1, cuphy::tensor_flags::align_tight);

        hostTensor.convert(deviceTensor, (cudaStream_t)cuStream);
        CUDA_CHECK(cudaStreamSynchronize((cudaStream_t)cuStream));
        return hostToNumpy<T>((T*)hostAddr, dim0, dim1);
    }

    else if(nDim ==3) {
        int dim0 = nb::cast<int>(dimensions[0]);
        int dim1 = nb::cast<int>(dimensions[1]);
        int dim2 = nb::cast<int>(dimensions[2]);

        cuphy::tensor_device deviceTensor = cuphy::tensor_device((void*)deviceAddr, deviceDataType, dim0, dim1, dim2, cuphy::tensor_flags::align_tight);
        cuphy::tensor_pinned hostTensor = cuphy::tensor_pinned((void*)hostAddr, hostDataType, dim0, dim1, dim2, cuphy::tensor_flags::align_tight);

        hostTensor.convert(deviceTensor, (cudaStream_t)cuStream);
        CUDA_CHECK(cudaStreamSynchronize((cudaStream_t)cuStream));
        return hostToNumpy<T>((T*)hostAddr, dim0, dim1, dim2);
    }

    else {
        throw std::runtime_error("\nInvalid tensor dimensions!\n");
    }
}

// Explicit instantiations.
template numpy_array<float> deviceToNumpy(uint64_t deviceAddr,
                                          uint64_t hostAddr,
                                          const nb::list& dimensions,
                                          uint64_t cuStream);
template numpy_array<std::complex<float>> deviceToNumpy(uint64_t deviceAddr,
                                                        uint64_t hostAddr,
                                                        const nb::list& dimensions,
                                                        uint64_t cuStream);


void complexHalfToComplexFloat(uint64_t pComplexHalfAddr,
                               uint64_t pComplexFloatAddr,
                               const nb::list& dimensions,
                               uint64_t cuStream) {
    const int nDim = dimensions.size();
    if(nDim == 2) {
        const int dim0 = nb::cast<int>(dimensions[0]);
        const int dim1 = nb::cast<int>(dimensions[1]);

        cuphy::tensor_device src = cuphy::tensor_device((void*)pComplexHalfAddr, CUPHY_C_16F, dim0, dim1, cuphy::tensor_flags::align_tight);
        cuphy::tensor_device target = cuphy::tensor_device((void*)pComplexFloatAddr, CUPHY_C_32F, dim0, dim1, cuphy::tensor_flags::align_tight);

        target.convert(src, (cudaStream_t)cuStream);
        CUDA_CHECK(cudaStreamSynchronize((cudaStream_t)cuStream));
    }

    else if(nDim ==3) {
        const int dim0 = nb::cast<int>(dimensions[0]);
        const int dim1 = nb::cast<int>(dimensions[1]);
        const int dim2 = nb::cast<int>(dimensions[2]);

        cuphy::tensor_device src = cuphy::tensor_device((void*)pComplexHalfAddr, CUPHY_C_16F, dim0, dim1, dim2, cuphy::tensor_flags::align_tight);
        cuphy::tensor_device target = cuphy::tensor_device((void*)pComplexFloatAddr, CUPHY_C_32F, dim0, dim1, dim2, cuphy::tensor_flags::align_tight);

        target.convert(src, (cudaStream_t)cuStream);
        CUDA_CHECK(cudaStreamSynchronize((cudaStream_t)cuStream));
    }

    else {
        throw std::runtime_error("\nInvalid tensor dimensions!\n");
    }
}


template <typename T>
void fromNumpyBitArray(float* src, T* dst, uint32_t npDim0, uint32_t npDim1) {

    static_assert(std::is_integral<T>::value, "Integral destination required.");

    const int ELEMENT_SIZE = sizeof(T) * 8;

    for(uint32_t col = 0; col < npDim1; col++) {
        for(int row = 0; row < npDim0; row += ELEMENT_SIZE) {
            T bits = 0;

            for(int o = 0; o < ELEMENT_SIZE; o++) {
                if(row + o < npDim0) {
                    float bit = *(src + (npDim1 * (row + o) + col));
                    T bit_0 = (T)bit & 0x1;
                    bits |= (bit_0 << o);
                }
            }

            // Target address. Set the data.
            T* dstElem = dst + (row / ELEMENT_SIZE) + (npDim0 / ELEMENT_SIZE) * col;
            *dstElem = bits;
        }
    }
}

// Explicit instantiations.
template void fromNumpyBitArray(float* src, uint32_t* dst, uint32_t npDim0, uint32_t npDim1);


template <typename T>
void toNumpyBitArray(T* src, float* dst, uint32_t dstDim0, uint32_t dstDim1) {

    static_assert(std::is_integral<T>::value, "Integral source required.");

    const int ELEMENT_SIZE = sizeof(T) * 8;

    uint32_t srcDim0 = (dstDim0 + ELEMENT_SIZE - 1) / ELEMENT_SIZE;
    for(uint32_t col = 0; col < dstDim1; col++) {
        for(uint32_t row = 0; row < dstDim0; row += ELEMENT_SIZE) {
            T* srcElem = src + srcDim0 * col + (row / ELEMENT_SIZE);
            for(int o = 0; o < ELEMENT_SIZE && (row + o < dstDim0); o++) {
                T bit = ((*srcElem & (1 << o)) >> o) & 1;
                float* dstElem = dst + dstDim1 * (row + o) + col;
                *dstElem = (float)bit;
            }
        }
    }
}

// Explicit instantiations.
template void toNumpyBitArray(uint32_t* src, float* dst, uint32_t dstDim0, uint32_t dstDim1);
template void toNumpyBitArray(uint8_t* src, float* dst, uint32_t dstDim0, uint32_t dstDim1);


template <typename T>
numpy_array<T> hostToNumpy(T* dataPtr, uint32_t dim0) {
    return hostToNumpy<T>(dataPtr, {dim0}, {});
}

// Explicit instantiations.
template numpy_array<float> hostToNumpy(float* dataPtr, uint32_t dim0);
template numpy_array<std::complex<float>> hostToNumpy(std::complex<float>* dataPtr, uint32_t dim0);


template <typename T>
numpy_array<T> hostToNumpy(T* dataPtr, uint32_t dim0, uint32_t dim1) {
    return hostToNumpy<T>(dataPtr, {dim0, dim1}, {});
}

// Explicit instantiations.
template numpy_array<float> hostToNumpy(float* dataPtr, uint32_t dim0, uint32_t dim1);
template numpy_array<std::complex<float>> hostToNumpy(std::complex<float>* dataPtr, uint32_t dim0, uint32_t dim1);


template <typename T>
numpy_array<T> hostToNumpy(T* dataPtr, uint32_t dim0, uint32_t dim1, uint32_t dim2) {
    return hostToNumpy<T>(dataPtr, {dim0, dim1, dim2}, {});
}

// Explicit instantiations.
template numpy_array<float> hostToNumpy(float* dataPtr, uint32_t dim0, uint32_t dim1, uint32_t dim2);
template numpy_array<std::complex<float>> hostToNumpy(std::complex<float>* dataPtr, uint32_t dim0, uint32_t dim1, uint32_t dim2);


template <typename T>
numpy_array<T> hostToNumpy(T* dataPtr, uint32_t dim0, uint32_t dim1, uint32_t dim2, uint32_t dim3) {
    return hostToNumpy<T>(dataPtr, {dim0, dim1, dim2, dim3}, {});
}

// Explicit instantiations.
template numpy_array<float> hostToNumpy(float* dataPtr, uint32_t dim0, uint32_t dim1, uint32_t dim2, uint32_t dim3);
template numpy_array<std::complex<float>> hostToNumpy(std::complex<float>* dataPtr, uint32_t dim0, uint32_t dim1, uint32_t dim2, uint32_t dim3);


template <typename T>
numpy_array<T> hostToNumpy(T* dataPtr, uint32_t dim0, uint32_t dim1, uint32_t dim2, uint32_t dim3, uint32_t dim4) {
    return hostToNumpy<T>(dataPtr, {dim0, dim1, dim2, dim3, dim4}, {});
}

// Explicit instantiations.
template numpy_array<float> hostToNumpy(float* dataPtr, uint32_t dim0, uint32_t dim1, uint32_t dim2, uint32_t dim3, uint32_t dim4);
template numpy_array<std::complex<float>> hostToNumpy(std::complex<float>* dataPtr, uint32_t dim0, uint32_t dim1, uint32_t dim2, uint32_t dim3, uint32_t dim4);

template <typename T>
numpy_array<T> hostToNumpy(T* dataPtr, const std::vector<size_t>& dims, const std::vector<size_t>& strides) {
    std::vector<int64_t> element_strides;
    if(strides.empty()) {
        int64_t stride = 1;
        std::transform(begin(dims), end(dims), back_inserter(element_strides),
        [stride] (const auto e) mutable {
            const auto prev = std::exchange(stride, stride * e);
            return prev; }
        );
    }
    else {
        std::transform(begin(strides), end(strides),
                       back_inserter(element_strides),
                       [](const size_t stride) {
                           return static_cast<int64_t>(stride / sizeof(T));
                       });
    }
    nb::capsule owner(dataPtr, [](void*) noexcept {});
    return numpy_array<T>(dataPtr,
                          dims.size(),
                          dims.data(),
                          owner,
                          element_strides.data());
}

// Explicit instantiations.
template numpy_array<float> hostToNumpy(float* dataPtr, const std::vector<size_t>& dims, const std::vector<size_t>& strides);
template numpy_array<int> hostToNumpy(int* dataPtr, const std::vector<size_t>& dims, const std::vector<size_t>& strides);
template numpy_array<std::complex<float>> hostToNumpy(std::complex<float>* dataPtr, const std::vector<size_t>& dims, const std::vector<size_t>& strides);

template <typename T>
numpy_array<T> copyHostToNumpy(const T* dataPtr, const std::vector<size_t>& dims) {
    const size_t size = std::accumulate(dims.begin(), dims.end(), size_t{1},
                                        std::multiplies<size_t>{});
    auto copy = std::make_unique<T[]>(size);
    std::copy_n(dataPtr, size, copy.get());

    std::vector<int64_t> element_strides;
    int64_t stride = 1;
    std::transform(begin(dims), end(dims), back_inserter(element_strides),
                   [stride](const auto extent) mutable {
                       const auto previous = std::exchange(stride, stride * extent);
                       return previous;
                   });

    T* owned_data = copy.release();
    nb::capsule owner(owned_data, [](void* pointer) noexcept {
        delete[] static_cast<T*>(pointer);
    });
    return numpy_array<T>(owned_data,
                          dims.size(),
                          dims.data(),
                          owner,
                          element_strides.data());
}

template numpy_array<float> copyHostToNumpy(const float* dataPtr, const std::vector<size_t>& dims);

template <typename T, bool FortranOrder>
cuphy::tensor_device deviceFromNumpy(const ordered_host_array_view<T, FortranOrder>& array,
                                     void * inputDevPtr,
                                     cuphyDataType_t convertFromType,
                                     cuphyDataType_t convertToType,
                                     cuphy::tensor_flags hostTensorFlags,
                                     cuphy::tensor_flags deviceTensorFlags,
                                     cudaStream_t cuStream) {
    std::vector<int> dims(array.ndim());
    std::vector<int> strides(array.ndim());
    for (size_t i = 0; i < array.ndim(); ++i) {
        dims[i] = static_cast<int>(array.shape(i));
        strides[i] = static_cast<int>(array.stride(i) * array.itemsize());
    }

    cuphy::tensor_layout layout(array.ndim(), dims.data(), strides.data());
    cuphy::tensor_info info(convertToType, layout);
    cuphy::tensor_pinned hostTensor(convertFromType, layout, hostTensorFlags);
    cuphy::tensor_device deviceTensor(inputDevPtr, info, deviceTensorFlags);

    // Copy the array to pinned memory first.
    size_t nBytes = array.size() * sizeof(T);
    memcpy(hostTensor.addr(), array.data(), nBytes);

    // Obtain a tensor in device memory.
    deviceTensor.convert(hostTensor, cuStream);
    CUDA_CHECK(cudaStreamSynchronize(cuStream));

    return deviceTensor;
}

// Explicit instantiations.
template cuphy::tensor_device deviceFromNumpy<float>(
    const ordered_host_array_view<float, false>& array,
    void * inputDevPtr,
    cuphyDataType_t convertFromType,
    cuphyDataType_t convertToType,
    cuphy::tensor_flags hostTensorFlags,
    cuphy::tensor_flags deviceTensorFlags,
    cudaStream_t cuStream);
template cuphy::tensor_device deviceFromNumpy<std::complex<float>>(
    const ordered_host_array_view<std::complex<float>, false>& array,
    void * inputDevPtr,
    cuphyDataType_t convertFromType,
    cuphyDataType_t convertToType,
    cuphy::tensor_flags hostTensorFlags,
    cuphy::tensor_flags deviceTensorFlags,
    cudaStream_t cuStream);
template cuphy::tensor_device deviceFromNumpy<uint8_t>(
    const ordered_host_array_view<uint8_t, false>& array,
    void * inputDevPtr,
    cuphyDataType_t convertFromType,
    cuphyDataType_t convertToType,
    cuphy::tensor_flags hostTensorFlags,
    cuphy::tensor_flags deviceTensorFlags,
    cudaStream_t cuStream);
template cuphy::tensor_device deviceFromNumpy<float, true>(
    const ordered_host_array_view<float, true>& array,
    void * inputDevPtr,
    cuphyDataType_t convertFromType,
    cuphyDataType_t convertToType,
    cuphy::tensor_flags hostTensorFlags,
    cuphy::tensor_flags deviceTensorFlags,
    cudaStream_t cuStream);
template cuphy::tensor_device deviceFromNumpy<std::complex<float>, true>(
    const ordered_host_array_view<std::complex<float>, true>& array,
    void * inputDevPtr,
    cuphyDataType_t convertFromType,
    cuphyDataType_t convertToType,
    cuphy::tensor_flags hostTensorFlags,
    cuphy::tensor_flags deviceTensorFlags,
    cudaStream_t cuStream);


template <typename T, bool FortranOrder>
cuphy::tensor_device deviceFromNumpy(const ordered_host_array_view<T, FortranOrder>& array,
                                     void * inputDevPtr,
                                     cuphyDataType_t convertFromType,
                                     cuphyDataType_t convertToType,
                                     cuphy::tensor_flags tensorDescFlags,
                                     cudaStream_t cuStream) {
    return deviceFromNumpy<T, FortranOrder>(array,
                                     inputDevPtr,
                                     convertFromType,
                                     convertToType,
                                     cuphy::tensor_flags::align_tight,
                                     tensorDescFlags,
                                     cuStream);
}


// Explicit instantiations.
template cuphy::tensor_device deviceFromNumpy<float>(
    const ordered_host_array_view<float, false>& array,
    void * inputDevPtr,
    cuphyDataType_t convertFromType,
    cuphyDataType_t convertToType,
    cuphy::tensor_flags tensorDescFlags,
    cudaStream_t cuStream);
template cuphy::tensor_device deviceFromNumpy<std::complex<float>>(
    const ordered_host_array_view<std::complex<float>, false>& array,
    void * inputDevPtr,
    cuphyDataType_t convertFromType,
    cuphyDataType_t convertToType,
    cuphy::tensor_flags tensorDescFlags,
    cudaStream_t cuStream);
template cuphy::tensor_device deviceFromNumpy<uint8_t>(
    const ordered_host_array_view<uint8_t, false>& array,
    void * inputDevPtr,
    cuphyDataType_t convertFromType,
    cuphyDataType_t convertToType,
    cuphy::tensor_flags tensorDescFlags,
    cudaStream_t cuStream);
template cuphy::tensor_device deviceFromNumpy<float, true>(
    const ordered_host_array_view<float, true>& array,
    void * inputDevPtr,
    cuphyDataType_t convertFromType,
    cuphyDataType_t convertToType,
    cuphy::tensor_flags tensorDescFlags,
    cudaStream_t cuStream);
template cuphy::tensor_device deviceFromNumpy<std::complex<float>, true>(
    const ordered_host_array_view<std::complex<float>, true>& array,
    void * inputDevPtr,
    cuphyDataType_t convertFromType,
    cuphyDataType_t convertToType,
    cuphy::tensor_flags tensorDescFlags,
    cudaStream_t cuStream);
template cuphy::tensor_device deviceFromNumpy<__half, true>(
    const ordered_host_array_view<__half, true>& array,
    void * inputDevPtr,
    cuphyDataType_t convertFromType,
    cuphyDataType_t convertToType,
    cuphy::tensor_flags tensorDescFlags,
    cudaStream_t cuStream);
template cuphy::tensor_device deviceFromNumpy<int, true>(
    const ordered_host_array_view<int, true>& array,
    void * inputDevPtr,
    cuphyDataType_t convertFromType,
    cuphyDataType_t convertToType,
    cuphy::tensor_flags tensorDescFlags,
    cudaStream_t cuStream);


template <typename T, bool FortranOrder>
cuphy::tensor_device deviceFromNumpy(const ordered_host_array_view<T, FortranOrder>& array,
                                     cuphyDataType_t convertFromType,
                                     cuphyDataType_t convertToType,
                                     cuphy::tensor_flags tensorDescFlags,
                                     cudaStream_t cuStream) {
    std::vector<int> dims(array.ndim());
    std::vector<int> strides(array.ndim());
    for (size_t i = 0; i < array.ndim(); ++i) {
        dims[i] = static_cast<int>(array.shape(i));
        strides[i] = static_cast<int>(array.stride(i) * array.itemsize());
    }

    cuphy::tensor_layout layout(array.ndim(), dims.data(), strides.data());
    cuphy::tensor_pinned hostTensor(convertFromType, layout, cuphy::tensor_flags::align_tight);
    cuphy::tensor_device deviceTensor(convertToType, layout, tensorDescFlags);

    // Copy the array to pinned memory first.
    size_t nBytes = array.size() * sizeof(T);
    memcpy(hostTensor.addr(), array.data(), nBytes);

    // Obtain a tensor in device memory.
    deviceTensor.convert(hostTensor, cuStream);
    CUDA_CHECK(cudaStreamSynchronize(cuStream));

    return deviceTensor;
}

// Explicit instantiations.
template cuphy::tensor_device deviceFromNumpy<float>(
    const ordered_host_array_view<float, false>& array,
    cuphyDataType_t convertFromType,
    cuphyDataType_t convertToType,
    cuphy::tensor_flags tensorDescFlags,
    cudaStream_t cuStream);
template cuphy::tensor_device deviceFromNumpy<std::complex<float>>(
    const ordered_host_array_view<std::complex<float>, false>& array,
    cuphyDataType_t convertFromType,
    cuphyDataType_t convertToType,
    cuphy::tensor_flags tensorDescFlags,
    cudaStream_t cuStream);
template cuphy::tensor_device deviceFromNumpy<uint8_t>(
    const ordered_host_array_view<uint8_t, false>& array,
    cuphyDataType_t convertFromType,
    cuphyDataType_t convertToType,
    cuphy::tensor_flags tensorDescFlags,
    cudaStream_t cuStream);
template cuphy::tensor_device deviceFromNumpy<float, true>(
    const ordered_host_array_view<float, true>& array,
    cuphyDataType_t convertFromType,
    cuphyDataType_t convertToType,
    cuphy::tensor_flags tensorDescFlags,
    cudaStream_t cuStream);
template cuphy::tensor_device deviceFromNumpy<std::complex<float>, true>(
    const ordered_host_array_view<std::complex<float>, true>& array,
    cuphyDataType_t convertFromType,
    cuphyDataType_t convertToType,
    cuphy::tensor_flags tensorDescFlags,
    cudaStream_t cuStream);


template <typename T>
cuphy::tensor_device deviceFromCudaArray(const cuda_array_t<T>& cudaArray,
                                         void* pDevAddr,
                                         cuphyDataType_t convertFromType,
                                         cuphyDataType_t convertToType,
                                         cuphy::tensor_flags tensorDescFlags,
                                         cudaStream_t cuStream) {

    const std::vector<size_t>& vdims = cudaArray.get_shape();

    std::vector<int> dims(std::size(vdims));
    std::copy(vdims.begin(), vdims.end(), dims.begin());

    auto bufAddr = cudaArray.get_device_ptr();

    cuphy::tensor_layout layout(vdims.size(), dims.data(), nullptr);
    cuphy::tensor_info toInfo(convertToType, layout);

    if(!pDevAddr) {  // Additional device memory not pre-allocated.
        if(convertToType != convertFromType) {
            cuphy::tensor_info fromInfo(convertFromType, layout);
            cuphy::tensor_device fromTensor(bufAddr, fromInfo, tensorDescFlags);

            // Allocates device memory for the different type of array.
            cuphy::tensor_device toTensor(toInfo, tensorDescFlags);
            toTensor.convert(fromTensor, cuStream);
            return toTensor;
        }

        // Just wrap the cuPy array into cuPHY tensor (same device memory).
        cuphy::tensor_device toTensor(bufAddr, toInfo, tensorDescFlags);
        return toTensor;
    }

    // Pre-allocated device memory - copy the cuPy array content over.
    cuphy::tensor_info fromInfo(convertFromType, layout);
    cuphy::tensor_device fromTensor(bufAddr, fromInfo, tensorDescFlags);
    cuphy::tensor_device toTensor(pDevAddr, toInfo, tensorDescFlags);
    toTensor.convert(fromTensor, cuStream);
    return toTensor;
}

// Explicit instantiations.
template cuphy::tensor_device deviceFromCudaArray(const cuda_array_t<uint32_t>& cudaArray,
                                                  void* pDevAddr,
                                                  cuphyDataType_t convertFromType,
                                                  cuphyDataType_t convertToType,
                                                  cuphy::tensor_flags tensorDescFlags,
                                                  cudaStream_t cuStream);
template cuphy::tensor_device deviceFromCudaArray(const cuda_array_t<uint8_t>& cudaArray,
                                                  void* pDevAddr,
                                                  cuphyDataType_t convertFromType,
                                                  cuphyDataType_t convertToType,
                                                  cuphy::tensor_flags tensorDescFlags,
                                                  cudaStream_t cuStream);
template cuphy::tensor_device deviceFromCudaArray(const cuda_array_t<__half>& cudaArray,
                                                  void* pDevAddr,
                                                  cuphyDataType_t convertFromType,
                                                  cuphyDataType_t convertToType,
                                                  cuphy::tensor_flags tensorDescFlags,
                                                  cudaStream_t cuStream);
template cuphy::tensor_device deviceFromCudaArray(const cuda_array_t<float>& cudaArray,
                                                  void* pDevAddr,
                                                  cuphyDataType_t convertFromType,
                                                  cuphyDataType_t convertToType,
                                                  cuphy::tensor_flags tensorDescFlags,
                                                  cudaStream_t cuStream);
template cuphy::tensor_device deviceFromCudaArray(const cuda_array_t<std::complex<float>>& cudaArray,
                                                  void* pDevAddr,
                                                  cuphyDataType_t convertFromType,
                                                  cuphyDataType_t convertToType,
                                                  cuphy::tensor_flags tensorDescFlags,
                                                  cudaStream_t cuStream);

template <typename T>
cuda_array_t<T> deviceToCudaArray(void* pDevAddr,
                                  void* pAddr,
                                  const std::vector<size_t>& shape,
                                  cuphyDataType_t devDataType,
                                  cuphyDataType_t cudaArrayDataType,
                                  cuphy::tensor_flags tensorDescFlags,
                                  cudaStream_t cuStream) {
    std::vector<size_t> strides;
    // F-order strides as in cuPHY.
    static constexpr auto stride = sizeof(T);
    std::transform(begin(shape), end(shape), back_inserter(strides),
    [stride = stride] (const auto e) mutable {
        const auto prev = std::exchange(stride, stride * e);
        return prev; }
    );

    return deviceToCudaArray<T>(pDevAddr,
                                pAddr,
                                shape,
                                strides,
                                devDataType,
                                cudaArrayDataType,
                                tensorDescFlags,
                                cuStream);
}

// Explicit instantiations.
template cuda_array_t<int> deviceToCudaArray(void* pDevAddr,
                                             void* pAddr,
                                             const std::vector<size_t>& shape,
                                             cuphyDataType_t devDataType,
                                             cuphyDataType_t cudaArrayDataType,
                                             cuphy::tensor_flags tensorDescFlags,
                                             cudaStream_t cuStream);
template cuda_array_t<__half> deviceToCudaArray(void* pDevAddr,
                                                void* pAddr,
                                                const std::vector<size_t>& shape,
                                                cuphyDataType_t devDataType,
                                                cuphyDataType_t cudaArrayDataType,
                                                cuphy::tensor_flags tensorDescFlags,
                                                cudaStream_t cuStream);
template cuda_array_t<float> deviceToCudaArray(void* pDevAddr,
                                               void* pAddr,
                                               const std::vector<size_t>& shape,
                                               cuphyDataType_t devDataType,
                                               cuphyDataType_t cudaArrayDataType,
                                               cuphy::tensor_flags tensorDescFlags,
                                               cudaStream_t cuStream);
template cuda_array_t<std::complex<float>> deviceToCudaArray(void* pDevAddr,
                                                             void* pAddr,
                                                             const std::vector<size_t>& shape,
                                                             cuphyDataType_t devDataType,
                                                             cuphyDataType_t cudaArrayDataType,
                                                             cuphy::tensor_flags tensorDescFlags,
                                                             cudaStream_t cuStream);


template <typename T>
cuda_array_t<T> deviceToCudaArray(void* pDevAddr,
                                  void* pAddr,
                                  const std::vector<size_t>& shape,
                                  const std::vector<size_t>& strides,
                                  cuphyDataType_t devDataType,
                                  cuphyDataType_t cudaArrayDataType,
                                  cuphy::tensor_flags tensorDescFlags,
                                  cudaStream_t cuStream) {
    std::vector<int> dims(std::size(shape));
    std::copy(shape.begin(), shape.end(), dims.begin());
    cuphy::tensor_layout layout(dims.size(), dims.data(), nullptr);

    cuphy::tensor_info cudaArrayInfo(cudaArrayDataType, layout);
    cuphy::tensor_device cudaArray(pAddr, cudaArrayInfo, tensorDescFlags);

    cuphy::tensor_info devInfo(devDataType, layout);
    cuphy::tensor_device devTensor(pDevAddr, devInfo, tensorDescFlags);

    cudaArray.convert(devTensor, cuStream);

    return cuda_array_t<T>(reinterpret_cast<intptr_t>(pAddr), shape, strides);
}

// Explicit instantiations.
template cuda_array_t<int> deviceToCudaArray(void* pDevAddr,
                                             void* pAddr,
                                             const std::vector<size_t>& shape,
                                             const std::vector<size_t>& strides,
                                             cuphyDataType_t devDataType,
                                             cuphyDataType_t cudaArrayDataType,
                                             cuphy::tensor_flags tensorDescFlags,
                                             cudaStream_t cuStream);
template cuda_array_t<__half> deviceToCudaArray(void* pDevAddr,
                                                void* pAddr,
                                                const std::vector<size_t>& shape,
                                                const std::vector<size_t>& strides,
                                                cuphyDataType_t devDataType,
                                                cuphyDataType_t cudaArrayDataType,
                                                cuphy::tensor_flags tensorDescFlags,
                                                cudaStream_t cuStream);
template cuda_array_t<float> deviceToCudaArray(void* pDevAddr,
                                               void* pAddr,
                                               const std::vector<size_t>& shape,
                                               const std::vector<size_t>& strides,
                                               cuphyDataType_t devDataType,
                                               cuphyDataType_t cudaArrayDataType,
                                               cuphy::tensor_flags tensorDescFlags,
                                               cudaStream_t cuStream);
template cuda_array_t<std::complex<float>> deviceToCudaArray(void* pDevAddr,
                                                             void* pAddr,
                                                             const std::vector<size_t>& shape,
                                                             const std::vector<size_t>& strides,
                                                             cuphyDataType_t devDataType,
                                                             cuphyDataType_t cudaArrayDataType,
                                                             cuphy::tensor_flags tensorDescFlags,
                                                             cudaStream_t cuStream);


template <typename T>
cuda_array_t<T> deviceToCudaArray(void* pAddr,
                                  const std::vector<size_t> &shape) {
    std::vector<size_t> strides;
    static constexpr auto stride = sizeof(T);
    std::transform(begin(shape), end(shape), back_inserter(strides),
    [stride = stride] (const auto e) mutable {
        const auto prev = std::exchange(stride, stride * e);
        return prev; }
    );
    return deviceToCudaArray<T>(pAddr, shape, strides);
}

// Explicit instantiations.
template cuda_array_t<int> deviceToCudaArray(void* pAddr,
                                             const std::vector<size_t> &shape);
template cuda_array_t<uint8_t> deviceToCudaArray(void* pAddr,
                                                 const std::vector<size_t> &shape);
template cuda_array_t<uint32_t> deviceToCudaArray(void* pAddr,
                                                 const std::vector<size_t> &shape);
template cuda_array_t<__half> deviceToCudaArray(void* pAddr,
                                                const std::vector<size_t> &shape);
template cuda_array_t<float> deviceToCudaArray(void* pAddr,
                                               const std::vector<size_t> &shape);
template cuda_array_t<std::complex<float>>deviceToCudaArray(void* pAddr,
                                                            const std::vector<size_t> &shape);


template <typename T>
cuda_array_t<T> deviceToCudaArray(void* pAddr,
                                  const std::vector<size_t> &shape,
                                  const std::vector<size_t> &strides) {
    return cuda_array_t<T>(reinterpret_cast<intptr_t>(pAddr), shape, strides);
}

// Explicit instantiations.
template cuda_array_t<int> deviceToCudaArray(void* pAddr,
                                             const std::vector<size_t> &shape,
                                             const std::vector<size_t> &strides);
template cuda_array_t<uint8_t> deviceToCudaArray(void* pAddr,
                                                 const std::vector<size_t> &shape,
                                                 const std::vector<size_t> &strides);
template cuda_array_t<uint32_t> deviceToCudaArray(void* pAddr,
                                                 const std::vector<size_t> &shape,
                                                 const std::vector<size_t> &strides);
template cuda_array_t<__half> deviceToCudaArray(void* pAddr,
                                                const std::vector<size_t> &shape,
                                                const std::vector<size_t> &strides);
template cuda_array_t<float> deviceToCudaArray(void* pAddr,
                                               const std::vector<size_t> &shape,
                                               const std::vector<size_t> &strides);
template cuda_array_t<std::complex<float>>deviceToCudaArray(void* pAddr,
                                                            const std::vector<size_t> &shape,
                                                            const std::vector<size_t> &strides);

template <typename T>
std::unique_ptr<cuda_array_t<T>> deviceToCudaArrayPtr(void* pAddr, const std::vector<size_t>& shape) {
    std::vector<size_t> strides;
    // F-order strides as in cuPHY.
    static constexpr auto stride = sizeof(T);
    std::transform(begin(shape), end(shape), back_inserter(strides),
    [stride = stride] (const auto e) mutable {
        const auto prev = std::exchange(stride, stride * e);
        return prev; }
    );
    return deviceToCudaArrayPtr<T>(pAddr, shape, strides);
}

// Explicit instantiations.
template std::unique_ptr<cuda_array_t<uint32_t>> deviceToCudaArrayPtr(void* pAddr, const std::vector<size_t>& shape);
template std::unique_ptr<cuda_array_t<uint8_t>> deviceToCudaArrayPtr(void* pAddr, const std::vector<size_t>& shape);
template std::unique_ptr<cuda_array_t<__half>> deviceToCudaArrayPtr(void* pAddr, const std::vector<size_t>& shape);
template std::unique_ptr<cuda_array_t<float>> deviceToCudaArrayPtr(void* pAddr, const std::vector<size_t>& shape);
template std::unique_ptr<cuda_array_t<std::complex<float>>> deviceToCudaArrayPtr(void* pAddr, const std::vector<size_t>& shape);

template <typename T>
std::unique_ptr<cuda_array_t<T>> deviceToCudaArrayPtr(void* pAddr, const std::vector<size_t>& shape, const std::vector<size_t>& strides) {
    return std::make_unique<cuda_array_t<T>>(reinterpret_cast<intptr_t>(pAddr), shape, strides);
}

// Explicit instantiations.
template std::unique_ptr<cuda_array_t<uint32_t>> deviceToCudaArrayPtr(void* pAddr, const std::vector<size_t>& shape, const std::vector<size_t>& strides);
template std::unique_ptr<cuda_array_t<uint8_t>> deviceToCudaArrayPtr(void* pAddr, const std::vector<size_t>& shape, const std::vector<size_t>& strides);
template std::unique_ptr<cuda_array_t<__half>> deviceToCudaArrayPtr(void* pAddr, const std::vector<size_t>& shape, const std::vector<size_t>& strides);
template std::unique_ptr<cuda_array_t<float>> deviceToCudaArrayPtr(void* pAddr, const std::vector<size_t>& shape, const std::vector<size_t>& strides);
template std::unique_ptr<cuda_array_t<std::complex<float>>> deviceToCudaArrayPtr(void* pAddr, const std::vector<size_t>& shape, const std::vector<size_t>& strides);


template <typename T>
void copyTensorData(cuphy::tensor_ref& tensor, T& tInfo) {
    tInfo.pAddr              = tensor.addr();
    const tensor_desc& tDesc = static_cast<const tensor_desc&>(*(tensor.desc().handle()));
    tInfo.elemType           = tDesc.type();
    std::copy_n(tDesc.layout().strides.begin(), std::extent<decltype(tInfo.strides)>::value, tInfo.strides);
}


// Explicit instantiations.
template void copyTensorData(cuphy::tensor_ref& tensor, cuphyTensorInfo1_t& tInfo);
template void copyTensorData(cuphy::tensor_ref& tensor, cuphyTensorInfo2_t& tInfo);
template void copyTensorData(cuphy::tensor_ref& tensor, cuphyTensorInfo3_t& tInfo);
template void copyTensorData(cuphy::tensor_ref& tensor, cuphyTensorInfo4_t& tInfo);
template void copyTensorData(cuphy::tensor_ref& tensor, cuphyTensorInfo5_t& tInfo);

template <typename T>
void copyTensorData(const cuphy::tensor_device& tensor, T& tInfo) {
    tInfo.pAddr              = tensor.addr();
    const tensor_desc& tDesc = static_cast<const tensor_desc&>(*(tensor.desc().handle()));
    tInfo.elemType           = tDesc.type();
    std::copy_n(tDesc.layout().strides.begin(), std::extent<decltype(tInfo.strides)>::value, tInfo.strides);
}

// Explicit instantiations.
template void copyTensorData(const cuphy::tensor_device& tensor, cuphyTensorInfo1_t& tInfo);
template void copyTensorData(const cuphy::tensor_device& tensor, cuphyTensorInfo2_t& tInfo);
template void copyTensorData(const cuphy::tensor_device& tensor, cuphyTensorInfo3_t& tInfo);
template void copyTensorData(const cuphy::tensor_device& tensor, cuphyTensorInfo4_t& tInfo);
template void copyTensorData(const cuphy::tensor_device& tensor, cuphyTensorInfo5_t& tInfo);


void expandDmrsBitmap(const nb::list& bitMask,
                      const uint8_t startSym,
                      const uint8_t numPdschSyms,
                      uint16_t& dmrsSymLoc,
                      uint64_t& dataSymLoc,
                      uint8_t& numDmrsSyms,
                      uint8_t& numDataSyms)
{
    dmrsSymLoc = 0;
    dataSymLoc = 0;
    numDmrsSyms = 0;
    numDataSyms = 0;

    // Process each bit in the mask
    for (int i = startSym; i < (startSym + numPdschSyms); i++) {
        const auto bit = nb::cast<int>(bitMask[i]);

        if (bit == 1) {
            // DMRS symbol - set bit in dmrsSymLoc
            dmrsSymLoc |= ((static_cast<uint16_t>(i) & 0xF) << (numDmrsSyms * 4));
            numDmrsSyms++;
        } else {
            // Data symbol - set bit in dataSymLoc
            dataSymLoc |= ((static_cast<uint64_t>(i) & 0xF) << (numDataSyms * 4));
            numDataSyms++;
        }
    }
}


void readRbBitmap(const host_array_view<uint8_t>& rbBitmap, uint32_t* pRbBitmap) {
    std::memcpy(pRbBitmap, rbBitmap.data(), rbBitmap.nbytes());
}


void readPrecodingMatrix(const host_array_view<std::complex<float>>& pyPrecodingMatrix, __half2* precodingMatrix, uint8_t& numPorts) {
    const auto* data = pyPrecodingMatrix.data();

    // Set number of ports (columns)
    numPorts = static_cast<uint8_t>(pyPrecodingMatrix.shape(1));

    // Copy and convert each complex value to __half2
    for (size_t idx = 0; idx < pyPrecodingMatrix.size(); idx++) {
        precodingMatrix[idx].x = __float2half(data[idx].real());
        precodingMatrix[idx].y = __float2half(data[idx].imag());
    }
}


uint32_t get_tb_size(const int numSymbols,
                     const int numDmrsSymbols,
                     const int numPrbs,
                     const int numLayers,
                     const float codeRate,
                     const uint32_t modOrder,
                     const int numDmrsCdmGrpsNoData) {
    const int numDmrsCdmGrpsNoData1Symbols = (numDmrsCdmGrpsNoData == 1) ? numDmrsSymbols : 0;
    uint32_t numCbs = 0, tbSize = 0;
    get_TB_size_and_num_CBs(numSymbols,
                            numPrbs,
                            numLayers,
                            codeRate,
                            modOrder,
                            numCbs,
                            tbSize,
                            numDmrsCdmGrpsNoData1Symbols);
    return tbSize;
}


}  // pycuphy
