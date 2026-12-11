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

#include "gpu3gppchanCommon.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// copied function generate_native_HDF5_fp16_type() from aerial_sdk/cuPHY/src/cuphy_hdf5/cuphy_hdf5.cpp, which creates __half to be used in saving to hdf5
////////////////////////////////////////////////////////////////////////
// generate_native_HDF5_fp16_type()
// Note: caller should call H5Tclose() on the returned type
hid_t generate_native_HDF5_fp16_type()
{
    //------------------------------------------------------------------
    // Copy an existing floating point type as a starting point.
    hid_t cType = H5Tcopy(H5T_NATIVE_FLOAT);
    if(cType < 0)
    {
        return cType;
    }
    //------------------------------------------------------------------
    // https://en.wikipedia.org/wiki/Half-precision_floating-point_format
    // sign_pos = 15
    // exp_pos  = 10
    // exp_size = 5
    // mantissa_pos = 0
    // mantissa_size = 10
    // Order is important: we should not set the size before adjusting
    // the fields.
    if((H5Tset_fields(cType, 15, 10, 5, 0, 10) < 0) ||
       (H5Tset_precision(cType, 16)            < 0) ||
       (H5Tset_ebias(cType, 15)                < 0) ||
       (H5Tset_size(cType, 2)                  < 0))
    {
        if (H5Tclose(cType) < 0)
        {
            fprintf(stderr, "HDF5 cleanup error: failed to close half-precision datatype\n");
        }
        cType = -1;
    }
    return cType;
}

void gpu3gppchan::detail::writeHdf5DatasetFromHost(
    hid_t fileId, const char* datasetName, hid_t dataType, const void* data,
    const hsize_t* dims, uint8_t rank)
{
    if (datasetName == nullptr || dims == nullptr || rank == 0)
    {
        throw std::invalid_argument("HDF5 output requires a dataset name, dimensions, and positive rank");
    }
    const bool empty = std::find(dims, dims + rank, hsize_t{0}) != dims + rank;
    if (!empty && data == nullptr)
    {
        throw std::invalid_argument("HDF5 output data must not be null for a nonempty dataset");
    }
    const hid_t space = H5Screate_simple(rank, dims, nullptr);
    const ScopedHdf5Handle spaceGuard{space, H5Sclose};
    const hid_t dataset = H5Dcreate2(fileId, datasetName, dataType, space,
                                    H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (dataset < 0)
    {
        throw std::runtime_error(std::string("Failed to create HDF5 dataset: ") + datasetName);
    }
    const ScopedHdf5Handle datasetGuard{dataset, H5Dclose};
    if (!empty && H5Dwrite(dataset, dataType, H5S_ALL, H5S_ALL, H5P_DEFAULT, data) < 0)
    {
        // Remove only the dataset created by this call; retain the caller's
        // file and original write error so the same name can be retried.
        if (H5Ldelete(fileId, datasetName, H5P_DEFAULT) < 0)
        {
            fprintf(stderr, "HDF5 cleanup error: failed to remove dataset '%s'\n", datasetName);
        }
        throw std::runtime_error(std::string("Failed to write HDF5 dataset: ") + datasetName);
    }
}

/**
 * @brief helper function to write a dataset to hdf5 file
 * 
 * @param[in] fileId Caller-owned HDF5 file identifier.
 * @param[in] datasetName Name of the dataset to create.
 * @param[in] dataType HDF5 datatype matching T.
 * @param[in] dataGpu Device data to copy to the dataset.
 * @param[in] dims Dataset dimensions.
 * @param[in] rank Number of dimensions.
 */
template <typename T>
void writeHdf5DatasetFromGpu(hid_t & fileId, const char * datasetName, hid_t & dataType, void * dataGpu, hsize_t * dims, uint8_t & rank)
{
    if (datasetName == nullptr || dims == nullptr || rank == 0)
    {
        throw std::invalid_argument("HDF5 output requires a dataset name, dimensions, and positive rank");
    }
    size_t size = 1;
    for (uint8_t i = 0; i < rank; ++i)
    {
        if (dims[i] != 0 && size > std::numeric_limits<size_t>::max() / sizeof(T) / dims[i])
        {
            throw std::invalid_argument("HDF5 dataset dimensions exceed host buffer capacity");
        }
        size *= dims[i];
    }
    if (size != 0 && dataGpu == nullptr)
    {
        throw std::invalid_argument("HDF5 output data must not be null for a nonempty dataset");
    }
    std::vector<T> dataCpu(size);
    if (size != 0)
    {
        CHECK_CUDAERROR(cudaMemcpy(dataCpu.data(), dataGpu, size * sizeof(T), cudaMemcpyDeviceToHost));
    }
    gpu3gppchan::detail::writeHdf5DatasetFromHost(
        fileId, datasetName, dataType, dataCpu.data(), dims, rank);
}


template void writeHdf5DatasetFromGpu<uint16_t>(hid_t & fileId, const char * datasetName, hid_t & dataType, void * dataGpu, hsize_t * dims, uint8_t & rank);
template void writeHdf5DatasetFromGpu<uint32_t>(hid_t & fileId, const char * datasetName, hid_t & dataType, void * dataGpu, hsize_t * dims, uint8_t & rank);
template void writeHdf5DatasetFromGpu<float>(hid_t & fileId, const char * datasetName, hid_t & dataType, void * dataGpu, hsize_t * dims, uint8_t & rank);
template void writeHdf5DatasetFromGpu<double>(hid_t & fileId, const char * datasetName, hid_t & dataType, void * dataGpu, hsize_t * dims, uint8_t & rank);
template void writeHdf5DatasetFromGpu<__half>(hid_t & fileId, const char * datasetName, hid_t & dataType, void * dataGpu, hsize_t * dims, uint8_t & rank);
template void writeHdf5DatasetFromGpu<cuComplex>(hid_t & fileId, const char * datasetName, hid_t & dataType, void * dataGpu, hsize_t * dims, uint8_t & rank);
template void writeHdf5DatasetFromGpu<__half2>(hid_t & fileId, const char * datasetName, hid_t & dataType, void * dataGpu, hsize_t * dims, uint8_t & rank);
