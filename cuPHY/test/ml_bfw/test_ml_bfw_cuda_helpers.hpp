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

#ifndef CUPHY_TEST_ML_BFW_CUDA_HELPERS_HPP_INCLUDED_
#define CUPHY_TEST_ML_BFW_CUDA_HELPERS_HPP_INCLUDED_

#include "device_policy_cuda.h"

#include <cuda.h>
#include <gtest/gtest.h>

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace ml_bfw_test {

inline void checkCuda(const CUresult status)
{
    if(status != CUDA_SUCCESS)
    {
        const char* name{};
        static_cast<void>(cuGetErrorName(status, &name));
        throw std::runtime_error(name != nullptr ? name : "CUDA call failed");
    }
}

template <typename T>
class DeviceBuffer final
{
public:
    explicit DeviceBuffer(const std::size_t count) : count_{count}
    {
        checkCuda(cuMemAlloc(&pointer_, count_ * sizeof(T)));
    }
    explicit DeviceBuffer(const std::vector<T>& values) : DeviceBuffer{values.size()}
    {
        checkCuda(cuMemcpyHtoD(pointer_, values.data(), count_ * sizeof(T)));
    }
    ~DeviceBuffer() { static_cast<void>(cuMemFree(pointer_)); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&&) = delete;
    DeviceBuffer& operator=(DeviceBuffer&&) = delete;

    /** @return Borrowed storage valid until this buffer is destroyed. */
    [[nodiscard]] T* get() const noexcept { return reinterpret_cast<T*>(pointer_); }
    /** @return A copy of the buffer; the caller must finish prior stream writes. */
    [[nodiscard]] std::vector<T> download() const
    {
        std::vector<T> values(count_);
        checkCuda(cuMemcpyDtoH(values.data(), pointer_, count_ * sizeof(T)));
        return values;
    }

private:
    std::size_t count_{};
    CUdeviceptr pointer_{};
};

// Test instances own the retained context and explicit stream on one host thread.
class QualifiedGpuTest : public ::testing::Test
{
protected:
    ml_bfw::device_policy::Policy devicePolicy_{};

    void SetUp() override
    {
        ASSERT_EQ(cuInit(0), CUDA_SUCCESS) << "GPU qualification requires a CUDA driver";
        checkCuda(cuCtxGetCurrent(&previous_));
        checkCuda(cuDeviceGet(&device_, 0));
        checkCuda(cuDevicePrimaryCtxRetain(&context_, device_));
        checkCuda(cuCtxSetCurrent(context_));
        checkCuda(ml_bfw::device_policy::query(device_, devicePolicy_));
        const auto [major, minor, sms] = devicePolicy_.device;

        if(!devicePolicy_.fusionQualified)
        {
            GTEST_SKIP() << "GPU qualification requires SM120 / 82 SMs; got "
                         << major << '.' << minor << " / " << sms;
        }
        checkCuda(cuStreamCreate(&stream_, CU_STREAM_NON_BLOCKING));
        CUstreamAttrValue attributes{};
        attributes.syncPolicy = CU_SYNC_POLICY_SPIN;
        checkCuda(cuStreamSetAttribute(stream_, CU_STREAM_ATTRIBUTE_SYNCHRONIZATION_POLICY, &attributes));
    }
    void TearDown() override
    {
        if(stream_ != nullptr)
        {
            static_cast<void>(cuStreamSynchronize(stream_));
            static_cast<void>(cuStreamDestroy(stream_));
        }
        if(context_ != nullptr)
        {
            static_cast<void>(cuDevicePrimaryCtxRelease(device_));
            static_cast<void>(cuCtxSetCurrent(previous_));
        }
    }

    CUstream stream_{};

private:
    CUdevice device_{};
    CUcontext previous_{};
    CUcontext context_{};
};

} // namespace ml_bfw_test

#endif // CUPHY_TEST_ML_BFW_CUDA_HELPERS_HPP_INCLUDED_
