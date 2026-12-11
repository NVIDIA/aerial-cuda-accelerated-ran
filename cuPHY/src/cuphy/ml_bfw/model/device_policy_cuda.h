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

#ifndef CUPHY_ML_BFW_MODEL_DEVICE_POLICY_CUDA_H_INCLUDED_
#define CUPHY_ML_BFW_MODEL_DEVICE_POLICY_CUDA_H_INCLUDED_

#include "device_policy.h"

#include <cuda.h>

namespace ml_bfw::device_policy {

/**
 * Query once before allocations/capture. No device-global or process-static cache.
 * @param[in] device Device belonging to the caller's current context.
 * @param[out] policy Cleared on failure; populated only after all attributes succeed.
 * @return CUDA query error, or CUDA_ERROR_INVALID_VALUE for an invalid SM count.
 */
[[nodiscard]] inline CUresult query(CUdevice device, Policy& policy) noexcept
{
    policy = {};
    Properties properties{};
    CUresult status = cuDeviceGetAttribute(
        &properties.computeMajor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device);
    if (status != CUDA_SUCCESS) return status;
    status = cuDeviceGetAttribute(
        &properties.computeMinor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device);
    if (status != CUDA_SUCCESS) return status;
    status = cuDeviceGetAttribute(
        &properties.smCount, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device);
    if (status != CUDA_SUCCESS) return status;
    if (properties.smCount <= 0) return CUDA_ERROR_INVALID_VALUE;
    policy = qualify(properties);
    return CUDA_SUCCESS;
}

} // namespace ml_bfw::device_policy

#endif // CUPHY_ML_BFW_MODEL_DEVICE_POLICY_CUDA_H_INCLUDED_
