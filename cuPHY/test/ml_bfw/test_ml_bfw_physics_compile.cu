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

#include "pipeline_launch.h"
#include "pipeline_launch_m3.h"
#include "ml_bfw_model.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <set>
#include <type_traits>

namespace {

// Test-local CUDA entry points resolve opaque kernel identities only. No GPU
// work is submitted; the linked production units still compile every kernel.
struct PreloadProbe final
{
    std::uintptr_t context{};
    std::set<CUfunction> loaded;
    bool rejectResolution{};
    bool rejectLoad{};
};

PreloadProbe probe;

using Preloader = std::add_pointer_t<bool(int) noexcept>;
struct PreloadCase final
{
    Preloader preload{};
    int bucket{};
    std::size_t expected{};
};

class MlBfwPreload : public ::testing::TestWithParam<PreloadCase>
{
protected:
    void SetUp() override
    {
        // Distinct contexts prevent the production resolver cache from hiding
        // the resolution-failure case. The suite stays below its 64-entry bound.
        ++probe.context;
        probe.loaded.clear();
        probe.rejectResolution = false;
        probe.rejectLoad = false;
    }
};

TEST_P(MlBfwPreload, LoadsEveryRequiredSpecialization)
{
    const auto& test = GetParam();
    EXPECT_TRUE(test.preload(test.bucket));
    EXPECT_EQ(probe.loaded.size(), test.expected);
}

TEST_P(MlBfwPreload, PropagatesResolutionFailure)
{
    probe.rejectResolution = true;
    EXPECT_FALSE(GetParam().preload(GetParam().bucket));
    EXPECT_TRUE(probe.loaded.empty());
}

TEST_P(MlBfwPreload, PropagatesLoadFailure)
{
    probe.rejectLoad = true;
    EXPECT_FALSE(GetParam().preload(GetParam().bucket));
}

TEST_P(MlBfwPreload, RejectsInvalidBucketsWithoutLoading)
{
    for(const int bucket : {0, 48})
    {
        EXPECT_FALSE(GetParam().preload(bucket));
    }
    EXPECT_TRUE(probe.loaded.empty());
}

// Each mixed AUX layout has four channel/feature variants. Rank-four builds
// add four uniform variants per bucket and four for the K16/N4 mixed canvas.
// Scalar Physics has 4/7 solvers plus the 2/4 final packing specializations.
INSTANTIATE_TEST_SUITE_P(CompiledBuckets, MlBfwPreload, ::testing::Values(
    PreloadCase{pg::preload_aux, 16, ML_BFW_MODEL_MAX_RANK >= 4 ? 16U : 8U},
    PreloadCase{pg::preload_aux, 32, ML_BFW_MODEL_MAX_RANK >= 4 ? 28U : 16U},
    PreloadCase{pg::preload_phys_scalar, 16, 6},
    PreloadCase{pg::preload_phys_scalar, 32, 11}));

} // namespace

extern "C" CUresult CUDAAPI __wrap_cuCtxGetCurrent(CUcontext* context)
{
    *context = reinterpret_cast<CUcontext>(probe.context);
    return CUDA_SUCCESS;
}

extern "C" cudaError_t CUDARTAPI __wrap_cudaGetFuncBySymbol(cudaFunction_t* function, const void* symbol)
{
    if(probe.rejectResolution)
    {
        return cudaErrorInvalidDeviceFunction;
    }
    *function = reinterpret_cast<cudaFunction_t>(const_cast<void*>(symbol));
    return cudaSuccess;
}

extern "C" CUresult CUDAAPI __wrap_cuFuncLoad(CUfunction function)
{
    probe.loaded.insert(function);
    return probe.rejectLoad ? CUDA_ERROR_INVALID_PTX : CUDA_SUCCESS;
}
