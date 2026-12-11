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
#include "common.hpp"
#include "test_ml_bfw_cuda_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using ml_bfw_test::checkCuda;
using ml_bfw_test::DeviceBuffer;

enum class SolveLayout { uniform, mixed };
enum class Reconstruction { tf32, scalar };
enum class StoredWeights { fp32, fp16 };

struct PhysicsCase final
{
    int bucket{};
    int ues{};
    SolveLayout layout{SolveLayout::uniform};
    Reconstruction reconstruction{Reconstruction::scalar};
    unsigned int generalGrid{};
    unsigned int generalThreads{};
    unsigned int qualifiedGrid{};
    unsigned int qualifiedThreads{};
};

class MlBfwPhysicsParity : public ml_bfw_test::QualifiedGpuTest,
    public ::testing::WithParamInterface<std::tuple<PhysicsCase, StoredWeights>> {};

TEST_P(MlBfwPhysicsParity, QualifiedSingleCellMatchesGeneral)
{
    constexpr int batch{136};
    constexpr int antennas{64};
    constexpr int dMax{4};
    const auto& [test, storage]{GetParam()};
    const auto elements{static_cast<std::size_t>(batch * antennas * test.bucket)};
    std::vector<int> offsets(static_cast<std::size_t>(batch * (test.ues + 1)));
    for(int sample = 0; sample < batch; ++sample)
    {
        for(int ue = 0; ue < test.ues; ++ue)
        {
            const int uniformRank{test.bucket / test.ues};
            const int rank{test.layout == SolveLayout::mixed && (ue + sample) % 2 != 0
                               ? uniformRank - 1 : uniformRank};
            const auto index{static_cast<std::size_t>(sample * (test.ues + 1) + ue)};
            offsets[index + 1] = offsets[index] + rank;
        }
    }
    std::vector<float2> channels(elements);
    std::mt19937 generator{648302};
    for(std::size_t index = 0; index < channels.size(); ++index)
    {
        const auto sample{index / static_cast<std::size_t>(antennas * test.bucket)};
        const auto column{index % static_cast<std::size_t>(test.bucket)};
        const auto streams{offsets[(sample + 1) * static_cast<std::size_t>(test.ues + 1) - 1]};
        const float real{static_cast<float>(generator() & 0xFFFFU) / 65536.0F - 0.5F};
        const float imaginary{static_cast<float>(generator() & 0xFFFFU) / 65536.0F - 0.5F};
        channels[index] = test.layout == SolveLayout::mixed && std::cmp_greater_equal(column, streams)
            ? make_float2(0.0F, 0.0F) : make_float2(real, imaginary);
    }
    const auto paddedElements{static_cast<std::size_t>(batch * test.ues * dMax * dMax)};
    std::vector<float2> s0(paddedElements);
    std::vector<float2> t0(paddedElements);
    for(std::size_t index = 0; index < paddedElements; ++index)
    {
        const auto diagonal{index % 16 / 4 == index % 4};
        s0[index] = make_float2(diagonal ? 1.0F : 0.01F, 0.0F);
        t0[index] = make_float2(diagonal ? 0.2F + static_cast<float>(index % 7) * 0.01F : 0.005F,
                               0.0F);
    }
    DeviceBuffer<float2> h{channels};
    DeviceBuffer<float2> q{static_cast<std::size_t>(batch * test.bucket * test.bucket)};
    DeviceBuffer<float2> baselineS{s0};
    DeviceBuffer<float2> baselineT{t0};
    DeviceBuffer<__half> raw{std::vector<__half>(3 * paddedElements, __float2half(0.001F))};
    DeviceBuffer<__half> mu{std::vector<__half>(batch, __float2half(0.1F))};
    DeviceBuffer<float> energy{std::vector<float>(batch, 64.0F)};
    DeviceBuffer<int> deviceOffsets{offsets};
    DeviceBuffer<float> realScratch{elements};
    DeviceBuffer<float> imaginaryScratch{elements};
    DeviceBuffer<float2> general{elements};
    DeviceBuffer<float2> qualified{elements};
    DeviceBuffer<__half2> generalHalf{elements};
    DeviceBuffer<__half2> qualifiedHalf{elements};
    pg::gram(test.bucket, h.get(), q.get(), batch, stream_);
    checkCuda(ml_bfw_1::consume_launch_error());
    checkCuda(cuStreamSynchronize(stream_));

    struct Dispatch final
    {
        std::string name;
        unsigned int grid{};
        unsigned int threads{};
    };
    const auto run = [&](const pg::ReconstructionPolicy policy,
                         const DeviceBuffer<float2>& output, const DeviceBuffer<__half2>& halfOutput)
    {
        auto* const intermediate{storage == StoredWeights::fp16 ? halfOutput.get() : nullptr};
        const auto launch = [&]
        {
            if(test.layout == SolveLayout::mixed)
            {
                pg::phys_fused_mixed(test.bucket, h.get(), q.get(), raw.get(), baselineS.get(),
                    baselineT.get(), mu.get(), energy.get(), dMax, output.get(), intermediate, batch,
                    stream_, deviceOffsets.get(), test.ues + 1, test.ues, policy);
            }
            else
            {
                const bool tensor{test.reconstruction == Reconstruction::tf32};
                pg::phys_fused(devicePolicy_, test.bucket, h.get(), q.get(), raw.get(), baselineS.get(),
                    baselineT.get(), mu.get(), energy.get(), dMax, output.get(), intermediate, batch,
                    stream_, tensor ? realScratch.get() : nullptr,
                    tensor ? imaginaryScratch.get() : nullptr, tensor, false, nullptr,
                    test.ues, batch, policy);
            }
        };
        launch();
        checkCuda(ml_bfw_1::consume_launch_error());
        checkCuda(cuStreamSynchronize(stream_));
        checkCuda(cuStreamBeginCapture(stream_, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
        launch();
        CUgraph graph{};
        checkCuda(cuStreamEndCapture(stream_, &graph));
        CUgraphExec executable{};
        try
        {
            checkCuda(ml_bfw_1::consume_launch_error());
            std::size_t count{};
            checkCuda(cuGraphGetNodes(graph, nullptr, &count));
            if(count != 1)
            {
                throw std::runtime_error("Physics capture must contain exactly one solve kernel");
            }
            CUgraphNode node{};
            checkCuda(cuGraphGetNodes(graph, &node, &count));
            CUDA_KERNEL_NODE_PARAMS parameters{};
            checkCuda(cuGraphKernelNodeGetParams(node, &parameters));
            const char* name{};
            checkCuda(cuFuncGetName(&name, parameters.func));
            const Dispatch result{.name = name, .grid = parameters.gridDimX,
                                  .threads = parameters.blockDimX};
            checkCuda(cuGraphInstantiate(&executable, graph, 0));
            checkCuda(cuGraphUpload(executable, stream_));
            checkCuda(cuStreamSynchronize(stream_));
            checkCuda(cuGraphLaunch(executable, stream_));
            checkCuda(cuStreamSynchronize(stream_));
            checkCuda(cuGraphExecDestroy(executable));
            executable = nullptr;
            checkCuda(cuGraphDestroy(graph));
            return result;
        }
        catch(...)
        {
            if(executable != nullptr)
            {
                static_cast<void>(cuGraphExecDestroy(executable));
            }
            static_cast<void>(cuGraphDestroy(graph));
            throw;
        }
    };
    const auto reference{run(pg::ReconstructionPolicy::General, general, generalHalf)};
    const auto optimized{run(pg::ReconstructionPolicy::QualifiedSingleCell, qualified, qualifiedHalf)};
    EXPECT_EQ(reference.grid, test.generalGrid);
    EXPECT_EQ(reference.threads, test.generalThreads);
    EXPECT_EQ(optimized.grid, test.qualifiedGrid);
    EXPECT_EQ(optimized.threads, test.qualifiedThreads);
    EXPECT_NE(reference.name, optimized.name) << "The test must execute different specializations";
    EXPECT_NE(reference.name.find("wmmse_phys_wood_kernel_w2"), std::string::npos);
    EXPECT_NE(optimized.name.find("wmmse_phys_wood_kernel_w2"), std::string::npos);
    const auto download = [&](const DeviceBuffer<float2>& output,
                               const DeviceBuffer<__half2>& halfOutput)
    {
        if(storage == StoredWeights::fp32)
        {
            return output.download();
        }
        const auto half{halfOutput.download()};
        std::vector<float2> result(elements);
        std::ranges::transform(half, result.begin(), [](__half2 value) { return __half22float2(value); });
        return result;
    };
    const auto expected{download(general, generalHalf)};
    const auto actual{download(qualified, qualifiedHalf)};
    double signal{}, error{};
    for(std::size_t index = 0; index < elements; ++index)
    {
        ASSERT_TRUE(std::isfinite(expected[index].x) && std::isfinite(expected[index].y)
                    && std::isfinite(actual[index].x) && std::isfinite(actual[index].y)) << index;
        const double real{expected[index].x};
        const double imaginary{expected[index].y};
        const double dr{real - static_cast<double>(actual[index].x)};
        const double di{imaginary - static_cast<double>(actual[index].y)};
        signal += real * real + imaginary * imaginary;
        error += dr * dr + di * di;
    }
    ASSERT_GT(signal, 0.0) << "The reference must not be degenerate";
    EXPECT_LE(std::sqrt(error / signal), 0.02);
}

INSTANTIATE_TEST_SUITE_P(OneCell, MlBfwPhysicsParity, ::testing::Combine(::testing::Values(
    PhysicsCase{.bucket = 16, .ues = 8, .reconstruction = Reconstruction::tf32,
                .generalGrid = 136, .generalThreads = 64, .qualifiedGrid = 136, .qualifiedThreads = 128},
    PhysicsCase{.bucket = 32, .ues = 16, .reconstruction = Reconstruction::tf32,
                .generalGrid = 136, .generalThreads = 64, .qualifiedGrid = 136, .qualifiedThreads = 128},
    PhysicsCase{.bucket = 32, .ues = 8, .generalGrid = 68, .generalThreads = 128,
                .qualifiedGrid = 136, .qualifiedThreads = 128},
    PhysicsCase{.bucket = 32, .ues = 8, .layout = SolveLayout::mixed,
                .generalGrid = 68, .generalThreads = 128, .qualifiedGrid = 136, .qualifiedThreads = 64},
    PhysicsCase{.bucket = 32, .ues = 16, .layout = SolveLayout::mixed,
                .generalGrid = 68, .generalThreads = 128, .qualifiedGrid = 136, .qualifiedThreads = 64}),
    ::testing::Values(StoredWeights::fp32, StoredWeights::fp16)));

} // namespace
