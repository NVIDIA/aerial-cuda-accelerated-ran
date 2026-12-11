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

// The input SNR rescale against expectations computed on the host in FP64,
// independent of the fusion arms: per-UE target power, a common gain within each
// UE, saturation of an out-of-range report, and the cases left untouched (dead
// columns, an all-zero UE, inactive entries).

#include "ml_bfw_input_snr_scale.cuh"
#include "test_ml_bfw_cuda_helpers.hpp"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace
{

constexpr uint32_t kAntennas = ML_BFW_MODEL_GNB_ANT;
constexpr uint32_t kBucket = 8;
constexpr uint32_t kPhysUes = 4;
constexpr uint32_t kUes = 3;
constexpr uint8_t kDead = ml_bfw::kDeadColumn;
// Canvas rank 2 holding true ranks {2, 1, 2}: UE1's second slot and the last
// two columns carry no layer. Layers are UE-major and dense, so the source
// layer of each live column tells its UE.
constexpr uint8_t kSourceOfColumn[kBucket] = {0, 1, 2, kDead, 3, 4, kDead, kDead};
constexpr int kUeOfColumn[kBucket] = {0, 0, 1, -1, 2, 2, -1, -1};
constexpr uint8_t kTrueRanks[kUes] = {2, 1, 2};

enum class Sample : uint32_t { Mixed = 0, ZeroUe = 1, Inactive = 2, Count = 3 };

constexpr uint32_t index(Sample sample) { return static_cast<uint32_t>(sample); }

ml_bfw::AdaptEntry makeEntry(bool active)
{
    ml_bfw::AdaptEntry entry;
    std::memset(&entry, 0, sizeof(entry));
    entry.active = active ? 1U : 0U;
    entry.nUe = kUes;
    entry.streams = 5;
    std::memset(entry.srcOfColumn, kDead, sizeof(entry.srcOfColumn));
    std::memcpy(entry.srcOfColumn, kSourceOfColumn, sizeof(kSourceOfColumn));
    // The UE-major rank prefix bind() fills; padded UE rows repeat the total.
    int prefix = 0;
    for(uint32_t u = 0; u < ML_BFW_MODEL_MAX_UES; ++u)
    {
        if(u < kUes)
        {
            entry.ueRank[u] = kTrueRanks[u];
            prefix += kTrueRanks[u];
        }
        entry.offsets[u + 1] = prefix;
    }
    return entry;
}

class InputSnrScale : public ::testing::Test
{
protected:
    void SetUp() override
    {
        // Driver API on the primary context with an explicit non-blocking
        // stream. Unlike QualifiedGpuTest this needs no SM120 qualification:
        // the kernel has no architecture-specific path.
        // Only a missing device skips; any other driver error fails the test.
        const CUresult initialized = cuInit(0);
        if(initialized == CUDA_ERROR_NO_DEVICE)
        {
            GTEST_SKIP() << "Input SNR rescale requires a CUDA device";
        }
        ASSERT_EQ(initialized, CUDA_SUCCESS) << "cuInit failed";
        int devices = 0;
        ASSERT_EQ(cuDeviceGetCount(&devices), CUDA_SUCCESS) << "cuDeviceGetCount failed";
        if(devices == 0)
        {
            GTEST_SKIP() << "Input SNR rescale requires a CUDA device";
        }
        ml_bfw_test::checkCuda(cuCtxGetCurrent(&previous_));
        ml_bfw_test::checkCuda(cuDeviceGet(&device_, 0));
        ml_bfw_test::checkCuda(cuDevicePrimaryCtxRetain(&context_, device_));
        ml_bfw_test::checkCuda(cuCtxSetCurrent(context_));
        ml_bfw_test::checkCuda(cuStreamCreate(&stream_, CU_STREAM_NON_BLOCKING));
        // Columns of one UE get different powers, so a per-column gain would
        // change their ratio while the per-UE gain must not.
        std::mt19937 rng(20261201);
        std::normal_distribution<float> normal(0.0F, 1.0F);
        const float columnAmplitude[kBucket] = {0.7F, 2.3F, 1.1F, 0.9F, 3.1F, 0.4F, 1.7F, 0.6F};
        input_.resize(static_cast<size_t>(index(Sample::Count)) * kAntennas * kBucket);
        for(uint32_t b = 0; b < index(Sample::Count); ++b)
        {
            for(uint32_t a = 0; a < kAntennas; ++a)
            {
                for(uint32_t c = 0; c < kBucket; ++c)
                {
                    float2& v = at(input_, b, a, c);
                    v.x = columnAmplitude[c] * normal(rng);
                    v.y = columnAmplitude[c] * normal(rng);
                    if(static_cast<Sample>(b) == Sample::ZeroUe && kUeOfColumn[c] == 1)
                    {
                        v = {0.0F, 0.0F};
                    }
                }
            }
        }
        // Reported SNRs pass through the same saturation adaptSrsToModelKernel
        // applies; slot 3 is padding and must not be read.
        const float reported[kPhysUes] = {10.0F, 55.0F, -3.0F, 999.0F};
        snr_.resize(static_cast<size_t>(index(Sample::Count)) * kPhysUes);
        for(uint32_t b = 0; b < index(Sample::Count); ++b)
        {
            for(uint32_t u = 0; u < kPhysUes; ++u)
            {
                snr_[b * kPhysUes + u] = u < kUes ? ml_bfw::saturateModelSnrDb(reported[u])
                                                  : ML_BFW_PADDING_SNR_DB;
            }
        }
        entries_ = {makeEntry(true), makeEntry(true), makeEntry(false)};
        output_ = run();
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

    static float2& at(std::vector<float2>& h, uint32_t b, uint32_t a, uint32_t c)
    {
        return h[(static_cast<size_t>(b) * kAntennas + a) * kBucket + c];
    }

    static double columnEnergy(const std::vector<float2>& h, uint32_t b, uint32_t c)
    {
        double energy = 0.0;
        for(uint32_t a = 0; a < kAntennas; ++a)
        {
            const float2 v = h[(static_cast<size_t>(b) * kAntennas + a) * kBucket + c];
            energy += static_cast<double>(v.x) * v.x + static_cast<double>(v.y) * v.y;
        }
        return energy;
    }

    // Mean |h|^2 per element over the UE's live columns.
    static double uePower(const std::vector<float2>& h, uint32_t b, int ue)
    {
        double energy = 0.0;
        int live = 0;
        for(uint32_t c = 0; c < kBucket; ++c)
        {
            if(kUeOfColumn[c] != ue)
            {
                continue;
            }
            energy += columnEnergy(h, b, c);
            ++live;
        }
        return energy / (static_cast<double>(kAntennas) * live);
    }

    // The production kernel, resolved and launched the way the runtime does it.
    std::vector<float2> run()
    {
        CUfunction function = nullptr;
        if(cudaGetFuncBySymbol(&function, reinterpret_cast<const void*>(ml_bfw::scaleChannelToSnrKernel))
           != cudaSuccess)
        {
            throw std::runtime_error("cudaGetFuncBySymbol failed for scaleChannelToSnrKernel");
        }
        const ml_bfw_test::DeviceBuffer<ml_bfw::AdaptEntry> entries{entries_};
        const ml_bfw_test::DeviceBuffer<float2> channel{input_};
        const ml_bfw_test::DeviceBuffer<float> snr{snr_};
        const ml_bfw::AdaptEntry* entryPointer = entries.get();
        float2* channelPointer = channel.get();
        const float* snrPointer = snr.get();
        uint32_t batch = index(Sample::Count);
        uint32_t bucket = kBucket;
        uint32_t physUes = kPhysUes;
        void* arguments[] = {&entryPointer, &channelPointer, &snrPointer, &batch, &bucket, &physUes};
        ml_bfw_test::checkCuda(cuLaunchKernel(function, batch, 1, 1, 256, 1, 1, 0, stream_, arguments, nullptr));
        ml_bfw_test::checkCuda(cuStreamSynchronize(stream_));
        return channel.download();
    }

    std::vector<ml_bfw::AdaptEntry> entries_;
    std::vector<float2> input_;
    std::vector<float> snr_;
    std::vector<float2> output_;
    CUstream stream_{};

private:
    CUdevice device_{};
    CUcontext previous_{};
    CUcontext context_{};
};

TEST_F(InputSnrScale, EachUeReachesItsTargetPower)
{
    const double expectedDb[kUes] = {10.0, ML_BFW_SNR_MAX_DB, -3.0};
    for(int u = 0; u < static_cast<int>(kUes); ++u)
    {
        const double target = std::pow(10.0, expectedDb[u] / 10.0);
        EXPECT_NEAR(uePower(output_, index(Sample::Mixed), u) / target, 1.0, 1e-4) << "UE " << u;
    }
}

TEST_F(InputSnrScale, OutOfRangeReportUsesTheSaturatedSnr)
{
    // 55 dB is above ML_BFW_SNR_MAX_DB: the target is the bound, not the report.
    const double power = uePower(output_, index(Sample::Mixed), 1);
    EXPECT_NEAR(power / std::pow(10.0, ML_BFW_SNR_MAX_DB / 10.0), 1.0, 1e-4);
    EXPECT_LT(power, 0.5 * std::pow(10.0, 55.0 / 10.0));
}

TEST_F(InputSnrScale, GainIsCommonWithinEachUe)
{
    // UE0 and UE2 each own two columns of different power; one gain per UE
    // keeps the ratio between them.
    for(const auto& pair : {std::pair<uint32_t, uint32_t>{0, 1}, {4, 5}})
    {
        const double before = columnEnergy(input_, index(Sample::Mixed), pair.first)
                            / columnEnergy(input_, index(Sample::Mixed), pair.second);
        const double after = columnEnergy(output_, index(Sample::Mixed), pair.first)
                           / columnEnergy(output_, index(Sample::Mixed), pair.second);
        EXPECT_NEAR(after / before, 1.0, 1e-5) << "columns " << pair.first << "," << pair.second;
    }
}

TEST_F(InputSnrScale, DeadColumnsAreUntouched)
{
    for(uint32_t b = 0; b < index(Sample::Count); ++b)
    {
        for(uint32_t a = 0; a < kAntennas; ++a)
        {
            for(uint32_t c = 0; c < kBucket; ++c)
            {
                if(kUeOfColumn[c] >= 0)
                {
                    continue;
                }
                const float2 x = at(input_, b, a, c);
                const float2 y = at(output_, b, a, c);
                ASSERT_EQ(x.x, y.x) << "sample " << b << " antenna " << a << " column " << c;
                ASSERT_EQ(x.y, y.y) << "sample " << b << " antenna " << a << " column " << c;
            }
        }
    }
}

TEST_F(InputSnrScale, AllZeroUeStaysZeroAndOthersStillScale)
{
    EXPECT_EQ(uePower(output_, index(Sample::ZeroUe), 1), 0.0);
    EXPECT_NEAR(uePower(output_, index(Sample::ZeroUe), 0) / 10.0, 1.0, 1e-4);
    EXPECT_NEAR(uePower(output_, index(Sample::ZeroUe), 2) / std::pow(10.0, -0.3), 1.0, 1e-4);
}

TEST_F(InputSnrScale, InactiveEntryIsUntouched)
{
    const uint32_t b = index(Sample::Inactive);
    for(uint32_t a = 0; a < kAntennas; ++a)
    {
        for(uint32_t c = 0; c < kBucket; ++c)
        {
            const float2 x = at(input_, b, a, c);
            const float2 y = at(output_, b, a, c);
            ASSERT_EQ(x.x, y.x) << "antenna " << a << " column " << c;
            ASSERT_EQ(x.y, y.y) << "antenna " << a << " column " << c;
        }
    }
}

TEST(InputSnrSaturation, ClampsToTheModelRange)
{
    EXPECT_EQ(ml_bfw::saturateModelSnrDb(55.0F), ML_BFW_SNR_MAX_DB);
    EXPECT_EQ(ml_bfw::saturateModelSnrDb(-40.0F), ML_BFW_SNR_MIN_DB);
    EXPECT_EQ(ml_bfw::saturateModelSnrDb(12.5F), 12.5F);
}

} // namespace
