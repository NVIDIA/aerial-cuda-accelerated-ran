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

// The input SNR rescale as the runtime launches it: binding, a production
// window, an eager stream run, a captured graph and a partial replay of that
// graph over a new slot. The model's channel buffer is held to a host FP64
// expectation built from the SRS source, so both a rescale that is never
// launched and one that reads the wrong UE prefix fail. With
// ML_BFW_INPUT_SNR_SCALE=0 the same cases require the unscaled channel.

#include "ml_bfw_model.h"
#include "test_ml_bfw_cuda_helpers.hpp"

#include <cuda.h>
#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef ML_BFW_INPUT_SNR_SCALE
#define ML_BFW_INPUT_SNR_SCALE 1
#endif

namespace
{

using ml_bfw_test::checkCuda;

constexpr uint32_t kAntennas = ML_BFW_MODEL_GNB_ANT;
// The single-cell production window.
constexpr uint32_t kCapacity = 136;
constexpr uint32_t kPartialEntries = 100;
// Unequal ranks on the rank-2 canvas: 13 caller layers, UE-major and dense, on
// the 16-stream bucket. The model's channel buffer holds them as a live prefix.
constexpr std::array<uint8_t, 8> kRanks{2, 1, 2, 2, 1, 2, 1, 2};
constexpr uint32_t kUes = static_cast<uint32_t>(kRanks.size());
constexpr uint32_t kStreams = 13;
constexpr uint32_t kBucket = 16;
constexpr std::size_t kPackedLayerBytes = kAntennas / 4 * 9 + 1;

// One slot's caller-side inputs: the FP16 SRS source and the reported SNRs.
struct Slot final
{
    std::vector<__half2> srs;   // [entry][antenna][stream]
    std::vector<float> snrDb;   // [ue], one report per UE for the group
    uint32_t entries{};
};

[[nodiscard]] Slot makeSlot(const uint32_t seed, const uint32_t entries, const std::array<float, kUes>& snrDb)
{
    Slot slot;
    slot.entries = entries;
    slot.snrDb.assign(snrDb.begin(), snrDb.end());
    slot.srs.resize(static_cast<std::size_t>(kCapacity) * kAntennas * kStreams);
    std::mt19937 generator{seed};
    std::normal_distribution<float> normal{0.0F, 1.0F};
    // UE powers span about 24 dB and the two columns of a rank-2 UE differ, so
    // neither a missing rescale nor a per-column gain meets the expectation.
    std::array<float, kStreams> amplitude{};
    uint32_t stream = 0;
    for(uint32_t ue = 0; ue < kUes; ++ue)
    {
        for(uint32_t lane = 0; lane < kRanks[ue]; ++lane)
        {
            amplitude[stream++] = 0.01F * static_cast<float>(1U << (ue % 5U)) * (lane == 0 ? 1.0F : 0.6F);
        }
    }
    for(std::size_t index = 0; index < slot.srs.size(); ++index)
    {
        const float scale = amplitude[index % kStreams];
        slot.srs[index] = __floats2half2_rn(scale * normal(generator), scale * normal(generator));
    }
    return slot;
}

// The channel the model must see: the FP16 source times one gain per (entry,
// UE), unity when the build has the rescale off.
[[nodiscard]] std::vector<double> expectedChannel(const Slot& slot)
{
    std::vector<double> expected(static_cast<std::size_t>(slot.entries) * kAntennas * kStreams * 2);
    for(uint32_t entry = 0; entry < slot.entries; ++entry)
    {
        uint32_t first = 0;
        for(uint32_t ue = 0; ue < kUes; ++ue)
        {
            const uint32_t rank = kRanks[ue];
            double energy = 0.0;
            for(uint32_t antenna = 0; antenna < kAntennas; ++antenna)
            {
                for(uint32_t stream = first; stream < first + rank; ++stream)
                {
                    const float2 value = __half22float2(
                        slot.srs[(static_cast<std::size_t>(entry) * kAntennas + antenna) * kStreams + stream]);
                    const double real = static_cast<double>(value.x);
                    const double imaginary = static_cast<double>(value.y);
                    energy += real * real + imaginary * imaginary;
                }
            }
            double gain = 1.0;
#if ML_BFW_INPUT_SNR_SCALE
            const double saturated = std::fmin(static_cast<double>(ML_BFW_SNR_MAX_DB),
                                               std::fmax(static_cast<double>(ML_BFW_SNR_MIN_DB),
                                                         static_cast<double>(slot.snrDb[ue])));
            gain = std::sqrt(std::pow(10.0, saturated / 10.0) * kAntennas * rank / energy);
#endif
            for(uint32_t antenna = 0; antenna < kAntennas; ++antenna)
            {
                for(uint32_t stream = first; stream < first + rank; ++stream)
                {
                    const std::size_t index = (static_cast<std::size_t>(entry) * kAntennas + antenna) * kStreams + stream;
                    const float2 value = __half22float2(slot.srs[index]);
                    expected[2 * index] = gain * static_cast<double>(value.x);
                    expected[2 * index + 1] = gain * static_cast<double>(value.y);
                }
            }
            first += rank;
        }
    }
    return expected;
}

class InputSnrScaleRuntime : public ::testing::Test
{
protected:
    void SetUp() override
    {
        if(ML_BFW_MODEL_MAX_UES < kUes || ML_BFW_MODEL_MAX_RANK < 2U || ML_BFW_MODEL_MAX_STREAMS < kBucket)
        {
            GTEST_SKIP() << "Input SNR rescale runtime case requires the 8-UE rank-2 point";
        }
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
        checkCuda(cuCtxGetCurrent(&previous_));
        checkCuda(cuDeviceGet(&device_, 0));
        checkCuda(cuDevicePrimaryCtxRetain(&context_, device_));
        checkCuda(cuCtxSetCurrent(context_));
        checkCuda(cuStreamCreate(&stream_, CU_STREAM_NON_BLOCKING));
        // The channel buffer is only written by the separate input producers.
        // The rescale already selects them; a build without it must as well.
        ASSERT_EQ(setenv("ML_BFW_INPUT_FUSE", "0", 1), 0);

        const std::size_t srsBytes = static_cast<std::size_t>(kCapacity) * kAntennas * kStreams * sizeof(__half2);
        checkCuda(cuMemAlloc(&srs_, srsBytes));
        checkCuda(cuMemAlloc(&packed_, static_cast<std::size_t>(kCapacity) * kStreams * kPackedLayerBytes));

        model_.reset(ml_bfw::createModel());
        ASSERT_EQ(model_ != nullptr, true) << "createModel failed";
        mlBfwStaticConfig config{};
        config.struct_size = sizeof(config);
        config.max_samples_capacity = kCapacity;
        config.n_ues = kUes;
        config.rank = 2; // the widest rank, which lays the slot out
        checkModel(model_->configure(config));
        checkModel(model_->initialize());
        cuComplex* weights = nullptr;
        float* snr = nullptr;
        checkModel(model_->getBuffers(&channel_, &snr, &weights, &flags_));
    }

    void TearDown() override
    {
        if(stream_ != nullptr)
        {
            static_cast<void>(cuStreamSynchronize(stream_));
        }
        if(executable_ != nullptr)
        {
            static_cast<void>(cuGraphExecDestroy(executable_));
        }
        if(graph_ != nullptr)
        {
            static_cast<void>(cuGraphDestroy(graph_));
        }
        model_.reset();
        if(packed_ != 0)
        {
            static_cast<void>(cuMemFree(packed_));
        }
        if(srs_ != 0)
        {
            static_cast<void>(cuMemFree(srs_));
        }
        if(stream_ != nullptr)
        {
            static_cast<void>(cuStreamDestroy(stream_));
        }
        if(context_ != nullptr)
        {
            static_cast<void>(cuDevicePrimaryCtxRelease(device_));
            static_cast<void>(cuCtxSetCurrent(previous_));
        }
    }

    // Upload the slot's SRS source and bind its descriptors to the model.
    void bind(const Slot& slot)
    {
        checkCuda(cuStreamSynchronize(stream_));
        checkCuda(cuMemcpyHtoD(srs_, slot.srs.data(), slot.srs.size() * sizeof(__half2)));
        layers_.assign(kStreams, mlBfwSrsLayerInput{});
        for(uint32_t stream = 0; stream < kStreams; ++stream)
        {
            mlBfwSrsLayerInput& layer = layers_[stream];
            layer.channel = reinterpret_cast<const __half2*>(srs_) + stream;
            layer.strides[0] = static_cast<int32_t>(kAntennas * kStreams); // next PRB group
            layer.strides[1] = static_cast<int32_t>(kStreams);             // next antenna
            layer.strides[2] = 1;
            layer.element_size_bytes = ML_BFW_SRS_COMPLEX_FP16_BYTES;
            layer.prb_group_stride = 1;
            layer.n_valid_prg = static_cast<uint16_t>(slot.entries);
        }
        snr_ = slot.snrDb;
        group_ = mlBfwGroupInput{};
        group_.layers = layers_.data();
        group_.ue_snr_db = snr_.data();
        group_.bfw_comp_coef = reinterpret_cast<uint8_t*>(packed_);
        group_.streams = kStreams;
        group_.n_ues = static_cast<uint16_t>(kUes);
        group_.rank = 2;
        group_.ue_ranks = kRanks.data();
        group_.n_prb_groups = slot.entries;
        group_.beam_id_offset = -1;
        mlBfwBinding binding{};
        binding.struct_size = sizeof(binding);
        binding.groups = &group_;
        binding.group_count = 1;
        binding.compression_bitwidth = 9;
        binding.beta = 1.0F;
        uint32_t active = 0;
        checkModel(model_->bind(binding, active));
        ASSERT_EQ(active, slot.entries) << "binding did not activate the slot's entries";
    }

    void runStream()
    {
        checkModel(model_->enqueue(stream_, kCapacity));
        checkCuda(cuStreamSynchronize(stream_));
    }

    // Capture one enqueue of the bound slot; the graph is replayed afterwards.
    void capture()
    {
        checkCuda(cuStreamBeginCapture(stream_, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
        const ml_bfw::ModelStatus enqueued = model_->enqueue(stream_, kCapacity);
        const CUresult captured = cuStreamEndCapture(stream_, &graph_);
        checkModel(enqueued);
        checkCuda(captured);
        checkCuda(cuGraphInstantiate(&executable_, graph_, 0));
        checkCuda(cuGraphUpload(executable_, stream_));
        checkCuda(cuStreamSynchronize(stream_));
    }

    // Replay the captured graph over a cleared channel buffer, so a replay that
    // skipped the input stage cannot pass on the previous run's contents.
    void replay()
    {
        checkCuda(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(channel_), 0,
                                  static_cast<std::size_t>(kCapacity) * kAntennas * kBucket * sizeof(cuComplex),
                                  stream_));
        checkCuda(cuGraphLaunch(executable_, stream_));
        checkCuda(cuStreamSynchronize(stream_));
    }

    [[nodiscard]] std::vector<cuComplex> downloadChannel() const
    {
        std::vector<cuComplex> channel(static_cast<std::size_t>(kCapacity) * kAntennas * kBucket);
        checkCuda(cuMemcpyDtoH(channel.data(), reinterpret_cast<CUdeviceptr>(channel_),
                               channel.size() * sizeof(cuComplex)));
        return channel;
    }

    // Hold the slot's active entries to the host expectation and the columns
    // past the live prefix to exact zero; the remaining entries must be inactive.
    void expectChannel(const Slot& slot, const std::vector<cuComplex>& channel, const char* what) const
    {
        const std::vector<double> expected = expectedChannel(slot);
        std::size_t mismatches = 0;
        std::string first;
        for(uint32_t entry = 0; entry < slot.entries; ++entry)
        {
            for(uint32_t antenna = 0; antenna < kAntennas; ++antenna)
            {
                for(uint32_t column = 0; column < kBucket; ++column)
                {
                    const cuComplex got = channel[(static_cast<std::size_t>(entry) * kAntennas + antenna) * kBucket + column];
                    double wantReal = 0.0;
                    double wantImaginary = 0.0;
                    if(column < kStreams)
                    {
                        const std::size_t index = (static_cast<std::size_t>(entry) * kAntennas + antenna) * kStreams + column;
                        wantReal = expected[2 * index];
                        wantImaginary = expected[2 * index + 1];
                    }
                    const double tolerance = 1.0e-4 * (std::fabs(wantReal) + std::fabs(wantImaginary));
                    const double realError = std::fabs(static_cast<double>(got.x) - wantReal);
                    const double imaginaryError = std::fabs(static_cast<double>(got.y) - wantImaginary);
                    if(realError <= tolerance && imaginaryError <= tolerance)
                    {
                        continue;
                    }
                    if(mismatches++ == 0)
                    {
                        first = "entry " + std::to_string(entry) + " antenna " + std::to_string(antenna)
                              + " column " + std::to_string(column) + ": (" + std::to_string(got.x) + ", "
                              + std::to_string(got.y) + ") != (" + std::to_string(wantReal) + ", "
                              + std::to_string(wantImaginary) + ")";
                    }
                }
            }
        }
        EXPECT_EQ(mismatches, std::size_t{0}) << what << ": first at " << first;
        std::vector<uint32_t> flags(kCapacity);
        checkCuda(cuMemcpyDtoH(flags.data(), reinterpret_cast<CUdeviceptr>(flags_), flags.size() * sizeof(uint32_t)));
        std::size_t wrongFlags = 0;
        for(uint32_t entry = 0; entry < kCapacity; ++entry)
        {
            if((flags[entry] == ML_BFW_ENTRY_ACTIVE) != (entry < slot.entries))
            {
                ++wrongFlags;
            }
        }
        EXPECT_EQ(wrongFlags, std::size_t{0}) << what << ": entry activity does not follow the binding";
    }

private:
    void checkModel(const ml_bfw::ModelStatus status) const
    {
        if(status != ml_bfw::ModelStatus::kSuccess)
        {
            throw std::runtime_error(model_->getLastError());
        }
    }

    struct ModelDeleter final
    {
        void operator()(ml_bfw::IModel* model) const noexcept { ml_bfw::destroyModel(model); }
    };

    std::unique_ptr<ml_bfw::IModel, ModelDeleter> model_;
    std::vector<mlBfwSrsLayerInput> layers_;
    std::vector<float> snr_;
    mlBfwGroupInput group_{};
    cuComplex* channel_{};
    uint32_t* flags_{};
    CUdeviceptr srs_{};
    CUdeviceptr packed_{};
    CUgraph graph_{};
    CUgraphExec executable_{};
    CUstream stream_{};
    CUdevice device_{};
    CUcontext previous_{};
    CUcontext context_{};
};

// 55 dB and -30 dB are outside the model's range and saturate at its bounds.
constexpr std::array<float, kUes> kFullSlotSnrDb{10.0F, 55.0F, -3.0F, 25.0F, 0.0F, 40.0F, -30.0F, 17.5F};
constexpr std::array<float, kUes> kPartialSlotSnrDb{30.0F, 5.0F, 12.0F, -10.0F, 22.5F, 8.0F, 35.0F, 1.0F};

TEST_F(InputSnrScaleRuntime, StreamRunScalesEachUeOfTheBoundSlot)
{
    const Slot slot = makeSlot(6721, kCapacity, kFullSlotSnrDb);
    bind(slot);
    runStream();
    expectChannel(slot, downloadChannel(), "stream run");
}

TEST_F(InputSnrScaleRuntime, GraphReplayMatchesTheStreamRun)
{
    const Slot slot = makeSlot(6721, kCapacity, kFullSlotSnrDb);
    bind(slot);
    runStream();
    const std::vector<cuComplex> streamed = downloadChannel();
    capture();
    replay();
    const std::vector<cuComplex> replayed = downloadChannel();
    expectChannel(slot, replayed, "graph replay");
    std::size_t different = 0;
    for(std::size_t index = 0; index < streamed.size(); ++index)
    {
        if(streamed[index].x != replayed[index].x || streamed[index].y != replayed[index].y)
        {
            ++different;
        }
    }
    EXPECT_EQ(different, std::size_t{0}) << "graph replay and stream run disagree";
}

TEST_F(InputSnrScaleRuntime, PartialReplayScalesTheNewSlot)
{
    // Capture over a full slot, then replay the same graph for a slot that
    // fills only part of the window with different channels and SNRs.
    bind(makeSlot(6721, kCapacity, kFullSlotSnrDb));
    capture();
    const Slot partial = makeSlot(1298, kPartialEntries, kPartialSlotSnrDb);
    bind(partial);
    replay();
    expectChannel(partial, downloadChannel(), "partial replay");
}

} // namespace
