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

#include "ml_bfw_pack_internal.cuh"
#include "common.hpp"
#include "test_ml_bfw_cuda_helpers.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

using ml_bfw_test::checkCuda;
using ml_bfw_test::DeviceBuffer;

// Two layers of (I,Q)=(1,-1), beta=1: exponent 0 and the repeating
// 9-bit two's-complement words 001/1ff, independently encoded below.
__global__ void packKnownWeights(const ml_bfw::AdaptEntry* entries)
{
    __shared__ float2 weights[2 * 65];
    for(unsigned int index = threadIdx.x; index < 2 * 65; index += blockDim.x)
    {
        weights[index] = make_float2(1.0F, -1.0F);
    }
    __syncthreads();
    ml_bfw::packModelEntryPhysical<2, 128>(entries[blockIdx.x], weights, 1.0F, threadIdx.x);
}

struct HeaderCase final
{
    int32_t base{};
    std::array<uint8_t, 2> firstAtNine{};
    std::array<uint8_t, 2> secondAtNine{};
    std::array<uint8_t, 2> firstAt247{};
    std::array<uint8_t, 2> secondAt247{};
};

class MlBfwPacking : public ml_bfw_test::QualifiedGpuTest,
                          public ::testing::WithParamInterface<HeaderCase> {};

TEST_P(MlBfwPacking, HeaderAndPayloadMatchLiteralBytesAtNonzeroPrgs)
{
    constexpr std::size_t groups{300};
    constexpr std::size_t layerBytes{147};
    constexpr uint8_t untouched{0xA5};
    const auto& test{GetParam()};
    DeviceBuffer<uint8_t> output{std::vector<uint8_t>(2 * groups * layerBytes, untouched)};
    std::vector<ml_bfw::AdaptEntry> descriptors(2);
    descriptors[0].localPrbGroup = 9;
    descriptors[1].localPrbGroup = 247;
    for(auto& entry : descriptors)
    {
        entry.active = 1;
        entry.streams = 2;
        entry.nPrbGroups = groups;
        entry.output = output.get();
        entry.compressionBitwidth = 9;
        entry.beta = 1.0F;
        entry.beamIdBase = test.base;
    }
    DeviceBuffer<ml_bfw::AdaptEntry> entries{descriptors};
    // The descriptor-local PRGs differ from both launch indices 0 and 1.
    checkCuda(ml_bfw_1::launch_kernel<packKnownWeights>(
        dim3(2), dim3(128), 0, stream_, entries.get()));
    checkCuda(cuStreamSynchronize(stream_));
    const auto bytes{output.download()};
    static constexpr std::array<uint8_t, 9> payload{
        0x00, 0xFF, 0xC0, 0x3F, 0xF0, 0x0F, 0xFC, 0x03, 0xFF};
    const std::array<std::array<uint8_t, 2>, 4> headers{
        test.firstAtNine, test.secondAtNine, test.firstAt247, test.secondAt247};
    for(std::size_t layer = 0; layer < 2; ++layer)
    {
        for(std::size_t prg = 0; prg < groups; ++prg)
        {
            const auto offset{(layer * groups + prg) * layerBytes};
            if(prg != 9 && prg != 247)
            {
                for(std::size_t byte = 0; byte < layerBytes; ++byte)
                {
                    EXPECT_EQ(bytes[offset + byte], untouched) << "Unexpected write at " << offset + byte;
                }
                continue;
            }
            const auto& header{headers[(prg == 9 ? 0U : 2U) + layer]};
            EXPECT_EQ(bytes[offset], 0) << "Exponent must be zero";
            EXPECT_EQ(bytes[offset + 1], header[0]);
            EXPECT_EQ(bytes[offset + 2], header[1]);
            for(std::size_t byte = 0; byte < 144; ++byte)
            {
                EXPECT_EQ(bytes[offset + 3 + byte], payload[byte % payload.size()])
                    << "layer=" << layer << " prg=" << prg << " payload byte=" << byte;
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(BeamIds, MlBfwPacking, ::testing::Values(
    HeaderCase{0x1234, {0x12, 0x3D}, {0x12, 0xC6}, {0x13, 0x2B}, {0x13, 0xB4}},
    HeaderCase{0x7FF8, {0x80, 0x01}, {0x80, 0x8A}, {0x80, 0xEF}, {0x81, 0x78}}));

} // namespace
