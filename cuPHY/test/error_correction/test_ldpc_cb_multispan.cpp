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

#include "ldpc/ldpc_cb_kernel_api.h"
#include "cuphy.hpp"
#include "ldpc_decode_test_vec_gen.hpp"

#include <gtest/gtest.h>
#include <array>
#include <cstddef>
#include <memory>
#include <numeric>
#include <vector>

namespace {

struct decode_case
{
    uint8_t algo;
    uint16_t bg;
    uint16_t Z; //!< Lifting size (bits per lifted node).
    uint16_t p; //!< Number of parity-check nodes.
};

class LdpcCbMultiSpan : public ::testing::TestWithParam<decode_case>
{
protected:
    void SetUp() override
    {
        int count = 0;
        if (cuInit(0) != CUDA_SUCCESS || cuDeviceGetCount(&count) != CUDA_SUCCESS || count == 0)
        {
            GTEST_SKIP() << "CUDA device required";
        }
        CUdevice device{};
        int major = 0, minor = 0;
        ASSERT_EQ(cuDeviceGet(&device, 0), CUDA_SUCCESS);
        ASSERT_EQ(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device), CUDA_SUCCESS);
        ASSERT_EQ(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device), CUDA_SUCCESS);
        if (!((major == 9 && minor == 0) || (major == 10 && minor == 0) ||
              (major == 12 && (minor == 0 || minor == 1))))
        {
            GTEST_SKIP() << "Indexed band decoders are not registered on " << major << '.' << minor;
        }
        const cuphyLdpcCbKernelChooserConfig_t config{CUPHY_R_16F, 32.0f, 0};
        ASSERT_EQ(cuphyCreateLdpcCbKernelChooser(&chooser_, &config), CUPHY_STATUS_SUCCESS);
        const cuphyLdpcCbLaunchStaticConfig_t static_config{CUPHY_R_16F, 32.0f, 0};
        ASSERT_EQ(cuphyCreateLdpcCbLaunchPreparer(&preparer_, &static_config), CUPHY_STATUS_SUCCESS);
        ASSERT_EQ(cuStreamCreate(&stream_, CU_STREAM_NON_BLOCKING), CUDA_SUCCESS);
    }

    void TearDown() override
    {
        if (stream_) { EXPECT_EQ(cuStreamSynchronize(stream_), CUDA_SUCCESS); }
        if (exec_) { EXPECT_EQ(cuGraphExecDestroy(exec_), CUDA_SUCCESS); }
        if (graph_) { EXPECT_EQ(cuGraphDestroy(graph_), CUDA_SUCCESS); }
        if (launch_) { EXPECT_EQ(cuphyLdpcCbPreparedLaunchDeinit(launch_), CUPHY_STATUS_SUCCESS); }
        if (preparer_) { EXPECT_EQ(cuphyDestroyLdpcCbLaunchPreparer(preparer_), CUPHY_STATUS_SUCCESS); }
        if (chooser_) { EXPECT_EQ(cuphyDestroyLdpcCbKernelChooser(chooser_), CUPHY_STATUS_SUCCESS); }
        if (stream_) { EXPECT_EQ(cuStreamDestroy(stream_), CUDA_SUCCESS); }
    }

    enum class path { spi, prepared, graph };

    void check_decode(path route)
    {
        const auto c = GetParam();
        SCOPED_TRACE(::testing::Message() << "algo=" << +c.algo << " Z=" << c.Z);
        cuphyLdpcCbSubgroupKey_t key{static_cast<cuphyLdpcCbBaseGraph_t>(c.bg), c.Z, c.p,
                                    static_cast<uint16_t>((c.bg == 1 ? 22 : 10) * c.Z),
                                    CUPHY_LDPC_CB_CRC_NONE, 10, c.algo};
        cuphyLdpcCbKernelChoice_t choice{};
        ASSERT_EQ(cuphyLdpcCbChooseKernel(chooser_, &key, &choice), CUPHY_STATUS_SUCCESS);
        ASSERT_NE(choice.traits.requires_host_group_index, 0);
        const int packing = choice.traits.codewords_per_cta;
        ASSERT_GT(packing, 0);
        // Each span starts a new CTA; the middle span crosses a packing boundary.
        const std::array<int, 3> counts{1, packing + 1, 2 * packing - 1};
        const int num_cw = std::accumulate(counts.begin(), counts.end(), 0);
        cuphy::context ctx;
        cuphy::rng rng{1234};
        ldpc_decode_test_vec_gen tv(ctx, rng,
            test_vec_gen_params(CUPHY_R_16F, c.bg, c.Z, c.p, num_cw,
                                -1, -1.0f, -1, CUPHY_QAM_2, 12.0f, true, CUPHY_LDPC_CRC_NONE));
        tv.generate();
        const auto& cfg = tv.config();
        cuphy::tensor_device decoded(CUPHY_BIT, cfg.K, num_cw, cuphy::tensor_flags::align_coalesce);
        ASSERT_EQ(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(decoded.addr()), 0xA5,
                                 decoded.desc().get_size_in_bytes(), stream_), CUDA_SUCCESS);
        cuphy::tensor_ref llr(tv.LLR_desc(), tv.LLR_addr());
        std::array<cuphyLdpcCbBufferSpan_t, 3> spans{};
        int first = 0;
        for (std::size_t i = 0; i < spans.size(); ++i)
        {
            const cuphy::index_group slice(cuphy::dim_all(), cuphy::index_range(first, first + counts[i]));
            const auto in = llr.subset(slice);
            auto out = decoded.subset(slice);
            spans[i].llr_base = static_cast<const uint8_t*>(in.addr());
            spans[i].llr_stride_bytes = static_cast<uint32_t>(llr.desc().get_stride(1)) * sizeof(uint16_t);
            spans[i].bits_base = static_cast<uint32_t*>(out.addr());
            spans[i].bits_stride_bytes = static_cast<uint32_t>(decoded.desc().get_stride(1) / 8);
            spans[i].num_cb = static_cast<uint16_t>(counts[i]);
            first += counts[i];
        }
        const cuphyLdpcCbSubgroupDesc_t subgroup{key, spans.data(), spans.size()};
        const cuphyLdpcCbLaunchBatchDesc_t batch{&subgroup, 1, nullptr};
        const cuphyLdpcCbKernelLaunchBatch_t spi_launch{&choice, &batch};
        cuphyLdpcCbKernelNodeParams_t spi_params{};
        CUDA_KERNEL_NODE_PARAMS params{};
        if (route == path::spi)
        {
            ASSERT_EQ(cuphyLdpcCbBuildKernelNodeParams(&spi_launch, &spi_params), CUPHY_STATUS_SUCCESS);
            params = spi_params.params;
        }
        else
        {
            cuphyLdpcCbLaunchFamily_t family{};
            ASSERT_EQ(cuphyLdpcCbQueryLaunchFamily(preparer_, &key, &family), CUPHY_STATUS_SUCCESS);
            const cuphyLdpcCbPreparedLaunchConfig_t capacity{1, static_cast<uint32_t>(num_cw)};
            std::size_t bytes = 0, alignment = 0;
            ASSERT_EQ(cuphyLdpcCbPreparedLaunchGetWorkspaceSize(preparer_, &family, &capacity, &bytes,
                                                               &alignment), CUPHY_STATUS_SUCCESS);
            workspace_.resize(bytes + alignment);
            void* storage = workspace_.data();
            std::size_t space = workspace_.size();
            ASSERT_NE(std::align(alignment, bytes, storage, space), nullptr);
            ASSERT_EQ(cuphyLdpcCbPreparedLaunchInitInPlace(preparer_, &family, &capacity, storage,
                                                           bytes, &launch_), CUPHY_STATUS_SUCCESS);
            ASSERT_EQ(cuphyLdpcCbPrepareLaunch(launch_, &batch, nullptr), CUPHY_STATUS_SUCCESS);
            ASSERT_EQ(cuphyLdpcCbGetKernelNodeParams(launch_, &params), CUPHY_STATUS_SUCCESS);
        }
        // Uneven spans need 1 + 2 + 2 CTAs, rather than rounding the whole batch.
        ASSERT_EQ(params.gridDimX, 5U);
        const auto* desc = static_cast<const cuphyLDPCDecodeDesc_t*>(params.kernelParams[0]);
        for (int i = 0; i < 3; ++i)
        {
            ASSERT_EQ(desc->llr_output[i].stride_elements, (i == 0 ? 0 : 2 * i - 1));
            ASSERT_EQ(desc->llr_output[i].num_codewords, 2 * i + 1);
        }
        if (route == path::graph)
        {
            ASSERT_EQ(cuGraphCreate(&graph_, 0), CUDA_SUCCESS);
            CUgraphNode node{};
            ASSERT_EQ(cuGraphAddKernelNode(&node, graph_, nullptr, 0, &params), CUDA_SUCCESS);
            ASSERT_EQ(cuGraphInstantiate(&exec_, graph_, 0), CUDA_SUCCESS);
            ASSERT_EQ(cuGraphLaunch(exec_, stream_), CUDA_SUCCESS);
        }
        else
        {
            ASSERT_EQ(cuLaunchKernel(params.func, params.gridDimX, params.gridDimY, params.gridDimZ,
                                     params.blockDimX, params.blockDimY, params.blockDimZ,
                                     params.sharedMemBytes, stream_, params.kernelParams, params.extra), CUDA_SUCCESS);
        }
        ASSERT_EQ(cuStreamSynchronize(stream_), CUDA_SUCCESS);
        const int B = tv.src_bits().dimensions()[0];
        const auto info = decoded.subset(cuphy::index_group(cuphy::index_range(0, B), cuphy::dim_all()));
        cuphy::tensor_device difference(CUPHY_BIT, B, num_cw);
        cuphy::typed_tensor<CUPHY_R_32U, cuphy::pinned_alloc> errors(1, num_cw);
        cuphy::tensor_xor(difference, info, tv.src_bits());
        cuphy::tensor_reduction_sum(errors, difference, 0);
        ASSERT_EQ(cuCtxSynchronize(), CUDA_SUCCESS);
        for (int i = 0; i < num_cw; ++i)
        {
            EXPECT_EQ(errors(0, i), 0U) << "codeword=" << i;
        }
    }

    cuphyLdpcCbKernelChooser_t chooser_{};
    cuphyLdpcCbLaunchPreparer_t preparer_{};
    cuphyLdpcCbPreparedLaunch_t launch_{};
    std::vector<uint8_t> workspace_;
    CUstream stream_{};
    CUgraph graph_{};
    CUgraphExec exec_{};
};

TEST_P(LdpcCbMultiSpan, SpiDecodesEverySpan) { check_decode(path::spi); }
TEST_P(LdpcCbMultiSpan, PreparedDecodesEverySpan) { check_decode(path::prepared); }
TEST_P(LdpcCbMultiSpan, GraphDecodesEverySpan) { check_decode(path::graph); }

INSTANTIATE_TEST_SUITE_P(IndexedAlgorithms, LdpcCbMultiSpan, ::testing::Values(
    decode_case{201, 1, 32, 8}, decode_case{201, 1, 384, 8},
    decode_case{211, 1, 2, 8}, decode_case{211, 1, 16, 8}, decode_case{211, 1, 30, 8},
    decode_case{212, 2, 2, 8}, decode_case{212, 2, 16, 8}, decode_case{212, 2, 30, 8}));

} // namespace
