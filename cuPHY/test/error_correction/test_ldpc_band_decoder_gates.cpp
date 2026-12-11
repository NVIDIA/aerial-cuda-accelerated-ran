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

// Preconditions of the band decoders: BG1 (103, 201-204, 211) and BG2 (205, 212).
//
// These kernels emit hard decisions through ldpc_dec_output_x2_all_warps<22>.
// Because they are all blockDim == Z with one CTA per SM, that writer's
// words-per-warp template argument IS Kb -- it writes 22 * Z bits regardless
// of what the descriptor says. A BG1 descriptor carrying a smaller Kb would
// therefore overrun an output buffer the caller sized from it, so Kb == 22 is
// a precondition of these kernels rather than a preference, and each one
// rejects anything else in can_decode_config().
//
// BG2 decoders take Kb in {6, 8, 9, 10} and write Kb * Z bits, so for them the
// gate is membership of that set.
//
// 3GPP gives BG1 Kb = 22 unconditionally and every in-tree caller derives it,
// so this is a guard on a value no current caller can get wrong. It is here
// because the consequence if one ever does is an out-of-bounds write, and
// because the gate was missing from three of the five kernels.

#include <gtest/gtest.h>
#include <cuda.h>

#include <iterator>
#include <cstring>
#include <span>
#include <vector>

#include "cuphy.h"
#include "error_correction/ldpc2_mixed.hpp"

namespace
{

// Algorithm ids, and a (p, Z) each one accepts.
struct band_decoder
{
    int         algo;
    int         num_parity_nodes;
    int         Z;
    // Base graph and the Kb the decoder is built for. Every entry was BG1 /
    // Kb 22 until ALGO 205 (BG2 at Z >= 32) and ALGO 212 (BG2 below Z=32),
    // which take Kb from 38.212's {6, 8, 9, 10}.
    int         bg;
    int         kb;
    bool        writes_soft_outputs;
    // How many of cuphyLDPCDecodeLaunchConfig_t::kernel_args the kernel
    // actually declares. These five span all three widths the struct allows,
    // and the width is what the CUDA driver reads when the graph node is
    // updated, so it is a property worth stating rather than assuming:
    //   103           decode descriptor only (base graph is in immediates)
    //   201/202/203   decode descriptor + base graph descriptor
    //   204           the above + %smid-sliced extension-column scratch
    int         num_kernel_args;
    // A second supported lifting size, or 0 if the kernel serves only one.
    // 103 is a Z=384 point kernel; the rest cover Z in {256..384}.
    int         z_alt;
    // Whether a separate kernel specializes the maximum lifting size.
    // In get_launch_config(), 202 and 203 select on
    // (A20N_Z_MAX == Z) and have two variants; 201 and 204 compile one
    // Z-generic kernel and select on nothing.
    bool        has_z_pinned_variant;
    // Whether the kernel still restricts itself to liftings that are multiples
    // of 32. Only 103 does, and only as a side effect of being a Z=384 point
    // kernel: 201..204 all select a remainder-aware output writer when
    // Z % 32 != 0. 201's set-6 exclusion (a=13 -> Z=52/104/208) is gone with
    // it -- row 1's V22 moved off the descriptor-free fast path, which is
    // exactly what admits those three.
    bool        z_mult32_only;
    const char* name;
};

// 103 and 201 have no soft-LLR writer AND repurpose llr_output[]'s scalar
// fields as a pair-CTA index; 202/203/204 implement soft outputs normally.
constexpr band_decoder kBandDecoders[] = {
    {103,  4, 384, 1, 22, false, 1,   0, false, true,  "bg1_z384_p4_x2"},
    {201,  8, 384, 1, 22, false, 2, 256, false, false, "bg1_z32up_bp_allreg_x2"},
    {202, 18, 384, 1, 22, true,  2, 256, true,  false, "bg1_z32up_cms_shtail_x2"},
    {203, 28, 384, 1, 22, true,  2, 256, true,  false, "bg1_z32up_bp_shwin_x2"},
    {204, 40, 384, 1, 22, true,  3, 256, false, false, "bg1_z32up_bp_gmext_x2"},
    {205, 26, 384, 2, 10, true,  2, 256, true,  false, "bg2_z32up_bp_allreg_x2"},
    {211,  8,  30, 1, 22, false, 2,  16, false, false, "bg1_zlt32_x2"},
    {212, 28,  30, 2, 10, false, 2,  16, false, false, "bg2_zlt32_x2"},
};

// Expected automatic picks for one (BG, Z, p): latency with 1 codeword,
// throughput with 2048.
struct dispatch_case
{
    int bg;
    int Z;
    int p;
    int latency_algo;
    int throughput_algo;
};

// The 38.212 lifting sizes below 32 (Table 5.3.2-1), which is exactly the set
// ALGO 212 must accept and the set the small base graph descriptors cover.
constexpr int kLiftingsBelow32[] = {2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12,
                                    13, 14, 15, 16, 18, 20, 22, 24, 26, 28, 30};

// ALGO 212's launch geometry, restated here from the public side: a CTA is
// floor(32/Z) codeword pairs, one shared APP plane each, and only the lanes
// that own a codeword are launched.
int zlt32_pairs(int Z)   { return 32 / Z; }
int zlt32_threads(int Z) { return zlt32_pairs(Z) * Z; }
// One APP plane per codeword pair, sized by the column count of the base
// graph: BG1 carries 22 systematic columns, BG2 carries 10.
unsigned zlt32_shmem(int bg, int num_parity_nodes, int Z)
{
    const int      cols  = num_parity_nodes + ((1 == bg) ? 22 : 10);
    const unsigned plane = static_cast<unsigned>(cols * Z * 4);
    return static_cast<unsigned>(zlt32_pairs(Z)) * ((plane + 15u) & ~15u);
}

bool is_lifting_below_32(int Z)
{
    for(int z : kLiftingsBelow32)
    {
        if(z == Z)
        {
            return true;
        }
    }
    return false;
}

class LdpcBandDecoderGates : public ::testing::Test
{
protected:
    void SetUp() override
    {
        ASSERT_EQ(CUPHY_STATUS_SUCCESS, cuphyCreateContext(&ctx_, 0));
        ASSERT_EQ(CUPHY_STATUS_SUCCESS, cuphyCreateLDPCDecoder(ctx_, &dec_, 0));
        CUdevice device{};
        ASSERT_EQ(CUDA_SUCCESS, cuCtxGetDevice(&device));
        ASSERT_EQ(CUDA_SUCCESS, cuDeviceGetAttribute(&cc_major_, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device));
        ASSERT_EQ(CUDA_SUCCESS, cuDeviceGetAttribute(&cc_minor_, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device));
    }

    void TearDown() override
    {
        if(dec_) cuphyDestroyLDPCDecoder(dec_);
        if(ctx_) cuphyDestroyContext(ctx_);
    }

    // Ask for a launch descriptor from one specific band decoder. A refusal
    // surfaces as CUPHY_STATUS_UNSUPPORTED_CONFIG via can_decode_config().
    cuphyStatus_t launch_status(const band_decoder& d, int Kb, uint32_t flags = 0) const
    {
        cuphyLDPCDecodeLaunchConfig_t launchConfig{};
        cuphyLDPCDecodeConfigDesc_t&  config = launchConfig.decode_desc.config;
        config.llr_type         = CUPHY_R_16F;
        config.num_parity_nodes = static_cast<int16_t>(d.num_parity_nodes);
        config.Z                = static_cast<int16_t>(d.Z);
        config.max_iterations   = 10;
        config.Kb               = static_cast<int16_t>(Kb);
        config.BG               = static_cast<int16_t>(d.bg);
        config.algo             = static_cast<int16_t>(d.algo);
        config.flags            = flags;
        launchConfig.decode_desc.num_tbs = 0;
        return cuphyErrorCorrectionLDPCDecodeGetLaunchDescriptor(dec_, &launchConfig);
    }

    // A launch config for one band decoder carrying a multi-TB workload, so
    // the codeword-pair index actually has something to index. cw_per_tb may
    // hold odd counts: a transport block with an odd number of codewords
    // produces a non-full "interior" pair, which is the partial-token case.
    cuphyLDPCDecodeLaunchConfig_t make_launch_config(const band_decoder&     d,
                                                     const std::vector<int>& cw_per_tb,
                                                     int                     Z = 0) const
    {
        cuphyLDPCDecodeLaunchConfig_t launchConfig{};
        cuphyLDPCDecodeConfigDesc_t&  config = launchConfig.decode_desc.config;
        config.llr_type         = CUPHY_R_16F;
        config.num_parity_nodes = static_cast<int16_t>(d.num_parity_nodes);
        config.Z                = static_cast<int16_t>(Z ? Z : d.Z);
        config.max_iterations   = 10;
        config.Kb               = static_cast<int16_t>(d.kb);
        config.BG               = static_cast<int16_t>(d.bg);
        config.algo             = static_cast<int16_t>(d.algo);
        // llr_input[] is a fixed-size table in the descriptor. Fail the test
        // rather than scribble past it if a workload above ever outgrows it.
        if(cw_per_tb.size() > static_cast<size_t>(CUPHY_LDPC_DECODE_DESC_MAX_TB))
        {
            ADD_FAILURE() << "workload has " << cw_per_tb.size() << " transport blocks, "
                          << "but the descriptor holds at most "
                          << CUPHY_LDPC_DECODE_DESC_MAX_TB;
            return launchConfig;
        }
        launchConfig.decode_desc.num_tbs = static_cast<int32_t>(cw_per_tb.size());
        for(size_t i = 0; i < cw_per_tb.size(); ++i)
        {
            launchConfig.decode_desc.llr_input[i].num_codewords = cw_per_tb[i];
        }
        return launchConfig;
    }

    bool is_compute_capability(int major, int minor) const
    {
        return cc_major_ == major && cc_minor_ == minor;
    }

    // Automatic selection picks the expected algorithm, and the same kernel
    // as asking for that algorithm explicitly.
    void expect_dispatch(std::span<const dispatch_case> cases) const
    {
        for(const auto& c : cases)
        {
            for(uint32_t flags : {0u, static_cast<uint32_t>(CUPHY_LDPC_DECODE_CHOOSE_THROUGHPUT)})
            {
                SCOPED_TRACE(::testing::Message() << "BG=" << c.bg << " Z=" << c.Z << " p=" << c.p << " flags=" << flags);
                band_decoder d{};
                d.bg = c.bg;
                d.kb = (c.bg == 1) ? 22 : 10;
                d.Z = c.Z;
                d.num_parity_nodes = c.p;
                const int num_codewords = flags ? 2048 : 1;
                auto automatic = make_launch_config(d, {num_codewords});
                automatic.decode_desc.config.flags = flags;
                d.algo = flags ? c.throughput_algo : c.latency_algo;
                auto expected = make_launch_config(d, {num_codewords});
                expected.decode_desc.config.flags = flags;
                ASSERT_EQ(CUPHY_STATUS_SUCCESS, cuphyErrorCorrectionLDPCDecodeGetLaunchDescriptor(dec_, &automatic));
                ASSERT_EQ(CUPHY_STATUS_SUCCESS, cuphyErrorCorrectionLDPCDecodeGetLaunchDescriptor(dec_, &expected));
                EXPECT_EQ(d.algo, automatic.decode_desc.config.algo);
                EXPECT_EQ(expected.kernel_node_params_driver.func, automatic.kernel_node_params_driver.func);
                EXPECT_EQ(expected.kernel_node_params_driver.gridDimX, automatic.kernel_node_params_driver.gridDimX);
                EXPECT_EQ(expected.kernel_node_params_driver.blockDimX, automatic.kernel_node_params_driver.blockDimX);
                EXPECT_EQ(expected.kernel_node_params_driver.sharedMemBytes, automatic.kernel_node_params_driver.sharedMemBytes);
            }
        }
    }

    int cc_major_ = 0;
    int cc_minor_ = 0;
    cuphyContext_t     ctx_ = nullptr;
    cuphyLDPCDecoder_t dec_ = nullptr;
};

TEST_F(LdpcBandDecoderGates, Sm120AndSm121AutomaticSelectionUsesGb203Regions)
{
    if(!is_compute_capability(12, 0) && !is_compute_capability(12, 1))
    {
        GTEST_SKIP() << "SM120/SM121 chooser policy";
    }

    constexpr dispatch_case kEdges[] = {
        {1, 384,  4, 103, 103},
        {1, 384,  8, 201, 201}, {1, 256,  8, 201, 201},
        {1, 384, 18, 202, 202}, {1, 256, 18, 202, 202},
        {1, 384, 28, 203, 203}, {1, 256, 28, 203, 203},
        {1, 384, 40, 204, 204}, {1, 256, 40, 204, 204},
        {2, 384, 26, 205, 205}, {2, 256, 26, 205, 205},
        {1,  30,  8, 211, 211}, {1,  16,  8, 211, 211},
        {2,  30, 28, 212, 212}, {2,  16, 28, 212, 212},
        {1,  32, 26,  55,  55}, {1,  32, 27,  55, 203},
        {1,  32, 34,  55, 203}, {1,  32, 35,  55, 204},
        {1,  36, 29,  55, 203}, {1,  36, 30,  55, 203},
        {1,  96, 14, 202, 202}, {1,  96, 15, 202,  55},
        {1,  96, 17, 202,  55}, {1,  96, 18, 202,  55},
        {1,  96, 24,  55,  55}, {1,  96, 25,  55, 203},
        {1, 104, 18, 202, 202}, {1, 104, 19, 202, 202}, {1, 104, 20, 202, 202},
        {1, 128, 46,  35, 204},
        {1, 144, 27,  55, 203}, {1, 144, 28, 203, 203},
        {1, 144, 31, 203, 203}, {1, 144, 32,  55, 203},
        {1, 144, 35,  55, 204}, {1, 144, 36, 204, 204},
        {1, 160, 32, 203, 203}, {1, 160, 33,  55, 203}, {1, 160, 34,  55, 203},
        {1, 176, 31, 203, 203}, {1, 176, 32,  55, 203},
        {1, 176, 33,  55, 203}, {1, 176, 34, 203, 203},
        {1, 192, 27,  55,  55}, {1, 192, 28, 203,  55}, {1, 192, 32, 203, 203},
        {1, 224, 28, 203, 203}, {1, 224, 29, 203, 203},
        {1, 240, 26, 203, 203}, {1, 240, 27, 203, 203},
        {1, 256, 25, 203, 203}, {1, 256, 26, 203, 203},
        {2,   2,  4, 212, 212}, {2,   2,  5,  33, 212},
        {2,   2,  6,  33, 212}, {2,   2,  7, 212, 212},
        {2,  32, 21, 205, 205}, {2,  32, 22,  55, 205},
        {2,  32, 29,  55, 205}, {2,  32, 30, 205, 205},
        {2,  44, 28,  55, 205}, {2,  44, 29, 205, 205},
        {2, 104,  4,  55, 205}, {2, 104,  5, 205, 205},
        {2, 176, 26, 205, 205}, {2, 176, 27, 205, 205}, {2, 176, 28, 205, 205},
        {2, 256, 29, 205, 205}, {2, 256, 30, 205, 205}, {2, 288, 22, 205, 205}
    };
    expect_dispatch(kEdges);
}

TEST_F(LdpcBandDecoderGates, AcceptTheirOwnBandAtTheirOwnKb)
{
    for(const auto& d : kBandDecoders)
    {
        SCOPED_TRACE(d.name);
        EXPECT_EQ(CUPHY_STATUS_SUCCESS, launch_status(d, d.kb));
    }
}

// The gate that matters: <22> would write 22 * Z bits into a buffer the
// caller sized for Kb * Z.
TEST_F(LdpcBandDecoderGates, RejectAKbTheDecoderIsNotBuiltFor)
{
    for(const auto& d : kBandDecoders)
    {
        SCOPED_TRACE(d.name);
        EXPECT_NE(CUPHY_STATUS_SUCCESS, launch_status(d, 0));
        if(1 == d.bg)
        {
            EXPECT_NE(CUPHY_STATUS_SUCCESS, launch_status(d, 10));
            EXPECT_NE(CUPHY_STATUS_SUCCESS, launch_status(d, 6));
        }
        else
        {
            // BG2 admits Kb in {6, 8, 9, 10}; 22 is BG1's and would make the
            // writer emit more than twice the bits the caller allocated.
            EXPECT_NE(CUPHY_STATUS_SUCCESS, launch_status(d, 22));
            EXPECT_NE(CUPHY_STATUS_SUCCESS, launch_status(d, 7));
        }
    }
}

// A hard-output-only decoder must refuse a soft-output request rather than
// silently dropping it. For 103/201 it would also corrupt the descriptor:
// prepare_ldpc_tb_pair_index() overwrites llr_output[].stride_elements and
// .num_codewords, which are exactly the fields the soft-output writer
// addresses through.
TEST_F(LdpcBandDecoderGates, RefuseSoftOutputsUnlessImplemented)
{
    for(const auto& d : kBandDecoders)
    {
        SCOPED_TRACE(d.name);
        const cuphyStatus_t s =
            launch_status(d, d.kb, CUPHY_LDPC_DECODE_WRITE_SOFT_OUTPUTS);
        if(d.writes_soft_outputs)
        {
            EXPECT_EQ(CUPHY_STATUS_SUCCESS, s);
        }
        else
        {
            EXPECT_NE(CUPHY_STATUS_SUCCESS, s);
        }
    }
}

// get_launch_config() writes into the CALLER's descriptor, where decode_tb()
// works on a private copy. For 103 and 201 that write is
// prepare_ldpc_tb_pair_index(), which rewrites llr_output[]'s two scalar
// fields in all 32 slots into a codeword-pair index.
//
// That is safe only if the write is a pure function of the input fields, so
// that asking twice cannot drift. It is, by inspection --- the function reads
// only num_tbs and llr_input[].num_codewords and writes only llr_output[] ---
// but "by inspection" is what this whole descriptor hazard already survived
// once, so it is pinned here instead.
//
// The production caller (PuschRx::setupCmnPhase2()) additionally re-assigns
// decode_desc from its own decode_desc_set entry before every call, so even a
// non-idempotent write could not accumulate there. This test is the guarantee
// that does not depend on that caller staying written the way it is.
TEST_F(LdpcBandDecoderGates, LaunchConfigIsIdempotent)
{
    // Mixed even and odd codeword counts: the odd ones are what produce
    // partial codeword pairs.
    const std::vector<int> kWorkload = {8, 1, 7, 2, 13};

    for(const auto& d : kBandDecoders)
    {
        SCOPED_TRACE(d.name);
        cuphyLDPCDecodeLaunchConfig_t lc = make_launch_config(d, kWorkload);

        ASSERT_EQ(CUPHY_STATUS_SUCCESS,
                  cuphyErrorCorrectionLDPCDecodeGetLaunchDescriptor(dec_, &lc));
        const cuphyLDPCDecodeDesc_t after_first = lc.decode_desc;

        ASSERT_EQ(CUPHY_STATUS_SUCCESS,
                  cuphyErrorCorrectionLDPCDecodeGetLaunchDescriptor(dec_, &lc));
        EXPECT_EQ(0, std::memcmp(&after_first, &lc.decode_desc, sizeof(after_first)))
            << "get_launch_config() is not idempotent on the caller's descriptor";

        // The grid must be the codeword-pair count, and it must be derived
        // from llr_input[] --- not from the llr_output[] fields the pair index
        // just overwrote. Those two agree only if nothing reads back its own
        // scratch: 8+1+7+2+13 codewords is 4+1+4+1+7 = 17 pairs.
        EXPECT_EQ(17u, lc.kernel_node_params_driver.gridDimX);
        EXPECT_EQ(static_cast<unsigned>(d.Z), lc.kernel_node_params_driver.blockDimX);
    }
}

// Same call on a single transport block holding a single codeword: the
// one-CTA, one-lone-codeword corner, where the pair index degenerates to a
// single partial pair.
TEST_F(LdpcBandDecoderGates, LaunchConfigForOneLoneCodeword)
{
    for(const auto& d : kBandDecoders)
    {
        SCOPED_TRACE(d.name);
        cuphyLDPCDecodeLaunchConfig_t lc = make_launch_config(d, {1});
        ASSERT_EQ(CUPHY_STATUS_SUCCESS,
                  cuphyErrorCorrectionLDPCDecodeGetLaunchDescriptor(dec_, &lc));
        EXPECT_EQ(1u, lc.kernel_node_params_driver.gridDimX);
    }
}

// Every band decoder must leave a usable kernel and a shared memory request
// the device can actually satisfy. A launch descriptor that names no function
// fails only at launch, which until '--graph' existed was nowhere in-tree.
TEST_F(LdpcBandDecoderGates, LaunchConfigNamesAKernelAndFitsSharedMemory)
{
    int optin_shmem = 0;
    ASSERT_EQ(cudaSuccess,
              cudaDeviceGetAttribute(&optin_shmem,
                                     cudaDevAttrMaxSharedMemoryPerBlockOptin,
                                     0));
    for(const auto& d : kBandDecoders)
    {
        SCOPED_TRACE(d.name);
        cuphyLDPCDecodeLaunchConfig_t lc = make_launch_config(d, {8});
        ASSERT_EQ(CUPHY_STATUS_SUCCESS,
                  cuphyErrorCorrectionLDPCDecodeGetLaunchDescriptor(dec_, &lc));
        EXPECT_NE(nullptr, lc.kernel_node_params_driver.func);
        EXPECT_EQ(lc.kernel_args, lc.kernel_node_params_driver.kernelParams);
        // Slot 0 must point at the launch config's OWN descriptor copy, not at
        // whatever the caller passed: that copy is what outlives the call and
        // what cuGraphExecKernelNodeSetParams reads through.
        EXPECT_EQ(&lc.decode_desc, lc.kernel_args[0]);
        // Every slot the kernel declares must be set, and no more is required.
        for(int i = 1; i < d.num_kernel_args; ++i)
        {
            EXPECT_NE(nullptr, lc.kernel_args[i]) << "kernel_args[" << i << "]";
        }
        EXPECT_GT(lc.kernel_node_params_driver.sharedMemBytes, 0u);
        EXPECT_LE(lc.kernel_node_params_driver.sharedMemBytes,
                  static_cast<unsigned>(optin_shmem));
    }
}

// Every accepted lifting must resolve a base graph descriptor.
//
// get_launch_config() publishes the get_adj_BG_desc() table entry as
// kernel_args[1] WITHOUT a null check (decode_tb() does check), so anything a
// decoder accepts MUST resolve a descriptor.
//
// No band decoder gates arithmetically any more: 201 gates on membership of an
// explicit lifting list and 202, 203 and 204 on the standard's legality rule
// (nr_is_lifting), so for all four a descriptor exists by construction. Pin
// the invariant below and above the supported range too: 416 and 448 are
// multiples of 32 but are not legal lifting sizes.
TEST_F(LdpcBandDecoderGates, EveryAcceptedLiftingHasABaseGraphDescriptor)
{
    int num_accepted = 0;
    for(const auto& d : kBandDecoders)
    {
        SCOPED_TRACE(d.name);
        // Down to 2: ALGO 212 supports lifting sizes below 32, and the small
        // descriptor tables it resolves are a different set of symbols from
        // the ones the z32up decoders use.
        for(int Z = 2; Z <= 448; ++Z)
        {
            cuphyLDPCDecodeLaunchConfig_t lc = make_launch_config(d, {8}, Z);
            if(CUPHY_STATUS_SUCCESS !=
               cuphyErrorCorrectionLDPCDecodeGetLaunchDescriptor(dec_, &lc))
            {
                continue;  // refused: nothing to check
            }
            ++num_accepted;
            // 103 carries its base graph in instruction immediates and takes
            // the descriptor alone, so it has no kernel_args[1] to resolve.
            if(d.num_kernel_args >= 2)
            {
                EXPECT_NE(nullptr, lc.kernel_args[1])
                    << "Z=" << Z << " was accepted but resolved a NULL base graph "
                       "descriptor, which the kernel dereferences";
            }
            if(d.z_mult32_only)
            {
                EXPECT_EQ(0, Z % 32) << "Z=" << Z << " accepted but not a multiple of 32";
            }
            if(d.Z < 32)
            {
                EXPECT_TRUE(is_lifting_below_32(Z))
                    << "Z=" << Z << " accepted but is not a 38.212 lifting below 32";
            }
        }
    }
    // All five z32up band decoders take the same 29 liftings in [32, 384]: 201
    // including set 6 (52/104/208), and 204 including everything below 256 on
    // this, the transport-block, path. 103 is a Z=384 point kernel; 211 and 212
    // each take all 22 liftings below 32. A drop here means a lifting silently
    // stopped being served, which no other test in this file would notice.
    EXPECT_EQ((5 * 29) + 1 + 2 * static_cast<int>(std::size(kLiftingsBelow32)), num_accepted);
}

// Check selection between kernels specialized for a compile-time lifting
// size and kernels that take the lifting size at runtime. ALGO 202 and 203
// select the specialized kernel at A20N_Z_MAX; 201 and 204 take Z at runtime.
// Returning the specialized kernel for a different lifting size would
// satisfy every structural assertion above (the function pointer is non-null,
// the shared memory request is in range, the arguments are all set) and decode
// garbage. Only comparing the selection across two lifting sizes catches it,
// and doing it that way needs no GPU work and no decoded output.
//
// The base graph descriptor is checked the same way: it is a per-Z table, so
// two lifting sizes must not resolve to the same one.
TEST_F(LdpcBandDecoderGates, ZPinnedVariantSelection)
{
    for(const auto& d : kBandDecoders)
    {
        if(0 == d.z_alt)
        {
            continue;  // serves a single lifting size; nothing to select between
        }
        SCOPED_TRACE(d.name);

        cuphyLDPCDecodeLaunchConfig_t hi = make_launch_config(d, {8}, d.Z);
        cuphyLDPCDecodeLaunchConfig_t lo = make_launch_config(d, {8}, d.z_alt);
        ASSERT_EQ(CUPHY_STATUS_SUCCESS,
                  cuphyErrorCorrectionLDPCDecodeGetLaunchDescriptor(dec_, &hi));
        ASSERT_EQ(CUPHY_STATUS_SUCCESS,
                  cuphyErrorCorrectionLDPCDecodeGetLaunchDescriptor(dec_, &lo));

        if(d.has_z_pinned_variant)
        {
            EXPECT_NE(hi.kernel_node_params_driver.func, lo.kernel_node_params_driver.func)
                << "Z=" << d.Z << " and Z=" << d.z_alt << " resolved to the SAME kernel, "
                   "but this decoder specializes a kernel for a compile-time lifting size";
        }
        else
        {
            EXPECT_EQ(hi.kernel_node_params_driver.func, lo.kernel_node_params_driver.func)
                << "Z=" << d.Z << " and Z=" << d.z_alt << " resolved to DIFFERENT kernels, "
                   "but this decoder compiles one Z-generic kernel";
        }

        if(d.Z >= 256)
        {
            // Block dimension is the lifting size in the z32up family
            // (blockDim == Z).
            EXPECT_EQ(static_cast<unsigned>(d.Z),     hi.kernel_node_params_driver.blockDimX);
            EXPECT_EQ(static_cast<unsigned>(d.z_alt), lo.kernel_node_params_driver.blockDimX);

            // Shared memory is monotone in Z for these kernels, so the smaller
            // lifting must ask for strictly less. Equality would mean the
            // request is not actually a function of Z.
            EXPECT_LT(lo.kernel_node_params_driver.sharedMemBytes,
                      hi.kernel_node_params_driver.sharedMemBytes);
        }
        else
        {
            // ALGO 212 is the other CTA mapping, and this is where it shows:
            // a CTA is floor(32/Z) codeword PAIRS, so blockDim is pairs*Z --
            // equal to Z only for the liftings above 16 -- and the shared APP
            // is one plane per pair, i.e. roughly 32 lanes' worth at EVERY
            // lifting. Shared memory is therefore not monotone in Z here, and
            // asserting that it were would be asserting the wrong family's
            // invariant.
            EXPECT_EQ(static_cast<unsigned>(zlt32_threads(d.Z)),
                      hi.kernel_node_params_driver.blockDimX);
            EXPECT_EQ(static_cast<unsigned>(zlt32_threads(d.z_alt)),
                      lo.kernel_node_params_driver.blockDimX);
            EXPECT_EQ(zlt32_shmem(d.bg, d.num_parity_nodes, d.Z),
                      hi.kernel_node_params_driver.sharedMemBytes);
            EXPECT_EQ(zlt32_shmem(d.bg, d.num_parity_nodes, d.z_alt),
                      lo.kernel_node_params_driver.sharedMemBytes);
        }

        // Per-Z base graph table: two liftings must not share one.
        if(d.num_kernel_args >= 2)
        {
            EXPECT_NE(hi.kernel_args[1], lo.kernel_args[1])
                << "both liftings resolved to the same base graph descriptor";
        }
    }
}

// kBandDecoders carries ONE representative configuration per decoder -- the
// other tests iterate it and count on that -- so p=45/46 get their own case
// rather than extra rows.
//
// They are worth their own case because they take a different extension
// capture path: the fixed 66-word shared block holds exactly 66 columns
// (p=44), so at p>=45 extension columns 66/67 are loaded directly
// from global memory instead. p=40 never reaches that code.
TEST_F(LdpcBandDecoderGates, DeepExtensionBandAcceptedAtEveryLifting)
{
    const band_decoder& gmext = kBandDecoders[4];
    ASSERT_EQ(204, gmext.algo) << "kBandDecoders[4] is expected to be algo 204";

    for(int p : {45, 46})
    {
        for(int Z : {256, 288, 320, 352, 384})
        {
            SCOPED_TRACE("p=" + std::to_string(p) + " Z=" + std::to_string(Z));
            band_decoder d = gmext;
            d.num_parity_nodes = p;
            d.Z                = Z;

            cuphyLDPCDecodeLaunchConfig_t lc = make_launch_config(d, {2});
            ASSERT_EQ(CUPHY_STATUS_SUCCESS,
                      cuphyErrorCorrectionLDPCDecodeGetLaunchDescriptor(dec_, &lc));

            // Same contract the shared cases assert: a usable kernel, a shared
            // memory request the device can satisfy, and the third argument
            // slot this decoder alone uses for its extension scratch.
            EXPECT_NE(nullptr, lc.kernel_node_params_driver.func);
            EXPECT_EQ(static_cast<unsigned>(Z), lc.kernel_node_params_driver.blockDimX);
            EXPECT_NE(nullptr, lc.kernel_args[2])
                << "the p=35..46 decoder passes its extension scratch in kernel_args[2]";
        }
    }
}

} // namespace

// ALGO 205 compiles one kernel per parity band (p = 4..21, 22..29, 30..42),
// each in a Z = 384 and a runtime-Z form. A p routed to the wrong band would
// run a schedule compiled for other rows, so each band must resolve to its own
// kernel. Runtime-Z is checked at Z = 104, where no variant with fewer
// registers is selected.
TEST_F(LdpcBandDecoderGates, Bg2ParityBandsSelectDistinctKernels)
{
    const band_decoder& a205 = kBandDecoders[5];
    ASSERT_EQ(205, a205.algo) << "kBandDecoders[5] is expected to be algo 205";

    std::vector<const void*> kernels;
    for(int Z : {384, 104})
    {
        for(int p : {4, 21, 22, 29, 30, 42})
        {
            SCOPED_TRACE(testing::Message() << "Z=" << Z << " p=" << p);
            band_decoder d = a205;
            d.num_parity_nodes = p;
            cuphyLDPCDecodeLaunchConfig_t lc = make_launch_config(d, {8}, Z);
            ASSERT_EQ(CUPHY_STATUS_SUCCESS,
                      cuphyErrorCorrectionLDPCDecodeGetLaunchDescriptor(dec_, &lc));
            kernels.push_back(reinterpret_cast<const void*>(lc.kernel_node_params_driver.func));
        }
    }
    // Per lifting: both ends of a band share a kernel, adjacent bands do not.
    for(size_t z = 0; z < 2; ++z)
    {
        const auto* k = &kernels[6 * z];
        EXPECT_EQ(k[0], k[1]);
        EXPECT_EQ(k[2], k[3]);
        EXPECT_EQ(k[4], k[5]);
        EXPECT_NE(k[1], k[2]);
        EXPECT_NE(k[3], k[4]);
        EXPECT_NE(k[0], k[4]);
    }
    // The Z = 384 kernels are not the runtime-Z ones.
    for(size_t i = 0; i < 6; ++i)
    {
        EXPECT_NE(kernels[i], kernels[6 + i]);
    }
}

TEST_F(LdpcBandDecoderGates, HomogeneousLaunchUsesCommonConfig)
{
    for(const auto& band : kBandDecoders)
    {
        SCOPED_TRACE(band.name);
        auto launch = make_launch_config(band, {1, 3});
        ASSERT_EQ(CUPHY_STATUS_SUCCESS,
                  cuphyErrorCorrectionLDPCDecodeGetLaunchDescriptor(dec_, &launch));
        const auto original = launch.kernel_node_params_driver;
        // Per-TB geometry is consumed only by the explicit mixed helpers.
        launch.decode_desc.tb_config[0] = {.num_parity_nodes = 0, .Z = 0};
        launch.decode_desc.tb_config[1] = {.num_parity_nodes = 4, .Z = 33};
        ASSERT_EQ(CUPHY_STATUS_SUCCESS,
                  cuphyErrorCorrectionLDPCDecodeGetLaunchDescriptor(dec_, &launch));
        EXPECT_EQ(original.func, launch.kernel_node_params_driver.func);
        EXPECT_EQ(original.gridDimX, launch.kernel_node_params_driver.gridDimX);
        EXPECT_EQ(original.blockDimX, launch.kernel_node_params_driver.blockDimX);
        EXPECT_EQ(original.sharedMemBytes, launch.kernel_node_params_driver.sharedMemBytes);
    }
}

TEST_F(LdpcBandDecoderGates, MixedParityLaunchValidatesEveryTransportBlock)
{
    auto mixed = make_launch_config(kBandDecoders[1], {1, 3, 2}, 128);
    mixed.decode_desc.tb_config[0].num_parity_nodes = 4;
    mixed.decode_desc.tb_config[1].num_parity_nodes = 8;
    mixed.decode_desc.tb_config[2].num_parity_nodes = 11;
    for(int tb = 0; tb < 3; ++tb)
    {
        mixed.decode_desc.tb_config[tb].Z = 128;
        mixed.decode_desc.llr_input[tb].addr = reinterpret_cast<void*>(uintptr_t{4096});
        mixed.decode_desc.tb_output[tb].addr = reinterpret_cast<uint32_t*>(uintptr_t{8192});
        mixed.decode_desc.llr_input[tb].stride_elements = (22 + mixed.decode_desc.tb_config[tb].num_parity_nodes) * 128;
        mixed.decode_desc.tb_output[tb].num_codewords = mixed.decode_desc.llr_input[tb].num_codewords;
        mixed.decode_desc.tb_output[tb].stride_words = 22 * 128 / 32;
    }
    ASSERT_EQ(CUPHY_STATUS_SUCCESS, ldpc2::prepare_bg1_mixed_p_launch(dec_, mixed));
    EXPECT_EQ(4u, mixed.kernel_node_params_driver.gridDimX);
    EXPECT_EQ(33u * 128u * 4u, mixed.kernel_node_params_driver.sharedMemBytes);
    EXPECT_EQ(&mixed.decode_desc, mixed.kernel_args[0]);
    EXPECT_NE(nullptr, mixed.kernel_args[1]);
    EXPECT_EQ(nullptr, mixed.kernel_args[2]);
    EXPECT_EQ(4, mixed.decode_desc.tb_config[0].num_parity_nodes);
    EXPECT_EQ(11, mixed.decode_desc.config.num_parity_nodes);
    mixed.decode_desc.tb_config[1].Z = 104;
    EXPECT_EQ(CUPHY_STATUS_UNSUPPORTED_CONFIG, ldpc2::prepare_bg1_mixed_p_launch(dec_, mixed));
    EXPECT_EQ(nullptr, mixed.kernel_node_params_driver.func);
    mixed.decode_desc.tb_config[1].Z = 0;
    EXPECT_EQ(CUPHY_STATUS_UNSUPPORTED_CONFIG, ldpc2::prepare_bg1_mixed_p_launch(dec_, mixed));
    mixed.decode_desc.tb_config[1].Z = 128;
    mixed.decode_desc.tb_config[1].num_parity_nodes = 12;
    EXPECT_EQ(CUPHY_STATUS_UNSUPPORTED_CONFIG, ldpc2::prepare_bg1_mixed_p_launch(dec_, mixed));
    EXPECT_EQ(nullptr, mixed.kernel_node_params_driver.func);
    mixed.decode_desc.tb_config[1].num_parity_nodes = 0;
    EXPECT_EQ(CUPHY_STATUS_UNSUPPORTED_CONFIG, ldpc2::prepare_bg1_mixed_p_launch(dec_, mixed));
    mixed.decode_desc.tb_config[1].num_parity_nodes = 8;
    auto& in = mixed.decode_desc.llr_input[1];
    auto& out = mixed.decode_desc.tb_output[1];
    constexpr int input_elements = 30 * 128;
    for(const int stride : {input_elements - 4, input_elements + 1})
    {
        // Reject an aligned short input and a large enough misaligned input separately.
        in.stride_elements = stride;
        EXPECT_EQ(CUPHY_STATUS_INVALID_ARGUMENT, ldpc2::prepare_bg1_mixed_p_launch(dec_, mixed));
        EXPECT_EQ(nullptr, mixed.kernel_node_params_driver.func);
    }
    in.stride_elements = input_elements;
    out.stride_words = 22 * 128 / 32 - 1;
    EXPECT_EQ(CUPHY_STATUS_INVALID_ARGUMENT, ldpc2::prepare_bg1_mixed_p_launch(dec_, mixed));
    out.stride_words = 22 * 128 / 32;
    out.num_codewords = in.num_codewords + 1;
    EXPECT_EQ(CUPHY_STATUS_INVALID_ARGUMENT, ldpc2::prepare_bg1_mixed_p_launch(dec_, mixed));
    out.num_codewords = in.num_codewords;
    ASSERT_EQ(CUPHY_STATUS_SUCCESS, ldpc2::prepare_bg1_mixed_p_launch(dec_, mixed));
    mixed.decode_desc.llr_input[1].num_codewords = 1 << 20;
    mixed.decode_desc.tb_output[1].num_codewords = 1 << 20;
    EXPECT_EQ(CUPHY_STATUS_INVALID_ARGUMENT, ldpc2::prepare_bg1_mixed_p_launch(dec_, mixed));
}

TEST_F(LdpcBandDecoderGates, MixedParityKernelOptsIntoItsLargestSharedImage)
{
    auto mixed = make_launch_config(kBandDecoders[1], {1}, 384);
    mixed.decode_desc.tb_config[0] = {.num_parity_nodes = 11, .Z = 384};
    auto& in = mixed.decode_desc.llr_input[0];
    auto& out = mixed.decode_desc.tb_output[0];
    in.addr = reinterpret_cast<void*>(uintptr_t{4096});
    in.stride_elements = 33 * 384;
    out.addr = reinterpret_cast<uint32_t*>(uintptr_t{8192});
    out.stride_words = 22 * 384 / 32;
    out.num_codewords = 1;
    ASSERT_EQ(CUPHY_STATUS_SUCCESS, ldpc2::prepare_bg1_mixed_p_launch(dec_, mixed));
    int max_shared = 0;
    ASSERT_EQ(CUDA_SUCCESS, cuFuncGetAttribute(&max_shared, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                              mixed.kernel_node_params_driver.func));
    EXPECT_GE(max_shared, static_cast<int>(mixed.kernel_node_params_driver.sharedMemBytes));
}

TEST_F(LdpcBandDecoderGates, MixedLiftingReservesLargestActualImageAndLimitsDescriptorBank)
{
    ldpc2::mixed_pz_launch_config mixed{};
    mixed.launch = make_launch_config(kBandDecoders[1], {1, 3, 2, 1, 1, 1, 1, 1, 1}, 128);
    const int16_t liftings[] = {32, 384, 104, 128, 384, 64, 96, 192, 224};
    for(int tb = 0; tb < mixed.launch.decode_desc.num_tbs; ++tb)
    {
        const int16_t Z = liftings[tb];
        const int16_t p = Z == 32 ? 11 : 4;
        mixed.launch.decode_desc.tb_config[tb] = {.num_parity_nodes = static_cast<uint16_t>(p),
                                                 .Z = static_cast<uint16_t>(Z)};
        auto& in = mixed.launch.decode_desc.llr_input[tb];
        auto& out = mixed.launch.decode_desc.tb_output[tb];
        in.addr = reinterpret_cast<void*>(uintptr_t{4096});
        in.stride_elements = (22 + p) * Z;
        out.addr = reinterpret_cast<uint32_t*>(uintptr_t{8192});
        out.stride_words = (22 * Z + 31) / 32;
        out.num_codewords = in.num_codewords;
    }
    ASSERT_EQ(CUPHY_STATUS_SUCCESS, ldpc2::prepare_bg1_mixed_pz_launch(dec_, mixed));
    EXPECT_EQ(384u, mixed.launch.kernel_node_params_driver.blockDimX);
    EXPECT_EQ(26u * 384u * 4u, mixed.launch.kernel_node_params_driver.sharedMemBytes);
    EXPECT_EQ(mixed.parameters.bg_index[1], mixed.parameters.bg_index[4]);
    EXPECT_NE(mixed.parameters.bg_index[0], mixed.parameters.bg_index[1]);
    EXPECT_EQ(&mixed.parameters, mixed.launch.kernel_args[1]);
    EXPECT_EQ(nullptr, mixed.launch.kernel_args[2]);
    EXPECT_EQ(32, mixed.launch.decode_desc.tb_config[0].Z);
    EXPECT_EQ(384, mixed.launch.decode_desc.config.Z);
    EXPECT_EQ(11, mixed.launch.decode_desc.config.num_parity_nodes);
    // Replacing the duplicate Z=384 adds a ninth distinct lifting.
    mixed.launch.decode_desc.tb_config[4].Z = 256;
    EXPECT_EQ(CUPHY_STATUS_UNSUPPORTED_CONFIG, ldpc2::prepare_bg1_mixed_pz_launch(dec_, mixed));
    EXPECT_EQ(nullptr, mixed.launch.kernel_node_params_driver.func);
    mixed.launch.decode_desc.tb_config[4].Z = 33;
    EXPECT_EQ(CUPHY_STATUS_UNSUPPORTED_CONFIG, ldpc2::prepare_bg1_mixed_pz_launch(dec_, mixed));
}


TEST_F(LdpcBandDecoderGates, Mixed202PreservesPinnedZAndRejectsInvalidMembers)
{
    ldpc2::mixed_pz_launch_config mixed{};
    mixed.launch = make_launch_config(kBandDecoders[2], {1, 3, 2}, 384);
    auto& d = mixed.launch.decode_desc;
    for(int tb = 0; tb < d.num_tbs; ++tb)
    {
        d.tb_config[tb] = {static_cast<uint16_t>(12 + 4 * tb), 384};
        d.llr_input[tb].addr = reinterpret_cast<void*>(uintptr_t{4096});
        d.llr_input[tb].stride_elements = (22 + d.tb_config[tb].num_parity_nodes) * 384;
        d.tb_output[tb].addr = reinterpret_cast<uint32_t*>(uintptr_t{8192});
        d.tb_output[tb].stride_words = 22 * 384 / 32;
        d.tb_output[tb].num_codewords = d.llr_input[tb].num_codewords;
    }
    ASSERT_EQ(CUPHY_STATUS_SUCCESS, ldpc2::prepare_bg1_algo202_mixed_launch(dec_, mixed, false));
    const auto pinned = mixed.launch.kernel_node_params_driver.func;
    EXPECT_EQ(4u, mixed.launch.kernel_node_params_driver.gridDimX);
    EXPECT_EQ(nullptr, mixed.launch.kernel_args[2]);
    ASSERT_EQ(CUPHY_STATUS_SUCCESS, ldpc2::prepare_bg1_algo202_mixed_launch(dec_, mixed, true));
    EXPECT_NE(pinned, mixed.launch.kernel_node_params_driver.func);
    for(auto& cfg : d.tb_config) cfg.Z = 128;
    ASSERT_EQ(CUPHY_STATUS_SUCCESS, ldpc2::prepare_bg1_algo202_mixed_launch(dec_, mixed, false));
    EXPECT_NE(pinned, mixed.launch.kernel_node_params_driver.func);
    d.tb_config[1].num_parity_nodes = 22;
    EXPECT_EQ(CUPHY_STATUS_UNSUPPORTED_CONFIG, ldpc2::prepare_bg1_algo202_mixed_launch(dec_, mixed, true));
    EXPECT_EQ(nullptr, mixed.launch.kernel_node_params_driver.func);
    d.tb_config[1].num_parity_nodes = 11;
    EXPECT_EQ(CUPHY_STATUS_UNSUPPORTED_CONFIG, ldpc2::prepare_bg1_algo202_mixed_launch(dec_, mixed, true));
    d.tb_config[1].num_parity_nodes = 16;
    d.tb_config[1].Z = 104;
    EXPECT_EQ(CUPHY_STATUS_UNSUPPORTED_CONFIG, ldpc2::prepare_bg1_algo202_mixed_launch(dec_, mixed, false));
    ASSERT_EQ(CUPHY_STATUS_SUCCESS, ldpc2::prepare_bg1_algo202_mixed_launch(dec_, mixed, true));
    d.tb_output[1].stride_words = 1;
    EXPECT_EQ(CUPHY_STATUS_INVALID_ARGUMENT, ldpc2::prepare_bg1_algo202_mixed_launch(dec_, mixed, true));
}

TEST_F(LdpcBandDecoderGates, Mixed203PreservesPinnedZAndRejectsInvalidMembers)
{
    ldpc2::mixed_pz_launch_config mixed{};
    mixed.launch = make_launch_config(kBandDecoders[3], {1, 3, 2}, 384);
    auto& d = mixed.launch.decode_desc;
    for(int tb = 0; tb < d.num_tbs; ++tb)
    {
        d.tb_config[tb] = {static_cast<uint16_t>(22 + 6 * tb), 384};
        d.llr_input[tb].addr = reinterpret_cast<void*>(uintptr_t{4096});
        d.llr_input[tb].stride_elements = (22 + d.tb_config[tb].num_parity_nodes) * 384;
        d.tb_output[tb].addr = reinterpret_cast<uint32_t*>(uintptr_t{8192});
        d.tb_output[tb].stride_words = 22 * 384 / 32;
        d.tb_output[tb].num_codewords = d.llr_input[tb].num_codewords;
    }
    ASSERT_EQ(CUPHY_STATUS_SUCCESS, ldpc2::prepare_bg1_algo203_mixed_launch(dec_, mixed, false));
    const auto pinned = mixed.launch.kernel_node_params_driver.func;
    EXPECT_EQ(4u, mixed.launch.kernel_node_params_driver.gridDimX);
    EXPECT_EQ(nullptr, mixed.launch.kernel_args[2]);
    ASSERT_EQ(CUPHY_STATUS_SUCCESS, ldpc2::prepare_bg1_algo203_mixed_launch(dec_, mixed, true));
    EXPECT_NE(pinned, mixed.launch.kernel_node_params_driver.func);
    for(auto& cfg : d.tb_config) cfg.Z = 128;
    ASSERT_EQ(CUPHY_STATUS_SUCCESS, ldpc2::prepare_bg1_algo203_mixed_launch(dec_, mixed, false));
    EXPECT_NE(pinned, mixed.launch.kernel_node_params_driver.func);
    d.tb_config[1].num_parity_nodes = 35;
    EXPECT_EQ(CUPHY_STATUS_UNSUPPORTED_CONFIG, ldpc2::prepare_bg1_algo203_mixed_launch(dec_, mixed, true));
    EXPECT_EQ(nullptr, mixed.launch.kernel_node_params_driver.func);
    d.tb_config[1].num_parity_nodes = 21;
    EXPECT_EQ(CUPHY_STATUS_UNSUPPORTED_CONFIG, ldpc2::prepare_bg1_algo203_mixed_launch(dec_, mixed, true));
    d.tb_config[1].num_parity_nodes = 28;
    d.tb_config[1].Z = 104;
    EXPECT_EQ(CUPHY_STATUS_UNSUPPORTED_CONFIG, ldpc2::prepare_bg1_algo203_mixed_launch(dec_, mixed, false));
    ASSERT_EQ(CUPHY_STATUS_SUCCESS, ldpc2::prepare_bg1_algo203_mixed_launch(dec_, mixed, true));
    d.tb_output[1].stride_words = 1;
    EXPECT_EQ(CUPHY_STATUS_INVALID_ARGUMENT, ldpc2::prepare_bg1_algo203_mixed_launch(dec_, mixed, true));
}

TEST_F(LdpcBandDecoderGates, Mixed204PreservesScratchOwnership)
{
    ldpc2::mixed_pz_launch_config mixed{};
    mixed.launch = make_launch_config(kBandDecoders[4], {1, 3, 2}, 384);
    auto& d = mixed.launch.decode_desc;
    for(int tb = 0; tb < d.num_tbs; ++tb)
    {
        d.tb_config[tb] = {static_cast<uint16_t>(tb == 0 ? 35 : tb == 1 ? 45 : 46), 384};
        d.llr_input[tb].addr = reinterpret_cast<void*>(uintptr_t{4096});
        d.llr_input[tb].stride_elements = (22 + d.tb_config[tb].num_parity_nodes) * 384;
        d.tb_output[tb].addr = reinterpret_cast<uint32_t*>(uintptr_t{8192});
        d.tb_output[tb].stride_words = 22 * 384 / 32;
        d.tb_output[tb].num_codewords = d.llr_input[tb].num_codewords;
    }
    ASSERT_EQ(CUPHY_STATUS_SUCCESS, ldpc2::prepare_bg1_algo204_mixed_launch(dec_, mixed, false));
    EXPECT_EQ(4u, mixed.launch.kernel_node_params_driver.gridDimX);
    ASSERT_NE(nullptr, mixed.launch.kernel_args[2]);
    EXPECT_NE(nullptr, *static_cast<void**>(mixed.launch.kernel_args[2]));
    int resident = 0;
    const auto& params = mixed.launch.kernel_node_params_driver;
    ASSERT_EQ(CUDA_SUCCESS, cuOccupancyMaxActiveBlocksPerMultiprocessor(&resident, params.func,
                                                                       params.blockDimX, params.sharedMemBytes));
    EXPECT_EQ(1, resident);
    d.tb_config[1].Z = 256;
    ASSERT_EQ(CUPHY_STATUS_SUCCESS, ldpc2::prepare_bg1_algo204_mixed_launch(dec_, mixed, true));
    d.tb_config[1].Z = 240;
    EXPECT_EQ(CUPHY_STATUS_UNSUPPORTED_CONFIG, ldpc2::prepare_bg1_algo204_mixed_launch(dec_, mixed, true));
    EXPECT_EQ(nullptr, mixed.launch.kernel_node_params_driver.func);
    for(auto& cfg : d.tb_config) cfg.Z = 128;
    ASSERT_EQ(CUPHY_STATUS_SUCCESS, ldpc2::prepare_bg1_algo204_mixed_launch(dec_, mixed, true));
    d.tb_config[1].num_parity_nodes = 34;
    EXPECT_EQ(CUPHY_STATUS_UNSUPPORTED_CONFIG, ldpc2::prepare_bg1_algo204_mixed_launch(dec_, mixed, true));
}

TEST_F(LdpcBandDecoderGates, Mixed205KeepsParityBandsAndCommonKb)
{
    const band_decoder algo205{205, 4, 384, 2, 10, true, 2, 224, true, false, "bg2_z32up_bp_allreg_x2"};
    for(const auto band : {std::pair{4, 21}, std::pair{22, 29}, std::pair{30, 42}})
    {
        ldpc2::mixed_bg2_launch_config mixed{};
        mixed.launch = make_launch_config(algo205, {1, 3}, 384);
        auto& d = mixed.launch.decode_desc;
        for(int tb = 0; tb < d.num_tbs; ++tb)
        {
            d.tb_config[tb] = {static_cast<uint16_t>(tb ? band.second : band.first), 384};
            d.llr_input[tb].addr = reinterpret_cast<void*>(uintptr_t{4096});
            d.llr_input[tb].stride_elements = (10 + d.tb_config[tb].num_parity_nodes) * 384;
            d.tb_output[tb].addr = reinterpret_cast<uint32_t*>(uintptr_t{8192});
            d.tb_output[tb].stride_words = 10 * 384 / 32;
            d.tb_output[tb].num_codewords = d.llr_input[tb].num_codewords;
        }
        for(int kb : {6, 8, 9, 10})
        {
            d.config.Kb = kb;
            ASSERT_EQ(CUPHY_STATUS_SUCCESS, ldpc2::prepare_bg2_algo205_mixed_launch(dec_, mixed, false));
            ASSERT_EQ(CUPHY_STATUS_SUCCESS, ldpc2::prepare_bg2_algo205_mixed_launch(dec_, mixed, true));
        }
        d.tb_config[1].num_parity_nodes = band.second == 42 ? 29 : band.second + 1;
        EXPECT_EQ(CUPHY_STATUS_UNSUPPORTED_CONFIG, ldpc2::prepare_bg2_algo205_mixed_launch(dec_, mixed, true));
        EXPECT_EQ(nullptr, mixed.launch.kernel_node_params_driver.func);
    }
}

TEST_F(LdpcBandDecoderGates, Mixed211RetainsPerTbPacking)
{
    for(const auto band : {std::pair{4, 13}})
    {
        ldpc2::mixed_pz_launch_config mixed{};
        mixed.launch = make_launch_config(kBandDecoders[6], {33, 7, 5, 3}, 30);
        auto& d = mixed.launch.decode_desc;
        const int zs[] = {2, 3, 16, 30};
        for(int tb = 0; tb < d.num_tbs; ++tb)
        {
            d.tb_config[tb] = {static_cast<uint16_t>(tb & 1 ? band.second : band.first), static_cast<uint16_t>(zs[tb])};
            d.llr_input[tb].addr = reinterpret_cast<void*>(uintptr_t{4096});
            d.llr_input[tb].stride_elements = 4096;
            d.tb_output[tb].addr = reinterpret_cast<uint32_t*>(uintptr_t{8192});
            d.tb_output[tb].stride_words = 32;
            d.tb_output[tb].num_codewords = d.llr_input[tb].num_codewords;
        }
        ASSERT_EQ(CUPHY_STATUS_SUCCESS, ldpc2::prepare_bg1_algo211_mixed_launch(dec_, mixed, true));
        EXPECT_EQ(7u, mixed.launch.kernel_node_params_driver.gridDimX);
        EXPECT_EQ(32u, mixed.launch.kernel_node_params_driver.blockDimX);
        EXPECT_EQ(0, d.llr_output[0].stride_elements);
        EXPECT_EQ(2, d.llr_output[1].stride_elements);
        EXPECT_EQ(3, d.llr_output[2].stride_elements);
        EXPECT_EQ(5, d.llr_output[3].stride_elements);
        EXPECT_EQ(CUPHY_STATUS_UNSUPPORTED_CONFIG, ldpc2::prepare_bg1_algo211_mixed_launch(dec_, mixed, false));
        d.tb_config[1].Z = 17;
        EXPECT_EQ(CUPHY_STATUS_UNSUPPORTED_CONFIG, ldpc2::prepare_bg1_algo211_mixed_launch(dec_, mixed, true));
        d.tb_config[1].Z = 3;
        d.tb_config[1].num_parity_nodes = band.second + 1;
        EXPECT_EQ(CUPHY_STATUS_UNSUPPORTED_CONFIG, ldpc2::prepare_bg1_algo211_mixed_launch(dec_, mixed, true));
        EXPECT_EQ(nullptr, mixed.launch.kernel_node_params_driver.func);
    }
}

TEST_F(LdpcBandDecoderGates, Mixed212RetainsPerTbPacking)
{
    for(const auto band : {std::pair{4, 12}, std::pair{13, 22}, std::pair{23, 32}, std::pair{33, 42}})
    {
        ldpc2::mixed_bg2_launch_config mixed{};
        mixed.launch = make_launch_config(kBandDecoders[7], {33, 7, 5, 3}, 30);
        auto& d = mixed.launch.decode_desc;
        const int zs[] = {2, 3, 16, 30};
        for(int tb = 0; tb < d.num_tbs; ++tb)
        {
            d.tb_config[tb] = {static_cast<uint16_t>(tb & 1 ? band.second : band.first), static_cast<uint16_t>(zs[tb])};
            d.llr_input[tb].addr = reinterpret_cast<void*>(uintptr_t{4096});
            d.llr_input[tb].stride_elements = 4096;
            d.tb_output[tb].addr = reinterpret_cast<uint32_t*>(uintptr_t{8192});
            d.tb_output[tb].stride_words = 32;
            d.tb_output[tb].num_codewords = d.llr_input[tb].num_codewords;
        }
        ASSERT_EQ(CUPHY_STATUS_SUCCESS, ldpc2::prepare_bg2_algo212_mixed_launch(dec_, mixed, true));
        EXPECT_EQ(7u, mixed.launch.kernel_node_params_driver.gridDimX);
        EXPECT_EQ(32u, mixed.launch.kernel_node_params_driver.blockDimX);
        EXPECT_EQ(0, d.llr_output[0].stride_elements);
        EXPECT_EQ(2, d.llr_output[1].stride_elements);
        EXPECT_EQ(3, d.llr_output[2].stride_elements);
        EXPECT_EQ(5, d.llr_output[3].stride_elements);
        EXPECT_EQ(CUPHY_STATUS_UNSUPPORTED_CONFIG, ldpc2::prepare_bg2_algo212_mixed_launch(dec_, mixed, false));
        d.tb_config[1].Z = 17;
        EXPECT_EQ(CUPHY_STATUS_UNSUPPORTED_CONFIG, ldpc2::prepare_bg2_algo212_mixed_launch(dec_, mixed, true));
        d.tb_config[1].Z = 3;
        d.tb_config[1].num_parity_nodes = band.second + 1;
        EXPECT_EQ(CUPHY_STATUS_UNSUPPORTED_CONFIG, ldpc2::prepare_bg2_algo212_mixed_launch(dec_, mixed, true));
        EXPECT_EQ(nullptr, mixed.launch.kernel_node_params_driver.func);
    }
}

TEST_F(LdpcBandDecoderGates, AutomaticSelectionPreservesAccessoryContracts)
{
    if(!is_compute_capability(9, 0) && !is_compute_capability(10, 0) &&
       !is_compute_capability(12, 0) && !is_compute_capability(12, 1))
    {
        GTEST_SKIP() << "SM90/SM100/SM120/SM121 chooser policy";
    }

    for(const auto& d : kBandDecoders)
    {
        const uint32_t flags[] = {CUPHY_LDPC_DECODE_EARLY_TERM,
                                  CUPHY_LDPC_DECODE_WRITE_SOFT_OUTPUTS,
                                  CUPHY_LDPC_DECODE_WRITE_ITER_COUNT,
                                  CUPHY_LDPC_DECODE_ET_LATENCY_DEBUG,
                                  CUPHY_LDPC_DECODE_FORCE_ET_KERNEL,
                                  CUPHY_LDPC_DECODE_DUMP_INTERM,
                                  0x80000000u};
        for(uint32_t flag : flags)
        {
            SCOPED_TRACE(d.name);
            SCOPED_TRACE(flag);
            auto lc = make_launch_config(d, {7});
            lc.decode_desc.config.algo = 0;
            lc.decode_desc.config.flags = flag;
            const auto status = cuphyErrorCorrectionLDPCDecodeGetLaunchDescriptor(dec_, &lc);
            // Builds without CLMAD reject early termination before selection.
            const auto expected = (!CUPHY_CLMAD_BUILD_ENABLED && flag == CUPHY_LDPC_DECODE_EARLY_TERM) ?
                CUPHY_STATUS_UNSUPPORTED_CONFIG : CUPHY_STATUS_SUCCESS;
            ASSERT_EQ(expected, status);
            if(status != CUPHY_STATUS_SUCCESS)
            {
                EXPECT_EQ(0, lc.decode_desc.config.algo);
                continue;
            }
            EXPECT_GT(lc.decode_desc.config.algo, 0);
            EXPECT_LT(lc.decode_desc.config.algo, 100);
            EXPECT_NE(nullptr, lc.kernel_node_params_driver.func);
        }
    }
}

TEST_F(LdpcBandDecoderGates, AutomaticSelectionPreservesTypeAndKbFallbacks)
{
    if(!is_compute_capability(9, 0) && !is_compute_capability(10, 0) &&
       !is_compute_capability(12, 0) && !is_compute_capability(12, 1))
    {
        GTEST_SKIP() << "SM90/SM100/SM120/SM121 chooser policy";
    }

    for(const auto& d : kBandDecoders)
    {
        for(auto type : {CUPHY_R_32F, CUPHY_R_8F_E4M3, CUPHY_R_8F_E5M2})
        {
            SCOPED_TRACE(d.name);
            auto lc = make_launch_config(d, {7});
            lc.decode_desc.config.algo = 0;
            lc.decode_desc.config.llr_type = type;
            ASSERT_EQ(CUPHY_STATUS_SUCCESS,
                      cuphyErrorCorrectionLDPCDecodeGetLaunchDescriptor(dec_, &lc));
            EXPECT_GT(lc.decode_desc.config.algo, 0);
            EXPECT_LT(lc.decode_desc.config.algo, 100);
            EXPECT_NE(nullptr, lc.kernel_node_params_driver.func);
        }
        auto lc = make_launch_config(d, {7});
        lc.decode_desc.config.algo = 0;
        lc.decode_desc.config.Kb = 21;
        ASSERT_EQ(CUPHY_STATUS_SUCCESS,
                  cuphyErrorCorrectionLDPCDecodeGetLaunchDescriptor(dec_, &lc));
        EXPECT_GT(lc.decode_desc.config.algo, 0);
        EXPECT_LT(lc.decode_desc.config.algo, 100);
        EXPECT_NE(nullptr, lc.kernel_node_params_driver.func);
    }
    // Non-RV0 small-Z BG1 inputs can require parity rows outside 211's band.
    constexpr dispatch_case kFallbacks[] = {
        {1, 30, 14, 33, 33}, {1, 30, 21, 33, 33}, {1, 30, 22, 33, 33},
        {1, 30, 35, 33, 33}, {1, 30, 46, 33, 33},
    };
    expect_dispatch(kFallbacks);
}

TEST_F(LdpcBandDecoderGates, Sm100AutomaticSelectionUsesGh200Regions)
{
    if(!is_compute_capability(10, 0))
    {
        GTEST_SKIP() << "SM100 chooser policy";
    }

    // Legacy regions use SM100's chooser (55 here), not SM90's latency pick (29).
    constexpr dispatch_case kEdges[] = {
        {1, 32, 11, 201, 201}, {1, 32, 12, 55, 55},
        {1, 56, 26, 55, 55}, {1, 56, 27, 55, 203},
        {1, 104, 33, 55, 55}, {1, 104, 37, 55, 204},
        {1, 384, 4, 103, 103}, {1, 384, 8, 201, 201},
        {2, 32, 4, 55, 205}, {2, 80, 14, 55, 55},
        {2, 80, 30, 205, 205},
        {1, 30, 8, 211, 211}, {2, 30, 28, 212, 212},
    };
    expect_dispatch(kEdges);
}

TEST_F(LdpcBandDecoderGates, Sm90AutomaticSelectionUsesClearLegacyWins)
{
    if(!is_compute_capability(9, 0))
    {
        GTEST_SKIP() << "SM90 chooser policy";
    }

    constexpr dispatch_case kEdges[] = {
        {1, 2, 8, 211, 211}, {1, 2, 9, 33, 211}, {1, 2, 10, 33, 211}, {1, 2, 11, 211, 211},
        {1, 32, 11, 201, 201}, {1, 32, 12, 29, 55}, {1, 36, 34, 29, 55},
        {1, 56, 26, 29, 55}, {1, 56, 27, 29, 203},
        {1, 88, 26, 29, 55}, {1, 88, 27, 29, 203},
        {1, 104, 33, 29, 55}, {1, 104, 37, 29, 204},
        {1, 112, 36, 29, 55}, {1, 112, 37, 29, 204},
        {1, 176, 26, 29, 55}, {1, 176, 27, 29, 203},
        {1, 224, 12, 29, 55}, {1, 240, 12, 29, 202},
        {1, 256, 32, 29, 55}, {1, 256, 33, 29, 203},
        {1, 64, 41, 29, 204}, {1, 96, 33, 29, 203}, {1, 60, 45, 29, 204},
        {1, 384, 4, 103, 103}, {1, 384, 46, 29, 204},
        {2, 2, 4, 212, 212}, {2, 2, 5, 33, 212}, {2, 2, 6, 33, 212}, {2, 2, 7, 212, 212},
        {2, 2, 20, 212, 212}, {2, 2, 21, 33, 212}, {2, 2, 22, 33, 212}, {2, 2, 23, 212, 212},
        {2, 32, 4, 29, 205}, {2, 36, 4, 29, 40},
        {2, 36, 6, 29, 40}, {2, 36, 7, 29, 205},
        {2, 64, 6, 29, 40}, {2, 64, 7, 29, 205},
        {2, 80, 8, 29, 40}, {2, 80, 14, 29, 55}, {2, 80, 17, 29, 55},
        {2, 80, 30, 205, 205}, {2, 96, 8, 29, 205},
        {2, 144, 6, 29, 40}, {2, 160, 6, 29, 205},
        {2, 176, 6, 29, 40}, {2, 176, 7, 29, 205}, {2, 176, 30, 205, 205},
        {2, 256, 29, 29, 205}, {2, 256, 30, 205, 205}, {2, 288, 42, 29, 205},
        {2, 352, 4, 29, 40}, {2, 352, 5, 29, 205}, {2, 352, 42, 29, 205},
        {2, 384, 19, 29, 205}, {2, 384, 20, 205, 205}
    };
    expect_dispatch(kEdges);
}

TEST_F(LdpcBandDecoderGates, AutomaticLaunchMatchesTheSelectedExplicitDecoder)
{
    if(!is_compute_capability(9, 0) && !is_compute_capability(12, 0) && !is_compute_capability(12, 1))
    {
        GTEST_SKIP() << "SM90/SM120/SM121 chooser policy";
    }

    constexpr int kSm90LatencyAlgos[] = {103, 201, 29, 29, 29, 205, 211, 212};
    static_assert(std::size(kSm90LatencyAlgos) == std::size(kBandDecoders));
    for(size_t decoder_index = 0; decoder_index < std::size(kBandDecoders); ++decoder_index)
    {
        const auto& d = kBandDecoders[decoder_index];
        SCOPED_TRACE(d.name);
        for(uint32_t flags : {0u, static_cast<uint32_t>(CUPHY_LDPC_DECODE_CHOOSE_THROUGHPUT)})
        {
            auto automatic = make_launch_config(d, {1, 3, 7});
            automatic.decode_desc.config.algo = 0;
            automatic.decode_desc.config.flags = flags;
            const auto original_config = automatic.decode_desc.config;
            ASSERT_EQ(CUPHY_STATUS_SUCCESS,
                      cuphyErrorCorrectionLDPCDecodeGetLaunchDescriptor(dec_, &automatic));
            const int expected_algo = is_compute_capability(9, 0) && !flags ? kSm90LatencyAlgos[decoder_index] : d.algo;
            EXPECT_EQ(expected_algo, automatic.decode_desc.config.algo);
            auto explicit_launch = make_launch_config(d, {1, 3, 7});
            explicit_launch.decode_desc.config.algo = automatic.decode_desc.config.algo;
            explicit_launch.decode_desc.config.flags = flags;
            ASSERT_EQ(CUPHY_STATUS_SUCCESS,
                      cuphyErrorCorrectionLDPCDecodeGetLaunchDescriptor(dec_, &explicit_launch));
            const auto& a = automatic.kernel_node_params_driver;
            const auto& e = explicit_launch.kernel_node_params_driver;
            EXPECT_EQ(e.func, a.func);
            EXPECT_EQ(e.sharedMemBytes, a.sharedMemBytes);
            EXPECT_EQ(e.gridDimX, a.gridDimX);
            EXPECT_EQ(e.blockDimX, a.blockDimX);
            size_t automatic_workspace = 0;
            size_t explicit_workspace = 0;
            ASSERT_EQ(CUPHY_STATUS_SUCCESS,
                      cuphyErrorCorrectionLDPCDecodeGetWorkspaceSize(dec_, &original_config, 11,
                                                                     &automatic_workspace));
            ASSERT_EQ(CUPHY_STATUS_SUCCESS,
                      cuphyErrorCorrectionLDPCDecodeGetWorkspaceSize(dec_, &explicit_launch.decode_desc.config,
                                                                     11, &explicit_workspace));
            EXPECT_EQ(explicit_workspace, automatic_workspace);
            for(int i = 0; i < d.num_kernel_args; ++i)
            {
                if(automatic.decode_desc.config.algo == d.algo)
                {
                    EXPECT_NE(nullptr, automatic.kernel_args[i]);
                }
            }
        }
    }
}

TEST_F(LdpcBandDecoderGates, AutomaticSelectionRetainsLegacyForZeroIterations)
{
    if(!is_compute_capability(9, 0) && !is_compute_capability(10, 0) &&
       !is_compute_capability(12, 0) && !is_compute_capability(12, 1))
    {
        GTEST_SKIP() << "SM90/SM100/SM120/SM121 chooser policy";
    }
    for(const auto& d : kBandDecoders)
    {
        for(uint32_t flags : {0u, static_cast<uint32_t>(CUPHY_LDPC_DECODE_CHOOSE_THROUGHPUT)})
        {
            SCOPED_TRACE(d.name);
            SCOPED_TRACE(flags);
            auto automatic = make_launch_config(d, {1});
            automatic.decode_desc.config.algo = 0;
            automatic.decode_desc.config.max_iterations = 0;
            automatic.decode_desc.config.flags = flags;
            ASSERT_EQ(CUPHY_STATUS_SUCCESS,
                      cuphyErrorCorrectionLDPCDecodeGetLaunchDescriptor(dec_, &automatic));
            EXPECT_GT(automatic.decode_desc.config.algo, 0);
            EXPECT_LT(automatic.decode_desc.config.algo, 100);
            EXPECT_NE(nullptr, automatic.kernel_node_params_driver.func);
        }
    }
}
