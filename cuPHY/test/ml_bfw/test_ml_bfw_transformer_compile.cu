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

// Test-local overrides keep the matrix independent of global production flags.
#if defined(ML_BFW_TEST_ACC_FP32)
#undef ML_M3_ACC_FP32
#define ML_M3_ACC_FP32 ML_BFW_TEST_ACC_FP32
#endif
#if defined(ML_BFW_TEST_REDUCE_FP32)
#undef ML_M3_REDUCE_FP32
#define ML_M3_REDUCE_FP32 ML_BFW_TEST_REDUCE_FP32
#endif

#include "common.hpp"
// Match the production body adapter: imported template diagnostics are scoped
// to these headers; the test driver remains strict under sdk::warnings.
#pragma nv_diagnostic push
#pragma nv_diag_suppress 128, 177, 550
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wshadow"
#pragma GCC diagnostic ignored "-Wrestrict"
#include "m1_transformer.h"
#include "m3_body_pipeline.h"
#include "m3_transformer.h"
#pragma GCC diagnostic pop
#pragma nv_diagnostic pop
#include "ml_bfw_ptx.h"

#include <type_traits>
#include <cstring>

namespace
{

__global__ void compileSmokeKernel(int*) {}

// Compile all shared-address conversions and the half2 math wrappers.
// This kernel is never launched; the test remains usable without a CUDA device.
__global__ void ptxCompileSmokeKernel(const uint4* input, uint4* output, half2* math_output,
                                     half2 value)
{
    __shared__ uint4 shared_values[2];
    ml_bfw_1::_store_128_shared(&shared_values[0], input[0]);
    output[0] = ml_bfw_1::_load_128_shared(&shared_values[0]);
    ml_bfw_1::cp_async_16(reinterpret_cast<unsigned int*>(&shared_values[0]),
                            reinterpret_cast<const unsigned int*>(input));
    ml_bfw_1::cp_async_16_zfill(reinterpret_cast<unsigned int*>(&shared_values[1]),
                                  reinterpret_cast<const unsigned int*>(input), sizeof(uint4));
    ml_bfw_1::cp_async_commit_group();
    ml_bfw_1::cp_async_wait_group<0>();
    output[1] = ml_bfw_1::_load_128_shared(&shared_values[1]);
    math_output[0] = ml_bfw_1::_h2rcp(value);
    math_output[1] = ml_bfw_1::_h2rsqrt(value);
}

CUresult instantiateLaunch(cudaStream_t stream, int* value)
{
    return ml_bfw_1::launch_kernel<compileSmokeKernel>(
        dim3(1), dim3(1), 0, stream, value);
}

using N4Pipeline = ml_bfw_1::layers::M3BodyPipeline<
    ml_bfw_1::samples::M3ConfigN4, 4>;
using N8Pipeline = ml_bfw_1::layers::M3BodyPipeline<
    ml_bfw_1::samples::M3ConfigN8, 2>;
using N16Pipeline = ml_bfw_1::layers::M3BodyPipeline<
    ml_bfw_1::samples::M3ConfigN16, 1>;

static_assert(std::is_class_v<N4Pipeline>);
static_assert(std::is_class_v<N8Pipeline>);
static_assert(std::is_class_v<N16Pipeline>);
static_assert(N4Pipeline::kDFeatP > 0);
static_assert(N8Pipeline::kDFeatP > 0);
static_assert(N16Pipeline::kDFeatP > 0);

/** Instantiate the rank-1 embedding dispatch without executing CUDA work. */
void instantiateRankOneEmbedding(N16Pipeline& pipeline, cudaStream_t stream)
{
    pipeline.stage_hembed(stream);
}

/**
 * Force full-body dispatch instantiation for a qualified canvas without launching.
 * @tparam Config Canvas configuration.
 * @tparam PackedRank Slots per UE used by feature packing.
 * @param[in,out] pipeline Pipeline whose dispatch body is instantiated.
 * @param[in] stream Caller-owned nondefault stream; this compile probe is never invoked.
 * @param[in] signature Captured full-body specialization code.
 * @return Whether a launch was accepted (must be false for FP32 overrides).
 */
template <class Config, int PackedRank>
bool instantiateBodyDispatch(ml_bfw_1::layers::M3BodyPipeline<Config, PackedRank>& pipeline,
                             cudaStream_t stream, int signature)
{
    return pipeline.dispatch_body_all(stream, signature);
}

/**
 * Instantiate dispatch and verify its host-side precision eligibility.
 * Runtime fallback coverage uses the GPU tests with explicit nonblocking streams.
 * @tparam Config Canvas configuration.
 * @tparam PackedRank Slots per UE used by feature packing.
 * @return True if the precision contract holds.
 */
template <class Config, int PackedRank>
bool checkBodyPrecision()
{
    // The volatile function pointer preserves the dispatch instantiation even
    // in the default build, where this host-only test must not launch a kernel.
    auto* volatile dispatch = &instantiateBodyDispatch<Config, PackedRank>;
    (void)dispatch;
    // Qualified one-cell canvas on the report's 82-SM target. Only host-side
    // selection is tested; these buffers are never passed to a CUDA launch.
    ml_bfw_1::layers::M3BodyPipeline<Config, PackedRank> pipeline;
    alignas(16) half muWeights[1]{};
    const uint8_t ranks[Config::kNUe]{};
    pipeline.B = 137;
    pipeline.modelCapacity = 137;
    pipeline.ue_rows = pipeline.B * Config::kNUe;
    pipeline.atok_rows = pipeline.B * Config::kNActive;
    pipeline.smCount = 82;
    pipeline.attnCap = 1;
    pipeline.attnCapTc = 1;
    pipeline.n_act = Config::kNActive - Config::kTPerUe;
    pipeline.rawRanks = ranks;
    pipeline.rawRankStride = Config::kNUe;
    pipeline.w.mu0_w = muWeights;
    pipeline.bodyAllRequested = true;
    pipeline.bodyAllHardware = true;
    pipeline.hembInvRequested = true;
    pipeline.maskFused = true;
    pipeline.splitFeat = true;
    pipeline.auxFeats = false;
    pipeline.filmCache = true;
    pipeline.elideD2S = true;
#if ML_M3_ACC_FP32 || ML_M3_REDUCE_FP32
    for(int stage : {0, 1})
    {
        pipeline.curStg = stage;
        if(pipeline.body_all_signature() != 0 || pipeline.hemb_inv_fused_on()
           || pipeline.invariant_features_ready() || pipeline.tx_use_tc(1)
           || pipeline.tc_attention_on() || pipeline.ln1_megafold_on()) return false;
    }
    pipeline.fusedNoPad = true;
    pipeline.fusedAttnWarp = true;
    pipeline.fusedAttnSmem = true;
    pipeline.fusedFuseMu = true;
    pipeline.select_partial_path();
    return !pipeline.noPad && !pipeline.attnWarp && !pipeline.attnSmem
        && !pipeline.fuseMu;
#else
    // Independently recorded one-cell split-K tuples from the qualified port.
    constexpr int expected = Config::kNUe == 16 ? 2111
        : Config::kNUe == 4 ? 4244 : PackedRank == 2 ? 2222 : 4222;
    if(pipeline.body_all_signature() != expected || !pipeline.hemb_inv_fused_on()
       || !pipeline.invariant_features_ready()) return false;
    // SDK windows keep their legacy default-point partitions. These literal
    // signatures also pin the parity suite's deliberate unfused-Body cases.
    struct SdkSubsetCase final
    {
        int capacity{};
        int batch{};
        int signature{};
    };
    static constexpr SdkSubsetCase sdkK16[]{
        {411, 247, PackedRank == 2 ? 2111 : 0},
        {411, 164, PackedRank == 2 ? 2112 : 0},
        {822, 256, PackedRank == 2 ? 2111 : 0},
        {822, 283, PackedRank == 2 ? 2111 : 0}};
    static constexpr SdkSubsetCase sdkK32[]{
        {411, 411, 1111}, {822, 330, 0}, {822, 492, 0}};
    const auto* sdkCases{Config::kNUe * PackedRank == 16 ? sdkK16 : sdkK32};
    const int sdkCount{Config::kNUe * PackedRank == 16 ? 4 : 3};
    for(int index{}; index < sdkCount; ++index)
    {
        pipeline.modelCapacity = sdkCases[index].capacity;
        pipeline.B = sdkCases[index].batch;
        pipeline.ue_rows = pipeline.B * Config::kNUe;
        pipeline.atok_rows = pipeline.B * Config::kNActive;
        pipeline.exposedTail = pipeline.B == pipeline.modelCapacity;
        if(pipeline.body_all_signature() != sdkCases[index].signature
           || pipeline.hemb_inv_fused_on() != (sdkCases[index].signature != 0))
        {
            return false;
        }
    }
    // Baseline sample windows use their own subset B, with no whole-capacity
    // arithmetic override. Full rank-two canvases retain the AUX feature fold.
    pipeline.modelCapacity = 136;
    pipeline.B = 136;
    pipeline.ue_rows = pipeline.B * Config::kNUe;
    pipeline.atok_rows = pipeline.B * Config::kNActive;
    pipeline.n_act = 0;
    pipeline.rawRanks = nullptr;
    pipeline.rawRankStride = 0;
    pipeline.auxFeats = PackedRank == 2;
    if(pipeline.body_all_signature() != expected || !pipeline.hemb_inv_fused_on()
       || !pipeline.invariant_features_ready()) return false;
    // Independently recorded baseline partitions on the 82-SM target.
    struct SubsetCase final {
        int capacity{}; //!< Whole-model sample capacity.
        int batch{}; //!< Baseline subset execution count.
        int signature{}; //!< Independently recorded LE0/LE2/OH0/OH2 tuple.
    };
    const SubsetCase subsets16[] = {
        {408, 244, 2111}, {408, 164, 2112},
        {812, 256, 2111}, {812, 278, 2111}};
    const SubsetCase subsets4[] = {
        {408, 244, 4222}, {408, 164, 4224},
        {812, 256, 4222}, {812, 278, 4222}};
    const SubsetCase subsets32[] = {
        {408, 408, 1111}, {812, 320, Config::kNUe == 16 ? 1111 : 2111},
        {812, 492, 1111}};
    const auto* cases = PackedRank == 2 && Config::kNUe == 8 ? subsets16
        : Config::kNUe == 4 ? subsets4 : subsets32;
    const int count = Config::kNUe == 4 || (PackedRank == 2 && Config::kNUe == 8) ? 4 : 3;
    for(int i = 0; i < count; ++i) {
        pipeline.modelCapacity = cases[i].capacity;
        pipeline.B = cases[i].batch;
        pipeline.ue_rows = pipeline.B * Config::kNUe;
        pipeline.atok_rows = pipeline.B * Config::kNActive;
        pipeline.exposedTail = pipeline.B == pipeline.modelCapacity;
        if(pipeline.body_all_signature() != cases[i].signature) return false;
    }
    // A lowered attention floor must not bypass the ordinary WM=8 linear gate.
    pipeline.modelCapacity = 136;
    pipeline.B = 1;
    pipeline.ue_rows = Config::kNUe;
    pipeline.atok_rows = Config::kNActive;
    if(pipeline.body_all_signature() != 0) return false;
    // One-cell full layouts must keep full-body dispatch when the reference
    // uses FP32 head-fold, independently of the global precision overrides.
    pipeline.B = 136;
    pipeline.ue_rows = pipeline.B * Config::kNUe;
    pipeline.atok_rows = pipeline.B * Config::kNActive;
    pipeline.exposedTail = true;
    pipeline.attnCapTc = 102;
    for(int stage : {0, 1}) {
        pipeline.curStg = stage;
        if(pipeline.body_all_signature() != expected) return false;
        if(Config::kNActive % 16 == 0 && !pipeline.head_fold_on(true, true)) return false;
    }
    // Explicit opt-out retains the original staged route.
    pipeline.bodyAllRequested = false;
    if(pipeline.body_all_signature() != 0) return false;
    pipeline.bodyAllRequested = true;
    // A valid shape must still fall back when initialization did not qualify
    // the GPU. Unknown SM counts must not silently enable grid-full fusions.
    pipeline.bodyAllHardware = false;
    if(pipeline.body_all_signature() != 0 || pipeline.hemb_inv_fused_on()) return false;
    pipeline.bodyAllHardware = true;
    const int qualifiedSmCount = pipeline.smCount;
    pipeline.smCount = 0;
    if(pipeline.loc_fuse_grid_full() || pipeline.ffn_fuse_grid_full()
       || pipeline.oh_fuse_grid_full()) return false;
    pipeline.smCount = qualifiedSmCount;
    return pipeline.body_all_signature() == expected;
#endif
}

/** Verify full native batches, odd SDK capacities and split-tail boundaries. */
template <class Config, int PackedRank>
bool checkSampleBoundaries()
{
    ml_bfw_1::layers::M3BodyPipeline<Config, PackedRank> pipeline;
    struct Case final { int batch{}; int samples{}; };
    // Explicit native/SDK and legacy-partition examples. In particular, a
    // two-sample CTA must never silently drop the odd 137/165/283/411 tails.
    constexpr Case cases[]{{136, 2}, {137, 1}, {138, 2}, {164, 2}, {165, 1},
                           {244, 2}, {256, 2}, {278, 2}, {283, 1},
                           {408, 2}, {411, 1}, {812, 2}, {822, 2}};
    for(const Case& item : cases)
    {
        pipeline.B = item.batch;
#if ML_M3_ACC_FP32 || ML_M3_REDUCE_FP32
        if(pipeline.body_all_sample_count() != 1) { return false; }
#else
        const int expected = Config::kNUe == 4 && PackedRank == 4 ? item.samples : 1;
        if(pipeline.body_all_sample_count() != expected) { return false; }
#endif
    }
    return true;
}

} // namespace

int main(int argc, char** argv)
{
    if(argc == 2 && std::strcmp(argv[1], "--sample-boundaries") == 0)
    {
        return checkSampleBoundaries<ml_bfw_1::samples::M3ConfigN4, 4>()
            && checkSampleBoundaries<ml_bfw_1::samples::M3ConfigN8, 2>()
            && checkSampleBoundaries<ml_bfw_1::samples::M3ConfigN8, 4>()
            && checkSampleBoundaries<ml_bfw_1::samples::M3ConfigN16, 2>() ? 0 : 1;
    }
    if(argc != 1) { return 1; }
    // Taking the address forces the raw-launch argument adapter to instantiate;
    // no CUDA device is needed to execute this compile-smoke test.
    [[maybe_unused]] const auto launch = &instantiateLaunch;
    [[maybe_unused]] const auto ptx_kernel = &ptxCompileSmokeKernel;
    auto* volatile rankOneEmbedding = &instantiateRankOneEmbedding;
    (void)rankOneEmbedding;
    if(!checkBodyPrecision<ml_bfw_1::samples::M3ConfigN4, 4>()
       || !checkBodyPrecision<ml_bfw_1::samples::M3ConfigN8, 2>()
       || !checkBodyPrecision<ml_bfw_1::samples::M3ConfigN8, 4>()
       || !checkBodyPrecision<ml_bfw_1::samples::M3ConfigN16, 2>())
    {
        return 1;
    }
    if(ml_bfw_1::consume_launch_error() != CUDA_SUCCESS) return 1;
    ml_bfw_1::clear_launch_error();
    ml_bfw_1::record_launch_result(CUDA_ERROR_INVALID_VALUE);
    ml_bfw_1::record_launch_result(CUDA_ERROR_INVALID_HANDLE);
    if(ml_bfw_1::consume_launch_error() != CUDA_ERROR_INVALID_VALUE)
    {
        return 1;
    }
    return ml_bfw_1::consume_launch_error() == CUDA_SUCCESS ? 0 : 1;
}
