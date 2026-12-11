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

// Numerical regressions for the v3.6.4 parity fixes. Every check compares the
// device result against an expectation that does not come from the code under
// test: a host FP64 model (softmax row max, SPD projection, rZF), or the FP32
// scalar reconstruction that shares no tensor-core arithmetic with the split
// TF32/FP16 paths.

#include "common.hpp"
#include "pipeline_launch.h"
#include "test_ml_bfw_cuda_helpers.hpp"

#pragma nv_diagnostic push
#pragma nv_diag_suppress 128, 177, 550
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wshadow"
#pragma GCC diagnostic ignored "-Wrestrict"
#include "m1_transformer.h"
#pragma GCC diagnostic pop
#pragma nv_diagnostic pop
#include "include/physics/spd_inverse.h"
#include "recon_split.cuh"

#include <cuda_fp16.h>
#include <mma.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <complex>
#include <limits>
#include <cstddef>
#include <random>
#include <string>
#include <vector>

#ifndef ML_BFW_RZF_ZS_FP16
#define ML_BFW_RZF_ZS_FP16 1
#endif
#ifndef ML_BFW_TEST_SPLIT_BOUND
#define ML_BFW_TEST_SPLIT_BOUND 2e-5
#endif

namespace
{

using ml_bfw_test::checkCuda;
using ml_bfw_test::DeviceBuffer;
using cd = std::complex<double>;

constexpr int kAntennas{64};

/** Format an error for RecordProperty without losing small magnitudes. */
std::string scientific(const double value)
{
    std::array<char, 32> text{};
    std::snprintf(text.data(), text.size(), "%.3e", value);
    return text.data();
}

/**
 * Relative Frobenius error of @p actual against @p expected.
 * @return +infinity when any component is non-finite or the reference is zero,
 *         so a NaN device result can never be absorbed by std::max or pass a bound.
 */
template <typename A, typename E>
double relativeError(const std::vector<A>& actual, const std::vector<E>& expected)
{
    constexpr double kInvalid{std::numeric_limits<double>::infinity()};
    double signal{}, error{};
    for(std::size_t index = 0; index < expected.size(); ++index)
    {
        const double er{static_cast<double>(expected[index].real())};
        const double ei{static_cast<double>(expected[index].imag())};
        const double ar{static_cast<double>(actual[index].x)};
        const double ai{static_cast<double>(actual[index].y)};
        if(!std::isfinite(er) || !std::isfinite(ei) || !std::isfinite(ar) || !std::isfinite(ai))
        {
            return kInvalid;
        }
        const double dr{er - ar};
        const double di{ei - ai};
        signal += er * er + ei * ei;
        error += dr * dr + di * di;
    }
    if(!(signal > 0.0))
    {
        return kInvalid;
    }
    return std::sqrt(error / signal);
}

// ---------------------------------------------------------------------------
// Softmax row max (m1_transformer.h)
// ---------------------------------------------------------------------------

/** One warp: lane i feeds scores first[i], second[i] and writes its row maxima to output[i]. */
template <int RTOP>
__global__ void softmaxRowmaxKernel(const float* first, const float* second, float2* output)
{
    const int lane{static_cast<int>(threadIdx.x)};
    output[lane] = ml_bfw_1::layers::m1::softmax_pair_rowmax<RTOP>(first[lane], second[lane]);
}

/**
 * Launch one warp of the row-max helper for a given butterfly width.
 * @return The Driver API launch result; CUDA_ERROR_INVALID_VALUE for an unsupported width.
 */
CUresult launchSoftmaxRowmax(const int rtop, const float* first, const float* second, float2* output,
    const CUstream stream)
{
    const dim3 grid{1}, block{32};
    switch(rtop)
    {
    case 1:
        return ml_bfw_1::launch_kernel<softmaxRowmaxKernel<1>>(grid, block, 0, stream, first, second, output);
    case 2:
        return ml_bfw_1::launch_kernel<softmaxRowmaxKernel<2>>(grid, block, 0, stream, first, second, output);
    case 4:
        return ml_bfw_1::launch_kernel<softmaxRowmaxKernel<4>>(grid, block, 0, stream, first, second, output);
    case 8:
        return ml_bfw_1::launch_kernel<softmaxRowmaxKernel<8>>(grid, block, 0, stream, first, second, output);
    case 16:
        return ml_bfw_1::launch_kernel<softmaxRowmaxKernel<16>>(grid, block, 0, stream, first, second, output);
    default:
        return CUDA_ERROR_INVALID_VALUE;
    }
}

/** Parameterized by the butterfly offset RTOP. */
class MlBfwSoftmaxRowmax : public ml_bfw_test::QualifiedGpuTest,
                           public ::testing::WithParamInterface<int>
{
};

/**
 * Each lane group of 2*RTOP lanes is one key range. The rows mix FiLM-scale
 * scores (up to ~15, where an unshifted FP16 exp overflows), FP16-range
 * extremes, partially masked rows and one fully masked row per group.
 */
TEST_P(MlBfwSoftmaxRowmax, MatchesHostMaxAndBoundsExp)
{
    const int rtop{GetParam()};
    const int width{2 * rtop};
    constexpr float kMasked{-1e30F};
    std::vector<float> first(32), second(32);
    std::mt19937 generator{static_cast<unsigned>(9100 + rtop)};
    std::uniform_real_distribution<float> scores{-4.0F, 15.0F};
    for(int lane = 0; lane < 32; ++lane)
    {
        const int group{lane / width};
        const int position{lane % width};
        first[lane] = scores(generator);
        // Partial mask: the upper half of each group's first row is masked.
        if(width > 1 && position >= width / 2)
        {
            first[lane] = kMasked;
        }
        // Alternate groups exercise the FP16 range limit and an all-masked row.
        second[lane] = group % 2 == 0 ? 6.0e4F - 1000.0F * static_cast<float>(position) : kMasked;
    }
    DeviceBuffer<float> deviceFirst{first};
    DeviceBuffer<float> deviceSecond{second};
    DeviceBuffer<float2> output{32};
    checkCuda(launchSoftmaxRowmax(rtop, deviceFirst.get(), deviceSecond.get(), output.get(), stream_));
    checkCuda(cuStreamSynchronize(stream_));
    const auto result{output.download()};

    const auto hostMax = [&](const std::vector<float>& row, const int group)
    {
        float value{-65504.0F};
        for(int lane = group * width; lane < (group + 1) * width; ++lane)
        {
            value = std::max(value, std::max(row[lane], -65504.0F));
        }
        // max commutes with monotone round-to-nearest, so the FP16 max equals
        // the rounded host max exactly.
        return __half2float(__float2half_rn(value));
    };
    for(int lane = 0; lane < 32; ++lane)
    {
        const int group{lane / width};
        const float expectedFirst{hostMax(first, group)};
        const float expectedSecond{hostMax(second, group)};
        ASSERT_EQ(result[lane].x, expectedFirst) << "rtop " << rtop << " lane " << lane;
        ASSERT_EQ(result[lane].y, expectedSecond) << "rtop " << rtop << " lane " << lane;
    }
    // The shift is what keeps the FP16 denominator finite: every shifted exp is
    // bounded by ~1 (the max is FP16-rounded, so allow one ulp of slack) and a
    // fully masked row sums to exactly zero instead of NaN.
    for(int group = 0; group < 32 / width; ++group)
    {
        for(const auto* row : {&first, &second})
        {
            const float m{row == &first ? result[group * width].x : result[group * width].y};
            float sum{};
            bool anyActive{};
            for(int lane = group * width; lane < (group + 1) * width; ++lane)
            {
                const float term{std::exp((*row)[lane] - m)};
                EXPECT_LE(term, 1.0F + 0x1.0p-6F) << "rtop " << rtop << " lane " << lane;
                sum += term;
                anyActive = anyActive || (*row)[lane] > kMasked;
            }
            ASSERT_TRUE(std::isfinite(sum));
            const float halfSum{__half2float(__float2half_rn(sum))};
            ASSERT_TRUE(std::isfinite(halfSum)) << "FP16 denominator overflow";
            if(anyActive)
            {
                EXPECT_GE(sum, 1.0F - 0x1.0p-6F);
                EXPECT_LE(sum, static_cast<float>(width) * (1.0F + 0x1.0p-6F));
            }
            else
            {
                EXPECT_EQ(sum, 0.0F);
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(EveryReductionWidth, MlBfwSoftmaxRowmax, ::testing::Values(1, 2, 4, 8, 16));

// ---------------------------------------------------------------------------
// SPD projection floor (include/physics/spd_inverse.h)
// ---------------------------------------------------------------------------

constexpr int kSpdMax{4};

/**
 * One thread per block: projected SPD inverse of a dimension x dimension block
 * through spdInverseRank, padded to kSpdMax x kSpdMax in and out.
 */
__global__ void spdInverseKernel(const int dimension, const float2* blocks, float2* inverses,
    const int count)
{
    const int index{static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x)};
    if(index >= count)
    {
        return;
    }
    float sr[kSpdMax][kSpdMax]{}, si[kSpdMax][kSpdMax]{};
    float ir[kSpdMax][kSpdMax]{}, ii[kSpdMax][kSpdMax]{};
    for(int i = 0; i < dimension; ++i)
    {
        for(int j = 0; j < dimension; ++j)
        {
            const float2 value{blocks[(index * kSpdMax + i) * kSpdMax + j]};
            sr[i][j] = value.x;
            si[i][j] = value.y;
        }
    }
    ml_bfw_1::samples::spd::spdInverseRank<kSpdMax>(dimension, sr, si, ir, ii);
    for(int i = 0; i < kSpdMax; ++i)
    {
        for(int j = 0; j < kSpdMax; ++j)
        {
            inverses[(index * kSpdMax + i) * kSpdMax + j] = make_float2(ir[i][j], ii[i][j]);
        }
    }
}

/** Random d x d unitary from Gram-Schmidt on a complex Gaussian matrix. */
std::vector<cd> randomUnitary(const int dimension, std::mt19937& generator)
{
    std::normal_distribution<double> normal;
    std::vector<cd> u(static_cast<std::size_t>(dimension * dimension));
    for(auto& value : u)
    {
        value = cd{normal(generator), normal(generator)};
    }
    for(int column = 0; column < dimension; ++column)
    {
        for(int previous = 0; previous < column; ++previous)
        {
            cd projection{};
            for(int row = 0; row < dimension; ++row)
            {
                projection += std::conj(u[row * dimension + previous]) * u[row * dimension + column];
            }
            for(int row = 0; row < dimension; ++row)
            {
                u[row * dimension + column] -= projection * u[row * dimension + previous];
            }
        }
        double norm{};
        for(int row = 0; row < dimension; ++row)
        {
            norm += std::norm(u[row * dimension + column]);
        }
        for(int row = 0; row < dimension; ++row)
        {
            u[row * dimension + column] /= std::sqrt(norm);
        }
    }
    return u;
}

/** U diag(f(lambda)) U^H. */
template <typename F>
std::vector<cd> spectralMap(const std::vector<cd>& u, const std::vector<double>& eigen, const F& map)
{
    const int dimension{static_cast<int>(eigen.size())};
    std::vector<cd> result(static_cast<std::size_t>(dimension * dimension));
    for(int i = 0; i < dimension; ++i)
    {
        for(int j = 0; j < dimension; ++j)
        {
            for(int k = 0; k < dimension; ++k)
            {
                result[i * dimension + j] += u[i * dimension + k] * map(eigen[k]) * std::conj(u[j * dimension + k]);
            }
        }
    }
    return result;
}

/** One named SPD input: block eigenvalues before projection, relative to the spectral norm. */
struct SpdCase final
{
    std::string name;
    std::vector<double> eigen; // relative to the spectral norm (largest |lambda| = 1)
};

/** Parameterized by the per-UE rank (block dimension 1-4). */
class MlBfwSpdFloor : public ml_bfw_test::QualifiedGpuTest,
                      public ::testing::WithParamInterface<int>
{
};

/**
 * Near-indefinite blocks of the kind the Body can emit. Eigenvalues are placed
 * on both sides of the 1e-4 floor and between the old 1e-6 and the new 1e-4
 * floors, so a regression to 1e-6 moves the clamped direction by >= 2x.
 */
TEST_P(MlBfwSpdFloor, MatchesFp64ProjectedInverse)
{
    static_assert(ml_bfw_1::samples::spd::kSpdCondFloor == 1e-4F,
        "The PyTorch reference (spd_rel_floor) uses 1e-4; update both together");
    const int dimension{GetParam()};
    std::vector<SpdCase> cases{
        {"well conditioned", {1.0, 0.6, 0.3, 0.2}},
        {"slightly negative", {1.0, 0.5, 0.2, -3e-4}},
        {"between floors", {1.0, 0.4, 0.1, 5e-5}},
        {"tiny negative", {1.0, 0.3, 0.05, -2e-6}},
        {"two clamped", {1.0, 0.2, -1e-3, 3e-6}},
    };
    constexpr int kRepeats{64};
    constexpr double kFloor{1e-4};
    std::mt19937 generator{static_cast<unsigned>(7700 + dimension)};
    std::uniform_real_distribution<double> scales{1e-3, 1e3};
    for(const auto& test : cases)
    {
        std::vector<double> eigen(test.eigen.begin(), test.eigen.end());
        if(dimension == 1)
        {
            eigen = {1.0};
        }
        // Keep the smallest relative eigenvalues: they are the ones the floor acts on.
        if(dimension > 1 && dimension < 4)
        {
            eigen.erase(eigen.begin() + 1, eigen.begin() + (5 - dimension));
        }
        const auto blockSize{static_cast<std::size_t>(kSpdMax * kSpdMax)};
        std::vector<float2> blocks(kRepeats * blockSize, make_float2(0.0F, 0.0F));
        std::vector<std::vector<cd>> expected(kRepeats);
        for(int repeat = 0; repeat < kRepeats; ++repeat)
        {
            const double scale{scales(generator)};
            std::vector<double> scaled(eigen);
            for(auto& value : scaled)
            {
                value *= scale;
            }
            const auto u{randomUnitary(dimension, generator)};
            const auto s{spectralMap(u, scaled, [](double x)
                { return x; })};
            const double norm{scale};
            expected[repeat] = spectralMap(u, scaled, [&](double x)
                { return 1.0 / std::max(x, std::max(kFloor * norm, 1e-12)); });
            for(int i = 0; i < dimension; ++i)
            {
                for(int j = 0; j < dimension; ++j)
                {
                    const cd value{(i == j) ? cd{s[i * dimension + j].real(), 0.0} : s[i * dimension + j]};
                    blocks[repeat * blockSize + i * kSpdMax + j] = make_float2(static_cast<float>(value.real()), static_cast<float>(value.imag()));
                }
            }
        }
        DeviceBuffer<float2> deviceBlocks{blocks};
        DeviceBuffer<float2> deviceInverses{blocks.size()};
        checkCuda(ml_bfw_1::launch_kernel<spdInverseKernel>(dim3{1}, dim3{kRepeats}, 0, stream_, dimension,
            deviceBlocks.get(), deviceInverses.get(), kRepeats));
        checkCuda(cuStreamSynchronize(stream_));
        const auto inverses{deviceInverses.download()};
        double worst{};
        for(int repeat = 0; repeat < kRepeats; ++repeat)
        {
            std::vector<float2> actual;
            for(int i = 0; i < dimension; ++i)
            {
                for(int j = 0; j < dimension; ++j)
                {
                    actual.push_back(inverses[repeat * blockSize + i * kSpdMax + j]);
                }
            }
            const double error{relativeError(actual, expected[repeat])};
            ASSERT_TRUE(std::isfinite(error)) << test.name << " d=" << dimension << " repeat " << repeat
                                              << ": non-finite device inverse";
            worst = std::max(worst, error);
        }
        // FP32 input rounding (~6e-8 * ||S||) perturbs a floored eigenvalue
        // (1e-4 * ||S||) by ~6e-4 relative; a 1e-6 floor would leave the
        // between-floors case 2x and the negative cases >= 100x off.
        EXPECT_LE(worst, 5e-3) << test.name << " d=" << dimension;
    }
}

INSTANTIATE_TEST_SUITE_P(PerUeRanks, MlBfwSpdFloor, ::testing::Values(1, 2, 3, 4));

// ---------------------------------------------------------------------------
// Split-precision reconstruction arithmetic (recon_split.cuh)
// ---------------------------------------------------------------------------

// One complex 16x16 tile V = A * Z over a 32-deep inner dimension, A FP16-exact
// (as H is in production) and Z FP32, through the production MMA helpers.
constexpr int kTileM{16};
constexpr int kTileN{16};
constexpr int kTileK{32};

/**
 * One warp: complex 16x16 tile V = A * Z through recon_cmma_tf32, with Z staged
 * by recon_inner_tf32 exactly as pg_phys.cu does. Split selects 2xTF32.
 */
template <bool Split>
__global__ void reconTf32Kernel(const float* ar, const float* ai, const float* zr, const float* zi,
    float* vr, float* vi)
{
    using namespace nvcuda::wmma;
    __shared__ float sZr[kTileK * kTileN], sZi[kTileK * kTileN];
    for(int e = static_cast<int>(threadIdx.x); e < kTileK * kTileN; e += 32)
    {
        // Production stages inner raw when it splits, else rounded to TF32.
        sZr[e] = ml_bfw_1::recon::recon_inner_tf32<Split>(zr[e]);
        sZi[e] = ml_bfw_1::recon::recon_inner_tf32<Split>(zi[e]);
    }
    __syncwarp();
    fragment<accumulator, 16, 16, 8, float> rr, ii, ri, ir;
    fill_fragment(rr, 0.0F);
    fill_fragment(ii, 0.0F);
    fill_fragment(ri, 0.0F);
    fill_fragment(ir, 0.0F);
    for(int kt = 0; kt < kTileK / 8; ++kt)
    {
        fragment<matrix_a, 16, 16, 8, precision::tf32, row_major> fAr, fAi;
        fragment<matrix_b, 16, 16, 8, precision::tf32, row_major> fZr, fZi;
        load_matrix_sync(fAr, ar + kt * 8, kTileK);
        load_matrix_sync(fAi, ai + kt * 8, kTileK);
        load_matrix_sync(fZr, sZr + kt * 8 * kTileN, kTileN);
        load_matrix_sync(fZi, sZi + kt * 8 * kTileN, kTileN);
        ml_bfw_1::recon::recon_cmma_tf32<Split>(rr, ii, ri, ir, fAr, fAi, fZr, fZi);
    }
    for(int e = 0; e < rr.num_elements; ++e)
    {
        rr.x[e] -= ii.x[e];
        ri.x[e] += ir.x[e];
    }
    store_matrix_sync(vr, rr, kTileN, mem_row_major);
    store_matrix_sync(vi, ri, kTileN, mem_row_major);
}

/**
 * One warp: complex 16x16 tile V = A * Z through recon_cmma_fp16, with Z split by
 * recon_split_fp16 into hi/lo planes. Split also accumulates the lo plane (2xFP16);
 * otherwise only the hi plane is used.
 */
template <bool Split>
__global__ void reconFp16Kernel(const float* ar, const float* ai, const float* zr, const float* zi,
    float* vr, float* vi)
{
    using namespace nvcuda::wmma;
    __shared__ __half sAr[kTileM * kTileK], sAi[kTileM * kTileK];
    __shared__ __half sZr[kTileK * kTileN], sZi[kTileK * kTileN];
    __shared__ __half sLr[kTileK * kTileN], sLi[kTileK * kTileN];
    for(int e = static_cast<int>(threadIdx.x); e < kTileM * kTileK; e += 32)
    {
        sAr[e] = __float2half_rn(ar[e]);
        sAi[e] = __float2half_rn(ai[e]);
    }
    for(int e = static_cast<int>(threadIdx.x); e < kTileK * kTileN; e += 32)
    {
        ml_bfw_1::recon::recon_split_fp16(zr[e], sZr[e], sLr[e]);
        ml_bfw_1::recon::recon_split_fp16(zi[e], sZi[e], sLi[e]);
    }
    __syncwarp();
    fragment<accumulator, 16, 16, 16, float> rr, ii, ri, ir;
    fill_fragment(rr, 0.0F);
    fill_fragment(ii, 0.0F);
    fill_fragment(ri, 0.0F);
    fill_fragment(ir, 0.0F);
    for(int kt = 0; kt < kTileK / 16; ++kt)
    {
        fragment<matrix_a, 16, 16, 16, __half, row_major> fAr, fAi;
        fragment<matrix_b, 16, 16, 16, __half, row_major> fZr, fZi;
        load_matrix_sync(fAr, sAr + kt * 16, kTileK);
        load_matrix_sync(fAi, sAi + kt * 16, kTileK);
        load_matrix_sync(fZr, sZr + kt * 16 * kTileN, kTileN);
        load_matrix_sync(fZi, sZi + kt * 16 * kTileN, kTileN);
        ml_bfw_1::recon::recon_cmma_fp16(rr, ii, ri, ir, fAr, fAi, fZr, fZi);
        if constexpr(Split)
        {
            load_matrix_sync(fZr, sLr + kt * 16 * kTileN, kTileN);
            load_matrix_sync(fZi, sLi + kt * 16 * kTileN, kTileN);
            ml_bfw_1::recon::recon_cmma_fp16(rr, ii, ri, ir, fAr, fAi, fZr, fZi);
        }
    }
    for(int e = 0; e < rr.num_elements; ++e)
    {
        rr.x[e] -= ii.x[e];
        ri.x[e] += ir.x[e];
    }
    store_matrix_sync(vr, rr, kTileN, mem_row_major);
    store_matrix_sync(vi, ri, kTileN, mem_row_major);
}

/** Carries a kernel address as a type so one lambda can launch any instantiation. */
template <auto Kernel>
struct KernelTag final
{
    static constexpr auto value{Kernel};
};

/** Which split-precision reconstruction helper a tile test exercises. */
enum class ReconRoute
{
    tf32,
    fp16
};

/** Parameterized by the reconstruction route. */
class MlBfwReconSplit : public ml_bfw_test::QualifiedGpuTest,
                        public ::testing::WithParamInterface<ReconRoute>
{
};

/**
 * The split must bring the tile to FP32-level accuracy against FP64, and the
 * single-pass operand (the pre-v3.6.4 arithmetic) must be measurably worse, so
 * the test fails if either route silently drops its residual term.
 */
TEST_P(MlBfwReconSplit, SplitMatchesFp64AndBeatsSinglePass)
{
    const ReconRoute route{GetParam()};
    std::mt19937 generator{route == ReconRoute::tf32 ? 2401U : 2402U};
    std::normal_distribution<float> normal{0.0F, 1.0F};
    std::vector<float> ar(kTileM * kTileK), ai(kTileM * kTileK), zr(kTileK * kTileN), zi(kTileK * kTileN);
    for(auto* plane : {&ar, &ai})
    {
        for(auto& value : *plane)
        {
            value = __half2float(__float2half_rn(normal(generator)));
        }
    }
    for(auto* plane : {&zr, &zi})
    {
        for(auto& value : *plane)
        {
            value = normal(generator);
        }
    }
    std::vector<std::complex<double>> expected(kTileM * kTileN);
    for(int m = 0; m < kTileM; ++m)
    {
        for(int n = 0; n < kTileN; ++n)
        {
            for(int k = 0; k < kTileK; ++k)
            {
                expected[m * kTileN + n] += cd{ar[m * kTileK + k], ai[m * kTileK + k]}
                    * cd{zr[k * kTileN + n], zi[k * kTileN + n]};
            }
        }
    }
    DeviceBuffer<float> dAr{ar}, dAi{ai}, dZr{zr}, dZi{zi};
    const auto measure = [&](const bool split)
    {
        DeviceBuffer<float> vr{static_cast<std::size_t>(kTileM * kTileN)};
        DeviceBuffer<float> vi{static_cast<std::size_t>(kTileM * kTileN)};
        const dim3 grid{1}, block{32};
        const auto launch = [&](auto kernel)
        {
            return ml_bfw_1::launch_kernel<decltype(kernel)::value>(grid, block, 0, stream_, dAr.get(),
                dAi.get(), dZr.get(), dZi.get(), vr.get(), vi.get());
        };
        if(route == ReconRoute::tf32)
        {
            checkCuda(split ? launch(KernelTag<reconTf32Kernel<true>>{})
                            : launch(KernelTag<reconTf32Kernel<false>>{}));
        }
        else
        {
            checkCuda(split ? launch(KernelTag<reconFp16Kernel<true>>{})
                            : launch(KernelTag<reconFp16Kernel<false>>{}));
        }
        checkCuda(cuStreamSynchronize(stream_));
        const auto real{vr.download()};
        const auto imaginary{vi.download()};
        std::vector<float2> actual(real.size());
        for(std::size_t index = 0; index < real.size(); ++index)
        {
            actual[index] = make_float2(real[index], imaginary[index]);
        }
        return relativeError(actual, expected);
    };
    const double split{measure(true)};
    const double single{measure(false)};
    RecordProperty("split_relative_l2", scientific(split));
    RecordProperty("single_relative_l2", scientific(single));
    EXPECT_LE(split, ML_BFW_TEST_SPLIT_BOUND);
    EXPECT_GE(single, 10.0 * split) << "single-pass " << single << " vs split " << split;
}

INSTANTIATE_TEST_SUITE_P(BothRoutes, MlBfwReconSplit, ::testing::Values(ReconRoute::tf32, ReconRoute::fp16));

// ---------------------------------------------------------------------------
// Rank-2 Physics reconstruction around the batch-256 route switch (pg_phys.cu)
// ---------------------------------------------------------------------------

/** One Physics run: K bucket and batch size. */
struct ReconstructionCase final
{
    int bucket{};
    int batch{};
};

/** Parameterized by bucket and batch around the batch-256 route switch. */
class MlBfwSplitReconstruction : public ml_bfw_test::QualifiedGpuTest,
                                 public ::testing::WithParamInterface<ReconstructionCase>
{
};

/**
 * Either side of the batch-256 switch (split TF32 below, 2xFP16 hi/lo planes at
 * K32 and above) must match the FP32 scalar reconstruction to FP32 accuracy.
 * Measured ~2e-7 with the split and ~2.5e-4 with a single-pass TF32/FP16 inner
 * operand, so the bound fails if either route drops its residual term.
 */
TEST_P(MlBfwSplitReconstruction, TensorRouteMatchesFp32Scalar)
{
    // Plain locals, not a structured binding: the run lambda captures them and the
    // CUDA sources build as C++17, where capturing a structured binding is ill-formed.
    const int bucket{GetParam().bucket};
    const int batch{GetParam().batch};
    constexpr int dMax{4};
    const int ues{bucket / 2};
    const auto elements{static_cast<std::size_t>(batch) * kAntennas * bucket};
    std::vector<float2> channels(elements);
    std::mt19937 generator{static_cast<unsigned>(bucket * 1000 + batch)};
    std::normal_distribution<float> normal{0.0F, 0.5F};
    // Exactly representable in FP16, as the production H is FP16-origin.
    for(auto& value : channels)
    {
        value = make_float2(__half2float(__float2half_rn(normal(generator))),
            __half2float(__float2half_rn(normal(generator))));
    }
    const auto padded{static_cast<std::size_t>(batch) * ues * dMax * dMax};
    std::vector<float2> s0(padded), t0(padded);
    for(std::size_t index = 0; index < padded; ++index)
    {
        const bool diagonal{index % 16 / 4 == index % 4};
        s0[index] = make_float2(diagonal ? 1.0F : 0.01F, 0.0F);
        t0[index] = make_float2(diagonal ? 0.2F + static_cast<float>(index % 7) * 0.01F : 0.005F, 0.0F);
    }
    DeviceBuffer<float2> h{channels};
    DeviceBuffer<float2> q{static_cast<std::size_t>(batch) * bucket * bucket};
    DeviceBuffer<float2> baselineS{s0};
    DeviceBuffer<float2> baselineT{t0};
    DeviceBuffer<__half> raw{std::vector<__half>(3 * padded, __float2half(0.001F))};
    DeviceBuffer<__half> mu{std::vector<__half>(static_cast<std::size_t>(batch), __float2half(0.1F))};
    // High-SNR channel energy: the regime where the stage-1 chain amplifies
    // reconstruction rounding most.
    DeviceBuffer<float> energy{std::vector<float>(static_cast<std::size_t>(batch), 316.0F)};
    DeviceBuffer<float> realScratch{elements};
    DeviceBuffer<float> imaginaryScratch{elements};
    DeviceBuffer<float2> tensor{elements};
    DeviceBuffer<float2> scalar{elements};
    pg::gram(bucket, h.get(), q.get(), batch, stream_);
    checkCuda(ml_bfw_1::consume_launch_error());
    // The scalar specialization is selected only when Vre/Vim are omitted;
    // supplying them would keep the reference on a WMMA reconstruction.
    const auto run = [&](const bool tf32, const DeviceBuffer<float2>& output)
    {
        pg::phys_fused(devicePolicy_, bucket, h.get(), q.get(), raw.get(), baselineS.get(),
            baselineT.get(), mu.get(), energy.get(), dMax, output.get(), nullptr, batch, stream_,
            tf32 ? realScratch.get() : nullptr, tf32 ? imaginaryScratch.get() : nullptr, tf32, false,
            nullptr, ues, batch);
        checkCuda(ml_bfw_1::consume_launch_error());
        checkCuda(cuStreamSynchronize(stream_));
    };
    run(true, tensor);
    run(false, scalar);
    const auto actual{tensor.download()};
    const auto reference{scalar.download()};
    std::vector<std::complex<float>> expected(elements);
    for(std::size_t index = 0; index < elements; ++index)
    {
        ASSERT_TRUE(std::isfinite(actual[index].x) && std::isfinite(actual[index].y)) << index;
        expected[index] = {reference[index].x, reference[index].y};
    }
    const double error{relativeError(actual, expected)};
    RecordProperty("relative_l2", scientific(error));
    EXPECT_LE(error, 5e-6) << "K" << bucket << " batch " << batch;
}

INSTANTIATE_TEST_SUITE_P(RouteBoundary, MlBfwSplitReconstruction, ::testing::Values(ReconstructionCase{.bucket = 16, .batch = 255}, ReconstructionCase{.bucket = 16, .batch = 256}, ReconstructionCase{.bucket = 32, .batch = 255}, ReconstructionCase{.bucket = 32, .batch = 256}));

// ---------------------------------------------------------------------------
// rZF solve scratch precision (rzf_chol.h, ML_BFW_RZF_ZS_FP16)
// ---------------------------------------------------------------------------

/** FP64 rZF: V[n,:] = conj(A^-1 h_n) with A = sum_n h_n h_n^H + lam I, then the
 *  per-column and total-power normalization of rzf_forward_chol. */
std::vector<cd> rzfReference(const std::vector<float2>& channel, const int k)
{
    std::vector<cd> h(channel.size());
    double frobenius{};
    for(std::size_t index = 0; index < h.size(); ++index)
    {
        h[index] = cd{channel[index].x, channel[index].y};
        frobenius += std::norm(h[index]);
    }
#if defined(ML_BFW_RZF_LAMBDA_C)
    const double lambda{static_cast<double>(ML_BFW_RZF_LAMBDA_C) * k};
    static_cast<void>(frobenius);
#else
    const double lambda{0.5 * k / (frobenius + 1e-10)};
#endif
    std::vector<cd> a(static_cast<std::size_t>(k * k));
    for(int n = 0; n < kAntennas; ++n)
    {
        for(int i = 0; i < k; ++i)
        {
            for(int j = 0; j < k; ++j)
            {
                a[i * k + j] += h[n * k + i] * std::conj(h[n * k + j]);
            }
        }
    }
    for(int i = 0; i < k; ++i)
    {
        a[i * k + i] += lambda;
    }
    // Gauss-Jordan on [A | H^T]; A is HPD, so no pivoting is needed.
    std::vector<cd> y(static_cast<std::size_t>(k * kAntennas));
    for(int i = 0; i < k; ++i)
    {
        for(int n = 0; n < kAntennas; ++n)
        {
            y[i * kAntennas + n] = h[n * k + i];
        }
    }
    for(int pivot = 0; pivot < k; ++pivot)
    {
        const cd inverse{1.0 / a[pivot * k + pivot]};
        for(int j = 0; j < k; ++j)
        {
            a[pivot * k + j] *= inverse;
        }
        for(int n = 0; n < kAntennas; ++n)
        {
            y[pivot * kAntennas + n] *= inverse;
        }
        for(int row = 0; row < k; ++row)
        {
            if(row == pivot)
            {
                continue;
            }
            const cd factor{a[row * k + pivot]};
            for(int j = 0; j < k; ++j)
            {
                a[row * k + j] -= factor * a[pivot * k + j];
            }
            for(int n = 0; n < kAntennas; ++n)
            {
                y[row * kAntennas + n] -= factor * y[pivot * kAntennas + n];
            }
        }
    }
    std::vector<cd> v(static_cast<std::size_t>(kAntennas * k));
    for(int column = 0; column < k; ++column)
    {
        double norm{};
        for(int n = 0; n < kAntennas; ++n)
        {
            norm += std::norm(y[column * kAntennas + n]);
        }
        // Each column carries 1/K of the unit total power.
        const double scale{1.0 / std::sqrt(static_cast<double>(k) * norm)};
        for(int n = 0; n < kAntennas; ++n)
        {
            v[n * k + column] = std::conj(y[column * kAntennas + n]) * scale;
        }
    }
    return v;
}

/** Parameterized by the K32 batch size (route selection follows batch). */
class MlBfwRzfScratch : public ml_bfw_test::QualifiedGpuTest,
                        public ::testing::WithParamInterface<int>
{
};

/**
 * K32 at batch >= 256 is the only route whose solve scratch is FP16 by default.
 * The FP32 override must bring it to the FP32 accuracy of the batch-136 route;
 * the default must stay within the documented ~1e-3 FP16 scratch error.
 */
TEST_P(MlBfwRzfScratch, MatchesFp64Reference)
{
    constexpr int k{32};
    const int batch{GetParam()};
    const auto perSample{static_cast<std::size_t>(kAntennas * k)};
    std::vector<float2> channels(static_cast<std::size_t>(batch) * perSample);
    std::mt19937 generator{static_cast<unsigned>(31337 + batch)};
    std::normal_distribution<float> normal{0.0F, 0.7F};
    for(auto& value : channels)
    {
        value = make_float2(__half2float(__float2half_rn(normal(generator))),
            __half2float(__float2half_rn(normal(generator))));
    }
    DeviceBuffer<float2> h{channels};
    DeviceBuffer<float2> v{channels.size()};
    pg::rzf(k, h.get(), v.get(), batch, stream_);
    checkCuda(ml_bfw_1::consume_launch_error());
    checkCuda(cuStreamSynchronize(stream_));
    const auto result{v.download()};
    double worst{};
    // Every 17th sample keeps the FP64 reference cheap while covering all CTAs' shapes.
    for(int sample = 0; sample < batch; sample += 17)
    {
        const std::vector<float2> channel(channels.begin() + sample * perSample,
            channels.begin() + (sample + 1) * perSample);
        const std::vector<float2> actual(result.begin() + sample * perSample,
            result.begin() + (sample + 1) * perSample);
        const double error{relativeError(actual, rzfReference(channel, k))};
        ASSERT_TRUE(std::isfinite(error)) << "batch " << batch << " sample " << sample
                                          << ": non-finite rZF output";
        worst = std::max(worst, error);
    }
    RecordProperty("worst_relative_l2", scientific(worst));
    const bool halfScratch{ML_BFW_RZF_ZS_FP16 != 0 && batch >= 256};
    EXPECT_LE(worst, halfScratch ? 1.5e-3 : 1e-5) << "batch " << batch
                                                  << (halfScratch ? " (FP16 scratch)" : " (FP32 scratch)");
}

INSTANTIATE_TEST_SUITE_P(K32, MlBfwRzfScratch, ::testing::Values(136, 256, 408));

} // namespace
