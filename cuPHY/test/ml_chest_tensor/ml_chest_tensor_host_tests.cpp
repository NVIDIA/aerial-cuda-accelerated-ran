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

#include "tensor.hpp"
#include "staging_buffer.h"
#include "dataflow.hpp"

#include <array>
#include <cstdint>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

namespace {

using SingletonViewLayout = mlbased_core::Layout<1, 4>;
using WiderTensorLayout = mlbased_core::Layout<3, 4>;
using NoExpandLayout = decltype(
    mlbased_core::detail::right_align_layout<SingletonViewLayout, WiderTensorLayout, false>());
using SplitSourceLayout = mlbased_core::Layout<12>;
using SplitSourcePerm = SplitSourceLayout::ParentT;
using SplitSourceRoot = SplitSourcePerm::ParentT;
using NormalizedSplitRoot = decltype(SplitSourceRoot::split<-1, 3>());

static_assert(NoExpandLayout::extent(0) == 1,
              "right_align_layout must preserve Expand=false across recursive dimensions");
static_assert(NormalizedSplitRoot::extent(0) == 3);
static_assert(NormalizedSplitRoot::extent(1) == 4);
static_assert(NormalizedSplitRoot::size() == SplitSourceRoot::size(),
              "SplitNode::split must preserve the source layout size");

using PermutedSplit = decltype(mlbased_core::Layout<2, 12>{}.split<1, 3>().permute<1, 2, 0>());
using FlattenedPermutedSplit = decltype(PermutedSplit::flatten<0>());
static_assert(FlattenedPermutedSplit::extent(0) == 12);
static_assert(FlattenedPermutedSplit::extent(1) == 2);
using OtherPermutedSplit = decltype(mlbased_core::Layout<12, 2>{}.split<0, 3>().permute<2, 0, 1>());
using OtherFlattenedSplit = decltype(OtherPermutedSplit::flatten<1>());
static_assert(OtherFlattenedSplit::extent(0) == 2);
static_assert(OtherFlattenedSplit::extent(1) == 12);

using HalfMatrix = mlbased_core::MMAMatrix<mlbased_core::DType::F16, mlbased_core::MatrixLayout::A>;
static_assert(alignof(HalfMatrix) >= 16);
static_assert(sizeof(HalfMatrix) % 16 == 0);

template <mlbased_core::DType Type, mlbased_core::MatrixLayout Layout>
constexpr bool matrixElementCountMatchesStorage()
{
    using Matrix = mlbased_core::MMAMatrix<Type, Layout>;
    return Matrix::num_elements() == Matrix::ROWS * Matrix::COLS
        && Matrix::num_elements() == Matrix::dwords() * mlbased_core::num_packed_elements(Type);
}

static_assert(matrixElementCountMatchesStorage<mlbased_core::DType::F32, mlbased_core::MatrixLayout::A>());
static_assert(matrixElementCountMatchesStorage<mlbased_core::DType::F32, mlbased_core::MatrixLayout::B>());
static_assert(matrixElementCountMatchesStorage<mlbased_core::DType::F16, mlbased_core::MatrixLayout::A>());
static_assert(matrixElementCountMatchesStorage<mlbased_core::DType::F16, mlbased_core::MatrixLayout::B>());
static_assert(matrixElementCountMatchesStorage<mlbased_core::DType::F8, mlbased_core::MatrixLayout::A>());
static_assert(matrixElementCountMatchesStorage<mlbased_core::DType::F8, mlbased_core::MatrixLayout::B>());
static_assert(mlbased_core::detail::transfer_bytes_v<16> == 16U);
static_assert(mlbased_core::detail::transfer_bytes_v<std::numeric_limits<unsigned>::max()>
              == std::numeric_limits<unsigned>::max());

TEST(MlChestTensorHostTest, Fp8AllCodesMatchE4m3ValuesAndRoundTrip)
{
    // Positive E4M3 values in code order; the sign bit supplies the other 128 codes.
    constexpr std::array<float, 128> positive{
        0, .001953125F, .00390625F, .005859375F, .0078125F, .009765625F, .01171875F, .013671875F,
        .015625F, .017578125F, .01953125F, .021484375F, .0234375F, .025390625F, .02734375F, .029296875F,
        .03125F, .03515625F, .0390625F, .04296875F, .046875F, .05078125F, .0546875F, .05859375F,
        .0625F, .0703125F, .078125F, .0859375F, .09375F, .1015625F, .109375F, .1171875F,
        .125F, .140625F, .15625F, .171875F, .1875F, .203125F, .21875F, .234375F,
        .25F, .28125F, .3125F, .34375F, .375F, .40625F, .4375F, .46875F,
        .5F, .5625F, .625F, .6875F, .75F, .8125F, .875F, .9375F,
        1, 1.125F, 1.25F, 1.375F, 1.5F, 1.625F, 1.75F, 1.875F,
        2, 2.25F, 2.5F, 2.75F, 3, 3.25F, 3.5F, 3.75F,
        4, 4.5F, 5, 5.5F, 6, 6.5F, 7, 7.5F,
        8, 9, 10, 11, 12, 13, 14, 15,
        16, 18, 20, 22, 24, 26, 28, 30,
        32, 36, 40, 44, 48, 52, 56, 60,
        64, 72, 80, 88, 96, 104, 112, 120,
        128, 144, 160, 176, 192, 208, 224, 240,
        256, 288, 320, 352, 384, 416, 448, std::numeric_limits<float>::quiet_NaN()};
    for (unsigned code = 0; code < 256; ++code) {
        SCOPED_TRACE(code);
        const auto byte = static_cast<uint8_t>(code);
        const float decoded = mlbased_core::detail::fp8_e4m3_to_float(byte);
        if ((code & 0x7FU) == 0x7FU) {
            EXPECT_TRUE(std::isnan(decoded));
            EXPECT_EQ(0x7FU, mlbased_core::detail::float_to_fp8_e4m3(decoded));
        } else {
            const float expected = (code & 0x80U) != 0 ? -positive[code & 0x7FU] : positive[code];
            EXPECT_EQ(mlbased_core::bitcast<uint32_t>(expected), mlbased_core::bitcast<uint32_t>(decoded));
            EXPECT_EQ(byte, mlbased_core::detail::float_to_fp8_e4m3(decoded));
        }
    }
    EXPECT_EQ(0x7EU, mlbased_core::detail::float_to_fp8_e4m3(std::numeric_limits<float>::infinity()));
    EXPECT_EQ(0xFEU, mlbased_core::detail::float_to_fp8_e4m3(-std::numeric_limits<float>::infinity()));
    EXPECT_EQ(0x7FU, mlbased_core::detail::float_to_fp8_e4m3(std::numeric_limits<float>::signaling_NaN()));
}

TEST(MlChestTensorHostTest, MatrixElementCountUsesUnpackedExtentsOnce)
{
    EXPECT_EQ(256, HalfMatrix::num_elements());
    EXPECT_EQ(512, mlbased_core::MMAMatrixA<mlbased_core::DType::F8>::num_elements());
    EXPECT_EQ(512, mlbased_core::MMAMatrixB<mlbased_core::DType::F8>::num_elements());
}

/**
 * Check packed element windows, invalid boundaries and unchanged row windows.
 * @tparam Type Element type whose packing factor is exercised.
 */
template <mlbased_core::DType Type>
void checkRankOneWindows()
{
    using namespace mlbased_core;
    constexpr int kPacked = num_packed_elements(Type);
    std::array<uint, 12> words{};
    const TensorViewWr<Type, 1> writer{words.data(), {12 * kPacked}};
    for (int i = 0; i < 12 * kPacked; ++i) writer.set_elem({i}, static_cast<float>(i % 12 + 1));
    const TensorViewRd<Type, 1, OOBRd<OutOfBoundsPolicyRd::Clamp>> view{words.data(), {12 * kPacked}};
    const auto window = view.window(2 * kPacked, 4 * kPacked);
    EXPECT_EQ(words.data() + 2, window.data());
    EXPECT_EQ(4 * kPacked, window.extent(0));
    EXPECT_EQ(4 * sizeof(uint), window.size());
    for (int i = 0; i < 4 * kPacked; ++i) {
        EXPECT_FLOAT_EQ(view.get_elem({2 * kPacked + i}), window.get_elem({i}));
    }
    for (int i = 0; i < 4; ++i) EXPECT_EQ(words[static_cast<size_t>(2 + i)], window.load_from({i * kPacked}));
    EXPECT_FLOAT_EQ(view.get_elem({2 * kPacked}), window.get_elem({-1}));
    EXPECT_FLOAT_EQ(view.get_elem({6 * kPacked - 1}), window.get_elem({4 * kPacked}));

    const auto nested = window.window(kPacked, 2 * kPacked);
    EXPECT_EQ(words.data() + 3, nested.data());
    EXPECT_EQ(words[3], nested.load_from({0}));
    EXPECT_EQ(words[4], nested.load_from({kPacked}));
    EXPECT_EQ(words.data(), view.window(0, 12 * kPacked).data());
    EXPECT_EQ(words.data() + 11, view.window(11 * kPacked, kPacked).data());

    const auto before = words;
    const auto writable = writer.window(2 * kPacked, 4 * kPacked).window(kPacked, 2 * kPacked);
    EXPECT_EQ(words.data() + 3, writable.data());
    for (int i = 0; i < 2 * kPacked; ++i) writable.set_elem({i}, -2.0F);
    for (int i = 0; i < 12 * kPacked; ++i) {
        const float expected = i >= 3 * kPacked && i < 5 * kPacked ? -2.0F : static_cast<float>(i % 12 + 1);
        EXPECT_FLOAT_EQ(expected, view.get_elem({i}));
    }
    for (size_t i = 0; i < words.size(); ++i) {
        if (i < 3 || i >= 5) {
            EXPECT_EQ(before[i], words[i]);
        }
    }

    EXPECT_THROW(view.window(0, 0), std::invalid_argument);
    EXPECT_THROW(writer.window(0, -kPacked), std::invalid_argument);
    for (int remainder = 1; remainder < kPacked; ++remainder) {
        SCOPED_TRACE(remainder);
        const size_t misalignedStart = static_cast<size_t>(2 * kPacked + remainder);
        EXPECT_THROW(view.window(misalignedStart, 4 * kPacked), std::invalid_argument);
        EXPECT_THROW(writer.window(misalignedStart, 4 * kPacked), std::invalid_argument);
        EXPECT_THROW(view.window(2 * kPacked, 4 * kPacked + remainder), std::invalid_argument);
        EXPECT_THROW(writer.window(2 * kPacked, 4 * kPacked + remainder), std::invalid_argument);
    }

    // A rank-two start counts rows, so start=1 remains valid for every packing factor.
    const TensorViewRd<Type, 2> rows{words.data(), {3, 4 * kPacked}};
    const auto row = rows.window(1, 1);
    EXPECT_EQ(words.data() + 4, row.data());
    EXPECT_EQ(1, row.extent(0));
    EXPECT_EQ(4 * kPacked, row.extent(1));
    EXPECT_EQ(4 * sizeof(uint), row.size());
    for (int i = 0; i < 4 * kPacked; ++i) EXPECT_FLOAT_EQ(rows.get_elem({1, i}), row.get_elem({0, i}));
}

TEST(MlChestTensorHostTest, RankOneWindowsUsePackedElementOffsetsAndPreserveRowWindows)
{
    checkRankOneWindows<mlbased_core::DType::F32>();
    checkRankOneWindows<mlbased_core::DType::F16>();
    checkRankOneWindows<mlbased_core::DType::F8>();
}

template <mlbased_core::DType Type, mlbased_core::OutOfBoundsPolicyRd Policy>
void checkReadAccessParity()
{
    using namespace mlbased_core;
    static_assert(num_packed_elements(Type) > 0);
    std::array<uint, size_t{24} / static_cast<size_t>(num_packed_elements(Type))> words{};
    const TensorViewWr<Type, 2> writer{words.data(), {3, 8}};
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 8; ++col) writer.set_elem({row, col}, static_cast<float>(row * 4 + col + 1));
    const TensorViewRd<Type, 2, OOBRd<Policy, Policy>> view{words.data(), {3, 8}};
    constexpr std::array<int, 7> rows{-9, -1, 0, 2, 3, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()};
    constexpr std::array<float, 7> mirror{5, 5, 1, 9, 5, 1, 5};
    constexpr std::array<float, 7> clamp{1, 1, 1, 9, 9, 1, 9};
    constexpr std::array<float, 7> zero{0, 0, 1, 9, 0, 0, 0};
    for (size_t i = 0; i < rows.size(); ++i) {
        SCOPED_TRACE(rows[i]);
        const float expected = Policy == OutOfBoundsPolicyRd::Mirror ? mirror[i]
            : Policy == OutOfBoundsPolicyRd::Clamp ? clamp[i] : zero[i];
        const IVec<2> coord{rows[i], 0};
        using Word = std::conditional_t<Type == DType::F16, half2, uint>;
        EXPECT_FLOAT_EQ(expected, view.get_elem(coord));
        for (const auto word : {view.load_from(coord), bitcast<uint>(view.template load_vec<Word>(coord)),
                                view.load_with(coord, view_ld::Plain<uint>{}),
                                bitcast<uint>(view.load_with(coord, view_ld::ReadOnly<Word>{}))}) {
            EXPECT_FLOAT_EQ(expected, view.unpack_elem(word, 0));
        }
        const TensorViewRd<Type, 2, OOBRd<Policy, Policy>> singleton{words.data(), {1, 8}};
        EXPECT_FLOAT_EQ(1, singleton.get_elem(coord));
        EXPECT_FLOAT_EQ(1, singleton.unpack_elem(singleton.load_from(coord), 0));
        EXPECT_FLOAT_EQ(1, singleton.unpack_elem(singleton.template load_vec<uint>(coord), 0));
    }
}

template <mlbased_core::DType Type>
void checkReadAccessPolicies()
{
    checkReadAccessParity<Type, mlbased_core::OutOfBoundsPolicyRd::Mirror>();
    checkReadAccessParity<Type, mlbased_core::OutOfBoundsPolicyRd::Clamp>();
    checkReadAccessParity<Type, mlbased_core::OutOfBoundsPolicyRd::Zero>();
}

template <mlbased_core::DType Type>
void checkSingletonNoneBroadcast()
{
    using namespace mlbased_core;
    alignas(16) std::array<uint, 4> words{0x3F803C00U, 2U, 3U, 4U};
    const TensorViewRd<Type, 2> view{words.data(), {1, 4 * num_packed_elements(Type)}};
    for (const int row : {-7, 1, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()}) {
        const IVec<2> coord{row, 0};
        EXPECT_EQ(words.data(), view.resolve(coord));
        EXPECT_EQ(words[0], view.load_from(coord));
        EXPECT_EQ(words[0], view.template load_vec<uint>(coord));
        const auto value = view.template load_vec<uint4>(coord);
        EXPECT_EQ(words[0], value.x);
        EXPECT_EQ(words[3], value.w);
        EXPECT_EQ(words[0], view.load_with(coord, view_ld::Plain<uint>{}));
        EXPECT_EQ(words[0], view.load_with(coord, view_ld::ReadOnly<uint>{}));
    }
}

TEST(MlChestTensorHostTest, NonePolicyBroadcastsSingletonsAcrossReadForms)
{
    checkSingletonNoneBroadcast<mlbased_core::DType::F32>();
    checkSingletonNoneBroadcast<mlbased_core::DType::F16>();
    checkSingletonNoneBroadcast<mlbased_core::DType::F8>();
    const uint word = mlbased_core::bitcast<uint>(3.0F);
    const mlbased_core::TensorViewRd<mlbased_core::DType::F32, 1> singleton{&word, {1}};
    const auto value = singleton.load_vec<uint4>({-3});
    EXPECT_EQ(word, value.x);
    EXPECT_EQ(word, value.y);
    EXPECT_EQ(word, value.z);
    EXPECT_EQ(word, value.w);
}

template <mlbased_core::DType Type, mlbased_core::OutOfBoundsPolicyRd Policy, size_t Count>
void checkPartialVectorRead(const std::array<float, Count>& expected)
{
    using namespace mlbased_core;
    constexpr int kPacked = num_packed_elements(Type);
    static_assert(Count == 4 * kPacked);
    alignas(16) std::array<uint, 16> words{};
    const TensorViewWr<Type, 2> fill{words.data(), {2, 8 * kPacked}};
    for (int i = 0; i < 16 * kPacked; ++i) fill.set_elem({i / (8 * kPacked), i % (8 * kPacked)}, static_cast<float>(i % (6 * kPacked) + 1));
    const TensorViewRd<Type, 2, OOBRd<OutOfBoundsPolicyRd::None, Policy>> view{words.data(), {2, 6 * kPacked}};
    for (const int row : {0, 1}) {
        SCOPED_TRACE(row);
        const IVec<2> coord{row, 4 * kPacked};
        for (const auto value : {view.template load_vec<uint4>(coord),
                view.load_with(coord, view_ld::Plain<uint4>{}),
                view.load_with(coord, view_ld::ReadOnly<uint4>{})}) {
            const std::array<uint, 4> packed{value.x, value.y, value.z, value.w};
            for (size_t i = 0; i < Count; ++i) {
                EXPECT_FLOAT_EQ(expected[i], view.unpack_elem(packed[i / kPacked], static_cast<int>(i % kPacked)));
            }
        }
    }
    bool called = false;
    static_cast<void>(view.load_with({0, 0}, [&](const uint* p) {
        called = true;
        return view_ld::Plain<uint4>{}(p);
    }));
    EXPECT_TRUE(called);   // Interior transfers retain the caller-selected vector instruction.
}

template <mlbased_core::DType Type>
void checkPartialVectorStore()
{
    using namespace mlbased_core;
    constexpr int kPacked = num_packed_elements(Type);
    alignas(16) std::array<uint, 16> words{};
    for (size_t i = 0; i < words.size(); ++i) words[i] = 0x12340000U + static_cast<uint>(i);
    const auto original = words;
    const uint4 value = make_uint4(0x80000000U, 0x7FC01234U, 0x7E427E42U, 0x7F7F7F7FU);
    const TensorViewWr<Type, 2, OOBWr<OutOfBoundsPolicyWr::Mask, OutOfBoundsPolicyWr::Mask>> view{words.data(), {2, 6 * kPacked}};
    view.store_vec({0, 4 * kPacked}, value);
    view.store_vec({1, 4 * kPacked}, value);
    EXPECT_EQ(value.x, words[4]);
    EXPECT_EQ(value.y, words[5]);
    EXPECT_EQ(value.x, words[10]);
    EXPECT_EQ(value.y, words[11]);
    for (const size_t i : {0U, 3U, 6U, 7U, 9U, 12U, 13U, 15U}) EXPECT_EQ(original[i], words[i]);
    const auto masked = words;
    view.store_vec({-1, 4 * kPacked}, value);
    view.store_vec({2, 4 * kPacked}, value);
    view.store_vec({0, 6 * kPacked}, value);
    EXPECT_EQ(masked, words);
    view.store_vec({0, 0}, value);
    EXPECT_EQ(value.w, words[3]);
    const TensorViewWr<Type, 2> unchecked{words.data(), {2, 6 * kPacked}};
    unchecked.store_vec({1, 4 * kPacked}, value);
    EXPECT_EQ(value.z, words[12]);
    EXPECT_EQ(value.w, words[13]);
    words = original;
    view.store_vec({0, -2 * kPacked}, value);
    EXPECT_EQ(value.z, words[0]);
    EXPECT_EQ(value.w, words[1]);
    EXPECT_EQ(original[2], words[2]);
    const auto negativeTail = words;
    view.store_vec({0, std::numeric_limits<int>::min()}, value);
    constexpr int kLastAligned = std::numeric_limits<int>::max() - std::numeric_limits<int>::max() % kPacked;
    view.store_vec({0, kLastAligned}, value);
    EXPECT_EQ(negativeTail, words);
}

TEST(MlChestTensorHostTest, PartialVectorSpansApplyElementPoliciesWithoutCrossingRows)
{
    using namespace mlbased_core;
    checkPartialVectorRead<DType::F32, OutOfBoundsPolicyRd::Clamp>(std::array<float, 4>{5, 6, 6, 6});
    checkPartialVectorRead<DType::F32, OutOfBoundsPolicyRd::Mirror>(std::array<float, 4>{5, 6, 5, 4});
    checkPartialVectorRead<DType::F32, OutOfBoundsPolicyRd::Zero>(std::array<float, 4>{5, 6, 0, 0});
    checkPartialVectorRead<DType::F32, OutOfBoundsPolicyRd::None>(std::array<float, 4>{5, 6, 1, 2});
    checkPartialVectorRead<DType::F16, OutOfBoundsPolicyRd::Clamp>(std::array<float, 8>{9, 10, 11, 12, 12, 12, 12, 12});
    checkPartialVectorRead<DType::F16, OutOfBoundsPolicyRd::Mirror>(std::array<float, 8>{9, 10, 11, 12, 11, 10, 9, 8});
    checkPartialVectorRead<DType::F16, OutOfBoundsPolicyRd::Zero>(std::array<float, 8>{9, 10, 11, 12, 0, 0, 0, 0});
    checkPartialVectorRead<DType::F16, OutOfBoundsPolicyRd::None>(std::array<float, 8>{9, 10, 11, 12, 1, 2, 3, 4});
    checkPartialVectorRead<DType::F8, OutOfBoundsPolicyRd::Clamp>(std::array<float, 16>{16, 18, 20, 20, 20, 22, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24});
    checkPartialVectorRead<DType::F8, OutOfBoundsPolicyRd::Mirror>(std::array<float, 16>{16, 18, 20, 20, 20, 22, 24, 24, 24, 22, 20, 20, 20, 18, 16, 16});
    checkPartialVectorRead<DType::F8, OutOfBoundsPolicyRd::Zero>(std::array<float, 16>{16, 18, 20, 20, 20, 22, 24, 24, 0, 0, 0, 0, 0, 0, 0, 0});
    checkPartialVectorRead<DType::F8, OutOfBoundsPolicyRd::None>(std::array<float, 16>{16, 18, 20, 20, 20, 22, 24, 24, 1, 2, 3, 4, 5, 6, 7, 8});
    checkPartialVectorStore<DType::F32>();
    checkPartialVectorStore<DType::F16>();
    checkPartialVectorStore<DType::F8>();
}

TEST(MlChestTensorHostTest, VectorBoundaryCoordinatesDoNotOverflowOrShiftValidOrigins)
{
    using namespace mlbased_core;
    alignas(16) const std::array<uint, 8> words{bitcast<uint>(1.0F), bitcast<uint>(2.0F),
        bitcast<uint>(3.0F), bitcast<uint>(4.0F), bitcast<uint>(5.0F), bitcast<uint>(6.0F), 0U, 0U};
    const TensorViewRd<DType::F32, 1, OOBRd<OutOfBoundsPolicyRd::Mirror>> mirror{words.data(), {6}};
    const TensorViewRd<DType::F32, 1, OOBRd<OutOfBoundsPolicyRd::Clamp>> clamp{words.data(), {6}};
    const TensorViewRd<DType::F32, 1, OOBRd<OutOfBoundsPolicyRd::Zero>> zero{words.data(), {6}};
    const auto check = [](uint4 value, const std::array<float, 4>& expected) {
        const std::array<uint, 4> packed{value.x, value.y, value.z, value.w};
        for (size_t i = 0; i < packed.size(); ++i) EXPECT_FLOAT_EQ(expected[i], bitcast<float>(packed[i]));
    };
    check(mirror.load_vec<uint4>({-2}), {3, 2, 1, 2});
    check(clamp.load_vec<uint4>({-2}), {1, 1, 1, 2});
    check(zero.load_vec<uint4>({-2}), {0, 0, 1, 2});
    check(mirror.load_vec<uint4>({std::numeric_limits<int>::max()}), {4, 3, 2, 1});
    check(mirror.load_vec<uint4>({std::numeric_limits<int>::min()}), {3, 4, 5, 6});
    check(clamp.load_vec<uint4>({std::numeric_limits<int>::max()}), {6, 6, 6, 6});
    check(zero.load_vec<uint4>({std::numeric_limits<int>::max()}), {0, 0, 0, 0});
    alignas(16) const std::array<uint, 8> bits{1U, 2U, 3U, 4U, 0x80000000U, 0x7FC01234U, 5U, 6U};
    const TensorViewRd<DType::F32, 1, OOBRd<OutOfBoundsPolicyRd::Zero>> raw{bits.data(), {6}};
    const auto tail = raw.load_vec<uint4>({4});
    EXPECT_EQ(bits[4], tail.x);
    EXPECT_EQ(bits[5], tail.y);
    EXPECT_EQ(0U, tail.z);
    EXPECT_EQ(0U, tail.w);
    const TensorViewRd<DType::F16, 1> unchecked{bits.data() + 4, {4}};
    const auto before = unchecked.load_vec<uint2>({-5});
    EXPECT_EQ(bits[2], before.x);
    EXPECT_EQ(bits[3], before.y);
}

TEST(MlChestTensorHostTest, ScalarPackedVectorAndCustomLoadsSharePolicies)
{
    checkReadAccessPolicies<mlbased_core::DType::F32>();
    checkReadAccessPolicies<mlbased_core::DType::F16>();
    checkReadAccessPolicies<mlbased_core::DType::F8>();
    using namespace mlbased_core;
    const std::array<uint, 4> words{bitcast<uint>(1.0F), bitcast<uint>(2.0F), bitcast<uint>(3.0F), bitcast<uint>(4.0F)};
    const TensorViewRd<DType::F32, 2, OOBRd<OutOfBoundsPolicyRd::Mirror, OutOfBoundsPolicyRd::Mirror>> mirror{words.data(), {1, 4}};
    for (const auto& probe : std::array<std::pair<int, float>, 4>{{{-1, 2}, {4, 3},
            {std::numeric_limits<int>::min(), 3}, {std::numeric_limits<int>::max(), 2}}}) {
        EXPECT_FLOAT_EQ(probe.second, mirror.get_elem({0, probe.first}));
        EXPECT_FLOAT_EQ(probe.second, bitcast<float>(mirror.load_from({0, probe.first})));
        EXPECT_FLOAT_EQ(probe.second, mirror.load_vec<float>({0, probe.first}));
    }
}

TEST(MlChestTensorHostTest, VectorTransfersPreserveObjectRepresentations)
{
    using namespace mlbased_core;
    std::array<uint, 8> words{0x80000000U, 0x7FC01234U, 0x12345678U, 0xABCDEF01U};
    const TensorViewRd<DType::F32, 2> reader{words.data(), {2, 4}};
    const uint4 value = reader.load_vec<uint4>({0, 0});
    const TensorViewWr<DType::F32, 2> writer{words.data(), {2, 4}};
    writer.store_vec({1, 0}, value);
    for (size_t i = 0; i < 4; ++i) EXPECT_EQ(words[i], words[i + 4]);
    HalfMatrix matrix;
    std::array<uint, static_cast<size_t>(HalfMatrix::dwords())> packed{};
    for (size_t i = 0; i < packed.size(); ++i) packed[i] = static_cast<uint>(i) ^ 0x7FC01234U;
    matrix.load_from(packed.data());
    std::array<uint, static_cast<size_t>(HalfMatrix::dwords())> roundtrip{};
    matrix.store_to(roundtrip.data());
    EXPECT_EQ(packed, roundtrip);
    const std::array<float, 16> scalars{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    const FragColPairs<float2> pairs{scalars.data(), 0, 0};
    EXPECT_FLOAT_EQ(1, pairs.pair(0).x);
    EXPECT_FLOAT_EQ(2, pairs.pair(0).y);
    EXPECT_FLOAT_EQ(9, pairs.pair(2).x);
    EXPECT_FLOAT_EQ(10, (FragColPairs<float2>::at(scalars.data(), 0, 0, 2).y));
}

TEST(MlChestTensorHostTest, BitcastPreservesFloatingPointRepresentations)
{
    constexpr std::array<uint32_t, 6> patterns{0U, 0x80000000U, 0x3F800000U,
                                               0x7F800000U, 0x7FC01234U, 0x12345678U};
    for (const auto bits : patterns) {
        EXPECT_EQ(bits, mlbased_core::bitcast<uint32_t>(mlbased_core::bitcast<float>(bits)));
        EXPECT_EQ(bits, mlbased_core::bitcast<uint32_t>(mlbased_core::bitcast<__half2>(bits)));
    }
    constexpr uint16_t halfBits = 0x7E42U;
    EXPECT_EQ(halfBits, mlbased_core::bitcast<uint16_t>(mlbased_core::bitcast<__half>(halfBits)));
    constexpr uint64_t doubleBits = 0x7FF8000000001234ULL;
    EXPECT_EQ(doubleBits, mlbased_core::bitcast<uint64_t>(mlbased_core::bitcast<double>(doubleBits)));
}

TEST(MlChestTensorHostTest, FlattenMergesThePermutedParentDimension)
{
    for (int i = 0; i < 12; ++i) {
        for (int j = 0; j < 2; ++j) {
            const auto root = FlattenedPermutedSplit::root_coords({i, j});
            EXPECT_EQ(j, root[0]);
            EXPECT_EQ(i, root[1]);
            EXPECT_EQ(j * 12 + i, FlattenedPermutedSplit::index({i, j}));
            const auto otherRoot = OtherFlattenedSplit::root_coords({j, i});
            EXPECT_EQ(i, otherRoot[0]);
            EXPECT_EQ(j, otherRoot[1]);
            EXPECT_EQ(i * 2 + j, OtherFlattenedSplit::index({j, i}));
        }
    }
}

// ParamBuffer native views: get_view() / get_view_shared(lane) are accessors only (the buffer stays its packed MMA tiles), and a whole
// tensor loaded from a transformed lane view equals the tiles read one by one
using WeightBuffer = mlbased_core::HParamBufferB<4, 32, 16>;   // [n-tile j][K 32][N 16]
static_assert(sizeof(WeightBuffer) == 4 * 32 * 16 * sizeof(uint16_t));
static_assert(std::is_trivially_copyable_v<WeightBuffer> && std::is_standard_layout_v<WeightBuffer>);

float weightValue(int j, int k, int n)
{
    return static_cast<float>((j * 37 + k * 5 + n * 3) % 200 - 100);   // exact in fp16
}

TEST(MlChestTensorHostTest, ParamBufferLaneViewsLoadWholeTransformedTensors)
{
    WeightBuffer w{};
    const auto wr = w.get_view_wr();
    for (int j = 0; j < 4; ++j) {
        for (int k = 0; k < 32; ++k) {
            for (int n = 0; n < 16; ++n) {
                wr.set_elem({j, k, n}, weightValue(j, k, n));
            }
        }
    }
    // [K 32][4 x 16]: the four n-tiles side by side (one B operand of an M x 32 x 64 product)
    mlbased_core::HTensorB<32, 64> full;
    full.load_from(w.get_view_shared(0).permute<1, 0, 2>().flatten<1, 2>());
    // rows 16 .. 31 of every n-tile, through a slice
    mlbased_core::HTensorB<16, 64> upper;
    upper.load_from(w.get_view(0).slice<4, 16, 16>({0, 16, 0}).permute<1, 0, 2>().flatten<1, 2>());
    for (int j = 0; j < 4; ++j) {
        for (int k = 0; k < 32; ++k) {
            for (int n = 0; n < 16; ++n) {
                EXPECT_EQ(weightValue(j, k, n), full.get_elem({k, 16 * j + n}));
                if (k >= 16) {
                    EXPECT_EQ(weightValue(j, k, n), upper.get_elem({k - 16, 16 * j + n}));
                }
            }
        }
        // per-tile form: the tile at an MMA origin, as get_view_rd().load_from
        const auto tile = w.get_view_shared(0).load_from({j, 16, 0});
        const auto ref = w.get_view().load_from({j, 16, 0});
        for (int k = 0; k < 16; ++k) {
            for (int n = 0; n < 16; ++n) {
                EXPECT_EQ(ref.get_elem(k, n), tile.get_elem(k, n));
            }
        }
    }
}

TEST(MlChestTensorHostTest, MatrixRegistersRemainVectorAlignedInArrays)
{
    struct WithPrefix { char prefix; HalfMatrix matrices[2]; } storage{};
    for (const auto& matrix : storage.matrices) {
        for (const auto& lane : matrix.reg) {
            EXPECT_EQ(0U, reinterpret_cast<uintptr_t>(lane) % 16);
        }
    }
}

template <mlbased_core::DType Type>
void checkScalarPolicies()
{
    using namespace mlbased_core;
    constexpr IVec<2> dims{2, 8};
    static_assert(num_packed_elements(Type) > 0);
    std::array<uint, size_t{16} / static_cast<size_t>(num_packed_elements(Type))> storage{};
    TensorViewWr<Type, 2, OOBWr<OutOfBoundsPolicyWr::Mask, OutOfBoundsPolicyWr::Mask>> writer{storage.data(), dims};
    for (int row = 0; row < 2; ++row) {
        for (int col = 0; col < 8; ++col) {
            writer.set_elem({row, col}, static_cast<float>(row * 8 + col + 1));
        }
    }
    TensorViewRd<Type, 2, OOBRd<OutOfBoundsPolicyRd::Zero, OutOfBoundsPolicyRd::Zero>> zero{storage.data(), dims};
    TensorViewRd<Type, 2, OOBRd<OutOfBoundsPolicyRd::Clamp, OutOfBoundsPolicyRd::Clamp>> clamp{storage.data(), dims};
    TensorViewRd<Type, 2, OOBRd<OutOfBoundsPolicyRd::Mirror, OutOfBoundsPolicyRd::Mirror>> reflect{storage.data(), dims};
    EXPECT_FLOAT_EQ(0.0F, zero.get_elem({-1, 0}));
    EXPECT_FLOAT_EQ(0.0F, zero.get_elem({2, 0}));
    EXPECT_FLOAT_EQ(0.0F, zero.get_elem({0, -1}));
    EXPECT_FLOAT_EQ(0.0F, zero.get_elem({0, 8}));
    EXPECT_FLOAT_EQ(1.0F, clamp.get_elem({-1, -1}));
    EXPECT_FLOAT_EQ(16.0F, clamp.get_elem({2, 8}));
    EXPECT_FLOAT_EQ(2.0F, reflect.get_elem({0, -1}));
    EXPECT_FLOAT_EQ(7.0F, reflect.get_elem({0, 8}));
    EXPECT_FLOAT_EQ(3.0F, reflect.get_elem({0, -16}));
    EXPECT_FLOAT_EQ(3.0F, reflect.get_elem({0, std::numeric_limits<int>::min()}));
    EXPECT_FLOAT_EQ(2.0F, reflect.get_elem({0, std::numeric_limits<int>::max()}));
    EXPECT_FLOAT_EQ(9.0F, reflect.get_elem({-1, 0}));
    EXPECT_FLOAT_EQ(1.0F, reflect.get_elem({2, 0}));
    const auto original = storage;
    writer.set_elem({-1, 0}, 22.0F);
    writer.set_elem({2, 0}, 22.0F);
    writer.set_elem({0, -1}, 22.0F);
    writer.set_elem({0, 8}, 22.0F);
    EXPECT_EQ(original, storage);
    writer.set_elem({1, 1}, 22.0F);
    EXPECT_FLOAT_EQ(9.0F, zero.get_elem({1, 0}));
    EXPECT_FLOAT_EQ(22.0F, zero.get_elem({1, 1}));
    EXPECT_FLOAT_EQ(11.0F, zero.get_elem({1, 2}));
}

TEST(MlChestTensorHostTest, ScalarPoliciesPreservePackedElementCoordinates)
{
    checkScalarPolicies<mlbased_core::DType::F32>();
    checkScalarPolicies<mlbased_core::DType::F16>();
    checkScalarPolicies<mlbased_core::DType::F8>();
}

TEST(MlChestTensorHostTest, PackedScalarAccessAppliesLeadingPolicies)
{
    using namespace mlbased_core;
    std::array<uint, 8> storage{};
    HTensorViewPacked16BWr<2, OOBWr<OutOfBoundsPolicyWr::Mask>> writer{storage.data(), {2, 8}};
    writer.set_elem({0, 1}, 2.0F);
    writer.set_elem({1, 1}, 6.0F);
    const HTensorViewPacked16BRd<2, OOBRd<OutOfBoundsPolicyRd::Zero>> zero{storage.data(), {2, 8}};
    const HTensorViewPacked16BRd<2, OOBRd<OutOfBoundsPolicyRd::Clamp>> clamp{storage.data(), {2, 8}};
    const HTensorViewPacked16BRd<2, OOBRd<OutOfBoundsPolicyRd::Mirror>> reflect{storage.data(), {2, 8}};
    EXPECT_FLOAT_EQ(0.0F, zero.get_elem({-1, 1}));
    EXPECT_FLOAT_EQ(0.0F, zero.get_elem({2, 1}));
    EXPECT_FLOAT_EQ(2.0F, clamp.get_elem({-1, 1}));
    EXPECT_FLOAT_EQ(6.0F, clamp.get_elem({2, 1}));
    EXPECT_FLOAT_EQ(6.0F, reflect.get_elem({-1, 1}));
    EXPECT_FLOAT_EQ(2.0F, reflect.get_elem({2, 1}));
    const auto original = storage;
    writer.set_elem({-1, 1}, 10.0F);
    writer.set_elem({2, 1}, 10.0F);
    EXPECT_EQ(original, storage);
}

TEST(MlChestTensorHostTest, RejectsMisalignedFinalDimensionsBeforeTheyCanAlias)
{
    using namespace mlbased_core;
    std::array<uint, 8> storage{};
    EXPECT_THROW((HTensorViewRd<2>{storage.data(), {2, 3}}), std::invalid_argument);
    EXPECT_THROW((HTensorViewWr<2>{storage.data(), {2, 3}}), std::invalid_argument);
    EXPECT_THROW((TensorViewRd<DType::F8, 2>{storage.data(), {2, 6}}), std::invalid_argument);
    EXPECT_THROW((TensorViewWr<DType::F4, 2>{storage.data(), {2, 12}}), std::invalid_argument);
    EXPECT_THROW((HTensorViewPacked16BRd<2>{storage.data(), {2, 6}}), std::invalid_argument);
    EXPECT_THROW((HTensorViewPacked16BWr<2>{storage.data(), {2, 6}}), std::invalid_argument);
    EXPECT_THROW((TensorStagingBuffer<DType::F16>{2, 3}), std::invalid_argument);
    EXPECT_THROW((TensorStagingBuffer<DType::F8>{2, 6}), std::invalid_argument);
    EXPECT_THROW((HTensorViewRd<2>{storage.data(), {0, 2}}), std::invalid_argument);
    EXPECT_THROW((HTensorViewPacked16BWr<2>{storage.data(), {-1, 8}}), std::invalid_argument);
    EXPECT_THROW((TensorStagingBuffer<DType::F16>{0, 2}), std::invalid_argument);
    TensorStagingBuffer<DType::F16> staging{3, 2};
    EXPECT_THROW((staging.get_tensor_view_rd<2>({2, 3})), std::invalid_argument);
    EXPECT_THROW((staging.get_tensor_view_wr<2>({2, 3})), std::invalid_argument);
    EXPECT_NO_THROW((HTensorViewRd<2>{storage.data(), {3, 2}}));
}

TEST(MlChestTensorHostTest, RejectsShapesOutsideSignedIndexingRange)
{
    using namespace mlbased_core;
    constexpr int limit = std::numeric_limits<int>::max();
    EXPECT_THROW((TensorViewRd<DType::F32, 2>{nullptr, {limit, 2}}), std::invalid_argument);
    EXPECT_THROW((TensorViewRd<DType::F8, 3>{nullptr, {65536, 65536, 4}}), std::invalid_argument);
    EXPECT_THROW((HTensorViewPacked16BRd<2>{nullptr, {limit, 8}}), std::invalid_argument);
    const TensorViewRd<DType::F32, 2> largest{nullptr, {limit, 1}};
    EXPECT_EQ(limit, largest.num_elements());
    EXPECT_EQ(limit - 1, largest.index({limit - 1, 0}));
}

TEST(MlChestTensorHostTest, RankChecksAndEmptyStagingNeedNoCudaContext)
{
    const std::vector<int> dims{3, 2};
    EXPECT_EQ(3, mlbased_core::detail::to_ivec<2>(dims)[0]);
    EXPECT_THROW((mlbased_core::detail::to_ivec<1>(dims)), std::invalid_argument);
    EXPECT_THROW((mlbased_core::detail::to_ivec<3>(dims)), std::invalid_argument);
    mlbased_core::StagingBuffer<uint32_t> empty{0};
    EXPECT_EQ(cudaSuccess, empty.copy_host_to_device());
    EXPECT_EQ(cudaErrorInvalidValue, empty.copy_host_to_device(nullptr));
    EXPECT_EQ(cudaErrorInvalidValue, empty.copy_host_to_device(CU_STREAM_LEGACY));
    EXPECT_EQ(cudaErrorInvalidValue, empty.copy_host_to_device(CU_STREAM_PER_THREAD));
    mlbased_core::TensorStagingBuffer<mlbased_core::DType::F16> dynamicTensor{2, 8};
    EXPECT_EQ(cudaErrorInvalidValue, dynamicTensor.copy_host_to_device(nullptr));
    mlbased_core::TensorStagingBuffer<mlbased_core::DType::F16,
                                    mlbased_core::MatrixLayout::A, 16, 16> fixedTensor;
    EXPECT_EQ(cudaErrorInvalidValue, fixedTensor.copy_host_to_device(nullptr));
    EXPECT_EQ(cudaSuccess, empty.copy_device_to_host());
    EXPECT_EQ(cudaSuccess, empty.memset_device(0));
    mlbased_core::StagingBuffer<uint32_t> unallocated{4};
    EXPECT_EQ(cudaErrorInvalidDevicePointer, unallocated.copy_device_to_host());
}

TEST(MlChestTensorTest, PackedViewRejectsOutOfRangeChannelCoordinates)
{
    constexpr int kChannelCount = 8;
    constexpr size_t kFirstDataWord = 0;
    constexpr size_t kFollowingBlockWord = 4;
    constexpr unsigned int kCanary = 0x3C003C00U;
    std::array<unsigned int, 8> storage{};
    storage[kFirstDataWord] = kCanary;
    storage[kFollowingBlockWord] = kCanary;

    const mlbased_core::IVec<1> dims{kChannelCount};
    const mlbased_core::HTensorViewPacked16BRd<1> readView{storage.data(), dims};
    const mlbased_core::HTensorViewPacked16BWr<1> writeView{storage.data(), dims};
    const mlbased_core::IVec<1> negativeCoord{-1};
    const mlbased_core::IVec<1> outOfRangeCoord{kChannelCount};

    EXPECT_FLOAT_EQ(0.0F, readView.get_elem(negativeCoord));
    EXPECT_FLOAT_EQ(0.0F, readView.get_elem(outOfRangeCoord));
    writeView.set_elem(negativeCoord, 2.0F);
    writeView.set_elem(outOfRangeCoord, 2.0F);
    EXPECT_EQ(kCanary, storage[kFirstDataWord]);
    EXPECT_EQ(kCanary, storage[kFollowingBlockWord]);
}

} // namespace
