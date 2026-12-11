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

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <numeric>
#include <thread>
#include <type_traits>

#include <unistd.h>

#include <gtest/gtest.h>

#include "mlbf/mlbf_mi.hpp"
#include "mlbf/mlbf_mi_hdf5.hpp"
#include "mlbf/mlbf_mi_tv.hpp"

namespace {

using namespace ru::mlbf;

ReferenceData reference_data(std::vector<std::size_t> ranks = {1}, const std::size_t prgs = 1) {
    ReferenceData data{
            .antennas = 4, .prgs = prgs, .ranks = std::move(ranks), .beta = 128, .channel = {}};
    const auto layers = std::accumulate(data.ranks.begin(), data.ranks.end(), std::size_t{});
    data.channel.resize(prgs * layers * data.antennas);
    for (std::size_t prg = 0; prg < prgs; ++prg) {
        for (std::size_t layer = 0; layer < layers; ++layer) {
            data.channel[(prg * layers + layer) * data.antennas + layer % data.antennas] = 1.0;
        }
    }
    return data;
}

Reference reference(std::vector<std::size_t> ranks = {1}, const std::size_t prgs = 1) {
    const auto data = reference_data(std::move(ranks), prgs);
    return Reference(data, data.channel);
}

BundleLocation location(
        const uint64_t epoch = 0,
        const PatternSlot pattern = PatternSlot(0),
        const GroupIndex group = GroupIndex(0),
        const LayerIndex layer = LayerIndex(0),
        const PrgIndex prg = PrgIndex(0)) {
    return {.slot = SlotEpoch(epoch),
            .pattern_slot = pattern,
            .group = group,
            .layer = layer,
            .first_prg = prg};
}

std::vector<uint8_t>
bundle(const std::array<int, 8> iq = {128, 0, 0, 0, 0, 0, 0, 0}, const uint8_t exponent = 0) {
    std::vector<uint8_t> bytes(12);
    bytes[0] = exponent;
    for (std::size_t component = 0; component < iq.size(); ++component) {
        for (std::size_t bit = 0; bit < 9; ++bit) {
            const auto index = component * 9 + bit;
            bytes[3 + index / 8] |= static_cast<uint8_t>(
                    ((static_cast<unsigned>(iq[component]) & 0x1ffU) >> (8 - bit) & 1U)
                    << (7 - index % 8));
        }
    }
    return bytes;
}

class MlbfMi : public ::testing::Test {
protected:
    const Reference ref_{reference()};
    const std::vector<uint8_t> bytes_{bundle()};
};

TEST_F(MlbfMi, ScalarAndJointRankTwoHaveAnalyticRates) {
    EXPECT_NEAR(ref_.mi(), 1.0, 1e-9);
    const auto rank_two = reference({2});
    EXPECT_NEAR(rank_two.mi(), 2 * std::log2(1.5), 1e-9);
    EXPECT_NEAR(reference({1, 1}).mi(), rank_two.mi(), 1e-12);
    EXPECT_NEAR(reference({1, 2}).mi(), 3 * std::log2(4.0 / 3.0), 1e-9);
    static_assert(!std::is_default_constructible_v<Reference>);
    static_assert(!std::is_copy_assignable_v<Reference>);
    static_assert(!std::is_move_assignable_v<Reference>);
    static_assert(!std::is_convertible_v<PatternSlot, GroupIndex>);
    static_assert(!std::is_convertible_v<PrgIndex, LayerIndex>);
}

TEST_F(MlbfMi, InterferenceAndOrdinaryTranspose) {
    const auto ref = reference({1, 1});
    auto data = reference_data({1, 1});
    data.channel[4] = 1;
    data.channel[5] = 0;
    const auto rate = ref.mutual_information(data.channel);
    ASSERT_TRUE(rate);
    EXPECT_NEAR(*rate, std::log2(1.0 + 0.5 / 1.5), 1e-9);
    auto complex_data = reference_data();
    complex_data.channel = {1.0, Complex(0, 1), 0.0, 0.0};
    std::vector<Complex> aligned{1.0, Complex(0, -1), 0.0, 0.0};
    const Reference complex_ref(complex_data, aligned);
    EXPECT_NEAR(complex_ref.mi(), std::log2(3.0), 1e-9);
    aligned[1] = Complex(0, 1);
    const auto cancelled = complex_ref.mutual_information(aligned);
    ASSERT_TRUE(cancelled);
    EXPECT_DOUBLE_EQ(*cancelled, 0.0);
}

TEST_F(MlbfMi, ReferenceOwnsValidatedStateIndependentlyOfStartupInput) {
    auto data = reference_data();
    const Reference ref(data, data.channel);
    data.channel.clear();
    data.ranks.clear();
    data.antennas = 64;
    EXPECT_EQ(ref.antennas(), 4);
    EXPECT_EQ(ref.ues(), 1);
    EXPECT_EQ(ref.samples(), 4);
    EXPECT_NEAR(ref.mi(), 1.0, 1e-9);
}

TEST_F(MlbfMi, PerPrgNormalizationPhaseAndScaling) {
    auto data = reference_data({1}, 2);
    data.channel[4] = 2;
    auto weights = data.channel;
    const Reference ref(std::move(data), weights);
    EXPECT_NEAR(ref.mi(), (1.0 + std::log2(5.0)) / 2, 1e-9);
    std::ranges::transform(
            weights, weights.begin(), [](const Complex value) { return value * Complex(0, 7); });
    const auto rate = ref.mutual_information(weights);
    ASSERT_TRUE(rate);
    EXPECT_NEAR(*rate, ref.mi(), 1e-9);
}

TEST_F(MlbfMi, JointCovarianceRetainsComplexOffDiagonalTerms) {
    auto data = reference_data({2});
    data.channel[4] = Complex(0, 1);
    data.channel[5] = 0;
    const auto weights = reference_data({2}).channel;
    const Reference joint(data, weights);
    // det([[1.5, -0.5i], [0.5i, 1.5]]) = 2, with identity noise covariance.
    EXPECT_NEAR(joint.mi(), 1.0, 1e-9);
    data.ranks = {1, 1};
    const Reference separate(std::move(data), weights);
    EXPECT_NEAR(separate.mi(), std::log2(1.5), 1e-9);
}

TEST_F(MlbfMi, LossCriterionAndAlphaExample) {
    const auto loss = loss_percent(28.175823, 28.166228);
    ASSERT_TRUE(loss);
    EXPECT_NEAR(*loss, 0.03405401858182, 1e-12);
    EXPECT_TRUE(passes(1.0));
    EXPECT_FALSE(passes(1.000001));
    EXPECT_TRUE(passes(-2));
    EXPECT_FALSE(passes(std::numeric_limits<double>::quiet_NaN()));
    EXPECT_EQ(loss_percent(0, 1).error(), Error::invalid_comparison);
    EXPECT_EQ(loss_percent(1, -1).error(), Error::invalid_comparison);
    EXPECT_EQ(
            loss_percent(1, std::numeric_limits<double>::infinity()).error(),
            Error::invalid_comparison);
}

TEST_F(MlbfMi, InvalidReferencesAndReceivedWeightsFail) {
    auto data = reference_data();
    std::vector<Complex> zero(4);
    EXPECT_THROW((void)Reference(data, zero), std::runtime_error);
    zero[0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(ref_.mutual_information(zero).error(), Error::nonfinite_weights);
    zero.pop_back();
    EXPECT_EQ(ref_.mutual_information(zero).error(), Error::invalid_dimensions);
    const std::array<Complex, 4> overflowing{std::numeric_limits<double>::max(), 0, 0, 0};
    EXPECT_EQ(ref_.mutual_information(overflowing).error(), Error::nonfinite_power);
    auto large_channel = reference_data();
    large_channel.channel = {1e308, 1.0, 0.0, 0.0};
    const std::array<Complex, 4> safe_weights{0, 1, 0, 0};
    const Reference large(std::move(large_channel), safe_weights);
    const std::array<Complex, 4> overflow_covariance{1, 0, 0, 0};
    EXPECT_EQ(large.mutual_information(overflow_covariance).error(), Error::invalid_covariance);
    data.ranks = {MAX_RANK + 1};
    EXPECT_THROW((void)Reference(data, zero), std::runtime_error);
}

TEST_F(MlbfMi, Bfp9SignsAndExponentsAreDecodedEvenWithEqualMantissas) {
    const auto packed = bundle({-256, 255, -1, 1, 128, -128, 0, 0}, 2);
    std::array<Complex, 4> decoded{};
    EXPECT_TRUE(decode_bfp9(std::span(packed).subspan(3), 2, 128, decoded));
    EXPECT_EQ(decoded[0], Complex(-8, 255.0 / 32));
    EXPECT_EQ(decoded[1], Complex(-1.0 / 32, 1.0 / 32));
    EXPECT_EQ(decoded[2], Complex(4, -4));
    EXPECT_TRUE(decode_bfp9(std::span(packed).subspan(3), 3, 128, decoded));
    EXPECT_EQ(decoded[2], Complex(8, -8));
    EXPECT_EQ(
            decode_bfp9(std::span(packed).subspan(3), 16, 128, decoded).error(),
            Error::invalid_bfp9);
}

TEST_F(MlbfMi, ReorderingDuplicateSuppressionAndCompleteCoverage) {
    const auto ref = reference({1}, 2);
    Validator validator(RadioCycleSlots(5120), {{&ref}, {}});
    const auto second = location(100, PatternSlot(0), GroupIndex(0), LayerIndex(0), PrgIndex(1));
    EXPECT_EQ(validator.consume(second, bytes_), Result::pending);
    EXPECT_EQ(validator.consume(second, bytes_), Result::pending);
    EXPECT_EQ(validator.consume(location(100), bytes_), Result::good_slot);
    EXPECT_EQ(validator.consume(location(100), bytes_), Result::pending);
    const auto summary = validator.summary();
    EXPECT_EQ(summary.expected, 1);
    EXPECT_EQ(summary.completed, 1);
    EXPECT_EQ(summary.duplicates, 2);
    EXPECT_EQ(summary.errors, 0);
    EXPECT_EQ(summary.failed, 0);
}

TEST_F(MlbfMi, MultipleGroupsOnlyCompleteSlotAfterAllGroupsPass) {
    Validator validator(RadioCycleSlots(5120), {{&ref_, &ref_}});
    EXPECT_EQ(validator.consume(location(), bytes_), Result::pending);
    EXPECT_EQ(
            validator.consume(location(0, PatternSlot(0), GroupIndex(1)), bytes_),
            Result::good_slot);
    EXPECT_EQ(validator.summary().completed, 2);
}

TEST_F(MlbfMi, ZeroAndMisDirectedWeightsFailNumerically) {
    Validator validator(RadioCycleSlots(5120), {{&ref_}});
    EXPECT_EQ(validator.consume(location(), bundle({})), Result::bad_slot);
    EXPECT_EQ(validator.consume(location(1), bundle({0, 0, 128, 0, 0, 0, 0, 0})), Result::bad_slot);
    EXPECT_EQ(validator.summary().failed, 2);
}

TEST_F(MlbfMi, ChangedExponentChangesRelativeLayerPowerAndFailsMi) {
    const auto ref = reference({1, 1});
    Validator validator(RadioCycleSlots(5120), {{&ref}});
    EXPECT_EQ(
            validator.consume(location(), bundle({128, 0, 0, 0, 0, 0, 0, 0}, 1)), Result::pending);
    EXPECT_EQ(
            validator.consume(
                    location(0, PatternSlot(0), GroupIndex(0), LayerIndex(1)),
                    bundle({0, 0, 128, 0, 0, 0, 0, 0})),
            Result::bad_slot);
    EXPECT_EQ(validator.summary().failed, 1);
}

TEST_F(MlbfMi, ConflictingDuplicatesCannotHideBehindACompletedGroup) {
    Validator validator(RadioCycleSlots(5120), {{&ref_}});
    EXPECT_EQ(validator.consume(location(), bytes_), Result::good_slot);
    EXPECT_EQ(validator.consume(location(), bundle({}, 1)).error(), Error::conflicting_duplicate);
    EXPECT_GT(validator.summary().errors, 0);
    EXPECT_EQ(validator.summary().completed, 1);
}

TEST_F(MlbfMi, MissingGroupsAndOverwrittenPartialAssembliesRemainMissing) {
    const auto ref = reference({1}, 2);
    Validator validator(RadioCycleSlots(5120), {{&ref}, {}});
    EXPECT_EQ(validator.consume(location(100), bytes_), Result::pending);
    EXPECT_TRUE(validator.observe(SlotEpoch(102), PatternSlot(0)));
    EXPECT_EQ(
            validator.consume(
                    location(108, PatternSlot(0), GroupIndex(0), LayerIndex(0), PrgIndex(1)),
                    bytes_),
            Result::pending);
    EXPECT_EQ(
            validator
                    .consume(
                            location(
                                    100, PatternSlot(0), GroupIndex(0), LayerIndex(0), PrgIndex(1)),
                            bytes_)
                    .error(),
            Error::stale_slot);
    EXPECT_EQ(validator.consume(location(108), bytes_), Result::good_slot);
    const auto summary = validator.summary();
    EXPECT_EQ(summary.expected, 5);
    EXPECT_EQ(summary.completed, 1);
    EXPECT_EQ(summary.missing, 4);
}

TEST_F(MlbfMi, ExtendedSlotEpochCrossesRadioWrapAndRejectsStaleData) {
    Validator validator(RadioCycleSlots(5120), {{&ref_}});
    EXPECT_EQ(validator.consume(location(5119), bytes_), Result::good_slot);
    EXPECT_EQ(validator.consume(location(5120), bytes_), Result::good_slot);
    EXPECT_EQ(validator.consume(location(5128), bytes_), Result::good_slot);
    EXPECT_EQ(validator.consume(location(5120), bytes_).error(), Error::stale_slot);
    EXPECT_EQ(validator.summary().expected, 10);
    EXPECT_EQ(validator.summary().completed, 3);
}

TEST_F(MlbfMi, ConcurrentObservationsDoNotRetireQueuedAssemblies) {
    const auto ref = reference({1}, 2);
    Validator validator(RadioCycleSlots(5120), {{&ref}, {}});
    EXPECT_EQ(validator.consume(location(100), bytes_), Result::pending);
    std::vector<std::jthread> threads;
    for (std::size_t i = 0; i < 8; ++i) {
        threads.emplace_back([&, i] {
            EXPECT_TRUE(validator.observe(SlotEpoch(102 + 2 * i), PatternSlot(0)));
        });
    }
    threads.clear();
    EXPECT_EQ(validator.consume(
                      location(100, PatternSlot(0), GroupIndex(0), LayerIndex(0), PrgIndex(1)),
                      bytes_),
              Result::good_slot);
    const auto summary = validator.summary();
    EXPECT_EQ(summary.expected, 9);
    EXPECT_EQ(summary.completed, 1);
    EXPECT_EQ(summary.missing, 8);
    EXPECT_EQ(summary.errors, 0);
}

TEST_F(MlbfMi, EmptyRunInvalidRangesAndPatternMismatchDoNotPass) {
    Validator validator(RadioCycleSlots(5120), {{&ref_}, {}});
    EXPECT_EQ(validator.summary().expected, 0);
    EXPECT_EQ(
            validator.consume(location(0, PatternSlot(0), GroupIndex(0), LayerIndex(1)), bytes_)
                    .error(),
            Error::invalid_location);
    EXPECT_EQ(
            validator
                    .consume(
                            location(0, PatternSlot(0), GroupIndex(0), LayerIndex(0), PrgIndex(1)),
                            bytes_)
                    .error(),
            Error::invalid_location);
    EXPECT_FALSE(validator.observe(SlotEpoch(2), PatternSlot(1)));
    EXPECT_FALSE(validator.consume(location(0, PatternSlot(0), GroupIndex(1)), bytes_));
    EXPECT_GE(validator.summary().errors, 4);
}

TEST_F(MlbfMi, ExactMemoizationChecksEveryOccurrenceAndRecomputesChangedInputs) {
    Validator validator(RadioCycleSlots(5120), {{&ref_}});
    EXPECT_EQ(validator.consume(location(), bytes_), Result::good_slot);
    EXPECT_EQ(validator.consume(location(1), bytes_), Result::good_slot);
    EXPECT_EQ(validator.consume(location(2), bundle({})), Result::bad_slot);
    const auto summary = validator.summary();
    EXPECT_EQ(summary.expected, 3);
    EXPECT_EQ(summary.completed, 3);
    EXPECT_EQ(summary.failed, 1);
    EXPECT_EQ(summary.mi_evaluations, 2);
    EXPECT_EQ(summary.cache_hits, 1);
}

TEST_F(MlbfMi, MalformedExponentReturnsTypedFailureAndRemainsFailedWhenCached) {
    Validator validator(RadioCycleSlots(5120), {{&ref_}});
    const auto malformed = bundle({}, 16);
    EXPECT_EQ(validator.consume(location(), malformed).error(), Error::invalid_bfp9);
    EXPECT_EQ(validator.consume(location(1), malformed).error(), Error::invalid_bfp9);
    EXPECT_EQ(validator.summary().errors, 2);
    EXPECT_EQ(validator.summary().failed, 2);
    EXPECT_EQ(validator.summary().cache_hits, 1);
}
TEST_F(MlbfMi, RejectsWrapIncompatibleScheduleBeforeTraffic) {
    EXPECT_THROW((void)Validator(RadioCycleSlots(5120), Validator::Schedule(60, {&ref_})),
                 std::runtime_error);
    EXPECT_THROW((void)Validator(RadioCycleSlots(0), {{&ref_}}), std::runtime_error);
    for (const std::size_t period : {20U, 40U, 80U}) {
        Validator validator(RadioCycleSlots(5120), Validator::Schedule(period, {&ref_}));
        EXPECT_TRUE(validator.observe(SlotEpoch(5119), PatternSlot(5119 % period)));
        EXPECT_TRUE(validator.observe(SlotEpoch(5120), PatternSlot(0)));
        EXPECT_EQ(validator.summary().expected, 2);
        EXPECT_EQ(validator.summary().errors, 0);
    }
    // A different numerology supplies a different radio-cycle length.
    EXPECT_THROW((void)Validator(RadioCycleSlots(2560), Validator::Schedule(60, {&ref_})),
                 std::runtime_error);
}

class MlbfMiTv : public ::testing::Test {
protected:
    struct Pdu final {
        uint32_t nues = 1, rank = 1, buffer = 0, ant_start = 0, ant_end = 3;
        uint32_t rb_start = 0, rb_size = 2, prg_size = 2, prgs = 1;
        uint32_t beta = 128, ul = 0, bits = 9, ue_ant = 0, ue_ant1 = 1;
    };
    struct Srs final {
        uint32_t antennas = 4, prgs = 2, layers = 1, prg_start = 0, prg_size = 2;
    };
    struct Pair final {
        float re;
        float im;
    };

    void SetUp() override {
        std::array<char, 32> path{};
        const std::string pattern = "/tmp/mlbf-mi-tv-XXXXXX";
        std::copy(pattern.begin(), pattern.end(), path.begin());
        const int fd = mkstemp(path.data());
        ASSERT_GE(fd, 0);
        close(fd);
        path_ = path.data();
    }
    void TearDown() override { std::filesystem::remove(path_); }

    static void field(hid_t type, const char *name, std::size_t offset, bool array = false) {
        const hsize_t one = 1;
        hdf5hpp::hdf5_datatype arr(
                array ? H5Tarray_create(H5T_NATIVE_UINT32, 1, &one) : H5Tcopy(H5T_NATIVE_UINT32));
        ASSERT_GE(H5Tinsert(type, name, offset, arr.id()), 0);
    }

    static void
    write(hid_t file,
          const char *name,
          hid_t type,
          std::span<const hsize_t> dimensions,
          const void *data) {
        hdf5hpp::hdf5_dataspace space(
                H5Screate_simple(static_cast<int>(dimensions.size()), dimensions.data(), nullptr));
        hdf5hpp::hdf5_dataset dataset(
                H5Dcreate(file, name, type, space.id(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT));
        constexpr hid_t all_space = 0; // H5S_ALL
        ASSERT_GE(H5Dwrite(dataset.id(), type, all_space, all_space, H5P_DEFAULT, data), 0);
    }

    void create(bool ml_reference = true, bool malformed = false, bool half_channel = false,
                const Pdu *metadata = nullptr) {
        auto file = hdf5hpp::hdf5_file::create(path_.c_str());
        hdf5hpp::hdf5_datatype type(H5Tcreate(H5T_COMPOUND, sizeof(Pdu)));
        field(type.id(), "nUes", offsetof(Pdu, nues));
        field(type.id(), "numOfUeAnt", offsetof(Pdu, rank), true);
        field(type.id(), "srsChestBufferIndex", offsetof(Pdu, buffer), true);
        field(type.id(), "gnbAntIdxStart", offsetof(Pdu, ant_start), true);
        field(type.id(), "gnbAntIdxEnd", offsetof(Pdu, ant_end), true);
        field(type.id(), "ueAntIdx0", offsetof(Pdu, ue_ant), true);
        field(type.id(), "ueAntIdx1", offsetof(Pdu, ue_ant1), true);
        field(type.id(), "rbStart", offsetof(Pdu, rb_start));
        field(type.id(), "rbSize", offsetof(Pdu, rb_size));
        field(type.id(), "bfwPrbGrpSize", offsetof(Pdu, prg_size));
        field(type.id(), "numPRGs", offsetof(Pdu, prgs));
        field(type.id(), "beta", offsetof(Pdu, beta));
        field(type.id(), "bfwUL", offsetof(Pdu, ul));
        field(type.id(), "compressBitWidth", offsetof(Pdu, bits));
        const std::array<hsize_t, 1> one{1};
        // Metadata corruptions must not also change the otherwise-valid tensors.
        write(file.id(), "PDU1", type.id(), one, metadata ? metadata : &pdu_);
        hdf5hpp::hdf5_datatype srs_type(H5Tcreate(H5T_COMPOUND, sizeof(Srs)));
        field(srs_type.id(), "nGnbAnt", offsetof(Srs, antennas));
        field(srs_type.id(), "nPrbGrps", offsetof(Srs, prgs));
        field(srs_type.id(), "nUeAnt", offsetof(Srs, layers));
        field(srs_type.id(), "startPrbGrp", offsetof(Srs, prg_start));
        field(srs_type.id(), "srsPrbGrpSize", offsetof(Srs, prg_size));
        write(file.id(), "srsChEstInfo0", srs_type.id(), one, &srs_);
        hdf5hpp::hdf5_datatype complex_type(H5Tcreate(H5T_COMPOUND, sizeof(Pair)));
        ASSERT_GE(H5Tinsert(complex_type.id(), bad_member_name_ ? "real" : "re",
                           offsetof(Pair, re), integer_member_ ? H5T_NATIVE_INT : H5T_NATIVE_FLOAT), 0);
        ASSERT_GE(H5Tinsert(complex_type.id(), "im", offsetof(Pair, im), H5T_NATIVE_FLOAT), 0);
        std::vector<Pair> channel(
                static_cast<std::size_t>(srs_.layers) * srs_.antennas * srs_.prgs);
        for (std::size_t layer = 0; layer < srs_.layers; ++layer) {
            for (std::size_t i = 0; i < srs_.prgs; ++i) {
                const auto ant = distinguish_antennas_ ? 0U : layer;
                channel[(layer * srs_.antennas + ant) * srs_.prgs + i].re =
                        static_cast<float>((i + 1) * (distinguish_antennas_ ? layer + 1 : 1));
            }
        }
        if (nonfinite_channel_) {
            channel[0].re = std::numeric_limits<float>::quiet_NaN();
        }
        const std::array<hsize_t, 3> hdims{
                srs_.layers, srs_.antennas, bad_srs_shape_ ? srs_.prgs - 1 : srs_.prgs};
        if (half_channel) {
            // IEEE binary16 compound, as in FAPI srsChEstHalf datasets.
            hdf5hpp::hdf5_datatype half(H5Tcopy(H5T_IEEE_F32LE));
            ASSERT_GE(H5Tset_fields(half.id(), 15, 10, 5, 0, 10), 0);
            ASSERT_GE(H5Tset_size(half.id(), 2), 0);
            ASSERT_GE(H5Tset_ebias(half.id(), 15), 0);
            hdf5hpp::hdf5_datatype half_complex(H5Tcreate(H5T_COMPOUND, 4));
            ASSERT_GE(H5Tinsert(half_complex.id(), "re", 0, half.id()), 0);
            ASSERT_GE(H5Tinsert(half_complex.id(), "im", 2, half.id()), 0);
            std::vector<std::array<uint16_t, 2>> raw(channel.size());
            raw[0][0] = 0x3c00; // 1.0
            raw[1][0] = 0x4000; // 2.0
            write(file.id(), "srsChEstHalf0", half_complex.id(), hdims, raw.data());
        } else {
            write(file.id(), "srsChEstHalf0", complex_type.id(), hdims, channel.data());
        }
        std::vector<Pair> weights(static_cast<std::size_t>(pdu_.prgs) * pdu_.rank * 4);
        for (std::size_t i = 0; i < pdu_.prgs; ++i) {
            for (std::size_t layer = 0; layer < pdu_.rank; ++layer) {
                weights[(i * pdu_.rank + layer) * 4 + layer].re = 1;
            }
        }
        if (nonfinite_weights_) {
            weights[0].im = std::numeric_limits<float>::infinity();
        }
        if (ml_reference) {
            const std::array<hsize_t, 3> vdims{pdu_.prgs, pdu_.rank, malformed ? 3U : 4U};
            write(file.id(), "bfwMlUeGrp0", complex_type.id(), vdims, weights.data());
        }
        // Existing rZF data must never satisfy the ML reference requirement.
        const std::array<hsize_t, 3> vdims{pdu_.prgs, pdu_.rank, 4};
        write(file.id(), "bfwUeGrp0", complex_type.id(), vdims, weights.data());
    }

    std::string path_;
    Pdu pdu_;
    Srs srs_;
    bool bad_member_name_{};
    bool integer_member_{};
    bool nonfinite_channel_{};
    bool nonfinite_weights_{};
    bool bad_srs_shape_{};
    bool distinguish_antennas_{};
};

TEST_F(MlbfMiTv, LoadsUncompressedReferenceWithoutCompressedMlDataset) {
    create();
    auto file = hdf5hpp::hdf5_file::open(path_.c_str());
    const auto ref = load_reference(file, "PDU1", GroupIndex(0), PrgMapping::flexible);
    EXPECT_EQ(ref.antennas(), 4);
    EXPECT_EQ(ref.layers(), 1);
    EXPECT_NEAR(ref.mi(), 1.0, 1e-9);
}

TEST_F(MlbfMiTv, RejectsInvalidPduMetadataAtTheExpectedGuard) {
    struct InvalidPdu final {
        const char *name;
        uint32_t Pdu::*field;
        uint32_t value;
        const char *diagnostic;
    };
    constexpr auto allocation_error =
            "MLBF MI requires a valid DL BFP9 PDU and PRG allocation";
    constexpr auto layer_error = "MLBF MI reference layer count is invalid";
    constexpr auto rank_error = "MLBF MI reference UE rank is invalid";
    const std::array cases{
            InvalidPdu{"zero UEs", &Pdu::nues, 0, allocation_error},
            InvalidPdu{"too many UEs", &Pdu::nues, MAX_LAYERS + 1, allocation_error},
            InvalidPdu{"short UE metadata arrays", &Pdu::nues, 2, allocation_error},
            InvalidPdu{"UL PDU", &Pdu::ul, 1, allocation_error},
            InvalidPdu{"unsupported compression width", &Pdu::bits, 8, allocation_error},
            InvalidPdu{"zero PRG size", &Pdu::prg_size, 0, allocation_error},
            InvalidPdu{"zero allocation size", &Pdu::rb_size, 0, allocation_error},
            InvalidPdu{"zero PRG count", &Pdu::prgs, 0, allocation_error},
            InvalidPdu{"too many PRGs", &Pdu::prgs, MAX_PRGS + 1, allocation_error},
            InvalidPdu{"inconsistent PRG count", &Pdu::prgs, 2, allocation_error},
            InvalidPdu{"zero layer count", &Pdu::rank, 0, layer_error},
            InvalidPdu{"too many layers", &Pdu::rank, MAX_LAYERS + 1, layer_error},
            InvalidPdu{"unsupported UE rank", &Pdu::rank, MAX_RANK + 1, rank_error}};
    for (const auto &test : cases) {
        SCOPED_TRACE(test.name);
        auto corrupted = pdu_;
        corrupted.*(test.field) = test.value;
        ASSERT_NO_FATAL_FAILURE(create(true, false, false, &corrupted));
        auto file = hdf5hpp::hdf5_file::open(path_.c_str());
        try {
            (void)load_reference(file, "PDU1", GroupIndex(0), PrgMapping::flexible);
            ADD_FAILURE() << "Invalid PDU metadata was accepted";
        } catch (const std::runtime_error &error) {
            EXPECT_STREQ(error.what(), test.diagnostic);
        }
    }
}

TEST_F(MlbfMiTv, MissingMlDatasetCannotFallBackToRzf) {
    create(false);
    auto file = hdf5hpp::hdf5_file::open(path_.c_str());
    EXPECT_THROW(
            (void)load_reference(file, "PDU1", GroupIndex(0), PrgMapping::flexible),
            std::runtime_error);
}

TEST_F(MlbfMiTv, RejectsMalformedComplexMembersAndNonfiniteFileValues) {
    const std::array<std::pair<const char *, bool *>, 5> corruptions{{
            {"complex member name", &bad_member_name_},
            {"integer component", &integer_member_},
            {"nonfinite SRS", &nonfinite_channel_},
            {"nonfinite ML reference", &nonfinite_weights_},
            {"SRS shape", &bad_srs_shape_}}};
    for (const auto &[name, corruption] : corruptions) {
        SCOPED_TRACE(name);
        *corruption = true;
        create();
        auto file = hdf5hpp::hdf5_file::open(path_.c_str());
        EXPECT_THROW((void)load_reference(file, "PDU1", GroupIndex(0), PrgMapping::flexible),
                     std::runtime_error);
        *corruption = false;
    }
}

TEST_F(MlbfMiTv, NonidentityUeAntennaGatherUsesSelectedChannelAndRejectsOutOfRangeIndex) {
    srs_.layers = 2;
    pdu_.ue_ant = 1;
    distinguish_antennas_ = true;
    create();
    {
        auto file = hdf5hpp::hdf5_file::open(path_.c_str());
        const auto ref = load_reference(file, "PDU1", GroupIndex(0), PrgMapping::flexible);
        EXPECT_NEAR(ref.mi(), std::log2(5.0), 1e-9);
    }
    pdu_.ue_ant = 2;
    create();
    auto file = hdf5hpp::hdf5_file::open(path_.c_str());
    EXPECT_THROW((void)load_reference(file, "PDU1", GroupIndex(0), PrgMapping::flexible),
                 std::runtime_error);
}

TEST_F(MlbfMiTv, LoadsActualComplexFp16ChannelFormat) {
    create(true, false, true);
    auto file = hdf5hpp::hdf5_file::open(path_.c_str());
    const auto ref = load_reference(file, "PDU1", GroupIndex(0), PrgMapping::flexible);
    EXPECT_NEAR(ref.mi(), 1.0, 1e-9);
}

TEST_F(MlbfMiTv, PerUeAntennaIndicesSelectRankTwoChannel) {
    pdu_.rank = 2;
    srs_.layers = 2;
    create();
    auto file = hdf5hpp::hdf5_file::open(path_.c_str());
    const auto ref = load_reference(file, "PDU1", GroupIndex(0), PrgMapping::flexible);
    EXPECT_EQ(ref.ues(), 1);
    EXPECT_EQ(ref.layers(), 2);
    EXPECT_NEAR(ref.mi(), 2 * std::log2(1.5), 1e-9);
}

TEST_F(MlbfMiTv, RejectsMalformedReferenceShape) {
    create(true, true);
    auto file = hdf5hpp::hdf5_file::open(path_.c_str());
    EXPECT_THROW(
            (void)load_reference(file, "PDU1", GroupIndex(0), PrgMapping::flexible),
            std::runtime_error);
}

TEST_F(MlbfMiTv, FlexiblePrgMappingUsesCenterAndClampsStoredRange) {
    pdu_.prg_size = 4;
    pdu_.prgs = 2;
    pdu_.rb_size = 8;
    create();
    auto file = hdf5hpp::hdf5_file::open(path_.c_str());
    const auto ref = load_reference(file, "PDU1", GroupIndex(0), PrgMapping::flexible);
    EXPECT_NEAR(ref.mi(), std::log2(5.0), 1e-9);
}

TEST_F(MlbfMiTv, MatchesRuntimeCarrierEdgeAndRejectsInvalidOrigin) {
    srs_.prgs = 137;
    pdu_.rb_start = 272;
    create();
    {
        auto file = hdf5hpp::hdf5_file::open(path_.c_str());
        const auto ref = load_reference(file, "PDU1", GroupIndex(0), PrgMapping::flexible);
        // Runtime gathers PRG 135 (channel amplitude 136) instead of PRG 136.
        EXPECT_NEAR(ref.mi(), std::log2(18497.0), 1e-9);
    }
    pdu_.rb_start = 0;
    srs_.prg_start = 1;
    create();
    auto file = hdf5hpp::hdf5_file::open(path_.c_str());
    EXPECT_THROW(
            (void)load_reference(file, "PDU1", GroupIndex(0), PrgMapping::flexible),
            std::runtime_error);
}

} // namespace
