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

#include "ch_est/ml_chest/ml_chest_interpolation.hpp"

#include <array>
#include <cstddef>
#include <limits>

#include <gtest/gtest.h>

namespace {

TEST(MlBasedInterpolationHost, RuntimeOutputSuballocationPlusFourIsRejected)
{
    alignas(16) std::array<std::byte, 64> output{};
    EXPECT_TRUE(ch_est::mlBasedInterpolationOutputAligned(output.data()));
    EXPECT_FALSE(ch_est::mlBasedInterpolationOutputAligned(output.data() + 4));
    EXPECT_FALSE(ch_est::mlBasedInterpolationOutputAligned(nullptr));
    for (std::size_t offset = 0; offset < 32; ++offset) {
        EXPECT_EQ(ch_est::mlBasedInterpolationOutputAligned(output.data() + offset), offset % 16 == 0)
            << offset;
    }
}

// Cubic samples and fixed reference vectors exercise the shared production
// helper without reproducing its stencil or weighted-sum formula as an oracle.
constexpr std::array<float, 8> kCubic{0.f, 1.f, 8.f, 27.f, 64.f, 125.f, 216.f, 343.f};
constexpr std::array<std::array<float, 12>, 4> kCentredExpected{{
    {1.f, 3.375f, 8.f, 15.625f, 27.f, 42.875f, 64.f, 91.125f, 125.f, 166.375f, 216.f, 285.1875f},
    {0.0625f, 1.f, 3.375f, 8.f, 15.625f, 27.f, 42.875f, 64.f, 91.125f, 125.f, 166.375f, 216.f},
    {1.f, 3.3125f, 8.f, 15.625f, 27.f, 42.875f, 64.f, 91.125f, 125.f, 174.3125f, 216.f, 221.6875f},
    {3.3125f, 1.f, 3.3125f, 8.f, 15.625f, 27.f, 42.875f, 64.f, 91.125f, 125.f, 174.3125f, 216.f},
}};
constexpr std::array<std::array<float, 16>, 2> kUnpaddedExpected{{
    {0.f, 0.0625f, 1.f, 3.375f, 8.f, 15.625f, 27.f, 42.875f,
     64.f, 91.125f, 125.f, 166.375f, 216.f, 285.1875f, 343.f, 350.9375f},
    {0.0625f, 0.f, 0.0625f, 1.f, 3.375f, 8.f, 15.625f, 27.f,
     42.875f, 64.f, 91.125f, 125.f, 166.375f, 216.f, 285.1875f, 343.f},
}};

TEST(MlBasedInterpolationHost, CentredBandOriginalAndMidpointBothParities)
{
    for (const bool bandOnly : {false, true}) {
        const auto window = ch_est::MlBasedInterpolationWindow::forBand({
            .start = 1, .pilots = 6, .frequencyExtent = 8, .bandOnlyOutput = bandOnly});
        for (const int parity : {0, 1}) {
            for (const float norm : {0.25f, 2.f, -1.f}) {
                SCOPED_TRACE(testing::Message() << "bandOnly=" << bandOnly << " parity=" << parity << " norm=" << norm);
                auto rows = kCubic;
                if (bandOnly) {
                    rows.front() = rows.back() = std::numeric_limits<float>::quiet_NaN();
                }
                std::array<float, 36> actual{};
                actual.fill(-999.f);
                constexpr long stride = 3;
                const auto offsets = ch_est::mlBasedInterpolationOffsets(parity, stride);
                for (int pilot = 0; pilot < 6; ++pilot) {
                    const auto taps = window.stencil(1 + pilot, parity);
                    const auto destination = static_cast<std::size_t>(2 * pilot * stride);
                    actual.at(destination + static_cast<std::size_t>(offsets.original)) =
                        rows.at(static_cast<std::size_t>(taps.original)) * norm;
                    actual.at(destination + static_cast<std::size_t>(offsets.midpoint)) =
                        ch_est::mlBasedInterpolationMidpoint(
                            rows.at(static_cast<std::size_t>(taps.p0)), rows.at(static_cast<std::size_t>(taps.p1)),
                            rows.at(static_cast<std::size_t>(taps.p2)), rows.at(static_cast<std::size_t>(taps.p3)),
                            norm * 0.0625f);
                }
                const auto& expected = kCentredExpected.at(static_cast<std::size_t>((bandOnly ? 2 : 0) + parity));
                for (std::size_t output = 0; output < expected.size(); ++output) {
                    EXPECT_FLOAT_EQ(actual.at(output * stride), expected[output] * norm) << output;
                    EXPECT_EQ(actual.at(output * stride + 1), -999.f);
                    EXPECT_EQ(actual.at(output * stride + 2), -999.f);
                }
            }
        }
    }
}

TEST(MlBasedInterpolationHost, UnpaddedWindowEdgesBothParitiesAndOutputModes)
{
    for (const bool bandOnly : {false, true}) {
        const auto window = ch_est::MlBasedInterpolationWindow::forBand({
            .start = 0, .pilots = 8, .frequencyExtent = 8, .bandOnlyOutput = bandOnly});
        for (const int parity : {0, 1}) {
            std::array<float, 16> actual{};
            const auto offsets = ch_est::mlBasedInterpolationOffsets(parity, 1);
            for (int pilot = 0; pilot < 8; ++pilot) {
                const auto taps = window.stencil(pilot, parity);
                const auto destination = static_cast<std::size_t>(2 * pilot);
                actual.at(destination + static_cast<std::size_t>(offsets.original)) =
                    kCubic.at(static_cast<std::size_t>(taps.original));
                actual.at(destination + static_cast<std::size_t>(offsets.midpoint)) =
                    ch_est::mlBasedInterpolationMidpoint(
                        kCubic.at(static_cast<std::size_t>(taps.p0)), kCubic.at(static_cast<std::size_t>(taps.p1)),
                        kCubic.at(static_cast<std::size_t>(taps.p2)), kCubic.at(static_cast<std::size_t>(taps.p3)),
                        0.0625f);
            }
            EXPECT_EQ(actual, kUnpaddedExpected.at(static_cast<std::size_t>(parity)));
        }
    }
}

TEST(MlBasedInterpolationHost, PrbAlignedAsymmetricBandsClampBothParities)
{
    // Full-band 273 PRBs: 12/14 pad rows; odd 49 PRBs: 42/48 pad rows.
    constexpr std::array<ch_est::MlBasedInterpolationBand, 2> bands{{
        {.start = 12, .pilots = 1638, .frequencyExtent = 1664, .bandOnlyOutput = true},
        {.start = 42, .pilots = 294, .frequencyExtent = 384, .bandOnlyOutput = true},
    }};
    for (const auto& band : bands) {
        SCOPED_TRACE(testing::Message() << "start=" << band.start << " pilots=" << band.pilots);
        const auto window = ch_est::MlBasedInterpolationWindow::forBand(band);
        EXPECT_EQ(window.first, band.start);
        EXPECT_EQ(window.end, band.start + band.pilots);
        EXPECT_NE(band.start, band.frequencyExtent - window.end);
        for (const int parity : {0, 1}) {
            for (int pilot = 0; pilot < band.pilots; ++pilot) {
                const int original = band.start + pilot;
                const auto taps = window.stencil(original, parity);
                EXPECT_EQ(taps.original, original);
                for (const int tap : {taps.p0, taps.p1, taps.p2, taps.p3}) {
                    EXPECT_GE(tap, window.first);
                    EXPECT_LT(tap, window.end);
                }
            }
        }
    }
}

TEST(MlBasedInterpolationHost, SingleInitializedRowNeverReadsOutsideIt)
{
    const ch_est::MlBasedInterpolationWindow window{.first = 13, .end = 14};
    for (const int parity : {0, 1}) {
        const auto taps = window.stencil(13, parity);
        EXPECT_EQ(taps.original, 13);
        EXPECT_EQ(taps.p0, 13);
        EXPECT_EQ(taps.p1, 13);
        EXPECT_EQ(taps.p2, 13);
        EXPECT_EQ(taps.p3, 13);
        EXPECT_FLOAT_EQ(ch_est::mlBasedInterpolationMidpoint(-3.f, -3.f, -3.f, -3.f, 0.125f), -6.f);
    }
}

} // namespace
