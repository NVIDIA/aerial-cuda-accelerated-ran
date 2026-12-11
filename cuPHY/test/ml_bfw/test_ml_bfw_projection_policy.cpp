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

#include "projection_policy.h"

#include <gtest/gtest.h>

#include <limits>

namespace {

using ml_bfw_1::layers::ProjectionSplitKInput;
using ml_bfw_1::layers::selectProjectionSplitK;

struct ProjectionCase final
{
    ProjectionSplitKInput input{};
    int expected{};
};

class MlBfwProjectionPolicy : public ::testing::TestWithParam<ProjectionCase> {};

TEST_P(MlBfwProjectionPolicy, PreservesArithmeticThresholds)
{
    const auto& test{GetParam()};
    EXPECT_EQ(selectProjectionSplitK(test.input), test.expected);
}

// A 16-column by 128-row tile occupies one unsplit CTA. Thresholds below
// independently enumerate the two/four-CTA residency and contraction limits.
INSTANTIATE_TEST_SUITE_P(Boundaries, MlBfwProjectionPolicy, ::testing::Values(
    ProjectionCase{.input = {.inputWidth = 16, .outputWidth = 16, .referenceRows = 128, .smCount = 82}, .expected = 1},
    ProjectionCase{.input = {.inputWidth = 17, .outputWidth = 16, .referenceRows = 128, .smCount = 82}, .expected = 2},
    ProjectionCase{.input = {.inputWidth = 48, .outputWidth = 16, .referenceRows = 128, .smCount = 82}, .expected = 2},
    ProjectionCase{.input = {.inputWidth = 49, .outputWidth = 16, .referenceRows = 128, .smCount = 82}, .expected = 4},
    ProjectionCase{.input = {.inputWidth = 64, .outputWidth = 16, .referenceRows = 128, .smCount = 1}, .expected = 1},
    ProjectionCase{.input = {.inputWidth = 64, .outputWidth = 16, .referenceRows = 128, .smCount = 2}, .expected = 2},
    ProjectionCase{.input = {.inputWidth = 64, .outputWidth = 16, .referenceRows = 128, .smCount = 3}, .expected = 2},
    ProjectionCase{.input = {.inputWidth = 64, .outputWidth = 16, .referenceRows = 128, .smCount = 4}, .expected = 4},
    ProjectionCase{.input = {.inputWidth = 64, .outputWidth = 16, .referenceRows = 129, .smCount = 3}, .expected = 1},
    ProjectionCase{.input = {.inputWidth = 64, .outputWidth = 16, .referenceRows = 129, .smCount = 4}, .expected = 2},
    ProjectionCase{.input = {.inputWidth = 64, .outputWidth = 16, .referenceRows = 129, .smCount = 8}, .expected = 4},
    ProjectionCase{.input = {.inputWidth = 64, .outputWidth = 17, .referenceRows = 128, .smCount = 3}, .expected = 1},
    ProjectionCase{.input = {.inputWidth = 64, .outputWidth = 17, .referenceRows = 128, .smCount = 4}, .expected = 2},
    ProjectionCase{.input = {.inputWidth = 64, .outputWidth = 17, .referenceRows = 128, .smCount = 8}, .expected = 4},
    ProjectionCase{.input = {.inputWidth = 0, .outputWidth = 16, .referenceRows = 128, .smCount = 82}, .expected = 1},
    ProjectionCase{.input = {.inputWidth = 64, .outputWidth = 0, .referenceRows = 128, .smCount = 82}, .expected = 1},
    ProjectionCase{.input = {.inputWidth = 64, .outputWidth = 16, .referenceRows = 0, .smCount = 82}, .expected = 1},
    ProjectionCase{.input = {.inputWidth = 64, .outputWidth = 16, .referenceRows = 128, .smCount = 0}, .expected = 1},
    ProjectionCase{.input = {.inputWidth = -1, .outputWidth = 16, .referenceRows = 128, .smCount = 82}, .expected = 1},
    ProjectionCase{.input = {.inputWidth = 64, .outputWidth = -1, .referenceRows = 128, .smCount = 82}, .expected = 1},
    ProjectionCase{.input = {.inputWidth = 64, .outputWidth = 16, .referenceRows = -1, .smCount = 82}, .expected = 1},
    ProjectionCase{.input = {.inputWidth = 64, .outputWidth = 16, .referenceRows = 128, .smCount = -1}, .expected = 1},
    ProjectionCase{.input = {.inputWidth = std::numeric_limits<int>::max(),
                    .outputWidth = std::numeric_limits<int>::max(),
                    .referenceRows = std::numeric_limits<int>::max(),
                    .smCount = std::numeric_limits<int>::max()}, .expected = 1}));

} // namespace
