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

#include <gtest/gtest.h>

#include "body_arithmetic_policy.h"

namespace
{
using ml_bfw::body::ArithmeticPolicy;
using ml_bfw::body::ArithmeticPolicyRequest;

class MlBfwAcceptedArithmeticPolicy : public ::testing::TestWithParam<ArithmeticPolicyRequest>
{
};

TEST_P(MlBfwAcceptedArithmeticPolicy, AppliesThenResets)
{
    ArithmeticPolicy policy;
    EXPECT_EQ(policy.referenceBatch(), 0);
    EXPECT_TRUE(policy.exposedTail());
    const auto& request{GetParam()};
    EXPECT_TRUE(policy.set(request));
    EXPECT_EQ(policy.referenceBatch(), request.referenceBatch);
    EXPECT_EQ(policy.exposedTail(), request.referenceExposed);
    // Reset must work even when allocation/canvas facts would reject an override.
    EXPECT_TRUE(policy.set({.referenceBatch = 0,
                            .modelCapacity = -1,
                            .allocated = 999,
                            .canvasUes = 1,
                            .featurePacking = 1,
                            .masked = false,
                            .referenceExposed = false}));
    EXPECT_EQ(policy.referenceBatch(), 0);
    EXPECT_TRUE(policy.exposedTail());
}

INSTANTIATE_TEST_SUITE_P(QualifiedReferences, MlBfwAcceptedArithmeticPolicy,
                         ::testing::Values(ArithmeticPolicyRequest{.referenceBatch = 137,
                                                                   .modelCapacity = 137,
                                                                   .allocated = 137,
                                                                   .canvasUes = 16,
                                                                   .featurePacking = 2,
                                                                   .masked = true,
                                                                   .referenceExposed = true},
                                           ArithmeticPolicyRequest{.referenceBatch = 411,
                                                                   .modelCapacity = 411,
                                                                   .allocated = 205,
                                                                   .canvasUes = 16,
                                                                   .featurePacking = 2,
                                                                   .masked = true,
                                                                   .referenceExposed = false},
                                           ArithmeticPolicyRequest{.referenceBatch = 822,
                                                                   .modelCapacity = 822,
                                                                   .allocated = 283,
                                                                   .canvasUes = 16,
                                                                   .featurePacking = 2,
                                                                   .masked = true,
                                                                   .referenceExposed = true},
                                           ArithmeticPolicyRequest{.referenceBatch = 137,
                                                                   .modelCapacity = 137,
                                                                   .allocated = 137,
                                                                   .canvasUes = 4,
                                                                   .featurePacking = 4,
                                                                   .masked = true,
                                                                   .referenceExposed = false},
                                           ArithmeticPolicyRequest{.referenceBatch = 411,
                                                                   .modelCapacity = 411,
                                                                   .allocated = 205,
                                                                   .canvasUes = 4,
                                                                   .featurePacking = 4,
                                                                   .masked = true,
                                                                   .referenceExposed = true},
                                           ArithmeticPolicyRequest{.referenceBatch = 822,
                                                                   .modelCapacity = 822,
                                                                   .allocated = 283,
                                                                   .canvasUes = 4,
                                                                   .featurePacking = 4,
                                                                   .masked = true,
                                                                   .referenceExposed = false},
                                           ArithmeticPolicyRequest{.referenceBatch = 137,
                                                                   .modelCapacity = 137,
                                                                   .allocated = 137,
                                                                   .canvasUes = 8,
                                                                   .featurePacking = 4,
                                                                   .masked = true,
                                                                   .referenceExposed = true},
                                           ArithmeticPolicyRequest{.referenceBatch = 411,
                                                                   .modelCapacity = 411,
                                                                   .allocated = 205,
                                                                   .canvasUes = 8,
                                                                   .featurePacking = 4,
                                                                   .masked = true,
                                                                   .referenceExposed = false},
                                           ArithmeticPolicyRequest{.referenceBatch = 822,
                                                                   .modelCapacity = 822,
                                                                   .allocated = 283,
                                                                   .canvasUes = 8,
                                                                   .featurePacking = 4,
                                                                   .masked = true,
                                                                   .referenceExposed = true}));

class MlBfwRejectedArithmeticPolicy : public ::testing::TestWithParam<ArithmeticPolicyRequest>
{
  protected:
    void SetUp() override
    {
        ASSERT_TRUE(policy_.set({.referenceBatch = 411,
                                 .modelCapacity = 411,
                                 .allocated = 205,
                                 .canvasUes = 16,
                                 .featurePacking = 2,
                                 .masked = true,
                                 .referenceExposed = false}));
    }
    ArithmeticPolicy policy_;
};

TEST_P(MlBfwRejectedArithmeticPolicy, PreservesPreviousReferenceAndExposure)
{
    EXPECT_FALSE(policy_.set(GetParam()));
    EXPECT_EQ(policy_.referenceBatch(), 411);
    EXPECT_FALSE(policy_.exposedTail());
}

INSTANTIATE_TEST_SUITE_P(
    InvalidReferences, MlBfwRejectedArithmeticPolicy,
    ::testing::Values(ArithmeticPolicyRequest{.referenceBatch = 137,
                                              .modelCapacity = 137,
                                              .allocated = 137,
                                              .canvasUes = 8,
                                              .featurePacking = 2,
                                              .masked = true,
                                              .referenceExposed = true}, // Unsupported canvas/packing.
                      ArithmeticPolicyRequest{.referenceBatch = 137,
                                              .modelCapacity = 137,
                                              .allocated = 137,
                                              .canvasUes = 16,
                                              .featurePacking = 4,
                                              .masked = true,
                                              .referenceExposed = true},
                      ArithmeticPolicyRequest{.referenceBatch = 137,
                                              .modelCapacity = 137,
                                              .allocated = 137,
                                              .canvasUes = 4,
                                              .featurePacking = 2,
                                              .masked = true,
                                              .referenceExposed = true},
                      ArithmeticPolicyRequest{.referenceBatch = 137,
                                              .modelCapacity = 137,
                                              .allocated = 137,
                                              .canvasUes = 16,
                                              .featurePacking = 1,
                                              .masked = true,
                                              .referenceExposed = true},
                      ArithmeticPolicyRequest{.referenceBatch = 137,
                                              .modelCapacity = 137,
                                              .allocated = 137,
                                              .canvasUes = 16,
                                              .featurePacking = 2,
                                              .masked = false,
                                              .referenceExposed = true}, // Unmasked.
                      ArithmeticPolicyRequest{.referenceBatch = 137,
                                              .modelCapacity = 411,
                                              .allocated = 137,
                                              .canvasUes = 16,
                                              .featurePacking = 2,
                                              .masked = true,
                                              .referenceExposed = true}, // Mismatched owner.
                      ArithmeticPolicyRequest{.referenceBatch = 136,
                                              .modelCapacity = 136,
                                              .allocated = 136,
                                              .canvasUes = 16,
                                              .featurePacking = 2,
                                              .masked = true,
                                              .referenceExposed = true}, // Unsupported capacities.
                      ArithmeticPolicyRequest{.referenceBatch = 408,
                                              .modelCapacity = 408,
                                              .allocated = 205,
                                              .canvasUes = 16,
                                              .featurePacking = 2,
                                              .masked = true,
                                              .referenceExposed = true},
                      ArithmeticPolicyRequest{.referenceBatch = 812,
                                              .modelCapacity = 812,
                                              .allocated = 283,
                                              .canvasUes = 16,
                                              .featurePacking = 2,
                                              .masked = true,
                                              .referenceExposed = true},
                      ArithmeticPolicyRequest{.referenceBatch = -1,
                                              .modelCapacity = -1,
                                              .allocated = 1,
                                              .canvasUes = 16,
                                              .featurePacking = 2,
                                              .masked = true,
                                              .referenceExposed = true},
                      ArithmeticPolicyRequest{.referenceBatch = 137,
                                              .modelCapacity = 137,
                                              .allocated = 138,
                                              .canvasUes = 16,
                                              .featurePacking = 2,
                                              .masked = true,
                                              .referenceExposed = true})); // Allocation too large.
} // namespace
