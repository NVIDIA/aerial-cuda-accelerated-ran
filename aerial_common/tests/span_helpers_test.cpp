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

#include <array>
#include <cstddef>
#include <memory>
#include <span>
#include <stdexcept>

#include <gtest/gtest.h>

#include "aerial/span_helpers/span_helpers.hpp"

namespace {

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-bounds-constant-array-index)

// Test: make_buffer_span creates valid span
TEST(SpanHelpersTest, MakeBufferSpan) {
    std::array<std::byte, 16> buffer{};
    buffer[0] = std::byte{42};

    auto span = aerial::span_helpers::make_buffer_span(buffer.data(), buffer.size());

    EXPECT_EQ(span.size(), 16);
    EXPECT_EQ(span[0], std::byte{42});
    EXPECT_EQ(span.data(), buffer.data());
}

// Test: make_const_buffer_span creates valid const span
TEST(SpanHelpersTest, MakeConstBufferSpan) {
    std::array<std::byte, 16> buffer{};
    buffer[0] = std::byte{99};

    const void *ptr = buffer.data();
    auto span = aerial::span_helpers::make_const_buffer_span(ptr, buffer.size());

    EXPECT_EQ(span.size(), 16);
    EXPECT_EQ(span[0], std::byte{99});
    EXPECT_EQ(span.data(), buffer.data());
}

// Test: make_buffer_span with zero length
TEST(SpanHelpersTest, ZeroLengthSpan) {
    std::array<std::byte, 16> buffer{};

    auto span = aerial::span_helpers::make_buffer_span(buffer.data(), 0);

    EXPECT_EQ(span.size(), 0);
    EXPECT_TRUE(span.empty());
}

// Test: make_buffer_span with nullptr and zero length is valid
TEST(SpanHelpersTest, NullPtrZeroLength) {
    void *null_ptr = nullptr;

    auto span = aerial::span_helpers::make_buffer_span(null_ptr, 0);

    EXPECT_EQ(span.size(), 0);
    EXPECT_TRUE(span.empty());
}

// Test: make_const_buffer_span with nullptr and zero length is valid
TEST(SpanHelpersTest, ConstNullPtrZeroLength) {
    const void *null_ptr = nullptr;

    auto span = aerial::span_helpers::make_const_buffer_span(null_ptr, 0);

    EXPECT_EQ(span.size(), 0);
    EXPECT_TRUE(span.empty());
}

// Test: make_buffer_span with nullptr and non-zero length throws (expects gsl_Expects to throw)
TEST(SpanHelpersTest, NullPtrNonZeroLengthThrows) {
    void *null_ptr = nullptr;

    EXPECT_THROW(
            {
                [[maybe_unused]] auto span =
                        aerial::span_helpers::make_buffer_span(null_ptr, 10);
            },
            std::logic_error);
}

// Test: make_const_buffer_span with nullptr and non-zero length throws (expects gsl_Expects to
// throw)
TEST(SpanHelpersTest, ConstNullPtrNonZeroLengthThrows) {
    const void *null_ptr = nullptr;

    EXPECT_THROW(
            {
                [[maybe_unused]] auto span =
                        aerial::span_helpers::make_const_buffer_span(null_ptr, 10);
            },
            std::logic_error);
}

// Test: Span is mutable through make_buffer_span
TEST(SpanHelpersTest, MutableSpan) {
    std::array<std::byte, 16> buffer{};

    auto span = aerial::span_helpers::make_buffer_span(buffer.data(), buffer.size());
    span[0] = std::byte{123};

    EXPECT_EQ(buffer[0], std::byte{123});
}

// Test: Subspan operations work correctly
TEST(SpanHelpersTest, SubspanOperations) {
    std::array<std::byte, 16> buffer{};
    for (size_t i = 0; i < buffer.size(); ++i) {
        buffer[i] = std::byte{static_cast<unsigned char>(i)};
    }

    auto span = aerial::span_helpers::make_buffer_span(buffer.data(), buffer.size());
    auto subspan = span.subspan(4, 8);

    EXPECT_EQ(subspan.size(), 8);
    EXPECT_EQ(subspan[0], std::byte{4});
    EXPECT_EQ(subspan[7], std::byte{11});
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-bounds-constant-array-index)

} // namespace
