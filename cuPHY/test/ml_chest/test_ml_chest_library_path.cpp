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

#include "ml_library_path.hpp"

#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>

#include <gtest/gtest.h>

namespace {

enum class QueryResult { Success, Failure, NullPath, EmptyPath };

struct QueryCase final {
    QueryResult result{};
    std::string_view expected_path{};
    std::string_view expected_warning{};
};

class MlChestLibraryPathTest : public ::testing::TestWithParam<QueryCase> {};

TEST_P(MlChestLibraryPathTest, OwnsPathAndPreservesConfiguredNameOnFailure)
{
    const auto test = GetParam();
    int owner{};
    std::string configured{"libml_chest_runtime.so"};
    std::string loaderPath{"/synthetic/models/libml_chest_runtime.so"};
    if (test.result == QueryResult::EmptyPath) {
        loaderPath.clear();
    }
    int errorCalls{};
    int warningCalls{};
    std::string warning{};
    const auto actual = cuphy::detail::loadedLibraryPath(
        &owner, configured,
        [&](void* const handle) -> const char* {
            EXPECT_EQ(handle, &owner);
            EXPECT_EQ(errorCalls, 1); // Clear stale loader errors before the query.
            return test.result == QueryResult::Failure || test.result == QueryResult::NullPath
                       ? nullptr : loaderPath.c_str();
        },
        [&]() -> const char* {
            ++errorCalls;
            if (errorCalls == 1) {
                return "stale error from an earlier loader call";
            }
            return test.result == QueryResult::Failure ? "synthetic query failure" : nullptr;
        },
        [&](const char* const text) {
            ++warningCalls;
            warning = text;
        });

    // Neither the configured name nor loader-owned text may escape by reference.
    configured.assign("changed configured name");
    loaderPath.assign("changed loader name");
    EXPECT_EQ(actual, test.expected_path);
    EXPECT_EQ(warning, test.expected_warning);
    EXPECT_EQ(warningCalls, test.expected_warning.empty() ? 0 : 1);
    EXPECT_EQ(errorCalls, test.expected_warning.empty() ? 1 : 2);
}

INSTANTIATE_TEST_SUITE_P(LoaderResults, MlChestLibraryPathTest, ::testing::Values(
    QueryCase{.result = QueryResult::Success,
              .expected_path = "/synthetic/models/libml_chest_runtime.so"},
    QueryCase{.result = QueryResult::Failure,
              .expected_path = "libml_chest_runtime.so", .expected_warning = "synthetic query failure"},
    QueryCase{.result = QueryResult::NullPath,
              .expected_path = "libml_chest_runtime.so", .expected_warning = "loader returned an empty object path"},
    QueryCase{.result = QueryResult::EmptyPath,
              .expected_path = "libml_chest_runtime.so", .expected_warning = "loader returned an empty object path"}));

TEST(MlChestLibraryPath, QueryExceptionsPropagate)
{
    EXPECT_THROW(std::ignore = cuphy::detail::loadedLibraryPath(
        nullptr, "libml_chest_runtime.so",
        [](void*) -> const char* { throw std::runtime_error{"synthetic query exception"}; },
        []() -> const char* { return nullptr; },
        [](const char*) {}), std::runtime_error);
}

TEST(MlChestLibraryPath, WarningExceptionsPropagate)
{
    EXPECT_THROW(std::ignore = cuphy::detail::loadedLibraryPath(
        nullptr, "libml_chest_runtime.so",
        [](void*) -> const char* { return nullptr; },
        []() -> const char* { return nullptr; },
        [](const char*) { throw std::runtime_error{"synthetic warning exception"}; }), std::runtime_error);
}

} // namespace
