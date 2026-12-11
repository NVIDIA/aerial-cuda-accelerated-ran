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

#include <array>
#include <iostream>
#include <string>
#include <string_view>

namespace {

enum class QueryResult { success, failure, nullMap, nullName, emptyName };

struct QueryCase final
{
    QueryResult result{};
    std::string_view expectedPath{};
    std::string_view expectedWarning{};
};

} // namespace

int main()
{
    constexpr std::string_view configured{"lib_ml_bfw_runtime.so"};
    constexpr std::string_view resolved{"/synthetic/models/lib_ml_bfw_runtime.so"};
    constexpr std::string_view emptyPathWarning{"loader returned an empty object path"};
    static constexpr std::array cases{
        QueryCase{.result = QueryResult::success, .expectedPath = resolved},
        QueryCase{.result = QueryResult::failure, .expectedPath = configured,
                  .expectedWarning = "synthetic query failure"},
        QueryCase{.result = QueryResult::nullMap, .expectedPath = configured,
                  .expectedWarning = emptyPathWarning},
        QueryCase{.result = QueryResult::nullName, .expectedPath = configured,
                  .expectedWarning = emptyPathWarning},
        QueryCase{.result = QueryResult::emptyName, .expectedPath = configured,
                  .expectedWarning = emptyPathWarning}};

    int failures{};
    for(const auto& test : cases)
    {
        int owner{};
        std::string loaderPath{resolved};
        if(test.result == QueryResult::emptyName)
        {
            loaderPath.clear();
        }
        link_map object{};
        object.l_name = test.result == QueryResult::nullName ? nullptr : loaderPath.data();
        int errorCalls{};
        bool queryArgumentsValid{};
        std::string warning{};
        int warningCalls{};

        const auto actual{cuphy::detail::loadedLibraryPath(
            &owner, configured,
            [&](void* const handle, const int request, void* const output) {
                queryArgumentsValid = handle == &owner && request == RTLD_DI_LINKMAP
                    && errorCalls == 1; // Stale loader errors must be cleared first.
                *static_cast<link_map**>(output) =
                    test.result == QueryResult::nullMap ? nullptr : &object;
                return test.result == QueryResult::failure ? -1 : 0;
            },
            [&]() -> const char* {
                ++errorCalls;
                if(errorCalls == 1)
                {
                    return "stale error from an earlier loader call";
                }
                return test.result == QueryResult::failure ? "synthetic query failure" : nullptr;
            },
            [&](const char* const text) {
                ++warningCalls;
                warning = text;
            })};

        // The returned string must own its characters, not borrow l_name.
        loaderPath.assign("changed after query");
        const bool warned{!test.expectedWarning.empty()};
        if(!queryArgumentsValid || actual != test.expectedPath
           || warning != test.expectedWarning || warningCalls != (warned ? 1 : 0)
           || errorCalls != (warned ? 2 : 1))
        {
            std::cerr << "FAIL: loader path case=" << static_cast<int>(test.result)
                      << " path='" << actual << "' warning='" << warning
                      << "' warning_calls=" << warningCalls
                      << " error_calls=" << errorCalls << '\n';
            ++failures;
        }
    }
    return failures == 0 ? 0 : 1;
}
