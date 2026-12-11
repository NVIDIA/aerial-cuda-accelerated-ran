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

#include "ml_chest_test_allocation.hpp"
#include "ml_chest_embedded_weights.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

namespace {
char last_dir[128]{};
bool fail_directories = false;
bool fail_first_directory = false;
bool deny_after_directory = false;
int directory_calls = 0;
int blob_calls = 0;
int throw_at_blob = 0;
int block_file_at_blob = 0;

void require(bool condition, const char* message)
{
    if (!condition) {
        std::fprintf(stderr, "%s\n", message);
        std::abort();
    }
}

char* test_mkdtemp(char* path)
{
    ++directory_calls;
    if (fail_directories || (fail_first_directory && directory_calls == 1)) {
        errno = EACCES;
        return nullptr;
    }
    char* result = ::mkdtemp(path);
    require(result != nullptr, "fixture cannot create a staging directory");
    std::snprintf(last_dir, sizeof(last_dir), "%s", result);
    if (deny_after_directory) {
        allocation_probe::deny = true;
    }
    return result;
}
}

// Intercept only this compilation of the actual helper; production has no fault switches.
#define mkdtemp test_mkdtemp
#include "ml_chest_staged_params.hpp"
#undef mkdtemp

namespace mlbased {
namespace {
EmbeddedBlob test_blob()
{
    ++blob_calls;
    if (blob_calls == throw_at_blob) {
        throw std::bad_alloc();
    }
    if (blob_calls == block_file_at_blob) {
        char path[160];
        const char* name = blob_calls == 2 ? "params.idx" : "hc_numerics.json";
        std::snprintf(path, sizeof(path), "%s/%s", last_dir, name);
        require(::symlink("/dev/null/not-a-directory", path) == 0, "cannot inject file-open failure");
    }
    static constexpr unsigned char data[] = {1, 2, 3, 4};
    return {data, sizeof(data)};
}
}
EmbeddedBlob embeddedParamsBin() { return test_blob(); }
EmbeddedBlob embeddedParamsIdx() { return test_blob(); }
EmbeddedBlob embeddedHcNumerics() { return test_blob(); }
}

namespace {
void require_removed()
{
    struct stat status{};
    require(last_dir[0] && ::stat(last_dir, &status) != 0 && errno == ENOENT,
            "staging directory or partial files leaked");
}

void cleanup_test(int fail_blob, bool deny_from_creation, bool fallback)
{
    blob_calls = 0;
    directory_calls = 0;
    throw_at_blob = fail_blob;
    deny_after_directory = deny_from_creation;
    fail_first_directory = fallback;
    const auto before = allocation_probe::rejected;
    std::string error;
    bool caught = false;
    try {
        mlbased::detail::StagedParams staged;
        require(staged.dir()[0] == '\0', "uncreated directory was published");
        require(staged.stage(error), "staging failed");
        require(std::strcmp(staged.dir(), last_dir) == 0, "wrong staging directory");
        if (!fail_blob) {
            for (const char* name : {"params.bin", "params.idx", "hc_numerics.json"}) {
                char path[160];
                std::snprintf(path, sizeof(path), "%s/%s", last_dir, name);
                struct stat status{};
                require(::stat(path, &status) == 0 && status.st_size == 4, "staged file missing or truncated");
            }
        }
        allocation_probe::deny = true;
    } catch (const std::bad_alloc&) {
        caught = true;
    }
    const auto rejected = allocation_probe::rejected - before;
    allocation_probe::deny = false;
    require(caught == (fail_blob != 0), "unexpected staging allocation failure");
    require(rejected == 0, "staging ownership or cleanup attempted a heap allocation");
    require_removed();
    require(directory_calls == (fallback ? 2 : 1), "directory fallback not exercised");
}

void write_failure_test(int fail_blob, bool deny_error_allocation)
{
    blob_calls = 0;
    directory_calls = 0;
    throw_at_blob = 0;
    block_file_at_blob = fail_blob;
    deny_after_directory = deny_error_allocation;
    fail_first_directory = false;
    std::string error;
    bool caught = false;
    try {
        mlbased::detail::StagedParams staged;
        require(!staged.stage(error), "file-open failure was lost");
        require(!error.empty(), "file-open failure lost its diagnostic");
    } catch (const std::bad_alloc&) {
        caught = true;
    }
    allocation_probe::deny = false;
    require(caught == deny_error_allocation, "file error allocation was not exercised");
    require_removed();
    block_file_at_blob = 0;
}
}

int main()
{
    std::set_terminate([] {
        std::fputs("staging cleanup unexpectedly terminated\n", stderr);
        std::_Exit(86);
    });
    // No directory, full stage, and every partially written prefix, under allocation denial.
    {
        mlbased::detail::StagedParams empty;
        allocation_probe::deny = true;
    }
    allocation_probe::deny = false;
    for (int fail_blob : {0, 1, 2, 3}) {
        cleanup_test(fail_blob, false, false);
    }
    // mkdtemp succeeded: ownership and all later path construction must need no new.
    cleanup_test(0, true, false);
    cleanup_test(0, true, true);
    for (int fail_blob : {2, 3}) {
        write_failure_test(fail_blob, false);
        write_failure_test(fail_blob, true);
    }
    fail_directories = true;
    directory_calls = 0;
    {
        mlbased::detail::StagedParams staged;
        std::string error;
        require(!staged.stage(error) && !error.empty() && !staged.dir()[0], "directory failure was lost");
    }
    require(directory_calls == 2, "both staging bases were not tried");
    std::puts("staged params: partial-stage, fallback and cleanup bad_alloc regressions PASS");
}
