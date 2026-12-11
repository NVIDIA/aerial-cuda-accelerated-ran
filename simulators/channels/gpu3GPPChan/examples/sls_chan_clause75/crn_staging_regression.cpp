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

#include "sls_chan_crn.cuh"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
using gpu3gppchan::detail::CrnConfig;
using gpu3gppchan::detail::SpatialCrnFields;

constexpr std::size_t gridPoints = 8 * 8;
constexpr std::size_t gridBytes = gridPoints * sizeof(float);

struct Injection final {
    bool enabled{}; //!< Whether test-only CUDA interception is active.
    std::size_t freeBytes{}; //!< Upper bound on reported free GPU memory, in bytes.
    CUstream stream{}; //!< Stream whose field transfers are counted and may fail.
    unsigned fieldCopies{}; //!< Number of matching field-copy submissions observed.
    unsigned failCopy{}; //!< One-based copy to fail; zero disables transfer failure.
    bool fired{}; //!< Whether the requested transfer failure was injected.
};
thread_local Injection injection;

/** Restrict fault injection to this scope and clear it on exit, including exceptions. */
class ScopedInjection final {
public:
    /** Enable injection with a free-memory cap and optional failing field copy.
     * @param[in] freeBytes Maximum free GPU bytes reported by the wrapper.
     * @param[in] stream Explicit stream whose field transfers are intercepted.
     * @param[in] failCopy One-based transfer to fail; zero leaves transfers unchanged.
     */
    ScopedInjection(std::size_t freeBytes, CUstream stream, unsigned failCopy = 0)
    {
        injection = {true, freeBytes, stream, 0, failCopy, false};
    }
    /** Clear the injection state when the scope ends. */
    ~ScopedInjection() { injection = {}; }
    /** Disallow copying the owner of the thread-local injection state. */
    ScopedInjection(const ScopedInjection&) = delete;
    /** Disallow replacing the owner of the thread-local injection state. */
    ScopedInjection& operator=(const ScopedInjection&) = delete;
};

/** Throw std::runtime_error with message when condition is false. */
void require(bool condition, const char* message)
{
    if (!condition) { throw std::runtime_error(message); }
}

/** Require a successful CUDA result, throwing std::runtime_error otherwise. */
void check(CUresult result)
{
    require(result == CUDA_SUCCESS, "CRN staging regression: CUDA copy failed");
}

/** Return the fixture field count for the configured sites and indoor floors. */
std::size_t fieldCount(const CrnConfig& config, std::size_t floors)
{
    return config.sites * (2 + floors); // One parameter per category in this fixture.
}

/** Return GPU metadata bytes for the specified field and floor counts. */
std::size_t metadataBytes(std::size_t fields, std::size_t floors)
{
    return fields * (sizeof(float*) + sizeof(float)) + floors * sizeof(int);
}

/** Copy count completed GPU fields into a contiguous host vector.
 * @param[in] fields Ready GPU field bank.
 * @param[in] count Number of 8-by-8 fields to read from the bank.
 * @return All field values in field-index order.
 * @throws std::runtime_error If a CUDA copy fails.
 */
std::vector<float> readFields(const SpatialCrnFields& fields, std::size_t count)
{
    const auto view = fields.deviceView();
    std::vector<const float*> pointers(count);
    check(cuMemcpyDtoH(pointers.data(), reinterpret_cast<CUdeviceptr>(view.grids),
        count * sizeof(float*)));
    std::vector<float> values(count * gridPoints);
    for (std::size_t i = 0; i < count; ++i) {
        check(cuMemcpyDtoH(values.data() + i * gridPoints,
            reinterpret_cast<CUdeviceptr>(pointers[i]), gridBytes));
    }
    return values;
}

/** Require byte-for-byte equality with the complete host reference field bank. */
void sameFields(const SpatialCrnFields& fields, const std::vector<float>& expected)
{
    const auto actual = readFields(fields, expected.size() / gridPoints);
    require(std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)) == 0,
        "CRN staging regression: fields differ from clean direct generation");
}
} // namespace

/** Linker alias for the original CUDA free/total-memory query; returns its status. */
extern "C" CUresult __real_cuMemGetInfo_v2(std::size_t*, std::size_t*);
/** Query real GPU memory and cap the free-byte result while injection is enabled.
 * @param[out] freeBytes Free GPU bytes, capped by the active test setting.
 * @param[out] totalBytes Total GPU bytes reported by CUDA.
 * @return The original CUDA query status.
 */
extern "C" CUresult __wrap_cuMemGetInfo_v2(std::size_t* freeBytes, std::size_t* totalBytes)
{
    const auto result = __real_cuMemGetInfo_v2(freeBytes, totalBytes);
    if (result == CUDA_SUCCESS && injection.enabled) {
        *freeBytes = std::min(*freeBytes, injection.freeBytes);
    }
    return result;
}

/** Linker alias for the original asynchronous device-to-host copy; returns its status. */
extern "C" CUresult __real_cuMemcpyDtoHAsync_v2(void*, CUdeviceptr, std::size_t, CUstream);
/** Inject a selected field-copy failure, forwarding all other copies to CUDA.
 * @param[out] destination Host destination for a forwarded copy.
 * @param[in] source Device source address.
 * @param[in] bytes Number of bytes requested.
 * @param[in] stream Stream receiving the copy.
 * @return CUDA_ERROR_OUT_OF_MEMORY for the injected failure, otherwise the CUDA status.
 */
extern "C" CUresult __wrap_cuMemcpyDtoHAsync_v2(void* destination, CUdeviceptr source,
    std::size_t bytes, CUstream stream)
{
    if (injection.enabled && stream == injection.stream && bytes == gridBytes) {
        ++injection.fieldCopies;
        if (injection.failCopy != 0 && injection.fieldCopies == injection.failCopy) {
            injection.fired = true;
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
    }
    return __real_cuMemcpyDtoHAsync_v2(destination, source, bytes, stream);
}

/** Verify forced staging, capacity rejection and failed-transfer retries.
 * Uses production objects linked into the Clause 7.5 GPU test.
 * @param[in] stream Explicit CUDA stream in the current GPU context.
 * @throws std::exception If generation, copying or a regression assertion fails.
 */
void crnStagingRegression(CUstream stream)
{
    CrnConfig config;
    config.maxX = 7;
    config.maxY = 7;
    config.sites = 64;
    config.seed = 123;
    config.stream = stream;
    for (auto& distances : config.distances) { distances = {0.0f}; }

    std::vector<float> expected;
    std::size_t generationBytes{};
    {
        SpatialCrnFields direct{config};
        direct.regenerate(1, {0, 1});
        expected = readFields(direct, fieldCount(config, 2));
        generationBytes = direct.memoryUsage().generationWorkspaceBytes;
    }
    /** Compute staged-generation capacity, including metadata and an output field. */
    const auto capacity = [&](std::size_t floors) {
        const auto count = fieldCount(config, floors);
        return std::max(count * gridBytes, generationBytes + 1024) +
            metadataBytes(count, floors) + gridBytes;
    };
    require(capacity(1) < fieldCount(config, 1) * gridBytes +
        metadataBytes(fieldCount(config, 1), 1) + generationBytes,
        "CRN staging fixture must force the staged path");

    // Both retained-bank rejection and the staged-generation boundary must fail
    // before field or pinned transfer storage is allocated.
    for (const auto limit : {fieldCount(config, 1) * gridBytes +
             metadataBytes(fieldCount(config, 1), 1) - 1, capacity(1) - 1}) {
        SpatialCrnFields fields{config};
        ScopedInjection fault{limit, stream};
        bool rejected = false;
        try { fields.regenerate(0, {0}); }
        catch (const std::length_error&) { rejected = true; }
        require(rejected, "CRN staging regression: insufficient capacity accepted");
        require(fields.memoryUsage().fieldBytes == 0 && fields.memoryUsage().pinnedHostBytes == 0,
            "CRN staging regression: capacity rejection allocated field storage");
    }
    {
        SpatialCrnFields staged{config};
        ScopedInjection fault{capacity(2), stream};
        staged.regenerate(1, {0, 1});
        require(injection.fieldCopies > 0, "CRN staging regression: staging was not exercised");
        sameFields(staged, expected);
    }
    // An interrupted one-floor attempt leaves partially populated host copies.
    // Adding a floor increases the resident prefix; stale copies must never be
    // restored over those freshly generated resident fields on a staged retry.
    for (const bool stagedRetry : {true, false}) {
        SpatialCrnFields retry{config};
        {
            ScopedInjection fault{capacity(1), stream, 2};
            bool rejected = false;
            try { retry.regenerate(0, {0}); }
            catch (const std::exception&) { rejected = true; }
            require(rejected && injection.fired,
                "CRN staging regression: transfer failure was not injected");
        }
        if (stagedRetry) {
            const auto memory = retry.memoryUsage();
            // regenerate() adds reusable allocations to the reported free bytes.
            const auto reusable = memory.fieldBytes + memory.metadataBytes;
            require(capacity(2) >= reusable, "Invalid retry capacity fixture");
            ScopedInjection fault{capacity(2) - reusable, stream};
            retry.regenerate(1, {0, 1});
            require(injection.fieldCopies > 0, "CRN staging regression: retry did not stage");
        } else {
            retry.regenerate(1, {0, 1});
        }
        sameFields(retry, expected);
    }
    std::puts("CRN forced staging, capacity rejection and transfer-failure retries passed");
}
