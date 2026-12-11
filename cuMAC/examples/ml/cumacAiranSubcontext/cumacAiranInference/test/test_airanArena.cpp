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

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <numeric>
#include <vector>

#include <cuda.h>
#include <gtest/gtest.h>

#include "airanArena.h"
#include "airanIoPlan.h"
#include "airanUtil.h"

namespace cumac_ml::airan {
namespace {

// Fake platform: "device" memory is page-aligned host memory, so the arenas run on the CPU.
int g_allocs = 0;
int g_failPin = 0;
int g_failFree   = 0;  ///< frees that fail (keeping the memory) before they succeed again
int g_failZero   = 0;  ///< zero-fills that fail
int g_failUnpin  = 0;  ///< unpins that fail
int g_unpinCalls = 0;
int g_streams    = 0;  ///< transfer streams not yet destroyed
int g_failDestroyStream = 0;  ///< stream destructions that fail (keeping the stream)

int fakeAlloc(void** ptr, uint64_t bytes) noexcept
{
    *ptr = std::aligned_alloc(GPU_PAGE_BYTES, (bytes + GPU_PAGE_BYTES - 1U) / GPU_PAGE_BYTES * GPU_PAGE_BYTES);
    g_allocs += *ptr != nullptr ? 1 : 0;
    return *ptr != nullptr ? 0 : 1;
}

int fakeFree(void* ptr) noexcept
{
    if (g_failFree > 0) {
        --g_failFree;
        return 1;
    }
    std::free(ptr);
    --g_allocs;
    return 0;
}

int fakeSync(void*, uint64_t) noexcept { return 0; }

int g_streamToken = 0;

int fakeCreateStream(CUstream* stream) noexcept
{
    *stream = reinterpret_cast<CUstream>(&g_streamToken);
    ++g_streams;
    return 0;
}

int fakeDestroyStream(CUstream) noexcept
{
    if (g_failDestroyStream > 0) {
        --g_failDestroyStream;
        return 1;
    }
    --g_streams;
    return 0;
}

int fakeD2H(CUstream, void* dst, uint64_t device, uint64_t bytes) noexcept
{
    std::memcpy(dst, reinterpret_cast<const void*>(device), bytes);
    return 0;
}

int fakeH2D(CUstream, uint64_t device, const void* src, uint64_t bytes) noexcept
{
    std::memcpy(reinterpret_cast<void*>(device), src, bytes);
    return 0;
}

int fakeZero(CUstream, void* ptr, uint64_t bytes) noexcept
{
    if (g_failZero > 0) {
        --g_failZero;
        return 1;
    }
    std::memset(ptr, 0, bytes);
    return 0;
}

int fakeHostDevicePointer(uint64_t* device, void* host) noexcept
{
    *device = reinterpret_cast<uint64_t>(host);
    return 0;
}

int g_gdrToken = 0;
void* fakeGdrOpen() noexcept { return &g_gdrToken; }
int fakeGdrClose(void*) noexcept { return 0; }
uint64_t g_pinned = 0;
uint64_t g_pinnedBytes = 0;

int fakeGdrPin(void*, uint64_t addr, uint64_t bytes, uint64_t* mh) noexcept
{
    if (g_failPin != 0) {
        return 1;
    }
    g_pinned      = addr;
    g_pinnedBytes = bytes;
    *mh           = 1;
    return 0;
}

int fakeGdrUnpin(void*, uint64_t) noexcept
{
    ++g_unpinCalls;
    if (g_failUnpin > 0) {
        --g_failUnpin;
        return 1;
    }
    return 0;
}

int fakeGdrMap(void*, uint64_t, void** va, uint64_t) noexcept
{
    *va = reinterpret_cast<void*>(g_pinned);  // the CPU mapping is the memory itself
    return 0;
}

int fakeGdrUnmap(void*, uint64_t, void*, uint64_t) noexcept { return 0; }

int fakeGdrInfo(void*, uint64_t, GdrMapInfo* out) noexcept
{
    out->va         = g_pinned;
    out->mappedSize = g_pinnedBytes;
    out->pageSize   = static_cast<uint32_t>(GPU_PAGE_BYTES);
    return 0;
}

int fakeCopy(uint64_t, void* dst, const void* src, uint64_t bytes) noexcept
{
    std::memcpy(dst, src, bytes);
    return 0;
}

const CudaMemApi FAKE_CUDA{fakeAlloc,   fakeFree, fakeSync, fakeCreateStream, fakeDestroyStream,
                           fakeD2H,     fakeH2D,  fakeZero};
const HostMemApi FAKE_HOST{fakeAlloc, fakeFree, fakeHostDevicePointer};
const GdrApi     FAKE_GDR{fakeGdrOpen, fakeGdrClose, fakeGdrPin, fakeGdrUnpin, fakeGdrMap,
                      fakeGdrUnmap, fakeGdrInfo, fakeCopy,     fakeCopy};

class AiranArenaFake : public ::testing::TestWithParam<IoMode> {};

TEST_P(AiranArenaFake, WriteReadAndBounds)
{
    g_allocs = 0;
    std::unique_ptr<IoArena> arena;
    const ArenaPlatform platform{&FAKE_CUDA, &FAKE_HOST, &FAKE_GDR};
    ASSERT_EQ(createArena(GetParam(), ArenaRequest{2 * GPU_PAGE_BYTES, 0, 0}, platform, &arena), Status::OK);
    ASSERT_TRUE(arena->isOpen());
    EXPECT_EQ(arena->mode(), GetParam());
    EXPECT_EQ(arena->sizeBytes(), 2 * GPU_PAGE_BYTES);
    std::vector<uint8_t> in(1000);
    std::iota(in.begin(), in.end(), uint8_t{1});
    std::vector<uint8_t> out(in.size(), 0);
    ASSERT_EQ(arena->writeToGpu(4096, in.data(), in.size()), Status::OK);
    ASSERT_EQ(arena->readFromGpu(4096, out.data(), out.size()), Status::OK);
    EXPECT_EQ(in, out);
    if (GetParam() != IoMode::PinnedHost) {
        // The write landed in the memory the kernels use.
        EXPECT_EQ(std::memcmp(reinterpret_cast<const void*>(arena->deviceBase() + 4096), in.data(), in.size()), 0);
    } else {
        EXPECT_NE(arena->hostAliasDeviceBase(), 0U);
        EXPECT_EQ(arena->hostPinnedBytes(), 2 * GPU_PAGE_BYTES);
    }
    EXPECT_EQ(arena->writeToGpu(2 * GPU_PAGE_BYTES - 10, in.data(), 11), Status::INVALID_INPUT);
    EXPECT_EQ(arena->readFromGpu(0, out.data(), 0), Status::INVALID_INPUT);
    ASSERT_EQ(arena->close(), Status::OK);
    EXPECT_FALSE(arena->holdsResources());
    EXPECT_EQ(arena->writeToGpu(0, in.data(), 1), Status::INVALID_STATE);
    EXPECT_EQ(g_allocs, 0);
    EXPECT_EQ(g_streams, 0);
}

TEST_P(AiranArenaFake, RejectsBadRequestsAndBudgets)
{
    std::unique_ptr<IoArena> arena;
    const ArenaPlatform platform{&FAKE_CUDA, &FAKE_HOST, &FAKE_GDR};
    EXPECT_EQ(createArena(GetParam(), ArenaRequest{100, 0, 0}, platform, &arena), Status::INVALID_INPUT);
    EXPECT_EQ(createArena(GetParam(), ArenaRequest{GPU_PAGE_BYTES, GPU_PAGE_BYTES / 2, 0}, platform, &arena),
              Status::INVALID_INPUT);
    EXPECT_EQ(arena, nullptr);
}

TEST_P(AiranArenaFake, IncompleteCleanupHandsTheArenaOver)
{
    g_allocs   = 0;
    g_failZero = 1;  // initialize fails ...
    g_failFree = 1;  // ... and so does the first free of its cleanup
    std::unique_ptr<IoArena> arena;
    const ArenaPlatform platform{&FAKE_CUDA, &FAKE_HOST, &FAKE_GDR};
    EXPECT_EQ(createArena(GetParam(), ArenaRequest{GPU_PAGE_BYTES, 0, 0}, platform, &arena), Status::CUDA_ERROR);
    ASSERT_NE(arena, nullptr);
    EXPECT_FALSE(arena->isOpen());
    EXPECT_TRUE(arena->holdsResources());
    EXPECT_EQ(arena->close(), Status::OK);
    EXPECT_FALSE(arena->holdsResources());
    EXPECT_EQ(g_allocs, 0);
    EXPECT_EQ(g_streams, 0);
}

TEST_P(AiranArenaFake, FailedStreamDestroyIsReportedAndRetried)
{
    g_allocs  = 0;
    g_streams = 0;
    // PinnedHost and GdrCopy destroy their stream at the end of initialize(): that failure leaves it to close().
    g_failDestroyStream = GetParam() == IoMode::Device ? 1 : 2;
    std::unique_ptr<IoArena> arena;
    const ArenaPlatform platform{&FAKE_CUDA, &FAKE_HOST, &FAKE_GDR};
    ASSERT_EQ(createArena(GetParam(), ArenaRequest{GPU_PAGE_BYTES, 0, 0}, platform, &arena), Status::OK);
    EXPECT_EQ(arena->close(), Status::CUDA_ERROR);
    EXPECT_EQ(g_allocs, 0);
    EXPECT_TRUE(arena->holdsResources());  // the stream alone
    EXPECT_EQ(arena->close(), Status::OK);
    EXPECT_FALSE(arena->holdsResources());
    EXPECT_EQ(g_streams, 0);
    g_failDestroyStream = 0;
}

INSTANTIATE_TEST_SUITE_P(Modes, AiranArenaFake, ::testing::Values(IoMode::Device, IoMode::PinnedHost, IoMode::GdrCopy));

TEST(AiranArenaGdrFake, FailedUnpinReleasesTheHandle)
{
    g_allocs     = 0;
    g_unpinCalls = 0;
    g_failUnpin  = 1;
    std::unique_ptr<IoArena> arena;
    const ArenaPlatform platform{&FAKE_CUDA, &FAKE_HOST, &FAKE_GDR};
    ASSERT_EQ(createArena(IoMode::GdrCopy, ArenaRequest{GPU_PAGE_BYTES, 0, 0}, platform, &arena), Status::OK);
    EXPECT_EQ(arena->close(), Status::IO_ERROR);
    EXPECT_EQ(arena->close(), Status::OK);  // the retry frees the rest without unpinning the freed handle again
    EXPECT_EQ(g_unpinCalls, 1);
    EXPECT_FALSE(arena->holdsResources());
    EXPECT_EQ(g_allocs, 0);
}

TEST(AiranArenaGdrFake, FailedPinReleasesEverything)
{
    g_allocs  = 0;
    g_failPin = 1;
    std::unique_ptr<IoArena> arena;
    const ArenaPlatform platform{&FAKE_CUDA, &FAKE_HOST, &FAKE_GDR};
    EXPECT_EQ(createArena(IoMode::GdrCopy, ArenaRequest{GPU_PAGE_BYTES, 0, 0}, platform, &arena), Status::IO_ERROR);
    EXPECT_EQ(arena, nullptr);
    EXPECT_EQ(g_allocs, 0);
    EXPECT_EQ(g_streams, 0);
    g_failPin = 0;
}

/// Whether a CUDA device exists. Only a CUDA without devices counts as "no": a CUDA that cannot be queried fails the
/// calling test.
bool haveGpu()
{
    CUresult result = cuInit(0);
    int      count  = 0;
    if (result == CUDA_SUCCESS) {
        result = cuDeviceGetCount(&count);
    }
    if (result == CUDA_ERROR_NO_DEVICE) {
        return false;
    }
    EXPECT_EQ(result, CUDA_SUCCESS) << "CUDA cannot be queried: " << cuResultName(result);
    return result == CUDA_SUCCESS && count > 0;
}

/// Whether GDRCopy can run here: its library loads and its kernel driver is present.
bool gdrCopyAvailable()
{
    std::error_code ec;
    return realGdrApi() != nullptr && std::filesystem::exists("/dev/gdrdrv", ec);
}

class AiranArenaReal : public ::testing::TestWithParam<IoMode> {};

TEST_P(AiranArenaReal, WriteReadOnTheDevice)
{
    if (!haveGpu()) {
        GTEST_SKIP() << "no CUDA device";
    }
    if (GetParam() == IoMode::GdrCopy && !gdrCopyAvailable()) {
        GTEST_SKIP() << "GDRCopy is not available here: " << realGdrApiError();
    }
    ASSERT_EQ(makeDeviceCurrent(0), Status::OK);
    std::unique_ptr<IoArena> arena;
    ASSERT_EQ(createArena(GetParam(), ArenaRequest{GPU_PAGE_BYTES, 0, 0}, ArenaPlatform{}, &arena), Status::OK);
    std::vector<uint8_t> in(4096);
    std::iota(in.begin(), in.end(), uint8_t{3});
    std::vector<uint8_t> out(in.size(), 0);
    ASSERT_EQ(arena->writeToGpu(256, in.data(), in.size()), Status::OK);
    ASSERT_EQ(arena->readFromGpu(256, out.data(), out.size()), Status::OK);
    EXPECT_EQ(in, out);
    if (GetParam() != IoMode::PinnedHost) {
        // The write landed in the device memory: read it back without the arena.
        std::vector<uint8_t> viaCuda(in.size(), 0);
        ASSERT_EQ(cuMemcpyDtoH(viaCuda.data(), static_cast<CUdeviceptr>(arena->deviceBase() + 256), viaCuda.size()),
                  CUDA_SUCCESS);
        EXPECT_EQ(viaCuda, in);
    }
    EXPECT_EQ(arena->close(), Status::OK);
}

INSTANTIATE_TEST_SUITE_P(Modes, AiranArenaReal, ::testing::Values(IoMode::Device, IoMode::PinnedHost, IoMode::GdrCopy));

}  // namespace
}  // namespace cumac_ml::airan
