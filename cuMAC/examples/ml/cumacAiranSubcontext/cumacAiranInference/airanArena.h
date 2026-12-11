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

#ifndef CUMAC_AIRAN_INFERENCE_ARENA_H_
#define CUMAC_AIRAN_INFERENCE_ARENA_H_

// The I/O arena of cumacAiranInference in its three modes (IoMode). The layout (IoPlan) is the same in all of them; a mode
// only decides how the CPU's bytes reach the GPU and back. Everything is allocated, pinned and mapped in initialize();
// writeToGpu() and readFromGpu() allocate nothing. Owner-thread only.
//   GdrCopy    one device allocation, GDR-pinned and CPU-mapped; libgdrapi is loaded with dlopen on first use.
//   PinnedHost one page-locked, device-mapped host buffer and a device mirror of it; the stage's graph copies the slot into
//              the mirror and the result block back with kernels.
//   Device     one device allocation written and read with CUDA copies on the arena's own non-blocking stream; a write or
//              a read returns once its bytes arrived.

#include <cstdint>
#include <memory>
#include <string>

#include <cuda.h>

#include "airanTypes.h"

namespace cumac_ml::airan {

/// CUDA memory hooks of the arenas (initialization, teardown and the Device mode); replaceable for tests.
/// Every function returns 0 on success and non-zero on failure. The copies and the zero-fill run on the arena's own
/// non-blocking stream and are complete when they return, so later work on any stream sees their bytes.
struct CudaMemApi {
    int (*alloc)(void** ptr, uint64_t bytes) noexcept = nullptr;
    int (*free)(void* ptr) noexcept = nullptr;
    /// Sets CU_POINTER_ATTRIBUTE_SYNC_MEMOPS so CUDA APIs and BAR accesses stay consistent.
    int (*setSyncMemops)(void* ptr, uint64_t bytes) noexcept = nullptr;
    /// A non-blocking stream for the arena's transfers.
    int (*createStream)(CUstream* stream) noexcept = nullptr;
    int (*destroyStream)(CUstream stream) noexcept = nullptr;
    int (*copyDeviceToHost)(CUstream stream, void* dst, uint64_t deviceAddr, uint64_t bytes) noexcept = nullptr;
    int (*copyHostToDevice)(CUstream stream, uint64_t deviceAddr, const void* src, uint64_t bytes) noexcept = nullptr;
    int (*zero)(CUstream stream, void* ptr, uint64_t bytes) noexcept = nullptr;
};

/// Pinned host memory hooks; replaceable for tests. Every function returns 0 on success.
struct HostMemApi {
    /// Page-locked, device-mapped, zero-filled host memory.
    int (*alloc)(void** host, uint64_t bytes) noexcept = nullptr;
    int (*free)(void* host) noexcept = nullptr;
    /// The device alias of an allocation made by alloc().
    int (*devicePointer)(uint64_t* device, void* host) noexcept = nullptr;
};

/// Mapping details reported by GDRCopy after pinning.
struct GdrMapInfo {
    uint64_t va         = 0;  ///< GPU virtual address the mapping starts at (page aligned down).
    uint64_t mappedSize = 0;  ///< Bytes mapped for the CPU.
    uint32_t pageSize   = 0;
};

/// Thin adapter over libgdrapi with opaque handles, so tests can substitute a fake. open() returns a non-null handle on
/// success and nullptr on failure; every other function returns 0 on success. As in libgdrapi, close and unpin release
/// their handle even when they fail.
struct GdrApi {
    void* (*open)() noexcept = nullptr;
    int (*close)(void* gdr) noexcept = nullptr;
    int (*pin)(void* gdr, uint64_t deviceAddr, uint64_t bytes, uint64_t* mh) noexcept = nullptr;
    int (*unpin)(void* gdr, uint64_t mh) noexcept = nullptr;
    int (*map)(void* gdr, uint64_t mh, void** va, uint64_t bytes) noexcept = nullptr;
    int (*unmap)(void* gdr, uint64_t mh, void* va, uint64_t bytes) noexcept = nullptr;
    int (*info)(void* gdr, uint64_t mh, GdrMapInfo* out) noexcept = nullptr;
    int (*copyTo)(uint64_t mh, void* mappedDst, const void* src, uint64_t bytes) noexcept = nullptr;
    int (*copyFrom)(uint64_t mh, void* dst, const void* mappedSrc, uint64_t bytes) noexcept = nullptr;
};

[[nodiscard]] const CudaMemApi* realCudaMemApi() noexcept;
[[nodiscard]] const HostMemApi* realHostMemApi() noexcept;
/// The libgdrapi-backed table; nullptr when the build has no GDRCopy header or the library cannot be loaded
/// (realGdrApiError() says why). The library is never unloaded.
[[nodiscard]] const GdrApi* realGdrApi() noexcept;
[[nodiscard]] const char* realGdrApiError() noexcept;

/// Platform services of an arena; nullptr members select the real ones.
struct ArenaPlatform {
    const CudaMemApi* cuda    = nullptr;
    const HostMemApi* hostMem = nullptr;
    const GdrApi*     gdr     = nullptr;
};

struct ArenaRequest {
    uint64_t mappedBytes       = 0;  ///< Arena size; a non-zero multiple of the GPU page size.
    uint64_t gpuIoBudgetBytes  = 0;  ///< Cap of the device allocation; 0 = no cap.
    uint64_t hostIoBudgetBytes = 0;  ///< Cap of the mapped range or the pinned host buffer; 0 = no cap.
};

class IoArena {
public:
    virtual ~IoArena() = default;

    /// Copies a non-empty range into the arena at `offset`; INVALID_INPUT when out of bounds.
    [[nodiscard]] virtual Status writeToGpu(uint64_t offset, const void* src, uint64_t bytes) noexcept = 0;
    /// Copies a non-empty range out of the arena; INVALID_INPUT when out of bounds.
    [[nodiscard]] virtual Status readFromGpu(uint64_t offset, void* dst, uint64_t bytes) noexcept = 0;
    /// Releases everything; idempotent. The caller drained all GPU work that uses the arena. A failing step keeps its
    /// handle for a later retry and returns its error.
    [[nodiscard]] virtual Status close() noexcept = 0;

    [[nodiscard]] virtual IoMode mode() const noexcept = 0;
    [[nodiscard]] virtual bool isOpen() const noexcept = 0;
    /// True while any resource is still held (also after a failed close()).
    [[nodiscard]] virtual bool holdsResources() const noexcept = 0;
    /// Bytes of the arena the CPU addresses.
    [[nodiscard]] virtual uint64_t sizeBytes() const noexcept = 0;
    /// Bytes of the device allocation behind the arena.
    [[nodiscard]] virtual uint64_t allocatedBytes() const noexcept = 0;
    /// Device address of arena offset 0: where the stage's kernels and the engine read and write.
    [[nodiscard]] virtual uint64_t deviceBase() const noexcept = 0;
    /// PinnedHost only: the device alias of the pinned host buffer (what the copy kernels read and write); 0 otherwise.
    [[nodiscard]] virtual uint64_t hostAliasDeviceBase() const noexcept { return 0; }
    /// PinnedHost only: bytes of pinned host memory held; 0 otherwise.
    [[nodiscard]] virtual uint64_t hostPinnedBytes() const noexcept { return 0; }
};

/**
 * Creates and initializes the arena of a mode: allocates and zero-fills it and proves that the CPU's bytes reach the device
 * memory the kernels use. On failure everything acquired is released; when that cleanup is incomplete, `arena` receives
 * the closed arena that still holds the rest, and the caller retries close() on it (destroying it leaks the rest).
 *
 * @param[in]  mode     the I/O mode
 * @param[in]  request  size and budgets
 * @param[in]  platform services (real ones for null members)
 * @param[out] arena    the open arena; after a failure empty, or a closed arena that still holds resources. It must be empty
 *                      or hold no resources on entry: an arena that still holds some is left alone and INVALID_INPUT
 *                      returned, so its owner can still retry close().
 * @return OK; INVALID_INPUT for a bad request, one over budget or an output arena that still holds resources;
 *         UNSUPPORTED_PROFILE when GDRCopy is not available; IO_ERROR or CUDA_ERROR when a step fails
 */
[[nodiscard]] Status createArena(IoMode mode, const ArenaRequest& request, const ArenaPlatform& platform,
                                 std::unique_ptr<IoArena>* arena);

}  // namespace cumac_ml::airan

#endif  // CUMAC_AIRAN_INFERENCE_ARENA_H_
