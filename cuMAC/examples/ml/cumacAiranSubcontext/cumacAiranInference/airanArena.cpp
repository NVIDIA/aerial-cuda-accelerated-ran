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

#include "airanArena.h"

#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <cuda.h>

#include "airanIoPlan.h"
#include "airanUtil.h"

#ifdef AIRAN_HAVE_GDRCOPY
#include <dlfcn.h>

#include <gdrapi.h>
#endif

namespace cumac_ml::airan {

namespace {

constexpr uint64_t PROBE_PATTERN = 0xA11C0DE5EED5A11FULL;
constexpr uint64_t HOST_PROBE_BYTES = 256;

[[nodiscard]] bool withinBudget(uint64_t bytes, uint64_t budget) noexcept
{
    return budget == 0 || bytes <= budget;
}

[[nodiscard]] bool inBounds(uint64_t offset, uint64_t bytes, uint64_t size) noexcept
{
    return bytes != 0 && offset <= size && bytes <= size - offset;
}

// ------------------------------------------------------------------------------------------- real CUDA and host memory

[[nodiscard]] int ok(CUresult result) noexcept
{
    return result == CUDA_SUCCESS ? 0 : 1;
}

int realAlloc(void** ptr, uint64_t bytes) noexcept
{
    CUdeviceptr d = 0;
    if (cuMemAlloc(&d, static_cast<size_t>(bytes)) != CUDA_SUCCESS) {
        return 1;
    }
    *ptr = reinterpret_cast<void*>(d);
    return 0;
}

int realFree(void* ptr) noexcept
{
    return ok(cuMemFree(reinterpret_cast<CUdeviceptr>(ptr)));
}

int realSetSyncMemops(void* ptr, uint64_t /*bytes*/) noexcept
{
    unsigned int enable = 1;
    return ok(cuPointerSetAttribute(&enable, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, reinterpret_cast<CUdeviceptr>(ptr)));
}

int realCreateStream(CUstream* stream) noexcept
{
    return ok(cuStreamCreate(stream, CU_STREAM_NON_BLOCKING));
}

int realDestroyStream(CUstream stream) noexcept
{
    return ok(cuStreamDestroy(stream));
}

// The transfers drain their stream before returning: from pageable memory an asynchronous copy can return before its DMA
// lands, and the session's stream does not wait for the arena's.
int realCopyDeviceToHost(CUstream stream, void* dst, uint64_t deviceAddr, uint64_t bytes) noexcept
{
    return cuMemcpyDtoHAsync(dst, static_cast<CUdeviceptr>(deviceAddr), static_cast<size_t>(bytes), stream) ==
                       CUDA_SUCCESS &&
                   cuStreamSynchronize(stream) == CUDA_SUCCESS
               ? 0
               : 1;
}

int realCopyHostToDevice(CUstream stream, uint64_t deviceAddr, const void* src, uint64_t bytes) noexcept
{
    return cuMemcpyHtoDAsync(static_cast<CUdeviceptr>(deviceAddr), src, static_cast<size_t>(bytes), stream) ==
                       CUDA_SUCCESS &&
                   cuStreamSynchronize(stream) == CUDA_SUCCESS
               ? 0
               : 1;
}

int realZero(CUstream stream, void* ptr, uint64_t bytes) noexcept
{
    return cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(ptr), 0, static_cast<size_t>(bytes), stream) == CUDA_SUCCESS &&
                   cuStreamSynchronize(stream) == CUDA_SUCCESS
               ? 0
               : 1;
}

int realHostAlloc(void** host, uint64_t bytes) noexcept
{
    void* p = nullptr;
    if (cuMemHostAlloc(&p, static_cast<size_t>(bytes), CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE) !=
        CUDA_SUCCESS) {
        return 1;
    }
    std::memset(p, 0, static_cast<size_t>(bytes));
    *host = p;
    return 0;
}

int realHostFree(void* host) noexcept
{
    return ok(cuMemFreeHost(host));
}

int realHostDevicePointer(uint64_t* device, void* host) noexcept
{
    CUdeviceptr d = 0;
    if (cuMemHostGetDevicePointer(&d, host, 0) != CUDA_SUCCESS) {
        return 1;
    }
    *device = static_cast<uint64_t>(d);
    return 0;
}

const CudaMemApi REAL_CUDA_MEM_API = {realAlloc,        realFree,           realSetSyncMemops,    realCreateStream,
                                      realDestroyStream, realCopyDeviceToHost, realCopyHostToDevice, realZero};
const HostMemApi REAL_HOST_MEM_API = {realHostAlloc, realHostFree, realHostDevicePointer};

[[nodiscard]] bool complete(const CudaMemApi& c) noexcept
{
    return c.alloc && c.free && c.setSyncMemops && c.createStream && c.destroyStream && c.copyDeviceToHost &&
           c.copyHostToDevice && c.zero;
}

/// The non-blocking stream of an arena's transfers: the zero-fill, the alias probes and the Device mode's copies.
class TransferStream final {
public:
    TransferStream() = default;
    ~TransferStream()
    {
        if (!destroy()) {
            AIRAN_LOGE("I/O arena: destroying its transfer stream failed; leaking it");
        }
    }
    TransferStream(const TransferStream&)            = delete;
    TransferStream& operator=(const TransferStream&) = delete;

    [[nodiscard]] bool create(const CudaMemApi& cuda) noexcept
    {
        if (stream_ != nullptr) {
            return false;
        }
        destroy_ = cuda.destroyStream;
        if (cuda.createStream(&stream_) != 0 || stream_ == nullptr) {
            stream_ = nullptr;
            return false;
        }
        return true;
    }
    /// Destroys the stream (CUDA releases it once queued work completed). False when that fails: the stream is kept,
    /// and a later call retries.
    [[nodiscard]] bool destroy() noexcept
    {
        if (stream_ != nullptr) {
            if (destroy_(stream_) != 0) {
                return false;
            }
            stream_ = nullptr;
        }
        return true;
    }
    [[nodiscard]] bool held() const noexcept { return stream_ != nullptr; }
    [[nodiscard]] CUstream get() const noexcept { return stream_; }

private:
    int (*destroy_)(CUstream) noexcept = nullptr;
    CUstream stream_ = nullptr;
};

[[nodiscard]] bool complete(const HostMemApi& h) noexcept
{
    return h.alloc && h.free && h.devicePointer;
}

[[nodiscard]] bool complete(const GdrApi& g) noexcept
{
    return g.open && g.close && g.pin && g.unpin && g.map && g.unmap && g.info && g.copyTo && g.copyFrom;
}

// ---------------------------------------------------------------------------------------------------------- libgdrapi

#ifdef AIRAN_HAVE_GDRCOPY

struct GdrFns {
    gdr_t (*open)(void) = nullptr;
    int (*close)(gdr_t) = nullptr;
    int (*pinBufferV2)(gdr_t, unsigned long, size_t, uint32_t, gdr_mh_t*) = nullptr;
    int (*unpinBuffer)(gdr_t, gdr_mh_t) = nullptr;
    int (*map)(gdr_t, gdr_mh_t, void**, size_t) = nullptr;
    int (*unmap)(gdr_t, gdr_mh_t, void*, size_t) = nullptr;
    int (*getInfoV2)(gdr_t, gdr_mh_t, gdr_info_v2_t*) = nullptr;
    int (*copyToMapping)(gdr_mh_t, void*, const void*, size_t) = nullptr;
    int (*copyFromMapping)(gdr_mh_t, void*, const void*, size_t) = nullptr;
};

template <typename Fn>
bool bindSymbol(void* library, const char* name, Fn* out, std::string* error)
{
    static_assert(sizeof(Fn) == sizeof(void*), "function pointers must fit an object pointer");
    void* symbol = dlsym(library, name);
    if (symbol == nullptr) {
        *error = std::string("missing symbol ") + name;
        return false;
    }
    std::memcpy(out, &symbol, sizeof(symbol));
    return true;
}

bool bindAll(void* library, GdrFns* fns, std::string* error)
{
    return bindSymbol(library, "gdr_open", &fns->open, error) && bindSymbol(library, "gdr_close", &fns->close, error) &&
           bindSymbol(library, "gdr_pin_buffer_v2", &fns->pinBufferV2, error) &&
           bindSymbol(library, "gdr_unpin_buffer", &fns->unpinBuffer, error) &&
           bindSymbol(library, "gdr_map", &fns->map, error) && bindSymbol(library, "gdr_unmap", &fns->unmap, error) &&
           bindSymbol(library, "gdr_get_info_v2", &fns->getInfoV2, error) &&
           bindSymbol(library, "gdr_copy_to_mapping", &fns->copyToMapping, error) &&
           bindSymbol(library, "gdr_copy_from_mapping", &fns->copyFromMapping, error);
}

GdrFns g_fns;  // written once by the loader before the table is handed out

gdr_mh_t toHandle(uint64_t mh) noexcept
{
    gdr_mh_t handle{};
    handle.h = static_cast<unsigned long>(mh);
    return handle;
}

void* gdrOpen() noexcept { return g_fns.open(); }
int gdrClose(void* g) noexcept { return g_fns.close(static_cast<gdr_t>(g)); }

int gdrPin(void* g, uint64_t addr, uint64_t bytes, uint64_t* mh) noexcept
{
    gdr_mh_t handle{};
    const int rc = g_fns.pinBufferV2(static_cast<gdr_t>(g), static_cast<unsigned long>(addr), static_cast<size_t>(bytes),
                                     GDR_PIN_FLAG_DEFAULT, &handle);
    if (rc == 0) {
        *mh = handle.h;
    }
    return rc;
}

int gdrUnpin(void* g, uint64_t mh) noexcept { return g_fns.unpinBuffer(static_cast<gdr_t>(g), toHandle(mh)); }

int gdrMap(void* g, uint64_t mh, void** va, uint64_t bytes) noexcept
{
    return g_fns.map(static_cast<gdr_t>(g), toHandle(mh), va, static_cast<size_t>(bytes));
}

int gdrUnmap(void* g, uint64_t mh, void* va, uint64_t bytes) noexcept
{
    return g_fns.unmap(static_cast<gdr_t>(g), toHandle(mh), va, static_cast<size_t>(bytes));
}

int gdrInfo(void* g, uint64_t mh, GdrMapInfo* out) noexcept
{
    gdr_info_v2_t info{};
    const int rc = g_fns.getInfoV2(static_cast<gdr_t>(g), toHandle(mh), &info);
    if (rc == 0) {
        out->va         = info.va;
        out->mappedSize = info.mapped_size;
        out->pageSize   = info.page_size;
    }
    return rc;
}

int gdrCopyTo(uint64_t mh, void* mappedDst, const void* src, uint64_t bytes) noexcept
{
    return g_fns.copyToMapping(toHandle(mh), mappedDst, src, static_cast<size_t>(bytes));
}

int gdrCopyFrom(uint64_t mh, void* dst, const void* mappedSrc, uint64_t bytes) noexcept
{
    return g_fns.copyFromMapping(toHandle(mh), dst, mappedSrc, static_cast<size_t>(bytes));
}

/// A dlopen handle that is closed unless released: every failure path of the loader closes the candidate it opened.
class LibraryHandle final {
public:
    explicit LibraryHandle(void* handle) noexcept : handle_(handle) {}
    ~LibraryHandle()
    {
        if (handle_ != nullptr) {
            dlclose(handle_);
        }
    }
    LibraryHandle(const LibraryHandle&)            = delete;
    LibraryHandle& operator=(const LibraryHandle&) = delete;
    [[nodiscard]] void* get() const noexcept { return handle_; }
    /// Keeps the library loaded for the life of the process.
    void release() noexcept { handle_ = nullptr; }

private:
    void* handle_ = nullptr;
};

/// Loads libgdrapi once, on first use; thread-safe static initialization. The diagnostic is formatted into a fixed buffer,
/// so the noexcept constructor needs no memory to report a failure.
struct GdrSymbols {
    GdrApi api{};
    bool   loaded = false;
    char   error[256] = "no candidate library";

    GdrSymbols() noexcept
    {
        try {
            std::vector<std::string> candidates = {"libgdrapi.so.2", "libgdrapi.so"};
#ifdef AIRAN_GDRAPI_PATH
            candidates.emplace_back(AIRAN_GDRAPI_PATH);
#endif
            for (const std::string& name : candidates) {
                LibraryHandle library(dlopen(name.c_str(), RTLD_NOW | RTLD_LOCAL));
                if (library.get() == nullptr) {
                    const char* reason = dlerror();
                    std::snprintf(error, sizeof(error), "%s: %s", name.c_str(),
                                  reason != nullptr ? reason : "dlopen failed");
                    continue;
                }
                GdrFns      fns;
                std::string bindError;
                if (!bindAll(library.get(), &fns, &bindError)) {
                    std::snprintf(error, sizeof(error), "%s: %s", name.c_str(), bindError.c_str());
                    continue;
                }
                g_fns    = fns;
                api      = GdrApi{gdrOpen, gdrClose, gdrPin, gdrUnpin, gdrMap, gdrUnmap, gdrInfo, gdrCopyTo, gdrCopyFrom};
                loaded   = true;
                error[0] = '\0';
                library.release();
                return;
            }
        } catch (...) {
            std::snprintf(error, sizeof(error), "%s", "out of memory while loading libgdrapi");
        }
    }
};

const GdrSymbols& loader() noexcept
{
    static const GdrSymbols instance;
    return instance;
}

#endif  // AIRAN_HAVE_GDRCOPY

// ------------------------------------------------------------------------------------------------------- Device arena

class DeviceIoArena final : public IoArena {
public:
    DeviceIoArena() = default;
    ~DeviceIoArena() override
    {
        if (holdsResources()) {
            AIRAN_LOGE("device I/O arena destroyed while still open; leaking it because GPU use is unknown");
        }
    }
    DeviceIoArena(const DeviceIoArena&)            = delete;
    DeviceIoArena& operator=(const DeviceIoArena&) = delete;

    [[nodiscard]] Status initialize(const CudaMemApi& cuda, const ArenaRequest& request) noexcept
    {
        if (!withinBudget(request.mappedBytes, request.gpuIoBudgetBytes)) {
            AIRAN_LOGE("device arena: {} B exceed the GPU I/O budget of {} B", request.mappedBytes, request.gpuIoBudgetBytes);
            return Status::INVALID_INPUT;
        }
        cuda_ = cuda;
        if (!stream_.create(cuda_)) {
            AIRAN_LOGE("device arena: creating its transfer stream failed");
            return Status::CUDA_ERROR;
        }
        if (cuda_.alloc(&base_, request.mappedBytes) != 0 || base_ == nullptr) {
            base_ = nullptr;
            AIRAN_LOGE("device arena: allocating {} B failed", request.mappedBytes);
            (void)close();
            return Status::CUDA_ERROR;
        }
        bytes_ = request.mappedBytes;
        if (cuda_.zero(stream_.get(), base_, bytes_) != 0) {
            AIRAN_LOGE("device arena: zero-filling failed");
            (void)close();
            return Status::CUDA_ERROR;
        }
        ready_ = true;
        return Status::OK;
    }

    [[nodiscard]] Status writeToGpu(uint64_t offset, const void* src, uint64_t bytes) noexcept override
    {
        if (!ready_) {
            return Status::INVALID_STATE;
        }
        if (src == nullptr || !inBounds(offset, bytes, bytes_)) {
            AIRAN_LOGE_LIMITED("device arena write out of bounds: offset={} bytes={} arena={}", offset, bytes, bytes_);
            return Status::INVALID_INPUT;
        }
        return cuda_.copyHostToDevice(stream_.get(), deviceBase() + offset, src, bytes) == 0 ? Status::OK
                                                                                             : Status::CUDA_ERROR;
    }

    [[nodiscard]] Status readFromGpu(uint64_t offset, void* dst, uint64_t bytes) noexcept override
    {
        if (!ready_) {
            return Status::INVALID_STATE;
        }
        if (dst == nullptr || !inBounds(offset, bytes, bytes_)) {
            AIRAN_LOGE_LIMITED("device arena read out of bounds: offset={} bytes={} arena={}", offset, bytes, bytes_);
            return Status::INVALID_INPUT;
        }
        return cuda_.copyDeviceToHost(stream_.get(), dst, deviceBase() + offset, bytes) == 0 ? Status::OK
                                                                                             : Status::CUDA_ERROR;
    }

    [[nodiscard]] Status close() noexcept override
    {
        ready_ = false;
        if (base_ != nullptr) {
            if (cuda_.free(base_) != 0) {
                AIRAN_LOGE("device arena: freeing failed; keeping it for a retry");
                return Status::CUDA_ERROR;
            }
            base_  = nullptr;
            bytes_ = 0;
        }
        if (!stream_.destroy()) {
            AIRAN_LOGE("device arena: destroying the transfer stream failed; keeping it for a retry");
            return Status::CUDA_ERROR;
        }
        return Status::OK;
    }

    [[nodiscard]] IoMode mode() const noexcept override { return IoMode::Device; }
    [[nodiscard]] bool isOpen() const noexcept override { return ready_; }
    [[nodiscard]] bool holdsResources() const noexcept override { return base_ != nullptr || stream_.held(); }
    [[nodiscard]] uint64_t sizeBytes() const noexcept override { return bytes_; }
    [[nodiscard]] uint64_t allocatedBytes() const noexcept override { return bytes_; }
    [[nodiscard]] uint64_t deviceBase() const noexcept override { return reinterpret_cast<uint64_t>(base_); }

private:
    CudaMemApi     cuda_{};
    TransferStream stream_;
    void*          base_  = nullptr;
    uint64_t       bytes_ = 0;
    bool           ready_ = false;
};

// -------------------------------------------------------------------------------------------------- Pinned host arena

class HostPinnedIoArena final : public IoArena {
public:
    HostPinnedIoArena() = default;
    ~HostPinnedIoArena() override
    {
        if (holdsResources()) {
            AIRAN_LOGE("pinned host I/O arena destroyed while still open; leaking it because GPU use is unknown");
        }
    }
    HostPinnedIoArena(const HostPinnedIoArena&)            = delete;
    HostPinnedIoArena& operator=(const HostPinnedIoArena&) = delete;

    [[nodiscard]] Status initialize(const HostMemApi& host, const CudaMemApi& cuda, const ArenaRequest& request) noexcept
    {
        if (request.mappedBytes < HOST_PROBE_BYTES || !withinBudget(request.mappedBytes, request.hostIoBudgetBytes) ||
            !withinBudget(request.mappedBytes, request.gpuIoBudgetBytes)) {
            AIRAN_LOGE("pinned host arena: {} B exceed the budgets (pinned host {} B, device mirror {} B)",
                       request.mappedBytes, request.hostIoBudgetBytes, request.gpuIoBudgetBytes);
            return Status::INVALID_INPUT;
        }
        host_  = host;
        cuda_  = cuda;
        bytes_ = request.mappedBytes;
        const auto fail = [this](Status status, const char* what) {
            AIRAN_LOGE("pinned host arena: {}", what);
            if (close() != Status::OK) {
                AIRAN_LOGE("pinned host arena: cleanup after the failure was incomplete");
            }
            return status;
        };
        if (!stream_.create(cuda_)) {
            return fail(Status::CUDA_ERROR, "creating the transfer stream failed");
        }
        void* h = nullptr;
        if (host_.alloc(&h, bytes_) != 0 || h == nullptr) {
            return fail(Status::IO_ERROR, "allocating pinned host memory failed");
        }
        hostBase_ = static_cast<char*>(h);
        if (host_.devicePointer(&alias_, hostBase_) != 0 || alias_ == 0) {
            return fail(Status::IO_ERROR, "the pinned host buffer has no device alias");
        }
        if (cuda_.alloc(&mirror_, bytes_) != 0 || mirror_ == nullptr) {
            mirror_ = nullptr;
            return fail(Status::CUDA_ERROR, "allocating the device mirror failed");
        }
        mirrorBytes_ = bytes_;
        if (cuda_.zero(stream_.get(), mirror_, bytes_) != 0) {
            return fail(Status::CUDA_ERROR, "zero-filling the device mirror failed");
        }
        // Prove the alias: a pattern stored by the CPU must be what the device reads through it.
        std::array<unsigned char, HOST_PROBE_BYTES> pattern{};
        std::array<unsigned char, HOST_PROBE_BYTES> seen{};
        for (uint64_t i = 0; i < HOST_PROBE_BYTES; ++i) {
            pattern[i] = static_cast<unsigned char>(0xA5U ^ (i * 13U));
        }
        std::memcpy(hostBase_, pattern.data(), HOST_PROBE_BYTES);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (cuda_.copyDeviceToHost(stream_.get(), seen.data(), alias_, HOST_PROBE_BYTES) != 0 || seen != pattern) {
            return fail(Status::IO_ERROR, "the device alias does not see the CPU's stores to the pinned host buffer");
        }
        std::memset(hostBase_, 0, HOST_PROBE_BYTES);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        // The stream served the zero-fill and the probe only.
        if (!stream_.destroy()) {
            AIRAN_LOGE("pinned host arena: destroying the transfer stream failed; close() retries");
        }
        ready_ = true;
        return Status::OK;
    }

    /// memcpy into the host buffer, then a full fence so the stores are visible before the graph launch.
    [[nodiscard]] Status writeToGpu(uint64_t offset, const void* src, uint64_t bytes) noexcept override
    {
        if (!ready_ || src == nullptr || !inBounds(offset, bytes, bytes_)) {
            return ready_ ? Status::INVALID_INPUT : Status::INVALID_STATE;
        }
        std::memcpy(hostBase_ + offset, src, static_cast<size_t>(bytes));
        std::atomic_thread_fence(std::memory_order_seq_cst);
        return Status::OK;
    }

    /// Fence, then memcpy out of the host buffer; valid once the slot's completion event fired.
    [[nodiscard]] Status readFromGpu(uint64_t offset, void* dst, uint64_t bytes) noexcept override
    {
        if (!ready_ || dst == nullptr || !inBounds(offset, bytes, bytes_)) {
            return ready_ ? Status::INVALID_INPUT : Status::INVALID_STATE;
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        std::memcpy(dst, hostBase_ + offset, static_cast<size_t>(bytes));
        return Status::OK;
    }

    [[nodiscard]] Status close() noexcept override
    {
        Status first = Status::OK;
        ready_       = false;
        if (mirror_ != nullptr) {
            if (cuda_.free != nullptr && cuda_.free(mirror_) == 0) {
                mirror_      = nullptr;
                mirrorBytes_ = 0;
            } else {
                first = Status::CUDA_ERROR;
            }
        }
        if (hostBase_ != nullptr) {
            if (host_.free != nullptr && host_.free(hostBase_) == 0) {
                hostBase_ = nullptr;
                alias_    = 0;
            } else if (first == Status::OK) {
                first = Status::IO_ERROR;
            }
        }
        if (!stream_.destroy()) {
            AIRAN_LOGE("pinned host arena: destroying the transfer stream failed; keeping it for a retry");
            if (first == Status::OK) {
                first = Status::CUDA_ERROR;
            }
        }
        if (first == Status::OK) {
            bytes_ = 0;
        }
        return first;
    }

    [[nodiscard]] IoMode mode() const noexcept override { return IoMode::PinnedHost; }
    [[nodiscard]] bool isOpen() const noexcept override { return ready_; }
    [[nodiscard]] bool holdsResources() const noexcept override
    {
        return hostBase_ != nullptr || mirror_ != nullptr || stream_.held();
    }
    [[nodiscard]] uint64_t sizeBytes() const noexcept override { return bytes_; }
    [[nodiscard]] uint64_t allocatedBytes() const noexcept override { return mirrorBytes_; }
    [[nodiscard]] uint64_t deviceBase() const noexcept override { return reinterpret_cast<uint64_t>(mirror_); }
    [[nodiscard]] uint64_t hostAliasDeviceBase() const noexcept override { return alias_; }
    [[nodiscard]] uint64_t hostPinnedBytes() const noexcept override { return hostBase_ != nullptr ? bytes_ : 0U; }

private:
    HostMemApi     host_{};
    CudaMemApi     cuda_{};
    TransferStream stream_;  ///< Lives through initialize() only, unless destroying it failed.
    char*          hostBase_    = nullptr;
    uint64_t       alias_       = 0;
    void*          mirror_      = nullptr;
    uint64_t       mirrorBytes_ = 0;
    uint64_t       bytes_       = 0;
    bool           ready_       = false;
};

// ---------------------------------------------------------------------------------------------------- GDRCopy arena

class GdrIoArena final : public IoArena {
public:
    GdrIoArena() = default;
    ~GdrIoArena() override
    {
        if (holdsResources()) {
            AIRAN_LOGE("GDR I/O arena destroyed while still open; leaking it because GPU use is unknown");
        }
    }
    GdrIoArena(const GdrIoArena&)            = delete;
    GdrIoArena& operator=(const GdrIoArena&) = delete;

    [[nodiscard]] Status initialize(const GdrApi& gdr, const CudaMemApi& cuda, const ArenaRequest& request) noexcept
    {
        uint64_t allocBytes = 0;
        if (__builtin_add_overflow(request.mappedBytes, GPU_PAGE_BYTES, &allocBytes)) {
            return Status::INVALID_INPUT;
        }
        if (!withinBudget(allocBytes, request.gpuIoBudgetBytes) ||
            !withinBudget(request.mappedBytes, request.hostIoBudgetBytes)) {
            AIRAN_LOGE("GDR arena exceeds the budgets: allocation {} B (budget {}), mapped {} B (budget {})", allocBytes,
                       request.gpuIoBudgetBytes, request.mappedBytes, request.hostIoBudgetBytes);
            return Status::INVALID_INPUT;
        }
        gdr_  = gdr;
        cuda_ = cuda;
        const auto fail = [this](Status why) {
            if (releaseResources() != Status::OK) {
                AIRAN_LOGE("GDR arena unwind after a failed initialize was incomplete");
            }
            return why;
        };

        if (!stream_.create(cuda_)) {
            AIRAN_LOGE("creating the GDR arena's transfer stream failed");
            return fail(Status::CUDA_ERROR);
        }
        if (cuda_.alloc(&allocBase_, allocBytes) != 0 || allocBase_ == nullptr) {
            allocBase_ = nullptr;
            AIRAN_LOGE("allocating {} B for the GDR arena failed", allocBytes);
            return fail(Status::CUDA_ERROR);
        }
        allocated_  = true;
        allocBytes_ = allocBytes;
        const uint64_t base = reinterpret_cast<uint64_t>(allocBase_);
        deviceAligned_      = (base + GPU_PAGE_BYTES - 1U) / GPU_PAGE_BYTES * GPU_PAGE_BYTES;
        if (cuda_.setSyncMemops(allocBase_, allocBytes_) != 0) {
            AIRAN_LOGE("setting SYNC_MEMOPS on the GDR arena failed");
            return fail(Status::CUDA_ERROR);
        }
        if (cuda_.zero(stream_.get(), allocBase_, allocBytes_) != 0) {
            AIRAN_LOGE("zero-filling the GDR arena failed");
            return fail(Status::CUDA_ERROR);
        }
        gdrHandle_ = gdr_.open();
        if (gdrHandle_ == nullptr) {
            AIRAN_LOGE("gdr_open failed (is gdrdrv loaded?)");
            return fail(Status::IO_ERROR);
        }
        gdrOpen_ = true;
        if (gdr_.pin(gdrHandle_, deviceAligned_, request.mappedBytes, &mh_) != 0) {
            AIRAN_LOGE("gdr_pin_buffer of {} B failed", request.mappedBytes);
            return fail(Status::IO_ERROR);
        }
        pinned_ = true;
        GdrMapInfo info;
        if (gdr_.info(gdrHandle_, mh_, &info) != 0) {
            AIRAN_LOGE("gdr_get_info failed");
            return fail(Status::IO_ERROR);
        }
        if (info.va > deviceAligned_ || deviceAligned_ - info.va >= GPU_PAGE_BYTES) {
            AIRAN_LOGE("the GDR mapping starts at {:#x}, unexpected for the arena base {:#x}", info.va, deviceAligned_);
            return fail(Status::IO_ERROR);
        }
        aliasOffset_ = deviceAligned_ - info.va;
        const uint64_t windowBytes = aliasOffset_ + request.mappedBytes;
        const uint64_t mapBytes    = (windowBytes + GPU_PAGE_BYTES - 1U) / GPU_PAGE_BYTES * GPU_PAGE_BYTES;
        if (mapBytes > info.mappedSize) {
            AIRAN_LOGE("the GDR mapping covers {} B but the arena needs {} B", info.mappedSize, mapBytes);
            return fail(Status::IO_ERROR);
        }
        // An alias offset into the first page makes the CPU mapping a page larger than the arena.
        if (!withinBudget(mapBytes, request.hostIoBudgetBytes)) {
            AIRAN_LOGE("the GDR mapping of {} B exceeds the host I/O budget of {} B", mapBytes, request.hostIoBudgetBytes);
            return fail(Status::INVALID_INPUT);
        }
        if (gdr_.map(gdrHandle_, mh_, &mapVa_, mapBytes) != 0 || mapVa_ == nullptr) {
            mapVa_ = nullptr;
            AIRAN_LOGE("gdr_map of {} B failed", mapBytes);
            return fail(Status::IO_ERROR);
        }
        mapBytes_    = mapBytes;
        mapped_      = true;
        cpuBase_     = static_cast<char*>(mapVa_) + aliasOffset_;
        mappedBytes_ = request.mappedBytes;

        // Probe: a pattern written through the BAR alias must come back through it and through a CUDA copy of the arena
        // base (proof that the alias reaches this device memory); then it is erased.
        uint64_t       viaAlias = 0;
        uint64_t       viaCuda  = 0;
        const uint64_t zero     = 0;
        if (gdr_.copyTo(mh_, cpuBase_, &PROBE_PATTERN, sizeof(PROBE_PATTERN)) != 0 ||
            gdr_.copyFrom(mh_, &viaAlias, cpuBase_, sizeof(viaAlias)) != 0 ||
            cuda_.copyDeviceToHost(stream_.get(), &viaCuda, deviceAligned_, sizeof(viaCuda)) != 0 ||
            viaAlias != PROBE_PATTERN ||
            viaCuda != PROBE_PATTERN || gdr_.copyTo(mh_, cpuBase_, &zero, sizeof(zero)) != 0) {
            AIRAN_LOGE("the GDR arena alias probe failed");
            mappedBytes_ = 0;
            cpuBase_     = nullptr;
            return fail(Status::IO_ERROR);
        }
        // The stream served the zero-fill and the probe only.
        if (!stream_.destroy()) {
            AIRAN_LOGE("destroying the GDR arena's transfer stream failed; close() retries");
        }
        ready_ = true;
        return Status::OK;
    }

    [[nodiscard]] Status writeToGpu(uint64_t offset, const void* src, uint64_t bytes) noexcept override
    {
        if (!ready_) {
            return Status::INVALID_STATE;
        }
        if (src == nullptr || !inBounds(offset, bytes, mappedBytes_)) {
            AIRAN_LOGE_LIMITED("GDR write out of bounds: offset={} bytes={} arena={}", offset, bytes, mappedBytes_);
            return Status::INVALID_INPUT;
        }
        if (gdr_.copyTo(mh_, cpuBase_ + offset, src, bytes) != 0) {
            AIRAN_LOGE_LIMITED("gdr_copy_to_mapping failed: offset={} bytes={}", offset, bytes);
            return Status::IO_ERROR;
        }
        return Status::OK;
    }

    [[nodiscard]] Status readFromGpu(uint64_t offset, void* dst, uint64_t bytes) noexcept override
    {
        if (!ready_) {
            return Status::INVALID_STATE;
        }
        if (dst == nullptr || !inBounds(offset, bytes, mappedBytes_)) {
            AIRAN_LOGE_LIMITED("GDR read out of bounds: offset={} bytes={} arena={}", offset, bytes, mappedBytes_);
            return Status::INVALID_INPUT;
        }
        if (gdr_.copyFrom(mh_, dst, cpuBase_ + offset, bytes) != 0) {
            AIRAN_LOGE_LIMITED("gdr_copy_from_mapping failed: offset={} bytes={}", offset, bytes);
            return Status::IO_ERROR;
        }
        return Status::OK;
    }

    [[nodiscard]] Status close() noexcept override { return releaseResources(); }

    [[nodiscard]] IoMode mode() const noexcept override { return IoMode::GdrCopy; }
    [[nodiscard]] bool isOpen() const noexcept override { return ready_; }
    [[nodiscard]] bool holdsResources() const noexcept override
    {
        return allocated_ || gdrOpen_ || pinned_ || mapped_ || stream_.held();
    }
    [[nodiscard]] uint64_t sizeBytes() const noexcept override { return mappedBytes_; }
    [[nodiscard]] uint64_t allocatedBytes() const noexcept override { return allocBytes_; }
    [[nodiscard]] uint64_t deviceBase() const noexcept override { return deviceAligned_; }

private:
    [[nodiscard]] Status releaseResources() noexcept
    {
        ready_ = false;
        if (mapped_) {
            if (gdr_.unmap(gdrHandle_, mh_, mapVa_, mapBytes_) != 0) {
                AIRAN_LOGE("gdr_unmap failed; keeping the mapping for a retry");
                return Status::IO_ERROR;
            }
            mapped_      = false;
            mapVa_       = nullptr;
            cpuBase_     = nullptr;
            mappedBytes_ = 0;
        }
        if (pinned_) {
            // libgdrapi frees the handle even when the unpin fails, so it is never passed to the library again.
            const int rc = gdr_.unpin(gdrHandle_, mh_);
            pinned_      = false;
            mh_          = 0;
            if (rc != 0) {
                AIRAN_LOGE("gdr_unpin_buffer failed; its handle is released all the same");
                return Status::IO_ERROR;
            }
        }
        if (allocated_) {
            if (cuda_.free(allocBase_) != 0) {
                AIRAN_LOGE("freeing the GDR arena failed; keeping it for a retry");
                return Status::CUDA_ERROR;
            }
            allocated_     = false;
            allocBase_     = nullptr;
            allocBytes_    = 0;
            deviceAligned_ = 0;
        }
        if (gdrOpen_) {
            // As with the unpin, libgdrapi frees the handle even when gdr_close fails.
            const int rc = gdr_.close(gdrHandle_);
            gdrOpen_     = false;
            gdrHandle_   = nullptr;
            if (rc != 0) {
                AIRAN_LOGE("gdr_close failed; its handle is released all the same");
                return Status::IO_ERROR;
            }
        }
        if (!stream_.destroy()) {
            AIRAN_LOGE("destroying the GDR arena's transfer stream failed; keeping it for a retry");
            return Status::CUDA_ERROR;
        }
        return Status::OK;
    }

    GdrApi         gdr_{};
    CudaMemApi     cuda_{};
    TransferStream stream_;  ///< Lives through initialize() only, unless destroying it failed.
    void*          gdrHandle_     = nullptr;
    uint64_t       mh_            = 0;
    void*          allocBase_     = nullptr;
    uint64_t       allocBytes_    = 0;
    uint64_t       deviceAligned_ = 0;
    void*          mapVa_         = nullptr;
    uint64_t       mapBytes_      = 0;
    char*          cpuBase_       = nullptr;
    uint64_t       aliasOffset_   = 0;
    uint64_t       mappedBytes_   = 0;
    bool           allocated_     = false;
    bool           gdrOpen_       = false;
    bool           pinned_        = false;
    bool           mapped_        = false;
    bool           ready_         = false;
};

}  // namespace

const CudaMemApi* realCudaMemApi() noexcept
{
    return &REAL_CUDA_MEM_API;
}

const HostMemApi* realHostMemApi() noexcept
{
    return &REAL_HOST_MEM_API;
}

const GdrApi* realGdrApi() noexcept
{
#ifdef AIRAN_HAVE_GDRCOPY
    const GdrSymbols& l = loader();
    return l.loaded ? &l.api : nullptr;
#else
    return nullptr;
#endif
}

const char* realGdrApiError() noexcept
{
#ifdef AIRAN_HAVE_GDRCOPY
    const GdrSymbols& l = loader();
    return l.loaded ? "" : l.error;
#else
    return "built without the GDRCopy header";
#endif
}

Status createArena(IoMode mode, const ArenaRequest& request, const ArenaPlatform& platform, std::unique_ptr<IoArena>* arena)
{
    if (arena == nullptr) {
        return Status::INVALID_INPUT;
    }
    if (*arena != nullptr && (*arena)->holdsResources()) {
        AIRAN_LOGE("the output arena still holds resources: close() it before creating another");
        return Status::INVALID_INPUT;
    }
    arena->reset();
    if (request.mappedBytes == 0 || request.mappedBytes % GPU_PAGE_BYTES != 0) {
        AIRAN_LOGE("arena size {} B is not a non-zero multiple of {} B", request.mappedBytes, GPU_PAGE_BYTES);
        return Status::INVALID_INPUT;
    }
    const CudaMemApi& cuda = platform.cuda != nullptr ? *platform.cuda : *realCudaMemApi();
    if (!complete(cuda)) {
        return Status::INVALID_INPUT;
    }
    // An arena whose cleanup after a failed initialize was incomplete is the only owner of what it kept: hand it over.
    const auto handOver = [arena](std::unique_ptr<IoArena> a, Status st) {
        if (st == Status::OK || a->holdsResources()) {
            *arena = std::move(a);
        }
        return st;
    };
    try {
        switch (mode) {
        case IoMode::Device: {
            auto a = std::make_unique<DeviceIoArena>();
            const Status st = a->initialize(cuda, request);
            return handOver(std::move(a), st);
        }
        case IoMode::PinnedHost: {
            const HostMemApi& host = platform.hostMem != nullptr ? *platform.hostMem : *realHostMemApi();
            if (!complete(host)) {
                return Status::INVALID_INPUT;
            }
            auto a = std::make_unique<HostPinnedIoArena>();
            const Status st = a->initialize(host, cuda, request);
            return handOver(std::move(a), st);
        }
        case IoMode::GdrCopy: {
            const GdrApi* gdr = platform.gdr != nullptr ? platform.gdr : realGdrApi();
            if (gdr == nullptr) {
                AIRAN_LOGE("GDRCopy is not available: {}", realGdrApiError());
                return Status::UNSUPPORTED_PROFILE;
            }
            if (!complete(*gdr)) {
                return Status::INVALID_INPUT;
            }
            auto a = std::make_unique<GdrIoArena>();
            const Status st = a->initialize(*gdr, cuda, request);
            return handOver(std::move(a), st);
        }
        }
    } catch (const std::bad_alloc&) {
        return Status::INVALID_INPUT;
    }
    AIRAN_LOGE("unknown I/O mode {}", static_cast<uint32_t>(mode));
    return Status::INVALID_INPUT;
}

}  // namespace cumac_ml::airan
