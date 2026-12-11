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

#include "airanUtil.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>

namespace cumac_ml::airan {

namespace {

constexpr std::array<uint32_t, 64> K = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

[[nodiscard]] constexpr uint32_t rotr(uint32_t x, unsigned n) noexcept
{
    return (x >> n) | (x << (32U - n));
}

void compress(std::array<uint32_t, 8>& state, const uint8_t* block) noexcept
{
    std::array<uint32_t, 64> w{};
    for (std::size_t i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[4 * i]) << 24U) | (static_cast<uint32_t>(block[4 * i + 1]) << 16U) |
               (static_cast<uint32_t>(block[4 * i + 2]) << 8U) | static_cast<uint32_t>(block[4 * i + 3]);
    }
    for (std::size_t i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3U);
        const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10U);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (std::size_t i = 0; i < 64; ++i) {
        const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        const uint32_t ch = (e & f) ^ (~e & g);
        const uint32_t t1 = h + s1 + ch + K[i] + w[i];
        const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = s0 + maj;
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
}

}  // namespace

void logError(const char* file, int line, std::string_view message) noexcept
{
    std::fprintf(stderr, "[airan] ERROR %s:%d: %.*s\n", file, line, static_cast<int>(message.size()), message.data());
}

void logInfo(std::string_view message) noexcept
{
    std::fprintf(stderr, "[airan] %.*s\n", static_cast<int>(message.size()), message.data());
}

std::string sha256Hex(const void* data, std::size_t bytes)
{
    std::array<uint32_t, 8> state = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                     0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    const auto* in = static_cast<const uint8_t*>(data);
    std::size_t offset = 0;
    for (; offset + 64 <= bytes; offset += 64) {
        compress(state, in + offset);
    }
    std::array<uint8_t, 128> tail{};
    const std::size_t rest = bytes - offset;
    if (rest != 0) {
        std::memcpy(tail.data(), in + offset, rest);
    }
    tail[rest] = 0x80;
    const std::size_t tailBlocks = rest + 1 + 8 <= 64 ? 1 : 2;
    const uint64_t bits = static_cast<uint64_t>(bytes) * 8U;
    for (std::size_t i = 0; i < 8; ++i) {
        tail[tailBlocks * 64 - 1 - i] = static_cast<uint8_t>(bits >> (8U * i));
    }
    for (std::size_t block = 0; block < tailBlocks; ++block) {
        compress(state, tail.data() + 64 * block);
    }
    static constexpr char DIGITS[] = "0123456789abcdef";
    std::string hex;
    hex.reserve(64);
    for (const uint32_t word : state) {
        for (int shift = 28; shift >= 0; shift -= 4) {
            hex.push_back(DIGITS[(word >> static_cast<unsigned>(shift)) & 0xFU]);
        }
    }
    return hex;
}

Status readFile(const std::string& path, std::vector<uint8_t>* bytes)
{
    if (bytes == nullptr) {
        return Status::INVALID_INPUT;
    }
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        return Status::IO_ERROR;
    }
    const std::streamoff size = in.tellg();
    if (size < 0) {
        AIRAN_LOGE("cannot size {}", path);
        return Status::IO_ERROR;
    }
    try {
        bytes->resize(static_cast<std::size_t>(size));
    } catch (const std::exception& e) {
        AIRAN_LOGE("reading {} failed: {}", path, e.what());
        return Status::IO_ERROR;
    }
    in.seekg(0, std::ios::beg);
    if (size > 0 && !in.read(reinterpret_cast<char*>(bytes->data()), static_cast<std::streamsize>(size))) {
        AIRAN_LOGE("reading {} failed", path);
        return Status::IO_ERROR;
    }
    return Status::OK;
}

uint64_t monotonicNs() noexcept
{
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
}

const char* cuResultName(CUresult result) noexcept
{
    const char* name = nullptr;
    return cuGetErrorName(result, &name) == CUDA_SUCCESS && name != nullptr ? name : "CUDA_ERROR_UNRECOGNIZED";
}

Status makeDeviceCurrent(int32_t ordinal) noexcept
{
    CUdevice device{};
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&device, ordinal) != CUDA_SUCCESS) {
        return Status::UNSUPPORTED_PROFILE;
    }
    CUcontext current = nullptr;
    CUdevice  currentDevice{};
    if (cuCtxGetCurrent(&current) == CUDA_SUCCESS && current != nullptr && cuCtxGetDevice(&currentDevice) == CUDA_SUCCESS &&
        currentDevice == device) {
        return Status::OK;
    }
    CUcontext primary = nullptr;
    if (cuDevicePrimaryCtxRetain(&primary, device) != CUDA_SUCCESS) {
        return Status::UNSUPPORTED_PROFILE;
    }
    if (cuCtxSetCurrent(primary) != CUDA_SUCCESS) {
        (void)cuDevicePrimaryCtxRelease(device);
        return Status::UNSUPPORTED_PROFILE;
    }
    return Status::OK;
}

Status currentDeviceOrdinal(int32_t* ordinal) noexcept
{
    if (ordinal == nullptr) {
        return Status::INVALID_INPUT;
    }
    *ordinal = 0;
    CUcontext current = nullptr;
    CUdevice  device{};
    int       count = 0;
    if (cuInit(0) != CUDA_SUCCESS || cuCtxGetCurrent(&current) != CUDA_SUCCESS) {
        return Status::CUDA_ERROR;
    }
    if (current == nullptr) {
        return Status::OK;
    }
    if (cuCtxGetDevice(&device) != CUDA_SUCCESS || cuDeviceGetCount(&count) != CUDA_SUCCESS) {
        return Status::CUDA_ERROR;
    }
    for (int i = 0; i < count; ++i) {
        CUdevice candidate{};
        if (cuDeviceGet(&candidate, i) == CUDA_SUCCESS && candidate == device) {
            *ordinal = i;
            return Status::OK;
        }
    }
    return Status::CUDA_ERROR;
}

const char* statusName(Status status) noexcept
{
    switch (status) {
    case Status::OK: return "OK";
    case Status::BUSY: return "BUSY";
    case Status::INVALID_ABI: return "INVALID_ABI";
    case Status::INVALID_INPUT: return "INVALID_INPUT";
    case Status::INVALID_TICKET: return "INVALID_TICKET";
    case Status::INVALID_STATE: return "INVALID_STATE";
    case Status::UNSUPPORTED_PROFILE: return "UNSUPPORTED_PROFILE";
    case Status::IO_ERROR: return "IO_ERROR";
    case Status::CUDA_ERROR: return "CUDA_ERROR";
    case Status::RECOVERY_REQUIRED: return "RECOVERY_REQUIRED";
    }
    return "UNKNOWN";
}

const char* backendName(Backend backend) noexcept
{
    return backend == Backend::CudaKernel ? "cuda" : (backend == Backend::TensorRt ? "tensorrt" : "unknown");
}

const char* cudaKernelPathName(CudaKernelPath path) noexcept
{
    switch (path) {
    case CudaKernelPath::Auto: return "auto";
    case CudaKernelPath::Fused: return "fused";
    case CudaKernelPath::PerLayer: return "per-layer";
    }
    return "unknown";
}

const char* ioModeName(IoMode mode) noexcept
{
    switch (mode) {
    case IoMode::GdrCopy: return "gdr";
    case IoMode::PinnedHost: return "host";
    case IoMode::Device: return "device";
    }
    return "unknown";
}

const char* scalarTypeName(ScalarType type) noexcept
{
    switch (type) {
    case ScalarType::F32: return "fp32";
    case ScalarType::F16: return "fp16";
    case ScalarType::Unspecified: break;
    }
    return "unspecified";
}

std::string memoryInfoToText(const SessionMemoryInfo& i)
{
    if (!i.initialized) {
        return "cumacAiranInference session: holds no memory\n";
    }
    std::string t = "cumacAiranInference session memory\n";
    t += fmt::format("  I/O mode {}, ring depth {}, {} rows per slot, {} B per ring entry\n", ioModeName(i.ioMode),
                     i.ringDepth, i.rowCapacity, i.entryStrideBytes);
    t += fmt::format("  arena            {} B (device {} B, pinned host {} B)\n", i.arenaBytes, i.arenaDeviceBytes,
                     i.hostPinnedBytes);
    t += fmt::format("  engine (device)  {} B\n", i.engineDeviceBytes);
    t += fmt::format("  host control     {} B\n", i.hostControlBytes);
    return t;
}

}  // namespace cumac_ml::airan
