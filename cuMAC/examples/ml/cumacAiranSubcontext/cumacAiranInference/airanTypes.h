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

#ifndef CUMAC_AIRAN_INFERENCE_TYPES_H_
#define CUMAC_AIRAN_INFERENCE_TYPES_H_

// Process-local control-plane types of cumacAiranInference. Nothing here is written into the I/O arena.

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <cuda.h>

#include "airanAbi.h"

namespace cumac_ml::airan {

/// Typed result of every call; the slot path never aborts.
enum class [[nodiscard]] Status : uint32_t {
    OK,
    BUSY,                ///< No free ring entry: retry later.
    INVALID_ABI,         ///< A slot's ABI version or header size is not supported.
    INVALID_INPUT,       ///< A bad argument, model, configuration or slot.
    INVALID_TICKET,      ///< The lease or ticket is not live (stale generation).
    INVALID_STATE,       ///< Wrong state for the call.
    UNSUPPORTED_PROFILE, ///< This device, TensorRT version or build cannot run the configuration.
    IO_ERROR,            ///< A file, GDRCopy or pinned host I/O failed.
    CUDA_ERROR,          ///< A CUDA call failed.
    RECOVERY_REQUIRED    ///< Admission stopped after a fault; close() and initialize() again.
};

/** Name of a status for logs, for example "INVALID_INPUT"; "UNKNOWN" for a value outside the enum. */
[[nodiscard]] const char* statusName(Status status) noexcept;

/// What runs the model.
enum class Backend : uint32_t {
    CudaKernel = 0,  ///< The module's direct FP16 CUDA engine (multilayer perceptron files).
    TensorRt   = 1   ///< A TensorRT engine: built from an ONNX or multilayer perceptron file, or deserialized.
};

/// How the I/O arena is shared between the CPU and the GPU; chosen once.
enum class IoMode : uint32_t {
    GdrCopy    = 0,  ///< Device memory mapped into the CPU with GDRCopy (loaded at run time).
    PinnedHost = 1,  ///< One page-locked host buffer; the GPU copies it into a device mirror and back with kernels.
    Device     = 2   ///< Device memory written and read with CUDA copies that complete before the call returns; no
                     ///< GDRCopy, no pinned buffer.
};

enum class StreamMode : uint32_t { ModuleOwned, CallerOwned };

/// How run() enqueues a slot. Neither is a Rule 3.1 critical-phase path: run() also records the slot's completion event.
enum class LaunchMode : uint32_t {
    Direct,        ///< The slot's kernels and the engine are launched one by one on every run().
    PrebuiltGraph  ///< Every ring entry is a CUDA graph captured and uploaded at initialize(); run() launches it.
};

/// How Backend::CudaKernel runs a model.
enum class CudaKernelPath : uint32_t {
    Auto,      ///< Fused when the model fits in the shared memory of one thread block, else PerLayer.
    Fused,     ///< One kernel per slot: input conversion, every layer and the result block; UNSUPPORTED_PROFILE when the
               ///< model does not fit.
    PerLayer   ///< One kernel per layer (and per LayerNorm) with the activations in device memory, then the result kernel.
};

/** "cuda" or "tensorrt"; "unknown" for a value outside the enum. */
[[nodiscard]] const char* backendName(Backend backend) noexcept;
/** "gdr", "host" or "device"; "unknown" for a value outside the enum. */
[[nodiscard]] const char* ioModeName(IoMode mode) noexcept;
/** "fp32" or "fp16"; "unspecified" for ScalarType::Unspecified and any other value. */
[[nodiscard]] const char* scalarTypeName(ScalarType type) noexcept;
/** "auto", "fused" or "per-layer"; "unknown" for a value outside the enum. */
[[nodiscard]] const char* cudaKernelPathName(CudaKernelPath path) noexcept;

/// Bytes of one element; zero for an unknown type.
[[nodiscard]] constexpr uint32_t scalarBytes(ScalarType type) noexcept
{
    return type == ScalarType::F32 ? 4U : (type == ScalarType::F16 ? 2U : 0U);
}

inline constexpr uint32_t MAX_TENSORS      = 4;     ///< Inputs, and outputs, of a model.
inline constexpr uint32_t MAX_ROWS         = 4096;  ///< Rows of a slot.
inline constexpr uint32_t MAX_RING_DEPTH   = 64;    ///< Slots in flight.
inline constexpr uint32_t MAX_TENSOR_WIDTH = 65536; ///< Values per row of a tensor.
inline constexpr uint32_t NO_ARGMAX_OUTPUT = UINT32_MAX;

/// One input or output tensor of a model: [rows, width] of `type`.
struct TensorSpec {
    std::string name;  ///< Tensor name of a TensorRT engine; informational for the CUDA engine.
    ScalarType  type  = ScalarType::F16;
    uint32_t    width = 0;
};

/// The model and its I/O contract.
struct ModelSpec {
    Backend     backend = Backend::TensorRt;
    /// TensorRt: an .onnx file or a multilayer perceptron file (built at load, with an engine cache), or a serialized engine
    /// (.engine, .plan, .trt). CudaKernel: a multilayer perceptron file (airanMlp.h).
    std::string modelPath;
    std::string sha256;  ///< Expected SHA-256 of the model file (lower-case hex); empty = not checked.
    std::vector<TensorSpec> inputs;   ///< 1..MAX_TENSORS
    std::vector<TensorSpec> outputs;  ///< 1..MAX_TENSORS
    /// Output whose per-row argmax goes into RowResult::argmax; NO_ARGMAX_OUTPUT for none.
    uint32_t    argmaxOutput = 0;
    bool        fp16 = true;      ///< TensorRt builds: allow FP16 kernels.
    std::string engineCacheDir;   ///< TensorRt builds: where the built engine is cached; empty = next to the model file.
    CudaKernelPath cudaPath = CudaKernelPath::Auto;  ///< CudaKernel: fused or per-layer kernels.
};

/// Immutable configuration of an InferenceSession.
struct SessionConfig {
    int32_t    cudaDeviceOrdinal = -1;
    uint32_t   rowCapacity       = 0;  ///< Rows of every slot: the model runs at this batch size.
    uint32_t   ringDepth         = 0;  ///< Slots in flight.
    IoMode     ioMode            = IoMode::GdrCopy;
    StreamMode streamMode        = StreamMode::ModuleOwned;
    /// StreamMode::CallerOwned only, and then required: an explicit stream of the selected device (for example of a Green
    /// Context), not the legacy or the per-thread default stream; it must outlive close().
    std::optional<CUstream> callerStream;
    LaunchMode launchMode = LaunchMode::PrebuiltGraph;
    uint64_t   gpuIoBudgetBytes   = 0;  ///< Cap of the device arena (or its mirror); 0 = no cap.
    uint64_t   hostIoBudgetBytes  = 0;  ///< Cap of the GDR-mapped range or the pinned host buffer; 0 = no cap.
    uint64_t   deviceBudgetBytes  = 0;  ///< Cap of the engine's device memory; 0 = no cap.
    uint64_t   minServiceBudgetNs = 0;  ///< run() refuses a slot whose deadline is nearer than this.
    uint64_t   maxDeadlineHorizonNs = 0;  ///< run() refuses a slot whose deadline is farther than this; 0 = no limit.
};

struct Lease {
    uint32_t ringIndex  = 0;
    uint64_t generation = 0;  ///< Zero means no lease; real generations start at 1.
};

struct Ticket {
    uint32_t ringIndex    = 0;
    uint64_t generation   = 0;  ///< Zero means no ticket.
    uint64_t slotId       = 0;
    uint64_t modelVersion = 0;
};

enum class SubmitKind : uint32_t {
    Rejected,    ///< Nothing was enqueued: cancel() the lease.
    Accepted,    ///< The slot runs: collect() its ticket.
    Quarantined  ///< Something may be enqueued: the entry is kept until close(); admission stopped.
};

struct [[nodiscard]] SubmitResult {
    SubmitKind kind   = SubmitKind::Rejected;
    Status     status = Status::INVALID_STATE;
    Ticket     ticket{};
};

enum class CollectKind : uint32_t { NOT_READY, READY, EXPIRED, FAILED };

/// FAILED carries its cause in `reason`.
struct [[nodiscard]] CollectResult {
    CollectKind kind   = CollectKind::FAILED;
    Status      reason = Status::INVALID_STATE;
};

/// What acquire() lends: host metadata of the slot (ordinary host memory, published by run()) and the arena-relative
/// destinations of the input tensors for writeInput().
struct HostSlotView {
    Lease       lease{};
    SlotHeader* header  = nullptr;
    RowRecord*  rows    = nullptr;  ///< [rowCapacity]
    TensorView* tensors = nullptr;  ///< [number of model inputs]
    std::array<Span, MAX_TENSORS> inputs{};
};

/// What collect() exposes after READY: the validated result block in host memory, valid until release() or expire().
struct HostResultView {
    const ResultHeader* header = nullptr;
    const RowResult*    rows   = nullptr;  ///< [header->rowCount]
    std::array<const void*, MAX_TENSORS> outputs{};  ///< [rowCapacity, width] of every output tensor
};

/// Counters of a session (monotonic).
struct SessionStats {
    uint64_t accepted    = 0;  ///< Slots run() accepted.
    uint64_t rejected    = 0;  ///< Slots refused by run() or cancelled.
    uint64_t busy        = 0;  ///< acquire() calls that found the ring full.
    uint64_t ready       = 0;  ///< Results collect() validated.
    uint64_t expired     = 0;  ///< Slots that missed their deadline or were expired.
    uint64_t failed      = 0;  ///< Slots whose GPU work or result failed.
    uint64_t quarantined = 0;  ///< Ring entries quarantined after a CUDA fault.
    std::array<uint64_t, ROW_STATUS_COUNT> rows{};  ///< Rows of the validated results, by RowStatus.
};

/// What a session holds.
struct SessionMemoryInfo {
    bool     initialized       = false;
    IoMode   ioMode            = IoMode::GdrCopy;
    uint32_t ringDepth         = 0;
    uint32_t rowCapacity       = 0;
    uint64_t entryStrideBytes  = 0;  ///< One ring entry of the arena.
    uint64_t arenaBytes        = 0;  ///< The arena the CPU addresses (all entries, page rounded).
    uint64_t arenaDeviceBytes  = 0;  ///< Device memory behind the arena (or its mirror).
    uint64_t hostPinnedBytes   = 0;  ///< Pinned host memory of IoMode::PinnedHost.
    uint64_t engineDeviceBytes = 0;  ///< Device memory of the engine (weights, activations, workspace).
    uint64_t hostControlBytes  = 0;  ///< Host metadata and result caches of the ring.
};

/**
 * Multi-line report of what a session holds: I/O mode, ring depth, rows per slot, the bytes of one ring entry, the arena
 * (device and pinned host bytes), the engine's device memory and the ring's host control memory. One line saying that it
 * holds no memory when the session is not initialized.
 */
[[nodiscard]] std::string memoryInfoToText(const SessionMemoryInfo& info);

}  // namespace cumac_ml::airan

#endif  // CUMAC_AIRAN_INFERENCE_TYPES_H_
