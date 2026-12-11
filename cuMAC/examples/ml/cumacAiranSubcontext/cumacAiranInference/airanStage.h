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

#ifndef CUMAC_AIRAN_INFERENCE_STAGE_H_
#define CUMAC_AIRAN_INFERENCE_STAGE_H_

// The GPU work of one slot: the engine on the entry's input tensors, then the result kernel that writes the result block
// (row identity, status, argmax and the header) unless the engine writes it itself; in IoMode::PinnedHost wrapped by the
// copy kernels that move the metadata and input from the pinned host buffer into the device mirror and the result block
// back. With
// LaunchMode::PrebuiltGraph every ring entry is one CUDA graph captured at prepare(); enqueue() then launches it.
// prepare() allocates and synchronizes; enqueue() never allocates or synchronizes, but its launch can still fail.

#include <cstdint>
#include <memory>

#include <cuda.h>

#include "airanIoPlan.h"
#include "airanTypes.h"

namespace cumac_ml::airan {

class InferenceStage final {
public:
    InferenceStage();
    /** release(): the caller drained all GPU work of the stage first, also when it relies on scope exit. */
    ~InferenceStage();
    InferenceStage(const InferenceStage&)            = delete;
    InferenceStage& operator=(const InferenceStage&) = delete;

    /**
     * Loads the model, binds every ring entry of `plan`, runs every entry once on the (zeroed) arena and, for
     * LaunchMode::PrebuiltGraph, captures one graph per entry. The caller synchronizes `stream` afterwards.
     *
     * After a failure the stage holds nothing, unless GPU work it queued could not be drained: then it keeps
     * everything, and the caller drains `stream` again and calls release(), or calls abandon().
     *
     * @param[in] stream          stream of the preparation
     * @param[in] plan            the arena layout; it must outlive the stage
     * @param[in] arenaDeviceBase device address of arena offset 0 (the device mirror in IoMode::PinnedHost)
     * @param[in] hostAlias       IoMode::PinnedHost: the device alias of the pinned host buffer; 0 otherwise
     * @param[in] spec            the model
     * @param[in] launchMode      graphs or direct launches
     * @return OK, or the engine's status; INVALID_STATE when prepared already; CUDA_ERROR for a failed launch or capture
     */
    [[nodiscard]] Status prepare(CUstream stream, const IoPlan& plan, uint64_t arenaDeviceBase, uint64_t hostAlias,
                                 const ModelSpec& spec, LaunchMode launchMode) noexcept;
    /**
     * Enqueues the slot of ring entry `entry` on `stream`: its graph, or its direct launches. No allocation, no
     * synchronization.
     *
     * @return OK; INVALID_INPUT when not prepared or for an unknown entry; CUDA_ERROR when a launch fails (work before the
     *         failed launch may be enqueued already)
     */
    [[nodiscard]] Status enqueue(uint32_t entry, CUstream stream) noexcept;

    [[nodiscard]] bool prepared() const noexcept;
    [[nodiscard]] bool usesGraphs() const noexcept;
    /**
     * Device memory the engine holds (InferenceEngine::deviceBytes()); the memory CUDA keeps for the uploaded graphs is
     * not included. The session's device budget caps this value.
     */
    [[nodiscard]] uint64_t deviceBytes() const noexcept;
    /** First 16 hex digits of the model's SHA-256, as a number (the slots' model version); 0 before prepare(). */
    [[nodiscard]] uint64_t modelVersion() const noexcept;
    /** How the engine runs the model (InferenceEngine::variantName()); empty before prepare(). */
    [[nodiscard]] const char* engineVariant() const noexcept;
    /** Frees everything; the caller drained all GPU work of the stage. */
    void release() noexcept;
    /** release() for a stage whose GPU work could not be drained: the engine, which that work may still read, is leaked. */
    void abandon() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace cumac_ml::airan

#endif  // CUMAC_AIRAN_INFERENCE_STAGE_H_
