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

#ifndef CUMAC_AIRAN_INFERENCE_ENGINE_H_
#define CUMAC_AIRAN_INFERENCE_ENGINE_H_

// The model engines of cumacAiranInference (Backend): what turns the input tensors of a ring entry into its output
// tensors. An engine reads and writes the fixed tensor addresses of every ring entry it was loaded with; enqueue() is
// capturable in a CUDA graph once the entry ran once.

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <cuda.h>

#include "airanKernels.h"
#include "airanTypes.h"

namespace cumac_ml::airan {

/// Device addresses of the tensors of one ring entry, in the order of ModelSpec::inputs and ModelSpec::outputs. The caller
/// owns the buffers and keeps them valid until the engine's queued work completed.
struct EngineTensors {
    std::array<const void*, MAX_TENSORS> inputs{};   //!< Read by the engine.
    std::array<void*, MAX_TENSORS>       outputs{};  //!< Written by the engine.
};

class InferenceEngine {
public:
    virtual ~InferenceEngine() = default;

    /**
     * Reads the model file (checking its SHA-256 when the spec names one), checks it against the spec's I/O contract at
     * `rows` rows, uploads it and binds the tensors of every ring entry. Not on the slot path.
     *
     * @return OK; INVALID_INPUT for a model that does not match the spec or a digest mismatch; IO_ERROR when the file
     *         cannot be read; UNSUPPORTED_PROFILE when this device or TensorRT version cannot run it; CUDA_ERROR
     */
    [[nodiscard]] virtual Status load(const ModelSpec& spec, uint32_t rows, const std::vector<EngineTensors>& entries,
                                      CUstream stream) noexcept = 0;
    /**
     * Enqueues the model of ring entry `entry`; no allocation, no synchronization.
     *
     * @param[in] entry  the ring entry; load() bound its tensors
     * @param[in] stream the stream
     * @return CUDA_SUCCESS when all of the model's work is enqueued; CUDA_ERROR_INVALID_VALUE for an unknown entry; the
     *         failed launch's CUresult otherwise. An error does not mean that nothing was enqueued: launches before the
     *         failed one may be queued already (the CUDA engine's input packing, for example).
     */
    [[nodiscard]] virtual CUresult enqueue(uint32_t entry, CUstream stream) noexcept = 0;
    /** Device memory the engine holds (weights, activations, workspace of every entry). */
    [[nodiscard]] virtual uint64_t deviceBytes() const noexcept = 0;
    /** SHA-256 of the model file (lower-case hex); empty before load(). */
    [[nodiscard]] virtual const std::string& modelSha256() const noexcept = 0;
    /** Frees everything; the caller drained all GPU work of the engine. */
    virtual void release() noexcept = 0;

    /**
     * Offers the result block of every ring entry (after load()). An engine that writes it within enqueue(), with the
     * semantics of launchResultKernel(), keeps the addresses and returns true; the caller then launches no result kernel.
     */
    [[nodiscard]] virtual bool writesResults(const std::vector<ResultKernelArgs>& results) noexcept
    {
        (void)results;
        return false;
    }
    /** How the loaded model runs, for logs; for example "fused" or "per-layer". */
    [[nodiscard]] virtual const char* variantName() const noexcept { return ""; }
};

/** A new, empty engine of a backend; nullptr when this build has none. */
[[nodiscard]] std::unique_ptr<InferenceEngine> makeEngine(Backend backend);

/** The TensorRT engine (airanTrtEngine.cpp). */
[[nodiscard]] std::unique_ptr<InferenceEngine> makeTensorRtEngine();

/**
 * The direct CUDA engine of multilayer perceptron files (airanCudaEngine.cu); compute capability 8.0 or newer.
 * ModelSpec::cudaPath picks the kernels: Auto, the default, runs a model that fits in the shared memory of one thread block
 * as one fused kernel per slot and any other model as per-layer kernels; PerLayer always uses the per-layer kernels; Fused
 * requires the fused kernel.
 */
[[nodiscard]] std::unique_ptr<InferenceEngine> makeCudaMlpEngine();

}  // namespace cumac_ml::airan

#endif  // CUMAC_AIRAN_INFERENCE_ENGINE_H_
