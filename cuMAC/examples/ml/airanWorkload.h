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

#ifndef CUMAC_ML_AIRAN_WORKLOAD_H_
#define CUMAC_ML_AIRAN_WORKLOAD_H_

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "airanTvUtil.h"

namespace cumac_ml {

/**
 * One model-inference workload of cumacAiranSubcontext: the model, its device I/O and one inference per run().
 *
 * A TV without a model kind runs the built-in trtEngine workload, and model kind "airan_inference" the built-in
 * cumacAiranInference workload (airanInferenceWorkload.h); a TV whose "modelKind" names another kind runs the workload
 * registered for it with registerAiranWorkload(). Every call is stream-ordered and requires external synchronization.
 */
class airanWorkload {
public:
    virtual ~airanWorkload() = default;

    /**
     * Replaces the inference data with that of another TV of the same model kind and geometry, then makes it ready for
     * run().
     *
     * @param[in] tvFilename the TV the data comes from
     * @param[in] cfg        its scalar configuration
     * @param[in] hostInput  its input tensor
     * @param[in] strm       stream for the upload
     */
    virtual void reload(const std::string& tvFilename, const airanTvConfig& cfg, const std::vector<float>& hostInput,
                        cudaStream_t strm) = 0;
    /** Makes the resident input ready for run(). */
    virtual void setup(cudaStream_t strm) = 0;
    /** Enqueues one inference. */
    virtual void run(cudaStream_t strm) = 0;
    /** Enqueues the copy of the latest output to host memory; synchronize the stream before reading it. */
    virtual void copyOutputToHost(cudaStream_t strm) = 0;
    /** Prints a short summary of the workload. */
    virtual void debugLog() const = 0;

    /** Rows of one inference. */
    [[nodiscard]] virtual int batchSize() const = 0;
    /** Values per row of the input. */
    [[nodiscard]] virtual int inputWidth() const = 0;
    /** Values per row of the output. */
    [[nodiscard]] virtual int outputWidth() const = 0;
    /**
     * Host copy of the input, batchSize() x inputWidth() values; nullptr when the workload keeps none. Owned by the
     * workload and valid until it is destroyed; reload() rewrites the values, not the pointer.
     */
    [[nodiscard]] virtual const float* inputHost() const = 0;
    /**
     * Host copy of the output, batchSize() x outputWidth() values; nullptr when the workload has no FP32 output. Owned by
     * the workload and valid until it is destroyed. It holds the latest output once copyOutputToHost() returned and its
     * stream was synchronized.
     */
    [[nodiscard]] virtual const float* outputHost() const = 0;
    /** Whether run() launches a CUDA graph. */
    [[nodiscard]] virtual bool usesCudaGraph() const = 0;
    /** Precision of the model's arithmetic, for logs (for example "fp16"). */
    [[nodiscard]] virtual const char* precisionName() const = 0;
    /** The engine that runs the model, for logs (for example "tensorrt"). */
    [[nodiscard]] virtual const char* backendName() const = 0;
};

/** Construction options of a workload that come from the subcontext's caller rather than from the TV. */
struct airanWorkloadOptions {
    uint8_t     halfPrecision = 0;  ///< 1 requests FP16 where the workload offers a choice
    std::string ioMode;             ///< workload-specific I/O mode; empty = the workload's default
};

/**
 * Builds the workload of a TV; `tvFilename` is empty when the subcontext is built from a parsed configuration. `cfg`,
 * `hostInput` and `options` are borrowed for the call only: the workload copies whatever it keeps. Returns the owning
 * workload, or throws.
 */
using airanWorkloadFactory = std::function<std::unique_ptr<airanWorkload>(
    const airanTvConfig& cfg, const std::vector<float>& hostInput, const std::string& tvFilename,
    const airanWorkloadOptions& options, cudaStream_t strm)>;

/**
 * Registers the workload factory of a TV model kind; a later registration of the same kind replaces it. Thread-safe;
 * register before constructing a cumacAiranSubcontext from a TV of that kind.
 *
 * @param[in] modelKind the TV's "modelKind" (not empty, not a built-in kind)
 * @param[in] factory   builds the workload
 */
void registerAiranWorkload(const std::string& modelKind, airanWorkloadFactory factory);

}  // namespace cumac_ml

#endif  // CUMAC_ML_AIRAN_WORKLOAD_H_
