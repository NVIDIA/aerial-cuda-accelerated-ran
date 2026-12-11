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

#ifndef CUMAC_ML_CUMAC_AIRAN_SUBCONTEXT_H_
#define CUMAC_ML_CUMAC_AIRAN_SUBCONTEXT_H_

#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "airanTvUtil.h"
#include "airanWorkload.h"

namespace cumac_ml {

// cumacAiranSubcontext - an AI-RAN model-inference subcontext.
//
// This is the inference-side analogue of cumac::cumacSubcontext: it owns one
// model-inference workload (its model plus the host/device I/O buffers) and
// exposes the same constructor / setup() / run() lifecycle so
// it can be driven by the cubb_gpu_test_bench cuMAC test worker on a dedicated
// CUDA stream / (green) context. Running it alongside the cuPHY workers is what
// exercises GPU sharing between cuPHY and cuMAC model inference.
//
// Like cumac::cumacSubcontext, the object is configured entirely from an HDF5
// test vector (see airanTvUtil.h) so a worker only needs a file name. A
// config-struct constructor is also provided for callers that already hold the
// parsed config (e.g. to avoid temp files).
//
// The TV's "modelKind" selects the workload (airanWorkload.h): a TV without one
// runs one trtEngine with one FP32 input and one FP32 output; "airan_inference"
// runs the slot-based cumacAiranInference module with its direct CUDA or TensorRT
// engine (airanInferenceWorkload.h); any other kind runs the workload registered
// for it with registerAiranWorkload().
//
// All methods are stream-ordered and require external synchronization, matching
// cumac::cumacSubcontext (the test worker synchronizes the stream).
class cumacAiranSubcontext {
public:
    /**
     * Construct from an HDF5 AI-RAN TV file. Requires external synchronization after construction.
     *
     * @param[in] tvFilename AI-RAN TV (see cumac_ml::createAiranTv).
     * @param[in] in_GPU 1 - run on GPU (the only supported mode; 0 is rejected).
     * @param[in] in_halfPrecision nonzero requests FP16 (it overrides the precision stored in the TV); 0 leaves the TV's
     *            precision in effect, so the default TensorRT workload still builds an FP16 engine for a TV with
     *            precision 1.
     * @param[in] strm CUDA stream used for the initial input upload.
     * @param[in] ioMode I/O mode of a workload that offers a choice (see its model kind); empty = its default. The
     *            trtEngine workload has none; "airan_inference" takes "host" (its default), "device" or "gdr".
     */
    cumacAiranSubcontext(const std::string& tvFilename,
                         uint8_t            in_GPU,
                         uint8_t            in_halfPrecision,
                         cudaStream_t       strm,
                         const std::string& ioMode = "");

    // Construct directly from a parsed config + host input buffer (no file I/O).
    // hostInput may be empty, in which case a zero-filled input is used until
    // setup() supplies data.
    cumacAiranSubcontext(const airanTvConfig&      cfg,
                         const std::vector<float>& hostInput,
                         uint8_t                   in_GPU,
                         uint8_t                   in_halfPrecision,
                         cudaStream_t              strm);

    ~cumacAiranSubcontext();
    cumacAiranSubcontext(const cumacAiranSubcontext&)            = delete;
    cumacAiranSubcontext& operator=(const cumacAiranSubcontext&) = delete;

    // (Re)load the inference input from a TV file of the same model kind, upload
    // it to the device, and bind the model's I/O for the active batch size. Mirrors
    // cumac::cumacSubcontext::setup() which reloads its TV each call.
    // Requires external synchronization.
    void setup(const std::string& tvFilename, cudaStream_t strm);

    // Bind the model I/O using the already-resident input (no reload).
    // Requires external synchronization.
    void setup(cudaStream_t strm);

    // Run one inference. When the TV requested copyOutputEachRun, the output is
    // also copied device->host (stream-ordered; the airan_inference kind waits
    // for its slot instead). Requires external synchronization.
    void run(cudaStream_t strm);

    // Copy the latest inference output device->host on the given stream. The
    // caller must synchronize the stream before reading getOutputHost().
    void copyOutputToHost(cudaStream_t strm);

    // Print a short summary of the configured inference workload.
    void debugLog();

    // --- read-only accessors (for testing / evaluation) ---
    const float* getOutputHost() const { return m_workload->outputHost(); }
    const float* getInputHost() const { return m_workload->inputHost(); }
    int  batchSize() const { return m_workload->batchSize(); }
    int  obsDim() const { return m_workload->inputWidth(); }
    int  actionDim() const { return m_workload->outputWidth(); }
    int  outputElems() const { return batchSize() * actionDim(); }
    bool usesCudaGraph() const { return m_workload->usesCudaGraph(); }
    const char* precisionName() const { return m_workload->precisionName(); }
    const char* backendName() const { return m_workload->backendName(); }
    // The TV's model kind; empty for the trtEngine workload.
    const std::string& modelKind() const { return m_modelKind; }
    // The workload that runs the inferences, for results specific to its kind.
    const airanWorkload& workload() const { return *m_workload; }

private:
    std::string                    m_modelKind;
    std::unique_ptr<airanWorkload> m_workload;
};

}  // namespace cumac_ml

#endif  // CUMAC_ML_CUMAC_AIRAN_SUBCONTEXT_H_
