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

#ifndef CUMAC_ML_AIRAN_INFERENCE_WORKLOAD_H_
#define CUMAC_ML_AIRAN_INFERENCE_WORKLOAD_H_

#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>

#include "airanSession.h"
#include "airanWorkload.h"

namespace cumac_ml {

/** The TV model kind of the slot-based inference module (cumacAiranInference). */
inline constexpr const char* AIRAN_INFERENCE_MODEL_KIND = "airan_inference";

/** Thrown when this device, build or host cannot run the requested configuration (for example GDRCopy is unusable). */
class airanUnsupportedError final : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/**
 * The workload of model kind "airan_inference": an airan::InferenceSession (slot ring, I/O arena, direct CUDA or TensorRT
 * engine) behind the subcontext lifecycle.
 *
 * TV: "modelPath" is a multilayer perceptron file (both engines) or, for TensorRT, an ONNX or engine file with one input
 * "inputName" [rows, obsDim] and one output "outputName" [rows, actionDim], both FP32. "inferenceBackend" selects the
 * engine ("cuda" or "tensorrt", the default). Every slot holds maxBatchSize rows, of which the first batchSize carry the
 * TV input. The I/O mode comes from the subcontext's `ioMode`: "host" (pinned host memory, the default), "device" or
 * "gdr" (GDRCopy).
 *
 * Each run() is one slot: it leases a ring entry, writes the input, and launches the slot on the session's stream, which
 * is the construction stream (other streams are ordered with events). Results are collected without waiting by later
 * run() calls, and by copyOutputToHost(), which waits for the GPU work; outputHost() and the row results are those of the
 * latest collected slot. With the TV's copyOutputEachRun, run() ends with copyOutputToHost(), so it waits for its own
 * slot and outputHost() is that slot's result.
 *
 * run() is not a Rule 3.1 critical-phase call. Apart from the CUDA copies of the "device" I/O mode, it waits for the GPU
 * when every ring entry is in flight: it synchronizes the session's stream, collects the finished slots and then leases
 * an entry, so the caller always gets its slot accepted at the cost of that wait. Every call requires external
 * synchronization.
 */
class airanInferenceWorkload final : public airanWorkload {
public:
    inline static constexpr uint32_t RING_DEPTH = 4;

    /**
     * Creates the session of the TV's model and binds the input of every slot.
     *
     * @param[in] cfg       the TV's configuration (copied)
     * @param[in] hostInput the TV's input, batchSize x obsDim values (copied; missing values are zero)
     * @param[in] options   the subcontext's options: the I/O mode and FP16
     * @param[in] strm      an explicit stream of the caller, which then owns it and keeps it valid until the workload is
     *                      destroyed and which every slot runs on; nullptr makes the session create and own its stream
     * @throws airanUnsupportedError when this device, build or host cannot run the configuration; std::runtime_error for
     *         an invalid TV or a CUDA failure
     */
    airanInferenceWorkload(const airanTvConfig& cfg, const std::vector<float>& hostInput,
                           const airanWorkloadOptions& options, cudaStream_t strm);
    /** Closes the session, which drains its stream. */
    ~airanInferenceWorkload() override;
    airanInferenceWorkload(const airanInferenceWorkload&)            = delete;
    airanInferenceWorkload& operator=(const airanInferenceWorkload&) = delete;

    /**
     * Takes the input (and copyOutputEachRun) of another TV with the same model, backend, tensor names and geometry;
     * throws std::runtime_error when they differ.
     */
    void reload(const std::string& tvFilename, const airanTvConfig& cfg, const std::vector<float>& hostInput,
                cudaStream_t strm) override;
    /** Arms run(); the input is already bound. */
    void setup(cudaStream_t strm) override;
    /**
     * Runs one slot (see the class comment).
     *
     * @param[in] strm the caller's stream: the slot runs after the work queued on it so far, and work queued on it later
     *                 runs after the slot. nullptr runs the slot on the session's stream alone, ordered with no other stream.
     */
    void run(cudaStream_t strm) override;
    /** Waits for the session's GPU work and collects every outstanding slot; outputHost() is then readable. */
    void copyOutputToHost(cudaStream_t strm) override;
    void debugLog() const override;

    [[nodiscard]] int batchSize() const override { return m_batchSize; }
    [[nodiscard]] int inputWidth() const override { return m_inputWidth; }
    [[nodiscard]] int outputWidth() const override { return m_outputWidth; }
    [[nodiscard]] const float* inputHost() const override { return m_input.data(); }
    [[nodiscard]] const float* outputHost() const override { return m_output.data(); }
    [[nodiscard]] bool usesCudaGraph() const override;
    [[nodiscard]] const char* precisionName() const override;
    [[nodiscard]] const char* backendName() const override;

    /** The session's I/O mode: "host", "device" or "gdr". */
    [[nodiscard]] const char* ioModeName() const;
    /** Per-row argmax of the output of the latest collected slot (airan::NO_ARGMAX for an inactive row). */
    [[nodiscard]] const std::vector<int16_t>& rowArgmax() const { return m_rowArgmax; }
    /** Per-row airan::RowStatus of the latest collected slot. */
    [[nodiscard]] const std::vector<uint16_t>& rowStatus() const { return m_rowStatus; }
    /** Slots whose result was collected. */
    [[nodiscard]] uint64_t collectedSlots() const { return m_collected; }
    /** The session's counters. */
    [[nodiscard]] airan::SessionStats sessionStats() const { return m_session.getStats(); }

private:
    struct EventDeleter {
        void operator()(CUevent event) const noexcept { (void)cuEventDestroy(event); }
    };
    using EventHandle = std::unique_ptr<CUevent_st, EventDeleter>;

    void reap();
    void keepResult(const airan::HostResultView& result);
    void submit();

    std::string           m_modelPath;
    std::string           m_inputName;   ///< the tensor names the session is bound to
    std::string           m_outputName;
    airan::Backend        m_backend     = airan::Backend::TensorRt;
    airan::IoMode         m_ioMode      = airan::IoMode::PinnedHost;
    airan::LaunchMode     m_launchMode  = airan::LaunchMode::PrebuiltGraph;
    bool                  m_fp16        = false;
    bool                  m_copyOutputEachRun = false;
    int                   m_batchSize   = 0;
    int                   m_rowCapacity = 0;
    int                   m_inputWidth  = 0;
    int                   m_outputWidth = 0;
    std::vector<float>    m_input;   ///< [batchSize, inputWidth]
    std::vector<float>    m_output;  ///< [batchSize, outputWidth] of the latest collected slot
    std::vector<int16_t>  m_rowArgmax;
    std::vector<uint16_t> m_rowStatus;

    airan::InferenceSession   m_session;
    CUstream                  m_stream     = nullptr;  ///< the session's stream
    EventHandle               m_forkEvent;            ///< the caller's stream -> the session's stream
    EventHandle               m_joinEvent;            ///< the session's stream -> the caller's stream
    /// Accepted slots, oldest first: m_pendingCount tickets from m_pendingHead. Each holds a ring entry until it is
    /// reaped, so at most RING_DEPTH are pending.
    std::array<airan::Ticket, RING_DEPTH> m_pending{};
    uint32_t                  m_pendingHead  = 0;
    uint32_t                  m_pendingCount = 0;
    uint64_t                  m_nextSlotId = 0;
    uint64_t                  m_collected  = 0;
    bool                      m_isSetup    = false;
};

/** The factory of model kind "airan_inference": the arguments of the constructor; returns the owning workload. */
[[nodiscard]] std::unique_ptr<airanWorkload> makeAiranInferenceWorkload(const airanTvConfig&        cfg,
                                                                       const std::vector<float>&   hostInput,
                                                                       const airanWorkloadOptions& options,
                                                                       cudaStream_t                strm);

}  // namespace cumac_ml

#endif  // CUMAC_ML_AIRAN_INFERENCE_WORKLOAD_H_
