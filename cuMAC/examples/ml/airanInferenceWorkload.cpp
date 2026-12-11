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

#include "airanInferenceWorkload.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "airanUtil.h"

namespace cumac_ml {

namespace {

void checkCu(CUresult result, const char* what)
{
    if (result != CUDA_SUCCESS) {
        throw std::runtime_error(std::string("airan_inference CUDA error (") + what + "): " + airan::cuResultName(result));
    }
}

airan::Backend parseBackend(const std::string& name)
{
    if (name.empty() || name == "tensorrt") {
        return airan::Backend::TensorRt;
    }
    if (name == "cuda") {
        return airan::Backend::CudaKernel;
    }
    throw std::runtime_error("airan_inference: unknown inference backend '" + name + "' (cuda or tensorrt)");
}

airan::IoMode parseIoMode(const std::string& name)
{
    if (name.empty() || name == "host") {
        return airan::IoMode::PinnedHost;
    }
    if (name == "device") {
        return airan::IoMode::Device;
    }
    if (name == "gdr") {
        return airan::IoMode::GdrCopy;
    }
    throw std::runtime_error("airan_inference: unknown I/O mode '" + name + "' (host, device or gdr)");
}

void checkStatus(airan::Status st, const std::string& what)
{
    if (st == airan::Status::UNSUPPORTED_PROFILE) {
        throw airanUnsupportedError("airan_inference: " + what + " is not supported here (UNSUPPORTED_PROFILE)");
    }
    if (st != airan::Status::OK) {
        throw std::runtime_error("airan_inference: " + what + " failed (" + airan::statusName(st) + ")");
    }
}

}  // namespace

airanInferenceWorkload::airanInferenceWorkload(const airanTvConfig& cfg, const std::vector<float>& hostInput,
                                               const airanWorkloadOptions& options, cudaStream_t strm)
{
    m_modelPath   = cfg.modelPath;
    m_inputName   = cfg.inputName;
    m_outputName  = cfg.outputName;
    m_backend     = parseBackend(cfg.inferenceBackend);
    m_ioMode      = parseIoMode(options.ioMode);
    m_launchMode  = cfg.useCudaGraph != 0 ? airan::LaunchMode::PrebuiltGraph : airan::LaunchMode::Direct;
    m_fp16        = m_backend == airan::Backend::CudaKernel || options.halfPrecision != 0 || cfg.precision != 0;
    m_copyOutputEachRun = cfg.copyOutputEachRun != 0;
    m_batchSize   = cfg.batchSize;
    m_rowCapacity = std::max(cfg.maxBatchSize, cfg.batchSize);
    m_inputWidth  = cfg.obsDim;
    m_outputWidth = cfg.actionDim;
    if (m_rowCapacity > static_cast<int>(airan::MAX_ROWS)) {
        throw std::runtime_error("airan_inference: more than " + std::to_string(airan::MAX_ROWS) + " rows per slot");
    }

    const std::size_t inElems = static_cast<std::size_t>(m_batchSize) * static_cast<std::size_t>(m_inputWidth);
    m_input.assign(inElems, 0.0F);
    std::copy_n(hostInput.begin(), std::min(inElems, hostInput.size()), m_input.begin());
    m_output.assign(static_cast<std::size_t>(m_batchSize) * static_cast<std::size_t>(m_outputWidth), 0.0F);
    m_rowArgmax.assign(static_cast<std::size_t>(m_batchSize), airan::NO_ARGMAX);
    m_rowStatus.assign(static_cast<std::size_t>(m_batchSize), static_cast<uint16_t>(airan::RowStatus::Inactive));

    int32_t device = 0;
    if (airan::currentDeviceOrdinal(&device) != airan::Status::OK) {
        throw std::runtime_error("airan_inference: the current CUDA device cannot be determined");
    }
    airan::SessionConfig config;
    config.cudaDeviceOrdinal = device;
    config.rowCapacity       = static_cast<uint32_t>(m_rowCapacity);
    config.ringDepth         = RING_DEPTH;
    config.ioMode            = m_ioMode;
    config.streamMode        = strm != nullptr ? airan::StreamMode::CallerOwned : airan::StreamMode::ModuleOwned;
    if (strm != nullptr) {
        config.callerStream = strm;
    }
    config.launchMode = m_launchMode;

    airan::ModelSpec spec;
    spec.backend      = m_backend;
    spec.modelPath    = cfg.modelPath;
    spec.inputs       = {airan::TensorSpec{cfg.inputName, airan::ScalarType::F32, static_cast<uint32_t>(m_inputWidth)}};
    spec.outputs      = {airan::TensorSpec{cfg.outputName, airan::ScalarType::F32, static_cast<uint32_t>(m_outputWidth)}};
    spec.argmaxOutput = 0;
    spec.fp16         = m_fp16;
    checkStatus(m_session.initialize(config, spec), std::string("a ") + airan::backendName(m_backend) + " session in " +
                                                        airan::ioModeName(m_ioMode) + " I/O mode for " + m_modelPath);
    m_stream = m_session.stream();
    // Each event is owned by its handle from creation, so a failed second creation still destroys the first.
    const auto createEvent = [](EventHandle* event) {
        CUevent created = nullptr;
        checkCu(cuEventCreate(&created, CU_EVENT_DISABLE_TIMING), "cuEventCreate");
        event->reset(created);
    };
    createEvent(&m_forkEvent);
    createEvent(&m_joinEvent);
}

airanInferenceWorkload::~airanInferenceWorkload()
{
    (void)m_session.close();
}

void airanInferenceWorkload::reload(const std::string& /*tvFilename*/, const airanTvConfig& cfg,
                                    const std::vector<float>& hostInput, cudaStream_t strm)
{
    if (cfg.modelPath != m_modelPath || parseBackend(cfg.inferenceBackend) != m_backend ||
        cfg.inputName != m_inputName || cfg.outputName != m_outputName || cfg.obsDim != m_inputWidth ||
        cfg.actionDim != m_outputWidth || cfg.batchSize != m_batchSize ||
        std::max(cfg.maxBatchSize, cfg.batchSize) != m_rowCapacity) {
        throw std::runtime_error(
            "cumacAiranSubcontext::setup: the TV's model, tensor bindings or geometry differ from the session's");
    }
    std::fill(m_input.begin(), m_input.end(), 0.0F);
    std::copy_n(hostInput.begin(), std::min(m_input.size(), hostInput.size()), m_input.begin());
    m_copyOutputEachRun = cfg.copyOutputEachRun != 0;
    setup(strm);
}

void airanInferenceWorkload::setup(cudaStream_t /*strm*/)
{
    m_isSetup = true;
}

void airanInferenceWorkload::run(cudaStream_t strm)
{
    if (!m_isSetup) {
        throw std::runtime_error("cumacAiranSubcontext::run: setup() must be called before run()");
    }
    reap();
    // A null stream is the session's stream alone: no event ever touches the default stream.
    const bool fork = strm != nullptr && strm != m_stream;
    if (fork) {
        checkCu(cuEventRecord(m_forkEvent.get(), strm), "cuEventRecord");
        checkCu(cuStreamWaitEvent(m_stream, m_forkEvent.get(), 0), "cuStreamWaitEvent");
    }
    submit();
    if (fork) {
        checkCu(cuEventRecord(m_joinEvent.get(), m_stream), "cuEventRecord");
        checkCu(cuStreamWaitEvent(strm, m_joinEvent.get(), 0), "cuStreamWaitEvent");
    }
    if (m_copyOutputEachRun) {
        copyOutputToHost(strm);
    }
}

void airanInferenceWorkload::copyOutputToHost(cudaStream_t /*strm*/)
{
    checkCu(cuStreamSynchronize(m_stream), "cuStreamSynchronize");
    reap();
}

void airanInferenceWorkload::submit()
{
    airan::HostSlotView view;
    airan::Status       st = m_session.acquire(m_nextSlotId, &view);
    if (st == airan::Status::BUSY) {  // every ring entry is in flight: wait for them (not a critical-phase path)
        checkCu(cuStreamSynchronize(m_stream), "cuStreamSynchronize");
        reap();
        st = m_session.acquire(m_nextSlotId, &view);
    }
    checkStatus(st, "leasing a slot");
    ++m_nextSlotId;

    const uint32_t rows         = static_cast<uint32_t>(m_batchSize);
    view.header->numRows        = rows;
    view.header->deadlineMonoNs = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        view.rows[r] = airan::RowRecord{r, 0U, 0U, airan::ROW_FLAG_ACTIVE};
    }
    view.tensors[0].extent[0] = rows;
    st = m_session.writeInput(view.lease, view.inputs[0], m_input.data(), m_input.size() * sizeof(float));
    if (st == airan::Status::OK) {
        st = m_session.setup(view.lease);
    }
    if (st != airan::Status::OK) {
        (void)m_session.cancel(view.lease);
        checkStatus(st, "preparing a slot");
    }
    const airan::SubmitResult submitted = m_session.run(view.lease);
    if (submitted.kind == airan::SubmitKind::Rejected) {
        (void)m_session.cancel(view.lease);
    }
    if (submitted.kind != airan::SubmitKind::Accepted) {
        throw std::runtime_error(std::string("airan_inference: a slot was not accepted (") +
                                 airan::statusName(submitted.status) + ")");
    }
    m_pending[(m_pendingHead + m_pendingCount) % RING_DEPTH] = submitted.ticket;
    ++m_pendingCount;
}

void airanInferenceWorkload::reap()
{
    while (m_pendingCount != 0) {
        const airan::Ticket        ticket = m_pending[m_pendingHead];
        airan::HostResultView      result;
        const airan::CollectResult c = m_session.collect(ticket, &result);
        if (c.kind == airan::CollectKind::NOT_READY) {
            return;
        }
        m_pendingHead = (m_pendingHead + 1U) % RING_DEPTH;
        --m_pendingCount;
        if (c.kind == airan::CollectKind::READY) {
            keepResult(result);
            checkStatus(m_session.release(ticket), "releasing a slot");
        } else if (c.kind == airan::CollectKind::FAILED) {
            (void)m_session.expire(ticket);
            throw std::runtime_error("airan_inference: slot " + std::to_string(ticket.slotId) + " failed (" +
                                     airan::statusName(c.reason) + ")");
        }
    }
}

void airanInferenceWorkload::keepResult(const airan::HostResultView& result)
{
    const auto* out = static_cast<const float*>(result.outputs[0]);
    std::memcpy(m_output.data(), out, m_output.size() * sizeof(float));
    const uint32_t rows = std::min(result.header->rowCount, static_cast<uint32_t>(m_batchSize));
    for (uint32_t r = 0; r < rows; ++r) {
        m_rowArgmax[r] = result.rows[r].argmax;
        m_rowStatus[r] = result.rows[r].status;
    }
    ++m_collected;
}

bool airanInferenceWorkload::usesCudaGraph() const
{
    return m_launchMode == airan::LaunchMode::PrebuiltGraph;
}

const char* airanInferenceWorkload::precisionName() const
{
    return m_fp16 ? "fp16" : "fp32";
}

const char* airanInferenceWorkload::backendName() const
{
    return airan::backendName(m_backend);
}

const char* airanInferenceWorkload::ioModeName() const
{
    return airan::ioModeName(m_ioMode);
}

void airanInferenceWorkload::debugLog() const
{
    printf("********************************************\n");
    printf("** cuMAC AI-RAN inference subcontext (model kind %s):\n\n", AIRAN_INFERENCE_MODEL_KIND);
    printf("model:           %s\n", m_modelPath.c_str());
    printf("backend:         %s\n", backendName());
    printf("I/O mode:        %s\n", ioModeName());
    printf("precision:       %s\n", precisionName());
    printf("CUDA graph:      %s\n", usesCudaGraph() ? "on" : "off");
    printf("rows per slot:   %d (capacity %d)\n", m_batchSize, m_rowCapacity);
    printf("input  [rows, %d] -> output [rows, %d]\n", m_inputWidth, m_outputWidth);
    printf("ring depth:      %u\n", RING_DEPTH);
    printf("%s", airan::memoryInfoToText(m_session.getMemoryInfo()).c_str());
    printf("********************************************\n");
}

std::unique_ptr<airanWorkload> makeAiranInferenceWorkload(const airanTvConfig& cfg, const std::vector<float>& hostInput,
                                                         const airanWorkloadOptions& options, cudaStream_t strm)
{
    return std::make_unique<airanInferenceWorkload>(cfg, hostInput, options, strm);
}

}  // namespace cumac_ml
