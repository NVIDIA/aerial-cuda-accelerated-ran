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

#include "cumacAiranSubcontext.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>

#include <cuda.h>

#include "airanInferenceWorkload.h"
#include "trtEngine.h"

namespace cumac_ml {

namespace {

// Throwing CUDA error check (kept local so this TU does not need cumac.h just
// for its CUDA_CHECK_ERR macro, matching trtEngine.cpp).
inline void cuCheckAiran(CUresult result, const char* what) {
    if (result != CUDA_SUCCESS) {
        const char* name = nullptr;
        if (cuGetErrorName(result, &name) != CUDA_SUCCESS || name == nullptr) {
            name = "unrecognized CUDA error";
        }
        throw std::runtime_error(std::string("cumacAiranSubcontext CUDA error (") + what + "): " + name);
    }
}

// Owners of pinned host and device buffers of floats.
struct PinnedFree {
    void operator()(float* p) const noexcept { (void)cuMemFreeHost(p); }
};
struct DeviceFree {
    void operator()(float* p) const noexcept { (void)cuMemFree(reinterpret_cast<CUdeviceptr>(p)); }
};
using PinnedBuffer = std::unique_ptr<float[], PinnedFree>;
using DeviceBuffer = std::unique_ptr<float[], DeviceFree>;

PinnedBuffer allocPinned(size_t count, const char* what) {
    void* p = nullptr;
    cuCheckAiran(cuMemAllocHost(&p, count * sizeof(float)), what);
    return PinnedBuffer(static_cast<float*>(p));
}

DeviceBuffer allocDevice(size_t count, const char* what) {
    CUdeviceptr d = 0;
    cuCheckAiran(cuMemAlloc(&d, count * sizeof(float)), what);
    return DeviceBuffer(reinterpret_cast<float*>(d));
}

CUdeviceptr devicePtr(const DeviceBuffer& buffer) {
    return reinterpret_cast<CUdeviceptr>(buffer.get());
}

// The workload of a TV without a model kind: one trtEngine with one FP32 input and one FP32 output, and pinned host
// staging buffers for both.
class trtEngineWorkload final : public airanWorkload {
public:
    trtEngineWorkload(const airanTvConfig& cfg, const std::vector<float>& hostInput, uint8_t halfPrecision,
                      cudaStream_t strm);
    ~trtEngineWorkload() override = default;  // the engine, declared last, goes before the buffers it may reference
    trtEngineWorkload(const trtEngineWorkload&)            = delete;
    trtEngineWorkload& operator=(const trtEngineWorkload&) = delete;

    void reload(const std::string& tvFilename, const airanTvConfig& cfg, const std::vector<float>& hostInput,
                cudaStream_t strm) override;
    void setup(cudaStream_t strm) override;
    void run(cudaStream_t strm) override;
    void copyOutputToHost(cudaStream_t strm) override;
    void debugLog() const override;

    [[nodiscard]] int batchSize() const override { return m_batchSize; }
    [[nodiscard]] int inputWidth() const override { return m_obsDim; }
    [[nodiscard]] int outputWidth() const override { return m_actionDim; }
    [[nodiscard]] const float* inputHost() const override { return m_hInput.get(); }
    [[nodiscard]] const float* outputHost() const override { return m_hOutput.get(); }
    [[nodiscard]] bool usesCudaGraph() const override { return m_engine ? m_engine->usesCudaGraph() : false; }
    [[nodiscard]] const char* precisionName() const override { return m_engine ? m_engine->precisionName() : "n/a"; }
    [[nodiscard]] const char* backendName() const override { return "tensorrt"; }

private:
    // Resolved configuration.
    std::string m_modelPath;
    std::string m_inputName;
    std::string m_outputName;
    int     m_obsDim            = 0;
    int     m_actionDim         = 0;
    int     m_batchSize         = 0;
    int     m_maxBatchSize      = 0;
    uint8_t m_copyOutputEachRun = 0;

    // Host (pinned) staging buffers and device I/O buffers (sized for maxBatch).
    PinnedBuffer       m_hInput;
    PinnedBuffer       m_hOutput;
    DeviceBuffer       m_dInput;
    DeviceBuffer       m_dOutput;
    std::vector<void*> m_inputBuffers;
    std::vector<void*> m_outputBuffers;

    // TensorRT engine wrapper; declared after the buffers so that it is destroyed first.
    std::unique_ptr<trtEngine> m_engine;

    // True once the engine I/O tensors have been bound via setup().
    bool m_isSetup = false;
};


trtEngineWorkload::trtEngineWorkload(const airanTvConfig&      cfg,
                                     const std::vector<float>& hostInput,
                                     uint8_t                   halfPrecision,
                                     cudaStream_t              strm)
{
    m_modelPath         = cfg.modelPath;
    m_inputName         = cfg.inputName.empty() ? "obs" : cfg.inputName;
    m_outputName        = cfg.outputName.empty() ? "logits" : cfg.outputName;
    m_obsDim            = cfg.obsDim;
    m_actionDim         = cfg.actionDim;
    m_batchSize         = cfg.batchSize;
    m_maxBatchSize      = (cfg.maxBatchSize >= cfg.batchSize) ? cfg.maxBatchSize : cfg.batchSize;
    m_copyOutputEachRun = cfg.copyOutputEachRun;

    // Assemble the engine build/run configuration. halfPrecision forces FP16;
    // otherwise the TV's stored precision is honored.
    trtEngineConfig engCfg;
    engCfg.modelPath                = m_modelPath;
    engCfg.precision                = (halfPrecision != 0 || cfg.precision != 0)
                                          ? trtPrecision::kFP16
                                          : trtPrecision::kFP32;
    engCfg.useCudaGraph             = (cfg.useCudaGraph != 0);
    engCfg.builderOptimizationLevel = cfg.builderOptLevel;
    engCfg.enableEngineCache        = true;
    engCfg.forceRebuild             = false;
    engCfg.inputName                = m_inputName;
    engCfg.outputName               = m_outputName;
    if (!cfg.ptToOnnxScript.empty()) {
        engCfg.ptToOnnxScript = cfg.ptToOnnxScript;
    }
    engCfg.verbose = false;  // keep the subcontext quiet inside the test bench

    const std::vector<trtTensorPrms_t> inputTensorPrms  = {{m_inputName, {m_maxBatchSize, m_obsDim}}};
    const std::vector<trtTensorPrms_t> outputTensorPrms = {{m_outputName, {m_maxBatchSize, m_actionDim}}};

    m_engine = std::make_unique<trtEngine>(engCfg, static_cast<uint32_t>(m_maxBatchSize),
                                           inputTensorPrms, outputTensorPrms);

    // Allocate host (pinned) staging + device I/O buffers, sized for max batch. Every fallible step precedes the initial
    // upload, so a failure never frees staging memory that a queued upload still reads.
    const size_t inElems  = static_cast<size_t>(m_maxBatchSize) * static_cast<size_t>(m_obsDim);
    const size_t outElems = static_cast<size_t>(m_maxBatchSize) * static_cast<size_t>(m_actionDim);

    m_hInput        = allocPinned(inElems, "cuMemAllocHost(hInput)");
    m_hOutput       = allocPinned(outElems, "cuMemAllocHost(hOutput)");
    m_dInput        = allocDevice(inElems, "cuMemAlloc(dInput)");
    m_dOutput       = allocDevice(outElems, "cuMemAlloc(dOutput)");
    m_inputBuffers  = {static_cast<void*>(m_dInput.get())};
    m_outputBuffers = {static_cast<void*>(m_dOutput.get())};

    // Seed the host input from the TV (zero-fill if none was provided).
    std::memset(m_hInput.get(), 0, inElems * sizeof(float));
    if (!hostInput.empty()) {
        const size_t n = std::min(inElems, hostInput.size());
        std::memcpy(m_hInput.get(), hostInput.data(), n * sizeof(float));
    }
    std::memset(m_hOutput.get(), 0, outElems * sizeof(float));

    cuCheckAiran(cuMemcpyHtoDAsync(devicePtr(m_dInput), m_hInput.get(), inElems * sizeof(float), strm),
                 "cuMemcpyHtoDAsync(dInput init)");
}


void trtEngineWorkload::reload(const std::string& /*tvFilename*/, const airanTvConfig& cfg,
                               const std::vector<float>& hostInput, cudaStream_t strm)
{
    // The engine is fixed at construction time; a setup() TV may only refresh
    // the input observations, not change the model geometry.
    if (cfg.obsDim != m_obsDim || cfg.actionDim != m_actionDim || cfg.batchSize != m_batchSize ||
        std::max(cfg.maxBatchSize, cfg.batchSize) != m_maxBatchSize) {
        throw std::runtime_error(
            "cumacAiranSubcontext::setup: TV geometry differs from the built engine");
    }

    const size_t inElems = static_cast<size_t>(m_maxBatchSize) * static_cast<size_t>(m_obsDim);
    if (!hostInput.empty()) {
        const size_t n = std::min(inElems, hostInput.size());
        std::memcpy(m_hInput.get(), hostInput.data(), n * sizeof(float));
    }
    cuCheckAiran(cuMemcpyHtoDAsync(devicePtr(m_dInput), m_hInput.get(), inElems * sizeof(float), strm),
                 "cuMemcpyHtoDAsync(dInput setup)");

    setup(strm);
}


void trtEngineWorkload::setup(cudaStream_t /*strm*/)
{
    if (!m_engine->setup(m_inputBuffers, m_outputBuffers, static_cast<uint32_t>(m_batchSize))) {
        throw std::runtime_error("cumacAiranSubcontext::setup: trtEngine setup() failed");
    }
    m_isSetup = true;
}


void trtEngineWorkload::run(cudaStream_t strm)
{
    if (!m_isSetup) {
        throw std::runtime_error("cumacAiranSubcontext::run: setup() must be called before run()");
    }
    if (!m_engine->run(strm)) {
        throw std::runtime_error("cumacAiranSubcontext::run: trtEngine run() failed");
    }
    if (m_copyOutputEachRun) {
        copyOutputToHost(strm);
    }
}


void trtEngineWorkload::copyOutputToHost(cudaStream_t strm)
{
    const size_t outElems = static_cast<size_t>(m_batchSize) * static_cast<size_t>(m_actionDim);
    cuCheckAiran(cuMemcpyDtoHAsync(m_hOutput.get(), devicePtr(m_dOutput), outElems * sizeof(float), strm),
                 "cuMemcpyDtoHAsync(hOutput)");
}


void trtEngineWorkload::debugLog() const
{
    printf("********************************************\n");
    printf("** cuMAC AI-RAN inference subcontext:\n\n");
    printf("model:           %s\n", m_modelPath.c_str());
    printf("precision:       %s\n", precisionName());
    printf("CUDA graph:      %s\n", usesCudaGraph() ? "on" : "off");
    printf("input  '%s':  [%d, %d]\n", m_inputName.c_str(), m_batchSize, m_obsDim);
    printf("output '%s':  [%d, %d]\n", m_outputName.c_str(), m_batchSize, m_actionDim);
    printf("maxBatchSize:    %d\n", m_maxBatchSize);
    printf("copyOutputEachRun: %d\n", m_copyOutputEachRun);
    printf("********************************************\n");
}


// Workload factories of the registered model kinds, held by shared handles: under the mutex a lookup copies only a handle,
// and a replaced factory is destroyed after the mutex is released (its captures may register another kind).
using FactoryHandle = std::shared_ptr<const airanWorkloadFactory>;
struct workloadRegistry {
    std::mutex                           mutex;
    std::map<std::string, FactoryHandle> factories;
};

workloadRegistry& registry() {
    static workloadRegistry r;
    return r;
}

std::string kindName(const std::string& modelKind) {
    return modelKind.empty() ? std::string("trtEngine (no model kind)") : modelKind;
}

std::unique_ptr<airanWorkload> makeWorkload(const airanTvConfig&      cfg,
                                            const std::vector<float>& hostInput,
                                            const std::string&        tvFilename,
                                            const airanWorkloadOptions& options,
                                            cudaStream_t              strm)
{
    if (cfg.modelPath.empty()) {
        throw std::runtime_error("cumacAiranSubcontext: TV has no model path");
    }
    if (cfg.obsDim <= 0 || cfg.actionDim <= 0 || cfg.batchSize <= 0) {
        throw std::runtime_error("cumacAiranSubcontext: invalid TV dimensions");
    }
    if (cfg.modelKind.empty()) {
        return std::make_unique<trtEngineWorkload>(cfg, hostInput, options.halfPrecision, strm);
    }
    if (cfg.modelKind == AIRAN_INFERENCE_MODEL_KIND) {
        return makeAiranInferenceWorkload(cfg, hostInput, options, strm);
    }

    FactoryHandle factory;
    {
        workloadRegistry&            r = registry();
        const std::lock_guard<std::mutex> lock(r.mutex);
        const auto                   it = r.factories.find(cfg.modelKind);
        if (it != r.factories.end()) {
            factory = it->second;
        }
    }
    if (!factory) {
        throw std::runtime_error("cumacAiranSubcontext: no workload is registered for the TV's model kind '" +
                                 cfg.modelKind + "'");
    }
    std::unique_ptr<airanWorkload> workload = (*factory)(cfg, hostInput, tvFilename, options, strm);
    if (!workload) {
        throw std::runtime_error("cumacAiranSubcontext: the factory of model kind '" + cfg.modelKind +
                                 "' returned no workload");
    }
    return workload;
}

void checkGpu(uint8_t in_GPU) {
    if (in_GPU != 1) {
        throw std::runtime_error(
            "cumacAiranSubcontext: only GPU inference is supported (in_GPU must be 1)");
    }
}

}  // namespace


void registerAiranWorkload(const std::string& modelKind, airanWorkloadFactory factory)
{
    if (modelKind.empty() || !factory) {
        throw std::invalid_argument("registerAiranWorkload: a model kind and a factory are required");
    }
    if (modelKind == AIRAN_INFERENCE_MODEL_KIND) {
        throw std::invalid_argument(std::string("registerAiranWorkload: model kind '") + AIRAN_INFERENCE_MODEL_KIND +
                                    "' is built in");
    }
    auto          handle = std::make_shared<const airanWorkloadFactory>(std::move(factory));
    FactoryHandle replaced;  // destroyed after the lock is released
    {
        workloadRegistry&                 r = registry();
        const std::lock_guard<std::mutex> lock(r.mutex);
        FactoryHandle&                    slot = r.factories[modelKind];
        replaced = std::move(slot);
        slot     = std::move(handle);
    }
}


cumacAiranSubcontext::cumacAiranSubcontext(const std::string& tvFilename,
                                           uint8_t            in_GPU,
                                           uint8_t            in_halfPrecision,
                                           cudaStream_t       strm,
                                           const std::string& ioMode)
{
    checkGpu(in_GPU);

    airanTvConfig      cfg;
    std::vector<float> hostInput;
    loadAiranTv(tvFilename, cfg, hostInput);

    m_modelKind = cfg.modelKind;
    m_workload  = makeWorkload(cfg, hostInput, tvFilename, airanWorkloadOptions{in_halfPrecision, ioMode}, strm);
}


cumacAiranSubcontext::cumacAiranSubcontext(const airanTvConfig&      cfg,
                                           const std::vector<float>& hostInput,
                                           uint8_t                   in_GPU,
                                           uint8_t                   in_halfPrecision,
                                           cudaStream_t              strm)
{
    checkGpu(in_GPU);

    m_modelKind = cfg.modelKind;
    m_workload  = makeWorkload(cfg, hostInput, std::string(), airanWorkloadOptions{in_halfPrecision, {}}, strm);
}


cumacAiranSubcontext::~cumacAiranSubcontext() = default;


void cumacAiranSubcontext::setup(const std::string& tvFilename, cudaStream_t strm)
{
    airanTvConfig      cfg;
    std::vector<float> hostInput;
    loadAiranTv(tvFilename, cfg, hostInput);

    // The workload is fixed at construction time: a TV of another model kind cannot replace it.
    if (cfg.modelKind != m_modelKind) {
        throw std::runtime_error("cumacAiranSubcontext::setup: a TV of model kind " + kindName(cfg.modelKind) +
                                 " cannot replace one of model kind " + kindName(m_modelKind));
    }
    m_workload->reload(tvFilename, cfg, hostInput, strm);
}


void cumacAiranSubcontext::setup(cudaStream_t strm)
{
    m_workload->setup(strm);
}


void cumacAiranSubcontext::run(cudaStream_t strm)
{
    m_workload->run(strm);
}


void cumacAiranSubcontext::copyOutputToHost(cudaStream_t strm)
{
    m_workload->copyOutputToHost(strm);
}


void cumacAiranSubcontext::debugLog()
{
    m_workload->debugLog();
}

}  // namespace cumac_ml
