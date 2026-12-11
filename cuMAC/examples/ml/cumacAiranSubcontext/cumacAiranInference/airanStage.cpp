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

#include "airanStage.h"

#include <string>
#include <vector>

#include "airanEngine.h"
#include "airanKernels.h"
#include "airanUtil.h"

namespace cumac_ml::airan {

namespace {

[[nodiscard]] uint64_t versionFromSha(const std::string& sha) noexcept
{
    uint64_t v = 0;
    for (std::size_t i = 0; i < 16 && i < sha.size(); ++i) {
        const char c = sha[i];
        const uint64_t digit = c >= 'a' ? static_cast<uint64_t>(c - 'a' + 10) : static_cast<uint64_t>(c - '0');
        v = (v << 4U) | (digit & 0xFU);
    }
    return v == 0 ? 1U : v;
}

template <typename T>
[[nodiscard]] T* at(uint64_t base, const Span& span) noexcept
{
    return reinterpret_cast<T*>(base + span.offsetBytes);
}

}  // namespace

struct InferenceStage::Impl {
    const IoPlan*                    plan      = nullptr;
    uint64_t                         base      = 0;
    uint64_t                         hostAlias = 0;
    LaunchMode                       launchMode = LaunchMode::PrebuiltGraph;
    std::unique_ptr<InferenceEngine> engine;
    std::vector<ResultKernelArgs>    resultArgs;
    std::vector<CUgraph>             graphs;
    std::vector<CUgraphExec>         execs;
    uint64_t                         modelVersion = 0;
    bool                             engineWritesResults = false;  ///< the engine writes the result block itself
    bool                             ready        = false;

    /// The work of entry `e`, enqueued directly (also what the graphs capture).
    [[nodiscard]] CUresult enqueueDirect(uint32_t e, CUstream stream) noexcept
    {
        const EntryIoLayout& io = plan->entries[e];
        if (hostAlias != 0) {
            // Metadata and input: from the start of the metadata block to the end of the input tensors, in whole 4-byte
            // words (an odd F16 count ends on 2 bytes); the rounding stays in the padding before the result block.
            const uint64_t first = io.metadata.offsetBytes;
            const uint64_t bytes = (io.input.offsetBytes + io.input.lengthBytes - first + 3U) / 4U * 4U;
            const CUresult in    = launchHostCopy(stream, at<uint8_t>(base, Span{first, 0}),
                                                  at<const uint8_t>(hostAlias, Span{first, 0}), bytes);
            if (in != CUDA_SUCCESS) {
                return in;
            }
        }
        const CUresult model = engine->enqueue(e, stream);
        if (model != CUDA_SUCCESS) {
            return model;
        }
        const CUresult result = engineWritesResults ? CUDA_SUCCESS : launchResultKernel(resultArgs[e], stream);
        if (result != CUDA_SUCCESS || hostAlias == 0) {
            return result;
        }
        return launchHostCopy(stream, at<uint8_t>(hostAlias, io.results), at<const uint8_t>(base, io.results),
                              (io.results.lengthBytes + 3U) / 4U * 4U);
    }
};

InferenceStage::InferenceStage() : p_(std::make_unique<Impl>()) {}

InferenceStage::~InferenceStage()
{
    release();
}

Status InferenceStage::prepare(CUstream stream, const IoPlan& plan, uint64_t arenaDeviceBase, uint64_t hostAlias,
                               const ModelSpec& spec, LaunchMode launchMode) noexcept
{
    Impl& s = *p_;
    if (s.ready || s.engine != nullptr) {
        return Status::INVALID_STATE;
    }
    if (arenaDeviceBase == 0 || plan.entries.empty() || plan.numInputs != spec.inputs.size() ||
        plan.numOutputs != spec.outputs.size() ||
        (spec.argmaxOutput != NO_ARGMAX_OUTPUT &&
         (spec.argmaxOutput >= spec.outputs.size() || spec.outputs[spec.argmaxOutput].width > MAX_ARGMAX_WIDTH))) {
        return Status::INVALID_INPUT;
    }
    try {
        s.engine = makeEngine(spec.backend);
        if (s.engine == nullptr) {
            AIRAN_LOGE("stage: this build has no {} engine", backendName(spec.backend));
            return Status::UNSUPPORTED_PROFILE;
        }
        s.plan       = &plan;
        s.base       = arenaDeviceBase;
        s.hostAlias  = hostAlias;
        s.launchMode = launchMode;
        std::vector<EngineTensors> tensors(plan.entries.size());
        s.resultArgs.assign(plan.entries.size(), ResultKernelArgs{});
        for (std::size_t e = 0; e < plan.entries.size(); ++e) {
            const EntryIoLayout& io   = plan.entries[e];
            ResultKernelArgs&    args = s.resultArgs[e];
            args.header       = at<const SlotHeader>(s.base, io.header);
            args.rows         = at<const RowRecord>(s.base, io.rows);
            args.resultHeader = at<ResultHeader>(s.base, io.results);
            args.resultRows   = at<RowResult>(s.base, io.resultRows);
            args.rowCapacity  = plan.rowCapacity;
            args.numInputs    = plan.numInputs;
            args.numOutputs   = plan.numOutputs;
            args.argmaxOutput = spec.argmaxOutput == NO_ARGMAX_OUTPUT ? -1 : static_cast<int32_t>(spec.argmaxOutput);
            for (uint32_t i = 0; i < plan.numInputs; ++i) {
                tensors[e].inputs[i] = at<const void>(s.base, io.inputTensors[i]);
                args.inputs[i] = DeviceTensor{tensors[e].inputs[i], spec.inputs[i].width,
                                              static_cast<uint32_t>(spec.inputs[i].type)};
            }
            for (uint32_t i = 0; i < plan.numOutputs; ++i) {
                tensors[e].outputs[i] = at<void>(s.base, io.outputTensors[i]);
                args.outputs[i] = DeviceTensor{tensors[e].outputs[i], spec.outputs[i].width,
                                               static_cast<uint32_t>(spec.outputs[i].type)};
            }
        }
        const Status loaded = s.engine->load(spec, plan.rowCapacity, tensors, stream);
        if (loaded != Status::OK) {
            // A failed load can leave uploads queued: the engine goes only once they drained.
            if (cuStreamSynchronize(stream) == CUDA_SUCCESS) {
                s.engine.reset();
            }
            return loaded;
        }
        s.engineWritesResults = s.engine->writesResults(s.resultArgs);
        s.modelVersion        = versionFromSha(s.engine->modelSha256());

        // Every entry runs once directly (on the zeroed arena): engines must have run before their enqueue is captured.
        for (uint32_t e = 0; e < plan.entries.size(); ++e) {
            if (s.enqueueDirect(e, stream) != CUDA_SUCCESS) {
                AIRAN_LOGE("stage: the first run of ring entry {} failed", e);
                // The earlier entries' first runs may still be queued: release() only once they drained.
                if (cuStreamSynchronize(stream) == CUDA_SUCCESS) {
                    release();
                }
                return Status::CUDA_ERROR;
            }
        }
        if (cuStreamSynchronize(stream) != CUDA_SUCCESS) {
            AIRAN_LOGE("stage: the first runs of the ring entries did not drain");
            return Status::CUDA_ERROR;  // the engine stays: the caller drains and releases, or abandons the stage
        }
        if (launchMode == LaunchMode::PrebuiltGraph) {
            // Reserved first: once CUDA returns a handle, storing it cannot throw, so release() always sees it.
            s.graphs.reserve(plan.entries.size());
            s.execs.reserve(plan.entries.size());
            for (uint32_t e = 0; e < plan.entries.size(); ++e) {
                CUgraph     graph = nullptr;
                CUgraphExec exec  = nullptr;
                if (cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) != CUDA_SUCCESS) {
                    release();
                    return Status::CUDA_ERROR;
                }
                const CUresult captured = s.enqueueDirect(e, stream);
                const CUresult ended    = cuStreamEndCapture(stream, &graph);
                if (captured != CUDA_SUCCESS || ended != CUDA_SUCCESS || graph == nullptr) {
                    AIRAN_LOGE("stage: capturing the graph of ring entry {} failed", e);
                    if (graph != nullptr) {
                        (void)cuGraphDestroy(graph);
                    }
                    release();
                    return Status::CUDA_ERROR;
                }
                s.graphs.push_back(graph);
                if (cuGraphInstantiate(&exec, graph, 0) != CUDA_SUCCESS || exec == nullptr) {
                    release();
                    return Status::CUDA_ERROR;
                }
                s.execs.push_back(exec);
                if (cuGraphUpload(exec, stream) != CUDA_SUCCESS) {
                    release();
                    return Status::CUDA_ERROR;
                }
            }
        }
    } catch (const std::bad_alloc&) {
        release();
        return Status::INVALID_INPUT;
    }
    s.ready = true;
    return Status::OK;
}

Status InferenceStage::enqueue(uint32_t entry, CUstream stream) noexcept
{
    Impl& s = *p_;
    if (!s.ready || s.plan == nullptr || entry >= s.plan->entries.size()) {
        return Status::INVALID_INPUT;
    }
    const CUresult err = s.launchMode == LaunchMode::PrebuiltGraph ? cuGraphLaunch(s.execs[entry], stream)
                                                                   : s.enqueueDirect(entry, stream);
    if (err != CUDA_SUCCESS) {
        AIRAN_LOGE_LIMITED("stage: enqueue of ring entry {} failed: {}", entry, cuResultName(err));
        return Status::CUDA_ERROR;
    }
    return Status::OK;
}

bool InferenceStage::prepared() const noexcept
{
    return p_->ready;
}

bool InferenceStage::usesGraphs() const noexcept
{
    return p_->ready && p_->launchMode == LaunchMode::PrebuiltGraph;
}

uint64_t InferenceStage::deviceBytes() const noexcept
{
    return p_->engine != nullptr ? p_->engine->deviceBytes() : 0U;
}

uint64_t InferenceStage::modelVersion() const noexcept
{
    return p_->modelVersion;
}

const char* InferenceStage::engineVariant() const noexcept
{
    return p_->engine != nullptr ? p_->engine->variantName() : "";
}

void InferenceStage::release() noexcept
{
    Impl& s = *p_;
    for (CUgraphExec exec : s.execs) {
        (void)cuGraphExecDestroy(exec);
    }
    for (CUgraph graph : s.graphs) {
        (void)cuGraphDestroy(graph);
    }
    s.execs.clear();
    s.graphs.clear();
    if (s.engine != nullptr) {
        s.engine->release();
        s.engine.reset();
    }
    s.resultArgs.clear();
    s.plan                = nullptr;
    s.modelVersion        = 0;
    s.engineWritesResults = false;
    s.ready               = false;
}

void InferenceStage::abandon() noexcept
{
    (void)p_->engine.release();
    release();  // an executable graph still in flight is freed by CUDA once it completed
}

}  // namespace cumac_ml::airan
