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

// The TensorRT engine of cumacAiranInference: one engine at a fixed batch of `rows` rows and one execution context per ring
// entry, with the entry's tensor addresses set once. A model file is a serialized engine (.engine, .plan, .trt), or it is
// built at load (an .onnx file or an MLP file) and the built engine is cached next to the model or in the spec's cache
// directory, under a name that holds the model's digest, the rows, the precision, the tensor types and the TensorRT
// version.

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#include <cuda_fp16.h>
#include <NvInfer.h>
#include <NvOnnxParser.h>

#include "airanEngine.h"
#include "airanMlp.h"
#include "airanUtil.h"

namespace cumac_ml::airan {

namespace {

class TrtLogger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override
    {
        if (severity <= Severity::kWARNING) {
            std::fprintf(stderr, "[airan] TensorRT: %s\n", msg);
        }
    }
};

[[nodiscard]] nvinfer1::DataType trtType(ScalarType type) noexcept
{
    return type == ScalarType::F32 ? nvinfer1::DataType::kFLOAT : nvinfer1::DataType::kHALF;
}

[[nodiscard]] std::string lower(std::string s)
{
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

[[nodiscard]] std::string tensorName(const TensorSpec& t, const char* prefix, std::size_t index)
{
    return t.name.empty() ? std::string(prefix) + std::to_string(index) : t.name;
}

[[nodiscard]] char typeLetter(ScalarType type) noexcept
{
    return type == ScalarType::F32 ? 'f' : 'h';
}

/// Publishes a built engine at `path`, best effort: it is written into a temporary file that only this writer created and
/// renamed once complete, so a concurrent writer of the same cache never modifies the published file.
[[nodiscard]] bool writeCacheFile(const std::filesystem::path& path, const std::vector<uint8_t>& plan)
{
    static std::atomic<uint64_t> serial{0};
    std::string                  tmp;
    int                          fd = -1;
    for (int attempt = 0; fd < 0 && attempt < 8; ++attempt) {
        tmp = path.string() + ".tmp" + std::to_string(::getpid()) + "." + std::to_string(serial++);
        fd  = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    }
    if (fd < 0) {
        return false;
    }
    bool        ok   = true;
    std::size_t done = 0;
    while (ok && done < plan.size()) {
        const ssize_t n = ::write(fd, plan.data() + done, plan.size() - done);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        ok = n > 0;
        done += ok ? static_cast<std::size_t>(n) : 0U;
    }
    ok = ::close(fd) == 0 && ok;
    std::error_code ec;
    if (ok) {
        std::filesystem::rename(tmp, path, ec);
    }
    if (!ok || ec) {
        std::filesystem::remove(tmp, ec);
        return false;
    }
    return true;
}

template <typename T>
using TrtPtr = std::unique_ptr<T>;

class TensorRtEngine final : public InferenceEngine {
public:
    TensorRtEngine() = default;
    ~TensorRtEngine() override { release(); }
    TensorRtEngine(const TensorRtEngine&)            = delete;
    TensorRtEngine& operator=(const TensorRtEngine&) = delete;

    [[nodiscard]] Status load(const ModelSpec& spec, uint32_t rows, const std::vector<EngineTensors>& entries,
                              CUstream stream) noexcept override;
    [[nodiscard]] CUresult enqueue(uint32_t entry, CUstream stream) noexcept override
    {
        if (entry >= contexts_.size()) {
            return CUDA_ERROR_INVALID_VALUE;
        }
        return contexts_[entry]->enqueueV3(stream) ? CUDA_SUCCESS : CUDA_ERROR_LAUNCH_FAILED;
    }
    [[nodiscard]] uint64_t deviceBytes() const noexcept override { return deviceBytes_; }
    [[nodiscard]] const std::string& modelSha256() const noexcept override { return sha_; }
    void release() noexcept override
    {
        contexts_.clear();
        engine_.reset();
        runtime_.reset();
        deviceBytes_ = 0;
    }

private:
    [[nodiscard]] Status loadImpl(const ModelSpec& spec, uint32_t rows, const std::vector<EngineTensors>& entries);
    [[nodiscard]] Status buildFromOnnx(const std::vector<uint8_t>& file, const ModelSpec& spec, uint32_t rows,
                                       std::vector<uint8_t>* plan);
    [[nodiscard]] Status buildFromMlp(const std::vector<uint8_t>& file, const ModelSpec& spec, uint32_t rows,
                                      std::vector<uint8_t>* plan);
    [[nodiscard]] Status build(nvinfer1::IBuilder& builder, nvinfer1::INetworkDefinition& network, const ModelSpec& spec,
                               uint32_t rows, std::vector<uint8_t>* plan);
    [[nodiscard]] bool deserialize(const std::vector<uint8_t>& plan);
    [[nodiscard]] Status checkContract(const ModelSpec& spec, uint32_t rows) const;

    TrtLogger                                  logger_;
    TrtPtr<nvinfer1::IRuntime>                 runtime_;
    TrtPtr<nvinfer1::ICudaEngine>              engine_;
    std::vector<TrtPtr<nvinfer1::IExecutionContext>> contexts_;
    std::string                                sha_;
    uint64_t                                   deviceBytes_ = 0;
};

Status TensorRtEngine::load(const ModelSpec& spec, uint32_t rows, const std::vector<EngineTensors>& entries,
                            CUstream /*stream*/) noexcept
{
    try {
        const Status st = loadImpl(spec, rows, entries);
        if (st != Status::OK) {
            release();
        }
        return st;
    } catch (const std::exception& e) {
        AIRAN_LOGE("TensorRT engine: {}", e.what());
        release();
        return Status::INVALID_INPUT;
    }
}

Status TensorRtEngine::loadImpl(const ModelSpec& spec, uint32_t rows, const std::vector<EngineTensors>& entries)
{
    release();
    if (rows == 0 || entries.empty() || spec.inputs.empty() || spec.inputs.size() > MAX_TENSORS || spec.outputs.empty() ||
        spec.outputs.size() > MAX_TENSORS) {
        return Status::INVALID_INPUT;
    }
    std::vector<uint8_t> file;
    if (readFile(spec.modelPath, &file) != Status::OK) {
        return Status::IO_ERROR;
    }
    sha_ = sha256Hex(file.data(), file.size());
    if (!spec.sha256.empty() && lower(spec.sha256) != sha_) {
        AIRAN_LOGE("TensorRT engine: {} has the SHA-256 {}, not the expected {}", spec.modelPath, sha_, spec.sha256);
        return Status::INVALID_INPUT;
    }

    namespace fs = std::filesystem;
    const fs::path    modelPath(spec.modelPath);
    const std::string ext = lower(modelPath.extension().string());
    std::vector<uint8_t> plan;
    if (ext == ".engine" || ext == ".plan" || ext == ".trt") {
        plan = std::move(file);
        if (!deserialize(plan)) {
            AIRAN_LOGE("TensorRT engine: {} cannot be deserialized (another TensorRT version or GPU?)", spec.modelPath);
            return Status::UNSUPPORTED_PROFILE;
        }
    } else {
        const bool mlp = isMlpFile(file.data(), file.size());
        if (!mlp && ext != ".onnx") {
            AIRAN_LOGE("TensorRT engine: {} is neither an ONNX, an MLP nor an engine file", spec.modelPath);
            return Status::INVALID_INPUT;
        }
        std::string ioTag;
        for (const TensorSpec& t : spec.inputs) {
            ioTag.push_back(typeLetter(t.type));
        }
        ioTag.push_back('-');
        for (const TensorSpec& t : spec.outputs) {
            ioTag.push_back(typeLetter(t.type));
        }
        const fs::path cacheDir  = spec.engineCacheDir.empty() ? modelPath.parent_path() : fs::path(spec.engineCacheDir);
        const fs::path cachePath =
            cacheDir / (modelPath.stem().string() + ".airan." + sha_.substr(0, 16) + ".b" + std::to_string(rows) +
                        (spec.fp16 ? ".fp16." : ".fp32.") + ioTag + ".trt" + std::to_string(getInferLibVersion()) +
                        ".engine");
        if (readFile(cachePath.string(), &plan) == Status::OK && deserialize(plan) &&
            checkContract(spec, rows) == Status::OK) {
            AIRAN_LOGI("TensorRT engine: using the cached engine {}", cachePath.string());
        } else {
            plan.clear();
            const Status built = mlp ? buildFromMlp(file, spec, rows, &plan) : buildFromOnnx(file, spec, rows, &plan);
            if (built != Status::OK) {
                return built;
            }
            if (!deserialize(plan)) {
                AIRAN_LOGE("TensorRT engine: the engine built from {} cannot be deserialized", spec.modelPath);
                return Status::UNSUPPORTED_PROFILE;
            }
            if (!writeCacheFile(cachePath, plan)) {
                AIRAN_LOGI("TensorRT engine: could not cache the engine at {}", cachePath.string());
            }
        }
    }

    const Status contract = checkContract(spec, rows);
    if (contract != Status::OK) {
        return contract;
    }
    const int64_t contextBytes = engine_->getDeviceMemorySizeV2();
    for (const EngineTensors& tensors : entries) {
        TrtPtr<nvinfer1::IExecutionContext> ctx(engine_->createExecutionContext());
        if (ctx == nullptr) {
            AIRAN_LOGE("TensorRT engine: creating an execution context failed");
            return Status::CUDA_ERROR;
        }
        for (std::size_t i = 0; i < spec.inputs.size(); ++i) {
            const std::string name = tensorName(spec.inputs[i], "input", i);
            const nvinfer1::Dims shape = engine_->getTensorShape(name.c_str());
            if (shape.d[0] < 0 && !ctx->setInputShape(name.c_str(), nvinfer1::Dims2(rows, spec.inputs[i].width))) {
                AIRAN_LOGE("TensorRT engine: input {} does not accept {} rows", name, rows);
                return Status::UNSUPPORTED_PROFILE;
            }
            if (tensors.inputs[i] == nullptr || !ctx->setInputTensorAddress(name.c_str(), tensors.inputs[i])) {
                return Status::INVALID_INPUT;
            }
        }
        // inferShapes(), not allInputDimensionsSpecified(), sees the shapes that the name-based setInputShape() set.
        if (const int32_t unspecified = ctx->inferShapes(0, nullptr); unspecified != 0) {
            AIRAN_LOGE("TensorRT engine: the shapes of the inputs cannot be resolved for {} rows ({})", rows,
                       unspecified < 0 ? std::string("shape inference failed")
                                       : fmt::format("{} inputs left unspecified", unspecified));
            return Status::INVALID_INPUT;
        }
        for (std::size_t i = 0; i < spec.outputs.size(); ++i) {
            const std::string name = tensorName(spec.outputs[i], "output", i);
            // The arena holds [rows, width] of every output; the engine may only accept -1 rows at build time.
            const nvinfer1::Dims shape = ctx->getTensorShape(name.c_str());
            if (shape.nbDims != 2 || shape.d[0] != static_cast<int64_t>(rows) ||
                shape.d[1] != static_cast<int64_t>(spec.outputs[i].width)) {
                AIRAN_LOGE("TensorRT engine: output {} is not [{}, {}] for inputs of {} rows", name, rows,
                           spec.outputs[i].width, rows);
                return Status::INVALID_INPUT;
            }
            if (tensors.outputs[i] == nullptr || !ctx->setTensorAddress(name.c_str(), tensors.outputs[i])) {
                return Status::INVALID_INPUT;
            }
        }
        contexts_.push_back(std::move(ctx));
    }
    deviceBytes_ = static_cast<uint64_t>(std::max<int64_t>(contextBytes, 0)) * contexts_.size() + plan.size();
    return Status::OK;
}

bool TensorRtEngine::deserialize(const std::vector<uint8_t>& plan)
{
    engine_.reset();
    if (runtime_ == nullptr) {
        runtime_.reset(nvinfer1::createInferRuntime(logger_));
    }
    if (runtime_ == nullptr || plan.empty()) {
        return false;
    }
    engine_.reset(runtime_->deserializeCudaEngine(plan.data(), plan.size()));
    return engine_ != nullptr;
}

Status TensorRtEngine::checkContract(const ModelSpec& spec, uint32_t rows) const
{
    const auto check = [&](const TensorSpec& t, const std::string& name, nvinfer1::TensorIOMode mode) {
        if (engine_->getTensorIOMode(name.c_str()) != mode) {
            AIRAN_LOGE("TensorRT engine: no {} tensor named '{}'", mode == nvinfer1::TensorIOMode::kINPUT ? "input" : "output",
                       name);
            return false;
        }
        if (engine_->getTensorDataType(name.c_str()) != trtType(t.type)) {
            AIRAN_LOGE("TensorRT engine: tensor '{}' is not {}", name, scalarTypeName(t.type));
            return false;
        }
        const nvinfer1::Dims shape = engine_->getTensorShape(name.c_str());
        const bool rowsOk = shape.d[0] == static_cast<int64_t>(rows) || shape.d[0] == -1;
        if (shape.nbDims != 2 || !rowsOk || shape.d[1] != static_cast<int64_t>(t.width)) {
            AIRAN_LOGE("TensorRT engine: tensor '{}' is not [{}, {}]", name, rows, t.width);
            return false;
        }
        return true;
    };
    for (std::size_t i = 0; i < spec.inputs.size(); ++i) {
        if (!check(spec.inputs[i], tensorName(spec.inputs[i], "input", i), nvinfer1::TensorIOMode::kINPUT)) {
            return Status::INVALID_INPUT;
        }
    }
    for (std::size_t i = 0; i < spec.outputs.size(); ++i) {
        if (!check(spec.outputs[i], tensorName(spec.outputs[i], "output", i), nvinfer1::TensorIOMode::kOUTPUT)) {
            return Status::INVALID_INPUT;
        }
    }
    // Every I/O tensor of the engine gets exactly one arena binding: the spec names distinct tensors, as many as the
    // engine has, and each of them was found above with its direction.
    std::vector<std::string> names;
    for (std::size_t i = 0; i < spec.inputs.size(); ++i) {
        names.push_back(tensorName(spec.inputs[i], "input", i));
    }
    for (std::size_t i = 0; i < spec.outputs.size(); ++i) {
        names.push_back(tensorName(spec.outputs[i], "output", i));
    }
    std::sort(names.begin(), names.end());
    if (const auto dup = std::adjacent_find(names.begin(), names.end()); dup != names.end()) {
        AIRAN_LOGE("TensorRT engine: the spec names tensor '{}' twice", *dup);
        return Status::INVALID_INPUT;
    }
    std::size_t engineInputs  = 0;
    std::size_t engineOutputs = 0;
    for (int32_t i = 0; i < engine_->getNbIOTensors(); ++i) {
        const bool input = engine_->getTensorIOMode(engine_->getIOTensorName(i)) == nvinfer1::TensorIOMode::kINPUT;
        ++(input ? engineInputs : engineOutputs);
    }
    if (engineInputs != spec.inputs.size() || engineOutputs != spec.outputs.size()) {
        AIRAN_LOGE("TensorRT engine: the engine has {} inputs and {} outputs, the spec {} and {}", engineInputs,
                   engineOutputs, spec.inputs.size(), spec.outputs.size());
        return Status::INVALID_INPUT;
    }
    return Status::OK;
}

Status TensorRtEngine::build(nvinfer1::IBuilder& builder, nvinfer1::INetworkDefinition& network, const ModelSpec& spec,
                             uint32_t rows, std::vector<uint8_t>* plan)
{
    TrtPtr<nvinfer1::IBuilderConfig> config(builder.createBuilderConfig());
    if (config == nullptr) {
        return Status::CUDA_ERROR;
    }
    nvinfer1::IOptimizationProfile* profile = builder.createOptimizationProfile();
    bool                            dynamic = false;
    for (int32_t i = 0; i < network.getNbInputs(); ++i) {
        nvinfer1::ITensor*   input = network.getInput(i);
        const nvinfer1::Dims dims  = input->getDimensions();
        if (dims.nbDims == 2 && dims.d[0] < 0) {
            const nvinfer1::Dims2 fixed(rows, dims.d[1]);
            dynamic = true;
            if (!profile->setDimensions(input->getName(), nvinfer1::OptProfileSelector::kMIN, fixed) ||
                !profile->setDimensions(input->getName(), nvinfer1::OptProfileSelector::kOPT, fixed) ||
                !profile->setDimensions(input->getName(), nvinfer1::OptProfileSelector::kMAX, fixed)) {
                return Status::INVALID_INPUT;
            }
        }
    }
    if (dynamic && config->addOptimizationProfile(profile) < 0) {
        return Status::INVALID_INPUT;
    }
    if (spec.fp16 && !network.getFlag(nvinfer1::NetworkDefinitionCreationFlag::kSTRONGLY_TYPED)) {
        // BuilderFlag::kFP16 is deprecated in favor of strongly typed networks; the weakly typed (ONNX) network keeps
        // the model's I/O types while TensorRT picks FP16 kernels inside.
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
        config->setFlag(nvinfer1::BuilderFlag::kFP16);
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
    }
    AIRAN_LOGI("TensorRT engine: building {} for {} rows ({})", spec.modelPath, rows, spec.fp16 ? "FP16" : "FP32");
    TrtPtr<nvinfer1::IHostMemory> serialized(builder.buildSerializedNetwork(network, *config));
    if (serialized == nullptr || serialized->size() == 0) {
        AIRAN_LOGE("TensorRT engine: building {} failed", spec.modelPath);
        return Status::UNSUPPORTED_PROFILE;
    }
    const auto* data = static_cast<const uint8_t*>(serialized->data());
    plan->assign(data, data + serialized->size());
    return Status::OK;
}

Status TensorRtEngine::buildFromOnnx(const std::vector<uint8_t>& file, const ModelSpec& spec, uint32_t rows,
                                     std::vector<uint8_t>* plan)
{
    TrtPtr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(logger_));
    if (builder == nullptr) {
        return Status::CUDA_ERROR;
    }
    TrtPtr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(0U));
    if (network == nullptr) {
        return Status::CUDA_ERROR;
    }
    TrtPtr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, logger_));
    if (parser == nullptr) {
        return Status::CUDA_ERROR;
    }
    if (!parser->parse(file.data(), file.size())) {
        for (int32_t i = 0; i < parser->getNbErrors(); ++i) {
            AIRAN_LOGE("ONNX parser: {}", parser->getError(i)->desc());
        }
        return Status::INVALID_INPUT;
    }
    // The ONNX graph defines the tensor types; checkContract() demands that they are the spec's.
    for (std::size_t i = 0; i < spec.inputs.size(); ++i) {
        const std::string name  = tensorName(spec.inputs[i], "input", i);
        bool              found = false;
        for (int32_t k = 0; k < network->getNbInputs(); ++k) {
            found = found || name == network->getInput(k)->getName();
        }
        if (!found) {
            AIRAN_LOGE("ONNX model {} has no input '{}'", spec.modelPath, name);
            return Status::INVALID_INPUT;
        }
    }
    for (std::size_t i = 0; i < spec.outputs.size(); ++i) {
        const std::string name  = tensorName(spec.outputs[i], "output", i);
        bool              found = false;
        for (int32_t k = 0; k < network->getNbOutputs(); ++k) {
            found = found || name == network->getOutput(k)->getName();
        }
        if (!found) {
            AIRAN_LOGE("ONNX model {} has no output '{}'", spec.modelPath, name);
            return Status::INVALID_INPUT;
        }
    }
    return build(*builder, *network, spec, rows, plan);
}

Status TensorRtEngine::buildFromMlp(const std::vector<uint8_t>& file, const ModelSpec& spec, uint32_t rows,
                                    std::vector<uint8_t>* plan)
{
    MlpModel model;
    if (parseMlp(file.data(), file.size(), &model) != Status::OK) {
        return Status::INVALID_INPUT;
    }
    if (spec.inputs.size() != 1 || spec.outputs.size() != 1 || spec.inputs[0].width != model.inputWidth() ||
        spec.outputs[0].width != model.outputWidth()) {
        AIRAN_LOGE("TensorRT engine: the MLP is [{} -> {}], the spec is not one input and one output of these widths",
                   model.inputWidth(), model.outputWidth());
        return Status::INVALID_INPUT;
    }
    TrtPtr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(logger_));
    if (builder == nullptr) {
        return Status::CUDA_ERROR;
    }
    // Strongly typed: the casts below fix the I/O types and the compute precision, so no builder precision flag.
    TrtPtr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(
        1U << static_cast<uint32_t>(nvinfer1::NetworkDefinitionCreationFlag::kSTRONGLY_TYPED)));
    if (network == nullptr) {
        return Status::CUDA_ERROR;
    }
    const nvinfer1::DataType compute = spec.fp16 ? nvinfer1::DataType::kHALF : nvinfer1::DataType::kFLOAT;
    const std::string        inName  = tensorName(spec.inputs[0], "input", 0);
    const std::string        outName = tensorName(spec.outputs[0], "output", 0);
    // A layer builder returns nullptr when it cannot create the layer; a null tensor ends the build below.
    const auto out = [](nvinfer1::ILayer* layer) { return layer != nullptr ? layer->getOutput(0) : nullptr; };
    nvinfer1::ITensor* x = network->addInput(inName.c_str(), trtType(spec.inputs[0].type),
                                             nvinfer1::Dims2(rows, model.inputWidth()));
    if (x != nullptr && trtType(spec.inputs[0].type) != compute) {
        x = out(network->addCast(*x, compute));
    }
    // The constant layers point into `model` and `halfWeights`, which live until the build returns.
    std::vector<std::vector<__half>> halfWeights;
    const auto weights = [&](const std::vector<float>& values) {
        if (!spec.fp16) {
            return nvinfer1::Weights{nvinfer1::DataType::kFLOAT, values.data(), static_cast<int64_t>(values.size())};
        }
        std::vector<__half>& half = halfWeights.emplace_back(values.size());
        for (std::size_t i = 0; i < values.size(); ++i) {
            half[i] = __float2half_rn(values[i]);
        }
        return nvinfer1::Weights{nvinfer1::DataType::kHALF, half.data(), static_cast<int64_t>(half.size())};
    };
    for (const MlpLayer& layer : model.layers) {
        if (x == nullptr) {
            return Status::CUDA_ERROR;
        }
        nvinfer1::ITensor* wt =
            out(network->addConstant(nvinfer1::Dims2(layer.outWidth, layer.inWidth), weights(layer.weights)));
        nvinfer1::ITensor* bt = out(network->addConstant(nvinfer1::Dims2(1, layer.outWidth), weights(layer.bias)));
        if (wt == nullptr || bt == nullptr) {
            return Status::CUDA_ERROR;
        }
        nvinfer1::ITensor* y = out(network->addMatrixMultiply(*x, nvinfer1::MatrixOperation::kNONE, *wt,
                                                              nvinfer1::MatrixOperation::kTRANSPOSE));
        if (y != nullptr) {
            y = out(network->addElementWise(*y, *bt, nvinfer1::ElementWiseOperation::kSUM));
        }
        if (y != nullptr && layer.layerNorm()) {  // in FP32, as the CUDA engine
            if (compute != nvinfer1::DataType::kFLOAT) {
                y = out(network->addCast(*y, nvinfer1::DataType::kFLOAT));
            }
            const nvinfer1::Weights g{nvinfer1::DataType::kFLOAT, layer.gamma.data(),
                                      static_cast<int64_t>(layer.gamma.size())};
            const nvinfer1::Weights be{nvinfer1::DataType::kFLOAT, layer.beta.data(),
                                       static_cast<int64_t>(layer.beta.size())};
            nvinfer1::ITensor* gt = out(network->addConstant(nvinfer1::Dims2(1, layer.outWidth), g));
            nvinfer1::ITensor* et = out(network->addConstant(nvinfer1::Dims2(1, layer.outWidth), be));
            nvinfer1::INormalizationLayer* norm =
                y != nullptr && gt != nullptr && et != nullptr ? network->addNormalization(*y, *gt, *et, 1U << 1U)
                                                               : nullptr;
            if (norm == nullptr) {
                return Status::CUDA_ERROR;
            }
            norm->setEpsilon(MLP_LAYER_NORM_EPS);
            y = norm->getOutput(0);
            if (y != nullptr && compute != nvinfer1::DataType::kFLOAT) {
                y = out(network->addCast(*y, compute));
            }
        }
        if (y != nullptr && layer.activation == Activation::Relu) {
            y = out(network->addActivation(*y, nvinfer1::ActivationType::kRELU));
        } else if (y != nullptr && layer.activation == Activation::Silu) {
            nvinfer1::ITensor* s = out(network->addActivation(*y, nvinfer1::ActivationType::kSIGMOID));
            y = s != nullptr ? out(network->addElementWise(*y, *s, nvinfer1::ElementWiseOperation::kPROD)) : nullptr;
        }
        x = y;
    }
    if (x != nullptr && trtType(spec.outputs[0].type) != compute) {
        x = out(network->addCast(*x, trtType(spec.outputs[0].type)));
    }
    if (x == nullptr) {
        return Status::CUDA_ERROR;
    }
    x->setName(outName.c_str());
    network->markOutput(*x);
    return build(*builder, *network, spec, rows, plan);
}

}  // namespace

std::unique_ptr<InferenceEngine> makeTensorRtEngine()
{
    return std::make_unique<TensorRtEngine>();
}

}  // namespace cumac_ml::airan
