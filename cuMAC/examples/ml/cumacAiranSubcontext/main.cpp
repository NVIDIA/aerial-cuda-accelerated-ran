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

// Unit test for the cuMAC AI-RAN inference subcontext (cumacAiranSubcontext).
//
// This stand-alone test drives cumacAiranSubcontext through the *exact* lifecycle
// the cubb_gpu_test_bench cuMAC test worker uses for its scheduler pipes:
//
//   macInit  -> construct one subcontext ("pipe") per MAC slot from an H5 TV
//   macSetup -> setup() each pipe (bind engine I/O for the active batch)
//   macRun   -> for each slot: record start event, run() on the stream, record end
//   eval     -> per-slot GPU timing from a common start event
//
// It builds a small AI-RAN TV from an infConfig.yaml (same model the trtEngine
// latency benchmark uses), runs the pipes on a single CUDA stream across many
// timing iterations, validates the inference output, and reports per-inference
// latency. Passing here means the subcontext is ready to be plugged into
// cubb_gpu_test_bench for cuPHY + cuMAC trtEngine GPU-sharing tests.
//
// With -b the pipes run model kind "airan_inference" instead: the slot-based
// cumacAiranInference module with its direct CUDA or TensorRT engine, by default
// on a synthetic multilayer perceptron that is checked against a CPU reference.

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>

#include "airanInferenceWorkload.h"
#include "airanMlp.h"
#include "airanPipeTiming.h"
#include "airanTvUtil.h"
#include "airanUtil.h"
#include "cumacAiranSubcontext.h"
#include "infConfig.h"

namespace {

constexpr int EXIT_SKIP = 77;  // CTest SKIP_RETURN_CODE

/// Parses a whole argument as an int of at least `minValue`; trailing text or overflow fails.
bool parseInt(const char* text, int minValue, int* value) {
    if (text == nullptr) {
        return false;
    }
    const char* end    = text + std::strlen(text);
    int         parsed = 0;
    const auto [ptr, ec] = std::from_chars(text, end, parsed);
    if (ec != std::errc{} || ptr == text || ptr != end || parsed < minValue) {
        return false;
    }
    *value = parsed;
    return true;
}

// The synthetic model of the "airan_inference" mode: input and output widths that are not multiples of the engines'
// tiles.
constexpr uint32_t SYNTH_INPUT_WIDTH  = 100;
constexpr uint32_t SYNTH_HIDDEN_WIDTH = 128;
constexpr uint32_t SYNTH_OUTPUT_WIDTH = 20;
constexpr uint64_t SYNTH_SEED         = 2026;

void usage() {
    printf("cuMAC AI-RAN inference subcontext unit test [options]\n");
    printf("  Options:\n");
    printf("  -c  Path to infConfig.yaml (default: ./infConfig.yaml, then next to the binary)\n");
    printf("  -t  Path to write the generated AI-RAN TV (default: ./airan_unit_tv.h5)\n");
    printf("  -g  GPU device index (overrides runtime.gpuId in the config)\n");
    printf("  -s  Number of MAC slots / inference pipes to create (default: 4)\n");
    printf("  -n  Number of timing iterations (default: from config latency.timingIters)\n");
    printf("  -b  Run model kind \"airan_inference\" with this engine: cuda or tensorrt\n");
    printf("  -i  I/O mode of -b: host (default), device or gdr\n");
    printf("  -B  Rows per slot of -b (default: the config's batch size)\n");
    printf("  -m  Model of -b: a multilayer perceptron file, or for tensorrt an ONNX or engine file with the config's\n");
    printf("      tensor names and widths (default: a synthetic multilayer perceptron written next to the TV)\n");
    printf("  -k  Exit with code %d (skip) when this platform cannot run the configuration\n", EXIT_SKIP);
    printf("  -h  Show this help\n");
    printf("Example: './cumacAiranSubcontext -c infConfig.yaml -g 0 -s 4'\n");
    printf("         './cumacAiranSubcontext -b cuda -i host -B 100'\n");
}

// Locate infConfig.yaml: explicit CLI path, then CWD, then next to the binary,
// then the compiled-in source default (mirrors trtEngine/main.cpp).
std::string findConfigPath(const std::string& cliPath) {
    namespace fs = std::filesystem;
    if (!cliPath.empty()) {
        return cliPath;
    }
    if (fs::exists("infConfig.yaml")) {
        return "infConfig.yaml";
    }
    std::error_code ec;
    fs::path exe = fs::read_symlink("/proc/self/exe", ec);
    if (!ec) {
        fs::path candidate = exe.parent_path() / "infConfig.yaml";
        if (fs::exists(candidate)) {
            return candidate.string();
        }
    }
#ifdef CUMAC_ML_DIR
    {
        fs::path candidate = fs::path(CUMAC_ML_DIR) / "infConfig.yaml";
        if (fs::exists(candidate)) {
            return candidate.lexically_normal().string();
        }
    }
#endif
    return "";
}

struct InferenceOptions {
    std::string backend;  // empty: the generic trtEngine workload
    std::string ioMode;
    std::string modelPath;
    int         rows = -1;
};

// The TV of the "airan_inference" mode. Loads (or writes) the multilayer perceptron into `mlp` when the model is one.
cumac_ml::airanTvParams makeInferenceTv(const InferenceOptions& opts, const cumac_ml::airanTvParams& base,
                                        const std::string& tvPath, cumac_ml::airan::MlpModel* mlp, bool* isMlp) {
    namespace airan = cumac_ml::airan;
    cumac_ml::airanTvParams p = base;
    p.modelKind        = cumac_ml::AIRAN_INFERENCE_MODEL_KIND;
    p.inferenceBackend = opts.backend;
    p.ptToOnnxScript.clear();
    if (opts.rows > 0) {
        p.batchSize = opts.rows;
    }
    p.maxBatchSize = p.batchSize;
    p.obs.clear();

    *isMlp = false;
    if (opts.modelPath.empty()) {
        // The layout of the trtEngine benchmark's generated models: Linear, SiLU, Linear, LayerNorm, SiLU, Linear. Small
        // enough for the CUDA engine's fused kernel on every supported GPU.
        *mlp = airan::makeSyntheticMlp(SYNTH_INPUT_WIDTH, {SYNTH_HIDDEN_WIDTH, SYNTH_HIDDEN_WIDTH, SYNTH_OUTPUT_WIDTH},
                                       airan::Activation::Silu, SYNTH_SEED, 0b010U);
        const std::filesystem::path tv(tvPath);
        const std::filesystem::path model = tv.parent_path() / (tv.stem().string() + "_mlp.bin");
        if (airan::writeMlpFile(model.string(), *mlp) != airan::Status::OK) {
            throw std::runtime_error("cannot write the synthetic model " + model.string());
        }
        p.modelPath = model.string();
        *isMlp      = true;
    } else {
        p.modelPath = opts.modelPath;
        // The signature (magic, version and layer count) decides; any other model is read by its engine alone.
        std::array<uint8_t, 16> head{};
        std::ifstream           in(p.modelPath, std::ios::binary);
        if (!in) {
            throw std::runtime_error("cannot read the model " + p.modelPath);
        }
        in.read(reinterpret_cast<char*>(head.data()), static_cast<std::streamsize>(head.size()));
        if (airan::isMlpFile(head.data(), static_cast<std::size_t>(in.gcount()))) {
            std::vector<uint8_t> file;
            if (airan::readFile(p.modelPath, &file) != airan::Status::OK ||
                airan::parseMlp(file.data(), file.size(), mlp) != airan::Status::OK) {
                throw std::runtime_error(p.modelPath + " is not a valid multilayer perceptron file");
            }
            *isMlp = true;
        }
    }
    if (*isMlp) {
        p.obsDim    = static_cast<int32_t>(mlp->inputWidth());
        p.actionDim = static_cast<int32_t>(mlp->outputWidth());
    }
    return p;
}

// Checks the output of an "airan_inference" pipe: finite values, the engine's per-row results, and when the model is a
// multilayer perceptron the CPU reference. Returns true when everything matches.
bool checkInference(const cumac_ml::cumacAiranSubcontext& pipe, const cumac_ml::airan::MlpModel* mlp, size_t index) {
    namespace airan = cumac_ml::airan;
    const auto& workload = dynamic_cast<const cumac_ml::airanInferenceWorkload&>(pipe.workload());
    const int   rows     = pipe.batchSize();
    const int   width    = pipe.actionDim();
    const float* out     = pipe.getOutputHost();
    if (workload.collectedSlots() == 0) {
        fprintf(stderr, "ERROR: pipe %zu: no slot result was collected\n", index);
        return false;
    }
    std::vector<float> ref;
    if (mlp != nullptr) {
        ref = airan::mlpForward(*mlp, pipe.getInputHost(), static_cast<uint32_t>(rows), true);
    }
    int    failures = 0;
    double maxErr   = 0.0;
    for (int r = 0; r < rows; ++r) {
        const float* row  = out + static_cast<std::ptrdiff_t>(r) * width;
        int          best = 0;
        bool         rowOk = workload.rowStatus()[static_cast<size_t>(r)] == static_cast<uint16_t>(airan::RowStatus::Ok);
        for (int k = 0; k < width; ++k) {
            rowOk = rowOk && std::isfinite(row[k]);
            best  = row[k] > row[best] ? k : best;
        }
        rowOk = rowOk && workload.rowArgmax()[static_cast<size_t>(r)] == best;
        for (int k = 0; mlp != nullptr && k < width; ++k) {
            const double want = static_cast<double>(ref[static_cast<size_t>(r) * static_cast<size_t>(width) +
                                                        static_cast<size_t>(k)]);
            const double err  = std::fabs(static_cast<double>(row[k]) - want);
            maxErr = std::max(maxErr, err);
            rowOk  = rowOk && err <= 0.05 + 0.02 * std::fabs(want);
        }
        if (!rowOk && failures++ < 5) {
            fprintf(stderr, "ERROR: pipe %zu row %d: status %u, argmax %d (output argmax %d)\n", index, r,
                    static_cast<unsigned>(workload.rowStatus()[static_cast<size_t>(r)]),
                    static_cast<int>(workload.rowArgmax()[static_cast<size_t>(r)]), best);
        }
    }
    const airan::SessionStats stats = workload.sessionStats();
    std::cout << "  Pipe " << index << " slots: " << stats.accepted << " accepted, " << stats.ready << " collected, "
              << stats.failed << " failed" << std::endl;
    if (mlp != nullptr) {
        std::cout << "  Pipe " << index << " CPU reference: max abs error " << std::setprecision(5) << maxErr
                  << " over " << rows << " x " << width << " outputs" << std::endl;
    }
    if (failures > 0) {
        fprintf(stderr, "ERROR: pipe %zu: %d of %d rows do not match\n", index, failures, rows);
    }
    return failures == 0 && stats.failed == 0;
}

}  // namespace


int main(int argc, char* argv[]) {
    bool skipUnsupported = false;
try {
    using namespace cumac_ml::airanTest;

    std::string cliConfigPath;
    std::string tvPath = "airan_unit_tv.h5";
    int gpuOverride    = -1;
    int nSlots         = 4;
    int timingOverride = -1;
    InferenceOptions inference;

    int iArg = 1;
    while (iArg < argc) {
        if ('-' == argv[iArg][0]) {
            switch (argv[iArg][1]) {
                case 'c':
                    if (++iArg >= argc) { fprintf(stderr, "ERROR: No config path given.\n"); return 1; }
                    cliConfigPath.assign(argv[iArg++]);
                    break;
                case 't':
                    if (++iArg >= argc) { fprintf(stderr, "ERROR: No TV path given.\n"); return 1; }
                    tvPath.assign(argv[iArg++]);
                    break;
                case 'g':
                    if (++iArg >= argc || !parseInt(argv[iArg], 0, &gpuOverride)) {
                        fprintf(stderr, "ERROR: Invalid GPU index.\n"); return 1;
                    }
                    iArg++;
                    break;
                case 's':
                    if (++iArg >= argc || !parseInt(argv[iArg], 1, &nSlots)) {
                        fprintf(stderr, "ERROR: Invalid number of slots.\n"); return 1;
                    }
                    iArg++;
                    break;
                case 'n':
                    if (++iArg >= argc || !parseInt(argv[iArg], 0, &timingOverride)) {
                        fprintf(stderr, "ERROR: Invalid number of iterations.\n"); return 1;
                    }
                    iArg++;
                    break;
                case 'b':
                    if (++iArg >= argc) { fprintf(stderr, "ERROR: No engine given.\n"); return 1; }
                    inference.backend.assign(argv[iArg++]);
                    if (inference.backend != "cuda" && inference.backend != "tensorrt") {
                        fprintf(stderr, "ERROR: Unknown engine %s (cuda or tensorrt).\n", inference.backend.c_str());
                        return 1;
                    }
                    break;
                case 'i':
                    if (++iArg >= argc) { fprintf(stderr, "ERROR: No I/O mode given.\n"); return 1; }
                    inference.ioMode.assign(argv[iArg++]);
                    break;
                case 'B':
                    if (++iArg >= argc || !parseInt(argv[iArg], 1, &inference.rows)) {
                        fprintf(stderr, "ERROR: Invalid number of rows.\n"); return 1;
                    }
                    iArg++;
                    break;
                case 'm':
                    if (++iArg >= argc) { fprintf(stderr, "ERROR: No model path given.\n"); return 1; }
                    inference.modelPath.assign(argv[iArg++]);
                    break;
                case 'k':
                    skipUnsupported = true;
                    iArg++;
                    break;
                case 'h':
                    usage();
                    return 0;
                default:
                    fprintf(stderr, "ERROR: Unknown option: %s\n", argv[iArg]);
                    usage();
                    return 1;
            }
        } else {
            fprintf(stderr, "ERROR: Invalid command line argument: %s\n", argv[iArg]);
            return 1;
        }
    }
    const bool inferenceMode = !inference.backend.empty();
    if (!inferenceMode && (!inference.ioMode.empty() || inference.rows > 0 || !inference.modelPath.empty())) {
        fprintf(stderr, "ERROR: -i, -B and -m need -b.\n");
        return 1;
    }

    const std::string configPath = findConfigPath(cliConfigPath);
    if (configPath.empty()) {
        fprintf(stderr, "ERROR: Could not find infConfig.yaml. Pass one with -c <path>.\n");
        usage();
        return 1;
    }

    std::cout << "=========================================================" << std::endl;
    std::cout << "cuMAC AI-RAN inference subcontext unit test" << std::endl;
    std::cout << "=========================================================" << std::endl;
    std::cout << "Config file: " << configPath << std::endl;

    cumac_ml::infConfig cfg = cumac_ml::loadInfConfig(configPath);
    if (gpuOverride >= 0) {
        cfg.gpuId = gpuOverride;
    }
    const int warmupIters = cfg.warmupIters;
    const int timingIters = (timingOverride >= 0) ? timingOverride : cfg.timingIters;
    if (timingIters < 1) {  // measurePipes() and printTiming() need at least one timed iteration
        fprintf(stderr, "ERROR: the number of timing iterations must be at least 1 (-n).\n");
        return 1;
    }

    int      nGPUs    = 0;
    CUresult countErr = cuInit(0);
    if (countErr == CUDA_SUCCESS) {
        countErr = cuDeviceGetCount(&nGPUs);
    }
    if (countErr == CUDA_ERROR_NO_DEVICE || (countErr == CUDA_SUCCESS && nGPUs <= 0)) {
        fprintf(stderr, "ERROR: No CUDA devices available.\n");
        return skipUnsupported ? EXIT_SKIP : 1;
    }
    if (countErr != CUDA_SUCCESS) {  // a broken CUDA setup is a failure, also with -k
        fprintf(stderr, "ERROR: CUDA initialization failed: %s\n", cumac_ml::airan::cuResultName(countErr));
        return 1;
    }
    if (cfg.gpuId < 0 || cfg.gpuId >= nGPUs) {
        fprintf(stderr, "ERROR: Invalid GPU index %d (have %d GPUs).\n", cfg.gpuId, nGPUs);
        return 1;
    }
    if (cumac_ml::airan::makeDeviceCurrent(cfg.gpuId) != cumac_ml::airan::Status::OK) {
        fprintf(stderr, "ERROR: cannot make GPU %d current.\n", cfg.gpuId);
        return 1;
    }

    CUdevice device{};
    char     deviceName[256] = {};
    int      smCount         = 0;
    if (cuDeviceGet(&device, cfg.gpuId) != CUDA_SUCCESS ||
        cuDeviceGetName(deviceName, sizeof(deviceName), device) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(&smCount, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device) != CUDA_SUCCESS) {
        fprintf(stderr, "ERROR: cannot read the properties of GPU %d.\n", cfg.gpuId);
        return 1;
    }
    std::cout << "GPU device:  " << cfg.gpuId << " (" << deviceName << ", " << smCount << " SMs)" << std::endl;

    // -------------------------------------------------------------------------
    // Author an AI-RAN TV from the resolved inference config, exactly as a test
    // bench would when it needs a self-contained inference workload description.
    cumac_ml::airanTvParams tvParams = cumac_ml::airanTvParamsFromInfConfig(configPath);
    cumac_ml::airan::MlpModel mlp;
    bool                      isMlp = false;
    if (inferenceMode) {
        tvParams = makeInferenceTv(inference, tvParams, tvPath, &mlp, &isMlp);
    }
    cumac_ml::createAiranTv(tvPath, tvParams);
    std::cout << "AI-RAN TV:   " << tvPath << std::endl;
    std::cout << "Model:       " << tvParams.modelPath << std::endl;
    std::cout << "Shapes:      input '" << tvParams.inputName << "' [" << tvParams.batchSize << ", "
              << tvParams.obsDim << "]  ->  output '" << tvParams.outputName << "' ["
              << tvParams.batchSize << ", " << tvParams.actionDim << "]" << std::endl;
    if (inferenceMode) {
        std::cout << "Model kind:  " << tvParams.modelKind << " (engine " << tvParams.inferenceBackend << ", I/O "
                  << (inference.ioMode.empty() ? "host" : inference.ioMode) << ")" << std::endl;
    }
    std::cout << "Slots/pipes: " << nSlots << "   warmup=" << warmupIters
              << "   timed=" << timingIters << std::endl;
    std::cout << "---------------------------------------------------------" << std::endl;

    // Blocking: the pipes' work on it stays ordered with any work on the legacy default stream.
    CUstream stream = nullptr;
    if (cuStreamCreate(&stream, CU_STREAM_DEFAULT) != CUDA_SUCCESS) {
        fprintf(stderr, "ERROR: cuStreamCreate failed.\n");
        return 1;
    }

    // -------------------------------------------------------------------------
    // macInit analogue: create one subcontext ("pipe") per MAC slot from the TV.
    auto buildStart = std::chrono::steady_clock::now();
    PipeList pipes;
    pipes.reserve(nSlots);
    for (int s = 0; s < nSlots; ++s) {
        pipes.emplace_back(std::make_unique<cumac_ml::cumacAiranSubcontext>(
            tvPath, /*GPU=*/1, static_cast<uint8_t>(tvParams.precision), stream, inference.ioMode));
    }
    if (cuStreamSynchronize(stream) != CUDA_SUCCESS) {
        throw std::runtime_error("cuStreamSynchronize after pipe construction failed");
    }
    double buildMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - buildStart).count();
    pipes.front()->debugLog();
    std::cout << nSlots << " inference pipe(s) ready in " << std::fixed << std::setprecision(1)
              << buildMs << " ms" << std::endl;

    // -------------------------------------------------------------------------
    // macSetup analogue: bind each pipe's engine I/O tensors.
    for (auto& pipe : pipes) {
        pipe->setup(tvPath, stream);
    }
    if (cuStreamSynchronize(stream) != CUDA_SUCCESS) {
        throw std::runtime_error("cuStreamSynchronize after setup failed");
    }

    // Warmup (also triggers CUDA Graph capture on the first run when enabled), then bulk and per-call timing.
    const Timing timing = measurePipes(pipes, stream, warmupIters, timingIters);

    // -------------------------------------------------------------------------
    // Validate the inference output of every pipe: copy it back and check that the logits are finite (and, with -b, the
    // engine's per-row results and the CPU reference); then report the argmax of the first pipe's first sample.
    bool outputOk = true;
    for (size_t p = 0; p < pipes.size(); ++p) {
        pipes[p]->copyOutputToHost(stream);
        if (cuStreamSynchronize(stream) != CUDA_SUCCESS) {
            throw std::runtime_error("cuStreamSynchronize before the output check failed");
        }
        const float* pipeOut  = pipes[p]->getOutputHost();
        const int    outElems = pipes[p]->outputElems();
        bool         pipeOk   = outElems > 0;
        for (int j = 0; pipeOk && j < outElems; ++j) {
            if (!std::isfinite(pipeOut[j])) {
                pipeOk = false;
                fprintf(stderr, "ERROR: pipe %zu: non-finite logit at index %d\n", p, j);
            }
        }
        if (inferenceMode) {
            pipeOk = checkInference(*pipes[p], isMlp ? &mlp : nullptr, p) && pipeOk;
        }
        outputOk = outputOk && pipeOk;
    }
    const float* out      = pipes.front()->getOutputHost();
    int          argMax   = 0;
    float        maxLogit = pipes.front()->outputElems() > 0 ? out[0] : 0.0f;
    for (int j = 1; j < pipes.front()->actionDim(); ++j) {
        if (out[j] > maxLogit) {
            maxLogit = out[j];
            argMax   = j;
        }
    }

    std::cout << "---------------------------------------------------------" << std::endl;
    printTiming(timing, *pipes.front(), nSlots);
    std::cout << "  Sanity: sample 0 argmax = " << argMax << " (logit " << std::setprecision(4)
              << maxLogit << ")" << std::endl;
    std::cout << "=========================================================" << std::endl;

    pipes.clear();
    (void)cuStreamDestroy(stream);

    if (!outputOk) {
        std::cout << "\033[1;31mFAILED!\033[0m" << std::endl;
        return 1;
    }

    std::cout << "\033[1;32mPASSED!\033[0m" << std::endl;
    return 0;
} catch (const cumac_ml::airanUnsupportedError& e) {
    std::cerr << (skipUnsupported ? "SKIPPED: " : "ERROR: ") << e.what() << std::endl;
    return skipUnsupported ? EXIT_SKIP : 1;
} catch (const std::exception& e) {
    std::cerr << "ERROR: " << e.what() << std::endl;
    return 1;
}
}
