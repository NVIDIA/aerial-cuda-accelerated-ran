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

// GPU time of one slot of an InferenceSession on each engine: TensorRT, the CUDA engine's per-layer kernels and its
// fused kernel, for synthetic models and row counts. Each slot runs in IoMode::Device (no copy kernels). A slot is timed
// with CUDA events around its launch while cuStreamWaitValue32 holds the stream, so the time is the GPU's work only, not
// the host's enqueue. "back-to-back" is the time per slot of four slots launched together. Not a CTest: run it by hand on
// an otherwise idle GPU.
//
//   bench_cumacAiranInference [-g gpu] [-n iterations] [-r rows,rows,...] [-c engine cache directory]

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

#include <cuda.h>

#include "airanMlp.h"
#include "airanSession.h"
#include "airanUtil.h"

namespace {

namespace airan = cumac_ml::airan;

constexpr uint32_t RING_DEPTH = 4;
constexpr int      WARMUP     = 50;

struct BenchModel {
    const char*           name;
    uint32_t              inputWidth;
    std::vector<uint32_t> widths;
    airan::Activation     activation;
    uint32_t              layerNormMask;
};

struct Variant {
    const char*           name;
    airan::Backend        backend;
    airan::CudaKernelPath path;
};

struct Result {
    bool   ran        = false;
    double medianUs   = 0.0;
    double p99Us      = 0.0;
    double backToBack = 0.0;
};

void check(bool ok, const char* what)
{
    if (!ok) {
        std::fprintf(stderr, "ERROR: %s\n", what);
        std::exit(1);
    }
}

void checkCu(CUresult result, const char* what)
{
    if (result != CUDA_SUCCESS) {
        std::fprintf(stderr, "ERROR: %s: %s\n", what, airan::cuResultName(result));
        std::exit(1);
    }
}

/// Holds a stream until the host releases it: a pinned word the GPU waits on.
class Gate {
public:
    Gate()
    {
        void* word = nullptr;
        checkCu(cuMemHostAlloc(&word, sizeof(uint32_t), CU_MEMHOSTALLOC_DEVICEMAP), "cuMemHostAlloc");
        word_  = static_cast<uint32_t*>(word);
        *word_ = 0;
        checkCu(cuMemHostGetDevicePointer(&device_, word_, 0), "cuMemHostGetDevicePointer");
    }
    ~Gate() { (void)cuMemFreeHost(word_); }
    Gate(const Gate&)            = delete;
    Gate& operator=(const Gate&) = delete;

    void close(CUstream stream)
    {
        ++target_;
        check(cuStreamWaitValue32(stream, device_, target_, CU_STREAM_WAIT_VALUE_GEQ) == CUDA_SUCCESS,
              "cuStreamWaitValue32");
    }
    void open()
    {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        *reinterpret_cast<volatile uint32_t*>(word_) = target_;
    }

private:
    uint32_t*   word_   = nullptr;
    CUdeviceptr device_ = 0;
    uint32_t    target_ = 0;
};

double percentile(std::vector<double> v, double p)
{
    std::sort(v.begin(), v.end());
    const auto i = static_cast<std::size_t>(p / 100.0 * static_cast<double>(v.size() - 1U));
    return v[i];
}

/// Leases a slot of `rows` active rows and writes `input`; returns its lease.
airan::Lease prepareSlot(airan::InferenceSession& session, uint64_t slotId, uint32_t rows,
                         const std::vector<float>& input)
{
    airan::HostSlotView view;
    check(session.acquire(slotId, &view) == airan::Status::OK, "acquire");
    view.header->numRows        = rows;
    view.header->deadlineMonoNs = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        view.rows[r] = airan::RowRecord{r, 0U, 0U, airan::ROW_FLAG_ACTIVE};
    }
    view.tensors[0].extent[0] = rows;
    check(session.writeInput(view.lease, view.inputs[0], input.data(), input.size() * sizeof(float)) ==
              airan::Status::OK,
          "writeInput");
    check(session.setup(view.lease) == airan::Status::OK, "setup");
    return view.lease;
}

void finish(airan::InferenceSession& session, const airan::Ticket& ticket)
{
    airan::HostResultView result;
    airan::CollectResult  c{};
    do {
        c = session.collect(ticket, &result);
    } while (c.kind == airan::CollectKind::NOT_READY);
    check(c.kind == airan::CollectKind::READY, "collect");
    check(session.release(ticket) == airan::Status::OK, "release");
}

/// Timing events of the benchmark, destroyed on every exit.
class TimingEvents {
public:
    TimingEvents()
    {
        checkCu(cuEventCreate(&start, CU_EVENT_DEFAULT), "cuEventCreate");
        checkCu(cuEventCreate(&end, CU_EVENT_DEFAULT), "cuEventCreate");
    }
    ~TimingEvents()
    {
        (void)cuEventDestroy(start);
        (void)cuEventDestroy(end);
    }
    TimingEvents(const TimingEvents&)            = delete;
    TimingEvents& operator=(const TimingEvents&) = delete;

    /// Waits for `end` and returns the time from `start` to it in microseconds.
    double elapsedUs() const
    {
        checkCu(cuEventSynchronize(end), "cuEventSynchronize");
        float ms = 0.0F;
        checkCu(cuEventElapsedTime(&ms, start, end), "cuEventElapsedTime");
        return static_cast<double>(ms) * 1000.0;
    }

    CUevent start = nullptr;
    CUevent end   = nullptr;
};

Result measure(const std::string& modelPath, const BenchModel& model, const Variant& variant, uint32_t rows, int gpu,
               int iterations, const std::string& cacheDir, CUstream stream, Gate& gate)
{
    airan::SessionConfig config;
    config.cudaDeviceOrdinal = gpu;
    config.rowCapacity       = rows;
    config.ringDepth         = RING_DEPTH;
    config.ioMode            = airan::IoMode::Device;
    config.streamMode        = airan::StreamMode::CallerOwned;
    config.callerStream      = stream;
    airan::ModelSpec spec;
    spec.backend        = variant.backend;
    spec.modelPath      = modelPath;
    spec.inputs         = {airan::TensorSpec{"x", airan::ScalarType::F32, model.inputWidth}};
    spec.outputs        = {airan::TensorSpec{"y", airan::ScalarType::F32, model.widths.back()}};
    spec.fp16           = true;
    spec.engineCacheDir = cacheDir;
    spec.cudaPath       = variant.path;

    Result                  result;
    airan::InferenceSession session;
    const airan::Status     st = session.initialize(config, spec);
    if (st == airan::Status::UNSUPPORTED_PROFILE) {
        return result;  // for example the fused kernel for a model whose weights exceed a block's shared memory
    }
    check(st == airan::Status::OK, "session initialize");

    std::mt19937                    rng(rows);
    std::normal_distribution<float> dist(0.0F, 1.0F);
    std::vector<float>              input(static_cast<std::size_t>(rows) * model.inputWidth);
    for (float& v : input) {
        v = dist(rng);
    }
    const TimingEvents events;
    uint64_t           slotId    = 0;
    const auto         timedSlot = [&]() {
        const airan::Lease lease = prepareSlot(session, slotId++, rows, input);
        gate.close(stream);
        checkCu(cuEventRecord(events.start, stream), "cuEventRecord");
        const airan::SubmitResult submitted = session.run(lease);
        check(submitted.kind == airan::SubmitKind::Accepted, "run");
        checkCu(cuEventRecord(events.end, stream), "cuEventRecord");
        gate.open();
        const double us = events.elapsedUs();
        finish(session, submitted.ticket);
        return us;
    };
    for (int i = 0; i < WARMUP; ++i) {
        (void)timedSlot();
    }
    std::vector<double> perSlot;
    perSlot.reserve(static_cast<std::size_t>(iterations));
    for (int i = 0; i < iterations; ++i) {
        perSlot.push_back(timedSlot());
    }
    double total = 0.0;
    int    groups = std::max(1, iterations / static_cast<int>(RING_DEPTH));
    for (int i = 0; i < groups; ++i) {
        std::vector<airan::Lease> leases;
        for (uint32_t k = 0; k < RING_DEPTH; ++k) {
            leases.push_back(prepareSlot(session, slotId++, rows, input));
        }
        gate.close(stream);
        checkCu(cuEventRecord(events.start, stream), "cuEventRecord");
        std::vector<airan::Ticket> tickets;
        for (const airan::Lease& lease : leases) {
            const airan::SubmitResult submitted = session.run(lease);
            check(submitted.kind == airan::SubmitKind::Accepted, "run");
            tickets.push_back(submitted.ticket);
        }
        checkCu(cuEventRecord(events.end, stream), "cuEventRecord");
        gate.open();
        total += events.elapsedUs() / RING_DEPTH;
        for (const airan::Ticket& ticket : tickets) {
            finish(session, ticket);
        }
    }
    check(session.close() == airan::Status::OK, "session close");
    result.ran        = true;
    result.medianUs   = percentile(perSlot, 50.0);
    result.p99Us      = percentile(perSlot, 99.0);
    result.backToBack = total / groups;
    return result;
}

/// The whole of `text` as a number in [lo, hi]; exits on anything else.
template <typename T>
T parseNumber(const std::string& text, T lo, T hi, const char* what)
{
    T          value      = 0;
    const auto [end, err] = std::from_chars(text.data(), text.data() + text.size(), value);
    check(!text.empty() && err == std::errc{} && end == text.data() + text.size() && value >= lo && value <= hi, what);
    return value;
}

std::vector<uint32_t> parseRows(const std::string& text)
{
    std::vector<uint32_t> rows;
    std::stringstream     in(text);
    std::string           item;
    while (std::getline(in, item, ',')) {
        rows.push_back(parseNumber<uint32_t>(item, 1U, airan::MAX_ROWS, "invalid row count"));
    }
    check(!rows.empty(), "empty row list");
    return rows;
}

}  // namespace

int main(int argc, char** argv)
{
    int                   gpu        = 0;
    int                   iterations = 1000;
    std::vector<uint32_t> rowCounts  = {16, 24, 100};
    std::string           cacheDir   = (std::filesystem::temp_directory_path() / "airan_bench_cache").string();
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string option = argv[i];
        if (option == "-g") {
            gpu = parseNumber<int>(argv[i + 1], 0, 1023, "invalid GPU ordinal");
        } else if (option == "-n") {
            iterations = parseNumber<int>(argv[i + 1], 1, 10'000'000, "invalid iteration count");
        } else if (option == "-r") {
            rowCounts = parseRows(argv[i + 1]);
        } else if (option == "-c") {
            cacheDir = argv[i + 1];
        } else {
            std::fprintf(stderr, "usage: %s [-g gpu] [-n iterations] [-r rows,rows,...] [-c cache dir]\n", argv[0]);
            return 2;
        }
    }
    std::filesystem::create_directories(cacheDir);
    checkCu(cuInit(0), "cuInit");
    check(airan::makeDeviceCurrent(gpu) == airan::Status::OK, "selecting the GPU");
    CUdevice device{};
    checkCu(cuDeviceGet(&device, gpu), "cuDeviceGet");
    char name[256] = {};
    int  major     = 0;
    int  minor     = 0;
    int  sms       = 0;
    checkCu(cuDeviceGetName(name, sizeof(name), device), "cuDeviceGetName");
    checkCu(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device), "cuDeviceGetAttribute");
    checkCu(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device), "cuDeviceGetAttribute");
    checkCu(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device), "cuDeviceGetAttribute");
    std::printf("GPU %d: %s, compute capability %d.%d, %d SMs; %d timed slots per case\n", gpu, name, major, minor, sms,
                iterations);

    const std::vector<BenchModel> models = {
        {"small: 64-128-128(LN)-32, SiLU", 64, {128, 128, 32}, airan::Activation::Silu, 0b010U},
        {"medium: 100-256-256(LN)-20, SiLU", 100, {256, 256, 20}, airan::Activation::Silu, 0b010U},
        {"large: 512-4x512(LN)-32, ReLU", 512, {512, 512, 512, 512, 32}, airan::Activation::Relu, 0b1000U},
    };
    const std::vector<Variant> variants = {
        {"tensorrt", airan::Backend::TensorRt, airan::CudaKernelPath::Auto},
        {"cuda per-layer", airan::Backend::CudaKernel, airan::CudaKernelPath::PerLayer},
        {"cuda fused", airan::Backend::CudaKernel, airan::CudaKernelPath::Fused},
    };
    CUstream stream = nullptr;
    checkCu(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate");
    Gate gate;

    std::printf("\n%-34s %5s  %-15s %12s %12s %14s\n", "model", "rows", "engine", "median (us)", "p99 (us)",
                "back-to-back");
    for (std::size_t m = 0; m < models.size(); ++m) {
        const BenchModel&           model = models[m];
        const std::filesystem::path file  = std::filesystem::path(cacheDir) / ("bench_model_" + std::to_string(m) + ".mlp");
        check(airan::writeMlpFile(file.string(),
                                  airan::makeSyntheticMlp(model.inputWidth, model.widths, model.activation,
                                                          static_cast<uint64_t>(m) + 1U, model.layerNormMask)) ==
                  airan::Status::OK,
              "writeMlpFile");
        for (const uint32_t rows : rowCounts) {
            for (const Variant& variant : variants) {
                const Result r = measure(file.string(), model, variant, rows, gpu, iterations, cacheDir, stream, gate);
                if (!r.ran) {
                    std::printf("%-34s %5u  %-15s %12s %12s %14s\n", model.name, rows, variant.name, "-", "-",
                                "(unsupported profile)");
                    continue;
                }
                std::printf("%-34s %5u  %-15s %12.2f %12.2f %11.2f us\n", model.name, rows, variant.name, r.medianUs,
                            r.p99Us, r.backToBack);
                std::fflush(stdout);
            }
        }
    }
    (void)cuStreamDestroy(stream);
    return 0;
}
