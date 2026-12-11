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

#ifndef CUMAC_ML_AIRAN_PIPE_TIMING_H_
#define CUMAC_ML_AIRAN_PIPE_TIMING_H_

// GPU timing of cumacAiranSubcontext pipes for the subcontext test drivers: the same per-slot timing the test bench
// records around each cuMAC pipe run.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda.h>

#include "cumacAiranSubcontext.h"

namespace cumac_ml::airanTest {

using PipeList = std::vector<std::unique_ptr<cumacAiranSubcontext>>;

/** Linear-interpolated percentile of an already-sorted vector. */
inline double percentile(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) {
        return 0.0;
    }
    const double idx  = (p / 100.0) * static_cast<double>(sorted.size() - 1);
    const size_t lo   = static_cast<size_t>(std::floor(idx));
    const size_t hi   = static_cast<size_t>(std::ceil(idx));
    const double frac = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

struct Timing {
    double              bulkAvgUs = 0.0;  // average GPU time per inference over the whole loop
    double              meanUs    = 0.0;  // mean of the per-call GPU times
    std::vector<double> perCallUs;        // per-call GPU time, sorted
};

/** A failed CUDA event call makes the timing meaningless (the elapsed time would stay 0), so it ends the run. */
inline void checkTiming(CUresult result, const char* what) {
    if (result != CUDA_SUCCESS) {
        const char* name = nullptr;
        if (cuGetErrorName(result, &name) != CUDA_SUCCESS || name == nullptr) {
            name = "unrecognized CUDA error";
        }
        throw std::runtime_error(std::string("CUDA timing error (") + what + "): " + name);
    }
}

/** The two events of the timing, destroyed on every exit of measurePipes(). */
struct TimingEvents {
    CUevent start = nullptr;
    CUevent end   = nullptr;
    TimingEvents() = default;
    TimingEvents(const TimingEvents&) = delete;
    TimingEvents& operator=(const TimingEvents&) = delete;
    ~TimingEvents() {
        if (start != nullptr) {
            (void)cuEventDestroy(start);
        }
        if (end != nullptr) {
            (void)cuEventDestroy(end);
        }
    }
};

/**
 * Warmup (also triggers CUDA Graph capture on the first run when enabled), then (1) the bulk measurement (average GPU time
 * per inference over the whole loop, one run per pipe per iteration, no per-call sync) and (2) the per-call measurement
 * (GPU time of each individual run, one event pair + sync per call, to expose the latency distribution).
 */
inline Timing measurePipes(PipeList& pipes, CUstream stream, int warmupIters, int timingIters) {
    for (int i = 0; i < warmupIters; ++i) {
        for (auto& pipe : pipes) {
            pipe->run(stream);
        }
    }
    checkTiming(cuStreamSynchronize(stream), "cuStreamSynchronize after the warmup");

    TimingEvents ev;
    checkTiming(cuEventCreate(&ev.start, CU_EVENT_DEFAULT), "cuEventCreate");
    checkTiming(cuEventCreate(&ev.end, CU_EVENT_DEFAULT), "cuEventCreate");

    Timing t;
    checkTiming(cuEventRecord(ev.start, stream), "cuEventRecord");
    for (int i = 0; i < timingIters; ++i) {
        for (auto& pipe : pipes) {
            pipe->run(stream);
        }
    }
    checkTiming(cuEventRecord(ev.end, stream), "cuEventRecord");
    checkTiming(cuEventSynchronize(ev.end), "cuEventSynchronize");
    float bulkMs = 0.0f;
    checkTiming(cuEventElapsedTime(&bulkMs, ev.start, ev.end), "cuEventElapsedTime");
    const long totalInferences = static_cast<long>(timingIters) * static_cast<long>(pipes.size());
    t.bulkAvgUs = static_cast<double>(bulkMs) * 1000.0 / std::max(1L, totalInferences);

    t.perCallUs.reserve(static_cast<size_t>(timingIters) * pipes.size());
    for (int i = 0; i < timingIters; ++i) {
        for (auto& pipe : pipes) {
            checkTiming(cuEventRecord(ev.start, stream), "cuEventRecord");
            pipe->run(stream);
            checkTiming(cuEventRecord(ev.end, stream), "cuEventRecord");
            checkTiming(cuEventSynchronize(ev.end), "cuEventSynchronize");
            float ms = 0.0f;
            checkTiming(cuEventElapsedTime(&ms, ev.start, ev.end), "cuEventElapsedTime");
            t.perCallUs.push_back(static_cast<double>(ms) * 1000.0);
        }
    }
    std::sort(t.perCallUs.begin(), t.perCallUs.end());
    t.meanUs = std::accumulate(t.perCallUs.begin(), t.perCallUs.end(), 0.0) /
               static_cast<double>(std::max<size_t>(1, t.perCallUs.size()));
    return t;
}

inline void printTiming(const Timing& t, const cumacAiranSubcontext& pipe, int nSlots) {
    std::cout << "Inference latency (" << pipe.precisionName() << ", CUDA graph "
              << (pipe.usesCudaGraph() ? "on" : "off") << ", batch " << pipe.batchSize() << ", " << nSlots
              << " pipe(s))" << std::endl;
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "  Compute-only avg (bulk):   " << std::setw(8) << t.bulkAvgUs << " us/inference" << std::endl;
    std::cout << "  Per-call mean:             " << std::setw(8) << t.meanUs << " us" << std::endl;
    std::cout << "  Per-call min:              " << std::setw(8) << t.perCallUs.front() << " us" << std::endl;
    std::cout << "  Per-call p50:              " << std::setw(8) << percentile(t.perCallUs, 50.0) << " us" << std::endl;
    std::cout << "  Per-call p90:              " << std::setw(8) << percentile(t.perCallUs, 90.0) << " us" << std::endl;
    std::cout << "  Per-call p99:              " << std::setw(8) << percentile(t.perCallUs, 99.0) << " us" << std::endl;
    std::cout << "  Per-call max:              " << std::setw(8) << t.perCallUs.back() << " us" << std::endl;
    std::cout << std::setprecision(1);
    std::cout << "  Throughput (bulk):         " << std::setw(8) << (1.0e6 / std::max(1e-9, t.bulkAvgUs))
              << " inferences/s" << std::endl;
}

}  // namespace cumac_ml::airanTest

#endif  // CUMAC_ML_AIRAN_PIPE_TIMING_H_
