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

// Verify cuMAC worker preparation, disabled workloads, moved physical slots,
// trial restoration, and recovery after failures with one or multiple streams.
// Checks completion and slot-clock events with internal timing enabled or disabled.
// With AI-RAN inference built in, also runs the worker's inference pipes on the
// cumacAiranInference module (both engines) with a synthetic model.
// Requires a CUDA GPU with Green Context support and a cuMAC test vector.

#include "cumac_testWrkr.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

#ifdef AERIAL_CUMAC_AIRAN_ENABLE
#include <unistd.h>

#include "airanInferenceWorkload.h"
#include "airanMlp.h"
#endif

namespace {
constexpr int skipped = 77;

void check_cuda(CUresult result, const char* operation)
{
    if (result != CUDA_SUCCESS) {
        throw cuphy::cuda_driver_exception(result, operation);
    }
}

void require(bool condition, const char* message)
{
    if (!condition)
        throw std::runtime_error(message);
}

template <class Operation>
std::string invalid_request(Operation&& operation)
{
    try {
        operation();
    } catch (const std::invalid_argument& error) {
        return error.what();
    }
    throw std::runtime_error("Expected the original invalid_argument");
}

bool has_payload(const std::filesystem::path& path)
{
    // A checkout without the LFS payload contains a short text pointer instead.
    return std::filesystem::is_regular_file(path) && std::filesystem::file_size(path) > 1024;
}

class TestLog final {
public:
    explicit TestLog(const char* config)
        : thread_(nvlog_fmtlog_init(config, "cumac_preparation_test.log", nullptr))
    {
        nvlog_fmtlog_thread_init();
    }
    ~TestLog() { nvlog_fmtlog_close(thread_); }
private:
    pthread_t thread_;
};

void exercise_worker(const std::string& input, const cuphy::cudaGreenContext& context,
        bool internal_timer, uint32_t streams = 1, const CumacOptions* inference = nullptr,
        const std::string& worker_name = "MacPreparationTest")
{
    auto commands = std::make_shared<testWrkrCmdQ>();
    auto responses = std::make_shared<testWrkrRspQ>();
    auto gate = std::make_shared<cuphy::buffer<uint32_t, cuphy::pinned_alloc>>(1);
    (*gate)[0] = 0;
    CUdeviceptr gate_address{};
    CU_CHECK(cuMemHostGetDevicePointer(&gate_address, gate->addr(), 0));
    volatile uint32_t* const gate_release = gate->addr();
    std::map<std::string, int> priorities{{"MAC", 0}};
    const int sm_count = context.getSmCount();
    require(sm_count > 0, "Expected a nonempty green context");
    cuMACTestWorker worker(worker_name, 0, 0, 0, SCHED_OTHER, 0,
            static_cast<uint32_t>(sm_count), commands, responses, 5, 0, true, context);
    CumacOptions options = inference != nullptr ? *inference : CumacOptions{};
    for (auto& weight : options.cumac_light_weight_flag)
        weight = 0;
    worker.setCumacOptions(options);
    constexpr uint32_t slots = 2;
    worker.init(streams, slots / streams, 1, priorities, gate, true, 1, internal_timer, 0);
    const std::vector<std::string> files(slots, input);
    std::vector<uint8_t> flags(10, 0);
    std::fill_n(flags.begin(), slots, 1);

    CUstream stream{};
    CUevent start{};
    CU_CHECK(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
    CU_CHECK(cuEventCreate(&start, CU_EVENT_DISABLE_TIMING));
    uint32_t gate_value = 0;
    bool pipelines_created = false;
    std::shared_ptr<cuphy::event> stop;
    const auto run = [&](bool enabled, const std::vector<uint32_t>& physical_slots = {}) {
        worker.resetEvalBuffers();
        ++gate_value;
        CU_CHECK(cuStreamWaitValue32(stream, gate_address, gate_value, CU_STREAM_WAIT_VALUE_GEQ));
        CU_CHECK(cuEventRecord(start, stream));
        std::vector<CUresult> clock_states;
        CUresult completion_state{};
        try {
            worker.macRun(start, stop, true, nullptr);
            require(static_cast<bool>(stop), "A successful run must return completion");
            completion_state = cuEventQuery(stop->handle());
            if (internal_timer) {
                const auto clocks = worker.getMacInterSlotEventVecPtr();
                require(clocks && *clocks && (*clocks)->size() == flags.size() + 1,
                        "The initialized slot clock must remain available to MAC2");
                for (auto& event : **clocks)
                    clock_states.push_back(cuEventQuery(event.handle()));
            }
        } catch (...) {
            // Always release the queued start before unwinding worker resources.
            *gate_release = gate_value;
            CU_CHECK(cuStreamSynchronize(stream));
            throw;
        }
        *gate_release = gate_value;
        CU_CHECK(cuEventSynchronize(stop->handle()));
        require(completion_state == CUDA_ERROR_NOT_READY,
                "Completion must belong to this trial and wait for its start");
        require(std::all_of(clock_states.begin(), clock_states.end(),
                        [](CUresult state) { return state == CUDA_ERROR_NOT_READY; }),
                "Every slot-clock event must be refreshed for this trial");
        worker.eval();
        const auto end_times = worker.getTotMacSlotEndTime();
        const size_t timing_slots = pipelines_created ? slots : slots / streams;
        require(end_times && end_times->size() == timing_slots, "Expected initialized timing slots");
        require(std::all_of(end_times->begin(), end_times->end(),
                        [enabled](float time) { return enabled ? time > 0.0F : time == 0.0F; }),
                "Disabled execution must not evaluate scheduler work");
        if (enabled && internal_timer && !physical_slots.empty()) {
            const auto start_times = worker.getTotMACSlotStartTime();
            require(start_times && start_times->size() == physical_slots.size(),
                    "Expected one active timing entry per configured physical slot");
            for (size_t active = 0; active < physical_slots.size(); ++active) {
                const float earliest_ms = static_cast<float>(physical_slots[active]) *
                        static_cast<float>(time_slot_duration) / 1000.0F - 0.02F;
                require((*start_times)[active] >= earliest_ms &&
                                (*end_times)[active] > (*start_times)[active],
                        "Moved MAC work must execute at its physical slot on its initialized stream");
            }
        }
    };

    worker.macInit({}, 0, false);
    const setup_replay::PreparationRequest cold_empty{
            {}, setup_replay::SetupPolicy::Full, std::vector<uint8_t>(flags.size(), 0)};
    const auto cold_result = worker.prepare(cold_empty);
    require(cold_result.pipeline_setups == 0 && cold_result.dataset_loads == 0,
            "Cold absent preparation must not create scheduler work");
    run(false);
    require(worker.restoreCurrentTrial().pipeline_setups == 0,
            "Cold absent restoration must remain a no-op");
    run(false);
    std::puts("cuMAC cold absent completion and full physical clock: PASS");

    // Numerical cuMAC qualification is separate; this test checks execution state/events.
    worker.macInit(files, slots, false);
    pipelines_created = true;
    const setup_replay::PreparationRequest enabled{files, setup_replay::SetupPolicy::Full, flags};
    require(worker.prepare(enabled).pipeline_setups == 1, "Enabled selection must set up cuMAC");
    run(true);
    const auto disabled = worker.prepare({});
    require(disabled.pipeline_setups == 0 && disabled.dataset_loads == 0,
            "An absent workload must not materialize scheduler work");
    run(false);
    require(worker.restoreCurrentTrial().pipeline_setups == 0,
            "Disabled trial restoration must remain a no-op");
    run(false);
    require(worker.prepare(enabled).pipeline_setups == 1, "Re-enabled selection must set up cuMAC");
    run(true);
    std::puts("cuMAC enabled/absent/enabled execution: PASS");

    auto moved = enabled;
    std::fill(moved.slot_run_flags.begin(), moved.slot_run_flags.end(), 0);
    moved.slot_run_flags[3] = 1;
    moved.slot_run_flags[8] = 1;
    require(worker.prepare(moved).pipeline_setups == 1, "Moving slots must retain the initialized instance count");
    run(true, {3, 8});
    require(worker.restoreCurrentTrial().pipeline_setups == 1, "Moved workload restoration must use its retained layout");
    run(true, {3, 8});
    std::puts("cuMAC moved physical slots and stream assignment: PASS");

    const setup_replay::PreparationRequest zero_mask{
            files, setup_replay::SetupPolicy::Full, std::vector<uint8_t>(flags.size(), 0)};
    require(worker.prepare(zero_mask).pipeline_setups == 0,
            "An all-zero mask must disable scheduler work");
    run(false);
    std::puts("cuMAC prepared all-zero mask completion: PASS");

    auto invalid = enabled;
    invalid.slot_run_flags[0] = 2;
    const auto original = invalid_request([&] { (void)worker.prepare(invalid); });
    require(invalid_request([&] { (void)worker.restoreCurrentTrial(); }) == original,
            "Restoration must retain the preparation failure");
    require(invalid_request([&] {
                worker.macRun(start, stop, true, nullptr);
            }) == original, "Execution must retain the preparation failure");
    require(worker.prepare(enabled).pipeline_setups == 1, "A successful retry must recover readiness");
    run(true);
    std::puts("cuMAC original failure and successful retry: PASS");

    CU_CHECK(cuEventDestroy(start));
    CU_CHECK(cuStreamDestroy(stream));
}

#ifdef AERIAL_CUMAC_AIRAN_ENABLE
/// A fresh directory under the temporary directory, removed with its files on every exit.
class ScratchDir final {
public:
    ScratchDir()
    {
        std::string pattern =
                (std::filesystem::temp_directory_path() / "cumac_preparation_test_XXXXXX").string();
        if (::mkdtemp(pattern.data()) == nullptr)
            throw std::runtime_error("Expected a temporary directory");
        path_ = pattern;
    }
    ~ScratchDir()
    {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }
    ScratchDir(const ScratchDir&) = delete;
    ScratchDir& operator=(const ScratchDir&) = delete;

    const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
};

/// Removes a file on every exit.
class RemoveOnExit final {
public:
    explicit RemoveOnExit(std::filesystem::path path) : path_(std::move(path)) {}
    ~RemoveOnExit()
    {
        std::error_code ec;
        std::filesystem::remove(path_, ec);
    }
    RemoveOnExit(const RemoveOnExit&) = delete;
    RemoveOnExit& operator=(const RemoveOnExit&) = delete;

private:
    std::filesystem::path path_;
};

/// A worker name of its own for an inference run: the worker writes its TV under its name in the working directory.
std::string inference_worker_name(const std::string& run)
{
    return "MacPreparationTest_" + std::to_string(::getpid()) + "_" + run;
}

// An inference pipe that cannot be built fails macInit() on the caller's thread; escaping the worker thread, its
// exception would terminate the process.
void expect_inference_init_failure(const std::string& input, const cuphy::cudaGreenContext& context,
        CumacOptions options)
{
    options.airan_inference_backend = "unknown";
    const std::string name = inference_worker_name("init_failure");
    const RemoveOnExit tv(cumacAiranTvPath(name));
    auto commands = std::make_shared<testWrkrCmdQ>();
    auto responses = std::make_shared<testWrkrRspQ>();
    auto gate = std::make_shared<cuphy::buffer<uint32_t, cuphy::pinned_alloc>>(1);
    (*gate)[0] = 0;
    std::map<std::string, int> priorities{{"MAC", 0}};
    cuMACTestWorker worker(name, 0, 0, 0, SCHED_OTHER, 0,
            static_cast<uint32_t>(context.getSmCount()), commands, responses, 5, 0, true, context);
    worker.setCumacOptions(options);
    constexpr uint32_t slots = 2;
    worker.init(1, slots, 1, priorities, gate, true, 1, false, 0);
    bool reported = false;
    try {
        worker.macInit(std::vector<std::string>(slots, input), slots, false);
    } catch (const std::exception&) {
        reported = true;
    }
    require(reported, "A pipe that cannot be built must fail macInit() on the caller's thread");
    std::puts("cuMAC inference pipe failure reported to macInit(): PASS");
}

// The worker scenarios with inference pipes of model kind airan_inference, once per engine.
void exercise_inference_workers(const std::string& input, const cuphy::cudaGreenContext& context)
{
    namespace fs = std::filesystem;
    namespace airan = cumac_ml::airan;
    const ScratchDir dir;  // the model and its TensorRT engine cache
    const fs::path model = dir.path() / "model.mlp";
    const airan::MlpModel mlp = airan::makeSyntheticMlp(64, {128, 32}, airan::Activation::Silu, 7, 0b01U);
    require(airan::writeMlpFile(model.string(), mlp) == airan::Status::OK, "Expected the synthetic model file");
    CumacOptions options;
    options.airan_infer             = 1;
    options.airan_model_path        = model.string();
    options.airan_obs_dim           = 64;
    options.airan_action_dim        = 32;
    options.airan_batch_size        = 20;
    options.airan_max_batch_size    = 24;
    options.airan_model_kind        = cumac_ml::AIRAN_INFERENCE_MODEL_KIND;
    options.airan_io_mode           = "host";
    for (const char* backend : {"cuda", "tensorrt"}) {
        options.airan_inference_backend = backend;
        const std::string name = inference_worker_name(backend);
        const RemoveOnExit tv(cumacAiranTvPath(name));
        try {
            exercise_worker(input, context, false, 1, &options, name);
            std::printf("cuMAC inference pipes (%s engine): PASS\n", backend);
        } catch (const cumac_ml::airanUnsupportedError& error) {
            std::printf("SKIP: cuMAC inference pipes (%s engine): %s\n", backend, error.what());
        }
    }
    expect_inference_init_failure(input, context, options);
}
#endif
} // namespace

int main(int argc, char** argv)
{
    if (argc != 3) {
        std::fprintf(stderr, "usage: cumac_preparation_test <MAC-TV.h5> <nvlog-config.yaml>\n");
        return 2;
    }
    const char* override_tv = std::getenv("ACAR_CUMAC_TEST_VECTOR");
    const std::string input = override_tv && *override_tv ? override_tv : argv[1];
    if (!has_payload(input)) {
        std::puts("SKIP: cuMAC reference test-vector payload is unavailable");
        return skipped;
    }
    int devices = 0;
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGetCount(&devices) != CUDA_SUCCESS || devices == 0) {
        std::puts("SKIP: a CUDA GPU is required");
        return skipped;
    }
    try {
        TestLog log(argv[2]);
        CUdevice device{};
        check_cuda(cuDeviceGet(&device, 0), "cuDeviceGet");
        check_cuda(cuDevicePrimaryCtxSetFlags(device, CU_CTX_SCHED_SPIN), "cuDevicePrimaryCtxSetFlags");
        CUcontext primary{};
        check_cuda(cuDevicePrimaryCtxRetain(&primary, device), "cuDevicePrimaryCtxRetain");
        check_cuda(cuCtxSetCurrent(primary), "cuCtxSetCurrent");
        cuphy::cudaGreenContext context;
        try {
            CUdevResource resources{};
            check_cuda(cuDeviceGetDevResource(device, &resources, CU_DEV_RESOURCE_TYPE_SM), "cuDeviceGetDevResource");
            context.create(0, &resources);
        } catch (const cuphy::cuda_driver_exception& error) {
            if (error.result() != CUDA_ERROR_NOT_SUPPORTED) {
                throw;
            }
            check_cuda(cuDevicePrimaryCtxRelease(device), "cuDevicePrimaryCtxRelease");
            std::printf("SKIP: CUDA green contexts are unsupported: %s\n", error.what());
            return skipped;
        }
        exercise_worker(input, context, false);
        exercise_worker(input, context, true);
        exercise_worker(input, context, false, 2);
        exercise_worker(input, context, true, 2);
#ifdef AERIAL_CUMAC_AIRAN_ENABLE
        exercise_inference_workers(input, context);
#endif
        context.destroy();
        check_cuda(cuDevicePrimaryCtxRelease(device), "cuDevicePrimaryCtxRelease");
        std::puts("cuMAC preparation/execution regression: PASS");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "cuMAC preparation/execution regression: FAIL: %s\n", error.what());
        return 1;
    }
}
