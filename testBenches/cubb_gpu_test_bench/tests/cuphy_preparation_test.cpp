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

// Verify cuPHY worker preparation and PRACH execution across workload changes,
// disabled trials, and preparation failures; also check slot-event lifetimes.
// Requires a CUDA GPU with Green Context support and a PRACH test vector.

#include "cuphy_testWrkr.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>

start_delay_cfg_us g_start_delay_cfg_us;
bool g_pucchCascaded = false;
tv_override_cfg g_tv_override_cfg;
std::string g_pusch_trt_chest_config;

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
    if (!condition) {
        throw std::runtime_error(message);
    }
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
        : thread_(nvlog_fmtlog_init(config, "cuphy_preparation_test.log", nullptr))
    {
        nvlog_fmtlog_thread_init();
    }
    ~TestLog() { nvlog_fmtlog_close(thread_); }
private:
    pthread_t thread_;
};

void exercise_worker(const std::string& input, const cuphy::cudaGreenContext& context)
{
    auto commands = std::make_shared<testWrkrCmdQ>();
    auto responses = std::make_shared<testWrkrRspQ>();
    auto sync_flag = std::make_shared<cuphy::buffer<uint32_t, cuphy::pinned_alloc>>(1);
    (*sync_flag)[0] = 0;
    std::map<std::string, int> priorities;
    const int sm_count = context.getSmCount();
    require(sm_count > 0, "Expected a nonempty green context");
    const cuphy::examples::DlBfwConfig bfw_config;
    cuPHYTestWorker worker("PhyPreparationTest", 0, 0, 0, SCHED_OTHER, 0,
            static_cast<uint32_t>(sm_count), commands, responses, 5, 0, true,
            context, bfw_config);

    numPhyCells_t cells;
    cells.nCSIRSCells = 1;
    // The downlink owner supplies these events even when its channels are absent.
    for (const uint32_t slots : std::array<uint32_t, 3>{2, 3, 1}) {
        worker.init(1, slots, 1, 1, priorities, sync_flag, cells);
        require(worker.getpdcchCsirsInterSlotEndEventVec()->size() == slots,
                "Reinitialization must allocate exactly the current slot count");
        worker.deinit();
        require(worker.getpdcchCsirsInterSlotEndEventVec()->empty(),
                "Deinitialization must release the downlink owner's slot events");
    }
    std::puts("cuPHY init/deinit slot-event lifetime: PASS");

    constexpr uint32_t slots = 2;
    cells.nPRACHCells = 1;
    worker.init(1, slots, 1, 1, priorities, sync_flag, cells);
    const std::vector<std::string> files{input};
    worker.prachInit(files, 0, true, false, 1);
    const setup_replay::PreparationRequest enabled{files, setup_replay::SetupPolicy::Reuse, {}};
    const auto first = worker.prepare(setup_replay::Channel::Prach, enabled);
    require(first.reusable && first.pipeline_setups == 1,
            "The fixture must exercise reusable PRACH activation");

    CUstream stream{};
    CUevent start{};
    CU_CHECK(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
    CU_CHECK(cuEventCreate(&start, CU_EVENT_DISABLE_TIMING));
    std::shared_ptr<cuphy::event> stop;
    const auto run = [&] {
        worker.resetEvalBuffers();
        CU_CHECK(cuEventRecord(start, stream));
        worker.puschRxRun(start, stop, nullptr, nullptr, true);
        require(static_cast<bool>(stop), "A successful run must return completion");
        CU_CHECK(cuEventSynchronize(stop->handle()));
        worker.eval();
        require(worker.getTotPrachRunTime() > 0.0F, "PRACH must execute and pass its reference check");
    };
    run();
    require(worker.prepare(setup_replay::Channel::Prach, enabled).pipeline_setups == 0,
            "A retained reusable PRACH binding must avoid setup");
    (void)worker.restoreCurrentTrial(setup_replay::Channel::Prach);
    run();
    require(worker.prepare(setup_replay::Channel::Prach, {}).pipeline_setups == 0,
            "An absent PRACH selection must not set up work");
    require(worker.prepare(setup_replay::Channel::Prach, enabled).pipeline_setups == 1,
            "Reactivated PRACH must prepare a fresh trial");
    run();
    auto refresh = enabled;
    refresh.policy = setup_replay::SetupPolicy::Restore;
    require(worker.prepare(setup_replay::Channel::Prach, refresh).pipeline_setups == 0,
            "Level 1 must retain the PRACH pipeline while resetting its trial");
    run();
    std::puts("cuPHY PRACH reusable enabled/absent/enabled reference checks: PASS");

    auto invalid = enabled;
    invalid.slot_run_flags.assign(slots + 1, 1);
    const auto original = invalid_request([&] {
        (void)worker.prepare(setup_replay::Channel::Prach, invalid);
    });
    require(invalid_request([&] {
        (void)worker.restoreCurrentTrial(setup_replay::Channel::Prach);
    }) == original, "Restoration must retain the preparation failure");

    // Null starts are intentional: readiness must reject every entry point before
    // any stream wait or channel launch, including the asynchronously collected forms.
    require(invalid_request([&] {
        worker.puschRxRun(nullptr, stop, nullptr, nullptr, true);
    }) == original, "PUSCH run must retain the preparation failure");
    require(invalid_request([&] {
        worker.pdschTxRun(nullptr, stop, true, nullptr, nullptr);
    }) == original, "PDSCH run must retain the preparation failure");
    require(invalid_request([&] {
        worker.pschTxRxRun(nullptr, stop, true);
    }) == original, "Combined run must retain the preparation failure");
    std::shared_ptr<testWrkrRspMsg> response;
    worker.puschRxRun(nullptr, stop, nullptr, nullptr, false);
    require(invalid_request([&] { worker.getPuschRxRunRsp(response); }) == original,
            "Asynchronous PUSCH response must retain the preparation failure");
    require(!std::static_pointer_cast<cuPHYTestPuschRxRunRspMsgPayload>(response->payload)->shPtrStopEvent,
            "Rejected PUSCH response must not expose stale completion");
    worker.pdschTxRun(nullptr, stop, false, nullptr, nullptr);
    require(invalid_request([&] { worker.getPdschTxRunRsp(response); }) == original,
            "Asynchronous PDSCH response must retain the preparation failure");
    require(!std::static_pointer_cast<cuPHYTestPdschTxRunRspMsgPayload>(response->payload)->shPtrStopEvent,
            "Rejected PDSCH response must not expose stale completion");
    worker.pschTxRxRun(nullptr, stop, false);
    require(invalid_request([&] { worker.getPschTxRxRunRsp(response); }) == original,
            "Asynchronous combined response must retain the preparation failure");
    require(!std::static_pointer_cast<cuPHYTestPschRunRspMsgPayload>(response->payload)->shPtrStopEvent,
            "Rejected combined response must not expose stale completion");

    auto ul_no_response = std::make_shared<cuPHYTestPuschRxRunMsgPayload>();
    auto dl_no_response = std::make_shared<cuPHYTestPdschTxRunMsgPayload>();
    auto combined_no_response = std::make_shared<cuPHYTestPschTxRxRunMsgPayload>();
    ul_no_response->rsp = false;
    dl_no_response->rsp = false;
    combined_no_response->rsp = false;
    std::array no_response_commands{
        std::make_shared<testWrkrCmdMsg>(CUPHY_TEST_WRKR_CMD_MSG_PUSCH_RUN, 0, ul_no_response),
        std::make_shared<testWrkrCmdMsg>(CUPHY_TEST_WRKR_CMD_MSG_PDSCH_RUN, 0, dl_no_response),
        std::make_shared<testWrkrCmdMsg>(CUPHY_TEST_WRKR_CMD_MSG_PSCH_RUN, 0, combined_no_response)};
    for (auto& command : no_response_commands) {
        commands->send(command);
    }
    // The next preparation future is a FIFO barrier: every preceding run has
    // finished and the idle worker cannot be writing to the response queue.
    require(invalid_request([&] {
        (void)worker.prepare(setup_replay::Channel::Prach, invalid);
    }) == original, "The queue barrier must retain the preparation failure");
    require(responses->isEmpty(), "Rejected commands with rsp=false must not enqueue responses");
    require(worker.prepare(setup_replay::Channel::Prach, enabled).pipeline_setups == 1,
            "A successful retry must recover readiness");
    run();
    std::puts("cuPHY original failure, six response rejections, three silent rejections and successful retry: PASS");

    worker.deinit();
    require(worker.getpdcchCsirsInterSlotEndEventVec()->empty(),
            "Final deinitialization must release slot events");
    CU_CHECK(cuEventDestroy(start));
    CU_CHECK(cuStreamDestroy(stream));
}
} // namespace

int main(int argc, char** argv)
{
    if (argc != 3) {
        std::fprintf(stderr, "usage: cuphy_preparation_test <PRACH-TV.h5> <nvlog-config.yaml>\n");
        return 2;
    }
    const char* override_tv = std::getenv("ACAR_PRACH_TEST_VECTOR");
    const std::string input = override_tv && *override_tv ? override_tv : argv[1];
    if (!has_payload(input)) {
        std::puts("SKIP: PRACH reference test-vector payload is unavailable");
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
        exercise_worker(input, context);
        context.destroy();
        check_cuda(cuDevicePrimaryCtxRelease(device), "cuDevicePrimaryCtxRelease");
        std::puts("cuPHY preparation/execution regression: PASS");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "cuPHY preparation/execution regression: FAIL: %s\n", error.what());
        return 1;
    }
}
