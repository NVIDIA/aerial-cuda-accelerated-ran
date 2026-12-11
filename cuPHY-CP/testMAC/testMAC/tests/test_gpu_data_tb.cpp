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

#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cuda_stub/recording_gpu_tb_cuda_ops.hpp"
#include "gpu_tb_copy.hpp"
#include "nv_ipc.h"
#include "test_mac_configs.hpp"
#include "yaml.hpp"

namespace
{

/** In-memory YAML input for @c yaml::parser (no on-disk fixture file). */
class StringParser final : public yaml::parser
{
public:
    /**
     * Bind this parser to an in-memory YAML document.
     * @param[in] text YAML document text; stored for the life of this parser.
     */
    explicit StringParser(std::string text) : text_(std::move(text))
    {
        yaml_parser_set_input_string(parser_addr(),
                                     reinterpret_cast<const unsigned char*>(text_.data()),
                                     text_.size());
    }

private:
    std::string text_; // must outlive the libyaml parse
};

//! Sample timed batched-copy offset (ns). Production default lives in YAML / P4, not C++.
constexpr int GPU_TB_SAMPLE_BATCH_OFFSET_NS = 20000;
//! Synthetic SLOT.ind tick (ns) used as t0/now in Mode B launch tests.
constexpr int64_t GPU_TB_TEST_T0_NS = 1000;
//! Mode B sleep/launch offset (ns) for GpuDataTbLaunch tests (not the YAML sample default).
constexpr int64_t GPU_TB_TEST_SLEEP_OFFSET_NS = 25000;

/**
 * Minimal testMAC YAML body required by @c test_mac_configs. Built in-process so
 * GpuDataTbContract does not depend on a sidecar .yaml on disk.
 * @param[in] fapi_tb_loc           YAML @c fapi_tb_loc value.
 * @param[in] builder_thread_enable YAML @c builder_thread_enable value.
 * @param[in] offset_ns             Optional @c offset_to_start_gpu_batched_copy_ns; omitted when empty.
 * @return YAML text suitable for @c StringParser / @c test_mac_configs.
 */
std::string make_fixture_yaml(int                  fapi_tb_loc,
                              int                  builder_thread_enable,
                              std::optional<int>   offset_ns)
{
    std::ostringstream os;
    os <<
        R"(---
aerial_sdk_version: 26-3-cubb
name: gpu_data_tb_ut
class: test_mac
log_name: testmac_gpu_data_tb_ut.log
test_cumac_config_file: null
oam_server_addr: 0.0.0.0:50052
low_priority_core: 14
sched_thread_config: {name: mac_sched, cpu_affinity: 15, sched_priority: 96}
recv_thread_config: {name: mac_recv, cpu_affinity: 16, sched_priority: 95}
builder_thread_config: {name: fapi_builder, cpu_affinity: 17, sched_priority: 95}
enableTickDynamicSfnSlot: 0
estimate_send_time: -1
schedule_total_time: 455000
fapi_tx_deadline_enable: 0
fapi_tx_time_per_msg_ns: 336
fapi_delay_bit_mask: 0xFF
duplicate_fapi_bit_mask: 0
duplicate_fapi_num_max: 1
worker_cores: []
restart_option: 0
test_slots: 10
restart_interval: 0
cell_run_slots: 0
cell_stop_slots: 0
cell_config_wait: 20
cell_config_timeout: 2000
cell_config_retry: 5
oam_cell_ctrl_cmd: 0
early_harq_deadline_ns: 2000000
ul_ind_deadline_ns: 4500000
prach_ind_deadline_ns: 4500000
uci_ind_deadline_ns: 4500000
srs_late_deadline_ns: 5500000
srs_early_deadline_ns: 1759000
test_cell_update:
  test_cells: []
  test_sequence: []
ipc_sync_mode: 0
validate_enable: 0
validate_log_opt: 0
tv_data_map_enable: 0
enable_dummy_tti: 0
enable_empty_slot_resp: 0
pdsch_align_bytes: 1
enable_csip2_v3: 0
srs_vald_sample_num: 1
transport:
  type: shm
  shm_config: {prefix: nvipc_gpu_tb_ut}
message: cell_config_request
data:
  nCarrierIdx: 0
)";
    os << "builder_thread_enable: " << builder_thread_enable << '\n';
    os << "fapi_tb_loc: " << fapi_tb_loc << '\n';
    if(offset_ns.has_value())
    {
        os << "offset_to_start_gpu_batched_copy_ns: " << *offset_ns << '\n';
    }
    return os.str();
}

/**
 * Parse an in-memory GPU_DATA TB fixture into @c test_mac_configs.
 * @param[in] fapi_tb_loc           YAML @c fapi_tb_loc value.
 * @param[in] builder_thread_enable YAML @c builder_thread_enable value.
 * @param[in] offset_ns             Optional @c offset_to_start_gpu_batched_copy_ns; omitted when empty.
 * @return Config object constructed from the fixture YAML root.
 */
test_mac_configs load_configs(int fapi_tb_loc,
                              int builder_thread_enable,
                              std::optional<int> offset_ns)
{
    StringParser parser(make_fixture_yaml(fapi_tb_loc, builder_thread_enable, offset_ns));
    yaml::document doc = parser.next_document();
    return test_mac_configs(doc.root());
}

} // namespace

// ---------------------------------------------------------------------------
// Config to runtime (testMAC half)
// ---------------------------------------------------------------------------

TEST(GpuDataTbContract, YamlOffsetMapping_ModeAAndModeBDiverge)
{
    SCOPED_TRACE("offset_to_start_gpu_batched_copy_ns selects async fallback or timed batched H2D");

    auto cfg_absent = load_configs(3, 1, std::nullopt);
    EXPECT_FALSE(cfg_absent.offset_to_start_gpu_batched_copy_ns.has_value())
        << "absent offset must use immediate per-cell cudaMemcpyAsync";

    auto cfg_m1 = load_configs(3, 1, -1);
    EXPECT_FALSE(cfg_m1.offset_to_start_gpu_batched_copy_ns.has_value())
        << "offset=-1 must use immediate per-cell cudaMemcpyAsync";

    auto cfg_zero = load_configs(3, 1, 0);
    ASSERT_TRUE(cfg_zero.offset_to_start_gpu_batched_copy_ns.has_value())
        << "offset=0 must use immediate cuMemcpyBatchAsync";
    EXPECT_EQ(cfg_zero.offset_to_start_gpu_batched_copy_ns->count(), 0);

    auto cfg_b = load_configs(3, 1, GPU_TB_SAMPLE_BATCH_OFFSET_NS);
    ASSERT_TRUE(cfg_b.offset_to_start_gpu_batched_copy_ns.has_value())
        << "positive offset must use timed cuMemcpyBatchAsync";
    EXPECT_EQ(cfg_b.offset_to_start_gpu_batched_copy_ns->count(), GPU_TB_SAMPLE_BATCH_OFFSET_NS);

    EXPECT_NE(cfg_m1.offset_to_start_gpu_batched_copy_ns.has_value(),
              cfg_b.offset_to_start_gpu_batched_copy_ns.has_value())
        << "async fallback (-1) and timed batched mode must diverge";

    auto cfg_max = load_configs(3, 1, test_mac_configs::GPU_TB_MAX_BATCH_OFFSET_NS);
    ASSERT_TRUE(cfg_max.offset_to_start_gpu_batched_copy_ns.has_value());
    EXPECT_EQ(cfg_max.offset_to_start_gpu_batched_copy_ns->count(),
              test_mac_configs::GPU_TB_MAX_BATCH_OFFSET_NS);

    EXPECT_TRUE(yaml_gpu_tb_batch_offset_ok(
        test_mac_configs::GPU_TB_MAX_BATCH_OFFSET_NS));
    EXPECT_FALSE(yaml_gpu_tb_batch_offset_ok(
        test_mac_configs::GPU_TB_MAX_BATCH_OFFSET_NS + 1))
        << "offset above GPU_TB_MAX_BATCH_OFFSET_NS must be rejected";
    EXPECT_FALSE(yaml_gpu_tb_batch_offset_ok(-2))
        << "only YAML -1 is the async-fallback sentinel";
}

TEST(GpuDataTbContract, DlBfwTargetSnrYamlIsIgnored)
{
    // Target SNR is now supplied per UE by the FAPI TV. An obsolete YAML
    // key must not be read or override those values, even if it is malformed.
    StringParser parser(make_fixture_yaml(3, 1, -1) +
                        "dl_bfw_target_snr_db: not-a-number\n");
    yaml::document doc = parser.next_document();
    EXPECT_NO_THROW({ test_mac_configs configs(doc.root()); });
}

TEST(GpuDataTbContract, UlpiAEnable_ControlsUlBfwCplaneExpectation)
{
    // Key absent: UL BFW C-plane is expected (legacy default).
    EXPECT_TRUE(load_configs(3, 1, -1).expects_ul_bfw_cplane());

    // ulpi_a_enable: 0 keeps the default; 1 means no UL BFW C-plane is sent.
    {
        StringParser parser(make_fixture_yaml(3, 1, -1) + "ulpi_a_enable: 0\n");
        yaml::document doc = parser.next_document();
        EXPECT_TRUE(test_mac_configs(doc.root()).expects_ul_bfw_cplane());
    }
    {
        StringParser parser(make_fixture_yaml(3, 1, -1) + "ulpi_a_enable: 1\n");
        yaml::document doc = parser.next_document();
        EXPECT_FALSE(test_mac_configs(doc.root()).expects_ul_bfw_cplane());
    }
}

TEST(GpuDataTbContract, DataPoolSelection_FapiTbLocMapsDifferentially)
{
    SCOPED_TRACE("fapi_tb_loc -> NVIPC data pool (GPU_DATA)");

    EXPECT_EQ(nvipc_data_pool_for_fapi_tb_loc(
                  test_mac_configs::FAPI_TB_LOC_CPU_DATA),
              static_cast<int>(NV_IPC_MEMPOOL_CPU_DATA));
    EXPECT_EQ(nvipc_data_pool_for_fapi_tb_loc(
                  test_mac_configs::FAPI_TB_LOC_CPU_LARGE),
              static_cast<int>(NV_IPC_MEMPOOL_CPU_LARGE));
    EXPECT_EQ(nvipc_data_pool_for_fapi_tb_loc(
                  test_mac_configs::FAPI_TB_LOC_GPU_DATA),
              static_cast<int>(NV_IPC_MEMPOOL_GPU_DATA));

    EXPECT_NE(nvipc_data_pool_for_fapi_tb_loc(
                  test_mac_configs::FAPI_TB_LOC_GPU_DATA),
              nvipc_data_pool_for_fapi_tb_loc(
                  test_mac_configs::FAPI_TB_LOC_CPU_DATA))
        << "fapi_tb_loc=3 must not silently share the CPU_DATA pool";

    auto cfg = load_configs(3, 1, -1);
    EXPECT_EQ(cfg.get_fapi_tb_loc(), test_mac_configs::FAPI_TB_LOC_GPU_DATA);
    EXPECT_EQ(nvipc_data_pool_for_fapi_tb_loc(cfg.get_fapi_tb_loc()),
              static_cast<int>(NV_IPC_MEMPOOL_GPU_DATA));
}

TEST(GpuDataTbContract, GpuTbLocRequiresBuilderThread_ValidatedInProduction)
{
    SCOPED_TRACE("fapi_tb_loc=3 requires builder_thread_enable=1");

    EXPECT_TRUE(fapi_tb_loc_builder_valid(
        test_mac_configs::FAPI_TB_LOC_GPU_DATA, /*builder_thread_enable=*/1));
    EXPECT_FALSE(fapi_tb_loc_builder_valid(
        test_mac_configs::FAPI_TB_LOC_GPU_DATA, /*builder_thread_enable=*/0))
        << "fapi_tb_loc=3 without builder_thread_enable must be rejected";
    EXPECT_FALSE(fapi_tb_loc_builder_valid(
        test_mac_configs::FAPI_TB_LOC_GPU_DATA, /*builder_thread_enable=*/-1))
        << "fapi_tb_loc=3 treats only builder_thread_enable > 0 as enabled";
    EXPECT_TRUE(fapi_tb_loc_builder_valid(
        test_mac_configs::FAPI_TB_LOC_CPU_DATA, /*builder_thread_enable=*/0));
    EXPECT_TRUE(fapi_tb_loc_builder_valid(
        test_mac_configs::FAPI_TB_LOC_CPU_LARGE, /*builder_thread_enable=*/0));

    auto ok = load_configs(/*fapi_tb_loc=*/3, /*builder=*/1, -1);
    EXPECT_EQ(ok.get_fapi_tb_loc(), test_mac_configs::FAPI_TB_LOC_GPU_DATA);
    EXPECT_NE(ok.builder_thread_enable, 0);
    // load_configs(3, 0) cannot be death-tested: NVLOGF_FMT pthread_exits, which
    // GTest reports as an exception rather than process death. Rejection is the
    // helper above, which the production ctor calls before that fatal.
}

TEST(GpuDataTbContract, PoolGeometryConstants_MatchNamedDefaults)
{
    SCOPED_TRACE("GPU_TB_* constants must stay aligned with test_config.sh");
    EXPECT_EQ(test_mac_configs::GPU_TB_DEFAULT_BUF_SIZE, 576000);
    EXPECT_EQ(test_mac_configs::GPU_TB_POOL_LEN_PER_CELL, 50);
    EXPECT_EQ(test_mac_configs::FAPI_TB_LOC_GPU_DATA, 3);
    EXPECT_EQ(GPU_TB_RING_SIZE, FAPI_SCHED_BUFFER_SIZE);
    const unsigned ring = static_cast<unsigned>(GPU_TB_RING_SIZE);
    EXPECT_EQ(ring & (ring - 1U), 0U)
        << "GPU_TB_RING_SIZE must be a power of two for slot & (N-1) indexing";
}

// ---------------------------------------------------------------------------
// GpuTbCopy through CUDA seam (headless recording backend)
// ---------------------------------------------------------------------------

namespace
{

std::unique_ptr<GpuTbCopy> make_recording_gpu_tb(
    std::optional<std::chrono::nanoseconds> offset, RecordingGpuTbCudaOps*& out_ops)
{
    auto ops = std::make_unique<RecordingGpuTbCudaOps>();
    out_ops  = ops.get();
    return std::make_unique<GpuTbCopy>(std::move(offset), std::move(ops));
}

} // namespace

TEST(GpuDataTbLaunch, StageCommitQuery_SegmentOffsetsAndSendGate)
{
    SCOPED_TRACE("fapi_tb_loc=3 / pdsch_tb_source: GpuTbCopy stage->commit->query");

    RecordingGpuTbCudaOps* ops = nullptr;
    auto                   copy = make_recording_gpu_tb(std::nullopt, ops);
    ASSERT_NE(ops, nullptr);

    constexpr std::size_t BUFFER_ALIGN{8};
    constexpr std::size_t BUFFER_BYTES{64};
    constexpr std::size_t FIRST_OFFSET{0};
    constexpr std::size_t FIRST_LENGTH{16};
    constexpr std::size_t SECOND_OFFSET{24};
    constexpr std::size_t SECOND_LENGTH{8};
    alignas(BUFFER_ALIGN) std::array<uint8_t, BUFFER_BYTES> dst{};
    alignas(BUFFER_ALIGN) std::array<uint8_t, BUFFER_BYTES> src{};
    const uint16_t                                 slot = 5;

    copy->begin(slot);
    // Two PDSCH segments at distinct offsets (same cell buffer).
    copy->stage(dst.data() + FIRST_OFFSET, src.data() + FIRST_OFFSET, FIRST_LENGTH);
    copy->stage(dst.data() + SECOND_OFFSET, src.data() + SECOND_OFFSET, SECOND_LENGTH);

    std::vector<const char*> order;
    gpu_tb_finish_slot_publish(*copy, std::nullopt, /*has_later_send_pass=*/false,
                              [&]() { order.push_back("ready"); });
    // Mode A: commit runs inside finish before post — capture via ops after publish.
    ASSERT_EQ(ops->copies.size(), 2U) << "both TB segments must be launched";
    EXPECT_EQ(ops->copies[0].dst, static_cast<void*>(dst.data() + FIRST_OFFSET));
    EXPECT_EQ(ops->copies[0].n, FIRST_LENGTH);
    EXPECT_EQ(ops->copies[1].dst, static_cast<void*>(dst.data() + SECOND_OFFSET));
    EXPECT_EQ(ops->copies[1].n, SECOND_LENGTH);
    ASSERT_EQ(order.size(), 1U);
    EXPECT_STREQ(order[0], "ready");

    EXPECT_TRUE(copy->query(slot)) << "complete_on_record: query must pass after commit";
    EXPECT_TRUE(gpu_tb_allow_tx_data_send(/*gpu_data_path_active=*/true, /*gpu_query_ok=*/true));

    // Force not-ready: TX_DATA must be blocked (fail-closed).
    ops->force_event_complete(static_cast<int>(slot % GPU_TB_RING_SIZE), false);
    EXPECT_FALSE(copy->query(slot));
    EXPECT_FALSE(gpu_tb_allow_tx_data_send(true, false))
        << "not-ready query must gate TX_DATA (no send)";
    // Gate-fail must not recycle the GPU_DATA destination while H2D may be in flight.
    // Production keeps msg_desc cached; ring reset releases a period later.
    EXPECT_FALSE(gpu_tb_release_on_send_gate_fail())
        << "send-gate fail must not tx_release GPU_DATA (in-flight H2D destination)";
}

TEST(GpuDataTbLaunch, ModeAAndModeB_CommitReadyOrderingDiverges)
{
    SCOPED_TRACE("YAML offset + STT/deadline select commit-vs-ready order for one published slot");

    struct Case
    {
        const char*                             name;
        std::optional<std::chrono::nanoseconds> offset;
        int32_t                                 stt_ns;
        bool                                    deadline;
        bool                                    expect_commit_before_ready;
    };
    const Case kCases[] = {
        {"Mode A, STT 0: only send pass, commit first", std::nullopt, 0, false, true},
        {"Mode A, STT 455us: commit first regardless of later pass", std::nullopt, 455000, false,
         true},
        {"Mode B, STT 455us: later send pass, ready first",
         std::chrono::nanoseconds{GPU_TB_TEST_SLEEP_OFFSET_NS}, 455000, false, false},
        {"Mode B, deadline: later send pass, ready first",
         std::chrono::nanoseconds{GPU_TB_TEST_SLEEP_OFFSET_NS}, 0, true, false},
        {"Mode B, STT 0: no later send pass, commit first",
         std::chrono::nanoseconds{GPU_TB_TEST_SLEEP_OFFSET_NS}, 0, false, true},
    };

    for(const Case& c : kCases)
    {
        SCOPED_TRACE(c.name);
        const bool later = gpu_tb_has_later_tx_data_send_pass(c.stt_ns, c.deadline);
        RecordingGpuTbCudaOps* ops = nullptr;
        auto                   copy = make_recording_gpu_tb(c.offset, ops);
        uint8_t                dst{}, src{};
        copy->begin(0);
        copy->stage(&dst, &src, 1);

        const bool commit_first =
            gpu_tb_commit_before_sched_ready(copy->has_scheduled_offset(), later);
        EXPECT_EQ(commit_first, c.expect_commit_before_ready);

        std::vector<std::string> order;
        gpu_tb_finish_slot_publish(*copy, GPU_TB_TEST_T0_NS, later, [&]() {
            order.emplace_back("ready");
            if(commit_first)
            {
                EXPECT_FALSE(ops->copies.empty()) << "commit must run before fapi_sched_ready";
            }
            else
            {
                EXPECT_TRUE(ops->copies.empty()) << "ready first: H2D must not have launched yet";
            }
        });
        EXPECT_EQ(order.size(), 1U);
        EXPECT_EQ(order.front(), "ready");
        if(c.expect_commit_before_ready)
        {
            EXPECT_FALSE(ops->copies.empty()) << "inline commit must launch before return";
        }
        else
        {
            EXPECT_TRUE(ops->copies.empty())
                << "Mode B later send: builder must not sleep or launch; worker commit_slot does";
            copy->commit_slot(0, GPU_TB_TEST_T0_NS);
            EXPECT_FALSE(ops->copies.empty()) << "mac_tb_h2d commit_slot must launch";
        }
    }
}

TEST(GpuDataTbLaunch, ModeB_StagedCopiesSurviveBeginOfNextSlot)
{
    SCOPED_TRACE("builder begin(S+1) must not drop slot S staging; commit_slot(S) still launches");

    RecordingGpuTbCudaOps* ops = nullptr;
    auto copy = make_recording_gpu_tb(std::chrono::nanoseconds{GPU_TB_TEST_SLEEP_OFFSET_NS}, ops);
    uint8_t                dst_s{}, src_s{};
    uint8_t                dst_n{}, src_n{};
    constexpr std::size_t  SLOT_S_BYTES{8};
    constexpr std::size_t  SLOT_N_BYTES{16};
    copy->begin(1);
    copy->stage(&dst_s, &src_s, SLOT_S_BYTES);
    copy->begin(2);
    copy->stage(&dst_n, &src_n, SLOT_N_BYTES);
    EXPECT_TRUE(ops->copies.empty()) << "staging only; no launch until commit_slot";

    ops->now_ns = GPU_TB_TEST_T0_NS;
    copy->commit_slot(1, /*t0=*/GPU_TB_TEST_T0_NS);
    ASSERT_EQ(ops->copies.size(), 1U);
    EXPECT_EQ(ops->copies[0].dst, static_cast<void*>(&dst_s));
    EXPECT_EQ(ops->copies[0].n, SLOT_S_BYTES);
    EXPECT_EQ(ops->slept_ns, GPU_TB_TEST_SLEEP_OFFSET_NS)
        << "Mode B sleep belongs on commit_slot (worker), not begin";

    copy->commit_slot(2, /*t0=*/GPU_TB_TEST_T0_NS);
    ASSERT_EQ(ops->copies.size(), 1U) << "memcpyReset at next commit; only slot 2 remains recorded";
    EXPECT_EQ(ops->copies[0].dst, static_cast<void*>(&dst_n));
    EXPECT_EQ(ops->copies[0].n, SLOT_N_BYTES);
}

TEST(GpuDataTbLaunch, BuilderRingReuseBeforeCacheSweep)
{
    SCOPED_TRACE("builder wait_idle -> GPU_DATA sweep gate -> begin, per ring occupancy");

    enum class Occupancy : uint8_t
    {
        Idle,                //!< No copies on the ring.
        StagedUnlaunched,    //!< stage() only; no event recorded.
        H2dComplete,         //!< commit() with event already done.
        H2dInFlight,         //!< commit() then force event incomplete.
        H2dInFlightSyncFail, //!< in flight and eventSynchronize fails.
    };
    struct Case
    {
        const char* name;
        Occupancy   occupancy;
        int         expect_sync;
        bool        expect_wait_ok;
        bool        expect_sweep_gpu_data;
        bool        expect_begin_resets;
    };
    const Case kCases[] = {
        {"idle ring: poll only, sweep may release", Occupancy::Idle, 0, true, true, true},
        {"staged never launched: no GPU write, sweep may release", Occupancy::StagedUnlaunched, 0,
         true, true, true},
        {"H2D complete: poll only, sweep may release", Occupancy::H2dComplete, 0, true, true, true},
        {"H2D in flight: synchronize, then sweep may release", Occupancy::H2dInFlight, 1, true, true,
         true},
        {"H2D in flight and sync fails: withhold GPU_DATA, do not reset ring",
         Occupancy::H2dInFlightSyncFail, 1, false, false, false},
    };

    for(const Case& c : kCases)
    {
        SCOPED_TRACE(c.name);
        RecordingGpuTbCudaOps* ops = nullptr;
        auto                   copy = make_recording_gpu_tb(std::nullopt, ops);
        uint8_t                dst{}, src{};
        const uint16_t         slot = 1;
        const int              ring = static_cast<int>(static_cast<unsigned>(slot) %
                                            static_cast<unsigned>(GPU_TB_RING_SIZE));

        copy->begin(slot);
        if(c.occupancy != Occupancy::Idle)
        {
            copy->stage(&dst, &src, 1);
        }
        if(c.occupancy == Occupancy::H2dComplete || c.occupancy == Occupancy::H2dInFlight ||
           c.occupancy == Occupancy::H2dInFlightSyncFail)
        {
            copy->commit(std::nullopt);
            ASSERT_FALSE(ops->copies.empty()) << c.name;
        }
        if(c.occupancy == Occupancy::H2dInFlight || c.occupancy == Occupancy::H2dInFlightSyncFail)
        {
            ops->force_event_complete(ring, false);
        }
        ops->event_sync_ok    = (c.occupancy != Occupancy::H2dInFlightSyncFail);
        ops->event_sync_count = 0;

        const bool wait_ok = copy->wait_idle(slot);
        EXPECT_EQ(wait_ok, c.expect_wait_ok) << c.name;
        EXPECT_EQ(ops->event_sync_count, c.expect_sync) << c.name;
        EXPECT_EQ(gpu_tb_allow_cache_sweep_release(/*gpu_data_path_active=*/true, wait_ok),
                  c.expect_sweep_gpu_data)
            << c.name;
        EXPECT_TRUE(gpu_tb_allow_cache_sweep_release(/*gpu_data_path_active=*/false, wait_ok))
            << "CPU FAPI cache entries are not H2D destinations";
        EXPECT_EQ(gpu_tb_skip_h2d_publish(wait_ok), !c.expect_wait_ok) << c.name;

        if(c.expect_begin_resets)
        {
            copy->begin(slot);
            EXPECT_TRUE(copy->query(slot)) << "after reset, empty ring is idle";
        }
        else
        {
            EXPECT_FALSE(copy->query(slot)) << "failed wait must not wipe an in-flight ring";
        }
    }
}

TEST(GpuDataTbLaunch, WaitIdleFail_AbandonOccupancyWithoutSchedReset)
{
    SCOPED_TRACE("wait_idle fail: skip H2D publish; zero counts; keep GPU_DATA descriptors");

    EXPECT_TRUE(gpu_tb_skip_h2d_publish(false));
    EXPECT_FALSE(gpu_tb_skip_h2d_publish(true));

    int32_t build = 4;
    int32_t sent  = 3;
    bool    resp  = true;
    gpu_tb_clear_sched_counts_keep_gpu_data(build, sent, resp);
    EXPECT_EQ(build, 0);
    EXPECT_EQ(sent, 0);
    EXPECT_FALSE(resp);
}

TEST(GpuDataTbLaunch, StageOverflow_StickyDropBlocksQuery)
{
    SCOPED_TRACE("fapi_tb_loc=3 GpuTbCopy staging overflow keeps slot dropped");

    RecordingGpuTbCudaOps* ops = nullptr;
    auto                   copy = make_recording_gpu_tb(std::nullopt, ops);
    uint8_t                dst{}, src{};
    copy->begin(1);
    for(std::size_t i = 0; i < GPU_TB_MAX_STAGED; ++i)
    {
        copy->stage(&dst, &src, 1);
    }
    copy->stage(&dst, &src, 1); // overflow
    copy->commit(std::nullopt);
    EXPECT_FALSE(copy->query(1)) << "overflow must sticky-fail query for the slot";
}

TEST(GpuDataTbLaunch, ModeB_PlanSleepAndSkip_NoWallClock)
{
    SCOPED_TRACE("plan_gpu_tb_launch / Mode B sleep injected via CUDA seam clock");

    const auto offset = std::chrono::nanoseconds{GPU_TB_TEST_SLEEP_OFFSET_NS};
    {
        const auto plan =
            plan_gpu_tb_launch(offset, /*t0=*/GPU_TB_TEST_T0_NS, /*now=*/GPU_TB_TEST_T0_NS);
        EXPECT_EQ(plan.action, GpuTbLaunchAction::Launch);
        EXPECT_EQ(plan.sleep_ns, GPU_TB_TEST_SLEEP_OFFSET_NS);
    }
    {
        const auto plan = plan_gpu_tb_launch(std::chrono::nanoseconds{GPU_TB_SLOT_TIME_BOUNDARY_NS},
                                             GPU_TB_TEST_T0_NS, GPU_TB_TEST_T0_NS);
        EXPECT_EQ(plan.action, GpuTbLaunchAction::Skip);
    }
    {
        // Offset still in-window, but now_ns is already at the slot deadline.
        const auto plan = plan_gpu_tb_launch(offset, /*t0=*/GPU_TB_TEST_T0_NS,
                                             /*now=*/GPU_TB_TEST_T0_NS + GPU_TB_SLOT_TIME_BOUNDARY_NS);
        EXPECT_EQ(plan.action, GpuTbLaunchAction::Skip);
        EXPECT_EQ(plan.sleep_ns, 0);
    }

    RecordingGpuTbCudaOps* ops = nullptr;
    auto                   copy = make_recording_gpu_tb(offset, ops);
    uint8_t                dst{}, src{};
    constexpr std::size_t  TB_BYTES{4};
    ops->now_ns = GPU_TB_TEST_T0_NS;
    copy->begin(2);
    copy->stage(&dst, &src, TB_BYTES);
    copy->commit(/*t0=*/GPU_TB_TEST_T0_NS);
    EXPECT_EQ(ops->slept_ns, GPU_TB_TEST_SLEEP_OFFSET_NS) << "Mode B must sleep via ops, not nanosleep";
    ASSERT_EQ(ops->copies.size(), 1U);
}

TEST(GpuDataTbLaunch, ProductionSendGateUsesAllowHelper)
{
    SCOPED_TRACE("TX_DATA send gate: allow only when GPU path is idle or query succeeded");

    EXPECT_TRUE(gpu_tb_allow_tx_data_send(/*gpu_data_path_active=*/false, /*gpu_query_ok=*/false));
    EXPECT_TRUE(gpu_tb_allow_tx_data_send(false, true));
    EXPECT_TRUE(gpu_tb_allow_tx_data_send(true, true));
    EXPECT_FALSE(gpu_tb_allow_tx_data_send(true, false));
    EXPECT_FALSE(gpu_tb_release_on_send_gate_fail())
        << "gate-fail must not recycle GPU_DATA while H2D may be in flight";
}

/**
 * GoogleTest entry for GpuDataTb suites.
 * @param[in] argc Argument count.
 * @param[in] argv Argument vector.
 * @return GoogleTest runner exit status.
 */
int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
