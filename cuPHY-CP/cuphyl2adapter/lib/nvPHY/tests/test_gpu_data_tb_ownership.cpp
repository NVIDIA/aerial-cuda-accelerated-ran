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

/**
 * GpuDataTbOwnership / GpuDataTbMode — opt-in GPU_DATA path.
 * Hosted before ENABLE_FAPI_STORE_REPLAY so default CI builds it.
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <fstream>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

#include "cuphydriver_api.hpp"
#include "nv_fapi_message_storage.hpp"
#include "nv_phy_driver_proxy.hpp"
#include "nv_phy_mac_transport.hpp"
#include "release_counting_transports.hpp"
#include "scf_5g_fapi.h"

namespace
{

/**
 * Build a TX_DATA.req descriptor on the NVIPC GPU_DATA pool.
 * @param[in] cell_id PHY cell identity (defaults to 0).
 * @return Descriptor with @c SCF_FAPI_TX_DATA_REQUEST and @c NV_IPC_MEMPOOL_GPU_DATA.
 */
nv::phy_mac_msg_desc make_tx_data_msg(uint16_t cell_id = 0)
{
    nv::phy_mac_msg_desc msg{};
    msg.msg_id    = SCF_FAPI_TX_DATA_REQUEST;
    msg.cell_id   = cell_id;
    msg.data_pool = NV_IPC_MEMPOOL_GPU_DATA;
    return msg;
}

/**
 * Strip C/C++ comments so structural regex cannot match commented-out code.
 * @param[in] src Source text to scan.
 * @return @p src with comments removed; string/char literals and newlines preserved.
 */
std::string strip_comments(const std::string& src)
{
    std::string out;
    out.reserve(src.size());
    enum class State
    {
        Code,
        LineComment,
        BlockComment,
        StringLit,
        CharLit,
    };
    State st = State::Code;
    for(std::size_t i = 0; i < src.size(); ++i)
    {
        const char c = src[i];
        const char n = (i + 1 < src.size()) ? src[i + 1] : '\0';
        switch(st)
        {
        case State::Code:
            if(c == '/' && n == '/')
            {
                st = State::LineComment;
                ++i;
            }
            else if(c == '/' && n == '*')
            {
                st = State::BlockComment;
                ++i;
            }
            else if(c == '"')
            {
                st = State::StringLit;
                out += c;
            }
            else if(c == '\'')
            {
                st = State::CharLit;
                out += c;
            }
            else
            {
                out += c;
            }
            break;
        case State::LineComment:
            if(c == '\n')
            {
                st = State::Code;
                out += c;
            }
            break;
        case State::BlockComment:
            if(c == '*' && n == '/')
            {
                st = State::Code;
                ++i;
            }
            else if(c == '\n')
            {
                out += c;
            }
            break;
        case State::StringLit:
            out += c;
            if(c == '\\' && n != '\0')
            {
                out += n;
                ++i;
            }
            else if(c == '"')
            {
                st = State::Code;
            }
            break;
        case State::CharLit:
            out += c;
            if(c == '\\' && n != '\0')
            {
                out += n;
                ++i;
            }
            else if(c == '\'')
            {
                st = State::Code;
            }
            break;
        }
    }
    return out;
}

/**
 * Load @c nv_phy_slot_dispatch.cpp from @c NVPHY_SRC_DIR and strip comments.
 * @return Comment-stripped source text, or empty if the file cannot be opened.
 */
std::string read_slot_dispatch()
{
#ifndef NVPHY_SRC_DIR
#error "NVPHY_SRC_DIR must be set by CMake (absolute nvPHY source directory)"
#endif
    // Injected from tests/CMakeLists.txt — stable across out-of-tree / ccache layouts.
    const std::vector<std::string> candidates = {
        std::string(NVPHY_SRC_DIR) + "/nv_phy_slot_dispatch.cpp",
    };
    for(const auto& path : candidates)
    {
        std::ifstream in(path, std::ios::binary);
        if(!in.is_open())
        {
            continue;
        }
        std::ostringstream ss;
        ss << in.rdbuf();
        return strip_comments(ss.str());
    }
    ADD_FAILURE() << "could not open nv_phy_slot_dispatch.cpp under NVPHY_SRC_DIR="
                  << NVPHY_SRC_DIR
                  << " (pdsch_tb_source structural guard)";
    return {};
}

} // namespace

using nv::test::CountingReleaseTransport;

// ---------------------------------------------------------------------------
// Standalone make caches PdschTbSource at construction
// ---------------------------------------------------------------------------

TEST(GpuDataTbMode, StandaloneMake_CachesPdschTbSource)
{
    SCOPED_TRACE("pdsch_tb_source cached on PHYDriverProxy");
    nv::PHYDriverProxy::make(nullptr, 1, PdschTbSource::L2StagedGpuData);
    EXPECT_EQ(nv::PHYDriverProxy::getInstance().l1_pdsch_tb_source(),
              PdschTbSource::L2StagedGpuData);
    const auto capacity = nv::PHYDriverProxy::getInstance().l1_get_pucch_capacity();
    ASSERT_TRUE(capacity.has_value());
    EXPECT_EQ(capacity->nMaxF0UciGrps, 30);
    EXPECT_EQ(capacity->nMaxF1UciGrps, 24);
    EXPECT_EQ(capacity->nMaxF2Ucis, 48);
    EXPECT_EQ(capacity->nMaxF3Ucis, 42);
    EXPECT_EQ(capacity->nMaxF4Ucis, 48);
}

TEST(GpuDataTbMode, StandaloneMake_UsesProcessingCellCountAndPartialOverrides)
{
    // Re-exec for a fresh singleton even when another test already called make().
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(([] {
        slot_command_api::pucch_capacity_overrides overrides;
        overrides.f0_uci_grps = 0;
        overrides.f1_uci_grps = 123;
        nv::PHYDriverProxy::make(nullptr, MAX_CELLS_PER_SLOT + 3,
                                 PdschTbSource::DriverH2D, overrides);
        auto& proxy = nv::PHYDriverProxy::getInstance();
        const auto capacity = proxy.l1_get_pucch_capacity();
        const auto defaults = slot_command_api::default_pucch_capacity(proxy.get_processing_cell_count());
        const bool valid = capacity && proxy.get_processing_cell_count() == MAX_CELLS_PER_SLOT &&
                           capacity->nMaxF0UciGrps == 0 && capacity->nMaxF1UciGrps == 123 &&
                           capacity->nMaxF2Ucis == defaults.nMaxF2Ucis &&
                           capacity->nMaxF3Ucis == defaults.nMaxF3Ucis &&
                           capacity->nMaxF4Ucis == defaults.nMaxF4Ucis;
        std::exit(valid ? 0 : 1);
    }()), ::testing::ExitedWithCode(0), "");
}

TEST(GpuDataTbMode, NullHandleQuery_ReturnsDriverH2D)
{
    SCOPED_TRACE("l1_pdsch_tb_source(nullptr) must return DriverH2D enum (not bool)");
    const PdschTbSource v = l1_pdsch_tb_source(nullptr);
    EXPECT_EQ(v, PdschTbSource::DriverH2D);
}

// ---------------------------------------------------------------------------
// TX_DATA ownership is the same in both PDSCH TB modes: the slot store holds the
// TX_DATA.req (CPU_DATA or GPU_DATA pool) until a later slot reuses the ring entry.
// ---------------------------------------------------------------------------

TEST(GpuDataTbOwnership, SlotLifecycle_ReleasedOnceWhenEntryIsReused)
{
    SCOPED_TRACE("fapi_tb_loc=3: GPU_DATA TX_DATA released at ring-entry reuse");

    static constexpr std::size_t SLOT_STORAGE_CAPACITY = 8;
    static constexpr uint32_t    SLOT_TAG              = 0x0001'0002U;
    static constexpr uint32_t    REUSE_SLOT_TAG        = 0x0001'0006U;
    nv::FapiSlotMessageStorage   store{SLOT_STORAGE_CAPACITY};

    store.reset_for_slot(SLOT_TAG);
    ASSERT_EQ(store.store_message(make_tx_data_msg()), nv::StoreResult::Stored);
    store.unbind();

    CountingReleaseTransport tw{};
    EXPECT_EQ(store.retire_tx_data(REUSE_SLOT_TAG, nv::OwnerTasksDrained{true}, tw),
              nv::TxDataRetireAction::Release);
    EXPECT_EQ(tw.release_count.load(), 1);
    EXPECT_EQ(store.retire_tx_data(REUSE_SLOT_TAG, nv::OwnerTasksDrained{true}, tw), nv::TxDataRetireAction::None);
    EXPECT_EQ(tw.release_count.load(), 1) << "second retire must not free twice";
}

TEST(GpuDataTbOwnership, ProductionReleaseSite_SharedByBothModes)
{
    SCOPED_TRACE("structural: one TX_DATA release site for DriverH2D and L2StagedGpuData");
    const std::string src = read_slot_dispatch();
    ASSERT_FALSE(src.empty());

    // Must not H2D from the msg thread: DriverH2D submits on the L2A PDSCH worker,
    // L2StagedGpuData has its TBs on device already.
    EXPECT_FALSE(std::regex_search(src, std::regex(R"(l1_launch_tb_h2d)")))
        << "slot dispatch must not call l1_launch_tb_h2d "
           "(DriverH2D uses l1_submit_tb_h2d on the PDSCH worker)";

    const auto count = [&src](const char* pattern) {
        const std::regex re(pattern);
        return std::distance(std::sregex_iterator(src.begin(), src.end(), re), std::sregex_iterator());
    };
    EXPECT_EQ(count(R"(\.retire_tx_data\s*\()"), 1)
        << "TX_DATA must be released from exactly one call site (retire_tx_data_locked)";
    EXPECT_EQ(count(R"(release_lane\s*\(\s*(MT|FapiSlotMessageStorage::MsgType)::TX_DATA)"), 0)
        << "no direct TX_DATA lane release may bypass the retire";
}

TEST(GpuDataTbOwnership, StageGpuBranch_StoresMsgBuf)
{
    SCOPED_TRACE("stage_tx_data_h2d GPU branch must stage msg_buf");
    const std::string src = read_slot_dispatch();
    ASSERT_FALSE(src.empty());
    EXPECT_TRUE(std::regex_search(
        src,
        std::regex(
            R"(if\s*\(\s*tb_on_gpu\s*\)[\s\S]*?msg_buf)")))
        << "GPU_DATA stage path must retain msg_buf for the PDSCH merge";
}
