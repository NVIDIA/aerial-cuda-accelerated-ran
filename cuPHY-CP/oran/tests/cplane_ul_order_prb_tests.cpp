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

#include <cstdint>

#include <gtest/gtest.h>

#include "oran/cplane_generator.hpp"
#include "oran/cplane_types.hpp"

namespace {

using aerial::oran::ChannelType;
using aerial::oran::CPlaneSlotData;
using aerial::oran::OranCPlaneMsgInfo;
using aerial::oran::OranCPlaneSectionInfo;
using aerial::oran::summarize_ul_order_prbs;

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-type-union-access)

// One section type 1 message. Named fields keep the four numbers from being swapped.
struct St1 final {
    std::uint8_t start_symbol{};
    std::uint8_t num_symbol{};
    std::uint8_t num_prbc{};
    std::uint64_t port_mask{};
};

void add_st1(CPlaneSlotData &slot, const ChannelType channel, const St1 &st1) {
    OranCPlaneSectionInfo section{};
    section.sect_1.symInc = 0;
    section.sect_1.numPrbc = st1.num_prbc;
    section.sect_1.numSymbol = st1.num_symbol;

    OranCPlaneMsgInfo info{};
    info.channel_type = channel;
    info.port_mask = st1.port_mask;
    info.section_pool_offset = static_cast<std::uint32_t>(slot.sections.size());
    info.num_sections = 1;
    info.section_common_hdr.sect_1_common_hdr.radioAppHdr.startSymbolId = st1.start_symbol;

    slot.sections.push_back(section);
    slot.msg_infos.push_back(info);
}

TEST(UlOrderPrbSummary, CountsMergedPuschAndPucchOnly) {
    CPlaneSlotData slot;
    // 0606 after the C-plane merge: 225 PRBs, 14 symbols, 4 flows.
    add_st1(slot,
            ChannelType::Pusch,
            {.start_symbol = 0, .num_symbol = 14, .num_prbc = 225, .port_mask = 0xF});
    add_st1(slot,
            ChannelType::Pucch,
            {.start_symbol = 13, .num_symbol = 1, .num_prbc = 2, .port_mask = 0x1});
    add_st1(slot,
            ChannelType::Prach,
            {.start_symbol = 0, .num_symbol = 14, .num_prbc = 72, .port_mask = 0xF});
    // Ignored by the counter. numPrbc is 8 bits, so this value has to fit.
    add_st1(slot,
            ChannelType::Srs,
            {.start_symbol = 13, .num_symbol = 1, .num_prbc = 12, .port_mask = 0xF});
    add_st1(slot,
            ChannelType::PuschUlpi,
            {.start_symbol = 0, .num_symbol = 14, .num_prbc = 50, .port_mask = 0xF});
    add_st1(slot,
            ChannelType::Pusch,
            {.start_symbol = 0, .num_symbol = 1, .num_prbc = 10, .port_mask = 0});

    const auto summary = summarize_ul_order_prbs(slot, 273);
    for (std::uint32_t sym = 0; sym < 13; ++sym) {
        EXPECT_EQ(summary.pusch_prbs_per_sym.at(sym), 900U);
        EXPECT_EQ(summary.pucch_prbs_per_sym.at(sym), 0U);
    }
    EXPECT_EQ(summary.pusch_prbs_per_sym[13], 900U);
    EXPECT_EQ(summary.pucch_prbs_per_sym[13], 2U);
}

TEST(UlOrderPrbSummary, NumPrbcZeroUsesBandwidthAndClampsSymbols) {
    CPlaneSlotData slot;
    add_st1(slot,
            ChannelType::Pusch,
            {.start_symbol = 12, .num_symbol = 5, .num_prbc = 0, .port_mask = 0x1});

    const auto summary = summarize_ul_order_prbs(slot, 273);
    EXPECT_EQ(summary.pusch_prbs_per_sym[11], 0U);
    EXPECT_EQ(summary.pusch_prbs_per_sym[12], 273U);
    EXPECT_EQ(summary.pusch_prbs_per_sym[13], 273U);
}

TEST(UlOrderPrbSummary, SumsSectionsInsteadOfMergingThem) {
    CPlaneSlotData slot;
    add_st1(slot,
            ChannelType::Pusch,
            {.start_symbol = 0, .num_symbol = 1, .num_prbc = 10, .port_mask = 0x1});
    add_st1(slot,
            ChannelType::Pusch,
            {.start_symbol = 0, .num_symbol = 1, .num_prbc = 10, .port_mask = 0x1});

    const auto summary = summarize_ul_order_prbs(slot, 273);
    EXPECT_EQ(summary.pusch_prbs_per_sym[0], 20U);
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-type-union-access)

} // namespace
