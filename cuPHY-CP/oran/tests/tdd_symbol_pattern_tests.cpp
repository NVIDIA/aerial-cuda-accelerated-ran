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

#include <cstddef>
#include <cstdint>
#include <initializer_list>

#include <gtest/gtest.h>

#include "oran/cplane_generator.hpp"
#include "oran/cplane_types.hpp"

namespace {

using aerial::oran::RuSectionMode;
using aerial::oran::section_span_for_ru;
using aerial::oran::section_span_for_slot;
using aerial::oran::SectionDirection;
using aerial::oran::SingleSectionSpan;
using aerial::oran::TddSlotSymbols;
using aerial::oran::TddSymbolPattern;

constexpr std::uint8_t FULL_SLOT = 14;

TddSymbolPattern pattern_with(std::initializer_list<TddSlotSymbols> rows) {
    TddSymbolPattern pattern;
    pattern.slot_count = static_cast<std::uint16_t>(rows.size());
    std::size_t index = 0;
    for (const auto &row : rows) {
        pattern.slots.at(index) = row;
        ++index;
    }
    return pattern;
}

TEST(TddSymbolPattern, EmptyPatternKeepsDlFapiTimingAndUlFullSlot) {
    const TddSymbolPattern empty;
    const SingleSectionSpan dl = section_span_for_slot(empty, 3, SectionDirection::Downlink);
    const SingleSectionSpan ul = section_span_for_slot(empty, 3, SectionDirection::Uplink);
    EXPECT_EQ(dl.start_symbol, 0);
    EXPECT_EQ(dl.num_symbols, 0);
    EXPECT_EQ(ul.start_symbol, 0);
    EXPECT_EQ(ul.num_symbols, FULL_SLOT);
}

TEST(TddSymbolPattern, DownlinkOnlyRow) {
    const auto pattern = pattern_with({
            {.dl_start = 0, .dl_symbols = FULL_SLOT, .ul_start = -1, .ul_symbols = 0},
    });
    const SingleSectionSpan dl = section_span_for_slot(pattern, 0, SectionDirection::Downlink);
    const SingleSectionSpan ul = section_span_for_slot(pattern, 0, SectionDirection::Uplink);
    EXPECT_EQ(dl.start_symbol, 0);
    EXPECT_EQ(dl.num_symbols, FULL_SLOT);
    // Legacy UL cast: a -1 start becomes 255, and a zero count becomes a full slot.
    EXPECT_EQ(ul.start_symbol, 255);
    EXPECT_EQ(ul.num_symbols, FULL_SLOT);
}

TEST(TddSymbolPattern, UplinkOnlyRowKeepsDlOnFapiTiming) {
    const auto pattern = pattern_with({
            {.dl_start = -1, .dl_symbols = 0, .ul_start = 0, .ul_symbols = FULL_SLOT},
    });
    const SingleSectionSpan dl = section_span_for_slot(pattern, 0, SectionDirection::Downlink);
    const SingleSectionSpan ul = section_span_for_slot(pattern, 0, SectionDirection::Uplink);
    EXPECT_EQ(dl.start_symbol, 0);
    EXPECT_EQ(dl.num_symbols, 0);
    EXPECT_EQ(ul.start_symbol, 0);
    EXPECT_EQ(ul.num_symbols, FULL_SLOT);
}

TEST(TddSymbolPattern, MixedRowsAndModuloWrap) {
    const auto pattern = pattern_with({
            {.dl_start = 0, .dl_symbols = FULL_SLOT, .ul_start = -1, .ul_symbols = 0},
            {.dl_start = 2, .dl_symbols = 10, .ul_start = 12, .ul_symbols = 2},
    });
    const SingleSectionSpan dl0 = section_span_for_slot(pattern, 0, SectionDirection::Downlink);
    const SingleSectionSpan dl1 = section_span_for_slot(pattern, 1, SectionDirection::Downlink);
    const SingleSectionSpan dl_wrap = section_span_for_slot(pattern, 2, SectionDirection::Downlink);
    const SingleSectionSpan ul1 = section_span_for_slot(pattern, 1, SectionDirection::Uplink);
    EXPECT_EQ(dl0.start_symbol, 0);
    EXPECT_EQ(dl0.num_symbols, FULL_SLOT);
    EXPECT_EQ(dl1.start_symbol, 2);
    EXPECT_EQ(dl1.num_symbols, 10);
    EXPECT_EQ(dl_wrap.start_symbol, dl0.start_symbol);
    EXPECT_EQ(dl_wrap.num_symbols, dl0.num_symbols);
    EXPECT_EQ(ul1.start_symbol, 12);
    EXPECT_EQ(ul1.num_symbols, 2);
}

TEST(TddSymbolPattern, MultiSectionIgnoresThePattern) {
    const auto pattern = pattern_with({
            {.dl_start = 0, .dl_symbols = FULL_SLOT, .ul_start = 0, .ul_symbols = FULL_SLOT},
    });
    const SingleSectionSpan dl = section_span_for_ru(
            RuSectionMode::MultiSection, pattern, 0, SectionDirection::Downlink);
    const SingleSectionSpan ul =
            section_span_for_ru(RuSectionMode::MultiSection, pattern, 0, SectionDirection::Uplink);
    EXPECT_EQ(dl.num_symbols, 0);
    EXPECT_EQ(ul.num_symbols, 0);
    const SingleSectionSpan single = section_span_for_ru(
            RuSectionMode::SingleSection, pattern, 0, SectionDirection::Downlink);
    EXPECT_EQ(single.num_symbols, FULL_SLOT);
}

TEST(TddSymbolPattern, CountPastThePatternIsEmpty) {
    TddSymbolPattern pattern;
    pattern.slot_count = static_cast<std::uint16_t>(TddSymbolPattern::MAX_SLOTS + 1);
    pattern.slots[0] = {.dl_start = 0, .dl_symbols = FULL_SLOT, .ul_start = 0, .ul_symbols = 4};
    const SingleSectionSpan dl = section_span_for_slot(pattern, 0, SectionDirection::Downlink);
    const SingleSectionSpan ul = section_span_for_slot(pattern, 0, SectionDirection::Uplink);
    EXPECT_EQ(dl.num_symbols, 0);
    EXPECT_EQ(ul.start_symbol, 0);
    EXPECT_EQ(ul.num_symbols, FULL_SLOT);
}

} // namespace
