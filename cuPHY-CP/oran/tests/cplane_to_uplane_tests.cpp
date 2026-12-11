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

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <aerial-fh-driver/oran.hpp>
#include <aerial-fh-driver/partial_uplane_slot_info.hpp>

#include <fmt/format.h>
#include <gsl-lite/gsl-lite.hpp>
#include <gtest/gtest.h>
#include <tl/expected.hpp>

#include <cuda/std/array>

#include "fapi_test_helpers.hpp"
#include "oran/bfw_utils.hpp"
#include "oran/cplane_to_uplane.hpp"
#include "oran/cplane_types.hpp"
#include "oran/modcomp_utils.hpp"
#include "oran/oran_errors.hpp"

namespace {

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-type-union-access)

using aerial::oran::ChannelType;
using aerial::oran::CPlaneSlotData;
using aerial::oran::ModCompUplaneConfigEntry;
using aerial::oran::OranCPlaneMsgInfo;
using aerial::oran::OranCPlaneSectionInfo;
using aerial::oran::OranErrc;
using aerial::oran::SectionExtMask;
using aerial::oran::test::reserve_test_slot_data;

using aerial::oran::AttachBacking;
using aerial::oran::PartialUplaneSlotBuffer;

/// Run the conversion and collapse the span to an error_code for tests that
/// only care about success/failure. Tests that need the modcomp entry span
/// call aerial::oran::fill_partial_uplane_from_cplane() directly.
std::error_code
convert(CPlaneSlotData &slot_data,
        const UplaneConversionParams &params,
        PartialUplaneSlotInfo_t &out) {
    auto result = aerial::oran::fill_partial_uplane_from_cplane(slot_data, params, out);
    if (!result) {
        return result.error();
    }
    return {};
}

std::error_code
convert(CPlaneSlotData &slot_data,
        const UplaneConversionParams &params,
        PartialUplaneSlotBuffer &out) {
    return convert(slot_data, params, out.info);
}

/// Mark a section as modulation-compressed by populating modcomp_scaling and
/// ext5_wire. scaling_value_0 is derived from section_idx so per-entry values
/// can be distinguished in assertions.
constexpr std::uint8_t TEST_MODCOMP_CSF_0 = 1;
constexpr std::uint8_t TEST_MODCOMP_CSF_1 = 0;
constexpr std::uint16_t TEST_MODCOMP_RE_MASK_0 = 0x0F0;
constexpr std::uint16_t TEST_MODCOMP_RE_MASK_1 = 0x00F;

void mark_modcomp(
        CPlaneSlotData &slot_data,
        std::size_t section_idx,
        std::uint8_t iq_width,
        std::uint8_t num_sections = 1,
        std::uint8_t csf_0 = TEST_MODCOMP_CSF_0,
        std::uint8_t csf_1 = TEST_MODCOMP_CSF_1,
        std::uint16_t re_mask_0 = TEST_MODCOMP_RE_MASK_0,
        std::uint16_t re_mask_1 = TEST_MODCOMP_RE_MASK_1) {
    auto &section = slot_data.sections.at(section_idx);
    section.ext_mask |= SectionExtMask::Ext5;
    section.modcomp_scaling = OranCPlaneSectionInfo::ModCompScalingInfo{
            .scaling_value_0 = 10.0F + static_cast<float>(section_idx),
            .scaling_value_1 =
                    num_sections == 2
                            ? std::optional<float>{20.0F + static_cast<float>(section_idx)}
                            : std::nullopt,
            .csf_1 = num_sections == 2 ? std::optional<std::uint8_t>{csf_1} : std::nullopt,
            .re_mask_1 = num_sections == 2 ? std::optional<std::uint16_t>{re_mask_1} : std::nullopt,
            .iq_width = iq_width,
            .num_sections = num_sections,
            .qam_order = aerial::oran::QamOrder::Qam256};
    const aerial::oran::ModCompSectionParams ext5_0{
            .re_mask = re_mask_0,
            .scale_offset = static_cast<std::uint16_t>(100 + section_idx),
            .csf = csf_0};
    if (num_sections == 2) {
        const aerial::oran::ModCompSectionParams ext5_1{
                .re_mask = re_mask_1,
                .scale_offset = static_cast<std::uint16_t>(200 + section_idx),
                .csf = csf_1};
        section.ext5_wire.populate(ext5_0, ext5_1);
    } else {
        section.ext5_wire.populate(ext5_0);
    }
}

constexpr std::size_t TEST_PRB_SIZE_UPL = 48;
constexpr std::size_t TEST_PRBS_PER_PKT = 25;
constexpr std::size_t TEST_ORAN_HDR_SIZE = 28;

constexpr uint8_t DEFAULT_FRAME_ID = 10;
constexpr uint8_t DEFAULT_SUBFRAME_ID = 5;
constexpr uint8_t DEFAULT_SLOT_ID = 3;

UplaneConversionParams make_default_params() {
    static constexpr uint64_t CELL_START_TIME_NS = 1'000'000;
    static constexpr uint64_t SYMBOL_DURATION_NS = 71'429;
    static constexpr uint32_t QP_CLOCK_ID = 42;
    static constexpr uint32_t TOTAL_NUM_FLOWS = 4;

    UplaneConversionParams params{};
    params.prb_size_upl = TEST_PRB_SIZE_UPL;
    params.prbs_per_pkt_upl = TEST_PRBS_PER_PKT;
    params.oran_hdr_size = TEST_ORAN_HDR_SIZE;
    params.mtu = 9000;
    params.comm_via_cpu = false;
    params.total_num_flows = TOTAL_NUM_FLOWS;
    params.num_ports = 4;
    params.cell_start_time_ns = CELL_START_TIME_NS;
    params.symbol_duration_ns = SYMBOL_DURATION_NS;
    params.qp_clock_id = QP_CLOCK_ID;

    for (uint16_t i = 0; i < PARTIAL_UPLANE_MAX_FLOWS; ++i) {
        params.dl_eaxcid_list.at(i) = i;
        params.dl_flow_index_map.at(i) = i;
    }
    for (uint32_t sym = 0; sym < 14; ++sym) {
        params.ts.at(sym) = 2'000'000 + sym * 100;
    }
    return params;
}

UplaneConversionParams make_cpu_comm_params() {
    auto params = make_default_params();
    params.comm_via_cpu = true;
    return params;
}

struct SingleSectionConfig final {
    uint16_t start_prbc{};
    uint16_t num_prbc{50};
    uint8_t start_symbol{};
    uint8_t num_symbol{1};
    uint64_t port_mask{0x1};
    uint16_t section_id{1};
    uint8_t rb{};
    uint8_t frame_id{DEFAULT_FRAME_ID};
    uint8_t subframe_id{DEFAULT_SUBFRAME_ID};
    uint8_t slot_id{DEFAULT_SLOT_ID};
    ChannelType channel_type{ChannelType::Pdsch};
};

CPlaneSlotData make_single_section_slot(const SingleSectionConfig &cfg) {
    CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);

    OranCPlaneSectionInfo section{};
    section.sect_1.sectionId = cfg.section_id;
    section.sect_1.startPrbc = cfg.start_prbc;
    section.sect_1.numPrbc = cfg.num_prbc;
    section.sect_1.rb = cfg.rb;
    section.sect_1.numSymbol = cfg.num_symbol;
    section.sect_1.reMask = 0xFFF;
    slot_data.sections.push_back(section);

    OranCPlaneMsgInfo msg{};
    auto &hdr = msg.section_common_hdr.sect_1_common_hdr.radioAppHdr;
    hdr.frameId = cfg.frame_id;
    hdr.subframeId = cfg.subframe_id;
    hdr.slotId = cfg.slot_id;
    hdr.startSymbolId = cfg.start_symbol;
    hdr.sectionType = ORAN_CMSG_SECTION_TYPE_1;
    hdr.dataDirection = DIRECTION_DOWNLINK;
    msg.data_direction = DIRECTION_DOWNLINK;
    msg.channel_type = cfg.channel_type;
    msg.port_mask = cfg.port_mask;
    msg.num_sections = 1;
    msg.section_pool_offset = 0;
    slot_data.msg_infos.push_back(msg);

    return slot_data;
}

struct MultiSectionConfig final {
    struct SectionDef final {
        uint16_t start_prbc{};
        uint16_t num_prbc{50};
        uint16_t section_id{1};
        uint8_t rb{};
        uint8_t num_symbol{1};
        uint8_t sym_inc{};
        bool csirs_of_mux{};
        // Set when production code absorbs this section into an earlier
        // CSI-RS U-plane message. The section is still built; the backing
        // check must not look for a second emitted message.
        bool absorbed_into_prior_csirs{};
    };
    std::vector<SectionDef> section_defs;
    uint8_t start_symbol{};
    uint64_t port_mask{0x1};
    uint8_t frame_id{DEFAULT_FRAME_ID};
    uint8_t subframe_id{DEFAULT_SUBFRAME_ID};
    uint8_t slot_id{DEFAULT_SLOT_ID};
    std::uint8_t message_modcomp_iq_width{};
    ChannelType channel_type{ChannelType::Pdsch};
};

CPlaneSlotData make_multi_section_slot(const MultiSectionConfig &cfg) {
    CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);

    for (const auto &sd : cfg.section_defs) {
        OranCPlaneSectionInfo section{};
        section.sect_1.sectionId = sd.section_id;
        section.sect_1.startPrbc = sd.start_prbc;
        section.sect_1.numPrbc = sd.num_prbc;
        section.sect_1.rb = sd.rb;
        section.sect_1.numSymbol = sd.num_symbol;
        section.sect_1.symInc = sd.sym_inc;
        section.sect_1.reMask = 0xFFF;
        section.csirs_of_multiplex_pdsch_csirs = sd.csirs_of_mux;
        slot_data.sections.push_back(section);
    }

    OranCPlaneMsgInfo msg{};
    auto &hdr = msg.section_common_hdr.sect_1_common_hdr.radioAppHdr;
    hdr.frameId = cfg.frame_id;
    hdr.subframeId = cfg.subframe_id;
    hdr.slotId = cfg.slot_id;
    hdr.startSymbolId = cfg.start_symbol;
    hdr.sectionType = ORAN_CMSG_SECTION_TYPE_1;
    hdr.dataDirection = DIRECTION_DOWNLINK;
    // Internal metadata; DL wire udCompHdr is 0. 0 => per-section width.
    msg.modcomp_iq_width = cfg.message_modcomp_iq_width;
    msg.data_direction = DIRECTION_DOWNLINK;
    msg.channel_type = cfg.channel_type;
    msg.port_mask = cfg.port_mask;
    msg.num_sections = static_cast<uint8_t>(cfg.section_defs.size());
    msg.section_pool_offset = 0;
    slot_data.msg_infos.push_back(msg);

    return slot_data;
}

/// Each MsgDef produces one section + one message in the output CPlaneSlotData
struct MsgDef final {
    uint16_t start_prbc{};
    uint16_t num_prbc{50};
    uint16_t section_id{1};
    uint8_t start_symbol{};
    uint8_t num_symbol{1};
    uint64_t port_mask{0x1};
};

CPlaneSlotData make_multi_msg_slot(const std::vector<MsgDef> &msgs) {
    CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);

    for (uint32_t i = 0; i < msgs.size(); ++i) {
        const auto &md = msgs.at(i);

        OranCPlaneSectionInfo section{};
        section.sect_1.sectionId = md.section_id;
        section.sect_1.startPrbc = md.start_prbc;
        section.sect_1.numPrbc = md.num_prbc;
        section.sect_1.numSymbol = md.num_symbol;
        section.sect_1.reMask = 0xFFF;
        slot_data.sections.push_back(section);

        OranCPlaneMsgInfo msg{};
        auto &hdr = msg.section_common_hdr.sect_1_common_hdr.radioAppHdr;
        hdr.frameId = DEFAULT_FRAME_ID;
        hdr.subframeId = DEFAULT_SUBFRAME_ID;
        hdr.slotId = DEFAULT_SLOT_ID;
        hdr.startSymbolId = md.start_symbol;
        hdr.sectionType = ORAN_CMSG_SECTION_TYPE_1;
        hdr.dataDirection = DIRECTION_DOWNLINK;
        msg.port_mask = md.port_mask;
        msg.num_sections = 1;
        msg.section_pool_offset = i;
        slot_data.msg_infos.push_back(msg);
    }

    return slot_data;
}

uint32_t expected_packed(uint8_t frame, uint8_t subframe, uint8_t slot) {
    return (static_cast<uint32_t>(frame) << 10U) | (static_cast<uint32_t>(subframe) << 6U) |
           static_cast<uint32_t>(slot);
}

uint16_t expected_packets(uint16_t num_prbu) {
    return static_cast<uint16_t>((num_prbu + TEST_PRBS_PER_PKT - 1) / TEST_PRBS_PER_PKT);
}

uint16_t expected_bytes(uint16_t num_prbu) {
    const auto pkts = expected_packets(num_prbu);
    return static_cast<uint16_t>(pkts * TEST_ORAN_HDR_SIZE + num_prbu * TEST_PRB_SIZE_UPL);
}

// ---------------------------------------------------------------------------
// Expected-value builder and comparison
// ---------------------------------------------------------------------------

struct MessageExpectation final {
    uint16_t symbol{};
    uint16_t num_prbu{};
    uint16_t start_prbu{};
    uint16_t section_id{};
    uint16_t rb{};
    uint16_t flow_idx{};
    /// When set, assert num_packets on the matching emitted message.
    std::optional<uint16_t> num_packets = std::nullopt;
};

class ExpectedBuilder final {
    PartialUplaneSlotInfo_t info_{};
    bool cpu_comm_{};
    uint32_t syms_mask_{};

    PartialUplaneSlotInfo_t &info() { return info_; }

public:
    explicit ExpectedBuilder(const UplaneConversionParams &params) {
        info().qp_clock_id = params.qp_clock_id;
        for (uint32_t sym = 0; sym < PARTIAL_UPLANE_SYMBOLS_PER_SLOT; ++sym) {
            gsl_lite::at(info().section_info, sym).ptp_ts =
                    params.cell_start_time_ns + sym * params.symbol_duration_ns;
            gsl_lite::at(info().section_info, sym).ts = params.ts.at(sym);
        }
    }

    ExpectedBuilder &frame(uint8_t frame_id, uint8_t subframe_id, uint8_t slot_id) {
        info().frame_8b_subframe_4b_slot_6b = expected_packed(frame_id, subframe_id, slot_id);
        return *this;
    }

    ExpectedBuilder &enable_cpu_comm(uint32_t total_num_flows) {
        cpu_comm_ = true;
        info().total_num_flows = total_num_flows;
        return *this;
    }

    ExpectedBuilder &message(const MessageExpectation &msg) {
        auto &si = gsl_lite::at(info().section_info, msg.symbol);
        auto &mi = gsl_lite::at(info().message_info, msg.symbol);
        const auto idx = si.num_messages;
        const auto pkts = expected_packets(msg.num_prbu);

        gsl_lite::at(mi.num_prbu, idx) = msg.num_prbu;
        gsl_lite::at(mi.start_prbu, idx) = msg.start_prbu;
        gsl_lite::at(mi.section_id, idx) = msg.section_id;
        gsl_lite::at(mi.rb, idx) = msg.rb;
        gsl_lite::at(mi.flow_index_info, idx) = msg.flow_idx;
        gsl_lite::at(mi.num_packets, idx) = pkts;
        gsl_lite::at(mi.num_bytes, idx) = expected_bytes(msg.num_prbu);

        si.num_messages += 1;
        info().last_sym_with_packets = std::max(info().last_sym_with_packets, msg.symbol);
        syms_mask_ |= (1U << msg.symbol);

        if (cpu_comm_) {
            si.num_packets += pkts;
            info().ttl_pkts += pkts;
        }
        return *this;
    }

    ExpectedBuilder &
    message_range(uint8_t start_sym, uint8_t num_sym, const MessageExpectation &base) {
        for (uint8_t off = 0; off < num_sym; ++off) {
            auto msg = base;
            msg.symbol = static_cast<uint16_t>(start_sym + off);
            message(msg);
        }
        return *this;
    }

    [[nodiscard]] const PartialUplaneSlotInfo_t &build() {
        if (cpu_comm_) {
            info().syms_with_packets = static_cast<uint16_t>(std::popcount(syms_mask_));
            const std::span section_info{info().section_info};
            section_info[0].cumulative_packets = 0;
            for (std::size_t sym = 1; sym < section_info.size(); ++sym) {
                section_info[sym].cumulative_packets = section_info[sym - 1].cumulative_packets +
                                                       section_info[sym - 1].num_packets;
            }
        }
        return info();
    }
};

/// Compare PartialUplaneSlotInfo_t structs (excluding flowInfo_slot).
/// Reports per-field diffs via ADD_FAILURE.
bool expect_partial_uplane_eq(
        const PartialUplaneSlotInfo_t &actual, const PartialUplaneSlotInfo_t &expected) {
    bool ok = true;

    auto check = [&ok](auto act, auto exp, std::string_view field) {
        if (act != exp) {
            ADD_FAILURE() << field << ": actual=" << act << " expected=" << exp;
            ok = false;
        }
    };

    check(actual.frame_8b_subframe_4b_slot_6b,
          expected.frame_8b_subframe_4b_slot_6b,
          "frame_8b_subframe_4b_slot_6b");
    check(actual.qp_clock_id, expected.qp_clock_id, "qp_clock_id");
    check(actual.ttl_pkts, expected.ttl_pkts, "ttl_pkts");
    check(actual.total_num_flows, expected.total_num_flows, "total_num_flows");
    check(actual.syms_with_packets, expected.syms_with_packets, "syms_with_packets");
    check(actual.last_sym_with_packets, expected.last_sym_with_packets, "last_sym_with_packets");

    for (uint32_t sym = 0; sym < PARTIAL_UPLANE_SYMBOLS_PER_SLOT; ++sym) {
        const auto &asi = gsl_lite::at(actual.section_info, sym);
        const auto &esi = gsl_lite::at(expected.section_info, sym);

        check(asi.wci, esi.wci, fmt::format("section_info[{}].wci", sym));
        check(asi.num_messages,
              esi.num_messages,
              fmt::format("section_info[{}].num_messages", sym));
        check(asi.ptp_ts, esi.ptp_ts, fmt::format("section_info[{}].ptp_ts", sym));
        check(asi.ts, esi.ts, fmt::format("section_info[{}].ts", sym));
        check(asi.num_packets, esi.num_packets, fmt::format("section_info[{}].num_packets", sym));
        check(asi.cumulative_packets,
              esi.cumulative_packets,
              fmt::format("section_info[{}].cumulative_packets", sym));

        const auto &ami = gsl_lite::at(actual.message_info, sym);
        const auto &emi = gsl_lite::at(expected.message_info, sym);

        const auto num_msgs = std::max(asi.num_messages, esi.num_messages);
        for (uint16_t m = 0; m < num_msgs; ++m) {
            auto mf = [sym, m](std::string_view f) {
                return fmt::format("message_info[{}][{}].{}", sym, m, f);
            };
            check(gsl_lite::at(ami.num_prbu, m), gsl_lite::at(emi.num_prbu, m), mf("num_prbu"));
            check(gsl_lite::at(ami.start_prbu, m),
                  gsl_lite::at(emi.start_prbu, m),
                  mf("start_prbu"));
            check(gsl_lite::at(ami.section_id, m),
                  gsl_lite::at(emi.section_id, m),
                  mf("section_id"));
            check(gsl_lite::at(ami.rb, m), gsl_lite::at(emi.rb, m), mf("rb"));
            check(gsl_lite::at(ami.num_packets, m),
                  gsl_lite::at(emi.num_packets, m),
                  mf("num_packets"));
            check(gsl_lite::at(ami.num_bytes, m), gsl_lite::at(emi.num_bytes, m), mf("num_bytes"));
            check(gsl_lite::at(ami.flow_index_info, m),
                  gsl_lite::at(emi.flow_index_info, m),
                  mf("flow_index_info"));
        }
    }

    return ok;
}

bool expect_partial_uplane_eq(
        const PartialUplaneSlotBuffer &actual, const PartialUplaneSlotInfo_t &expected) {
    return expect_partial_uplane_eq(actual.info, expected);
}

TEST(CPlaneToUPlane, InitAndFramePacking) {
    struct Case final {
        std::string_view label;
        bool empty{};
        uint8_t frame_id{};
        uint8_t subframe_id{};
        uint8_t slot_id{};
    };

    const std::array test_cases{
            Case{"empty slot", true, 0, 0, 0},
            Case{"zero", false, 0, 0, 0},
            Case{"basic", false, 10, 5, 3},
            Case{"max frame", false, 255, 9, 63},
            Case{"max subframe", false, 0, 9, 0},
            Case{"max slot", false, 0, 0, 63},
    };

    const auto params = make_default_params();

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.label);

        CPlaneSlotData slot_data;
        if (!tc.empty) {
            slot_data = make_single_section_slot({
                    .start_prbc = 0,
                    .num_prbc = 50,
                    .start_symbol = 0,
                    .num_symbol = 1,
                    .port_mask = 0x1,
                    .section_id = 1,
                    .rb = 0,
                    .frame_id = tc.frame_id,
                    .subframe_id = tc.subframe_id,
                    .slot_id = tc.slot_id,
            });
        }

        auto builder = ExpectedBuilder(params);
        if (!tc.empty) {
            builder.frame(tc.frame_id, tc.subframe_id, tc.slot_id)
                    .message({.num_prbu = 50, .section_id = 1, .num_packets = std::nullopt});
        }

        PartialUplaneSlotBuffer out;
        const auto ec = convert(slot_data, params, out);
        ASSERT_FALSE(ec) << ec.message();
        EXPECT_TRUE(expect_partial_uplane_eq(out, builder.build()));
    }
}

TEST(CPlaneToUPlane, SingleSectionSinglePort) {
    struct Case final {
        std::string_view label;
        uint16_t start_prbc{};
        uint16_t num_prbc_raw{};
        uint8_t start_sym{};
        uint8_t num_sym{};
        uint8_t rb{};
        uint16_t expected_num_prbu{};
    };

    const std::array test_cases{
            Case{"50 PRBs sym 0", 0, 50, 0, 1, 0, 50},
            Case{"25 PRBs sym 5", 10, 25, 5, 1, 0, 25},
            Case{"26 PRBs", 0, 26, 0, 1, 0, 26},
            Case{"1 PRB", 100, 1, 0, 1, 0, 1},
            Case{"numPrbc=0 -> 256", 0, 0, 0, 1, 0, 256},
            Case{"sym 13 (last)", 0, 50, 13, 1, 0, 50},
            Case{"rb=1 (every other)", 0, 50, 0, 1, 1, 50},
    };

    const auto params = make_default_params();

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.label);

        auto slot_data = make_single_section_slot({
                .start_prbc = tc.start_prbc,
                .num_prbc = tc.num_prbc_raw,
                .start_symbol = tc.start_sym,
                .num_symbol = tc.num_sym,
                .port_mask = 0x1,
                .section_id = 1,
                .rb = tc.rb,
        });

        const auto expected = ExpectedBuilder(params)
                                      .frame(DEFAULT_FRAME_ID, DEFAULT_SUBFRAME_ID, DEFAULT_SLOT_ID)
                                      .message(
                                              {.symbol = tc.start_sym,
                                               .num_prbu = tc.expected_num_prbu,
                                               .start_prbu = tc.start_prbc,
                                               .section_id = 1,
                                               .rb = tc.rb,
                                               .num_packets = std::nullopt})
                                      .build();

        PartialUplaneSlotBuffer out;
        const auto ec = convert(slot_data, params, out);
        ASSERT_FALSE(ec) << ec.message();
        EXPECT_TRUE(expect_partial_uplane_eq(out, expected));
    }
}

TEST(CPlaneToUPlane, MultiSymbolExpansion) {
    struct Case final {
        std::string_view label;
        uint8_t start_sym{};
        uint8_t num_symbol{};
    };

    const std::array test_cases{
            Case{"all 14 symbols", 0, 14},
            Case{"sym 2-4", 2, 3},
            Case{"sym 10-13", 10, 4},
            Case{"single sym 7", 7, 1},
    };

    const auto params = make_default_params();

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.label);

        auto slot_data = make_single_section_slot({
                .num_prbc = 50,
                .start_symbol = tc.start_sym,
                .num_symbol = tc.num_symbol,
        });

        const auto expected =
                ExpectedBuilder(params)
                        .frame(DEFAULT_FRAME_ID, DEFAULT_SUBFRAME_ID, DEFAULT_SLOT_ID)
                        .message_range(
                                tc.start_sym,
                                tc.num_symbol,
                                {.num_prbu = 50, .section_id = 1, .num_packets = std::nullopt})
                        .build();

        PartialUplaneSlotBuffer out;
        const auto ec = convert(slot_data, params, out);
        ASSERT_FALSE(ec) << ec.message();
        EXPECT_TRUE(expect_partial_uplane_eq(out, expected));
    }
}

TEST(CPlaneToUPlane, PortMaskExpansion) {
    struct Case final {
        std::string_view label;
        uint64_t port_mask{};
        std::vector<uint16_t> expected_flow_indices;
    };

    const std::array test_cases{
            Case{"1 port (0x1)", 0x1, {0}},
            Case{"2 ports (0x3)", 0x3, {0, 1}},
            Case{"4 ports (0xF)", 0xF, {0, 1, 2, 3}},
            Case{"ports 1,3 (0xA)", 0xA, {1, 3}},
            Case{"port 2 only (0x4)", 0x4, {2}},
            Case{"port 3 only (0x8)", 0x8, {3}},
    };

    const auto params = make_default_params();

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.label);

        auto slot_data = make_single_section_slot({
                .num_prbc = 50,
                .start_symbol = 0,
                .num_symbol = 1,
                .port_mask = tc.port_mask,
        });

        auto builder = ExpectedBuilder(params).frame(
                DEFAULT_FRAME_ID, DEFAULT_SUBFRAME_ID, DEFAULT_SLOT_ID);
        for (const auto flow_idx : tc.expected_flow_indices) {
            builder.message(
                    {.num_prbu = 50,
                     .section_id = 1,
                     .flow_idx = flow_idx,
                     .num_packets = std::nullopt});
        }

        PartialUplaneSlotBuffer out;
        const auto ec = convert(slot_data, params, out);
        ASSERT_FALSE(ec) << ec.message();
        EXPECT_TRUE(expect_partial_uplane_eq(out, builder.build()));
    }
}

/// Per-row modcomp config entry fields checked when the corresponding optional is set.
struct ExpectedModCompEntry final {
    std::uint16_t flow_index{};
    std::uint16_t symbol_id{};
    std::uint16_t num_prbu{};
    std::uint16_t start_prbu{};
    std::uint8_t iq_width{};
    std::optional<std::uint8_t> csf_0 = std::nullopt;
    std::optional<std::uint8_t> csf_1 = std::nullopt;
    std::optional<std::uint8_t> rb = std::nullopt;
    std::optional<std::uint16_t> re_mask_0 = std::nullopt;
    std::optional<std::uint16_t> re_mask_1 = std::nullopt;
    std::optional<float> scaling_0 = std::nullopt;
    std::optional<float> scaling_1 = std::nullopt;
};

/// Per-section mark_modcomp() parameters; defaults match TEST_MODCOMP_* constants.
struct ModcompMarkConfig final {
    std::uint8_t num_sections{1};
    std::uint8_t csf_0{TEST_MODCOMP_CSF_0};
    std::uint8_t csf_1{TEST_MODCOMP_CSF_1};
    std::uint16_t re_mask_0{TEST_MODCOMP_RE_MASK_0};
    std::uint16_t re_mask_1{TEST_MODCOMP_RE_MASK_1};
};

/// Simulate fapi_to_cplane mux fold: copy CSI-RS group-1 into PDSCH modcomp_scaling.
struct MuxFoldGpuMetadata final {
    std::size_t pdsch_section_idx{};
    float scaling_value_1{};
    std::uint8_t csf_1{};
    std::uint16_t re_mask_1{};
};

/// Table row for MultipleSectionsAndMessages. A row is modcomp-enabled when
/// any element of modcomp_iq_widths is non-zero; in that case packetization
/// derives from iq_width * 3 and the test MTU rather than the uncompressed
/// params.prb_size_upl / prbs_per_pkt_upl.
struct SectionCase final {
    std::string_view description;
    std::vector<MultiSectionConfig::SectionDef> section_defs;
    std::uint8_t start_symbol{};
    std::uint64_t port_mask{0x1};
    std::vector<MessageExpectation> expected_msgs;
    /// Per-section IQ width; 0 = not modcomp. Empty = no modcomp at all.
    std::vector<std::uint8_t> modcomp_iq_widths{}; // NOLINT(readability-redundant-member-init)
    /// Optional C-plane message max IQ width (live FAPI sets this to the
    /// max across sections). U-plane packetization still uses each
    /// section's own Ext5 width.
    std::uint8_t message_modcomp_iq_width{};
    std::vector<ExpectedModCompEntry>
            expected_entries{}; // NOLINT(readability-redundant-member-init)
    std::optional<uint16_t> bandwidth_prbs = std::nullopt;
    std::optional<uint16_t> mtu = std::nullopt;
    std::optional<uint16_t> static_bfw_prg_size = std::nullopt;
    std::vector<ModcompMarkConfig>
            modcomp_mark_configs{}; // NOLINT(readability-redundant-member-init)
    std::optional<MuxFoldGpuMetadata> mux_fold_gpu_metadata = std::nullopt;
    ChannelType channel_type{ChannelType::Pdsch};
    /// Copy section 0's modcomp scaling onto later sections. CSI-RS resources
    /// that share a beta are combined; mark_modcomp() otherwise stamps a
    /// distinct scaling per section index.
    bool equalize_modcomp_scaling0{};
    /// Emitted record pairs that write the same downstream payload pointers.
    /// Each such pair leaves one packet unfilled, so only rows that model a
    /// reported conflict may set this.
    std::size_t expected_shared_prb_pointer_pairs{};
};

[[nodiscard]] bool case_has_modcomp(const SectionCase &tc) {
    return std::any_of(
            tc.modcomp_iq_widths.begin(), tc.modcomp_iq_widths.end(), [](std::uint8_t w) {
                return w != 0;
            });
}

/// Find an emitted message on `symbol` that matches (num_prbu, start_prbu, section_id).
[[nodiscard]] bool
find_emitted_message(const PartialUplaneSlotInfo_t &out, const MessageExpectation &msg) {
    const auto &si = gsl_lite::at(out.section_info, msg.symbol);
    const auto &mi = gsl_lite::at(out.message_info, msg.symbol);
    for (std::uint16_t m = 0; m < si.num_messages; ++m) {
        if (gsl_lite::at(mi.num_prbu, m) == msg.num_prbu &&
            gsl_lite::at(mi.start_prbu, m) == msg.start_prbu &&
            gsl_lite::at(mi.section_id, m) == msg.section_id) {
            EXPECT_EQ(gsl_lite::at(mi.flow_index_info, m), msg.flow_idx);
            if (msg.num_packets.has_value()) {
                EXPECT_EQ(gsl_lite::at(mi.num_packets, m), *msg.num_packets);
            }
            return true;
        }
    }
    return false;
}

void verify_modcomp_backing_flags(const PartialUplaneSlotInfo_t &out, const SectionCase &tc) {
    std::array<std::uint16_t, PARTIAL_UPLANE_SYMBOLS_PER_SLOT> per_sym_idx{};
    std::uint16_t symbol_cursor = tc.start_symbol;
    std::uint8_t prev_num_symbol = 0;

    for (std::size_t i = 0; i < tc.section_defs.size(); ++i) {
        const auto &sd = tc.section_defs.at(i);
        if (sd.sym_inc != 0) {
            symbol_cursor = static_cast<std::uint16_t>(symbol_cursor + prev_num_symbol);
        }
        const auto num_symbol = sd.num_symbol == 0 ? std::uint8_t{1} : sd.num_symbol;
        prev_num_symbol = num_symbol;

        // A CSI-RS-of-mux section never emits its own U-plane message; its RE
        // group is folded into the paired PDSCH message instead.
        if (sd.csirs_of_mux || sd.absorbed_into_prior_csirs) {
            continue;
        }
        const bool want_modcomp =
                i < tc.modcomp_iq_widths.size() && tc.modcomp_iq_widths.at(i) != 0;
        for (std::uint8_t off = 0; off < num_symbol; ++off) {
            SCOPED_TRACE(fmt::format("section={} sym_off={}", i, off));
            const auto sym = static_cast<std::uint16_t>(symbol_cursor + off);
            const auto m = per_sym_idx.at(sym)++;
            const auto &mi = gsl_lite::at(out.message_info, sym);
            ASSERT_NE(mi.mod_comp_params, nullptr);
            if (want_modcomp) {
                const auto expected_iq_width = tc.modcomp_iq_widths.at(i);
                EXPECT_EQ(gsl_lite::at(mi.mod_comp_params->mod_comp_enabled, m), 1);
                EXPECT_EQ(gsl_lite::at(mi.mod_comp_params->prb_size_upl, m), expected_iq_width * 3);
            } else {
                EXPECT_EQ(gsl_lite::at(mi.mod_comp_params->mod_comp_enabled, m), 0);
                EXPECT_EQ(gsl_lite::at(mi.mod_comp_params->prb_size_upl, m), 0);
            }
        }
    }
}

void verify_uncompressed_case(
        const PartialUplaneSlotInfo_t &out,
        const SectionCase &tc,
        const UplaneConversionParams &params,
        std::span<const ModCompUplaneConfigEntry> entries) {
    auto builder =
            ExpectedBuilder(params).frame(DEFAULT_FRAME_ID, DEFAULT_SUBFRAME_ID, DEFAULT_SLOT_ID);
    for (const auto &msg : tc.expected_msgs) {
        builder.message(msg);
    }
    EXPECT_TRUE(expect_partial_uplane_eq(out, builder.build()));
    EXPECT_TRUE(entries.empty());
}

void verify_modcomp_case(
        const PartialUplaneSlotInfo_t &out,
        const SectionCase &tc,
        std::span<const ModCompUplaneConfigEntry> entries) {
    for (const auto &msg : tc.expected_msgs) {
        SCOPED_TRACE(fmt::format("sym={} section_id={}", msg.symbol, msg.section_id));
        ASSERT_GT(gsl_lite::at(out.section_info, msg.symbol).num_messages, 0);
        EXPECT_TRUE(find_emitted_message(out, msg));
    }

    ASSERT_EQ(entries.size(), tc.expected_entries.size());
    for (std::size_t i = 0; i < tc.expected_entries.size(); ++i) {
        SCOPED_TRACE(i);
        const auto &e = entries[i];
        const auto &x = tc.expected_entries.at(i);
        EXPECT_EQ(e.flow_index, x.flow_index);
        EXPECT_EQ(e.symbol_id, x.symbol_id);
        EXPECT_EQ(e.num_prbu, x.num_prbu);
        EXPECT_EQ(e.start_prbu, x.start_prbu);
        EXPECT_EQ(e.iq_width, x.iq_width);
        if (x.csf_0.has_value()) {
            EXPECT_EQ(e.csf_0, *x.csf_0);
        }
        if (x.csf_1.has_value()) {
            EXPECT_EQ(e.csf_1, *x.csf_1);
        }
        if (x.rb.has_value()) {
            EXPECT_EQ(e.rb, *x.rb);
        }
        if (x.re_mask_0.has_value()) {
            EXPECT_EQ(e.re_mask_0, *x.re_mask_0);
        }
        if (x.re_mask_1.has_value()) {
            EXPECT_EQ(e.re_mask_1, *x.re_mask_1);
        }
        if (x.scaling_0.has_value()) {
            EXPECT_FLOAT_EQ(e.scaling_0, *x.scaling_0);
        }
        if (x.scaling_1.has_value()) {
            EXPECT_FLOAT_EQ(e.scaling_1, *x.scaling_1);
        }
    }

    std::size_t shared_prb_pointer_pairs = 0;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        for (std::size_t j = i + 1; j < entries.size(); ++j) {
            if (aerial::oran::modcomp_entries_share_prb_pointers(entries[i], entries[j])) {
                ++shared_prb_pointer_pairs;
            }
        }
    }
    EXPECT_EQ(shared_prb_pointer_pairs, tc.expected_shared_prb_pointer_pairs);

    verify_modcomp_backing_flags(out, tc);
}

void equalize_modcomp_scaling0(CPlaneSlotData &slot_data) {
    if (slot_data.sections.empty()) {
        return;
    }
    const auto &first_scaling = slot_data.sections.front().modcomp_scaling;
    if (!first_scaling.has_value()) {
        return;
    }
    const auto shared_scaling = first_scaling->scaling_value_0;
    for (auto &section : slot_data.sections) {
        if (section.modcomp_scaling.has_value()) {
            section.modcomp_scaling->scaling_value_0 = shared_scaling;
        }
    }
}

void run_section_case(const SectionCase &tc) {
    const bool has_modcomp = case_has_modcomp(tc);
    // A row is fully-modcomp when every listed section is modcomp. Pure-modcomp
    // rows clear prbs_per_pkt_upl to prove modcomp derives packetization from
    // iq_width*3 and mtu alone; mixed rows keep the default because their
    // uncompressed sections still need prbs_per_pkt_upl.
    const bool pure_modcomp =
            !tc.modcomp_iq_widths.empty() && std::all_of(
                                                     tc.modcomp_iq_widths.begin(),
                                                     tc.modcomp_iq_widths.end(),
                                                     [](std::uint8_t w) { return w != 0; });

    auto params = make_default_params();
    if (tc.bandwidth_prbs.has_value()) {
        params.bandwidth_prbs = *tc.bandwidth_prbs;
    }
    if (has_modcomp) {
        params.mtu = 100;
    }
    if (tc.mtu.has_value()) {
        params.mtu = *tc.mtu;
    }
    if (pure_modcomp) {
        params.prbs_per_pkt_upl = 0;
    }

    auto slot_data = make_multi_section_slot({
            .section_defs = tc.section_defs,
            .start_symbol = tc.start_symbol,
            .port_mask = tc.port_mask,
            .message_modcomp_iq_width = tc.message_modcomp_iq_width,
            .channel_type = tc.channel_type,
    });
    if (tc.static_bfw_prg_size.has_value()) {
        slot_data.sections.at(0).ext11_wire.static_bfw_prg_size = *tc.static_bfw_prg_size;
    }
    for (std::size_t i = 0; i < tc.modcomp_iq_widths.size(); ++i) {
        if (tc.modcomp_iq_widths.at(i) != 0) {
            if (i < tc.modcomp_mark_configs.size()) {
                const auto &mc = tc.modcomp_mark_configs.at(i);
                mark_modcomp(
                        slot_data,
                        i,
                        tc.modcomp_iq_widths.at(i),
                        mc.num_sections,
                        mc.csf_0,
                        mc.csf_1,
                        mc.re_mask_0,
                        mc.re_mask_1);
            } else {
                mark_modcomp(slot_data, i, tc.modcomp_iq_widths.at(i));
            }
        }
    }
    if (tc.equalize_modcomp_scaling0) {
        equalize_modcomp_scaling0(slot_data);
    }
    if (tc.mux_fold_gpu_metadata.has_value()) {
        const auto &fold = *tc.mux_fold_gpu_metadata;
        auto &pdsch_section = slot_data.sections.at(fold.pdsch_section_idx);
        if (pdsch_section.modcomp_scaling.has_value()) {
            auto &pdsch_scaling = *pdsch_section.modcomp_scaling;
            pdsch_scaling.scaling_value_1 = fold.scaling_value_1;
            pdsch_scaling.csf_1 = fold.csf_1;
            pdsch_scaling.re_mask_1 = fold.re_mask_1;
            pdsch_scaling.num_sections = 2;
        }
    }

    PartialUplaneSlotBuffer out;
    auto result = aerial::oran::fill_partial_uplane_from_cplane(slot_data, params, out.info);
    ASSERT_TRUE(result.has_value()) << result.error().message();

    if (has_modcomp) {
        verify_modcomp_case(out.info, tc, *result);
    } else {
        verify_uncompressed_case(out.info, tc, params, *result);
    }
}

TEST(CPlaneToUPlane, MultipleSectionsAndMessages) {
    // NOLINTBEGIN(cert-err58-cpp)
    const auto section_cases = std::to_array<SectionCase>({
            {.description = "3 sections, 1 port",
             .section_defs =
                     {{.start_prbc = 0, .num_prbc = 25, .section_id = 1},
                      {.start_prbc = 25, .num_prbc = 25, .section_id = 2},
                      {.start_prbc = 50, .num_prbc = 25, .section_id = 3}},
             .expected_msgs =
                     {{.num_prbu = 25, .section_id = 1},
                      {.num_prbu = 25, .start_prbu = 25, .section_id = 2},
                      {.num_prbu = 25, .start_prbu = 50, .section_id = 3}},
             .modcomp_iq_widths = {},
             .expected_entries = {}},
            {.description = "symInc collapsed regions",
             .section_defs =
                     {{.start_prbc = 0, .num_prbc = 25, .section_id = 1, .num_symbol = 2},
                      {.start_prbc = 25,
                       .num_prbc = 25,
                       .section_id = 2,
                       .num_symbol = 1,
                       .sym_inc = 1},
                      {.start_prbc = 50,
                       .num_prbc = 25,
                       .section_id = 3,
                       .num_symbol = 3,
                       .sym_inc = 1}},
             .expected_msgs =
                     {{.symbol = 0, .num_prbu = 25, .section_id = 1},
                      {.symbol = 1, .num_prbu = 25, .section_id = 1},
                      {.symbol = 2, .num_prbu = 25, .start_prbu = 25, .section_id = 2},
                      {.symbol = 3, .num_prbu = 25, .start_prbu = 50, .section_id = 3},
                      {.symbol = 4, .num_prbu = 25, .start_prbu = 50, .section_id = 3},
                      {.symbol = 5, .num_prbu = 25, .start_prbu = 50, .section_id = 3}},
             .modcomp_iq_widths = {},
             .expected_entries = {}},
            {.description = "mux pair only",
             .section_defs =
                     {{.start_prbc = 0, .num_prbc = 50, .section_id = 1},
                      {.start_prbc = 0, .num_prbc = 50, .section_id = 1, .csirs_of_mux = true}},
             .start_symbol = 4,
             .expected_msgs = {{.symbol = 4, .num_prbu = 50, .section_id = 1}},
             .modcomp_iq_widths = {},
             .expected_entries = {}},
            {.description = "mux pair + trailing section",
             .section_defs =
                     {{.start_prbc = 0, .num_prbc = 50, .section_id = 1},
                      {.start_prbc = 0, .num_prbc = 50, .section_id = 1, .csirs_of_mux = true},
                      {.start_prbc = 50, .num_prbc = 25, .section_id = 2}},
             .start_symbol = 4,
             .expected_msgs =
                     {{.symbol = 4, .num_prbu = 50, .section_id = 1},
                      {.symbol = 4, .num_prbu = 25, .start_prbu = 50, .section_id = 2}},
             .modcomp_iq_widths = {},
             .expected_entries = {}},
            {.description = "mux pair, multi-port (2 ports)",
             .section_defs =
                     {{.start_prbc = 0, .num_prbc = 50, .section_id = 1},
                      {.start_prbc = 0, .num_prbc = 50, .section_id = 1, .csirs_of_mux = true}},
             .start_symbol = 4,
             .port_mask = 0x3,
             .expected_msgs =
                     {{.symbol = 4, .num_prbu = 50, .section_id = 1},
                      {.symbol = 4, .num_prbu = 50, .section_id = 1, .flow_idx = 1}},
             .modcomp_iq_widths = {},
             .expected_entries = {}},
            {.description = "2-CDM mux: 1 PDSCH complement + 2 CSI-RS skipped, no PRB duplication",
             .section_defs =
                     {{.start_prbc = 0, .num_prbc = 50, .section_id = 1},
                      {.start_prbc = 0, .num_prbc = 50, .section_id = 1, .csirs_of_mux = true},
                      {.start_prbc = 0, .num_prbc = 50, .section_id = 1, .csirs_of_mux = true}},
             .start_symbol = 12,
             .port_mask = 0xF,
             .expected_msgs =
                     {{.symbol = 12, .num_prbu = 50, .section_id = 1},
                      {.symbol = 12, .num_prbu = 50, .section_id = 1, .flow_idx = 1},
                      {.symbol = 12, .num_prbu = 50, .section_id = 1, .flow_idx = 2},
                      {.symbol = 12, .num_prbu = 50, .section_id = 1, .flow_idx = 3}},
             .modcomp_iq_widths = {},
             .expected_entries = {}},
            {.description = "symInc counts skipped mux CSI-RS section",
             .section_defs =
                     {{.start_prbc = 0, .num_prbc = 50, .section_id = 1, .num_symbol = 2},
                      {.start_prbc = 0,
                       .num_prbc = 50,
                       .section_id = 1,
                       .num_symbol = 1,
                       .sym_inc = 1,
                       .csirs_of_mux = true},
                      {.start_prbc = 50,
                       .num_prbc = 25,
                       .section_id = 2,
                       .num_symbol = 3,
                       .sym_inc = 1}},
             .expected_msgs =
                     {{.symbol = 0, .num_prbu = 50, .section_id = 1},
                      {.symbol = 1, .num_prbu = 50, .section_id = 1},
                      {.symbol = 3, .num_prbu = 25, .start_prbu = 50, .section_id = 2},
                      {.symbol = 4, .num_prbu = 25, .start_prbu = 50, .section_id = 2},
                      {.symbol = 5, .num_prbu = 25, .start_prbu = 50, .section_id = 2}},
             .modcomp_iq_widths = {},
             .expected_entries = {}},
            // Modcomp variants — reuse the same setup shape. iq_width > 0
            // triggers per-section packetization derived from iq_width*3 and mtu.
            {.description = "modcomp: single section, single port",
             .section_defs = {{.start_prbc = 12, .num_prbc = 50, .section_id = 7}},
             .start_symbol = 4,
             .expected_msgs = {{.symbol = 4, .num_prbu = 50, .start_prbu = 12, .section_id = 7}},
             .modcomp_iq_widths = {4},
             .expected_entries =
                     {{.flow_index = 0,
                       .symbol_id = 4,
                       .num_prbu = 50,
                       .start_prbu = 12,
                       .iq_width = 4}}},
            {.description = "modcomp: variable IQ width within one symbol",
             .section_defs =
                     {{.start_prbc = 0, .num_prbc = 13, .section_id = 1},
                      {.start_prbc = 20, .num_prbc = 13, .section_id = 2}},
             .start_symbol = 2,
             .expected_msgs =
                     {{.symbol = 2, .num_prbu = 13, .section_id = 1},
                      {.symbol = 2, .num_prbu = 13, .start_prbu = 20, .section_id = 2}},
             .modcomp_iq_widths = {3, 4},
             .expected_entries =
                     {{.flow_index = 0,
                       .symbol_id = 2,
                       .num_prbu = 13,
                       .start_prbu = 0,
                       .iq_width = 3},
                      {.flow_index = 0,
                       .symbol_id = 2,
                       .num_prbu = 13,
                       .start_prbu = 20,
                       .iq_width = 4}}},
            {.description = "modcomp: mixed with uncompressed section",
             .section_defs =
                     {{.start_prbc = 0, .num_prbc = 50, .section_id = 1},
                      {.start_prbc = 50, .num_prbc = 25, .section_id = 2}},
             .start_symbol = 6,
             .expected_msgs =
                     {{.symbol = 6, .num_prbu = 50, .section_id = 1},
                      {.symbol = 6, .num_prbu = 25, .start_prbu = 50, .section_id = 2}},
             .modcomp_iq_widths = {4, 0}, // msg[1] uncompressed
             .expected_entries =
                     {{.flow_index = 0,
                       .symbol_id = 6,
                       .num_prbu = 50,
                       .start_prbu = 0,
                       .iq_width = 4}}},
            {.description = "modcomp: unpaired mux CSI-RS emits no U-plane message",
             .section_defs =
                     {{.start_prbc = 0, .num_prbc = 50, .section_id = 1, .csirs_of_mux = true}},
             .start_symbol = 3,
             .expected_msgs = {},
             .modcomp_iq_widths = {4},
             .expected_entries = {}},
            {.description = "modcomp: mux pair folds CSI-RS group-1 into PDSCH message",
             .section_defs =
                     {{.start_prbc = 0, .num_prbc = 24, .section_id = 7},
                      {.start_prbc = 0, .num_prbc = 24, .section_id = 7, .csirs_of_mux = true}},
             .start_symbol = 5,
             .expected_msgs = {{.symbol = 5, .num_prbu = 24, .section_id = 7}},
             .modcomp_iq_widths = {4, 4},
             .message_modcomp_iq_width = 4,
             .expected_entries =
                     {{.flow_index = 0,
                       .symbol_id = 5,
                       .num_prbu = 24,
                       .start_prbu = 0,
                       .iq_width = 4,
                       .csf_0 = 1,
                       .csf_1 = 0,
                       .re_mask_0 = 0x0DD,
                       .re_mask_1 = 0x022,
                       .scaling_0 = 10.0F,
                       .scaling_1 = 11.0F}},
             .modcomp_mark_configs =
                     {{.num_sections = 1, .csf_0 = 1, .re_mask_0 = 0x0DD},
                      {.num_sections = 1, .csf_0 = 0, .re_mask_0 = 0x022}},
             .mux_fold_gpu_metadata =
                     {{.pdsch_section_idx = 0,
                       .scaling_value_1 = 11.0F,
                       .csf_1 = 0,
                       .re_mask_1 = 0x022}}},
            {.description = "modcomp: 3-symbol section emits one entry per symbol",
             .section_defs = {{.start_prbc = 0, .num_prbc = 50, .section_id = 5, .num_symbol = 3}},
             .start_symbol = 7,
             .expected_msgs =
                     {{.symbol = 7, .num_prbu = 50, .section_id = 5},
                      {.symbol = 8, .num_prbu = 50, .section_id = 5},
                      {.symbol = 9, .num_prbu = 50, .section_id = 5}},
             .modcomp_iq_widths = {4},
             .expected_entries =
                     {{.flow_index = 0,
                       .symbol_id = 7,
                       .num_prbu = 50,
                       .start_prbu = 0,
                       .iq_width = 4},
                      {.flow_index = 0,
                       .symbol_id = 8,
                       .num_prbu = 50,
                       .start_prbu = 0,
                       .iq_width = 4},
                      {.flow_index = 0,
                       .symbol_id = 9,
                       .num_prbu = 50,
                       .start_prbu = 0,
                       .iq_width = 4}}},
            {.description = "modcomp: mixed section IQ widths keep per-section U-plane width "
                            "even when the C-plane message records the max",
             .section_defs =
                     {{.start_prbc = 0, .num_prbc = 13, .section_id = 1, .num_symbol = 2},
                      {.start_prbc = 13,
                       .num_prbc = 13,
                       .section_id = 2,
                       .num_symbol = 1,
                       .sym_inc = 1},
                      {.start_prbc = 26,
                       .num_prbc = 13,
                       .section_id = 3,
                       .num_symbol = 2,
                       .sym_inc = 1}},
             .expected_msgs =
                     {{.symbol = 0, .num_prbu = 13, .section_id = 1},
                      {.symbol = 1, .num_prbu = 13, .section_id = 1},
                      {.symbol = 2, .num_prbu = 13, .start_prbu = 13, .section_id = 2},
                      {.symbol = 3, .num_prbu = 13, .start_prbu = 26, .section_id = 3},
                      {.symbol = 4, .num_prbu = 13, .start_prbu = 26, .section_id = 3}},
             .modcomp_iq_widths = {3, 1, 3},
             .message_modcomp_iq_width = 3,
             .expected_entries =
                     {{.flow_index = 0,
                       .symbol_id = 0,
                       .num_prbu = 13,
                       .start_prbu = 0,
                       .iq_width = 3},
                      {.flow_index = 0,
                       .symbol_id = 1,
                       .num_prbu = 13,
                       .start_prbu = 0,
                       .iq_width = 3},
                      {.flow_index = 0,
                       .symbol_id = 2,
                       .num_prbu = 13,
                       .start_prbu = 13,
                       .iq_width = 1},
                      {.flow_index = 0,
                       .symbol_id = 3,
                       .num_prbu = 13,
                       .start_prbu = 26,
                       .iq_width = 3},
                      {.flow_index = 0,
                       .symbol_id = 4,
                       .num_prbu = 13,
                       .start_prbu = 26,
                       .iq_width = 3}}},
            {.description = "modcomp: dual-section ext5 field fidelity",
             .section_defs = {{.start_prbc = 8, .num_prbc = 24, .section_id = 3}},
             .start_symbol = 9,
             .expected_msgs = {{.symbol = 9, .num_prbu = 24, .start_prbu = 8, .section_id = 3}},
             .modcomp_iq_widths = {4},
             .expected_entries =
                     {{.flow_index = 0,
                       .symbol_id = 9,
                       .num_prbu = 24,
                       .start_prbu = 8,
                       .iq_width = 4,
                       .csf_0 = 0,
                       .csf_1 = 1,
                       .re_mask_0 = 0x333,
                       .re_mask_1 = 0xCCC,
                       .scaling_0 = 10.0F,
                       .scaling_1 = 20.0F}},
             .modcomp_mark_configs =
                     {{.num_sections = 2,
                       .csf_0 = 0,
                       .csf_1 = 1,
                       .re_mask_0 = 0x333,
                       .re_mask_1 = 0xCCC}}},
            {.description = "numPrbc=0: 100MHz startPrbc=50 resolves to BW-50",
             .section_defs = {{.start_prbc = 50, .num_prbc = 0, .section_id = 1}},
             .expected_msgs = {{.num_prbu = 223, .start_prbu = 50, .section_id = 1}},
             .bandwidth_prbs = 273},
            {.description = "numPrbc=0: 100MHz startPrbc=272 resolves to 1 PRB",
             .section_defs = {{.start_prbc = 272, .num_prbc = 0, .section_id = 1}},
             .expected_msgs = {{.num_prbu = 1, .start_prbu = 272, .section_id = 1}},
             .bandwidth_prbs = 273},
            {.description = "numPrbc=0: 40MHz startPrbc=0 resolves to full BW",
             .section_defs = {{.start_prbc = 0, .num_prbc = 0, .section_id = 1}},
             .expected_msgs = {{.num_prbu = 106, .start_prbu = 0, .section_id = 1}},
             .bandwidth_prbs = 106},
            {.description = "numPrbc=0: 40MHz startPrbc=10 resolves to BW-10",
             .section_defs = {{.start_prbc = 10, .num_prbc = 0, .section_id = 1}},
             .expected_msgs = {{.num_prbu = 96, .start_prbu = 10, .section_id = 1}},
             .bandwidth_prbs = 106},
            {.description = "full-carrier modcomp: single U-plane message for 273 PRB",
             .section_defs = {{.start_prbc = 0, .num_prbc = 0, .section_id = 8}},
             .expected_msgs = {{.num_prbu = 273, .start_prbu = 0, .section_id = 8}},
             .modcomp_iq_widths = {4},
             .expected_entries =
                     {{.flow_index = 0,
                       .symbol_id = 0,
                       .num_prbu = 273,
                       .start_prbu = 0,
                       .iq_width = 4}},
             .bandwidth_prbs = 273,
             .mtu = 100,
             .static_bfw_prg_size = 273},
            {.description = "full-carrier uncompressed: prg_size=2 still single 273-PRB message",
             .section_defs = {{.start_prbc = 0, .num_prbc = 0, .section_id = 1}},
             .expected_msgs = {{.num_prbu = 273, .start_prbu = 0, .section_id = 1}},
             .bandwidth_prbs = 273,
             .static_bfw_prg_size = 2},
            {.description = "sub-carrier wideband: packet count reflects 255-PRB cap",
             .section_defs = {{.start_prbc = 9, .num_prbc = 0, .section_id = 3}},
             .expected_msgs =
                     {{.num_prbu = 264, .start_prbu = 9, .section_id = 3, .num_packets = 2}},
             .modcomp_iq_widths = {4},
             .expected_entries =
                     {{.flow_index = 0,
                       .symbol_id = 0,
                       .num_prbu = 264,
                       .start_prbu = 9,
                       .iq_width = 4}},
             .bandwidth_prbs = 273,
             .mtu = 9000},
            {.description = "modcomp: overlapping CSI-RS sections collapse to one OR'd message",
             .section_defs =
                     {{.start_prbc = 0, .num_prbc = 50, .section_id = 8},
                      {.start_prbc = 0,
                       .num_prbc = 50,
                       .section_id = 10,
                       .absorbed_into_prior_csirs = true}},
             .start_symbol = 4,
             .expected_msgs = {{.symbol = 4, .num_prbu = 50, .section_id = 8}},
             .modcomp_iq_widths = {1, 1},
             .expected_entries =
                     {{.flow_index = 0,
                       .symbol_id = 4,
                       .num_prbu = 50,
                       .start_prbu = 0,
                       .iq_width = 1,
                       .csf_0 = 1,
                       .re_mask_0 = 0xC0C,
                       .scaling_0 = 10.0F}},
             .modcomp_mark_configs =
                     {{.num_sections = 1, .csf_0 = 1, .re_mask_0 = 0x00C},
                      {.num_sections = 1, .csf_0 = 1, .re_mask_0 = 0xC00}},
             .channel_type = ChannelType::CsiRs,
             .equalize_modcomp_scaling0 = true},
            {.description = "modcomp: CSI-RS sections with different scalers keep their masks",
             .section_defs =
                     {{.start_prbc = 0, .num_prbc = 50, .section_id = 8},
                      {.start_prbc = 0, .num_prbc = 50, .section_id = 10}},
             .start_symbol = 4,
             .expected_msgs =
                     {{.symbol = 4, .num_prbu = 50, .section_id = 8},
                      {.symbol = 4, .num_prbu = 50, .section_id = 10}},
             .modcomp_iq_widths = {1, 1},
             .expected_entries =
                     {{.flow_index = 0,
                       .symbol_id = 4,
                       .num_prbu = 50,
                       .start_prbu = 0,
                       .iq_width = 1,
                       .re_mask_0 = 0x00C,
                       .scaling_0 = 10.0F},
                      {.flow_index = 0,
                       .symbol_id = 4,
                       .num_prbu = 50,
                       .start_prbu = 0,
                       .iq_width = 1,
                       .re_mask_0 = 0xC00,
                       .scaling_0 = 11.0F}},
             .modcomp_mark_configs =
                     {{.num_sections = 1, .csf_0 = 1, .re_mask_0 = 0x00C},
                      {.num_sections = 1, .csf_0 = 1, .re_mask_0 = 0xC00}},
             .channel_type = ChannelType::CsiRs,
             .expected_shared_prb_pointer_pairs = 1},
            // rb=1 addresses other PRBs than rb=0 over the same startPrbc/numPrbc,
            // so its mask cannot fold in. Both still write the even-PRB payload
            // pointers and the compressor reads rb=1 contiguously: a conflict.
            {.description = "modcomp: CSI-RS rb=0 and rb=1 on one range conflict, not merged",
             .section_defs =
                     {{.start_prbc = 0, .num_prbc = 50, .section_id = 8},
                      {.start_prbc = 0, .num_prbc = 50, .section_id = 10, .rb = 1}},
             .start_symbol = 4,
             .expected_msgs =
                     {{.symbol = 4, .num_prbu = 50, .section_id = 8},
                      {.symbol = 4, .num_prbu = 50, .section_id = 10}},
             .modcomp_iq_widths = {1, 1},
             .expected_entries =
                     {{.flow_index = 0,
                       .symbol_id = 4,
                       .num_prbu = 50,
                       .start_prbu = 0,
                       .iq_width = 1,
                       .rb = 0,
                       .re_mask_0 = 0x00C,
                       .scaling_0 = 10.0F},
                      {.flow_index = 0,
                       .symbol_id = 4,
                       .num_prbu = 50,
                       .start_prbu = 0,
                       .iq_width = 1,
                       .rb = 1,
                       .re_mask_0 = 0xC00,
                       .scaling_0 = 10.0F}},
             .modcomp_mark_configs =
                     {{.num_sections = 1, .csf_0 = 1, .re_mask_0 = 0x00C},
                      {.num_sections = 1, .csf_0 = 1, .re_mask_0 = 0xC00}},
             .channel_type = ChannelType::CsiRs,
             .equalize_modcomp_scaling0 = true,
             .expected_shared_prb_pointer_pairs = 1},
            {.description = "modcomp: CSI-RS sections on partly overlapping PRBs conflict",
             .section_defs =
                     {{.start_prbc = 0, .num_prbc = 50, .section_id = 8},
                      {.start_prbc = 25, .num_prbc = 50, .section_id = 10}},
             .start_symbol = 4,
             .expected_msgs =
                     {{.symbol = 4, .num_prbu = 50, .section_id = 8},
                      {.symbol = 4, .num_prbu = 50, .start_prbu = 25, .section_id = 10}},
             .modcomp_iq_widths = {1, 1},
             .expected_entries =
                     {{.flow_index = 0,
                       .symbol_id = 4,
                       .num_prbu = 50,
                       .start_prbu = 0,
                       .iq_width = 1,
                       .re_mask_0 = 0x00C},
                      {.flow_index = 0,
                       .symbol_id = 4,
                       .num_prbu = 50,
                       .start_prbu = 25,
                       .iq_width = 1,
                       .re_mask_0 = 0xC00}},
             .modcomp_mark_configs =
                     {{.num_sections = 1, .csf_0 = 1, .re_mask_0 = 0x00C},
                      {.num_sections = 1, .csf_0 = 1, .re_mask_0 = 0xC00}},
             .channel_type = ChannelType::CsiRs,
             .equalize_modcomp_scaling0 = true,
             .expected_shared_prb_pointer_pairs = 1},
            // rb=1 from PRB 25 writes pointers 25, 27, ..., 43: disjoint from [0, 25).
            {.description = "modcomp: CSI-RS rb=0 and rb=1 on disjoint PRBs do not conflict",
             .section_defs =
                     {{.start_prbc = 0, .num_prbc = 25, .section_id = 8},
                      {.start_prbc = 25, .num_prbc = 10, .section_id = 10, .rb = 1}},
             .start_symbol = 4,
             .expected_msgs =
                     {{.symbol = 4, .num_prbu = 25, .section_id = 8},
                      {.symbol = 4, .num_prbu = 10, .start_prbu = 25, .section_id = 10}},
             .modcomp_iq_widths = {1, 1},
             .expected_entries =
                     {{.flow_index = 0,
                       .symbol_id = 4,
                       .num_prbu = 25,
                       .start_prbu = 0,
                       .iq_width = 1,
                       .rb = 0,
                       .re_mask_0 = 0x00C},
                      {.flow_index = 0,
                       .symbol_id = 4,
                       .num_prbu = 10,
                       .start_prbu = 25,
                       .iq_width = 1,
                       .rb = 1,
                       .re_mask_0 = 0xC00}},
             .modcomp_mark_configs =
                     {{.num_sections = 1, .csf_0 = 1, .re_mask_0 = 0x00C},
                      {.num_sections = 1, .csf_0 = 1, .re_mask_0 = 0xC00}},
             .channel_type = ChannelType::CsiRs,
             .equalize_modcomp_scaling0 = true},
    });
    // NOLINTEND(cert-err58-cpp)

    for (const auto &tc : section_cases) {
        SCOPED_TRACE(tc.description);
        run_section_case(tc);
    }
}

TEST(CPlaneToUPlane, ModCompEntriesSharePrbPointers) {
    struct Case final {
        std::string_view description;
        ModCompUplaneConfigEntry lhs;
        ModCompUplaneConfigEntry rhs;
        bool shared{};
    };
    const auto entry = [](std::uint16_t start, std::uint16_t num, std::uint8_t rb) {
        return ModCompUplaneConfigEntry{
                .flow_index = 0, .symbol_id = 4, .num_prbu = num, .start_prbu = start, .rb = rb};
    };
    auto other_flow = entry(0, 50, 0);
    other_flow.flow_index = 1;
    auto other_symbol = entry(0, 50, 0);
    other_symbol.symbol_id = 5;
    const std::array cases{
            Case{"same span", entry(0, 50, 0), entry(0, 50, 0), true},
            Case{"other flow", entry(0, 50, 0), other_flow, false},
            Case{"other symbol", entry(0, 50, 0), other_symbol, false},
            Case{"adjacent rb=0", entry(0, 25, 0), entry(25, 25, 0), false},
            Case{"partial rb=0 overlap", entry(0, 50, 0), entry(49, 10, 0), true},
            Case{"rb=0 and rb=1 on one range", entry(0, 50, 0), entry(0, 50, 1), true},
            // rb=1 (0, 25) writes pointers 0..48; the compressor reads 0..24.
            Case{"rb=1 reaches its last alternate PRB", entry(0, 25, 1), entry(48, 2, 0), true},
            Case{"rb=1 ends before rb=0", entry(0, 25, 1), entry(49, 2, 0), false},
            // rb=1 (0, 3) writes pointers 0, 2, 4 and reads 0..2.
            Case{"rb=0 in an rb=1 gap past its read range", entry(0, 3, 1), entry(3, 1, 0), false},
            Case{"rb=1 in an rb=1 gap past its read range", entry(0, 3, 1), entry(3, 1, 1), false},
            Case{"rb=0 in an rb=1 gap inside its read range", entry(0, 3, 1), entry(1, 1, 0), true},
            Case{"rb=1 gap past both read ranges", entry(0, 3, 1), entry(5, 2, 1), false},
            // Opposite parities split the packet pointers, but the compressor
            // walks each rb=1 range contiguously.
            Case{"rb=1 even and odd parity", entry(0, 25, 1), entry(1, 25, 1), true},
            Case{"empty record", entry(0, 0, 0), entry(0, 50, 0), false},
    };
    for (const auto &c : cases) {
        SCOPED_TRACE(c.description);
        EXPECT_EQ(aerial::oran::modcomp_entries_share_prb_pointers(c.lhs, c.rhs), c.shared);
        EXPECT_EQ(aerial::oran::modcomp_entries_share_prb_pointers(c.rhs, c.lhs), c.shared);
    }
}

TEST(CPlaneToUPlane, ModCompFlowMappingTableDriven) {
    struct Case final {
        std::string_view description;
        std::uint16_t num_ports{};
        std::uint64_t port_mask{};
        std::array<std::uint16_t, PARTIAL_UPLANE_MAX_FLOWS> eaxc_ids{};
        std::array<std::uint16_t, PARTIAL_UPLANE_MAX_FLOWS> flow_map{};
        std::vector<std::uint16_t> expected_flow_indices;
    };

    const auto make_index_array = [](std::initializer_list<std::uint16_t> values) {
        std::array<std::uint16_t, PARTIAL_UPLANE_MAX_FLOWS> out{};
        std::iota(out.begin(), out.end(), std::uint16_t{0});
        std::copy(values.begin(), values.end(), out.begin());
        return out;
    };

    const std::vector<Case> cases = {
            {.description = "compact_remapped_two_port",
             .num_ports = 2,
             .port_mask = 0x3,
             .eaxc_ids = make_index_array({0, 1}),
             .flow_map = make_index_array({1, 0}),
             .expected_flow_indices = {1, 0}},
            {.description = "non_contiguous_eaxc_sparse_mask",
             .num_ports = 4,
             .port_mask = 0x9,
             .eaxc_ids = make_index_array({8, 0, 1, 2}),
             .flow_map = make_index_array({0, 1, 2, 3}),
             .expected_flow_indices = {0, 3}},
    };

    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.description);
        auto params = make_default_params();
        params.prbs_per_pkt_upl = 0;
        params.mtu = 100;
        params.num_ports = tc.num_ports;
        params.dl_eaxcid_list = tc.eaxc_ids;
        params.dl_flow_index_map = tc.flow_map;

        auto slot_data = make_multi_section_slot({
                .section_defs = {{.start_prbc = 0, .num_prbc = 50, .section_id = 1}},
                .start_symbol = 5,
                .port_mask = tc.port_mask,
        });
        mark_modcomp(slot_data, 0, 4);

        PartialUplaneSlotBuffer out;
        auto result = aerial::oran::fill_partial_uplane_from_cplane(slot_data, params, out.info);
        ASSERT_TRUE(result.has_value()) << result.error().message();
        ASSERT_EQ(result->size(), tc.expected_flow_indices.size());
        for (std::size_t i = 0; i < tc.expected_flow_indices.size(); ++i) {
            SCOPED_TRACE(fmt::format("entry={}", i));
            EXPECT_EQ((*result)[i].flow_index, tc.expected_flow_indices[i]);
            EXPECT_EQ((*result)[i].symbol_id, 5);
        }
    }
}

TEST(CPlaneToUPlane, MultipleMessages) {
    const auto params = make_default_params();

    {
        SCOPED_TRACE("2 msgs different syms");
        auto slot_data = make_multi_msg_slot({
                {.section_id = 1, .start_symbol = 0, .num_symbol = 7},
                {.section_id = 2, .start_symbol = 7, .num_symbol = 2},
        });

        const auto expected =
                ExpectedBuilder(params)
                        .frame(DEFAULT_FRAME_ID, DEFAULT_SUBFRAME_ID, DEFAULT_SLOT_ID)
                        .message_range(
                                0,
                                7,
                                {.num_prbu = 50, .section_id = 1, .num_packets = std::nullopt})
                        .message_range(
                                7,
                                2,
                                {.num_prbu = 50, .section_id = 2, .num_packets = std::nullopt})
                        .build();

        PartialUplaneSlotBuffer out;
        const auto ec = convert(slot_data, params, out);
        ASSERT_FALSE(ec) << ec.message();
        EXPECT_TRUE(expect_partial_uplane_eq(out, expected));
    }

    {
        SCOPED_TRACE("2 msgs overlapping syms");
        auto slot_data = make_multi_msg_slot({
                {.section_id = 1, .start_symbol = 0, .num_symbol = 4},
                {.start_prbc = 50, .section_id = 2, .start_symbol = 2, .num_symbol = 4},
        });

        const auto expected =
                ExpectedBuilder(params)
                        .frame(DEFAULT_FRAME_ID, DEFAULT_SUBFRAME_ID, DEFAULT_SLOT_ID)
                        .message_range(
                                0,
                                4,
                                {.num_prbu = 50, .section_id = 1, .num_packets = std::nullopt})
                        .message_range(
                                2,
                                4,
                                {.num_prbu = 50,
                                 .start_prbu = 50,
                                 .section_id = 2,
                                 .num_packets = std::nullopt})
                        .build();

        PartialUplaneSlotBuffer out;
        const auto ec = convert(slot_data, params, out);
        ASSERT_FALSE(ec) << ec.message();
        EXPECT_TRUE(expect_partial_uplane_eq(out, expected));
    }

    {
        SCOPED_TRACE("2 msgs different ports");
        auto slot_data = make_multi_msg_slot({
                {.section_id = 1, .port_mask = 0x1},
                {.section_id = 1, .port_mask = 0x2},
        });

        const auto expected =
                ExpectedBuilder(params)
                        .frame(DEFAULT_FRAME_ID, DEFAULT_SUBFRAME_ID, DEFAULT_SLOT_ID)
                        .message({.num_prbu = 50, .section_id = 1, .num_packets = std::nullopt})
                        .message(
                                {.num_prbu = 50,
                                 .section_id = 1,
                                 .flow_idx = 1,
                                 .num_packets = std::nullopt})
                        .build();

        PartialUplaneSlotBuffer out;
        const auto ec = convert(slot_data, params, out);
        ASSERT_FALSE(ec) << ec.message();
        EXPECT_TRUE(expect_partial_uplane_eq(out, expected));
    }

    {
        SCOPED_TRACE("modcomp msgs on non-contiguous symbols");
        // Sparse-symbol modcomp path: entries should be emitted only for the
        // symbols that have messages; intermediate symbols stay empty with
        // num_messages == 0.
        auto mc_params = make_default_params();
        mc_params.prbs_per_pkt_upl = 0;
        mc_params.mtu = 100;
        auto slot_data = make_multi_msg_slot({
                {.section_id = 1, .start_symbol = 2},
                {.section_id = 2, .start_symbol = 7},
                {.section_id = 3, .start_symbol = 11},
        });
        mark_modcomp(slot_data, 0, 4);
        mark_modcomp(slot_data, 1, 4);
        mark_modcomp(slot_data, 2, 4);

        PartialUplaneSlotBuffer out;
        auto result = aerial::oran::fill_partial_uplane_from_cplane(slot_data, mc_params, out.info);
        ASSERT_TRUE(result.has_value()) << result.error().message();
        ASSERT_EQ(result->size(), 3U);

        EXPECT_EQ((*result)[0].symbol_id, 2);
        EXPECT_EQ((*result)[1].symbol_id, 7);
        EXPECT_EQ((*result)[2].symbol_id, 11);

        // Gap symbols must have no emitted message.
        constexpr std::array<std::uint16_t, 7> GAP_SYMS{3, 4, 5, 6, 8, 9, 10};
        for (const auto sym : GAP_SYMS) {
            SCOPED_TRACE(sym);
            EXPECT_EQ(gsl_lite::at(out.info.section_info, sym).num_messages, 0);
        }
    }
}

TEST(CPlaneToUPlane, CommViaCpuBasic) {
    struct Case final {
        std::string_view label;
        uint16_t num_prbc{};
        uint64_t port_mask{};
        uint8_t num_sym{};
        std::vector<uint16_t> flow_indices;
    };

    const std::array test_cases{
            Case{"1 section, 1 port, 1 sym (50 PRB)", 50, 0x1, 1, {0}},
            Case{"1 section, 2 ports, 3 syms", 50, 0x3, 3, {0, 1}},
            Case{"1 section, 4 ports, 1 sym (25 PRB)", 25, 0xF, 1, {0, 1, 2, 3}},
            Case{"1 section, 1 port, 14 syms", 50, 0x1, 14, {0}},
    };

    const auto params = make_cpu_comm_params();

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.label);

        auto slot_data = make_single_section_slot({
                .num_prbc = tc.num_prbc,
                .start_symbol = 0,
                .num_symbol = tc.num_sym,
                .port_mask = tc.port_mask,
        });

        auto builder = ExpectedBuilder(params)
                               .frame(DEFAULT_FRAME_ID, DEFAULT_SUBFRAME_ID, DEFAULT_SLOT_ID)
                               .enable_cpu_comm(params.total_num_flows);
        for (uint8_t sym = 0; sym < tc.num_sym; ++sym) {
            for (const auto flow_idx : tc.flow_indices) {
                builder.message(
                        {.symbol = sym,
                         .num_prbu = tc.num_prbc,
                         .section_id = 1,
                         .flow_idx = flow_idx,
                         .num_packets = std::nullopt});
            }
        }

        PartialUplaneSlotBuffer out;
        const auto ec = convert(slot_data, params, out);
        ASSERT_FALSE(ec) << ec.message();
        EXPECT_TRUE(expect_partial_uplane_eq(out, builder.build()));
    }
}

TEST(CPlaneToUPlane, CommViaCpuFlowAccumulation) {
    const auto params = make_cpu_comm_params();
    const auto pkts_50 = expected_packets(50);

    {
        SCOPED_TRACE("4 distinct ports");
        static constexpr uint64_t PORT_MASK = 0xF;
        const auto num_ports = static_cast<uint32_t>(std::popcount(PORT_MASK));
        auto slot_data = make_single_section_slot({
                .num_prbc = 50,
                .start_symbol = 0,
                .num_symbol = 1,
                .port_mask = PORT_MASK,
        });

        auto builder = ExpectedBuilder(params)
                               .frame(DEFAULT_FRAME_ID, DEFAULT_SUBFRAME_ID, DEFAULT_SLOT_ID)
                               .enable_cpu_comm(params.total_num_flows);
        for (uint16_t i = 0; i < num_ports; ++i) {
            builder.message(
                    {.num_prbu = 50, .section_id = 1, .flow_idx = i, .num_packets = std::nullopt});
        }

        PartialUplaneSlotBuffer out;
        const auto ec = convert(slot_data, params, out);
        ASSERT_FALSE(ec) << ec.message();
        EXPECT_TRUE(expect_partial_uplane_eq(out, builder.build()));

        EXPECT_EQ(out.info.flowInfo_slot.num_flows, num_ports);
        for (uint32_t i = 0; i < num_ports; ++i) {
            EXPECT_EQ(out.info.flowInfo_slot.flow_eaxcid[i], static_cast<int>(i));
            EXPECT_EQ(out.info.flowInfo_slot.flow_packet_count[i], pkts_50);
        }
    }

    {
        SCOPED_TRACE("2 msgs same port");
        auto slot_data = make_multi_msg_slot({
                {.section_id = 1},
                {.start_prbc = 50, .section_id = 2},
        });

        const auto expected =
                ExpectedBuilder(params)
                        .frame(DEFAULT_FRAME_ID, DEFAULT_SUBFRAME_ID, DEFAULT_SLOT_ID)
                        .enable_cpu_comm(params.total_num_flows)
                        .message({.num_prbu = 50, .section_id = 1, .num_packets = std::nullopt})
                        .message(
                                {.num_prbu = 50,
                                 .start_prbu = 50,
                                 .section_id = 2,
                                 .num_packets = std::nullopt})
                        .build();

        PartialUplaneSlotBuffer out;
        const auto ec = convert(slot_data, params, out);
        ASSERT_FALSE(ec) << ec.message();
        EXPECT_TRUE(expect_partial_uplane_eq(out, expected));

        // num_flows covers every configured DL flow (idle ones included).
        EXPECT_EQ(out.info.flowInfo_slot.num_flows, params.total_num_flows);
        EXPECT_EQ(out.info.flowInfo_slot.flow_eaxcid[0], 0);
        EXPECT_EQ(out.info.flowInfo_slot.flow_packet_count[0], pkts_50 * 2);
        EXPECT_EQ(out.info.flowInfo_slot.flow_eaxcid[1], -1);
        EXPECT_EQ(out.info.flowInfo_slot.flow_packet_count[1], 0);
    }

    {
        SCOPED_TRACE("only a non-zero flow index active: arrays indexed by flow index");
        // Regression: flow arrays must be indexed by DL flow index (not first-seen
        // order) and num_flows must span all configured flows, else the GPU-comm D2H
        // copy skips the active flow and no DL U-plane packets reach the RU.
        auto sparse_params = make_cpu_comm_params();
        sparse_params.dl_eaxcid_list.at(2) = 202;
        sparse_params.dl_flow_index_map.at(2) = 2;

        auto slot_data = make_single_section_slot({.num_prbc = 50, .port_mask = 0x4});
        PartialUplaneSlotBuffer out;
        const auto ec = convert(slot_data, sparse_params, out);
        ASSERT_FALSE(ec) << ec.message();

        EXPECT_EQ(out.info.flowInfo_slot.num_flows, sparse_params.total_num_flows);
        EXPECT_EQ(out.info.flowInfo_slot.flow_eaxcid[2], 202);
        EXPECT_EQ(out.info.flowInfo_slot.flow_packet_count[2], pkts_50);
        EXPECT_EQ(out.info.flowInfo_slot.sym_flow_packet_count[2][0], pkts_50);
        EXPECT_EQ(out.info.flowInfo_slot.cumulative_sym_flow_packet_count[2][1], pkts_50);
        EXPECT_EQ(out.info.flowInfo_slot.flow_eaxcid[0], -1);
        EXPECT_EQ(out.info.flowInfo_slot.flow_packet_count[0], 0);
    }

    {
        SCOPED_TRACE("2 ports 2 syms");
        auto slot_data = make_single_section_slot({
                .num_prbc = 50,
                .start_symbol = 0,
                .num_symbol = 2,
                .port_mask = 0x3,
        });

        const auto expected =
                ExpectedBuilder(params)
                        .frame(DEFAULT_FRAME_ID, DEFAULT_SUBFRAME_ID, DEFAULT_SLOT_ID)
                        .enable_cpu_comm(params.total_num_flows)
                        .message_range(
                                0,
                                2,
                                {.num_prbu = 50, .section_id = 1, .num_packets = std::nullopt})
                        .message_range(
                                0,
                                2,
                                {.num_prbu = 50,
                                 .section_id = 1,
                                 .flow_idx = 1,
                                 .num_packets = std::nullopt})
                        .build();

        PartialUplaneSlotBuffer out;
        const auto ec = convert(slot_data, params, out);
        ASSERT_FALSE(ec) << ec.message();
        EXPECT_TRUE(expect_partial_uplane_eq(out, expected));

        EXPECT_EQ(out.info.flowInfo_slot.num_flows, params.total_num_flows);
        EXPECT_EQ(out.info.flowInfo_slot.flow_eaxcid[0], 0);
        EXPECT_EQ(out.info.flowInfo_slot.flow_eaxcid[1], 1);
        EXPECT_EQ(out.info.flowInfo_slot.flow_packet_count[0], pkts_50 * 2);
        EXPECT_EQ(out.info.flowInfo_slot.flow_packet_count[1], pkts_50 * 2);
    }

    {
        SCOPED_TRACE("modcomp compressed packet count");
        constexpr uint8_t IQ_WIDTH = 4;
        constexpr uint16_t NUM_PRBC = 13;
        auto mc_params = make_cpu_comm_params();
        mc_params.prbs_per_pkt_upl = 0;
        mc_params.mtu = 100;

        auto slot_data = make_single_section_slot({.num_prbc = NUM_PRBC, .port_mask = 0x1});
        mark_modcomp(slot_data, 0, IQ_WIDTH);

        PartialUplaneSlotBuffer out;
        auto result = aerial::oran::fill_partial_uplane_from_cplane(slot_data, mc_params, out.info);
        ASSERT_TRUE(result.has_value()) << result.error().message();
        ASSERT_EQ(result->size(), 1U);

        // Modcomp per-section packetization: prb_size = iq_width * 3,
        // prbs_per_pkt = (mtu - oran_hdr_size) / prb_size.
        const auto prb_size = static_cast<std::size_t>(IQ_WIDTH) * 3U;
        const auto prbs_per_pkt = (mc_params.mtu - mc_params.oran_hdr_size) / prb_size;
        const auto pkts = static_cast<uint16_t>((NUM_PRBC + prbs_per_pkt - 1) / prbs_per_pkt);

        EXPECT_EQ(out.info.ttl_pkts, pkts);
        EXPECT_EQ(out.info.section_info[0].num_packets, pkts);
        EXPECT_EQ(out.info.flowInfo_slot.flow_packet_count[0], pkts);
        EXPECT_EQ(out.info.flowInfo_slot.sym_flow_packet_count[0][0], pkts);
        EXPECT_EQ(out.info.flowInfo_slot.cumulative_sym_flow_packet_count[0][0], 0);
        EXPECT_EQ(out.info.flowInfo_slot.cumulative_sym_flow_packet_count[0][1], pkts);
    }

    {
        SCOPED_TRACE("CPU-comm mapped flow beyond total_num_flows");
        auto mc_params = make_cpu_comm_params();
        mc_params.total_num_flows = 1;
        mc_params.dl_flow_index_map.at(1) = 1; // port 1 maps to flow 1 > total=1

        auto slot_data = make_single_section_slot({.port_mask = 0x2});
        PartialUplaneSlotBuffer out;
        const auto ec = convert(slot_data, mc_params, out);
        EXPECT_EQ(ec, OranErrc::TooManyFlowsPerSlot);
    }

    {
        SCOPED_TRACE("CPU-comm non-default eAxC list distinct from flow map");
        // Guards against accidentally treating dl_eaxcid_list and
        // dl_flow_index_map as the same array: eAxC ids identify the wire-level
        // flow, whereas mapped flow indices are compact per-direction indices.
        auto mc_params = make_cpu_comm_params();
        mc_params.num_ports = 4;
        mc_params.total_num_flows = 2;
        mc_params.dl_eaxcid_list.at(1) = 101;
        mc_params.dl_eaxcid_list.at(3) = 303;
        mc_params.dl_flow_index_map.at(1) = 0;
        mc_params.dl_flow_index_map.at(3) = 1;

        auto slot_data = make_single_section_slot({.num_prbc = 50, .port_mask = 0xA});
        PartialUplaneSlotBuffer out;
        const auto ec = convert(slot_data, mc_params, out);
        ASSERT_FALSE(ec) << ec.message();

        const auto pkts = expected_packets(50);
        ASSERT_EQ(out.info.flowInfo_slot.num_flows, 2U);
        EXPECT_EQ(out.info.flowInfo_slot.flow_eaxcid[0], 101);
        EXPECT_EQ(out.info.flowInfo_slot.flow_eaxcid[1], 303);
        EXPECT_EQ(out.info.flowInfo_slot.flow_packet_count[0], pkts);
        EXPECT_EQ(out.info.flowInfo_slot.flow_packet_count[1], pkts);
        // Compact flow indices 0 and 1 — not physical ports 1 and 3.
        EXPECT_EQ(out.info.flowInfo_slot.sym_flow_packet_count[0][0], pkts);
        EXPECT_EQ(out.info.flowInfo_slot.sym_flow_packet_count[1][0], pkts);
        EXPECT_EQ(out.info.flowInfo_slot.cumulative_sym_flow_packet_count[0][1], pkts);
        EXPECT_EQ(out.info.flowInfo_slot.cumulative_sym_flow_packet_count[1][1], pkts);
    }
}

TEST(CPlaneToUPlane, CommViaCpuPrefixSum) {
    const auto params = make_cpu_comm_params();

    std::vector<MsgDef> msgs;
    for (uint8_t sym = 0; sym < 4; ++sym) {
        msgs.push_back({
                .section_id = static_cast<uint16_t>(sym + 1),
                .start_symbol = sym,
                .port_mask = 0x3,
        });
    }
    auto slot_data = make_multi_msg_slot(msgs);

    auto builder = ExpectedBuilder(params)
                           .frame(DEFAULT_FRAME_ID, DEFAULT_SUBFRAME_ID, DEFAULT_SLOT_ID)
                           .enable_cpu_comm(params.total_num_flows);
    for (uint8_t sym = 0; sym < 4; ++sym) {
        builder.message(
                {.symbol = sym,
                 .num_prbu = 50,
                 .section_id = static_cast<uint16_t>(sym + 1),
                 .num_packets = std::nullopt});
        builder.message(
                {.symbol = sym,
                 .num_prbu = 50,
                 .section_id = static_cast<uint16_t>(sym + 1),
                 .flow_idx = 1,
                 .num_packets = std::nullopt});
    }

    PartialUplaneSlotBuffer out;
    const auto ec = convert(slot_data, params, out);
    ASSERT_FALSE(ec) << ec.message();
    EXPECT_TRUE(expect_partial_uplane_eq(out, builder.build()));

    const auto pkts = expected_packets(50);

    for (uint32_t flow = 0; flow < 2; ++flow) {
        SCOPED_TRACE(flow);
        EXPECT_EQ(out.info.flowInfo_slot.cumulative_sym_flow_packet_count[flow][0], 0);
        for (uint32_t sym = 1; sym < PARTIAL_UPLANE_SYMBOLS_PER_SLOT; ++sym) {
            SCOPED_TRACE(sym);
            const auto expected_cum =
                    out.info.flowInfo_slot.cumulative_sym_flow_packet_count[flow][sym - 1] +
                    out.info.flowInfo_slot.sym_flow_packet_count[flow][sym - 1];
            EXPECT_EQ(
                    out.info.flowInfo_slot.cumulative_sym_flow_packet_count[flow][sym],
                    expected_cum);
        }
        for (uint32_t sym = 0; sym < 4; ++sym) {
            EXPECT_EQ(
                    out.info.flowInfo_slot.sym_flow_packet_count[flow][sym],
                    static_cast<int>(pkts));
        }
        for (uint32_t sym = 4; sym < PARTIAL_UPLANE_SYMBOLS_PER_SLOT; ++sym) {
            EXPECT_EQ(out.info.flowInfo_slot.sym_flow_packet_count[flow][sym], 0);
        }
    }
}

TEST(CPlaneToUPlane, CommViaCpuDisabledPreservation) {
    const auto params = make_default_params();

    auto slot_data = make_single_section_slot({
            .num_prbc = 50,
            .start_symbol = 0,
            .num_symbol = 1,
    });

    PartialUplaneSlotBuffer out;
    static constexpr int SENTINEL = 0x7F7F;
    for (auto &eaxcid : out.info.flowInfo_slot.flow_eaxcid) {
        eaxcid = SENTINEL;
    }
    for (auto &pkt_count : out.info.flowInfo_slot.flow_packet_count) {
        pkt_count = SENTINEL;
    }
    out.info.flowInfo_slot.num_flows = 99;

    const auto ec = convert(slot_data, params, out);
    ASSERT_FALSE(ec) << ec.message();

    EXPECT_EQ(out.info.ttl_pkts, 0U);
    EXPECT_EQ(out.info.syms_with_packets, 0U);
    EXPECT_EQ(out.info.total_num_flows, 0U);

    for (const auto &eaxcid : out.info.flowInfo_slot.flow_eaxcid) {
        EXPECT_EQ(eaxcid, SENTINEL);
    }
    for (const auto &pkt_count : out.info.flowInfo_slot.flow_packet_count) {
        EXPECT_EQ(pkt_count, SENTINEL);
    }
    EXPECT_EQ(out.info.flowInfo_slot.num_flows, 99U);
}

TEST(CPlaneToUPlane, ErrorCases) {
    struct Case final {
        std::string_view label;
        uint8_t start_symbol{};
        uint8_t num_symbol{1};
        OranErrc expected_error{};
    };

    const std::array symbol_error_cases{
            Case{"symbol_id >= 14 (start=13, num=2)", 13, 2, OranErrc::SymbolIdExceedsSlotBoundary},
            Case{"symbol_id >= 14 (start=14, num=1)", 14, 1, OranErrc::SymbolIdExceedsSlotBoundary},
    };

    const auto params = make_default_params();

    for (const auto &tc : symbol_error_cases) {
        SCOPED_TRACE(tc.label);

        auto slot_data = make_single_section_slot({
                .num_prbc = 50,
                .start_symbol = tc.start_symbol,
                .num_symbol = tc.num_symbol,
        });

        PartialUplaneSlotBuffer out;
        const auto ec = convert(slot_data, params, out);
        EXPECT_EQ(ec, tc.expected_error);
    }

    {
        SCOPED_TRACE("uncompressed prbs_per_pkt_upl=0 with non-empty slot");
        auto zero_prbs_params = make_default_params();
        zero_prbs_params.prbs_per_pkt_upl = 0;

        auto slot_data = make_single_section_slot({});
        PartialUplaneSlotBuffer out;
        const auto ec = convert(slot_data, zero_prbs_params, out);
        EXPECT_EQ(ec, OranErrc::InvalidPrbsPerPacket);
    }

    {
        SCOPED_TRACE("too many messages per symbol");
        static constexpr uint32_t MSGS_NEEDED = TMP_MAX_MESSAGES_PER_SYMBOL + 1;
        std::vector<MsgDef> msgs;
        msgs.reserve(MSGS_NEEDED);
        for (uint32_t i = 0; i < MSGS_NEEDED; ++i) {
            msgs.push_back({
                    .num_prbc = 1,
                    .section_id = static_cast<uint16_t>(i),
            });
        }
        auto slot_data = make_multi_msg_slot(msgs);

        PartialUplaneSlotBuffer out;
        const auto ec = convert(slot_data, params, out);
        EXPECT_EQ(ec, OranErrc::TooManyMessagesPerSymbol);
    }

    // General UplaneConversionParams validation (non-modcomp).
    struct GeneralParamErrorCase final {
        std::string_view label;
        uint16_t num_ports{4};
        uint64_t port_mask{0x1};
        uint16_t remap_port{};
        uint16_t mapped_flow{};
        bool override_flow_map{};
        bool comm_via_cpu{};
        std::uint32_t total_num_flows{4};
        OranErrc expected_error{};
    };
    const std::array general_param_error_cases{
            GeneralParamErrorCase{
                    .label = "port mask references port >= num_ports",
                    .num_ports = 2,
                    .port_mask = 0x4,
                    .expected_error = OranErrc::TooManyFlowsPerSlot},
            GeneralParamErrorCase{
                    .label = "mapped flow >= PARTIAL_UPLANE_MAX_FLOWS",
                    .remap_port = 0,
                    .mapped_flow = PARTIAL_UPLANE_MAX_FLOWS,
                    .override_flow_map = true,
                    .expected_error = OranErrc::TooManyFlowsPerSlot},
            GeneralParamErrorCase{
                    .label = "num_ports > PARTIAL_UPLANE_MAX_FLOWS",
                    .num_ports = PARTIAL_UPLANE_MAX_FLOWS + 1,
                    .expected_error = OranErrc::TooManyFlowsPerSlot},
            GeneralParamErrorCase{
                    .label = "CPU-comm total_num_flows > PARTIAL_UPLANE_MAX_FLOWS",
                    .comm_via_cpu = true,
                    .total_num_flows = PARTIAL_UPLANE_MAX_FLOWS + 1,
                    .expected_error = OranErrc::TooManyFlowsPerSlot},
    };
    for (const auto &tc : general_param_error_cases) {
        SCOPED_TRACE(tc.label);
        auto error_params = make_default_params();
        error_params.num_ports = tc.num_ports;
        error_params.comm_via_cpu = tc.comm_via_cpu;
        error_params.total_num_flows = tc.total_num_flows;
        if (tc.override_flow_map) {
            error_params.dl_flow_index_map.at(tc.remap_port) = tc.mapped_flow;
        }
        auto slot_data = make_single_section_slot({.port_mask = tc.port_mask});
        PartialUplaneSlotBuffer out;
        const auto ec = convert(slot_data, error_params, out);
        EXPECT_EQ(ec, tc.expected_error);
    }

    // Modcomp-specific error cases. iq_width * 3 drives per-section PRB size;
    // mtu drives prbs_per_pkt.
    struct ModCompErrorCase final {
        std::string_view label;
        std::uint8_t iq_width{};
        std::uint16_t mtu{};
        AttachBacking attach_backing{AttachBacking::Yes};
        OranErrc expected_error{};
    };
    const std::array modcomp_error_cases{
            ModCompErrorCase{
                    .label = "modcomp MTU too small for one PRB",
                    .iq_width = 4,
                    .mtu = 39,
                    .expected_error = OranErrc::InvalidPrbsPerPacket},
            ModCompErrorCase{
                    .label = "modcomp PRB size overflows uint8",
                    .iq_width = 86,
                    .mtu = 9000,
                    .expected_error = OranErrc::InvalidParameter},
            ModCompErrorCase{
                    .label = "modcomp missing backing storage",
                    .iq_width = 4,
                    .mtu = 9000,
                    .attach_backing = AttachBacking::No,
                    .expected_error = OranErrc::InvalidParameter},
    };
    for (const auto &tc : modcomp_error_cases) {
        SCOPED_TRACE(tc.label);
        auto error_params = make_default_params();
        error_params.mtu = tc.mtu;
        auto slot_data = make_single_section_slot({});
        mark_modcomp(slot_data, 0, tc.iq_width);
        PartialUplaneSlotBuffer out{tc.attach_backing};
        const auto ec = convert(slot_data, error_params, out);
        EXPECT_EQ(ec, tc.expected_error);
    }
}

TEST(CPlaneToUPlane, QpClockIdPassthrough) {
    struct Case final {
        std::string_view label;
        uint32_t qp_clock_id{};
    };

    const std::array test_cases{
            Case{"zero", 0},
            Case{"one", 1},
            Case{"max uint32", UINT32_MAX},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.label);

        auto params = make_default_params();
        params.qp_clock_id = tc.qp_clock_id;

        CPlaneSlotData slot_data;
        PartialUplaneSlotBuffer out;
        const auto ec = convert(slot_data, params, out);
        ASSERT_FALSE(ec) << ec.message();
        EXPECT_TRUE(expect_partial_uplane_eq(out, ExpectedBuilder(params).build()));
    }
}

TEST(CPlaneToUPlane, LargePortMaskStress) {
    auto params = make_default_params();
    params.num_ports = 32;

    auto slot_data = make_single_section_slot({
            .num_prbc = 25,
            .start_symbol = 0,
            .num_symbol = 1,
            .port_mask = 0xFFFFFFFF,
            .section_id = 1,
    });

    auto builder =
            ExpectedBuilder(params).frame(DEFAULT_FRAME_ID, DEFAULT_SUBFRAME_ID, DEFAULT_SLOT_ID);
    for (uint16_t i = 0; i < params.num_ports; ++i) {
        builder.message(
                {.num_prbu = 25, .section_id = 1, .flow_idx = i, .num_packets = std::nullopt});
    }

    PartialUplaneSlotBuffer out;
    const auto ec = convert(slot_data, params, out);
    ASSERT_FALSE(ec) << ec.message();
    EXPECT_TRUE(expect_partial_uplane_eq(out, builder.build()));
}

TEST(CPlaneToUPlane, NoModCompEmissionPreservesBackingPointer) {
    // Caller-owned backing storage contract: when no modcomp section emits,
    // the backing pointer must remain attached and its contents zeroed.
    const auto params = make_default_params();
    auto slot_data = make_single_section_slot({});

    PartialUplaneSlotBuffer out;
    for (auto &sym_backing : out.backing) {
        sym_backing.mod_comp_enabled[0] = 1;
        sym_backing.prb_size_upl[0] = 99;
    }
    slot_data.modcomp_uplane_entries.push_back(
            ModCompUplaneConfigEntry{.flow_index = 77, .symbol_id = 88});
    slot_data.modcomp_mergeable_entry_indices.push_back(0);

    auto result = aerial::oran::fill_partial_uplane_from_cplane(slot_data, params, out.info);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    EXPECT_TRUE(result->empty());
    EXPECT_TRUE(slot_data.modcomp_uplane_entries.empty());
    EXPECT_TRUE(slot_data.modcomp_mergeable_entry_indices.empty());
    for (std::size_t sym = 0; sym < out.backing.size(); ++sym) {
        SCOPED_TRACE(sym);
        EXPECT_EQ(gsl_lite::at(out.info.message_info, sym).mod_comp_params, &out.backing.at(sym));
        EXPECT_EQ(gsl_lite::at(out.backing.at(sym).mod_comp_enabled, 0), 0);
        EXPECT_EQ(gsl_lite::at(out.backing.at(sym).prb_size_upl, 0), 0);
    }
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-type-union-access)

} // namespace
