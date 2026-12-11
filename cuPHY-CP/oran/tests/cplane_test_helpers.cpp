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
#include <optional>
#include <vector>

#include <aerial-fh-driver/oran.hpp>

#include <fmt/format.h>
#include <gtest/gtest.h>

#include "cplane_test_helpers.hpp"
#include "oran/cplane_types.hpp"
#include "oran/modcomp_utils.hpp"

namespace {

aerial::oran::PacketHeaderTemplate create_header_template() {
    // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
    aerial::oran::PacketHeaderTemplate header_template{};

    header_template.ecpri.ecpriVersion = ORAN_DEF_ECPRI_VERSION;
    header_template.ecpri.ecpriReserved = ORAN_DEF_ECPRI_RESERVED;
    header_template.ecpri.ecpriConcatenation = ORAN_ECPRI_CONCATENATION_NO;
    header_template.ecpri.ecpriMessage = ECPRI_MSG_TYPE_RTC;

    return header_template;
    // NOLINTEND(cppcoreguidelines-pro-type-union-access)
}

} // namespace

namespace aerial::oran::test {

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-type-union-access)

aerial::oran::CPlaneSlotData create_basic_cplane_msg(
        std::uint8_t section_type,
        std::uint8_t num_sections,
        bool has_extensions,
        oran_pkt_dir direction) {

    aerial::oran::CPlaneSlotData slot_data;

    // Create sections in the pool
    for (std::uint8_t i = 0; i < num_sections; ++i) {
        aerial::oran::OranCPlaneSectionInfo section{};
        section.sect_1.sectionId = i + 1;
        section.sect_1.rb = 0;
        section.sect_1.symInc = 1;
        section.sect_1.startPrbc = i * 10;
        section.sect_1.numPrbc = 10;
        section.sect_1.reMask = 0xFFF;
        section.sect_1.numSymbol = 1;
        section.sect_1.ef = has_extensions ? 1 : 0;
        section.sect_1.beamId = i;
        slot_data.sections.push_back(section);
    }

    // Create message info
    aerial::oran::OranCPlaneMsgInfo info{};

    // Set up common header
    auto &radio_hdr = info.section_common_hdr.sect_1_common_hdr.radioAppHdr;
    radio_hdr.filterIndex = 0;
    radio_hdr.frameId = 42;
    radio_hdr.subframeId = 5;
    radio_hdr.slotId = 3;
    radio_hdr.startSymbolId = 2;
    radio_hdr.numberOfSections = num_sections;
    radio_hdr.sectionType = section_type;
    radio_hdr.payloadVersion = 1;
    radio_hdr.dataDirection = direction;

    // Set message properties
    info.data_direction = direction;
    if (has_extensions) {
        info.section_ext_mask =
                aerial::oran::SectionExtMask::Ext5 | aerial::oran::SectionExtMask::Ext11;
    }
    info.num_sections = num_sections;
    info.section_pool_offset = 0;
    info.tx_window_start = 1000000ULL;
    info.port_mask = 1; // Single antenna port for testing

    slot_data.msg_infos.push_back(info);
    return slot_data;
}

aerial::oran::CPlaneSlotData create_cplane_msg_with_extensions() {
    aerial::oran::CPlaneSlotData slot_data;

    // Create two sections
    for (std::uint8_t i = 0; i < 2; ++i) {
        aerial::oran::OranCPlaneSectionInfo section{};
        section.sect_1.sectionId = i + 1;
        section.sect_1.rb = 0;
        section.sect_1.symInc = 1;
        section.sect_1.startPrbc = i * 10;
        section.sect_1.numPrbc = 10;
        section.sect_1.reMask = 0xFFF;
        section.sect_1.numSymbol = 1;
        section.sect_1.ef = 1;
        section.sect_1.beamId = i;
        slot_data.sections.push_back(section);
    }

    // Add extension type 5 to second section
    slot_data.sections[1].ext5_hdr.extType = ORAN_CMSG_SECTION_EXT_TYPE_5;
    slot_data.sections[1].ext5_hdr.ef = 0;
    slot_data.sections[1].ext5_wire.populate(
            aerial::oran::ModCompSectionParams{.re_mask = 0x123, .scale_offset = 0x456, .csf = 1});
    slot_data.sections[1].ext_mask |= aerial::oran::SectionExtMask::Ext5;

    // Create message info
    aerial::oran::OranCPlaneMsgInfo info{};
    auto &radio_hdr = info.section_common_hdr.sect_1_common_hdr.radioAppHdr;
    radio_hdr.filterIndex = 0;
    radio_hdr.frameId = 42;
    radio_hdr.subframeId = 5;
    radio_hdr.slotId = 3;
    radio_hdr.startSymbolId = 2;
    radio_hdr.numberOfSections = 2;
    radio_hdr.sectionType = ORAN_CMSG_SECTION_TYPE_1;
    radio_hdr.payloadVersion = 1;
    radio_hdr.dataDirection = DIRECTION_DOWNLINK;

    info.data_direction = DIRECTION_DOWNLINK;
    info.section_ext_mask = aerial::oran::SectionExtMask::Ext5;
    info.num_sections = 2;
    info.section_pool_offset = 0;
    info.tx_window_start = 1000000ULL;
    info.port_mask = 1; // Single antenna port for testing

    slot_data.msg_infos.push_back(info);
    return slot_data;
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-type-union-access)

TestContext::TestContext(std::uint8_t antenna_port_index)
        : flow(create_header_template(), antenna_port_index) {}

void expect_section_eq(
        const aerial::oran::OranCPlaneSectionInfo &actual,
        const aerial::oran::OranCPlaneSectionInfo &expected,
        const std::size_t section_index) {
    SCOPED_TRACE(fmt::format("section[{}]", section_index));

    // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
    // Bitfield types from aerial-fh-driver: use .get() for const access
    EXPECT_EQ(actual.sect_1.sectionId.get(), expected.sect_1.sectionId.get()) << "sectionId";
    EXPECT_EQ(actual.sect_1.rb.get(), expected.sect_1.rb.get()) << "rb";
    EXPECT_EQ(actual.sect_1.symInc.get(), expected.sect_1.symInc.get()) << "symInc";
    EXPECT_EQ(actual.sect_1.startPrbc.get(), expected.sect_1.startPrbc.get()) << "startPrbc";
    EXPECT_EQ(actual.sect_1.numPrbc.get(), expected.sect_1.numPrbc.get()) << "numPrbc";
    EXPECT_EQ(actual.sect_1.reMask.get(), expected.sect_1.reMask.get()) << "reMask";
    EXPECT_EQ(actual.sect_1.numSymbol.get(), expected.sect_1.numSymbol.get()) << "numSymbol";
    EXPECT_EQ(actual.sect_1.ef.get(), expected.sect_1.ef.get()) << "ef";
    EXPECT_EQ(actual.sect_1.beamId.get(), expected.sect_1.beamId.get()) << "beamId";
    // NOLINTEND(cppcoreguidelines-pro-type-union-access)

    EXPECT_EQ(actual.beam_mapping, expected.beam_mapping);
    EXPECT_EQ(actual.csirs_of_multiplex_pdsch_csirs, expected.csirs_of_multiplex_pdsch_csirs);
    EXPECT_EQ(actual.section_id_lookback_index, expected.section_id_lookback_index);

    const bool actual_has_ext5 =
            aerial::oran::has_ext(actual.ext_mask, aerial::oran::SectionExtMask::Ext5);
    const bool expected_has_ext5 =
            aerial::oran::has_ext(expected.ext_mask, aerial::oran::SectionExtMask::Ext5);
    EXPECT_EQ(actual_has_ext5, expected_has_ext5);
    if (actual_has_ext5 && expected_has_ext5) {
        // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
        EXPECT_EQ(actual.ext5_hdr.extType.get(), expected.ext5_hdr.extType.get()) << "ext5 extType";
        EXPECT_EQ(actual.ext5_hdr.ef.get(), expected.ext5_hdr.ef.get()) << "ext5 ef";

        const auto [a_s1, a_s2] = actual.ext5_wire.extract();
        const auto [e_s1, e_s2] = expected.ext5_wire.extract();
        // NOLINTEND(cppcoreguidelines-pro-type-union-access)

        EXPECT_EQ(a_s1.re_mask, e_s1.re_mask) << "ext5 section1 re_mask";
        EXPECT_EQ(a_s1.scale_offset, e_s1.scale_offset) << "ext5 section1 scale_offset";
        EXPECT_EQ(a_s1.csf, e_s1.csf) << "ext5 section1 csf";
        EXPECT_EQ(a_s2.re_mask, e_s2.re_mask) << "ext5 section2 re_mask";
        EXPECT_EQ(a_s2.scale_offset, e_s2.scale_offset) << "ext5 section2 scale_offset";
        EXPECT_EQ(a_s2.csf, e_s2.csf) << "ext5 section2 csf";
    }

    EXPECT_EQ(
            has_ext(actual.ext_mask, aerial::oran::SectionExtMask::Ext11),
            has_ext(expected.ext_mask, aerial::oran::SectionExtMask::Ext11));

    EXPECT_EQ(actual.modcomp_scaling.has_value(), expected.modcomp_scaling.has_value());
    if (actual.modcomp_scaling.has_value() && expected.modcomp_scaling.has_value()) {
        const auto &a_sc = *actual.modcomp_scaling;
        const auto &e_sc = *expected.modcomp_scaling;
        EXPECT_NEAR(a_sc.scaling_value_0, e_sc.scaling_value_0, 1e-4F) << "modcomp scaling_value_0";
        EXPECT_EQ(a_sc.scaling_value_1.has_value(), e_sc.scaling_value_1.has_value())
                << "modcomp scaling_value_1 presence";
        if (a_sc.scaling_value_1.has_value() && e_sc.scaling_value_1.has_value()) {
            EXPECT_NEAR(*a_sc.scaling_value_1, *e_sc.scaling_value_1, 1e-4F)
                    << "modcomp scaling_value_1";
        }
        EXPECT_EQ(a_sc.csf_1, e_sc.csf_1) << "modcomp csf_1";
        EXPECT_EQ(a_sc.re_mask_1, e_sc.re_mask_1) << "modcomp re_mask_1";
        EXPECT_EQ(a_sc.iq_width, e_sc.iq_width) << "modcomp iq_width";
        EXPECT_EQ(a_sc.num_sections, e_sc.num_sections) << "modcomp num_sections";
        EXPECT_EQ(a_sc.qam_order, e_sc.qam_order) << "modcomp qam_order";
    }
}

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-type-union-access)

aerial::oran::OranCPlaneSectionInfo ExpectedSectionBuilder::build() const {
    aerial::oran::OranCPlaneSectionInfo section{};

    section.sect_1.sectionId = section_id;
    section.sect_1.startPrbc = start_prbc;
    section.sect_1.numPrbc = num_prbc;
    section.sect_1.reMask = re_mask;
    section.sect_1.numSymbol = num_symbol;
    section.sect_1.ef = ef;
    section.sect_1.beamId = 0;
    section.sect_1.rb = 0;
    section.sect_1.symInc = 0;

    section.beam_mapping = beam_mapping;
    section.csirs_of_multiplex_pdsch_csirs = csirs_of_mux;
    section.section_id_lookback_index = lookback_index;

    if (ext5) {
        section.ext5_hdr.extType = ORAN_CMSG_SECTION_EXT_TYPE_5;
        section.ext5_hdr.ef = ext5->ext5_ef;

        const aerial::oran::ModCompSectionParams s1{
                .re_mask = ext5->s1_re_mask,
                .scale_offset = ext5->s1_scale_offset,
                .csf = ext5->s1_csf,
        };
        if (ext5->s2_re_mask != 0) {
            const aerial::oran::ModCompSectionParams s2{
                    .re_mask = ext5->s2_re_mask,
                    .scale_offset = ext5->s2_scale_offset,
                    .csf = ext5->s2_csf,
            };
            section.ext5_wire.populate(s1, s2);
        } else {
            section.ext5_wire.populate(s1);
        }
        section.ext_mask |= aerial::oran::SectionExtMask::Ext5;
    }

    if (scaling) {
        section.modcomp_scaling = aerial::oran::OranCPlaneSectionInfo::ModCompScalingInfo{
                .scaling_value_0 = scaling->scaling_value_0,
                .scaling_value_1 = scaling->scaling_value_1,
                .csf_1 = scaling->csf_1,
                .re_mask_1 = scaling->re_mask_1,
                .iq_width = scaling->iq_width,
                .num_sections = scaling->num_sections,
                .qam_order = scaling->qam_order,
        };
    }

    return section;
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-type-union-access)

} // namespace aerial::oran::test
