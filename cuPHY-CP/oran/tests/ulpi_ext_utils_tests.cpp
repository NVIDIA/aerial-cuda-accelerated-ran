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

#include <array>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <string_view>

#include <gtest/gtest.h>

#include "oran/oran_errors.hpp"
#include "oran/ulpi_ext_utils.hpp"

namespace {

using aerial::oran::configure_ulpi_ext_headers;
using aerial::oran::extension_ext_len;
using aerial::oran::MAX_ULPI_LAYERS;
using aerial::oran::OranErrc;
using aerial::oran::padded_extension_bytes;
using aerial::oran::populate_se10;
using aerial::oran::populate_se24;
using aerial::oran::se10_unpadded_bytes;
using aerial::oran::se24_unpadded_bytes;
using aerial::oran::ULPI_UEID_NON_UE_SENTINEL;
using aerial::oran::UlpiExt10Wire;
using aerial::oran::UlpiExt24Config;
using aerial::oran::UlpiExt24Wire;
using aerial::oran::UlpiLayerTable;

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)
// NOLINTBEGIN(cppcoreguidelines-pro-type-union-access) - tests read back the packed
// wire-format union bit-fields written by production code to verify the layout;
// converting the packed structs under test to variants would defeat the test.

[[nodiscard]] UlpiLayerTable make_layers(const std::uint8_t num_layers) {
    UlpiLayerTable table{};
    table.num_layers = num_layers;
    for (std::uint8_t i = 0; i < num_layers; ++i) {
        table.layers.at(i).ue_id = static_cast<std::uint16_t>(0x10U + i);
        table.layers.at(i).port_list_index = static_cast<std::uint8_t>(i + 1U);
        table.layers.at(i).dmrs_port_number = i;
    }
    return table;
}

TEST(UlpiExtUtils, Se10ExtLenAndPaddingByLayerCount) {
    for (std::uint8_t n = 2; n <= static_cast<std::uint8_t>(MAX_ULPI_LAYERS); ++n) {
        SCOPED_TRACE(static_cast<int>(n));
        UlpiExt10Wire wire{};
        const auto result = populate_se10(wire, make_layers(n));
        ASSERT_TRUE(result.has_value()) << result.error().message();

        const auto unpadded = se10_unpadded_bytes(n);
        const auto padded = padded_extension_bytes(unpadded);
        EXPECT_EQ(static_cast<std::size_t>(wire.size) + sizeof(oran_cmsg_ext_hdr), padded);
        EXPECT_EQ((sizeof(oran_cmsg_ext_hdr) + wire.size) % 4U, 0U);
        EXPECT_EQ(wire.data.at(0), extension_ext_len(unpadded));
        EXPECT_EQ(static_cast<std::size_t>(wire.data.at(0)) * 4U, padded);

        for (std::size_t i = unpadded - sizeof(oran_cmsg_ext_hdr); i < wire.size; ++i) {
            EXPECT_EQ(wire.data.at(i), 0U) << "padding byte " << i;
        }
    }
}

TEST(UlpiExtUtils, Se24ExtLenAndPaddingByLayerCount) {
    const UlpiExt24Config cfg{
            .dmrs_symbol_mask = 0x0004,
            .scrambling = 0x1234,
            .nscid = 1,
            .first_prb = 10,
            .last_prb = 20,
    };
    for (std::uint8_t n = 1; n <= static_cast<std::uint8_t>(MAX_ULPI_LAYERS); ++n) {
        SCOPED_TRACE(static_cast<int>(n));
        UlpiExt24Wire wire{};
        const auto result = populate_se24(wire, make_layers(n), cfg);
        ASSERT_TRUE(result.has_value()) << result.error().message();

        const auto unpadded = se24_unpadded_bytes(n);
        const auto padded = padded_extension_bytes(unpadded);
        EXPECT_EQ(static_cast<std::size_t>(wire.size) + sizeof(oran_cmsg_ext_hdr), padded);
        EXPECT_EQ((sizeof(oran_cmsg_ext_hdr) + wire.size) % 4U, 0U);
        EXPECT_EQ(wire.data.at(0), extension_ext_len(unpadded));
        EXPECT_EQ(static_cast<std::size_t>(wire.data.at(0)) * 4U, padded);
    }
}

TEST(UlpiExtUtils, Se10PacksOranHppStructs) {
    UlpiExt10Wire wire{};
    ASSERT_TRUE(populate_se10(wire, make_layers(2)).has_value());

    oran_cmsg_sect_ext_type_10 common{};
    std::memcpy(&common, wire.data.data(), sizeof(common));
    EXPECT_EQ(common.beamGroupType.get(), ORAN_CMSG_SECT_EXT_TYPE_10_BEAM_GROUP_TYPE_11);
    EXPECT_EQ(common.numPortc.get(), 2U);

    oran_cmsg_sect_ext_type_10_bgt11 prefix{};
    std::memcpy(&prefix, std::next(wire.data.data(), sizeof(common)), sizeof(prefix));
    EXPECT_EQ(prefix.firstPortListIndex, 1U);

    oran_cmsg_sect_ext_type_10_bgt11_member member{};
    std::memcpy(
            &member, std::next(wire.data.data(), sizeof(common) + sizeof(prefix)), sizeof(member));
    EXPECT_EQ(member.beamIdOrUeId.get(), 0x11U);
    EXPECT_EQ(member.portListIndex, 2U);
}

TEST(UlpiExtUtils, Se24LeadAndContinuation) {
    const UlpiExt24Config cfg{
            .dmrs_symbol_mask = 0x0804,
            .scrambling = 0xABCD,
            .nscid = 0,
            .first_prb = 0,
            .last_prb = 300,
    };
    UlpiExt24Wire wire{};
    ASSERT_TRUE(populate_se24(wire, make_layers(2), cfg).has_value());

    oran_cmsg_sect_ext_type_24 hdr{};
    std::memcpy(&hdr, wire.data.data(), sizeof(hdr));
    EXPECT_EQ(hdr.aIpnPerSym.get(), 0U);
    EXPECT_EQ(hdr.antDmrsSnr.get(), 0U);
    EXPECT_EQ(hdr.userGroupSize.get(), 0U);
    EXPECT_EQ(hdr.userGroupId, 0U);

    oran_cmsg_sect_ext_type_24_entry_type_2 lead{};
    std::memcpy(&lead, std::next(wire.data.data(), sizeof(hdr)), sizeof(lead));
    EXPECT_EQ(lead.entryType.get(), ORAN_CMSG_SECT_EXT_TYPE_24_ENTRY_TYPE_2);
    EXPECT_EQ(lead.dmrsPortNumber.get(), 0U);
    EXPECT_EQ(lead.ueIdReset.get(), 1U);
    EXPECT_EQ(lead.posMeas.get(), 0U);
    EXPECT_EQ(lead.dmrsSymbolMask.get(), 0x0804U);
    EXPECT_EQ(lead.nscid.get(), 0U);
    EXPECT_EQ(lead.dType.get(), 0U);
    EXPECT_EQ(lead.cdmWithoutData.get(), 2U);
    EXPECT_EQ(lead.lambda.get(), 0U);
    EXPECT_EQ(lead.firstPrb.get(), 0U);
    EXPECT_EQ(lead.lastPrbHigh.get(), 1U);
    EXPECT_EQ(lead.lastPrbLow, 0x2CU);
    EXPECT_EQ(lead.numUeSym.get(), 0U);
    EXPECT_EQ(lead.reservedTail, 0U);

    const auto *scrambling_be = std::next(wire.data.data(), sizeof(hdr) + 3U);
    EXPECT_EQ(*scrambling_be, 0xAB);
    EXPECT_EQ(*std::next(scrambling_be), 0xCD);

    oran_cmsg_sect_ext_type_24_entry_type_0_1 cont{};
    std::memcpy(&cont, std::next(wire.data.data(), sizeof(hdr) + sizeof(lead)), sizeof(cont));
    EXPECT_EQ(cont.entryType.get(), ORAN_CMSG_SECT_EXT_TYPE_24_ENTRY_TYPE_1);
    EXPECT_EQ(cont.dmrsPortNumber.get(), 1U);
}

TEST(UlpiExtUtils, ExtHeaderChain) {
    oran_cmsg_ext_hdr se10{};
    oran_cmsg_ext_hdr se24{};
    configure_ulpi_ext_headers(se10, se24, true);
    EXPECT_EQ(se10.extType.get(), ORAN_CMSG_SECTION_EXT_TYPE_10);
    EXPECT_EQ(se10.ef.get(), 1U);
    EXPECT_EQ(se24.extType.get(), ORAN_CMSG_SECTION_EXT_TYPE_24);
    EXPECT_EQ(se24.ef.get(), 0U);

    configure_ulpi_ext_headers(se10, se24, false);
    EXPECT_EQ(se10.ef.get(), 0U);
    EXPECT_EQ(se10.extType.get(), 0U);
    EXPECT_EQ(se24.extType.get(), ORAN_CMSG_SECTION_EXT_TYPE_24);
    EXPECT_EQ(se24.ef.get(), 0U);
}

// NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access) - this test uses no unions; ends the
// block above
TEST(UlpiExtUtils, RejectsInvalidContent) {
    // Each case asserts failure before reading .error(): on an engaged tl::expected that
    // accessor is undefined behaviour, so an unexpected success must stop the case here
    // rather than read through it.
    UlpiExt10Wire se10{};
    {
        const auto res = populate_se10(se10, make_layers(1));
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error(), OranErrc::Ext10BuildFailed);
    }

    auto zero_port = make_layers(2);
    zero_port.layers.at(1).port_list_index = 0;
    {
        const auto res = populate_se10(se10, zero_port);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error(), OranErrc::Ext10BuildFailed);
    }

    UlpiExt24Wire se24{};
    const UlpiLayerTable empty{};
    const UlpiExt24Config cfg{.last_prb = 1};
    {
        const auto res = populate_se24(se24, empty, cfg);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error(), OranErrc::Ext24BuildFailed);
    }

    auto sentinel = make_layers(1);
    sentinel.layers.at(0).ue_id = ULPI_UEID_NON_UE_SENTINEL;
    {
        const auto res = populate_se24(se24, sentinel, cfg);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error(), OranErrc::Ext24BuildFailed);
    }

    auto inverted = make_layers(1);
    const UlpiExt24Config bad_prb{.first_prb = 20, .last_prb = 10};
    {
        const auto res = populate_se24(se24, inverted, bad_prb);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error(), OranErrc::Ext24BuildFailed);
    }
}

TEST(UlpiExtUtils, CPlaneConfigDefaultsOff) {
    const aerial::oran::UlpiCPlaneConfig cfg{};
    EXPECT_FALSE(cfg.enabled());
    EXPECT_EQ(cfg.flags, aerial::oran::ULPI_CPLANE_FLAGS_DISABLED);
    EXPECT_TRUE(cfg.rx_eaxc_id_groups.empty());

    aerial::oran::UlpiCPlaneConfig on{};
    on.flags = aerial::oran::ULPI_CPLANE_FLAGS_ENABLED;
    EXPECT_TRUE(on.enabled());
}

TEST(UlpiExtUtils, TryAllocateBaseUeIdMatchesD1D2) {
    using aerial::oran::try_allocate_ulpi_base_ue_id;
    const auto id1 = try_allocate_ulpi_base_ue_id(1, 2, 0);
    ASSERT_TRUE(id1.has_value());
    EXPECT_EQ(*id1, 4U); // NOLINT(bugprone-unchecked-optional-access) ASSERT_TRUE above guards
    EXPECT_FALSE(try_allocate_ulpi_base_ue_id(0, 15, 0).has_value());
    EXPECT_FALSE(try_allocate_ulpi_base_ue_id(2, 14, 0).has_value());

    // The whole `[base, base | max_suffix]` span must stay clear of the sentinel: ordinal
    // 8191 at L=2 yields base 0x7FFC, whose layer 3 would be 0x7FFF.
    EXPECT_FALSE(try_allocate_ulpi_base_ue_id(8191, 2, 0).has_value());
    const auto last_ok = try_allocate_ulpi_base_ue_id(8190, 2, 0);
    ASSERT_TRUE(last_ok.has_value());
    // NOLINTNEXTLINE(bugprone-unchecked-optional-access) ASSERT_TRUE above guards
    EXPECT_EQ(*last_ok, 0x7FF8U);
}

// NOLINTEND(cppcoreguidelines-pro-type-union-access)
// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

} // namespace
