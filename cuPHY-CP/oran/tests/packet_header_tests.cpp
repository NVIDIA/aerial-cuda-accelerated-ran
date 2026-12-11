/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

#include <aerial-fh-driver/oran.hpp>
#include <rte_ether.h>

#include <gtest/gtest.h>

#include "oran/cplane_generator.hpp"
#include "oran/cplane_types.hpp"
#include "oran/cplane_utils.hpp"

namespace {

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

namespace oran = aerial::oran;

TEST(PacketHeaderTemplateTest, BasicHeaderCreation) {
    static constexpr rte_ether_addr SRC_MAC{{0x11, 0x22, 0x33, 0x44, 0x55, 0x66}};
    static constexpr rte_ether_addr DEST_MAC{{0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF}};
    static constexpr std::uint16_t TEST_VLAN_TCI = 0xe002;
    static constexpr std::uint16_t TEST_EAC_ID = 0x0304;

    const auto header =
            oran::create_packet_header_template(SRC_MAC, DEST_MAC, TEST_VLAN_TCI, TEST_EAC_ID);

    static constexpr std::size_t MAC_ADDR_SIZE = 6;
    for (std::size_t i = 0; i < MAC_ADDR_SIZE; ++i) {
        EXPECT_EQ(std::span{header.eth.src_addr.addr_bytes}[i], std::span{SRC_MAC.addr_bytes}[i]);
    }

    for (std::size_t i = 0; i < MAC_ADDR_SIZE; ++i) {
        EXPECT_EQ(std::span{header.eth.dst_addr.addr_bytes}[i], std::span{DEST_MAC.addr_bytes}[i]);
    }

    EXPECT_EQ(header.eth.ether_type, oran::cpu_to_be_16(RTE_ETHER_TYPE_VLAN));
}

TEST(PacketHeaderTemplateTest, VlanHeaderFields) {
    static constexpr rte_ether_addr SRC_MAC{{0x11, 0x22, 0x33, 0x44, 0x55, 0x66}};
    static constexpr rte_ether_addr DEST_MAC{{0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF}};
    static constexpr std::uint16_t TEST_VLAN_TCI = 0xe002;
    static constexpr std::uint16_t TEST_EAC_ID = 0x0304;

    const auto header =
            oran::create_packet_header_template(SRC_MAC, DEST_MAC, TEST_VLAN_TCI, TEST_EAC_ID);

    EXPECT_EQ(header.vlan.vlan_tci, oran::cpu_to_be_16(TEST_VLAN_TCI));
    EXPECT_EQ(header.vlan.eth_proto, oran::cpu_to_be_16(ETHER_TYPE_ECPRI));
}

TEST(PacketHeaderTemplateTest, EcpriHeaderFixedFields) {
    static constexpr rte_ether_addr SRC_MAC{{0x11, 0x22, 0x33, 0x44, 0x55, 0x66}};
    static constexpr rte_ether_addr DEST_MAC{{0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF}};
    static constexpr std::uint16_t TEST_VLAN_TCI = 0xe002;
    static constexpr std::uint16_t TEST_EAC_ID = 0x0304;

    auto header =
            oran::create_packet_header_template(SRC_MAC, DEST_MAC, TEST_VLAN_TCI, TEST_EAC_ID);

    // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
    const std::uint8_t version = header.ecpri.ecpriVersion;
    const std::uint8_t reserved = header.ecpri.ecpriReserved;
    const std::uint8_t concatenation = header.ecpri.ecpriConcatenation;
    const std::uint8_t message = header.ecpri.ecpriMessage;
    const std::uint8_t ebit = header.ecpri.ecpriEbit;
    const std::uint8_t subseqid = header.ecpri.ecpriSubSeqid;
    // NOLINTEND(cppcoreguidelines-pro-type-union-access)

    EXPECT_EQ(version, ORAN_DEF_ECPRI_VERSION);
    EXPECT_EQ(reserved, ORAN_DEF_ECPRI_RESERVED);
    EXPECT_EQ(concatenation, ORAN_ECPRI_CONCATENATION_NO);
    EXPECT_EQ(message, ECPRI_MSG_TYPE_RTC);
    EXPECT_EQ(ebit, 1);
    EXPECT_EQ(subseqid, 0);
}

TEST(PacketHeaderTemplateTest, EnhancedAntennaCarrierEncoding) {
    static constexpr rte_ether_addr SRC_MAC{{0x11, 0x22, 0x33, 0x44, 0x55, 0x66}};
    static constexpr rte_ether_addr DEST_MAC{{0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF}};
    static constexpr std::uint16_t TEST_VLAN_TCI = 0xe002;
    static constexpr std::uint16_t TEST_EAC_ID = 0x0304;

    const auto header =
            oran::create_packet_header_template(SRC_MAC, DEST_MAC, TEST_VLAN_TCI, TEST_EAC_ID);

    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access)
    const auto pcid = oran::cpu_to_be_16(header.ecpri.ecpriPcid);
    EXPECT_EQ(pcid, TEST_EAC_ID);
}

TEST(PacketHeaderTemplateTest, CellAndAntennaPortEncoding) {
    static constexpr rte_ether_addr SRC_MAC{{0x11, 0x22, 0x33, 0x44, 0x55, 0x66}};
    static constexpr rte_ether_addr DEST_MAC{{0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF}};
    static constexpr std::uint16_t TEST_VLAN_TCI = 0xe002;

    static constexpr std::uint16_t CELL_IDX = 5U;
    static constexpr std::uint16_t ANTENNA_PORT = 7U;
    // NOLINTNEXTLINE(hicpp-signed-bitwise)
    static constexpr auto EAC_ID = static_cast<std::uint16_t>((CELL_IDX << 8U) | ANTENNA_PORT);

    const auto header =
            oran::create_packet_header_template(SRC_MAC, DEST_MAC, TEST_VLAN_TCI, EAC_ID);

    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access)
    const auto pcid = oran::cpu_to_be_16(header.ecpri.ecpriPcid);
    EXPECT_EQ(pcid, EAC_ID);
    // NOLINTNEXTLINE(hicpp-signed-bitwise)
    static constexpr std::uint16_t EXPECTED_EAC_FINAL = (CELL_IDX << 8U) | ANTENNA_PORT;
    EXPECT_EQ(pcid, EXPECTED_EAC_FINAL);
}

TEST(PacketHeaderTemplateTest, DifferentVlanTciValues) {
    static constexpr rte_ether_addr SRC_MAC{{0x11, 0x22, 0x33, 0x44, 0x55, 0x66}};
    static constexpr rte_ether_addr DEST_MAC{{0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF}};
    static constexpr std::uint16_t TEST_EAC_ID = 0x0304;

    static constexpr std::array<std::uint16_t, 3> TEST_VLAN_VALUES = {
            0x0000, // Zero
            0xe002, // Default
            0xFFFF  // Max value
    };

    for (const auto vlan_tci : TEST_VLAN_VALUES) {
        SCOPED_TRACE(vlan_tci);
        const auto header =
                oran::create_packet_header_template(SRC_MAC, DEST_MAC, vlan_tci, TEST_EAC_ID);
        EXPECT_EQ(header.vlan.vlan_tci, oran::cpu_to_be_16(vlan_tci));
    }
}

TEST(PacketHeaderTemplateTest, DifferentMacAddresses) {
    static constexpr rte_ether_addr ZERO_MAC{{0x00, 0x00, 0x00, 0x00, 0x00, 0x00}};
    static constexpr rte_ether_addr BROADCAST_MAC{{0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF}};
    static constexpr std::uint16_t TEST_VLAN_TCI = 0xe002;
    static constexpr std::uint16_t TEST_EAC_ID = 0x0304;

    const auto header1 = oran::create_packet_header_template(
            ZERO_MAC, BROADCAST_MAC, TEST_VLAN_TCI, TEST_EAC_ID);
    static constexpr std::size_t MAC_SIZE = 6;
    for (std::size_t i = 0; i < MAC_SIZE; ++i) {
        EXPECT_EQ(std::span{header1.eth.src_addr.addr_bytes}[i], 0x00);
        EXPECT_EQ(std::span{header1.eth.dst_addr.addr_bytes}[i], 0xFF);
    }

    const auto header2 = oran::create_packet_header_template(
            BROADCAST_MAC, ZERO_MAC, TEST_VLAN_TCI, TEST_EAC_ID);
    for (std::size_t i = 0; i < MAC_SIZE; ++i) {
        EXPECT_EQ(std::span{header2.eth.src_addr.addr_bytes}[i], 0xFF);
        EXPECT_EQ(std::span{header2.eth.dst_addr.addr_bytes}[i], 0x00);
    }
}

TEST(PacketHeaderTemplateTest, BoundaryValuesForEncodingTest) {
    static constexpr rte_ether_addr SRC_MAC{{0x11, 0x22, 0x33, 0x44, 0x55, 0x66}};
    static constexpr rte_ether_addr DEST_MAC{{0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF}};
    static constexpr std::uint16_t TEST_VLAN_TCI = 0xe002;

    static constexpr std::uint16_t MAX_EAC = 0xFFFF;
    const auto header_max =
            oran::create_packet_header_template(SRC_MAC, DEST_MAC, TEST_VLAN_TCI, MAX_EAC);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access)
    EXPECT_EQ(oran::cpu_to_be_16(header_max.ecpri.ecpriPcid), MAX_EAC);

    static constexpr std::uint16_t MIN_EAC = 0x0000;
    const auto header_min =
            oran::create_packet_header_template(SRC_MAC, DEST_MAC, TEST_VLAN_TCI, MIN_EAC);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access)
    EXPECT_EQ(oran::cpu_to_be_16(header_min.ecpri.ecpriPcid), MIN_EAC);
}

TEST(PacketHeaderTemplateTest, CreateFromSampleMacAddresses) {
    // example-begin packet-header-1
    // Create packet header template for ORAN C-Plane
    const rte_ether_addr src_mac{{0x11, 0x22, 0x33, 0x44, 0x55, 0x66}};
    const rte_ether_addr dest_mac{{0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff}};
    const std::uint16_t vlan_tci = 0xE002; // VLAN 2, PCP 7
    const std::uint16_t eac_id = 0;        // Enhanced antenna carrier ID

    const auto header = oran::create_packet_header_template(src_mac, dest_mac, vlan_tci, eac_id);

    // Header contains ethernet, VLAN, and eCPRI fields
    const auto header_size = sizeof(header);
    // example-end packet-header-1

    EXPECT_GT(header_size, 0);
    EXPECT_EQ(header.vlan.vlan_tci, oran::cpu_to_be_16(vlan_tci));
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

} // namespace
