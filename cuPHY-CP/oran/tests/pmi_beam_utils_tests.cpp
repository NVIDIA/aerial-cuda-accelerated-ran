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
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <numeric>
#include <span>
#include <string_view>
#include <system_error>
#include <vector>

#include <scf_5g_fapi.h>

#include <gtest/gtest.h>
#include <tl/expected.hpp>
#include <wise_enum.h>

#include "aerial/casts/casts.hpp"
#include "fapi_test_helpers.hpp"
#include "oran/cplane_types.hpp"
#include "oran/csi_rs_utils.hpp"
#include "oran/oran_errors.hpp"
#include "oran/pmi_beam_utils.hpp"

namespace {

using aerial::oran::BeamMapping;
using aerial::oran::ChannelType;
using aerial::oran::make_beam_mapping;
using aerial::oran::make_pmi_config;
using aerial::oran::OranErrc;
using aerial::oran::PmiConfig;
using aerial::oran::resolve_beam_mapping;
using aerial::oran::test::make_sequential_beam_mapping;

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

/// Build a vector of sequential beam IDs for resolve_beam_mapping input.
[[nodiscard]] std::vector<std::uint16_t>
make_sequential_beams(std::uint16_t base, std::size_t count) {
    std::vector<std::uint16_t> v(count);
    std::iota(v.begin(), v.end(), base);
    return v;
}

// ============================================================================
// ConfigRequestBuilder (with PM TLV support)
// ============================================================================

/// Builds synthetic FAPI CONFIG.request messages for testing
class ConfigRequestBuilder {
public:
    struct Result {
        const scf_fapi_config_request_msg_t *msg{};
        std::size_t body_len{};
    };

    ConfigRequestBuilder() : buffer_(4096, std::byte{}) {}

    template <typename T> void add_tlv(std::uint16_t tag, T value) {
        auto tlv_span = std::span{buffer_}.subspan(offset_);
        auto *tlv = aerial::casts::assume_cast<scf_fapi_tl_t>(tlv_span.data());
        tlv->tag = tag;
        tlv->length = sizeof(T);
        // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-array-to-pointer-decay,hicpp-no-array-decay)
        std::memcpy(tlv->val, &value, sizeof(T));
        offset_ += sizeof(scf_fapi_tl_t) + ((sizeof(T) + 3) / 4) * 4;
        ++num_tlvs_;
    }

    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
    void add_pm_tlv(std::uint16_t pmi_idx, std::uint16_t num_layers, std::uint16_t num_ant_ports) {
        auto tlv_span = std::span{buffer_}.subspan(offset_);
        auto *tlv = aerial::casts::assume_cast<scf_fapi_tl_t>(tlv_span.data());
        tlv->tag = CONFIG_TLV_VENDOR_PRECODING_MATRIX;
        static constexpr std::uint16_t PM_HDR_SIZE = 6;
        tlv->length = PM_HDR_SIZE;

        auto val_span = std::span<std::uint8_t>{&tlv->val[0], PM_HDR_SIZE};
        std::size_t val_offset = 0;
        std::memcpy(val_span.subspan(val_offset).data(), &pmi_idx, sizeof(pmi_idx));
        val_offset += sizeof(pmi_idx);
        std::memcpy(val_span.subspan(val_offset).data(), &num_layers, sizeof(num_layers));
        val_offset += sizeof(num_layers);
        std::memcpy(val_span.subspan(val_offset).data(), &num_ant_ports, sizeof(num_ant_ports));

        offset_ += sizeof(scf_fapi_tl_t) + ((PM_HDR_SIZE + 3) / 4) * 4;
        ++num_tlvs_;
    }

    [[nodiscard]] Result build() {
        auto *msg = aerial::casts::assume_cast<scf_fapi_config_request_msg_t>(buffer_.data());
        msg->msg_body.num_tlvs = num_tlvs_;
        return {msg, offset_ + sizeof(std::uint8_t)}; // body_len = num_tlvs + TLVs
    }

private:
    std::vector<std::byte> buffer_;
    std::size_t offset_{sizeof(scf_fapi_config_request_msg_t)};
    std::uint8_t num_tlvs_{};
};

// ============================================================================
// MakePmiConfig Tests (table-driven)
// ============================================================================

TEST(MakePmiConfig, TableDriven) {
    struct PmEntry {
        std::uint16_t pmi_idx{};
        std::uint16_t num_layers{};
        std::uint16_t num_ant_ports{};
    };

    struct TestCase {
        std::string_view description;
        std::vector<PmEntry> pm_entries;
        bool include_noise_var_tlv{};
        bool expect_error{};
        std::size_t expected_num_entries{};
    };

    // Generate 64 sequential PM entries for stress test
    std::vector<PmEntry> stress_entries;
    stress_entries.reserve(64);
    for (std::uint16_t i = 0; i < 64; ++i) {
        stress_entries.push_back({i, 1, static_cast<std::uint16_t>(2 + (i % 3) * 2)});
    }

    const std::array test_cases = {
            TestCase{"No_PM_TLVs", {}, false, false, 0},
            TestCase{"Single_PM_4ports", {{0, 1, 4}}, false, false, 1},
            TestCase{"Single_PM_2ports", {{0, 1, 2}}, false, false, 1},
            TestCase{"Two_PM_entries", {{0, 1, 4}, {1, 1, 2}}, false, false, 2},
            TestCase{"Sparse_PMI_indices", {{0, 1, 4}, {5, 1, 2}}, false, false, 2},
            TestCase{"NonPM_TLVs_skipped", {{0, 1, 4}}, true, false, 1},
            TestCase{"PM_mixed_with_noise_TLV", {{0, 1, 4}, {1, 2, 2}}, true, false, 2},
            TestCase{"Many_entries_stress", stress_entries, false, false, 64},
            TestCase{"NumAntPorts_exceeds_uint8", {{0, 1, 256}}, false, true, 0},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        ConfigRequestBuilder builder;
        if (tc.include_noise_var_tlv) {
            builder.add_tlv<std::uint8_t>(CONFIG_TLV_VENDOR_NOISE_VAR_MEAS, 1);
        }
        for (const auto &pm : tc.pm_entries) {
            builder.add_pm_tlv(pm.pmi_idx, pm.num_layers, pm.num_ant_ports);
        }

        const auto [msg, body_len] = builder.build();
        const auto result = make_pmi_config(*msg, body_len);

        if (tc.expect_error) {
            EXPECT_FALSE(result.has_value());
        } else {
            ASSERT_TRUE(result.has_value()) << result.error();
            EXPECT_EQ(result->num_entries(), tc.expected_num_entries);

            for (const auto &pm : tc.pm_entries) {
                const auto port_count = result->get_port_count(pm.pmi_idx);
                ASSERT_TRUE(port_count.has_value()) << "Missing pmi_idx=" << pm.pmi_idx;
                EXPECT_EQ(*port_count, static_cast<std::uint8_t>(pm.num_ant_ports));
            }
        }
    }
}

// ============================================================================
// GetPortCount Tests (table-driven)
// ============================================================================

TEST(GetPortCount, TableDriven) {
    struct SetupEntry {
        std::uint16_t pmi_idx{};
        std::uint8_t num_ant_ports{};
    };

    struct TestCase {
        std::string_view description;
        std::vector<SetupEntry> setup_entries;
        std::uint16_t query_pmi_idx{};
        bool expect_error{};
        std::uint8_t expected_value{};
    };

    const std::array test_cases = {
            TestCase{"Found_First", {{0, 4}, {1, 2}}, 0, false, 4},
            TestCase{"Found_Second", {{0, 4}, {1, 2}}, 1, false, 2},
            TestCase{"NotFound", {{0, 4}, {1, 2}}, 5, true, 0},
            TestCase{"Empty", {}, 0, true, 0},
            TestCase{"SingleEntry", {{3, 8}}, 3, false, 8},
            TestCase{"SparseIndex", {{0, 4}, {100, 2}}, 100, false, 2},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        PmiConfig config;
        for (const auto &entry : tc.setup_entries) {
            config.add_entry(entry.pmi_idx, entry.num_ant_ports);
        }

        const auto result = config.get_port_count(tc.query_pmi_idx);

        if (tc.expect_error) {
            ASSERT_FALSE(result.has_value());
            EXPECT_EQ(result.error(), make_error_code(OranErrc::PmiIndexNotFound));
        } else {
            ASSERT_TRUE(result.has_value()) << "Missing pmi_idx=" << tc.query_pmi_idx
                                            << " error=" << result.error().message();
            EXPECT_EQ(*result, tc.expected_value);
        }
    }
}

// ============================================================================
// NumEntries / Empty Tests (table-driven)
// ============================================================================

TEST(PmiConfigNumEntries, TableDriven) {
    struct SetupEntry {
        std::uint16_t pmi_idx{};
        std::uint8_t num_ant_ports{};
    };

    struct TestCase {
        std::string_view description;
        std::vector<SetupEntry> setup_entries;
        std::size_t expected_num_entries{};
        bool expected_empty{};
    };

    const std::array test_cases = {
            TestCase{"Default_Empty", {}, 0, true},
            TestCase{"Single", {{0, 4}}, 1, false},
            TestCase{"Multiple", {{0, 4}, {1, 2}, {2, 8}}, 3, false},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        PmiConfig config;
        for (const auto &entry : tc.setup_entries) {
            config.add_entry(entry.pmi_idx, entry.num_ant_ports);
        }

        EXPECT_EQ(config.num_entries(), tc.expected_num_entries);
        EXPECT_EQ(config.empty(), tc.expected_empty);
    }
}

// ============================================================================
// resolve_beam_mapping -- Per-antenna path (PDSCH, PDCCH, SSB, PRACH)
// ============================================================================

TEST(ResolveBeamMapping, PerAntennaPath) {
    struct Case {
        std::string_view label;
        std::vector<std::uint16_t> beams;
        std::uint64_t port_mask{};
        std::uint16_t num_ports{};
        ChannelType channel{};
        BeamMapping expected{};
    };
    const std::array cases = {
            Case{
                    "4 beams, 4 ports, PDSCH",
                    {10, 11, 12, 13},
                    0xF,
                    4,
                    ChannelType::Pdsch,
                    make_beam_mapping(10, 11, 12, 13),
            },
            Case{
                    "4 beams, 4 ports, PDCCH",
                    {10, 11, 12, 13},
                    0xF,
                    4,
                    ChannelType::Pdcch,
                    make_beam_mapping(10, 11, 12, 13),
            },
            Case{
                    "4 beams, 4 ports, SSB",
                    {10, 11, 12, 13},
                    0xF,
                    4,
                    ChannelType::Ssb,
                    make_beam_mapping(10, 11, 12, 13),
            },
            Case{
                    "4 beams, 4 ports, PRACH",
                    {10, 11, 12, 13},
                    0xF,
                    4,
                    ChannelType::Prach,
                    make_beam_mapping(10, 11, 12, 13),
            },
            Case{
                    "1 beam broadcast to 4 ports",
                    {42},
                    0xF,
                    4,
                    ChannelType::Pdsch,
                    make_beam_mapping(42, 42, 42, 42),
            },
            Case{
                    "2 beams, 4 ports -- modulo wrapping",
                    {10, 11},
                    0xF,
                    4,
                    ChannelType::Pdsch,
                    make_beam_mapping(10, 11, 10, 11),
            },
            Case{
                    "excess beams clamped to num_ports",
                    {10, 11, 12, 13, 14, 15},
                    0xF,
                    4,
                    ChannelType::Pdsch,
                    make_beam_mapping(10, 11, 12, 13),
            },
            Case{
                    "2-port mask 0x3 -- only ports 0,1 active",
                    {10, 11, 12, 13},
                    0x3,
                    4,
                    ChannelType::Pdsch,
                    make_beam_mapping(10, 11, 0, 0),
            },
            Case{
                    "2-port mask 0xC -- only ports 2,3 active, beam_idx starts at ctz(0xC)=2",
                    {10, 11, 12, 13},
                    0xC,
                    4,
                    ChannelType::Pdsch,
                    make_beam_mapping(0, 0, 12, 13),
            },
            Case{
                    "single port mask 0x1",
                    {42, 99},
                    0x1,
                    4,
                    ChannelType::Pdsch,
                    make_beam_mapping(42, 0, 0, 0),
            },
            Case{
                    "3 beams, 4 ports -- non-power-of-2 modulo wrap",
                    {10, 11, 12},
                    0xF,
                    4,
                    ChannelType::Pdsch,
                    make_beam_mapping(10, 11, 12, 10),
            },
            Case{
                    "non-contiguous mask 0xA (ports 1,3) -- beam_idx starts at ctz(0xA)=1",
                    {10, 11, 12, 13},
                    0xA,
                    4,
                    ChannelType::Pdsch,
                    make_beam_mapping(0, 11, 0, 12),
            },
            Case{
                    "non-contiguous mask 0x5 (ports 0,2) -- gap at port 1",
                    {10, 11, 12, 13},
                    0x5,
                    4,
                    ChannelType::Pdsch,
                    make_beam_mapping(10, 0, 11, 0),
            },
            Case{
                    "1 beam, non-contiguous mask 0xA -- broadcast to active ports only",
                    {42},
                    0xA,
                    4,
                    ChannelType::Pdsch,
                    make_beam_mapping(0, 42, 0, 42),
            },
            Case{
                    "single port mask 0x4 (port 2 only) -- beam_idx starts at ctz(0x4)=2",
                    {10, 11, 12, 13},
                    0x4,
                    4,
                    ChannelType::Pdsch,
                    make_beam_mapping(0, 0, 12, 0),
            },
            Case{
                    "single port mask 0x8 (port 3 only)",
                    {10, 11, 12, 13},
                    0x8,
                    4,
                    ChannelType::Pdsch,
                    make_beam_mapping(0, 0, 0, 13),
            },
            // 16-port cases
            Case{
                    "16 beams, 16 ports, full mask",
                    make_sequential_beams(100, 16),
                    0xFFFF,
                    16,
                    ChannelType::Pdsch,
                    make_sequential_beam_mapping(100),
            },
            Case{
                    "16 beams, 16 ports, PUSCH",
                    make_sequential_beams(100, 16),
                    0xFFFF,
                    16,
                    ChannelType::Pusch,
                    make_sequential_beam_mapping(100),
            },
            Case{
                    "4 beams modulo-wrap to 16 ports",
                    {10, 11, 12, 13},
                    0xFFFF,
                    16,
                    ChannelType::Pdsch,
                    [] {
                        static constexpr std::array<std::uint16_t, 16> WRAP_4_TO_16{
                                10, 11, 12, 13, 10, 11, 12, 13, 10, 11, 12, 13, 10, 11, 12, 13};
                        return make_beam_mapping(WRAP_4_TO_16);
                    }(),
            },
    };
    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.label);
        const auto result = resolve_beam_mapping(tc.beams, tc.port_mask, tc.num_ports, tc.channel);
        EXPECT_EQ(result, tc.expected);
    }
}

TEST(ResolveBeamMapping, PerAntennaPathBeamsSizeSmallerThanSpan) {
    // Span has 4 elements but only first 2 are "valid"
    const std::vector<std::uint16_t> beams = {10, 11, 99, 99};
    const auto result = resolve_beam_mapping(std::span{beams}.first(2), 0xF, 4, ChannelType::Pdsch);
    // clamped=min(2,4)=2, wraps: 10,11,10,11
    EXPECT_EQ(result, make_beam_mapping(10, 11, 10, 11));
}

// ============================================================================
// resolve_beam_mapping -- CSI-RS path (beam_idx = ap_idx)
// ============================================================================

TEST(ResolveBeamMapping, CsiRsPath) {
    struct Case {
        std::string_view label;
        std::vector<std::uint16_t> beams;
        std::uint64_t port_mask{};
        std::uint16_t num_ports{};
        BeamMapping expected{};
    };
    const std::array cases = {
            Case{
                    "4 beams, 4 ports -- same as per-antenna for contiguous mask",
                    {60, 61, 62, 63},
                    0xF,
                    4,
                    make_beam_mapping(60, 61, 62, 63),
            },
            Case{
                    "2 beams, 4 ports -- clamped to num_antenna_ports (4), modulo wrap",
                    {60, 61},
                    0xF,
                    4,
                    make_beam_mapping(60, 61, 60, 61),
            },
            Case{
                    "1 beam, 4 ports -- broadcast",
                    {42},
                    0xF,
                    4,
                    make_beam_mapping(42, 42, 42, 42),
            },
            Case{
                    "non-contiguous mask 0xA (ports 1,3) -- beam_idx = literal ap_idx",
                    {60, 61, 62, 63},
                    0xA,
                    4,
                    make_beam_mapping(0, 61, 0, 63),
            },
            Case{
                    "non-contiguous mask 0x5 (ports 0,2)",
                    {60, 61, 62, 63},
                    0x5,
                    4,
                    make_beam_mapping(60, 0, 62, 0),
            },
            Case{
                    "2 beams, non-contiguous mask 0xA -- ap_idx mod clamped=4",
                    {60, 61},
                    0xA,
                    4,
                    make_beam_mapping(0, 61, 0, 61),
            },
            Case{
                    "3 beams, 4 ports -- non-power-of-2, clamped to min(3,4)=3",
                    {60, 61, 62},
                    0xF,
                    4,
                    // p=0: beams[0%3]=60, p=1: beams[1%3]=61, p=2: beams[2%3]=62, p=3:
                    // beams[3%3]=60
                    make_beam_mapping(60, 61, 62, 60),
            },
            Case{
                    "excess beams, 6 beams 4 ports -- clamped to num_antenna_ports=4",
                    {60, 61, 62, 63, 64, 65},
                    0xF,
                    4,
                    make_beam_mapping(60, 61, 62, 63),
            },
            Case{
                    "2-port contiguous mask 0x3 -- still uses ap_idx directly",
                    {60, 61, 62, 63},
                    0x3,
                    4,
                    // p=0: beams[0%4]=60, p=1: beams[1%4]=61
                    make_beam_mapping(60, 61, 0, 0),
            },
            Case{
                    "2-port contiguous mask 0xC -- ap_idx 2,3 into clamped=4",
                    {60, 61, 62, 63},
                    0xC,
                    4,
                    // p=2: beams[2%4]=62, p=3: beams[3%4]=63
                    make_beam_mapping(0, 0, 62, 63),
            },
            Case{
                    "single port mask 0x4 (port 2 only)",
                    {60, 61, 62, 63},
                    0x4,
                    4,
                    make_beam_mapping(0, 0, 62, 0),
            },
    };
    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.label);
        const auto result =
                resolve_beam_mapping(tc.beams, tc.port_mask, tc.num_ports, ChannelType::CsiRs);
        EXPECT_EQ(result, tc.expected);
    }
}

// 32-port CSI-RS lists 32 FAPI beam IDs. Ports 16..31 stay beam id 0.
// PDSCH still stores beam IDs on those ports for 32DL.
TEST(ResolveBeamMapping, CsiRsPortsAbove16StayZero) {
    std::vector<std::uint16_t> beams(32);
    std::iota(beams.begin(), beams.end(), static_cast<std::uint16_t>(100));
    constexpr auto PORT_MASK = 0xFFFFFFFFULL;

    const auto csirs = resolve_beam_mapping(beams, PORT_MASK, 32, ChannelType::CsiRs);
    const auto pdsch = resolve_beam_mapping(beams, PORT_MASK, 32, ChannelType::Pdsch);

    for (int port = 0; port < 16; ++port) {
        EXPECT_EQ(csirs.at(static_cast<std::size_t>(port)), static_cast<std::uint16_t>(100 + port))
                << "port " << port;
        EXPECT_EQ(pdsch.at(static_cast<std::size_t>(port)), static_cast<std::uint16_t>(100 + port))
                << "port " << port;
    }
    for (int port = 16; port < 32; ++port) {
        EXPECT_EQ(csirs.at(static_cast<std::size_t>(port)), 0) << "port " << port;
        EXPECT_EQ(pdsch.at(static_cast<std::size_t>(port)), static_cast<std::uint16_t>(100 + port))
                << "port " << port;
    }
}

// ============================================================================
// resolve_beam_mapping -- PUSCH/PUCCH path (round-robin)
// ============================================================================

TEST(ResolveBeamMapping, PuschPucchPath) {
    struct Case {
        std::string_view label;
        std::vector<std::uint16_t> beams;
        std::uint64_t port_mask{};
        std::uint16_t num_ports{};
        ChannelType channel{};
        BeamMapping expected{};
    };
    const std::array cases = {
            Case{
                    "4 beams, 4 ports, PUSCH -- each port unique",
                    {10, 11, 12, 13},
                    0xF,
                    4,
                    ChannelType::Pusch,
                    make_beam_mapping(10, 11, 12, 13),
            },
            Case{
                    "2 beams, 4 ports, PUSCH -- round-robin wrap",
                    {100, 200},
                    0xF,
                    4,
                    ChannelType::Pusch,
                    make_beam_mapping(100, 200, 100, 200),
            },
            Case{
                    "2 beams, 4 ports, PUCCH -- same round-robin logic",
                    {100, 200},
                    0xF,
                    4,
                    ChannelType::Pucch,
                    make_beam_mapping(100, 200, 100, 200),
            },
            Case{
                    "1 beam, 4 ports -- all same",
                    {42},
                    0xF,
                    4,
                    ChannelType::Pusch,
                    make_beam_mapping(42, 42, 42, 42),
            },
            Case{
                    "4 beams, 4 ports, PUCCH",
                    {10, 11, 12, 13},
                    0xF,
                    4,
                    ChannelType::Pucch,
                    make_beam_mapping(10, 11, 12, 13),
            },
            Case{
                    "excess beams clamped",
                    {10, 11, 12, 13, 14, 15},
                    0xF,
                    4,
                    ChannelType::Pusch,
                    make_beam_mapping(10, 11, 12, 13),
            },
            Case{
                    "3 beams, 4 ports -- modulo wrap",
                    {10, 11, 12},
                    0xF,
                    4,
                    ChannelType::Pusch,
                    // beam_idx starts at ctz(0xF)=0, wraps: 10,11,12,10
                    make_beam_mapping(10, 11, 12, 10),
            },
            Case{
                    "3 beams, 4 ports, PUCCH -- same modulo wrap",
                    {10, 11, 12},
                    0xF,
                    4,
                    ChannelType::Pucch,
                    make_beam_mapping(10, 11, 12, 10),
            },
            Case{
                    "2 beams, 2-port mask 0x3",
                    {100, 200},
                    0x3,
                    4,
                    ChannelType::Pusch,
                    make_beam_mapping(100, 200, 0, 0),
            },
            Case{
                    "1 beam, 2-port mask 0xC -- broadcast to active ports",
                    {42},
                    0xC,
                    4,
                    ChannelType::Pusch,
                    make_beam_mapping(0, 0, 42, 42),
            },
            Case{
                    "2 beams, non-contiguous mask 0xA (ports 1,3) -- beam_idx starts at ctz(0xA)=1",
                    {100, 200},
                    0xA,
                    4,
                    ChannelType::Pusch,
                    make_beam_mapping(0, 200, 0, 100),
            },
            Case{
                    "1 beam, non-contiguous mask 0x5 (ports 0,2)",
                    {42},
                    0x5,
                    4,
                    ChannelType::Pusch,
                    make_beam_mapping(42, 0, 42, 0),
            },
            Case{
                    "2 beams, 2 ports -- PUCCH",
                    {100, 200},
                    0x3,
                    4,
                    ChannelType::Pucch,
                    make_beam_mapping(100, 200, 0, 0),
            },
    };
    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.label);
        const auto result = resolve_beam_mapping(tc.beams, tc.port_mask, tc.num_ports, tc.channel);
        EXPECT_EQ(result, tc.expected);
    }
}

// ============================================================================
// resolve_beam_mapping -- Edge cases
// ============================================================================

TEST(ResolveBeamMapping, EdgeCases) {
    struct Case {
        std::string_view label;
        std::vector<std::uint16_t> beams;
        std::uint64_t port_mask{};
        std::uint16_t num_ports{};
        ChannelType channel{};
        BeamMapping expected{};
    };
    const std::array cases = {
            // Empty beams (bf_enabled=false downstream) -- all three paths
            Case{"empty beams, per-antenna", {}, 0xF, 4, ChannelType::Pdsch, BeamMapping{}},
            Case{"empty beams, grouped", {}, 0xF, 4, ChannelType::Pusch, BeamMapping{}},
            Case{"empty beams, CSI-RS", {}, 0xF, 4, ChannelType::CsiRs, BeamMapping{}},
            // Zero port mask -- all three paths
            Case{"zero mask, per-antenna",
                 {10, 11, 12, 13},
                 0x0,
                 4,
                 ChannelType::Pdsch,
                 BeamMapping{}},
            Case{"zero mask, grouped", {10, 11, 12, 13}, 0x0, 4, ChannelType::Pusch, BeamMapping{}},
            Case{"zero mask, CSI-RS", {10, 11, 12, 13}, 0x0, 4, ChannelType::CsiRs, BeamMapping{}},
            // Single antenna port system
            Case{"1 port, per-antenna",
                 {42},
                 0x1,
                 1,
                 ChannelType::Pdsch,
                 make_beam_mapping(42, 0, 0, 0)},
            Case{"1 port, CSI-RS",
                 {42},
                 0x1,
                 1,
                 ChannelType::CsiRs,
                 make_beam_mapping(42, 0, 0, 0)},
            Case{"1 port, grouped",
                 {42},
                 0x1,
                 1,
                 ChannelType::Pusch,
                 make_beam_mapping(42, 0, 0, 0)},
            // Two-port system
            Case{"2 ports, per-antenna",
                 {10, 11},
                 0x3,
                 2,
                 ChannelType::Pdsch,
                 make_beam_mapping(10, 11, 0, 0)},
            Case{"2 ports, grouped",
                 {10, 11},
                 0x3,
                 2,
                 ChannelType::Pusch,
                 make_beam_mapping(10, 11, 0, 0)},
            // Max beam ID preserved
            Case{"max beam ID 0x7FFF",
                 {0x7FFF, 0x7FFF, 0x7FFF, 0x7FFF},
                 0xF,
                 4,
                 ChannelType::Pdsch,
                 make_beam_mapping(0x7FFF, 0x7FFF, 0x7FFF, 0x7FFF)},
    };
    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.label);
        const auto result = resolve_beam_mapping(tc.beams, tc.port_mask, tc.num_ports, tc.channel);
        EXPECT_EQ(result, tc.expected);
    }
}

TEST(ResolveBeamMapping, IdenticalMappingsAreEqual) {
    const std::vector<std::uint16_t> beams = {10, 11, 12, 13};
    const auto r1 = resolve_beam_mapping(beams, 0xF, 4, ChannelType::Pdsch);
    const auto r2 = resolve_beam_mapping(beams, 0xF, 4, ChannelType::Pdsch);
    EXPECT_EQ(r1, r2) << "Same inputs must produce identical beam_mapping for merge correctness";
}

// ============================================================================
// resolve_beam_mapping -- Cross-channel consistency
// ============================================================================

TEST(ResolveBeamMapping, CrossChannelConsistency) {
    struct Case {
        std::string_view label;
        std::vector<std::uint16_t> beams;
        std::uint64_t port_mask{};
        std::uint16_t num_ports{};
        ChannelType channel_a{};
        ChannelType channel_b{};
        BeamMapping expected_a{};
        BeamMapping expected_b{};
        bool expect_equal{};
    };
    const std::array cases = {
            Case{
                    "contiguous mask: per-antenna == CSI-RS",
                    {10, 11, 12, 13},
                    0xF,
                    4,
                    ChannelType::Pdsch,
                    ChannelType::CsiRs,
                    make_beam_mapping(10, 11, 12, 13),
                    make_beam_mapping(10, 11, 12, 13),
                    true,
            },
            Case{
                    "non-contiguous mask 0xA: per-antenna != CSI-RS",
                    {10, 11, 12, 13},
                    0xA,
                    4,
                    ChannelType::Pdsch,
                    ChannelType::CsiRs,
                    make_beam_mapping(0, 11, 0, 12), // beam_idx from ctz(0xA)=1, clamped=4
                    make_beam_mapping(0, 11, 0, 13), // beam_idx = literal ap_idx
                    false,
            },
            Case{
                    "2 beams, 4 ports: PUSCH == PDSCH (both round-robin)",
                    {10, 11},
                    0xF,
                    4,
                    ChannelType::Pusch,
                    ChannelType::Pdsch,
                    make_beam_mapping(10, 11, 10, 11), // modulo
                    make_beam_mapping(10, 11, 10, 11), // modulo
                    true,
            },
    };
    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.label);
        const auto result_a =
                resolve_beam_mapping(tc.beams, tc.port_mask, tc.num_ports, tc.channel_a);
        const auto result_b =
                resolve_beam_mapping(tc.beams, tc.port_mask, tc.num_ports, tc.channel_b);
        EXPECT_EQ(result_a, tc.expected_a);
        EXPECT_EQ(result_b, tc.expected_b);
        if (tc.expect_equal) {
            EXPECT_EQ(result_a, result_b);
        } else {
            EXPECT_NE(result_a, result_b);
        }
    }
}

TEST(ResolveBeamMapping, AllChannelsSingleBeamBroadcast) {
    // With 1 beam all paths produce the same mapping regardless of channel type
    const std::vector<std::uint16_t> beams = {77};
    const auto expected = make_beam_mapping(77, 77, 77, 77);
    for (auto ch :
         {ChannelType::Pdsch,
          ChannelType::Pdcch,
          ChannelType::Ssb,
          ChannelType::CsiRs,
          ChannelType::Prach,
          ChannelType::Pusch,
          ChannelType::Pucch}) {
        SCOPED_TRACE(wise_enum::to_string(ch));
        EXPECT_EQ(resolve_beam_mapping(beams, 0xF, 4, ch), expected);
    }
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

} // namespace
