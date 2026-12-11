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
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <aerial-fh-driver/oran.hpp>
#include <scf_5g_fapi.h>

#include <gtest/gtest.h>
#include <tl/expected.hpp>

#include "aerial/casts/casts.hpp"
#include "fapi_test_helpers.hpp"
#include "oran/bfw_store.hpp"
#include "oran/bfw_utils.hpp"
#include "oran/cplane_types.hpp"
#include "oran/cplane_utils.hpp"
#include "oran/csi_rs_utils.hpp"
#include "oran/fapi_to_cplane.hpp"
#include "oran/oran_errors.hpp"
#include "oran/vec_buf.hpp"

namespace {

using aerial::oran::apply_bfw_ext11_to_sections;
using aerial::oran::be_16_to_cpu;
using aerial::oran::BeamMapping;
using aerial::oran::BfwConfig;
using aerial::oran::BfwDbtConfig;
using aerial::oran::BfwDbtPduConfig;
using aerial::oran::BfwExt11Wire;
using aerial::oran::BfwRuntimeConfig;
using aerial::oran::BfwSentStatus;
using aerial::oran::BfwStore;
using aerial::oran::DynamicBfwCompletionRecord;
using aerial::oran::DynamicBfwExt11Params;
using aerial::oran::DynamicBfwSource;
using aerial::oran::DynamicBfwSourceMode;
using aerial::oran::has_ext;
using aerial::oran::LayerOrder;
using aerial::oran::make_bfw_dbt_config;
using aerial::oran::OranCPlaneConfig;
using aerial::oran::OranCPlaneSectionInfo;
using aerial::oran::populate_dynamic_bfw_ext11;
using aerial::oran::populate_static_bfw_ext11;
using aerial::oran::SectionExtMask;
using aerial::oran::StaticBfwResult;

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

using aerial::oran::test::DbtPduBuilder;

/// Create a DynamicBfwSource with the given parameters.
DynamicBfwSource make_test_source(
        std::uint16_t start_prb,
        std::uint16_t num_prbs,
        std::uint16_t prg_size,
        std::uint8_t num_ports,
        std::span<const std::uint8_t> layers) {
    DynamicBfwSource src{};
    src.start_prb = start_prb;
    src.num_prbs = num_prbs;
    src.num_prgs = static_cast<std::uint16_t>((num_prbs + prg_size - 1) / prg_size);
    src.prg_size = prg_size;
    src.bfw_iq_size = 9;
    src.bfw_iq_bitwidth = 9;
    src.num_antenna_ports = num_ports;
    src.group_num_layers = static_cast<std::uint8_t>(layers.size());
    src.layer_order = LayerOrder(layers);
    return src;
}

void set_scalar_dynamic_source(OranCPlaneSectionInfo &section, const std::uint16_t source_index) {
    section.dynamic_bfw_source_mode = DynamicBfwSourceMode::Scalar;
    section.ext11_wire.bfw_source_index = source_index;
}

struct CompletionRecordParams final {
    std::uint16_t target_pdu_index{};
    std::uint16_t rnti{0x1234};
    std::uint16_t rb_start{};
    std::uint16_t rb_size{50};
    std::uint16_t num_prgs{25};
    std::uint16_t prg_size{2};
    std::uint8_t layer_base{};
    std::uint8_t num_layers{1};
    std::uint8_t group_num_layers{1};
    std::uint16_t num_antenna_ports{4};
    std::uint8_t bfw_iq_bitwidth{9};
    std::uint64_t host_bfws_iova{};
    std::uint64_t device_bfws_iova{};
    bool use_device_bfws{};
    std::array<std::uint8_t, 4> ue_layer_indices{0, 1, 2, 3};
};

[[nodiscard]] DynamicBfwCompletionRecord make_completion_record(
        const CompletionRecordParams &p,
        const std::uint8_t *host_bfws,
        const std::uint8_t *device_bfws = nullptr) {
    DynamicBfwCompletionRecord record{
            .target_pdu_index = p.target_pdu_index,
            .rnti = p.rnti,
            .rb_start = p.rb_start,
            .rb_size = p.rb_size,
            .num_prgs = p.num_prgs,
            .prg_size = p.prg_size,
            .ue_layer_indices = {},
            .layer_base = p.layer_base,
            .num_layers = p.num_layers,
            .group_num_layers = p.group_num_layers,
            .host_bfws = host_bfws,
            .device_bfws = p.use_device_bfws ? device_bfws : nullptr,
            .host_bfws_iova = p.host_bfws_iova,
            .device_bfws_iova = p.device_bfws_iova,
            .num_antenna_ports = p.num_antenna_ports,
            .bfw_iq_bitwidth = p.bfw_iq_bitwidth,
    };
    std::copy(
            p.ue_layer_indices.begin(), p.ue_layer_indices.end(), record.ue_layer_indices.begin());
    return record;
}

using aerial::oran::test::make_test_dbt_config;

/// Helper: set up a BfwStore with N beams starting from beam_start.
BfwStore make_static_store(
        std::uint16_t num_beams,
        std::uint16_t num_ports,
        std::uint16_t beam_start,
        bool send_once = true) {
    const BfwConfig config{
            .static_beam_id_start = 1,
            .static_beam_id_end = 100,
            .dynamic_beam_id_start = 0,
            .send_once_per_beam = send_once};
    BfwStore store;
    store.register_cells(1, config);
    if (num_beams > 0) {
        EXPECT_FALSE(
                store.store_dbt_config(0, make_test_dbt_config(num_beams, num_ports, beam_start)));
    }
    return store;
}

TEST(Be16ToCpu, TableDriven) {
    struct Case final {
        std::string_view description;
        std::uint16_t input{};
        std::uint16_t expected{};
    };
    static constexpr std::array CASES = {
            Case{"Zero", 0x0000, 0x0000},
            Case{"AllOnes", 0xFFFF, 0xFFFF},
            Case{"HighByte_0x01", 0x0100, 0x0001},
            Case{"LowByte_0x01", 0x0001, 0x0100},
            Case{"Mixed_0xABCD", 0xABCD, 0xCDAB},
            Case{"Mixed_0x1234", 0x1234, 0x3412},
            Case{"Symmetric_0x8181", 0x8181, 0x8181},
            Case{"Q15_Positive_0x5A82", 0x5A82, 0x825A},
            Case{"Q15_Negative_0xA57E", 0xA57E, 0x7EA5},
            Case{"Q15_MaxPositive_0x7FFF", 0x7FFF, 0xFF7F},
            Case{"Q15_MinNegative_0x8000", 0x8000, 0x0080},
    };
    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        EXPECT_EQ(be_16_to_cpu(tc.input), tc.expected);
        EXPECT_EQ(be_16_to_cpu(be_16_to_cpu(tc.input)), tc.input);
    }
}

TEST(LayerOrder, TableDriven) {
    struct Case final {
        std::string_view description;
        std::array<std::uint8_t, 4> layers{};
        std::uint8_t num_layers{4};
        std::uint8_t query_port{};
        std::uint8_t expected_layer{};
    };
    static constexpr std::array CASES = {
            Case{"Default_Empty", {}, 0, 5, 0},
            Case{"Port3_IsLayer0", {3, 1, 0, 2}, 4, 3, 0},
            Case{"Port1_IsLayer1", {3, 1, 0, 2}, 4, 1, 1},
            Case{"Port0_IsLayer2", {3, 1, 0, 2}, 4, 0, 2},
            Case{"Port2_IsLayer3", {3, 1, 0, 2}, 4, 2, 3},
            Case{"PortNotFound_Sentinel", {3, 1, 0, 2}, 4, 15, 4},
            Case{"Identity_Port0", {0, 1, 2, 3}, 4, 0, 0},
            Case{"Identity_Port3", {0, 1, 2, 3}, 4, 3, 3},
            Case{"SingleLayer_Found", {5, 0, 0, 0}, 1, 5, 0},
            Case{"SingleLayer_NotFound", {5, 0, 0, 0}, 1, 0, 1},
    };
    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        auto span = std::span<const std::uint8_t>(tc.layers.data(), tc.num_layers);
        const LayerOrder order(span);
        EXPECT_EQ(order.num_layers(), tc.num_layers);
        EXPECT_EQ(order.layer_for_port(tc.query_port), tc.expected_layer);
    }
}

TEST(LayerOrder, ClampedToMaxPorts) {
    std::array<std::uint8_t, 40> big{};
    std::iota(big.begin(), big.end(), 0);
    const LayerOrder order(big);
    EXPECT_EQ(order.num_layers(), aerial::oran::MAX_BEAM_MAPPING_PORTS);
}

// ============================================================================
// Direct BfwStore tests (sent flags, per-cell isolation, range checks)
// ============================================================================

TEST(BfwStoreStoreDbtConfig, SinglePduRangeBoundaries) {
    struct Case final {
        std::string_view description;
        std::uint16_t config_start{};
        std::uint16_t config_end{};
        std::uint16_t num_beams{};
        std::uint16_t num_ports{};
        std::uint16_t beam_start{};
        bool expect_error{};
    };
    static constexpr std::array CASES = {
            Case{"ValidSingleBeam", 1, 100, 1, 4, 1, false},
            Case{"ValidMultiBeam", 1, 100, 3, 4, 1, false},
            Case{"ValidAtRangeStart", 10, 20, 1, 2, 10, false},
            Case{"ValidAtRangeEnd", 10, 20, 1, 2, 20, false},
            Case{"ValidFullRange", 10, 12, 3, 2, 10, false},
            Case{"BelowRangeStart", 10, 20, 1, 2, 5, true},
            Case{"AboveRangeEnd", 10, 12, 4, 2, 10, true},
    };
    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        const BfwConfig config{
                .static_beam_id_start = tc.config_start, .static_beam_id_end = tc.config_end};
        BfwStore store;
        store.register_cells(1, config);
        const auto ec = store.store_dbt_config(
                0, make_test_dbt_config(tc.num_beams, tc.num_ports, tc.beam_start));

        if (tc.expect_error) {
            EXPECT_TRUE(ec);
            EXPECT_FALSE(store.is_configured(0).value_or(false));
        } else {
            EXPECT_FALSE(ec);
            EXPECT_TRUE(store.is_configured(0).value_or(false));
            EXPECT_EQ(store.beam_count(0).value_or(0), tc.num_beams);

            const auto expected_iq_size = tc.num_ports * 2 * sizeof(std::int16_t);
            for (std::uint16_t b = 0; b < tc.num_beams; ++b) {
                const auto beam_id = static_cast<std::uint16_t>(tc.beam_start + b);
                const auto w = store.get_weights(0, beam_id);
                ASSERT_TRUE(w.has_value());
                EXPECT_EQ(w->size(), expected_iq_size);
            }
            const auto empty_w = store.get_weights(0, tc.config_end + 100);
            ASSERT_TRUE(empty_w.has_value());
            EXPECT_TRUE(empty_w->empty());
        }
    }
}

TEST(BfwStoreStoreDbtConfig, MultiBeamCursorAdvancement) {
    const BfwConfig config{.static_beam_id_start = 1, .static_beam_id_end = 100};
    BfwStore store;
    store.register_cells(1, config);

    constexpr std::uint16_t NUM_BEAMS = 4;
    constexpr std::uint16_t NUM_PORTS = 3;
    ASSERT_FALSE(store.store_dbt_config(0, make_test_dbt_config(NUM_BEAMS, NUM_PORTS, 1)));
    EXPECT_EQ(store.beam_count(0).value_or(0), NUM_BEAMS);

    constexpr auto IQ_SIZE = NUM_PORTS * 2 * sizeof(std::int16_t);

    for (std::uint16_t b = 0; b < NUM_BEAMS; ++b) {
        const auto beam_id = static_cast<std::uint16_t>(1 + b);
        SCOPED_TRACE(beam_id);
        const auto weights_result = store.get_weights(0, beam_id);
        ASSERT_TRUE(weights_result.has_value());
        const auto weights = *weights_result;
        ASSERT_EQ(weights.size(), IQ_SIZE);

        for (std::uint16_t p = 0; p < NUM_PORTS; ++p) {
            std::int16_t re{};
            std::int16_t im{};
            const auto off = p * 2 * sizeof(std::int16_t);
            // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
            std::memcpy(&re, weights.data() + off, sizeof(re));
            std::memcpy(&im, weights.data() + off + sizeof(re), sizeof(im));
            // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
            EXPECT_EQ(re, static_cast<std::int16_t>(beam_id));
            EXPECT_EQ(im, static_cast<std::int16_t>(p + 1));
        }
    }
}

TEST(BfwStoreStoreDbtConfig, DuplicateBeamIdOverwrites) {
    const BfwConfig config{.static_beam_id_start = 1, .static_beam_id_end = 100};
    BfwStore store;
    store.register_cells(1, config);

    ASSERT_FALSE(store.store_dbt_config(0, make_test_dbt_config(1, 2, 1)));
    EXPECT_EQ(store.beam_count(0).value_or(0), 1U);

    ASSERT_FALSE(store.store_dbt_config(0, make_test_dbt_config(1, 4, 1)));
    EXPECT_EQ(store.beam_count(0).value_or(0), 1U);

    const auto weights2 = store.get_weights(0, 1);
    ASSERT_TRUE(weights2.has_value());
    EXPECT_EQ(weights2->size(), 4 * 2 * sizeof(std::int16_t));
}

TEST(BfwStoreStoreDbtConfig, DefaultNotConfigured) {
    const BfwStore store;
    // No cells registered — is_configured and beam_count return errors
    EXPECT_FALSE(store.is_configured(0).has_value());
    EXPECT_FALSE(store.beam_count(0).has_value());
}

TEST(BfwStoreStoreDbtConfig, ZeroBeams_SucceedsButNotConfigured) {
    BfwStore store;
    store.register_cells(1);
    EXPECT_FALSE(store.store_dbt_config(0, make_test_dbt_config(0, 4, 1)));
    EXPECT_FALSE(store.is_configured(0).value_or(true));
    EXPECT_EQ(store.beam_count(0).value_or(99), 0U);
}

TEST(BfwStoreStoreDbtConfig, PerCellIndependentStorage) {
    BfwStore store;
    store.register_cells(2);

    ASSERT_FALSE(store.store_dbt_config(0, make_test_dbt_config(1, 2, 1)));

    ASSERT_FALSE(store.store_dbt_config(1, make_test_dbt_config(1, 4, 5)));

    // Cell 0 has beam 1, not beam 5
    EXPECT_FALSE(store.get_weights(0, 1).value_or(std::span<const std::uint8_t>{}).empty());
    EXPECT_TRUE(store.get_weights(0, 5).value_or(std::span<const std::uint8_t>{}).empty());

    // Cell 1 has beam 5, not beam 1
    EXPECT_TRUE(store.get_weights(1, 1).value_or(std::span<const std::uint8_t>{}).empty());
    EXPECT_FALSE(store.get_weights(1, 5).value_or(std::span<const std::uint8_t>{}).empty());

    EXPECT_EQ(store.get_weights(0, 1)->size(), 2 * 2 * sizeof(std::int16_t));
    EXPECT_EQ(store.get_weights(1, 5)->size(), 4 * 2 * sizeof(std::int16_t));

    EXPECT_EQ(store.beam_count(0).value_or(0), 1U);
    EXPECT_EQ(store.beam_count(1).value_or(0), 1U);
}

TEST(BfwStoreStoreDbtConfig, CellIndexOutOfRange_ReturnsError) {
    BfwStore store;
    store.register_cells(1);
    EXPECT_TRUE(store.store_dbt_config(1, make_test_dbt_config(1, 2, 1)));
}

TEST(BfwStore, UpdateCellConfigDoesNotClearOtherCell) {
    BfwStore store;
    const BfwConfig cfg{};
    store.register_cells(2, cfg);
    const auto dbt = make_test_dbt_config(2, 4, 1);
    ASSERT_FALSE(store.store_dbt_config(1, dbt));
    const auto before = store.beam_count(1);
    ASSERT_TRUE(before.has_value());
    ASSERT_GT(*before, 0U);

    BfwConfig updated = cfg;
    updated.static_beam_id_start = 1;
    updated.static_beam_id_end = 100;
    ASSERT_FALSE(store.update_cell_config(0, updated));

    const auto after = store.beam_count(1);
    ASSERT_TRUE(after.has_value());
    EXPECT_EQ(*after, *before);
}

// ============================================================================
// BfwStore Sent-Flag Lifecycle Tests
// ============================================================================

TEST(BfwStoreSentFlags, TableDriven) {
    struct Case final {
        std::string_view description;
        std::size_t query_cell{};
        std::uint16_t query_beam{};
        std::size_t mark_cell{SIZE_MAX};
        std::uint16_t mark_beam{};
        bool reset_cell_0{};
        BfwSentStatus expected{};
    };
    static constexpr std::array CASES = {
            Case{"InitiallyNotYetSent", 0, 1, SIZE_MAX, 0, false, BfwSentStatus::NotYetSent},
            Case{"InitiallyNotYetSent_Cell1", 1, 1, SIZE_MAX, 0, false, BfwSentStatus::NotYetSent},
            Case{"MarkedBeam_SameCell", 0, 1, 0, 1, false, BfwSentStatus::AlreadySent},
            Case{"MarkedBeam_OtherCell", 1, 1, 0, 1, false, BfwSentStatus::NotYetSent},
            Case{"MarkedBeam_OtherBeam", 0, 2, 0, 1, false, BfwSentStatus::NotYetSent},
            Case{"ResetClearsCell", 0, 1, 0, 1, true, BfwSentStatus::NotYetSent},
            Case{"UnknownBeam", 0, 99, SIZE_MAX, 0, false, BfwSentStatus::NotInDbt},
    };
    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        const BfwConfig config{.static_beam_id_start = 1, .static_beam_id_end = 100};
        BfwStore store;
        store.register_cells(2, config);
        ASSERT_FALSE(store.store_dbt_config(0, make_test_dbt_config(3, 2, 1)));
        ASSERT_FALSE(store.store_dbt_config(1, make_test_dbt_config(3, 2, 1)));

        if (tc.mark_cell != SIZE_MAX) {
            EXPECT_FALSE(store.mark_sent(tc.mark_cell, tc.mark_beam));
        }
        if (tc.reset_cell_0) {
            EXPECT_FALSE(store.reset_sent_flags(0));
        }

        const auto status = store.get_sent_status(tc.query_cell, tc.query_beam);
        ASSERT_TRUE(status.has_value()) << "get_sent_status failed";
        EXPECT_EQ(*status, tc.expected);
    }
}

TEST(BfwStoreSentFlags, ResetIsolatedPerCell) {
    const BfwConfig config{.static_beam_id_start = 1, .static_beam_id_end = 100};
    BfwStore store;
    store.register_cells(3, config);
    ASSERT_FALSE(store.store_dbt_config(0, make_test_dbt_config(2, 2, 1)));
    ASSERT_FALSE(store.store_dbt_config(1, make_test_dbt_config(2, 2, 1)));
    ASSERT_FALSE(store.store_dbt_config(2, make_test_dbt_config(2, 2, 1)));

    EXPECT_FALSE(store.mark_sent(0, 1));
    EXPECT_FALSE(store.mark_sent(0, 2));
    EXPECT_FALSE(store.mark_sent(1, 1));
    EXPECT_FALSE(store.mark_sent(2, 1));
    EXPECT_FALSE(store.mark_sent(2, 2));

    EXPECT_FALSE(store.reset_sent_flags(0));

    EXPECT_EQ(
            store.get_sent_status(0, 1).value_or(BfwSentStatus::AlreadySent),
            BfwSentStatus::NotYetSent);
    EXPECT_EQ(
            store.get_sent_status(0, 2).value_or(BfwSentStatus::AlreadySent),
            BfwSentStatus::NotYetSent);
    EXPECT_EQ(*store.get_sent_status(1, 1), BfwSentStatus::AlreadySent);
    EXPECT_EQ(*store.get_sent_status(2, 1), BfwSentStatus::AlreadySent);
    EXPECT_EQ(*store.get_sent_status(2, 2), BfwSentStatus::AlreadySent);
}

TEST(BfwStoreSentFlags, OutOfRangeOpsReturnError) {
    const BfwConfig config{.static_beam_id_start = 1, .static_beam_id_end = 100};
    BfwStore store;
    store.register_cells(1, config);
    ASSERT_FALSE(store.store_dbt_config(0, make_test_dbt_config(1, 2, 1)));

    EXPECT_TRUE(store.mark_sent(99, 1));
    EXPECT_TRUE(store.reset_sent_flags(99));
    EXPECT_FALSE(store.get_sent_status(99, 1).has_value());
    EXPECT_FALSE(store.get_weights(99, 1).has_value());
    EXPECT_FALSE(store.is_configured(99).has_value());
    EXPECT_FALSE(store.beam_count(99).has_value());
}

// mark_sent must reject beam IDs absent from the DBT map, even when the ID is
// numerically inside the sent-flag range. Symmetric with get_sent_status.
TEST(BfwStoreSentFlags, MarkSentBeamTableDriven) {
    struct Case final {
        std::string_view description;
        std::uint16_t beam_id{};
        bool expect_error{};
    };
    static constexpr std::array CASES = {
            Case{"InsertedBeam_Succeeds", 1, false},
            Case{"NumericInRangeNotInDbt_ReturnsError", 5, true},
            Case{"BelowBase_ReturnsError", 0, true},
            Case{"AboveRange_ReturnsError", 200, true},
    };
    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        const BfwConfig config{.static_beam_id_start = 1, .static_beam_id_end = 100};
        BfwStore store;
        store.register_cells(1, config);
        // Range covers [1, 100]; only beams {1, 2} are inserted.
        ASSERT_FALSE(store.store_dbt_config(0, make_test_dbt_config(2, 2, 1)));

        const auto ec = store.mark_sent(0, tc.beam_id);
        EXPECT_EQ(static_cast<bool>(ec), tc.expect_error);
    }
}

// Send-once mode: a beam marked sent stays sent across slots; only an explicit
// reset (cell start) or a new DBT load makes it eligible again.
TEST(BfwStoreSentFlags, PersistsAcrossSlotsUntilReset) {
    const BfwConfig config{.static_beam_id_start = 1, .static_beam_id_end = 100};
    BfwStore store;
    store.register_cells(1, config);
    ASSERT_FALSE(store.store_dbt_config(0, make_test_dbt_config(2, 2, 1)));

    ASSERT_EQ(
            store.get_sent_status(0, 1).value_or(BfwSentStatus::NotInDbt),
            BfwSentStatus::NotYetSent);
    ASSERT_FALSE(store.mark_sent(0, 1));

    static constexpr int NUM_SLOTS = 20;
    for (int slot = 0; slot < NUM_SLOTS; ++slot) {
        SCOPED_TRACE(slot);
        EXPECT_EQ(
                store.get_sent_status(0, 1).value_or(BfwSentStatus::NotInDbt),
                BfwSentStatus::AlreadySent);
    }

    ASSERT_FALSE(store.reset_sent_flags(0));
    EXPECT_EQ(
            store.get_sent_status(0, 1).value_or(BfwSentStatus::NotInDbt),
            BfwSentStatus::NotYetSent);

    // Loading a new DBT also makes every beam eligible again.
    ASSERT_FALSE(store.mark_sent(0, 1));
    ASSERT_FALSE(store.store_dbt_config(0, make_test_dbt_config(2, 2, 1)));
    EXPECT_EQ(
            store.get_sent_status(0, 1).value_or(BfwSentStatus::NotInDbt),
            BfwSentStatus::NotYetSent);
}

// ============================================================================
// ConfigRequestBuilder helper (for make_bfw_dbt_config tests)
// ============================================================================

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

    void add_raw_tlv(std::uint16_t tag, std::span<const std::byte> payload) {
        auto tlv_span = std::span{buffer_}.subspan(offset_);
        auto *tlv = aerial::casts::assume_cast<scf_fapi_tl_t>(tlv_span.data());
        tlv->tag = tag;
        tlv->length = static_cast<std::uint16_t>(payload.size());
        // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-array-to-pointer-decay,hicpp-no-array-decay)
        std::memcpy(tlv->val, payload.data(), payload.size());
        const auto padded = ((payload.size() + 3) / 4) * 4;
        offset_ += sizeof(scf_fapi_tl_t) + padded;
        ++num_tlvs_;
    }

    void add_zero_length_tlv(std::uint16_t tag) {
        auto tlv_span = std::span{buffer_}.subspan(offset_);
        auto *tlv = aerial::casts::assume_cast<scf_fapi_tl_t>(tlv_span.data());
        tlv->tag = tag;
        tlv->length = 0;
        offset_ += sizeof(scf_fapi_tl_t);
        ++num_tlvs_;
    }

    [[nodiscard]] Result build() { return build_with_advertised_tlv_count(num_tlvs_); }

    [[nodiscard]] Result build_with_advertised_tlv_count(const std::uint8_t advertised_num_tlvs) {
        auto *msg = aerial::casts::assume_cast<scf_fapi_config_request_msg_t>(buffer_.data());
        msg->msg_body.num_tlvs = advertised_num_tlvs;
        return {msg, offset_ + sizeof(std::uint8_t)};
    }

private:
    std::vector<std::byte> buffer_;
    std::size_t offset_{sizeof(scf_fapi_config_request_msg_t)};
    std::uint8_t num_tlvs_{};
};

[[nodiscard]] std::vector<std::uint8_t> make_dbt_payload(
        const std::uint16_t num_beams,
        const std::uint16_t num_ports,
        const std::uint16_t beam_start) {
    const DbtPduBuilder dbt(num_beams, num_ports, beam_start);
    const auto *raw = aerial::casts::assume_cast<const std::uint8_t>(&dbt.pdu());
    const auto pdu_size =
            std::size_t{4} + std::size_t{num_beams} * (std::size_t{2} + std::size_t{num_ports} * 4);
    std::vector<std::uint8_t> payload(pdu_size);
    std::memcpy(payload.data(), raw, payload.size());
    return payload;
}

enum class DbtEncoding : std::uint8_t {
    None,
    TestMacDataBuf,
    InlineCompatibility,
    InlineTooShort,
    TestMacMalformedDataBuf,
    DuplicateTestMacMarkers,
};

struct MakeBfwDbtConfigCase final {
    std::string_view description;
    DbtEncoding encoding{};
    std::uint16_t dbt_num_beams{};
    std::uint16_t dbt_num_ports{};
    std::uint16_t dbt_beam_start{};
    bool prefix_other_tlvs{};
    bool suffix_other_tlvs{};
    bool data_buf_is_empty{};
    bool data_buf_without_dbt_marker{};
    bool malformed_data_buf_claims_more{};
    bool verify_store{};
    bool expect_error{};
    std::size_t expected_pdu_count{};
};

struct MakeBfwDbtConfigInput final {
    ConfigRequestBuilder builder;
    std::vector<std::uint8_t> data_buf;
    std::vector<std::uint8_t> expected_payload;
};

void add_non_dbt_config_tlvs(ConfigRequestBuilder &builder) {
    builder.add_tlv<std::uint16_t>(CONFIG_TLV_UL_BANDWIDTH, 100);
    builder.add_tlv<std::uint8_t>(CONFIG_TLV_PRACH_SUBC_SPACING, 1);
    builder.add_tlv<std::uint8_t>(CONFIG_TLV_PRACH_SEQ_LEN, 1);
}

void add_truncated_dbt_header(std::vector<std::uint8_t> &data_buf) {
    data_buf.resize(4);
    const std::uint16_t num_dig_beams = 3;
    const std::uint16_t num_txrus = 4;
    auto bytes = std::span{data_buf};
    std::memcpy(bytes.data(), &num_dig_beams, sizeof(num_dig_beams));
    std::memcpy(bytes.subspan(sizeof(num_dig_beams)).data(), &num_txrus, sizeof(num_txrus));
}

[[nodiscard]] MakeBfwDbtConfigInput make_bfw_dbt_config_input(const MakeBfwDbtConfigCase &tc) {
    MakeBfwDbtConfigInput input;
    if (tc.prefix_other_tlvs) {
        add_non_dbt_config_tlvs(input.builder);
    }

    switch (tc.encoding) {
    case DbtEncoding::None:
        if (tc.data_buf_without_dbt_marker) {
            input.data_buf =
                    make_dbt_payload(tc.dbt_num_beams, tc.dbt_num_ports, tc.dbt_beam_start);
        }
        break;
    case DbtEncoding::TestMacDataBuf:
        input.builder.add_zero_length_tlv(CONFIG_TLV_VENDOR_DIGITAL_BEAM_TABLE_PDU);
        if (!tc.data_buf_is_empty) {
            input.data_buf =
                    make_dbt_payload(tc.dbt_num_beams, tc.dbt_num_ports, tc.dbt_beam_start);
            input.expected_payload = input.data_buf;
        }
        break;
    case DbtEncoding::InlineCompatibility:
        input.expected_payload =
                make_dbt_payload(tc.dbt_num_beams, tc.dbt_num_ports, tc.dbt_beam_start);
        input.builder.add_raw_tlv(
                CONFIG_TLV_VENDOR_DIGITAL_BEAM_TABLE_PDU,
                std::as_bytes(std::span{input.expected_payload}));
        break;
    case DbtEncoding::InlineTooShort: {
        const std::array<std::byte, 2> short_payload{};
        input.builder.add_raw_tlv(CONFIG_TLV_VENDOR_DIGITAL_BEAM_TABLE_PDU, short_payload);
        break;
    }
    case DbtEncoding::TestMacMalformedDataBuf:
        input.builder.add_zero_length_tlv(CONFIG_TLV_VENDOR_DIGITAL_BEAM_TABLE_PDU);
        if (tc.malformed_data_buf_claims_more) {
            add_truncated_dbt_header(input.data_buf);
        } else {
            input.data_buf = {0x01, 0x02};
        }
        break;
    case DbtEncoding::DuplicateTestMacMarkers:
        input.builder.add_zero_length_tlv(CONFIG_TLV_VENDOR_DIGITAL_BEAM_TABLE_PDU);
        input.builder.add_zero_length_tlv(CONFIG_TLV_VENDOR_DIGITAL_BEAM_TABLE_PDU);
        input.data_buf = make_dbt_payload(tc.dbt_num_beams, tc.dbt_num_ports, tc.dbt_beam_start);
        input.expected_payload = input.data_buf;
        break;
    }

    if (tc.suffix_other_tlvs) {
        input.builder.add_tlv<std::uint8_t>(CONFIG_TLV_RSSI_MEAS, 1);
    }
    return input;
}

// ============================================================================
// make_bfw_dbt_config Tests
// ============================================================================

TEST(MakeBfwDbtConfig, TableDriven) {
    static constexpr std::array CASES = {
            MakeBfwDbtConfigCase{
                    .description = "TestMacStyleZeroLengthTlvUsesDataBuf",
                    .encoding = DbtEncoding::TestMacDataBuf,
                    .dbt_num_beams = 1,
                    .dbt_num_ports = 4,
                    .dbt_beam_start = 1,
                    .verify_store = true,
                    .expected_pdu_count = 1},
            MakeBfwDbtConfigCase{
                    .description = "TestMacStyleThreeBeamsUsesDataBuf",
                    .encoding = DbtEncoding::TestMacDataBuf,
                    .dbt_num_beams = 3,
                    .dbt_num_ports = 2,
                    .dbt_beam_start = 1,
                    .expected_pdu_count = 1},
            MakeBfwDbtConfigCase{
                    .description = "TestMacStyleZeroLengthTlvRejectsMissingDataBuf",
                    .encoding = DbtEncoding::TestMacDataBuf,
                    .data_buf_is_empty = true,
                    .expect_error = true},
            MakeBfwDbtConfigCase{
                    .description = "TestMacStyleZeroLengthTlvRejectsMalformedShortDataBuf",
                    .encoding = DbtEncoding::TestMacMalformedDataBuf,
                    .expect_error = true},
            MakeBfwDbtConfigCase{
                    .description = "TestMacStyleZeroLengthTlvRejectsMalformedTruncatedDataBuf",
                    .encoding = DbtEncoding::TestMacMalformedDataBuf,
                    .malformed_data_buf_claims_more = true,
                    .expect_error = true},
            MakeBfwDbtConfigCase{
                    .description = "SkipsNonDbtTlvsAroundTestMacDbt",
                    .encoding = DbtEncoding::TestMacDataBuf,
                    .dbt_num_beams = 2,
                    .dbt_num_ports = 4,
                    .dbt_beam_start = 1,
                    .prefix_other_tlvs = true,
                    .suffix_other_tlvs = true,
                    .expected_pdu_count = 1},
            MakeBfwDbtConfigCase{
                    .description = "InlineDbtTlvStillAcceptedForCompatibility",
                    .encoding = DbtEncoding::InlineCompatibility,
                    .dbt_num_beams = 1,
                    .dbt_num_ports = 4,
                    .dbt_beam_start = 1,
                    .expected_pdu_count = 1},
            MakeBfwDbtConfigCase{
                    .description = "InlineDbtTlvTooShort",
                    .encoding = DbtEncoding::InlineTooShort,
                    .expect_error = true},
            MakeBfwDbtConfigCase{
                    .description = "MultipleZeroLengthDbtTlvsWithOneDataBufFails",
                    .encoding = DbtEncoding::DuplicateTestMacMarkers,
                    .dbt_num_beams = 2,
                    .dbt_num_ports = 4,
                    .dbt_beam_start = 1,
                    .expect_error = true},
            MakeBfwDbtConfigCase{
                    .description = "NoDbtTlv_EmptyConfig",
                    .encoding = DbtEncoding::None,
                    .expected_pdu_count = 0},
            MakeBfwDbtConfigCase{
                    .description = "NonDbtTlvWithDataBufIgnored",
                    .encoding = DbtEncoding::None,
                    .dbt_num_beams = 1,
                    .dbt_num_ports = 4,
                    .dbt_beam_start = 1,
                    .prefix_other_tlvs = true,
                    .data_buf_without_dbt_marker = true,
                    .expected_pdu_count = 0},
    };
    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        auto input = make_bfw_dbt_config_input(tc);
        const auto [msg, body_len] = input.builder.build();
        const auto result =
                make_bfw_dbt_config(*msg, body_len, std::span<const std::uint8_t>{input.data_buf});

        if (tc.expect_error) {
            EXPECT_FALSE(result.has_value()) << "Expected error for: " << tc.description;
        } else {
            ASSERT_TRUE(result.has_value()) << result.error();
            EXPECT_EQ(result->pdus.size(), tc.expected_pdu_count);
            if (tc.expected_pdu_count == 1) {
                EXPECT_EQ(result->pdus.front().payload, input.expected_payload);
            }
            if (tc.verify_store) {
                BfwStore store;
                store.register_cells(
                        1, BfwConfig{.static_beam_id_start = 1, .static_beam_id_end = 100});
                ASSERT_FALSE(store.store_dbt_config(0, *result));
                EXPECT_TRUE(store.is_configured(0).value_or(false));
            }
        }
    }
}

// make_bfw_dbt_config must reject malformed length fields without reading past
// the end of the message buffer.
TEST(MakeBfwDbtConfig, MalformedInputTableDriven) {
    enum class Shape : std::uint8_t {
        BodyLenZero,
        BodyLenEqTlvOffsetWithTlvs,
        BodyLenEqTlvOffsetZeroTlvs,
        InlineDbtPayloadTruncated,
        OutOfLineDbtEmptyDataBuf,
        OutOfLineDbtHeaderTooShort,
        OutOfLineDbtPayloadTruncated,
        AdvertisedExtraTlvBufferExhausted,
    };
    struct Case final {
        std::string_view description;
        Shape shape{};
        bool expect_error{};
    };
    static constexpr std::array CASES = {
            Case{"BodyLenZero", Shape::BodyLenZero, true},
            Case{"BodyLenEqTlvOffsetZeroTlvs_Succeeds", Shape::BodyLenEqTlvOffsetZeroTlvs, false},
            Case{"BodyLenEqTlvOffsetWithTlvs_Fails", Shape::BodyLenEqTlvOffsetWithTlvs, true},
            Case{"InlineDbtPayloadTruncated", Shape::InlineDbtPayloadTruncated, true},
            Case{"OutOfLineDbtEmptyDataBuf", Shape::OutOfLineDbtEmptyDataBuf, true},
            Case{"OutOfLineDbtHeaderTooShort", Shape::OutOfLineDbtHeaderTooShort, true},
            Case{"OutOfLineDbtPayloadTruncated", Shape::OutOfLineDbtPayloadTruncated, true},
            Case{"AdvertisedExtraTlvBufferExhausted",
                 Shape::AdvertisedExtraTlvBufferExhausted,
                 true},
    };
    static constexpr std::size_t TLV_OFFSET = offsetof(scf_fapi_config_request_body_t, tlvs);

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        ConfigRequestBuilder builder;
        std::vector<std::uint8_t> data_buf;
        if (tc.shape == Shape::InlineDbtPayloadTruncated ||
            tc.shape == Shape::BodyLenEqTlvOffsetWithTlvs) {
            // DBT header claims 3 beams x 4 ports (payload needs > 4 bytes),
            // but only the 4 header bytes are emitted.
            std::array<std::byte, 4> hdr_only{};
            const std::uint16_t num_dig_beams = 3;
            const std::uint16_t num_txrus = 4;
            auto bytes = std::span{hdr_only};
            std::memcpy(bytes.data(), &num_dig_beams, sizeof(num_dig_beams));
            std::memcpy(bytes.subspan(sizeof(num_dig_beams)).data(), &num_txrus, sizeof(num_txrus));
            builder.add_raw_tlv(CONFIG_TLV_VENDOR_DIGITAL_BEAM_TABLE_PDU, hdr_only);
        }

        if (tc.shape == Shape::OutOfLineDbtEmptyDataBuf ||
            tc.shape == Shape::OutOfLineDbtHeaderTooShort) {
            builder.add_zero_length_tlv(CONFIG_TLV_VENDOR_DIGITAL_BEAM_TABLE_PDU);
        }

        if (tc.shape == Shape::OutOfLineDbtHeaderTooShort) {
            data_buf = {0x01, 0x02};
        }

        if (tc.shape == Shape::OutOfLineDbtPayloadTruncated) {
            builder.add_zero_length_tlv(CONFIG_TLV_VENDOR_DIGITAL_BEAM_TABLE_PDU);
            data_buf.resize(4);
            const std::uint16_t num_dig_beams = 3;
            const std::uint16_t num_txrus = 4;
            auto bytes = std::span{data_buf};
            std::memcpy(bytes.data(), &num_dig_beams, sizeof(num_dig_beams));
            std::memcpy(bytes.subspan(sizeof(num_dig_beams)).data(), &num_txrus, sizeof(num_txrus));
        }

        if (tc.shape == Shape::AdvertisedExtraTlvBufferExhausted) {
            builder.add_tlv<std::uint16_t>(CONFIG_TLV_UL_BANDWIDTH, 100);
        }
        const auto built = (tc.shape == Shape::AdvertisedExtraTlvBufferExhausted)
                                   ? builder.build_with_advertised_tlv_count(2)
                                   : builder.build();
        const auto [msg, body_len] = built;

        std::size_t call_body_len = body_len;
        switch (tc.shape) {
        case Shape::BodyLenZero:
            call_body_len = 0;
            break;
        case Shape::BodyLenEqTlvOffsetZeroTlvs:
        case Shape::BodyLenEqTlvOffsetWithTlvs:
            call_body_len = TLV_OFFSET;
            break;
        case Shape::InlineDbtPayloadTruncated:
        case Shape::OutOfLineDbtEmptyDataBuf:
        case Shape::OutOfLineDbtHeaderTooShort:
        case Shape::OutOfLineDbtPayloadTruncated:
            break; // use full body_len
        case Shape::AdvertisedExtraTlvBufferExhausted:
            call_body_len = TLV_OFFSET + sizeof(scf_fapi_tl_t) + sizeof(std::uint32_t);
            break;
        }

        const auto result =
                make_bfw_dbt_config(*msg, call_body_len, std::span<const std::uint8_t>{data_buf});
        EXPECT_EQ(result.has_value(), !tc.expect_error)
                << (tc.expect_error ? "expected error: " : "expected success: ") << tc.description;
        if (!tc.expect_error) {
            EXPECT_TRUE(result->pdus.empty());
        }
    }
}

TEST(MakeBfwDbtConfig, DeepCopiesPayload) {
    enum class DbtSource : std::uint8_t {
        InlineTlv,
        OutOfLineDataBuf,
    };

    for (const auto source : {DbtSource::InlineTlv, DbtSource::OutOfLineDataBuf}) {
        SCOPED_TRACE(source == DbtSource::InlineTlv ? "InlineTlv" : "OutOfLineDataBuf");

        BfwDbtConfig config;
        std::vector<std::uint8_t> source_payload = make_dbt_payload(1, 4, 1);

        {
            ConfigRequestBuilder builder;
            std::span<const std::uint8_t> data_buf;

            if (source == DbtSource::InlineTlv) {
                builder.add_raw_tlv(
                        CONFIG_TLV_VENDOR_DIGITAL_BEAM_TABLE_PDU,
                        std::as_bytes(std::span{source_payload}));
            } else {
                builder.add_zero_length_tlv(CONFIG_TLV_VENDOR_DIGITAL_BEAM_TABLE_PDU);
                data_buf = std::span<const std::uint8_t>{source_payload};
            }

            const auto [msg, body_len] = builder.build();
            auto parsed = make_bfw_dbt_config(*msg, body_len, data_buf);
            ASSERT_TRUE(parsed.has_value()) << parsed.error();
            config = std::move(*parsed);
        }

        std::ranges::fill(source_payload, std::uint8_t{0xA5});

        BfwStore store;
        store.register_cells(1, BfwConfig{.static_beam_id_start = 1, .static_beam_id_end = 100});
        ASSERT_FALSE(store.store_dbt_config(0, config));
        EXPECT_TRUE(store.is_configured(0).value_or(false));
    }
}

// ============================================================================
// BfwStore::store_dbt_config Tests
// ============================================================================

TEST(BfwStoreStoreDbtConfig, TableDriven) {
    enum class Shape : std::uint8_t {
        Empty,
        SinglePdu,
        TwoPdusAppend,
        TwoPdusDuplicateBeam,
        TwoPdusMismatchedNumTxrus,
        BeamOutOfRange,
        CellIndexOutOfRange,
    };
    struct Case final {
        std::string_view description;
        Shape shape{};
        std::uint16_t config_start{1};
        std::uint16_t config_end{100};
        std::size_t cell_index{0};
        bool expect_error{};
        bool expect_configured{};
        std::size_t expected_beam_count{};
        std::vector<std::uint16_t> expected_present_beams;
        std::vector<std::uint16_t> expected_absent_beams;
    };
    const std::vector<Case> cases = {
            Case{"Empty_SucceedsUnconfigured", Shape::Empty, 1, 100, 0, false, false, 0, {}, {}},
            Case{"SinglePdu_2Beams4Ports",
                 Shape::SinglePdu,
                 1,
                 100,
                 0,
                 false,
                 true,
                 2,
                 {1, 2},
                 {3}},
            Case{"TwoPdusAppend_NoOverlap",
                 Shape::TwoPdusAppend,
                 1,
                 100,
                 0,
                 false,
                 true,
                 4,
                 {1, 2, 5, 6},
                 {3, 4}},
            Case{"TwoPdus_DuplicateBeamId",
                 Shape::TwoPdusDuplicateBeam,
                 1,
                 100,
                 0,
                 false,
                 true,
                 1,
                 {1},
                 {2}},
            Case{"TwoPdus_MismatchedNumTxrus",
                 Shape::TwoPdusMismatchedNumTxrus,
                 1,
                 100,
                 0,
                 true,
                 false,
                 0,
                 {},
                 {1, 5}},
            Case{"BeamOutsideStaticRange",
                 Shape::BeamOutOfRange,
                 10,
                 20,
                 0,
                 true,
                 false,
                 0,
                 {},
                 {999}},
            Case{"CellIndexOutOfRange",
                 Shape::CellIndexOutOfRange,
                 1,
                 100,
                 1,
                 true,
                 false,
                 0,
                 {},
                 {}},
    };
    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.description);

        BfwStore store;
        store.register_cells(
                1,
                BfwConfig{
                        .static_beam_id_start = tc.config_start,
                        .static_beam_id_end = tc.config_end});

        BfwDbtConfig dbt{};
        switch (tc.shape) {
        case Shape::Empty:
            break;
        case Shape::SinglePdu: {
            dbt = make_test_dbt_config(2, 4, 1);
            break;
        }
        case Shape::TwoPdusAppend: {
            auto first = make_test_dbt_config(2, 4, 1);
            auto second = make_test_dbt_config(2, 4, 5);
            dbt.pdus.push_back(std::move(first.pdus.front()));
            dbt.pdus.push_back(std::move(second.pdus.front()));
            break;
        }
        case Shape::TwoPdusDuplicateBeam: {
            auto first = make_test_dbt_config(1, 2, 1);
            auto second = make_test_dbt_config(1, 2, 1);
            dbt.pdus.push_back(std::move(first.pdus.front()));
            dbt.pdus.push_back(std::move(second.pdus.front()));
            break;
        }
        case Shape::TwoPdusMismatchedNumTxrus: {
            auto first = make_test_dbt_config(1, 2, 1);
            auto second = make_test_dbt_config(1, 4, 5);
            dbt.pdus.push_back(std::move(first.pdus.front()));
            dbt.pdus.push_back(std::move(second.pdus.front()));
            break;
        }
        case Shape::BeamOutOfRange:
            dbt = make_test_dbt_config(1, 2, 999);
            break;
        case Shape::CellIndexOutOfRange:
            dbt = make_test_dbt_config(1, 2, 1);
            break;
        }

        const auto ec = store.store_dbt_config(tc.cell_index, dbt);
        EXPECT_EQ(static_cast<bool>(ec), tc.expect_error);
        if (tc.cell_index < 1) {
            EXPECT_EQ(store.is_configured(0).value_or(false), tc.expect_configured);
            EXPECT_EQ(store.beam_count(0).value_or(0), tc.expected_beam_count);
            for (const auto beam : tc.expected_present_beams) {
                SCOPED_TRACE(beam);
                EXPECT_FALSE(store.get_weights(0, beam)
                                     .value_or(std::span<const std::uint8_t>{})
                                     .empty());
            }
            for (const auto beam : tc.expected_absent_beams) {
                SCOPED_TRACE(beam);
                EXPECT_TRUE(store.get_weights(0, beam)
                                    .value_or(std::span<const std::uint8_t>{})
                                    .empty());
            }
        }
    }
}

// Loading an empty config after a populated one drops every prior beam.
TEST(BfwStoreStoreDbtConfig, EmptyAfterNonEmptyClearsTable) {
    BfwStore store;
    store.register_cells(1, BfwConfig{.static_beam_id_start = 1, .static_beam_id_end = 100});

    ASSERT_FALSE(store.store_dbt_config(0, make_test_dbt_config(2, 4, 1)));
    ASSERT_TRUE(store.is_configured(0).value_or(false));

    ASSERT_FALSE(store.store_dbt_config(0, BfwDbtConfig{}));
    EXPECT_FALSE(store.is_configured(0).value_or(true));
    EXPECT_TRUE(store.get_weights(0, 1).value_or(std::span<const std::uint8_t>{}).empty());
}

// Manually-crafted malformed payload (truncated) is rejected by byte-span
// validation before any record walking, leaving the cell unconfigured.
TEST(BfwStoreStoreDbtConfig, MalformedPayloadLeavesCellUnconfigured) {
    BfwStore store;
    store.register_cells(1, BfwConfig{.static_beam_id_start = 1, .static_beam_id_end = 100});

    ASSERT_FALSE(store.store_dbt_config(0, make_test_dbt_config(1, 2, 1)));
    ASSERT_TRUE(store.is_configured(0).value_or(false));

    BfwDbtConfig malformed{};
    // Header claims 5 beams × 4 ports but payload truncated to header only.
    std::vector<std::uint8_t> tiny(4, 0);
    const std::uint16_t num_beams = 5;
    const std::uint16_t num_ports = 4;
    const auto tiny_span = std::span{tiny};
    std::memcpy(tiny_span.data(), &num_beams, sizeof(num_beams));
    std::memcpy(tiny_span.subspan(sizeof(num_beams)).data(), &num_ports, sizeof(num_ports));
    malformed.pdus.push_back(BfwDbtPduConfig{.payload = std::move(tiny)});

    EXPECT_TRUE(store.store_dbt_config(0, malformed));
    EXPECT_FALSE(store.is_configured(0).value_or(true));
    EXPECT_TRUE(store.get_weights(0, 1).value_or(std::span<const std::uint8_t>{}).empty());
}

// ============================================================================
// BfwExt11Wire Populate Tests
// ============================================================================

TEST(BfwExt11Wire, PopulateTableDriven) {
    struct Case final {
        std::string_view description;
        bool is_dynamic{};
        std::uint16_t source_index{};
        std::uint16_t num_prbc{};
        std::uint16_t prg_size{};
        std::uint8_t bfw_iq_bitwidth{};
        std::uint16_t iq_size{};
        std::uint16_t num_bundles{};
        std::uint8_t expected_num_bund_prb{};
        std::uint8_t expected_comp_meth{};
        std::uint8_t expected_iq_width{};
        std::uint16_t expected_ext_len_words{};
    };

    static constexpr std::array CASES = {
            // Static cases
            Case{"Static_SingleBundle_24prbc", false, 0, 24, 24, 16, 32, 1, 24, 0, 0, 10},
            Case{"Static_SinglePrb", false, 0, 1, 1, 16, 128, 1, 1, 0, 0, 34},
            Case{"Static_MultiBundlePadding", false, 0, 10, 5, 16, 30, 2, 5, 0, 0, 18},
            Case{"Static_NumPrbcClampsAt255", false, 0, 300, 300, 16, 32, 2, 255, 0, 0, 19},
            Case{"Static_WidebandPrg273_TwoBundles", false, 0, 273, 273, 16, 32, 2, 255, 0, 0, 19},
            // Dynamic cases
            Case{"Dynamic_9bit_2PRG", true, 0, 12, 6, 9, 9, 2, 6, 1, 9, 8},
            Case{"Dynamic_9bit_1PRG", true, 3, 24, 24, 9, 9, 1, 24, 1, 9, 5},
            Case{"Dynamic_14bit_4PRG_16Ports", true, 1, 12, 3, 14, 56, 4, 3, 1, 14, 61},
            Case{"Dynamic_PrgSizeClampsTo255", true, 0, 300, 300, 9, 9, 2, 255, 1, 9, 8},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        BfwExt11Wire wire{};
        if (tc.is_dynamic) {
            wire.populate_dynamic(
                    tc.num_prbc,
                    tc.prg_size,
                    tc.bfw_iq_bitwidth,
                    tc.iq_size,
                    tc.num_bundles,
                    tc.source_index);
        } else {
            ASSERT_FALSE(
                    wire.populate_static(tc.num_prbc, tc.prg_size, tc.bfw_iq_bitwidth, tc.iq_size));
        }

        const auto f = wire.extract();
        EXPECT_EQ(f.ext_type, 11);
        EXPECT_FALSE(f.disable_bfws);
        EXPECT_EQ(f.num_bund_prb, tc.expected_num_bund_prb);
        EXPECT_EQ(f.bfw_comp_meth, tc.expected_comp_meth);
        EXPECT_EQ(f.bfw_iq_width, tc.expected_iq_width);
        EXPECT_EQ(f.ext_len_words, tc.expected_ext_len_words);

        EXPECT_EQ(wire.static_bfw, !tc.is_dynamic);
        EXPECT_EQ(wire.num_bundles, tc.num_bundles);
        EXPECT_EQ(wire.bfw_iq_size, tc.iq_size);
        EXPECT_EQ(wire.bfw_iq, nullptr);

        if (tc.is_dynamic) {
            ASSERT_TRUE(wire.bfw_source_index.has_value());
            if (wire.bfw_source_index.has_value()) {
                EXPECT_EQ(*wire.bfw_source_index, tc.source_index);
            }
        } else {
            EXPECT_FALSE(wire.bfw_source_index.has_value());
        }
    }
}

TEST(BfwExt11Wire, DynamicWidebandPrgTilesPast255Cap) {
    // Source is one 273-PRB PRG. numBundPrb cannot encode 273, so the RU reads
    // ceil(273/255) = 2 bundles. The extension length has to cover both.
    BfwExt11Wire wire{};
    wire.populate_dynamic(273, 273, 9, 9, /*num_prg_bundles=*/1, 0);

    const auto fields = wire.extract();
    EXPECT_EQ(fields.num_bund_prb, 255);
    EXPECT_EQ(wire.num_bundles, 2);
    EXPECT_EQ(wire.static_bfw_prg_size, 273);
    EXPECT_EQ(wire.static_bfw_num_prgs, 1);
    EXPECT_EQ(fields.ext_len_words, 8);
    EXPECT_FALSE(wire.static_bfw);
}

TEST(BfwExt11Wire, DefaultConstructedExtract) {
    const BfwExt11Wire wire{};
    const auto f = wire.extract();
    EXPECT_EQ(f.ext_type, 0);
    EXPECT_EQ(f.ext_len_words, 0);
    EXPECT_FALSE(f.disable_bfws);
    EXPECT_EQ(f.num_bund_prb, 0);
    EXPECT_EQ(f.bfw_comp_meth, 0);
    EXPECT_EQ(f.bfw_iq_width, 0);
}

// num_prbc == 0 is always invalid (bundle count would be zero, header is bogus).
// prg_size == 0 is tolerated -- falls back to num_prbc as the divisor.
TEST(BfwExt11Wire, PopulateStaticInvalidInputTableDriven) {
    struct Case final {
        std::string_view description;
        std::uint16_t num_prbc{};
        std::uint16_t prg_size{};
        bool expect_error{};
    };
    static constexpr std::array CASES = {
            Case{"BothZero_ReturnsError", 0, 0, true},
            Case{"NumPrbcZero_ReturnsError", 0, 1, true},
            Case{"PrgSizeZero_FallsBackToNumPrbc", 1, 0, false},
            Case{"BothNonZero", 24, 12, false},
    };
    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        BfwExt11Wire wire{};
        const auto ec = wire.populate_static(tc.num_prbc, tc.prg_size, 16, 32);
        EXPECT_EQ(static_cast<bool>(ec), tc.expect_error);
    }
}

// ============================================================================
// append_dynamic_bfw_source_descriptor Tests
// ============================================================================

TEST(AppendDynamicBfwSourceDescriptor, TableDriven) {
    struct Case final {
        std::string_view description;
        std::vector<CompletionRecordParams> records;
        std::uint16_t target_pdu_index{};
        std::uint16_t rnti{0x1234};
        std::uint16_t rb_start{};
        std::uint16_t rb_size{50};
        std::uint8_t num_layers{1};
        std::uint8_t start_symbol{};
        std::uint8_t num_symbols{14};
        std::uint64_t port_mask{0x1};
        std::size_t descriptor_capacity{4};
        std::optional<aerial::oran::OranErrc> expected_error;
        std::optional<std::uint16_t> expected_index;
        std::uint16_t expected_source_start{};
        std::uint16_t expected_source_size{50};
        std::optional<std::uint16_t> expected_bfw_iq_size;
        std::uint8_t expected_layer_base{};
        std::uint8_t expected_group_layers{1};
        std::optional<std::uint8_t> expected_layer_for_port0{0};
        std::optional<std::uint8_t> expected_layer_for_port1;
    };

    const auto cases = [] {
        std::vector<Case> out;

        auto tc = Case{};
        tc.description = "exact_record_match";
        tc.records = {CompletionRecordParams{.target_pdu_index = 0}};
        tc.expected_index = 0;
        out.push_back(std::move(tc));

        tc = Case{};
        tc.description = "allocation_subset_of_record";
        tc.records = {CompletionRecordParams{.target_pdu_index = 0, .rb_start = 0, .rb_size = 100}};
        tc.rb_start = 10;
        tc.rb_size = 20;
        tc.expected_index = 0;
        tc.expected_source_start = 0;
        tc.expected_source_size = 100;
        out.push_back(std::move(tc));

        tc = Case{};
        tc.description = "odd_bfw_iq_bits_round_up_to_full_byte";
        tc.records = {CompletionRecordParams{
                .target_pdu_index = 0, .num_antenna_ports = 1, .bfw_iq_bitwidth = 9}};
        tc.expected_index = 0;
        tc.expected_bfw_iq_size = 3;
        out.push_back(std::move(tc));

        tc = Case{};
        tc.description = "bfw_pdu_index_ignored_when_rnti_unique";
        tc.records = {CompletionRecordParams{.target_pdu_index = 1}};
        tc.target_pdu_index = 0;
        tc.expected_index = 0;
        out.push_back(std::move(tc));

        tc = Case{};
        tc.description = "nrsim_90153_bfw_group_order_vs_pdsch_ordinal";
        tc.records = {
                CompletionRecordParams{.target_pdu_index = 0, .rnti = 7, .rb_size = 273},
                CompletionRecordParams{.target_pdu_index = 6, .rnti = 8, .rb_size = 273}};
        tc.target_pdu_index = 1;
        tc.rnti = 8;
        tc.rb_size = 273;
        tc.expected_index = 0;
        tc.expected_source_size = 273;
        out.push_back(std::move(tc));

        tc = Case{};
        tc.description = "same_rnti_disambiguated_by_pdu_index";
        tc.records = {
                CompletionRecordParams{.target_pdu_index = 6, .rnti = 8, .rb_size = 100},
                CompletionRecordParams{.target_pdu_index = 1, .rnti = 8, .rb_size = 80}};
        tc.target_pdu_index = 1;
        tc.rnti = 8;
        tc.expected_index = 0;
        tc.expected_source_size = 80;
        out.push_back(std::move(tc));

        tc = Case{};
        tc.description = "rnti_mismatch";
        tc.records = {CompletionRecordParams{.target_pdu_index = 0, .rnti = 0x2222}};
        tc.expected_error = aerial::oran::OranErrc::DynamicBfwCompletionRecordNotFound;
        out.push_back(std::move(tc));

        tc = Case{};
        tc.description = "record_does_not_contain_allocation";
        tc.records = {CompletionRecordParams{.target_pdu_index = 0, .rb_start = 10, .rb_size = 10}};
        tc.rb_start = 0;
        tc.rb_size = 50;
        tc.expected_error = aerial::oran::OranErrc::DynamicBfwCompletionRecordNotFound;
        out.push_back(std::move(tc));

        tc = Case{};
        tc.description = "duplicate_matching_records";
        tc.records = {
                CompletionRecordParams{.target_pdu_index = 0},
                CompletionRecordParams{.target_pdu_index = 0}};
        tc.expected_error = aerial::oran::OranErrc::InvalidParameter;
        out.push_back(std::move(tc));

        tc = Case{};
        tc.description = "bad_layer_count";
        tc.records = {CompletionRecordParams{
                .target_pdu_index = 0, .num_layers = 2, .group_num_layers = 1}};
        tc.num_layers = 2;
        tc.port_mask = 0x3;
        tc.expected_error = aerial::oran::OranErrc::InvalidParameter;
        out.push_back(std::move(tc));

        tc = Case{};
        tc.description = "descriptor_capacity_exhausted";
        tc.records = {CompletionRecordParams{.target_pdu_index = 0}};
        tc.descriptor_capacity = 0;
        tc.expected_error = aerial::oran::OranErrc::InsufficientBuffers;
        out.push_back(std::move(tc));

        tc = Case{};
        tc.description = "uei_permutation_does_not_reorder_dmrs_ports";
        tc.records = {CompletionRecordParams{
                .target_pdu_index = 0,
                .num_layers = 2,
                .group_num_layers = 2,
                .host_bfws_iova = 0x11110000ULL,
                .device_bfws_iova = 0x22220000ULL,
                .use_device_bfws = true,
                .ue_layer_indices = {1, 0, 2, 3}}};
        tc.num_layers = 2;
        tc.port_mask = 0x3;
        tc.expected_index = 0;
        tc.expected_group_layers = 2;
        tc.expected_layer_for_port0 = 0;
        tc.expected_layer_for_port1 = 1;
        out.push_back(std::move(tc));

        return out;
    }();

    std::array<std::uint8_t, 4096> bfw_storage{};
    std::array<std::uint8_t, 4096> device_bfw_storage{};
    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.description);

        std::vector<DynamicBfwCompletionRecord> records;
        records.reserve(tc.records.size());
        for (const auto &params : tc.records) {
            records.push_back(
                    make_completion_record(params, bfw_storage.data(), device_bfw_storage.data()));
        }

        aerial::oran::CPlaneSlotData slot_data{};
        slot_data.bfw.reserve(aerial::oran::BfwSlotState::ReserveParams{
                .num_ports = 4,
                .max_prbs = aerial::oran::MAX_PRBS_FR1_100MHZ,
                .max_dynamic_bfw_groups = tc.descriptor_capacity});

        const auto result = aerial::oran::append_dynamic_bfw_source_descriptor(
                records,
                slot_data.bfw,
                aerial::oran::DynamicBfwDescriptorRequest{
                        .target_pdu_index = tc.target_pdu_index,
                        .rnti = tc.rnti,
                        .rb_start = tc.rb_start,
                        .rb_size = tc.rb_size,
                        .num_layers = tc.num_layers,
                        .start_symbol = tc.start_symbol,
                        .num_symbols = tc.num_symbols,
                        .port_mask = tc.port_mask});

        if (tc.expected_error.has_value()) {
            ASSERT_FALSE(result.has_value());
            EXPECT_EQ(result.error(), aerial::oran::make_error_code(*tc.expected_error));
            continue;
        }

        ASSERT_TRUE(result.has_value()) << result.error().message();
        ASSERT_TRUE(tc.expected_index.has_value());
        ASSERT_EQ(*result, *tc.expected_index);
        ASSERT_EQ(slot_data.bfw.dynamic_source_descriptors.size(), 1U);
        ASSERT_FALSE(records.empty());
        const auto &src = slot_data.bfw.dynamic_source_descriptors.front();
        EXPECT_EQ(src.start_prb, tc.expected_source_start);
        EXPECT_EQ(src.num_prbs, tc.expected_source_size);
        EXPECT_EQ(src.layer_base, tc.expected_layer_base);
        EXPECT_EQ(src.group_num_layers, tc.expected_group_layers);
        EXPECT_EQ(src.start_symbol, tc.start_symbol);
        EXPECT_EQ(src.num_symbols, tc.num_symbols);
        EXPECT_EQ(src.num_prgs, records.front().num_prgs);
        EXPECT_EQ(src.prg_size, records.front().prg_size);
        const auto expected_bfw_iq_size =
                tc.expected_bfw_iq_size.value_or(static_cast<std::uint16_t>(
                        (records.front().num_antenna_ports * 2U * records.front().bfw_iq_bitwidth +
                         7U) /
                        8U));
        EXPECT_EQ(src.bfw_iq_size, expected_bfw_iq_size);
        EXPECT_EQ(src.host_bfws_iova, records.front().host_bfws_iova);
        EXPECT_EQ(src.device_bfws_iova, records.front().device_bfws_iova);
        EXPECT_EQ(src.host_bfws, bfw_storage.data());
        EXPECT_EQ(
                src.device_bfws,
                records.front().device_bfws == nullptr ? nullptr : device_bfw_storage.data());
        if (tc.expected_layer_for_port0.has_value()) {
            EXPECT_EQ(src.layer_order.layer_for_port(0), *tc.expected_layer_for_port0);
        }
        if (tc.expected_layer_for_port1.has_value()) {
            EXPECT_EQ(src.layer_order.layer_for_port(1), *tc.expected_layer_for_port1);
        }
    }
}

// A slot whose tracking arrays were not reset must never take a dynamic source,
// whatever the completion records say.
TEST(AppendDynamicBfwSourceDescriptor, RejectsSlotWithDynamicBfwDisabled) {
    aerial::oran::CPlaneSlotData slot_data{};
    slot_data.bfw.dynamic_bfw_enabled = false;

    const auto result = aerial::oran::append_dynamic_bfw_source_descriptor(
            {}, slot_data.bfw, aerial::oran::DynamicBfwDescriptorRequest{.rnti = 0x1234});

    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(
            result.error(),
            aerial::oran::make_error_code(aerial::oran::OranErrc::InvalidParameter));
    EXPECT_TRUE(slot_data.bfw.dynamic_source_descriptors.empty());
}

TEST(AppendDynamicBfwSourceDescriptor, MismatchedRntiBindsOnlyUnclaimedRecord) {
    std::array<std::uint8_t, 64> claimed_storage{};
    std::array<std::uint8_t, 64> leftover_storage{};
    const auto claimed = make_completion_record(
            CompletionRecordParams{.target_pdu_index = 1, .rnti = 0x1234}, claimed_storage.data());
    const auto leftover = make_completion_record(
            CompletionRecordParams{.target_pdu_index = 0, .rnti = 0x4321}, leftover_storage.data());
    const std::array records{claimed, leftover};
    const std::array allocations{
            aerial::oran::DynamicBfwAllocationId{.rnti = 0x1234, .rb_size = 50},
            aerial::oran::DynamicBfwAllocationId{.rnti = 0x2234, .rb_size = 50}};

    aerial::oran::CPlaneSlotData slot_data{};
    slot_data.bfw.reserve(aerial::oran::BfwSlotState::ReserveParams{
            .num_ports = 4,
            .max_prbs = aerial::oran::MAX_PRBS_FR1_100MHZ,
            .max_dynamic_bfw_groups = 4});

    // target_pdu_index 1 equals the claimed record. RNTI 0x2234 must still get
    // the unclaimed record, not the one with the same numeric index.
    const auto result = aerial::oran::append_dynamic_bfw_source_descriptor(
            records,
            slot_data.bfw,
            aerial::oran::DynamicBfwDescriptorRequest{
                    .target_pdu_index = 1,
                    .rnti = 0x2234,
                    .rb_size = 50,
                    .num_layers = 1,
                    .num_symbols = 14,
                    .port_mask = 0x1},
            aerial::oran::MissingCompletionLogPolicy::LogError,
            allocations);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    ASSERT_EQ(slot_data.bfw.dynamic_source_descriptors.size(), 1U);
    EXPECT_EQ(slot_data.bfw.dynamic_source_descriptors.front().host_bfws, leftover_storage.data());
}

TEST(AppendDynamicBfwSourceDescriptor, DuplicateRntiDoesNotClaimEveryCopy) {
    std::array<std::uint8_t, 64> first_storage{};
    std::array<std::uint8_t, 64> second_storage{};
    std::array<std::uint8_t, 64> other_storage{};
    const auto first = make_completion_record(
            CompletionRecordParams{.target_pdu_index = 0, .rnti = 0x1234}, first_storage.data());
    const auto second = make_completion_record(
            CompletionRecordParams{.target_pdu_index = 1, .rnti = 0x1234}, second_storage.data());
    const auto other = make_completion_record(
            CompletionRecordParams{.target_pdu_index = 2, .rnti = 0x4321}, other_storage.data());
    const std::array records{first, second, other};
    const std::array allocations{
            aerial::oran::DynamicBfwAllocationId{.rnti = 0x1234, .rb_size = 50},
            aerial::oran::DynamicBfwAllocationId{.rnti = 0x2234, .rb_size = 50}};

    aerial::oran::CPlaneSlotData slot_data{};
    slot_data.bfw.reserve(aerial::oran::BfwSlotState::ReserveParams{
            .num_ports = 4,
            .max_prbs = aerial::oran::MAX_PRBS_FR1_100MHZ,
            .max_dynamic_bfw_groups = 4});

    const auto result = aerial::oran::append_dynamic_bfw_source_descriptor(
            records,
            slot_data.bfw,
            aerial::oran::DynamicBfwDescriptorRequest{
                    .target_pdu_index = 2,
                    .rnti = 0x2234,
                    .rb_size = 50,
                    .num_layers = 1,
                    .num_symbols = 14,
                    .port_mask = 0x1},
            aerial::oran::MissingCompletionLogPolicy::Suppress,
            allocations);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(
            result.error(),
            aerial::oran::make_error_code(
                    aerial::oran::OranErrc::DynamicBfwCompletionRecordNotFound));
}

TEST(AppendDynamicBfwSourceDescriptor, TwoUnclaimedRecordsAreNotPaired) {
    std::array<std::uint8_t, 64> storage{};
    const auto first = make_completion_record(
            CompletionRecordParams{.target_pdu_index = 0, .rnti = 0x1111}, storage.data());
    const auto second = make_completion_record(
            CompletionRecordParams{.target_pdu_index = 1, .rnti = 0x2222}, storage.data());
    const std::array records{first, second};
    const std::array allocations{
            aerial::oran::DynamicBfwAllocationId{.rnti = 0x3333, .rb_size = 50},
            aerial::oran::DynamicBfwAllocationId{.rnti = 0x4444, .rb_size = 50}};

    aerial::oran::CPlaneSlotData slot_data{};
    slot_data.bfw.reserve(aerial::oran::BfwSlotState::ReserveParams{
            .num_ports = 4,
            .max_prbs = aerial::oran::MAX_PRBS_FR1_100MHZ,
            .max_dynamic_bfw_groups = 4});

    const auto result = aerial::oran::append_dynamic_bfw_source_descriptor(
            records,
            slot_data.bfw,
            aerial::oran::DynamicBfwDescriptorRequest{
                    .target_pdu_index = 1,
                    .rnti = 0x4444,
                    .rb_size = 50,
                    .num_layers = 1,
                    .num_symbols = 14,
                    .port_mask = 0x1},
            aerial::oran::MissingCompletionLogPolicy::Suppress,
            allocations);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(
            result.error(),
            aerial::oran::make_error_code(
                    aerial::oran::OranErrc::DynamicBfwCompletionRecordNotFound));
}

TEST(AppendDynamicBfwSourceDescriptor, TtiWalkOrderLayerBaseIgnoresBfwGroupOrder) {
    std::array<std::uint8_t, 4096> bfw_storage{};
    const auto rec7 = make_completion_record(
            CompletionRecordParams{
                    .target_pdu_index = 0, .rnti = 7, .num_layers = 2, .group_num_layers = 16},
            bfw_storage.data());
    const auto rec8 = make_completion_record(
            CompletionRecordParams{
                    .target_pdu_index = 6,
                    .rnti = 8,
                    .layer_base = 6,
                    .num_layers = 1,
                    .group_num_layers = 16},
            bfw_storage.data());
    const std::array records{rec7, rec8};

    aerial::oran::CPlaneSlotData slot_data{};
    slot_data.bfw.reserve(aerial::oran::BfwSlotState::ReserveParams{
            .num_ports = 4,
            .max_prbs = aerial::oran::MAX_PRBS_FR1_100MHZ,
            .max_dynamic_bfw_groups = 4});

    const auto first = aerial::oran::append_dynamic_bfw_source_descriptor(
            records,
            slot_data.bfw,
            aerial::oran::DynamicBfwDescriptorRequest{
                    .target_pdu_index = 0,
                    .rnti = 7,
                    .rb_size = 50,
                    .num_layers = 2,
                    .num_symbols = 14,
                    .port_mask = 0x3});
    ASSERT_TRUE(first.has_value()) << first.error().message();

    const auto second = aerial::oran::append_dynamic_bfw_source_descriptor(
            records,
            slot_data.bfw,
            aerial::oran::DynamicBfwDescriptorRequest{
                    .target_pdu_index = 1,
                    .rnti = 8,
                    .rb_size = 50,
                    .num_layers = 1,
                    .num_symbols = 14,
                    .port_mask = 0x4});
    ASSERT_TRUE(second.has_value()) << second.error().message();

    ASSERT_EQ(slot_data.bfw.dynamic_source_descriptors.size(), 2U);
    EXPECT_EQ(slot_data.bfw.dynamic_source_descriptors[0].layer_base, 0);
    EXPECT_EQ(slot_data.bfw.dynamic_source_descriptors[1].layer_base, 2);
}

TEST(AppendDynamicBfwSourceDescriptor, Nrsim90103UeAntennaIndexIsNotDensePortIndex) {
    // 16-layer MU-MIMO group: each PDSCH PDU has one DMRS bit while CVI uei0 is
    // the UE-antenna index in the group (0..3), not an index into that 1-bit mask.
    std::array<std::uint8_t, 4096> bfw_storage{};
    const auto rec0 = make_completion_record(
            CompletionRecordParams{
                    .target_pdu_index = 0,
                    .rnti = 0x4,
                    .rb_size = aerial::oran::MAX_PRBS_FR1_100MHZ,
                    .num_layers = 1,
                    .group_num_layers = 16,
                    .ue_layer_indices = {0, 1, 2, 3}},
            bfw_storage.data());
    const auto rec1 = make_completion_record(
            CompletionRecordParams{
                    .target_pdu_index = 1,
                    .rnti = 0xd,
                    .rb_size = aerial::oran::MAX_PRBS_FR1_100MHZ,
                    .layer_base = 1,
                    .num_layers = 1,
                    .group_num_layers = 16,
                    .ue_layer_indices = {1, 0, 2, 3}},
            bfw_storage.data());
    const std::array records{rec0, rec1};

    aerial::oran::CPlaneSlotData slot_data{};
    slot_data.bfw.reserve(aerial::oran::BfwSlotState::ReserveParams{
            .num_ports = 16,
            .max_prbs = aerial::oran::MAX_PRBS_FR1_100MHZ,
            .max_dynamic_bfw_groups = 16});

    const auto first = aerial::oran::append_dynamic_bfw_source_descriptor(
            records,
            slot_data.bfw,
            aerial::oran::DynamicBfwDescriptorRequest{
                    .target_pdu_index = 0,
                    .rnti = 0x4,
                    .rb_size = 273,
                    .num_layers = 1,
                    .num_symbols = 14,
                    .port_mask = 0x1});
    ASSERT_TRUE(first.has_value()) << first.error().message();

    const auto second = aerial::oran::append_dynamic_bfw_source_descriptor(
            records,
            slot_data.bfw,
            aerial::oran::DynamicBfwDescriptorRequest{
                    .target_pdu_index = 1,
                    .rnti = 0xd,
                    .rb_size = 273,
                    .num_layers = 1,
                    .num_symbols = 14,
                    .port_mask = 0x2});
    ASSERT_TRUE(second.has_value()) << second.error().message();

    ASSERT_EQ(slot_data.bfw.dynamic_source_descriptors.size(), 2U);
    EXPECT_EQ(slot_data.bfw.dynamic_source_descriptors[0].layer_base, 0);
    EXPECT_EQ(slot_data.bfw.dynamic_source_descriptors[1].layer_base, 1);
    EXPECT_EQ(slot_data.bfw.dynamic_source_descriptors[1].layer_order.layer_for_port(1), 0);
}

TEST(AppendDynamicBfwSourceDescriptor, Nrsim90612CviUeAntCountNeedNotMatchPdschLayers) {
    // 64TR mixed UEG: CVI num_layers is BFW num_ue_ants. PDSCH rnti 0x8 can be
    // 1-layer / 1-bit DMRS while the matching CVI record has two UE antennas.
    std::array<std::uint8_t, 4096> bfw_storage{};
    const auto rec7 = make_completion_record(
            CompletionRecordParams{
                    .target_pdu_index = 0,
                    .rnti = 0x7,
                    .rb_size = aerial::oran::MAX_PRBS_FR1_100MHZ,
                    .num_layers = 1,
                    .group_num_layers = 16,
                    .ue_layer_indices = {0, 1, 2, 3}},
            bfw_storage.data());
    const auto rec8 = make_completion_record(
            CompletionRecordParams{
                    .target_pdu_index = 1,
                    .rnti = 0x8,
                    .rb_size = aerial::oran::MAX_PRBS_FR1_100MHZ,
                    .layer_base = 1,
                    .num_layers = 2,
                    .group_num_layers = 16,
                    .ue_layer_indices = {1, 0, 2, 3}},
            bfw_storage.data());
    const std::array records{rec7, rec8};

    aerial::oran::CPlaneSlotData slot_data{};
    slot_data.bfw.reserve(aerial::oran::BfwSlotState::ReserveParams{
            .num_ports = 16,
            .max_prbs = aerial::oran::MAX_PRBS_FR1_100MHZ,
            .max_dynamic_bfw_groups = 16});

    const auto first = aerial::oran::append_dynamic_bfw_source_descriptor(
            records,
            slot_data.bfw,
            aerial::oran::DynamicBfwDescriptorRequest{
                    .target_pdu_index = 0,
                    .rnti = 0x7,
                    .rb_size = 273,
                    .num_layers = 1,
                    .num_symbols = 14,
                    .port_mask = 0x1});
    ASSERT_TRUE(first.has_value()) << first.error().message();

    const auto second = aerial::oran::append_dynamic_bfw_source_descriptor(
            records,
            slot_data.bfw,
            aerial::oran::DynamicBfwDescriptorRequest{
                    .target_pdu_index = 1,
                    .rnti = 0x8,
                    .rb_size = 273,
                    .num_layers = 1,
                    .num_symbols = 14,
                    .port_mask = 0x2});
    ASSERT_TRUE(second.has_value()) << second.error().message();

    ASSERT_EQ(slot_data.bfw.dynamic_source_descriptors.size(), 2U);
    EXPECT_EQ(slot_data.bfw.dynamic_source_descriptors[0].layer_base, 0);
    EXPECT_EQ(slot_data.bfw.dynamic_source_descriptors[1].layer_base, 1);
    EXPECT_EQ(slot_data.bfw.dynamic_source_descriptors[1].layer_order.layer_for_port(1), 0);
    EXPECT_EQ(slot_data.bfw.dynamic_source_descriptors[1].layer_order.num_layers(), 1);
}

TEST(AppendDynamicBfwSourceDescriptor, ExtraPdschLayersMapOntoRemainingDmrsBits) {
    std::array<std::uint8_t, 4096> bfw_storage{};
    const auto rec = make_completion_record(
            CompletionRecordParams{
                    .target_pdu_index = 0,
                    .rnti = 0x8,
                    .rb_size = 273,
                    .num_layers = 1,
                    .group_num_layers = 16,
                    .ue_layer_indices = {0, 1, 2, 3}},
            bfw_storage.data());

    aerial::oran::CPlaneSlotData slot_data{};
    slot_data.bfw.reserve(aerial::oran::BfwSlotState::ReserveParams{
            .num_ports = 16,
            .max_prbs = aerial::oran::MAX_PRBS_FR1_100MHZ,
            .max_dynamic_bfw_groups = 4});

    const auto result = aerial::oran::append_dynamic_bfw_source_descriptor(
            std::span{&rec, 1},
            slot_data.bfw,
            aerial::oran::DynamicBfwDescriptorRequest{
                    .target_pdu_index = 0,
                    .rnti = 0x8,
                    .rb_size = 273,
                    .num_layers = 2,
                    .num_symbols = 14,
                    .port_mask = 0x3});
    ASSERT_TRUE(result.has_value()) << result.error().message();
    const auto &src = slot_data.bfw.dynamic_source_descriptors.front();
    EXPECT_EQ(src.layer_order.num_layers(), 2);
    EXPECT_EQ(src.layer_order.layer_for_port(0), 0);
    EXPECT_EQ(src.layer_order.layer_for_port(1), 1);
    EXPECT_EQ(src.layer_base, 0);

    const auto second = aerial::oran::append_dynamic_bfw_source_descriptor(
            std::span{&rec, 1},
            slot_data.bfw,
            aerial::oran::DynamicBfwDescriptorRequest{
                    .target_pdu_index = 0,
                    .rnti = 0x8,
                    .rb_size = 273,
                    .num_layers = 1,
                    .num_symbols = 14,
                    .port_mask = 0x4});
    ASSERT_TRUE(second.has_value()) << second.error().message();
    ASSERT_EQ(slot_data.bfw.dynamic_source_descriptors.size(), 2U);
    EXPECT_EQ(slot_data.bfw.dynamic_source_descriptors[1].layer_order.num_layers(), 1);
    EXPECT_EQ(slot_data.bfw.dynamic_source_descriptors[1].layer_base, 2)
            << "TTI cursor must advance by emitted layer_order.num_layers(), not match->num_layers";
}

// ============================================================================
// populate_static_bfw_ext11 Tests
// ============================================================================

TEST(PopulateStaticBfwExt11, TableDriven) {
    struct Case final {
        std::string_view description;
        std::uint16_t beam_id{};
        std::uint16_t store_num_beams{1};
        bool already_sent{};
        bool send_once{true};
        SectionExtMask initial_ext_mask{SectionExtMask::None};
        std::uint16_t num_prbc{24};
        std::uint16_t prg_size{24};
        std::uint16_t num_prgs{1};
        std::optional<aerial::oran::OranErrc> expected_error;
        StaticBfwResult expected_result{};
        bool expect_ext11{};
        bool expect_beam_7fff{};
        bool expect_ext5_ef{};
        std::optional<std::uint16_t> expected_num_bundles;
        std::optional<std::uint8_t> expected_num_bund_prb;
        std::vector<std::pair<std::uint16_t, BfwSentStatus>> expected_sent_status;
    };
    const auto cases = [] {
        std::vector<Case> out;

        auto tc = Case{};
        tc.description = "FirstSend";
        tc.beam_id = 1;
        tc.expected_result = StaticBfwResult::Ext11Populated;
        tc.expect_ext11 = true;
        tc.expect_beam_7fff = true;
        out.push_back(std::move(tc));

        tc = Case{};
        tc.description = "AlreadySent_SendOnce";
        tc.beam_id = 1;
        tc.already_sent = true;
        tc.expected_result = StaticBfwResult::AlreadySent;
        out.push_back(std::move(tc));

        tc = Case{};
        tc.description = "AlreadySent_SendAlways";
        tc.beam_id = 1;
        tc.already_sent = true;
        tc.send_once = false;
        tc.expected_result = StaticBfwResult::Ext11Populated;
        tc.expect_ext11 = true;
        tc.expect_beam_7fff = true;
        out.push_back(std::move(tc));

        tc = Case{};
        tc.description = "NotInDBT_Predefined";
        tc.beam_id = 99;
        tc.store_num_beams = 0;
        tc.expected_result = StaticBfwResult::PredefinedBeam;
        out.push_back(std::move(tc));

        tc = Case{};
        tc.description = "Ext5Chaining";
        tc.beam_id = 1;
        tc.initial_ext_mask = SectionExtMask::Ext5;
        tc.expected_result = StaticBfwResult::Ext11Populated;
        tc.expect_ext11 = true;
        tc.expect_beam_7fff = true;
        tc.expect_ext5_ef = true;
        out.push_back(std::move(tc));

        tc = Case{};
        tc.description = "MultiBundleMarksEveryBundleBeam";
        tc.beam_id = 1;
        tc.store_num_beams = 3;
        tc.num_prbc = 48;
        tc.prg_size = 24;
        tc.num_prgs = 2;
        tc.expected_result = StaticBfwResult::Ext11Populated;
        tc.expect_ext11 = true;
        tc.expect_beam_7fff = true;
        tc.expected_sent_status = {
                {1, BfwSentStatus::AlreadySent},
                {2, BfwSentStatus::AlreadySent},
                {3, BfwSentStatus::NotYetSent}};
        out.push_back(std::move(tc));

        tc = Case{};
        tc.description = "MultiBundleMissingBeamFails";
        tc.beam_id = 1;
        tc.store_num_beams = 1;
        tc.num_prbc = 48;
        tc.prg_size = 24;
        tc.num_prgs = 2;
        tc.expected_error = aerial::oran::OranErrc::BfwBeamIdOutOfRange;
        out.push_back(std::move(tc));

        tc = Case{};
        tc.description = "WidebandPrg273_TwoBundles";
        tc.beam_id = 1;
        tc.store_num_beams = 3;
        tc.num_prbc = 273;
        tc.prg_size = 273;
        tc.num_prgs = 1;
        tc.expected_result = StaticBfwResult::Ext11Populated;
        tc.expect_ext11 = true;
        tc.expect_beam_7fff = true;
        tc.expected_num_bundles = 2;
        tc.expected_num_bund_prb = 255;
        tc.expected_sent_status = {
                {1, BfwSentStatus::AlreadySent},
                {2, BfwSentStatus::AlreadySent},
                {3, BfwSentStatus::NotYetSent}};
        out.push_back(std::move(tc));

        return out;
    }();
    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.description);

        auto store = make_static_store(tc.store_num_beams, 4, 1, tc.send_once);
        if (tc.already_sent) {
            EXPECT_FALSE(store.mark_sent(0, tc.beam_id));
        }

        OranCPlaneSectionInfo section{};
        section.ext_mask = tc.initial_ext_mask;
        section.ext11_wire.static_bfw_prg_size = tc.prg_size;
        section.ext11_wire.static_bfw_num_prgs = tc.num_prgs;

        BeamMapping bm{};
        bm[0] = tc.beam_id;

        const auto result =
                populate_static_bfw_ext11(store, 0, 0x01, bm, section, tc.num_prbc, tc.prg_size);

        if (tc.expected_error.has_value()) {
            ASSERT_FALSE(result.has_value());
            EXPECT_EQ(result.error(), aerial::oran::make_error_code(*tc.expected_error));
            continue;
        }

        ASSERT_TRUE(result.has_value()) << result.error().message();
        EXPECT_EQ(*result, tc.expected_result);
        EXPECT_EQ(has_ext(section.ext_mask, SectionExtMask::Ext11), tc.expect_ext11);

        if (tc.expect_beam_7fff) {
            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access)
            EXPECT_EQ(section.sect_1.beamId.get(), 0x7FFF);
            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access)
            EXPECT_EQ(section.sect_1.ef.get(), 1U);
        }
        if (tc.expect_ext5_ef) {
            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access)
            EXPECT_EQ(section.ext5_hdr.ef.get(), 1U);
        }
        if (tc.expect_ext11) {
            const auto iq = store.get_weights(0, tc.beam_id);
            ASSERT_TRUE(iq.has_value());
            EXPECT_EQ(section.bfw_port_info[0].bfw_iq, iq->data());
            EXPECT_EQ(section.bfw_port_info[0].bfw_iq_size, iq->size());
            EXPECT_EQ(section.bfw_port_info[0].static_bfw_store, &store);
            EXPECT_EQ(section.bfw_port_info[0].static_bfw_cell_index, 0U);
            EXPECT_FALSE(section.bfw_port_info[0].disable_bfws);
            EXPECT_TRUE(section.ext11_wire.static_bfw);
            if (tc.expected_num_bundles.has_value()) {
                EXPECT_EQ(section.ext11_wire.num_bundles, *tc.expected_num_bundles);
            }
            if (tc.expected_num_bund_prb.has_value()) {
                EXPECT_EQ(section.ext11_wire.extract().num_bund_prb, *tc.expected_num_bund_prb);
            }
        }
        for (const auto &[beam_id, expected] : tc.expected_sent_status) {
            EXPECT_EQ(
                    store.get_sent_status(0, beam_id).value_or(BfwSentStatus::NotInDbt), expected);
        }
    }
}

TEST(PopulateStaticBfwExt11, MarkSentAfterAllPorts) {
    auto store = make_static_store(1, 4, 1, true);

    OranCPlaneSectionInfo section{};
    section.ext11_wire.static_bfw_prg_size = 24;
    BeamMapping bm{};
    bm[0] = 1;
    bm[1] = 1;

    const auto result = populate_static_bfw_ext11(store, 0, 0x03, bm, section, 24, 24);
    EXPECT_EQ(result, StaticBfwResult::Ext11Populated);

    EXPECT_FALSE(section.bfw_port_info[0].disable_bfws);
    EXPECT_FALSE(section.bfw_port_info[1].disable_bfws);

    OranCPlaneSectionInfo sect2{};
    sect2.ext11_wire.static_bfw_prg_size = 24;
    EXPECT_EQ(
            populate_static_bfw_ext11(store, 0, 0x03, bm, sect2, 24, 24),
            StaticBfwResult::AlreadySent);
}

TEST(PopulateStaticBfwExt11, MultiPortDifferentBeams) {
    auto store = make_static_store(2, 4, 1);

    OranCPlaneSectionInfo section{};
    section.ext11_wire.static_bfw_prg_size = 24;
    BeamMapping bm{};
    bm[0] = 1;
    bm[1] = 2;

    const auto result = populate_static_bfw_ext11(store, 0, 0x03, bm, section, 24, 24);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(*result, StaticBfwResult::Ext11Populated);

    EXPECT_EQ(section.bfw_port_info[0].bundle_beam_id, 1);
    EXPECT_EQ(section.bfw_port_info[0].bfw_iq, store.get_weights(0, 1)->data());

    EXPECT_EQ(section.bfw_port_info[1].bundle_beam_id, 2);
    EXPECT_EQ(section.bfw_port_info[1].bfw_iq, store.get_weights(0, 2)->data());
    EXPECT_NE(section.bfw_port_info[0].bfw_iq, section.bfw_port_info[1].bfw_iq);
}

TEST(PopulateStaticBfwExt11, MixedPredefinedAndDbtPorts) {
    auto store = make_static_store(1, 4, 1);

    OranCPlaneSectionInfo section{};
    section.ext11_wire.static_bfw_prg_size = 24;
    BeamMapping bm{};
    bm[0] = 1;
    bm[1] = 99;

    const auto result = populate_static_bfw_ext11(store, 0, 0x03, bm, section, 24, 24);
    EXPECT_EQ(result, StaticBfwResult::Ext11Populated);
    EXPECT_FALSE(section.bfw_port_info[0].disable_bfws);
    EXPECT_TRUE(section.bfw_port_info[1].disable_bfws);
}

// ============================================================================
// populate_dynamic_bfw_ext11 Tests
// ============================================================================

TEST(PopulateDynamicBfwExt11, FirstEncounter_AssignsBeamIdsAndBundles) {
    const std::array<std::uint8_t, 4> layers = {0, 1, 2, 3};
    auto source = make_test_source(0, 48, 12, 4, layers);

    aerial::oran::CPlaneSlotData slot_data{};
    slot_data.bfw.dyn_beam_id = 0;

    OranCPlaneSectionInfo section{};
    set_scalar_dynamic_source(section, 0);
    const auto payload = populate_dynamic_bfw_ext11(
            source,
            section,
            slot_data,
            DynamicBfwExt11Params{
                    .port_mask = 0x0F,
                    .num_prbc = 24,
                    .start_prbc = 0,
                    .dynamic_beam_id_start = 0,
                    .dynamic_beam_id_end = aerial::oran::DEFAULT_DYNAMIC_BEAM_ID_END});

    ASSERT_TRUE(payload.has_value()) << payload.error().message();
    EXPECT_TRUE(*payload);
    EXPECT_TRUE(has_ext(section.ext_mask, SectionExtMask::Ext11));
    EXPECT_EQ(
            section.sect_1.beamId.get(), 0x7FFF); // NOLINT(cppcoreguidelines-pro-type-union-access)
    EXPECT_EQ(section.sect_1.ef.get(), 1U);       // NOLINT(cppcoreguidelines-pro-type-union-access)
    EXPECT_EQ(slot_data.bfw.dyn_beam_id, 8U);
    EXPECT_EQ(section.ext11_wire.num_bundles, 2);

    for (std::uint8_t p = 0; p < 4; ++p) {
        SCOPED_TRACE(p);
        EXPECT_FALSE(section.bfw_port_info.at(p).disable_bfws);
        EXPECT_EQ(section.bfw_port_info.at(p).bundle_beam_id, p * 2);
    }
}

TEST(PopulateDynamicBfwExt11, BeamIdCounterAcrossSections) {
    struct Case final {
        std::string_view description;
        std::uint16_t source_num_prbs{};
        std::uint16_t prg_size{};
        std::uint8_t num_ports{1};
        std::uint64_t port_mask{0x01};
        std::uint16_t first_num_prbc{};
        std::uint16_t first_port0_beam{};
        std::uint16_t first_port1_beam{};
        std::uint16_t first_bundles{};
        std::uint16_t second_start_prbc{};
        std::uint16_t second_num_prbc{};
        std::uint16_t second_port0_beam{};
        std::uint16_t second_port1_beam{};
        std::uint16_t second_bundles{};
        std::uint16_t expected_dyn_beam_id{};
        std::array<std::uint16_t, 3> unmarked_after_first{};
        std::uint8_t n_unmarked_after_first{};
    };
    static constexpr std::array CASES = {
            Case{.description = "prg_aligned_two_ports",
                 .source_num_prbs = 48,
                 .prg_size = 12,
                 .num_ports = 2,
                 .port_mask = 0x03,
                 .first_num_prbc = 24,
                 .first_port1_beam = 2,
                 .first_bundles = 2,
                 .second_start_prbc = 24,
                 .second_num_prbc = 24,
                 .second_port0_beam = 4,
                 .second_port1_beam = 6,
                 .second_bundles = 2,
                 .expected_dyn_beam_id = 8,
                 .unmarked_after_first = {11, 23, 24},
                 .n_unmarked_after_first = 3},
            // Section-limit split of one wide PRG. Continuation takes the next
            // beam ID rather than reusing 0.
            Case{.description = "wide_prg_unaligned_continuation",
                 .source_num_prbs = 262,
                 .prg_size = 262,
                 .first_num_prbc = 255,
                 .first_bundles = 1,
                 .second_start_prbc = 255,
                 .second_num_prbc = 7,
                 .second_port0_beam = 1,
                 .second_bundles = 1,
                 .expected_dyn_beam_id = 2,
                 .unmarked_after_first = {254, 255, 261},
                 .n_unmarked_after_first = 3},
            // 63 PRGs of 4 PRBs in the head, 4 leftover in the tail. The
            // counter must advance past both so a later allocation cannot
            // reuse those IDs.
            Case{.description = "prg_aligned_split_advances_beam_id",
                 .source_num_prbs = 267,
                 .prg_size = 4,
                 .first_num_prbc = 252,
                 .first_bundles = 63,
                 .second_start_prbc = 252,
                 .second_num_prbc = 15,
                 .second_port0_beam = 63,
                 .second_bundles = 4,
                 .expected_dyn_beam_id = 67,
                 .unmarked_after_first = {251, 252},
                 .n_unmarked_after_first = 2},
    };

    const std::array<std::uint8_t, 4> layer_ids = {0, 1, 2, 3};
    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        auto source = make_test_source(
                0,
                tc.source_num_prbs,
                tc.prg_size,
                tc.num_ports,
                std::span<const std::uint8_t>{layer_ids.data(), tc.num_ports});

        aerial::oran::CPlaneSlotData slot_data{};
        slot_data.bfw.dyn_beam_id = 0;

        const auto params = [&](const std::uint16_t start_prbc, const std::uint16_t num_prbc) {
            return DynamicBfwExt11Params{
                    .port_mask = tc.port_mask,
                    .num_prbc = num_prbc,
                    .start_prbc = start_prbc,
                    .dynamic_beam_id_start = 0,
                    .dynamic_beam_id_end = aerial::oran::DEFAULT_DYNAMIC_BEAM_ID_END};
        };

        OranCPlaneSectionInfo first{};
        set_scalar_dynamic_source(first, 0);
        auto payload =
                populate_dynamic_bfw_ext11(source, first, slot_data, params(0, tc.first_num_prbc));
        ASSERT_TRUE(payload.has_value()) << payload.error().message();
        EXPECT_TRUE(*payload);
        EXPECT_FALSE(first.bfw_port_info.at(0).disable_bfws);
        EXPECT_EQ(first.bfw_port_info.at(0).bundle_beam_id, tc.first_port0_beam);
        EXPECT_EQ(first.ext11_wire.num_bundles, tc.first_bundles);
        EXPECT_EQ(slot_data.bfw.port_seen.at(0).at(0), 1U);
        if (tc.num_ports > 1) {
            EXPECT_EQ(first.bfw_port_info.at(1).bundle_beam_id, tc.first_port1_beam);
        }
        for (std::uint8_t i = 0; i < tc.n_unmarked_after_first; ++i) {
            // PRB index is a test-vector constant within MAX_PRBS_FR1_100MHZ bounds.
            // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-constant-array-index)
            EXPECT_EQ(slot_data.bfw.port_seen[0][tc.unmarked_after_first.at(i)], 0U);
        }

        OranCPlaneSectionInfo second{};
        set_scalar_dynamic_source(second, 0);
        payload = populate_dynamic_bfw_ext11(
                source, second, slot_data, params(tc.second_start_prbc, tc.second_num_prbc));
        ASSERT_TRUE(payload.has_value()) << payload.error().message();
        EXPECT_TRUE(*payload);
        EXPECT_FALSE(second.bfw_port_info[0].disable_bfws);
        EXPECT_EQ(second.bfw_port_info[0].bundle_beam_id, tc.second_port0_beam);
        EXPECT_EQ(second.ext11_wire.num_bundles, tc.second_bundles);
        EXPECT_EQ(slot_data.bfw.dyn_beam_id, tc.expected_dyn_beam_id);
        if (tc.num_ports > 1) {
            EXPECT_EQ(second.bfw_port_info[1].bundle_beam_id, tc.second_port1_beam);
        }

        OranCPlaneSectionInfo repeat_first{};
        set_scalar_dynamic_source(repeat_first, 0);
        payload = populate_dynamic_bfw_ext11(
                source, repeat_first, slot_data, params(0, tc.first_num_prbc));
        ASSERT_TRUE(payload.has_value()) << payload.error().message();
        EXPECT_FALSE(*payload);
        EXPECT_TRUE(repeat_first.bfw_port_info[0].disable_bfws);
        EXPECT_EQ(repeat_first.bfw_port_info[0].bundle_beam_id, tc.first_port0_beam);
        EXPECT_EQ(slot_data.bfw.dyn_beam_id, tc.expected_dyn_beam_id);
    }
}

TEST(PopulateDynamicBfwExt11, RepeatedPort_RecallsStoredBeamId) {
    const std::array<std::uint8_t, 2> layers = {0, 1};
    auto source = make_test_source(0, 24, 12, 2, layers);

    aerial::oran::CPlaneSlotData slot_data{};
    slot_data.bfw.dyn_beam_id = 0;

    OranCPlaneSectionInfo sect_a{};
    set_scalar_dynamic_source(sect_a, 0);
    auto payload = populate_dynamic_bfw_ext11(
            source,
            sect_a,
            slot_data,
            DynamicBfwExt11Params{
                    .port_mask = 0x03,
                    .num_prbc = 12,
                    .start_prbc = 0,
                    .dynamic_beam_id_start = 0,
                    .dynamic_beam_id_end = aerial::oran::DEFAULT_DYNAMIC_BEAM_ID_END});
    ASSERT_TRUE(payload.has_value()) << payload.error().message();
    EXPECT_TRUE(*payload);
    EXPECT_EQ(sect_a.bfw_port_info[0].bundle_beam_id, 0);
    EXPECT_EQ(sect_a.bfw_port_info[1].bundle_beam_id, 1);
    EXPECT_EQ(slot_data.bfw.dyn_beam_id, 2U);

    OranCPlaneSectionInfo sect_b{};
    set_scalar_dynamic_source(sect_b, 0);
    payload = populate_dynamic_bfw_ext11(
            source,
            sect_b,
            slot_data,
            DynamicBfwExt11Params{
                    .port_mask = 0x03,
                    .num_prbc = 12,
                    .start_prbc = 12,
                    .dynamic_beam_id_start = 0,
                    .dynamic_beam_id_end = aerial::oran::DEFAULT_DYNAMIC_BEAM_ID_END});
    ASSERT_TRUE(payload.has_value()) << payload.error().message();
    EXPECT_TRUE(*payload);
    EXPECT_EQ(sect_b.bfw_port_info[0].bundle_beam_id, 2);
    EXPECT_EQ(sect_b.bfw_port_info[1].bundle_beam_id, 3);
    EXPECT_EQ(slot_data.bfw.dyn_beam_id, 4U);

    const auto dyn_beam_id_after_unique_sections = slot_data.bfw.dyn_beam_id;
    const auto cached_port0_start0 = slot_data.bfw.port_beam_id[0][0];
    const auto cached_port1_start0 = slot_data.bfw.port_beam_id[1][0];

    OranCPlaneSectionInfo sect_c{};
    set_scalar_dynamic_source(sect_c, 0);
    payload = populate_dynamic_bfw_ext11(
            source,
            sect_c,
            slot_data,
            DynamicBfwExt11Params{
                    .port_mask = 0x03,
                    .num_prbc = 12,
                    .start_prbc = 0,
                    .dynamic_beam_id_start = 0,
                    .dynamic_beam_id_end = aerial::oran::DEFAULT_DYNAMIC_BEAM_ID_END});
    ASSERT_TRUE(payload.has_value()) << payload.error().message();
    EXPECT_FALSE(*payload);
    EXPECT_EQ(slot_data.bfw.dyn_beam_id, dyn_beam_id_after_unique_sections);
    EXPECT_TRUE(sect_c.bfw_port_info[0].disable_bfws);
    EXPECT_TRUE(sect_c.bfw_port_info[1].disable_bfws);
    EXPECT_EQ(sect_c.bfw_port_info[0].bundle_beam_id, cached_port0_start0);
    EXPECT_EQ(sect_c.bfw_port_info[1].bundle_beam_id, cached_port1_start0);
}

TEST(PopulateDynamicBfwExt11, ChainingMode_UsesKernelBeamIdLayout) {
    struct DynamicPopulateStep final {
        std::uint8_t source_index{};
        std::uint16_t start_prbc{};
        std::uint16_t num_prbc{};
        std::uint16_t slot_beam_base{};
        std::uint16_t expected_port0_base{};
        std::uint16_t expected_port1_base{};
        bool expected_disable{};
        bool seed_stale_cached_beams{};
        std::uint16_t stale_port0_base{};
        std::uint16_t stale_port1_base{};
        std::uint16_t expected_unseen_prb{0xFFFF};
    };
    struct ChainedLayoutSource final {
        std::uint16_t start_prb{};
        std::uint16_t num_prbs{};
        std::uint16_t prg_size{};
    };
    struct ChainedLayoutCase final {
        std::string_view description;
        std::vector<ChainedLayoutSource> sources;
        std::vector<DynamicPopulateStep> steps;
    };

    const std::vector<ChainedLayoutCase> cases = {
            ChainedLayoutCase{
                    .description = "source_starts_at_zero",
                    .sources = {{.start_prb = 0, .num_prbs = 136, .prg_size = 2}},
                    .steps =
                            {
                                    {.start_prbc = 0,
                                     .num_prbc = 136,
                                     .slot_beam_base = 18720,
                                     .expected_port0_base = 18720,
                                     .expected_port1_base = 18857,
                                     .expected_disable = false},
                                    {.start_prbc = 0,
                                     .num_prbc = 136,
                                     .slot_beam_base = 18720,
                                     .expected_port0_base = 18720,
                                     .expected_port1_base = 18857,
                                     .expected_disable = true},
                                    {.start_prbc = 0,
                                     .num_prbc = 136,
                                     .slot_beam_base = 23104,
                                     .expected_port0_base = 16528,
                                     .expected_port1_base = 16665,
                                     .expected_disable = true,
                                     .seed_stale_cached_beams = true,
                                     .stale_port0_base = 16528,
                                     .stale_port1_base = 16665},
                            }},
            ChainedLayoutCase{
                    .description = "source_starts_at_nonzero_prb",
                    .sources = {{.start_prb = 20, .num_prbs = 253, .prg_size = 2}},
                    .steps =
                            {
                                    {.start_prbc = 20,
                                     .num_prbc = 253,
                                     .slot_beam_base = 27488,
                                     .expected_port0_base = 27498,
                                     .expected_port1_base = 27635,
                                     .expected_disable = false},
                                    {.start_prbc = 20,
                                     .num_prbc = 253,
                                     .slot_beam_base = 27488,
                                     .expected_port0_base = 27498,
                                     .expected_port1_base = 27635,
                                     .expected_disable = true},
                            }},
            ChainedLayoutCase{
                    .description = "wide_prg_packet_geometry",
                    .sources = {{.start_prb = 118, .num_prbs = 155, .prg_size = 155}},
                    .steps =
                            {
                                    {.start_prbc = 118,
                                     .num_prbc = 155,
                                     .slot_beam_base = 16528,
                                     .expected_port0_base = 16587,
                                     .expected_port1_base = 16724,
                                     .expected_disable = false,
                                     .expected_unseen_prb = 255},
                                    {.start_prbc = 118,
                                     .num_prbc = 155,
                                     .slot_beam_base = 16528,
                                     .expected_port0_base = 16587,
                                     .expected_port1_base = 16724,
                                     .expected_disable = true},
                            }},
            ChainedLayoutCase{
                    .description = "slot_0_wide_prg_packet_geometry",
                    .sources = {{.start_prb = 145, .num_prbs = 128, .prg_size = 128}},
                    .steps =
                            {
                                    {.start_prbc = 145,
                                     .num_prbc = 128,
                                     .slot_beam_base = 16528,
                                     .expected_port0_base = 16600,
                                     .expected_port1_base = 16737,
                                     .expected_disable = false},
                                    {.start_prbc = 145,
                                     .num_prbc = 128,
                                     .slot_beam_base = 16528,
                                     .expected_port0_base = 16600,
                                     .expected_port1_base = 16737,
                                     .expected_disable = true},
                            }},
            // PRG-aligned split: continuation starts on a PRG boundary, not at
            // the 8-bit section cap.
            ChainedLayoutCase{
                    .description = "full_band_min_prg_split_continuation",
                    .sources = {{.start_prb = 0, .num_prbs = 270, .prg_size = 2}},
                    .steps =
                            {
                                    {.start_prbc = 0,
                                     .num_prbc = 254,
                                     .slot_beam_base = 16528,
                                     .expected_port0_base = 16528,
                                     .expected_port1_base = 16665,
                                     .expected_disable = false},
                                    {.start_prbc = 254,
                                     .num_prbc = 16,
                                     .slot_beam_base = 16528,
                                     .expected_port0_base = 16655,
                                     .expected_port1_base = 16792,
                                     .expected_disable = false},
                                    {.start_prbc = 254,
                                     .num_prbc = 16,
                                     .slot_beam_base = 16528,
                                     .expected_port0_base = 16655,
                                     .expected_port1_base = 16792,
                                     .expected_disable = true},
                            }},
            // Wide-PRG split at the 8-bit section cap: both fragments send
            // weights on first use and name the same chained beam.
            ChainedLayoutCase{
                    .description = "wide_prg_section_limit_split",
                    .sources = {{.start_prb = 0, .num_prbs = 262, .prg_size = 262}},
                    .steps =
                            {
                                    {.start_prbc = 0,
                                     .num_prbc = 255,
                                     .slot_beam_base = 16528,
                                     .expected_port0_base = 16528,
                                     .expected_port1_base = 16665,
                                     .expected_disable = false,
                                     .expected_unseen_prb = 255},
                                    {.start_prbc = 255,
                                     .num_prbc = 7,
                                     .slot_beam_base = 16528,
                                     .expected_port0_base = 16528,
                                     .expected_port1_base = 16665,
                                     .expected_disable = false},
                                    {.start_prbc = 0,
                                     .num_prbc = 255,
                                     .slot_beam_base = 16528,
                                     .expected_port0_base = 16528,
                                     .expected_port1_base = 16665,
                                     .expected_disable = true},
                                    {.start_prbc = 255,
                                     .num_prbc = 7,
                                     .slot_beam_base = 16528,
                                     .expected_port0_base = 16528,
                                     .expected_port1_base = 16665,
                                     .expected_disable = true},
                            }},
            // A mid-band wide PRG must not mark PRBs outside its allocation, or
            // a later overlapping section reuses its beam.
            ChainedLayoutCase{
                    .description = "wide_prg_does_not_claim_overlapping_tail",
                    .sources =
                            {{.start_prb = 118, .num_prbs = 155, .prg_size = 155},
                             {.start_prb = 0, .num_prbs = 270, .prg_size = 270}},
                    .steps =
                            {
                                    {.source_index = 0,
                                     .start_prbc = 118,
                                     .num_prbc = 155,
                                     .slot_beam_base = 16528,
                                     .expected_port0_base = 16587,
                                     .expected_port1_base = 16724,
                                     .expected_disable = false,
                                     .expected_unseen_prb = 255},
                                    {.source_index = 1,
                                     .start_prbc = 0,
                                     .num_prbc = 255,
                                     .slot_beam_base = 16528,
                                     .expected_port0_base = 16528,
                                     .expected_port1_base = 16665,
                                     .expected_disable = false,
                                     .expected_unseen_prb = 255},
                                    {.source_index = 1,
                                     .start_prbc = 255,
                                     .num_prbc = 15,
                                     .slot_beam_base = 16528,
                                     .expected_port0_base = 16528,
                                     .expected_port1_base = 16665,
                                     .expected_disable = false},
                            }},
    };

    const std::array<std::uint8_t, 4> layers = {0, 1, 2, 3};
    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.description);
        std::vector<DynamicBfwSource> sources;
        sources.reserve(tc.sources.size());
        for (const auto &src : tc.sources) {
            sources.push_back(
                    make_test_source(src.start_prb, src.num_prbs, src.prg_size, 4, layers));
        }

        aerial::oran::CPlaneSlotData slot_data{};
        slot_data.bfw.chaining_enabled = true;

        for (const auto &step : tc.steps) {
            SCOPED_TRACE(step.slot_beam_base);
            const auto &src_desc = tc.sources.at(step.source_index);
            slot_data.bfw.dyn_beam_id = step.slot_beam_base;
            slot_data.bfw.slot_dynamic_beam_id_start = step.slot_beam_base;
            if (step.seed_stale_cached_beams) {
                slot_data.bfw.port_beam_id.at(0).at(step.start_prbc) = step.stale_port0_base;
                slot_data.bfw.port_beam_id.at(1).at(step.start_prbc) = step.stale_port1_base;
            }

            OranCPlaneSectionInfo section{};
            set_scalar_dynamic_source(section, step.source_index);
            const auto payload = populate_dynamic_bfw_ext11(
                    sources.at(step.source_index),
                    section,
                    slot_data,
                    DynamicBfwExt11Params{
                            .port_mask = 0x0F,
                            .num_prbc = step.num_prbc,
                            .start_prbc = step.start_prbc,
                            .dynamic_beam_id_start = 16528,
                            .dynamic_beam_id_end = 32767});

            ASSERT_TRUE(payload.has_value()) << payload.error().message();
            EXPECT_EQ(*payload, !step.expected_disable);
            EXPECT_EQ(slot_data.bfw.dyn_beam_id, step.slot_beam_base);
            EXPECT_EQ(section.bfw_port_info.at(0).disable_bfws, step.expected_disable);
            EXPECT_EQ(section.bfw_port_info.at(0).bundle_beam_id, step.expected_port0_base);
            EXPECT_EQ(section.bfw_port_info.at(1).disable_bfws, step.expected_disable);
            EXPECT_EQ(section.bfw_port_info.at(1).bundle_beam_id, step.expected_port1_base);
            EXPECT_EQ(
                    slot_data.bfw.port_beam_id.at(0).at(step.start_prbc), step.expected_port0_base);
            const auto source_end =
                    static_cast<std::uint32_t>(src_desc.start_prb) + src_desc.num_prbs;
            const auto next_prg_prb =
                    static_cast<std::uint32_t>(step.start_prbc) + src_desc.prg_size;
            if (!step.expected_disable && next_prg_prb < source_end &&
                next_prg_prb < slot_data.bfw.port_beam_id[0].size()) {
                EXPECT_EQ(
                        slot_data.bfw.port_beam_id.at(0).at(next_prg_prb),
                        static_cast<std::uint16_t>(step.expected_port0_base + 1));
            }
            if (step.expected_unseen_prb != 0xFFFF) {
                EXPECT_EQ(slot_data.bfw.port_seen.at(0).at(step.expected_unseen_prb), 0U);
            }
        }
    }
}

TEST(PopulateDynamicBfwExt11, OverlappingPrbRange_DetectsSeenPrg) {
    const std::array<std::uint8_t, 1> layers = {0};
    auto source = make_test_source(0, 48, 12, 4, layers);

    aerial::oran::CPlaneSlotData slot_data{};
    slot_data.bfw.dyn_beam_id = 0;

    OranCPlaneSectionInfo pdsch_sect{};
    set_scalar_dynamic_source(pdsch_sect, 0);
    auto payload = populate_dynamic_bfw_ext11(
            source,
            pdsch_sect,
            slot_data,
            DynamicBfwExt11Params{
                    .port_mask = 0x01,
                    .num_prbc = 48,
                    .start_prbc = 0,
                    .dynamic_beam_id_start = 0,
                    .dynamic_beam_id_end = aerial::oran::DEFAULT_DYNAMIC_BEAM_ID_END});
    ASSERT_TRUE(payload.has_value()) << payload.error().message();
    EXPECT_TRUE(*payload);
    EXPECT_FALSE(pdsch_sect.bfw_port_info[0].disable_bfws);
    EXPECT_EQ(pdsch_sect.bfw_port_info[0].bundle_beam_id, 0);

    OranCPlaneSectionInfo csirs_sect{};
    set_scalar_dynamic_source(csirs_sect, 0);
    payload = populate_dynamic_bfw_ext11(
            source,
            csirs_sect,
            slot_data,
            DynamicBfwExt11Params{
                    .port_mask = 0x01,
                    .num_prbc = 12,
                    .start_prbc = 12,
                    .dynamic_beam_id_start = 0,
                    .dynamic_beam_id_end = aerial::oran::DEFAULT_DYNAMIC_BEAM_ID_END});
    ASSERT_TRUE(payload.has_value()) << payload.error().message();
    EXPECT_FALSE(*payload);
    EXPECT_TRUE(csirs_sect.bfw_port_info[0].disable_bfws);
    EXPECT_EQ(csirs_sect.bfw_port_info[0].bundle_beam_id, 1);
}

TEST(PopulateDynamicBfwExt11, ShuffledLayers_NonContiguousMask) {
    const std::array<std::uint8_t, 3> layers = {2, 0, 1};
    auto source = make_test_source(0, 24, 12, 3, layers);

    aerial::oran::CPlaneSlotData slot_data{};
    slot_data.bfw.dyn_beam_id = 0;

    OranCPlaneSectionInfo sect1{};
    set_scalar_dynamic_source(sect1, 0);
    auto payload = populate_dynamic_bfw_ext11(
            source,
            sect1,
            slot_data,
            DynamicBfwExt11Params{
                    .port_mask = 0x05,
                    .num_prbc = 12,
                    .start_prbc = 0,
                    .dynamic_beam_id_start = 0,
                    .dynamic_beam_id_end = aerial::oran::DEFAULT_DYNAMIC_BEAM_ID_END});
    ASSERT_TRUE(payload.has_value()) << payload.error().message();
    EXPECT_TRUE(*payload);

    // layers = {2, 0, 1}: layer0->port2, layer1->port0, layer2->port1
    // layer_for_port(0) finds port 0 at index 1 -> layer 1
    EXPECT_FALSE(sect1.bfw_port_info[0].disable_bfws);
    EXPECT_EQ(sect1.bfw_port_info[0].bundle_beam_id, 0);
    EXPECT_EQ(sect1.bfw_port_info[0].layer_index, 1);

    // layer_for_port(2) finds port 2 at index 0 -> layer 0
    EXPECT_FALSE(sect1.bfw_port_info[2].disable_bfws);
    EXPECT_EQ(sect1.bfw_port_info[2].bundle_beam_id, 1);
    EXPECT_EQ(sect1.bfw_port_info[2].layer_index, 0);

    EXPECT_EQ(sect1.bfw_port_info[1].bundle_beam_id, 0);
    EXPECT_EQ(slot_data.bfw.dyn_beam_id, 2U);

    OranCPlaneSectionInfo sect2{};
    set_scalar_dynamic_source(sect2, 0);
    payload = populate_dynamic_bfw_ext11(
            source,
            sect2,
            slot_data,
            DynamicBfwExt11Params{
                    .port_mask = 0x05,
                    .num_prbc = 12,
                    .start_prbc = 0,
                    .dynamic_beam_id_start = 0,
                    .dynamic_beam_id_end = aerial::oran::DEFAULT_DYNAMIC_BEAM_ID_END});
    ASSERT_TRUE(payload.has_value()) << payload.error().message();
    EXPECT_FALSE(*payload);

    EXPECT_TRUE(sect2.bfw_port_info[0].disable_bfws);
    EXPECT_EQ(sect2.bfw_port_info[0].bundle_beam_id, 0);

    EXPECT_TRUE(sect2.bfw_port_info[2].disable_bfws);
    EXPECT_EQ(sect2.bfw_port_info[2].bundle_beam_id, 1);
}

TEST(PopulateDynamicBfwExt11, ErrorCasesTableDriven) {
    struct Case final {
        std::string_view description;
        std::uint16_t prg_size{};
        bool populate_port_seen{};
        std::uint16_t initial_dyn_beam_id{};
        std::uint16_t dynamic_beam_id_start{};
        std::uint16_t dynamic_beam_id_end{};
        std::uint8_t slot_ports{1};
        std::uint64_t port_mask{0x01};
        std::uint8_t group_num_layers{1};
        bool chaining_enabled{};
        std::uint16_t section_start_prbc{};
        std::uint16_t section_num_prbc{24};
        std::uint16_t source_num_prbs{24};
        bool expect_error{};
    };
    // num_prbc=24 / prg_size=12 => 2 bundles; last = first + 1.
    static constexpr std::array CASES = {
            Case{.description = "ZeroPrgSize",
                 .prg_size = 0,
                 .populate_port_seen = true,
                 .dynamic_beam_id_start = 16528,
                 .dynamic_beam_id_end = 32767,
                 .expect_error = true},
            Case{.description = "PortSeenOutOfBounds",
                 .prg_size = 12,
                 .dynamic_beam_id_start = 16528,
                 .dynamic_beam_id_end = 32767,
                 .section_start_prbc = aerial::oran::MAX_PRBS_FR1_100MHZ,
                 .expect_error = true},
            Case{.description = "MissingLayerForActivePort",
                 .prg_size = 12,
                 .populate_port_seen = true,
                 .dynamic_beam_id_start = 16528,
                 .dynamic_beam_id_end = 32767,
                 .slot_ports = 2,
                 .port_mask = 0x03,
                 .expect_error = true},
            Case{.description = "GroupLayerOutOfRange",
                 .prg_size = 12,
                 .populate_port_seen = true,
                 .dynamic_beam_id_start = 16528,
                 .dynamic_beam_id_end = 32767,
                 .group_num_layers = 0,
                 .expect_error = true},
            Case{.description = "ChainedStartPrbNotPrgAligned",
                 .prg_size = 12,
                 .populate_port_seen = true,
                 .dynamic_beam_id_start = 16528,
                 .dynamic_beam_id_end = 32767,
                 .chaining_enabled = true,
                 .section_start_prbc = 6,
                 .expect_error = true},
            Case{.description = "ChainedSectionExceedsSourcePrgs",
                 .prg_size = 12,
                 .populate_port_seen = true,
                 .dynamic_beam_id_start = 16528,
                 .dynamic_beam_id_end = 32767,
                 .chaining_enabled = true,
                 .section_start_prbc = 12,
                 .section_num_prbc = 48,
                 .source_num_prbs = 24,
                 .expect_error = true},

            Case{.description = "AtConfiguredStart_Valid",
                 .prg_size = 12,
                 .populate_port_seen = true,
                 .initial_dyn_beam_id = 16528,
                 .dynamic_beam_id_start = 16528,
                 .dynamic_beam_id_end = 32767},
            Case{.description = "BelowConfiguredStart_Invalid",
                 .prg_size = 12,
                 .populate_port_seen = true,
                 .initial_dyn_beam_id = 16527,
                 .dynamic_beam_id_start = 16528,
                 .dynamic_beam_id_end = 32767,
                 .expect_error = true},

            Case{.description = "ExactFitAtConfiguredEnd",
                 .prg_size = 12,
                 .populate_port_seen = true,
                 .initial_dyn_beam_id = 32766,
                 .dynamic_beam_id_start = 16528,
                 .dynamic_beam_id_end = 32767},
            Case{.description = "OnePastConfiguredEnd",
                 .prg_size = 12,
                 .populate_port_seen = true,
                 .initial_dyn_beam_id = 32767,
                 .dynamic_beam_id_start = 16528,
                 .dynamic_beam_id_end = 32767,
                 .expect_error = true},

            Case{.description = "CustomRange_ExactFit",
                 .prg_size = 12,
                 .populate_port_seen = true,
                 .initial_dyn_beam_id = 19999,
                 .dynamic_beam_id_start = 19999,
                 .dynamic_beam_id_end = 20000},
            Case{.description = "CustomRange_BelowStart",
                 .prg_size = 12,
                 .populate_port_seen = true,
                 .initial_dyn_beam_id = 19998,
                 .dynamic_beam_id_start = 19999,
                 .dynamic_beam_id_end = 20000,
                 .expect_error = true},
            Case{.description = "CustomRange_OnePastEnd",
                 .prg_size = 12,
                 .populate_port_seen = true,
                 .initial_dyn_beam_id = 20000,
                 .dynamic_beam_id_start = 19999,
                 .dynamic_beam_id_end = 20000,
                 .expect_error = true},
    };
    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        const std::array<std::uint8_t, 1> layers = {0};
        DynamicBfwSource source{};
        source.start_prb = 0;
        source.num_prbs = tc.source_num_prbs;
        source.prg_size = tc.prg_size;
        source.num_prgs = (tc.prg_size > 0)
                                  ? static_cast<std::uint16_t>(
                                            (tc.source_num_prbs + tc.prg_size - 1) / tc.prg_size)
                                  : std::uint16_t{0};
        source.bfw_iq_size = 9;
        source.bfw_iq_bitwidth = 9;
        source.num_antenna_ports = 1;
        source.group_num_layers = tc.group_num_layers;
        source.layer_order = LayerOrder(layers);

        aerial::oran::CPlaneSlotData slot_data{};
        slot_data.bfw.dyn_beam_id = tc.initial_dyn_beam_id;
        slot_data.bfw.slot_dynamic_beam_id_start = tc.initial_dyn_beam_id;
        slot_data.bfw.chaining_enabled = tc.chaining_enabled;

        OranCPlaneSectionInfo section{};
        set_scalar_dynamic_source(section, 0);
        const auto payload = populate_dynamic_bfw_ext11(
                source,
                section,
                slot_data,
                DynamicBfwExt11Params{
                        .port_mask = tc.port_mask,
                        .num_prbc = tc.section_num_prbc,
                        .start_prbc = tc.populate_port_seen ? tc.section_start_prbc
                                                            : aerial::oran::MAX_PRBS_FR1_100MHZ,
                        .dynamic_beam_id_start = tc.dynamic_beam_id_start,
                        .dynamic_beam_id_end = tc.dynamic_beam_id_end});
        EXPECT_EQ(!payload.has_value(), tc.expect_error);
    }
}

TEST(PopulateDynamicBfwExt11, Ext5Chaining_SetsEfBit) {
    const std::array<std::uint8_t, 1> layers = {0};
    auto source = make_test_source(0, 24, 24, 1, layers);

    aerial::oran::CPlaneSlotData slot_data{};
    slot_data.bfw.dyn_beam_id = 0;

    OranCPlaneSectionInfo section{};
    section.ext_mask = SectionExtMask::Ext5;
    section.ext5_hdr.ef = 0; // NOLINT(cppcoreguidelines-pro-type-union-access)
    set_scalar_dynamic_source(section, 0);

    const auto payload = populate_dynamic_bfw_ext11(
            source,
            section,
            slot_data,
            DynamicBfwExt11Params{
                    .port_mask = 0x01,
                    .num_prbc = 24,
                    .start_prbc = 0,
                    .dynamic_beam_id_start = 0,
                    .dynamic_beam_id_end = aerial::oran::DEFAULT_DYNAMIC_BEAM_ID_END});
    ASSERT_TRUE(payload.has_value()) << payload.error().message();
    EXPECT_TRUE(*payload);
    EXPECT_EQ(section.ext5_hdr.ef.get(), 1U); // NOLINT(cppcoreguidelines-pro-type-union-access)
}

// ============================================================================
// apply_bfw_ext11_to_sections Tests
// ============================================================================

TEST(ApplyBfwExt11, NoBfwConfigured_IsNoOp) {
    const OranCPlaneConfig config{};
    aerial::oran::CPlaneSlotData slot_data{};

    const auto ec = apply_bfw_ext11_to_sections(config, slot_data);
    EXPECT_FALSE(ec);
}

TEST(ApplyBfwExt11, StaticOnly_PopulatesSections) {
    const BfwConfig bfw_config{
            .static_beam_id_start = 1, .static_beam_id_end = 100, .dynamic_beam_id_start = 0};
    auto store = std::make_unique<BfwStore>();
    store->register_cells(1, bfw_config);
    ASSERT_FALSE(store->store_dbt_config(0, make_test_dbt_config(1, 4, 1)));

    OranCPlaneConfig config{};
    config.bfw = BfwRuntimeConfig{.config = bfw_config, .store = store.get(), .cell_index = 0};

    aerial::oran::CPlaneSlotData slot_data{};
    auto &msg_info = slot_data.msg_infos.emplace_back();
    msg_info.port_mask = 0x01;
    msg_info.num_sections = 1;
    msg_info.section_pool_offset = 0;

    auto &section = slot_data.sections.emplace_back();
    section.beam_mapping[0] = 1;
    section.sect_1.numPrbc = 24; // NOLINT(cppcoreguidelines-pro-type-union-access)
    section.ext11_wire.static_bfw_prg_size = 24;
    section.ext11_wire.static_bfw_num_prgs = 1;

    const auto ec = apply_bfw_ext11_to_sections(config, slot_data);
    EXPECT_FALSE(ec);
    EXPECT_TRUE(has_ext(msg_info.section_ext_mask, SectionExtMask::Ext11));
    EXPECT_EQ(
            section.sect_1.beamId.get(), 0x7FFF); // NOLINT(cppcoreguidelines-pro-type-union-access)
}

TEST(ApplyBfwExt11, DynamicSource_TakesPriorityOverStatic) {
    const BfwConfig bfw_config{
            .static_beam_id_start = 1, .static_beam_id_end = 100, .dynamic_beam_id_start = 0};
    auto store = std::make_unique<BfwStore>();
    store->register_cells(1, bfw_config);
    ASSERT_FALSE(store->store_dbt_config(0, make_test_dbt_config(1, 4, 1)));

    const std::array<std::uint8_t, 1> layers = {0};
    auto dyn_source = make_test_source(0, 24, 24, 1, layers);

    OranCPlaneConfig config{};
    config.bfw = BfwRuntimeConfig{.config = bfw_config, .store = store.get(), .cell_index = 0};

    aerial::oran::CPlaneSlotData slot_data{};
    std::array<DynamicBfwSource, 1> dyn_sources = {dyn_source};
    slot_data.bfw.dynamic_source_descriptors.push_back(dyn_sources.front());
    slot_data.bfw.dyn_beam_id = 0;

    auto &msg_info = slot_data.msg_infos.emplace_back();
    msg_info.port_mask = 0x01;
    msg_info.num_sections = 1;
    msg_info.section_pool_offset = 0;

    auto &section = slot_data.sections.emplace_back();
    section.beam_mapping[0] = 1;
    set_scalar_dynamic_source(section, 0);
    section.ext11_wire.static_bfw_prg_size = 24;
    section.ext11_wire.static_bfw_num_prgs = 1;
    section.sect_1.numPrbc = 24;  // NOLINT(cppcoreguidelines-pro-type-union-access)
    section.sect_1.startPrbc = 0; // NOLINT(cppcoreguidelines-pro-type-union-access)

    const auto ec = apply_bfw_ext11_to_sections(config, slot_data);
    EXPECT_FALSE(ec);
    EXPECT_TRUE(has_ext(msg_info.section_ext_mask, SectionExtMask::Ext11));
    // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
    EXPECT_EQ(section.sect_1.beamId.get(), 0x7FFF);
    EXPECT_EQ(section.sect_1.ef.get(), 1U);
    // NOLINTEND(cppcoreguidelines-pro-type-union-access)

    // Verify dynamic BFW populated ext11_wire and per-port info even though
    // beam 1 is present in the static DBT.
    EXPECT_FALSE(section.ext11_wire.static_bfw);
    ASSERT_TRUE(section.ext11_wire.bfw_source_index.has_value());
    EXPECT_EQ(section.ext11_wire.bfw_source_index.value_or(0xFFFF), 0U);
    EXPECT_FALSE(section.bfw_port_info[0].disable_bfws);
    EXPECT_EQ(section.bfw_port_info[0].layer_index, 0U);
}

TEST(ApplyBfwExt11, DynamicSizingTableDriven) {
    struct Case final {
        std::string_view description;
        std::uint16_t start_prbc{};
        std::uint16_t raw_num_prbc{};
        std::uint16_t source_start_prb{};
        std::uint16_t source_num_prbs{};
        std::uint16_t prg_size{};
        std::uint16_t expected_num_bundles{};
        std::uint16_t expected_dyn_beam_id{};
    };
    static constexpr std::array CASES = {
            Case{.description = "full_band_zero_numPrbc",
                 .start_prbc = 0,
                 .raw_num_prbc = 0,
                 .source_start_prb = 0,
                 .source_num_prbs = aerial::oran::MAX_PRBS_FR1_100MHZ,
                 .prg_size = 2,
                 // ceil(273 PRBs / 2 PRBs-per-PRG)
                 .expected_num_bundles = 137,
                 .expected_dyn_beam_id = 137},
            Case{.description = "full_band_from_nonzero_start",
                 .start_prbc = 24,
                 .raw_num_prbc = 0,
                 .source_start_prb = 24,
                 .source_num_prbs = aerial::oran::MAX_PRBS_FR1_100MHZ - 24,
                 .prg_size = 3,
                 // ceil((273 - 24) PRBs / 3 PRBs-per-PRG)
                 .expected_num_bundles = 83,
                 .expected_dyn_beam_id = 83},
            Case{.description = "explicit_partial_numPrbc",
                 .start_prbc = 12,
                 .raw_num_prbc = 24,
                 .source_start_prb = 12,
                 .source_num_prbs = 24,
                 .prg_size = 12,
                 // ceil(24 PRBs / 12 PRBs-per-PRG)
                 .expected_num_bundles = 2,
                 .expected_dyn_beam_id = 2},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        const BfwConfig bfw_config{.dynamic_beam_id_start = 0};
        const std::array<std::uint8_t, 1> layers = {0};
        auto dyn_source =
                make_test_source(tc.source_start_prb, tc.source_num_prbs, tc.prg_size, 1, layers);

        OranCPlaneConfig config{};
        config.bfw = BfwRuntimeConfig{.config = bfw_config};

        aerial::oran::CPlaneSlotData slot_data{};
        std::array<DynamicBfwSource, 1> dyn_sources = {dyn_source};
        slot_data.bfw.dynamic_source_descriptors.push_back(dyn_sources.front());
        slot_data.bfw.dyn_beam_id = 0;

        auto &msg_info = slot_data.msg_infos.emplace_back();
        msg_info.port_mask = 0x01;
        msg_info.num_sections = 1;
        msg_info.section_pool_offset = 0;

        auto &section = slot_data.sections.emplace_back();
        set_scalar_dynamic_source(section, 0);
        // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
        section.sect_1.startPrbc = tc.start_prbc;
        section.sect_1.numPrbc = tc.raw_num_prbc;
        // NOLINTEND(cppcoreguidelines-pro-type-union-access)

        const auto ec = apply_bfw_ext11_to_sections(config, slot_data);
        ASSERT_FALSE(ec) << ec.message();

        EXPECT_EQ(section.dynamic_bfw_source_mode, DynamicBfwSourceMode::Scalar);
        EXPECT_TRUE(has_ext(msg_info.section_ext_mask, SectionExtMask::Ext11));
        EXPECT_TRUE(msg_info.carries_bfw_payload);
        EXPECT_EQ(section.ext11_wire.num_bundles, tc.expected_num_bundles);
        EXPECT_FALSE(section.bfw_port_info.at(0).disable_bfws);
        EXPECT_EQ(section.bfw_port_info.at(0).bundle_beam_id, 0U);
        EXPECT_EQ(slot_data.bfw.dyn_beam_id, tc.expected_dyn_beam_id);
        EXPECT_EQ(slot_data.bfw.port_seen.at(0).at(tc.start_prbc), 1U);
        const auto last_bundle_start = static_cast<std::uint16_t>(
                tc.start_prbc + (tc.expected_num_bundles - 1U) * tc.prg_size);
        EXPECT_EQ(slot_data.bfw.port_seen.at(0).at(last_bundle_start), 1U);
    }
}

TEST(ApplyBfwExt11, PerPortDynamicSourcesTableDriven) {
    struct Case final {
        std::string_view description;
        std::uint16_t port1_source_index{1};
        std::uint16_t section_start_prbc{};
        std::uint16_t source0_start_prb{};
        std::uint16_t source0_num_prbs{24};
        std::uint16_t source1_start_prb{};
        std::uint16_t source1_num_prbs{24};
        std::uint16_t source1_prg_size{12};
        std::uint16_t source1_bfw_iq_size{9};
        std::optional<aerial::oran::OranErrc> expected_error;
    };
    static constexpr std::array CASES = {
            Case{.description = "PerPortCompatibleSources", .expected_error = std::nullopt},
            Case{.description = "PerPortIncompatiblePrgSizeFails",
                 .source1_prg_size = 24,
                 .expected_error = aerial::oran::OranErrc::InvalidParameter},
            Case{.description = "PerPortIncompatibleIqSizeFails",
                 .source1_bfw_iq_size = 18,
                 .expected_error = aerial::oran::OranErrc::InvalidParameter},
            Case{.description = "PerPortSourceIndexOutOfRangeFails",
                 .port1_source_index = 2,
                 .expected_error = aerial::oran::OranErrc::InvalidParameter},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        const BfwConfig bfw_config{.dynamic_beam_id_start = 0};
        OranCPlaneConfig config{};
        config.bfw = BfwRuntimeConfig{.config = bfw_config};

        const std::array<std::uint8_t, 2> layers = {0, 1};
        auto source0 = make_test_source(tc.source0_start_prb, tc.source0_num_prbs, 12, 2, layers);
        source0.group_num_layers = 4;

        auto source1 = make_test_source(
                tc.source1_start_prb, tc.source1_num_prbs, tc.source1_prg_size, 2, layers);
        source1.group_num_layers = 4;
        source1.layer_base = 2;
        source1.bfw_iq_size = tc.source1_bfw_iq_size;

        aerial::oran::CPlaneSlotData slot_data{};
        slot_data.bfw.dynamic_source_descriptors = {source0, source1};
        slot_data.bfw.dyn_beam_id = 0;

        auto &msg_info = slot_data.msg_infos.emplace_back();
        msg_info.port_mask = 0x03;
        msg_info.num_sections = 1;
        msg_info.section_pool_offset = 0;

        auto &section = slot_data.sections.emplace_back();
        section.dynamic_bfw_source_mode = DynamicBfwSourceMode::PerPort;
        section.ext11_wire.bfw_source_index = 0;
        section.beam_mapping[0] = 0;
        section.beam_mapping[1] = tc.port1_source_index;
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access)
        section.sect_1.startPrbc = tc.section_start_prbc;
        section.sect_1.numPrbc = 24; // NOLINT(cppcoreguidelines-pro-type-union-access)

        const auto ec = apply_bfw_ext11_to_sections(config, slot_data);
        if (tc.expected_error.has_value()) {
            ASSERT_TRUE(ec);
            EXPECT_EQ(ec, aerial::oran::make_error_code(*tc.expected_error));
            continue;
        }

        ASSERT_FALSE(ec) << ec.message();
        EXPECT_TRUE(has_ext(msg_info.section_ext_mask, SectionExtMask::Ext11));
        EXPECT_EQ(section.dynamic_bfw_source_mode, DynamicBfwSourceMode::PerPort);
        EXPECT_FALSE(section.ext11_wire.static_bfw);
        EXPECT_EQ(section.ext11_wire.num_bundles, 2U);
        EXPECT_EQ(section.ext11_wire.bfw_iq_size, source0.bfw_iq_size);
        EXPECT_FALSE(section.bfw_port_info[0].disable_bfws);
        EXPECT_FALSE(section.bfw_port_info[1].disable_bfws);
        EXPECT_EQ(section.bfw_port_info[0].layer_index, 0U);
        EXPECT_EQ(section.bfw_port_info[1].layer_index, 3U);
        EXPECT_EQ(section.bfw_port_info[0].bundle_beam_id, 0U);
        EXPECT_EQ(section.bfw_port_info[1].bundle_beam_id, 2U);
        EXPECT_EQ(slot_data.bfw.dyn_beam_id, 4U);
    }
}

TEST(ApplyBfwExt11, PerPortDynamicDuplicateUsesCachedBeamIds) {
    const BfwConfig bfw_config{.dynamic_beam_id_start = 0};
    OranCPlaneConfig config{};
    config.bfw = BfwRuntimeConfig{.config = bfw_config};

    const std::array<std::uint8_t, 2> layers = {0, 1};
    auto source0 = make_test_source(0, 24, 12, 2, layers);
    source0.group_num_layers = 4;

    auto source1 = make_test_source(0, 24, 12, 2, layers);
    source1.group_num_layers = 4;
    source1.layer_base = 2;

    aerial::oran::CPlaneSlotData slot_data{};
    slot_data.bfw.dynamic_source_descriptors = {source0, source1};
    slot_data.bfw.dyn_beam_id = 0;

    auto &msg_info = slot_data.msg_infos.emplace_back();
    msg_info.port_mask = 0x03;
    msg_info.num_sections = 2;
    msg_info.section_pool_offset = 0;

    slot_data.sections.resize(2);
    auto setup_section = [](OranCPlaneSectionInfo &section) {
        section.dynamic_bfw_source_mode = DynamicBfwSourceMode::PerPort;
        section.ext11_wire.bfw_source_index = 0;
        section.beam_mapping[0] = 0;
        section.beam_mapping[1] = 1;
        section.sect_1.startPrbc = 0; // NOLINT(cppcoreguidelines-pro-type-union-access)
        section.sect_1.numPrbc = 24;  // NOLINT(cppcoreguidelines-pro-type-union-access)
    };
    setup_section(slot_data.sections[0]);
    setup_section(slot_data.sections[1]);

    const auto ec = apply_bfw_ext11_to_sections(config, slot_data);
    ASSERT_FALSE(ec) << ec.message();

    const auto &payload = slot_data.sections[0];
    const auto &duplicate = slot_data.sections[1];

    EXPECT_FALSE(payload.bfw_port_info[0].disable_bfws);
    EXPECT_FALSE(payload.bfw_port_info[1].disable_bfws);
    EXPECT_EQ(payload.bfw_port_info[0].bundle_beam_id, 0U);
    EXPECT_EQ(payload.bfw_port_info[1].bundle_beam_id, 2U);

    EXPECT_TRUE(duplicate.bfw_port_info[0].disable_bfws);
    EXPECT_TRUE(duplicate.bfw_port_info[1].disable_bfws);
    EXPECT_EQ(duplicate.bfw_port_info[0].bundle_beam_id, slot_data.bfw.port_beam_id[0][0]);
    EXPECT_EQ(duplicate.bfw_port_info[1].bundle_beam_id, slot_data.bfw.port_beam_id[1][0]);
    EXPECT_EQ(duplicate.bfw_port_info[0].bundle_beam_id, payload.bfw_port_info[0].bundle_beam_id);
    EXPECT_EQ(duplicate.bfw_port_info[1].bundle_beam_id, payload.bfw_port_info[1].bundle_beam_id);
    EXPECT_EQ(slot_data.bfw.dyn_beam_id, 4U);
}

TEST(ApplyBfwExt11, MultiSection_EachPopulatedIndependently) {
    const BfwConfig bfw_config{
            .static_beam_id_start = 1, .static_beam_id_end = 100, .dynamic_beam_id_start = 0};
    auto store = std::make_unique<BfwStore>();
    store->register_cells(1, bfw_config);
    ASSERT_FALSE(store->store_dbt_config(0, make_test_dbt_config(2, 4, 1)));

    OranCPlaneConfig config{};
    config.bfw = BfwRuntimeConfig{.config = bfw_config, .store = store.get(), .cell_index = 0};

    aerial::oran::CPlaneSlotData slot_data{};
    auto &msg_info = slot_data.msg_infos.emplace_back();
    msg_info.port_mask = 0x01;
    msg_info.num_sections = 2;
    msg_info.section_pool_offset = 0;

    // Emplace both sections before taking references (avoid invalidation)
    slot_data.sections.emplace_back();
    slot_data.sections.emplace_back();
    auto &sect0 = slot_data.sections[0];
    sect0.beam_mapping[0] = 1;
    sect0.sect_1.numPrbc = 24; // NOLINT(cppcoreguidelines-pro-type-union-access)
    sect0.ext11_wire.static_bfw_prg_size = 24;
    sect0.ext11_wire.static_bfw_num_prgs = 1;

    auto &sect1 = slot_data.sections[1];
    sect1.beam_mapping[0] = 2;
    sect1.sect_1.numPrbc = 24; // NOLINT(cppcoreguidelines-pro-type-union-access)
    sect1.ext11_wire.static_bfw_prg_size = 24;
    sect1.ext11_wire.static_bfw_num_prgs = 1;

    const auto ec = aerial::oran::apply_bfw_ext11_to_sections(config, slot_data);
    ASSERT_FALSE(ec) << ec.message();
    EXPECT_EQ(sect0.sect_1.beamId.get(), 0x7FFF); // NOLINT(cppcoreguidelines-pro-type-union-access)
    EXPECT_EQ(sect1.sect_1.beamId.get(), 0x7FFF); // NOLINT(cppcoreguidelines-pro-type-union-access)
    EXPECT_TRUE(has_ext(msg_info.section_ext_mask, SectionExtMask::Ext11));
}

TEST(ApplyBfwExt11, MixedStaticAndDynamic_SameSlot) {
    const BfwConfig bfw_config{
            .static_beam_id_start = 1, .static_beam_id_end = 100, .dynamic_beam_id_start = 0};
    auto store = std::make_unique<BfwStore>();
    store->register_cells(1, bfw_config);
    ASSERT_FALSE(store->store_dbt_config(0, make_test_dbt_config(1, 4, 1)));

    const std::array<std::uint8_t, 1> layers = {0};
    auto dyn_source = make_test_source(0, 24, 24, 1, layers);

    OranCPlaneConfig config{};
    config.bfw = BfwRuntimeConfig{.config = bfw_config, .store = store.get(), .cell_index = 0};

    aerial::oran::CPlaneSlotData slot_data{};
    std::array<DynamicBfwSource, 1> dyn_sources = {dyn_source};
    slot_data.bfw.dynamic_source_descriptors.push_back(dyn_sources.front());
    slot_data.bfw.dyn_beam_id = 0;

    // Emplace all messages and sections first to avoid reference invalidation
    slot_data.msg_infos.emplace_back();
    slot_data.msg_infos.emplace_back();
    slot_data.sections.emplace_back();
    slot_data.sections.emplace_back();

    // Message 0: static beam
    auto &msg0 = slot_data.msg_infos[0];
    msg0.port_mask = 0x01;
    msg0.num_sections = 1;
    msg0.section_pool_offset = 0;
    auto &sect_static = slot_data.sections[0];
    sect_static.beam_mapping[0] = 1;
    sect_static.sect_1.numPrbc = 24; // NOLINT(cppcoreguidelines-pro-type-union-access)
    sect_static.ext11_wire.static_bfw_prg_size = 24;
    sect_static.ext11_wire.static_bfw_num_prgs = 1;

    // Message 1: dynamic beam
    auto &msg1 = slot_data.msg_infos[1];
    msg1.port_mask = 0x01;
    msg1.num_sections = 1;
    msg1.section_pool_offset = 1;
    auto &sect_dyn = slot_data.sections[1];
    sect_dyn.beam_mapping[0] = 200;
    set_scalar_dynamic_source(sect_dyn, 0);
    sect_dyn.ext11_wire.static_bfw_prg_size = 24;
    sect_dyn.ext11_wire.static_bfw_num_prgs = 1;
    // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
    // Write startPrbc before numPrbc: the SDK oran_cmsg_sect1 union packs both
    // fields into one word and doesn't read-modify-write bit-safely.
    sect_dyn.sect_1.startPrbc = 0;
    sect_dyn.sect_1.numPrbc = 24;
    // NOLINTEND(cppcoreguidelines-pro-type-union-access)

    const auto ec = aerial::oran::apply_bfw_ext11_to_sections(config, slot_data);
    EXPECT_FALSE(ec);

    EXPECT_TRUE(has_ext(msg0.section_ext_mask, SectionExtMask::Ext11));
    EXPECT_TRUE(has_ext(msg1.section_ext_mask, SectionExtMask::Ext11));
    EXPECT_TRUE(sect_static.ext11_wire.static_bfw);
    EXPECT_FALSE(sect_dyn.ext11_wire.static_bfw);
}

TEST(ApplyBfwExt11, ErrorCasesTableDriven) {
    struct Case final {
        std::string_view description;
        bool use_static_store{};
        bool use_dynamic_source{};
        bool populate_port_seen{};
        std::optional<std::size_t> bfw_source_index;
        std::uint16_t static_bfw_prg_size{};
        std::uint16_t static_bfw_num_prgs{1};
        std::uint16_t beam_id{};
    };
    static constexpr std::array CASES = {
            // Dynamic source present but port_seen empty -> populate error propagated
            Case{"DynamicPopulateError", false, true, false, 0, 0, 1, 0},
            // Source index 99 but only 1 source -> out of range
            Case{"SourceIndexOutOfRange", false, true, true, 99, 0, 1, 0},
    };
    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        auto store = make_static_store(tc.use_static_store ? 1 : 0, 4, 1);
        const BfwConfig shared_bfw_config{
                .static_beam_id_start = 1, .static_beam_id_end = 100, .dynamic_beam_id_start = 0};
        OranCPlaneConfig config{};
        if (tc.use_static_store) {
            config.bfw =
                    BfwRuntimeConfig{.config = shared_bfw_config, .store = &store, .cell_index = 0};
        } else if (tc.use_dynamic_source) {
            // Dynamic-only path: dynamic_beam_id_start/end come from bfw_config.
            config.bfw = BfwRuntimeConfig{.config = shared_bfw_config};
        }

        const std::array<std::uint8_t, 1> layers = {0};
        auto dyn_source = make_test_source(0, 24, 12, 1, layers);

        aerial::oran::CPlaneSlotData slot_data{};
        std::array<DynamicBfwSource, 1> dyn_sources = {dyn_source};
        if (tc.use_dynamic_source) {
            slot_data.bfw.dynamic_source_descriptors.push_back(dyn_sources.front());
        }
        slot_data.bfw.dyn_beam_id = 0;

        auto &msg_info = slot_data.msg_infos.emplace_back();
        msg_info.port_mask = 0x01;
        msg_info.num_sections = 1;
        msg_info.section_pool_offset = 0;

        auto &section = slot_data.sections.emplace_back();
        section.ext11_wire.bfw_source_index = tc.bfw_source_index;
        if (tc.bfw_source_index.has_value()) {
            section.dynamic_bfw_source_mode = DynamicBfwSourceMode::Scalar;
        }
        section.ext11_wire.static_bfw_prg_size = tc.static_bfw_prg_size;
        section.ext11_wire.static_bfw_num_prgs = tc.static_bfw_num_prgs;
        section.beam_mapping[0] = tc.beam_id;
        section.sect_1.numPrbc = 24; // NOLINT(cppcoreguidelines-pro-type-union-access)
        section.sect_1.startPrbc =   // NOLINT(cppcoreguidelines-pro-type-union-access)
                tc.populate_port_seen ? 0 : aerial::oran::MAX_PRBS_FR1_100MHZ;

        const auto ec = apply_bfw_ext11_to_sections(config, slot_data);
        EXPECT_TRUE(ec) << "Expected error for: " << tc.description;
    }
}

// When a cell has static BFW configured, sections that don't carry static BFW
// leave static_bfw_prg_size at 0. apply_bfw_ext11_to_sections must skip such
// sections, not abort the whole slot.
TEST(ApplyBfwExt11, StaticWithZeroPrgSize_SkipsSection) {
    auto store = make_static_store(1, 4, 1);
    const BfwConfig bfw_config{
            .static_beam_id_start = 1, .static_beam_id_end = 100, .dynamic_beam_id_start = 0};
    OranCPlaneConfig config{};
    config.bfw = BfwRuntimeConfig{.config = bfw_config, .store = &store, .cell_index = 0};

    aerial::oran::CPlaneSlotData slot_data{};
    auto &msg_info = slot_data.msg_infos.emplace_back();
    msg_info.port_mask = 0x01;
    msg_info.num_sections = 1;
    msg_info.section_pool_offset = 0;

    auto &section = slot_data.sections.emplace_back();
    section.ext11_wire.static_bfw_prg_size = 0; // non-BFW section (e.g. SSB)
    section.beam_mapping[0] = 1;
    section.sect_1.numPrbc = 24;  // NOLINT(cppcoreguidelines-pro-type-union-access)
    section.sect_1.startPrbc = 0; // NOLINT(cppcoreguidelines-pro-type-union-access)

    EXPECT_FALSE(apply_bfw_ext11_to_sections(config, slot_data));
    EXPECT_FALSE(has_ext(section.ext_mask, SectionExtMask::Ext11));
}

// ============================================================================
// VecBuf attach_external / attach_padding
// ============================================================================

struct VecBufAttachCase {
    std::string_view description;
    std::vector<std::uint8_t> data;  // data to attach (empty = padding only)
    std::size_t padding{};           // padding bytes to attach after data
    std::size_t initial_size{};      // pre-existing data in the buffer
    std::size_t capacity{};          // buffer capacity
    bool expect_data_appended{true}; // false if capacity exceeded
    bool expect_padding_appended{true};
    bool use_iova_attach{};
};

using aerial::oran::VecBuf;

TEST(VecBufAttach, TableDriven) {
    static const std::vector<VecBufAttachCase> cases = {
            {"BasicData", {0xAA, 0xBB, 0xCC}, 0, 10, 256, true, true},
            {"DataThenPadding", {0x01, 0x02}, 4, 0, 256, true, true},
            {"PaddingOnly", {}, 8, 5, 256, true, true},
            {"DataExceedsCapacity", {0xFF, 0xFE}, 0, 255, 256, false, true},
            {"PaddingExceedsCapacity", {}, 10, 250, 256, false, false},
            {"ExactFit", {0x01, 0x02, 0x03, 0x04}, 0, 252, 256, true, true},
            {"ZeroPadding", {0xDE, 0xAD}, 0, 0, 256, true, true},
            {"BasicDataWithExplicitIova", {0x11, 0x22, 0x33}, 0, 0, 256, true, true, true},
    };

    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.description);
        VecBuf buf(tc.capacity);

        // Pre-fill with marker pattern so we can detect overwrites
        if (tc.initial_size > 0) {
            std::memset(buf.data(), 0x42, tc.initial_size);
            buf.set_size(tc.initial_size);
        }

        const auto size_before = buf.size();

        if (!tc.data.empty()) {
            const auto ec = tc.use_iova_attach
                                    ? buf.attach_external_iova(
                                              tc.data.data(), tc.data.size(), 0x12340000ULL)
                                    : buf.attach_external(tc.data.data(), tc.data.size());
            EXPECT_EQ(static_cast<bool>(ec), !tc.expect_data_appended);
        }
        if (tc.expect_data_appended && !tc.data.empty()) {
            EXPECT_EQ(buf.size(), size_before + tc.data.size());
            const auto written =
                    std::span{buf.data(), buf.size()}.subspan(size_before, tc.data.size());
            EXPECT_EQ(std::memcmp(written.data(), tc.data.data(), tc.data.size()), 0);
        } else if (!tc.data.empty()) {
            EXPECT_EQ(buf.size(), size_before) << "Data should not have been appended";
        }

        const auto size_after_data = buf.size();

        if (tc.padding > 0) {
            const auto ec = buf.attach_padding(tc.padding);
            EXPECT_EQ(static_cast<bool>(ec), !tc.expect_padding_appended);
        }
        if (tc.expect_padding_appended && tc.padding > 0) {
            EXPECT_EQ(buf.size(), size_after_data + tc.padding);
            const auto pad = std::span{buf.data(), buf.size()}.subspan(size_after_data, tc.padding);
            EXPECT_TRUE(std::all_of(pad.begin(), pad.end(), [](auto b) { return b == 0; }));
        } else if (tc.padding > 0) {
            EXPECT_EQ(buf.size(), size_after_data) << "Padding should not have been appended";
        }
    }
}

TEST(VecBufAttach, ZeroLengthAttachIsNoop) {
    VecBuf buf(64);
    buf.set_size(10);
    EXPECT_FALSE(buf.attach_external(nullptr, 0));
    EXPECT_EQ(buf.size(), 10U);
    EXPECT_FALSE(buf.attach_padding(0));
    EXPECT_EQ(buf.size(), 10U);
}

TEST(CPlaneSlotData, ReserveAndClearPreserveSlotInputs) {
    aerial::oran::CPlaneSlotData slot_data{};
    const aerial::oran::CPlaneSlotData::BfwReserveParams params{
            .max_ports = 4, .bandwidth_prbs = 273, .max_dynamic_bfw_groups = 2};
    slot_data.reserve(64, 512, 64, params);

    ASSERT_EQ(slot_data.bfw.port_seen.size(), aerial::oran::MAX_DYN_BFW_TRACKING_PORTS);
    ASSERT_EQ(slot_data.bfw.port_beam_id.size(), aerial::oran::MAX_DYN_BFW_TRACKING_PORTS);
    for (std::size_t p = 0; p < aerial::oran::MAX_DYN_BFW_TRACKING_PORTS; ++p) {
        EXPECT_EQ(slot_data.bfw.port_seen.at(p).size(), aerial::oran::MAX_PRBS_FR1_100MHZ);
        EXPECT_EQ(slot_data.bfw.port_beam_id.at(p).size(), aerial::oran::MAX_PRBS_FR1_100MHZ);
    }

    const std::array<DynamicBfwSource, 1> sources{DynamicBfwSource{}};
    slot_data.bfw.dynamic_source_descriptors.push_back(sources.front());
    slot_data.bfw.dyn_beam_id = 42;
    slot_data.bfw.chaining_enabled = true;
    slot_data.bfw.port_seen.at(0).at(3) = 1;
    slot_data.bfw.port_beam_id.at(0).at(3) = 99;
    slot_data.pdsch_csi_mux_context.append_csirs(0, 1).emitted = true;

    slot_data.clear();

    EXPECT_TRUE(slot_data.pdsch_csi_mux_context.empty());
    EXPECT_TRUE(slot_data.bfw.dynamic_source_descriptors.empty());
    EXPECT_EQ(slot_data.bfw.dyn_beam_id, 42U);
    EXPECT_TRUE(slot_data.bfw.chaining_enabled);
    EXPECT_EQ(slot_data.bfw.port_seen.at(0).at(3), 0U);
    EXPECT_EQ(slot_data.bfw.port_beam_id.at(0).at(3), 0U);
}

// Regular (non-mMIMO) cells never read the per-port tracking arrays, so clear()
// leaves them alone when the caller marks the slot as dynamic-BFW-free.
TEST(CPlaneSlotData, ClearSkipsTrackingArraysWhenDynamicBfwDisabled) {
    aerial::oran::CPlaneSlotData slot_data{};
    slot_data.bfw.dynamic_source_descriptors.push_back(DynamicBfwSource{});
    slot_data.bfw.port_seen.at(0).at(3) = 1;
    slot_data.bfw.port_beam_id.at(0).at(3) = 99;

    slot_data.bfw.dynamic_bfw_enabled = false;
    slot_data.clear();

    EXPECT_FALSE(slot_data.bfw.dynamic_bfw_enabled);
    EXPECT_TRUE(slot_data.bfw.dynamic_source_descriptors.empty());
    EXPECT_EQ(slot_data.bfw.port_seen.at(0).at(3), 1U);
    EXPECT_EQ(slot_data.bfw.port_beam_id.at(0).at(3), 99U);

    slot_data.bfw.dynamic_bfw_enabled = true;
    slot_data.clear();

    EXPECT_EQ(slot_data.bfw.port_seen.at(0).at(3), 0U);
    EXPECT_EQ(slot_data.bfw.port_beam_id.at(0).at(3), 0U);
}

TEST(CPlaneSlotData, LastSrsTrackingPort63) {
    aerial::oran::CPlaneSlotData slot_data{};
    constexpr std::size_t LAST_SRS_PORT = aerial::oran::MAX_DYN_BFW_TRACKING_PORTS - 1;
    slot_data.bfw.port_seen.at(LAST_SRS_PORT).at(0) = 1;
    slot_data.bfw.port_beam_id.at(LAST_SRS_PORT).at(0) = 7;
    EXPECT_EQ(slot_data.bfw.port_seen.at(LAST_SRS_PORT).at(0), 1U);
    EXPECT_EQ(slot_data.bfw.port_beam_id.at(LAST_SRS_PORT).at(0), 7U);
}

TEST(ApplyBfwExt11, PuschUlpiSkipsExt11) {
    const std::array<std::uint8_t, 1> layers = {0};
    auto dyn_source = make_test_source(0, 50, 25, 1, layers);

    OranCPlaneConfig config{};
    config.bfw = BfwRuntimeConfig{.config = BfwConfig{.dynamic_beam_id_start = 0}};

    aerial::oran::CPlaneSlotData slot_data{};
    slot_data.bfw.dynamic_source_descriptors.push_back(dyn_source);

    auto &msg_info = slot_data.msg_infos.emplace_back();
    msg_info.channel_type = aerial::oran::ChannelType::PuschUlpi;
    msg_info.port_mask = 0x01;
    msg_info.num_sections = 1;
    msg_info.section_pool_offset = 0;
    msg_info.section_ext_mask = SectionExtMask::Ext24;

    auto &section = slot_data.sections.emplace_back();
    set_scalar_dynamic_source(section, 0);
    section.ext_mask = SectionExtMask::Ext24;

    const auto dyn_beam_id_before = slot_data.bfw.dyn_beam_id;

    const auto ec = apply_bfw_ext11_to_sections(config, slot_data);
    ASSERT_FALSE(ec) << ec.message();
    EXPECT_FALSE(has_ext(msg_info.section_ext_mask, SectionExtMask::Ext11));
    EXPECT_FALSE(has_ext(section.ext_mask, SectionExtMask::Ext11));
    EXPECT_FALSE(msg_info.carries_bfw_payload);
    // Skipping must leave the ULPI-A state untouched, not merely avoid adding Ext11.
    EXPECT_TRUE(has_ext(msg_info.section_ext_mask, SectionExtMask::Ext24));
    EXPECT_TRUE(has_ext(section.ext_mask, SectionExtMask::Ext24));
    EXPECT_EQ(slot_data.bfw.dyn_beam_id, dyn_beam_id_before);
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

} // namespace
