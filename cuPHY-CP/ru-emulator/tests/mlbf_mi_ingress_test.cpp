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

#include "mlbf/mlbf_mi_ingress.hpp"

namespace {
using namespace ru::mlbf;

TEST(MlbfMiFlow, BothPoliciesRejectInvalidFlowsBeforePerFlowAccess) {
    struct Case final {
        bool recognized;
        int index;
        bool admitted;
        uint64_t mask;
    };
    constexpr std::size_t flow_count = 32; // RU's MAX_AP_PER_SLOT.
    const std::array cases{
            Case{false, 0, false, 0}, Case{true, -1, false, 0},
            Case{true, 32, false, 0}, Case{true, 64, false, 0},
            Case{true, 65, false, 0}, Case{true, 0, true, 1},
            Case{true, 31, true, 0x80000000}};
    const auto check = [&]<typename Policy>() {
        SCOPED_TRACE(Policy::USES_MI ? "MI" : "coefficients");
        for (const auto &test : cases) {
            SCOPED_TRACE(test.index);
            int section_status{};
            unsigned rejections{}, flow_accesses{};
            uint64_t mask{};
            const auto admitted = require_flow<Policy>(section_status,
                test.recognized, test.index, flow_count, [&]() noexcept { ++rejections; });
            EXPECT_EQ(admitted, test.admitted);
            if (admitted) {
                // Keep the regression test safe even if the guard is broken.
                ASSERT_GE(test.index, 0);
                ASSERT_LT(test.index, 32);
                ++flow_accesses;
                mask = uint64_t{1} << test.index;
            }
            EXPECT_EQ(flow_accesses, test.admitted ? 1 : 0);
            EXPECT_EQ(mask, test.mask);
            EXPECT_EQ(section_status, test.admitted ? 0 : -1);
            EXPECT_EQ(rejections, Policy::USES_MI && !test.admitted ? 1 : 0);
        }
    };
    check.template operator()<BfwCoefficientValidation>();
    check.template operator()<BfwMiValidation>();
}

class MlbfMiIngress : public ::testing::Test {
protected:
    const ReferenceData data_{
            .antennas = 4,
            .prgs = 2,
            .ranks = {1},
            .beta = 128,
            .channel = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0}};
    const Reference reference_{data_, data_.channel};
    const std::array<uint8_t, 12> bytes_{0, 0, 0, 64};
    const DeliveryShape shape_{
            .layer = 0,
            .first_prg = 0,
            .prgs = 1,
            .iq_bits = 9,
            .bfp = true,
            .bundle_prbs = 2,
            .group_prbs = 2,
            .prb_offset = 0};

    // Two bundles: beam ID + four complex int16 antennas, or just a beam ID.
    static constexpr std::size_t STATIC_BYTES = 2 * (2 + 4 * 4), BEAM_ID_BYTES = 2 * 2;
    static constexpr std::size_t STATIC_OFFSET = 5, BEAM_ID_OFFSET = 4;

    struct LegacyOutcome final {
        bool handled{};
        unsigned bounds_checks{}, static_checks{}, beam_id_updates{}, dynamic_calls{};
        int section_status{};
        Summary summary{};
    };

    template <typename Policy>
    LegacyOutcome exercise_legacy(bool disabled, bool uncompressed, std::size_t extent,
                                 bool failing_static = false, bool passing_prefix = false) {
        LegacyOutcome result;
        BackgroundValidator scorer(RadioCycleSlots(5120), {{&reference_}}, [](const ScoringEvent &) {});
        if (passing_prefix) {
            EXPECT_TRUE(scorer.enqueue({}, bytes_));
            EXPECT_TRUE(scorer.enqueue({.first_prg = PrgIndex(1)}, bytes_));
        }
        result.handled = dispatch_legacy_payload<Policy>(
                disabled, uncompressed,
                [&](LegacyPayloadKind kind) {
                    ++result.bounds_checks;
                    EXPECT_EQ(kind, disabled ? LegacyPayloadKind::beam_ids
                                             : LegacyPayloadKind::static_coefficients);
                    return require_ingress(scorer, result.section_status,
                        payload_fits(extent, disabled ? BEAM_ID_OFFSET : STATIC_OFFSET,
                                     disabled ? BEAM_ID_BYTES : STATIC_BYTES));
                },
                [&]() {
                    ++result.static_checks;
                    if (failing_static) {
                        result.section_status = -1;
                    }
                },
                [&]() { result.beam_id_updates += 2; });
        if (!result.handled) {
            ++result.dynamic_calls;
        }
        result.summary = scorer.finish();
        return result;
    }
};

TEST_F(MlbfMiIngress, OptInPrerequisitesDoNotRestrictCoefficientMode) {
    for (unsigned mask = 0; mask < 16; ++mask) {
        const bool mmimo = (mask & 1) != 0, dl = (mask & 2) != 0;
        const bool pdsch = (mask & 4) != 0, bfw = (mask & 8) != 0;
        EXPECT_TRUE(valid_configuration(false, mmimo, dl, pdsch, bfw));
        EXPECT_EQ(valid_configuration(true, mmimo, dl, pdsch, bfw), mask == 15);
    }
}

TEST_F(MlbfMiIngress, FragmentedWireDeliveryCompletesOnlyAfterEveryPrg) {
    std::vector<Result> outcomes;
    BackgroundValidator scorer(
            RadioCycleSlots(5120), {{&reference_}}, [&](const ScoringEvent &event) {
                ASSERT_TRUE(event.result);
                outcomes.push_back(*event.result);
            });
    int section_status{};
    ASSERT_TRUE(require_ingress(scorer, section_status, valid_delivery(reference_, shape_)));
    ASSERT_TRUE(scorer.enqueue({}, bytes_));
    auto second = shape_;
    second.first_prg = 1;
    second.prb_offset = 2;
    ASSERT_TRUE(require_ingress(scorer, section_status, valid_delivery(reference_, second)));
    ASSERT_TRUE(scorer.enqueue({.first_prg = PrgIndex(1)}, bytes_));
    const auto summary = scorer.finish();
    ASSERT_EQ(outcomes.size(), 2);
    EXPECT_EQ(outcomes[0], Result::pending);
    EXPECT_EQ(outcomes[1], Result::good_slot);
    EXPECT_EQ(section_status, 0);
    EXPECT_EQ(summary.completed, 1);
    EXPECT_EQ(summary.errors, 0);
}

TEST_F(MlbfMiIngress, RejectedHeadersAndPayloadsInvalidateSectionAndSummary) {
    BackgroundValidator scorer(RadioCycleSlots(5120), {{&reference_}}, [](const ScoringEvent &) {});
    // A valid observed prefix cannot hide subsequent framing/flow failures.
    ASSERT_TRUE(scorer.enqueue({}, bytes_));
    ASSERT_TRUE(scorer.enqueue({.first_prg = PrgIndex(1)}, bytes_));
    const std::array invalid{
            valid_section(0, 0, 80),
            valid_section(2, 80, 80),
            payload_fits(4, 4, 1),              // Missing compression header.
            payload_fits(16, 5, bytes_.size()), // Truncated BFP9 bundle.
            payload_fits(4, 5, 0),              // Header exceeds declared extension.
            valid_flow(false, 0, 64),
            valid_flow(true, -1, 64),
            valid_flow(true, 64, 64)};
    for (const auto valid : invalid) {
        int section_status{};
        EXPECT_FALSE(require_ingress(scorer, section_status, valid));
        EXPECT_EQ(section_status, -1);
    }
    const auto summary = scorer.finish();
    EXPECT_EQ(summary.completed, 1);
    EXPECT_EQ(summary.missing, 0);
    EXPECT_EQ(summary.errors, invalid.size());
}

TEST_F(MlbfMiIngress, InvalidDynamicMappingsFailBeforeBundleReads) {
    std::array<DeliveryShape, 9> invalid;
    invalid.fill(shape_);
    invalid[0].layer = -1;
    invalid[1].layer = 1;
    invalid[2].first_prg = 2;
    invalid[3].prgs = 3;
    invalid[4].iq_bits = 8;
    invalid[5].bfp = false;
    invalid[6].bundle_prbs = 1;
    invalid[7].prb_offset = 1;
    invalid[8].group_prbs = 0;
    for (const auto &shape : invalid) {
        EXPECT_FALSE(valid_delivery(reference_, shape));
    }
    BackgroundValidator scorer(RadioCycleSlots(5120), {{&reference_}}, [](const ScoringEvent &) {});
    ASSERT_TRUE(scorer.enqueue({.group = GroupIndex(1)}, bytes_));
    EXPECT_EQ(scorer.finish().errors, 1);
}

TEST_F(MlbfMiIngress, FatalWorkerExitInvalidatesEveryOwnedCellAfterPassingPrefix) {
    std::array<std::unique_ptr<BackgroundValidator>, 3> cells;
    for (auto &cell : cells) {
        cell = std::make_unique<BackgroundValidator>(
                RadioCycleSlots(5120),
                Validator::Schedule{{&reference_}},
                [](const ScoringEvent &) {});
        ASSERT_TRUE(cell->enqueue({}, bytes_));
        ASSERT_TRUE(cell->enqueue({.first_prg = PrgIndex(1)}, bytes_));
    }
    reject_worker_cells(std::span(cells).first(2));
    for (std::size_t i = 0; i < cells.size(); ++i) {
        const auto summary = cells[i]->finish();
        EXPECT_EQ(summary.completed, 1);
        EXPECT_EQ(summary.missing, 0);
        EXPECT_EQ(summary.errors, i < 2 ? 1 : 0);
    }
}

TEST_F(MlbfMiIngress, StartupMappingRejectsMissingMismatchedAndOverlappingGroups) {
    const GroupMapping first{.flows = 3, .layers = 2, .start_prb = 10, .prbs = 32};
    ASSERT_TRUE(valid_group_mapping(first, {}));
    const std::array previous{first};
    EXPECT_TRUE(valid_group_mapping({3, 2, 42, 32}, previous));
    EXPECT_FALSE(valid_group_mapping({0, 2, 42, 32}, previous));
    EXPECT_FALSE(valid_group_mapping({1, 2, 42, 32}, previous));
    EXPECT_FALSE(valid_group_mapping({3, 2, 41, 32}, previous));
    EXPECT_FALSE(valid_group_mapping({3, 2, 0, 11}, previous));
    EXPECT_FALSE(valid_group_mapping({3, 2, 42, 0}, previous));
    EXPECT_FALSE(valid_group_mapping({3, 2, -1, 32}, previous));
    EXPECT_FALSE(valid_group_mapping({3, 2, 42, -1}, previous));
}

TEST_F(MlbfMiIngress, StaticAndBeamIdDispatchUsesTheSameLegacyCallbacksUnderBothPolicies) {
    for (const bool disabled : {false, true}) {
        SCOPED_TRACE(disabled ? "disableBFWs=1" : "NO_COMPRESSION");
        const auto extent = disabled ? BEAM_ID_OFFSET + BEAM_ID_BYTES : STATIC_OFFSET + STATIC_BYTES;
        const auto coefficient = exercise_legacy<BfwCoefficientValidation>(disabled, !disabled, extent);
        const auto mi = exercise_legacy<BfwMiValidation>(disabled, !disabled, extent);
        EXPECT_TRUE(coefficient.handled);
        EXPECT_TRUE(mi.handled);
        EXPECT_EQ(coefficient.static_checks, disabled ? 0 : 1);
        EXPECT_EQ(coefficient.beam_id_updates, disabled ? 2 : 0);
        EXPECT_EQ(mi.static_checks, coefficient.static_checks);
        EXPECT_EQ(mi.beam_id_updates, coefficient.beam_id_updates);
        EXPECT_EQ(mi.section_status, coefficient.section_status);
        EXPECT_EQ(mi.section_status, 0);
        EXPECT_EQ(mi.dynamic_calls, 0);
        EXPECT_EQ(coefficient.dynamic_calls, 0);
        EXPECT_EQ(mi.summary.errors, 0);
        EXPECT_EQ(coefficient.summary.errors, 0);
        EXPECT_EQ(mi.summary.expected, coefficient.summary.expected);
        EXPECT_EQ(mi.summary.completed, coefficient.summary.completed);
        EXPECT_EQ(mi.summary.missing, coefficient.summary.missing);
        EXPECT_EQ(mi.summary.completed, 0); // Legacy forms do not submit MI bundles.
        EXPECT_EQ(coefficient.bounds_checks, 0); // Preserve the legacy policy's bounds behavior.
        EXPECT_EQ(mi.bounds_checks, 1);
    }
}

TEST_F(MlbfMiIngress, TruncatedLegacyMiPayloadsRejectBeforeCallbacksAndFailTheSummary) {
    for (const bool disabled : {false, true}) {
        SCOPED_TRACE(disabled ? "disableBFWs=1" : "NO_COMPRESSION");
        const auto extent = disabled ? BEAM_ID_OFFSET + BEAM_ID_BYTES : STATIC_OFFSET + STATIC_BYTES;
        const auto result = exercise_legacy<BfwMiValidation>(disabled, !disabled, extent - 1, false, true);
        EXPECT_TRUE(result.handled);
        EXPECT_EQ(result.section_status, -1);
        EXPECT_EQ(result.bounds_checks, 1);
        EXPECT_EQ(result.static_checks, 0);
        EXPECT_EQ(result.beam_id_updates, 0);
        EXPECT_EQ(result.dynamic_calls, 0);
        EXPECT_EQ(result.summary.completed, 1); // A passing prefix must not hide the rejection.
        EXPECT_EQ(result.summary.missing, 0);
        EXPECT_EQ(result.summary.errors, 1);
    }
}

TEST_F(MlbfMiIngress, DynamicDispatchBypassesLegacyCallbacksAndPreservesStaticFailureStatus) {
    const auto coefficient = exercise_legacy<BfwCoefficientValidation>(false, false, 0);
    const auto mi = exercise_legacy<BfwMiValidation>(false, false, 0);
    for (const auto &result : {coefficient, mi}) {
        EXPECT_FALSE(result.handled);
        EXPECT_EQ(result.bounds_checks, 0);
        EXPECT_EQ(result.static_checks, 0);
        EXPECT_EQ(result.beam_id_updates, 0);
        EXPECT_EQ(result.dynamic_calls, 1);
        EXPECT_EQ(result.section_status, 0);
        EXPECT_EQ(result.summary.errors, 0);
    }
    const auto coefficient_bad = exercise_legacy<BfwCoefficientValidation>(
            false, true, STATIC_OFFSET + STATIC_BYTES, true);
    const auto mi_bad = exercise_legacy<BfwMiValidation>(
            false, true, STATIC_OFFSET + STATIC_BYTES, true);
    for (const auto &result : {coefficient_bad, mi_bad}) {
        EXPECT_TRUE(result.handled);
        EXPECT_EQ(result.static_checks, 1);
        EXPECT_EQ(result.section_status, -1);
        EXPECT_EQ(result.dynamic_calls, 0);
    }
}

} // namespace
