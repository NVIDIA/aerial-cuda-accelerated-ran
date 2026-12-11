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

#ifndef CUPHY_ML_CHEST_ROUTING_HPP
#define CUPHY_ML_CHEST_ROUTING_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>
#include <type_traits>

#include <NamedType/named_type.hpp>

namespace ch_est {

/**
 * @brief Validate non-overlapping tensor axes with a signed-32-bit address span.
 * @tparam Rank Number of tensor axes.
 * @param[in] strides Element strides for each axis; singleton axes may have zero strides.
 * @param[in] dims Nonzero extent of each axis.
 * @return True if all strides are nonnegative, nonsingleton axes do not overlap,
 * and the element span fits in int32_t; false for empty axes or invalid strides.
 * @note Pure host validation; no tensor storage is accessed or retained. Independent
 * calls may run concurrently. Requires no CUDA or cuPHY initialization.
 */
template <std::size_t Rank>
[[nodiscard]] bool validMlBasedTensorStrides(const std::array<int32_t, Rank>& strides,
                                            const std::array<uint32_t, Rank>& dims)
{
    std::array<std::size_t, Rank> axes{};
    for (std::size_t axis = 0; axis < Rank; ++axis) {
        if (dims[axis] == 0 || strides[axis] < 0 || (dims[axis] > 1 && strides[axis] == 0)) {
            return false;
        }
        axes[axis] = axis;
    }
    std::sort(axes.begin(), axes.end(), [&strides](const auto lhs, const auto rhs) {
        return strides[lhs] < strides[rhs];
    });
    constexpr uint64_t maxSpan = std::numeric_limits<int32_t>::max();
    uint64_t span = 1;
    for (const auto axis : axes) {
        if (dims[axis] > 1) {
            const auto stride = static_cast<uint64_t>(strides[axis]);
            if (stride < span || (dims[axis] - 1U) > (maxSpan - span) / stride) {
                return false;
            }
            span += (dims[axis] - 1U) * stride;
        }
    }
    return true;
}

enum class MlBasedFallbackReason : uint32_t {
    layers = 1U << 0,
    rxAntennas = 1U << 1,
    dmrsOccasions = 1U << 2,
    doubleSymbolDmrs = 1U << 3,
    waveform = 1U << 4,
    perPrg = 1U << 5,
    tensorType = 1U << 6,
    planCoverage = 1U << 7,
    batchCapacity = 1U << 8,
    pilotCapacity = 1U << 9
};

inline constexpr uint32_t kMlBasedRoutingPlanCount = 4;
inline constexpr uint32_t kMlBasedRoutingMaxLayers = 2;
inline constexpr uint32_t kMlBasedRoutingRxAntennas = 4;
inline constexpr uint32_t kMlBasedRoutingMaxDmrsOccasions = 2;
inline constexpr uint32_t kMlBasedRoutingPilotsPerPrb = 6;
inline constexpr uint32_t kMlBasedRoutingFrequencyAlignment = 64;
/// Nominal half-margin for the default routing budget (26 rows total).
/// Whole-PRB-aligned placement can split that budget unevenly: 1638 -> 1664 gives 12 left and 14 right.
inline constexpr uint32_t kMlBasedRoutingEdgeMargin = 13;

/**
 * Largest allocation routed by the default margin rule: the plan's PRB ceiling, limited to reserve
 * at least 2 * kMlBasedRoutingEdgeMargin rows of total replicated context in its 64-aligned extent.
 * Placement rounds the left pad down to a whole-PRB boundary; 13 rows per side is not guaranteed.
 * A band that fills its plan exactly (e.g. 32 PRB in 192 rows) has no edge context and is estimated ~5 dB worse.
 * @param[in] planMaxPrb Physical PRB ceiling of the plan.
 * @return Routing ceiling that reserves the total edge-context budget without exceeding planMaxPrb.
 */
[[nodiscard]] constexpr uint32_t mlBasedPlanRoutingMaxPrb(const uint32_t planMaxPrb) noexcept
{
    const uint32_t rows = planMaxPrb * kMlBasedRoutingPilotsPerPrb;
    const uint32_t extent = (rows + kMlBasedRoutingFrequencyAlignment - 1U)
                          / kMlBasedRoutingFrequencyAlignment * kMlBasedRoutingFrequencyAlignment;
    const uint32_t withMargin = (extent - 2U * kMlBasedRoutingEdgeMargin) / kMlBasedRoutingPilotsPerPrb;
    return withMargin < planMaxPrb ? withMargin : planMaxPrb;
}
/**
 * Effective routing ceiling of a plan, using a valid configured override or the default margin rule.
 * @param[in] planMaxPrb Physical PRB ceiling of the plan.
 * @param[in] overridePrb Requested routing ceiling; zero or a value above planMaxPrb selects the default.
 * @return Configured routing ceiling when valid, otherwise the default total-context rule.
 */
[[nodiscard]] constexpr uint32_t mlBasedPlanRoutingMaxPrb(const uint32_t planMaxPrb, const uint32_t overridePrb) noexcept
{
    return overridePrb != 0U && overridePrb <= planMaxPrb ? overridePrb : mlBasedPlanRoutingMaxPrb(planMaxPrb);
}
inline constexpr std::array<std::string_view, 10> kMlBasedFallbackReasonNames{
    "layers", "rx_antennas", "dmrs_occasions", "double_symbol_dmrs", "waveform",
    "per_prg", "tensor_type", "plan_coverage", "batch_capacity", "pilot_capacity"};

/** Policy input after conventional-input validation; no device pointers are needed. */
struct MlBasedRoutingInput final {
    uint32_t layers{};
    uint32_t rxAntennas{};
    uint32_t prbs{};
    uint32_t dmrsOccasions{};
    uint32_t dmrsMaxLen{};
    bool dftSOfdm{};
    bool perPrg{};
    bool fp32Tensors{true};
};

/** Number of model samples (one layer at one DMRS occasion). */
using SampleCount = fluent::NamedType<uint32_t, struct SampleCountTag>;
/** Number of pilot values summed over admitted layer/DMRS-occasion samples. */
using PilotCount = fluent::NamedType<uint32_t, struct PilotCountTag>;

static_assert(!std::is_same_v<SampleCount, PilotCount>);
static_assert(!std::is_convertible_v<SampleCount, PilotCount>);
static_assert(!std::is_convertible_v<PilotCount, SampleCount>);
static_assert(std::is_trivially_copyable_v<SampleCount>);
static_assert(std::is_trivially_copyable_v<PilotCount>);

/** Value-owned routing decision and occupancy immediately before this group. */
struct MlBasedGroupRoute final {
    uint32_t reasons{};
    std::optional<uint32_t> plan{};
    SampleCount admittedSamples{0};
    PilotCount admittedPilots{0};

    /**
     * @brief Check whether the validated group was admitted to ML as a whole.
     * @return True when no fallback reason was recorded; false otherwise.
     * @pre This decision was produced by routeMlBasedGroup() for validated metadata.
     * @note Reads only this decision; concurrent reads are safe without mutation.
     */
    [[nodiscard]] constexpr bool usesMl() const noexcept { return reasons == 0; }
};

/** ML occupancy and capacities; fallback groups consume neither quantity. */
struct MlBasedAdmission final {
    SampleCount samples{0};
    PilotCount pilots{0};
    SampleCount sampleCapacity{0};
    PilotCount pilotCapacity{0};
};

/**
 * @brief Select whole-group ML admission or conventional MMSE fallback.
 * @param[in] input Conventionally validated metadata (1..8 layers, 1..273 PRBs,
 * positive receive-antenna and DMRS-occasion counts, DMRS maximum length 1 or 2).
 * @param[in] planMaxPrb Model plan ceilings in ascending order; first covering plan wins.
 * @param[in] routingOverride Optional per-plan routing ceilings (0 = default margin rule).
 * @param[in] admission Current ML occupancy and corresponding capacities; overfull
 * occupancy is rejected without unsigned subtraction underflow.
 * @return Value-owned decision with all applicable fallback reasons, the covering
 * plan if any (even for fallback), and the unchanged pre-group admission counts.
 * Capacity reasons are evaluated only for otherwise ML-compatible groups.
 * @note Does not validate malformed conventional metadata or update admission.
 * The caller increments occupancy only for a decision whose usesMl() is true.
 * Pure, allocation-free host policy: no CUDA/cuPHY initialization or retained
 * references, and independent calls may run concurrently.
 */
[[nodiscard]] constexpr MlBasedGroupRoute routeMlBasedGroup(
    const MlBasedRoutingInput& input,
    const std::array<uint32_t, kMlBasedRoutingPlanCount>& planMaxPrb,
    const MlBasedAdmission& admission,
    const std::array<uint32_t, kMlBasedRoutingPlanCount>& routingOverride = {}) noexcept
{
    MlBasedGroupRoute route{};
    route.admittedSamples = admission.samples;
    route.admittedPilots = admission.pilots;
    const auto add = [&route](const bool predicate, const MlBasedFallbackReason reason) {
        if (predicate) {
            route.reasons |= static_cast<uint32_t>(reason);
        }
    };
    add(input.layers > kMlBasedRoutingMaxLayers, MlBasedFallbackReason::layers);
    add(input.rxAntennas != kMlBasedRoutingRxAntennas, MlBasedFallbackReason::rxAntennas);
    add(input.dmrsOccasions > kMlBasedRoutingMaxDmrsOccasions, MlBasedFallbackReason::dmrsOccasions);
    add(input.dmrsMaxLen != 1, MlBasedFallbackReason::doubleSymbolDmrs);
    add(input.dftSOfdm, MlBasedFallbackReason::waveform);
    add(input.perPrg, MlBasedFallbackReason::perPrg);
    add(!input.fp32Tensors, MlBasedFallbackReason::tensorType);
    for (uint32_t plan = 0; plan < planMaxPrb.size(); ++plan) {
        if (input.prbs <= mlBasedPlanRoutingMaxPrb(planMaxPrb[plan], routingOverride[plan])) {
            route.plan = plan;
            break;
        }
    }
    add(!route.plan.has_value(), MlBasedFallbackReason::planCoverage);
    // Capacity is a separate reason, applicable only to otherwise eligible groups.
    if (route.usesMl()) {
        const uint32_t samples = input.layers * input.dmrsOccasions;
        add(admission.samples.get() > admission.sampleCapacity.get()
                || samples > admission.sampleCapacity.get() - admission.samples.get(),
            MlBasedFallbackReason::batchCapacity);
        add(admission.pilots.get() > admission.pilotCapacity.get()
                || input.prbs * kMlBasedRoutingPilotsPerPrb * samples > admission.pilotCapacity.get() - admission.pilots.get(),
            MlBasedFallbackReason::pilotCapacity);
    }
    return route;
}

} // namespace ch_est

#endif // CUPHY_ML_CHEST_ROUTING_HPP
