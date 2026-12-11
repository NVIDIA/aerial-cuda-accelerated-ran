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

#ifndef RU_EMULATOR_MLBF_MI_HPP_INCLUDED_
#define RU_EMULATOR_MLBF_MI_HPP_INCLUDED_

#include <array>
#include <atomic>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include <NamedType/named_type.hpp>
#include <tl/expected.hpp>

namespace ru::mlbf {

using Complex = std::complex<double>;
inline constexpr double MAX_LOSS_PCT = 1.0;

/// Internal bounds for the supported DL BFW tensors, not a prescribed UE topology.
inline constexpr std::size_t MAX_LAYERS = 32;
inline constexpr std::size_t MAX_ANTENNAS = 64;
inline constexpr std::size_t MAX_PRGS = 273;
inline constexpr std::size_t MAX_RANK = 4;

using SlotEpoch = fluent::NamedType<uint64_t, struct SlotEpochTag>;
using RadioCycleSlots = fluent::NamedType<std::size_t, struct RadioCycleSlotsTag>;
using PatternSlot = fluent::NamedType<std::size_t, struct PatternSlotTag>;
using GroupIndex = fluent::NamedType<std::size_t, struct GroupIndexTag>;
using LayerIndex = fluent::NamedType<std::size_t, struct LayerIndexTag>;
using PrgIndex = fluent::NamedType<std::size_t, struct PrgIndexTag>;

/// Distinct index spaces for one SE11 delivery.
struct BundleLocation final {
    SlotEpoch slot{0};
    PatternSlot pattern_slot{0};
    GroupIndex group{0};
    LayerIndex layer{0};
    PrgIndex first_prg{0};
};

enum class Error {
    invalid_dimensions,
    nonfinite_weights,
    nonfinite_power,
    invalid_covariance,
    nonfinite_mi,
    invalid_comparison,
    invalid_bfp9,
    invalid_location,
    stale_slot,
    conflicting_duplicate,
    queue_full,
    scorer_stopped,
    ingress_contended
};
inline constexpr std::size_t ERROR_COUNT = static_cast<std::size_t>(Error::ingress_contended) + 1;

/// @brief Allocation-free diagnostic name. @param[in] error Failure code. @return Static text.
[[nodiscard]] std::string_view error_name(Error error) noexcept;

/// Startup input; both tensors use [PRG][layer][gNB antenna], with UE layers contiguous.
struct ReferenceData final {
    std::size_t antennas{};
    std::size_t prgs{};
    std::vector<std::size_t> ranks;
    double beta{};
    std::vector<Complex> channel;
};

/// Immutable, validated reference. Safe for concurrent scoring; views live as long as this object.
class Reference final {
public:
    /// @brief Validate topology/tensors and cache reference MI during startup.
    /// @param[in] data Owned channel and topology. @param[in] weights Uncompressed ML reference.
    /// @throws std::runtime_error Invalid reference. No incomplete object escapes.
    Reference(ReferenceData data, std::span<const Complex> weights);
    Reference(const Reference &) = default;
    Reference(Reference &&) noexcept = default;
    Reference &operator=(const Reference &) = delete;
    Reference &operator=(Reference &&) = delete;
    ~Reference() = default;

    /// @brief Topology bound for decoding. @return Number of gNB antennas.
    [[nodiscard]] std::size_t antennas() const noexcept { return data_.antennas; }
    /// @brief Allocation bound for assembly. @return Number of PRGs.
    [[nodiscard]] std::size_t prgs() const noexcept { return data_.prgs; }
    /// @brief Total UE rank. @return Number of contiguous layers.
    [[nodiscard]] std::size_t layers() const noexcept { return layers_; }
    /// @brief Reference identity. @return Number of UEs.
    [[nodiscard]] std::size_t ues() const noexcept { return data_.ranks.size(); }
    /// @brief Tensor storage bound. @return Total complex samples.
    [[nodiscard]] std::size_t samples() const noexcept { return data_.channel.size(); }
    /// @brief BFP compression scale. @return Positive beta.
    [[nodiscard]] double beta() const noexcept { return data_.beta; }
    /// @brief Cached reference quality. @return Positive finite mean MI.
    [[nodiscard]] double mi() const noexcept { return mi_; }

    /// @brief H^T V, unit power per PRG and unit noise; FP64, no allocation or exceptions.
    /// @param[in] weights Received weights. @return MI or a typed numerical/dimension error.
    [[nodiscard]] tl::expected<double, Error>
    mutual_information(std::span<const Complex> weights) const noexcept;

private:
    ReferenceData data_;
    std::size_t layers_{};
    double mi_{};
};

/// @brief Signed percentage MI loss; improvements produce negative loss.
/// @param[in] reference_mi Positive finite reference MI.
/// @param[in] received_mi Nonnegative finite received MI.
/// @return Loss or invalid_comparison for invalid inputs; passes() rejects nonfinite loss.
[[nodiscard]] tl::expected<double, Error>
loss_percent(double reference_mi, double received_mi) noexcept;
/// @brief Apply the inclusive one-percent loss limit; gains pass.
/// @param[in] loss Signed percentage loss. @return False for nonfinite or excessive loss.
[[nodiscard]] bool passes(double loss) noexcept;

/// @brief Decode one network-order BFP9 IQ vector without allocating.
/// @param[in] packed Mantissas only, excluding exponent and beam ID.
/// @param[in] exponent BFP exponent in [0, 15].
/// @param[in] beta Positive finite TV compression scale.
/// @param[out] output One complex sample per antenna; packed must contain exactly
/// 18 bits per output element.
/// @return Success or invalid_bfp9 for invalid dimensions, exponent or scale.
[[nodiscard]] tl::expected<void, Error> decode_bfp9(
        std::span<const uint8_t> packed,
        uint8_t exponent,
        double beta,
        std::span<Complex> output) noexcept;

struct Summary final {
    uint64_t first_slot{}; //!< First observed absolute slot epoch, not a wrapping SFN.
    uint64_t last_slot{};  //!< Last observed absolute slot epoch.
    uint64_t expected{}; //!< Scheduled BFW groups in the observed slot window.
    uint64_t completed{}; //!< Completed BFW groups, including failed groups.
    uint64_t failed{}; //!< Completed groups failing numerical validation.
    uint64_t missing{}; //!< Expected groups not completed.
    uint64_t errors{}; //!< Ingress, assembly, scoring or subscriber errors.
    uint64_t duplicates{}; //!< Identical repeated bundles.
    double worst_loss_pct{}; //!< Largest signed group loss, in percent.
    uint64_t scoring_ns{}; //!< Total group-scoring time, in nanoseconds.
    uint64_t max_scoring_ns{}; //!< Maximum group-scoring time, in nanoseconds.
    uint64_t mi_evaluations{}; //!< Groups requiring a fresh MI evaluation.
    uint64_t cache_hits{}; //!< Groups reusing an exact packed-weight score.
};

/// Outcomes count complete slots, unlike Summary's group counts.
enum class Result { pending, good_slot, bad_slot };

/// Per-cell bounded assembly, owned by one scoring thread. References outlive this object.
/// observe() and reject() support concurrent producers; consume() has one scoring owner.
/// summary() requires quiescent ingress/scoring. The background facade closes ingress and joins
/// its worker before reading the final summary.
/// Slot keys are extended radio slot timestamps, never wrapping SFN/slot values.
class Validator final {
public:
    using Schedule = std::vector<std::vector<const Reference *>>;
    /// @brief Preallocate assembly and enforce a wrap-compatible schedule.
    /// @param[in] radio_cycle_slots Slots in the configured 8-bit radio-frame cycle.
    /// @param[in] schedule Pattern slots containing borrowed group references, in wire order.
    /// @pre References outlive this object.
    /// @throws std::runtime_error Empty/no-group schedule, invalid references, zero cycle,
    /// or a launch period that does not divide the radio cycle. Allocation can also fail.
    Validator(RadioCycleSlots radio_cycle_slots, Schedule schedule);
    /// @brief Preallocation bound for ingress. @return Largest scheduled layer's wire size.
    [[nodiscard]] std::size_t max_delivery_bytes() const noexcept { return max_delivery_bytes_; }
    /// @brief Extend coverage without queueing or locking; safe during background scoring.
    /// @param[in] slot Epoch. @param[in] pattern_slot Launch position.
    /// @return Success or a counted pattern error.
    [[nodiscard]] tl::expected<void, Error>
    observe(SlotEpoch slot, PatternSlot pattern_slot) noexcept;
    /// @brief Count any ingress, assembly or scoring failure; safe from producer threads.
    void reject() noexcept { errors_.fetch_add(1, std::memory_order_relaxed); }
    /// @brief Assemble/scoring core; run on the background worker, not on the deadline path.
    /// @param[in] location Distinct index spaces. @param[in] bundles Exponent + beam ID + BFP9 IQ.
    /// @return Slot outcome or an allocation-free error, also counted in the summary.
    [[nodiscard]] tl::expected<Result, Error>
    consume(BundleLocation location, std::span<const uint8_t> bundles) noexcept;
    /// @brief Snapshot group coverage over the observed absolute-slot window.
    /// @pre Ingress and scoring are quiescent; call on their owner/control thread.
    /// @return Totals including missing groups; an unobserved run has zero expected groups.
    [[nodiscard]] Summary summary() const noexcept;

private:
    struct GroupState final {
        std::vector<uint8_t> packed;
        std::vector<uint8_t> seen;
        std::size_t count{};
        bool done{};
        bool failed{};
    };
    struct SlotState final {
        uint64_t generation{};
        bool used{};
        bool reported{};
        std::vector<GroupState> groups;
    };
    struct CachedScore final {
        const Reference *reference{};
        std::vector<uint8_t> packed;
        std::optional<tl::expected<double, Error>> loss;
    };
    // Eight in-flight slots; overwritten incomplete slots remain missing in coverage.
    static constexpr std::size_t RING_SIZE = 8;
    [[nodiscard]] tl::expected<double, Error>
    score_group(const Reference &reference, std::span<const uint8_t> packed) noexcept;
    Schedule schedule_;
    std::size_t max_delivery_bytes_{};
    std::array<SlotState, RING_SIZE> ring_;
    std::vector<Complex> weights_;
    std::vector<CachedScore> cache_;
    // The sole coverage window includes observation-only slots and rejected deliveries.
    std::atomic<uint64_t> first_{std::numeric_limits<uint64_t>::max()};
    std::atomic<uint64_t> last_{};
    // Encoded optional phase: 0 = unobserved, otherwise phase + 1.
    std::atomic<std::size_t> phase_plus_one_{};
    std::atomic<uint64_t> errors_{};
    // Only consumed deliveries retire assembly slots; ingress can run ahead of the scorer.
    uint64_t latest_consumed_{};
    Summary totals_;
};

} // namespace ru::mlbf
#endif
