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

#ifndef RU_EMULATOR_MLBF_MI_INGRESS_HPP_INCLUDED_
#define RU_EMULATOR_MLBF_MI_INGRESS_HPP_INCLUDED_

#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

#include "mlbf_mi_worker.hpp"

namespace ru::mlbf {

/// Coefficient policy retains its per-fragment reference cursor.
struct BfwCoefficientValidation final {
    static constexpr bool USES_MI = false;
    uint8_t *tv_bundle_ptr{}; //!< Current legacy reference bundle.
};

/// MI policy has no legacy coefficient-buffer state.
struct BfwMiValidation final {
    static constexpr bool USES_MI = true;
};

/// SE11 forms that retain legacy validation when MI is selected.
enum class LegacyPayloadKind { static_coefficients, beam_ids };

/// @brief Dispatch legacy SE11 validation without changing either callback's behavior.
/// @tparam Validation Production coefficient or MI policy.
/// @param[in] disabled SE11 disableBFWs flag. @param[in] uncompressed NO_COMPRESSION.
/// @param[in] check Bounds/rejection callback, invoked only for legacy payloads in MI mode.
/// @param[in] static_coefficients Existing static-coefficient validator.
/// @param[in] beam_ids Existing beam-ID recorder.
/// @return True if handled (including rejection); false continues dynamic validation.
template <typename Validation, typename Check, typename Static, typename BeamIds>
[[nodiscard]] bool dispatch_legacy_payload(
        bool disabled, bool uncompressed, Check &&check,
        Static &&static_coefficients, BeamIds &&beam_ids) {
    if (!disabled && !uncompressed) {
        return false;
    }
    const auto kind = disabled ? LegacyPayloadKind::beam_ids
                               : LegacyPayloadKind::static_coefficients;
    if constexpr (Validation::USES_MI) {
        if (!check(kind)) {
            return true;
        }
    }
    if (disabled) {
        beam_ids();
    } else {
        static_coefficients();
    }
    return true;
}

/// @brief Check the opt-in RU prerequisites; disabled MI imposes no new requirements.
/// @param[in] requested MI selected. @param[in] mmimo mMIMO enabled.
/// @param[in] dl DL enabled. @param[in] pdsch_validation PDSCH validation enabled.
/// @param[in] scheduled_bfw At least one DL BFW TV is scheduled.
/// @return Whether this combination can be applied before starting traffic.
[[nodiscard]] inline bool valid_configuration(
        bool requested, bool mmimo, bool dl, bool pdsch_validation, bool scheduled_bfw) noexcept {
    return !requested || (mmimo && dl && pdsch_validation && scheduled_bfw);
}

/// @brief Bound a branch-specific SE11 payload before reading it.
/// @param[in] extent Declared extension bytes. @param[in] offset Payload offset.
/// @param[in] bytes Required payload bytes.
/// @return False for an offset beyond the extension or a truncated payload.
[[nodiscard]] inline bool
payload_fits(std::size_t extent, std::size_t offset, std::size_t bytes) noexcept {
    return offset <= extent && bytes <= extent - offset;
}

/// @brief Check SE11 location before dividing or indexing the launch pattern.
/// @param[in] bundle_prbs numBundPrb. @param[in] slot Launch position.
/// @param[in] period Launch-pattern length. @return Whether both fields are valid.
[[nodiscard]] inline bool
valid_section(unsigned bundle_prbs, std::size_t slot, std::size_t period) noexcept {
    return bundle_prbs != 0 && slot < period;
}

/// @brief Bound a translated flow before any per-flow indexing or bit shift.
/// @param[in] recognized eAxC belongs to this cell. @param[in] index Translated flow.
/// @param[in] count Flow-table size. @return Whether the flow is safe to use.
[[nodiscard]] inline bool valid_flow(bool recognized, int index, std::size_t count) noexcept {
    return recognized && index >= 0 && static_cast<std::size_t>(index) < count;
}

/// @brief Reject an unsafe flow before any per-flow access under either policy.
/// @tparam Validation Production coefficient or MI policy.
/// @param[out] section_status Set to -1 on rejection.
/// @param[in] recognized eAxC belongs to this cell. @param[in] index Translated flow.
/// @param[in] count Flow-table size.
/// @param[in] reject_mi Nonthrowing MI rejection callback; never invoked in coefficient mode.
/// @return Whether the flow can safely index the table and its port mask.
template <typename Validation, typename Reject>
[[nodiscard]] bool require_flow(int &section_status, bool recognized, int index,
                                std::size_t count, Reject &&reject_mi) noexcept {
    if (valid_flow(recognized, index, count)) {
        return true;
    }
    section_status = -1;
    if constexpr (Validation::USES_MI) {
        reject_mi();
    }
    return false;
}

/// @brief Apply a packet contract and propagate rejection to both RU and MI results.
/// @param[in,out] validator Cell validator. @param[out] section_status Set to -1 on failure.
/// @param[in] valid Contract result.
/// @return The contract result; a failed contract is counted exactly once here.
[[nodiscard]] inline bool
require_ingress(BackgroundValidator &validator, int &section_status, bool valid) noexcept {
    if (!valid) {
        validator.reject();
        section_status = -1;
    }
    return valid;
}

/// @brief Invalidate all cells served by a C-plane worker that exits exceptionally.
/// @param[in] cells The failed worker's cell validators, initialized before traffic.
/// Producer-thread safe; no parsing/observation is required to retain this failure.
inline void
reject_worker_cells(std::span<const std::unique_ptr<BackgroundValidator>> cells) noexcept {
    for (const auto &cell : cells) {
        cell->reject();
    }
}

/// Startup group-to-flow mapping. Allocation ranges are half-open PRB intervals.
struct GroupMapping final {
    uint64_t flows{};     //!< Scheduled PDSCH flow mask.
    std::size_t layers{}; //!< Reference layers, one per selected flow.
    int start_prb{};      //!< Nonnegative allocation origin.
    int prbs{};           //!< Positive allocation length.
};

/// @brief Check one scheduled group against earlier groups in the same slot.
/// @param[in] group Candidate mapping. @param[in] previous Already selected mappings.
/// @return False for missing/mismatched flows or overlapping PRB allocations.
[[nodiscard]] inline bool
valid_group_mapping(GroupMapping group, std::span<const GroupMapping> previous) noexcept {
    if (group.start_prb < 0 || group.prbs <= 0 || group.flows == 0 ||
        static_cast<std::size_t>(std::popcount(group.flows)) != group.layers) {
        return false;
    }
    for (const auto &other : previous) {
        if (group.start_prb < int64_t{other.start_prb} + other.prbs &&
            other.start_prb < int64_t{group.start_prb} + group.prbs) {
            return false;
        }
    }
    return true;
}

/// Dynamic BFP9 wire metadata translated by the RU's SE11 parser.
struct DeliveryShape final {
    int layer{};             //!< Resolved PDSCH flow-to-layer index.
    std::size_t first_prg{}; //!< Group-relative PRG origin.
    std::size_t prgs{};      //!< Bundles carried by this fragment.
    unsigned iq_bits{};      //!< Wire IQ width.
    bool bfp{};              //!< Wire compression method is block floating point.
    unsigned bundle_prbs{};  //!< Wire numBundPrb, capped at 255.
    unsigned group_prbs{};   //!< TV's BFW PRG size.
    unsigned prb_offset{};   //!< Section start relative to the group's PRB origin.
};

/// @brief Check dynamic wire dimensions and flow/PRG mapping before reading bundles.
/// @param[in] reference Selected group reference. @param[in] shape Translated wire metadata.
/// @return Whether every bundle belongs to a supported layer and allocated PRG.
[[nodiscard]] inline bool valid_delivery(const Reference &reference, DeliveryShape shape) noexcept {
    return shape.layer >= 0 && static_cast<std::size_t>(shape.layer) < reference.layers() &&
           shape.first_prg < reference.prgs() && shape.prgs > 0 &&
           shape.prgs <= reference.prgs() - shape.first_prg && shape.iq_bits == 9 && shape.bfp &&
           shape.group_prbs != 0 &&
           (shape.bundle_prbs == shape.group_prbs ||
            (shape.bundle_prbs == 255 && shape.group_prbs >= 255)) &&
           shape.prb_offset % shape.group_prbs == 0;
}

} // namespace ru::mlbf
#endif
