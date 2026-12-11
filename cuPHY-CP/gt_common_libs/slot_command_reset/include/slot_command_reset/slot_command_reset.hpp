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

/**
 * @file slot_command_reset.hpp
 * @brief Occupancy-aware slot-command reset.
 *
 * Legacy @c reset() memsets each channel's whole parameter block, whose size is
 * driven by worst-case capacity (MAX_*_PER_TTI) rather than by what a slot
 * actually used. The @c reset_active() overloads here clear only the ranges the
 * occupancy counters report as live, then zero the counters.
 *
 * Every overload validates its occupancy counters and internal pointer wiring
 * before touching memory. On a failed check it falls back to the legacy
 * @c reset() for that object and reports @c slot_reset_error::corrupt_occupancy,
 * so a corrupt slot command degrades to the old behaviour instead of walking out
 * of bounds. Callers get a @c tl::expected and decide whether to log.
 *
 * @note This header ships in its own @c slot_command_reset target rather than in
 *       @c slot_command. That library's header is pulled into CUDA translation
 *       units (via aerial-fh-driver/api.hpp) which nvcc compiles as C++17, while
 *       the code below needs C++20 (@c std::span, @c std::cmp_greater,
 *       @c consteval, requires-expressions). Link @c slot_command_reset only from
 *       C++20 targets; nothing in the CUDA build needs @c reset_active(). Keep it
 *       that way -- moving these definitions back into @c slot_command.hpp breaks
 *       every @c .cu that transitively includes it.
 *
 * @note Validate-and-quarantine (this file) was chosen deliberately over a simpler
 *       clamp-and-continue design (clamp each counter to its capacity, unconditionally
 *       re-wire pointers, zero the counters -- no @c slot_reset_error, no
 *       @c tl::expected, no legacy-reset fallback). Clamping is also memory-safe, but
 *       gives up three things this design keeps: (1) cross-field incoherence detection
 *       -- e.g. that the sum of every @c group.nUes equals @c nUes, or that a group's
 *       pointer wiring targets its exact expected address -- clamping follows each
 *       field independently and can settle into a state none of the writers ever
 *       intended; (2) the quarantine wipe -- one proven-corrupt field here triggers a
 *       full legacy @c reset() of the *whole* object, including fields with no counter
 *       or check of their own, where clamping would leave those untouched;
 *       (3) corruption telemetry -- @c corrupt_occupancy plus the caller's
 *       @c NVLOGE_FMT turns an upstream bug into a visible event, where clamping is
 *       silent by construction. The tradeoff is the machinery in this file (the error
 *       type, the fallback, the validation before every overload) versus none of it;
 *       that cost buys back detection and visibility that clamp-and-continue cannot.
 */

#if !defined(SLOT_COMMAND_RESET_HPP_INCLUDED_)
#define SLOT_COMMAND_RESET_HPP_INCLUDED_

#if !defined(__cplusplus) || __cplusplus < 202002L
#error "slot_command_reset.hpp requires C++20. Link the slot_command_reset target from a C++20 target only; slot_command.hpp alone is C++17-clean."
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>

#include <NamedType/named_type.hpp>
#include <tl/expected.hpp>
#include <wise_enum/wise_enum.h>

#include "aerial/casts/casts.hpp"
#include "slot_command/slot_command.hpp"

namespace slot_command_api
{

/**
 * Reason an occupancy-aware reset could not be completed. Defined via
 * @c WISE_ENUM_CLASS so callers can recover the enumerator name with
 * @c wise_enum::to_string for logging, without a parallel stringification table.
 */
WISE_ENUM_CLASS((slot_reset_error, std::uint8_t),
    /// An occupancy counter or pointer failed validation; legacy reset was applied instead.
    corrupt_occupancy,
    /// A channel in the active list has no reset trait.
    unknown_channel);

/// Result of an occupancy-aware reset. The reset always leaves the object usable.
using slot_reset_result = tl::expected<void, slot_reset_error>;

/// Implementation details of reset_active(); not part of the public API.
namespace detail
{

/**
 * @brief Zero the live prefix of a parameter array.
 *
 * Clears all bytes, matching what legacy @c reset() does to these same cuphy
 * parameter structs. Value-initializing instead would apply default member
 * initializers rather than zeroing, which is not the same post-reset state.
 *
 * @param[in,out] values  Live range to clear; may be empty.
 */
template <typename T, std::size_t Extent>
void clear_live_range(const std::span<T, Extent> values) noexcept
{
    static_assert(std::is_trivially_copyable_v<T>);
    if (!values.empty())
    {
        // Some cuphy parameter structs are trivially copyable but not trivially
        // default-constructible; the void* cast states that raw byte clearing is
        // intended (-Wclass-memaccess).
        std::memset(static_cast<void*>(values.data()), 0, values.size_bytes());
    }
}

/**
 * @brief Keep the first error seen while resetting a sequence of channels.
 *
 * @param[in,out] status  Aggregate status, unchanged once it holds an error.
 * @param[in]     next    Result of the most recent reset.
 */
inline void take_first_error(slot_reset_result& status, slot_reset_result next) noexcept
{
    if (!next && status.has_value())
    {
        status = next;
    }
}

/// Whether a params object's occupancy counters and pointer wiring passed validation.
using OccupancyUsable = fluent::NamedType<bool, struct OccupancyUsableTag>;

/**
 * @brief Gate an occupancy-based reset on its validation result.
 *
 * @param[in]     occupancy_usable  Result of the caller's occupancy checks.
 * @param[in,out] params            Object to fall back on when validation fails.
 *
 * @return Empty result when the caller may proceed with the occupancy-based
 *         path; @c corrupt_occupancy after applying the legacy reset otherwise.
 */
template <typename Params>
[[nodiscard]] slot_reset_result occupancy_or_legacy_reset(
    const OccupancyUsable occupancy_usable, Params& params) noexcept
{
    if (occupancy_usable.get())
    {
        return {};
    }
    params.reset();
    return tl::unexpected(slot_reset_error::corrupt_occupancy);
}

/**
 * @brief Test whether a cached pointer still addresses an element of a live range.
 *
 * Guards against a stale @c pCellPrm surviving into the next slot: the pointer
 * must land inside the live range and on an element boundary.
 *
 * @param[in] pointer  Pointer to validate; may be null.
 * @param[in] values   Live range it is expected to point into.
 */
template <typename T, std::size_t Extent>
[[nodiscard]] bool points_into_live_range(
    const T* const pointer, const std::span<T, Extent> values) noexcept
{
    if ((pointer == nullptr) || values.empty())
    {
        return false;
    }
    const auto* const address =
        aerial::casts::assume_cast<const std::uint8_t>(pointer);
    const auto* const begin =
        aerial::casts::assume_cast<const std::uint8_t>(values.data());
    const auto* const end = begin + values.size_bytes();
    // Comparing unrelated pointers is unspecified; std::less/greater_equal are
    // required to give a total order over pointers.
    if (!std::greater_equal<const std::uint8_t*>{}(address, begin) ||
        !std::less<const std::uint8_t*>{}(address, end))
    {
        return false;
    }
    // address and begin may not point into the same array (that is exactly what
    // this function is checking), so raw pointer subtraction is not well-defined
    // here; subtract as integers instead. bit_cast, not reinterpret_cast, per
    // the project's value-reinterpretation guidance. Non-negative because
    // address is at or past begin.
    const auto offset =
        std::bit_cast<std::uintptr_t>(address) - std::bit_cast<std::uintptr_t>(begin);
    return (offset % sizeof(T)) == 0U;
}

} // namespace detail

/**
 * @brief Clear the live PUSCH parameters for the slot.
 *
 * @param[in,out] params  PUSCH parameters to reset.
 * @return Empty result on success; @c corrupt_occupancy if occupancy validation
 *         failed. Either way, @p params is left usable -- on failure the legacy
 *         @c reset() has already been applied.
 */
[[nodiscard]] slot_reset_result reset_active(pusch_params& params) noexcept;

/**
 * @brief Clear the live PDSCH parameters for the slot.
 *
 * @param[in,out] params  PDSCH parameters to reset.
 * @return Empty result on success; @c corrupt_occupancy if occupancy validation
 *         failed. Either way, @p params is left usable -- on failure the legacy
 *         @c reset() has already been applied.
 */
[[nodiscard]] slot_reset_result reset_active(pdsch_params& params) noexcept;

/**
 * @brief Clear the live SRS parameters for the slot.
 *
 * @param[in,out] params  SRS parameters to reset.
 * @return Empty result on success; @c corrupt_occupancy if occupancy validation
 *         failed. Either way, @p params is left usable -- on failure the legacy
 *         @c reset() has already been applied.
 */
[[nodiscard]] slot_reset_result reset_active(srs_params& params) noexcept;

/**
 * @brief Clear the live BFW parameters for the slot.
 *
 * @param[in,out] params  BFW parameters to reset.
 * @return Empty result on success; @c corrupt_occupancy if occupancy validation
 *         failed. Either way, @p params is left usable -- on failure the legacy
 *         @c reset() has already been applied.
 */
[[nodiscard]] slot_reset_result reset_active(bfw_params& params) noexcept;

/// Implementation details of reset_active(csirs_params&); not part of the public API.
namespace detail
{

/// CSI-RS @c reMap packing used by occupancy reset: @c symbol * MAX_N_PRBS_SUPPORTED + prb.
inline constexpr std::size_t CSIRS_REMAP_PRBS_PER_SYMBOL =
    static_cast<std::size_t>(MAX_N_PRBS_SUPPORTED);
inline constexpr std::size_t CSIRS_REMAP_SYMBOLS =
    static_cast<std::size_t>(OFDM_SYMBOLS_PER_SLOT);

/**
 * @brief Check whether csirs_params' occupancy counters are safe to trust.
 *
 * Validates every counter and cell index that @c reset_active(csirs_params&)
 * later uses to bound its clears, so a corrupt slot command is caught here
 * rather than walking out of bounds downstream.
 *
 * @param[in] params  CSI-RS parameters to validate.
 * @return @c true when every occupancy counter and every entry in
 *         @c cell_index_list is within its backing array's bounds;
 *         @c false otherwise, in which case the caller must fall back to a
 *         legacy reset instead of using these counters to bound a clear.
 */
[[nodiscard]] bool csirs_occupancy_usable(const csirs_params& params) noexcept;

/**
 * @brief Clear the live occupancy headers of pcAndBf, not its beam-index payload.
 *
 * Option 1: consumers honor @c num_prgs; do not wipe @c pm_idx_and_beam_idx.
 *
 * @param[in,out] params  CSI-RS parameters whose pcAndBf/static_bfwCoeff_mem_info
 *                         live prefix (bounded by numPcBf) is cleared.
 */
void clear_csirs_pc_and_bf_headers(csirs_params& params) noexcept;

/**
 * @brief Compute the union PRB window actually used by the live RRC configs.
 *
 * Inclusive-exclusive PRB window from live RRC params; full BWP if empty or invalid.
 *
 * @param[in] params  CSI-RS parameters to inspect; only the live prefix of
 *                     @c csirsList (bounded by @c nCsirsRrcDynPrm) is read.
 * @return {rb_begin, rb_end} identifying the narrowest PRB range covering
 *         every live RRC config's [startRb, startRb+nRb); {0,
 *         CSIRS_REMAP_PRBS_PER_SYMBOL} (the full BWP) when no live config
 *         exists, or when any config's range is empty or out of bounds.
 */
[[nodiscard]] std::pair<std::size_t, std::size_t>
csirs_remap_rb_window(const csirs_params& params) noexcept;

/**
 * @brief Clear one cell's reMap row, narrowed to [rb_begin, rb_end) per symbol.
 *
 * @param[in,out] row       One cell's full reMap row (all symbols, all PRBs).
 * @param[in]     rb_begin  First live PRB index (inclusive), from csirs_remap_rb_window().
 * @param[in]     rb_end    Last live PRB index (exclusive), from csirs_remap_rb_window().
 */
void clear_csirs_remap_row(
    std::span<uint16_t> row, std::size_t rb_begin, std::size_t rb_end) noexcept;

/**
 * @brief Clear only the reMap rows/PRBs actually written this slot.
 *
 * Clears the cells listed in @c cell_index_list when non-empty (cells may be
 * non-contiguous, so this is narrower than a @c lastCell prefix); otherwise
 * falls back to the @c lastCell prefix. Within each row, only the live PRB
 * window from csirs_remap_rb_window() is cleared.
 *
 * @param[in,out] params  CSI-RS parameters whose reMap live rows are cleared.
 */
void clear_csirs_remap_active(csirs_params& params) noexcept;

} // namespace detail

/**
 * @brief Clear the live CSI-RS parameters for the slot.
 *
 * @c reMap: listed cells only when @c cell_index_list is non-empty (A), else
 * @c lastCell prefix; within a row, only the RRC PRB union at @c MAX_N_PRBS
 * stride (B). @c pcAndBf: occupancy headers only, not the beam-index payload.
 * Legacy @c csirs_params::reset() is unchanged.
 *
 * @param[in,out] params  CSI-RS parameters to reset.
 * @return Empty result on success; @c corrupt_occupancy if occupancy validation
 *         failed. Either way, @p params is left usable -- on failure the legacy
 *         @c reset() has already been applied.
 */
[[nodiscard]] slot_reset_result reset_active(csirs_params& params) noexcept;

/**
 * @brief Clear the live symbol/PRB ordering scratch for the slot.
 *
 * @param[in,out] info  Slot ordering info to reset.
 * @return Empty result on success; @c corrupt_occupancy if occupancy validation
 *         failed. Either way, @p info is left usable -- on failure the legacy
 *         @c reset() has already been applied.
 */
[[nodiscard]] slot_reset_result reset_active(slot_info_t& info) noexcept;

/**
 * @brief Clear the live per-cell slot parameters.
 *
 * Only @c sym_prb_info is cleared here, matching legacy @c phy_slot_params::reset()
 * (see its commented-out pusch/pdsch/etc. resets in slot_command.hpp). The
 * per-channel pusch/pdsch/pdcch_dl/pdcch_ul/pbch/pucch/prach/csi_rs/srs/bfw blocks owned by
 * @c cell_sub_command::params are never populated on the production FAPI path;
 * all real parsing writes into the shared cell_group_command-level params
 * instead. The only writer of cell_sub_command's own copies is the
 * l2adapter_standalone simulate driver (nv_simulate_phy_driver.cpp), so leaving
 * them unreset here does not leak stale data into the store-replay hot path.
 *
 * @param[in,out] params  Per-cell slot parameters to reset.
 * @return The result of resetting @c params.sym_prb_info, forwarded unchanged;
 *         see @c reset_active(slot_info_t&).
 */
[[nodiscard]] slot_reset_result reset_active(phy_slot_params& params) noexcept;

/**
 * @brief Clear the live parts of one cell sub-command.
 *
 * @param[in,out] command  Cell sub-command to reset.
 * @return Empty result on success; @c corrupt_occupancy if @p command's own
 *         channel-count check or the forwarded @c params reset failed. Either
 *         way, @p command is left usable -- on failure the legacy @c reset()
 *         has already been applied.
 */
[[nodiscard]] slot_reset_result reset_active(cell_sub_command& command) noexcept;

/**
 * @brief Highest index a producer may have written in a PM index cache.
 *
 * SSB appends at its own @c nPmPbch and scans only @c [0, nPmPbch), so its
 * per-channel counter is an exact bound. The PDCCH producer
 * (@c update_new_dci_pm) and the legacy CSI-RS producer
 * (@c scf_5g_slot_commands_pdsch_csirs.cpp @c update_cell_command) still append
 * at the deprecated cross-channel @c pm_group::nCacheEntries while storing
 * @c nIndex from their per-channel counter, and all three PDCCH/CSI-RS
 * producers scan the whole array with @c find_if. An entry can therefore sit
 * past the per-channel counter, and a stale one left there would be returned as
 * a cache hit in a later slot, pointing at a @c pdcch_list / @c csirs_list slot
 * that slot never populated. Take the high-water mark of both counters, clamped
 * to the cache, so the invalidated prefix covers every possible write while
 * still scaling with occupancy instead of capacity.
 *
 * @param[in] channel_count  Per-channel counter (@c nPmPdcch or @c nPmCsirs).
 * @param[in] shared_count   Cross-channel @c nCacheEntries.
 * @param[in] cache_size     Capacity of the cache being cleared.
 * @return Number of leading entries to invalidate.
 */
[[nodiscard]] inline std::size_t pm_cache_live_count(
    const std::uint16_t channel_count,
    const std::uint16_t shared_count,
    const std::size_t cache_size) noexcept
{
    return std::min(
        cache_size,
        std::max(
            static_cast<std::size_t>(channel_count),
            static_cast<std::size_t>(shared_count)));
}

/**
 * @brief Invalidate the live precoding-matrix cache entries.
 *
 * @param[in,out] weights  Precoding weight group to reset.
 * @return Empty result on success (including when @c weights.precoding_enabled
 *         is false, a no-op); @c corrupt_occupancy if occupancy validation
 *         failed. Either way, @p weights is left usable -- on failure the
 *         legacy @c reset() has already been applied.
 */
[[nodiscard]] slot_reset_result reset_active(pm_group& weights) noexcept;

/**
 * @brief Clear only the channels this cell-group command actually used.
 *
 * Resets each channel in the active list once, then the shared per-slot state.
 * A per-channel failure does not stop the sweep; the first error is returned so
 * the remaining channels are still cleared.
 *
 * @param[in,out] command  Cell-group command to reset.
 * @return Empty result when every channel reset cleanly; otherwise the first
 *         @c corrupt_occupancy or @c unknown_channel error seen while sweeping
 *         the active channels. Either way, @p command is left usable -- every
 *         failing channel already had the legacy @c reset() applied to it.
 */
[[nodiscard]] slot_reset_result reset_active(cell_group_command& command) noexcept;

} // namespace slot_command_api

#endif // SLOT_COMMAND_RESET_HPP_INCLUDED_
