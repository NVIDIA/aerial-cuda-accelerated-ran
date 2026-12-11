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
 * @file slot_command_reset_traits.hpp
 * @brief Compile-time channel dispatch for reset_active(cell_group_command&).
 *
 * cell_group_channel_traits<Channel> maps a runtime channel_type onto the
 * cell_group_command member it owns and the reset() to call on it;
 * detail::dispatch_active_reset<Index> walks that mapping at runtime and
 * detail::reset_active_channel<Channel> applies it, deduplicating PDCCH_DL/UL
 * (which share one canonical block) via a bitmask.
 *
 * Split out of slot_command_reset.hpp: this machinery is only used by
 * src/slot_command_reset.cpp (to implement reset_active(cell_group_command&))
 * and by test_slot_command_reset.cpp (to white-box test the dispatch itself).
 * An ordinary caller -- anything that only calls one of the reset_active()
 * overloads declared in slot_command_reset.hpp -- never needs any of this
 * instantiated or even parsed, so it doesn't pay for it.
 */

#if !defined(SLOT_COMMAND_RESET_TRAITS_HPP_INCLUDED_)
#define SLOT_COMMAND_RESET_TRAITS_HPP_INCLUDED_

#include "slot_command_reset/slot_command_reset.hpp"

namespace slot_command_api
{

/// Maps a @c cell_group_command channel to the parameter block and reset it owns.
template <channel_type Channel>
struct cell_group_channel_traits;

template <typename Member>
struct cell_group_channel_member_params;

template <typename Params>
struct cell_group_channel_member_params<std::unique_ptr<Params> cell_group_command::*>
{
    using type = Params;
};

/**
 * @brief Default trait behaviour: fall back to the channel's legacy reset.
 *
 * Channels without an occupancy-aware path (PUCCH, PDCCH, PRACH, PBCH) inherit
 * this and keep the previous full-clear semantics.
 */
template <auto Member, channel_type CanonicalChannel>
struct cell_group_channel_traits_base
{
    inline static constexpr auto MEMBER = Member;
    inline static constexpr channel_type CANONICAL_CHANNEL = CanonicalChannel;
    using ParamsType = typename cell_group_channel_member_params<decltype(Member)>::type;

    /**
     * @brief Default reset: apply the channel's own legacy full reset().
     *
     * @param[in,out] params  Parameter block to reset.
     * @return Always an empty (success) result. @c [[nodiscard]] -- check it
     *         anyway for interface consistency with the occupancy-aware
     *         overrides below, even though this path cannot fail.
     */
    [[nodiscard]] static slot_reset_result reset(ParamsType& params) noexcept
    {
        params.reset();
        return {};
    }
};

template <>
struct cell_group_channel_traits<channel_type::PUSCH> final
    : cell_group_channel_traits_base<&cell_group_command::pusch, channel_type::PUSCH>
{
    /**
     * @brief Forward to the occupancy-aware @c reset_active(pusch_params&).
     *
     * @param[in,out] params  PUSCH parameters to reset.
     * @return The result of @c reset_active(). @c [[nodiscard]] -- the caller
     *         must check whether occupancy validation failed.
     */
    [[nodiscard]] static slot_reset_result reset(pusch_params& params) noexcept
    {
        return reset_active(params);
    }
};

template <>
struct cell_group_channel_traits<channel_type::PDSCH> final
    : cell_group_channel_traits_base<&cell_group_command::pdsch, channel_type::PDSCH>
{
    /**
     * @brief Forward to the occupancy-aware @c reset_active(pdsch_params&).
     *
     * @param[in,out] params  PDSCH parameters to reset.
     * @return The result of @c reset_active(). @c [[nodiscard]] -- the caller
     *         must check whether occupancy validation failed.
     */
    [[nodiscard]] static slot_reset_result reset(pdsch_params& params) noexcept
    {
        return reset_active(params);
    }
};

template <>
struct cell_group_channel_traits<channel_type::PUCCH> final
    : cell_group_channel_traits_base<&cell_group_command::pucch, channel_type::PUCCH>
{};

template <>
struct cell_group_channel_traits<channel_type::CSI_RS> final
    : cell_group_channel_traits_base<&cell_group_command::csirs, channel_type::CSI_RS>
{
    /**
     * @brief Forward to the occupancy-aware @c reset_active(csirs_params&).
     *
     * @param[in,out] params  CSI-RS parameters to reset.
     * @return The result of @c reset_active(). @c [[nodiscard]] -- the caller
     *         must check whether occupancy validation failed.
     */
    [[nodiscard]] static slot_reset_result reset(csirs_params& params) noexcept
    {
        return reset_active(params);
    }
};

// PDCCH_DL and PDCCH_UL share one pdcch_group_params block, so both map to the
// same canonical channel and the block is reset once per slot.
template <>
struct cell_group_channel_traits<channel_type::PDCCH_DL> final
    : cell_group_channel_traits_base<&cell_group_command::pdcch, channel_type::PDCCH_DL>
{};

template <>
struct cell_group_channel_traits<channel_type::PDCCH_UL> final
    : cell_group_channel_traits_base<&cell_group_command::pdcch, channel_type::PDCCH_DL>
{};

// group_reset_trait_is_valid() only bounds-checks each specialization's
// CANONICAL_CHANNEL in isolation; it does not check that PDCCH_DL and PDCCH_UL
// actually alias the same canonical channel and member pointer. Assert that
// dedup-specific invariant here, at the point where it's established, so every
// consumer is guarded at compile time -- not just whichever test happens to check it.
static_assert(
    cell_group_channel_traits<channel_type::PDCCH_DL>::CANONICAL_CHANNEL ==
    cell_group_channel_traits<channel_type::PDCCH_UL>::CANONICAL_CHANNEL);
static_assert(
    cell_group_channel_traits<channel_type::PDCCH_DL>::MEMBER ==
    cell_group_channel_traits<channel_type::PDCCH_UL>::MEMBER);

template <>
struct cell_group_channel_traits<channel_type::PRACH> final
    : cell_group_channel_traits_base<&cell_group_command::prach, channel_type::PRACH>
{};

template <>
struct cell_group_channel_traits<channel_type::PBCH> final
    : cell_group_channel_traits_base<&cell_group_command::pbch, channel_type::PBCH>
{};

template <>
struct cell_group_channel_traits<channel_type::SRS> final
    : cell_group_channel_traits_base<&cell_group_command::srs, channel_type::SRS>
{
    /**
     * @brief Forward to the occupancy-aware @c reset_active(srs_params&).
     *
     * @param[in,out] params  SRS parameters to reset.
     * @return The result of @c reset_active(). @c [[nodiscard]] -- the caller
     *         must check whether occupancy validation failed.
     */
    [[nodiscard]] static slot_reset_result reset(srs_params& params) noexcept
    {
        return reset_active(params);
    }
};

template <>
struct cell_group_channel_traits<channel_type::BFW> final
    : cell_group_channel_traits_base<&cell_group_command::bfw, channel_type::BFW>
{
    /**
     * @brief Forward to the occupancy-aware @c reset_active(bfw_params&).
     *
     * @param[in,out] params  BFW parameters to reset.
     * @return The result of @c reset_active(). @c [[nodiscard]] -- the caller
     *         must check whether occupancy validation failed.
     */
    [[nodiscard]] static slot_reset_result reset(bfw_params& params) noexcept
    {
        return reset_active(params);
    }
};

/// Implementation details of reset_active(cell_group_command&); not part of the public API.
namespace detail
{

/// Channels a cell_group_command can carry, and the dispatch order used for reset.
inline constexpr auto RESETTABLE_GROUP_CHANNELS = std::to_array<channel_type>({
    channel_type::PUSCH,
    channel_type::PDSCH,
    channel_type::PUCCH,
    channel_type::CSI_RS,
    channel_type::PDCCH_DL,
    channel_type::PDCCH_UL,
    channel_type::PRACH,
    channel_type::PBCH,
    channel_type::SRS,
    channel_type::BFW});

[[nodiscard]] consteval bool resettable_group_channel_set_is_valid()
{
    uint32_t channel_mask = 0;
    for (const channel_type channel : RESETTABLE_GROUP_CHANNELS)
    {
        const auto channel_index = static_cast<uint32_t>(channel);
        if ((channel_index >= static_cast<uint32_t>(channel_type::CHANNEL_MAX)) ||
            (channel_index >= std::numeric_limits<uint32_t>::digits))
        {
            return false;
        }

        const uint32_t channel_bit = uint32_t{1} << channel_index;
        if ((channel_mask & channel_bit) != 0U)
        {
            return false;
        }
        channel_mask |= channel_bit;
    }
    return true;
}

template <channel_type Channel>
[[nodiscard]] consteval bool group_reset_trait_is_valid()
{
    if constexpr (requires {
                      typename cell_group_channel_traits<Channel>::ParamsType;
                      cell_group_channel_traits<Channel>::MEMBER;
                      cell_group_channel_traits<Channel>::CANONICAL_CHANNEL;
                      cell_group_channel_traits<Channel>::reset(
                          std::declval<typename cell_group_channel_traits<Channel>::ParamsType&>());
                  })
    {
        using Traits = cell_group_channel_traits<Channel>;
        constexpr auto CANONICAL_INDEX =
            static_cast<uint32_t>(Traits::CANONICAL_CHANNEL);
        return (CANONICAL_INDEX < static_cast<uint32_t>(channel_type::CHANNEL_MAX)) &&
               (CANONICAL_INDEX < std::numeric_limits<uint32_t>::digits) &&
               std::is_same_v<
                   decltype(Traits::reset(std::declval<typename Traits::ParamsType&>())),
                   slot_reset_result> &&
               noexcept(Traits::reset(std::declval<typename Traits::ParamsType&>()));
    }
    return false;
}

template <std::size_t... Indices>
[[nodiscard]] consteval bool all_group_reset_traits_are_valid(
    std::index_sequence<Indices...>)
{
    return (group_reset_trait_is_valid<RESETTABLE_GROUP_CHANNELS[Indices]>() && ...);
}

/// Every channel in RESETTABLE_GROUP_CHANNELS has a usable trait.
inline constexpr bool GROUP_RESET_TRAITS_COMPLETE =
    resettable_group_channel_set_is_valid() &&
    all_group_reset_traits_are_valid(
        std::make_index_sequence<RESETTABLE_GROUP_CHANNELS.size()>{});
static_assert(GROUP_RESET_TRAITS_COMPLETE);

/**
 * @brief Reset one channel of a cell-group command, at most once per slot.
 *
 * @param[in,out] command         Cell-group command owning the channel.
 * @param[in,out] reset_channels  Bitmask of canonical channels already reset.
 */
template <channel_type Channel>
[[nodiscard]] slot_reset_result reset_active_channel(
    cell_group_command& command, uint32_t& reset_channels) noexcept
{
    using Traits = cell_group_channel_traits<Channel>;
    constexpr auto CANONICAL_INDEX = static_cast<uint32_t>(Traits::CANONICAL_CHANNEL);
    static_assert(CANONICAL_INDEX < static_cast<uint32_t>(channel_type::CHANNEL_MAX));
    static_assert(CANONICAL_INDEX < std::numeric_limits<uint32_t>::digits);
    constexpr uint32_t CANONICAL_MASK = uint32_t{1} << CANONICAL_INDEX;

    if ((reset_channels & CANONICAL_MASK) != 0U)
    {
        return {};
    }

    auto& params = command.*(Traits::MEMBER);
    const auto result = Traits::reset(*params);
    reset_channels |= CANONICAL_MASK;
    return result;
}

/**
 * @brief Map a runtime channel onto its compile-time reset trait.
 *
 * @param[in,out] command         Cell-group command owning the channel.
 * @param[in]     channel         Channel to reset.
 * @param[in,out] reset_channels  Bitmask of canonical channels already reset.
 */
template <std::size_t Index>
[[nodiscard]] slot_reset_result dispatch_active_reset(
    cell_group_command& command,
    const channel_type channel,
    uint32_t& reset_channels) noexcept
{
    if constexpr (Index < RESETTABLE_GROUP_CHANNELS.size())
    {
        constexpr channel_type MAPPED_CHANNEL = RESETTABLE_GROUP_CHANNELS[Index];
        if (channel == MAPPED_CHANNEL)
        {
            return reset_active_channel<MAPPED_CHANNEL>(command, reset_channels);
        }
        return dispatch_active_reset<Index + 1>(command, channel, reset_channels);
    }
    else
    {
        command.reset();
        return tl::unexpected(slot_reset_error::unknown_channel);
    }
}

} // namespace detail

} // namespace slot_command_api

#endif // SLOT_COMMAND_RESET_TRAITS_HPP_INCLUDED_
