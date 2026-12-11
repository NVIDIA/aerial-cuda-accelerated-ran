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

#if !defined(SCF_5G_FAPI_BEAM_LIST_CHECKS_HPP_INCLUDED_)
#define SCF_5G_FAPI_BEAM_LIST_CHECKS_HPP_INCLUDED_

#include <cstddef>
#include <cstdint>

#include "slot_command/slot_command.hpp"

namespace scf_5g_fapi {

/**
 * Check that a precoding/beamforming PDU's beam IDs fit in a prb_info beam list.
 *
 * The PDU appends one beam ID per PRG per digital BF interface. The beam list is a fixed
 * slot_command_api::beamid_array_t, so the append is safe only when the entries already in it
 * plus @p num_prgs x @p dig_bf_interfaces stay within slot_command_api::MAX_BEAMS.
 *
 * @param[in] array_size        Beam IDs already in the list
 * @param[in] num_prgs          numPRGs of the PDU
 * @param[in] dig_bf_interfaces digBFInterfaces of the PDU
 * @return true when every beam ID of the PDU fits
 */
[[nodiscard]] constexpr bool beam_list_has_room(const std::size_t   array_size,
                                                const std::uint32_t num_prgs,
                                                const std::uint32_t dig_bf_interfaces) noexcept
{
    constexpr std::size_t capacity = slot_command_api::MAX_BEAMS;
    // 64-bit product of two 32-bit values cannot wrap; subtracting only after the
    // array_size check keeps the comparison free of underflow.
    return array_size <= capacity &&
           std::uint64_t{num_prgs} * dig_bf_interfaces <= capacity - array_size;
}

} // namespace scf_5g_fapi

#endif // SCF_5G_FAPI_BEAM_LIST_CHECKS_HPP_INCLUDED_
