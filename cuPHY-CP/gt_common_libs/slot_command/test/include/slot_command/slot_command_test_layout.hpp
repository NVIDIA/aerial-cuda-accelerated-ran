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

// TEST-ONLY HEADER. Do NOT include from production code.
//
// Shared slot-command layout factory for tests and benches. Kept next to
// slot_command.hpp so every test target resolves it via the slot_command
// INTERFACE include path, but deliberately in its own header so the
// production header carries no test code (slot_command is header-only and
// included by production, mock, and standalone paths alike).

#ifndef SLOT_COMMAND_TEST_LAYOUT_HPP_INCLUDED_
#define SLOT_COMMAND_TEST_LAYOUT_HPP_INCLUDED_

#include "slot_command/slot_command.hpp"

namespace slot_command_api
{

/// Test/bench layout with small NON-ZERO PUCCH capacities so tests exercise
/// the populated path instead of "all channels disabled" (an all-zero
/// capacity contributed to a crashing PUCCH mock: capacity 0 accepted a PDU
/// and indexed a zero-length vector).
[[nodiscard]] inline slot_command_layout make_test_slot_command_layout(uint32_t max_cells = 1)
{
    return slot_command_layout{
        .max_cells = max_cells,
        .pucch = pucch_layout{
            .capacity = pucch_capacity{
                .nMaxF0UciGrps = 8,
                .nMaxF1UciGrps = 8,
                .nMaxF2Ucis = 8,
                .nMaxF3Ucis = 8,
                .nMaxF4Ucis = 8}}};
}

} // namespace slot_command_api

#endif // SLOT_COMMAND_TEST_LAYOUT_HPP_INCLUDED_
