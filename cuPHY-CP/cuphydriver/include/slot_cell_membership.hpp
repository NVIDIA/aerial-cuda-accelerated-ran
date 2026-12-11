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

#ifndef SLOT_CELL_MEMBERSHIP_HPP
#define SLOT_CELL_MEMBERSHIP_HPP

#include <algorithm>
#include <iterator>

namespace nv {

/**
 * Whether a slot-command cell is processed in this slot.
 *
 * A STOP flips the cell inactive at once, from the non-slot thread, possibly after the slot's
 * early C-plane slot map was built with the cell in it. By then the cell's C-plane is sent and
 * its DL buffer is bound, so skipping it would leave a map entry with no slot info and no UL
 * buffers. Such a cell finishes the slot; the STOP takes effect from the next slot, matching the
 * active-cell mask commit at the next SLOT.IND.
 *
 * Templated on the cell list so a unit test can drive it without a device.
 *
 * @param[in] is_active   Cell::isActive() now.
 * @param[in] from_early  Whether this slot uses the early C-plane slot map.
 * @param[in] early_cells The early slot map's cell list (read only when @p from_early).
 * @param[in] cell        The slot-command cell.
 * @return True when the cell runs this slot.
 */
template <typename CellList, typename CellPtr>
[[nodiscard]] bool cellRunsThisSlot(const bool is_active, const bool from_early, const CellList& early_cells, const CellPtr cell)
{
    if(is_active)
    {
        return true;
    }
    return from_early && std::find(std::begin(early_cells), std::end(early_cells), cell) != std::end(early_cells);
}

} // namespace nv

#endif // SLOT_CELL_MEMBERSHIP_HPP
