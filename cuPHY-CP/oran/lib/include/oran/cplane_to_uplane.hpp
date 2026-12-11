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

#ifndef AERIAL_ORAN_CPLANE_TO_UPLANE_HPP
#define AERIAL_ORAN_CPLANE_TO_UPLANE_HPP

#include <array>
#include <cstdint>
#include <span>
#include <system_error>

#include <aerial-fh-driver/partial_uplane_slot_info.hpp>

#include <tl/expected.hpp>

#include "oran/cplane_types.hpp"
#include "oran/oran_export.hpp"

struct UplaneConversionParams;

namespace aerial::oran {

/// Per-symbol mod_comp_params storage. Caller-owned; the conversion writes
/// into `backing[sym]` when the section at that symbol has modcomp_scaling.
using ModCompBacking =
        std::array<ModCompPartialSectionInfoPerMessagePerSymbol_t, PARTIAL_UPLANE_SYMBOLS_PER_SLOT>;

/// Whether `PartialUplaneSlotBuffer` should wire its backing array into
/// `info.message_info[*].mod_comp_params` at construction.
enum class AttachBacking : std::uint8_t { No, Yes };

/// PartialUplaneSlotInfo bundled with its modcomp backing. The ctor wires
/// `backing[sym]` into `info.message_info[sym].mod_comp_params` when `attach`
/// is `AttachBacking::Yes` (the default), so tests and benchmarks can declare
/// one variable and pass `out.info` to the conversion. Production callers
/// (e.g. aerial-fh-driver peer allocation) own pinned/device-accessible memory
/// and don't use this wrapper.
///
/// Non-copyable and non-movable: `info.message_info[*].mod_comp_params` are
/// raw pointers into this object's `backing` array, so any copy or move would
/// leave dangling pointers in the destination.
struct ORAN_EXPORT PartialUplaneSlotBuffer {
    PartialUplaneSlotInfo info{}; //!< Slot info written by the conversion.
    ModCompBacking backing{};     //!< Backing storage for `info.message_info[*].mod_comp_params`.

    /// @param[in] attach Whether to wire `backing[sym]` into
    ///                   `info.message_info[sym].mod_comp_params` for every symbol.
    explicit PartialUplaneSlotBuffer(AttachBacking attach = AttachBacking::Yes);

    PartialUplaneSlotBuffer(const PartialUplaneSlotBuffer &) = delete;
    PartialUplaneSlotBuffer &operator=(const PartialUplaneSlotBuffer &) = delete;
    PartialUplaneSlotBuffer(PartialUplaneSlotBuffer &&) = delete;
    PartialUplaneSlotBuffer &operator=(PartialUplaneSlotBuffer &&) = delete;
    ~PartialUplaneSlotBuffer() = default;
};

/// Convert C-plane slot data into a PartialUplaneSlotInfo_t for the DL GPU
/// comm kernel, and emit neutral modulation-compression config records for
/// every section whose modcomp_scaling is populated.
///
/// The caller owns both `out` and `out.message_info[sym].mod_comp_params`
/// backing storage. When any converted section has modcomp_scaling, every
/// `message_info[sym].mod_comp_params` pointer must already be attached;
/// the conversion preserves those pointers and writes per-message enable
/// bits and PRB sizes into them.
///
/// The returned span points into `slot_data.modcomp_uplane_entries` and is
/// valid until that slot data is cleared or reused. For non-modcomp slots
/// the returned span is empty.
///
/// @param[in,out] slot_data C-plane messages/sections; the slot-local
///                          modcomp_uplane_entries vector is cleared and
///                          repopulated.
/// @param[in]     params    Peer-derived sizing, flow-mapping, and timing info.
/// @param[out]    out       Fully populated partial U-plane slot info.
/// @return Span of modcomp config records over slot_data.modcomp_uplane_entries
///         on success; std::error_code on validation or packetization failure.
[[nodiscard]] ORAN_EXPORT tl::expected<std::span<const ModCompUplaneConfigEntry>, std::error_code>
fill_partial_uplane_from_cplane(
        CPlaneSlotData &slot_data,
        const UplaneConversionParams &params,
        PartialUplaneSlotInfo &out);

/// Whether two modcomp records touch the same downstream payload pointers.
/// The fronthaul packetizer keeps one pointer per (flow, symbol, PRB) and
/// writes an rb=1 message's pointers on every other PRB from start_prbu. The
/// modulation compressor ignores rb and reads the pointers in
/// [start_prbu, start_prbu + num_prbu) contiguously. Two records conflict
/// when one writes a pointer the other writes or reads.
///
/// @param[in] lhs First modcomp record.
/// @param[in] rhs Second modcomp record.
/// @return true if the records are on the same flow and symbol and one writes
///         a payload pointer the other writes or reads; false otherwise.
[[nodiscard]] ORAN_EXPORT bool modcomp_entries_share_prb_pointers(
        const ModCompUplaneConfigEntry &lhs, const ModCompUplaneConfigEntry &rhs) noexcept;

} // namespace aerial::oran

#endif // AERIAL_ORAN_CPLANE_TO_UPLANE_HPP
