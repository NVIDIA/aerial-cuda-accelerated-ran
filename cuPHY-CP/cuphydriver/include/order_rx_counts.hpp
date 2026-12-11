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

#ifndef ORDER_RX_COUNTS_HPP
#define ORDER_RX_COUNTS_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "aerial-fh-driver/oran.hpp"

namespace nv {

/**
 * Counters the PUSCH/PUCCH/PRACH order kernel writes for one cell and the host reads back.
 *
 * This is the GDR layout itself: the entity keeps one record per cell in a single GDR array
 * and hands the kernel a pointer to each field. Keeping a slot's counters contiguous lets the
 * host read them with one bulk copy rather than one PCIe round trip per counter.
 */
struct alignas(32) PuschCellCounters final {
    std::uint32_t early{0};              //!< Packets that arrived before the Ta4 window
    std::uint32_t on_time{0};            //!< Packets that arrived inside the Ta4 window
    std::uint32_t late{0};               //!< Packets that arrived after the Ta4 window
    std::uint32_t dropped{0};            //!< Packets dropped
    std::uint32_t ordered_prbs_pusch{0}; //!< PUSCH PRBs ordered
    std::uint32_t ordered_prbs_prach{0}; //!< PRACH PRBs ordered

    [[nodiscard]] bool operator==(const PuschCellCounters &) const = default;
};

/**
 * Counters the SRS order kernel writes for one cell and the host reads back. Same layout role
 * as PuschCellCounters.
 *
 * With SRS packet tracing on, the per-symbol SRS order kernels write one word per symbol through
 * the rx_packets and rx_bytes pointers, so both span a whole slot. The other SRS order kernel
 * writes only element 0. The host reads element 0.
 */
struct alignas(32) SrsCellCounters final {
    std::uint32_t early{0};                                   //!< Packets that arrived before the Ta4 window
    std::uint32_t on_time{0};                                 //!< Packets that arrived inside the Ta4 window
    std::uint32_t late{0};                                    //!< Packets that arrived after the Ta4 window
    std::uint32_t dropped{0};                                 //!< Packets dropped
    std::array<std::uint32_t, ORAN_ALL_SYMBOLS> rx_packets{}; //!< Packets received
    std::array<std::uint32_t, ORAN_ALL_SYMBOLS> rx_bytes{};   //!< Bytes received

    [[nodiscard]] bool operator==(const SrsCellCounters &) const = default;
};

// Each record starts on a 32-byte boundary. Counters can be added: the size rounds up to the
// next multiple of 32. The records are copied out of GDR as raw bytes, so they must stay
// trivially copyable.
static_assert(alignof(PuschCellCounters) == 32 && std::is_trivially_copyable_v<PuschCellCounters>);
static_assert(alignof(SrsCellCounters) == 32 && std::is_trivially_copyable_v<SrsCellCounters>);

/**
 * Per-cell counters of one use of an order entity, read from GDR once.
 *
 * Indexed like the entity's GDR counter arrays. Entries at or past num_cells are zero.
 *
 * @tparam MaxCells Capacity of the entity's per-cell arrays
 */
template <std::size_t MaxCells> struct RxCounts final {
    std::array<PuschCellCounters, MaxCells> pusch{}; //!< PUSCH/PUCCH/PRACH order kernel
    std::array<SrsCellCounters, MaxCells> srs{};     //!< SRS order kernel; zero when it did not run
    int num_cells{0};                                //!< Leading entries read from GDR
};

/**
 * Whether the SRS order path wrote its counters since the entity last reset them.
 */
enum class SrsCounters : std::uint8_t {
    Reset,   //!< Untouched: they still hold zero
    Written, //!< The SRS path ran: read them
};

/**
 * Read one use's per-cell counters with at most one bulk copy per order kernel.
 *
 * The order kernels write these counters during the slot and nothing writes them again until
 * the entity's cleanup resets them, so one read serves every consumer: the timing log, the
 * packet statistics and the cell metrics. Each separate GDR read is a PCIe round trip on hosts
 * where GDR is a BAR mapping, so the records are copied in one block, not field by field.
 *
 * SRS counters are copied only when the SRS path wrote them. Otherwise they still hold zero,
 * the value the snapshot already carries.
 *
 * @tparam MaxCells   Capacity of the per-cell arrays
 * @param[in] num_cells  Cells to read; clamped to [0, MaxCells]
 * @param[in] srs        Whether the SRS counters need reading
 * @param[in] copy_pusch Copies the first n PUSCH/PUCCH/PRACH records into dst: (dst, n)
 * @param[in] copy_srs   Copies the first n SRS records into dst: (dst, n)
 * @return Counters for the first num_cells cells; later entries are zero
 */
template <std::size_t MaxCells, typename CopyPusch, typename CopySrs>
    requires std::is_invocable_v<CopyPusch &, PuschCellCounters *, std::size_t> &&
             std::is_invocable_v<CopySrs &, SrsCellCounters *, std::size_t>
[[nodiscard]] RxCounts<MaxCells> snapshotRxCounts(
        const int num_cells, const SrsCounters srs, CopyPusch &&copy_pusch, CopySrs &&copy_srs) {
    RxCounts<MaxCells> counts{};
    counts.num_cells = std::clamp(num_cells, 0, static_cast<int>(MaxCells));
    const auto n = static_cast<std::size_t>(counts.num_cells);
    if (n == 0) {
        return counts;
    }
    copy_pusch(counts.pusch.data(), n);
    if (srs == SrsCounters::Written) {
        copy_srs(counts.srs.data(), n);
    }
    return counts;
}

} // namespace nv

#endif // ORDER_RX_COUNTS_HPP
