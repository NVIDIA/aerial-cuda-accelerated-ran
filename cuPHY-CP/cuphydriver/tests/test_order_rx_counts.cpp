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

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "order_rx_counts.hpp"

namespace {

constexpr std::size_t kMaxCells = 4;

/**
 * Stands in for one GDR record array: holds distinct records per cell and records each bulk
 * copy, since bounding the copies is what the snapshot exists for.
 */
template <typename Record> class FakeRecords final {
public:
    /**
     * Fill each cell's record with distinct counter values.
     *
     * @param[in] base Offset added to every counter, so two fakes hold different records.
     */
    explicit FakeRecords(const std::uint32_t base) noexcept {
        for (std::size_t cell = 0; cell < kMaxCells; ++cell) {
            const auto c = static_cast<std::uint32_t>(cell);
            Record &r = records_[cell];
            r.early = base + c;
            r.on_time = base + 10U + c;
            r.late = base + 20U + c;
            r.dropped = base + 30U + c;
        }
    }

    /**
     * Copy the first n records into dst and log the copy, as the GDR bulk copy would.
     *
     * @param[out] dst Destination of the records.
     * @param[in]  n   Number of records to copy.
     */
    void operator()(Record *dst, const std::size_t n) {
        copies.push_back(n);
        for (std::size_t i = 0; i < n; ++i) {
            dst[i] = records_[i];
        }
    }

    /**
     * Record this fake holds for one cell.
     *
     * @param[in] cell Cell index, below kMaxCells.
     * @return The record a correct snapshot copies for that cell.
     */
    [[nodiscard]] const Record &expected(const std::size_t cell) const noexcept { return records_[cell]; }

    std::vector<std::size_t> copies; //!< Record count of each copy, in call order

private:
    std::array<Record, kMaxCells> records_{};
};

class SnapshotRxCounts : public ::testing::Test {
protected:
    FakeRecords<nv::PuschCellCounters> pusch{100U};
    FakeRecords<nv::SrsCellCounters> srs{200U};
};

TEST_F(SnapshotRxCounts, CopiesPuschRecordsInOneCopy) {
    const auto counts = nv::snapshotRxCounts<kMaxCells>(3, nv::SrsCounters::Reset, pusch, srs);

    EXPECT_EQ(counts.num_cells, 3);
    EXPECT_EQ(pusch.copies, (std::vector<std::size_t>{3}));
    for (std::size_t cell = 0; cell < 3; ++cell) {
        EXPECT_EQ(counts.pusch[cell], pusch.expected(cell));
    }
}

// The 4T4R case: no SRS kernel ran, so its counters still hold zero and are not read.
TEST_F(SnapshotRxCounts, SkipsSrsRecordsWhenReset) {
    const auto counts = nv::snapshotRxCounts<kMaxCells>(3, nv::SrsCounters::Reset, pusch, srs);

    EXPECT_TRUE(srs.copies.empty());
    for (const auto &cell_counts : counts.srs) {
        EXPECT_EQ(cell_counts, nv::SrsCellCounters{});
    }
}

TEST_F(SnapshotRxCounts, CopiesSrsRecordsInOneCopyWhenWritten) {
    const auto counts = nv::snapshotRxCounts<kMaxCells>(2, nv::SrsCounters::Written, pusch, srs);

    EXPECT_EQ(srs.copies, (std::vector<std::size_t>{2}));
    EXPECT_EQ(counts.srs[0], srs.expected(0));
    EXPECT_EQ(counts.srs[1], srs.expected(1));
}

TEST_F(SnapshotRxCounts, EntriesPastNumCellsStayZero) {
    const auto counts = nv::snapshotRxCounts<kMaxCells>(2, nv::SrsCounters::Written, pusch, srs);

    EXPECT_EQ(counts.pusch[2], nv::PuschCellCounters{});
    EXPECT_EQ(counts.pusch[3], nv::PuschCellCounters{});
    EXPECT_EQ(counts.srs[3], nv::SrsCellCounters{});
}

TEST_F(SnapshotRxCounts, ClampsCellCountToCapacity) {
    const auto counts = nv::snapshotRxCounts<kMaxCells>(9, nv::SrsCounters::Written, pusch, srs);

    EXPECT_EQ(counts.num_cells, static_cast<int>(kMaxCells));
    EXPECT_EQ(pusch.copies, (std::vector<std::size_t>{kMaxCells}));
    EXPECT_EQ(srs.copies, (std::vector<std::size_t>{kMaxCells}));
}

TEST_F(SnapshotRxCounts, NegativeCellCountReadsNothing) {
    const auto counts = nv::snapshotRxCounts<kMaxCells>(-1, nv::SrsCounters::Written, pusch, srs);

    EXPECT_EQ(counts.num_cells, 0);
    EXPECT_TRUE(pusch.copies.empty());
    EXPECT_TRUE(srs.copies.empty());
}

} // namespace
