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

#include <gtest/gtest.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "cumac.h"
#include "4T4R/roundRobinUeSel.cuh"
#include "4T4R/roundRobinUeSelCpu.h"

namespace
{

// ---------------------------------------------------------------------
// Device-memory helpers (RAII)
struct DeviceFree
{
    void operator()(void* ptr) const
    {
        if (ptr != nullptr) {
            cudaFree(ptr);
        }
    }
};
using device_ptr = std::unique_ptr<void, DeviceFree>;

// These helpers return a value, so ASSERT_* (which returns void) cannot be
// used inside them. They report the failure at its origin with ADD_FAILURE()
// and bail out instead of handing back a garbage device pointer, which would
// otherwise cascade into unrelated failures downstream.
template <typename T>
device_ptr alloc_and_copy(const std::vector<T>& host)
{
    if (host.empty()) {
        return device_ptr(nullptr);
    }
    void* dev = nullptr;
    if (cudaMalloc(&dev, host.size() * sizeof(T)) != cudaSuccess) {
        ADD_FAILURE() << "cudaMalloc failed in alloc_and_copy";
        return device_ptr(nullptr);
    }
    if (cudaMemcpy(dev, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice)
        != cudaSuccess) {
        ADD_FAILURE() << "cudaMemcpy(H2D) failed in alloc_and_copy";
        cudaFree(dev);
        return device_ptr(nullptr);
    }
    return device_ptr(dev);
}

template <typename T>
device_ptr alloc_device_filled_bytes(size_t count, int byteVal)
{
    void* dev = nullptr;
    if (cudaMalloc(&dev, count * sizeof(T)) != cudaSuccess) {
        ADD_FAILURE() << "cudaMalloc failed in alloc_device_filled_bytes";
        return device_ptr(nullptr);
    }
    if (cudaMemset(dev, byteVal, count * sizeof(T)) != cudaSuccess) {
        ADD_FAILURE() << "cudaMemset failed in alloc_device_filled_bytes";
        cudaFree(dev);
        return device_ptr(nullptr);
    }
    return device_ptr(dev);
}

template <typename T>
std::vector<T> copy_back(const device_ptr& dev, size_t count)
{
    std::vector<T> host(count);
    if (cudaMemcpy(host.data(), dev.get(), count * sizeof(T), cudaMemcpyDeviceToHost)
        != cudaSuccess) {
        ADD_FAILURE() << "cudaMemcpy(D2H) failed in copy_back";
    }
    return host;
}

// ---------------------------------------------------------------------
// Scenario owns the host inputs for one multiCellRRUeSel test run. The
// defaults build a small, valid "every UE associated to one cell" config.
// Individual tests mutate fields before calling initDefaults()/run helpers.
//
// The GPU object and the CPU oracle (roundRobinUeSelCpu) are run on the
// SAME inputs but against independent working copies of prioWeightActUe and
// independent setSchdUePerCellTTI output buffers, then compared element-wise.
struct Scenario
{
    uint16_t nCell                = 2;
    uint16_t nActiveUe            = 8;
    uint8_t  numUeSchdPerCellTTI  = 4;
    uint16_t prioWeightStep       = 100;
    uint8_t  harqEnabledInd       = 0;

    std::vector<uint16_t> cellId;            // [nCell]
    std::vector<uint8_t>  cellAssocActUe;    // [nCell * nActiveUe], indexed [cell*nActiveUe + ue]
    std::vector<uint16_t> prioWeightActUe;   // [nActiveUe] (initial; mutated by the algorithm)
    std::vector<uint32_t> bufferSize;        // [nActiveUe]
    std::vector<int8_t>   newDataActUe;      // [nActiveUe]

    bool wireBufferSize = false;             // route bufferSize in (else nullptr)

    // Fill the host arrays with a deterministic baseline:
    //  - cellId is identity (cell c has cell ID c)
    //  - UE u is associated to cell (u % nCell)
    //  - prioWeightActUe holds distinct ascending values
    //  - all UEs are new-tx with a non-empty buffer
    void initDefaults()
    {
        cellId.resize(nCell);
        for (uint16_t c = 0; c < nCell; ++c) {
            cellId[c] = c;
        }

        cellAssocActUe.assign(static_cast<size_t>(nCell) * nActiveUe, 0);
        for (uint16_t u = 0; u < nActiveUe; ++u) {
            const uint16_t c = u % nCell;
            cellAssocActUe[static_cast<size_t>(c) * nActiveUe + u] = 1;
        }

        prioWeightActUe.resize(nActiveUe);
        for (uint16_t u = 0; u < nActiveUe; ++u) {
            prioWeightActUe[u] = static_cast<uint16_t>(100 + u * 7);
        }

        bufferSize.assign(nActiveUe, 1000u);
        newDataActUe.assign(nActiveUe, 1);
    }

    // Associate every UE to every cell (dense association).
    void associateAllToAllCells()
    {
        std::fill(cellAssocActUe.begin(), cellAssocActUe.end(), static_cast<uint8_t>(1));
    }
};

// ---------------------------------------------------------------------
class RoundRobinUeSelTest : public ::testing::Test
{
protected:
    cudaStream_t stream{};

    void SetUp() override
    {
        ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    }
    void TearDown() override
    {
        if (stream) {
            cudaStreamDestroy(stream);
        }
    }

    // Run the GPU kernel and the CPU oracle on identical inputs and compare
    // the scheduling solution and the (mutated) priority weights element-wise.
    // Returns the GPU schedule so individual tests can add extra assertions.
    std::vector<uint16_t> runAndCompare(Scenario& s, const std::string& name)
    {
        if (s.cellId.empty()) {
            s.initDefaults();
        }

        const size_t schdN = static_cast<size_t>(s.nCell) * s.numUeSchdPerCellTTI;

        // ---- GPU device buffers ----
        auto d_cellId = alloc_and_copy(s.cellId);
        auto d_assoc  = alloc_and_copy(s.cellAssocActUe);
        std::vector<uint16_t> prioGpuInit = s.prioWeightActUe;   // GPU's own working copy
        auto d_prio   = alloc_and_copy(prioGpuInit);
        device_ptr d_buf, d_newData;
        if (s.wireBufferSize) {
            d_buf     = alloc_and_copy(s.bufferSize);
        }
        if (s.harqEnabledInd == 1) {
            d_newData = alloc_and_copy(s.newDataActUe);
        }
        auto d_schd = alloc_device_filled_bytes<uint16_t>(schdN, 0xFF);  // 0xFFFF sentinel

        // A failed allocation above already raised ADD_FAILURE(); stop here
        // rather than handing null device pointers to setup()/run(), which
        // would bury the root cause under secondary CUDA errors. The returned
        // vector is correctly sized so callers can index it safely.
        if (d_cellId == nullptr || d_assoc == nullptr || d_prio == nullptr ||
            d_schd == nullptr ||
            (s.wireBufferSize && d_buf == nullptr) ||
            (s.harqEnabledInd == 1 && d_newData == nullptr)) {
            ADD_FAILURE() << name << ": device allocation failed, skipping kernel run";
            return std::vector<uint16_t>(schdN, 0xFFFF);
        }

        cumac::cumacCellGrpPrms prms{};
        std::memset(&prms, 0, sizeof(prms));
        prms.harqEnabledInd      = s.harqEnabledInd;
        prms.nCell               = s.nCell;
        prms.nActiveUe           = s.nActiveUe;
        prms.numUeSchdPerCellTTI = s.numUeSchdPerCellTTI;
        prms.prioWeightStep      = s.prioWeightStep;
        prms.cellId              = static_cast<uint16_t*>(d_cellId.get());
        prms.cellAssocActUe      = static_cast<uint8_t*>(d_assoc.get());

        cumac::cumacCellGrpUeStatus ue{};
        std::memset(&ue, 0, sizeof(ue));
        ue.prioWeightActUe = static_cast<uint16_t*>(d_prio.get());
        ue.bufferSize      = s.wireBufferSize ? static_cast<uint32_t*>(d_buf.get()) : nullptr;
        ue.newDataActUe    = (s.harqEnabledInd == 1)
                                 ? static_cast<int8_t*>(d_newData.get()) : nullptr;

        cumac::cumacSchdSol schd{};
        std::memset(&schd, 0, sizeof(schd));
        schd.setSchdUePerCellTTI = static_cast<uint16_t*>(d_schd.get());

        {
            cumac::multiCellRRUeSel gpu(&prms);
            gpu.setup(&ue, &schd, &prms, stream);
            EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess) << name;
            gpu.run(stream);
            EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess) << name;
            // Catches a launch failure that set the sticky error without
            // poisoning the stream (the sync alone would report success).
            EXPECT_EQ(cudaGetLastError(), cudaSuccess) << name;
        }
        auto schdGpu = copy_back<uint16_t>(d_schd, schdN);
        auto prioGpu = copy_back<uint16_t>(d_prio, s.nActiveUe);

        // ---- CPU oracle on independent copies ----
        std::vector<uint16_t> prioCpu = s.prioWeightActUe;
        std::vector<uint16_t> schdCpu(schdN, 0xFFFF);

        cumac::cumacCellGrpPrms prmsC{};
        std::memset(&prmsC, 0, sizeof(prmsC));
        prmsC.harqEnabledInd      = s.harqEnabledInd;
        prmsC.nCell               = s.nCell;
        prmsC.nActiveUe           = s.nActiveUe;
        prmsC.numUeSchdPerCellTTI = s.numUeSchdPerCellTTI;
        prmsC.prioWeightStep      = s.prioWeightStep;
        prmsC.cellId              = s.cellId.data();
        prmsC.cellAssocActUe      = s.cellAssocActUe.data();

        cumac::cumacCellGrpUeStatus ueC{};
        std::memset(&ueC, 0, sizeof(ueC));
        ueC.prioWeightActUe = prioCpu.data();
        ueC.bufferSize      = s.wireBufferSize ? s.bufferSize.data() : nullptr;
        ueC.newDataActUe    = (s.harqEnabledInd == 1) ? s.newDataActUe.data() : nullptr;

        cumac::cumacSchdSol schdC{};
        std::memset(&schdC, 0, sizeof(schdC));
        schdC.setSchdUePerCellTTI = schdCpu.data();

        {
            cumac::roundRobinUeSelCpu cpu(&prmsC);
            cpu.setup(&ueC, &schdC, &prmsC);
            cpu.run();
        }

        // ---- functional cross-check (GPU == CPU oracle) ----
        for (size_t i = 0; i < schdN; ++i) {
            EXPECT_EQ(schdGpu[i], schdCpu[i]) << name << " setSchdUePerCellTTI idx=" << i;
        }
        for (uint16_t u = 0; u < s.nActiveUe; ++u) {
            EXPECT_EQ(prioGpu[u], prioCpu[u]) << name << " prioWeightActUe idx=" << u;
        }

        // ---- structural invariants (always hold regardless of oracle) ----
        for (size_t i = 0; i < schdN; ++i) {
            if (schdGpu[i] != 0xFFFF) {
                EXPECT_LT(schdGpu[i], s.nActiveUe) << name << " selected UE out of range idx=" << i;
            }
        }

        return schdGpu;
    }
};

// =====================================================================
// Dispatch matrix coverage (kernelSelect → 2 kernels)
// =====================================================================

// harqEnabledInd=0 → multiCellRRUeSelKernel.
TEST_F(RoundRobinUeSelTest, DispatchNonHarq)
{
    Scenario s;
    s.harqEnabledInd = 0;
    runAndCompare(s, "DispatchNonHarq");
}

// harqEnabledInd=1 → multiCellRRUeSelKernel_harq.
TEST_F(RoundRobinUeSelTest, DispatchHarq)
{
    Scenario s;
    s.harqEnabledInd = 1;
    s.initDefaults();
    // All re-tx so the HARQ kernel forces priority 0xFFFF for every UE — an
    // ordering the non-HARQ kernel would NOT produce for these prio weights.
    std::fill(s.newDataActUe.begin(), s.newDataActUe.end(), static_cast<int8_t>(0));
    runAndCompare(s, "DispatchHarq");
}

// =====================================================================
// Setup-time host branches (bufferSize nullptr vs present)
// =====================================================================

TEST_F(RoundRobinUeSelTest, SetupBufferSizeNull)
{
    Scenario s;
    s.wireBufferSize = false;   // setup() takes the nullptr branch
    runAndCompare(s, "SetupBufferSizeNull");
}

TEST_F(RoundRobinUeSelTest, SetupBufferSizePresent)
{
    Scenario s;
    s.wireBufferSize = true;    // setup() takes the populated branch
    s.initDefaults();
    runAndCompare(s, "SetupBufferSizePresent");
}

// =====================================================================
// Non-HARQ kernel branches
// =====================================================================

// Every UE in the cell associated → association-include path taken for all.
// Uses a single cell: production associates each UE to exactly one cell, so a
// UE shared across parallel cell-blocks (which would race the prioWeight
// update and diverge from the sequential CPU oracle) is not a valid input.
TEST_F(RoundRobinUeSelTest, NonHarqAllUesAssociated)
{
    Scenario s;
    s.nCell = 1;
    s.nActiveUe = 8;
    s.numUeSchdPerCellTTI = 4;
    s.initDefaults();
    s.associateAllToAllCells();   // all 8 UEs associated to the single cell
    runAndCompare(s, "NonHarqAllUesAssociated");
}

// Mixed 0/1 association → both true and false at the cellAssoc check.
TEST_F(RoundRobinUeSelTest, NonHarqMixedAssociation)
{
    Scenario s;
    s.nCell = 2;
    s.nActiveUe = 8;
    s.initDefaults();   // default already maps u -> cell (u % nCell): mixed per cell
    runAndCompare(s, "NonHarqMixedAssociation");
}

// Some associated UEs have an empty buffer → empty-buffer skip path.
TEST_F(RoundRobinUeSelTest, NonHarqEmptyBuffer)
{
    Scenario s;
    s.nCell = 1;
    s.nActiveUe = 8;
    s.numUeSchdPerCellTTI = 4;
    s.wireBufferSize = true;
    s.initDefaults();
    s.associateAllToAllCells();
    // UEs 1, 3, 5, 7 have empty buffers → skipped; 0, 2, 4, 6 included.
    for (uint16_t u = 1; u < s.nActiveUe; u += 2) {
        s.bufferSize[u] = 0;
    }
    runAndCompare(s, "NonHarqEmptyBuffer");
}

// Every UE in the cell has an empty buffer → nAssocUeFound == 0 path.
TEST_F(RoundRobinUeSelTest, NonHarqAllEmptyBuffer)
{
    Scenario s;
    s.nCell = 1;
    s.nActiveUe = 4;
    s.numUeSchdPerCellTTI = 4;
    s.wireBufferSize = true;
    s.initDefaults();
    s.associateAllToAllCells();
    std::fill(s.bufferSize.begin(), s.bufferSize.end(), 0u);
    runAndCompare(s, "NonHarqAllEmptyBuffer");
}

// Exactly one UE associated in the cell → smallestPow2(1) branch.
TEST_F(RoundRobinUeSelTest, NonHarqSingleAssocUe)
{
    Scenario s;
    s.nCell = 1;
    s.nActiveUe = 1;
    s.numUeSchdPerCellTTI = 4;
    s.initDefaults();
    s.associateAllToAllCells();   // the single UE is associated
    runAndCompare(s, "NonHarqSingleAssocUe");
}

// Eight associated UEs in one cell → smallestPow2(8)=8, bitonicSort runs
// its outer building loop (size=2,4) plus the final merge.
TEST_F(RoundRobinUeSelTest, NonHarqManyAssocUes)
{
    Scenario s;
    s.nCell = 1;
    s.nActiveUe = 8;
    s.numUeSchdPerCellTTI = 4;
    s.initDefaults();
    s.associateAllToAllCells();
    runAndCompare(s, "NonHarqManyAssocUes");
}

// Duplicate priority weights → bitonicSort value-equal id-tie-break branch.
TEST_F(RoundRobinUeSelTest, NonHarqPrioWeightTies)
{
    Scenario s;
    s.nCell = 1;
    s.nActiveUe = 8;
    s.numUeSchdPerCellTTI = 4;
    s.initDefaults();
    s.associateAllToAllCells();
    // Two priority levels, heavily tied, so the id tie-break decides order.
    for (uint16_t u = 0; u < s.nActiveUe; ++u) {
        s.prioWeightActUe[u] = (u < 4) ? 500 : 200;
    }
    runAndCompare(s, "NonHarqPrioWeightTies");
}

// Un-selected UEs sit just below the uint16 ceiling → prio + step clamps.
TEST_F(RoundRobinUeSelTest, NonHarqPrioWeightClamp)
{
    Scenario s;
    s.nCell = 1;
    s.nActiveUe = 6;
    s.numUeSchdPerCellTTI = 2;
    s.prioWeightStep = 100;
    s.initDefaults();
    s.associateAllToAllCells();
    // Distinct, all near the ceiling. Top 2 scheduled; the other 4 get
    // prio + 100 which overflows 0xFFFF and must clamp to 0xFFFF.
    const uint16_t base = 65500;
    for (uint16_t u = 0; u < s.nActiveUe; ++u) {
        s.prioWeightActUe[u] = static_cast<uint16_t>(base - u);
    }
    runAndCompare(s, "NonHarqPrioWeightClamp");
}

// nAssocUeFound > numUeSchdPerCellTTI → priority-update loop runs.
TEST_F(RoundRobinUeSelTest, NonHarqOverflowAssocUes)
{
    Scenario s;
    s.nCell = 1;
    s.nActiveUe = 8;
    s.numUeSchdPerCellTTI = 3;
    s.initDefaults();
    s.associateAllToAllCells();
    runAndCompare(s, "NonHarqOverflowAssocUes");
}

// nAssocUeFound == numUeSchdPerCellTTI → priority-update loop does not run.
TEST_F(RoundRobinUeSelTest, NonHarqExactSchdCount)
{
    Scenario s;
    s.nCell = 1;
    s.nActiveUe = 4;
    s.numUeSchdPerCellTTI = 4;
    s.initDefaults();
    s.associateAllToAllCells();
    runAndCompare(s, "NonHarqExactSchdCount");
}

// =====================================================================
// HARQ kernel branches
// =====================================================================

// All UEs new-tx → only the new-transmission branch is taken.
TEST_F(RoundRobinUeSelTest, HarqAllNewData)
{
    Scenario s;
    s.harqEnabledInd = 1;
    s.nCell = 1;
    s.nActiveUe = 8;
    s.numUeSchdPerCellTTI = 4;
    s.initDefaults();
    s.associateAllToAllCells();
    std::fill(s.newDataActUe.begin(), s.newDataActUe.end(), static_cast<int8_t>(1));
    runAndCompare(s, "HarqAllNewData");
}

// All UEs re-tx → only the re-transmission branch (prio forced 0xFFFF).
TEST_F(RoundRobinUeSelTest, HarqAllReTx)
{
    Scenario s;
    s.harqEnabledInd = 1;
    s.nCell = 1;
    s.nActiveUe = 8;
    s.numUeSchdPerCellTTI = 4;
    s.initDefaults();
    s.associateAllToAllCells();
    std::fill(s.newDataActUe.begin(), s.newDataActUe.end(), static_cast<int8_t>(0));
    runAndCompare(s, "HarqAllReTx");
}

// Mixed new-tx and re-tx in one launch → both branches hit.
TEST_F(RoundRobinUeSelTest, HarqMixedNewDataAndReTx)
{
    Scenario s;
    s.harqEnabledInd = 1;
    s.nCell = 1;
    s.nActiveUe = 8;
    s.numUeSchdPerCellTTI = 4;
    s.initDefaults();
    s.associateAllToAllCells();
    for (uint16_t u = 0; u < s.nActiveUe; ++u) {
        s.newDataActUe[u] = static_cast<int8_t>(u % 2);  // even re-tx, odd new-tx
    }
    runAndCompare(s, "HarqMixedNewDataAndReTx");
}

// New-tx UEs with empty buffers → continue branch inside the new-tx path.
TEST_F(RoundRobinUeSelTest, HarqNewTxEmptyBuffer)
{
    Scenario s;
    s.harqEnabledInd = 1;
    s.nCell = 1;
    s.nActiveUe = 8;
    s.numUeSchdPerCellTTI = 4;
    s.wireBufferSize = true;
    s.initDefaults();
    s.associateAllToAllCells();
    std::fill(s.newDataActUe.begin(), s.newDataActUe.end(), static_cast<int8_t>(1));
    // UEs 0, 2 are new-tx with empty buffers → skipped inside the new-tx branch.
    s.bufferSize[0] = 0;
    s.bufferSize[2] = 0;
    runAndCompare(s, "HarqNewTxEmptyBuffer");
}

// Re-tx UEs must sort ahead of new-tx UEs (priority 0xFFFF wins).
TEST_F(RoundRobinUeSelTest, HarqRetxPriorityWins)
{
    Scenario s;
    s.harqEnabledInd = 1;
    s.nCell = 1;
    s.nActiveUe = 8;
    s.numUeSchdPerCellTTI = 4;
    s.initDefaults();
    s.associateAllToAllCells();
    // UEs 5 and 6 are re-tx; everyone else new-tx with lower priority.
    std::fill(s.newDataActUe.begin(), s.newDataActUe.end(), static_cast<int8_t>(1));
    s.newDataActUe[5] = 0;
    s.newDataActUe[6] = 0;
    auto schd = runAndCompare(s, "HarqRetxPriorityWins");
    // Both re-tx UEs must appear in the scheduled set (cell 0 slots).
    const bool has5 = std::find(schd.begin(), schd.end(), uint16_t{5}) != schd.end();
    const bool has6 = std::find(schd.begin(), schd.end(), uint16_t{6}) != schd.end();
    EXPECT_TRUE(has5) << "HarqRetxPriorityWins: re-tx UE 5 not scheduled";
    EXPECT_TRUE(has6) << "HarqRetxPriorityWins: re-tx UE 6 not scheduled";
}

// HARQ kernel priority-weight clamp on overflow.
TEST_F(RoundRobinUeSelTest, HarqPrioWeightClamp)
{
    Scenario s;
    s.harqEnabledInd = 1;
    s.nCell = 1;
    s.nActiveUe = 6;
    s.numUeSchdPerCellTTI = 2;
    s.prioWeightStep = 100;
    s.initDefaults();
    s.associateAllToAllCells();
    // All new-tx with weights near the ceiling so the un-selected ones clamp.
    std::fill(s.newDataActUe.begin(), s.newDataActUe.end(), static_cast<int8_t>(1));
    const uint16_t base = 65500;
    for (uint16_t u = 0; u < s.nActiveUe; ++u) {
        s.prioWeightActUe[u] = static_cast<uint16_t>(base - u);
    }
    runAndCompare(s, "HarqPrioWeightClamp");
}

// A cell with no associated UEs under HARQ → nAssocUeFound == 0 path in the
// HARQ kernel (the false direction of the `nAssocUeFound > 0` guard).
TEST_F(RoundRobinUeSelTest, HarqNoAssocUe)
{
    Scenario s;
    s.harqEnabledInd = 1;
    s.nCell = 1;
    s.nActiveUe = 4;
    s.numUeSchdPerCellTTI = 4;
    s.initDefaults();
    // No UE associated to the cell → the kernel finds zero candidates.
    std::fill(s.cellAssocActUe.begin(), s.cellAssocActUe.end(), static_cast<uint8_t>(0));
    runAndCompare(s, "HarqNoAssocUe");
}

// =====================================================================
// Multi-cell scale
// =====================================================================

// Single cell → smallest grid.
TEST_F(RoundRobinUeSelTest, MultiCellMinimal)
{
    Scenario s;
    s.nCell = 1;
    s.nActiveUe = 6;
    s.numUeSchdPerCellTTI = 4;
    s.initDefaults();
    s.associateAllToAllCells();
    runAndCompare(s, "MultiCellMinimal");
}

// Four cells → grid loop over multiple blocks.
TEST_F(RoundRobinUeSelTest, MultiCellTypical)
{
    Scenario s;
    s.nCell = 4;
    s.nActiveUe = 16;
    s.numUeSchdPerCellTTI = 4;
    s.initDefaults();   // UE u -> cell (u % 4): 4 UEs per cell
    runAndCompare(s, "MultiCellTypical");
}

// Maximum coordinated cell count → grid stress.
TEST_F(RoundRobinUeSelTest, MultiCellMax)
{
    Scenario s;
    s.nCell = cumac::maxNumCoorCells_;   // 20
    s.nActiveUe = 40;
    s.numUeSchdPerCellTTI = 2;
    s.initDefaults();   // UE u -> cell (u % 20): 2 UEs per cell
    runAndCompare(s, "MultiCellMax");
}

}  // namespace

// =====================================================================

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    const int rc = RUN_ALL_TESTS();

    return rc;
}
