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
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "cumac.h"
#include "4T4R/mcsSelectionLUT.cuh"
#include "4T4R/mcsSelectionLUTCpu.h"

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
device_ptr alloc_device_zeroed(size_t count)
{
    void* dev = nullptr;
    if (cudaMalloc(&dev, count * sizeof(T)) != cudaSuccess) {
        ADD_FAILURE() << "cudaMalloc failed in alloc_device_zeroed";
        return device_ptr(nullptr);
    }
    if (cudaMemset(dev, 0, count * sizeof(T)) != cudaSuccess) {
        ADD_FAILURE() << "cudaMemset failed in alloc_device_zeroed";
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
// Scenario owns all host- and device-side buffers backing one
// mcsSelectionLUT test run, plus the API structures that point into them.
//
// The defaults populate a small but valid 4TR configuration that every
// dispatch path will tolerate without crashing. Individual scenarios
// mutate fields before invoking setupAll() / runOnce*.
struct Scenario
{
    // ------- dimensions (defaults: small 4TR setup) -------
    uint16_t nCell                = 2;
    uint16_t nActiveUe            = 16;
    uint16_t nUe                  = 8;   // for 4TR: nCell * numUeSchdPerCellTTI
    uint8_t  numUeSchdPerCellTTI  = 4;
    uint16_t numUeForGrpPerCell   = 4;   // for 64TR sizing
    uint16_t nPrbGrp              = 4;
    uint8_t  nBsAnt               = 4;
    uint8_t  nUeAnt               = 2;

    // ------- mode flags -------
    uint8_t  allocType            = 1;
    uint8_t  mcsSelCqi            = 0;   // 0 = wbSinr, 1 = CQI
    uint8_t  harqEnabledInd       = 0;
    uint8_t  mcsSelLutType        = 0;   // 0 = L1T1B024, 1 = L1T1B050PRGS01_GTC25
    float    mcsSelSinrCapThr     = 25.99f;

    // ------- host-side arrays -------
    // Per-active-UE inputs (indexed by globalUidx)
    std::vector<float>    blerTargetActUe;
    std::vector<int8_t>   cqiActUe;
    std::vector<float>    wbSinr;            // size nActiveUe * nUeAnt
    std::vector<int8_t>   newDataActUe;
    std::vector<float>    beamformGainLastTx;
    std::vector<float>    beamformGainCurrTx;

    // Per-selected-UE inputs (indexed by uIdx)
    std::vector<int8_t>   tbErrLast;         // size nUe (4TR) or nActiveUe (64TR)
    std::vector<int16_t>  mcsSelSolLastTx;   // size nUe (4TR) or nActiveUe (64TR)
    std::vector<uint16_t> setSchdUePerCellTTI; // size nCell*numUeSchdPerCellTTI = nUe

    // Allocation solution: shape depends on allocType
    std::vector<int16_t>  allocSol;
    // MCS selection output buffer
    std::vector<int16_t>  mcsSelSol;
    // CPU output buffer (only meaningful when CPU oracle applies)
    std::vector<int16_t>  mcsSelSolCpu;

    // Wiring flags — these control whether GPU/CPU API structs route a
    // buffer in (vs. leaving it nullptr).
    bool wireBeamformGain         = false;
    bool wireBeamformGainSentinel = false;  // pin to -100.0 (inert sentinel)

    // ------- device buffers (RAII) -------
    device_ptr d_blerTargetActUe;
    device_ptr d_cqiActUe;
    device_ptr d_tbErrLast;
    device_ptr d_wbSinr;
    device_ptr d_setSchdUePerCellTTI;
    device_ptr d_newDataActUe;
    device_ptr d_mcsSelSolLastTx;
    device_ptr d_allocSol;
    device_ptr d_mcsSelSol;
    device_ptr d_beamformGainLastTx;
    device_ptr d_beamformGainCurrTx;

    // ------- API structures -------
    // GPU side: all pointers are device pointers
    cumac::cumacCellGrpPrms     prms{};
    cumac::cumacCellGrpUeStatus ueStatus{};
    cumac::cumacSchdSol         schdSol{};

    // CPU side: all pointers are host pointers (only used when the
    // CPU oracle applies — wbSinr mode on 4TR).
    cumac::cumacCellGrpPrms     prmsCpu{};
    cumac::cumacCellGrpUeStatus ueStatusCpu{};
    cumac::cumacSchdSol         schdSolCpu{};

    // -----------------------------------------------------------------
    // initDefaults() fills the host arrays with a deterministic
    // "every UE scheduled, every PRG allocated" baseline. Individual
    // scenarios mutate specific fields after calling this.
    void initDefaults()
    {
        const uint16_t perUeSize = (nBsAnt == 4) ? nUe : nActiveUe;

        // OLLA target BLER — modest non-zero so delta_down is meaningful.
        blerTargetActUe.assign(nActiveUe, 0.1f);

        // CQI input: mid-range CQI for most UEs. Specific scenarios
        // override individual entries for boundary cases.
        cqiActUe.assign(nActiveUe, 7);

        // Wideband SINR: above MCS 0 threshold but below the cap so
        // selectedMcs lands in the middle of the LUT.
        wbSinr.assign(static_cast<size_t>(nActiveUe) * nUeAnt, 10.0f);

        // newDataActUe: every UE is new-tx by default. HARQ scenarios flip.
        newDataActUe.assign(nActiveUe, 1);

        // beamform gain — only used when wireBeamformGain is true.
        // Sentinel mode pins both arrays to -100.0 so the "current/last
        // are valid" inner condition stays false and the delta line is
        // skipped (line 226).
        beamformGainLastTx.assign(nActiveUe, wireBeamformGainSentinel ? -100.0f : 0.0f);
        beamformGainCurrTx.assign(nActiveUe, wireBeamformGainSentinel ? -100.0f : 1.0f);

        // tbErrLast: mix of -1 (no prior tx), 0 (ok) and 1 (err) across
        // selected UEs to drive all three delta-update branches.
        tbErrLast.assign(perUeSize, -1);
        for (uint16_t i = 0; i < perUeSize; ++i) {
            if (i % 3 == 1) {
                tbErrLast[i] = 1;
            }
            else if (i % 3 == 2) tbErrLast[i] = 0;
        }

        // mcsSelSolLastTx: a valid MCS so the re-tx path writes a sane
        // value (the kernel just copies through).
        mcsSelSolLastTx.assign(perUeSize, 5);

        // setSchdUePerCellTTI: identity-ish mapping. Slot i in cell c gets
        // global UE (c * numUeSchdPerCellTTI + i). This means every UE is
        // scheduled to exactly one cell slot, which is the common case.
        setSchdUePerCellTTI.assign(nUe, 0xFFFFu);
        for (uint16_t c = 0; c < nCell; ++c) {
            for (uint16_t i = 0; i < numUeSchdPerCellTTI; ++i) {
                const uint16_t slot = c * numUeSchdPerCellTTI + i;
                const uint16_t globalUidx = c * numUeSchdPerCellTTI + i;
                if (slot < nUe && globalUidx < nActiveUe) {
                    setSchdUePerCellTTI[slot] = globalUidx;
                }
            }
        }

        // allocSol — shape differs by allocType:
        // type-0: nCell * nPrbGrp; allocSol[prg*nCell + c] = uIdx (or -1)
        //         we round-robin uIdx across the PRGs for each cell so
        //         every selected UE receives at least one PRG.
        // type-1: 2*perUeSize; [start, end) PRG range per UE.
        if (allocType == 0) {
            allocSol.assign(static_cast<size_t>(nCell) * nPrbGrp, -1);
            for (uint16_t p = 0; p < nPrbGrp; ++p) {
                for (uint16_t c = 0; c < nCell; ++c) {
                    // UE that owns this PRG in this cell = (c slot p%numUeSchdPerCellTTI)
                    const int16_t uIdx = c * numUeSchdPerCellTTI + (p % numUeSchdPerCellTTI);
                    if (uIdx < static_cast<int16_t>(nUe)) {
                        allocSol[static_cast<size_t>(p) * nCell + c] = uIdx;
                    }
                }
            }
        } else {
            allocSol.assign(static_cast<size_t>(2) * perUeSize, 0);
            for (uint16_t u = 0; u < perUeSize; ++u) {
                allocSol[2 * u]     = static_cast<int16_t>(u % nPrbGrp);
                allocSol[2 * u + 1] = static_cast<int16_t>((u % nPrbGrp) + 1);
            }
        }

        // mcsSelSol: pre-fill with a sentinel so the test can detect
        // whether the kernel wrote any entry.
        mcsSelSol.assign(perUeSize, -42);
        mcsSelSolCpu.assign(perUeSize, -42);
    }

    // -----------------------------------------------------------------
    void setupAll()
    {
        if (blerTargetActUe.empty()) {
            initDefaults();
        }

        d_blerTargetActUe   = alloc_and_copy(blerTargetActUe);
        d_cqiActUe          = alloc_and_copy(cqiActUe);
        d_tbErrLast         = alloc_and_copy(tbErrLast);
        d_wbSinr            = alloc_and_copy(wbSinr);
        d_setSchdUePerCellTTI = alloc_and_copy(setSchdUePerCellTTI);
        d_newDataActUe      = alloc_and_copy(newDataActUe);
        d_mcsSelSolLastTx   = alloc_and_copy(mcsSelSolLastTx);
        d_allocSol          = alloc_and_copy(allocSol);
        d_mcsSelSol         = alloc_and_copy(mcsSelSol);

        if (wireBeamformGain) {
            d_beamformGainLastTx = alloc_and_copy(beamformGainLastTx);
            d_beamformGainCurrTx = alloc_and_copy(beamformGainCurrTx);
        }

        wireApiStructs();
    }

    void wireApiStructs()
    {
        std::memset(&prms,        0, sizeof(prms));
        std::memset(&ueStatus,    0, sizeof(ueStatus));
        std::memset(&schdSol,     0, sizeof(schdSol));
        std::memset(&prmsCpu,     0, sizeof(prmsCpu));
        std::memset(&ueStatusCpu, 0, sizeof(ueStatusCpu));
        std::memset(&schdSolCpu,  0, sizeof(schdSolCpu));

        // ---- prms (GPU) ----
        prms.dlSchInd         = 1;
        prms.harqEnabledInd   = harqEnabledInd;
        prms.nCell            = nCell;
        prms.nUe              = nUe;
        prms.nActiveUe        = nActiveUe;
        prms.numUeSchdPerCellTTI = numUeSchdPerCellTTI;
        prms.numUeForGrpPerCell  = numUeForGrpPerCell;
        prms.nPrbGrp          = nPrbGrp;
        prms.nBsAnt           = nBsAnt;
        prms.nUeAnt           = nUeAnt;
        prms.allocType        = allocType;
        prms.mcsSelCqi        = mcsSelCqi;
        prms.mcsSelLutType    = mcsSelLutType;
        prms.mcsSelSinrCapThr = mcsSelSinrCapThr;
        prms.blerTargetActUe  = static_cast<float*>(d_blerTargetActUe.get());
        prms.wbSinr           = static_cast<float*>(d_wbSinr.get());

        // ---- ueStatus (GPU) ----
        ueStatus.cqiActUe   = static_cast<int8_t*>(d_cqiActUe.get());
        ueStatus.tbErrLast  = static_cast<int8_t*>(d_tbErrLast.get());
        ueStatus.newDataActUe   = static_cast<int8_t*>(d_newDataActUe.get());
        ueStatus.mcsSelSolLastTx = static_cast<int16_t*>(d_mcsSelSolLastTx.get());
        ueStatus.beamformGainLastTx = wireBeamformGain
            ? static_cast<float*>(d_beamformGainLastTx.get()) : nullptr;
        ueStatus.beamformGainCurrTx = wireBeamformGain
            ? static_cast<float*>(d_beamformGainCurrTx.get()) : nullptr;

        // ---- schdSol (GPU) ----
        schdSol.setSchdUePerCellTTI = static_cast<uint16_t*>(d_setSchdUePerCellTTI.get());
        schdSol.allocSol            = static_cast<int16_t*>(d_allocSol.get());
        schdSol.mcsSelSol           = static_cast<int16_t*>(d_mcsSelSol.get());

        // ---- CPU mirror (host pointers; only valid when the CPU oracle is used) ----
        prmsCpu = prms;
        prmsCpu.blerTargetActUe   = blerTargetActUe.data();
        prmsCpu.wbSinr            = wbSinr.data();
        ueStatusCpu.cqiActUe      = cqiActUe.data();
        ueStatusCpu.tbErrLast     = tbErrLast.data();
        ueStatusCpu.newDataActUe  = newDataActUe.data();
        ueStatusCpu.mcsSelSolLastTx = mcsSelSolLastTx.data();
        ueStatusCpu.beamformGainLastTx = wireBeamformGain
            ? beamformGainLastTx.data() : nullptr;
        ueStatusCpu.beamformGainCurrTx = wireBeamformGain
            ? beamformGainCurrTx.data() : nullptr;
        schdSolCpu.setSchdUePerCellTTI = setSchdUePerCellTTI.data();
        schdSolCpu.allocSol            = allocSol.data();
        schdSolCpu.mcsSelSol           = mcsSelSolCpu.data();
    }
};

// ---------------------------------------------------------------------
class McsSelectionLUTTest : public ::testing::Test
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

    // Run setup() + run() inside a scoped block so the destructor fires.
    // Verifies only structural invariants: every written MCS is in
    // {-1, 0..27}. Use this for scenarios where the CPU oracle does not
    // apply (CQI mode, nBsAnt != 4).
    void runOnce(Scenario& s, const std::string& scenName)
    {
        s.setupAll();
        const uint16_t perUeSize = (s.nBsAnt == 4) ? s.nUe : s.nActiveUe;
        {
            cumac::mcsSelectionLUT gpu(&s.prms, stream);
            gpu.setup(&s.ueStatus, &s.schdSol, &s.prms, stream);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess) << scenName;
            gpu.run(stream);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess) << scenName;
            gpu.debugLog();
        }
        auto out = copy_back<int16_t>(s.d_mcsSelSol, perUeSize);
        // Guard against a vacuous pass: the kernel must have written at least
        // one entry (i.e. some value differs from the -42 pre-fill sentinel).
        // Otherwise the per-element check below would tolerate an all-sentinel
        // buffer produced by a kernel that never ran.
        const bool anyWritten =
            std::any_of(out.begin(), out.end(), [](int16_t v) { return v != -42; });
        EXPECT_TRUE(anyWritten) << scenName << ": kernel wrote no MCS output";
        for (int16_t v : out) {
            // -42 is tolerated only for active-UE slots that stay unscheduled
            // in the 64TR scenarios (their globalUidx is never referenced);
            // every entry the kernel touches must be -1 or a valid MCS 0..27.
            EXPECT_TRUE(v == -1 || v == -42 || (v >= 0 && v <= 27)) << scenName;
        }
    }

    // Run the GPU and CPU side-by-side, compare element-wise. Only valid
    // when mcsSelCqi == 0 and nBsAnt == 4 (the CPU oracle's domain).
    void runWithCpuOracle(Scenario& s, const std::string& scenName)
    {
        ASSERT_EQ(s.mcsSelCqi, 0) << scenName << ": CPU oracle requires wbSinr mode";
        ASSERT_EQ(s.nBsAnt,    4) << scenName << ": CPU oracle requires 4T4R";
        s.setupAll();
        {
            cumac::mcsSelectionLUT    gpu(&s.prms,    stream);
            cumac::mcsSelectionLUTCpu cpu(&s.prmsCpu);
            gpu.setup(&s.ueStatus, &s.schdSol, &s.prms, stream);
            cpu.setup(&s.ueStatusCpu, &s.schdSolCpu, &s.prmsCpu);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess) << scenName;
            gpu.run(stream);
            cpu.run();
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess) << scenName;
            gpu.debugLog();
            cpu.debugLog();
        }
        auto outGpu = copy_back<int16_t>(s.d_mcsSelSol, s.nUe);
        for (uint16_t i = 0; i < s.nUe; ++i) {
            EXPECT_EQ(outGpu[i], s.mcsSelSolCpu[i])
                << scenName << " uIdx=" << i;
        }
    }
};

// =====================================================================
// Host coverage: constructor & kernelSelect dispatch matrix
// =====================================================================

// Constructor throws when allocType == 0 and nBsAnt != 4. Build a 64TR
// scenario and pass it to the constructor.
TEST_F(McsSelectionLUTTest, ctor_throw_type0_64TR)
{
    Scenario s;
    s.allocType = 0;
    s.nBsAnt    = 64;
    s.nUeAnt    = 4;
    s.nActiveUe = 8;
    s.nUe       = 8;
    s.numUeSchdPerCellTTI = 4;
    s.setupAll();

    bool thrown = false;
    try {
        cumac::mcsSelectionLUT obj(&s.prms, stream);
    } catch (const std::runtime_error& e) {
        thrown = true;
        EXPECT_NE(std::string(e.what()).find("type-0"), std::string::npos);
    }
    EXPECT_TRUE(thrown);
}

// kernelSelect() throws when allocType is not 0 or 1. The throw fires
// from inside setup() (which calls kernelSelect()), so wrap the setup
// call in the catch block.
TEST_F(McsSelectionLUTTest, dispatch_throw_invalid_allocType)
{
    Scenario s;
    s.allocType = 2;  // invalid
    s.setupAll();

    bool thrown = false;
    try {
        cumac::mcsSelectionLUT obj(&s.prms, stream);
        obj.setup(&s.ueStatus, &s.schdSol, &s.prms, stream);
        cudaStreamSynchronize(stream);
    } catch (const std::runtime_error& e) {
        thrown = true;
        EXPECT_NE(std::string(e.what()).find("invalid PRB allocation"),
                  std::string::npos);
    }
    EXPECT_TRUE(thrown);
}

// =====================================================================
// Kernel dispatch coverage (each of the 4 kernels)
// =====================================================================

// type-0 + CQI=1 → mcsSelSinrRepKernel_type0_cqi
TEST_F(McsSelectionLUTTest, dispatch_type0_cqi)
{
    Scenario s;
    s.allocType = 0;
    s.mcsSelCqi = 1;
    runOnce(s, "dispatch_type0_cqi");
}

// type-0 + CQI=0 → mcsSelSinrRepKernel_type0_wbSinr
TEST_F(McsSelectionLUTTest, dispatch_type0_wbSinr)
{
    Scenario s;
    s.allocType = 0;
    s.mcsSelCqi = 0;
    runWithCpuOracle(s, "dispatch_type0_wbSinr");
}

// type-1 + CQI=1 → mcsSelSinrRepKernel_type1_cqi
TEST_F(McsSelectionLUTTest, dispatch_type1_cqi)
{
    Scenario s;
    s.allocType = 1;
    s.mcsSelCqi = 1;
    runOnce(s, "dispatch_type1_cqi");
}

// type-1 + CQI=0 → mcsSelSinrRepKernel_type1_wbSinr
TEST_F(McsSelectionLUTTest, dispatch_type1_wbSinr)
{
    Scenario s;
    s.allocType = 1;
    s.mcsSelCqi = 0;
    runWithCpuOracle(s, "dispatch_type1_wbSinr");
}

// =====================================================================
// Per-kernel branch coverage — CQI kernels
// =====================================================================

// CQI kernel — cqiVal < 0 path: selectedMcs = 0 written.
TEST_F(McsSelectionLUTTest, type1_cqi_negative_cqi)
{
    Scenario s;
    s.allocType = 1;
    s.mcsSelCqi = 1;
    s.initDefaults();
    // All UEs report negative CQI → drives the cqiVal < 0 branch.
    std::fill(s.cqiActUe.begin(), s.cqiActUe.end(), static_cast<int8_t>(-1));
    runOnce(s, "type1_cqi_negative_cqi");
}

// CQI kernel — cqiVal == 0 path: avgSinrDB = minSinrCqiGPU[0].
TEST_F(McsSelectionLUTTest, type1_cqi_zero_cqi)
{
    Scenario s;
    s.allocType = 1;
    s.mcsSelCqi = 1;
    s.initDefaults();
    std::fill(s.cqiActUe.begin(), s.cqiActUe.end(), static_cast<int8_t>(0));
    runOnce(s, "type1_cqi_zero_cqi");
}

// CQI kernel — cqiVal == 15 path: avgSinrDB = minSinrCqiGPU[14].
TEST_F(McsSelectionLUTTest, type1_cqi_max_cqi)
{
    Scenario s;
    s.allocType = 1;
    s.mcsSelCqi = 1;
    s.initDefaults();
    std::fill(s.cqiActUe.begin(), s.cqiActUe.end(), static_cast<int8_t>(15));
    runOnce(s, "type1_cqi_max_cqi");
}

// type-0 CQI kernel — negative CQI to drive the cqiVal < 0 branch.
TEST_F(McsSelectionLUTTest, type0_cqi_negative_cqi)
{
    Scenario s;
    s.allocType = 0;
    s.mcsSelCqi = 1;
    s.initDefaults();
    std::fill(s.cqiActUe.begin(), s.cqiActUe.end(), static_cast<int8_t>(-1));
    runOnce(s, "type0_cqi_negative_cqi");
}

// type-0 CQI kernel — cqiVal == 0 branch.
TEST_F(McsSelectionLUTTest, type0_cqi_zero_cqi)
{
    Scenario s;
    s.allocType = 0;
    s.mcsSelCqi = 1;
    s.initDefaults();
    std::fill(s.cqiActUe.begin(), s.cqiActUe.end(), static_cast<int8_t>(0));
    runOnce(s, "type0_cqi_zero_cqi");
}

// type-0 CQI kernel — cqiVal == 15 branch.
TEST_F(McsSelectionLUTTest, type0_cqi_max_cqi)
{
    Scenario s;
    s.allocType = 0;
    s.mcsSelCqi = 1;
    s.initDefaults();
    std::fill(s.cqiActUe.begin(), s.cqiActUe.end(), static_cast<int8_t>(15));
    runOnce(s, "type0_cqi_max_cqi");
}

// =====================================================================
// Per-kernel branch coverage — wbSinr kernels (LUT type + beamform gain)
// =====================================================================

// type-1 wbSinr — LUT type 1 (L1T1B050PRGS01_GTC25GPU).
TEST_F(McsSelectionLUTTest, type1_wbSinr_lutType1)
{
    Scenario s;
    s.allocType     = 1;
    s.mcsSelCqi     = 0;
    s.mcsSelLutType = 1;
    runWithCpuOracle(s, "type1_wbSinr_lutType1");
}

// type-0 wbSinr — LUT type 1.
TEST_F(McsSelectionLUTTest, type0_wbSinr_lutType1)
{
    Scenario s;
    s.allocType     = 0;
    s.mcsSelCqi     = 0;
    s.mcsSelLutType = 1;
    runWithCpuOracle(s, "type0_wbSinr_lutType1");
}

// type-1 wbSinr — beamformGain valid (non-sentinel) so the delta path
// (line 227 / 404) fires and the gain delta is folded into avgSinrDB.
// The CPU oracle does not apply the gain delta the same way the GPU
// kernel does (compare CPU code @ mcsSelSinrRepKernel_type1_wbSinr —
// there is no beamformGain branch on the CPU side), so use the
// structural runOnce here.
TEST_F(McsSelectionLUTTest, type1_wbSinr_beamformGain_valid)
{
    Scenario s;
    s.allocType         = 1;
    s.mcsSelCqi         = 0;
    s.wireBeamformGain  = true;
    runOnce(s, "type1_wbSinr_beamformGain_valid");
}

// type-1 wbSinr — beamformGain wired but both sides at the -100.0
// sentinel, so the inner check is false and only the writeback line
// (line 229 / 406) fires.
TEST_F(McsSelectionLUTTest, type1_wbSinr_beamformGain_sentinel)
{
    Scenario s;
    s.allocType                 = 1;
    s.mcsSelCqi                 = 0;
    s.wireBeamformGain          = true;
    s.wireBeamformGainSentinel  = true;
    runOnce(s, "type1_wbSinr_beamformGain_sentinel");
}

// type-0 wbSinr — beamformGain valid.
TEST_F(McsSelectionLUTTest, type0_wbSinr_beamformGain_valid)
{
    Scenario s;
    s.allocType         = 0;
    s.mcsSelCqi         = 0;
    s.wireBeamformGain  = true;
    runOnce(s, "type0_wbSinr_beamformGain_valid");
}

// type-0 wbSinr — beamformGain wired but pinned at sentinel.
TEST_F(McsSelectionLUTTest, type0_wbSinr_beamformGain_sentinel)
{
    Scenario s;
    s.allocType                 = 0;
    s.mcsSelCqi                 = 0;
    s.wireBeamformGain          = true;
    s.wireBeamformGainSentinel  = true;
    runOnce(s, "type0_wbSinr_beamformGain_sentinel");
}

// type-1 wbSinr — drive the SINR cap branch by setting wbSinr way
// above mcsSelSinrCapThr. The cap clamps avgSinrDB to the threshold.
TEST_F(McsSelectionLUTTest, type1_wbSinr_sinr_cap)
{
    Scenario s;
    s.allocType   = 1;
    s.mcsSelCqi   = 0;
    s.initDefaults();
    // 10*log10(1e6) = 60 dB, well above 25.99 cap.
    std::fill(s.wbSinr.begin(), s.wbSinr.end(), 1e6f);
    runWithCpuOracle(s, "type1_wbSinr_sinr_cap");
}

// type-0 wbSinr — same SINR cap branch via type-0 path.
TEST_F(McsSelectionLUTTest, type0_wbSinr_sinr_cap)
{
    Scenario s;
    s.allocType   = 0;
    s.mcsSelCqi   = 0;
    s.initDefaults();
    std::fill(s.wbSinr.begin(), s.wbSinr.end(), 1e6f);
    runWithCpuOracle(s, "type0_wbSinr_sinr_cap");
}

// =====================================================================
// HARQ re-tx coverage (newDataActUe != nullptr && [globalUidx] == 0)
// =====================================================================

// type-1 wbSinr — HARQ enabled, every UE flagged as re-tx → the kernel
// copies mcsSelSolLastTx straight through.
TEST_F(McsSelectionLUTTest, type1_wbSinr_harq_retx_all)
{
    Scenario s;
    s.allocType      = 1;
    s.mcsSelCqi      = 0;
    s.harqEnabledInd = 1;
    s.initDefaults();
    std::fill(s.newDataActUe.begin(), s.newDataActUe.end(), static_cast<int8_t>(0));
    runWithCpuOracle(s, "type1_wbSinr_harq_retx_all");
}

// type-1 wbSinr — HARQ enabled with mixed new-tx and re-tx UEs.
TEST_F(McsSelectionLUTTest, type1_wbSinr_harq_mixed)
{
    Scenario s;
    s.allocType      = 1;
    s.mcsSelCqi      = 0;
    s.harqEnabledInd = 1;
    s.initDefaults();
    for (uint16_t u = 0; u < s.nActiveUe; ++u) {
        s.newDataActUe[u] = static_cast<int8_t>(u % 2);
    }
    runWithCpuOracle(s, "type1_wbSinr_harq_mixed");
}

// type-1 wbSinr — HARQ enabled re-tx with beamformGain wired in so the
// re-tx beamform writeback branch (line 256 / 433) fires.
TEST_F(McsSelectionLUTTest, type1_wbSinr_harq_retx_with_bf)
{
    Scenario s;
    s.allocType        = 1;
    s.mcsSelCqi        = 0;
    s.harqEnabledInd   = 1;
    s.wireBeamformGain = true;
    s.initDefaults();
    std::fill(s.newDataActUe.begin(), s.newDataActUe.end(), static_cast<int8_t>(0));
    runOnce(s, "type1_wbSinr_harq_retx_with_bf");
}

// type-0 wbSinr — HARQ enabled, all re-tx.
TEST_F(McsSelectionLUTTest, type0_wbSinr_harq_retx_all)
{
    Scenario s;
    s.allocType      = 0;
    s.mcsSelCqi      = 0;
    s.harqEnabledInd = 1;
    s.initDefaults();
    std::fill(s.newDataActUe.begin(), s.newDataActUe.end(), static_cast<int8_t>(0));
    runWithCpuOracle(s, "type0_wbSinr_harq_retx_all");
}

// type-0 wbSinr — HARQ retx with beamformGain wired in.
TEST_F(McsSelectionLUTTest, type0_wbSinr_harq_retx_with_bf)
{
    Scenario s;
    s.allocType        = 0;
    s.mcsSelCqi        = 0;
    s.harqEnabledInd   = 1;
    s.wireBeamformGain = true;
    s.initDefaults();
    std::fill(s.newDataActUe.begin(), s.newDataActUe.end(), static_cast<int8_t>(0));
    runOnce(s, "type0_wbSinr_harq_retx_with_bf");
}

// type-1 CQI — HARQ retx path.
TEST_F(McsSelectionLUTTest, type1_cqi_harq_retx_all)
{
    Scenario s;
    s.allocType      = 1;
    s.mcsSelCqi      = 1;
    s.harqEnabledInd = 1;
    s.initDefaults();
    std::fill(s.newDataActUe.begin(), s.newDataActUe.end(), static_cast<int8_t>(0));
    runOnce(s, "type1_cqi_harq_retx_all");
}

// type-0 CQI — HARQ retx path.
TEST_F(McsSelectionLUTTest, type0_cqi_harq_retx_all)
{
    Scenario s;
    s.allocType      = 0;
    s.mcsSelCqi      = 1;
    s.harqEnabledInd = 1;
    s.initDefaults();
    std::fill(s.newDataActUe.begin(), s.newDataActUe.end(), static_cast<int8_t>(0));
    runOnce(s, "type0_cqi_harq_retx_all");
}

// =====================================================================
// Edge cases — unscheduled UEs and empty allocations
// =====================================================================

// Some setSchdUePerCellTTI entries set to 0xFFFF — globalUidx stays
// 0xFFFF, drives the unscheduled-UE branch.
TEST_F(McsSelectionLUTTest, type1_wbSinr_unscheduled_ues)
{
    Scenario s;
    s.allocType = 1;
    s.mcsSelCqi = 0;
    s.initDefaults();
    // Mark even slots as unscheduled.
    for (uint16_t i = 0; i < s.nUe; i += 2) {
        s.setSchdUePerCellTTI[i] = 0xFFFFu;
    }
    runWithCpuOracle(s, "type1_wbSinr_unscheduled_ues");
}

// type-1 wbSinr — some UEs have empty PRG range (start == end) so
// numAllocPrg == 0 and the kernel writes mcsSelSol = -1 for them.
TEST_F(McsSelectionLUTTest, type1_wbSinr_empty_alloc_some_ues)
{
    Scenario s;
    s.allocType = 1;
    s.mcsSelCqi = 0;
    s.initDefaults();
    // UEs 0, 2, 4 have empty alloc; UEs 1, 3, 5, 6, 7 are allocated.
    for (uint16_t u = 0; u < s.nUe; u += 2) {
        s.allocSol[2*u]     = 0;
        s.allocSol[2*u + 1] = 0;  // empty range
    }
    runWithCpuOracle(s, "type1_wbSinr_empty_alloc_some_ues");
}

// type-0 wbSinr — drop all PRGs to -1 for some UE so it sees no
// allocation and mcsSelSol gets -1.
TEST_F(McsSelectionLUTTest, type0_wbSinr_empty_alloc_some_ues)
{
    Scenario s;
    s.allocType = 0;
    s.mcsSelCqi = 0;
    s.initDefaults();
    // Re-route every PRG to UE 0, so UEs 1..nUe-1 receive zero PRGs.
    for (uint16_t p = 0; p < s.nPrbGrp; ++p) {
        for (uint16_t c = 0; c < s.nCell; ++c) {
            s.allocSol[static_cast<size_t>(p) * s.nCell + c] = 0;
        }
    }
    runWithCpuOracle(s, "type0_wbSinr_empty_alloc_some_ues");
}

// type-0 CQI — same empty-alloc pattern under CQI mode.
TEST_F(McsSelectionLUTTest, type0_cqi_empty_alloc_some_ues)
{
    Scenario s;
    s.allocType = 0;
    s.mcsSelCqi = 1;
    s.initDefaults();
    for (uint16_t p = 0; p < s.nPrbGrp; ++p) {
        for (uint16_t c = 0; c < s.nCell; ++c) {
            s.allocSol[static_cast<size_t>(p) * s.nCell + c] = 0;
        }
    }
    runOnce(s, "type0_cqi_empty_alloc_some_ues");
}

// type-1 CQI — same empty-alloc pattern under CQI mode.
TEST_F(McsSelectionLUTTest, type1_cqi_empty_alloc_some_ues)
{
    Scenario s;
    s.allocType = 1;
    s.mcsSelCqi = 1;
    s.initDefaults();
    for (uint16_t u = 0; u < s.nUe; u += 2) {
        s.allocSol[2*u]     = 0;
        s.allocSol[2*u + 1] = 0;
    }
    runOnce(s, "type1_cqi_empty_alloc_some_ues");
}

// =====================================================================
// 64TR coverage — only type-1 + CQI∈{0,1} is reachable
// (allocType==0 throws in the constructor on 64TR, see ctor_throw_type0_64TR).
// =====================================================================

// 64TR + type-1 + wbSinr.
TEST_F(McsSelectionLUTTest, type1_wbSinr_64TR)
{
    Scenario s;
    s.allocType = 1;
    s.mcsSelCqi = 0;
    s.nBsAnt    = 64;
    s.nUeAnt    = 4;
    s.nActiveUe = 8;
    s.nUe       = 8;
    s.numUeSchdPerCellTTI = 4;
    s.numUeForGrpPerCell  = 4;
    runOnce(s, "type1_wbSinr_64TR");
}

// 64TR + type-1 + CQI.
TEST_F(McsSelectionLUTTest, type1_cqi_64TR)
{
    Scenario s;
    s.allocType = 1;
    s.mcsSelCqi = 1;
    s.nBsAnt    = 64;
    s.nUeAnt    = 4;
    s.nActiveUe = 8;
    s.nUe       = 8;
    s.numUeSchdPerCellTTI = 4;
    s.numUeForGrpPerCell  = 4;
    runOnce(s, "type1_cqi_64TR");
}

// 64TR + type-1 + wbSinr + HARQ retx — drives the 64TR mcsSelSolLastTx
// branch (line 439).
TEST_F(McsSelectionLUTTest, type1_wbSinr_64TR_harq_retx)
{
    Scenario s;
    s.allocType      = 1;
    s.mcsSelCqi      = 0;
    s.harqEnabledInd = 1;
    s.nBsAnt         = 64;
    s.nUeAnt         = 4;
    s.nActiveUe      = 8;
    s.nUe            = 8;
    s.numUeSchdPerCellTTI = 4;
    s.numUeForGrpPerCell  = 4;
    s.initDefaults();
    std::fill(s.newDataActUe.begin(), s.newDataActUe.end(), static_cast<int8_t>(0));
    runOnce(s, "type1_wbSinr_64TR_harq_retx");
}

// 64TR + type-1 + wbSinr + beamform gain valid + LUT type 1.
TEST_F(McsSelectionLUTTest, type1_wbSinr_64TR_bfGain_lut1)
{
    Scenario s;
    s.allocType        = 1;
    s.mcsSelCqi        = 0;
    s.mcsSelLutType    = 1;
    s.wireBeamformGain = true;
    s.nBsAnt           = 64;
    s.nUeAnt           = 4;
    s.nActiveUe        = 8;
    s.nUe              = 8;
    s.numUeSchdPerCellTTI = 4;
    s.numUeForGrpPerCell  = 4;
    runOnce(s, "type1_wbSinr_64TR_bfGain_lut1");
}

// 64TR + type-1 + CQI + HARQ retx — drives the 64TR mcsSelSolLastTx
// branch in the CQI kernel (line 347).
TEST_F(McsSelectionLUTTest, type1_cqi_64TR_harq_retx)
{
    Scenario s;
    s.allocType      = 1;
    s.mcsSelCqi      = 1;
    s.harqEnabledInd = 1;
    s.nBsAnt         = 64;
    s.nUeAnt         = 4;
    s.nActiveUe      = 8;
    s.nUe            = 8;
    s.numUeSchdPerCellTTI = 4;
    s.numUeForGrpPerCell  = 4;
    s.initDefaults();
    std::fill(s.newDataActUe.begin(), s.newDataActUe.end(), static_cast<int8_t>(0));
    runOnce(s, "type1_cqi_64TR_harq_retx");
}

// 64TR + type-1 + CQI + cqiVal<0 (drives 64TR mcsSelSol[globalUidx]=0).
TEST_F(McsSelectionLUTTest, type1_cqi_64TR_negative_cqi)
{
    Scenario s;
    s.allocType = 1;
    s.mcsSelCqi = 1;
    s.nBsAnt    = 64;
    s.nUeAnt    = 4;
    s.nActiveUe = 8;
    s.nUe       = 8;
    s.numUeSchdPerCellTTI = 4;
    s.numUeForGrpPerCell  = 4;
    s.initDefaults();
    std::fill(s.cqiActUe.begin(), s.cqiActUe.end(), static_cast<int8_t>(-1));
    runOnce(s, "type1_cqi_64TR_negative_cqi");
}

// 64TR — unscheduled-UE path.
TEST_F(McsSelectionLUTTest, type1_wbSinr_64TR_unscheduled)
{
    Scenario s;
    s.allocType = 1;
    s.mcsSelCqi = 0;
    s.nBsAnt    = 64;
    s.nUeAnt    = 4;
    s.nActiveUe = 8;
    s.nUe       = 8;
    s.numUeSchdPerCellTTI = 4;
    s.numUeForGrpPerCell  = 4;
    s.initDefaults();
    // Mark even slots as unscheduled.
    for (uint16_t i = 0; i < s.nUe; i += 2) {
        s.setSchdUePerCellTTI[i] = 0xFFFFu;
    }
    runOnce(s, "type1_wbSinr_64TR_unscheduled");
}

// 64TR + type-1 + wbSinr — UE is scheduled (globalUidx < 0xFFFF) but its
// PRG range is empty (start == end), so numAllocPrg == 0 inside the kernel
// and the kernel reaches the `else if (uIdx < nUe && globalUidx < 0xFFFF
// && prgIdx == 0)` branch with `nBsAnt != 4`, writing
// `mcsSelSol[globalUidx] = -1` (the 64TR-specific writeback at line 446).
TEST_F(McsSelectionLUTTest, type1_wbSinr_64TR_empty_alloc)
{
    Scenario s;
    s.allocType = 1;
    s.mcsSelCqi = 0;
    s.nBsAnt    = 64;
    s.nUeAnt    = 4;
    s.nActiveUe = 8;
    s.nUe       = 8;
    s.numUeSchdPerCellTTI = 4;
    s.numUeForGrpPerCell  = 4;
    s.initDefaults();
    // Zero out the PRG range for every other UE. They remain scheduled
    // (setSchdUePerCellTTI keeps a valid globalUidx) but numAllocPrg = 0.
    for (uint16_t u = 0; u < s.nActiveUe; u += 2) {
        s.allocSol[2 * u]     = 0;
        s.allocSol[2 * u + 1] = 0;
    }
    runOnce(s, "type1_wbSinr_64TR_empty_alloc");
}

// 64TR + type-1 + CQI — same scheduled-but-no-PRG path through the
// type1_cqi kernel, hitting `mcsSelSol[globalUidx] = -1` at line 354.
TEST_F(McsSelectionLUTTest, type1_cqi_64TR_empty_alloc)
{
    Scenario s;
    s.allocType = 1;
    s.mcsSelCqi = 1;
    s.nBsAnt    = 64;
    s.nUeAnt    = 4;
    s.nActiveUe = 8;
    s.nUe       = 8;
    s.numUeSchdPerCellTTI = 4;
    s.numUeForGrpPerCell  = 4;
    s.initDefaults();
    for (uint16_t u = 0; u < s.nActiveUe; u += 2) {
        s.allocSol[2 * u]     = 0;
        s.allocSol[2 * u + 1] = 0;
    }
    runOnce(s, "type1_cqi_64TR_empty_alloc");
}

}  // namespace

// =====================================================================

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    ::testing::FLAGS_gtest_death_test_style = "threadsafe";
    const int rc = RUN_ALL_TESTS();

    return rc;
}
