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
#include <cuComplex.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "cumac.h"
#include "tools/multiCellSinrCal.cuh"

namespace
{

// Sentinel pre-loaded into every output slot so untouched entries are provable.
constexpr float kSentinel = -777.0f;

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
// Scenario owns the host-side inputs for one multiCellSinrCal run.
//
// There is no CPU oracle for this module, so assertions are a mix of exact
// closed forms (reachable for identity channels without cross-cell
// interference: postEqSinr == 1/sigmaSqrd; for UL: sinVal^2/sigmaSqrd; for
// wideband: plain mean over PRGs) and structural invariants (finite,
// non-negative SINR for every associated UE; the pre-launch sentinel survives
// for every un-associated UE; SINR decreases when only the noise variance
// increases).
struct Scenario
{
    uint16_t nCell           = 2;
    uint16_t nActiveUe       = 4;
    uint16_t nPrbGrp         = 2;
    uint8_t  nBsAnt          = 4;
    uint8_t  nUeAnt          = 2;
    float    sigmaSqrd       = 0.25f;
    uint8_t  precodingScheme = 0;
    uint8_t  dlSchInd        = 1;
    uint8_t  columnMajor     = 1;

    std::vector<uint16_t>  cellId;          // [nCell], identity mapping
    std::vector<uint8_t>   cellAssoc;       // [nCell*nActiveUe]
    std::vector<cuComplex> estH;            // [nPrbGrp*nActiveUe*nCell*nBsAnt*nUeAnt]
    std::vector<cuComplex> prdMat;          // [nActiveUe*nPrbGrp*nBsAnt*nBsAnt]
    std::vector<float>     sinVal;          // [nActiveUe*nPrbGrp*nUeAnt]

    [[nodiscard]] size_t sinrCount() const
    {
        return static_cast<size_t>(nActiveUe) * nPrbGrp * nUeAnt;
    }

    [[nodiscard]] bool ueAssociated(uint16_t u) const
    {
        for (uint16_t c = 0; c < nCell; ++c) {
            if (cellAssoc[static_cast<size_t>(c) * nActiveUe + u]) {
                return true;
            }
        }
        return false;
    }

    // Round-robin association: UE u is served by cell (u % nCell) only, so no
    // two cells ever write the same UE's SINR slot.
    void associateRoundRobin()
    {
        cellId.resize(nCell);
        for (uint16_t c = 0; c < nCell; ++c) {
            cellId[c] = c;
        }
        cellAssoc.assign(static_cast<size_t>(nCell) * nActiveUe, 0);
        for (uint16_t u = 0; u < nActiveUe; ++u) {
            cellAssoc[static_cast<size_t>(u % nCell) * nActiveUe + u] = 1;
        }
    }

    // Serving-cell channel is an identity block (orthonormal columns) and all
    // cross-cell channels are zero, which keeps the interference-plus-noise
    // covariance at sigmaSqrd*I and makes the MMSE-IRC output exactly
    // 1/sigmaSqrd on every layer of every associated UE.
    void fillChannelIdentityNoInterference()
    {
        const size_t n = static_cast<size_t>(nPrbGrp) * nActiveUe * nCell * nBsAnt * nUeAnt;
        estH.assign(n, {0.0f, 0.0f});
        const size_t cellStride = static_cast<size_t>(nBsAnt) * nUeAnt;
        const size_t ueStride   = static_cast<size_t>(nCell) * cellStride;
        const size_t prgStride  = static_cast<size_t>(nActiveUe) * ueStride;
        for (uint16_t p = 0; p < nPrbGrp; ++p) {
            for (uint16_t u = 0; u < nActiveUe; ++u) {
                for (uint16_t c = 0; c < nCell; ++c) {
                    if (!cellAssoc[static_cast<size_t>(c) * nActiveUe + u]) {
                        continue;
                    }
                    for (uint8_t r = 0; r < nUeAnt; ++r) {
                        // identity block entry (r,r); layout-agnostic since
                        // both index conventions place it at r*(dim+1) apart
                        const size_t base = p * prgStride + u * ueStride + c * cellStride;
                        const size_t off  = columnMajor
                            ? (static_cast<size_t>(r) * nUeAnt + r)
                            : (static_cast<size_t>(r) * nBsAnt + r);
                        estH[base + off] = {1.0f, 0.0f};
                    }
                }
            }
        }
    }

    // Deterministic, well-conditioned channel on every cell-UE link so the
    // cross-cell interference summation contributes non-trivially and the
    // Gauss-Jordan elimination runs on a dense matrix.
    void fillChannelDense()
    {
        const size_t n = static_cast<size_t>(nPrbGrp) * nActiveUe * nCell * nBsAnt * nUeAnt;
        estH.resize(n);
        for (size_t i = 0; i < n; ++i) {
            const float phase = 0.13f * static_cast<float>(i % 97);
            estH[i].x = 0.6f * std::cos(phase);
            estH[i].y = 0.6f * std::sin(phase);
        }
    }

    // Identity precoder per (UE, PRG) so the SVD-precoded pipeline reduces to
    // the plain-channel pipeline and keeps the exact closed form valid.
    void fillPrecoderIdentity()
    {
        const size_t mat = static_cast<size_t>(nBsAnt) * nBsAnt;
        prdMat.assign(static_cast<size_t>(nActiveUe) * nPrbGrp * mat, {0.0f, 0.0f});
        for (uint16_t u = 0; u < nActiveUe; ++u) {
            for (uint16_t p = 0; p < nPrbGrp; ++p) {
                for (uint8_t r = 0; r < nBsAnt; ++r) {
                    prdMat[(static_cast<size_t>(u) * nPrbGrp + p) * mat
                           + static_cast<size_t>(r) * nBsAnt + r] = {1.0f, 0.0f};
                }
            }
        }
    }

    // Distinct, reproducible singular values for the UL closed form.
    void fillSingularValues()
    {
        const size_t n = sinrCount();
        sinVal.resize(n);
        for (size_t i = 0; i < n; ++i) {
            sinVal[i] = 1.0f + 0.25f * static_cast<float>(i % 5);
        }
    }
};

// ---------------------------------------------------------------------
class MultiCellSinrCalTest : public ::testing::Test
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

    // Build device buffers, construct + setup + run, copy the SINR array back.
    // withDebugLog additionally exercises the debug dump while the descriptor
    // and device buffers are still alive.
    std::vector<float> runNarrowband(Scenario& s, bool withDebugLog = false)
    {
        device_ptr dCellId = alloc_and_copy(s.cellId);
        device_ptr dAssoc  = alloc_and_copy(s.cellAssoc);
        device_ptr dEstH   = alloc_and_copy(s.estH);
        device_ptr dPrd    = alloc_and_copy(s.prdMat);
        device_ptr dSinVal = alloc_and_copy(s.sinVal);

        std::vector<float> sinrInit(s.sinrCount(), kSentinel);
        device_ptr dSinr = alloc_and_copy(sinrInit);

        cumac::cumacCellGrpPrms prms{};
        std::memset(&prms, 0, sizeof(prms));
        prms.dlSchInd        = s.dlSchInd;
        prms.nCell           = s.nCell;
        prms.nActiveUe       = s.nActiveUe;
        prms.nPrbGrp         = s.nPrbGrp;
        prms.nBsAnt          = s.nBsAnt;
        prms.nUeAnt          = s.nUeAnt;
        prms.sigmaSqrd       = s.sigmaSqrd;
        prms.precodingScheme = s.precodingScheme;
        prms.cellId          = static_cast<uint16_t*>(dCellId.get());
        prms.cellAssocActUe  = static_cast<uint8_t*>(dAssoc.get());
        prms.postEqSinr      = static_cast<float*>(dSinr.get());
        prms.estH_fr_actUe   = static_cast<cuComplex*>(dEstH.get());
        prms.prdMat_actUe    = static_cast<cuComplex*>(dPrd.get());
        prms.detMat_actUe    = nullptr;
        prms.sinVal_actUe    = static_cast<float*>(dSinVal.get());

        {
            cumac::multiCellSinrCal obj(&prms);
            obj.setup(&prms, s.columnMajor, stream);
            EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            obj.run(stream);
            EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            // Catches a launch failure that set the sticky error without
            // poisoning the stream (the sync alone would report success).
            EXPECT_EQ(cudaGetLastError(), cudaSuccess);
            if (withDebugLog) {
                obj.debugLog();
            }
        }

        return copy_back<float>(dSinr, s.sinrCount());
    }

    // Invalid dispatch combination: setup() must reject it inside the kernel
    // selection, and without a subsequent run() every output slot keeps the
    // pre-launch sentinel.
    std::vector<float> setupRejected(Scenario& s)
    {
        device_ptr dCellId = alloc_and_copy(s.cellId);
        device_ptr dAssoc  = alloc_and_copy(s.cellAssoc);

        std::vector<float> sinrInit(s.sinrCount(), kSentinel);
        device_ptr dSinr = alloc_and_copy(sinrInit);

        cumac::cumacCellGrpPrms prms{};
        std::memset(&prms, 0, sizeof(prms));
        prms.dlSchInd        = s.dlSchInd;
        prms.nCell           = s.nCell;
        prms.nActiveUe       = s.nActiveUe;
        prms.nPrbGrp         = s.nPrbGrp;
        prms.nBsAnt          = s.nBsAnt;
        prms.nUeAnt          = s.nUeAnt;
        prms.sigmaSqrd       = s.sigmaSqrd;
        prms.precodingScheme = s.precodingScheme;
        prms.cellId          = static_cast<uint16_t*>(dCellId.get());
        prms.cellAssocActUe  = static_cast<uint8_t*>(dAssoc.get());
        prms.postEqSinr      = static_cast<float*>(dSinr.get());

        {
            cumac::multiCellSinrCal obj(&prms);
            obj.setup(&prms, s.columnMajor, stream);
            EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            // run() is intentionally NOT called: the rejected combination
            // leaves no valid kernel selected.
        }

        return copy_back<float>(dSinr, s.sinrCount());
    }

    // Wideband entry point: seeds postEqSinr with caller-provided values,
    // runs multiCellWideBandSinrCalKernel via setup_wbSinr, returns wbSinr.
    // Mirrors the production call order (setup() first, then setup_wbSinr()):
    // only setup() populates the launch-config kernel arguments, so the
    // wideband entry is reachable strictly after a narrowband setup.
    std::vector<float> runWideband(Scenario& s,
                                   const std::vector<float>& postEqSeed,
                                   bool launchKernel = true)
    {
        device_ptr dSinr = alloc_and_copy(postEqSeed);
        std::vector<float> wbInit(static_cast<size_t>(s.nActiveUe) * s.nUeAnt, kSentinel);
        if (wbInit.empty()) wbInit.assign(1, kSentinel);   // keep a real buffer for nActiveUe==0
        device_ptr dWb = alloc_and_copy(wbInit);

        cumac::cumacCellGrpPrms prms{};
        std::memset(&prms, 0, sizeof(prms));
        prms.dlSchInd   = s.dlSchInd;
        prms.nActiveUe  = s.nActiveUe;
        prms.nPrbGrp    = s.nPrbGrp;
        prms.nUeAnt     = s.nUeAnt;
        prms.nBsAnt     = s.nBsAnt;
        prms.nCell      = s.nCell;
        prms.postEqSinr = static_cast<float*>(dSinr.get());
        prms.wbSinr     = static_cast<float*>(dWb.get());

        {
            cumac::multiCellSinrCal obj(&prms);
            // Narrowband setup with a valid dispatch combination initializes
            // the kernel-argument bindings; the seeded postEqSinr buffer is
            // left untouched because run() is not called in between.
            obj.setup(&prms, /*in_columnMajor=*/1, stream);
            EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            obj.setup_wbSinr(&prms, stream);
            EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            if (launchKernel) {
                obj.run(stream);
                EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
                EXPECT_EQ(cudaGetLastError(), cudaSuccess);
            }
        }

        return copy_back<float>(dWb, wbInit.size());
    }

    // Structural invariant: every associated UE got a finite, non-negative
    // SINR on every (PRG, layer); every un-associated UE kept the sentinel.
    void expectSinrInvariants(const Scenario& s, const std::vector<float>& sinr,
                              const std::string& name)
    {
        for (uint16_t u = 0; u < s.nActiveUe; ++u) {
            const bool assoc = s.ueAssociated(u);
            for (uint16_t p = 0; p < s.nPrbGrp; ++p) {
                for (uint8_t l = 0; l < s.nUeAnt; ++l) {
                    const size_t idx = (static_cast<size_t>(u) * s.nPrbGrp + p) * s.nUeAnt + l;
                    if (assoc) {
                        EXPECT_TRUE(std::isfinite(sinr[idx]))
                            << name << ": UE " << u << " PRG " << p << " layer "
                            << static_cast<int>(l) << " not finite";
                        EXPECT_GE(sinr[idx], -1e-3f)
                            << name << ": UE " << u << " negative SINR";
                        EXPECT_NE(sinr[idx], kSentinel)
                            << name << ": UE " << u << " never written";
                    } else {
                        EXPECT_FLOAT_EQ(sinr[idx], kSentinel)
                            << name << ": un-associated UE " << u << " was written";
                    }
                }
            }
        }
    }

    // Exact closed form for identity channel without cross-cell interference.
    void expectExactSinr(const Scenario& s, const std::vector<float>& sinr,
                         float expected, const std::string& name)
    {
        for (uint16_t u = 0; u < s.nActiveUe; ++u) {
            if (!s.ueAssociated(u)) {
                continue;
            }
            for (uint16_t p = 0; p < s.nPrbGrp; ++p) {
                for (uint8_t l = 0; l < s.nUeAnt; ++l) {
                    const size_t idx = (static_cast<size_t>(u) * s.nPrbGrp + p) * s.nUeAnt + l;
                    EXPECT_NEAR(sinr[idx], expected, 1e-3f * expected)
                        << name << ": UE " << u << " PRG " << p << " layer "
                        << static_cast<int>(l);
                }
            }
        }
    }
};

// =====================================================================
// Dispatch matrix: DL, no precoding, column-major
// =====================================================================

TEST_F(MultiCellSinrCalTest, DispatchDlNoPrdColMajorExactSinr)
{
    Scenario s;
    s.associateRoundRobin();
    s.fillChannelIdentityNoInterference();
    auto sinr = runNarrowband(s);
    expectSinrInvariants(s, sinr, "DispatchDlNoPrdColMajorExactSinr");
    expectExactSinr(s, sinr, 1.0f / s.sigmaSqrd, "DispatchDlNoPrdColMajorExactSinr");
}

// =====================================================================
// Dispatch matrix: DL, no precoding, row-major
// =====================================================================

TEST_F(MultiCellSinrCalTest, DispatchDlNoPrdRowMajorExactSinr)
{
    Scenario s;
    s.columnMajor = 0;
    s.associateRoundRobin();
    s.fillChannelIdentityNoInterference();
    auto sinr = runNarrowband(s);
    expectSinrInvariants(s, sinr, "DispatchDlNoPrdRowMajorExactSinr");
    expectExactSinr(s, sinr, 1.0f / s.sigmaSqrd, "DispatchDlNoPrdRowMajorExactSinr");
}

// =====================================================================
// Dispatch matrix: DL, SVD precoding, column-major
// =====================================================================

TEST_F(MultiCellSinrCalTest, DispatchDlSvdPrdColMajorExactSinr)
{
    Scenario s;
    s.precodingScheme = 1;
    s.associateRoundRobin();
    s.fillChannelIdentityNoInterference();
    s.fillPrecoderIdentity();
    auto sinr = runNarrowband(s);
    expectSinrInvariants(s, sinr, "DispatchDlSvdPrdColMajorExactSinr");
    expectExactSinr(s, sinr, 1.0f / s.sigmaSqrd, "DispatchDlSvdPrdColMajorExactSinr");
}

// =====================================================================
// Dispatch matrix: rejected combinations (setup selects no kernel; run() is
// never called afterwards, so the output sentinel must survive untouched)
// =====================================================================

TEST_F(MultiCellSinrCalTest, DispatchDlSvdPrdRowMajorRejected)
{
    Scenario s;
    s.precodingScheme = 1;
    s.columnMajor = 0;
    s.associateRoundRobin();
    auto sinr = setupRejected(s);
    for (size_t i = 0; i < sinr.size(); ++i) {
        EXPECT_FLOAT_EQ(sinr[i], kSentinel)
            << "DispatchDlSvdPrdRowMajorRejected: slot " << i << " modified";
    }
}

TEST_F(MultiCellSinrCalTest, DispatchDlInvalidPrecodingRejected)
{
    Scenario s;
    s.precodingScheme = 2;
    s.associateRoundRobin();
    auto sinr = setupRejected(s);
    for (size_t i = 0; i < sinr.size(); ++i) {
        EXPECT_FLOAT_EQ(sinr[i], kSentinel)
            << "DispatchDlInvalidPrecodingRejected: slot " << i << " modified";
    }
}

TEST_F(MultiCellSinrCalTest, DispatchUlNoPrdRejected)
{
    Scenario s;
    s.dlSchInd = 0;
    s.precodingScheme = 0;
    s.associateRoundRobin();
    auto sinr = setupRejected(s);
    for (size_t i = 0; i < sinr.size(); ++i) {
        EXPECT_FLOAT_EQ(sinr[i], kSentinel)
            << "DispatchUlNoPrdRejected: slot " << i << " modified";
    }
}

// =====================================================================
// Dispatch matrix: UL, SVD precoding
// =====================================================================

TEST_F(MultiCellSinrCalTest, DispatchUlSvdPrdExactSinr)
{
    Scenario s;
    s.dlSchInd = 0;
    s.precodingScheme = 1;
    s.associateRoundRobin();
    s.fillSingularValues();
    auto sinr = runNarrowband(s);
    expectSinrInvariants(s, sinr, "DispatchUlSvdPrdExactSinr");
    for (uint16_t u = 0; u < s.nActiveUe; ++u) {
        if (!s.ueAssociated(u)) {
            continue;
        }
        for (uint16_t p = 0; p < s.nPrbGrp; ++p) {
            for (uint8_t l = 0; l < s.nUeAnt; ++l) {
                const size_t idx = (static_cast<size_t>(u) * s.nPrbGrp + p) * s.nUeAnt + l;
                const float expected = s.sinVal[idx] * s.sinVal[idx] / s.sigmaSqrd;
                EXPECT_NEAR(sinr[idx], expected, 1e-3f * expected)
                    << "DispatchUlSvdPrdExactSinr: UE " << u;
            }
        }
    }
}

// =====================================================================
// Wideband entry point (setup_wbSinr -> multiCellWideBandSinrCalKernel)
// =====================================================================

TEST_F(MultiCellSinrCalTest, WidebandSinrEqualsPrgMean)
{
    Scenario s;
    s.nActiveUe = 4;
    s.nPrbGrp = 3;
    s.nUeAnt = 2;
    std::vector<float> seed(s.sinrCount());
    for (size_t i = 0; i < seed.size(); ++i) {
        seed[i] = 0.5f + 0.125f * static_cast<float>(i);
    }
    auto wb = runWideband(s, seed);
    for (uint16_t u = 0; u < s.nActiveUe; ++u) {
        for (uint8_t l = 0; l < s.nUeAnt; ++l) {
            float mean = 0.0f;
            for (uint16_t p = 0; p < s.nPrbGrp; ++p) {
                mean += seed[(static_cast<size_t>(u) * s.nPrbGrp + p) * s.nUeAnt + l];
            }
            mean /= s.nPrbGrp;
            EXPECT_NEAR(wb[static_cast<size_t>(u) * s.nUeAnt + l], mean, 1e-4f)
                << "WidebandSinrEqualsPrgMean: UE " << u << " layer " << static_cast<int>(l);
        }
    }
}

TEST_F(MultiCellSinrCalTest, WidebandSingleUe)
{
    Scenario s;
    s.nActiveUe = 1;
    s.nPrbGrp = 2;
    s.nUeAnt = 2;
    std::vector<float> seed(s.sinrCount(), 2.0f);
    auto wb = runWideband(s, seed);
    for (uint8_t l = 0; l < s.nUeAnt; ++l) {
        EXPECT_NEAR(wb[l], 2.0f, 1e-4f) << "WidebandSingleUe: layer " << static_cast<int>(l);
    }
}

// nActiveUe > 1024 forces a second thread block through the ceil-based grid
// sizing in setup_wbSinr.
TEST_F(MultiCellSinrCalTest, WidebandMultiBlockGrid)
{
    Scenario s;
    s.nActiveUe = 1500;
    s.nPrbGrp = 2;
    s.nUeAnt = 2;
    std::vector<float> seed(s.sinrCount(), 3.0f);
    auto wb = runWideband(s, seed);
    for (size_t i = 0; i < wb.size(); ++i) {
        EXPECT_NEAR(wb[i], 3.0f, 1e-4f) << "WidebandMultiBlockGrid: slot " << i;
    }
}

// nActiveUe == 0 yields a zero-block grid, which cuLaunchKernel would reject,
// so only the setup path is exercised and no kernel is launched. The wideband
// output must stay untouched.
TEST_F(MultiCellSinrCalTest, WidebandZeroActiveSetupOnly)
{
    Scenario s;
    s.nActiveUe = 0;
    s.nPrbGrp = 2;
    s.nUeAnt = 2;
    std::vector<float> seed(1, 0.0f);
    auto wb = runWideband(s, seed, /*launchKernel=*/false);
    EXPECT_FLOAT_EQ(wb[0], kSentinel) << "WidebandZeroActiveSetupOnly: buffer modified";
}

// =====================================================================
// Kernel branch coverage: DL no-precoding column-major
// =====================================================================

TEST_F(MultiCellSinrCalTest, NoPrdCmAllAssociated)
{
    Scenario s;
    s.nCell = 1;
    s.nActiveUe = 3;
    s.associateRoundRobin();   // single cell: every UE associated
    s.fillChannelIdentityNoInterference();
    auto sinr = runNarrowband(s);
    expectSinrInvariants(s, sinr, "NoPrdCmAllAssociated");
    expectExactSinr(s, sinr, 1.0f / s.sigmaSqrd, "NoPrdCmAllAssociated");
}

TEST_F(MultiCellSinrCalTest, NoPrdCmMixedAssociation)
{
    Scenario s;
    s.nCell = 2;
    s.nActiveUe = 5;
    s.associateRoundRobin();
    // Detach UE 4 from every cell: its sentinel must survive the launch.
    for (uint16_t c = 0; c < s.nCell; ++c) {
        s.cellAssoc[static_cast<size_t>(c) * s.nActiveUe + 4] = 0;
    }
    s.fillChannelIdentityNoInterference();
    auto sinr = runNarrowband(s);
    expectSinrInvariants(s, sinr, "NoPrdCmMixedAssociation");
}

// One cell has zero associated UEs: its blocks find nothing in the first
// association round and exit without writing anything.
TEST_F(MultiCellSinrCalTest, NoPrdCmEmptyCell)
{
    Scenario s;
    s.nCell = 2;
    s.nActiveUe = 3;
    s.associateRoundRobin();
    // Re-home every UE to cell 0 so cell 1 scans an all-zero association row.
    std::fill(s.cellAssoc.begin(), s.cellAssoc.end(), static_cast<uint8_t>(0));
    for (uint16_t u = 0; u < s.nActiveUe; ++u) {
        s.cellAssoc[u] = 1;
    }
    s.fillChannelIdentityNoInterference();
    auto sinr = runNarrowband(s);
    expectSinrInvariants(s, sinr, "NoPrdCmEmptyCell");
    expectExactSinr(s, sinr, 1.0f / s.sigmaSqrd, "NoPrdCmEmptyCell");
}

// nBsAnt = 16 caps the per-round UE budget at floor(1024/256) = 4, so six
// associated UEs force a second round through the while(cnt) loop.
TEST_F(MultiCellSinrCalTest, NoPrdCmMultiRound)
{
    Scenario s;
    s.nCell = 1;
    s.nActiveUe = 6;
    s.nPrbGrp = 1;
    s.nBsAnt = 16;
    s.nUeAnt = 4;
    s.associateRoundRobin();
    s.fillChannelIdentityNoInterference();
    auto sinr = runNarrowband(s);
    expectSinrInvariants(s, sinr, "NoPrdCmMultiRound");
    expectExactSinr(s, sinr, 1.0f / s.sigmaSqrd, "NoPrdCmMultiRound");
}

TEST_F(MultiCellSinrCalTest, NoPrdCmCrossCellInterference)
{
    Scenario s;
    s.nCell = 4;
    s.nActiveUe = 8;
    s.associateRoundRobin();
    s.fillChannelDense();
    auto sinr = runNarrowband(s);
    expectSinrInvariants(s, sinr, "NoPrdCmCrossCellInterference");
}

// Two identical launches that differ only in noise variance: every associated
// SINR must strictly decrease when sigmaSqrd grows.
TEST_F(MultiCellSinrCalTest, NoPrdCmSinrMonotonicWithNoise)
{
    Scenario sLow;
    sLow.sigmaSqrd = 0.25f;
    sLow.associateRoundRobin();
    sLow.fillChannelDense();
    auto lo = runNarrowband(sLow);

    Scenario sHigh;
    sHigh.sigmaSqrd = 4.0f;
    sHigh.associateRoundRobin();
    sHigh.fillChannelDense();
    auto hi = runNarrowband(sHigh);

    for (uint16_t u = 0; u < sLow.nActiveUe; ++u) {
        if (!sLow.ueAssociated(u)) {
            continue;
        }
        for (uint16_t p = 0; p < sLow.nPrbGrp; ++p) {
            for (uint8_t l = 0; l < sLow.nUeAnt; ++l) {
                const size_t idx = (static_cast<size_t>(u) * sLow.nPrbGrp + p) * sLow.nUeAnt + l;
                EXPECT_GT(lo[idx], hi[idx])
                    << "NoPrdCmSinrMonotonicWithNoise: UE " << u << " PRG " << p
                    << " layer " << static_cast<int>(l);
            }
        }
    }
}

// =====================================================================
// Kernel branch coverage: DL no-precoding row-major
// =====================================================================

TEST_F(MultiCellSinrCalTest, NoPrdRmCrossCellInterference)
{
    Scenario s;
    s.columnMajor = 0;
    s.nCell = 2;
    s.nActiveUe = 5;
    s.associateRoundRobin();
    for (uint16_t c = 0; c < s.nCell; ++c) {
        s.cellAssoc[static_cast<size_t>(c) * s.nActiveUe + 4] = 0;
    }
    s.fillChannelDense();
    auto sinr = runNarrowband(s);
    expectSinrInvariants(s, sinr, "NoPrdRmCrossCellInterference");
}

TEST_F(MultiCellSinrCalTest, NoPrdRmMultiRound)
{
    Scenario s;
    s.columnMajor = 0;
    s.nCell = 1;
    s.nActiveUe = 6;
    s.nPrbGrp = 1;
    s.nBsAnt = 16;
    s.nUeAnt = 4;
    s.associateRoundRobin();
    s.fillChannelIdentityNoInterference();
    auto sinr = runNarrowband(s);
    expectSinrInvariants(s, sinr, "NoPrdRmMultiRound");
    expectExactSinr(s, sinr, 1.0f / s.sigmaSqrd, "NoPrdRmMultiRound");
}

// =====================================================================
// Kernel branch coverage: DL SVD-precoding column-major
// =====================================================================

TEST_F(MultiCellSinrCalTest, SvdPrdCmCrossCellInterference)
{
    Scenario s;
    s.precodingScheme = 1;
    s.nCell = 2;
    s.nActiveUe = 5;
    s.associateRoundRobin();
    for (uint16_t c = 0; c < s.nCell; ++c) {
        s.cellAssoc[static_cast<size_t>(c) * s.nActiveUe + 4] = 0;
    }
    s.fillChannelDense();
    s.fillPrecoderIdentity();
    auto sinr = runNarrowband(s);
    expectSinrInvariants(s, sinr, "SvdPrdCmCrossCellInterference");
}

TEST_F(MultiCellSinrCalTest, SvdPrdCmMultiRound)
{
    Scenario s;
    s.precodingScheme = 1;
    s.nCell = 1;
    s.nActiveUe = 6;
    s.nPrbGrp = 1;
    s.nBsAnt = 16;
    s.nUeAnt = 4;
    s.associateRoundRobin();
    s.fillChannelIdentityNoInterference();
    s.fillPrecoderIdentity();
    auto sinr = runNarrowband(s);
    expectSinrInvariants(s, sinr, "SvdPrdCmMultiRound");
    expectExactSinr(s, sinr, 1.0f / s.sigmaSqrd, "SvdPrdCmMultiRound");
}

// =====================================================================
// Kernel branch coverage: UL SVD-precoding
// =====================================================================

TEST_F(MultiCellSinrCalTest, UlSvdMixedAssociation)
{
    Scenario s;
    s.dlSchInd = 0;
    s.precodingScheme = 1;
    s.nCell = 2;
    s.nActiveUe = 5;
    s.associateRoundRobin();
    for (uint16_t c = 0; c < s.nCell; ++c) {
        s.cellAssoc[static_cast<size_t>(c) * s.nActiveUe + 4] = 0;
    }
    s.fillSingularValues();
    auto sinr = runNarrowband(s);
    expectSinrInvariants(s, sinr, "UlSvdMixedAssociation");
}

TEST_F(MultiCellSinrCalTest, UlSvdMultiRound)
{
    Scenario s;
    s.dlSchInd = 0;
    s.precodingScheme = 1;
    s.nCell = 1;
    s.nActiveUe = 6;
    s.nPrbGrp = 1;
    s.nBsAnt = 16;
    s.nUeAnt = 4;
    s.associateRoundRobin();
    s.fillSingularValues();
    auto sinr = runNarrowband(s);
    expectSinrInvariants(s, sinr, "UlSvdMultiRound");
}

// =====================================================================
// Grid scale
// =====================================================================

TEST_F(MultiCellSinrCalTest, MultiCellMinimalGrid)
{
    Scenario s;
    s.nCell = 1;
    s.nActiveUe = 1;
    s.nPrbGrp = 1;
    s.associateRoundRobin();
    s.fillChannelIdentityNoInterference();
    auto sinr = runNarrowband(s);
    expectSinrInvariants(s, sinr, "MultiCellMinimalGrid");
    expectExactSinr(s, sinr, 1.0f / s.sigmaSqrd, "MultiCellMinimalGrid");
}

TEST_F(MultiCellSinrCalTest, MultiCellStressGrid)
{
    Scenario s;
    s.nCell = 8;
    s.nActiveUe = 16;
    s.nPrbGrp = 8;
    s.associateRoundRobin();
    s.fillChannelDense();
    auto sinr = runNarrowband(s);
    expectSinrInvariants(s, sinr, "MultiCellStressGrid");
}

// =====================================================================
// Debug dump
// =====================================================================

// debugLog() copies the SINR array back and writes sinr.txt; executing it
// with a fully populated array verifies it completes and produces a
// non-empty file (content is a log-scale dump, so no numeric oracle here).
TEST_F(MultiCellSinrCalTest, DebugLogWritesSinrFile)
{
    std::remove("sinr.txt");
    Scenario s;
    s.nCell = 1;
    s.nActiveUe = 2;
    s.associateRoundRobin();
    s.fillChannelIdentityNoInterference();
    auto sinr = runNarrowband(s, /*withDebugLog=*/true);
    expectSinrInvariants(s, sinr, "DebugLogWritesSinrFile");

    std::ifstream f("sinr.txt");
    EXPECT_TRUE(f.good()) << "DebugLogWritesSinrFile: sinr.txt not created";
    std::string line;
    std::getline(f, line);
    EXPECT_FALSE(line.empty()) << "DebugLogWritesSinrFile: sinr.txt is empty";
    f.close();
    std::remove("sinr.txt");
}

}  // namespace

// =====================================================================

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    const int rc = RUN_ALL_TESTS();

    return rc;
}
