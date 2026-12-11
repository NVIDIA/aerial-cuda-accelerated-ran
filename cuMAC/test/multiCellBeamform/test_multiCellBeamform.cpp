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
#include <memory>
#include <string>
#include <vector>

#include "cumac.h"
#include "64T64R/multiCellBeamform.cuh"

namespace
{

constexpr int kMaxLayer = cumac::maxNumLayerPerGrpDL_;   // 16
constexpr uint16_t kInvalidUe = 0xFFFF;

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

static bool allFinite(const std::vector<float>& v)
{
    return std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); });
}

static bool allFinite(const std::vector<cuComplex>& v)
{
    return std::all_of(v.begin(), v.end(),
                       [](cuComplex c) { return std::isfinite(c.x) && std::isfinite(c.y); });
}

static bool anyNonZero(const std::vector<cuComplex>& v)
{
    return std::any_of(v.begin(), v.end(),
                       [](cuComplex c) { return c.x != 0.0f || c.y != 0.0f; });
}

// ---------------------------------------------------------------------
// Scenario owns the host inputs for one multiCellBeamform run. initDefaults()
// builds a small, valid DL 64T64R configuration: a single cell whose first
// `numSched` UE slots hold sequential global UE ids, each with one layer, a
// full-band allocation, and a populated SRS channel estimate. Individual tests
// mutate fields (or the per-UE vectors) before calling the run helper.
//
// There is no CPU oracle for this module, so assertions are structural:
// finiteness, expected non-zero population, the SU-no-SRS identity fallback,
// and the documented difference between the two power-allocation schemes.
struct Scenario
{
    uint16_t nCell               = 1;
    uint16_t numUeForGrpPerCell  = 4;
    uint16_t nPrbGrp             = 2;
    uint8_t  nBsAnt              = 8;
    uint8_t  nUeAnt              = 2;
    uint8_t  bfPowAllocScheme    = 0;
    uint8_t  dlSchInd            = 1;
    uint8_t  allocType           = 1;
    float    zfCoeff             = 1.0f;

    uint16_t nActiveUe           = 0;   // set by initDefaults()

    // schdSol buffers (indexed by global UE id where noted)
    std::vector<uint16_t> setSchd;      // [nCell*numUeForGrpPerCell]
    std::vector<int16_t>  alloc;        // [2*nActiveUe] start/end PRG per UE
    std::vector<uint8_t>  layers;       // [nActiveUe] layerSelSol
    std::vector<uint16_t> order;        // [nActiveUe] ueOrderInGrp

    // per-cell SRS map + channel
    std::vector<std::vector<int32_t>>   srsMap;    // [nCell][nActiveUe]
    std::vector<std::vector<cuComplex>> srsChan;   // [nCell][nActiveUe*nPrbGrp*nBsAnt*nUeAnt]

    // Build a baseline where `numSched` UE slots per cell are populated.
    void initDefaults(uint16_t numSched = 2)
    {
        nActiveUe = static_cast<uint16_t>(nCell * numUeForGrpPerCell);

        setSchd.assign(static_cast<size_t>(nCell) * numUeForGrpPerCell, kInvalidUe);
        alloc.assign(static_cast<size_t>(2) * nActiveUe, 0);
        layers.assign(nActiveUe, 1);
        order.assign(nActiveUe, 0);

        for (uint16_t c = 0; c < nCell; ++c) {
            for (uint16_t i = 0; i < numSched && i < numUeForGrpPerCell; ++i) {
                const uint16_t ueId = static_cast<uint16_t>(c * numUeForGrpPerCell + i);
                setSchd[c * numUeForGrpPerCell + i] = ueId;
                alloc[2 * ueId]     = 0;
                alloc[2 * ueId + 1] = static_cast<int16_t>(nPrbGrp);   // full-band
                layers[ueId]        = 1;
                order[ueId]         = i;   // identity order within the cell's group
            }
        }

        const size_t perCellChan =
            static_cast<size_t>(nActiveUe) * nPrbGrp * nBsAnt * nUeAnt;
        srsMap.assign(nCell, std::vector<int32_t>(nActiveUe, -1));
        srsChan.assign(nCell, std::vector<cuComplex>(perCellChan, {0.0f, 0.0f}));
        for (uint16_t c = 0; c < nCell; ++c) {
            for (uint16_t ueId = 0; ueId < nActiveUe; ++ueId) {
                srsMap[c][ueId] = ueId;   // SRS present, slot == global UE id
            }
            fillChannel(c);
        }
    }

    // Deterministic, well-conditioned per-(UE,layer,antenna,PRG) channel so the
    // regularized Gram matrix is invertible and outputs stay finite.
    void fillChannel(uint16_t c)
    {
        const size_t prgStride = static_cast<size_t>(nBsAnt) * nUeAnt;
        const size_t ueStride  = static_cast<size_t>(nPrbGrp) * prgStride;
        for (uint16_t ueId = 0; ueId < nActiveUe; ++ueId) {
            for (uint16_t p = 0; p < nPrbGrp; ++p) {
                for (uint8_t l = 0; l < nUeAnt; ++l) {
                    for (uint8_t a = 0; a < nBsAnt; ++a) {
                        const float phase = 0.11f * a + 0.7f * l + 0.05f * ueId + 0.03f * p;
                        const size_t idx = static_cast<size_t>(ueId) * ueStride
                                         + static_cast<size_t>(p) * prgStride
                                         + static_cast<size_t>(l) * nBsAnt + a;
                        srsChan[c][idx].x = std::cos(phase) + 0.05f * a;
                        srsChan[c][idx].y = std::sin(phase);
                    }
                }
            }
        }
    }
};

struct RunResult
{
    std::vector<cuComplex> prdMat;
    std::vector<float>     bfGain;       // beamformGainCurrTx [nActiveUe]
    std::vector<float>     bfGainPrg;    // bfGainPrgCurrTx [nActiveUe*nPrbGrp]
};

// ---------------------------------------------------------------------
class MultiCellBeamformTest : public ::testing::Test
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

    // Build device buffers, construct + setup + run the kernel, copy outputs back.
    RunResult run(Scenario& s)
    {
        if (s.setSchd.empty()) {
            s.initDefaults();
        }

        const size_t prdN = static_cast<size_t>(s.nCell) * s.nPrbGrp * s.nBsAnt * kMaxLayer;

        // per-cell SRS channel + map device buffers
        std::vector<device_ptr> dChan, dMap;
        std::vector<cuComplex*> chanPtrs(s.nCell, nullptr);
        std::vector<int32_t*>   mapPtrs(s.nCell, nullptr);
        dChan.reserve(s.nCell);
        dMap.reserve(s.nCell);
        for (uint16_t c = 0; c < s.nCell; ++c) {
            dChan.push_back(alloc_and_copy(s.srsChan[c]));
            chanPtrs[c] = static_cast<cuComplex*>(dChan.back().get());
            dMap.push_back(alloc_and_copy(s.srsMap[c]));
            mapPtrs[c] = static_cast<int32_t*>(dMap.back().get());
        }
        device_ptr dChanPtrs = alloc_and_copy(chanPtrs);
        device_ptr dMapPtrs  = alloc_and_copy(mapPtrs);

        device_ptr dSetSchd = alloc_and_copy(s.setSchd);
        device_ptr dAlloc   = alloc_and_copy(s.alloc);
        device_ptr dLayers  = alloc_and_copy(s.layers);
        device_ptr dOrder   = alloc_and_copy(s.order);

        device_ptr dPrdMat   = alloc_device_zeroed<cuComplex>(prdN);
        device_ptr dBfGain   = alloc_device_zeroed<float>(s.nActiveUe);
        device_ptr dBfGainPrg = alloc_device_zeroed<float>(
            static_cast<size_t>(s.nActiveUe) * s.nPrbGrp);

        // A failed allocation above already raised ADD_FAILURE(); stop here
        // rather than handing null device pointers to setup()/run(), which
        // would bury the root cause under secondary CUDA errors. The returned
        // buffers are correctly sized so callers can index them safely.
        const bool missingPerCellPtrs =
            std::any_of(chanPtrs.begin(), chanPtrs.end(),
                        [](const cuComplex* ptr) { return ptr == nullptr; }) ||
            std::any_of(mapPtrs.begin(), mapPtrs.end(),
                        [](const int32_t* ptr) { return ptr == nullptr; });
        if (missingPerCellPtrs ||
            dChanPtrs == nullptr || dMapPtrs == nullptr || dSetSchd == nullptr ||
            dAlloc == nullptr || dLayers == nullptr || dOrder == nullptr ||
            dPrdMat == nullptr || dBfGain == nullptr || dBfGainPrg == nullptr) {
            ADD_FAILURE() << "device allocation failed, skipping kernel run";
            RunResult empty;
            empty.prdMat.assign(prdN, {0.0F, 0.0F});
            empty.bfGain.assign(s.nActiveUe, 0.0F);
            empty.bfGainPrg.assign(static_cast<size_t>(s.nActiveUe) * s.nPrbGrp, 0.0F);
            return empty;
        }

        cumac::cumacCellGrpPrms prms{};
        std::memset(&prms, 0, sizeof(prms));
        prms.dlSchInd          = s.dlSchInd;
        prms.allocType         = s.allocType;
        prms.nCell             = s.nCell;
        prms.nBsAnt            = s.nBsAnt;
        prms.nUeAnt            = s.nUeAnt;
        prms.nPrbGrp           = s.nPrbGrp;
        prms.numUeForGrpPerCell = s.numUeForGrpPerCell;
        prms.zfCoeff           = s.zfCoeff;
        prms.bfPowAllocScheme  = s.bfPowAllocScheme;
        prms.srsEstChan        = static_cast<cuComplex**>(dChanPtrs.get());
        prms.srsUeMap          = static_cast<int32_t**>(dMapPtrs.get());
        prms.prdMat            = static_cast<cuComplex*>(dPrdMat.get());

        cumac::cumacCellGrpUeStatus ue{};
        std::memset(&ue, 0, sizeof(ue));
        ue.beamformGainCurrTx = static_cast<float*>(dBfGain.get());
        ue.bfGainPrgCurrTx    = static_cast<float*>(dBfGainPrg.get());

        cumac::cumacSchdSol schd{};
        std::memset(&schd, 0, sizeof(schd));
        schd.setSchdUePerCellTTI = static_cast<uint16_t*>(dSetSchd.get());
        schd.allocSol            = static_cast<int16_t*>(dAlloc.get());
        schd.layerSelSol         = static_cast<uint8_t*>(dLayers.get());
        schd.ueOrderInGrp        = static_cast<uint16_t*>(dOrder.get());

        {
            cumac::multiCellBeamform obj(&prms);
            obj.setup(&ue, &schd, &prms, stream);
            EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            obj.run(stream);
            EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            // Catches a launch failure that set the sticky error without
            // poisoning the stream (the sync alone would report success).
            EXPECT_EQ(cudaGetLastError(), cudaSuccess);
        }

        RunResult r;
        r.prdMat    = copy_back<cuComplex>(dPrdMat, prdN);
        r.bfGain    = copy_back<float>(dBfGain, s.nActiveUe);
        r.bfGainPrg = copy_back<float>(dBfGainPrg, static_cast<size_t>(s.nActiveUe) * s.nPrbGrp);
        return r;
    }

    // Common structural checks: every output finite.
    void expectFinite(const RunResult& r, const std::string& name)
    {
        EXPECT_TRUE(allFinite(r.prdMat))    << name << ": prdMat has NaN/Inf";
        EXPECT_TRUE(allFinite(r.bfGain))    << name << ": beamformGainCurrTx has NaN/Inf";
        EXPECT_TRUE(allFinite(r.bfGainPrg)) << name << ": bfGainPrgCurrTx has NaN/Inf";
    }
};

// =====================================================================
// Constructor throw-path coverage (4 sanity checks)
// =====================================================================

TEST_F(MultiCellBeamformTest, CtorThrow4T4R)
{
    cumac::cumacCellGrpPrms prms{};
    std::memset(&prms, 0, sizeof(prms));
    prms.nBsAnt = 4; prms.allocType = 1; prms.dlSchInd = 1; prms.bfPowAllocScheme = 0;
    bool thrown = false;
    try {
        cumac::multiCellBeamform obj(&prms);
    } catch (const std::runtime_error& e) {
        thrown = true;
        EXPECT_NE(std::string(e.what()).find("4T4R"), std::string::npos);
    }
    EXPECT_TRUE(thrown);
}

TEST_F(MultiCellBeamformTest, CtorThrowAllocType0)
{
    cumac::cumacCellGrpPrms prms{};
    std::memset(&prms, 0, sizeof(prms));
    prms.nBsAnt = 64; prms.allocType = 0; prms.dlSchInd = 1; prms.bfPowAllocScheme = 0;
    bool thrown = false;
    try {
        cumac::multiCellBeamform obj(&prms);
    } catch (const std::runtime_error& e) {
        thrown = true;
        EXPECT_NE(std::string(e.what()).find("type-0"), std::string::npos);
    }
    EXPECT_TRUE(thrown);
}

TEST_F(MultiCellBeamformTest, CtorThrowUL)
{
    cumac::cumacCellGrpPrms prms{};
    std::memset(&prms, 0, sizeof(prms));
    prms.nBsAnt = 64; prms.allocType = 1; prms.dlSchInd = 0; prms.bfPowAllocScheme = 0;
    bool thrown = false;
    try {
        cumac::multiCellBeamform obj(&prms);
    } catch (const std::runtime_error& e) {
        thrown = true;
        EXPECT_NE(std::string(e.what()).find("DL"), std::string::npos);
    }
    EXPECT_TRUE(thrown);
}

TEST_F(MultiCellBeamformTest, CtorThrowInvalidBfPowScheme)
{
    cumac::cumacCellGrpPrms prms{};
    std::memset(&prms, 0, sizeof(prms));
    prms.nBsAnt = 64; prms.allocType = 1; prms.dlSchInd = 1; prms.bfPowAllocScheme = 2;
    bool thrown = false;
    try {
        cumac::multiCellBeamform obj(&prms);
    } catch (const std::runtime_error& e) {
        thrown = true;
        EXPECT_NE(std::string(e.what()).find("power allocation scheme"), std::string::npos);
    }
    EXPECT_TRUE(thrown);
}

// =====================================================================
// Valid construction + kernel execution — bfPowAllocScheme == 0
// =====================================================================

TEST_F(MultiCellBeamformTest, KernelBfPowScheme0Minimal)
{
    Scenario s;
    s.bfPowAllocScheme = 0;
    s.initDefaults(/*numSched=*/1);   // nLayersGrp = 1
    auto r = run(s);
    expectFinite(r, "KernelBfPowScheme0Minimal");
    EXPECT_TRUE(anyNonZero(r.prdMat)) << "KernelBfPowScheme0Minimal: no beamforming weights written";
}

TEST_F(MultiCellBeamformTest, KernelBfPowScheme0MultiLayer)
{
    Scenario s;
    s.bfPowAllocScheme = 0;
    s.initDefaults(/*numSched=*/2);   // nLayersGrp = 2 → Gauss-Jordan + reduce loop
    auto r = run(s);
    expectFinite(r, "KernelBfPowScheme0MultiLayer");
    EXPECT_TRUE(anyNonZero(r.prdMat));
}

TEST_F(MultiCellBeamformTest, KernelBfPowScheme0MultiCell)
{
    Scenario s;
    s.nCell = 2;
    s.bfPowAllocScheme = 0;
    s.initDefaults(/*numSched=*/2);
    auto r = run(s);
    expectFinite(r, "KernelBfPowScheme0MultiCell");
    EXPECT_TRUE(anyNonZero(r.prdMat));
}

// =====================================================================
// Valid construction + kernel execution — bfPowAllocScheme == 1
// =====================================================================

TEST_F(MultiCellBeamformTest, KernelBfPowScheme1Minimal)
{
    Scenario s;
    s.bfPowAllocScheme = 1;
    s.initDefaults(/*numSched=*/1);
    auto r = run(s);
    expectFinite(r, "KernelBfPowScheme1Minimal");
    EXPECT_TRUE(anyNonZero(r.prdMat));
}

TEST_F(MultiCellBeamformTest, KernelBfPowScheme1MultiLayer)
{
    Scenario s;
    s.bfPowAllocScheme = 1;
    s.initDefaults(/*numSched=*/2);
    auto r = run(s);
    expectFinite(r, "KernelBfPowScheme1MultiLayer");
    EXPECT_TRUE(anyNonZero(r.prdMat));
}

// The two power-allocation schemes must produce different per-UE gains when
// nLayersGrp >= 2 (equal-power-across-all-weights vs per-layer normalization).
TEST_F(MultiCellBeamformTest, BfPowSchemesDiffer)
{
    Scenario s0;
    s0.bfPowAllocScheme = 0;
    s0.initDefaults(/*numSched=*/2);
    auto r0 = run(s0);

    Scenario s1;
    s1.bfPowAllocScheme = 1;
    s1.initDefaults(/*numSched=*/2);
    auto r1 = run(s1);

    expectFinite(r0, "BfPowSchemesDiffer(scheme0)");
    expectFinite(r1, "BfPowSchemesDiffer(scheme1)");
    bool differ = false;
    for (size_t i = 0; i < r0.bfGain.size(); ++i) {
        if (std::fabs(r0.bfGain[i] - r1.bfGain[i]) > 1e-4f) { differ = true; break; }
    }
    EXPECT_TRUE(differ) << "BfPowSchemesDiffer: scheme 0 and 1 produced identical gains";
}

// =====================================================================
// beamformFeasible / SRS branches
// =====================================================================

TEST_F(MultiCellBeamformTest, SuMimoWithSrs)
{
    Scenario s;
    s.initDefaults(/*numSched=*/1);   // SRS present → beamformFeasible = 1
    auto r = run(s);
    expectFinite(r, "SuMimoWithSrs");
    EXPECT_TRUE(anyNonZero(r.prdMat));
}

// srsUeMap == -1 for the scheduled UE → beamformFeasible = 0 → identity-fallback
// path (kernel line 403). bfGainPrgCurrTx for that UE's allocation = -100.
TEST_F(MultiCellBeamformTest, SuMimoWithoutSrs)
{
    Scenario s;
    s.initDefaults(/*numSched=*/1);
    s.srsMap[0][0] = -1;              // UE 0 has no SRS estimate
    auto r = run(s);
    expectFinite(r, "SuMimoWithoutSrs");
    // UE 0 is allocated to all PRGs; every allocated PRG gain is the -100 sentinel.
    for (uint16_t p = 0; p < s.nPrbGrp; ++p) {
        EXPECT_FLOAT_EQ(r.bfGainPrg[0 * s.nPrbGrp + p], -100.0f)
            << "SuMimoWithoutSrs: PRG " << p << " not flagged infeasible";
    }
    EXPECT_FLOAT_EQ(r.bfGain[0], -100.0f) << "SuMimoWithoutSrs: avg gain not -100";
}

// One SRS UE and one no-SRS UE in the same group → the no-SRS UE forces
// beamformFeasible = 0 for the whole group, while the SRS UE still exercises
// the populated-SRS channel-copy branch (kernel line 246).
TEST_F(MultiCellBeamformTest, MixedSrsAndNoSrs)
{
    Scenario s;
    s.initDefaults(/*numSched=*/2);
    s.srsMap[0][1] = -1;              // UE 1 (second in group) has no SRS
    auto r = run(s);
    expectFinite(r, "MixedSrsAndNoSrs");
}

// =====================================================================
// Layer / UE composition branches
// =====================================================================

// All scheduled UEs report zero layers → nLayersGrp = 0, both big if-blocks skipped.
TEST_F(MultiCellBeamformTest, ZeroLayersGroup)
{
    Scenario s;
    s.initDefaults(/*numSched=*/2);
    std::fill(s.layers.begin(), s.layers.end(), static_cast<uint8_t>(0));
    auto r = run(s);
    expectFinite(r, "ZeroLayersGroup");
}

TEST_F(MultiCellBeamformTest, SingleLayerGroup)
{
    Scenario s;
    s.initDefaults(/*numSched=*/1);   // nLayersGrp = 1 → 1x1 inverse
    auto r = run(s);
    expectFinite(r, "SingleLayerGroup");
    EXPECT_TRUE(anyNonZero(r.prdMat));
}

// nLayersGrp == maxNumLayerPerGrpDL_ (16): full Gram/inverse path. Needs
// nBsAnt = 16 so blockDim (= nBsAnt*16 = 256) covers nLayersGrp*nLayersGrp = 256,
// and nUeAnt = 4 so four UEs of four layers each sum to 16.
TEST_F(MultiCellBeamformTest, MaxLayersGroup)
{
    Scenario s;
    s.nBsAnt = 16;
    s.nUeAnt = 4;
    s.numUeForGrpPerCell = 4;
    s.nPrbGrp = 1;
    s.bfPowAllocScheme = 0;
    s.initDefaults(/*numSched=*/4);
    std::fill(s.layers.begin(), s.layers.end(), static_cast<uint8_t>(4));  // 4*4 = 16
    auto r = run(s);
    expectFinite(r, "MaxLayersGroup");
    EXPECT_TRUE(anyNonZero(r.prdMat));
}

// Some setSchdUePerCellTTI entries are 0xFFFF (empty UE slots) → kernel line 212
// false branch and the final-aggregation break path.
TEST_F(MultiCellBeamformTest, EmptyUeSlot)
{
    Scenario s;
    s.numUeForGrpPerCell = 4;
    s.initDefaults(/*numSched=*/2);   // slots 2,3 are 0xFFFF
    auto r = run(s);
    expectFinite(r, "EmptyUeSlot");
}

// Every UE slot empty for the cell → numGrpUe = 0 edge case.
TEST_F(MultiCellBeamformTest, AllUeSlotsEmpty)
{
    Scenario s;
    s.initDefaults(/*numSched=*/2);
    std::fill(s.setSchd.begin(), s.setSchd.end(), kInvalidUe);
    auto r = run(s);
    expectFinite(r, "AllUeSlotsEmpty");
    // No UE scheduled → prdMat stays all-zero.
    EXPECT_FALSE(anyNonZero(r.prdMat)) << "AllUeSlotsEmpty: weights written for empty group";
}

// =====================================================================
// Allocation / PRB / scheduler-output branches
// =====================================================================

// UE allocated to a strict subset of PRGs → kernel line 213 is true for the
// in-range PRG block and false for the out-of-range PRG block, in one launch.
TEST_F(MultiCellBeamformTest, RbgInsideAndOutsideAlloc)
{
    Scenario s;
    s.nPrbGrp = 2;
    s.initDefaults(/*numSched=*/1);
    s.alloc[2 * 0]     = 0;
    s.alloc[2 * 0 + 1] = 1;           // UE 0 allocated to PRG 0 only
    auto r = run(s);
    expectFinite(r, "RbgInsideAndOutsideAlloc");
    // PRG 0 (in alloc) gets a real gain; PRG 1 (out of alloc) stays flushed at 0.
    EXPECT_FLOAT_EQ(r.bfGainPrg[0 * s.nPrbGrp + 1], 0.0f)
        << "RbgInsideAndOutsideAlloc: out-of-range PRG unexpectedly populated";
}

// ueOrderInGrp is the identity permutation → line 232 match path dominates.
TEST_F(MultiCellBeamformTest, UeOrderMatch)
{
    Scenario s;
    s.initDefaults(/*numSched=*/2);   // order = {0, 1}
    auto r = run(s);
    expectFinite(r, "UeOrderMatch");
    EXPECT_TRUE(anyNonZero(r.prdMat));
}

// Reversed ueOrderInGrp → line 232 takes the non-match branch before matching.
TEST_F(MultiCellBeamformTest, UeOrderMismatch)
{
    Scenario s;
    s.initDefaults(/*numSched=*/2);
    s.order[0] = 1;                   // UE 0 ordered second
    s.order[1] = 0;                   // UE 1 ordered first
    auto r = run(s);
    expectFinite(r, "UeOrderMismatch");
    EXPECT_TRUE(anyNonZero(r.prdMat));
}

// =====================================================================
// Multi-cell + scale
// =====================================================================

TEST_F(MultiCellBeamformTest, MultiCellMinimal)
{
    Scenario s;
    s.nCell = 1;
    s.nPrbGrp = 1;
    s.initDefaults(/*numSched=*/1);
    auto r = run(s);
    expectFinite(r, "MultiCellMinimal");
    EXPECT_TRUE(anyNonZero(r.prdMat));
}

TEST_F(MultiCellBeamformTest, MultiCellTypical)
{
    Scenario s;
    s.nCell = 2;
    s.nPrbGrp = 4;
    s.initDefaults(/*numSched=*/2);
    auto r = run(s);
    expectFinite(r, "MultiCellTypical");
    EXPECT_TRUE(anyNonZero(r.prdMat));
}

// Larger grid (kept well within co-residency for the kernel's grid-wide
// atomicCAS barrier): nCell*nPrbGrp = 4*8 = 32 blocks.
TEST_F(MultiCellBeamformTest, MultiCellLarge)
{
    Scenario s;
    s.nCell = 4;
    s.nPrbGrp = 8;
    s.numUeForGrpPerCell = 4;
    s.initDefaults(/*numSched=*/2);
    auto r = run(s);
    expectFinite(r, "MultiCellLarge");
    EXPECT_TRUE(anyNonZero(r.prdMat));
}

// numUeForGrpPerCell >= blockDim equivalent: a wide group so kernel line 210
// stays true across the low thread range while higher threads fall through.
TEST_F(MultiCellBeamformTest, WideUeGroup)
{
    Scenario s;
    s.nBsAnt = 8;                     // blockDim = 128
    s.numUeForGrpPerCell = 8;
    s.nPrbGrp = 1;
    s.initDefaults(/*numSched=*/4);   // 4 layers across the group
    auto r = run(s);
    expectFinite(r, "WideUeGroup");
    EXPECT_TRUE(anyNonZero(r.prdMat));
}

// Dedicated full Gauss-Jordan exercise: nLayersGrp = 4 with a well-conditioned
// Gram matrix (kernel lines 289-325 inner elimination loops).
TEST_F(MultiCellBeamformTest, KernelGaussJordanFull)
{
    Scenario s;
    s.nBsAnt = 8;
    s.nUeAnt = 2;
    s.numUeForGrpPerCell = 4;
    s.nPrbGrp = 1;
    s.bfPowAllocScheme = 0;
    s.initDefaults(/*numSched=*/2);
    std::fill(s.layers.begin(), s.layers.end(), static_cast<uint8_t>(2));  // 2 UEs * 2 = 4
    auto r = run(s);
    expectFinite(r, "KernelGaussJordanFull");
    EXPECT_TRUE(anyNonZero(r.prdMat));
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
