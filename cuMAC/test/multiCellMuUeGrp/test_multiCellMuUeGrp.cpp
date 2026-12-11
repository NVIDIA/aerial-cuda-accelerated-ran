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
#include <cstring>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "cumac.h"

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
// Scenario owns all the device buffers backing one multiCellMuUeGrp test run,
// plus the API structures wired to those buffers. The defaults populate a
// "small but valid" configuration that every kernel will tolerate without
// crashing. Individual scenarios mutate fields before calling setupAll().
struct Scenario
{
    // ------- dimensions -------
    uint16_t nCell                = 1;
    uint16_t nActiveUe            = 8;
    uint16_t numUeForGrpPerCell   = 8;
    uint8_t  numUeSchdPerCellTTI  = 8;
    uint16_t nPrbGrp              = 4;
    uint8_t  nBsAnt               = 4;
    uint8_t  nUeAnt               = 2;

    // ------- mode flags -------
    uint8_t  dlSchInd             = 1;
    uint8_t  ueGrpMode            = 0;
    uint8_t  allocType            = 1;
    uint8_t  harqEnabledInd       = 0;
    uint8_t  muGrpUpdate          = 1;
    uint8_t  semiStatFreqAlloc    = 0;

    // ------- thresholds / constants -------
    float    chanCorrThr          = 0.5f;
    float    srsSnrThr            = 0.0f;
    float    muGrpSrsSnrMaxGap    = 100.0f;
    float    muGrpSrsSnrSplitThr  = -100.0f;
    float    W                    = 1.0f;
    float    betaCoeff            = 1.0f;

    // ------- max per-group sizes (left at API defaults) -------
    uint8_t  nMaxUePerGrpUl       = 8;
    uint8_t  nMaxUePerGrpDl       = 16;
    uint8_t  nMaxLayerPerGrpUl    = 8;
    uint8_t  nMaxLayerPerGrpDl    = 16;
    uint8_t  nMaxLayerPerUeSuUl   = 4;
    uint8_t  nMaxLayerPerUeSuDl   = 4;
    uint8_t  nMaxLayerPerUeMuUl   = 2;
    uint8_t  nMaxLayerPerUeMuDl   = 2;
    uint8_t  nMaxUegPerCellDl     = 4;
    uint8_t  nMaxUegPerCellUl     = 4;

    // ------- host arrays that back device buffers -------
    std::vector<std::vector<uint16_t>> sortedUeListPerCell;     // [nCell][numUeForGrpPerCell]
    std::vector<std::vector<cuComplex>> srsEstChanPerCell;      // [nCell][numUeForGrpPerCell*nPrbGrp*nUeAnt*nBsAnt]
    std::vector<std::vector<int32_t>>  srsUeMapPerCell;         // [nCell][nActiveUe]
    std::vector<uint8_t>  cellAssocActUe;                       // [nCell*nActiveUe]
    std::vector<float>    srsWbSnr;                             // [nActiveUe]
    std::vector<float>    wbSinr;                               // [nActiveUe*nUeAnt]
    std::vector<int8_t>   riActUe;                              // [nActiveUe]
    std::vector<uint8_t>  muMimoInd;                            // [nActiveUe]
    std::vector<float>    avgRatesActUe;                        // [nActiveUe]
    std::vector<uint32_t> bufferSizeHost;                       // optional [nActiveUe]
    std::vector<int8_t>   newDataActUeHost;                     // optional [nActiveUe]
    std::vector<int16_t>  allocSolLastTxHost;                   // optional [2*nActiveUe]
    std::vector<uint8_t>  layerSelSolLastTxHost;                // optional [nActiveUe]
    std::vector<uint32_t> lastSchdSlotActUe;                    // [nActiveUe]
    std::vector<uint32_t> currSlotIdxPerCell;                   // [nCell]

    // Whether to wire bufferSize and HARQ buffers in. The harqEnabledInd flag
    // only governs the setup() branch; the actual buffers are wired here.
    bool bufferSizeWired  = false;
    bool harqBuffersWired = false;
    // When true, cellGrpUeStatus->riActUe is left as nullptr so the kernels
    // take the SRS-based SU-MIMO scheduling branch.
    bool riActUeNull      = false;

    // ------- device buffers (RAII) -------
    device_ptr d_sortedUeListPtrs;       // uint16_t** (host array of per-cell device ptrs)
    std::vector<device_ptr> d_sortedUeListPerCell;
    device_ptr d_srsEstChanPtrs;
    std::vector<device_ptr> d_srsEstChanPerCell;
    device_ptr d_srsUeMapPtrs;
    std::vector<device_ptr> d_srsUeMapPerCell;

    device_ptr d_cellAssocActUe;
    device_ptr d_srsWbSnr;
    device_ptr d_wbSinr;
    device_ptr d_riActUe;
    device_ptr d_muMimoInd;
    device_ptr d_avgRatesActUe;
    device_ptr d_bufferSize;
    device_ptr d_newDataActUe;
    device_ptr d_allocSolLastTx;
    device_ptr d_layerSelSolLastTx;
    device_ptr d_lastSchdSlotActUe;
    device_ptr d_currSlotIdxPerCell;

    // outputs
    device_ptr d_setSchdUePerCellTTI;
    device_ptr d_allocSol;
    device_ptr d_layerSelSol;
    device_ptr d_nSCID;
    device_ptr d_ueOrderInGrp;
    device_ptr d_muGrpList_numUeInGrp;
    device_ptr d_muGrpList_ueId;
    device_ptr d_muGrpList_subbandId;

    // The muGrpList struct must live in device memory: the kernels dereference
    // `pDynDescr->muGrpList->ueId` etc. on the device, so the *outer* pointer
    // has to be a device address. We keep a host shadow to populate the inner
    // pointers and copy it once after the inner buffers are allocated.
    cumac::multiCellMuGrpList muGrpListHost{};
    device_ptr d_muGrpList; // multiCellMuGrpList struct in device memory

    // API structures
    cumac::cumacCellGrpPrms     prms{};
    cumac::cumacCellGrpUeStatus ueStatus{};
    cumac::cumacSchdSol         schdSol{};

    // -----------------------------------------------------------------
    void initDefaults()
    {
        // sortedUeList: each cell's top-numUeForGrpPerCell UEs are 0,1,2,...
        sortedUeListPerCell.assign(nCell, std::vector<uint16_t>(numUeForGrpPerCell, 0xFFFF));
        for (uint16_t c = 0; c < nCell; ++c) {
            uint16_t cap = std::min<uint16_t>(numUeForGrpPerCell, nActiveUe);
            for (uint16_t i = 0; i < cap; ++i) {
                sortedUeListPerCell[c][i] = i;
            }
        }

        // srsUeMap: identity mapping (every UE has channel data at slot==ueIdx).
        srsUeMapPerCell.assign(nCell, std::vector<int32_t>(nActiveUe, 0));
        for (uint16_t c = 0; c < nCell; ++c) {
            for (uint16_t u = 0; u < nActiveUe; ++u) {
                srsUeMapPerCell[c][u] = static_cast<int32_t>(u);
            }
        }

        // srsEstChan: deterministic, mostly correlated channels so the
        // kernels exercise the "correlation > threshold" path on most UEs.
        // Layout per cell: numUeForGrpPerCell * nPrbGrp * nUeAnt * nBsAnt
        const size_t perCell =
            static_cast<size_t>(numUeForGrpPerCell) * nPrbGrp * nUeAnt * nBsAnt;
        srsEstChanPerCell.assign(nCell, std::vector<cuComplex>(perCell, {0.0f, 0.0f}));
        for (uint16_t c = 0; c < nCell; ++c) {
            for (uint16_t u = 0; u < numUeForGrpPerCell; ++u) {
                for (uint16_t p = 0; p < nPrbGrp; ++p) {
                    for (uint8_t a = 0; a < nUeAnt; ++a) {
                        for (uint8_t b = 0; b < nBsAnt; ++b) {
                            size_t idx =
                                static_cast<size_t>(u) * nPrbGrp * nUeAnt * nBsAnt
                                + static_cast<size_t>(p) * nUeAnt * nBsAnt
                                + static_cast<size_t>(a) * nBsAnt
                                + b;
                            // Encode a UE-dependent phase so different UEs have
                            // distinct channel vectors but stay highly correlated
                            // within the same cell.
                            float angle = static_cast<float>(u) * 0.05f
                                          + static_cast<float>(a) * 0.01f;
                            srsEstChanPerCell[c][idx].x = std::cos(angle) + 0.1f * b;
                            srsEstChanPerCell[c][idx].y = std::sin(angle);
                        }
                    }
                }
            }
        }

        // cellAssocActUe: each UE associated with cell (u % nCell).
        cellAssocActUe.assign(static_cast<size_t>(nCell) * nActiveUe, 0);
        for (uint16_t u = 0; u < nActiveUe; ++u) {
            cellAssocActUe[(u % nCell) * nActiveUe + u] = 1;
        }

        // SRS-wideband SNR: positive enough to mark every UE as MU-capable.
        srsWbSnr.assign(nActiveUe, 5.0f);

        // Per-layer SINR.
        wbSinr.assign(static_cast<size_t>(nActiveUe) * nUeAnt, 5.0f);

        // RI: every UE reports rank-1.
        riActUe.assign(nActiveUe, 1);

        // muMimoInd input: 0 by default (kernel decides MU-MIMO eligibility based on SNR).
        muMimoInd.assign(nActiveUe, 0);

        // Average rates: nonzero.
        avgRatesActUe.assign(nActiveUe, 1.0f);

        // Slot indices.
        lastSchdSlotActUe.assign(nActiveUe, 0u);
        currSlotIdxPerCell.assign(nCell, 1u);
    }

    void enableBufferSize(const std::vector<uint32_t>& bs)
    {
        ASSERT_EQ(bs.size(), static_cast<size_t>(nActiveUe));
        bufferSizeHost   = bs;
        bufferSizeWired  = true;
    }

    void enableHarq(const std::vector<int8_t>& newData,
                    const std::vector<int16_t>& allocLastTx,
                    const std::vector<uint8_t>& layerLastTx)
    {
        ASSERT_EQ(newData.size(),     static_cast<size_t>(nActiveUe));
        ASSERT_EQ(allocLastTx.size(), static_cast<size_t>(2 * nActiveUe));
        ASSERT_EQ(layerLastTx.size(), static_cast<size_t>(nActiveUe));
        harqEnabledInd       = 1;
        harqBuffersWired     = true;
        newDataActUeHost     = newData;
        allocSolLastTxHost   = allocLastTx;
        layerSelSolLastTxHost = layerLastTx;
    }

    // Allocate device buffers and wire all three API structs to them.
    void setupAll()
    {
        // Auto-call initDefaults() if the caller has not customized any host
        // array yet. This keeps trivial scenarios concise.
        if (sortedUeListPerCell.empty()) {
            initDefaults();
        }
        // Per-cell pointer arrays: allocate one device buffer per cell, collect
        // the device pointers in a host vector, copy that vector to device.
        std::vector<uint16_t*>  sortedUeListPtrsHost(nCell, nullptr);
        std::vector<cuComplex*> srsEstChanPtrsHost(nCell, nullptr);
        std::vector<int32_t*>   srsUeMapPtrsHost(nCell, nullptr);

        d_sortedUeListPerCell.clear();
        d_srsEstChanPerCell.clear();
        d_srsUeMapPerCell.clear();
        d_sortedUeListPerCell.reserve(nCell);
        d_srsEstChanPerCell.reserve(nCell);
        d_srsUeMapPerCell.reserve(nCell);

        for (uint16_t c = 0; c < nCell; ++c) {
            d_sortedUeListPerCell.push_back(alloc_and_copy(sortedUeListPerCell[c]));
            sortedUeListPtrsHost[c] =
                static_cast<uint16_t*>(d_sortedUeListPerCell.back().get());

            d_srsEstChanPerCell.push_back(alloc_and_copy(srsEstChanPerCell[c]));
            srsEstChanPtrsHost[c] =
                static_cast<cuComplex*>(d_srsEstChanPerCell.back().get());

            d_srsUeMapPerCell.push_back(alloc_and_copy(srsUeMapPerCell[c]));
            srsUeMapPtrsHost[c] =
                static_cast<int32_t*>(d_srsUeMapPerCell.back().get());
        }

        d_sortedUeListPtrs = alloc_and_copy(sortedUeListPtrsHost);
        d_srsEstChanPtrs   = alloc_and_copy(srsEstChanPtrsHost);
        d_srsUeMapPtrs     = alloc_and_copy(srsUeMapPtrsHost);

        d_cellAssocActUe   = alloc_and_copy(cellAssocActUe);
        d_srsWbSnr         = alloc_and_copy(srsWbSnr);
        d_wbSinr           = alloc_and_copy(wbSinr);
        d_riActUe          = alloc_and_copy(riActUe);
        d_muMimoInd        = alloc_and_copy(muMimoInd);
        d_avgRatesActUe    = alloc_and_copy(avgRatesActUe);
        d_lastSchdSlotActUe = alloc_and_copy(lastSchdSlotActUe);
        d_currSlotIdxPerCell = alloc_and_copy(currSlotIdxPerCell);

        if (bufferSizeWired) {
            d_bufferSize = alloc_and_copy(bufferSizeHost);
        }
        if (harqBuffersWired) {
            d_newDataActUe       = alloc_and_copy(newDataActUeHost);
            d_allocSolLastTx     = alloc_and_copy(allocSolLastTxHost);
            d_layerSelSolLastTx  = alloc_and_copy(layerSelSolLastTxHost);
        }

        // Outputs — allocate generously and pre-fill with sentinels so we can
        // detect whether the kernel actually wrote them.
        d_setSchdUePerCellTTI = alloc_device_zeroed<uint16_t>(
            static_cast<size_t>(nCell) * numUeForGrpPerCell);
        d_allocSol            = alloc_device_zeroed<int16_t>(2 * nActiveUe);
        d_layerSelSol         = alloc_device_zeroed<uint8_t>(nActiveUe);
        d_nSCID               = alloc_device_zeroed<uint8_t>(nActiveUe);
        d_ueOrderInGrp        = alloc_device_zeroed<uint16_t>(nActiveUe);

        // muGrpList is sized using API maxima — that's how production code
        // allocates these arrays since the kernels write into them via
        // maxNumCoorCells_ / maxNumUegPerCell_ strides.
        d_muGrpList_numUeInGrp = alloc_device_zeroed<uint16_t>(
            static_cast<size_t>(cumac::maxNumCoorCells_)
            * cumac::maxNumUegPerCell_);
        // Pre-fill ueId with 0xFFFF (sentinel) so that scenarios using
        // muGrpUpdate=0 — which skips the kernel's own ueId reset — see "no
        // UEGs yet" and break out of the UEG composition loop cleanly.
        d_muGrpList_ueId       = alloc_device_filled_bytes<uint16_t>(
            static_cast<size_t>(cumac::maxNumCoorCells_)
            * cumac::maxNumUegPerCell_ * cumac::maxNumLayerPerGrpDL_, 0xFF);
        // subbandId sentinel is -1 (all-0xFF bytes for int16_t two's complement).
        d_muGrpList_subbandId  = alloc_device_filled_bytes<int16_t>(
            static_cast<size_t>(cumac::maxNumCoorCells_)
            * cumac::maxNumUegPerCell_, 0xFF);

        muGrpListHost.numUeInGrp = static_cast<uint16_t*>(d_muGrpList_numUeInGrp.get());
        muGrpListHost.ueId       = static_cast<uint16_t*>(d_muGrpList_ueId.get());
        muGrpListHost.subbandId  = static_cast<int16_t*>(d_muGrpList_subbandId.get());

        // Stage the muGrpList struct itself in device memory so the kernel can
        // dereference `pDynDescr->muGrpList->ueId` from the device side.
        void* d_muGrpListRaw = nullptr;
        ASSERT_EQ(cudaMalloc(&d_muGrpListRaw, sizeof(cumac::multiCellMuGrpList)),
                  cudaSuccess);
        // Take ownership immediately: if the copy below fails, ASSERT_* returns
        // from this function and the RAII holder still frees the allocation.
        d_muGrpList = device_ptr(d_muGrpListRaw);
        ASSERT_EQ(cudaMemcpy(d_muGrpListRaw, &muGrpListHost,
                             sizeof(cumac::multiCellMuGrpList),
                             cudaMemcpyHostToDevice),
                  cudaSuccess);

        wireApiStructs();
    }

    void wireApiStructs()
    {
        std::memset(&prms,     0, sizeof(prms));
        std::memset(&ueStatus, 0, sizeof(ueStatus));
        std::memset(&schdSol,  0, sizeof(schdSol));

        // ---- prms ----
        prms.dlSchInd            = dlSchInd;
        prms.ueGrpMode           = ueGrpMode;
        prms.allocType           = allocType;
        prms.harqEnabledInd      = harqEnabledInd;
        prms.muGrpUpdate         = muGrpUpdate;
        prms.semiStatFreqAlloc   = semiStatFreqAlloc;
        prms.nCell               = nCell;
        prms.nActiveUe           = nActiveUe;
        prms.nPrbGrp             = nPrbGrp;
        prms.nBsAnt              = nBsAnt;
        prms.nUeAnt              = nUeAnt;
        prms.numUeForGrpPerCell  = numUeForGrpPerCell;
        prms.numUeSchdPerCellTTI = numUeSchdPerCellTTI;
        prms.nMaxUePerGrpUl      = nMaxUePerGrpUl;
        prms.nMaxUePerGrpDl      = nMaxUePerGrpDl;
        prms.nMaxLayerPerGrpUl   = nMaxLayerPerGrpUl;
        prms.nMaxLayerPerGrpDl   = nMaxLayerPerGrpDl;
        prms.nMaxLayerPerUeSuUl  = nMaxLayerPerUeSuUl;
        prms.nMaxLayerPerUeSuDl  = nMaxLayerPerUeSuDl;
        prms.nMaxLayerPerUeMuUl  = nMaxLayerPerUeMuUl;
        prms.nMaxLayerPerUeMuDl  = nMaxLayerPerUeMuDl;
        prms.nMaxUegPerCellDl    = nMaxUegPerCellDl;
        prms.nMaxUegPerCellUl    = nMaxUegPerCellUl;
        prms.muGrpSrsSnrMaxGap   = muGrpSrsSnrMaxGap;
        prms.muGrpSrsSnrSplitThr = muGrpSrsSnrSplitThr;
        prms.chanCorrThr         = chanCorrThr;
        prms.srsSnrThr           = srsSnrThr;
        prms.W                   = W;
        prms.betaCoeff           = betaCoeff;
        prms.currSlotIdxPerCell  = static_cast<uint32_t*>(d_currSlotIdxPerCell.get());
        prms.srsEstChan          = static_cast<cuComplex**>(d_srsEstChanPtrs.get());
        prms.srsUeMap            = static_cast<int32_t**>(d_srsUeMapPtrs.get());
        prms.srsWbSnr            = static_cast<float*>(d_srsWbSnr.get());
        prms.wbSinr              = static_cast<float*>(d_wbSinr.get());
        prms.cellAssocActUe      = static_cast<uint8_t*>(d_cellAssocActUe.get());

        // ---- ueStatus ----
        ueStatus.avgRatesActUe     = static_cast<float*>(d_avgRatesActUe.get());
        ueStatus.riActUe           = riActUeNull
            ? nullptr : static_cast<int8_t*>(d_riActUe.get());
        ueStatus.lastSchdSlotActUe = static_cast<uint32_t*>(d_lastSchdSlotActUe.get());
        ueStatus.bufferSize        = bufferSizeWired
            ? static_cast<uint32_t*>(d_bufferSize.get()) : nullptr;
        ueStatus.newDataActUe      = harqBuffersWired
            ? static_cast<int8_t*>(d_newDataActUe.get()) : nullptr;
        ueStatus.allocSolLastTx    = harqBuffersWired
            ? static_cast<int16_t*>(d_allocSolLastTx.get()) : nullptr;
        ueStatus.layerSelSolLastTx = harqBuffersWired
            ? static_cast<uint8_t*>(d_layerSelSolLastTx.get()) : nullptr;

        // ---- schdSol ----
        schdSol.sortedUeList        = static_cast<uint16_t**>(d_sortedUeListPtrs.get());
        schdSol.muMimoInd           = static_cast<uint8_t*>(d_muMimoInd.get());
        schdSol.setSchdUePerCellTTI = static_cast<uint16_t*>(d_setSchdUePerCellTTI.get());
        schdSol.allocSol            = static_cast<int16_t*>(d_allocSol.get());
        schdSol.layerSelSol         = static_cast<uint8_t*>(d_layerSelSol.get());
        schdSol.nSCID               = static_cast<uint8_t*>(d_nSCID.get());
        schdSol.ueOrderInGrp        = static_cast<uint16_t*>(d_ueOrderInGrp.get());
        schdSol.muGrpList           = static_cast<cumac::multiCellMuGrpList*>(d_muGrpList.get());
    }
};

// ---------------------------------------------------------------------
class MultiCellMuUeGrpTest : public ::testing::Test
{
protected:
    cudaStream_t stream{};

    void SetUp() override
    {
        ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    }
    void TearDown() override
    {
        cudaStreamDestroy(stream);
    }

    // Run setup() + run() inside a scoped block so the destructor fires.
    void runOnce(Scenario& s, const std::string& scenName)
    {
        s.setupAll();
        {
            cumac::multiCellMuUeGrp obj(&s.prms);
            obj.setup(&s.ueStatus, &s.schdSol, &s.prms, stream);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess) << scenName;
            obj.run(stream);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess) << scenName;
            obj.debugLog();
        }
        // Sanity: copy back the setSchdUePerCellTTI buffer to ensure the kernel
        // actually wrote into it (or left it at the default sentinel pattern).
        auto out = copy_back<uint16_t>(s.d_setSchdUePerCellTTI,
                                       static_cast<size_t>(s.nCell)
                                       * s.numUeForGrpPerCell);
        // Structural invariant: any value other than 0xFFFF must be a valid
        // active UE index in [0, nActiveUe).
        for (uint16_t v : out) {
            if (v != 0xFFFF) {
                EXPECT_LT(v, s.nActiveUe) << scenName;
            }
        }
    }
};

// =====================================================================
// Dispatch matrix coverage (kernelSelect 4 paths) + the two host throws.
// =====================================================================

// ueGrpMode=0, DL=1 → multiCellMuUeGrpKernel_dl_dynPerTTI.
TEST_F(MultiCellMuUeGrpTest, dl_dynPerTTI)
{
    Scenario s;
    s.ueGrpMode = 0;
    s.dlSchInd  = 1;
    runOnce(s, "dl_dynPerTTI");
}

// ueGrpMode=0, DL=0 → multiCellMuUeGrpKernel_ul_dynPerTTI.
TEST_F(MultiCellMuUeGrpTest, ul_dynPerTTI)
{
    Scenario s;
    s.ueGrpMode = 0;
    s.dlSchInd  = 0;
    runOnce(s, "ul_dynPerTTI");
}

// ueGrpMode=1, DL=1 → multiCellMuUeGrpKernel_dl_semiStatic.
TEST_F(MultiCellMuUeGrpTest, dl_semiStatic)
{
    Scenario s;
    s.ueGrpMode        = 1;
    s.dlSchInd         = 1;
    s.muGrpUpdate      = 1;
    s.semiStatFreqAlloc = 1;
    runOnce(s, "dl_semiStatic");
}

// ueGrpMode=1, DL=0 → kernelSelect throws std::runtime_error.
// kernelSelect() is called from inside setup(), so setup() should re-throw.
TEST_F(MultiCellMuUeGrpTest, dispatch_throw)
{
    Scenario s;
    s.ueGrpMode = 1;
    s.dlSchInd  = 0;
    s.setupAll();

    bool thrown = false;
    try {
        cumac::multiCellMuUeGrp obj(&s.prms);
        obj.setup(&s.ueStatus, &s.schdSol, &s.prms, stream);
    } catch (const std::runtime_error& e) {
        thrown = true;
        EXPECT_NE(std::string(e.what()).find("not supported for UL"), std::string::npos);
    }
    EXPECT_TRUE(thrown);
}

// ctor throws when allocType == 0.
TEST_F(MultiCellMuUeGrpTest, ctor_throw_allocType0)
{
    Scenario s;
    s.allocType = 0;
    s.setupAll();

    bool thrown = false;
    try {
        cumac::multiCellMuUeGrp obj(&s.prms);
    } catch (const std::runtime_error& e) {
        thrown = true;
        EXPECT_NE(std::string(e.what()).find("type-0 allocation"), std::string::npos);
    }
    EXPECT_TRUE(thrown);
}

// setup() throws when numUeForGrpPerCell > maxNumUeForGrpPerCell_.
TEST_F(MultiCellMuUeGrpTest, setup_throw_numUeForGrp)
{
    Scenario s;
    // Build a valid scenario first so device buffers exist.
    s.setupAll();
    // Now mutate the prms to push numUeForGrpPerCell over the limit. The
    // kernel will not actually run; setup() throws before kernelSelect().
    s.prms.numUeForGrpPerCell = cumac::maxNumUeForGrpPerCell_ + 1;

    bool thrown = false;
    try {
        cumac::multiCellMuUeGrp obj(&s.prms);
        obj.setup(&s.ueStatus, &s.schdSol, &s.prms, stream);
    } catch (const std::runtime_error& e) {
        thrown = true;
        EXPECT_NE(std::string(e.what()).find("number of UEs considered"),
                  std::string::npos);
    }
    EXPECT_TRUE(thrown);
}

// setup() throws when numUeSchdPerCellTTI > maxNumUeGrpSchdPerCell_.
TEST_F(MultiCellMuUeGrpTest, setup_throw_numUeSchd)
{
    Scenario s;
    s.setupAll();
    s.prms.numUeSchdPerCellTTI = cumac::maxNumUeGrpSchdPerCell_ + 1;

    bool thrown = false;
    try {
        cumac::multiCellMuUeGrp obj(&s.prms);
        obj.setup(&s.ueStatus, &s.schdSol, &s.prms, stream);
    } catch (const std::runtime_error& e) {
        thrown = true;
        EXPECT_NE(std::string(e.what()).find("number of scheduled UEs"),
                  std::string::npos);
    }
    EXPECT_TRUE(thrown);
}

// =====================================================================
// HARQ / bufferSize wiring in setup()
// =====================================================================

// HARQ enabled, all buffers wired in setup() (
TEST_F(MultiCellMuUeGrpTest, harq_on)
{
    Scenario s;
    std::vector<int8_t>  newData(s.nActiveUe, 1);
    std::vector<int16_t> allocLast(2 * s.nActiveUe, -1);
    std::vector<uint8_t> layerLast(s.nActiveUe, 1);
    // UE 3 is a re-transmission; reserve PRGs [1, 2) for it so the kernel
    // can compute a non-zero numResvdPrgReTx for that UE.
    newData[3] = 0;
    allocLast[2*3]     = 1;
    allocLast[2*3 + 1] = 2;
    s.enableHarq(newData, allocLast, layerLast);
    runOnce(s, "harq_on");
}

// HARQ disabled (
TEST_F(MultiCellMuUeGrpTest, harq_off)
{
    Scenario s;
    s.harqEnabledInd = 0;
    runOnce(s, "harq_off");
}

// bufferSize wired in (
TEST_F(MultiCellMuUeGrpTest, bufferSize_on)
{
    Scenario s;
    std::vector<uint32_t> bs(s.nActiveUe, 1000u);
    // UE 1 has empty buffer → kernel filters it out.
    bs[1] = 0;
    s.enableBufferSize(bs);
    runOnce(s, "bufferSize_on");
}

// bufferSize null (already covered by other scenarios, but assert it
// explicitly via a structural check).
TEST_F(MultiCellMuUeGrpTest, bufferSize_off)
{
    Scenario s;
    s.bufferSizeWired = false;
    runOnce(s, "bufferSize_off");
    EXPECT_EQ(s.ueStatus.bufferSize, nullptr);
}

// =====================================================================
// Kernel-internal branch coverage
// =====================================================================

// muGrpUpdate=0 inside semi-static kernel (reuse prior grouping).
TEST_F(MultiCellMuUeGrpTest, semiStatic_muGrpUpdate_off)
{
    Scenario s;
    s.ueGrpMode        = 1;
    s.dlSchInd         = 1;
    s.muGrpUpdate      = 0;
    s.semiStatFreqAlloc = 1;
    runOnce(s, "semiStatic_muGrpUpdate_off");
}

// semiStatFreqAlloc=0 (covers the dynamic-alloc fork in semi-static).
// The dynamic-alloc path inside the semi-static kernel unconditionally reads
// newDataActUe[]/allocSolLastTx[], so HARQ buffers must be wired in.
TEST_F(MultiCellMuUeGrpTest, semiStatic_freqAlloc_off)
{
    Scenario s;
    s.ueGrpMode        = 1;
    s.dlSchInd         = 1;
    s.muGrpUpdate      = 1;
    s.semiStatFreqAlloc = 0;

    std::vector<int8_t>  newData(s.nActiveUe, 1);
    std::vector<int16_t> allocLast(2 * s.nActiveUe, -1);
    std::vector<uint8_t> layerLast(s.nActiveUe, 1);
    // UE 2 is a re-tx — exercises the reTxUeg branch.
    newData[2]         = 0;
    allocLast[2*2]     = 0;
    allocLast[2*2 + 1] = 1;
    s.enableHarq(newData, allocLast, layerLast);

    runOnce(s, "semiStatic_freqAlloc_off");
}

// chanCorrThr very high → corrVal > thr is FALSE for all pairs →
// orthogonal stays true → UEs joined into UEG.
TEST_F(MultiCellMuUeGrpTest, corr_below_thr)
{
    Scenario s;
    s.chanCorrThr = 0.999f; // tighter than the synthetic channel correlation
    runOnce(s, "corr_below_thr");
}

// chanCorrThr near zero → corrVal > thr always TRUE → orthogonal=false
// → UEs not grouped together.
TEST_F(MultiCellMuUeGrpTest, corr_above_thr)
{
    Scenario s;
    s.chanCorrThr = 0.001f;
    runOnce(s, "corr_above_thr");
}

// srsSnrThr high so srsWbSnr[u] < srsSnrThr → muMimoInd cleared to 0
// for every UE → kernel takes the SU-only branch.
TEST_F(MultiCellMuUeGrpTest, srs_below_thr)
{
    Scenario s;
    s.srsSnrThr = 1000.0f;
    runOnce(s, "srs_below_thr");
}

// srsSnrThr low so all UEs pass; in addition flip muGrpSrsSnrSplitThr
// to a non-sentinel value so the SNR-gap loop in semi-static / dynamic
// executes (
TEST_F(MultiCellMuUeGrpTest, srs_above_thr_and_split)
{
    Scenario s;
    s.srsSnrThr           = -1000.0f;
    s.muGrpSrsSnrSplitThr = 0.0f;
    s.muGrpSrsSnrMaxGap   = 0.5f;
    runOnce(s, "srs_above_thr_and_split");
}

// multi-cell stress (2 cells, more UEs).
TEST_F(MultiCellMuUeGrpTest, multi_cell)
{
    Scenario s;
    s.nCell              = 2;
    s.nActiveUe          = 8;
    s.numUeForGrpPerCell = 8;
    s.numUeSchdPerCellTTI = 8;
    runOnce(s, "multi_cell");
}

// RI mix: some UEs report RI=2 (multi-layer), others RI=1.
TEST_F(MultiCellMuUeGrpTest, ri_mix)
{
    Scenario s;
    // Override the default riActUe before setupAll() runs. We have to call
    // initDefaults() first so the vector is sized correctly.
    s.initDefaults();
    for (uint16_t u = 0; u < s.nActiveUe; ++u) {
        s.riActUe[u] = static_cast<int8_t>((u % 2 == 0) ? 2 : 1);
    }
    runOnce(s, "ri_mix");
}

// Semi-static with riActUe=nullptr AND a mix of SRS SNR values so that
// part of the UE pool is classified as SU-MIMO (srsWbSnr < srsSnrThr)
// and the kernel exercises the SRS-based SU branch.
TEST_F(MultiCellMuUeGrpTest, semiStatic_riActUe_null)
{
    Scenario s;
    s.ueGrpMode         = 1;
    s.dlSchInd          = 1;
    s.muGrpUpdate       = 1;
    s.semiStatFreqAlloc = 1;
    s.riActUeNull       = true;
    s.srsSnrThr         = 3.0f;
    s.initDefaults();
    for (uint16_t u = 0; u < s.nActiveUe; ++u) {
        // Alternate between SU-eligible (low SNR) and MU-eligible (high SNR).
        s.srsWbSnr[u] = (u % 2 == 0) ? 1.0f : 5.0f;
    }
    runOnce(s, "semiStatic_riActUe_null");
}

// DL dynamic-per-TTI with riActUe=nullptr and a mixed SRS SNR pool.
TEST_F(MultiCellMuUeGrpTest, dl_dynPerTTI_riActUe_null)
{
    Scenario s;
    s.ueGrpMode   = 0;
    s.dlSchInd    = 1;
    s.riActUeNull = true;
    s.srsSnrThr   = 3.0f;
    s.initDefaults();
    for (uint16_t u = 0; u < s.nActiveUe; ++u) {
        s.srsWbSnr[u] = (u % 2 == 0) ? 1.0f : 5.0f;
    }
    runOnce(s, "dl_dynPerTTI_riActUe_null");
}

// UL dynamic-per-TTI with riActUe=nullptr and a mixed SRS SNR pool.
TEST_F(MultiCellMuUeGrpTest, ul_dynPerTTI_riActUe_null)
{
    Scenario s;
    s.ueGrpMode   = 0;
    s.dlSchInd    = 0;
    s.riActUeNull = true;
    s.srsSnrThr   = 3.0f;
    s.initDefaults();
    for (uint16_t u = 0; u < s.nActiveUe; ++u) {
        s.srsWbSnr[u] = (u % 2 == 0) ? 1.0f : 5.0f;
    }
    runOnce(s, "ul_dynPerTTI_riActUe_null");
}

// Some UEs carry srsWbSnr=-100.0 (sentinel "SRS unavailable"). In the
// dl_dynPerTTI kernel that takes the "thisUeSrsSnr == -100.0" branch
// which fans out to the riActUe-non-null path.
TEST_F(MultiCellMuUeGrpTest, srs_sentinel)
{
    Scenario s;
    s.ueGrpMode = 0;
    s.dlSchInd  = 1;
    s.initDefaults();
    // Half the UEs report SRS unavailable. With srsSnrThr at 0 they still pass
    // the MU/SU classifier (-100 < 0 → SU), but the SRS-sentinel inner branch
    // is what we're after.
    for (uint16_t u = 0; u < s.nActiveUe; ++u) {
        s.srsWbSnr[u] = (u % 2 == 0) ? -100.0f : 5.0f;
    }
    runOnce(s, "srs_sentinel");
}

// Uneven PRG-to-subband split: nPrbGrp % nMaxUegPerCellDl != 0 so
// the semi-static kernel takes the `subbandId < numRemPrg` TRUE path
//.
TEST_F(MultiCellMuUeGrpTest, semiStatic_uneven_prg)
{
    Scenario s;
    s.ueGrpMode         = 1;
    s.dlSchInd          = 1;
    s.muGrpUpdate       = 1;
    s.semiStatFreqAlloc = 1;
    s.nPrbGrp           = 6;            // 6 % 4 = 2 remainder
    s.nMaxUegPerCellDl  = 4;
    runOnce(s, "semiStatic_uneven_prg");
}

// Semi-static path with everything wired on at once (HARQ + bufferSize
// + muGrpUpdate=1 + semiStatFreqAlloc=1) for combined coverage of the
// semi-static kernel's allocation logic.
TEST_F(MultiCellMuUeGrpTest, semiStatic_full_mix)
{
    Scenario s;
    s.ueGrpMode        = 1;
    s.dlSchInd         = 1;
    s.muGrpUpdate      = 1;
    s.semiStatFreqAlloc = 1;

    std::vector<uint32_t> bs(s.nActiveUe, 1000u);
    s.enableBufferSize(bs);

    std::vector<int8_t>  newData(s.nActiveUe, 1);
    std::vector<int16_t> allocLast(2 * s.nActiveUe, -1);
    std::vector<uint8_t> layerLast(s.nActiveUe, 1);
    newData[2] = 0;
    allocLast[2*2]     = 0;
    allocLast[2*2 + 1] = 1;
    s.enableHarq(newData, allocLast, layerLast);

    runOnce(s, "semiStatic_full_mix");
}

// =====================================================================
// Deep-state coverage: scenarios that drive the MU-MIMO grouping loop
// into branches the synthetic-correlated channels of the earlier scenarios
// cannot reach. We override `srsEstChanPerCell` with a DFT-like basis so a
// handful of UEs are mathematically orthogonal in the kernel's inner-product
// metric (corrVal ≈ 0), guaranteeing they are actually accepted into the same
// MU UEG — which is the entry condition for lines 270-293 / 822-845 /
// 1203-1226 (SRS-SNR split + gap continue paths) and the layer-full
// branches at lines 375-380 / 946-951 / 1327-1332.

namespace {

// Overwrite the per-cell channel buffer with a DFT-row basis. To keep the
// even-indexed UEs (0,2,4,6) mutually orthogonal — they're the ones that
// survive the SRS split filter in the alternating-SNR scenarios — we index
// the DFT row by `u / 2` rather than `u`. With nActiveUe=8 this gives:
// UE 0->dft[0], UE 2->dft[1], UE 4->dft[2], UE 6->dft[3] (all orthogonal)
// UE 1->dft[0], UE 3->dft[1], UE 5->dft[2], UE 7->dft[3] (mirror — filtered
// out by SNR or
// becomes second
// UEG seed)
// Real-and-imaginary parts of each cuComplex are picked so that
// conj(row_i) . row_j = 0 for i != j (0..3)
// conj(row_i) . row_i > 0
// where the dot product is over the 4-antenna axis.
void makeDftOrthogonalChannels(Scenario& s)
{
    ASSERT_EQ(s.nBsAnt, 4u) << "DFT-orthogonal helper assumes nBsAnt == 4";
    static const cuComplex dft4[4][4] = {
        { {1, 0}, {1, 0}, {1, 0}, {1, 0}   },
        { {1, 0}, {0, 1}, {-1, 0}, {0, -1} },
        { {1, 0}, {-1, 0}, {1, 0}, {-1, 0} },
        { {1, 0}, {0, -1}, {-1, 0}, {0, 1} },
    };
    for (uint16_t c = 0; c < s.nCell; ++c) {
        for (uint16_t u = 0; u < s.numUeForGrpPerCell; ++u) {
            for (uint16_t p = 0; p < s.nPrbGrp; ++p) {
                for (uint8_t a = 0; a < s.nUeAnt; ++a) {
                    for (uint8_t b = 0; b < s.nBsAnt; ++b) {
                        size_t idx =
                            static_cast<size_t>(u) * s.nPrbGrp * s.nUeAnt * s.nBsAnt
                            + static_cast<size_t>(p) * s.nUeAnt * s.nBsAnt
                            + static_cast<size_t>(a) * s.nBsAnt
                            + b;
                        s.srsEstChanPerCell[c][idx] = dft4[(u / 2) % 4][b];
                    }
                }
            }
        }
    }
}

// Wider channel layout for hitting the layer-full path. With nBsAnt=8 we
// can construct 8 mutually-orthogonal unit-vector layers — assign UE u's
// layer a to the single-nonzero direction `(u * nUeAnt + a) mod 8`. With
// nActiveUe=4 and nUeAnt=2 this gives 4 UEs * 2 layers = 8 orthogonal
// layers in one UEG, hitting `layersSchdPerGrp == totNumPdschDmrsPort_ == 8`
// and `== nMaxLayerPerGrpDl` on the same UE add.
void makeUnitVectorOrthogonalChannels_BsAnt8(Scenario& s)
{
    ASSERT_EQ(s.nBsAnt, 8u) << "unit-vector helper assumes nBsAnt == 8";
    for (uint16_t c = 0; c < s.nCell; ++c) {
        for (uint16_t u = 0; u < s.numUeForGrpPerCell; ++u) {
            for (uint16_t p = 0; p < s.nPrbGrp; ++p) {
                for (uint8_t a = 0; a < s.nUeAnt; ++a) {
                    uint8_t target = static_cast<uint8_t>((u * s.nUeAnt + a) % 8);
                    for (uint8_t b = 0; b < s.nBsAnt; ++b) {
                        size_t idx =
                            static_cast<size_t>(u) * s.nPrbGrp * s.nUeAnt * s.nBsAnt
                            + static_cast<size_t>(p) * s.nUeAnt * s.nBsAnt
                            + static_cast<size_t>(a) * s.nBsAnt
                            + b;
                        s.srsEstChanPerCell[c][idx] = (b == target) ? cuComplex{1.0f, 0.0f}
                                                                    : cuComplex{0.0f, 0.0f};
                    }
                }
            }
        }
    }
}

} // anonymous namespace

// DL semi-static with mathematically orthogonal channels +
// mixed SRS SNR + low srsSnrThr (so the low-SNR UEs are still MU
// candidates). Triggers all 4 SRS-SNR split / max-gap continue
// paths at lines 270-293 and the layer-full path
// via nMaxLayerPerGrpDl tuned to the orthogonal-UE count.
TEST_F(MultiCellMuUeGrpTest, orthogonal_dl_semiStatic_snr_split)
{
    Scenario s;
    s.ueGrpMode           = 1;
    s.dlSchInd            = 1;
    s.muGrpUpdate         = 1;
    s.semiStatFreqAlloc   = 1;
    s.chanCorrThr         = 0.1f;     // orthogonal pairs (corrVal≈0) pass
    s.muGrpSrsSnrSplitThr = 0.0f;     // split into above/below halves
    s.muGrpSrsSnrMaxGap   = 5.0f;     // 20 dB differential trips the gap check
    s.srsSnrThr           = -100.0f;  // keep low-SNR UEs in muMimoUe
    s.nMaxLayerPerGrpDl   = 8;        // 4 UEs * 2 layers fills the group exactly
    s.initDefaults();
    // Mixed SRS SNR pattern: seed and later UEs alternate above / below the
    // split threshold so all four split paths fire.
    s.srsWbSnr = {-10.0f, 10.0f, -10.0f, 10.0f, -10.0f, 10.0f, -10.0f, 10.0f};
    makeDftOrthogonalChannels(s);
    runOnce(s, "orthogonal_dl_semiStatic_snr_split");
}

// DL dynamic-per-TTI variant of the orthogonal-channel + mixed SRS SNR setup.
// dl_dynPerTTI/ul_dynPerTTI use the muMimoInd[] passed in by the
// caller, not the semi-static internal flag, so every
// UE we want to group must be marked muMimoInd=1 explicitly.
TEST_F(MultiCellMuUeGrpTest, orthogonal_dl_dynPerTTI_snr_split)
{
    Scenario s;
    s.ueGrpMode           = 0;
    s.dlSchInd            = 1;
    s.muGrpUpdate         = 1;
    s.chanCorrThr         = 0.1f;
    s.muGrpSrsSnrSplitThr = 0.0f;
    s.muGrpSrsSnrMaxGap   = 5.0f;
    s.srsSnrThr           = -100.0f;
    s.nMaxLayerPerGrpDl   = 8;
    s.initDefaults();
    s.srsWbSnr = {-10.0f, 10.0f, -10.0f, 10.0f, -10.0f, 10.0f, -10.0f, 10.0f};
    std::fill(s.muMimoInd.begin(), s.muMimoInd.end(), 1u); // dynPerTTI input
    makeDftOrthogonalChannels(s);
    runOnce(s, "orthogonal_dl_dynPerTTI_snr_split");
}

// UL dynamic-per-TTI variant of the orthogonal-channel + mixed SRS SNR setup.
TEST_F(MultiCellMuUeGrpTest, orthogonal_ul_dynPerTTI_snr_split)
{
    Scenario s;
    s.ueGrpMode           = 0;
    s.dlSchInd            = 0;
    s.muGrpUpdate         = 1;
    s.chanCorrThr         = 0.1f;
    s.muGrpSrsSnrSplitThr = 0.0f;
    s.muGrpSrsSnrMaxGap   = 5.0f;
    s.srsSnrThr           = -100.0f;
    s.nMaxLayerPerGrpUl   = 8;
    s.initDefaults();
    s.srsWbSnr = {-10.0f, 10.0f, -10.0f, 10.0f, -10.0f, 10.0f, -10.0f, 10.0f};
    std::fill(s.muMimoInd.begin(), s.muMimoInd.end(), 1u);
    makeDftOrthogonalChannels(s);
    runOnce(s, "orthogonal_ul_dynPerTTI_snr_split");
}

// DL semi-static SU-MIMO branch: srsSnrThr above every UE's
// srsWbSnr so nMuUeFound=0 and nSuUeFound=nActiveUe. The RI-based
// SU path fires. Mixed valid /
// invalid riActUe values cover both branches at lines 428-431.
TEST_F(MultiCellMuUeGrpTest, dl_semiStatic_su_ri_mix)
{
    Scenario s;
    s.ueGrpMode    = 1;
    s.dlSchInd     = 1;
    s.muGrpUpdate  = 1;
    s.semiStatFreqAlloc = 1;
    s.srsSnrThr    = 100.0f;  // every UE -> suMimoUe, nMuUeFound=0
    // Match SU-layer count to per-UE antenna count so the SU branch's
    // channel reads (`layerIdx * nBsAnt + tid`) stay in bounds.
    s.nMaxLayerPerUeSuDl = s.nUeAnt;
    s.initDefaults();
    // RI mix: valid 1, valid 2, invalid 0, invalid > nUeAnt.
    for (uint16_t u = 0; u < s.nActiveUe; ++u) {
        if (u % 4 == 0) {
            s.riActUe[u] = 1;
        }
        else if (u % 4 == 1) s.riActUe[u] = 2;
        else if (u % 4 == 2) s.riActUe[u] = 0;
        else                 s.riActUe[u] = 7;
    }
    runOnce(s, "dl_semiStatic_su_ri_mix");
}

// SRS-SNR gap-break path: every UE on the SAME side of split_thr,
// but consecutive UEs' SNRs differ by more than muGrpSrsSnrMaxGap.
// Triggers `srsSnrGapMet = false; break;` at lines 284-285 (semi),
// 836-837 (dl_dyn), and 1217-1218 (ul_dyn).
TEST_F(MultiCellMuUeGrpTest, orthogonal_dl_semiStatic_gap_break)
{
    Scenario s;
    s.ueGrpMode           = 1;
    s.dlSchInd            = 1;
    s.muGrpUpdate         = 1;
    s.semiStatFreqAlloc   = 1;
    s.chanCorrThr         = 0.1f;
    s.muGrpSrsSnrSplitThr = -50.0f;   // every UE above split_thr -> no continue
    s.muGrpSrsSnrMaxGap   = 5.0f;     // 20 dB differential trips gap
    s.srsSnrThr           = -100.0f;
    s.nMaxLayerPerGrpDl   = 8;
    s.initDefaults();
    s.srsWbSnr = {20.0f, 0.0f, 20.0f, 0.0f, 20.0f, 0.0f, 20.0f, 0.0f};
    makeDftOrthogonalChannels(s);
    runOnce(s, "orthogonal_dl_semiStatic_gap_break");
}

// DL dynamic-per-TTI variant of the same-side SNR + gap-break setup.
TEST_F(MultiCellMuUeGrpTest, orthogonal_dl_dynPerTTI_gap_break)
{
    Scenario s;
    s.ueGrpMode           = 0;
    s.dlSchInd            = 1;
    s.muGrpUpdate         = 1;
    s.chanCorrThr         = 0.1f;
    s.muGrpSrsSnrSplitThr = -50.0f;
    s.muGrpSrsSnrMaxGap   = 5.0f;
    s.srsSnrThr           = -100.0f;
    s.nMaxLayerPerGrpDl   = 8;
    s.initDefaults();
    s.srsWbSnr = {20.0f, 0.0f, 20.0f, 0.0f, 20.0f, 0.0f, 20.0f, 0.0f};
    std::fill(s.muMimoInd.begin(), s.muMimoInd.end(), 1u);
    makeDftOrthogonalChannels(s);
    runOnce(s, "orthogonal_dl_dynPerTTI_gap_break");
}

// UL dynamic-per-TTI variant of the same-side SNR + gap-break setup.
TEST_F(MultiCellMuUeGrpTest, orthogonal_ul_dynPerTTI_gap_break)
{
    Scenario s;
    s.ueGrpMode           = 0;
    s.dlSchInd            = 0;
    s.muGrpUpdate         = 1;
    s.chanCorrThr         = 0.1f;
    s.muGrpSrsSnrSplitThr = -50.0f;
    s.muGrpSrsSnrMaxGap   = 5.0f;
    s.srsSnrThr           = -100.0f;
    s.nMaxLayerPerGrpUl   = 8;
    s.initDefaults();
    s.srsWbSnr = {20.0f, 0.0f, 20.0f, 0.0f, 20.0f, 0.0f, 20.0f, 0.0f};
    std::fill(s.muMimoInd.begin(), s.muMimoInd.end(), 1u);
    makeDftOrthogonalChannels(s);
    runOnce(s, "orthogonal_ul_dynPerTTI_gap_break");
}

// UL dynamic-per-TTI with srsWbSnr = -100 sentinel for some UEs +
// riActUe valid. Hits the UL SRS-sentinel branch at lines 1233-1244
// (riActUe != nullptr -> use RI to set up SU UEG in MU loop).
TEST_F(MultiCellMuUeGrpTest, ul_dynPerTTI_srs_sentinel)
{
    Scenario s;
    s.ueGrpMode    = 0;
    s.dlSchInd     = 0;
    s.muGrpUpdate  = 1;
    s.srsSnrThr    = -200.0f;   // keep sentinel UEs in muMimoUe
    s.initDefaults();
    // Mix sentinel and normal SRS SNR; sentinel UEs must also be muMimoInd=1
    // (passed in by caller for the dynPerTTI kernels).
    for (uint16_t u = 0; u < s.nActiveUe; ++u) {
        s.srsWbSnr[u] = (u % 2 == 0) ? -100.0f : 5.0f;
        s.riActUe[u]  = static_cast<int8_t>((u % 2 == 0) ? 1 : 0);  // valid for sentinels
    }
    std::fill(s.muMimoInd.begin(), s.muMimoInd.end(), 1u);
    runOnce(s, "ul_dynPerTTI_srs_sentinel");
}

// DL dynamic-per-TTI with mixed muMimoInd. UEs with muMimoInd=0
// and numUeInGrp>0 hit the early `continue` at
TEST_F(MultiCellMuUeGrpTest, dl_dynPerTTI_mixed_muMimoInd)
{
    Scenario s;
    s.ueGrpMode    = 0;
    s.dlSchInd     = 1;
    s.muGrpUpdate  = 1;
    s.chanCorrThr  = 0.1f;
    s.initDefaults();
    makeDftOrthogonalChannels(s);
    // First UE muMimoInd=1 (seeds UEG), rest muMimoInd=0 (must continue).
    s.muMimoInd[0] = 1;
    for (uint16_t u = 1; u < s.nActiveUe; ++u) {
        s.muMimoInd[u] = 0;
    }
    runOnce(s, "dl_dynPerTTI_mixed_muMimoInd");
}

// DL semi-static with nBsAnt=8 and a unit-vector basis giving 8
// mutually orthogonal layers. 4 UEs * 2 layers = 8 fills the UEG
// exactly to `totNumPdschDmrsPort_=8` AND `nMaxLayerPerGrpDl=8`,
// firing both `dmrsPortUsedUp=true` and `findAllLayers=true`
// at lines 374-380.
TEST_F(MultiCellMuUeGrpTest, orthogonal_dl_semiStatic_layer_full)
{
    Scenario s;
    s.nBsAnt              = 8;
    s.nActiveUe           = 4;
    s.numUeForGrpPerCell  = 4;
    s.numUeSchdPerCellTTI = 4;
    s.ueGrpMode           = 1;
    s.dlSchInd            = 1;
    s.muGrpUpdate         = 1;
    s.semiStatFreqAlloc   = 1;
    s.chanCorrThr         = 0.1f;
    s.nMaxLayerPerGrpDl   = 8;
    s.initDefaults();
    makeUnitVectorOrthogonalChannels_BsAnt8(s);
    runOnce(s, "orthogonal_dl_semiStatic_layer_full");
}

// DL dynamic-per-TTI variant of the orthogonal-layer fill setup.
TEST_F(MultiCellMuUeGrpTest, orthogonal_dl_dynPerTTI_layer_full)
{
    Scenario s;
    s.nBsAnt              = 8;
    s.nActiveUe           = 4;
    s.numUeForGrpPerCell  = 4;
    s.numUeSchdPerCellTTI = 4;
    s.ueGrpMode           = 0;
    s.dlSchInd            = 1;
    s.muGrpUpdate         = 1;
    s.chanCorrThr         = 0.1f;
    s.nMaxLayerPerGrpDl   = 8;
    s.initDefaults();
    std::fill(s.muMimoInd.begin(), s.muMimoInd.end(), 1u);
    makeUnitVectorOrthogonalChannels_BsAnt8(s);
    runOnce(s, "orthogonal_dl_dynPerTTI_layer_full");
}

// UL dynamic-per-TTI variant of the orthogonal-layer fill setup.
TEST_F(MultiCellMuUeGrpTest, orthogonal_ul_dynPerTTI_layer_full)
{
    Scenario s;
    s.nBsAnt              = 8;
    s.nActiveUe           = 4;
    s.numUeForGrpPerCell  = 4;
    s.numUeSchdPerCellTTI = 4;
    s.ueGrpMode           = 0;
    s.dlSchInd            = 0;
    s.muGrpUpdate         = 1;
    s.chanCorrThr         = 0.1f;
    s.nMaxLayerPerGrpUl   = 8;
    s.initDefaults();
    std::fill(s.muMimoInd.begin(), s.muMimoInd.end(), 1u);
    makeUnitVectorOrthogonalChannels_BsAnt8(s);
    runOnce(s, "orthogonal_ul_dynPerTTI_layer_full");
}

// DL dynamic-per-TTI SRS sentinel: srsWbSnr=-100
// for half the UEs + muMimoInd=1 so they reach the sentinel branch
// inside the MU loop at lines 852-868.
TEST_F(MultiCellMuUeGrpTest, dl_dynPerTTI_srs_sentinel)
{
    Scenario s;
    s.ueGrpMode    = 0;
    s.dlSchInd     = 1;
    s.muGrpUpdate  = 1;
    s.srsSnrThr    = -200.0f;
    s.initDefaults();
    for (uint16_t u = 0; u < s.nActiveUe; ++u) {
        s.srsWbSnr[u] = (u % 2 == 0) ? -100.0f : 5.0f;
        s.riActUe[u]  = static_cast<int8_t>((u % 2 == 0) ? 1 : 0);
    }
    std::fill(s.muMimoInd.begin(), s.muMimoInd.end(), 1u);
    runOnce(s, "dl_dynPerTTI_srs_sentinel");
}

// DL semi-static SU-MIMO with riActUe=nullptr. Half the UEs have
// srsUeMap[c][u] = -1 (no SRS data) so
// half have valid SRS data and enter the orthogonality inner loop
// at
TEST_F(MultiCellMuUeGrpTest, dl_semiStatic_su_srs_null)
{
    Scenario s;
    s.ueGrpMode    = 1;
    s.dlSchInd     = 1;
    s.muGrpUpdate  = 1;
    s.semiStatFreqAlloc = 1;
    s.srsSnrThr    = 100.0f;
    s.riActUeNull  = true;       // -> SRS-based SU branch
    s.nMaxLayerPerUeSuDl = s.nUeAnt;
    s.initDefaults();
    for (uint16_t c = 0; c < s.nCell; ++c) {
        for (uint16_t u = 0; u < s.nActiveUe; ++u) {
            if (u % 2 == 0) {
                s.srsUeMapPerCell[c][u] = -1;
            }
        }
    }
    runOnce(s, "dl_semiStatic_su_srs_null");
}

// DL dynamic-per-TTI HARQ re-tx: half the UEs are flagged as re-tx
// with populated allocSolLastTx + layerSelSolLastTx. Drives the
// re-tx accumulator + allocation paths at lines 559-572 / 681 in
// dl_dynPerTTI.
TEST_F(MultiCellMuUeGrpTest, harq_retx_dl_dynPerTTI)
{
    Scenario s;
    s.ueGrpMode    = 0;
    s.dlSchInd     = 1;
    s.muGrpUpdate  = 1;
    s.chanCorrThr  = 0.5f;
    s.initDefaults();
    std::vector<int8_t>  newData(s.nActiveUe, 1);
    std::vector<int16_t> allocLast(2 * s.nActiveUe, -1);
    std::vector<uint8_t> layerLast(s.nActiveUe, 1);
    // UEs 0, 2, 4 are re-tx with non-overlapping PRG ranges.
    for (uint16_t u = 0; u < s.nActiveUe; u += 2) {
        newData[u]         = 0;                                    // re-tx
        allocLast[2*u]     = static_cast<int16_t>(u / 2);          // start
        allocLast[2*u + 1] = static_cast<int16_t>(u / 2 + 1);      // end
        layerLast[u]       = 1;
    }
    s.enableHarq(newData, allocLast, layerLast);
    runOnce(s, "harq_retx_dl_dynPerTTI");
}

// UL dynamic-per-TTI HARQ re-tx variant (DL=0) so
// the re-tx allocation paths at lines 1153-1155 / 1387-1409 / 1433-1458
// in ul_dynPerTTI fire.
TEST_F(MultiCellMuUeGrpTest, harq_retx_ul_dynPerTTI)
{
    Scenario s;
    s.ueGrpMode    = 0;
    s.dlSchInd     = 0;
    s.muGrpUpdate  = 1;
    s.chanCorrThr  = 0.5f;
    s.initDefaults();
    std::vector<int8_t>  newData(s.nActiveUe, 1);
    std::vector<int16_t> allocLast(2 * s.nActiveUe, -1);
    std::vector<uint8_t> layerLast(s.nActiveUe, 1);
    for (uint16_t u = 0; u < s.nActiveUe; u += 2) {
        newData[u]         = 0;
        allocLast[2*u]     = static_cast<int16_t>(u / 2);
        allocLast[2*u + 1] = static_cast<int16_t>(u / 2 + 1);
        layerLast[u]       = 1;
    }
    s.enableHarq(newData, allocLast, layerLast);
    runOnce(s, "harq_retx_ul_dynPerTTI");
}

} // namespace

// =====================================================================

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    ::testing::FLAGS_gtest_death_test_style = "threadsafe";
    const int rc = RUN_ALL_TESTS();

    return rc;
}
