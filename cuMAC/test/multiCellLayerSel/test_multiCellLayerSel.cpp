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
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "api.h"
#include "cumac.h"
#include "4T4R/multiCellLayerSel.cuh"
#include "4T4R/multiCellLayerSelCpu.h"


/// @brief Helper container for the multiCellLayerSel coverage tests.
/// Owns host and device buffers and the cuMAC API structures required
/// by `multiCellLayerSel::setup()` and `multiCellLayerSelCpu::setup()`.
class McLayerSelData {
public:
    McLayerSelData();
    ~McLayerSelData();

    McLayerSelData(McLayerSelData const&)            = delete;
    McLayerSelData& operator=(McLayerSelData const&) = delete;

    /// Allocate host/device buffers and wire the API structures together.
    /// Must be called before any GPU/CPU run.
    void configure(uint16_t nCell, uint16_t nUe, uint16_t nPrbGrp,
                   uint8_t  nBsAnt, uint8_t  nUeAnt,
                   uint8_t  allocType, uint8_t harqEnabled,
                   uint8_t  dlSchInd, uint8_t Asim,
                   uint8_t  precodingScheme = 1, float sinValThr = 0.1f);

    /// Fill `sinVal` / `sinVal_asim` with deterministic descending values that
    /// trigger the inner `for (lIdx = nUeAnt-1; lIdx >= 1; lIdx--)` loop body.
    void fillSinValDescending();

    /// Mark all UEs as scheduled (setSchdUePerCellTTI[i] = i).
    void scheduleAllUEs();

    /// Build a type-0 allocation: each UE associated with cell 0,
    /// allocate every PRG of cell 0 to a UE in round-robin order.
    void buildType0Allocation();

    /// Build a type-1 allocation: UE i gets PRGs [0, nPrbGrp/2).
    void buildType1Allocation(uint16_t startPrg = 0, uint16_t endPrg = 0);

    /// Set the riActUe array. If `validRi == false`, set all values to 0.
    void setRiActUe(bool validRi);

    /// Set the newDataActUe array. If `mixed`, alternate between 1 (new TX) and 0 (re-TX).
    /// Otherwise all entries are 1 (all new TX).
    void setHarqInputs(bool mixed);

    /// Reset GPU and CPU output buffers to a known sentinel (0xFF).
    void resetOutputs();

    /// Copy all input host buffers to device (async on the given stream).
    void copyToDevice(cudaStream_t strm);

    /// Copy the GPU output buffer back to host (async on the given stream).
    void copyOutputFromDevice(cudaStream_t strm);

    /// Compare GPU and CPU output buffers element-wise. Returns true on match.
    bool compareOutputs(const char* scenName) const;

    // Accessors for the API structures.
    cumac::cumacCellGrpPrms*     getGpuPrms()     { return &m_prmsGpu; }
    cumac::cumacCellGrpPrms*     getCpuPrms()     { return &m_prmsCpu; }
    cumac::cumacCellGrpUeStatus* getGpuUeStatus() { return &m_ueStatusGpu; }
    cumac::cumacCellGrpUeStatus* getCpuUeStatus() { return &m_ueStatusCpu; }
    cumac::cumacSchdSol*         getGpuSchdSol()  { return &m_schdSolGpu; }
    cumac::cumacSchdSol*         getCpuSchdSol()  { return &m_schdSolCpu; }

    uint16_t nCell() const     { return m_nCell; }
    uint16_t nUe() const       { return m_nUe; }
    uint16_t nActiveUe() const { return m_nActiveUe; }
    uint16_t nPrbGrp() const   { return m_nPrbGrp; }
    uint8_t  nUeAnt() const    { return m_nUeAnt; }
    uint8_t  nBsAnt() const    { return m_nBsAnt; }

    // Public host buffers, for direct manipulation by individual scenarios.
    std::vector<uint16_t> setSchdUePerCellTTI;
    std::vector<int16_t>  allocSol;
    std::vector<uint8_t>  cellAssoc;
    std::vector<float>    sinVal;            // doubles as sinVal_asim when Asim=1
    std::vector<int8_t>   riActUe;
    std::vector<int8_t>   newDataActUe;
    std::vector<uint8_t>  layerSelSolLastTx;
    std::vector<uint8_t>  layerSelSolGpu;
    std::vector<uint8_t>  layerSelSolCpu;

private:
    void allocDevice();
    void freeDevice();
    void wireApiStructs();

    uint16_t m_nCell{0};
    uint16_t m_nUe{0};
    uint16_t m_nActiveUe{0};
    uint16_t m_nPrbGrp{0};
    uint8_t  m_nBsAnt{0};
    uint8_t  m_nUeAnt{0};
    uint8_t  m_allocType{0};
    uint8_t  m_harqEnabled{0};
    uint8_t  m_dlSchInd{1};
    uint8_t  m_precodingScheme{1};
    uint8_t  m_Asim{0};
    float    m_sinValThr{0.1f};

    // Device pointers
    uint16_t* d_setSchdUePerCellTTI{nullptr};
    int16_t*  d_allocSol{nullptr};
    uint8_t*  d_cellAssoc{nullptr};
    float*    d_sinVal{nullptr};
    int8_t*   d_riActUe{nullptr};
    int8_t*   d_newDataActUe{nullptr};
    uint8_t*  d_layerSelSolLastTx{nullptr};
    uint8_t*  d_layerSelSol{nullptr};

    // API structs - GPU set has device pointers, CPU set has host pointers
    cumac::cumacCellGrpPrms     m_prmsGpu{};
    cumac::cumacCellGrpPrms     m_prmsCpu{};
    cumac::cumacCellGrpUeStatus m_ueStatusGpu{};
    cumac::cumacCellGrpUeStatus m_ueStatusCpu{};
    cumac::cumacSchdSol         m_schdSolGpu{};
    cumac::cumacSchdSol         m_schdSolCpu{};
};

/// Run the targeted coverage scenarios. Called from main.cpp (-w mode) or from
/// the GTest wrapper. Returns 0 on success, non-zero on any scenario failure.
int run_coverage_tests(cudaStream_t strm);

namespace {

constexpr uint8_t  SENTINEL_LAYERS = 0xFF;

} // namespace

////////////////////////////////////////////////////////////////////////////////
// McLayerSelData
////////////////////////////////////////////////////////////////////////////////

McLayerSelData::McLayerSelData() {}

McLayerSelData::~McLayerSelData()
{
    freeDevice();
}

void McLayerSelData::configure(uint16_t nCell, uint16_t nUe, uint16_t nPrbGrp,
                               uint8_t  nBsAnt, uint8_t  nUeAnt,
                               uint8_t  allocType, uint8_t harqEnabled,
                               uint8_t  dlSchInd, uint8_t Asim,
                               uint8_t  precodingScheme, float sinValThr)
{
    freeDevice();

    m_nCell           = nCell;
    m_nUe             = nUe;
    // Use nUe as the active-UE count so global UE IDs map directly to indices.
    m_nActiveUe       = nUe;
    m_nPrbGrp         = nPrbGrp;
    m_nBsAnt          = nBsAnt;
    m_nUeAnt          = nUeAnt;
    m_allocType       = allocType;
    m_harqEnabled     = harqEnabled;
    m_dlSchInd        = dlSchInd;
    m_precodingScheme = precodingScheme;
    m_Asim            = Asim;
    m_sinValThr       = sinValThr;

    // Resize host buffers.
    setSchdUePerCellTTI.assign(nUe, 0xFFFF);
    cellAssoc.assign(static_cast<size_t>(nCell) * nUe, 0);
    sinVal.assign(static_cast<size_t>(m_nActiveUe) * nPrbGrp * nUeAnt, 0.0f);
    riActUe.assign(m_nActiveUe, 1);
    newDataActUe.assign(m_nActiveUe, 1);
    layerSelSolLastTx.assign(nUe, 0);
    layerSelSolGpu.assign(nUe, SENTINEL_LAYERS);
    layerSelSolCpu.assign(nUe, SENTINEL_LAYERS);

    if (allocType == 0) {
        allocSol.assign(static_cast<size_t>(nCell) * nPrbGrp, -1);
    } else {
        allocSol.assign(static_cast<size_t>(2) * nUe, -1);
    }

    allocDevice();
    wireApiStructs();
}

void McLayerSelData::allocDevice()
{
    CUDA_CHECK_ERR(cudaMalloc(&d_setSchdUePerCellTTI, sizeof(uint16_t) * setSchdUePerCellTTI.size()));
    CUDA_CHECK_ERR(cudaMalloc(&d_allocSol,            sizeof(int16_t)  * allocSol.size()));
    CUDA_CHECK_ERR(cudaMalloc(&d_cellAssoc,           sizeof(uint8_t)  * cellAssoc.size()));
    CUDA_CHECK_ERR(cudaMalloc(&d_sinVal,              sizeof(float)    * sinVal.size()));
    CUDA_CHECK_ERR(cudaMalloc(&d_riActUe,             sizeof(int8_t)   * riActUe.size()));
    CUDA_CHECK_ERR(cudaMalloc(&d_newDataActUe,        sizeof(int8_t)   * newDataActUe.size()));
    CUDA_CHECK_ERR(cudaMalloc(&d_layerSelSolLastTx,   sizeof(uint8_t)  * layerSelSolLastTx.size()));
    CUDA_CHECK_ERR(cudaMalloc(&d_layerSelSol,         sizeof(uint8_t)  * layerSelSolGpu.size()));
}

void McLayerSelData::freeDevice()
{
    if (d_setSchdUePerCellTTI) { cudaFree(d_setSchdUePerCellTTI); d_setSchdUePerCellTTI = nullptr; }
    if (d_allocSol)            { cudaFree(d_allocSol);            d_allocSol            = nullptr; }
    if (d_cellAssoc)           { cudaFree(d_cellAssoc);           d_cellAssoc           = nullptr; }
    if (d_sinVal)              { cudaFree(d_sinVal);              d_sinVal              = nullptr; }
    if (d_riActUe)             { cudaFree(d_riActUe);             d_riActUe             = nullptr; }
    if (d_newDataActUe)        { cudaFree(d_newDataActUe);        d_newDataActUe        = nullptr; }
    if (d_layerSelSolLastTx)   { cudaFree(d_layerSelSolLastTx);   d_layerSelSolLastTx   = nullptr; }
    if (d_layerSelSol)         { cudaFree(d_layerSelSol);         d_layerSelSol         = nullptr; }
}

void McLayerSelData::wireApiStructs()
{
    // Zero both prms structs and re-populate the fields the module reads.
    std::memset(&m_prmsGpu,     0, sizeof(m_prmsGpu));
    std::memset(&m_prmsCpu,     0, sizeof(m_prmsCpu));
    std::memset(&m_ueStatusGpu, 0, sizeof(m_ueStatusGpu));
    std::memset(&m_ueStatusCpu, 0, sizeof(m_ueStatusCpu));
    std::memset(&m_schdSolGpu,  0, sizeof(m_schdSolGpu));
    std::memset(&m_schdSolCpu,  0, sizeof(m_schdSolCpu));

    // Common parameters.
    auto setCommonPrms = [&](cumac::cumacCellGrpPrms& p) {
        p.dlSchInd        = m_dlSchInd;
        p.harqEnabledInd  = m_harqEnabled;
        p.nCell           = m_nCell;
        p.nUe             = m_nUe;
        p.nActiveUe       = m_nActiveUe;
        p.nPrbGrp         = m_nPrbGrp;
        p.nBsAnt          = m_nBsAnt;
        p.nUeAnt          = m_nUeAnt;
        p.allocType       = m_allocType;
        p.precodingScheme = m_precodingScheme;
        p.sinValThr       = m_sinValThr;
        p.corrThr         = 0.5f;
        p.srsEstChan      = nullptr;
    };
    setCommonPrms(m_prmsGpu);
    setCommonPrms(m_prmsCpu);

    // GPU pointers point at device memory; CPU pointers at host vectors.
    if (m_Asim == 1) {
        m_prmsGpu.sinVal_asim = d_sinVal;
        m_prmsCpu.sinVal_asim = sinVal.data();
    } else {
        m_prmsGpu.sinVal = d_sinVal;
        m_prmsCpu.sinVal = sinVal.data();
    }
    m_prmsGpu.cellAssoc = d_cellAssoc;
    m_prmsCpu.cellAssoc = cellAssoc.data();

    m_ueStatusGpu.riActUe          = d_riActUe;
    m_ueStatusGpu.newDataActUe     = d_newDataActUe;
    m_ueStatusGpu.layerSelSolLastTx = d_layerSelSolLastTx;
    m_ueStatusCpu.riActUe          = riActUe.data();
    m_ueStatusCpu.newDataActUe     = newDataActUe.data();
    m_ueStatusCpu.layerSelSolLastTx = layerSelSolLastTx.data();

    m_schdSolGpu.setSchdUePerCellTTI = d_setSchdUePerCellTTI;
    m_schdSolGpu.allocSol            = d_allocSol;
    m_schdSolGpu.layerSelSol         = d_layerSelSol;
    m_schdSolCpu.setSchdUePerCellTTI = setSchdUePerCellTTI.data();
    m_schdSolCpu.allocSol            = allocSol.data();
    m_schdSolCpu.layerSelSol         = layerSelSolCpu.data();
}

void McLayerSelData::fillSinValDescending()
{
    // For each (uIdx, prgIdx): sinVal[..0] = 10.0, sinVal[..i] = 10.0 - i*0.5.
    // With sinValThr = 0.1 the threshold becomes 1.0 so all layers up to lIdx=nUeAnt-1
    // satisfy `sinVal[lIdx] >= maxSinValThr` and the inner loop body executes.
    for (uint16_t u = 0; u < m_nActiveUe; ++u) {
        for (uint16_t p = 0; p < m_nPrbGrp; ++p) {
            for (uint8_t l = 0; l < m_nUeAnt; ++l) {
                size_t idx = static_cast<size_t>(u) * m_nPrbGrp * m_nUeAnt
                             + static_cast<size_t>(p) * m_nUeAnt
                             + l;
                sinVal[idx] = 10.0f - static_cast<float>(l) * 0.5f;
            }
        }
    }
}

void McLayerSelData::scheduleAllUEs()
{
    for (uint16_t u = 0; u < m_nUe; ++u) {
        setSchdUePerCellTTI[u] = u;
    }
}

void McLayerSelData::buildType0Allocation()
{
    // Place every UE on cell 0.
    std::fill(cellAssoc.begin(), cellAssoc.end(), 0);
    for (uint16_t u = 0; u < m_nUe; ++u) {
        cellAssoc[0 * m_nUe + u] = 1;
    }

    // Round-robin: PRG p of cell 0 allocated to UE (p % m_nUe). Other cells unused.
    std::fill(allocSol.begin(), allocSol.end(), -1);
    if (m_nUe > 0) {
        for (uint16_t p = 0; p < m_nPrbGrp; ++p) {
            allocSol[p * m_nCell + 0] = static_cast<int16_t>(p % m_nUe);
        }
    }
}

void McLayerSelData::buildType1Allocation(uint16_t startPrg, uint16_t endPrg)
{
    std::fill(allocSol.begin(), allocSol.end(), -1);
    if (endPrg == 0) {
        endPrg = (m_nPrbGrp > 0) ? static_cast<uint16_t>(m_nPrbGrp / 2 + 1) : 0;
    }
    if (endPrg > m_nPrbGrp) {
        endPrg = m_nPrbGrp;
    }
    for (uint16_t u = 0; u < m_nUe; ++u) {
        allocSol[2*u + 0] = static_cast<int16_t>(startPrg);
        allocSol[2*u + 1] = static_cast<int16_t>(endPrg);
    }
}

void McLayerSelData::setRiActUe(bool validRi)
{
    if (validRi) {
        for (uint16_t u = 0; u < m_nActiveUe; ++u) {
            // pick a value within [1, nUeAnt]
            riActUe[u] = static_cast<int8_t>((u % m_nUeAnt) + 1);
        }
    } else {
        // Invalid RI: 0 falls outside [1, nUeAnt] so the invalid-RI branch executes.
        std::fill(riActUe.begin(), riActUe.end(), 0);
    }
}

void McLayerSelData::setHarqInputs(bool mixed)
{
    if (mixed) {
        for (uint16_t u = 0; u < m_nActiveUe; ++u) {
            newDataActUe[u] = static_cast<int8_t>(u % 2); // alternating 0/1
        }
    } else {
        std::fill(newDataActUe.begin(), newDataActUe.end(), 1);
    }
    for (uint16_t u = 0; u < m_nUe; ++u) {
        layerSelSolLastTx[u] = static_cast<uint8_t>((u % m_nUeAnt) + 1);
    }
}

void McLayerSelData::resetOutputs()
{
    std::fill(layerSelSolGpu.begin(), layerSelSolGpu.end(), SENTINEL_LAYERS);
    std::fill(layerSelSolCpu.begin(), layerSelSolCpu.end(), SENTINEL_LAYERS);
}

void McLayerSelData::copyToDevice(cudaStream_t strm)
{
    CUDA_CHECK_ERR(cudaMemcpyAsync(d_setSchdUePerCellTTI, setSchdUePerCellTTI.data(),
                                   sizeof(uint16_t) * setSchdUePerCellTTI.size(),
                                   cudaMemcpyHostToDevice, strm));
    CUDA_CHECK_ERR(cudaMemcpyAsync(d_allocSol, allocSol.data(),
                                   sizeof(int16_t) * allocSol.size(),
                                   cudaMemcpyHostToDevice, strm));
    CUDA_CHECK_ERR(cudaMemcpyAsync(d_cellAssoc, cellAssoc.data(),
                                   sizeof(uint8_t) * cellAssoc.size(),
                                   cudaMemcpyHostToDevice, strm));
    CUDA_CHECK_ERR(cudaMemcpyAsync(d_sinVal, sinVal.data(),
                                   sizeof(float) * sinVal.size(),
                                   cudaMemcpyHostToDevice, strm));
    CUDA_CHECK_ERR(cudaMemcpyAsync(d_riActUe, riActUe.data(),
                                   sizeof(int8_t) * riActUe.size(),
                                   cudaMemcpyHostToDevice, strm));
    CUDA_CHECK_ERR(cudaMemcpyAsync(d_newDataActUe, newDataActUe.data(),
                                   sizeof(int8_t) * newDataActUe.size(),
                                   cudaMemcpyHostToDevice, strm));
    CUDA_CHECK_ERR(cudaMemcpyAsync(d_layerSelSolLastTx, layerSelSolLastTx.data(),
                                   sizeof(uint8_t) * layerSelSolLastTx.size(),
                                   cudaMemcpyHostToDevice, strm));
    CUDA_CHECK_ERR(cudaMemcpyAsync(d_layerSelSol, layerSelSolGpu.data(),
                                   sizeof(uint8_t) * layerSelSolGpu.size(),
                                   cudaMemcpyHostToDevice, strm));
}

void McLayerSelData::copyOutputFromDevice(cudaStream_t strm)
{
    CUDA_CHECK_ERR(cudaMemcpyAsync(layerSelSolGpu.data(), d_layerSelSol,
                                   sizeof(uint8_t) * layerSelSolGpu.size(),
                                   cudaMemcpyDeviceToHost, strm));
}

bool McLayerSelData::compareOutputs(const char* scenName) const
{
    bool ok = true;
    for (uint16_t u = 0; u < m_nUe; ++u) {
        if (layerSelSolGpu[u] != layerSelSolCpu[u]) {
            ADD_FAILURE() << "[" << scenName << "] mismatch uIdx=" << u
                          << ": gpu=" << static_cast<unsigned>(layerSelSolGpu[u])
                          << " cpu=" << static_cast<unsigned>(layerSelSolCpu[u]);
            ok = false;
        }
    }
    return ok;
}

////////////////////////////////////////////////////////////////////////////////
// Scenario helpers
////////////////////////////////////////////////////////////////////////////////

namespace {

/// Run setup() + run() on a stack-allocated `cumac::multiCellLayerSel`, then a
/// `cumac::multiCellLayerSelCpu` on the host inputs, and compare. The scoped
/// block triggers both destructors when it returns.
///
/// Asim selects which constructor and which kernel family is used.
/// in_ri selects between SRS-based (0) and RI-based (1) layer selection inside setup.
///
/// Returns 0 on PASS, -1 on FAIL.
int runScenarioAndValidate(const char* scenName,
                           McLayerSelData& d,
                           uint8_t Asim,
                           uint8_t in_ri,
                           cudaStream_t strm)
{
    d.copyToDevice(strm);

    // ---- GPU run ----
    {
        cumac::multiCellLayerSel mcLayerSel(d.getGpuPrms(), Asim); // 2-arg ctor (Asim path)
        mcLayerSel.setup(d.getGpuUeStatus(), d.getGpuSchdSol(), d.getGpuPrms(), in_ri, strm);
        mcLayerSel.run(strm);
        CUDA_CHECK_ERR(cudaStreamSynchronize(strm));
        mcLayerSel.debugLog(); // exercises the empty debugLog body
    } // destructor runs here

    d.copyOutputFromDevice(strm);
    CUDA_CHECK_ERR(cudaStreamSynchronize(strm));

    // ---- CPU reference ----
    {
        cumac::multiCellLayerSelCpu mcLayerSelCpu(d.getCpuPrms(), Asim);
        mcLayerSelCpu.setup(d.getCpuUeStatus(), d.getCpuSchdSol(), d.getCpuPrms());
        mcLayerSelCpu.run();
    }

    bool ok = d.compareOutputs(scenName);
    if (!ok) {
            ADD_FAILURE() << "scenario failed: " << scenName;
            return -1;
        }
        return 0;
}

/// Same as runScenarioAndValidate but uses the single-argument `multiCellLayerSel(prms)`
/// constructor, which sets Asim=0 implicitly. Used by `type0_no_harq` so that the
/// default constructor is also exercised at least once.
int runScenarioAndValidate_defaultCtor(const char* scenName,
                                       McLayerSelData& d,
                                       uint8_t in_ri,
                                       cudaStream_t strm)
{
    d.copyToDevice(strm);

    {
        cumac::multiCellLayerSel mcLayerSel(d.getGpuPrms()); // 1-arg ctor
        mcLayerSel.setup(d.getGpuUeStatus(), d.getGpuSchdSol(), d.getGpuPrms(), in_ri, strm);
        mcLayerSel.run(strm);
        CUDA_CHECK_ERR(cudaStreamSynchronize(strm));
    }

    d.copyOutputFromDevice(strm);
    CUDA_CHECK_ERR(cudaStreamSynchronize(strm));

    {
        cumac::multiCellLayerSelCpu mcLayerSelCpu(d.getCpuPrms()); // 1-arg ctor
        mcLayerSelCpu.setup(d.getCpuUeStatus(), d.getCpuSchdSol(), d.getCpuPrms());
        mcLayerSelCpu.run();
    }

    bool ok = d.compareOutputs(scenName);
    if (!ok) {
            ADD_FAILURE() << "scenario failed: " << scenName;
            return -1;
        }
        return 0;
}

/// Dispatch-error scenario: setup() is called and `kernelSelect()` is expected to
/// print an error and return without configuring a kernel. `run()` is NOT called
/// because the kernel function pointer is undefined in this state. We just verify
/// that setup() returns and the program does not crash.
int runDispatchErrorScenario(const char* scenName,
                             McLayerSelData& d,
                             uint8_t Asim,
                             uint8_t in_ri,
                             cudaStream_t strm)
{
    d.copyToDevice(strm);

    {
        cumac::multiCellLayerSel mcLayerSel(d.getGpuPrms(), Asim);
        mcLayerSel.setup(d.getGpuUeStatus(), d.getGpuSchdSol(), d.getGpuPrms(), in_ri, strm);
        // No run() — kernelSelect printed an error and returned early.
        CUDA_CHECK_ERR(cudaStreamSynchronize(strm));
    }

    return 0;
}

} // namespace

////////////////////////////////////////////////////////////////////////////////
// run_coverage_tests
////////////////////////////////////////////////////////////////////////////////

int run_coverage_tests(cudaStream_t strm)
{
    int result = 0;

    // Each scenario lives in its own scope to guarantee the GPU object's
    // destructor fires between scenarios.

    // non-Asim, type-0, no HARQ; uses the 1-arg constructor (Asim=0 implicit).
    {
        McLayerSelData d;
        d.configure(/*nCell*/2, /*nUe*/4, /*nPrbGrp*/4,
                    /*nBsAnt*/4, /*nUeAnt*/4,
                    /*allocType*/0, /*harqEnabled*/0,
                    /*dlSchInd*/1, /*Asim*/0);
        d.fillSinValDescending();
        d.scheduleAllUEs();
        d.buildType0Allocation();
        d.resetOutputs();
        if (runScenarioAndValidate_defaultCtor("type0_no_harq", d, /*in_ri*/0, strm) != 0)
            result = -1;
    }

    // non-Asim, type-1, no HARQ (2-arg ctor with Asim=0).
    {
        McLayerSelData d;
        d.configure(2, 4, 4, 4, 4, /*allocType*/1, /*harqEnabled*/0,
                    /*dlSchInd*/1, /*Asim*/0);
        d.fillSinValDescending();
        d.scheduleAllUEs();
        d.buildType1Allocation();
        d.resetOutputs();
        if (runScenarioAndValidate("type1_no_harq", d, /*Asim*/0, /*in_ri*/0, strm) != 0)
            result = -1;
    }

    // Asim, type-1, no HARQ, RI=0
    {
        McLayerSelData d;
        d.configure(2, 4, 4, 4, 4, /*allocType*/1, /*harqEnabled*/0,
                    /*dlSchInd*/1, /*Asim*/1);
        d.fillSinValDescending();
        d.scheduleAllUEs();
        d.buildType1Allocation();
        d.resetOutputs();
        if (runScenarioAndValidate("Asim_type1_no_harq", d, /*Asim*/1, /*in_ri*/0, strm) != 0)
            result = -1;
    }

    // Asim, type-1, no HARQ, RI=1
    // CPU reference still runs mcLayerSelKernel_type1 because the CPU code path
    // does not have a separate RI branch — the comparison checks structural
    // execution rather than RI-vs-SVD output equivalence.
    {
        McLayerSelData d;
        d.configure(2, 4, 4, 4, 4, /*allocType*/1, /*harqEnabled*/0,
                    /*dlSchInd*/1, /*Asim*/1);
        d.fillSinValDescending();
        d.scheduleAllUEs();
        d.buildType1Allocation();
        d.setRiActUe(/*validRi*/true);
        d.resetOutputs();

        d.copyToDevice(strm);
        {
            cumac::multiCellLayerSel mcLayerSel(d.getGpuPrms(), /*Asim*/1);
            mcLayerSel.setup(d.getGpuUeStatus(), d.getGpuSchdSol(), d.getGpuPrms(),
                             /*in_ri*/1, strm);
            mcLayerSel.run(strm);
            CUDA_CHECK_ERR(cudaStreamSynchronize(strm));
        }
        d.copyOutputFromDevice(strm);
        CUDA_CHECK_ERR(cudaStreamSynchronize(strm));

        // Expected (RI path, valid RI, numAllocPrg > 0): layerSelSol[u] == riActUe[setSchdUePerCellTTI[u]].
        bool ok = true;
        for (uint16_t u = 0; u < d.nUe(); ++u) {
            uint8_t expected = static_cast<uint8_t>(d.riActUe[d.setSchdUePerCellTTI[u]]);
            if (d.layerSelSolGpu[u] != expected) {
                ADD_FAILURE() << "[Asim_ri_no_harq] mismatch uIdx=" << u
                              << ": gpu=" << static_cast<unsigned>(d.layerSelSolGpu[u])
                              << " expected=" << static_cast<unsigned>(expected);
                ok = false;
            }
        }
        if (!ok) {
            ADD_FAILURE() << "scenario failed: Asim_ri_no_harq";
            result = -1;
        }
    }

    // Asim, type-1, HARQ enabled, RI=0
    // Compare against multiCellLayerSelCpu::mcLayerSelKernel_type1_harq.
    {
        McLayerSelData d;
        d.configure(2, 4, 4, 4, 4, /*allocType*/1, /*harqEnabled*/1,
                    /*dlSchInd*/1, /*Asim*/1);
        d.fillSinValDescending();
        d.scheduleAllUEs();
        d.buildType1Allocation();
        d.setHarqInputs(/*mixed*/false); // all new TX
        d.resetOutputs();
        if (runScenarioAndValidate("Asim_type1_harq", d, /*Asim*/1, /*in_ri*/0, strm) != 0)
            result = -1;
    }

    // Asim, type-1, HARQ enabled, RI=1
    {
        McLayerSelData d;
        d.configure(2, 4, 4, 4, 4, /*allocType*/1, /*harqEnabled*/1,
                    /*dlSchInd*/1, /*Asim*/1);
        d.fillSinValDescending();
        d.scheduleAllUEs();
        d.buildType1Allocation();
        d.setRiActUe(/*validRi*/true);
        d.setHarqInputs(/*mixed*/false); // all new TX
        d.resetOutputs();

        d.copyToDevice(strm);
        {
            cumac::multiCellLayerSel mcLayerSel(d.getGpuPrms(), /*Asim*/1);
            mcLayerSel.setup(d.getGpuUeStatus(), d.getGpuSchdSol(), d.getGpuPrms(),
                             /*in_ri*/1, strm);
            mcLayerSel.run(strm);
            CUDA_CHECK_ERR(cudaStreamSynchronize(strm));
        }
        d.copyOutputFromDevice(strm);
        CUDA_CHECK_ERR(cudaStreamSynchronize(strm));

        // All UEs are new TX so the RI-HARQ path matches the plain RI path:
        // layerSelSol[u] == riActUe[setSchdUePerCellTTI[u]].
        bool ok = true;
        for (uint16_t u = 0; u < d.nUe(); ++u) {
            uint8_t expected = static_cast<uint8_t>(d.riActUe[d.setSchdUePerCellTTI[u]]);
            if (d.layerSelSolGpu[u] != expected) {
                ADD_FAILURE() << "[Asim_ri_harq] mismatch uIdx=" << u
                              << ": gpu=" << static_cast<unsigned>(d.layerSelSolGpu[u])
                              << " expected=" << static_cast<unsigned>(expected);
                ok = false;
            }
        }
        if (!ok) {
            ADD_FAILURE() << "scenario failed: Asim_ri_harq";
            result = -1;
        }
    }

    // Asim with allocType=0 → dispatch error path.
    {
        McLayerSelData d;
        d.configure(2, 4, 4, 4, 4, /*allocType*/0, /*harqEnabled*/0,
                    /*dlSchInd*/1, /*Asim*/1);
        d.fillSinValDescending();
        d.scheduleAllUEs();
        d.buildType0Allocation();
        d.resetOutputs();
        if (runDispatchErrorScenario("dispatch_error_Asim_t0", d,
                                     /*Asim*/1, /*in_ri*/0, strm) != 0)
            result = -1;
    }

    // non-Asim with HARQ on → dispatch error path.
    {
        McLayerSelData d;
        d.configure(2, 4, 4, 4, 4, /*allocType*/1, /*harqEnabled*/1,
                    /*dlSchInd*/1, /*Asim*/0);
        d.fillSinValDescending();
        d.scheduleAllUEs();
        d.buildType1Allocation();
        d.setHarqInputs(false);
        d.resetOutputs();
        if (runDispatchErrorScenario("dispatch_error_harq_off", d,
                                     /*Asim*/0, /*in_ri*/0, strm) != 0)
            result = -1;
    }

    // type-1 with nUe smaller than nUePerBlk so the last block has
    // threads where `uIdx >= nUe` (boundary branch). nUePerBlk = floor(1024/nPrbGrp)
    // which is 256 for nPrbGrp=4; we pick nUe=3 so blockLocalUidx 3..255 fail the guard.
    {
        McLayerSelData d;
        d.configure(2, /*nUe*/3, 4, 4, 4, /*allocType*/1, /*harqEnabled*/0,
                    /*dlSchInd*/1, /*Asim*/0);
        d.fillSinValDescending();
        d.scheduleAllUEs();
        d.buildType1Allocation();
        d.resetOutputs();
        if (runScenarioAndValidate("uIdx_boundary", d, /*Asim*/0, /*in_ri*/0, strm) != 0)
            result = -1;
    }

    // sweep nUeAnt = 2 then 4 so the inner SVD loop runs with different bounds.
    for (uint8_t ant : {static_cast<uint8_t>(2), static_cast<uint8_t>(4)}) {
        McLayerSelData d;
        d.configure(1, 4, 4, 4, ant, /*allocType*/1, /*harqEnabled*/0,
                    /*dlSchInd*/1, /*Asim*/0);
        d.fillSinValDescending();
        d.scheduleAllUEs();
        d.buildType1Allocation();
        d.resetOutputs();
        char nm[64];
        std::snprintf(nm, sizeof(nm), "nUeAnt_sweep_%u", static_cast<unsigned>(ant));
        if (runScenarioAndValidate(nm, d, /*Asim*/0, /*in_ri*/0, strm) != 0)
            result = -1;
    }

    // Asim RI scenario with invalid RI values (0) so the invalid-RI branch
    // in mcLayerSelKernel_ri executes.
    {
        McLayerSelData d;
        d.configure(2, 4, 4, 4, 4, /*allocType*/1, /*harqEnabled*/0,
                    /*dlSchInd*/1, /*Asim*/1);
        d.fillSinValDescending();
        d.scheduleAllUEs();
        d.buildType1Allocation();
        d.setRiActUe(/*validRi*/false); // all zeros → invalid RI
        d.resetOutputs();

        d.copyToDevice(strm);
        {
            cumac::multiCellLayerSel mcLayerSel(d.getGpuPrms(), /*Asim*/1);
            mcLayerSel.setup(d.getGpuUeStatus(), d.getGpuSchdSol(), d.getGpuPrms(),
                             /*in_ri*/1, strm);
            mcLayerSel.run(strm);
            CUDA_CHECK_ERR(cudaStreamSynchronize(strm));
        }
        d.copyOutputFromDevice(strm);
        CUDA_CHECK_ERR(cudaStreamSynchronize(strm));

        // Invalid RI + numAllocPrg>0 → layerSelSol[u] == 1.
        bool ok = true;
        for (uint16_t u = 0; u < d.nUe(); ++u) {
            if (d.layerSelSolGpu[u] != 1) {
                ADD_FAILURE() << "[ri_invalid] mismatch uIdx=" << u
                              << ": gpu=" << static_cast<unsigned>(d.layerSelSolGpu[u]) << " expected=1";
                ok = false;
            }
        }
        if (!ok) {
            ADD_FAILURE() << "scenario failed: ri_invalid";
            result = -1;
        }
    }

    // type-0 with some scheduled UEs left unallocated (allocSol does not
    // reference them) so the GPU kernel returns the sentinel 0xFF for them.
    // CPU reference matches because it skips PRGs whose allocSol[*] != uIdx.
    {
        McLayerSelData d;
        d.configure(2, /*nUe*/4, 4, 4, 4, /*allocType*/0, /*harqEnabled*/0,
                    /*dlSchInd*/1, /*Asim*/0);
        d.fillSinValDescending();
        d.scheduleAllUEs();
        d.buildType0Allocation();
        // Reset half of cell 0's allocations to -1 so UE2 and UE3 get no PRG.
        for (uint16_t p = 0; p < d.nPrbGrp(); ++p) {
            int16_t& slot = d.allocSol[p * d.nCell() + 0];
            if (slot == 2 || slot == 3) {
                slot = -1;
            }
        }
        d.resetOutputs();
        if (runScenarioAndValidate("cellAssoc_unselected", d, /*Asim*/0, /*in_ri*/0, strm) != 0)
            result = -1;
    }

    // Asim+HARQ with mixed newDataActUe (alternating new TX and re-TX),
    // so the kernel hits both the new-TX numerator/denominator path and
    // the re-TX path that reads layerSelSolLastTx.
    {
        McLayerSelData d;
        d.configure(2, 4, 4, 4, 4, /*allocType*/1, /*harqEnabled*/1,
                    /*dlSchInd*/1, /*Asim*/1);
        d.fillSinValDescending();
        d.scheduleAllUEs();
        d.buildType1Allocation();
        d.setHarqInputs(/*mixed*/true);
        d.resetOutputs();
        if (runScenarioAndValidate("harq_newData_mix", d, /*Asim*/1, /*in_ri*/0, strm) != 0)
            result = -1;
    }

    // UL path (dlSchInd=0) so the `else { nTxAnt = nUeAnt; nRxAnt = nBsAnt; }`
    // branch in setup() executes.
    {
        McLayerSelData d;
        d.configure(1, 4, 4, 4, 4, /*allocType*/1, /*harqEnabled*/0,
                    /*dlSchInd*/0, /*Asim*/0);
        d.fillSinValDescending();
        d.scheduleAllUEs();
        d.buildType1Allocation();
        d.resetOutputs();
        if (runScenarioAndValidate("ul_path", d, /*Asim*/0, /*in_ri*/0, strm) != 0)
            result = -1;
    }

    // type-1 with allocSol[2*u] == allocSol[2*u+1] for some UEs
    // so that the device kernel hits `numAllocPrg == 0` and writes 0xFF.
    {
        McLayerSelData d;
        d.configure(1, 4, 4, 4, 4, /*allocType*/1, /*harqEnabled*/0,
                    /*dlSchInd*/1, /*Asim*/0);
        d.fillSinValDescending();
        d.scheduleAllUEs();
        d.buildType1Allocation();
        // UE 0 and UE 2 get zero allocation; UE 1 and UE 3 keep the default.
        d.allocSol[2*0]   = 1; d.allocSol[2*0 + 1] = 1;
        d.allocSol[2*2]   = 2; d.allocSol[2*2 + 1] = 2;
        d.resetOutputs();
        if (runScenarioAndValidate("type1_zeroAllocPrg", d, /*Asim*/0, /*in_ri*/0, strm) != 0)
            result = -1;
    }

    // type-1 with sinVal[indexTemp] == 0 for some (uIdx, prgIdx) so that
    // `maxSinValThr > 0` evaluates false and the inner SVD loop is skipped.
    {
        McLayerSelData d;
        d.configure(1, 4, 4, 4, 4, /*allocType*/1, /*harqEnabled*/0,
                    /*dlSchInd*/1, /*Asim*/0);
        d.fillSinValDescending();
        d.scheduleAllUEs();
        d.buildType1Allocation();
        // Zero out the leading singular values for UE 0 across all PRGs.
        // Also set the tail values to be below threshold so the loop iterates
        // multiple times without breaking on UE 1.
        for (uint16_t p = 0; p < d.nPrbGrp(); ++p) {
            d.sinVal[0 * d.nPrbGrp() * d.nUeAnt() + p * d.nUeAnt() + 0] = 0.0f;
            // UE 1, PRG p: sinVal = [10, 0.5, 0.5, 0.5] so maxSinValThr=1.0 and
            // the inner loop iterates without finding a match.
            d.sinVal[1 * d.nPrbGrp() * d.nUeAnt() + p * d.nUeAnt() + 0] = 10.0f;
            d.sinVal[1 * d.nPrbGrp() * d.nUeAnt() + p * d.nUeAnt() + 1] = 0.5f;
            d.sinVal[1 * d.nPrbGrp() * d.nUeAnt() + p * d.nUeAnt() + 2] = 0.5f;
            d.sinVal[1 * d.nPrbGrp() * d.nUeAnt() + p * d.nUeAnt() + 3] = 0.5f;
        }
        d.resetOutputs();
        if (runScenarioAndValidate("type1_partialSinVal", d, /*Asim*/0, /*in_ri*/0, strm) != 0)
            result = -1;
    }

    // Asim+RI with mixed allocation (some UEs have numAllocPrg=0)
    // so the `else { layerSelSol = 0xFF }` branches in kernel_ri execute.
    {
        McLayerSelData d;
        d.configure(2, 4, 4, 4, 4, /*allocType*/1, /*harqEnabled*/0,
                    /*dlSchInd*/1, /*Asim*/1);
        d.fillSinValDescending();
        d.scheduleAllUEs();
        d.buildType1Allocation();
        d.setRiActUe(/*validRi*/true);
        // UE 1 (valid RI) gets numAllocPrg=0 →
        // UE 3 has valid RI by default and gets numAllocPrg=0 → another hit.
        d.allocSol[2*1] = 0; d.allocSol[2*1 + 1] = 0;
        d.allocSol[2*3] = 0; d.allocSol[2*3 + 1] = 0;
        // UE 0 and UE 2: keep valid allocation, make their RI invalid (0)
        // to combine the invalid-RI branch with numAllocPrg=0 on the other UEs.
        d.riActUe[d.setSchdUePerCellTTI[0]] = 0;
        d.riActUe[d.setSchdUePerCellTTI[2]] = 0;
        d.resetOutputs();

        d.copyToDevice(strm);
        {
            cumac::multiCellLayerSel mcLayerSel(d.getGpuPrms(), /*Asim*/1);
            mcLayerSel.setup(d.getGpuUeStatus(), d.getGpuSchdSol(), d.getGpuPrms(),
                             /*in_ri*/1, strm);
            mcLayerSel.run(strm);
            CUDA_CHECK_ERR(cudaStreamSynchronize(strm));
        }
        d.copyOutputFromDevice(strm);
        CUDA_CHECK_ERR(cudaStreamSynchronize(strm));

        // Expected per kernel_ri (Asim/RI, no HARQ):
        // UE0: valid alloc + invalid RI (0) → numAllocPrg>0 + invalid → 1
        // UE1: zero alloc + valid RI → numAllocPrg==0 → 0xFF
        // UE2: valid alloc + invalid RI (0) → 1
        // UE3: zero alloc + valid RI → 0xFF
        uint8_t expect[4] = {1, 0xFF, 1, 0xFF};
        bool ok = true;
        for (uint16_t u = 0; u < d.nUe(); ++u) {
            if (d.layerSelSolGpu[u] != expect[u]) {
                ADD_FAILURE() << "[ri_zeroAllocPrg] mismatch uIdx=" << u
                              << ": gpu=" << static_cast<unsigned>(d.layerSelSolGpu[u])
                              << " expected=" << static_cast<unsigned>(expect[u]);
                ok = false;
            }
        }
        if (!ok) {
            ADD_FAILURE() << "scenario failed: ri_zeroAllocPrg";
            result = -1;
        }
    }

    // Asim+HARQ with numAllocPrg=0 for some UEs and mixed newDataActUe
    // so kernel_type1_harq covers both the new-TX numAllocPrg=0 branch
    // and the re-TX branch.
    {
        McLayerSelData d;
        d.configure(2, 4, 4, 4, 4, /*allocType*/1, /*harqEnabled*/1,
                    /*dlSchInd*/1, /*Asim*/1);
        d.fillSinValDescending();
        d.scheduleAllUEs();
        d.buildType1Allocation();
        d.setHarqInputs(/*mixed*/true); // newDataActUe alternates 0/1
        // UE 1: new TX (newDataActUe=1) + numAllocPrg=0
        d.newDataActUe[d.setSchdUePerCellTTI[1]] = 1;
        d.allocSol[2*1] = 1; d.allocSol[2*1 + 1] = 1;
        d.resetOutputs();
        if (runScenarioAndValidate("harq_zeroAllocPrg", d, /*Asim*/1, /*in_ri*/0, strm) != 0)
            result = -1;
    }

    // type-0 with mixed sinVal patterns so the inner SVD loop hits both
    // branches of `sinVal[lIdx] >= maxSinValThr` (break vs continue) and
    // the outer `maxSinValThr > 0` false branch.
    {
        McLayerSelData d;
        d.configure(1, 4, 4, 4, 4, /*allocType*/0, /*harqEnabled*/0,
                    /*dlSchInd*/1, /*Asim*/0);
        d.fillSinValDescending();
        d.scheduleAllUEs();
        d.buildType0Allocation();
        // UE 0: sinVal[0]=0 → maxSinValThr=0 → skip inner loop entirely.
        for (uint16_t p = 0; p < d.nPrbGrp(); ++p) {
            d.sinVal[0 * d.nPrbGrp() * d.nUeAnt() + p * d.nUeAnt() + 0] = 0.0f;
        }
        // UE 1: sinVal = [10, 0.5, 0.5, 5.0] → threshold=1.0, loop iterates on
        // lIdx=3 (5.0>=1 → break, numLayers=4). Hits a non-immediate iteration.
        for (uint16_t p = 0; p < d.nPrbGrp(); ++p) {
            d.sinVal[1 * d.nPrbGrp() * d.nUeAnt() + p * d.nUeAnt() + 0] = 10.0f;
            d.sinVal[1 * d.nPrbGrp() * d.nUeAnt() + p * d.nUeAnt() + 1] = 0.5f;
            d.sinVal[1 * d.nPrbGrp() * d.nUeAnt() + p * d.nUeAnt() + 2] = 0.5f;
            d.sinVal[1 * d.nPrbGrp() * d.nUeAnt() + p * d.nUeAnt() + 3] = 5.0f;
        }
        // UE 2: sinVal = [10, 0.5, 0.5, 0.5] → loop iterates all the way without
        // finding a match, exits normally with numLayers=1.
        for (uint16_t p = 0; p < d.nPrbGrp(); ++p) {
            d.sinVal[2 * d.nPrbGrp() * d.nUeAnt() + p * d.nUeAnt() + 0] = 10.0f;
            d.sinVal[2 * d.nPrbGrp() * d.nUeAnt() + p * d.nUeAnt() + 1] = 0.5f;
            d.sinVal[2 * d.nPrbGrp() * d.nUeAnt() + p * d.nUeAnt() + 2] = 0.5f;
            d.sinVal[2 * d.nPrbGrp() * d.nUeAnt() + p * d.nUeAnt() + 3] = 0.5f;
        }
        d.resetOutputs();
        if (runScenarioAndValidate("type0_partial_sinVal", d, /*Asim*/0, /*in_ri*/0, strm) != 0)
            result = -1;
    }

    // Asim+RI (no HARQ) with invalid RI AND numAllocPrg=0 for the same UE
    // so kernel_ri's `else (invalid RI) { else (numAllocPrg==0) }` branch
    // executes.
    {
        McLayerSelData d;
        d.configure(2, 4, 4, 4, 4, /*allocType*/1, /*harqEnabled*/0,
                    /*dlSchInd*/1, /*Asim*/1);
        d.fillSinValDescending();
        d.scheduleAllUEs();
        d.buildType1Allocation();
        d.setRiActUe(/*validRi*/true);
        // UE 1 and UE 3: invalid RI (0) + zero alloc
        d.riActUe[d.setSchdUePerCellTTI[1]] = 0;
        d.allocSol[2*1] = 1; d.allocSol[2*1 + 1] = 1;
        d.riActUe[d.setSchdUePerCellTTI[3]] = 0;
        d.allocSol[2*3] = 2; d.allocSol[2*3 + 1] = 2;
        d.resetOutputs();

        d.copyToDevice(strm);
        {
            cumac::multiCellLayerSel mcLayerSel(d.getGpuPrms(), /*Asim*/1);
            mcLayerSel.setup(d.getGpuUeStatus(), d.getGpuSchdSol(), d.getGpuPrms(),
                             /*in_ri*/1, strm);
            mcLayerSel.run(strm);
            CUDA_CHECK_ERR(cudaStreamSynchronize(strm));
        }
        d.copyOutputFromDevice(strm);
        CUDA_CHECK_ERR(cudaStreamSynchronize(strm));

        // UE0/UE2: valid RI + valid alloc → riVal; UE1/UE3: invalid RI + zero alloc → 0xFF
        uint8_t expect[4] = {
            static_cast<uint8_t>(d.riActUe[d.setSchdUePerCellTTI[0]]),
            0xFF,
            static_cast<uint8_t>(d.riActUe[d.setSchdUePerCellTTI[2]]),
            0xFF
        };
        bool ok = true;
        for (uint16_t u = 0; u < d.nUe(); ++u) {
            if (d.layerSelSolGpu[u] != expect[u]) {
                ADD_FAILURE() << "[ri_invalid_zeroAlloc] mismatch uIdx=" << u
                              << ": gpu=" << static_cast<unsigned>(d.layerSelSolGpu[u])
                              << " expected=" << static_cast<unsigned>(expect[u]);
                ok = false;
            }
        }
        if (!ok) {
            ADD_FAILURE() << "scenario failed: ri_invalid_zeroAlloc";
            result = -1;
        }
    }

    // Asim+HARQ (RI=0) with mixed sinVal patterns so kernel_type1_harq
    // hits both branches of its inner SVD loop.
    {
        McLayerSelData d;
        d.configure(1, 4, 4, 4, 4, /*allocType*/1, /*harqEnabled*/1,
                    /*dlSchInd*/1, /*Asim*/1);
        d.fillSinValDescending();
        d.scheduleAllUEs();
        d.buildType1Allocation();
        d.setHarqInputs(/*mixed*/false); // all new TX
        // UE 0: maxSinValThr == 0 path
        for (uint16_t p = 0; p < d.nPrbGrp(); ++p) {
            d.sinVal[0 * d.nPrbGrp() * d.nUeAnt() + p * d.nUeAnt() + 0] = 0.0f;
        }
        // UE 1: loop iterates without finding a match
        for (uint16_t p = 0; p < d.nPrbGrp(); ++p) {
            d.sinVal[1 * d.nPrbGrp() * d.nUeAnt() + p * d.nUeAnt() + 0] = 10.0f;
            d.sinVal[1 * d.nPrbGrp() * d.nUeAnt() + p * d.nUeAnt() + 1] = 0.5f;
            d.sinVal[1 * d.nPrbGrp() * d.nUeAnt() + p * d.nUeAnt() + 2] = 0.5f;
            d.sinVal[1 * d.nPrbGrp() * d.nUeAnt() + p * d.nUeAnt() + 3] = 0.5f;
        }
        // UE 2: loop iterates with a mid-loop match
        for (uint16_t p = 0; p < d.nPrbGrp(); ++p) {
            d.sinVal[2 * d.nPrbGrp() * d.nUeAnt() + p * d.nUeAnt() + 0] = 10.0f;
            d.sinVal[2 * d.nPrbGrp() * d.nUeAnt() + p * d.nUeAnt() + 1] = 5.0f;
            d.sinVal[2 * d.nPrbGrp() * d.nUeAnt() + p * d.nUeAnt() + 2] = 0.5f;
            d.sinVal[2 * d.nPrbGrp() * d.nUeAnt() + p * d.nUeAnt() + 3] = 0.5f;
        }
        d.resetOutputs();
        if (runScenarioAndValidate("harq_partial_sinVal", d, /*Asim*/1, /*in_ri*/0, strm) != 0)
            result = -1;
    }

    // Asim+RI+HARQ with full mix of:
    // * new TX + valid RI + numAllocPrg>0 (default)
    // * new TX + valid RI + numAllocPrg=0
    // * new TX + invalid RI + numAllocPrg>0
    // * new TX + invalid RI + numAllocPrg=0
    // * re-TX (newDataActUe=0) → reads layerSelSolLastTx
    {
        // nUe=5 so we can give each UE a distinct combination.
        McLayerSelData d;
        d.configure(2, /*nUe*/5, 4, 4, 4, /*allocType*/1, /*harqEnabled*/1,
                    /*dlSchInd*/1, /*Asim*/1);
        d.fillSinValDescending();
        d.scheduleAllUEs();
        d.buildType1Allocation();
        d.setRiActUe(/*validRi*/true);
        d.setHarqInputs(/*mixed*/false); // start with all new TX

        // UE0: new TX, valid RI=1, numAllocPrg>0 → expected layerSelSol = 1
        d.newDataActUe[0] = 1; d.riActUe[0] = 1;

        // UE1: new TX, valid RI=2, numAllocPrg=0 → expected = 0xFF
        d.newDataActUe[1] = 1; d.riActUe[1] = 2;
        d.allocSol[2*1] = 0; d.allocSol[2*1 + 1] = 0;

        // UE2: new TX, invalid RI=0, numAllocPrg>0 → expected = 1
        d.newDataActUe[2] = 1; d.riActUe[2] = 0;

        // UE3: new TX, invalid RI=0, numAllocPrg=0 → expected = 0xFF
        d.newDataActUe[3] = 1; d.riActUe[3] = 0;
        d.allocSol[2*3] = 0; d.allocSol[2*3 + 1] = 0;

        // UE4: re-TX (newDataActUe=0) → expected = layerSelSolLastTx[4]
        d.newDataActUe[4] = 0;
        d.layerSelSolLastTx[4] = 3;

        d.resetOutputs();

        d.copyToDevice(strm);
        {
            cumac::multiCellLayerSel mcLayerSel(d.getGpuPrms(), /*Asim*/1);
            mcLayerSel.setup(d.getGpuUeStatus(), d.getGpuSchdSol(), d.getGpuPrms(),
                             /*in_ri*/1, strm);
            mcLayerSel.run(strm);
            CUDA_CHECK_ERR(cudaStreamSynchronize(strm));
        }
        d.copyOutputFromDevice(strm);
        CUDA_CHECK_ERR(cudaStreamSynchronize(strm));

        uint8_t expect[5] = {
            1,    // UE0: valid RI=1
            0xFF, // UE1: valid RI=2 but zero alloc
            1,    // UE2: invalid RI, valid alloc
            0xFF, // UE3: invalid RI, zero alloc
            3,    // UE4: re-TX, returns layerSelSolLastTx
        };
        bool ok = true;
        for (uint16_t u = 0; u < d.nUe(); ++u) {
            if (d.layerSelSolGpu[u] != expect[u]) {
                ADD_FAILURE() << "[ri_harq_full_mix] mismatch uIdx=" << u
                              << ": gpu=" << static_cast<unsigned>(d.layerSelSolGpu[u])
                              << " expected=" << static_cast<unsigned>(expect[u]);
                ok = false;
            }
        }
        if (!ok) {
            ADD_FAILURE() << "scenario failed: ri_harq_full_mix";
            result = -1;
        }
    }

    // Per-scenario failures are reported via ADD_FAILURE(), which already
    // marks the enclosing test failed and names the scenario.
    return result;
}

TEST(MultiCellLayerSel, CoverageScenarios)
{
    cudaStream_t strm;
    ASSERT_EQ(cudaStreamCreate(&strm), cudaSuccess);
    int ret = run_coverage_tests(strm);
    ASSERT_EQ(cudaStreamDestroy(strm), cudaSuccess);
    ASSERT_EQ(ret, 0) << "run_coverage_tests reported a failure";
}

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    const int rc = RUN_ALL_TESTS();

    return rc;
}
