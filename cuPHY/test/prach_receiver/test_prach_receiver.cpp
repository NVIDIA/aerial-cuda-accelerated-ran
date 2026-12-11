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

#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <vector>
#include <stdexcept>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <climits>
#include <cstdlib>
#include <array>
#include <utility>
#include <complex>
#include <numeric>

#include <cuda_fp16.h>
#include <cuComplex.h>
#include "cuphy.h"
#include "cuphy_internal.h"
#include "cuphy.hpp"
#include "prach_receiver/prach_receiver.hpp"


namespace
{

// Query active device and return an architecture code of the form
// major*100 + minor*10 (e.g., 800 for SM80), matching the fused front-end's arch dispatch.
static unsigned int getCudaArch()
{
    int         device = 0;
    cudaError_t err    = cudaGetDevice(&device);
    if(err != cudaSuccess)
    {
        return 800; // default to SM80
    }
    cudaDeviceProp props{};
    err = cudaGetDeviceProperties(&props, device);
    if(err != cudaSuccess)
    {
        return 800;
    }
    // Map to values used by the fused arch dispatch: e.g., 800, 860, 870, 890, 900, 1000, 1200, 1210
    return static_cast<unsigned int>(props.major * 100 + props.minor * 10);
}

template <typename T>
static void cudaAllocAndZero(T** ptr, size_t count)
{
    ASSERT_EQ(cudaSuccess, cudaMalloc(reinterpret_cast<void**>(ptr), count * sizeof(T)));
    ASSERT_EQ(cudaSuccess, cudaMemset(*ptr, 0, count * sizeof(T)));
}

// Device buffers handed to the receiver are zeroed, not merely allocated. d_y_u_ref is a kernel
// input that these tests never fill, and PrachInternalStaticParamPerOcca's copy constructor
// deep-copies both it and the workspace, so a bare allocation leaves every test correlating against
// undefined memory -- compute-sanitizer --tool initcheck flags both the kernel reads and the host
// copies. Zero is a fine reference sequence here: these tests assert status and detection counts on
// zero or synthetic RX, not correlation values.
// cuphy::buffer's vector constructor allocates, copies, and throws cuda_exception on failure, so
// this also gives the allocation a checked failure path.
template <typename T>
static cuphy::buffer<T, cuphy::device_alloc> zeroedDeviceBuffer(size_t numElements)
{
    return cuphy::buffer<T, cuphy::device_alloc>(std::vector<T>(numElements, T{}));
}

static size_t nextPowerOfTwo(size_t v)
{
    if(v == 0) return 1;
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
#if ULONG_MAX > 0xFFFFFFFF
    v |= v >> 32;
#endif
    return v + 1;
}

struct PrachTestConfig
{
    // Core parameters
    uint32_t L_RA;
    uint32_t Nfft;
    uint32_t N_rep;
    uint32_t N_CS;
    uint32_t uCount;
    uint32_t N_nc;
    uint32_t N_ant;
    uint32_t mu;
    uint32_t delta_f_RA; // in Hz
    uint32_t kBar;
    bool     enableUlRxBf;
    uint16_t nUplinkStreams;
};

// Number of root sequences (u values) required to cover CUPHY_PRACH_RX_NUM_PREAMBLE preambles for a
// given (L_RA, N_CS). The fused front-end derives its u index as
//     NzonePerU = (N_CS == 0) ? 1 : L_RA / N_CS;
//     uIdx      = (global_idxZone % CUPHY_PRACH_RX_NUM_PREAMBLE) / NzonePerU;
// Thus, uCount needs to be at least this large to avoid out-of-bounds accesses.
static uint32_t requiredUCount(uint32_t L_RA, uint32_t N_CS)
{
    const uint32_t nZonePerU = (N_CS == 0) ? 1u : (L_RA / N_CS);
    if(nZonePerU == 0)
    {
        // N_CS > L_RA. Unreachable from the 3GPP N_CS tables, but reject here to avoid
        // division by zero. This should only be reachable with craft test inputs and not
        // in production usage.
        ADD_FAILURE() << "N_CS=" << N_CS << " exceeds L_RA=" << L_RA
                      << "; no uCount can cover " << CUPHY_PRACH_RX_NUM_PREAMBLE << " preambles";
        throw std::invalid_argument("PrachTestConfig: N_CS exceeds L_RA");
    }
    return (CUPHY_PRACH_RX_NUM_PREAMBLE + nZonePerU - 1) / nZonePerU;
}

// uCount for configs with one zone per root sequence (nZonePerU == 1, i.e. N_CS == 0 or
// N_CS > L_RA/2): every preamble then needs its own root.
constexpr uint32_t UCOUNT_ONE_ZONE_PER_ROOT = CUPHY_PRACH_RX_NUM_PREAMBLE;

// Throws an exception on an invalid config. A GTest ASSERT_* would only return from the helper,
// leaving an invalid value-initialized PrachParams in the out parameter.
static void fillPrachParams(const PrachTestConfig& cfg, PrachParams& out)
{
    const uint32_t needUCount = requiredUCount(cfg.L_RA, cfg.N_CS);
    if(cfg.uCount < needUCount)
    {
        ADD_FAILURE() << "uCount=" << cfg.uCount << " is too small for L_RA=" << cfg.L_RA
                      << ", N_CS=" << cfg.N_CS << " (need >= " << needUCount
                      << "); the fused front-end would read past the reference-sequence region";
        throw std::invalid_argument("PrachTestConfig: uCount too small for L_RA/N_CS");
    }

    out.N_CS       = cfg.N_CS;
    out.uCount     = cfg.uCount;
    out.L_RA       = cfg.L_RA;
    out.N_rep      = cfg.N_rep;
    out.delta_f_RA = cfg.delta_f_RA;
    out.N_ant      = cfg.N_ant;
    out.mu         = cfg.mu;
    out.Nfft       = cfg.Nfft;
    out.N_nc       = cfg.N_nc;
    out.kBar       = cfg.kBar;
}

static void makeOnesHalf2(std::vector<__half2>& v)
{
    for(auto& e : v)
    {
        e = __floats2half2_rn(1.0f, 0.0f);
    }
}

static void makeZerosHalf2(std::vector<__half2>& v)
{
    for(auto& e : v)
    {
        e = __floats2half2_rn(0.0f, 0.0f);
    }
}

static uint16_t findq(uint16_t u, uint16_t L_RA)
{
    for(uint16_t q = 0; q < L_RA; ++q)
    {
        if(((uint32_t)q * (uint32_t)u) % L_RA == 1)
            return q;
    }
    return 0;
}

static int computePdpTargetBinForPrmb0(const PrachParams& prm)
{
    // prmbCount = 0 → C_v = 0
    const int Nfft          = (int)prm.Nfft;
    const int L_RA          = (int)prm.L_RA;
    const int N_CS          = (int)prm.N_CS;
    const int zoneSearchGap = (int)(prm.Nfft / prm.L_RA);
    const int zoneSize      = (N_CS * Nfft + L_RA - 1) / L_RA;
    (void)zoneSize;                                // Not strictly needed for bin 0 of the zone
    int zone_start = (0 * Nfft + L_RA - 1) / L_RA; // C_v=0
    zone_start     = (Nfft - zone_start) & (Nfft - 1);
    int bin        = (zone_start - zoneSearchGap + Nfft) & (Nfft - 1);
    return bin;
}

static void generateZcYRef(uint16_t L_RA, uint16_t u, std::vector<__half2>& out)
{
    out.resize(L_RA);
    std::vector<std::complex<double>> x_u(L_RA);
    const double                      pi = std::acos(-1.0);
    for(int i = 0; i < L_RA; ++i)
    {
        double phase = -pi * (double)u * (double)i * (double)(i + 1) / (double)L_RA;
        x_u[i]       = std::exp(std::complex<double>(0.0, phase));
    }
    std::complex<double> sum         = std::accumulate(x_u.begin(), x_u.end(), std::complex<double>(0.0, 0.0));
    uint16_t             q           = findq(u, L_RA);
    double               invsqrt_lra = 1.0 / std::sqrt((double)L_RA);
    for(int m = 0; m < L_RA; ++m)
    {
        std::complex<double> y = sum * x_u[0] * std::conj(x_u[(q * m) % L_RA]) * invsqrt_lra;
        out[m]                 = __floats2half2_rn((float)y.real(), (float)y.imag());
    }
}

static void prepareInputRx(const PrachParams& prm, uint32_t kBar, bool useRefSignal, const std::vector<__half2>& y_ref, int mShift, float amplitude, std::vector<__half2>& host)
{
    const int    L_ORAN = (prm.L_RA == 139 ? 144 : 864);
    const size_t total  = static_cast<size_t>(prm.N_ant) * prm.N_rep * L_ORAN;
    host.resize(total);
    makeZerosHalf2(host);
    if(useRefSignal)
    {
        // For each antenna and repetition, set portion [kBar, kBar+L_RA) to y_ref with linear phase to shift IFFT peak to mShift
        for(uint32_t a = 0; a < prm.N_ant; ++a)
        {
            for(uint32_t r = 0; r < prm.N_rep; ++r)
            {
                size_t base = (static_cast<size_t>(a) * prm.N_rep + r) * L_ORAN;
                for(uint32_t i = 0; i < prm.L_RA; ++i)
                {
                    float       xr        = __low2float(y_ref[i]);
                    float       xi        = __high2float(y_ref[i]);
                    const float TWO_PI    = 6.28318530717958647692f;
                    float       angle     = TWO_PI * (float)(i % prm.Nfft) * (float)(mShift % (int)prm.Nfft) / (float)prm.Nfft;
                    float       ca        = cosf(angle);
                    float       sa        = sinf(angle);
                    float       rr        = amplitude * (xr * ca - xi * sa);
                    float       ri        = amplitude * (xr * sa + xi * ca);
                    host[base + kBar + i] = __floats2half2_rn(rr, ri);
                }
            }
        }
    }
}

static void runSingleOccasionTest(const PrachTestConfig& cfg,
                                  bool                   onesSignal,
                                  uint32_t&              outNumDetected,
                                  float&                 outRssiDb,
                                  float&                 outInterfDb)
{
    // Ensure no stale CUDA error from prior tests affects this run.
    (void)cudaGetLastError();


    PrachInternalStaticParamPerOcca h_staticOcca{};
    fillPrachParams(cfg, h_staticOcca.prach_params);
    h_staticOcca.enableUlRxBf = cfg.enableUlRxBf ? 1 : 0;

    const PrachParams&   prm = h_staticOcca.prach_params;
    std::vector<__half2> host_y_ref(static_cast<size_t>(prm.L_RA) * prm.uCount);
    // Use flat frequency reference (all ones) to produce strong IFFT peak at bin 0
    makeOnesHalf2(host_y_ref);

    // Allocate device buffers directly into host static struct
    h_staticOcca.prach_workspace_buffer = zeroedDeviceBuffer<float>(prachWorkspaceFloats(prm));
    h_staticOcca.d_y_u_ref              = zeroedDeviceBuffer<__half2>(prm.L_RA * prm.uCount);
    if(!host_y_ref.empty())
    {
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy(h_staticOcca.d_y_u_ref.addr(), host_y_ref.data(), host_y_ref.size() * sizeof(__half2), cudaMemcpyHostToDevice));
    }

    // Populate host static and device static
    // buffers already allocated directly in h_staticOcca above
    PrachDeviceInternalStaticParamPerOcca h_devStatic{};
    h_devStatic.prach_params           = prm;
    h_devStatic.prach_workspace_buffer = h_staticOcca.prach_workspace_buffer.addr();
    h_devStatic.d_y_u_ref              = h_staticOcca.d_y_u_ref.addr();
    h_devStatic.enableUlRxBf           = h_staticOcca.enableUlRxBf;

    // Device arrays for static and dynamic params (size 1)
    PrachDeviceInternalStaticParamPerOcca* d_static = nullptr;
    PrachInternalDynParamPerOcca*          d_dyn    = nullptr;
    PrachInternalDynParamPerOcca           h_dyn{};

    // Prepare input RX
    std::vector<__half2> host_rx;
    // Set mShift to the first bin in prmbIdx=0 PDP zone
    int mShift = computePdpTargetBinForPrmb0(prm);
    prepareInputRx(prm, prm.kBar, onesSignal, host_y_ref, mShift, /*amplitude=*/8.0f, host_rx);
    __half2* d_rx = nullptr;
    ASSERT_EQ(cudaSuccess, cudaMalloc(reinterpret_cast<void**>(&d_rx), host_rx.size() * sizeof(__half2)));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(d_rx, host_rx.data(), host_rx.size() * sizeof(__half2), cudaMemcpyHostToDevice));

    h_dyn.dataRx         = d_rx;
    h_dyn.occaPrmStatIdx = 0;
    h_dyn.occaPrmDynIdx  = 0;
    h_dyn.thr0           = onesSignal ? 0.05f : 5.0f; // permissive threshold for detection; strict for no-signal
    h_dyn.nUplinkStreams = cfg.nUplinkStreams;

    ASSERT_EQ(cudaSuccess, cudaMalloc(reinterpret_cast<void**>(&d_static), sizeof(PrachDeviceInternalStaticParamPerOcca)));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(d_static, &h_devStatic, sizeof(PrachDeviceInternalStaticParamPerOcca), cudaMemcpyHostToDevice));
    ASSERT_EQ(cudaSuccess, cudaMalloc(reinterpret_cast<void**>(&d_dyn), sizeof(PrachInternalDynParamPerOcca)));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(d_dyn, &h_dyn, sizeof(PrachInternalDynParamPerOcca), cudaMemcpyHostToDevice));

    // Host copies of dyn/static arrays as expected by API
    PrachInternalDynParamPerOcca    h_dyn_arr[1]    = {h_dyn};
    PrachInternalStaticParamPerOcca h_static_arr[1] = {h_staticOcca};

    // Output/device buffers
    uint32_t* d_numDetected = nullptr;
    uint32_t* d_prmbIndex   = nullptr;
    float*    d_prmbDelay   = nullptr;
    float*    d_prmbPower   = nullptr;
    float*    d_antRssi     = nullptr;
    float*    d_rssi        = nullptr;
    float*    d_interf      = nullptr;

    cudaAllocAndZero(&d_numDetected, 1);
    // Allocate generous size for preamble outputs to avoid dependency on macro value at test side
    cudaAllocAndZero(&d_prmbIndex, 256);
    cudaAllocAndZero(&d_prmbDelay, 256);
    cudaAllocAndZero(&d_prmbPower, 256);
    // Per cuphy_api.h antRssi is dim [MAX_N_ANTENNAS_SUPPORTED, nOccaProc]
    const uint16_t nOccaProc = 1;
    cudaAllocAndZero(&d_antRssi, nOccaProc * MAX_N_ANTENNAS_SUPPORTED);
    cudaAllocAndZero(&d_rssi, nOccaProc);
    cudaAllocAndZero(&d_interf, nOccaProc);

    // Launch
    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    const uint16_t     maxAntenna      = prm.N_ant;
    const int          L_ORAN          = (prm.L_RA == 139 ? 144 : 864);
    const int          zoneSizeForExt  = static_cast<int>((prm.N_CS * prm.Nfft + prm.L_RA - 1) / prm.L_RA);
    const int          max_zoneSizeExt = static_cast<int>(nextPowerOfTwo(std::max(1, zoneSizeForExt)));
    const unsigned int cudaArch        = getCudaArch();


    cuphyStatus_t status = cuphyPrachReceiver(d_dyn,
                                              d_static,
                                              h_dyn_arr,
                                              h_static_arr,
                                              d_numDetected,
                                              d_prmbIndex,
                                              d_prmbDelay,
                                              d_prmbPower,
                                              d_antRssi,
                                              d_rssi,
                                              d_interf,
                                              nOccaProc,
                                              maxAntenna,
                                              max_zoneSizeExt,
                                              cudaArch,
                                              stream);
    ASSERT_EQ(CUPHY_STATUS_SUCCESS, status);

    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));

    // Fetch outputs
    ASSERT_EQ(cudaSuccess, cudaMemcpy(&outNumDetected, d_numDetected, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(&outRssiDb, d_rssi, sizeof(float), cudaMemcpyDeviceToHost));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(&outInterfDb, d_interf, sizeof(float), cudaMemcpyDeviceToHost));

    // Cleanup
    cudaFree(d_rx);
    cudaFree(d_static);
    cudaFree(d_dyn);
    cudaFree(d_numDetected);
    cudaFree(d_prmbIndex);
    cudaFree(d_prmbDelay);
    cudaFree(d_prmbPower);
    cudaFree(d_antRssi);
    cudaFree(d_rssi);
    cudaFree(d_interf);
    cudaStreamDestroy(stream);
}

static void runSingleOccasionTestWithCustomRx(const PrachTestConfig&      cfg,
                                              const std::vector<__half2>& host_rx,
                                              uint32_t&                   outNumDetected,
                                              float&                      outRssiDb,
                                              float&                      outInterfDb,
                                              float                       thr0 = 0.05f)
{
    // Ensure no stale CUDA error from prior tests affects this run.
    (void)cudaGetLastError();

    PrachInternalStaticParamPerOcca h_staticOcca{};
    fillPrachParams(cfg, h_staticOcca.prach_params);
    h_staticOcca.enableUlRxBf = cfg.enableUlRxBf ? 1 : 0;

    const PrachParams& prm = h_staticOcca.prach_params;
    const int          L_ORAN = (prm.L_RA == 139 ? 144 : 864);
    const size_t       expected = static_cast<size_t>(prm.N_ant) * prm.N_rep * L_ORAN;
    ASSERT_EQ(host_rx.size(), expected);

    // Reference (all ones) on device
    std::vector<__half2> host_y_ref(static_cast<size_t>(prm.L_RA) * prm.uCount);
    makeOnesHalf2(host_y_ref);

    h_staticOcca.prach_workspace_buffer = zeroedDeviceBuffer<float>(prachWorkspaceFloats(prm));
    h_staticOcca.d_y_u_ref              = zeroedDeviceBuffer<__half2>(prm.L_RA * prm.uCount);
    if(!host_y_ref.empty())
    {
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy(h_staticOcca.d_y_u_ref.addr(), host_y_ref.data(), host_y_ref.size() * sizeof(__half2), cudaMemcpyHostToDevice));
    }

    PrachDeviceInternalStaticParamPerOcca h_devStatic{};
    h_devStatic.prach_params           = prm;
    h_devStatic.prach_workspace_buffer = h_staticOcca.prach_workspace_buffer.addr();
    h_devStatic.d_y_u_ref              = h_staticOcca.d_y_u_ref.addr();
    h_devStatic.enableUlRxBf           = h_staticOcca.enableUlRxBf;

    PrachDeviceInternalStaticParamPerOcca* d_static = nullptr;
    PrachInternalDynParamPerOcca*          d_dyn    = nullptr;
    PrachInternalDynParamPerOcca           h_dyn{};

    __half2* d_rx = nullptr;
    ASSERT_EQ(cudaSuccess, cudaMalloc(reinterpret_cast<void**>(&d_rx), host_rx.size() * sizeof(__half2)));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(d_rx, host_rx.data(), host_rx.size() * sizeof(__half2), cudaMemcpyHostToDevice));

    h_dyn.dataRx         = d_rx;
    h_dyn.occaPrmStatIdx = 0;
    h_dyn.occaPrmDynIdx  = 0;
    h_dyn.thr0           = thr0;
    h_dyn.nUplinkStreams = cfg.nUplinkStreams;

    ASSERT_EQ(cudaSuccess, cudaMalloc(reinterpret_cast<void**>(&d_static), sizeof(PrachDeviceInternalStaticParamPerOcca)));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(d_static, &h_devStatic, sizeof(PrachDeviceInternalStaticParamPerOcca), cudaMemcpyHostToDevice));
    ASSERT_EQ(cudaSuccess, cudaMalloc(reinterpret_cast<void**>(&d_dyn), sizeof(PrachInternalDynParamPerOcca)));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(d_dyn, &h_dyn, sizeof(PrachInternalDynParamPerOcca), cudaMemcpyHostToDevice));

    PrachInternalDynParamPerOcca    h_dyn_arr[1]    = {h_dyn};
    PrachInternalStaticParamPerOcca h_static_arr[1] = {h_staticOcca};

    uint32_t* d_numDetected = nullptr;
    uint32_t* d_prmbIndex   = nullptr;
    float*    d_prmbDelay   = nullptr;
    float*    d_prmbPower   = nullptr;
    float*    d_antRssi     = nullptr;
    float*    d_rssi        = nullptr;
    float*    d_interf      = nullptr;
    cudaAllocAndZero(&d_numDetected, 1);
    cudaAllocAndZero(&d_prmbIndex, 256);
    cudaAllocAndZero(&d_prmbDelay, 256);
    cudaAllocAndZero(&d_prmbPower, 256);
    // Per cuphy_api.h antRssi is dim [MAX_N_ANTENNAS_SUPPORTED, nOccaProc]
    const uint16_t nOccaProc = 1;
    cudaAllocAndZero(&d_antRssi, nOccaProc * MAX_N_ANTENNAS_SUPPORTED);
    cudaAllocAndZero(&d_rssi, nOccaProc);
    cudaAllocAndZero(&d_interf, nOccaProc);

    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    const uint16_t     maxAntenna      = prm.N_ant;
    const int          zoneSizeForExt  = static_cast<int>((prm.N_CS * prm.Nfft + prm.L_RA - 1) / prm.L_RA);
    const int          max_zoneSizeExt = static_cast<int>(nextPowerOfTwo(std::max(1, zoneSizeForExt)));
    const unsigned int cudaArch        = getCudaArch();


    const cuphyStatus_t status = cuphyPrachReceiver(d_dyn,
                                                    d_static,
                                                    h_dyn_arr,
                                                    h_static_arr,
                                                    d_numDetected,
                                                    d_prmbIndex,
                                                    d_prmbDelay,
                                                    d_prmbPower,
                                                    d_antRssi,
                                                    d_rssi,
                                                    d_interf,
                                                    nOccaProc,
                                                    maxAntenna,
                                                    max_zoneSizeExt,
                                                    cudaArch,
                                                    stream);
    ASSERT_EQ(CUPHY_STATUS_SUCCESS, status);
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));

    ASSERT_EQ(cudaSuccess, cudaMemcpy(&outNumDetected, d_numDetected, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(&outRssiDb, d_rssi, sizeof(float), cudaMemcpyDeviceToHost));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(&outInterfDb, d_interf, sizeof(float), cudaMemcpyDeviceToHost));

    cudaFree(d_rx);
    cudaFree(d_static);
    cudaFree(d_dyn);
    cudaFree(d_numDetected);
    cudaFree(d_prmbIndex);
    cudaFree(d_prmbDelay);
    cudaFree(d_prmbPower);
    cudaFree(d_antRssi);
    cudaFree(d_rssi);
    cudaFree(d_interf);
    cudaStreamDestroy(stream);
}

static cuphyStatus_t runSingleOccasionStatusArch(const PrachTestConfig& cfg,
                                                 bool                   onesSignal,
                                                 unsigned int           cudaArch)
{
    // Ensure no stale CUDA error from prior tests affects this run.
    (void)cudaGetLastError();

    PrachInternalStaticParamPerOcca h_staticOcca{};
    fillPrachParams(cfg, h_staticOcca.prach_params);
    h_staticOcca.enableUlRxBf = cfg.enableUlRxBf ? 1 : 0;

    const PrachParams&   prm = h_staticOcca.prach_params;
    std::vector<__half2> host_y_ref(static_cast<size_t>(prm.L_RA) * prm.uCount);
    makeOnesHalf2(host_y_ref);

    h_staticOcca.prach_workspace_buffer = zeroedDeviceBuffer<float>(prachWorkspaceFloats(prm));
    h_staticOcca.d_y_u_ref              = zeroedDeviceBuffer<__half2>(prm.L_RA * prm.uCount);
    if(!host_y_ref.empty())
    {
        cudaMemcpy(h_staticOcca.d_y_u_ref.addr(), host_y_ref.data(), host_y_ref.size() * sizeof(__half2), cudaMemcpyHostToDevice);
    }

    PrachDeviceInternalStaticParamPerOcca h_devStatic{};
    h_devStatic.prach_params           = prm;
    h_devStatic.prach_workspace_buffer = h_staticOcca.prach_workspace_buffer.addr();
    h_devStatic.d_y_u_ref              = h_staticOcca.d_y_u_ref.addr();
    h_devStatic.enableUlRxBf           = h_staticOcca.enableUlRxBf;

    PrachDeviceInternalStaticParamPerOcca* d_static = nullptr;
    PrachInternalDynParamPerOcca*          d_dyn    = nullptr;
    PrachInternalDynParamPerOcca           h_dyn{};

    std::vector<__half2> host_rx;
    int                  mShift = computePdpTargetBinForPrmb0(prm);
    prepareInputRx(prm, prm.kBar, onesSignal, host_y_ref, mShift, /*amplitude=*/8.0f, host_rx);
    __half2* d_rx = nullptr;
    cudaMalloc(reinterpret_cast<void**>(&d_rx), host_rx.size() * sizeof(__half2));
    cudaMemcpy(d_rx, host_rx.data(), host_rx.size() * sizeof(__half2), cudaMemcpyHostToDevice);

    h_dyn.dataRx         = d_rx;
    h_dyn.occaPrmStatIdx = 0;
    h_dyn.occaPrmDynIdx  = 0;
    h_dyn.thr0           = onesSignal ? 0.05f : 5.0f;
    h_dyn.nUplinkStreams = cfg.nUplinkStreams;

    cudaMalloc(reinterpret_cast<void**>(&d_static), sizeof(PrachDeviceInternalStaticParamPerOcca));
    cudaMemcpy(d_static, &h_devStatic, sizeof(PrachDeviceInternalStaticParamPerOcca), cudaMemcpyHostToDevice);
    cudaMalloc(reinterpret_cast<void**>(&d_dyn), sizeof(PrachInternalDynParamPerOcca));
    cudaMemcpy(d_dyn, &h_dyn, sizeof(PrachInternalDynParamPerOcca), cudaMemcpyHostToDevice);

    PrachInternalDynParamPerOcca    h_dyn_arr[1]    = {h_dyn};
    PrachInternalStaticParamPerOcca h_static_arr[1] = {h_staticOcca};

    uint32_t* d_numDetected = nullptr;
    uint32_t* d_prmbIndex   = nullptr;
    float*    d_prmbDelay   = nullptr;
    float*    d_prmbPower   = nullptr;
    float*    d_antRssi     = nullptr;
    float*    d_rssi        = nullptr;
    float*    d_interf      = nullptr;
    cudaAllocAndZero(&d_numDetected, 1);
    cudaAllocAndZero(&d_prmbIndex, 256);
    cudaAllocAndZero(&d_prmbDelay, 256);
    cudaAllocAndZero(&d_prmbPower, 256);
    // Per cuphy_api.h antRssi is dim [MAX_N_ANTENNAS_SUPPORTED, nOccaProc]; memcpyRssi indexes it as
    // ant_rssi_addr + occaPrmDynIdx*MAX_N_ANTENNAS_SUPPORTED + antIndex, so BOTH dimensions are
    // needed -- sizing by N_ant (or by antennas alone) lets the kernel write past the end.
    const uint16_t nOccaProc = 1;
    cudaAllocAndZero(&d_antRssi, nOccaProc * MAX_N_ANTENNAS_SUPPORTED);
    cudaAllocAndZero(&d_rssi, nOccaProc);
    cudaAllocAndZero(&d_interf, nOccaProc);

    cudaStream_t stream;
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);

    const uint16_t     maxAntenna      = prm.N_ant;
    const int          L_ORAN          = (prm.L_RA == 139 ? 144 : 864);
    const int          zoneSizeForExt  = static_cast<int>((prm.N_CS * prm.Nfft + prm.L_RA - 1) / prm.L_RA);
    const int          max_zoneSizeExt = static_cast<int>(nextPowerOfTwo(std::max(1, zoneSizeForExt)));


    cuphyStatus_t status = cuphyPrachReceiver(d_dyn,
                                              d_static,
                                              h_dyn_arr,
                                              h_static_arr,
                                              d_numDetected,
                                              d_prmbIndex,
                                              d_prmbDelay,
                                              d_prmbPower,
                                              d_antRssi,
                                              d_rssi,
                                              d_interf,
                                              nOccaProc,
                                              maxAntenna,
                                              max_zoneSizeExt,
                                              cudaArch,
                                              stream);

    cudaStreamDestroy(stream);
    cudaFree(d_rx);
    cudaFree(d_static);
    cudaFree(d_dyn);
    cudaFree(d_numDetected);
    cudaFree(d_prmbIndex);
    cudaFree(d_prmbDelay);
    cudaFree(d_prmbPower);
    cudaFree(d_antRssi);
    cudaFree(d_rssi);
    cudaFree(d_interf);
    return status;
}

static cuphyStatus_t runSingleOccasionStatus(const PrachTestConfig& cfg,
                                             bool                   onesSignal)
{
    return runSingleOccasionStatusArch(cfg, onesSignal, getCudaArch());
}

struct GraphContextTwoOcc
{
    PrachInternalStaticParamPerOcca                                           h_static[2];
    PrachInternalDynParamPerOcca                                              h_dyn_host[2];
    cuphy::buffer<PrachDeviceInternalStaticParamPerOcca, cuphy::device_alloc> d_static;
    cuphy::buffer<PrachInternalDynParamPerOcca, cuphy::device_alloc>          d_dyn;
    __half2*                                                                  d_rx0{nullptr};
    __half2*                                                                  d_rx1{nullptr};
    uint16_t                                                                  nTotCellOcca{2};
    uint16_t                                                                  nMaxOccasions{2};
    uint16_t                                                                  maxAntenna{1};
    int                                                                       max_zoneSizeExt{256};
    unsigned int                                                              cudaArch{0};
};

static GraphContextTwoOcc createGraphContextForTwoOccasions(const PrachTestConfig& cfg0, const PrachTestConfig& cfg1)
{
    GraphContextTwoOcc ctx{};
    fillPrachParams(cfg0, ctx.h_static[0].prach_params);
    fillPrachParams(cfg1, ctx.h_static[1].prach_params);
    ctx.h_static[0].enableUlRxBf = cfg0.enableUlRxBf ? 1 : 0;
    ctx.h_static[1].enableUlRxBf = cfg1.enableUlRxBf ? 1 : 0;

    PrachDeviceInternalStaticParamPerOcca h_devStatic[2]{};
    for(int i = 0; i < 2; i++)
    {
        const PrachParams& prm                 = ctx.h_static[i].prach_params;
        ctx.h_static[i].prach_workspace_buffer = zeroedDeviceBuffer<float>(prachWorkspaceFloats(prm));
        ctx.h_static[i].d_y_u_ref              = zeroedDeviceBuffer<__half2>(prm.L_RA * prm.uCount);
        std::vector<__half2> host_y_ref(static_cast<size_t>(prm.L_RA) * prm.uCount, __floats2half2_rn(1.0f, 0.0f));
        if(!host_y_ref.empty())
        {
            cudaMemcpy(ctx.h_static[i].d_y_u_ref.addr(), host_y_ref.data(), host_y_ref.size() * sizeof(__half2), cudaMemcpyHostToDevice);
        }

        h_devStatic[i].prach_params           = prm;
        h_devStatic[i].prach_workspace_buffer = ctx.h_static[i].prach_workspace_buffer.addr();
        h_devStatic[i].d_y_u_ref              = ctx.h_static[i].d_y_u_ref.addr();
        h_devStatic[i].enableUlRxBf           = ctx.h_static[i].enableUlRxBf;

        ctx.maxAntenna            = std::max<uint16_t>(ctx.maxAntenna, prm.N_ant);
        int zoneSize              = (int)((prm.N_CS * prm.Nfft + prm.L_RA - 1) / prm.L_RA);
        ctx.max_zoneSizeExt       = std::max(ctx.max_zoneSizeExt, (int)nextPowerOfTwo(std::max(1, zoneSize)));
    }

    ctx.d_static = cuphy::buffer<PrachDeviceInternalStaticParamPerOcca, cuphy::device_alloc>(2);
    cudaMemcpy(ctx.d_static.addr(), h_devStatic, sizeof(h_devStatic), cudaMemcpyHostToDevice);

    // Build dyn params and zero RX
    PrachInternalDynParamPerOcca h_dyn[2]{};
    for(int i = 0; i < 2; i++)
    {
        const PrachParams&   prm    = ctx.h_static[i].prach_params;
        const int            L_ORAN = (prm.L_RA == 139 ? 144 : 864);
        std::vector<__half2> host_rx(L_ORAN * prm.N_rep * prm.N_ant, __floats2half2_rn(0.f, 0.f));
        __half2*             d_rx = nullptr;
        cudaMalloc((void**)&d_rx, host_rx.size() * sizeof(__half2));
        cudaMemcpy(d_rx, host_rx.data(), host_rx.size() * sizeof(__half2), cudaMemcpyHostToDevice);
        if(i == 0)
            ctx.d_rx0 = d_rx;
        else
            ctx.d_rx1 = d_rx;
        h_dyn[i]          = {d_rx, (uint16_t)i, (uint16_t)i, 0.0f, 1};
        ctx.h_dyn_host[i] = h_dyn[i];
    }
    ctx.d_dyn = cuphy::buffer<PrachInternalDynParamPerOcca, cuphy::device_alloc>(2);
    cudaMemcpy(ctx.d_dyn.addr(), h_dyn, sizeof(h_dyn), cudaMemcpyHostToDevice);

    ctx.cudaArch = getCudaArch();
    return ctx;
}

struct GraphOutputs
{
    uint32_t* num{nullptr};
    uint32_t* idx{nullptr};
    float*    dly{nullptr};
    float*    pwr{nullptr};
    float*    ant{nullptr};
    float*    rssi{nullptr};
    float*    interf{nullptr};
};

static void allocGraphOutputs(GraphOutputs& out, uint32_t maxAnt, uint32_t prmbCap = 128, uint32_t occaCap = 2)
{
    cudaAllocAndZero(&out.num, occaCap);
    cudaAllocAndZero(&out.idx, prmbCap);
    cudaAllocAndZero(&out.dly, prmbCap);
    cudaAllocAndZero(&out.pwr, prmbCap);
    // antRssi is dim [MAX_N_ANTENNAS_SUPPORTED, nOccaProc] (cuphy_api.h); memcpyRssi indexes it as
    // occaPrmDynIdx*MAX_N_ANTENNAS_SUPPORTED + antIndex, so maxAnt alone under-allocates.
    (void)maxAnt;
    cudaAllocAndZero(&out.ant, occaCap * MAX_N_ANTENNAS_SUPPORTED);
    cudaAllocAndZero(&out.rssi, occaCap);
    cudaAllocAndZero(&out.interf, occaCap);
}

static void freeGraphOutputs(GraphOutputs& out)
{
    cudaFree(out.num);
    cudaFree(out.idx);
    cudaFree(out.dly);
    cudaFree(out.pwr);
    cudaFree(out.ant);
    cudaFree(out.rssi);
    cudaFree(out.interf);
    out = {};
}

struct PrevPtrs
{
    uint32_t* num{nullptr};
    uint32_t* idx{nullptr};
    float*    dly{nullptr};
    float*    pwr{nullptr};
    float*    ant{nullptr};
    float*    rssi{nullptr};
    float*    interf{nullptr};
    uint16_t  nPrevOccaProc{0};
};

static std::vector<cudaGraphNode_t> getNodeDependencies(cudaGraphNode_t node)
{
    size_t depsCount = 0;
    EXPECT_EQ(cudaSuccess, cudaGraphNodeGetDependencies(node, nullptr, nullptr, &depsCount));

    std::vector<cudaGraphNode_t> deps(depsCount);
    EXPECT_EQ(cudaSuccess, cudaGraphNodeGetDependencies(node, deps.data(), nullptr, &depsCount));
    deps.resize(depsCount);
    return deps;
}

static bool nodeDependsOn(cudaGraphNode_t node, cudaGraphNode_t dependency)
{
    const std::vector<cudaGraphNode_t> deps = getNodeDependencies(node);
    return std::find(deps.begin(), deps.end(), dependency) != deps.end();
}

static void updateAndLaunchGraph(cudaGraphExec_t               graphExec,
                                 std::vector<cudaGraphNode_t>& nodes,
                                 GraphContextTwoOcc&           ctx,
                                 GraphOutputs&                 outs,
                                 PrevPtrs&                     prev,
                                 uint16_t                      nMaxOccasions,
                                 uint16_t                      nOcca,
                                 uint16_t                      maxAntenna,
                                 int                           max_zoneSizeExt,
                                 std::vector<char>&            activeOcc,
                                 std::vector<char>&            prevActive)
{
    ASSERT_EQ(cuphyPrachUpdateGraph(graphExec, nodes, ctx.d_dyn.addr(), ctx.d_static.addr(), ctx.h_dyn_host, ctx.h_static, outs.num, outs.idx, outs.dly, outs.pwr, outs.ant, outs.rssi, outs.interf, prev.num, prev.idx, prev.dly, prev.pwr, prev.ant, prev.rssi, prev.interf, nMaxOccasions, prev.nPrevOccaProc, nOcca, maxAntenna, max_zoneSizeExt, activeOcc, prevActive, getCudaArch()), CUPHY_STATUS_SUCCESS);
    ASSERT_EQ(cuphyPrachLaunchGraph(graphExec, 0), CUPHY_STATUS_SUCCESS);
}

struct GraphContextSingleOcc
{
    PrachInternalStaticParamPerOcca                                           h_static;
    PrachInternalDynParamPerOcca                                              h_dyn_host;
    cuphy::buffer<PrachDeviceInternalStaticParamPerOcca, cuphy::device_alloc> d_static;
    cuphy::buffer<PrachInternalDynParamPerOcca, cuphy::device_alloc>          d_dyn;
    __half2*                                                                  d_rx{nullptr};
    uint16_t                                                                  nTotCellOcca{1};
    uint16_t                                                                  nMaxOccasions{1};
    uint16_t                                                                  maxAntenna{1};
    int                                                                       max_zoneSizeExt{256};
    unsigned int                                                              cudaArch{0};
};

static GraphContextSingleOcc createGraphContextSingleOcc(const PrachTestConfig& cfg)
{
    GraphContextSingleOcc ctx{};
    fillPrachParams(cfg, ctx.h_static.prach_params);
    ctx.h_static.enableUlRxBf           = cfg.enableUlRxBf ? 1 : 0;
    const PrachParams& prm              = ctx.h_static.prach_params;
    ctx.h_static.prach_workspace_buffer = zeroedDeviceBuffer<float>(prachWorkspaceFloats(prm));
    ctx.h_static.d_y_u_ref              = zeroedDeviceBuffer<__half2>(prm.L_RA * prm.uCount);
    std::vector<__half2> host_y_ref(static_cast<size_t>(prm.L_RA) * prm.uCount, __floats2half2_rn(1.0f, 0.0f));
    if(!host_y_ref.empty())
    {
        cudaMemcpy(ctx.h_static.d_y_u_ref.addr(), host_y_ref.data(), host_y_ref.size() * sizeof(__half2), cudaMemcpyHostToDevice);
    }

    PrachDeviceInternalStaticParamPerOcca h_dev{};
    h_dev.prach_params           = prm;
    h_dev.prach_workspace_buffer = ctx.h_static.prach_workspace_buffer.addr();
    h_dev.d_y_u_ref              = ctx.h_static.d_y_u_ref.addr();
    h_dev.enableUlRxBf           = ctx.h_static.enableUlRxBf;
    ctx.d_static                 = cuphy::buffer<PrachDeviceInternalStaticParamPerOcca, cuphy::device_alloc>(1);
    cudaMemcpy(ctx.d_static.addr(), &h_dev, sizeof(h_dev), cudaMemcpyHostToDevice);

    // dyn and RX
    const int            L_ORAN = (prm.L_RA == 139 ? 144 : 864);
    std::vector<__half2> host_rx(L_ORAN * prm.N_rep * prm.N_ant, __floats2half2_rn(0.f, 0.f));
    cudaMalloc((void**)&ctx.d_rx, host_rx.size() * sizeof(__half2));
    cudaMemcpy(ctx.d_rx, host_rx.data(), host_rx.size() * sizeof(__half2), cudaMemcpyHostToDevice);
    ctx.h_dyn_host = {ctx.d_rx, 0, 0, 0.0f, 1};
    ctx.d_dyn      = cuphy::buffer<PrachInternalDynParamPerOcca, cuphy::device_alloc>(1);
    cudaMemcpy(ctx.d_dyn.addr(), &ctx.h_dyn_host, sizeof(ctx.h_dyn_host), cudaMemcpyHostToDevice);

    ctx.maxAntenna            = prm.N_ant;
    int zoneSize              = (int)((prm.N_CS * prm.Nfft + prm.L_RA - 1) / prm.L_RA);
    ctx.max_zoneSizeExt       = (int)nextPowerOfTwo(std::max(1, zoneSize));
    ctx.cudaArch              = getCudaArch();
    return ctx;
}

static cuphyStatus_t runTwoOccasionsStatus(const PrachTestConfig& cfg0,
                                           const PrachTestConfig& cfg1,
                                           bool                   ones0,
                                           bool                   ones1)
{
    // Host static arrays
    PrachInternalStaticParamPerOcca h_static[2]{};
    fillPrachParams(cfg0, h_static[0].prach_params);
    fillPrachParams(cfg1, h_static[1].prach_params);
    h_static[0].enableUlRxBf = cfg0.enableUlRxBf ? 1 : 0;
    h_static[1].enableUlRxBf = cfg1.enableUlRxBf ? 1 : 0;

    // Device static array
    PrachDeviceInternalStaticParamPerOcca h_devStatic[2]{};
    for(int i = 0; i < 2; i++)
    {
        const PrachParams& prm             = h_static[i].prach_params;
        h_static[i].prach_workspace_buffer = zeroedDeviceBuffer<float>(prachWorkspaceFloats(prm));
        h_static[i].d_y_u_ref              = zeroedDeviceBuffer<__half2>(prm.L_RA * prm.uCount);
        std::vector<__half2> host_y_ref(static_cast<size_t>(prm.L_RA) * prm.uCount, __floats2half2_rn(1.0f, 0.0f));
        if(!host_y_ref.empty())
        {
            cudaMemcpy(h_static[i].d_y_u_ref.addr(), host_y_ref.data(), host_y_ref.size() * sizeof(__half2), cudaMemcpyHostToDevice);
        }
        h_devStatic[i].prach_params           = prm;
        h_devStatic[i].prach_workspace_buffer = h_static[i].prach_workspace_buffer.addr();
        h_devStatic[i].d_y_u_ref              = h_static[i].d_y_u_ref.addr();
        h_devStatic[i].enableUlRxBf           = h_static[i].enableUlRxBf;
    }
    cuphy::buffer<PrachDeviceInternalStaticParamPerOcca, cuphy::device_alloc> d_static(2);
    cudaMemcpy(d_static.addr(), h_devStatic, sizeof(h_devStatic), cudaMemcpyHostToDevice);

    // Dyn arrays
    PrachInternalDynParamPerOcca h_dyn[2]{};
    __half2*                     d_rx[2]{};
    for(int i = 0; i < 2; i++)
    {
        const PrachParams&   prm    = h_static[i].prach_params;
        const int            L_ORAN = (prm.L_RA == 139 ? 144 : 864);
        std::vector<__half2> host_rx(L_ORAN * prm.N_rep * prm.N_ant, __floats2half2_rn(0.f, 0.f));
        // Optionally synthesize signal for detect path
        if((i == 0 && ones0) || (i == 1 && ones1))
        {
            int                  mShift = computePdpTargetBinForPrmb0(prm);
            std::vector<__half2> host_y_ref(prm.L_RA, __floats2half2_rn(1.0f, 0.0f));
            prepareInputRx(prm, prm.kBar, true, host_y_ref, mShift, /*amp=*/8.0f, host_rx);
        }
        cudaMalloc((void**)&d_rx[i], host_rx.size() * sizeof(__half2));
        cudaMemcpy(d_rx[i], host_rx.data(), host_rx.size() * sizeof(__half2), cudaMemcpyHostToDevice);
        h_dyn[i] = {d_rx[i], (uint16_t)i, (uint16_t)i, ones0 || ones1 ? 0.01f : 5.0f, 1};
    }
    cuphy::buffer<PrachInternalDynParamPerOcca, cuphy::device_alloc> d_dyn(2);
    cudaMemcpy(d_dyn.addr(), h_dyn, sizeof(h_dyn), cudaMemcpyHostToDevice);

    // Outputs
    uint32_t* d_numDetected = nullptr;
    uint32_t* d_prmbIndex   = nullptr;
    float*    d_prmbDelay   = nullptr;
    float*    d_prmbPower   = nullptr;
    float*    d_antRssi     = nullptr;
    float*    d_rssi        = nullptr;
    float*    d_interf      = nullptr;
    cudaAllocAndZero(&d_numDetected, 2);
    cudaAllocAndZero(&d_prmbIndex, 128);
    cudaAllocAndZero(&d_prmbDelay, 128);
    cudaAllocAndZero(&d_prmbPower, 128);
    // antRssi is dim [MAX_N_ANTENNAS_SUPPORTED, nOccaProc]; see cuphy_api.h and memcpyRssi.
    const uint16_t nOccaProc = 2;
    cudaAllocAndZero(&d_antRssi, nOccaProc * MAX_N_ANTENNAS_SUPPORTED);
    cudaAllocAndZero(&d_rssi, nOccaProc);
    cudaAllocAndZero(&d_interf, nOccaProc);

    // Max parameters
    uint16_t           maxAntenna      = std::max<uint16_t>(h_static[0].prach_params.N_ant, h_static[1].prach_params.N_ant);
    const int          max_zoneSizeExt = std::max((int)nextPowerOfTwo(std::max(1, (int)((h_static[0].prach_params.N_CS * h_static[0].prach_params.Nfft + h_static[0].prach_params.L_RA - 1) / h_static[0].prach_params.L_RA))),
                                         (int)nextPowerOfTwo(std::max(1, (int)((h_static[1].prach_params.N_CS * h_static[1].prach_params.Nfft + h_static[1].prach_params.L_RA - 1) / h_static[1].prach_params.L_RA))));


    cudaStream_t stream;
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    PrachInternalDynParamPerOcca h_dyn_arr[2] = {h_dyn[0], h_dyn[1]};
    cuphyStatus_t                status       = cuphyPrachReceiver(d_dyn.addr(), d_static.addr(), h_dyn_arr, h_static, d_numDetected, d_prmbIndex, d_prmbDelay, d_prmbPower, d_antRssi, d_rssi, d_interf,
                                              /*nOccaProc=*/2,
                                              maxAntenna,
                                              max_zoneSizeExt,
                                              getCudaArch(),
                                              stream);
    cudaStreamDestroy(stream);
    cudaFree(d_rx[0]);
    cudaFree(d_rx[1]);
    cudaFree(d_numDetected);
    cudaFree(d_prmbIndex);
    cudaFree(d_prmbDelay);
    cudaFree(d_prmbPower);
    cudaFree(d_antRssi);
    cudaFree(d_rssi);
    cudaFree(d_interf);
    return status;
}

} // namespace

//=============================== Tests ======================================
// Classification:
// - NonGraph_*: host non-graph path coverage (cuphyPrachReceiver)
// - Graph_*: graph create/update/launch happy paths
// - GraphNeg_*: graph negative/error handling
// - DISABLED_*: known flaky or pending detection tests

// -------- Non-graph tests --------
TEST(NonGraphSuite, NoSignal_NoDetection_B4)
{
    PrachTestConfig cfg{};
    cfg.L_RA           = 139;
    cfg.Nfft           = 256;
    cfg.N_rep          = 1;
    cfg.N_CS           = 1; // simple zone partition
    cfg.uCount         = 1;
    cfg.N_nc           = 1;
    cfg.N_ant          = 1;
    cfg.mu             = 0;
    cfg.delta_f_RA     = 15000; // 15 kHz
    cfg.kBar           = 2;
    cfg.enableUlRxBf   = false;
    cfg.nUplinkStreams = 1;

    uint32_t numDetected = 12345;
    float    rssiDb      = 0.0f;
    float    interfDb    = 0.0f;
    runSingleOccasionTest(cfg, /*onesSignal=*/false, numDetected, rssiDb, interfDb);

    EXPECT_EQ(numDetected, 0u);
    // With no signal, RSSI and interference should be set to -100 dB
    EXPECT_LE(rssiDb, -99.0f);
    EXPECT_LE(interfDb, -99.0f);
}

TEST(NonGraphSuite, UlRxBf_NoSignal_RssiMinus100)
{
    PrachTestConfig cfg{};
    cfg.L_RA           = 139;
    cfg.Nfft           = 256;
    cfg.N_rep          = 1;
    cfg.N_CS           = 1;
    cfg.uCount         = 1;
    cfg.N_nc           = 1;
    cfg.N_ant          = 2;
    cfg.mu             = 0;
    cfg.delta_f_RA     = 15000;
    cfg.kBar           = 2;
    cfg.enableUlRxBf   = true;
    cfg.nUplinkStreams = 1;

    uint32_t numDetected = 12345;
    float    rssiDb      = 0.0f;
    float    interfDb    = 0.0f;
    runSingleOccasionTest(cfg, /*onesSignal=*/false, numDetected, rssiDb, interfDb);

    EXPECT_EQ(numDetected, 0u);
    EXPECT_LE(rssiDb, -99.0f);
    EXPECT_LE(interfDb, -99.0f);
}

TEST(NonGraphSuite, UnsupportedFftSize_ReturnsError)
{
    PrachTestConfig cfg{};
    cfg.L_RA           = 139;
    cfg.Nfft           = 512; // unsupported by cuFFTDx path (256/1024 only)
    cfg.N_rep          = 1;
    cfg.N_CS           = 1;
    cfg.uCount         = 1;
    cfg.N_nc           = 1;
    cfg.N_ant          = 1;
    cfg.mu             = 0;
    cfg.delta_f_RA     = 15000;
    cfg.kBar           = 2;
    cfg.enableUlRxBf   = false;
    cfg.nUplinkStreams = 1;

    cuphyStatus_t status = runSingleOccasionStatus(cfg, /*onesSignal=*/false);
    EXPECT_NE(status, CUPHY_STATUS_SUCCESS);
}

TEST(NonGraphSuite, Rssi_NonZero_MultiAntenna)
{
    PrachTestConfig cfg{};
    cfg.L_RA           = 139;
    cfg.Nfft           = 256;
    cfg.N_rep          = 2; // average over repetitions
    cfg.N_CS           = 1;
    cfg.uCount         = 1;
    cfg.N_nc           = 1;
    cfg.N_ant          = 2; // multi-antenna
    cfg.mu             = 0;
    cfg.delta_f_RA     = 15000;
    cfg.kBar           = 2;
    cfg.enableUlRxBf   = false;
    cfg.nUplinkStreams = 1;

    uint32_t numDetected = 0;
    float    rssiDb      = -100.0f;
    float    interfDb    = -100.0f;
    runSingleOccasionTest(cfg, /*onesSignal=*/true, numDetected, rssiDb, interfDb);

    // We only assert RSSI becomes > -100 (non-zero RX), detection may still be 0 with synthetic
    EXPECT_GT(rssiDb, -100.0f);
}

// N_nc > 1 is rejected, not merely unexercised. The fused kernel's inner loops handle it, but the
// launch geometry does not: grid.x is ceil(max_ant_u/FPB) with no N_nc factor, while covering every
// (antenna, root) pair needs grid.x*FPB >= N_ant*uCount*N_nc. Running it anyway leaves most pairs
// with no d_pdp write, which prach_search_pdp then thresholds as if it were real correlation
// output. This test previously asserted SUCCESS for exactly that configuration, pinning the silent
// under-launch in place; supporting N_nc > 1 means scaling grid.x, not relaxing this check.
// The fused front-end writes d_pdp only for preambles covered by the configured roots
// (uCount * NzonePerU); prach_search_pdp reads all CUPHY_PRACH_RX_NUM_PREAMBLE of them and
// memsetRssi no longer exists to leave the tail zeroed, so a short uCount would threshold
// uninitialised device memory into phantom detections.
//
// PrachRx cannot produce such a config (deriveParams derives uCount from the roots it needs), and
// fillPrachParams() rejects it, so this builds PrachParams directly -- the exported entry points
// take caller-supplied internal params and must reject it themselves.
TEST(NonGraphSuite, ShortUCount_LeavesPdpTailUncovered_IsRejected)
{
    (void)cudaGetLastError();

    // Both the accept/reject decision and the CUDA outcome are returned: the accepted case really
    // does launch the front-end, so a kernel fault there must fail the test rather than hide behind
    // an enqueue-time CUPHY_STATUS_SUCCESS.
    struct RunResult
    {
        cuphyStatus_t status;
        cudaError_t   cudaErr;
    };

    auto runWithParams = [](const PrachParams& prm) -> RunResult {
        const size_t L_ORAN = ((prm.L_RA == 139) ? 144u : 864u) * prm.N_rep;

        auto workspace = zeroedDeviceBuffer<float>(prachWorkspaceFloats(prm));
        auto y_u_ref   = zeroedDeviceBuffer<__half2>(prm.L_RA * prm.uCount);
        auto rx        = zeroedDeviceBuffer<__half2>(L_ORAN * prm.N_ant);
        auto numDet    = zeroedDeviceBuffer<uint32_t>(1);
        auto prmbIdx   = zeroedDeviceBuffer<uint32_t>(CUPHY_PRACH_RX_NUM_PREAMBLE);
        auto prmbDly   = zeroedDeviceBuffer<float>(CUPHY_PRACH_RX_NUM_PREAMBLE);
        auto prmbPwr   = zeroedDeviceBuffer<float>(CUPHY_PRACH_RX_NUM_PREAMBLE);
        auto antRssi   = zeroedDeviceBuffer<float>(MAX_N_ANTENNAS_SUPPORTED);
        auto rssi      = zeroedDeviceBuffer<float>(1);
        auto interf    = zeroedDeviceBuffer<float>(1);

        PrachInternalStaticParamPerOcca h_static{};
        h_static.prach_params            = prm;
        h_static.enableUlRxBf            = 0;
        h_static.prach_workspace_buffer  = std::move(workspace);
        h_static.d_y_u_ref               = std::move(y_u_ref);

        PrachDeviceInternalStaticParamPerOcca h_devStatic{};
        h_devStatic.prach_params           = prm;
        h_devStatic.prach_workspace_buffer = h_static.prach_workspace_buffer.addr();
        h_devStatic.d_y_u_ref              = h_static.d_y_u_ref.addr();
        h_devStatic.enableUlRxBf           = 0;

        PrachInternalDynParamPerOcca h_dyn{rx.addr(), 0, 0, 1.0f, 1};
        cuphy::buffer<PrachDeviceInternalStaticParamPerOcca, cuphy::device_alloc> d_static(
            std::vector<PrachDeviceInternalStaticParamPerOcca>(1, h_devStatic));
        cuphy::buffer<PrachInternalDynParamPerOcca, cuphy::device_alloc> d_dyn(
            std::vector<PrachInternalDynParamPerOcca>(1, h_dyn));

        const int zoneSize = (int)((prm.N_CS * prm.Nfft + prm.L_RA - 1) / prm.L_RA);
        const cuphyStatus_t st = cuphyPrachReceiver(
            d_dyn.addr(), d_static.addr(), &h_dyn, &h_static,
            numDet.addr(), prmbIdx.addr(), prmbDly.addr(), prmbPwr.addr(),
            antRssi.addr(), rssi.addr(), interf.addr(),
            /*nOccaProc=*/1, /*maxAntenna=*/(uint16_t)prm.N_ant,
            /*max_zoneSizeExt=*/(int)nextPowerOfTwo(std::max(1, zoneSize)),
            getCudaArch(), 0);

        // cudaStreamSynchronize surfaces an asynchronous kernel fault; cudaGetLastError catches a
        // launch that failed at enqueue time without being reflected in the returned status.
        cudaError_t ce = cudaStreamSynchronize(0);
        const cudaError_t le = cudaGetLastError();
        if(ce == cudaSuccess) ce = le;
        return RunResult{st, ce};
    };

    // L_RA=139, N_CS=108 -> NzonePerU = 1, so uCount=1 covers only preamble 0 of 64.
    PrachParams shortU{};
    shortU.L_RA = 139; shortU.Nfft = 256; shortU.N_rep = 1; shortU.N_CS = 108;
    shortU.uCount = 1; shortU.N_nc = 1; shortU.N_ant = 1; shortU.mu = 0;
    shortU.delta_f_RA = 15000; shortU.kBar = 2;
    const RunResult shortRes = runWithParams(shortU);
    EXPECT_EQ(CUPHY_STATUS_INVALID_ARGUMENT, shortRes.status)
        << "uCount too small to cover all preambles must be rejected";
    EXPECT_EQ(cudaSuccess, shortRes.cudaErr) << cudaGetErrorString(shortRes.cudaErr);

    // The same configuration with enough roots to cover all 64 preambles is accepted, so the
    // rejection is specific to the coverage shortfall.
    PrachParams fullU = shortU;
    fullU.uCount = CUPHY_PRACH_RX_NUM_PREAMBLE;
    const RunResult fullRes = runWithParams(fullU);
    EXPECT_EQ(CUPHY_STATUS_SUCCESS, fullRes.status);
    EXPECT_EQ(cudaSuccess, fullRes.cudaErr) << cudaGetErrorString(fullRes.cudaErr);
}

TEST(NonGraphSuite, PDP_With_TwoNc_IsRejected)
{
    PrachTestConfig cfg{};
    cfg.L_RA           = 139;
    cfg.Nfft           = 256;
    cfg.N_rep          = 2;
    cfg.N_CS           = 1;
    cfg.uCount         = 1;
    cfg.N_nc           = 2;
    cfg.N_ant          = 1;
    cfg.mu             = 0;
    cfg.delta_f_RA     = 15000;
    cfg.kBar           = 2;
    cfg.enableUlRxBf   = false;
    cfg.nUplinkStreams = 1;

    EXPECT_EQ(CUPHY_STATUS_UNSUPPORTED_CONFIG, runSingleOccasionStatus(cfg, /*onesSignal=*/false));

    // The same configuration with N_nc == 1 is accepted, so the rejection is specific to N_nc.
    cfg.N_nc = 1;
    EXPECT_EQ(CUPHY_STATUS_SUCCESS, runSingleOccasionStatus(cfg, /*onesSignal=*/false));
}

TEST(NonGraphSuite, ZoneSizeExt_256_Supported)
{
    PrachTestConfig cfg{};
    cfg.L_RA           = 139;
    cfg.Nfft           = 256;
    cfg.N_rep          = 1;
    cfg.N_CS           = 108; // yields zoneSize ~200, zoneSizeExt -> 256 (<= NUM_THREAD), avoids known kernel mismatch
    cfg.uCount         = UCOUNT_ONE_ZONE_PER_ROOT;   // nZonePerU == 1 here; see requiredUCount()
    cfg.N_nc           = 1;
    cfg.N_ant          = 1;
    cfg.mu             = 0;
    cfg.delta_f_RA     = 15000;
    cfg.kBar           = 2;
    cfg.enableUlRxBf   = false;
    cfg.nUplinkStreams = 1;

    // Ensure kernels run; success indicates PDP kernel accepted large zone size ext
    cuphyStatus_t status = runSingleOccasionStatus(cfg, /*onesSignal=*/false);
    EXPECT_EQ(status, CUPHY_STATUS_SUCCESS);
}

TEST(NonGraphSuite, ZeroOccasionsRejectedBeforeLaunch)
{
    // An empty batch must return a status before reaching a zero-sized CUDA grid.

    // Ensure no stale CUDA error from prior tests affects this run.
    (void)cudaGetLastError();

    PrachDeviceInternalStaticParamPerOcca* d_static{};
    PrachInternalDynParamPerOcca*          d_dyn{};
    ASSERT_EQ(cudaSuccess, cudaMalloc(reinterpret_cast<void**>(&d_static), sizeof(PrachDeviceInternalStaticParamPerOcca)));
    ASSERT_EQ(cudaSuccess, cudaMalloc(reinterpret_cast<void**>(&d_dyn), sizeof(PrachInternalDynParamPerOcca)));

    PrachInternalStaticParamPerOcca h_static[1]{};
    PrachInternalDynParamPerOcca    h_dyn[1]{};

    uint32_t* num{};
    uint32_t* idx{};
    float*    dly{};
    float*    pwr{};
    float*    ant{};
    float*    rssi{};
    float*    interf{};
    cudaAllocAndZero(&num, 1);
    cudaAllocAndZero(&idx, 1);
    cudaAllocAndZero(&dly, 1);
    cudaAllocAndZero(&pwr, 1);
    cudaAllocAndZero(&ant, 1);
    cudaAllocAndZero(&rssi, 1);
    cudaAllocAndZero(&interf, 1);

    cudaStream_t stream{};
    ASSERT_EQ(cudaSuccess, cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    uint16_t nOccaProc = 0;

    const cuphyStatus_t status = cuphyPrachReceiver(d_dyn,
                                                    d_static,
                                                    h_dyn,
                                                    h_static,
                                                    num,
                                                    idx,
                                                    dly,
                                                    pwr,
                                                    ant,
                                                    rssi,
                                                    interf,
                                                    /*nOccaProc=*/0,
                                                    /*maxAntenna=*/1,
                                                    /*max_zoneSizeExt=*/512,
                                                    getCudaArch(),
                                                    stream);
    EXPECT_EQ(status, CUPHY_STATUS_INVALID_ARGUMENT);

    (void)cudaStreamDestroy(stream);
    cudaFree(num);
    cudaFree(idx);
    cudaFree(dly);
    cudaFree(pwr);
    cudaFree(ant);
    cudaFree(rssi);
    cudaFree(interf);
    cudaFree(d_static);
    cudaFree(d_dyn);

    // Clear any CUDA "last error" from the intentional failure.
    (void)cudaGetLastError();
}

TEST(NonGraphSuite, TwoOccasions_Run_Succeeds_FR1_and_FMT0)
{
    // Build two occasions: B4 and fmt0; exercise both in a single non-graph call
    PrachTestConfig cfg0{};
    cfg0.L_RA           = 139;
    cfg0.Nfft           = 256;
    cfg0.N_rep          = 1;
    cfg0.N_CS           = 1;
    cfg0.uCount         = 1;
    cfg0.N_nc           = 1;
    cfg0.N_ant          = 1;
    cfg0.mu             = 0;
    cfg0.delta_f_RA     = 15000;
    cfg0.kBar           = 2;
    cfg0.enableUlRxBf   = false;
    cfg0.nUplinkStreams = 1;
    PrachTestConfig cfg1{};
    cfg1.L_RA           = 839;
    cfg1.Nfft           = 1024;
    cfg1.N_rep          = 1;
    cfg1.N_CS           = 1;
    cfg1.uCount         = 1;
    cfg1.N_nc           = 1;
    cfg1.N_ant          = 1;
    cfg1.mu             = 0;
    cfg1.delta_f_RA     = 1250;
    cfg1.kBar           = 7;
    cfg1.enableUlRxBf   = false;
    cfg1.nUplinkStreams = 1;
    cuphyStatus_t s     = runTwoOccasionsStatus(cfg0, cfg1, /*ones0=*/false, /*ones1=*/false);
    EXPECT_EQ(s, CUPHY_STATUS_SUCCESS);
}

TEST(NonGraphSuite, TwoOccasions_MixedAntenna_CoversMemsetRssiAntIndexGuard)
{
    // Purpose: ensure maxAntenna > N_ant for at least one occasion, so memsetRssi hits:
    //   if (antIndex >= N_ant + 2) return;
    // This is a coverage-only branch for mixed-antenna multi-occasion launches.
    PrachTestConfig cfg0{};
    cfg0.L_RA           = 139;
    cfg0.Nfft           = 256;
    cfg0.N_rep          = 1;
    cfg0.N_CS           = 1;
    cfg0.uCount         = 1;
    cfg0.N_nc           = 1;
    cfg0.N_ant          = 1; // smaller
    cfg0.mu             = 0;
    cfg0.delta_f_RA     = 15000;
    cfg0.kBar           = 2;
    cfg0.enableUlRxBf   = false;
    cfg0.nUplinkStreams = 1;

    PrachTestConfig cfg1 = cfg0;
    cfg1.N_ant          = 2; // larger => maxAntenna becomes 2

    const cuphyStatus_t s = runTwoOccasionsStatus(cfg0, cfg1, /*ones0=*/false, /*ones1=*/false);
    EXPECT_EQ(s, CUPHY_STATUS_SUCCESS);
}

TEST(NonGraphSuite, ArchFallback_UnsupportedArch_ReturnsError)
{
    PrachTestConfig cfg{};
    cfg.L_RA           = 139;
    cfg.Nfft           = 256;
    cfg.N_rep          = 1;
    cfg.N_CS           = 1;
    cfg.uCount         = 1;
    cfg.N_nc           = 1;
    cfg.N_ant          = 1;
    cfg.mu             = 0;
    cfg.delta_f_RA     = 15000;
    cfg.kBar           = 2;
    cfg.enableUlRxBf   = false;
    cfg.nUplinkStreams = 1;

    // Use a clearly unsupported arch code to exercise error path
    cuphyStatus_t status = runSingleOccasionStatusArch(cfg, /*onesSignal=*/false, /*cudaArch=*/12345);
    EXPECT_NE(status, CUPHY_STATUS_SUCCESS);
}

TEST(NonGraphSuite, SearchThreshold_NoiseVsDetect)
{
    // Two runs over identical config with different thr0 to flip noise/detect branches
    PrachTestConfig cfg{};
    cfg.L_RA           = 139;
    cfg.Nfft           = 256;
    cfg.N_rep          = 2;
    cfg.N_CS           = 1;
    cfg.uCount         = 1;
    cfg.N_nc           = 1;
    cfg.N_ant          = 1;
    cfg.mu             = 0;
    cfg.delta_f_RA     = 15000;
    cfg.kBar           = 2;
    cfg.enableUlRxBf   = false;
    cfg.nUplinkStreams = 1;

    uint32_t numDetected = 0;
    float    rssiDb      = 0.0f;
    float    interfDb    = 0.0f;

    // Noise: strong thr0 to push peaks below threshold
    {
        PrachTestConfig noisy = cfg;
        // synthesize RX but set onesSignal=false; thr0 is taken from h_dyn, so keep helper path
        runSingleOccasionTest(noisy, /*onesSignal=*/false, numDetected, rssiDb, interfDb);
        EXPECT_EQ(numDetected, 0u);
    }

    // Detect: enable onesSignal with low thr0
    {
        PrachTestConfig detect = cfg;
        runSingleOccasionTest(detect, /*onesSignal=*/true, numDetected, rssiDb, interfDb);
        // We only require RSSI to rise, detection may still be 0 with synthetic; ensure thresholds logic executes
        EXPECT_GT(rssiDb, -100.0f);
    }
}

TEST(NonGraphSuite, PdpAverage_SelectsMaxFromNonZeroSecondAntenna)
{
    // Purpose: cover the antenna-averaging "take maxLoc from another antenna" branch:
    //   if (d_pdp[global_index].max > maxVal) { ... }
    // We inject signal on antenna 1 only (antenna 0 stays zero), so ant1 peak > ant0 peak.
    PrachTestConfig cfg{};
    cfg.L_RA           = 139;
    cfg.Nfft           = 256;
    cfg.N_rep          = 1;
    cfg.N_CS           = 1;
    cfg.uCount         = 1;
    cfg.N_nc           = 1;
    cfg.N_ant          = 2;
    cfg.mu             = 0;
    cfg.delta_f_RA     = 15000;
    cfg.kBar           = 2;
    cfg.enableUlRxBf   = false;
    cfg.nUplinkStreams = 1;

    PrachParams prm{};
    fillPrachParams(cfg, prm);
    const int L_ORAN = (prm.L_RA == 139 ? 144 : 864);

    // Start with all zeros (both antennas), then fill only antenna 1.
    std::vector<__half2> host_rx(static_cast<size_t>(prm.N_ant) * prm.N_rep * L_ORAN, __floats2half2_rn(0.0f, 0.0f));
    std::vector<__half2> host_y_ref(prm.L_RA);
    makeOnesHalf2(host_y_ref);
    const int mShift = computePdpTargetBinForPrmb0(prm);

    const uint32_t antToFill = 1;
    const float    amplitude = 8.0f;
    for(uint32_t r = 0; r < prm.N_rep; ++r)
    {
        const size_t base = (static_cast<size_t>(antToFill) * prm.N_rep + r) * L_ORAN;
        for(uint32_t i = 0; i < prm.L_RA; ++i)
        {
            const float xr     = __low2float(host_y_ref[i]);
            const float xi     = __high2float(host_y_ref[i]);
            const float TWO_PI = 6.28318530717958647692f;
            const float angle  = TWO_PI * static_cast<float>(i % prm.Nfft) * static_cast<float>(mShift % (int)prm.Nfft) / static_cast<float>(prm.Nfft);
            const float ca     = cosf(angle);
            const float sa     = sinf(angle);
            const float rr     = amplitude * (xr * ca - xi * sa);
            const float ri     = amplitude * (xr * sa + xi * ca);
            host_rx[base + prm.kBar + i] = __floats2half2_rn(rr, ri);
        }
    }

    uint32_t numDetected{};
    float    rssiDb{};
    float    interfDb{};
    runSingleOccasionTestWithCustomRx(cfg, host_rx, numDetected, rssiDb, interfDb);
    EXPECT_GT(rssiDb, -100.0f);
}

TEST(NonGraphSuite, Thr2Min_RssiLinClampedAtOneBranchCovered)
{
    // Purpose: cover the ternary branch in prach_search_pdp:
    //   (*d_rssiLin >= 1 ? 1 : *d_rssiLin)
    // by driving RSSI linear to >= 1 with a strong injected signal.
    PrachTestConfig cfg{};
    cfg.L_RA           = 139;
    cfg.Nfft           = 256;
    cfg.N_rep          = 1;
    cfg.N_CS           = 1;
    cfg.uCount         = 1;
    cfg.N_nc           = 1;
    cfg.N_ant          = 1;
    cfg.mu             = 0;
    cfg.delta_f_RA     = 15000;
    cfg.kBar           = 2;
    cfg.enableUlRxBf   = false;
    cfg.nUplinkStreams = 1;

    PrachParams prm{};
    fillPrachParams(cfg, prm);
    const int L_ORAN = (prm.L_RA == 139 ? 144 : 864);
    std::vector<__half2> host_rx(static_cast<size_t>(prm.N_ant) * prm.N_rep * L_ORAN, __floats2half2_rn(2.0f, 0.0f));

    uint32_t numDetected{};
    float    rssiDb{};
    float    interfDb{};
    runSingleOccasionTestWithCustomRx(cfg, host_rx, numDetected, rssiDb, interfDb);

    // If rssiLin >= 1, rssiDb should be >= 0 (10*log10(rssiLin)).
    EXPECT_TRUE(std::isfinite(rssiDb));
    EXPECT_GT(rssiDb, 0.0f);
}

TEST(NonGraphSuite, Thr2_UsesNp2TimesThr0BranchCovered)
{
    // Purpose: cover the branch:
    //   if (np2*thr0 > thr2_min) thr2 = np2*thr0;
    //
    // We make thr0 very large so thr1 becomes huge (so many/most preambles count as "noise"),
    // producing a positive np2 and ensuring np2*thr0 > thr2_min.
    PrachTestConfig cfg{};
    cfg.L_RA           = 139;
    cfg.Nfft           = 256;
    cfg.N_rep          = 1;
    cfg.N_CS           = 1;
    cfg.uCount         = 1;
    cfg.N_nc           = 1;
    cfg.N_ant          = 1;
    cfg.mu             = 0;
    cfg.delta_f_RA     = 15000;
    cfg.kBar           = 2;
    cfg.enableUlRxBf   = false;
    cfg.nUplinkStreams = 1;

    PrachParams prm{};
    fillPrachParams(cfg, prm);
    std::vector<__half2> host_y_ref(prm.L_RA);
    makeOnesHalf2(host_y_ref);
    const int mShift = computePdpTargetBinForPrmb0(prm);

    // Use a PRACH-like input (energy in the expected bins) so PDP power is non-zero,
    // and choose a huge thr0 so thr1 is huge and the "noise" set is non-empty => np2 > 0.
    std::vector<__half2> host_rx;
    prepareInputRx(prm, prm.kBar, /*useRefSignal=*/true, host_y_ref, mShift, /*amplitude=*/64.0f, host_rx);

    uint32_t numDetected{};
    float    rssiDb{};
    float    interfDb{};
    runSingleOccasionTestWithCustomRx(cfg, host_rx, numDetected, rssiDb, interfDb, /*thr0=*/1000000.0f);
    EXPECT_TRUE(std::isfinite(rssiDb));
    EXPECT_TRUE(std::isfinite(interfDb));
}

TEST(GraphSuite, Create_Update_Launch_Succeeds)
{
    // Build one occasion (B4)
    PrachTestConfig cfg{};
    cfg.L_RA           = 139;
    cfg.Nfft           = 256;
    cfg.N_rep          = 1;
    cfg.N_CS           = 1;
    cfg.uCount         = 1;
    cfg.N_nc           = 1;
    cfg.N_ant          = 1;
    cfg.mu             = 0;
    cfg.delta_f_RA     = 15000;
    cfg.kBar           = 2;
    cfg.enableUlRxBf   = false;
    cfg.nUplinkStreams = 1;

    // Use helper contexts and buffers
    GraphContextSingleOcc ctx = createGraphContextSingleOcc(cfg);
    GraphOutputs          outs{};
    allocGraphOutputs(outs, /*maxAnt=*/ctx.maxAntenna, /*prmbCap=*/64, /*occaCap=*/1);

    // Graph setup
    cudaGraph_t                  graph;
    cudaGraphExec_t              graphExec;
    std::vector<cudaGraphNode_t> nodes;
    nodes.resize(PRACH_NUM_GRAPH_NODES);
    std::vector<char> activeOcc(1, 1), prevActive(1, 1);


    ASSERT_EQ(cuphyPrachCreateGraph(&graph,
                                    &graphExec,
                                    nodes,
                                    0,
                                    ctx.d_dyn.addr(),
                                    ctx.d_static.addr(),
                                    &ctx.h_static,
                                    outs.num,
                                    outs.idx,
                                    outs.dly,
                                    outs.pwr,
                                    outs.ant,
                                    outs.rssi,
                                    outs.interf,
                                    ctx.nTotCellOcca,
                                    ctx.nMaxOccasions,
                                    ctx.maxAntenna,
                                    ctx.max_zoneSizeExt,
                                    activeOcc,
                                    ctx.cudaArch),
              CUPHY_STATUS_SUCCESS);

    ASSERT_EQ(cuphyPrachLaunchGraph(graphExec, 0), CUPHY_STATUS_SUCCESS);

    // Prepare prev state and update/launch directly
    PrevPtrs prev{};
    prev.nPrevOccaProc = ctx.nMaxOccasions;
    PrachInternalDynParamPerOcca hostDynArr[1] = {ctx.h_dyn_host};
    ASSERT_EQ(cuphyPrachUpdateGraph(graphExec,
                                    nodes,
                                    ctx.d_dyn.addr(),
                                    ctx.d_static.addr(),
                                    hostDynArr,
                                    &ctx.h_static,
                                    outs.num,
                                    outs.idx,
                                    outs.dly,
                                    outs.pwr,
                                    outs.ant,
                                    outs.rssi,
                                    outs.interf,
                                    prev.num,
                                    prev.idx,
                                    prev.dly,
                                    prev.pwr,
                                    prev.ant,
                                    prev.rssi,
                                    prev.interf,
                                    ctx.nMaxOccasions,
                                    prev.nPrevOccaProc,
                                    /*nOccaProc=*/1,
                                    ctx.maxAntenna,
                                    ctx.max_zoneSizeExt,
                                    activeOcc,
                                    prevActive, getCudaArch()),
              CUPHY_STATUS_SUCCESS);
    ASSERT_EQ(cuphyPrachLaunchGraph(graphExec, 0), CUPHY_STATUS_SUCCESS);

    // Toggle FFT node off then on
    activeOcc[0] = 0;
    ASSERT_EQ(cuphyPrachUpdateGraph(graphExec, nodes, ctx.d_dyn.addr(), ctx.d_static.addr(), hostDynArr, &ctx.h_static, outs.num, outs.idx, outs.dly, outs.pwr, outs.ant, outs.rssi, outs.interf, prev.num, prev.idx, prev.dly, prev.pwr, prev.ant, prev.rssi, prev.interf, ctx.nMaxOccasions, prev.nPrevOccaProc, 1, ctx.maxAntenna, ctx.max_zoneSizeExt, activeOcc, prevActive, getCudaArch()), CUPHY_STATUS_SUCCESS);
    ASSERT_EQ(cuphyPrachLaunchGraph(graphExec, 0), CUPHY_STATUS_SUCCESS);
    activeOcc[0] = 1;
    ASSERT_EQ(cuphyPrachUpdateGraph(graphExec, nodes, ctx.d_dyn.addr(), ctx.d_static.addr(), hostDynArr, &ctx.h_static, outs.num, outs.idx, outs.dly, outs.pwr, outs.ant, outs.rssi, outs.interf, prev.num, prev.idx, prev.dly, prev.pwr, prev.ant, prev.rssi, prev.interf, ctx.nMaxOccasions, prev.nPrevOccaProc, 1, ctx.maxAntenna, ctx.max_zoneSizeExt, activeOcc, prevActive, getCudaArch()), CUPHY_STATUS_SUCCESS);
    ASSERT_EQ(cuphyPrachLaunchGraph(graphExec, 0), CUPHY_STATUS_SUCCESS);

    // Change output pointers and relaunch
    GraphOutputs outs2{};
    allocGraphOutputs(outs2, /*maxAnt=*/ctx.maxAntenna, /*prmbCap=*/64, /*occaCap=*/1);
    outs.num = outs2.num;
    ASSERT_EQ(cuphyPrachUpdateGraph(graphExec, nodes, ctx.d_dyn.addr(), ctx.d_static.addr(), hostDynArr, &ctx.h_static, outs.num, outs.idx, outs.dly, outs.pwr, outs.ant, outs.rssi, outs.interf, prev.num, prev.idx, prev.dly, prev.pwr, prev.ant, prev.rssi, prev.interf, ctx.nMaxOccasions, prev.nPrevOccaProc, 1, ctx.maxAntenna, ctx.max_zoneSizeExt, activeOcc, prevActive, getCudaArch()), CUPHY_STATUS_SUCCESS);
    ASSERT_EQ(cuphyPrachLaunchGraph(graphExec, 0), CUPHY_STATUS_SUCCESS);
    outs.idx = outs2.idx;
    ASSERT_EQ(cuphyPrachUpdateGraph(graphExec, nodes, ctx.d_dyn.addr(), ctx.d_static.addr(), hostDynArr, &ctx.h_static, outs.num, outs.idx, outs.dly, outs.pwr, outs.ant, outs.rssi, outs.interf, prev.num, prev.idx, prev.dly, prev.pwr, prev.ant, prev.rssi, prev.interf, ctx.nMaxOccasions, prev.nPrevOccaProc, 1, ctx.maxAntenna, ctx.max_zoneSizeExt, activeOcc, prevActive, getCudaArch()), CUPHY_STATUS_SUCCESS);
    ASSERT_EQ(cuphyPrachLaunchGraph(graphExec, 0), CUPHY_STATUS_SUCCESS);

    // Cleanup
    freeGraphOutputs(outs);
    freeGraphOutputs(outs2);
    cudaFree(ctx.d_rx);
}

TEST(GraphSuite, SearchPdpDependsOnPdpAndRssi)
{
    PrachTestConfig cfg{};
    cfg.L_RA           = 139;
    cfg.Nfft           = 256;
    cfg.N_rep          = 1;
    cfg.N_CS           = 1;
    cfg.uCount         = 1;
    cfg.N_nc           = 1;
    cfg.N_ant          = 1;
    cfg.mu             = 0;
    cfg.delta_f_RA     = 15000;
    cfg.kBar           = 2;
    cfg.enableUlRxBf   = false;
    cfg.nUplinkStreams = 1;

    GraphContextSingleOcc ctx = createGraphContextSingleOcc(cfg);
    GraphOutputs          outs{};
    allocGraphOutputs(outs, /*maxAnt=*/ctx.maxAntenna, /*prmbCap=*/64, /*occaCap=*/1);

    cudaGraph_t                  graph{};
    cudaGraphExec_t              graphExec{};
    std::vector<cudaGraphNode_t> nodes;
    nodes.resize(PRACH_NUM_GRAPH_NODES);
    std::vector<char> activeOcc(1, 1);


    ASSERT_EQ(cuphyPrachCreateGraph(&graph,
                                    &graphExec,
                                    nodes,
                                    0,
                                    ctx.d_dyn.addr(),
                                    ctx.d_static.addr(),
                                    &ctx.h_static,
                                    outs.num,
                                    outs.idx,
                                    outs.dly,
                                    outs.pwr,
                                    outs.ant,
                                    outs.rssi,
                                    outs.interf,
                                    ctx.nTotCellOcca,
                                    ctx.nMaxOccasions,
                                    ctx.maxAntenna,
                                    ctx.max_zoneSizeExt,
                                    activeOcc,
                                    ctx.cudaArch),
              CUPHY_STATUS_SUCCESS);

    // The fused front-end occupies the ComputeCorrelationNode slot and is the sole PDP producer,
    // so SearchPDP must wait on it and on the RSSI stage-1 partials it reduces.
    // Only sizes present in the static configuration get a node; the rest are left null.
    size_t nFusedNodes = 0;
    for(uint32_t i = 0; i < PRACH_NUM_SUPPORTED_FFT_SIZES; ++i)
    {
        if(nodes[GraphNodeType::FusedFrontendNode + i] == nullptr) { continue; }
        ++nFusedNodes;
        EXPECT_TRUE(nodeDependsOn(nodes[GraphNodeType::SearchPDPNode],
                                  nodes[GraphNodeType::FusedFrontendNode + i]));
    }
    EXPECT_GT(nFusedNodes, 0u) << "no fused front-end node was created for the configured Nfft";
    EXPECT_TRUE(nodeDependsOn(nodes[GraphNodeType::SearchPDPNode], nodes[GraphNodeType::RssiPerAntennaNode]));

    EXPECT_EQ(cudaSuccess, cudaGraphExecDestroy(graphExec));
    EXPECT_EQ(cudaSuccess, cudaGraphDestroy(graph));
    freeGraphOutputs(outs);
    cudaFree(ctx.d_rx);
}

// Detection outputs are written at `detIdx = atomicAdd(&shared_detIdx, 1)`, so which slot a given
// preamble lands in is not specified and can differ between two launches of the same kernel.
// Comparing the raw prmbPowerEstimates row by index would therefore be an intermittent failure
// waiting to happen; compare the (preamble -> power) mapping instead.
static std::vector<std::pair<uint32_t, float>> detectionMap(uint32_t num,
                                                            const std::vector<uint32_t>& idx,
                                                            const std::vector<float>&    pwr)
{
    std::vector<std::pair<uint32_t, float>> m;
    for(uint32_t i = 0; i < num && i < CUPHY_PRACH_RX_NUM_PREAMBLE; ++i)
    {
        m.emplace_back(idx[i], pwr[i]);
    }
    std::sort(m.begin(), m.end(),
              [](const std::pair<uint32_t, float>& a, const std::pair<uint32_t, float>& b)
              { return a.first < b.first; });
    return m;
}

// A cell's preamble format (and hence Nfft) is fixed by its broadcast prach-ConfigurationIndex, so
// cells with different formats can have occasions in the same slot. The fused front-end is
// instantiated per transform size and launched once per size present, over the contiguous run of
// descriptors using that size. This regression test pins that down: an occasion's results must not
// change when an occasion of the *other* transform size is added to the batch.
//
// The discriminator is nOccaProc. A single launch keyed off the batch-wide maximum transform size
// would process the 256-point occasion at 1024 points once the 1024-point occasion joins the batch,
// and the outputs below would move.
//
// Scope: this drives cuphyPrachReceiver() directly with descriptors built here, so it covers the
// per-size scan and launch. It does NOT cover the grouping itself -- descriptors are grouped by
// Nfft in PrachRx::expandParameters(), which this path bypasses. Here the two occasions are one
// per size, so each run is trivially contiguous whatever the order.
TEST(NonGraphSuite, MixedFftSizes_OccasionResultsIndependentOfBatch)
{
    PrachTestConfig cfg0{};   // B4, Nfft = 256
    cfg0.L_RA = 139;  cfg0.Nfft = 256;  cfg0.N_rep = 1;  cfg0.N_CS = 1;
    cfg0.uCount = 1;  cfg0.N_nc = 1;    cfg0.N_ant = 1;  cfg0.mu = 0;
    cfg0.delta_f_RA = 15000; cfg0.kBar = 2; cfg0.enableUlRxBf = false; cfg0.nUplinkStreams = 1;

    PrachTestConfig cfg1{};   // format 0, Nfft = 1024
    cfg1.L_RA = 839;  cfg1.Nfft = 1024; cfg1.N_rep = 1;  cfg1.N_CS = 1;
    cfg1.uCount = 1;  cfg1.N_nc = 1;    cfg1.N_ant = 1;  cfg1.mu = 0;
    cfg1.delta_f_RA = 1250;  cfg1.kBar = 7; cfg1.enableUlRxBf = false; cfg1.nUplinkStreams = 1;

    GraphContextTwoOcc ctx = createGraphContextForTwoOccasions(cfg0, cfg1);

    // The shared helper zeroes RX, which leaves the PDP degenerate and insensitive to Nfft. Drive a
    // constant instead: against the all-ones reference the correlation is flat, so the transform
    // produces a peak whose shape depends on the transform length.
    for(int i = 0; i < 2; ++i)
    {
        const PrachParams&   prm    = ctx.h_static[i].prach_params;
        const int            L_ORAN = (prm.L_RA == 139 ? 144 : 864);
        std::vector<__half2> ones(static_cast<size_t>(L_ORAN) * prm.N_rep * prm.N_ant,
                                  __floats2half2_rn(1.0f, 0.0f));
        ASSERT_EQ(cudaSuccess, cudaMemcpy(i == 0 ? ctx.d_rx0 : ctx.d_rx1, ones.data(),
                                          ones.size() * sizeof(__half2), cudaMemcpyHostToDevice));
    }

    // The shared context leaves thr0 at 0, which makes thr1 = 0: no preamble falls below it, the
    // noise-power sum is 0/0, and `interference` is NaN for every run -- so a bitwise comparison of
    // it would be a tautology. Give the batch a real threshold and re-upload the descriptors.
    for(int i = 0; i < 2; ++i) { ctx.h_dyn_host[i].thr0 = 1.0f; }
    ASSERT_EQ(cudaSuccess, cudaMemcpy(ctx.d_dyn.addr(), ctx.h_dyn_host,
                                      2 * sizeof(PrachInternalDynParamPerOcca), cudaMemcpyHostToDevice));

    GraphOutputs outs{};
    allocGraphOutputs(outs, /*maxAnt=*/ctx.maxAntenna, /*prmbCap=*/128, /*occaCap=*/2);

    cudaStream_t stream = 0;
    auto runBatch = [&](uint16_t nOccaProc) {
        ASSERT_EQ(cudaSuccess, cudaMemset(outs.num, 0, 2 * sizeof(uint32_t)));
        ASSERT_EQ(cudaSuccess, cudaMemset(outs.pwr, 0, 2 * CUPHY_PRACH_RX_NUM_PREAMBLE * sizeof(float)));
        ASSERT_EQ(cudaSuccess, cudaMemset(outs.interf, 0, 2 * sizeof(float)));
        ASSERT_EQ(CUPHY_STATUS_SUCCESS,
                  cuphyPrachReceiver(ctx.d_dyn.addr(), ctx.d_static.addr(), ctx.h_dyn_host, ctx.h_static,
                                     outs.num, outs.idx, outs.dly, outs.pwr, outs.ant, outs.rssi, outs.interf,
                                     nOccaProc, ctx.maxAntenna, ctx.max_zoneSizeExt,
                                     ctx.cudaArch, stream));
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    };

    // Occasion 0 alone (only the 256-point size is present).
    runBatch(/*nOccaProc=*/1);
    uint32_t refNum = 0; float refInterf = 0.f;
    std::vector<float>    refPwr(CUPHY_PRACH_RX_NUM_PREAMBLE, 0.f);
    std::vector<uint32_t> refIdx(CUPHY_PRACH_RX_NUM_PREAMBLE, 0u);
    ASSERT_EQ(cudaSuccess, cudaMemcpy(&refNum, outs.num, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(&refInterf, outs.interf, sizeof(float), cudaMemcpyDeviceToHost));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(refPwr.data(), outs.pwr,
                                      refPwr.size() * sizeof(float), cudaMemcpyDeviceToHost));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(refIdx.data(), outs.idx,
                                      refIdx.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));

    // Same occasion, now batched with a 1024-point occasion.
    runBatch(/*nOccaProc=*/2);
    uint32_t mixNum = 0; float mixInterf = 0.f;
    std::vector<float>    mixPwr(CUPHY_PRACH_RX_NUM_PREAMBLE, 0.f);
    std::vector<uint32_t> mixIdx(CUPHY_PRACH_RX_NUM_PREAMBLE, 0u);
    ASSERT_EQ(cudaSuccess, cudaMemcpy(&mixNum, outs.num, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(&mixInterf, outs.interf, sizeof(float), cudaMemcpyDeviceToHost));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(mixPwr.data(), outs.pwr,
                                      mixPwr.size() * sizeof(float), cudaMemcpyDeviceToHost));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(mixIdx.data(), outs.idx,
                                      mixIdx.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));

    // Guard against the comparison passing vacuously on a degenerate run.
    ASSERT_GT(refNum, 0u) << "reference run detected nothing; the PDP path is not being exercised";
    ASSERT_TRUE(std::isfinite(refPwr[0])) << "reference run produced no usable preamble power";
    ASSERT_TRUE(std::isfinite(refInterf))
        << "reference interference is not a number, so comparing it would be a tautology";

    // Compare bitwise: "unchanged" must hold for NaN too, which EXPECT_FLOAT_EQ cannot express.
    EXPECT_EQ(refNum, mixNum) << "occasion 0 detection count changed when a 1024-point occasion "
                                 "joined the batch";
    EXPECT_EQ(0, std::memcmp(&refInterf, &mixInterf, sizeof(float)))
        << "occasion 0 interference changed when batched";
    EXPECT_EQ(detectionMap(refNum, refIdx, refPwr), detectionMap(mixNum, mixIdx, mixPwr))
        << "occasion 0 preamble powers changed when batched";

    freeGraphOutputs(outs);
    cudaFree(ctx.d_rx0);
    cudaFree(ctx.d_rx1);
}

// ---------------------------------------------------------------------------------------------
// PrachRx::expandParameters() groups the per-occasion descriptors by Nfft so the fused front-end
// can launch each transform size over one contiguous run. Every other test drives the internal
// entry points directly and therefore bypasses that grouping; this one goes through the public API
// (cuphyCreatePrachRx / cuphySetupPrachRx / cuphyRunPrachRx) so the grouping actually runs.
//
// Two cells with different broadcast configurationIndex values give different preamble formats and
// hence different Nfft (155 on FR1/TDD -> B4 -> 256; 16 on FR1/FDD -> format 0 -> 1024), two FDM
// occasions each, so each size's run is two long and contiguity is not satisfied trivially.
//
// The property: the occasion -> occaPrmDynIdx mapping must survive the reordering. The same four
// occasions are submitted twice with identical dynIdx assignments but different request order --
// interleaved by size, then already grouped. Outputs at each dynIdx must match. If the grouping
// scrambled the mapping, results would land under the wrong occasion in the interleaved run.
struct PrachApiHarness
{
    static constexpr uint16_t kNumCells = 2;
    static constexpr uint16_t kNumOcca  = 4;   // 2 per cell

    cuphyPrachCellStatPrms_t cellPrms[kNumCells]{};
    cuphyPrachOccaStatPrms_t occaStat[kNumOcca]{};
    cuphyPrachStatDbgPrms_t  statDbg{};
    cuphyTracker_t           tracker{};      // PrachRx writes pMemoryFootprint through this
    cuphyPrachStatPrms_t     statPrms{};

    cuphyPrachOccaDynPrms_t  occaDyn[kNumOcca]{};
    cuphyPrachDataIn_t       dataIn{};
    cuphyPrachDataOut_t      dataOut{};
    cuphyPrachStatusOut_t    statusOut{};
    cuphyPrachDynDbgPrms_t   dynDbg{};
    cuphyPrachDynPrms_t      dynPrms{};

    cuphyTensorPrm_t         rxPrm[kNumOcca]{};
    __half2*                 d_rx[kNumOcca]{};
    std::vector<cuphyTensorDescriptor_t> descs;

    uint32_t* d_num{nullptr};
    uint32_t* d_idx{nullptr};
    float*    d_dly{nullptr};
    float*    d_pwr{nullptr};
    float*    d_ant{nullptr};
    float*    d_rssi{nullptr};
    float*    d_interf{nullptr};

    cuphyTensorDescriptor_t makeDesc(cuphyDataType_t t, int d0, int d1)
    {
        cuphyTensorDescriptor_t d{};
        if(cuphyCreateTensorDescriptor(&d) != CUPHY_STATUS_SUCCESS) { return nullptr; }
        const int dims[2] = {d0, d1};
        cuphySetTensorDescriptor(d, t, (d1 > 0) ? 2 : 1, dims, nullptr, CUPHY_TENSOR_ALIGN_TIGHT);
        descs.push_back(d);
        return d;
    }

    // cell 0 -> B4 (Nfft 256), cell 1 -> format 0 (Nfft 1024)
    static constexpr uint8_t kCfgB4  = 155;   // FR1 TDD
    static constexpr uint8_t kCfgFmt0 = 16;   // FR1 FDD
    static int nfftOfOcca(int occa) { return (occa < 2) ? 256 : 1024; }
    static int lOranOfOcca(int occa) { return (occa < 2) ? (144 * 12) : 864; }  // B4 N_rep=12, fmt0 N_rep=1
    static constexpr uint32_t kNant = 2;

    bool build()
    {
        cellPrms[0] = {/*occaStartIdx*/0, /*nFdmOccasions*/2, kNant, /*FR*/1, /*duplex*/1, /*mu*/1, kCfgB4,   /*restrictedSet*/0};
        cellPrms[1] = {/*occaStartIdx*/2, /*nFdmOccasions*/2, kNant, /*FR*/1, /*duplex*/0, /*mu*/0, kCfgFmt0, /*restrictedSet*/0};
        for(int i = 0; i < kNumOcca; ++i)
        {
            occaStat[i].cellPrmStatIdx        = (i < 2) ? 0 : 1;
            occaStat[i].prachRootSequenceIndex = 0;
            occaStat[i].prachZeroCorrConf      = 8;
        }
        statDbg.pOutFileName    = nullptr;
        statDbg.enableApiLogging = 0;
        statPrms.pOutInfo     = &tracker;
        statPrms.nMaxCells    = kNumCells;
        statPrms.pCellPrms    = cellPrms;
        statPrms.pOccaPrms    = occaStat;
        statPrms.nMaxOccaProc = kNumOcca;
        statPrms.pDbg         = &statDbg;
        statPrms.enableUlRxBf = 0;

        for(int i = 0; i < kNumOcca; ++i)
        {
            const size_t n = static_cast<size_t>(lOranOfOcca(i)) * kNant;
            if(cudaMalloc((void**)&d_rx[i], n * sizeof(__half2)) != cudaSuccess) { return false; }
            std::vector<__half2> host(n, __floats2half2_rn(1.0f, 0.0f));
            if(cudaMemcpy(d_rx[i], host.data(), n * sizeof(__half2), cudaMemcpyHostToDevice) != cudaSuccess) { return false; }
            rxPrm[i].desc  = makeDesc(CUPHY_C_16F, lOranOfOcca(i), (int)kNant);
            rxPrm[i].pAddr = d_rx[i];
            if(rxPrm[i].desc == nullptr) { return false; }
        }
        dataIn.pTDataRx = rxPrm;

        // Zeroed, not merely allocated. The receiver writes only the leading numDetected entries of
        // the preamble arrays, and the tests copy each array back in full, so the untouched tail
        // would be an uninitialised read (compute-sanitizer --tool initcheck). Zeroing also gives
        // the readback a known value to distinguish "not written" from a real estimate.
        auto allocZeroed = [](void** p, size_t bytes) {
            return cudaMalloc(p, bytes) == cudaSuccess && cudaMemset(*p, 0, bytes) == cudaSuccess;
        };
        if(!allocZeroed((void**)&d_num,    kNumOcca * sizeof(uint32_t))) { return false; }
        if(!allocZeroed((void**)&d_idx,    kNumOcca * CUPHY_PRACH_RX_NUM_PREAMBLE * sizeof(uint32_t))) { return false; }
        if(!allocZeroed((void**)&d_dly,    kNumOcca * CUPHY_PRACH_RX_NUM_PREAMBLE * sizeof(float))) { return false; }
        if(!allocZeroed((void**)&d_pwr,    kNumOcca * CUPHY_PRACH_RX_NUM_PREAMBLE * sizeof(float))) { return false; }
        if(!allocZeroed((void**)&d_ant,    kNumOcca * MAX_N_ANTENNAS_SUPPORTED * sizeof(float))) { return false; }
        if(!allocZeroed((void**)&d_rssi,   kNumOcca * sizeof(float))) { return false; }
        if(!allocZeroed((void**)&d_interf, kNumOcca * sizeof(float))) { return false; }

        dataOut.numDetectedPrmb    = {makeDesc(CUPHY_R_32U, kNumOcca, 0), d_num};
        dataOut.prmbIndexEstimates = {makeDesc(CUPHY_R_32U, CUPHY_PRACH_RX_NUM_PREAMBLE, kNumOcca), d_idx};
        dataOut.prmbDelayEstimates = {makeDesc(CUPHY_R_32F, CUPHY_PRACH_RX_NUM_PREAMBLE, kNumOcca), d_dly};
        dataOut.prmbPowerEstimates = {makeDesc(CUPHY_R_32F, CUPHY_PRACH_RX_NUM_PREAMBLE, kNumOcca), d_pwr};
        dataOut.rssi               = {makeDesc(CUPHY_R_32F, kNumOcca, 0), d_rssi};
        dataOut.antRssi            = {makeDesc(CUPHY_R_32F, MAX_N_ANTENNAS_SUPPORTED, kNumOcca), d_ant};
        dataOut.interference       = {makeDesc(CUPHY_R_32F, kNumOcca, 0), d_interf};

        dynDbg.enableApiLogging = 0;
        dynPrms.cuStream     = 0;
        dynPrms.procModeBmsk = 0;   // set per run by the tests below
        dynPrms.nOccaProc    = kNumOcca;
        dynPrms.pOccaPrms    = occaDyn;
        dynPrms.pDataIn      = &dataIn;
        dynPrms.pDataOut     = &dataOut;
        dynPrms.pStatusOut   = &statusOut;
        dynPrms.pDbg         = &dynDbg;
        return true;
    }

    // requestOrder[k] = which occasion (static index) is the k-th entry of the request
    void setRequestOrder(const int (&requestOrder)[kNumOcca])
    {
        for(int k = 0; k < kNumOcca; ++k)
        {
            const int occa = requestOrder[k];
            occaDyn[k].occaPrmStatIdx = static_cast<uint16_t>(occa);
            occaDyn[k].occaPrmDynIdx  = static_cast<uint16_t>(occa);  // outputs keyed by occasion
            occaDyn[k].force_thr0     = 0.0f;
            occaDyn[k].nUplinkStreams = 1;
        }
    }

    ~PrachApiHarness()
    {
        for(auto d : descs) { if(d) cuphyDestroyTensorDescriptor(d); }
        for(auto p : d_rx) { if(p) cudaFree(p); }
        for(void* p : {(void*)d_num,(void*)d_idx,(void*)d_dly,(void*)d_pwr,(void*)d_ant,(void*)d_rssi,(void*)d_interf})
        { if(p) cudaFree(p); }
    }
};

class PrachValidationApi : public ::testing::Test
{
protected:
    void SetUp() override
    {
        GTEST_FLAG_SET(death_test_style, "threadsafe");
        ASSERT_TRUE(h.build());
        const int order[PrachApiHarness::kNumOcca] = {0, 1, 2, 3};
        h.setRequestOrder(order);
        ASSERT_EQ(cuphyCreatePrachRx(&handle, &h.statPrms), CUPHY_STATUS_SUCCESS);
    }

    void TearDown() override
    {
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        if(handle != nullptr)
        {
            EXPECT_EQ(cuphyDestroyPrachRx(handle), CUPHY_STATUS_SUCCESS);
        }
    }

    void expectRejectedInChild()
    {
        EXPECT_EXIT(std::_Exit(cuphySetupPrachRx(handle, &h.dynPrms) == CUPHY_STATUS_INVALID_ARGUMENT ? 0 : 1),
                    ::testing::ExitedWithCode(0), "");
    }

    PrachApiHarness h;
    cuphyPrachRxHndl_t handle{};
};

TEST_F(PrachValidationApi, RejectsStaticIndexBeforeReadingConfiguration)
{
    for(const uint16_t index : {uint16_t{PrachApiHarness::kNumOcca}, uint16_t{UINT16_MAX}})
    {
        h.occaDyn[0].occaPrmStatIdx = index;
        expectRejectedInChild();
    }
}

TEST_F(PrachValidationApi, RejectsDynamicIndexBeforeReadingTensorPointer)
{
    for(const uint16_t index : {uint16_t{PrachApiHarness::kNumOcca}, uint16_t{UINT16_MAX}})
    {
        h.occaDyn[0].occaPrmDynIdx = index;
        expectRejectedInChild();
    }
}

TEST_F(PrachValidationApi, DynamicIndexBoundIsConfiguredOccasionsNotInternalCapacity)
{
    ASSERT_EQ(cuphyDestroyPrachRx(handle), CUPHY_STATUS_SUCCESS);
    handle = nullptr;
    // Three configured occasions, but four internal slots and allocated tensor entries.
    h.cellPrms[1].nFdmOccasions = 1;
    ASSERT_EQ(cuphyCreatePrachRx(&handle, &h.statPrms), CUPHY_STATUS_SUCCESS);
    h.dynPrms.nOccaProc = 1;
    h.occaDyn[0].occaPrmStatIdx = 2;
    for(const uint64_t mode : {uint64_t{PRACH_PROC_MODE_WITH_GRAPH}, uint64_t{PRACH_PROC_MODE_NO_GRAPH}})
    {
        h.dynPrms.procModeBmsk = mode;
        h.occaDyn[0].occaPrmDynIdx = 3;
        expectRejectedInChild();
        // The last configured slot is valid, even though it exceeds nMaxCells - 1.
        h.occaDyn[0].occaPrmDynIdx = 2;
        ASSERT_EQ(cuphySetupPrachRx(handle, &h.dynPrms), CUPHY_STATUS_SUCCESS);
        ASSERT_EQ(cuphyRunPrachRx(handle), CUPHY_STATUS_SUCCESS);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    }
}

TEST_F(PrachValidationApi, RejectsUnconfiguredStaticSlot)
{
    ASSERT_EQ(cuphyDestroyPrachRx(handle), CUPHY_STATUS_SUCCESS);
    handle = nullptr;
    h.cellPrms[1].nFdmOccasions = 1;
    ASSERT_EQ(cuphyCreatePrachRx(&handle, &h.statPrms), CUPHY_STATUS_SUCCESS);
    h.dynPrms.nOccaProc = 1;
    h.occaDyn[0].occaPrmStatIdx = 3;
    expectRejectedInChild();
}

TEST_F(PrachValidationApi, ZeroOccasionsRejectedAndValidBatchRecoversInBothModes)
{
    for(const uint64_t mode : {uint64_t{PRACH_PROC_MODE_WITH_GRAPH}, uint64_t{PRACH_PROC_MODE_NO_GRAPH}})
    {
        SCOPED_TRACE(mode);
        h.dynPrms.procModeBmsk = mode;
        h.dynPrms.nOccaProc = 0;
        EXPECT_EQ(cuphySetupPrachRx(handle, &h.dynPrms), CUPHY_STATUS_INVALID_ARGUMENT);

        h.dynPrms.nOccaProc = PrachApiHarness::kNumOcca;
        ASSERT_EQ(cudaMemset(h.d_num, 0xff, PrachApiHarness::kNumOcca * sizeof(uint32_t)), cudaSuccess);
        ASSERT_EQ(cuphySetupPrachRx(handle, &h.dynPrms), CUPHY_STATUS_SUCCESS);
        ASSERT_EQ(cuphyRunPrachRx(handle), CUPHY_STATUS_SUCCESS);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::array<uint32_t, PrachApiHarness::kNumOcca> counts{};
        ASSERT_EQ(cudaMemcpy(counts.data(), h.d_num, sizeof(counts), cudaMemcpyDeviceToHost), cudaSuccess);
        for(const uint32_t count : counts)
        {
            EXPECT_LE(count, CUPHY_PRACH_RX_NUM_PREAMBLE);
        }
    }
}

TEST_F(PrachValidationApi, KnownPreambleDetectedWithZeroAndFractionalZoneSizes)
{
    // B4, mu=1: L_RA=139, Nfft=256, delta_f_RA=30 kHz. Logical root 0 maps to u=1.
    // Zero-correlation configs 0 and 1 select N_CS=0 and N_CS=2, respectively.
    // For N_CS=2 the zone has ceil(2*256/139)=4 bins. Place the peak in its last
    // bin (FFT bin 2), so truncating the search to three bins changes the delay.
    struct SignalCase
    {
        uint8_t zeroCorrConf;
        int peakBin;
        float expectedDelay;
    };
    const SignalCase cases[] = {{0, 255, 0.0f}, {1, 2, 2.0f / (256.0f * 30000.0f)}};
    for(const auto& signal : cases)
    {
        SCOPED_TRACE(static_cast<unsigned>(signal.zeroCorrConf));
        ASSERT_EQ(cuphyDestroyPrachRx(handle), CUPHY_STATUS_SUCCESS);
        handle = nullptr;
        h.occaStat[0].prachZeroCorrConf = signal.zeroCorrConf;
        ASSERT_EQ(cuphyCreatePrachRx(&handle, &h.statPrms), CUPHY_STATUS_SUCCESS);
        h.dynPrms.nOccaProc = 1;
        h.occaDyn[0].force_thr0 = 10.0f;

        PrachParams prm{};
        prm.L_RA = 139;
        prm.Nfft = 256;
        prm.N_rep = 12;
        prm.N_ant = PrachApiHarness::kNant;
        std::vector<__half2> reference;
        generateZcYRef(139, 1, reference);
        std::vector<__half2> input;
        prepareInputRx(prm, /*kBar=*/2, true, reference, -signal.peakBin, /*amplitude=*/8.0f, input);
        ASSERT_EQ(cudaMemcpy(h.d_rx[0], input.data(), input.size() * sizeof(__half2), cudaMemcpyHostToDevice), cudaSuccess);

        for(const uint64_t mode : {uint64_t{PRACH_PROC_MODE_WITH_GRAPH}, uint64_t{PRACH_PROC_MODE_NO_GRAPH}})
        {
            SCOPED_TRACE(mode);
            h.dynPrms.procModeBmsk = mode;
            ASSERT_EQ(cudaMemset(h.d_num, 0, sizeof(uint32_t)), cudaSuccess);
            ASSERT_EQ(cuphySetupPrachRx(handle, &h.dynPrms), CUPHY_STATUS_SUCCESS);
            ASSERT_EQ(cuphyRunPrachRx(handle), CUPHY_STATUS_SUCCESS);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            uint32_t count{};
            std::array<uint32_t, CUPHY_PRACH_RX_NUM_PREAMBLE> indices{};
            std::array<float, CUPHY_PRACH_RX_NUM_PREAMBLE> delays{};
            std::array<float, CUPHY_PRACH_RX_NUM_PREAMBLE> powers{};
            ASSERT_EQ(cudaMemcpy(&count, h.d_num, sizeof(count), cudaMemcpyDeviceToHost), cudaSuccess);
            ASSERT_GT(count, 0u);
            ASSERT_LE(count, CUPHY_PRACH_RX_NUM_PREAMBLE);
            ASSERT_EQ(cudaMemcpy(indices.data(), h.d_idx, sizeof(indices), cudaMemcpyDeviceToHost), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(delays.data(), h.d_dly, sizeof(delays), cudaMemcpyDeviceToHost), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(powers.data(), h.d_pwr, sizeof(powers), cudaMemcpyDeviceToHost), cudaSuccess);
            const auto preamble = std::find(indices.begin(), indices.begin() + count, 0u);
            ASSERT_NE(preamble, indices.begin() + count);
            // A tenth of one FFT sample tolerates arithmetic noise, but rejects a one-bin error.
            EXPECT_NEAR(delays[std::distance(indices.begin(), preamble)], signal.expectedDelay,
                        0.1f / (256.0f * 30000.0f));
            // Unit-magnitude reference, amplitude 8, and the receiver's 1/L_RA^2
            // normalization give peak power 64; allow for half-precision input rounding.
            EXPECT_NEAR(powers[std::distance(indices.begin(), preamble)], 64.0f, 0.1f);
        }
    }
}

TEST_F(PrachValidationApi, RejectsRequiredNullPointers)
{
    EXPECT_EQ(cuphySetupPrachRx(nullptr, &h.dynPrms), CUPHY_STATUS_INVALID_ARGUMENT);
    auto* input = h.dynPrms.pDataIn;
    h.dynPrms.pDataIn = nullptr;
    EXPECT_EQ(cuphySetupPrachRx(handle, &h.dynPrms), CUPHY_STATUS_INVALID_ARGUMENT);
    h.dynPrms.pDataIn = input;
    auto* output = h.dynPrms.pDataOut;
    h.dynPrms.pDataOut = nullptr;
    EXPECT_EQ(cuphySetupPrachRx(handle, &h.dynPrms), CUPHY_STATUS_INVALID_ARGUMENT);
    h.dynPrms.pDataOut = output;
    h.dynPrms.pOccaPrms = nullptr;
    EXPECT_EQ(cuphySetupPrachRx(handle, &h.dynPrms), CUPHY_STATUS_INVALID_ARGUMENT);
    h.dynPrms.pOccaPrms = h.occaDyn;
    h.dataIn.pTDataRx = nullptr;
    EXPECT_EQ(cuphySetupPrachRx(handle, &h.dynPrms), CUPHY_STATUS_INVALID_ARGUMENT);
    h.dataIn.pTDataRx = h.rxPrm;
    auto* address = h.rxPrm[0].pAddr;
    h.rxPrm[0].pAddr = nullptr;
    EXPECT_EQ(cuphySetupPrachRx(handle, &h.dynPrms), CUPHY_STATUS_INVALID_ARGUMENT);
    h.rxPrm[0].pAddr = address;
    auto* counts = h.dataOut.numDetectedPrmb.pAddr;
    h.dataOut.numDetectedPrmb.pAddr = nullptr;
    EXPECT_EQ(cuphySetupPrachRx(handle, &h.dynPrms), CUPHY_STATUS_INVALID_ARGUMENT);
    h.dataOut.numDetectedPrmb.pAddr = counts;
}

TEST_F(PrachValidationApi, SparseIndicesRecoverAndRunInBothModes)
{
    h.dynPrms.nOccaProc = 2;
    h.dynPrms.pDbg = nullptr;
    h.occaDyn[0].occaPrmStatIdx = 0;
    h.occaDyn[0].occaPrmDynIdx = 0;
    h.occaDyn[1].occaPrmStatIdx = 3;
    h.occaDyn[1].occaPrmDynIdx = 3;
    for(const uint64_t mode : {uint64_t{PRACH_PROC_MODE_WITH_GRAPH}, uint64_t{PRACH_PROC_MODE_NO_GRAPH}})
    {
        h.dynPrms.procModeBmsk = mode;
        h.occaDyn[1].occaPrmStatIdx = UINT16_MAX;
        EXPECT_EQ(cuphySetupPrachRx(handle, &h.dynPrms), CUPHY_STATUS_INVALID_ARGUMENT);
        h.occaDyn[1].occaPrmStatIdx = 3;
        h.occaDyn[1].occaPrmDynIdx = UINT16_MAX;
        EXPECT_EQ(cuphySetupPrachRx(handle, &h.dynPrms), CUPHY_STATUS_INVALID_ARGUMENT);
        h.occaDyn[1].occaPrmDynIdx = 3;
        ASSERT_EQ(cudaMemset(h.d_num, 0xff, PrachApiHarness::kNumOcca * sizeof(uint32_t)), cudaSuccess);
        ASSERT_EQ(cuphySetupPrachRx(handle, &h.dynPrms), CUPHY_STATUS_SUCCESS);
        ASSERT_EQ(cuphyRunPrachRx(handle), CUPHY_STATUS_SUCCESS);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::array<uint32_t, PrachApiHarness::kNumOcca> counts{};
        ASSERT_EQ(cudaMemcpy(counts.data(), h.d_num, sizeof(counts), cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_LE(counts[0], CUPHY_PRACH_RX_NUM_PREAMBLE);
        EXPECT_EQ(counts[1], UINT32_MAX);
        EXPECT_EQ(counts[2], UINT32_MAX);
        EXPECT_LE(counts[3], CUPHY_PRACH_RX_NUM_PREAMBLE);
    }
}

TEST_F(PrachValidationApi, ZeroCorrelationConfigAndNullDebugCanCreateAndRun)
{
    ASSERT_EQ(cuphyDestroyPrachRx(handle), CUPHY_STATUS_SUCCESS);
    handle = nullptr;
    h.statPrms.pDbg = nullptr;
    h.dynPrms.pDbg = nullptr;
    for(auto& occasion : h.occaStat)
    {
        occasion.prachZeroCorrConf = 0;
    }
    ASSERT_EQ(cuphyCreatePrachRx(&handle, &h.statPrms), CUPHY_STATUS_SUCCESS);
    for(const uint64_t mode : {uint64_t{PRACH_PROC_MODE_WITH_GRAPH}, uint64_t{PRACH_PROC_MODE_NO_GRAPH}})
    {
        h.dynPrms.procModeBmsk = mode;
        ASSERT_EQ(cuphySetupPrachRx(handle, &h.dynPrms), CUPHY_STATUS_SUCCESS);
        ASSERT_EQ(cuphyRunPrachRx(handle), CUPHY_STATUS_SUCCESS);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::array<float, PrachApiHarness::kNumOcca> rssi{};
        ASSERT_EQ(cudaMemcpy(rssi.data(), h.d_rssi, sizeof(rssi), cudaMemcpyDeviceToHost), cudaSuccess);
        for(const float value : rssi)
        {
            EXPECT_TRUE(std::isfinite(value));
        }
    }
}

TEST(PrachValidationStatic, RejectsInvalidAntennaCounts)
{
    PrachApiHarness h;
    ASSERT_TRUE(h.build());
    for(const uint32_t count : {uint32_t{0}, uint32_t{MAX_N_ANTENNAS_SUPPORTED + 1}, uint32_t{UINT32_MAX}})
    {
        h.cellPrms[0].N_ant = count;
        EXPECT_EQ(cuphyValidatePrachParams(&h.statPrms), CUPHY_STATUS_INVALID_ARGUMENT);
    }
    for(const uint32_t count : {uint32_t{1}, uint32_t{MAX_N_ANTENNAS_SUPPORTED}})
    {
        h.cellPrms[0].N_ant = count;
        EXPECT_EQ(cuphyValidatePrachParams(&h.statPrms), CUPHY_STATUS_SUCCESS);
    }
}

TEST(PrachValidationStatic, RejectsOccasionSumOverflow)
{
    PrachApiHarness h;
    ASSERT_TRUE(h.build());
    auto cell = h.cellPrms[0];
    cell.nFdmOccasions = 8;
    // 8193 * 8 = 65544; a uint16_t accumulator would wrap to 8.
    const std::vector<cuphyPrachCellStatPrms_t> cells(8193, cell);
    const std::vector<cuphyPrachOccaStatPrms_t> occasions(8, h.occaStat[0]);
    h.statPrms.pCellPrms = cells.data();
    h.statPrms.nMaxCells = static_cast<uint16_t>(cells.size());
    h.statPrms.pOccaPrms = occasions.data();
    h.statPrms.nMaxOccaProc = 8;
    EXPECT_EQ(cuphyValidatePrachParams(&h.statPrms), CUPHY_STATUS_INVALID_ARGUMENT);
}

TEST(PrachValidationStatic, TrackerIsRequiredOnlyForPipelineCreation)
{
    PrachApiHarness h;
    ASSERT_TRUE(h.build());
    h.statPrms.pOutInfo = nullptr;
    EXPECT_EQ(cuphyValidatePrachParams(&h.statPrms), CUPHY_STATUS_SUCCESS);
    cuphyPrachRxHndl_t handle{};
    EXPECT_EQ(cuphyCreatePrachRx(&handle, &h.statPrms), CUPHY_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(handle, nullptr);
}

TEST(PublicApiSuite, MixedFftSizes_GroupingPreservesOccasionMapping)
{
    (void)cudaGetLastError();

    PrachApiHarness h;
    ASSERT_TRUE(h.build());

    cuphyPrachRxHndl_t hndl = nullptr;
    ASSERT_EQ(CUPHY_STATUS_SUCCESS, cuphyCreatePrachRx(&hndl, &h.statPrms));
    h.dynPrms.procModeBmsk = PRACH_PROC_MODE_NO_GRAPH;

    // Returns success rather than using ASSERT_*: ASSERT_* inside a lambda returns only from the
    // lambda, so the caller would carry on and index the still-empty output vectors.
    auto runWithOrder = [&](const int (&order)[PrachApiHarness::kNumOcca],
                            std::vector<uint32_t>& num, std::vector<float>& pwr,
                            std::vector<float>& rssi, std::vector<uint32_t>& idx) -> bool {
        h.setRequestOrder(order);
        num.assign(PrachApiHarness::kNumOcca, 0u);
        pwr.assign(PrachApiHarness::kNumOcca * CUPHY_PRACH_RX_NUM_PREAMBLE, 0.f);
        rssi.assign(PrachApiHarness::kNumOcca, 0.f);
        idx.assign(PrachApiHarness::kNumOcca * CUPHY_PRACH_RX_NUM_PREAMBLE, 0u);
        if(cudaMemset(h.d_num, 0, num.size()*sizeof(uint32_t)) != cudaSuccess ||
           cudaMemset(h.d_pwr, 0, pwr.size()*sizeof(float))    != cudaSuccess ||
           cudaMemset(h.d_rssi, 0, rssi.size()*sizeof(float))  != cudaSuccess)
        { ADD_FAILURE() << "cudaMemset failed"; return false; }

        cuphyStatus_t st = cuphySetupPrachRx(hndl, &h.dynPrms);
        if(st != CUPHY_STATUS_SUCCESS)
        { ADD_FAILURE() << "cuphySetupPrachRx failed: " << cuphyGetErrorString(st); return false; }
        st = cuphyRunPrachRx(hndl);
        if(st != CUPHY_STATUS_SUCCESS)
        { ADD_FAILURE() << "cuphyRunPrachRx failed: " << cuphyGetErrorString(st); return false; }
        if(cudaStreamSynchronize(0) != cudaSuccess)
        { ADD_FAILURE() << "stream sync failed"; return false; }

        if(cudaMemcpy(num.data(),  h.d_num,  num.size()*sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
           cudaMemcpy(pwr.data(),  h.d_pwr,  pwr.size()*sizeof(float),    cudaMemcpyDeviceToHost) != cudaSuccess ||
           cudaMemcpy(rssi.data(), h.d_rssi, rssi.size()*sizeof(float),   cudaMemcpyDeviceToHost) != cudaSuccess ||
           cudaMemcpy(idx.data(),  h.d_idx,  idx.size()*sizeof(uint32_t),  cudaMemcpyDeviceToHost) != cudaSuccess)
        { ADD_FAILURE() << "readback failed"; return false; }
        return true;
    };

    // Occasions 0,1 are Nfft=256; 2,3 are Nfft=1024.
    const int interleaved[PrachApiHarness::kNumOcca] = {0, 2, 1, 3};  // grouping must reorder this
    const int grouped[PrachApiHarness::kNumOcca]     = {0, 1, 2, 3};  // already in Nfft order

    std::vector<uint32_t> numI, numG, idxI, idxG;
    std::vector<float>    pwrI, pwrG, rssiI, rssiG;
    ASSERT_TRUE(runWithOrder(interleaved, numI, pwrI, rssiI, idxI)) << "interleaved request order failed";
    ASSERT_TRUE(runWithOrder(grouped,     numG, pwrG, rssiG, idxG)) << "grouped request order failed";

    // Guard against a vacuous pass: RSSI is driven by a constant signal, so every occasion must
    // report a real level rather than the -100 dB "no power" sentinel.
    for(int o = 0; o < PrachApiHarness::kNumOcca; ++o)
    {
        ASSERT_TRUE(std::isfinite(rssiG[o])) << "occasion " << o << " RSSI is not finite";
        ASSERT_GT(rssiG[o], -100.0f) << "occasion " << o << " reported no signal; test is vacuous";
    }

    for(int o = 0; o < PrachApiHarness::kNumOcca; ++o)
    {
        EXPECT_EQ(numG[o], numI[o]) << "occasion " << o << " detection count depends on request order";
        EXPECT_EQ(0, std::memcmp(&rssiG[o], &rssiI[o], sizeof(float)))
            << "occasion " << o << " RSSI depends on request order";
        const size_t base = static_cast<size_t>(o) * CUPHY_PRACH_RX_NUM_PREAMBLE;
        const std::vector<uint32_t> iG(idxG.begin()+base, idxG.begin()+base+CUPHY_PRACH_RX_NUM_PREAMBLE);
        const std::vector<uint32_t> iI(idxI.begin()+base, idxI.begin()+base+CUPHY_PRACH_RX_NUM_PREAMBLE);
        const std::vector<float>    wG(pwrG.begin()+base, pwrG.begin()+base+CUPHY_PRACH_RX_NUM_PREAMBLE);
        const std::vector<float>    wI(pwrI.begin()+base, pwrI.begin()+base+CUPHY_PRACH_RX_NUM_PREAMBLE);
        EXPECT_EQ(detectionMap(numG[o], iG, wG), detectionMap(numI[o], iI, wI))
            << "occasion " << o << " preamble powers depend on request order";
    }

    EXPECT_EQ(CUPHY_STATUS_SUCCESS, cuphyDestroyPrachRx(hndl));
}

// The graph path refreshes the per-size front-end nodes (base offset, occasion count, grid, enable
// state) inside cuphyPrachUpdateGraph. Those depend on batch *composition*, not just occasion
// count, and production runs graph mode (phyprach_aggr.cpp sets PRACH_PROC_MODE_WITH_GRAPH when
// enable_ul_cuphy_graphs is on).
//
// This drives two consecutive slots at the SAME nOccaProc but different transform sizes: slot A is
// one Nfft=256 occasion, slot B is one Nfft=1024 occasion. Each must match the same occasion run in
// stream mode. Gating the node refresh on the occasion count leaves slot B's node disabled and slot
// A's node enabled over an occasion its Nfft guard rejects, so slot B's PDP is never written and
// prach_search_pdp reports the previous slot's detections.
TEST(PublicApiSuite, GraphMode_CompositionChangeAtConstantOccasionCount)
{
    (void)cudaGetLastError();

    PrachApiHarness h;
    ASSERT_TRUE(h.build());

    cuphyPrachRxHndl_t hndl = nullptr;
    ASSERT_EQ(CUPHY_STATUS_SUCCESS, cuphyCreatePrachRx(&hndl, &h.statPrms));

    // One occasion per slot; `which` selects the static occasion (0,1 -> Nfft 256; 2,3 -> 1024).
    struct Result { uint32_t num; float rssi; float interf;
                    std::vector<float> pwr; std::vector<uint32_t> idx; };
    auto runSingle = [&](int which, uint64_t procMode, Result& out) -> bool {
        h.occaDyn[0].occaPrmStatIdx = static_cast<uint16_t>(which);
        h.occaDyn[0].occaPrmDynIdx  = 0;
        h.occaDyn[0].force_thr0     = 0.0f;
        h.occaDyn[0].nUplinkStreams = 1;
        h.dynPrms.nOccaProc    = 1;
        h.dynPrms.procModeBmsk = procMode;

        out.pwr.assign(CUPHY_PRACH_RX_NUM_PREAMBLE, 0.f);
        out.idx.assign(CUPHY_PRACH_RX_NUM_PREAMBLE, 0u);
        if(cudaMemset(h.d_num, 0, sizeof(uint32_t))        != cudaSuccess ||
           cudaMemset(h.d_rssi, 0, sizeof(float))          != cudaSuccess ||
           cudaMemset(h.d_interf, 0, sizeof(float))        != cudaSuccess ||
           cudaMemset(h.d_pwr, 0, out.pwr.size()*sizeof(float)) != cudaSuccess)
        { ADD_FAILURE() << "memset failed"; return false; }

        cuphyStatus_t st = cuphySetupPrachRx(hndl, &h.dynPrms);
        if(st != CUPHY_STATUS_SUCCESS)
        { ADD_FAILURE() << "setup failed: " << cuphyGetErrorString(st); return false; }
        st = cuphyRunPrachRx(hndl);
        if(st != CUPHY_STATUS_SUCCESS)
        { ADD_FAILURE() << "run failed: " << cuphyGetErrorString(st); return false; }
        if(cudaStreamSynchronize(0) != cudaSuccess) { ADD_FAILURE() << "sync failed"; return false; }

        if(cudaMemcpy(&out.num,    h.d_num,    sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
           cudaMemcpy(&out.rssi,   h.d_rssi,   sizeof(float),    cudaMemcpyDeviceToHost) != cudaSuccess ||
           cudaMemcpy(&out.interf, h.d_interf, sizeof(float),    cudaMemcpyDeviceToHost) != cudaSuccess ||
           cudaMemcpy(out.pwr.data(), h.d_pwr, out.pwr.size()*sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
           cudaMemcpy(out.idx.data(), h.d_idx, out.idx.size()*sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess)
        { ADD_FAILURE() << "readback failed"; return false; }
        return true;
    };

    // Graph mode FIRST, 256 then 1024 at the same nOccaProc. Order matters: each occasion keeps its
    // own persistent workspace, so taking the stream reference first would leave a correct PDP in
    // occasion 2's workspace for a non-refreshed graph node to re-read, hiding the failure.
    Result g256{}, g1024{};
    ASSERT_TRUE(runSingle(0, PRACH_PROC_MODE_WITH_GRAPH, g256));
    ASSERT_TRUE(runSingle(2, PRACH_PROC_MODE_WITH_GRAPH, g1024));

    // Stream-mode references for the same two occasions.
    Result r256{}, r1024{};
    ASSERT_TRUE(runSingle(0, PRACH_PROC_MODE_NO_GRAPH, r256));
    ASSERT_TRUE(runSingle(2, PRACH_PROC_MODE_NO_GRAPH, r1024));

    // interference is 10*log10 of the noise-power sum over d_pdp, so unlike prmbPowerEstimates
    // (written only for detected preambles) it reflects the front-end output even when nothing
    // crosses the threshold. It is what distinguishes a freshly computed PDP from a stale one, so
    // the test is only meaningful if it is a real value and differs between the two sizes.
    ASSERT_TRUE(std::isfinite(r256.interf))  << "Nfft=256 reference interference is not finite";
    ASSERT_TRUE(std::isfinite(r1024.interf)) << "Nfft=1024 reference interference is not finite";
    ASSERT_GT(r256.interf,  -100.0f) << "Nfft=256 reference PDP is degenerate; test would be vacuous";
    ASSERT_GT(r1024.interf, -100.0f) << "Nfft=1024 reference PDP is degenerate; test would be vacuous";
    ASSERT_NE(0, std::memcmp(&r256.interf, &r1024.interf, sizeof(float)))
        << "the two sizes produce identical interference; this test cannot distinguish them";

    EXPECT_EQ(0, std::memcmp(&r256.interf, &g256.interf, sizeof(float)))
        << "graph mode, Nfft=256 interference";
    EXPECT_EQ(0, std::memcmp(&r1024.interf, &g1024.interf, sizeof(float)))
        << "Nfft=1024 slot following an Nfft=256 slot at the same occasion count: interference came "
           "from a stale PDP, so the front-end node refresh did not follow the composition change";
    EXPECT_EQ(r256.num,  g256.num)  << "graph mode, Nfft=256 detection count";
    EXPECT_EQ(r1024.num, g1024.num) << "Nfft=1024 detection count after a composition change";
    EXPECT_EQ(detectionMap(r1024.num, r1024.idx, r1024.pwr),
              detectionMap(g1024.num, g1024.idx, g1024.pwr))
        << "Nfft=1024 preamble powers after a composition change";

    EXPECT_EQ(CUPHY_STATUS_SUCCESS, cuphyDestroyPrachRx(hndl));
}

TEST(GraphSuite, MultiOccasions_Update_All_Params)
{
    // Two occasions: B4 and fmt0
    PrachTestConfig cfg0{}; // B4
    cfg0.L_RA           = 139;
    cfg0.Nfft           = 256;
    cfg0.N_rep          = 1;
    cfg0.N_CS           = 1;
    cfg0.uCount         = 1;
    cfg0.N_nc           = 1;
    cfg0.N_ant          = 1;
    cfg0.mu             = 0;
    cfg0.delta_f_RA     = 15000;
    cfg0.kBar           = 2;
    cfg0.enableUlRxBf   = false;
    cfg0.nUplinkStreams = 1;
    PrachTestConfig cfg1{}; // fmt0
    cfg1.L_RA           = 839;
    cfg1.Nfft           = 1024;
    cfg1.N_rep          = 1;
    cfg1.N_CS           = 1;
    cfg1.uCount         = 1;
    cfg1.N_nc           = 1;
    cfg1.N_ant          = 1;
    cfg1.mu             = 0;
    cfg1.delta_f_RA     = 1250;
    cfg1.kBar           = 7;
    cfg1.enableUlRxBf   = false;
    cfg1.nUplinkStreams = 1;

    GraphContextTwoOcc ctx = createGraphContextForTwoOccasions(cfg0, cfg1);

    // Outputs (initial)
    GraphOutputs outs{};
    allocGraphOutputs(outs, /*maxAnt=*/ctx.maxAntenna, /*prmbCap=*/128, /*occaCap=*/2);

    // Graph
    cudaGraph_t                  graph;
    cudaGraphExec_t              graphExec;
    std::vector<cudaGraphNode_t> nodes;
    nodes.resize(PRACH_NUM_GRAPH_NODES);
    std::vector<char>  activeOcc(2, 1);
    const uint16_t     nTotCellOcca = ctx.nTotCellOcca, nMaxOccasions = ctx.nMaxOccasions, maxAntenna = ctx.maxAntenna;
    const int          max_zoneSizeExt = ctx.max_zoneSizeExt;
    const unsigned int cudaArch        = ctx.cudaArch;


    cuphyStatus_t sCreate = cuphyPrachCreateGraph(&graph, &graphExec, nodes, 0, ctx.d_dyn.addr(), ctx.d_static.addr(), ctx.h_static, outs.num, outs.idx, outs.dly, outs.pwr, outs.ant, outs.rssi, outs.interf, nTotCellOcca, nMaxOccasions, maxAntenna, max_zoneSizeExt, activeOcc, cudaArch);
    EXPECT_EQ(sCreate, CUPHY_STATUS_SUCCESS);
    EXPECT_EQ(cuphyPrachLaunchGraph(graphExec, 0), CUPHY_STATUS_SUCCESS);

    // Prepare prev state and new buffers
    PrevPtrs prev{};
    prev.nPrevOccaProc = nMaxOccasions;
    std::vector<char> prevActive(2, 1);
    auto do_update_and_launch = [&](uint16_t nOcca) {
        updateAndLaunchGraph(graphExec, nodes, ctx, outs, prev, nMaxOccasions, nOcca, maxAntenna, max_zoneSizeExt, activeOcc, prevActive);
    };
    // Prime prev by one update with no changes
    do_update_and_launch(nMaxOccasions);

    // Change nOccaProc to 1 and update
    do_update_and_launch(1);

    // Change pointers independently
    GraphOutputs outs2{};
    allocGraphOutputs(outs2, /*maxAnt=*/ctx.maxAntenna, /*prmbCap=*/128, /*occaCap=*/2);
    outs.num = outs2.num;
    do_update_and_launch(1);
    outs.rssi = outs2.rssi;
    outs.interf = outs2.interf;
    do_update_and_launch(1);

    // Toggle activeOccasions off→on on second FFT node
    activeOcc[1] = 0;
    do_update_and_launch(1);
    activeOcc[1] = 1;
    do_update_and_launch(1);

    // Launch after updates
    EXPECT_EQ(cuphyPrachLaunchGraph(graphExec, 0), CUPHY_STATUS_SUCCESS);

    // Cleanup
    cudaFree(ctx.d_rx0);
    cudaFree(ctx.d_rx1);
    freeGraphOutputs(outs);
    freeGraphOutputs(outs2);
}

TEST(GraphSuite, Update_All_Output_Pointers_And_Toggles_With_Launch)
{
    // Reuse two-occasion context
    PrachTestConfig cfg0{};
    cfg0.L_RA           = 139;
    cfg0.Nfft           = 256;
    cfg0.N_rep          = 1;
    cfg0.N_CS           = 1;
    cfg0.uCount         = 1;
    cfg0.N_nc           = 1;
    cfg0.N_ant          = 1;
    cfg0.mu             = 0;
    cfg0.delta_f_RA     = 15000;
    cfg0.kBar           = 2;
    cfg0.enableUlRxBf   = false;
    cfg0.nUplinkStreams = 1;
    PrachTestConfig cfg1{};
    cfg1.L_RA              = 839;
    cfg1.Nfft              = 1024;
    cfg1.N_rep             = 1;
    cfg1.N_CS              = 1;
    cfg1.uCount            = 1;
    cfg1.N_nc              = 1;
    cfg1.N_ant             = 1;
    cfg1.mu                = 0;
    cfg1.delta_f_RA        = 1250;
    cfg1.kBar              = 7;
    cfg1.enableUlRxBf      = false;
    cfg1.nUplinkStreams    = 1;
    GraphContextTwoOcc ctx = createGraphContextForTwoOccasions(cfg0, cfg1);

    // Outputs
    GraphOutputs outs{};
    allocGraphOutputs(outs, /*maxAnt=*/2);

    // Graph
    cudaGraph_t                  graph;
    cudaGraphExec_t              graphExec;
    std::vector<cudaGraphNode_t> nodes;
    nodes.resize(PRACH_NUM_GRAPH_NODES);
    std::vector<char>  activeOcc(2, 1), prevActive(2, 1);
    const uint16_t     nTotCellOcca = ctx.nTotCellOcca, nMaxOccasions = ctx.nMaxOccasions, maxAntenna = ctx.maxAntenna;
    const int          max_zoneSizeExt = ctx.max_zoneSizeExt;
    const unsigned int cudaArch        = ctx.cudaArch;


    ASSERT_EQ(cuphyPrachCreateGraph(&graph, &graphExec, nodes, 0, ctx.d_dyn.addr(), ctx.d_static.addr(), ctx.h_static, outs.num, outs.idx, outs.dly, outs.pwr, outs.ant, outs.rssi, outs.interf, nTotCellOcca, nMaxOccasions, maxAntenna, max_zoneSizeExt, activeOcc, cudaArch), CUPHY_STATUS_SUCCESS);
    ASSERT_EQ(cuphyPrachLaunchGraph(graphExec, 0), CUPHY_STATUS_SUCCESS);

    // Prepare prev state holders (as API requires references)
    PrevPtrs prev{};
    prev.nPrevOccaProc = nMaxOccasions;

    // Helper lambda to update and launch
    auto do_update_and_launch = [&](uint16_t nOcca) {
        updateAndLaunchGraph(graphExec, nodes, ctx, outs, prev, nMaxOccasions, nOcca, maxAntenna, max_zoneSizeExt, activeOcc, prevActive);
    };

    // nOccaProc 2 -> 1 -> 2
    do_update_and_launch(1);
    do_update_and_launch(2);

    // Change each output pointer independently, then launch
    GraphOutputs outs2{};
    allocGraphOutputs(outs2, /*maxAnt=*/2);
    outs.num = outs2.num; do_update_and_launch(2);
    outs.idx = outs2.idx; do_update_and_launch(2);
    outs.dly = outs2.dly; do_update_and_launch(2);
    outs.pwr = outs2.pwr; do_update_and_launch(2);
    outs.ant = outs2.ant; do_update_and_launch(2);
    outs.rssi = outs2.rssi; do_update_and_launch(2);
    outs.interf = outs2.interf; do_update_and_launch(2);

    // Toggle activeOcc for both nodes off→on
    activeOcc[0] = 0;
    do_update_and_launch(2);
    activeOcc[0] = 1;
    do_update_and_launch(2);
    activeOcc[1] = 0;
    do_update_and_launch(2);
    activeOcc[1] = 1;
    do_update_and_launch(2);

    // Cleanup
    freeGraphOutputs(outs);
    freeGraphOutputs(outs2);
}

TEST(NonGraphSuite, Fmt0_NcsZero_Succeeds)
{
    PrachTestConfig cfg{};
    cfg.L_RA           = 839;
    cfg.Nfft           = 1024;
    cfg.N_rep          = 1;
    cfg.N_CS           = 0;
    cfg.uCount         = UCOUNT_ONE_ZONE_PER_ROOT;   // nZonePerU == 1 here; see requiredUCount()
    cfg.N_nc           = 1;
    cfg.N_ant          = 1;
    cfg.mu             = 0;
    cfg.delta_f_RA     = 1250;
    cfg.kBar           = 7;
    cfg.enableUlRxBf   = false;
    cfg.nUplinkStreams = 1;
    cuphyStatus_t s    = runSingleOccasionStatus(cfg, /*onesSignal=*/false);
    EXPECT_EQ(s, CUPHY_STATUS_SUCCESS);
}

TEST(GraphNegSuite, Create_InvalidZoneSize_Throws)
{
    PrachTestConfig cfg{};
    cfg.L_RA                  = 139;
    cfg.Nfft                  = 256;
    cfg.N_rep                 = 1;
    cfg.N_CS                  = 1;
    cfg.uCount                = 1;
    cfg.N_nc                  = 1;
    cfg.N_ant                 = 1;
    cfg.mu                    = 0;
    cfg.delta_f_RA            = 15000;
    cfg.kBar                  = 2;
    cfg.enableUlRxBf          = false;
    cfg.nUplinkStreams        = 1;
    GraphContextSingleOcc ctx = createGraphContextSingleOcc(cfg);

    GraphOutputs outs{};
    allocGraphOutputs(outs, /*maxAnt=*/1);
    std::vector<cudaGraphNode_t> nodes;
    nodes.resize(PRACH_NUM_GRAPH_NODES);
    std::vector<char> activeOcc(1, 1);

    uint16_t nMaxOccasions = 1;

    // Expect exception (or error) when max_zoneSizeExt == 0
    cudaGraph_t*     nullGraphValidPtr = new cudaGraph_t; // valid storage, but we'll still throw due to zoneSize
    cudaGraphExec_t* nullExecValidPtr  = new cudaGraphExec_t;
    EXPECT_ANY_THROW({
        (void)cuphyPrachCreateGraph(nullGraphValidPtr, nullExecValidPtr, nodes, 0, ctx.d_dyn.addr(), ctx.d_static.addr(), &ctx.h_static, outs.num, outs.idx, outs.dly, outs.pwr, outs.ant, outs.rssi, outs.interf,
                                    /*nTotCellOcca=*/1,
                                    /*nMaxOccasions=*/1,
                                    ctx.maxAntenna,
                                    /*max_zoneSizeExt=*/0,
                                    activeOcc,
                                    ctx.cudaArch);
    });
    delete nullGraphValidPtr;
    delete nullExecValidPtr;
    freeGraphOutputs(outs);
    cudaFree(ctx.d_rx);
}

TEST(GraphNegSuite, Create_NullGraphPtr_Throws)
{
    PrachTestConfig cfg{};
    cfg.L_RA                  = 139;
    cfg.Nfft                  = 256;
    cfg.N_rep                 = 1;
    cfg.N_CS                  = 1;
    cfg.uCount                = 1;
    cfg.N_nc                  = 1;
    cfg.N_ant                 = 1;
    cfg.mu                    = 0;
    cfg.delta_f_RA            = 15000;
    cfg.kBar                  = 2;
    cfg.enableUlRxBf          = false;
    cfg.nUplinkStreams        = 1;
    GraphContextSingleOcc ctx = createGraphContextSingleOcc(cfg);

    GraphOutputs outs{};
    allocGraphOutputs(outs, /*maxAnt=*/1);
    std::vector<cudaGraphNode_t> nodes;
    nodes.resize(PRACH_NUM_GRAPH_NODES);
    std::vector<char> activeOcc(1, 1);

    uint16_t nMaxOccasions = 1;

    // Pass nullptr for graph and graphExec to force cudaGraphCreate failure path
    EXPECT_ANY_THROW({
        (void)cuphyPrachCreateGraph(/*graph=*/nullptr, /*graphExec=*/nullptr, nodes, 0, ctx.d_dyn.addr(), ctx.d_static.addr(), &ctx.h_static, outs.num, outs.idx, outs.dly, outs.pwr, outs.ant, outs.rssi, outs.interf,
                                    /*nTotCellOcca=*/1,
                                    /*nMaxOccasions=*/1,
                                    ctx.maxAntenna,
                                    ctx.max_zoneSizeExt,
                                    activeOcc,
                                    ctx.cudaArch);
    });
    freeGraphOutputs(outs);
    cudaFree(ctx.d_rx);
}

TEST(GraphNegSuite, Create_ZeroOccasions_HitsAddKernelNodeError)
{
    // Exercise cudaGraphAddKernelNode error path by passing nTotCellOcca=0 (invalid grid)
    PrachTestConfig cfg{};
    cfg.L_RA                  = 139;
    cfg.Nfft                  = 256;
    cfg.N_rep                 = 1;
    cfg.N_CS                  = 1;
    cfg.uCount                = 1;
    cfg.N_nc                  = 1;
    cfg.N_ant                 = 1;
    cfg.mu                    = 0;
    cfg.delta_f_RA            = 15000;
    cfg.kBar                  = 2;
    cfg.enableUlRxBf          = false;
    cfg.nUplinkStreams        = 1;
    GraphContextSingleOcc ctx = createGraphContextSingleOcc(cfg);

    GraphOutputs outs{};
    allocGraphOutputs(outs, /*maxAnt=*/1);
    std::vector<cudaGraphNode_t> nodes;
    nodes.resize(PRACH_NUM_GRAPH_NODES);
    std::vector<char> activeOcc(1, 1);

    uint16_t nMaxOccasions = 1;

    EXPECT_ANY_THROW({
        cudaGraph_t     graph;
        cudaGraphExec_t exec;
        (void)cuphyPrachCreateGraph(&graph, &exec, nodes, 0, ctx.d_dyn.addr(), ctx.d_static.addr(), &ctx.h_static, outs.num, outs.idx, outs.dly, outs.pwr, outs.ant, outs.rssi, outs.interf,
                                    /*nTotCellOcca=*/0,
                                    /*nMaxOccasions=*/1,
                                    ctx.maxAntenna,
                                    ctx.max_zoneSizeExt,
                                    activeOcc,
                                    ctx.cudaArch);
    });

    freeGraphOutputs(outs);
    cudaFree(ctx.d_rx);
}

TEST(GraphSuite, SingleOcc_NcsZero_Create_Launch)
{
    // Cover graph path with N_CS=0 (edge sizing)
    PrachTestConfig cfg{};
    cfg.L_RA           = 839;
    cfg.Nfft           = 1024;
    cfg.N_rep          = 1;
    cfg.N_CS           = 0;
    cfg.uCount         = UCOUNT_ONE_ZONE_PER_ROOT;   // nZonePerU == 1 here; see requiredUCount()
    cfg.N_nc           = 1;
    cfg.N_ant          = 1;
    cfg.mu             = 0;
    cfg.delta_f_RA     = 1250;
    cfg.kBar           = 7;
    cfg.enableUlRxBf   = false;
    cfg.nUplinkStreams = 1;

    GraphContextSingleOcc ctx = createGraphContextSingleOcc(cfg);
    GraphOutputs          outs{};
    allocGraphOutputs(outs, /*maxAnt=*/ctx.maxAntenna, /*prmbCap=*/64, /*occaCap=*/1);

    cudaGraph_t                  graph;
    cudaGraphExec_t              exec;
    std::vector<cudaGraphNode_t> nodes;
    nodes.resize(PRACH_NUM_GRAPH_NODES);
    std::vector<char> activeOcc(1, 1);


    ASSERT_EQ(cuphyPrachCreateGraph(&graph,
                                    &exec,
                                    nodes,
                                    0,
                                    ctx.d_dyn.addr(),
                                    ctx.d_static.addr(),
                                    &ctx.h_static,
                                    outs.num,
                                    outs.idx,
                                    outs.dly,
                                    outs.pwr,
                                    outs.ant,
                                    outs.rssi,
                                    outs.interf,
                                    ctx.nTotCellOcca,
                                    ctx.nMaxOccasions,
                                    ctx.maxAntenna,
                                    ctx.max_zoneSizeExt,
                                    activeOcc,
                                    ctx.cudaArch),
              CUPHY_STATUS_SUCCESS);
    ASSERT_EQ(cuphyPrachLaunchGraph(exec, 0), CUPHY_STATUS_SUCCESS);

    freeGraphOutputs(outs);
    cudaFree(ctx.d_rx);
}

TEST(DetectSuite, DISABLED_OnesSignal_Detection_B4_And_FMT0_With_BF)
{
    // First run: B4 (L_RA=139, Nfft=256), no BF
    {
        PrachTestConfig cfg{};
        cfg.L_RA           = 139;
        cfg.Nfft           = 256;
        cfg.N_rep          = 1;
        cfg.N_CS           = 1;
        cfg.uCount         = 1;
        cfg.N_nc           = 1;
        cfg.N_ant          = 1;
        cfg.mu             = 0;
        cfg.delta_f_RA     = 15000;
        cfg.kBar           = 2;
        cfg.enableUlRxBf   = false;
        cfg.nUplinkStreams = 1;

        uint32_t numDetected = 0;
        float    rssiDb      = 0.0f;
        float    interfDb    = 0.0f;
        runSingleOccasionTest(cfg, /*onesSignal=*/true, numDetected, rssiDb, interfDb);

        EXPECT_GE(numDetected, 1u);
        EXPECT_GT(rssiDb, -100.0f);
    }

    // Second run: Format 0 (L_RA=839, Nfft=1024), enable UL Rx BF path
    {
        PrachTestConfig cfg{};
        cfg.L_RA           = 839;
        cfg.Nfft           = 1024;
        cfg.N_rep          = 1;
        cfg.N_CS           = 1; // simplify zone search
        cfg.uCount         = 1;
        cfg.N_nc           = 1;
        cfg.N_ant          = 2; // >1 to exercise antenna reductions
        cfg.mu             = 0;
        cfg.delta_f_RA     = 1250; // 1.25 kHz
        cfg.kBar           = 7;    // per kBar table for L_RA=839, delta_f=15kHz
        cfg.enableUlRxBf   = true;
        cfg.nUplinkStreams = 1; // effective antenna count changes in kernels

        uint32_t numDetected = 0;
        float    rssiDb      = 0.0f;
        float    interfDb    = 0.0f;
        runSingleOccasionTest(cfg, /*onesSignal=*/true, numDetected, rssiDb, interfDb);

        EXPECT_GE(numDetected, 1u);
        EXPECT_GT(rssiDb, -100.0f);
    }
}

#ifdef USE_CUFFTDX
TEST(NonGraphSuite, Cufftdx_InvalidFftLaunchConfig_TriggersCudaLaunchKernelError)
{
    // Force the cuFFTDx cudaLaunchKernel() call to fail with a clean runtime error by
    // constructing an invalid launch configuration (gridDim.x == 0).
    // This should exercise the CUPHY_STATUS_INTERNAL_ERROR branch in the USE_CUFFTDX path.
    PrachTestConfig cfg{};
    cfg.L_RA           = 139;
    cfg.Nfft           = 256;
    cfg.N_rep          = 1;
    cfg.N_CS           = 1;
    cfg.uCount         = 1;
    cfg.N_nc           = 0; // makes FFT gridDim.x == N_ant * uCount * N_nc == 0
    cfg.N_ant          = 1;
    cfg.mu             = 0;
    cfg.delta_f_RA     = 15000;
    cfg.kBar           = 2;
    cfg.enableUlRxBf   = false;
    cfg.nUplinkStreams = 1;

    const unsigned int cudaArch = getCudaArch();
    const cuphyStatus_t status  = runSingleOccasionStatusArch(cfg, /*onesSignal=*/false, cudaArch);
    EXPECT_EQ(status, CUPHY_STATUS_INTERNAL_ERROR);

    // Clear CUDA "last error" so subsequent tests don't observe a stale launch failure.
    (void)cudaGetLastError();
}
#endif

int main(int argc, char* argv[])
{
    // Initialize Google Test
    ::testing::InitGoogleTest(&argc, argv);

    // Run all tests
    int result = RUN_ALL_TESTS();

    return result;
}
