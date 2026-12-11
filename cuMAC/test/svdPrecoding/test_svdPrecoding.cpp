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
#include "4T4R/svdPrecoding.cuh"

namespace
{

// fp32 batched Jacobi SVD with maxSweeps=15: reconstruction and unitarity
// residuals stay well below this bound for the tiny (<= 4x4) matrices used
// here.
constexpr float kSvdTol = 1e-4f;

// Fail fast on any CUDA error, matching the convention used by the other
// cuMAC test suites. Only usable from void-returning scopes.
#define CU_OK(expr) ASSERT_EQ((expr), cudaSuccess)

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
// Scenario owns one batched-SVD problem: nChanMat column-major M x N
// channel matrices. The module derives M and N from (dlSchInd, nUeAnt,
// nBsAnt): DL -> M = nUeAnt, N = nBsAnt; UL -> M = nBsAnt, N = nUeAnt.
//
// There is no CPU oracle on disk, but the SVD factorization itself is a
// first-principles oracle: with econ = 0 the outputs must satisfy
// H = U * diag(S) * V^H per batch element, U and V must be unitary, and
// the singular values must be non-negative (sorted descending by the
// solver default). Every run scenario asserts all of these.
//
// The solver's per-element convergence flags (devInfo) are NOT asserted
// directly: svdPrecoding keeps that buffer as a private member
// (svdPrecoding.cuh:64) with no accessor, so a test cannot read it without a
// production change. Non-convergence is still caught, indirectly but
// unambiguously, by the reconstruction residual: a batch element the Jacobi
// sweeps failed to converge cannot satisfy
// || U * diag(S) * V^H - H ||_F <= kSvdTol.
struct Scenario
{
    uint8_t  dlSchInd  = 1;
    uint8_t  nUeAnt    = 2;
    uint8_t  nBsAnt    = 4;
    uint16_t nActiveUe = 1;
    uint16_t nPrbGrp   = 1;

    std::vector<cuComplex> chan;   // [nChanMat * M * N] column-major batches

    int rows() const { return dlSchInd == 1 ? nUeAnt : nBsAnt; }
    int cols() const { return dlSchInd == 1 ? nBsAnt : nUeAnt; }
    int minDim() const { return std::min(rows(), cols()); }
    int batch() const { return static_cast<int>(nActiveUe) * nPrbGrp; }

    // Deterministic, well-separated entries so every batch element gets a
    // distinct full-rank matrix.
    void fillChannelDense()
    {
        const int m = rows(), n = cols(), b = batch();
        chan.resize(static_cast<size_t>(b) * m * n);
        for (int k = 0; k < b; ++k) {
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < m; ++i) {
                    const float phase = 0.19f * static_cast<float>(i + 3 * j + 5 * k)
                                      + 0.31f * static_cast<float>(k);
                    chan[static_cast<size_t>(k) * m * n + static_cast<size_t>(j) * m + i] =
                        {std::cos(phase) + 0.1f * static_cast<float>(i == j),
                         0.7f * std::sin(phase)};
                }
            }
        }
    }

    // Diagonal-dominant real matrix with known singular values: row i is
    // sigma_i * e_i, so S must equal the seeded sigmas (descending).
    void fillChannelKnownSigma(const std::vector<float>& sigmas)
    {
        const int m = rows(), n = cols(), b = batch();
        chan.assign(static_cast<size_t>(b) * m * n, {0.0f, 0.0f});
        for (int k = 0; k < b; ++k) {
            for (int i = 0; i < m && i < n; ++i) {
                chan[static_cast<size_t>(k) * m * n + static_cast<size_t>(i) * m + i] =
                    {sigmas[i], 0.0f};
            }
        }
    }
};

struct SvdResult
{
    std::vector<float>     S;  // [batch * minDim]
    std::vector<cuComplex> U;  // [batch * M * M]
    std::vector<cuComplex> V;  // [batch * N * N]
};

// ---------------------------------------------------------------------
class SvdPrecodingTest : public ::testing::Test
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

    // Build the caller-owned device buffers (channel in, sinVal/detMat/prdMat
    // out) and the prms that point at them. The solver's workspace and devInfo
    // buffers are owned privately by the module and allocated in its setup().
    struct DeviceProblem
    {
        device_ptr dChan, dS, dU, dV;
        cumac::cumacCellGrpPrms prms{};
    };

    DeviceProblem makeProblem(Scenario& s)
    {
        DeviceProblem p;
        const int m = s.rows(), n = s.cols(), b = s.batch();

        p.dChan = alloc_and_copy(s.chan);
        std::vector<float> sInit(static_cast<size_t>(b) * s.minDim(), -1.0f);
        p.dS = alloc_and_copy(sInit);
        std::vector<cuComplex> uInit(static_cast<size_t>(b) * m * m, {0.0f, 0.0f});
        p.dU = alloc_and_copy(uInit);
        std::vector<cuComplex> vInit(static_cast<size_t>(b) * n * n, {0.0f, 0.0f});
        p.dV = alloc_and_copy(vInit);

        std::memset(&p.prms, 0, sizeof(p.prms));
        p.prms.dlSchInd          = s.dlSchInd;
        p.prms.nUeAnt            = s.nUeAnt;
        p.prms.nBsAnt            = s.nBsAnt;
        p.prms.nActiveUe         = s.nActiveUe;
        p.prms.nPrbGrp           = s.nPrbGrp;
        p.prms.estH_fr_actUe_prd = static_cast<cuComplex*>(p.dChan.get());
        p.prms.sinVal_actUe      = static_cast<float*>(p.dS.get());
        p.prms.detMat_actUe      = static_cast<cuComplex*>(p.dU.get());
        p.prms.prdMat_actUe      = static_cast<cuComplex*>(p.dV.get());
        return p;
    }

    SvdResult collect(DeviceProblem& p, const Scenario& s)
    {
        if (cudaDeviceSynchronize() != cudaSuccess) {
            ADD_FAILURE() << "cudaDeviceSynchronize failed before collect";
        }
        if (cudaGetLastError() != cudaSuccess) {
            ADD_FAILURE() << "sticky CUDA error pending before collect";
        }
        SvdResult r;
        r.S = copy_back<float>(p.dS, static_cast<size_t>(s.batch()) * s.minDim());
        r.U = copy_back<cuComplex>(p.dU, static_cast<size_t>(s.batch()) * s.rows() * s.rows());
        r.V = copy_back<cuComplex>(p.dV, static_cast<size_t>(s.batch()) * s.cols() * s.cols());
        return r;
    }

    // First-principles SVD checks for one batch element k:
    // reconstruction, unitarity of U and V, singular-value sanity.
    void expectValidSvd(const Scenario& s, const SvdResult& r, int k,
                        const std::string& name)
    {
        const int m = s.rows(), n = s.cols(), md = s.minDim();
        const cuComplex* H = s.chan.data() + static_cast<size_t>(k) * m * n;
        const cuComplex* U = r.U.data() + static_cast<size_t>(k) * m * m;
        const cuComplex* V = r.V.data() + static_cast<size_t>(k) * n * n;
        const float*     S = r.S.data() + static_cast<size_t>(k) * md;

        for (int i = 0; i < md; ++i) {
            EXPECT_GE(S[i], 0.0f) << name << ": negative singular value, batch " << k;
            if (i + 1 < md) {
                EXPECT_GE(S[i], S[i + 1] - 1e-5f)
                    << name << ": singular values not descending, batch " << k;
            }
        }

        // || H - U * diag(S) * V^H ||_F
        float diffSq = 0.0f, refSq = 0.0f;
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < m; ++i) {
                cuComplex rec = {0.0f, 0.0f};
                for (int t = 0; t < md; ++t) {
                    const cuComplex u = U[static_cast<size_t>(t) * m + i];
                    const cuComplex v = V[static_cast<size_t>(t) * n + j];
                    // u * S[t] * conj(v)
                    rec.x += S[t] * (u.x * v.x + u.y * v.y);
                    rec.y += S[t] * (u.y * v.x - u.x * v.y);
                }
                const cuComplex h = H[static_cast<size_t>(j) * m + i];
                diffSq += (h.x - rec.x) * (h.x - rec.x) + (h.y - rec.y) * (h.y - rec.y);
                refSq  += h.x * h.x + h.y * h.y;
            }
        }
        EXPECT_LE(std::sqrt(diffSq), kSvdTol * (1.0f + std::sqrt(refSq)))
            << name << ": ||U*diag(S)*V^H - H||_F too large, batch " << k;

        expectUnitary(U, m, name + ": U", k);
        expectUnitary(V, n, name + ": V", k);
    }

    void expectUnitary(const cuComplex* A, int dim, const std::string& what, int k)
    {
        for (int c1 = 0; c1 < dim; ++c1) {
            for (int c2 = 0; c2 < dim; ++c2) {
                cuComplex dot = {0.0f, 0.0f};
                for (int i = 0; i < dim; ++i) {
                    const cuComplex a = A[static_cast<size_t>(c1) * dim + i];
                    const cuComplex b = A[static_cast<size_t>(c2) * dim + i];
                    // conj(a) * b
                    dot.x += a.x * b.x + a.y * b.y;
                    dot.y += a.x * b.y - a.y * b.x;
                }
                const float expected = (c1 == c2) ? 1.0f : 0.0f;
                EXPECT_NEAR(dot.x, expected, kSvdTol)
                    << what << "^H * " << what << " not identity at (" << c1 << "," << c2
                    << "), batch " << k;
                EXPECT_NEAR(dot.y, 0.0f, kSvdTol)
                    << what << "^H * " << what << " not identity at (" << c1 << "," << c2
                    << "), batch " << k;
            }
        }
    }

    // Full lifecycle: ctor -> setup -> run -> checks -> destroy -> dtor.
    void runLifecycle(Scenario& s, const std::string& name)
    {
        DeviceProblem p = makeProblem(s);
        {
            cumac::svdPrecoding obj(&p.prms);
            obj.setup(&p.prms, stream);
            CU_OK(cudaStreamSynchronize(stream));
            CU_OK(cudaGetLastError());
            obj.run(&p.prms);
            CU_OK(cudaDeviceSynchronize());
            CU_OK(cudaGetLastError());

            SvdResult r = collect(p, s);
            for (int k = 0; k < s.batch(); ++k) {
                expectValidSvd(s, r, k, name);
            }

            obj.destroy();
            CU_OK(cudaGetLastError());
        }
        CU_OK(cudaDeviceSynchronize());
    }
};

// =====================================================================
// DL / UL dispatch through the full lifecycle
// =====================================================================

TEST_F(SvdPrecodingTest, DlSetupRunDestroy)
{
    Scenario s;                       // DL: M = nUeAnt = 2, N = nBsAnt = 4
    s.fillChannelDense();
    runLifecycle(s, "DlSetupRunDestroy");
}

TEST_F(SvdPrecodingTest, UlSetupRunDestroy)
{
    Scenario s;
    s.dlSchInd = 0;                   // UL: M = nBsAnt = 4, N = nUeAnt = 2
    s.fillChannelDense();
    runLifecycle(s, "UlSetupRunDestroy");
}

// =====================================================================
// Known-spectrum correctness: H = diag(3, 1) embedded in 2 x 4 has exactly
// those singular values.
// =====================================================================

TEST_F(SvdPrecodingTest, DlKnownSingularValues)
{
    Scenario s;
    const std::vector<float> sigmas = {3.0f, 1.0f};
    s.fillChannelKnownSigma(sigmas);

    DeviceProblem p = makeProblem(s);
    {
        cumac::svdPrecoding obj(&p.prms);
        obj.setup(&p.prms, stream);
        CU_OK(cudaStreamSynchronize(stream));
        obj.run(&p.prms);

        SvdResult r = collect(p, s);
        for (int i = 0; i < s.minDim(); ++i) {
            EXPECT_NEAR(r.S[i], sigmas[i], 1e-3f)
                << "DlKnownSingularValues: singular value " << i;
        }
        expectValidSvd(s, r, 0, "DlKnownSingularValues");
        obj.destroy();
    }
}

// =====================================================================
// Batched SVD: every batch element is a distinct matrix and every one must
// factorize independently.
// =====================================================================

TEST_F(SvdPrecodingTest, DlBatchedSvd)
{
    Scenario s;
    s.nActiveUe = 4;
    s.nPrbGrp = 4;                    // nChanMat = 16
    s.fillChannelDense();
    runLifecycle(s, "DlBatchedSvd");
}

TEST_F(SvdPrecodingTest, UlBatchedSvd)
{
    Scenario s;
    s.dlSchInd = 0;
    s.nActiveUe = 4;
    s.nPrbGrp = 2;                    // nChanMat = 8
    s.fillChannelDense();
    runLifecycle(s, "UlBatchedSvd");
}

// =====================================================================
// setup() invoked twice on one instance (per-TTI re-configuration), second
// sizing differs; the second run must still produce a valid factorization.
// =====================================================================

TEST_F(SvdPrecodingTest, DlSetupTwiceRerun)
{
    Scenario s1;
    s1.fillChannelDense();
    DeviceProblem p1 = makeProblem(s1);

    Scenario s2;
    s2.nPrbGrp = 2;                   // nChanMat 1 -> 2 between setups
    s2.fillChannelDense();
    DeviceProblem p2 = makeProblem(s2);

    {
        cumac::svdPrecoding obj(&p1.prms);
        obj.setup(&p1.prms, stream);
        CU_OK(cudaStreamSynchronize(stream));
        obj.run(&p1.prms);
        SvdResult r1 = collect(p1, s1);
        expectValidSvd(s1, r1, 0, "DlSetupTwiceRerun(first)");

        obj.setup(&p2.prms, stream);
        CU_OK(cudaStreamSynchronize(stream));
        obj.run(&p2.prms);
        SvdResult r2 = collect(p2, s2);
        for (int k = 0; k < s2.batch(); ++k) {
            expectValidSvd(s2, r2, k, "DlSetupTwiceRerun(second)");
        }

        obj.destroy();
        CU_OK(cudaGetLastError());
    }
}

// =====================================================================
// Square matrices (nUeAnt == nBsAnt): min(M, N) == M == N, full-size U/V.
// =====================================================================

TEST_F(SvdPrecodingTest, DlSquareMatrix)
{
    Scenario s;
    s.nUeAnt = 4;                     // M = N = 4
    s.fillChannelDense();
    runLifecycle(s, "DlSquareMatrix");
}

}  // namespace

// =====================================================================

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    const int rc = RUN_ALL_TESTS();

    return rc;
}
