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

// Positive-definite-projected inverse of the per-UE D x D auxiliary block S.
//
// WHY THIS EXISTS
//
// The solver's V-update is a Woodbury DUAL reformulation of the WMMSE primal
// solve. The dual needs S — and therefore S^-1 and the dual matrix
// M = S^-1 + Q/mu — to be positive definite, but nothing in the pipeline
// guarantees it: S is the sum of the analytic auxiliary baseline S0 and the
// trained body's residual, and the residual can nudge a block slightly
// indefinite. The primal path the reference uses is immune to this because its
// mu*I shift dominates, so the condition is invisible in a primal comparison.
//
// A plain closed-form inverse (invdet = 1/(det + tiny)) does not survive that:
// `det` is a signed quantity, so a tiny additive epsilon guards det ~ 0 only
// from above. An indefinite block gives det < 0 and flips the sign of S^-1; a
// near-singular block gives |det| ~ 0 and inflates it by ~1e12. Either way the
// dual M loses definiteness and its Cholesky produces garbage that reaches V as
// NaN. The failure is per-sample and strongly channel-dependent: it is rare on
// i.i.d. Gaussian channels (which is all the per-kernel L2 harnesses use) and
// very common on correlated, rank-deficient measured channels. That is exactly
// the Gate-1 / Gate-2 gap: Gate-1 passed every stage while `pipeline_m3`
// returned NaN for 5 of 8 probed (config, SNR) cells on measured UMa channels.
//
// The PyTorch reference driver handles this by projecting S onto the PD cone
// (eigenvalue clamp) before inverting — see `pd_floor` in
// beamforming_optimization_2/tin_backend_wood_m3.py and the `S_blocks_padded`
// construction in model/physics_fast.py. This header is the on-device
// equivalent, in closed form for D <= 2 — no eigendecomposition needed.
//
// When every eigenvalue is already above the floor the result is algebraically
// identical to the plain inverse, so this changes nothing on well-conditioned
// blocks and leaves Gate-1 numbers where they were.
#ifndef CUPHY_ML_BFW_MODEL_INCLUDE_PHYSICS_SPD_INVERSE_H_INCLUDED_
#define CUPHY_ML_BFW_MODEL_INCLUDE_PHYSICS_SPD_INVERSE_H_INCLUDED_

#include <cuda_runtime.h>

namespace ml_bfw_1 {
namespace samples {
namespace spd {

// The projection floors eigenvalues RELATIVELY, at kSpdCondFloor * ||S||_2,
// which caps cond(S) rather than |S^-1|.
//
// An absolute floor cannot work here. S = U W U^H with W = E^-1 the inverse
// MSE, so its scale swings by orders of magnitude across the SNR sweep, and at
// high SNR the gap between a well- and a poorly-served stream widens: the small
// eigenvalue is genuine, informative signal, not noise. Any fixed floor large
// enough to matter at low SNR truncates that eigenvalue at high SNR and caps
// the beamformer's achievable SINR, which shows up as an MI loss that grows
// monotonically with SNR.
//
// A relative floor is scale-invariant, so SNR scaling cannot change whether it
// binds; it only ever acts on a block whose conditioning is already beyond what
// fp32 can invert meaningfully.
//
// The floor is 1e-4, not the 1e-6 at the edge of fp32's range. A block that
// needs projecting is one the body pushed slightly indefinite, so its clamped
// direction carries no information; at 1e-6 that direction is weighted ~1e6 in
// S^-1, and fp32 rounding in the dual solve then dominates those UEs' V
// (physics local L2 up to ~1.9% vs. an FP64 reference at rank 2, SNR 0). At
// 1e-4 the same blocks agree with the reference to ~0.04%, MI moves by under
// 0.01%, and the cost is nil: it is the same comparison against a constant.
// The PyTorch parity reference (spd_rel_floor) must use the same value.
#ifndef TIN_SPD_COND_FLOOR
#define TIN_SPD_COND_FLOOR 1e-4f
#endif
static constexpr float kSpdCondFloor = TIN_SPD_COND_FLOOR;

// Absolute backstop, for a block that is identically zero and so has no scale
// to be relative to. Matches the epsilon the unguarded inverse used.
static constexpr float kSpdAbsFloor = 1e-12f;

// Inverse of the 1x1 Hermitian block [a]. A 1x1 block has no conditioning to
// cap, so positivity is the whole requirement.
__device__ __forceinline__ float spdInverse1(float a)
{
    return 1.0f / fmaxf(a, kSpdAbsFloor);
}

// Inverse of the 2x2 Hermitian block [[a, b], [conj(b), d]] (a, d real,
// b = br + i*bi), with both eigenvalues floored relatively.
//
// Writing S = t*I + M with t = (a+d)/2 and M = [[q, b], [conj(b), -q]],
// q = (a-d)/2, gives M^2 = r^2 I for r = sqrt(q^2 + |b|^2), so S's eigenvalues
// are t +/- r and any function of S stays in the span{I, M}:
//     f(S) = (f(t+r) + f(t-r))/2 * I + (f(t+r) - f(t-r))/(2r) * M
// Applying that to f(x) = 1/max(x, floor) yields the projected inverse
// directly, which is why no eigenvectors are ever formed.
__device__ __forceinline__ void spdInverse2(float a, float d, float br, float bi,
                                            float (&Ir)[2][2], float (&Ii)[2][2])
{
    const float t = 0.5f * (a + d);
    const float q = 0.5f * (a - d);
    const float r = sqrtf(q * q + br * br + bi * bi);

    const float lamHi = t + r;
    const float lamLo = t - r;
    // |t| + r is the spectral norm: max(|lamHi|, |lamLo|) without the branch.
    const float floor = fmaxf(kSpdCondFloor * (fabsf(t) + r), kSpdAbsFloor);

    const float invHi = 1.0f / fmaxf(lamHi, floor);
    const float invLo = 1.0f / fmaxf(lamLo, floor);

    const float alpha = 0.5f * (invHi + invLo);
    // r == 0 means the block is already a multiple of the identity, where the
    // M term vanishes and alpha alone is the answer.
    const float beta = (r > 1e-20f) ? 0.5f * (invHi - invLo) / r : 0.0f;

    Ir[0][0] = alpha + beta * q;   Ii[0][0] = 0.0f;
    Ir[1][1] = alpha - beta * q;   Ii[1][1] = 0.0f;
    Ir[0][1] = beta * br;          Ii[0][1] = beta * bi;
    Ir[1][0] = beta * br;          Ii[1][0] = -beta * bi;  // conj of [0][1]
}

// Sweeps for the D x D path. Cyclic Jacobi converges quadratically once the
// off-diagonal mass is small, and at D <= 4 there are only 3 or 6 pairs per
// sweep, so this bound is far above what convergence needs; the sweep loop also
// exits early as soon as a whole sweep finds nothing left to rotate.
static constexpr int kSpdJacobiSweeps = 8;

// Relative threshold below which an off-diagonal entry is treated as already
// zero. Rotating on it would only feed rounding noise into U.
static constexpr float kSpdJacobiTol = 1e-7f;

// PD-projected inverse of a general D x D Hermitian block, D <= 4.
//
// Same contract as spdInverse2 -- eigenvalues floored at kSpdCondFloor * ||S||_2,
// result algebraically equal to the plain inverse when the floor does not bind --
// but reached by diagonalizing instead of by closed form. D = 2 admits the
// span{I, M} shortcut above because M^2 is a multiple of I, which is special to
// 2x2; at D >= 3 there is no such identity, so the eigenvectors have to be formed.
//
// A Cholesky with a floored diagonal is NOT a substitute, however tempting: it
// factors some OTHER matrix than the PD projection of S when S is indefinite,
// and indefinite S is precisely the case this header exists to survive (see the
// WHY block at the top). Only an eigenvalue clamp matches the reference's
// pd_floor, so the eigenproblem is not incidental cost here.
//
// One cyclic Jacobi rotation per (p, q) pair zeroes S[p][q]. For complex
// Hermitian, the standard two-stage rotation is used: a phase that makes the
// entry real, composed with a real Jacobi angle. With e = S[p][q]/|S[p][q]| the
// embedded rotation G is the identity except
//     G[p][p] = c,      G[p][q] = -s*e,
//     G[q][p] = s*conj(e), G[q][q] = c,
// and requiring (G^H S G)[p][q] == 0 gives tan(2*theta) = 2|S[p][q]| / (Spp-Sqq).
// S <- G^H S G is applied as a row pass then a column pass over the full matrix
// rather than as per-entry closed forms: at D <= 4 the cost is irrelevant and the
// generic form is far harder to get subtly wrong.
//
// A/Ai are taken by value semantics (copied into scratch), so the caller's block
// survives the call -- pg_phys.cu reads Sr/Si again to build the Tblk pair.
template <int D>
__device__ __forceinline__ void spdInverseN(const float (&Ar)[D][D], const float (&Ai)[D][D],
                                            float (&Ir)[D][D], float (&Ii)[D][D])
{
    static_assert(D >= 1 && D <= 4, "spdInverseN covers the per-UE ranks 1..4");

    float Wr[D][D], Wi[D][D];   // working copy, driven to diagonal
    float Ur[D][D], Ui[D][D];   // accumulated eigenvectors (columns)
    #pragma unroll
    for (int i = 0; i < D; ++i)
        #pragma unroll
        for (int j = 0; j < D; ++j) {
            Wr[i][j] = Ar[i][j];  Wi[i][j] = Ai[i][j];
            Ur[i][j] = (i == j) ? 1.0f : 0.0f;
            Ui[i][j] = 0.0f;
        }

    // Scale reference for the "already zero" test. The diagonal of a Hermitian
    // matrix bounds its off-diagonal mass, so it is a sound yardstick and needs
    // no extra pass over the off-diagonals.
    float scale = 0.0f;
    #pragma unroll
    for (int i = 0; i < D; ++i) scale = fmaxf(scale, fabsf(Wr[i][i]));
    const float tol = kSpdJacobiTol * fmaxf(scale, kSpdAbsFloor);

    for (int sweep = 0; sweep < kSpdJacobiSweeps; ++sweep) {
        bool rotated = false;
        #pragma unroll
        for (int p = 0; p < D - 1; ++p) {
            #pragma unroll
            for (int q = p + 1; q < D; ++q) {
                const float apr = Wr[p][q], api = Wi[p][q];
                const float h = sqrtf(apr * apr + api * api);
                if (h <= tol) continue;
                rotated = true;

                const float er = apr / h, ei = api / h;     // e = S[p][q]/|S[p][q]|
                const float theta = 0.5f * atan2f(2.0f * h, Wr[p][p] - Wr[q][q]);
                const float c = cosf(theta), s = sinf(theta);

                // Row pass: W <- G^H W. Rows p and q only.
                //   row_p' = c*row_p + s*e*row_q
                //   row_q' = -s*conj(e)*row_p + c*row_q
                #pragma unroll
                for (int k = 0; k < D; ++k) {
                    const float pr = Wr[p][k], pi = Wi[p][k];
                    const float qr = Wr[q][k], qi = Wi[q][k];
                    // s*e * (qr + i*qi)
                    const float ser = s * (er * qr - ei * qi);
                    const float sei = s * (er * qi + ei * qr);
                    // -s*conj(e) * (pr + i*pi)
                    const float ncr = -s * (er * pr + ei * pi);
                    const float nci = -s * (er * pi - ei * pr);
                    Wr[p][k] = c * pr + ser;  Wi[p][k] = c * pi + sei;
                    Wr[q][k] = ncr + c * qr;  Wi[q][k] = nci + c * qi;
                }
                // Column pass: W <- W G. Columns p and q only.
                //   col_p' = c*col_p + s*conj(e)*col_q
                //   col_q' = -s*e*col_p + c*col_q
                #pragma unroll
                for (int k = 0; k < D; ++k) {
                    const float pr = Wr[k][p], pi = Wi[k][p];
                    const float qr = Wr[k][q], qi = Wi[k][q];
                    const float scr = s * (er * qr + ei * qi);
                    const float sci = s * (er * qi - ei * qr);
                    const float ncr = -s * (er * pr - ei * pi);
                    const float nci = -s * (er * pi + ei * pr);
                    Wr[k][p] = c * pr + scr;  Wi[k][p] = c * pi + sci;
                    Wr[k][q] = ncr + c * qr;  Wi[k][q] = nci + c * qi;
                }
                // U <- U G, the same column combination.
                #pragma unroll
                for (int k = 0; k < D; ++k) {
                    const float pr = Ur[k][p], pi = Ui[k][p];
                    const float qr = Ur[k][q], qi = Ui[k][q];
                    const float scr = s * (er * qr + ei * qi);
                    const float sci = s * (er * qi - ei * qr);
                    const float ncr = -s * (er * pr - ei * pi);
                    const float nci = -s * (er * pi + ei * pr);
                    Ur[k][p] = c * pr + scr;  Ui[k][p] = c * pi + sci;
                    Ur[k][q] = ncr + c * qr;  Ui[k][q] = nci + c * qi;
                }
            }
        }
        if (!rotated) break;
    }

    // Eigenvalues are the (real) diagonal; ||S||_2 = max |lambda|, matching the
    // (|t| + r) spectral norm spdInverse2 uses.
    float nrm = 0.0f;
    #pragma unroll
    for (int i = 0; i < D; ++i) nrm = fmaxf(nrm, fabsf(Wr[i][i]));
    const float floorv = fmaxf(kSpdCondFloor * nrm, kSpdAbsFloor);

    float invLam[D];
    #pragma unroll
    for (int i = 0; i < D; ++i) invLam[i] = 1.0f / fmaxf(Wr[i][i], floorv);

    // S^-1 = U diag(invLam) U^H, Hermitian by construction.
    #pragma unroll
    for (int i = 0; i < D; ++i) {
        #pragma unroll
        for (int j = 0; j < D; ++j) {
            float sr = 0.0f, si = 0.0f;
            #pragma unroll
            for (int k = 0; k < D; ++k) {
                const float ur = Ur[i][k], ui = Ui[i][k];
                const float vr = Ur[j][k], vi = Ui[j][k];   // conj(U[j][k]) => (vr, -vi)
                sr += invLam[k] * (ur * vr + ui * vi);
                si += invLam[k] * (ui * vr - ur * vi);
            }
            Ir[i][j] = sr;
            Ii[i][j] = si;
        }
    }
}

template <int DMAX>
__device__ __forceinline__ void spdInverseRank(int d,
                                               const float (&Sr)[DMAX][DMAX],
                                               const float (&Si)[DMAX][DMAX],
                                               float (&Ir)[DMAX][DMAX],
                                               float (&Ii)[DMAX][DMAX])
{
#pragma unroll
    for(int i = 0; i < DMAX; ++i)
#pragma unroll
        for(int j = 0; j < DMAX; ++j) { Ir[i][j] = 0.0f; Ii[i][j] = 0.0f; }
    if(d <= 1)
    {
        Ir[0][0] = spdInverse1(Sr[0][0]);
        return;
    }
    if(d == 2)
    {
        float ir[2][2], ii[2][2];
        spdInverse2(Sr[0][0], Sr[1][1], Sr[0][1], Si[0][1], ir, ii);
#pragma unroll
        for(int i = 0; i < 2; ++i)
#pragma unroll
            for(int j = 0; j < 2; ++j) { Ir[i][j] = ir[i][j]; Ii[i][j] = ii[i][j]; }
        return;
    }
    if(d == 3)
    {
        float ar[3][3], ai[3][3], ir[3][3], ii[3][3];
#pragma unroll
        for(int i = 0; i < 3; ++i)
#pragma unroll
            for(int j = 0; j < 3; ++j) { ar[i][j] = Sr[i][j]; ai[i][j] = Si[i][j]; }
        spdInverseN<3>(ar, ai, ir, ii);
#pragma unroll
        for(int i = 0; i < 3; ++i)
#pragma unroll
            for(int j = 0; j < 3; ++j) { Ir[i][j] = ir[i][j]; Ii[i][j] = ii[i][j]; }
        return;
    }
    spdInverseN<DMAX>(Sr, Si, Ir, Ii);
}

}  // namespace spd
}  // namespace samples
}  // namespace ml_bfw_1

#endif // CUPHY_ML_BFW_MODEL_INCLUDE_PHYSICS_SPD_INVERSE_H_INCLUDED_
