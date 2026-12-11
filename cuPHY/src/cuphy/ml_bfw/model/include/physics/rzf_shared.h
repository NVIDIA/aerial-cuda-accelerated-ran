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

#ifndef CUPHY_ML_BFW_MODEL_INCLUDE_PHYSICS_RZF_SHARED_H_INCLUDED_
#define CUPHY_ML_BFW_MODEL_INCLUDE_PHYSICS_RZF_SHARED_H_INCLUDED_

// (2) Sample shared header for the rZF (regularized Zero-Forcing) beamforming
// init. Pins the concrete compile-time shape of the e3cap NN-physics
// beamformer's `--init_mode zf` block so the kernel specializes for it.
//
// rZF (per batch sample), H complex (N_ant x K), already SNR-scaled. K below is the
// sample's TRUE stream count (sum of per-UE ranks); the kernel's compile-time kK is
// only the tuning-bucket extent it is padded up to:
//     A = H^T conj(H) + lam I        (K x K Hermitian PD)   lam = 0.5 K / ||H||_F^2
//     Y = A^{-1} H_cols              (solved with complex Hermitian Cholesky)
//     V = conj(Y)^T                  (N_ant x K)
//     V = V / (sqrt(K) * colnorm(V)); V *= sqrt(P_total / ||V||^2)
//
// Complex tensors use interleaved real/imag (float2). The K x K solve is a
// direct in-place Cholesky factorization A = L L^H plus forward/back
// substitution (no cuSOLVER); the output matches PyTorch compute_rzf_torch to
// fp32 round-off.

namespace ml_bfw_1 {
namespace samples {
namespace rzf {

// These two structs are TUNING BUCKETS keyed on kK, not config descriptors. rZF is
// rank-agnostic: the kernel reads only kNAnt, kK and the epsilons -- kNUe/kDStreams
// below exist purely to derive kK and are never read again, so do NOT infer from
// them that rZF knows about users or per-UE rank. The two buckets differ only in
// tuning (factorization path gated on `K == 32`, triangle PACK, RZF_BACK_GRP_*,
// blockDim 128 vs 256, ~9 vs ~4 CTA/SM), and a sample whose true stream count is
// below the bucket extent is served exactly by zero-padding (see rzf_chol.h).
struct RzfConfig {
    static constexpr int kNAnt = 64;              //!< Antennas (rows of V).
    static constexpr int kNUe = 16;               //!< Derivation only; not read by the kernel.
    static constexpr int kDStreams = 2;           //!< Derivation only; not read by the kernel.
    static constexpr int kK = kNUe * kDStreams;   //!< Bucket extent: 32 total streams.
    static constexpr float kPTotal = 1.0f;        //!< Total transmit power per sample.
    static constexpr float kFroEps = 1e-10f;      //!< Frobenius-norm floor (lambda).
    static constexpr float kDiagEps = 1e-12f;     //!< Cholesky diagonal floor.
    static constexpr float kNormEps = 1e-10f;     //!< Column/power norm floor.
};

// L16 tuning bucket: kK = 16 total streams, same 64 ant. Serves every K <= 16
// (8x2, 16x1, 4x4, 8ue_4r3+4r1, and any mixed-rank sum <= 16) by zero-padding.
// NB: the per-column solve in rzf_chol.h needs blockDim >= kNAnt, so the L16
// sample launches kNAnt threads (not 2*kK), see samples/cuda/rzf16/rzf16.cu.
struct RzfConfig16 {
    static constexpr int kNAnt = 64;              //!< Antennas (rows of V).
    static constexpr int kNUe = 8;                //!< Derivation only; not read by the kernel.
    static constexpr int kDStreams = 2;           //!< Derivation only; not read by the kernel.
    static constexpr int kK = kNUe * kDStreams;   //!< Bucket extent: 16 total streams.
    static constexpr float kPTotal = 1.0f;        //!< Total transmit power per sample.
    static constexpr float kFroEps = 1e-10f;      //!< Frobenius-norm floor (lambda).
    static constexpr float kDiagEps = 1e-12f;     //!< Cholesky diagonal floor.
    static constexpr float kNormEps = 1e-10f;     //!< Column/power norm floor.
};

using Config = RzfConfig;

}  // namespace rzf
}  // namespace samples
}  // namespace ml_bfw_1

#endif // CUPHY_ML_BFW_MODEL_INCLUDE_PHYSICS_RZF_SHARED_H_INCLUDED_
