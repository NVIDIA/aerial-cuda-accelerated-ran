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

#ifndef CUPHY_ML_BFW_MODEL_INCLUDE_PHYSICS_WMMSE_PHYS_SHARED_H_INCLUDED_
#define CUPHY_ML_BFW_MODEL_INCLUDE_PHYSICS_WMMSE_PHYS_SHARED_H_INCLUDED_

// (2) Sample shared header for the WMMSE "physics" V-solve layer
// (WMMSEPhysicsLayer in train_method5_mi.py / WMMSEPhysicsLayerFast in
// physics_fast.py). Pins the concrete compile-time shape so the kernel
// specializes for it.
//
// Per batch sample (H complex N_ant x K, S/T complex block-diagonal K x K,
// mu real scalar):
//     SH  = S  @ H              (K x N)            H = H_c[:,:,:K]^T
//     A   = H_c^H @ SH + mu I   (N x N Hermitian PD)
//     rhs = H_c^H @ T           (N x K)
//     V   = A^{-1} rhs          (solved by complex Hermitian Cholesky)
//     V   = V / sqrt(||V||_F^2 + eps)   (global power normalization)
//
// Complex tensors use interleaved real/imag (float2). The N x N solve is a
// direct in-place Cholesky factorization A = L L^H plus forward/back
// substitution (no cuSOLVER); the output matches the PyTorch reference to
// fp32 round-off. This is the algebraic analogue of the rZF init kernel, but
// the solved system is the N_ant x N_ant primal system (vs K x K for rZF).

namespace ml_bfw_1 {
namespace samples {
namespace wmmse_phys {

// Config point, keyed on (bucket K, per-UE rank D) exactly as AuxCfg is.
//
// BUCKET_K is the K EXTENT the kernel materializes -- the K x K Cholesky, the
// Q/Z shared scratch, the WMMA tiles -- not necessarily the caller's true stream
// count. A problem smaller than its bucket is presented zero-padded up to it,
// with one phys-specific twist: the padded Sinv diagonal must be IDENTITY, not
// zero, or M = S^-1 + Q/mu is singular on the padded streams. See phys_resolve
// in pg_phys.cu for the full contract.
//
// kNUe is DERIVED as BUCKET_K / D, and D MUST DIVIDE BUCKET_K -- see the
// static_assert, which is load-bearing rather than defensive. The kernel's
// block-diagonal T contraction runs over b in [base, base + D) with
// base = (k / D) * D and no clamp against K, because for every shipping config
// the block is contained in [0, K) by construction. Let D not divide the bucket
// and the top slot lands in a partial block: <16, 3> would put k = 15 in the
// block [15, 18), reading two float2 past the end of the K x K shared Q and of
// the global T. The fused decode has the matching hole -- Sinv_sh/Tblk_sh are
// sized kNUe * D * D, so slot 15 would have no S^-1 block at all and M's
// diagonal there would be whatever the scratch held.
//
// That is why rank 3 has no config point on these buckets (see
// kPhysRankSupported in pg_phys.cu). Serving 6x3 / 10x3 needs either a bucket
// that is a multiple of 3 -- which the 16x16 WMMA tiling does not offer -- or
// explicit orphan-slot handling in both the contraction and the fused decode.
template <int BUCKET_K, int D>
struct PhysCfg {
    static constexpr int kNAnt = 64;          //!< Antennas (matrix dimension of A).
    static constexpr int kDStreams = D;       //!< Streams per UE.
    static constexpr int kK = BUCKET_K;       //!< Stream-bucket extent.
    static constexpr int kNUe = BUCKET_K / D; //!< Derived UE slots on this bucket.
    static constexpr float kMuEps = 0.0f;     //!< Extra diagonal; zero matches torch LU.
    static constexpr float kMEps = 1e-6f;     //!< Dual-M diagonal floor.
    static constexpr float kDiagEps = 1e-12f; //!< Cholesky diagonal floor.
    static constexpr float kNormEps = 1e-10f; //!< Power-normalization floor.
    static_assert(BUCKET_K == 16 || BUCKET_K == 32, "phys buckets are 16 and 32");
    static_assert(D >= 1 && D <= 4, "per-UE rank 1..4");
    static_assert(BUCKET_K % D == 0,
                  "D must divide the bucket: the T contraction reads the whole "
                  "block [base, base+D) unclamped, and the fused decode sizes "
                  "Sinv_sh as kNUe*D*D, so a partial top block reads out of bounds");
};

// Offsets-driven canvas configuration. DMAX is only the register/shared block
// bound; true ranks and stream starts come from a per-sample prefix row.
template <int BUCKET_K, int NUE, int DMAX = 4>
struct PhysMixedCfg {
    static constexpr int kNAnt = 64;          //!< Antennas (matrix dimension of A).
    static constexpr int kDStreams = DMAX;    //!< Maximum streams per UE.
    static constexpr int kK = BUCKET_K;       //!< Stream-bucket extent.
    static constexpr int kNUe = NUE;          //!< UE slots on the mixed canvas.
    static constexpr float kMuEps = 0.0f;     //!< Extra diagonal; zero matches torch LU.
    static constexpr float kMEps = 1e-6f;     //!< Dual-M diagonal floor.
    static constexpr float kDiagEps = 1e-12f; //!< Cholesky diagonal floor.
    static constexpr float kNormEps = 1e-10f; //!< Power-normalization floor.
    static_assert(BUCKET_K == 16 || BUCKET_K == 32, "phys buckets are 16 and 32");
    static_assert(NUE >= 1 && NUE <= 16, "mixed phys canvas exceeds model capacity");
    static_assert(DMAX == 4, "mixed phys is compiled for the DMAX4 canvas");
};

// The two shipping deployment points. Spelled as aliases so their generated code
// is unchanged by the templating: PhysConfig16 still means 8 UEs x 2 streams on
// the 16 bucket, PhysConfig still means 16 UEs x 2 streams on the 32 bucket.
using PhysConfig16 = PhysCfg<16, 2>;   // L16: 8 UEs x 2 streams, 64 antennas
using PhysConfig   = PhysCfg<32, 2>;   // L32: 16 UEs x 2 streams, 64 antennas

// The rank != 2 points pg_phys.cu instantiates. Named aliases keep the dispatch
// free of angle brackets, which the preprocessor would split on the comma. D1
// keeps the correctness-floor SPB=1 launch. The production fused D4 path pairs
// two samples per CTA (SPB=2), but deliberately remains scalar FP32: TF32
// reconstruction is MI-sensitive for rank != 2.
using PhysCfg16D1 = PhysCfg<16, 1>;    // 16 UEs x 1 stream  (16x1)
using PhysCfg16D4 = PhysCfg<16, 4>;    //  4 UEs x 4 streams (4x4)
using PhysCfg32D1 = PhysCfg<32, 1>;    // 32 UE slots x 1 stream
using PhysCfg32D4 = PhysCfg<32, 4>;    //  8 UEs x 4 streams (8x4)

using PhysMixed16N4  = PhysMixedCfg<16, 4>;
using PhysMixed16N8  = PhysMixedCfg<16, 8>;
using PhysMixed16N16 = PhysMixedCfg<16, 16>;
using PhysMixed32N8  = PhysMixedCfg<32, 8>;
using PhysMixed32N16 = PhysMixedCfg<32, 16>;

using Config = PhysConfig;

}  // namespace wmmse_phys
}  // namespace samples
}  // namespace ml_bfw_1

#endif // CUPHY_ML_BFW_MODEL_INCLUDE_PHYSICS_WMMSE_PHYS_SHARED_H_INCLUDED_
