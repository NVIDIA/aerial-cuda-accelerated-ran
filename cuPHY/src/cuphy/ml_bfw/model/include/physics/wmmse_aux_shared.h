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

#ifndef CUPHY_ML_BFW_MODEL_INCLUDE_PHYSICS_WMMSE_AUX_SHARED_H_INCLUDED_
#define CUPHY_ML_BFW_MODEL_INCLUDE_PHYSICS_WMMSE_AUX_SHARED_H_INCLUDED_

// Sample shared header for the per-stage WMMSE auxiliary update
// (wmmse_aux_torch_fast in physics_fast.py, lines 314-379). Pins the concrete
// compile-time shape so the kernel specializes for it.
//
// Per batch sample (H complex N_ant x K, V complex N_ant x K, noise scalar):
//     HV   = H_c^T @ V_c                         (K x K)            (big GEMM)
//   for each UE u (block o=u*d, size d x d, d = streams/UE):
//     S_blk[i,j] = HV[o+i, o+j]                  (d x d)            diag block
//     R_blk      = HV[o+.] @ HV[o+.]^H + noise I (d x d, Herm PD)   row Gram
//     U          = R^{-1} S_blk                  (d x d)            Cholesky solve
//     E          = I - S_blk^H @ U + eps I       (d x d, Herm PD)
//     W          = E^{-1}                        (d x d)            Cholesky solve
//     UW         = U @ W
//     S_out[u]   = UW @ U^H                       (d x d)
//     T_out[u]   = UW                            (d x d)
//
// Complex tensors use interleaved real/imag (float2). HV is the only large
// matmul (K*K*N MACs, ~90% of the FLOPs) and is the tensor-core candidate; the
// per-UE d x d (d <= 4) linear algebra is tiny, sequential, and stays on the
// CUDA cores (one lane owns one UE, fully register-resident, no warp sync). The
// block structure is uniform (d = kDStreams, columns [u*d, u*d+d) belong to UE u).

namespace ml_bfw_1 {
namespace samples {
namespace wmmse_aux {

// ── Tuning/resource bucket ────────────────────────────────────────────────────
// Keyed on the two quantities that size HARDWARE RESOURCES, not on the UE count:
//   * BUCKET_K sizes shared memory (HVsh and the four fp16 WMMA staging planes)
//     and the WMMA tile count (MT = K/16), so it must be a compile-time 16 or 32.
//   * D sizes the per-UE register blocks (S/R/U/E/W/UW are each D x D) and the
//     unroll depth of the Cholesky factor/solve.
// kNUe is DERIVED, not a free parameter: it is the number of UE slots -- one warp
// lane each -- that the bucket serves. Floor division is deliberate: at D=3 no
// power-of-two bucket is a multiple of D, so <32,3> serves 10 UEs (10U/3L) and the
// two trailing columns belong to no UE. Adding NUe as a third template parameter
// would be redundant (only 2 of K, D, nUe are independent) and would multiply the
// instantiation count by 16 for no extra capability.
//
// A problem with fewer streams or fewer UEs than the bucket rides it ZERO-PADDED.
// CALLER CONTRACT: H and V must be zero in the padded columns. This is mandatory,
// not advisory -- R sums over ALL K columns of HV, so garbage in a padded column
// contaminates the R of every ACTIVE UE, not just the padded ones. With zeros the
// padded UEs fall out as S=0, R=noise*I, U=0, E~I, hence S_out=T_out=0 (no NaN even
// at noise=0: aux_herm_chol floors the diagonal at kDiagEps), and they cost nothing
// -- one lane per UE inside a single warp runs in lockstep either way. Letting them
// write zeros is also what keeps the persistent padded S0/T0 slots from going stale.
template <int BUCKET_K, int D>
struct AuxCfg {
    static constexpr int kNAnt = 64;          //!< Antennas (rows of H and V).
    static constexpr int kDStreams = D;       //!< Streams per user (D-block size).
    static constexpr int kK = BUCKET_K;       //!< Bucket extent for shared memory, HV, and WMMA tiles.
    static constexpr int kNUe = BUCKET_K / D; //!< Derived UE slots on this bucket.
    static constexpr float kDiagEps = 1e-12f; //!< Cholesky diagonal floor.
    static constexpr float kEpsE = 1e-8f;     //!< E = I - S^H U Tikhonov floor.
    // 64 was considered and is NOT admitted. It is the bucket 16 UEs would need
    // once any one of them is rank 3 or 4, because the layout then gives every UE
    // a 4-wide block and 16 x 4 is 64 slots. The blocker is shared memory in the
    // PHYSICS, not here:
    //
    //   aux would fit. HVsh is WPB*K*K float2 = 32 KB at K=64, WPB=1, under the
    //   48 KB a kernel may declare statically, and the kStage guard above already
    //   turns staging off by itself (32 + 64 KB exceeds its 90 KB ceiling).
    //
    //   pg_phys would not. Its Hs, Q and Z are each K*K float2 at STAGE=true --
    //   32 KB apiece, 96 KB together, twice the static cap. The packed form
    //   (STAGE=false) shrinks Q to K*(K+2)/2 float2 = 16.5 KB but leaves Z at
    //   32 KB, so it still lands near 48.6 KB and over the cap. Admitting the
    //   bucket therefore means converting those arrays to dynamic shared memory
    //   with the opt-in attribute, and at ~48 KB per CTA against the 100 KB an SM
    //   has, the result would run 2 CTAs/SM.
    //
    // Measured on the RTX PRO 4500 Blackwell (sm_120): 48 KB static per block,
    // 99 KB opt-in dynamic, 100 KB per SM. The points it would add are also on
    // the layout-block-4 path, measured 1.3 - 6.8 pp short of the reference,
    // so the capability would arrive on a path that does not yet meet the bar.
    // Both halves of that want fixing before the bucket grows.
    static_assert(BUCKET_K == 16 || BUCKET_K == 32, "bucket must be 16 or 32 (WMMA MT = K/16)");
    static_assert(D >= 1 && D <= 4, "per-UE rank must be 1..4 (register-resident d x d)");
    static_assert(kNUe <= 32, "warp-per-sample aux requires one lane per UE");
    // As in PhysCfg, and for the same reason: kNUe is a truncating divide, so a D
    // that does not divide the bucket silently drops the top streams out of every
    // UE block. At <16, 3> kNUe is 5, the kernel writes 5 blocks of 3, and stream
    // 15 belongs to no UE while the caller's S0pad/T0pad are strided by 16. This
    // was previously expressible -- AuxCfg<16,3> and AuxCfg<32,3> were both
    // instantiated -- and aux_resolve admitted it, which is exactly the trap the
    // assert closes.
    static_assert(BUCKET_K % D == 0,
                  "D must divide the bucket: kNUe = BUCKET_K / D truncates, so a "
                  "partial top block leaves orphan streams that no UE owns");
};

// Offsets-driven canvas configuration. Unlike AuxCfg, the UE canvas and the
// maximum per-UE rank are independent: offsets provide each true rank at run
// time, including rank-zero rows for padded UEs.
template <int BUCKET_K, int NUE, int DMAX = 4>
struct AuxMixedCfg {
    static constexpr int kNAnt = 64;             //!< Antennas (rows of H and V).
    static constexpr int kDStreams = DMAX;       //!< Maximum streams per user.
    static constexpr int kK = BUCKET_K;          //!< Bucket extent.
    static constexpr int kNUe = NUE;             //!< UE slots on the mixed canvas.
    static constexpr float kDiagEps = 1e-12f;    //!< Cholesky diagonal floor.
    static constexpr float kEpsE = 1e-8f;        //!< E = I - S^H U Tikhonov floor.
    static_assert(BUCKET_K == 16 || BUCKET_K == 32, "bucket must be 16 or 32");
    static_assert(NUE >= 1 && NUE <= 32, "mixed aux canvas must fit one warp");
    static_assert(DMAX == 4, "mixed aux is compiled for the DMAX4 canvas");
};

// The two tuned deployment points. ALIASES, not distinct types: AuxCfg<16,2> carries
// kNUe = 8 and AuxCfg<32,2> kNUe = 16, i.e. exactly the constants the hand-written
// structs held, so codegen for 8x2 / 16x2 is unchanged by the templating.
using AuxConfig16 = AuxCfg<16, 2>;   // L16 point: 8 UEs x 2 streams, 64 antennas
using AuxConfig = AuxCfg<32, 2>;     // L32 point: 16 UEs x 2 streams, 64 antennas

// The generic (rank != 2) config points pg_aux.cu instantiates. Named aliases keep
// the dispatch switch free of angle brackets, which the preprocessor would split on
// the comma. These carry NO tuning: they exist for coverage, so they are built only
// at the default warp count and without the feature-fusion variants.
// Rank 3 is absent, and it used to be here: AuxCfg<16,3> and AuxCfg<32,3> were
// instantiated and aux_resolve reached them, while pg::phys refused rank 3
// outright. So a rank-3 slot got a real aux solve over 5 (or 10) UE blocks and
// then failed in the physics -- and if the physics had been taught rank 3
// without the orphan handling, it would have consumed aux's undefined top
// stream instead of failing. Serving rank 3 means handling the orphan in BOTH,
// so neither carries it alone.
using AuxCfg16D1 = AuxCfg<16, 1>;    // 16 UEs x 1 stream  (16x1)
using AuxCfg16D4 = AuxCfg<16, 4>;    //  4 UEs x 4 streams (4x4)
using AuxCfg32D1 = AuxCfg<32, 1>;    // 32 UEs x 1 stream
using AuxCfg32D4 = AuxCfg<32, 4>;    //  8 UEs x 4 streams (8U/4L)

using AuxMixed16N4  = AuxMixedCfg<16, 4>;
using AuxMixed16N8  = AuxMixedCfg<16, 8>;
using AuxMixed16N16 = AuxMixedCfg<16, 16>;
using AuxMixed32N8  = AuxMixedCfg<32, 8>;
using AuxMixed32N16 = AuxMixedCfg<32, 16>;

using Config = AuxConfig;

}  // namespace wmmse_aux
}  // namespace samples
}  // namespace ml_bfw_1

#endif // CUPHY_ML_BFW_MODEL_INCLUDE_PHYSICS_WMMSE_AUX_SHARED_H_INCLUDED_
