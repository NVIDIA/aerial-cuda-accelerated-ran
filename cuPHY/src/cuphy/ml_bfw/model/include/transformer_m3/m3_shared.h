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

#ifndef CUPHY_ML_BFW_MODEL_INCLUDE_TRANSFORMER_M3_M3_SHARED_H_INCLUDED_
#define CUPHY_ML_BFW_MODEL_INCLUDE_TRANSFORMER_M3_M3_SHARED_H_INCLUDED_

// Compile-time configuration for the M3 (conv_h, MQA) UE-token transformer
// block: conv_h feature_extraction -> local_encoder -> depth_to_space ->
// snr_film -> encoder.layers.0 (pre-norm GQA/MQA) -> space_to_depth.
//
// Matches checkpoint conv_h_p4 (arch M1-DropGQA, input_mode conv_h):
//   d_ue=32, d_ffn=32, n_heads=4, kv_heads=1 (MQA), 1 layer/stage, 2 stages,
//   local_hidden=32, output_hidden=64, t_per_ue=2.
//
// The transformer BODY reuses layers/m1_transformer.h verbatim (templated on
// this Cfg); only the feature-extraction stage is new (layers/m3_transformer.h,
// k_conv_h_feature_extract) because conv_h replaces the 512-float H_flat with an
// antenna-structured conv1x1 + mean-pool embedding.

// FFN hidden width. conv_h_p4 uses d_ffn=32. Override with -DTIN_M3_DFFN=<n>.
#ifndef TIN_M3_DFFN
#define TIN_M3_DFFN 32
#endif

// Attention head layout. conv_h_p4 is MQA: 4 query heads share 1 KV head.
// kDHead is derived as kDUe / kNHeads, so kNHeads must divide kDUe (32).
#ifndef TIN_M3_NHEADS
#define TIN_M3_NHEADS 4
#endif
#ifndef TIN_M3_NKV
#define TIN_M3_NKV 1          // 1 = MQA; == kNHeads = full MHA; else GQA
#endif

// ---------------------------------------------------------------------------
// FP16 precision policy. The conv_h_p4 body runs "fully FP16": weights + every
// activation buffer are `half` on disk / in DRAM, and the compute types below
// select how far the half arithmetic goes. Two compile-time escape hatches let
// us fall back the numerically-sensitive parts to FP32 without touching code if
// a gate regresses (softmax/LayerNorm/mean-pool reductions and WMMA accumulate
// are the usual precision-loss culprits):
//
//   -DML_M3_ACC_FP32=1     WMMA GEMM accumulator -> float   (default: half)
//   -DML_M3_REDUCE_FP32=1  LN mean/var, softmax sum, mean-pool -> float
//
// Defaults are the maximal-FP16 setting (both 0) per the "hoàn toàn fp16" spec.
#ifndef ML_M3_ACC_FP32
#define ML_M3_ACC_FP32 0
#endif
#ifndef ML_M3_REDUCE_FP32
#define ML_M3_REDUCE_FP32 0
#endif

#include <cuda_fp16.h>

namespace ml_bfw_1 {
namespace samples {

// Storage types (weights + activations) are always half in the FP16 body.
using M3ActT = half;   // activation buffers (feats, tokens, ctx, ...)
using M3WT = half;     // weights on disk / in DRAM
// WMMA accumulator (GEMM) compute type.
#if ML_M3_ACC_FP32
using M3AccT = float;
#else
using M3AccT = half;
#endif
// Reduction / element-wise compute type (LN mean-var, softmax, mean-pool, FiLM).
#if ML_M3_REDUCE_FP32
using M3RedT = float;
#else
using M3RedT = half;
#endif

// Common fields shared by every M3 config point. Following the PyTorch model,
// per-UE rank is padded to kDMax=4 (zero-pad) so the feature width (kDFeat) is
// rank-invariant; the transformer body then depends ONLY on the token count
// nActive = kNUe * kTPerUe. Hence the config points below are keyed by kNUe
// alone -- the total streams K (= sum of per-UE ranks) and the per-UE ranks are
// passed to the exe at RUNTIME (offsets[] array), NOT baked in. This lets one
// binary per kNUe cover every uniform AND mixed-rank bin with that kNUe
// (e.g. kNUe=16 covers 16x2, 16x1, 16ue_8r2+8r1).
struct M3CommonFields {
    static constexpr int kNAnt = 64; //!< Number of gNB antennas.
    static constexpr int kDMax = 4; //!< Maximum rank represented per UE.
    static constexpr int kHConvCh = 8; //!< conv_h output channels.
    static constexpr int kHConvIn = 2 * kDMax; //!< Real and imaginary inputs per antenna.
    static constexpr int kHEmb = kHConvCh; //!< Mean-pooled channel-embedding width.
    static constexpr int kSFlat = 2 * kDMax * kDMax; //!< Flattened complex S or T width.
    static constexpr int kDFeat = kHEmb + 2 * kSFlat + 1 + kDMax; //!< Feature width.
    static constexpr int kTPerUe = 2; //!< Tokens generated per UE.
    static constexpr int kDUe = 32; //!< Token and model width.
    static constexpr int kDLocalHidden = 32; //!< Local-encoder hidden width.
    static constexpr int kDLocal = kTPerUe * kDUe; //!< Local-encoder output width.
    static constexpr int kNTok = 32; //!< Padded token-canvas size.
    static constexpr int kNHeads = TIN_M3_NHEADS; //!< Query-head count.
    static constexpr int kNKv = TIN_M3_NKV; //!< Key/value-head count.
    static_assert(kNHeads > 0, "TIN_M3_NHEADS must be positive");
    static_assert(kDUe % kNHeads == 0, "TIN_M3_NHEADS must divide kDUe");
    static_assert(kNKv > 0 && kNKv <= kNHeads && kNHeads % kNKv == 0,
                  "TIN_M3_NKV must be a positive divisor of TIN_M3_NHEADS");
    static constexpr int kDHead = kDUe / kNHeads; //!< Per-head width.
    static constexpr int kDFfn = TIN_M3_DFFN; //!< Feed-forward hidden width.
    static constexpr int kFilmHidden = kDUe / 4; //!< FiLM hidden width.
    static constexpr int kNPerUeOut = kDMax * kDMax + 2 * kDMax * kDMax; //!< Per-UE output width.
    static constexpr int kMuHidden = kDUe / 2; //!< Mu-head hidden width.
    static constexpr float kMuMin = 0.01f; //!< Minimum predicted mu.
    static constexpr float kMuMax = 1.0f; //!< Maximum predicted mu.
    static constexpr float kLnEps = 1e-5f; //!< Layer-normalization epsilon.
    static constexpr float kSnrScale = 30.0f; //!< SNR normalization scale.
};

// Config points keyed by kNUe only (rank/K are runtime). kNActive = kNUe*2 must
// be <= kNTok (32), i.e. kNUe <= 16. Bin coverage (uniform + mixed):
//   N4 : 4x4                                   (nActive 8)
//   N6 : 6x4                                   (nActive 12)
//   N8 : 8x4, 8x2, 8ue_4r4+4r2, 8ue_4r3+4r1    (nActive 16)
//   N10: 10x3                                  (nActive 20)
//   N12: 12x2, 12ue_6r2+6r1                    (nActive 24)
//   N16: 16x2, 16x1, 16ue_8r2+8r1              (nActive 32, full canvas)
struct M3ConfigN4 : M3CommonFields {
    static constexpr int kNUe = 4;
    static constexpr int kNActive = kNUe * kTPerUe;
};

struct M3ConfigN6 : M3CommonFields {
    static constexpr int kNUe = 6;
    static constexpr int kNActive = kNUe * kTPerUe;
};

struct M3ConfigN8 : M3CommonFields {
    static constexpr int kNUe = 8;
    static constexpr int kNActive = kNUe * kTPerUe;
};

struct M3ConfigN10 : M3CommonFields {
    static constexpr int kNUe = 10;
    static constexpr int kNActive = kNUe * kTPerUe;
};

struct M3ConfigN12 : M3CommonFields {
    static constexpr int kNUe = 12;
    static constexpr int kNActive = kNUe * kTPerUe;
};

struct M3ConfigN16 : M3CommonFields {
    static constexpr int kNUe = 16;
    static constexpr int kNActive = kNUe * kTPerUe;
};

// ---------------------------------------------------------------------------
// le0 structural-zero packing.
//
// S_flat / T_flat each store a kDMax x kDMax complex block (re then im), but for
// a problem whose per-UE rank never exceeds a compile-time PD (<= kDMax) only
// the PD x PD upper-left sub-block is ever non-zero -- the rest is zero-padded
// once at construction (zero_pad / aux_pad) and never written. Those positions
// contribute identically zero to every le0 output neuron, so dropping them from
// the feature vector AND from le0's weight columns leaves the GEMM output
// algebraically unchanged while shrinking its contraction dim kDFeat -> kDFeatP.
//
// PD == kDMax reproduces the full kDFeat=77 layout position-for-position
// (m3_pack_to_full is the identity), so a caller that does not opt in is byte
// -identical to before. pipeline_m3 (uniform rank 2, constexpr D=2) instantiates
// the body with PD=2 -> kDFeatP=29; the standalone m3_transformer sample keeps
// the default PD=kDMax and its Gate-1 parity is untouched.
template <class Cfg, int PD>
struct M3FeatPack {
    static_assert(PD > 0 && PD <= Cfg::kDMax,
                  "PD must be in the range [1, Cfg::kDMax]");
    static constexpr int kSFlatP = 2 * PD * PD;     // packed [Re(PDxPD)|Im(PDxPD)]
    static constexpr int kDFeat = Cfg::kHEmb + 2 * kSFlatP + 1 + Cfg::kDMax;
    // Cross-stage CSE partition of the packed 29-feature layout. The vector splits
    // into a stage-VARIANT part (S_packed | T_packed = the DxD non-zero (S,T)
    // blocks, updated every WMMSE iteration) and a stage-INVARIANT part
    // (H_emb | snr | rank_oh, all fixed after the Frobenius normalisation at
    // inference start). Widths only -- the two parts are gathered into their own
    // contiguous feats_var / feats_inv buffers (and le0 weight columns), so the
    // packed 29-buffer order itself never has to change.
    static constexpr int kVar = 2 * kSFlatP;                    // S_packed + T_packed (16)
    static constexpr int kInv = Cfg::kHEmb + 1 + Cfg::kDMax;    // H_emb + snr + rank_oh (13)
    static constexpr int kDFeatStg = (PD < Cfg::kDMax) ? (((kDFeat + 7) / 8) * 8) : kDFeat;
};

/**
 * Map a packed feature slot to its full feature-layout index.
 *
 * @tparam Cfg M3 configuration type.
 * @tparam PD Packed per-UE rank dimension.
 * @param[in] q Packed feature-slot index.
 * @return Corresponding index in the full feature layout.
 */
template <class Cfg, int PD>
[[nodiscard]] __host__ __device__ inline int m3_pack_to_full(int q) {
    constexpr int HEMB = Cfg::kHEmb;
    constexpr int DM = Cfg::kDMax;
    constexpr int PP = PD * PD;
    constexpr int SFP = 2 * PP;          // packed S size (re+im)
    constexpr int SF = Cfg::kSFlat;      // full  S size = 2*DM*DM
    if (q < HEMB) return q;              // H_emb  (identity)
    if (q < HEMB + SFP) {               // S packed -> full S_flat
        const int ls = q - HEMB, isim = ls / PP, pp = ls % PP;
        return HEMB + isim * (DM * DM) + (pp / PD) * DM + (pp % PD);
    }
    if (q < HEMB + 2 * SFP) {           // T packed -> full T_flat
        const int lt = q - HEMB - SFP, isim = lt / PP, pp = lt % PP;
        return HEMB + SF + isim * (DM * DM) + (pp / PD) * DM + (pp % PD);
    }
    if (q == HEMB + 2 * SFP) return HEMB + 2 * SF;             // snr
    return HEMB + 2 * SF + 1 + (q - (HEMB + 2 * SFP + 1));     // rank one-hot
}

/**
 * Map a stage-variant feature slot to its full feature-layout index.
 *
 * @tparam Cfg M3 configuration type.
 * @tparam PD Packed per-UE rank dimension.
 * @param[in] v Stage-variant feature-slot index.
 * @return Corresponding index in the full feature layout.
 */
template <class Cfg, int PD>
[[nodiscard]] __host__ __device__ inline int m3_var_slot_to_full(int v) {
    constexpr int HEMB = Cfg::kHEmb;
    return m3_pack_to_full<Cfg, PD>(HEMB + v);
}

/**
 * Map a stage-invariant feature slot to its full feature-layout index.
 *
 * @tparam Cfg M3 configuration type.
 * @tparam PD Packed per-UE rank dimension.
 * @param[in] i Stage-invariant feature-slot index.
 * @return Corresponding index in the full feature layout.
 */
template <class Cfg, int PD>
[[nodiscard]] __host__ __device__ inline int m3_inv_slot_to_full(int i) {
    constexpr int HEMB = Cfg::kHEmb;
    constexpr int KVAR = M3FeatPack<Cfg, PD>::kVar;
    const int q = (i < HEMB) ? i : (HEMB + KVAR + (i - HEMB));
    return m3_pack_to_full<Cfg, PD>(q);
}

}  // namespace samples
}  // namespace ml_bfw_1

#endif // CUPHY_ML_BFW_MODEL_INCLUDE_TRANSFORMER_M3_M3_SHARED_H_INCLUDED_
