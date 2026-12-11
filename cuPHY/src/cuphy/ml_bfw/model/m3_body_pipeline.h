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

#ifndef CUPHY_ML_BFW_MODEL_M3_BODY_PIPELINE_H_INCLUDED_
#define CUPHY_ML_BFW_MODEL_M3_BODY_PIPELINE_H_INCLUDED_

// Reusable M3 (conv_h, MQA) body launcher.
//
// This header extracts the 7 stage launch sequence that used to live inline in
// samples/cuda/m3_transformer/m3_transformer.cu (run_sample) into a struct so
// BOTH the standalone m3_transformer sample AND the unified whole-pipeline
// binary (samples/cuda/pipeline_m3) can drive the identical, tuned body on a
// caller-provided stream with caller-provided device buffers.
//
// Contract:
//   - The caller owns/loads weights (half*) and per-stage inputs
//     (d_H float[B,nAnt,K,2], d_S0/d_T0 float[B,nUe,dMax,dMax,2], d_snr
//     float[B,nUe], d_offsets int[nUe+1]) and points the pipeline at them.
//   - alloc(B, devicePolicy) mallocs the intermediate/scratch buffers once.
//   - run(stream) launches the 7 body stages (feature_extraction -> local ->
//     space2depth -> transformer -> depth2space -> output_head -> mu_head) on
//     `stream`. It is graph-capturable (no host sync inside).
//   - Outputs: `raw` (half[B,nUe,kNPerUeOut]) and `mu` (half[B,1]).
//
// The stage math + kernel selection (env knobs, split-K vs multi-warp TC,
// fused attention, etc.) is byte-for-byte the same as the previous inline
// version; only the enclosing scope changed. Defaults match the tuned config
// (txSk=false, mwW=8, featRpb=2).

#include "common.hpp"
#include "body_arithmetic_policy.h"
#include "fusion_defaults.h"
#include "device_policy.h"
#include "projection_policy.h"
#include "include/transformer_m3/m3_shared.h"
#include "m3_transformer.h"   // k_conv_h_feature_extract + all m1::* body kernels

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace ml_bfw_1 {
namespace layers {

// Weight pointers for the M3 body (all FP16 on device). Fused QKV weights
// (w_qkv/b_qkv) are built by the caller (stack of [Wq;Wk;Wv]); the unfused
// q/k/v pointers are only used when qkvFuse=false.
struct M3BodyWeights {
    const half *hconv_w = nullptr, *hconv_b = nullptr;
    const half *le0_w = nullptr, *le0_b = nullptr, *le2_w = nullptr, *le2_b = nullptr;
    // le0 invariant-column CSE: le0's weight columns split by the packed feature
    // partition -- W_var = columns of the stage-VARYING (S,T) features, W_inv =
    // columns of the stage-INVARIANT (H_emb,snr,rank) features. Gathered at load
    // (only when packing, PD<kDMax); null otherwise.
    const half *le0_w_var = nullptr, *le0_w_inv = nullptr;
    const half *g0_w = nullptr, *g0_b = nullptr, *g2_w = nullptr, *g2_b = nullptr;
    const half *b0_w = nullptr, *b0_b = nullptr, *b2_w = nullptr, *b2_b = nullptr;
    const half *qkv_w = nullptr, *qkv_b = nullptr;                 // fused Q|K|V
    const half *q_w = nullptr, *q_b = nullptr, *k_w = nullptr, *k_b = nullptr;
    const half *v_w = nullptr, *v_b = nullptr;                     // unfused fallback
    const half *o_w = nullptr, *o_b = nullptr;
    const half *l1_w = nullptr, *l1_b = nullptr, *l2_w = nullptr, *l2_b = nullptr;
    const half *n1_w = nullptr, *n1_b = nullptr, *n2_w = nullptr, *n2_b = nullptr;
    const half *oh0_w = nullptr, *oh0_b = nullptr, *oh2_w = nullptr, *oh2_b = nullptr;
    const half *mu0_w = nullptr, *mu0_b = nullptr, *mu2_w = nullptr, *mu2_b = nullptr;
};

template <class Cfg, int PACKD = Cfg::kDMax>
struct M3BodyPipeline {
    /** Construct an empty pipeline owner. */
    M3BodyPipeline() = default;
    /** Pipeline resources have unique ownership and cannot be copied. */
    M3BodyPipeline(const M3BodyPipeline&) = delete;
    /** Pipeline resources have unique ownership and cannot be copy-assigned. */
    M3BodyPipeline& operator=(const M3BodyPipeline&) = delete;
    /** Pipeline resources are address-stable and cannot be moved. */
    M3BodyPipeline(M3BodyPipeline&&) = delete;
    /** Pipeline resources are address-stable and cannot be move-assigned. */
    M3BodyPipeline& operator=(M3BodyPipeline&&) = delete;
    // le0 contraction dim after dropping S/T structural zeros outside the
    // PACKD x PACKD non-zero block. PACKD==kDMax -> kDFeat (77), unchanged; the
    // unified pipeline_m3 (uniform rank 2) instantiates PACKD=2 -> 29.
    static constexpr int kDFeatP = ml_bfw_1::samples::M3FeatPack<Cfg, PACKD>::kDFeat;
    static constexpr int kDFeatStg = ml_bfw_1::samples::M3FeatPack<Cfg, PACKD>::kDFeatStg;
    // le0 invariant-column CSE partition widths (kVar variant + kInv invariant).
    static constexpr int kVar = ml_bfw_1::samples::M3FeatPack<Cfg, PACKD>::kVar;
    static constexpr int kInv = ml_bfw_1::samples::M3FeatPack<Cfg, PACKD>::kInv;
    // ---- config knobs (env-tunable), resolved in read_env() ----
    bool use_tc = true, use_fuse = true, noPad = true;
    int featRpb = 2;
    bool featHStage = true;   // coalesced (slot-fastest) H staging in stage_feat
    bool splitFeat = false;   // cross-stage CSE: hoist the stage-invariant channel
                              // embedding (conv+GELU+antenna mean-pool over H_n) into a
                              // once-per-inference stage_hembed pass; stage_feat then only
                              // assembles the cheap per-stage S/T/snr/rank tail around the
                              // cached H_emb. Set by the unified pipeline (body runs twice
                              // per inference on the same H_n); off for the standalone body
                              // (single forward), which keeps the fused kernel bit-for-bit.
    bool filmCache = false;   // cross-stage CSE: cache the SNR-FiLM gamma/beta (which
                              // depend only on the per-UE SNR, fixed across WMMSE
                              // stages) in stage 0's fused kernel, then have later
                              // stages skip the FH->D conditioning matvec and read the
                              // cached gamma/beta via k_snr_film_apply_grp. Set by the
                              // unified pipeline (body runs twice/inference); off for
                              // the standalone body (single forward -> nothing to reuse).
    bool filmBcast = true;    // stage-0 k_snr_film_fused_grp: compute the group-invariant
    int curStg = 0;           // current WMMSE stage index (0 = produce the cache, >0 = consume it)
    bool le0Cache = false;    // cross-stage CSE: le0's stage-INVARIANT column partial
                              // (H_emb|snr|rank @ W_inv, fixed after Frobenius norm) is
                              // built once per inference by stage_le0_inv (hoisted onto
                              // s_frob, hidden in the rZF/aux idle-SM shadow) and reused
                              // by both body calls, so stage_local computes only the
                              // stage-VARYING (S,T) K=kVar GEMM and folds the cached
                              // partial in via the mw preadd epilogue. Pipeline-only
                              // (needs splitFeat's H_emb + PD<kDMax packing); off for the
                              // standalone body, which keeps the single full-K le0 GEMM.
    bool auxFeats = true;     // le0 variant-feature fusion: the per-stage S/T -> feats_var
                              // pack (k_feats_var) is folded into the aux epilogue, which
                              // already holds each UE's D x D (S,T) in registers when it
                              // writes dS0pad/dT0pad -- so pg::aux_pad emits feats_var
                              // directly and stage_feat drops the separate extraction node
                              // (removing two grid-starved, uncoalesced-read kernels per
                              // inference from the body's serial chain, bit-identical: the
                              // fp32->half of the same value k_feats_var read back). Active
                              // only with le0Cache (le0_aux_feats); ML_M3_AUX_FEATS=0
                              // restores the standalone k_feats_var path for A/B.
    bool attnKvReg = true;    // hoist the invariant K/V slices into registers (MQA)
    bool attnSplit = true;    // grid-starvation token-split of k_mqa_attention_smem: at small
    bool attnAvTc = true;     // route the A@V matmul onto WMMA tensor cores (drops the
    bool elideD2S = false;    // no-pad node/round-trip elimination: depth2space degenerates
                              // to a pure [B,NACT,DUE]->[B,NUE,DLOC] reshape of ctx (an
                              // identity D2D copy into s2d that only the output head reads).
                              // When set, the copy is dropped and the output head sources ctx
                              // directly (bit-identical: NACT*DUE == NUE*DLOC), cutting a graph
                              // node + a full context round-trip from the body's serial chain.
                              // Set by the unified pipeline (body runs twice per inference); off
                              // for the standalone body, which still materializes s2d so its
                              // per-stage Gate-1 dump of the space_to_depth buffer stays exact.
    bool tailConc = false;    // idle-SM fill across a kernel boundary: mu_head (stage 6) and
                              // output_head (stage 5) both READ ctx (read-only) and write
                              // disjoint outputs (mu vs oh0/raw) -> data-independent. Each is
                              // grid-starved on its own (mu ~ceil(B/4) blocks, oh0 ~ue_rows/
                              // (16*WM) blocks; their sum stays < the SM count at the smallest
                              // benchmarked shapes), so running them back-to-back exposes two
                              // single-wave critical paths in series. When set, mu_head is
                              // forked onto a high-priority side stream BEFORE output_head so
                              // its CTAs co-schedule into the SMs output_head leaves idle,
                              // collapsing the two exposed latencies to their max. Forking mu
                              // first (+ high stream priority) is what keeps it from being
                              // deferred until ctx cools -- the deferral that sank a naive
                              // overlap. Gated to fire only when the tail fits one SM wave
                              // (tail_conc_on), so every larger shape stays byte-identical to
                              // the tuned serial path. Bit-identical (scheduling only; ctx
                              // read-only for both, the join gates phys's raw+mu reads).
                              // Pipeline-only; off by default (the standalone body keeps the
                              // serial mu-then-out order, whose ctx-L2-hot reorder is tuned).
    bool tailConcWide = false; // relax the strict one-wave tail gate (muBlk+oh0Blk<=SM) to
    bool headFold = true;    // ML_HEAD_FOLD=0 keeps the separate decode nodes (A/B).
    bool headFused = false;  // runtime: set by stage_tx when the fold fired -> run() skips 5/6.
    bool exposedTail = true; // false on a split subset (decode hidden in the paired subset's
    bool txSk = false;
    int kTxSkForce = 0, kTxSkTarget = 528;
    bool txMw = true;
    int kTxMwW = 8;
    bool txMwStg = true;     // stage the full K-strip of the mw GEMM into dynamic shared and
                             // run the whole contraction behind ONE __syncthreads (vs one
                             // 16-wide k-tile per 2 barriers). Collapses the L1TEX global-load
                             // scoreboard stall + barrier count on the latency-bound mw path;
                             // bit-identical, grid dims unchanged. Falls back to k_linear_tc_mw
                             // when the strip's shared bytes exceed the SM budget (large K).
    bool txMwKs = true;      // intra-CTA K-split of the staged mw GEMM on grid-starved shapes:
    bool txMwKsPipe = true;  // cp.async-stage the K-split GEMM (k_linear_tc_mw_stg_ks<...,true>):
    bool txMwPipe = true;    // cp.async software-pipeline the staged mw GEMM (k_linear_tc_mw_stg_pipe):
    int txMwPipeMinKt = 2;   // fire the pipe for nKt>=this. Same-binary A/B (L32/B816, locked clocks):
    int kLocGemvMax = 256, kLocSkOverride = 0, kLocSkTarget = 216;
    bool attnWarp = true, qkvFuse = true, fuseLn = true, lnWarp = true, attnSmem = true;
    int txLinSk = -1, txLinMwW = -1;
    bool txFuseRes = true, fuseMu = true;

    // ---- partial fill: fewer real UEs than the config point provides ----
    // n_act counts the tokens carrying real UEs; 0 means "full", i.e. kNActive.
    // A UE count with no config point of its own is served by ROUNDING UP to the
    // next built point and masking the slack here. The alternative -- a point per
    // UE count -- was measured and rejected: the six existing points cost 9 MB of
    // codegen per architecture, so the ten missing counts would add ~75 MB across
    // the five shipped architectures. Weights are config-point independent
    // (ml_bfw_weights_io.h names no token-extent constant), so rounding up
    // needs no separate checkpoint.
    int n_act = 0;
    const uint8_t* d_nact = nullptr; // optional per-sample active count in a descriptor
    int nact_stride = 0;             // byte stride between descriptor counts
    const uint8_t* rawRanks = nullptr; // optional S/T mask, strided descriptor ranks
    int rawRankStride = 0;
    bool bodyAllRequested = false; // set during allocation; dispatch remains qualified
    bool bodyAllHardware = false;
    bool hembInvRequested = false; // set during allocation; requires qualified Body
    bool rawMaskFused = false;         // true only after the masked raw projection ran
    bool partial() const {
        return d_nact != nullptr || (n_act > 0 && n_act < Cfg::kNActive);
    }
    // ML_MASK_FUSED: partial fill may keep the fused attention + mu head (see
    // set_active / select_partial_path); the fused* members hold the flags
    // set_active() cleared so a launch can restore them.
    bool maskFused = false;
    bool fusedNoPad = true, fusedAttnWarp = true, fusedAttnSmem = true, fusedFuseMu = true;
    bool txFuseFfn = false;  // fuse FFN1+GELU+FFN2+residual into one tensor-core kernel
                             // (ref: bit-exact but ~+0.9% -- the bubble it removes is
                             //  already graph-reclaimed; on-chip shared round-trip costs
                             //  as much as the L2-cached ffn1 DRAM it saves. default OFF)
    int txFfnWm = 4;         // warps-in-M for the fused FFN kernel
    bool txFuseOproj = true; // fuse the attention output-projection (oproj = attn @ o_w^T
    bool txFuseQkv = true;   // fuse the QKV projection (qkv = n1 @ qkv_w^T + qkv_b) INTO
    bool txFuseQkvTc = true; // extend the SAME QKV-projection prologue fusion into the
    bool txAddlnFfn = true;  // collapse the transformer tail {add + LN2 + FFN1 + GELU +
    int txAddlnFfnWm = 0;    // warps-in-M for the fused tail. 0 = auto: pick the SMALLEST
    bool txFuseTail = true;  // fold the whole transformer tail {oproj-residual-add + LN2 +
    bool txFuseTailTc = true;// extend the whole-tail fusion into the tensor-core (grid-full)
    bool txTcFloor = true;   // TC-engagement floor: gate the TC A@V / fused-TC-tail path on
    int txReasmPad = 1;      // fused-TC-tail reassembly (ctxg/hss) leading-dim pad: 1 = the
    int txScalarOfold = 1;   // fold the scalar fuseTail oproj +o_b epilogue into the LN2 read
    bool locMw = true;       // route local_encoder GEMMs through the 16-row mw path
                             // instead of 64x64 tiled_sk (fewer idle SMs on the most
                             // grid-starved GEMMs; no split-K memset/atomics/bias-pass)
    int locMwWm = 8;         // warps-in-M for the local_encoder mw GEMMs. WM=8 wins:
                             // swept {4,8}, WM=4's extra M-tiles lost to worse per-block
                             // latency-hiding (fewer warps), same as the transformer sweep.
    bool locFuse = true;     // fuse the two local_encoder projections (GEMM1 GELU -> GEMM2)
                             // into ONE k_le_tc_mw launch, keeping the hidden le_h in per-warp
                             // shared instead of round-tripping it through L2. Removes le_h's
                             // DRAM write+read and one launch's fill/drain bubble from the body
                             // chain. Bit-identical (same fp16 WMMA accumulate + erf-GELU + b2
                             // epilogue). Only fires on the packed pipeline (kDFeatP<kDFeat) at
                             // the grid-full large-batch point (loc_fuse_on); the standalone body
                             // and every smaller shape keep the two-GEMM path byte-for-byte.

    // Numerical policy follows the original whole-window launch, while B and
    // all buffers still describe only the independent sample subset.
    int modelCapacity = 0; //!< Immutable capacity of the owning model.
    ml_bfw::body::ArithmeticPolicy arithmeticPolicy; //!< Validated whole-window numerical policy.
    /** @return Reference sample count, or execution B when no override is set. */
    int arithmetic_batch() const {
        const int reference = arithmeticPolicy.referenceBatch();
        return reference > 0 ? reference : B;
    }
    /**
     * Map a subset row extent to its numerical reference extent.
     * @param[in] rows Execution row count.
     * @return Scaled reference rows for integral per-sample extents; otherwise rows.
     */
    int arithmetic_rows(int rows) const {
        const int reference = arithmeticPolicy.referenceBatch();
        return reference > 0 && B > 0 && rows % B == 0
                   ? (rows / B) * reference : rows;
    }
    /** @return Reference tail exposure, or the execution policy without an override. */
    bool arithmetic_exposed_tail() const {
        return arithmeticPolicy.referenceBatch() > 0 ? arithmeticPolicy.exposedTail() : exposedTail;
    }

    // ---- problem sizes ----
    int B = 0, Kdim = 0, ue_rows = 0, tok_rows = 0, atok_rows = 0;
    int smCount = 0;   // multiprocessor count (for the tailConc occupancy gate)
    int attnCap = 0;   // resident-CTA capacity (maxBlk*smCount) of k_mqa_attention_smem, queried
    int attnCapTc = 0; // TC-engagement floor = HALF the resident capacity of the AVTC=true (TC

    // ---- inputs (not owned) ----
    const float* d_H = nullptr;
    const float* d_S0 = nullptr;
    const float* d_T0 = nullptr;
    const float* d_snr = nullptr;
    const int* d_offsets = nullptr;
    // Row stride into d_offsets, in ints. 0 = one [kNUe+1] layout for the whole
    // batch (the uniform-rank bucket); kNUe+1 = a per-entry [B][kNUe+1] table, so
    // one batch can carry entries with different rank layouts.
    int off_stride = 0;

    // ---- weights (not owned) ----
    M3BodyWeights w{};

    // ---- intermediates (owned by alloc/free_all) ----
    half* feats_h = nullptr;
    float* Hemb = nullptr;   // [ue_rows * kHEmb] stage-invariant channel embedding (splitFeat)
    half* feats_var = nullptr;  // [ue_rows * kVar] stage-varying (S,T) features (le0Cache)
    half* feats_inv = nullptr;  // [ue_rows * kInv] stage-invariant (H_emb,snr,rank) features (le0Cache)
    half* le0_invp = nullptr;   // [ue_rows * kDLocalHidden] cached le0 invariant partial (le0Cache)
    half* le_h = nullptr;
    half* ue_local = nullptr;
    half* tokens = nullptr;
    half* snr_n = nullptr;
    half* gh = nullptr;
    half* gamma = nullptr;
    half* bh = nullptr;
    half* beta = nullptr;
    half* filmed = nullptr;
    half* film_gcache = nullptr;  // [B*NUE, kDUe] cached FiLM gamma (filmCache CSE, FP16)
    half* film_bcache = nullptr;  // [B*NUE, kDUe] cached FiLM beta  (filmCache CSE, FP16)
    half* n1 = nullptr;
    half* Q = nullptr;
    half* Kp = nullptr;
    half* Vp = nullptr;
    half* qkv = nullptr;
    half* attn = nullptr;
    half* oproj = nullptr;
    half* x1 = nullptr;
    half* n2 = nullptr;
    half* ffn1 = nullptr;
    half* ffn2 = nullptr;
    half* ctx = nullptr;
    half* s2d = nullptr;
    half* oh0 = nullptr;
    half* raw = nullptr;    // OUTPUT: [B, nUe, kNPerUeOut]
    half* pooled = nullptr;
    half* mu_h = nullptr;
    half* mu_raw = nullptr;
    half* mu = nullptr;     // OUTPUT: [B, 1]
    float* y_acc = nullptr;  // FP32 split-K scratch

    // Tail-concurrency (tailConc): a high-priority side stream + fork/join events so
    // mu_head can co-schedule with output_head instead of serializing behind it. Owned
    // here (created in alloc, destroyed in free_all); used only when tailConc is set.
    cudaStream_t s_tail = nullptr;
    cudaEvent_t ev_tail0 = nullptr, ev_tail1 = nullptr;

    static int env_i(const char* k, int def) {
        if (const char* e = std::getenv(k)) return std::atoi(e);
        return def;
    }

    void read_env() {
        featRpb = env_i("ML_FEAT_RPB", featRpb);
        txSk = env_i("ML_TX_SK", txSk ? 1 : 0) != 0;
        kTxSkForce = env_i("ML_TX_SK_F", kTxSkForce);
        kTxSkTarget = env_i("ML_TX_SK_TGT", kTxSkTarget);
        txMw = env_i("ML_TX_MW", txMw ? 1 : 0) != 0;
        kTxMwW = env_i("ML_TX_MW_W", kTxMwW);
        txMwStg = env_i("ML_TX_MW_STG", txMwStg ? 1 : 0) != 0;
        kLocGemvMax = env_i("ML_LOC_GEMV_MAX", kLocGemvMax);
        kLocSkOverride = env_i("ML_LOC_SK", kLocSkOverride);
        kLocSkTarget = env_i("ML_LOC_SK_TGT", kLocSkTarget);
        attnWarp = env_i("ML_ATTN_WARP", attnWarp ? 1 : 0) != 0;
        qkvFuse = env_i("ML_QKV_FUSE", qkvFuse ? 1 : 0) != 0;
        fuseLn = env_i("ML_FUSE_LN", fuseLn ? 1 : 0) != 0;
        lnWarp = env_i("ML_LN_WARP", lnWarp ? 1 : 0) != 0;
        attnSmem = env_i("ML_ATTN_SMEM", attnSmem ? 1 : 0) != 0;
        featHStage = env_i("ML_FEAT_HSTAGE", featHStage ? 1 : 0) != 0;
        attnKvReg = env_i("ML_ATTN_KVREG", attnKvReg ? 1 : 0) != 0;
        if (const char* e = std::getenv("ML_TX_LIN_MW")) {
            if (std::atoi(e) != 0) { txLinSk = 0; txLinMwW = 8; }
        }
        txLinMwW = env_i("ML_TX_LIN_MW_W", txLinMwW);
        txFuseRes = env_i("ML_TX_FUSE_RES", txFuseRes ? 1 : 0) != 0;
        txFuseFfn = env_i("ML_TX_FUSE_FFN", txFuseFfn ? 1 : 0) != 0;
        txFfnWm = env_i("ML_TX_FFN_WM", txFfnWm);
        locMw = env_i("ML_LOC_MW", locMw ? 1 : 0) != 0;
        locMwWm = env_i("ML_LOC_MW_W", locMwWm);
        locFuse = env_i("ML_LOC_FUSE", locFuse ? 1 : 0) != 0;
        fuseMu = env_i("ML_FUSE_MU", fuseMu ? 1 : 0) != 0;
        tailConc = env_i("ML_TAIL_CONC", tailConc ? 1 : 0) != 0;
        filmCache = env_i("ML_FILM_CACHE", filmCache ? 1 : 0) != 0;
        le0Cache = env_i("ML_LE0_CACHE", le0Cache ? 1 : 0) != 0;
        auxFeats = env_i("ML_M3_AUX_FEATS", auxFeats ? 1 : 0) != 0;
        if (const char *e = std::getenv("ML_NO_PAD"))
        {
            noPad = std::atoi(e) != 0;
        }
    }

    // Declare how many tokens carry real UEs, for a config point reached by
    // rounding up. Call AFTER read_env() and BEFORE alloc(): it moves the
    // pipeline onto the padded 32-token canvas, which changes atok_rows and
    // hence the allocation. That also makes the active count a create-time
    // property rather than a per-batch one -- which is what the production path
    // needs anyway, since the CUDA graph is captured once and replays a fixed
    // set of kernels.
    //
    // Partial fill deliberately lands on the FALLBACK kernels. Clearing these
    // three flags collapses the whole fused ladder, because every fuse gate is
    // conjoined with attnWarp && attnSmem (and most with noPad), leaving
    // k_mqa_attention and k_masked_meanpool -- the two kernels whose active
    // count can be a runtime value at all. In k_mqa_attention_smem the active
    // count is structural: it sets the softmax butterfly start, the WMMA tile
    // count, a register array extent and the TWOROW algorithm choice. So the
    // trade here is correctness at fallback speed for UE counts that have no
    // point of their own, exactly as the generic phys and aux points do.
    //
    // Fused masking is enabled by default; ML_MASK_FUSED=0 restores the
    // fallback-only behavior. The runtime-count useTC attention and mu head are
    // canvas-local, so the same selection applies to N4/N8/N16.
    void set_active(int nAct) {
        n_act = (nAct >= Cfg::kNActive) ? 0 : nAct;
        if (!partial()) return;
        maskFused = env_i("ML_MASK_FUSED", 1) != 0;
        fusedNoPad = noPad;
        fusedAttnWarp = attnWarp;
        fusedAttnSmem = attnSmem;
        fusedFuseMu = fuseMu;
        noPad = false;      // 32-token canvas: k_mqa_attention is sized by kNTok
        attnWarp = false;   // -> unfused Q/K/V + k_mqa_attention
        attnSmem = false;   // -> no smem/TC/megakernel attention, no head fold
        fuseMu = false;     // -> k_masked_meanpool
    }

    // Shared with every stage_tx predicate that must agree on the tensor-core
    // engagement floor. In particular, keep ML_TX_TCCAP from making
    // select_partial_path and the eventual launch choose different paths.
    int tx_tc_cap() const {
        int tcCap = (txTcFloor && attnCapTc > 0) ? attnCapTc : attnCap;
        if (const char *e = std::getenv("ML_TX_TCCAP"))
        {
            int v = std::atoi(e);
            if (v > 0)
            {
                tcCap = v;
            }
        }
        return tcCap;
    }
    /**
     * Select attention's half-only tensor-core fusion path.
     * @param[in] tcCap Minimum reference batch for tensor-core attention.
     * @return False for FP32 overrides, which require the typed fallback stages.
     */
    bool tx_use_tc([[maybe_unused]] int tcCap) const {
#if ML_M3_ACC_FP32 || ML_M3_REDUCE_FP32
        // The fused QKV/FFN epilogues and LN2 reductions use packed half values.
        // Keep launch selection, partial masking and LN1 stage elision consistent.
        return false;
#else
        return attnAvTc && tcCap > 0 && arithmetic_batch() >= tcCap;
#endif
    }

    // Whether stage_tx would dispatch the useTC k_mqa_attention_smem at this
    // batch under the current flags -- the one attention variant MASK covers.
    bool tc_attention_on() const {
        const int tcCap = tx_tc_cap();
        return qkvFuse && attnWarp && attnSmem && noPad && attnKvReg && tx_use_tc(tcCap);
    }

    // Per launch, after B and the active counts are set: a partial launch keeps
    // the fused flags when the useTC attention would run (it and k_mu_head_fused
    // then take the runtime count), and otherwise takes the fallback chain as
    // set_active() leaves it. No-op unless ML_MASK_FUSED armed the body.
    void select_partial_path() {
        if (!maskFused)
        {
            return;
        }
        noPad = fusedNoPad;
        attnWarp = fusedAttnWarp;
        attnSmem = fusedAttnSmem;
        fuseMu = fusedFuseMu;
        if (partial() && !tc_attention_on()) {
            noPad = false;
            attnWarp = false;
            attnSmem = false;
            fuseMu = false;
        }
    }

    static int ceil_div(int a, int b) { return (a + b - 1) / b; }

    // allocate intermediates + scratch for batch B (call once).
    void alloc(int B_, const ml_bfw::device_policy::Policy& devicePolicy) {
        if (devicePolicy.device.smCount <= 0)
            throw std::invalid_argument("M3BodyPipeline: missing initialization device policy");
        smCount = devicePolicy.device.smCount;
        bodyAllHardware = devicePolicy.fusionQualified;
        B = B_;
        const char* hemb = std::getenv("ML_BFW_HEMB_INV");
        hembInvRequested = ml_bfw_fusion::enabledByDefault(hemb);
        const char* bodyAll = std::getenv("ML_LOCAL_BODY_MEGA_ALL");
        bodyAllRequested = ml_bfw_fusion::enabledByDefault(bodyAll);
        constexpr int NUE = Cfg::kNUe, NTOK = Cfg::kNTok, DUE = Cfg::kDUe;
        constexpr int DLOC = Cfg::kDLocal, DFFN = Cfg::kDFfn;
        constexpr int DKV = Cfg::kNKv * Cfg::kDHead;
        constexpr int DLOCH = Cfg::kDLocalHidden;
        constexpr int DOUT = Cfg::kNPerUeOut, MUH = Cfg::kMuHidden, FH = Cfg::kFilmHidden;
        constexpr int NQKV = DUE + 2 * DKV;
        constexpr int NACT = Cfg::kNActive;
        ue_rows = B * NUE;
        tok_rows = B * NTOK;
        atok_rows = noPad ? B * NACT : tok_rows;

        auto A = [](half*& p, size_t n) {
            CUdeviceptr allocation = 0;
            if (cuMemAlloc(&allocation, n * sizeof(half)) != CUDA_SUCCESS)
                throw std::runtime_error("M3BodyPipeline: cuMemAlloc(half) failed");
            p = reinterpret_cast<half*>(allocation);
        };
        A(feats_h, (size_t)ue_rows * kDFeatStg);
        if (kDFeatStg != kDFeatP)
            if (cuMemsetD8(reinterpret_cast<CUdeviceptr>(feats_h), 0,
                           (size_t)ue_rows * kDFeatStg * sizeof(half)) != CUDA_SUCCESS)
                throw std::runtime_error("M3BodyPipeline: cuMemsetD8(feats_h) failed");
        // le0 invariant-column CSE scratch (only meaningful when le0Cache; cheap to
        // always allocate -- kVar+kInv < kDFeatP and DLOCH is small).
        A(feats_var, (size_t)ue_rows * kVar);
        A(feats_inv, (size_t)ue_rows * kInv);
        A(le0_invp, (size_t)ue_rows * DLOCH);
        A(le_h, (size_t)ue_rows * DLOC);
        A(ue_local, (size_t)ue_rows * DLOC);
        A(tokens, (size_t)tok_rows * DUE);
        A(snr_n, (size_t)tok_rows * 1);
        A(gh, (size_t)tok_rows * FH);
        A(gamma, (size_t)tok_rows * DUE);
        A(bh, (size_t)tok_rows * FH);
        A(beta, (size_t)tok_rows * DUE);
        A(filmed, (size_t)tok_rows * DUE);
        A(n1, (size_t)tok_rows * DUE);
        A(Q, (size_t)tok_rows * DUE);
        A(Kp, (size_t)tok_rows * DKV);
        A(Vp, (size_t)tok_rows * DKV);
        A(qkv, (size_t)tok_rows * NQKV);
        A(attn, (size_t)tok_rows * DUE);
        A(oproj, (size_t)tok_rows * DUE);
        A(x1, (size_t)tok_rows * DUE);
        A(n2, (size_t)tok_rows * DUE);
        A(ffn1, (size_t)tok_rows * DFFN);
        A(ffn2, (size_t)tok_rows * DUE);
        A(ctx, (size_t)tok_rows * DUE);
        A(s2d, (size_t)ue_rows * DLOC);
        A(oh0, (size_t)ue_rows * DLOC);
        A(raw, (size_t)ue_rows * DOUT);
        A(pooled, (size_t)B * DUE);
        A(mu_h, (size_t)B * MUH);
        A(mu_raw, (size_t)B * 1);
        A(mu, (size_t)B * 1);

        const int maxTok = std::max({NQKV, DFFN, DUE});
        const int maxUe = std::max({DLOCH, DLOC, DOUT});
        const size_t skCap = std::max((size_t)tok_rows * maxTok, (size_t)ue_rows * maxUe);
        CUdeviceptr allocation = 0;
        if (cuMemAlloc(&allocation, skCap * sizeof(float)) != CUDA_SUCCESS)
            throw std::runtime_error("M3BodyPipeline: cuMemAlloc(y_acc) failed");
        y_acc = reinterpret_cast<float*>(allocation);
        // Persistent stage-invariant channel embedding (splitFeat CSE): one row of
        // kHEmb floats per (batch, UE), computed once by stage_hembed and reused by
        // both stages' stage_feat. FP32 so the single half cast matches the fused path.
        if (cuMemAlloc(&allocation, (size_t)ue_rows * Cfg::kHEmb * sizeof(float)) != CUDA_SUCCESS)
            throw std::runtime_error("M3BodyPipeline: cuMemAlloc(Hemb) failed");
        Hemb = reinterpret_cast<float*>(allocation);
        // Per-(batch,UE-group) gamma/beta cache for the FiLM cross-stage CSE. One
        // D-vector per group; the FiLM grid is atok_rows/kTPerUe groups, so this
        // sizes exactly to what the producer writes. FP16 halves the cross-stage
        // read/write traffic (filmed is already FP16).
        const size_t filmCacheN = (size_t)(atok_rows / Cfg::kTPerUe) * Cfg::kDUe;
        if (cuMemAlloc(&allocation, filmCacheN * sizeof(half)) != CUDA_SUCCESS)
            throw std::runtime_error("M3BodyPipeline: cuMemAlloc(film_gcache) failed");
        film_gcache = reinterpret_cast<half*>(allocation);
        if (cuMemAlloc(&allocation, filmCacheN * sizeof(half)) != CUDA_SUCCESS)
            throw std::runtime_error("M3BodyPipeline: cuMemAlloc(film_bcache) failed");
        film_bcache = reinterpret_cast<half*>(allocation);
        // Tail-concurrency side stream (tailConc). Highest available priority so mu_head's
        // CTAs win the scheduler race and co-reside with output_head rather than being
        // deferred until ctx cools. Created unconditionally (cheap); a no-op when tailConc
        // is off. Non-blocking wrt the legacy default stream (all real work is on s/s_tail).
        int prio_lo = 0, prio_hi = 0;
        (void)cuCtxGetStreamPriorityRange(&prio_lo, &prio_hi);
        CUstream tailStream = nullptr;
        if (cuStreamCreateWithPriority(&tailStream, CU_STREAM_NON_BLOCKING, prio_hi)
            != CUDA_SUCCESS)
            throw std::runtime_error("M3BodyPipeline: cuStreamCreateWithPriority(s_tail) failed");
        s_tail = reinterpret_cast<cudaStream_t>(tailStream);
        CUevent tail0 = nullptr;
        if (cuEventCreate(&tail0, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS)
            throw std::runtime_error("M3BodyPipeline: cuEventCreate(ev_tail0) failed");
        ev_tail0 = reinterpret_cast<cudaEvent_t>(tail0);
        CUevent tail1 = nullptr;
        if (cuEventCreate(&tail1, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS)
            throw std::runtime_error("M3BodyPipeline: cuEventCreate(ev_tail1) failed");
        ev_tail1 = reinterpret_cast<cudaEvent_t>(tail1);
        {
            namespace m1 = ml_bfw_1::layers::m1;
            int maxBlk = 0;                        // same instantiation the split launches (no new kernel)
            const cudaFunction_t attentionFunction =
                ml_bfw_1::kernel_function<m1::k_mqa_attention_smem<Cfg, NACT, 8, half, true>>();
            const CUresult oe = attentionFunction == nullptr
                ? CUDA_ERROR_NOT_FOUND
                : cuOccupancyMaxActiveBlocksPerMultiprocessor(
                      &maxBlk, reinterpret_cast<CUfunction>(attentionFunction), 256, 0);
            attnCap = (oe == CUDA_SUCCESS && smCount > 0) ? maxBlk * smCount : 0;
            int maxBlkTc = 0;
            const cudaFunction_t attentionTcFunction =
                ml_bfw_1::kernel_function<
                    m1::k_mqa_attention_smem<Cfg, NACT, 8, half, true, true>>();
            const CUresult oet = attentionTcFunction == nullptr
                ? CUDA_ERROR_NOT_FOUND
                : cuOccupancyMaxActiveBlocksPerMultiprocessor(
                      &maxBlkTc, reinterpret_cast<CUfunction>(attentionTcFunction), 256, 0);
            attnCapTc = (oet == CUDA_SUCCESS && smCount > 0) ? (maxBlkTc * smCount) / 4 : 0;
        }
#if !ML_M3_ACC_FP32 && !ML_M3_REDUCE_FP32
        if (bodyAllRequested && bodyAllHardware && !dispatch_body_all_impl<true>(nullptr, 0))
        {
            throw std::runtime_error("M3BodyPipeline: full-body kernel preload failed");
        }
#endif
    }

    void free_all() {
        for (half** p : {&feats_h, &feats_var, &feats_inv, &le0_invp, &le_h, &ue_local, &tokens,
                         &snr_n, &gh, &gamma, &bh, &beta,
                         &filmed, &n1, &Q, &Kp, &Vp, &qkv, &attn, &oproj, &x1, &n2, &ffn1, &ffn2,
                         &ctx, &s2d, &oh0, &raw, &pooled, &mu_h, &mu_raw, &mu}) {
            if (*p) { cuMemFree(reinterpret_cast<CUdeviceptr>(*p)); *p = nullptr; }
        }
        if (y_acc) { cuMemFree(reinterpret_cast<CUdeviceptr>(y_acc)); y_acc = nullptr; }
        if (Hemb) { cuMemFree(reinterpret_cast<CUdeviceptr>(Hemb)); Hemb = nullptr; }
        if (film_gcache) { cuMemFree(reinterpret_cast<CUdeviceptr>(film_gcache)); film_gcache = nullptr; }
        if (film_bcache) { cuMemFree(reinterpret_cast<CUdeviceptr>(film_bcache)); film_bcache = nullptr; }
        if (ev_tail0) { cuEventDestroy(reinterpret_cast<CUevent>(ev_tail0)); ev_tail0 = nullptr; }
        if (ev_tail1) { cuEventDestroy(reinterpret_cast<CUevent>(ev_tail1)); ev_tail1 = nullptr; }
        if (s_tail) { cuStreamDestroy(reinterpret_cast<CUstream>(s_tail)); s_tail = nullptr; }
    }

    // ---- linear/GEMM helpers (byte-identical selection to the old inline path) ----
    bool linear(cudaStream_t st, const half* x, const half* wt, const half* b, half* y, int rows,
                int in, int out, int act, int skMode = -1, int mwWov = -1,
                const half* residual = nullptr, const half* preadd = nullptr) {
        namespace m1 = ml_bfw_1::layers::m1;
        if (use_tc) {
            const int gx = (out + 15) / 16, gy = (rows + 15) / 16;
            const int policyGy = ceil_div(arithmetic_rows(rows), 16);
            const bool useSk = (skMode < 0) ? txSk : (skMode != 0);
            const int mww = (mwWov > 0) ? mwWov : kTxMwW;
            int sk = 1;
            if (useSk) {
                const int nChunks = (in + 15) / 16;
                sk = std::max(1, std::min(nChunks, ceil_div(kTxSkTarget, gx * policyGy)));
                if (kTxSkForce > 0) sk = std::max(1, std::min(nChunks, kTxSkForce));
            }
            if (sk > 1) {
                if(preadd != nullptr)
                    throw std::invalid_argument(
                        "M3BodyPipeline::linear split-K path does not support preadd");
                ml_bfw_1::record_launch_result(
                    cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(y_acc), 0,
                                    (size_t)rows * out * sizeof(float),
                                    reinterpret_cast<CUstream>(st)));
                (void)ml_bfw_1::launch_kernel<m1::k_linear_tc_sk<half, half, float>>(
                    dim3(gx, gy, sk), dim3(32), 0, st, x, wt, y_acc, rows, in, out);
                (void)ml_bfw_1::launch_kernel<m1::k_bias_act_x<float, half, half>>(
                    dim3(ceil_div(rows * out, 256)), dim3(256), 0, st,
                    y_acc, y, b, rows, out, act);
                return false;
            } else if (txMw && policyGy >= mww && mww >= 2) {
                // Full-K-strip single-barrier staging (k_linear_tc_mw_stg) when its dynamic
                // shared fits the SM budget; else fall back to the base per-tile kernel so
                // arbitrarily large K stays correct. Dynamic shared = 256*nK*(WM+1) halfs
                // (Cs epilogue scratch is separate static shared).
                const int nKt = (in + 15) / 16;
                if (txMwStg && txMwKs && mww == 8 && nKt >= 2 && smCount > 0) {
                    const int KS{selectProjectionSplitK(
                        {in, out, arithmetic_rows(rows), smCount})};
                    if (KS > 1) {
                        const int WM_M = mww / KS;                       // 4 (KS=2) or 2 (KS=4)
                        const size_t ksSh = (size_t)256 * nKt * (WM_M + 1) * sizeof(half);
                        if (ksSh <= (size_t)44 * 1024) {
                            // Host-side compile-time cp.async staging gate (C7): the split-K
                            // int4/cp.async operand staging is 16B-safe only when the contraction
                            // width `in` is a multiple of 8 halves (every operand row then inherits
                            // the alignment). Decide it here and select the PIPE=true (cp.async) vs
                            // PIPE=false (register-staged, bit-identical) instantiation at compile
                            // time, so ptxas never unions the two staging register allocations in one
                            // kernel. Odd `in` (e.g. the unpacked le0, in=77) -> PIPE=false.
                            const bool ksPipe = txMwKsPipe && (in & 7) == 0;
                            if (KS == 2) {
                                if ((out & 3) == 0) {
                                    if (ksPipe) (void)ml_bfw_1::launch_kernel<m1::k_linear_tc_mw_stg_ks<4, 2, true, true, half, half, half>>(
                                        dim3(gx, ceil_div(gy, 4)), dim3(32, 8), ksSh, st, x, wt, b, y, rows, in, out, act, residual, preadd, nullptr, 0);
                                    else (void)ml_bfw_1::launch_kernel<m1::k_linear_tc_mw_stg_ks<4, 2, true, false, half, half, half>>(
                                        dim3(gx, ceil_div(gy, 4)), dim3(32, 8), ksSh, st, x, wt, b, y, rows, in, out, act, residual, preadd, nullptr, 0);
                                } else {
                                    if (ksPipe) (void)ml_bfw_1::launch_kernel<m1::k_linear_tc_mw_stg_ks<4, 2, false, true, half, half, half>>(
                                        dim3(gx, ceil_div(gy, 4)), dim3(32, 8), ksSh, st, x, wt, b, y, rows, in, out, act, residual, preadd, nullptr, 0);
                                    else (void)ml_bfw_1::launch_kernel<m1::k_linear_tc_mw_stg_ks<4, 2, false, false, half, half, half>>(
                                        dim3(gx, ceil_div(gy, 4)), dim3(32, 8), ksSh, st, x, wt, b, y, rows, in, out, act, residual, preadd, nullptr, 0);
                                }
                            } else {
                                if (ksPipe) (void)ml_bfw_1::launch_kernel<m1::k_linear_tc_mw_stg_ks<2, 4, false, true, half, half, half>>(
                                    dim3(gx, ceil_div(gy, 2)), dim3(32, 8), ksSh, st, x, wt, b, y, rows, in, out, act, residual, preadd, nullptr, 0);
                                else (void)ml_bfw_1::launch_kernel<m1::k_linear_tc_mw_stg_ks<2, 4, false, false, half, half, half>>(
                                    dim3(gx, ceil_div(gy, 2)), dim3(32, 8), ksSh, st, x, wt, b, y, rows, in, out, act, residual, preadd, nullptr, 0);
                            }
                            return residual != nullptr;
                        }
                    }
                }
                const size_t stgSh = (size_t)256 * nKt * (mww + 1) * sizeof(half);
                const bool stg = txMwStg && stgSh <= (size_t)44 * 1024;
                const bool pipe = stg && txMwPipe && nKt >= txMwPipeMinKt && (in & 7) == 0;
                if (mww == 2) {
                    if (pipe) (void)ml_bfw_1::launch_kernel<m1::k_linear_tc_mw_stg_pipe<2, half, half, half>>(
                        dim3(gx, ceil_div(gy, 2)), dim3(32, 2), stgSh, st, x, wt, b, y, rows, in, out, act, residual, preadd, nullptr, 0);
                    else if (stg) (void)ml_bfw_1::launch_kernel<m1::k_linear_tc_mw_stg<2, half, half, half>>(
                        dim3(gx, ceil_div(gy, 2)), dim3(32, 2), stgSh, st, x, wt, b, y, rows, in, out, act, residual, preadd);
                    else (void)ml_bfw_1::launch_kernel<m1::k_linear_tc_mw<2, half, half, half>>(
                        dim3(gx, ceil_div(gy, 2)), dim3(32, 2), 0, st, x, wt, b, y, rows, in, out, act, residual, preadd);
                } else if (mww == 8) {
                    if (pipe) (void)ml_bfw_1::launch_kernel<m1::k_linear_tc_mw_stg_pipe<8, half, half, half>>(
                        dim3(gx, ceil_div(gy, 8)), dim3(32, 8), stgSh, st, x, wt, b, y, rows, in, out, act, residual, preadd, nullptr, 0);
                    else if (stg) (void)ml_bfw_1::launch_kernel<m1::k_linear_tc_mw_stg<8, half, half, half>>(
                        dim3(gx, ceil_div(gy, 8)), dim3(32, 8), stgSh, st, x, wt, b, y, rows, in, out, act, residual, preadd);
                    else (void)ml_bfw_1::launch_kernel<m1::k_linear_tc_mw<8, half, half, half>>(
                        dim3(gx, ceil_div(gy, 8)), dim3(32, 8), 0, st, x, wt, b, y, rows, in, out, act, residual, preadd);
                } else {
                    if (pipe) (void)ml_bfw_1::launch_kernel<m1::k_linear_tc_mw_stg_pipe<4, half, half, half>>(
                        dim3(gx, ceil_div(gy, 4)), dim3(32, 4), stgSh, st, x, wt, b, y, rows, in, out, act, residual, preadd, nullptr, 0);
                    else if (stg) (void)ml_bfw_1::launch_kernel<m1::k_linear_tc_mw_stg<4, half, half, half>>(
                        dim3(gx, ceil_div(gy, 4)), dim3(32, 4), stgSh, st, x, wt, b, y, rows, in, out, act, residual, preadd);
                    else (void)ml_bfw_1::launch_kernel<m1::k_linear_tc_mw<4, half, half, half>>(
                        dim3(gx, ceil_div(gy, 4)), dim3(32, 4), 0, st, x, wt, b, y, rows, in, out, act, residual, preadd);
                }
                return residual != nullptr;
            } else {
                if(preadd != nullptr)
                    throw std::invalid_argument(
                        "M3BodyPipeline::linear base TC path does not support preadd");
                (void)ml_bfw_1::launch_kernel<m1::k_linear_tc<half, half, half>>(
                    dim3(gx, gy), dim3(32), 0, st, x, wt, b, y, rows, in, out, act);
                return false;
            }
        } else {
            if(preadd != nullptr)
                throw std::invalid_argument(
                    "M3BodyPipeline::linear CUDA-core path does not support preadd");
            (void)ml_bfw_1::launch_kernel<m1::k_linear<half, half, half>>(
                dim3(rows), dim3(std::min(out, 256)), 0, st, x, wt, b, y, rows, in, out, act);
            return false;
        }
    }
    void gemv(cudaStream_t st, const half* x, const half* wt, const half* b, half* y, int rows,
              int in, int out, int act) {
        namespace m1 = ml_bfw_1::layers::m1;
        constexpr int WPB = 8;
        dim3 blk(32, WPB);
        dim3 g(out, ceil_div(rows, WPB));
        (void)ml_bfw_1::launch_kernel<m1::k_linear_gemv<half, half, half>>(
            g, blk, 0, st, x, wt, b, y, rows, in, out, act);
    }
    void tiled_sk(cudaStream_t st, const half* x, const half* wt, const half* b, half* y, int rows,
                  int in, int out, int act) {
        namespace m1 = ml_bfw_1::layers::m1;
        int nChunks = ceil_div(in, 32);
        int baseTiles = ceil_div(out, 64) * ceil_div(arithmetic_rows(rows), 64);
        int sk = std::max(1, std::min(nChunks, ceil_div(kLocSkTarget, baseTiles)));
        if (kLocSkOverride > 0) sk = std::max(1, std::min(nChunks, kLocSkOverride));
        if (sk == 1) {
            dim3 g(ceil_div(out, 64), ceil_div(rows, 64));
            (void)ml_bfw_1::launch_kernel<m1::k_linear_tc_tiled<half, half, half>>(
                g, dim3(128), 0, st, x, wt, b, y, rows, in, out, act);
            return;
        }
        dim3 g(ceil_div(out, 64), ceil_div(rows, 64), sk);
        ml_bfw_1::record_launch_result(
            cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(y_acc), 0,
                            (size_t)rows * out * sizeof(float),
                            reinterpret_cast<CUstream>(st)));
        (void)ml_bfw_1::launch_kernel<m1::k_linear_tc_tiled_sk<half, half, float>>(
            g, dim3(128), 0, st, x, wt, y_acc, rows, in, out);
        (void)ml_bfw_1::launch_kernel<m1::k_bias_act_x<float, half, half>>(
            dim3(ceil_div(rows * out, 256)), dim3(256), 0, st,
            y_acc, y, b, rows, out, act);
    }
    void lin_loc(cudaStream_t st, const half* x, const half* wt, const half* b, half* y, int rows,
                 int in, int out, int act) {
        if (arithmetic_rows(rows) <= kLocGemvMax)
        {
            gemv(st, x, wt, b, y, rows, in, out, act);
        }
        else tiled_sk(st, x, wt, b, y, rows, in, out, act);
    }

    // ---- the 7 body stages (each graph-capturable) ----
    // Once-per-inference: compute the stage-invariant channel embedding H_emb from
    // H_n into the persistent Hemb buffer. Only meaningful/used when splitFeat.
    void stage_hembed(cudaStream_t st) {
        namespace m3 = ml_bfw_1::layers::m3;
        auto launch = [&](auto rpb_c) {
            constexpr int RPB = decltype(rpb_c)::value;
            dim3 blk(Cfg::kNAnt, RPB);
            const auto g = ceil_div(ue_rows, RPB);
            // The fused kernel has a narrower compile-time contract than the
            // plain embedding, including no rank-1 packing specialization.
            if constexpr ((Cfg::kNUe == 4 || Cfg::kNUe == 8 || Cfg::kNUe == 16)
                          && Cfg::kNAnt == 64 && Cfg::kDMax == 4
                          && Cfg::kHConvCh == 8 && Cfg::kHEmb == 8
                          && (PACKD == 2 || PACKD == 4))
            {
                if (hemb_inv_fused_on())
                {
                    auto fused = [&](auto staged)
                    {
                        constexpr bool Staged = decltype(staged)::value;
                        (void)ml_bfw_1::launch_kernel<
                            m3::k_conv_h_embed_inv<Cfg, RPB, float, half, Staged, PACKD>>(
                            dim3(g), blk, 0, st, d_H, w.hconv_w, w.hconv_b, Hemb,
                            d_snr, feats_h, B, Kdim, d_offsets, off_stride);
                    };
                    if (featHStage)
                    {
                        fused(std::true_type{});
                    }
                    else
                    {
                        fused(std::false_type{});
                    }
                    return;
                }
            }
            if (featHStage)
            {
                (void)ml_bfw_1::launch_kernel<
                    m3::k_conv_h_embed<Cfg, RPB, float, half, true>>(
                    dim3(g), blk, 0, st, d_H, w.hconv_w, w.hconv_b, Hemb,
                    B, Kdim, d_offsets, off_stride);
            }
            else
            {
                (void)ml_bfw_1::launch_kernel<
                    m3::k_conv_h_embed<Cfg, RPB, float, half, false>>(
                    dim3(g), blk, 0, st, d_H, w.hconv_w, w.hconv_b, Hemb,
                    B, Kdim, d_offsets, off_stride);
            }
        };
        switch (featRpb) {
            case 1: launch(std::integral_constant<int, 1>{}); break;
            case 2: launch(std::integral_constant<int, 2>{}); break;
            case 8: launch(std::integral_constant<int, 8>{}); break;
            default: launch(std::integral_constant<int, 4>{}); break;
        }
    }
    // le0 invariant-column CSE is active only when: opted in (le0Cache), le0 routes
    // through mw (locMw + use_tc), the features are actually packed (kDFeatP<kDFeat,
    // i.e. PACKD<kDMax, so kVar/kInv split the real 29 columns), AND the le0 grid
    // takes the mw path (gy>=locMwWm) so the preadd epilogue lands. Otherwise
    // stage_local keeps the single full-K GEMM -- correct for every shape.
    bool le0_cache_on() const {
        return le0Cache && locMw && use_tc && (kDFeatP < Cfg::kDFeat) &&
               ceil_div(arithmetic_rows(ue_rows), 16) >= locMwWm;
    }
    // Fused local_encoder MLP (k_le_tc_mw) de-contention gate -- the local-encoder analogue of
    // ffn_fuse_on()/oh_fuse_on(). Active when: opted in (locFuse), le0 routes through the mw path,
    // the le0Cache invariant/variant preadd split is NOT engaged (the fused kernel folds a single
    // full-K GEMM1, not the variant/invariant partial), packing is real (kDFeatP<kDFeat, so only
    // the pipeline_m3 path fuses; the standalone K=77 body keeps the two-GEMM path byte-for-byte),
    // AND the fused WM=8 launch already fills the SMs (mtiles/8 >= smCount).
    //
    // The last gate is the crux. The fusion removes le_h's L2/DRAM round-trip and one launch bubble
    // but CANNOT split-K to spread onto idle SMs the way the two-GEMM path does, so it only pays off
    // where the grid is already full with 8-warp blocks -- exactly the grid-full L32/B816 point
    // (mtiles >= 8*smCount = same 656-tile threshold as oh_fuse). Measured on the splitk lineage:
    // fusing everywhere regressed every grid-starved point (+6..13 us) and only won at grid-full
    // L32/B816 (-14 us); gating on grid-fullness keeps the win and drops the losses. Purely launch-
    // shape driven (bit-identical to the two-GEMM path either way), not a batch==816 special case.
    bool loc_fuse_grid_full() const {
        const int sm = smCount;
        return sm > 0 && ceil_div(ceil_div(arithmetic_rows(ue_rows), 16), 8) >= sm;
    }
    bool loc_fuse_on() const {
        return locFuse && locMw && use_tc && !le0_cache_on() && (kDFeatP < Cfg::kDFeat) &&
               loc_fuse_grid_full();
    }
    // WM for the fused local_encoder launch. loc_fuse_on() only fires when the WM=8 launch fills
    // the SMs, so this returns 8; the {4,2,1} arms are a defensive fallback for any future opt-in
    // that relaxes the grid-full gate (kept correct, never grid-starved by construction here).
    int loc_fuse_wm() const {
        const int mtiles = ceil_div(arithmetic_rows(ue_rows), 16);
        const int sm = smCount;
        for (int wm : {8, 4, 2}) if (sm > 0 && ceil_div(mtiles, wm) >= sm) return wm;
        return 1;
    }
    // Full-width single-GEMM aux-feats fold: opt into the aux->feats fold (auxFeats) with
    // splitFeat's cached H_emb but WITHOUT le0Cache's invariant/variant weight split. aux
    // writes each stage's (S,T) straight into the PACKED feats_h (row stride kDFeatP) and
    // le0 stays a SINGLE full-width (packed-29) GEMM -- the clean fold base the le0Cache
    // split capped in gen21-0087. The invariant columns (H_emb|snr|rank) are laid into
    // feats_h ONCE by stage_le0_inv (k_feats_inv_h, on s_frob). Mutually exclusive with
    // le0Cache; active only when packing is real (kDFeatP<kDFeat) and le0 routes via mw.
    bool feat_aux_full() const {
        return auxFeats && splitFeat && !le0Cache && locMw && use_tc && (kDFeatP < Cfg::kDFeat);
    }
    // le0 variant-feature fusion is active exactly when the le0 CSE is on (so feats_var
    // is the per-stage le0 input) AND opted in. When true the aux epilogue writes
    // feats_var and stage_feat drops k_feats_var; the main passes feats_var to pg::aux_pad.
    // A no-op otherwise (feats_var stays produced by k_feats_var), so every shape stays
    // correct: the pack layout the aux emits (D x D corner, KVAR=4*D*D) matches k_feats_var
    // only when PACKD==kDStreams (the rank-2 pipeline), which is the only le0_cache_on case.
    bool le0_aux_feats() const { return le0_cache_on() && auxFeats; }
    // aux writes the fused (S,T) block into either the dense feats_var[ue_rows,kVar]
    // (le0Cache split base) or the packed feats_h at the H_emb column offset (full-width
    // single-GEMM base); null = no fold (standalone k_feats_var / k_conv_h_feats_from_embed).
    half* aux_feats_dst() const {
        if (feat_aux_full()) return feats_h + Cfg::kHEmb;
        return le0_aux_feats() ? feats_var : nullptr;
    }
    // Per-UE row stride aux uses for aux_feats_dst(): kDFeatP for the packed full-width
    // feats_h; 0 => the aux default (dense kVar) for feats_var.
    int aux_feat_stride() const { return feat_aux_full() ? kDFeatStg : 0; }
    // Once-per-inference: build the stage-invariant le0 feature block (H_emb from the
    // cached embed, snr, rank) and project it through le0's invariant weight columns
    // into the persistent le0_invp partial. Hoisted onto the concurrent s_frob branch
    // (after stage_hembed), so it hides in the rZF/aux idle-SM shadow rather than
    // adding a launch to either body call's critical path. Reused by both body calls.
    void stage_le0_inv(cudaStream_t st) {
        namespace m3 = ml_bfw_1::layers::m3;
        // Full-width fold: lay the stage-INVARIANT columns (H_emb|snr|rank) into the
        // packed feats_h ONCE (aux folds the variant (S,T) each stage). No invariant
        // weight split / le0_invp GEMM -- le0 is a single full-width GEMM. Hoisted onto
        // s_frob like the le0Cache partial (rZF/aux idle-SM shadow), but ONE node vs
        // le0Cache's two (k_feats_inv + partial GEMM). Writes only the invariant packed
        // positions {[0,HEMB), snr, rank}; aux owns the variant run [HEMB,HEMB+kVar).
        if (invariant_features_ready())
        {
            return;
        }
        if (feat_aux_full()) {
            auto launch = [&](auto rpb_c) {
                constexpr int RPB = decltype(rpb_c)::value;
                dim3 blk(Cfg::kNAnt, RPB);
                const auto g = ceil_div(ue_rows, RPB);
                (void)ml_bfw_1::launch_kernel<
                    m3::k_feats_inv_h<Cfg, RPB, half, float, PACKD>>(
                    dim3(g), blk, 0, st, Hemb, d_snr, feats_h, B,
                    d_offsets, off_stride);
            };
            switch (featRpb) {
                case 1: launch(std::integral_constant<int, 1>{}); break;
                case 2: launch(std::integral_constant<int, 2>{}); break;
                case 8: launch(std::integral_constant<int, 8>{}); break;
                default: launch(std::integral_constant<int, 4>{}); break;
            }
            return;
        }
        if (!le0_cache_on()) return;
        constexpr int DLOCH = Cfg::kDLocalHidden;
        auto launch = [&](auto rpb_c) {
            constexpr int RPB = decltype(rpb_c)::value;
            dim3 blk(Cfg::kNAnt, RPB);
            const auto g = ceil_div(ue_rows, RPB);
            (void)ml_bfw_1::launch_kernel<
                m3::k_feats_inv<Cfg, RPB, half, float, PACKD>>(
                dim3(g), blk, 0, st, Hemb, d_snr, feats_inv, B,
                d_offsets, off_stride);
        };
        switch (featRpb) {
            case 1: launch(std::integral_constant<int, 1>{}); break;
            case 2: launch(std::integral_constant<int, 2>{}); break;
            case 8: launch(std::integral_constant<int, 8>{}); break;
            default: launch(std::integral_constant<int, 4>{}); break;
        }
        // le0_invp = feats_inv @ W_inv^T (no bias, no activation; folded into the
        // per-stage variant GEMM's preadd epilogue in stage_local).
        linear(st, feats_inv, w.le0_w_inv, nullptr, le0_invp, ue_rows, kInv, DLOCH, 0, -1, locMwWm);
    }
    void stage_feat(cudaStream_t st) {
        if (body_all_signature())
        {
            return;
        }
        namespace m3 = ml_bfw_1::layers::m3;
        // Full-width aux-feats fold: aux wrote this stage's variant (S,T) columns of the
        // packed feats_h and stage_le0_inv laid the invariant columns once, so feats_h is
        // complete -- no per-stage extraction node (same elimination as le0Cache's auxFeats
        // path, but le0 stays a single full-width GEMM). ML_M3_AUX_FEATS=0 => feat_aux_full
        // false => the splitFeat k_conv_h_feats_from_embed path below runs (A/B fallback).
        if (feat_aux_full()) return;
        // le0 invariant-column CSE: the per-stage feature work is ONLY the
        // stage-varying (S,T) block -> feats_var; the invariant (H_emb,snr,rank)
        // block and its le0 partial were cached once by stage_le0_inv.
        if (le0_cache_on()) {
            // le0 variant-feature fusion: pg::aux_pad already wrote feats_var from the
            // D x D (S,T) it held in registers, so the per-stage extraction node is gone
            // from the serial chain. ML_M3_AUX_FEATS=0 restores the standalone kernel.
            if (auxFeats) return;
            auto launch = [&](auto rpb_c) {
                constexpr int RPB = decltype(rpb_c)::value;
                dim3 blk(Cfg::kNAnt, RPB);
                const auto g = ceil_div(ue_rows, RPB);
                (void)ml_bfw_1::launch_kernel<
                    m3::k_feats_var<Cfg, RPB, half, PACKD>>(
                    dim3(g), blk, 0, st, d_S0, d_T0, feats_var, B);
            };
            switch (featRpb) {
                case 1: launch(std::integral_constant<int, 1>{}); break;
                case 2: launch(std::integral_constant<int, 2>{}); break;
                case 8: launch(std::integral_constant<int, 8>{}); break;
                default: launch(std::integral_constant<int, 4>{}); break;
            }
            return;
        }
        // splitFeat: H_emb was hoisted to stage_hembed (once per inference); here we
        // only assemble each stage's feats from the cached embed + the S/T/snr/rank
        // tail. Bit-identical to the fused kernel, minus the redundant channel conv.
        if (splitFeat) {
            auto launch = [&](auto rpb_c) {
                constexpr int RPB = decltype(rpb_c)::value;
                dim3 blk(Cfg::kNAnt, RPB);
                const auto g = ceil_div(ue_rows, RPB);
                (void)ml_bfw_1::launch_kernel<
                    m3::k_conv_h_feats_from_embed<Cfg, RPB, half, float, PACKD>>(
                    dim3(g), blk, 0, st, Hemb, d_S0, d_T0, d_snr, feats_h,
                    B, d_offsets, off_stride);
            };
            switch (featRpb) {
                case 1: launch(std::integral_constant<int, 1>{}); break;
                case 2: launch(std::integral_constant<int, 2>{}); break;
                case 8: launch(std::integral_constant<int, 8>{}); break;
                default: launch(std::integral_constant<int, 4>{}); break;
            }
            return;
        }
        auto launch = [&](auto rpb_c) {
            constexpr int RPB = decltype(rpb_c)::value;
            dim3 blk(Cfg::kNAnt, RPB);
            const auto g = ceil_div(ue_rows, RPB);
            if (featHStage)
                (void)ml_bfw_1::launch_kernel<
                    m3::k_conv_h_feature_extract<Cfg, RPB, half, half, true, PACKD>>(
                    dim3(g), blk, 0, st, d_H, d_S0, d_T0, d_snr, w.hconv_w,
                    w.hconv_b, feats_h, B, Kdim, d_offsets, off_stride);
            else
                (void)ml_bfw_1::launch_kernel<
                    m3::k_conv_h_feature_extract<Cfg, RPB, half, half, false, PACKD>>(
                    dim3(g), blk, 0, st, d_H, d_S0, d_T0, d_snr, w.hconv_w,
                    w.hconv_b, feats_h, B, Kdim, d_offsets, off_stride);
        };
        switch (featRpb) {
            case 1: launch(std::integral_constant<int, 1>{}); break;
            case 2: launch(std::integral_constant<int, 2>{}); break;
            case 8: launch(std::integral_constant<int, 8>{}); break;
            default: launch(std::integral_constant<int, 4>{}); break;
        }
    }
    void stage_local(cudaStream_t st) {
        if (body_all_signature())
        {
            return;
        }
        constexpr int DLOCH = Cfg::kDLocalHidden, DLOC = Cfg::kDLocal;
        // le0 invariant-column CSE: only the stage-varying K=kVar GEMM runs per
        // stage; the cached invariant partial le0_invp (built once by stage_le0_inv)
        // is folded into the accumulator before GELU via the mw preadd epilogue:
        //   le_h = GELU( feats_var @ W_var^T + le0_invp + le0_b ).
        // This is a reassociation of the full le0 GEMM (variant | invariant columns
        // partition the packed 29-col input exactly). le2 is unchanged.
        if (le0_cache_on()) {
            linear(st, feats_var, w.le0_w_var, w.le0_b, le_h, ue_rows, kVar, DLOCH, 1, -1, locMwWm,
                   nullptr, le0_invp);
            linear(st, le_h, w.le2_w, w.le2_b, ue_local, ue_rows, DLOCH, DLOC, 0, -1, locMwWm);
            return;
        }
        // Fused local_encoder MLP: one k_le_tc_mw launch does GEMM1(GELU) -> GEMM2 with the
        // hidden le_h resident in per-warp shared (no L2 round-trip, no second launch). WM is
        // grid-shape driven (loc_fuse_wm) since the fused kernel cannot split-K to fill SMs.
        // Reads the SAME feats_h the two-GEMM le0 does (K=kDFeatStg) -> bit-identical output.
        if (loc_fuse_on()) {
            namespace m1 = ml_bfw_1::layers::m1;
            constexpr int NT1 = DLOCH / 16;
            const int nK = ceil_div(kDFeatStg, 16);
            auto launch = [&](auto wm_c) {
                constexpr int WM = decltype(wm_c)::value;
                const size_t sh = (size_t)(NT1 + WM) * nK * 256 * sizeof(half);
                dim3 g(ceil_div(ue_rows, 16 * WM)), blk(32, WM);
                (void)ml_bfw_1::launch_kernel<
                    m1::k_le_tc_mw<Cfg, WM, half, half, half>>(
                    g, blk, static_cast<unsigned int>(sh), st, feats_h,
                    w.le0_w, w.le0_b, w.le2_w, w.le2_b, ue_local,
                    ue_rows, kDFeatStg);
            };
            switch (loc_fuse_wm()) {
                case 8: launch(std::integral_constant<int, 8>{}); break;
                case 4: launch(std::integral_constant<int, 4>{}); break;
                case 2: launch(std::integral_constant<int, 2>{}); break;
                default: launch(std::integral_constant<int, 1>{}); break;
            }
            return;
        }
        // The local_encoder GEMMs are the most grid-starved item in the body
        // (ncu waves 0.28-0.55): 64x64 tiled_sk emits very few M-tiles and adds a
        // split-K memset + atomic accumulate + a separate bias/act pass. The 16-row
        // mw path emits 4x the M-tiles (better SM fill) and fuses bias+GELU into the
        // GEMM epilogue -- no memset, no atomics, no epilogue launch.
        if (locMw && use_tc) {
            linear(st, feats_h, w.le0_w, w.le0_b, le_h, ue_rows, kDFeatStg, DLOCH, 1, -1, locMwWm);
            linear(st, le_h, w.le2_w, w.le2_b, ue_local, ue_rows, DLOCH, DLOC, 0, -1, locMwWm);
        } else {
            tiled_sk(st, feats_h, w.le0_w, w.le0_b, le_h, ue_rows, kDFeatStg, DLOCH, 1);
            lin_loc(st, le_h, w.le2_w, w.le2_b, ue_local, ue_rows, DLOCH, DLOC, 0);
        }
    }
    // K_hemb merge contract: the producer supplies this readiness predicate.
    // Standalone Body ablation materializes all original feature columns.
    // The same capture-time predicate selects the embedding producer and
    // tells Body to omit invariant stores. Body still owns both S/T stages.
    // body_all_signature pins the accepted capacity/reference arithmetic,
    // while B is the actual execution subset, including new P0 partitions.
    /** @return Whether embedding may produce invariants for fused Body or the AUX feature fold. */
    bool hemb_inv_fused_on() const {
#if ML_M3_ACC_FP32 || ML_M3_REDUCE_FP32
        return false;
#else
        // Uniform rank-two AUX owns the variant columns, so embedding can
        // supply invariants even when the existing attention/head fusion stays.
        const bool auxiliaryEmbedding = bodyAllRequested && bodyAllHardware && feat_aux_full()
            && (modelCapacity == 136 || modelCapacity == 408 || modelCapacity == 812);
        return hembInvRequested && (body_all_signature() != 0 || auxiliaryEmbedding) &&
               Cfg::kNAnt == 64 && Cfg::kDMax == 4 &&
               Cfg::kHConvCh == 8 && Cfg::kHEmb == 8;
#endif
    }
    /** @return Whether the selected embedding producer supplies invariant features. */
    bool invariant_features_ready() const { return hemb_inv_fused_on(); }

    /**
     * Select the captured split-K factor using reference arithmetic extents.
     * @param[in] input Projection input width.
     * @param[in] output Projection output width.
     * @return Supported split-K factor (1, 2 or 4).
     */
    int body_all_linear_ks(int input, int output) const {
        return txMwKs ? selectProjectionSplitK(
            {input, output, arithmetic_rows(ue_rows), smCount}) : 1;
    }
    /** @return Whether the compiled dimensions support FP32 head-fold arithmetic. */
    static constexpr bool head_fold_shape() {
        constexpr int dkv = Cfg::kNKv * Cfg::kDHead;
        constexpr int nqkv = Cfg::kDUe + 2 * dkv;
        return Cfg::kNKv == 1 && Cfg::kNHeads * Cfg::kDHead == 32 &&
            dkv == Cfg::kDHead && Cfg::kDHead <= 16 && Cfg::kNActive % 16 == 0 &&
            Cfg::kTPerUe == 2 && Cfg::kDUe <= 32 && Cfg::kNPerUeOut % 16 == 0 &&
            Cfg::kDLocal % 16 == 0 && Cfg::kDFfn % 16 == 0 &&
            Cfg::kDUe % 16 == 0 && nqkv % 16 == 0;
    }

    /**
     * Select the reference FP32 attention/head-fold arithmetic at capture time.
     * @param[in] useTc Whether attention selected the tensor-core path.
     * @param[in] fuseTailTc Whether that path includes the transformer tail.
     * @return True only for the unmasked, shape-compatible small-batch route.
     * This predicate does not enable the global FP32 precision overrides.
     */
    bool head_fold_on(bool useTc, bool fuseTailTc) const {
        const int foldNumerator = arithmetic_exposed_tail() ? 8 : 6;
        return head_fold_shape() && headFold && fuseTailTc && useTc && elideD2S && noPad &&
            attnKvReg && !partial() && smCount > 0 && attnCapTc > 0 &&
            5 * arithmetic_batch() < foldNumerator * attnCapTc;
    }

    // Decimal digits encode the captured LE0/LE2/OH0/OH2 split-K tuple.
    // 11111 additionally identifies the original N16/c822 LN1-fold path.
    /**
     * Identify a qualified full-body specialization without launching work.
     * @return Encoded split-K signature, or zero for an unsupported precision,
     * hardware, canvas, capacity, buffer or fusion configuration.
     */
    int body_all_signature() const {
#if ML_M3_ACC_FP32 || ML_M3_REDUCE_FP32
        // Full-body requires the default precision contract, including its
        // internal FP32 head-fold variant. Overrides keep every fallback stage.
        return 0;
#else
        if (!(bodyAllRequested && bodyAllHardware && B > 0 && use_fuse && use_tc &&
              noPad && (!partial() || maskFused) &&
              (rawRanks == nullptr || rawRankStride > 0) &&
              splitFeat && !le0_cache_on() && locMw && locMwWm == 8 &&
              !txSk && txMw && kTxMwW == 8 && txMwStg && txMwPipe && txMwKsPipe &&
              txMwPipeMinKt == 2 && filmCache && elideD2S && fuseMu &&
              qkvFuse && attnWarp && attnSmem && attnKvReg && attnAvTc &&
              txFuseQkvTc && txFuseOproj && txFuseTail && txFuseTailTc &&
              txAddlnFfn && fuseLn && ln1_fuse_on() && tc_attention_on() &&
              ((reinterpret_cast<size_t>(w.mu0_w) & 15) == 0)))
        {
            return 0;
        }
        if constexpr (Cfg::kDUe != 32 || Cfg::kDFfn != 32 || Cfg::kDLocalHidden != 32 ||
                      Cfg::kDLocal != 64 || Cfg::kNPerUeOut != 48 ||
                      Cfg::kNHeads != 4 || Cfg::kNKv != 1)
        {
            return 0;
        }
        // Baseline-sized windows retain execution-B arithmetic and the existing
        // bucket/SM partition. Admit only split-K tuples instantiated below.
        if ((modelCapacity == 136 || modelCapacity == 408 || modelCapacity == 812)
            && arithmeticPolicy.referenceBatch() == 0) {
            // linear() must select its multi-warp path before its KS heuristic
            // applies, including explicitly lowered attention thresholds.
            if (ceil_div(ue_rows, 16) < locMwWm)
            {
                return 0;
            }
            if (loc_fuse_on() || oh_fuse_on() || ln1_megafold_on() || !filmBcast)
            {
                return 0;
            }
            const int signature = 1000 * body_all_linear_ks(kDFeatStg, 32)
                + 100 * body_all_linear_ks(32, 64)
                + 10 * body_all_linear_ks(64, 64) + body_all_linear_ks(64, 48);
            if constexpr (Cfg::kNUe == 16 && PACKD == 2)
            {
                return signature == 2111 || signature == 1111 ? signature : 0;
            }
            if constexpr (Cfg::kNUe == 8 && PACKD == 2)
            {
                return signature == 2222 || signature == 2111 || signature == 2112 ? signature : 0;
            }
            if constexpr (Cfg::kNUe == 4 && PACKD == 4)
            {
                return signature == 4244 || signature == 4224 || signature == 4222 || signature == 2112 || signature == 1111 ? signature : 0;
            }
            if constexpr (Cfg::kNUe == 8 && PACKD == 4)
            {
                return signature == 4222 || signature == 2111 || signature == 1111 ? signature : 0;
            }
            return 0;
        }
        if (!maskFused || !partial() || rawRanks == nullptr || feat_aux_full())
        {
            return 0;
        }
        // Reference arithmetic belongs to the M3 canvas/capacity. A newly
        // scheduled subset changes execution B, not these split-K decisions.
        const int referenceBatch = arithmetic_batch();
        int expected = 0;
        if constexpr (Cfg::kNUe == 16 && PACKD == 2) {
            if (modelCapacity == 137 && referenceBatch == 137)
            {
                expected = 2111;
            }
            if (modelCapacity == 411 && referenceBatch == 411)
            {
                expected = 1111;
            }
            if (modelCapacity == 822 && referenceBatch == 822)
            {
                expected = 11111;
            }
        } else if constexpr (Cfg::kNUe == 8 && PACKD == 2) {
            if (modelCapacity == 137 && referenceBatch == 137)
            {
                expected = 2222;
            }
            if (modelCapacity == 411 && referenceBatch == 247)
            {
                expected = 2111;
            }
            if (modelCapacity == 411 && referenceBatch == 164)
            {
                expected = 2112;
            }
            if (modelCapacity == 822 && (referenceBatch == 256 || referenceBatch == 283))
            {
                expected = 2111;
            }
        } else if constexpr (Cfg::kNUe == 4 && PACKD == 4) {
            if (modelCapacity == 137 && referenceBatch == 137)
            {
                expected = 4244;
            }
            if (modelCapacity == 411 && referenceBatch == 411)
            {
                expected = 2112;
            }
            if (modelCapacity == 822 && referenceBatch == 822)
            {
                expected = 1111;
            }
        } else if constexpr (Cfg::kNUe == 8 && PACKD == 4) {
            if (modelCapacity == 137 && referenceBatch == 137)
            {
                expected = 4222;
            }
            if (modelCapacity == 411 && referenceBatch == 411)
            {
                expected = 1111;
            }
            if (modelCapacity == 822 && referenceBatch == 822)
            {
                expected = 1111;
            }
        }
        if (!expected)
        {
            return 0;
        }
        if (expected == 11111)
        {
            return loc_fuse_on() && oh_fuse_on() && ln1_megafold_on() ? expected : 0;
        }
        if (loc_fuse_on() || oh_fuse_on() || ln1_megafold_on() || !filmBcast)
        {
            return 0;
        }
        const int observed = 1000 * body_all_linear_ks(kDFeatStg, 32) +
                             100 * body_all_linear_ks(32, 64) +
                              10 * body_all_linear_ks(64, 64) + body_all_linear_ks(64, 48);
        return observed == expected ? expected : 0;
#endif
    }

    /**
     * Enqueue a full-body variant or prepare its function at initialization.
     * @tparam L0, L2, H0, H2 Captured local/output projection split-K factors.
     * @tparam LN Whether to fold LN1 into the attention prologue.
     * @tparam Apply Whether to consume FiLM caches from the first stage.
     * @tparam HeadFold Preserve the reference FP32 small-batch head-fold arithmetic.
     * @tparam Samples Independent samples per CTA; the dispatch owns divisibility.
     * @tparam Prepare Resolve/load functions without consuming device inputs.
     * @tparam WarpsPerSample Number of warps assigned to each independent sample.
     * @param[in] st Caller-owned explicit stream, unused during preparation.
     * @return True on successful enqueue; false on an unsupported precision or
     * launch failure (also retained by the launch-error recorder).
     */
    template <int L0, int L2, int H0, int H2, bool LN, bool Apply, bool HeadFold = false,
              int Samples = 1, bool Prepare = false, int WarpsPerSample = Samples == 2 ? 4 : 8>
    bool launch_body_all([[maybe_unused]] cudaStream_t st) {
#if ML_M3_ACC_FP32 || ML_M3_REDUCE_FP32
        return false;
#else
        namespace m1 = ml_bfw_1::layers::m1;
        auto launch = [&](auto masked) {
        constexpr bool Mask = decltype(masked)::value;
        constexpr int BodyWarps = WarpsPerSample;
        constexpr auto kernel =
            m1::k_mqa_attention_body_all<Cfg, PACKD, L0, L2, H0, H2, LN, Apply,
                                        Cfg::kNActive, BodyWarps, half, true, true, Mask, HeadFold, Samples>;
        if constexpr (Prepare) {
            const auto function = ml_bfw_1::kernel_function<kernel>();
            return function != nullptr &&
                cuFuncLoad(reinterpret_cast<CUfunction>(function)) == CUDA_SUCCESS;
        }
        return ml_bfw_1::launch_kernel<kernel>(
                dim3(B / Samples), dim3(32, BodyWarps * Samples), 0, st, LN ? filmed : n1, ctx, B,
                w.o_w, w.o_b, w.qkv_w, w.qkv_b, filmed,
                w.n2_w, w.n2_b, w.l1_w, w.l1_b, w.l2_w, w.l2_b,
                Cfg::kLnEps, txReasmPad, 1, LN ? w.n1_w : nullptr, LN ? w.n1_b : nullptr,
                n_act, d_nact, nact_stride, ue_local, d_snr,
                w.g0_w, w.g0_b, w.g2_w, w.g2_b, w.b0_w, w.b0_b, w.b2_w, w.b2_b,
                tokens, film_gcache, film_bcache, w.n1_w, w.n1_b,
                feats_h, w.le0_w, w.le0_b, w.le2_w, w.le2_b, le_h,
                w.oh0_w, w.oh0_b, w.oh2_w, w.oh2_b, w.mu0_w, w.mu0_b, w.mu2_w, w.mu2_b,
                oh0, raw, mu, pooled, mu_raw, rawRanks, rawRankStride,
                Hemb, d_S0, d_T0, d_offsets, off_stride, invariant_features_ready(),
                feat_aux_full()) == CUDA_SUCCESS;
        };
        if constexpr (HeadFold)
        {
            return launch(std::false_type{});
        }
        else if constexpr (Prepare) {
            const bool full = launch(std::false_type{});
            const bool masked = launch(std::true_type{});
            return full && masked;
        }
        else
        {
            return partial() ? launch(std::true_type{}) : launch(std::false_type{});
        }
#endif
    }
    /**
     * Visit one captured projection tuple for launch or initialization.
     * @tparam Code Decimal LE0/LE2/OH0/OH2 tuple; 11111 also folds LN1.
     * @tparam Apply Whether the second stage consumes cached FiLM coefficients.
     * @tparam HeadFold Select the reference FP32 attention/head-fold arithmetic.
     * @tparam Samples Independent samples within one CTA.
     * @tparam Prepare Load the function without consuming input buffers or stream.
     * @tparam WarpsPerSample Warps assigned to each sample, selected before launch.
     * @param[in] st Caller-owned stream; unused during preparation.
     * @return Whether the function was loaded or enqueued successfully.
     */
    template <int Code, bool Apply, bool HeadFold, int Samples, bool Prepare,
              int WarpsPerSample = Samples == 2 ? 4 : 8>
    bool body_all_variant(cudaStream_t st) {
        return launch_body_all<(Code / 1000) % 10, (Code / 100) % 10,
                               (Code / 10) % 10, Code % 10, (Code >= 10000),
                               Apply, HeadFold, Samples, Prepare, WarpsPerSample>(st);
    }

    /**
     * Select sample packing for an already-qualified half full-body launch.
     * The FP32 head-fold is selected separately and always owns one sample.
     * This only packs work inside a CTA; graph partitions and streams are unchanged.
     * @return One sample for small/odd batches or unsupported canvases/precision;
     * two samples for qualified even N4 rank-four batches.
     */
    int body_all_sample_count() const noexcept {
#if ML_M3_ACC_FP32 || ML_M3_REDUCE_FP32
        return 1;
#else
        if constexpr (Cfg::kNUe == 4 && PACKD == 4) {
            return B >= 136 && B % 2 == 0 ? 2 : 1;
        }
        return 1;
#endif
    }

    /**
     * Apply the same specialization table to preload and runtime dispatch.
     * @tparam Prepare Load every reachable mask/stage/arithmetic variant when true.
     * @tparam Codes Qualified projection signatures for this canvas.
     * @param[in] st Caller-owned stream, ignored during preparation.
     * @param[in] signature Selected projection signature, ignored during preparation.
     * @param[in] codes Compile-time list of qualified signatures.
     * @return Preparation status, or whether the selected kernel was enqueued.
     */
    template <bool Prepare, int... Codes>
    bool dispatch_body_signatures(cudaStream_t st, int signature,
                                  [[maybe_unused]] std::integer_sequence<int, Codes...> codes) {
        auto visit = [&](auto code) {
            constexpr int Code = decltype(code)::value;
            if constexpr (!Prepare) {
                if (signature != Code)
                {
                    return false;
                }
            }
            auto stage = [&](auto apply) {
                constexpr bool Apply = decltype(apply)::value;
                bool ready = true;
                if constexpr (head_fold_shape() && Code < 10000) {
                    if constexpr (Prepare)
                    {
                        ready = body_all_variant<Code, Apply, true, 1, true>(st) && ready;
                    }
                    else if (head_fold_on(true, true))
                    {
                        return body_all_variant<Code, Apply, true, 1, false>(st);
                    }
                }
                if constexpr (Cfg::kNUe == 4 && PACKD == 4) {
                    if constexpr (Prepare) {
                        ready = body_all_variant<Code, Apply, false, 2, true>(st) && ready;
                        ready = body_all_variant<Code, Apply, false, 2, true, 8>(st) && ready;
                    }
                    else if (B == 136)
                    {
                        return body_all_variant<Code, Apply, false, 2, false, 8>(st);
                    }
                    else if (body_all_sample_count() == 2)
                    {
                        return body_all_variant<Code, Apply, false, 2, false>(st);
                    }
                }
                return body_all_variant<Code, Apply, false, 1, Prepare>(st) && ready;
            };
            if constexpr (Prepare) {
                const bool first = stage(std::false_type{});
                const bool second = stage(std::true_type{});
                return first && second;
            }
            else
            {
                return curStg > 0 ? stage(std::true_type{}) : stage(std::false_type{});
            }
        };
        if constexpr (Prepare) {
            bool ready = true;
            // Evaluate every function even when an earlier load failed.
            ((ready = visit(std::integral_constant<int, Codes>{}) && ready), ...);
            return ready;
        }
        else
        {
            return (visit(std::integral_constant<int, Codes>{}) || ...);
        }
    }

    /**
     * Select the qualified signature table for the compiled canvas.
     * @tparam Prepare Whether to load every variant during initialization.
     * @param[in] st Caller-owned stream, unused for preparation.
     * @param[in] signature Encoded split-K tuple, unused for preparation.
     * @return Preparation success, or the result of the selected launch.
     */
    template <bool Prepare>
    bool dispatch_body_all_impl([[maybe_unused]] cudaStream_t st, [[maybe_unused]] int signature) {
#if ML_M3_ACC_FP32 || ML_M3_REDUCE_FP32
        return false;
#else
        if constexpr (Cfg::kNUe == 16 && PACKD == 2)
        {
            return dispatch_body_signatures<Prepare>(st, signature,
                                                     std::integer_sequence<int, 2111, 1111, 11111>{});
        }
        else if constexpr (Cfg::kNUe == 8 && PACKD == 2)
        {
            return dispatch_body_signatures<Prepare>(st, signature,
                                                     std::integer_sequence<int, 2222, 2111, 2112>{});
        }
        else if constexpr (Cfg::kNUe == 4 && PACKD == 4)
        {
            return dispatch_body_signatures<Prepare>(st, signature,
                                                     std::integer_sequence<int, 4244, 4224, 4222, 2112, 1111>{});
        }
        else if constexpr (Cfg::kNUe == 8 && PACKD == 4)
        {
            return dispatch_body_signatures<Prepare>(st, signature,
                                                     std::integer_sequence<int, 4222, 2111, 1111>{});
        }
        else
        {
            return Prepare;
        }
#endif
    }

    /**
     * Enqueue the selected signature using the current stage's FiLM mode.
     * @param[in] st Caller-owned explicit stream.
     * @param[in] signature Value returned by body_all_signature().
     * @return False for unsupported precision/signature or a failed enqueue.
     */
    bool dispatch_body_all(cudaStream_t st, int signature) {
        return dispatch_body_all_impl<false>(st, signature);
    }

    void stage_s2d(cudaStream_t st) {
        if (body_all_signature())
        {
            return;
        }
        namespace m1 = ml_bfw_1::layers::m1;
        constexpr int DUE = Cfg::kDUe, FH = Cfg::kFilmHidden, NACT = Cfg::kNActive;
        // Whether FiLM emits the LN1 output n1 in its epilogue. When the attention
        // megakernel folds LN1 into its QKV prologue (ln1_megafold_on), FiLM writes
        // filmed only and the n1 buffer is never materialized.
        const bool filmLn1 = ln1_fuse_on() && !ln1_megafold_on();
        if (use_fuse) {
            // One CTA per UE group (kTPerUe tokens share the SNR-derived FiLM
            // conditioning): block = kTPerUe*DUE threads (2 warps), lifting the
            // 1-warp/CTA occupancy cap and folding the per-token conditioning
            // recompute/reload into a single per-group compute. See
            // m1::k_snr_film_fused_grp.
            constexpr int TP = Cfg::kTPerUe, GBLK = TP * DUE;
            // Cross-stage CSE: a later WMMSE stage reuses the gamma/beta this body
            // produced in stage 0 (identical, since they depend only on the fixed
            // per-UE SNR). The apply kernel is barrier-free, so it also sheds the
            // fused kernel's CTA-barrier occupancy cap.
            if (filmCache && curStg > 0) {
                if (noPad) {
                    if (filmLn1) {
                        // Half2 / 2-groups-per-block FiLM apply: same layout as the h2 producer,
                        // widening the cold gamma/beta cache read (and the ue_local stage + the
                        // tokens/filmed/n1 stores) to 128-byte half2 wavefronts. Bit-identical to
                        // the scalar apply. Fallback to scalar for any non-M3 dims.
                        if constexpr (DUE == 32 && TP == 2 && (Cfg::kNUe % 2 == 0))
                            (void)ml_bfw_1::launch_kernel<
                                m1::k_snr_film_apply_grp_h2<Cfg, NACT, half, true>>(
                                dim3(atok_rows / (TP * 2)), dim3(GBLK), 0, st,
                                ue_local, film_gcache, film_bcache, filmed, tokens,
                                B, w.n1_w, w.n1_b, n1);
                        else
                            (void)ml_bfw_1::launch_kernel<
                                m1::k_snr_film_apply_grp<Cfg, NACT, half, true>>(
                                dim3(atok_rows / TP), dim3(GBLK), 0, st,
                                ue_local, film_gcache, film_bcache, filmed, tokens,
                                B, w.n1_w, w.n1_b, n1);
                    } else
                        (void)ml_bfw_1::launch_kernel<
                            m1::k_snr_film_apply_grp<Cfg, NACT, half, false>>(
                            dim3(atok_rows / TP), dim3(GBLK), 0, st,
                            ue_local, film_gcache, film_bcache, filmed, tokens, B,
                            nullptr, nullptr, nullptr);
                } else
                    (void)ml_bfw_1::launch_kernel<m1::k_snr_film_apply_grp<Cfg, Cfg::kNTok, half, false>>(
                        dim3(tok_rows / TP), dim3(GBLK), 0, st,
                        ue_local, film_gcache, film_bcache, filmed, tokens, B,
                        nullptr, nullptr, nullptr);
                return;
            }
            if (filmCache) {  // stage 0: fused compute + populate the cache
                if (noPad) {
                    if (filmLn1) {
                        if (filmBcast) {
                            // Half2 / 2-groups-per-block FiLM producer: one warp owns a group's 2
                            // sub-tokens (128-byte coalesced staging wavefronts vs 64-byte 16-bit),
                            // shed the shared broadcast + CTA barrier for register shuffles, and (with
                            // WCACHE) write the SAME FP16 gamma/beta cache the scalar producer does.
                            // Bit-identical to the BCAST scalar kernel. Grid = groups/2 (2 groups per
                            // 2-warp CTA); valid for every M3 shape (kNUe even -> groups even). The
                            // scalar BCAST kernel is the fallback for any non-M3 dims.
                            if constexpr (DUE == 32 && TP == 2 && (Cfg::kNUe % 2 == 0))
                                (void)ml_bfw_1::launch_kernel<
                                    m1::k_snr_film_fused_grp_h2<Cfg, NACT, half, half,
                                                                true, true, true>>(
                                    dim3(atok_rows / (TP * 2)), dim3(GBLK), 0, st,
                                    ue_local, d_snr, w.g0_w, w.g0_b, w.g2_w, w.g2_b,
                                    w.b0_w, w.b0_b, w.b2_w, w.b2_b, filmed, tokens, B,
                                    film_gcache, film_bcache, w.n1_w, w.n1_b, n1);
                            else
                                (void)ml_bfw_1::launch_kernel<
                                    m1::k_snr_film_fused_grp<Cfg, NACT, half, half,
                                                             true, true, true>>(
                                    dim3(atok_rows / TP), dim3(GBLK), 0, st,
                                    ue_local, d_snr, w.g0_w, w.g0_b, w.g2_w, w.g2_b,
                                    w.b0_w, w.b0_b, w.b2_w, w.b2_b, filmed, tokens, B,
                                    film_gcache, film_bcache, w.n1_w, w.n1_b, n1);
                        } else
                            (void)ml_bfw_1::launch_kernel<
                                m1::k_snr_film_fused_grp<Cfg, NACT, half, half,
                                                         true, true, false>>(
                                dim3(atok_rows / TP), dim3(GBLK), 0, st,
                                ue_local, d_snr, w.g0_w, w.g0_b, w.g2_w, w.g2_b,
                                w.b0_w, w.b0_b, w.b2_w, w.b2_b, filmed, tokens, B,
                                film_gcache, film_bcache, w.n1_w, w.n1_b, n1);
                    } else
                        (void)ml_bfw_1::launch_kernel<
                            m1::k_snr_film_fused_grp<Cfg, NACT, half, half, true, false, false>>(
                            dim3(atok_rows / TP), dim3(GBLK), 0, st,
                            ue_local, d_snr, w.g0_w, w.g0_b, w.g2_w, w.g2_b,
                            w.b0_w, w.b0_b, w.b2_w, w.b2_b, filmed, tokens, B,
                            film_gcache, film_bcache, nullptr, nullptr, nullptr);
                } else
                    (void)ml_bfw_1::launch_kernel<
                        m1::k_snr_film_fused_grp<Cfg, Cfg::kNTok, half, half, true, false, false>>(
                        dim3(tok_rows / TP), dim3(GBLK), 0, st,
                        ue_local, d_snr, w.g0_w, w.g0_b, w.g2_w, w.g2_b,
                        w.b0_w, w.b0_b, w.b2_w, w.b2_b, filmed, tokens, B,
                        film_gcache, film_bcache, nullptr, nullptr, nullptr);
                return;
            }
            if (noPad) {
                if (filmLn1) {
                    if (filmBcast)
                        (void)ml_bfw_1::launch_kernel<
                            m1::k_snr_film_fused_grp<Cfg, NACT, half, half,
                                                     false, true, true>>(
                            dim3(atok_rows / TP), dim3(GBLK), 0, st,
                            ue_local, d_snr, w.g0_w, w.g0_b, w.g2_w, w.g2_b,
                            w.b0_w, w.b0_b, w.b2_w, w.b2_b, filmed, tokens, B,
                            static_cast<half*>(nullptr), static_cast<half*>(nullptr),
                            w.n1_w, w.n1_b, n1);
                    else
                        (void)ml_bfw_1::launch_kernel<
                            m1::k_snr_film_fused_grp<Cfg, NACT, half, half,
                                                     false, true, false>>(
                            dim3(atok_rows / TP), dim3(GBLK), 0, st,
                            ue_local, d_snr, w.g0_w, w.g0_b, w.g2_w, w.g2_b,
                            w.b0_w, w.b0_b, w.b2_w, w.b2_b, filmed, tokens, B,
                            static_cast<half*>(nullptr), static_cast<half*>(nullptr),
                            w.n1_w, w.n1_b, n1);
                } else
                    (void)ml_bfw_1::launch_kernel<
                        m1::k_snr_film_fused_grp<Cfg, NACT, half, half, false, false, false>>(
                        dim3(atok_rows / TP), dim3(GBLK), 0, st,
                        ue_local, d_snr, w.g0_w, w.g0_b, w.g2_w, w.g2_b,
                        w.b0_w, w.b0_b, w.b2_w, w.b2_b, filmed, tokens, B,
                        nullptr, nullptr, nullptr, nullptr, nullptr);
            } else
                (void)ml_bfw_1::launch_kernel<m1::k_snr_film_fused_grp<Cfg, Cfg::kNTok, half, half, false, false, false>>(
                    dim3(tok_rows / TP), dim3(GBLK), 0, st,
                    ue_local, d_snr, w.g0_w, w.g0_b, w.g2_w, w.g2_b,
                    w.b0_w, w.b0_b, w.b2_w, w.b2_b, filmed, tokens, B,
                    nullptr, nullptr, nullptr, nullptr, nullptr);
            return;
        }
        (void)ml_bfw_1::launch_kernel<m1::k_depth_to_space<Cfg, half>>(
            dim3(ceil_div(B * Cfg::kNTok * DUE, 256)), dim3(256), 0, st,
            ue_local, tokens, B);
        (void)ml_bfw_1::launch_kernel<m1::k_snr_token_norm<Cfg, half>>(
            dim3(ceil_div(tok_rows, 256)), dim3(256), 0, st, d_snr, snr_n, B);
        linear(st, snr_n, w.g0_w, w.g0_b, gh, tok_rows, 1, FH, 1);
        linear(st, gh, w.g2_w, w.g2_b, gamma, tok_rows, FH, DUE, 0);
        linear(st, snr_n, w.b0_w, w.b0_b, bh, tok_rows, 1, FH, 1);
        linear(st, bh, w.b2_w, w.b2_b, beta, tok_rows, FH, DUE, 0);
        (void)ml_bfw_1::launch_kernel<m1::k_film_apply<half>>(
            dim3(ceil_div(tok_rows * DUE, 256)), dim3(256), 0, st,
            tokens, gamma, beta, filmed, tok_rows * DUE);
    }
    int addln_ffn_wm() const {
        const int lo = ceil_div(smCount, 2);
        if (txAddlnFfnWm > 0) {  // forced (A/B): [~0.5 wave, ~1.5 wave] window
            const int g = ceil_div(arithmetic_rows(atok_rows), 16 * txAddlnFfnWm);
            return (g >= lo && 2 * g <= 3 * smCount) ? txAddlnFfnWm : 0;
        }
        for (int wm : {4, 8}) {
            const int g = ceil_div(arithmetic_rows(atok_rows), 16 * wm);
            if (g <= smCount) return (g >= lo) ? wm : 0;
        }
        const int g8 = ceil_div(arithmetic_rows(atok_rows), 16 * 8);
        return (2 * g8 <= 3 * smCount && g8 >= lo) ? 8 : 0;
    }
    bool addln_ffn_on() const {
        if (!txAddlnFfn || !fuseLn || !use_tc || smCount <= 0) return false;
        if ((Cfg::kDUe % 16) || (Cfg::kDFfn % 16)) return false;
        return addln_ffn_wm() != 0;
    }
    bool ln1_fuse_on() const {
        if (!use_fuse || !lnWarp || !noPad || smCount <= 0) return false;
        if (Cfg::kDUe != 32) return false;
        return true;
    }
    // De-contention fold of the pre-attention LayerNorm (LN1) into the large-batch
    // attention megakernel's QKV prologue (gen170). Instead of the FiLM epilogue
    // writing a separate n1 = LN(filmed)*g+b buffer that the megakernel re-reads, the
    // megakernel loads `filmed` (which it already reads for the LN2 residual) and
    // recomputes n1 on-chip -- the last transformer-body producer->consumer round-trip
    // never touches L2/DRAM. Bit-identical to the FiLM LN1 epilogue. Gated to the
    // grid-full large-batch point (same launch-shape rule as the FFN/LE fusions), and
    // only where the megakernel actually takes the useTC FuseQkvTc FuseTailTc path so
    // FiLM never drops n1 for a branch that still reads it.
    bool ln1_megafold_on() const {
        if (!ln1_fuse_on()) return false;
        // Replicate stage_tx's EXACT local path selection so this gate is true iff the
        // LN1Fold megakernel branch (k_mqa_attention_smem<...,LN1Fold=true>) is actually
        // dispatched. FiLM drops n1 (filmLn1) only when this returns true, so a false
        // NEGATIVE is always safe (FiLM writes n1, the normal branch reads it); the danger
        // is a false POSITIVE where FiLM drops n1 but a different branch re-reads it.
        // gen171: the earlier member-flag approximation (qkvTc/tailTc) over-fired vs the
        // stage_tx locals -- it omitted noPad/NQKV%16/fuseOpTc/use_tc/kHeadFoldOk, so at the
        // batch-swept standalone Gate-1 B816 point FiLM dropped n1 while the dispatch fell to
        // the qkv-from-n1 path (linear(n1,...)) and read the unwritten n1 (78% L2 garbage).
        constexpr int DUE = Cfg::kDUe, DFFN = Cfg::kDFfn, DKV = Cfg::kNKv * Cfg::kDHead;
        constexpr int NQKV = DUE + 2 * DKV, NACT = Cfg::kNActive;
        const int tcCap = tx_tc_cap();
        const bool useTc = tx_use_tc(tcCap);
        const bool fuseQkvTc = txFuseQkvTc && attnAvTc && qkvFuse && attnWarp && attnSmem &&
                               noPad && attnKvReg && (DUE % 16 == 0) && (NQKV % 16 == 0) &&
                               useTc;
        const bool fuseOpTc = txFuseOproj && attnAvTc && qkvFuse && attnWarp && attnSmem &&
                              noPad && attnKvReg && (DUE % 16 == 0) && useTc;
        const bool fuseTailTc = fuseOpTc && txFuseTail && txFuseTailTc && txAddlnFfn && fuseLn &&
                                use_tc && (DUE == 32) && (DFFN % 16 == 0) && (DFFN <= DUE);
        if (!(noPad && attnKvReg && useTc && fuseQkvTc && fuseTailTc)) return false;
        // Head-fold consumes n1; FiLM must materialize it for that exact route.
        if (head_fold_on(useTc, fuseTailTc))
        {
            return false;
        }
        return ffn_fuse_grid_full();
    }
    // Fused transformer FFN (k_ffn_tc_mw) de-contention gate (gen167-0668). The
    // FFN1->FFN2 fusion keeps the hidden ffn1[R, kDFfn] resident in per-warp shared
    // instead of round-tripping it through L2/DRAM, removing one launch's fill/drain
    // bubble AND R*kDFfn fp16 write+read (13.4 MB at L32/B816). In single-stream
    // isolation the fusion is ~neutral-to-slightly-worse (ffn1 is L2-cached, larger
    // shared footprint lowers occupancy) -- which is why txFuseFfn defaults off. But
    // at large batch the body runs CONCURRENTLY with the memory-heavy physics stream
    // (Woodbury/rZF); removing the ffn1 traffic stops it contending for DRAM/L2 with
    // physics -- graph-level de-contention. Gated STRICTLY by launch shape: fire only
    // where the WM=8 fused grid is >=2 full waves deep. At one wave the fused FFN's
    // lower per-CTA occupancy is not yet covered by de-contention (L16/B816, L32/B408
    // regress). At >=2 waves (~204 CTAs) the body grid saturates SMs across resident
    // generations, hiding the occupancy cost, AND the co-scheduled physics is memory-
    // heavy enough that the freed ffn1 BW shortens the overlap -> L32/B816 wins. Purely
    // launch-shape driven (bit-identical to the two-GEMM path either way), not an
    // operating-point special case.
    bool ffn_fuse_grid_full() const {
        const int sm = smCount;
        return sm > 0 && ceil_div(ceil_div(arithmetic_rows(atok_rows), 16), 8) >= 2 * sm;
    }
    bool ffn_fuse_on() const {
        return use_tc && (Cfg::kDUe % 16 == 0) && (Cfg::kDFfn % 16 == 0) &&
               ffn_fuse_grid_full();
    }
    // WM for the fused FFN launch. Static-shared footprint is 24576 + WM*6144 B, so
    // WM=8 (72 KB) exceeds the 48 KB static cap; WM=4 (48 KB) is the largest that fits
    // and is still grid-full at every shape ffn_fuse_on() fires. Falls to 2 defensively.
    int ffn_fuse_wm() const {
        const int mtiles = ceil_div(arithmetic_rows(atok_rows), 16);
        const int sm = smCount;
        for (int wm : {4, 2}) if (sm > 0 && ceil_div(mtiles, wm) >= sm) return wm;
        return 2;
    }
    // Fused decode output_head (k_oh_tc_mw) de-contention gate -- the output-head analogue of
    // ffn_fuse_on()/loc_fuse_on(). The oh0->raw fusion keeps the hidden oh0[ue_rows, kDLocal]
    // resident in per-warp shared instead of round-tripping it through L2/DRAM between the two
    // projections, freeing that write+read of DRAM/L2 bandwidth (ue_rows*kDLocal fp16 each way,
    // ~1.7 MB one-way at L32/B816). Body-neutral in single-stream isolation (oh0 is L2-cached);
    // the win is graph-level de-contention against the concurrent memory-heavy physics stream
    // (Woodbury/rZF), exactly like the FFN (aslo-m3-ffn-decontention) fusion. Gated STRICTLY by
    // launch shape: fire only where the fused WM=4 grid is >= 2 full waves so its lower per-CTA
    // occupancy is hidden AND K/batch are large enough that the co-scheduled physics stream is
    // DRAM-heavy. ue_rows = B*kNUe, so ceil(ceil(ue_rows/16)/4) >= 2*smCount isolates L32/B816
    // among the six points (204 CTAs = 2.5 waves there; the next-largest, L32/B408 and L16/B816,
    // are 102 CTAs = 1.2 waves and do NOT fire). Purely launch-shape driven -> correct for every
    // shape (bit-identical to the two-GEMM path either way), not an operating-point case. Needs
    // 16-mult kDLocal/kNPerUeOut (64/48 for the rank-<=4 build); other kDMax fall to two-GEMM.
    bool oh_fuse_grid_full() const {
        const int sm = smCount;
        return sm > 0 && ceil_div(ceil_div(arithmetic_rows(ue_rows), 16), 4) >= 2 * sm;
    }
    bool oh_fuse_on() const {
        return use_tc && (Cfg::kDLocal % 16 == 0) && (Cfg::kNPerUeOut % 16 == 0) &&
               oh_fuse_grid_full();
    }
    // WM for the fused output-head launch. Static-shared footprint is
    // 2*(kDLocal*kDLocal + kNPerUeOut*kDLocal) + WM*(2*16*kDLocal*2 + 16*16*4) B, i.e. 14 KB +
    // WM*5 KB, so WM=4 (34 KB) is the largest that fits the 48 KB static cap and is grid-full at
    // every shape oh_fuse_on() fires (ceil(mtiles/4) >= smCount). WM=8 (54 KB) would exceed the
    // cap. Falls to 2 defensively if a future shape needs it.
    int oh_fuse_wm() const {
        const int mtiles = ceil_div(arithmetic_rows(ue_rows), 16);
        const int sm = smCount;
        for (int wm : {4, 2}) if (sm > 0 && ceil_div(mtiles, wm) >= sm) return wm;
        return 2;
    }
    void stage_tx(cudaStream_t st) {
        namespace m1 = ml_bfw_1::layers::m1;
        headFused = false;   // re-evaluated per call; set true only if the megakernel folds the decode heads
        rawMaskFused = false;
        if (const int signature = body_all_signature()) {
            const bool launched = dispatch_body_all(st, signature);
            headFused = launched;
            rawMaskFused = launched;
            return;
        }
        constexpr int DUE = Cfg::kDUe, DFFN = Cfg::kDFfn, DKV = Cfg::kNKv * Cfg::kDHead;
        constexpr int NQKV = DUE + 2 * DKV, NACT = Cfg::kNActive, LN_WPB = 8;
        const int R = atok_rows;
        const int tcCap = tx_tc_cap();
        const bool useTc = tx_use_tc(tcCap);
        const bool fuseOp = txFuseOproj && qkvFuse && attnWarp && attnSmem && noPad &&
                            attnKvReg && (DUE % 16 == 0) && tcCap > 0 && arithmetic_batch() < tcCap;
        const bool fuseTail = fuseOp && txFuseTail && txAddlnFfn && fuseLn && use_tc &&
                              (DUE == 32) && (DFFN % 16 == 0) && (DFFN <= DUE);
        const bool fuseQkv = txFuseQkv && qkvFuse && attnWarp && attnSmem && noPad &&
                             attnKvReg && (DUE % 16 == 0) && (NQKV % 16 == 0) &&
                             tcCap > 0 && arithmetic_batch() < tcCap;
        const bool fuseQkvTc = txFuseQkvTc && attnAvTc && qkvFuse && attnWarp && attnSmem &&
                               noPad && attnKvReg && (DUE % 16 == 0) && (NQKV % 16 == 0) &&
                               useTc;
        const bool fuseOpTc = txFuseOproj && attnAvTc && qkvFuse && attnWarp && attnSmem &&
                              noPad && attnKvReg && (DUE % 16 == 0) && useTc;
        const bool fuseTailTc = fuseOpTc && txFuseTail && txFuseTailTc && txAddlnFfn && fuseLn &&
                                use_tc && (DUE == 32) && (DFFN % 16 == 0) && (DFFN <= DUE);
        if (!ln1_fuse_on()) {
            if (lnWarp)
                (void)ml_bfw_1::launch_kernel<m1::k_layernorm_warp<LN_WPB, half, half>>(
                    dim3(ceil_div(R, LN_WPB)), dim3(32, LN_WPB), 0, st,
                    filmed, w.n1_w, w.n1_b, n1, R, DUE, Cfg::kLnEps);
            else
                (void)ml_bfw_1::launch_kernel<m1::k_layernorm<half, half>>(
                    dim3(R), dim3(64), 0, st, filmed, w.n1_w, w.n1_b,
                    n1, R, DUE, Cfg::kLnEps);
        }
        if (qkvFuse && attnWarp) {
            if (!fuseQkv && !fuseQkvTc)   // fused (scalar or TC): the attention prologue projects QKV on-chip from n1 (no node)
                linear(st, n1, w.qkv_w, w.qkv_b, qkv, R, DUE, NQKV, 0, txLinSk, txLinMwW);
            if (attnSmem) {
                dim3 blk(32, 8);
                int G = 1;
                if (!useTc && attnSplit && noPad && attnKvReg && NACT > 1 && arithmetic_batch() > 0 &&
                    attnCap >= 3 * arithmetic_batch()) {
                    G = attnCap / arithmetic_batch();
                    const int Gmax = (NACT + 7) / 8;     // <= ceil(S / 8 warps): keep warps busy
                    if (G > Gmax) G = Gmax;
                    if (G < 1) G = 1;
                }
                dim3 grd(B, G);
                const half* ain = fuseQkv ? n1 : qkv;
                const half* aqw = fuseQkv ? w.qkv_w : nullptr;
                const half* aqb = fuseQkv ? w.qkv_b : nullptr;
                headFused = false;
                bool headFoldTaken = false;
                {
                    constexpr int DKV_A = Cfg::kNKv * Cfg::kDHead;
                    constexpr int NQKV_A = Cfg::kDUe + 2 * DKV_A;
                    constexpr bool kHeadFoldOk = head_fold_shape();
                    if constexpr (kHeadFoldOk) {
                        if (head_fold_on(useTc, fuseTailTc)) {
                            const size_t attnShb = (size_t)NACT * Cfg::kDUe * sizeof(float) +
                                                   (size_t)NACT * DKV_A * sizeof(float) +
                                                   (size_t)Cfg::kNHeads * NACT * NACT * sizeof(half) +
                                                   (size_t)NACT * 16 * sizeof(half);
                            const size_t oprojShb = attnShb + (size_t)NACT * NQKV_A * sizeof(half);
                            const size_t tailShb = (size_t)8 * 256 * sizeof(float) +
                                                   (size_t)3 * 16 * Cfg::kDLocal * sizeof(half);
                            const size_t fuseShb = oprojShb > tailShb ? oprojShb : tailShb;
                            (void)ml_bfw_1::launch_kernel<
                                m1::k_mqa_attention_smem_tc<Cfg, NACT, 8, half,
                                                            true, true, true>>(
                                grd, blk, static_cast<unsigned int>(fuseShb), st,
                                n1, oproj, B, w.o_w, w.o_b, w.qkv_w, w.qkv_b,
                                filmed, w.n2_w, w.n2_b, w.l1_w, w.l1_b, w.l2_w,
                                w.l2_b, w.oh0_w, w.oh0_b, w.oh2_w, w.oh2_b,
                                w.mu0_w, w.mu0_b, w.mu2_w, w.mu2_b, ctx, raw, mu);
                            headFused = true;
                            headFoldTaken = true;
                        }
                    }
                }
                // A partial launch only reaches the two useTC variants below
                // (select_partial_path), which then take the runtime count.
                auto tcLn1Fold = [&](auto maskC) {
                    constexpr bool MK = decltype(maskC)::value;
                    (void)ml_bfw_1::launch_kernel<
                        m1::k_mqa_attention_smem<Cfg, NACT, 8, half, true, true, true, MK>>(
                        grd, blk, 0, st, filmed, ctx, B,
                        fuseOpTc ? w.o_w : nullptr, fuseOpTc ? w.o_b : nullptr,
                        w.qkv_w, w.qkv_b,
                        filmed, w.n2_w, w.n2_b, w.l1_w, w.l1_b, w.l2_w, w.l2_b,
                        Cfg::kLnEps, txReasmPad, 1, w.n1_w, w.n1_b, n_act, d_nact, nact_stride);
                };
                auto tcAttn = [&](auto maskC) {
                    constexpr bool MK = decltype(maskC)::value;
                    (void)ml_bfw_1::launch_kernel<
                        m1::k_mqa_attention_smem<Cfg, NACT, 8, half, true, true, false, MK>>(
                        grd, blk, 0, st, fuseQkvTc ? n1 : qkv,
                        fuseTailTc ? ctx : (fuseOpTc ? oproj : attn), B,
                        fuseOpTc ? w.o_w : nullptr, fuseOpTc ? w.o_b : nullptr,
                        fuseQkvTc ? w.qkv_w : nullptr, fuseQkvTc ? w.qkv_b : nullptr,
                        fuseTailTc ? filmed : nullptr, fuseTailTc ? w.n2_w : nullptr, fuseTailTc ? w.n2_b : nullptr,
                        fuseTailTc ? w.l1_w : nullptr, fuseTailTc ? w.l1_b : nullptr,
                        fuseTailTc ? w.l2_w : nullptr, fuseTailTc ? w.l2_b : nullptr, Cfg::kLnEps, txReasmPad,
                        1, nullptr, nullptr, n_act, d_nact, nact_stride);
                };
                auto maskedOrNot = [&](auto launch) {
                    if (partial()) { launch(std::true_type{}); return; }
                    launch(std::false_type{});
                };
                if (headFoldTaken) { /* whole tail incl. decode folded into the megakernel */ }
                else if (noPad && attnKvReg && useTc && fuseQkvTc && fuseTailTc && ln1_megafold_on())
                {
                    // LN1 de-contention fold (gen170): `filmed` carries the QKV input and
                    // the megakernel recomputes n1 = LN(filmed)*g+b on-chip (LN1Fold=true),
                    // so the separate n1 buffer never round-trips L2/DRAM. filmed is also
                    // the fused-tail residual source (t_film). Bit-identical to FiLM's LN1.
                    maskedOrNot(tcLn1Fold);
                }
                else if (noPad && attnKvReg && useTc)
                {
                    maskedOrNot(tcAttn);
                }
                else if (noPad && attnKvReg && fuseOp)
                    (void)ml_bfw_1::launch_kernel<
                        m1::k_mqa_attention_smem<Cfg, NACT, 8, half, true, false>>(
                        grd, blk, 0, st, ain, fuseTail ? ctx : oproj, B,
                        w.o_w, w.o_b, aqw, aqb, fuseTail ? filmed : nullptr,
                        fuseTail ? w.n2_w : nullptr, fuseTail ? w.n2_b : nullptr,
                        fuseTail ? w.l1_w : nullptr, fuseTail ? w.l1_b : nullptr,
                        fuseTail ? w.l2_w : nullptr, fuseTail ? w.l2_b : nullptr,
                        Cfg::kLnEps, 1, txScalarOfold, nullptr, nullptr, NACT, nullptr, 0);
                else if (noPad && attnKvReg)
                    (void)ml_bfw_1::launch_kernel<
                        m1::k_mqa_attention_smem<Cfg, NACT, 8, half, true, false>>(
                        grd, blk, 0, st, ain, attn, B,
                        static_cast<const half*>(nullptr), static_cast<const half*>(nullptr),
                        aqw, aqb, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                        nullptr, 0.0F, 1, 1, nullptr, nullptr, NACT, nullptr, 0);
                else if (noPad)
                    (void)ml_bfw_1::launch_kernel<
                        m1::k_mqa_attention_smem<Cfg, NACT, 8, half, false>>(
                        grd, blk, 0, st, qkv, attn, B, nullptr, nullptr, nullptr,
                        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                        nullptr, 0.0F, 1, 1, nullptr, nullptr, NACT, nullptr, 0);
                else if (attnKvReg)
                    (void)ml_bfw_1::launch_kernel<
                        m1::k_mqa_attention_smem<Cfg, Cfg::kNTok, 8, half, true>>(
                        grd, blk, 0, st, qkv, attn, B, nullptr, nullptr, nullptr,
                        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                        nullptr, 0.0F, 1, 1, nullptr, nullptr, Cfg::kNTok, nullptr, 0);
                else
                    (void)ml_bfw_1::launch_kernel<
                        m1::k_mqa_attention_smem<Cfg, Cfg::kNTok, 8, half, false>>(
                        grd, blk, 0, st, qkv, attn, B, nullptr, nullptr, nullptr,
                        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                        nullptr, 0.0F, 1, 1, nullptr, nullptr, Cfg::kNTok, nullptr, 0);
            } else if (noPad) {
                (void)ml_bfw_1::launch_kernel<m1::k_mqa_attention_warp_fused<Cfg, NACT, half>>(
                    dim3(R), dim3(32), 0, st, qkv, attn, B);
            } else {
                (void)ml_bfw_1::launch_kernel<m1::k_mqa_attention_warp_fused<Cfg, Cfg::kNTok, half>>(
                    dim3(R), dim3(32), 0, st, qkv, attn, B);
            }
        } else {
            linear(st, n1, w.q_w, w.q_b, Q, R, DUE, DUE, 0);
            linear(st, n1, w.k_w, w.k_b, Kp, R, DUE, DKV, 0);
            linear(st, n1, w.v_w, w.v_b, Vp, R, DUE, DKV, 0);
            if (attnWarp)
                (void)ml_bfw_1::launch_kernel<m1::k_mqa_attention_warp<Cfg, half>>(
                    dim3(R), dim3(32), 0, st, Q, Kp, Vp, attn, B);
            else if (partial())
                (void)ml_bfw_1::launch_kernel<m1::k_mqa_attention<Cfg, half, true>>(
                    dim3(R), dim3(32), 0, st, Q, Kp, Vp, attn, B,
                    n_act, d_nact, nact_stride);
            else
                (void)ml_bfw_1::launch_kernel<m1::k_mqa_attention<Cfg, half, false>>(
                    dim3(R), dim3(32), 0, st, Q, Kp, Vp, attn, B,
                    Cfg::kNActive, nullptr, 0);
        }
        if (!fuseOp && !fuseOpTc)   // the fused attention epilogue already wrote oproj on-chip
            linear(st, attn, w.o_w, w.o_b, oproj, R, DUE, DUE, 0, txLinSk, txLinMwW);
        if (fuseTail || fuseTailTc) return;   // the fused attention epilogue already produced ctx (whole tail)
        if (addln_ffn_on()) {
            auto go = [&](auto wm_c) {
                constexpr int WM = decltype(wm_c)::value;
                dim3 blk(32, WM);
                const int g = ceil_div(R, 16 * WM);
                (void)ml_bfw_1::launch_kernel<
                    m1::k_addln_ffn_tc_mw<Cfg, WM, half, half, half>>(
                    dim3(g), blk, 0, st, oproj, filmed, w.n2_w, w.n2_b,
                    w.l1_w, w.l1_b, w.l2_w, w.l2_b, ctx, R, Cfg::kLnEps);
            };
            switch (addln_ffn_wm()) {
                case 4: go(std::integral_constant<int, 4>{}); break;
                case 8: go(std::integral_constant<int, 8>{}); break;
                default: go(std::integral_constant<int, 2>{}); break;
            }
            return;
        }
        if (fuseLn) {
            if (lnWarp)
                (void)ml_bfw_1::launch_kernel<m1::k_add_layernorm_warp<LN_WPB, half, half>>(
                    dim3(ceil_div(R, LN_WPB)), dim3(32, LN_WPB), 0, st,
                    filmed, oproj, x1, n2, w.n2_w, w.n2_b, R, DUE, Cfg::kLnEps);
            else
                (void)ml_bfw_1::launch_kernel<m1::k_add_layernorm<half, half>>(
                    dim3(R), dim3(64), 0, st, filmed, oproj, x1, n2,
                    w.n2_w, w.n2_b, R, DUE, Cfg::kLnEps);
        } else {
            (void)ml_bfw_1::launch_kernel<m1::k_add<half>>(
                dim3(ceil_div(R * DUE, 256)), dim3(256), 0, st,
                filmed, oproj, x1, R * DUE);
            if (lnWarp)
                (void)ml_bfw_1::launch_kernel<m1::k_layernorm_warp<LN_WPB, half, half>>(
                    dim3(ceil_div(R, LN_WPB)), dim3(32, LN_WPB), 0, st,
                    x1, w.n2_w, w.n2_b, n2, R, DUE, Cfg::kLnEps);
            else
                (void)ml_bfw_1::launch_kernel<m1::k_layernorm<half, half>>(
                    dim3(R), dim3(64), 0, st, x1, w.n2_w, w.n2_b,
                    n2, R, DUE, Cfg::kLnEps);
        }
        // FFN = GELU(n2 @ l1^T + b1) @ l2^T + b2 + x1. When fusable (fully-FP16 TC
        // path, 16-mult dims) run it as ONE tensor-core kernel that keeps the hidden
        // ffn1 on-chip -- drops a whole launch's fill/drain bubble + the ffn1 DRAM
        // round-trip that ncu flags as the L1TEX-scoreboard stall. Bit-identical to
        // the two-GEMM path below (same fp16 accumulate, GELU, b2+residual).
        // Fire the fused FFN either on explicit opt-in (txFuseFfn, any WM) or on the
        // grid-full de-contention gate (ffn_fuse_on, WM chosen by launch shape). The two
        // produce identical output; the gate picks the shapes where the fusion's freed
        // physics-contention BW outweighs its isolation cost (gen167-0668).
        const bool ffnFuse = (txFuseFfn || ffn_fuse_on()) && use_tc &&
                             (DUE % 16 == 0) && (DFFN % 16 == 0);
        if (ffnFuse) {
            auto go = [&](auto wm_c) {
                constexpr int WM = decltype(wm_c)::value;
                dim3 blk(32, WM);
                const int g = ceil_div(R, 16 * WM);
                (void)ml_bfw_1::launch_kernel<
                    m1::k_ffn_tc_mw<Cfg, WM, half, half, half>>(
                    dim3(g), blk, 0, st, n2, w.l1_w, w.l1_b,
                    w.l2_w, w.l2_b, ctx, x1, R);
            };
            switch (txFuseFfn ? txFfnWm : ffn_fuse_wm()) {
                case 2: go(std::integral_constant<int, 2>{}); break;
                case 8: go(std::integral_constant<int, 8>{}); break;
                default: go(std::integral_constant<int, 4>{}); break;
            }
        } else {
            linear(st, n2, w.l1_w, w.l1_b, ffn1, R, DUE, DFFN, 1, txLinSk, txLinMwW);
            if (txFuseRes) {
                bool fused = linear(st, ffn1, w.l2_w, w.l2_b, ctx, R, DFFN, DUE, 0, txLinSk, txLinMwW, x1);
                if (!fused) {
                    (void)ml_bfw_1::launch_kernel<m1::k_add<half>>(
                        dim3(ceil_div(R * DUE, 256)), dim3(256), 0, st,
                        x1, ctx, ctx, R * DUE);
                }
            } else {
                linear(st, ffn1, w.l2_w, w.l2_b, ffn2, R, DFFN, DUE, 0, txLinSk, txLinMwW);
                (void)ml_bfw_1::launch_kernel<m1::k_add<half>>(
                    dim3(ceil_div(R * DUE, 256)), dim3(256), 0, st,
                    x1, ffn2, ctx, R * DUE);
            }
        }
    }
    void stage_d2s(cudaStream_t st) {
        namespace m1 = ml_bfw_1::layers::m1;
        constexpr int DUE = Cfg::kDUe, NACT = Cfg::kNActive;
        if (noPad) {
            // No-pad depth2space is a pure [B,NACT,DUE] -> [B,NUE,DLOC] reshape of
            // ctx (NACT*DUE == NUE*DLOC exactly for every kNUe). When elideD2S is
            // set (unified pipeline) the identity copy node and the whole s2d
            // round-trip are dropped -- the output head reads ctx directly (see
            // stage_out) and mu already does. Otherwise (standalone body) keep the
            // materialized s2d so the per-stage space_to_depth verification dump
            // stays byte-exact; output head still reads s2d there.
            if (!elideD2S) {
                (void)ml_bfw_1::record_launch_result(cuMemcpyDtoDAsync(
                    reinterpret_cast<CUdeviceptr>(s2d),
                    reinterpret_cast<CUdeviceptr>(ctx),
                    (size_t)B * NACT * DUE * sizeof(half),
                    reinterpret_cast<CUstream>(st)));
            }
            return;
        }
        (void)ml_bfw_1::launch_kernel<m1::k_space_to_depth<Cfg, half>>(
            dim3(ceil_div(B * Cfg::kNActive * DUE, 256)), dim3(256), 0, st,
            ctx, s2d, B);
    }
    // Fold the S/T dead-lane cross into the last output projection, preserving
    // its original split-K grouping, staging, grid and arithmetic. Unsupported
    // settings retain the ordinary projection plus the separate mask pass.
    bool masked_raw_projection(cudaStream_t st) {
        namespace m1 = ml_bfw_1::layers::m1;
        constexpr int IN = Cfg::kDLocal, OUT = Cfg::kNPerUeOut;
        // The existing KS2 wide epilogue writes groups of four halves; this
        // specialization is only valid for the S-real/T-complex raw layout.
        if constexpr (OUT % 4 != 0 || OUT != 3 * Cfg::kDMax * Cfg::kDMax)
        {
            return false;
        }
        if (rawRanks == nullptr || rawRankStride <= 0 || !partial() || !noPad ||
            !use_tc || txSk || !txMw || kTxMwW != 8 || !txMwStg)
        {
            return false;
        }
        const int gx = ceil_div(OUT, 16), gy = ceil_div(ue_rows, 16);
        const int policyGy = ceil_div(arithmetic_rows(ue_rows), 16);
        if (policyGy < 8)
        {
            return false;
        }
        constexpr int nKt = (IN + 15) / 16;
        const int ks{txMwKs ? selectProjectionSplitK(
            {IN, OUT, arithmetic_rows(ue_rows), smCount}) : 1};
        if (ks > 1) {
            const int wm = 8 / ks;
            const size_t sh = static_cast<size_t>(256) * nKt * (wm + 1) * sizeof(half);
            // Fall back rather than changing the original non-pipelined path.
            if (sh > static_cast<size_t>(44) * 1024 || !txMwKsPipe || (IN & 7) != 0)
            {
                return false;
            }
            if (ks == 2) {
                (void)ml_bfw_1::launch_kernel<
                    m1::k_linear_tc_mw_stg_ks<4, 2, true, true, half, half, half, Cfg>>(
                        dim3(gx, ceil_div(gy, 4)), dim3(32, 8), sh, st,
                        oh0, w.oh2_w, w.oh2_b, raw, ue_rows, IN, OUT, 0,
                        nullptr, nullptr, rawRanks, rawRankStride);
            } else {
                (void)ml_bfw_1::launch_kernel<
                    m1::k_linear_tc_mw_stg_ks<2, 4, false, true, half, half, half, Cfg>>(
                        dim3(gx, ceil_div(gy, 2)), dim3(32, 8), sh, st,
                        oh0, w.oh2_w, w.oh2_b, raw, ue_rows, IN, OUT, 0,
                        nullptr, nullptr, rawRanks, rawRankStride);
            }
            return ml_bfw_1::launch_chain_succeeded();
        }
        const size_t sh = static_cast<size_t>(256) * nKt * 9 * sizeof(half);
        if (sh > static_cast<size_t>(44) * 1024 || !txMwPipe ||
            nKt < txMwPipeMinKt || (IN & 7) != 0)
        {
            return false;
        }
        return ml_bfw_1::launch_kernel<
            m1::k_linear_tc_mw_stg_pipe<8, half, half, half, Cfg>>(
                dim3(gx, ceil_div(gy, 8)), dim3(32, 8), sh, st,
                oh0, w.oh2_w, w.oh2_b, raw, ue_rows, IN, OUT, 0,
                nullptr, nullptr, rawRanks, rawRankStride) == CUDA_SUCCESS;
    }
    void stage_out(cudaStream_t st) {
        rawMaskFused = false;
        namespace m1 = ml_bfw_1::layers::m1;
        constexpr int DLOC = Cfg::kDLocal;
        const int DOUT = Cfg::kNPerUeOut;
        // With the identity copy elided, ctx viewed as [ue_rows, DLOC] is
        // byte-identical to what s2d held (B*NACT*DUE == ue_rows*DLOC), so the
        // output head sources ctx with no intervening reshape node. Standalone /
        // padded paths keep reading the materialized s2d.
        const half* d2s_src = (noPad && elideD2S) ? ctx : s2d;
        // oh0 -> GELU -> raw: fuse the two projections into one tensor-core kernel that keeps
        // the hidden oh0 on-chip (per-warp shared) at the grid-full large-batch point, freeing
        // its DRAM round-trip from contending with the concurrent physics stream. Gated purely
        // by launch shape (oh_fuse_on); bit-identical to the two-GEMM path below at every shape.
        // See k_oh_tc_mw / oh_fuse_on for the de-contention rationale.
        if (oh_fuse_on()) {
            auto go = [&](auto wm_c) {
                constexpr int WM = decltype(wm_c)::value;
                dim3 blk(32, WM);
                const int g = ceil_div(ue_rows, 16 * WM);
                (void)ml_bfw_1::launch_kernel<
                    m1::k_oh_tc_mw<Cfg, WM, half, half, half>>(
                    dim3(g), blk, 0, st, d2s_src, w.oh0_w, w.oh0_b,
                    w.oh2_w, w.oh2_b, raw, ue_rows);
            };
            switch (oh_fuse_wm()) {
                case 2: go(std::integral_constant<int, 2>{}); break;
                default: go(std::integral_constant<int, 4>{}); break;
            }
            return;
        }
        linear(st, d2s_src, w.oh0_w, w.oh0_b, oh0, ue_rows, DLOC, DLOC, 1);
        if (!ml_bfw_1::launch_chain_succeeded())
        {
            return;
        }
        rawMaskFused = masked_raw_projection(st);
        if (!ml_bfw_1::launch_chain_succeeded())
        {
            return;
        }
        if (!rawMaskFused)
        {
            linear(st, oh0, w.oh2_w, w.oh2_b, raw, ue_rows, DLOC, DOUT, 0);
        }
    }
    void stage_mu(cudaStream_t st) {
        namespace m1 = ml_bfw_1::layers::m1;
        constexpr int DUE = Cfg::kDUe, NACT = Cfg::kNActive;
        const int MUH = Cfg::kMuHidden;
        if (fuseMu) {
            const bool vecW = ((reinterpret_cast<size_t>(w.mu0_w) & 15) == 0);
            // Partial fill that kept the fused flags (select_partial_path): the
            // same fused head over each sample's active tokens, on any canvas.
            if (partial()) {
                if (vecW)
                {
                    (void)ml_bfw_1::launch_kernel<
                        m1::k_mu_head_fused<Cfg, NACT, true, half, half, true>>(
                        dim3(ceil_div(B, 4)), dim3(32, 4), 0, st,
                        ctx, w.mu0_w, w.mu0_b, w.mu2_w, w.mu2_b, mu, B, pooled, mu_raw,
                        n_act, d_nact, nact_stride);
                }
                else
                {
                    (void)ml_bfw_1::launch_kernel<
                        m1::k_mu_head_fused<Cfg, NACT, false, half, half, true>>(
                        dim3(ceil_div(B, 4)), dim3(32, 4), 0, st,
                        ctx, w.mu0_w, w.mu0_b, w.mu2_w, w.mu2_b, mu, B, pooled, mu_raw,
                        n_act, d_nact, nact_stride);
                }
                return;
            }
            if (noPad) {
                if (vecW)
                    (void)ml_bfw_1::launch_kernel<m1::k_mu_head_fused<Cfg, NACT, true, half, half>>(
                        dim3(ceil_div(B, 4)), dim3(32, 4), 0, st,
                        ctx, w.mu0_w, w.mu0_b, w.mu2_w, w.mu2_b,
                        mu, B, pooled, mu_raw, NACT, nullptr, 0);
                else
                    (void)ml_bfw_1::launch_kernel<m1::k_mu_head_fused<Cfg, NACT, false, half, half>>(
                        dim3(ceil_div(B, 4)), dim3(32, 4), 0, st,
                        ctx, w.mu0_w, w.mu0_b, w.mu2_w, w.mu2_b,
                        mu, B, pooled, mu_raw, NACT, nullptr, 0);
            } else {
                if (vecW)
                    (void)ml_bfw_1::launch_kernel<
                        m1::k_mu_head_fused<Cfg, Cfg::kNTok, true, half, half>>(
                        dim3(ceil_div(B, 4)), dim3(32, 4), 0, st,
                        ctx, w.mu0_w, w.mu0_b, w.mu2_w, w.mu2_b,
                        mu, B, pooled, mu_raw, Cfg::kNTok, nullptr, 0);
                else
                    (void)ml_bfw_1::launch_kernel<
                        m1::k_mu_head_fused<Cfg, Cfg::kNTok, false, half, half>>(
                        dim3(ceil_div(B, 4)), dim3(32, 4), 0, st,
                        ctx, w.mu0_w, w.mu0_b, w.mu2_w, w.mu2_b,
                        mu, B, pooled, mu_raw, Cfg::kNTok, nullptr, 0);
            }
            return;
        }
        if (partial())
            (void)ml_bfw_1::launch_kernel<m1::k_masked_meanpool<Cfg, half, true>>(
                dim3(B), dim3(64), 0, st, ctx, pooled, B,
                n_act, d_nact, nact_stride);
        else
            (void)ml_bfw_1::launch_kernel<m1::k_masked_meanpool<Cfg, half, false>>(
                dim3(B), dim3(64), 0, st, ctx, pooled, B,
                Cfg::kNActive, nullptr, 0);
        linear(st, pooled, w.mu0_w, w.mu0_b, mu_h, B, DUE, MUH, 1);
        linear(st, mu_h, w.mu2_w, w.mu2_b, mu_raw, B, MUH, 1, 0);
        (void)ml_bfw_1::launch_kernel<m1::k_mu_activate<Cfg, half>>(
            dim3(ceil_div(B, 256)), dim3(256), 0, st, mu_raw, mu, B);
    }

    static constexpr int kNumStages = 7;
    static const char* stage_name(int i) {
        static const char* n[kNumStages] = {"feature_extraction", "local_encoder", "space2depth",
                                            "transformer",        "depth2space",   "output_head",
                                            "mu_head"};
        return n[i];
    }
    void run_stage(int i, cudaStream_t st) {
        switch (i) {
            case 0: stage_feat(st); break;
            case 1: stage_local(st); break;
            case 2: stage_s2d(st); break;
            case 3: stage_tx(st); break;
            case 4: stage_d2s(st); break;
            case 5: stage_out(st); break;
            default: stage_mu(st); break;
        }
    }
    // tailConc gate: mu_head (~ceil(B/4) CTAs) and output_head's oh0 GEMM (~the mw
    // grid) are worth co-scheduling only when their CTAs FIT ONE SM WAVE together --
    // then they run fully in parallel with zero contention and the shorter kernel's
    // latency is hidden. Above one wave the tail is already SM-filled, so an overlap
    // only adds fork/join + scheduling overhead (and reopens the ctx-eviction risk a
    // naive always-on overlap hit). Occupancy-based -> correct for every shape: it
    // fires on grid-starved tails and stays off otherwise, never keying on B or K.
    bool tail_conc_on() const {
        if (!tailConc || !s_tail || smCount <= 0) return false;
        const int muBlk = ceil_div(arithmetic_batch(), 4);
        const int gx = ceil_div(Cfg::kDLocal, 16);
        const int gy = ceil_div(arithmetic_rows(ue_rows), 16);
        const int oh0Blk = (txMw && gy >= kTxMwW && kTxMwW >= 2)
                               ? gx * ceil_div(gy, kTxMwW)
                               : gx * gy;
        // (b) output_head saturates the TC pipe -> mu hides in the LSU/load slack; OR
        // (a) mu itself fits one wave (covers the original muBlk+oh0Blk<=smCount case).
        // MEASURED (gen167-0669): L32/B816 472->466us; the old muBlk<=smCount gate wrongly
        // kept every B408/B816 tail serial (muBlk 102/204 > smCount 82). Scheduling only,
        // ctx read-only for both heads, join gates phys's raw+mu reads -> bit-identical.
        if (tailConcWide) return oh0Blk >= smCount || muBlk <= smCount;
        return muBlk + oh0Blk <= smCount;
    }

    // Launch the full 7-stage body on `st`. Graph-capturable (no host sync).
    void run(cudaStream_t st, int stg = 0) {
        curStg = stg;
        // Stages 0..4 (feature_extraction, local_encoder, space2depth, transformer,
        // depth2space [elided]) are a serial data chain producing ctx.
        for (int i = 0; i < 5; ++i) {
            run_stage(i, st);
            if (!ml_bfw_1::launch_chain_succeeded()) {
                return;
            }
        }
        if (headFused) {
            return;
        }
        // Tail: mu_head (stage 6) mean-pools ctx and output_head (stage 5) projects
        // ctx -> raw. Both READ ctx (read-only past stage 3) and write disjoint
        // outputs, so they are data-independent; each is grid-starved at the small
        // shapes. Serialized, they expose two single-wave critical paths in a row.
        // tailConc forks mu onto a high-priority side stream BEFORE output_head so
        // mu's CTAs co-schedule into the SMs output_head leaves idle, collapsing the
        // exposed latency to the max of the two; the join before return keeps phys's
        // raw+mu reads correct and the result bit-identical (scheduling only). The
        // serial fallback keeps mu before output_head, whose already-tuned reorder
        // reads ctx L2-hot for the mean-pool (leaving mu last measured ~13% L2 hit);
        // ctx is not written past stage 3, so both orders are bit-identical.
        if (tail_conc_on()) {
            if (ml_bfw_1::record_launch_result(
                    cuEventRecord(reinterpret_cast<CUevent>(ev_tail0),
                                  reinterpret_cast<CUstream>(st))) != CUDA_SUCCESS) {
                return;
            }
            if (ml_bfw_1::record_launch_result(
                    cuStreamWaitEvent(reinterpret_cast<CUstream>(s_tail),
                                      reinterpret_cast<CUevent>(ev_tail0), 0)) != CUDA_SUCCESS) {
                return;
            }
            run_stage(6, s_tail);   // mu_head (concurrent, high priority)
            if (ml_bfw_1::launch_chain_succeeded()) {
                run_stage(5, st);   // output_head: oh0 -> raw
            }

            // Always join work already accepted by the side stream, including
            // the prefix preceding an immediate stage-6 launch failure.
            const CUresult tailRecorded = ml_bfw_1::record_launch_result(
                cuEventRecord(reinterpret_cast<CUevent>(ev_tail1),
                              reinterpret_cast<CUstream>(s_tail)));
            if (tailRecorded == CUDA_SUCCESS) {
                (void)ml_bfw_1::record_launch_result(
                    cuStreamWaitEvent(reinterpret_cast<CUstream>(st),
                                      reinterpret_cast<CUevent>(ev_tail1), 0));
            } else {
                // An immediate record failure leaves already-accepted side-stream
                // work without a dependency back to the caller stream. Drain it
                // before the error escapes so object-owned scratch cannot be
                // reused while the failed invocation is still running.
                (void)cuStreamSynchronize(reinterpret_cast<CUstream>(s_tail));
            }
        } else {
            run_stage(6, st);       // mu_head (ctx L2-hot)
            if (!ml_bfw_1::launch_chain_succeeded()) {
                return;
            }
            run_stage(5, st);       // output_head
        }
    }
};

}  // namespace layers
}  // namespace ml_bfw_1

#endif // CUPHY_ML_BFW_MODEL_M3_BODY_PIPELINE_H_INCLUDED_
