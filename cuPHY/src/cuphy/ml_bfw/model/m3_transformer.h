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

#ifndef CUPHY_ML_BFW_MODEL_M3_TRANSFORMER_H_INCLUDED_
#define CUPHY_ML_BFW_MODEL_M3_TRANSFORMER_H_INCLUDED_

// M3 (conv_h, MQA) UE-token transformer block kernels for TIN.
//   conv_h feature_extraction -> local_encoder -> depth_to_space -> snr_film ->
//   encoder.layers.0 (pre-norm MQA) -> space_to_depth -> output/mu heads.
//
// The transformer BODY is IDENTICAL to the M1 (drop_V) body up to compile-time
// dims, so every body kernel is reused verbatim from m1_transformer.h (templated
// on the M3Config). The ONLY genuinely new stage is conv_h feature extraction,
// which replaces the 512-float flat-H pack with an antenna-structured conv1x1 +
// GELU + mean-pool embedding. That single kernel lives here.

#include "m1_transformer.h"   // reuse all body kernels (ml_bfw_1::layers::m1::*)
#include "include/transformer_m3/m3_shared.h"  // M3FeatPack / m3_pack_to_full

namespace ml_bfw_1 {
namespace layers {
namespace m3 {

// conv_h feature extraction. feats[b, ue, kDFeat] laid out as
//   [ H_emb(kHEmb) | S_flat(kSFlat) | T_flat(kSFlat) | snr/30 (1) | rank_oh(kDMax) ]
// exactly matching the PyTorch conv_h path (model_m1_drop.py::_extract_features):
//
//   H_ue[a, slot] = H_c[b, a, offsets[ue] + slot]  (complex; slot >= rank zeroed)
//   H_ri[a]       = [ Re H_ue[a, 0..dMax-1], Im H_ue[a, 0..dMax-1] ]   (2*dMax)
//   h[a, c]       = GELU( sum_in hconv_w[c, in] * H_ri[a, in] + hconv_b[c] )
//   H_emb[c]      = mean_a h[a, c]                       (h_pool = "mean")
//
// S_flat / T_flat de-interleave S0/T0 [.., dMax, dMax, 2] as
// [real(dMax*dMax), imag(dMax*dMax)] in the checkpoint's feature order. snr is
// snr/30, rank_oh is a one-hot at (rank_ue-1).
//
// K (total streams) and the per-UE stream layout are RUNTIME: `offsets` is the
// cumulative stream-start array of length kNUe+1 (offsets[ue]..offsets[ue+1] are
// UE ue's columns in H, so rank_ue = offsets[ue+1]-offsets[ue]). This mirrors
// PyTorch pack_ue_blocks: each UE's rank_ue columns are gathered and slots
// >= rank_ue are zero-padded to kDMax. Uniform configs (offsets[ue]=ue*rank)
// are bit-identical to the old compile-time `ue*RANK` path; mixed-rank bins just
// pass a non-uniform offsets[].
//
// `offStride` selects how many rank layouts the batch carries. 0 (the default)
// means one shared [kNUe+1] array for every entry -- the uniform-rank bucket,
// where a batch is by construction homogeneous. kNUe+1 means `offsets` is a
// [B][kNUe+1] table and entry b reads its own row, which is what lets a single
// batch mix rank layouts (4 UEs x 2L next to 8 UEs x 1L) instead of forcing the
// caller to split the batch into one launch per layout. The index math is the
// only difference, so a stride-0 launch computes exactly the old values.
//
// Launch: blockDim = (kNAnt=64, RPB); one CTA covers RPB (batch, UE) rows, each
// warp-column threadIdx.x owns one antenna's conv for its row threadIdx.y. RPB>1
// packs multiple rows per CTA so warps/SM (=> in-flight global loads) rise from 2
// (RPB=1) toward full occupancy -- this kernel is global-memory latency + BW bound
// at large batch (ncu: 40% occ, long_scoreboard), so more resident warps hide the
// H/S0/T0 load latency. Math is bit-identical to the RPB=1 path.
/**
 * Extract per-UE conv-h transformer features.
 * @param[in] H Complex channel input.
 * @param[in] S0 Initial S tensor.
 * @param[in] T0 Initial T tensor.
 * @param[in] snr Per-UE normalized SNR.
 * @param[in] hconv_w Convolution weights.
 * @param[in] hconv_b Convolution bias.
 * @param[out] feats Per-UE feature output.
 * @param[in] B Batch size.
 * @param[in] K Runtime stream count.
 * @param[in] offsets Per-UE stream offsets.
 * @param[in] offStride Offset-row stride; zero reuses one row for the batch.
 */
template <class Cfg, int RPB = 1, class OutT = float, class WT = float, bool HSTAGE = true,
          int PD = Cfg::kDMax>
__global__ void k_conv_h_feature_extract(const float* __restrict__ H,        // [B,nAnt,K,2]
                                         const float* __restrict__ S0,       // [B,nUe,dMax,dMax,2]
                                         const float* __restrict__ T0,       // [B,nUe,dMax,dMax,2]
                                         const float* __restrict__ snr,      // [B,nUe]
                                         const WT* __restrict__ hconv_w,     // [cH, 2*dMax]
                                         const WT* __restrict__ hconv_b,     // [cH]
                                         OutT* __restrict__ feats,           // [B,nUe,kDFeat]
                                         int B,
                                         int K,                              // total streams (runtime)
                                         const int* __restrict__ offsets,    // [nUe+1], or [B][nUe+1] when offStride>0
                                         int offStride = 0) {                // 0 = one layout shared by the batch
    constexpr int NA = Cfg::kNAnt, DM = Cfg::kDMax;
    constexpr int CH = Cfg::kHConvCh, HIN = Cfg::kHConvIn;   // CH=8, HIN=2*DM=8
    constexpr int SF = Cfg::kSFlat, DD = DM * DM, HEMB = Cfg::kHEmb;
    const int lane = threadIdx.x;               // antenna within the row
    const int rr = threadIdx.y;                 // local row within the CTA
    const int row = blockIdx.x * RPB + rr;      // b * nUe + ue
    const bool active = row < B * Cfg::kNUe;
    const int b = active ? row / Cfg::kNUe : 0, ue = active ? row % Cfg::kNUe : 0;
    // Per-UE stream layout (runtime): i0 = first column, rank_ue = #columns.
    const int* __restrict__ off = offsets + static_cast<size_t>(b) * offStride;
    const int i0 = active ? off[ue] : 0;
    const int rank_ue = active ? (off[ue + 1] - i0) : 0;

    // Per-antenna conv1x1 + GELU staged in shared, then reduced (no atomics).
    __shared__ float hbuf[RPB][NA][CH];
    __shared__ float2 hsh[HSTAGE ? RPB * NA * DM : 1];

    // Stage the h_conv weights/bias in shared once (reused by all rows/antennas).
    __shared__ float ws[CH * HIN];
    __shared__ float bs[CH];
    for (int i = rr * NA + lane; i < CH * HIN; i += NA * RPB) ws[i] = m1::ldv(hconv_w[i]);
    for (int i = rr * NA + lane; i < CH; i += NA * RPB) bs[i] = m1::ldv(hconv_b[i]);

    // HSTAGE: stage this CTA's H slice with slot as the fastest-moving thread index.
    // A thread's own antenna row is K*2 floats away from its neighbour's (256 B at
    // K32), so the natural lane=antenna load (HSTAGE=0 below) puts every lane in its
    // own 32 B sector and uses only rank_ue*8 B of it; walking the DM contiguous
    // complex slots of one antenna instead makes each group of DM threads cover one
    // whole sector. ncu @B816 had this kernel at L1/TEX 84% with DRAM 53% -- it is
    // transaction-bound, and the values loaded are unchanged (bit-identical).
    if constexpr (HSTAGE) {
        for (int i = rr * NA + lane; i < RPB * NA * DM; i += NA * RPB) {
            const int r2 = i / (NA * DM), rem = i % (NA * DM);
            const int a2 = rem / DM, s2 = rem % DM;
            const int row2 = blockIdx.x * RPB + r2;
            float2 v = make_float2(0.0f, 0.0f);
            if (row2 < B * Cfg::kNUe) {
                const int b2 = row2 / Cfg::kNUe, ue2 = row2 % Cfg::kNUe;
                const int* __restrict__ off2 = offsets + static_cast<size_t>(b2) * offStride;
                const int j0 = off2[ue2];
                if (s2 < off2[ue2 + 1] - j0)
                    v = *reinterpret_cast<const float2*>(
                        H + ((static_cast<size_t>(b2) * NA + a2) * K + j0 + s2) * 2);
            }
            hsh[i] = v;
        }
    }
    __syncthreads();

    if (active) {
        const size_t hRowBase = (static_cast<size_t>(b) * NA * K + static_cast<size_t>(i0)) * 2;
        for (int a = lane; a < NA; a += NA) {   // one antenna per lane (blockDim.x==NA)
            float hri[HIN];
#pragma unroll
            for (int slot = 0; slot < DM; ++slot) {
                float2 h = make_float2(0.0f, 0.0f);
                if constexpr (HSTAGE) {
                    h = hsh[(rr * NA + a) * DM + slot];
                } else if (slot < rank_ue) {
                    h = *reinterpret_cast<const float2*>(
                        H + hRowBase + (static_cast<size_t>(a) * K + slot) * 2);
                }
                hri[slot] = h.x;
                hri[DM + slot] = h.y;
            }
#pragma unroll
            for (int c = 0; c < CH; ++c) {
                const float* wc = ws + c * HIN;
                float acc = bs[c];
#pragma unroll
                for (int in = 0; in < HIN; ++in) acc += wc[in] * hri[in];
                hbuf[rr][a][c] = m1::gelu_erf(acc);
            }
        }
    }
    __syncthreads();

    if (!active) return;
    constexpr int DFP = ml_bfw_1::samples::M3FeatPack<Cfg, PD>::kDFeat;
    constexpr int STG = ml_bfw_1::samples::M3FeatPack<Cfg, PD>::kDFeatStg;   // padded feats_h row stride (>= DFP)
    OutT* out = feats + static_cast<size_t>(row) * STG;   // padded row stride; real cols [0,DFP), pad [DFP,STG) stay 0
    // Write feats: emit the DFP packed slots (identity for PD==kDMax). idx maps
    // each packed slot back to the full [H_emb|S|T|snr|rank] layout so the per-slot
    // value math below is unchanged -- only the store target and loop bound move.
    for (int q = lane; q < DFP; q += NA) {
        const int idx = ml_bfw_1::samples::m3_pack_to_full<Cfg, PD>(q);
        float val = 0.0f;
        if (idx < HEMB) {                        // H_emb: mean pool over antennas
            float s = 0.0f;
#pragma unroll 8
            for (int a = 0; a < NA; ++a) s += hbuf[rr][a][idx];
            val = s / static_cast<float>(NA);
        } else if (idx < HEMB + SF) {            // S_flat
            int l = idx - HEMB, isim = l / DD, p = l % DD;
            int r = p / DM, cc = p % DM;
            const size_t sb = ((((static_cast<size_t>(b) * Cfg::kNUe + ue) * DM) + r) * DM + cc) * 2;
            val = S0[sb + isim];
        } else if (idx < HEMB + 2 * SF) {        // T_flat
            int l = idx - HEMB - SF, isim = l / DD, p = l % DD;
            int r = p / DM, cc = p % DM;
            const size_t tb = ((((static_cast<size_t>(b) * Cfg::kNUe + ue) * DM) + r) * DM + cc) * 2;
            val = T0[tb + isim];
        } else if (idx == HEMB + 2 * SF) {       // snr / 30
            val = snr[b * Cfg::kNUe + ue] / Cfg::kSnrScale;
        } else {                                  // rank one-hot at (rank_ue-1)
            int oh = idx - (HEMB + 2 * SF + 1);
            val = (oh == rank_ue - 1) ? 1.0f : 0.0f;
        }
        out[q] = static_cast<OutT>(val);
    }
}

// ---------------------------------------------------------------------------
// Cross-stage CSE split of k_conv_h_feature_extract.
//
// In the unified WMMSE pipeline the body runs ONCE PER STAGE (twice per
// inference), reading the SAME Frobenius-normalized channel H_n each time. The
// H_emb slice of each UE feature vector (conv1x1 + GELU + antenna mean-pool)
// depends ONLY on H_n and the conv weights -- it is byte-for-byte identical in
// both stages -- while only the S/T/snr/rank tail actually changes between
// stages. The two kernels below factor that redundancy: k_conv_h_embed computes
// the stage-invariant H_emb ONCE into a persistent buffer, and
// k_conv_h_feats_from_embed assembles each stage's feature vector by copying
// that cached H_emb and building only the cheap per-stage tail -- eliminating
// one full channel-conv + full-channel H read per inference. This is the body's
// exact analog of the cross-solver channel-Gram CSE (pg::gram). Both halves
// reproduce the fused kernel's math bit-for-bit (same accumulation order, same
// GELU, same mean, same fp cast), so the pipeline output is unchanged.

// Stage-invariant half: conv1x1 + GELU + antenna mean-pool -> Hemb[B*nUe,kHEmb].
// Identical staging/conv/pool to k_conv_h_feature_extract; only the write target
// differs (the H_emb slice, stored in FP32 so the single half cast happens later
// in k_conv_h_feats_from_embed exactly as in the fused kernel).
/**
 * Compute embedding rows shared by the plain and invariant-feature kernels.
 * @tparam Cfg Canvas dimensions and checkpoint convolution dimensions.
 * @tparam RPB UE rows per block; every thread in block=(Cfg::kNAnt,RPB) participates.
 * @tparam EmbT Embedding storage type, with one conversion after mean pooling.
 * @tparam WT Convolution weight storage type.
 * @tparam HSTAGE Whether to stage channels in shared memory before convolution.
 * @tparam PD Packed feature rank extent; used only when Invariants is true.
 * @tparam Invariants Whether to also write invariant packed feature columns.
 * @param[in] H Channel [B,Cfg::kNAnt,K,2], stored as interleaved floats.
 * @param[in] hconv_w,hconv_b Convolution weights [kHConvCh,kHConvIn] and bias [kHConvCh].
 * @param[out] Hemb Embedding rows [B*Cfg::kNUe,Cfg::kHEmb].
 * @param[in] B Sample count.
 * @param[in] K Channel stream stride.
 * @param[in] offsets UE boundaries, Cfg::kNUe+1 entries per offset row.
 * @param[in] offStride Offset-row stride in ints; zero shares one row.
 * @param[in] snr Per-UE SNR [B,Cfg::kNUe]; nullable when Invariants is false.
 * @param[in,out] feats Packed feature rows; required only when Invariants is true.
 * Only H embedding, SNR and rank columns are written; other columns remain owned
 * by their producer. All buffers remain caller-owned and writable buffers must
 * not alias inputs or one another. Launch grid.x=ceil(B*Cfg::kNUe/RPB).
 */
template <class Cfg, int RPB = 1, class EmbT = float, class WT = float, bool HSTAGE = true, int PD = Cfg::kDMax, bool Invariants = false>
__device__ __forceinline__ void conv_h_embed_rows(const float* __restrict__ H,          // [B,nAnt,K,2]
                               const WT* __restrict__ hconv_w,        // [cH, 2*dMax]
                               const WT* __restrict__ hconv_b,        // [cH]
                               EmbT* __restrict__ Hemb,               // [B*nUe, kHEmb]
                               int B,
                               int K,                                 // total streams (runtime)
                               const int* __restrict__ offsets,       // [nUe+1], or [B][nUe+1] when offStride>0
                               int offStride, const float* snr, half* feats) {
    constexpr int NA = Cfg::kNAnt, DM = Cfg::kDMax;
    constexpr int CH = Cfg::kHConvCh, HIN = Cfg::kHConvIn;   // CH=8, HIN=2*DM=8
    constexpr int HEMB = Cfg::kHEmb;
    const int lane = threadIdx.x;               // antenna within the row
    const int rr = threadIdx.y;                 // local row within the CTA
    const int row = blockIdx.x * RPB + rr;      // b * nUe + ue
    const bool active = row < B * Cfg::kNUe;
    const int b = active ? row / Cfg::kNUe : 0, ue = active ? row % Cfg::kNUe : 0;
    const int* __restrict__ off = offsets + static_cast<size_t>(b) * offStride;
    const int i0 = active ? off[ue] : 0;
    const int rank_ue = active ? (off[ue + 1] - i0) : 0;

    // Channel-major rows make antenna stores contiguous. A four-float skew
    // keeps the pool's channel lanes on distinct banks and permits aligned
    // vector loads without changing the ascending antenna addition order.
    constexpr int AntennaStride = ((NA + 3) / 4) * 4 + 4;
    __shared__ __align__(16) float hbuf[RPB][CH][AntennaStride];
    // Slot-major channel staging gives adjacent antenna lanes contiguous
    // float2 reads. The same antenna skew separates slot groups during stores.
    __shared__ float2 hsh[HSTAGE ? RPB * DM * AntennaStride : 1];

    __shared__ float ws[CH * HIN];
    __shared__ float bs[CH];
    for (int i = rr * NA + lane; i < CH * HIN; i += NA * RPB) ws[i] = m1::ldv(hconv_w[i]);
    for (int i = rr * NA + lane; i < CH; i += NA * RPB) bs[i] = m1::ldv(hconv_b[i]);

    if constexpr (HSTAGE) {
        for (int i = rr * NA + lane; i < RPB * NA * DM; i += NA * RPB) {
            const int r2 = i / (NA * DM), rem = i % (NA * DM);
            const int a2 = rem / DM, s2 = rem % DM;
            const int row2 = blockIdx.x * RPB + r2;
            float2 v = make_float2(0.0f, 0.0f);
            if (row2 < B * Cfg::kNUe) {
                const int b2 = row2 / Cfg::kNUe, ue2 = row2 % Cfg::kNUe;
                const int* __restrict__ off2 = offsets + static_cast<size_t>(b2) * offStride;
                const int j0 = off2[ue2];
                if (s2 < off2[ue2 + 1] - j0)
                    v = *reinterpret_cast<const float2*>(
                        H + ((static_cast<size_t>(b2) * NA + a2) * K + j0 + s2) * 2);
            }
            hsh[(r2 * DM + s2) * AntennaStride + a2] = v;
        }
    }
    __syncthreads();

    if (active) {
        const size_t hRowBase = (static_cast<size_t>(b) * NA * K + static_cast<size_t>(i0)) * 2;
        for (int a = lane; a < NA; a += NA) {
            float hri[HIN];
#pragma unroll
            for (int slot = 0; slot < DM; ++slot) {
                float2 h = make_float2(0.0f, 0.0f);
                if constexpr (HSTAGE) {
                    h = hsh[(rr * DM + slot) * AntennaStride + a];
                } else if (slot < rank_ue) {
                    h = *reinterpret_cast<const float2*>(
                        H + hRowBase + (static_cast<size_t>(a) * K + slot) * 2);
                }
                hri[slot] = h.x;
                hri[DM + slot] = h.y;
            }
#pragma unroll
            for (int c = 0; c < CH; ++c) {
                const float* wc = ws + c * HIN;
                float acc = bs[c];
#pragma unroll
                for (int in = 0; in < HIN; ++in) acc += wc[in] * hri[in];
                hbuf[rr][c][a] = m1::gelu_erf(acc);
            }
        }
    }
    __syncthreads();

    if (!active) return;
    EmbT* out = Hemb + static_cast<size_t>(row) * HEMB;
    for (int idx = lane; idx < HEMB; idx += NA) {   // H_emb: mean pool over antennas
        float s = 0.0f;
        if constexpr (NA % 4 == 0) {
#pragma unroll 2
            for (int a = 0; a < NA; a += 4) {
                const float4 values = *reinterpret_cast<const float4*>(&hbuf[rr][idx][a]);
                s += values.x;
                s += values.y;
                s += values.z;
                s += values.w;
            }
        } else {
#pragma unroll 8
            for (int a = 0; a < NA; ++a)
            {
                s += hbuf[rr][idx][a];
            }
        }
        const EmbT stored = static_cast<EmbT>(s / static_cast<float>(NA));
        out[idx] = stored;
        if constexpr (Invariants) {
            constexpr int stride = ml_bfw_1::samples::M3FeatPack<Cfg, PD>::kDFeatStg;
            feats[static_cast<size_t>(row) * stride + idx] = static_cast<half>(static_cast<float>(stored));
        }
    }
    if constexpr (Invariants) {
        constexpr int SF = Cfg::kSFlat;
        constexpr int STG = ml_bfw_1::samples::M3FeatPack<Cfg, PD>::kDFeatStg;
        constexpr int KINV = ml_bfw_1::samples::M3FeatPack<Cfg, PD>::kInv;
        constexpr int KVAR = ml_bfw_1::samples::M3FeatPack<Cfg, PD>::kVar;
        for (int i = lane; i < KINV; i += NA) {
            if (i < HEMB)
            {
                continue;
            }
            const int q = HEMB + KVAR + (i - HEMB);
            const int idx = ml_bfw_1::samples::m3_pack_to_full<Cfg, PD>(q);
            float value;
            if (idx == HEMB + 2 * SF)
            {
                value = snr[b * Cfg::kNUe + ue] / Cfg::kSnrScale;
            }
            else
            {
                value = idx - (HEMB + 2 * SF + 1) == rank_ue - 1 ? 1.0f : 0.0f;
            }
            feats[static_cast<size_t>(row) * STG + q] = static_cast<half>(value);
        }
    }
}

/**
 * Compute stage-invariant channel embeddings with conv_h_embed_rows.
 * @tparam Cfg Canvas, antenna and convolution dimensions.
 * @tparam RPB UE rows per CTA; must be positive and fit the device block limits.
 * @tparam EmbT Output storage type, converted once after antenna mean pooling.
 * @tparam WT Convolution weight and bias storage type.
 * @tparam HSTAGE Whether to stage channel values in shared memory.
 * @param[in] H Interleaved complex channel floats [B,Cfg::kNAnt,K,2], aligned
 * for the helper's float2 loads.
 * @param[in] hconv_w Convolution weights [Cfg::kHConvCh,Cfg::kHConvIn].
 * @param[in] hconv_b Convolution bias [Cfg::kHConvCh].
 * @param[out] Hemb Embedding rows [B*Cfg::kNUe,Cfg::kHEmb].
 * @param[in] B Number of samples; launch only for B > 0.
 * @param[in] K Channel stream stride; each UE interval must lie within [0,K].
 * @param[in] offsets Nondecreasing UE boundaries, Cfg::kNUe+1 integers per
 * offset row; each UE rank must be at most Cfg::kDMax.
 * @param[in] offStride Offset-row stride in integers: zero shares one row,
 * otherwise provide one row per sample with stride at least Cfg::kNUe+1.
 * @pre Launch block=(Cfg::kNAnt,RPB,1) and
 * grid=(ceil(B*Cfg::kNUe/RPB),1,1) to cover every embedding row. All threads,
 * including lanes for inactive final-CTA rows, participate in the helper's
 * CTA barriers. No dynamic shared memory is required.
 * @pre All pointers are valid caller-owned device buffers until stream
 * completion. Hemb must not overlap H, weights, bias or offsets; no input
 * buffer may be modified concurrently with the kernel.
 */
template <class Cfg, int RPB = 1, class EmbT = float, class WT = float, bool HSTAGE = true>
__global__ void k_conv_h_embed(const float* __restrict__ H,          // [B,nAnt,K,2]
                               const WT* __restrict__ hconv_w,        // [cH, 2*dMax]
                               const WT* __restrict__ hconv_b,        // [cH]
                               EmbT* __restrict__ Hemb,               // [B*nUe, kHEmb]
                               int B,
                               int K,                                 // total streams (runtime)
                               const int* __restrict__ offsets,       // [nUe+1], or [B][nUe+1] when offStride>0
                               int offStride = 0) {
    conv_h_embed_rows<Cfg, RPB, EmbT, WT, HSTAGE>(
        H, hconv_w, hconv_b, Hemb, B, K, offsets, offStride, nullptr, nullptr);
}

/**
 * Produce channel embeddings and the invariant columns of packed Body features.
 * @tparam Cfg Supported N4/N8/N16 canvas with 64 antennas, dMax=4 and HEmb=8.
 * @tparam RPB Number of UE rows per block; launch block=(64, RPB, 1).
 * @tparam EmbT Embedding storage type; must be float.
 * @tparam WT Convolution weight type; must be half.
 * @tparam HSTAGE Whether to stage channel values in shared memory.
 * @tparam PD Packed rank extent, 2 or 4.
 * @param[in] H Complex channel [B,64,K,2], stored as floats.
 * @param[in] hconv_w Convolution weights [8,8].
 * @param[in] hconv_b Convolution bias [8].
 * @param[out] Hemb Embeddings [B*Cfg::kNUe,8].
 * @param[in] snr Per-UE conditioning [B,Cfg::kNUe].
 * @param[in,out] feats Packed rows; only invariant columns are written. S/T and
 * row padding must be supplied by their owning stages.
 * @param[in] B Number of samples.
 * @param[in] K Padded channel stream stride.
 * @param[in] offsets Required UE stream boundaries; Cfg::kNUe+1 entries per row.
 * @param[in] offStride Offset-row stride in ints; zero shares one row across samples.
 * @pre All pointers are valid device buffers. Writable restricted buffers do not
 * alias inputs or one another. Launch grid.x=ceil(B*Cfg::kNUe/RPB).
 */
template <class Cfg, int RPB = 1, class EmbT = float, class WT = float, bool HSTAGE = true, int PD = Cfg::kDMax>
__global__ void k_conv_h_embed_inv(const float* __restrict__ H,          // [B,nAnt,K,2]
                               const WT* __restrict__ hconv_w,        // [cH, 2*dMax]
                               const WT* __restrict__ hconv_b,        // [cH]
                               EmbT* __restrict__ Hemb,               // [B*nUe, kHEmb]
                               const float* __restrict__ snr,          // [B,nUe]
                               half* __restrict__ feats,               // [B*nUe,M3FeatPack<Cfg,PD>::kDFeatStg]
                               int B,
                               int K,                                 // total streams (runtime)
                               const int* __restrict__ offsets,       // [nUe+1], or [B][nUe+1] when offStride>0
                               int offStride = 0) {
    constexpr int NA = Cfg::kNAnt, DM = Cfg::kDMax;
    constexpr int CH = Cfg::kHConvCh, HIN = Cfg::kHConvIn;   // CH=8, HIN=2*DM=8
    constexpr int HEMB = Cfg::kHEmb;
    static_assert((Cfg::kNUe == 4 || Cfg::kNUe == 8 || Cfg::kNUe == 16) &&
                  NA == 64 && DM == 4 && CH == 8 && HEMB == 8 &&
                  (PD == 2 || PD == 4), "K_hemb requires a supported canvas layout");
    static_assert(std::is_same<EmbT, float>::value && std::is_same<WT, half>::value,
                  "K_hemb experiment retains FP32 embedding and FP16 weights");
    conv_h_embed_rows<Cfg, RPB, EmbT, WT, HSTAGE, PD, true>(
        H, hconv_w, hconv_b, Hemb, B, K, offsets, offStride, snr, feats);
}

// Per-stage half: assemble feats from the cached H_emb + the S/T/snr/rank tail.
// The idx>=HEMB branches are byte-for-byte the fused kernel's write loop; the
// idx<HEMB branch just copies the precomputed embed (single half cast, matching
// the fused kernel's out[idx]=static_cast<OutT>(mean)). No H read, no conv.
template <class Cfg, int RPB = 1, class OutT = float, class EmbT = float, int PD = Cfg::kDMax>
__global__ void k_conv_h_feats_from_embed(const EmbT* __restrict__ Hemb,  // [B*nUe, kHEmb]
                                          const float* __restrict__ S0,   // [B,nUe,dMax,dMax,2]
                                          const float* __restrict__ T0,   // [B,nUe,dMax,dMax,2]
                                          const float* __restrict__ snr,  // [B,nUe]
                                          OutT* __restrict__ feats,       // [B,nUe,kDFeat]
                                          int B,
                                          const int* __restrict__ offsets,  // [nUe+1], or [B][nUe+1]
                                          int offStride = 0) {
    constexpr int NA = Cfg::kNAnt, DM = Cfg::kDMax;
    constexpr int SF = Cfg::kSFlat, DD = DM * DM, HEMB = Cfg::kHEmb;
    const int lane = threadIdx.x;
    const int rr = threadIdx.y;
    const int row = blockIdx.x * RPB + rr;      // b * nUe + ue
    if (row >= B * Cfg::kNUe) return;
    const int b = row / Cfg::kNUe, ue = row % Cfg::kNUe;
    const int* __restrict__ off = offsets + static_cast<size_t>(b) * offStride;
    const int i0 = off[ue];
    const int rank_ue = off[ue + 1] - i0;

    constexpr int DFP = ml_bfw_1::samples::M3FeatPack<Cfg, PD>::kDFeat;
    constexpr int STG = ml_bfw_1::samples::M3FeatPack<Cfg, PD>::kDFeatStg;   // padded feats_h row stride (>= DFP)
    OutT* out = feats + static_cast<size_t>(row) * STG;   // padded row stride; real cols [0,DFP), pad [DFP,STG) stay 0
    const EmbT* he = Hemb + static_cast<size_t>(row) * HEMB;
    for (int q = lane; q < DFP; q += NA) {
        const int idx = ml_bfw_1::samples::m3_pack_to_full<Cfg, PD>(q);
        float val = 0.0f;
        if (idx < HEMB) {                        // cached H_emb (stage-invariant)
            out[q] = static_cast<OutT>(he[idx]);
            continue;
        } else if (idx < HEMB + SF) {            // S_flat
            int l = idx - HEMB, isim = l / DD, p = l % DD;
            int r = p / DM, cc = p % DM;
            const size_t sb = ((((static_cast<size_t>(b) * Cfg::kNUe + ue) * DM) + r) * DM + cc) * 2;
            val = S0[sb + isim];
        } else if (idx < HEMB + 2 * SF) {        // T_flat
            int l = idx - HEMB - SF, isim = l / DD, p = l % DD;
            int r = p / DM, cc = p % DM;
            const size_t tb = ((((static_cast<size_t>(b) * Cfg::kNUe + ue) * DM) + r) * DM + cc) * 2;
            val = T0[tb + isim];
        } else if (idx == HEMB + 2 * SF) {       // snr / 30
            val = snr[b * Cfg::kNUe + ue] / Cfg::kSnrScale;
        } else {                                  // rank one-hot at (rank_ue-1)
            int oh = idx - (HEMB + 2 * SF + 1);
            val = (oh == rank_ue - 1) ? 1.0f : 0.0f;
        }
        out[q] = static_cast<OutT>(val);
    }
}

// ---------------------------------------------------------------------------
// le0 invariant-column cross-stage CSE (pipeline-only, PD<kDMax).
//
// The packed 29-feature le0 input partitions into a stage-VARYING block
// (S_packed | T_packed, kVar cols, rebuilt every WMMSE iteration) and a
// stage-INVARIANT block (H_emb | snr | rank_oh, kInv cols, fixed once after the
// Frobenius normalisation). The two kernels below assemble each block into its
// own contiguous buffer, driven by the m3_var/inv_slot_to_full maps so the split
// views cannot drift from the packed view (verified partition of the K29 set).
//
// le0 then becomes  le_h = GELU( feats_var @ W_var^T + le0_inv + le0_b ), where
// le0_inv = feats_inv @ W_inv^T is built ONCE per inference (hoisted onto the
// s_frob branch, in the rZF/aux idle-SM shadow) and reused by both body calls --
// the same cross-stage CSE shape as the Gram / H_emb / FiLM caches. Byte math
// is a reassociation of the full le0 GEMM; pipeline_m3 numerics are not Gate-1
// gated and the reassociation is << the 0.5 dB Gate-2 budget.

// Stage-VARYING features: the S_packed|T_packed block -> feats_var[row, kVar].
template <class Cfg, int RPB = 1, class OutT = float, int PD = Cfg::kDMax>
__global__ void k_feats_var(const float* __restrict__ S0,   // [B,nUe,dMax,dMax,2]
                            const float* __restrict__ T0,   // [B,nUe,dMax,dMax,2]
                            OutT* __restrict__ feats_var,   // [B*nUe, kVar]
                            int B) {
    constexpr int NA = Cfg::kNAnt, DM = Cfg::kDMax;
    constexpr int SF = Cfg::kSFlat, DD = DM * DM, HEMB = Cfg::kHEmb;
    constexpr int KVAR = ml_bfw_1::samples::M3FeatPack<Cfg, PD>::kVar;
    const int lane = threadIdx.x;
    const int rr = threadIdx.y;
    const int row = blockIdx.x * RPB + rr;
    if (row >= B * Cfg::kNUe) return;
    const int b = row / Cfg::kNUe, ue = row % Cfg::kNUe;
    OutT* out = feats_var + static_cast<size_t>(row) * KVAR;
    for (int v = lane; v < KVAR; v += NA) {
        const int idx = ml_bfw_1::samples::m3_var_slot_to_full<Cfg, PD>(v);
        float val;
        if (idx < HEMB + SF) {                    // S_flat
            int l = idx - HEMB, isim = l / DD, p = l % DD;
            int r = p / DM, cc = p % DM;
            const size_t sb = ((((static_cast<size_t>(b) * Cfg::kNUe + ue) * DM) + r) * DM + cc) * 2;
            val = S0[sb + isim];
        } else {                                  // T_flat
            int l = idx - HEMB - SF, isim = l / DD, p = l % DD;
            int r = p / DM, cc = p % DM;
            const size_t tb = ((((static_cast<size_t>(b) * Cfg::kNUe + ue) * DM) + r) * DM + cc) * 2;
            val = T0[tb + isim];
        }
        out[v] = static_cast<OutT>(val);
    }
}

// Stage-INVARIANT features: H_emb (from the cached embed) | snr | rank_oh ->
// feats_inv[row, kInv]. Built once per inference.
template <class Cfg, int RPB = 1, class OutT = float, class EmbT = float, int PD = Cfg::kDMax>
__global__ void k_feats_inv(const EmbT* __restrict__ Hemb,  // [B*nUe, kHEmb]
                            const float* __restrict__ snr,  // [B,nUe]
                            OutT* __restrict__ feats_inv,   // [B*nUe, kInv]
                            int B,
                            const int* __restrict__ offsets,  // [nUe+1], or [B][nUe+1]
                            int offStride = 0) {
    constexpr int NA = Cfg::kNAnt, DM = Cfg::kDMax;
    constexpr int SF = Cfg::kSFlat, HEMB = Cfg::kHEmb;
    (void)DM;
    constexpr int KINV = ml_bfw_1::samples::M3FeatPack<Cfg, PD>::kInv;
    const int lane = threadIdx.x;
    const int rr = threadIdx.y;
    const int row = blockIdx.x * RPB + rr;
    if (row >= B * Cfg::kNUe) return;
    const int b = row / Cfg::kNUe, ue = row % Cfg::kNUe;
    const int* __restrict__ off = offsets + static_cast<size_t>(b) * offStride;
    const int i0 = off[ue];
    const int rank_ue = off[ue + 1] - i0;
    OutT* out = feats_inv + static_cast<size_t>(row) * KINV;
    const EmbT* he = Hemb + static_cast<size_t>(row) * HEMB;
    for (int i = lane; i < KINV; i += NA) {
        const int idx = ml_bfw_1::samples::m3_inv_slot_to_full<Cfg, PD>(i);
        float val;
        if (idx < HEMB) {                         // cached H_emb (stage-invariant)
            val = static_cast<float>(he[idx]);
        } else if (idx == HEMB + 2 * SF) {        // snr / 30
            val = snr[b * Cfg::kNUe + ue] / Cfg::kSnrScale;
        } else {                                   // rank one-hot at (rank_ue-1)
            int oh = idx - (HEMB + 2 * SF + 1);
            val = (oh == rank_ue - 1) ? 1.0f : 0.0f;
        }
        out[i] = static_cast<OutT>(val);
    }
}

// Full-width aux-feats fold (pipeline-only, PD<kDMax, SINGLE le0 GEMM): write ONLY
// the stage-INVARIANT columns (H_emb | snr | rank_oh) into the PACKED feats[row,
// kDFeatP] at their packed positions, leaving the variant S/T run [HEMB, HEMB+kVar)
// untouched -- aux folds those straight into feats each stage. Built ONCE per
// inference (hoisted onto s_frob), so the per-stage feature-extraction node is gone
// entirely while le0 stays a single full-width (packed-29) GEMM -- no invariant/
// variant weight split (that split is what le0Cache does and what capped the fold in
// gen21-0087). Bit-identical to k_conv_h_feats_from_embed's idx<HEMB / snr / rank
// writes (same source values, same single static_cast<OutT>).
template <class Cfg, int RPB = 1, class OutT = half, class EmbT = float, int PD = Cfg::kDMax>
__global__ void k_feats_inv_h(const EmbT* __restrict__ Hemb,  // [B*nUe, kHEmb]
                              const float* __restrict__ snr,  // [B,nUe]
                              OutT* __restrict__ feats,       // [B*nUe, kDFeatP]
                              int B,
                              const int* __restrict__ offsets,  // [nUe+1], or [B][nUe+1]
                              int offStride = 0) {
    constexpr int NA = Cfg::kNAnt, SF = Cfg::kSFlat, HEMB = Cfg::kHEmb;
    constexpr int DFP = ml_bfw_1::samples::M3FeatPack<Cfg, PD>::kDFeat;
    constexpr int STG = ml_bfw_1::samples::M3FeatPack<Cfg, PD>::kDFeatStg;   // padded feats_h row stride (>= DFP)
    constexpr int KINV = ml_bfw_1::samples::M3FeatPack<Cfg, PD>::kInv;
    constexpr int KVAR = ml_bfw_1::samples::M3FeatPack<Cfg, PD>::kVar;
    const int lane = threadIdx.x;
    const int rr = threadIdx.y;
    const int row = blockIdx.x * RPB + rr;
    if (row >= B * Cfg::kNUe) return;
    const int b = row / Cfg::kNUe, ue = row % Cfg::kNUe;
    const int* __restrict__ off = offsets + static_cast<size_t>(b) * offStride;
    const int rank_ue = off[ue + 1] - off[ue];
    OutT* out = feats + static_cast<size_t>(row) * STG;   // padded row stride; real cols [0,DFP), pad [DFP,STG) stay 0
    const EmbT* he = Hemb + static_cast<size_t>(row) * HEMB;
    for (int i = lane; i < KINV; i += NA) {
        // Packed position of invariant slot i: H_emb at [0,HEMB); then snr, rank at
        // [HEMB+KVAR, DFP) -- exactly the m3_inv_slot_to_full partition, but written
        // in place in the packed buffer (the variant run [HEMB,HEMB+KVAR) is aux's).
        const int q = (i < HEMB) ? i : (HEMB + KVAR + (i - HEMB));
        const int idx = ml_bfw_1::samples::m3_pack_to_full<Cfg, PD>(q);
        float val;
        if (idx < HEMB) val = static_cast<float>(he[idx]);            // cached H_emb
        else if (idx == HEMB + 2 * SF) val = snr[b * Cfg::kNUe + ue] / Cfg::kSnrScale;
        else { int oh = idx - (HEMB + 2 * SF + 1); val = (oh == rank_ue - 1) ? 1.0f : 0.0f; }
        out[q] = static_cast<OutT>(val);
    }
}

}  // namespace m3
}  // namespace layers
}  // namespace ml_bfw_1

#endif // CUPHY_ML_BFW_MODEL_M3_TRANSFORMER_H_INCLUDED_
