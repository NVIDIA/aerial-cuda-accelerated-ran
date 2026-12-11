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

#ifndef CUPHY_ML_BFW_MODEL_PIPELINE_LAUNCH_M3_H_INCLUDED_
#define CUPHY_ML_BFW_MODEL_PIPELINE_LAUNCH_M3_H_INCLUDED_
// Launch decls for the UNIFIED whole-pipeline m3 binary (pipeline_m3).
//
// This is the real deployment artifact the opt plan calls for: the ENTIRE
// conv_h_p4 WMMSE beamformer -- rZF init (once) + n_stages x [ WMMSE-aux ->
// M3 conv_h body -> decode/build S^-1,T,mu -> Woodbury V-solve ] -- runs in
// ONE process / ONE stream / ONE cudaGraph with every intermediate kept
// on-device (no .bin round-trip, no per-stage exe re-launch).
//
// TU layout mirrors pipeline_graph: each physics kernel + the body live in
// their own translation unit (the physics headers each re-define the same
// ml_bfw_1::layers complex helpers, and the body pulls in m1/m3 kernels), so the
// main (pipeline_m3.cu) sees only these decls.
//
// Physics launchers pg::rzf/aux/phys are reused verbatim from pipeline_graph
// (pg_rzf.cu / pg_aux.cu / pg_phys.cu are compiled into this target too).
#include "pipeline_launch.h"   // pg::rzf / pg::aux / pg::phys

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace pgm3 {

// ---- cross-stage glue (own TU, plain float kernels; no physics-helper clash) --

/**
 * Frobenius-normalize H and emit per-batch energy.
 * @param[in] H Input channel [B,N,K].
 * @param[out] Hn Normalized channel [B,N,K].
 * @param[out] Hen Per-batch channel energy.
 * @param[in] B Batch size.
 * @param[in] N Antenna count.
 * @param[in] K Stream count.
 * @param[in] st CUDA stream.
 * @param[out] H16 Optional FP16 normalized channel.
 */
void frob_norm(const float2* H, float2* Hn, float* Hen, int B, int N, int K, cudaStream_t st,
               __half2* H16 = nullptr);

/** Convert a complex FP32 buffer to FP16 on the supplied stream. */
void convert_h_fp16(const float2* src, __half2* dst, size_t n, cudaStream_t st);

/** Pad D-by-D per-UE auxiliary blocks into the dMax-by-dMax body layout. */
void pad_st(const float2* S, const float2* T, float* S0pad, float* T0pad, int B, int nUe, int D,
            int dMax, cudaStream_t st);

/** Zero the block-diagonal K-by-K Sinv/Tblk backing storage once. */
void zero_blockdiag(float2* Sinv, float2* Tblk, int B, int K, cudaStream_t st);

/** Zero the dMax-by-dMax padded S0/T0 buffers once. */
void zero_pad(float* S0pad, float* T0pad, int B, int nUe, int dMax, cudaStream_t st);

/** Decode body raw/mu output into the Woodbury solver inputs. */
void decode_build(const half* raw, const half* mu_rel, const float* S0pad, const float* T0pad,
                  const float* Hen, float2* Sinv, float2* Tblk, float* mu_e, int B, int nUe, int D,
                  int dMax, int K, cudaStream_t st);

// A sub-bucket topology -- fewer real UEs than the bucket provides -- needs no
// preparation of the unused UE slots here. They can be left as the plain zeros
// zero_pad lays down: H is zero on their streams, so Q is exactly zero there and
// M = S^-1 + Q/mu is block-separable, V's padded columns come out exactly zero,
// and ||V_un||_F is the unpadded norm. The one way that could break is a
// NON-FINITE padded block, since 0 * NaN is NaN, and that is what an inverse of
// the zero matrix looked like it would give -- but spdInverse floors the spectrum
// absolutely and returns about 1e12 instead. The active V remains bit-identical
// with garbage in the padded raw rows.
// The former 1e-3 noise convention made the single-UE multi-layer cases
// ill-conditioned (1x2 was entirely non-finite at B=136). At the checkpoint's
// trained NOISE_VAR=1 convention, 1x2, 1x3 and 1x4 are finite and remain within
// the product MI gate over 0..25 dB.

}  // namespace pgm3

#endif // CUPHY_ML_BFW_MODEL_PIPELINE_LAUNCH_M3_H_INCLUDED_
