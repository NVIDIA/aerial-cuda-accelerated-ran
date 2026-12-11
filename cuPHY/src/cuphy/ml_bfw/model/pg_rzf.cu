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

// pg::rzf — rZF precoding-init launcher for the pipeline-graph probe.
// Mirrors samples/cuda/rzf{,16}.cu: RzfConfig (K32) / RzfConfig16 (K16), staged,
// blockDim = prod default (K16 128, K32 256).
#include "include/physics/rzf_shared.h"
#include "rzf_chol.h"

#include "pipeline_launch.h"
#include <cstdlib>  // getenv/atoi for the rZF narrow-block A/B toggle

namespace {

// launch_bounds only binds the K32/STAGE=false path. On 100 KB/SM Blackwell it is
// SHARED MEMORY, not registers, that caps this kernel at 4 CTA/SM; fp16 Zs
// (rzf_chol.h) halves the dominant 16 KB solve-scratch, dropping smem to ~13.7 KB
// so smem no longer caps -- but the natural ~64 regs then re-cap it at 4. Forcing
// >=5 CTA/SM trims registers to ~47 (0 spill) so a 5th CTA fits, hiding the serial
// Cholesky->solve->colnorm barrier stall with ~25% more resident warps. Orthogonal
// to USE_QEXT (which only replaces the A-build reduction with a Gram load) and to
// the halved pg_gram_kernel above (a separate kernel). Other paths get minBlocks=1.
template <class Cfg, bool STAGE, bool USE_QEXT = false, class VOUT = float2, bool NARROW = false>
__global__ void
__launch_bounds__(NARROW ? 128 : (Cfg::kK == 32 ? 256 : 128),
                  NARROW ? 6 : ((Cfg::kK == 32 && !STAGE) ? 5 : 1))
pg_rzf_kernel(const float2* __restrict__ H, VOUT* __restrict__ V, int kTrue,
              const float2* __restrict__ Q = nullptr,
              const uint8_t* __restrict__ kPerSample = nullptr, int kStride = 0) {
    const int b = blockIdx.x;
    // PER SAMPLE when the caller gives an array, which is what lets ONE launch
    // cover samples of different stream counts. kTrue reaches only lam and the
    // power scale -- both scalars, neither a shape -- so this costs a load and
    // changes nothing else. Null keeps the uniform path exactly as it was.
    if (kPerSample != nullptr) {
        const int sampleStride = kStride > 0 ? kStride : 1;
        kTrue = static_cast<int>(kPerSample[static_cast<size_t>(b) * sampleStride]);
    }
    // Sample stride is the BUCKET extent Cfg::kK, not kTrue: a kTrue < kK problem is
    // laid out zero-padded on the bucket's stride (see rzf_forward_chol's contract).
    const size_t off = static_cast<size_t>(b) * Cfg::kNAnt * Cfg::kK;
    const float2* Qb = nullptr;
    if constexpr (USE_QEXT) Qb = Q + static_cast<size_t>(b) * Cfg::kK * Cfg::kK;
    ml_bfw_1::layers::rzf_forward_chol<Cfg, STAGE, USE_QEXT, VOUT>(H + off, V + off, Qb, kTrue);
}


static inline bool rzf_use_narrow(int batch) {
    static const int env = [] {
        const char* e = getenv("ML_RZF_NARROW");
        return e ? atoi(e) : -1;
    }();
    constexpr int kNarrowMinBatch = 6 * 82;  // ~6 CTA/SM across the 82 SMs
    if (env >= 0) return env != 0;
    return batch >= kNarrowMinBatch;
}


}  // namespace

namespace pg {

#define ML_LAUNCH_RZF(CFG, STAGED, USE_Q, VOUT, NARROWED, BLOCK, QARG) \
    (void)ml_bfw_1::launch_kernel<pg_rzf_kernel<CFG, STAGED, USE_Q, VOUT, NARROWED>>( \
        dim3(batch), dim3(BLOCK), 0, st, H, V, K, QARG, kPerSample, kStride)

void rzf(int K, const float2* H, float2* V, int batch, cudaStream_t st, const float2* Q,
         bool force_narrow, int bucket, const uint8_t* kPerSample, int kStride, int arithmeticBatch) {
    const int referenceBatch = arithmeticBatch > 0 ? arithmeticBatch : batch;
    using L16 = ml_bfw_1::samples::rzf::RzfConfig16;
    using L32 = ml_bfw_1::samples::rzf::RzfConfig;
    // Batch-gated STAGE (mirrors rzf{,16}.cu): STAGE=0 drops smem H staging ->
    // lifts the shared-mem occupancy cap, winning for medium/large batch
    // (B408 -17%, B816 -8%, bit-exact) but regressing at small batch (B136 +7%).
    const bool stage = (referenceBatch < 256);
    // Q != nullptr -> consume the precomputed channel Gram in the A-build (USE_QEXT);
    // nullptr -> original self-rebuilding path (probe / bit-exact standalone parity).
    const bool useq = (Q != nullptr);
    const bool narrow = rzf_use_narrow(referenceBatch) || force_narrow;
    // Bucket selection is a THRESHOLD, not an equality: any K <= 16 rides the K16
    // bucket and any 17..32 the K32 bucket, both by zero-padding to the bucket's
    // stride. K itself is forwarded as kTrue so lam scales with the real stream
    // count. rZF is rank-agnostic (it only ever sees the total), so these two
    // buckets cover every (nUe, rank) combination with K <= 32.
    //
    // The threshold is the DEFAULT rule rather than the only one, because the
    // bucket is the caller's buffer stride and a caller can be on a wider one
    // than K implies. When it says so, that wins -- see the header.
    if (bucket != 0 ? bucket <= 16 : K <= 16) {
        if (stage)
        {
            if (useq)
            {
                ML_LAUNCH_RZF(L16, true, true, float2, false, 128, Q);
            }
            else
            {
                ML_LAUNCH_RZF(L16, true, false, float2, false, 128, static_cast<const float2 *>(nullptr));
            }
        }
        else
        {
            if (useq)
            {
                ML_LAUNCH_RZF(L16, false, true, float2, false, 128, Q);
            }
            else
            {
                ML_LAUNCH_RZF(L16, false, false, float2, false, 128, static_cast<const float2 *>(nullptr));
            }
        }
    } else {
        if (stage)
        {
            if (useq)
            {
                ML_LAUNCH_RZF(L32, true, true, float2, false, 256, Q);
            }
            else
            {
                ML_LAUNCH_RZF(L32, true, false, float2, false, 256, static_cast<const float2 *>(nullptr));
            }
        }
        else if (narrow) {  // narrow 128-thread block: +2 CTA/SM at large batch (or forced leader)
            if (useq)
            {
                ML_LAUNCH_RZF(L32, false, true, float2, true, 128, Q);
            }
            else
            {
                ML_LAUNCH_RZF(L32, false, false, float2, true, 128, static_cast<const float2 *>(nullptr));
            }
        }
        else
        {
            if (useq)
            {
                ML_LAUNCH_RZF(L32, false, true, float2, false, 256, Q);
            }
            else
            {
                ML_LAUNCH_RZF(L32, false, false, float2, false, 256, static_cast<const float2 *>(nullptr));
            }
        }
    }
}

// fp16 V-output overload for the unified m3 pipeline: rZF's V_init is consumed ONLY
// by the WMMSE-aux HV projection, which stages V into fp16 WMMA planes -- so writing
// V_init as __half2 (round-to-nearest, identical to aux's own load-time conversion)
// is bit-identical for aux while halving V_init's DRAM footprint on that DRAM-bound
// read. rZF itself is latency-bound (occ ~44%), so the narrower store is ~free here.
// Same dispatch as the float2 pg::rzf above; only the store dtype differs.
void rzf(int K, const float2* H, __half2* V, int batch, cudaStream_t st, const float2* Q,
         bool force_narrow, int bucket, const uint8_t* kPerSample, int kStride, int arithmeticBatch) {
    const int referenceBatch = arithmeticBatch > 0 ? arithmeticBatch : batch;
    using L16 = ml_bfw_1::samples::rzf::RzfConfig16;
    using L32 = ml_bfw_1::samples::rzf::RzfConfig;
    const bool stage = (referenceBatch < 256);
    const bool useq = (Q != nullptr);
    const bool narrow = rzf_use_narrow(referenceBatch) || force_narrow;
    // threshold, not equality, and overridable -- see the float2 overload above
    if (bucket != 0 ? bucket <= 16 : K <= 16) {
        if (stage)
        {
            if (useq)
            {
                ML_LAUNCH_RZF(L16, true, true, __half2, false, 128, Q);
            }
            else
            {
                ML_LAUNCH_RZF(L16, true, false, __half2, false, 128, static_cast<const float2 *>(nullptr));
            }
        }
        else
        {
            if (useq)
            {
                ML_LAUNCH_RZF(L16, false, true, __half2, false, 128, Q);
            }
            else
            {
                ML_LAUNCH_RZF(L16, false, false, __half2, false, 128, static_cast<const float2 *>(nullptr));
            }
        }
    } else {
        if (stage)
        {
            if (useq)
            {
                ML_LAUNCH_RZF(L32, true, true, __half2, false, 256, Q);
            }
            else
            {
                ML_LAUNCH_RZF(L32, true, false, __half2, false, 256, static_cast<const float2 *>(nullptr));
            }
        }
        else if (narrow) {  // narrow 128-thread block: +2 CTA/SM at large batch (or forced leader)
            if (useq)
            {
                ML_LAUNCH_RZF(L32, false, true, __half2, true, 128, Q);
            }
            else
            {
                ML_LAUNCH_RZF(L32, false, false, __half2, true, 128, static_cast<const float2 *>(nullptr));
            }
        }
        else
        {
            if (useq)
            {
                ML_LAUNCH_RZF(L32, false, true, __half2, false, 256, Q);
            }
            else
            {
                ML_LAUNCH_RZF(L32, false, false, __half2, false, 256, static_cast<const float2 *>(nullptr));
            }
        }
    }
}

#undef ML_LAUNCH_RZF

}  // namespace pg
