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

#include "ml_bfw_body.h"

#include "ml_bfw_model.h"   // ML_BFW_MODEL_MAX_RANK drives the le0 feature packing
#include "common.hpp"

// The imported pipeline headers carry known NVCC and host warnings, and they
// surface here because this file instantiates their templates. Scope the
// suppression to the imported #includes so this file's own code stays strict
// under sdk::warnings: 128 (unreachable loop) and 177 (unreferenced variable)
// come from m1_transformer.h, -Wshadow and -Wrestrict from m3_body_pipeline.h.
#pragma nv_diagnostic push
#pragma nv_diag_suppress 128, 177, 550
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wshadow"
#pragma GCC diagnostic ignored "-Wrestrict"
#include "include/transformer_m3/m3_shared.h"
#include "m3_body_pipeline.h"
#pragma GCC diagnostic pop
#pragma nv_diagnostic pop

#include "ml_bfw_weights_io.h"

#include <cstddef>
#include <new>

namespace ml_bfw::body {

namespace {

// One zeroed FP16 region every weight pointer aliases into before the real
// tensors arrive. In-bounds and zero, so a body launched before loadWeights()
// (the warm-up) produces zeros rather than reading uninitialized memory. Sized
// above the largest single tensor (oh0 = kDLocal^2 = 4096 halfs).
constexpr std::size_t kZeroWeightHalves = 1u << 16;

// le0's S/T features carry only a rank x rank non-zero block inside the kDMax
// padded slot, so packing to PD = rank drops exactly le0's structurally-zero
// contraction columns (at rank 2: kDFeat 77 -> 29). Algebraically identical
// output, which is why the packing has to track the build's rank rather than
// sit at a literal 2: a PD below the real rank would drop LIVE S/T columns and
// silently change the answer.
//
// At rank 4 (== kDMax) there are no zero columns left, so PD is the identity
// packing. That is correct but it also switches off the three fusions gated on
// `kDFeatP < kDFeat` (le0Cache, loc_fuse, the aux-feats fold), which only exist
// because packing shrank the GEMM. Nothing to reclaim there -- a rank-4 build is
// genuinely doing more work -- and a rank<=2 build is untouched.
constexpr int kMaxFeaturePacking = static_cast<int>(ML_BFW_MODEL_MAX_RANK);
static_assert(kMaxFeaturePacking >= 1 && kMaxFeaturePacking <= 4,
              "le0 feature packing must lie in [1, kDMax]");

// The model sizes active token counts from kTokensPerUe without seeing these
// configs. Tie the two together here so that a config point with a different
// tokens-per-UE breaks the build rather than the masking.
static_assert(ml_bfw_1::samples::M3ConfigN4::kTPerUe == kTokensPerUe
                  && ml_bfw_1::samples::M3ConfigN8::kTPerUe == kTokensPerUe
                  && ml_bfw_1::samples::M3ConfigN16::kTPerUe == kTokensPerUe,
              "body::kTokensPerUe must match every compiled config's kTPerUe");

/**
 * Zero the S and T heads on the (i, j) positions of each UE's block that belong
 * to a stream slot the UE does not fill.
 *
 * The whole cross is cleared, not just the diagonal: T's dead COLUMN is what
 * reaches V -- V_un's dead column contracts T's dead column against the block's
 * channel columns, three of which are live -- and S's dead row and column are
 * what would otherwise make the block's Hermitian inverse couple the dead
 * direction into the live ones instead of decoupling from them.
 *
 * Slots belonging to a wholly absent UE are cleared too. They did not need it,
 * being structurally discarded already, but distinguishing them would cost a
 * branch to buy nothing: zeroing a value the solve ignores cannot change it.
 */
__global__ void kMaskDeadLanes(__half* __restrict__ raw,
                               const uint8_t* __restrict__ ueRanks,
                               int strideBytes,
                               int nUe,
                               int dMax,
                               int nPerUe,
                               int total)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int j = idx % dMax;
    int rest = idx / dMax;
    const int i = rest % dMax;
    rest /= dMax;
    const int ue = rest % nUe;
    const int b = rest / nUe;
    // Per UE, because the ranks inside one sample need not agree: a group of
    // 4 UEs at ranks {2,2,1,1} lays all four out 2 wide and only the last two
    // have a lane to clear. Read strided out of the caller's own descriptors
    // rather than from a packed copy, so this needs no upload of its own.
    const int trueRank =
        static_cast<int>(ueRanks[static_cast<size_t>(b) * strideBytes + ue]);
    if (i < trueRank && j < trueRank) return; // the live corner, left alone
    const size_t base = (static_cast<size_t>(b) * nUe + ue) * nPerUe;
    const int e = i * dMax + j;
    const int nS = dMax * dMax;
    const __half zero = __float2half(0.0f);
    raw[base + e] = zero;                  // S head, real (Hermitized downstream)
    raw[base + nS + 2 * e] = zero;         // T head, real
    raw[base + nS + 2 * e + 1] = zero;     // T head, imaginary
}

struct Base {
    virtual ~Base() = default;
    virtual bool loadWeights(const WeightPack& pack, CUstream stream, std::string& missing) = 0;
    virtual void setInputs(const float* h, const float* s0, const float* t0, const float* snr,
                           const int* offsets, int offStride,
                           const uint8_t* rawRanks, int rawRankStride) = 0;
    virtual bool setPoint(int batch, int k, int nAct, int rank, bool mixedOffsets,
                          const uint8_t* nActPerSample, int nActStride) = 0;
    virtual int capacity() const = 0;
    virtual FusionStatus fusionStatus() const = 0;
    virtual void setExposed(bool exposed) = 0;
    virtual void setModelCapacity(int capacity) = 0;
    virtual bool setArithmeticPolicy(int referenceBatch, bool referenceExposed) = 0;
    virtual void hembed(cudaStream_t stream) = 0;
    virtual void le0Inv(cudaStream_t stream) = 0;
    virtual void run(cudaStream_t stream, int stage) = 0;
    virtual bool maskDeadLanes(const uint8_t* ueRanks, int strideBytes,
                               cudaStream_t stream) = 0;
    virtual const __half* raw() const = 0;
    virtual const __half* mu() const = 0;
    virtual __half* auxFeats() const = 0;
    virtual int auxFeatStride() const = 0;
};

template <class Cfg, int PD>
struct Impl final : Base {
    ml_bfw_1::layers::M3BodyPipeline<Cfg, PD> pipe;
    __half* zeroWeights = nullptr;
    CUdeviceptr zeroWeightsAllocation = 0;
    CUdeviceptr weightAllocation = 0; // single allocation backing every real weight

    int allocated = 0;   // batch the intermediates were sized for
    bool masked = false; // the padded-canvas variant, latched at construction

    // Two-phase construction: the constructor cannot fail, so every allocation
    // happens in setUp() and reports through its return value.
    [[nodiscard]] bool setUp(int batch, bool maskedVariant, const device_policy::Policy& devicePolicy) {
        if (cuMemAlloc(&zeroWeightsAllocation, kZeroWeightHalves * sizeof(__half))
            != CUDA_SUCCESS) {
            return false;
        }
        zeroWeights = reinterpret_cast<__half*>(zeroWeightsAllocation);
        if (cuMemsetD8(zeroWeightsAllocation, 0, kZeroWeightHalves * sizeof(__half))
            != CUDA_SUCCESS) {
            cuMemFree(zeroWeightsAllocation);
            zeroWeightsAllocation = 0;
            zeroWeights = nullptr;
            return false;
        }
        ml_bfw_1::layers::M3BodyWeights& w = pipe.w;
        const __half* z = zeroWeights;
        w.hconv_w = z; w.hconv_b = z;
        w.le0_w = z; w.le0_b = z; w.le2_w = z; w.le2_b = z;
        w.le0_w_var = z; w.le0_w_inv = z;
        w.g0_w = z; w.g0_b = z; w.g2_w = z; w.g2_b = z;
        w.b0_w = z; w.b0_b = z; w.b2_w = z; w.b2_b = z;
        w.qkv_w = z; w.qkv_b = z;
        w.q_w = z; w.q_b = z; w.k_w = z; w.k_b = z; w.v_w = z; w.v_b = z;
        w.o_w = z; w.o_b = z;
        w.l1_w = z; w.l1_b = z; w.l2_w = z; w.l2_b = z;
        w.n1_w = z; w.n1_b = z; w.n2_w = z; w.n2_b = z;
        w.oh0_w = z; w.oh0_b = z; w.oh2_w = z; w.oh2_b = z;
        w.mu0_w = z; w.mu0_b = z; w.mu2_w = z; w.mu2_b = z;

        // The champion's configuration, transcribed rather than read from the
        // environment. Each flag is a measured win recorded in m3_body_pipeline.h
        // and pipeline_m3.cu; the pipeline-only ones are safe here precisely
        // because this body, like the champion's, runs twice per inference over
        // one Frobenius-normalized channel.
        pipe.use_tc = true;
        pipe.use_fuse = true;
        // FiLM gamma/beta derive from the per-UE SNR, which does not change
        // between stages: produce in stage 0, consume the cache afterwards.
        pipe.filmCache = true;
        // Full-width aux-feats fold: le0 stays one packed-29 GEMM and aux writes
        // each stage's (S,T) into feats_h directly. The alternative base (the
        // invariant/variant weight split) adds nodes for a GEMM saving that is
        // free on the grid-starved le0.
        pipe.le0Cache = false;
        // Only the rank-2 aux epilogue emits the packed (S,T) block in the layout
        // k_feats_var would have written, so the fold is a rank-2 optimisation and
        // pg::aux rejects it elsewhere. Ranks 1 and 3 still pack (PD < kDMax), which
        // would otherwise arm the fold and trip that rejection at run time; ask for
        // it only where aux can honour it and those ranks keep the standalone
        // feature kernel.
        //
        // Both halves are needed since contract v4 let the rank vary at run time.
        // PD is this HANDLE's packing and says whether the packed layout is what
        // le0 will read; the rank is what aux will actually emit this run. A
        // PD-2 handle asked for rank 1 satisfies the first and not the second, and
        // arming the fold there is exactly the case pg::aux::aux_reject_feats
        // throws on.
        //
        // Left off here and decided in setPoint(), because since contract v5 one
        // instance serves every topology on its (config point, variant) pair and
        // those differ in rank: the masked 16-UE body runs 1x1 through 15x1 and
        // 9x2 through 15x2. The flag reaches only a launch-time branch, so it
        // costs nothing to move.
        pipe.auxFeats = false;
        // mu_head co-scheduled with output_head on a side stream, gated to the
        // shapes where the tail fits one SM wave.
        pipe.tailConc = true;
        pipe.tailConcWide = true;
        // Hoist the stage-invariant channel embedding out of per-stage feature
        // extraction; hembed() supplies it once.
        pipe.splitFeat = true;
        // No-pad depth-to-space is a pure reshape of the transformer context.
        // Eliding it removes a serial node and a full context round-trip per
        // body call, bit-identically.
        pipe.elideD2S = true;
        pipe.B = batch;
        // Kdim is per-launch. Leave it at 0 so a launch that skipped setPoint()
        // produces an empty grid rather than reading a stale stream count.
        pipe.Kdim = 0;

        // The VARIANT is latched here and the active count is not. set_active()
        // moves the pipeline onto the padded 32-token canvas and clears the four
        // fusion flags, which changes atok_rows and therefore the allocation
        // below; the particular active count does not, because it reaches only
        // the two kernel arguments of k_mqa_attention and k_masked_meanpool.
        //
        // So any partial value latches the same state, and one UE is used as the
        // canonical one purely because it is unambiguously partial at every
        // config point. setPoint() overwrites it per launch.
        masked = maskedVariant;
        if (masked) {
            pipe.set_active(kTokensPerUe);
            if (!pipe.partial()) return false;  // a 1-UE point would have no slack
        }
        // alloc() reports OOM by throwing, which must not cross into the
        // noexcept contract entry points.
        try {
            pipe.alloc(batch, devicePolicy);
        } catch (...) {
            return false;
        }
        allocated = batch;
        return true;
    }

    ~Impl() override {
        pipe.free_all();
        if (weightAllocation != 0) cuMemFree(weightAllocation);
        if (zeroWeightsAllocation != 0) cuMemFree(zeroWeightsAllocation);
    }

    bool loadWeights(const WeightPack& pack, CUstream stream, std::string& missing) override {
        return bindWeights<Cfg, PD>(pack, pipe.w, weightAllocation, stream, missing);
    }
    void setInputs(const float* h, const float* s0, const float* t0, const float* snr,
                   const int* offsets, int offStride,
                   const uint8_t* rawRanks, int rawRankStride) override {
        pipe.d_H = h; pipe.d_S0 = s0; pipe.d_T0 = t0; pipe.d_snr = snr; pipe.d_offsets = offsets;
        pipe.off_stride = offStride;
        pipe.rawRanks = rawRanks;
        pipe.rawRankStride = rawRankStride;
        pipe.rawMaskFused = false;
    }
    bool setPoint(int batch, int k, int nAct, int rank, bool mixedOffsets,
                  const uint8_t* nActPerSample, int nActStride) override {
        constexpr int NUE = Cfg::kNUe, NTOK = Cfg::kNTok, NACT = Cfg::kNActive;
        // Validate everything before writing anything, so a refused call leaves
        // the body exactly as the previous launch left it rather than half
        // applied -- a half-applied point would run, and run wrong.
        if (batch <= 0 || batch > allocated ||
            (pipe.arithmeticPolicy.referenceBatch() > 0 && batch > pipe.arithmeticPolicy.referenceBatch()))
        {
            return false;
        }
        if (k <= 0) return false;
        if (rank < 1 || rank > PD) return false;
        // The variant decides which active counts are legal, because create()
        // latched the fusion flags for one of them. A masked body must stay
        // partial or the cleared flags no longer match the kernels the pipeline
        // would pick; an unmasked body has no masked kernels at all.
        // A per-sample array lifts the upper bound: the widest sample of a mixed
        // launch may fill the canvas exactly while the rest do not, and refusing
        // that would refuse the very case the array exists for. The pipeline reads
        // the array's presence as partial, so the masked kernels still run.
        const int actCeiling = nActPerSample != nullptr ? NACT + 1 : NACT;
        if (masked ? (nAct <= 0 || nAct >= actCeiling) : (nAct != 0)) return false;
        // A per-sample count is only meaningful on the masked variant, whose two
        // kernels are the only ones that read the count at run time at all, and
        // it needs a positive stride because it is read out of a larger record.
        // `nAct` still has to be the widest count the array holds: it is what
        // chose this variant and what bounds the canvas those kernels walk.
        if (nActPerSample != nullptr && (!masked || nActStride <= 0)) return false;

        pipe.B = batch;
        pipe.d_nact = nActPerSample;
        pipe.nact_stride = nActStride;
        pipe.Kdim = k;
        pipe.n_act = nAct;
        // Before atok_rows below, which reads noPad.
        pipe.select_partial_path();
        // Mixed aux is compiled on DMAX4 and emits 64 variant values per UE;
        // that cannot target the 29-column packed row of a PD2 body. Fall back
        // to the body's standalone S/T feature extraction for mixed offsets.
        pipe.auxFeats = (PD == 2 && rank == 2 && !mixedOffsets);
        pipe.ue_rows = batch * NUE;
        pipe.tok_rows = batch * NTOK;
        pipe.atok_rows = pipe.noPad ? batch * NACT : pipe.tok_rows;
        return true;
    }
    int capacity() const override { return allocated; }
    FusionStatus fusionStatus() const override
    {
        const int signature = pipe.body_all_signature();
#if ML_M3_ACC_FP32 || ML_M3_REDUCE_FP32
        constexpr bool precisionSupported = false;
#else
        constexpr bool precisionSupported = true;
#endif
        const char* reason = device_policy::fusionReason(
            {{}, pipe.bodyAllHardware}, pipe.bodyAllRequested, precisionSupported);
        if (pipe.bodyAllHardware && pipe.bodyAllRequested && precisionSupported && signature == 0)
            reason = "shape_or_arithmetic_or_configuration";
        return {signature, pipe.hemb_inv_fused_on(), reason};
    }
    void setExposed(bool exposed) override { pipe.exposedTail = exposed; }
    void setModelCapacity(int capacity) override { pipe.modelCapacity = capacity; }
    bool setArithmeticPolicy(int referenceBatch, bool referenceExposed) override {
        return pipe.arithmeticPolicy.set({referenceBatch, pipe.modelCapacity, allocated,
                                          Cfg::kNUe, PD, masked, referenceExposed});
    }
    void hembed(cudaStream_t stream) override { pipe.stage_hembed(stream); }
    void le0Inv(cudaStream_t stream) override { pipe.stage_le0_inv(stream); }
    void run(cudaStream_t stream, int stage) override { pipe.run(stream, stage); }
    bool maskDeadLanes(const uint8_t* ueRanks, int strideBytes,
                       cudaStream_t stream) override {
        constexpr int DMAX = Cfg::kDMax;
        if (ueRanks == nullptr || strideBytes <= 0) return false;
        const int total = pipe.B * Cfg::kNUe * DMAX * DMAX;
        if (total <= 0) return false;
        // The output projection consumed this exact descriptor and already
        // stored the masked S/T values. Other descriptors/shapes keep the pass.
        if (pipe.rawMaskFused && pipe.rawRanks == ueRanks && pipe.rawRankStride == strideBytes)
        {
            return true;
        }
        return ml_bfw_1::launch_kernel<kMaskDeadLanes>(
                   dim3((total + 255) / 256), dim3(256), 0, stream,
                   pipe.raw, ueRanks, strideBytes, Cfg::kNUe, DMAX,
                   Cfg::kNPerUeOut, total)
               == CUDA_SUCCESS;
    }
    const __half* raw() const override { return pipe.raw; }
    const __half* mu() const override { return pipe.mu; }
    __half* auxFeats() const override { return pipe.aux_feats_dst(); }
    int auxFeatStride() const override { return pipe.aux_feat_stride(); }
};

template <class Cfg, int PD>
[[nodiscard]] Base* make(int batch, bool masked, const device_policy::Policy& devicePolicy) noexcept
{
    auto* impl = new(std::nothrow) Impl<Cfg, PD>{};
    if (impl == nullptr) return nullptr;
    if (!impl->setUp(batch, masked, devicePolicy)) {
        delete impl;
        return nullptr;
    }
    return impl;
}

template <class Cfg>
[[nodiscard]] Base* makeForPacking(int featurePacking, int batch, bool masked,
                                   const device_policy::Policy& devicePolicy) noexcept
{
    if constexpr (kMaxFeaturePacking == 1)
        return featurePacking == 1 ? make<Cfg, 1>(batch, masked, devicePolicy) : nullptr;
    if constexpr (kMaxFeaturePacking == 2)
        return featurePacking == 2 ? make<Cfg, 2>(batch, masked, devicePolicy) : nullptr;
    if constexpr (kMaxFeaturePacking == 4)
    {
        if(featurePacking == 2) return make<Cfg, 2>(batch, masked, devicePolicy);
        if(featurePacking == 4) return make<Cfg, 4>(batch, masked, devicePolicy);
    }
    return nullptr;
}

} // namespace

struct Handle {
    Base* impl = nullptr;
};

Handle* create(int nUePoint, bool masked, int batch, int featurePacking,
               const device_policy::Policy& devicePolicy) noexcept
{
    using namespace ml_bfw_1::samples;
    if (batch <= 0) return nullptr;

    // Only three points are reachable under pinning, and that is a consequence
    // rather than a choice: nUePoint == bucket / rank with bucket in {16, 32}
    // and rank in {1, 2, 4} gives {16, 8, 4, (32), 16, 8}, and the 32 is
    // unreachable because rank 1 caps K at nUe <= 16 and so never leaves bucket
    // 16. M3ConfigN6/N10/N12 are therefore dead here, and instantiating the
    // pipeline for them would cost ~4.5 MB per architecture to no purpose. The
    // config structs remain in m3_shared.h because the individual masked kernels
    // still use them without instantiating the complete pipeline.
    //
    // A rank that does not divide its bucket -- rank 3 -- has no integral point
    // at all and would arrive here having already failed to resolve. Refusing
    // an unknown point keeps that a failure instead of a silent rounding.
    Base* impl = nullptr;
    switch (nUePoint) {
        case 4:  impl = makeForPacking<M3ConfigN4>(featurePacking, batch, masked, devicePolicy); break;
        case 8:  impl = makeForPacking<M3ConfigN8>(featurePacking, batch, masked, devicePolicy); break;
        case 16: impl = makeForPacking<M3ConfigN16>(featurePacking, batch, masked, devicePolicy); break;
        default: return nullptr;
    }
    if (impl == nullptr) return nullptr;
    auto* handle = new(std::nothrow) Handle{};
    if (handle == nullptr) {
        delete impl;
        return nullptr;
    }
    handle->impl = impl;
    return handle;
}

bool loadWeights(Handle* handle, const WeightPack& pack, CUstream stream,
                 std::string& missingName) noexcept
{
    try {
        return handle->impl->loadWeights(pack, stream, missingName);
    } catch (...) {
        // bindWeights stages the pack in a std::vector before uploading.
        missingName = "<host staging allocation>";
        return false;
    }
}

void setInputs(Handle* handle, const float* channelNorm, const float* s0, const float* t0,
               const float* snr, const int* offsets, int offStride,
               const uint8_t* rawRanks, int rawRankStride) noexcept
{
    handle->impl->setInputs(channelNorm, s0, t0, snr, offsets, offStride,
                            rawRanks, rawRankStride);
}

bool setPoint(Handle* handle, int batch, int k, int nAct, int rank, bool mixedOffsets,
              const uint8_t* nActPerSample, int nActStride) noexcept
{
    return handle->impl->setPoint(batch, k, nAct, rank, mixedOffsets,
                                  nActPerSample, nActStride);
}
FusionStatus fusionStatus(const Handle* handle) noexcept { return handle->impl->fusionStatus(); }
int capacity(const Handle* handle) noexcept { return handle->impl->capacity(); }
void setExposed(Handle* handle, bool exposed) noexcept { handle->impl->setExposed(exposed); }
void setModelCapacity(Handle* handle, int capacity) noexcept { handle->impl->setModelCapacity(capacity); }
bool setArithmeticPolicy(Handle* handle, int referenceBatch, bool referenceExposed) noexcept
{
    return handle != nullptr && handle->impl != nullptr &&
           handle->impl->setArithmeticPolicy(referenceBatch, referenceExposed);
}
void hembed(Handle* handle, cudaStream_t stream) noexcept { handle->impl->hembed(stream); }
void le0Inv(Handle* handle, cudaStream_t stream) noexcept { handle->impl->le0Inv(stream); }
void run(Handle* handle, cudaStream_t stream, int stage) noexcept
{
    handle->impl->run(stream, stage);
}

bool maskDeadLanes(Handle* handle, const uint8_t* ueRanks, int strideBytes,
                   cudaStream_t stream) noexcept
{
    return handle->impl->maskDeadLanes(ueRanks, strideBytes, stream);
}
const __half* raw(const Handle* handle) noexcept { return handle->impl->raw(); }
const __half* mu(const Handle* handle) noexcept { return handle->impl->mu(); }
__half* auxFeats(const Handle* handle) noexcept { return handle->impl->auxFeats(); }
int auxFeatStride(const Handle* handle) noexcept { return handle->impl->auxFeatStride(); }

void destroy(Handle* handle) noexcept
{
    if (handle == nullptr) return;
    delete handle->impl;
    delete handle;
}

} // namespace ml_bfw::body
