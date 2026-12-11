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

// ML-BFW contract v3: model-owned FP16 SRS adaptation, native FP32 core,
// and direct BFP9 output adaptation for the Aerial DL BFW path.
//
// Contract v3 (ml_bfw_model.h): one runtime library contains one fixed-K model.
// The library owns both Aerial adaptation kernels and the native FP32 solver core.
//
//   enqueue(stream, batchSize):
//     sanitize the inactive entries, then the unfolded-WMMSE solve
//         gram(H) -> rZF init -> [ Frobenius(H) || channel embed || le0 invariant ]
//           -> WMMSE aux
//           -> n_stages x [ M3 conv_h body -> fused decode + Woodbury V-solve -> aux ]
//     then mask the inactive entries' weights. Every intermediate stays on-device.
//
// The batch window is partitioned into up to three disjoint sample subsets that run
// on their own streams (see planSplit). One subset's occupancy-capped physics has
// idle warp slots; another's grid-starved transformer body has idle SMs. Neither
// fills the machine alone, and co-scheduling them does. The partition is bit-exact
// by construction: identical per-sample kernels, only the sample ranges differ.
//
// WEIGHTS: embedded blob only (ml_bfw_embedded_weights.h), zero runtime file I/O.
// CUDA-graph safe: enqueue uploads the prepared binding descriptors, launches kernels,
// and records/waits events on pre-created resources. It performs no host synchronization,
// allocation, filesystem I/O, or host branching on device data.

#include "fusion_defaults.h"
#include "device_policy_cuda.h"
#include "nvlog.hpp"
#include "l2_cache_policy.h"
#include "block_reduce.cuh"
#include "pipeline_launch.h"    // pg::gram / rzf / aux_pad / phys_fused
#include "pipeline_launch_m3.h" // pgm3::frob_norm / zero_pad
#include "ml_bfw_body.h"
#include "ml_bfw_pack_layout.cuh"
#include "ml_bfw_pack_internal.cuh"
#include "ml_bfw_input_snr_scale.cuh"
#include "ml_bfw_embedded_weights.h"
#include "ml_bfw_glue.h"
#include "ml_bfw_model.h"
#include "ml_bfw_weights.h"
#include "compression_decompression/bfw_blockFP.cuh"

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <mma.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <type_traits>
#include <vector>

#ifndef ML_BFW_L2_PERSIST
#define ML_BFW_L2_PERSIST 0
#endif

namespace ml_bfw
{

// ---- this library's compile-time CAPACITY ----------------------------------
// N is a property of the trained solver, not a deployment knob: the physics
// kernels are instantiated for it. The other three are EXTENTS -- what the
// buffers and the adaptation kernels' shared memory are sized for -- and no
// longer name the single point this library runs. Contract v4 moved the point
// itself into mlBfwStaticConfig, because the physics and body kernels always
// resolved it at call time; only the extents were ever compile-time.
constexpr int CAP_K = ML_BFW_MODEL_MAX_STREAMS;             // largest bucket, 16 or 32
constexpr int BUCKET_N = static_cast<int>(ML_BFW_MODEL_GNB_ANT);       // gNB antennas
constexpr int CAP_D = static_cast<int>(ML_BFW_MODEL_MAX_RANK);         // largest layout rank served
constexpr int CAP_NUE = static_cast<int>(ML_BFW_MODEL_MAX_UES);        // largest UE count
// The point an unconfigured instance runs. Separate from the caps on purpose:
// see ml_bfw_model.h -- deriving it from them is how widening an extent moves
// every caller that passes 0.
constexpr int DEF_D = static_cast<int>(ML_BFW_MODEL_DEFAULT_RANK);
constexpr int DEF_NUE = static_cast<int>(ML_BFW_MODEL_DEFAULT_UES);
constexpr int BUCKET_DMAX = 4;                                // padded per-UE block extent
// Longest row of the cumulative per-UE stream-offset table, in ints. The table
// is per-entry rather than shared so that mixing rank layouts inside a batch is
// a data change, not a plumbing change. The row actually written is
// physNUe_ + 1; this is only what the allocation covers.
constexpr int kOffsetRowMax = CAP_NUE + 1;
// The trained unroll depth. It remains overridable for diagnostic comparisons
// that localize a numerical gap by running both implementations at the same
// truncated depth. The checkpoint's weights are trained at 2 and a shorter run
// is a different, worse solver, so the default is what ships.
#ifndef ML_BFW_MODEL_STAGES
#define ML_BFW_MODEL_STAGES 2u
#endif
constexpr uint32_t kModelStages = ML_BFW_MODEL_STAGES;
// The noise the WMMSE aux solves at. Keep the default matched to the checkpoint's
// NOISE_VAR = 1; the former 1e-3 deployment convention is ill-conditioned for
// single-UE multi-layer solves and does not match training. The define remains
// available for explicit off-noise diagnostics, whose scorer and reference must
// use the same value as this build.
#ifndef ML_BFW_MODEL_NOISE_POWER
#define ML_BFW_MODEL_NOISE_POWER 1.0F
#endif
constexpr float kModelNoisePower = ML_BFW_MODEL_NOISE_POWER;
constexpr uint32_t kFinalThreads = 256;
constexpr uint16_t kMaxPrbGroupIndex = 136;

/**
 * The operating point, resolved once in configure() from the caller's
 * (n_ues, rank) and read everywhere a kernel needs a shape.
 *
 * `bucket` is what the physics kernels tile for and therefore what every buffer
 * STRIDE is in -- pg::aux and pg::phys derive it as K<=16?16:32 and index the
 * padded slots by it, so a stride that disagreed would put each UE's block
 * where physics is not looking. `physNUe` is bucket/rank, the point the body is
 * pinned to and the stride of the S0/T0 pad and the SNR array. `nUe` is what
 * the topology actually carries and may be smaller, with the spare slots
 * masked. The extents above bound all of them.
 *
 * `rank` and `trueRank` are separate because the rank the KERNELS tile by is not
 * always the rank the topology has. aux and phys lay each UE out as a block of
 * `rank` consecutive stream slots and require nUe * rank to land on the bucket
 * exactly; rank 3 lands on neither bucket, which is the whole of why it used to
 * be refused -- nUe * 3 leaves stream slots owned by no UE, written by nothing,
 * and read by physics as whatever the buffer held. So a rank-3 UE is presented
 * as a block of 4 slots with the fourth zero-padded, which is the same padding
 * that already serves a wholly absent UE and is exact for the same reason.
 * `rank` is that block width, `trueRank` is how many slots inside it are live,
 * and `k` stays the TRUE stream count because rZF's regularization scales with
 * it.
 *
 * For rank 1, 2 and 4 the two are equal, nUe * rank is the true K, and every
 * derived quantity is exactly what it was before the distinction existed.
 */
struct OperatingPoint final {
    int rank = CAP_D;      // LAYOUT rank: stream slots per UE block, 1 / 2 / 4
    int trueRank = CAP_D;  // live slots inside that block; <= rank
    int bucket = CAP_K;    // tiling bucket the kernels resolve, 16 or 32
    int physNUe = CAP_K / CAP_D; // bucket / rank: the config point
    int nUe = CAP_K / CAP_D;     // UEs carried; <= physNUe
    int k = CAP_K;               // TRUE stream count, nUe * trueRank
};

/**
 * The block width aux and phys tile a UE by, for a topology of this true rank.
 *
 * The smallest served block that holds the rank, so the padding is as cheap as
 * it can be: rank 3 pays a 4-wide block because there is no 3-wide one, while
 * ranks 1, 2 and 4 pay nothing and keep the layout they already had.
 */
[[nodiscard]] constexpr int layoutRank(int trueRank) noexcept
{
    return trueRank <= 1 ? 1 : (trueRank <= 2 ? 2 : 4);
}

// Preserve the champion's compact PD2 body for rank 1/2 while using PD4 only
// where rank 3/4 needs it. This is independent of the graph registry.
constexpr int kBodyPdSlots = CAP_D == 4 ? 2 : 1;
[[nodiscard]] constexpr int bodyPdFor(int trueRank) noexcept
{
    return CAP_D == 4 ? (trueRank <= 2 ? 2 : 4) : CAP_D;
}
[[nodiscard]] constexpr int bodyPdIndex(int pd) noexcept
{
    return CAP_D == 4 && pd == 4 ? 1 : 0;
}

// The compiled body config points, in the order the body pool indexes them.
// Only these three are reachable, and that follows from the pinning rule rather
// than from a choice: the point is bucket / LAYOUT rank, bucket is 16 or 32 and
// the layout rank is 1, 2 or 4, and rank 1 never leaves bucket 16 because
// nUe <= 16 caps K there. Rank 3 reaches no new point, because it rides the
// 4-wide layout and so lands on the same 4 and 8 that rank 4 does.
constexpr int kBodyPoints[] = {4, 8, 16};
constexpr int kBodyPointCount = static_cast<int>(sizeof(kBodyPoints) / sizeof(kBodyPoints[0]));
// Each config point needs at most two body instances: one for a topology that
// fills its canvas exactly (the fully fused codegen) and one for a topology
// that does not (the masked fallback). The masked instance serves EVERY
// sub-bucket UE count on that config point, because the active token count is a
// runtime kernel argument on the two kernels the fallback lands on -- so the
// variant, not the UE count, is what needs its own instance.
constexpr int kBodyVariants = 2;
constexpr int kBodyPoolSlots = kBodyPdSlots * kBodyPointCount * kBodyVariants;
[[nodiscard]] constexpr int bodyPoolSlot(int bodyCfg, bool masked, int pd) noexcept
{
    return bodyPdIndex(pd) * (kBodyPointCount * kBodyVariants)
           + bodyCfg * kBodyVariants + (masked ? 1 : 0);
}
constexpr int kTokensPerUe = body::kTokensPerUe;
// The adaptation kernels place the complete sample batch in grid.y.
constexpr uint32_t kMaxGridYBatch = 65535U;

/** Index into kBodyPoints, or -1 when the UE count is not a compiled point. */
[[nodiscard]] constexpr int bodyCfgIndex(int physNUe) noexcept
{
    for(int i = 0; i < kBodyPointCount; ++i)
    {
        if(kBodyPoints[i] == physNUe) return i;
    }
    return -1;
}

/**
 * The largest number of topologies a build can serve.
 *
 * Counted rather than guessed, so the array cannot silently truncate the
 * registry: rank 1 admits nUe 1..16 on the 16 bucket, rank 2 admits 1..8 there
 * and 9..16 on the 32 bucket, and rank 4 admits 1..4 and 5..8. Rank 3 rides the
 * rank-4 layout and so admits the same 1..4 and 5..8. A build declares a prefix
 * of that by its own MAX_RANK.
 */
constexpr int kMaxPoints = 16 + 16 + 8 + 8;

/**
 * One servable topology, together with everything its launches need.
 *
 * Wholly static: resolved in configure() and never rewritten. That is what keeps
 * the critical phase free of resolution work, exactly as the single-point build
 * did.
 *
 * Where a topology LANDS in the window is a per-slot fact and lives in Region
 * instead, because one point can host several regions in a slot: a non-uniform
 * group runs its point with fewer live streams than the point's own, and the
 * BFP9 pack is instantiated on that count.
 */
struct PointState final {
    OperatingPoint point{};
    int bodyCfg = 0;           // index into kBodyPoints
    int bodyPd = CAP_D;        // PD2 for rank <=2, PD4 for rank >=3
    int nAct = 0;              // active body tokens; 0 when the point fills its canvas

    [[nodiscard]] bool masked() const noexcept { return nAct != 0; }
    [[nodiscard]] int poolSlot() const noexcept
    {
        return bodyPoolSlot(bodyCfg, masked(), bodyPd);
    }
};

/**
 * Resolve (nUe, rank) into a point, or report why the build cannot serve it.
 *
 * Split out of configure() because the registry has to run it over every
 * candidate topology while configure() still runs it once over the caller's
 * request: one function means the declared set and the validated request cannot
 * disagree about what "servable" means.
 *
 * It returns a bare bool rather than a reason. configure() has to explain a
 * refusal to the caller, so it re-derives the failing term itself; the registry
 * only needs to know whether to include the topology, and for it an unservable
 * shape is an absence rather than an error.
 */
[[nodiscard]] bool resolvePoint(int nUe, int trueRank, OperatingPoint& out) noexcept
{
    if(nUe <= 0 || trueRank <= 0) return false;
    // kDMax is the widest per-UE block the features are padded to, so it is also
    // the widest layout block there is.
    if(trueRank > BUCKET_DMAX) return false;

    OperatingPoint point{};
    point.rank     = layoutRank(trueRank);
    point.trueRank = trueRank;
    point.nUe      = nUe;
    point.k        = nUe * trueRank;
    // The bucket sizes the LAYOUT, not the traffic: it has to hold the padded UE
    // blocks, which is nUe * rank slots, even though only k of them are live.
    // For rank 1, 2 and 4 the two are the same number.
    const int slots = nUe * point.rank;
    point.bucket  = slots <= 16 ? 16 : 32;
    point.physNUe = point.bucket / point.rank;

    // A rank above the build's feature packing PD would have le0 read fewer
    // columns than the S/T features occupy, so it is refused rather than
    // rounded. The LAYOUT rank is what is checked, because that is the width the
    // padded per-UE block occupies and therefore what le0 must cover.
    if(point.rank > CAP_D) return false;
    if(slots > CAP_K) return false;
    if(point.bucket > CAP_K) return false;
    if(point.physNUe > CAP_NUE) return false;
    // A topology has to FIT the point it pads up to. k above the bucket needs a
    // wider bucket than the one k itself selected, which only happens once
    // nUe * rank passes 32 and the bucket has nowhere left to grow.
    if(point.nUe > point.physNUe) return false;
    // Pinned, so it has to be a compiled point exactly -- there is no rounding
    // left to absorb a near miss.
    if(point.physNUe != 4 && point.physNUe != 8 && point.physNUe != 16) return false;
    // WITHHELD: a single UE above rank 1 returns a non-finite V at the shipped
    // noise. Every component, every sample, on the real UMa channel -- while the
    // reference solves the same input cleanly and 1x1, 2x2 and 4x2 are all fine.
    // It is a real defect rather than a limit of the operating point, and it is
    // withheld rather than fixed because the cause is not yet located; the
    // evidence gathered so far is in pipeline_launch_m3.h. Offering a topology
    // that returns NaN is worse than refusing it, so the registry does not list
    // it and supports() therefore declines it.
    //
    // Every rank, not just 2. Rank 3 and rank 4 fail the same way: 1x3 and 1x4
    // produce NaN in the padded columns and in the live ones. Rank 4 was
    // already admitted and already failed, so this refuses a point that used to
    // be offered; a refusal is the better of the two answers.
    if(nUe == 1 && trueRank >= 2 && kModelNoisePower < 1.0e-1F) return false;

    out = point;
    return true;
}

// ---- cross-sample split ------------------------------------------------------
// Sample count at which two kernel families switch to their faster large-batch
// variant: rZF drops shared-memory H staging for both K, and at K=32 the Woodbury
// solve takes two samples per CTA. A subset below this falls back to the slower
// forms, which is what makes the partition a trade rather than a free win.
constexpr int kFastFloor = 256;
// Most subsets a window is ever split into. Three opens a second physics-versus-body
// overlap window; it only pays where three Woodbury windows fit in shared memory at
// once, which holds for the shared-light K=16 solve and not for K=32.
constexpr int kMaxSubsets = 3;

// Capacity assertions only. The operating point is a runtime value now, so what
// it has to satisfy -- a compiled body point, a rank the physics kernels have an
// instantiation for, a bucket that fits the extent -- is checked in configure()
// against the caller's request rather than here against the build.
static_assert(CAP_NUE * CAP_D >= CAP_K,
              "MAX_UES * MAX_RANK must cover MAX_STREAMS, or the widest point "
              "the build declares cannot fill its own bucket");
static_assert(CAP_D == 1 || CAP_D == 2 || CAP_D == 4,
              "ML_BFW_MODEL_MAX_RANK must be 1, 2 or 4 (pg::phys has no rank-3 point)");
static_assert(CAP_D <= BUCKET_DMAX, "rank must fit the body's padded per-UE block");
static_assert(CAP_K <= BUCKET_N, "stream count cannot exceed the antenna count");
static_assert(CAP_NUE <= 16, "the body's token canvas holds at most 16 UEs");

[[nodiscard]] bool isDefaultCudaStream(const CUstream stream) noexcept
{
    return stream == nullptr || stream == CU_STREAM_LEGACY || stream == CU_STREAM_PER_THREAD;
}

/** Sample counts of the subsets a window of `batch` samples is partitioned into. */
struct SplitPlan final {
    int count[kMaxSubsets] = {0, 0, 0};
    int subsets = 1;
};

/**
 * Partition `batch` samples across streams.
 *
 * Every boundary below is derived from the SM count and the kernel-variant floor,
 * never from a batch value, so no operating point is special-cased: a shape that
 * falls outside a branch simply keeps the whole window on one stream. The
 * thresholds themselves are tuning results measured on the champion; the comments
 * in the checkpoint's pipeline_m3.cu carry the A/B evidence for each.
 */
[[nodiscard]] SplitPlan planSplit(int batch, int nSMs, int bucket)
{
    SplitPlan plan;
    plan.count[0] = batch;

    // Every threshold keys on the BUCKET rather than on the build's capacity: the
    // kernel variants these thresholds were tuned against are selected by the
    // bucket the solve actually runs at, so a K=16 point on a K=32-capable build
    // must plan like K=16 or it inherits a partition measured for a different
    // solve.
    //
    // Splitting costs one subset its fast kernel variants, so it has to buy back
    // more than that in overlap. At K=32 the physics-heavy solve only wins when
    // both subsets clear the floor; at K=16 the long body co-schedules well enough
    // that an uneven fast+slow pair still wins.
    const int splitFloor = bucket >= 32 ? 2 * kFastFloor : kFastFloor + nSMs;
    if(batch < splitFloor) return plan;

    plan.subsets = (bucket <= 16 && batch >= 3 * kFastFloor) ? 3 : 2;
    if(plan.subsets == 3)
    {
        // Leader minimized to the floor: it launches first and is the long pole, so
        // the shortest leader that still keeps the fast rZF minimizes the critical
        // path. The two followers take the even remainder, and their unequal size
        // relative to the leader keeps the three Woodbury windows out of lockstep.
        plan.count[0] = kFastFloor;
        plan.count[1] = (batch - kFastFloor) / 2;
        plan.count[2] = batch - kFastFloor - plan.count[1];
        return plan;
    }

    if(batch >= 2 * kFastFloor)
    {
        // Both subsets can clear the floor, so the partition is about de-aligning
        // the two physics windows rather than about variant selection. K=32 sizes
        // the follower to exactly one co-schedule wave of its two-samples-per-CTA
        // Woodbury; K=16's Woodbury is register-cheap enough that a whole window
        // already fits one wave, leaving the symmetric split best.
        plan.count[0] = bucket >= 32 ? std::max(kFastFloor, batch - 6 * nSMs) : batch / 2;
    }
    else
    {
        // Cannot halve with both above the floor, so one subset loses the fast rZF
        // either way. The leader is the long pole -- it launches first and the
        // follower is absorbed in its shadow -- and the shadow is now long enough to
        // hide two co-schedule waves of follower body, so size the follower to that
        // and give the leader the rest. The floor never binds in this branch.
        plan.count[0] = std::max(nSMs, batch - 2 * nSMs);
    }
    plan.count[1] = batch - plan.count[0];
    return plan;
}



#include "ml_bfw_input_fusion.cuh"

/**
 * Gather FP16 SRS into the model's native FP32 [B][64][bucket] channel.
 *
 * bucket and physNUe arrive as arguments rather than as the build's constants:
 * the strides they index are the operating point's, not the capacity's, and a
 * kernel that assumed the capacity would write each UE's block at the wrong
 * offset the moment the point is narrower than the build. Nothing here is sized
 * at compile time, so there is no shared-memory reason to specialize on them
 * either.
 *
 * The layout rank used to arrive too, to turn a stream count into a UE count.
 * It no longer does: the per-entry column map carries the same information
 * exactly, and carries it correctly when the layout rank is wider than the
 * topology's own.
 */
__global__ void adaptSrsToModelKernel(const AdaptEntry* entries,
                                      float2* channel,
                                      float* snr,
                                      uint32_t* flags,
                                      uint32_t batchSize,
                                      uint32_t bucket,
                                      uint32_t physNUe)
{
    const uint32_t linear = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t elementsPerEntry = BUCKET_N * bucket;
    const uint32_t total = batchSize * elementsPerEntry;
    if(linear >= total) return;

    const uint32_t b = linear / elementsPerEntry;
    const uint32_t nk = linear - b * elementsPerEntry;
    const uint32_t antenna = nk / bucket;
    const uint32_t stream = nk - antenna * bucket;
    const AdaptEntry& entry = entries[b];

    if(antenna == 0 && stream == 0)
    {
        flags[b] = entry.active ? ML_BFW_ENTRY_ACTIVE : ML_BFW_ENTRY_INACTIVE;
    }
    if(antenna == 0 && stream < physNUe)
    {
        // entry.nUe rather than streams/rank: those agree only while the layout
        // rank is the true rank, and at rank 3 streams/rank floors (12/4 = 3 for
        // 4 UEs) and would leave the last UE's SNR at the padding value.
        // Finite active values are saturated to the model's practical operating
        // range here at the common wrapper-in boundary. Padded UE positions and
        // inactive entries retain their separate nominal conditioning value.
        snr[static_cast<size_t>(b) * physNUe + stream] =
            entry.active && stream < entry.nUe
                ? saturateModelSnrDb(entry.snrDb[stream])
                : ML_BFW_PADDING_SNR_DB;
    }

    // The column's own source, not the column index. They are the same number
    // for every topology whose layout rank is its true rank; where they differ
    // the live streams sit at the front of each UE's block and the padding sits
    // at its back, which is the layout aux and phys tile for.
    const uint8_t source = entry.srcOfColumn[stream];
    float2 value{0.0F, 0.0F};
    if(entry.active && source != kDeadColumn)
    {
        const AdaptLayer& layer = entry.layers[source];
        uint16_t sourcePrg = static_cast<uint16_t>(
            entry.localPrbGroup * layer.prbGroupStride + layer.startPrbGroupOffset);
        const uint16_t absolutePrg = static_cast<uint16_t>(sourcePrg + layer.channelStartPrbGroup);
        const uint16_t endValidPrg = static_cast<uint16_t>(
            layer.startValidPrg + layer.nValidPrg - 1);
        sourcePrg = static_cast<uint16_t>(
            max(layer.startValidPrg, min(absolutePrg, endValidPrg))
            - layer.channelStartPrbGroup);
        sourcePrg = static_cast<uint16_t>(sourcePrg - (sourcePrg == kMaxPrbGroupIndex));
        const size_t sourceIndex = static_cast<size_t>(sourcePrg) * layer.strides[0]
            + static_cast<size_t>(antenna) * layer.strides[1]
            + static_cast<size_t>(layer.ueLayerIndex) * layer.strides[2];
        value = __half22float2(layer.channel[sourceIndex]);
    }
    channel[linear] = value;
}

// 1 (the default) rescales every UE's adapted channel to the checkpoint's
// training convention before anything consumes it (see scaleChannelToSnrKernel).
// The build sets it from ACAR_ML_BFW_INPUT_SNR_SCALE.
#ifndef ML_BFW_INPUT_SNR_SCALE
#define ML_BFW_INPUT_SNR_SCALE 1
#endif

template <int ActiveStreams>
__device__ void packModelEntry(const AdaptEntry& entry,
                               float2* sharedWeights,
                               const float scale,
                               const uint32_t tid)
{
    constexpr int kSharedLeadingDimension = BUCKET_N + 1;
    const int32_t bytesPerBundle = 2 * BUCKET_N / 8 * 9 + 1
        + 2 * (entry.beamIdBase >= 0);
    uint8_t* output = entry.output + entry.localPrbGroup * bytesPerBundle;
    // ActiveStreams, not the bucket, is the compressor's N_LAYERS. That is the
    // whole of what sub-bucket support needs here, and it needs no change to the
    // shared compressor: N_LAYERS is only the width read, scaled and stored,
    // while the per-layer stride through the staging array is SM_LDIM, which
    // stays at the bucket's. So a shorter N_LAYERS reads the first ActiveStreams
    // layers out of a bucket-wide __shared__ array and stores exactly the width
    // the caller's coefficient buffer was sized by. Passing the bucket instead is
    // what packed a full bucket of layers into a shorter buffer, and is why
    // sub-bucket topologies used to be refused outright.
    pack_detail::bfw_scale_compress_blockFP_indexed<float2,
                               kSharedLeadingDimension,
                               BUCKET_N,
                               ActiveStreams,
                               137,
                               kFinalThreads>(sharedWeights,
                                              output,
                                              entry.beta * scale,
                                              static_cast<uint8_t>(entry.compressionBitwidth),
                                              entry.beamIdBase,
                                              static_cast<int32_t>(tid),
                                              static_cast<int32_t>(entry.nPrbGroups), entry.localPrbGroup);
}

/**
 * Normalize, scale and BFP9-pack the solved weights.
 *
 * This one IS specialized on the bucket, unlike the input adaptation: the
 * staging array is `__shared__` and therefore compile-time sized. Templating it
 * rather than sizing it at the build's capacity is what keeps a K=16 point on a
 * K=32-capable build from spending 32 streams' worth of shared memory -- 16.6 KB
 * against 8.3 KB, which at this block size is the difference between two
 * resident CTAs per SM and one.
 *
 * BucketK and ActiveStreams are separate because they are separate things, and
 * conflating them is what kept sub-bucket topologies out. BucketK sizes the
 * staging array and the load, because the bucket is what physics strides its
 * weight buffer by. ActiveStreams is how many layers the caller's coefficient
 * buffer actually holds, and therefore the only width that may be STORED. They
 * are equal exactly when the topology fills its bucket.
 *
 * Specializing on ActiveStreams too means one instantiation per reachable K, so
 * this file's device code goes from 105 KB to roughly 1.1 MB: the compressor is
 * unrolled on its layer count and every K carries its own copy. That was a
 * deliberate trade against the alternative, a runtime store bound threaded into
 * the shared bfw_scale_compress_blockFP, which costs nothing in size but puts a
 * new parameter on a compressor that cuPHY's own BFW path also calls. The size
 * is paid on module load, not per launch -- one instantiation runs and no two are
 * ever co-resident -- so the cost lands where it is cheapest to carry.
 */
/**
 * Everything the pack does before the compressor: the gather into shared memory
 * and the normalization that fixes the output scale.
 *
 * Split out of the kernel below because there are now two kernels and they share
 * every line of it. Only the LAST line differs -- which compressor width is
 * called -- and that is the whole of the difference between a region that knows
 * its stream count at build time and one that reads it per sample.
 *
 * Bit-identical to the inline version it replaces: the same statements in the
 * same order over the same shared arrays, which are now fields of one block
 * rather than five declarations.
 */

template <int BucketK>
__device__ void stagePack(const AdaptEntry& entry,
                          const float2* weights,
                          uint32_t b,
                          PackShared<BucketK>& shared,
                          uint32_t tid)
{
    float2* const sharedWeights = shared.weights;
    float* const layerScale = shared.layerScale;
    float* const antennaEnergy = shared.antennaEnergy;
    float* const reduction = shared.reduction;
    float& outputScale = shared.outputScale;

    // Staged by CALLER layer, gathered from the layer's bucket column. The two
    // differ only when the layout rank is wider than the topology's own, and
    // then the live columns are not a prefix: 4 UEs at rank 3 live at columns
    // 0,1,2, 4,5,6, 8,9,10, 12,13,14 of a 16-wide bucket. Compacting them here
    // is what lets the compressor keep reading the first ActiveStreams rows,
    // which is the one thing about it that must not change -- the width it
    // stores is the width the caller's coefficient buffer was sized by.
    //
    // columnOfLayer is the identity for every rank 1, 2 and 4 topology, padding
    // included, so this is the same gather it always was on those.
    for(uint32_t i = tid; i < BUCKET_N * BucketK; i += blockDim.x)
    {
        const uint32_t antenna = i % BUCKET_N;
        const uint32_t layer = i / BUCKET_N;
        const uint32_t stream = entry.columnOfLayer[layer];
        sharedWeights[layer * (BUCKET_N + 1) + antenna] =
            weights[static_cast<size_t>(b) * BUCKET_N * BucketK
                    + static_cast<size_t>(antenna) * BucketK + stream];
    }
    __syncthreads();

    if(entry.normalizationSelector == 0)
    {
        float energy = 0.0F;
        for(uint32_t i = tid; i < entry.streams * BUCKET_N; i += blockDim.x)
        {
            const uint32_t stream = i / BUCKET_N;
            const uint32_t antenna = i - stream * BUCKET_N;
            const float2 value = sharedWeights[stream * (BUCKET_N + 1) + antenna];
            energy += value.x * value.x + value.y * value.y;
        }
        reduction[tid] = energy;
        __syncthreads();
        for(uint32_t width = blockDim.x / 2; width != 0; width /= 2)
        {
            if(tid < width) reduction[tid] += reduction[tid + width];
            __syncthreads();
        }
        if(tid == 0) outputScale = rsqrtf(fmaxf(reduction[0], 1.0e-20F));
    }
    else
    {
        if(tid < entry.streams)
        {
            float energy = 0.0F;
            for(uint32_t antenna = 0; antenna < BUCKET_N; ++antenna)
            {
                const float2 value = sharedWeights[tid * (BUCKET_N + 1) + antenna];
                energy += value.x * value.x + value.y * value.y;
            }
            layerScale[tid] = rsqrtf(fmaxf(energy, 1.0e-20F));
        }
        __syncthreads();

        if(tid < BUCKET_N)
        {
            float energy = 0.0F;
            for(uint32_t stream = 0; stream < entry.streams; ++stream)
            {
                float2& value = sharedWeights[stream * (BUCKET_N + 1) + tid];
                value.x *= layerScale[stream];
                value.y *= layerScale[stream];
                energy += value.x * value.x + value.y * value.y;
            }
            antennaEnergy[tid] = energy;
        }
        __syncthreads();
        if(tid == 0)
        {
            float maxEnergy = antennaEnergy[0];
            for(uint32_t antenna = 1; antenna < BUCKET_N; ++antenna)
            {
                maxEnergy = fmaxf(maxEnergy, antennaEnergy[antenna]);
            }
            outputScale = rsqrtf(fmaxf(maxEnergy, 1.0e-20F));
        }
    }
    __syncthreads();
}

/**
 * Normalize, scale and BFP9-pack the solved weights at a BUILD-TIME width.
 *
 * The pack width is the configured point's K, which initialize() has already
 * matched to this instantiation. It is deliberately NOT read off entry.streams:
 * bind() pins every group to the point, so the two agree, and a runtime width
 * would cost the compile-time loop bounds and guards that
 * bfw_scale_compress_blockFP folds away. It is equally deliberately not the
 * bucket -- that is what packed a full bucket of layers into a shorter
 * coefficient buffer and is why sub-bucket topologies had to be refused.
 *
 * This is the kernel every uncollapsed region uses, and it is unchanged.
 */
template <int BucketK, int ActiveStreams>
__global__ void adaptModelToBfp9Kernel(const AdaptEntry* entries,
                                       const float2* weights,
                                       uint32_t batchSize)
{
    const uint32_t b = blockIdx.x;
    if(b >= batchSize || !entries[b].active) return;
    const AdaptEntry& entry = entries[b];
    const uint32_t tid = threadIdx.x;
    __shared__ PackShared<BucketK> shared;
    stagePack<BucketK>(entry, weights, b, shared, tid);
    static_assert(ActiveStreams >= 1 && ActiveStreams <= BucketK,
                  "the pack width must fit the staged bucket, or the store walks "
                  "past sharedWeights");
    packModelEntry<ActiveStreams>(entry, shared.weights, shared.outputScale, tid);
}

/**
 * The compressor for a PER-SAMPLE width, chosen by a switch the whole block
 * agrees on.
 *
 * The width has to be a template argument -- the compressor unrolls on it, and
 * threading a runtime bound into bfw_scale_compress_blockFP would change a
 * header cuPHY's own BFW path also calls. So the choice is made inside the
 * kernel instead of by picking the kernel: `entry` is per BLOCK, so every thread
 * takes the same branch and the switch costs a load and a compare rather than
 * divergence.
 *
 * The device code is the same size it was either way, because the whole range is
 * instantiated for the launcher table regardless of which entries are ever read.
 */
template <int BucketK, int Lo, int Hi>
__device__ void packEntryAtWidth(const AdaptEntry& entry,
                                 float2* sharedWeights,
                                 float scale,
                                 uint32_t tid,
                                 int streams)
{
    if constexpr(Lo > Hi)
    {
        (void)entry; (void)sharedWeights; (void)scale; (void)tid; (void)streams;
    }
    else if constexpr(Lo <= BucketK)
    {
        if(streams == Lo) packModelEntry<Lo>(entry, sharedWeights, scale, tid);
        else packEntryAtWidth<BucketK, Lo + 1, Hi>(entry, sharedWeights, scale, tid, streams);
    }
}

/**
 * The UNIVERSAL pack: one launch for a whole region, whatever its samples carry.
 *
 * Why this exists rather than one launch per stream count: a captured graph bakes
 * the grid and the base pointer of every node it holds, so a node set that
 * follows the binding cannot be replayed for a different binding. Splitting a
 * collapsed region into one pack launch per stream count made the node set a
 * function of which topologies the slot happened to carry, and the replay then
 * ran the capture-time set against the new slot's descriptors. Reading the width
 * out of the descriptor instead makes the node set a function of the DECLARATION
 * alone -- the point and the capacity -- which is exactly what a graph can hold.
 *
 * Used only when collapsing is enabled, so a deployment that does not ask for
 * mixed slots keeps the build-time-width kernel above, node for node.
 */
template <int BucketK, int Lo, int Hi>
__global__ void adaptModelToBfp9AnyKernel(const AdaptEntry* entries,
                                          const float2* weights,
                                          uint32_t batchSize)
{
    const uint32_t b = blockIdx.x;
    if(b >= batchSize || !entries[b].active) return;
    const AdaptEntry& entry = entries[b];
    const uint32_t tid = threadIdx.x;
    __shared__ PackShared<BucketK> shared;
    stagePack<BucketK>(entry, weights, b, shared, tid);
    packEntryAtWidth<BucketK, Lo, Hi>(entry, shared.weights, shared.outputScale, tid,
                                      static_cast<int>(entry.streams));
}

/**
 * The pack instantiation for a (bucket, K) pair, or null if K does not fit the
 * bucket. Recursive rather than a macro list so the instantiated set IS the
 * declared range and the two cannot drift.
 */
template <int BucketK, int Lo, int Hi>
[[nodiscard]] const void* packKernelFor(int k) noexcept
{
    if constexpr(Lo > Hi)
    {
        (void)k;
        return nullptr;
    }
    else if(k == Lo)
    {
        return reinterpret_cast<const void*>(adaptModelToBfp9Kernel<BucketK, Lo>);
    }
    else
    {
        return packKernelFor<BucketK, Lo + 1, Hi>(k);
    }
}

class MlBfwModel final : public IModel
{
public:
    ModelStatus configure(const mlBfwStaticConfig& config) noexcept override
    {
        if(config.struct_size != sizeof(mlBfwStaticConfig))
        {
            setError("invalid static config size");
            return ModelStatus::kInvalidArgument;
        }
        if(config.max_samples_capacity == 0)
        {
            setError("max_samples_capacity == 0");
            return ModelStatus::kInvalidArgument;
        }
        if(config.max_samples_capacity > kMaxGridYBatch)
        {
            setError("max_samples_capacity %u exceeds CUDA grid.y limit %u",
                     config.max_samples_capacity, kMaxGridYBatch);
            return ModelStatus::kUnsupported;
        }
        if(config.max_samples_capacity > static_cast<uint32_t>(INT_MAX)
           || config.max_samples_capacity > UINT32_MAX / (BUCKET_N * CAP_K))
        {
            setError("max_samples_capacity exceeds the model implementation index range");
            return ModelStatus::kUnsupported;
        }

        // Resolve the operating point. Both knobs take 0 as "the build's
        // default", so a caller that predates contract v4 -- or simply does not
        // care -- lands on exactly the point this build used to be fixed at.
        OperatingPoint point{};
        point.trueRank = config.rank == 0 ? DEF_D : static_cast<int>(config.rank);
        if(point.trueRank < 1 || point.trueRank > BUCKET_DMAX)
        {
            setError("rank %d is not served; the per-UE feature block is %d wide, which is "
                     "therefore the widest rank there is",
                     point.trueRank, BUCKET_DMAX);
            return ModelStatus::kUnsupported;
        }
        // The LAYOUT rank: rank 3 tiles as 4-wide blocks with one slot padded,
        // because nUe * 3 lands on neither bucket. See OperatingPoint.
        point.rank = layoutRank(point.trueRank);
        // MAX_RANK caps the served layout. Body packing is selected separately:
        // rank 1/2 use the qualified PD=2 specialization and rank 3/4 use PD=4.
        // The LAYOUT rank is checked because rank 3 occupies a 4-wide block.
        if(point.rank > CAP_D)
        {
            setError("rank %d needs a %d-wide per-UE block, above this build's feature "
                     "layout cap=%d; rebuild with -DML_BFW_MODEL_MAX_RANK=%du",
                     point.trueRank, point.rank, CAP_D, point.rank);
            return ModelStatus::kUnsupported;
        }
        // A caller that named a rank but not a UE count gets the 16-stream
        // bucket at that rank, which is what DEF_NUE already is at the default
        // rank. Not the WIDEST point the extents allow: that would make the
        // meaning of 0 depend on how the library was built, so 8x2 would become
        // 16x2 the day someone raises MAX_STREAMS.
        point.nUe = config.n_ues != 0  ? static_cast<int>(config.n_ues)
                    : config.rank == 0 ? DEF_NUE
                                       : 16 / point.rank;
        if(point.nUe <= 0)
        {
            setError("n_ues must be positive");
            return ModelStatus::kInvalidArgument;
        }
        point.k       = point.nUe * point.trueRank;
        // The bucket holds the padded UE BLOCKS, so it is sized from the slot
        // count rather than from the true stream count. They differ only at
        // rank 3: 5 UEs x rank 3 is 15 live streams but 20 slots, so it needs the
        // 32 bucket even though its K would have fitted the 16.
        const int slots = point.nUe * point.rank;
        point.bucket  = slots <= 16 ? 16 : 32;
        point.physNUe = point.bucket / point.rank;

        if(slots > CAP_K || point.bucket > CAP_K)
        {
            setError("%d UEs x rank %d needs %d stream slots and therefore the %d-stream "
                     "bucket, above this build's %d; rebuild with "
                     "-DML_BFW_MODEL_MAX_STREAMS=%du",
                     point.nUe, point.trueRank, slots, point.bucket, CAP_K,
                     slots <= 32 ? 32 : slots);
            return ModelStatus::kUnsupported;
        }
        if(point.physNUe > CAP_NUE)
        {
            setError("%d UEs x rank %d resolves to the %d-UE config point, above this build's "
                     "%d; rebuild with -DML_BFW_MODEL_MAX_UES=%du",
                     point.nUe, point.trueRank, point.physNUe, CAP_NUE, point.physNUe);
            return ModelStatus::kUnsupported;
        }
        // Sub-bucket operation IS served: the topology runs its bucket's config
        // point with the slack UE slots masked. What has to hold is that the
        // topology fits inside that point -- k above the bucket would need a
        // wider bucket than the one k itself selected, which only happens when
        // nUe * rank exceeds 32 and the bucket has nowhere left to grow.
        //
        // Every layer below is already exact under padding rather than merely
        // tolerant of it: rZF regularizes for the true K (lam = f(kTrue)) and
        // zero-pads its columns, aux floors the Cholesky diagonal so a zero UE
        // block yields S = T = 0, the body masks the spare tokens, and the
        // Woodbury's padded V_un columns are exactly zero because the padded
        // channel columns are. The BFP9 pack now takes the point's K rather than
        // the bucket, which is what used to overrun the caller's buffer.
        if(point.nUe > point.physNUe)
        {
            setError("%d UEs x rank %d occupies %d stream slots, above the %d-stream "
                     "bucket's %d-UE config point; a topology must fit the point it pads "
                     "up to",
                     point.nUe, point.trueRank, slots, point.bucket, point.physNUe);
            return ModelStatus::kUnsupported;
        }
        // The point is PINNED to bucket / LAYOUT rank, so it has to be one of the
        // compiled ones exactly -- there is no rounding left to absorb a near
        // miss. Only three are reachable and that follows from the pinning rather
        // than from a choice: bucket/rank over bucket in {16, 32} and layout rank
        // in {1, 2, 4} gives {4, 8, 16}, with 32/1 unreachable because rank 1
        // caps K at nUe <= 16 and so never leaves bucket 16.
        //
        // Routing rank 3 onto the 4-wide layout is what keeps this integral. A
        // rank that divided neither bucket used to arrive here with a floored
        // physNUe whose stride disagreed with physics, and was refused; now the
        // layout rank is always 1, 2 or 4, so the division is exact and the
        // refusal is unreachable. It stays as the guard for a future bucket.
        if(point.physNUe != 4 && point.physNUe != 8 && point.physNUe != 16)
        {
            setError("%d UEs x rank %d needs a %d-UE config point (%d-stream bucket "
                     "/ %d-wide block); only 4, 8 and 16 are compiled",
                     point.nUe, point.trueRank, point.physNUe, point.bucket, point.rank);
            return ModelStatus::kUnsupported;
        }

        // Every topology this build can serve, not just the one asked for.
        //
        // The caller's (n_ues, rank) survives as the DEFAULT point, which is what
        // getModelInfo still reports and what a v4 call site that screens groups
        // against a single topology still sees. What changes is that bind() may
        // now route a group to any registered point, so the request stops being
        // the only shape a slot can carry.
        //
        // Enumerated here rather than at bind() because nothing in it is
        // per-slot: resolvePoint is a pure function of the extents, and the pack
        // instantiations it selects all already exist -- packKernelFor covers
        // K = 1..16 on the 16 bucket and 17..32 on the 32, so the device code for
        // the whole registry is in the module whether one point runs or forty.
        nPoints_ = 0;
        defaultPoint_ = -1;
        for(int trueRank : {1, 2, 3, 4})
        {
            for(int nUe = 1; nUe <= CAP_NUE; ++nUe)
            {
                OperatingPoint candidate{};
                if(!resolvePoint(nUe, trueRank, candidate)) continue;
                if(nPoints_ >= kMaxPoints)
                {
                    setError("the topology registry overflowed at %d points", nPoints_);
                    return ModelStatus::kUnsupported;
                }
                PointState& state = points_[nPoints_];
                state.point   = candidate;
                state.bodyCfg = bodyCfgIndex(candidate.physNUe);
                state.bodyPd  = bodyPdFor(candidate.trueRank);
                // 0 means "fills the canvas", which is what the body reads as an
                // exact hit and routes onto the fully fused codegen.
                state.nAct    = candidate.nUe == candidate.physNUe
                                    ? 0
                                    : candidate.nUe * kTokensPerUe;
                if(candidate.nUe == point.nUe && candidate.trueRank == point.trueRank)
                {
                    defaultPoint_ = nPoints_;
                }
                ++nPoints_;
            }
        }
        // resolvePoint accepted the request above, so the registry must contain
        // it. Checking rather than assuming keeps the two enumerations honest.
        if(defaultPoint_ < 0)
        {
            setError("internal: the configured %d UEs x rank %d is absent from the "
                     "topology registry",
                     point.nUe, point.trueRank);
            return ModelStatus::kUnsupported;
        }

        // The CANVAS of each (layout block width, stream bucket). A slot that
        // carries several topologies is re-laid on the narrowest one that holds
        // it, which is what turns it into a single region and therefore into
        // something a captured graph can replay.
        //
        // PINNED to the build rather than derived from the slot, and that is the
        // load-bearing property. A graph is captured before any binding exists, so
        // the node set it bakes cannot depend on what the traffic turns out to be:
        // if the canvas moved with the exact slot then the number of distinct
        // canvases would be the number of distinct slot shapes. Pinning one point
        // per COMPILED bucket keeps the capturable set a property of the build:
        // 8x2 beside 16x2 and, on a PD=4 build, 4x4 beside 8x4.
        //
        // Derive the set from the registry instead of spelling topology names:
        // a canvas point exactly fills its bucket, so nUe == physNUe. A CAP_D=2
        // build naturally has no width-4 entries.
        for (auto &byBucket : canvasOf_)
        {
            byBucket.fill(-1);
        }
        for(int index = 0; index < nPoints_; ++index)
        {
            const OperatingPoint& candidate = points_[index].point;
            const int width = candidate.rank;
            const int bucket = canvasBucketIndex(candidate.bucket);
            if ((width == 1 || width == 2 || width == 4) && candidate.trueRank == width && candidate.nUe == candidate.physNUe && bucket >= 0)
            {
                canvasOf_[width][bucket] = index;
            }
        }

        if(!ml_bfw_fusion::parseSampleSchedule(std::getenv("ML_BFW_SAMPLE_SPLIT_PLAN"),
                                      std::getenv("ML_BFW_SAMPLE_SPLIT_CANVAS"),
                                      std::getenv("ML_BFW_SAMPLE_SPLIT_STAGGER"),
                                      phase0Policy_, std::getenv("ML_BFW_SAMPLE_SPLIT_MAP")))
        {
            setError("invalid ML-BFW sample split policy (plan/canvas/stagger)");
            return ModelStatus::kInvalidArgument;
        }
        batchCapacity_ = config.max_samples_capacity;
        configured_    = true;
        clearError();
        return ModelStatus::kSuccess;
    }

    ModelStatus initialize() noexcept override
    {
        if(!configured_)
        {
            setError("initialize() before configure()");
            return ModelStatus::kInvalidArgument;
        }
        if(initialized_ || !allocs_.empty())
        {
            setError("initialize() may only be called once");
            return ModelStatus::kInvalidArgument;
        }

        CUcontext context = nullptr;
        if(cuCtxGetCurrent(&context) != CUDA_SUCCESS || context == nullptr)
        {
            setError("ML-BFW initialization requires a current CUDA context");
            return ModelStatus::kCudaError;
        }
        // The context above may live on any device, so the split-planning query must
        // name that device rather than ordinal 0. On a multi-GPU host the two differ,
        // and planSplit could otherwise pick a follower subset the checkpoint never
        // tuned for.
        CUdevice device = 0;
        if(cuCtxGetDevice(&device) != CUDA_SUCCESS)
        {
            setError("failed to resolve the ML-BFW device from the current context");
            return ModelStatus::kCudaError;
        }
        if constexpr(CAP_K >= 16)
        {
            if(!pg::preload_aux(CAP_K))
            {
                setError("failed to preload ML-BFW AUX kernels");
                return ModelStatus::kCudaError;
            }
        }
        if constexpr(CAP_K >= 16)
        {
            // Mixed N16 can reach the scalar DMAX4 kernel even in CAP_D=2 builds.
            if(!pg::preload_phys_scalar(CAP_K))
            {
                setError("failed to preload scalar ML-BFW Physics kernels");
                return ModelStatus::kCudaError;
            }
            if(batchCapacity_ == 136 && !pg::preload_phys_single_cell(CAP_K))
            {
                setError("failed to preload single-cell ML-BFW Physics kernels");
                return ModelStatus::kCudaError;
            }
        }
        if(cuStreamCreate(&setupStream_, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS)
        {
            setError("failed to create the ML-BFW setup stream");
            return ModelStatus::kCudaError;
        }

        const int B = static_cast<int>(batchCapacity_);
        // Two extents, and keeping them apart is the whole point of contract v4.
        // Since v5 the *Cap values are the ONLY ones the allocations may use: a
        // slot may now carry several topologies at once, so the live extent is a
        // property of each region rather than of the window, and it is computed
        // per point in bind(). What used to be "the point's extent" here is now
        // the capacity everywhere -- the L2 carve, the structural zeros and the
        // warm-up memsets all have to cover whatever mix a later slot brings.
        const size_t nkCap = static_cast<size_t>(B) * BUCKET_N * CAP_K;
        const size_t kkCap = static_cast<size_t>(B) * CAP_K * CAP_K;
        const size_t padCap = static_cast<size_t>(B) * CAP_NUE * BUCKET_DMAX * BUCKET_DMAX;

        // The split is planned from the CAPACITY, not from a slot's batch size, so
        // the stream topology and every base pointer are fixed before the critical
        // phase. That is what lets graph mode capture once and lets a partly filled
        // slot reuse the capture unchanged. It is planned here, ahead of the
        // allocations, because whether the window is split decides which of them
        // are needed at all.
        //
        // It is planned for the DEFAULT point's bucket, because the split is only
        // taken when that point is the only one in the slot. A mixed slot gets its
        // concurrency from having several points to run instead, and splitting
        // those as well would need a body instance per (point, subset) rather than
        // per (config, variant) -- which is the memory the pool exists to avoid.
        const CUresult deviceStatus = device_policy::query(device, devicePolicy_);
        if (deviceStatus != CUDA_SUCCESS)
        {
            setError("failed to query ML-BFW device policy (CUDA error %d)",
                     static_cast<int>(deviceStatus));
            return ModelStatus::kCudaError;
        }
        const SplitPlan plan = planSplit(B, devicePolicy_.device.smCount, defaultPoint().bucket);
        nSubsets_ = plan.subsets;
        resourceSubsets_ = nSubsets_;
        const bool qualifiedHardware = devicePolicy_.fusionQualified;
        for(int index = 0; index < nPoints_; ++index)
        {
            if (!ml_bfw_phase0::canPlanExtra(qualifiedHardware, isCanvasPoint(index),
                                             index == defaultPoint_, nSubsets_))
            {
                continue;
            }
            const OperatingPoint& point = points_[index].point;
            phase0Plans_[index] = ml_bfw_phase0::planFor(
                phase0Policy_, B, point.physNUe, point.rank);
            resourceSubsets_ = std::max(resourceSubsets_, phase0Plans_[index].subsets);
            phase0SplitAllocated_ = phase0SplitAllocated_ || phase0Plans_[index].subsets > 1;
        }
        const bool split = nSubsets_ > 1;

        // Lag the followers by one stage rather than by one Gram where the split is
        // uneven. An uneven pair is close enough to lockstep after a minimal lag that
        // both subsets sit in their physics at once; one stage of lag lands each
        // subset's body in the other's physics window instead. Where the subsets are
        // large or unequal enough to drift apart on their own, the minimal lag stays
        // better and a stage of lag costs one ramp.
        staggerAfterRzf_ = split && B < 2 * kFastFloor;
        // The narrow rZF block places two more CTAs per SM but has no effect below
        // the batch its own gate keys on. Two co-scheduled subsets clear that gate
        // together even when neither does alone, so the leader is forced onto the
        // same narrow form its follower already picked, packing both grids into
        // fewer waves. Inert at K=16, where rZF has no narrow variant.
        forceNarrow_ = split && B >= 2 * kFastFloor;
        // An FP16 copy of the channel, written by the Frobenius pass out of registers
        // it has already loaded, halves the channel bytes the DRAM-bound aux and the
        // large-batch weight reconstruction read. It is bit-identical either way --
        // both narrow the channel to FP16 on-chip regardless -- so this is purely
        // about which side wins: with a co-scheduled sibling body the extra write
        // competes with it for bandwidth and loses, and without one the read saving
        // wins. So it is used exactly when the window runs on one stream.
        halfChannel_ = !split;
        // How many naturally-keyed regions a slot needs before bind() collapses
        // them. Read from the environment rather than from the config because the
        // crossover is a property of the MACHINE, not of the deployment: one
        // masked chain replaces N fused ones, and whether that wins depends on how
        // many waves N chains leave on the table. Absent or unparseable leaves
        // collapsing off, which is the behaviour every committed point has today.
        //
        // WHERE THE CROSSOVER IS, MEASURED. ml_bfw_mixed_routing --bench, this
        // machine (RTX PRO 4500 Blackwell, 82 SMs, clocks unpinned so the two arms
        // are interleaved over three passes and each reported as a median), with
        // the TOTAL sample count held at ~240 so only the region count varies:
        //
        //   regions   fused     collapsed
        //   1         342 us      610 us   (+78%)
        //   2         344 us      573 us   (+67%)
        //   3         547 us      555 us   (+1.5%)
        //   4         826 us      563 us   (-32%)
        //   6        1155 us      548 us   (-52%)
        //   8        1549 us      551 us   (-64%)
        //
        // The collapsed arm is nearly flat -- one masked chain over the wide canvas,
        // whatever the slot carries -- while the fused arm grows about 200 us per
        // region, which is the per-region launch chain. So:
        //
        //   4 is the STREAM-mode threshold. Below it the masked body over a canvas
        //     wider than the members need costs more than the chains it replaces.
        //
        //   2 is the GRAPH-mode threshold, and the reason it differs is not a
        //     latency argument. A slot of several regions cannot be captured at
        //     all: a graph bakes its node set, and the node set is what differs
        //     between regions. So in graph mode the comparison at 2 and 3 regions
        //     is not "573 us against 344 us", it is "573 us against no graph".
        //
        // The 1-region row is the price of asking for collapsing at all and is why
        // this is opt-in: a universal instance runs the masked body and the
        // universal rZF and pack on EVERY region, including the ones that did not
        // collapse, because a captured node set must not depend on what a binding
        // happens to carry. A deployment whose slots are single-topology should
        // leave this off and keep one graph per point.
        collapseFloor_ = 0;
        if(const char* floor = std::getenv("ML_BFW_COLLAPSE_FLOOR"))
        {
            const long parsed = std::strtol(floor, nullptr, 10);
            if(parsed > 0 && parsed <= kMaxPoints) collapseFloor_ = static_cast<int>(parsed);
        }

        auto allocate = [&](auto*& pointer, size_t bytes) {
            CUdeviceptr allocation = 0;
            if(cuMemAlloc(&allocation, bytes) != CUDA_SUCCESS)
                return false;
            try
            {
                allocs_.push_back(allocation);
            }
            catch(...)
            {
                cuMemFree(allocation);
                pointer = nullptr;
                throw;
            }
            using Pointer = std::remove_reference_t<decltype(pointer)>;
            pointer = reinterpret_cast<Pointer>(allocation);
            return true;
        };

        try
        {
            allocs_.reserve(17);
            // dSinv / dTblk / dmu of the standalone benchmark are deliberately absent:
            // pg::phys_fused rebuilds the block-diagonal S^-1 / T and mu_e in its own
            // prologue, so those K x K buffers are never read. At B816/K32 they would
            // have cost 27 MB of device memory and the memsets to clear them.
            const bool allocated =
                allocate(dH_, nkCap * sizeof(float2))
                && allocate(dHn_, nkCap * sizeof(float2))
                && allocate(dV_, nkCap * sizeof(float2))
                && allocate(dVh_, nkCap * sizeof(__half2))
                && allocate(dVri_, 2 * nkCap * sizeof(float))
                && allocate(dQ_, kkCap * sizeof(float2))
                && allocate(dHen_, static_cast<size_t>(B) * sizeof(float))
                && allocate(dS0pad_, padCap * 2 * sizeof(float))
                && allocate(dT0pad_, padCap * 2 * sizeof(float))
                && allocate(dSnr_, static_cast<size_t>(B) * CAP_NUE * sizeof(float))
                // One row per POINT rather than per entry: every entry a point
                // serves shares its uniform-rank prefix sum, so the body reads
                // the row with stride 0. That takes the table from 55 KB at
                // capacity 816 to 2.7 KB, and -- more to the point -- makes it
                // independent of how a slot partitions the window.
                && allocate(dOffsets_,
                            static_cast<size_t>(kMaxPoints) * kOffsetRowMax * sizeof(int))
                && allocate(entryFlags_, static_cast<size_t>(B) * sizeof(uint32_t))
                && allocate(dEntries_, static_cast<size_t>(B) * sizeof(AdaptEntry));
            if(!allocated)
            {
                setError("GPU OOM allocating ML-BFW window buffers");
                return ModelStatus::kCudaError;
            }
            if(halfChannel_ && !allocate(dH16_, nkCap * sizeof(__half2)))
            {
                setError("GPU OOM allocating the ML-BFW FP16 channel copy");
                return ModelStatus::kCudaError;
            }
        }
        catch(...)
        {
            setError("host allocation failed during ML-BFW initialization");
            return ModelStatus::kRuntimeError;
        }

        if(cuMemHostAlloc(reinterpret_cast<void**>(&hEntries_),
                          static_cast<size_t>(B) * sizeof(AdaptEntry),
                          CU_MEMHOSTALLOC_PORTABLE) != CUDA_SUCCESS)
        {
            setError("failed to allocate pinned ML-BFW descriptor staging");
            return ModelStatus::kCudaError;
        }
        for(int b = 0; b < B; ++b)
        {
            hEntries_[b].active = 0;
            // A full block for every slot, so body::maskDeadLanes -- which sweeps
            // the whole canvas and reads this strided -- finds nothing to clear on
            // a sample no binding has filled in. The staging is host-allocated and
            // otherwise uninitialized, and an empty binding does reach the mask.
            for(int ue = 0; ue < CAP_NUE; ++ue)
                hEntries_[b].ueRank[ue] = static_cast<uint8_t>(BUCKET_DMAX);
            // And a full canvas, for the same reason: a mixed region's masked
            // kernels read the count per sample and an unfilled slot has to name
            // one the launch can walk.
            // One UE's worth of tokens and one stream: the narrowest values that
            // are valid on EVERY point, which is what an inactive entry needs to
            // be. A graph capture runs over a whole window of them and the masked
            // body reads this field as a canvas bound, so a value sized for the
            // widest point would walk off a narrower one's canvas. The results are
            // discarded, the reads are not.
            hEntries_[b].nAct = static_cast<uint8_t>(kTokensPerUe);
            hEntries_[b].kTrue = 1;
            hEntries_[b].offsets[0] = 0;
            for(int ue = 0; ue < CAP_NUE; ++ue)
                hEntries_[b].offsets[ue + 1] = 1;
        }

        // Resolve host-binary kernels before the critical phase. cudaGetFuncBySymbol is
        // the determinism guideline's exception because no cu* API resolves such kernels.
        //
        // The BFP9 pack is specialized on the bucket AND on the stream count, and
        // the stream count is a property of the GROUP rather than of the point: a
        // non-uniform group runs its point with fewer live streams. So the
        // handles are resolved into a table indexed by both, and bind() indexes
        // it rather than carrying a per-point handle.
        //
        // That costs nothing in device code beyond what the instantiation ranges
        // below already cost, since packKernelFor emits the whole range whether
        // one entry of the table is ever read or forty. Guarding the 32 bucket on
        // the capacity keeps a K=16 build from carrying a 16.6 KB-shared kernel
        // it can never reach.
        if(cudaGetFuncBySymbol(&adaptInputFunc_,
                               reinterpret_cast<const void*>(adaptSrsToModelKernel))
           != cudaSuccess)
        {
            setError("failed to preload the ML-BFW input adaptation");
            return ModelStatus::kCudaError;
        }
#if ML_BFW_INPUT_SNR_SCALE
        if(cudaGetFuncBySymbol(&scaleInputFunc_,
                               reinterpret_cast<const void*>(scaleChannelToSnrKernel))
           != cudaSuccess)
        {
            setError("failed to preload the ML-BFW input SNR scaling");
            return ModelStatus::kCudaError;
        }
#endif
        const char* physicalPack = std::getenv("ML_BFW_PHYS_PACK_FUSED");
        // The region predicate below limits the default to the 12 qualified masked points.
        physPackMode_ = qualifiedHardware && ml_bfw_fusion::enabledByDefault(physicalPack);
        const char* inputFusion = std::getenv("ML_BFW_INPUT_FUSE");
        inputFusionMode_ = qualifiedHardware && ml_bfw_fusion::enabledByDefault(inputFusion);
#if ML_BFW_INPUT_SNR_SCALE
        // The fused canvas kernel derives the normalized channel, energy and Gram
        // from the unscaled gather; the rescale runs the separate producers
        // instead.
        inputFusionMode_ = false;
#endif
        if(inputFusionMode_)
        {
            const void* functions[] = {
                reinterpret_cast<const void*>(adaptSrsFrobGramCanvasKernel<16, 8>),
                reinterpret_cast<const void*>(adaptSrsFrobGramCanvasKernel<16, 4>),
#if ML_BFW_MODEL_MAX_STREAMS >= 32
                reinterpret_cast<const void*>(adaptSrsFrobGramCanvasKernel<32, 16>),
                reinterpret_cast<const void*>(adaptSrsFrobGramCanvasKernel<32, 8>),
#endif
            };
            for (size_t j = 0; j < sizeof(functions) / sizeof(functions[0]); ++j)
            {
                if(cudaGetFuncBySymbol(&inputFusionFuncs_[j], functions[j]) != cudaSuccess
                   || cuFuncLoad(reinterpret_cast<CUfunction>(inputFusionFuncs_[j])) != CUDA_SUCCESS)
                {
                    setError("failed to preload ML-BFW canvas input fusion");
                    return ModelStatus::kCudaError;
                }
            }
        }
        for(int k = 1; k <= 16; ++k)
        {
            if(cudaGetFuncBySymbol(&pack16_[k], packKernelFor<16, 1, 16>(k)) != cudaSuccess)
            {
                setError("failed to preload the ML-BFW pack for K=%d on the 16 bucket", k);
                return ModelStatus::kCudaError;
            }
        }
        if(cudaGetFuncBySymbol(&packAny16_,
                               reinterpret_cast<const void*>(
                                   adaptModelToBfp9AnyKernel<16, 1, 16>))
           != cudaSuccess)
        {
            setError("failed to preload the ML-BFW universal pack for the 16 bucket");
            return ModelStatus::kCudaError;
        }
        if constexpr(CAP_K >= 32)
        {
            // The UNIVERSAL kernel covers 1..32 while the per-width table below
            // covers 7..32, and the two ranges differ on purpose.
            //
            // The table is reached only by an UNCOLLAPSED region, where a group
            // sits on the bucket its own point resolved to, and the derivation
            // below bounds that at 7. The universal kernel is reached only by a
            // COLLAPSED one, where the bucket is the slot's PINNED canvas and has
            // nothing to do with the group's own stream count: a 4-UE rank-1 group
            // beside a 16x2 group rides the 2-wide canvas on the 32 bucket with
            // four live streams. With the range starting at 7 its switch matched
            // nothing and the kernel returned without emitting a byte, observed
            // as an all-zero coefficient buffer.
            //
            // The six extra widths are inlined compressor bodies inside this one
            // kernel rather than six more kernels, and only on the coverage path.
            if(cudaGetFuncBySymbol(&packAny32_,
                                   reinterpret_cast<const void*>(
                                       adaptModelToBfp9AnyKernel<32, 1, 32>))
               != cudaSuccess)
            {
                setError("failed to preload the ML-BFW universal pack for the 32 bucket");
                return ModelStatus::kCudaError;
            }
            // From 7, not 17, and the lower bound is derived rather than chosen.
            // The bucket now follows the padded SLOT count, so a 32-bucket region
            // can carry far fewer live streams than 32:
            //   - a 4-wide layout reaches the 32 bucket at 5..8 UEs, and needs
            //     one UE at rank 3 or 4 to be 4-wide at all, so K >= nUe + 2 >= 7;
            //   - a 2-wide layout reaches it at 9..16 UEs and needs one UE at
            //     rank 2, so K >= nUe + 1 >= 10.
            // Uniform rank 3 at 5 UEs is the K=15 case, which is why this range
            // already had to reach below 17. Eight extra instantiations buy every
            // non-uniform group the 32 bucket can hold.
            for(int k = 7; k <= 32; ++k)
            {
                if(cudaGetFuncBySymbol(&pack32_[k], packKernelFor<32, 7, 32>(k)) != cudaSuccess)
                {
                    setError("failed to preload the ML-BFW pack for K=%d on the 32 bucket", k);
                    return ModelStatus::kCudaError;
                }
            }
        }

        // Cumulative per-UE stream offsets: ONE ROW PER POINT, not per entry.
        //
        // The body reads this table with a row stride it is told, and 0 means "one
        // layout describes every entry". Every entry a point serves has the same
        // uniform-rank prefix sum, so a point needs exactly one row and reads it
        // with stride 0 -- which is what makes the table independent of the window
        // partition, and therefore of which topologies a slot happens to carry.
        //
        // This is bit-identical to the per-entry table it replaces: the values
        // every entry read were already identical, so only the addressing changed.
        {
            std::vector<int> offsets(static_cast<size_t>(nPoints_) * kOffsetRowMax, 0);
            for(int index = 0; index < nPoints_; ++index)
            {
                int* row = offsets.data() + static_cast<size_t>(index) * kOffsetRowMax;
                for(int i = 0; i <= points_[index].point.physNUe; ++i)
                {
                    row[i] = i * points_[index].point.rank;
                }
            }
            if(cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(dOffsets_), offsets.data(),
                            offsets.size() * sizeof(int)) != CUDA_SUCCESS)
            {
                setError("failed to upload the ML-BFW stream offsets");
                return ModelStatus::kCudaError;
            }
        }

        // Embedded weights only — NO filesystem I/O.
        const EmbeddedWeight blob = findEmbeddedWeight("ml_bfw_weights.bin");
        if(!blob || !wpack_.loadBlob(blob.data, blob.size))
        {
            setError("embedded weight blob missing/invalid: %s", wpack_.error());
            return ModelStatus::kModelDataError;
        }

        // The body pool. Bodies are keyed by (packing PD, config point, fill variant) and
        // NOT by topology, which is what keeps a forty-point registry affordable:
        // the active token count is a runtime kernel argument on the two kernels
        // the masked variant lands on, so one masked 16-UE body serves 1x1 through
        // 15x1 and 9x2 through 15x2 alike. Forty bodies would cost ~240 MB; the
        // four a rank-2 build reaches cost ~36 MB.
        //
        // Instance 0 of every reachable key is sized at the FULL capacity, because
        // a mixed slot can hand any point the whole window. Instances 1 and 2
        // exist only for the default point's keys and only when the window splits.
        // A collapsed region can select its masked key even when the default
        // point fills the canvas, so followers need that variant as well. Both are
        // sized to their subset -- allocating a body larger than the batch it runs
        // is bit-identical, since every buffer is batch-outermost and the kernel
        // variant gates read the batch rather than the allocation.
        {
            std::string missing;
            auto build = [&](int cfgIndex, bool masked, int bodyPd, int instance, int batch) {
                const int poolSlot = bodyPoolSlot(cfgIndex, masked, bodyPd);
                // Default-point followers may share this pool key. Account for
                // both immutable schedules before the first allocation.
                if (masked && instance > 0)
                {
                    for(int pointIndex = 0; pointIndex < nPoints_; ++pointIndex)
                    {
                        const PointState& state = points_[pointIndex];
                        const auto& schedule = phase0Plans_[pointIndex];
                        if (instance < schedule.subsets && bodyPoolSlot(state.bodyCfg, true, state.bodyPd) == poolSlot)
                        {
                            batch = std::max(batch, schedule.count[instance]);
                        }
                    }
                }
                body::Handle*& slot = bodies_[poolSlot][instance];
                if(slot != nullptr) return ModelStatus::kSuccess;
                slot = body::create(kBodyPoints[cfgIndex], masked, batch, bodyPd, devicePolicy_);
                if(slot == nullptr)
                {
                    setError("failed to create the %d-UE PD-%d %s body for %d samples",
                             kBodyPoints[cfgIndex], bodyPd,
                             masked ? "masked" : "fused", batch);
                    return ModelStatus::kUnsupported;
                }
                body::setModelCapacity(slot, B);
                // One weight load per body. bindWeights is not keyed to the UE
                // count, so every instance reads the same embedded tensors; they
                // are per-body only because each body owns its own device copy.
                if(!body::loadWeights(slot, wpack_, setupStream_, missing))
                {
                    setError("embedded weight tensor missing or mismatched: %s",
                             missing.c_str());
                    return ModelStatus::kModelDataError;
                }
                return ModelStatus::kSuccess;
            };

            for(int index = 0; index < nPoints_; ++index)
            {
                const PointState& state = points_[index];
                const ModelStatus status =
                    build(state.bodyCfg, state.masked(), state.bodyPd, 0, B);
                if(status != ModelStatus::kSuccess) return status;
            }
            const PointState& dstate = points_[defaultPoint_];
            for(int instance = 1; instance < nSubsets_; ++instance)
            {
                const ModelStatus status =
                    build(dstate.bodyCfg, dstate.masked(), dstate.bodyPd,
                          instance, plan.count[instance]);
                if(status != ModelStatus::kSuccess) return status;
                const ModelStatus maskedStatus =
                    build(dstate.bodyCfg, true, dstate.bodyPd,
                          instance, plan.count[instance]);
                if (maskedStatus != ModelStatus::kSuccess)
                {
                    return maskedStatus;
                }
            }
            for(int pointIndex = 0; pointIndex < nPoints_; ++pointIndex)
            {
                const PointState& state = points_[pointIndex];
                const auto& schedule = phase0Plans_[pointIndex];
                for(int instance = 1; instance < schedule.subsets; ++instance)
                {
                    const ModelStatus status = build(state.bodyCfg, true, state.bodyPd,
                                                     instance, schedule.count[instance]);
                    if (status != ModelStatus::kSuccess)
                    {
                        return status;
                    }
                }
            }
        }

        for(int index = 0; index < resourceSubsets_; ++index)
        {
            Subset& subset = subsets_[index];
            subset.capacity = plan.count[index];

            // Every stream and event enqueue() touches is created here. Under CUDA-graph
            // capture creating either is forbidden, while forking onto a pre-created
            // stream and joining through pre-created events is legal — and that fork is
            // what keeps the Frobenius normalization, the channel embedding and the le0
            // invariant projection off the critical path.
            //
            // Subset 0 runs on the caller's stream, so it needs no main stream of its own.
            const bool leader = index == 0;
            if((!leader && cuStreamCreate(&subset.main, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS)
               || cuStreamCreate(&subset.side, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS
               || cuEventCreate(&subset.fork, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS
               || cuEventCreate(&subset.sideDone, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS
               || (phase0SplitAllocated_ && halfChannel_
                   && cuEventCreate(&subset.halfReady, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS)
               || (!leader && cuEventCreate(&subset.join, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS))
            {
                setError("failed to create the ML-BFW concurrency resources");
                return ModelStatus::kCudaError;
            }
        }
        if((split || phase0SplitAllocated_)
           && cuEventCreate(&evStagger_, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS)
        {
            setError("failed to create the ML-BFW stagger event");
            return ModelStatus::kCudaError;
        }
        // The FP16 channel is written on the side branch and read back on the main
        // one, so the read has to be gated on the write. The gate costs nothing in
        // practice: the rZF that precedes the read runs several times longer than the
        // Frobenius pass that produces the copy, so it is already satisfied.
        if(halfChannel_
           && cuEventCreate(&evChannelHalf_, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS)
        {
            setError("failed to create the ML-BFW FP16 channel event");
            return ModelStatus::kCudaError;
        }

        configureL2Persistence(nkCap * sizeof(float2), device);

        // Structural zeros laid down outside the per-slot path: only the D x D
        // corner of each per-UE S0/T0 slot is ever written. Over the whole capacity,
        // since which regions a slot uses is not known until bind().
        //
        // Once is enough for the layout that fills the block, and only for that
        // one. A narrower layout re-lays its own subset's zeros in runSubset,
        // because a wider layout's aux writes over them; see the clear there.
        pgm3::zero_pad(dS0pad_, dT0pad_, B, CAP_NUE, BUCKET_DMAX,
                       reinterpret_cast<cudaStream_t>(setupStream_));

        // Warmup safety: an enqueue before the wrapper's first write must not read
        // garbage flags, and must not read an uninitialized channel.
        if(cuMemsetD32Async(reinterpret_cast<CUdeviceptr>(entryFlags_), ML_BFW_ENTRY_INACTIVE,
                            static_cast<size_t>(B), setupStream_)
               != CUDA_SUCCESS
           || cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(dH_), 0, nkCap * sizeof(float2),
                              setupStream_)
                  != CUDA_SUCCESS
           // getBuffers exposes the whole capacity. A multi-region slot can
           // use fewer elements than that when some regions have K16 stride.
           // Initialize the untouched tail once, outside graph/latency capture.
           || cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(dV_), 0, nkCap * sizeof(float2),
                              setupStream_)
                  != CUDA_SUCCESS
           || (dH16_ != nullptr
               && cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(dH16_), 0,
                                  nkCap * sizeof(__half2), setupStream_) != CUDA_SUCCESS)
           || cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(dSnr_), 0,
                              static_cast<size_t>(B) * CAP_NUE * sizeof(float), setupStream_)
                  != CUDA_SUCCESS
           || cuStreamSynchronize(setupStream_) != CUDA_SUCCESS
           || cuCtxSynchronize() != CUDA_SUCCESS)
        {
            setError("CUDA error during initialize");
            return ModelStatus::kCudaError;
        }

        // Eligibility is logged once per model. Per-graph capture logs below report
        // the actual shape/precision-dependent dispatch, before latency measurement.
        NVLOGC_FMT(NVLOG_TAG_BASE_CUPHY,
                   "ML-BFW fusion init: CC={}.{}, SMs={}, qualified={}, "
                   "body={}, embedding={}, input={}, physics_pack={}, capacity={}",
                   devicePolicy_.device.computeMajor, devicePolicy_.device.computeMinor,
                   devicePolicy_.device.smCount, devicePolicy_.fusionQualified,
                   device_policy::fusionReason(devicePolicy_, ml_bfw_fusion::enabledByDefault(
                       std::getenv("ML_LOCAL_BODY_MEGA_ALL"))),
                   device_policy::fusionReason(devicePolicy_, ml_bfw_fusion::enabledByDefault(
                       std::getenv("ML_BFW_HEMB_INV"))),
                   device_policy::fusionReason(devicePolicy_, ml_bfw_fusion::enabledByDefault(
                       std::getenv("ML_BFW_INPUT_FUSE"))),
                   device_policy::fusionReason(devicePolicy_, ml_bfw_fusion::enabledByDefault(
                       std::getenv("ML_BFW_PHYS_PACK_FUSED"))), batchCapacity_);
        initialized_ = true;
        clearError();
        return ModelStatus::kSuccess;
    }

    ModelStatus getModelInfo(mlBfwModelInfo& info) const noexcept override
    {
        if(!initialized_)
        {
            setError("getModelInfo() before initialize()");
            return ModelStatus::kRuntimeError;
        }
        info                = mlBfwModelInfo{};
        info.abi_version    = ML_BFW_MODEL_CONTRACT_VERSION;
        info.implementation = ML_BFW_IMPLEMENTATION_ID;
        info.max_streams    = static_cast<uint32_t>(CAP_K);
        info.n_gnb_ant      = static_cast<uint32_t>(BUCKET_N);
        info.layers_per_ue  = static_cast<uint32_t>(CAP_D);
        info.batch_capacity = batchCapacity_;
        info.wmmse_stages   = kModelStages;
        info.io_data_type   = ML_BFW_MODEL_IO_DATA_TYPE;
        info.max_ues        = static_cast<uint32_t>(CAP_NUE);
        // The DEFAULT point, alongside the capacity above. A loader that only
        // knows v3 reads the max_* fields and sees what it always saw; one that
        // knows v4 reads these to learn which (UEs, rank) it may send.
        //
        // Since v5 an instance serves every topology in its registry, so these
        // three no longer bound what bind() accepts -- they name the point the
        // caller configured, which is the one a v4 call site will screen its
        // groups against and therefore the one that has to keep working. A v5
        // call site asks getTopologies() instead.
        // The TRUE rank, so that the caller's own invariant -- streams equals
        // n_ues times rank -- still holds. The layout rank would break it at
        // rank 3, where 4 UEs carry 12 streams in 16 slots.
        info.streams        = static_cast<uint32_t>(defaultPoint().k);
        info.n_ues          = static_cast<uint32_t>(defaultPoint().nUe);
        info.rank           = static_cast<uint32_t>(defaultPoint().trueRank);
        return ModelStatus::kSuccess;
    }

    ModelStatus getTopologies(mlBfwTopology* out,
                              uint32_t capacity,
                              uint32_t& count) const noexcept override
    {
        count = 0;
        if(!configured_)
        {
            setError("getTopologies() before configure()");
            return ModelStatus::kRuntimeError;
        }
        count = static_cast<uint32_t>(nPoints_);
        // A null buffer is the sizing call, which is why the count is written
        // before the capacity is judged: a caller asks how many there are, then
        // asks again with room for them.
        if(out == nullptr) return ModelStatus::kSuccess;
        if(capacity < count)
        {
            setError("getTopologies: %u entries need room for %u", capacity, count);
            return ModelStatus::kInvalidArgument;
        }
        for(int index = 0; index < nPoints_; ++index)
        {
            const OperatingPoint& point = points_[index].point;
            out[index].n_ues   = static_cast<uint16_t>(point.nUe);
            // The TRUE rank, not the layout rank: this list is what the caller
            // screens its UE groups against, and a group knows its own rank.
            out[index].rank    = static_cast<uint16_t>(point.trueRank);
            out[index].streams = static_cast<uint16_t>(point.k);
            out[index].bucket  = static_cast<uint16_t>(point.bucket);
        }
        clearError();
        return ModelStatus::kSuccess;
    }

    ModelStatus getBuffers(cuComplex** channel,
                           float**     snr,
                           cuComplex** weights,
                           uint32_t**  entryFlags) noexcept override
    {
        if(!initialized_)
        {
            setError("getBuffers() before initialize()");
            return ModelStatus::kRuntimeError;
        }
        if(channel == nullptr || snr == nullptr || weights == nullptr || entryFlags == nullptr)
        {
            setError("getBuffers: null out-pointer");
            return ModelStatus::kInvalidArgument;
        }
        *channel    = reinterpret_cast<cuComplex*>(dH_);
        *snr        = dSnr_;
        *weights    = reinterpret_cast<cuComplex*>(dV_);
        *entryFlags = entryFlags_;
        return ModelStatus::kSuccess;
    }

    ModelStatus bind(const mlBfwBinding& binding,
                     uint32_t& activeEntries) noexcept override
    {
        activeEntries = 0;
        if(!initialized_)
        {
            setError("bind() before initialize()");
            return ModelStatus::kInvalidArgument;
        }
        if(binding.struct_size != sizeof(mlBfwBinding)
           || (binding.group_count != 0 && binding.groups == nullptr)
           || binding.normalization_selector > 1 || binding.compression_bitwidth != 9
           || !std::isfinite(binding.beta) || binding.beta <= 0.0F)
        {
            setError("invalid ML-BFW binding");
            return ModelStatus::kInvalidArgument;
        }

        // The point the caller says this slot runs on, if it says one. Resolved
        // before any routing so that an empty binding can be laid out as it and a
        // populated one can be checked against it.
        expectPoint_ = -1;
        if(binding.expect_n_ues != 0 || binding.expect_rank != 0)
        {
            const int nUe = static_cast<int>(binding.expect_n_ues);
            const int rank = static_cast<int>(binding.expect_rank);
            expectPoint_ = findPoint(nUe, rank);
            if(expectPoint_ < 0)
            {
                setError("ML-BFW binding expects %d UEs x rank %d, which this build "
                         "does not serve", nUe, rank);
                return ModelStatus::kUnsupported;
            }
        }
        // And which FORM of it: the fused chain, or the canvas that carries any
        // topology as one region. See the field's doc for why a point alone does
        // not name a node set. A caller naming the form without naming the point
        // has said nothing the layout can act on, so it is a malformed binding
        // rather than a default.
        expectCollapsed_ = binding.expect_collapsed != 0;
        if(expectCollapsed_ && expectPoint_ < 0)
        {
            setError("ML-BFW binding asks for the canvas form without naming a point");
            return ModelStatus::kInvalidArgument;
        }
        if(expectCollapsed_ && !isCanvasPoint(expectPoint_))
        {
            setError("ML-BFW binding asks for the canvas form of %d UEs x rank %d, "
                     "which is not this build's %d-wide canvas",
                     static_cast<int>(binding.expect_n_ues),
                     static_cast<int>(binding.expect_rank),
                     points_[expectPoint_].point.rank);
            return ModelStatus::kUnsupported;
        }

        // Route each group to its topology, then lay the topologies out.
        //
        // Two passes, because a region's origin depends on how many samples every
        // region ahead of it holds: the first tallies the samples per point, the
        // second writes the entries once each point knows where its region
        // starts. A single pass would need either a per-point staging buffer or a
        // fixed partition of the window, and a fixed partition is what makes a
        // forty-point registry useless -- at capacity 816 each point would get 20
        // samples whether it is used or not.
        //
        // Entry ORDER within the window is free, which is what makes this legal:
        // every entry carries its own output pointer, so reordering changes where
        // a sample is solved, not where its answer goes.
        nLayouts_ = 0;

        std::array<int, kMaxPoints> layoutOf{};
        // What the first pass resolves per group, so the second can decide how to
        // group them without resolving anything again.
        std::array<int, kMaxPoints> groupPoint{};
        std::array<int, kMaxPoints> groupStreams{};
        std::array<int, kMaxPoints> groupNUe{};
        // The group's own widest TRUE rank, which is not recoverable from its
        // point once a region may be collapsed: the point is then the canvas's
        // and carries the canvas's rank.
        std::array<int, kMaxPoints> groupRank{};
        std::array<bool, kMaxPoints> groupMixed{};
        std::array<CUfunction, kMaxPoints> groupPack{};
        for(uint32_t groupIndex = 0; groupIndex < binding.group_count; ++groupIndex)
        {
            const mlBfwGroupInput& group = binding.groups[groupIndex];
            if(group.n_prb_groups == 0 || group.layers == nullptr
               || group.ue_snr_db == nullptr || group.bfw_comp_coef == nullptr)
            {
                setError("unsupported ML-BFW group %u", groupIndex);
                return ModelStatus::kUnsupported;
            }
            if(groupIndex >= layoutOf.size())
            {
                setError("ML-BFW binding carries %u groups, above the %zu supported",
                         binding.group_count, layoutOf.size());
                return ModelStatus::kUnsupported;
            }

            // How many UEs, and how wide the block they are laid out in has to
            // be. A non-uniform group names its own UE count, because once the
            // ranks may differ `streams` no longer recovers it; a uniform one
            // still derives it, and rank 0 still means the configured point's,
            // so a v4 call site is read exactly as it was.
            int nUe = static_cast<int>(group.n_ues);
            int maxRank = 0;
            if(group.ue_ranks != nullptr)
            {
                if(nUe <= 0 || nUe > CAP_NUE)
                {
                    setError("ML-BFW group %u declares per-UE ranks for %d UEs, which is "
                             "outside 1..%d", groupIndex, nUe, CAP_NUE);
                    return ModelStatus::kUnsupported;
                }
                uint32_t sum = 0;
                for(int ue = 0; ue < nUe; ++ue)
                {
                    const int rank = static_cast<int>(group.ue_ranks[ue]);
                    if(rank < 1 || rank > BUCKET_DMAX)
                    {
                        setError("ML-BFW group %u gives UE %d rank %d, outside 1..%d",
                                 groupIndex, ue, rank, BUCKET_DMAX);
                        return ModelStatus::kUnsupported;
                    }
                    maxRank = std::max(maxRank, rank);
                    sum += static_cast<uint32_t>(rank);
                }
                if(sum != group.streams)
                {
                    setError("ML-BFW group %u declares %u layers but its per-UE ranks "
                             "sum to %u", groupIndex, group.streams, sum);
                    return ModelStatus::kUnsupported;
                }
            }
            else
            {
                const int rank = group.rank != 0 ? static_cast<int>(group.rank)
                                                 : defaultPoint().trueRank;
                if(rank <= 0 || group.streams % static_cast<uint32_t>(rank) != 0)
                {
                    setError("ML-BFW group %u carries %u layers over a uniform rank %d, "
                             "which does not divide evenly; declare per-UE ranks for a "
                             "non-uniform group", groupIndex, group.streams, rank);
                    return ModelStatus::kUnsupported;
                }
                const int derived = static_cast<int>(group.streams) / rank;
                if(nUe != 0 && nUe != derived)
                {
                    setError("ML-BFW group %u declares %d UEs but %u layers over rank %d "
                             "describes %d", groupIndex, nUe, group.streams, rank, derived);
                    return ModelStatus::kUnsupported;
                }
                nUe = derived;
                maxRank = rank;
            }

            // The point is keyed on the BLOCK WIDTH, not on the group's ranks:
            // aux and phys need a uniform per-UE block, so a group whose widest
            // UE is rank 3 runs the 4-wide topology with the surplus slots
            // padded, and one whose widest is rank 2 runs the 2-wide one. For a
            // uniform rank 1, 2 or 4 group the two are equal and this resolves
            // to the same point as before, with the same K.
            // A uniform group still keys on its own rank, so rank 3 keeps landing
            // on the rank-3 point getTopologies() advertises rather than being
            // folded into the rank-4 one -- same layout, but a different declared
            // topology and a different K.
            const int block = layoutRank(maxRank);
            const int index = group.ue_ranks != nullptr ? findPoint(nUe, block)
                                                        : findPoint(nUe, maxRank);
            if(index < 0)
            {
                setError("ML-BFW group %u asks for %d UEs in a %d-wide block (%u layers, "
                         "widest rank %d), which this build does not serve",
                         groupIndex, nUe, block, group.streams, maxRank);
                return ModelStatus::kUnsupported;
            }
            const CUfunction pack = packFor(points_[index].point.bucket,
                                            static_cast<int>(group.streams));
            if(pack == nullptr)
            {
                setError("no ML-BFW pack instantiation for %u streams on the %d-stream "
                         "bucket, which group %u needs",
                         group.streams, points_[index].point.bucket, groupIndex);
                return ModelStatus::kUnsupported;
            }
            groupPoint[groupIndex] = index;
            groupPack[groupIndex] = pack;
            groupNUe[groupIndex] = nUe;
            groupStreams[groupIndex] = static_cast<int>(group.streams);
            groupRank[groupIndex] = maxRank;
            groupMixed[groupIndex] = group.ue_ranks != nullptr || maxRank == 3;
        }

        // Group the routed groups into regions.
        //
        // Two keyings, and which one is used is a policy decision rather than a
        // correctness one, so it is made once here and nothing below knows which
        // was taken.
        //
        // The NATURAL keying is (point, stream count). It is keyed on the stream
        // count as well as the point because the pack is instantiated on it: a
        // plain 4x2 and a 4-UE group at ranks {2,2,1,1} are the same layout and
        // the same body instance but emit 8 and 6 layers. Every group in such a
        // region agrees about everything, so each of them receives exactly what it
        // would have received alone -- which is the property ml_bfw_mixed_routing
        // asserts, and the reason this keying is the default.
        //
        // The COLLAPSED keying is (bucket, block width). Every topology sharing
        // those shares its buffer strides, its kernel set and its grid shapes, so
        // one region can carry all of them -- one solve chain instead of one per
        // topology, and one region is capturable where several are not. What it
        // costs is exactly what the natural keying buys: a region that mixes UE
        // counts is partial on some samples, which forces the masked body variant
        // onto ALL of them, so a group that would have run the fused body no
        // longer receives the same bytes. That is a real change, not a rounding
        // one, and it is why collapsing is off unless a deployment asks for it.
        // The canvas of every group: the build's pinned canvas for the WIDEST block
        // width anywhere in this slot, resolved once in configure() and read here.
        // Resolved for every group whether or not its family collapses, because the
        // collapse decision is made per family and needs the families named first.
        //
        // Keyed on the widest width IN THE SLOT rather than on each group's own
        // width, so a slot carrying a rank-1 group beside a rank-2 group is one
        // family and therefore one region. Both halves of that matter:
        //
        //   the narrow member riding a wider block is the zero-pad contract already
        //   in force -- a rank-1 UE on a 2-wide block is one live lane and one pad,
        //   exactly what a rank-3 UE does on a 4-wide one, and kMaskDeadLanes reads
        //   the per-UE rank to hold the dead corner at zero;
        //
        //   keying on each group's own width instead would leave that slot as two
        //   regions, and two regions cannot be one captured graph, which is the
        //   entire point of collapsing.
        //
        // The cost is real and is the reason this is opt-in. A 4x2 group on the
        // 32-stream bucket carries twice the channel and weight columns it needs and
        // runs the wider aux and physics over them, and a rank-1 group pulled onto a
        // 2-wide canvas leaves the D=1 specializations it would otherwise have used.
        // What it buys is a constant capturable set: since the canvas is pinned, a
        // slot's canvas is a function of one number -- its widest width -- so three
        // graphs cover every mixed slot the build can serve.
        std::array<int, kMaxPoints> groupCanvas{};
        // Whether the pinned canvas can actually hold this slot. Not an error when
        // it cannot: the slot simply keeps the natural keying and runs as several
        // regions, which stream mode serves perfectly well. Graph mode then refuses
        // it through the expectation check further down -- the module will have
        // selected a canvas graph and named it in expect_*, and a slot that did not
        // land on one region at that point is declined so the caller retries rZF.
        bool canvasFits = binding.group_count != 0;
        {
            // Which canvas. When the caller NAMED one it is that one, and not the
            // narrowest that would do -- the caller holds a graph per canvas, and
            // the graph it picked is the answer. That is also what lets a slot ride
            // a canvas WIDER than it needs: a slot of rank-1 groups alone would
            // derive the 1-wide canvas, but a deployment holding only the 2-wide
            // and 4-wide canvas graphs can name the 2-wide one and get its UEs laid
            // out one live lane and one pad each, which is the same zero-pad
            // contract a rank-3 UE rides on a 4-wide block. Stream mode names
            // nothing and so derives the narrowest canvas that holds the slot,
            // which is the cheapest.
            int width = 0;
            int widest = 0;
            for(uint32_t groupIndex = 0; groupIndex < binding.group_count; ++groupIndex)
            {
                width = std::max(width, points_[groupPoint[groupIndex]].point.rank);
                widest = std::max(widest, groupNUe[groupIndex]);
            }
            const int derived = canvasFor(width, widest);
            const int canvas = expectCollapsed_ ? expectPoint_ : derived;
            canvasFits = canvasFits && canvas >= 0;
            // Every group of the slot gets the SAME canvas, which is what makes the
            // slot one region. Two ways a group can fail to ride it, and both are
            // the same 32-slot ceiling seen from different sides: more UEs than the
            // canvas has blocks -- the K=32 corner, where a 12-UE rank-2 group
            // beside a rank-3 group would want 12 4-wide blocks -- or wider blocks
            // than the canvas presents, which only a named canvas can hit, since a
            // derived one is the widest width in the slot by construction.
            if(canvasFits)
            {
                const int blocks = points_[canvas].point.physNUe;
                const int canvasWidth = points_[canvas].point.rank;
                for(uint32_t groupIndex = 0; groupIndex < binding.group_count;
                    ++groupIndex)
                {
                    groupCanvas[groupIndex] = canvas;
                    canvasFits = canvasFits && groupNUe[groupIndex] <= blocks
                                 && points_[groupPoint[groupIndex]].point.rank <= canvasWidth;
                }
            }
            if(!canvasFits)
            {
                // A caller that asked for the canvas form has committed to it, so
                // tell it plainly that this slot does not fit rather than letting
                // it fall out of the expectation check as a point mismatch. This
                // is the K=32 corner: a group above 8 UEs beside a rank-3 or rank-4
                // group wants more than the 32 layout slots the bucket has.
                //
                // An EMPTY binding is exempt, and has to be: it is the capture
                // path, where the caller asks for a form so that a graph can be
                // taken of it and there are no groups to fit. enqueue() lays that
                // window out from expectCollapsed_ directly.
                if(expectCollapsed_ && binding.group_count != 0)
                {
                    int widest = 0;
                    for(uint32_t groupIndex = 0; groupIndex < binding.group_count;
                        ++groupIndex)
                        widest = std::max(widest, groupNUe[groupIndex]);
                    setError("the named ML-BFW canvas of %d UEs x %d-wide blocks does "
                             "not hold this slot: its widest group is %d UEs in %d-wide "
                             "blocks, which wants %d layout slots",
                             points_[expectPoint_].point.physNUe,
                             points_[expectPoint_].point.rank, widest, width,
                             widest * width);
                    return ModelStatus::kUnsupported;
                }
                for(uint32_t groupIndex = 0; groupIndex < binding.group_count;
                    ++groupIndex)
                    groupCanvas[groupIndex] = groupPoint[groupIndex];
            }
        }
        nRuns_ = 0;
        for(uint32_t groupIndex = 0; groupIndex < binding.group_count; ++groupIndex)
        {
            const int index = groupPoint[groupIndex];
            const int streams = groupStreams[groupIndex];
            // Collapse when the caller ASKED for the canvas form, and otherwise
            // only when stream mode's own floor says the slot is worth folding.
            //
            // The caller's request wins outright rather than being another vote,
            // because in graph mode it is not a preference: the caller has already
            // picked a graphExec whose node set is the canvas chain, so a slot that
            // declined to fold would replay the wrong kernels. Refusing beats
            // second-guessing, which is what canvasFits then does below.
            const bool collapse =
                canvasFits
                && (expectCollapsed_
                    || (collapseFloor_ > 0
                        && countRegions(binding.group_count, groupCanvas[groupIndex],
                                        groupCanvas, groupPoint, groupStreams)
                               >= collapseFloor_));
            const int canvas = collapse ? groupCanvas[groupIndex] : index;
            int layout = -1;
            for(int candidate = 0; candidate < nLayouts_; ++candidate)
            {
                if(layouts_[candidate].point != canvas) continue;
                // Without collapsing, the stream count is part of the key. With it
                // the key is the canvas alone -- but only for the families that
                // collapsed, so a region already opened by an uncollapsed group of
                // the same point must not absorb a collapsed one.
                if(!collapse && layouts_[candidate].streams != streams) continue;
                if(collapse != layouts_[candidate].collapsed) continue;
                layout = candidate;
                break;
            }
            if(layout < 0)
            {
                layout = nLayouts_++;
                layouts_[layout] = Region{};
                layouts_[layout].point = canvas;
                layouts_[layout].collapsed = collapse;
            }
            Region& region = layouts_[layout];
            layoutOf[groupIndex] = layout;
            const int count = static_cast<int>(binding.groups[groupIndex].n_prb_groups);
            region.count += count;
            region.streams = std::max(region.streams, streams);
            const int nAct = groupNUe[groupIndex] * kTokensPerUe;
            if(region.nRuns != 0 && region.nAct != nAct) region.mixedUe = true;
            region.nAct = std::max(region.nAct, nAct);
            region.mixedOffsets = region.mixedOffsets || collapse || groupMixed[groupIndex];
            ++region.nRuns; // provisional: one per group, merged below
        }

        // Cut each region into runs, in the order the second pass will fill it.
        //
        // Built here rather than inside the loop above because a topology's groups
        // are not required to arrive together: two regions filled alternately would
        // interleave their runs, and a region's runs have to be contiguous for
        // `firstRun` to mean anything. Walking the regions in order and the groups
        // in arrival order within each gives both properties by construction.
        nRuns_ = 0;
        for(int index = 0; index < nLayouts_; ++index)
        {
            Region& region = layouts_[index];
            region.firstRun = nRuns_;
            region.nRuns = 0;
            for(uint32_t groupIndex = 0; groupIndex < binding.group_count; ++groupIndex)
            {
                if(layoutOf[groupIndex] != index) continue;
                const int count = static_cast<int>(binding.groups[groupIndex].n_prb_groups);
                const int streams = groupStreams[groupIndex];
                // A COLLAPSED region is one run whatever its samples carry, because
                // both launches a run exists to split -- the rZF regularizer and
                // the pack width -- then read the count per sample out of the
                // descriptor array. That is what makes a collapsed region
                // capturable: the node set follows the point and the capacity
                // rather than the binding.
                if(region.collapsed && region.nRuns != 0)
                {
                    runs_[nRuns_ - 1].count += count;
                    runs_[nRuns_ - 1].streams = std::max(runs_[nRuns_ - 1].streams, streams);
                    continue;
                }
                // Adjacent groups of one stream count are one run, which is what
                // keeps a region of a single topology to a single rZF and a single
                // pack launch -- the launches it had before runs existed.
                if(region.nRuns != 0 && runs_[nRuns_ - 1].streams == streams)
                {
                    runs_[nRuns_ - 1].count += count;
                    continue;
                }
                if(nRuns_ >= static_cast<int>(runs_.size()))
                {
                    setError("ML-BFW binding needs more than %zu runs", runs_.size());
                    return ModelStatus::kUnsupported;
                }
                runs_[nRuns_] = Run{};
                runs_[nRuns_].count = count;
                runs_[nRuns_].streams = streams;
                runs_[nRuns_].pack = region.collapsed
                                         ? packAnyFor(points_[region.point].point.bucket)
                                         : groupPack[groupIndex];
                if(runs_[nRuns_].pack == nullptr)
                {
                    setError("no ML-BFW universal pack for the %d-stream bucket",
                             points_[region.point].point.bucket);
                    return ModelStatus::kUnsupported;
                }
                ++nRuns_;
                ++region.nRuns;
            }
        }

        // Lay the used regions out end to end and give each its buffer offsets.
        // The offsets are cumulative in each buffer's OWN element type because a
        // mixed slot has regions of different bucket: 8x1 strides its channel by
        // 64*16 and 12x2 by 64*32, so a single sample-count offset would not
        // address either correctly. Every term is bounded by the widest point's,
        // and the counts sum to at most the capacity, so the running totals stay
        // inside the allocations.
        {
            int origin = 0;
            size_t nk = 0, kk = 0, st = 0, snr = 0;
            for(int index = 0; index < nLayouts_; ++index)
            {
                Region& region = layouts_[index];
                const OperatingPoint& point = points_[region.point].point;
                const int count = region.count;
                // Decided here rather than while the groups were being routed,
                // because it depends on the region's WIDEST member and that is
                // only known once every group has been placed.
                // Unconditionally on a COLLAPSED region, because the body variant
                // is part of the captured node set while the topologies a slot
                // carries are not: a capture taken over an empty binding has to
                // make the launches every later binding on that form makes, and a
                // collapsed region is free to hold one topology today and four
                // tomorrow. An uncollapsed region keeps the fused variant whenever
                // its samples fill the canvas, which is what leaves 8x2 and 16x2
                // running the bytes they ran before any of this existed.
                region.masked = region.collapsed || region.mixedUe
                                || region.nAct < point.nUe * kTokensPerUe;
                region.origin    = origin;
                region.nkOffset  = nk;
                region.kkOffset  = kk;
                region.stOffset  = st;
                region.snrOffset = snr;

                // The runs are laid out inside the region in the same order the
                // second pass fills it, so their origins are the region's origin
                // plus a running total of the runs ahead of them.
                int runOrigin = region.origin;
                for(int r = 0; r < region.nRuns; ++r)
                {
                    Run& run = runs_[region.firstRun + r];
                    run.origin = runOrigin;
                    runOrigin += run.count;
                }

                origin += count;
                nk += static_cast<size_t>(count) * BUCKET_N * point.bucket;
                kk += static_cast<size_t>(count) * point.bucket * point.bucket;
                st += static_cast<size_t>(count) * point.physNUe * BUCKET_DMAX
                      * BUCKET_DMAX * 2;
                snr += static_cast<size_t>(count) * point.physNUe;
            }
            if(static_cast<uint32_t>(origin) > batchCapacity_)
            {
                setError("ML-BFW binding needs %d samples, above the %u capacity",
                         origin, batchCapacity_);
                return ModelStatus::kUnsupported;
            }
        }

        // Hold the caller to what it said, now that the routing has decided.
        //
        // One region is the structural half of it: a graph baked for a slice of
        // the window at offset zero cannot be replayed over a slice that starts
        // somewhere else. The point is the numerical half: the grid shapes and
        // the kernel variants inside the graph are the point's.
        if(expectPoint_ >= 0 && nLayouts_ != 0
           && (nLayouts_ != 1 || layouts_[0].point != expectPoint_))
        {
            const OperatingPoint& want = points_[expectPoint_].point;
            if(nLayouts_ != 1)
            {
                setError("ML-BFW binding expects the single topology %d UEs x rank %d "
                         "but routes %d, which no captured graph can replay",
                         want.nUe, want.trueRank, nLayouts_);
            }
            else
            {
                const OperatingPoint& got = points_[layouts_[0].point].point;
                setError("ML-BFW binding expects %d UEs x rank %d but routes %d UEs x "
                         "rank %d", want.nUe, want.trueRank, got.nUe, got.trueRank);
            }
            return ModelStatus::kUnsupported;
        }

        // Second pass: write the entries into their point's region. `cursor`
        // tracks how far each region is filled, so groups sharing a topology
        // stack inside it in arrival order.
        std::array<int, kMaxPoints> cursor{};

        uint32_t nextEntry = 0;
        for(uint32_t groupIndex = 0; groupIndex < binding.group_count; ++groupIndex)
        {
            const mlBfwGroupInput& group = binding.groups[groupIndex];
            const Region& region = layouts_[layoutOf[groupIndex]];
            const OperatingPoint& point = points_[region.point].point;

            // Only the UEs the topology carries have an SNR to validate or copy.
            // The slots above are filled with ML_BFW_PADDING_SNR_DB by k_adapt,
            // so requiring a finite value for them would reject a caller for data
            // it is right not to supply.
            //
            // The GROUP's UE count, not the region's point's. They are equal on
            // every naturally keyed region -- the point is resolved from the
            // group's own UE count -- so this reads exactly as it did. They part
            // company only when the region was collapsed onto a wider canvas, and
            // then the group's is the right one and the point's would invent UEs.
            const uint32_t ueCount = static_cast<uint32_t>(groupNUe[groupIndex]);
            // The width of the block the point lays each UE out in, and the live
            // slots inside each of them. Equal for every rank 1, 2 and 4 uniform
            // topology, which is why those see no padding at all.
            std::array<uint8_t, CAP_NUE> ueRank{};
            // The GROUP's own widest rank across the whole canvas, then its per-UE
            // ranks over the UEs it carries. Seeding with a rank rather than with
            // the block width is what keeps a uniform group's canvas tail exactly
            // as it was: a uniform rank-3 topology has always presented 3 for
            // every slot, padding UEs included.
            //
            // The group's and not the region's point's, because the two part
            // company on a collapsed region and only the group's is right there.
            // A 16x1 group riding the 2-wide canvas would otherwise be seeded at
            // rank 2 and the column map below would walk 16 UEs x 2 lanes = 32
            // layers out of a group that supplied 16, reading the unpopulated
            // tail of entry.layers and dereferencing its null channel. On a
            // naturally keyed region the point is resolved from the group, so the
            // two are equal and this reads byte for byte as it did.
            ueRank.fill(static_cast<uint8_t>(groupRank[groupIndex]));
            if(group.ue_ranks != nullptr)
            {
                for(uint32_t ue = 0; ue < ueCount; ++ue) ueRank[ue] = group.ue_ranks[ue];
            }
            for(uint32_t ue = 0; ue < ueCount; ++ue)
            {
                if(!std::isfinite(group.ue_snr_db[ue]))
                {
                    setError("non-finite SNR for ML-BFW group %u UE %u", groupIndex, ue);
                    return ModelStatus::kInvalidArgument;
                }
            }
            for(uint32_t stream = 0; stream < group.streams; ++stream)
            {
                const mlBfwSrsLayerInput& layer = group.layers[stream];
                if(layer.channel == nullptr
                   || layer.element_size_bytes != ML_BFW_SRS_COMPLEX_FP16_BYTES
                   || layer.strides[0] <= 0 || layer.strides[1] <= 0 || layer.strides[2] <= 0
                   || layer.prb_group_stride == 0 || layer.n_valid_prg == 0
                   || layer.start_valid_prg < layer.channel_start_prb_group)
                {
                    setError("invalid SRS layer %u in ML-BFW group %u", stream, groupIndex);
                    return ModelStatus::kInvalidArgument;
                }
            }

            for(uint32_t localPrg = 0; localPrg < group.n_prb_groups; ++localPrg)
            {
                // Into this group's TOPOLOGY region, not the next free slot of
                // the window. Every entry carries its own output pointer, so the
                // sample a group lands on is free to be chosen by its shape.
                const int slot = region.origin + cursor[layoutOf[groupIndex]]++;
                AdaptEntry& entry = hEntries_[slot];
                ++nextEntry;
                entry.active = 1;
                entry.output = group.bfw_comp_coef;
                entry.streams = group.streams;
                entry.nUe = ueCount;
                // The body's canvas tokens this sample occupies. Written for every
                // entry, read only by a region that mixes UE counts.
                entry.nAct = static_cast<uint8_t>(ueCount * kTokensPerUe);
                // The byte mirror the universal rZF reads strided. Bounded by
                // CAP_K, which bind() has already held the stream count to.
                entry.kTrue = static_cast<uint8_t>(group.streams);
                entry.nPrbGroups = group.n_prb_groups;
                entry.localPrbGroup = localPrg;
                entry.normalizationSelector = binding.normalization_selector;
                entry.compressionBitwidth = binding.compression_bitwidth;
                entry.beta = binding.beta;
                entry.beamIdBase = group.beam_id_offset < 0
                    ? group.beam_id_offset
                    : static_cast<int32_t>(group.beam_id_offset) + group.start_prb / 2;
                for(uint32_t ue = 0; ue < ueCount; ++ue) entry.snrDb[ue] = group.ue_snr_db[ue];
                for(uint32_t stream = 0; stream < group.streams; ++stream)
                {
                    const mlBfwSrsLayerInput& source = group.layers[stream];
                    AdaptLayer& destination = entry.layers[stream];
                    destination.channel = static_cast<const __half2*>(source.channel);
                    destination.strides[0] = source.strides[0];
                    destination.strides[1] = source.strides[1];
                    destination.strides[2] = source.strides[2];
                    destination.startPrbGroupOffset = source.start_prb_group_offset;
                    destination.prbGroupStride = source.prb_group_stride;
                    destination.channelStartPrbGroup = source.channel_start_prb_group;
                    destination.startValidPrg = source.start_valid_prg;
                    destination.nValidPrg = source.n_valid_prg;
                    destination.ueLayerIndex = source.ue_layer_index;
                }
                // The column map, both directions. Built per entry rather than
                // per point because it is cheap and because it is the one place
                // the caller's layer numbering and the model's bucket layout
                // meet; deriving it in the kernels instead would put a division
                // by the layout rank on every thread.
                //
                // Live streams go to the FRONT of each UE's block and padding to
                // its back, which is the shape phys's padded-column argument
                // needs: a zero channel column gives a zero Q row and column,
                // and with an identity M diagonal the padded V column is exactly
                // zero. The back of the block is also where a wholly absent UE
                // already sits, so this reuses a padding the solve is already
                // exact under rather than introducing a new one.
                for(int column = 0; column < CAP_K; ++column)
                {
                    entry.srcOfColumn[column] = kDeadColumn;
                    // Identity outside the live range, so the pack's staging tail
                    // reads the bucket's own padded columns -- which are exactly
                    // zero -- exactly as it did before the map existed.
                    entry.columnOfLayer[column] = static_cast<uint8_t>(column);
                }
                int prefix = 0;
                entry.offsets[0] = 0;
                for(int ue = 0; ue < static_cast<int>(ueCount); ++ue)
                {
                    prefix += static_cast<int>(ueRank[ue]);
                    entry.offsets[ue + 1] = prefix;
                }
                for(int ue = static_cast<int>(ueCount); ue < CAP_NUE; ++ue)
                    entry.offsets[ue + 1] = prefix;
                //
                // `layer` walks the caller's DENSE numbering and `column` the
                // block-padded one, so the two run at different rates the moment
                // the ranks differ: 4 UEs at {2,2,1,1} put layers 0..5 on columns
                // 0,1, 2,3, 4, 6. Neither side is a prefix of the other, which is
                // why both directions are tabulated rather than computed.
                int layer = 0;
                for(int ue = 0; ue < static_cast<int>(ueCount); ++ue)
                {
                    for(int lane = 0; lane < static_cast<int>(ueRank[ue]); ++lane)
                    {
                        const int column = entry.offsets[ue] + lane;
                        entry.srcOfColumn[column] = static_cast<uint8_t>(layer);
                        entry.columnOfLayer[layer] = static_cast<uint8_t>(column);
                        ++layer;
                    }
                }
                for(int ue = 0; ue < CAP_NUE; ++ue) entry.ueRank[ue] = ueRank[ue];
            }
        }
        for(uint32_t entry = nextEntry; entry < batchCapacity_; ++entry)
        {
            hEntries_[entry].active = 0;
            hEntries_[entry].nAct = static_cast<uint8_t>(kTokensPerUe);
            hEntries_[entry].kTrue = 1;
            hEntries_[entry].offsets[0] = 0;
            for(int ue = 0; ue < CAP_NUE; ++ue)
                hEntries_[entry].offsets[ue + 1] = 1;
            for(int ue = 0; ue < CAP_NUE; ++ue)
                hEntries_[entry].ueRank[ue] = static_cast<uint8_t>(BUCKET_DMAX);
        }
        activeEntries = nextEntry;
        clearError();
        return ModelStatus::kSuccess;
    }

    ModelStatus enqueue(CUstream stream, uint32_t batchSize) noexcept override
    {
        if(!initialized_)
        {
            setError("enqueue() before initialize()");
            return ModelStatus::kInvalidArgument;
        }
        if(batchSize == 0 || batchSize > batchCapacity_)
        {
            setError("enqueue: batchSize out of range");
            return ModelStatus::kInvalidArgument;
        }
        if(isDefaultCudaStream(stream))
        {
            setError("enqueue requires an explicit non-default CUDA stream");
            return ModelStatus::kInvalidArgument;
        }

        const int B = static_cast<int>(batchSize);
        auto coreStream = reinterpret_cast<cudaStream_t>(stream);
        ml_bfw_1::clear_launch_error();
#if defined(ML_BFW_ENABLE_BENCH_CORE_ONLY)
        // Test-only latency isolation. The benchmark performs one normal eager
        // enqueue first, so descriptors and adapted H/SNR already contain the
        // exact inputs the core consumes. Production builds do not compile this
        // branch.
        const bool coreOnly = std::getenv("ML_BFW_BENCH_CORE_ONLY") != nullptr;
#else
        constexpr bool coreOnly = false;
#endif
        CUstreamCaptureStatus captureStatus = CU_STREAM_CAPTURE_STATUS_NONE;
        if(cuStreamIsCapturing(stream, &captureStatus) != CUDA_SUCCESS)
        {
            setError("failed to query ML-BFW stream capture status");
            return ModelStatus::kCudaError;
        }
        const bool capturing = captureStatus != CU_STREAM_CAPTURE_STATUS_NONE;

        // What this slot has to run, as a list of (point, region). An empty
        // binding still runs the default point over the whole window: that is
        // the warm-up and the graph-capture path, and it is what contract v4 did
        // for every slot, so it is also the shape a captured graph replays.
        std::array<Region, kMaxPoints> regions{};
        int nRegions = 0;
        nActiveRuns_ = 0;
        if(nLayouts_ == 0)
        {
            // The point the last bind() named, or the configured one. Naming it is
            // what lets a caller capture a graph for a topology it did not
            // configure: the capture is taken over an empty binding, so the empty
            // binding has to be able to stand for any declared point.
            const int index = expectPoint_ >= 0 ? expectPoint_ : defaultPoint_;
            const OperatingPoint& point = points_[index].point;
            Region& region = regions[nRegions++];
            region.point = index;
            region.streams = point.k;
            region.count = B;
            region.nAct = point.nUe * kTokensPerUe;
            // Which FORM of the point this empty binding stands for, and therefore
            // which node set a capture taken over it bakes. The caller says so in
            // the binding, and every populated slot that later names the same form
            // makes the same launches, which is the whole of the agreement between
            // a capture and its replays.
            region.collapsed = expectCollapsed_;
            region.masked = region.collapsed;
            region.mixedOffsets = region.collapsed || point.trueRank == 3;
            region.firstRun = nActiveRuns_;
            region.nRuns = 1;
            Run& run = activeRuns_[nActiveRuns_++];
            run = Run{};
            run.count = B;
            run.streams = point.k;
            run.pack = region.collapsed ? packAnyFor(point.bucket)
                                        : packFor(point.bucket, point.k);
            if(run.pack == nullptr)
            {
                setError("no ML-BFW pack instantiation for %d UEs x rank %d",
                         point.nUe, point.trueRank);
                return ModelStatus::kUnsupported;
            }
        }
        else
        {
            for(int index = 0; index < nLayouts_; ++index)
            {
                // A window shorter than the binding truncates the tail regions
                // rather than redistributing samples. It cannot happen through
                // the wrapper, which passes the activeEntries bind() returned,
                // but enqueue() is a public entry point.
                const int count = std::clamp(B - layouts_[index].origin, 0,
                                             layouts_[index].count);
                if(count == 0) continue;
                Region& region = regions[nRegions++];
                region = layouts_[index];
                region.count = count;
                // The region's runs, truncated the same way and re-indexed into
                // activeRuns_. A run wholly past the window is dropped rather
                // than kept empty, so no launch loop ever sees a zero count.
                region.firstRun = nActiveRuns_;
                region.nRuns = 0;
                for(int r = 0; r < layouts_[index].nRuns; ++r)
                {
                    const Run& source = runs_[layouts_[index].firstRun + r];
                    const int runCount = std::clamp(B - source.origin, 0, source.count);
                    if(runCount == 0) continue;
                    activeRuns_[nActiveRuns_] = source;
                    activeRuns_[nActiveRuns_].count = runCount;
                    ++nActiveRuns_;
                    ++region.nRuns;
                }
            }
        }

        // What CUDA-graph capture can carry is ONE region starting at the window's
        // origin, and the constraint is structural rather than a missing feature:
        // a captured graph bakes the base pointer of every launch, and a region's
        // four buffer offsets depend on which topologies the binding brought. A
        // second region begins at an offset the graph would have baked from the
        // mix it was captured over, so replaying it against a different mix would
        // solve the wrong samples, silently.
        //
        // The POINT is no longer part of the condition, which is the whole of
        // multi-graph support. Every single-region slot has all-zero offsets
        // whatever its topology, so each declared point is capturable on its own
        // and a caller may hold one graphExec per point and pick by the slot. The
        // caller states which point it picked in the binding's expect fields, and
        // bind() has already refused a slot that did not resolve to it -- so by
        // here the graph being captured or replayed and the topology being run are
        // known to agree.
        if((nRegions != 1 || regions[0].origin != 0) && expectPoint_ >= 0)
        {
            setError("this slot routes %d topologies, which CUDA-graph execution cannot "
                     "carry: a captured graph bakes each launch's base pointer while a "
                     "routed region's offset depends on the binding. Run the slot in "
                     "stream mode, or bind one topology per slot",
                     nRegions);
            return ModelStatus::kInvalidArgument;
        }

        if(!coreOnly
           && cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(dEntries_), hEntries_,
                               static_cast<size_t>(B) * sizeof(AdaptEntry), stream) != CUDA_SUCCESS)
        {
            setError("failed to upload ML-BFW binding descriptors");
            return ModelStatus::kCudaError;
        }

        // Eager populated regions contain only compacted active entries. Captured
        // graphs retain full-capacity work even for partial slots: skip redundant
        // intermediate sanitization there, but output pack kernels must still
        // check each descriptor's active flag before writing caller output.
        const bool allEntriesActive = nLayouts_ != 0 || (capturing && expectPoint_ >= 0);

        for(int index = 0; index < nRegions; ++index)
        {
            regions[index].schedule = resolveSchedule(regions[index], nRegions);
        }

        // Input adaptation and sanitization, per region. The kernels are unchanged
        // and unaware of any of this: offsetting their four base pointers and
        // passing the region's count makes every index inside them region-local,
        // which is why a mixed slot needs no new device code. With one region at
        // origin 0 every offset is zero and these are the v4 launches exactly.
        if(!coreOnly)
        for(int index = 0; index < nRegions; ++index)
        {
            Region& region = regions[index];
            const OperatingPoint& point = points_[region.point].point;
            // Capture-time region ownership, never selected by live bindings.
            // Each scheduled subset prepares its disjoint descriptor/output range.
            region.fusedInput = usesInputFusion(region, nRegions);
            region.inputSanitize = !allEntriesActive;
            if (region.fusedInput)
            {
                continue;
            }
            const AdaptEntry* entries = dEntries_ + region.origin;
            float2* channel = dH_ + region.nkOffset;
            float* snr = dSnr_ + region.snrOffset;
            uint32_t* flags = entryFlags_ + region.origin;
            uint32_t count = static_cast<uint32_t>(region.count);
            uint32_t elements = count * BUCKET_N * point.bucket;
            uint32_t bucket = static_cast<uint32_t>(point.bucket);
            uint32_t physNUe = static_cast<uint32_t>(point.physNUe);
            void* arguments[] = {&entries, &channel, &snr,     &flags,
                                 &count,   &bucket,  &physNUe};
            if(cuLaunchKernel(adaptInputFunc_, (elements + 255) / 256, 1, 1, 256, 1, 1,
                              0, stream, arguments, nullptr) != CUDA_SUCCESS)
            {
                setError("failed to launch ML-BFW input adaptation");
                return ModelStatus::kCudaError;
            }
#if ML_BFW_INPUT_SNR_SCALE
            {
                void* scaleArguments[] = {&entries, &channel, &snr, &count, &bucket, &physNUe};
                if(cuLaunchKernel(scaleInputFunc_, count, 1, 1, 256, 1, 1,
                                  0, stream, scaleArguments, nullptr) != CUDA_SUCCESS)
                {
                    setError("failed to launch ML-BFW input SNR scaling");
                    return ModelStatus::kCudaError;
                }
            }
#endif
            // Padding entries get a unit-diagonal channel so every downstream solve
            // stays well conditioned; their weights are zeroed again once the solve
            // is done. On the caller's stream, before anything forks, so every
            // branch sees it.
            if(!allEntriesActive
               && glue::sanitizeInactive(channel, snr, flags, region.count, BUCKET_N,
                                         point.bucket, point.physNUe, kNominalSnr,
                                         coreStream) != CUDA_SUCCESS)
            {
                setError("failed to launch ML-BFW inactive-entry sanitization");
                return ModelStatus::kCudaError;
            }
        }

        for (int index = 0; index < nRegions; ++index)
        {
            regions[index].fusedPack = !coreOnly && usesPhysicsPack(regions[index], nRegions);
        }

        for(int index = 0; index < nRegions; ++index)
        {
            const ModelStatus status = runRegion(regions[index], coreStream,
                                                 capturing);
            if(status != ModelStatus::kSuccess) return status;
        }
        setWindow(coreStream, false, capturing);
        // Mask and pack, per region and for the same reason: both index by entry
        // and stride by the bucket, so a mixed slot has to hand each of them its
        // own region. The pack is additionally specialized on (bucket, K), which
        // is why the instantiation comes off the point rather than off the model.
        if(!coreOnly)
        for(int index = 0; index < nRegions; ++index)
        {
            const Region& region = regions[index];
            const PointState& state = points_[region.point];
            if (region.fusedPack)
            {
                continue; // same capture-time ownership as final Physics
            }
            float2* weights = dV_ + region.nkOffset;
            if(!allEntriesActive
               && glue::maskInactiveWeights(weights, entryFlags_ + region.origin,
                                           region.count, BUCKET_N, state.point.bucket,
                                           coreStream) != CUDA_SUCCESS)
            {
                setError("failed to launch ML-BFW inactive-weight masking");
                return ModelStatus::kCudaError;
            }

            // Once per RUN, because the pack is instantiated on the stream count
            // and a collapsed region's runs disagree about it. A region of one
            // topology has one run spanning it, so this is the single launch it
            // always was, over the same grid and the same base pointers.
            for(int r = 0; r < region.nRuns; ++r)
            {
                const Run& run = activeRuns_[region.firstRun + r];
                const AdaptEntry* entries = dEntries_ + run.origin;
                float2* runWeights = weights
                                     + static_cast<size_t>(run.origin - region.origin)
                                           * BUCKET_N * state.point.bucket;
                uint32_t count = static_cast<uint32_t>(run.count);
                void* arguments[] = {&entries, &runWeights, &count};
                if(cuLaunchKernel(run.pack, count, 1, 1, kFinalThreads, 1, 1,
                                  0, stream, arguments, nullptr) != CUDA_SUCCESS)
                {
                    setError("failed to launch ML-BFW output adaptation");
                    return ModelStatus::kCudaError;
                }
            }
        }

        const CUresult launchError = ml_bfw_1::consume_launch_error();
        if(launchError != CUDA_SUCCESS)
        {
            setError("ML-BFW kernel chain failed with CUDA error %d",
                     static_cast<int>(launchError));
            return ModelStatus::kCudaError;
        }
        clearError();
        return ModelStatus::kSuccess;
    }

    const char* getLastError() const noexcept override { return err_.data(); }

    ~MlBfwModel() noexcept override
    {
        for(auto& key : bodies_)
        {
            for(body::Handle* instance : key) body::destroy(instance);
        }
        for(Subset& subset : subsets_)
        {
            if(subset.join) cuEventDestroy(subset.join);
            if (subset.halfReady)
            {
                cuEventDestroy(subset.halfReady);
            }
            if(subset.sideDone) cuEventDestroy(subset.sideDone);
            if(subset.fork) cuEventDestroy(subset.fork);
            if(subset.side) cuStreamDestroy(subset.side);
            if(subset.main) cuStreamDestroy(subset.main);
        }
        if(evStagger_) cuEventDestroy(evStagger_);
        if(evChannelHalf_) cuEventDestroy(evChannelHalf_);
        if(hEntries_) cuMemFreeHost(hEntries_);
        if(setupStream_) cuStreamDestroy(setupStream_);
        for(CUdeviceptr allocation : allocs_) cuMemFree(allocation);
    }

private:
    /**
     * One sample range of the DEFAULT point's region, and the streams and events
     * it runs on.
     *
     * Subsets carry no body since contract v5. A body belongs to a (config
     * point, variant) pair and is handed its range through setPoint/setInputs at
     * launch, which is what lets one instance serve several topologies; a subset
     * is now purely the concurrency resource its range runs on.
     */
    struct Subset final {
        int capacity = 0;               // samples the range holds at full capacity
        CUstream main = nullptr;        // null for subset 0, which uses the caller's
        CUstream side = nullptr;        // frob / hembed / le0-invariant branch
        CUevent fork = nullptr;         // channel ready -> side branch may start
        CUevent sideDone = nullptr;     // H_n, H_en, H_emb and le0 partial all ready
        CUevent join = nullptr;         // subset complete -> back to the caller's stream
        CUevent halfReady = nullptr;    // per-subset H16 ownership on new schedules
    };

    static cudaStream_t toCuda(CUstream stream) noexcept
    {
        return reinterpret_cast<cudaStream_t>(stream);
    }

    /**
     * Bound the channel cache hint by the caller-owned context reservation.
     * Never resize the shared reservation: other PHY modules may use it too.
     * A zero reservation leaves persistence disabled. The caller must keep the
     * reservation stable while the captured graphs are in use.
     * @param[in] channelBytes Channel storage size in bytes.
     * @param[in] device Current context's device, used to query the window limit.
     */
    void configureL2Persistence([[maybe_unused]] const size_t channelBytes,
                                [[maybe_unused]] const int device) noexcept
    {
#if ML_BFW_L2_PERSIST
        size_t reservedBytes{};
        int maxWindow{};
        if(cuCtxGetLimit(&reservedBytes, CU_LIMIT_PERSISTING_L2_CACHE_SIZE) != CUDA_SUCCESS
           || cuDeviceGetAttribute(&maxWindow, CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE, device)
                  != CUDA_SUCCESS
           || maxWindow <= 0)
        {
            return;
        }
        windowBytes_ = cache_policy::windowBytes(channelBytes, reservedBytes,
                                                static_cast<size_t>(maxWindow));
#endif
    }

    /**
     * Toggle the channel-persisting window on `stream`.
     *
     * A window set during capture is inherited by exactly the kernel nodes launched
     * while it is active, so it is toggled on around the seven channel readers and
     * off around the body, which reads the normalized channel instead. Marking only
     * the readers avoids paying the per-node setup on the ~28 body-side nodes for no
     * residency gain. Only initialization-time capture changes stream attributes;
     * eager enqueues leave the caller's stream policy untouched. A no-op when
     * persistence is unavailable or compiled out.
     */
    void setWindow(cudaStream_t stream, bool on, bool capturing) const noexcept
    {
        if(!capturing || windowBytes_ == 0)
        {
            return;
        }
        CUstreamAttrValue value{};
        if(on)
        {
            value.accessPolicyWindow.base_ptr = dH_;
            value.accessPolicyWindow.num_bytes = windowBytes_;
            value.accessPolicyWindow.hitRatio = 1.0F;
            value.accessPolicyWindow.hitProp = CU_ACCESS_PROPERTY_PERSISTING;
            value.accessPolicyWindow.missProp = CU_ACCESS_PROPERTY_STREAMING;
        }
        else
        {
            value.accessPolicyWindow.hitProp = CU_ACCESS_PROPERTY_NORMAL;
            value.accessPolicyWindow.missProp = CU_ACCESS_PROPERTY_NORMAL;
        }
        (void)cuStreamSetAttribute(reinterpret_cast<CUstream>(stream),
                                   CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &value);
    }

    /**
     * WMMSE aux over whichever channel view is live.
     *
     * The two overloads compute the same thing: aux narrows the channel to FP16
     * on-chip either way, so reading a copy that is already FP16 is bit-identical
     * and halves the bytes this DRAM-bound kernel fetches. `channelHalf` is null
     * when that copy is not produced, and then the FP32 channel is read directly.
     */
    void auxPad(const OperatingPoint& point,
                const __half2* channelHalf,
                const float2* channel,
                const __half2* weightsHalf,
                float2* s0,
                float2* t0,
                int count,
                cudaStream_t stream,
                body::Handle* handle,
                const int* offsets,
                int offsetStride,
                bool mixed) const noexcept
    {
        __half* const feats = body::auxFeats(handle);
        const int stride = body::auxFeatStride(handle);
        if(channelHalf != nullptr)
        {
            if(mixed)
                pg::aux_pad_mixed(point.bucket, channelHalf, weightsHalf, noise_, s0, t0,
                                  point.physNUe, BUCKET_DMAX, count, stream, feats, stride,
                                  offsets, offsetStride);
            else
                pg::aux_pad(point.bucket, channelHalf, weightsHalf, noise_, s0, t0,
                            point.physNUe, BUCKET_DMAX, count, stream, feats, stride);
        }
        else
        {
            if(mixed)
                pg::aux_pad_mixed(point.bucket, channel, weightsHalf, noise_, s0, t0,
                                  point.physNUe, BUCKET_DMAX, count, stream, feats, stride,
                                  offsets, offsetStride);
            else
                pg::aux_pad(point.bucket, channel, weightsHalf, noise_, s0, t0,
                            point.physNUe, BUCKET_DMAX, count, stream, feats, stride);
        }
    }

    /**
     * One topology's slice of the window, resolved for this slot.
     *
     * The offsets are what a mixed slot needs and a single-point slot does not:
     * regions of different bucket have different strides, so the place a region
     * starts in each buffer cannot be derived from its sample origin alone. With
     * one region at origin 0 they are all zero, which is why the single-point
     * path reduces to the v4 launches exactly.
     */
    struct Region final {
        int point = 0;       // index into points_
        int streams = 0;     // widest TRUE stream count here; <= the point's
        int origin = 0;      // first sample, in the entry/flag/energy arrays
        int count = 0;       // samples this slot gives the region
        size_t nkOffset = 0; // dH_ / dHn_ / dV_ / dVh_ / dH16_, in complex elements
        size_t kkOffset = 0; // dQ_, in complex elements
        size_t stOffset = 0; // dS0pad_ / dT0pad_, in floats
        size_t snrOffset = 0;// dSnr_, in floats
        // Whether this region's family reached the collapse floor. Part of the
        // key, so that an uncollapsed family's region never absorbs a collapsed
        // family's group even when the two name the same point.
        bool collapsed = false;
        bool fusedPack = false; // enqueue-local; coreOnly never packs
        bool fusedInput = false; // enqueue-local; coreOnly retains separate model producers
        bool inputSanitize = false;
        // The runs this region is made of; see Run. A region of one topology has
        // exactly one, spanning it, and then every launch below is the launch it
        // was before runs existed.
        int firstRun = 0;
        int nRuns = 0;
        // Widest active token count here, and whether the samples disagree about
        // it. A region that mixes UE counts has to run the masked body variant and
        // hand it the per-sample counts, because the variant is a property of the
        // instance while the count is a property of the sample.
        int nAct = 0;
        bool mixedUe = false;
        // Whether the body must run its MASKED variant for this region.
        //
        // A property of the REGION and not of its point, which is the whole
        // reason it is stored. Collapsing moves a group onto the canvas point --
        // the full-width one -- and that point fills its own canvas by definition,
        // so reading the variant off it would put twelve live UEs through the
        // FUSED sixteen-UE body and let it attend over four dead ones. Measured:
        // that mistake moved the weights by 0.6 relative L2.
        //
        // On an uncollapsed region the point IS the topology, so this reproduces
        // PointState::masked() exactly and every committed point keeps its body.
        bool masked = false;
        // Selects the offsets-specialized node set. Structural so an empty graph
        // capture and every replay of that form launch identical kernels.
        bool mixedOffsets = false;
        ml_bfw_phase0::ResolvedRegionSchedule schedule{}; // enqueue-local, shared by adaptation and execution
    };

    /**
     * One stretch of a region's samples that agrees on its STREAM COUNT.
     *
     * A region is uniform in everything the kernels are shaped by -- the bucket,
     * the per-UE block width, the buffer strides -- and a collapsed one is not
     * uniform in the two things that are not shapes but numbers: rZF's
     * regularizer, which scales with the true stream count, and the pack, which
     * is instantiated on it. Neither can be read per sample without changing a
     * kernel, and neither has to be: groups land in the region in arrival order,
     * so each occupies a contiguous stretch, and both launches can simply be made
     * once per stretch over its own slice.
     *
     * `origin` is WINDOW-absolute, not region-local, because both consumers index
     * the window: the pack loop runs outside any region and rZF is handed a
     * subset's slice.
     */
    struct Run final {
        int origin = 0;
        int count = 0;
        int streams = 0;
        CUfunction pack = nullptr;
    };

    /**
     * The BFP9 pack for a (bucket, stream count), or null when this build has no
     * such instantiation.
     *
     * Null is a refusal bind() reports rather than an internal error: the 32
     * bucket is only instantiated from 7 streams up, which every topology the
     * registry admits clears, but a non-uniform group is free to ask for less.
     */
    /**
     * How many regions the NATURAL keying would produce among the groups sharing
     * one canvas.
     *
     * Since the canvas is pinned per block width and keyed on the WIDEST width in
     * the slot, every group of a slot that fits its canvas shares it, so this is
     * now a count over the whole slot. It is still written against a canvas rather
     * than against the slot because the caller passes the group's canvas, which is
     * its own point when the slot did not fit -- and then each group counts only
     * the groups that would have shared its region anyway.
     *
     * What the count is FOR: a slot already producing one region gains nothing
     * from being collapsed and would pay the masked variant for it, so a
     * single-topology slot keeps its own point and its own fused graph. That is
     * what preserves 8x2 and 16x2 bit for bit.
     *
     * A harness comparing a collapsed region against a reference has to bind the
     * whole slot together, not one topology at a time, because whether a group
     * collapses is a property of what else the slot carries.
     */
    [[nodiscard]] static int countRegions(uint32_t groups, int canvas,
                                          const std::array<int, kMaxPoints>& canvasOf,
                                          const std::array<int, kMaxPoints>& point,
                                          const std::array<int, kMaxPoints>& streams) noexcept
    {
        int distinct = 0;
        for(uint32_t i = 0; i < groups; ++i)
        {
            if(canvasOf[i] != canvas) continue;
            bool seen = false;
            for(uint32_t j = 0; j < i && !seen; ++j)
                seen = canvasOf[j] == canvas && point[j] == point[i]
                       && streams[j] == streams[i];
            if(!seen) ++distinct;
        }
        return distinct;
    }

    [[nodiscard]] int inputFusionIndex(const OperatingPoint& point) const noexcept
    {
        if (point.bucket == 16 && point.physNUe == 8 && point.rank == 2)
        {
            return 0;
        }
        if (point.bucket == 16 && point.physNUe == 4 && point.rank == 4)
        {
            return 1;
        }
        if (point.bucket == 32 && point.physNUe == 16 && point.rank == 2)
        {
            return 2;
        }
        if (point.bucket == 32 && point.physNUe == 8 && point.rank == 4)
        {
            return 3;
        }
        return -1;
    }
    [[nodiscard]] ml_bfw_phase0::ResolvedRegionSchedule resolveSchedule(
        const Region& region, const int nRegions) const noexcept
    {
        ml_bfw_phase0::RegionScheduleInput input;
        input.capacity = static_cast<int>(batchCapacity_);
        input.count = region.count;
        input.origin = region.origin;
        input.regionCount = nRegions;
        input.defaultPoint = region.point == defaultPoint_;
        input.collapsed = region.collapsed;
        input.masked = region.masked;
        input.legacy.subsets = nSubsets_;
        for(int index = 0; index < nSubsets_; ++index)
        {
            input.legacy.count[index] = subsets_[index].capacity;
        }
        input.extra = phase0Plans_[region.point];
        return ml_bfw_phase0::resolveRegionSchedule(input);
    }

    [[nodiscard]] bool usesInputFusion(const Region& region, int nRegions) const noexcept
    {
        const bool baselineCapacity = batchCapacity_ == 136 || batchCapacity_ == 408 || batchCapacity_ == 812;
        if (!inputFusionMode_ || nRegions != 1 ||
            (!baselineCapacity && (!region.masked || !region.collapsed)) ||
            region.origin != 0 || region.count != static_cast<int>(batchCapacity_) ||
            (!baselineCapacity && batchCapacity_ != 137 && batchCapacity_ != 411 && batchCapacity_ != 822))
        {
            return false;
        }
        const OperatingPoint& point = points_[region.point].point;
        const int index = inputFusionIndex(point);
        if (index < 0 || inputFusionFuncs_[index] == nullptr)
        {
            return false;
        }
        const auto& schedule = region.schedule;
        const int shared = static_cast<int>(input_fusion_detail::scratchBytes(point.bucket));
        const int resident = std::max(1, (100 * 1024) / shared);
        int covered = 0;
        for(int j = 0; j < schedule.subsets; ++j)
        {
            const auto& range = schedule.ranges[static_cast<std::size_t>(j)];
            const int origin = range.origin;
            const int count = range.count;
            if (origin != covered || count <= 0)
            {
                return false;
            }
            // Exactly pg::gram's reference arithmetic predicate, independent of
            // execution count for the new P0 partitions. Scalar stays standalone.
            const int referenceBatch = range.arithmeticBatch > 0 ? range.arithmeticBatch : count;
            if (10LL * referenceBatch < 82LL * resident)
            {
                return false;
            }
            covered += count;
        }
        return covered == region.count;
    }

    [[nodiscard]] bool usesPhysicsPack(const Region& region, int nRegions) const noexcept
    {
        if (!physPackMode_ || nRegions != 1 || !region.masked || !region.collapsed ||
            !region.mixedOffsets || region.origin != 0 ||
            region.count != static_cast<int>(batchCapacity_) ||
            (batchCapacity_ != 137 && batchCapacity_ != 411 && batchCapacity_ != 822))
        {
            return false;
        }
        const OperatingPoint& point = points_[region.point].point;
        return (point.bucket == 16 && ((point.physNUe == 8 && point.rank == 2) ||
                                      (point.physNUe == 4 && point.rank == 4))) ||
               (point.bucket == 32 && ((point.physNUe == 16 && point.rank == 2) ||
                                      (point.physNUe == 8 && point.rank == 4)));
    }

    [[nodiscard]] CUfunction packFor(int bucket, int streams) const noexcept
    {
        if(streams < 1 || streams > CAP_K) return nullptr;
        if(bucket <= 16) return streams <= 16 ? pack16_[streams] : nullptr;
        if constexpr(CAP_K >= 32) return pack32_[streams];
        return nullptr;
    }

    /**
     * The UNIVERSAL pack for a bucket: one launch, per-sample width. See
     * adaptModelToBfp9AnyKernel for why the width moved inside the kernel.
     */
    [[nodiscard]] CUfunction packAnyFor(int bucket) const noexcept
    {
        if(bucket <= 16) return packAny16_;
        if constexpr(CAP_K >= 32) return packAny32_;
        return nullptr;
    }

    /** Run the resolved region ranges on pre-created streams and join their completion. */
    [[nodiscard]] ModelStatus runRegion(const Region& region,
                                        cudaStream_t coreStream,
                                        bool capturing) noexcept
    {
        const PointState& state = points_[region.point];
        // A region that mixes UE counts runs the MASKED variant of its config
        // point, even though the canvas point it was collapsed onto fills its own
        // canvas exactly. The variant is latched at create() and is the only one
        // whose kernels read the active token count at run time at all, so it is
        // the only one that can serve samples that disagree about it.
        const int poolSlot = region.masked ? bodyPoolSlot(state.bodyCfg, true, state.bodyPd)
                                          : state.poolSlot();
        if(bodies_[poolSlot][0] == nullptr)
        {
            setError("no %d-UE PD-%d %s body exists, which this slot's region needs",
                     kBodyPoints[state.bodyCfg], state.bodyPd,
                     region.masked ? "masked" : "fused");
            return ModelStatus::kUnsupported;
        }
        const auto& schedule = region.schedule;
        const bool split = schedule.partition != ml_bfw_phase0::RegionPartition::Unsplit;
        if(!split)
        {
            // Instance 0 is the one sized at full capacity, which is what a
            // region handed the whole window needs. Subset 0 lends its side
            // stream and events: they are concurrency resources, not a partition,
            // and the fork onto the side branch is what keeps the Frobenius pass
            // and the channel embedding off the critical path either way.
            return runSubset(state, region, subsets_[0], /*localOrigin=*/0, region.count,
                             bodies_[poolSlot][0], /*split=*/false, coreStream, capturing);
        }

        // Validate every active follower before enqueueing any subset work.
        // A collapsed default-point region uses the masked pool, independently
        // of the variant the default topology normally selects.
        for(int index = 1; index < schedule.subsets; ++index)
        {
            if(schedule.ranges[static_cast<std::size_t>(index)].count > 0
               && bodies_[poolSlot][index] == nullptr)
            {
                setError("no body exists for ML-BFW subset %d (pool %d)", index, poolSlot);
                return ModelStatus::kUnsupported;
            }
        }

        for(int index = 0; index < schedule.subsets; ++index)
        {
            const Subset& subset = subsets_[index];
            const auto& range = schedule.ranges[static_cast<std::size_t>(index)];
            const int origin = range.origin;
            const int count = range.count;
            if(count == 0)
            {
                continue;
            }
            if(bodies_[poolSlot][index] == nullptr)
            {
                setError("no follower %d exists for the %d-UE PD-%d %s body",
                         index, kBodyPoints[state.bodyCfg], state.bodyPd,
                         region.masked ? "masked" : "fused");
                return ModelStatus::kUnsupported;
            }
            const ModelStatus status =
                runSubset(state, region, subset, origin, count,
                          bodies_[poolSlot][index], /*split=*/true,
                          index == 0 ? coreStream : toCuda(subset.main),
                          capturing,
                          range.arithmeticBatch);
            if(status != ModelStatus::kSuccess)
            {
                return status;
            }
        }
        // Bring every follower back onto the caller's stream, so the caller's own
        // completion semantics cover the whole solve and the capture closes with no
        // dangling branch.
        for(int index = 1; index < schedule.subsets; ++index)
        {
            const Subset& subset = subsets_[index];
            if(schedule.ranges[static_cast<std::size_t>(index)].count == 0)
            {
                continue;
            }
            if(cuEventRecord(subset.join, subset.main) != CUDA_SUCCESS
               || cuStreamWaitEvent(reinterpret_cast<CUstream>(coreStream), subset.join, 0)
                      != CUDA_SUCCESS)
            {
                setError("failed to join ML-BFW subset %d", index);
                return ModelStatus::kCudaError;
            }
        }
        return ModelStatus::kSuccess;
    }

    /**
     * The whole solve for one sample range of one region, on its own stream.
     *
     * Every subset runs this same sequence over its own slice, so the partition
     * changes only which samples a kernel sees, never what it computes. The
     * region adds a second level of the same idea: it changes which topology a
     * kernel is asked for, never what the kernel is.
     *
     * `localOrigin` is the subset's first sample WITHIN the region, so the
     * arithmetic composes -- the region's buffer offsets carry the topologies
     * ahead of it, and the local origin carries the subsets ahead of this one
     * inside it.
     */
    [[nodiscard]] ModelStatus runSubset(const PointState& state,
                                        const Region& region,
                                        const Subset& subset,
                                        int localOrigin,
                                        int count,
                                        body::Handle* body,
                                        bool split,
                                        cudaStream_t main, bool capturing,
                                        int arithmeticBatch = 0) noexcept
    {
        const OperatingPoint& point = state.point;
        const bool pinnedArithmetic = arithmeticBatch > 0;
        const bool referenceSplit = split && !pinnedArithmetic;
        const bool staggerAfterRzf = pinnedArithmetic
            ? phase0Plans_[region.point].afterRzf : staggerAfterRzf_;
        const CUevent channelHalfReady = pinnedArithmetic ? subset.halfReady : evChannelHalf_;
        const size_t nkStride = static_cast<size_t>(BUCKET_N) * point.bucket;
        const size_t stStride = static_cast<size_t>(point.physNUe) * BUCKET_DMAX * BUCKET_DMAX * 2;
        const size_t nkOffset = region.nkOffset + static_cast<size_t>(localOrigin) * nkStride;
        const size_t stOffset = region.stOffset + static_cast<size_t>(localOrigin) * stStride;
        const size_t kkOffset = region.kkOffset
                                + static_cast<size_t>(localOrigin) * point.bucket * point.bucket;
        const size_t snrOffset = region.snrOffset
                                 + static_cast<size_t>(localOrigin) * point.physNUe;
        const int sampleOrigin = region.origin + localOrigin;
        const bool leader = localOrigin == 0;
        static_assert(sizeof(AdaptEntry) % sizeof(int) == 0,
                      "AdaptEntry stride must be expressible in int elements");
        const int entryOffsetStride = static_cast<int>(sizeof(AdaptEntry) / sizeof(int));
        const int* const offsets = region.mixedOffsets
            ? &dEntries_[sampleOrigin].offsets[0]
            : dOffsets_ + static_cast<size_t>(region.point) * kOffsetRowMax;
        const int offsetStride = region.mixedOffsets ? entryOffsetStride : 0;

        float2* const channel = dH_ + nkOffset;
        __half2* const channelHalf = dH16_ != nullptr ? dH16_ + nkOffset : nullptr;
        float2* const channelNorm = dHn_ + nkOffset;
        float2* const weights = dV_ + nkOffset;
        __half2* const weightsHalf = dVh_ + nkOffset;
        float2* const gram = dQ_ + kkOffset;
        float* const energy = dHen_ + sampleOrigin;
        auto* const s0 = reinterpret_cast<float2*>(dS0pad_ + stOffset);
        auto* const t0 = reinterpret_cast<float2*>(dT0pad_ + stOffset);
        float* const reconRe = dVri_ + nkOffset;
        // The imaginary half lives after the whole capacity of real halves, and
        // the capacity is in the WIDEST bucket's stride -- the real half is
        // indexed by nkOffset, which a mixed slot advances at each region's own
        // stride, so the split has to clear the largest total those can reach.
        float* const reconIm = dVri_
                               + static_cast<size_t>(batchCapacity_) * BUCKET_N * CAP_K
                               + nkOffset;
        const cudaStream_t side = toCuda(subset.side);

        // The body carries its topology and batch as launch state, unlike the
        // physics launchers which take them as arguments. This is also where a
        // shared body is told which of its topologies it is running: one masked
        // 16-UE instance serves 1x1 through 15x2, and nothing distinguishes those
        // launches but these two calls.
        // A mixed region hands the body its samples' own counts, strided out of
        // the descriptor array it already stages, and the WIDEST of them as the
        // scalar -- the scalar still bounds the canvas the masked kernels walk.
        // Always on a COLLAPSED region: the pointer is a launch ARGUMENT, so a
        // graph bakes its value, and a capture that passed null could not replay a
        // slot that needs the per-sample read. Every region here starts at the
        // window origin, so the baked pointer is the same one either way.
        const uint8_t* const nActPerSample = region.collapsed || region.mixedUe
                                                 ? &dEntries_[sampleOrigin].nAct
                                                 : nullptr;
        // The region's own count when it runs masked. Equal to state.nAct on every
        // uncollapsed region, and 0 -- "fills the canvas" -- when it does not.
        const int nAct = region.masked ? region.nAct : state.nAct;
        if(!body::setArithmeticPolicy(body, arithmeticBatch, /*referenceExposed=*/true))
        {
            setError("invalid ML-BFW subset arithmetic reference %d", arithmeticBatch);
            return ModelStatus::kInvalidArgument;
        }
        if(!body::setPoint(body, count, point.bucket, nAct, point.rank,
                           region.mixedOffsets, nActPerSample,
                           nActPerSample != nullptr ? static_cast<int>(sizeof(AdaptEntry)) : 0))
        {
            setError("the %d-UE %s body refused %d UEs x rank %d over %d samples",
                     kBodyPoints[state.bodyCfg], region.masked ? "masked" : "fused",
                     point.nUe, point.rank, count);
            return ModelStatus::kUnsupported;
        }
        const bool needsDeadMask = region.collapsed || region.mixedUe
                                   || region.streams < point.nUe * point.rank;
        // Split N4 regions keep the separate mask: fusion regressed measured P95.
        const bool fuseDeadMask = needsDeadMask && !(referenceSplit && kBodyPoints[state.bodyCfg] == 4);
        body::setInputs(body,
                        reinterpret_cast<const float*>(channelNorm),
                        dS0pad_ + stOffset,
                        dT0pad_ + stOffset,
                        dSnr_ + snrOffset,
                        offsets, offsetStride,
                        fuseDeadMask ? &dEntries_[sampleOrigin].ueRank[0] : nullptr,
                        fuseDeadMask ? static_cast<int>(sizeof(AdaptEntry)) : 0);
        // A split subset's decode tail is already hidden behind a sibling
        // subset's physics, so it must not pay to fold that tail in. A lone
        // region owns the window and does.
        body::setExposed(body, !split);
        if (capturing)
        {
            const auto fusion = body::fusionStatus(body);
            NVLOGC_FMT(NVLOG_TAG_BASE_CUPHY,
                       "ML-BFW fusion capture: point={}UEsx{}L, origin={}, samples={}, "
                       "body_signature={}, body_reason={}, embedding={}, input={}, physics_pack={}",
                       point.nUe, point.rank, sampleOrigin, count, fusion.bodySignature,
                       fusion.bodyReason, fusion.embedding, region.fusedInput, region.fusedPack);
        }

        // Followers lag the leader far enough to break lockstep, so the subsets'
        // kernels drift and interleave. How far is the one thing that differs
        // between the two split shapes; see staggerAfterRzf_.
        if(!leader && cuStreamWaitEvent(subset.main, evStagger_, 0) != CUDA_SUCCESS)
        {
            setError("failed to stagger a ML-BFW subset");
            return ModelStatus::kCudaError;
        }

        // The leader marks the lag point the followers wait on. Which kernel it sits
        // after is the stagger phase.
        auto markStagger = [&](bool here) {
            if(!leader || !split || !here) return true;
            return cuEventRecord(evStagger_, reinterpret_cast<CUstream>(main)) == CUDA_SUCCESS;
        };

        setWindow(main, true, capturing);
        // Channel Gram H^H H, once per inference: rZF's A-build and both Woodbury
        // Q-builds form it identically. Runs first and grid-filling, so its global-load
        // latency hides behind occupancy the solvers do not have.
        if(region.fusedInput)
        {
            const AdaptEntry* entries = dEntries_ + sampleOrigin;
            float2* h = channel;
            float* snr = dSnr_ + snrOffset;
            uint32_t* flags = entryFlags_ + sampleOrigin;
            float2* hn = channelNorm;
            float* hen = energy;
            __half2* h16 = channelHalf;
            float2* q = gram;
            uint32_t extent = static_cast<uint32_t>(count);
            auto inactiveInputPolicy{region.inputSanitize ? InactiveInputPolicy::Sanitize
                                                          : InactiveInputPolicy::Preserve};
            void* args[] = {&entries, &h, &snr, &flags, &hn, &hen, &h16, &q, &extent, &inactiveInputPolicy};
            const unsigned int shared = input_fusion_detail::scratchBytes(point.bucket);
            if(cuLaunchKernel(inputFusionFuncs_[inputFusionIndex(point)], extent, 1, 1,
                              256, 1, 1, shared, reinterpret_cast<CUstream>(main), args, nullptr) != CUDA_SUCCESS)
            {
                setError("failed to launch ML-BFW canvas input fusion");
                return ModelStatus::kCudaError;
            }
        }
        else
        {
            pg::gram(point.bucket, channel, gram, count, main, arithmeticBatch);
        }
        if(!markStagger(!staggerAfterRzf))
        {
            setError("failed to mark the ML-BFW stagger point");
            return ModelStatus::kCudaError;
        }

        // Fork the channel-only work onto the side branch. It reads the channel and
        // writes only the normalized channel, the energy, the embedding and the le0
        // partial, so it is data-independent of the rZF -> aux chain and overlaps it
        // instead of preceding it.
        if(cuEventRecord(subset.fork, reinterpret_cast<CUstream>(main)) != CUDA_SUCCESS
           || cuStreamWaitEvent(subset.side, subset.fork, 0) != CUDA_SUCCESS)
        {
            setError("failed to fork the ML-BFW concurrent branch");
            return ModelStatus::kCudaError;
        }
        setWindow(side, true, capturing);
        // The Frobenius pass streams the whole channel already, so emitting the FP16
        // copy costs one extra store out of registers it has loaded anyway, and no
        // extra read. channelHalf is null where the copy is not worth its bandwidth.
        if (!region.fusedInput)
        {
            pgm3::frob_norm(channel, channelNorm, energy, count, BUCKET_N, point.bucket, side,
                            channelHalf);
        }
        if(channelHalf != nullptr
           && cuEventRecord(channelHalfReady, subset.side) != CUDA_SUCCESS)
        {
            setError("failed to mark the ML-BFW FP16 channel");
            return ModelStatus::kCudaError;
        }
        setWindow(side, false, capturing);
        body::hembed(body, side);
        body::le0Inv(body, side);
        if(cuEventRecord(subset.sideDone, subset.side) != CUDA_SUCCESS)
        {
            setError("failed to mark the ML-BFW concurrent branch");
            return ModelStatus::kCudaError;
        }

        // rZF writes the initial weights as FP16. They are consumed only by WMMSE aux,
        // which stages weights into FP16 planes anyway, so this is bit-identical to the
        // FP32 path at half the DRAM bytes on a DRAM-bound read.
        // The point's K rather than the bucket, and rzf is the ONE layer where
        // that distinction is numerical rather than cosmetic: its regularizer is
        // lambda = f(K), so a topology padded up to a wider bucket must still
        // regularize for the streams it actually has. Most of the registry is
        // exactly that case -- 30 of the 32 points a rank-2 build serves have
        // k below their bucket -- so this is live, not defensive. aux and phys
        // take the bucket because for them K is the compile-time tile shape.
        // Both K and the bucket, because they are no longer the same question.
        // K is the regularizer's; the bucket is the buffers'. They agree on every
        // point whose UEs fill their stream block, and part company at 5 UEs of
        // rank 3 -- K=15 in 20 slots, so the buffers are on the 32 stride while a
        // K-derived bucket would read them at 16.
        //
        // K comes off the REGION rather than the point, because a non-uniform
        // group has fewer live streams than its point's slot count and must be
        // regularized for the streams it actually has. The two are equal on every
        // uniform topology, so this is the same call it always was there.
        // Once per RUN, because the regularizer is the one layer whose result
        // depends on the stream count numerically rather than structurally, and a
        // collapsed region's runs disagree about it. A region of one topology has
        // one run spanning it, and then this is the single call it always was.
        //
        // Each run is clipped to the subset's slice: a split window cuts the
        // region by sample and a run is a sample range, so the two intersect.
        for(int r = 0; r < region.nRuns; ++r)
        {
            const Run& run = activeRuns_[region.firstRun + r];
            const int from = std::max(run.origin - region.origin, localOrigin);
            const int to = std::min(run.origin - region.origin + run.count,
                                    localOrigin + count);
            if(to <= from) continue;
            const size_t ahead = static_cast<size_t>(from - localOrigin);
            const size_t runOffset = nkOffset + ahead * nkStride;
            const size_t runGram = kkOffset + ahead * point.bucket * point.bucket;
            // The per-sample count on a collapsed region, and the run's own scalar
            // otherwise. Both name the same number for a region of one topology,
            // so an uncollapsed slot makes exactly the call it always made.
            const uint8_t* const kPerSample =
                region.collapsed ? &dEntries_[region.origin + from].kTrue : nullptr;
            pg::rzf(run.streams, dH_ + runOffset, dVh_ + runOffset, to - from, main,
                    dQ_ + runGram, forceNarrow_, point.bucket, kPerSample,
                    kPerSample != nullptr ? static_cast<int>(sizeof(AdaptEntry)) : 0,
                    pinnedArithmetic ? run.count : 0);
        }
        if(!markStagger(staggerAfterRzf))
        {
            setError("failed to mark the ML-BFW stagger point");
            return ModelStatus::kCudaError;
        }
        // A layout narrower than the buffer's block leaves part of every UE's
        // block unwritten, and those positions have to be zero before aux writes
        // the corner. They were zeroed once at initialize, which was sufficient
        // while an instance only ever ran one layout: nothing else could reach
        // them. An instance that serves several -- which is what a mixed slot and
        // multi-point graph mode both are -- can, because a wider layout's aux
        // fills the whole block at addresses a narrower layout later reads as its
        // padding. So the zeros are re-laid per subset on exactly the layouts that
        // leave a hole.
        //
        // Measured, not defensive: a rank-1 slot solved after a rank-2 slot on the
        // same instance differed from the same slot solved alone in over 90% of
        // its coefficient bytes.
        //
        // The bound is the WIDEST LAYOUT THIS BUILD CAN RUN, not the buffer's
        // block. aux_pad writes a corner as wide as the layout, so the positions
        // past the widest layout the registry admits are written by nobody and
        // their initialize-time zeros still stand. On a PD-2 build that makes the
        // widest layout 2, so both production points take no memset at all and
        // their captured node set is exactly what it was; on a PD-4 build rank 1
        // and rank 2 take one and rank 3 -- which rides the 4-wide layout -- does
        // not.
        //
        // aux_pad is told physNUe rather than nUe, so a sub-bucket UE count leaves
        // no hole of its own and needs nothing here.
        // The PD2 rank-2 body folds S/T directly into auxFeats and therefore
        // never reads the padded S0/T0 rows. In a DMAX4 library, clearing those
        // unused rows injected two memset graph nodes, delayed first aux by
        // ~2.6 us at K16, and evicted attention data from L2. Mixed offsets
        // disable the fold in setPoint(), so they still take the required clear.
        if(point.rank < layoutRank(CAP_D) && body::auxFeats(body) == nullptr)
        {
            pgm3::zero_pad(dS0pad_ + stOffset, dT0pad_ + stOffset, count, point.physNUe,
                           BUCKET_DMAX, main);
        }

        // aux writes each UE's block straight into the body's padded S0/T0 slots, whose
        // off-block zeros are in place either from initialize or from the clear just
        // above, and -- through auxFeats -- straight into the body's le0 feature
        // buffer, which retires the body's own per-stage feature-extraction node.
        if(channelHalf != nullptr
           && cuStreamWaitEvent(reinterpret_cast<CUstream>(main), channelHalfReady, 0)
                  != CUDA_SUCCESS)
        {
            setError("failed to gate the ML-BFW aux on the FP16 channel");
            return ModelStatus::kCudaError;
        }
        auxPad(point, channelHalf, channel, weightsHalf, s0, t0, count, main, body,
               offsets, offsetStride, region.mixedOffsets);

        for(uint32_t stage = 0; stage < stages_; ++stage)
        {
            if(stage == 0 && cuStreamWaitEvent(reinterpret_cast<CUstream>(main),
                                               subset.sideDone, 0) != CUDA_SUCCESS)
            {
                setError("failed to join the ML-BFW concurrent branch");
                return ModelStatus::kCudaError;
            }
            setWindow(main, false, capturing);
            body::run(body, main, static_cast<int>(stage));
            // The body DOES emit an S/T perturbation for the UE slots a sub-bucket
            // point does not carry -- it masks attention keys, not the output head,
            // and its biases alone make a zero-channel slot non-zero. Zeroing them
            // here is nonetheless unnecessary, and that was measured rather than
            // argued: filling the padded slots of this very buffer with 1e4 leaves
            // the solve bit-identical, while the same fill aimed one slot lower, at
            // a live UE, changes it. So the padded perturbation is structurally
            // discarded downstream -- V_un = H @ inner and H's padded columns are
            // zero, and the fp16 recon's shared scale is taken over the back-solve
            // result, whose padded rows are zero because the Gram's are. The
            // padded weight columns remain exactly zero on every sub-bucket
            // point, which is the property that matters.
            //
            // A PARTIALLY live UE block is the one case that argument does not
            // cover, and it is why this call exists. The discard above works
            // because T is block diagonal, so a padded UE's V column contracts
            // against its own block's channel columns and those are all zero. A
            // rank-3 UE on the 4-wide layout has three live channel columns in
            // its block, so the perturbation on the dead fourth does reach V --
            // and from there the Frobenius norm that scales every live stream,
            // and the next stage's R, which sums over all K columns.
            //
            // Only the perturbation needs clearing. aux already returns S and T
            // block diagonal with an exactly zero dead lane, because rZF's dead
            // column is exactly zero and every aux intermediate inherits that
            // structure; the body is the sole source of a non-zero there.
            //
            // ml_bfw_mixed_routing is the guard, and it has teeth: with this
            // call suppressed it reports "column 3 (UE 0 lane 3 of a 4-wide block
            // carrying rank 3)" and fails. Notably the coefficient BYTES stay
            // bit-identical either way -- the pack compacts the live columns and
            // never emits a dead one -- so the padded-column assertion is the
            // only thing that sees this, and the damage it stands for is stage
            // 2's R, which sums over all K columns of HV.
            //
            // The gate is the live stream count against the padded SLOT count,
            // which covers both ways a lane can die: a uniform rank-3 topology,
            // where every block has one, and a non-uniform group, where only the
            // narrower UEs do. It is false for every rank 1, 2 and 4 uniform
            // point, so those reach neither the branch nor the launch.
            // A mixed region always masks: its samples disagree about which
            // lanes are live, so the gate cannot be answered for the region as a
            // whole and the per-entry ranks are what answer it per sample.
            //
            // And a COLLAPSED region masks unconditionally, for the same reason it
            // runs the masked body unconditionally: this is a LAUNCH, so whether
            // it happens is part of the captured node set, while the topologies a
            // slot carries are not. A capture taken over an empty binding sees
            // region.streams at the canvas's full width and nothing mixed, so it
            // would record no mask node -- and then a replay over a slot that does
            // have dead lanes would leave the body's perturbation on them. That is
            // not hypothetical: a 16x1 group folded onto the 2-wide canvas has a
            // dead lane in every block, and with the node missing its coefficients
            // differed from the same slot streamed, while the 12x2 group beside it
            // -- rank 2 in 2-wide blocks, no dead lane -- matched. A no-op mask on
            // a canvas whose samples happen to be full is one launch on the
            // coverage path; the fused points do not reach this at all.
            if(needsDeadMask
               && !body::maskDeadLanes(body, &dEntries_[sampleOrigin].ueRank[0],
                                       static_cast<int>(sizeof(AdaptEntry)), main))
            {
                setError("the %d-UE body refused to mask %d streams inside %d-wide blocks",
                         kBodyPoints[state.bodyCfg], region.streams, point.rank);
                return ModelStatus::kUnsupported;
            }
            setWindow(main, true, capturing);
            // The decode is folded into the Woodbury prologue, so the block-diagonal
            // S^-1 / T and mu_e never round-trip through global memory.
            //
            // Keep tensor-core TF32 reconstruction only on the rank-2 champion
            // path. Rank 1 and the wider blocks are MI-sensitive at high SNR,
            // where scalar FP32 reconstruction is required to stay below 1%.
            //
            // Intermediate stages hand the next aux its weights as FP16; the last
            // stage writes FP32, which is what the output adaptation reads.
            const bool tensorRecon = point.rank == 2;
            const auto reconstructionPolicy{
                device_policy::singleCellWindow(
                    devicePolicy_, batchCapacity_, sampleOrigin, region.count, count)
                    ? pg::ReconstructionPolicy::QualifiedSingleCell
                    : pg::ReconstructionPolicy::General};
            if (region.fusedPack && stage + 1 == stages_)
            {
                pg::phys_fused_mixed_pack(point.bucket, channel, gram, body::raw(body), s0, t0,
                                          body::mu(body), energy, BUCKET_DMAX, weights, nullptr,
                                          count, main, offsets, offsetStride, point.physNUe,
                                          dEntries_ + sampleOrigin);
            }
            else if (region.mixedOffsets)
            {
                pg::phys_fused_mixed(point.bucket, channel, gram, body::raw(body), s0, t0,
                                     body::mu(body), energy, BUCKET_DMAX, weights,
                                     stage + 1 < stages_ ? weightsHalf : nullptr, count,
                                     main, offsets, offsetStride, point.physNUe,
                                     reconstructionPolicy);
            }
            else
                pg::phys_fused(devicePolicy_, point.bucket, channel, gram, body::raw(body), s0, t0,
                               body::mu(body), energy, BUCKET_DMAX, weights,
                               stage + 1 < stages_ ? weightsHalf : nullptr, count, main,
                               tensorRecon ? reconRe : nullptr,
                               tensorRecon ? reconIm : nullptr,
                               /*tf32=*/tensorRecon, /*co_scheduled=*/referenceSplit,
                               channelHalf, /*nUe=*/point.physNUe, arithmeticBatch,
                               reconstructionPolicy);
            if(stage + 1 < stages_)
            {
                auxPad(point, channelHalf, channel, weightsHalf, s0, t0, count, main, body,
                       offsets, offsetStride, region.mixedOffsets);
            }
        }
        setWindow(main, false, capturing);
        const CUresult launchError = ml_bfw_1::consume_launch_error();
        if(launchError != CUDA_SUCCESS)
        {
            setError("ML-BFW region kernel chain failed with CUDA error %d",
                     static_cast<int>(launchError));
            return ModelStatus::kCudaError;
        }
        return ModelStatus::kSuccess;
    }

    // Stand-in SNR for padding entries. Any finite value works — their weights are
    // masked to zero — so pick the middle of the trained range rather than an
    // extreme that could excite a denormal path in the FiLM conditioning.
    static constexpr float kNominalSnr = ML_BFW_PADDING_SNR_DB;

    template <typename... Arguments>
    void setError(const char* format, Arguments... arguments) const noexcept
    {
        std::snprintf(err_.data(), err_.size(), format, arguments...);
    }

    void clearError() const noexcept { err_[0] = '\0'; }

    mutable std::array<char, 512> err_{};

    bool     configured_    = false;
    bool     initialized_   = false;
    uint32_t batchCapacity_ = 0;

    // Every topology this build can serve, built in configure() and fixed after.
    // The registry is what replaced the single operating point of contract v4:
    // the point used to be fixed before the critical phase because the body's
    // config point and the graph capture both were, and the way out was not to
    // make the point dynamic but to resolve ALL of them up front and let bind()
    // choose among resolved things.
    std::array<PointState, kMaxPoints> points_{};
    int nPoints_ = 0;
    // The point configure()'s caller asked for. Still what getModelInfo reports,
    // so a v4 call site that screens groups against one topology is unaffected,
    // and still the only point the window split is planned for.
    int defaultPoint_ = -1;
    // Canvas points indexed by layout width then compiled bucket (16, 32), or
    // -1 where the build has none. Filled by configure() and never written again.
    static constexpr int kCanvasBucketCount = 2;
    std::array<std::array<int, kCanvasBucketCount>, BUCKET_DMAX + 1> canvasOf_{};
    // The regions this slot's binding actually needs, in the order they were
    // laid out over the window. Rewritten by bind(); read by enqueue().
    //
    // A slot cannot have more regions than groups, and bind() already caps the
    // group count at kMaxPoints, so the registry's size bounds this too.
    std::array<Region, kMaxPoints> layouts_{};
    int nLayouts_ = 0;
    // The runs of every region, contiguous per region; see Run.
    std::array<Run, kMaxPoints> runs_{};
    int nRuns_ = 0;
    // The runs of the slot being enqueued, clipped to its batch. A copy rather
    // than runs_ itself for the same reason enqueue() copies the regions: the
    // batch may be below the capacity bind() laid out, and the clip is per launch
    // rather than per binding.
    std::array<Run, kMaxPoints> activeRuns_{};
    int nActiveRuns_ = 0;
    // How many regions the natural keying has to produce before bind() collapses
    // them onto one region per (bucket, block width). 0 disables collapsing, and
    // is the default because collapsing changes what a group receives: it forces
    // the masked body variant onto every sample of the region. The floor exists
    // because one masked chain beats N fused chains only for N large enough, and
    // where that crossover sits is a measurement rather than a constant.
    int collapseFloor_ = 0;
    // The point the last bind() was told this slot runs on, or -1 for none. Read
    // by enqueue() to lay an empty window out, and by bind() itself to refuse a
    // slot that did not resolve to it. See mlBfwBinding::expect_n_ues.
    int expectPoint_ = -1;
    // And which form of it: the canvas that carries any topology as one region, or
    // the fused chain for the point's own topology.
    //
    // Universality is a property of the REGION, not of the instance. It was the
    // instance's once, and that forced a deployment to choose: either every slot
    // ran the universal kernels, and 8x2 lost its fused body, or none did and a
    // mixed slot could not be served at all. Since a region carries its own flag,
    // one instance now holds a fused graph for 8x2 beside a canvas graph that
    // absorbs everything else, and each slot is replayed on whichever it named.
    //
    // Held as instance state only because enqueue() reads it for an EMPTY binding,
    // where there is no region to ask. Every populated path reads Region::collapsed.
    bool expectCollapsed_ = false;

    // Bodies by (packing PD, config point, variant), instance 0 at full capacity and the
    // rest only for the default point's key when the window splits. See the pool
    // comment in initialize() for why the key is not the topology.
    std::array<std::array<body::Handle*, kMaxSubsets>, kBodyPoolSlots>
        bodies_{};
    [[nodiscard]] const OperatingPoint& defaultPoint() const noexcept
    {
        return points_[defaultPoint_].point;
    }

    /** Registry index of (nUe, rank), or -1 when this build does not serve it. */
    [[nodiscard]] int findPoint(int nUe, int trueRank) const noexcept
    {
        for(int index = 0; index < nPoints_; ++index)
        {
            // Matched on the TRUE rank, which is the rank the caller named. Two
            // points can share a layout rank -- rank 3 and rank 4 both tile by 4
            // -- so matching on the layout would route rank 3 to the rank-4
            // point and silently solve one stream per UE that does not exist.
            if(points_[index].point.nUe == nUe && points_[index].point.trueRank == trueRank)
            {
                return index;
            }
        }
        return -1;
    }

    [[nodiscard]] static constexpr int canvasBucketIndex(int bucket) noexcept
    {
        return bucket == 16 ? 0 : (bucket == 32 ? 1 : -1);
    }

    /** Narrowest registered canvas of this width that holds nUe blocks. */
    [[nodiscard]] int canvasFor(int width, int nUe) const noexcept
    {
        if (width < 1 || width > BUCKET_DMAX)
        {
            return -1;
        }
        for(int bucket = 0; bucket < kCanvasBucketCount; ++bucket)
        {
            const int index = canvasOf_[width][bucket];
            if (index >= 0 && points_[index].point.physNUe >= nUe)
            {
                return index;
            }
        }
        return -1;
    }

    [[nodiscard]] bool isCanvasPoint(int index) const noexcept
    {
        if (index < 0 || index >= nPoints_)
        {
            return false;
        }
        const OperatingPoint& point = points_[index].point;
        const int bucket = canvasBucketIndex(point.bucket);
        return point.rank >= 1 && point.rank <= BUCKET_DMAX && bucket >= 0
            && canvasOf_[point.rank][bucket] == index;
    }

    static constexpr uint32_t stages_ = kModelStages;
    static constexpr float noise_ = kModelNoisePower;

    WeightPack               wpack_; // embedded-blob parser (host-side; freed with the model)
    std::vector<CUdeviceptr> allocs_;

    std::array<Subset, kMaxSubsets> subsets_{};
    int      nSubsets_    = 1;
    int      resourceSubsets_ = 1;
    ml_bfw_phase0::Policy phase0Policy_{};
    std::array<ml_bfw_phase0::Plan, kMaxPoints> phase0Plans_{};
    bool     phase0SplitAllocated_ = false;
    CUevent  evStagger_   = nullptr; // the leader's lag point every follower waits on
    CUevent  evChannelHalf_ = nullptr; // FP16 channel written -> its readers may start
    bool     staggerAfterRzf_ = false; // lag the followers by a stage, not by a Gram
    bool     forceNarrow_ = false;    // co-scheduled rZF grids share the narrow block
    bool     halfChannel_ = false;    // the Frobenius pass also emits an FP16 channel
    size_t   windowBytes_ = 0;       // 0 when L2 persistence is off or unavailable

    CUstream setupStream_ = nullptr;
    CUfunction adaptInputFunc_ = nullptr;
    CUfunction scaleInputFunc_ = nullptr;
    CUfunction inputFusionFuncs_[4]{};
    bool inputFusionMode_ = false;
    bool physPackMode_ = false;
    device_policy::Policy devicePolicy_{}; //!< Hardware qualified for native one-cell Physics variants.
    CUfunction adaptOutputFunc_ = nullptr;
    // BFP9 pack handles by stream count, one table per bucket. Indexed rather
    // than held per point because the stream count belongs to the group: a
    // non-uniform group emits fewer layers than its point's slot count. Entries
    // outside the instantiated range stay null and bind() refuses on them.
    std::array<CUfunction, CAP_K + 1> pack16_{};
    std::array<CUfunction, CAP_K + 1> pack32_{};
    // The universal packs, one per bucket. Resolved always and used only when
    // collapsing is on: resolving a symbol costs nothing at run time and the
    // device code for the whole width range is emitted either way.
    CUfunction packAny16_ = nullptr;
    CUfunction packAny32_ = nullptr;

    AdaptEntry* hEntries_ = nullptr;
    AdaptEntry* dEntries_ = nullptr;

    float2*   dH_       = nullptr; // native channel window   [B][N][K] complex
    __half2*  dH16_     = nullptr; // FP16 copy of the channel (null when unused)
    float2*   dHn_      = nullptr; // Frobenius-normalized channel
    float2*   dV_       = nullptr; // native weight window    [B][N][K] complex
    __half2*  dVh_      = nullptr; // FP16 weights handed between stages (aux-only)
    // De-interleaved FP32 tile scratch for the tensor-core weight reconstruction:
    // real half in [0, B*N*K), imaginary half after it. Written and read back within
    // one phys_fused launch, not a cross-call cache.
    float*    dVri_     = nullptr;
    float2*   dQ_       = nullptr; // channel Gram            [B][K][K] complex
    float*    dHen_     = nullptr; // per-entry channel energy
    float*    dS0pad_   = nullptr; // padded WMMSE aux S      [B][nUe][dMax][dMax][2]
    float*    dT0pad_   = nullptr; // padded WMMSE aux T
    float*    dSnr_     = nullptr; // native per-UE SNR       [B][nUe]
    int*      dOffsets_ = nullptr; // per-UE stream offsets   [capacity][nUe + 1]
    uint32_t* entryFlags_ = nullptr; // per-entry flags       [B] (see ML_BFW_ENTRY_*)
};

IModel* createModel() noexcept { return new(std::nothrow) MlBfwModel{}; }
void    destroyModel(IModel* model) noexcept { delete model; }

} // namespace ml_bfw
