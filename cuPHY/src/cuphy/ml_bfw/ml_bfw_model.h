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

#ifndef ML_BFW_MODEL_H_INCLUDED_
#define ML_BFW_MODEL_H_INCLUDED_

#include <stdint.h>

#include <cuda.h>

/*
 * Contract v4 is the Aerial MLBF integration boundary. One shared library
 * contains one 64-antenna ML-BFW model and owns both cuPHY adaptation kernels as
 * well as the native FP32 model core.
 *
 * v4 splits what v3 still conflated. v3 named the stream bucket, the rank and
 * the UE count separately but tied them with MAX_UES * MAX_RANK == MAX_STREAMS,
 * so the three together described exactly ONE operating point and every point
 * was a separate build. That assert mixed two different things:
 *
 *   - the EXTENT the buffers and the adaptation kernels' shared memory are
 *     sized for, which is a compile-time property and needs no such identity;
 *   - the OPERATING POINT (K, UEs, rank) the kernels are asked to solve, which
 *     the physics and body kernels have always resolved at run time.
 *
 * v4 keeps the MAX_ macros as pure EXTENT/CAPACITY, moves the operating point
 * into mlBfwStaticConfig, and names the default point separately:
 *
 *   MAX_STREAMS  largest stream bucket the buffers are sized for, 16 or 32.
 *   MAX_RANK     largest per-UE rank served, 1, 2 or 4. Also the body's le0
 *                feature packing PD, which must be >= any runtime rank.
 *   MAX_UES      largest UE count served -- the per-UE buffer extent, <= 16.
 *   DEFAULT_UES  the point an unconfigured instance runs, with DEFAULT_RANK.
 *
 * Widening MAX_STREAMS and MAX_UES is FREE in the sense that matters -- it moves
 * only extents, and the points such a build serves come out bit-identical to the
 * narrow builds they replace. So the widest useful extents are the DEFAULT here
 * (32 streams, 16 UEs): one ordinary build reaches 8x2, 16x2 and 16x1 through
 * configure() alone, and 8x2 on it is bit-exact against the 16-stream build it
 * replaces. No -D is needed for any of the three, and there is no second CMake
 * tree.
 *
 * DEFAULT_UES is deliberately NOT derived from the extents, and that separation
 * is the whole point of v4 -- deriving it is how widening capacity silently
 * moves every caller that passes n_ues = 0. It is pinned to the 16-stream bucket
 * at the build's rank, so raising MAX_STREAMS to 32 leaves the default at 8x2
 * exactly where it has always been, and only a caller that asks for 16 UEs gets
 * them.
 *
 * Widening MAX_RANK is NOT free, and the difference is numerical rather than
 * merely a matter of speed. Raising PD switches off the three body fusions that
 * exist only because feature packing shrank the GEMM -- that part is just
 * slower -- but it also moves the answer: PD=4 evaluated at rank 2 disagrees
 * with PD=2 at rank 2 by a relative L2 near 1 on the weights, which is not a
 * per-stream phase (aligning each stream's phase and scale still leaves 0.89)
 * but a different beamformer. It is not a broken one -- on a Gaussian channel it
 * gives up about 0.7% of sum rate -- but the checkpoint was exported at PD=2 and
 * anything else is off-distribution, so it owes the RAN capacity gate an answer
 * before it ships. Reaching rank 4 and rank 2 from one library at full accuracy
 * means instantiating the body at both PDs and selecting at run time, which is a
 * separate change; this build is one PD.
 */
#define ML_BFW_MODEL_CONTRACT_VERSION 5u
#define ML_BFW_IMPLEMENTATION_ID 1u
#define ML_BFW_MODEL_GNB_ANT 64u
#ifndef ML_BFW_MODEL_MAX_STREAMS
#define ML_BFW_MODEL_MAX_STREAMS 32u
#endif
#ifndef ML_BFW_MODEL_MAX_RANK
#define ML_BFW_MODEL_MAX_RANK 2u
#endif
#ifndef ML_BFW_MODEL_MAX_UES
#define ML_BFW_MODEL_MAX_UES \
    (ML_BFW_MODEL_MAX_STREAMS / ML_BFW_MODEL_MAX_RANK)
#endif
/*
 * The operating point an instance runs when the caller leaves n_ues / rank at 0
 * -- a v2/v3 call site, or one that simply does not care. Pinned to the
 * 16-stream bucket at the build's rank (8x2, or 16x1 / 4x4 if MAX_RANK moves)
 * rather than derived from the extents, so that widening MAX_STREAMS adds reach
 * without relocating anybody. Override only to move the default itself.
 */
#ifndef ML_BFW_MODEL_DEFAULT_RANK
#define ML_BFW_MODEL_DEFAULT_RANK ML_BFW_MODEL_MAX_RANK
#endif
#ifndef ML_BFW_MODEL_DEFAULT_UES
#define ML_BFW_MODEL_DEFAULT_UES (16u / ML_BFW_MODEL_DEFAULT_RANK)
#endif
/*
 * Retained so v2 call sites keep compiling. It is a CAPACITY, matching the
 * mlBfwModelInfo field of the same name -- NOT the default rank above, which
 * shares the spelling and would be the natural misreading.
 */
#define ML_BFW_MODEL_LAYERS_PER_UE ML_BFW_MODEL_MAX_RANK
#if ML_BFW_MODEL_MAX_STREAMS != 16u && ML_BFW_MODEL_MAX_STREAMS != 32u
#error "ML-BFW supports only K=16 or K=32 stream buckets"
#endif
/*
 * Rank 3 is rejected here rather than at the first enqueue. pg::phys has no
 * config point for it -- 3 divides neither 16 nor 32, so its block-diagonal T
 * contraction would read past the K x K shared Q -- and pg::phys_fused throws
 * on that at run time. A compile error names the same defect before a build.
 */
#if ML_BFW_MODEL_MAX_RANK != 1u && ML_BFW_MODEL_MAX_RANK != 2u \
    && ML_BFW_MODEL_MAX_RANK != 4u
#error "ML-BFW serves per-UE rank 1, 2 or 4 (rank 3 divides neither bucket)"
#endif
#if ML_BFW_MODEL_MAX_UES > 16u
#error "ML-BFW supports at most 16 UEs (the body's 32-token canvas, 2/UE)"
#endif
/*
 * Capacity coherence, which is all that is left of the v3 identity. MAX_UES has
 * to reach the widest point the bucket can express at the build's rank, or the
 * extra streams MAX_STREAMS paid for are unusable: the point the kernels are
 * asked for is bucket/rank, so serving rank 1 on the 16 bucket needs room for
 * 16 UEs even though the build's default rank does not.
 */
#if (ML_BFW_MODEL_MAX_STREAMS / ML_BFW_MODEL_MAX_RANK) > ML_BFW_MODEL_MAX_UES
#error "ML-BFW requires MAX_UES >= MAX_STREAMS / MAX_RANK (widest point must fit)"
#endif
/* And the default point, which is independent of them, has to fit too. */
#if ML_BFW_MODEL_DEFAULT_RANK > ML_BFW_MODEL_MAX_RANK
#error "ML-BFW requires DEFAULT_RANK <= MAX_RANK (rank cannot exceed the body's PD)"
#endif
#if ML_BFW_MODEL_DEFAULT_UES > ML_BFW_MODEL_MAX_UES
#error "ML-BFW requires DEFAULT_UES <= MAX_UES"
#endif
#if (ML_BFW_MODEL_DEFAULT_UES * ML_BFW_MODEL_DEFAULT_RANK) > ML_BFW_MODEL_MAX_STREAMS
#error "ML-BFW requires DEFAULT_UES * DEFAULT_RANK <= MAX_STREAMS"
#endif
#define ML_BFW_MODEL_IO_DATA_TYPE 4u /* CUDA_C_32F / CUPHY_C_32F */
#define ML_BFW_SRS_COMPLEX_FP16_BYTES 4u
/* Practical model-input limits applied to every finite active per-UE SNR. */
#define ML_BFW_SNR_MIN_DB (-10.0F)
#define ML_BFW_SNR_MAX_DB (40.0F)
/* Model conditioning for padded UE positions and inactive batch entries. */
#define ML_BFW_PADDING_SNR_DB (15.0F)

#define ML_BFW_ENTRY_INACTIVE 0u
#define ML_BFW_ENTRY_ACTIVE 1u

/** Deployment-owned settings. Model architecture, stages, noise and weights are not configurable. */
typedef struct {
    uint32_t struct_size;          //!< Size of this ABI structure in bytes.
    uint32_t max_samples_capacity; //!< Maximum PRG entries allocated by the model.
    /**
     * UEs actually carried. n_ues * rank need NOT land on a stream bucket: a
     * topology below its bucket runs the bucket's config point with the slack UE
     * slots masked, so a 12-UE rank-1 cell runs the 16-stream point with four
     * slots idle and no rebuild. 0 means ML_BFW_MODEL_DEFAULT_UES, and stays
     * where it is when a later build widens the extents.
     *
     * The one requirement is that the topology FIT the point it pads up to:
     * configure() derives bucket = (n_ues * block <= 16 ? 16 : 32) and refuses a
     * K above it, which can only happen once the slot count passes 32. `block`
     * is the stream slots a UE occupies -- its rank rounded up to 1, 2 or 4 --
     * and so equals the rank for every rank but 3, which occupies four slots and
     * fills three. Note that supports() still screens each group for the
     * CONFIGURED topology exactly -- one model instance serves one operating
     * point, whether or not that point fills its bucket.
     *
     * The padded slots cost nothing NUMERICALLY: rZF regularizes for the true K
     * and zero-pads its columns, aux maps a zero channel to S = T = 0, the BFP9
     * pack stores the point's K rather than the bucket, and the padded weight
     * columns come out exactly zero because V_un = H @ inner, T is block
     * diagonal, and a padded column's own block has no live channel column to
     * contract against. Padded weight columns therefore remain exactly zero.
     *
     * A rank-3 UE is the one case whose padded slot shares a block with live
     * ones, so that contraction is not empty and the body's perturbation on the
     * dead slot has to be cleared explicitly. body::maskDeadLanes does it, and
     * only on the points that need it.
     *
     * They do cost LATENCY, and not a little. A point that fills its bucket
     * reaches the body's fully fused codegen; one that does not has to mask the
     * spare tokens, and the fused kernels have no masked variant, so the body
     * falls back to the unfused path -- separate layernorm, FFN, space-to-depth,
     * meanpool and mu-activate launches, and attention without the shared-memory
     * tensor-core kernel. Measured at batch 136: 16x1 runs 150 us and 8x1, on
     * that same 16-stream bucket, runs 267 us; 8x2 runs 115 us and 4x2 runs 219.
     * The mask is not optional -- it gates attention keys, so dropping it would
     * let the empty tokens change the LIVE UEs' output and diverge from the
     * key-padding-masked model that was trained. Sub-bucket therefore buys
     * generality, not speed, and a topology that can fill its bucket should.
     */
    uint32_t n_ues; //!< Configured UE count; zero selects the build default.
    /**
     * Uniform per-UE rank, 1, 2 or 4. 0 means the build's default rank,
     * ML_BFW_MODEL_DEFAULT_RANK.
     *
     * v3 refused to make this settable on the grounds that rank is compile-time
     * in the physics kernels. That was true of the KERNELS and false of the
     * LIBRARY: pg::phys and pg::aux resolve (K, nUe) to a compile-time
     * (bucket, D) at call time and dispatch to an instantiation of each, so
     * every rank this build declares support for is already linked in. What is
     * genuinely compile-time is the body's le0 feature packing PD, which is why
     * this must not exceed ML_BFW_MODEL_MAX_RANK -- a PD below the real rank
     * would drop live S/T columns.
     *
     * Streams are NOT passed separately; they follow as n_ues * rank, which
     * keeps the two from ever disagreeing.
     */
    uint32_t rank; //!< Configured uniform per-UE rank; zero selects the build default.
} mlBfwStaticConfig;

/**
 * Runtime self-description validated by the Aerial loader before the critical
 * phase. The max_* fields are the build's CAPACITY; the trailing three are the
 * point this instance was configured for and are 0 before configure().
 */
typedef struct {
    uint32_t abi_version;                   //!< Runtime ABI version.
    uint32_t implementation;                //!< Model implementation identifier.
    uint32_t max_streams;                /**< capacity: largest bucket, 16 or 32. */
    uint32_t n_gnb_ant;                     //!< Supported gNB antenna count.
    uint32_t layers_per_ue;              /**< capacity: == max_rank; the v2 spelling. */
    uint32_t batch_capacity;                //!< Allocated PRG-entry capacity.
    uint32_t wmmse_stages;                  //!< Model-owned WMMSE stage count.
    uint32_t io_data_type;                  //!< Native model I/O data type.
    uint32_t max_ues;                    /**< capacity: largest UE count served. */
    uint32_t streams;                    /**< v4: configured K == n_ues * rank. */
    uint32_t n_ues;                      /**< v4: configured UE count. */
    uint32_t rank;                       /**< v4: configured per-UE rank. */
} mlBfwModelInfo;

/**
 * One topology an instance will route, as reported by getTopologies().
 *
 * `streams` and `bucket` are derivable from the first two -- n_ues * rank, and
 * 16 or 32 by whether that passes 16 -- and are reported anyway because they are
 * what a caller screens against. `bucket` in particular is the only field that
 * tells a caller two topologies have different buffer strides, which is what
 * makes them expensive to mix.
 */
typedef struct {
    uint16_t n_ues;   //!< UE count.
    uint16_t rank;    //!< Uniform per-UE rank or mixed-group block width.
    uint16_t streams; //!< Active stream count.
    uint16_t bucket;  //!< Padded stream bucket.
} mlBfwTopology;

/** One FP16 SRS layer source. Strides are in complex elements. */
typedef struct {
    const void* channel;                 //!< Base address of the complex FP16 SRS channel.
    int32_t strides[3];                  //!< Channel strides in complex elements.
    uint32_t element_size_bytes;         //!< Size of one complex channel element.
    uint16_t start_prb_group_offset;     //!< BFW-to-SRS PRG offset.
    uint16_t prb_group_stride;           //!< SRS PRG stride.
    uint16_t channel_start_prb_group;    //!< First PRG represented by channel.
    uint16_t start_valid_prg;            //!< First valid PRG for this layer.
    uint16_t n_valid_prg;                //!< Number of valid PRGs for this layer.
    uint8_t ue_layer_index;              //!< Layer index local to the UE.
    uint8_t reserved[3];                 //!< Reserved ABI padding; initialize to zero.
} mlBfwSrsLayerInput;

/** One complete BFW group. The pointed-to arrays are consumed by bind(). */
typedef struct {
    const mlBfwSrsLayerInput* layers; //!< streams entries, in UE-major order.
    const float* ue_snr_db;           //!< n_ues finite FP32 values.
    uint8_t* bfw_comp_coef;           //!< Destination compressed BFW buffer.
    /**
     * Per-UE rank, n_ues entries, or null when every UE has the same rank.
     *
     * Non-null is what makes a group NON-UNIFORM, and it is served by laying
     * every UE out in a block as wide as the widest rank present, with the
     * surplus slots inside the narrower UEs' blocks zero-padded. That is the
     * same padding a rank-3 UE already rides -- aux and phys require a uniform
     * per-UE block width and cannot bend, so a common width is the only layout
     * there is.
     *
     * `layers` stays in UE-major order and stays DENSE: UE u's entries begin at
     * the sum of the ranks before it, not at u times the block width. The model
     * maps that to the block layout itself, and maps the solved weights back, so
     * the coefficient buffer holds exactly the `streams` layers the caller asked
     * for and in the order it asked for them.
     *
     * The cost is `streams` below the block-padded slot count, which the pack
     * width follows and the rZF regularizer follows: a group of 4 UEs at ranks
     * {2,2,1,1} carries 6 streams in 8 slots and is regularized for 6.
     */
    const uint8_t* ue_ranks; //!< Optional n_ues mixed-rank array.
    /**
     * Layers this group carries, i.e. n_ues * rank. Must be the streams of one
     * of the topologies getTopologies() reported; it no longer has to be the
     * configured point's, because since v5 bind() routes each group to the
     * topology it declares rather than screening every group against one.
     */
    uint32_t streams; //!< Active layers carried by this group.
    /**
     * Uniform per-UE rank, 1, 2 or 4.
     *
     * Required since v5, and the reason is that `streams` alone does not name a
     * topology: 16 streams is 16x1 or 8x2, and those run different config
     * points, different buffer strides and a different physics instantiation.
     * v4 could infer it because the one configured point supplied it; a router
     * cannot.
     *
     * 0 is accepted and means the configured point's rank, so a v4 call site
     * that leaves the field zeroed keeps its old meaning exactly. That is safe
     * only because such a caller also screened its groups against the
     * configured point, which is what made `streams` unambiguous for it.
     *
     * Ignored when ue_ranks is non-null, where the per-UE array is the truth and
     * n_ues below says how long it is.
     */
    uint16_t rank; //!< Uniform per-UE rank, or zero for the configured default.
    /**
     * UEs this group carries.
     *
     * Required when ue_ranks is non-null, because the array's length is not
     * recoverable from `streams` once the ranks may differ. 0 is accepted for a
     * uniform group and means streams / rank, which must divide exactly -- so a
     * caller that predates this field keeps its old meaning exactly.
     */
    uint16_t n_ues;           //!< UE count; may be inferred for a uniform group when zero.
    uint32_t n_prb_groups;    //!< PRG-entry count in this group.
    uint16_t start_prb;       //!< First PRB in this group.
    int16_t beam_id_offset;   //!< Beam-ID offset for packed output.
} mlBfwGroupInput;

/** Per-slot binding copied into fixed model-owned mapped descriptor storage. */
typedef struct {
    uint32_t struct_size;              //!< Size of this ABI structure in bytes.
    const mlBfwGroupInput* groups;     //!< Group descriptor array.
    uint32_t group_count;              //!< Number of entries in groups.
    uint8_t normalization_selector;    //!< BFW normalization policy selector.
    uint8_t compression_bitwidth;      //!< Output compression bit width.
    /**
     * The single topology this slot must run on, or 0/0 for no expectation.
     *
     * Two jobs, and they are the same job seen from either side of a graph.
     *
     * On an EMPTY binding it SELECTS: the window is laid out as this point,
     * rather than as the configured one. That is how a caller captures a graph
     * for a topology it did not configure -- a capture is taken over an empty
     * binding, and without this there would be nothing to capture but the
     * default.
     *
     * On a binding with groups it ASSERTS: the slot must resolve to exactly one
     * region, on this point, covering the window from its origin. bind() refuses
     * otherwise. The reason to assert rather than to report is that the caller
     * has already committed -- it picked a graphExec from its own reading of the
     * groups, and a captured graph carries the point's grid shapes and kernel
     * choices baked in. If the caller's reading and the library's routing ever
     * disagreed, replaying the wrong graph would solve the slot on the wrong
     * topology and report success. Asserting turns that into a refused slot,
     * which the caller can still serve with rZF.
     *
     * 0/0 is what stream mode sends, and it is the whole of contract v5's
     * behaviour: route every group to its own topology and run them all. A
     * caller that begins CUDA Graph capture must select a fixed graph form with
     * non-zero expectations first; capture with 0/0 is outside this contract
     * because routed region offsets are binding-dependent.
     *
     * `expect_rank` is the TRUE per-UE rank for a uniform slot and the per-UE
     * BLOCK WIDTH for a non-uniform one -- 1, 2 or 4 -- which is the same key
     * ue_ranks routes on.
     */
    uint8_t expect_n_ues; //!< Expected graph topology UE count, or zero in stream mode.
    uint8_t expect_rank;  //!< Expected graph topology rank/block width, or zero in stream mode.
    float beta;           //!< Output amplitude scaling applied before compression.
    /**
     * Non-zero asks for the CANVAS form of the expected point: lay every group of
     * the slot on it as ONE region, whatever topologies they carry, rather than
     * giving each its own.
     *
     * It exists because a point alone does not name a node set. A plain 16x2 slot
     * and a folded slot of 4x2 + 8x2 + 16x2 both resolve to 16 UEs at rank 2, but
     * the first runs the fused body and the per-width pack while the second runs
     * the masked body and the universal kernels that read the stream count per
     * sample. Those are different graphs. A caller holding one graphExec per form
     * therefore has to say WHICH form it captured, or a replay would run the wrong
     * node set over plausible-looking inputs and report success.
     *
     * So this is the same select/assert pair as expect_n_ues above. On an empty
     * binding it selects the form to lay out and therefore to capture; on a
     * populated one it asserts that the slot really folded, and bind() refuses
     * when it could not -- a group wider than the canvas, for instance, which is
     * the K=32 corner where a rank-3 group meets a group above 8 UEs.
     *
     * Zero is every caller written before this field existed, and it means what
     * those callers meant: each group on its own topology, and in graph mode a
     * slot of more than one topology refused. Stream mode leaves it zero and
     * keeps ML_BFW_COLLAPSE_FLOOR as its own policy, because there is no baked
     * node set there to agree with.
     *
     * Lands in the tail padding after `beta`, so `sizeof(mlBfwBinding)` and
     * every existing offset are unchanged and the struct_size equality check
     * still holds against a caller that predates it.
     */
    uint8_t expect_collapsed; //!< Non-zero selects/asserts collapsed-canvas graph form.
} mlBfwBinding;

#ifdef __cplusplus

#include <cuComplex.h>

namespace ml_bfw {

enum class ModelStatus : uint32_t {
    kSuccess = 0,
    kInvalidArgument = 1,
    kCudaError = 2,
    kRuntimeError = 3,
    kModelDataError = 4,
    kUnsupported = 5
};

class IModel {
public:
    IModel() = default;
    virtual ~IModel() = default;
    IModel(const IModel&) = delete;
    IModel& operator=(const IModel&) = delete;
    IModel(IModel&&) = delete;
    IModel& operator=(IModel&&) = delete;

    /** @param[in] config Creation-time model configuration. @return kSuccess or a configuration error. */
    [[nodiscard]] virtual ModelStatus configure(const mlBfwStaticConfig& config) noexcept = 0;
    /** @return kSuccess, or the initialization failure status. */
    [[nodiscard]] virtual ModelStatus initialize() noexcept = 0;
    /** @param[out] info Model metadata. @return kSuccess, or kInvalidArgument. */
    [[nodiscard]] virtual ModelStatus getModelInfo(mlBfwModelInfo& info) const noexcept = 0;
    /**
     * Every topology this instance will route, after configure().
     *
     * Call with `out` null to learn the count, then again with room for it.
     * Available before initialize(), because a loader has to decide which cells
     * it can offer this instance before it commits device memory to it.
     * @param[out] out Destination array, or null to query the count.
     * @param[in] capacity Number of entries available in out.
     * @param[out] count Required or written topology count.
     * @return kSuccess, kInvalidArgument, or kUnsupported.
     */
    [[nodiscard]] virtual ModelStatus getTopologies(mlBfwTopology* out,
                                                    uint32_t capacity,
                                                    uint32_t& count) const noexcept = 0;
    /**
     * Return the fixed model-owned input and output buffers.
     * @param[out] channel Channel input buffer.
     * @param[out] snr SNR input buffer.
     * @param[out] weights Weight output buffer.
     * @param[out] entryFlags Entry-activity buffer.
     * @return kSuccess, or the relevant initialization/argument error.
     */
    [[nodiscard]] virtual ModelStatus getBuffers(cuComplex** channel,
                                                 float** snr,
                                                 cuComplex** weights,
                                                 uint32_t** entryFlags) noexcept = 0;
    /**
     * Bind one invocation to model-owned buffers.
     * @param[in] binding Invocation descriptors and output destination.
     * @param[out] activeEntries Number of active PRG entries.
     * @return kSuccess, kInvalidArgument, or kUnsupported.
     */
    [[nodiscard]] virtual ModelStatus bind(const mlBfwBinding& binding,
                                           uint32_t& activeEntries) noexcept = 0;
    /**
     * Enqueue the configured pipeline.
     * @param[in] stream Caller-owned CUDA stream.
     * @param[in] batchSize Number of model entries to execute.
     * @return kSuccess, kCudaError, kRuntimeError, or kModelDataError.
     */
    [[nodiscard]] virtual ModelStatus enqueue(CUstream stream, uint32_t batchSize) noexcept = 0;
    /** @return Last model-owned error message, or an empty string when none exists. */
    [[nodiscard]] virtual const char* getLastError() const noexcept = 0;
};

/** @return A new model instance, or nullptr when allocation fails. */
[[nodiscard]] IModel* createModel() noexcept;
/** @param[in,out] model Model instance to destroy; nullptr is accepted. */
void destroyModel(IModel* model) noexcept;

} // namespace ml_bfw

#endif

#endif // ML_BFW_MODEL_H_INCLUDED_
