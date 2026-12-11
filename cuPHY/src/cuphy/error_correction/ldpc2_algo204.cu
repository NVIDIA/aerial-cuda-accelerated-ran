/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

//#define CUPHY_DEBUG 1

// ---------------------------------------------------------------------------
// TU-scoped micro-optimization toggles (must precede the ldpc2_c2v_x2.cuh /
// ldpc2_box_plus_x2.cuh includes; every other TU sees the verbatim baseline
// paths). A/B block -- see per-knob verdicts below.
//
// RAW_C2V=1 measured 0.4-0.5% FASTER, but it changes the APP-add rounding
// form, which breaks the per-iteration --llr_check tool; left at 0 pending a
// re-A/B. Note that E5M5 packed-argmin below already perturbs APP
// trajectories, so --llr_check is not usable in this TU regardless.
//
// A mutually exclusive alternative, running the box-plus tree on
// pre-normalized inputs, measured 0.1-1.1% FASTER on this band -- a higher
// ceiling than RAW_C2V, but noisier across p22..34. Its implementation was
// removed from ldpc2_box_plus_x2.cuh because no translation unit selected
// it; recover it from history (git log -S LDPC2_BP_X2_NORM_INPUT) if the
// re-A/B is ever run, since it belongs in that comparison.
#define LDPC2_BP_X2_RAW_C2V       0

// Compact-layout residual writeback policy.  Rows 22..25 and 27 live in the
// shared C2V window, while ptxas already hides the always-active row-21 stores
// behind independent work.  Keep only the remaining optional tail rows at
// their production points so their spill stores do not collect immediately
// before the row synchronization path.
#define LDPC2_C2V_SELECTIVE_WRITEBACK 1

// [B] E5M5 packed-argmin core scan (degree-19 msc rows 0-3) + satellite
// micro-knobs, ported from algo202 (same box-plus non-core / msc-core
// anatomy). The packed (|app|<<5 | colindex) VIMNMX2 scan truncates min-sum
// magnitudes to 5 mantissa bits (E5M5) -- a real numerics change. Measured
// with PACK_ARGMIN=1 + satellites + PAIRWISE=1 (2026-07-07): latency 2.3-5.7%
// LOWER than the pre-port base, at p22 / p26 / p31 / p34; TB BLER 2-3.7x
// BETTER at a40-anchored 10% and 1% PUSCH RM points (truncation ~=
// core-rows-only norm shrink; see the E5M5_NORM_SCALE note on core-only
// compensation).
//
// ENABLED (=1). E5M5 diverges APP trajectories, so --llr_check cannot be
// used against an exact-fp16 reference while it is on; that is a property
// of this setting, not a reason it is off. The norm compensation below is
// guarded by this same macro, so setting it to 0 correctly drops both the
// truncation and its correction together.
#define LDPC_MICRO_PACK_ARGMIN      1
#define LDPC_MICRO_ABS_MASK_CONST   1
#define LDPC_MICRO_PARTIAL_SIGN     1
#define LDPC_MICRO_PREDIFF          1
#define LDPC_MICRO_SPLIT_REDUCE     1
#define LDPC_MICRO_XOR_SIGNPROD     1
#define LDPC_MICRO_PARTIAL_SIGN_ALL 1
#define LDPC2_X2_CORE_SWAP           1
#define LDPC2_X2_FUSE_NORM          0
// PAIRWISE verdict is not portable between kernels of this anatomy
// (algo202 settles on 0) -- A/B'd here.
#define LDPC_PAIRWISE_MINSUM        0

#include <assert.h>
#include "ldpc2_c2v_x2.cuh"
#include "ldpc2_box_plus_x2.cuh"
#include "ldpc2_app_address_fp_dp_desc.cuh"
#include "ldpc2_app_address_dp_desc.cuh"
#include "ldpc2_app_address_dp_z_imm.cuh"
#include "ldpc2_schedule_dynamic_desc.cuh"
#include "nrLDPC_templates.cuh"
#include "ldpc2_desc.cuh"
#include "ldpc2_algo204.hpp"
#include "cuphy.hpp"
#include "cuphy_err.hpp"
#include "ldpc2_mixed_band.hpp"
#include "ldpc2_c2v_cache_split.cuh"
#include "ldpc2_crc_dispatch.cuh"

#define LDPC_DECODE_USE_TB_SCAN 1

using namespace ldpc2;

namespace
{
    // Single set of values for all kernels in this module, for now...
    const int MAX_THREADS_PER_CTA = 384;
    const int MIN_CTA_PER_SM      = 1;
    // RV0+RV2 punctured-row schedule selected by a decode flag. Device code
    // currently resumes at row 13, so punctured_row_end is validated against
    // this constant rather than consumed dynamically.
    // Rows [start, 13) carry no RV0+RV2 LLRs because BG1 RV2 begins at row 13
    // (k0 = 33*Zc, TS 38.212 Table 5.4.2.1-2, full circular buffer).
    const int MIN_PUNCTURED_ROW_START = 4;
    const int MAX_PUNCTURED_ROW_START = 12;
    const int PUNCTURED_ROW_END       = 13;
    const int PUNCTURED_ROW_MIN_P     = 36;
    const int PUNCTURED_ROW_MAX_P     = 45;
    // The hole start is NOT a template parameter: one accessory kernel
    // (ldpc2_BG1_z32up_bp_gmext_x2_tb_punctured_rows) reads
    // punctured_row_start at runtime through the generic
    // ldpc_schedule_dynamic_desc_punctured_rows schedule, so every start in
    // [MIN_PUNCTURED_ROW_START, MAX_PUNCTURED_ROW_START] is legal at every p in
    // [PUNCTURED_ROW_MIN_P, PUNCTURED_ROW_MAX_P].

    //------------------------------------------------------------------
    // bg1_z32up_bp_gmext_x2 band specialization (BG1 / Z=32..384 / p=35..46, 2 CW/CTA).
    // Extension-column APP values use shared memory below A204_SMID_Z_MIN
    // and per-SM global-memory scratch at larger Z.
    // Z became runtime in this band decoder; the p=35..44
    // wording below predates the band reaching 46.
    // UPWARD band extension of bg1_z32up_bp_shwin_x2 (fork, 2026-07-11): same compact-APP
    // x2 architecture, band moved from p22..34 to p35..44. Band cap 44 is
    // the LLR staging ceiling: initial staging of 22+p columns must fit the
    // fixed 66-word shmem block (46 APP + 18 window + 2 shared-ext =
    // 101,376 B), which holds exactly 66 columns (p=44). p45/46 would need
    // ext-from-gmem staging. Extension capture is DESCENDING
    // (see capture_extensions) -- at p>=43 staging cols 64/65 alias the
    // shared_extension_ slots.
    // (Original bg1_z32up_bp_shwin_x2 note below, retained for the architecture:)
    // Fork of the ALGO 55 bp-hybrid-bigreg variant
    // (ldpc2_BG1_split_index_bp_x2_desc_dyn_bigreg_tb_msc: box-plus
    // non-core C2V, compressed min-sum core C2V in registers,
    // MIN_PARITY_ROWS = 22) with:
    //   * num_reg_parity<1> = 34 (bigreg uses 30): ALL in-band parity
    //     rows keep their C2V in registers/local -- the shared-memory
    //     C2V band never exists for p <= 34, so shmem holds APP only
    //     (max 86KB @ p=34 x2). This is what lifts the GB203 fit
    //     ceiling: bigreg's shmem C2V tail (36B/row/thread from
    //     c2v_storage_x2_box_plus<9>) fails the 99KB budget at p=32;
    //     with no tail, p=32..34 fit. The extra 4 rows cost ~160B/thread
    //     of local spill on top of bigreg's existing 200B (REG is
    //     already at the LB(384,1) ceiling of 168).
    //   * max_num_parity<1> = 34 (was 46): the dynamic schedule's
    //     dispatch chain is compiled only to row 33, shrinking code and
    //     relieving register/spill pressure.
    //   * MIN_PARITY_ROWS = 22 for BG1, inherited from the bigreg
    //     parent (compiled as a high-p kernel; the band gate makes the
    //     elided IS_LAST_ROW checks safe). Note this differs from the
    //     algo35-family floor lesson -- the incumbent bigreg kernel
    //     measured fastest with the floor at 22, so it is kept; the
    //     floor sweep remains open as a tuning knob.
    // BG2 values are inherited but unreachable: can_decode_config()
    // gates this decoder to BG1 / every 38.212 lifting in [32,384] /
    // 35 <= p <= 46.
    // (The '22 <= p <= 34' here was stale from the bg1_z32up_bp_shwin_x2 fork.)
    // BG1 only: this decoder's can_decode_config() rejects BG != 1, and the
    // BG2 kernels it used to compile were unreachable.
    template <int BG> struct num_reg_parity;
    template <> struct num_reg_parity<1> { static constexpr int value = 46; };
    template <int BG> struct max_num_parity;
    template <> struct max_num_parity<1> { static constexpr int value = 46; };

    //------------------------------------------------------------------
    // Non-core C2V storage type selection:
    // box_plus storage (forward-backward, eliminates sign tracking),
    // same as the ALGO 55 parent.
    static constexpr int BG1_MAX_BOX_PLUS_WORDS = 9; // max UPDATE_ROW_DEGREE for BG1 non-core rows
    template <int BG> struct noncore_storage_x2_local;
    template <> struct noncore_storage_x2_local<1> { typedef c2v_storage_x2_box_plus<BG1_MAX_BOX_PLUS_WORDS> type; };

    //------------------------------------------------------------------
    // Sign manager for compressed C2V row processor
    typedef sign_mgr_pair_src<false> sign_mgr_t;

    //------------------------------------------------------------------
    // APP address calculation
    // A204_RUNTIME_Z_ADDR selects how per-edge APP addresses are formed, and
    // with it whether this kernel is Z-generic at all:
    //
    //   0 -> Z=384 COMPILE-TIME IMMEDIATES. shift/stride arithmetic folds into
    //        HSET2+dp2a immediates instead of
    //        runtime descriptor loads. Correct ONLY at Z=384.
    //   1 -> runtime descriptor loads; the band gate opens to every 38.212
    //        lifting in [32,384].  [default]
    //
    // Measured cost of 1 vs 0 at Z=384, same GPU back to back, 2048 cw, n=10,
    // -r 20: 5.01% / 5.55% / 5.65% / 6.84% SLOWER at p=42/38/35/46. REG:168 in
    // both -- the ceiling is unchanged, the cost is spill (540 -> 704 B).
    // Adopted anyway: it buys 48 configs (p=35..46 x Z=256..352) that had no
    // band kernel at all, at 1.12-1.32x over the best generic there.
    //
    // A204_ZSTRIDE below MUST move with this knob.
#ifndef A204_RUNTIME_Z_ADDR
#define A204_RUNTIME_Z_ADDR 1
#endif
// Shared-memory ROW STRIDE. blockDim.x IS Z for this kernel (1 CTA/SM,
// blockDim == Z), so Z-genericity needs no extra live value carried through the
// decode loop -- %ntid.x is uniform and ptxas can rematerialize it, unlike a Z
// member on the C2V cache which would sit in a register across every iteration.
// Must move together with the addressing knob: a runtime-Z address generator
// over compile-time-384 strides (or vice versa) indexes past the APP image.
#if A204_RUNTIME_Z_ADDR
#define A204_ZSTRIDE (static_cast<int>(blockDim.x))
#else
#define A204_ZSTRIDE 384
#endif

#if A204_RUNTIME_Z_ADDR
    // runtime-Z (algo55) variant (measured ablation 2026-07-07:
    // costs 7-10% across the band, and at p=22 drops below
    // the a55 bp-hybrid incumbent):
    template <int BG> using app_loc_t = app_loc_address_fp_dp_desc<__half2, BG>;
#else
    template <int BG> using app_loc_t = app_loc_address_dp_z_imm<__half2, BG, 384>;
#endif

    //------------------------------------------------------------------
    // Template alias for a half2 row context, templated ONLY on the
    // underlying storage type. (For this decoder, we will use different
    // row contexts, and thus slightly different row processors,  for
    // the "high degree" core rows.)
    template <class TStorage> using row_context_t = cC2V_row_context<__half2,
                                                                     sign_mgr_t,
                                                                     unused,
                                                                     TStorage>;
    //------------------------------------------------------------------
    // Template alias for a half2 compressed C2V row processors,
    // templated ONLY on the row context used. This will be used by the
    // row mappers, which will instantiate a cC2V_row_proc_t template
    // instance for the different row context storage types.
    template <class TRowContext> using cC2V_row_proc_t = cC2V_row_proc<__half2,
                                                                       TRowContext>;

    //------------------------------------------------------------------
    // The transport-block lookup is CTA-uniform. Resolve it in one warp and
    // broadcast the owner lane's completed token, avoiding the CTA-wide
    // shared-memory token round trip before LLR staging.
    //
    // The warp scan is kept wherever it is valid; only the liftings that leave
    // a short warp take the serial form. The test is on blockDim.x, so the
    // branch is CTA-uniform and resolves to one path per lifting, and the
    // %smid variant -- whose liftings are all multiples of 32 -- does not
    // compile it at all.
    template <int CW_PER_CTA, bool LOWZ>
    __device__ __forceinline__
    tb_token bg1_z32up_bp_gmext_x2_find_token(const cuphyLDPCDecodeDesc_t& decode_desc,
                                unsigned int                 decode_index)
    {
        if(decode_desc.num_tbs == 1)
        {
            const int          num_cw  = decode_desc.llr_input[0].num_codewords;
            const unsigned int offset  = decode_index * CW_PER_CTA;
            const bool partial = ((offset + CW_PER_CTA) > static_cast<unsigned int>(num_cw));
            return to_token<CW_PER_CTA>(0, offset, partial);
        }
        if constexpr(LOWZ)
        {
            if(0 != (blockDim.x & 31))
            {
                return find_block_tb_token_serial<CW_PER_CTA>(decode_desc, decode_index);
            }
        }
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int entry_cw = (lane < decode_desc.num_tbs)
                                 ? decode_desc.llr_input[lane].num_codewords : 0;
        const int entry_blocks = (entry_cw + CW_PER_CTA - 1) / CW_PER_CTA;
        const int blocks_sum = warp_exclusive_scan<int>(entry_blocks);
        const unsigned int sum_gt = __ballot_sync(0xFFFFFFFFu, blocks_sum > decode_index);
        const unsigned int tb = sum_gt ? static_cast<unsigned int>(__ffs(sum_gt) - 2) : 31u;
        const unsigned int offset = (decode_index - blocks_sum) * CW_PER_CTA;
        const bool partial = ((offset + CW_PER_CTA) > static_cast<unsigned int>(entry_cw));
        const tb_token tok = to_token<CW_PER_CTA>(tb, offset, partial);
        return __shfl_sync(0xFFFFFFFFu, tok, tb);
    }

    //------------------------------------------------------------------
    // Columns 46..55 are the isolated extensions of optional rows 24..33.
    // They are captured once; columns 0..45 remain resident for the common
    // prefix and rows 22/23.
    static constexpr int COMPACT_APP_NODES = 46;
    static constexpr int WINDOW_FIRST = 22;
    static constexpr int WINDOW_END   = 28;
    static constexpr int WINDOW_MAX_WORDS = 18;
    static constexpr int EXT_SHARED_ROW = 24;
    static constexpr int EXT_SHARED_END = 26;
    static constexpr int EXT_SHARED_WORDS = EXT_SHARED_END - EXT_SHARED_ROW;
    static constexpr int EXT_FIRST = 24;
    static constexpr int EXT_END   = 46;
    // v1: rows 24..43 (ext cols 46..65) are captured from the staged shmem
    // image; rows 44/45 (cols 66/67) are NEVER staged -- the fixed 66-word
    // block cannot hold them -- and are captured straight from global
    // memory (capture_deep_ext_gmem) when p >= 45.
    static constexpr int EXT_SHM_CAPTURE_END = 44;
    // Extension-column APP values for rows EXT_DEEP_FIRST..45 (default
    // 40..45) are stored outside the register file to reduce register pressure.
    // Each row has one buffer of packed codeword-pair values, indexed by lane.
    // A two-entry register buffer prefetches values two rows before use.
    // Earlier extension rows use shared_extension_ and extension_.
#ifndef LDPC2_A204_EXT_DEEP_FIRST
#define LDPC2_A204_EXT_DEEP_FIRST 40
#endif
    static constexpr int    EXT_DEEP_FIRST      = LDPC2_A204_EXT_DEEP_FIRST;
    static constexpr int    A204_EXT_PAD_WORDS  = 8;   // +1 32B sector per plane
    static constexpr int    A204_EXT_STRIDE     = 384 + A204_EXT_PAD_WORDS;
    static constexpr int    A204_DEEP_PLANES    = EXT_END - EXT_DEEP_FIRST;
    // %smid is a PHYSICAL SM id and indexes the scratch DIRECTLY (no modulo),
    // so A204_SMID_SLOTS must be >= the physical SM count of any GPU this
    // kernel runs on. 256 is the ASSUMED MAXIMUM SM count across those GPUs;
    // only accessed slices are L2-resident, so a larger slot count costs DRAM,
    // not L2. The constructor declines scratch on devices reporting more SMs
    // (a modulo would silently alias two SMs onto one slice -> data race).
    static constexpr int    A204_SMID_SLOTS     = 256;

    //------------------------------------------------------------------
    // Supported lifting sizes and the boundary between the two storage layouts.
    //
    // Keying the scratch by %smid is only race-free while at most ONE CTA is
    // resident per SM -- two co-resident CTAs would silently share a slice and
    // read each other's codeword. __launch_bounds__'s MIN_CTA_PER_SM is a
    // floor, not a cap. On GB203 the shared-memory budget forces it at large Z:
    // a CTA needs 264*Z bytes of the SM's 100 KiB, so residency is 1 while
    // 264*Z > 51,200, i.e. Z >= 208. GH200's 228 KB per SM does not; there the
    // register usage limits residency, but can change with compilation. The
    // constructor verifies occupancy for all three high-Z kernels and declines
    // the %smid variant unless each permits exactly one resident CTA per SM.
    //
    // Below the boundary, each CTA stores its extension-column APP buffers in
    // shared memory. The base layout uses 264*Z bytes and the six extension
    // buffers add 24*Z bytes. At Z=384 the base layout alone fills the 99 KiB
    // opt-in budget; at Z <= 352 both fit.
    //
    // The split is placed at 256, not at the 208 the residency proof allows, so
    // that liftings {256,288,320,352,384} retain the per-SM scratch layout.
    static constexpr int    A204_SMID_Z_MIN     = 256;
    static constexpr int    A204_Z_MIN          = 32;
    static constexpr int    A204_Z_MAX          = 384;

    //------------------------------------------------------------------
    // a204_ext_planes()
    // Number of extension-column APP buffers accessed at runtime parity count p,
    // including prefetches issued two rows before use. The highest buffer index
    // accessed is (min(p,44)+1) - EXT_DEEP_FIRST. At p=35..38 no such buffer is
    // accessed, so no extra shared memory is needed.
    CUDA_BOTH_INLINE
    int a204_ext_planes(int num_parity_nodes)
    {
        const int last = (num_parity_nodes < EXT_SHM_CAPTURE_END) ? num_parity_nodes :
                                                                    EXT_SHM_CAPTURE_END;
        const int n    = last - (EXT_DEEP_FIRST - 2);
        return (n < 0) ? 0 : ((n > A204_DEEP_PLANES) ? A204_DEEP_PLANES : n);
    }

    //------------------------------------------------------------------
    // a204_use_smid_slice()
    // ONE definition of the variant boundary, shared by the host launch paths
    // and the shared-memory sizing. LOWZ is its negation.
    CUDA_BOTH_INLINE
    bool a204_use_smid_slice(int Z) { return Z >= A204_SMID_Z_MIN; }
    // Keep the high-Z ET context in the existing per-SM scratch: the Z=384
    // APP+C2V layout has no shared-memory slack. The 32-byte padding aligns
    // the ET context and makes the per-SM buffer stride an odd number of sectors.
    static constexpr size_t A204_ET_CONTEXT_OFFSET =
        static_cast<size_t>(A204_DEEP_PLANES) * A204_EXT_STRIDE * sizeof(word_t) + 32;
    // Default slice: 6 planes * 392 words * 4 bytes + 32-byte padding +
    // 1152-byte ET context = 10592 bytes; 256 slices total 2711552 bytes.
    static constexpr size_t A204_SLICE_BYTES =
        A204_ET_CONTEXT_OFFSET + sizeof(ldpc_et_context_x2_t);
    // Total shmem columns available for initial LLR staging (fixed block).
    static constexpr int COMPACT_APP_NODES2_STAGE = 66;
    // Rows 24..EXT_DEEP_FIRST-1 stay on-chip (24/25 shared, rest registers).
    static constexpr int A204_EXT_REG_CAPTURE_END = EXT_DEEP_FIRST;

    template <int ROW>
    struct bg1_z32up_bp_gmext_x2_window_row_words
    {
        static constexpr int value =
            (ROW == 24) ? 3 :
            (ROW == 26) ? 0 :
            update_row_degree<1, ROW>::value;
    };

    template <int ROW, int CUR = WINDOW_FIRST>
    struct bg1_z32up_bp_gmext_x2_window_prefix
    {
        static constexpr int value = bg1_z32up_bp_gmext_x2_window_row_words<CUR>::value +
                                     bg1_z32up_bp_gmext_x2_window_prefix<ROW, CUR + 1>::value;
    };
    template <int ROW>
    struct bg1_z32up_bp_gmext_x2_window_prefix<ROW, ROW>
    {
        static constexpr int value = 0;
    };

    CUDA_BOTH_INLINE int bg1_z32up_bp_gmext_x2_window_words(int num_parity_nodes)
    {
        const int end = (num_parity_nodes < WINDOW_END) ? num_parity_nodes : WINDOW_END;
        int words = 0;
        for(int row = WINDOW_FIRST; row < end; ++row)
        {
            words += (row == 24 || row == 27) ? 3 :
                     (row == 26) ? 0 : 4;
        }
        return words;
    }

    //------------------------------------------------------------------
    // Capture the isolated extension channels once, then reuse their former
    // APP columns as a rows-22..30 word-major C2V window. Extension state is
    // read-only after construction; moved C2V state avoids a local store on
    // every iteration as well as its following load.
    template <bool MIXED_Z> struct a204_z_storage {};
    template <> struct a204_z_storage<true> { int logical_z_; };

    template <class TC2V,
              class TStorageCore,
              class TStorageNonCore,
              class TKernelParams,
              bool  LOWZ, // extension-column APP buffers use per-CTA shared memory
              bool  MIXED_Z,
              bool  MIXED>
    struct c2v_cache_bg1_z32up_bp_gmext_x2_window : a204_z_storage<MIXED_Z>
    {
        typedef TC2V                  c2v_t;
        typedef typename c2v_t::app_t app_t;
        typedef TStorageCore          c2v_storage_core_t;
        typedef TStorageNonCore       c2v_storage_noncore_t;

        static_assert(bg1_z32up_bp_gmext_x2_window_prefix<WINDOW_END>::value == WINDOW_MAX_WORDS,
                      "rows 22..25 and 27 shared window size");
        static_assert(sizeof(c2v_storage_core_t) <= 4 * sizeof(word_t),
                      "ALGO204 expects register-resident min-sum core state");

        __device__
        c2v_cache_bg1_z32up_bp_gmext_x2_window(char* smem, const TKernelParams& params)
        {
            if constexpr(MIXED_Z) this->logical_z_ = params.Z;
            setup_window(smem);
            capture_extensions<EXT_FIRST>(smem, params.num_parity_nodes);
            init_register_c2v();
            init_window(params.num_parity_nodes, params.Z);
        }

        __device__ __forceinline__ int ZSTRIDE() const
        {
            if constexpr(MIXED_Z) return this->logical_z_;
            else return A204_ZSTRIDE;
        }
        __device__ void init() {}

        // Attach this lane's extension-column APP buffers after construction
        // and BEFORE the first do_iteration(). The block is staged by the
        // kernel body (from the already-staged shmem columns) before sched
        // construction, so values are ready.
        __device__ __forceinline__
        void attach_ext_slice(const word_t* slice_lane)
        {
            ext_slice_lane_ = slice_lane;
        }

        //- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
        // Stride between extension-column APP buffers. Global memory uses
        // 392 words per buffer, including padding to a 32-byte sector boundary;
        // the shared block is Z-strided, which needs no padding because
        // consecutive lanes read consecutive words -- the access is
        // conflict-free at any stride.
        __device__ __forceinline__ int EXT_PLANE_STRIDE() const
        {
            if constexpr(LOWZ) { return ZSTRIDE(); }
            else               { return A204_EXT_STRIDE; }
        }

        // v1 (p45/46 support): capture rows 44/45's isolated extension
        // channels directly from global memory with the loader's
        // interleave+clamp transform (bit-identical to what staging
        // through shared memory would have produced). Called from the
        // kernel body after construction, only when p >= 45.
        __device__ __forceinline__
        void capture_deep_ext_gmem(const __half* src0,
                                   const __half* src1,
                                   bool          paired,
                                   __half2       clamp_value,
                                   int           num_parity_nodes)
        {
            (void)src0; (void)src1; (void)paired; (void)clamp_value;
            (void)num_parity_nodes; // slice staging happens in the kernel body
        }


        template <int CHECK_IDX, bool IS_FIRST = false, bool IS_LAST = false,
                  int NUM_APP_WORDS, int ROW_DEGREE>
        __device__
        void process_row(const TKernelParams& params,
                         word_t               (&app)[NUM_APP_WORDS],
                         int                  (&app_addr)[ROW_DEGREE],
                         int                  smem_offset)
        {
            static_assert(ROW_DEGREE == row_degree<1, CHECK_IDX>::value,
                          "APP address size incorrect for row degree");
            c2v_t c2v;
            if constexpr(CHECK_IDX < 4)
            {
                c2v.template process_row<CHECK_IDX, TKernelParams, c2v_storage_core_t,
                                         IS_FIRST, IS_LAST>(params, app, app_addr,
                                                            core_[CHECK_IDX], smem_offset);
            }
            else if constexpr(CHECK_IDX < WINDOW_FIRST)
            {
                auto& st = before_.template get<CHECK_IDX>();
                using st_type = std::remove_reference_t<decltype(st)>;
                c2v.template process_row<CHECK_IDX, TKernelParams, st_type,
                                         IS_FIRST, IS_LAST>(params, app, app_addr,
                                                            st, smem_offset);
            }
            else if constexpr(CHECK_IDX < WINDOW_END && CHECK_IDX != 26)
            {
                constexpr int WOFF = bg1_z32up_bp_gmext_x2_window_prefix<CHECK_IDX>::value;
                if constexpr(CHECK_IDX == 24)
                {
                    cC2V_storage_x2_low_degree st;
                    st.min0 = window_[(WOFF + 0) * ZSTRIDE()];
                    st.min1 = window_[(WOFF + 1) * ZSTRIDE()];
                    st.signs_0_9_min0_index = window_[(WOFF + 2) * ZSTRIDE()].u32;
                    process_noncore<CHECK_IDX, IS_FIRST, IS_LAST>(params, app, app_addr,
                                                                   st, smem_offset, c2v);
                    window_[(WOFF + 0) * ZSTRIDE()] = st.min0;
                    window_[(WOFF + 1) * ZSTRIDE()] = st.min1;
                    window_[(WOFF + 2) * ZSTRIDE()].u32 = st.signs_0_9_min0_index;
                }
                else
                {
                    constexpr int WORDS = update_row_degree<1, CHECK_IDX>::value;
                    typename c2v_storage_noncore_t::template resize<WORDS> st;
                    #pragma unroll
                    for(int i = 0; i < WORDS; ++i)
                    {
                        st.w[i] = window_[(WOFF + i) * ZSTRIDE()];
                    }
                    if constexpr(CHECK_IDX < EXT_FIRST)
                    {
                        c2v.template process_row<CHECK_IDX, TKernelParams, decltype(st),
                                                 IS_FIRST, IS_LAST>(params, app, app_addr,
                                                                    st, smem_offset);
                    }
                    else
                    {
                        process_noncore<CHECK_IDX, IS_FIRST, IS_LAST>(params, app, app_addr,
                                                                       st, smem_offset, c2v);
                    }
                    #pragma unroll
                    for(int i = 0; i < WORDS; ++i)
                    {
                        window_[(WOFF + i) * ZSTRIDE()] = st.w[i];
                    }
                }
            }
            else if constexpr(CHECK_IDX == 26)
            {
                auto& st = middle_.template get<CHECK_IDX>();
                using st_type = std::remove_reference_t<decltype(st)>;
                process_noncore<CHECK_IDX, IS_FIRST, IS_LAST>(params, app, app_addr,
                                                               st, smem_offset, c2v);
            }
            else if constexpr(CHECK_IDX < 46)
            {
                auto& st = after_.template get<CHECK_IDX>();
                using st_type = std::remove_reference_t<decltype(st)>;
                process_noncore<CHECK_IDX, IS_FIRST, IS_LAST>(params, app, app_addr,
                                                               st, smem_offset, c2v);
            }
            else
            {
                using dead_storage_t = typename c2v_storage_noncore_t::template resize<
                    update_row_degree<1, CHECK_IDX>::value>;
                dead_storage_t st;
                c2v.template process_row<CHECK_IDX, TKernelParams, dead_storage_t,
                                         IS_FIRST, IS_LAST>(params, app, app_addr,
                                                            st, smem_offset);
            }
        }

    private:
        template <int CHECK_IDX, bool IS_FIRST, bool IS_LAST,
                  int NUM_APP_WORDS, int ROW_DEGREE, class TStorage>
        __device__ __forceinline__
        void process_noncore(const TKernelParams& params,
                             word_t               (&app)[NUM_APP_WORDS],
                             int                  (&app_addr)[ROW_DEGREE],
                             TStorage&            st,
                             int                  smem_offset,
                             c2v_t&               c2v)
        {
            constexpr int URD = update_row_degree<1, CHECK_IDX>::value;
            static_assert(NUM_APP_WORDS == URD + 1,
                          "BG1 non-core row has one isolated extension edge");
            if constexpr(CHECK_IDX < EXT_SHARED_END)
            {
                app[URD] = shared_extension_[(CHECK_IDX - EXT_SHARED_ROW) * ZSTRIDE()];
            }
            else if constexpr(CHECK_IDX < EXT_DEEP_FIRST)
            {
                app[URD] = extension_[CHECK_IDX - EXT_SHARED_END];
                // The two rows before EXT_DEEP_FIRST prefetch the first two
                // extension-column APP buffers into ext_pf_ each iteration.
                if constexpr(CHECK_IDX >= (EXT_DEEP_FIRST - 2))
                {
                    if constexpr(MIXED && LOWZ)
                    {
                        if(CHECK_IDX + 2 < params.num_parity_nodes)
                            ext_pf_[CHECK_IDX - (EXT_DEEP_FIRST - 2)] =
                                ext_slice_lane_[(CHECK_IDX + 2 - EXT_DEEP_FIRST) * EXT_PLANE_STRIDE()];
                    }
                    else ext_pf_[CHECK_IDX - (EXT_DEEP_FIRST - 2)] =
                             ext_slice_lane_[(CHECK_IDX + 2 - EXT_DEEP_FIRST) * EXT_PLANE_STRIDE()];
                }
            }
            else
            {
                // Consume the prefetched APP value and load the value two rows ahead.
                // Band-max-sized slice: a refill for a row beyond runtime p
                // reads in-bounds garbage nothing consumes.
                app[URD] = ext_pf_[(CHECK_IDX - EXT_DEEP_FIRST) & 1];
                if constexpr((CHECK_IDX + 2) < EXT_END)
                {
                    if constexpr(MIXED && LOWZ)
                    {
                        if(CHECK_IDX + 2 < params.num_parity_nodes)
                            ext_pf_[(CHECK_IDX - EXT_DEEP_FIRST) & 1] =
                                ext_slice_lane_[(CHECK_IDX + 2 - EXT_DEEP_FIRST) * EXT_PLANE_STRIDE()];
                    }
                    else ext_pf_[(CHECK_IDX - EXT_DEEP_FIRST) & 1] =
                             ext_slice_lane_[(CHECK_IDX + 2 - EXT_DEEP_FIRST) * EXT_PLANE_STRIDE()];
                }
            }
            #pragma unroll
            for(int i = 0; i < URD; ++i)
            {
                app[i] = smem_address_as<word_t>(smem_offset + app_addr[i]);
            }
            static_assert(vnode_index<1, CHECK_IDX, URD>::value == 22 + CHECK_IDX,
                          "BG1 extension column must be the final edge");
            c2v.template compute_app<CHECK_IDX, TKernelParams, TStorage,
                                     IS_FIRST, IS_LAST,
                                     ((CHECK_IDX >= 29) && ((CHECK_IDX & 1) != 0))>(params, app, st);
            c2v.template write_app<CHECK_IDX>(app, app_addr, smem_offset);
        }

        // DESCENDING capture (row EXT_END-1 down to EXT_FIRST): at p >= 43
        // the initial LLR staging of columns 64/65 (rows 42/43's isolated
        // extensions) occupies the same shmem slots that shared_extension_
        // (rows 24/25) is later written to. Capturing rows 42/43 first reads
        // the staged values before the shared_extension_ writes clobber
        // them; all accesses are same-lane, so in-thread ordering suffices
        // (no barrier needed). Ascending capture corrupted rows 42/43's
        // ext at p=43/44 (llr pkerr 0.85, BLER 7884/10000 at p44).
        template <int ROW>
        __device__ __forceinline__
        void capture_extensions(char* smem, int num_parity_nodes)
        {
            if constexpr((ROW + 1) < A204_EXT_REG_CAPTURE_END)
            {
                capture_extensions<ROW + 1>(smem, num_parity_nodes);
            }
            if(ROW < num_parity_nodes)
            {
                const word_t* app = reinterpret_cast<const word_t*>(smem);
                if constexpr(ROW < EXT_SHARED_END)
                {
                    shared_extension_[(ROW - EXT_SHARED_ROW) * ZSTRIDE()] =
                        app[(22 + ROW) * ZSTRIDE() + threadIdx.x];
                }
                else
                {
                    extension_[ROW - EXT_SHARED_END] =
                        app[(22 + ROW) * ZSTRIDE() + threadIdx.x];
                }
            }
        }

        __device__ void setup_window(char* smem)
        {
            window_ = reinterpret_cast<word_t*>(smem) +
                      COMPACT_APP_NODES * ZSTRIDE() + threadIdx.x;
            shared_extension_ = window_ + WINDOW_MAX_WORDS * ZSTRIDE();
        }

        __device__ void init_register_c2v()
        {
            #pragma unroll
            for(int i = 0; i < 4; ++i) core_[i].init();
            before_.init();
            middle_.init();
            after_.init();
        }

        __device__ void init_window(int num_parity_nodes, int /*Z*/)
        {
            const int words = bg1_z32up_bp_gmext_x2_window_words(num_parity_nodes);
            for(int i = 0; i < words; ++i)
            {
                window_[i * ZSTRIDE()].u32 = 0;
            }
        }

        c2v_storage_core_t core_[4];
        noncore_reg_chain<1, 4, WINDOW_FIRST, c2v_storage_noncore_t> before_;
        noncore_reg_chain<1, 26, 27, c2v_storage_noncore_t> middle_;
        noncore_reg_chain<1, WINDOW_END, 46, c2v_storage_noncore_t> after_;
        word_t* window_;
        word_t* shared_extension_;
        word_t        extension_[EXT_DEEP_FIRST - EXT_SHARED_END]; // rows 26..EXT_DEEP_FIRST-1
        word_t        ext_pf_[2];                                  // two prefetched extension-column APP values
        const word_t* ext_slice_lane_;
    };

    //------------------------------------------------------------------
    // ALGO204's bounded BG1 schedule.  The generic dynamic schedule makes
    // every possible runtime-last row conditionally perform the iteration
    // barrier before returning.  Here runtime-last rows return to one common
    // tail barrier.  Rows 0..20 have no row-existence test (p >= 22), while
    // rows 21..33 retain the shared runtime-p termination chain.
    //
    // This is bit-equivalent: there is no work between a runtime-last row's
    // return and the common barrier, and non-last rows retain exactly the
    // row_seq_sync barrier proved by the checked-in BG1 descriptors.  It also
    // remains one runtime-p body with no p-specific kernel instantiations.
    template <int                  BG,
              class                TAPPLoc,
              class                TC2VCache,
              class                TKernelParams,
              class                BGDesc,
              int                  MIN_PARITY_ROWS,
              int                  MAX_PARITY_ROWS>
    struct bg1_z32up_bp_gmext_x2_schedule;

    template <class TAPPLoc,
              class TC2VCache,
              class TKernelParams,
              class BGDesc,
              int   MIN_PARITY_ROWS,
              int   MAX_PARITY_ROWS>
    struct bg1_z32up_bp_gmext_x2_schedule<1,
                            TAPPLoc,
                            TC2VCache,
                            TKernelParams,
                            BGDesc,
                            MIN_PARITY_ROWS,
                            MAX_PARITY_ROWS> :
        ldpc2::ldpc_schedule_dynamic_desc_base<1,
                                               TAPPLoc,
                                               TC2VCache,
                                               TKernelParams,
                                               BGDesc,
                                               MIN_PARITY_ROWS,
                                               MAX_PARITY_ROWS>
    {
        typedef ldpc2::ldpc_schedule_dynamic_desc_base<1,
                                                        TAPPLoc,
                                                        TC2VCache,
                                                        TKernelParams,
                                                        BGDesc,
                                                        MIN_PARITY_ROWS,
                                                        MAX_PARITY_ROWS> inherited_t;
        typedef BGDesc bg_desc_t;

        static_assert(MIN_PARITY_ROWS == 22, "Unexpected algorithm 204 minimum parity row count");
        static_assert(MAX_PARITY_ROWS == 46, "Unexpected algorithm 204 maximum parity row count");

        __device__
        bg1_z32up_bp_gmext_x2_schedule(char*                smem,
                         const TKernelParams& params,
                         const bg_desc_t&     bg_desc,
                         int                  soffset,
                         unsigned int         t_idx) :
            inherited_t(smem, params, bg_desc, soffset, t_idx)
        {
        }

        // The first optional pair (22,23) stays on the generic termination
        // form.  Keeping that short low-p path compact avoids extending the
        // common-tail state through rows that p=22..24 never reach.

        template <int ROW>
        __device__ __forceinline__
        void process_common_tail()
        {
            (*this).template process_row<ROW>();
            if constexpr((ROW + 1) < MAX_PARITY_ROWS)
            {
                const bool is_last =
                    ((ROW + 1) == (*this).params.num_parity_nodes);
                if(!is_last)
                {
                    if constexpr(ldpc2::row_seq_sync<1, ROW>::value)
                    {
                        __syncthreads();
                    }
                    process_common_tail<ROW + 1>();
                }
            }
            // ROW + 1 == MAX_PARITY_ROWS: fall through to the common tail.
        }

        __device__ __forceinline__
        void do_iteration()
        {
            (*this).template process_row<0> (); __syncthreads();
            (*this).template process_row<1> (); __syncthreads();
            (*this).template process_row<2> (); __syncthreads();
            (*this).template process_row<3> (); if((*this).template iter_sync_check_done<3> ()) return;
            (*this).template process_row<4> (); if((*this).template iter_sync_check_done<4> ()) return;
            (*this).template process_row<5> (); if((*this).template iter_sync_check_done<5> ()) return;
            (*this).template process_row<6> (); if((*this).template iter_sync_check_done<6> ()) return;
            (*this).template process_row<7> (); if((*this).template iter_sync_check_done<7> ()) return;
            (*this).template process_row<8> (); if((*this).template iter_sync_check_done<8> ()) return;
            (*this).template process_row<9> (); if((*this).template iter_sync_check_done<9> ()) return;
            (*this).template process_row<10>(); if((*this).template iter_sync_check_done<10>()) return;
            (*this).template process_row<11>(); if((*this).template iter_sync_check_done<11>()) return;
            (*this).template process_row<12>(); if((*this).template iter_sync_check_done<12>()) return;
            (*this).template process_row<13>(); if((*this).template iter_sync_check_done<13>()) return;
            (*this).template process_row<14>(); if((*this).template iter_sync_check_done<14>()) return;
            (*this).template process_row<15>(); if((*this).template iter_sync_check_done<15>()) return;
            (*this).template process_row<16>(); if((*this).template iter_sync_check_done<16>()) return;
            (*this).template process_row<17>(); if((*this).template iter_sync_check_done<17>()) return;
            (*this).template process_row<18>(); if((*this).template iter_sync_check_done<18>()) return;
            (*this).template process_row<19>(); if((*this).template iter_sync_check_done<19>()) return;
            (*this).template process_row<20>(); if((*this).template iter_sync_check_done<20>()) return;
            (*this).template process_row<21>(); if((*this).template iter_sync_check_done<21>()) return;
            (*this).template process_row<22>(); if((*this).template iter_sync_check_done<22>()) return;
            (*this).template process_row<23>(); if((*this).template iter_sync_check_done<23>()) return;
            process_common_tail<24>();
            __syncthreads();
        }
    };

    // Unreachable under ALGO204's configuration gate, but retain the BG2 entry points
    // and their original generic schedule so forced symbol resolution/builds
    // remain valid.
    template <class TAPPLoc,
              class TC2VCache,
              class TKernelParams,
              class BGDesc,
              int   MIN_PARITY_ROWS,
              int   MAX_PARITY_ROWS>
    struct bg1_z32up_bp_gmext_x2_schedule<2,
                            TAPPLoc,
                            TC2VCache,
                            TKernelParams,
                            BGDesc,
                            MIN_PARITY_ROWS,
                            MAX_PARITY_ROWS> :
        ldpc2::ldpc_schedule_dynamic_desc<2,
                                          TAPPLoc,
                                          TC2VCache,
                                          TKernelParams,
                                          BGDesc,
                                          MIN_PARITY_ROWS,
                                          MAX_PARITY_ROWS>
    {
        typedef ldpc2::ldpc_schedule_dynamic_desc<2,
                                                  TAPPLoc,
                                                  TC2VCache,
                                                  TKernelParams,
                                                  BGDesc,
                                                  MIN_PARITY_ROWS,
                                                  MAX_PARITY_ROWS> inherited_t;
        typedef BGDesc bg_desc_t;

        __device__
        bg1_z32up_bp_gmext_x2_schedule(char*                smem,
                         const TKernelParams& params,
                         const bg_desc_t&     bg_desc,
                         int                  soffset,
                         unsigned int         t_idx) :
            inherited_t(smem, params, bg_desc, soffset, t_idx)
        {
        }
    };

    //------------------------------------------------------------------
    // Kernel configuration structure, with typedefs for kernel execution
    template <int   BG_,           // base graph (1 or 2)
              class TKernelParams, // struct with kernel params
              int   MIN_P_,        // compile-time floor on parity rows
              int   MAX_P_ = max_num_parity<BG_>::value,
              bool  PUNCTURED_ROWS_ = false, // runtime RV0+RV2 row hole (BG1 only)
              bool  LOWZ_ = false, // extension-column APP buffers use shared memory below A204_SMID_Z_MIN
              bool  MIXED_Z_ = false,
              bool  MIXED_ = false>
    struct ldpc2_bg1_z32up_bp_gmext_x2_kernel_config
    {
        static constexpr int BG                  = BG_;
        static constexpr int MIN_PARITY_ROWS     = MIN_P_;
        static constexpr int NUM_REG_PARITY_ROWS = num_reg_parity<BG>::value;
        static constexpr int MAX_PARITY_ROWS     = MAX_P_;

        typedef TKernelParams                           kernel_params_t;

        //- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
        // cC2V_row_map_t
        // Hybrid row map: dispatches to box_plus for non-core rows
        // (which use c2v_storage_x2_box_plus), and compressed min-sum
        // for core rows (register storage).
        template <int   BG,
                  int   CHECK_IDX,
                  class TC2VStorage> using cC2V_row_map_t = hybrid_storage_row_map_x2<BG,
                                                                                       CHECK_IDX,
                                                                                       TC2VStorage,
                                                                                       __half2,
                                                                                       row_context_t,
                                                                                       cC2V_row_proc_t>;
        //- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
        // C2V row dispatch type: uses the row map to determine which
        // C2V processor to call for each row.
        typedef C2V_row_proc<__half2,
                             BG,
                             cC2V_row_map_t,
                             app_loader,
                             app_writer> C2V_t;
        //- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
        // BG1 moves rows 22/23 to the shared window.
        // The unreachable
        // BG2 symbols retain the generic cache for legacy resolution.
        typedef std::conditional_t<
            (BG == 1),
            c2v_cache_bg1_z32up_bp_gmext_x2_window<C2V_t,
                                      typename core_storage_x2<BG>::type,
                                      typename noncore_storage_x2_local<BG>::type,
                                      kernel_params_t,
                                      LOWZ_, MIXED_Z_, MIXED_>,
            ldpc2::c2v_cache_split<BG,
                                    NUM_REG_PARITY_ROWS,
                                    C2V_t,
                                    typename core_storage_x2<BG>::type,
                                    typename noncore_storage_x2_local<BG>::type,
                                    kernel_params_t>> c2v_cache_t;
        //- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
        // LLR loader, used to load LLR data from global to shared memory
        typedef ldpc2::llr_loader_variable_batch<__half2, 6, llr_op_clamp> llr_loader_t;
        // Data type in APP shared memory buffer (__half or __half2)
        typedef llr_loader_t::app_buf_t                                    app_buf_t;
        //- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
        // "Dynamic" schedule, with the number of parity rows not known until runtime.
        // The row-hole variant reuses the generic BG1 runtime-start schedule
        // (goto chain on params.punctured_row_start, resume at row 13); it
        // has no BG2 specialization, so PUNCTURED_ROWS_ is BG1-only.
        static_assert(!PUNCTURED_ROWS_ || (BG == 1), "Row-hole schedule is BG1 only");
        typedef std::conditional_t<
            PUNCTURED_ROWS_,
            ldpc2::ldpc_schedule_dynamic_desc_punctured_rows<BG,
                                                             app_loc_t<BG>,
                                                             c2v_cache_t,
                                                             kernel_params_t,
                                                             typename app_loc_t<BG_>::bg_desc_t,
                                                             MIN_PARITY_ROWS,
                                                             MAX_PARITY_ROWS>,
            bg1_z32up_bp_gmext_x2_schedule<BG,
                                           app_loc_t<BG>,
                                           c2v_cache_t,
                                           kernel_params_t,
                                           typename app_loc_t<BG_>::bg_desc_t,
                                           MIN_PARITY_ROWS,
                                           MAX_PARITY_ROWS>> sched_t;
    };
    //------------------------------------------------------------------
    // Compile-time parity floors: BG1 kernels are high-p specialized
    // (band gate guarantees p >= 22); the unreachable BG2 kernels keep
    // the generic floor.
    const int BG1_MIN_P = 22;
    //------------------------------------------------------------------
    // get_app_c2v_shmem()
    // BG1 reuses optional extension columns for the fixed rows-22..25
    // word-major C2V window. The initial full APP staging image (at most 56
    // columns) also fits inside this 63-column allocation.
    template <int BG>
    CUDA_BOTH
    int get_app_c2v_shmem(int num_parity_nodes, int Z)
    {
        typedef typename noncore_storage_x2_local<BG>::type noncore_storage_t;

        constexpr int32_t NUM_REG_NODES = num_reg_parity<BG>::value;
        const int32_t NUM_APP_NODES = (BG == 1) ? COMPACT_APP_NODES :
                                                  (ldpc2::max_info_nodes<BG>::value + num_parity_nodes);
        int32_t offset = static_cast<int32_t>(shmem_llr_buffer_size(NUM_APP_NODES,
                                                                    Z,
                                                                    sizeof(__half2)));

        int32_t C2V_SIZE = 0;
        if constexpr(BG == 1)
        {
            C2V_SIZE = (WINDOW_MAX_WORDS + EXT_SHARED_WORDS) * Z * sizeof(word_t);
        }
        else
        {
            C2V_SIZE = (num_parity_nodes > NUM_REG_NODES) ?
                       (num_parity_nodes - NUM_REG_NODES) * Z * sizeof(noncore_storage_t) : 0;
        }
        // Pad for non-core C2V alignment
        int shmem_size = round_up_to_next(offset, static_cast<int>(alignof(noncore_storage_t))) +
                                          C2V_SIZE;
        return shmem_size;
    }
    //------------------------------------------------------------------
    // a204_ext_plane_offset()
    // Byte offset of the LOWZ extension-column APP buffers in dynamic shared
    // allocation: immediately after the APP/C2V image and TB token. The
    // accessory ET context, when needed by LOWZ, follows the plane block.
    // ONE definition is shared by host sizing and the kernel body.
    template <int BG>
    CUDA_BOTH_INLINE
    int a204_ext_plane_offset(int num_parity_nodes, int Z)
    {
        // Place the plane block after the APP/C2V image and tb_token.
        uint32_t base = static_cast<uint32_t>(get_app_c2v_shmem<BG>(num_parity_nodes, Z));
#if LDPC_DECODE_USE_TB_SCAN
        base = round_up_to_next(base, static_cast<uint32_t>(alignof(tb_token))) +
               static_cast<uint32_t>(sizeof(tb_token));
#endif
        return static_cast<int>(base);
    }

    //------------------------------------------------------------------
    // a204_ext_plane_bytes()
    // Size of that block. Zero on the %smid variant, and zero at p <= 38 on
    // either, so the configurations that never touch a plane pay nothing.
    template <int BG>
    CUDA_BOTH_INLINE
    int a204_ext_plane_bytes(int num_parity_nodes, int Z)
    {
        if(a204_use_smid_slice(Z)) { return 0; }
        return a204_ext_planes(num_parity_nodes) * Z * static_cast<int>(sizeof(word_t));
    }

    //------------------------------------------------------------------
    // Shared-memory budget proof (algo202's convention). This layout comes to
    // EXACTLY GB203's 99 KiB (101376 B) opt-in limit at Z=384:
    //   (COMPACT_APP_NODES 46 + WINDOW_MAX_WORDS 18 + EXT_SHARED_WORDS 2)
    //     * 384 * 4 = 101376
    // i.e. zero slack. Adding an ET context here makes can_decode_config()
    // silently reject the whole band at Z=384. Accessory kernels therefore
    // keep their ET context in the existing per-SM device scratch; this assert
    // protects the APP+C2V budget itself from future growth. Fail at compile
    // time rather than making configurations disappear from dispatch.
    static_assert((COMPACT_APP_NODES + WINDOW_MAX_WORDS + EXT_SHARED_WORDS) *
                  384 * static_cast<int>(sizeof(word_t)) <= 99 * 1024,
                  "BG1 APP+C2V layout exceeds GB203 opt-in shmem -- this band "
                  "will silently stop being selectable at every p");
    // Same proof for the LOWZ variant, which adds A204_DEEP_PLANES columns. Its
    // worst case is the largest lifting below the boundary (240), NOT 384: the
    // two variants are mutually exclusive by Z. Fail at compile time here too,
    // for the same reason -- overrunning the budget has no runtime diagnostic,
    // can_decode_config() just starts returning false.
    static_assert((COMPACT_APP_NODES + WINDOW_MAX_WORDS + EXT_SHARED_WORDS +
                   A204_DEEP_PLANES) * 240 * static_cast<int>(sizeof(word_t)) <= 99 * 1024,
                  "BG1 APP+C2V+deep-plane layout exceeds GB203 opt-in shmem at the "
                  "largest LOWZ lifting -- the low-Z half of the band would go "
                  "silently undecodable");

    //------------------------------------------------------------------
    // a204_z_supported()
    // Supported lifting sizes for the transport-block interface. Tied to A204_RUNTIME_Z_ADDR
    // because the addressing and the shared-memory strides must agree: with
    // compile-time-384 addressing this kernel is only correct at Z=384.
    //
    // Legality is DERIVED from nr_is_lifting() rather than hand-listed -- see
    // the note at its definition for why no arithmetic shorthand substitutes.
    //
    // a204_use_smid_slice() selects per-CTA shared memory or per-SM global
    // scratch for the extension-column APP buffers. See A204_SMID_Z_MIN.
    bool a204_z_supported(int Z)
    {
#if A204_RUNTIME_Z_ADDR
        return ldpc2::nr_lifting_in_range(Z, A204_Z_MIN, A204_Z_MAX);
#else
        return (Z == A204_Z_MAX);
#endif
    }

    //------------------------------------------------------------------
    // get_shmem_required()
    // Calculates the sum of the APP and C2V data storage.
    int get_shmem_required(int BG,
                           int num_parity_nodes,
                           int Z)
    {
        // BG1 only: can_decode_config() rejects BG != 1 before any caller
        // reaches here, and the BG2 kernels this decoder used to compile were
        // unreachable for the same reason.
        (void)BG;
        const int base = get_app_c2v_shmem<1>(num_parity_nodes, Z);
        // LOWZ appends the extension-column APP buffers; a204_ext_plane_bytes() is zero on
        // the %smid variant and at p <= 38 on either, and the base is then
        // returned unchanged -- so every configuration that does not have
        // planes asks for bit-for-bit the shared memory it asked for before.
        const int planes = a204_ext_plane_bytes<1>(num_parity_nodes, Z);
        return (0 == planes) ? base
                             : (a204_ext_plane_offset<1>(num_parity_nodes, Z) + planes);
    }

    uint32_t get_launch_shmem_required(const cuphyLDPCDecodeConfigDesc_t& config)
    {
        const uint32_t base = static_cast<uint32_t>(
            get_shmem_required(config.BG, config.num_parity_nodes, config.Z));
        // LOWZ keeps ET in per-CTA shared memory after its extension-column APP buffers. High-Z
        // keeps ET in per-SM scratch because Z=384 has no shared-memory slack.
        return a204_use_smid_slice(config.Z) ? base :
            ldpc2::shmem_size_for_accessory_kernel<ldpc_et_context_x2_t>(
                base, config.flags);
    }
#if LDPC_DECODE_USE_TB_SCAN
    //------------------------------------------------------------------
    // get_token_addr()
    // Returns the address of the tb_token value used to store information
    // about the specific codeword being processed by a CTA when the
    // transport block interface is used. The token is assumed to reside
    // immediately after the APP and C2V memory.
    template <int BG>
    __device__
    tb_token* get_token_addr(int num_parity_nodes, int Z, char* smem)
    {
        if constexpr(BG == 1)
        {
            return reinterpret_cast<tb_token*>(smem +
                get_app_c2v_shmem<BG>(num_parity_nodes, Z) - Z * sizeof(word_t));
        }
        else
        {
            return reinterpret_cast<tb_token*>(smem + get_app_c2v_shmem<BG>(num_parity_nodes, Z));
        }
    }
    template <int BG>
    __device__
    tb_token* get_token_addr(const cuphyLDPCDecodeDesc_t& decodeDesc,
                             char* smem)
    {
        return get_token_addr<BG>(decodeDesc.config.num_parity_nodes,
                                  decodeDesc.config.Z,
                                  smem);
    }
#endif // if LDPC_DECODE_USE_TB_SCAN
} // namespace


////////////////////////////////////////////////////////////////////////
// bg1_bg1_z32up_bp_gmext_x2_tb_body()
// Shared body for the BG1 transport-block kernels.
namespace
{
template <bool ENABLE_ACCESSORY_FEATURES,
          bool PUNCTURED_ROWS,
          bool LOWZ, bool MIXED = false, bool MIXED_Z = false>
__device__ __forceinline__
void bg1_bg1_z32up_bp_gmext_x2_tb_body(const cuphyLDPCDecodeDesc_t& decodeDesc, const app_loc_t<1>::bg_desc_t& bgdesc, void* scratch)
{
    // Shared memory is allocated dynamically
    extern __shared__ char smem[];

    //------------------------------------------------------------------
    // Kernel configuration template
    typedef ldpc2_bg1_z32up_bp_gmext_x2_kernel_config<1, // BG
                                        cuphyLDPCDecodeConfigDesc_t,
                                        PUNCTURED_ROWS ? PUNCTURED_ROW_MIN_P : BG1_MIN_P,
                                        PUNCTURED_ROWS ? PUNCTURED_ROW_MAX_P : max_num_parity<1>::value,
                                        PUNCTURED_ROWS,
                                        LOWZ, MIXED_Z, MIXED> kernel_config_t;
#if !LDPC_DECODE_USE_TB_SCAN
    //------------------------------------------------------------------
    // Load LLR data from global to shared memory
    kernel_config_t::llr_loader_t::load_sync(smem, decodeDesc, blockIdx.x);
    //------------------------------------------------------------------
    // Pre-compute output params before iterations so the compiler can
    // release the large decodeDesc (TB arrays) during the decode loop.
    ldpc_dec_output_params<__half2> hard_out_params(decodeDesc);
    ldpc_dec_soft_output_params<__half2> soft_out_params(decodeDesc);
#else
    tb_token tok;
    cuphyLDPCDecodeConfigDesc_t mixed_config;
    if constexpr(MIXED)
    {
        tok = ldpc2::mixed_pair_token(decodeDesc);
        mixed_config = decodeDesc.config;
        mixed_config.num_parity_nodes = static_cast<int16_t>(decodeDesc.tb_config[tb_from_token(tok)].num_parity_nodes);
        mixed_config.Z = static_cast<int16_t>(decodeDesc.tb_config[tb_from_token(tok)].Z);
    }
    else tok = bg1_z32up_bp_gmext_x2_find_token<2, LOWZ>(decodeDesc, blockIdx.x);
    ldpc_dec_loader_params<__half2> loader_params(smem, decodeDesc, loader_token(tok));
    // v1: the fixed 66-word shmem block stages at most 66 columns
    // (22+p <= 66 <=> p <= 44). For p=45/46 stage only columns 0..65;
    // rows 44/45's ext columns (66/67) are captured from gmem below.
    if constexpr(MIXED)
    {
        loader_params.num_cw_elements = min(22 + mixed_config.num_parity_nodes, COMPACT_APP_NODES2_STAGE) * mixed_config.Z;
    }
    else if(decodeDesc.config.num_parity_nodes > 44)
    {
        loader_params.num_cw_elements = COMPACT_APP_NODES2_STAGE * A204_ZSTRIDE;
    }
    kernel_config_t::llr_loader_t::load_sync(loader_params);
    ldpc_dec_output_params<__half2> hard_out_params(decodeDesc, output_token(tok));
    ldpc_dec_soft_output_params<__half2> soft_out_params(decodeDesc, output_token(tok));
#endif
    if constexpr(MIXED_Z)
    {
        if(threadIdx.x >= static_cast<unsigned>(mixed_config.Z)) return;
    }
    // Evaluated at RUNTIME on purpose, in the _core kernel too. The dispatcher never
    // sends CUPHY_LDPC_DECODE_WRITE_SOFT_OUTPUTS to the lean kernel (the flag is in
    // LDPC_ACCESSORY_FEATURE_FLAGS), so the branch is never taken there, but keeping
    // the writer and soft_out_params reachable measurably lowers the lean kernel's
    // STACK frame and spill traffic. Do not fold this through
    // accessory_flag_enabled<> again without re-measuring (see GT-12935).
    const bool write_soft = (0 != (decodeDesc.config.flags & CUPHY_LDPC_DECODE_WRITE_SOFT_OUTPUTS));
    cuphyLDPCDecodeConfigDesc_t config = decodeDesc.config;
    if constexpr(MIXED) config = mixed_config;
    if constexpr(MIXED_Z)
    {
        hard_out_params.num_cw_bits = config.Kb * config.Z;
        hard_out_params.out_words_per_cw = (hard_out_params.num_cw_bits + 31) / 32;
    }
#if LDPC_MICRO_PACK_ARGMIN
    // E5M5 norm compensation: the
    // packed-argmin scan truncates magnitudes toward zero; scale the norm
    // up to cancel the bias. In-kernel so it is idempotent across the
    // TB/graph-capture launch paths. 1.006 retained (= bg1_z32up_bp_shwin_x2's core-only
    // optimum). This band's llr-sweep optimum is 1.004 (2026-07-11: 1.000
    // -> 0/10, 1.002 -> 5/10, 1.004 -> 10/10 worst pkerr 0.048, 1.006 ->
    // 9/10 with only p41 in the marginal-pkerr class at 0.064, 1.008 ->
    // 7/10, 1.010+ collapses), but the two criteria DIVERGE here: at
    // 1.004 TB BLER degrades +11..15% at every recorded 10% point, while
    // at 1.006 it sits ~+3% off a40 parity. BLER (the production metric)
    // wins the tie; 1.006 is not a BLER-harvest retune above the llr
    // optimum, it is the family constant. bg1_z32up_bp_shwin_x2's original note:
    // --llr_check pkerr sweep (1.0127 and 1.016 over-compensate; 12/12 TV
    // PASS at 1.006, worst pkerr 0.046).
    //
    // ANTI-PATTERN -- do not retune this constant to harvest BLER.
    // Lowering or removing it makes the four degree-19 core rows run at an
    // effectively LOWER min-sum norm than the box-plus rows, which
    // measurably improves TB BLER (up to 2-3.7x at the 10%/1% operating
    // points) -- but it silently breaks --llr_check (the per-iteration APP
    // trajectory drifts from the MATLAB reference by a compounding bias)
    // and smuggles in an unreviewed degree-dependent-normalization design
    // change. This constant exists ONLY to cancel E5M5's truncation bias
    // so --llr_check stays valid. If degree-dependent normalization is
    // wanted, propose it as its own explicit, separately reviewed knob --
    // never by adjusting this constant.
    config.norm.f16x2 = __hmul2(config.norm.f16x2, __float2half2_rn(1.006f));
#endif

    //------------------------------------------------------------------
    // LOWZ keeps ET after its per-CTA shared-memory plane block. High-Z keeps
    // ET in per-SM scratch because the Z=384 APP+C2V layout has no slack.
    ldpc_et_context_x2_t* et_ctx;
    char* a204_slice = nullptr;
    if constexpr(LOWZ)
    {
        const int planes = a204_ext_plane_bytes<1>(config.num_parity_nodes, config.Z);
        const uint32_t size_before_et = static_cast<uint32_t>(
            (0 == planes) ? get_app_c2v_shmem<1>(config.num_parity_nodes, config.Z)
                          : (a204_ext_plane_offset<1>(config.num_parity_nodes, config.Z) +
                             planes));
        et_ctx = ldpc2::get_et_ctx_ptr<ldpc_et_context_x2_t>(smem, size_before_et);
    }
    else
    {
        unsigned int a204_smid;
        asm("mov.u32 %0, %%smid;" : "=r"(a204_smid));
        a204_slice = static_cast<char*>(scratch) +
            static_cast<size_t>(a204_smid) * A204_SLICE_BYTES;
        et_ctx = reinterpret_cast<ldpc_et_context_x2_t*>(
            a204_slice + A204_ET_CONTEXT_OFFSET);
    }
    ldpc2::early_term_initialize_if_enabled<
        ENABLE_ACCESSORY_FEATURES,
        ldpc2::et_crc_traits<typename kernel_config_t::app_buf_t>::cw_per_cta>(
            et_ctx, decodeDesc, blockIdx.x);

    //------------------------------------------------------------------
    // Perform iterations
#if LDPC_DECODE_USE_TB_SCAN
    // Locate this CTA's extension-column APP buffers and initialize them
    // BEFORE sched construction (whose window init clobbers the staged shmem
    // columns). Rows EXT_DEEP_FIRST..43 copy from the already-staged shmem
    // image; rows 44/45 (cols 66/67, never staged) transform from gmem (p>=45).
    //
    // LOWZ: a per-CTA block inside this CTA's own dynamic shared allocation.
    // Privacy is structural -- there is no sharing to reason about, and no
    // scratch is touched at all.
    //
    // Otherwise: the %smid-recycled device slice. Race-free only because one
    // CTA is resident per SM at these liftings, which the shared-memory budget
    // forces (see A204_SMID_Z_MIN); the working set is then bounded to
    // A204_SMID_SLOTS slices and stays L2-resident.
    word_t* a204_slice_lane;
    if constexpr(LOWZ)
    {
        a204_slice_lane =
            reinterpret_cast<word_t*>(smem + a204_ext_plane_offset<1>(config.num_parity_nodes,
                                                                      config.Z)) +
            threadIdx.x;
    }
    else
    {
        a204_slice_lane = reinterpret_cast<word_t*>(a204_slice) + threadIdx.x;
    }
    if constexpr(MIXED && !LOWZ)
    {
        // Initialize the two unused look-ahead rows once, outside the iterations.
        for(int row = max(static_cast<int>(config.num_parity_nodes), EXT_DEEP_FIRST);
            row < min(config.num_parity_nodes + 2, EXT_END); ++row)
            a204_slice_lane[(row - EXT_DEEP_FIRST) * A204_EXT_STRIDE].u32 = 0;
    }
    // Must match the cache's EXT_PLANE_STRIDE(): staging and consumption index
    // the same block.
    const int a204_ext_stride = LOWZ ? (MIXED_Z ? config.Z : A204_ZSTRIDE) : A204_EXT_STRIDE;
    {
        const word_t* staged_app = reinterpret_cast<const word_t*>(smem);
        const int     last_row   = (config.num_parity_nodes < EXT_END ?
                                    config.num_parity_nodes : EXT_END) - 1;
        #pragma unroll
        for(int row = EXT_DEEP_FIRST; row < EXT_SHM_CAPTURE_END; ++row)
        {
            if(row <= last_row)
            {
                a204_slice_lane[(row - EXT_DEEP_FIRST) * a204_ext_stride] =
                    staged_app[(22 + row) * (MIXED_Z ? config.Z : A204_ZSTRIDE) + threadIdx.x];
            }
        }
        if(config.num_parity_nodes > 44)
        {
            const __half* dsrc0 = static_cast<const __half*>(loader_params.src_gmem);
            const __half* dsrc1 = dsrc0 + loader_params.src_stride_elements;
            const bool    dpair = (loader_params.max_cta_cw_index > 0);
            const __half2 dclmp = __float2half2_rn(loader_params.clamp_value);
            #pragma unroll
            for(int row = EXT_SHM_CAPTURE_END; row < EXT_END; ++row)
            {
                if(row <= last_row)
                {
                    const int e = (22 + row) * (MIXED_Z ? config.Z : A204_ZSTRIDE) + static_cast<int>(threadIdx.x);
                    const __half v0 = dsrc0[e];
                    const __half v1 = dpair ? dsrc1[e] : v0;
                    word_t w;
                    w.f16x2 = clamp_signed(__halves2half2(v0, v1), dclmp);
                    a204_slice_lane[(row - EXT_DEEP_FIRST) * a204_ext_stride] = w;
                }
            }
        }
    }
#endif
    typename kernel_config_t::sched_t sched(smem,
                                   config,
                                   bgdesc,
                                   static_cast<int>(__cvta_generic_to_shared(smem)),
                                   threadIdx.x);
#if LDPC_DECODE_USE_TB_SCAN
    sched.c2v_cache.attach_ext_slice(a204_slice_lane);
#else
#if LDPC_DECODE_USE_TB_SCAN
    if(config.num_parity_nodes > 44)
    {
        const __half* v1_src0 = static_cast<const __half*>(loader_params.src_gmem);
        const __half* v1_src1 = v1_src0 + loader_params.src_stride_elements;
        sched.c2v_cache.capture_deep_ext_gmem(v1_src0,
                                              v1_src1,
                                              (loader_params.max_cta_cw_index > 0),
                                              __float2half2_rn(loader_params.clamp_value),
                                              config.num_parity_nodes);
    }
#endif
#endif
    int32_t iter = 0;
    auto crc = ldpc2::et_crc_traits<typename kernel_config_t::app_buf_t>::failure;
    auto prev_packed_word = ldpc2::et_crc_traits<typename kernel_config_t::app_buf_t>::prev_init;
    while(iter < config.max_iterations)
    {
        sched.do_iteration();
#if LDPC_DECODE_USE_TB_SCAN
#endif
        ++iter;

        if(ldpc2::accessory_flag_enabled<ENABLE_ACCESSORY_FEATURES>(
               decodeDesc.config.flags, CUPHY_LDPC_DECODE_EARLY_TERM))
        {
            crc = ldpc2::should_terminate_early_crc<kernel_config_t::BG>(
                decodeDesc,
                blockIdx.x,
                reinterpret_cast<const typename kernel_config_t::app_buf_t*>(smem),
                et_ctx,
                iter - 1,
                prev_packed_word);
            if(crc == 0) break;
        }
    }

    //------------------------------------------------------------------
    // Write hard output based on APP values. The all-warps single-pass
    // ballot-transpose writer needs out_words_per_cw == WORDS_PER_WARP *
    // (blockDim.x/32), which holds at every lifting with Z % 32 == 0: Kb=22
    // gives (22*Z+31)/32 = 22*(Z/32) output words, spread as 22 words/warp x
    // (Z/32) warps when blockDim.x == Z, so the per-warp word count is
    // Z-invariant and stays a template argument. Other supported lifting sizes,
    // where blockDim == Z leaves a short final warp, use the remainder-aware writer.
    // The branch is CTA-uniform and runs once, after the last iteration; the
    // %smid variant serves only multiples of 32 and does not compile it.
    const auto* app_out = reinterpret_cast<const typename kernel_config_t::app_buf_t*>(smem);
    if constexpr(!LOWZ)
    {
        ldpc_dec_output_x2_all_warps<22>(hard_out_params, app_out);
    }
    else if(0 == ((MIXED_Z ? config.Z : static_cast<int>(blockDim.x)) & 31))
    {
        ldpc_dec_output_x2_all_warps<22>(hard_out_params, app_out);
    }
    else
    {
        ldpc_dec_output_x2_remainder(hard_out_params, app_out, MIXED_Z ? config.Z / 32 : static_cast<int>(blockDim.x) / 32);
    }
    //------------------------------------------------------------------
    // Write CRC result if early termination enabled
    if(ldpc2::accessory_flag_enabled<ENABLE_ACCESSORY_FEATURES>(
           decodeDesc.config.flags, CUPHY_LDPC_DECODE_EARLY_TERM))
    {
        ldpc2::ldpc_dec_crc_output(decodeDesc, blockIdx.x, crc);
    }
    //------------------------------------------------------------------
    // Write iteration count if requested
    if(ldpc2::accessory_flag_enabled<ENABLE_ACCESSORY_FEATURES>(
           decodeDesc.config.flags, CUPHY_LDPC_DECODE_WRITE_ITER_COUNT))
    {
        ldpc2::ldpc_dec_iter_output<typename kernel_config_t::app_buf_t>(
            decodeDesc, blockIdx.x, iter);
    }
    //------------------------------------------------------------------
    // Write soft outputs if the caller requested
    if(write_soft)
    {
        ldpc_dec_soft_output(soft_out_params, reinterpret_cast<const typename kernel_config_t::app_buf_t*>(smem));
    }
}
} // namespace

////////////////////////////////////////////////////////////////////////
// High-Z transport-block kernels. The unsuffixed symbol is the accessory
// kernel; the _core kernel is selected when no accessory flags are set.
extern "C"
__global__ __launch_bounds__(MAX_THREADS_PER_CTA, MIN_CTA_PER_SM)
void ldpc2_BG1_z32up_bp_gmext_x2_tb(cuphyLDPCDecodeDesc_t decodeDesc, app_loc_t<1>::bg_desc_t bgdesc, void* scratch)
{
    bg1_bg1_z32up_bp_gmext_x2_tb_body<true, false, false>(decodeDesc, bgdesc, scratch);
}

extern "C"
__global__ __launch_bounds__(MAX_THREADS_PER_CTA, MIN_CTA_PER_SM)
void ldpc2_BG1_z32up_bp_gmext_x2_tb_core(cuphyLDPCDecodeDesc_t decodeDesc, app_loc_t<1>::bg_desc_t bgdesc, void* scratch)
{
    bg1_bg1_z32up_bp_gmext_x2_tb_body<false, false, false>(decodeDesc, bgdesc, scratch);
}

#if A204_RUNTIME_Z_ADDR
////////////////////////////////////////////////////////////////////////
// Low-Z transport-block kernels. Extension-column APP buffers and ET context use
// per-CTA shared memory; global-memory scratch remains unused.
extern "C"
__global__ __launch_bounds__(MAX_THREADS_PER_CTA, MIN_CTA_PER_SM)
void ldpc2_BG1_z32up_bp_gmext_x2_tb_lowz(cuphyLDPCDecodeDesc_t decodeDesc, app_loc_t<1>::bg_desc_t bgdesc, void* scratch)
{
    bg1_bg1_z32up_bp_gmext_x2_tb_body<true, false, true>(decodeDesc, bgdesc, scratch);
}

extern "C"
__global__ __launch_bounds__(MAX_THREADS_PER_CTA, MIN_CTA_PER_SM)
void ldpc2_BG1_z32up_bp_gmext_x2_tb_lowz_core(cuphyLDPCDecodeDesc_t decodeDesc, app_loc_t<1>::bg_desc_t bgdesc, void* scratch)
{
    bg1_bg1_z32up_bp_gmext_x2_tb_body<false, false, true>(decodeDesc, bgdesc, scratch);
}
#endif

////////////////////////////////////////////////////////////////////////
// RV0+RV2 row-hole kernel (CUPHY_LDPC_DECODE_PUNCTURED_ROW_HOLE). One kernel
// for every hole start: rows [punctured_row_start, 13) are skipped by a
// runtime test in ldpc_schedule_dynamic_desc_punctured_rows, and p is
// runtime over [PUNCTURED_ROW_MIN_P, PUNCTURED_ROW_MAX_P].
// It is an accessory kernel by construction (the hole flag is in
// LDPC_ACCESSORY_FEATURE_FLAGS), so there is no _core kernel. There is also no
// low-Z variant: the hole is gated to high Z, where the ET context lives in
// the %smid scratch, and its use case (RV0+RV2 at Z=384) never needs low Z.
extern "C"
__global__ __launch_bounds__(MAX_THREADS_PER_CTA, MIN_CTA_PER_SM)
void ldpc2_BG1_z32up_bp_gmext_x2_tb_punctured_rows(cuphyLDPCDecodeDesc_t decodeDesc, app_loc_t<1>::bg_desc_t bgdesc, void* scratch)
{
    bg1_bg1_z32up_bp_gmext_x2_tb_body<true, true, false>(decodeDesc, bgdesc, scratch);
}
extern "C" __global__ __launch_bounds__(MAX_THREADS_PER_CTA, MIN_CTA_PER_SM)
void ldpc2_BG1_a204_mixed_p(const __grid_constant__ cuphyLDPCDecodeDesc_t desc, app_loc_t<1>::bg_desc_t bg, void* scratch)
{
    bg1_bg1_z32up_bp_gmext_x2_tb_body<false, false, false, true, false>(desc, bg, scratch);
}

extern "C" __global__ __launch_bounds__(MAX_THREADS_PER_CTA, MIN_CTA_PER_SM)
void ldpc2_BG1_a204_mixed_pz(const __grid_constant__ cuphyLDPCDecodeDesc_t desc, const __grid_constant__ ldpc2::mixed_pz_parameters geometry, void* scratch)
{
    const int tb = ldpc2::mixed_tb(desc);
    bg1_bg1_z32up_bp_gmext_x2_tb_body<false, false, false, true, true>(desc, geometry.bg[geometry.bg_index[tb]], scratch);
}

extern "C" __global__ __launch_bounds__(MAX_THREADS_PER_CTA, MIN_CTA_PER_SM)
void ldpc2_BG1_a204_mixed_p_lowz(const __grid_constant__ cuphyLDPCDecodeDesc_t desc, app_loc_t<1>::bg_desc_t bg, void* scratch)
{
    bg1_bg1_z32up_bp_gmext_x2_tb_body<false, false, true, true, false>(desc, bg, scratch);
}

extern "C" __global__ __launch_bounds__(MAX_THREADS_PER_CTA, MIN_CTA_PER_SM)
void ldpc2_BG1_a204_mixed_pz_lowz(const __grid_constant__ cuphyLDPCDecodeDesc_t desc, const __grid_constant__ ldpc2::mixed_pz_parameters geometry, void* scratch)
{
    const int tb = ldpc2::mixed_tb(desc);
    bg1_bg1_z32up_bp_gmext_x2_tb_body<false, false, true, true, true>(desc, geometry.bg[geometry.bg_index[tb]], scratch);
}


namespace ldpc2
{


////////////////////////////////////////////////////////////////////////
// bg1_z32up_bp_gmext_x2::decode_tb()
cuphyStatus_t bg1_z32up_bp_gmext_x2::decode_tb(ldpc::decoder&               dec,
                                 const cuphyLDPCDecodeDesc_t& decodeDesc,
                                 cudaStream_t                 strm)
{
    DEBUG_PRINTF("ldpc2::bg1_z32up_bp_gmext_x2::decode_tb()\n");

    cuphyStatus_t s = CUPHY_STATUS_NOT_SUPPORTED;
    //------------------------------------------------------------------
    // Make sure that at least the first output pointer is non-NULL if
    // writing soft outputs is requested.
    assert((0 == (decodeDesc.config.flags & CUPHY_LDPC_DECODE_WRITE_SOFT_OUTPUTS)) ||
           (decodeDesc.llr_output[0].addr));
    //------------------------------------------------------------------
    if(can_decode_config(dec, decodeDesc.config))
    {
        // We need to be mindful of the blockDim not being a multiple of 32.
        // The hard decision output writes 32-bit words. We may need to
        // revisit the output function to allow us to truncate the threads
        // that write to the next lowest multiple of 32, but that  may also
        // mean that we need to then have the output function LOOP.
        //dim3 blkDim(((config.Z + 31) / 32) * 32);
        dim3 blkDim(decodeDesc.config.Z);

        //------------------------------------------------------------------
        // Launch a CTA for each codeword pair. Note that the number of CTAs
        // may be more than the total number of codewords divided by 2 -
        // there may be transport blocks with odd numbers of codewords.
        dim3 grdDim(ldpc::decoder::get_total_num_codeword_pairs(decodeDesc));

        //------------------------------------------------------------------
        // Determine the dynamic amount of shared memory
        const uint32_t SHMEM_SIZE = get_launch_shmem_required(decodeDesc.config);
        switch(decodeDesc.config.BG)
        {
        case 1:
            {
                //------------------------------------------------------------------
                // Retrieve the base graph descriptor
                const app_loc_t<1>::bg_desc_t* bgdesc = app_loc_t<1>::get_bg_desc(decodeDesc.config.Z);
                if(!bgdesc) break;
                //------------------------------------------------------------------
                // Select the storage layout, then the kernel with or without optional features.
                // The row-hole kernel is high-Z only and reads its hole start
                // at runtime.
                if(a204_use_smid_slice(decodeDesc.config.Z))
                {
                    const bool skip_punctured_rows =
                        0 != (decodeDesc.config.flags &
                              CUPHY_LDPC_DECODE_PUNCTURED_ROW_HOLE);
                    if(skip_punctured_rows)
                    {
                        DEBUG_PRINT_FUNC_MAX_BLOCKS(
                            ldpc2_BG1_z32up_bp_gmext_x2_tb_punctured_rows,
                            blkDim, SHMEM_SIZE);
                        s = launch_kernel_driver(
                            ldpc2_BG1_z32up_bp_gmext_x2_tb_punctured_rows,
                            grdDim, blkDim, SHMEM_SIZE, strm,
                            decodeDesc, *bgdesc, m_scratch_d);
                    }
                    else if(use_accessory_kernel(decodeDesc.config.flags))
                    {
                        DEBUG_PRINT_FUNC_MAX_BLOCKS(
                            ldpc2_BG1_z32up_bp_gmext_x2_tb, blkDim, SHMEM_SIZE);
                        s = launch_kernel_driver(
                            ldpc2_BG1_z32up_bp_gmext_x2_tb,
                            grdDim, blkDim, SHMEM_SIZE, strm,
                            decodeDesc, *bgdesc, m_scratch_d);
                    }
                    else
                    {
                        DEBUG_PRINT_FUNC_MAX_BLOCKS(
                            ldpc2_BG1_z32up_bp_gmext_x2_tb_core,
                            blkDim, SHMEM_SIZE);
                        s = launch_kernel_driver(
                            ldpc2_BG1_z32up_bp_gmext_x2_tb_core,
                            grdDim, blkDim, SHMEM_SIZE, strm,
                            decodeDesc, *bgdesc, m_scratch_d);
                    }
                }
#if A204_RUNTIME_Z_ADDR
                else if(use_accessory_kernel(decodeDesc.config.flags))
                {
                    DEBUG_PRINT_FUNC_MAX_BLOCKS(
                        ldpc2_BG1_z32up_bp_gmext_x2_tb_lowz,
                        blkDim, SHMEM_SIZE);
                    s = launch_kernel_driver(
                        ldpc2_BG1_z32up_bp_gmext_x2_tb_lowz,
                        grdDim, blkDim, SHMEM_SIZE, strm,
                        decodeDesc, *bgdesc, nullptr);
                }
                else
                {
                    DEBUG_PRINT_FUNC_MAX_BLOCKS(
                        ldpc2_BG1_z32up_bp_gmext_x2_tb_lowz_core,
                        blkDim, SHMEM_SIZE);
                    s = launch_kernel_driver(
                        ldpc2_BG1_z32up_bp_gmext_x2_tb_lowz_core,
                        grdDim, blkDim, SHMEM_SIZE, strm,
                        decodeDesc, *bgdesc, nullptr);
                }
#endif
            }
            break;
        default:
            break;
        }
    }
    return LDPC_DEBUG_SYNC(s);
}
////////////////////////////////////////////////////////////////////////
// bg1_z32up_bp_gmext_x2::get_workspace_size()
std::pair<bool, size_t> bg1_z32up_bp_gmext_x2::get_workspace_size(const ldpc::decoder&               dec,
                                                    const cuphyLDPCDecodeConfigDesc_t& config,
                                                    int                                num_cw)
{
    return std::pair<bool, size_t>(true, 0);
}

////////////////////////////////////////////////////////////////////////
// bg1_z32up_bp_gmext_x2::bg1_z32up_bp_gmext_x2()
bg1_z32up_bp_gmext_x2::bg1_z32up_bp_gmext_x2(ldpc::decoder& dec)
{
    //------------------------------------------------------------------
    // Determine the maximum amount of shared memory that could be used
    // by a kernel
    const int MAX_BG1_SHMEM_SIZE = get_shmem_required(1,                             // BG
                                                      max_num_parity<1>::value,      // max parity nodes
                                                      CUPHY_LDPC_MAX_LIFTING_SIZE); // lifting size  // lifting size
    //------------------------------------------------------------------
    // Maximum shared memory supported by the device
    const int MAX_SHMEM = dec.max_shmem_per_block_optin();

    //------------------------------------------------------------------
    // For each kernel, set the maximum dynamic shared memory size
    typedef std::pair<const void*, int> func_attr_t;
    std::array<func_attr_t,
#if A204_RUNTIME_Z_ADDR
               8
#else
               6
#endif
               + 1> func_attrs =
    {
#if A204_RUNTIME_Z_ADDR
        func_attr_t((const void*)ldpc2_BG1_z32up_bp_gmext_x2_tb_lowz,
                    std::min(MAX_BG1_SHMEM_SIZE, MAX_SHMEM)),
        func_attr_t((const void*)ldpc2_BG1_z32up_bp_gmext_x2_tb_lowz_core,
                    std::min(MAX_BG1_SHMEM_SIZE, MAX_SHMEM)),
#endif
        func_attr_t((const void*)ldpc2_BG1_z32up_bp_gmext_x2_tb,
                    std::min(MAX_BG1_SHMEM_SIZE, MAX_SHMEM)),
        func_attr_t((const void*)ldpc2_BG1_z32up_bp_gmext_x2_tb_core,
                    std::min(MAX_BG1_SHMEM_SIZE, MAX_SHMEM)),
        func_attr_t((const void*)ldpc2_BG1_z32up_bp_gmext_x2_tb_punctured_rows,
                    std::min(MAX_BG1_SHMEM_SIZE, MAX_SHMEM)),
        func_attr_t((const void*)ldpc2_BG1_a204_mixed_p, std::min(MAX_BG1_SHMEM_SIZE, MAX_SHMEM)),
        func_attr_t((const void*)ldpc2_BG1_a204_mixed_p_lowz, std::min(MAX_BG1_SHMEM_SIZE, MAX_SHMEM)),
        func_attr_t((const void*)ldpc2_BG1_a204_mixed_pz, std::min(MAX_BG1_SHMEM_SIZE, MAX_SHMEM)),
        func_attr_t((const void*)ldpc2_BG1_a204_mixed_pz_lowz, std::min(MAX_BG1_SHMEM_SIZE, MAX_SHMEM)),
    };
    for(func_attr_t f_a : func_attrs)
    {
        ldpc::set_max_dynamic_shmem(f_a.first, f_a.second);
    }
    //------------------------------------------------------------------
    DEBUG_PRINT_FUNC_ATTRIBUTES(ldpc2_BG1_z32up_bp_gmext_x2_tb);
    DEBUG_PRINT_FUNC_ATTRIBUTES(ldpc2_BG1_z32up_bp_gmext_x2_tb_core);
    DEBUG_PRINT_FUNC_ATTRIBUTES(ldpc2_BG1_z32up_bp_gmext_x2_tb_punctured_rows);
#if A204_RUNTIME_Z_ADDR
    DEBUG_PRINT_FUNC_ATTRIBUTES(ldpc2_BG1_z32up_bp_gmext_x2_tb_lowz);
    DEBUG_PRINT_FUNC_ATTRIBUTES(ldpc2_BG1_z32up_bp_gmext_x2_tb_lowz_core);
#endif
    //------------------------------------------------------------------
    // Allocate scratch once, before slot setup. Each %smid slice is safe
    // only with one resident CTA, for every high-Z kernel that can use it.
    // Shared memory is smallest at Z=256 and does not depend on p.
    bool scratch_safe = dec.sm_count() <= A204_SMID_SLOTS;
    if(!scratch_safe)
    {
        NVLOGW_FMT(NVLOG_PUSCH, "ALGO 204 high-Z scratch disabled: {} SMs exceed {} slots",
                   dec.sm_count(), A204_SMID_SLOTS);
    }
    for(const auto& kernel : {
            std::pair<const void*, const char*>{(const void*)ldpc2_BG1_z32up_bp_gmext_x2_tb, "with optional features"},
            {(const void*)ldpc2_BG1_z32up_bp_gmext_x2_tb_core, "without optional features"},
            {(const void*)ldpc2_BG1_z32up_bp_gmext_x2_tb_punctured_rows, "punctured-row"}})
    {
        cudaFunction_t function = nullptr;
        cudaError_t e = cudaGetFuncBySymbol(&function, kernel.first);
        if(cudaSuccess != e)
        {
            throw cuphy_i::cuda_exception(e);
        }
        int ctas_per_sm = 0;
        CUresult result = cuOccupancyMaxActiveBlocksPerMultiprocessor(
            &ctas_per_sm, static_cast<CUfunction>(function), A204_SMID_Z_MIN,
            get_shmem_required(1, max_num_parity<1>::value, A204_SMID_Z_MIN));
        if(CUDA_SUCCESS != result)
        {
            throw cuphy_i::cu_exception(result);
        }
        if(scratch_safe && (1 != ctas_per_sm))
        {
            NVLOGW_FMT(NVLOG_PUSCH, "ALGO 204 high-Z scratch disabled: kernel {} permits {} CTAs/SM, requires 1",
                       kernel.second, ctas_per_sm);
        }
        scratch_safe = scratch_safe && (1 == ctas_per_sm);
    }
    if(scratch_safe)
    {
        CUdeviceptr scratch = 0;
        CUresult result = cuMemAlloc(&scratch, static_cast<size_t>(A204_SMID_SLOTS) * A204_SLICE_BYTES);
        if(CUDA_SUCCESS == result)
        {
            m_scratch_d = reinterpret_cast<void*>(scratch);
        }
        else if(CUDA_ERROR_OUT_OF_MEMORY == result)
        {
            NVLOGW_FMT(NVLOG_PUSCH, "ALGO 204 high-Z scratch disabled: out of memory allocating {} bytes",
                       static_cast<size_t>(A204_SMID_SLOTS) * A204_SLICE_BYTES);
        }
        else
        {
            throw cuphy_i::cu_exception(result);
        }
    }
}

////////////////////////////////////////////////////////////////////////
// bg1_z32up_bp_gmext_x2::can_decode_config()
bool bg1_z32up_bp_gmext_x2::can_decode_config(const ldpc::decoder&               dec,
                                const cuphyLDPCDecodeConfigDesc_t& cfg)
{
    // Band gate: BG1 / p=35..46 / fp16 only (see the band specialization
    // note at the top of this file). The kernel accepts a range of lifting
    // sizes with runtime-Z addressing, otherwise only Z=384.
    // Kb == 22 is a precondition, not a preference: the hard decision writer
    // is ldpc_dec_output_x2_all_warps<22>, and because blockDim == Z its
    // words-per-warp template argument IS Kb. It writes 22 * Z bits whatever
    // cfg.Kb says, so a BG1 descriptor with a smaller Kb would overrun an
    // output buffer the caller sized from it.
    if((1 != cfg.BG)                                    ||
       !a204_z_supported(cfg.Z)                         ||
       (22 != cfg.Kb)                                   ||
       (CUPHY_R_16F != cfg.llr_type)                    ||
       (cfg.num_parity_nodes < 35)                      ||
       (cfg.num_parity_nodes > max_num_parity<1>::value))
    {
        return false;
    }
    const bool skip_punctured_rows =
        0 != (cfg.flags & CUPHY_LDPC_DECODE_PUNCTURED_ROW_HOLE);
    if(skip_punctured_rows &&
       (!a204_use_smid_slice(cfg.Z) ||
        (cfg.num_parity_nodes < PUNCTURED_ROW_MIN_P) ||
        (cfg.num_parity_nodes > PUNCTURED_ROW_MAX_P) ||
        (cfg.punctured_row_start < MIN_PUNCTURED_ROW_START) ||
        (cfg.punctured_row_start > MAX_PUNCTURED_ROW_START) ||
        (cfg.punctured_row_end != PUNCTURED_ROW_END)))
    {
        return false;
    }
    // Calculate required shared memory (APP only in this band) and
    // compare to the device maximum.
    const uint32_t SHMEM_BYTES = get_launch_shmem_required(cfg);
    bool ok = (SHMEM_BYTES <= dec.max_shmem_per_block_optin());
    // The constructor checks SM count and occupancy before allocating scratch.
    // If scratch is unavailable, reject Z >= 256; automatic selection tries
    // another decoder, while explicit ALGO 204 requests are refused. Z < 256
    // stores the extension-column APP values in per-CTA shared memory.
    ok = ok && (!a204_use_smid_slice(cfg.Z) || (nullptr != m_scratch_d));
    return ok;
}

////////////////////////////////////////////////////////////////////////
// bg1_z32up_bp_gmext_x2::get_launch_config()
cuphyStatus_t bg1_z32up_bp_gmext_x2::get_launch_config(const ldpc::decoder&           dec,
                                         cuphyLDPCDecodeLaunchConfig_t& launchConfig)
{
    if(!can_decode_config(dec, launchConfig.decode_desc.config))
    {
        return CUPHY_STATUS_UNSUPPORTED_CONFIG;
    }
    const int Z                = launchConfig.decode_desc.config.Z;
    const int BG               = launchConfig.decode_desc.config.BG;
    const int NUM_PARITY_NODES = launchConfig.decode_desc.config.num_parity_nodes;
    //------------------------------------------------------------------
    // Validate input arguments (band gate: BG1 / p=35..46)
    if((1 != BG)                                        ||
       !a204_z_supported(Z)                             ||
       (NUM_PARITY_NODES < 35)                          ||
       (NUM_PARITY_NODES > max_num_parity<1>::value))
    {
        return CUPHY_STATUS_UNSUPPORTED_CONFIG;
    }
    //------------------------------------------------------------------
    // Set up launch geometry and the kernel function (driver)
    #if CUDART_VERSION >= 11000
    launchConfig.kernel_node_params_driver.blockDimX = Z;
    launchConfig.kernel_node_params_driver.blockDimY = 1;
    launchConfig.kernel_node_params_driver.blockDimZ = 1;

    launchConfig.kernel_node_params_driver.gridDimX = ldpc::decoder::get_total_num_codeword_pairs(launchConfig.decode_desc);
    launchConfig.kernel_node_params_driver.gridDimY = 1;
    launchConfig.kernel_node_params_driver.gridDimZ = 1;

    launchConfig.kernel_node_params_driver.extra          = nullptr;
    launchConfig.kernel_node_params_driver.kernelParams   = launchConfig.kernel_args;

    const uint32_t SHMEM_SIZE =
        get_launch_shmem_required(launchConfig.decode_desc.config);
    launchConfig.kernel_node_params_driver.sharedMemBytes = SHMEM_SIZE;

    cudaFunction_t deviceFunction;
    MemtraceDisableScope md;
    const uint32_t flags = launchConfig.decode_desc.config.flags;
    const bool skip_punctured_rows =
        0 != (flags & CUPHY_LDPC_DECODE_PUNCTURED_ROW_HOLE);
    const void* bg1_kernel = nullptr;
    if(skip_punctured_rows)
    {
        bg1_kernel = reinterpret_cast<const void*>(ldpc2_BG1_z32up_bp_gmext_x2_tb_punctured_rows);
    }
    else
    {
#if A204_RUNTIME_Z_ADDR
        bg1_kernel = a204_use_smid_slice(Z) ?
            LDPC_TB_KERNEL_SYMBOL(ldpc2_BG1_z32up_bp_gmext_x2_tb, flags) :
            LDPC_TB_KERNEL_SYMBOL(ldpc2_BG1_z32up_bp_gmext_x2_tb_lowz, flags);
#else
        bg1_kernel =
            LDPC_TB_KERNEL_SYMBOL(ldpc2_BG1_z32up_bp_gmext_x2_tb, flags);
#endif
    }
    if(nullptr == bg1_kernel)
    {
        return CUPHY_STATUS_UNSUPPORTED_CONFIG;
    }
    cudaError_t e = cudaGetFuncBySymbol(&deviceFunction, bg1_kernel);
    if (e != cudaSuccess)
    {
        return CUPHY_STATUS_INTERNAL_ERROR;
    }
    launchConfig.kernel_node_params_driver.func = static_cast<CUfunction>(deviceFunction);
    #endif
    //------------------------------------------------------------------
    // Set kernel arguments:
    // arg 0: decode descriptor
    launchConfig.kernel_args[0] = &launchConfig.decode_desc;
    // arg 1: base graph descriptor
    if(1 == BG)
    {
        const app_loc_t<1>::bg_desc_t* bgdesc = app_loc_t<1>::get_bg_desc(Z);
        launchConfig.kernel_args[1] = const_cast<void*>(reinterpret_cast<const void*>(bgdesc));
        // arg 2: constructor-allocated per-SM extension-column APP scratch.
        // Z < 256 uses shared memory and ignores this argument; both variants
        // keep the same argument layout.
        launchConfig.kernel_args[2] = &m_scratch_d;
    }
    else
    {
        const app_loc_t<2>::bg_desc_t* bgdesc = app_loc_t<2>::get_bg_desc(Z);
        launchConfig.kernel_args[1] = const_cast<void*>(reinterpret_cast<const void*>(bgdesc));
    }
    return CUPHY_STATUS_SUCCESS;
}

////////////////////////////////////////////////////////////////////////
// bg1_z32up_bp_gmext_x2::~bg1_z32up_bp_gmext_x2()
bg1_z32up_bp_gmext_x2::~bg1_z32up_bp_gmext_x2()
{
    if(nullptr != m_scratch_d)
    {
        cuMemFree(reinterpret_cast<CUdeviceptr>(m_scratch_d));
        m_scratch_d = nullptr;
    }
}

cuphyStatus_t prepare_bg1_algo204_mixed_launch(cuphyLDPCDecoder_t decoder,
                                              mixed_pz_launch_config& mixed, bool mixed_z)
{
    mixed.launch.kernel_node_params_driver = {};
    const auto& desc = mixed.launch.decode_desc;
    if(desc.num_tbs <= 0 || desc.num_tbs > CUPHY_LDPC_DECODE_DESC_MAX_TB)
        return CUPHY_STATUS_INVALID_ARGUMENT;
    const bool low = desc.tb_config[0].Z < A204_SMID_Z_MIN;
    for(int tb = 1; tb < desc.num_tbs; ++tb)
        if((desc.tb_config[tb].Z < A204_SMID_Z_MIN) != low) return CUPHY_STATUS_UNSUPPORTED_CONFIG;
    const auto status = prepare_mixed_band(decoder, mixed, 204, 35, 46, mixed_z,
                                           [](int p, int z) { return get_shmem_required(1, p, z); });
    if(status != CUPHY_STATUS_SUCCESS) return status;
    const void* symbol = mixed_z ? (low ? reinterpret_cast<const void*>(ldpc2_BG1_a204_mixed_pz_lowz) :
                                         reinterpret_cast<const void*>(ldpc2_BG1_a204_mixed_pz)) :
                                  (low ? reinterpret_cast<const void*>(ldpc2_BG1_a204_mixed_p_lowz) :
                                         reinterpret_cast<const void*>(ldpc2_BG1_a204_mixed_p));
    cudaFunction_t function{};
    if(cudaGetFuncBySymbol(&function, symbol) != cudaSuccess)
    {
        mixed.launch.kernel_node_params_driver = {};
        return CUPHY_STATUS_INTERNAL_ERROR;
    }
    auto& params = mixed.launch.kernel_node_params_driver;
    params.func = static_cast<CUfunction>(function);
    if(!low)
    {
        int resident = 0;
        // The original high-Z scratch layout is private only at one CTA per SM.
        if(cuOccupancyMaxActiveBlocksPerMultiprocessor(&resident, params.func, params.blockDimX,
                                                       params.sharedMemBytes) != CUDA_SUCCESS || resident != 1)
        {
            params = {};
            return CUPHY_STATUS_UNSUPPORTED_CONFIG;
        }
    }
    return CUPHY_STATUS_SUCCESS;
}

} // namespace ldpc2
