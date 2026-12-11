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

#ifndef CUPHY_ML_CHEST_MODEL_CHAIN_KERNELS_K78_CUH
#define CUPHY_ML_CHEST_MODEL_CHAIN_KERNELS_K78_CUH

// K78 of the mx2c chain: dec_stages.1.up (K7, FP16 Q-ops), dec_stages.1.swin.blocks.0 (K8, FP8 Q-ops) and dec_stages.2.up.linear
// (PS, FP16) for one group of samples on a 2-CTA cluster (512 threads, 1 CTA / SM).
// ABI: PS1 [B][H/8][64] fp16 (predecessor output); S1 [B][H/8][64] fp16 (skip_norm1 of the concat channels 64..127 applied here);
//      PS2 [B][H/2][32] fp16 consumer-ready rn16(z * PS2.abi_scale), z = clamp(fma(x, enc_mul, enc_add)).
// The layer (K78Layer::forward, one method per model operation):
//   skip_norm1     X = [PS1 | rn16(clamp(fma(S1, s, b)))] -> s2d(4) rows (PS1 coherent after griddepcontrol.wait; S1 rows may be
//                  loaded before it)
//   cg_reduce      k33, 32 groups 16 -> 2 as tap TRIPLES: T[s, e] = rn16(3-step f32 chain), acc = sum_e T ascending,
//                  R = rn16(clamp64(acc + bias)); the two CTAs split the reduce channels, then exchange_reduce sends the own channels
//                  of the peer's rows (one DSMEM bulk copy)
//   cg_geglu_pw    acc = bias + 4 steps; O = rn16(softclamp(c64(v) * gelu_ap(c64(g))))
//   cg_expand      acc = bias + 3 taps (rows r-1, r, r+1, sample-edge replicate) -> U1 = clamp(rn16(acc), +-64) and the hard-pn e4m3
//                  codes of the K8 BlockDense window, then window_pads (the window's replicate pads)
//   swin_block8    K8: BlockDense over the window (13 e4m3 tap-pair steps, f16 accumulate), pw (64 -> 128) + half2 GeGLU +
//                  softclamp, out_pw + residual -> Y; ps_linear (4 f16 steps, f32 accumulate + bias) -> PS2 rows
// Numerics golden: ai-ran/cuda_export/mxkn_k78b.py.  Register tensors with the lane mapping: blocks/k78.cuh.
#include "blocks/k78.cuh"
#include "staging_buffer.h"
#include "varh_geom.h"

#include <algorithm>
#include <type_traits>
#include <cstdio>
#include <utility>

namespace mlchest {
namespace k78 {
using mlbased_core::DType;
using mlbased_core::RowSwizzle;
using mlbased_core::RowClampHi;
template <int N> using PV = mlbased_core::ParamBufferA<DType::F32, N>;   // per-channel f32 constants
template <int... E> using HBuf = mlbased_core::HParamBufferB<E...>;        // fp16 B tiles (global, read-only path)
using mlbased_core::OOBRd; using mlbased_core::OOBWr; using mlbased_core::OutOfBoundsPolicyRd; using mlbased_core::OutOfBoundsPolicyWr;
// global I/O: a sample's s2d rows replicate the sample's edge rows (Clamp); PS2 rows past the CTA's rows are not written (Mask)
using InputTensorOOB = OOBRd<OutOfBoundsPolicyRd::Clamp, OutOfBoundsPolicyRd::None, OutOfBoundsPolicyRd::None>;
using OutputTensorOOB = OOBWr<OutOfBoundsPolicyWr::Mask, OutOfBoundsPolicyWr::None>;
using blk::FragC;

// ================================================================================================ configuration
// clamp mode: hybrid sqrt (smooth skip_norm1 M_PN7S + smooth PS2 encode M_P2S), the only one (the packer rejects any other recipe)
enum : unsigned { M_PN7S = 64, M_P2S = 128, M_HSQRT = M_PN7S | M_P2S };
struct K78Config {
    static constexpr int C = 64;            // K8 channels (K7 input: 2 C concat channels in s2d(4) rows)
    static constexpr int G4 = 4;            // K8 BlockDense groups of 16 channels
    static constexpr int KT = 25, KP = 13;  // BlockDense taps, tap-pair K steps
    static constexpr int HK = 12;           // BlockDense halo rows
    static constexpr int CR = 104, NTMAX = 7, N_ROWS = 192;   // fine rows / 16-row tiles per CTA, BlockDense window rows (192: groups of
                                                              // 8 samples at k 3, 4 at k 6)
    static constexpr int kGroupRows = 128;                    // the BlockDense window rows of the default group policy (group_ok)
    static constexpr int NTHREADS = 512, NWARPS = NTHREADS / 32;
    static constexpr int SN = 80, SX = 144;                   // smem row pitch: N / D / O rows (fp8), X / Y rows (fp16)
    static constexpr int GMAX = 52;                           // reduce rows per CTA
    static constexpr int TROWS = 64, LDT = 11, TSEG = 2;      // tap-triple rows per warp (per-sample segments of L2 + TSEG), words per row
    static constexpr int LDX = 528, LDR = 144;                // K7 X rows (256 fp16 + pad), O rows (bytes)
    static constexpr int kEarlyS1 = 17;   // S1-group input loads before the barrier init for k >= this (in-chain: 1664 -0.28 us, small H +0.2)
    static constexpr int kStJoint = 3;    // K8 slots < this run the BlockDense of both tiles jointly (3; 2 measured slower at H 1664)
};
// (namespace-scope names of the configuration, used by the parameter / smem / geometry declarations below)
constexpr int C = K78Config::C, G4 = K78Config::G4, KT = K78Config::KT, KP = K78Config::KP, HK = K78Config::HK, CR = K78Config::CR, NTMAX = K78Config::NTMAX, N_ROWS = K78Config::N_ROWS, NTHREADS = K78Config::NTHREADS, SN = K78Config::SN, SX = K78Config::SX, GMAX = K78Config::GMAX, TROWS = K78Config::TROWS, LDT = K78Config::LDT, TSEG = K78Config::TSEG, LDX = K78Config::LDX, LDR = K78Config::LDR, kEarlyS1 = K78Config::kEarlyS1, kStJoint = K78Config::kStJoint;
enum { B_VEC = 0, B_BD = 1, B_PW = 2, B_OUT = 3, B_YRDY = 5 /* .. 7 */, B_XCH = 8, B_COUNT = 9 };   // mbarriers

// ================================================================================================ parameters
struct Vec {   // K8 constants (one bulk copy into smem)
    PV<64> sc, sh, lo, hi, bd_s, bd_b;
    PV<128> pw_s, pw_b;
    PV<64> beta, ibeta, out_s, out_b;
    PV<128> ps_b;               // PS bias, PS2 channel order
    PV<4> inv, lim;
    blk::AbiEncoder<32> p2;     // PS2 encode (channels of one 32-channel quarter row)
};
struct K7Const {   // K7 constants (global, read-only path)
    PV<128> pn_sc, pn_bi, pn_lo, pn_hi, pn_klo, pn_khi, pn_clo, pn_chi;
    PV<64> red_b;               // cg_reduce bias
    PV<128> pw_b;
    PV<64> beta;
    PV<4 * 32 * 4> ex_pair;     // cg_expand bias pairs [g 4][tile T x quad q 32][4]: (-, -, b o0, b o1)
};
// the K78 tensors of the params blob(s) (blob splitter: k78_sources); host methods of K78Params fill the ParamBuffers from them
struct K78Sources;
struct K78Params {
    mlbased_core::ParamBufferB<mlbased_core::DType::F8, KP * 32, G4 * 16> bd;   // BlockDense [tap pair x 32][group x 16] (e4m3)
    mlbased_core::ParamBufferB<mlbased_core::DType::F8, C, 2 * C> pw;           // pw: value n-tiles 0..3, gate 4..7
    mlbased_core::ParamBufferB<mlbased_core::DType::F8, C, C> out;              // out_pw
    HBuf<4 * 16, 8 * 16> ps;                            // PS 16 x 16 fp16 B tiles [K: kc][N: nb]
    Vec v;
    K7Const k7;
    // FP16 K7 m16n8k16 B fragments as 16 x 16 B tiles (column blocks 0-7 | 8-15 = two n8 fragments)
    HBuf<32, 5 * 16, 16> red;                           // cg_reduce [g][K: pair j]: fragments 2j, 2j+1 of the (u, t) = (f / 3, f % 3) triples
    HBuf<8, 4 * 16, 16> pw7;                            // cg_geglu_pw [pj][K: kc]: n8 tiles pj, 8 + pj
    HBuf<4, 2, 3, 2 * 16, 16> ex;                       // cg_expand [g][ehh][u][K: tp]: n8 tiles T = 4 ehh + 2 tp, +1
    unsigned mode;
    // host (chain_params.h): the ParamBuffers of each module from the blob tensors
    void copy_block8_from_blob(const K78Sources& s);      // dec_stages.1.swin.blocks.0 (dense / pw / out_pw, norm) + PS linear
    void copy_skip_norm1_from_blob(const Blob& b);        // dec_stages.1.up.skip_norm
    void copy_up_from_blob(const K78Sources& s);          // dec_stages.1.up cg_reduce / cg_geglu_pw / cg_expand
    void copy_ps2_encoder_from_blob(const Blob& b);       // PS2.abi_enc_*
};
using Params = K78Params;
using BdBuf = decltype(Params::bd); using PwBuf = decltype(Params::pw); using OutBuf = decltype(Params::out);

// ================================================================================================ shared memory
// K7: T (tap triples) | X (s2d input rows) | R (reduce, 2 planes) | O (geglu_pw rows); K8: W (weights, over T) |
// X (U1 rows, then the Y buffer) | N (BlockDense window) | D | O; barriers and Vec after both.
struct Smem {
    static constexpr int NT = NTMAX, NR = N_ROWS, GM = GMAX, TR_ = TROWS, CRL = CR;
    template <class P, class V, size_t B> using After = mlbased_core::SmemAfter<P, V, B>;
    template <class P, class V, int R> using RowsAfter = mlbased_core::SmemRowsAfter<P, V, R>;
    template <DType T, int P, RowSwizzle S = RowSwizzle::None> using Rows = mlbased_core::RowMappedView<T, mlbased_core::RowIdentity, S, P>;
    using F8Rows = Rows<DType::F8, SN>;
    // K8
    using WBd = mlbased_core::SmemRegion<0, mlbased_core::SharedParamBuffer<BdBuf>, BdBuf::size()>;
    using WPw = After<WBd, mlbased_core::SharedParamBuffer<PwBuf>, PwBuf::size()>;
    using WOut = After<WPw, mlbased_core::SharedParamBuffer<OutBuf>, OutBuf::size()>;
    using X = RowsAfter<WOut, Rows<DType::F16, SX>, NT * 16>;
    using N = RowsAfter<X, F8Rows, NR + 1>;
    using D = RowsAfter<N, F8Rows, NT * 16>;
    using OB = RowsAfter<D, F8Rows, NT * 16>;
    // K7 (T over the weights; R / O after X and N: the expand epilogue writes X / N while reading O)
    using T = mlbased_core::SmemRegion<0, mlbased_core::HTensorViewWr<3>, size_t(16) * TR_ * LDT * 4>;   // [warp 16][row][2 LDT] fp16
    using TR = mlbased_core::SmemRegion<0, mlbased_core::HTensorViewRd<3>, T::kBytes>;
    using XA = RowsAfter<T, Rows<DType::F16, LDX>, GM>;
    using RedRows = Rows<DType::F16, 64, RowSwizzle::Xor16B>;
    using Red = RowsAfter<mlbased_core::SmemMaxEnd<XA, N>, RedRows, 2 * GM>;   // plane r: channels {16r.., 32+16r..}
    using OA = RowsAfter<Red, Rows<DType::F16, LDR>, 32>;
    using Bars = After<mlbased_core::SmemMaxEnd<OA, OB>, mlbased_core::MBarrierSet<B_COUNT>, 192>;
    using V = After<Bars, mlbased_core::SmemObject<Vec>, sizeof(Vec)>;
    static constexpr size_t BYTES = V::kEnd;
};
static_assert(Smem::BYTES <= 101376 && Smem::X::kOffset % 128 == 0 && mlbased_core::MBarrierSet<B_COUNT>::size() <= Smem::Bars::kBytes, "smem layout");
constexpr size_t SMEM = Smem::BYTES;

// ================================================================================================ work geometry
struct Geo { int B, k, L1, L2, spu, ngroups, nbig = 0; };   // nbig > 0: balanced groups (groups < nbig hold spu samples, the rest spu - 1)
// PDL schedule (kernel template parameters TRIG / PRE, chosen on the host per H; GeoH carries the request):
// trig: launch_dependents point (Trig::*), pre: 1 = S1-group loads (and early S1 for k >= kEarlyS1) before griddepcontrol.wait,
// 0 = every thread waits at entry
enum Trig : int { kTrigAfterWait = 0, kTrigAfterExchange = 1, kTrigBlock8 = 2, kTrigPs = 3, kTrigEnd = 4 };
struct GeoH : Geo { int trig = kTrigBlock8, pre = 1; };
// policy (chain_mx12, NOTES_mx_k78.md): H <= 320 (k <= 5): after the reduce exchange; k 9..20: before K8; H >= 1344: before PS
__host__ __device__ constexpr int pol_trig(int k) { return k <= 5 ? kTrigAfterExchange : (k < 21 ? kTrigBlock8 : kTrigPs); }
__host__ __device__ constexpr int hot_spu(int k) { return k <= 6 ? 2 : 1; }
// rows of one cluster member: samples [sa, sa + nsa) of the group (packed) or row range [c0, c1) of the sample (split); e / p: the
// expand / pw row ranges with their halos; F0, n: first fine row and fine rows
struct Cta { int gs0, ns, pack, sa, nsa, c0, c1, e0, e1, p0, p1, F0, n; };
// one sample, the two members split its rows (halo 3 for the expand, 4 for the pw rows)
__host__ __device__ inline Cta cta_single(int k, int g, int r) {
    const int c0 = r * k, c1 = c0 + k;
    return Cta{g, 1, 0, 0, 1, c0, c1, max(c0 - 3, 0), min(c1 + 3, 2 * k), max(c0 - 4, 0), min(c1 + 4, 2 * k), 4 * c0, 4 * k};
}
// group g of G.spu samples: one sample split as above, or ceil(ns / 2) | the rest packed per member
__host__ __device__ inline Cta cta_of(const Geo& G, int g, int r) {
    const int gs0 = g * G.spu - (G.nbig > 0 ? max(0, g - G.nbig) : 0), ns = G.nbig > 0 ? (g < G.nbig ? G.spu : G.spu - 1) : min(G.spu, G.B - gs0);
    if (ns == 1) { Cta c = cta_single(G.k, gs0, r); c.e1 = min(c.c1 + 3, G.L2); c.p1 = min(c.c1 + 4, G.L2); return c; }
    const int na = (ns + 1) / 2, sa = r ? na : 0, nsa = r ? ns - na : na, c0 = sa * G.L2, c1 = c0 + nsa * G.L2;
    return Cta{gs0, ns, 1, sa, nsa, c0, c1, c0, c1, c0, c1, 4 * c0, 4 * (c1 - c0)};
}
// N window row of fine row m of the CTA (packed: per-sample segments of L1 + 2 HK rows)
__host__ __device__ inline int nrow_of(const Geo& G, const Cta& c, int m) { return c.pack ? m + HK + 2 * HK * (m / G.L1) : m + HK; }
inline bool is_full(const Geo& G) { return G.k == kVarHMaxK && G.spu == 1; }

#ifdef __CUDACC__
// ================================================================================================ the layer
// the CTA's s2d rows: ns samples of L2 rows each (Gr), tap-triple rows in per-sample segments of L2 + TSEG rows (SEG)
struct SampleRows {
    int L2, Gr, SEG;
    bool single;
    float rSeg, rL2;   // 1 / SEG, 1 / L2 (row -> sample by blk::fdiv)
    // X row of tap-triple row p, sub-step d (s = p - TSEG + d), clamped to the sample
    BLK_DEV int xrow(int p, int d, int ns) const {
        if (single) return min(max(p - TSEG + d, 0), L2 - 1);
        int j = blk::fdiv(p, rSeg);
        const int s = p - j * SEG - TSEG + d;
        j = min(j, ns - 1);
        return j * L2 + min(max(s, 0), L2 - 1);
    }
    BLK_DEV int sample_of(int r) const { return single ? 0 : blk::fdiv(r, rL2); }
};
// the roles of a thread (tid of CTA rank) in each stage, derived at their use from (tid, rank) (no role registers held from the
// kernel entry: the pre-wait path of small batches stays as short as the hand-indexed form)
struct WarpRoles {
    int tid, rank;
    BLK_DEV int warp() const { return tid >> 5; }
    // skip_norm1 / cg_reduce: two groups of 8 warps; a thread moves one s2d row of a 16-row chunk for one channel pair
    BLK_DEV int input_group() const { return tid >> 8; }                 // 0: the PS1 channels, 1: the S1 channels
    BLK_DEV int group_warp() const { return (tid >> 5) & 7; }            // warp of the input group
    BLK_DEV int chunk_row() const { return (tid & 255) >> 4; }           // s2d row inside a 16-row chunk
    BLK_DEV int chan_pair() const { return tid & 15; }                   // channel pair of this CTA's 32 channels of the group
    BLK_DEV int x_channel() const { return (input_group() ? 64 : 0) + 32 * rank + 2 * chan_pair(); }   // its first concat channel
    BLK_DEV int s1_channel() const { return 64 + 32 * rank + 2 * chan_pair(); }   // the same pair among the S1 (skip_norm1) channels
    BLK_DEV int reduce_group() const { return input_group() ? 16 + 8 * rank + group_warp() : 8 * rank + group_warp(); }   // cg_reduce group
    // cg_geglu_pw: warp = (m-tile, n8 column block j: value columns 8 j .., gate columns 64 + 8 j ..)
    BLK_DEV int pw_mtile() const { return (tid >> 5) & 1; }
    BLK_DEV int pw_ncol8() const { return tid >> 6; }
    // cg_expand: warp = (cg_expand group, m-tile, half of the 8 n8 tiles)
    BLK_DEV int expand_group() const { return tid >> 7; }
    BLK_DEV int expand_mtile() const { return (tid >> 6) & 1; }
    BLK_DEV int expand_nhalf() const { return (tid >> 5) & 1; }
    // swin_block8: warp = (16-column tile, slot): M tiles slot and slot + 4
    BLK_DEV int block8_ctile() const { return warp() % 4; }
    BLK_DEV int block8_slot() const { return warp() / 4; }
};
// the K7 operands of a thread, requested before they are needed (their ingress overlaps the taps / sync)
struct ReduceOperands { HTapWeights<3, 3> w; float2 bias; };                      // cg_reduce group (reduce_group()): 9 tap-triple blocks
struct GegluPwOperands {                                                          // cg_geglu_pw: K chunk kc -> value / gate columns
    HTapWeights<4, 2> w;
    float2 vbias, gbias, beta;
    BLK_DEV uint2 value(int kc) const { return w.reg[kc][0]; }
    BLK_DEV uint2 gate(int kc) const { return w.reg[kc][1]; }
};
struct ExpandOperands { HTapWeights<3, 4> w; float4 bias[4]; };                   // cg_expand: [tap][n8 tile], bias pairs

// MW: multi-wave groups of compile-time k KK (runtime samples per group / balanced sizes from the launch geometry)
template <int KK, int TRIG, int PRE, bool MW = false>
struct K78Layer {
    static constexpr bool FULL = KK == kVarHMaxK, SINGLE_K = KK > 0 && !MW && hot_spu(KK) == 1;
    using S = Smem;
    using InRows = mlbased_core::TensorView<DType::F16, 3, mlbased_core::Access::READ, InputTensorOOB>;
    using OutRows = mlbased_core::TensorView<DType::F16, 2, mlbased_core::Access::WRITE, OutputTensorOOB>;
    const Params& P;
    const K7Const& KC;
    const Geo G;
    const int tid, lane, rank;
    const WarpRoles role;
    Cta cv, cpeer;
    mlbased_core::SmemArena sm = mlbased_core::SmemArena::dynamic();
    typename S::Bars::View bars = sm.get<typename S::Bars>();
    const Vec& V = *sm.get<typename S::V>();
    InRows ps1, s1;             // the group's s2d rows [Gr][4 fine][64] fp16 (window of the batch tensor [B L2][4][64])
    OutRows ps2;                // the CTA's PS2 rows [n][4 x 32] fp16 (window of [B L1][128])
    SampleRows rows{};
    // register state carried between the stages
    bool early_s1 = false;
    S2dGroupRows in, in_early;  // the thread's input words (S1 requested early for k >= kEarlyS1 and in the multi-wave groups)
    blk::NormClampPair skip_norm{};
    ReduceOperands red;
    GegluPwOperands pw;
    ExpandOperands ex;
    U1Residual u1;              // the U1 residual of the warp's out_pw elements
    __device__ __forceinline__ K78Layer(const Params* p, const void* ps1v, const void* s1v, void* ps2v, const Geo& Gp, int tid_, int bid)
        : P(*p), KC(p->k7), G(KK > 0 ? Geo{Gp.B, KK, 8 * KK, 2 * KK, MW ? Gp.spu : hot_spu(KK), Gp.ngroups, MW ? Gp.nbig : 0} : Gp), tid(tid_), lane(tid_ & 31), rank(bid & 1),
          role{tid_, bid & 1}, cv(SINGLE_K ? cta_single(KK, bid >> 1, bid & 1) : cta_of(G, bid >> 1, bid & 1)),
          cpeer(SINGLE_K ? cta_single(KK, bid >> 1, (bid & 1) ^ 1) : cta_of(G, bid >> 1, (bid & 1) ^ 1)),
          ps1(mlbased_core::ViewPtr{const_cast<void*>(ps1v)}, {G.B * G.L2, 4, C}), s1(mlbased_core::ViewPtr{const_cast<void*>(s1v)}, {G.B * G.L2, 4, C}),
          ps2(mlbased_core::ViewPtr{ps2v}, {G.B * G.L1, 4 * 32}) {}

    // ---------------------------------------------------------------------------------------------- pipeline (PDL, mbarriers, copies)
    BLK_DEV static void pdl_wait() { CPROBE_WCALL(3); chainrt::Pdl::wait(); CPROBE_WRET(3); }
    BLK_DEV static void pdl_trigger() { CPROBE_TRIG(3); chainrt::Pdl::trigger(); }
    BLK_DEV static void trigger_at(Trig t) { if (TRIG == t) pdl_trigger(); }
    BLK_DEV static void wait_predecessor() { pdl_wait(); trigger_at(kTrigAfterWait); }
    // mbarriers, the K8 vector block, the expected bytes of the peer's reduce rows; published to the peer (cluster arrive)
    BLK_DEV void init_pipeline() const {
        if (tid == 0) {
            for (int i = 0; i < 5; ++i) bars.init(i, 1);
            for (int i = 0; i < 3; ++i) bars.init(B_YRDY + i, 128);
            bars.init(B_XCH, 1); bars.fence_init();
            mlbased_core::copy_async(sm.get<typename S::V>(), P.v, bars, B_VEC);
            bars.expect_tx(B_XCH, (cv.p1 - cv.p0) * sm.get<typename S::Red>().pitch());   // own channels of the peer's pw rows
        }
        __syncthreads();
        chainrt::Cluster::arrive_relaxed_aligned();
    }
    // all K8 weights into the dead tap-triple region (one warp)
    BLK_DEV void issue_block8_weights() const {
        mlbased_core::copy_async(sm.get<typename S::WBd>(), P.bd, bars, B_BD);
        mlbased_core::copy_async(sm.get<typename S::WPw>(), P.pw, bars, B_PW);
        mlbased_core::copy_async(sm.get<typename S::WOut>(), P.out, bars, B_OUT);
    }
    BLK_DEV void group_sync() const { chainrt::NamedBarrier::sync(5 + role.input_group(), 256); }   // the 8 warps of the input group
    BLK_DEV void quad_sync() const { chainrt::NamedBarrier::sync<128>(1 + role.block8_slot()); }   // the 4 warps of a K8 slot

    // ---------------------------------------------------------------------------------------------- forward
    BLK_DEV void forward(const mlc::PlanCtx& pc) {
        // inactive entry: no work (packed: all later samples inactive too; both ranks), but wait for G2 before exiting.  G4 reads the
        // work list the G2 planner warp writes before its own griddepcontrol.wait, relying on every K78 CTA having waited for G2 before
        // it triggers or exits; an all-inactive K78 that exits without waiting lets G4 start on the previous launch's list.
        if (!mlc::active(pc, cv.gs0, 64 * G.k)) { pdl_wait(); return; }
        bind_rows();
        load_inputs();
        cg_reduce();
        exchange_reduce();
        cg_geglu_pw();
        cg_expand();
        window_pads();
        swin_block8();
    }
    // the group's rows of the batch tensors (sample gs0's row base) and the per-sample segment geometry
    BLK_DEV void bind_rows() {
        const chainrt::UniformWork<KK> work(chainrt::SampleExtent<KK>(G.k), G.B);
        const auto ext = work.extent(cv.gs0);
        rows.L2 = G.L2; rows.Gr = cv.ns * G.L2; rows.SEG = G.L2 + 1 + (TSEG - 1);
        ps1 = ps1.window(size_t(cv.gs0) * ext.rows(chainrt::ChainRows::kC2), rows.Gr); s1 = s1.window(size_t(cv.gs0) * ext.rows(chainrt::ChainRows::kC2), rows.Gr);
        ps2 = ps2.window(size_t(cv.gs0) * ext.rows(chainrt::ChainRows::kS1) + cv.F0, cv.n);
    }
    // ---------------------------------------------------------------------------------------------- skip_norm1 inputs
    // PS1 (predecessor output, coherent loads after the wait) / S1 rows of the thread's channel pair, the skip_norm1 constants and the
    // cg_reduce operands (parameters: requested before the predecessor wait)
    BLK_DEV void load_inputs() {
        if (PRE == 0) wait_predecessor();
        // (multi-wave groups: at every k, F 256 / 384 / 768, B 640: K78 -0.9 / -1.6 / -2.9 us; the one-wave k 12 instance: +0.2 us)
        early_s1 = PRE != 0 && (MW || G.k >= kEarlyS1);
        if (early_s1 && role.input_group() == 1) in_early.load(s1, role.chunk_row(), role.x_channel() - 64, mlbased_core::view_ld::ReadOnly<uint32_t>{}, rows.Gr, FULL);
        init_pipeline();
        skip_norm.sc = blk::vec_pair_ldg(KC.pn_sc, role.s1_channel()); skip_norm.bi = blk::vec_pair_ldg(KC.pn_bi, role.s1_channel());
        red.bias = make_float2(blk::vec_ldg(KC.red_b, 2 * role.reduce_group()), blk::vec_ldg(KC.red_b, 2 * role.reduce_group() + 1));
        red.w.load(P.red.get_view_rd(), [&](int j) { return mlbased_core::IVec<3>{role.reduce_group(), 16 * j, 0}; }, lane);
        if (role.input_group() == 0) wait_predecessor();
        if (role.input_group() == 0) in.load(ps1, role.chunk_row(), role.x_channel(), chainrt::LdCoherentU32{}, rows.Gr, FULL);
        else if (early_s1) in = in_early;
        else in.load(s1, role.chunk_row(), role.x_channel() - 64, mlbased_core::view_ld::ReadOnly<uint32_t>{}, rows.Gr, FULL);
        skip_norm.lo = blk::vec_pair_ldg(KC.pn_lo, role.s1_channel()); skip_norm.hi = blk::vec_pair_ldg(KC.pn_hi, role.s1_channel());
        skip_norm.kl = blk::vec_pair_ldg(KC.pn_klo, role.s1_channel()); skip_norm.kh = blk::vec_pair_ldg(KC.pn_khi, role.s1_channel());
        rows.single = cv.ns == 1;
        rows.rSeg = 1.f / float(rows.SEG); rows.rL2 = 1.f / float(rows.L2);
    }
    // X rows of chunk c4 = [PS1 | skip_norm1(S1)] in s2d column order (this group's 128 fp16 columns: s2d index 4 channel + fine row)
    BLK_DEV void skip_norm1(int c4) const {
        const int row = 16 * c4 + role.chunk_row();
        if (row >= rows.Gr) return;
        const uint4 x = in.s2d(c4, [&](uint32_t v) { return role.input_group() == 0 ? v : mlbased_core::bitcast<uint32_t>(skip_norm.template apply<true>(skf8::h2f(v))); });
        sm.get<typename S::XA>().store_elems(row, 128 * role.input_group() + 8 * role.chan_pair(), x);
    }
    // ---------------------------------------------------------------------------------------------- cg_reduce (k33, 32 groups)
    BLK_DEV void cg_reduce() {
        const int ntm = (cv.ns * rows.SEG + 15) >> 4;   // tap-triple tiles of the warp
        skip_norm1(0); skip_norm1(1);
        group_sync();
        tap_triples(0, ntm > 1, [&] { skip_norm1(2); skip_norm1(3); });   // tiles 0, 1 while chunks 2, 3 convert
        group_sync();
        if (ntm > 2) tap_triples(2, ntm > 3, [] {});
        __syncwarp();
        load_up_operands();
        tap_sums();
        if (role.input_group() == 1) { chainrt::NamedBarrier::sync(6, 256); wait_predecessor(); }
        chainrt::AsyncProxy::fence_shared();   // order every T / X reader and R writer before bulk reuse / peer copy
        __syncthreads();   // R complete; T / X dead
    }
    // tap-triple tiles m (and m + 1: two) of the warp's group: T[s, e] = sum_u X(xrow(s, u)) W[u, e] (3-step f32 chains -> fp16 rows)
    template <class Mid>
    BLK_DEV void tap_triples(int m, bool two, Mid mid) const {
        tap_triples_map(m, two, mid, [&](int p, int u) { return rows.xrow(p, u, cv.ns); });
    }
    template <class Mid, class XR>
    BLK_DEV void tap_triples_map(int m, bool two, Mid mid, XR xr) const {
        const auto X = sm.get<typename S::XA>();
        const auto T = sm.get<typename S::T>(mlbased_core::IVec<3>{16, S::TR_, 2 * LDT});
        const int ws = (role.input_group() ^ 1) * 8 + role.group_warp() /* the warp's tap-triple slice */, col0 = 128 * role.input_group() + 16 * role.group_warp();
        auto x_of = [&](int u) { return X.with_map([&, u](int p) { return xr(p, u); }); };
        TapAcc<3> t0, t1;
        t0.clear(); blk::tap_mma(x_of, 16 * m, col0, lane, red.w.reg, t0.c);
        if (two) { t1.clear(); blk::tap_mma(x_of, 16 * (m + 1), col0, lane, red.w.reg, t1.c); }
        mid();
        auto store = [&](const TapAcc<3>& t, int mt) {   // triples e = column / 2 <= 10
            t.for_each(lane, [&](int b, int h, int row, int col) { if (col <= 20) T.store_to({ws, 16 * mt + row, col}, h2bits(t.pair(b, h))); });
        };
        store(t0, m);
        if (two) store(t1, m + 1);
    }
    // R = rn16(clamp64(sum_e T[e] + bias)): this lane's rows lane, lane + 32 of the warp's cg_reduce group
    BLK_DEV void tap_sums() const {
        const auto TR = sm.get<typename S::TR>(mlbased_core::IVec<3>{16, S::TR_, 2 * LDT});
        const auto R = sm.get<typename S::Red>();
        const int ws = (role.input_group() ^ 1) * 8 + role.group_warp();
        float2 a[2];
        ML_UNROLL for (int ps = 0; ps < 2; ++ps) {
            a[ps] = make_float2(0.f, 0.f);
            if (!FULL && 32 * ps >= rows.Gr) continue;
            const int rr = min(lane + 32 * ps, rows.Gr - 1), j = rows.sample_of(rr);
            a[ps] = tap_triple_sum(TR, ws, j * rows.SEG + TSEG, rr - j * rows.L2, -TSEG, rows.L2 - 1);
        }
        ML_UNROLL for (int ps = 0; ps < 2; ++ps) {
            const int r = lane + 32 * ps, rg = role.reduce_group();   // plane / column of the group's channel pair 2 rg
            if (r < rows.Gr)
                R.plane((rg >> 3) & 1, S::GM).template store_elems<__half2>(r, 2 * (rg & 7) + 16 * (rg >> 4),
                    __floats2half2_rn(blk::clamp64(__fadd_rn(a[ps].x, red.bias.x)), blk::clamp64(__fadd_rn(a[ps].y, red.bias.y))));
        }
    }
    // cg_geglu_pw / cg_expand operands (requested before the tap sums: ingress overlaps the taps / sync, not the exchange)
    BLK_DEV void load_up_operands() {
        const int pcl = 8 * role.pw_ncol8() + TapAcc<1>::col(lane);
        pw.vbias = blk::vec_pair_ldg(KC.pw_b, pcl); pw.gbias = blk::vec_pair_ldg(KC.pw_b, 64 + pcl); pw.beta = blk::vec_pair_ldg(KC.beta, pcl);
        const mlbased_core::TensorViewRd<DType::F32, 3> exv(KC.ex_pair.data(), {4, 32, 4});
        ML_UNROLL for (int t = 0; t < 4; ++t)
            ex.bias[t] = exv.load_with({role.expand_group(), 4 * (role.expand_nhalf() * 4 + t) + TapAcc<4>::col(lane) / 2, 0}, mlbased_core::view_ld::ReadOnly<float4>{});
        pw.w.load(P.pw7.get_view_rd(), [&](int kc) { return mlbased_core::IVec<3>{role.pw_ncol8(), 16 * kc, 0}; }, lane);
        ex.w.load(P.ex.get_view_rd(), [&](int i) { return mlbased_core::IVec<5>{role.expand_group(), role.expand_nhalf(), i >> 1, 16 * (i & 1), 0}; }, lane);
    }
    // ---------------------------------------------------------------------------------------------- exchange (DSMEM)
    BLK_DEV void exchange_reduce() {
        chainrt::Cluster::wait_acquire_aligned();
        if (tid == 0)   // our plane's rows [p0', p1') -> the same place in the peer's smem
            mlbased_core::copy_rows_to_peer(sm.get<typename S::Red>().plane(rank, S::GM), cpeer.p0, cpeer.p1 - cpeer.p0, rank ^ 1, bars, B_XCH);
        bars.wait(B_XCH);
        trigger_at(kTrigAfterExchange);
        if (tid == NTHREADS - 32) issue_block8_weights();
    }
    // ---------------------------------------------------------------------------------------------- cg_geglu_pw (64 -> 128)
    // O = rn16(softclamp(c64(v) * gelu_ap(c64(g)))), (v | g) = bias + R W over 4 K16 steps; R rows past p1 - 1 clamped to it
    BLK_DEV void cg_geglu_pw() {
        const auto R = sm.get<typename S::Red>(); const auto O = sm.get<typename S::OA>();
        const int m0 = cv.p0 + 16 * role.pw_mtile();
        if (FULL || 16 * role.pw_mtile() < cv.p1 - cv.p0) {
            TapAcc<1> v, g;
            v.set_bias(0, pw.vbias); g.set_bias(0, pw.gbias);
            ML_UNROLL for (int kc = 0; kc < 4; ++kc) {
                const auto a = R.plane(kc & 1, S::GM).with_map(RowClampHi{cv.p1 - 1}).load_from(m0, 16 * (kc >> 1), lane);
                v.mma(0, a, pw.value(kc));
                g.mma(0, a, pw.gate(kc));
            }
            v.for_each(lane, [&](int t, int h, int row, int col) {
                O.template store_elems<__half2>(16 * role.pw_mtile() + row, 8 * role.pw_ncol8() + col, geglu_softclamp2(v.pair(t, h), g.pair(t, h), pw.beta));
            });
        }
        __syncthreads();
    }
    // ---------------------------------------------------------------------------------------------- cg_expand (3 taps) + epilogue
    // U1 = clamp(rn16(bias + sum_u O(row + u - 1) W[u]), +-64) -> X rows; N window = e4m3(hard_pn(U1)) (K8 BlockDense input)
    BLK_DEV void cg_expand() {
        const auto O = sm.get<typename S::OA>();
        const bool ehalf = !FULL && cv.e1 - cv.e0 <= 16;   // 16 expand rows or fewer: the two m-tile warps split the n8 tiles
        const int et0 = ehalf ? 2 * role.expand_mtile() : 0, et1 = ehalf ? 2 * role.expand_mtile() + 2 : 4, mrow = 16 * (ehalf ? 0 : role.expand_mtile());
        if (FULL || ehalf || 16 * role.expand_mtile() < cv.e1 - cv.e0) {
            auto prow = [&](int e, int d) {   // O row of expand row e, tap d (sample-edge replicate)
                const int cr = min(cv.e0 + e, cv.e1 - 1), sst = rows.sample_of(cr) * rows.L2;
                return min(max(min(max(cr + d, sst), sst + rows.L2 - 1) - cv.p0, 0), 31);
            };
            TapAcc<4> acc;
            ML_UNROLL for (int t = 0; t < 4; ++t) acc.set_bias(t, make_float2(ex.bias[t].z, ex.bias[t].w));
            blk::tap_mma([&](int u) { return O.with_map([&, u](int e) { return prow(e, u - 1); }); }, mrow, 16 * role.expand_group(), lane, ex.w.reg, acc.c, et0, et1);
            bars.wait(B_VEC);
            store_u1(acc, mrow, et0, et1);
        }
        bars.wait(B_VEC);
        __syncthreads();
    }
    // the expand tile's U1 (fp16 X rows) and window codes (N rows; packed: per-sample segments) of n8 tiles [et0, et1)
    BLK_DEV void store_u1(const TapAcc<4>& acc, int mrow, int et0, int et1) const {
        const auto X = sm.get<typename S::X>(); const auto Nw = sm.get<typename S::N>();
        const int ne = cv.e1 - cv.e0, seg = G.L1 + 2 * HK;
        ML_UNROLL for (int t = 0; t < 4; ++t) {
            if (t < et0 || t >= et1) continue;
            const int Tt = role.expand_nhalf() * 4 + t, i = Tt >> 1, ch = 16 * role.expand_group() + 8 * (Tt & 1) + TapAcc<4>::col(lane);   // s2d fine row i, channel pair
            const float2 sc = blk::vec_pair(V.sc, ch), sh = blk::vec_pair(V.sh, ch), lo = blk::vec_pair(V.lo, ch), hi = blk::vec_pair(V.hi, ch);
            ML_UNROLL for (int h = 0; h < 2; ++h) {
                const int e = mrow + TapAcc<4>::row(lane, h), cr = cv.e0 + e, j = 4 * cr + i;
                const __half2 u = blk::hclamp(__floats2half2_rn(acc.pair(t, h).x, acc.pair(t, h).y), 64.f);
                const uint16_t code = blk::norm_q2(__half22float2(u), sc, sh, lo, hi);
                const int xr = j - cv.F0;
                int nr = xr + HK;
                if (cv.pack) { const int s = rows.sample_of(cr); nr = (s - cv.sa) * seg + HK + (j - s * G.L1); }
                if (e < ne && xr >= 0 && xr < cv.n) X.template store_elems<__half2>(xr, ch, u);
                if (e < ne && nr >= 0 && nr < S::NR) Nw.template store_elems<uint16_t>(nr, ch, code);
            }
        }
    }
    // replicate pads of the BlockDense window (HK rows before / after every sample segment) + one zero row after the window
    BLK_DEV void window_pads() const {
        const auto Nw = sm.get<typename S::N>();
        const int seg = G.L1 + 2 * HK, nseg = cv.pack ? cv.nsa : 1, wend = cv.pack ? cv.nsa * seg : cv.n + 2 * HK, c16 = 16 * (tid & 3);
#pragma unroll 1
        for (int it = tid >> 2; it < nseg * 2 * HK + 1; it += NTHREADS / 4) {
            if (it == nseg * 2 * HK) { Nw.template store_elems<uint4>(wend, c16, make_uint4(0u, 0u, 0u, 0u)); continue; }
            const int sgi = it / (2 * HK), side = (it / HK) & 1, rr = it % HK;
            const int base = cv.pack ? sgi * seg : 0, r0 = cv.pack ? base + HK : HK - cv.F0, r1 = r0 + G.L1;
            const int dst = side ? r1 + rr : r0 - HK + rr, src = side ? r1 - 1 : r0;
            const int lo = base, hi = cv.pack ? base + seg : wend;
            if (dst >= lo && dst < hi && (side ? dst >= r1 : dst < r0)) Nw.template store_elems<uint4>(dst, c16, Nw.template load_elems<uint4>(src, c16));
        }
    }
    // ---------------------------------------------------------------------------------------------- swin_block8 (K8) + PS
    // slot tiles ta = slot, tb = slot + 4 of column tile kq: BlockDense (jointly for slots < kStJoint), pw GEGLU MLP, out_pw + residual
    BLK_DEV void swin_block8() {
        CPROBE_PB(3);   // (probe, CPROBE builds only) K7 done (pads written)
        u1.load(sm.get<typename S::X>(), role.block8_slot(), role.block8_ctile(), S::CRL - 1, lane);
        bars.wait(B_BD);
        __syncthreads();   // X region becomes the Y buffer
        trigger_at(kTrigBlock8);
        slot_tiles();
        if (TRIG >= kTrigPs) pdl_trigger();   // (trig 3: also before each PS stage; repeated triggers are harmless)
    }
    // the slot's tiles ta, tb of column tile kq (a slot without tiles only triggers)
    BLK_DEV void slot_tiles() {
        const int k = role.block8_ctile(), slot = role.block8_slot(), ta = slot, tb = slot + 4;
        const int NT = (cv.n + 15) >> 4;
        const bool hasa = ta < NT, hasb = tb < NT;
        if (!hasa && TRIG == 3) pdl_trigger();
        if (hasa) {
            const bool joint = hasb && slot < kStJoint;
            FragC ca, cb;
            block_dense(ta, tb, k, joint, ca, cb);
            quad_sync(); bars.wait(B_PW); bars.wait(B_OUT);
            if (joint) mlp_ps<true>(ta, tb, k);
            else {
                mlp_ps<false>(ta, ta, k);
                if (hasb) { block_dense(tb, tb, k, false, cb, ca); quad_sync(); mlp_ps<false>(tb, tb, k); }
            }
        }
    }
    // BlockDense of tile ma (and mb: joint) -> D = e4m3(clamp(acc * s + b, +-lim)); window rows: sample segments + halo, tail clamped
    BLK_DEV void block_dense(int ma, int mb, int k, bool joint, FragC& ca, FragC& cb) const {
        const auto Nw = sm.get<typename S::N>().with_map([&](int r) { return nrow_of(G, cv, min(r, cv.n - 1)) - HK; });
        const auto Wv = sm.get<typename S::WBd>().get_view_rd();
        if (joint) blk::bd_steps<KP, true>(Nw, Wv, ma, mb, k, lane, ca, cb);
        else blk::bd_steps<KP, false>(Nw, Wv, ma, ma, k, lane, ca, cb);
        const blk::Cols bs = blk::frag_cols(V.bd_s, 16 * k, lane), bb = blk::frag_cols(V.bd_b, 16 * k, lane);
        const float lim = blk::vec_at(V.lim, 0);
        auto store_d = [&](const FragC& c, int mt) {
            blk::store_frag<uint16_t>(sm.get<typename S::D>(), 16 * mt, 16 * k, lane, [&](int r) {
                const float2 y = blk::dequant(c, r, bs, bb);
                return blk::q2(fminf(fmaxf(y.x, -lim), lim), fminf(fmaxf(y.y, -lim), lim));
            });
        };
        store_d(ca, ma);
        if (joint) store_d(cb, mb);
    }
    // pw GEGLU MLP (D -> O, n-tiles k | k + 4), out_pw + residual (O -> Y), then ps_linear of tiles ta (and tb: TWO)
    template <bool TWO>
    BLK_DEV void mlp_ps(int ta, int tb, int k) {
        using mlbased_core::BmmaLoads;
        const auto Dv = sm.get<typename S::D>(); const auto Ov = sm.get<typename S::OB>(); const auto Yv = sm.get<typename S::X>();
        HB16x2 wps[4];   // PS n-blocks k | k + 4, per K16 step
        ML_UNROLL for (int kc = 0; kc < 4; ++kc) wps[kc].load_from(cols_k_k4<16>(P.ps.get_view(lane), k, 16 * kc));
        HAcc2 cg_a, cg_b;   // [value | gate] columns of column tile k
        {
            const auto wvg = mlbased_core::load_tensor<QB64x2>(cols_k_k4(sm.get<typename S::WPw>().get_view_shared(lane), k));
            cg_a = mlbased_core::bmma<BmmaLoads::KOuter>(a_tiles(Dv, ta, lane), wvg, HAcc2{}.clear());
            if (TWO) cg_b = mlbased_core::bmma<BmmaLoads::KOuter>(a_tiles(Dv, tb, lane), wvg, HAcc2{}.clear());
        }
        {
            const auto vs = blk::frag_cols(V.pw_s, 16 * k, lane), vb = blk::frag_cols(V.pw_b, 16 * k, lane);
            const auto gs = blk::frag_cols(V.pw_s, 64 + 16 * k, lane), gb = blk::frag_cols(V.pw_b, 64 + 16 * k, lane);
            const auto ib16 = blk::cols_h2(blk::frag_cols(V.ibeta, 16 * k, lane), 1.f), bo16 = blk::cols_h2(blk::frag_cols(V.beta, 16 * k, lane), blk::vec_at(V.inv, 3));
            blk::pw_geglu_epi(Ov, ta, k, lane, cg_a.mma[0][0], cg_a.mma[0][1], vs, vb, gs, gb, ib16, bo16);
            if (TWO) blk::pw_geglu_epi(Ov, tb, k, lane, cg_b.mma[0][0], cg_b.mma[0][1], vs, vb, gs, gb, ib16, bo16);
        }
        quad_sync();
        HAcc co_a, co_b;
        {
            const auto wo = mlbased_core::load_tensor<QB64>(sm.get<typename S::WOut>().get_view_shared(lane).template slice<C, 16>({0, 16 * k}));
            co_a = mlbased_core::bmma<BmmaLoads::PerK>(a_tiles(Ov, ta, lane), wo, HAcc{}.clear());
            if (TWO) co_b = mlbased_core::bmma<BmmaLoads::PerK>(a_tiles(Ov, tb, lane), wo, HAcc{}.clear());
        }
        {   // Y (fp16, the X region) = out_pw + U1 residual
            const auto os = blk::frag_cols(V.out_s, 16 * k, lane), ob = blk::frag_cols(V.out_b, 16 * k, lane);
            if (TWO) blk::out_residual_epi(Yv, tb, k, lane, co_b.mma[0][0], os, ob, u1.x[1]);
            blk::out_residual_epi(Yv, ta, k, lane, co_a.mma[0][0], os, ob, u1.x[TWO ? 0 : (ta >= 4 ? 1 : 0)]);
        }
        quad_sync();
        trigger_at(kTrigPs);
        const PsAcc cp_a = ps_linear(wps, ta, k);
        PsAcc cp_b;
        if (TWO) cp_b = ps_linear(wps, tb, k);
        encode_store_ps2<true>(cp_a.acc[0], k, V.p2, ps2, 16 * ta, lane);
        if (TWO) encode_store_ps2<true>(cp_b.acc[0], k, V.p2, ps2, 16 * tb, lane);
    }
    // ps_linear (FP16): Y rows of tile mt x the n-blocks k, k + 4 (f32 accumulate from the bias)
    BLK_DEV PsAcc ps_linear(const HB16x2 (&w)[4], int mt, int k) const {
        const auto Yv = sm.get<typename S::X>();
        PsAcc acc;
        ML_UNROLL for (int h = 0; h < 2; ++h) { const auto b = blk::frag_cols(V.ps_b, 16 * (k + 4 * h), lane); const float2 bv[2] = {b.v[0], b.v[1]}; acc.acc[0][h].fill_cols(bv); }
        ML_UNROLL for (int kc = 0; kc < 4; ++kc)   // K16 steps: the Y tile of step kc times both n-blocks
            acc = bmma(mlbased_core::load_tensor<HA16>(mlbased_core::tiles<16, 16>([&](int, int) { return Yv.load_from(16 * mt, 16 * kc, lane); })), w[kc], acc);
        return acc;
    }
};

template <int KK, int TRIG = kTrigBlock8, int PRE = 1, bool MW = false>
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(NTHREADS, 1)
k78_kernel(const Params* __restrict__ P, const void* ps1, const __half* __restrict__ s1, void* ps2, const Geo Gp, const mlc::PlanCtx pc) {
    CPROBE_SCOPE(3);
    K78Layer<KK, TRIG, PRE, MW>(P, ps1, s1, ps2, Gp, threadIdx.x, blockIdx.x).forward(pc);   // ids read here: their launch-bound ranges
}
#endif  // __CUDACC__
}  // namespace k78
}  // namespace mlchest

#include "chain_params.h"   // parameter packing (host)

namespace mlchest {
namespace k78 {
// ================================================================================================ host: geometry and launch
// a group of ns samples fits a cluster when its BlockDense window holds at most nrows rows (<= N_ROWS; the default policy keeps
// kGroupRows, larger groups are an explicit choice of the caller)
inline bool group_ok(const Geo& G, int ns, int nrows = K78Config::kGroupRows) {
    const int na = (ns + 1) / 2;
    return ns * G.L2 <= GMAX && ns * (G.L2 + 1 + TSEG - 1) <= TROWS && (ns == 1 || (na * (G.L1 + 2 * HK) <= nrows && na * G.L1 <= CR));
}
// samples per cluster group: 2 at k <= 6, more while the groups exceed one wave of clusters (groups of at most nrows BlockDense rows)
inline Geo make_geo(int B, int H, int spu_req = 0, int sms = 82, int nrows = K78Config::kGroupRows, bool bal = false) {
    Geo G{B, H / 64, 8 * (H / 64), 2 * (H / 64), 1, 0};
    if (spu_req > 0) G.spu = spu_req;
    else {
        int spu = 1;
        if (G.k <= 6 && B >= 2 && group_ok(G, 2, nrows)) spu = 2;
        while (spu < B && (B + spu - 1) / spu > sms / 2 && group_ok(G, spu + 1, nrows)) ++spu;
        G.spu = spu;
    }
    G.ngroups = (B + G.spu - 1) / G.spu;
    // balanced (multi-wave): groups that take more than one round of the sms / 2 clusters are re-cut into whole rounds of groups of
    // spu | spu - 1 samples (largest first), so the last round is not a partial one of full groups (F 256, B 320: 54 groups of 6 -> 82
    // of 4 | 3, K78 -5.5 us); one round stays as it is (re-cutting it into a full grid only delays G4's start)
    const int slots = std::max(1, sms / 2);
    if (bal && spu_req <= 0 && G.ngroups > slots) {
        const int ng = std::min(B, (G.ngroups + slots - 1) / slots * slots);
        G.spu = (B + ng - 1) / ng; G.ngroups = ng; G.nbig = B - ng * (G.spu - 1);
        if (G.nbig == ng) G.nbig = 0;
    }
    return G;
}
inline bool geo_ok(const Geo& G, int nrows = K78Config::kGroupRows) {
    if (G.B < 1 || G.k < 1 || G.k > kVarHMaxK || nrows > N_ROWS || !group_ok(G, std::min(G.spu, G.B), nrows)) return false;
    for (int g = 0; g < G.ngroups; ++g) if (!group_ok(G, cta_of(G, g, 0).ns, nrows)) return false;
    return true;
}
#if defined(__CUDACC__) && MLC_LAUNCHES(MLC_FAM_K78)
struct Args { const Params* dev; const void* ps1; const __half* s1; void* ps2; };
template <int KC, int TRIG, int PRE, bool MW = false>
inline cudaError_t launch_k(const Args& a, const Geo& G, cudaStream_t s, bool pdl, const mlc::LaunchCtx& lx) {
    constexpr size_t smem = Smem::BYTES;
    return skf8::launch_ex(k78_kernel<KC, TRIG, PRE, MW>, dim3(2 * G.ngroups), dim3(NTHREADS), smem, s, pdl, lx.hc, a.dev, a.ps1, a.s1, a.ps2, G, lx.pc);
}
// compile-time-k kernels of the plan grids (k = 3 / 6 / 12 / 26) for the policy schedule (pol_trig(k), pre 1) at the policy group
// size; the multi-wave groups of k 3 / 6 / 12 (any group size, balanced groups: MW instances, F 768, B 640: K78 -1.5 us against the
// generic-k kernel, which is no longer instantiated); any other geometry / schedule: cudaErrorInvalidValue
template <int... KS>
inline cudaError_t launch_m(const Args& a, const GeoH& G, cudaStream_t s, bool pdl, const mlc::LaunchCtx& lx, std::integer_sequence<int, KS...>) {
    cudaError_t r = cudaErrorInvalidValue;
    const Geo g = G;
    if (G.nbig == 0 && G.spu == hot_spu(G.k) && G.pre == 1 && G.trig == pol_trig(G.k) && (G.k < kVarHMaxK || is_full(G)) &&
        ((G.k == KS ? (r = launch_k<KS, pol_trig(KS), 1>(a, g, s, pdl, lx), true) : false) || ...))
        return r;
    if (G.pre != 1) return r;
    // multi-wave k 26 (one chain): one sample per cluster, the trigger after the reduce exchange
    if (is_full(G) && G.nbig == 0 && G.trig == kTrigAfterExchange) return launch_k<kVarHMaxK, kTrigAfterExchange, 1>(a, g, s, pdl, lx);
    // multi-wave groups at the plan grids k 3 / 6 / 12: compile-time k, runtime group sizes
    if (G.trig == pol_trig(G.k) && ((G.k == 3 ? (r = launch_k<3, pol_trig(3), 1, true>(a, g, s, pdl, lx), true) : false) ||
                                    (G.k == 6 ? (r = launch_k<6, pol_trig(6), 1, true>(a, g, s, pdl, lx), true) : false) ||
                                    (G.k == 12 ? (r = launch_k<12, pol_trig(12), 1, true>(a, g, s, pdl, lx), true) : false)))
        return r;
    return cudaErrorInvalidValue;
}
inline cudaError_t launch_t(const Args& a, unsigned mode, const GeoH& G, cudaStream_t s, bool pdl, const mlc::LaunchCtx& lx = {}) {
    const auto ks = std::integer_sequence<int, 3, 6, 12, 26>{};
    if (mode != M_HSQRT) return cudaErrorInvalidValue;   // (rejected by the packer at init)
    return launch_m(a, G, s, pdl, lx, ks);
}
#endif  // __CUDACC__
}  // namespace k78

// ================================================================================================ public API
using K78Host = k78::Params;
// PS1 [B][L1][64] fp16; S1 fp16; PS2 [B][L0][32] fp16; lx: plan context + host cache
struct K78Bufs { const void* ps1; const __half* s1; void* ps2; mlc::LaunchCtx lx{}; };
struct K78Opt { int spu = 0; int trig = -1; int pre = -1; int rows = 0; bool bal = false; };   // -1: policy (trig pol_trig(k), pre 1); rows: group window (0: kGroupRows); bal: balanced groups above one round (make_geo)
// device parameter block: the Params and a reserve keeping the block's device footprint at the v3.3.2 layout's 252.9 KiB (the
// in-chain latency depends on where the activation buffers allocated after it land: a 68 KB smaller block cost +1.2 us at F 384)
struct K78DevBlock { K78Host p; unsigned char reserve[258944 - sizeof(K78Host)]; };
struct K78Dev { mlbased_core::StagingBuffer<K78DevBlock> buf{0}; const K78Host* p = nullptr; unsigned mode = 0; };
inline unsigned k78_pack(const Blob& params, K78Host& host, const Blob* aux = nullptr) { return k78::pack(params, aux, host); }
inline k78::GeoH k78_geo(int B, int H, const K78Opt& o = K78Opt{}, const mlc::HostCache* hc = nullptr) {
    k78::GeoH g;
    static_cast<k78::Geo&>(g) = k78::make_geo(B, H, o.spu, mlc::sm_count(hc), o.rows > 0 ? o.rows : k78::K78Config::kGroupRows, o.bal);
    g.trig = o.trig >= 0 ? o.trig : k78::pol_trig(H / 64);
    g.pre = o.pre >= 0 ? o.pre : 1;
    return g;
}
inline cudaError_t k78_upload(const K78Host& h, K78Dev& d, cudaStream_t stream) {   // host staging -> device (owned by d)
    d.buf = mlbased_core::StagingBuffer<K78DevBlock>(1);
    d.buf.data_host()->p = h;
    d.mode = h.mode;
    const cudaError_t e = d.buf.copy_host_to_device(stream);
    if (e == cudaSuccess) d.p = &d.buf.data_device()->p;
    return e;
}
#if defined(__CUDACC__) && MLC_LAUNCHES(MLC_FAM_K78)
inline cudaError_t k78_launch(const K78Dev& dev, const K78Bufs& b, int B, int H, cudaStream_t stream, bool pdl = false, const K78Opt* opt = nullptr) {
    if (B < 1 || !varh_valid(H)) return cudaErrorInvalidValue;
    const k78::GeoH g = k78_geo(B, H, opt ? *opt : K78Opt{}, b.lx.hc);
    if (!k78::geo_ok(g, k78::N_ROWS)) return cudaErrorInvalidValue;   // (any group the BlockDense window holds)
    return k78::launch_t({dev.p, b.ps1, b.s1, b.ps2}, dev.mode, g, stream, pdl, b.lx);
}
#endif
}  // namespace mlchest

#endif  // CUPHY_ML_CHEST_MODEL_CHAIN_KERNELS_K78_CUH
