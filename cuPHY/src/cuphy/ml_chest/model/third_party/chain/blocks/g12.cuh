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

#ifndef CUPHY_ML_CHEST_MODEL_CHAIN_BLOCKS_G12_CUH
#define CUPHY_ML_CHEST_MODEL_CHAIN_BLOCKS_G12_CUH

// G12 layer blocks (kernels/g12.cuh: G1, K2, G12):
//   enc0     enc0 swin window (C32 win16), the G1 / G12 fragment buffers
//   g1phase     G1 embed + enc0 parameter structs and the G1 shared-memory layout
//   embed    the embed stage views (X0 / output rows)
//   k2phase   the K2 FP8 engine (enc1 swin C64 win16, PM, PS), its parameters, barriers and shared-memory regions.
#include "chain_blocks.cuh"

// ================================================================================================ G12 blocks: enc0 swin window
// enc0 swin block (K1, FP16 Q-ops): one 16-token x 32-channel window per warp, everything in registers.  Used by G1 and G12.
// Parameters: four smem segments (bulk copies, one mbarrier each) holding the B / A / C fragments as HParamSharedView tiles.
// Arithmetic (every rounding point explicit; mxkn_g1.py reproduces it bit-exactly):
//   N1  = hfma2(E, s1, b1)                                         s1 = fp16(f32(1/sqrt(sq+1e-3)) * w), b1 = fp16(b)   (PN1)
//   Q|K = chain_kc(N1 . Wqk^T), 2 k16 steps, C = 0                 Wq rows = fp16(f32(W * query_scale[head]))
//   V^T = chain_kc(Wv . N1^T) (== V transposed bit-exactly)
//   S   = Q_h . K_h^T + abias_h;  e = exp bit-trick;  P = hmul2(e, fp16(rcp.approx.ftz(max(sum e, 6.2e-5))));  O_h = P . V_h
//   y   = chain_h(O_h . Wout_h^T) + to_out.bias;  X1 = guard_attn(y + E)
//   N2  = hfma2(X1, s2, b2);  H = gelu_h(chain_kc(N2 . W1^T) + net.0.bias)
//   y   = chain_j(H_j . W2_j^T) + net.2.bias;  S0 = guard_ffn(y + X1)
//   guard: smooth sqrt (fp32 RN, hybrid-sqrt spec)
// Issue order (HMMA / ldmatrix are volatile asm, kept in source order): both heads' scores, head-0 softmax / P.V / partial to_out,
// head-1 softmax / P.V / rest of to_out; guard + PN2 + net.0 k-step per residual tile; GELU; net.2 per output tile.


namespace mlchest {
namespace g1phase {
// ------------------------------------------------------------------------------------------------ parameter segments
// fp16 weight tiles (16 x 16, 512 B, tile-row-major) as ParamBuffers with their logical extents
template <int... E> using HBufB = mlbased_core::HParamBufferB<E...>;
template <int... E> using HBufA = mlbased_core::HParamBufferA<E...>;
struct alignas(16) K1A0 {                   // segment 0: PN1 + to_qkv + attention bias
    uint4 pn1[4][2];                        // [t][scale | bias]: half2 of channel pairs slotE(t, q), q = 0..3
    HBufB<4, 32, 16> wqk;                   // [Q0 Q1 K0 K1][K = kc 2 x 16][N 16]
    HBufA<2, 16, 32> wv;                    // [head][M 16][K = kc 2 x 16]  (V^T = Wv . N1^T)
    HBufA<2, 16, 16> abias;                 // [head] C tiles
};
struct alignas(16) K1A1 {                   // segment 1: to_out + guard #attn + PN2
    HBufB<2, 32, 16> wout;                  // [nn][K = head 2 x 16][N 16]
    uint4 bout[2][4];                       // [nn][t] C bias fragment regs {c, c, c8, c8}: c = cols 2t,2t+1, c8 = 8+2t,9+2t
    uint4 ga[4][3][4];                      // [pair q][j][t]: poly j0 f32 (hi0 hi1 s_hi0 s_hi1), j1 f32 (nb_hi0 nb_hi1 kk_hi0 kk_hi1),
                                            //   j2 half2 (lo, s_lo, kk_lo, 0); smooth j0 f32 (hi0 hi1 thi^2), j1 f32 (lo0 lo1 tlo^2)
    uint4 pn2[4][2];
};
struct alignas(16) K1F0 {                   // segment 2: net.0 + GELU
    HBufB<4, 32, 16> w1;                    // [hidden tile j][K = kc 2 x 16][N 16]
    uint4 b1[4][4];
    uint4 gelu;                             // half2 lim, k0, k1, k2
};
struct alignas(16) K1F1 {                   // segment 3: net.2 + guard #ffn
    HBufB<2, 64, 16> w2;                    // [nn][K = hidden chunk 4 x 16][N 16]
    uint4 b2[2][4];
    uint4 gf[4][3][4];
};
}  // namespace g1phase

namespace enc0 {
#if defined(__CUDACC__)
using swin16::FragA; using swin16::u2h; using swin16::h2u; using swin16::WinT32; using swin16::WinT64;
// weight tiles of the segments: the ParamBuffers' native views at the warp lane (get_view_shared(lane), logical extents), read as
// tensors (segments land once per CTA, ordered by the segment mbarrier waits)
using mlbased_core::load_tensor; using mlbased_core::bmma; using mlbased_core::BmmaLoads;
using swin16::zeros; using swin16::cbias_view;
// ------------------------------------------------------------------------------------------------ fragment arithmetic
using HA16 = mlbased_core::HTensorA<16, 16>;
__device__ __forceinline__ FragA pn_tile(const uint4 (&pn)[2], const FragA& X, int nn) {
    const uint4 sv = pn[0], bv = pn[1];
    const uint ss[4] = {sv.x, sv.y, sv.z, sv.w}, bb[4] = {bv.x, bv.y, bv.z, bv.w};
    FragA N;
#pragma unroll
    for (int i = 0; i < 4; ++i) N.reg[0][i] = h2u(__hfma2(u2h(X.reg[0][i]), u2h(ss[2 * nn + (i >> 1)]), u2h(bb[2 * nn + (i >> 1)])));
    return N;
}
__device__ __forceinline__ uint exp2h(uint s) {   // ref12 exp_approx (no contraction: mul_rn then add)
    __half2 t = __hadd2(__hmul2_rn(u2h(s), __float2half2_rn(0.044921875f)), __float2half2_rn(1.30078125f));
    t = __hmin2(__hmax2(t, __float2half2_rn(1.03125f)), __float2half2_rn(1.5693359375f));
    return h2u(t) * 32u + (0u - 0x3C003C00u * 32u);
}
__device__ __forceinline__ uint gelu_h(uint hp, const uint4 c) {   // lim, k0, k1, k2
    const __half2 x = u2h(hp), lim = u2h(c.x);
    const __half2 y = __hmin2(__hmax2(x, __hneg2(lim)), lim);
    const __half2 t1 = __hfma2(u2h(c.w), __habs2(y), u2h(c.z));
    const __half2 t2 = __hfma2(y, t1, u2h(c.y));
    return h2u(__hmul2_rn(x, t2));
}
// softmax of one head's score tile -> P (fp16): e = exp bit-trick (x key mask km); per lane s = (e[2t] + e[2t+8]) + (e[2t+1] + e[2t+9]),
// r = (s_t + s_t^1) + (s_t^2 + s_t^3) (shfl xor 1, 2), inv = fp16(rcp.approx.ftz(max(f32(r), 6.2e-5))), P = hmul2(e, inv)
__device__ __forceinline__ HA16 softmax_p(const HA16& St, uint2 km) {
    const FragA& S = St.mma[0][0];
    FragA E;
#pragma unroll
    for (int i = 0; i < 4; ++i) E.reg[0][i] = exp2h(S.reg[0][i]);
#pragma unroll
    for (int i = 0; i < 4; ++i) E.reg[0][i] = h2u(__hmul2(u2h(E.reg[0][i]), u2h((i & 2) ? km.y : km.x)));
    const __half2 a = __hadd2(u2h(E.reg[0][0]), u2h(E.reg[0][2])), b = __hadd2(u2h(E.reg[0][1]), u2h(E.reg[0][3]));   // rows g, g+8
    __half2 sm = __hadd2(__lows2half2(a, b), __highs2half2(a, b));
    sm = __hadd2(sm, u2h(__shfl_xor_sync(0xffffffffu, h2u(sm), 1)));
    sm = __hadd2(sm, u2h(__shfl_xor_sync(0xffffffffu, h2u(sm), 2)));
    const float2 sf = __half22float2(sm);
    const __half2 inv = __floats2half2_rn(chainrt::rcp_approx(fmaxf(sf.x, 6.2e-5f)), chainrt::rcp_approx(fmaxf(sf.y, 6.2e-5f)));
    const __half2 il = __low2half2(inv), ih = __high2half2(inv);
    HA16 Pm;
#pragma unroll
    for (int i = 0; i < 4; ++i) Pm.mma[0][0].reg[0][i] = h2u(__hmul2_rn(u2h(E.reg[0][i]), (i & 1) ? ih : il));
    return Pm;
}

// ------------------------------------------------------------------------------------------------ guards
// guard of residual tile nn (channel pairs q = 2nn, 2nn+1) in place; gc = [pair q][j][t] (K1A1::ga / K1F1::gf)
//   smooth: y = fp16_rn(smax(smin(v, hi, thi), lo, tlo)) in fp32, hybrid-sqrt spec (fp32 RN, this op order, no contraction,
//                  t2 = f32(t * t) from the host): smin = 0.5 ((v + hi) - sqrt((v - hi)^2 + thi2)), smax = 0.5 ((y1 + lo) + sqrt((y1 - lo)^2
//                  + tlo2)), with the 0.5 of smin folded into the smax side: y1' = 2 smin, d2 = fma(0.5, y1', -lo), s2 = fma(0.5, y1', lo)
//                  are the single roundings of y1 - lo / y1 + lo (0.5 y1' is exact) - bit-identical, one FMUL less
__device__ __forceinline__ void guard(FragA& V, const uint4 (&gc)[4][3][4], int nn, int t) {
#pragma unroll
    for (int qq = 0; qq < 2; ++qq) {
        const int q = 2 * nn + qq;
        const uint4 j0 = gc[q][0][t], j1 = gc[q][1][t];
        const float hi[2] = {__uint_as_float(j0.x), __uint_as_float(j0.y)}, th[2] = {__uint_as_float(j0.z), __uint_as_float(j0.w)};
        const float lo[2] = {__uint_as_float(j1.x), __uint_as_float(j1.y)}, tl[2] = {__uint_as_float(j1.z), __uint_as_float(j1.w)};
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int i = 2 * qq + r;
            const float2 v = __half22float2(u2h(V.reg[0][i]));
            const float vv[2] = {v.x, v.y};
            float o[2];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float d = __fsub_rn(vv[e], hi[e]), r1 = chainrt::sqrt_approx(__fadd_rn(__fmul_rn(d, d), th[e]));
                const float y1p = __fsub_rn(__fadd_rn(vv[e], hi[e]), r1);   // = 2 * smin
                const float d2 = __fmaf_rn(0.5f, y1p, -lo[e]), r2 = chainrt::sqrt_approx(__fadd_rn(__fmul_rn(d2, d2), tl[e]));
                o[e] = __fmul_rn(0.5f, __fadd_rn(__fmaf_rn(0.5f, y1p, lo[e]), r2));
            }
            V.reg[0][i] = h2u(__floats2half2_rn(o[0], o[1]));
        }
    }
}

// ------------------------------------------------------------------------------------------------ the window block
// one enc0 window per warp: X = E tiles (embed-native layout: tile nn col c = channel 16nn + c) -> O = S0 tiles.
// attn(): to X1 (after guard #attn), ffn(): X1 -> O, full(): both in the fused issue order (guard + PN2 + net.0 per residual tile).
// mid() runs after the to_qkv / V^T MMAs are issued (the E store: its smem round trip hides under tensor work).
struct Window {
    const g1phase::K1A0& a;
    const g1phase::K1A1& b;
    const g1phase::K1F0& f;
    const g1phase::K1F1& g;
    int lane, t;
    __device__ __forceinline__ Window(const g1phase::K1A0& a_, const g1phase::K1A1& b_, const g1phase::K1F0& f_, const g1phase::K1F1& g_, int ln)
        : a(a_), b(b_), f(f_), g(g_), lane(ln), t(ln & 3) {}
    // rows [k0, k0 + K) of a [n-tile][K][N 16] B buffer as the [K][n-tile x 16] B view
    template <int K, class PB>
    __device__ __forceinline__ auto wrows(const PB& p, int k0) const {
        return p.get_view_shared(lane).template slice<PB::extent(0), K, 16>({0, k0, 0}).template permute<1, 0, 2>().template flatten<1, 2>();
    }
    // PN1, Q|K, V^T, scores, softmax, P.V, to_out: y = to_out output tiles (bias included)
    template <class Mid>
    __device__ __forceinline__ void attn_core(const WinT32& X, WinT32& y, Mid&& mid, uint2 km) const {
        using mlbased_core::bmma; using mlbased_core::HTensorA;
        WinT32 N1;
        N1.mma[0][0] = pn_tile(a.pn1[t], X.mma[0][0], 0);
        N1.mma[0][1] = pn_tile(a.pn1[t], X.mma[0][1], 1);
        // Q0 Q1 K0 K1 = N1 . Wqk ([K 32][4 x 16]);  V^T = Wv ([head x 16][K 32]) . N1^T
        const WinT64 QK = bmma<BmmaLoads::KFirst>(N1, wrows<32>(a.wqk, 0), zeros<WinT64>());
        const auto VT = bmma<BmmaLoads::KFirst>(a.wv.get_view_shared(lane).template flatten<0, 1>(), N1.transpose(), zeros<HTensorA<32, 16>>());
        mid();
        // S_h = Q_h . K_h^T + abias_h
        const auto abias = [&](int h) { return load_tensor<HA16>(a.abias.get_view_shared(lane).template slice<1, 16, 16>({h, 0, 0}).template squeeze<0>()); };
        const HA16 S0h = bmma(QK.template slice<16, 16>({0, 0}), QK.template slice<16, 16>({0, 32}).transpose(), abias(0));
        const HA16 S1h = bmma(QK.template slice<16, 16>({0, 16}), QK.template slice<16, 16>({0, 48}).transpose(), abias(1));
        // O_h = P_h . V_h;  y = sum_h O_h . Wout_h ([K = head rows 16][N 32]) + to_out.bias
        const HA16 O0 = bmma(softmax_p(S0h, km), VT.template slice<16, 16>({0, 0}).transpose(), zeros<HA16>());
        y = bmma<BmmaLoads::KFirst>(O0, wrows<16>(b.wout, 0), cbias_view(b.bout, t));
        const HA16 O1 = bmma(softmax_p(S1h, km), VT.template slice<16, 16>({16, 0}).transpose(), zeros<HA16>());
        y = bmma<BmmaLoads::KFirst>(O1, wrows<16>(b.wout, 16), y);
    }
    // residual tile nn of the attention half: X1 = guard_attn(y + X)
    __device__ __forceinline__ void residual1(const FragA& y, const FragA& X, FragA& X1, int nn) const {
#pragma unroll
        for (int i = 0; i < 4; ++i) X1.reg[0][i] = h2u(__hadd2(u2h(y.reg[0][i]), u2h(X.reg[0][i])));
        guard(X1, b.ga, nn, t);
    }
    // net.0 k-step nn: H += PN2(X1_nn) . W1 rows 16 nn ([K 16][hidden 64]) (bias at k-step 0)
    __device__ __forceinline__ void net0_step(const FragA& X1, WinT64& Hh, int nn) const {
        HA16 N2;
        N2.mma[0][0] = pn_tile(b.pn2[t], X1, nn);
        if (nn == 0) Hh = bmma<BmmaLoads::KFirst>(N2, wrows<16>(f.w1, 0), cbias_view(f.b1, t));
        else Hh = bmma<BmmaLoads::KFirst>(N2, wrows<16>(f.w1, 16 * nn), Hh);
    }
    // GELU, net.2, residual, guard #ffn
    __device__ __forceinline__ void ffn_tail(WinT64& Hh, const WinT32& X1, WinT32& O) const {
        const uint4 gcst = f.gelu;
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) Hh.mma[0][j].reg[0][i] = gelu_h(Hh.mma[0][j].reg[0][i], gcst);
#pragma unroll
        for (int nn = 0; nn < 2; ++nn) {
            // output tile nn: H . W2_nn ([K = hidden 64][N 16]) + net.2.bias
            const HA16 z = bmma<BmmaLoads::PerK>(Hh, g.w2.get_view_shared(lane).template slice<1, 64, 16>({nn, 0, 0}).template squeeze<0>(), cbias_view(g.b2[nn], t));
#pragma unroll
            for (int i = 0; i < 4; ++i) O.mma[0][nn].reg[0][i] = h2u(__hadd2(u2h(z.mma[0][0].reg[0][i]), u2h(X1.mma[0][nn].reg[0][i])));
            guard(O.mma[0][nn], g.gf, nn, t);
        }
    }
    template <class Mid>
    __device__ __forceinline__ void attn(const WinT32& X, WinT32& X1, Mid&& mid, uint2 km) const {
        WinT32 y;
        attn_core(X, y, mid, km);
#pragma unroll
        for (int nn = 0; nn < 2; ++nn) residual1(y.mma[0][nn], X.mma[0][nn], X1.mma[0][nn], nn);
    }
    __device__ __forceinline__ void ffn(const WinT32& X1, WinT32& O) const {
        WinT64 Hh;
#pragma unroll
        for (int nn = 0; nn < 2; ++nn) net0_step(X1.mma[0][nn], Hh, nn);
        ffn_tail(Hh, X1, O);
    }
    template <class Mid>
    __device__ __forceinline__ void full(const WinT32& X, WinT32& O, Mid&& mid, uint2 km) const {
        WinT32 y, X1;
        WinT64 Hh;
        attn_core(X, y, mid, km);
#pragma unroll
        for (int nn = 0; nn < 2; ++nn) {   // nn = residual tile = net.0 k-step
            residual1(y.mma[0][nn], X.mma[0][nn], X1.mma[0][nn], nn);
            net0_step(X1.mma[0][nn], Hh, nn);
        }
        ffn_tail(Hh, X1, O);
    }
};
#endif  // __CUDACC__
}  // namespace enc0
}  // namespace mlchest

// ================================================================================================ G12 blocks: embed
// G1 embed block (K0, FP16): X0 [B][H][8] fp16 -> D [B][L0][16], E (the enc0 window input, registers) for the CTA's window range.
// Window range: the B * 2k enc0 windows are flattened sample-major; a CTA owns [g0, g1) (W windows, possibly spanning samples).  Each
// sample piece is a segment with its own halo rows (dconv zero pad / BlockDense replicate pad never cross a sample); segment s with nw
// windows owns nw + 1 m-tiles of 16 staging rows, so a CTA runs Tc = Wc + nseg m-tiles.
//   stage 1 (all threads): X0 rows -> s2d (H) and PN affine + hard clamp (P)
//   stage 2 (warp m = m-tile m): dconv 3 taps (zero pad) -> c64 -> dpw -> selfgate -> + s2d -> c64 -> D
//   stage 3 (window warp): BlockDense 3 taps (sample-edge replicate) -> c64 -> body_pw -> selfgate -> c64 = E tile in registers
//   D rows: copied from D by the spare warps (coalesced 16 B stores)
// Staging rows: fp16 rows of kSt words (16 channels + pad, 48 B: conflict-free ldmatrix / stmatrix), RowMappedView aliases.


namespace mlchest {
namespace g1phase {
struct alignas(16) G1Pre { uint4 ps2[2], pb2[2], lo2[2], hi2[2]; };   // stage-1 PN affine + hard-clamp bounds: half2 per s2d channel pair
// G1 parameter buffer: K1 segments (bulk copies, mbarriers 0..3), embed segments (mbarrier 4 = stage 2 + all biases, 5 = stage 3 +
// stage-1 constants (read with __ldg from global) + the guard family tag (checked against the kernel instance at entry))
struct alignas(16) K1Segs { K1A0 a0; K1A1 a1; K1F0 f0; K1F1 f1; };
struct alignas(16) G1Emb2 {
    HBufB<3, 16, 16> bconv;                 // dconv [tap][K = in 16][N = out 16]
    HBufB<16, 16> bpw;                      // dpw [K 16][N 16]
    uint2 Cb[6][4];                         // C biases {lo, hi}: 0 dconv, 1 dpw, 2-3 BlockDense (nb 0, 1), 4-5 body_pw
};
struct alignas(16) G1Emb3 {
    HBufB<3, 16, 32> bbd;                   // BlockDense [tap][K 16][N = nb 2 x 16]
    HBufB<32, 32> bpw2;                     // body_pw [K = q 2 x 16][N = nb 2 x 16]
    G1Pre pre;
    uint4 meta;                             // x = guard family (2 smooth sqrt, the only one supported)
};
struct G1Sources;   // the G1 tensors of the params blob (blob splitter g1_sources, chain_params.h)
struct alignas(16) G1Dev {
    K1Segs k1;
    G1Emb2 e2;
    G1Emb3 e3;
    // host (chain_params.h): the ParamBuffers of each module from the blob tensors
    void copy_embed_from_blob(const G1Sources& s);                          // embed.proj (K0)
    void copy_enc0_from_blob(const G1Sources& s);                           // enc_stages.0.swin.block norms / attention / FFN (K1)
    void copy_enc0_guards_from_blob(const G1Sources& s);   // its residual guards (smooth sqrt; anything else throws)
};
// mbarriers of the G1 parameter segments: 0..3 = K1 A0 A1 F0 F1, 4 = embed stage 2 (+ biases), 5 = embed stage 3 (one bulk copy each)
using G1Bars = mlbased_core::MBarrierSet<6>;
// G1 smem: the parameter buffer image (K1 segments, embed segments), then the staging rows P (16 T + 2 rows: stage-1 output, later
// the per-warp E / S0 store scratch) and D (16 T rows: stage-2 output) at run-time row offsets; H (the s2d rows) = D one row back
struct G1Layout {
    static constexpr int kSt = 12;    // staging row stride (32-bit words): 16 fp16 channels + pad (48 B: conflict-free ldmatrix / stmatrix)
    static constexpr int kMaxT = 27, kMaxW = 26, kThreads = 32 * kMaxT;
    using StRows = mlbased_core::RowMappedView<mlbased_core::DType::F16, mlbased_core::RowIdentity, mlbased_core::RowSwizzle::None, 4 * kSt>;
    template <size_t O, class V, size_t N = 0> using R = mlbased_core::SmemRegion<O, V, N>;
    template <class T> using Obj = mlbased_core::SmemObject<T>;
    using K1 = R<0, Obj<K1Segs>, sizeof(K1Segs)>;
    using E2 = mlbased_core::SmemAfter<K1, Obj<G1Emb2>, sizeof(G1Emb2)>;
    using E3 = mlbased_core::SmemAfter<E2, Obj<G1Emb3>, sizeof(G1Emb3)>;
    using BARS = mlbased_core::SmemAfter<E3, G1Bars, G1Bars::size(), 8>;
    using P = mlbased_core::SmemAfter<BARS, StRows, 0, 128>;
    static constexpr int kK1EarlyW = 8;   // CTAs with <= this many windows issue the K1 segments at entry (v6 r12), others after phase A
};
static_assert(G1Layout::E2::kOffset == offsetof(G1Dev, e2) && G1Layout::E3::kOffset == offsetof(G1Dev, e3) && sizeof(G1Emb2) % 16 == 0 &&
              sizeof(G1Emb3) % 16 == 0 && offsetof(K1Segs, a1) % 16 == 0 && offsetof(K1Segs, f0) % 16 == 0 && offsetof(K1Segs, f1) % 16 == 0,
              "bulk copy layout");
}  // namespace g1phase
using g1phase::G1Dev;

namespace embed {
#if defined(__CUDACC__)
using swin16::FragA; using swin16::u2h; using swin16::h2u; using swin16::WinT32;
using mlbased_core::HMMAMatrixA;
using g1phase::G1Layout;
constexpr int kSt = G1Layout::kSt;
using mlbased_core::bmma; using mlbased_core::BmmaLoads; using mlbased_core::tiles; using enc0::HA16; using swin16::cbias_view;
// staging rows (P, H, D; per-warp output tiles) and the global tensors: X0 [B H][8] (fine rows), E / S0 [B L0][32], D [B L0][16]
using StRows = G1Layout::StRows;
using StClamp = mlbased_core::RowMappedView<mlbased_core::DType::F16, mlbased_core::RowClamp, mlbased_core::RowSwizzle::None, 4 * kSt>;
using X0Rows = mlbased_core::HTensorViewRd<2>;
using ORows = mlbased_core::HTensorViewWr<2>;

// ------------------------------------------------------------------------------------------------ fp16 elementwise
__device__ __forceinline__ HMMAMatrixA mkA(unsigned a, unsigned b, unsigned c, unsigned d) {
    HMMAMatrixA m; m.reg[0][0] = a; m.reg[0][1] = b; m.reg[0][2] = c; m.reg[0][3] = d; return m;
}
__device__ __forceinline__ HMMAMatrixA mkC(const uint2& v) { return mkA(v.x, v.x, v.y, v.y); }   // C bias {lo, hi}
__device__ __forceinline__ __half2 c64h(__half2 v) { return __hmax2(__hmin2(v, __float2half2_rn(64.f)), __float2half2_rn(-64.f)); }
__device__ __forceinline__ unsigned clamp64h2(unsigned u) {
    __half2 v = u2h(u);
    v = __hmax2(__hmin2(v, __floats2half2_rn(64.f, 64.f)), __floats2half2_rn(-64.f, -64.f));
    return h2u(v);
}
// selfgate with the [0,1] clamp by the fma's saturation; multiply without contraction (emulation-exact)
__device__ __forceinline__ __half2 sg_sat(__half2 x) { return __hmul2_rn(x, __hfma2_sat(x, __float2half2_rn(1.f / 6.f), __float2half2_rn(0.5f))); }
__device__ __forceinline__ __half2 sg_c64(__half2 y) { return __hmin2(sg_sat(y), __float2half2_rn(64.f)); }

// ------------------------------------------------------------------------------------------------ window range (CTA tile pool)
// segment s of a CTA's window range [g0, g1): sample b0 + s, windows [ws, ws + nw) of that sample, first m-tile mbase
struct SegI { int b, ws, nw, mbase; bool tail; };
__device__ __forceinline__ SegI seg_info(int s, int g0, int g1, int b0, int w0, int nws) {
    SegI r;
    r.b = b0 + s;
    r.ws = s == 0 ? w0 : 0;
    const int gs = r.b * nws + r.ws, se = (r.b + 1) * nws, ge = min(g1, se);
    r.nw = ge - gs;
    r.mbase = gs - g0 + s;
    r.tail = ge == se;   // segment ends at the sample end (replicate pad on the bottom)
    return r;
}
// the CTA's windows [g0, g0 + Wc) of the flattened sample * nws + window axis (the tile pool of enc0 windows: CTA c takes the
// contiguous range [c W, c W + W)); Div: window -> sample (chainrt::TileDiv: compile-time nws or the magic division)
template <class Div>
struct WindowRange {
    Div divn;
    int nws, g0, g1, Wc, b0, w0, nseg, Tc;
    __device__ __forceinline__ WindowRange(Div d, int nws_, int g0_, int wc, bool one_seg) : divn(d), nws(nws_), g0(g0_), g1(g0_ + wc), Wc(wc) {
        b0 = divn(g0); w0 = g0 - b0 * nws;
        nseg = one_seg ? 1 : divn(g1 - 1) - b0 + 1;
        Tc = Wc + nseg;
    }
    __device__ __forceinline__ SegI seg(int s) const { return seg_info(s, g0, g1, b0, w0, nws); }
    // sample-edge replicate rows of segment si's BlockDense taps (staging rows D)
    __device__ __forceinline__ StClamp dtap(const StRows& Dv, const SegI& si) const {
        const int mrow = 16 * si.mbase;
        return Dv.with_map(mlbased_core::RowClamp{mrow + (si.ws == 0 ? 1 : 0), mrow + (si.tail ? 16 * si.nw : 16 * si.nw + 1)});
    }
};

// ------------------------------------------------------------------------------------------------ parameter segments
// one segment (CtaDst: the .shared::cta destination form, required in the setmaxnreg kernel)
template <bool CtaDst, class T>
__device__ __forceinline__ void copy_seg(const mlbased_core::SmemObject<T>& dst, const T& src, const g1phase::G1Bars& bars, int i) {
    if constexpr (CtaDst) mlbased_core::copy_async_cta(dst, src, bars, i);
    else mlbased_core::copy_async(dst, src, bars, i);
}
// K1 segments 0..3 / embed segments 4, 5
template <bool CtaDst>
__device__ __forceinline__ void issue_k1(const g1phase::G1Bars& bars, const mlbased_core::SmemObject<g1phase::K1Segs>& dst, const g1phase::K1Segs& src) {
    copy_seg<CtaDst>(mlbased_core::SmemObject<g1phase::K1A0>(&dst->a0), src.a0, bars, 0);
    copy_seg<CtaDst>(mlbased_core::SmemObject<g1phase::K1A1>(&dst->a1), src.a1, bars, 1);
    copy_seg<CtaDst>(mlbased_core::SmemObject<g1phase::K1F0>(&dst->f0), src.f0, bars, 2);
    copy_seg<CtaDst>(mlbased_core::SmemObject<g1phase::K1F1>(&dst->f1), src.f1, bars, 3);
}
template <bool CtaDst>
__device__ __forceinline__ void issue_emb(const g1phase::G1Bars& bars, const mlbased_core::SmemObject<g1phase::G1Emb2>& d2,
                                          const mlbased_core::SmemObject<g1phase::G1Emb3>& d3, const G1Dev& src) {
    copy_seg<CtaDst>(d2, src.e2, bars, 4);
    copy_seg<CtaDst>(d3, src.e3, bars, 5);
}

// ------------------------------------------------------------------------------------------------ stage 1
// thread tid -> staging row arow = tid >> 1 (8 channels hh = tid & 1) of the CTA's m-tile rows: source sample ab, s2d position apos
struct X0Row {
    int arow, hh, ab, apos;
    bool ainb;
    uint2 r0, r1;
};
template <class R>
__device__ __forceinline__ X0Row x0_row(const R& rg, int tid, int L0) {
    X0Row x;
    x.arow = tid >> 1; x.hh = tid & 1;
    x.ainb = false; x.ab = 0; x.apos = 0;
    if (rg.nseg == 1) {
        x.ab = rg.b0; x.apos = 16 * rg.w0 - 2 + x.arow;
        x.ainb = x.arow < 16 * rg.Wc + 4 && x.apos >= 0 && x.apos < L0;
    } else if (x.arow < 16 * rg.Tc) {
        int s = 0;
        while (s + 1 < rg.nseg && x.arow >= 16 * ((rg.b0 + s + 1) * rg.nws - rg.g0 + s + 1)) ++s;
        const SegI si = rg.seg(s);
        const int r = x.arow - 16 * si.mbase;
        x.ab = si.b; x.apos = 16 * si.ws - 2 + r;
        x.ainb = r < 16 * si.nw + 4 && x.apos >= 0 && x.apos < L0;
    }
    x.r0 = make_uint2(0u, 0u); x.r1 = x.r0;
    return x;
}
// the X0 row (a graph input: may be read before griddepcontrol.wait); sample base = work row0 x 64 fine positions
template <class Wk>
__device__ __forceinline__ void x0_load(X0Row& x, const X0Rows& X, const Wk& work, int H) {
    const X0Rows xs = X.window(chainrt::rows_of(work, x.ab, chainrt::ChainRows::kFine, H), H);
    x.r0 = xs.load_with({2 * x.apos, 4 * x.hh}, mlbased_core::view_ld::ReadOnly<uint2>{});
    x.r1 = xs.load_with({2 * x.apos + 1, 4 * x.hh}, mlbased_core::view_ld::ReadOnly<uint2>{});
}
// s2d (H) and PN affine + hard clamp max(min(v, hi), lo) (P) of the thread's row; zero rows past the last m-tile
__device__ __forceinline__ void stage1(const g1phase::G1Pre& pre, const X0Row& x, int Tc, const StRows& P, const StRows& Hs) {
    if (x.arow < 16 * Tc) {
        const int hh = x.hh;
        const uint4 a = __ldg(&pre.ps2[hh]), c = __ldg(&pre.pb2[hh]), l = __ldg(&pre.lo2[hh]), h = __ldg(&pre.hi2[hh]);
        const uint ps[4] = {a.x, a.y, a.z, a.w}, pb[4] = {c.x, c.y, c.z, c.w}, lo[4] = {l.x, l.y, l.z, l.w}, hi[4] = {h.x, h.y, h.z, h.w};
        unsigned hw[4], pw[4];
        hw[0] = __byte_perm(x.r0.x, x.r1.x, 0x5410); hw[1] = __byte_perm(x.r0.x, x.r1.x, 0x7632);
        hw[2] = __byte_perm(x.r0.y, x.r1.y, 0x5410); hw[3] = __byte_perm(x.r0.y, x.r1.y, 0x7632);
#pragma unroll
        for (int w = 0; w < 4; ++w)
            pw[w] = x.ainb ? h2u(__hmax2(__hmin2(__hfma2(u2h(hw[w]), u2h(ps[w]), u2h(pb[w])), u2h(hi[w])), u2h(lo[w]))) : 0u;
        if (x.arow > 0) Hs.store_elems(x.arow, 8 * hh, make_uint4(hw[0], hw[1], hw[2], hw[3]));
        P.store_elems(x.arow, 8 * hh, make_uint4(pw[0], pw[1], pw[2], pw[3]));
    }
}
// zero rows 16 Tc, 16 Tc + 1 of P and row 16 Tc of H (the dconv zero pad below the last m-tile)
__device__ __forceinline__ void stage1_tail(int Tc, const StRows& P, const StRows& Hs, int tid, int nth) {
    for (int i = tid; i < 2 * kSt; i += nth) {
        P.store_elems(16 * Tc + i / kSt, 2 * (i % kSt), 0u);
        if (i < kSt) Hs.store_elems(16 * Tc, 2 * i, 0u);
    }
}

// ------------------------------------------------------------------------------------------------ stage 2 (m-tile warp)
// (tt = lane & 3: the C-bias column pair of the lane)
// d = c64(fma(y', sat(y'/6 + 1/2), x16)), y' = min(y, 64): one rounding (ptxas contracts the hmul2 + hadd2 of the spec into the HFMA2)
__device__ __forceinline__ void stage2(const g1phase::G1Emb2& pe, const StRows& P, const StRows& Hs, const StRows& Dv, int warp, int lane) {
    const int tt = lane & 3;
    const int row0 = 16 * warp;
    // dconv: taps = k steps (A tile tp = staging rows row0 + tp, B = [tap x K 16][N 16])
    const HA16 acc = bmma<BmmaLoads::PerK>(tiles<16, 48>([&](int, int tp) { return P.load_from(row0 + tp, 0, lane); }),
                                   pe.bconv.get_view_shared(lane).template flatten<0, 1>(), cbias_view(pe.Cb[0], tt));
    const HMMAMatrixA& acc2 = acc.mma[0][0];
    const auto bpw = mlbased_core::load_tensor<mlbased_core::HTensorB<16, 16>>(pe.bpw.get_view_shared(lane)); const auto cpw = mlbased_core::load_tensor<HA16>(cbias_view(pe.Cb[1], tt));
    HA16 ac;
    ac.mma[0][0] = mkA(clamp64h2(acc2.reg[0][0]), clamp64h2(acc2.reg[0][1]), clamp64h2(acc2.reg[0][2]), clamp64h2(acc2.reg[0][3]));
    const HMMAMatrixA y2 = bmma<BmmaLoads::KFirst>(ac, bpw, cpw).mma[0][0];
    const HMMAMatrixA hm = Hs.load_from(row0 + 1, 0, lane);
    unsigned dd[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const __half2 yc = __hmin2(u2h(y2.reg[0][q]), __float2half2_rn(64.f));
        dd[q] = h2u(c64h(__hfma2(yc, __hfma2_sat(yc, __float2half2_rn(1.f / 6.f), __float2half2_rn(0.5f)), u2h(hm.reg[0][q]))));
    }
    Dv.store_to(row0, 0, lane, mkA(dd[0], dd[1], dd[2], dd[3]));
}

// ------------------------------------------------------------------------------------------------ stage 3 (window warp)
// m-tile row0 of the window: BlockDense taps -> body_pw (biases in the accumulators) -> c64; E = c64(selfgate(.)) tiles
__device__ __forceinline__ void stage3_mma(const g1phase::G1Emb2& pe, const g1phase::G1Emb3& p3, const StClamp& dtap, int row0, int lane, WinT32& y3) {
    const int tt = lane & 3;
    // BlockDense: per tap, A = the tap's staging rows, B = [K 16][nb 2 x 16] of the tap
    WinT32 acc3;
    acc3.mma[0][0] = mkC(pe.Cb[2][tt]);
    acc3.mma[0][1] = mkC(pe.Cb[3][tt]);
#pragma unroll
    for (int tp = 0; tp < 3; ++tp) {
        HA16 a;
        a.mma[0][0] = dtap.load_from(row0 + tp, 0, lane);
        acc3 = bmma<BmmaLoads::KFirst>(a, p3.bbd.get_view_shared(lane).template slice<1, 16, 32>({tp, 0, 0}).template squeeze<0>(), acc3);
    }
    // body_pw: per k step q (c64 of BlockDense output tile q), B = rows 16 q of [K 32][nb 2 x 16]
    y3.mma[0][0] = mkC(pe.Cb[4][tt]); y3.mma[0][1] = mkC(pe.Cb[5][tt]);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        HA16 ak;
        ak.mma[0][0] = mkA(clamp64h2(acc3.mma[0][q].reg[0][0]), clamp64h2(acc3.mma[0][q].reg[0][1]), clamp64h2(acc3.mma[0][q].reg[0][2]), clamp64h2(acc3.mma[0][q].reg[0][3]));
        y3 = bmma<BmmaLoads::KFirst>(ak, p3.bpw2.get_view_shared(lane).template slice<16, 32>({16 * q, 0}), y3);
    }
}
__device__ __forceinline__ void stage3_act(const WinT32& y3, WinT32& Xw) {
#pragma unroll
    for (int nb = 0; nb < 2; ++nb)
#pragma unroll
        for (int q = 0; q < 4; ++q) Xw.mma[0][nb].reg[0][q] = h2u(sg_c64(u2h(y3.mma[0][nb].reg[0][q])));
}

// ------------------------------------------------------------------------------------------------ D rows (spare warps)
// spare warp j (of nsp) copies the D rows of windows j, j + nsp, ... (16 rows x 16 channels, 16 B per lane) from D
template <class R, class Wk>
__device__ __forceinline__ void store_d(const R& rg, const ORows& Dg, const Wk& work, int L0, const StRows& Dv, int j, int nsp, int lane) {
    int b = rg.b0, wl = rg.w0 + j;
    while (wl >= rg.nws) { wl -= rg.nws; ++b; }
    for (int w = j; w < rg.Wc; w += nsp) {
        const int s = b - rg.b0, fr = lane >> 1, q = lane & 1;
        const ORows dw = Dg.window(chainrt::rows_of(work, b, chainrt::ChainRows::kS0, L0) + 16 * wl, 16);
        dw.template store_vec<uint4>({fr, 8 * q}, Dv.template load_elems<uint4>(16 * (w + s) + fr + 1, 8 * q));
        wl += nsp;
        while (wl >= rg.nws) { wl -= rg.nws; ++b; }
    }
}

// ------------------------------------------------------------------------------------------------ E / S0 rows
// one 16 x 16 fp16 accumulator tile through the warp's staging rows (stmatrix): lane l gets the 8 channels of row lane_row(l), column
// lane_col(l) (the stmatrix lane address, conflict-free both ways)
__device__ __forceinline__ uint4 stage16(const FragA& T, StRows se, int lane) {
    __syncwarp();
    se.store_to(0, 0, lane, T);
    __syncwarp();
    return se.load_elems<uint4>(StRows::lane_row(lane), StRows::lane_col(lane));
}
// two tiles (32 channels) of 16 rows to the global rows row0 .. (E, S0): two 16 B stores per lane, each instruction 16 full sectors
__device__ __forceinline__ void store_rows(const ORows& dst, size_t row0, const WinT32& T, StRows se, int lane) {
    const uint4 v0 = stage16(T.mma[0][0], se, lane), v1 = stage16(T.mma[0][1], se, lane);
    const ORows out = dst.window(row0, 16);
    out.store_vec<uint4>({StRows::lane_row(lane), StRows::lane_col(lane)}, v0);
    out.store_vec<uint4>({StRows::lane_row(lane), 16 + StRows::lane_col(lane)}, v1);
}
// the window output O staged to 16 B rows (stmatrix): the lane's token row r of the window, its 8 channels at 8 hf (lo) and
// 16 + 8 hf (hi)
struct LaneTokenRow {
    int r, hf;
    uint4 lo, hi;
    __device__ __forceinline__ LaneTokenRow(const WinT32& O, StRows se, int lane)
        : r(StRows::lane_row(lane)), hf(lane >> 4), lo(stage16(O.mma[0][0], se, lane)), hi(stage16(O.mma[0][1], se, lane)) {}
    __device__ __forceinline__ int pm_row() const { return r >> 2; }                  // its PM row in the window's 4 (4 tokens per row)
    __device__ __forceinline__ int pm_col() const { return (r & 3) * 32 + 8 * hf; }   // its first code column in that PM row
};
#endif  // __CUDACC__
}  // namespace embed
}  // namespace mlchest

// ================================================================================================ G12 blocks: K2 engine
// K2 block (enc1 swin, FP8 Q-ops, the arithmetic of the separate FP8 K2 kernel bit for bit, fp16 boundaries): S0 fp16 rows -> S1 fp16 rows of one work unit.
//   PM (pool linear, 128 -> 64) -> pn affine + hard clamp -> BlockDense (25 taps, 4 groups) -> pw (64 -> 128) + GeGLU + softclamp
//   -> out_pw + residual -> S1 = hmin2(hmax2(hadd2(X, hmin2(hmax2(rn16(fma(acc_out, sA sW, b)), -64), 64)), -64), 64)
// Data model (host and device): Cfg (tile counts, smem rows), Params (weight tiles + per-channel vectors), Geo / Unit (the unit
// decomposition of the flattened [B * L1] row axis: whole samples (ppu = 1, spu per unit) or pieces of one sample (ppu >= 2)).
// Every PM window carries 12 replicate rows per sample side, so BlockDense A rows keep constant-offset addresses and halos never
// cross samples.
// Device: Engine<KIND> (per-unit geometry, mbarriers, the MMAs and epilogues) and K2Block<KIND, L> (the 16-warp unit schedule and the
// 28-warp one) over a smem layout / hand-off policy L (g12::Lay: the fused G12 kernel).



namespace mlchest {
namespace k2phase {

using mlbased_core::DType;
using mlbased_core::MatrixLayout;
using FragA8 = mlbased_core::MMAMatrix<DType::F8, MatrixLayout::A>;
using FragB8 = mlbased_core::MMAMatrix<DType::F8, MatrixLayout::B>;
using FragC = mlbased_core::MMAMatrix<DType::F16, MatrixLayout::A>;

constexpr int cdiv(int a, int b) { return (a + b - 1) / b; }

struct Cfg {
    static constexpr int NW = 16, NTHREADS = NW * 32;
    static constexpr int C = 64, G = 4, KT = 25, KP = 13, HK = 12;
    static constexpr int CRMAX = 104, NTMAX = 7, PMTMAX = 8;   // output rows / M tiles / PM tiles (window <= 128 rows) per unit
    static constexpr int N_ROWS = 128;
    static constexpr int PM_K = 128;
    static constexpr int T_PM = (PM_K / 32) * 4, T_BD = KP * G, T_PW = 2 * 8, T_OUT = 2 * 4;   // 512 B weight tiles per layer
    static constexpr int SN = 80, SS = 144, SX = 144;   // row pitches (bytes): N / D / O (e4m3), staging S (e4m3), X (fp16)
    static constexpr int X_BYTES = (NTMAX * 16) * SX;   // junk rows of the last tile read X too
    static constexpr int N_BYTES = (N_ROWS + 1) * SN;   // + zero row 128 (26th, zero-weight tap of a full window)
    static constexpr int D_BYTES = NTMAX * 16 * SN;
    static constexpr int STG_BYTES = PMTMAX * 16 * SS;
    static constexpr int A_BYTES = STG_BYTES > 2 * D_BYTES ? STG_BYTES : 2 * D_BYTES;   // PM staging | (D, O)
};

template <int N> using PV = mlbased_core::ParamBufferA<DType::F32, N>;   // per-channel f32 constants
template <int... E> using QBufB = mlbased_core::ParamBufferB<mlbased_core::DType::F8, E...>;
struct K2Sources;   // the K2 tensors of the params blob (blob splitter k2_sources, chain_params.h)
struct alignas(128) Params {
    struct alignas(16) Vec {
        PV<64> pm_s, pm_b;           // PM: sA*sW[o], bias
        PV<64> sc, sh;               // pn affine folded with the PM dequant and 1/sA_bd: v' = acc*sc + sh
        PV<64> bd_s, bd_b;           // pre-scaled by 1/sA_pw (power of two: exact)
        PV<128> pw_s, pw_b;          // value columns 0..63, gate columns 64..127
        PV<64> beta, ibeta;
        PV<64> out_s, out_b;
        PV<64> lo, hi;               // hard pn_sat bounds hc_lo/hc_hi, pre-scaled by 1/sA_bd
        PV<4> inv;                   // 1/sA of: [0] PM, [1] BD, [2] pw, [3] out_pw
        PV<4> inv_ps;                // [0] fp16(1/sA_pool) as float (in-kernel S0 quantisation: e4m3(hmul2(S0, fp16(1/sA_pool))))
        PV<4> lim;                   // [0] 64/sA_pw, [1] 1: hard softclamp (all-hard recipe)
        PV<64> th_a, th_b;           // hard softclamp: alpha / beta_off; then beta = hi, ibeta = lo (all x 1/sA_out at use)
    };
    // B-fragment tiles in layer order (one bulk copy each): PM [128][64]: in-channel chunk x out n-tile; BD [KP x 32][G x 16]: tap pair
    // p (taps 2p, 2p+1) x group g; PW [64][128]: k-chunk x n-tile (value n-tiles 0..3, gate 4..7); OUT [64][64]
    QBufB<Cfg::PM_K, Cfg::C> pm;
    QBufB<Cfg::KP * 32, Cfg::G * 16> bd;
    QBufB<Cfg::C, 2 * Cfg::C> pw;
    QBufB<Cfg::C, Cfg::C> out;
    Vec v;
    static constexpr int VEC_BYTES = sizeof(Vec);
    // host (chain_params.h): the ParamBuffers of each module from the blob tensors
    void copy_patch_merging_from_blob(const K2Sources& s);   // enc_stages.0.pool.linear (PM)
    void copy_norm_from_blob(const K2Sources& s);            // enc_stages.1.swin.blocks.0.norm (hard pn)
    void copy_dense_from_blob(const K2Sources& s);           // its BlockDense
    void copy_pw_from_blob(const K2Sources& s);              // its pw GEGLU MLP (+ softclamp)
    void copy_out_pw_from_blob(const K2Sources& s);          // its out_pw
    void fold_scales();                                      // the exact power-of-two / affine folds between them
};
static_assert(sizeof(Params::pm) == Cfg::T_PM * 512 && sizeof(Params::bd) == Cfg::T_BD * 512 && sizeof(Params::pw) == Cfg::T_PW * 512 &&
              sizeof(Params::out) == Cfg::T_OUT * 512 && offsetof(Params, v) == (Cfg::T_PM + Cfg::T_BD + Cfg::T_PW + Cfg::T_OUT) * 512,
              "K2 parameter layout");

// ----------------------------------------------------------------------------------------------- runtime geometry
// Unit decomposition of the flattened row axis (see file header).  Host and device.
struct Geo {
    int B, L1;              // batch, rows per sample (8k)
    int spu, ppu, per;      // samples per unit (ppu == 1) | pieces per sample + rows per piece (ppu >= 2)
    int nunits, grid;       // units, CTAs (grid < nunits: persistent loop)
};
// ppu == 1: ns whole samples s0.. ; the PM window holds one segment of L1 + 24 rows per sample (12 replicate rows per side, PM
//            computed on the clamped source rows, as v4 did at the sample edges);
// ppu >= 2: rows [g0, g0 + n) of sample s0; window = rows g0 - 12 .. g0 + n + 11, source rows clamped to the sample.
// Either way output row m reads window rows wrow_t(m) - 12 + t (t = 0..25): constant-offset BlockDense addresses.
struct Unit { int g0, n, s0, ns, sst, sen, nw; };
__host__ __device__ inline Unit unit_of(const Geo& G, int u) {
    Unit U;
    if (G.ppu == 1) {
        U.s0 = u * G.spu; U.ns = min(G.spu, G.B - U.s0);
        U.g0 = U.s0 * G.L1; U.n = U.ns * G.L1; U.sst = U.g0; U.sen = U.g0 + U.n;
        U.nw = U.ns * (G.L1 + 2 * Cfg::HK);
    } else {
        const int s = u / G.ppu, pc = u - s * G.ppu, r0 = pc * G.per;
        U.s0 = s; U.ns = 1;
        U.n = min(G.per, G.L1 - r0);
        U.g0 = s * G.L1 + r0;
        U.sst = s * G.L1; U.sen = U.sst + G.L1;
        U.nw = U.n + 2 * Cfg::HK;
    }
    return U;
}
// window row of output row m (unit-local), compile-time packing mode (device fast paths; PACK == (G.ppu == 1))
template <bool PACK> __host__ __device__ inline int wrow_t(const Geo& G, int m) { return PACK ? m + Cfg::HK + 2 * Cfg::HK * (m / G.L1) : m + Cfg::HK; }
// output row of window row b, or -1 (replicate pad rows)
__host__ __device__ inline int wout(const Geo& G, const Unit& U, int b) {
    if (G.ppu == 1) {
        const int seg = G.L1 + 2 * Cfg::HK, j = b / seg, r = b - j * seg - Cfg::HK;
        return (j < U.ns && r >= 0 && r < G.L1) ? j * G.L1 + r : -1;
    }
    const int m = b - Cfg::HK;
    return (m >= 0 && m < U.n) ? m : -1;
}

// ----------------------------------------------------------------------------------------------- device
#ifdef __CUDACC__
#define K2_DEV __device__ __forceinline__
// window rows [lo, hi] of unit U whose staging source (the clamped source row of window row min(b, nw - 1)) is the flattened PM row r
// (lo > hi: none)
__device__ __forceinline__ void brange(const Geo& G, const Unit& U, int r, int& lo, int& hi) {
    int l, h;
    lo = 1; hi = 0;
    if (G.ppu == 1) {
        const int j = r / G.L1 - U.s0;
        if (j < 0 || j >= U.ns) return;
        const int seg = G.L1 + 2 * Cfg::HK, rl = r - (U.s0 + j) * G.L1, t = j * seg + Cfg::HK + rl;
        l = rl == 0 ? j * seg : t;
        h = rl == G.L1 - 1 ? j * seg + seg - 1 : t;
    } else {
        if (r < U.sst || r >= U.sen) return;
        const int t = r - (U.g0 - Cfg::HK);
        l = max(r == U.sst ? 0 : t, 0);
        h = min(r == U.sen - 1 ? U.nw - 1 : t, U.nw - 1);
    }
    if (l > h) return;
    if (h == U.nw - 1) h = cdiv(U.nw, 16) * 16 - 1;   // rows >= nw repeat row nw - 1
    lo = l; hi = h;
}


K2_DEV float clamp64(float x) { return fminf(fmaxf(x, -64.f), 64.f); }
K2_DEV __half2 tanh2(__half2 x) {
    uint32_t y;
    y = chainrt::tanh_approx_h2(mlbased_core::bitcast<uint32_t>(x));
    return mlbased_core::bitcast<__half2>(y);
}
K2_DEV uint16_t q2h(__half2 x) {   // half2 -> two e4m3 codes (RN, satfinite), lo byte = .x
    uint16_t r;
    r = chainrt::e4m3x2_from_h2(mlbased_core::bitcast<uint32_t>(x));
    return r;
}
K2_DEV void pdl_wait() { chainrt::Pdl::wait(); }
K2_DEV void pdl_trigger() { chainrt::Pdl::trigger(); }
K2_DEV uint16_t q2(float x, float y) {   // two fp32 -> two e4m3 codes (lo byte = x), RN, satfinite
    uint16_t r;
    r = chainrt::e4m3x2_from_f32(y, x);
    return r;
}
// element pair i of an fp16 accumulator as the fp32 sum 0 + a (the K2 epilogues add the fp16 chain to a zero fp32 accumulator)
K2_DEV float2 accf(const FragC& c, int i) {
    const float2 f = __half22float2(mlbased_core::bitcast<__half2>(c.reg[0][i]));
    return make_float2(0.f + f.x, 0.f + f.y);
}
// weight tiles in smem: SharedParamBuffer images of the layer ParamBuffers; ldw(view, kt, nt, lane) = the B fragment of tile (kt, nt):
// relaxed load at the warp lane (the tiles are written once per kernel by the bulk copies, ordered by the weight mbarrier waits)
using SPm = mlbased_core::SharedParamBuffer<decltype(Params::pm)>;
using SBd = mlbased_core::SharedParamBuffer<decltype(Params::bd)>;
using SPw = mlbased_core::SharedParamBuffer<decltype(Params::pw)>;
using SOut = mlbased_core::SharedParamBuffer<decltype(Params::out)>;
template <class V>
K2_DEV FragB8 ldw(const V& v, int kt, int nt, int lane) {
    return v.load_from_lane({32 * kt, 16 * nt}, lane);
}
// the K x 16 column block of n-tile nt of a layer view as one B tensor (its K / 32 tiles, ldw at the warp lane)
template <int K> using QW = mlbased_core::QTensorB<K, 16>;
template <int K, class V>
K2_DEV QW<K> ldw_cols(const V& v, int nt, int lane) {
    return mlbased_core::load_tensor<QW<K>>(mlbased_core::tiles<K, 16>([&](int kt, int) { return ldw(v, kt, nt, lane); }));
}
// zero fp16 accumulator tile (bmma C operand)
K2_DEV auto zero_c() { return mlbased_core::tiles<16, 16>([](int, int) { FragC c; c.clear(); return c; }); }
// activation rows: PM staging S (e4m3, pitch SS), window N and the D / O rows (e4m3, SN), X residual (fp16, SX), S1 output (global
// fp16 [B L1][64], rebased at the unit)
using SRows = mlbased_core::RowMappedView<DType::F8, mlbased_core::RowIdentity, mlbased_core::RowSwizzle::None, Cfg::SS>;
using NRows = mlbased_core::RowMappedView<DType::F8, mlbased_core::RowIdentity, mlbased_core::RowSwizzle::None, Cfg::SN>;
using XRows = mlbased_core::RowMappedView<DType::F16, mlbased_core::RowIdentity, mlbased_core::RowSwizzle::None, Cfg::SX>;
using OutRows = mlbased_core::HTensorViewWr<2>;
using Cols2 = mlbased_core::FragColPairs<float2>;      // per-column fp32 constants at the accumulator columns
using ColsH = mlbased_core::FragColPairs<__half2>;
// the mbarriers of a K2 unit (Engine::B_*)
using Bars = mlbased_core::MBarrierSet<21>;

// K2 engine core of one unit (shared by k2phase::Block and g12::Blk): per-unit geometry, mbarriers, the PM / BlockDense / pw /
// out_pw MMAs and epilogues.  KIND: 0 = sample pieces (runtime rows), 1 = packed whole samples, 2 = full pieces (104 rows, 7 M tiles,
// 8 PM tiles: H = 1664).
template <int KIND>
struct Engine {
    static constexpr bool PACK = KIND == 1, FULL = KIND == 2;
    using T = Cfg;
    using Vec = Params::Vec;
    static constexpr int SN = T::SN, KP = T::KP;
    enum { B_VEC = 0, B_PM = 1, B_BD = 2, B_PW = 3, B_OUT = 4, B_SFREE = 5, B_NRDY = 6 /* .. 13 */, B_YRDY = 14 /* .. 16 */, B_HALO = 17,
           B_X1 = 18 /* .. 19 */, B_S3 = 20, B_COUNT = 21 };
    const Vec& V;
    Bars bars;
    mlbased_core::SmemArena ar;
    const Geo& G;
    int w, lane;
    // per unit
    Unit U;
    OutRows ov;      // S1 (fp16) rows of the unit
    int PMT_, NT_;
    unsigned ph;     // parity of the per-unit mbarriers (NRDY, YRDY, SFREE) = unit iteration & 1
    K2_DEV Engine(const Vec& v, Bars b, mlbased_core::SmemArena a, const Geo& g, int warp, int ln)
        : V(v), bars(b), ar(a), G(g), w(warp), lane(ln) {}
    K2_DEV int nt() const { return FULL ? 7 : NT_; }
    K2_DEV int pmt() const { return FULL ? 8 : PMT_; }
    K2_DEV int nn() const { return FULL ? 104 : U.n; }

    // the per-unit mbarriers: copies (vectors + 4 weight layers, one arrival each), SFREE (nsfree arrivals), NRDY tiles / YRDY (one quad)
    K2_DEV static void init_unit_bars(const Bars& b, unsigned nsfree) {
        for (int i = 0; i < 5; ++i) b.init(i, 1);
        b.init(B_SFREE, nsfree);
        for (int i = 0; i < 8; ++i) b.init(B_NRDY + i, 128);
        for (int i = 0; i < 3; ++i) b.init(B_YRDY + i, 128);
    }
    K2_DEV static float pn1(float x, float sc, float sh, float lo, float hi) { return fmaxf(fminf(fmaf(x, sc, sh), hi), lo); }
    K2_DEV void sync_q() { chainrt::NamedBarrier::sync<128>(1 + w / 4); }  // quad barrier (ids 1..4)
    K2_DEV void wait_bar(int i, unsigned p = 0) { bars.wait(i, p); }
    K2_DEV void arrive(int i) { bars.arrive(i); }
    K2_DEV void set_unit(int u, unsigned it, const OutRows& out) {
        U = unit_of(G, u);
        ov = out.window(size_t(U.g0), U.n);
        PMT_ = cdiv(U.nw, 16);
        NT_ = cdiv(U.n, 16);
        ph = it & 1u;
    }
    // N rows read by BD tile t complete (PM tiles covering window rows [wrow_t(16t)-12, wrow_t(16t+15)+13])
    K2_DEV int dep_lo(int t) const { return max(0, (wrow_t<PACK>(G, 16 * t) - 12) >> 4); }
    K2_DEV int dep_hi(int t) const { return min(pmt() - 1, (wrow_t<PACK>(G, min(16 * t + 15, nn() - 1)) + 13) >> 4); }
    K2_DEV void wait_deps(int t) {
        const int u0 = dep_lo(t), u1 = dep_hi(t);
        for (int u = u0; u <= u1; ++u) wait_bar(B_NRDY + u, ph);
    }
    // the lane's column pairs of an accumulator n-tile at column col0 of a per-channel vector
    template <class PB>
    K2_DEV Cols2 cols(const PB& v, int col0) const { return blk::frag_cols(v, col0, lane); }
    template <class PB>
    K2_DEV ColsH cols_h(const PB& v, int col0, float mul) const {
        const Cols2 f = cols(v, col0);
        ColsH h;
        h.v[0] = __floats2half2_rn(f.v[0].x * mul, f.v[0].y * mul);
        h.v[1] = __floats2half2_rn(f.v[1].x * mul, f.v[1].y * mul);
        return h;
    }

    // ---- PM: tile mt, n-tile nt; epilogue -> X (fp16 residual, output rows) and N codes (window rows)
    K2_DEV FragC pm_mma(const QW<T::PM_K>& bw, const SRows& sS, int mt) const {
        return mlbased_core::bmma<mlbased_core::BmmaLoads::PerK>(mlbased_core::tiles<16, T::PM_K>([&](int, int kc) { return sS.load_from(16 * mt, 32 * kc, lane); }), bw, zero_c()).mma[0][0];
    }
    // PM epilogue constants (s, b, sc, sh, lo, hi) of the warp's n-tile: column pairs of registers 0 / 1 (k[0]) and 2 / 3 (k[1])
    struct PmK { float2 k[2][6]; };
    K2_DEV void pm_k(int nt, int half, float2 (&k)[6]) const {
        const int col = 16 * nt + FragC::lane_col(lane, 2 * half);
        k[0] = blk::vec_pair(V.pm_s, col); k[1] = blk::vec_pair(V.pm_b, col); k[2] = blk::vec_pair(V.sc, col);
        k[3] = blk::vec_pair(V.sh, col); k[4] = blk::vec_pair(V.lo, col); k[5] = blk::vec_pair(V.hi, col);
    }
    // PM epilogue of element pair e (register e) with the constants of its column pair
    K2_DEV void pm_epi_k(const FragC& c, int e, int mt, int nt, const float2 (&k)[6], const XRows& sX, const NRows& sN) {
        const float2 a = accf(c, e);
        const int row = 16 * mt + FragC::lane_row(lane, e), col = 16 * nt + FragC::lane_col(lane, e);
        const int xr = PACK ? wout(G, U, row) : row - T::HK;   // (ppu >= 2: rows outside the unit land in junk X rows)
        if ((unsigned)xr < (unsigned)(T::NTMAX * 16)) sX.store_elems(xr, col, __floats2half2_rn(fmaf(a.x, k[0].x, k[1].x), fmaf(a.y, k[0].y, k[1].y)));
        const NRows& n = sN;
        n.store_at_byte(n.frag_c_base(16 * mt, 16 * nt, lane) + n.frag_c_byte(e),
                        q2(pn1(a.x, k[2].x, k[3].x, k[4].x, k[5].x), pn1(a.y, k[2].y, k[3].y, k[4].y, k[5].y)));
    }
    K2_DEV void pm_epi_e(const FragC& c, int e, int mt, int nt, const XRows& sX, const NRows& sN) {   // constants from smem
        float2 k[6];
        pm_k(nt, e >> 1, k);
        pm_epi_k(c, e, mt, nt, k, sX, sN);
    }
    K2_DEV void pm_epi(const FragC& c, int mt, int nt, const PmK& K, const XRows& sX, const NRows& sN) {
        if constexpr (FULL) {
#pragma unroll
            for (int e = 0; e < 4; ++e) pm_epi_k(c, e, mt, nt, K.k[e >> 1], sX, sN);
        } else {   // (runtime geometries: constants from smem per call, keeps the kernel below 128 registers)
            PmK k;
            pm_k(nt, 0, k.k[0]);
            pm_k(nt, 1, k.k[1]);
#pragma unroll
            for (int e = 0; e < 4; ++e) pm_epi_k(c, e, mt, nt, k.k[e >> 1], sX, sN);
        }
    }
    // ---- BlockDense A rows: the lane's window row of output row min(16 mt + lane_row, n - 1) (junk rows reuse row n-1), lanes 16..31 one
    // tap further (tap pair p = window rows base + 2 p: K folded over the two taps)
    struct BdRows { int base; };
    K2_DEV BdRows bd_rows(int mt) const {
        return BdRows{wrow_t<PACK>(G, min(16 * mt + NRows::lane_row(lane), nn() - 1)) - T::HK + (lane >> 4)};
    }
    K2_DEV static FragA8 ldbd(const NRows& sN, const BdRows& R, int p, int g) { return sN.load_stored_row(R.base + 2 * p, 16 * g); }
    K2_DEV static void hadd_into(FragC& c, const FragC& c2) {
#pragma unroll
        for (int r = 0; r < 4; ++r)
            c.reg[0][r] = mlbased_core::bitcast<uint32_t>(__hadd2(mlbased_core::bitcast<__half2>(c.reg[0][r]), mlbased_core::bitcast<__half2>(c2.reg[0][r])));
    }
    // two fp16 chains: even steps p (taps 4j, 4j+1) | odd steps, then hadd2
    K2_DEV FragC bd_mma(const FragB8 (&bb)[KP], const NRows& sN, const BdRows& R, int g) const {
        FragC c, c2;
        c.clear();
        c2.clear();
#pragma unroll
        for (int p = 0; p < KP; ++p) {
            if (!(p & 1)) c = mlbased_core::mma(ldbd(sN, R, p, g), bb[p], c);
            else c2 = mlbased_core::mma(ldbd(sN, R, p, g), bb[p], c2);
        }
        hadd_into(c, c2);
        return c;
    }
    // BD MMAs of tile a interleaved with the PM epilogue of another tile (fills the dependent-QMMA-chain gaps with ALU work)
    K2_DEV FragC bd_mma_pmepi(const FragB8 (&bb)[KP], const NRows& sN, const BdRows& R, int g, const FragC& cpm, int mpm, const PmK& K,
                                  const XRows& sX, const NRows& sNw) {
        FragC c, c2;
        c.clear();
        c2.clear();
#pragma unroll
        for (int p = 0; p < KP; ++p) {
            if (!(p & 1)) c = mlbased_core::mma(ldbd(sN, R, p, g), bb[p], c);
            else c2 = mlbased_core::mma(ldbd(sN, R, p, g), bb[p], c2);
            if (p % 3 == 1) {
                if (FULL) pm_epi_k(cpm, p / 3, mpm, g, K.k[p / 3 >> 1], sX, sNw);
                else pm_epi_e(cpm, p / 3, mpm, g, sX, sNw);
            }
        }
        hadd_into(c, c2);
        return c;
    }
    K2_DEV void bd_mma2(const FragB8 (&bb)[KP], const NRows& sN, const BdRows& Ra, const BdRows& Rb, int g, FragC& ca, FragC& cb) const {
        FragC ca2, cb2;
        ca.clear(); cb.clear(); ca2.clear(); cb2.clear();
#pragma unroll
        for (int p = 0; p < KP; ++p) {
            FragC& xa = (p & 1) ? ca2 : ca;
            FragC& xb = (p & 1) ? cb2 : cb;
            xa = mlbased_core::mma(ldbd(sN, Ra, p, g), bb[p], xa);
            xb = mlbased_core::mma(ldbd(sN, Rb, p, g), bb[p], xb);
        }
        hadd_into(ca, ca2);
        hadd_into(cb, cb2);
    }
    K2_DEV void bd_epi(const FragC& c, int mt, int g, const Cols2& bs, const Cols2& bb, const NRows& sD) {
        const float lim = blk::vec_at(V.lim, 0);
        const NRows& d = sD;
        const int base = d.frag_c_base(16 * mt, 16 * g, lane);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float2 f = __half22float2(mlbased_core::bitcast<__half2>(c.reg[0][r]));
            const float2 s2 = bs.pair(r), b2 = bb.pair(r);
            const float y0 = fmaf(f.x, s2.x, b2.x), y1 = fmaf(f.y, s2.y, b2.y);  // (acc*s + b) / sA_pw
            d.store_at_byte(base + d.frag_c_byte(r), q2(fminf(fmaxf(y0, -lim), lim), fminf(fmaxf(y1, -lim), lim)));
        }
    }
    // ---- pw (64 -> 128) + GeGLU + softclamp: tile mt, column tile j (v tile j, gate tile j+4)
    struct PwB { FragB8 v[2], g[2]; };
    K2_DEV void pw_mma(const PwB& b, const NRows& sD, int mt, FragC& cv, FragC& cg) const {
        cv.clear();
        cg.clear();
#pragma unroll
        for (int kc = 0; kc < 2; ++kc) {
            const FragA8 a = sD.load_from(16 * mt, 32 * kc, lane);
            cv = mlbased_core::mma(a, b.v[kc], cv);
            cg = mlbased_core::mma(a, b.g[kc], cg);
        }
    }
    struct PwK { Cols2 vs, vb, gs, gb; ColsH ib16, bo16, ta16, tb16; bool hard; };
    K2_DEV PwK pw_consts(int k) const {
        const bool thard = blk::vec_at(V.lim, 1) != 0.f;
        const float io = blk::vec_at(V.inv, 3);
        return PwK{cols(V.pw_s, 16 * k), cols(V.pw_b, 16 * k), cols(V.pw_s, 64 + 16 * k), cols(V.pw_b, 64 + 16 * k), cols_h(V.ibeta, 16 * k, thard ? io : 1.f),
                   cols_h(V.beta, 16 * k, io), cols_h(V.th_a, 16 * k, io), cols_h(V.th_b, 16 * k, io), thard};
    }
    K2_DEV void pw_epi(const FragC& cv, const FragC& cg, int mt, int j, const PwK& k, const NRows& sO) {
        const NRows& o = sO;
        const int base = o.frag_c_base(16 * mt, 16 * j, lane);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float2 fv = __half22float2(mlbased_core::bitcast<__half2>(cv.reg[0][r]));
            const float2 fg = __half22float2(mlbased_core::bitcast<__half2>(cg.reg[0][r]));
            const float2 vs2 = k.vs.pair(r), vb2 = k.vb.pair(r), gs2 = k.gs.pair(r), gb2 = k.gb.pair(r);
            const float yv0 = fmaf(fv.x, vs2.x, vb2.x), yv1 = fmaf(fv.y, vs2.y, vb2.y);
            const float yg0 = fmaf(fg.x, gs2.x, gb2.x), yg1 = fmaf(fg.y, gs2.y, gb2.y);
            const __half2 l64 = __float2half2_rn(64.f), l2 = __float2half2_rn(2.f);
            const __half2 v = __hmin2(__hmax2(__floats2half2_rn(yv0, yv1), __hneg2(l64)), l64);
            const __half2 g = __hmin2(__hmax2(__floats2half2_rn(yg0, yg1), __hneg2(l64)), l64);
            const __half2 y = __hmin2(__hmax2(g, __hneg2(l2)), l2);
            const __half2 t = __hfma2(__habs2(y), __float2half2_rn(-3.0f / 37.0f), __float2half2_rn(61.0f / 148.0f));
            const __half2 ge = __hmul2(g, __hfma2(y, t, __float2half2_rn(0.5f)));
            const __half2 pr = __hmin2(__hmax2(__hmul2(v, ge), __hneg2(l64)), l64);
            __half2 out;
            if (k.hard) {   // all-hard: max(min(fp16(alpha' pr + beta'), hi'), lo'), ' = x 1/sA_out (power of two: same roundings)
                out = __hmax2(__hmin2(__hfma2(pr, k.ta16.pair(r), k.tb16.pair(r)), k.bo16.pair(r)), k.ib16.pair(r));
            } else {
                out = __hmul2(tanh2(__hmul2(pr, k.ib16.pair(r))), k.bo16.pair(r));
            }
            o.store_at_byte(base + o.frag_c_byte(r), q2h(out));
        }
    }
    // ---- out_pw + clamp + residual + clamp -> S1: tile mt, n-tile nt
    K2_DEV FragC out_mma(const QW<T::C>& b, const NRows& sO, int mt) const {
        return mlbased_core::bmma<mlbased_core::BmmaLoads::PerK>(mlbased_core::tiles<16, T::C>([&](int, int kc) { return sO.load_from(16 * mt, 32 * kc, lane); }), b, zero_c()).mma[0][0];
    }
    K2_DEV void out_epi(const FragC& c, int mt, int nt, const Cols2& os, const Cols2& ob, const XRows& sX) {
        const XRows& x = sX;
        const int xb = x.frag_c_base(16 * mt, 16 * nt, lane);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float2 a = accf(c, e), s2 = os.pair(e), b2 = ob.pair(e);
            const float y0 = fmaf(a.x, s2.x, b2.x), y1 = fmaf(a.y, s2.y, b2.y);
            const __half2 l64 = __float2half2_rn(64.f);
            const __half2 yc = __hmin2(__hmax2(__floats2half2_rn(y0, y1), __hneg2(l64)), l64);
            const __half2 xh = x.load_at_byte<__half2>(xb + x.frag_c_byte(e));
            // S1 fp16 = clamp64(hadd2(X, clamp64(rn16(y)))) = the value the FP8 K2 kernel quantises to its S1 code (mx2c: S1 stays fp16, no e4m3, no abi scale)
            const int row = 16 * mt + FragC::lane_row(lane, e);
            if (row < nn()) ov.store_vec<__half2>({row, 16 * nt + FragC::lane_col(lane, e)}, __hmin2(__hmax2(__hadd2(xh, yc), __hneg2(l64)), l64));
        }
    }
};
#endif  // __CUDACC__

// ----------------------------------------------------------------------------------------------- smem layouts / hand-off policies
// L: byte offsets (X residual, N window rows, S staging = D | O, weight tiles) and the policy of the unit schedule:
//   kStageSplit  quad-split staging (the unit's own S0 loads; pieces kinds): PM(b) waits for the quad's tile-b rows
//   kHalo        PM tiles holding rows outside [HK, HK + n) wait for the peer piece's halo push (B_HALO)
//   kVecWait     the vector block is waited for after the PM MMAs (not loaded before the staging)
//   kZeroRow     the stale-smem fix of N row PMT * 16 runs inside the unit (else once per CTA at kernel start)
//   kTrig        PDL launch_dependents point: 2 = before the out_pw stage, -1 = K2Block::trig (run time)
// (the one layout: g12::Lay)

#ifdef __CUDACC__
// stand-in for the staging registers of a unit whose staging is complete when it starts (G12)
struct NoStage {};

// K2 unit schedule.  16 warps = 4 quads; warp w = (k = w % 4, slot = w / 4).  Quad `slot` owns M tiles a = slot and b = slot + 4 of
// BD / pw / out [warp k: group / column tile k] and PM tiles slot, slot + 4 [n-tile k]; quad 3 (never a tile b) runs the out_pw of the
// b tiles 4 .. NT-1 (Y_RDY hand-over).  unit28: the same unit on 28 warps (quad q = M tile q, PM tiles q, q + 7).
template <int KIND, class L>
struct K2Block : Engine<KIND> {
    using E = Engine<KIND>;
    using E::w; using E::lane; using E::V; using E::G; using E::ar; using E::U; using E::ph;
    using E::nt; using E::pmt; using E::nn; using E::sync_q; using E::wait_bar; using E::arrive; using E::wait_deps; using E::dep_hi;
    using E::cols; using E::pm_k; using E::pm_mma; using E::pm_epi; using E::bd_rows; using E::ldbd; using E::hadd_into; using E::bd_mma;
    using E::bd_mma_pmepi; using E::bd_mma2; using E::bd_epi; using E::pw_consts; using E::pw_mma; using E::pw_epi; using E::out_mma;
    using E::out_epi;
    using typename E::PmK; using typename E::BdRows; using typename E::PwB; using typename E::PwK;
    using E::B_VEC; using E::B_PM; using E::B_BD; using E::B_PW; using E::B_OUT; using E::B_SFREE; using E::B_NRDY; using E::B_YRDY;
    using E::B_HALO;
    static constexpr bool PACK = E::PACK, FULL = E::FULL;
    static constexpr bool SPLIT = L::kStageSplit && KIND != 1;   // (packed windows <= 4 PM tiles at small H: CTA-wide staging, measured)
    static constexpr bool ILV = true;                           // quads 0, 1: BD(a) interleaved with the PM epilogue of their tile b
    using T = Cfg;
    static constexpr int NW = T::NW, SN = T::SN, KP = T::KP;
    static constexpr int CH = 16;                                       // uint4 (8 fp16) per PM row (4 tokens x 32 ch = 256 B)
    static constexpr int PM_NIT = cdiv(T::PMTMAX * 16 * CH, NW * 32);  // uint4 input loads per thread (4)
    int trig = L::kTrig;   // PDL trigger point (run time when L::kTrig < 0); 2 = before the out_pw stage
    K2_DEV K2Block(const Params::Vec& v, Bars b, mlbased_core::SmemArena a, const Geo& g, int warp, int ln) : E(v, b, a, g, warp, ln) {}
    // weight views of the layer regions of L
    K2_DEV auto wpm() const { return ar.template get<typename L::PMW>().get_view_rd(); }
    K2_DEV auto wbd() const { return ar.template get<typename L::BDW>().get_view_rd(); }
    K2_DEV auto wpw() const { return ar.template get<typename L::PWW>().get_view_rd(); }
    K2_DEV auto wout() const { return ar.template get<typename L::OUTW>().get_view_rd(); }
    K2_DEV bool trig_out() const { return (L::kTrig >= 0 ? L::kTrig : trig) == 2; }

    // ---------------- staging: the window rows' fp16 S0 values, quantised at the store: code = cvt.rn.satfinite.e4m3x2.f16x2(hmul2(S0,
    // fp16(1/sA_pool))) -> 8 codes (uint2) per uint4
    K2_DEV static uint32_t q4(uint32_t a, uint32_t b, __half2 isc) {   // 4 fp16 -> 4 e4m3 codes (memory order)
        const uint32_t lo = q2h(__hmul2(mlbased_core::bitcast<__half2>(a), isc)), hi = q2h(__hmul2(mlbased_core::bitcast<__half2>(b), isc));
        return lo | (hi << 16);
    }
    // quad-split staging: quad q = warps 4q..4q+3 stores the rows of its PM tiles a = q (v[0..1]) and b = q + 4 (v[2..3])
    K2_DEV void stage_store_q(const uint4 (&v)[PM_NIT], const SRows& sS, int h) const {   // h = 0: tile a, 1: tile b
        const int tq = (w & 3) * 32 + lane, t = (w >> 2) + 4 * h;
        const __half2 isc = __float2half2_rn(blk::vec_at(V.inv_ps, 0));
        if (t < pmt()) {
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const uint4& x = v[2 * h + kk];
                const int idx = tq + kk * 128, b = 16 * t + idx / CH, c = idx % CH;
                sS.store_elems(b, 8 * c, make_uint2(q4(x.x, x.y, isc), q4(x.z, x.w, isc)));
            }
        }
    }
    // PM tile mt holds window rows outside [HK, HK + n): its rows include the peer piece's halo push
    K2_DEV bool halo_tile(int mt) const { return 16 * mt < T::HK || 16 * mt + 15 >= T::HK + nn(); }
    // stale-smem fix: N row PMT*16 (26th, zero-weight tap of the last output row) is never written by the PM; the quad
    // running the BD of the last M tile zeroes it, each warp the 16-B column chunk its ldmatrix reads (+ __syncwarp)
    K2_DEV void zero_row(const NRows& sN, int k, int PMT) const {
        if (lane == 0) sN.store_elems(16 * PMT, 16 * k, make_uint4(0u, 0u, 0u, 0u));
        __syncwarp();
    }

    // ================= one unit on 16 warps.  Requires: the staging rows (SPLIT: the quad's tile-a rows, vin = its tile-b registers)
    // and a CTA / quad barrier by the caller.
    template <class Vin>
    K2_DEV void unit(const Vin& vin) {
        const XRows sX = ar.template get<typename L::X>();
        const NRows sN = ar.template get<typename L::N>(), sD = ar.template get<typename L::D>(), sO = ar.template get<typename L::O>();
        const SRows sS = ar.template get<typename L::S>();
        const int k = w % 4, slot = w / 4, ta = slot, tb = slot + 4;
        const int NT = nt(), PMT = pmt();
        const bool hasa = ta < NT, hasb = tb < NT, haspa = ta < PMT, haspb = tb < PMT;
        FragB8 bdb[KP];
        FragC cbd_a, cbd_b;
        BdRows Ra{}, Rb{};
        if (hasa) Ra = bd_rows(ta);
        if (hasb) Rb = bd_rows(tb);
        if constexpr (L::kZeroRow) {
            if (slot == ((NT - 1) & 3)) zero_row(sN, k, PMT);
        }
        wait_bar(B_PM);   // (weight barriers complete once: later waits return at once)
        FragC c0, c1;
        PmK pmk;
        {
            const QW<T::PM_K> bw = ldw_cols<T::PM_K>(wpm(), k, lane);
            if (haspa) {
                if constexpr (L::kHalo) { if (halo_tile(ta)) wait_bar(B_HALO); }
                c0 = pm_mma(bw, sS, ta);
            }
            if constexpr (SPLIT) {   // PM epilogue of tile a, then tile b's rows (in flight meanwhile) -> quad barrier -> PM(b)
                if constexpr (FULL) { pm_k(k, 0, pmk.k[0]); pm_k(k, 1, pmk.k[1]); }
                if (haspa) pm_epi(c0, ta, k, pmk, sX, sN);
                arrive(B_NRDY + ta);
                stage_store_q(vin, sS, 1);
                sync_q();
            }
            if (haspb) {
                if constexpr (L::kHalo) { if (halo_tile(tb)) wait_bar(B_HALO); }
                c1 = pm_mma(bw, sS, tb);
            }
        }
        arrive(B_SFREE);   // this warp's staging reads are done (D / O alias the staging buffer)
        if constexpr (L::kVecWait) wait_bar(B_VEC);
        if constexpr (!SPLIT) {
            if constexpr (FULL) { pm_k(k, 0, pmk.k[0]); pm_k(k, 1, pmk.k[1]); }
            if (haspa) pm_epi(c0, ta, k, pmk, sX, sN);
            arrive(B_NRDY + ta);   // every per-unit barrier completes once per unit (parity = unit iteration & 1)
        }
        // (only if BD(a) does not read the PM tiles 4, 5 this quad produces in the interleave: packed windows can)
        if (ILV && slot < 2 && hasa && haspb && dep_hi(ta) < 4) {
            // quads 0, 1: their BD tiles 0, 1 never need PM tiles 4, 5 -> overlap BD(a) with their own PM epilogue of tile b
            wait_bar(B_BD);
#pragma unroll
            for (int p = 0; p < KP; ++p) bdb[p] = ldw(wbd(), p, k, lane);
            wait_deps(ta);
            cbd_a = bd_mma_pmepi(bdb, sN, Ra, k, c1, tb, pmk, sX, sN);
            arrive(B_NRDY + tb);
            if (hasb) {
                wait_deps(tb);
                cbd_b = bd_mma(bdb, sN, Rb, k);
            }
        } else {
            if (haspb) pm_epi(c1, tb, k, pmk, sX, sN);
            arrive(B_NRDY + tb);
            if (hasa) {
                wait_bar(B_BD);
                wait_deps(ta);
#pragma unroll
                for (int p = 0; p < KP; ++p) bdb[p] = ldw(wbd(), p, k, lane);
                if (hasb) {
                    wait_deps(tb);
                    bd_mma2(bdb, sN, Ra, Rb, k, cbd_a, cbd_b);
                } else {
                    cbd_a = bd_mma(bdb, sN, Ra, k);
                }
            }
        }
        wait_bar(B_SFREE, ph);
        // ---- BD epilogues / pw
        const Cols2 bs = cols(V.bd_s, 16 * k), bbias = cols(V.bd_b, 16 * k);
        PwB pwb;
        FragC cv_a, cg_a, cv_b, cg_b;
        if (hasa) {
            wait_bar(B_PW);
#pragma unroll
            for (int kc = 0; kc < 2; ++kc) { pwb.v[kc] = ldw(wpw(), kc, k, lane); pwb.g[kc] = ldw(wpw(), kc, k + 4, lane); }
            bd_epi(cbd_a, ta, k, bs, bbias, sD);
            sync_q();
            pw_mma(pwb, sD, ta, cv_a, cg_a);
            if (hasb) {
                bd_epi(cbd_b, tb, k, bs, bbias, sD);
                sync_q();
                pw_mma(pwb, sD, tb, cv_b, cg_b);
            }
        }
        if (trig_out()) { CPROBE_TRIG(L::kProbe); pdl_trigger(); }
        // ---- pw epilogues / out_pw
        QW<T::C> ob;
        if (hasa) {
            const PwK pk = pw_consts(k);
            wait_bar(B_OUT);   // out_pw B fragments fetched before the pw epilogue (latency hidden behind it)
            ob = ldw_cols<T::C>(wout(), k, lane);
            pw_epi(cv_a, cg_a, ta, k, pk, sO);
            sync_q();
            FragC co_a = out_mma(ob, sO, ta);
            if (hasb) pw_epi(cv_b, cg_b, tb, k, pk, sO);
            if (slot < 3) arrive(B_YRDY + slot);   // the out_pw of tile b is done by quad 3 (which has no tile b)
            const Cols2 os = cols(V.out_s, 16 * k), obias = cols(V.out_b, 16 * k);
            out_epi(co_a, ta, k, os, obias, sX);
            if (slot == 3) {
                for (int j = 0; j < NT - 4; ++j) {
                    wait_bar(B_YRDY + j, ph);
                    out_epi(out_mma(ob, sO, 4 + j), 4 + j, k, os, obias, sX);
                }
            }
        } else if (slot < 3) {
            arrive(B_YRDY + slot);
        }
    }

    // BlockDense with the B fragments streamed from smem per k-step (28-warp engine: no 13-fragment register array)
    K2_DEV FragC bd_mma_s(const NRows& sN, const BdRows& R, int g) const {
        FragC c, c2;
        c.clear();
        c2.clear();
#pragma unroll
        for (int p = 0; p < KP; ++p) {
            const FragB8 b = ldw(wbd(), p, g, lane);
            if (!(p & 1)) c = mlbased_core::mma(ldbd(sN, R, p, g), b, c);
            else c2 = mlbased_core::mma(ldbd(sN, R, p, g), b, c2);
        }
        hadd_into(c, c2);   // two fp16 chains: even steps p | odd steps, then hadd2
        return c;
    }
    // ================= one unit on all 28 warps (staging complete, halo via B_HALO): quad q = warps 4q..4q+3 owns M tile q (BD group /
    // pw column tile / out n-tile = warp & 3) and PM tiles q, q + 7 (n-tile = warp & 3).  Per output element the same MMA chains and
    // epilogues as unit() -> bit-identical.
    K2_DEV void unit28() {
        const XRows sX = ar.template get<typename L::X>();
        const NRows sN = ar.template get<typename L::N>(), sD = ar.template get<typename L::D>(), sO = ar.template get<typename L::O>();
        const SRows sS = ar.template get<typename L::S>();
        const int k = w & 3, q = w >> 2, t = q;
        const int NT = nt(), PMT = pmt();
        const bool hast = t < NT;
        const int p0 = q, p1 = q + 7;
        const bool hp0 = p0 < PMT, hp1 = p1 < PMT;
        BdRows R{};
        if (hast) R = bd_rows(t);
        if (hast && t == NT - 1) zero_row(sN, k, PMT);
        // ---- PM
        FragC c0, c1;
        PmK pmk;
        if (hp0) {
            wait_bar(B_PM);
            const QW<T::PM_K> bw = ldw_cols<T::PM_K>(wpm(), k, lane);
            if (halo_tile(p0)) wait_bar(B_HALO);
            c0 = pm_mma(bw, sS, p0);
            if (hp1) {
                if (halo_tile(p1)) wait_bar(B_HALO);
                c1 = pm_mma(bw, sS, p1);
            }
        }
        arrive(B_SFREE);   // staging reads done (D / O alias it)
        if (hp0) {
            wait_bar(B_VEC);
            if constexpr (FULL) { pm_k(k, 0, pmk.k[0]); pm_k(k, 1, pmk.k[1]); }
            pm_epi(c0, p0, k, pmk, sX, sN);
            arrive(B_NRDY + p0);
            if (hp1) { pm_epi(c1, p1, k, pmk, sX, sN); arrive(B_NRDY + p1); }
        }
        if (!hast) return;
        // ---- BD (group k of tile t)
        wait_bar(B_BD);
        wait_deps(t);
        const FragC cbd = bd_mma_s(sN, R, k);
        wait_bar(B_SFREE, ph);
        wait_bar(B_VEC);
        bd_epi(cbd, t, k, cols(V.bd_s, 16 * k), cols(V.bd_b, 16 * k), sD);
        __syncwarp();
        sync_q();
        // ---- pw (column tile k: v tile k, gate tile k + 4) + GeGLU + softclamp
        wait_bar(B_PW);
        PwB pwb;
#pragma unroll
        for (int kc = 0; kc < 2; ++kc) { pwb.v[kc] = ldw(wpw(), kc, k, lane); pwb.g[kc] = ldw(wpw(), kc, k + 4, lane); }
        FragC cv, cg;
        pw_mma(pwb, sD, t, cv, cg);
        pw_epi(cv, cg, t, k, pw_consts(k), sO);
        __syncwarp();
        sync_q();
        // ---- out_pw + residual -> S1
        if (trig_out()) { CPROBE_TRIG(L::kProbe); pdl_trigger(); }
        wait_bar(B_OUT);
        const QW<T::C> ob = ldw_cols<T::C>(wout(), k, lane);
        out_epi(out_mma(ob, sO, t), t, k, cols(V.out_s, 16 * k), cols(V.out_b, 16 * k), sX);
    }
};
#endif  // __CUDACC__

}  // namespace k2phase
}  // namespace mlchest

// ================================================================================================ G12 blocks: G12 layout
// G12 = G1 then K2 in one CTA (kernels/g12.cuh): launch geometry, thread / register split and the shared-memory layout of both phases.
namespace mlchest {
namespace g12 {
struct G12Geo {
    k2phase::Geo kg;    // K2 unit geometry
    int H, k, L0, nws;
    unsigned mag;      // ceil(2^32 / nws)
    int cl;            // cluster size (1, or 2 = the two pieces of a sample)
    int trig;          // PDL launch_dependents point: 0 after the own griddepcontrol.wait, 1 after the G1 phase, 2 before the K2 out_pw stage, 3 none (exit)
};

using k2phase::Cfg;
using k2phase::Params;

constexpr int kThreads = 896, kWarps = 28, kK2Warps = 16;
constexpr int kK2Reg = 104;   // K2-phase registers per thread (setmaxnreg; 4 x 128 x R + 3 x 128 x 24 <= 896 x 72)
// Smem (dynamic 100,144 B).  G1 phase: K1 params | P (434 rows; per-warp E / S0 store scratch until the end) | embed params | D (432
// rows).  K2 phase: X, N rows (dead K1 params / P), PW | OUT tiles below the embed params (prefetched when P is short) | BD tiles
// over the embed params + D: loaded as soon as every warp is past stage 3 / its D stores (mbarrier B_S3) | high
// region (staging, vectors, PM tiles) outside the G1 footprint.  Also the K2Block layout / policy (the L interface of k2phase::K2Block).
struct Lay {
    template <size_t O, class V, size_t N = 0> using R = mlbased_core::SmemRegion<O, V, N>;
    template <class P, class V, size_t N, size_t A = 16> using After = mlbased_core::SmemAfter<P, V, N, A>;
    template <class T> using Obj = mlbased_core::SmemObject<T>;
    using StRows = embed::StRows;
    // G1 phase: K1 segments | staging rows P (27 m-tiles + 2) | embed segments | staging rows D (27 m-tiles); H = D one row back
    using K1 = R<0, Obj<g1phase::K1Segs>, sizeof(g1phase::K1Segs)>;
    using P = After<K1, StRows, size_t(16 * 27 + 2) * StRows::kPitchBytes, 128>;
    using E2 = After<P, Obj<g1phase::G1Emb2>, sizeof(g1phase::G1Emb2)>;
    using E3 = After<E2, Obj<g1phase::G1Emb3>, sizeof(g1phase::G1Emb3)>;
    using DS = After<E3, StRows, size_t(16 * 27) * StRows::kPitchBytes>;
    using Hs = R<DS::kOffset - StRows::kPitchBytes, StRows>;   // (rows >= 1 only)
    // K2 phase (k2phase::K2Block's L interface): X / N rows over the dead K1 segments / P, PW | OUT tiles right below the embed
    // segments (inside P: prefetched in the G1 phase when 16 T + 2 P rows end below them), BD tiles over the embed segments + D (after
    // stage 3), the high region outside the G1 footprint: staging S = D | O, vectors, PM tiles
    using X = R<0, k2phase::XRows, Cfg::X_BYTES>;
    using N = After<X, k2phase::NRows, Cfg::N_BYTES>;
    using OUTW = R<E2::kOffset - k2phase::SOut::size(), k2phase::SOut, k2phase::SOut::size()>;
    using PWW = R<OUTW::kOffset - k2phase::SPw::size(), k2phase::SPw, k2phase::SPw::size()>;
    using BDW = R<E2::kOffset, k2phase::SBd, k2phase::SBd::size()>;
    using S = After<mlbased_core::SmemMaxEnd<DS, BDW>, k2phase::SRows, Cfg::A_BYTES, 128>;
    using D = R<S::kOffset, k2phase::NRows, Cfg::D_BYTES>;
    using O = After<D, k2phase::NRows, Cfg::D_BYTES>;
    using VEC = After<S, Obj<Params::Vec>, sizeof(Params::Vec)>;
    using PMW = After<VEC, k2phase::SPm, k2phase::SPm::size()>;
    using G1B = After<PMW, g1phase::G1Bars, g1phase::G1Bars::size(), 8>;          // G1 parameter-segment mbarriers
    using K2B = After<G1B, k2phase::Bars, k2phase::Bars::size(), 8>;          // K2 unit / hand-off mbarriers
    static constexpr size_t TOTAL = K2B::kEnd;
    static bool __host__ __device__ pw_early(int T) { return P::kOffset + size_t(16 * T + 2) * StRows::kPitchBytes <= PWW::kOffset; }
    // K2 hand-off: staging written by the G1 phase (+ peer halo pushes, B_HALO), vectors waited in the unit, trigger point at run time
    static constexpr bool kStageSplit = false, kHalo = true, kVecWait = true, kZeroRow = true;
    static constexpr int kTrig = -1, kProbe = 0;
};
static_assert(Lay::TOTAL + 512 <= 101376, "smem budget");
// the G12 configuration: 28 warps (G1 phase: window / spare warps; K2 phase: the 28-warp unit, or 16 warps after setmaxnreg)
struct G12Config {
    static constexpr int kThreads = g12::kThreads, kWarps = g12::kWarps, kK2Warps = g12::kK2Warps, kK2Reg = g12::kK2Reg;
    using Smem = Lay;
};
#ifdef __CUDACC__
// X1 hand-off between the attention and the FFN half of a split enc0 window: the pad bytes (column 128, never read by the K2 PM) of
// the K2 staging rows h * 64 + 2 lane + c
__device__ __forceinline__ void store_x1(const k2phase::SRows& sS, int h, const swin16::WinT32& X1, int lane) {
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const auto& f = X1.mma[0][c];
        sS.store_elems(h * 64 + 2 * lane + c, 128, make_uint4(f.reg[0][0], f.reg[0][1], f.reg[0][2], f.reg[0][3]));
    }
}
__device__ __forceinline__ swin16::WinT32 load_x1(const k2phase::SRows& sS, int h, int lane) {
    swin16::WinT32 X1;
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const uint4 v = sS.template load_elems<uint4>(h * 64 + 2 * lane + c, 128);
        X1.mma[0][c].reg[0][0] = v.x; X1.mma[0][c].reg[0][1] = v.y; X1.mma[0][c].reg[0][2] = v.z; X1.mma[0][c].reg[0][3] = v.w;
    }
    return X1;
}
#endif
static_assert(Lay::N::kEnd <= Lay::PWW::kOffset && Lay::PWW::kOffset % 16 == 0 && Lay::N::kEnd <= Lay::BDW::kOffset && Lay::S::kOffset % 128 == 0,
              "layout");
}  // namespace g12
}  // namespace mlchest

#endif  // CUPHY_ML_CHEST_MODEL_CHAIN_BLOCKS_G12_CUH
