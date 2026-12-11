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

#ifndef CUPHY_ML_CHEST_MODEL_CHAIN_BLOCKS_G4_CUH
#define CUPHY_ML_CHEST_MODEL_CHAIN_BLOCKS_G4_CUH

// G4 layer blocks (kernels/g4.cuh), namespace g4:
//   dec2 swin window (C32 win16 attention + GEGLU FFN on fp16 fragments), K9 conv-GEGLU up-projection, K11 head.
#include "chain_blocks.cuh"
#include "tensor_view.hpp"

// ================================================================================================ G4 blocks: dec2 swin window

// dec2 swin block of G4 (dec_stages.2.swin, C 32, 2 heads x 16, window 16) on one 16-token window per warp:
//   attention: PN1 fp16 -> e4m3, to_qkv QMMA (f16 acc, fp16 epilogues), V^T = Wv . XN^T, scores f16 acc + bias, exp bit trick, fp32
//   row sums, fast-math division, fp16 P, P.V f16 acc, e4m3 O, to_out QMMA, residual + guard #attn (fp32 sqrt clamp, RN16);
//   FFN FP16: n2 = hfma(x1, s, b); value / gate = f16-acc chains (bias C, k16 chunks of the residual channels); GeGLU half2 + gmc
//   sqrt clamp; fc2 f16-acc chain (bias C, hidden chunks 0..3); x = hadd(y, x1); guard #ffn.
// Register mapping (one warp = one window = one MMA M-tile): lane (g, t) owns rows g, g + 8 and channels 8t .. 8t + 7 of the
// residual stream; the FP8 A fragment of the PN1 output is a register permutation of it (no data movement).  The weights
// live in shared memory as core tile-layout tiles (512 B, tile-row-major) read through Q / H ParamSharedView views.
// Also: the hybrid-sqrt clamps (fp32 RN in the spec op order, sqrt.approx) shared with the K9 skip_norm of the G4 blocks below.
namespace mlchest {
namespace g4 {

using QA = mlbased_core::MMAMatrixA<mlbased_core::DType::F8>;
using QB = mlbased_core::MMAMatrixB<mlbased_core::DType::F8>;

// ------------------------------------------------------------------------------------------------ parameters (device layout)
// fp16 epilogue constants per t: {scale(2t,2t+1), scale(2t+8,2t+9), bias(2t,2t+1), bias(2t+8,2t+9)} as half2 bits
struct alignas(16) EpiH { uint4 v[4]; };
// attention: three use-ordered segments, each bulk-copied into smem with its own mbarrier
template <int... E> using QBufB = mlbased_core::ParamBufferB<mlbased_core::DType::F8, E...>;
template <int... E> using QBufA = mlbased_core::ParamBufferA<mlbased_core::DType::F8, E...>;
template <int... E> using HBufB = mlbased_core::HParamBufferB<E...>;
template <int... E> using HBufA = mlbased_core::HParamBufferA<E...>;
struct alignas(16) AttnSegA0 {                   // PN1 + to_qkv
    uint4 pn1h[4][2];                            // per t: half2 scale / bias of PN1 (1/sA(to_qkv) folded), slot 2nn+hi
    EpiH sqkv[4];                                // fp16 sA*sW: Q *query_scale/Pk, K *Pk (Pk power of two)
    QBufB<4, 32, 16> wqk;                        // to_qkv Q0 Q1 K0 K1 (F8 B, K = 32)
    QBufA<2, 16, 32> wv;                         // to_qkv V0 V1 as F8 A tiles (V^T = Wv . XN^T)
    uint2 svt[2][8];                             // V^T row scales per head, per g: {s(d=g), s(d=g+8)} * Pv as half2
};
struct alignas(16) AttnSegA0b {                  // attention bias
    HBufA<2, 16, 16> abias;                      // FP16 C fragments: pos bias - max(0,max)
    float out_inv_sa;                            // 1/(sA(to_out)*Pv)  (power of two)
    uint pad0_[3];
};
struct alignas(16) AttnSegA1 {                   // to_out + guard + PN2
    QBufB<2, 32, 16> wout;                       // [out tile] F8, K = inner(32)
    EpiH eout[2];                                // fp16 (s*Po, b*Po)
    uint4 pn2h[4][2];                            // per t: half2 scale / bias of PN2 (ff_norm affine; FFN FP16: no Q-op scale)
    uint out_invp;                               // half2 1/Po
    uint guard_h[4];                             // (unused by the hybrid-sqrt guards; layout kept)
    float guard_f[4];
    uint pad1_[3];
};
struct alignas(16) GegConst { uint limv, limg64, limg2, gk0, gk1, gk2, negS64, limh; };
struct alignas(16) FfnSegF0 {    // value / gate
    HBufB<4, 32, 16> wv, wg;     // F16 B fragments [hidden tile j][K: residual k16 chunk kc] (K slot k of chunk kc = channel perm_ch(kc, k))
    uint2 cbv[4][4], cbg[4][4];  // bias C fragments [j][t]: {b(16j+2t, +1), b(16j+2t+8, +9)} (half2)
    GegConst k;                  // GeGLU constants (scales S = Pv = Pg = 1)
};
struct alignas(16) FfnSegF1 {    // fc2
    HBufB<2, 64, 16> w2;         // fc2 F16 B fragments [out tile nn][K: hidden chunk j] (N col n = channel perm_ch(nn, n))
    uint2 cb2[2][4];             // fc2 bias C fragments [nn][t]
};
// half2 poly constant slots (layout kept: the poly clamp mode is not launched)
struct alignas(16) PolyH {
    uint4 g4[2][4][4];
    uint2 g2[2][4][4];
    uint4 m4[4][4];
    uint2 m2[4][4];
};
// hybrid-sqrt clamp constants (smem): guards [gi][0] = {lo0, lo1, hi0, hi1}, [1] = {tlo2.., thi2..}, [2] = 0.5 {lo0, lo1, hi0, hi1}
// per [pair][t]; gmc [j][t]: S hi, (S t)^2, 0.5 S hi of channels {16j+2t, +1, 16j+2t+8, +9}
struct alignas(16) PolyDev {
    float4 gq[2][3][4][4];
    PolyH h;
    float4 gmc[4][4], gmc2[4][4], gmcr[4][4];
};
// phase-B parameter block (bulk-copied into smem as its 5 use-ordered segments)
struct alignas(16) PBD {
    AttnSegA0 a0;
    AttnSegA0b a0b;
    AttnSegA1 a1;
    FfnSegF0 f0;
    FfnSegF1 f1;
};

#if defined(__CUDACC__)
#ifndef G4_DEV
#define G4_DEV __device__ __forceinline__
#endif
using swin16::u2h;
using swin16::h2u;
using HFragA = mlbased_core::HMMAMatrixA;
using FragC = mlbased_core::MMAMatrix<mlbased_core::DType::F16, mlbased_core::MatrixLayout::A>;   // fp16 accumulator (A layout)

// the fragment at coord of a shared weight view (relaxed load at the warp lane; the segments land once per CTA, ordered by their
// mbarrier waits)
template <class V>
G4_DEV typename V::MMAType lv(const V& v, const typename V::coord_t& c, int lane) { return v.load_from_lane(c, lane); }
// bulk copy with its expected bytes posted on the barrier
G4_DEV void bulk(void* dst, const void* src, unsigned bytes, unsigned long long* bar) {
    mlbased_core::ml_mbarrier_arrive_expect_tx(bar, bytes);
    chainrt::BulkCopy::g2s(dst, src, bytes, bar);
}

// ------------------------------------------------------------------------------------------------ hybrid-sqrt clamps
// fp32 RN in the spec op order (ref12_hc smin_sqrt / smax_sqrt), sqrt.approx.ftz:
//   smin(v, b, t2): d = v - b; q = d*d; q = q + t2; r = sqrt(q); s = v + b; y = s - r; y = 0.5*y   (smax: y = s + r);  t2 = fp32(t*t)
//   as y = fma(-0.5, r, fma(0.5, v, hb)) with hb = 0.5 b (smax: fma(+0.5, r, ...)): the same value with one op less
struct SqrtClamp {
    static G4_DEV float smin(float v, float b, float hb, float t2) {
        const float d = __fsub_rn(v, b), r = chainrt::sqrt_approx(__fadd_rn(__fmul_rn(d, d), t2));
        return __fmaf_rn(-0.5f, r, __fmaf_rn(0.5f, v, hb));
    }
    static G4_DEV float smax(float v, float a, float ha, float t2) {
        const float d = __fsub_rn(v, a), r = chainrt::sqrt_approx(__fadd_rn(__fmul_rn(d, d), t2));
        return __fmaf_rn(0.5f, r, __fmaf_rn(0.5f, v, ha));
    }
    static G4_DEV float clamp(float v, float lo, float hi, float hlo, float hhi, float tlo2, float thi2) {
        return smax(smin(v, hi, hhi, thi2), lo, hlo, tlo2);
    }
    // pn affine of the spec (mul then add, two roundings) + clamp
    static G4_DEV float affine_clamp(float x, float a, float b, float lo, float hi, float hlo, float hhi, float tlo2, float thi2) {
        return clamp(__fadd_rn(__fmul_rn(x, a), b), lo, hi, hlo, hhi, tlo2, thi2);
    }
};

// ------------------------------------------------------------------------------------------------ the dec2 block
using swin16::WinT16; using swin16::WinT32; using swin16::WinT64;
using swin16::zeros; using swin16::cbias_view; using mlbased_core::bmma; using mlbased_core::BmmaLoads; using mlbased_core::tiles; using mlbased_core::load_tensor;
using mlbased_core::map_frags; using mlbased_core::FragPos;
struct Dec2Swin {
    // weight views with the struct members' logical extents: to_qkv Q0 Q1 K0 K1 [4][K 32][N 16] B, V0 V1 [2][M 16][K 32] A
    // (V^T = Wv . XN^T), to_out [2][K 32][N 16] B; FFN value / gate [hidden tile 4][K = kc 2 x 16][N 16], fc2 [nn 2][K = j 4 x 16][N 16]
    using VQk = mlbased_core::QParamSharedViewB<4, 32, 16>;
    using VVa = mlbased_core::QParamSharedViewA<2, 16, 32>;
    using VOut = mlbased_core::QParamSharedViewB<2, 32, 16>;
    using VFfn = mlbased_core::HParamSharedViewB<4, 32, 16>;
    using VFc2 = mlbased_core::HParamSharedViewB<2, 64, 16>;
    static_assert(sizeof(AttnSegA0::wqk) == VQk::size() && sizeof(AttnSegA0::wv) == VVa::size() && sizeof(AttnSegA1::wout) == VOut::size() &&
                      sizeof(FfnSegF0::wv) == VFfn::size() && sizeof(FfnSegF1::w2) == VFc2::size(),
                  "dec2 view extents");
    using QX = mlbased_core::QTensorA<16, 32>;      // e4m3 A: the PN1 output / the attention output (16 tokens x 32 channels)
    using WinVT = mlbased_core::HTensorA<32, 16>;   // V0^T | V1^T (row 16 h + d, 16 tokens)
    static G4_DEV uint4 ld_eh(const EpiH& e, int t) { return e.v[t]; }
    // fp16 epilogues of the accumulator register at f (EpiH record e of its tile): scale only y = fp16(acc * s), scale + bias
    // y = fp16(acc * s + b)
    static G4_DEV uint epi_h(uint acc, uint4 e, FragPos f) { return h2u(__hmul2(u2h(acc), u2h(f.col_half() ? e.y : e.x))); }
    static G4_DEV uint epi_hb(uint acc, uint4 e, FragPos f) {
        return h2u(__hfma2(u2h(acc), u2h(f.col_half() ? e.y : e.x), u2h(f.col_half() ? e.w : e.z)));
    }
    // PowerNorm affine on the fp16 residual tiles (n = fp16(x*s' + b')) -> F8 A tensor (fp16 -> e4m3 RN sat)
    static G4_DEV QX pn_quant(const uint4 (&pn)[2], const WinT32& X1) { return mlbased_core::h2q(swin16::pn_affine(pn, X1)); }
    // exp bit trick (ref12.exp_approx: t = fp16(fp16(s*0.044921875) + 1.30078125), clamp, bits (t-15360)<<5) on a half2
    static G4_DEV uint exp2_hc(uint s) {
        __half2 t = __hadd2(__hmul2_rn(u2h(s), __float2half2_rn(0.044921875f)), __float2half2_rn(1.30078125f));
        t = __hmin2(__hmax2(t, __float2half2_rn(1.03125f)), __float2half2_rn(1.5693359375f));
        return h2u(t) * 32u + (0u - 0x3C003C00u * 32u);
    }
    // residual guard gi (0 #attn, 1 #ffn) on the half2 of channel pair `pair` of lane t: sqrt clamp in fp32 on the fp16 residual, RN16
    template <int CM>
    static G4_DEV uint guard(uint vv, const PolyDev* pp, int gi, int t, int pair) {
        static_assert(CM == 2, "hybrid-sqrt clamp mode only");
        const float2 v = __half22float2(u2h(vv));
        const float4 b = pp->gq[gi][0][pair][t], k = pp->gq[gi][1][pair][t], hh = pp->gq[gi][2][pair][t];
        return h2u(__floats2half2_rn(SqrtClamp::clamp(v.x, b.x, b.z, hh.x, hh.z, k.x, k.z), SqrtClamp::clamp(v.y, b.y, b.w, hh.y, hh.w, k.y, k.w)));
    }
    // GeGLU (S-scaled fp16 domain) + gmc sqrt clamp (upper) of reg i of hidden tile j: GeGLU half2, H = clamp(H, +-64S);
    // fp16(smin(fp32(H), S hi, (S t)^2)); max(-64S)
    template <int CM>
    static G4_DEV uint geglu(uint V, uint G, const PolyDev* pp, int j, int t, int i, const GegConst& k) {
        static_assert(CM == 2, "hybrid-sqrt clamp mode only");
        const bool up = i >> 1;
        const float4 hv = pp->gmc[j][t], tv = pp->gmc2[j][t], hh = pp->gmcr[j][t];   // hh = 0.5 S hi
        const __half2 lv = u2h(k.limv), lg = u2h(k.limg64), l2 = u2h(k.limg2);
        const __half2 vc = __hmin2(__hmax2(u2h(V), __hneg2(lv)), lv);
        const __half2 xg = __hmin2(u2h(G), lg);
        const __half2 y = __hmin2(__hmax2(u2h(G), __hneg2(l2)), l2);
        const __half2 t1 = __hfma2(u2h(k.gk2), __habs2(y), u2h(k.gk1));
        const __half2 t2 = __hfma2(y, t1, u2h(k.gk0));
        __half2 H = __hmul2(vc, __hmul2(xg, t2));
        const __half2 lh = u2h(k.limh);
        H = __hmin2(__hmax2(H, __hneg2(lh)), lh);
        const float2 hf = __half22float2(H);
        H = __floats2half2_rn(SqrtClamp::smin(hf.x, up ? hv.z : hv.x, up ? hh.z : hh.x, up ? tv.z : tv.x),
                              SqrtClamp::smin(hf.y, up ? hv.w : hv.y, up ? hh.w : hh.y, up ? tv.w : tv.y));
        return h2u(__hmax2(H, u2h(k.negS64)));
    }
    // attention core of one window: scores (bias in the accumulator), exp, key mask, fp32 row sums, P.V -> e4m3 to_out input.
    // QK: Q0 Q1 K0 K1, VT: V0^T | V1^T (row 16 h + d); K_h^T and V_h are the in-register transposes of the K_h / V_h^T tiles
    static G4_DEV QX attn_core(const PBD& p, const WinT64& QK, const WinVT& VT, int lane, uint2 kmv) {
        const __half2 km0 = u2h(kmv.x), km1 = u2h(kmv.y);
        const float isa_f = p.a0b.out_inv_sa;
        WinT16 O[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            // S_h = Q_h K_h^T + the attention bias of head h (abias [head 2][16][16])
            const WinT16 S = bmma(QK.template slice<16, 16>({0, 16 * h}), QK.template slice<16, 16>({0, 16 * (2 + h)}).transpose(),
                                  load_tensor<WinT16>(p.a0b.abias.get_view_shared(lane).template slice<1, 16, 16>({h, 0, 0}).template squeeze<0>()));
            // E = exp(S) x key mask (column half), fp32 row sums, P = fp16(E / rowsum) (row half)
            const WinT16 E = map_frags([&](uint sv, FragPos f) { return h2u(__hmul2(u2h(exp2_hc(sv)), f.col_half() ? km1 : km0)); }, S);
            const float2 rs = mlbased_core::row_sums_f32(E);
            const float il = isa_f / fmaxf(rs.x, 6.2e-5f), ih = isa_f / fmaxf(rs.y, 6.2e-5f);
            const WinT16 Pm = map_frags([&](uint ev, FragPos f) {
                const float inv = f.row_half() ? ih : il;
                const float2 e = __half22float2(u2h(ev));
                return swin16::f2h2(e.x * inv, e.y * inv);
            }, E);
            O[h] = bmma(Pm, VT.template slice<16, 16>({16 * h, 0}).transpose(), zeros<WinT16>());
        }
        return mlbased_core::h2q(O[0].template concatenate<-1>(O[1]));
    }
    // attention half: X1 = guard(to_out(attn(PN1(X))) + X); stage_wait(s): s = 0 before V^T, 1 before abias, 2 before segment A1
    template <int CM, class SW>
    static G4_DEV void attention(const PBD& p, const PolyDev* pp, const WinT32& X, WinT32& X1, int lane, SW&& stage_wait, uint2 kmv) {
        const int t = lane & 3;
        const QX xq = pn_quant(p.a0.pn1h[t], X);
        // to_qkv Q0 Q1 K0 K1 = XN . Wqk (the [tile 4][K 32][N 16] buffer as K x (tile, N)), fp16 scale per tile
        WinT64 QK = bmma<BmmaLoads::PerK>(xq, p.a0.wqk.get_view_shared(lane).template permute<1, 0, 2>().template flatten<1, 2>(), zeros<WinT64>());
        QK = map_frags([&](uint v, FragPos f) { return epi_h(v, ld_eh(p.a0.sqkv[f.tc], t), f); }, QK);
        const int g = lane >> 2;
        stage_wait(0);
        // V0^T | V1^T = Wv (the [head 2][16][K 32] A buffer as rows 16 h + d) . XN^T, row scales per head
        WinVT VT = bmma<BmmaLoads::PerK>(p.a0.wv.get_view_shared(lane).template flatten<0, 1>(), xq.transpose(), zeros<WinVT>());
        VT = map_frags([&](uint v, FragPos f) {   // row tile h = head
            const uint2 sv = p.a0.svt[f.tr][g];
            return h2u(__hmul2(u2h(v), u2h(f.row_half() ? sv.y : sv.x)));
        }, VT);
        stage_wait(1);
        const QX oq = attn_core(p, QK, VT, lane, kmv);
        stage_wait(2);
        // to_out = O . Wout (the [tile 2][K 32][N 16] buffer as K x (tile, N)), fp16 scale + bias per tile
        const WinT32 Y = bmma<BmmaLoads::PerK>(oq, p.a1.wout.get_view_shared(lane).template permute<1, 0, 2>().template flatten<1, 2>(), zeros<WinT32>());
        const __half2 ip = u2h(p.a1.out_invp);
        // X1 = guard #attn(epi(Y) / Po + X), channel pair 2 nn + column half of out tile nn
        X1 = map_frags([&](uint y, uint x, FragPos f) {
            return guard<CM>(h2u(__hfma2(u2h(epi_hb(y, ld_eh(p.a1.eout[f.tc], t), f)), ip, u2h(x))), pp, 0, t, 2 * f.tc + f.col_half());
        }, Y, X);
    }
    // the block on one window: X (fp16 residual tiles) -> o[r][c] (output rows g + 8 r, channel pairs c of the lane);
    // sl.wait(s): parameter segment s (0..4) / 9 = clamp constants
    template <int CM, class SL>
    static G4_DEV void run(const PBD& p, const PolyDev* pp, const WinT32& X, uint (&o)[2][4], int lane, SL& sl, uint2 kmv) {
        const int t = lane & 3;
        WinT32 X1;
        sl.wait(0);
        sl.wait(9);
        attention<CM>(p, pp, X, X1, lane, [&](int st) { if (st > 0) sl.wait(st); }, kmv);
        const FfnSegF0& f = p.f0;
        const FfnSegF1& f1 = p.f1;
        // n2 = fp16(x1 * s + b) (ff_norm affine, no Q-op scale): slot 2nn + (i >> 1) <-> channels 8t + 4nn + 2(i >> 1) + {0, 1}
        const WinT32 N = swin16::pn_affine(p.a1.pn2h[t], X1);
        sl.wait(3);
        WinT64 Hh;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            // value / gate of hidden tile j = N . Wv_j + bv_j, N . Wg_j + bg_j (Wv_j / Wg_j: [K 32][N 16] slices of the buffers)
            const WinT16 av = bmma<BmmaLoads::PerK>(N, f.wv.get_view_shared(lane).template slice<1, 32, 16>({j, 0, 0}).template squeeze<0>(),
                                                    cbias_view(f.cbv[j], t));
            const WinT16 ag = bmma<BmmaLoads::PerK>(N, f.wg.get_view_shared(lane).template slice<1, 32, 16>({j, 0, 0}).template squeeze<0>(),
                                                    cbias_view(f.cbg[j], t));
#pragma unroll
            for (int i = 0; i < 4; ++i) Hh.mma[0][j].reg[0][i] = geglu<CM>(av.mma[0][0].reg[0][i], ag.mma[0][0].reg[0][i], pp, j, t, i, f.k);
        }
        sl.wait(4);
#pragma unroll
        for (int nn = 0; nn < 2; ++nn) {   // fc2 out tile nn = H . W2 tile nn [K 64][N 16] + b2 (each tile's guard right after its product)
            const WinT16 y = bmma<BmmaLoads::PerK>(Hh, f1.w2.get_view_shared(lane).template slice<1, 64, 16>({nn, 0, 0}).template squeeze<0>(),
                                                   cbias_view(f1.cb2[nn], t));
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = i & 1, cc = 4 * nn + 2 * (i >> 1);
                o[r][cc >> 1] = guard<CM>(h2u(__hadd2(u2h(y.mma[0][0].reg[0][i]), u2h(X1.mma[0][nn].reg[0][i]))), pp, 1, t, 2 * nn + (i >> 1));
            }
        }
    }
    // the window's dec2 input X (16 tokens x 32 channels) from the U2 rows: lane (g, t) holds U rows of fine positions s[r] =
    // 16 wn - 8 + g + 8 r (clamped to the sample), 16 B chunk t
    template <class URowsT>
    static G4_DEV void load_window(const URowsT& uv, int ubase, int wn, int L0, int lane, WinT32& X, int (&s)[2]) {
        const int g = lane >> 2, t = lane & 3;
#pragma unroll
        for (int r = 0; r < 2; ++r) s[r] = 16 * wn + g + 8 * r - 8;
        X = swin16::load_rows([&](int r) { return uv.template load_elems<uint4>(ubase + min(max(s[r], 0), L0 - 1), 8 * t); });
    }
    // the window output rows o[r] back to the U2 rows of the sample's own positions s[r]
    template <class URowsT>
    static G4_DEV void store_window(const URowsT& uv, int ubase, const int (&s)[2], int L0, const uint (&o)[2][4], int lane) {
#pragma unroll
        for (int r = 0; r < 2; ++r)
            if (s[r] >= 0 && s[r] < L0) uv.store_elems(ubase + s[r], 8 * (lane & 3), make_uint4(o[r][0], o[r][1], o[r][2], o[r][3]));
    }
    // the 5 use-ordered parameter segments (A0a qkv | A0b attention bias | A1 to_out | F0 value / gate | F1 fc2) of src into the
    // smem image dst, completing on bars 0..4
    template <class Dst, class Bars>
    static G4_DEV void issue_params(const PBD& src, const Dst& dst, const Bars& bars) {
        mlbased_core::copy_async(mlbased_core::SmemObject<AttnSegA0>(&dst->a0), src.a0, bars, 0);
        mlbased_core::copy_async(mlbased_core::SmemObject<AttnSegA0b>(&dst->a0b), src.a0b, bars, 1);
        mlbased_core::copy_async(mlbased_core::SmemObject<AttnSegA1>(&dst->a1), src.a1, bars, 2);
        mlbased_core::copy_async(mlbased_core::SmemObject<FfnSegF0>(&dst->f0), src.f0, bars, 3);
        mlbased_core::copy_async(mlbased_core::SmemObject<FfnSegF1>(&dst->f1), src.f1, bars, 4);
    }
};
#endif  // __CUDACC__

}  // namespace g4
}  // namespace mlchest

// ================================================================================================ G4 blocks: K9 conv-GEGLU up

// K9 of G4 (dec_stages.2.up: skip_norm2 of the S0 channels, cg_reduce / cg_pw / cg_expand) as FP16 Q-ops (HMMA m16n8k16, f32
// accumulate), on the coarse rows of one window segment:
//   X = [PS2h | sqrt clamp(S0 * s + b)] -> s2d(4) (16 groups x 16 cch per coarse row)
//   cg_reduce (15 taps, replicate pad 7) as tap QUADS: T[s, e] = rn16(4-instruction f32 chain u = 0..3 (one m16n8k16 each, from 0)
//     of X[s+u] (group's 16 cch) x W[4e+u]) (tap 15 = 0), e = 0..3;  acc = sum_e T[r+1+4e, e] (fp32, from 0, ascending);
//     R = rn16(c64(fadd(acc, bias)))
//   cg_pw: f32 acc initialised with the fp32 bias, 2 instructions (ch 0..15, 16..31); P = rn16(c64(acc))
//   cg_expand: f32 acc = bias, 6 instructions (tap 0..2 x ch 0..15 / 16..31, tap-major; rows r-1, r, r+1 replicate);
//     U2 = clamp(rn16(acc), +-64), d2s(4)
// The S0 half reads row-major X rows (ldmatrix through XHRows); the PS2 half builds its A fragments in registers straight from the
// global rows (RowSlideA: one load per row, the tap shift by shuffles), in the K order the cg_reduce B fragments were packed for.
namespace mlchest {
namespace g4 {

// ------------------------------------------------------------------------------------------------ parameters
template <int N> using F32Buf = mlbased_core::ParamBufferA<mlbased_core::DType::F32, N>;
constexpr int NCF = 648;   // constants region (floats; the head constants reuse it in phase C)
struct alignas(16) K9Const {   // cp.async into smem per thread
    F32Buf<32> rb, pwb;        // cg_reduce bias (o = 2g+n), cg_pw bias
    F32Buf<128> exb;           // cg_expand bias (s2d channel)
    F32Buf<32> s, b, lo, hi, klo, khi, clo, chi;   // S0 skip_norm: s, b, lo, hi, tlo2, thi2, 0.5 lo, 0.5 hi (S0 channel)
    F32Buf<NCF - 448> reserve_;                    // (the phase-C head constants overlay the region)
};
// K9 m16n8k16 B fragments, two per native 16x16 B tile (fragment f = columns 8f .. 8f+7, MMA column block f: mma_half<f>):
// cg_reduce PS2 groups [group pair][u] (f = group), S0 groups [g8][u pair] (f = u & 1), cg_pw [nt] (f = kc),
// cg_expand [tap][kc][T pair] (f = T & 1)
struct alignas(16) K9PwEx {   // one bulk copy (phase A, over the X half)
    HBufB<4, 16, 16> pw;
    HBufB<3, 2, 8, 16, 16> ex;
};
struct alignas(16) PhaseA16 {
    K9Const c;
    HBufB<4, 4, 16, 16> red_p;   // cg_reduce, PS2 groups
    HBufB<8, 2, 16, 16> red_s;   // cg_reduce, S0 groups
    K9PwEx pwex;
};

#if defined(__CUDACC__)
using AccF1 = mlbased_core::MMAAccF32<1>;   // fp32 m16n8 accumulator
using AccT8 = mlbased_core::TensorAccF32<16, 8>;   // fp32 m16n8 accumulator tensor (one MMA column block)
using mlbased_core::n8_pairs;
using RowSwizzle = mlbased_core::RowSwizzle;
using mlbased_core::DType;

// A fragment of an m16n8k16 HMMA built in registers (rows / K permuted by the producer's layout)
G4_DEV HFragA frag_a(uint a0, uint a1, uint a2, uint a3) { HFragA a; a.reg[0][0] = a0; a.reg[0][1] = a1; a.reg[0][2] = a2; a.reg[0][3] = a3; return a; }

// register-built A rows of T(PS2): lane (gr, q) holds fine row q, 8 channels of X rows base + gr (r0) and base + 8 + gr (r1)
// (+ rows base + 16 .. 18 on the gr = 0 lanes, cx); slide(uu) moves every row by one (row gr + uu + 1 from lane gr + 1, rows
// 16 + uu from the gr = 0 lane's cx) with shuffles, so each X row is loaded once per tile
struct RowSlideA {
    uint4 r0, r1;
    uint4 cx[3];
    int src;
    bool lead;
    // ldrow(row, q): the lane's 8 channels of X row `row`, fine row q
    template <class LdRow>
    G4_DEV void load(LdRow&& ldrow, int base, int lane) {
        const int gr = lane >> 2, q = lane & 3;
        r0 = ldrow(base + gr, q); r1 = ldrow(base + 8 + gr, q);
        cx[0] = make_uint4(0u, 0u, 0u, 0u); cx[1] = cx[0]; cx[2] = cx[0];
        lead = gr == 0;
        if (lead) { cx[0] = ldrow(base + 16, q); cx[1] = ldrow(base + 17, q); cx[2] = ldrow(base + 18, q); }
        src = ((gr + 1) & 7) * 4 + q;
    }
    G4_DEV HFragA lo() const { return frag_a(r0.x, r1.x, r0.y, r1.y); }   // channels of column block 0
    G4_DEV HFragA hi() const { return frag_a(r0.z, r1.z, r0.w, r1.w); }   // column block 1
    G4_DEV void slide(int uu) {
        const uint4 s0x = lead ? r1 : r0, s1x = lead ? cx[uu] : r1;
        r0.x = __shfl_sync(0xffffffffu, s0x.x, src); r0.y = __shfl_sync(0xffffffffu, s0x.y, src);
        r0.z = __shfl_sync(0xffffffffu, s0x.z, src); r0.w = __shfl_sync(0xffffffffu, s0x.w, src);
        r1.x = __shfl_sync(0xffffffffu, s1x.x, src); r1.y = __shfl_sync(0xffffffffu, s1x.y, src);
        r1.z = __shfl_sync(0xffffffffu, s1x.z, src); r1.w = __shfl_sync(0xffffffffu, s1x.w, src);
    }
};

template <int THW>
struct Up4 {
    using VRedP = mlbased_core::HParamSharedViewB<4, 4, 16, 16>;
    using VRedS = mlbased_core::HParamSharedViewB<8, 2, 16, 16>;
    using VPw = mlbased_core::HParamSharedViewB<4, 16, 16>;
    using VEx = mlbased_core::HParamSharedViewB<3, 2, 8, 16, 16>;
    // row-major shared rows (fp16, element columns): X half (S0 groups) [row][8 groups x 16 cch] (256 B rows, chunk ^ (row & 7));
    // T [row][THW words]: half2 [tap quad e][group 8] + pad; R / P [row][32] (64 B rows, chunk ^ ((row >> 1) & 3), conflict-free
    // ldmatrix over 8 rows); U2 staging [4 er + fine row][32] (64 B, chunk ^ ((row >> 2) & 3))
    using XHRows = mlbased_core::RowMappedView<DType::F16, mlbased_core::RowClampHi, RowSwizzle::Xor16BRow8, 256>;
    using TRows = mlbased_core::RowMappedView<DType::F16, mlbased_core::RowIdentity, RowSwizzle::None, THW * 4>;
    template <class Map = mlbased_core::RowIdentity> using RPRows = mlbased_core::RowMappedView<DType::F16, Map, RowSwizzle::Xor16B, 64>;
    using URows = mlbased_core::RowMappedView<DType::F16, mlbased_core::RowIdentity, RowSwizzle::Xor16BRow4, 64>;

    static G4_DEV float c64f(float x) { return fminf(64.f, fmaxf(-64.f, x)); }

    // the S0 items k of a thread (X row pr = (tid + STR k) >> 5 of coarse rows row0 .., fine row lane >> 3, group lane & 7: its 4
    // channels), non-coherent loads (S0 is >= 2 launches old); items past XRt rows: zero
    template <int NI, int STR, class SView>
    static G4_DEV void load_s0(uint2 (&s0v)[NI], const SView& sv, int row0, int tid, int lane, int XRt) {
#pragma unroll
        for (int k = 0; k < NI; ++k) {
            const int pr = (tid + STR * k) >> 5;
            s0v[k] = make_uint2(0u, 0u);
            if (pr < XRt) s0v[k] = sv.load_with({row0 + pr, lane >> 3, 4 * (lane & 7)}, chainrt::LdNcV2{});
        }
    }
    // S0 skip_norm (sqrt clamp, CS = {a, b, lo, hi, tlo2, thi2, 0.5 lo, 0.5 hi} per channel) of the loaded S0 items k (X row
    // pr = (tid + STR k) >> 5, fine row lane >> 3, group lane & 7) -> fp16 -> X half (position 4f + c within the group's 32 B)
    template <int NI, int STR>
    static G4_DEV void s0_norm(const K9Const& C, const uint2 (&s0v)[NI], const XHRows& xhv, int tid, int lane, int XRt) {
        const int g8 = lane & 7, f = lane >> 3, cc = 4 * g8;
        const float4 sv = blk::vec_quad(C.s, cc), bv = blk::vec_quad(C.b, cc), lo = blk::vec_quad(C.lo, cc), hi = blk::vec_quad(C.hi, cc);
        const float4 tl = blk::vec_quad(C.klo, cc), th = blk::vec_quad(C.khi, cc), hl = blk::vec_quad(C.clo, cc), hh = blk::vec_quad(C.chi, cc);
#pragma unroll
        for (int k = 0; k < NI; ++k) {
            const int pr = (tid + STR * k) >> 5;
            if (pr < XRt) {
                const float2 x01 = __half22float2(u2h(s0v[k].x)), x23 = __half22float2(u2h(s0v[k].y));
                const float y0 = SqrtClamp::affine_clamp(x01.x, sv.x, bv.x, lo.x, hi.x, hl.x, hh.x, tl.x, th.x);
                const float y1 = SqrtClamp::affine_clamp(x01.y, sv.y, bv.y, lo.y, hi.y, hl.y, hh.y, tl.y, th.y);
                const float y2 = SqrtClamp::affine_clamp(x23.x, sv.z, bv.z, lo.z, hi.z, hl.z, hh.z, tl.z, th.z);
                const float y3 = SqrtClamp::affine_clamp(x23.y, sv.w, bv.w, lo.w, hi.w, hl.w, hh.w, tl.w, th.w);
                xhv.store_elems(pr, 16 * g8 + 4 * f, make_uint2(h2u(__floats2half2_rn(y0, y1)), h2u(__floats2half2_rn(y2, y3))));
            }
        }
    }
    // T[s][e][gl] (half2 of the 2 outputs of group gl, tap quad e = the accumulator column pair q), rows s = 16 m + accumulator row
    static G4_DEV void t_store(const TRows& tv, const AccT8& acc, int m, int gl, int lane) { t_store(tv, acc.acc[0][0], m, gl, lane); }
    static G4_DEV void t_store(const TRows& tv, const AccF1& acc, int m, int gl, int lane) {
#pragma unroll
        for (int i = 0; i < 2; ++i)
            tv.store_elems(16 * m + FragC::lane_row(lane, i), 8 * FragC::lane_col(lane, 0) + 2 * gl, __floats2half2_rn(acc.pair(i).x, acc.pair(i).y));
    }
    // T(S0) unit (m-tile m, S0 group g8): 4 ldmatrix + 4 HMMA, tap 4 e + 2 up + f: X rows shifted by k = 2 up + f (A tile k), the
    // group's [up 2][16][16] fragment pairs as the [64][8] B operand (fragment k = column block f of tile up)
    static G4_DEV AccT8 t_s0(const VRedS& rbs, const XHRows& xhv, int m, int g8, int lane) {
        return mlbased_core::bmma<BmmaLoads::PerK>(
            tiles<16, 64>([&](int, int k) { return xhv.load_lane_row(16 * m + XHRows::lane_row(lane) + k, 16 * g8, lane); }),
            n8_pairs(mlbased_core::ParamLaneView<VRedS>(rbs, lane).template slice<1, 2, 16, 16>({g8, 0, 0, 0}).template squeeze<0>().template flatten<0, 1>()),
            AccT8{}.clear());
    }
    // T(PS2) unit (m-tile, group pair gp; gsel: -1 both groups, else group 2 gp + gsel only): rows from the register-built slide
    static G4_DEV void t_ps2(const VRedP& rbp, RowSlideA& a, int gp, int gsel, AccF1& acc0, AccF1& acc1, int lane) {
        acc0.fill(0.f);
        acc1.fill(0.f);
#pragma unroll
        for (int uu = 0; uu < 4; ++uu) {
            const auto rb = lv(rbp, {gp, uu, 0, 0}, lane);
            if (gsel != 1) acc0 = mlbased_core::mma_half<0>(a.lo(), rb, acc0);
            if (gsel != 0) acc1 = mlbased_core::mma_half<1>(a.hi(), rb, acc1);
            if (uu < 3) a.slide(uu);
        }
    }
    // the same with the group pair's 4 tap fragments in registers (both groups)
    template <class FB>
    static G4_DEV void t_ps2_regs(const FB (&rb)[4], RowSlideA& a, AccF1& acc0, AccF1& acc1) {
        acc0.fill(0.f);
        acc1.fill(0.f);
#pragma unroll
        for (int uu = 0; uu < 4; ++uu) {
            acc0 = mlbased_core::mma_half<0>(a.lo(), rb[uu], acc0);
            acc1 = mlbased_core::mma_half<1>(a.hi(), rb[uu], acc1);
            if (uu < 3) a.slide(uu);
        }
    }
    // R[trr][2g, 2g+1], g = 8h + g8: fp32 sum of the 4 tap quads (from 0, e ascending) + bias, c64, fp16
    // (txr: the T row of R row trr, trr + 16 j in segment j of a pair item)
    template <class RP>
    static G4_DEV void tap(const TRows& tv, const K9Const& C, const RP& rpv, int trr, int g8, int h, int txr) {
        float s0a = 0.f, s1a = 0.f;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float2 v = skf8::h2f(tv.template load_elems<uint32_t>(txr + 1 + 4 * e, 16 * e + 2 * g8));
            s0a = __fadd_rn(s0a, v.x);
            s1a = __fadd_rn(s1a, v.y);
        }
        const int o = 2 * (8 * h + g8);
        const float y0 = c64f(__fadd_rn(s0a, blk::vec_at(C.rb, o))), y1 = c64f(__fadd_rn(s1a, blk::vec_at(C.rb, o + 1)));
        rpv.store_elems(trr, o, __floats2half2_rn(y0, y1));
    }
    // cg_pw MMAs of unit (m-tile mt, n8 tile nt) over R rows (rows past NPWt - 1 read the last): acc initialised with the bias;
    // R [16][32] . (tile nt's fragment pair as the [32][8] B operand: channels 16 kc .. of R with column block kc)
    static G4_DEV AccT8 pw(const VPw& pwv, const K9Const& C, const RPRows<>& R, int mt, int nt, int NPWt, bool act, int lane) {
        AccT8 acc;
        acc.fill_cols(0, {blk::vec_pair(C.pwb, 8 * nt + FragC::lane_col(lane, 0))});
        if (act) {
            const auto rv = R.with_map(mlbased_core::RowClampHi{NPWt - 1});
            acc = mlbased_core::bmma<BmmaLoads::PerK>(tiles<16, 32>([&](int, int kc) { return rv.load_from(16 * mt, 16 * kc, lane); }),
                                                      n8_pairs(mlbased_core::ParamLaneView<VPw>(pwv, lane).template slice<1, 16, 16>({nt, 0, 0}).template squeeze<0>()),
                                                      acc);
        }
        return acc;
    }
    // P written in place of R (after every R read): rn16(c64(acc))
    template <class RP>
    static G4_DEV void pw_store(const RP& rpv, const AccT8& acc, int mt, int nt, int NPWt, int lane) {
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            const int row = 16 * mt + FragC::lane_row(lane, hr);
            const float2 y = acc.acc[0][0].pair(hr);
            if (row < NPWt) rpv.store_elems(row, 8 * nt + FragC::lane_col(lane, 0), __floats2half2_rn(c64f(y.x), c64f(y.y)));
        }
    }
    // cg_expand unit (m-tile mt, fine row nq): 4 n8 tiles T = 4 nq + i (channels 8 i .. 8 i + 7 of fine row nq), taps over P rows
    // prow(e, t - 1) (replicate clamp at the sample edges) -> U2 rows 4 er + nq (d2s), clamp(rn16(acc), +-64)
    // (the [16][96] A of P rows per (tap t, chunk kc) . the [96][32] B of the fine row's two T pairs, k outer: one A tile per k step
    // shared by both column tiles, their B tiles right before the MMAs)
    template <class Prow>
    static G4_DEV void expand(const VEx& exv, const K9Const& C, const RPRows<>& R, const URows& uv, Prow&& prow, int mt, int nq, int NEXt, int lane) {
        mlbased_core::TensorAccF32<16, 32> acc;   // n8 tiles i = 2 ip + h: acc.acc[0][ip].c[h]
#pragma unroll
        for (int ip = 0; ip < 2; ++ip) {
            float2 b[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {   // bias of the s2d channels (ch, ch + 1) = 8 i + the lane's column pair, fine row nq
                const int ch = 8 * (2 * ip + h) + FragC::lane_col(lane, 0);
                b[h] = make_float2(blk::vec_at(C.exb, ch * 4 + nq), blk::vec_at(C.exb, (ch + 1) * 4 + nq));
            }
            acc.fill_cols(ip, b);
        }
        acc = mlbased_core::bmma<BmmaLoads::KOuter>(
            tiles<16, 96>([&](int, int k) { return R.with_map([&](int e) { return prow(e, (k >> 1) - 1); }).load_from(16 * mt, 16 * (k & 1), lane); }),
            tiles<96, 32>([&](int k, int ip) { return lv(exv, {k >> 1, k & 1, 2 * nq + ip, 0, 0}, lane); }), acc);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
                const int er = 16 * mt + FragC::lane_row(lane, hr);
                const float2 y = acc.acc[0][i >> 1].pair(2 * (i & 1) + hr);
                const __half2 hv = __hmin2(__hmax2(__floats2half2_rn(y.x, y.y), __float2half2_rn(-64.f)), __float2half2_rn(64.f));
                if (er < NEXt) uv.store_elems(4 * er + nq, 8 * i + FragC::lane_col(lane, 0), hv);
            }
        }
    }
};
#endif  // __CUDACC__

}  // namespace g4
}  // namespace mlchest

// ================================================================================================ G4 blocks: K11 head

// K11 head of G4 (embed_skip_feat.direct_norm + split_ffr head_2x / fuse_v / fuse_g / up, FP16 HMMA, f16 accumulate), per 16-row
// cat tile and per output m-tile:
//   produce(cat tile): x = fp16(fp16(DS2*ps + pb) + E*sps) (half2), y = max(min(x, hi), lo) (per channel), GELU poly (fp32) ->
//                      head MMA -> cat row = [D 16 | head 16]
//   consume(m-tile):   5-tap fuse_v / fuse_g conv over cat rows (+ kk - 2), v * ApproxGELU(g), up 1x1 (columns permuted to the
//                      depth-to-space order) -> Y rows 2 pos, 2 pos + 1
namespace mlchest {

// head parameters: the smem-resident prefix (PN / clamp constants, head_2x) and tail (up, biases), the fuse_v / fuse_g fragments
struct alignas(16) K11Pre {
    uint4 ps2[4], sps2[4], pb2[4];        // PN affine per channel pair (half2 x 4 per uint4): v = DS2*ps + E*sps + pb (sps = direct_scale*ps)
    uint4 lo2[4], hi2[4];                 // hard clamp bounds per channel pair (fp16 RN of hc_lo / hc_hi)
    mlbased_core::HParamBufferB<32, 16> head;   // head_2x 32->16 [K: k-chunk]
};
struct alignas(16) K11Post {
    mlbased_core::HParamBufferB<16, 16> up;     // up.linear 16->16, output columns permuted to depth-to-space order
    uint2 Cb[4][4];                       // bias fragments: head, fuse_v, fuse_g, up (permuted)
};
struct K11HcParams {
    K11Pre pre;
    mlbased_core::HParamBufferB<5, 32, 16> fv, fg;   // fuse_v / fuse_g [tap][K: k-chunk]
    K11Post post;
};

namespace g4 {
// head constants in smem: the K11HcParams prefix (PN / clamp / Bhead) + its tail (Bup, Cb); fuse_v / fuse_g fragments separately
struct HeadSm {   // the head constants in smem (over the K9 constants)
    K11Pre pre;
    K11Post post;
};

#if defined(__CUDACC__)
struct Head11 {
    // head [K = kc 2 x 16][N 16], up [16][16], fuse_v / fuse_g [tap 5][K = kc 2 x 16][N 16]
    using VHead = mlbased_core::HParamSharedViewB<32, 16>;
    using VUp = mlbased_core::HParamSharedViewB<16, 16>;
    using VFuse = mlbased_core::HParamSharedViewB<5, 32, 16>;
    static_assert(sizeof(K11Pre::head) == VHead::size() && sizeof(K11Post::up) == VUp::size() && sizeof(K11HcParams::fv) == VFuse::size(),
                  "K11 head view extents");
    static G4_DEV unsigned pk(float a, float b) { return h2u(__floats2half2_rn(a, b)); }
    // v * ApproxGELU(g) on fp16 accumulators (half2)
    static G4_DEV __half2 vgelu_h(__half2 v, __half2 g) {
        const __half2 y = __hmax2(__hmin2(g, __float2half2_rn(2.f)), __float2half2_rn(-2.f));
        const __half2 t = __hfma2(__hneg2(__float2half2_rn(3.f / 37.f)), __habs2(y), __float2half2_rn(61.f / 148.f));
        const __half2 gl = __hmul2(g, __hfma2(y, t, __float2half2_rn(0.5f)));
        return __hmul2(v, gl);
    }
    // exact-erf GELU as 0.5x + x^2 P(x^2), P = degree-8 Chebyshev fit of erf(x/sqrt2)/(2x) on |x| <= 4.25 (abs err 5.8e-5), no MUFU
    static G4_DEV float gelu_poly(float x) {
        const float u = x * x;
        float p = 6.46018299e-11f;
        p = fmaf(p, u, -6.0249247e-9f);
        p = fmaf(p, u, 2.47944118e-7f);
        p = fmaf(p, u, -6.0093853e-6f);
        p = fmaf(p, u, 9.71599795e-5f);
        p = fmaf(p, u, -1.12938692e-3f);
        p = fmaf(p, u, 9.87781433e-3f);
        p = fmaf(p, u, -6.64276264e-2f);
        p = fmaf(p, u, 0.398935329f);
        return fmaf(u, p, 0.5f * x);
    }
    // produce cat tile pt (cat rows 16 pt .. +15 = fine positions pos = row - pubase): x = fp16(fp16(DS2*ps + pb) + E*sps); clamp;
    // GELU -> head MMA -> [D | head].  DS2 of a row: RCH and inside the sample = this lane's own window output o[h], else the U row
    // of clamp(pos); E rows are in the cat tile already; D rows from global (drows_of(): the view of the sample's D rows [L0][16],
    // made at the use)
    template <bool RCH, class URowsT, class CatRowsT, class DRowsOf>
    static G4_DEV void produce(const HeadSm& hp, const URowsT& uv, const CatRowsT& catv, DRowsOf&& drows_of, const uint (&o)[2][4], int pt,
                               int pubase, int L0, int lane) {
        const int lrow = lane >> 2, ch = lane & 3, tt = lane & 3;
        const int rd = 16 * pt + (lane >> 1);
        uint4 dval = drows_of().load_with({rd - pubase, 8 * (lane & 1)}, mlbased_core::view_ld::ReadOnly<uint4>{});   // sample-edge replicate
        __half2 ps2v[4], sps2[4], pb2[4], lo2[4], hi2[4];
        {
            auto ld4 = [&](const uint4& a, __half2* o4) { o4[0] = u2h(a.x); o4[1] = u2h(a.y); o4[2] = u2h(a.z); o4[3] = u2h(a.w); };
            ld4(hp.pre.ps2[ch], ps2v); ld4(hp.pre.sps2[ch], sps2); ld4(hp.pre.pb2[ch], pb2); ld4(hp.pre.lo2[ch], lo2); ld4(hp.pre.hi2[ch], hi2);
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int i = 16 * pt + 8 * h + lrow, pos = i - pubase;
            unsigned du[4];
            if (RCH && pos >= 0 && pos <= L0 - 1) {
#pragma unroll
                for (int wq = 0; wq < 4; ++wq) du[wq] = o[h][wq];
            } else {
                const uint4 dv = uv.template load_elems<uint4>(pubase + min(max(pos, 0), L0 - 1), 8 * ch);
                du[0] = dv.x; du[1] = dv.y; du[2] = dv.z; du[3] = dv.w;
            }
            const uint4 evv = catv.template load_elems<uint4>(i, 8 * ch);
            const unsigned eu[4] = {evv.x, evv.y, evv.z, evv.w};
            unsigned ou[4];
#pragma unroll
            for (int wq = 0; wq < 4; ++wq) {
                __half2 hv = __hfma2(u2h(eu[wq]), sps2[wq], __hfma2(u2h(du[wq]), ps2v[wq], pb2[wq]));
                hv = __hmax2(__hmin2(hv, hi2[wq]), lo2[wq]);
                const float2 vf = __half22float2(hv);
                ou[wq] = pk(gelu_poly(vf.x), gelu_poly(vf.y));
            }
            catv.store_elems(i, 8 * ch, make_uint4(ou[0], ou[1], ou[2], ou[3]));
        }
        __syncwarp();
        // head_2x: cat tile [16 x 32] (row view tiles) . Whead + bhead
        const WinT16 acc = bmma<BmmaLoads::PerK>(tiles<16, 32>([&](int, int kc) { return catv.load_from(16 * pt, 16 * kc, lane); }),
                                                 hp.pre.head.get_view_shared(lane), cbias_view(hp.post.Cb[0], tt));
        __syncwarp();
        // [D | head]: head output columns 16.. (accumulator layout), D columns 0..15
#pragma unroll
        for (int i = 0; i < 4; ++i) catv.store_elems(16 * pt + FragC::lane_row(lane, i), 16 + FragC::lane_col(lane, i), acc.mma[0][0].reg[0][i]);
        catv.store_elems(rd, 8 * (lane & 1), dval);
    }
    // consume output m-tile m of its segment (cat tiles ct, ct + 1 -> fine rows 16 (a + m) ..): fuse taps, v * gelu(g), up -> Y rows
    // (yrows_of(): the view of the sample's Y rows [2 L0][8], made at the use)
    template <class CatRowsT, class YRowsOf>
    static G4_DEV void consume(const HeadSm& hp, const VFuse& hbv, const VFuse& hbg, const CatRowsT& catv, YRowsOf&& yrows_of, int ct, int m, int a,
                               int lane) {
        const int tt = lane & 3;
        // fuse_v | fuse_g: K = (tap kk, chunk kc) as 160 rows (cat rows + kk - 2), value | gate columns; k outer (one cat tile per k step)
        const mlbased_core::ParamLaneView<VFuse> fv(hbv, lane), fg(hbg, lane);
        const WinT32 VG = bmma<BmmaLoads::KOuter>(
            tiles<16, 160>([&](int, int k) { return catv.load_from(16 * ct + 6 + (k >> 1), 16 * (k & 1), lane); }),
            tiles<160, 32>([&](int k, int n) { return (n ? fg : fv).load_from({k >> 1, 16 * (k & 1), 0}); }),
            tiles<16, 32>([&](int, int n) { return cbias_view(hp.post.Cb[1 + n], tt).load_from({0, 0}); }));
        // up: v * gelu(g) (value | gate column tiles of VG) [16 x 16] . Wup + bup
        const WinT16 H = map_frags([](uint v, uint g, FragPos) { return h2u(vgelu_h(u2h(v), u2h(g))); }, VG.template slice<16, 16>({0, 0}),
                                   VG.template slice<16, 16>({0, 16}));
        const HFragA y = bmma<BmmaLoads::PerK>(H, hp.post.up.get_view_shared(lane), cbias_view(hp.post.Cb[3], tt)).mma[0][0];
        const bool ev = (tt & 1) == 0;
        const unsigned s1 = __shfl_xor_sync(0xffffffffu, ev ? y.reg[0][2] : y.reg[0][0], 1);
        const unsigned s2 = __shfl_xor_sync(0xffffffffu, ev ? y.reg[0][3] : y.reg[0][1], 1);
        uint2 q0 = ev ? make_uint2(y.reg[0][0], s1) : make_uint2(s1, y.reg[0][2]);
        uint2 q1 = ev ? make_uint2(y.reg[0][1], s2) : make_uint2(s2, y.reg[0][3]);
        const int wo = ev ? tt : 3 + tt;
        const auto yrows = yrows_of();
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {   // fine position pos -> Y rows 2 pos, 2 pos + 1 (d2s, [pos][2 x 8]): the lane pair's 4 channels at word wo
            const int pos = 16 * (a + m) + FragC::lane_row(lane, hr);
            yrows.template store_vec<uint2>({pos, 2 * wo}, hr ? q1 : q0);
        }
    }
};
#endif  // __CUDACC__

}  // namespace g4
}  // namespace mlchest

// ================================================================================================ G4 blocks: G4 layout
// The G4 layer (kernels/g4.cuh): parameter ABI, shared-memory layout, per-instance configuration and the global row views.
namespace mlchest {
namespace g4 {

// ------------------------------------------------------------------------------------------- parameters
struct alignas(16) PhaseBX {   // (hard-guard / FP8-FFN fields of the parameter ABI, not read by the hybrid-sqrt kernel)
    uint4 gh[4][4];
    uint4 hg[2][4][4];
    uint invS, S, glo, ghi;
};
struct G4Sources;   // the G4 tensors of the params blob (blob splitter g4_sources, chain_params.h)
struct G4Params {
    PBD b;                      // phase B (bulk-copied into smem as its 5 use-ordered segments)
    PhaseBX bx;
    PolyDev poly;               // hybrid-sqrt clamp constants of the guards and the gmc (smem)
    PhaseA16 a;                 // K9
    alignas(16) float4 s0p[32]; // S0 skip_norm {lo, hi, tlo2, thi2}, {0.5 lo, 0.5 hi}, {s, b} (host record; the kernel reads a.c)
    float2 s0c[32], s0sb[32];
    alignas(16) uint4 s0h[16][2];
    K11HcParams h;              // K11 head
    unsigned modes, pad_[3];
    // host (chain_params.h): the ParamBuffers of each module from the blob tensors
    void copy_attention_from_blob(const G4Sources& s);      // dec_stages.2.swin.block window_attention + norms (K10)
    void copy_feed_forward_from_blob(const G4Sources& s);   // dec_stages.2.swin.block.feed_forward (K10)
    void copy_clamps_from_blob(const G4Sources& s);         // hybrid-sqrt guards / gmc / S0 skip_norm2 (K9 / K10)
    void copy_up_from_blob(const G4Sources& s);             // dec_stages.2.up cg_reduce / cg_pw / cg_expand (K9)
    void copy_head_from_blob(const G4Sources& s);           // embed_skip_feat direct_norm + split_ffr head / fuse / up (K11)
};
using Params = G4Params;
enum : unsigned { M_POLY = 0x100u, M_POLYK1 = 0x200u, M_SQRT = 0x400u };   // M_SQRT: hybrid-sqrt (the launched clamp mode)

// ------------------------------------------------------------------------------------------- shared memory
constexpr int kXRM = 126, kNPWM = 110, kNEXM = 108, kWINM = 27;   // capacities: X rows 4n + 22, P rows 4n + 6, U rows 4n + 4, windows n + 1
// mbarriers: 0..4 phase-B segments, 5 PWEX, 6 head, 7 / 8 cg_reduce fragments, 9 poly; QX quads, window-init / cat-E / edge-read
constexpr int QXB = 16, QXN = 7, QX_WBI = QXB + QXN, QX_CATE = QX_WBI + 1, QX_ERD = QX_CATE + 1, QX_NB = QX_ERD + 8;
// every G4 mbarrier wait is a try_wait with this suspend-time hint (ns): a waiting warp sleeps instead of polling, so it
// takes no issue slots from the warps that work (in its CTA and in the co-resident CTAs)
constexpr unsigned kSleepNs = 1000000;
static_assert((kNEXM + 15) / 16 <= QXN, "QX mbarriers");
constexpr int ISS = 32 * 27;   // async-copy issuing thread of the ROLE 0 instance (lane 0 of warp 27)
constexpr int THW = 33;        // T row stride (words): [e 4][group 8] half2 + 1 pad
#ifdef __CUDACC__
using U4 = Up4<THW>;
using XHRows = U4::XHRows;
using TRows = U4::TRows;
template <class Map = mlbased_core::RowIdentity> using RPRows = U4::RPRows<Map>;
using URows = U4::URows;
using CatRows = RPRows<>;
#endif
// phase A: K9 constants | barriers | R -> P rows | X half (S0 groups) | T rows | cg_reduce fragments | phase-B params (T(S0) staging
// before they land) | poly constants.  Phases B / C: head constants over K9's; window barriers + fuse_v fragments over R; cat tiles
// and the pw / ex fragments over the X half; U rows + fuse_g fragments over T
struct Lay {
    static constexpr int NWARP = 28, NTH = 32 * NWARP;
    static constexpr int kXR = kXRM, kTR = 128;   // X rows, T rows
    template <size_t O, class V, size_t B = 0> using R = mlbased_core::SmemRegion<O, V, B>;
    template <class P, class V, size_t B> using After = mlbased_core::SmemAfter<P, V, B>;
    template <class T> using Obj = mlbased_core::SmemObject<T>;
    using CS = R<0, Obj<K9Const>, NCF * 4>;
    using HS = R<0, Obj<HeadSm>, sizeof(HeadSm)>;
    using Bars = After<CS, mlbased_core::MBarrierSet<QX_NB>, 384>;
#ifdef __CUDACC__
    using Rr = mlbased_core::SmemRowsAfter<Bars, RPRows<>, kNPWM>;                 // R (cg_reduce out) -> P (cg_pw out)
    using XH = mlbased_core::SmemRowsAfter<Rr, XHRows, kXRM>;                      // X half (S0 groups) fp16 [row][8 groups x 32 B]
    using TH = After<XH, TRows, size_t(128) * THW * 4>;                            // T half [128][THW] words
    using RBP = After<TH, mlbased_core::SharedParamBuffer<decltype(PhaseA16::red_p)>, sizeof(PhaseA16::red_p)>;
    using RBS = After<RBP, mlbased_core::SharedParamBuffer<decltype(PhaseA16::red_s)>, sizeof(PhaseA16::red_s)>;
    using PB = After<RBS, Obj<PBD>, sizeof(PBD)>;
    using TS = R<PB::kOffset, TRows, size_t(kTR) * THW * 4>;                        // T(S0) (ROLE 3), before the phase-B params land
    using POLY = R<(PB::kEnd + 15) / 16 * 16 + 32, Obj<PolyDev>, sizeof(PolyDev)>;
    using U = R<TH::kOffset, URows, size_t(16 * kWINM) * URows::kPitchBytes>;      // U2 staging (dec2 input / sample-edge rows)
    using CAT = R<XH::kOffset, CatRows>;                                            // cat tiles
    using PWEX = R<XH::kOffset, Obj<K9PwEx>, sizeof(K9PwEx)>;
    using HBV = R<Rr::kOffset, mlbased_core::SharedParamBuffer<decltype(K11HcParams::fv)>, sizeof(K11HcParams::fv)>;
    using WBAR = After<HBV, mlbased_core::MBarrierSet<2 * kWINM>, 2 * kWINM * 8>;  // [0, 27) window w, [27, 54) cat tile
    using HBG = After<U, mlbased_core::SharedParamBuffer<decltype(K11HcParams::fg)>, sizeof(K11HcParams::fg)>;
    static constexpr size_t SMEM = POLY::kEnd;
    static_assert(sizeof(K9PwEx) <= XH::kBytes && size_t(16 * kWINM) * 64 <= XH::kBytes && WBAR::kEnd <= XH::kOffset &&
                      HBG::kEnd <= RBS::kEnd && sizeof(HeadSm) <= CS::kBytes && SMEM <= 101376, "smem layout");
    // multi-item CTAs at k > kG4PairMaxK: the K9 constants resident past the layout (loaded by the CTA's first item; CS itself is the
    // head parameters' region later in every item)
    using CSR = R<(SMEM + 15) / 16 * 16, Obj<K9Const>, NCF * 4>;
    static constexpr size_t SMEM_CSR = CSR::kEnd;
    static_assert(SMEM_CSR + 256 <= 101376, "resident K9 constants");
#else
    static constexpr size_t SMEM = 0;
#endif
};

// the k = 6 pair item (two whole entries): 140 X rows (2 x (4 x 12 + 22)), 144 T rows, 26 windows.  The T(S0) staging of the
// warp-specialised phase A (ROLE 3) runs from the phase-B region past its end; the poly constants land after the T(S0) taps in the
// cg_reduce fragment region (dead then) past the head's fuse_g fragments; the rest as Lay.
struct LayP6 {
    static constexpr int NWARP = Lay::NWARP, NTH = Lay::NTH;
    static constexpr int kXR = 140, kTR = 144, kWIN = 26;
    template <size_t O, class V, size_t B = 0> using R = mlbased_core::SmemRegion<O, V, B>;
    template <class P, class V, size_t B> using After = mlbased_core::SmemAfter<P, V, B>;
    template <class T> using Obj = mlbased_core::SmemObject<T>;
    using CS = Lay::CS;
    using HS = Lay::HS;
    using Bars = Lay::Bars;
#ifdef __CUDACC__
    using Rr = Lay::Rr;
    using XH = mlbased_core::SmemRowsAfter<Rr, XHRows, kXR>;
    using TH = After<XH, TRows, size_t(kTR) * THW * 4>;
    using RBP = After<TH, mlbased_core::SharedParamBuffer<decltype(PhaseA16::red_p)>, sizeof(PhaseA16::red_p)>;
    using RBS = After<RBP, mlbased_core::SharedParamBuffer<decltype(PhaseA16::red_s)>, sizeof(PhaseA16::red_s)>;
    using PB = After<RBS, Obj<PBD>, sizeof(PBD)>;
    using TS = R<PB::kOffset, TRows, size_t(kTR) * THW * 4>;                        // T(S0) (ROLE 3), before the phase-B params land
    using U = R<TH::kOffset, URows, size_t(16 * kWIN) * URows::kPitchBytes>;
    using CAT = R<XH::kOffset, CatRows>;
    using PWEX = R<XH::kOffset, Obj<K9PwEx>, sizeof(K9PwEx)>;
    using HBV = Lay::HBV;
    using WBAR = Lay::WBAR;
    using HBG = After<U, mlbased_core::SharedParamBuffer<decltype(K11HcParams::fg)>, sizeof(K11HcParams::fg)>;
    using POLY = R<(HBG::kEnd + 15) / 16 * 16, Obj<PolyDev>, sizeof(PolyDev)>;
    static constexpr size_t SMEM = PB::kEnd > TS::kEnd ? PB::kEnd : TS::kEnd;
    static_assert(sizeof(K9PwEx) <= XH::kBytes && size_t(16 * kWIN) * 64 <= XH::kBytes && WBAR::kEnd <= XH::kOffset &&
                      HBG::kEnd <= RBS::kEnd && POLY::kEnd <= RBS::kEnd && POLY::kOffset >= RBP::kOffset && SMEM <= 101376, "smem layout");
#else
    static constexpr size_t SMEM = 0;
#endif
};
// dynamic smem of every G4 launch: the largest layout of its items
constexpr size_t kG4Smem = Lay::SMEM > LayP6::SMEM ? Lay::SMEM : LayP6::SMEM;

// compile-time configuration of one body instance: plan grid K (H = 64 K), N windows per item, ROLE 0 (sequential phase A) / 3
// (warp-specialised phase A: warps < NA the S0 path, the others the PS2 path after the wait), MIB = multi-item CTA
template <int CM_, int K, int N, int ROLE, bool MIB_, int S_ = 1>
struct G4Config {
    static constexpr int CM = CM_;
    static_assert(CM == 2, "hybrid-sqrt clamp mode only");
    static constexpr int NWARP = Lay::NWARP, NTH = Lay::NTH;
    static constexpr int S = S_;
    static_assert(S == 1 || N == 2 * K, "pair items stack whole entries");
    using LayT = std::conditional_t<S == 2 && K == 6, LayP6, Lay>;   // the item's smem layout
    static constexpr int KK = K, n = N, L0 = 32 * K, L1 = 8 * K;
    static constexpr int XRs = 4 * n + 22, NPWs = 4 * n + 6, NEXs = 4 * n + 4, NWs = n + 1;   // one segment: X / P / U rows, windows
    static constexpr int XRt = S * XRs, NPWt = S * NPWs, NEXt = S * NEXs, NWt = S * NWs, NOt = S * n;   // the item (all segments)
    static_assert(XRt <= LayT::kXR && NWt <= kWINM && S <= 2, "item fits the layout (at most two segments: the ERD barriers)");
    static constexpr bool OVL = ROLE == 3;
    static constexpr int NA = 16, NB = NWARP - NA, NTA = 32 * NA, NTB = 32 * NB;   // ROLE 3 warp groups (in-chain sweep: NA = 16 best)
    // quad chain distance of the expand -> window mbarriers (multi-item k >= 12 bodies: no chain, every expand quad right after
    // cg_pw -- a G4 grid capped at the resident CTAs, k 12 / 26)
    static constexpr int QXD = MIB_ && K >= 12 ? 7 : 2;
    static constexpr bool MIB = MIB_;                 // parameter barriers armed once per CTA, waited on with parity item & 1
    static constexpr bool RCH = !MIB || ROLE == 3;     // window output kept in registers for the head (single-item CTAs; ROLE 3 multi-item too)
    static constexpr bool CBAL = NOt >= 25 && NWt <= 27;   // consume of tile 24 on the otherwise idle warp 27
    using Work = chainrt::UniformWork<K>;
    static_assert(Work(chainrt::SampleExtent<K>(), 2).row0(1) * chainrt::ChainRows::kS0 == L0, "entry row base = b0 * L0 S0-level rows");
    static DEVICE_HOST constexpr unsigned par(int item) { return MIB ? (unsigned(item) & 1u) : 0u; }   // phase parity of the parameter barriers 0..9
};

#ifdef __CUDACC__
// global I/O of one sample (window of the batch tensor): coarse S0 / PS2h rows and fine E / D rows replicate the sample's edge
// rows (Clamp), Y rows are the sample's own
using ClampRows3 = mlbased_core::OOBRd<mlbased_core::OutOfBoundsPolicyRd::Clamp, mlbased_core::OutOfBoundsPolicyRd::None, mlbased_core::OutOfBoundsPolicyRd::None>;
using ClampRows2 = mlbased_core::OOBRd<mlbased_core::OutOfBoundsPolicyRd::Clamp, mlbased_core::OutOfBoundsPolicyRd::None>;
using CoarseRows = mlbased_core::TensorView<DType::F16, 3, mlbased_core::Access::READ, ClampRows3>;   // [L1][4 fine][32]
using FineRows = mlbased_core::TensorView<DType::F16, 2, mlbased_core::Access::READ, ClampRows2>;     // [L0][c]
using YRows = mlbased_core::HTensorViewWr<2>;                                                          // [L0][2 x 8]
// phase-B parameter segment waits (barriers 0..4, 9)
template <bool MIB = false>
struct SegW {
    mlbased_core::MBarrierSet<QX_NB> bars;
    unsigned par;
    G4_DEV void wait(int k) const { bars.template wait_sleep<kSleepNs>(k, MIB ? par : 0u); }
};
#endif  // __CUDACC__
}  // namespace g4
}  // namespace mlchest

#endif  // CUPHY_ML_CHEST_MODEL_CHAIN_BLOCKS_G4_CUH
