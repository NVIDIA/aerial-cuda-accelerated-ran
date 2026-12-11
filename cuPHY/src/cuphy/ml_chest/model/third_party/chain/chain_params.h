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

#ifndef CUPHY_ML_CHEST_MODEL_CHAIN_CHAIN_PARAMS_H
#define CUPHY_ML_CHEST_MODEL_CHAIN_CHAIN_PARAMS_H

// Host parameter packing of the chain kernels: Q-op weights from the params blob into the kernels' ParamBuffers (core loaders:
// FP8 e4m3 B tiles, FP16 B tiles / per-lane fragment records), per-channel constants (folded norms, clamp / encode bounds)
// into their f32 ParamBuffers.  Included by each kernel header after its parameter structs.
#include "chain_blocks.cuh"
#include "params_io.h"
#include "staging_buffer.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

namespace mlchest {
namespace pk {

// first blob that has `name` (main, then aux)
inline const Blob& pick(const Blob& a, const Blob* b, const std::string& name, const char* who) {
    if (a.has(name)) return a;
    if (b && b->has(name)) return *b;
    throw ParameterError(std::string(who) + ": " + name + " missing in the params (and aux params)");
}
[[noreturn]] inline void fail(const char* who, const std::string& what) {
    throw ParameterError(std::string(who) + ": " + what);
}
inline float softplus(float x) { return x > 20.f ? x : std::log1p(std::exp(x)); }
// packed words of a params-blob tensor (the source of a host TensorView)
inline const uint* words(const void* p) { return static_cast<const uint*>(p); }
// e4m3 weights w(k, n) (decoded values) of a K x N Q-op -> its FP8 B ParamBuffer (true-FP8 mma.sync packing)
template <int K, int N, class W>
inline void put_q8(mlbased_core::ParamBufferB<mlbased_core::DType::F8, K, N>& dst, W w) {
    auto v = dst.get_view_wr();
    mlbased_core::copy_param_b_tiles_true_fp8_from_logical_loader<K, N>([&](int k0, int n0, const auto& t) { v.store_to({k0, n0}, t); },
                                                                         [&](int k, int n) {
                                                                             const float x = w(k, n);
                                                                             if (std::isnan(x)) fail("pack", "fp8 NaN weight code");
                                                                             return x;
                                                                         });
}
// one 16 x 16 fp16 B tile w(k, n) at coord of an fp16 B ParamBuffer's write view
template <class View, class C, class W>
inline void put_h16(const View& v, const C& coord, W w) {
    mlbased_core::MMAMatrixB<mlbased_core::DType::F16> m;
    m.clear();
    for (int k = 0; k < 16; ++k)
        for (int n = 0; n < 16; ++n) m.set_elem(k, n, w(k, n));
    v.store_to(coord, m);
}
// host element access to an f32 ParamBuffer (per-channel constants): fv(b)[i] reads / writes element i
template <class PB>
struct FVec {
    PB& b;
    struct Ref {
        uint& w;
        operator float() const { return mlbased_core::bitcast<float>(w); }
        Ref& operator=(float f) { w = mlbased_core::bitcast<uint>(f); return *this; }
    };
    Ref operator[](int i) const { return Ref{b.data()[i]}; }
};
template <class PB>
inline FVec<PB> fv(PB& b) { return FVec<PB>{b}; }
// ABI encoder of hand-off tensor T (T.abi_enc_*, T.abi_scale): smooth (abi_enc_t{lo,hi}: t^2), poly (abi_enc_k{lo,hi}: k, c), else hard
enum { kEncHard = 0, kEncPoly = 1, kEncSmooth = 2 };
template <int N>
inline int abi_encoder(const Blob& P, const std::string& t, blk::AbiEncoder<N>& e, const char* who) {
    if (!P.has(t + ".abi_enc_mul")) fail(who, "needs " + t + ".abi_enc_*");
    pk::fv(e.scale)[0] = P.f32(t + ".abi_scale")[0];
    for (int c = 0; c < N; ++c) {
        pk::fv(e.mul)[c] = P.f32(t + ".abi_enc_mul")[c]; pk::fv(e.add)[c] = P.f32(t + ".abi_enc_add")[c];
        pk::fv(e.lo)[c] = P.f32(t + ".abi_enc_lo")[c]; pk::fv(e.hi)[c] = P.f32(t + ".abi_enc_hi")[c];
    }
    if (P.has(t + ".abi_enc_thi")) {
        for (int c = 0; c < N; ++c) {
            const float tl = P.f32(t + ".abi_enc_tlo")[c], th = P.f32(t + ".abi_enc_thi")[c];
            pk::fv(e.klo)[c] = tl * tl; pk::fv(e.khi)[c] = th * th;
        }
        return kEncSmooth;
    }
    if (!P.has(t + ".abi_enc_khi")) return kEncHard;
    for (int c = 0; c < N; ++c) {
        pk::fv(e.klo)[c] = P.f32(P.has(t + ".abi_enc_klo") ? t + ".abi_enc_klo" : t + ".abi_enc_khi")[c]; pk::fv(e.khi)[c] = P.f32(t + ".abi_enc_khi")[c];
        pk::fv(e.clo)[c] = blk::poly_c(pk::fv(e.klo)[c]); pk::fv(e.chi)[c] = blk::poly_c(pk::fv(e.khi)[c]);
    }
    return kEncPoly;
}
inline float e4m3_decode(uint8_t c) { return mlbased_core::detail::fp8_e4m3_to_float(c); }
// one F8 tile (M = QB 32 x 16 / QA 16 x 32) of e4m3 codes code_of(r, c) at coord of an F8 ParamBuffer's write view
template <class M, class View, class Coord, class F>
inline void pack_q8(const View& v, const Coord& coord, F&& code_of) {
    M m; m.clear();
    for (int r = 0; r < M::ROWS; ++r) for (int c = 0; c < M::COLS; ++c) {
        const uint8_t code = code_of(r, c);
        const float x = e4m3_decode(code);
        if (std::isnan(x)) fail("pack", "NaN e4m3 weight code");
        m.set_elem(r, c, x);
        if (mlbased_core::detail::float_to_fp8_e4m3(x) != code && !(x == 0.f)) fail("pack", "e4m3 re-encode mismatch");
    }
    v.store_to(coord, m);
}
// one fp16 tile (MMAMatrixB 16 x 16 / MMAMatrixA C fragment) of w(r, c) at coord of an fp16 ParamBuffer's write view
template <class M, class View, class Coord, class F>
inline void pack_h16(const View& v, const Coord& coord, F&& w) {
    M m; m.clear();
    for (int r = 0; r < 16; ++r) for (int c = 0; c < 16; ++c) m.set_elem(r, c, w(r, c));
    v.store_to(coord, m);
}
using HB = mlbased_core::MMAMatrixB<mlbased_core::DType::F16>;
using HA = mlbased_core::MMAMatrixA<mlbased_core::DType::F16>;
// folded norm scale 1 / sqrt(sqmean + 1e-3) * w
inline float norm_scale(const float* sq, const float* w, int c) { return (1.0f / std::sqrt(sq[c] + 1e-3f)) * w[c]; }

}  // namespace pk
}  // namespace mlchest
#endif  // CUPHY_ML_CHEST_MODEL_CHAIN_CHAIN_PARAMS_H

// The per-kernel sections: each compiled once, by the kernel header that includes this file after its parameter structs.
#if defined(CUPHY_ML_CHEST_MODEL_CHAIN_KERNELS_K78_CUH) && !defined(CUPHY_ML_CHEST_MODEL_CHAIN_PARAMS_K78)
#define CUPHY_ML_CHEST_MODEL_CHAIN_PARAMS_K78
// ================================================================================================ K78
namespace mlchest {
namespace k78 {
// ------------------------------------------------------------------------------------------------ blob splitter
// one FP8 Q-op: e4m3 codes, per-output weight scale, activation scale, bias
struct QopSource {
    const uint8_t* q;
    const float* ws;
    const float* bias;
    float sa;
};
// the K78 tensors of the params blob (FP8 K8 codes absent from it: from the aux blob) as row-major sources
struct K78Sources {
    QopSource dense, pw, out;   // dec_stages.1.swin.blocks.0: dense [tap][group][in][out], pw [2C][C], out_pw [C][C] ([out][in])
    const float *norm_sq, *norm_w, *norm_b, *norm_lo, *norm_hi;   // its norm (hard pn of the dense operand)
    const float* beta;          // its GEGLU softclamp beta (nullptr: none)
    bool hard_tanh8;            // hard-tanh GEGLU clamp (not instantiated)
    const float *ps_w, *ps_b;   // dec_stages.2.up.linear [2C][C], [2C]
    const float *red_w, *red_b;   // dec_stages.1.up cg_reduce [33][32][16][2], [64]
    const float *pw7_w, *pw7_b;   // cg_geglu_pw [2C][C], [2C]
    const float *ex_w, *ex_b;     // cg_expand [3][4][16][64], [256]
    const float* beta7;           // cg_geglu_beta (nullptr: hard-tanh softclamp, not instantiated)
};
inline K78Sources k78_sources(const Blob& b, const Blob* aux) {
    const char* who = "k78";
    const std::string p = "dec_stages.1.swin.blocks.0.", up = "dec_stages.1.up";
    auto qop = [&](const std::string& q) {
        const Blob& bq = pk::pick(b, aux, q + ".weight_q", who);
        return QopSource{bq.u8(q + ".weight_q"), bq.f32(q + ".weight_scale"), bq.f32(q + ".bias"), bq.f32(q + ".act_scale")[0]};
    };
    K78Sources s{};
    s.dense = qop(p + "dense"); s.pw = qop(p + "pw"); s.out = qop(p + "out_pw");
    s.norm_sq = b.f32(p + "norm.running_sqmean"); s.norm_w = b.f32(p + "norm.weight"); s.norm_b = b.f32(p + "norm.bias");
    if (!b.has(p + "norm.hc_lo")) pk::fail(who, p + "norm.hc_lo missing");
    s.norm_lo = b.f32(p + "norm.hc_lo"); s.norm_hi = b.f32(p + "norm.hc_hi");
    s.beta = b.has(p + "beta") ? b.f32(p + "beta") : nullptr;
    s.hard_tanh8 = b.has(p + "hc_tanh_hi");
    const Blob& bps = pk::pick(b, aux, "dec_stages.2.up.linear.weight", who);
    s.ps_w = bps.f32("dec_stages.2.up.linear.weight"); s.ps_b = bps.f32("dec_stages.2.up.linear.bias");
    for (const char* q : {".cg_reduce", ".cg_geglu_pw", ".cg_expand"})
        if (!b.has(up + q + ".weight")) pk::fail(who, up + q + ".weight (fp32, FP16 Q-op) missing");
    s.red_w = b.f32(up + ".cg_reduce.weight"); s.red_b = b.f32(up + ".cg_reduce.bias");
    s.pw7_w = b.f32(up + ".cg_geglu_pw.weight"); s.pw7_b = b.f32(up + ".cg_geglu_pw.bias");
    s.ex_w = b.f32(up + ".cg_expand.weight"); s.ex_b = b.f32(up + ".cg_expand.bias");
    s.beta7 = b.has(up + ".hc_tanh_hi") ? nullptr : b.f32(up + ".cg_geglu_beta");
    return s;
}

// ------------------------------------------------------------------------------------------------ K78Params host methods
// dec_stages.1.swin.blocks.0 (FP8 Q-ops, hard pn folded into the dense operand) + the PS linear (FP16)
inline void K78Params::copy_block8_from_blob(const K78Sources& s) {
    auto lin = [](const QopSource& q, auto sc, auto bias, int n) {   // dequant scale sA sW, bias; returns sA
        for (int i = 0; i < n; ++i) { sc[i] = q.sa * q.ws[i]; bias[i] = q.bias[i]; }
        return q.sa;
    };
    pk::fv(v.inv)[1] = 1.f / lin(s.dense, pk::fv(v.bd_s), pk::fv(v.bd_b), 64);
    const mlbased_core::TensorViewRd<DType::F8, 4> Wd(pk::words(s.dense.q), {KT, G4, 16, 16});   // [tap][group][in][out]
    pk::put_q8(bd, [&](int k, int n) { return k / 16 < KT ? Wd.get_elem({k / 16, n / 16, k % 16, n % 16}) : 0.f; });   // K = (tap pair, 32)
    pk::fv(v.inv)[2] = 1.f / lin(s.pw, pk::fv(v.pw_s), pk::fv(v.pw_b), 128);
    const mlbased_core::TensorViewRd<DType::F8, 2> Wp(pk::words(s.pw.q), {2 * C, C});   // [out][in]
    pk::put_q8(pw, [&](int k, int n) { return Wp.get_elem({n, k}); });
    if (s.hard_tanh8) throw std::runtime_error("unsupported params: hard-tanh GEGLU softclamp in dec_stages.2.up (only the tanh form is supported)");
    for (int i = 0; s.beta && i < 64; ++i) {
        pk::fv(v.beta)[i] = std::fabs(s.beta[i]) + 1e-4f;
        pk::fv(v.ibeta)[i] = (float)(1.0 / ((double)std::fabs(s.beta[i]) + 1e-4));
    }
    pk::fv(v.inv)[3] = 1.f / lin(s.out, pk::fv(v.out_s), pk::fv(v.out_b), 64);
    const mlbased_core::TensorViewRd<DType::F8, 2> Wo(pk::words(s.out.q), {C, C});   // [out][in]
    pk::put_q8(out, [&](int k, int n) { return Wo.get_elem({n, k}); });
    {   // PS: dec_stages.2.up.linear in the PS2 channel order (np -> output (np % 32) * 4 + np / 32)
        const mlbased_core::TensorViewRd<DType::F32, 2> W(pk::words(s.ps_w), {2 * C, C});   // [out][in]
        auto o_of = [](int np) { return (np % 32) * 4 + np / 32; };
        for (int kc = 0; kc < 4; ++kc)
            for (int nb = 0; nb < 8; ++nb)
                pk::put_h16(ps.get_view_wr(), mlbased_core::IVec<2>{16 * kc, 16 * nb}, [&](int k, int n) { return W.get_elem({o_of(16 * nb + n), 16 * kc + k}); });
        for (int np = 0; np < 128; ++np) pk::fv(v.ps_b)[np] = s.ps_b[o_of(np)];
    }
    {   // hard pn (FP8 operand of the dense Q-op: scaled by 1/sA_bd)
        const double ib = pk::fv(v.inv)[1], ip = pk::fv(v.inv)[2];
        for (int c = 0; c < 64; ++c) {
            const float sn = pk::norm_scale(s.norm_sq, s.norm_w, c);
            pk::fv(v.sc)[c] = (float)(sn * ib);
            pk::fv(v.sh)[c] = (float)(s.norm_b[c] * ib);
            pk::fv(v.lo)[c] = (float)(s.norm_lo[c] * ib);
            pk::fv(v.hi)[c] = (float)(s.norm_hi[c] * ib);
            pk::fv(v.bd_s)[c] = (float)(pk::fv(v.bd_s)[c] * ip);
            pk::fv(v.bd_b)[c] = (float)(pk::fv(v.bd_b)[c] * ip);
        }
        pk::fv(v.lim)[0] = (float)(64.0 * ip);
    }
}
// skip_norm1 of the concat channels: smooth (sqrt: lo / hi / t^2), the only form (hard / poly hc_* clamps throw)
inline void K78Params::copy_skip_norm1_from_blob(const Blob& P) {
    const char* who = "k78";
    const std::string pn = "dec_stages.1.up.skip_norm";
    K7Const& k = k7;
    if (P.has(pn + ".fold_lo")) pk::fail(who, "folded skip_norm1 not supported");
    if (P.has(pn + ".hc_lo"))
        throw std::runtime_error("unsupported params: " + pn + " carries a hard / poly clamp (hc_*); only the smooth (sqrt) clamp is supported");
    const float* sq = P.f32(pn + ".running_sqmean");
    const float* w = P.f32(pn + ".weight");
    const float* bb = P.f32(pn + ".bias");
    // smooth (sqrt): lo / hi / t from sm_* (else clamp_* / softplus); t2 = fp32(t^2)
    mode |= M_PN7S;
    auto smv = [&](const char* n, auto fallback) { return P.has(pn + n) ? P.f32(pn + n)[0] : fallback(); };
    const float lo = smv(".sm_lo", [&] { return P.f32(pn + ".clamp_a")[0]; });
    const float hi = smv(".sm_hi", [&] { return P.f32(pn + ".clamp_b")[0]; });
    const float tlo = smv(".sm_tlo", [&] { return float(pk::softplus(P.f32(pn + ".clamp_ta")[0]) + 1e-4f); });
    const float thi = smv(".sm_thi", [&] { return float(pk::softplus(P.f32(pn + ".clamp_tb")[0]) + 1e-4f); });
    for (int c = 0; c < 128; ++c) {
        pk::fv(k.pn_sc)[c] = pk::norm_scale(sq, w, c); pk::fv(k.pn_bi)[c] = bb[c]; pk::fv(k.pn_lo)[c] = lo; pk::fv(k.pn_hi)[c] = hi;
        pk::fv(k.pn_klo)[c] = tlo * tlo; pk::fv(k.pn_khi)[c] = thi * thi;
    }
}
// dec_stages.1.up (K7 FP16 Q-ops): m16n8k16 B fragments as 16 x 16 records, biases, GEGLU softclamp beta
inline void K78Params::copy_up_from_blob(const K78Sources& s) {
    K7Const& k = k7;
    // cg_reduce [33][32][16][2]: per group g the 9 K16 x N8 fragments f = (u, t) (tap 3 e + u, column 8 t + n = (e, out)), as pairs
    const mlbased_core::TensorViewRd<DType::F32, 4> Wr(pk::words(s.red_w), {33, 32, 16, 2});   // [tap][group][cch][out]
    auto rw = [&](int g, int f, int kk2, int n) -> float {
        if (f >= 9) return 0.f;
        const int u = f / 3, col = 8 * (f % 3) + n, e = col >> 1, tap = 3 * e + u;
        return e > 10 ? 0.f : Wr.get_elem({tap, g, kk2, col & 1});
    };
    for (int g = 0; g < 32; ++g)
        for (int j = 0; j < 5; ++j) pk::put_h16(red.get_view_wr(), mlbased_core::IVec<3>{g, 16 * j, 0}, [&](int kk2, int n) { return rw(g, 2 * j + n / 8, kk2, n % 8); });
    for (int o = 0; o < 64; ++o) pk::fv(k.red_b)[o] = s.red_b[o];
    // cg_geglu_pw [128][64]: record (pj, kc) = n8 tiles pj (value) | 8 + pj (gate) of K chunk kc
    const mlbased_core::TensorViewRd<DType::F32, 2> Wp(pk::words(s.pw7_w), {2 * C, C});   // [out][in]
    for (int pj = 0; pj < 8; ++pj)
        for (int kc = 0; kc < 4; ++kc)
            pk::put_h16(pw7.get_view_wr(), mlbased_core::IVec<3>{pj, 16 * kc, 0}, [&](int kk2, int n) { return Wp.get_elem({8 * (pj + 8 * (n / 8)) + n % 8, 16 * kc + kk2}); });
    for (int o = 0; o < 128; ++o) pk::fv(k.pw_b)[o] = s.pw7_b[o];
    if (!s.beta7) throw std::runtime_error("unsupported params: hard-tanh GEGLU softclamp in dec_stages.1.up (only the tanh form is supported)");
    for (int i = 0; i < 64; ++i) pk::fv(k.beta)[i] = std::fabs(s.beta7[i]) + 1e-4f;
    // cg_expand [3][4][16][64]: record (g, ehh, u, tp) = n8 tiles T = 4 ehh + 2 tp, + 1 (s2d output channel (8 (T & 1) + n) * 4 + T / 2)
    const mlbased_core::TensorViewRd<DType::F32, 4> We(pk::words(s.ex_w), {3, 4, 16, 64});   // [tap][group][cch][s2d out]
    for (int g = 0; g < 4; ++g)
        for (int eh = 0; eh < 2; ++eh)
            for (int u = 0; u < 3; ++u)
                for (int tp = 0; tp < 2; ++tp)
                    pk::put_h16(ex.get_view_wr(), mlbased_core::IVec<5>{g, eh, u, 16 * tp, 0}, [&](int kk2, int n) {
                        const int T = 4 * eh + 2 * tp + n / 8, ns = (8 * (T & 1) + n % 8) * 4 + (T >> 1);
                        return We.get_elem({u, g, kk2, ns});
                    });
    const mlbased_core::TensorViewWr<DType::F32, 3> exv(k.ex_pair.data(), {4, 32, 4});
    for (int g = 0; g < 4; ++g)
        for (int p = 0; p < 32; ++p) {
            const int T = p >> 2, qq = p & 3, n0 = (8 * (T & 1) + 2 * qq) * 4 + (T >> 1), n1 = n0 + 4;
            exv.set_elem({g, p, 2}, s.ex_b[64 * g + n0]); exv.set_elem({g, p, 3}, s.ex_b[64 * g + n1]);
        }
}
// PS2 encode (contract form): the smooth (sqrt) clamp in the code domain (poly / hard encodes throw)
inline void K78Params::copy_ps2_encoder_from_blob(const Blob& P) {
    if (pk::abi_encoder(P, "PS2", v.p2, "k78") != pk::kEncSmooth)
        throw std::runtime_error("unsupported params: the PS2 encode (PS2.abi_enc_*) must be the smooth (sqrt) clamp; poly / hard encodes are "
                                 "not supported");
    mode |= M_P2S;
}
// aux: optional second params blob for Q-ops absent from `b` (FP8 K8 codes), e.g. fixtures_mx_ptq/params
/** @brief Pack K7/K8 at init from schema-validated blobs; aux is optional.
 * @param[in] b Main parameter blob. @param[in] aux Optional auxiliary parameter blob.
 * @param[out] P Packed host parameters.
 * @return Instantiated clamp mode bits. @throws std::runtime_error On invalid/unsupported parameters.
 */
inline unsigned pack(const Blob& b, const Blob* aux, K78Params& P) {
    std::memset(&P, 0, sizeof(P));
    const K78Sources s = k78_sources(b, aux);
    P.copy_block8_from_blob(s);
    P.copy_skip_norm1_from_blob(b);
    P.copy_up_from_blob(s);
    P.copy_ps2_encoder_from_blob(b);
    return P.mode;
}
}  // namespace k78
}  // namespace mlchest
#endif  // K78

#if defined(CUPHY_ML_CHEST_MODEL_CHAIN_KERNELS_G4_CUH) && !defined(CUPHY_ML_CHEST_MODEL_CHAIN_PARAMS_G4)
#define CUPHY_ML_CHEST_MODEL_CHAIN_PARAMS_G4
// ================================================================================================ G4
namespace mlchest {
namespace g4 {
namespace hostpack {

// ------------------------------------------------------------------------------------------- fp16 / e4m3 fragment packing
inline uint h2bits(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    uint u; std::memcpy(&u, &h, 4); return u;
}
using pk::pack_q8; using pk::pack_h16; using pk::HB; using pk::HA;
// Logical K of core F8 fragments == hardware k (k = 4t+byte in reg0/1, 16+4t+byte in reg2/3).
// Residual stream (quant_rows): lane t holds channels 8t..8t+7 -> logical k <-> channel:
inline int kin_rows(int k) { return 8 * ((k % 16) / 4) + 4 * (k / 16) + (k % 4); }
// F8 byte b of lane t comes from F16 column {2t,2t+1,2t+8,2t+9}[b] of the (k/16)-th F16 tile:
inline int kin_h2q(int k) { const int t = (k % 16) / 4, b = k % 4; return 16 * (k / 16) + 2 * t + (b & 1) + 8 * (b >> 1); }
template <class FS, class FB>
inline void pack_epi(EpiH& e, FS&& s, FB&& b) {
    for (int t = 0; t < 4; ++t)
        e.v[t] = make_uint4(h2bits(s(2 * t), s(2 * t + 1)), h2bits(s(2 * t + 8), s(2 * t + 9)), h2bits(b(2 * t), b(2 * t + 1)), h2bits(b(2 * t + 8), b(2 * t + 9)));
}
// fp16 epilogue scale range: smallest power of two P >= 1 with min_o s[o]*P a normal fp16 (>= 2^-14); the accumulator
// (|acc| < 8192 by contract) times max s*P must stay < 65504.
inline float pick_pow2(const float* s, int n, float extra_max = 1.f, const char* what = "") {
    float mn = 1e30f, mx = 0.f;
    for (int i = 0; i < n; ++i) { mn = std::min(mn, std::fabs(s[i])); mx = std::max(mx, std::fabs(s[i])); }
    float P = 1.f;
    while (mn * P < 6.103515625e-05f) P *= 2.f;
    if (mx * P * extra_max * 8192.f >= 65504.f) pk::fail(what, "fp16 epilogue scale range not representable");
    return P;
}
// C fragment of a bias row
inline void packC(uint2* out, const float* b) {
    for (int t = 0; t < 4; ++t) out[t] = make_uint2(h2bits(b[2 * t], b[2 * t + 1]), h2bits(b[8 + 2 * t], b[9 + 2 * t]));
}

// ------------------------------------------------------------------------------------------- K10 attention (FP8 Q-ops)
struct QopSrc {        // one Q-op from the FP8 params blob
    const uint8_t* wq; const float* ws; const float* bias; float sa; int out, in;
};
inline QopSrc qop_src(const Blob& P, const std::string& pfx) {
    QopSrc q;
    const Tensor& t = P.at(pfx + ".weight_q");
    q.wq = t.u.data(); q.out = t.shape[0]; q.in = t.shape[1];
    q.ws = P.f32(pfx + ".weight_scale");
    q.bias = P.has(pfx + ".bias") ? P.f32(pfx + ".bias") : nullptr;
    q.sa = P.f32(pfx + ".act_scale")[0];
    int e; const float m = std::frexp(q.sa, &e);
    if (m != 0.5f) pk::fail("g4", pfx + ".act_scale is not a power of two");
    return q;
}
// PN1 / PN2 affines (1/sA folded; ff_norm without a Q-op scale: the FFN is FP16), to_qkv / to_out fragments and epilogues, attention
// bias.  Power-of-two fp16 range shifts: Pk (Q.K^T = (q qs / Pk).(k Pk)), Pv (O carries Pv, removed in the to_out pre-scale), Po.
inline void pack_attn(const Blob& P, const std::string& pfx, const QopSrc& qkv, const QopSrc& out, PBD& p) {
    AttnSegA0& a = p.a0;
    AttnSegA0b& a0b = p.a0b;
    AttnSegA1& a1 = p.a1;
    using swin16::kC;
    using swin16::perm_ch;
    const std::string blk = pfx + ".block", wa = blk + ".window_attention";
    const float *sq1 = P.f32(blk + ".window_norm.running_sqmean"), *w1 = P.f32(blk + ".window_norm.weight"), *b1 = P.f32(blk + ".window_norm.bias");
    const float *sq2 = P.f32(blk + ".ff_norm.running_sqmean"), *w2 = P.f32(blk + ".ff_norm.weight"), *b2 = P.f32(blk + ".ff_norm.bias");
    float n1s[kC], n1b[kC], n2s[kC], n2b[kC];
    for (int c = 0; c < kC; ++c) {
        n1s[c] = 1.f / std::sqrt(sq1[c] + 1e-3f) * w1[c] / qkv.sa; n1b[c] = b1[c] / qkv.sa;
        n2s[c] = 1.f / std::sqrt(sq2[c] + 1e-3f) * w2[c]; n2b[c] = b2[c];
    }
    const float* qs = P.f32(wa + ".query_scale");
    float sq[96];
    for (int o = 0; o < 96; ++o) sq[o] = qkv.sa * qkv.ws[o];
    const float Pk = pick_pow2(sq + 32, 32, 1.f, "to_qkv K"), Pv = pick_pow2(sq + 64, 32, 1.f, "to_qkv V");
    for (int o = 0; o < 32; ++o) sq[o] *= qs[o / 16] / Pk;
    for (int o = 32; o < 64; ++o) sq[o] *= Pk;
    for (int o = 64; o < 96; ++o) sq[o] *= Pv;
    if (pick_pow2(sq, 32, 1.f, "to_qkv Q") != 1.f) pk::fail("g4", "to_qkv Q scale underflows fp16 after Pk");
    for (int j = 0; j < 4; ++j) {
        pack_q8<QB>(a.wqk.get_view_wr(), mlbased_core::IVec<3>{j, 0, 0}, [&](int k, int n) { return qkv.wq[size_t(j * 16 + n) * kC + kin_rows(k)]; });
        pack_epi(a.sqkv[j], [&](int n) { return sq[j * 16 + n]; }, [](int) { return 0.f; });
    }
    for (int h = 0; h < 2; ++h) {   // V^T: A[d][k] = Wv[h*16+d][kin_rows(k)]  (B = XN^T is a register permutation of the PN1 fragment)
        pack_q8<QA>(a.wv.get_view_wr(), mlbased_core::IVec<3>{h, 0, 0}, [&](int d, int k) { return qkv.wq[size_t(64 + h * 16 + d) * kC + kin_rows(k)]; });
        for (int g = 0; g < 8; ++g) {
            const float s0 = sq[64 + h * 16 + g], s1 = sq[64 + h * 16 + g + 8];
            a.svt[h][g] = make_uint2(h2bits(s0, s0), h2bits(s1, s1));
        }
    }
    a0b.out_inv_sa = 1.f / (out.sa * Pv);
    const Tensor& ri = P.at(wa + ".relative_indices");
    const float* pe = P.f32(wa + ".pos_embedding");
    for (int h = 0; h < 2; ++h) {
        float mx = 0.f;
        for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) {
            if (ri.i[(i * 16 + j) * 2 + 1] != 0) pk::fail("g4", "unexpected relative_indices[...,1] != 0");
            const int pidx = checked_relative_index(ri.i[(i * 16 + j) * 2], 0, 31, "g4");
            mx = std::max(mx, pe[h * 31 + pidx]);
        }
        pack_h16<HA>(a0b.abias.get_view_wr(), mlbased_core::IVec<3>{h, 0, 0}, [&](int i, int j) { return pe[h * 31 + ri.i[(i * 16 + j) * 2]] - mx; });
    }
    for (int nn = 0; nn < 2; ++nn)
        pack_q8<QB>(a1.wout.get_view_wr(), mlbased_core::IVec<3>{nn, 0, 0}, [&](int k, int n) { return out.wq[size_t(perm_ch(nn, n)) * 32 + kin_h2q(k)]; });
    {
        float so[32]; for (int o = 0; o < 32; ++o) so[o] = out.sa * out.ws[o];
        const float Po = pick_pow2(so, 32, 1.f, "to_out");
        a1.out_invp = h2bits(1.f / Po, 1.f / Po);
        for (int nn = 0; nn < 2; ++nn)
            pack_epi(a1.eout[nn], [&](int n) { return so[perm_ch(nn, n)] * Po; }, [&](int n) { return out.bias[perm_ch(nn, n)] * Po; });
    }
    for (int t = 0; t < 4; ++t) {   // slot q = 2*nn + hi  <->  channels 8t + 4nn + 2hi + {0,1}
        uint sv[4], bv[4];
        for (int q = 0; q < 4; ++q) { const int c = 8 * t + 2 * q; sv[q] = h2bits(n2s[c], n2s[c + 1]); bv[q] = h2bits(n2b[c], n2b[c + 1]); }
        a1.pn2h[t][0] = make_uint4(sv[0], sv[1], sv[2], sv[3]);
        a1.pn2h[t][1] = make_uint4(bv[0], bv[1], bv[2], bv[3]);
        for (int q = 0; q < 4; ++q) { const int c = 8 * t + 2 * q; sv[q] = h2bits(n1s[c], n1s[c + 1]); bv[q] = h2bits(n1b[c], n1b[c + 1]); }
        a.pn1h[t][0] = make_uint4(sv[0], sv[1], sv[2], sv[3]);
        a.pn1h[t][1] = make_uint4(bv[0], bv[1], bv[2], bv[3]);
    }
}
// ------------------------------------------------------------------------------------------- K10 FFN (FP16, GeGLU scales S = Pv = Pg = 1)
inline void pack_ffn(const float* Wv, const float* Wg, const float* bv, const float* bg, const float* W2, const float* b2, PBD& p) {
    FfnSegF0& f = p.f0;
    FfnSegF1& f1 = p.f1;
    for (int j = 0; j < 4; ++j)
        for (int kc = 0; kc < 2; ++kc) {
            pack_h16<HB>(f.wv.get_view_wr(), mlbased_core::IVec<3>{j, 16 * kc, 0}, [&](int k, int nn) { return Wv[size_t(16 * j + nn) * 32 + swin16::perm_ch(kc, k)]; });
            pack_h16<HB>(f.wg.get_view_wr(), mlbased_core::IVec<3>{j, 16 * kc, 0}, [&](int k, int nn) { return Wg[size_t(16 * j + nn) * 32 + swin16::perm_ch(kc, k)]; });
        }
    for (int j = 0; j < 4; ++j)
        for (int t = 0; t < 4; ++t) {
            f.cbv[j][t] = make_uint2(h2bits(bv[16 * j + 2 * t], bv[16 * j + 2 * t + 1]), h2bits(bv[16 * j + 2 * t + 8], bv[16 * j + 2 * t + 9]));
            f.cbg[j][t] = make_uint2(h2bits(bg[16 * j + 2 * t], bg[16 * j + 2 * t + 1]), h2bits(bg[16 * j + 2 * t + 8], bg[16 * j + 2 * t + 9]));
        }
    for (int nn = 0; nn < 2; ++nn) {
        for (int j = 0; j < 4; ++j)
            pack_h16<HB>(f1.w2.get_view_wr(), mlbased_core::IVec<3>{nn, 16 * j, 0}, [&](int k, int c) { return W2[size_t(swin16::perm_ch(nn, c)) * 64 + 16 * j + k]; });
        for (int t = 0; t < 4; ++t)
            f1.cb2[nn][t] = make_uint2(h2bits(b2[swin16::perm_ch(nn, 2 * t)], b2[swin16::perm_ch(nn, 2 * t + 1)]),
                                      h2bits(b2[swin16::perm_ch(nn, 2 * t + 8)], b2[swin16::perm_ch(nn, 2 * t + 9)]));
    }
    const float S = 1.f, Pv = 1.f, Pg = 1.f, R = 1.f;
    const float k0 = 0.5f * R / Pg, k1 = 61.f / 148.f * R / (Pg * Pg), k2 = -3.f / 37.f * R / (Pg * Pg * Pg);
    f.k.limv = h2bits(64.f * Pv, 64.f * Pv); f.k.limh = h2bits(64.f * S, 64.f * S);
    f.k.limg64 = h2bits(64.f * Pg, 64.f * Pg); f.k.limg2 = h2bits(2.f * Pg, 2.f * Pg);
    f.k.gk0 = h2bits(k0, k0); f.k.gk1 = h2bits(k1, k1); f.k.gk2 = h2bits(k2, k2);
    f.k.negS64 = h2bits(-64.f * S, -64.f * S);
}
// ------------------------------------------------------------------------------------------- K9 (FP16 Q-ops) phase A
// s0s / s0b / sm: the S0 skip_norm affine and its sqrt clamp {lo, hi, tlo2, thi2} per S0 channel
// Wr [15][16][16][2], Wp [32][32], We [3][1][32][128] (+ biases)
inline void pack_k9(const float* Wr, const float* rbias, const float* Wp, const float* pbias, const float* We, const float* ebias, PhaseA16& A,
                    const float* s0s, const float* s0b, const float4* sm) {
    K9Const& c = A.c;
    for (int o = 0; o < 32; ++o) { pk::fv(c.rb)[o] = rbias[o]; pk::fv(c.pwb)[o] = pbias[o]; }
    for (int o = 0; o < 128; ++o) pk::fv(c.exb)[o] = ebias[o];
    for (int i = 0; i < 32; ++i) {
        pk::fv(c.s)[i] = s0s[i]; pk::fv(c.b)[i] = s0b[i];
        pk::fv(c.lo)[i] = sm[i].x; pk::fv(c.hi)[i] = sm[i].y; pk::fv(c.klo)[i] = sm[i].z; pk::fv(c.khi)[i] = sm[i].w;
        pk::fv(c.clo)[i] = 0.5f * sm[i].x; pk::fv(c.chi)[i] = 0.5f * sm[i].y;
    }
    // cg_reduce B[k][n] of group g, sub-step u: K slot k -> (fine f, channel c) of the group: S0 groups (ldmatrix, position 4f + c):
    // f = k >> 2, c = k & 3; PS2 groups (register-built rows, lane t = fine row t): c = (k & 1) + 2 (k >> 3), f = (k >> 1) & 3.
    // cch = 4c + f.  N col n = (e, out).
    auto red = [&](int g, int u, int k, int nn) -> float {
        const int f = g >= 8 ? (k >> 2) : ((k >> 1) & 3), cch_c = g >= 8 ? (k & 3) : ((k & 1) + 2 * (k >> 3));
        const int tap = 4 * (nn >> 1) + u, cch = 4 * cch_c + f;
        if (tap > 14) return 0.f;
        return Wr[((size_t(tap) * 16 + g) * 16 + cch) * 2 + (nn & 1)];
    };
    // two m16n8k16 B fragments per native 16x16 B tile (fragment f = columns 8f .. 8f+7): the pairs a warp consumes together
    for (int gp = 0; gp < 4; ++gp)     // PS2 groups: [gp][u], f = group 2gp + f
        for (int u = 0; u < 4; ++u)
            pack_h16<HB>(A.red_p.get_view_wr(), mlbased_core::IVec<4>{gp, u, 0, 0}, [&](int k, int n) { return red(2 * gp + n / 8, u, k, n % 8); });
    for (int g8 = 0; g8 < 8; ++g8)     // S0 groups: [g8][u pair], f = u & 1
        for (int up2 = 0; up2 < 2; ++up2)
            pack_h16<HB>(A.red_s.get_view_wr(), mlbased_core::IVec<4>{g8, up2, 0, 0}, [&](int k, int n) { return red(8 + g8, 2 * up2 + n / 8, k, n % 8); });
    for (int nt = 0; nt < 4; ++nt)     // cg_pw: [nt], f = kc
        pack_h16<HB>(A.pwex.pw.get_view_wr(), mlbased_core::IVec<3>{nt, 0, 0}, [&](int k, int n) { return Wp[size_t(8 * nt + n % 8) * 32 + 16 * (n / 8) + k]; });
    for (int t = 0; t < 3; ++t)        // cg_expand: [tap][kc][T pair], f = T & 1
        for (int kc = 0; kc < 2; ++kc)
            for (int tp = 0; tp < 8; ++tp)
                pack_h16<HB>(A.pwex.ex.get_view_wr(), mlbased_core::IVec<5>{t, kc, tp, 0, 0}, [&](int k, int n) {
                    const int T = 2 * tp + n / 8, nout = (8 * (T & 3) + n % 8) * 4 + (T >> 2);
                    return We[(size_t(t) * 32 + 16 * kc + k) * 128 + nout];
                });
}
// ------------------------------------------------------------------------------------------- K11 head
inline void pack_head(const Blob& P, K11HcParams& o) {
    std::memset(&o, 0, sizeof(o));
    const std::string pn = "embed_skip_feat.direct_norm._pw.";
    const float* sc = P.f32("embed_skip_feat.direct_scale");
    const float* w = P.f32(pn + "weight"); const float* sq = P.f32(pn + "running_sqmean"); const float* b = P.f32(pn + "bias");
    const float* lo = P.f32(pn + "hc_lo"); const float* hi = P.f32(pn + "hc_hi");
    float ps[32], sps[32], pbv[32];
    for (int c = 0; c < 32; ++c) {
        ps[c] = float(1.0 / std::sqrt(double(sq[c]) + 1e-3)) * w[c];
        sps[c] = sc[c] * ps[c];
        pbv[c] = b[c];
        // the polynomial GELU is fitted on |x| <= 4.25: the hard clamp keeps x in [lo, hi]
        if (!(lo[c] <= hi[c]) || std::fabs(lo[c]) > 4.25f || std::fabs(hi[c]) > 4.25f)
            throw std::runtime_error("k11_hc: hc_lo/hc_hi outside the GELU polynomial domain |x| <= 4.25");
    }
    for (int i = 0; i < 16; ++i) {
        auto put = [&](uint4 (&q)[4], float x0, float x1) {   // half2 i of the 16 (4 per uint4)
            const uint v = h2bits(x0, x1);
            uint4& w = q[i >> 2];
            ((i & 3) == 0 ? w.x : (i & 3) == 1 ? w.y : (i & 3) == 2 ? w.z : w.w) = v;
        };
        put(o.pre.ps2, ps[2 * i], ps[2 * i + 1]); put(o.pre.sps2, sps[2 * i], sps[2 * i + 1]); put(o.pre.pb2, pbv[2 * i], pbv[2 * i + 1]);
        put(o.pre.lo2, lo[2 * i], lo[2 * i + 1]); put(o.pre.hi2, hi[2 * i], hi[2 * i + 1]);
    }
    const float* hw = P.f32("split_ffr.head_2x.weight");  // [o16][i32]
    { float m[512]; for (int i = 0; i < 32; ++i) for (int q = 0; q < 16; ++q) m[i * 16 + q] = hw[q * 32 + i];
      for (int kc = 0; kc < 2; ++kc) pack_h16<HB>(o.pre.head.get_view_wr(), mlbased_core::IVec<2>{16 * kc, 0}, [&](int k, int n) { return m[(16 * kc + k) * 16 + n]; }); }
    packC(o.post.Cb[0], P.f32("split_ffr.head_2x.bias"));
    for (int which = 0; which < 2; ++which) {
        const float* fw = P.f32(which == 0 ? "split_ffr.fuse_v.weight" : "split_ffr.fuse_g.weight");  // [o16][i32][k5]
        for (int t = 0; t < 5; ++t) {
            float m[512];
            for (int i = 0; i < 32; ++i) for (int q = 0; q < 16; ++q) m[i * 16 + q] = fw[(q * 32 + i) * 5 + t];
            for (int kc = 0; kc < 2; ++kc)
                pack_h16<HB>((which == 0 ? o.fv : o.fg).get_view_wr(), mlbased_core::IVec<3>{t, 16 * kc, 0}, [&](int k, int n) { return m[(16 * kc + k) * 16 + n]; });
        }
        packC(o.post.Cb[1 + which], P.f32(which == 0 ? "split_ffr.fuse_v.bias" : "split_ffr.fuse_g.bias"));
    }
    // up 1x1: output column n <- channel col(n) = 2*(n%8) + n/8 (depth-to-space x2), so the MMA fragment is the Y row layout
    const float* uw = P.f32("split_ffr.up.linear.weight");  // [o16][i16]
    const float* ub = P.f32("split_ffr.up.linear.bias");
    float m[256], bb[16];
    for (int n = 0; n < 16; ++n) {
        const int col = 2 * (n % 8) + n / 8;
        for (int i = 0; i < 16; ++i) m[i * 16 + n] = uw[col * 16 + i];
        bb[n] = ub[col];
    }
    pack_h16<HB>(o.post.up.get_view_wr(), mlbased_core::IVec<2>{0, 0}, [&](int k, int n) { return m[k * 16 + n]; });
    packC(o.post.Cb[3], bb);
}
// clamp mode of a site from <fixtures>/hc_numerics.json ({"sites": {"<site>": {..., "mode": "hard"}}}); "" if absent
inline std::string site_mode(const std::string& json_path, const std::string& site) {
    std::ifstream f(json_path);
    if (!f) return "";
    std::stringstream ss; ss << f.rdbuf();
    const std::string j = ss.str();
    const size_t a = j.find("\"" + site + "\": {");
    if (a == std::string::npos) return "";
    const size_t m = j.find("\"mode\": \"", a);
    if (m == std::string::npos) return "";
    const size_t b = m + 9, e = j.find('"', b);
    return j.substr(b, e - b);
}
}  // namespace hostpack

// ------------------------------------------------------------------------------------------- blob splitter
// the G4 tensors of the params blob: module prefixes, the K10 attention Q-ops, the K10 feed-forward and K9 up weights as row-major
// sources (norm / clamp / head constants are read by name in the host methods)
struct G4Sources {
    const Blob& P;
    std::string up, pfx, blk, ff, pn;   // dec_stages.2.up, dec_stages.2.swin(.block(.feed_forward)), up.skip_norm
    hostpack::QopSrc to_qkv, to_out;    // window_attention Q-ops
    const float *wv, *wg, *bv, *bg, *w2, *b2;                 // feed_forward value / gate [64][32], fc2 [32][64]
    const float *red_w, *red_b, *pw_w, *pw_b, *ex_w, *ex_b;   // up cg_reduce / cg_pw / cg_expand
};
inline G4Sources g4_sources(const Blob& P) {
    const std::string up = "dec_stages.2.up", pfx = "dec_stages.2.swin", blk = pfx + ".block", ff = blk + ".feed_forward", wa = blk + ".window_attention";
    return G4Sources{P, up, pfx, blk, ff, up + ".skip_norm", hostpack::qop_src(P, wa + ".to_qkv"), hostpack::qop_src(P, wa + ".to_out"),
                     P.f32(ff + ".value_proj.weight"), P.f32(ff + ".gate_proj.weight"), P.f32(ff + ".value_proj.bias"), P.f32(ff + ".gate_proj.bias"),
                     P.f32(ff + ".fc2.weight"), P.f32(ff + ".fc2.bias"),
                     P.f32(up + ".cg_reduce.weight"), P.f32(up + ".cg_reduce.bias"), P.f32(up + ".cg_pw.weight"), P.f32(up + ".cg_pw.bias"),
                     P.f32(up + ".cg_expand.weight"), P.f32(up + ".cg_expand.bias")};
}

// ------------------------------------------------------------------------------------------- G4Params host methods
inline void G4Params::copy_attention_from_blob(const G4Sources& s) { hostpack::pack_attn(s.P, s.pfx, s.to_qkv, s.to_out, b); }
inline void G4Params::copy_feed_forward_from_blob(const G4Sources& s) { hostpack::pack_ffn(s.wv, s.wg, s.bv, s.bg, s.w2, s.b2, b); }
// hybrid-sqrt constants (exported fp32 sm_*; t2 = fp32 t*t) of the guards #attn / #ffn, the gmc and the S0 skip_norm2
inline void G4Params::copy_clamps_from_blob(const G4Sources& s) {
    const Blob& P = s.P;
    const std::string& blk = s.blk; const std::string& ff = s.ff; const std::string& pn = s.pn;
    auto val = [&](const std::string& nm, int c) { const Tensor& t = P.at(nm); return t.numel() > 1 ? t.f[c] : t.f[0]; };
    const float S = 1.f;   // GeGLU domain scale
    bx.invS = hostpack::h2bits(1.f / S, 1.f / S);
    bx.S = hostpack::h2bits(S, S);
    for (int gi = 0; gi < 2; ++gi) {   // guards: gq[gi][0][pair][t] = {lo0, lo1, hi0, hi1}, [1] = {tlo2.., thi2..}, [2] = 0.5 {lo.., hi..}
        const std::string pp = blk + (gi ? ".sm_ffn_" : ".sm_attn_");
        for (int t = 0; t < 4; ++t)
            for (int q2 = 0; q2 < 4; ++q2) {
                const int c0 = 8 * t + 2 * q2, c1 = c0 + 1;
                const float tl0 = val(pp + "tlo", c0), tl1 = val(pp + "tlo", c1), th0 = val(pp + "thi", c0), th1 = val(pp + "thi", c1);
                poly.gq[gi][0][q2][t] = make_float4(val(pp + "lo", c0), val(pp + "lo", c1), val(pp + "hi", c0), val(pp + "hi", c1));
                poly.gq[gi][1][q2][t] = make_float4(tl0 * tl0, tl1 * tl1, th0 * th0, th1 * th1);
                poly.gq[gi][2][q2][t] = make_float4(0.5f * val(pp + "lo", c0), 0.5f * val(pp + "lo", c1), 0.5f * val(pp + "hi", c0), 0.5f * val(pp + "hi", c1));
            }
    }
    for (int j = 0; j < 4; ++j)   // gmc (S-scaled domain): gmc = S hi, gmc2 = (S t)^2, gmcr = 0.5 S hi
        for (int t = 0; t < 4; ++t) {
            const int cs[4] = {16 * j + 2 * t, 16 * j + 2 * t + 1, 16 * j + 2 * t + 8, 16 * j + 2 * t + 9};
            float hv[4], tv[4];
            for (int i = 0; i < 4; ++i) { hv[i] = S * val(ff + ".sm_hi", cs[i]); const float ts = S * val(ff + ".sm_thi", cs[i]); tv[i] = ts * ts; }
            poly.gmc[j][t] = make_float4(hv[0], hv[1], hv[2], hv[3]);
            poly.gmc2[j][t] = make_float4(tv[0], tv[1], tv[2], tv[3]);
            poly.gmcr[j][t] = make_float4(0.5f * hv[0], 0.5f * hv[1], 0.5f * hv[2], 0.5f * hv[3]);
        }
    for (int c = 0; c < 32; ++c) {   // S0 channels (concat 32 + c): a = (1/sqrt(sq + 1e-3)) w, b; v = x*a + b (mul, add)
        const int cc = 32 + c;
        const float a = (1.0f / std::sqrt(val(pn + ".running_sqmean", cc) + 1e-3f)) * val(pn + ".weight", cc);
        const float tl = val(pn + ".sm_tlo", cc), th = val(pn + ".sm_thi", cc);
        s0p[c] = make_float4(val(pn + ".sm_lo", cc), val(pn + ".sm_hi", cc), tl * tl, th * th);
        s0c[c] = make_float2(0.5f * val(pn + ".sm_lo", cc), 0.5f * val(pn + ".sm_hi", cc));
        s0sb[c] = make_float2(a, val(pn + ".bias", cc));
    }
}
// K9 (after copy_clamps_from_blob: the S0 skip_norm2 affine / clamp are its records s0sb / s0p)
inline void G4Params::copy_up_from_blob(const G4Sources& s) {
    float s0s[32], s0b[32];
    for (int c = 0; c < 32; ++c) { s0s[c] = s0sb[c].x; s0b[c] = s0sb[c].y; }
    hostpack::pack_k9(s.red_w, s.red_b, s.pw_w, s.pw_b, s.ex_w, s.ex_b, a, s0s, s0b, s0p);
}
inline void G4Params::copy_head_from_blob(const G4Sources& s) { hostpack::pack_head(s.P, h); }
}  // namespace g4

// ------------------------------------------------------------------------------------------- public API
using G4Host = g4::Params;
struct G4Bufs {
    const __half* ps2h;   // [B][H/2][32] fp16 PS2h = rn16(z * PS2.abi_scale) (consumer-ready skip_norm2 output, channels 0..31)
    const __half* s0;     // [B][H/2][32] fp16 S0 (raw; skip_norm2 of channels 32..63 applied in K9)
    const __half* E;      // [B][H/2][32]
    const __half* D;      // [B][H/2][16]
    __half* Y;            // [B][H][8]
    const uint8_t* ps2q = nullptr;   // (unused: K9-FP8 variant input)
    mlc::LaunchCtx lx{};            // plan context (key mask, entry flags, G4 work-list buffer / grid) + host cache of the launch
};
// host pack.  Clamp recipe of the 4 G4 sites (K9 skip_norm2, K10 guards #attn / #ffn, gmc; K11 hard) from `numerics_json`
// (fixtures' hc_numerics.json) when given, else from the tensors (hc_khi -> poly, sm_hi -> sqrt).  Only the hybrid-sqrt recipe is
// instantiated: returns M_SQRT with the params packed, or M_POLY (nothing packed: the launch rejects it).
/** Pack G4 once at init; P must match the trusted tensor schema.
 * @param[in] P Source parameter blob.
 * @param[out] h Packed host parameters.
 * @param[in] numerics_json Optional clamp-recipe file; empty selects tensor metadata.
 * @return M_SQRT when packed, M_POLY when the unsupported poly recipe is selected.
 * @throws std::runtime_error On invalid or mixed clamp recipes/parameters.
 */
inline unsigned g4_pack(const Blob& P, G4Host& h, const std::string& numerics_json = "") {
    using namespace g4;
    using namespace g4::hostpack;
    const std::string up = "dec_stages.2.up", pfx = "dec_stages.2.swin", blk = pfx + ".block", ff = blk + ".feed_forward", pn = up + ".skip_norm";
    bool sqm = false;
    {
        const std::string sites[4] = {pn, blk + "#attn", blk + "#ffn", ff};
        int npoly = 0, nsq = 0;
        for (const auto& st : sites) {
            std::string m = numerics_json.empty() ? "" : site_mode(numerics_json, st);
            if (m.empty()) m = P.has(pn + ".hc_khi") ? "poly" : (P.has(pn + ".sm_hi") ? "smooth" : "?");
            if (m == "poly") ++npoly;
            else if (m == "smooth" || m == "sqrt") ++nsq;
            else throw std::runtime_error("g4: clamp mode '" + m + "' at " + st + " (poly or smooth / sqrt only)");
        }
        if (npoly && nsq) throw std::runtime_error("g4: mixed poly / sqrt G4 sites not instantiated");
        sqm = nsq > 0;
    }
    std::memset(&h, 0, sizeof(h));
    if (!sqm) { h.modes = M_POLY; return h.modes; }
    const G4Sources src = g4_sources(P);
    h.copy_attention_from_blob(src);
    h.copy_feed_forward_from_blob(src);
    h.copy_clamps_from_blob(src);
    h.copy_up_from_blob(src);
    h.copy_head_from_blob(src);
    h.modes = M_SQRT;
    return h.modes;
}
// the device parameter block of a chain instance: host staging -> device (upstream StagingBuffer, owned here)
struct G4Dev { mlbased_core::StagingBuffer<G4Host> buf{0}; const G4Host* p = nullptr; unsigned mode = 0; };
/** Allocate, pack and upload G4 on the caller's init stream.
 * @param[in] P Schema-validated parameters.
 * @param[out] d Owns the staging/device storage; retain it unchanged until stream completion.
 * @param[in] numerics_json Clamp-recipe file, or empty for tensor metadata.
 * @param[in] stream Non-default initialization stream; copy completion is caller-owned.
 * @return CUDA allocation/enqueue status.
 * @throws std::exception On allocation or parameter packing failure; caller must catch at init.
 */
inline cudaError_t g4_upload(const Blob& P, G4Dev& d, const std::string& numerics_json, cudaStream_t stream) {
    d.buf = mlbased_core::StagingBuffer<G4Host>(1);   // (host values zero-initialised)
    d.mode = g4_pack(P, *d.buf.data_host(), numerics_json);
    const cudaError_t e = d.buf.copy_host_to_device(stream);
    d.p = d.buf.data_device();
    return e;
}

}  // namespace mlchest
#endif  // G4

#if defined(CUPHY_ML_CHEST_MODEL_CHAIN_KERNELS_G12_CUH) && !defined(CUPHY_ML_CHEST_MODEL_CHAIN_PARAMS_G12)
#define CUPHY_ML_CHEST_MODEL_CHAIN_PARAMS_G12
// ================================================================================================ G12 (G1 + K2)
namespace mlchest {
namespace g1phase_host {
inline uint pkh(float a, float b) { const __half2 h = __floats2half2_rn(a, b); uint u; std::memcpy(&u, &h, 4); return u; }
inline int slotE(int t, int q) { return 16 * (q >> 1) + 8 * (q & 1) + 2 * t; }
using pk::pack_h16; using pk::HB; using pk::HA;
using I2 = mlbased_core::IVec<2>; using I3 = mlbased_core::IVec<3>;
inline void packCb(uint4 (&o)[4], const float* b, int n0) {
    for (int t = 0; t < 4; ++t) {
        const uint c = pkh(b[n0 + 2 * t], b[n0 + 2 * t + 1]), c8 = pkh(b[n0 + 8 + 2 * t], b[n0 + 9 + 2 * t]);
        o[t] = make_uint4(c, c, c8, c8);
    }
}
inline void packC2(uint2 (&o)[4], const float* b, int n0) {   // embed C bias {lo, hi}
    for (int t = 0; t < 4; ++t) o[t] = make_uint2(pkh(b[n0 + 2 * t], b[n0 + 2 * t + 1]), pkh(b[n0 + 8 + 2 * t], b[n0 + 9 + 2 * t]));
}
// embed (the embed stage K0, hc pack): PN affine s = f32(1/sqrt(double(sq)+1e-3)) * w per s2d channel pair, hard clamp hc_lo / hc_hi (fp16),
// dconv / dpw / BlockDense / body_pw B fragments + C biases
inline void pack_embed(const Blob& P, G1Dev& d) {
    const std::string p = "embed.proj.";
    auto F = [&](const std::string& n) { return P.f32(p + n); };
    const float *w = F("v4_dn.weight"), *sq = F("v4_dn.running_sqmean"), *b = F("v4_dn.bias");
    float pn_s[16];
    for (int c = 0; c < 16; ++c) pn_s[c] = float(1.0 / std::sqrt(double(sq[c]) + 1e-3)) * w[c];
    const float *lo = F("v4_dn.hc_lo"), *hi = F("v4_dn.hc_hi");
    auto put = [](uint4 (&q)[2], int i, uint v) { uint4& w = q[i >> 2]; ((i & 3) == 0 ? w.x : (i & 3) == 1 ? w.y : (i & 3) == 2 ? w.z : w.w) = v; };
    g1phase::G1Pre& pre = d.e3.pre;
    for (int i = 0; i < 8; ++i) {   // half2 i of the 8 per array (4 per uint4)
        put(pre.ps2, i, pkh(pn_s[2 * i], pn_s[2 * i + 1]));
        put(pre.pb2, i, pkh(b[2 * i], b[2 * i + 1]));
        put(pre.lo2, i, pkh(lo[2 * i], lo[2 * i + 1]));
        put(pre.hi2, i, pkh(hi[2 * i], hi[2 * i + 1]));
    }
    const float* cw = F("v4_dconv1.weight");   // [o][i][t]
    for (int t = 0; t < 3; ++t) pack_h16<HB>(d.e2.bconv.get_view_wr(), I3{t, 0, 0}, [&](int k, int n) { return cw[(n * 16 + k) * 3 + t]; });
    packC2(d.e2.Cb[0], F("v4_dconv1.bias"), 0);
    const float* pw = F("v4_dpw.weight");   // [o][i]
    pack_h16<HB>(d.e2.bpw.get_view_wr(), I2{0, 0}, [&](int k, int n) { return pw[n * 16 + k]; });
    packC2(d.e2.Cb[1], F("v4_dpw.bias"), 0);
    const float* bw = F("v4_body_bd.weight");   // [t][g=1][i][o]
    for (int t = 0; t < 3; ++t)
        for (int nb = 0; nb < 2; ++nb) pack_h16<HB>(d.e3.bbd.get_view_wr(), I3{t, 0, 16 * nb}, [&](int k, int n) { return bw[t * 16 * 32 + k * 32 + nb * 16 + n]; });
    for (int nb = 0; nb < 2; ++nb) packC2(d.e2.Cb[2 + nb], F("v4_body_bd.bias"), nb * 16);
    const float* p2 = F("v4_body_pw.weight");   // [o][i]
    for (int kc = 0; kc < 2; ++kc)
        for (int nb = 0; nb < 2; ++nb) pack_h16<HB>(d.e3.bpw2.get_view_wr(), I2{16 * kc, 16 * nb}, [&](int k, int n) { return p2[(nb * 16 + n) * 32 + kc * 16 + k]; });
    for (int nb = 0; nb < 2; ++nb) packC2(d.e2.Cb[4 + nb], F("v4_body_pw.bias"), nb * 16);
}
inline void pack_pn(uint4 (&o)[4][2], const Blob& P, const std::string& pfx) {   // s = f32(1/sqrt(double(sq)+1e-3)) * w (fp32), b
    const float *sq = P.f32(pfx + ".running_sqmean"), *w = P.f32(pfx + ".weight"), *bb = P.f32(pfx + ".bias");
    float s[32];
    for (int c = 0; c < 32; ++c) s[c] = float(1.0 / std::sqrt(double(sq[c]) + 1e-3)) * w[c];
    for (int t = 0; t < 4; ++t) {
        uint sv[4], bv[4];
        for (int q = 0; q < 4; ++q) { const int c = slotE(t, q); sv[q] = pkh(s[c], s[c + 1]); bv[q] = pkh(bb[c], bb[c + 1]); }
        o[t][0] = make_uint4(sv[0], sv[1], sv[2], sv[3]);
        o[t][1] = make_uint4(bv[0], bv[1], bv[2], bv[3]);
    }
}
// smooth (sqrt) guard constants: <pfx>{lo,hi,tlo,thi} scalars or [32]; t2 = f32(t * t)
inline void pack_guard_sqrt(uint4 (&gc)[4][3][4], const Blob& P, const std::string& pfx) {
    auto val = [&](const std::string& n, int c) { const Tensor& t = P.at(pfx + n); return t.f.size() == 1 ? t.f[0] : t.f.at(c); };
    auto fb = [](float x) { uint u; std::memcpy(&u, &x, 4); return u; };
    for (int t = 0; t < 4; ++t)
        for (int q = 0; q < 4; ++q) {
            const int c = slotE(t, q);
            float hi[2], lo[2], th[2], tl[2];
            for (int e = 0; e < 2; ++e) {
                hi[e] = val("hi", c + e); lo[e] = val("lo", c + e);
                const float a = val("thi", c + e), b = val("tlo", c + e);
                th[e] = a * a; tl[e] = b * b;
            }
            gc[q][0][t] = make_uint4(fb(hi[0]), fb(hi[1]), fb(th[0]), fb(th[1]));
            gc[q][1][t] = make_uint4(fb(lo[0]), fb(lo[1]), fb(tl[0]), fb(tl[1]));
            gc[q][2][t] = make_uint4(0u, 0u, 0u, 0u);
        }
}
}  // namespace g1phase_host

// G1 host pack: embed (K0, hc), K1 from the fp32 '<op>.weight/.bias' of the FP16 Q-ops, smooth (sqrt) guards from the params
namespace g1phase {
// ------------------------------------------------------------------------------------------- G1 blob splitter
// the G1 module prefixes of the params blob (the embed / enc0 tensors are read by name in the host methods)
struct G1Sources {
    const Blob& P;
    std::string blk, wa, ff;   // enc_stages.0.swin.block (.window_attention, .feed_forward)
};
inline G1Sources g1_sources(const Blob& P) {
    const std::string blk = "enc_stages.0.swin.block";
    return G1Sources{P, blk, blk + ".window_attention", blk + ".feed_forward"};
}
inline void G1Dev::copy_embed_from_blob(const G1Sources& s) { g1phase_host::pack_embed(s.P, *this); }
inline void G1Dev::copy_enc0_from_blob(const G1Sources& s) {
    using namespace g1phase_host;
    const Blob& P = s.P;
    const std::string& blk = s.blk; const std::string& wa = s.wa; const std::string& ff = s.ff;
    G1Dev& d = *this;
    pack_pn(d.k1.a0.pn1, P, blk + ".window_norm");
    pack_pn(d.k1.a1.pn2, P, blk + ".ff_norm");
    const float* Wqkv = P.f32(wa + ".to_qkv.weight");   // [96][32]
    if (P.has(wa + ".to_qkv.bias")) pk::fail("g1_pack", "to_qkv.bias (folded window_norm) not supported");
    const float* qs = P.f32(wa + ".query_scale");
    for (int j = 0; j < 4; ++j)
        for (int kc = 0; kc < 2; ++kc)
            pack_h16<HB>(d.k1.a0.wqk.get_view_wr(), I3{j, 16 * kc, 0}, [&](int k, int n) {
                const int o = 16 * j + n;
                const float w = Wqkv[size_t(o) * 32 + 16 * kc + k];
                return o < 32 ? w * qs[o / 16] : w;   // fp32 product, then RN fp16
            });
    for (int hd = 0; hd < 2; ++hd)
        for (int kc = 0; kc < 2; ++kc) pack_h16<HA>(d.k1.a0.wv.get_view_wr(), I3{hd, 0, 16 * kc}, [&](int r, int c) { return Wqkv[size_t(64 + 16 * hd + r) * 32 + 16 * kc + c]; });
    {
        const Tensor& ri = P.at(wa + ".relative_indices");
        const float* pe = P.f32(wa + ".pos_embedding");
        for (int hd = 0; hd < 2; ++hd) {
            float mx = 0.f;
            for (int i = 0; i < 256; ++i) {
                if (ri.i[i * 2 + 1] != 0) pk::fail("g1_pack", "unexpected relative_indices[...,1] != 0");
                const int pidx = checked_relative_index(ri.i[i * 2], 0, 31, "g1_pack");
                mx = std::max(mx, pe[hd * 31 + pidx]);
            }
            pack_h16<HA>(d.k1.a0.abias.get_view_wr(), I3{hd, 0, 0}, [&](int i, int j) { return pe[hd * 31 + ri.i[(i * 16 + j) * 2]] - mx; });
        }
    }
    const float *Wo = P.f32(wa + ".to_out.weight"), *bo = P.f32(wa + ".to_out.bias");   // [32][32]
    for (int nn = 0; nn < 2; ++nn) {
        for (int hd = 0; hd < 2; ++hd) pack_h16<HB>(d.k1.a1.wout.get_view_wr(), I3{nn, 16 * hd, 0}, [&](int k, int n) { return Wo[size_t(16 * nn + n) * 32 + 16 * hd + k]; });
        packCb(d.k1.a1.bout[nn], bo, 16 * nn);
    }
    const float *W1 = P.f32(ff + ".net.0.weight"), *b1 = P.f32(ff + ".net.0.bias");   // [64][32]
    for (int j = 0; j < 4; ++j) {
        for (int kc = 0; kc < 2; ++kc) pack_h16<HB>(d.k1.f0.w1.get_view_wr(), I3{j, 16 * kc, 0}, [&](int k, int n) { return W1[size_t(16 * j + n) * 32 + 16 * kc + k]; });
        packCb(d.k1.f0.b1[j], b1, 16 * j);
    }
    d.k1.f0.gelu = make_uint4(pkh(2.f, 2.f), pkh(0.5f, 0.5f), pkh(61.f / 148.f, 61.f / 148.f), pkh(-3.f / 37.f, -3.f / 37.f));
    const float *W2 = P.f32(ff + ".net.2.weight"), *b2 = P.f32(ff + ".net.2.bias");   // [32][64]
    for (int nn = 0; nn < 2; ++nn) {
        for (int j = 0; j < 4; ++j) pack_h16<HB>(d.k1.f1.w2.get_view_wr(), I3{nn, 16 * j, 0}, [&](int k, int n) { return W2[size_t(16 * nn + n) * 64 + 16 * j + k]; });
        packCb(d.k1.f1.b2[nn], b2, 16 * nn);
    }
}
inline void G1Dev::copy_enc0_guards_from_blob(const G1Sources& s) {
    using namespace g1phase_host;
    const Blob& P = s.P;
    const std::string& blk = s.blk;
    G1Dev& d = *this;
    // hybrid-sqrt recipe (HYBRID_SQRT.md): both guards smooth -- the only family of the chain (the shipped model's)
    if (!P.has(blk + ".sm_attn_lo") || !P.has(blk + ".sm_ffn_lo"))
        throw std::runtime_error("unsupported params: the enc0 guards (" + blk + ".sm_attn_* / .sm_ffn_*) must be smooth (hybrid sqrt); "
                                 "poly / hard guards are not supported");
    pack_guard_sqrt(d.k1.a1.ga, P, blk + ".sm_attn_");
    pack_guard_sqrt(d.k1.f1.gf, P, blk + ".sm_ffn_");
    d.e3.meta = make_uint4(2u, 0u, 0u, 0u);
}
}  // namespace g1phase
/** @brief Pack G1 at init from schema-validated parameters.
 * @param[in] P Source parameter blob. @param[out] h Packed host parameters.
 * @throws std::runtime_error On invalid/unsupported parameters.
 */
inline void g1_pack(const Blob& P, G1Host& h) {
    std::memset(&h.dev, 0, sizeof(h.dev));
    const g1phase::G1Sources s = g1phase::g1_sources(P);
    h.dev.copy_embed_from_blob(s);
    h.dev.copy_enc0_from_blob(s);
    h.dev.copy_enc0_guards_from_blob(s);
}
namespace k2phase {
inline float dec_e4m3(uint8_t c) {
    if ((c & 0x7F) == 0x7F) pk::fail("pack", "fp8 NaN weight code");
    return mlbased_core::detail::fp8_e4m3_to_float(c);
}
inline float act_scale(const Blob& b, const std::string& q) { return b.f32(q + ".act_scale")[0]; }

// ------------------------------------------------------------------------------------------- K2 blob splitter
// the K2 module prefixes of the params blob: blk = "enc_stages.1.swin.blocks.0" (p = blk + "."), pm = "enc_stages.0.pool"
struct K2Sources {
    const Blob& b;
    std::string p, pm;
};
inline K2Sources k2_sources(const Blob& b, const std::string& blk, const char* pm) { return K2Sources{b, blk + ".", pm}; }
inline void Params::copy_patch_merging_from_blob(const K2Sources& s) {
    const Blob& b = s.b;
    const std::string& p = s.p;
    Params& P = *this;
    using QB = mlbased_core::MMAMatrixB<mlbased_core::DType::F8>;
    using I2 = mlbased_core::IVec<2>;
    (void)p;
    auto lin = [&](const std::string& q, auto& sc, auto& bias, int O) {
        const float sA = act_scale(b, q);
        const float* sw = b.f32(q + ".weight_scale");
        const float* bb = b.f32(q + ".bias");
        for (int i = 0; i < O; ++i) { pk::fv(sc)[i] = sA * sw[i]; pk::fv(bias)[i] = bb[i]; }
        return sA;
    };
    {
        const std::string q = s.pm + ".linear";
        pk::fv(P.v.inv)[0] = 1.f / lin(q, P.v.pm_s, P.v.pm_b, 64);
        // fp16 S0 in: A code = e4m3(hmul2(S0, fp16(1/sA))) (exact scaling when sA is a power of two inside the fp16 range)
        const __half ih = __float2half_rn(pk::fv(P.v.inv)[0]);
        pk::fv(P.v.inv_ps)[0] = __half2float(ih);
        { int e; if (std::frexp(pk::fv(P.v.inv)[0], &e) != 0.5f || pk::fv(P.v.inv_ps)[0] != pk::fv(P.v.inv)[0])
            std::fprintf(stderr, "k2phase: WARNING %s.act_scale is not a power of two in the fp16 range: S0 quantised with fp16(1/sA) = %g\n", q.c_str(), double(float(pk::fv(P.v.inv_ps)[0]))); }
        const uint8_t* W = b.u8(q + ".weight_q");  // [64][128], in channel c*4+i  <->  staged column i*32+c
        for (int kc = 0; kc < 4; ++kc)
            for (int nt = 0; nt < 4; ++nt)
                pk::pack_q8<QB>(P.pm.get_view_wr(), I2{32 * kc, 16 * nt}, [&](int k, int n) {
                    const int kk = kc * 32 + k, i = kk / 32, c = kk % 32;
                    return W[(size_t)(nt * 16 + n) * 128 + c * 4 + i];
                });
    }
}
inline void Params::copy_norm_from_blob(const K2Sources& s) {
    const Blob& b = s.b;
    const std::string& p = s.p;
    Params& P = *this;
    (void)p;
    {
        const float* sq = b.f32(p + "norm.running_sqmean");
        const float* w = b.f32(p + "norm.weight");
        const float* bb = b.f32(p + "norm.bias");
        for (int i = 0; i < 64; ++i) {
            pk::fv(P.v.sc)[i] = (float)(1.0 / std::sqrt((double)sq[i] + 1e-3) * (double)w[i]);
            pk::fv(P.v.sh)[i] = bb[i];
        }
        if (!b.has(p + "norm.hc_lo") || !b.has(p + "norm.hc_hi")) {
            pk::fail("k2phase", p + "norm.hc_lo/hc_hi missing (need HC params)");
        }
        const float* lo = b.f32(p + "norm.hc_lo");
        const float* hi = b.f32(p + "norm.hc_hi");
        for (int i = 0; i < 64; ++i) { pk::fv(P.v.lo)[i] = lo[i]; pk::fv(P.v.hi)[i] = hi[i]; }
    }
}
inline void Params::copy_dense_from_blob(const K2Sources& s) {
    const Blob& b = s.b;
    const std::string& p = s.p;
    Params& P = *this;
    using QB = mlbased_core::MMAMatrixB<mlbased_core::DType::F8>;
    using I2 = mlbased_core::IVec<2>;
    (void)p;
    auto lin = [&](const std::string& q, auto& sc, auto& bias, int O) {
        const float sA = act_scale(b, q);
        const float* sw = b.f32(q + ".weight_scale");
        const float* bb = b.f32(q + ".bias");
        for (int i = 0; i < O; ++i) { pk::fv(sc)[i] = sA * sw[i]; pk::fv(bias)[i] = bb[i]; }
        return sA;
    };
    {
        const std::string q = p + "dense";
        pk::fv(P.v.inv)[1] = 1.f / lin(q, P.v.bd_s, P.v.bd_b, 64);
        const uint8_t* W = b.u8(q + ".weight_q");  // [25][4][16][16] : [t][g][c][n]
        for (int pp = 0; pp < Cfg::KP; ++pp)
            for (int g = 0; g < 4; ++g)
                pk::pack_q8<QB>(P.bd.get_view_wr(), I2{32 * pp, 16 * g}, [&](int k, int n) -> uint8_t {
                    const int t = 2 * pp + k / 16, c = k % 16;
                    return t < Cfg::KT ? W[((size_t)(t * 4 + g) * 16 + c) * 16 + n] : 0;
                });
    }
}
inline void Params::copy_pw_from_blob(const K2Sources& s) {
    const Blob& b = s.b;
    const std::string& p = s.p;
    Params& P = *this;
    using QB = mlbased_core::MMAMatrixB<mlbased_core::DType::F8>;
    using I2 = mlbased_core::IVec<2>;
    (void)p;
    auto lin = [&](const std::string& q, auto& sc, auto& bias, int O) {
        const float sA = act_scale(b, q);
        const float* sw = b.f32(q + ".weight_scale");
        const float* bb = b.f32(q + ".bias");
        for (int i = 0; i < O; ++i) { pk::fv(sc)[i] = sA * sw[i]; pk::fv(bias)[i] = bb[i]; }
        return sA;
    };
    {
        const std::string q = p + "pw";
        pk::fv(P.v.inv)[2] = 1.f / lin(q, P.v.pw_s, P.v.pw_b, 128);
        const uint8_t* W = b.u8(q + ".weight_q");  // [128][64]
        for (int kc = 0; kc < 2; ++kc)
            for (int nt = 0; nt < 8; ++nt)
                pk::pack_q8<QB>(P.pw.get_view_wr(), I2{32 * kc, 16 * nt}, [&](int k, int n) { return W[(size_t)(nt * 16 + n) * 64 + kc * 32 + k]; });
        const std::string th = p + "hc_tanh_";
        if (b.has(th + "lo") && b.has(th + "hi")) {   // all-hard: y = max(min(alpha*x + beta, hi), lo) (ref12_ah)
            const float *lo = b.f32(th + "lo"), *hi = b.f32(th + "hi");
            const float* al = b.has(th + "alpha") ? b.f32(th + "alpha") : nullptr;
            const float* bo = b.has(th + "beta") ? b.f32(th + "beta") : nullptr;
            for (int i = 0; i < 64; ++i) {
                pk::fv(P.v.beta)[i] = hi[i]; pk::fv(P.v.ibeta)[i] = lo[i];
                pk::fv(P.v.th_a)[i] = al ? al[i] : 1.f; pk::fv(P.v.th_b)[i] = bo ? bo[i] : 0.f;
            }
            pk::fv(P.v.lim)[1] = 1.f;
        } else {
            const float* be = b.f32(p + "beta");
            for (int i = 0; i < 64; ++i) {
                pk::fv(P.v.beta)[i] = std::fabs(be[i]) + 1e-4f;
                pk::fv(P.v.ibeta)[i] = (float)(1.0 / ((double)std::fabs(be[i]) + 1e-4));
            }
        }
    }
}
inline void Params::copy_out_pw_from_blob(const K2Sources& s) {
    const Blob& b = s.b;
    const std::string& p = s.p;
    Params& P = *this;
    using QB = mlbased_core::MMAMatrixB<mlbased_core::DType::F8>;
    using I2 = mlbased_core::IVec<2>;
    (void)p;
    auto lin = [&](const std::string& q, auto& sc, auto& bias, int O) {
        const float sA = act_scale(b, q);
        const float* sw = b.f32(q + ".weight_scale");
        const float* bb = b.f32(q + ".bias");
        for (int i = 0; i < O; ++i) { pk::fv(sc)[i] = sA * sw[i]; pk::fv(bias)[i] = bb[i]; }
        return sA;
    };
    {
        const std::string q = p + "out_pw";
        pk::fv(P.v.inv)[3] = 1.f / lin(q, P.v.out_s, P.v.out_b, 64);
        const uint8_t* W = b.u8(q + ".weight_q");  // [64][64]
        for (int kc = 0; kc < 2; ++kc)
            for (int nt = 0; nt < 4; ++nt)
                pk::pack_q8<QB>(P.out.get_view_wr(), I2{32 * kc, 16 * nt}, [&](int k, int n) { return W[(size_t)(nt * 16 + n) * 64 + kc * 32 + k]; });
    }
}
inline void Params::fold_scales() {
    Params& P = *this;
    {   // exact power-of-two / affine folds (as v4)
        const double ib = pk::fv(P.v.inv)[1], ip = pk::fv(P.v.inv)[2];
        for (int c = 0; c < 64; ++c) {
            const double sc = pk::fv(P.v.sc)[c], sh = pk::fv(P.v.sh)[c];
            pk::fv(P.v.sc)[c] = (float)((double)(float)pk::fv(P.v.pm_s)[c] * sc * ib);
            pk::fv(P.v.sh)[c] = (float)(((double)(float)pk::fv(P.v.pm_b)[c] * sc + sh) * ib);
            pk::fv(P.v.bd_s)[c] = (float)(pk::fv(P.v.bd_s)[c] * ip);
            pk::fv(P.v.bd_b)[c] = (float)(pk::fv(P.v.bd_b)[c] * ip);
        }
        for (int c = 0; c < 64; ++c) { pk::fv(P.v.lo)[c] = (float)(pk::fv(P.v.lo)[c] * ib); pk::fv(P.v.hi)[c] = (float)(pk::fv(P.v.hi)[c] * ib); }
        pk::fv(P.v.lim)[0] = (float)(64.0 * ip);
    }
}
// (identical to cg8v4::pack<Cfg<0>> with K02V4_ABI8 = 1)
inline void pack(const Blob& b, const std::string& blk, const char* pm, Params& P) {
    std::memset(&P, 0, sizeof(P));
    const K2Sources s = k2_sources(b, blk, pm);
    P.copy_patch_merging_from_blob(s);
    P.copy_norm_from_blob(s);
    P.copy_dense_from_blob(s);
    P.copy_pw_from_blob(s);
    P.copy_out_pw_from_blob(s);
    P.fold_scales();
}
}  // namespace k2phase

/** @brief Pack K2 at init from schema-validated parameters.
 * @param[in] params Source parameter blob. @param[out] host Packed host parameters.
 * @throws std::runtime_error On invalid/unsupported parameters.
 */
inline void k2_pack(const Blob& params, K2Params& host) { k2phase::pack(params, "enc_stages.1.swin.blocks.0", "enc_stages.0.pool", host); }

/** @brief Pack G1/K2 at init from schema-validated parameters.
 * @param[in] params Source parameter blob. @param[out] h Packed host parameters.
 * @throws std::runtime_error On invalid/unsupported parameters.
 */
inline void g12_pack(const Blob& params, G12Host& h) {
    g1_pack(params, h.g1);
    k2_pack(params, h.k2);
}
// ------------------------------------------------------------------------------------------- G12 launch geometry policy

// ================================================================================================ K2 unit geometry (the G12 units)
namespace k2phase {
// Policy (CONTRACT_VARH s3: whole samples per CTA at small H, sample split at large H; one wave if possible).
//   spu_req / ppu_req > 0 override (tests); max_ctas 0 = one CTA per unit (no persistent loop).
// Automatic policy (measured, NOTES_k2_v6): fewer rows per CTA = shorter latency chain (one M tile per quad at <= 64 rows), so
// split every sample into as many pieces as one wave of CTAs allows (ppu = floor(sms / B), pieces of >= 8 rows); samples that do not
// fit one CTA (L1 > 104) are split anyway.  Only when B > sms are whole samples packed (spu > 1) / the grid made persistent.
inline Geo make_geo(int B, int H, int spu_req = 0, int ppu_req = 0, int max_ctas = 0, int sms = 82) {
    Geo G{};
    G.B = B; G.L1 = H / 8;
    int ppu = ppu_req;
    if (ppu <= 0 && spu_req <= 0) ppu = std::max(cdiv(G.L1, Cfg::CRMAX), std::min(sms / std::max(B, 1), G.L1 / 8));
    if (ppu > 1 || G.L1 > Cfg::CRMAX) {
        G.spu = 1;
        G.ppu = std::max(ppu, cdiv(G.L1, Cfg::CRMAX));
        G.per = cdiv(G.L1, G.ppu);
        G.per = (G.per + 7) / 8 * 8;
        G.ppu = cdiv(G.L1, G.per);   // (no empty piece)
        if (G.ppu == 1) G.per = G.L1;
        G.nunits = B * G.ppu;
    } else {
        G.ppu = 1; G.per = G.L1;
        const int cap = std::max(1, std::min(Cfg::CRMAX / G.L1, Cfg::PMTMAX * 16 / (G.L1 + 2 * Cfg::HK)));
        G.spu = spu_req > 0 ? std::min(spu_req, cap) : std::min(cap, std::max(1, cdiv(B, sms)));
        G.nunits = cdiv(B, G.spu);
    }
    G.grid = max_ctas > 0 ? std::min(G.nunits, max_ctas) : G.nunits;
    return G;
}
// kernel instantiation: 1 packed, 2 every unit a full 104-row piece (L1 = 2 * 104), 0 otherwise
inline int kind_of(const Geo& G) { return G.ppu == 1 ? 1 : (G.per == Cfg::CRMAX && G.L1 % Cfg::CRMAX == 0 ? 2 : 0); }
inline bool geo_ok(const Geo& G) {
    if (G.B < 1 || G.L1 < 8 || G.L1 > 8 * kVarHMaxK || G.L1 % 8) return false;
    for (int u = 0; u < G.nunits; ++u) {
        const Unit U = unit_of(G, u);
        if (U.n < 1 || U.n > Cfg::CRMAX || U.nw > Cfg::PMTMAX * 16 || U.g0 + U.n > G.B * G.L1) return false;
    }
    return G.grid >= 1;
}
}  // namespace k2phase

inline int k2_sm_count(const mlc::HostCache* hc = nullptr) {
    return mlc::sm_count(hc);   // (uncached: no process-wide state)
}
// policy: two pieces per sample (cluster of 2, <= 104 S1 rows each) when the samples fit one wave of piece CTAs or must be split
// (L1 > 104); otherwise whole samples (spu per unit, packed when B > #SMs)
inline g12::G12Geo g12_geo(int B, int H, const G12Opt& o = G12Opt{}, const mlc::HostCache* hc = nullptr) {
    g12::G12Geo g{};
    const int sms = k2_sm_count(hc);
    const int L1 = H / 8;
    int ppu = o.ppu;
    if (ppu <= 0) ppu = (L1 > k2phase::Cfg::CRMAX || (L1 >= 16 && 2 * B <= sms)) ? 2 : 1;
    if (L1 > k2phase::Cfg::CRMAX) ppu = 2;
    if (L1 < 16) ppu = 1;
    if (ppu >= 2) {
        g.kg = k2phase::make_geo(B, H, 0, 2, 0, sms);
    } else {
        const int cap = std::max(1, std::min(k2phase::Cfg::CRMAX / L1, k2phase::Cfg::PMTMAX * 16 / (L1 + 2 * k2phase::Cfg::HK)));
        const int spu = o.spu > 0 ? std::min(o.spu, cap) : std::min(cap, std::max(1, (B + sms - 1) / sms));
        g.kg = k2phase::make_geo(B, H, spu, 0, 0, sms);
    }
    g.H = H; g.k = H / 64; g.L0 = 32 * g.k; g.nws = 2 * g.k;
    g.mag = unsigned(((1ull << 32) + g.nws - 1) / g.nws);
    g.cl = g.kg.ppu >= 2 ? 2 : 1;
    return g;
}
inline bool g12_geo_ok(const g12::G12Geo& g) {
    if (!k2phase::geo_ok(g.kg) || g.kg.grid != g.kg.nunits) return false;
    if (g.kg.ppu > 2) return false;
    for (int u = 0; u < g.kg.nunits; ++u) {
        const k2phase::Unit U = k2phase::unit_of(g.kg, u);
        if (U.n % 8 || (U.g0 - U.sst) % 8) return false;
        const int Wc = g.kg.ppu >= 2 ? U.n / 4 : U.ns * g.nws;
        if (Wc + U.ns > 27 || Wc > 26) return false;
    }
    return true;
}
// selected instance: KIND (k2phase kind_of), KK (compile-time k of the 2-pieces geometry; 0 = none)
inline void g12_kind(const g12::G12Geo& g, int& kind, int& kk) {
    kind = k2phase::kind_of(g.kg);
    kk = 0;
    const int L1 = g.kg.L1;
    if (kind == 0 && g.kg.spu == 1 && g.kg.ppu == 2 && g.kg.per == (L1 / 2 + 7) / 8 * 8 && L1 / 8 >= 2 && L1 / 8 <= 25) kk = L1 / 8;
}
// PDL trigger point per (B, H) (G12Geo::trig) = the per-instance policy of the kernel: 2 at H = 1664, 1 at H <= 320, else 0
inline int g12_trig(int B, int H) {
    (void)B;
    return H >= 1664 ? 2 : H <= 320 ? 1 : 0;
}
// (no process-wide cache: computed per launch, a few integer loops)
inline g12::G12Geo g12_geo_cached(int B, int H, const G12Opt& o, const mlc::HostCache* hc = nullptr) {
    g12::G12Geo g = g12_geo(B, H, o, hc);
    g.trig = g12_trig(B, H);
    return g;
}
}  // namespace mlchest
#endif  // G12

#if defined(CUPHY_ML_CHEST_MODEL_CHAIN_KERNELS_G2_CUH) && !defined(CUPHY_ML_CHEST_MODEL_CHAIN_PARAMS_G2)
#define CUPHY_ML_CHEST_MODEL_CHAIN_PARAMS_G2
// ================================================================================================ G2
namespace mlchest {
// ================================================================================================ layer packers
namespace g2enc2 {
// K3: weight tiles in stream order (PM, QKV [head][q,k,v], OUT, FFN1, FFN2), smem vector block (q scale folded into qk)
struct Enc2Pack {
    QTile w[NTILES];
    float qkv[3 * INNER];        // sA*sW[o] (q columns * query_scale[head])
    Vec v;
};
inline void pack(const Blob& P, Enc2Pack& h) {
    using f8c::pack_qtile;
    std::memset(&h, 0, sizeof(h));
    const std::string blk = "enc_stages.2.swin.block.";
    const f8c::Qop pm = f8c::load_qop(P, "enc_stages.1.pool.linear");                      // [128][256] (K = c*4+i)
    const f8c::Qop qkv = f8c::load_qop(P, blk + "window_attention.to_qkv", false);         // [288][128]
    const f8c::Qop wo = f8c::load_qop(P, blk + "window_attention.to_out");                 // [128][96]
    const f8c::Qop f1 = f8c::load_qop(P, blk + "feed_forward.net.0");                      // [256][128]
    const f8c::Qop f2 = f8c::load_qop(P, blk + "feed_forward.net.2");                      // [128][256]
    const float* qs = P.f32(blk + "window_attention.query_scale");
    int t = 0;
    // PM: logical K index k' = i*64 + c (A row = 4 consecutive S1 rows, contiguous)  <- weight column c*4+i
    for (int ks = 0; ks < 8; ++ks)
        for (int pn = 0; pn < 8; ++pn)
            pack_qtile(h.w[t++], [&](int k, int n) { const int kk = ks * 32 + k, i = kk / 64, c = kk % 64; return pm.w(16 * pn + n, c * 4 + i); });
    for (int ks = 0; ks < 4; ++ks)
        for (int hd = 0; hd < HEADS; ++hd)
            for (int j = 0; j < 3; ++j)
                pack_qtile(h.w[t++], [&](int k, int n) { return qkv.w(j * INNER + hd * D + n, ks * 32 + k); });
    for (int ks = 0; ks < 3; ++ks)
        for (int pn = 0; pn < 8; ++pn) pack_qtile(h.w[t++], [&](int k, int n) { return wo.w(16 * pn + n, ks * 32 + k); });
    for (int ks = 0; ks < 4; ++ks)
        for (int pn = 0; pn < 16; ++pn) pack_qtile(h.w[t++], [&](int k, int n) { return f1.w(16 * pn + n, ks * 32 + k); });
    for (int ks = 0; ks < 8; ++ks)
        for (int pn = 0; pn < 8; ++pn) pack_qtile(h.w[t++], [&](int k, int n) { return f2.w(16 * pn + n, ks * 32 + k); });
    if (t != NTILES) pk::fail("g2enc2 pack", "tile count");

    auto& v = h.v;
    for (int o = 0; o < C; ++o) v.pm[o] = make_float2(pm.scale(o), pm.bias[o]);
    auto norm = [&](const std::string& nm, float2* dst, float sa) {
        const float* sq = P.f32(blk + nm + ".running_sqmean");
        const float* w = P.f32(blk + nm + ".weight");
        const float* b = P.f32(blk + nm + ".bias");
        for (int c = 0; c < C; ++c) dst[c] = make_float2((1.0f / std::sqrt(sq[c] + 1e-3f)) * w[c] / sa, b[c] / sa);
    };
    norm("window_norm", v.n1, qkv.sa);
    norm("ff_norm", v.n2, f1.sa);
    for (int o = 0; o < 3 * INNER; ++o) h.qkv[o] = qkv.scale(o) * (o < INNER ? qs[o / D] : 1.0f);
    for (int o = 0; o < INNER; ++o) {
        v.qk[o] = h.qkv[o] * h.qkv[INNER + o];
        v.vo[o] = h.qkv[2 * INNER + o] / wo.sa;
    }
    for (int o = 0; o < C; ++o) v.out[o] = make_float2(wo.scale(o), wo.bias[o]);
    for (int o = 0; o < HID; ++o) v.f1[o] = make_float2(f1.scale(o), f1.bias[o]);
    for (int o = 0; o < C; ++o) v.f2[o] = make_float2(f2.scale(o), f2.bias[o]);
    v.inv_sa_pm = 1.0f / pm.sa;
    v.inv_sa_out = 1.0f / wo.sa;
    v.inv_sa_f2 = 1.0f / f2.sa;
    {
        const float* pe = P.f32(blk + "window_attention.pos_embedding");      // [6][31][1]
        const int* ri = P.at(blk + "window_attention.relative_indices").i.data();   // [16][16][2]
        for (int hd = 0; hd < HEADS; ++hd) {
            float mx = 0.f;
            std::vector<float> val(32, 0.f);
            std::vector<int> seen(32, -1);
            for (int i = 0; i < WIN; ++i)
                for (int j = 0; j < WIN; ++j) {
                    const int pidx = checked_relative_index(ri[(i * WIN + j) * 2], ri[(i * WIN + j) * 2 + 1],
                                                            2 * WIN - 1, "g2enc2 pack");
                    const int m = j - i + 15;
                    if (seen[m] >= 0 && seen[m] != pidx) pk::fail("g2enc2 pack", "relative index not Toeplitz");
                    seen[m] = pidx;
                    val[m] = pe[hd * (2 * WIN - 1) + pidx];
                    mx = std::max(mx, val[m]);
                }
            for (int s = 0; s < 2; ++s)
                for (int w = 0; w < 16; ++w) {
                    const int m0 = 2 * w + s, m1 = m0 + 1;
                    const __half lo = __float2half(m0 < 31 ? val[m0] - mx : 0.f), hi = __float2half(m1 < 31 ? val[m1] - mx : 0.f);
                    v.btab[hd][s][w] = uint(__half_as_ushort(lo)) | (uint(__half_as_ushort(hi)) << 16);
                }
        }
    }
}
}  // namespace g2enc2

namespace g2bn {
inline uint8_t f8_code(float v) { return mlbased_core::detail::float_to_fp8_e4m3(v); }
inline float f8_val(uint8_t c) { return mlbased_core::detail::fp8_e4m3_to_float(c); }


template <class F>
inline void put_tile8(unsigned char* dst, F code) {
    mlbased_core::MMAMatrixB<mlbased_core::DType::F8> m;
    m.clear();
    for (int k = 0; k < 32; ++k)
        for (int n = 0; n < 16; ++n) {
            const uint8_t c = code(k, n);
            if (f8_code(f8_val(c)) != c && (c & 0x7f) != 0) {  // codes must round-trip (no NaN codes)
                pk::fail("g2bn pack", "e4m3 code " + std::to_string(c) + " does not round-trip");
            }
            m.set_elem(k, n, f8_val(c));
        }
    uint32_t* d = reinterpret_cast<uint32_t*>(dst);
    for (int l = 0; l < 32; ++l)
        for (int r = 0; r < 4; ++r) d[l * 4 + r] = m.reg[l][r];
}

inline void pack(const Blob& b, BnParams& P) {
    std::memset(&P, 0, sizeof(P));
    const std::string pm = "enc_stages.2.pool.linear", blk = "bottleneck.swin.blocks.0.", ps = "dec_stages.0.up.linear";
    const std::string bd = blk + "dense", pw = blk + "pw", op = blk + "out_pw";
    const uint8_t* Wpm = b.u8(pm + ".weight_q");   // [128][256]  in-channel c*2+i
    const uint8_t* Wbd = b.u8(bd + ".weight_q");   // [19][8][16][16]
    const uint8_t* Wpw = b.u8(pw + ".weight_q");   // [256][128]
    const uint8_t* Wop = b.u8(op + ".weight_q");   // [128][128]
    const uint8_t* Wps = b.u8(ps + ".weight_q");   // [256][128]  out-channel c*2+f
    const float *spm = b.f32(pm + ".weight_scale"), *sbd = b.f32(bd + ".weight_scale"), *spw = b.f32(pw + ".weight_scale"),
                *sop = b.f32(op + ".weight_scale"), *sps = b.f32(ps + ".weight_scale");
    const float aPM = b.f32(pm + ".act_scale")[0], aBD = b.f32(bd + ".act_scale")[0], aPW = b.f32(pw + ".act_scale")[0],
                aOP = b.f32(op + ".act_scale")[0], aPS = b.f32(ps + ".act_scale")[0];
    const float *bpm = b.f32(pm + ".bias"), *bbd = b.f32(bd + ".bias"), *bpw = b.f32(pw + ".bias"), *bop = b.f32(op + ".bias"),
                *bps = b.f32(ps + ".bias");
    const float *sq = b.f32(blk + "norm.running_sqmean"), *nw = b.f32(blk + "norm.weight"), *nb = b.f32(blk + "norm.bias");
    const float* beta = b.f32(blk + "beta");
    // hard pn_sat bounds (CONTRACT_HC: per-channel hc_lo/hc_hi; absent -> checkpoint clamp_a/clamp_b)
    const bool hc = b.has(blk + "norm.hc_lo") && b.has(blk + "norm.hc_hi");
    if (b.has(blk + "norm.fold_lo")) pk::fail("g2bn pack", "folded params not supported (use unfolded fixtures)");
    const float *hlo = hc ? b.f32(blk + "norm.hc_lo") : nullptr, *hhi = hc ? b.f32(blk + "norm.hc_hi") : nullptr;
    const float clo = b.f32(blk + "norm.clamp_a")[0], chi = b.f32(blk + "norm.clamp_b")[0];
    const float iBD = 1.0f / aBD;  // power of two
    float* v = P.vec;
    for (int o = 0; o < C; ++o) {
        v[V_PM_S + o] = aPM * spm[o];  // sA is a power of two: exact
        v[V_PM_B + o] = bpm[o];
        v[V_SC + o] = (float)(1.0 / std::sqrt((double)sq[o] + 1e-3) * (double)nw[o]) * iBD;  // exact pow2 scaling
        v[V_SH + o] = nb[o] * iBD;
        v[V_LO + o] = (hc ? hlo[o] : clo) * iBD;
        v[V_HI + o] = (hc ? hhi[o] : chi) * iBD;
        v[V_BD_S + o] = aBD * sbd[o];
        v[V_BD_B + o] = bbd[o];
        v[V_BETA + o] = std::fabs(beta[o]) + 1e-4f;
        v[V_OUT_S + o] = aOP * sop[o];
        v[V_OUT_B + o] = bop[o];
    }
    for (int o = 0; o < 2 * C; ++o) {
        v[V_PW_S + o] = aPW * spw[o];
        v[V_PW_B + o] = bpw[o];
    }
    // PS vectors in kernel order: index w*32 + f*16 + n  <->  channel c = 16w+n, d2s phase f, PyTorch out-channel c*2+f
    for (int w = 0; w < 8; ++w)
        for (int f = 0; f < 2; ++f)
            for (int n = 0; n < 16; ++n) {
                const int o = (16 * w + n) * 2 + f;
                v[V_PS_S + w * 32 + f * 16 + n] = aPS * sps[o];
                v[V_PS_B + w * 32 + f * 16 + n] = bps[o];
            }
    float* m = v + V_MISC;
    m[0] = 1.0f / aPM; m[1] = 1.0f / aBD; m[2] = 1.0f / aPW; m[3] = 1.0f / aOP; m[4] = 1.0f / aPS;
    auto tile = [&](int idx) { return P.w + (size_t)idx * TILE; };
    // PM: warp w = n-tile w; phase w/2, tile (w%2)*8 + kc; A column k' = i*128 + c  <->  PyTorch in-channel c*2 + i
    for (int w = 0; w < 8; ++w)
        for (int kc = 0; kc < 8; ++kc)
            put_tile8(tile(ph_off(PH_PM + w / 2) + (w % 2) * 8 + kc), [&](int k, int n) {
                const int kp = kc * 32 + k, i = kp / C, c = kp % C;
                return Wpm[(size_t)(16 * w + n) * 2 * C + c * 2 + i];
            });
    // BD: warp w = group w; phase 4 + w/2, tile (w%2)*10 + s; k<16: tap 2s channel k, k>=16: tap 2s+1 (tap 19 -> 0)
    for (int g = 0; g < 8; ++g)
        for (int s = 0; s < BD_STEPS; ++s)
            put_tile8(tile(ph_off(PH_BD + g / 2) + (g % 2) * BD_STEPS + s), [&](int k, int n) -> uint8_t {
                const int t = 2 * s + (k >> 4);
                if (t >= KBD) return 0;
                return Wbd[((size_t)(t * 8 + g) * 16 + (k & 15)) * 16 + n];
            });
    // PW: warp w: v tile w, g tile w; phase 8 + w/2, tile (w%2)*8 + vg*4 + kc
    for (int w = 0; w < 8; ++w)
        for (int vg = 0; vg < 2; ++vg)
            for (int kc = 0; kc < 4; ++kc)
                put_tile8(tile(ph_off(PH_PW + w / 2) + (w % 2) * 8 + vg * 4 + kc), [&](int k, int n) {
                    return Wpw[(size_t)(vg * C + 16 * w + n) * C + kc * 32 + k];
                });
    // OUT: warp w; phase 12 + w/4, tile (w%4)*4 + kc
    for (int w = 0; w < 8; ++w)
        for (int kc = 0; kc < 4; ++kc)
            put_tile8(tile(ph_off(PH_OUT + w / 4) + (w % 4) * 4 + kc),
                      [&](int k, int n) { return Wop[(size_t)(16 * w + n) * C + kc * 32 + k]; });
    // PS: warp w: channels 16w+n, d2s phase f; phase 14 + w/2, tile (w%2)*8 + f*4 + kc
    for (int w = 0; w < 8; ++w)
        for (int f = 0; f < 2; ++f)
            for (int kc = 0; kc < 4; ++kc)
                put_tile8(tile(ph_off(PH_PS + w / 2) + (w % 2) * 8 + f * 4 + kc),
                          [&](int k, int n) {
                    return Wps[(size_t)((16 * w + n) * 2 + f) * C + kc * 32 + k];
                });
}
}  // namespace g2bn

namespace g2skip {
// K5 (concat(PS0,S2) -> pn_sat -> BlockDense16 k33 d2 -> 1x1 v,g -> v*gelu(g) -> softclamp -> grouped conv g4 k3): the hard pn_sat
// affine, epilogue constants and B fragments (m16n8k32 e4m3), re-ordered into stream entries by the G2 packers
struct SkipPack {
    float pn_scale[256], pn_bias[256];  // hard pn_sat affine pre-divided by sA(BlockDense): s/sA, b/sA
    float pn_lo[256], pn_hi[256];       // hc_lo/sA, hc_hi/sA
    float inv_sa_bd;                    // 1/act_scale(BlockDense)
    float sa_vg, sa_post;               // act scales (for debug dumps)
    alignas(16) float bd_s[256], bd_b[256];         // BlockDense epilogue in units of the v/g act scale: y/sA_vg = acc*bd_s + bd_b
    alignas(16) float v_s[128], v_b[128], g_s[128], g_b[128];
    alignas(16) float beta[128];                    // |soft_clamp_beta| + 1e-4
    float inv_sa_post;
    alignas(16) float p_s[128], p_b[128];
    uint4 bd[16 * 17 * 32];             // [g][kstep][lane]   B frag K32 (taps 2s,2s+1 x 16 ch) x N16 (group out)
    uint4 vg[4 * 4 * 8 * 32];           // [G][nt][kstep][lane] N16 = v ch 32G+8nt+0..7 | g ch 32G+8nt+0..7
    uint4 post[4 * 2 * 3 * 32];         // [G][nt2][tap][lane]   K32 = 32 in-ch of group G, N16 = out 32G+16nt2..
};

// B fragment of m16n8k32 (e4m3), N16 = two n8 halves: reg0 = k 4q..4q+3 (n=gr), reg1 = k 16+4q.., reg2/3 same for n=8+gr.
template <class F>
inline uint4 pack_b8(int lane, F w) {
    const int q = lane & 3, gr = lane >> 2;
    auto word = [&](int k0, int n) {
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) v |= uint32_t(w(k0 + i, n)) << (8 * i);
        return v;
    };
    return make_uint4(word(4 * q, gr), word(16 + 4 * q, gr), word(4 * q, 8 + gr), word(16 + 4 * q, 8 + gr));
}

inline void pack(const Blob& P, SkipPack& h) {
    const std::string pfx = "dec_stages.0.up";
    const std::string bdn = pfx + ".skip_geglu_dw.0", vn = pfx + ".skip_geglu_v", gn = pfx + ".skip_geglu_g",
                      pn = pfx + ".skip_post_conv";
    const float sa_bd = P.f32(bdn + ".act_scale")[0], sa_vg = P.f32(vn + ".act_scale")[0], sa_g = P.f32(gn + ".act_scale")[0],
                sa_p = P.f32(pn + ".act_scale")[0];
    if (sa_vg != sa_g) pk::fail("g2skip pack", "v/g act_scale differ");
    h.inv_sa_bd = 1.0f / sa_bd;
    {
        const std::string sn = pfx + ".skip_norm";
        const float *sq = P.f32(sn + ".running_sqmean"), *w = P.f32(sn + ".weight"), *b = P.f32(sn + ".bias"), *lo = P.f32(sn + ".hc_lo"),
                    *hi = P.f32(sn + ".hc_hi");
        for (int c = 0; c < 256; ++c) {
            h.pn_scale[c] = (1.0f / std::sqrt(sq[c] + 1e-3f)) * w[c] / sa_bd;
            h.pn_bias[c] = b[c] / sa_bd;
            h.pn_lo[c] = lo[c] / sa_bd;
            h.pn_hi[c] = hi[c] / sa_bd;
        }
    }
    h.sa_vg = sa_vg;
    h.sa_post = sa_p;
    h.inv_sa_post = 1.0f / sa_p;
    {
        const uint8_t* W = P.u8(bdn + ".weight_q");  // [33][16][16][16] = [t][g][c][n]
        const float* sw = P.f32(bdn + ".weight_scale");
        const float* b = P.f32(bdn + ".bias");
        for (int o = 0; o < 256; ++o) { h.bd_s[o] = sa_bd * sw[o] / sa_vg; h.bd_b[o] = b[o] / sa_vg; }
        for (int g = 0; g < 16; ++g)
            for (int s = 0; s < 17; ++s)
                for (int lane = 0; lane < 32; ++lane)
                    h.bd[(g * 17 + s) * 32 + lane] = pack_b8(lane, [&](int k, int n) -> uint8_t {
                        const int t = 2 * s + (k >> 4), c = k & 15;
                        return t < 33 ? W[((size_t(t) * 16 + g) * 16 + c) * 16 + n] : uint8_t(0);
                    });
    }
    {
        const uint8_t* Wv = P.u8(vn + ".weight_q");  // [128][256]
        const uint8_t* Wg = P.u8(gn + ".weight_q");
        const float *sv = P.f32(vn + ".weight_scale"), *sg = P.f32(gn + ".weight_scale");
        const float *bv = P.f32(vn + ".bias"), *bg = P.f32(gn + ".bias");
        for (int o = 0; o < 128; ++o) {
            h.v_s[o] = sa_vg * sv[o]; h.v_b[o] = bv[o];
            h.g_s[o] = sa_vg * sg[o]; h.g_b[o] = bg[o];
        }
        for (int G = 0; G < 4; ++G)
            for (int nt = 0; nt < 4; ++nt)
                for (int s = 0; s < 8; ++s)
                    for (int lane = 0; lane < 32; ++lane)
                        h.vg[((G * 4 + nt) * 8 + s) * 32 + lane] = pack_b8(lane, [&](int k, int n) -> uint8_t {
                            const int ch = 32 * G + 8 * nt + (n & 7);
                            return (n < 8 ? Wv : Wg)[size_t(ch) * 256 + 32 * s + k];
                        });
    }
    const float* bt = P.f32(pfx + ".soft_clamp_beta");
    for (int i = 0; i < 128; ++i) h.beta[i] = std::fabs(bt[i]) + 1e-4f;
    {
        const uint8_t* Wc = P.u8(pn + ".weight_q");  // [128][32][3][1]
        const float* sw = P.f32(pn + ".weight_scale");
        const float* b = P.f32(pn + ".bias");
        for (int o = 0; o < 128; ++o) { h.p_s[o] = sa_p * sw[o]; h.p_b[o] = b[o]; }
        for (int G = 0; G < 4; ++G)
            for (int nt = 0; nt < 2; ++nt)
                for (int t = 0; t < 3; ++t)
                    for (int lane = 0; lane < 32; ++lane)
                        h.post[((G * 2 + nt) * 3 + t) * 32 + lane] = pack_b8(lane, [&](int k, int n) -> uint8_t {
                            return Wc[(size_t(32 * G + 16 * nt + n) * 32 + k) * 3 + t];
                        });
    }
}
}  // namespace g2skip

namespace g2dec0 {
inline void pack(const Blob& P, Dec0Params& h) {
    using f8c::pack_qtile;
    std::memset(&h, 0, sizeof(h));
    const std::string blk = "dec_stages.0.swin.block.";
    const f8c::Qop qkv = f8c::load_qop(P, blk + "window_attention.to_qkv", false);   // [288][128]
    const f8c::Qop wo = f8c::load_qop(P, blk + "window_attention.to_out");           // [128][96]
    const f8c::Qop f1 = f8c::load_qop(P, blk + "feed_forward.net.0");                // [256][128]
    const f8c::Qop f2 = f8c::load_qop(P, blk + "feed_forward.net.2");                // [128][256]
    const f8c::Qop ps = f8c::load_qop(P, "dec_stages.1.up.linear");                  // [256][128] (out channel c*4+i)
    const float* qs = P.f32(blk + "window_attention.query_scale");
    auto psrow = [](int np) { return (np % 64) * 4 + np / 64; };                     // permuted column -> conv output channel
    int t = 0;
    for (int ks = 0; ks < 4; ++ks)
        for (int hd = 0; hd < HEADS; ++hd)
            for (int j = 0; j < 3; ++j) pack_qtile(h.w[t++], [&](int k, int n) { return qkv.w(j * INNER + hd * D + n, ks * 32 + k); });
    for (int ks = 0; ks < 3; ++ks)
        for (int pn = 0; pn < 8; ++pn) pack_qtile(h.w[t++], [&](int k, int n) { return wo.w(16 * pn + n, ks * 32 + k); });
    for (int ks = 0; ks < 4; ++ks)
        for (int pn = 0; pn < 16; ++pn) pack_qtile(h.w[t++], [&](int k, int n) { return f1.w(16 * pn + n, ks * 32 + k); });
    for (int ks = 0; ks < 8; ++ks)
        for (int pn = 0; pn < 8; ++pn) pack_qtile(h.w[t++], [&](int k, int n) { return f2.w(16 * pn + n, ks * 32 + k); });
    for (int ks = 0; ks < 4; ++ks)
        for (int pn = 0; pn < 16; ++pn) pack_qtile(h.w[t++], [&](int k, int n) { return ps.w(psrow(16 * pn + n), ks * 32 + k); });
    if (t != NTILES) pk::fail("g2dec0 pack", "tile count");

    auto& v = h.v;
    auto norm = [&](const std::string& nm, float2* dst, float sa) {
        const float* sq = P.f32(blk + nm + ".running_sqmean");
        const float* w = P.f32(blk + nm + ".weight");
        const float* b = P.f32(blk + nm + ".bias");
        for (int c = 0; c < C; ++c) dst[c] = make_float2((1.0f / std::sqrt(sq[c] + 1e-3f)) * w[c] / sa, b[c] / sa);
    };
    norm("window_norm", v.n1, qkv.sa);
    norm("ff_norm", v.n2, f1.sa);
    for (int o = 0; o < 3 * INNER; ++o) h.qkv[o] = qkv.scale(o) * (o < INNER ? qs[o / D] : 1.0f);
    for (int o = 0; o < INNER; ++o) {
        v.qk[o] = h.qkv[o] * h.qkv[INNER + o];
        v.vo[o] = h.qkv[2 * INNER + o] / wo.sa;
    }
    for (int o = 0; o < C; ++o) v.out[o] = make_float2(wo.scale(o), wo.bias[o]);
    for (int o = 0; o < HID; ++o) v.f1[o] = make_float2(f1.scale(o), f1.bias[o]);
    for (int o = 0; o < C; ++o) v.f2[o] = make_float2(f2.scale(o), f2.bias[o]);
    for (int n = 0; n < PS_N; ++n) v.ps[n] = make_float2(ps.scale(psrow(n)), ps.bias[psrow(n)]);
    v.inv_sa_out = 1.0f / wo.sa;
    v.inv_sa_f2 = 1.0f / f2.sa;
    v.inv_sa_ps = 1.0f / ps.sa;
    hcc::pack_hguard(P, blk, "attn", h.ga, C);
    hcc::pack_hguard(P, blk, "ffn", h.gf, C);
    {
        // bias[h][i][j] = pe[h][ri(i,j)] - max(0, max bias); the relative index depends on j - i only (verified)
        const float* pe = P.f32(blk + "window_attention.pos_embedding");      // [6][63][1]
        const int* ri = P.at(blk + "window_attention.relative_indices").i.data();   // [32][32][2]
        for (int hd = 0; hd < HEADS; ++hd) {
            float mx = 0.f;
            std::vector<float> val(64, 0.f);
            std::vector<int> seen(64, -1);
            for (int i = 0; i < WIN; ++i)
                for (int j = 0; j < WIN; ++j) {
                    const int pidx = checked_relative_index(ri[(i * WIN + j) * 2], ri[(i * WIN + j) * 2 + 1],
                                                            2 * WIN - 1, "g2dec0 pack");
                    const int m = j - i + 31;
                    if (seen[m] >= 0 && seen[m] != pidx) pk::fail("g2dec0 pack", "relative index not Toeplitz");
                    seen[m] = pidx;
                    val[m] = pe[hd * (2 * WIN - 1) + pidx];
                    mx = std::max(mx, val[m]);
                }
            for (int m = 0; m < 63; ++m) val[m] -= mx;
            for (int s = 0; s < 2; ++s)
                for (int w = 0; w < 32; ++w) {
                    const int m0 = 2 * w + s, m1 = m0 + 1;
                    const __half lo = __float2half(m0 < 63 ? val[m0] : 0.f), hi = __float2half(m1 < 63 ? val[m1] : 0.f);
                    v.btab[hd][s][w] = uint(__half_as_ushort(lo)) | (uint(__half_as_ushort(hi)) << 16);
                }
        }
    }
}
}  // namespace g2dec0

namespace g2blk {
// hard tanh site (CONTRACT ref12_ah): y = max(min(alpha*clamp(x,+-64) + beta, hi), lo); lo defaults to -hi, alpha/beta to 1/0
inline bool pack_tanh_hard(const Blob& P, const std::string& mod, float4* dst, int C) {
    const std::string t = mod + ".hc_tanh_";
    if (!P.has(t + "hi")) return false;
    const float* hi = P.f32(t + "hi");
    const float* lo = P.has(t + "lo") ? P.f32(t + "lo") : nullptr;
    const float* al = P.has(t + "alpha") ? P.f32(t + "alpha") : nullptr;
    const float* be = P.has(t + "beta") ? P.f32(t + "beta") : nullptr;
    for (int c = 0; c < C; ++c) dst[c] = make_float4(al ? al[c] : 1.f, be ? be[c] : 0.f, lo ? lo[c] : -hi[c], hi[c]);
    return true;
}
// PS1 consumer-ready encode constants (shared by both G2 v6 packers): enc[c] = {mul, add, lo, hi} (code domain:
// code = e4m3(clamp(mul * y + add))), k[c] = {tlo^2, thi^2, hi - lo, 0} (fp32 t*t).  The only mode: smooth = the original sqrt clamp
// of dec_stages.1.up.skip_norm (PS1.abi_enc_t{lo,hi}, or a skip_norm without hc_* tensors: clamp_{a,b} / softplus(clamp_t{a,b}) +
// 1e-4 (or the exported sm_* fp32 constants) over the cg_reduce act scale); spec op order (smooth_enc), sqrt = sqrt.approx (not
// bitwise vs the exact-sqrt spec), affine mul then add (ps1_affine).  Returns 2 (the mode id); hard / pt / poly encodes throw.
inline int pack_ps1_enc(const Blob& P, float4* enc, float4* k) {
    const std::string pn = "dec_stages.1.up.skip_norm";
    const bool encs = P.has("PS1.abi_enc_thi") && P.has("PS1.abi_enc_tlo");
    const bool smooth_pn = !P.has(pn + ".hc_lo") && !P.has(pn + ".hc_hi") && !P.has(pn + ".hc_klo") && !P.has(pn + ".hc_khi") && P.has(pn + ".clamp_ta");
    if (!P.has("PS1.abi_enc_mul") || (P.has("PS1.abi_enc_klo") && P.has("PS1.abi_enc_khi")) || (!encs && !smooth_pn))
        throw std::runtime_error("unsupported params: the PS1 encode (PS1.abi_enc_*, " + pn + ") must be the smooth (sqrt) clamp; "
                                 "hard / pass-through / poly encodes are not supported");
    const float *m = P.f32("PS1.abi_enc_mul"), *a = P.f32("PS1.abi_enc_add"), *lo = P.f32("PS1.abi_enc_lo"), *hi = P.f32("PS1.abi_enc_hi");
    for (int c = 0; c < 64; ++c) enc[c] = make_float4(m[c], a[c], lo[c], hi[c]);
    auto sp = [](double x) { return x > 20.0 ? x : std::log1p(std::exp(x)); };
    auto smv = [&](const char* n, auto fallback) { return P.has(pn + n) ? P.f32(pn + n)[0] : fallback(); };
    float slo = 0.f, shi = 0.f, stlo = 0.f, sthi = 0.f;
    if (!encs) {
        if (!P.has("dec_stages.1.up.cg_reduce.act_scale")) throw std::runtime_error("g2_pack: smooth PS1 encode needs dec_stages.1.up.cg_reduce.act_scale");
        const float sA = P.f32("dec_stages.1.up.cg_reduce.act_scale")[0];
        slo = smv(".sm_lo", [&] { return P.f32(pn + ".clamp_a")[0]; }) / sA;
        shi = smv(".sm_hi", [&] { return P.f32(pn + ".clamp_b")[0]; }) / sA;
        stlo = smv(".sm_tlo", [&] { return float(sp(P.f32(pn + ".clamp_ta")[0]) + 1e-4f); }) / sA;
        sthi = smv(".sm_thi", [&] { return float(sp(P.f32(pn + ".clamp_tb")[0]) + 1e-4f); }) / sA;
    }
    for (int c = 0; c < 64; ++c) {
        const float l = encs ? P.f32("PS1.abi_enc_lo")[c] : slo, hh = encs ? P.f32("PS1.abi_enc_hi")[c] : shi;
        const float tl = encs ? P.f32("PS1.abi_enc_tlo")[c] : stlo, th = encs ? P.f32("PS1.abi_enc_thi")[c] : sthi;
        enc[c].z = l; enc[c].w = hh;
        k[c] = make_float4(tl * tl, th * th, hh - l, 0.f);
    }
    return 2;
}
}  // namespace g2blk

// ================================================================================================ blob splitter
namespace g2blk {
// the G2 layer packs of the params blob (FP8 tiles / B fragments in natural order + epilogue constants), computed once and
// re-ordered into stream entries by both work mappings
struct G2Sources {
    const Blob& P;
    std::unique_ptr<g2enc2::Enc2Pack> enc2;   // K3
    std::unique_ptr<g2bn::BnParams> bn;       // K4
    std::unique_ptr<g2skip::SkipPack> skip;   // K5
    std::unique_ptr<g2dec0::Dec0Params> dec0; // K6
};
inline G2Sources g2_sources(const Blob& P) {
    G2Sources s{P, std::make_unique<g2enc2::Enc2Pack>(), std::make_unique<g2bn::BnParams>(), std::make_unique<g2skip::SkipPack>(),
                std::make_unique<g2dec0::Dec0Params>()};
    g2enc2::pack(P, *s.enc2);
    g2bn::pack(P, *s.bn);
    g2skip::pack(P, *s.skip);
    g2dec0::pack(P, *s.dec0);
    return s;
}
}  // namespace g2blk

// ================================================================================================ split mode (g2_kernel<g2split::SplitMode, ..>)
namespace g2split {
inline void G2sParams::copy_enc2_from_blob(const G2Sources& s) {
    std::memcpy(w3, s.enc2->w, sizeof(w3));
    v3 = s.enc2->v;
    hcc::pack_hguard(s.P, "enc_stages.2.swin.block.", "attn", ga3, 128);
    hcc::pack_hguard(s.P, "enc_stages.2.swin.block.", "ffn", gf3, 128);
}
// K4 entries (16 tiles each): PM j: [w][kk] kc=2j+kk | BD j: [g][kk] s=2j+kk | PW kc: [w][vg] | OUT j: [w][kk] | PS kc: [w][f]
inline void G2sParams::copy_bottleneck_from_blob(const G2Sources& s) {
    using namespace ::mlchest::g2bn;
    k4 = *s.bn;
    int t = 0;
    auto put = [&](int src) { std::memcpy(w4 + (size_t)(t++) * 512, k4.w + (size_t)src * 512, 512); };
    for (int j = 0; j < 4; ++j) for (int w = 0; w < 8; ++w) for (int kk = 0; kk < 2; ++kk) put(ph_off(PH_PM + w / 2) + (w % 2) * 8 + 2 * j + kk);
    for (int j = 0; j < 5; ++j) for (int g = 0; g < 8; ++g) for (int kk = 0; kk < 2; ++kk) put(ph_off(PH_BD + g / 2) + (g % 2) * BD_STEPS + 2 * j + kk);
    for (int kc = 0; kc < 4; ++kc) for (int w = 0; w < 8; ++w) for (int vg = 0; vg < 2; ++vg) put(ph_off(PH_PW + w / 2) + (w % 2) * 8 + vg * 4 + kc);
    for (int j = 0; j < 2; ++j) for (int w = 0; w < 8; ++w) for (int kk = 0; kk < 2; ++kk) put(ph_off(PH_OUT + w / 4) + (w % 4) * 4 + 2 * j + kk);
    for (int kc = 0; kc < 4; ++kc) for (int w = 0; w < 8; ++w) for (int f = 0; f < 2; ++f) put(ph_off(PH_PS + w / 2) + (w % 2) * 8 + f * 4 + kc);
    if (t != TOTAL_TILES) pk::fail("g2_pack", "K4 tile count");
}
// K5: the skip pack re-ordered into stream entries per CTA half hf (local BD groups gl: global 4hf + gl | 8 + 4hf + gl - 4)
inline void G2sParams::copy_skip0_from_blob(const G2Sources& s) {
    const g2skip::SkipPack& t = *s.skip;
    for (int c = 0; c < 256; ++c) pn5[c] = make_float4(t.pn_scale[c], t.pn_bias[c], t.pn_lo[c], t.pn_hi[c]);
    float4 th[128];
    const int tanh_hard = pack_tanh_hard(s.P, "dec_stages.0.up", th, 128) ? 1 : 0;
    for (int hf = 0; hf < 2; ++hf) {
        K5W& k = k5[hf];
        auto gg = [&](int gl) { return gl < 4 ? 4 * hf + gl : 8 + 4 * hf + (gl - 4); };
        for (int j = 0; j < 9; ++j)
            for (int gl = 0; gl < 8; ++gl)
                for (int kk = 0; kk < 2 && 2 * j + kk <= 16; ++kk)   // entry 8: k-step 16 only, layout [gl][lane]
                    for (int l = 0; l < 32; ++l) (j < 8 ? k.bd[j][gl][kk][l] : k.bd[8][gl / 2][gl % 2][l]) = t.bd[(gg(gl) * 17 + 2 * j + kk) * 32 + l];
        for (int j = 0; j < 4; ++j)
            for (int nl = 0; nl < 8; ++nl)
                for (int kk = 0; kk < 2; ++kk) {
                    const int G = 2 * hf + nl / 4, nt = nl % 4, i = 2 * j + kk, b = 2 * vg_slice(G, hf, i) + (i & 1);
                    for (int l = 0; l < 32; ++l) k.vg[j][nl][kk][l] = t.vg[((G * 4 + nt) * 8 + b) * 32 + l];
                }
        for (int Gl = 0; Gl < 2; ++Gl)
            for (int nt2 = 0; nt2 < 2; ++nt2)
                for (int tp = 0; tp < 3; ++tp)
                    for (int l = 0; l < 32; ++l) k.post[Gl][nt2][tp][l] = t.post[(((2 * hf + Gl) * 2 + nt2) * 3 + tp) * 32 + l];
        for (int gl = 0; gl < 8; ++gl)
            for (int n = 0; n < 16; ++n) { k.v.bds[gl * 16 + n] = t.bd_s[16 * gg(gl) + n]; k.v.bdb[gl * 16 + n] = t.bd_b[16 * gg(gl) + n]; }
        for (int c = 0; c < 64; ++c) {
            const int ch = 64 * hf + c;
            k.v.vs[c] = t.v_s[ch]; k.v.vb[c] = t.v_b[ch]; k.v.gs[c] = t.g_s[ch]; k.v.gb[c] = t.g_b[ch];
            k.v.beta[c] = t.beta[ch]; k.v.ps[c] = t.p_s[ch]; k.v.pb[c] = t.p_b[ch];
            k.v.th[c] = tanh_hard ? th[ch] : make_float4(1.f, 0.f, 0.f, 0.f);
        }
        k.v.inv_sa_post = t.inv_sa_post;
        k.v.tanh_hard = tanh_hard;
    }
}
inline void G2sParams::copy_dec0_from_blob(const G2Sources& s) { k6 = *s.dec0; }
inline void G2sParams::copy_clamps_from_blob(const G2Sources& s) {
    const Blob& P = s.P;
    tanh4_hard = pack_tanh_hard(P, "bottleneck.swin.blocks.0", t4, 128) ? 1 : 0;
    if (!P.has("PS1.abi_scale")) pk::fail("g2_pack", "ABI8 build needs S1/PS1.abi_scale (fixtures_abi8)");
    inv_ps1_scale = 1.0f / P.f32("PS1.abi_scale")[0];
    ps1_scale = P.f32("PS1.abi_scale")[0];
    ps1_poly = pack_ps1_enc(P, ps1enc, ps1k);
    u0_scale = P.f32("U0.abi_scale")[0];
    inv_u0_scale = 1.0f / u0_scale;
}
inline void pack(const G2Sources& s, G2sParams& h) {
    std::memset(&h, 0, sizeof(h));
    h.copy_enc2_from_blob(s);
    h.copy_bottleneck_from_blob(s);
    h.copy_skip0_from_blob(s);
    h.copy_dec0_from_blob(s);
    h.copy_clamps_from_blob(s);
}
}  // namespace g2split

// ================================================================================================ whole-sample mode (g2_kernel)
namespace g2blk {
// the weight stream being written: entry e at byte offset off of G2Params::ws, {offset, bytes} into etab
struct G2Stream {
    g2::G2Params& h;
    size_t off = 0;
    int e = g2::E_K3;
    void begin() { h.etab[e].x = int(off); }
    void end() { h.etab[e].y = int(off) - h.etab[e].x; ++e; }
    void put(const void* src, size_t n) { std::memcpy(h.ws + off, src, n); off += n; }
    void entry(const void* src, size_t n) { begin(); put(src, n); end(); }
    void check() const {
        using namespace g2;
        if (e != NSEQ || off != size_t(WBYTES)) pk::fail("g2_pack", "stream layout (" + std::to_string(e) + " entries, " + std::to_string(off) + " B)");
        for (int i = E_K3; i < NSEQ; ++i)
            if (h.etab[i].y > SLOT || h.etab[i].y % 16 || h.etab[i].y != entry_bytes(i)) pk::fail("g2_pack", "entry " + std::to_string(i) + " is " + std::to_string(h.etab[i].y) + " B");
    }
};
}  // namespace g2blk

namespace g2 {
// K3 chunks in stream order (a to_qkv k-step: [head][q,k,v] -> heads 0-2 | heads 3-5)
inline void G2Params::copy_enc2_from_blob(const G2Sources& s, G2Stream& ws) {
    const K3::Enc2Pack& t = *s.enc2;
    for (int c = 0; c < K3::NCHUNK; ++c) {
        if (c >= K3::CH_QKV && c < K3::CH_QKV + 4)
            for (int hh = 0; hh < 2; ++hh) ws.entry(&t.w[K3::chunk_start(c) + 9 * hh], 9 * 512u);
        else ws.entry(&t.w[K3::chunk_start(c)], K3::chunk_tiles(c) * 512u);
    }
    v3 = t.v;
    hcc::pack_hguard(s.P, "enc_stages.2.swin.block.", "attn", ga3, 128);
    hcc::pack_hguard(s.P, "enc_stages.2.swin.block.", "ffn", gf3, 128);
}
// K4: entries of 16 tiles, every K4 warp reads its 2 tiles: PM j [w][kk] | BD j [g][kk] | PW kc [w][vg] | OUT j [w][kk] | PS kc [w][f]
inline void G2Params::copy_bottleneck_from_blob(const G2Sources& s, G2Stream& ws) {
    using namespace ::mlchest::g2bn;
    const BnParams& t = *s.bn;
    std::memcpy(v4, t.vec, sizeof(v4));
    auto tile = [&](int src) { ws.put(t.w + size_t(src) * 512, 512); };
    for (int j = 0; j < 4; ++j) { ws.begin(); for (int w = 0; w < 8; ++w) for (int kk = 0; kk < 2; ++kk) tile(ph_off(PH_PM + w / 2) + (w % 2) * 8 + 2 * j + kk); ws.end(); }
    for (int j = 0; j < 5; ++j) { ws.begin(); for (int g = 0; g < 8; ++g) for (int kk = 0; kk < 2; ++kk) tile(ph_off(PH_BD + g / 2) + (g % 2) * BD_STEPS + 2 * j + kk); ws.end(); }
    for (int kc = 0; kc < 4; ++kc) { ws.begin(); for (int w = 0; w < 8; ++w) for (int vg = 0; vg < 2; ++vg) tile(ph_off(PH_PW + w / 2) + (w % 2) * 8 + vg * 4 + kc); ws.end(); }
    for (int j = 0; j < 2; ++j) { ws.begin(); for (int w = 0; w < 8; ++w) for (int kk = 0; kk < 2; ++kk) tile(ph_off(PH_OUT + w / 4) + (w % 4) * 4 + 2 * j + kk); ws.end(); }
    for (int kc = 0; kc < 4; ++kc) { ws.begin(); for (int w = 0; w < 8; ++w) for (int f = 0; f < 2; ++f) tile(ph_off(PH_PS + w / 2) + (w % 2) * 8 + f * 4 + kc); ws.end(); }
}
// K5 (natural k-step orders): BD k-step s of the 16 groups | v/g k-step i of the 16 n16 tiles | post groups 2q, 2q+1
inline void G2Params::copy_skip0_from_blob(const G2Sources& s, G2Stream& ws) {
    const g2skip::SkipPack& t = *s.skip;
    for (int c = 0; c < 256; ++c) pn5[c] = make_float4(t.pn_scale[c], t.pn_bias[c], t.pn_lo[c], t.pn_hi[c]);
    for (int st = 0; st < 17; ++st) { ws.begin(); for (int g = 0; g < 16; ++g) ws.put(&t.bd[(g * 17 + st) * 32], 512); ws.end(); }
    for (int i = 0; i < 8; ++i) {   // k-step i of n16 tile T = (G, nt): Y block (2G + i) & 7 (slice (G + i/2) & 3 first)
        ws.begin();
        for (int T = 0; T < 16; ++T) { const int G = T / 4, nt = T % 4, b = vg_blk(G, i); ws.put(&t.vg[((G * 4 + nt) * 8 + b) * 32], 512); }
        ws.end();
    }
    for (int q = 0; q < 2; ++q) {   // post: entry q = groups 2q, 2q+1, tile ((G&1)*2 + nt2)*3 + tap
        ws.begin();
        for (int Gl = 0; Gl < 2; ++Gl) for (int nt2 = 0; nt2 < 2; ++nt2) for (int tp = 0; tp < 3; ++tp) ws.put(&t.post[(((2 * q + Gl) * 2 + nt2) * 3 + tp) * 32], 512);
        ws.end();
    }
    for (int o = 0; o < 256; ++o) { v5.bds[o] = t.bd_s[o]; v5.bdb[o] = t.bd_b[o]; }
    for (int c = 0; c < 128; ++c) {
        v5.vs[c] = t.v_s[c]; v5.vb[c] = t.v_b[c]; v5.gs[c] = t.g_s[c]; v5.gb[c] = t.g_b[c];
        v5.beta[c] = t.beta[c]; v5.ps[c] = t.p_s[c]; v5.pb[c] = t.p_b[c];
    }
    v5.inv_sa_post = t.inv_sa_post;
    float4 th[128];
    v5.tanh_hard = pack_tanh_hard(s.P, "dec_stages.0.up", th, 128) ? 1 : 0;
    for (int c = 0; c < 128; ++c) v5.th[c] = v5.tanh_hard ? th[c] : make_float4(1.f, 0.f, 0.f, 0.f);
}
// K6 chunks in stream order; after to_qkv k-step 3 its k-steps 0, 1 again (rows >= 32: order 2, 3, 0, 1)
inline void G2Params::copy_dec0_from_blob(const G2Sources& s, G2Stream& ws) {
    const K6::Dec0Params& t = *s.dec0;
    for (int c = 0; c < K6::NCHUNK; ++c) {
        if (c >= K6::CH_QKV && c < K6::CH_QKV + 4)
            for (int hh = 0; hh < 2; ++hh) ws.entry(&t.w[K6::chunk_start(c) + 9 * hh], 9 * 512u);
        else ws.entry(&t.w[K6::chunk_start(c)], K6::chunk_tiles(c) * 512u);
        if (c == K6::CH_QKV + 3)
            for (int j = 0; j < 2; ++j)
                for (int hh = 0; hh < 2; ++hh) ws.entry(&t.w[K6::chunk_start(K6::CH_QKV + j) + 9 * hh], 9 * 512u);
    }
    v6 = t.v;
    std::memcpy(ga6, t.ga, sizeof(ga6));
    std::memcpy(gf6, t.gf, sizeof(gf6));
}
inline void G2Params::copy_clamps_from_blob(const G2Sources& s) {
    const Blob& P = s.P;
    tanh4_hard = pack_tanh_hard(P, "bottleneck.swin.blocks.0", t4, 128) ? 1 : 0;
    if (!P.has("PS1.abi_scale") || !P.has("U0.abi_scale")) pk::fail("g2_pack", "needs the ABI8 scales");
    ps1_scale = P.f32("PS1.abi_scale")[0];
    inv_ps1_scale = 1.0f / P.f32("PS1.abi_scale")[0];
    ps1_poly = pack_ps1_enc(P, ps1enc, ps1k);
    u0_scale = P.f32("U0.abi_scale")[0];
    inv_u0_scale = 1.0f / u0_scale;
}
// host-side pack (once at init): both work mappings from one blob split
inline void pack(const Blob& P, G2Params& h) {
    const G2Sources s = g2_sources(P);
    std::memset(&h, 0, sizeof(h));
    G2Stream ws{h};
    h.copy_enc2_from_blob(s, ws);
    h.copy_bottleneck_from_blob(s, ws);
    h.copy_skip0_from_blob(s, ws);
    h.copy_dec0_from_blob(s, ws);
    ws.check();
    h.copy_clamps_from_blob(s);
    g2split::pack(s, h.split);
}
}  // namespace g2
using G2Params = g2::G2Params;
// host-side weight pack (once at init): stream entries in consumption order + vector blocks; same values as the spec params
/** @brief Pack both G2 mappings once at init from schema-validated params.
 * @param[in] params Source parameter blob. @param[out] host Packed host parameters.
 * @throws std::exception On allocation, invalid parameter data, or an unsupported recipe.
 */
inline void g2_pack(const Blob& params, G2Params& host) { g2::pack(params, host); }
}  // namespace mlchest
#endif  // G2
