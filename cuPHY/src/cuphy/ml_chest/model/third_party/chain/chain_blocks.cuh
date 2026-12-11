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

#ifndef CUPHY_ML_CHEST_MODEL_CHAIN_CHAIN_BLOCKS_CUH
#define CUPHY_ML_CHEST_MODEL_CHAIN_CHAIN_BLOCKS_CUH

// Block library shared by the chain kernels (kernels/g12.cuh, g2.cuh, k78.cuh, g4.cuh); the per-family layer blocks are in
// blocks/g12.cuh, blocks/g2.cuh and blocks/g4.cuh (K78 uses only this file):
//   blk::        spec numerics (poly / smooth-sqrt clamps of the skip norms and encoders, GELU / GEGLU forms, e4m3 / fp16
//                quantisers), the m16n8k16 fp32-accumulate fragment steps, accumulator flushes
//   swin16       FP16 m16n16 fragment / window-tile aliases, the window-block channel permutation, the C bias view and the tensor-level
//                window-tile helpers (enc0 G1 / G12, dec2 G4)
//   skf8         FP8 / FP32 element helpers of the skip-fusion paths (clamps, GELU approximation, tanh, the launch helper)
#include "chain_common.cuh"
#include "dataflow.hpp"
#include "mma.hpp"
#include "tensor.hpp"
#include "ml_ptx.h"
#include "params_io.h"
#include "native_view.hpp"
#include "varh_geom.h"

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <cstddef>
#include <vector>

// ================================================================================================ swin16

// Shared code for K1 (enc0) and K10 (dec2): one C=32, 2-head x 16, window-16 swin block per warp.
//
// Mapping (see NOTES_k01_enc0.md): one warp owns one 16-token window (== one MMA M-tile). Everything
// (norms, QKV, scores, softmax, PV, out-proj, guard, FFN, guard) stays in registers; the C-fragment of
// one core `mma` is directly the A-fragment of the next. No shared memory, no __syncthreads.
// Fragment types are core MMAMatrix<F16,A/B> (in single-warp register tensors), products are core `bmma` (FP16 accumulate); weight /
// bias fragments are packed on the host *through MMAMatrix::set_elem* (so the register layout is the core's own).
//
// Channel permutation: lane (g,t) loads 16 contiguous bytes per row (channels 8t..8t+7).  Activation
// register slot (tile kk, col c) holds channel perm(kk,c) = 8*((c%8)/2) + 4*kk + 2*(c/8) + (c%2).  K-indices of
// weights consuming the residual stream, and N-indices of weights producing it, are permuted identically on
// the host (a free re-labelling of the K reduction / of the output columns).
namespace mlchest {
namespace swin16 {

using mlbased_core::DType;
using mlbased_core::MMAMatrixA;
using FragA = MMAMatrixA<DType::F16>;
// per-warp register tiles of one window (16 rows) as upstream single-warp TensorA (mma[0][c] = column block c of 16 channels)
using WinT32 = mlbased_core::HTensorA<16, 32>;   // residual / normalised tiles
using WinT64 = mlbased_core::HTensorA<16, 64>;   // FFN hidden / Q0 Q1 K0 K1
static_assert(sizeof(WinT32) == 2 * sizeof(FragA), "window tiles");

constexpr int kC = 32;       // channels
constexpr int kWin = 16;

// ---------------------------------------------------------------------------------------- host packing
inline int perm_ch(int kk, int c) { return 8 * ((c % 8) / 2) + 4 * kk + 2 * (c / 8) + (c % 2); }


// ---------------------------------------------------------------------------------------- C bias records as a native view
// The per-channel fp16 C biases of the window blocks are lane-quad fragment records rec[n-tile][t] (t = lane & 3; uint4: the four
// C registers {c, c, c8, c8}, uint2: {c, c8} with c = cols 2t, 2t + 1 and c8 = cols 8 + 2t, 9 + 2t, half2).  CBiasView is the record
// array as a [1][16 NT] fp16 C (A-layout) load view: Tensor::load_from of an M x 16 NT accumulator tensor broadcasts the bias over
// its row tiles (e.g. y.load_from(cbias_view(b.bout, t)), then y = bmma(O, Wout, y)); load_from({0, 16 n}) is tile n.
template <class R, int NT>
struct CBiasView {
    static_assert(std::is_same_v<R, uint4> || std::is_same_v<R, uint2>, "CBiasView: uint4 (C registers) or uint2 ({c, c8}) records");
    static constexpr DType Type = DType::F16;
    static constexpr mlbased_core::MatrixLayout Layout = mlbased_core::MatrixLayout::A;
    static constexpr bool UsesSharedMem = false;   // (generic loads: the records live in shared or global parameters)
    static constexpr bool HasOOBPolicy = false;
    using MMAType = FragA;
    using layout_t = mlbased_core::Layout<1, 16 * NT>;
    using coord_t = mlbased_core::IVec<2>;

    const R (*rec)[4];
    int t;

    DEVICE_HOST static constexpr int rank() { return 2; }
    DEVICE_HOST static constexpr mlbased_core::Access access() { return mlbased_core::Access::READ; }
    DEVICE_HOST static constexpr int extent(int i) { return layout_t::extent(i); }

    template <mlbased_core::CacheRd Policy = mlbased_core::CacheRd::CA, mlbased_core::SharedRd S = mlbased_core::SharedRd::Relaxed>
    DEVICE_HOST FragA load_from(const coord_t& c) const noexcept {
        FragA a;
#if defined(__CUDA_ARCH__)
        set_regs(a.reg[0], rec[c[1] / 16][t]);
#else   // (host fragments hold all 32 lanes: lane l reads the record of its quad position l & 3)
        for (int l = 0; l < 32; ++l) set_regs(a.reg[l], rec[c[1] / 16][l & 3]);
#endif
        return a;
    }

private:
    DEVICE_HOST static void set_regs(uint (&r)[4], const R& v) noexcept {
        if constexpr (std::is_same_v<R, uint4>) {
            r[0] = v.x; r[1] = v.y; r[2] = v.z; r[3] = v.w;
        } else {
            r[0] = v.x; r[1] = v.x; r[2] = v.y; r[3] = v.y;
        }
    }
};
template <class R, int NT>
DEVICE_HOST inline CBiasView<R, NT> cbias_view(const R (&rec)[NT][4], int t) { return CBiasView<R, NT>{rec, t}; }
// one n-tile's record rec[t] as a [1][16] C view
template <class R>
    requires(!std::is_array_v<R>)
DEVICE_HOST inline CBiasView<R, 1> cbias_view(const R (&rec)[4], int t) { return CBiasView<R, 1>{&rec, t}; }

// ---------------------------------------------------------------------------------------- device
#if defined(__CUDACC__)

__device__ __forceinline__ uint h2u(__half2 h) { return mlbased_core::bitcast<uint>(h); }
__device__ __forceinline__ __half2 u2h(uint u) { return mlbased_core::bitcast<__half2>(u); }

// ---- tensor-level forms of the window tiles (whole register tensors at the call sites, no per-fragment loops):
//   zeros<T>()            a cleared tensor (C operand of a product from zero)
//   pn_affine(pn, X)      per-channel fp16 affine X * s + b of a 16 x 32 window tile: pn[0] / pn[1] = scale / bias half2 of the
//                         lane's channel pairs, word 2 nn + (i >> 1) for column tile nn, register i
//   load_rows(row)        a 16 x 32 window tile from its rows (each lane's 16 B chunk of rows g, g + 8), the residual channel order
// Weight operands come from lane-bound ParamBuffer views (get_view_shared(lane) / get_view(lane)), transformed with slice / permute /
// flatten and fed to bmma or Tensor::load_from; C biases from cbias_view(rec, t) (y.load_from(...)); C-layout tiles become B operands
// through Tensor::transpose().
using WinT16 = mlbased_core::HTensorA<16, 16>;   // one head's score / P / O tile
template <class TT>
__device__ __forceinline__ TT zeros() {   // (literal zero registers)
    TT z;
#pragma unroll
    for (int i = 0; i < TT::NUM_MATRICES; ++i)
#pragma unroll
        for (int r = 0; r < 4; ++r) z.mma[0][i].reg[0][r] = 0u;
    return z;
}
__device__ __forceinline__ WinT32 pn_affine(const uint4 (&pn)[2], const WinT32& X) {
    const uint4 sv = pn[0], bv = pn[1];
    const uint ss[4] = {sv.x, sv.y, sv.z, sv.w}, bb[4] = {bv.x, bv.y, bv.z, bv.w};
    WinT32 N;
#pragma unroll
    for (int nn = 0; nn < 2; ++nn)
#pragma unroll
        for (int i = 0; i < 4; ++i)
            N.mma[0][nn].reg[0][i] = h2u(__hfma2(u2h(X.mma[0][nn].reg[0][i]), u2h(ss[2 * nn + (i >> 1)]), u2h(bb[2 * nn + (i >> 1)])));
    return N;
}
__device__ __forceinline__ uint f2h2(float x, float y) { return h2u(__floats2half2_rn(x, y)); }
// a 16 x 32 window tile from its rows in the residual channel order (the perm_ch K order of the window weights): lane (g, t) loads
// its 16 B chunk t (channels 8t .. 8t + 7) of rows g + 8 r, row(r) -> uint4; chunk word w is register 2 (w & 1) + r of column tile
// w >> 1 (one 16 B load per row, no data movement)
template <class RowLd>
__device__ __forceinline__ WinT32 load_rows(RowLd&& row) {
    WinT32 X;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const uint4 x = row(r);
        const uint w[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) X.mma[0][i >> 1].reg[0][2 * (i & 1) + r] = w[i];
    }
    return X;
}

#endif  // __CUDACC__

}  // namespace swin16
}  // namespace mlchest


// ================================================================================================ skf8

// Shared helpers for the FP8 skip-fusion kernels: clamps, the GELU approximation, tanh / softclamp, the fp16-pair unpack, PDL and the
// launch helper.
namespace mlchest {
namespace skf8 {

// ------------------------------------------------------------------------------------------- device side
__device__ __forceinline__ float clamp64(float x) { return fminf(64.f, fmaxf(-64.f, x)); }
__device__ __forceinline__ int clampi(int x, int lo, int hi) { return x < lo ? lo : (x > hi ? hi : x); }

__device__ __forceinline__ float gelu_ap(float x) {   // ref12: x*(0.5 + y*(61/148 - 3/37*|y|)), y = clamp(x,-2,2)
    const float y = fminf(2.f, fmaxf(-2.f, x));
    return __fmul_rn(x, __fadd_rn(0.5f, __fmul_rn(y, __fsub_rn(61.0f / 148.0f, __fmul_rn(3.0f / 37.0f, fabsf(y))))));
}
// tanh with ~1e-7 absolute error (no MUFU.TANH approximation): 1 - 2/(exp(2|x|)+1), sign restored.
__device__ __forceinline__ float tanh_acc(float x) {
    const float a = fabsf(x);
    const float t = 1.f - 2.f / (__expf(2.f * a) + 1.f);
    return copysignf(t, x);
}
__device__ __forceinline__ float softclamp_f(float x, float beta) {  // beta = |beta| + 1e-4 (folded on host)
    return beta * tanh_acc(clamp64(x) / beta);
}

__device__ __forceinline__ float2 h2f(uint32_t v) { return __half22float2(mlbased_core::bitcast<__half2>(v)); }

// PDL (no-ops when the kernel was not launched with programmatic stream serialization)
__device__ __forceinline__ void pdl_wait() { chainrt::Pdl::wait(); }
__device__ __forceinline__ void pdl_trigger() { chainrt::Pdl::trigger(); }

template <class Kern, class... Args>
inline cudaError_t launch_ex(Kern kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, bool pdl,
                             mlc::HostCache* hc, Args... args) {
    const chainrt::LaunchCfg lc(grid.x, block.x, static_cast<unsigned>(smem), stream, pdl);
    CUlaunchConfig cfg = lc.cfg;
    cfg.gridDimY = grid.y; cfg.gridDimZ = grid.z;
    cfg.blockDimY = block.y; cfg.blockDimZ = block.z;
    return mlc::launch_prepared(hc, cfg, kernel, args...);
}

}  // namespace skf8
}  // namespace mlchest



// ================================================================================================ blk: spec numerics

namespace mlchest {
namespace blk {

// ---- clamps (skip norms, encoders): poly (k, c) and smooth-sqrt (t^2) forms, HYBRID_SQRT.md op order; host = spec reference,
//      device = the deployed op order
__host__ __device__ inline float smin_poly(float v, float b, float k, float c) {
#ifdef __CUDA_ARCH__
    const float t = fmaxf(__fsub_rn(k, fabsf(__fsub_rn(v, b))), 0.f);
    return __fsub_rn(fminf(v, b), __fmul_rn(__fmul_rn(t, t), c));
#else
    const float t = std::fmax(k - std::fabs(v - b), 0.f);
    const float t2 = t * t;
    return std::fmin(v, b) - t2 * c;
#endif
}
__host__ __device__ inline float smax_poly(float v, float a, float k, float c) {
#ifdef __CUDA_ARCH__
    const float t = fmaxf(__fsub_rn(k, fabsf(__fsub_rn(v, a))), 0.f);
    return __fadd_rn(fmaxf(v, a), __fmul_rn(__fmul_rn(t, t), c));
#else
    const float t = std::fmax(k - std::fabs(v - a), 0.f);
    const float t2 = t * t;
    return std::fmax(v, a) + t2 * c;
#endif
}
inline float poly_c(float k) { return float(0.25 / double(k)); }
// smooth (sqrt) clamp: smin: d=v-b; q=d*d; q=q+t2; r=sqrt(q); s=v+b; y=s-r; y=0.5*y (smax: s+r); t2 = fp32(t*t) from the host;
// device sqrt = sqrt.approx.ftz.f32, host (spec / sanity) = correctly rounded
__host__ __device__ inline float sq_root(float q) {
#ifdef __CUDA_ARCH__
    return chainrt::sqrt_approx(q);
#else
    return std::sqrt(q);
#endif
}
__host__ __device__ inline float smin_sq(float v, float b, float t2) {
#ifdef __CUDA_ARCH__
    const float d = __fsub_rn(v, b), q = __fadd_rn(__fmul_rn(d, d), t2), r = sq_root(q), y = __fsub_rn(__fadd_rn(v, b), r);
    return __fmul_rn(0.5f, y);
#else
    volatile float d = v - b; volatile float dd = d * d; volatile float q = dd + t2; volatile float r = sq_root(q); volatile float s = v + b; volatile float y = s - r;
    return 0.5f * y;
#endif
}
__host__ __device__ inline float smax_sq(float v, float a, float t2) {
#ifdef __CUDA_ARCH__
    const float d = __fsub_rn(v, a), q = __fadd_rn(__fmul_rn(d, d), t2), r = sq_root(q), y = __fadd_rn(__fadd_rn(v, a), r);
    return __fmul_rn(0.5f, y);
#else
    volatile float d = v - a; volatile float dd = d * d; volatile float q = dd + t2; volatile float r = sq_root(q); volatile float s = v + a; volatile float y = s + r;
    return 0.5f * y;
#endif
}
__host__ __device__ inline float clamp_sq(float v, float lo, float hi, float tlo2, float thi2) { return smax_sq(smin_sq(v, hi, thi2), lo, tlo2); }
// 2 clamp_sq, exactly: smin_sq's 0.5 y is exact, so smax_sq's v -/+ a on it fold into one fma each (fma(0.5, y, -/+a) == rn(rn(0.5 y) -/+ a))
// and its final 0.5 is left to the caller (folded into the caller's scale: rn(0.5 y2 s) == rn(y2 rn(0.5 s)), 0.5 s exact)
__host__ __device__ inline float clamp_sq2(float v, float lo, float hi, float tlo2, float thi2) {
#ifdef __CUDA_ARCH__
    const float d = __fsub_rn(v, hi), q = __fadd_rn(__fmul_rn(d, d), thi2), r = sq_root(q), y = __fsub_rn(__fadd_rn(v, hi), r);
    const float d2 = __fmaf_rn(0.5f, y, -lo), q2 = __fadd_rn(__fmul_rn(d2, d2), tlo2), r2 = sq_root(q2);
    return __fadd_rn(__fmaf_rn(0.5f, y, lo), r2);
#else
    return 2.f * clamp_sq(v, lo, hi, tlo2, thi2);
#endif
}
__host__ __device__ inline float clamp_poly(float v, float lo, float hi, float klo, float khi, float clo, float chi) { return smax_poly(smin_poly(v, hi, khi, chi), lo, klo, clo); }

// ABI encoder of a chain hand-off tensor (PS1 / PS2): z = clamp(x * mul + add) in the code domain, stored rn16(z * scale[0]);
// smooth (sqrt clamp, knees t^2 in klo / khi; x * mul + add without fma) or poly (knees k, coefficients c; fma) form
template <int N>
struct AbiEncoder {
    mlbased_core::ParamBufferA<mlbased_core::DType::F32, N> mul, add, lo, hi, klo, khi, clo, chi;
    mlbased_core::ParamBufferA<mlbased_core::DType::F32, 4> scale;
#ifdef __CUDACC__
    template <bool SQRT>
    __device__ __forceinline__ float clamp(float x, int c) const;
    // the smooth form times 2 (clamp_sq2: the caller folds the 0.5 into its scale)
    __device__ __forceinline__ float clamp2(float x, int c) const;
#endif
};
#ifdef __CUDACC__
#define BLK_DEV __device__ __forceinline__
using FragA16 = mlbased_core::MMAMatrixA<mlbased_core::DType::F16>;
using FragB8 = mlbased_core::MMAMatrix<mlbased_core::DType::F8, mlbased_core::MatrixLayout::B>;
using FragC = mlbased_core::MMAMatrix<mlbased_core::DType::F16, mlbased_core::MatrixLayout::A>;   // fp16 accumulator

BLK_DEV __half2 tanh2(__half2 x) { return mlbased_core::bitcast<__half2>(chainrt::tanh_approx_h2(mlbased_core::bitcast<uint32_t>(x))); }
BLK_DEV uint16_t q2h(__half2 x) { return chainrt::e4m3x2_from_h2(mlbased_core::bitcast<uint32_t>(x)); }   // e4m3 pair of a half2
BLK_DEV uint16_t q2(float x, float y) { return chainrt::e4m3x2_from_f32(y, x); }                         // e4m3 pair, x -> low byte
BLK_DEV float clamp64(float x) { return fminf(64.f, fmaxf(-64.f, x)); }
BLK_DEV __half2 hclamp(__half2 x, float lim) {
    const __half2 l = __float2half2_rn(lim);
    return __hmin2(__hmax2(x, __hneg2(l)), l);
}
// floor((x + 0.5) r) for r = 1 / n: x / n for the row counts of one CTA (exact in fp32)
BLK_DEV int fdiv(int x, float r) { return __float2int_rd((float(x) + 0.5f) * r); }
// m16n8k16 f16 x f16 -> f32 accumulate in place: one n8 column block (b0, b1 = the lane's B registers of that block)
BLK_DEV void hmma(float (&d)[4], const FragA16& a, uint32_t b0, uint32_t b1) { mlbased_core::detail::hmma_f32(d, a, b0, b1); }
// fp16 accumulator -> fp32 running sums (element pairs of the registers), accumulator cleared
struct AccPairs { float f[8]; };
BLK_DEV void flush(AccPairs& a, FragC& c) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const __half2 h = mlbased_core::bitcast<__half2>(c.reg[0][r]);
        a.f[2 * r] += __low2float(h);
        a.f[2 * r + 1] += __high2float(h);
    }
    c.clear();
}
// half2 GEGLU of the K8 pw block: v * gelu_ap(g) on clamp64 operands, clamp64 (ref12 x(0.5 + y(61/148 - 3/37 |y|)), y = clamp2(g))
BLK_DEV __half2 geglu_h2(__half2 v, __half2 g) {
    const __half2 l2 = __float2half2_rn(2.f);
    const __half2 y = __hmin2(__hmax2(g, __hneg2(l2)), l2);
    const __half2 t = __hfma2(__habs2(y), __float2half2_rn(-3.0f / 37.0f), __float2half2_rn(61.0f / 148.0f));
    const __half2 ge = __hmul2(g, __hfma2(y, t, __float2half2_rn(0.5f)));
    return hclamp(__hmul2(v, ge), 64.f);
}
// per-channel f32 constant vectors (ParamBufferA<F32, N>, read through their TensorView): element, pair, read-only path, and the
// lane's column pairs of a 16 x 16 accumulator fragment
template <class PB>
BLK_DEV float vec_at(const PB& v, int i) { return v.get_view_rd().template load_vec<float>({i}); }
template <class PB>
BLK_DEV float2 vec_pair(const PB& v, int i) { return v.get_view_rd().template load_vec<float2>({i}); }
template <class PB>
BLK_DEV float4 vec_quad(const PB& v, int i) { return v.get_view_rd().template load_vec<float4>({i}); }
template <class PB>
BLK_DEV float vec_ldg(const PB& v, int i) { return v.get_view_rd().load_with({i}, mlbased_core::view_ld::ReadOnly<float>{}); }
template <class PB>
BLK_DEV float2 vec_pair_ldg(const PB& v, int i) { return v.get_view_rd().load_with({i}, mlbased_core::view_ld::ReadOnly<float2>{}); }
template <class PB>
BLK_DEV mlbased_core::FragColPairs<float2> frag_cols(const PB& v, int col0, int lane) {
    mlbased_core::FragColPairs<float2> c;
    const int col = col0 + FragC::lane_col(lane, 0);
    c.v[0] = vec_pair(v, col);
    c.v[1] = vec_pair(v, col + 8);
    return c;
}
// skip-norm clamp of x * a + b: smooth (sqrt, x*a + b without fma) or poly form (fma)
template <bool SQRT>
BLK_DEV float norm_clamp(float x, float a, float b, float lo, float hi, float kl, float kh, float cl, float ch) {
    if constexpr (SQRT) return clamp_sq(__fadd_rn(__fmul_rn(x, a), b), lo, hi, kl, kh);
    else return clamp_poly(fmaf(x, a, b), lo, hi, kl, kh, cl, ch);
}
// the constants of one channel pair (scale, bias, bounds, knees, poly coefficients), loaded once per thread
struct NormClampPair {
    float2 sc, bi, lo, hi, kl, kh, cl, ch;
    template <bool SQRT>
    BLK_DEV __half2 apply(float2 x) const {
        return __floats2half2_rn(norm_clamp<SQRT>(x.x, sc.x, bi.x, lo.x, hi.x, kl.x, kh.x, cl.x, ch.x),
                                 norm_clamp<SQRT>(x.y, sc.y, bi.y, lo.y, hi.y, kl.y, kh.y, cl.y, ch.y));
    }
};
// poly encode clamp in the FFMA op order (PS2 contract form): smax(smin(d, hi; khi, chi), lo; klo, clo)
BLK_DEV float encode_poly(float d, float lo, float hi, float klo, float khi, float clo, float chi) {
    const float t = fmaxf(__fsub_rn(khi, fabsf(__fsub_rn(d, hi))), 0.f);
    const float s = __fmaf_rn(-__fmul_rn(t, chi), t, fminf(d, hi));
    const float t2 = fmaxf(__fsub_rn(klo, fabsf(__fsub_rn(s, lo))), 0.f);
    return __fmaf_rn(__fmul_rn(t2, clo), t2, fmaxf(s, lo));
}
template <int N>
template <bool SQRT>
BLK_DEV float AbiEncoder<N>::clamp(float x, int c) const {
    if constexpr (SQRT) return clamp_sq(__fadd_rn(__fmul_rn(x, vec_at(mul, c)), vec_at(add, c)), vec_at(lo, c), vec_at(hi, c), vec_at(klo, c), vec_at(khi, c));
    else return encode_poly(__fmaf_rn(x, vec_at(mul, c), vec_at(add, c)), vec_at(lo, c), vec_at(hi, c), vec_at(klo, c), vec_at(khi, c), vec_at(clo, c), vec_at(chi, c));
}
template <int N>
BLK_DEV float AbiEncoder<N>::clamp2(float x, int c) const {
    return clamp_sq2(__fadd_rn(__fmul_rn(x, vec_at(mul, c)), vec_at(add, c)), vec_at(lo, c), vec_at(hi, c), vec_at(klo, c), vec_at(khi, c));
}
// fp32 fragment-column pairs -> half2 (times mul)
BLK_DEV mlbased_core::FragColPairs<__half2> cols_h2(const mlbased_core::FragColPairs<float2>& f, float mul) {
    mlbased_core::FragColPairs<__half2> h;
    h.v[0] = __floats2half2_rn(f.v[0].x * mul, f.v[0].y * mul);
    h.v[1] = __floats2half2_rn(f.v[1].x * mul, f.v[1].y * mul);
    return h;
}

// ---- conv-GEGLU up block of the decoder up stages (K78 K7, G4 K9): FP16 Q-ops on m16n8k16 HMMAs, f32 accumulate
// tap-group / tap MMA: c[t] += sum_u A_u B[u][t] for the n8 tiles t in [t0, t1); A_u = the 16 rows at (row0, col0) of view_of(u)
// (a row view whose row map applies sub-step / tap u: tap shifts, sample-edge replicate); B[u][t] = the lane's (b0, b1)
template <int U, int NT, class ViewOf>
BLK_DEV void tap_mma(ViewOf view_of, int row0, int col0, int lane, const uint2 (&b)[U][NT], float (&c)[NT][4], int t0 = 0, int t1 = NT) {
    ML_UNROLL for (int u = 0; u < U; ++u) {
        const auto a = view_of(u).load_from(row0, col0, lane);
        ML_UNROLL for (int t = 0; t < NT; ++t) if (t >= t0 && t < t1) hmma(c[t], a, b[u][t].x, b[u][t].y);
    }
}
// cg_geglu_pw element: softclamp(c64(v) * gelu_ap(c64(g)), beta)
BLK_DEV float geglu_softclamp_f32(float v, float g, float beta) {
    return skf8::softclamp_f(__fmul_rn(clamp64(v), skf8::gelu_ap(clamp64(g))), beta);
}
// hard-clamped norm -> e4m3 pair: q(clamp(fma(x, s, b), lo, hi)) per channel
BLK_DEV uint16_t norm_q2(float2 x, float2 s, float2 b, float2 lo, float2 hi) {
    return q2(fmaxf(fminf(fmaf(x.x, s.x, b.x), hi.x), lo.x), fmaxf(fminf(fmaf(x.y, s.y, b.y), hi.y), lo.y));
}

// ---- FP8 BlockDense swin block (norm folded on the host into the e4m3 window codes): BlockDense -> pw GEGLU MLP -> out_pw + residual.
//      Operands are shared-memory row views (RowMappedView: N window, D / O e4m3 rows, Y fp16 rows) and ParamSharedViews of the
//      staged weights; 16-row M tiles, one 16-column N tile per call.
using Cols = mlbased_core::FragColPairs<float2>;
// store f(r) (the lane's element pair of accumulator register r) of the 16 x 16 tile at (row0, col0) of a row view
template <class U, class View, class F>
BLK_DEV void store_frag(const View& v, int row0, int col0, int lane, F f) {
    ML_UNROLL for (int r = 0; r < 4; ++r) v.template store_elems<U>(row0 + FragC::lane_row(lane, r), col0 + FragC::lane_col(lane, r), f(r));
}
// dequantised fp32 pair of fp16 accumulator register r: acc * s + b (per output column)
BLK_DEV float2 dequant(const FragC& c, int r, const Cols& s, const Cols& b) {
    const float2 f = __half22float2(mlbased_core::bitcast<__half2>(c.reg[0][r]));
    return make_float2(fmaf(f.x, s.pair(r).x, b.pair(r).x), fmaf(f.y, s.pair(r).y, b.pair(r).y));
}
// BlockDense of M tiles a (and b: TWO) over KP tap-pair steps: the N window view maps logical rows to window rows, K folded over
// rows (lanes 16-31 the next tap); B fragments of column tile g streamed from the staged weights one step ahead
template <int KP, bool TWO, class NView, class WView>
BLK_DEV void bd_steps(const NView& nw, const WView& wv, int ma, int mb, int g, int lane, FragC& ca, FragC& cb) {
    const int ba = nw.kfold_row(16 * ma, lane), bb = TWO ? nw.kfold_row(16 * mb, lane) : ba;
    ca.clear();
    if (TWO) cb.clear();
    FragB8 b0 = wv.load_from_lane({0, 16 * g}, lane);
    ML_UNROLL for (int p = 0; p < KP; ++p) {
        FragB8 bn = b0;
        if (p + 1 < KP) bn = wv.load_from_lane({32 * (p + 1), 16 * g}, lane);
        ca = mlbased_core::mma(nw.load_kfold(ba + 2 * p, 16 * g), b0, ca);
        if (TWO) cb = mlbased_core::mma(nw.load_kfold(bb + 2 * p, 16 * g), b0, cb);
        b0 = bn;
    }
}
// GEGLU MLP epilogue: o = softclamp(geglu(clamp64(v), clamp64(g))) = tanh(pr / beta) * beta (ib = 1 / beta, bo = beta)
BLK_DEV __half2 geglu_softclamp(float2 v, float2 g, __half2 ib, __half2 bo) {
    const __half2 pr = geglu_h2(hclamp(__floats2half2_rn(v.x, v.y), 64.f), hclamp(__floats2half2_rn(g.x, g.y), 64.f));
    return __hmul2(tanh2(__hmul2(pr, ib)), bo);
}
// pw GEGLU MLP epilogue of tile mt, n-tile k: O = e4m3(geglu_softclamp(dequant(value), dequant(gate)))
template <class View>
BLK_DEV void pw_geglu_epi(const View& o, int mt, int k, int lane, const FragC& cv, const FragC& cg, const Cols& vs, const Cols& vb,
                          const Cols& gs, const Cols& gb, const mlbased_core::FragColPairs<__half2>& ib, const mlbased_core::FragColPairs<__half2>& bo) {
    store_frag<uint16_t>(o, 16 * mt, 16 * k, lane, [&](int r) {
        return q2h(geglu_softclamp(dequant(cv, r, vs, vb), dequant(cg, r, gs, gb), ib.pair(r), bo.pair(r)));
    });
}
// out_pw + residual epilogue: Y = clamp64(hadd2(x, clamp64(rn16(fma(acc, s, b))))) (acc flushed to fp32 first)
template <class View>
BLK_DEV void out_residual_epi(const View& y, int mt, int k, int lane, const FragC& c, const Cols& s, const Cols& b, const __half2 (&x)[4]) {
    AccPairs a{};
    FragC cc = c;
    flush(a, cc);
    store_frag<__half2>(y, 16 * mt, 16 * k, lane, [&](int e) {
        const float y0 = fmaf(a.f[2 * e], s.pair(e).x, b.pair(e).x), y1 = fmaf(a.f[2 * e + 1], s.pair(e).y, b.pair(e).y);
        return hclamp(__hadd2(x[e], hclamp(__floats2half2_rn(y0, y1), 64.f)), 64.f);
    });
}
// fragment rows stored as 4 consecutive channels per lane (a TensorView write view [rows][channels]): lane pairs (2i, 2i + 1)
// exchange their column halves (code[r] = the lane's pair of register r)
template <class View>
BLK_DEV void store_quads(const View& v, int row0, int col0, int lane, const uint32_t (&code)[4]) {
    const bool ev = (lane & 1) == 0;
    ML_UNROLL for (int r = 0; r < 2; ++r) {
        const uint32_t a = code[r], b = code[2 + r];
        const uint32_t rc = __shfl_xor_sync(0xffffffffu, ev ? b : a, 1);
        const int m = row0 + FragC::lane_row(lane, r);
        const int c = col0 + (ev ? FragC::lane_col(lane, 0) : FragC::lane_col(lane ^ 1, 2));
        v.template store_vec<uint2>({m, c}, ev ? make_uint2(a, rc) : make_uint2(rc, b));   // the view's write policy masks the rows
    }
}
#endif  // __CUDACC__

}  // namespace blk
}  // namespace mlchest

namespace mlchest {
namespace blk {
#if defined(__CUDACC__)
// the rows of two samples whose rows are not adjacent in one row-indexed view (G4: the two entries of a pair item): rows below split
// come from view a, the others from view b at row - shift; each view's out-of-bounds policy acts at its own edges (a sample's
// replicate rows)
template <class View>
struct SplitRows {
    View a, b;
    int split, shift;
    template <class Ld>
    __device__ __forceinline__ auto load_with(const mlbased_core::IVec<3>& c, Ld ld) const {
        if (c[0] < split) return a.load_with(c, ld);
        mlbased_core::IVec<3> d = c;
        d[0] -= shift;
        return b.load_with(d, ld);
    }
};
#endif
}  // namespace blk
}  // namespace mlchest

#endif  // CUPHY_ML_CHEST_MODEL_CHAIN_CHAIN_BLOCKS_CUH
