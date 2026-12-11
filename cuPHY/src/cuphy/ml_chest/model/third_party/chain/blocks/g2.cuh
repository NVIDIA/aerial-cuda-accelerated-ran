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

#ifndef CUPHY_ML_CHEST_MODEL_CHAIN_BLOCKS_G2_CUH
#define CUPHY_ML_CHEST_MODEL_CHAIN_BLOCKS_G2_CUH

// G2 layer blocks (kernels/g2.cuh: K3 enc2, K4 bottleneck, K5 skip, K6 dec0):
//   f8c            FP8 m16n8k32 core (fragment loads, accumulate, quantise)
//   weight stream  cp.async.bulk weight ring with full / empty mbarriers
//   layouts        the per-kernel shared-memory layouts of the whole-sample (g2) and split (g2split) modes
//   context        the per-CTA context, then the K3 / K6 swin, K4 bottleneck and K5 skip blocks.
#include "chain_blocks.cuh"

// ================================================================================================ G2 blocks: FP8 core
// G2 FP8 operand / numerics layer shared by every G2 block (whole-sample and split modes):
//  * f8c: e4m3 Q-op loader and core true-FP8 B-tile packing (host); B operands of weight-stream slots as QParamSharedViewB
//    views, fragment-native e4m3 A buffers (MMAAlignedView F8 A), m16n16 accumulator epilogue indexing, PDL / bulk-copy shims
//  * hcc: HC numerics (hard affine guards, fp32 softmax row sums, coherent predecessor loads)
//  * g2blk: fragment types, fp16-chain / fp32 accumulators of the m16n8k32 GEMMs (Acc8 / mac), e4m3 codecs, GeGLU / softclamp
//    activations and the e4m3 code-row views shared by the layer blocks



namespace mlchest {
namespace f8c {

using namespace mlbased_core;

using QTile = ParamBufferB<DType::F8, 32, 16>;   // one K32 x N16 e4m3 B tile (core native true-FP8 layout)

// ------------------------------------------------------------------------------------------------ host
inline float e4m3_val(uint8_t c) {               // exact OCP E4M3FN decode (bias 7, no inf, 0x7f/0xff NaN)
    const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
    float v;
    if (e == 15 && m == 7) v = NAN;
    else if (e == 0) v = std::ldexp(static_cast<float>(m), -9);
    else v = std::ldexp(1.0f + m / 8.0f, e - 7);
    return s ? -v : v;
}

struct Qop {                                      // one GEMM Q-op from fixtures_fp8/params
    const uint8_t* q = nullptr;                   // codes, PyTorch weight order [O][I] (1x1 conv [O][I][1][1])
    const float* ws = nullptr;                    // per-output-channel weight scale
    const float* bias = nullptr;                  // may be null (to_qkv)
    float sa = 1.f;                               // power-of-two activation scale
    int O = 0, I = 0;
    float w(int o, int i) const { return e4m3_val(q[static_cast<size_t>(o) * I + i]); }
    float scale(int o) const { return sa * ws[o]; }
};
/**
 * Load the parameter views and scales for one quantized GEMM operation.
 * @param[in] P Parameter blob that must outlive the returned non-owning views.
 * @param[in] pfx Tensor-name prefix of the operation.
 * @param[in] has_bias Whether to load a bias tensor; false leaves the bias pointer null.
 * @return Weight codes, dimensions, scales and optional bias for the operation.
 * @throws ParameterError If a required tensor is absent or has the wrong storage type.
 */
inline Qop load_qop(const Blob& P, const std::string& pfx, bool has_bias = true) {
    Qop r;
    const Tensor& t = P.at(pfx + ".weight_q");
    r.q = t.u.data();
    r.O = t.shape[0];
    r.I = t.shape[1];
    r.ws = P.f32(pfx + ".weight_scale");
    r.sa = P.f32(pfx + ".act_scale")[0];
    r.bias = has_bias ? P.f32(pfx + ".bias") : nullptr;
    return r;
}
// Pack one tile: element (k, n) = code value load(k, n) (an exact e4m3 value; the host converter round-trips it exactly).
template <typename Load>
inline void pack_qtile(QTile& dst, Load load) {
    auto view = dst.get_view_wr();
    copy_param_b_tiles_true_fp8_from_logical_loader<32, 16>(
        [&](int k0, int n0, const auto& tile) { view.template store_to<CacheWr::CG>({k0, n0}, tile); }, load);
}

// ------------------------------------------------------------------------------------------------ device
__device__ __forceinline__ float2 h2f(uint z) { return __half22float2(bitcast<half2>(z)); }
__device__ __forceinline__ uint f2h(float a, float b) { return bitcast<uint>(__floats2half2_rn(a, b)); }
// two fp32 -> two e4m3 (RN-even, saturating), low byte = a
__device__ __forceinline__ unsigned short f2q2(float a, float b) {
    unsigned short r;
    r = chainrt::e4m3x2_from_f32(b, a);
    return r;
}
// four fp16 (two half2 words) * power-of-two scale (exact in fp16; overflow -> inf -> satfinite 448, same as fp32) -> 4 e4m3
__device__ __forceinline__ uint h4_scale_q4(uint lo, uint hi, half2 inv) {
    const uint a = bitcast<uint>(__hmul2(bitcast<half2>(lo), inv)), b = bitcast<uint>(__hmul2(bitcast<half2>(hi), inv));
    return _cvt_hx4_e4m3x4(a, b);
}
__device__ __forceinline__ uint pack_q4(unsigned short lo, unsigned short hi) { return uint(lo) | (uint(hi) << 16); }

__device__ __forceinline__ float gelu1(float x) {
    const float y = fminf(2.f, fmaxf(-2.f, x));
    return x * (0.5f + y * (61.0f / 148.0f - 3.0f / 37.0f * fabsf(y)));
}

__device__ __forceinline__ uint hadd2u(uint a, uint b) { return bitcast<uint>(__hadd2(bitcast<half2>(a), bitcast<half2>(b))); }

// PDL (no-ops when the grid was not launched with programmatic stream serialization)
__device__ __forceinline__ void pdl_wait() { chainrt::Pdl::wait(); }
__device__ __forceinline__ void pdl_trigger() { chainrt::Pdl::trigger(); }


// B operand of a weight-stream slot (or any shared buffer of 512 B e4m3 B tiles) as a core tile-layout view: QParamSharedViewB with the
// slot's logical extents (outer dims..., K, N), tiles stored tile-row-major (no swizzle, one 16 B load per lane and tile).
// load_from(coord) at a tile origin returns the MMAMatrixB<F8> fragment of that tile.
// 512 B e4m3 B tiles as rows (weight-ring slots, the weight stream): row t = tile t
using Tiles = RowMappedView<DType::F8, RowIdentity, RowSwizzle::None, 512>;
// a packed byte stream in global memory (row = byte: entry sources at table byte offsets)
using StreamBytes = RowMappedView<DType::F8, RowIdentity, RowSwizzle::None, 1>;
// the tiles from tile t of a tile-row view as a QParamSharedViewB of the given extents
template <int... E>
__device__ __forceinline__ QParamSharedViewB<E...> qb_view(const Tiles& t, int k = 0) { return QParamSharedViewB<E...>(ViewPtr{t.data(k)}); }
// view load with SharedRd::Relaxed (a plain 16 B load the compiler schedules freely, like the hand-written uint4 fragment loads it
// replaces; ordering against the ring comes from the mbarrier wait / release asm around it)
template <typename View>
__device__ __forceinline__ typename View::MMAType ldv(const View& v, const typename View::coord_t& c) {
    return v.template load_from<CacheRd::CA, SharedRd::Relaxed>(c);
}
// a read view whose MMA loads are SharedRd::Relaxed (Tensor::load_from issues the view's default, ordered shared loads)
template <typename View>
struct RelaxedRd : View {
    __device__ __forceinline__ explicit RelaxedRd(const View& v) : View(v) {}
    template <CacheRd Policy = CacheRd::CA>
    __device__ __forceinline__ typename View::MMAType load_from(const typename View::coord_t& c) const {
        return View::template load_from<Policy, SharedRd::Relaxed>(c);
    }
};
// tensor T loaded from a (transformed) view by relaxed loads
template <typename T, typename View>
__device__ __forceinline__ T ld_tensor(const View& v) {
    T t;
    t.load_from(RelaxedRd<View>(v));
    return t;
}
// B operand views of the 512 B tiles of a slot (or tile array) from tile t:
//   qb_k64: K64 x N16 of tiles t (k 0..31), t + 8 (k 32..63)   (the two k-steps of an n16 panel in an 8-panel entry)
//   qb_n:   K32 x N16n of the n consecutive tiles t.. (n16 panels side by side)
__device__ __forceinline__ auto qb_k64(const Tiles& s, int t) {
    return qb_view<2, 8, 32, 16>(s, t).template slice<2, 1, 32, 16>().template flatten<0, 2>();
}
template <int N>
__device__ __forceinline__ auto qb_n(const Tiles& s, int t) {
    return qb_view<N, 32, 16>(s, t).template slice<N, 32, 16>().template permute<1, 0, 2>().template flatten<1, 2>();
}
// B tensor (K32 x N16 e4m3, one 512 B tile) of tile k of a tile-row view
template <typename QB>
__device__ __forceinline__ QB load_qb(const Tiles& t, int k) {
    return ld_tensor<QB>(qb_view<32, 16>(t, k));
}

// Fragment-native e4m3 A buffer [rows][K]: [rows/16][K/32] tiles of 512 B, each in core MMAMatrixA<F8> storage order
// (lane L: 16 B = regs a0..a3; a0 = row L/4, k 4(L%4)..+3; a1 = row+8; a2 = k+16; a3 = row+8, k+16).
DEVICE_HOST constexpr int qa_off(int K, int r, int k) {
    return ((r >> 4) * (K >> 5) + (k >> 5)) * 512 + (((r & 7) << 2) + ((k & 15) >> 2)) * 16 + (((r >> 3) & 1) + ((k >> 4) & 1) * 2) * 4 + (k & 3);
}

// The same fragment-native buffer as core tile-layout views: MMAAlignedView F8 A over shared memory, rank 2 [rows][K] (rows at run
// time, no OOB policy), 16x32 tiles of 512 B tile-row-major = exactly the qa_off bytes (host-checked). Read view: MMA A loads,
// load_from({16 mt, 32 kt}). Write view: store_packed_to({r, k}, w) (codes k..k+3, = st_qa4), store_elems_to<uint16_t>({r, k}, v)
// (codes k, k+1, = st_qa2), and the accumulator-fragment cursor frag_c_base({r0, n0}, lane) + frag_c_byte(i) / store_at_byte
// (= qa_base + qa_roff / st_u16) for the m16n16 epilogues; all unsigned closed-form addressing (same cost as the hand forms).
using QABufRd = MMAAlignedViewARd<DType::F8, 2, DefaultOutOfBoundsPoliciesRd<2>::type, InterleaveAxis::Rows, true>;
template <int K>
__device__ __forceinline__ QABufRd qa_rd(const void* buf, int rows) {
    return QABufRd(ViewPtr{const_cast<void*>(buf)}, {rows, K});
}
using QABufWr = MMAAlignedViewAWr<DType::F8, 2, DefaultOutOfBoundsPoliciesWr<2>::type, InterleaveAxis::Rows, true>;
template <int K>
__device__ __forceinline__ QABufWr qa_wr(void* buf, int rows) {
    return QABufWr(ViewPtr{buf}, {rows, K});
}
// A tensor (M16 x K of QA, e4m3) of m-tile mt from k-tile kt (k 32 kt..) of a fragment-native buffer view
template <typename QA>
__device__ __forceinline__ QA load_qa(const QABufRd& v, int mt, int kt) {
    return ld_tensor<QA>(v.template slice<16, QA::extent(QA::rank() - 1)>({16 * mt, 32 * kt}));
}

// Per-lane epilogue operands of an m16n16 fp16 accumulator fragment (lane columns c = 2(lane%4) (+1) and c + 8 (+1)): core
// FragColPairs, loaded once into registers (no smem loads inside the epilogue maps, which would be serialised behind the epilogue's
// own smem stores).  SB2: {scale(c), bias(c), scale(c+1), bias(c+1)} of {scale, bias} vectors; S2x2: plain scales.  pair(i) = the
// columns of accumulator register i.
using SB2 = FragColPairs<float4>;
using S2x2 = FragColPairs<float2>;
__device__ __forceinline__ SB2 load_sb(const float2* vec, int n0, int lane) { return SB2(vec, n0, lane); }
__device__ __forceinline__ S2x2 load_s(const float* vec, int n0, int lane) { return S2x2(vec, n0, lane); }

// Register-indexed epilogue helpers for an m16n16 fp16 accumulator fragment (core MMAMatrixA<F16> storage, verified on host):
// reg i holds (row g + 8(i&1), cols c, c+1 with c = 2t + 8(i>>1)), g = lane/4, t = lane%4.  Addresses = per-lane base
// (computed once) + compile-time register offset, so the epilogues carry no per-element index math.
template <typename T>
__device__ __forceinline__ uint& freg(T& t, int i) { return t.mma[0][0].reg[0][i]; }
template <typename T>
__device__ __forceinline__ uint freg(const T& t, int i) { return t.mma[0][0].reg[0][i]; }
__device__ __forceinline__ int frow(int lane, int i) { return (lane >> 2) + 8 * (i & 1); }
__device__ __forceinline__ int fcol(int lane, int i) { return 2 * (lane & 3) + 8 * (i >> 1); }

}  // namespace f8c

namespace hcc {

using namespace mlbased_core;

// {alpha, beta, lo, hi} of one channel
__device__ __forceinline__ float hguard(float v, const float4& g) { return fmaxf(fminf(fmaf(g.x, v, g.y), g.w), g.z); }

// Per-lane guard constants of an m16n16 fragment's columns: c = n0 + 2(lane%4) + 8(i>>1) (+1)
struct G4 {
    float4 c[4];   // [0] col c, [1] col c+1, [2] col c+8, [3] col c+9
    __device__ __forceinline__ const float4& lo(int i) const { return c[(i >> 1) * 2]; }
    __device__ __forceinline__ const float4& hi(int i) const { return c[(i >> 1) * 2 + 1]; }
};
__device__ __forceinline__ G4 load_g4(const float4* vec, int n0, int lane) {
    const int c = n0 + 2 * (lane & 3);
    return G4{{vec[c], vec[c + 1], vec[c + 8], vec[c + 9]}};
}

// fp32 row sums of fp16 exp fragments (m16n16 core accumulator layout: reg i = row g + 8(i&1), cols 2t + 8(i>>1) (+1)).
// Returns {sum(row g), sum(row g + 8)} replicated over the 4 lanes of the row quad.
__device__ __forceinline__ float2 rowsum_f32(uint e0, uint e1, uint e2, uint e3) {
    const float2 a = f8c::h2f(e0), b = f8c::h2f(e2), c = f8c::h2f(e1), d = f8c::h2f(e3);
    float lo = a.x + a.y + b.x + b.y, hi = c.x + c.y + d.x + d.y;
    lo += __shfl_xor_sync(0xffffffffu, lo, 1);
    hi += __shfl_xor_sync(0xffffffffu, hi, 1);
    lo += __shfl_xor_sync(0xffffffffu, lo, 2);
    hi += __shfl_xor_sync(0xffffffffu, hi, 2);
    return make_float2(lo, hi);
}
// two score tiles of the same query rows (keys 0..15, 16..31): per-lane sum of tile 0 then tile 1, then the shuffles
template <typename T>
__device__ __forceinline__ float2 rowsum2_f32(T& e0, T& e1) {
    const float2 a = f8c::h2f(f8c::freg(e0, 0)), b = f8c::h2f(f8c::freg(e0, 2)), c = f8c::h2f(f8c::freg(e0, 1)), d = f8c::h2f(f8c::freg(e0, 3));
    const float2 a1 = f8c::h2f(f8c::freg(e1, 0)), b1 = f8c::h2f(f8c::freg(e1, 2)), c1 = f8c::h2f(f8c::freg(e1, 1)), d1 = f8c::h2f(f8c::freg(e1, 3));
    float lo = (a.x + a.y + b.x + b.y) + (a1.x + a1.y + b1.x + b1.y), hi = (c.x + c.y + d.x + d.y) + (c1.x + c1.y + d1.x + d1.y);
    lo += __shfl_xor_sync(0xffffffffu, lo, 1);
    hi += __shfl_xor_sync(0xffffffffu, hi, 1);
    lo += __shfl_xor_sync(0xffffffffu, lo, 2);
    hi += __shfl_xor_sync(0xffffffffu, hi, 2);
    return make_float2(lo, hi);
}
__device__ __forceinline__ float2 rowinv_f32(float2 s) {
    return make_float2(__frcp_rn(fmaxf(s.x, 6.2e-5f)), __frcp_rn(fmaxf(s.y, 6.2e-5f)));
}
// correctly rounded 1 / x for a normal x with biased exponent 1 .. 252: the MUFU.RCP + one Newton step fast path of __frcp_rn without
// its range check / slow-path call (bit-identical there)
__device__ __forceinline__ float rcp_rn_normal(float x) {
    const float r0 = chainrt::rcp_approx(x);
    return __fmaf_rn(r0, -__fmaf_rn(x, r0, -1.f), r0);
}
// 1 / row sum: FR = the fast form (the clamped fp32 sums of fp16 exps are in [6.2e-5, 2^125], where rcp_rn_normal == __frcp_rn)
template <bool FR>
__device__ __forceinline__ float2 rowinv_f32_sel(float2 s) {
    if constexpr (FR) return make_float2(rcp_rn_normal(fmaxf(s.x, 6.2e-5f)), rcp_rn_normal(fmaxf(s.y, 6.2e-5f)));
    else return rowinv_f32(s);
}
// p = RN16(e * inv) for one fragment register (row selected by i & 1)
__device__ __forceinline__ uint pnorm(uint e, float inv) {
    const float2 f = f8c::h2f(e);
    return f8c::f2h(f.x * inv, f.y * inv);
}


// host: per-channel {alpha, beta, lo, hi} of a hard swin guard (alpha/beta default 1/0)
inline void pack_hguard(const Blob& P, const std::string& blk, const char* which, float4* dst, int C) {
    const std::string p = blk + "hc_" + which + "_";
    const float* lo = P.f32(p + "lo");
    const float* hi = P.f32(p + "hi");
    const float* al = P.has(p + "alpha") ? P.f32(p + "alpha") : nullptr;
    const float* be = P.has(p + "beta") ? P.f32(p + "beta") : nullptr;
    for (int c = 0; c < C; ++c) dst[c] = make_float4(al ? al[c] : 1.f, be ? be[c] : 0.f, lo[c], hi[c]);
}

}  // namespace hcc

namespace g2blk {

using namespace mlbased_core;

// ------------------------------------------------------------------------------------------------ fragments
// 16 consumer warps; FP8 panel GEMM operands (core QTensor fragments of one warp) and the fp16 m16n16 accumulator
using WS = Kernel<16>::WarpSplit<16, 1, 1, 1>;
using QA = WS::QTensorA<16, 1, 16, 32>;
using QB = WS::QTensorB<16, 1, 32, 16>;
using O16 = WS::HTensorA<16, 1, 16, 16>;
// multi-tile operands: K64 / K96 A, K64 B (two k-steps), N32 / N48 B (n16 panels side by side) and their N32 / N48 accumulators
using QAk64 = WS::QTensorA<16, 1, 16, 64>;
using QAk96 = WS::QTensorA<16, 1, 16, 96>;
using QBk64 = WS::QTensorB<16, 1, 64, 16>;
using QBn32 = WS::QTensorB<16, 1, 32, 32>;
using QBn48 = WS::QTensorB<16, 1, 32, 48>;
using O32 = WS::HTensorA<16, 1, 16, 32>;
using O48 = WS::HTensorA<16, 1, 16, 48>;
// n16 panel P of an N32 / N48 accumulator or B tensor
template <int P, class T>
__device__ __forceinline__ auto panel(const T& t) {
    return t.template slice<16, 1, T::extent(2), 16>({0, 0, 0, 16 * P});
}
// raw m16n8k32 e4m3 fragments (K4 / K5 GEMMs) and their fp16 accumulator
using FragA8 = MMAMatrixA<DType::F8>;
using FragB8 = MMAMatrixB<DType::F8>;
using FragC = MMAMatrixA<DType::F16>;
using Tiles = f8c::Tiles;   // weight-ring slots as 512 B tile rows
// global fp16 activations as rows: S1 / PS1 [rows][64], G2-level rows [rows][128] (debug dumps), the G2-level S1 input [rows][256]
using S1Rows = RowMappedView<DType::F16, RowIdentity, RowSwizzle::None, 128>;
using G2Rows = RowMappedView<DType::F16, RowIdentity, RowSwizzle::None, 256>;
using G2InRows = RowMappedView<DType::F16, RowIdentity, RowSwizzle::None, 512>;
using StreamBytes = f8c::StreamBytes;

// Accumulator: an fp16 Tensor-Core chain c (C += A*B over the K32 steps), flushed once at the end into fp32 f
// (f = 0 + f32(c)): one exact fp16 -> fp32 conversion per tile.
struct Acc8 {
    float f[8];
    FragC c[1];
};
__device__ __forceinline__ void acc_zero(Acc8& a) {
#pragma unroll
    for (int i = 0; i < 8; ++i) a.f[i] = 0.f;
    a.c[0].clear();
}
__device__ __forceinline__ void acc_flush(Acc8& acc) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float2 f = __half22float2(mlbased_core::bitcast<__half2>(acc.c[0].reg[0][r]));
        acc.f[2 * r] += f.x;
        acc.f[2 * r + 1] += f.y;
    }
}
// K32 step k of nk (compile-time after unrolling), flush after the last step
__device__ __forceinline__ void mac(Acc8& acc, const FragA8& a, const FragB8& b, int k, int nk) {
    acc.c[0] = mlbased_core::mma(a, b, acc.c[0]);
    if (k == nk - 1) acc_flush(acc);
}
// fp16 chain c += into fp32 v[8] (K5 chains flushed every 9 k-steps)
__device__ __forceinline__ void flush(float* v, const FragC& c) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(mlbased_core::bitcast<__half2>(c.reg[0][i]));
        v[2 * i] += f.x;
        v[2 * i + 1] += f.y;
    }
}

// ------------------------------------------------------------------------------------------------ e4m3 codecs
__device__ __forceinline__ uint16_t q2(float x0, float x1) {   // RN-even saturating e4m3 pair, x0 -> low byte
    uint16_t r;
    r = chainrt::e4m3x2_from_f32(x1, x0);
    return r;
}
__device__ __forceinline__ uint32_t cvt4(float a, float b, float c, float d) {
    return _cvt_fx4_e4m3x4(make_uint4(__float_as_uint(a), __float_as_uint(b), __float_as_uint(c), __float_as_uint(d)));
}
__device__ __forceinline__ uint16_t h2_q2(uint h, uint isa) {   // e4m3(fp16 pair * 2^k), low byte = .x
    return (uint16_t)_cvt_hx4_e4m3x4(bitcast<uint32_t>(__hmul2(bitcast<__half2>(h), bitcast<__half2>(isa))), 0u);
}
__device__ __forceinline__ float2 e4m3x2_f2(uint16_t q) {   // two e4m3 codes (low byte = .x) -> exact fp32 values
    uint32_t h;
    h = chainrt::h2_from_e4m3x2(q);
    return __half22float2(bitcast<__half2>(h));
}
// hard pn_sat {s, b, lo, hi}: max(min(fma(x, s, b), hi), lo)
__device__ __forceinline__ float pn5(float x, const float4& c) { return fmaxf(fminf(fmaf(x, c.x, c.y), c.w), c.z); }

// ------------------------------------------------------------------------------------------------ activations
// tanh, branch-free, ~1e-6 relative: odd Taylor polynomial (|x| < 0.3), else 1 - 2/(exp(2|x|)+1) (ex2.approx, rcp.approx)
__device__ __forceinline__ float tanh_bf(float x) {
    const float ax = fabsf(x), x2 = x * x;
    float p = fmaf(x2, -1382.f / 155925.f, 62.f / 2835.f);
    p = fmaf(x2, p, -17.f / 315.f);
    p = fmaf(x2, p, 2.f / 15.f);
    p = fmaf(x2, p, -1.f / 3.f);
    const float small = copysignf(fmaf(ax * x2, p, ax), x);  // keeps the sign of zero (e4m3 -0 code)
    const float e = exp2f(ax * 2.8853900817779268f);  // exp(2|x|)
    const float big = copysignf(1.f - __fdividef(2.f, e + 1.f), x);
    return ax < 0.3f ? small : big;
}
__device__ __forceinline__ float c64(float x) { return fminf(fmaxf(x, -64.f), 64.f); }
// dequant/bias and PN affine as one fused multiply-add (single rounding)
__device__ __forceinline__ float lin(float s, float sc, float b) { return fmaf(s, sc, b); }
// approximate GELU of the skip GeGLU (piecewise quadratic on [-2, 2])
__device__ __forceinline__ float gelu_ap(float x) {
    float y = fminf(2.f, fmaxf(-2.f, x));
    return x * (0.5f + y * (61.0f / 148.0f - (3.0f / 37.0f) * fabsf(y)));
}
__device__ __forceinline__ float softclamp_acc(float x, float beta) {  // accurate tanh softclamp (emulatable)
    x = fminf(64.f, fmaxf(-64.f, x));
    return beta * ::tanhf(x / beta);
}

// element pairs of an Acc8 tile (16 rows x 16 columns: Acc8::f[2 e2 + u]): pair e2 of the lane at tile row acc8_row, column
// acc8_col (+ u); its per-lane column constant index j = 2 (e2 >> 1) + u
__device__ __forceinline__ int acc8_row(int lane, int e2) { return (lane >> 2) + (e2 & 1) * 8; }
__device__ __forceinline__ int acc8_col(int lane, int e2) { return 2 * (lane & 3) + (e2 >> 1) * 8; }
template <class F>
__device__ __forceinline__ void acc8_for_each(int lane, F f) {
#pragma unroll
    for (int e2 = 0; e2 < 4; ++e2) f(e2, acc8_row(lane, e2), acc8_col(lane, e2));
}
// the constants of the lane's 4 columns c0 + col(lane, j) of a per-channel f32 vector (loaded once per stage: the epilogue's smem
// stores could alias the vector block, which would stop the compiler from hoisting the loads)
struct LaneCols4 {
    float v[4];
    __device__ __forceinline__ static int col(int lane, int j) { return 2 * (lane & 3) + 8 * (j >> 1) + (j & 1); }
    __device__ __forceinline__ LaneCols4(const float* V, int base, int c0, int lane) {
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = V[base + c0 + col(lane, j)];
    }
    __device__ __forceinline__ float operator[](int j) const { return v[j]; }
};
// K4 PatchSplatting constants (scale / bias of the 2 x 16 output columns of n16 tile wn: f = output half) and its element pairs
struct PsCols {
    float s[2][4], b[2][4];   // [f][kk 2 + u]: column wn 32 + f 16 + col(lane, kk 2 + u)
    __device__ __forceinline__ PsCols(const float* vs, const float* vb, int wn, int lane) {
#pragma unroll
        for (int f = 0; f < 2; ++f)
#pragma unroll
            for (int j = 0; j < 4; ++j) { const int vi = wn * 32 + f * 16 + LaneCols4::col(lane, j); s[f][j] = vs[vi]; b[f][j] = vb[vi]; }
    }
    // the fp16 pairs of accumulator a (output half f) at rows acc8_row(lane, eh): columns of k-halves 0, 1
    __device__ __forceinline__ uint2 half_pair(const Acc8& a, int f, int eh) const {
        uint32_t hv[2];
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int e2 = eh + 2 * kk;
            hv[kk] = bitcast<uint32_t>(__floats2half2_rn(lin(a.f[2 * e2], s[f][2 * kk], b[f][2 * kk]), lin(a.f[2 * e2 + 1], s[f][2 * kk + 1], b[f][2 * kk + 1])));
        }
        return make_uint2(hv[0], hv[1]);
    }
};
// depth-to-space exchange in the lane quad: lane q of a row gets the 4 consecutive channels 4 q .. 4 q + 3 (fp16 pairs hv of the quad)
__device__ __forceinline__ uint2 d2s_quad(uint2 hv, int lane) {
    const int q = lane & 3, src = (lane & ~3) + 2 * (q & 1);
    const uint32_t a0v = __shfl_sync(0xffffffffu, hv.x, src), a1v = __shfl_sync(0xffffffffu, hv.x, src + 1);
    const uint32_t b0v = __shfl_sync(0xffffffffu, hv.y, src), b1v = __shfl_sync(0xffffffffu, hv.y, src + 1);
    return q < 2 ? make_uint2(a0v, a1v) : make_uint2(b0v, b1v);
}

// ------------------------------------------------------------------------------------------------ code-row views
// e4m3 code rows (row-major, pitch P bytes): Codes = element stores of the epilogues; CodesClamp = A operands whose ldmatrix rows
// past the last valid row replicate it (fragment tails); CodesWin = A operands with an edge-replicate window [lo, hi] (BD taps,
// Swin replicate pad)
template <int P> using Codes = RowMappedView<DType::F8, RowIdentity, RowSwizzle::None, P>;
template <int P> using CodesClamp = RowMappedView<DType::F8, RowClampHi, RowSwizzle::None, P>;
template <int P> using CodesWin = RowMappedView<DType::F8, RowClamp, RowSwizzle::None, P>;

}  // namespace g2blk
}  // namespace mlchest

// ================================================================================================ G2 blocks: weight stream
// G2 weight streams and the split-mode peer exchange.
//  * PairedRing<R>: the whole-sample weight stream.  One producer lane streams the stream entries (input placeholders, every
//    weight block of K3..K6, consumption order, <= SLOT bytes each) through an NSLOT-slot smem ring: cp.async.bulk into the
//    slot, full[s] (count 1 + tx bytes) / empty[s] (count = reader threads).  NSLOT >= 8 even: paired entries (one bulk copy of
//    two consecutive entries, one full / empty barrier pair per slot pair).  Entries [SKIP0, SKIP0 + NSKIP) are streamed only
//    when useB (the repeated K6 to_qkv k-steps of rows >= 32): producer and readers skip them alike (ring sequence = entry - NSKIP
//    after them).
//  * SeqRing<R>: the split-mode stream (one entry per slot, entry sources from a functor).
//  * PeerSmem: the CTA's peer in the sample's 2-CTA cluster as a view of the same-layout smem (DSMEM st.async exchanges).
// R (ring config): NSLOT, SLOT, NREAD (reader threads per empty barrier) and, for PairedRing, PAIRON, NSEQ, E_W0 (first weight
// entry: entries below carry 0 bytes), SKIP0, NSKIP and entry_bytes(e) (compile-time entry sizes: constant pair offsets).

namespace mlchest {
namespace g2blk {


// Unpaired entries have one full/empty barrier per slot. Paired entries share both barriers at the even slot: each warp
// releases the pair only after reading its odd entry, so one acquire protects the entire region before the next bulk copy.
// All empty barriers count reader threads, including unpaired compact rings: each reader releases its own accesses directly.
// The dedicated producer warp issues the next entry once every reader has released the slot.
template <class R>
struct PairedRing {
    MBarrierSet<R::NBAR> bars;   // full [B_FULL + s] (count 1 + tx bytes), empty [B_EMPTY + s] (count NREAD)
    Tiles slots;                 // the ring: slot s = tile rows [s * SLOT / 512, + SLOT / 512)
    StreamBytes ws;              // weight stream (global, byte rows): entry e at byte etab[e].x
    SmemObject<int2[R::NSEQ]> etab;   // smem copy of the entry table {offset, bytes}
    int useB;                    // the repeated entries [SKIP0, SKIP0 + NSKIP) carry data
    static constexpr int kSlotTiles = R::SLOT / 512;
    __device__ __forceinline__ void init() const {
        for (int s = 0; s < R::NSLOT; ++s) { bars.init(R::B_FULL + s, 1); bars.init(R::B_EMPTY + s, R::NREAD); }
    }
    // ring sequence number of entry e (slot / parity): the repeated entries are skipped when useB == 0
    __device__ __forceinline__ int sq(int e) const { return (!useB && e >= R::SKIP0 + R::NSKIP) ? e - R::NSKIP : e; }
    __device__ __forceinline__ bool skipped(int e) const { return !useB && e >= R::SKIP0 && e < R::SKIP0 + R::NSKIP; }
    // paired ring: inverse of sq (entry of ring sequence number q), number of ring sequence numbers, entry source / bytes
    __device__ __forceinline__ int ent(int q) const { return (!useB && q >= R::SKIP0) ? q + R::NSKIP : q; }
    __device__ __forceinline__ int nsq() const { return useB ? R::NSEQ : R::NSEQ - R::NSKIP; }
    // entry e of the table {offset, bytes} (input placeholders: 0 bytes, the input is read directly)
    __device__ __forceinline__ int2 entry(int e) const { return e < R::E_W0 ? make_int2(0, 0) : (*etab)[e]; }
    // paired ring: ring sequence numbers q (even), q + 1 share the slot pair (q % NSLOT, +1) and full[q % NSLOT]; entry q + 1 lands right
    // after entry q (one bulk copy when the two are contiguous in global memory: half the per-copy TMA overhead)
    __device__ __forceinline__ void issue_pair(int q) const {
        if (q >= nsq()) return;
        const int s = q % R::NSLOT;
        const int2 t0 = entry(ent(q)), t1 = q + 1 < nsq() ? entry(ent(q + 1)) : make_int2(0, 0);
        const unsigned b0 = unsigned(t0.y), b1 = unsigned(t1.y);
        bars.expect_tx(R::B_FULL + s, b0 + b1);
        if (b0 && b1 && t0.x + t0.y == t1.x) {
            copy_bytes_async_nx(slots, s * kSlotTiles, 0, ws.data(t0.x), b0 + b1, bars, R::B_FULL + s);
        } else {
            if (b0) copy_bytes_async_nx(slots, s * kSlotTiles, 0, ws.data(t0.x), b0, bars, R::B_FULL + s);
            if (b1) copy_bytes_async_nx(slots, s * kSlotTiles, int(b0), ws.data(t1.x), b1, bars, R::B_FULL + s);
        }
    }
    __device__ __forceinline__ void issue(int e) const {
        if (e >= R::NSEQ) return;
        const int s = sq(e) % R::NSLOT;
        const int2 t = entry(e);
        bars.expect_tx(R::B_FULL + s, unsigned(t.y));
        if (t.y) copy_bytes_async_nx(slots, s * kSlotTiles, 0, ws.data(t.x), unsigned(t.y), bars, R::B_FULL + s);
    }
    // the first NSLOT ring slots (one thread, before the PDL wait: they hold weights only)
    __device__ __forceinline__ void produce_first() const {
        if (R::PAIRON) for (int q = 0; q < R::NSLOT; q += 2) issue_pair(q);
        else for (int e = 0; e < R::NSLOT; ++e) issue(e);
    }
    // the dedicated producer lane: the remaining entries as slots free up
    __device__ __forceinline__ void produce_rest() const {
        if (R::PAIRON) {
            for (int q = R::NSLOT; q < nsq(); q += 2) {
                bars.wait(R::B_EMPTY + q % R::NSLOT, ((q / R::NSLOT) - 1) & 1);
                issue_pair(q);
            }
            return;
        }
        for (int e = R::NSLOT; e < R::NSEQ; ++e) {
            if (skipped(e)) continue;
            const int q = sq(e);
            bars.wait(R::B_EMPTY + q % R::NSLOT, ((q / R::NSLOT) - 1) & 1);
            issue(e);
        }
    }
    // the tiles of entry c0 (after its full barrier)
    __device__ __forceinline__ Tiles wait(int c0) const {
        const int c = sq(c0);
        if (R::PAIRON) {
            const int s = c % R::NSLOT, sb = s & ~1;
            // one full barrier per pair: every consumer thread waits the even entry before the odd one in program order (all
            // wait sites walk the ring sequence in order; the early exits return before the first wait), so that acquire already
            // covers the odd entry
            if (!(c & 1)) bars.wait(R::B_FULL + sb, (c / R::NSLOT) & 1);
            // entry c - 1 fills the pair's first tiles (compile-time size: a constant offset in the unrolled consumer loops)
            const int off = (c & 1) ? R::entry_bytes(ent(c - 1)) / 512 : 0;
            return slots.from_row(sb * kSlotTiles + off);
        }
        bars.wait(R::B_FULL + c % R::NSLOT, (c / R::NSLOT) & 1);
        return slots.from_row((c % R::NSLOT) * kSlotTiles);
    }
    __device__ __forceinline__ void release(int c0, int lane) const {
        const int c = sq(c0);
        if (R::PAIRON) {
            // Both entries can occupy the even slot. Each lane retains the pair until it has read both.
            if (c & 1) {
                chainrt::AsyncProxy::fence_shared();   // each reader orders its loads before the next TMA overwrite
                bars.arrive(R::B_EMPTY + ((c % R::NSLOT) & ~1));
            }
            return;
        }
        // Every reader releases its loads before the producer can overwrite this slot (its own arrival: no warp reconvergence needed).
        chainrt::AsyncProxy::fence_shared();
        bars.arrive(R::B_EMPTY + c % R::NSLOT);
        (void)lane;
    }
    __device__ __forceinline__ void skip(int c, int lane) const { wait(c); release(c, lane); }
};

// Split-mode stream: entry c in slot c % NSLOT, produced in sequence by one lane (src(c, g, bytes) gives the entry's source)
template <class R>
struct SeqRing {
    MBarrierSet<R::NBAR> bars;   // full [B_FULL + s], empty [B_EMPTY + s]
    Tiles slots;                 // slot s = tile rows [s * SLOT / 512, + SLOT / 512)
    static constexpr int kSlotTiles = R::SLOT / 512;
    __device__ __forceinline__ void init() const {
        for (int s = 0; s < R::NSLOT; ++s) { bars.init(R::B_FULL + s, 1); bars.init(R::B_EMPTY + s, R::NREAD); }
    }
    template <typename Src>
    __device__ __forceinline__ void produce_seq(int s0, int s1, Src src) const {
        for (int c = s0; c < s1; ++c) {
            const int s = c % R::NSLOT;
            if (c >= R::NSLOT) {
                bars.wait(R::B_EMPTY + s, ((c / R::NSLOT) - 1) & 1);
            }
            const void* g;
            unsigned bytes;
            src(c, g, bytes);
            bars.expect_tx(R::B_FULL + s, bytes);
            if (bytes) copy_bytes_async_nx(slots, s * kSlotTiles, 0, g, bytes, bars, R::B_FULL + s);
        }
    }
    // the tiles of entry c (after its full barrier)
    __device__ __forceinline__ Tiles wait(int c) const {
        bars.wait(R::B_FULL + c % R::NSLOT, (c / R::NSLOT) & 1);
        return slots.from_row((c % R::NSLOT) * kSlotTiles);
    }
    // Release each reader's loads before the producer reuses the slot (cnt: arrivals of this thread, idle K4 warps included).
    __device__ __forceinline__ void release(int c, int /*lane*/, unsigned cnt = 1) const {
        chainrt::AsyncProxy::fence_shared();
        bars.arrive(R::B_EMPTY + c % R::NSLOT, cnt);
    }
};

// The peer CTA of the sample's 2-CTA cluster as a view of its smem (same layout as mine: local-equivalent addresses)
using PeerSmem = chainrt::PeerSmem;   // DSMEM same-layout peer view (core/ptx_ops.hpp)

}  // namespace g2blk
}  // namespace mlchest

// ================================================================================================ G2 blocks: layouts
// G2 configuration: the per-layer constants (g2enc2 = K3, g2bn = K4, g2dec0 = K6), the device parameter blocks the host packs
// (G2Params whole-sample, G2sParams split), the weight-stream entry tables of both modes and their smem layouts
// (g2::Layout<MAXR, NSLOT>, the split arena).  Everything a G2 block or kernel reads from the host lives here.

namespace mlchest {

// ================================================================================================ K3 enc2 (PM x4 + swin C128 win16)
namespace g2enc2 {
using f8c::QTile;
constexpr int C = 128, HEADS = 6, D = 16, WIN = 16, INNER = 96, HID = 256, PMK = 256;
constexpr int MR = 32;                      // split mode: padded rows per CTA
// weight stream (512 B tiles, consumption order) and its chunking: PM 4 x (2 k-steps x 8 panels), QKV 4 x (1 k-step x 18 tiles
// [head][q,k,v]), OUT (2 ks x 8) + (1 ks x 8), FFN1 4 x (1 ks x 16 panels), FFN2 4 x (2 ks x 8 panels)
constexpr int T_PM = 64, T_QKV = 72, T_OUT = 24, T_F1 = 64, T_F2 = 64;
constexpr int NTILES = T_PM + T_QKV + T_OUT + T_F1 + T_F2;      // 288
constexpr int NCHUNK = 18;
constexpr int CH_PM = 0, CH_QKV = 4, CH_OUT = 8, CH_F1 = 10, CH_F2 = 14;
DEVICE_HOST constexpr int chunk_start(int c) {
    return c < 4 ? 16 * c : c < 8 ? 64 + 18 * (c - 4) : c == 8 ? 136 : c == 9 ? 152 : c < 14 ? 160 + 16 * (c - 10) : 224 + 16 * (c - 14);
}
DEVICE_HOST constexpr int chunk_tiles(int c) { return (c >= 4 && c < 8) ? 18 : c == 9 ? 8 : 16; }
// smem vector block (the guards are per-lane L2 loads)
struct alignas(16) Vec {
    float2 pm[C], n1[C];         // {sA*sW, bias} PatchMerging; window_norm folded affine / sA(to_qkv)
    float qk[INNER], vo[INNER];  // q * k dequant scales of a head dim; v dequant scale / sA(to_out)
    float2 out[C], n2[C], f1[HID], f2[C];
    float inv_sa_pm, inv_sa_out, inv_sa_f2, pad_;
    uint btab[HEADS][2][16];     // relative-position bias (bias - max(0, max bias)): half2(val(2w+s), val(2w+s+1)), j - i = m - 15
};
}  // namespace g2enc2

// ================================================================================================ K4 bottleneck (PM2 + ConvGeGLU k19 + PS2)
namespace g2bn {
constexpr int C = 128;
constexpr int KBD = 19, BD_STEPS = 10;  // 19 taps -> 10 K32 steps (2 taps per step, tap 19 = 0)
// vector block (fp32, per channel)
enum : int {
    V_PM_S = 0, V_PM_B = 128, V_SC = 256, V_SH = 384, V_BD_S = 512, V_BD_B = 640, V_PW_S = 768, V_PW_B = 1024,
    V_BETA = 1280, V_OUT_S = 1408, V_OUT_B = 1536, V_PS_S = 1664, V_PS_B = 1920, V_MISC = 2176, V_LO = 2192, V_HI = 2320,
    V_FLOATS = 2448  // V_BETA = |beta|+1e-4; 1/beta' = __frcp_rn on the device (IEEE RN: same value as the host fp32 division)
};
// misc: 0 1/sA_pm, 2 1/sA_pw, 3 1/sA_out, 4 1/sA_ps.  hard pn_sat with 1/sA_bd folded in (power of two: exact):
// V_SC = rsqrt(sq+1e-3)*w/sA_bd, V_SH = b/sA_bd, V_LO = hc_lo/sA_bd, V_HI = hc_hi/sA_bd
constexpr int VEC_BYTES = V_FLOATS * 4;  // 9792
static_assert(VEC_BYTES % 16 == 0);
constexpr int TILE = 512;                // one MMAMatrixB<F8> 32x16 tile
// weight phases of the packer: PM 4 x 16 tiles (n-tiles 2p,2p+1), BD 4 x 20 (groups 2p,2p+1), PW 4 x 16 (warps 2p,2p+1: v,g x 4 k),
// OUT 2 x 16 (warps 4p..4p+3), PS 4 x 16 (warps 2p,2p+1: f=0,1 x 4 k)
constexpr int NPH = 18;
constexpr int PH_PM = 0, PH_BD = 4, PH_PW = 8, PH_OUT = 12, PH_PS = 14;
constexpr int ph_off(int p) { return p <= PH_BD ? p * 16 : (p <= PH_PW ? 64 + (p - PH_BD) * 20 : 144 + (p - PH_PW) * 16); }
constexpr int TOTAL_TILES = ph_off(NPH);  // 304 tiles = 155648 B
static_assert(ph_off(PH_PW) == 144 && TOTAL_TILES == 304);
constexpr int Q8S = 2 * C + 16;  // fp8 PM input row stride (272 B)
constexpr int AS = C + 16;       // fp8 activation row stride (144 B), conflict-free ldmatrix
struct BnParams {
    alignas(128) float vec[V_FLOATS];
    alignas(128) unsigned char w[TOTAL_TILES * TILE];
};
}  // namespace g2bn

// ================================================================================================ K6 dec0 (swin C128 win32 shift 16 + PS4)
namespace g2dec0 {
using f8c::QTile;
constexpr int C = 128, HEADS = 6, D = 16, WIN = 32, INNER = 96, HID = 256, PAD_TOP = 16, COUT = 64, PS_N = 256;
constexpr int MR = 32, NPOS = 64;            // split mode: output rows / key positions per CTA
// weight stream: QKV 4 x (1 ks x 18 tiles [head][q,k,v]), OUT (2 ks x 8) + (1 ks x 8), FFN1 4 x (1 ks x 16), FFN2 4 x (2 ks x 8),
// PS 4 x (1 ks x 16 panels, columns permuted n' = i*64 + c)
constexpr int NTILES = 72 + 24 + 64 + 64 + 64;   // 288
constexpr int NCHUNK = 18;
constexpr int CH_QKV = 0, CH_OUT = 4, CH_F1 = 6, CH_F2 = 10, CH_PS = 14;
DEVICE_HOST constexpr int chunk_start(int c) {
    return c < 4 ? 18 * c : c == 4 ? 72 : c == 5 ? 88 : c < 10 ? 96 + 16 * (c - 6) : c < 14 ? 160 + 16 * (c - 10) : 224 + 16 * (c - 14);
}
DEVICE_HOST constexpr int chunk_tiles(int c) { return c < 4 ? 18 : c == 5 ? 8 : 16; }
struct alignas(16) Vec {
    float2 n1[C];            // window_norm folded affine / sA(to_qkv)
    float qk[INNER];         // q dequant scale * k dequant scale (k stays a raw accumulator)
    float vo[INNER];         // v dequant scale / sA(to_out), applied to the raw P.V accumulator
    float2 out[C];           // {sA*sW, bias} to_out
    float2 n2[C];            // ff_norm folded affine / sA(net.0)
    float2 f1[HID];          // net.0
    float2 f2[C];            // net.2
    float2 ps[PS_N];         // PS linear, permuted column n' = i*64 + c
    float inv_sa_out, inv_sa_f2, inv_sa_ps, pad_;
    uint btab[HEADS][2][32]; // relative-position bias: btab[h][s][w] = half2(val(2w+s), val(2w+s+1)), val(m): j - i = m - 31
};
struct alignas(128) Dec0Params {
    QTile w[NTILES];
    float qkv[3 * INNER];        // sA*sW[o] (q columns * query_scale[head]); debug dumps only (not streamed to smem)
    float4 ga[C], gf[C];         // hard guards {alpha, beta, lo, hi}: per-lane registers straight from L2
    Vec v;
};
}  // namespace g2dec0

namespace g2blk {
constexpr int PS1_PER_ROW = chainrt::ChainRows::kS1 / chainrt::ChainRows::kC2;   // PS1 rows per G2-level row (4)
struct Dbg {                     // optional internal-boundary dumps (S2, PS0, U0), fp16 [B][L2][128], null = off
    __half* s2 = nullptr;
    __half* ps0 = nullptr;
    __half* u0 = nullptr;
};
struct G2Sources;   // the G2 layer packs of the params blob (blob splitter g2_sources, chain_params.h)
struct G2Stream;    // the whole-mode weight stream writer (chain_params.h)
}  // namespace g2blk

// ================================================================================================ whole-sample mode (g2)
namespace g2 {

using namespace mlbased_core;
using namespace g2blk;
namespace K3 = ::mlchest::g2enc2;
namespace K4 = ::mlchest::g2bn;
namespace K6 = ::mlchest::g2dec0;

// 16 consumer warps + 1 producer warp + 1 planner warp (CTA 0: the G4 work list; else exits; still <= 5 warps on one SMSP -> 96 registers)
constexpr int NW = 16, NCT = NW * 32, NTHR = NCT + 64, PLANW = NW + 1;
constexpr int SLOT = 8192;

constexpr int MAXWIN = 4;
constexpr int RSA = 272;   // 256-channel code rows (PM A, HID, Y8, Q8): 16 B pad -> conflict-free ldmatrix
constexpr int RSN = 144;   // 128-channel code rows (N1, N2, X2, Z8, U0, BD/pw/out A of K4)
constexpr int RST = 112;   // 96-channel code rows (ATT)

// ------------------------------------------------------------------------------------------------ params
using Vec3 = K3::Vec;
struct alignas(16) Vec5 {        // all 256 BD channels, all 128 v/g/post channels
    float bds[256], bdb[256];
    float vs[128], vb[128], gs[128], gb[128], beta[128], ps[128], pb[128];
    float inv_sa_post;
    int tanh_hard;               // dec_stages.0.up softclamp: 0 = beta*tanh(x/beta), 1 = hard
    float pad_[2];
    float4 th[128];              // hard softclamp {alpha, beta, lo, hi}
};
using Vec6 = K6::Vec;
static_assert(sizeof(Vec3) % 16 == 0 && sizeof(Vec5) % 16 == 0 && sizeof(Vec6) % 16 == 0 && K4::VEC_BYTES % 16 == 0);

// stream entries (consumption order)
constexpr int E_IN = 0, E_K3 = 2, E_K4 = E_K3 + 22, E_BD5 = E_K4 + 19, E_VG = E_BD5 + 17, E_PO = E_VG + 8, E_K6 = E_PO + 2,
              NSEQ = E_K6 + 26;
constexpr int K4_PM = 0, K4_BD = 4, K4_PW = 9, K4_OUT = 13, K4_PS = 15;
// stream entry offsets inside the K3 / K6 blocks (qkv k-steps split into head halves 0-2 | 3-5: 9-tile entries)
constexpr int Q3_PM = 0, Q3_QKV = 4, Q3_OUT = 12, Q3_F1 = 14, Q3_F2 = 18, N3E = 22;
// K6 to_qkv stream: k-steps 0,1,2,3,0,1 (6 x 2 head-half entries).  Query rows < 32 of a sample use k-steps 0,1,2,3 (stream
// entries 0..3, = v5 CTA 0), rows >= 32 use 2,3,0,1 (entries 2..5, = v5 CTA 1, G2_K6_OWNFIRST).  Without rows >= 32 (L2 <= 32)
// the repeated k-steps (entries 4, 5) are skipped by producer and consumers alike (PairedRing: ring sequence = entry - 4 after them).
constexpr int Q6_QKV = 0, Q6_REP = 8, Q6_OUT = 12, Q6_F1 = 14, Q6_F2 = 18, Q6_PS = 22, N6E = 26;
__host__ __device__ constexpr int k6_ks(int hf, int j) { return j < 2 ? 2 * hf + j : 2 * (1 - hf) + (j - 2); }
// K5 v/g k-step order of v5 (G2_VG_OWNFIRST): output group G (v5 CTA hf = G >> 1) reads its own Y slices first
__host__ __device__ constexpr int vg_blk(int G, int i) {
    const int hf = G >> 1, s2 = i >> 1, sl = s2 == 0 ? hf : s2 == 1 ? 2 + hf : s2 == 2 ? 1 - hf : 3 - hf;
    return 2 * sl + (i & 1);
}
// bytes of stream entry e (the layout pack_impl writes; checked there): input entries 0 (fp16 S1 is read directly), to_qkv k-step head
// halves 9 tiles, the K3 / K6 to_out k-step 1 8 tiles, the K5 post-conv entries 12 tiles, every other entry 16 tiles
__host__ __device__ constexpr int entry_bytes(int e) {
    return e < E_K3 ? 0
         : ((e >= E_K3 + 4 && e < E_K3 + 12) || (e >= E_K6 + Q6_QKV && e < E_K6 + Q6_OUT)) ? 9 * 512
         : (e == E_K3 + 13 || e == E_K6 + Q6_OUT + 1) ? 8 * 512
         : (e >= E_PO && e < E_K6) ? 12 * 512 : 16 * 512;
}
constexpr int WTILES = 288 + 304 + 17 * 16 + 8 * 16 + 24 + 288 + 36;   // + K6 to_qkv k-steps 0, 1 again (hf 1 order 2,3,0,1)
constexpr int WBYTES = WTILES * 512;

}  // namespace g2

// ================================================================================================ split mode (g2split)
namespace g2split {

using namespace mlbased_core;
using namespace g2blk;
namespace K3 = ::mlchest::g2enc2;
namespace K4 = ::mlchest::g2bn;
namespace K6 = ::mlchest::g2dec0;

__host__ __device__ constexpr int vg_slice(int G, int hf, int s) {   // Y slice of v/g k-step s for output group G
    (void)G;
    return (s >> 1) == 0 ? hf : (s >> 1) == 1 ? 2 + hf : (s >> 1) == 2 ? 1 - hf : 3 - hf;
}
using g2::k6_ks;

// ------------------------------------------------------------------------------------------------ params
using Vec3 = K3::Vec;
struct alignas(16) Vec5 {        // per CTA half hf: BD out channels (local order gl*16+n), v/g/post channels 64hf..
    float bds[128], bdb[128];
    float vs[64], vb[64], gs[64], gb[64], beta[64], ps[64], pb[64];
    float inv_sa_post;
    int tanh_hard;               // dec_stages.0.up softclamp: 0 = beta*tanh(x/beta) (hybrid), 1 = hard (all-hard recipe)
    float pad_[2];
    float4 th[64];               // hard softclamp {alpha, beta, lo, hi} of channels 64hf.. (y = max(min(alpha*c64(x)+beta, hi), lo))
};
struct alignas(128) K5W {
    uint4 bd[9][8][2][32];      // entry j: k-steps 2j, 2j+1 of the 8 local groups (j = 8: k-step 16 only, layout [gl][lane])
    uint4 vg[4][8][2][32];      // entry j: k-steps 2j, 2j+1 of the 8 local n-tiles (nl = (G-2hf)*4 + nt), k-block (2G + i) & 7
    uint4 post[2][2][3][32];    // [Gl][nt2][tap]
    Vec5 v;
};
struct alignas(128) G2sParams {
    // host (chain_params.h): the parameter blocks of each module from the G2 layer packs (blob splitter g2_sources)
    K3::QTile w3[K3::NTILES];
    Vec3 v3;
    float4 ga3[128], gf3[128];
    float4 pn5[256];             // K5 skip_norm hard pn_sat per concat channel {s/sA, b/sA, lo/sA, hi/sA}
    K4::BnParams k4;             // vec used; weights re-ordered into w4 (k-step-pair entries read by every K4 warp)
    alignas(128) unsigned char w4[K4::TOTAL_TILES * 512];
    K5W k5[2];
    K6::Dec0Params k6;
    float inv_ps1_scale;         // 1 / PS1.abi_scale (ABI8 output codes)
    float ps1_scale;             // PS1.abi_scale
    float4 ps1enc[64];           // PS1 output encoder per channel {mul, add, lo, hi}: code = e4m3(max(min(fma(y, mul, add), hi), lo))
                                 // = PS1.abi_enc_* (consumer-ready, all-hard _cr fixtures) or {1/PS1.abi_scale, 0, -inf, +inf} (pt)
    int tanh4_hard;              // bottleneck.swin.blocks.0 softclamp: 0 = tanh (hybrid), 1 = hard
    float4 t4[128];              // its hard {alpha, beta, lo, hi}
    float u0_scale, inv_u0_scale;   // U0.abi_scale (ABI8: U0 kept on chip as pt codes, exactly the ABI8 boundary numerics)
    int ps1_poly;                // PS1 encode clamp mode: 2 smooth sqrt, the only one (pack_ps1_enc)
    float4 ps1k[64];             // mode constants (pack_ps1_enc): poly {klo, khi, clo, chi} | smooth {tlo^2, thi^2, hi - lo, 0}
    void copy_enc2_from_blob(const G2Sources& s);         // enc_stages.1.pool + enc_stages.2.swin.block (K3), whole w3 stream
    void copy_bottleneck_from_blob(const G2Sources& s);   // enc_stages.2.pool + bottleneck.swin.blocks.0 + dec_stages.0.up.linear (K4)
    void copy_skip0_from_blob(const G2Sources& s);        // dec_stages.0.up skip path (K5), per CTA half
    void copy_dec0_from_blob(const G2Sources& s);         // dec_stages.0.swin.block + dec_stages.1.up.linear (K6)
    void copy_clamps_from_blob(const G2Sources& s);       // K4 softclamp, PS1 encoder, U0 / PS1 ABI scales
};
static_assert(sizeof(Vec3) % 16 == 0 && sizeof(Vec5) % 16 == 0 && sizeof(K6::Vec) % 16 == 0);

// ------------------------------------------------------------------------------------------------ geometry / smem / stream
constexpr int NW = 16, NTHR = 32 * (NW + 2), NCT = NW * 32, PLANW = NW + 1;   // + producer warp + planner warp
constexpr int SLOT = 9216, NSLOT = 6;   // U0 exchanged as codes -> one more ring slot than the FP16 ABI
enum { B_FULL = 0, B_EMPTY = NSLOT, B_VEC = 2 * NSLOT,
       B_XB, B_XS2, B_XP0, B_XY, B_XU,   // peer exchanges (st.async tx): K4 halo Q8 rows, S2 / PS0 codes, Y slices, U0 half
       NBAR };
static_assert(NBAR * 8 <= 256);
using Bars = MBarrierSet<NBAR>;
struct RingCfg {
    static constexpr int NSLOT = g2split::NSLOT, SLOT = g2split::SLOT, NREAD = NCT, B_FULL = g2split::B_FULL, B_EMPTY = g2split::B_EMPTY,
                         NBAR = g2split::NBAR;
};
using Ring = SeqRing<RingCfg>;
// ring sequence (73 entries)
constexpr int E_IN = 0, E_K3 = 2, E_K4 = E_K3 + 18;
constexpr int K4_PM = 0, K4_BD = 4, K4_PW = 9, K4_OUT = 13, K4_PS = 15, K4_N = 19;     // K4 entries (8 KB, every K4 warp reads each)
constexpr int E_BD5 = E_K4 + K4_N, E_VG = E_BD5 + 9, E_PO = E_VG + 4, E_V6 = E_PO + 1, E_K6 = E_V6 + 2, NSEQ = E_K6 + 18;
static_assert(NSEQ == 73);
constexpr int V6_BYTES = int(sizeof(K6::Vec)), V6A = (V6_BYTES / 16 + 1) / 2 * 16;
constexpr int al128(int x) { return (x + 127) / 128 * 128; }
constexpr int max4(int a, int b, int c, int d) { return a > b ? (a > c ? (a > d ? a : d) : (c > d ? c : d)) : (b > c ? (b > d ? b : d) : (c > d ? c : d)); }
constexpr int VEC_SZ = al128(max4(int(sizeof(Vec3)), K4::VEC_BYTES, int(sizeof(Vec5)), V6_BYTES));
static_assert(V6A <= SLOT && V6_BYTES - V6A <= SLOT);
constexpr int Q8S = K4::Q8S, AS = K4::AS, NPMR_MAX = 25;
constexpr int OFF_V = 256;
constexpr int OFF_A = OFF_V + VEC_SZ;               // activation arena
// K3
constexpr int A_IN = 0, A_N = 8192, A_Q8 = 12288;   // sIN [32][256] e4m3 | sN [32][128] | Q8 [25][272] (K4 PM A; peer-written)
// K4 (over K3)
constexpr int A_BDI = A_IN, A_XD = A_Q8, A_XO = A_Q8 + 16 * AS;
// K5
constexpr int A_X8 = al128(A_Q8 + NPMR_MAX * Q8S);  // [8 planes][52][16] BD input codes (peer-written from K3 on: dedicated)
constexpr int X8PL = 52 * 16;
constexpr int STPR = 32;                             // PS0 staging rows for the peer
constexpr int A_STS2 = A_X8 + 8 * X8PL, A_STP0 = A_STS2 + 4 * 32 * 16;   // codes for the peer: S2 [4][32 rows][16] | PS0 [4][STPR][16]
constexpr int YLD = 64, YSL = 52 * YLD;
// K4 BD input rows: bn row b of the sample (taps clamped to [0, k - 1]) at stored row b - p0, clamped to the CTA's npmr rows
struct BdiRow {
    int hi, p0, last;
    __device__ __forceinline__ int operator()(int b) const { return min(RowClamp{0, hi}(b) - p0, last); }
};
constexpr int A_Y8 = 0;                             // [4 slices][52][80] (peer-written after my K4: K3/K4 buffers dead)
constexpr int ZLD = 48, ZROWS = 54, A_Z8 = A_X8;    // [2][54][48] (over X8: after my BD)
constexpr int U0PL = 52 * 64;   // U0 channel plane bytes: ABI8 e4m3 codes [52][64]
// U0 planes (peer-written while my v/g / post may still run: disjoint from Y8 and Z8).  With st.async exchanges the peer-code
// staging is dead after the K4 sends, so the planes can start there.
constexpr int A_U0 = A_STS2;
// K6 (over Y8 / X8, never over U0)
constexpr int A_N1 = 0, A_X = 8192, A_ATT = 16384, A_N2 = A_ATT + 32 * 96;
constexpr int A_END = (A_U0 + 2 * U0PL > A_STP0 + 4 * STPR * 16) ? A_U0 + 2 * U0PL : A_STP0 + 4 * STPR * 16;
static_assert(4 * YSL <= A_X8 && A_N2 + 32 * 128 <= A_U0 && 2 * ZROWS * ZLD <= 8 * X8PL && NPMR_MAX * AS <= 8192 && A_X8 + 2 * ZROWS * ZLD <= A_U0);
static_assert(A_Q8 + 32 * AS <= A_Q8 + NPMR_MAX * Q8S && A_Y8 + 4 * YSL <= A_X8);
constexpr int OFF_RING = al128(OFF_A + A_END);
constexpr int SMEM = OFF_RING + NSLOT * SLOT;
// the arena at the offsets above (phases overlap: K3 | K4 | K5 | K6 buffers of the activation arena A)
using Y8Rows = RowMappedView<DType::F8, RowIdentity, RowSwizzle::Xor16B, YLD>;   // BD out slices [4][52][64], 16 B chunks swizzled
struct SLay {
    template <size_t O, class V, size_t N = 0> using R = SmemRegion<O, V, N>;
    template <class T> using Obj = SmemObject<T>;
    using BARS = R<0, Bars, NBAR * 8>;
    using V3 = R<OFF_V, Obj<Vec3>, VEC_SZ>;
    using V4 = R<OFF_V, Obj<float[K4::V_FLOATS]>, VEC_SZ>;
    using V5 = R<OFF_V, Obj<Vec5>, VEC_SZ>;
    using V6 = R<OFF_V, Obj<K6::Vec>, VEC_SZ>;
    using V6R = R<OFF_V, Codes<16>, VEC_SZ>;             // the K6 vector block as 16 B rows (copied out of its ring entries)
    using IN = R<OFF_A + A_IN, Codes<16>>;              // K3 fragment-native A buffers: PM A | ATT | HID
    using N = R<OFF_A + A_N, Codes<16>>;                //   N1 / N2
    using Q8 = R<OFF_A + A_Q8, Codes<Q8S>>;             // K4 PM A rows (S2 codes, two rows per row; peer-written halo)
    using BDI = R<OFF_A + A_BDI, Codes<AS>>;            // K4 BlockDense input | dense out | GeGLU out
    using XD = R<OFF_A + A_XD, Codes<AS>>;
    using XO = R<OFF_A + A_XO, Codes<AS>>;
    using X8 = R<OFF_A + A_X8, Codes<16>>;              // K5 BD input planes [8][52][16]
    using STS2 = R<OFF_A + A_STS2, Codes<16>>;          // S2 codes for the peer [4][32][16]
    using STP0 = R<OFF_A + A_STP0, Codes<16>>;          // PS0 codes for the peer [4][STPR][16]
    using Y8 = R<OFF_A + A_Y8, Y8Rows>;
    using Z8 = R<OFF_A + A_Z8, Codes<ZLD>>;             // v/g out with the zero pad rows [2][54][48]
    using U0 = R<OFF_A + A_U0, Codes<64>>;              // U0 codes [2][52][64]
    using N1 = R<OFF_A + A_N1, Codes<16>>;              // K6 fragment-native A buffers: N1 | HID (+ PS1 staging tiles)
    using X = R<OFF_A + A_X, Codes<16>>;                //   raw fp16 rows [C / 8][MR][16 B]
    using ATT = R<OFF_A + A_ATT, Codes<16>>;
    using N2 = R<OFF_A + A_N2, Codes<16>>;              //   N2 | X2
    using RING = R<OFF_RING, Tiles, NSLOT * SLOT>;
};
static_assert(SMEM <= 101376 - 1024, "smem budget");
// K4 row split 16/10 and its halo exchange
// runtime k in [G2S_MIN_K, 26] (L = 2k rows per sample): CTA hf owns real rows [32hf, ...), bn rows [16hf, ...)
constexpr int XB_ROWS = 9;
__host__ __device__ constexpr int k4_o0(int hf) { return hf ? 16 : 0; }
__host__ __device__ constexpr int k4_nor(int hf, int k) { return hf ? k - 16 : 16; }   // bn rows computed
__host__ __device__ constexpr int k4_p0(int hf) { return hf ? 7 : 0; }   // first Q8 / PM row (v5: 9-row BD halo)
__host__ __device__ constexpr int k4_npmr(int hf, int k) { return hf ? k - 7 : (k < 25 ? k : 25); }
__host__ __device__ constexpr int xb_src(int hf) { return hf ? 9 : 7; }
__host__ __device__ constexpr int xb_dst(int hf) { return hf ? 16 : 0; }
__host__ __device__ constexpr int xb_rows(int hf, int k) {   // Q8 rows sent by hf (v5: BD halo)
    return hf ? (k - 16 < XB_ROWS ? k - 16 : XB_ROWS) : XB_ROWS;
}
__host__ __device__ constexpr int rows_of(int hf, int L) { return hf ? L - 32 : 32; }      // S2 / PS0 rows owned (first: 32hf)
constexpr int G2S_MIN_K = 17;

}  // namespace g2split

// ================================================================================================ whole-sample G2Params / layouts
namespace g2 {

struct alignas(128) G2Params {
    alignas(128) unsigned char ws[WBYTES];   // weight stream: entries back to back
    int2 etab[NSEQ];                          // {offset, bytes} per entry (input entries: computed in the kernel)
    alignas(16) Vec3 v3;
    alignas(16) float v4[K4::V_FLOATS];
    alignas(16) Vec5 v5;
    alignas(16) Vec6 v6;
    float4 ga3[128], gf3[128], ga6[128], gf6[128];   // hard residual guards K3 / K6 {alpha, beta, lo, hi}
    float4 pn5[256];                                 // K5 skip_norm hard pn_sat per concat channel {s/sA, b/sA, lo/sA, hi/sA}
    float4 t4[128];                                  // K4 hard softclamp
    int tanh4_hard;
    int ps1_poly;                                    // PS1 encode clamp mode: 2 smooth sqrt, the only one (pack_ps1_enc)
    float inv_ps1_scale, u0_scale, inv_u0_scale, ps1_scale;   // ps1_scale: PS1.abi_scale
    float4 ps1enc[64];                               // {mul, add, lo, hi}: code = e4m3(clamp(fma(y, mul, add), lo, hi))
    float4 ps1k[64];                                 // mode constants: poly {klo, khi, clo, chi} | smooth {tlo^2, thi^2, hi - lo, 0}
    g2split::G2sParams split;                          // H = 1664 split path (same values, v5 packing)
    // host (chain_params.h): stream entries of each module (in consumption order, through the stream writer) + vector blocks
    void copy_enc2_from_blob(const G2Sources& s, G2Stream& ws);
    void copy_bottleneck_from_blob(const G2Sources& s, G2Stream& ws);
    void copy_skip0_from_blob(const G2Sources& s, G2Stream& ws);
    void copy_dec0_from_blob(const G2Sources& s, G2Stream& ws);
    void copy_clamps_from_blob(const G2Sources& s);
};

// ------------------------------------------------------------------------------------------------ smem / ring layout
// Layout<MAXR, NSLOT>: rows per CTA (MAXR) and weight-ring depth (NSLOT) of one whole-sample instance.  L64 = the default layout
// (MT 4 instances), L16 / L32 the compact MT 1 / 2 instances (smaller activation buffers -> deeper, paired rings).
constexpr int al128(int x) { return (x + 127) / 128 * 128; }
constexpr int max4(int a, int b, int c, int d) { return a > b ? (a > c ? (a > d ? a : d) : (c > d ? c : d)) : (b > c ? (b > d ? b : d) : (c > d ? c : d)); }
template <int MAXR_, int NSLOT_>
struct Layout {
    static constexpr int NSLOT = NSLOT_;
    static constexpr bool PAIRON = NSLOT % 2 == 0 && NSLOT >= 8;   // paired ring copies (8-slot rings: L16, L32)
    // weight ring (PairedRing config): entries < E_K3 are the 0-byte input placeholders, K6 to_qkv repeats skipped when L2 <= 32
    static constexpr int SLOT = g2::SLOT, NREAD = NCT, NSEQ = g2::NSEQ, E_W0 = E_K3, SKIP0 = E_K6 + Q6_REP, NSKIP = 4;
    __host__ __device__ static constexpr int entry_bytes(int e) { return g2::entry_bytes(e); }
    static constexpr int MAXR = MAXR_, MAXB = MAXR / 2;
    static constexpr int XPL = MAXR * 16;   // one X8 group plane [row][16 B]
    static constexpr int VEC_SZ = al128(max4(int(sizeof(Vec3)), K4::VEC_BYTES, int(sizeof(Vec5)), int(sizeof(Vec6))));
    enum { B_FULL = 0, B_EMPTY = NSLOT, B_VEC = 2 * NSLOT, NBAR };
    template <size_t O, class V, size_t N = 0> using R = SmemRegion<O, V, N>;
    template <class P, class V, size_t N, size_t A = 16> using After = SmemAfter<P, V, N, A>;
    template <class T> using Obj = SmemObject<T>;
    // mbarriers | vector block (one of the K3..K6 vector blocks at a time) | zero row (K5 post-conv pad) | PS1 encoder {mul, add, lo,
    // hi}[64] + mode constants [64] | stream entry table | RA [MAXR][272] | RN [MAXR][144] | RS | weight ring
    using BARS = R<0, MBarrierSet<NBAR>, 512>;
    using V3 = After<BARS, Obj<Vec3>, VEC_SZ>;
    using V4 = R<V3::kOffset, Obj<float[K4::V_FLOATS]>, VEC_SZ>;
    using V5 = R<V3::kOffset, Obj<Vec5>, VEC_SZ>;
    using V6 = R<V3::kOffset, Obj<Vec6>, VEC_SZ>;
    using Z = After<V3, Codes<RSN>, 128>;
    using ENC = After<Z, Obj<float4[64]>, 64 * 16>;
    using ENCK = After<ENC, Obj<float4[64]>, 64 * 16>;
    using ETAB = After<ENCK, Obj<int2[NSEQ]>, NSEQ * 8>;
    using RA = After<ETAB, Codes<RSA>, MAXR * RSA, 128>;   // PM A | HID3 | Y8 | HID6 | PS1 staging (512 B per warp)
    using U0 = R<RA::kOffset, Codes<RSN>, MAXR * RSN>;     // U0 codes (K5 post conv -> K6)
    using BDI = R<RA::kOffset, Codes<RSN>, MAXB * RSN>;    // K4 BlockDense input | dense out XD | GeGLU out XO
    using XD = After<BDI, Codes<RSN>, MAXB * RSN>;
    using XO = After<XD, Codes<RSN>, MAXB * RSN>;
    using RN = After<RA, Codes<RSN>, MAXR * RSN>;          // N1 | N2 | X2 | v/g out (Z8) codes
    using Q8 = R<RN::kOffset, Codes<RSA>, MAXB * RSA>;     // K4 PM A rows (two S2 rows per row)
    using X8P = R<RN::kOffset, Codes<16>, 8 * XPL>;        // X8 planes 0..7 (PS0 groups) [row][16 B]
    using RS = After<RN, Codes<RST>, MAXR * RST>;          // ATT codes
    using X8S = R<RS::kOffset, Codes<16>, 8 * XPL>;        // X8 planes 8..15 (S2 groups)
    using RING = After<SmemMaxEnd<RS, X8S>, Tiles, NSLOT * SLOT, 128>;
    static constexpr int SMEM = RING::kEnd;
    // (sm_120: 101376 B of dynamic smem per CTA, the 1 KB per-CTA system reservation is separate: L52 needs it for its 7th slot)
    static_assert(SMEM <= (MAXR == 52 ? 101376 : 101376 - 1024), "smem budget");
    static_assert(MAXB * RSA <= MAXR * RSN && 8 * XPL <= MAXR * RSN && 3 * MAXB * RSN <= MAXR * RSA);
    static_assert(NBAR * 8 <= 512);
    // per-CTA capacity in samples for k (rows / windows)
    __host__ __device__ static int cap_samples(int k) {
        const VarHGeom g = varh_geom(64 * k);
        int c = MAXR / g.L2;
        c = c < MAXWIN / g.enc2_nw ? c : MAXWIN / g.enc2_nw;
        c = c < MAXWIN / g.dec0_nw ? c : MAXWIN / g.dec0_nw;
        return c;
    }
};
using L64 = Layout<64, 6>;
using L16 = Layout<16, 8>;
using L32 = Layout<32, 8>;
using L52 = Layout<52, 7>;   // MT 4 CTAs of at most 52 rows (k 26 one sample, k 12 two): 12 fewer rows than L64 buy a 7th ring slot

}  // namespace g2
}  // namespace mlchest

// ================================================================================================ G2 blocks: context
// G2 per-CTA context and the ring-fed GEMM drivers of the whole-sample blocks (g2), the CTA / row-group barriers of both modes.
//   Ctx<L>: the CTA's samples (work entry range, rows), its smem (layout L), the weight ring, the warp / lane roles
//   pgemm: N16-panel FP8 GEMM (K3 / K6 Q-ops) over NE ring entries, compile-time m-tile count variants (no predicated-off QMMAs)
//   kgemm: the K4 / K5 raw-fragment GEMMs over ring entries, B and A loads of entry e+1 issued right after entry e's MMAs


namespace mlchest {
namespace g2 {

// ------------------------------------------------------------------------------------------------ barriers, small helpers
__device__ __forceinline__ void csync() {   // all consumer warps
    chainrt::NamedBarrier::sync<1, NCT>();
}
__device__ __forceinline__ void gsync(int warp) {   // the warp's row group (warps 0-7 | 8-15)
    // immediate barrier ids (a register id makes ptxas reserve all 16 barriers)
    if (warp >> 3) chainrt::NamedBarrier::sync<4, 256>();
    else chainrt::NamedBarrier::sync<3, 256>();
}
template <class V>
__device__ __forceinline__ QA lda_at(const V& v, int byte_off) {
    QA a;
    a.mma[0][0] = v.load_at(byte_off);
    return a;
}
// a vector block -> its VEC region by cp.async (all consumer threads; waited for with cp_async_wait + a CTA barrier)
template <class Region, class T>
__device__ __forceinline__ void cp_async_vec(const SmemArena& sm, const T& src, int tid) {
    copy_cg16(sm.get<Region>(), src, tid, NCT);
    chainrt::CpAsync::commit();
}
__device__ __forceinline__ void cp_async_wait() { chainrt::CpAsync::wait_all(); }

// ------------------------------------------------------------------------------------------------ per-CTA context
struct MtRows {   // per m-tile j of a warp: the lane's A-operand byte offset
    int o[2];
    __device__ __forceinline__ int operator[](int j) const { return o[j]; }
};
template <class L>
struct Ctx {
    const G2Params* p;
    SmemArena sm;                // layout L
    MBarrierSet<L::NBAR> bars;
    PairedRing<L> ring;
    G2InRows s1;                 // this CTA's S1 input rows (fp16, contiguous; G2-level rows of 4 S1 rows)
    int warp, lane, tid, lr, kh;   // lr/kh: this lane's ldmatrix row (0..15) / 16-byte k half
    int k, L2, s0, nsl, NR, nmt, NB, nbt, nw3, nwin3, nw6, nwin6;   // s0: the CTA's first work entry, nsl entries
    mlc::PlanCtx pc;            // the launch's plan context (key mask / entry flags)
    __device__ __forceinline__ Ctx(const G2Params* p_, const void* s1_, const mlc::PlanCtx& pc_, SmemArena sm_)
        : p(p_), sm(sm_), bars(sm_.get<typename L::BARS>()), ring{bars, sm_.get<typename L::RING>(), StreamBytes(p_->ws), sm_.get<typename L::ETAB>(), 0},
          s1(s1_), pc(pc_) {}
    // the CTA's samples as work entries (uniform batch: entry e = slot e, row base e * k units; rebuilt from k, never stored)
    __device__ __forceinline__ chainrt::UniformWork<0> work() const { return chainrt::UniformWork<0>(chainrt::SampleExtent<0>(k), s0 + nsl); }
    __device__ __forceinline__ int slot(int j) const { return work().entry(s0 + j).slot; }   // batch slot of the CTA's sample j
    // row base of the CTA's first sample in the G2-level row-indexed tensors (S2 / PS0 / U0 rows; PS1: PS1_PER_ROW rows each)
    __device__ __forceinline__ int row_base() const { return work().row0(s0) * chainrt::ChainRows::kC2; }
    // the lane's ldmatrix rows of the warp's two m-tiles (clamped to the CTA's rows), once per block
    __device__ __forceinline__ MtRows mt_rows() const {
        MtRows r;
#pragma unroll
        for (int j = 0; j < 2; ++j) r.o[j] = min(16 * ((warp >> 3) + 2 * j) + lr, NR - 1);
        return r;
    }
    // their A-operand byte offsets (k half kh) in code-row view v
    template <class V>
    __device__ __forceinline__ MtRows a_rows(const V& v, const MtRows& rows) const {
        MtRows r;
#pragma unroll
        for (int j = 0; j < 2; ++j) r.o[j] = v.offset(rows.o[j], 16 * kh);
        return r;
    }
};

// m-tiles of a warp in the N16-panel GEMMs: tiles {w/8, w/8 + 2}, active when < nmt
template <class L>
__device__ __forceinline__ int mt_of(const Ctx<L>& c, int j) { return (c.warp >> 3) + 2 * j; }
template <class L>
__device__ __forceinline__ bool has_mt(const Ctx<L>& c, int j) { return mt_of(c, j) < c.nmt; }
// f(i, row, col, a) for the lane's element pairs of an m16n16 fp16 accumulator tile at (row0, col0): register i at tile row / column
// (row0 + frow, col0 + fcol), a = its fp32 pair
template <class L, class F>
__device__ __forceinline__ void tile_epilogue_rows(const Ctx<L>& c, int row0, int col0, const O16& acc, F f) {
#pragma unroll
    for (int i = 0; i < 4; ++i) f(i, row0 + f8c::frow(c.lane, i), col0 + f8c::fcol(c.lane, i), f8c::h2f(f8c::freg(acc, i)));
}
// f(i, row, col) for the lane's element-pair coordinates of an m16n16 tile at (row0, col0) (no accumulator: operand loads)
template <class L, class F>
__device__ __forceinline__ void tile_for_each(const Ctx<L>& c, int row0, int col0, F f) {
#pragma unroll
    for (int i = 0; i < 4; ++i) f(i, row0 + f8c::frow(c.lane, i), col0 + f8c::fcol(c.lane, i));
}
// a warp's 16 x 16 fp16 staging tile (16 rows x 32 B): accumulator pairs in (register i of the lane), 16 B row chunks out (lane l:
// row l / 2, chunk l % 2) -> row-major global stores of whole 16 B pieces
struct StagingTile16 {
    Codes<32> t;
    __device__ __forceinline__ void put(int i, int lane, uint v) const { t.store_elems(f8c::frow(lane, i), 2 * f8c::fcol(lane, i), v); }
    __device__ __forceinline__ uint4 chunk(int lane) const { return t.template load_elems<uint4>(lane >> 1, 16 * (lane & 1)); }
    __device__ __forceinline__ static int chunk_row(int lane) { return lane >> 1; }
    __device__ __forceinline__ static int chunk_col(int lane) { return 8 * (lane & 1); }   // its first fp16 column
};
// the same for the warp's m-tile j
template <class L, class F>
__device__ __forceinline__ void tile_epilogue(const Ctx<L>& c, int j, int col0, const O16& acc, F f) { tile_epilogue_rows(c, 16 * mt_of(c, j), col0, acc, f); }
// K5 pn_sat constants {s, b, lo, hi} of the lane's columns col0 + 2 (lane % 4) + {0, 1, 8, 9} (x scaled: the codes' scale folded in)
struct PnSatCols {
    float4 k[4];
    __device__ __forceinline__ PnSatCols(const float4* pn, int col0, int lane, float xscale) {
        const int cb = col0 + 2 * (lane & 3);
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) { k[jj] = __ldg(&pn[cb + (jj & 1) + 8 * (jj >> 1)]); k[jj].x *= xscale; }
    }
    __device__ __forceinline__ float apply(float v, int i, int e) const { return pn5(v, k[2 * (i >> 1) + e]); }   // register i, element e
};

// Software-pipelined panel GEMM (K3 / K6 Q-ops): NE ring entries from e0; entry e holds kpe(e) (<= KPE) k-steps; k-step kk of
// entry e reads the warp's NP B tiles boff(kk, pp) of the slot and its m-tiles' A at abase[j] + aoff(e, kk).
// acc[j][pp] += A * B in k-step order (same fp16 chain as the unpipelined loop).  The MMAs of entry e are issued before entry
// e+1 is awaited and its operands are loaded.
template <int N> using ic = std::integral_constant<int, N>;
// Panel GEMM (K3 / K6 Q-ops): NE ring entries from e0; entry e holds kpe(e) (<= KPE) k-steps; k-step kk of entry e reads the warp's
// NP B tiles boff(kk, pp) of the slot and its m-tiles' A from code-row view av at lane byte offset abase[j] + aoff(e, kk);
// acc[j][pp] += A * B in k-step order.
// The warp's m-tile count (0, 1, 2) selects a compile-time variant: a predicated-off QMMA still costs tensor issue bandwidth.
template <int NE, int KPE, int NP, int MT = 4, class L, class AV, class KPEf, class BOff, class AOff>
__device__ __forceinline__ void pgemm(const Ctx<L>& c, int e0, O16 (&acc)[2][NP], const AV& av, const MtRows& abase, KPEf kpe, BOff boff, AOff aoff) {
    auto run = [&](auto njc) {
        constexpr int NJ = decltype(njc)::value;
#pragma unroll
        for (int e = 0; e < NE; ++e) {
            const Tiles slot = c.ring.wait(e0 + e);
            QB b[KPE][NP];
            if (NJ > 0) {
#pragma unroll
                for (int kk = 0; kk < KPE; ++kk)
                    if (kk < kpe(e))
#pragma unroll
                        for (int pp = 0; pp < NP; ++pp) b[kk][pp] = f8c::load_qb<QB>(slot, boff(kk, pp));
            }
            c.ring.release(e0 + e, c.lane);
#pragma unroll
            for (int kk = 0; kk < KPE; ++kk)
                if (kk < kpe(e))
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        const QA a = lda_at(av, abase[j] + aoff(e, kk));
#pragma unroll
                        for (int pp = 0; pp < NP; ++pp) acc[j][pp] = bmma(a, b[kk][pp], acc[j][pp]);
                    }
        }
    };
    // one m-tile: software-pipelined (B and A operands of entry e+1 are loaded right after the MMAs of entry e are issued)
    auto run1p = [&]() {
        QB b[2][KPE][NP];
        QA a[2][KPE];
        auto load = [&](int e, int buf) {
            const Tiles slot = c.ring.wait(e0 + e);
#pragma unroll
            for (int kk = 0; kk < KPE; ++kk)
                if (kk < kpe(e))
#pragma unroll
                    for (int pp = 0; pp < NP; ++pp) b[buf][kk][pp] = f8c::load_qb<QB>(slot, boff(kk, pp));
            c.ring.release(e0 + e, c.lane);
#pragma unroll
            for (int kk = 0; kk < KPE; ++kk)
                if (kk < kpe(e)) a[buf][kk] = lda_at(av, abase[0] + aoff(e, kk));
        };
        load(0, 0);
#pragma unroll
        for (int e = 0; e < NE; ++e) {
            const int cur = e & 1;
#pragma unroll
            for (int kk = 0; kk < KPE; ++kk)
                if (kk < kpe(e))
#pragma unroll
                    for (int pp = 0; pp < NP; ++pp) acc[0][pp] = bmma(a[cur][kk], b[cur][kk][pp], acc[0][pp]);
            if (e + 1 < NE) load(e + 1, cur ^ 1);
        }
    };
    const int nj = int(has_mt(c, 0)) + int(has_mt(c, 1));   // active tiles are a prefix
    if (MT > 2 && nj == 2) run(ic<2>{});   // two m-tiles per warp only when nmt > 2
    else if (nj == 1) run1p();
    else run(ic<0>{});
}
// Same for the K4 / K5 raw fragments: NE entries of 2 B tiles per warp (K4 entry = qb_view [n-group 8][pair 2][K32][N16], the warp
// reads pair 0, 1 of its n-group ng); mac(e, b0, b1) issues the entry's MMAs
// (it loads its own A fragments: the A loads of entry e+1 are issued by pre(e+1) right after the B loads).
template <int NE, class L, class Pre, class Mac>
__device__ __forceinline__ void kgemm(const Ctx<L>& c, int e0, int ng, bool act, Pre pre, Mac mac) {
    if (!act) {   // no rows for this warp: follow the ring only (no predicated-off MMAs)
#pragma unroll 1
        for (int e = 0; e < NE; ++e) { c.ring.wait(e0 + e); c.ring.release(e0 + e, c.lane); }
        return;
    }
    FragB8 b[2][2];
    auto load = [&](int e, int buf) {
        const auto wv = f8c::qb_view<8, 2, 32, 16>(c.ring.wait(e0 + e));
        b[buf][0] = f8c::ldv(wv, {ng, 0, 0, 0});
        b[buf][1] = f8c::ldv(wv, {ng, 1, 0, 0});
        c.ring.release(e0 + e, c.lane);
        pre(e, buf);
    };
    constexpr bool PP = true;
    if (PP) load(0, 0);
#pragma unroll
    for (int e = 0; e < NE; ++e) {
        const int cur = PP ? e & 1 : 0;
        if (!PP) load(e, 0);
        mac(e, cur, b[cur][0], b[cur][1]);
        if (PP && e + 1 < NE) load(e + 1, cur ^ 1);
    }
}

// run f(integral_constant<int, n>) for n = nmt in 1..4 (loops specialised on the active m-tile count)
template <int MT, class F>
__device__ __forceinline__ void with_nmt(int nmt, F&& f) {
    if constexpr (MT == 1) { f(std::integral_constant<int, 1>{}); return; }   // compact instantiations: only the variants that can run
    if constexpr (MT == 2) {
        if (nmt == 2) f(std::integral_constant<int, 2>{});
        else f(std::integral_constant<int, 1>{});
        return;
    }
    switch (nmt) {
        case 1: f(std::integral_constant<int, 1>{}); break;
        case 2: f(std::integral_constant<int, 2>{}); break;
        case 3: f(std::integral_constant<int, 3>{}); break;
        default: f(std::integral_constant<int, 4>{}); break;
    }
}


}  // namespace g2

namespace g2split {
__device__ __forceinline__ void csync() { chainrt::NamedBarrier::sync<1, NCT>(); }      // all consumer warps
__device__ __forceinline__ void k4sync() { chainrt::NamedBarrier::sync<7, 256>(); }     // the K4 warps 0..7
// One CTA of the sample's 2-CTA cluster (rank hf): params, smem, the weight ring, the work entry and the thread's ids
struct SCtx {
    const G2sParams* __restrict__ p;
    SmemArena sm;
    Bars bars;
    Ring ring;
    int tid, warp, lane;
    int hf;               // cluster rank: padded / output rows [32hf, 32hf + 32), K5 channel half
    chainrt::WorkEntry we;     // the sample
    int L2;               // rows per sample (2k)
    mlc::PlanCtx pc;
    int batch;            // B of the launch (the G4 planner of cluster 0)
    __device__ __forceinline__ int base() const { return 32 * hf; }   // the CTA's first row
};
// B tensor of weight entry e (wait for the entry, load, release its slot): ring_k64 = K64 of n16 panel t (tiles t, t + 8),
// ring_n = the N / 16 consecutive n16 panels t.. (K32)
template <class T, class V>
__device__ __forceinline__ T ring_b(const SCtx& c, int e, V view) {
    const Tiles slot = c.ring.wait(e);
    const T b = f8c::ld_tensor<T>(view(slot));
    c.ring.release(e, c.lane);
    return b;
}
__device__ __forceinline__ QBk64 ring_k64(const SCtx& c, int e, int t) {
    return ring_b<QBk64>(c, e, [&](const Tiles& s) { return f8c::qb_k64(s, t); });
}
template <class T>
__device__ __forceinline__ T ring_n(const SCtx& c, int e, int t) {
    return ring_b<T>(c, e, [&](const Tiles& s) { return f8c::qb_n<T::extent(3) / 16>(s, t); });
}
// a warp that reads nothing of entries [e0, e0 + n) (still one release each)
__device__ __forceinline__ void ring_skip(const SCtx& c, int e0, int n) {
#pragma unroll 1
    for (int e = e0; e < e0 + n; ++e) { c.ring.wait(e); c.ring.release(e, c.lane); }
}
}  // namespace g2split
}  // namespace mlchest

// ================================================================================================ G2 blocks: K3 / K6 swin
// G2 FP8 swin blocks: K3 enc2 (PatchMerging 256 -> 128, swin C128 win16, 6 heads x 16, hard residual guards -> S2 codes for K4 / K5)
// and K6 dec0 (swin C128 win32 shift 16, guards, PatchSplatting x4 -> PS1 codes, consumer-ready encode), each in both work
// mappings:
//   g2 (whole samples per CTA): row-major e4m3 code rows, padded window rows as ldmatrix row maps, ring-fed panel GEMMs (pgemm)
//   g2split (2-CTA cluster per sample, H >= 1088): fragment-native e4m3 A buffers (MMAAlignedView F8 A), the CTA's 32 rows
// Q-ops FP8 (to_qkv, to_out, net.0, net.2, PS), attention Q.K^T / P.V FP16 with fp32 softmax row sums; op orders are the v5
// production ones in both mappings (bitwise equal PS1 codes).

namespace mlchest {
namespace g2blk {

// ------------------------------------------------------------------------------------------------ PS1 encode clamps
__device__ __forceinline__ float sqrt_ap(float x) { float y; y = chainrt::sqrt_approx(x); return y; }
// smooth (original sqrt) PS1 encode clamp in the spec op order (ref12_hc.smin_sqrt / smax_sqrt, HYBRID_SQRT.md), fp32 RN, no
// contraction; the only deviation is sqrt.approx (spec drift study: 0 PS1 code mismatches).  k = {tlo^2, thi^2, ...} (fp32 t*t)
//   smin(v, b, t): d = v - b; q = d*d; q = q + t2; r = sqrt(q); s = v + b; y = 0.5 * (s - r)      (smax: s + r)
__device__ __forceinline__ float smooth_enc(float v, float lo, float hi, const float4& k) {
    float d = __fsub_rn(v, hi);
    float r = sqrt_ap(__fadd_rn(__fmul_rn(d, d), k.y));
    const float y = __fmul_rn(0.5f, __fsub_rn(__fadd_rn(v, hi), r));
    d = __fsub_rn(y, lo);
    r = sqrt_ap(__fadd_rn(__fmul_rn(d, d), k.x));
    return __fmul_rn(0.5f, __fadd_rn(__fadd_rn(y, lo), r));
}
// PS1 encode affine (smooth: mul then add, spec pn_smooth, no fma)
__device__ __forceinline__ float ps1_affine(float y, const float4& e) { return __fadd_rn(__fmul_rn(y, e.x), e.y); }
// PS1 encode clamp (smooth sqrt): e = {mul, add, lo, hi} (only lo / hi used here), k = {tlo^2, thi^2, ..}
__device__ __forceinline__ float ps1_clamp(float v, const float4& e, const float4& k) { return smooth_enc(v, e.z, e.w, k); }

// ------------------------------------------------------------------------------------------------ window attention core
// One head of the FP16 window attention, shared by the enc2 / dec0 blocks of both work mappings (the v5 op order):
//   q *= qk scale (fp16), s = q k^T + relative-position bias (fp16 half2 table), e = 2^(...) via the fp16 polynomial
//   (ExpPoly), e *= key mask (mask(t) of key tile t, applied after the exponent), p = RN16(e / max(rowsum_f32(e), 6.2e-5)),
//   att = p v (fp16 chain).  Inputs are the raw to_qkv accumulators of the head (q scaled here); returns att (scaled by the caller).
struct WinAttn {
    struct ExpPoly {
        template <class C>
        __device__ __forceinline__ uint operator()(uint z, const C&) const {
            half2 t = __hadd2(__hmul2_rn(bitcast<half2>(z), __float2half2_rn(0.044921875f)), __float2half2_rn(1.30078125f));
            t = hmin2(hmax2(t, __float2half2_rn(1.03125f)), __float2half2_rn(1.5693359375f));
            return (bitcast<uint>(t) - 0x3C003C00u) << 5;
        }
    };
    __device__ __forceinline__ static void scale_q(O16& q, const f8c::S2x2& sq) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 a2 = f8c::h2f(f8c::freg(q, i)), sc = sq.pair(i);
            f8c::freg(q, i) = f8c::f2h(a2.x * sc.x, a2.y * sc.y);
        }
    }
    // relative-position bias of a score tile (query rows ioff + i, key columns joff + j): table entry m = j - i + (W - 1), two
    // halves per word
    template <int W>
    __device__ __forceinline__ static void add_bias(O16& s, const uint (&bt)[2][W], int joff, int ioff, int lane) {
        const int m0 = joff - ioff + 2 * (lane & 3) - (lane >> 2) + (W - 1);
        const uint* b = &bt[m0 & 1][m0 >> 1];
#pragma unroll
        for (int i = 0; i < 4; ++i) f8c::freg(s, i) = f8c::hadd2u(f8c::freg(s, i), b[4 * ((i >> 1) - (i & 1))]);
    }
    __device__ __forceinline__ static void apply_mask(O16& e, uint2 km) {
#pragma unroll
        for (int i = 0; i < 4; ++i) f8c::freg(e, i) = mlc::hm(f8c::freg(e, i), (i & 2) ? km.y : km.x);
    }
    // window 16 (enc2): one 16-key tile
    template <bool FR = true, class Mask>
    __device__ __forceinline__ static O16 win16(O16& q, O16& k, O16& v, const f8c::S2x2& sq, const uint (&bt)[2][16], int lane, Mask mask) {
        scale_q(q, sq);
        O16 s{};
        s.clear();
        s = bmma(q, k.transpose(), s);
        add_bias<16>(s, bt, 0, 0, lane);
        auto e = s.map_tensor(ExpPoly{});
        apply_mask(e, mask(0));
        auto wgt = e;
        {
            const float2 inv = hcc::rowinv_f32_sel<FR>(hcc::rowsum_f32(f8c::freg(e, 0), f8c::freg(e, 1), f8c::freg(e, 2), f8c::freg(e, 3)));
#pragma unroll
            for (int i = 0; i < 4; ++i) f8c::freg(wgt, i) = hcc::pnorm(f8c::freg(e, i), (i & 1) ? inv.y : inv.x);
        }
        O16 att{};
        att.clear();
        att = bmma(wgt, v.toggle_layout(), att);
        return att;
    }
    // window 32 (dec0): 16 queries (the query half at ioff) x two 16-key tiles
    template <bool FR = true, class Mask>
    __device__ __forceinline__ static O16 win32(O16& q, O16& k0, O16& k1, O16& v0, O16& v1, const f8c::S2x2& sq, const uint (&bt)[2][32], int ioff,
                                                int lane, Mask mask) {
        scale_q(q, sq);
        O16 s0{}, s1{};
        s0.clear(); s1.clear();
        s0 = bmma(q, k0.transpose(), s0);
        s1 = bmma(q, k1.transpose(), s1);
        add_bias<32>(s0, bt, 0, ioff, lane);
        add_bias<32>(s1, bt, 16, ioff, lane);
        auto e0 = s0.map_tensor(ExpPoly{}), e1 = s1.map_tensor(ExpPoly{});
        apply_mask(e0, mask(0));
        apply_mask(e1, mask(1));
        auto w0 = e0, w1 = e1;
        {
            const float2 inv = hcc::rowinv_f32_sel<FR>(hcc::rowsum2_f32(e0, e1));
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                f8c::freg(w0, i) = hcc::pnorm(f8c::freg(e0, i), (i & 1) ? inv.y : inv.x);
                f8c::freg(w1, i) = hcc::pnorm(f8c::freg(e1, i), (i & 1) ? inv.y : inv.x);
            }
        }
        O16 att{};
        att.clear();
        att = bmma(w0, v0.toggle_layout(), att);
        att = bmma(w1, v1.toggle_layout(), att);
        return att;
    }
};

}  // namespace g2blk

// ================================================================================================ whole-sample mode
namespace g2 {

// K3 enc2 (dec order: PatchMerging 256 -> 128, window_norm, window_attention (6 heads x 16, win16), to_out + residual + guard,
// ff_norm, net.0 + GELU, net.2 + residual + guard): S1 (fp16) -> S2 -> K4 PM codes (Q8) and K5 pn_sat codes (X8 planes 8..15);
// residual X in registers.  Warp = (n16 panel pn = w % 8, row group w / 8: m-tiles mt_of(0), mt_of(1)); attention warps w < 12 =
// (head w % 6, part w / 6: windows part, part + 2)
// S1 fp16 16 B loads per consumer thread (MAXR rows x 512 B)
template <class L> constexpr int kS1Pre = (L::MAXR * 32 + NCT - 1) / NCT;
// the consumer thread's S1 loads into registers right after the CTA setup and griddepcontrol.wait (coherent loads): all in flight
// together (Enc2Swin::load_s1 converts them)
template <class L>
__device__ __forceinline__ void load_s1_regs(const Ctx<L>& c, uint4 (&w)[kS1Pre<L>], half2& inv) {
    inv = __float2half2_rn(__ldg(&c.p->v3.inv_sa_pm));   // (a parameter: before the wait)
    { CPROBE_WCALL(2); f8c::pdl_wait(); CPROBE_WRET(2); }
    const int n = c.NR * 32;
#pragma unroll
    for (int u = 0; u < kS1Pre<L>; ++u) {
        const int i = c.tid + u * NCT;
        w[u] = i < n ? load_coherent16(c.s1, i >> 5, 8 * (i & 31)) : make_uint4(0, 0, 0, 0);
    }
}
template <int MT, class L, bool FR = true>   // FR: fast 1 / row sum (rowinv_f32_sel)
struct Enc2Swin {
    const Ctx<L>& c;
    const Dbg& dbg;
    uint (&xres)[2][4];   // the residual stream X of the warp's two m-tiles (fp16 pairs, accumulator layout)
    const uint4 (&s1pre)[kS1Pre<L>];   // the thread's S1 loads (load_s1_regs)
    const half2 inv_pm;                // fp16(1 / sA) of the PM input codes (load_s1_regs)
    const G2Params* __restrict__ p = c.p;
    const Vec3* sV = c.sm.template get<typename L::V3>().p;
    const Codes<RSA> ra = c.sm.template get<typename L::RA>();   // PM A | HID codes
    const Codes<RSN> rn = c.sm.template get<typename L::RN>();   // N1 | N2 codes
    const Codes<RST> rs = c.sm.template get<typename L::RS>();   // ATT codes
    const int pn = c.warp & 7, n0 = 16 * pn;
    MtRows arow;   // the lane's ldmatrix rows of the warp's m-tiles

    __device__ __forceinline__ void run() {
        load_s1();
        csync();
        arow = c.mt_rows();
        patch_merging();
        csync();
        window_attention();
        csync();
        to_out();
        gsync(c.warp);
        ffn_net0();
        gsync(c.warp);
        ffn_net2();
    }
    // S1 fp16 (contiguous NR x 512 B, loaded by load_s1_regs: s1pre) -> PM A codes e4m3(hmul2(S1, fp16(1/sA))) [R][272]
    __device__ __forceinline__ void load_s1() const {
        const half2 inv = inv_pm;
        const int n = c.NR * 32;
#pragma unroll
        for (int u = 0; u < kS1Pre<L>; ++u) {
            const int i = c.tid + u * NCT;
            if (i < n) ra.store_elems(i >> 5, (i & 31) * 8, make_uint2(f8c::h4_scale_q4(s1pre[u].x, s1pre[u].y, inv), f8c::h4_scale_q4(s1pre[u].z, s1pre[u].w, inv)));
        }
        c.ring.wait(E_IN);   // the input entries carry 0 bytes (ring sequence unchanged)
        c.ring.wait(E_IN + 1);
        c.ring.release(E_IN, c.lane);
        c.ring.release(E_IN + 1, c.lane);
    }
    // X = PM(S1) (fp16 registers), N1 = e4m3(window_norm(X) / sA_qkv)
    __device__ __forceinline__ void patch_merging() {
        O16 acc2[2][1];
        acc2[0][0].clear(); acc2[1][0].clear();
        pgemm<4, 2, 1, MT>(c, E_K3 + Q3_PM, acc2, ra, c.a_rows(ra, arow), [](int) { return 2; }, [&](int kk, int) { return kk * 8 + pn; },
                           [](int e, int kk) { return 64 * e + 32 * kk; });
        c.bars.wait(L::B_VEC, 0);
        const f8c::SB2 spm = f8c::load_sb(sV->pm, n0, c.lane), sn1 = f8c::load_sb(sV->n1, n0, c.lane);
#pragma unroll
        for (int j = 0; j < 2; ++j)
            if (has_mt(c, j))
                tile_epilogue(c, j, n0, acc2[j][0], [&](int i, int row, int col, float2 a) {
                    const float4 s = spm.pair(i), m = sn1.pair(i);
                    const float x0 = a.x * s.x + s.y, x1 = a.y * s.z + s.w;
                    xres[j][i] = f8c::f2h(x0, x1);
                    const unsigned short q = f8c::f2q2(x0 * m.x + m.y, x1 * m.z + m.w);
                    if (row < c.NR) rn.store_elems(row, col, q);
                });
    }
    // window_attention: to_qkv of the warp's windows (compile-time window count: no predicated-off QMMAs), win16 attention -> ATT
    __device__ __forceinline__ void window_attention() const {
        const int head = c.warp % 6, part = c.warp / 6;
        const bool attw = c.warp < 12;
        int nwl = 0;
        int aw[2];   // this lane's byte offset (replicate-clamped row, k half) of window u
        int wj[2], wlw[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int w = part + 2 * u;
            if (attw && w < c.nwin3) {
                const int j = int(w >= c.nw3) + int(w >= 2 * c.nw3) + int(w >= 3 * c.nw3), lw = w - j * c.nw3;
                wj[u] = j; wlw[u] = lw;
                aw[u] = rn.offset(j * c.L2, 0) + rn.with_map(RowClamp{0, c.L2 - 1}).lane_offset(16 * lw + c.lr, 16 * c.kh);
                nwl = u + 1;
            }
        }
        O48 acc[2];   // q | k | v
#pragma unroll
        for (int u = 0; u < 2; ++u) acc[u].clear();
        if (MT > 2 && nwl == 2) to_qkv<2>(head, aw, acc);
        else if (nwl == 1) to_qkv<1>(head, aw, acc);
        else to_qkv<0>(head, aw, acc);
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            if (u >= nwl) break;
            O16 q = panel<0>(acc[u]), k = panel<1>(acc[u]), v = panel<2>(acc[u]);
            O16 att = WinAttn::template win16<FR>(q, k, v, f8c::load_s(sV->qk, head * 16, c.lane), sV->btab[head], c.lane, [&](int) {
                return mlc::km16(mlc::lim(c.pc, c.slot(wj[u]), 5, 32 * c.L2), 16 * wlw[u], c.L2, c.lane);
            });
            const f8c::S2x2 so = f8c::load_s(sV->vo, head * 16, c.lane);
            tile_epilogue_rows(c, 16 * wlw[u], head * 16, att, [&](int i, int pr, int col, float2 a2) {
                const float2 sc = so.pair(i);
                const unsigned short qq = f8c::f2q2(a2.x * sc.x, a2.y * sc.y);
                if (pr < c.L2) rs.store_elems(wj[u] * c.L2 + pr, col, qq);
            });
        }
    }
    // q / k / v of head `head` for the warp's NWL windows: 4 k-steps of the head-half ring entries (head (h % 3) at tiles 3 (h % 3) ..)
    template <int NWL>
    __device__ __forceinline__ void to_qkv(int head, const int (&aw)[2], O48 (&acc)[2]) const {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const Tiles slot0 = c.ring.wait(E_K3 + Q3_QKV + 2 * ks);
            const Tiles slot1 = c.ring.wait(E_K3 + Q3_QKV + 2 * ks + 1);
            const Tiles slot = head < 3 ? slot0 : slot1;
            const int t0 = (head % 3) * 3;
            QBn48 b;
            if (NWL > 0) b = f8c::ld_tensor<QBn48>(f8c::qb_n<3>(slot, t0));
            c.ring.release(E_K3 + Q3_QKV + 2 * ks, c.lane);
            c.ring.release(E_K3 + Q3_QKV + 2 * ks + 1, c.lane);
#pragma unroll
            for (int u = 0; u < NWL; ++u) acc[u] = bmma(lda_at(rn, aw[u] + 32 * ks), b, acc[u]);
        }
    }
    // X1 = guard(to_out(ATT) + X) (registers), N2 = e4m3(ff_norm(X1) / sA_net0)
    __device__ __forceinline__ void to_out() {
        const hcc::G4 gk = hcc::load_g4(p->ga3, n0, c.lane);
        O16 acc2[2][1];
        acc2[0][0].clear(); acc2[1][0].clear();
        pgemm<2, 2, 1, MT>(c, E_K3 + Q3_OUT, acc2, rs, c.a_rows(rs, arow), [](int e) { return e == 0 ? 2 : 1; },
                           [&](int kk, int) { return kk * 8 + pn; }, [](int e, int kk) { return 32 * (2 * e + kk); });
        const f8c::SB2 so = f8c::load_sb(sV->out, n0, c.lane), sn2 = f8c::load_sb(sV->n2, n0, c.lane);
#pragma unroll
        for (int j = 0; j < 2; ++j)
            if (has_mt(c, j))
                tile_epilogue(c, j, n0, acc2[j][0], [&](int i, int row, int col, float2 a) {
                    const float4 s = so.pair(i), m = sn2.pair(i);
                    const float o0 = a.x * s.x + s.y, o1 = a.y * s.z + s.w;
                    const float2 x = f8c::h2f(xres[j][i]);
                    const float v0 = hcc::hguard(o0 + x.x, gk.lo(i));
                    const float v1 = hcc::hguard(o1 + x.y, gk.hi(i));
                    xres[j][i] = f8c::f2h(v0, v1);
                    if (row < c.NR) rn.store_elems(row, col, f8c::f2q2(v0 * m.x + m.y, v1 * m.z + m.w));
                });
    }
    // HID = e4m3(GELU(net.0(N2)) / sA_net2) (panels 2 pn, 2 pn + 1 of the 256 hidden channels)
    __device__ __forceinline__ void ffn_net0() const {
        O16 acc[2][2];
        acc[0][0].clear(); acc[0][1].clear(); acc[1][0].clear(); acc[1][1].clear();
        pgemm<4, 1, 2, MT>(c, E_K3 + Q3_F1, acc, rn, c.a_rows(rn, arow), [](int) { return 1; }, [&](int, int pp) { return 2 * pn + pp; },
                           [](int e, int) { return 32 * e; });
        const f8c::SB2 sf1[2] = {f8c::load_sb(sV->f1, 32 * pn, c.lane), f8c::load_sb(sV->f1, 32 * pn + 16, c.lane)};
        const float inv = sV->inv_sa_f2;
#pragma unroll
        for (int j = 0; j < 2; ++j)
            if (has_mt(c, j)) {
#pragma unroll
                for (int pp = 0; pp < 2; ++pp)
                    tile_epilogue(c, j, (2 * pn + pp) * 16, acc[j][pp], [&](int i, int row, int col, float2 a2) {
                        const float4 s = sf1[pp].pair(i);
                        const float h0 = a2.x * s.x + s.y, h1 = a2.y * s.z + s.w;
                        if (row < c.NR) ra.store_elems(row, col, f8c::f2q2(f8c::gelu1(h0) * inv, f8c::gelu1(h1) * inv));
                    });
            }
    }
    // S2 = guard(net.2(HID) + X1) -> K4 PM codes (Q8: two S2 rows per row) and K5 pn_sat codes (X8 S2 plane pn); the K4 vector block
    // replaces K3's in VEC once the constants are in registers
    __device__ __forceinline__ void ffn_net2() const {
        const float inv_sa_pm4 = __ldg(&p->v4[K4::V_MISC + 0]);
        const uint isa4 = bitcast<uint>(__float2half2_rn(inv_sa_pm4));
        const hcc::G4 gk = hcc::load_g4(p->gf3, n0, c.lane);
        const PnSatCols kp(p->pn5 + 128, n0, c.lane, 1.0f / inv_sa_pm4);   // S2:qop: pn_sat scale (s/sA_bd) * sA_pm (exact, sA_pm = 2^k)
        const Codes<RSA> q8 = c.sm.template get<typename L::Q8>();
        const Codes<16> xdst = c.sm.template get<typename L::X8S>().plane(pn & 7, L::MAXR);   // S2 channel plane pn (concat group 8 + pn)
        O16 acc2[2][1];
        acc2[0][0].clear(); acc2[1][0].clear();
        pgemm<4, 2, 1, MT>(c, E_K3 + Q3_F2, acc2, ra, c.a_rows(ra, arow), [](int) { return 2; }, [&](int kk, int) { return kk * 8 + pn; },
                           [](int e, int kk) { return 64 * e + 32 * kk; });
        const f8c::SB2 sf2 = f8c::load_sb(sV->f2, n0, c.lane);   // before the csync: VEC is overwritten right after it
        csync();   // Q8 (RN) aliases the other row group's N2 rows; X8 S2 planes (RS) alias ATT
        cp_async_vec<typename L::V4>(c.sm, p->v4, c.tid);
#pragma unroll
        for (int j = 0; j < 2; ++j)
            if (has_mt(c, j))
                tile_epilogue(c, j, n0, acc2[j][0], [&](int i, int R, int col, float2 a) {
                    const float4 s = sf2.pair(i);
                    const float2 x = f8c::h2f(xres[j][i]);
                    const float y0 = a.x * s.x + s.y, y1 = a.y * s.z + s.w;
                    if (R < c.NR) {
                        const uint s2h = f8c::f2h(hcc::hguard(y0 + x.x, gk.lo(i)), hcc::hguard(y1 + x.y, gk.hi(i)));
                        if (dbg.s2) G2Rows(dbg.s2).from_row(c.row_base() + R).store_elems(0, col, s2h);
                        const uint16_t q2 = h2_q2(s2h, isa4);   // K4 PM codes of S2 (= the S2:qop codes)
                        q8.store_elems(R >> 1, (R & 1) * 128 + col, q2);
                        const float2 sf = e4m3x2_f2(q2);
                        xdst.store_elems(R, col & 15, uint16_t(cvt4(kp.apply(sf.x, i, 0), kp.apply(sf.y, i, 1), 0.f, 0.f)));
                    }
                });
    }
};

// K6 dec0 (U0 codes -> window_norm, window_attention (6 heads x 16, win32 shift 16), to_out + residual + guard, ff_norm, net.0 +
// GELU, net.2 + residual + guard -> PatchSplatting 128 -> 256 (permuted n' = i*64 + c) -> PS1 codes (global, consumer-ready
// encode); kept rows = real rows.  Warp = (n16 panel pn, row group); attention warps w < 12 = (head w % 6, part w / 6)
template <int MT, class L, bool FR = true>   // FR: fast 1 / row sum (rowinv_f32_sel)
struct Dec0Swin {
    const Ctx<L>& c;
    unsigned char* __restrict__ ps1;
    const G2Params* __restrict__ p = c.p;
    const Vec6* sV = c.sm.template get<typename L::V6>().p;
    const Codes<RSA> ra = c.sm.template get<typename L::RA>();   // HID codes (U0 dead) | PS1 staging
    const Codes<RSN> rn = c.sm.template get<typename L::RN>();   // N1 | N2 | X2 codes
    const Codes<RST> rs = c.sm.template get<typename L::RS>();   // ATT codes
    const int pn = c.warp & 7, n0 = 16 * pn;
    uint xres[2][4];   // the residual stream of the warp's two m-tiles (fp16 pairs, accumulator layout)
    MtRows arow;       // the lane's ldmatrix rows of the warp's m-tiles

    __device__ __forceinline__ void run() {
        const half2 su = __float2half2_rn(__ldg(&p->u0_scale));
        cp_async_wait();
        csync();   // K6 vectors visible, U0 complete
        window_norm(su);
        csync();
        window_attention();
        csync();
        arow = c.mt_rows();
        to_out();
        gsync(c.warp);
        ffn_net0();
        gsync(c.warp);
        ffn_net2();
        gsync(c.warp);
        { CPROBE_TRIG(2); f8c::pdl_trigger(); }
        patch_split();
    }
    // N1 = e4m3(window_norm(U0 * s)) of the real rows (padded positions are row maps); the residual X = U0 * s of the warp's tiles
    // (RA is reused by HID while the other row group may still be in to_out)
    __device__ __forceinline__ void window_norm(half2 su) {
        const CodesClamp<RSN> u0 = c.sm.template get<typename L::U0>().with_map(RowClampHi{c.NR - 1});   // rows past NR - 1 replicate it
        for (int idx = c.tid; idx < c.NR * 16; idx += NCT) {
            const int R = idx >> 4, cg = idx & 15;
            const uint2 cw = u0.load_elems<uint2>(R, 8 * cg);
            const uint2 h0 = _cvt_e4m3x4_hx4(cw.x), h1 = _cvt_e4m3x4_hx4(cw.y);
            const uint w[4] = {bitcast<uint>(__hmul2(bitcast<half2>(h0.x), su)), bitcast<uint>(__hmul2(bitcast<half2>(h0.y), su)),
                               bitcast<uint>(__hmul2(bitcast<half2>(h1.x), su)), bitcast<uint>(__hmul2(bitcast<half2>(h1.y), su))};
            const float2* nv = sV->n1;   // {scale, bias} of channels 8 cg ..
            uint qq[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int k = 8 * cg + 4 * j;
                const float4 m0 = f8c::SB2::at(nv, k, 0, 0), m1 = f8c::SB2::at(nv, k + 2, 0, 0);   // channel pairs (k, k + 1), (k + 2, k + 3)
                const float2 a = f8c::h2f(w[2 * j]), b = f8c::h2f(w[2 * j + 1]);
                qq[j] = f8c::pack_q4(f8c::f2q2(a.x * m0.x + m0.y, a.y * m0.z + m0.w), f8c::f2q2(b.x * m1.x + m1.y, b.y * m1.z + m1.w));
            }
            rn.store_elems(R, 8 * cg, make_uint2(qq[0], qq[1]));
        }
#pragma unroll
        for (int j = 0; j < 2; ++j)
            tile_for_each(c, 16 * mt_of(c, j), n0, [&](int i, int row, int col) {
                const uint2 hx = _cvt_e4m3x4_hx4(u0.load_elems<unsigned short>(u0.map(row), col));
                xres[j][i] = bitcast<uint>(__hmul2(bitcast<half2>(hx.x), su));
            });
    }
    // window_attention.  Windows of a part: nw6 = 3 (one sample, k >= 25): part 0 = {1} (2 query halves), part 1 = {0, 2} (1 each);
    // otherwise part p = {p, p + 2}.  L2 > 32 (one sample per CTA): part p = the query halves of rows >= 32p (v5 CTA hf = p, its
    // k-step order), windows {p, p + 1} (window 1 holds rows of both: its K/V is computed once per part, in that part's order).
    // Every active window of a part has exactly one query half of that part: its q tile uses the A fragment of that half (qsel).
    __device__ __forceinline__ void window_attention() const {
        const int head = c.warp % 6, part = c.warp / 6;
        const bool attw = c.warp < 12, useB = c.L2 > 32;
        int nwl = 0;
        int ak[2][2];   // this lane's byte offset (replicate-clamped row, k half) of query half kt of window u
        bool qsel[2];
        int wj[2], wlw[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int w = useB ? part + u : part + 2 * u;
            const int j = int(w >= c.nw6) + int(w >= 2 * c.nw6) + int(w >= 3 * c.nw6), lw = w - j * c.nw6;
            wj[u] = j; wlw[u] = lw;
            bool any = false;
#pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                const int P0 = 32 * lw - 16 + 16 * kt;   // query half kt of the window holds kept rows (of this part)?
                ak[u][kt] = rn.offset(j * c.L2, 0) + rn.with_map(RowClamp{0, c.L2 - 1}).lane_offset(32 * lw + 16 * kt + c.lr - 16, 16 * c.kh);
                const bool need = attw && w < c.nwin6 && P0 + 16 > 0 && P0 < c.L2 && (!useB || int(P0 >= 32) == part);
                if (kt == 1) qsel[u] = need;
                any = any || need;
            }
            if (any) nwl = u + 1;
        }
        if (MT > 2 && nwl == 2) attention<2>(head, part, ak, qsel, wj, wlw);
        else if (nwl == 1) attention<1>(head, part, ak, qsel, wj, wlw);
        else attention<0>(head, part, ak, qsel, wj, wlw);
    }
    // the win32 attention of the warp's NWL windows (compile-time count: no predicated-off MMAs) -> ATT
    template <int NWL>
    __device__ __forceinline__ void attention(int head, int part, const int (&ak)[2][2], const bool (&qsel)[2], const int (&wj)[2], const int (&wlw)[2]) const {
        O16 acc[2][5];   // k0 k1 v0 v1 q
        to_qkv<NWL>(head, part, ak, qsel, acc);
        const f8c::S2x2 sq = f8c::load_s(sV->qk, head * 16, c.lane);
        const f8c::S2x2 so = f8c::load_s(sV->vo, head * 16, c.lane);
#pragma unroll
        for (int u = 0; u < NWL; ++u) {
            const int qh = qsel[u] ? 1 : 0;
            O16 qv = acc[u][4];
            O16 att = WinAttn::template win32<FR>(qv, acc[u][0], acc[u][1], acc[u][2], acc[u][3], sq, sV->btab[head], 16 * qh, c.lane, [&](int t) {
                return mlc::km16(mlc::lim(c.pc, c.slot(wj[u]), 5, 32 * c.L2), t ? 32 * wlw[u] : 32 * wlw[u] - 16, c.L2, c.lane);
            });
            tile_epilogue_rows(c, 32 * wlw[u] - 16 + 16 * qh, head * 16, att, [&](int i, int P, int col, float2 a) {
                const float2 sc = so.pair(i);
                const unsigned short qq = f8c::f2q2(a.x * sc.x, a.y * sc.y);
                if (P >= 0 && P < c.L2) rs.store_elems(wj[u] * c.L2 + P, col, qq);
            });
        }
    }
    // to_qkv of the NWL windows (stream entry e6 = k-step e6 & 3; entries 4, 5 = k-steps 0, 1 again, part order 0,1,2,3 | 2,3,0,1)
    template <int NWL>
    __device__ __forceinline__ void to_qkv(int head, int part, const int (&ak)[2][2], const bool (&qsel)[2], O16 (&acc)[2][5]) const {
        const bool useB = c.L2 > 32;
        const int mys = useB ? part : 0;   // k-step order of this warp
#pragma unroll
        for (int u = 0; u < NWL; ++u)
#pragma unroll
            for (int i = 0; i < 5; ++i) acc[u][i].clear();
#pragma unroll
        for (int e6 = 0; e6 < 6; ++e6) {
            if (e6 >= 4 && !useB) break;
            const int e0 = E_K6 + Q6_QKV + 2 * e6, ks = e6 < 4 ? e6 : e6 - 4;
            const bool use = mys == 0 ? e6 < 4 : e6 >= 2;
            const Tiles slot0 = c.ring.wait(e0);
            const Tiles slot1 = c.ring.wait(e0 + 1);
            const Tiles slot = head < 3 ? slot0 : slot1;
            const int t0 = (head % 3) * 3;
            if (NWL > 0 && use) {
                const QBn48 b = f8c::ld_tensor<QBn48>(f8c::qb_n<3>(slot, t0));
                const QB bq = panel<0>(b), bk = panel<1>(b), bv = panel<2>(b);
                c.ring.release(e0, c.lane);
                c.ring.release(e0 + 1, c.lane);
#pragma unroll
                for (int u = 0; u < NWL; ++u) {
                    const QA a0 = lda_at(rn, ak[u][0] + 32 * ks), a1 = lda_at(rn, ak[u][1] + 32 * ks);
                    acc[u][4] = bmma(qsel[u] ? a1 : a0, bq, acc[u][4]);
                    acc[u][0] = bmma(a0, bk, acc[u][0]);
                    acc[u][1] = bmma(a1, bk, acc[u][1]);
                    acc[u][2] = bmma(a0, bv, acc[u][2]);
                    acc[u][3] = bmma(a1, bv, acc[u][3]);
                }
            } else {
                c.ring.release(e0, c.lane);
                c.ring.release(e0 + 1, c.lane);
            }
        }
    }
    // X1 = guard(to_out(ATT) + X), N2 = e4m3(ff_norm(X1) / sA_net0)
    __device__ __forceinline__ void to_out() {
        const hcc::G4 gk = hcc::load_g4(p->ga6, n0, c.lane);
        O16 acc2[2][1];
        acc2[0][0].clear(); acc2[1][0].clear();
        pgemm<2, 2, 1, MT>(c, E_K6 + Q6_OUT, acc2, rs, c.a_rows(rs, arow), [](int e) { return e == 0 ? 2 : 1; },
                           [&](int kk, int) { return kk * 8 + pn; }, [](int e, int kk) { return 32 * (2 * e + kk); });
        const f8c::SB2 so = f8c::load_sb(sV->out, n0, c.lane), sn2 = f8c::load_sb(sV->n2, n0, c.lane);
#pragma unroll
        for (int j = 0; j < 2; ++j)
            if (has_mt(c, j))
                tile_epilogue(c, j, n0, acc2[j][0], [&](int i, int row, int col, float2 a) {
                    const float4 s = so.pair(i), m = sn2.pair(i);
                    const float o0 = a.x * s.x + s.y, o1 = a.y * s.z + s.w;
                    const float2 x = f8c::h2f(xres[j][i]);
                    const float v0 = hcc::hguard(o0 + x.x, gk.lo(i));
                    const float v1 = hcc::hguard(o1 + x.y, gk.hi(i));
                    xres[j][i] = f8c::f2h(v0, v1);
                    if (row < c.NR) rn.store_elems(row, col, f8c::f2q2(v0 * m.x + m.y, v1 * m.z + m.w));
                });
    }
    // HID = e4m3(GELU(net.0(N2)) / sA_net2) (RA: U0 is dead)
    __device__ __forceinline__ void ffn_net0() const {
        O16 acc[2][2];
        acc[0][0].clear(); acc[0][1].clear(); acc[1][0].clear(); acc[1][1].clear();
        pgemm<4, 1, 2, MT>(c, E_K6 + Q6_F1, acc, rn, c.a_rows(rn, arow), [](int) { return 1; }, [&](int, int pp) { return 2 * pn + pp; },
                           [](int e, int) { return 32 * e; });
        const f8c::SB2 sf1[2] = {f8c::load_sb(sV->f1, 32 * pn, c.lane), f8c::load_sb(sV->f1, 32 * pn + 16, c.lane)};
        const float inv = sV->inv_sa_f2;
#pragma unroll
        for (int j = 0; j < 2; ++j)
            if (has_mt(c, j)) {
#pragma unroll
                for (int pp = 0; pp < 2; ++pp)
                    tile_epilogue(c, j, (2 * pn + pp) * 16, acc[j][pp], [&](int i, int row, int col, float2 a2) {
                        const float4 s = sf1[pp].pair(i);
                        const float h0 = a2.x * s.x + s.y, h1 = a2.y * s.z + s.w;
                        if (row < c.NR) ra.store_elems(row, col, f8c::f2q2(f8c::gelu1(h0) * inv, f8c::gelu1(h1) * inv));
                    });
            }
    }
    // X2 = e4m3(guard(net.2(HID) + X1) / sA_ps) (RN)
    __device__ __forceinline__ void ffn_net2() const {
        const hcc::G4 gk = hcc::load_g4(p->gf6, n0, c.lane);
        const float inv = sV->inv_sa_ps;
        O16 acc2[2][1];
        acc2[0][0].clear(); acc2[1][0].clear();
        pgemm<4, 2, 1, MT>(c, E_K6 + Q6_F2, acc2, ra, c.a_rows(ra, arow), [](int) { return 2; }, [&](int kk, int) { return kk * 8 + pn; },
                           [](int e, int kk) { return 64 * e + 32 * kk; });
        const f8c::SB2 sf2 = f8c::load_sb(sV->f2, n0, c.lane);
#pragma unroll
        for (int j = 0; j < 2; ++j)
            if (has_mt(c, j))
                tile_epilogue(c, j, n0, acc2[j][0], [&](int i, int row, int col, float2 a) {
                    const float4 s = sf2.pair(i);
                    const float2 x = f8c::h2f(xres[j][i]);
                    const float y0 = a.x * s.x + s.y, y1 = a.y * s.z + s.w;
                    const float x0 = hcc::hguard(y0 + x.x, gk.lo(i)), x1 = hcc::hguard(y1 + x.y, gk.hi(i));
                    if (row < c.NR) rn.store_elems(row, col, f8c::f2q2(x0 * inv, x1 * inv));
                });
    }
    // PatchSplatting (128 -> 256, permuted n' = i*64 + c) -> PS1 = rn16(clamp(affine(y)) * PS1.abi_scale) -> global through the
    // warp's 16 x 16 staging tile (512 B in the row group's first m-tile of RA: its HID rows are dead, the other group only touches its own)
    __device__ __forceinline__ void patch_split() const {
        const float4* senc = *c.sm.template get<typename L::ENC>();
        const float4* sk = *c.sm.template get<typename L::ENCK>();
        O16 acc[2][2];
        acc[0][0].clear(); acc[0][1].clear(); acc[1][0].clear(); acc[1][1].clear();
        pgemm<4, 1, 2, MT>(c, E_K6 + Q6_PS, acc, rn, c.a_rows(rn, arow), [](int) { return 1; }, [&](int, int pp) { return 2 * pn + pp; }, [](int e, int) { return 32 * e; });
        const f8c::SB2 sps[2] = {f8c::load_sb(sV->ps, 32 * pn, c.lane), f8c::load_sb(sV->ps, 32 * pn + 16, c.lane)};
        static_assert(8 * 512 <= 16 * RSA, "8 warps' PS1 staging fits one m-tile of RA");
        const StagingTile16 stc{Codes<32>(ra.data(16 * mt_of(c, 0))).from_row(16 * (c.warp & 7))};
        const float ps1s = __ldg(&p->ps1_scale);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (!has_mt(c, j)) break;
            const int mt = mt_of(c, j);
#pragma unroll
            for (int pp = 0; pp < 2; ++pp) {
                const int ip = (2 * pn + pp) >> 2, cc0 = ((2 * pn + pp) & 3) * 16;
                tile_epilogue_rows(c, 0, cc0, acc[j][pp], [&](int i, int, int cc, float2 a) {
                    const float4 sc = sps[pp].pair(i);
                    const float4 e0 = senc[cc], e1 = senc[cc + 1];
                    float v0 = ps1_affine(a.x * sc.x + sc.y, e0), v1 = ps1_affine(a.y * sc.z + sc.w, e1);
                    v0 = ps1_clamp(v0, e0, sk[cc]);
                    v1 = ps1_clamp(v1, e1, sk[cc + 1]);
                    stc.put(i, c.lane, f8c::f2h(__fmul_rn(v0, ps1s), __fmul_rn(v1, ps1s)));
                });
                __syncwarp();
                const int R = 16 * mt + StagingTile16::chunk_row(c.lane);
                if (R < c.NR) {
                    const int sj = R / c.L2, si = R - sj * c.L2;   // sample j of the CTA, its row si
                    S1Rows(ps1).from_row(c.work().row0(c.s0 + sj) * chainrt::ChainRows::kS1 + PS1_PER_ROW * si + ip)
                        .store_elems(0, cc0 + StagingTile16::chunk_col(c.lane), stc.chunk(c.lane));
                }
                __syncwarp();
            }
        }
    }
};

}  // namespace g2

// ================================================================================================ split mode
namespace g2split {

// K3 enc2 of the CTA's padded rows [32hf, 32hf + 32) (all 16 consumer warps): S1 -> PatchMerging -> W-MSA win16 -> to_out ->
// FFN -> S2 -> K4 PM codes (Q8) and K5 pn_sat codes (own channel half: X8, the peer's: staging).  warp = (n16 tile pn, m-tile mt)
struct Enc2Swin {
    const SCtx& c;
    const Dbg& dbg;
    const Vec3* sV = c.sm.get<SLay::V3>().p;
    // fragment-native e4m3 A buffers (MMAAlignedView F8 A, IN | ATT | HID share A_IN): q* for the MMA A loads, w* for the code stores
    const f8c::QABufRd qIN = f8c::qa_rd<K3::PMK>(in_buf(), K3::MR), qN = f8c::qa_rd<K3::C>(n_buf(), K3::MR),
                       qATT = f8c::qa_rd<K3::INNER>(in_buf(), K3::MR), qHID = f8c::qa_rd<K3::HID>(in_buf(), K3::MR);
    const f8c::QABufWr wIN = f8c::qa_wr<K3::PMK>(in_buf(), K3::MR), wN = f8c::qa_wr<K3::C>(n_buf(), K3::MR),
                       wATT = f8c::qa_wr<K3::INNER>(in_buf(), K3::MR), wHID = f8c::qa_wr<K3::HID>(in_buf(), K3::MR);
    const int base = c.base(), nrows = (c.L2 - base < K3::MR) ? (c.L2 - base) : K3::MR;
    const float inv_sa_pm3 = __ldg(&c.p->v3.inv_sa_pm);
    const float inv_sa_pm4 = __ldg(&c.p->k4.vec[K4::V_MISC + 0]);
    const int pn = c.warp % 8, mt = c.warp / 8, n0 = pn * 16, r0 = mt * 16;
    uint xres3[4];   // X, then X1 (the residuals; fp16 pairs in fragment order)

    __device__ __forceinline__ void run() {
        { CPROBE_WCALL(2); f8c::pdl_wait(); CPROBE_WRET(2); }
        load_s1();
        gsync();
        patch_merging();
        // window 1 (m-tile 1) reads the replicate rows m-tile 0 wrote
        if (mt == 0) { __threadfence_block(); chainrt::NamedBarrier::arrive<6, 512>(); }
        gsync();
        if (mt == 1) chainrt::NamedBarrier::sync<6, 512>();
        window_attention();
        gsync();
        to_out();
        const QBn32 f1 = ring_n<QBn32>(c, E_K3 + K3::CH_F1, 2 * pn);
        // ATT and HID share A_IN but have different row strides (96 and 256): a group's HID writes overlap the other group's ATT
        // rows, so both row groups must finish to_out reads before either starts the FFN epilogue
        csync();
        ffn_net0(f1);
        const QBk64 f2 = ring_k64(c, E_K3 + K3::CH_F2, pn);
        gsync();
        ffn_net2(f2);
        PeerSmem::fence_async();   // generic writes of Q8 / X8 / staging -> async-proxy reads (bulk copies)
    }
    __device__ __forceinline__ void gsync() const { chainrt::NamedBarrier::sync<256>(3 + c.warp / 8); }   // the warp's row group
    __device__ __forceinline__ void* in_buf() const { return c.sm.get<SLay::IN>().data(); }
    __device__ __forceinline__ void* n_buf() const { return c.sm.get<SLay::N>().data(); }
    // S1 -> e4m3 PM A codes (row group g: its 16 S1 rows [16][PMK fp16] from input entry g)
    __device__ __forceinline__ void load_s1() const {
        const int grp = c.warp / 8, gt = c.tid % 256;
        const int rows = min(16, nrows - 16 * grp);
        const Tiles slot = c.ring.wait(E_IN + grp);
        const half2 inv = __float2half2_rn(inv_sa_pm3);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = gt + i * 256, rl = idx / 32, ch = idx % 32, r = 16 * grp + rl;
            const uint4 w = rl < rows ? slot.load_elems<uint4>(rl, 16 * ch) : make_uint4(0, 0, 0, 0);
            wIN.store_packed_to({r, ch * 8}, f8c::h4_scale_q4(w.x, w.y, inv));
            wIN.store_packed_to({r, ch * 8 + 4}, f8c::h4_scale_q4(w.z, w.w, inv));
        }
        c.ring.release(E_IN, c.lane);
        c.ring.release(E_IN + 1, c.lane);
    }
    // X = PM(S1) (fp16 regs), N1 codes (+ the replicate-pad rows past the sample's last row)
    __device__ __forceinline__ void patch_merging() {
        O16 acc{};
        acc.clear();
        QAk64 a = f8c::load_qa<QAk64>(qIN, mt, 0);
        QBk64 b = ring_k64(c, E_K3 + K3::CH_PM, pn);
#pragma unroll
        for (int cc = 0; cc < 4; ++cc) {
            acc = bmma(a, b, acc);
            if (cc < 3) {
                a = f8c::load_qa<QAk64>(qIN, mt, 2 * cc + 2);
                b = ring_k64(c, E_K3 + K3::CH_PM + cc + 1, pn);
            }
        }
        c.bars.wait(B_VEC, 0);
        const f8c::SB2 spm = f8c::load_sb(sV->pm, n0, c.lane), sn1 = f8c::load_sb(sV->n1, n0, c.lane);
        const int qb = wN.frag_c_base({r0, n0}, c.lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = r0 + f8c::frow(c.lane, i), col = n0 + f8c::fcol(c.lane, i);
            const float4 s = spm.pair(i), m = sn1.pair(i);
            const float2 a = f8c::h2f(f8c::freg(acc, i));
            const float x0 = a.x * s.x + s.y, x1 = a.y * s.z + s.w;
            xres3[i] = f8c::f2h(x0, x1);
            const unsigned short q = f8c::f2q2(x0 * m.x + m.y, x1 * m.z + m.w);
            if (row < nrows) {
                wN.store_at_byte(qb + f8c::QABufWr::frag_c_byte(i), q);
                if (base + row == c.L2 - 1)
                    // (replicate-pad rows, cold: closed-form byte offset; wN.store_elems_to<uint16_t> unrolls this loop to +56 instr)
                    for (int qd = nrows; qd < K3::MR; ++qd) wN.store_at_byte(f8c::qa_off(K3::C, qd, col), q);
            }
        }
    }
    // ATT codes = W-MSA of window mt, head pn - 2 mt (warps without a head only release the to_qkv entries)
    __device__ __forceinline__ void window_attention() const {
        const int head = pn - 2 * mt;
        if (head < 0 || head >= K3::HEADS) { ring_skip(c, E_K3 + K3::CH_QKV, 4); return; }
        O16 q{}, k{}, v{};
        to_qkv(head, q, k, v);
        const O16 att = WinAttn::win16(q, k, v, f8c::load_s(sV->qk, head * K3::D, c.lane), sV->btab[head], c.lane, [&](int) {
            return mlc::km16(mlc::lim(c.pc, c.we.slot, 5, 32 * c.L2), base + 16 * mt, c.L2, c.lane);
        });
        const int qb = wATT.frag_c_base({mt * K3::WIN, head * K3::D}, c.lane);
        const f8c::S2x2 so = f8c::load_s(sV->vo, head * K3::D, c.lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 a2 = f8c::h2f(f8c::freg(att, i)), sc = so.pair(i);
            wATT.store_at_byte(qb + f8c::QABufWr::frag_c_byte(i), f8c::f2q2(a2.x * sc.x, a2.y * sc.y));
        }
    }
    __device__ __forceinline__ void to_qkv(int head, O16& q, O16& k, O16& v) const {
        O48 qkv{};
        qkv.clear();
        QA a = f8c::load_qa<QA>(qN, mt, 0);
        QBn48 b = ring_n<QBn48>(c, E_K3 + K3::CH_QKV, head * 3);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            qkv = bmma(a, b, qkv);
            if (ks < 3) {
                a = f8c::load_qa<QA>(qN, mt, ks + 1);
                b = ring_n<QBn48>(c, E_K3 + K3::CH_QKV + ks + 1, head * 3);
            }
        }
        q = panel<0>(qkv);
        k = panel<1>(qkv);
        v = panel<2>(qkv);
    }
    // X1 = hguard(X + to_out(ATT)); N2 codes
    __device__ __forceinline__ void to_out() {
        const int qb = wN.frag_c_base({r0, n0}, c.lane);
        const f8c::SB2 so = f8c::load_sb(sV->out, n0, c.lane), sn2 = f8c::load_sb(sV->n2, n0, c.lane);
        const hcc::G4 gk = hcc::load_g4(c.p->ga3, n0, c.lane);
        O16 acc{};
        acc.clear();
        {
            const QAk96 a = f8c::load_qa<QAk96>(qATT, mt, 0);
            acc = bmma(a.template slice<16, 1, 16, 64>(), ring_k64(c, E_K3 + K3::CH_OUT, pn), acc);
            acc = bmma(a.template slice<16, 1, 16, 32>({0, 0, 0, 64}), ring_n<QB>(c, E_K3 + K3::CH_OUT + 1, pn), acc);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 s = so.pair(i), m = sn2.pair(i);
            const float2 a = f8c::h2f(f8c::freg(acc, i));
            const float o0 = a.x * s.x + s.y, o1 = a.y * s.z + s.w;
            const float2 x = f8c::h2f(xres3[i]);
            const float v0 = hcc::hguard(o0 + x.x, gk.lo(i));
            const float v1 = hcc::hguard(o1 + x.y, gk.hi(i));
            xres3[i] = f8c::f2h(v0, v1);
            wN.store_at_byte(qb + f8c::QABufWr::frag_c_byte(i), f8c::f2q2(v0 * m.x + m.y, v1 * m.z + m.w));
        }
    }
    // HID codes = GELU(net.0(N2)) (the warp's two n16 tiles 2pn, 2pn + 1); b = the first k-step's B (loaded before the csync)
    __device__ __forceinline__ void ffn_net0(const QBn32& b0) const {
        O32 acc2{};
        acc2.clear();
        const f8c::SB2 sf1[2] = {f8c::load_sb(sV->f1, 32 * pn, c.lane), f8c::load_sb(sV->f1, 32 * pn + 16, c.lane)};
        QA a = f8c::load_qa<QA>(qN, mt, 0);
        QBn32 b = b0;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            acc2 = bmma(a, b, acc2);
            if (ks < 3) {
                a = f8c::load_qa<QA>(qN, mt, ks + 1);
                b = ring_n<QBn32>(c, E_K3 + K3::CH_F1 + ks + 1, 2 * pn);
            }
        }
        const O16 acc[2] = {panel<0>(acc2), panel<1>(acc2)};
        const float inv = sV->inv_sa_f2;
#pragma unroll
        for (int pp = 0; pp < 2; ++pp) {
            const int qb = wHID.frag_c_base({r0, (2 * pn + pp) * 16}, c.lane);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 s = sf1[pp].pair(i);
                const float2 a2 = f8c::h2f(f8c::freg(acc[pp], i));
                const float h0 = a2.x * s.x + s.y, h1 = a2.y * s.z + s.w;
                wHID.store_at_byte(qb + f8c::QABufWr::frag_c_byte(i), f8c::f2q2(f8c::gelu1(h0) * inv, f8c::gelu1(h1) * inv));
            }
        }
    }
    // K5 pn_sat constants of the lane's S2 channels cb, cb+1, cb+8, cb+9 (cb = n0 + 2 (lane & 3); concat channels 128 + ..),
    // scale (s / sA_bd) * sA_pm (applied to the K4 PM codes; exact, sA_pm = 2^k)
    __device__ __forceinline__ void k5_pn_sat(float4 (&kp)[4]) const {
        const int cb = n0 + 2 * (c.lane & 3);
#pragma unroll
        for (int j = 0; j < 4; ++j) kp[j] = __ldg(&c.p->pn5[128 + cb + (j & 1) + 8 * (j >> 1)]);
        const float sa_pm = 1.0f / inv_sa_pm4;
#pragma unroll
        for (int j = 0; j < 4; ++j) kp[j].x *= sa_pm;
    }
    // S2 = hguard(X1 + net.2(HID)) -> K4 PM codes (Q8 rows of this CTA's PM rows) and K5 pn_sat codes (X8 planes 4.. of the own
    // channel half | staging for the peer)
    __device__ __forceinline__ void ffn_net2(const QBk64& b0) const {
        const int p0 = k4_p0(c.hf), npmr = k4_npmr(c.hf, c.L2 / 2);
        const uint isa4 = bitcast<uint>(__float2half2_rn(inv_sa_pm4));
        const f8c::SB2 sf2 = f8c::load_sb(sV->f2, n0, c.lane);
        const hcc::G4 gk = hcc::load_g4(c.p->gf3, n0, c.lane);
        float4 kp[4];
        k5_pn_sat(kp);
        const bool own = (pn >> 2) == c.hf;                        // S2 channels 64hf.. are this CTA's K5 groups
        const Codes<16> xdst = own ? c.sm.get<SLay::X8>().plane(4 + (pn & 3), 52) : c.sm.get<SLay::STS2>().plane(pn & 3, 32);
        const int xrow0 = own ? 0 : base;                          // X8 rows are global rows; staging rows are local
        O16 acc{};
        acc.clear();
        QAk64 a = f8c::load_qa<QAk64>(qHID, mt, 0);
        QBk64 b = b0;
#pragma unroll
        for (int cc = 0; cc < 4; ++cc) {
            acc = bmma(a, b, acc);
            if (cc < 3) {
                a = f8c::load_qa<QAk64>(qHID, mt, 2 * cc + 2);
                b = ring_k64(c, E_K3 + K3::CH_F2 + cc + 1, pn);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = r0 + f8c::frow(c.lane, i), col = n0 + f8c::fcol(c.lane, i);
            const float4 s = sf2.pair(i);
            const float2 a = f8c::h2f(f8c::freg(acc, i)), x = f8c::h2f(xres3[i]);
            const float y0 = a.x * s.x + s.y, y1 = a.y * s.z + s.w;
            if (row < nrows) {
                const uint s2h = f8c::f2h(hcc::hguard(y0 + x.x, gk.lo(i)), hcc::hguard(y1 + x.y, gk.hi(i)));
                const int R = base + row;
                if (dbg.s2) G2Rows(dbg.s2).from_row(c.we.row0 * chainrt::ChainRows::kC2 + R).store_elems(0, col, s2h);
                const int lp = (R >> 1) - p0;
                const uint16_t q2 = h2_q2(s2h, isa4);   // K4 PM codes of S2 (= the S2:qop codes)
                if (lp >= 0 && lp < npmr) c.sm.get<SLay::Q8>().store_elems(lp, (R & 1) * K3::C + col, q2);
                const float2 sf = e4m3x2_f2(q2);
                const int j0 = 2 * (i >> 1);
                const uint32_t code = cvt4(pn5(sf.x, kp[j0]), pn5(sf.y, kp[j0 + 1]), 0.f, 0.f);
                xdst.store_elems(R - xrow0, col & 15, uint16_t(code));
            }
        }
    }
};

// K6 dec0 of the CTA's output rows [32hf, 32hf + 32) (all 16 consumer warps): U0 -> window_norm -> W-MSA win32 shift 16 ->
// to_out -> FFN -> PatchSplatting -> PS1 codes.  warp = (n16 tile pn, row group grp = output m-tile)
struct Dec0Swin {
    const SCtx& c;
    void* __restrict__ ps1;
    const K6::Vec* sV = c.sm.get<SLay::V6>().p;
    const Codes<16> xr = c.sm.get<SLay::X>();   // raw fp16 rows of the 32 output rows, [C / 8][MR][16 B]
    // fragment-native e4m3 A buffers (MMAAlignedView F8 A; q* MMA A loads, w* code stores):
    // N1 [NPOS][C] | HID [MR][HID] (aliases N1) | ATT [MR][INNER] | N2 [MR][C] | X2 [MR][C] (aliases N2)
    const f8c::QABufRd qN1 = f8c::qa_rd<K6::C>(buf<SLay::N1>(), K6::NPOS), qHID = f8c::qa_rd<K6::HID>(buf<SLay::N1>(), K6::MR),
                       qATT = f8c::qa_rd<K6::INNER>(buf<SLay::ATT>(), K6::MR), qN2 = f8c::qa_rd<K6::C>(buf<SLay::N2>(), K6::MR),
                       qX2 = f8c::qa_rd<K6::C>(buf<SLay::N2>(), K6::MR);
    const f8c::QABufWr wN1 = f8c::qa_wr<K6::C>(buf<SLay::N1>(), K6::NPOS), wHID = f8c::qa_wr<K6::HID>(buf<SLay::N1>(), K6::MR),
                       wATT = f8c::qa_wr<K6::INNER>(buf<SLay::ATT>(), K6::MR), wN2 = f8c::qa_wr<K6::C>(buf<SLay::N2>(), K6::MR),
                       wX2 = f8c::qa_wr<K6::C>(buf<SLay::N2>(), K6::MR);
    const K6::Dec0Params* p6 = &c.p->k6;
    const int base = c.base(), nrows = (c.L2 - base < K6::MR) ? (c.L2 - base) : K6::MR;
    const int grp = c.warp / 8, pn = c.warp % 8, r0 = 16 * grp, n0 = pn * 16;
    uint xres[4];   // U0, then X1 (the residuals; fp16 pairs in fragment order)

    __device__ __forceinline__ void run() {
        window_norm(c.hf);   // the own U0 channel half first, the peer's when it landed
        gsync();
        O16 q{}, k0{}, k1{}, v0{}, v1{};
        q.clear(); k0.clear(); k1.clear(); v0.clear(); v1.clear();
        to_qkv(0, 2, q, k0, k1, v0, v1);
        c.bars.wait(B_XU, 0);
        window_norm(1 - c.hf);
        gsync();
        to_qkv(2, 4, q, k0, k1, v0, v1);
        window_attention(q, k0, k1, v0, v1);
        gsync();
        to_out();
        const QBn32 f1 = ring_n<QBn32>(c, E_K6 + K6::CH_F1, 2 * pn);
        gsync();
        ffn_net0(f1);
        const QBk64 f2 = ring_k64(c, E_K6 + K6::CH_F2, pn);
        gsync();
        ffn_net2(f2);
        const QBn32 fp = ring_n<QBn32>(c, E_K6 + K6::CH_PS, 2 * pn);
        gsync();
        { CPROBE_TRIG(2); f8c::pdl_trigger(); }   // PDL trigger (placement: kernels/g2.cuh)
        patch_split(fp);
    }
    __device__ __forceinline__ void gsync() const { chainrt::NamedBarrier::sync<256>(3 + c.warp / 8); }   // the warp's row group
    template <class R>
    __device__ __forceinline__ void* buf() const { return c.sm.get<R>().data(); }
    __device__ __forceinline__ int head() const { return pn - 2 * grp; }
    __device__ __forceinline__ bool attention_warp() const { return head() >= 0 && head() < K6::HEADS; }
    // N1 = e4m3(window_norm(U0) / sA) of the window rows; raw fp16 rows of the group's 16 output rows (U0 channel plane pl)
    __device__ __forceinline__ void window_norm(int pl) const {
        const int idx = c.tid % 256 + pl * 256, qq0 = 32 * grp + idx % 32, ch = idx / 32;
        const int r = base + qq0 - K6::PAD_TOP;
        const int src = min(max(r, 0), c.L2 - 1);
        const uint2 cw = c.sm.get<SLay::U0>().plane(ch >> 3, 52).template load_elems<uint2>(src, 8 * (ch & 7));
        const half2 su = __float2half2_rn(__ldg(&c.p->u0_scale));
        const uint2 h0 = _cvt_e4m3x4_hx4(cw.x), h1 = _cvt_e4m3x4_hx4(cw.y);
        uint4 raw;
        raw.x = bitcast<uint>(__hmul2(bitcast<half2>(h0.x), su)); raw.y = bitcast<uint>(__hmul2(bitcast<half2>(h0.y), su));
        raw.z = bitcast<uint>(__hmul2(bitcast<half2>(h1.x), su)); raw.w = bitcast<uint>(__hmul2(bitcast<half2>(h1.y), su));
        const uint w[4] = {raw.x, raw.y, raw.z, raw.w};
        const float2* nv = sV->n1;   // {scale, bias} of channels 8 ch ..
        uint qq[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float4 m0 = f8c::SB2::at(nv, 8 * ch + 4 * j, 0, 0), m1 = f8c::SB2::at(nv, 8 * ch + 4 * j + 2, 0, 0);
            const float2 a = f8c::h2f(w[2 * j]), b = f8c::h2f(w[2 * j + 1]);
            qq[j] = f8c::pack_q4(f8c::f2q2(a.x * m0.x + m0.y, a.y * m0.z + m0.w), f8c::f2q2(b.x * m1.x + m1.y, b.y * m1.z + m1.w));
        }
        wN1.store_packed_to({qq0, ch * 8}, qq[0]);
        wN1.store_packed_to({qq0, ch * 8 + 4}, qq[1]);
        const int orow = qq0 - K6::PAD_TOP;
        if (orow >= 16 * grp && orow < 16 * grp + 16) xr.plane(ch, K6::MR).store_elems(orow, 0, raw);
    }
    // to_qkv k-steps (ring entries) j0..j1-1 (k-step index k6_ks(hf, j): own channel half first) of head(): q of the group's
    // output rows, k / v of the window's two key m-tiles
    __device__ __forceinline__ void to_qkv(int j0, int j1, O16& q, O16& k0, O16& k1, O16& v0, O16& v1) const {
        if (!attention_warp()) { ring_skip(c, E_K6 + K6::CH_QKV + j0, j1 - j0); return; }
        const int h = head(), kt0 = 2 * grp, kt1 = 2 * grp + 1;
#pragma unroll 1
        for (int j = j0; j < j1; ++j) {
            const int ks = k6_ks(c.hf, j);
            const QA a0 = f8c::load_qa<QA>(qN1, kt0, ks), a1 = f8c::load_qa<QA>(qN1, kt1, ks);
            const QBn48 b = ring_n<QBn48>(c, E_K6 + K6::CH_QKV + j, h * 3);
            const QB bq = panel<0>(b), bk = panel<1>(b), bv = panel<2>(b);
            q = bmma(grp == 0 ? a1 : a0, bq, q);
            k0 = bmma(a0, bk, k0);
            k1 = bmma(a1, bk, k1);
            v0 = bmma(a0, bv, v0);
            v1 = bmma(a1, bv, v1);
        }
    }
    // ATT codes = W-MSA (shift 16) of the group's output rows, head()
    __device__ __forceinline__ void window_attention(O16& q, O16& k0, O16& k1, O16& v0, O16& v1) const {
        if (!attention_warp()) return;
        const int h = head();
        const O16 att = WinAttn::win32(q, k0, k1, v0, v1, f8c::load_s(sV->qk, h * K6::D, c.lane), sV->btab[h], 16 * (1 - grp), c.lane, [&](int t) {
            return mlc::km16(mlc::lim(c.pc, c.we.slot, 5, 32 * c.L2), t ? base + 32 * grp : base + 32 * grp - 16, c.L2, c.lane);
        });
        const int qb = wATT.frag_c_base({r0, h * K6::D}, c.lane);
        const f8c::S2x2 so = f8c::load_s(sV->vo, h * K6::D, c.lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 a = f8c::h2f(f8c::freg(att, i)), sc = so.pair(i);
            wATT.store_at_byte(qb + f8c::QABufWr::frag_c_byte(i), f8c::f2q2(a.x * sc.x, a.y * sc.y));
        }
    }
    // X1 = hguard(U0 + to_out(ATT)); N2 codes
    __device__ __forceinline__ void to_out() {
        const int qb = wN2.frag_c_base({r0, n0}, c.lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) xres[i] = xr.plane((n0 >> 3) + (i >> 1), K6::MR).load_elems<uint>(f8c::frow(c.lane, i) + r0, 4 * (c.lane & 3));
        const f8c::SB2 so = f8c::load_sb(sV->out, n0, c.lane), sn2 = f8c::load_sb(sV->n2, n0, c.lane);
        const hcc::G4 gk = hcc::load_g4(p6->ga, n0, c.lane);
        O16 acc{};
        acc.clear();
        const QBk64 b0 = ring_k64(c, E_K6 + K6::CH_OUT, pn);
        acc = bmma(f8c::load_qa<QAk64>(qATT, grp, 0), b0, acc);
        const QB b1 = ring_n<QB>(c, E_K6 + K6::CH_OUT + 1, pn);
        acc = bmma(f8c::load_qa<QA>(qATT, grp, 2), b1, acc);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 s = so.pair(i), m = sn2.pair(i);
            const float2 a = f8c::h2f(f8c::freg(acc, i));
            const float o0 = a.x * s.x + s.y, o1 = a.y * s.z + s.w;
            const float2 x = f8c::h2f(xres[i]);
            const float v0 = hcc::hguard(o0 + x.x, gk.lo(i));
            const float v1 = hcc::hguard(o1 + x.y, gk.hi(i));
            xres[i] = f8c::f2h(v0, v1);
            wN2.store_at_byte(qb + f8c::QABufWr::frag_c_byte(i), f8c::f2q2(v0 * m.x + m.y, v1 * m.z + m.w));
        }
    }
    // the K-step loop of a 1-A, 2-B GEMM (net.0, PS): acc[pp] += A(qa, grp) x B(entry e0 + ks, columns 2pn + pp); b0 = k-step 0's B
    __device__ __forceinline__ void gemm_n32(const f8c::QABufRd& qa, int e0, const QBn32& b0, O16 (&acc)[2]) const {
        O32 acc2{};
        acc2.clear();
        QA a = f8c::load_qa<QA>(qa, grp, 0);
        QBn32 b = b0;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            acc2 = bmma(a, b, acc2);
            if (ks < 3) {
                a = f8c::load_qa<QA>(qa, grp, ks + 1);
                b = ring_n<QBn32>(c, e0 + ks + 1, 2 * pn);
            }
        }
        acc[0] = panel<0>(acc2);
        acc[1] = panel<1>(acc2);
    }
    // HID codes = GELU(net.0(N2)) (n16 tiles 2pn, 2pn + 1)
    __device__ __forceinline__ void ffn_net0(const QBn32& b0) const {
        const f8c::SB2 sf1[2] = {f8c::load_sb(sV->f1, 32 * pn, c.lane), f8c::load_sb(sV->f1, 32 * pn + 16, c.lane)};
        O16 acc[2];
        gemm_n32(qN2, E_K6 + K6::CH_F1, b0, acc);
        const float inv = sV->inv_sa_f2;
#pragma unroll
        for (int pp = 0; pp < 2; ++pp) {
            const int qb = wHID.frag_c_base({r0, (2 * pn + pp) * 16}, c.lane);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 s = sf1[pp].pair(i);
                const float2 a2 = f8c::h2f(f8c::freg(acc[pp], i));
                const float h0 = a2.x * s.x + s.y, h1 = a2.y * s.z + s.w;
                wHID.store_at_byte(qb + f8c::QABufWr::frag_c_byte(i), f8c::f2q2(f8c::gelu1(h0) * inv, f8c::gelu1(h1) * inv));
            }
        }
    }
    // X2 codes = e4m3(hguard(X1 + net.2(HID)) / sA_ps)
    __device__ __forceinline__ void ffn_net2(const QBk64& b0) const {
        const int qb = wX2.frag_c_base({r0, n0}, c.lane);
        const f8c::SB2 sf2 = f8c::load_sb(sV->f2, n0, c.lane);
        const hcc::G4 gk = hcc::load_g4(p6->gf, n0, c.lane);
        const float inv = sV->inv_sa_ps;
        O16 acc{};
        acc.clear();
        QAk64 a = f8c::load_qa<QAk64>(qHID, grp, 0);
        QBk64 b = b0;
#pragma unroll
        for (int cc = 0; cc < 4; ++cc) {
            acc = bmma(a, b, acc);
            if (cc < 3) {
                a = f8c::load_qa<QAk64>(qHID, grp, 2 * cc + 2);
                b = ring_k64(c, E_K6 + K6::CH_F2 + cc + 1, pn);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 s = sf2.pair(i);
            const float2 a = f8c::h2f(f8c::freg(acc, i)), x = f8c::h2f(xres[i]);
            const float y0 = a.x * s.x + s.y, y1 = a.y * s.z + s.w;
            const float x0 = hcc::hguard(y0 + x.x, gk.lo(i)), x1 = hcc::hguard(y1 + x.y, gk.hi(i));
            wX2.store_at_byte(qb + f8c::QABufWr::frag_c_byte(i), f8c::f2q2(x0 * inv, x1 * inv));
        }
    }
    // PS1 codes = encode(PatchSplatting(X2)) (fp32 y, RN-even satfinite) via a warp-private 16x16 fp16 tile -> 16 B row stores
    __device__ __forceinline__ void patch_split(const QBn32& b0) const {
        const f8c::SB2 sps[2] = {f8c::load_sb(sV->ps, 32 * pn, c.lane), f8c::load_sb(sV->ps, 32 * pn + 16, c.lane)};
        O16 acc[2];
        gemm_n32(qX2, E_K6 + K6::CH_PS, b0, acc);
        const Codes<32> stc = Codes<32>(buf<SLay::N1>()).from_row(16 * (grp * (K6::HID / 32) + pn));   // 16 x 32 B per warp (over HID)
        const float ps1s = __ldg(&c.p->ps1_scale);
#pragma unroll
        for (int pp = 0; pp < 2; ++pp) {
            const int ip = (2 * pn + pp) >> 2, cc0 = ((2 * pn + pp) & 3) * 16;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 sc = sps[pp].pair(i);
                const float2 a = f8c::h2f(f8c::freg(acc[pp], i));
                const int cc = cc0 + f8c::fcol(c.lane, i);
                const float4 e0 = __ldg(&c.p->ps1enc[cc]), e1 = __ldg(&c.p->ps1enc[cc + 1]);
                float v0 = ps1_affine(a.x * sc.x + sc.y, e0), v1 = ps1_affine(a.y * sc.z + sc.w, e1);
                const float4 k0 = __ldg(&c.p->ps1k[cc]), k1 = __ldg(&c.p->ps1k[cc + 1]);
                v0 = ps1_clamp(v0, e0, k0);
                v1 = ps1_clamp(v1, e1, k1);
                stc.store_elems(f8c::frow(c.lane, i), 2 * f8c::fcol(c.lane, i), f8c::f2h(__fmul_rn(v0, ps1s), __fmul_rn(v1, ps1s)));
            }
            __syncwarp();
            const int row = r0 + (c.lane >> 1);
            if (row < nrows)
                S1Rows(ps1).from_row((c.we.row0 * chainrt::ChainRows::kC2 + base + row) * PS1_PER_ROW + ip)
                    .store_elems(0, cc0 + 8 * (c.lane & 1), stc.load_elems<uint4>(c.lane >> 1, 16 * (c.lane & 1)));
            __syncwarp();
        }
    }
};

}  // namespace g2split
}  // namespace mlchest

// ================================================================================================ G2 blocks: K4 bottleneck
// G2 K4 bottleneck block: PatchMerging 256 -> 128 + hard pn_sat -> BlockDense k19 (replicate halo) -> pw 128 -> 256 + GeGLU +
// softclamp -> out_pw + residual -> PatchSplatting 128 -> 256 + depth-to-space -> PS0 -> K5 pn_sat codes.  FP8 m16n8k32 GEMMs
// with fp16 chains over the whole K of a tile (Acc8 / mac), fp32 epilogues (CONTRACT_HC "hybrid" numerics).
//   g2: bn rows b = j*k + i of the CTA's samples, warp = (n16 tile wn, bn m-tile w / 8), replicate halo as a row map
//   g2split: K4 row split 16 / 10 between the cluster's CTAs with a 9-row PM halo from the peer (st.async), warps 8..15 PM only

namespace mlchest {
namespace g2 {

// K4 bottleneck (whole samples): PatchMerging 256 -> 128 + hard pn_sat -> BlockDense k19 (replicate halo per sample) -> pw 128 -> 256 +
// GeGLU + softclamp -> out_pw + residual -> PatchSplatting 128 -> 256 + depth-to-space -> PS0 -> K5 pn_sat codes (X8 planes 0..7).
// bn rows b = j*k + i of the CTA's samples; warp = (n16 tile wn = w % 8, bn m-tile m = w / 8)
template <class L>
struct Bottleneck {
    const Ctx<L>& c;
    const Dbg& dbg;
    const G2Params* __restrict__ p = c.p;
    const float* V = *c.sm.template get<typename L::V4>();
    const Codes<RSN> bdv = c.sm.template get<typename L::BDI>(), xd = c.sm.template get<typename L::XD>(), xo = c.sm.template get<typename L::XO>();
    const int wn = c.warp & 7, m = c.warp >> 3, c0 = 16 * wn;
    const bool act = m < c.nbt;                       // the warp's m-tile holds bn rows
    const int lb = min(16 * m + c.lr, c.NB - 1);      // this lane's ldmatrix bn row (clamped)
    float xres[8];                                    // the PM output (residual of out_pw), Acc8 element order

    __device__ __forceinline__ void run() {
        patch_merging();
        csync();
        block_dense();
        gsync(c.warp);   // row-local (bn m-tile = row group)
        pw_geglu();
        gsync(c.warp);
        out_pw();
        gsync(c.warp);
        patch_split();
    }
    // X = PM(S2) (registers), BD input codes = e4m3(hard_pn_sat(X) / sA_bd)
    __device__ __forceinline__ void patch_merging() {
        using namespace ::mlchest::g2bn;
        const Codes<RSA> q8 = c.sm.template get<typename L::Q8>();   // PM A rows (S2 codes)
        Acc8 x;
        acc_zero(x);
        FragA8 pa[2][2];
        kgemm<4>(c, E_K4 + K4_PM, wn, act,
                 [&](int e, int buf) {
                     if (act) {
                         pa[buf][0] = q8.load_stored_row(lb, 32 * (2 * e) + 16 * c.kh);
                         pa[buf][1] = q8.load_stored_row(lb, 32 * (2 * e + 1) + 16 * c.kh);
                     }
                 },
                 [&](int e, int buf, const FragB8& b0, const FragB8& b1) {
                     if (act) { mac(x, pa[buf][0], b0, 2 * e, 8); mac(x, pa[buf][1], b1, 2 * e + 1, 8); }
                 });
        if (!act) return;
        const LaneCols4 cps(V, V_PM_S, c0, c.lane), cpb(V, V_PM_B, c0, c.lane), csc(V, V_SC, c0, c.lane), csh(V, V_SH, c0, c.lane),
                        chi(V, V_HI, c0, c.lane), clo(V, V_LO, c0, c.lane);
        acc8_for_each(c.lane, [&](int e2, int row, int col) {
            float q[2], y[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int j = 2 * (e2 >> 1) + u;
                y[u] = lin(x.f[2 * e2 + u], cps[j], cpb[j]);
                q[u] = fmaxf(fminf(fmaf(y[u], csc[j], csh[j]), chi[j]), clo[j]);
            }
            xres[2 * e2] = y[0]; xres[2 * e2 + 1] = y[1];
            if (16 * m + row < c.NB) bdv.store_elems(16 * m + row, c0 + col, q2(q[0], q[1]));
        });
    }
    // XD = e4m3(c64(BlockDense k19 (group wn) of the sample's bn rows, taps clamped to the sample) / sA_pw)
    __device__ __forceinline__ void block_dense() const {
        using namespace ::mlchest::g2bn;
        Acc8 a;
        acc_zero(a);
        const int sj = lb / c.k, si = lb - sj * c.k;
        const auto bdi = bdv.from_row(sj * c.k).with_map(RowClamp{0, c.k - 1});
        FragA8 pa[2][2];
        kgemm<5>(c, E_K4 + K4_BD, wn, act,
                 [&](int e, int buf) {
                     if (act) {
#pragma unroll
                         for (int kk = 0; kk < 2; ++kk) {
                             const int t = 2 * (2 * e + kk) + c.kh;
                             pa[buf][kk] = bdi.load_row(si + t - KBD / 2, c0);   // tap t: lanes 16..31 the odd tap's row
                         }
                     }
                 },
                 [&](int e, int buf, const FragB8& b0, const FragB8& b1) {
                     if (act) { mac(a, pa[buf][0], b0, 2 * e, BD_STEPS); mac(a, pa[buf][1], b1, 2 * e + 1, BD_STEPS); }
                 });
        if (!act) return;
        const float isa = V[V_MISC + 2];
        const LaneCols4 cs(V, V_BD_S, c0, c.lane), cb(V, V_BD_B, c0, c.lane);
        acc8_for_each(c.lane, [&](int e2, int row, int col) {
            const int j = 2 * (e2 >> 1);
            const float y0 = lin(a.f[2 * e2], cs[j], cb[j]);
            const float y1 = lin(a.f[2 * e2 + 1], cs[j + 1], cb[j + 1]);
            if (16 * m + row < c.NB) xd.store_elems(16 * m + row, c0 + col, q2(c64(y0) * isa, c64(y1) * isa));
        });
    }
    // XO = e4m3(softclamp(c64(c64(v) * gelu_ap(c64(g)))) / sA_out), (v | g) = pw(XD); softclamp: beta tanh(x / beta) | all-hard
    __device__ __forceinline__ void pw_geglu() const {
        using namespace ::mlchest::g2bn;
        const LaneCols4 bet(V, V_BETA, c0, c.lane), vs(V, V_PW_S, c0, c.lane), vb(V, V_PW_B, c0, c.lane), gs(V, V_PW_S + C, c0, c.lane),
                        gb(V, V_PW_B + C, c0, c.lane);
        float ibt[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) ibt[j] = __frcp_rn(bet[j]);
        const bool th4 = __ldg(&p->tanh4_hard) != 0;
        float4 t4[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) t4[j] = th4 ? __ldg(&p->t4[c0 + LaneCols4::col(c.lane, j)]) : make_float4(0.f, 0.f, 0.f, 0.f);
        Acc8 av, ag;
        acc_zero(av);
        acc_zero(ag);
        FragA8 pa[2];
        kgemm<4>(c, E_K4 + K4_PW, wn, act, [&](int e, int buf) { if (act) pa[buf] = xd.load_stored_row(lb, 32 * e + 16 * c.kh); },
                 [&](int e, int buf, const FragB8& bv, const FragB8& bg) {
                     if (act) { mac(av, pa[buf], bv, e, 4); mac(ag, pa[buf], bg, e, 4); }
                 });
        if (!act) return;
        const float isa = V[V_MISC + 3];
        const float k1 = (float)(61.0 / 4.0 / 37.0), k2 = (float)(3.0 / 37.0);
        acc8_for_each(c.lane, [&](int e2, int row, int col) {
            float q[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int j = 2 * (e2 >> 1) + u;
                const float v = c64(lin(av.f[2 * e2 + u], vs[j], vb[j])), gt2 = c64(lin(ag.f[2 * e2 + u], gs[j], gb[j]));
                const float y = fminf(fmaxf(gt2, -2.f), 2.f);
                const float ge = __fmul_rn(gt2, __fadd_rn(0.5f, __fmul_rn(y, __fsub_rn(k1, __fmul_rn(k2, fabsf(y))))));
                const float pr = c64(__fmul_rn(v, ge));
                q[u] = (th4 ? fmaxf(fminf(__fadd_rn(__fmul_rn(t4[j].x, pr), t4[j].y), t4[j].w), t4[j].z)
                            : __fmul_rn(bet[j], tanh_bf(__fmul_rn(pr, ibt[j])))) * isa;
            }
            if (16 * m + row < c.NB) xo.store_elems(16 * m + row, c0 + col, q2(q[0], q[1]));
        });
    }
    // Y = e4m3(c64(X + c64(out_pw(XO))) / sA_ps) (over XD)
    __device__ __forceinline__ void out_pw() const {
        using namespace ::mlchest::g2bn;
        Acc8 a;
        acc_zero(a);
        FragA8 pa[2][2];
        kgemm<2>(c, E_K4 + K4_OUT, wn, act,
                 [&](int e, int buf) {
                     if (act) {
                         pa[buf][0] = xo.load_stored_row(lb, 32 * (2 * e) + 16 * c.kh);
                         pa[buf][1] = xo.load_stored_row(lb, 32 * (2 * e + 1) + 16 * c.kh);
                     }
                 },
                 [&](int e, int buf, const FragB8& b0, const FragB8& b1) {
                     if (act) { mac(a, pa[buf][0], b0, 2 * e, 4); mac(a, pa[buf][1], b1, 2 * e + 1, 4); }
                 });
        if (!act) return;
        const float isa = V[V_MISC + 4];
        const LaneCols4 cs(V, V_OUT_S, c0, c.lane), cb(V, V_OUT_B, c0, c.lane);
        acc8_for_each(c.lane, [&](int e2, int row, int col) {
            const int j = 2 * (e2 >> 1);
            if (16 * m + row < c.NB) {
                const float y0 = lin(a.f[2 * e2], cs[j], cb[j]);
                const float y1 = lin(a.f[2 * e2 + 1], cs[j + 1], cb[j + 1]);
                xd.store_elems(16 * m + row, c0 + col, q2(c64(__fadd_rn(xres[2 * e2], c64(y0))) * isa, c64(__fadd_rn(xres[2 * e2 + 1], c64(y1))) * isa));
            }
        });
    }
    // PS0 = d2s(PatchSplatting(Y)) (rows 2 b + f) -> K5 pn_sat codes (X8 planes 0..7 in RN; Q8 is dead)
    __device__ __forceinline__ void patch_split() const {
        using namespace ::mlchest::g2bn;
        const int q = c.lane & 3;
        float4 kp[4];   // K5 pn_sat of the PS0 channels c0 + 4 q .. (the lane's 4 consecutive channels after the d2s exchange)
#pragma unroll
        for (int j = 0; j < 4; ++j) kp[j] = __ldg(&p->pn5[c0 + 4 * q + j]);
        const Codes<16> xdst = c.sm.template get<typename L::X8P>().plane(wn, L::MAXR);
        Acc8 a0, a1;
        acc_zero(a0);
        acc_zero(a1);
        FragA8 pa[2];
        kgemm<4>(c, E_K4 + K4_PS, wn, act, [&](int e, int buf) { if (act) pa[buf] = xd.load_stored_row(lb, 32 * e + 16 * c.kh); },
                 [&](int e, int buf, const FragB8& bf0, const FragB8& bf1) {
                     if (act) { mac(a0, pa[buf], bf0, e, 4); mac(a1, pa[buf], bf1, e, 4); }
                 });
        if (!act) { (void)__shfl_sync(0xffffffffu, 0, 0); return; }
        const PsCols ps(V + V_PS_S, V + V_PS_B, wn, c.lane);
#pragma unroll
        for (int f = 0; f < 2; ++f)
#pragma unroll
            for (int eh = 0; eh < 2; ++eh) {
                const uint2 hh = d2s_quad(ps.half_pair(f ? a1 : a0, f, eh), c.lane);   // the lane's 4 consecutive PS0 channels of row b
                const int b = 16 * m + acc8_row(c.lane, eh);
                if (b < c.NB) {
                    const int R = 2 * b + f;
                    if (dbg.ps0) G2Rows(dbg.ps0).from_row(c.row_base() + R).store_elems(0, c0 + 4 * q, hh);
                    const float2 f0 = f8c::h2f(hh.x), f1 = f8c::h2f(hh.y);
                    xdst.store_elems(R, 4 * q, cvt4(pn5(f0.x, kp[0]), pn5(f0.y, kp[1]), pn5(f1.x, kp[2]), pn5(f1.y, kp[3])));
                }
            }
    }
};

}  // namespace g2

namespace g2split {

// K4 bottleneck of the CTA's bn rows [o0, o0 + nor) (k4_o0 / k4_nor: 16 / k - 16): PatchMerging 256 -> 128 + hard pn_sat (all 16
// warps: m 0 = own rows, m 1 = the halo rows from the peer's S2 codes) -> BlockDense k19 -> pw 128 -> 256 + GeGLU + softclamp ->
// out_pw + residual -> PatchSplatting + depth-to-space -> PS0 -> K5 pn_sat codes (own channel half: X8, the peer's: staging)
// (warps 0..7, n16 tile wn).  run() returns false for warps 8..15 (after the PM).
struct Bottleneck {
    // (a copy: with a reference ptxas rematerialised the work entry / thread ids from SR_CTAID / SR_TID across the stages, +26 S2R
    // and about +90 instructions in every split instance)
    const SCtx c;
    const Dbg& dbg;
    const float* V = *c.sm.get<SLay::V4>();
    const int k = c.L2 / 2;   // bn rows per sample
    const int o0 = k4_o0(c.hf), nor = k4_nor(c.hf, k), p0 = k4_p0(c.hf), npmr = k4_npmr(c.hf, k);
    const int wn = c.warp & 7, m = c.warp >> 3, c0 = 16 * wn, khalf = c.lane >> 4;
    // bn-row code buffers [row][AS] (Q8: PM A rows p0.. [row][Q8S]); A operands clamp to the CTA's valid rows
    const CodesWin<Q8S> q8 = c.sm.get<SLay::Q8>().with_map(RowClamp{0, npmr - 1});
    const RowMappedView<DType::F8, BdiRow, RowSwizzle::None, AS> bdi = c.sm.get<SLay::BDI>().with_map(BdiRow{k - 1, p0, npmr - 1});
    const CodesClamp<AS> xd = c.sm.get<SLay::XD>().with_map(RowClampHi{nor - 1}), xo = c.sm.get<SLay::XO>().with_map(RowClampHi{nor - 1});
    const int xdo = xd.lane_offset(xd.lane_row(c.lane), 16 * khalf);   // this lane's XD / XO A row, k half
    float xres[8];   // the PM output of the own rows (residual of out_pw), Acc8 element order

    __device__ __forceinline__ bool run() {
        patch_merging();
        csync();
        // halo warps: idle until the post-K4 CTA barrier.  Ring parity stays safe without following the K4 entries: every K4
        // entry has landed (and was consumed) before that barrier, so their next wait (E_V5) is < NSLOT ahead
        if (c.warp >= 8) return false;
        block_dense();
        k4sync();
        pw_geglu();
        k4sync();
        out_pw();
        k4sync();
        patch_split();
        PeerSmem::fence_async();
        return true;
    }
    // the B pair of n-group wn of K4 entry e ([n-group 8][pair 2][K32][N16]); cnt = this thread's arrivals on the slot
    __device__ __forceinline__ void entry_b(int e, unsigned cnt, FragB8& b0, FragB8& b1) const {
        const auto wv = f8c::qb_view<8, 2, 32, 16>(c.ring.wait(E_K4 + e));
        b0 = f8c::ldv(wv, {wn, 0, 0, 0});
        b1 = f8c::ldv(wv, {wn, 1, 0, 0});
        c.ring.release(E_K4 + e, c.lane, cnt);
    }
    // BD input codes = e4m3(hard_pn_sat(PM(S2)) / sA_bd) of rows p0..; X = PM(S2) of the own rows (registers)
    __device__ __forceinline__ void patch_merging() {
        using namespace ::mlchest::g2bn;
        const int rb = m == 0 ? o0 : (c.hf ? 0 : 16);
        const int q8o = q8.lane_offset(rb - p0 + q8.lane_row(c.lane), 16 * khalf);
        if (m == 1) c.bars.wait(B_XB, 0);
        Acc8 x;
        acc_zero(x);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            FragB8 b0, b1;
            entry_b(K4_PM + j, 1, b0, b1);
            mac(x, q8.load_at(q8o + 64 * j), b0, 2 * j, 8);
            mac(x, q8.load_at(q8o + 64 * j + 32), b1, 2 * j + 1, 8);
        }
        chainrt::CpAsync::wait_all();
        csync();   // K4 vector block visible
        const LaneCols4 cps(V, V_PM_S, c0, c.lane), cpb(V, V_PM_B, c0, c.lane), csc(V, V_SC, c0, c.lane), csh(V, V_SH, c0, c.lane),
                        chi(V, V_HI, c0, c.lane), clo(V, V_LO, c0, c.lane);
        acc8_for_each(c.lane, [&](int e2, int row, int col) {
            const int lp = rb + row - p0;
            float q[2], y[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int j = 2 * (e2 >> 1) + u;
                y[u] = lin(x.f[2 * e2 + u], cps[j], cpb[j]);
                q[u] = fmaxf(fminf(fmaf(y[u], csc[j], csh[j]), chi[j]), clo[j]);
            }
            if (m == 0) { xres[2 * e2] = y[0]; xres[2 * e2 + 1] = y[1]; }
            if (lp >= 0 && lp < npmr) bdi.store_elems<uint16_t>(lp, c0 + col, q2(q[0], q[1]));
        });
    }
    // XD = e4m3(c64(BlockDense k19 (group wn) of the own rows, taps clamped to the sample) / sA_pw); one ring entry per k-step pair
    __device__ __forceinline__ void block_dense() const {
        using namespace ::mlchest::g2bn;
        Acc8 a;
        acc_zero(a);
        const int g = o0 + min(RowMappedView<DType::F8>::lane_row(c.lane), nor - 1);
#pragma unroll
        for (int j = 0; j < 5; ++j) {
            FragB8 b0, b1;
            entry_b(K4_BD + j, 2, b0, b1);
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int s = 2 * j + kk, t = 2 * s + khalf;
                mac(a, bdi.load_row(g + t - KBD / 2, c0), kk ? b1 : b0, s, BD_STEPS);   // lanes 16..31: the odd tap's row
            }
        }
        const float isa = V[V_MISC + 2];
        const LaneCols4 cs(V, V_BD_S, c0, c.lane), cb(V, V_BD_B, c0, c.lane);
        acc8_for_each(c.lane, [&](int e2, int row, int col) {
            const int j = 2 * (e2 >> 1);
            const float y0 = lin(a.f[2 * e2], cs[j], cb[j]);
            const float y1 = lin(a.f[2 * e2 + 1], cs[j + 1], cb[j + 1]);
            if (row < nor) xd.store_elems<uint16_t>(row, c0 + col, q2(c64(y0) * isa, c64(y1) * isa));
        });
    }
    // XO = e4m3(softclamp(c64(c64(v) * gelu_ap(c64(g)))) / sA_out), (v | g) = pw(XD); softclamp: beta tanh(x / beta) | all-hard
    __device__ __forceinline__ void pw_geglu() const {
        using namespace ::mlchest::g2bn;
        const LaneCols4 bet(V, V_BETA, c0, c.lane), vs(V, V_PW_S, c0, c.lane), vb(V, V_PW_B, c0, c.lane), gs(V, V_PW_S + C, c0, c.lane),
                        gb(V, V_PW_B + C, c0, c.lane);
        float ibt[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) ibt[j] = __frcp_rn(bet[j]);
        const bool th4 = __ldg(&c.p->tanh4_hard) != 0;
        float4 t4[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) t4[j] = th4 ? __ldg(&c.p->t4[c0 + LaneCols4::col(c.lane, j)]) : make_float4(0.f, 0.f, 0.f, 0.f);
        Acc8 av, ag;
        acc_zero(av);
        acc_zero(ag);
#pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            FragB8 bv, bg;
            entry_b(K4_PW + kc, 2, bv, bg);
            const FragA8 a = xd.load_at(xdo + 32 * kc);
            mac(av, a, bv, kc, 4);
            mac(ag, a, bg, kc, 4);
        }
        const float isa = V[V_MISC + 3];
        const float k1 = (float)(61.0 / 4.0 / 37.0), k2 = (float)(3.0 / 37.0);
        acc8_for_each(c.lane, [&](int e2, int row, int col) {
            float q[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int j = 2 * (e2 >> 1) + u;
                const float v = c64(lin(av.f[2 * e2 + u], vs[j], vb[j])), gt2 = c64(lin(ag.f[2 * e2 + u], gs[j], gb[j]));
                const float y = fminf(fmaxf(gt2, -2.f), 2.f);
                const float ge = __fmul_rn(gt2, __fadd_rn(0.5f, __fmul_rn(y, __fsub_rn(k1, __fmul_rn(k2, fabsf(y))))));
                const float pr = c64(__fmul_rn(v, ge));
                q[u] = (th4 ? fmaxf(fminf(__fadd_rn(__fmul_rn(t4[j].x, pr), t4[j].y), t4[j].w), t4[j].z)
                            : __fmul_rn(bet[j], tanh_bf(__fmul_rn(pr, ibt[j])))) * isa;
            }
            if (row < nor) xo.store_elems<uint16_t>(row, c0 + col, q2(q[0], q[1]));
        });
    }
    // Y = e4m3(c64(X + c64(out_pw(XO))) / sA_ps) (over XD)
    __device__ __forceinline__ void out_pw() const {
        using namespace ::mlchest::g2bn;
        Acc8 a;
        acc_zero(a);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            FragB8 b0, b1;
            entry_b(K4_OUT + j, 2, b0, b1);
            mac(a, xo.load_at(xdo + 64 * j), b0, 2 * j, 4);
            mac(a, xo.load_at(xdo + 64 * j + 32), b1, 2 * j + 1, 4);
        }
        const float isa = V[V_MISC + 4];
        const LaneCols4 cs(V, V_OUT_S, c0, c.lane), cb(V, V_OUT_B, c0, c.lane);
        acc8_for_each(c.lane, [&](int e2, int row, int col) {
            const int j = 2 * (e2 >> 1);
            if (row < nor) {
                const float y0 = lin(a.f[2 * e2], cs[j], cb[j]);
                const float y1 = lin(a.f[2 * e2 + 1], cs[j + 1], cb[j + 1]);
                xd.store_elems<uint16_t>(row, c0 + col, q2(c64(__fadd_rn(xres[2 * e2], c64(y0))) * isa, c64(__fadd_rn(xres[2 * e2 + 1], c64(y1))) * isa));
            }
        });
    }
    // PS0 = d2s(PatchSplatting(Y)) (rows 2 (o0 + row) + f) -> K5 pn_sat codes (own channel half: X8, the peer's: staging)
    __device__ __forceinline__ void patch_split() const {
        using namespace ::mlchest::g2bn;
        const int q = c.lane & 3;
        float4 kp[4];   // K5 pn_sat constants of PS0 channels c0 + 4q + 0..3 (concat channels 0..127)
#pragma unroll
        for (int j = 0; j < 4; ++j) kp[j] = __ldg(&c.p->pn5[c0 + 4 * q + j]);
        const bool own = (wn >> 2) == c.hf;
        const Codes<16> xdst = own ? c.sm.get<SLay::X8>().plane(wn & 3, 52) : c.sm.get<SLay::STP0>().plane(wn & 3, STPR);
        const int xrow0 = own ? 0 : c.base();
        Acc8 a0, a1;
        acc_zero(a0);
        acc_zero(a1);
#pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            FragB8 bf0, bf1;
            entry_b(K4_PS + kc, 2, bf0, bf1);
            const FragA8 av = xd.load_at(xdo + 32 * kc);
            mac(a0, av, bf0, kc, 4);
            mac(a1, av, bf1, kc, 4);
        }
        const PsCols ps(V + V_PS_S, V + V_PS_B, wn, c.lane);
#pragma unroll
        for (int f = 0; f < 2; ++f)
#pragma unroll
            for (int eh = 0; eh < 2; ++eh) {
                const uint2 hh = d2s_quad(ps.half_pair(f ? a1 : a0, f, eh), c.lane);   // the lane's 4 consecutive PS0 channels of row
                const int row = acc8_row(c.lane, eh);
                if (row < nor) {
                    const int R = 2 * (o0 + row) + f;
                    if (dbg.ps0) G2Rows(dbg.ps0).from_row(c.we.row0 * chainrt::ChainRows::kC2 + R).store_elems(0, c0 + 4 * q, hh);
                    const float2 f0 = f8c::h2f(hh.x), f1 = f8c::h2f(hh.y);
                    xdst.store_elems(R - xrow0, 4 * q, cvt4(pn5(f0.x, kp[0]), pn5(f0.y, kp[1]), pn5(f1.x, kp[2]), pn5(f1.y, kp[3])));
                }
            }
    }
};

}  // namespace g2split
}  // namespace mlchest

// ================================================================================================ G2 blocks: K5 skip
// G2 K5 skip0 block: concat(PS0, S2) hard pn_sat codes -> BlockDense16 (k33, dilation 2, replicate) -> 1x1 v, g (shared act scale)
// -> v * gelu(g) -> softclamp (tanh or hard) -> grouped post conv (g4, k3, zero pad) -> U0 codes (ABI8 scale).  FP8 m16n8k32
// GEMMs, fp16 chains flushed every 9 k-steps into fp32.
//   g2: real rows R = j*L2 + i of the CTA's samples, warp = BD group / v-g n16 tile, all m-tiles (compile-time count)
//   g2split: channel split between the cluster's CTAs (BD groups, v / g / post groups of the CTA's half), Y slices and U0 halves
//   exchanged by st.async

namespace mlchest {
namespace g2 {

// K5 skip0 (whole samples): concat(PS0, S2) pn_sat codes -> BlockDense16 (k33, dilation 2, replicate per sample) -> Y8 codes ->
// 1x1 value / gate -> v * gelu(g) -> softclamp (tanh or hard) -> Z8 codes -> grouped post conv (g4, k3, zero pad per sample) -> U0
// codes (ABI8 scale).  BD / v-g warps: every m-tile of the CTA (compile-time count), post conv warps: m-tiles mt_of(0 / 1)

// K5 transposed last m-tile: a last m-tile with <= 8 valid rows (k = 26: rows 48..51) runs as W^T X^T, one QMMA (n = the
// tile's 8 rows) instead of two; the operands are the A / B fragments of the normal MMA, the result back in the accumulator layout
// (rows 8..15 of the tile: 0).  Same products and fp16 accumulation per output element.
__device__ __forceinline__ uint2 qmma_t(const FragA8& a, const FragB8& w, uint2 acc) {
    uint4 wa = make_uint4(w.reg[0][0], w.reg[0][2], w.reg[0][1], w.reg[0][3]);
    uint2 xb = make_uint2(a.reg[0][0], a.reg[0][2]);
    return mlbased_core::_qmma(wa, xb, acc);
}
// rows 0..7 of an A tile at the lane's byte offset of view v (ldmatrix.x2: lanes 0..7 k half 0, lanes 8..15 k half 1 -> registers 0 | 2)
template <class V>
__device__ __forceinline__ FragA8 ldsm_t(const V& v, int byte_off) {
    FragA8 a;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(a.reg[0][0]), "=r"(a.reg[0][2]) : "r"(v.sbase() + unsigned(byte_off)));
    a.reg[0][1] = 0u; a.reg[0][3] = 0u;
    return a;
}
__device__ __forceinline__ FragC untr(uint2 t) {
    FragC r;
    r.reg[0][0] = mlbased_core::_transpose(t.x); r.reg[0][1] = 0u; r.reg[0][2] = mlbased_core::_transpose(t.y); r.reg[0][3] = 0u;
    return r;
}

template <int MT, class L>
struct Skip0 {
    const Ctx<L>& c;
    const Dbg& dbg;
    const G2Params* __restrict__ p = c.p;
    const Vec5* V5 = c.sm.template get<typename L::V5>().p;
    const Codes<RSA> ra = c.sm.template get<typename L::RA>();   // Y8 codes (BD out)
    const Codes<RSN> rn = c.sm.template get<typename L::RN>();   // Z8 codes (v / g out)

    __device__ __forceinline__ void run() const {
        block_dense();
        csync();
        value_gate();
        csync();
        post_conv();
    }
    // Y8 = e4m3(BD(X8 plane g) * s + b): warp = group g (16 channels), every m-tile; taps 2 s + kh - 32 clamped to the sample
    __device__ __forceinline__ void block_dense() const {
        const int g = c.warp;
        const Codes<16> plane = g < 8 ? c.sm.template get<typename L::X8P>().plane(g, L::MAXR)
                                      : c.sm.template get<typename L::X8S>().plane(g - 8, L::MAXR);   // [row][16 B] X8 plane of group g
        int rbase[4], ri[4];   // the lane's ldmatrix row of m-tile mt: its sample's first row, its row in the sample
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const int R = min(16 * mt + c.lr, c.NR - 1), sj = R / c.L2;
            rbase[mt] = sj * c.L2;
            ri[mt] = R - sj * c.L2;
        }
        float acc[4][8];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[mt][i] = 0.f;
        with_nmt<MT>(c.nmt, [&](auto nc) { bd_steps<decltype(nc)::value>(g, plane, rbase, ri, acc); });
        cp_async_wait();
        csync();   // K5 vector block visible; every warp is done with the X8 planes
        float cbs[4], cbb[4];   // channels 16 g + fcol(lane, 2 (j / 2)) + (j & 1)
#pragma unroll
        for (int j = 0; j < 4; ++j) { const int o = 16 * g + LaneCols4::col(c.lane, j); cbs[j] = V5->bds[o]; cbb[j] = V5->bdb[o]; }
#pragma unroll
        for (int mt = 0; mt < 4; ++mt)
            if (mt < c.nmt)
                tile_for_each(c, 16 * mt, 16 * g, [&](int i, int R, int o) {
                    const int jo = 2 * (i >> 1);
                    if (R < c.NR) {
                        const float z0 = fmaf(acc[mt][2 * i], cbs[jo], cbb[jo]);
                        const float z1 = fmaf(acc[mt][2 * i + 1], cbs[jo + 1], cbb[jo + 1]);
                        ra.store_elems(R, o, uint16_t(cvt4(z0, z1, 0.f, 0.f)));
                    }
                });
    }
    // the 17 K32 steps (taps 2 s, 2 s + 1; tap 32 alone) of NMT m-tiles; fp16 chains flushed into fp32 every 9 steps; B of entry s + 1
    // and its A rows loaded right after the MMAs of step s when the warp has <= 2 m-tiles
    template <int NMT>
    __device__ __forceinline__ void bd_steps(int g, const Codes<16>& plane, const int (&rbase)[4], const int (&ri)[4], float (&acc)[4][8]) const {
        const RowClamp halo{0, c.L2 - 1};
        int r0[NMT];                    // this lane's row (tap 2s + kh) at s = 0, before the replicate clamp
#pragma unroll
        for (int mt = 0; mt < NMT; ++mt) r0[mt] = ri[mt] - 32 + 2 * c.kh;
        // last m-tile transposed (qmma_t) when it holds <= 8 rows (uniform over the warps): x2 lane map row lane & 7, tap half (lane >> 3) & 1
        const bool trl = NMT >= 2 && c.NR - 16 * (NMT - 1) <= 8;
        const int RT = min(16 * (NMT - 1) + (c.lane & 7), c.NR - 1), sjT = RT / c.L2, riT = RT - sjT * c.L2;
        const int r0T = riT - 32 + 2 * ((c.lane >> 3) & 1);
        const auto planeT = plane.from_row(sjT * c.L2).with_map(halo);
        FragC cc[NMT];
        FragB8 wb[2];
        FragA8 aa[2][NMT];
        auto pre = [&](int s, int buf) {
            const Tiles slot = c.ring.wait(E_BD5 + s);
            wb[buf] = f8c::ldv(f8c::qb_view<16, 32, 16>(slot), {g, 0, 0});   // BD5 entry s: [group][K32][N16]
            c.ring.release(E_BD5 + s, c.lane);
#pragma unroll
            for (int mt = 0; mt < NMT; ++mt) {   // tap min(2s + kh, 32)
                if (trl && mt == NMT - 1) { aa[buf][mt] = ldsm_t(planeT, planeT.lane_offset(s < 16 ? r0T + 4 * s : riT + 32, 0)); continue; }
                aa[buf][mt] = plane.from_row(rbase[mt]).with_map(halo).load_row(s < 16 ? r0[mt] + 4 * s : ri[mt] + 32, 0);
            }
        };
        constexpr bool PP = NMT <= 2;
        uint2 ct = make_uint2(0u, 0u);
        if (PP) pre(0, 0);
#pragma unroll
        for (int s = 0; s < 17; ++s) {
            const int cur = PP ? s & 1 : 0;
            if (!PP) pre(s, 0);
            if (s % 9 == 0) {
#pragma unroll
                for (int mt = 0; mt < NMT; ++mt) cc[mt].clear();
                ct = make_uint2(0u, 0u);
            }
#pragma unroll
            for (int mt = 0; mt < NMT; ++mt) {
                if (trl && mt == NMT - 1) ct = qmma_t(aa[cur][mt], wb[cur], ct);
                else cc[mt] = mlbased_core::mma(aa[cur][mt], wb[cur], cc[mt]);
            }
            if (PP && s + 1 < 17) pre(s + 1, cur ^ 1);
            if (s == 8 || s == 16) {
#pragma unroll
                for (int mt = 0; mt < NMT; ++mt) flush(acc[mt], (trl && mt == NMT - 1) ? untr(ct) : cc[mt]);
            }
        }
    }
    // Z8 = e4m3(softclamp(v * gelu_ap(g)) / sA_post), (v | g) = 1x1 of Y8: warp = n16 tile T = (G = T / 4, nt = T % 4) [v 8 | g 8 ch];
    // k-step i reads Y block vg_blk(G, i)
    __device__ __forceinline__ void value_gate() const {
        const int T = c.warp, G = T >> 2, vnt = T & 3;
        int ya[4];   // this lane's byte offset (clamped row, k half) of m-tile mt in the Y8 rows
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) ya[mt] = ra.offset(min(16 * mt + c.lr, c.NR - 1), 16 * c.kh);
        float av[4][8];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt)
#pragma unroll
            for (int i = 0; i < 8; ++i) av[mt][i] = 0.f;
        with_nmt<MT>(c.nmt, [&](auto nc) { vg_steps<decltype(nc)::value>(T, G, ya, av); });
        const float inv_sa_post = V5->inv_sa_post;
        const bool th = V5->tanh_hard != 0;
        const int ch = 32 * G + 8 * vnt + f8c::fcol(c.lane, 0);
        float cvs[2], cvb[2], cgs[2], cgb[2], cbt[2];   // this lane's 2 channels (hoisted: the epilogue stores could alias)
        float4 cth[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            cvs[e] = V5->vs[ch + e]; cvb[e] = V5->vb[ch + e]; cgs[e] = V5->gs[ch + e]; cgb[e] = V5->gb[ch + e];
            cbt[e] = V5->beta[ch + e]; cth[e] = V5->th[ch + e];
        }
#pragma unroll
        for (int mt = 0; mt < 4; ++mt)
            if (mt < c.nmt)
                tile_for_each(c, 16 * mt, 0, [&](int i, int R, int) {   // registers 0, 1: rows g, g + 8 of the n8 value / gate blocks
                    if (i >= 2 || R >= c.NR) return;
                    float z[2];
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float v = fmaf(av[mt][2 * i + e], cvs[e], cvb[e]);
                        const float gg = fmaf(av[mt][4 + 2 * i + e], cgs[e], cgb[e]);
                        if (th) {
                            const float4 t = cth[e];
                            const float x = fminf(64.f, fmaxf(-64.f, v * gelu_ap(gg)));
                            z[e] = fmaxf(fminf(__fadd_rn(__fmul_rn(t.x, x), t.y), t.w), t.z) * inv_sa_post;
                        } else {
                            z[e] = softclamp_acc(v * gelu_ap(gg), cbt[e]) * inv_sa_post;
                        }
                    }
                    rn.store_elems(R, ch, uint16_t(cvt4(z[0], z[1], 0.f, 0.f)));
                });
    }
    template <int NMT>
    __device__ __forceinline__ void vg_steps(int T, int G, const int (&ya)[4], float (&av)[4][8]) const {
        FragC cc[NMT];
#pragma unroll
        for (int mt = 0; mt < NMT; ++mt) cc[mt].clear();
        FragB8 wv[2];
        FragA8 aa[2][NMT];
        // last m-tile transposed when it holds <= 8 rows (as the BD): x2 lane map row lane & 7, k half (lane >> 3) & 1
        const bool trl = NMT >= 2 && c.NR - 16 * (NMT - 1) <= 8;
        const int yaT = ra.offset(min(16 * (NMT - 1) + (c.lane & 7), c.NR - 1), 16 * ((c.lane >> 3) & 1));
        auto pre = [&](int s, int buf) {
            const Tiles slot = c.ring.wait(E_VG + s);
            wv[buf] = f8c::ldv(f8c::qb_view<16, 32, 16>(slot), {T, 0, 0});   // VG entry s: [n-tile][K32][N16]
            c.ring.release(E_VG + s, c.lane);
            const int boff = 32 * vg_blk(G, s);
#pragma unroll
            for (int mt = 0; mt < NMT; ++mt) aa[buf][mt] = (trl && mt == NMT - 1) ? ldsm_t(ra, yaT + boff) : ra.load_at(ya[mt] + boff);
        };
        constexpr bool PP = NMT <= 2;
        uint2 ct = make_uint2(0u, 0u);
        if (PP) pre(0, 0);
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int cur = PP ? s & 1 : 0;
            if (!PP) pre(s, 0);
#pragma unroll
            for (int mt = 0; mt < NMT; ++mt) {
                if (trl && mt == NMT - 1) ct = qmma_t(aa[cur][mt], wv[cur], ct);
                else cc[mt] = mlbased_core::mma(aa[cur][mt], wv[cur], cc[mt]);
            }
            if (PP && s + 1 < 8) pre(s + 1, cur ^ 1);
        }
#pragma unroll
        for (int mt = 0; mt < NMT; ++mt) flush(av[mt], (trl && mt == NMT - 1) ? untr(ct) : cc[mt]);
    }
    // U0 = e4m3(post(Z8) * s + b) / sA_u0 (ABI8 codes): grouped 32 -> 32, k3, zero pad per sample; warp -> tile (G, nt2) = w % 8,
    // m-tiles mt_of(0 / 1).  The K6 vector block lands over VEC once the post constants are in registers.
    __device__ __forceinline__ void post_conv() const {
        const int T2 = c.warp & 7, G = T2 >> 1, nt2 = T2 & 1;
        const float su = __ldg(&p->u0_scale), iu0 = __ldg(&p->inv_u0_scale);
        float psc[4], pbs[4];   // post scale / bias of this lane's 4 channels
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int cl = 32 * G + 16 * nt2 + LaneCols4::col(c.lane, i);
            psc[i] = V5->ps[cl]; pbs[i] = V5->pb[cl];
        }
        FragB8 wp[3];
        {
            const Tiles s0p = c.ring.wait(E_PO);   // post entries q = 0, 1: qb_view [Gl 2][nt2 2][tap 3][K32][N16]
            if (G < 2) {
#pragma unroll
                for (int t = 0; t < 3; ++t) wp[t] = f8c::ldv(f8c::qb_view<2, 2, 3, 32, 16>(s0p), {G & 1, nt2, t, 0, 0});
            }
            c.ring.release(E_PO, c.lane);
            const Tiles s1p = c.ring.wait(E_PO + 1);
            if (G >= 2) {
#pragma unroll
                for (int t = 0; t < 3; ++t) wp[t] = f8c::ldv(f8c::qb_view<2, 2, 3, 32, 16>(s1p), {G & 1, nt2, t, 0, 0});
            }
            c.ring.release(E_PO + 1, c.lane);
        }
        csync();   // K5 vectors are in registers -> the K6 vector block may land over VEC while the post conv runs
        cp_async_vec<typename L::V6>(c.sm, p->v6, c.tid);
        // warp-uniform branches: no predicated-off MMAs
        if (has_mt(c, 0)) post_tile(mt_of(c, 0), G, nt2, wp, psc, pbs, su, iu0);
        if (has_mt(c, 1)) post_tile(mt_of(c, 1), G, nt2, wp, psc, pbs, su, iu0);
    }
    __device__ __forceinline__ void post_tile(int mt, int G, int nt2, const FragB8 (&wp)[3], const float (&psc)[4], const float (&pbs)[4], float su,
                                              float iu0) const {
        const Codes<RSN> u0 = c.sm.template get<typename L::U0>(), zr = c.sm.template get<typename L::Z>();
        const int R = min(16 * mt + c.lr, c.NR - 1), sj = R / c.L2, si = R - sj * c.L2;
        FragC cc;
        cc.clear();
#pragma unroll
        for (int t = 0; t < 3; ++t) {
            const int ii = si + t - 1;
            const bool pad = ii < 0 || ii >= c.L2;   // zero pad: the zero row (one ldmatrix for the whole warp either way)
            const Codes<RSN> src = pad ? zr : rn;
            cc = mlbased_core::mma(src.load_stored_row(pad ? 0 : sj * c.L2 + ii, pad ? 16 * c.kh : 32 * G + 16 * c.kh), wp[t], cc);
        }
        float f[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) f[i] = 0.f;
        flush(f, cc);
        tile_for_each(c, 16 * mt, 32 * G + 16 * nt2, [&](int i, int Rr, int cl) {
            if (Rr < c.NR) {
                const int pi = 2 * (i >> 1);
                const float y0 = fmaf(f[2 * i], psc[pi], pbs[pi]), y1 = fmaf(f[2 * i + 1], psc[pi + 1], pbs[pi + 1]);
                const unsigned short qc = f8c::f2q2(y0 * iu0, y1 * iu0);
                u0.store_elems(Rr, cl, qc);
                if (dbg.u0) {
                    const uint2 hq = _cvt_e4m3x4_hx4(qc);
                    G2Rows(dbg.u0).from_row(c.row_base() + Rr).store_elems(0, cl, __hmul2(bitcast<__half2>(hq.x), __float2half2_rn(su)));
                }
            }
        });
    }
};

}  // namespace g2

namespace g2split {

// K5 skip0, channel half hf of the sample (all 16 consumer warps): BD16 k33 d2 of the CTA's 8 groups (concat(PS0, S2) pn_sat codes
// from X8) -> Y slices (exchanged) -> v, g (n-tiles of output groups 2hf, 2hf + 1) -> GeGLU -> softclamp -> grouped post conv k3
// -> U0 channel plane hf (exchanged)
struct Skip0 {
    const SCtx& c;
    const Dbg& dbg;
    const Vec5* V5 = c.sm.get<SLay::V5>().p;
    const Y8Rows y8 = c.sm.get<SLay::Y8>();
    const Codes<ZLD> z8 = c.sm.get<SLay::Z8>();
    const Codes<64> u0 = c.sm.get<SLay::U0>();
    const int L = c.L2, q = c.lane & 3, gr = c.lane >> 2;

    __device__ __forceinline__ void run() const {
        c.bars.wait(B_XS2, 0);   // the peer's S2 and PS0 codes of my channel half landed
        c.bars.wait(B_XP0, 0);
        block_dense();
        PeerSmem::fence_async();
        csync();
        store_rows_async_to_peer(y8, 52 * c.hf, y8, 52 * c.hf, YSL, unsigned(c.hf ^ 1), c.bars, B_XY, c.tid, NCT);
        store_rows_async_to_peer(y8, 52 * (2 + c.hf), y8, 52 * (2 + c.hf), YSL, unsigned(c.hf ^ 1), c.bars, B_XY, (c.tid + 256) % NCT, NCT);
        zero_pad_rows();
        value_gate();
        csync();
        post_conv();
        PeerSmem::fence_async();
        csync();
        store_rows_async_to_peer(u0, 52 * c.hf, u0, 52 * c.hf, U0PL, unsigned(c.hf ^ 1), c.bars, B_XU, c.tid, NCT);
    }
    // Y slices = e4m3(BD(X8) * bd_s + bd_b): warp = local group gl = w & 7, m-tiles mt0, mt0 + 1
    __device__ __forceinline__ void block_dense() const {
        const int gl = c.warp & 7, mt0 = 2 * (c.warp >> 3);
        int rr[2][2];
#pragma unroll
        for (int j = 0; j < 2; ++j) { rr[j][0] = 16 * (mt0 + j) + gr; rr[j][1] = rr[j][0] + 8; }
        float acc[2][8];
        bd_gemm(gl, mt0, acc);
        chainrt::CpAsync::wait_all();
        csync();   // K5 vector block visible
        // y / sA_vg = acc * bd_s + bd_b -> e4m3 -> Y8 slice (gl < 4: hf, else 2 + hf), col (gl & 3) * 16 + ..
        const Y8Rows ys = y8.plane(gl < 4 ? c.hf : 2 + c.hf, 52);
        float cbs[4], cbb[4];   // local channels gl*16 + 2q + {0, 1, 8, 9}
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) { const int ol = gl * 16 + 2 * q + (jj & 1) + 8 * (jj >> 1); cbs[jj] = V5->bds[ol]; cbb[jj] = V5->bdb[ol]; }
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int R = rr[j][i & 1], cl = 8 * (i >> 1) + 2 * q, jo = 2 * (i >> 1);
                if (R < L) {
                    const float z0 = fmaf(acc[j][2 * i], cbs[jo], cbb[jo]);
                    const float z1 = fmaf(acc[j][2 * i + 1], cbs[jo + 1], cbb[jo + 1]);
                    ys.store_at_byte(ys.offset_b(R, 16 * (gl & 3) + cl), uint16_t(cvt4(z0, z1, 0.f, 0.f)));
                }
            }
    }
    // the BD16 k33 d2 GEMM of group gl, m-tiles mt0, mt0 + 1 (taps on clamped = replicate rows; fp16 partial sums flushed every 9
    // k-steps)
    __device__ __forceinline__ void bd_gemm(int gl, int mt0, float (&acc)[2][8]) const {
        const auto xg = c.sm.get<SLay::X8>().plane(gl, 52).with_map(RowClamp{0, L - 1});   // group gl's sample rows, replicate clamp
        int lrow[2];   // ldmatrix row of this lane: matrices (rows 0-7, 8-15) x (taps 2s, 2s+1)
#pragma unroll
        for (int j = 0; j < 2; ++j) lrow[j] = 16 * (mt0 + j) + (c.lane & 7) + 8 * ((c.lane >> 3) & 1);
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[j][i] = 0.f;
        FragC fc[2];
        FragB8 wb[2];
#pragma unroll
        for (int s = 0; s < 17; ++s) {
            if ((s & 1) == 0) {
                const Tiles slot = c.ring.wait(E_BD5 + s / 2);
                if (s < 16) {   // BD entry j < 8: [group 8][K64 (k-steps 2j, 2j+1)][N16]; entry 8: [group 8][K32 (k-step 16)][N16]
                    const auto wv = f8c::qb_view<8, 64, 16>(slot);
                    wb[0] = f8c::ldv(wv, {gl, 0, 0});
                    wb[1] = f8c::ldv(wv, {gl, 32, 0});
                } else {
                    wb[0] = f8c::ldv(f8c::qb_view<8, 32, 16>(slot), {gl, 0, 0});
                }
                c.ring.release(E_BD5 + s / 2, c.lane);
            }
            if (s % 9 == 0) { fc[0].clear(); fc[1].clear(); }
            const int t0 = 2 * s;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const FragA8 a = xg.load_row(lrow[j] + 2 * (s < 16 ? t0 + (c.lane >> 4) : 32) - 32, 0);
                fc[j] = mlbased_core::mma(a, wb[s & 1], fc[j]);
            }
            if (s == 8 || s == 16) {
#pragma unroll
                for (int j = 0; j < 2; ++j) flush(acc[j], fc[j]);
            }
        }
    }
    // Z8 zero rows 0, L + 1 of the post conv's zero pad (Z8 aliases X8: the BD reads are done)
    __device__ __forceinline__ void zero_pad_rows() const {
        if (c.tid < 2 * 2 * 3) {
            const int Gl = c.tid / 6, side = (c.tid / 3) & 1, k = c.tid % 3;
            z8.plane(Gl, ZROWS).store_elems(side * (L + 1), 16 * k, make_uint4(0, 0, 0, 0));
        }
    }
    // Z8 rows = e4m3(softclamp(v * gelu_ap(g)) / sA_post), (v | g) = vg(Y): warp n-tile nl = w & 7 (G = 2hf + nl / 4, vnt = nl & 3),
    // m-tiles mt0, mt0 + 1; k-step s reads slice vg_slice(G, hf, s) (the own slices first, the peer's after B_XY)
    __device__ __forceinline__ void value_gate() const {
        const int nl = c.warp & 7, Gl = nl >> 2, vnt = nl & 3, mt0 = 2 * (c.warp >> 3);
        float av[2][8];
        vg_gemm(nl, mt0, av);
        csync();   // Z8 zero rows written (Z8 over X8; every warp is past BD)
        const float inv_sa_post = V5->inv_sa_post;
        const bool thh = V5->tanh_hard != 0;
        const int lc = 8 * vnt + 2 * q, vi = Gl * 32 + lc;
        float cvs[2], cvb[2], cgs[2], cgb[2], cbt[2];
        float4 cth[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            cvs[e] = V5->vs[vi + e]; cvb[e] = V5->vb[vi + e]; cgs[e] = V5->gs[vi + e]; cgb[e] = V5->gb[vi + e];
            cbt[e] = V5->beta[vi + e]; cth[e] = V5->th[vi + e];
        }
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int Rl = (mt0 + j) * 16 + gr + 8 * i;
                if (Rl >= L) continue;
                float z[2];
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const float v = fmaf(av[j][2 * i + e], cvs[e], cvb[e]);
                    const float g = fmaf(av[j][4 + 2 * i + e], cgs[e], cgb[e]);
                    if (thh) {   // all-hard: max(min(alpha*clamp(x,+-64) + beta, hi), lo)
                        const float4 t = cth[e];
                        const float x = fminf(64.f, fmaxf(-64.f, v * gelu_ap(g)));
                        z[e] = fmaxf(fminf(__fadd_rn(__fmul_rn(t.x, x), t.y), t.w), t.z) * inv_sa_post;
                    } else {
                        z[e] = softclamp_acc(v * gelu_ap(g), cbt[e]) * inv_sa_post;
                    }
                }
                z8.plane(Gl, ZROWS).store_elems(1 + Rl, lc, uint16_t(cvt4(z[0], z[1], 0.f, 0.f)));
            }
    }
    // the v | g GEMM of n-tile nl (output group G = 2hf + nl / 4), m-tiles mt0, mt0 + 1
    __device__ __forceinline__ void vg_gemm(int nl, int mt0, float (&av)[2][8]) const {
        const int G = 2 * c.hf + (nl >> 2);
        int lrs[2];   // ldmatrix row of this lane (rows 0-7 | 8-15 of the m-tile, chunks ch0 | ch0 + 1)
#pragma unroll
        for (int j = 0; j < 2; ++j) lrs[j] = min((mt0 + j) * 16 + (c.lane & 7) + 8 * ((c.lane >> 3) & 1), L - 1);
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 8; ++i) av[j][i] = 0.f;
        FragC fc[2];
        fc[0].clear(); fc[1].clear();
        FragB8 wv[2];
        bool peer_ok = false;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if ((s & 1) == 0) {
                const Tiles slot = c.ring.wait(E_VG + s / 2);
                const auto vv = f8c::qb_view<8, 64, 16>(slot);   // VG entry j: [n-tile 8][K64 (k-steps 2j, 2j+1)][N16]
                wv[0] = f8c::ldv(vv, {nl, 0, 0});
                wv[1] = f8c::ldv(vv, {nl, 32, 0});
                c.ring.release(E_VG + s / 2, c.lane);
            }
            const int sl = vg_slice(G, c.hf, s);
            if (!peer_ok && (sl & 1) != c.hf) { c.bars.wait(B_XY, 0); peer_ok = true; }
            const int ch0 = (s & 1) * 2;
            const Y8Rows ysl = y8.plane(sl, 52);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const FragA8 a = ysl.load_at(ysl.offset_b(lrs[j], 16 * (ch0 + (c.lane >> 4))));
                fc[j] = mlbased_core::mma(a, wv[s & 1], fc[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) flush(av[j], fc[j]);
    }
    // U0 plane hf = e4m3(post_conv(Z8) / U0.abi_scale) (grouped 32 -> 32, k3, zero pad): warp = (Gl = w >> 3, nt2 = (w >> 2) & 1,
    // m-tile u = w & 3)
    __device__ __forceinline__ void post_conv() const {
        const int Gl = c.warp >> 3, nt2 = (c.warp >> 2) & 1, u = c.warp & 3;
        const Tiles slot = c.ring.wait(E_PO);
        FragB8 wp[3];
#pragma unroll
        for (int t = 0; t < 3; ++t) wp[t] = f8c::ldv(f8c::qb_view<2, 2, 3, 32, 16>(slot), {Gl, nt2, t, 0, 0});   // [Gl][nt2][tap][K][N]
        c.ring.release(E_PO, c.lane);
        const int Rl0 = u * 16 + gr;
        FragC fc;
        fc.clear();
        const Codes<ZLD> zg = z8.plane(Gl, ZROWS);
        const int zr = min(u * 16 + (c.lane & 7) + 8 * ((c.lane >> 3) & 1), L - 1);   // this lane's row (tap 0: padded row zr)
#pragma unroll
        for (int t = 0; t < 3; ++t) fc = mlbased_core::mma(zg.load_stored_row(zr + t, 16 * (c.lane >> 4)), wp[t], fc);
        float f[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) f[i] = 0.f;
        flush(f, fc);
        const Codes<64> u0c = u0.plane(c.hf, 52);
        const float iu0 = __ldg(&c.p->inv_u0_scale), su0 = __ldg(&c.p->u0_scale);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int Rl = Rl0 + 8 * (i & 1), cl = Gl * 32 + 16 * nt2 + 8 * (i >> 1) + 2 * q;
            if (Rl < L) {
                const float y0 = fmaf(f[2 * i], V5->ps[cl], V5->pb[cl]), y1 = fmaf(f[2 * i + 1], V5->ps[cl + 1], V5->pb[cl + 1]);
                const unsigned short qc = f8c::f2q2(y0 * iu0, y1 * iu0);
                u0c.store_elems(Rl, cl, qc);
                if (dbg.u0) {
                    const uint2 hq = _cvt_e4m3x4_hx4(qc);
                    G2Rows(dbg.u0).from_row(c.we.row0 * chainrt::ChainRows::kC2 + Rl).store_elems(0, 64 * c.hf + cl, __hmul2(bitcast<__half2>(hq.x), __float2half2_rn(su0)));
                }
            }
        }
    }
};

}  // namespace g2split
}  // namespace mlchest

#endif  // CUPHY_ML_CHEST_MODEL_CHAIN_BLOCKS_G2_CUH
