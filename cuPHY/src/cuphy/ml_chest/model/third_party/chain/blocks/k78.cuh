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

#ifndef CUPHY_ML_CHEST_MODEL_CHAIN_BLOCKS_K78_CUH
#define CUPHY_ML_CHEST_MODEL_CHAIN_BLOCKS_K78_CUH

// K78 register tensors (kernels/k78.cuh).  The K8 GEMMs (pw, out_pw, ps_linear) are core tensors and bmma (below).  The K7
// conv-GEGLU up block runs FP16 m16n8k16 HMMAs with f32 accumulators on n8 column blocks (cg_reduce: 9 blocks of tap triples,
// cg_geglu_pw: value / gate n8 pairs, cg_expand: n8 ranges chosen per warp at run time), not whole 16-column tiles, and the PS2
// encode stores fragment rows as channel quads, so these small tensors carry the lane mapping instead and the layer writes model
// math on them:
//   HTapWeights<U, NT>   fp16 B operands of NT n8 column blocks for U taps / sub-steps (an HParamBufferB 16 x 16 record = 2 blocks)
//   TapAcc<NT>           the f32 accumulators of NT n8 column blocks of one 16-row tile; pair(t, h) / row(lane, h) / col(lane)
//   S2dGroupRows         the 4 x 16 s2d rows x 4 fine rows of one channel pair a thread moves from global into the X rows
//   U1Residual           the U1 (fp16) residual of a warp's out_pw elements, tiles slot and slot + 4
//   tap_triple_sum       the fp32 sum of one row's 11 tap triples (all loads in flight first, then the ascending sum)
//   encode_store_ps2     PS2 = rn16(clamp(fma(y, mul, add)) * scale) of an f32 accumulator tile, stored as channel quads
#include "chain_blocks.cuh"

namespace mlchest {
namespace k78 {
#ifdef __CUDACC__
using blk::FragC;
using HFragB = mlbased_core::MMAMatrixB<mlbased_core::DType::F16>;

template <int U, int NT>
struct HTapWeights {
    uint2 reg[U][NT];   // [tap][n8 block]: the lane's two B registers
    // the two n8 blocks of a 16 x 16 record -> flat (tap-major) blocks f, f + 1
    BLK_DEV void set_record(int f, const HFragB& r) {
        reg[f / NT][f % NT] = make_uint2(r.reg[0][0], r.reg[0][1]);
        if (f + 1 < U * NT) reg[(f + 1) / NT][(f + 1) % NT] = make_uint2(r.reg[0][2], r.reg[0][3]);
    }
    // records i = 0 .. ceil(U NT / 2) - 1 of a ParamBuffer read view at coord_of(i)
    template <class View, class CoordOf>
    BLK_DEV void load(const View& v, CoordOf coord_of, int lane) {
        ML_UNROLL for (int i = 0; i < (U * NT + 1) / 2; ++i) set_record(2 * i, v.load_from_lane(coord_of(i), lane));
    }
};

template <int NT>
struct TapAcc {
    float c[NT][4];   // block t: (row(lane, 0), col(lane) + 0 / 1), (row(lane, 1), ...)
    BLK_DEV static int row(int lane, int h) { return FragC::lane_row(lane, 0) + 8 * h; }   // tile row of the lane's pair h
    BLK_DEV static int col(int lane) { return FragC::lane_col(lane, 0); }                  // column of the lane's pairs in a block
    BLK_DEV void clear() { ML_UNROLL for (int t = 0; t < NT; ++t) ML_UNROLL for (int r = 0; r < 4; ++r) c[t][r] = 0.f; }
    BLK_DEV void set_bias(int t, float2 bias) { c[t][0] = bias.x; c[t][1] = bias.y; c[t][2] = bias.x; c[t][3] = bias.y; }   // per-column bias
    BLK_DEV float2 pair(int t, int h) const { return make_float2(c[t][2 * h], c[t][2 * h + 1]); }
    BLK_DEV void mma(int t, const blk::FragA16& a, uint2 b) { blk::hmma(c[t], a, b.x, b.y); }
    // f(t, h, row, col) for the lane's element pairs: block t, half h at tile row `row`, tile column `col` (8 t + the lane's column)
    template <class F>
    BLK_DEV void for_each(int lane, F f) const {
        ML_UNROLL for (int t = 0; t < NT; ++t) ML_UNROLL for (int h = 0; h < 2; ++h) f(t, h, row(lane, h), 8 * t + col(lane));
    }
};
BLK_DEV uint32_t h2bits(float2 v) { return mlbased_core::bitcast<uint32_t>(__floats2half2_rn(v.x, v.y)); }   // rn16 pair as a word
// cg_geglu_pw element pair: rn16(softclamp(c64(v) * gelu_ap(c64(g)), beta))
BLK_DEV __half2 geglu_softclamp2(float2 v, float2 g, float2 beta) {
    return __floats2half2_rn(blk::geglu_softclamp_f32(v.x, g.x, beta.x), blk::geglu_softclamp_f32(v.y, g.y, beta.y));
}

struct S2dGroupRows {
    uint32_t w[4][4];   // [chunk c4 (rows 16 c4 ..)][fine row i]: the fp16 pair of channels (col, col + 1)
    // the chunks of a [rows][4 fine][channels] view from row0 at channel pair col (chunks past `rows`: zero)
    template <class View, class Ld>
    BLK_DEV void load(const View& v, int row0, int col, Ld ld, int rows, bool full) {
        ML_UNROLL for (int c4 = 0; c4 < 4; ++c4)
            ML_UNROLL for (int i = 0; i < 4; ++i) w[c4][i] = (full || 16 * c4 < rows) ? v.load_with({row0 + 16 * c4, i, col}, ld) : 0u;
    }
    // chunk c4 in s2d column order after the per-pair map f: [channel col: fine rows 0..3 | channel col + 1: fine rows 0..3]
    template <class F>
    BLK_DEV uint4 s2d(int c4, F f) const {
        uint32_t h[4];
        ML_UNROLL for (int i = 0; i < 4; ++i) h[i] = f(w[c4][i]);
        return make_uint4(__byte_perm(h[0], h[1], 0x5410), __byte_perm(h[2], h[3], 0x5410), __byte_perm(h[0], h[1], 0x7632),
                          __byte_perm(h[2], h[3], 0x7632));
    }
};

struct U1Residual {
    __half2 x[2][4];   // [tile slot | slot + 4][accumulator register]
    // the U1 rows (fp16 row view, rows past last clamped) of tiles slot, slot + 4 at the columns of column tile k
    template <class View>
    BLK_DEV void load(const View& u1, int slot, int k, int last, int lane) {
        ML_UNROLL for (int ti = 0; ti < 2; ++ti)
            ML_UNROLL for (int e = 0; e < 4; ++e)
                x[ti][e] = u1.template load_elems<__half2>(min(16 * (slot + 4 * ti) + FragC::lane_row(lane, e), last), 16 * k + FragC::lane_col(lane, e));
    }
};

// sum over the 11 tap triples e (ascending, fp32) of tap-triple rows tb0 + clamp(rl + 3 e - 16) (column 2 e: the triple's output pair)
template <class TView>
BLK_DEV float2 tap_triple_sum(const TView& T, int ws, int tb0, int rl, int lo, int hi) {
    uint32_t tv[11];   // all loads in flight before the (ascending, unchanged) fp32 sums
    ML_UNROLL for (int e = 0; e < 11; ++e) tv[e] = T.load_from({ws, tb0 + skf8::clampi(rl + 3 * e - 16, lo, hi), 2 * e});
    float a0 = 0.f, a1 = 0.f;
    ML_UNROLL for (int e = 0; e < 11; ++e) { const float2 f = skf8::h2f(tv[e]); a0 += f.x; a1 += f.y; }
    return make_float2(a0, a1);
}

// PS2 of the f32 accumulator tile (n-blocks k, k + 4) at rows row0: rn16(enc.clamp(y) * scale), lane pairs exchanging halves so that
// each lane stores 4 consecutive channels of one row (rows past the view's: masked)
template <bool SQRT, class Acc, class Enc, class View>
BLK_DEV void encode_store_ps2(const Acc (&cc)[2], int k, const Enc& enc, const View& ps2, int row0, int lane) {
    const float scale = blk::vec_at(enc.scale, 0);
    ML_UNROLL for (int h = 0; h < 2; ++h) {
        const int nt = k + 4 * h, c0 = (k & 1) * 16 + FragC::lane_col(lane, 0);   // PS2 channel of the lane's first pair
        uint32_t code32[4];
        ML_UNROLL for (int e = 0; e < 4; ++e) {
            const float2 y = cc[h].pair(e);
            const int c = c0 + 8 * (e >> 1);
            if constexpr (SQRT) {   // the smooth clamp times 2 (clamp_sq2) and 0.5 scale: rn(z s) == rn(2 z rn(0.5 s))
                const float hs = __fmul_rn(0.5f, scale);
                code32[e] = mlbased_core::bitcast<uint32_t>(__floats2half2_rn(__fmul_rn(enc.clamp2(y.x, c), hs), __fmul_rn(enc.clamp2(y.y, c + 1), hs)));
            } else {
                code32[e] = mlbased_core::bitcast<uint32_t>(__floats2half2_rn(__fmul_rn(enc.template clamp<SQRT>(y.x, c), scale),
                                                                              __fmul_rn(enc.template clamp<SQRT>(y.y, c + 1), scale)));
            }
        }
        blk::store_quads(ps2, row0, 16 * nt, lane, code32);
    }
}

// K8 GEMMs as core tensors of one warp (M = one 16-row tile, K = 64): weights loaded whole from their lane views, A tiles from the
// row views on demand (a_tiles), bmma in the fragment order of the hand-written loops
using QB64 = mlbased_core::QTensorB<64, 16>;     // e4m3 B: one 16-column N tile (out_pw)
using QB64x2 = mlbased_core::QTensorB<64, 32>;   // e4m3 B: two 16-column N tiles (pw value | gate)
using HA16 = mlbased_core::HTensorA<16, 16>;     // fp16 A: one K16 step of 16 Y rows (ps_linear)
using HB16x2 = mlbased_core::HTensorB<16, 32>;   // fp16 B: one K16 step of two 16-column N tiles (ps_linear n-blocks k | k + 4)
using HAcc = mlbased_core::HTensorA<16, 16>;     // fp16 m16n16 accumulator
using HAcc2 = mlbased_core::HTensorA<16, 32>;    // fp16 m16n32 accumulator
using PsAcc = mlbased_core::TensorAccF32<16, 32>;   // fp32 m16n32 accumulator (ps_linear)
// the 16 x 64 A operand of row tile mt of a row view, its K tiles loaded where the bmma issues them (ldmatrix through the row map)
template <class RV>
BLK_DEV auto a_tiles(const RV& rv, int mt, int lane) {
    return mlbased_core::tiles<16, 64>([rv, mt, lane](int, int kc) { return rv.load_from(16 * mt, RV::MMAType::COLS * kc, lane); });
}
// rows r0 .. r0 + R - 1 of the 16-column tiles k, k + 4 of a [rows][128] weight view as one [R][32] view (column 16 h + c ->
// 64 h + 16 k + c)
template <int R = 64, class W>
BLK_DEV auto cols_k_k4(const W& w, int k, int r0 = 0) {
    return w.template slice<R, 128>({r0, 16 * k}).template split<-1, 2>().template split<-1, 4>().template shrink<-2>().template squeeze<-2>().template flatten<-2, -1>();
}
#endif  // __CUDACC__
}  // namespace k78
}  // namespace mlchest

#endif  // CUPHY_ML_CHEST_MODEL_CHAIN_BLOCKS_K78_CUH
