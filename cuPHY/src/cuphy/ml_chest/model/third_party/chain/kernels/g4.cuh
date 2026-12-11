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

#ifndef CUPHY_ML_CHEST_MODEL_CHAIN_KERNELS_G4_CUH
#define CUPHY_ML_CHEST_MODEL_CHAIN_KERNELS_G4_CUH

// G4 of the mx2c chain: K9 skip2 + K10 dec2 swin + K11 head in one launch, runtime B and H, on a device-made work list.
//   K9 (blocks/g4.cuh Up4): dec_stages.2.up cg_reduce / cg_pw / cg_expand as FP16 Q-ops (HMMA m16n8k16, f32 accumulate), the S0
//      skip_norm2 as a hybrid-sqrt clamp;  K10 (blocks/g4.cuh Dec2Swin): attention to_qkv / to_out FP8, FFN FP16, guards and GeGLU gmc
//      as hybrid-sqrt clamps;  K11 (blocks/g4.cuh Head11): head / fuse / up FP16 (hard direct_norm clamp).
// ABI (tokens-major): PS2h fp16 [B][H/2][32] (consumer-ready skip_norm2 output of channels 0..31), S0 fp16 [B][H/2][32] (skip_norm2
//   of channels 32..63 applied here), E fp16 [B][H/2][32], D fp16 [B][H/2][16] -> Y fp16 [B][H][8].
// Numerics (golden: ai-ran/cuda_export/mxkn_g4b.py; per-op table in NOTES_mx_g4b.md) are those of the blocks.
// Work: one item = one window segment (entry b0, windows a0 .. a0 + n - 1 of the 2k windows of the entry; chain_common.cuh work list);
// one CTA (28 warps, 1 / SM) runs phase A on the segment's coarse rows 4 a0 - 11 .. 4 (a0 + n) + 10 (replicate at the sample
// edges), then n + 1 dec2 windows (one per warp; the extra one is the head halo) and the head on the n output m-tiles.
// PDL: S0 / E / D (>= 2 launches old) and all params are read before griddepcontrol.wait, PS2h after it (coherent loads).
#include "chain_common.cuh"
#include "blocks/g4.cuh"
#include "varh_geom.h"

#include <algorithm>

namespace mlchest {
namespace g4 {

#ifdef __CUDACC__
G4_DEV void pdl_wait() { CPROBE_WCALL(4); skf8::pdl_wait(); CPROBE_WRET(4); }
G4_DEV void pdl_trigger() { CPROBE_TRIG(4); skf8::pdl_trigger(); }

// ================================================================================================ the layer: one work-list item
// the roles of a thread in each stage, derived at their use from its thread index (no role registers held across the stages)
struct G4Roles {
    int tid;
    G4_DEV int warp() const { return tid >> 5; }
    // cg_reduce tap sums: item (R row tap_row(), group tap_group()) of the ROLE 0 instance (tap_group() 8: no item)
    template <int NPWt> G4_DEV int tap_group() const { return min(tid / NPWt, 8); }
    template <int NPWt> G4_DEV int tap_row() const { return tid - tap_group<NPWt>() * NPWt; }
    // cg_pw: warp = (m-tile, n8 column tile); cg_expand: warp = (m-tile, fine row of the s2d output)
    G4_DEV int pw_mtile() const { return warp() >> 2; }
    G4_DEV int pw_ntile() const { return warp() & 3; }
    G4_DEV int expand_mtile() const { return warp() >> 2; }
    G4_DEV int expand_fine() const { return warp() & 3; }
    // dec2 swin: warp w runs the item's window w (w < n + 1); its U2 rows come from expand quad w >> 2
    G4_DEV int window() const { return warp(); }
    // head: warp w produces cat tile w; output m-tile consumer (CBAL: tile 24 on the otherwise idle warp 27, -1: none)
    template <bool CBAL, int NWARP> G4_DEV int head_consumer() const {
        const int w = warp();
        return CBAL ? (w == NWARP - 1 ? 24 : (w == 24 ? -1 : w)) : w;
    }
};
// PDL schedule of an instance (pdl_mode(k)): pre-wait work W and the own launch_dependents point T
struct PdlSchedule {
    int pre, trig;
    enum { kWaitAtEntry = 0, kPreParams = 1, kPreLoads = 2, kPreFull = 3 };   // W
    enum { kTrigAfterWait = 0, kTrigAfterWindows = 1, kTrigAtEnd = 2 };        // T
    G4_DEV explicit PdlSchedule(int pdlm) : pre(pdlm & 3), trig((pdlm >> 2) & 3) {}
};

template <class C>
struct G4Layer {
    using L = typename C::LayT;
    static constexpr bool kPolyLate = std::is_same_v<L, LayP6>;   // poly constants after the T(S0) taps (their region overlaps RBS)
    // multi-item CTAs at k > kG4PairMaxK (Lay): the K9 constants resident (Lay::CSR, copied by the CTA's first item); later items issue
    // no per-thread constant copies and skip their wait + CTA barrier (the QX barrier inits are ordered by the R-complete barrier)
    static constexpr bool kCSR = C::MIB && C::KK > kG4PairMaxK && std::is_same_v<L, Lay>;
    using CSReg = std::conditional_t<kCSR, Lay::CSR, typename L::CS>;
    static constexpr int NTH = C::NTH, NWARP = C::NWARP, n = C::n, L0 = C::L0, L1 = C::L1;
    static constexpr int XRt = C::XRt, NPWt = C::NPWt, NEXt = C::NEXt, NWt = C::NWt, NOt = C::NOt;
    static constexpr int XRs = C::XRs, NPWs = C::NPWs, NEXs = C::NEXs, NWs = C::NWs;   // one segment (pair items: two segments)
    static constexpr int MTc = (XRt + 15) / 16, MTPWc = (NPWt + 15) / 16, MTEXc = (NEXt + 15) / 16;   // X / P / U m-tiles
    const Params* __restrict__ P;
    const __half* ps2h; const __half* s0; const __half* E; const __half* D; __half* Y;
    const int pdlm, item;
    const mlc::PlanCtx epc;
    const int tid, lane;
    const G4Roles role;
    int b0 = 0, a0 = 0;   // the item: entry (sample) b0, first window a0
    mlbased_core::SmemArena sm = mlbased_core::SmemArena::dynamic();
    typename L::Bars::View bars = sm.get<typename L::Bars>();
    uint o[2][4];   // RCH: the window output for the head of the same warp

    G4_DEV G4Layer(const Params* p, const __half* ps2h_, const __half* s0_, const __half* E_, const __half* D_, __half* Y_, int pdlm_, int item_,
                   const mlc::PlanCtx& epc_)
        : P(p), ps2h(ps2h_), s0(s0_), E(E_), D(D_), Y(Y_), pdlm(pdlm_), item(item_), epc(epc_), tid(threadIdx.x), lane(threadIdx.x & 31),
          role{int(threadIdx.x)} {}
    G4_DEV PdlSchedule pdl() const { return PdlSchedule(pdlm); }
    // the item's sample rows (made at the use: no 64-bit sample base kept live across the phases; segment j of a pair item: entry b0 + j)
    G4_DEV CoarseRows coarse(const __half* p, int j = 0) const {
        const int b = b0 + j;
        return CoarseRows(mlbased_core::ViewPtr{const_cast<__half*>(p)}, {(b + 1) * L1, 4, 32}).window(size_t(b) * L1, L1);
    }
    G4_DEV FineRows fine(const __half* p, int c, int j = 0) const {
        const int b = b0 + j;
        return FineRows(mlbased_core::ViewPtr{const_cast<__half*>(p)}, {(b + 1) * L0, c}).window(size_t(b) * L0, L0);
    }
    G4_DEV YRows yrows(int j = 0) const {
        const int b = b0 + j;
        return YRows(mlbased_core::ViewPtr{Y}, {(b + 1) * L0, 16}).window(size_t(b) * L0, L0);
    }
    // segment of a stacked row / window index (per rows of one segment); pair items stack whole entries (first window 0)
    G4_DEV int seg_of(int idx, int per) const {
        if constexpr (C::S > 1) return idx >= per ? 1 : 0;
        else return 0;
    }
    // the item's X rows (coarse rows of S0 / PS2h from 4 a0 - 11; a pair item: segment 1's rows after segment 0's XRs rows)
    G4_DEV auto x_rows(const __half* p) const {
        if constexpr (C::S > 1) return blk::SplitRows<CoarseRows>{coarse(p, 0), coarse(p, 1), 4 * a0 - 11 + XRs, XRs};
        else return coarse(p);
    }
    // U row of fine position 0 of segment j (U rows of the segments one after the other, 16 (n + 1) each)
    G4_DEV int ubase_of(int j) const { return j * 16 * NWs - (16 * a0 - 8); }
    // P row of expand row e, tap offset d (replicate clamp at the sample edges; pair items: within the row's segment)
    G4_DEV int prow(int e, int d) const {
        if constexpr (C::S > 1) {
            const int j = seg_of(min(e, NEXt - 1), NEXs);
            return min(skf8::clampi(4 * a0 - 2 + (e - j * NEXs) + d, 0, L1 - 1) - (4 * a0 - 3) + j * NPWs, NPWt - 1);
        } else {
            return min(skf8::clampi(4 * a0 - 2 + e + d, 0, L1 - 1) - (4 * a0 - 3), NPWt - 1);
        }
    }
    // T row of R row r (pair items: segment j's rows 16 j further, the X / T row spacing XRs - NPWs)
    G4_DEV int trow(int r) const { return r + (XRs - NPWs) * seg_of(r, NPWs); }

    // ---------------------------------------------------------------------------------------------- forward
    // a pair item: the whole entries b, b + 1 (C::S == 2)
    G4_DEV void forward_pair(int b) {
        b0 = b; a0 = 0;
        run();
    }
    G4_DEV void forward(int seg) {
        bind_item(seg);
        run();
    }
    G4_DEV void run() {
        if (pdl().pre == PdlSchedule::kWaitAtEntry) pdl_wait();
        init_barriers();
        if constexpr (C::OVL) cg_reduce_split();
        else cg_reduce();
        cg_pw();
        cg_expand();
        dec2_swin();
        head();
    }
    // segment seg = b0 * 2K + a0 (WindowPool<K> tile order); the entry's rows start at row base b0 * K units (UniformWork<K>::row0).
    // (Kept in this closed form: the TilePool::locate / row0 forms reorder the 72-register allocation of the ROLE 3 instances.)
    G4_DEV void bind_item(int seg) {
        const int seg0 = unsigned(seg);
        b0 = seg0 / (2 * C::KK); a0 = seg0 - b0 * (2 * C::KK);
    }
    // parameter barriers 0..9 (once per CTA: a multi-item CTA's later items wait on phase parity item & 1), the QX quad / window-init /
    // cat-E / edge-read barriers (one producer warp each)
    G4_DEV void init_barriers() {
        if (role.warp() == 0) {
            if (lane == 0) {
                if (!C::MIB || item == 0) for (int i = 0; i < 10; ++i) bars.init(i, 1);
                for (int i = 0; i < QXN; ++i) bars.init(QXB + i, 4 * 32);
                for (int i = QX_WBI; i < QX_NB; ++i) bars.init(i, 32);
                bars.fence_init();
            }
            __syncwarp();
        }
    }
    // K9 constants (per-thread 16 B async copies) of the CTA; ALL: both cg_reduce fragment halves + the clamp constants as well
    template <bool ALL, bool RBP = ALL>
    G4_DEV void issue_phase_a_params() const {
        if (tid == 0) {   // (thread 0 initialised the mbarriers)
            mlbased_core::copy_async(sm.get<typename L::RBS>(), P->a.red_s, bars, 7);
            if (ALL) {
                if (RBP) mlbased_core::copy_async(sm.get<typename L::RBP>(), P->a.red_p, bars, 8);
                if constexpr (!kPolyLate) mlbased_core::copy_async(sm.get<typename L::POLY>(), P->poly, bars, 9);   // (else after the T(S0) taps)
            }
        }
        if (!kCSR || item == 0) mlbased_core::copy_cp16(sm.get<CSReg>(), P->a.c, tid, NTH);
        chainrt::CpAsync::commit();
    }
    // the cg_reduce B fragments of PS2 group pair gp (4 taps), read from the parameters in global memory
    using RedPFrag = decltype(lv(std::declval<const Params&>().a.red_p.get_view_rd(), {0, 0, 0, 0}, 0));
    // ... packed into the item registers of the warp-specialised phase A (fragment uu -> s0v[2 uu], s0v[2 uu + 1])
    template <int NI>
    G4_DEV void load_red_p(uint2 (&rv)[NI], int gp) const {
#pragma unroll
        for (int uu = 0; uu < 4; ++uu) {
            const RedPFrag f = lv(P->a.red_p.get_view_rd(), {gp, uu, 0, 0}, lane);
            rv[2 * uu] = make_uint2(f.reg[0][0], f.reg[0][1]);
            rv[2 * uu + 1] = make_uint2(f.reg[0][2], f.reg[0][3]);
        }
    }
    // T(PS2) unit u of a group-B warp with its fragments in registers (ROLE 3: every unit of the warp has the same pair gp)
    G4_DEV void t_ps2_unit_regs(const TRows& T, int u, const RedPFrag (&rb)[4]) const {
        const int m = u >> 2, gp = u & 3;
        const auto pv = x_rows(ps2h);
        RowSlideA a;
        a.load([&](int l, int q) { return pv.load_with({4 * a0 - 11 + min(l, XRt - 1), q, 8 * gp}, chainrt::LdCoherentV4{}); }, 16 * m, lane);
        AccF1 acc0, acc1;
        U4::t_ps2_regs(rb, a, acc0, acc1);
        U4::t_store(T, acc0, m, 2 * gp, lane);
        U4::t_store(T, acc1, m, 2 * gp + 1, lane);
    }
    // T(PS2) unit u (m-tile, group pair gp): the PS2h rows (coherent loads: predecessor output) of the X rows of the m-tile
    G4_DEV void t_ps2_unit(const TRows& T, int u) const {
        const int m = u >> 2, gp = u & 3;
        const auto pv = x_rows(ps2h);
        RowSlideA a;
        a.load([&](int l, int q) { return pv.load_with({4 * a0 - 11 + min(l, XRt - 1), q, 8 * gp}, chainrt::LdCoherentV4{}); }, 16 * m, lane);
        AccF1 acc0, acc1;
        U4::t_ps2(sm.get<typename L::RBP>().get_view_rd(), a, gp, -1, acc0, acc1, lane);
        U4::t_store(T, acc0, m, 2 * gp, lane);
        U4::t_store(T, acc1, m, 2 * gp + 1, lane);
    }

    // ---------------------------------------------------------------------------------------------- skip_norm2 + cg_reduce, warp-specialised
    // warps < NA: S0 skip_norm2, T(S0) taps (+ the cg_pw / cg_expand and K10 parameter copies); the others: T(PS2) taps after the wait
    G4_DEV void cg_reduce_split() {
        constexpr int NITA = (L::kXR * 32 + C::NTA - 1) / C::NTA;
        static_assert(L::TS::kEnd <= L::SMEM, "T(S0) staging from the phase-B param region");
        const bool s0_group = role.warp() < C::NA;
        static_assert(C::NB % 4 == 0, "a group-B warp's units share one group pair");
        // group A: its S0 items; group B: its 4 cg_reduce fragments, loaded before the boundary barrier, in the same
        // registers (the two groups' values are never live in one thread: one register set instead of two across the barrier)
        static_assert(NITA >= 8, "a group-B warp's 4 fragments fit its S0 item registers");
        uint2 s0v[NITA];
        if (pdl().pre == PdlSchedule::kPreParams) {   // params before the wait, S0 after it
            __syncthreads();   // mbarrier inits (thread 0) before the bulk copies' expect_tx
            issue_phase_a_params<true, false>();
            pdl_wait();
        }
        if (s0_group) U4::load_s0<NITA, C::NTA>(s0v, x_rows(s0), 4 * a0 - 11, tid, lane, XRt);   // S0 items, issued first
        else load_red_p(s0v, (role.warp() - C::NA) & 3);
        if (pdl().pre != PdlSchedule::kPreParams) issue_phase_a_params<true, false>();
        if (!kCSR || item == 0) {
            chainrt::CpAsync::wait_group0();
            __syncthreads();   // constants, mbarrier inits
        }
        if (pdl().pre == PdlSchedule::kPreLoads) pdl_wait();   // S0 loads + params before the wait, no compute
        if (s0_group) reduce_s0_group(s0v);
        else reduce_ps2_group(s0v);
        __syncthreads();   // R complete (both halves)
    }
    template <int NI>
    G4_DEV void reduce_s0_group(const uint2 (&s0v)[NI]) {
        constexpr int NA = C::NA, NTA = C::NTA;
        const auto xhv = sm.get<typename L::XH>(mlbased_core::RowClampHi{XRt - 1});   // rows past the last read the last
        const auto TS = sm.get<typename L::TS>();
        const K9Const& CS = *sm.get<CSReg>();
        U4::s0_norm<NI, NTA>(CS, s0v, xhv, tid, lane, XRt);
        chainrt::NamedBarrier::sync(1, NTA);
        bars.template wait_sleep<kSleepNs>(7, C::par(item));
        const auto rbs = sm.get<typename L::RBS>().get_view_rd();
        for (int u = role.warp(); u < MTc * 8; u += NA) {   // T(S0) -> TS
            const int m = u >> 3, g8 = u & 7;
            U4::t_store(TS, U4::t_s0(rbs, xhv, m, g8, lane), m, g8, lane);
        }
        chainrt::AsyncProxy::fence_shared();   // every X / fragment reader must precede TMA reuse
        chainrt::NamedBarrier::sync(1, NTA);   // X half dead -> pw / ex fragments (the k = 6 pair layout: the cg_reduce fragments dead -> poly)
        if (tid == 0) {
            mlbased_core::copy_async(sm.get<typename L::PWEX>(), P->a.pwex, bars, 5);
            if constexpr (kPolyLate) mlbased_core::copy_async(sm.get<typename L::POLY>(), P->poly, bars, 9);
        }
        for (int it = tid; it < 8 * NPWt; it += NTA) {
            const int g8 = it / NPWt, r = it - g8 * NPWt;
            U4::tap(TS, CS, sm.get<typename L::Rr>(), r, g8, 1, trow(r));
        }
        chainrt::AsyncProxy::fence_shared();
        chainrt::NamedBarrier::sync(1, NTA);   // TS dead -> phase-B params
        if (tid == 0) {
            Dec2Swin::issue_params(P->b, sm.get<typename L::PB>(), bars);
        }
        pdl_wait();      // (every global write comes later)
        if (pdl().trig == PdlSchedule::kTrigAfterWait) pdl_trigger();
    }
    template <int NI>
    G4_DEV void reduce_ps2_group(const uint2 (&rv)[NI]) {
        RedPFrag rbp[4];
#pragma unroll
        for (int uu = 0; uu < 4; ++uu) {
            rbp[uu].reg[0][0] = rv[2 * uu].x; rbp[uu].reg[0][1] = rv[2 * uu].y;
            rbp[uu].reg[0][2] = rv[2 * uu + 1].x; rbp[uu].reg[0][3] = rv[2 * uu + 1].y;
        }
        constexpr int NA = C::NA, NB = C::NB, NTA = C::NTA, NTB = C::NTB;
        const auto TH = sm.get<typename L::TH>();
        pdl_wait();      // PS2h = predecessor output
        if (pdl().trig == PdlSchedule::kTrigAfterWait) pdl_trigger();
        for (int u = role.warp() - NA; u < MTc * 4; u += NB) t_ps2_unit_regs(TH, u, rbp);   // T(PS2) -> TH
        chainrt::NamedBarrier::sync(2, NTB);
        for (int it = tid - NTA; it < 8 * NPWt; it += NTB) {
            const int g8 = it / NPWt, r = it - g8 * NPWt;
            U4::tap(TH, *sm.get<CSReg>(), sm.get<typename L::Rr>(), r, g8, 0, trow(r));
        }
    }

    // ---------------------------------------------------------------------------------------------- skip_norm2 + cg_reduce, sequential
    G4_DEV void cg_reduce() {
        constexpr int NIT = (L::kXR * 32 + NTH - 1) / NTH;   // 5 S0 items per thread at most
        // the thread's tap-sum item, computed up front (its divide off the pre-wait path of the parameter copies: plan 1, +0.7 us otherwise)
        const int tgl = role.tap_group<NPWt>(), tr = role.tap_row<NPWt>();
        uint2 s0v[NIT];
        if (pdl().pre == PdlSchedule::kPreParams) {   // params before the wait, S0 after it
            __syncthreads();   // mbarrier inits before the bulk copy's expect_tx
            issue_phase_a_params<false>();
            pdl_wait();
        }
        if (pdl().pre != PdlSchedule::kPreParams) issue_phase_a_params<false>();   // (before the S0 loads: their address math may wait on a spilled sample index)
        U4::load_s0<NIT, NTH>(s0v, x_rows(s0), 4 * a0 - 11, tid, lane, XRt);
        chainrt::CpAsync::wait_group0();
        __syncthreads();   // constants, cg_reduce fragments, mbarrier inits
        if (pdl().pre == PdlSchedule::kPreLoads) pdl_wait();   // S0 loads + params before the wait, no compute
        U4::s0_norm<NIT, NTH>(*sm.get<CSReg>(), s0v, sm.get<typename L::XH>(mlbased_core::RowClampHi{XRt - 1}), tid, lane, XRt);
        __syncthreads();
        if (tid == ISS) {   // phase-B params now (S0 data landed; PB / poly regions untouched by phase A)
            Dec2Swin::issue_params(P->b, sm.get<typename L::PB>(), bars);
            if constexpr (!kPolyLate) mlbased_core::copy_async(sm.get<typename L::POLY>(), P->poly, bars, 9);
        }
        if (tid == 32)   // PS2-group cg_reduce fragments (needed after the wait)
            mlbased_core::copy_async(sm.get<typename L::RBP>(), P->a.red_p, bars, 8);
        taps_s0(tgl, tr);
        pdl_wait();      // PS2h = predecessor output; every global write comes later
        if (pdl().trig == PdlSchedule::kTrigAfterWait) pdl_trigger();
        taps_ps2(tgl, tr);
    }
    // T(S0) units (m-tile, group g8 of 8..15) and their tap sums (R columns of the S0 groups)
    G4_DEV void taps_s0(int tgl, int tr) {
        const auto xhv = sm.get<typename L::XH>(mlbased_core::RowClampHi{XRt - 1});
        const auto TH = sm.get<typename L::TH>();
        bars.template wait_sleep<kSleepNs>(7, C::par(item));
        const auto rbs = sm.get<typename L::RBS>().get_view_rd();
        for (int u = role.warp(); u < MTc * 8; u += NWARP) {
            const int m = u >> 3, g8 = u & 7;
            U4::t_store(TH, U4::t_s0(rbs, xhv, m, g8, lane), m, g8, lane);
        }
        chainrt::AsyncProxy::fence_shared();   // fence each thread's X accesses before the issuer reuses it
        __syncthreads();   // X half dead -> pw/ex fragments; phase-B params (input independent, before the wait)
        if (tid == ISS) {
            mlbased_core::copy_async(sm.get<typename L::PWEX>(), P->a.pwex, bars, 5);
            // (the k = 6 pair layout: the poly constants over the S0-group cg_reduce fragments, dead now)
            if constexpr (kPolyLate) mlbased_core::copy_async(sm.get<typename L::POLY>(), P->poly, bars, 9);
        }
        if (tgl < 8) U4::tap(TH, *sm.get<CSReg>(), sm.get<typename L::Rr>(), tr, tgl, 1, trow(tr));
        __syncthreads();   // T reads done
    }
    // T(PS2) units (m-tile, group pair) and their tap sums (R columns of the PS2 groups)
    G4_DEV void taps_ps2(int tgl, int tr) {
        const auto TH = sm.get<typename L::TH>();
        bars.template wait_sleep<kSleepNs>(8, C::par(item));
        for (int u = role.warp(); u < 4 * MTc; u += NWARP) t_ps2_unit(TH, u);
        __syncthreads();
        if (tgl < 8) U4::tap(TH, *sm.get<CSReg>(), sm.get<typename L::Rr>(), tr, tgl, 0, trow(tr));
        __syncthreads();   // R complete
    }

    // ---------------------------------------------------------------------------------------------- cg_pw, cg_expand
    // P = rn16(c64(bias + R W)) (accumulators kept over the barrier, P written in place of R)
    G4_DEV void cg_pw() {
        bars.template wait_sleep<kSleepNs>(5, C::par(item));
        const K9PwEx& pwex = *sm.get<typename L::PWEX>();
        const auto rpv = sm.get<typename L::Rr>();
        const bool act = role.warp() < MTPWc * 4;
        const AccT8 acc = U4::pw(pwex.pw.get_view_rd_shared(), *sm.get<CSReg>(), rpv, role.pw_mtile(), role.pw_ntile(), NPWt, act, lane);
        __syncthreads();   // all R reads done
        if (act) U4::pw_store(rpv, acc, role.pw_mtile(), role.pw_ntile(), NPWt, lane);
        chainrt::AsyncProxy::fence_shared();   // PW can use more warps than expand; release every PW reader / writer
        __syncthreads();
    }
    // U2 = clamp(rn16(bias + sum_t P(prow(e, t - 1)) W[t]), +-64), d2s(4); quad q of m-tiles publishes its U2 rows (QX barrier q)
    G4_DEV void cg_expand() {
        const bool act = role.warp() < MTEXc * 4;
        const int mt = role.expand_mtile();
        if (act && mt >= C::QXD) bars.template wait_sleep<kSleepNs>(QXB + mt - C::QXD);   // quad chain
        if (act)
            U4::expand(sm.get<typename L::PWEX>()->ex.get_view_rd_shared(), *sm.get<CSReg>(), sm.get<typename L::Rr>(), sm.get<typename L::U>(),
                       [&](int e, int d) { return prow(e, d); }, mt, role.expand_fine(), NEXt, lane);
        // the CTA-wide setup waits for every quad (warp 27); QX counts all 128 threads of the quad (no representative arrival)
        if (act) {
            chainrt::AsyncProxy::fence_shared();   // head TMA reuses the PW / EX region after every quad releases it
            bars.arrive(QXB + mt);
        }
    }

    // ---------------------------------------------------------------------------------------------- dec_stages.2.swin (K10)
    // warp 27 (window-free: NWt <= 27), once every quad is done: window / cat-tile barriers, the head parameters, the E rows of every
    // cat tile (sample-edge replicate) into the cat region (over the pw / ex fragments)
    G4_DEV void stage_head_and_cat() {
        const auto wbar = sm.get<typename L::WBAR>();   // [0, 27) window w, [27, 54) cat tile
        const CatRows catv = sm.get<typename L::CAT>();
        for (int qq = 0; qq < MTEXc; ++qq) bars.template wait_sleep<kSleepNs>(QXB + qq);
        for (int i = lane; i < 2 * kWINM; i += 32) wbar.init(i, 32);
        __syncwarp();
        wbar.fence_init();   // every initializer publishes its own barriers before any window can use them
        bars.arrive(QX_WBI);
        if (lane == 0) {
            bars.expect_tx(6, unsigned(sizeof(K11Pre) + sizeof(K11Post) + 2 * sizeof(K11HcParams::fv)));
            const auto hs = sm.get<typename L::HS>();
            mlbased_core::copy_async_nx(mlbased_core::SmemObject<K11Pre>(&hs->pre), P->h.pre, bars, 6);
            mlbased_core::copy_async_nx(mlbased_core::SmemObject<K11Post>(&hs->post), P->h.post, bars, 6);
            mlbased_core::copy_async_nx(sm.get<typename L::HBV>(), P->h.fv, bars, 6);
            mlbased_core::copy_async_nx(sm.get<typename L::HBG>(), P->h.fg, bars, 6);
        }
        for (int ct = 0; ct < NWt; ++ct) {
            const int cj = seg_of(ct, NWs), ubase = ubase_of(cj);   // (U row of fine position 0 of the tile's segment)
            const FineRows ev = fine(E, 32, cj);
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int id = lane + 32 * jj, i = 16 * ct + (id >> 2), ch = id & 3;
                mlbased_core::copy_cp16_rows(catv, i, 8 * ch, ev.resolve({i - ubase, 8 * ch}));
            }
        }
        chainrt::CpAsync::commit();
        chainrt::CpAsync::wait_group0();
        __syncwarp();
        bars.arrive(QX_CATE);   // each lane publishes its completed async copies
    }
    // one dec2 window per warp (U2 rows -> Dec2Swin -> o).  RCH (single-item instances): o stays in registers for the head of the
    // same warp; only the sample-edge windows write U (the replicate source of the cat rows outside the sample).  Edge reflect: a
    // sample's first / last window reads its neighbour's first / last U2 row (and waits for that quad too), signalling ERD once read;
    // the neighbour waits for ERD before writing its rows.
    G4_DEV void dec2_swin() {
        if (role.warp() == NWARP - 1) stage_head_and_cat();
        const URows uv = sm.get<typename L::U>();
        const int w = role.window(), wj = w < NWt ? seg_of(w, NWs) : 0, wm = w - wj * NWs, ubase = ubase_of(wj), wn = a0 + wm;
        const bool active = w < NWt, RCH = C::RCH;
        const bool e_st = wn == 0, e_en = 16 * wn + 8 > L0;
        const bool n_st = wm >= 1 && wn == 1, n_en = wm + 1 < NWs && 16 * (wn + 1) + 8 > L0;
        if (active) {
            bars.template wait_sleep<kSleepNs>(QXB + (w >> 2));
            if (e_st) bars.template wait_sleep<kSleepNs>(QXB + ((w + 1) >> 2));
            // window 0 of an item is never a sample's end window (item starts <= 2k - n): the clamp keeps the index on a QX barrier
            if (e_en) bars.template wait_sleep<kSleepNs>(QXB + ((w > 0 ? w - 1 : 0) >> 2));
        }
        WinT32 X;
        int s[2];
        if (active) Dec2Swin::load_window(uv, ubase, wn, L0, lane, X, s);
        if constexpr (!C::RCH) {
            if (active && (e_st || e_en)) {
                __syncwarp();
                if (e_st) bars.arrive(QX_ERD + 2 * wj);
                if (e_en) bars.arrive(QX_ERD + 2 * wj + 1);
            }
        }
        if (active) {
            SegW<C::MIB> sl{bars, C::par(item)};
            Dec2Swin::run<C::CM>(*sm.get<typename L::PB>(), &*sm.get<typename L::POLY>(), X, o, lane, sl, mlc::km16(mlc::lim(epc, b0 + wj, 1, 2 * L0), 16 * wn - 8, L0, lane));
            if constexpr (!C::RCH) {
                if (n_st) bars.template wait_sleep<kSleepNs>(QX_ERD + 2 * wj);
                if (n_en) bars.template wait_sleep<kSleepNs>(QX_ERD + 2 * wj + 1);
            }
            if (!RCH || e_st || e_en) {
                Dec2Swin::store_window(uv, ubase, s, L0, o, lane);
                __syncwarp();
            }
            if constexpr (!C::RCH) {
                bars.template wait_sleep<kSleepNs>(QX_WBI);   // window mbarriers initialised (warp 27)
                sm.get<typename L::WBAR>().arrive(w);
            }
        }
        if (pdl().trig == PdlSchedule::kTrigAfterWindows) pdl_trigger();
    }

    // ---------------------------------------------------------------------------------------------- head (K11)
    // pipelined per warp: cat tile w needs window w only; output m-tile m needs cat tiles m, m + 1
    G4_DEV void head() {
        const auto wbar = sm.get<typename L::WBAR>();
        const CatRows catv = sm.get<typename L::CAT>();
        const HeadSm& hp = *sm.get<typename L::HS>();
        const int w = role.warp();
        if (w < NWt) {
            if constexpr (!C::RCH) wbar.template wait_sleep<kSleepNs>(w);
            bars.template wait_sleep<kSleepNs>(QX_CATE);   // E rows (warp 27)
            __syncwarp();
            bars.template wait_sleep<kSleepNs>(6, C::par(item));
            const int pj = seg_of(w, NWs);
            Head11::produce<C::RCH>(hp, sm.get<typename L::U>(), catv, [&] { return fine(D, 16, pj); }, o, w, ubase_of(pj), L0, lane);
            __syncwarp();
            if (C::RCH) bars.template wait_sleep<kSleepNs>(QX_WBI);   // cat-tile mbarriers initialised (warp 27; RCH has no window-barrier wait before)
            wbar.arrive(kWINM + w);
        }
        const int cw = role.head_consumer<C::CBAL, NWARP>();
        if (cw >= 0 && cw < NOt) {   // consume output m-tile cw (m-tile m of segment j): fine rows 16 (a0 + m) .. +15 -> Y rows 2x
            const int j = seg_of(cw, n), m = cw - j * n, ct = j * NWs + m;
            wbar.template wait_sleep<kSleepNs>(kWINM + ct);
            wbar.template wait_sleep<kSleepNs>(kWINM + ct + 1);
            bars.template wait_sleep<kSleepNs>(6, C::par(item));
            Head11::consume(hp, sm.get<typename L::HBV>().get_view_rd(), sm.get<typename L::HBG>().get_view_rd(), catv, [&] { return yrows(j); }, ct, m, a0,
                            lane);
        }
        if (pdl().trig >= PdlSchedule::kTrigAtEnd) pdl_trigger();   // at the end
    }
};
template <class C>
G4_DEV void forward(const Params* __restrict__ P, const __half* ps2h, const __half* __restrict__ s0, const __half* __restrict__ E,
                    const __half* __restrict__ D, __half* __restrict__ Y, const int pdlm, const int seg, const mlc::PlanCtx epc, const int item) {
    CPROBE_SCOPE(4);
    G4Layer<C>(P, ps2h, s0, E, D, Y, pdlm, item, epc).forward(seg);
}

// ------------------------------------------------------------------------------------------- work-list kernels
// one item (segment seg, n = N windows) through the non-inlined body: single-item CTA (ni) / item `item` of a multi-item CTA (mi:
// the parameter barriers 0..9 stay initialised across the CTA's items)
#define G4_ARGS const Params* __restrict__ P, const __half* ps2h, const uint8_t* ps2q, const __half* __restrict__ s0, \
                   const __half* __restrict__ E, const __half* __restrict__ D, __half* __restrict__ Y, const int B, const int pdlm
template <int CM, int ROLE, int K, int N>
__device__ __noinline__ void g4_seg_body_ni(G4_ARGS, const int seg, const mlc::PlanCtx epc) {
    forward<G4Config<CM, K, N, ROLE, false>>(P, ps2h, s0, E, D, Y, pdlm, seg, epc, 0);
}
template <int CM, int ROLE, int K, int N>
__device__ __noinline__ void g4_seg_body_mi(G4_ARGS, const int seg, const mlc::PlanCtx epc, const int item) {
    forward<G4Config<CM, K, N, ROLE, true>>(P, ps2h, s0, E, D, Y, pdlm, seg, epc, item);
}
// a pair item (k <= kG4PairMaxK, multi-wave chains): the whole entries b, b + 1 stacked in one CTA (one parameter stream for two
// entries); item `item` of a multi-item CTA.  k = 6: the pair layout, warp-specialised phase A
template <int CM, int ROLE, int K>
__device__ __noinline__ void g4_pair_body(G4_ARGS, const int b, const mlc::PlanCtx epc, const int item) {
    CPROBE_SCOPE(4);
    G4Layer<G4Config<CM, K, 2 * K, (K == 6 ? 3 : ROLE), true, 2>>(P, ps2h, s0, E, D, Y, pdlm, item, epc).forward_pair(b);
}
template <int CM, int ROLE, int K, int N>
__device__ __noinline__ void g4_seg_body_wi(G4_ARGS, const int seg, const mlc::PlanCtx epc, const int item) {
    forward<G4Config<CM, K, N, ROLE, true>>(P, ps2h, s0, E, D, Y, pdlm, seg, epc, item);
}
// one of the last round's smaller items (the planner's tail cut, item word it): every instance size but the whole one NW, behind one
// call (the whole-entry kernel keeps its code size)
template <int CM, int ROLE, int K, int NW, int... NS>
__device__ __noinline__ void g4_tail_body(G4_ARGS, const int it, const mlc::PlanCtx epc, const int item) {
    const int n = (it >> 16) & 0xff;
    ((NS != NW && n == NS ? (g4_seg_body_mi<CM, ROLE, K, NS>(P, ps2h, ps2q, s0, E, D, Y, B, pdlm, it & 0xffff, epc, item), 0) : 0), ...);
}
// items c, c + grid, ... < nseg of one CTA (every size non-inlined).  Before each item every thread is done with the previous item's
// smem and mbarriers (the body re-initialises the QX / window barriers) and its generic-proxy smem accesses are ordered before this
// item's bulk copies.  The parameter barriers 0..9 are initialised by the first item only: each is armed once and waited for within
// every item, so item j uses phase parity j & 1 (this also keeps the completion of the previous item's bulk copies visible to
// racecheck before this item's copies / staging writes reuse the same smem).  WIDE: the chunked planner's items (| n << kG4SegBits).
template <bool WIDE, int CM, int ROLE, int K, int... NS>
__device__ __forceinline__ void items_loop(G4_ARGS, const mlc::PlanCtx epc, int c) {
    // the list was written by the immediately preceding launch (the chunked planner of the wide path, or G2's planner warp): coherent loads
    // after griddepcontrol.wait (a read-only-cache load returned a stale list in multi-item CTAs and hung their mbarrier phases)
    const int nseg = int(chainrt::GlobalLd::u32_g(&epc.g4desc->nseg));
    for (int item = 0; c < nseg; c += int(gridDim.x), ++item) {
        const int it = int(chainrt::GlobalLd::u32_g(&epc.g4desc->seg[c]));
        chainrt::AsyncProxy::fence_shared();
        __syncthreads();
        if (threadIdx.x == 0) item_start(epc, c, item == 0 ? timer_now() : 0ull);   // (a CTA's later items are late by design)
        if constexpr (WIDE) {
            const int seg = it & ((1 << kG4SegBits) - 1), n = it >> kG4SegBits;
            ((n == NS ? (g4_seg_body_wi<CM, ROLE, K, NS>(P, ps2h, ps2q, s0, E, D, Y, B, pdlm, seg, epc, item), 0) : 0), ...);
        } else {
            const int seg = it & 0xffff, n = (it >> 16) & 0xff;
            if (K <= kG4PairMaxK && (it & kG4PairBit)) {
                if constexpr (K <= kG4PairMaxK) g4_pair_body<CM, ROLE, K>(P, ps2h, ps2q, s0, E, D, Y, B, pdlm, seg, epc, item);
            } else {
                ((n == NS ? (g4_seg_body_mi<CM, ROLE, K, NS>(P, ps2h, ps2q, s0, E, D, Y, B, pdlm, seg, epc, item), 0) : 0), ...);
            }
        }
        if (threadIdx.x == 0) item_end(epc.g4desc);
    }
}
template <int CM, int ROLE, int K, int... NS>
__device__ __noinline__ void g4_segr_more(G4_ARGS, const mlc::PlanCtx epc, int c) { items_loop<false, CM, ROLE, K, NS...>(P, ps2h, ps2q, s0, E, D, Y, B, pdlm, epc, c); }
template <int CM, int ROLE, int K, int... NS>
__device__ __noinline__ void g4_segw_more(G4_ARGS, const mlc::PlanCtx epc, int c) { items_loop<true, CM, ROLE, K, NS...>(P, ps2h, ps2q, s0, E, D, Y, B, pdlm, epc, c); }
template <int N0, int... NR> constexpr int first_size() { return N0; }
// the item of G4 CTA c of a self-planned launch (mlc::selfplan): entry c whole (n = 2k), -1 when inactive
G4_DEV int self_item(const mlc::PlanCtx& epc, int K, int c, int B) {
    int al;
    if (c >= B || seg_count_rt(mlc::ra_band(epc, c, 64 * K), 2 * K, K, al) == 0) return -1;
    return (c * 2 * K) | (2 * K << 16);
}
template <int... NS> constexpr int last_size() { int l = 0; ((l = NS), ...); return l; }
// The G4 kernel: one function, its work-list modes as template instances (MODE; the host picks the instance, launch_segr_k /
// launch_wide_k):
//   kG4Item       one item per CTA (the grid covers the work list: C x items per full entry <= grid): CTA c runs item c of G2's list
//                 (or entry c whole when self-planned; surplus CTAs exit), the largest size inlined
//   kG4Multi      multi-item CTAs: CTA c runs items c, c + grid, ... < nseg, every size through its non-inlined body
//   kG4Whole      multi-wave chains (G2's chunked planner: every item a whole entry, n = 2k, or at k <= kG4PairMaxK a pair of whole
//                 entries): CTA c runs items c, c + grid, ... with the bodies inlined (no call, no other sizes: the register
//                 allocation of a G4 whose grid is capped at the resident CTAs)
//   kG4WholeHalf  kG4Whole + the last round's smaller items (PlanCtx::g4half; the planner's tail cut, any instance size) through the
//                 non-inlined bodies -- only in batches that can have them (the calls' register cost stays out of the other batches')
//   kG4Wide       B > short_max_b: the multi-item loop over the wide-encoded list of G2's planner warp (| n << kG4SegBits), after
//                 griddepcontrol.wait (instantiated in ml_chest_model_wide.cu)
enum G4Mode { kG4Item = 0, kG4Multi = 1, kG4Whole = 2, kG4WholeHalf = 3, kG4Wide = 4 };
template <int CM, int ROLE, int K, int MODE, int... NS>
__global__ void __launch_bounds__(Lay::NTH, 1) g4_kernel(G4_ARGS, const mlc::PlanCtx epc) {
    if constexpr (MODE == kG4Multi) {
        g4_segr_more<CM, ROLE, K, NS...>(P, ps2h, ps2q, s0, E, D, Y, B, pdlm, epc, int(blockIdx.x));
    } else if constexpr (MODE == kG4Wide) {
        chainrt::Pdl::wait();
        g4_segw_more<CM, ROLE, K, NS...>(P, ps2h, ps2q, s0, E, D, Y, B, pdlm, epc, int(blockIdx.x));
    } else if constexpr (MODE == kG4Whole || MODE == kG4WholeHalf) {
        constexpr bool HALF = MODE == kG4WholeHalf;
        // the next item's list word: an async copy (L2, thread 0) issued at the item's start, completed by the item's own phase-A
        // cp.async wait (double-buffered by item parity): the item's sample / segment are known right after the boundary barrier, its
        // first global loads no longer wait on a list load
        if constexpr (HALF) {
            // the tail-cut instance: the CTA's loop state (item index c, item count, nseg) in smem, advanced by thread 0 after each
            // item and read after the boundary barrier (no loop register live across the bodies; measured -1.8 us at p3 B 100, while
            // the whole-entry instance keeps its register loop: +1.5 .. +5.6 us there)
            __shared__ alignas(16) int nxt[2][4];
            __shared__ int lp[3];
            if (threadIdx.x == 0) {
                lp[0] = int(blockIdx.x); lp[1] = 0; lp[2] = int(chainrt::GlobalLd::u32_g(&epc.g4desc->nseg));
                if (int(blockIdx.x) < lp[2]) nxt[0][blockIdx.x & 3] = int(chainrt::GlobalLd::u32_g(&epc.g4desc->seg[blockIdx.x]));
            }
            for (;;) {
                if (threadIdx.x == 0) chainrt::CpAsync::wait_group0();   // (the list word fetched by the previous item)
                chainrt::AsyncProxy::fence_shared();   // release the previous item's arena before any next-item TMA
                __syncthreads();
                const int c = lp[0], item = lp[1];
                if (c >= lp[2]) break;
                const int it = nxt[item & 1][c & 3];
                if (threadIdx.x == 0) {
                    item_start(epc, c, item == 0 ? timer_now() : 0ull);
                    const int cn = c + int(gridDim.x);
                    if (cn < lp[2]) {
                        chainrt::CpAsync::cg16(unsigned(__cvta_generic_to_shared(nxt[(item + 1) & 1])), &epc.g4desc->seg[cn & ~3]);
                        chainrt::CpAsync::commit();
                    }
                }
                // (the whole entry / half entry, or one of the last round's smaller items, any instance size: the planner's tail cut)
                constexpr int NW = 2 * K + 1 <= kWINM ? 2 * K : K;
                if (((it >> 16) & 0xff) != NW) g4_tail_body<CM, ROLE, K, NW, NS...>(P, ps2h, ps2q, s0, E, D, Y, B, pdlm, it, epc, item);
                else forward<G4Config<CM, K, NW, ROLE, true>>(P, ps2h, s0, E, D, Y, pdlm, it & 0xffff, epc, item);
                if (threadIdx.x == 0) {
                    item_end(epc.g4desc);
                    lp[0] += int(gridDim.x); lp[1] += 1;
                }
            }
        } else {
            __shared__ alignas(16) int nxt[2][4];
            const int nseg = int(chainrt::GlobalLd::u32_g(&epc.g4desc->nseg));
            constexpr bool NXA = K > kG4PairMaxK;   // (k 6 pairs / whole entries: the direct list load measured as fast)
            int it = NXA && int(blockIdx.x) < nseg ? int(chainrt::GlobalLd::u32_g(&epc.g4desc->seg[blockIdx.x])) : 0;
            for (int c = int(blockIdx.x), item = 0; c < nseg; c += int(gridDim.x), ++item) {
                if constexpr (!NXA) it = int(chainrt::GlobalLd::u32_g(&epc.g4desc->seg[c]));
                if (NXA && item > 0 && threadIdx.x == 0) chainrt::CpAsync::wait_group0();   // (the list word: later items wait for no copy in phase A)
                chainrt::AsyncProxy::fence_shared();
                __syncthreads();
                if (NXA && item > 0) it = nxt[item & 1][c & 3];
                if (threadIdx.x == 0) {
                    item_start(epc, c, item == 0 ? timer_now() : 0ull);
                    const int cn = c + int(gridDim.x);
                    if (NXA && cn < nseg) {
                        chainrt::CpAsync::cg16(unsigned(__cvta_generic_to_shared(nxt[(item + 1) & 1])), &epc.g4desc->seg[cn & ~3]);
                        chainrt::CpAsync::commit();
                    }
                }
                if constexpr (K <= kG4PairMaxK) {
                    if (it & kG4PairBit)
                        G4Layer<G4Config<CM, K, 2 * K, (K == 6 ? 3 : ROLE), true, 2>>(P, ps2h, s0, E, D, Y, pdlm, item, epc).forward_pair(it & 0xffff);
                    else
                        forward<G4Config<CM, K, 2 * K, ROLE, true>>(P, ps2h, s0, E, D, Y, pdlm, it & 0xffff, epc, item);
                } else {   // (k > kG4PairMaxK: the whole entry, or half entry where an entry exceeds one CTA's windows, 2k + 1 > kWINM)
                    forward<G4Config<CM, K, (2 * K + 1 <= kWINM ? 2 * K : K), ROLE, true>>(P, ps2h, s0, E, D, Y, pdlm, it & 0xffff, epc, item);
                }
                if (threadIdx.x == 0) item_end(epc.g4desc);
            }
        }
    } else {
        constexpr int N0 = first_size<NS...>();
        const bool self = mlc::selfplan(epc, B);
        const int it = self ? self_item(epc, K, int(blockIdx.x), B) : __ldg(&epc.g4desc->seg[blockIdx.x]);   // (the launch's own work-list buffer)
        if (it < 0) return;
        if (threadIdx.x == 0 && !self) item_start(epc, int(blockIdx.x), timer_now());
        const int seg = it & 0xffff, n = it >> 16;
        if (n == N0) {   // the largest size (full plans): body inlined
            forward<G4Config<CM, K, N0, ROLE, false>>(P, ps2h, s0, E, D, Y, pdlm, seg, epc, 0);
        } else {
            ((NS != N0 && n == NS ? (g4_seg_body_ni<CM, ROLE, K, NS>(P, ps2h, ps2q, s0, E, D, Y, B, pdlm, seg, epc), 0) : 0), ...);
        }
        if (threadIdx.x == 0 && !self) item_end(epc.g4desc);
    }
}
#undef G4_ARGS
// G4 work list of plan grid k, made by the planner warp of G2's CTA 0 (every launch), into the launch's own buffer epc.g4desc
G4_DEV void plan_list(const mlc::PlanCtx& epc, int k, int B) {
    switch (k) {
#define G4_PCASE(kk, role, ...) case kk: \
            if (!epc.g4desc) return; \
            if ((B > kG4FastB || (epc.g4wave > 0 && 2 * kk + 1 > 27)) && B <= short_max_b(kk)) plan_warp_ch<kk, __VA_ARGS__>(epc, epc.g4desc, B, epc.g4grid); \
            else plan_warp<kk, __VA_ARGS__>(epc, epc.g4desc, B, epc.g4grid); \
            return;
        G4_LIST(G4_PCASE)
#undef G4_PCASE
    }
}
// the wide list (B > short_max_b(k)) of the multi-wave plan grids, by the same planner warp of G2 (plan_warp_mc)
G4_DEV void plan_wide_list(const mlc::PlanCtx& epc, int k, int B) {
    switch (k) {
#define G4_WPCASE(kk, role, ...) case kk: \
            if (epc.g4desc) plan_warp_mc<kk, __VA_ARGS__>(epc, epc.g4desc, B, epc.g4grid); \
            return;
        G4_LIST(G4_WPCASE)
#undef G4_WPCASE
    }
}
#endif  // __CUDACC__
}  // namespace g4
}  // namespace mlchest

#include "chain_params.h"   // parameter packing (host)

namespace mlchest {
#if defined(__CUDACC__) && MLC_LAUNCHES(MLC_FAM_G4)
namespace g4 {
// PDL schedule per plan grid k: pdlm = W | T << 2.  W = pre-wait work: 0 none (griddepcontrol.wait at entry), 1 param copies only,
// 2 + S0 loads (no compute), 3 full (S0 skip_norm, T(S0), S0 taps, PWEX / phase-B params; split in the ROLE 3 instance).
// T = own launch_dependents: 0 right after the wait, 1 after the windows, 2 at the end.
inline int pdl_mode(int k) {
    // in-chain sweep (fused-G12 chain, B = 40): a later own trigger keeps the next chain's first kernel off the SMs / L2 while G4 still
    // runs (H = 64 -0.6, 320 -0.2..-0.7, 576 -0.3, 832 -0.15..-0.4, 1344 -0.2, 1664 -0.1..-0.2 us b2b); less pre-wait work is always
    // worse (W 0 / 1 / 2: up to +1.5 / +1.2 / +1.9 us) -> W = 3 everywhere
    const int T = k <= 3 ? 2 : (k == 4 ? 0 : (k == 5 ? 0 : (k <= 6 ? 2 : (k <= 14 ? 1 : (k <= 19 ? 0 : (k <= 23 ? 2 : 1))))));
    return 3 | (T << 2);
}
// B > short_max_b: the wide multi-item instance over the list of G2's planner warp (PDL), on the G4 grid
template <int CM, int ROLE, int K, int... NS>
inline cudaError_t launch_wide_k(const Params* dev, const G4Bufs& bf, int B, int grid, cudaStream_t stream, bool pdl) {
    auto kern = g4_kernel<CM, ROLE, K, kG4Wide, NS...>;
    constexpr size_t smem = K > kG4PairMaxK ? Lay::SMEM_CSR : Lay::SMEM;
    return skf8::launch_ex(kern, dim3(grid), dim3(Lay::NTH), smem, stream, pdl, bf.lx.hc, dev, bf.ps2h, bf.ps2q, bf.s0, bf.E, bf.D, bf.Y, B,
                           pdl_mode(K), bf.lx.pc);
}
// the wide launch of plan grid k (hybrid-sqrt clamp mode, CM = 2).  G4_WIDE_EXTERN: forwarded to mlc_g4_launch_wide, defined by
// the translation unit that includes this header with G4_WIDE_IMPL (ml_chest_model_wide.cu), so the wide kernels live in their own
// CUDA module and the module of the B <= kG4FastB kernels keeps its code and layout; otherwise instantiated here.
#if defined(G4_WIDE_EXTERN) && !defined(G4_WIDE_IMPL)
}  // namespace g4
}  // namespace mlchest
cudaError_t mlc_g4_launch_wide(int k, const void* dev, const void* bf, int B, int grid, cudaStream_t stream, bool pdl);
namespace mlchest {
namespace g4 {
inline cudaError_t launch_wide(int k, const Params* dev, const G4Bufs& bf, int B, int grid, cudaStream_t stream, bool pdl) {
    return ::mlc_g4_launch_wide(k, dev, &bf, B, grid, stream, pdl);
}
#else
inline cudaError_t launch_wide(int k, const Params* dev, const G4Bufs& bf, int B, int grid, cudaStream_t stream, bool pdl) {
    switch (k) {
#define G4_WCASE(kk, role, ...) case kk: return launch_wide_k<2, role, kk, __VA_ARGS__>(dev, bf, B, grid, stream, pdl);
        G4_LIST(G4_WCASE)
#undef G4_WCASE
    }
    return cudaErrorInvalidValue;
}
#endif
template <int CM, int ROLE, int K, int... NS>
inline cudaError_t launch_segr_k(const Params* dev, const G4Bufs& bf, int B, cudaStream_t stream, bool pdl) {
    // grid = the G4 grid of the chain instance; the planner's item budget (same PlanCtx) is larger only when C full-band entries do not
    // fit it, and then each CTA loops over items (MI instance)
    const int budget = bf.lx.pc.g4grid, grid = std::min(budget, g4_grid_max(bf.lx.hc));
    const bool mi = budget > grid && !mlc::selfplan(bf.lx.pc, B);   // (self-planned: one item per CTA, no list)
    if (B > short_max_b(K)) {   // (up to it G2's planner warp made the list: the segr instances, multi-item above the G4 grid)
        static_assert(CM == 2, "the wide G4 launch is instantiated for the hybrid-sqrt clamp mode");
        return launch_wide(K, dev, bf, B, grid, stream, pdl);
    }
    // (MI: multi-item CTAs, the multi-wave chains)
    auto kern = mi ? g4_kernel<CM, ROLE, K, kG4Multi, NS...> : g4_kernel<CM, ROLE, K, kG4Item, NS...>;
    // (whole-entry / pair items only: G2's chunked planner at a k whose list holds the whole entry; k 3 keeps the per-size bodies,
    // as the former k 4 grid did: the inlined pair / whole bodies measured +1.3 us there at B 100, neutral above)
    // (an entry above one CTA's windows, 2k + 1 > kWINM: half-entry items from G2's chunked planner at any multi-wave batch)
    if constexpr ((K > kG4PairMaxK && last_size<NS...>() == 2 * K) || (K <= kG4PairMaxK && K > 3 && first_size<NS...>() == 2 * K) ||
                  (2 * K + 1 > kWINM && first_size<NS...>() == K))
        if (mi && (B > kG4FastB || (2 * K + 1 > kWINM && bf.lx.pc.g4wave > 0))) {
            if constexpr (K > kG4PairMaxK) kern = bf.lx.pc.g4half ? g4_kernel<CM, ROLE, K, kG4WholeHalf, NS...> : g4_kernel<CM, ROLE, K, kG4Whole, NS...>;
            else kern = g4_kernel<CM, ROLE, K, kG4Whole, NS...>;   // (last-round halves: k > kG4PairMaxK only, PlanCtx::g4half)
        }
    // (pair items at k <= kG4PairMaxK: the larger pair layout)
    constexpr size_t smem = K <= kG4PairMaxK ? kG4Smem : Lay::SMEM_CSR;
    return skf8::launch_ex(kern, dim3(grid), dim3(Lay::NTH), smem, stream, pdl, bf.lx.hc, dev, bf.ps2h, bf.ps2q, bf.s0, bf.E, bf.D, bf.Y, B,
                           pdl_mode(K), bf.lx.pc);
}
template <int CM>
inline cudaError_t launch_v3(const Params* dev, const G4Bufs& bf, int B, int k, cudaStream_t stream, bool pdl) {
    // the planner's item budget (PlanCtx::g4grid of this launch) must fit the allocated work list (PlanCtx::g4items; 0 = kG4ItemsMin)
    const int items = bf.lx.pc.g4items > 0 ? bf.lx.pc.g4items : kG4ItemsMin;
    if (B > max_cap(k)) return cudaErrorInvalidValue;
    if (!bf.lx.pc.g4desc || bf.lx.pc.g4grid < 1 || bf.lx.pc.g4grid > items) return cudaErrorInvalidValue;
    switch (k) {
#define G4_LCASE(kk, role, ...) case kk: return launch_segr_k<CM, role, kk, __VA_ARGS__>(dev, bf, B, stream, pdl);
        G4_LIST(G4_LCASE)
#undef G4_LCASE
    }
    return cudaErrorInvalidValue;
}
}  // namespace g4
// Plan grids only (k = 3 / 6 / 12 / 26), hybrid-sqrt clamp mode (modes & M_SQRT): the work-list kernel on the plan context's fixed
// grid (bf.lx.pc).  Graph-capturable.
#if !defined(G4_WIDE_IMPL)   // (the wide translation unit instantiates the wide kernels only)
inline cudaError_t g4_launch(const G4Host* dev, const G4Bufs& bf, int B, int H, cudaStream_t stream, bool pdl, unsigned modes) {
    if (!varh_valid(H) || B < 1 || !(modes & g4::M_SQRT) || !g4::has_list_k(H / 64)) return cudaErrorInvalidValue;
    return g4::launch_v3<2>(dev, bf, B, H / 64, stream, pdl);
}
#endif
#endif  // __CUDACC__
}  // namespace mlchest

// (called by G2's planner warp: defined in the G2 unit)
#if defined(__CUDACC__) && !defined(G4_WIDE_IMPL) && MLC_LAUNCHES(MLC_FAM_G2)
__device__ __noinline__ void mlc::g4_plan(mlc::PlanCtx pc, int k, int B) { mlchest::g4::plan_list(pc, k, B); }
__device__ __noinline__ void mlc::g4_plan_wide(mlc::PlanCtx pc, int k, int B) { mlchest::g4::plan_wide_list(pc, k, B); }
#endif

#endif  // CUPHY_ML_CHEST_MODEL_CHAIN_KERNELS_G4_CUH
