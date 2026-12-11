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

#ifndef CUPHY_ML_CHEST_MODEL_CHAIN_KERNELS_G12_CUH
#define CUPHY_ML_CHEST_MODEL_CHAIN_KERNELS_G12_CUH
// G12 family: the mx2c chain's encoder front (runtime B and H, H % 64 == 0, 64 <= H <= 1664; L0 = H/2, L1 = H/8, tokens-major).
//   g12_kernel  G12 = G1 (K0 embed + K1 enc0, FP16: X0 [B][H][8] -> E [B][L0][32], D [B][L0][16], S0 [B][L0][32]) followed by K2
//                  (enc1, FP8 Q-ops: S0 -> S1 [B][L1][64]) in one launch (CTA = one K2 work unit): the family's only kernel
// Blocks (blocks/g12.cuh): G12 embed (stages 1-3, window range, staging rows), the enc0 window (attention / FFN halves), the K2
// engine + unit schedules; packing in chain_params.h.
// PDL: X0 / params before griddepcontrol.wait (graph inputs); every warp waits right before its first global write; K2 reads S0 only
// after the wait.  Graph-capturable.
#include "chain_common.cuh"
#include "blocks/g12.cuh"
#include "varh_geom.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>

namespace mlchest {
using swin16::WinT32;

// ================================================================================================ public API structs (geometry policies: chain_params.h)
struct G1Host {
    G1Dev dev;               // (smooth (sqrt) guards: params carry enc_stages.0.swin.block.sm_{attn,ffn}_{lo,hi,tlo,thi})
};
using K2Params = k2phase::Params;
struct G12Host {
    G1Host g1;
    K2Params k2;
};
struct G12Params {   // device pointers
    const G1Dev* g1 = nullptr;
    const K2Params* k2 = nullptr;
};
struct G12Bufs {
    const __half* X0;   // [B][H][8]
    __half* E;          // [B][H/2][32]
    __half* D;          // [B][H/2][16]
    __half* S0;         // [B][H/2][32] fp16
    __half* S1;         // [B][H/8][64] fp16
    mlc::LaunchCtx lx{};   // plan context + host cache of the launch
};
// geometry override: ppu = 1 (whole samples, spu per unit) | 2 (two pieces per sample, cluster of 2)
struct G12Opt { int ppu = 0, spu = 0; };

#ifdef __CUDACC__
// ================================================================================================ G12 kernel
// CTA = one K2 work unit (k2phase::Geo / unit_of: half a sample, or whole samples at small H), 896 threads (28 warps).
//   1. G1 phase (K0 embed + K1 enc0 on the windows of the unit's own S0 tokens): window warps store E / S0 to global and write the S0 codes
//      of their 4 PM rows straight into the K2 staging rows: code = cvt.rn.satfinite.e4m3x2.f16x2(hmul2(S0, fp16(1/sA_pool))).
//   2. CTA barrier; BD / PW / OUT weight copies into the dead G1 region (vectors + PM weights were prefetched into the high region);
//      the rows the other piece of the sample needs (BlockDense halo, 12 PM rows) go to that CTA's staging via DSMEM (2-CTA cluster).
//   3. K2 phase: the 28-warp unit (packed units, runtime pieces, k <= 5 / k >= 17; every instance without setmaxnreg) or the 16-warp
//      unit after setmaxnreg (warpgroups 0-3 grow to 104 registers, 4-6 shrink to 24 and exit; compiled at 72 for the G1 phase).
// KIND: K2 kind (0 pieces, 1 packed samples, 2 FULL = H 1664 halves, G1 compile-time path W = 26); KK > 0: compile-time k of the
// 2-pieces geometry (KIND 0) or of the whole-sample units (KIND 1, multi-wave chains at k 3 / 6 / 12; samples per unit at run time).  G1 guards: the smooth family (meta.x 2; other families are rejected by the host pack).
template <int KIND, int KK>
struct G12Layer {
    using L = g12::Lay;
    using BK = k2phase::K2Block<KIND, L>;
    using Geo = k2phase::Geo;
    using Unit = k2phase::Unit;
    using StRows = embed::StRows;
    using Rows = chainrt::ChainRows;
    static constexpr bool FULL = KIND == 2;
    static constexpr int WF = FULL ? 26 : 0, K = FULL ? 26 : KK, NWS = 2 * K, NTH = g12::kThreads;
    // PDL trigger point per instance (a runtime form cost ~0.45 us in-chain; interleaved chain A/B, results_mx/sweep12_trigab_ct*.txt):
    // 2 for the FULL kind (1664: -1.42 us), 1 for k <= 5 and packed units (320: -0.58), 0 for k = 6..25; generic: G12Geo::trig
    static constexpr int TRIGC = KIND == 2 ? 2 : (KIND == 1 || (KK > 0 && KK <= 5)) ? 1 : KK > 0 ? 0 : -1;
    // K2 unit schedule (standalone b2b A/B, NOTES_mx_g12 r8): 28 warps for packed units, runtime pieces and k <= 5 / k >= 17; the
    // 16-warp schedule (setmaxnreg 104, BD weights in registers) for the FULL kind and k = 6..16
    static constexpr bool E28 = !MLC_HAS_SETMAXNREG || KIND == 1 || (KIND == 0 && (KK == 0 || KK <= 5 || KK >= 17));

    const G1Dev* gp;
    const g12::Params* kp;
    const __half* X;
    __half *E, *D, *S0, *S1;
    const g12::G12Geo& geo;
    const mlc::PlanCtx& pc;
    const mlbased_core::SmemArena sm = mlbased_core::SmemArena::dynamic();
    const g1phase::G1Bars sl = sm.get<L::G1B>();       // G1 parameter segments
    const k2phase::Bars kbars = sm.get<L::K2B>();    // K2 unit + G1 -> K2 hand-off
    const StRows P = sm.get<L::P>(), Dv = sm.get<L::DS>(), Hs = sm.get<L::Hs>();
    const k2phase::SRows sS = sm.get<L::S>();
    const int tid, lane, warp;
    const Geo G;
    const Unit U;
    const int trig;
    const chainrt::UniformWork<K> work;
    // (run-time extent: nws / L0 / H from the launch geometry, kernel-parameter operands instead of registers at the 72-register cap)
    const int nws, L0, H, L1;
    int g0 = 0, Wc = 0;

    __device__ __forceinline__ G12Layer(const G1Dev* gp_, const g12::Params* kp_, const __half* X_, __half* E_, __half* D_, __half* S0_,
                                        __half* S1_, const g12::G12Geo& geo_, const mlc::PlanCtx& pc_)
        : gp(gp_), kp(kp_), X(X_), E(E_), D(D_), S0(S0_), S1(S1_), geo(geo_), pc(pc_), tid(threadIdx.x), lane(threadIdx.x & 31),
          warp(threadIdx.x >> 5),
          G(KK > 0 ? (KIND == 1 ? Geo{geo_.kg.B, 8 * KK, geo_.kg.spu, 1, 8 * KK, geo_.kg.nunits, geo_.kg.grid}
                                : Geo{geo_.kg.B, 8 * KK, 1, 2, (4 * KK + 7) / 8 * 8, geo_.kg.nunits, geo_.kg.grid})
                   : KIND == 2 ? Geo{geo_.kg.B, 208, 1, 2, k2phase::Cfg::CRMAX, geo_.kg.nunits, geo_.kg.grid} : geo_.kg),
          U(k2phase::unit_of(G, blockIdx.x)), trig(TRIGC >= 0 ? TRIGC : geo_.trig), work(chainrt::SampleExtent<K>(geo_.k), geo_.kg.B),
          nws(K > 0 ? work.ext.rows(Rows::kS0 / Rows::kWin) : geo_.nws), L0(K > 0 ? work.ext.rows(Rows::kS0) : geo_.L0),
          H(K > 0 ? work.ext.H() : geo_.H), L1(K > 0 ? work.ext.rows(Rows::kS1) : G.L1) {
        // the unit's own S0 windows [g0, g0 + Wc) of the flattened sample * nws + window axis
        if (FULL) { g0 = blockIdx.x * WF; Wc = WF; }
        else if (!(KIND == 1) && G.ppu >= 2) { g0 = U.s0 * nws + (U.g0 - U.sst) / 4; Wc = U.n / 4; }
        else { g0 = U.s0 * nws; Wc = U.ns * nws; }
    }
    // global tensors, made at their use (kernel-parameter operands, no registers held across the phases)
    __device__ __forceinline__ embed::X0Rows xv() const { return embed::X0Rows(mlbased_core::ViewPtr{const_cast<__half*>(X)}, {geo.kg.B * geo.H, 8}); }
    __device__ __forceinline__ embed::ORows ov(__half* p, int c) const { return embed::ORows(mlbased_core::ViewPtr{p}, {geo.kg.B * geo.L0, c}); }

    __device__ __forceinline__ void forward() {
        const chainrt::TileDiv<NWS> divn(geo.mag);
        const embed::WindowRange<chainrt::TileDiv<NWS>> rg(divn, nws, g0, Wc, FULL);
        if (!bind_work(rg)) return;
        const __half2 isc = __float2half2_rn(blk::vec_ldg(kp->v.inv_ps, 0));   // K2 pool-input scale (S0 epilogue; loaded with X0)
        const embed::X0Row xr = load_x0(rg);
        init_pipeline(rg);
        embed_stages(rg, xr);
        const bool pwe = L::pw_early(rg.Tc);   // small units: PW / OUT tiles prefetched into the unused P tail as well
        prefetch_k2_params(pwe);
        enc0_windows(rg, isc);
        if (!pwe) {
            chainrt::AsyncProxy::fence_shared();   // each P reader releases the region before PW / OUT TMA reuse
        }
        __syncthreads();   // G1 smem dead; own staging rows written (the peer's halo rows: B_HALO, waited by the K2 warps)
        k2_weights(pwe);
        k2();
    }
    // false: inactive entry, no work (packed: all later samples inactive too); traps on params packed for another guard family
    // (checked on the last thread: warp 27 loads no X0 rows)
    template <class RG>
    __device__ __forceinline__ bool bind_work(const RG& rg) const {
        if (!mlc::active(pc, rg.b0, H)) return false;
        if (tid == NTH - 1 && __ldg(&gp->e3.meta.x) != 2u) __trap();
        return true;
    }
    // phase A input: the thread's X0 row (graph input: may be read before griddepcontrol.wait)
    template <class RG>
    __device__ __forceinline__ embed::X0Row load_x0(const RG& rg) const {
        embed::X0Row xr = embed::x0_row(rg, tid, L0);
        if (xr.ainb) embed::x0_load(xr, xv(), work, H);
        return xr;
    }
    // K2 vectors + PM tiles into the high region (needed only after the G1 phase; a spare warp), small units: PW / OUT tiles too
    __device__ __forceinline__ void prefetch_k2_params(bool pwe) const {
        if (tid == NTH - 32) {
            if (pwe) issue_pw_out();
            mlbased_core::copy_async_cta(sm.get<L::VEC>(), kp->v, kbars, BK::B_VEC);
            mlbased_core::copy_async_cta(sm.get<L::PMW>(), kp->pm, kbars, BK::B_PM);
        }
    }
    // after the G1 phase: the trigger of the trig = 1 instances, PW / OUT tiles into the dead P region (a warp without K2 work)
    __device__ __forceinline__ void k2_weights(bool pwe) const {
        if (trig == 1) { CPROBE_TRIG(0); chainrt::Pdl::trigger(); }
        if (!pwe && tid == NTH - 32) {
            issue_pw_out();
        }
    }
    __device__ __forceinline__ void issue_pw_out() const {
        mlbased_core::copy_async_cta(sm.get<L::PWW>(), kp->pw, kbars, BK::B_PW);
        mlbased_core::copy_async_cta(sm.get<L::OUTW>(), kp->out, kbars, BK::B_OUT);
    }
    // ---------------------------------------------------------------- G1 phases A (X0 -> P / H) and B (stage 2 -> D)
    // mbarriers (G1 parameter segments, K2 unit / halo / X1 hand-off / stage-3), the embed and (small units) K1 weights, the
    // expected halo bytes; phase 0 of the cluster barrier
    template <class RG>
    __device__ __forceinline__ void init_pipeline(const RG& rg) const {
        using namespace embed;
        if (tid == 0) {
            for (int k = 0; k < 6; ++k) sl.init(k, 1);
            BK::init_unit_bars(kbars, (E28 ? g12::kWarps : g12::kK2Warps) * 32);
            kbars.init(BK::B_HALO, 1);
            for (int i = 0; i < 2; ++i) kbars.init(BK::B_X1 + i, 32);
            kbars.init(BK::B_S3, NTH);
            chainrt::MBarrier::fence_init();
            issue_emb<true>(sl, sm.get<L::E2>(), sm.get<L::E3>(), *gp);
            if (rg.Wc <= g1phase::G1Layout::kK1EarlyW) issue_k1<true>(sl, sm.get<L::K1>(), gp->k1);
            // halo rows the peer piece pushes (st.async complete_tx): left 12 rows unless the unit starts the sample, right 12 rows +
            // the junk rows >= nw of the last PM tile unless it ends the sample (closed form of "the source row of b is not own")
            unsigned nh = 0;
            if (geo.cl > 1) nh = (U.g0 > U.sst ? 12u : 0u) + (U.g0 + U.n < U.sen ? unsigned(12 + k2phase::cdiv(U.nw, 16) * 16 - U.nw) : 0u);
            kbars.expect_tx(BK::B_HALO, nh * 128u);
        }
        if (geo.cl > 1) chainrt::Cluster::arrive_relaxed_aligned();   // phase 0: mbarriers initialised (fence above)
    }
    // embed stage 1 (X0 -> P / H rows), then stage 2 (d rows)
    template <class RG>
    __device__ __forceinline__ void embed_stages(const RG& rg, const embed::X0Row& xr) const {
        using namespace embed;
        stage1(gp->e3.pre, xr, rg.Tc, P, Hs);
        stage1_tail(rg.Tc, P, Hs, tid, NTH);
        __syncthreads();
        if (tid == 0 && rg.Wc > g1phase::G1Layout::kK1EarlyW) issue_k1<true>(sl, sm.get<L::K1>(), gp->k1);
        sl.wait(4);
        if (warp < rg.Tc) stage2(*sm.get<L::E2>(), P, Hs, Dv, warp, lane);
        __syncthreads();
    }
    // ---------------------------------------------------------------- G1 phase C: S0 rows + their K2 staging codes (+ halo pushes)
    // S0 rows of window wv (global) and their PM codes e4m3(S0 / sA_pool) into the own staging rows fed by them (primary + replicate
    // rows at the sample edges / rows >= nw) and, in a 2-CTA cluster, into the peer piece's BlockDense halo rows (DSMEM st.async)
    template <class RG>
    __device__ __forceinline__ void s0_epilogue(const RG& rg, const WinT32& O, int wv, StRows se, __half2 isc) const {
        const int gw = g0 + wv, b = FULL ? rg.b0 : rg.divn(gw), wl = gw - b * nws;
        const embed::LaneTokenRow t(O, se, lane);
        const embed::ORows out = ov(S0, 32).window(chainrt::rows_of(work, b, Rows::kS0, L0) + 16 * wl, 16);
        out.store_vec<uint4>({t.r, 8 * t.hf}, t.lo);
        out.store_vec<uint4>({t.r, 16 + 8 * t.hf}, t.hi);
        const uint2 c0 = make_uint2(BK::q4(t.lo.x, t.lo.y, isc), BK::q4(t.lo.z, t.lo.w, isc)), c1 = make_uint2(BK::q4(t.hi.x, t.hi.y, isc), BK::q4(t.hi.z, t.hi.w, isc));
        const int rf = int(chainrt::rows_of(work, b, Rows::kS1, L1)) + 4 * wl + t.pm_row();   // flattened PM row of this lane's token
        int lo, hi;
        k2phase::brange(G, U, rf, lo, hi);
        for (int bw = lo; bw <= hi; ++bw) {
            sS.store_elems(bw, t.pm_col(), c0);
            sS.store_elems(bw, t.pm_col() + 16, c1);
        }
        if (geo.cl > 1) {   // complete_tx on the peer's B_HALO
            k2phase::brange(G, k2phase::unit_of(G, blockIdx.x ^ 1), rf, lo, hi);
            const unsigned peer = chainrt::Cluster::rank() ^ 1u;
            for (int bw = lo; bw <= hi; ++bw) {
                mlbased_core::store_async_to_peer(sS, bw, t.pm_col(), c0, peer, kbars, BK::B_HALO);
                mlbased_core::store_async_to_peer(sS, bw, t.pm_col() + 16, c1, peer, kbars, BK::B_HALO);
            }
        }
    }
    // the warps of the enc0 phase for Wc windows: window warps [0, Wc) run window window_of(warp) (the sample-edge windows 0, Wc - 1
    // go to the warps that finish first: the highest ids under the warp scheduler); spare warps [Wc, 28) store the D rows.  Split
    // (Wc % 4 == 2: SMSPs 0, 1 would carry 7 windows, 2, 3 six): windows Wc - 2, Wc - 1 stop after guard #attn and hand X1 to the
    // spare warps Wc, Wc + 1 (ffn half h = 0, 1), which run net.0 / GELU / net.2 / guard #ffn + S0.
    struct Enc0Roles {
        int warp, Wc;
        __device__ __forceinline__ bool spare() const { return warp >= Wc; }
        __device__ __forceinline__ bool split() const { return (Wc & 3) == 2 && Wc + 2 <= g12::kWarps; }
        __device__ __forceinline__ int half() const {   // the split window half this warp runs (-1: none)
            return split() ? (warp >= Wc && warp < Wc + 2 ? warp - Wc : (warp >= Wc - 2 && warp < Wc ? warp - (Wc - 2) : -1)) : -1;
        }
        __device__ __forceinline__ int window_of(int wp) const { return wp == Wc - 1 ? 0 : wp == Wc - 2 ? Wc - 1 : wp + 1; }
    };
    template <class RG>
    __device__ __forceinline__ void enc0_windows(const RG& rg, __half2 isc) {
        const Enc0Roles role{warp, rg.Wc};
        if (role.spare()) spare_warp(rg, role, isc);
        else window_warp(rg, role, isc);
    }
    // spare warp: D rows; the last one issues the BD tiles once every warp is past stage 3 / its D stores; split: the FFN half
    template <class RG>
    __device__ __forceinline__ void spare_warp(const RG& rg, const Enc0Roles& role, __half2 isc) {
        { CPROBE_WCALL(0); chainrt::Pdl::wait(); CPROBE_WRET(0); }
        if (trig == 0) { CPROBE_TRIG(0); chainrt::Pdl::trigger(); }
        store_d(rg, ov(D, 16), work, L0, Dv, warp - rg.Wc, (NTH >> 5) - rg.Wc, lane);
        chainrt::AsyncProxy::fence_shared();   // BD TMA may reuse embed / D only after every reader has fenced
        kbars.arrive(BK::B_S3);
        if (warp == g12::kWarps - 1) {   // embed params + D dead -> BD tiles
            kbars.wait(BK::B_S3, 0);
            if (lane == 0) {
                mlbased_core::copy_async_cta(sm.get<L::BDW>(), kp->bd, kbars, BK::B_BD);
            }
        }
        if (geo.cl > 1) chainrt::Cluster::wait_aligned();   // phase 0: the peer's mbarriers exist (pushes)
        const int h = role.half();
        if (h >= 0) {   // FFN half of window Wc - 2 + h
            const int wo = rg.Wc - 2 + h;
            const g1phase::K1Segs& k1 = *sm.get<L::K1>();
            kbars.wait(BK::B_X1 + h, 0);
            const WinT32 X1 = g12::load_x1(sS, h, lane);
            WinT32 O;
            sl.wait(1); sl.wait(2); sl.wait(3);
            enc0::Window(k1.a0, k1.a1, k1.f0, k1.f1, lane).ffn(X1, O);
            s0_epilogue(rg, O, role.window_of(wo), P.from_row(16 * wo), isc);   // the owner warp's store scratch (its last use was the E store)
        }
    }
    // window warp: stage 3 -> E, enc0 window (or its attention half: X1 -> the spare warp) -> S0
    template <class RG>
    __device__ __forceinline__ void window_warp(const RG& rg, const Enc0Roles& role, __half2 isc) {
        using namespace embed;
        const g1phase::K1Segs& k1 = *sm.get<L::K1>();
        const int wv = role.window_of(warp), gw = g0 + wv, b = FULL ? rg.b0 : rg.divn(gw), s = b - rg.b0, wl = gw - b * nws;
        sl.wait(5);
        WinT32 y3;
        stage3_mma(*sm.get<L::E2>(), *sm.get<L::E3>(), rg.dtap(Dv, rg.seg(s)), 16 * (wv + s), lane, y3);   // (sample-edge replicate)
        chainrt::AsyncProxy::fence_shared();
        kbars.arrive(BK::B_S3);   // stage 3 done: this warp no longer reads embed / D
        const size_t row0 = chainrt::rows_of(work, b, Rows::kS0, L0) + 16 * wl;   // the window's first E row
        const uint2 km = mlc::km16(mlc::lim(pc, b, 1, 2 * L0), 16 * wl, L0, lane);
        WinT32 Xw;
        stage3_act(y3, Xw);
        const StRows se = P.from_row(16 * warp);
        auto estore = [&]() {
            { CPROBE_WCALL(0); chainrt::Pdl::wait(); CPROBE_WRET(0); }
            if (trig == 0) { CPROBE_TRIG(0); chainrt::Pdl::trigger(); }
            store_rows(ov(E, 32), row0, Xw, se, lane);
        };
#pragma unroll
        for (int k = 0; k < 4; ++k) sl.wait(k);
        const int h = role.half();
        if (h >= 0) {   // attention half only; X1 -> staging pad bytes -> spare warp Wc + h
            WinT32 X1;
            enc0::Window(k1.a0, k1.a1, k1.f0, k1.f1, lane).attn(Xw, X1, estore, km);
            if (geo.cl > 1) chainrt::Cluster::wait_aligned();
            g12::store_x1(sS, h, X1, lane);
            kbars.arrive(BK::B_X1 + h);
        } else {
            WinT32 O;
            enc0::Window(k1.a0, k1.a1, k1.f0, k1.f1, lane).full(Xw, O, estore, km);
            // phase 0 of the cluster barrier before the halo pushes; late: its lowering (UCGABAR_WAIT + CCTL.IVALL) cost ~1k cycles on
            // the phase-C critical path when every warp waited right after phase B
            if (geo.cl > 1) chainrt::Cluster::wait_aligned();
            s0_epilogue(rg, O, wv, se, isc);
        }
    }
    // ---------------------------------------------------------------- K2 phase
    __device__ __forceinline__ void k2() {
        const k2phase::OutRows s1v(mlbased_core::ViewPtr{S1}, {G.B * G.L1, k2phase::Cfg::C});
        if constexpr (E28) {   // all 28 warps at the kernel's 72 registers
            BK blk(*sm.get<L::VEC>(), kbars, sm, G, warp, lane);
            blk.set_unit(blockIdx.x, 0, s1v);
            blk.trig = trig;
            blk.unit28();
        } else {   // warps 0..15 after setmaxnreg
            if (warp >= g12::kK2Warps) {
                MLC_SETMAXNREG(dec, 24);
                return;
            }
            MLC_SETMAXNREG(inc, g12::kK2Reg);
            BK blk(*sm.get<L::VEC>(), kbars, sm, G, warp, lane);
            blk.set_unit(blockIdx.x, 0, s1v);
            blk.trig = trig;
            blk.unit(k2phase::NoStage{});
        }
    }
};
template <int KIND, int KK>
__global__ void __launch_bounds__(g12::kThreads, 1)
g12_kernel(const G1Dev* __restrict__ gp, const g12::Params* __restrict__ kp, const __half* __restrict__ X, __half* __restrict__ E,
              __half* __restrict__ D, __half* __restrict__ S0, __half* __restrict__ S1, const g12::G12Geo geo, const mlc::PlanCtx pc) {
    CPROBE_SCOPE(0);
    G12Layer<KIND, KK>(gp, kp, X, E, D, S0, S1, geo, pc).forward();
}

}  // namespace mlchest

#include "chain_params.h"   // parameter packing (host)

namespace mlchest {
// ================================================================================================ launches
#if MLC_LAUNCHES(MLC_FAM_G12)
namespace g12 {
template <int KIND, int KK>
inline cudaError_t launch_one(const CUlaunchConfig& cfg, const G12Params& p, const G12Bufs& b, const G12Geo& g) {
    return mlc::launch_prepared(b.lx.hc, cfg, g12_kernel<KIND, KK>, p.g1, p.k2, b.X0, b.E, b.D, b.S0, b.S1, g, b.lx.pc);
}
// compile-time-k two-piece instances of the plan grids that run G12 in two pieces (k 26 is KIND 2)
template <int... KS>
inline cudaError_t launch_hot(int kk, const CUlaunchConfig& cfg, const G12Params& p, const G12Bufs& b, const G12Geo& g,
                              std::integer_sequence<int, KS...>) {
    cudaError_t r = cudaErrorNotReady;
    ((kk == KS ? (r = launch_one<0, KS>(cfg, p, b, g), 0) : 0), ...);
    return r;
}
}  // namespace g12

inline cudaError_t g12_launch(const G12Params& p, const G12Bufs& b, int B, int H, cudaStream_t stream, bool pdl = true,
                                 const G12Opt* opt = nullptr) {
    if (!varh_valid(H) || B < 1 || !p.g1 || !p.k2) return cudaErrorInvalidValue;
    const G12Opt o = opt ? *opt : G12Opt{};
    const g12::G12Geo g = g12_geo_cached(B, H, o, b.lx.hc);
    if (!g12_geo_ok(g)) return cudaErrorInvalidValue;
    int kind, kk;
    g12_kind(g, kind, kk);
    const chainrt::LaunchCfg lc(g.kg.grid, g12::kThreads, g12::Lay::TOTAL, stream, pdl, g.cl);
    if (kk > 0) {
        const cudaError_t r = g12::launch_hot(kk, lc.cfg, p, b, g, std::integer_sequence<int, 3, 6, 12>{});
        if (r != cudaErrorNotReady) return r;
    }
    // whole samples per unit (multi-wave chains) at the plan grids k 3 / 6 / 12: compile-time k (F 768, B 640: -14.7 us against the
    // runtime k instance, 2.8k instead of 4.8k SASS instructions)
    if (kind == 1) {
        const int k1 = g.kg.L1 / 8;
        if (k1 == 3) return g12::launch_one<1, 3>(lc.cfg, p, b, g);
        if (k1 == 6) return g12::launch_one<1, 6>(lc.cfg, p, b, g);
        if (k1 == 12) return g12::launch_one<1, 12>(lc.cfg, p, b, g);
    }
    // the full 104-row pieces (H 1664); every two-piece plan geometry is compile-time (no runtime-k whole-sample instance: other grids
    // are rejected)
    if (kind == 2) return g12::launch_one<2, 0>(lc.cfg, p, b, g);
    return cudaErrorInvalidValue;
}
#endif  // MLC_LAUNCHES(MLC_FAM_G12)
#endif  // __CUDACC__

}  // namespace mlchest

#endif  // CUPHY_ML_CHEST_MODEL_CHAIN_KERNELS_G12_CUH
