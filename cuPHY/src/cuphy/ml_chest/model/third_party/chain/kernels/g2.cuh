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

#ifndef CUPHY_ML_CHEST_MODEL_CHAIN_KERNELS_G2_CUH
#define CUPHY_ML_CHEST_MODEL_CHAIN_KERNELS_G2_CUH
// G2: K3 enc2 + K4 bn + K5 skip0 + K6 dec0 in ONE launch, runtime batch B and frequency length H (CONTRACT_VARH.md).
//   S1 [B][8k][64] -> K3 (PM4 -> swin C128 win16, enc2 pad) -> S2 -> K4 (PM2 -> ConvGeGLU k19 -> PS2) -> PS0
//   -> K5 (concat(PS0,S2) -> hard pn_sat -> BD16 k33 d2 -> v,g -> GeGLU -> softclamp -> grouped conv k3) -> U0
//   -> K6 (swin C128 win32 shift 16 -> PS4) -> PS1 codes [B][8k][64].        k = H/64 in 1..26.
// Numerics = v5 production G2 (own-channel-first k-step orders of v/g and K6 to_qkv): same per-element op sequences, fp16 chains,
// flush points and epilogues in both work mappings, so a sample's PS1 codes are bitwise identical on every path and for every
// B / packing (gated in tests/test_g2_v6.cu).
//
// Kernels (launch / path selection below):
//   g2_kernel<L, MT, KC>: the G2 kernel; whole samples per CTA, layout L = Layout<MAXR, NSLOT> (chain_blocks.cuh), MT = max m-tiles
//     1 / 2 / 4 (compact instances for small H, whose instruction footprint matters), KC > 0: compile-time k, NSC samples per CTA.
//     CTA b owns samples [ns*b, ns*b + ns), no inter-CTA exchange:
//     real-row space  R = j*L2 + i   (sample j of the CTA, row i < L2 = 2k)      <= 64 rows (4 m16 tiles): S2, PS0, U0, K3/K6 rows
//     bn-row space    b = j*k + i                                               <= 32 rows (2 m16 tiles)
//     swin windows: enc2 nw3 = ceil(k/8) windows of 16, dec0 nw6 = ceil((k+8)/16) windows of 32 at shift 16 (<= 4 per CTA each).
//     Padded rows are never materialised: every A operand is loaded with ldmatrix from per-lane row addresses, so the swin
//     replicate padding, BlockDense replicate halos and the post-conv zero pad (address of a zero block) are row maps applied
//     per lane; rows of different samples never mix.
//   g2_kernel<g2split::SplitMode, ..>: the split mode, one 2-CTA cluster per sample (v5 geometry, H = 1664; the cluster
//     dimension is a launch attribute): CTA hf owns padded enc2 rows [32hf, 32hf+32); K4 row split 16/10 with a 9-row halo; K5
//     channel split; K6 output rows [32hf, 32hf+32); S2 / PS0 codes, the BD output and the U0 codes are exchanged by DSMEM st.async
//     (PeerSmem).
// Both: 16 consumer warps + 1 producer warp (544 threads, 96 registers).  The producer warp's lane 0 streams every weight block
// of the 4 stages in consumption order through an smem ring (cp.async.bulk + full/empty mbarriers, chain_blocks.cuh);
// per-stage vector blocks come by bulk (K3) or cp.async (K4/K5/K6, overlapped with GEMMs).
// PDL: consumers execute griddepcontrol.wait before anything reads S1 (the producer waits too before issuing the input
// entries); launch_dependents before the K6 PS GEMM (whole mode: after net.2; split mode: measured in the mx2c chain at H = 1664,
// B = 40, against the other placements: after the CTA's own griddepcontrol.wait 103.8 us chain b2b, before K6 101.6, implicit at
// exit 103.3, before the PS GEMM 101.2 - an early trigger lets the successor's pre-wait weight prefetch contend with G2's own
// weight stream for L2).
// Clamp modes are data-driven from the params (as v5): K4 / K5 tanh sites tanh or hard; PS1 consumer-ready encode clamp
// smooth sqrt (consumer skip_norm in its original form, pack_ps1_enc; the hard / pt / poly encodes are not supported).
#include "chain_common.cuh"
#include "blocks/g2.cuh"
#include "varh_geom.h"

#include <algorithm>
#include <utility>

namespace mlchest {
namespace g2 {

// ================================================================================================ kernel
// The dataflow of one CTA: entries [blockIdx.x * ns, + ns) of the work, K3 -> K4 -> K5 -> K6, PS1 codes out.
// KC > 0: compile-time k, NSC samples per CTA (full CTAs); WP: the planner warp may plan a wide list (B > short_max_b(k))
template <class L, int MT, int KC, int NSC = 1, bool WP = true>
struct G2WholeLayer {
    // softmax 1 / row sum in the fast form (rcp_rn_normal, no range check) at every plan grid (the former k 4 instance, whose
    // instruction-fetch-bound body measured +0.5 .. +1 us with it, used the checked form)
    static constexpr bool kFastRcp = true;
    Ctx<L> c;
    const Dbg dbg;
    __device__ __forceinline__ G2WholeLayer(const G2Params* p, const unsigned char* s1, const mlc::PlanCtx& pc, const Dbg& dbg_)
        : c(p, s1, pc, SmemArena::dynamic()), dbg(dbg_) {}

    __device__ __forceinline__ void forward(int B, int H, int ns, unsigned char* __restrict__ ps1) {
        if (!bind_samples(B, H, ns)) return;
        // the entry table load first (it gates the setup barrier and so the first weight slots)
        const int2 etv = c.tid < NSEQ ? __ldg(&c.p->etab[c.tid]) : make_int2(0, 0);
        start_streams(etv);   // (before the PDL wait: overlaps the predecessor's tail)
        if (c.warp >= NW) { produce(B, H); return; }
        uint4 s1pre[kS1Pre<L>];
        half2 inv_pm;
        load_s1_regs(c, s1pre, inv_pm);   // S1 in flight while the first weight slots land
        load_ps1_encoder();
        uint xres3[2][4];
        Enc2Swin<MT, L, kFastRcp>{c, dbg, xres3, s1pre, inv_pm}.run();   // enc_stages.2 (K3) -> S2
        cp_async_wait();   // K4 vector block (and the PS1 encoder) landed for this thread ...
        csync();           // ... and for every thread
        Bottleneck<L>{c, dbg}.run();            // bottleneck -> PS0
        csync();
        cp_async_vec<typename L::V5>(c.sm, c.p->v5, c.tid);
        Skip0<MT, L>{c, dbg}.run();             // dec skip 0 (K5) -> U0
        Dec0Swin<MT, L, kFastRcp>{c, ps1}.run();      // dec_stages.0 (K6) -> PS1
    }
    // the thread's ids and the CTA's sample geometry; false: no work (past the batch, or an inactive entry)
    __device__ __forceinline__ bool bind_samples(int B, int H, int ns) {
        c.tid = threadIdx.x;
        c.warp = c.tid >> 5;
        c.lane = c.tid & 31;
        c.lr = (c.lane & 7) + 8 * ((c.lane >> 3) & 1);
        c.kh = c.lane >> 4;
        const chainrt::UniformWork<KC> work(chainrt::SampleExtent<KC>(H >> 6), B);   // KC > 0: compile-time extent
        c.k = work.ext.k();
        c.L2 = chainrt::ChainRows::kC2 * c.k;
        c.s0 = int(blockIdx.x) * ns;   // entries [s0, s0 + nsl) of the work
        if (c.s0 >= work.size()) return false;
        const chainrt::WorkEntry e0 = work.entry(c.s0);
        c.nsl = KC ? NSC : min(ns, work.size() - c.s0);
        if (!mlc::active(c.pc, e0.slot, H)) {   // inactive entry: no work (packed: all later samples inactive too)
            if (c.warp == 0) plan(B, H);   // (CTA 0: no active entry at all, the planner still writes the (empty) list)
            return false;
        }
        c.NR = c.nsl * c.L2;
        c.nmt = (c.NR + 15) >> 4;
        c.NB = c.nsl * c.k;
        c.nbt = (c.NB + 15) >> 4;
        c.nw3 = (c.k + 7) >> 3;
        c.nwin3 = c.nsl * c.nw3;
        c.nw6 = (c.k + 8 + 15) >> 4;
        c.nwin6 = c.nsl * c.nw6;
        c.s1 = c.s1.from_row(e0.row0 * chainrt::ChainRows::kC2);   // the CTA's first sample (coherent ld.global by the consumers)
        c.ring.useB = c.L2 > 32;
        return true;
    }
    // ring and vector barriers, the K3 vector block (bulk), the zero block and the stream entry table
    __device__ __forceinline__ void start_streams(int2 etv) {
        if (c.tid == 0) {
            c.ring.init();
            c.bars.init(L::B_VEC, 1);
            c.bars.fence_init();
            copy_async_cta(c.sm.template get<typename L::V3>(), c.p->v3, c.bars, L::B_VEC);
        }
        if (c.tid < 8) c.sm.template get<typename L::Z>().store_elems(0, 16 * c.tid, make_uint4(0, 0, 0, 0));
        if (c.tid < NSEQ) (*c.sm.template get<typename L::ETAB>())[c.tid] = etv;
        __syncthreads();
    }
    // dedicated producer warp: the first NSLOT entries (weights, before the PDL wait), then the rest as slots free up
    // (and the planner warp: CTA 0's G4 work list, concurrently with the sample)
    __device__ __forceinline__ void produce(int B_, int H_) const {
        if (c.warp == PLANW) { plan(B_, H_); return; }
        if (c.lane == 0) {
            c.ring.produce_first();   // the first ring slots (weights only) before the wait
            { CPROBE_WCALL(2); f8c::pdl_wait(); CPROBE_WRET(2); }
            c.ring.produce_rest();
        }
    }
    // CTA 0 (unless G4 self-plans the batch): the G4 work list of the launch, by one whole warp (the planner warp; warp 0 of an inactive
    // CTA 0).  No extra planner CTA: a launch of B <= #SMs CTAs stays one wave.
    __device__ __forceinline__ void plan(int B, int H) const {
        if (blockIdx.x != 0 || mlc::selfplan(c.pc, B)) return;
        if constexpr (WP) {   // (the wide planner only in the instances that can run such a batch: its code is cloned per kernel)
            if (B > g4::short_max_b(H >> 6)) { mlc::g4_plan_wide(c.pc, H >> 6, B); return; }
        }
        mlc::g4_plan(c.pc, H >> 6, B);
    }
    // PS1 encoder constants -> smem by cp.async (used in the K6 PS epilogue; waited for with the K4 vector block)
    __device__ __forceinline__ void load_ps1_encoder() const {
        if (c.tid < 64) copy_cg16(c.sm.template get<typename L::ENC>(), c.p->ps1enc, c.tid, 64);
        else if (c.tid < 128) copy_cg16(c.sm.template get<typename L::ENCK>(), c.p->ps1k, c.tid - 64, 64);
        chainrt::CpAsync::commit();
    }
};

}  // namespace g2

namespace g2split {

// The dataflow of one CTA of the sample's cluster (rank hf): K3 -> (exchange) -> K4 -> (exchange) -> K5 -> (exchange) -> K6.
// LC: compile-time rows per sample (52 = H 1664: the geometry constant-folds, exactly the v5 code) or 0 (runtime L = 2k, k in 17..25)
template <int LC>
struct G2SplitLayer {
    const SCtx c;
    const Dbg dbg;

    __device__ __forceinline__ void forward(const void* __restrict__ in, void* __restrict__ ps1) const {
        init_barriers();
        if (c.warp >= NW) { produce(in); return; }
        Enc2Swin{c, dbg}.run();                  // enc_stages.2 (K3) -> S2
        csync();
        send_s2();
        cp_async_v4();
        csync();
        if (Bottleneck{c, dbg}.run()) send_ps0();   // bottleneck -> PS0
        csync();   // all 16 warps (K4 done): K5 vector block -> VEC
        cp_async_v5();
        Skip0{c, dbg}.run();                     // dec skip 0 (K5) -> U0
        load_v6();
        csync();
        Dec0Swin{c, ps1}.run();              // dec_stages.0 (K6) -> PS1
        PeerSmem::arrive();   // #2: every copy into my peer has landed once it passed its waits; exit only after both CTAs arrived
        PeerSmem::wait();
    }
    // ring / vector / exchange barriers (the exchanges' tx counts), published to the peer before the producer/consumer split
    __device__ __forceinline__ void init_barriers() const {
        if (c.tid == 0) {
            c.ring.init();
            for (int b = B_VEC; b < NBAR; ++b) c.bars.init(b, 1);
            c.bars.fence_init();
            c.bars.expect_tx(B_XB, xb_rows(c.hf ^ 1, c.L2 / 2) * Q8S);
            c.bars.expect_tx(B_XS2, 4 * rows_of(c.hf ^ 1, c.L2) * 16);
            c.bars.expect_tx(B_XP0, 4 * rows_of(c.hf ^ 1, c.L2) * 16);
            c.bars.expect_tx(B_XY, 2 * YSL);
            c.bars.expect_tx(B_XU, U0PL);
        }
        __syncthreads();
        PeerSmem::arrive();   // #1
        PeerSmem::wait();
    }
    // the global source of ring entry e: the CTA's S1 rows (input entries), K3 / K4 / K5 (half hf) / K6 weights, the K6 vector block
    __device__ __forceinline__ void entry_source(const S1Rows& isrc, int e, const void*& g, unsigned& bytes) const {
        constexpr int INB = 2;   // bytes per S1 element
        const G2sParams* p = c.p;
        if (e < E_K3) {
            const int gi = e - E_IN, rows = min(16, rows_of(c.hf, c.L2) - 16 * gi);
            g = isrc.data(64 * gi);
            bytes = rows > 0 ? rows * 256 * INB : 0;
        } else if (e < E_K4) {
            const int ch = e - E_K3;
            g = Tiles(p->w3).data(K3::chunk_start(ch));
            bytes = K3::chunk_tiles(ch) * 512u;
        } else if (e < E_BD5) {
            g = Tiles(p->w4).data((e - E_K4) * 16);
            bytes = 16 * 512;
        } else if (e < E_VG) {
            const int j = e - E_BD5;
            g = p->k5[c.hf].bd[j]; bytes = j < 8 ? 8 * 2 * 512 : 8 * 512;
        } else if (e < E_PO) {
            g = p->k5[c.hf].vg[e - E_VG]; bytes = 8 * 2 * 512;
        } else if (e == E_PO) {
            g = p->k5[c.hf].post; bytes = 2 * 2 * 3 * 512;
        } else if (e < E_K6) {
            const int h2 = e - E_V6;
            g = StreamBytes(&p->k6.v).data(h2 * V6A);
            bytes = h2 ? V6_BYTES - V6A : V6A;
        } else {
            const int c0 = e - E_K6, ch = c0 < 4 ? K6::CH_QKV + k6_ks(c.hf, c0) : c0;
            g = Tiles(p->k6.w).data(K6::chunk_start(ch));
            bytes = K6::chunk_tiles(ch) * 512u;
        }
    }
    // producer warp lane 0: the K3 vector block, then every ring entry in consumption order.  The first K3 weight entries
    // (E_K3 .. NSLOT-1) go before griddepcontrol.wait, the input entries after it; not in the H = 1664 instance (LC 52), where it
    // measured +0.4 us in-chain
    __device__ __forceinline__ void produce(const void* __restrict__ in) const {
        if (c.warp == NW && c.lane == 0) {
            const S1Rows isrc = S1Rows(in).from_row(c.we.row0 * chainrt::ChainRows::kS1 + 4 * c.base());   // 16 rows = one input entry
            auto src = [&](int e, const void*& g, unsigned& bytes) { entry_source(isrc, e, g, bytes); };
            copy_async_cta(c.sm.get<SLay::V3>(), c.p->v3, c.bars, B_VEC);
            if (LC != 52) {
                c.ring.produce_seq(E_K3, NSLOT, src);
                { CPROBE_WCALL(2); f8c::pdl_wait(); CPROBE_WRET(2); }
                c.ring.produce_seq(0, E_K3, src);
                c.ring.produce_seq(NSLOT, NSEQ, src);
            } else {
                { CPROBE_WCALL(2); f8c::pdl_wait(); CPROBE_WRET(2); }
                c.ring.produce_seq(0, NSEQ, src);
            }
        }
        // the G4 work list by cluster 0's rank-0 planner warp, concurrently with the sample (no extra planner cluster: one wave at
        // B <= #SMs / 2)
        if (c.warp == PLANW && blockIdx.x == 0 && !mlc::selfplan(c.pc, c.batch)) mlc::g4_plan(c.pc, (32 * c.L2) >> 6, c.batch);
        __syncwarp();
        PeerSmem::arrive();   // #2
        PeerSmem::wait();
    }
    // to the peer by st.async (all consumer threads): its K4 halo rows (Q8) and its K5 channel half of my S2 rows
    __device__ __forceinline__ void send_s2() const {
        const unsigned peer = c.hf ^ 1;
        const Codes<Q8S> q8 = c.sm.get<SLay::Q8>();
        store_rows_async_to_peer(q8, xb_src(c.hf), q8, xb_dst(c.hf), xb_rows(c.hf, c.L2 / 2) * Q8S, peer, c.bars, B_XB, c.tid, NCT);
        const int mr = rows_of(c.hf, c.L2);
        for (int pl = 0; pl < 4; ++pl)
            store_rows_async_to_peer(c.sm.get<SLay::STS2>().plane(pl, 32), 0, c.sm.get<SLay::X8>().plane(4 + pl, 52), 32 * c.hf, mr * 16, peer, c.bars,
                                     B_XS2, (c.tid + 160 * pl) % NCT, NCT);
    }
    // the K4 vector block -> VEC by cp.async (K3 vectors dead after the csync before it); waited for before the PM epilogue
    __device__ __forceinline__ void cp_async_v4() const {
        copy_cg16(c.sm.get<SLay::V4>(), c.p->k4.vec, c.tid, NCT);
        chainrt::CpAsync::commit();
    }
    // the peer's K5 channel half of my PS0 rows (the K4 warps 0..7)
    __device__ __forceinline__ void send_ps0() const {
        k4sync();
        for (int pl = 0; pl < 4; ++pl)
            store_rows_async_to_peer(c.sm.get<SLay::STP0>().plane(pl, STPR), 0, c.sm.get<SLay::X8>().plane(pl, 52), 32 * c.hf, rows_of(c.hf, c.L2) * 16,
                                     unsigned(c.hf ^ 1), c.bars, B_XP0, (c.tid + 64 * pl) % 256, 256);
    }
    // the K5 vector block (half hf) -> VEC by cp.async, waited for after the BD GEMM
    __device__ __forceinline__ void cp_async_v5() const {
        copy_cg16(c.sm.get<SLay::V5>(), c.p->k5[c.hf].v, c.tid, NCT);
        chainrt::CpAsync::commit();
    }
    // the K6 vector block from its two ring entries -> VEC (K5 vectors dead: csync at the end of Skip0)
    __device__ __forceinline__ void load_v6() const {
        const Codes<16> vd = c.sm.get<SLay::V6R>();
        for (int h2 = 0; h2 < 2; ++h2) {
            const Tiles vs = c.ring.wait(E_V6 + h2);
            const int n = (h2 ? V6_BYTES - V6A : V6A) / 16;
            for (int i = c.tid; i < n; i += NCT) vd.store_elems(h2 * (V6A / 16) + i, 0, vs.load_elems<uint4>(0, 16 * i));
            c.ring.release(E_V6 + h2, c.lane);
        }
    }
};

// the split mode's CTA (rank hf of the sample's 2-CTA cluster); LC = 52 (H = 1664)
template <int LC>
__device__ __forceinline__ void split_cta(const G2sParams* __restrict__ p, const void* __restrict__ in, void* __restrict__ ps1, int batch, Dbg dbg, int Lrt, const mlc::PlanCtx pc) {   // Lrt = 2k rows / sample
    const int L = LC ? LC : Lrt;
    const int hf = (int)PeerSmem::rank(), sample = blockIdx.x >> 1;   // the work entry of the cluster
    const chainrt::UniformWork<LC / 2> work(chainrt::SampleExtent<LC / 2>(L / 2), batch);   // LC > 0: compile-time extent
    if (sample >= work.size()) return;
    const chainrt::WorkEntry we = work.entry(sample);
    if (!mlc::active(pc, we.slot, 32 * L)) {   // inactive entry: no work (packed: all later samples inactive too)
        if (blockIdx.x == 0 && threadIdx.x < 32) mlc::g4_plan(pc, (32 * L) >> 6, batch);   // (no active entry: the empty list)
        return;
    }
    const SmemArena sm = SmemArena::dynamic();
    const Bars bars = sm.get<SLay::BARS>();
    const int tid = threadIdx.x;
    G2SplitLayer<LC>{SCtx{p, sm, bars, Ring{bars, sm.get<SLay::RING>()}, tid, tid >> 5, tid & 31, hf, we, L, pc, batch}, dbg}.forward(in, ps1);
}

// the split mode's layout tag: g2_kernel<SplitMode, ..>
struct SplitMode {};
static_assert(NTHR == g2::NTHR, "both modes run the same block");
}  // namespace g2split

namespace g2 {
// the samples per CTA of a batch above short_max_b(k) on the multi-wave plan grids (cap_samples(k): 4 / 4 / 2 at k 3 / 6 / 12; k 26
// (one sample per CTA, the p3 one multi-wave chain): the WIDE twin of its instance, selected by the launcher for such a batch only).
// Must equal L64::cap_samples(k) at k 3 / 6 / 12: launch() caps samples_per_cta at it, and every batch above short_max_b(k) reaches the
// cap on any SM count, so that instance (and its TAIL twin) must carry the wide planner (ml_chest_prepared_launch_tests checks this)
constexpr int wide_ns(int kc) { return kc == 3 || kc == 6 ? 4 : kc == 12 ? 2 : 0; }
// L = g2split::SplitMode: the split mode (one 2-CTA cluster per sample, H = 1664; cluster dimension 2 by launch attribute).
// TAIL: the batch leaves a partial last CTA (B % NSC != 0): that CTA runs the run-time body (an instance
// of its own: the full-batch instance keeps the single body's code)
// WIDE: the batch is above short_max_b(k) at a plan grid whose widest block holds one sample (k 26): the planner warp writes the
// wide list (an instance of its own: the wide planner's code is cloned into every instance that can call it, ~1 us at small B)
template <class L> constexpr unsigned cluster_x() { return std::is_same_v<L, g2split::SplitMode> ? 2u : 1u; }
/**
 * @brief Execute the selected whole-sample or split-cluster G2 body and its G4 planner.
 * @tparam L Shared-memory layout or split mode.
 * @tparam MT Maximum number of M tiles.
 * @tparam KC Compile-time extent in 64-row units, or zero for a runtime extent.
 * @tparam NSC Samples per CTA.
 * @tparam TAIL Whether the final CTA may contain a partial sample group.
 * @tparam WIDE Whether to generate the wide G4 work list.
 * @param[in] p Packed G2 parameters.
 * @param[in] s1 Input S1 codes.
 * @param[out] ps1 Output PS1 codes.
 * @param[in] B Number of entries in the batch.
 * @param[in] H Frequency extent in rows.
 * @param[in] ns Runtime samples per CTA.
 * @param[in] dbg Optional debug outputs.
 * @param[in] pc Entry activity, masks and G4 planner storage for this launch.
 */
template <class L, int MT, int KC = 0, int NSC = 1, bool TAIL = false, bool WIDE = false>
__global__ void __cluster_dims__(cluster_x<L>(), 1, 1) __launch_bounds__(NTHR, 1)
g2_kernel(const G2Params* __restrict__ p, const unsigned char* __restrict__ s1, unsigned char* __restrict__ ps1, int B, int H, int ns, Dbg dbg,
            const mlc::PlanCtx pc) {
    CPROBE_SCOPE(2);
    if constexpr (std::is_same_v<L, g2split::SplitMode>) {   // the split mode (2-CTA cluster per sample, H = 1664)
        g2split::split_cta<52>(&p->split, s1, ps1, B, dbg, H / 32, pc);
    } else {
    // (the planner warp of a batch above short_max_b(k) writes the wide list: the run-time instances and the plan grids' widest blocks)
    constexpr bool WP = KC == 0 || WIDE || (wide_ns(KC) > 1 && NSC == wide_ns(KC));
    if constexpr (TAIL && KC > 0 && NSC > 1) {   // a CTA past the last full one (the batch's tail): the run-time-geometry body
        if ((int(blockIdx.x) + 1) * NSC > B) {
            G2WholeLayer<L, MT, 0, 1, WP>(p, s1, pc, dbg).forward(B, H, ns, ps1);
            return;
        }
    }
    G2WholeLayer<L, MT, KC, NSC, WP>(p, s1, pc, dbg).forward(B, H, ns, ps1);
    }
}

}  // namespace g2
}  // namespace mlchest

#include "chain_params.h"   // parameter packing (host)

namespace mlchest {
// ================================================================================================ launches
#if MLC_LAUNCHES(MLC_FAM_G2)
namespace g2 {
// the split mode (H = 1664): the g2_kernel instance <g2split::SplitMode>, one 2-CTA cluster per sample (+ 1 for the planner)
inline cudaError_t launch_split(const G2Params* dev, const void* s1, void* ps1, int batch, cudaStream_t st, bool pdl, Dbg dbg, int H,
                                const mlc::LaunchCtx& lx) {
    if (!dev || !s1 || !ps1 || batch <= 0 || H != 1664) return cudaErrorInvalidValue;   // (the plan grid k 26 only)
    const chainrt::LaunchCfg lc(2 * batch, NTHR, g2split::SMEM, st, pdl, 2);
    using S = g2split::SplitMode;
    const auto kern = g2_kernel<S, 4>;
    return mlc::launch_prepared(lx.hc, lc.cfg, kern, dev, static_cast<const unsigned char*>(s1), static_cast<unsigned char*>(ps1), batch, H, 1, dbg, lx.pc);
}
// 2-CTA clusters of the split-mode instance (one CTA per SM: ~100 KB of dynamic smem, as G12 / G2 / K78) that are co-resident in the
// current context, at most sms / 2 (sms: the SM count the chain plans for): the occupancy query sees MPS / green-context partitions
// and GPC shapes whose SM count is not a multiple of the cluster size.
inline int one_wave_clusters(int sms, mlc::HostCache* hc = nullptr) {
    const int half = std::max(1, sms / 2);
    const auto kern = g2_kernel<g2split::SplitMode, 4>;
    CUfunction function = nullptr;
    mlc::check(mlc::resolve_function(hc, reinterpret_cast<const void*>(kern), g2split::SMEM, function), "prepare G2 occupancy kernel");
    const chainrt::LaunchCfg lc(2 * half, NTHR, g2split::SMEM, nullptr, false, 2);
    int n = 0;
    mlc::check(cuOccupancyMaxActiveClusters(&n, function, &lc.cfg), "cuOccupancyMaxActiveClusters");
    if (n < 1) throw mlc::CudaInitError(CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES, "G2 cluster occupancy is zero");
    return std::min(half, n);
}
}  // namespace g2
#endif

namespace g2 {
// ------------------------------------------------------------------------------------------------ host launcher
// samples per CTA: enough CTAs to fill the GPU (1 sample per CTA up to #SMs), more per CTA only when B > #SMs (<= capacity).
inline int samples_per_cta(int B, int H, int num_sms) {
    const int cap = L64::cap_samples(H / 64);
    int ns = (B + num_sms - 1) / num_sms;
    return ns < 1 ? 1 : (ns > cap ? cap : ns);
}

// path: 0 = auto, 1 = whole samples per CTA, 2 = v5-derived split (2-CTA cluster per sample, k >= g2split::G2S_MIN_K).
// Auto: 2B <= #SMs and k >= G2_AUTO_SPLIT_MIN_K -> 2, else 1.
// v5-derived split (path 2, the split mode of g2_kernel) at runtime k >= G2S_MIN_K; auto-selected for k >= G2_AUTO_SPLIT_MIN_K and 2B <= #SMs
#ifndef G2_AUTO_SPLIT_MIN_K
#define G2_AUTO_SPLIT_MIN_K 17
#endif
#if MLC_LAUNCHES(MLC_FAM_G2)
inline cudaError_t launch(const G2Params* dev, const void* s1, void* ps1, int B, int H, cudaStream_t st, bool pdl, Dbg dbg, int ns_force = 0,
                          int path = 0, const mlc::LaunchCtx& lx = {}) {
    if (!dev || !s1 || !ps1 || B <= 0 || !varh_valid(H)) return cudaErrorInvalidValue;
    const int num_sms = mlc::sm_count(lx.hc);   // (uncached; the smem opt-in is per launched instance below)
    if (path == 3 || (path == 2 && H < 64 * g2split::G2S_MIN_K)) return cudaErrorInvalidValue;   // (path 3, the runtime-H split, was retired)
    const bool fit = ns_force == 0 && 2 * B <= num_sms;
    if (path == 2 || (path == 0 && fit && H >= 64 * G2_AUTO_SPLIT_MIN_K))
        return launch_split(dev, s1, ps1, B, st, pdl, dbg, H, lx);
    const int cap = L64::cap_samples(H / 64);
    const int ns = ns_force > 0 ? (ns_force > cap ? cap : ns_force) : samples_per_cta(B, H, num_sms);
    // compact instantiations MT = 1 / 2 (<= MT m-tiles, <= 1 window per attention warp): only the code variants that can run,
    // a much smaller instruction footprint (small H is instruction-fetch bound: L1.5 i-cache hit rate ~58 % with the full kernel);
    // the (MT, layout) of a geometry: MT 1 at <= 16 rows, 2 at <= 32 rows (<= 2 enc2 / dec0 windows per CTA each), else MT 4 (L52)
    const int k = H / 64;
    using KT = void (*)(const G2Params*, const unsigned char*, unsigned char*, int, int, int, Dbg, const mlc::PlanCtx);
    using std::integral_constant;
    using I1 = integral_constant<int, 1>; using I2 = integral_constant<int, 2>; using I3 = integral_constant<int, 3>;
    using I4 = integral_constant<int, 4>; using I6 = integral_constant<int, 6>; using I12 = integral_constant<int, 12>;
    using I26 = integral_constant<int, 26>;
    // instance of (layout M: 1 L16, 2 L32, 3 L52 = MT 4 code with the 7-slot ring; compile-time k KC, samples per CTA NSC);
    // a full-CTA instance (NSC > 1) whose batch leaves a partial last CTA takes its TAIL twin (that CTA runs the
    // run-time body)
    auto inst = [&](auto mtc, auto kcc, auto nscc) -> std::pair<KT, int> {
        constexpr int M = decltype(mtc)::value, KC = decltype(kcc)::value, NSC = decltype(nscc)::value;
        using LT = std::conditional_t<M == 1, L16, std::conditional_t<M == 2, L32, L52>>;
        constexpr int MTv = M == 3 ? 4 : M;
        if constexpr (NSC > 1) { if (B % NSC) return {g2_kernel<LT, MTv, KC, NSC, true>, LT::SMEM}; }
        return {g2_kernel<LT, MTv, KC, NSC>, LT::SMEM};
    };
    std::pair<KT, int> ks{nullptr, 0};
    // compile-time (k, samples per CTA) instances of the plan grids (constant geometry), the (MT, layout) of each: one sample at k
    // 3 / 6 (MT 1), 12 (MT 2), 26 (MT 4, <= 52 rows); the multi-wave blocks ns <= cap_samples(k) = 4 / 4 / 2 (k 3: 2 samples MT 1,
    // 3 / 4 samples MT 4 -- 3 / 4 enc2 / dec0 windows per CTA exceed the compact MT 2 instances' 2)
    if (ns == 1 && k == 3) ks = inst(I1{}, I3{}, I1{});
    else if (ns == 1 && k == 6) ks = inst(I1{}, I6{}, I1{});
    else if (ns == 1 && k == 12) ks = inst(I2{}, I12{}, I1{});
    else if (ns == 1 && k == 26) {   // (above short_max_b: the WIDE twin, whose planner warp writes the wide list)
        if (B > g4::short_max_b(26)) ks = {g2_kernel<L52, 4, 26, 1, false, true>, L52::SMEM};
        else ks = inst(I3{}, I26{}, I1{});
    }
    else if (ns == 2 && k == 3) ks = inst(I1{}, I3{}, I2{});
    else if (ns == 3 && k == 3) ks = inst(I3{}, I3{}, I3{});
    else if (ns == 4 && k == 3) ks = inst(I3{}, I3{}, I4{});
    else if (ns == 2 && k == 6) ks = inst(I2{}, I6{}, I2{});
    else if (ns == 3 && k == 6) ks = inst(I3{}, I6{}, I3{});
    else if (ns == 4 && k == 6) ks = inst(I3{}, I6{}, I4{});
    else if (ns == 2 && k == 12) ks = inst(I3{}, I12{}, I2{});
    if (!ks.first) return cudaErrorInvalidValue;   // (not a plan-grid geometry)
    const chainrt::LaunchCfg lc((B + ns - 1) / ns, NTHR, ks.second, st, pdl);   // CTA 0 also plans G4's work list
    auto kern = ks.first;
    return mlc::launch_prepared(lx.hc, lc.cfg, kern, dev, static_cast<const unsigned char*>(s1), static_cast<unsigned char*>(ps1), B, H, ns, dbg, lx.pc);
}
#endif

}  // namespace g2


struct G2Bufs {
    const void* s1;   // S1 codes  u8 [B][H/8][64] (CONTRACT_ABI8, enc_stages.1.pool.linear act scale)
    void* ps1;        // PS1 codes u8 [B][H/8][64] (consumer-ready PS1.abi_enc_* or pt)
    mlc::LaunchCtx lx{};   // plan context + host cache of the launch
};
// G2 v6 launcher.  `params` = device copy of g2_pack's output (smooth PS1 encode
// instantiation).  Runtime B (any) and H (H % 64 == 0, 64..1664); grid = ceil(B / ns), ns = samples per CTA (samples_per_cta).
#if MLC_LAUNCHES(MLC_FAM_G2)
inline cudaError_t g2_launch(const G2Params* params, const G2Bufs& bufs, int B, int H, cudaStream_t s, bool pdl = true,
                               g2::Dbg dbg = {}, int ns_force = 0, int path = 0) {
    return g2::launch(params, bufs.s1, bufs.ps1, B, H, s, pdl, dbg, ns_force, path, bufs.lx);
}
#endif

}  // namespace mlchest

#endif  // CUPHY_ML_CHEST_MODEL_CHAIN_KERNELS_G2_CUH
