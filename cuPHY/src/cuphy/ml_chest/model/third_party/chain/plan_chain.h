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

#ifndef CUPHY_ML_CHEST_MODEL_CHAIN_PLAN_CHAIN_H
#define CUPHY_ML_CHEST_MODEL_CHAIN_PLAN_CHAIN_H

// The plan chain of the attention-only key-masked model: G12 (G1 + K2 phases) -> G2 -> K78 -> G4, four PDL-chained launches per
// plan grid H = F (k = H / 64 in {3, 6, 12, 26}: F = 192 / 384 / 768 / 1664), batch-size-free:
//   * Swin window padding REPLICATE in K3 / K6 (G2) and K10 (G4); K1 has no pad;
//   * allocation key mask in K1 (G12), K3 / K6 (G2), K10 (G4) from PlanCtx::km ([C] {vlo, vhi} valid rows of the padded grid);
//   * inactive entries (PlanCtx::flags, active entries = prefix) are skipped by every launch;
//   * one launch path per plan grid: fused G12 (2 pieces per entry up to one wave, whole samples per unit in multi-wave chains),
//     G2 path by H (+ the G4 planner warp of CTA 0), K78 groups by H, G4 over the device-built work list on a fixed grid.
// No per-plan global state: every launch takes the plan context PlanCtx {km, flags, g4desc, g4grid} as a by-value kernel parameter; each
// Chain owns its plan contexts (one per plan grid) and its G4 work-list buffers; host launch state (smem attribute opt-ins) lives in the
// Chain (no function-local statics).  API: Chain::set_plan_ctx(F, km, flags) / Chain::run(bufs, B, H, s, pdl).
// Every batch, at every plan grid, is ONE chain of the 4 launches on the caller's stream: up to the one-wave batch bw (one_wave_batch)
// in the latency geometry, above it as one multi-wave chain in the throughput geometry (Chain::launch).
#include "harness.h"
#include "varh_geom.h"
#include "chain_common.cuh"
#include "kernels/g12.cuh"
#include "kernels/g2.cuh"
#include "kernels/k78.cuh"
#include "kernels/g4.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <vector>

// kernel-family entry points of Chain::launch, each defined by the translation unit of its family (ml_chest_model_<family>.cu,
// MLC_FAMILY; chain_common.cuh): the host chain (ml_chest_model.cu, MLC_FAMILY 0) instantiates no kernel
cudaError_t mlc_fam_g12(const mlchest::G12Params& p, const mlchest::G12Bufs& b, int B, int H, cudaStream_t s, bool pdl, const mlchest::G12Opt* o);
cudaError_t mlc_fam_g2(const mlchest::G2Params* p, const mlchest::G2Bufs& b, int B, int H, cudaStream_t s, bool pdl, int ns_force, int path);
// the one-wave batch of the context: co-resident 2-CTA clusters of the G2 split-mode instance (<= sms / 2)
int mlc_fam_g2_clusters(int sms, mlc::HostCache* hc);
cudaError_t mlc_fam_k78(const mlchest::K78Dev& p, const mlchest::K78Bufs& b, int B, int H, cudaStream_t s, bool pdl, const mlchest::K78Opt* o);
cudaError_t mlc_fam_g4(const mlchest::G4Host* p, const mlchest::G4Bufs& b, int B, int H, cudaStream_t s, bool pdl, unsigned modes);

namespace mlchest_plan {
using namespace mlchest;

constexpr int kNumK = 4;

struct Tsr { const char* name; int C, num, den; int bytes; };
constexpr int kNumT = 8;
enum { T_X0, T_E, T_D, T_S0, T_S1, T_PS1, T_PS2, T_Y };
constexpr Tsr kT[kNumT] = {{"X0", 8, 1, 1, 2},  {"E", 32, 1, 2, 2},  {"D", 16, 1, 2, 2},  {"S0", 32, 1, 2, 2},
                              {"S1", 64, 1, 8, 2}, {"PS1", 64, 1, 8, 2}, {"PS2", 32, 1, 2, 2}, {"Y", 8, 1, 1, 2}};
inline size_t tsz(int t, int H) { return size_t(kT[t].C) * (H * kT[t].num / kT[t].den) * kT[t].bytes; }
inline size_t tbytes(int t, int B, int H) { return size_t(B) * tsz(t, H); }

struct Bufs {
    void* p[kNumT] = {};
    int2* km = nullptr;   // [B] {vlo, vhi} key-mask rows
    void* arena = nullptr;   // the allocation behind the internal tensors (alloc_bufs; null for views such as the split sub-buffers)
    __half* h(int t) const { return static_cast<__half*>(p[t]); }
};
// the public input / output (X0, Y) are allocations of their own (the runtime API publishes them as whole allocations); the internal
// tensors of one (capacity, plan) share one arena, tensor t at a 2 MB-aligned offset (its own large-page range), so their placement does
// not depend on the sizes of the allocations made before them (parameter blocks)
constexpr size_t kBufAlign = size_t(2) << 20;
inline bool own_alloc(int t) { return t == T_X0 || t == T_Y; }
inline void free_bufs(Bufs& b);
inline Bufs alloc_bufs(int B, int H, cudaStream_t stream) {
    if (!mlc::explicit_stream(stream)) throw mlc::CudaInitError(CUDA_ERROR_INVALID_VALUE, "alloc_bufs requires an explicit stream");
    Bufs b;
    // Keep pageable upload storage alive until the init stream has consumed it, including failure paths.
    std::vector<int2> all(B, make_int2(0, H - 1));
    try {
    size_t off[kNumT] = {}, total = 0;
    for (int t = 0; t < kNumT; ++t)
        if (!own_alloc(t)) { off[t] = total; total += (tbytes(t, B, H) + kBufAlign - 1) / kBufAlign * kBufAlign; }
    MLCHEST_CHECK(mlc::device_alloc(&b.arena, total + kBufAlign));
    char* const base = static_cast<char*>(b.arena) + (kBufAlign - reinterpret_cast<uintptr_t>(b.arena) % kBufAlign) % kBufAlign;
    for (int t = 0; t < kNumT; ++t) {
        if (own_alloc(t)) MLCHEST_CHECK(mlc::device_alloc(&b.p[t], tbytes(t, B, H)));
        else b.p[t] = base + off[t];
        MLCHEST_CHECK(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(b.p[t]), 0, tbytes(t, B, H), stream));
    }
    MLCHEST_CHECK(mlc::device_alloc(&b.km, sizeof(int2) * B));
    MLCHEST_CHECK(cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(b.km), all.data(), sizeof(int2) * B, stream));
    MLCHEST_CHECK(cuStreamSynchronize(stream));
    return b;
    } catch (...) {
        (void)cuStreamSynchronize(stream);
        free_bufs(b);
        throw;
    }
}
inline void free_bufs(Bufs& b) {
    for (int t = 0; t < kNumT; ++t) if (own_alloc(t)) (void)mlc::device_free(b.p[t]);
    (void)mlc::device_free(b.arena);
    b.arena = nullptr;
    for (auto& q : b.p) q = nullptr;
    (void)mlc::device_free(b.km);
    b.km = nullptr;
}
// the plan context of one (instance, plan) launch: key mask [C], entry flags [C] (nonzero = active, prefix; null = all active),
// the G4 work-list buffer (g4::desc_bytes(g4items) device memory, sized from the capacity C at set_plan_ctx; written by the G2
// planner warp, read by G4 of the same launch) and the G4 fixed grid.  Passed by
// value to every kernel of the chain (no constant-bank table, no device symbol).
using PlanCtx = mlc::PlanCtx;
// plan grids of the chain (k = H / 64 with a G4 work-list instance: 3 / 6 / 12 / 26)
inline bool plan_grid(int H) { return H % 64 == 0 && g4::has_list_k(H / 64); }
// true if plan grid H runs at capacity C (1 <= C <= max_cap(k) = the work-list item encoding, > 300k entries; stateless)
inline bool ra_g4_available(int H, int C) { return plan_grid(H) && C >= 1 && C <= g4::max_cap(H / 64); }
template <class T> inline T* upload(const T& h, cudaStream_t stream) {
    if (!mlc::explicit_stream(stream)) throw mlc::CudaInitError(CUDA_ERROR_INVALID_VALUE, "upload requires an explicit stream");
    T* d = nullptr;
    try {
        MLCHEST_CHECK(mlc::device_alloc(&d, sizeof(T)));
        MLCHEST_CHECK(cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(d), &h, sizeof(T), stream));
        MLCHEST_CHECK(cuStreamSynchronize(stream));
        return d;
    } catch (...) {
        (void)cuStreamSynchronize(stream);
        (void)mlc::device_free(d);
        throw;
    }
}

// the one-wave batch bw = the co-resident 2-CTA clusters of the chain kernels in this context (mlc_fam_g2_clusters: #SMs / 2 unless
// the partition / GPC shape holds fewer; G12 / G2 / K78 at 2 CTAs per entry in one wave at F 768 / 1664).  A batch above it runs as one
// multi-wave chain in the throughput geometry (G12 whole samples per unit, G2 whole samples per CTA, K78 groups packed to one wave of
// clusters in the 192-row window, G4 whole-entry items -- half-entry items at k 26, where an entry's 52 windows exceed one CTA, with
// the last round's halves --: the multi-wave form); above short_max_b(k) entries G2's wide planner and the wide G4
// launch
inline int one_wave_batch(int H, const mlc::HostCache& hc) {
    (void)H;
    const int sms = mlc::sm_count(&hc);
    return std::max(1, hc.bw > 0 ? std::min(hc.bw, sms / 2) : sms / 2);
}

// one model instance (e.g. one Aerial cell): parameters, plan contexts (per plan grid k = F / 64), G4 work-list buffers and
// host launch state, all owned by this object.  Several Chains may live in one process / CUDA module and run concurrently on different
// streams (each Chain from one host thread at a time).  Non-copyable.
#if MLC_LAUNCHES(0)
struct Chain {
    G2Params* pg2 = nullptr;
    K78Dev p78{};
    G4Dev pg4{};
    G12Params p12{};
    void* layout_reserve[2] = {};   // (Chain::init)
    PlanCtx plan[27] = {};   // this instance's plan context per plan grid k (km null: the launch's Bufs::km)
    std::vector<g4::RaG4Desc*> owned;   // G4 work-list buffers owned by this instance
    mutable mlc::HostCache hc;            // host launch state of this instance (smem attribute opt-ins)
    cudaStream_t init_stream = nullptr;

    Chain() = default;
    Chain(const Chain&) = delete;
    Chain& operator=(const Chain&) = delete;
    ~Chain() { release(); }

    // The launch geometry (one-wave batch, G4 grid and item budget, G12 / G2 geometry) plans for the SMs of the current
    // context (mlc::exec_sm_count: the device's, an MPS execution-affinity SM count, a green context's partition), queried here
    // once; sm_limit > 0 lowers it further (tests: a smaller device, e.g. 48 SMs, emulated on a larger one).  Capacity does not
    // depend on it.
    void init(const Blob& pb, const std::string& numerics_json, bool verbose, int sm_limit, cudaStream_t stream) {
        if (!mlc::explicit_stream(stream)) throw mlc::CudaInitError(CUDA_ERROR_INVALID_VALUE, "Chain::init requires an explicit stream");
        init_stream = stream;
        hc.sms = mlc::exec_sm_count();
        if (sm_limit > 0) hc.sms = std::min(sm_limit, hc.sms);
        hc.bw = ::mlc_fam_g2_clusters(hc.sms, &hc);
        // device-memory reserve in place of the parameter blocks of the former separate G1 / K2 launches (plan 0 below one wave): the
        // parameter blocks and buffers allocated after it keep the device addresses the chain's latency was tuned at (without it: +1.3 us
        // at plan 0 / 1, B 41 .. 160)
        MLCHEST_CHECK(mlc::device_alloc(&layout_reserve[0], sizeof(G1Dev)));
        MLCHEST_CHECK(mlc::device_alloc(&layout_reserve[1], sizeof(K2Params)));
        // the chain runs the shipped model's clamp recipe only (smooth enc0 guards, smooth PS1 / PS2 encodes and skip_norm1: hybrid sqrt
        // throughout): the packers throw std::runtime_error on any other params pack, before any launch
        { auto h = std::make_unique<G2Params>(); g2_pack(pb, *h); pg2 = upload(*h, stream); }
        { auto h = std::make_unique<K78Host>(); k78_pack(pb, *h); MLCHEST_CHECK(k78_upload(*h, p78, stream)); }
        if (p78.mode != k78::M_HSQRT) throw std::runtime_error("unsupported params: K78 clamp mode is not hybrid sqrt");
        MLCHEST_CHECK(g4_upload(pb, pg4, numerics_json, stream));
        { auto h = std::make_unique<G12Host>(); g12_pack(pb, *h);
          p12.g1 = upload(h->g1.dev, stream); p12.k2 = upload(h->k2, stream); }
        // one G4 work-list buffer per plan grid with a work-list instance (k = 3 / 6 / 12 / 26), owned by this instance; sized for
        // C = 64 here, re-sized for the plan's capacity by set_plan_ctx
        const int gmax = g4::g4_grid_max(&hc);
        for (int k = 1; k <= 26; ++k) {
            plan[k] = PlanCtx{};
            plan[k].g4grid = gmax;
            if (g4::has_list_k(k)) {
                plan[k].g4items = g4::list_items(k, 64, gmax);
                plan[k].g4desc = new_g4desc(plan[k].g4items);
            }
        }
        if (!(pg4.mode & g4::M_SQRT)) throw std::runtime_error("the G4 work list needs the hybrid-sqrt clamp mode (hc_numerics.json)");
        if (verbose)
            std::printf("[chain] K78 mode 0x%x, G4 modes 0x%x, G4 grid %d\n", p78.mode, pg4.mode, gmax);
    }
    // free everything this instance owns (also run by the destructor; the Chain is empty afterwards)
    void release() {
        if (init_stream) (void)cuStreamSynchronize(init_stream);
        for (auto* d : owned) (void)mlc::device_free(d);
        owned.clear();
        for (auto*& r : layout_reserve) { (void)mlc::device_free(r); r = nullptr; }
        for (const void* q : {static_cast<const void*>(pg2),
                              static_cast<const void*>(p12.g1),
                              static_cast<const void*>(p12.k2)})
            (void)mlc::device_free(q);
        pg2 = nullptr; p12 = G12Params{};
        auto reset_params = [](auto& params) noexcept {
            params.buf.reset();
            params.p = nullptr; params.mode = 0;
        };
        reset_params(p78); reset_params(pg4);
        for (auto& c : plan) c = PlanCtx{};
        hc = mlc::HostCache{};
        init_stream = nullptr;
    }
    // a new zeroed G4 work-list buffer of `items` items owned by this instance
    g4::RaG4Desc* new_g4desc(int items) {
        g4::RaG4Desc* d = nullptr;
        try {
            MLCHEST_CHECK(mlc::device_alloc(&d, g4::desc_bytes(items)));
            MLCHEST_CHECK(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(d), 0, g4::desc_bytes(items), init_stream));
            owned.push_back(d);
        } catch (...) {
            (void)cuStreamSynchronize(init_stream);
            (void)mlc::device_free(d);
            throw;
        }
        return d;
    }
    // per-plan context, once per plan at init, before capture: key mask km [C] and entry flags [C] (null = all active) of plan grid F,
    // capacity C (> 0: the G4 work-list buffer of the plan is re-sized for batches B <= C, list_items; 0: kept).  Contents of km / flags
    // are written per slot in stream order.
    cudaError_t set_plan_ctx(int F, const int2* km, const unsigned* flags, int C = 0) {
        if (!plan_grid(F) || C < 0 || C > g4::max_cap(F / 64)) return cudaErrorInvalidValue;
        PlanCtx& pc = plan[F / 64];
        if (C > 0) {
            const int items = g4::list_items(F / 64, C, pc.g4grid);
            if (items != pc.g4items) {
                g4::RaG4Desc* d = new_g4desc(items);
                MLCHEST_CHECK(cuStreamSynchronize(init_stream));
                owned.erase(std::remove(owned.begin(), owned.end(), pc.g4desc), owned.end());
                (void)mlc::device_free(pc.g4desc);
                pc.g4desc = d;
                pc.g4items = items;
            }
        }
        pc.km = km; pc.flags = flags;
        return cudaSuccess;
    }
    /**
     * @brief Select and submit one family using explicit launch context.
     * Up to one wave uses fused G12, split G2 at k >= 17, and hot K78 groups;
     * larger batches use the multi-wave geometry and G4 work list.
     * @param[in] i Family index (0..3).
     * @param[in] b Device input, intermediate and output buffers.
     * @param[in] B Actual batch size.
     * @param[in] H Supported plan frequency extent.
     * @param[in] s Caller stream, including during graph capture.
     * @param[in] pdl Enable programmatic serialization with the preceding family.
     * @param[in] ctx Activity, key-mask and G4 planner state for this launch.
     * @return CUDA launch status, or cudaErrorInvalidValue for an invalid plan, batch or index.
     * @pre Buffer and context allocations cover B entries; execution uses the init context.
     */
    cudaError_t launch(int i, const Bufs& b, int B, int H, cudaStream_t s, bool pdl, const PlanCtx& ctx) const {
        if (!plan_grid(H) || B < 1 || B > g4::max_cap(H / 64)) return cudaErrorInvalidValue;
        mlc::LaunchCtx lx{ctx, &hc};
        if (!lx.pc.km) lx.pc.km = b.km;   // (no plan km: the Bufs' own mask buffer)
        lx.pc.g4grid = g4::item_budget(H / 64, B, lx.pc.g4grid);   // G4 item budget of this batch (> the G4 grid: CTAs loop)
        const bool mw = B > one_wave_batch(H, hc);   // a multi-wave chain: the throughput geometry
        const int wctas = mw ? std::min(lx.pc.g4grid, g4::g4_grid_max(&hc)) : 0;
        const bool fits = 2 * (H / 64) + 1 <= g4::kWINM;   // (the whole entry is one G4 item)
        lx.pc.g4ctas = fits ? wctas : 0;   // (pair / self-planned items)
        lx.pc.g4wave = wctas;
        const int qi = fits ? 1 : 2, T = qi * B;   // (G4 items per entry: whole entries, or half entries above one item)
        lx.pc.g4half = H > 64 * g4::kG4PairMaxK && wctas > 0 && T > wctas && T % wctas != 0 && 2 * (T % wctas) <= wctas;
        switch (i) {
            case 0: {   // the fused G12 at every grid: 2 pieces per entry, whole samples per unit in multi-wave chains
                G12Opt o{}; o.ppu = mw ? 1 : 2; o.spu = mw ? 0 : 1;
                G12Bufs gb{b.h(T_X0), b.h(T_E), b.h(T_D), b.h(T_S0), b.h(T_S1)}; gb.lx = lx;
                return ::mlc_fam_g12(p12, gb, B, H, s, pdl, &o); }
            case 1: { G2Bufs gb{b.h(T_S1), static_cast<__half*>(b.p[T_PS1])}; gb.lx = lx;
                      const bool split = H >= 64 * G2_AUTO_SPLIT_MIN_K && !mw;
                      return ::mlc_fam_g2(pg2, gb, B, H, s, pdl, split || mw ? 0 : 1, split ? 2 : 1); }
            case 2: { K78Opt o{}; o.spu = mw ? 0 : k78::hot_spu(H / 64); o.rows = mw ? k78::N_ROWS : 0; o.bal = mw;
                      // multi-wave k 26 (one chain): trigger after the reduce exchange (G4 launched early in the last round: B 320 / 640 -5.6 /
                      // -8.9 us against the one-wave k 26 trigger before PS)
                      if (mw && H == 64 * kVarHMaxK) o.trig = k78::kTrigAfterExchange;
                      K78Bufs kb{b.p[T_PS1], b.h(T_S1), b.p[T_PS2]}; kb.lx = lx;
                      return ::mlc_fam_k78(p78, kb, B, H, s, pdl, &o); }
            case 3: { G4Bufs gb{b.h(T_PS2), b.h(T_S0), b.h(T_E), b.h(T_D), b.h(T_Y), nullptr}; gb.lx = lx;
                      return ::mlc_fam_g4(pg4.p, gb, B, H, s, pdl, pg4.mode); }
        }
        return cudaErrorInvalidValue;
    }
    // The first family waits for wrapper input; PDL is used only by successors.
    cudaError_t run(const Bufs& b, int B, int H, cudaStream_t s, bool pdl) const {
        if (!plan_grid(H)) return cudaErrorInvalidValue;
        const PlanCtx& ctx = plan[H / 64];
        // B must fit the plan's G4 work list (B <= the capacity of set_plan_ctx) before any launch reads km / flags [B]
        if (B < 1 || B > g4::max_cap(H / 64)
            || g4::item_budget(H / 64, B, ctx.g4grid) > (ctx.g4items > 0 ? ctx.g4items : g4::kG4ItemsMin))
            return cudaErrorInvalidValue;
        for (int i = 0; i < kNumK; ++i) {
            cudaError_t e = launch(i, b, B, H, s, pdl && i != 0, ctx);
            if (e != cudaSuccess) return e;
        }
        return cudaSuccess;
    }
    // Traverse the exact production selectors without launching inference, including tail/wide variants.
    cudaError_t prepare(const Bufs& b, int capacity, int H, cudaStream_t stream) const {
        if (hc.sealed || capacity < 1) return cudaErrorInvalidValue;
        struct Preparing {
            mlc::HostCache& cache;
            explicit Preparing(mlc::HostCache& c) : cache(c) { cache.prepare_only = true; }
            ~Preparing() { cache.prepare_only = false; }
        } preparing(hc);
        for (int batch = 1; batch <= capacity; ++batch) {
            const cudaError_t error = run(b, batch, H, stream, true);
            if (error != cudaSuccess) return error;
        }
        return cudaSuccess;
    }
    void seal_prepared() { hc.sealed = true; }
    // Init uploads have completed; the caller does not owe the model an init-stream lifetime.
    void finish_init() noexcept { init_stream = nullptr; }
};
#endif  // MLC_LAUNCHES(0)

}  // namespace mlchest_plan

#endif // CUPHY_ML_CHEST_MODEL_CHAIN_PLAN_CHAIN_H
