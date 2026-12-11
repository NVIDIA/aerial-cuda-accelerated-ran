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

#ifndef CUPHY_ML_CHEST_MODEL_CHAIN_CHAIN_COMMON_CUH
#define CUPHY_ML_CHEST_MODEL_CHAIN_CHAIN_COMMON_CUH

// Chain-wide infrastructure shared by the four chain kernels (kernels/g12.cuh, g2.cuh, k78.cuh, g4.cuh):
//   chainrt::         the vendored core's PTX wrappers (core/ptx_ops.hpp) under the chain's name, the work description (sample extents,
//                work table, tile pool: the ragged seam) and the launch configuration
//   mlc::        the plan context of a launch (entry activity, key mask, G4 work list), execution resources, launch state
//   CPROBE         compile-time in-chain probes (default off)
//   MLC_SETMAXNREG  the target switch of setmaxnreg
#include "common.hpp"
#include "ptx_ops.hpp"

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#if !defined(__CUDACC_RTC__)
#include <cuda.h>
#include <cuda_runtime.h>
#include "cuda_driver.hpp"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <vector>
#endif

namespace mlchest {
namespace chainrt {
using namespace mlbased_core::ptx;   // Pdl, MBarrier, BulkCopy, CpAsync, NamedBarrier, Cluster, Dsmem, PeerSmem, GlobalLd, numerics
}  // namespace chainrt
}  // namespace mlchest

// ================================================================================================ work description

// Work description of a chain launch: per-sample extents, the work table (entry -> sample slot, extent, row base) and the tile
// pool the CTAs draw their tiles from.  Kernel bodies read sample geometry only through these objects, so one templated body
// serves
//   * uniform batches with a compile-time k (SampleExtent<K>, K = 1 .. 26: the per-k instantiations), H = 64 k for every sample,
//   * uniform batches with a run-time k (SampleExtent<0>: the generic instantiation).
// Row bases are kept in units of k (one unit = 64 fine positions = 32 S0 rows = 8 S1 rows = 2 coarse rows), so the base of a
// sample in any row-indexed chain tensor is row0 * (rows per unit of that tensor).


#if defined(__CUDACC__)
#define T3_HD __host__ __device__ __forceinline__   // always inlined: the work objects must fold into the callers' index math
#else
#define T3_HD inline
#endif

namespace mlchest {
namespace chainrt {

// fine positions per extent unit and the rows of one unit in the chain's row-indexed tensors
struct ChainRows {
    static constexpr int kFine = 64;   // X0 / PS2 fine positions
    static constexpr int kS0 = 32;     // E / D / S0 rows (enc0 / G1 level)
    static constexpr int kS1 = 8;      // S1 / PS1 rows (K2 level)
    static constexpr int kC2 = 2;      // coarse rows of the bottleneck level (G2)
    static constexpr int kWin = 16;    // rows of one enc0 / dec2 window (S0 level)
};

// row base of entry e in a chain tensor with per_unit rows per extent unit.  Uniform work: e x sample_rows (the caller's rows of
// one sample: a compile-time constant, or the kernel-parameter operand at a run-time extent: the same IMAD.WIDE as a hand-written
// b * L0); table work: row0(e) x per_unit (64-bit)
template <class Work>
DEVICE_HOST constexpr size_t rows_of(const Work& w, int e, int per_unit, int sample_rows) {
    if constexpr (Work::kUniform) return size_t(e) * sample_rows;
    else return size_t(w.row0(e)) * size_t(per_unit);
}

// tile -> entry of a uniform pool: x / N at compile time, or the host's magic-number division (mag = ceil(2^32 / n), exact for
// x * n < 2^32) at run time (a '/' by a run-time count costs a ~20-instruction division sequence per call)
template <int N>
struct TileDiv {
    static constexpr bool kStatic = N > 0;
    unsigned mag = 0;   // read only when N == 0
    constexpr TileDiv() = default;
    T3_HD constexpr explicit TileDiv(unsigned m) : mag(m) {}
#if defined(__CUDACC__)
    __device__ __forceinline__ int operator()(int x) const {
        if constexpr (N > 0) return x / N;
        else return int(__umulhi(unsigned(x), mag));
    }
#endif
};

// token extent of one sample: k units (H = 64 k)
template <int K>
struct SampleExtent {
    static constexpr bool kStatic = K > 0;
    int k_rt = K;   // read only when K == 0
    constexpr SampleExtent() = default;
    T3_HD constexpr explicit SampleExtent(int k) : k_rt(K > 0 ? K : k) {}
    T3_HD constexpr int k() const { if constexpr (K > 0) return K; else return k_rt; }
    T3_HD constexpr int H() const { return ChainRows::kFine * k(); }
    T3_HD constexpr int rows(int per_unit) const { return per_unit * k(); }
};

// one entry of a work table: batch slot (input / output entry index), extent and the row base in extent units
struct WorkEntry {
    int slot;
    int k;
    int row0;
};

// uniform batch: entry e is slot e, every entry has the batch extent, row bases e * k
template <int K>
struct UniformWork {
    static constexpr bool kUniform = true;
    SampleExtent<K> ext;
    int n = 0;
    T3_HD constexpr UniformWork(SampleExtent<K> e, int count) : ext(e), n(count) {}
    T3_HD constexpr int size() const { return n; }
    T3_HD constexpr WorkEntry entry(int e) const { return WorkEntry{e, ext.k(), e * ext.k()}; }
    T3_HD constexpr int row0(int e) const { return e * ext.k(); }
    T3_HD constexpr SampleExtent<K> extent(int) const { return ext; }
};

// Pooled tile scheduler (PooledTileM form): the tiles of all entries in work order (entry e contributes tiles_of(extent_e)),
// CTA u takes the contiguous range [u * per, (u + 1) * per).  locate(t) maps a flat tile to its entry and the tile inside it.
template <class Work, class TilesOf>
struct TilePool {
    Work work;
    TilesOf tiles_of;   // extent -> tiles of one sample
    struct Loc {
        int entry;
        int tile;
    };
    T3_HD Loc locate(int t) const {
        if constexpr (Work::kUniform) {   // every entry has the same tile count
            const int n = tiles_of(work.extent(0));
            return Loc{t / n, t - (t / n) * n};
        }
        int e = 0;
        while (e + 1 < work.size()) {
            const int n = tiles_of(work.extent(e));
            if (t < n) break;
            t -= n;
            ++e;
        }
        return Loc{e, t};
    }
};

}  // namespace chainrt
}  // namespace mlchest


// ================================================================================================ launch configuration

// Host side of a chain launch: Driver configuration with the PDL and cluster attributes.

namespace mlchest {
namespace chainrt {

// grid x block, dynamic smem, PDL (programmatic stream serialization) and an optional cluster of cl CTAs
struct LaunchCfg {
    CUlaunchConfig cfg{};
    CUlaunchAttribute at[2]{};
    LaunchCfg(int grid, int threads, unsigned smem, cudaStream_t s, bool pdl, int cl = 1) {
        cfg.gridDimX = grid; cfg.gridDimY = 1; cfg.gridDimZ = 1;
        cfg.blockDimX = threads; cfg.blockDimY = 1; cfg.blockDimZ = 1;
        cfg.sharedMemBytes = smem;
        cfg.hStream = s;
        int na = 0;
        if (cl > 1) {
            at[na].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
            at[na].value.clusterDim.x = cl; at[na].value.clusterDim.y = 1; at[na].value.clusterDim.z = 1;
            ++na;
        }
        if (pdl) {
            at[na].id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
            at[na].value.programmaticStreamSerializationAllowed = 1;
            ++na;
        }
        cfg.attrs = at;
        cfg.numAttrs = na;
    }
    LaunchCfg(const LaunchCfg&) = delete;
    LaunchCfg& operator=(const LaunchCfg&) = delete;
};

}  // namespace chainrt
}  // namespace mlchest


// ================================================================================================ kernel families per translation unit
// The four kernel families are compiled in translation units of their own (ml_chest_model_{g12,g2,k78,g4}.cu: one CUDA module each,
// compiled in parallel; a change to one family recompiles one unit).  MLC_FAMILY selects the family whose host launchers (and so
// kernel instances) a unit defines: 0 none (the host chain, ml_chest_model.cu), MLC_FAM_G12 / G2 / K78 / G4; unset: every family.
#define MLC_FAM_G12 1
#define MLC_FAM_G2 2
#define MLC_FAM_K78 3
#define MLC_FAM_G4 4
#if defined(MLC_FAMILY)
#define MLC_LAUNCHES(f) (MLC_FAMILY == (f))
#else
#define MLC_LAUNCHES(f) 1
#endif

// ================================================================================================ execution resources
// Execution resources of the chain's CUDA context, queried at plan time (Chain::init), never compiled in:
//   * device_sm_count(): the SMs of the device;
//   * exec_sm_count():   the SMs the current context may run on = the device's, reduced by an MPS execution-affinity SM
//                        count (cuCtxCreate with CU_EXEC_AFFINITY_TYPE_SM_COUNT, CUDA_MPS_ACTIVE_THREAD_PERCENTAGE) and by the
//                        SM partition of a green context (cuCtxGetDevResource of the current context);
//   * the one-wave batch: the 2-CTA clusters of the G2 split-mode instance that are co-resident in that context (G12 / G2 / K78 run
//                        one cluster per entry): cuOccupancyMaxActiveClusters of that kernel (g2::one_wave_clusters), at most
//                        sms / 2.
// Every launch policy of the chain (one-wave batch, G4 grid and item budget, G12 / G2 geometry) is a function of these.
#if !defined(__CUDACC_RTC__)

namespace mlc {
// Query the current context's device, never the Runtime primary context.
inline int device_sm_count() {
    CUdevice d{};
    int v = 0;
    check(cuCtxGetDevice(&d), "cuCtxGetDevice");
    check(cuDeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, d), "cuDeviceGetAttribute(SM count)");
    return v;
}
// SMs of the current context (see above); a query the driver does not support for this context keeps the device count
inline int exec_sm_count() {
    int n = device_sm_count();
    CUexecAffinityParam ap{};
    const CUresult affinity = cuCtxGetExecAffinity(&ap, CU_EXEC_AFFINITY_TYPE_SM_COUNT);
    if (affinity != CUDA_SUCCESS && affinity != CUDA_ERROR_UNSUPPORTED_EXEC_AFFINITY && affinity != CUDA_ERROR_NOT_SUPPORTED)
        check(affinity, "cuCtxGetExecAffinity");
    if (affinity == CUDA_SUCCESS && ap.param.smCount.val > 0)
        n = std::min(n, int(ap.param.smCount.val));
    CUcontext c = nullptr;
    CUdevResource r{};
    check(cuCtxGetCurrent(&c), "cuCtxGetCurrent");
    const CUresult resource = cuCtxGetDevResource(c, &r, CU_DEV_RESOURCE_TYPE_SM);
    if (resource != CUDA_SUCCESS && resource != CUDA_ERROR_NOT_SUPPORTED)
        check(resource, "cuCtxGetDevResource");
    if (resource == CUDA_SUCCESS && r.sm.smCount > 0)
        n = std::min(n, int(r.sm.smCount));
    return std::max(n, 1);
}
}  // namespace mlc
#endif

// ================================================================================================ plan context, key mask
// Plan context and key-mask helpers shared by the chain kernels (G12 / G1, K2, G2, K78, G4):
//   Swin window padding is REPLICATE: padded row p of a sample with L rows reads row clamp(p, 0, L - 1).
//   Key mask: allocation key mask in every window attention.  Per sample b, PlanCtx::km[b] = {vlo, vhi}
//                = first / last valid row of the padded-H grid (full resolution; reliability > 0.5, zero over the model's own pad).
//                At a level with L = H >> sh rows a key at padded row p is valid iff lo <= clamp(p, 0, L - 1) <= hi with
//                lo = vlo >> sh, hi = vhi >> sh (= adaptive max pool of the full-res mask + tiny_swin replicate pad of the mask).
//                Applied AFTER the exp bit-trick (e *= 0/1; the clamped exp never yields 0), so a fully masked window gives
//                sum 0 -> max(sum, 6.2e-5) -> P = 0 (= PyTorch ExpApproxSoftmax weights*valid / clamp_min(sum, eps)).
namespace mlchest { namespace g4 { struct RaG4Desc; } }
namespace mlc {
// per-(instance, plan) context of one launch: passed BY VALUE as the last kernel parameter of every chain kernel (constant bank
// 0, fixed offset: no dependent load before the inactive-entry guard).  Owned by the caller (mlchest_plan::Chain).
struct PlanCtx {
    const int2* km = nullptr;                  // [C] {vlo, vhi} key mask of the plan's entries
    const unsigned* flags = nullptr;           // [C] entry flags (nonzero = active, active entries = prefix; null = all active)
    mlchest::g4::RaG4Desc* g4desc = nullptr;  // G4 work-list buffer of this (instance, plan) (written by the planner in G2, read by G4)
    int g4grid = 0;                            // G4 item budget: the G4 grid (#SMs), raised per launch when B needs more (item_budget)
    int g4items = 0;                           // items allocated in g4desc (host-side check of the budget; 0 = g4::kG4ItemsMin)
    int g4ctas = 0;                            // CTAs of the G4 launch (multi-wave chains: the pair-item target; 0 = no pair items)
    int g4half = 0;                            // multi-wave k > 6: the batch leaves a last round of <= half the CTAs (last-round halves)
    int g4wave = 0;                            // multi-wave chains: the G4 CTAs
};
// a multi-wave chain's batch within its G4 CTAs: no work list (no planner warp in G2): G4 CTA c runs entry c whole when active
// (g4ctas is set in multi-wave chains whose whole entry is one G4 item, 2k + 1 <= kWINM: k <= 12)
DEVICE_HOST inline bool selfplan(const PlanCtx& pc, int B) { return pc.g4ctas > 0 && B <= pc.g4ctas; }
#if !defined(__CUDACC_RTC__)
// Fixed storage per chain/context. A sealed cache never resolves symbols, sets attributes or grows.
// Bounds follow the production selectors, independent of B/capacity/SM count:
// g12::launch_one: 3 two-piece + 3 whole-entry + 1 full-104-row instance.
// g2::launch/launch_split: (7 k3 + 7 k6 + 3 k12 + 2 k26) whole/tail/wide + 1 split.
// k78::launch_m: 4 hot + 1 after-exchange + 3 multi-wave.
// g4::launch_segr_k/launch_wide_k: at most 5 G4Mode values for each of 4 G4_LIST entries.
constexpr size_t kG12FunctionBound = 7, kG2FunctionBound = 20, kK78FunctionBound = 8, kG4FunctionBound = 4 * 5;
constexpr size_t kChainFunctionBound = kG12FunctionBound + kG2FunctionBound + kK78FunctionBound + kG4FunctionBound;
constexpr size_t kFunctionCacheCapacity = 128;
static_assert(kFunctionCacheCapacity >= kChainFunctionBound, "all production-selected functions must fit at init");
struct HostCache {
    struct Function { const void* symbol = nullptr; CUfunction function = nullptr; unsigned smem = 0; };
    std::array<Function, kFunctionCacheCapacity> functions{};
    size_t count = 0;
    bool prepare_only = false;
    bool sealed = false;
    int sms = 0;                     // SM count the launch geometry plans for (0 = the context's; Chain::init)
    int bw = 0;                      // one-wave batch: co-resident 2-CTA clusters of the chain kernels (0 = sms / 2; Chain::init)
};
inline cudaError_t resolve_function(HostCache* hc, const void* symbol, unsigned smem, CUfunction& function) {
    HostCache::Function* entry = nullptr;
    if (hc) {
        for (size_t i = 0; i < hc->count; ++i) {
            if (hc->functions[i].symbol == symbol) { entry = &hc->functions[i]; break; }
        }
        if (entry && entry->smem >= smem) { function = entry->function; return cudaSuccess; }
        if (hc->sealed) return cudaErrorInvalidDeviceFunction;
        if (!entry && hc->count == hc->functions.size()) return cudaErrorMemoryAllocation;
    }
    CUfunction resolved = entry ? entry->function : nullptr;
    if (!resolved) {
        // The only Runtime execution bridge: resolve a compiled kernel in the current Driver context.
        cudaFunction_t runtime_function = nullptr;
        const cudaError_t error = cudaGetFuncBySymbol(&runtime_function, symbol);
        if (error != cudaSuccess) return error;
        resolved = runtime_function;
    }
    const CUresult result = cuFuncSetAttribute(resolved, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, int(smem));
    if (result != CUDA_SUCCESS) return to_runtime(result);
    if (hc) {
        if (!entry) entry = &hc->functions[hc->count++];
        *entry = HostCache::Function{symbol, resolved, smem};
    }
    function = resolved;
    return cudaSuccess;
}
template <class Kernel, class... Args>
inline cudaError_t launch_prepared(HostCache* hc, const CUlaunchConfig& config, Kernel kernel, Args... args) {
    CUfunction function = nullptr;
    const cudaError_t error = resolve_function(hc, reinterpret_cast<const void*>(kernel), config.sharedMemBytes, function);
    if (error != cudaSuccess || (hc && hc->prepare_only)) return error;
    void* parameters[] = {static_cast<void*>(&args)...};
    return to_runtime(cuLaunchKernelEx(&config, function, parameters, nullptr));
}
// SM count the launch geometry of a chain instance plans for: HostCache::sms (set by Chain::init from the context's execution
// resources, plan_res.cuh, or a smaller test count), else the current context's
inline int sm_count(const HostCache* hc = nullptr) { return hc && hc->sms > 0 ? hc->sms : exec_sm_count(); }
#endif
// the per-launch context handed down the host launchers (inside the public *Bufs structs)
struct LaunchCtx {
    PlanCtx pc{};
#if !defined(__CUDACC_RTC__)
    HostCache* hc = nullptr;
#else
    void* hc = nullptr;
#endif
};
#if defined(__CUDACC__)
__device__ __forceinline__ unsigned h2bits(__half2 h) { return mlbased_core::bitcast<unsigned>(h); }
__device__ __forceinline__ int clampi(int p, int L) { return p < 0 ? 0 : (p >= L ? L - 1 : p); }
// plan-context forms used by every chain kernel (the launch's PlanCtx)
__device__ __forceinline__ bool active(const PlanCtx& pc, int b, int) { return pc.flags == nullptr || __ldg(pc.flags + b) != 0u; }
__device__ __forceinline__ int2 lim(const PlanCtx& pc, int b, int sh, int) { const int2 v = __ldg(pc.km + b); return make_int2(v.x >> sh, v.y >> sh); }
__device__ __forceinline__ int2 ra_band(const PlanCtx& pc, int b, int H) {
    if (!active(pc, b, H)) return make_int2(0, 0);
    const int2 v = lim(pc, b, 0, H);
    return v.y < v.x ? make_int2(0, H) : make_int2(max(v.x - 1, 0), min(v.y + 2, H));
}
__device__ __forceinline__ float kv(int2 l, int p, int L) {
    const int r = clampi(p, L); return (r >= l.x && r <= l.y) ? 1.f : 0.f;
}
// m16n8k16 fragment key masks of one 16-key tile whose key 0 sits at padded row p0: lane keys c0, c0+1 (x) and c0+8, c0+9 (y)
__device__ __forceinline__ uint2 km16(int2 l, int p0, int L, int lane) {
    const int c0 = 2 * (lane & 3);
    return make_uint2(h2bits(__floats2half2_rn(kv(l, p0 + c0, L), kv(l, p0 + c0 + 1, L))),
                      h2bits(__floats2half2_rn(kv(l, p0 + c0 + 8, L), kv(l, p0 + c0 + 9, L))));
}
__device__ __forceinline__ unsigned hm(unsigned a, unsigned m) {
    return h2bits(__hmul2(mlbased_core::bitcast<__half2>(a), mlbased_core::bitcast<__half2>(m)));
}
// G4 work list of plan grid k into pc.g4desc (the planner warp of G2's CTA 0; defined in kernels/g4.cuh)
__device__ __noinline__ void g4_plan(PlanCtx pc, int k, int B);
// the wide list (B > short_max_b(k)), same warp
__device__ __noinline__ void g4_plan_wide(PlanCtx pc, int k, int B);
#endif
}  // namespace mlc

// ================================================================================================ target switches
// CUDA target feature switches of the chain kernels (one place for every target-dependent instruction).
//
// setmaxnreg (warpgroup register reallocation) is an arch- / family-specific feature: ptxas accepts it for sm_120a and sm_120f, but
// not for the baseline target sm_120 ("Instruction 'setmaxnreg.inc/dec' not supported on .target 'sm_120'").  nvcc 13.0 defines, in
// the device pass:
//   sm_120a: __CUDA_ARCH_SPECIFIC__ = 1200 and __CUDA_ARCH_FAMILY_SPECIFIC__ = 1200
//   sm_120f: __CUDA_ARCH_FAMILY_SPECIFIC__ = 1200
//   sm_120 : neither
// MLC_HAS_SETMAXNREG is 1 on the a / f targets, 0 on the baseline target and in the host pass.  Kernels whose register budget
// depends on setmaxnreg pick a layout that does not need it when it is 0 (kernels/g12.cuh: the 28-warp K2 engine).

#if defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
#define MLC_HAS_SETMAXNREG 1
#else
#define MLC_HAS_SETMAXNREG 0
#endif

// MLC_SETMAXNREG(inc | dec, N): setmaxnreg.<dir>.sync.aligned.u32 N on targets that have it, nothing otherwise.
#if MLC_HAS_SETMAXNREG
#define MLC_SETMAXNREG(dir, n) mlchest::chainrt::setmaxnreg_##dir<n>()
#else
#define MLC_SETMAXNREG(dir, n) do {} while (0)
#endif

// ================================================================================================ probes
// in-chain launch / PDL boundary probes of the chain kernels, compile-time switch CPROBE (default off; development builds only).
// Per chain instance i (< NI, counted per kernel slot and CTA index at entry), kernel slot k (0 G1 / G12, 1 K2 (H < 320), 2 G2,
// 3 K78, 4 G4) and CTA (< 160), %globaltimer (ns), lane 0 of every warp:
//   0 entry min   1 entry max   2 wait-call min   3 wait-call max   4 wait-return min   5 wait-return max
//   6 trigger min 7 exit min    8 exit max
// The host resets g (min slots ~0, max slots 0) and cnt (0) before the measured graph replay.
#ifdef CPROBE
namespace cprobe {
constexpr int NI = 4, NK = 5, NC = 160, NS = 11;   // + 9 / 10 (CPROBE_PB, K78 phase-B mark): phase mark min / max
__device__ unsigned long long g[NI][NK][NC][NS];
__device__ unsigned cnt[NK][NC];
__device__ __forceinline__ unsigned long long now() { return mlchest::chainrt::Clock::global_ns(); }
__device__ __forceinline__ int& inst_s() { __shared__ int s_inst; return s_inst; }   // this CTA's chain instance (set at entry)
__device__ __forceinline__ int inst(int) { return inst_s(); }
__device__ __forceinline__ void mk(int k, int s, int mx) {
    if ((threadIdx.x & 31) == 0 && blockIdx.x < NC) {
        const unsigned long long t = now();
        unsigned long long* p = &g[inst(k)][k][blockIdx.x][s];
        if (mx) atomicMax(p, t); else atomicMin(p, t);
    }
}
__device__ __forceinline__ void mk2(int k, int s) { mk(k, s, 0); mk(k, s + 1, 1); }
struct Scope {
    int k;
    __device__ __forceinline__ explicit Scope(int k_) : k(k_) {
        const unsigned long long t = now();
        if (threadIdx.x == 0) inst_s() = blockIdx.x < NC ? int(atomicAdd(&cnt[k][blockIdx.x], 1u) & (NI - 1)) : 0;
        __syncthreads();
        if ((threadIdx.x & 31) == 0 && blockIdx.x < NC) { const int i = inst(k); atomicMin(&g[i][k][blockIdx.x][0], t); atomicMax(&g[i][k][blockIdx.x][1], t); }
    }
    __device__ __forceinline__ ~Scope() { mk2(k, 7); }
};
}  // namespace cprobe
#define CPROBE_SCOPE(k) cprobe::Scope cprobe_scope_(k)
#define CPROBE_WCALL(k) cprobe::mk2((k), 2)
#define CPROBE_WRET(k) cprobe::mk2((k), 4)
#define CPROBE_TRIG(k) cprobe::mk((k), 6, 0)
#define CPROBE_PB(k) cprobe::mk2((k), 9)
#else
#define CPROBE_SCOPE(k) do {} while (0)
#define CPROBE_WCALL(k) do {} while (0)
#define CPROBE_WRET(k) do {} while (0)
#define CPROBE_TRIG(k) do {} while (0)
#define CPROBE_PB(k) do {} while (0)
#endif


// ================================================================================================ G4 work list

// G4 work list: (entry, window segment) items of the ACTIVE entries' bands only, made on the device every launch (the planner
// warp of G2's CTA 0), consumed by the fixed G4 grid (#SMs CTAs, independent of B,
// C and the active count): CTA c runs item c, or items c, c + grid, ... when C full-band entries need more items than CTAs.
//   * tiles: the windows of an entry (2 k per sample, a TilePool over the batch's work: segment id = entry * 2k + first window);
//     an item = segment id | n << 16 (B <= short_max_b) or | n << kG4SegBits (wide), n = windows of the item;
//   * size choice = a cost model on the item count c (per-item fixed cost against window count): min over the instance sizes whose items fit the budget of
//     0.43 (n + 1) + 0.012 (4 n + 22) - 3.3 [c <= budget / 2];
//   * adaptive budget: G4 records each item's start time and the first item's finish time (t1); the next launch's planner lowers its
//     budget to the items that started before t1 (the SMs actually free), and drops the cap after kAdaptProbe clean launches.
namespace mlchest {
namespace g4 {

constexpr int kG4ItemsMin = 128;
constexpr int kG4FastB = 64;
// largest batch whose items keep the short encoding (segment id = entry * 2k + start < 2^16): up to it G2's planner warp makes the list
// (plan_warp_ch above kG4FastB: one chain over a multi-wave batch); larger batches take the wide encoding (plan_warp_mc)
DEVICE_HOST constexpr int short_max_b(int k) { return 65535 / (2 * k); }
constexpr int kG4SegBits = 24;
// pair items (multi-wave chains, k <= kG4PairMaxK, whole-entry items): two adjacent whole active entries in one CTA item (2 (2k + 1)
// window warps fit the CTA's 27); item = entry id | n << 16 | kG4PairBit (short encoding only)
constexpr int kG4PairBit = 1 << 24;
constexpr int kG4PairMaxK = 6;
constexpr bool kAdapt = true;      // adaptive item budget
constexpr int kAdaptProbe = 32;    // clean launches before the cap is dropped
constexpr float kPlanBonus = 3.3f; // make_plan's early-start credit for item counts <= budget / 2

// device work-list buffer: header (n / nseg = item size / count of this launch; t1 = globaltimer of the first finished item of the
// last G4 (~0: consumed); cap / clean = adaptive budget state), the items seg[], then the item start times ts[]
struct RaG4Desc {
    int n, nseg, cap, clean;
    int pad0, pad1, pad2, pad3;
    unsigned long long t1, pad4;
    int seg[kG4ItemsMin];
};
inline constexpr size_t ts_offset(int items) { return sizeof(RaG4Desc) + sizeof(int) * size_t(items > kG4ItemsMin ? ((items + 1) & ~1) - kG4ItemsMin : 0); }
inline constexpr size_t desc_bytes(int items) { return ts_offset(items) + sizeof(unsigned long long) * size_t(items > kG4ItemsMin ? items : kG4ItemsMin); }

// work-list instances: (k, role, item sizes descending) -- the single-segment sizes the per-B dense plans pick for B = 1 .. 41,
// plus the ragged sizes; role 3 = the warp-specialised phase A
// (k 3 = F 192: whole entry 6 / halves / thirds / single windows)
// (k 12 ends with the whole entry 24: the multi-wave chains' whole-entry items, never picked by the cost model over a smaller size that fits)
#define G4_LIST(X) X(3, 0, 6, 3, 2, 1) X(6, 3, 12, 6, 4, 3, 2, 1) X(12, 3, 12, 9, 6, 3, 2, 1, 24) X(26, 3, 26, 22, 18, 13, 10, 4, 3, 2)
#if !defined(__CUDACC_RTC__)
// G4 grid / single-round item budget of a chain instance: the SMs it plans for (mlc::sm_count); the Chain stores it in
// mlc::PlanCtx::g4grid
inline int g4_grid_max(const mlc::HostCache* hc = nullptr) { return mlc::sm_count(hc); }
// planner item budget of plan grid k at batch B on a G4 grid of gmax CTAs: gmax, or B x the items of a full-band entry at the largest
// size when more (Chain::launch stores it in the launch's PlanCtx::g4grid)
inline int item_budget(int k, int B, int gmax) {
    int g = gmax;
#define G4_GCASE(kk, role, n0, ...) if (k == kk) g = std::max(gmax, B * ((2 * kk + n0 - 1) / n0));
    G4_LIST(G4_GCASE)
#undef G4_GCASE
    if (2 * k + 1 > 27 && 2 * B > gmax) g += gmax / 2 + 2;   // (half-entry items: the last round's halves add up to gmax / 2 + 2 items)
    return g;
}
// plan grids with a work-list instance
inline bool has_list_k(int k) {
    bool h = false;
#define G4_HCASE(kk, ...) h = h || k == kk;
    G4_LIST(G4_HCASE)
#undef G4_HCASE
    return h;
}
// largest supported capacity of plan grid k: the item encoding (segment ids b * 2k + start < 2^kG4SegBits; 322638 at k = 26), independent
// of the SM count (the work list is sized from C, list_items, and the G4 CTAs loop over the items)
inline int max_cap(int k) { return has_list_k(k) ? ((1 << kG4SegBits) - 1) / (2 * k) : 0; }
// work-list items (allocation) of plan grid k for batches B <= C on a G4 grid of gmax CTAs: the largest planner item budget
// item_budget(k, C, gmax), at least kG4ItemsMin, extended to fill the allocation's 512 B granule (headroom for the planner's tail cut
// at the allocation size of the budget alone: a larger list moves the later device allocations, measured +0.35 us at p1 B 40 / 41)
inline int list_items(int k, int C, int gmax) {
    const int n = std::max(kG4ItemsMin, item_budget(k, std::max(C, 1), gmax));
    const size_t cap = (desc_bytes(n) + 511) / 512 * 512;
    int m = n;
    while (desc_bytes(m + 2) <= cap) m += 2;
    return m;
}
#endif

// the window tiles of the batch's entries (uniform instance: 2 K windows per entry)
template <int K>
struct WindowTiles {
    DEVICE_HOST constexpr int operator()(chainrt::SampleExtent<K> e) const { return 2 * e.k(); }
};
template <int K>
using WindowPool = chainrt::TilePool<chainrt::UniformWork<K>, WindowTiles<K>>;
/**
 * Check whether fixed-size G4 items fit side by side inside one sample.
 * @param[in] count Number of items required to cover the band's windows.
 * @param[in] n Windows per item.
 * @param[in] K Sample extent in units of 64 output rows (2K windows).
 * @return True when the items can have disjoint output ownership; false otherwise.
 * @pre count >= 0, n > 0 and K > 0; production callers use G4_LIST sizes.
 */
T3_HD bool seg_items_fit(int count, int n, int K) { return count * n <= 2 * K; }
/**
 * Count fixed-size segments covering a clipped, half-open Y output band.
 * @param[in] bd Output row bounds, clipped to [0, 64K) before counting.
 * @param[in] n Windows per segment; zero requests no segments.
 * @param[in] K Positive sample extent in units of 64 output rows.
 * @param[out] alo First segment's window, or zero for an empty band.
 * @return Required segment count, or zero for an empty band or zero n.
 * @pre n >= 0; production planners use positive G4_LIST sizes and supported K.
 * @note Rebase a feasible tail run as a whole, not each item separately, to keep
 *       output ownership disjoint. Callers must reject !seg_items_fit(count, n, K);
 *       alo is an emission base only for feasible runs.
 */
T3_HD int seg_count_rt(int2 bd, int n, int K, int& alo) {
    const int lo = bd.x > 0 ? bd.x : 0, hi = bd.y < 64 * K ? bd.y : 64 * K;
    if (n == 0 || hi <= lo) { alo = 0; return 0; }
    alo = (lo >> 1) >> 4;
    const int count = (((hi - 1) >> 1 >> 4) - alo + n) / n;
    if (seg_items_fit(count, n, K) && alo > 2 * K - count * n) alo = 2 * K - count * n;
    return count;
}
#if defined(__CUDACC__)
#ifndef G4_DEV
#define G4_DEV __device__ __forceinline__
#endif
G4_DEV unsigned long long* item_ts(const mlc::PlanCtx& epc) {
    return reinterpret_cast<unsigned long long*>(reinterpret_cast<char*>(epc.g4desc) + ts_offset(epc.g4items > 0 ? epc.g4items : kG4ItemsMin));
}
G4_DEV unsigned long long timer_now() { return chainrt::Clock::global_ns(); }
// G4, thread 0 of a CTA: item c started at t0 (0: a multi-item CTA's later item, late by design, not counted) / finished now
G4_DEV void item_start(const mlc::PlanCtx& epc, int c, unsigned long long t0) {
    if (kAdapt) item_ts(epc)[c] = t0;
}
G4_DEV void item_end(RaG4Desc* d) {
    if (kAdapt) atomicMin(&d->t1, timer_now());   // (result unused: a reduction)
}
// planner warp: the last G4's record, loaded BEFORE the planner's griddepcontrol.wait (the chain's first launch is a plain launch
// after the previous chain, so its G4 is complete; the loads overlap the wait), then the item budget of this launch
struct AdaptPre { unsigned long long t1, ts[4]; int ns, cap, clean; };
G4_DEV AdaptPre adapt_pre(const mlc::PlanCtx& epc, const RaG4Desc* d) {
    AdaptPre a{};
    if (!kAdapt) return a;
    const int lane = threadIdx.x & 31;
    const unsigned long long* ts = item_ts(epc);   // (>= kG4ItemsMin = 128 entries allocated)
    a.t1 = __ldcg(&d->t1); a.ns = __ldcg(&d->nseg); a.cap = __ldcg(&d->cap); a.clean = __ldcg(&d->clean);
#pragma unroll
    for (int j = 0; j < 4; ++j) a.ts[j] = __ldcg(ts + lane + 32 * j);
    return a;
}
G4_DEV int adapt_budget(const mlc::PlanCtx& epc, RaG4Desc* d, const AdaptPre& a, int grid) {
    if (!kAdapt) return grid;
    const int lane = threadIdx.x & 31;
    int cap = a.cap, clean = a.clean;
    if (a.t1 != ~0ull && a.ns > 0) {   // a G4 ran since the last update
        int late = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) late += lane + 32 * j < a.ns && a.ts[j] > a.t1;
        for (int i = lane + 128; i < a.ns; i += 32) late += __ldcg(item_ts(epc) + i) > a.t1;   // (more than 128 items: rare)
#pragma unroll
        for (int o = 16; o; o >>= 1) late += __shfl_xor_sync(0xffffffffu, late, o);
        if (late > 0) { cap = max(1, a.ns - late); clean = 0; }
        else if (cap > 0 && ++clean >= kAdaptProbe) { cap = 0; clean = 0; }
        if (lane == 0) { d->cap = cap; d->clean = clean; }
    }
    if (lane == 0) d->t1 = ~0ull;   // (consumed; also arms a fresh, zeroed buffer)
    return cap > 0 && cap < grid ? cap : grid;
}
G4_DEV void plan_header(RaG4Desc* d, int n, int nseg) { d->n = n; d->nseg = nseg; }
// item size of the cost model: the best of NS whose item count fits the budget (counts summed over the warp)
template <int... NS>
G4_DEV int pick_size(const int (&cs)[sizeof...(NS)], const bool (&fits)[sizeof...(NS)], int bud, int grid) {
    constexpr int NSZ = sizeof...(NS);
    constexpr int ns[NSZ] = {NS...};
    int n = 0, c0 = 0;
    float best = 1e30f;
#pragma unroll
    for (int i = 0; i < NSZ; ++i) {
        int c = cs[i];
#pragma unroll
        for (int o = 16; o; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
        if (__any_sync(0xffffffffu, !fits[i])) continue;
        const float sc = 0.43f * float(ns[i] + 1) + 0.012f * float(4 * ns[i] + 22) - (2 * c <= bud ? kPlanBonus : 0.f);
        if (c <= bud && sc < best) { best = sc; n = ns[i]; }
        if (i == 0) c0 = c;
    }
    if (n == 0 && c0 <= grid) n = ns[0];   // adaptive budget below the largest size's item count: the fewest items
    if (n == 0) __trap();   // more items than the item budget even at the largest size: C above the supported capacity (host checks C)
    return n;
}
// B <= kG4FastB: one warp, 2 entries per lane; item = segment id | n << 16
template <int K, int... NS>
G4_DEV void plan_warp(const mlc::PlanCtx& epc, RaG4Desc* __restrict__ d, const int B, const int grid) {
    // the previous chain's G4 must be done before the plan is overwritten.  (No griddepcontrol.launch_dependents here: the planner warp
    // runs inside G2's CTA 0, whose own trigger point holds the successor's launch; an early trigger lets its pre-wait prefetch contend
    // with G2's weight stream)
    const AdaptPre ap = adapt_pre(epc, d);
    chainrt::Pdl::wait();
    const int lane = threadIdx.x & 31, H = 64 * K;
    const int2 none = make_int2(0, 0);
    const int2 bA = 2 * lane < B ? mlc::ra_band(epc, 2 * lane, H) : none, bB = 2 * lane + 1 < B ? mlc::ra_band(epc, 2 * lane + 1, H) : none;
    constexpr int NSZ = sizeof...(NS);
    constexpr int ns[NSZ] = {NS...};
    static_assert((2 * K) % ns[0] == 0, "largest size must always fit for the c0 fallback");
    const int bud = adapt_budget(epc, d, ap, grid);
    int n = 0, al, c0 = 0;
    float best = 1e30f;
#pragma unroll
    for (int i = 0; i < NSZ; ++i) {   // (counts and their reductions interleaved per size: the planner's original schedule)
        const int ca = seg_count_rt(bA, ns[i], K, al), cb = seg_count_rt(bB, ns[i], K, al);
        int c = ca + cb;
#pragma unroll
        for (int o = 16; o; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
        if (__any_sync(0xffffffffu, !seg_items_fit(ca, ns[i], K) || !seg_items_fit(cb, ns[i], K))) continue;
        const float sc = 0.43f * float(ns[i] + 1) + 0.012f * float(4 * ns[i] + 22) - (2 * c <= bud ? kPlanBonus : 0.f);
        if (c <= bud && sc < best) { best = sc; n = ns[i]; }
        if (i == 0) c0 = c;
    }
    if (n == 0 && c0 <= grid) n = ns[0];
    if (n == 0) __trap();
    int aa, ab;
    const int ca = seg_count_rt(bA, n, K, aa), cb = seg_count_rt(bB, n, K, ab), c = ca + cb;
    int inc = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += v; }
    const int ex = inc - c, b = 2 * lane;
    for (int r = 0; r < ca; ++r) d->seg[ex + r] = (b * (2 * K) + aa + r * n) | (n << 16);
    for (int r = 0; r < cb; ++r) d->seg[ex + ca + r] = ((b + 1) * (2 * K) + ab + r * n) | (n << 16);
    const int tot = __shfl_sync(0xffffffffu, inc, 31);
    for (int i = tot + lane; i < grid; i += 32) d->seg[i] = -1;
    if (lane == 0) plan_header(d, n, tot);
}
// kG4FastB < B <= short_max_b(K): the list of plan_warp (same adaptive budget, size choice and item encoding) by the same warp of
// G2's planner warp over chunks of 64 entries (2 per lane) with running totals: pass 1 sums the item counts of every size, pass 2 writes
// each chunk's items after the previous chunks' items.  G4 then reads a list two launches old, as at B <= kG4FastB (no separate planner
// launch: G4's pre-wait work can start while K78 still runs).
template <int K, int... NS>
G4_DEV void plan_warp_ch(const mlc::PlanCtx& epc, RaG4Desc* __restrict__ d, const int B, const int grid) {
    const AdaptPre ap = adapt_pre(epc, d);
    chainrt::Pdl::wait();
    const int lane = threadIdx.x & 31, H = 64 * K;
    const int2 none = make_int2(0, 0);
    constexpr int NSZ = sizeof...(NS);
    constexpr int ns[NSZ] = {NS...};
    static_assert((2 * K) % ns[0] == 0, "largest size must always fit for the c0 fallback");
    const int bud = adapt_budget(epc, d, ap, grid);
    int cs[NSZ], al;
    bool fits[NSZ];
#pragma unroll
    for (int i = 0; i < NSZ; ++i) { cs[i] = 0; fits[i] = true; }
    for (int b0 = 0; b0 < B; b0 += 64) {
        const int e = b0 + 2 * lane;
        const int2 bA = e < B ? mlc::ra_band(epc, e, H) : none, bB = e + 1 < B ? mlc::ra_band(epc, e + 1, H) : none;
#pragma unroll
        for (int i = 0; i < NSZ; ++i) {
            const int ca = seg_count_rt(bA, ns[i], K, al), cb = seg_count_rt(bB, ns[i], K, al);
            cs[i] += ca + cb;
            fits[i] = fits[i] && seg_items_fit(ca, ns[i], K) && seg_items_fit(cb, ns[i], K);
        }
    }
    int n = 0, c0 = 0;
    float best = 1e30f;
#pragma unroll
    for (int i = 0; i < NSZ; ++i) {
        int c = cs[i];
#pragma unroll
        for (int o = 16; o; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
        if (__any_sync(0xffffffffu, !fits[i])) continue;
        const float sc = 0.43f * float(ns[i] + 1) + 0.012f * float(4 * ns[i] + 22) - (2 * c <= bud ? kPlanBonus : 0.f);
        if (c <= bud && sc < best) { best = sc; n = ns[i]; }
        if (i == 0) c0 = c;
    }
    if (n == 0 && c0 <= grid) n = ns[0];
    if (ns[NSZ - 1] == 2 * K) n = 2 * K;   // whole-entry items (one CTA per entry: 2k window warps busy instead of k), multi-wave batches
    if (K <= kG4PairMaxK && ns[0] == 2 * K) n = 2 * K;   // (k <= kG4PairMaxK: whole entries / pairs, as G4's kG4Whole mode runs them)
    if (2 * K + 1 > 27 && ns[0] == K) n = K;              // (an entry above one item: half entries, as the kG4Whole instance runs them)
    if (n == 0) __trap();
    // pair items (k <= kG4PairMaxK, whole entries): as many pairs of adjacent whole entries (2 per lane) as the batch needs to fit the
    // G4 CTAs (items = max(CTAs, ceil(active / 2))), so a CTA runs one item where it would run two
    int np = 0;
    if (K <= kG4PairMaxK && n == 2 * K && epc.g4ctas > 0) {
        int tot = 0, pa = 0;
        for (int b0 = 0; b0 < B; b0 += 64) {
            const int e = b0 + 2 * lane;
            const int2 bA = e < B ? mlc::ra_band(epc, e, H) : none, bB = e + 1 < B ? mlc::ra_band(epc, e + 1, H) : none;
            const int ca = seg_count_rt(bA, n, K, al), cb = seg_count_rt(bB, n, K, al);
            tot += ca + cb;
            pa += int(ca == 1 && cb == 1);
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) { tot += __shfl_xor_sync(0xffffffffu, tot, o); pa += __shfl_xor_sync(0xffffffffu, pa, o); }
        np = min(pa, max(0, tot - epc.g4ctas));
    }
    // last-round halves (k > kG4PairMaxK, whole entries): when the whole items leave a last round of at most half the CTAs, the
    // last ones are split into two halves (n = k each), emitted at the end of the list: those CTAs then run whole + half instead of
    // whole + whole (the last round's makespan halves)
    // (entries split: nh entries, each into items of NH windows: the smallest instance size whose items fit the CTAs the whole items
    // leave in the last round, within the allocated list; else half the full item)
    constexpr int NWF = 2 * K + 1 <= 27 ? 2 * K : K, QI = 2 * K / NWF;
    int nh = 0, T = 0, NH = NWF / 2;
    if (K > kG4PairMaxK && n == NWF && epc.g4wave > 0 && epc.g4half) {
        for (int b0 = 0; b0 < B; b0 += 64) {
            const int e = b0 + 2 * lane;
            const int2 bA = e < B ? mlc::ra_band(epc, e, H) : none, bB = e + 1 < B ? mlc::ra_band(epc, e + 1, H) : none;
            T += seg_count_rt(bA, n, K, al) + seg_count_rt(bB, n, K, al);
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) T += __shfl_xor_sync(0xffffffffu, T, o);
        const int rem = T % epc.g4wave;
        nh = T > epc.g4wave && 2 * rem <= epc.g4wave ? (rem + QI - 1) / QI : 0;   // (entries)
        const int ti = T;   // (items)
        T /= QI;   // (entries)
        if (nh > 0) {   // (every item must fit the allocated list, PlanCtx::g4items: the whole items <= ti, a split entry's <= ceil(2k / NH))
            const int tw = QI * (T - nh), fr = epc.g4wave - tw % epc.g4wave, need = (nh * 2 * K + fr - 1) / fr;
            const int cap = epc.g4items > 0 ? epc.g4items : kG4ItemsMin;
#pragma unroll
            for (int i = 0; i < NSZ; ++i)
                if (ns[i] >= need && ns[i] < NH && ti + nh * ((2 * K + ns[i] - 1) / ns[i]) <= cap) NH = ns[i];
            if (NH != NWF / 2) {   // hard guard: the exact item count of this cut (the emission pass below, counting only); halves if over
                int tot = 0, wb = 0;
                bool fits_tail = true;
                for (int b0 = 0; b0 < B; b0 += 64) {
                    const int e = b0 + 2 * lane;
                    const int2 bA = e < B ? mlc::ra_band(epc, e, H) : none, bB = e + 1 < B ? mlc::ra_band(epc, e + 1, H) : none;
                    const int ca = seg_count_rt(bA, n, K, al), cb = seg_count_rt(bB, n, K, al), ea = ca > 0, eb = cb > 0;
                    int wi = ea + eb;
#pragma unroll
                    for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, wi, o); if (lane >= o) wi += v; }
                    const int wr = wb + wi - (ea + eb);
                    wb += __shfl_sync(0xffffffffu, wi, 31);
                    const bool sa = ea && wr >= T - nh, sb = eb && wr + ea >= T - nh;
                    const int na = sa ? seg_count_rt(bA, NH, K, al) : ca, nb = sb ? seg_count_rt(bB, NH, K, al) : cb;
                    tot += na + nb;
                    fits_tail = fits_tail && (!sa || seg_items_fit(na, NH, K)) && (!sb || seg_items_fit(nb, NH, K));
                }
#pragma unroll
                for (int o = 16; o; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
                if (tot > cap || __any_sync(0xffffffffu, !fits_tail)) NH = NWF / 2;
            }
        }
    }
    int base = 0, pbase = 0, wbase = 0;
    for (int b0 = 0; b0 < B; b0 += 64) {
        const int b = b0 + 2 * lane;
        const int2 bA = b < B ? mlc::ra_band(epc, b, H) : none, bB = b + 1 < B ? mlc::ra_band(epc, b + 1, H) : none;
        int aa, ab;
        const int ca = seg_count_rt(bA, n, K, aa), cb = seg_count_rt(bB, n, K, ab);
        const bool pq = np > 0 && ca == 1 && cb == 1;
        const unsigned pm = __ballot_sync(0xffffffffu, pq);
        const bool pp = pq && pbase + __popc(pm & ((1u << lane) - 1u)) < np;
        pbase += __popc(pm);
        // (halves: whole-item rank >= T - nh)
        const int ea = ca > 0, eb = cb > 0;
        int wi = ea + eb;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, wi, o); if (lane >= o) wi += v; }
        const int wr = wbase + wi - (ea + eb);
        wbase += __shfl_sync(0xffffffffu, wi, 31);
        int ha = 0, hb = 0;
        const bool sa = nh > 0 && ea && wr >= T - nh, sb = nh > 0 && eb && wr + ea >= T - nh;
        const int cha = sa ? seg_count_rt(bA, NH, K, ha) : 0, chb = sb ? seg_count_rt(bB, NH, K, hb) : 0;
        const int na = sa ? cha : ca, nb = sb ? chb : cb;
        const int c = pp ? 1 : na + nb;
        int inc = c;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += v; }
        const int ex = base + inc - c;
        if (pp) {
            d->seg[ex] = b | (n << 16) | kG4PairBit;
        } else {
            const int sza = sa ? NH : n, szb = sb ? NH : n, oa = sa ? ha : aa, ob = sb ? hb : ab;
            for (int r = 0; r < na; ++r) d->seg[ex + r] = (b * (2 * K) + oa + r * sza) | (sza << 16);
            for (int r = 0; r < nb; ++r) d->seg[ex + na + r] = ((b + 1) * (2 * K) + ob + r * szb) | (szb << 16);
        }
        base += __shfl_sync(0xffffffffu, inc, 31);
    }
    for (int i = base + lane; i < grid; i += 32) d->seg[i] = -1;
    if (lane == 0) plan_header(d, n, base);
}
// B > short_max_b(K): the same work list (same adaptive budget, size choice, entry-major item order; items | n << kG4SegBits) by
// the same warp of G2's planner warp over chunks of 64 entries (2 per lane) with running totals: pass 1 sums the item counts of every
// size, pass 2 writes the items of each chunk after the previous chunks' items.
template <int K, int... NS>
G4_DEV void plan_warp_mc(const mlc::PlanCtx& epc, RaG4Desc* __restrict__ d, const int B, const int grid) {
    const AdaptPre ap = adapt_pre(epc, d);
    chainrt::Pdl::wait();
    const int lane = threadIdx.x & 31, H = 64 * K;
    const int2 none = make_int2(0, 0);
    constexpr int NSZ = sizeof...(NS);
    constexpr int ns[NSZ] = {NS...};
    static_assert((2 * K) % ns[0] == 0, "largest size must always fit for the c0 fallback");
    int cs[NSZ], al;
    bool fits[NSZ];
#pragma unroll
    for (int i = 0; i < NSZ; ++i) { cs[i] = 0; fits[i] = true; }
    for (int b0 = 0; b0 < B; b0 += 64) {
        const int e = b0 + 2 * lane;
        const int2 bA = e < B ? mlc::ra_band(epc, e, H) : none, bB = e + 1 < B ? mlc::ra_band(epc, e + 1, H) : none;
#pragma unroll
        for (int i = 0; i < NSZ; ++i) {
            const int ca = seg_count_rt(bA, ns[i], K, al), cb = seg_count_rt(bB, ns[i], K, al);
            cs[i] += ca + cb;
            fits[i] = fits[i] && seg_items_fit(ca, ns[i], K) && seg_items_fit(cb, ns[i], K);
        }
    }
    const int bud = adapt_budget(epc, d, ap, grid);
    const int n = pick_size<NS...>(cs, fits, bud, grid);
    int base = 0;
    for (int b0 = 0; b0 < B; b0 += 64) {
        const int b = b0 + 2 * lane;
        const int2 bA = b < B ? mlc::ra_band(epc, b, H) : none, bB = b + 1 < B ? mlc::ra_band(epc, b + 1, H) : none;
        int aa, ab;
        const int ca = seg_count_rt(bA, n, K, aa), cb = seg_count_rt(bB, n, K, ab), c = ca + cb;
        int inc = c;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += v; }
        const int ex = base + inc - c;
        for (int r = 0; r < ca; ++r) d->seg[ex + r] = (b * (2 * K) + aa + r * n) | (n << kG4SegBits);
        for (int r = 0; r < cb; ++r) d->seg[ex + ca + r] = ((b + 1) * (2 * K) + ab + r * n) | (n << kG4SegBits);
        base += __shfl_sync(0xffffffffu, inc, 31);
    }
    for (int i = base + lane; i < grid; i += 32) d->seg[i] = -1;
    if (lane == 0) plan_header(d, n, base);
}
#endif  // __CUDACC__

}  // namespace g4
}  // namespace mlchest

#endif  // CUPHY_ML_CHEST_MODEL_CHAIN_CHAIN_COMMON_CUH
