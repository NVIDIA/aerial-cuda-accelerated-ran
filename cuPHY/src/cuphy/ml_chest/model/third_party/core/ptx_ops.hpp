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

#ifndef CUPHY_ML_CHEST_MODEL_CORE_PTX_OPS_HPP
#define CUPHY_ML_CHEST_MODEL_CORE_PTX_OPS_HPP

// ML ChEst extension of the vendored core (no upstream counterpart): the PTX wrappers of the chain kernels, the only place outside
// the upstream core headers that holds inline PTX.  Every wrapper is the exact instruction form a kernel used before (operand kinds,
// volatile, memory clobber), so moving a call site onto it leaves the generated code unchanged.
//   Pdl          programmatic dependent launch (griddepcontrol)
//   MBarrier     shared-memory mbarrier: init / expect_tx / arrive (+ count / state / remote) / wait / test / relaxed polls;
//                the completion object of every bulk copy and inter-warp hand-off
//   BulkCopy     cp.async.bulk (1D TMA): global -> smem (cluster / CTA destination form, multicast), smem -> peer smem, smem -> global
//   CpAsync      per-thread cp.async 16 B copies and their groups
//   NamedBarrier bar.sync / bar.arrive on a named barrier (immediate or register id)
//   Cluster      cluster rank, barrier.cluster phases, mapa
//   Dsmem        distributed-shared-memory peer accesses (st.async with complete_tx, plain ld / st)
//   GlobalLd     coherent / read-only global loads that bypass the compiler's caching assumptions
//   Clock        globaltimer
//   setmaxnreg   register reallocation between warp roles
//   numerics     approximate MUFU forms, saturating subtract, e4m3 conversions, m16n8k16 f32-accumulate MMA, ldmatrix .x4:
//                non-volatile, so the compiler schedules them like the arithmetic they replace
#include <cuda_fp16.h>

#include "common.hpp"
#include "mma.hpp"
#include "ml_ptx.h"

#include <cstdint>

namespace mlbased_core {
namespace ptx {

#if defined(__CUDACC__)
#define ML_PTX_DEV __device__ __forceinline__

ML_PTX_DEV unsigned saddr(const void* p) { return unsigned(__cvta_generic_to_shared(p)); }

// ------------------------------------------------------------------------------------------------ PDL
struct Pdl {
    static ML_PTX_DEV void wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
    static ML_PTX_DEV void trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
};

// ------------------------------------------------------------------------------------------------ mbarrier
struct MBarrier {
    using Word = unsigned long long;
    static ML_PTX_DEV void init(Word* b, unsigned count) { ml_mbarrier_init(b, count); }
    static ML_PTX_DEV void fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
    static ML_PTX_DEV void expect_tx(Word* b, unsigned bytes) { ml_mbarrier_arrive_expect_tx(b, bytes); }
    static ML_PTX_DEV void arrive(Word* b) { ml_mbarrier_arrive(b); }
    // release arrive with an explicit count (several logical arrivals per thread)
    static ML_PTX_DEV void arrive(Word* b, unsigned cnt) {
        asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0], %1;" ::"r"(saddr(b)), "r"(cnt) : "memory");
    }
    // release arrive returning the phase token (barrier over a warp group: wait on the token)
    static ML_PTX_DEV Word arrive_state(Word* b) {
        Word st;
        asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 %0, [%1];" : "=l"(st) : "r"(saddr(b)) : "memory");
        return st;
    }
    // arrive on the peer CTA's mbarrier (cluster address from Cluster::mapa)
    static ML_PTX_DEV void arrive_remote(unsigned cluster_addr) {
        asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(cluster_addr) : "memory");
    }
    static ML_PTX_DEV void wait(Word* b, unsigned parity) { ml_wait_mbarrier_parity(b, parity); }
    // the same with a suspend-time hint (ns): the warp sleeps in try_wait until the phase completes or the hint expires (fewer polling
    // iterations taking issue slots from the warps that work)
    template <unsigned NS>
    static ML_PTX_DEV void wait_sleep(Word* b, unsigned parity) {
        unsigned ok;
        do {
            asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%1], %2, %3;\nselp.b32 %0,1,0,p;\n}"
                         : "=r"(ok) : "r"(saddr(b)), "r"(parity), "n"(NS) : "memory");
        } while (!ok);
    }
    static ML_PTX_DEV bool test_parity(Word* b, unsigned par) {
        unsigned ok;
        asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.acquire.cta.shared::cta.b64 p, [%1], %2;\nselp.b32 %0,1,0,p;\n}"
                     : "=r"(ok) : "r"(saddr(b)), "r"(par) : "memory");
        return ok != 0;
    }
    static ML_PTX_DEV bool test_state(Word* b, Word st) {
        unsigned ok;
        asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.acquire.cta.shared::cta.b64 p, [%1], %2;\nselp.b32 %0,1,0,p;\n}"
                     : "=r"(ok) : "r"(saddr(b)), "l"(st) : "memory");
        return ok != 0;
    }
    // relaxed cluster-scope poll of a local barrier (an acquire.cluster poll invalidates L1 every iteration)
    static ML_PTX_DEV bool try_parity_relaxed_cluster(unsigned a, unsigned par) {
        unsigned ok;
        asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.relaxed.cluster.shared::cta.b64 p, [%1], %2;\nselp.b32 %0,1,0,p;\n}"
                     : "=r"(ok) : "r"(a), "r"(par) : "memory");
        return ok != 0;
    }
};

// ------------------------------------------------------------------------------------------------ bulk copies (1D TMA)
struct AsyncProxy {
    // Each generic-proxy reader / writer fences before signaling that a bulk copy may read or overwrite the region.
    static ML_PTX_DEV void fence_shared() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
};
struct BulkCopy {
    // global -> own smem, .shared::cluster destination form (the multicast-capable form)
    static ML_PTX_DEV void g2s(void* dst_smem, const void* src, unsigned bytes, MBarrier::Word* bar) {
        const unsigned d = saddr(dst_smem), b = saddr(bar);
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(d), "l"(src), "r"(bytes), "r"(b)
                     : "memory");
    }
    // the same with the .shared::cta destination: ptxas drops every setmaxnreg of a kernel holding a .shared::cluster-destination
    // bulk copy (measured, sm_120, CUDA 13.0), so the register-reallocating kernels use this form
    static ML_PTX_DEV void g2s_cta(void* dst_smem, const void* src, unsigned bytes, MBarrier::Word* bar) {
        const unsigned d = saddr(dst_smem), b = saddr(bar);
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(d), "l"(src), "r"(bytes), "r"(b)
                     : "memory");
    }
    // global -> the same smem offset of every CTA in ctamask, each completing on its own mbarrier at bar's offset
    static ML_PTX_DEV void g2s_multicast(unsigned d, const void* src, unsigned bytes, unsigned b, uint16_t ctamask) {
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;" ::"r"(d), "l"(src),
                     "r"(bytes), "r"(b), "h"(ctamask)
                     : "memory");
    }
    // own smem -> peer smem (cluster addresses of the destination and of the peer's mbarrier)
    static ML_PTX_DEV void s2peer(unsigned dst_cluster, const void* src_smem, unsigned bytes, unsigned bar_cluster) {
        asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst_cluster),
                     "r"(saddr(src_smem)), "r"(bytes), "r"(bar_cluster)
                     : "memory");
    }
    // own smem -> global (bulk group)
    static ML_PTX_DEV void s2g(void* g, const void* s, unsigned bytes) {
        asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(g), "r"(saddr(s)), "r"(bytes) : "memory");
    }
    static ML_PTX_DEV void prefetch_l2(const void* p, unsigned bytes) {
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
    }
};

// ------------------------------------------------------------------------------------------------ cp.async (16 B per thread)
struct CpAsync {
    static ML_PTX_DEV void cg16(unsigned dst, const void* src) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
    }
    static ML_PTX_DEV void ca16(unsigned dst, const void* src) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
    }
    static ML_PTX_DEV void commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
    static ML_PTX_DEV void wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }
    static ML_PTX_DEV void wait_group0() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
    static ML_PTX_DEV void prefetch_l1(const void* p) { asm volatile("prefetch.global.L1 [%0];" ::"l"(p)); }
};

// ------------------------------------------------------------------------------------------------ named barriers
struct NamedBarrier {
    template <int Id, int N>
    static ML_PTX_DEV void sync() { asm volatile("bar.sync %0, %1;" ::"n"(Id), "n"(N) : "memory"); }
    template <int N>
    static ML_PTX_DEV void sync(int id) { asm volatile("bar.sync %0, %1;" ::"r"(id), "n"(N) : "memory"); }
    static ML_PTX_DEV void sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
    template <int Id, int N>
    static ML_PTX_DEV void arrive() { asm volatile("bar.arrive %0, %1;" ::"n"(Id), "n"(N) : "memory"); }
};

// ------------------------------------------------------------------------------------------------ clusters / DSMEM
struct Cluster {
    static ML_PTX_DEV unsigned rank() { unsigned r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
    // shared::cluster address of the same smem offset in CTA `rank`
    static ML_PTX_DEV unsigned mapa(unsigned a, unsigned rank) {
        unsigned r;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
        return r;
    }
    static ML_PTX_DEV unsigned mapa(const void* p, unsigned rank) { return mapa(saddr(p), rank); }
    static ML_PTX_DEV void arrive_relaxed_aligned() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
    static ML_PTX_DEV void arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed;" ::: "memory"); }
    static ML_PTX_DEV void wait_aligned() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
    static ML_PTX_DEV void wait() { asm volatile("barrier.cluster.wait;" ::: "memory"); }   // convergent warps only
    static ML_PTX_DEV void wait_acquire_aligned() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
    static ML_PTX_DEV void fence_acq_rel() { asm volatile("fence.acq_rel.cluster;" ::: "memory"); }
};
struct Dsmem {
    // 16 / 8 B store into the peer's smem completing (complete_tx) on the peer's mbarrier: no release fence (a cluster barrier
    // .release would wait for every outstanding global store of the thread)
    static ML_PTX_DEV void st_async(unsigned a, const uint4& v, unsigned rbar) {
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(a), "r"(v.x), "r"(v.y),
                     "r"(v.z), "r"(v.w), "r"(rbar)
                     : "memory");
    }
    static ML_PTX_DEV void st_async(unsigned a, const uint2& v, unsigned rbar) {
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];" ::"r"(a), "r"(v.x), "r"(v.y), "r"(rbar)
                     : "memory");
    }
    static ML_PTX_DEV void st(unsigned a, const uint4& v) {
        asm volatile("st.shared::cluster.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
    }
    static ML_PTX_DEV uint4 ld(unsigned a) {
        uint4 v;
        asm volatile("ld.shared::cluster.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
        return v;
    }
};

// the CTA's peer in a 2-CTA cluster as a view of the same-layout smem: st.async exchanges completing on the peer's mbarrier
struct PeerSmem {
    unsigned peer;
    ML_PTX_DEV static unsigned rank() { return Cluster::rank(); }
    ML_PTX_DEV static void arrive() { Cluster::arrive_relaxed(); }
    ML_PTX_DEV static void wait() { Cluster::wait(); }   // only convergent (whole warps)
    // generic smem writes -> async-proxy reads (st.async / bulk copies of them)
    ML_PTX_DEV static void fence_async() { AsyncProxy::fence_shared(); }
    ML_PTX_DEV unsigned map(const void* local_equiv) const { return Cluster::mapa(local_equiv, peer); }
    // st.async exchange: nbytes (multiple of 16) from my smem src -> the peer's smem at the same-layout dst (local-equivalent address),
    // completing on the peer's mbarrier; executed by threads t0 .. t0 + nthr - 1
    ML_PTX_DEV void st_async(const unsigned char* src, unsigned char* dst_local_equiv, int nbytes, unsigned long long* bar_local_equiv,
                                             int t, int nthr) const {
        const unsigned d0 = map(dst_local_equiv), b = map(bar_local_equiv);
        for (int i = t; i < nbytes / 16; i += nthr) {
            const uint4 v = *reinterpret_cast<const uint4*>(src + i * 16);
            Dsmem::st_async(d0 + i * 16, v, b);
        }
    }
};

// ------------------------------------------------------------------------------------------------ global loads
struct GlobalLd {
    // coherent (no read-only / L1 assumption) loads of data a PDL predecessor wrote; _o: ordered (memory clobber)
    static ML_PTX_DEV unsigned u32_o(const void* p) {
        unsigned v;
        asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
        return v;
    }
    static ML_PTX_DEV unsigned u32_g(const void* p) {   // global-window address operand
        unsigned v;
        asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(__cvta_generic_to_global(p)));
        return v;
    }
    static ML_PTX_DEV uint4 v4_o(const void* p) {
        uint4 v;
        asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
        return v;
    }
    static ML_PTX_DEV uint4 v4(const void* p) {
        uint4 v;
        asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
        return v;
    }
    static ML_PTX_DEV uint4 v4_g(const void* p) {
        uint4 v;
        asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(__cvta_generic_to_global(p)));
        return v;
    }
    static ML_PTX_DEV uint4 nc_v4(const void* p) {
        uint4 v;
        asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
        return v;
    }
    static ML_PTX_DEV uint2 nc_v2(const void* p) {
        uint2 v;
        asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
        return v;
    }
    // host-mapped / cross-device flags
    static ML_PTX_DEV unsigned acquire_sys(const void* p) {
        unsigned v;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
        return v;
    }
    static ML_PTX_DEV unsigned acquire_gpu(const void* p) {
        unsigned v;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
        return v;
    }
    static ML_PTX_DEV void release_sys(void* p, unsigned v) { asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory"); }
    static ML_PTX_DEV void release_gpu(void* p, unsigned v) { asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory"); }
    static ML_PTX_DEV void fence_acq_rel_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
};


struct Clock {
    static ML_PTX_DEV unsigned long long global_ns() {
        unsigned long long t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        return t;
    }
};

// register reallocation between warp roles (warpgroup-uniform)
template <int N>
ML_PTX_DEV void setmaxnreg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(N) : "memory"); }
template <int N>
ML_PTX_DEV void setmaxnreg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(N) : "memory"); }

// ------------------------------------------------------------------------------------------------ numerics

ML_PTX_DEV float sqrt_approx(float x) { float y; asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
ML_PTX_DEV float rcp_approx(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
ML_PTX_DEV float tanh_approx(float x) { float y; asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
// tanh.approx.f16x2 on a packed half2
ML_PTX_DEV uint32_t tanh_approx_h2(uint32_t x) { uint32_t y; asm("tanh.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x)); return y; }
// a - b saturated to [0, 1]
ML_PTX_DEV float sub_sat(float a, float b) { float r; asm("sub.rn.sat.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }

// e4m3 pairs: RN, satfinite.  The low byte holds the second operand of the f32 form (PTX operand order: hi, lo).
ML_PTX_DEV uint16_t e4m3x2_from_f32(float hi, float lo) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
    return r;
}
ML_PTX_DEV uint16_t e4m3x2_from_h2(uint32_t h2) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(h2));
    return r;
}
ML_PTX_DEV uint32_t h2_from_e4m3x2(uint16_t q) {
    uint32_t h;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(q));
    return h;
}
// m16n8k16 f16 x f16 -> f32 accumulate in place (A as four registers: rows of an ldmatrix fragment)
ML_PTX_DEV void hmma_f32(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// ldmatrix.x4 at a 32-bit shared address into a 4-register A fragment (any MMAMatrixA layout of 16 x 16 B rows)
template <class Frag>
ML_PTX_DEV Frag ldmatrix_x4(unsigned addr) {
    Frag a;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a.reg[0][0]), "=r"(a.reg[0][1]), "=r"(a.reg[0][2]), "=r"(a.reg[0][3])
                 : "r"(addr));
    return a;
}
#endif  // __CUDACC__
// load forms of GlobalLd as TensorView::load_with operations (host: plain loads, for host-compiled views)
struct LdCoherentU32 {   // a PDL predecessor's output (ld.global, global-window operand)
    DEVICE_HOST unsigned operator()(const void* p) const {
#if defined(__CUDA_ARCH__)
        return GlobalLd::u32_g(p);
#else
        return *static_cast<const unsigned*>(p);
#endif
    }
};
struct LdCoherentV4 {
    DEVICE_HOST uint4 operator()(const void* p) const {
#if defined(__CUDA_ARCH__)
        return GlobalLd::v4(p);
#else
        return *static_cast<const uint4*>(p);
#endif
    }
};
struct LdNcV2 {
    DEVICE_HOST uint2 operator()(const void* p) const {
#if defined(__CUDA_ARCH__)
        return GlobalLd::nc_v2(p);
#else
        return *static_cast<const uint2*>(p);
#endif
    }
};
}  // namespace ptx
}  // namespace mlbased_core

#endif  // CUPHY_ML_CHEST_MODEL_CORE_PTX_OPS_HPP
