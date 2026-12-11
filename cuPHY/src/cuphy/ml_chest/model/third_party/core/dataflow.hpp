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

#ifndef CUPHY_ML_CHEST_MODEL_CORE_DATAFLOW_HPP
#define CUPHY_ML_CHEST_MODEL_CORE_DATAFLOW_HPP

// ML ChEst extension of the vendored core: the dataflow classes the upstream core has no counterpart for (each with the reason).
//   SmemArena / SmemRegion   dynamic shared memory (> 48 KB, set per kernel) as regions at compile-time offsets built with
//                            SmemAfter / SmemRowsAfter / SmemMaxEnd; overlapping regions are the phases of a kernel that reuse the
//                            same bytes (upstream layers declare static __shared__ arrays: 48 KB at most, no phase overlap)
//   SmemObject<T>            a parameter struct staged whole into smem by one bulk copy (constants read through its members' views)
//   MBarrierSet<N>           mbarriers with expect_tx / complete_tx accounting (upstream: the ml_ptx.h mbarrier wrappers + the conv1d_1x1 TMA
//                            weight pipeline, extended with 1D bulk copies of packed blocks, counted arrivals and cluster (DSMEM)
//                            barrier addresses)
//   SharedParamBuffer<PB>    the smem image of a ParamBuffer staged by one bulk copy, read through its ParamSharedView
//   async copies             global -> smem 1D bulk copies (TMA) completing on an mbarrier (.shared::cluster and .shared::cta
//                            destination forms: ptxas drops setmaxnreg next to the former), smem rows / row elements -> the peer
//                            CTA's smem (DSMEM bulk copy / st.async per element or per thread), byte ranges of a packed stream
//                            into shared rows, per-thread cp.async of a parameter struct / of row elements
//                            (upstream: copy_gtos = per-thread cp.async of tile views, no TMA, no DSMEM, no structs or row-major rows)
#include "common.hpp"
#include "mma.hpp"
#include "native_view.hpp"
#include "param_buffer.hpp"
#include "ptx_ops.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace mlbased_core {

namespace detail {
template <size_t Bytes>
inline constexpr unsigned transfer_bytes_v = [] {
    static_assert(Bytes <= std::numeric_limits<unsigned>::max(), "bulk copy byte count exceeds PTX range");
    return static_cast<unsigned>(Bytes);
}();
} // namespace detail

// ================================================================================================ shared-memory arena
struct SmemArena {
    unsigned char* base;   // generic address of dynamic smem byte 0
#if defined(__CUDACC__)
    __device__ __forceinline__ static SmemArena dynamic() {
        extern __shared__ __align__(128) unsigned char ml_dynamic_smem[];
        return SmemArena{ml_dynamic_smem};
    }
#endif
    template <class Region, class... A>
    DEVICE_HOST typename Region::View get(A... a) const { return Region::make(base, a...); }
};

// a region of Bytes bytes of the arena at compile-time byte offset Off seen through View (constructed from the region's generic
// address and the extra arguments of SmemArena::get)
// the region's address, converting to the pointer type of the view's constructor (core views take const uint* / uint*)
struct ViewPtr {
    void* p;
    template <class T>
    DEVICE_HOST operator T*() const { return static_cast<T*>(p); }
};
template <size_t Off, class ViewT, size_t Bytes = 0>
struct SmemRegion {
    using View = ViewT;
    static constexpr size_t kOffset = Off, kBytes = Bytes, kEnd = Off + Bytes;
    template <class... A>
    DEVICE_HOST static View make(unsigned char* base, A... a) { return View(ViewPtr{base + Off}, a...); }
};
// layout builders: the next region after Prev (aligned), the end of the later of two regions (phases overlapping the same bytes)
template <class Prev, class ViewT, size_t Bytes, size_t Align = 16>
using SmemAfter = SmemRegion<(Prev::kEnd + Align - 1) / Align * Align, ViewT, Bytes>;
// the next region of `rows` rows of a compile-time-pitch row view (RowMappedView / GlobalRows layout)
template <class Prev, class RowView, int Rows, size_t Align = 16>
using SmemRowsAfter = SmemAfter<Prev, RowView, size_t(Rows) * RowView::kPitchBytes, Align>;
template <class A, class B>
struct SmemMaxEnd {
    static constexpr size_t kEnd = A::kEnd > B::kEnd ? A::kEnd : B::kEnd;
};

// one object of type T in shared memory
template <class T>
struct SmemObject {
    T* p;
    DEVICE_HOST explicit SmemObject(void* at) : p(static_cast<T*>(at)) {}
    DEVICE_HOST T& operator*() const { return *p; }
    DEVICE_HOST T* operator->() const { return p; }
};

// ================================================================================================ mbarriers
template <int N>
struct MBarrierSet {
    using Word = unsigned long long;
    Word* b;
    DEVICE_HOST explicit MBarrierSet(void* at) : b(static_cast<Word*>(at)) {}
    DEVICE_HOST static constexpr size_t size() { return sizeof(Word) * N; }
#if defined(__CUDACC__)
    __device__ __forceinline__ Word* word(int i) const { return b + i; }
    __device__ __forceinline__ void init(int i, unsigned count) const { ptx::MBarrier::init(b + i, count); }
    __device__ __forceinline__ static void fence_init() { ptx::MBarrier::fence_init(); }
    // arrive + expect_tx: one arrival that also announces bytes of async copies completing on barrier i
    __device__ __forceinline__ void expect_tx(int i, unsigned bytes) const { ptx::MBarrier::expect_tx(b + i, bytes); }
    __device__ __forceinline__ void arrive(int i) const { ptx::MBarrier::arrive(b + i); }
    __device__ __forceinline__ void arrive(int i, unsigned count) const { ptx::MBarrier::arrive(b + i, count); }   // count arrivals
    __device__ __forceinline__ void wait(int i, unsigned parity = 0) const { ptx::MBarrier::wait(b + i, parity); }
    template <unsigned NS>
    __device__ __forceinline__ void wait_sleep(int i, unsigned parity = 0) const { ptx::MBarrier::wait_sleep<NS>(b + i, parity); }
    // cluster address of barrier i in the CTA of cluster rank `rank`
    __device__ __forceinline__ unsigned cluster_addr(int i, unsigned rank) const { return ptx::Cluster::mapa(b + i, rank); }
#endif
};

// ================================================================================================ parameters
// shared-memory image of a ParamBuffer (weights staged per CTA): the ParamSharedView of the same extents reads it
template <class PB>
struct SharedParamBuffer;
template <DType T, MatrixLayout L, int... SIZE>
struct SharedParamBuffer<ParamBuffer<T, L, SIZE...>> {
    using Source = ParamBuffer<T, L, SIZE...>;
    const uint* p;
    DEVICE_HOST explicit SharedParamBuffer(void* at) : p(static_cast<const uint*>(at)) {}
    DEVICE_HOST static constexpr size_t size() { return Source::size(); }
    DEVICE_HOST auto get_view_rd() const { return ParamSharedView<T, L, SIZE...>(p); }
    // the same read at the caller's warp lane (ParamLaneView: relaxed 16 B shared loads, no %laneid read), as ParamBuffer::get_view_shared
    DEVICE_HOST auto get_view(int lane) const { return ParamLaneView<ParamSharedView<T, L, SIZE...>>(get_view_rd(), lane); }
    DEVICE_HOST auto get_view_shared(int lane) const { return get_view(lane); }
    DEVICE_HOST void* data() const { return const_cast<uint*>(p); }
};

// ================================================================================================ async copies
#if defined(__CUDACC__)
// global object -> the same-typed object in shared memory, one bulk copy completing on barrier i (arrive + expect_tx by the caller
// thread)
template <class T, int N>
__device__ __forceinline__ void copy_async(const SmemObject<T>& dst, const T& src, const MBarrierSet<N>& bars, int i) {
    constexpr unsigned kBytes = detail::transfer_bytes_v<sizeof(T)>;
    bars.expect_tx(i, kBytes);
    ptx::BulkCopy::g2s(dst.p, &src, kBytes, bars.word(i));
}
// global ParamBuffer -> its shared-memory image, one bulk copy completing on barrier i
template <class PB, int N>
__device__ __forceinline__ void copy_async(const SharedParamBuffer<PB>& dst, const PB& src, const MBarrierSet<N>& bars, int i) {
    constexpr unsigned kBytes = detail::transfer_bytes_v<PB::size()>;
    bars.expect_tx(i, kBytes);
    ptx::BulkCopy::g2s(dst.data(), src.data(), kBytes, bars.word(i));
}
// the same with the .shared::cta destination form (ptxas drops every setmaxnreg of a kernel holding a .shared::cluster-destination
// bulk copy: the register-reallocating kernels use this one)
template <class T, int N>
__device__ __forceinline__ void copy_async_cta(const SmemObject<T>& dst, const T& src, const MBarrierSet<N>& bars, int i) {
    constexpr unsigned kBytes = detail::transfer_bytes_v<sizeof(T)>;
    bars.expect_tx(i, kBytes);
    ptx::BulkCopy::g2s_cta(dst.p, &src, kBytes, bars.word(i));
}
template <class PB, int N>
__device__ __forceinline__ void copy_async_cta(const SharedParamBuffer<PB>& dst, const PB& src, const MBarrierSet<N>& bars, int i) {
    constexpr unsigned kBytes = detail::transfer_bytes_v<PB::size()>;
    bars.expect_tx(i, kBytes);
    ptx::BulkCopy::g2s_cta(dst.data(), src.data(), kBytes, bars.word(i));
}
// the same without the arrival: the caller posts one arrive + expect_tx for several copies completing on barrier i
template <class Dst, class Src, int N>
__device__ __forceinline__ void copy_async_nx(const Dst& dst, const Src& src, const MBarrierSet<N>& bars, int i) {
    ptx::BulkCopy::g2s(&*dst, &src, detail::transfer_bytes_v<sizeof(Src)>, bars.word(i));
}
template <class PB, int N>
__device__ __forceinline__ void copy_async_nx(const SharedParamBuffer<PB>& dst, const PB& src, const MBarrierSet<N>& bars, int i) {
    ptx::BulkCopy::g2s(dst.data(), src.data(), detail::transfer_bytes_v<PB::size()>, bars.word(i));
}
// global object -> its smem copy by per-thread 16 B cp.async (L1-allocating; threads t0, t0 + nth, ... of the copy; the caller
// commits / waits the group)
template <class T>
__device__ __forceinline__ void copy_cp16(const SmemObject<T>& dst, const T& src, int t0, int nth) {
    static_assert(sizeof(T) % 16 == 0, "16 B chunks");
    static_assert(sizeof(T) <= std::numeric_limits<int>::max(), "cp.async byte offsets exceed signed range");
    constexpr int kChunks = static_cast<int>(sizeof(T) / 16);
    const unsigned char* s = static_cast<const unsigned char*>(static_cast<const void*>(&src));
    unsigned char* d = static_cast<unsigned char*>(static_cast<void*>(dst.p));
    for (int i = t0; i < kChunks; i += nth) ptx::CpAsync::ca16(_shared_addr_u32(d + 16 * i), s + 16 * i);
}
// the same L2-only (cp.async.cg: blocks read once per CTA)
template <class T>
__device__ __forceinline__ void copy_cg16(const SmemObject<T>& dst, const T& src, int t0, int nth) {
    static_assert(sizeof(T) % 16 == 0, "16 B chunks");
    static_assert(sizeof(T) <= std::numeric_limits<int>::max(), "cp.async byte offsets exceed signed range");
    constexpr int kChunks = static_cast<int>(sizeof(T) / 16);
    const unsigned char* s = static_cast<const unsigned char*>(static_cast<const void*>(&src));
    const unsigned d = _shared_addr_u32(dst.p);   // (32-bit shared offsets: no generic pointer arithmetic per chunk)
    for (int i = t0; i < kChunks; i += nth) ptx::CpAsync::cg16(d + 16 * i, s + 16 * i);
}
// bytes [0, nbytes) of global src -> shared row view v from (srow, col) on, one bulk copy (.shared::cta destination) completing on
// barrier i; no arrival (the caller's expect_tx covers it): byte ranges of a packed stream without a typed source (weight rings)
template <class RowView, int N>
__device__ __forceinline__ void copy_bytes_async_nx(const RowView& v, int srow, int col, const void* src, unsigned nbytes, const MBarrierSet<N>& bars, int i) {
    ptx::BulkCopy::g2s_cta(v.rows + v.offset(srow, col), src, nbytes, bars.word(i));
}
// 16 B at (srow, col) of a global row view, coherent load (plain ld.global: a PDL predecessor's output, ordered after
// griddepcontrol.wait, never hoisted like .nc)
template <class RowView>
__device__ __forceinline__ uint4 load_coherent16(const RowView& v, int srow, int col) {
    return ptx::GlobalLd::v4_g(v.rows + v.offset(srow, col));
}
// 16 B at (srow, col) of a shared-memory row view <- global address src (L2 only, cp.async)
template <class RowView>
__device__ __forceinline__ void copy_cp16_rows(const RowView& v, int srow, int col, const void* src) {
    ptx::CpAsync::cg16(_shared_addr_u32(v.rows + v.offset(srow, col)), src);
}
// elements at (srow, col) of a shared-memory row view -> the same place in the smem of cluster CTA `peer` (st.async, completing on the
// peer's barrier i; 8 / 16 B values)
template <class RowView, class U, int N>
__device__ __forceinline__ void store_async_to_peer(const RowView& v, int srow, int col, const U& value, unsigned peer, const MBarrierSet<N>& bars, int i) {
    ptx::Dsmem::st_async(ptx::Cluster::mapa(v.rows + v.offset(srow, col), peer), value, bars.cluster_addr(i, peer));
}
// nbytes (multiple of 16) from stored row srow of shared row view src -> stored row drow of the same-layout row view dst in the smem
// of cluster CTA `peer`, as 16 B st.async by threads t, t + nthr, ... (the exchanging warps share the copy, no async-proxy fence),
// completing on the peer's barrier i
template <class SrcView, class DstView, int N>
__device__ __forceinline__ void store_rows_async_to_peer(const SrcView& src, int srow, const DstView& dst, int drow, int nbytes, unsigned peer,
                                                         const MBarrierSet<N>& bars, int i, int t, int nthr) {
    const unsigned d0 = ptx::Cluster::mapa(dst.data(drow), peer), b = bars.cluster_addr(i, peer);
    const unsigned char* s = src.data(srow);
#pragma unroll 1
    for (int k = t; k < nbytes / 16; k += nthr) {
        uint4 value;
        ::memcpy(&value, s + k * 16, sizeof(value));
        ptx::Dsmem::st_async(d0 + k * 16, value, b);
    }
}
// stored rows [srow0, srow0 + nrows) of a shared-memory row view -> the same place in the smem of cluster CTA `peer`, completing
// on the peer's barrier i (one DSMEM bulk copy; the caller's generic-proxy writes of the rows are fenced to the async proxy first)
template <class RowView, int N>
__device__ __forceinline__ void copy_rows_to_peer(const RowView& v, int srow0, int nrows, unsigned peer, const MBarrierSet<N>& bars, int i) {
    const unsigned char* src = v.data(srow0);
    ptx::AsyncProxy::fence_shared();
    const unsigned dst = ptx::Cluster::mapa(src, peer), bar = bars.cluster_addr(i, peer);
    ptx::BulkCopy::s2peer(dst, src, unsigned(nrows * v.pitch()), bar);
}
#endif

}  // namespace mlbased_core

#endif  // CUPHY_ML_CHEST_MODEL_CORE_DATAFLOW_HPP
