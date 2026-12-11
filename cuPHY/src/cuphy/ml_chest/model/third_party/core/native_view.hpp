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

#ifndef CUPHY_ML_CHEST_MODEL_CORE_NATIVE_VIEW_HPP
#define CUPHY_ML_CHEST_MODEL_CORE_NATIVE_VIEW_HPP

#include "common.hpp"
#include "layout.hpp"
#include "mma.hpp"
#include "oob.h"
#include <cassert>
#include <type_traits>
#include <utility>

#if defined(__CUDACC__)
#include <cooperative_groups.h>
#include <cuda/barrier>
#include <cuda/pipeline>
#endif

namespace mlbased_core {

template <DType T, MatrixLayout L, typename LayoutT>
DEVICE_HOST constexpr auto tile_mma_aligned_view() noexcept {
    using MMAType = MMAMatrix<T, L>;
    static_assert(LayoutT::rank() >= 2, "tile_mma_aligned_view requires rank >= 2");
    static_assert((LayoutT::extent(-2) % MMAType::ROWS) == 0,
                  "tile_mma_aligned_view requires dim -2 to align with MMA rows");
    static_assert((LayoutT::extent(-1) % MMAType::COLS) == 0,
                  "tile_mma_aligned_view requires dim -1 to align with MMA cols");

    auto tiled = LayoutT{}
                     .template split<-2, LayoutT::extent(-2) / MMAType::ROWS>()
                     .template split<-1, LayoutT::extent(-1) / MMAType::COLS>()
                     .template transpose<-2, -3>();
    static_assert(tiled.rank() == LayoutT::rank() + 2);
    return tiled;
}

template <DType T, MatrixLayout L, typename ViewLayout, typename RootView>
struct NativeViewImpl {
    static constexpr DType Type = T;
    static constexpr MatrixLayout Layout = L;
    using MMAType = MMAMatrix<T, L>;
    using layout_t = ViewLayout;
    using root_view_t = std::remove_cvref_t<RootView>;
    static constexpr bool UsesSharedMem = root_view_t::UsesSharedMem;
    using coord_t = typename root_view_t::coord_t;

    RootView root_view;

    DEVICE_HOST static constexpr int rank() { return layout_t::rank(); }
    DEVICE_HOST static constexpr int orig_rank() { return coord_t::rank(); }
    DEVICE_HOST static constexpr Access access() { return root_view_t::access(); }

    DEVICE_HOST static constexpr int extent(int i) {
        return layout_t::extent(i);
    }
    DEVICE_HOST int orig_extent(int i) const {
        return root_view.extent(i);
    }

    DEVICE_HOST static constexpr int num_elements() { return layout_t::size(); }

    DEVICE_HOST static constexpr size_t size() {
        return (num_elements() / num_packed_elements(T)) * sizeof(uint);
    }

    DEVICE_HOST explicit NativeViewImpl(const RootView& root_view) : root_view{root_view} {
    };

    DEVICE_HOST static auto root_coords(const IVec<rank()>& coord) {
        return layout_t::root_coords(coord);
    }

    template <int Dim>
    DEVICE_HOST constexpr auto unsqueeze() const noexcept {
        using unsqueezed_layout_t = decltype(ViewLayout::template unsqueeze<Dim>());
        NativeViewImpl<T, L, unsqueezed_layout_t, RootView> out(root_view);
        return out;
    }

    template <int Dim>
    DEVICE_HOST constexpr auto squeeze() const noexcept {
        using squeezed_layout_t = decltype(ViewLayout::template squeeze<Dim>());
        NativeViewImpl<T, L, squeezed_layout_t, RootView> out(root_view);
        return out;
    }

    // index 0 of dimension Dim kept at extent 1 with its stride (squeeze<Dim> then drops it: a strided column subset)
    template <int Dim>
    DEVICE_HOST constexpr auto shrink() const noexcept {
        using shrunk_layout_t = decltype(ViewLayout::template shrink<Dim>());
        NativeViewImpl<T, L, shrunk_layout_t, RootView> out(root_view);
        return out;
    }

    template <int... PermOrder>
    DEVICE_HOST constexpr auto permute() const noexcept {
        using permuted_layout_t = decltype(ViewLayout::template permute<PermOrder...>());
        NativeViewImpl<T, L, permuted_layout_t, RootView> out(root_view);
        return out;
    }

    template <int Dim>
    DEVICE_HOST constexpr auto flatten() const noexcept {
        using flattened_layout_t = decltype(ViewLayout::template flatten<Dim>());
        NativeViewImpl<T, L, flattened_layout_t, RootView> out(root_view);
        return out;
    }

    template <int Start, int End>
    DEVICE_HOST constexpr auto flatten() const noexcept {
        using flattened_layout_t = decltype(ViewLayout::template flatten<Start, End>());
        NativeViewImpl<T, L, flattened_layout_t, RootView> out(root_view);
        return out;
    }

    template <int Dim, int SplitSize>
    DEVICE_HOST constexpr auto split() const noexcept {
        using split_layout_t = decltype(ViewLayout::template split<Dim, SplitSize>());
        NativeViewImpl<T, L, split_layout_t, RootView> out(root_view);
        return out;
    }

    template <CacheRd Policy = CacheRd::CA, SharedRd S = SharedRd::Ordered>
    DEVICE_HOST MMAType load_from(const coord_t& tensor_coord) const noexcept
        requires(access() == Access::READ) {
        return root_view.template load_from<Policy, S>(tensor_coord);
    }

    // the root view's load at the caller's lane (Tensor::load_from_lane)
    DEVICE_HOST MMAType load_from_lane(const coord_t& tensor_coord, int lane) const noexcept
        requires(access() == Access::READ) {
        return root_view.load_from_lane(tensor_coord, lane);
    }

    template <CacheWr Policy = CacheWr::WB>
    DEVICE_HOST void store_to(const coord_t& tensor_coord, const MMAType& value) const noexcept
        requires(access() == Access::WRITE) {
        root_view.template store_to<Policy>(tensor_coord, value);
    }

    DEVICE_HOST void accumulate_to(const coord_t& tensor_coord, const MMAType& value) const noexcept
        requires(access() == Access::WRITE) {
        root_view.accumulate_to(tensor_coord, value);
    }

    DEVICE_HOST uint load_packed_from(const coord_t& tensor_coord) const noexcept
        requires(access() == Access::READ) {
        return root_view.load_packed_from(tensor_coord);
    }

    DEVICE_HOST void store_packed_to(const coord_t& tensor_coord, uint value) const noexcept
        requires(access() == Access::WRITE) {
        root_view.store_packed_to(tensor_coord, value);
    }

    HOST float get_elem(const IVec<rank()>& coord) const noexcept
        requires(access() == Access::READ) {
        return root_view.get_elem(layout_t::root_coords(coord));
    }

    HOST void set_elem(const IVec<rank()>& coord, float elem_value) const noexcept
        requires(access() == Access::WRITE) {
        root_view.set_elem(layout_t::root_coords(coord), elem_value);
    }
};

template <DType T, MatrixLayout L, Access A, bool SharedMem, int... Extents>
struct ParamViewImpl {
    static constexpr DType Type = T;
    static constexpr MatrixLayout Layout = L;
    static constexpr bool UsesSharedMem = SharedMem;
    static constexpr bool HasOOBPolicy = false;
    using MMAType = MMAMatrix<T, L>;
    using self_t = ParamViewImpl<T, L, A, SharedMem, Extents...>;

    using layout_t = mlbased_core::Layout<Extents...>;
    DEVICE_HOST static constexpr int rank() { return layout_t::rank(); }
    DEVICE_HOST static constexpr Access access() { return A; }

    using coord_t = IVec<rank()>;

    coord_t offsets{};
    using ptr_t = std::conditional_t<A == Access::READ, const uint *, uint *>;
    ptr_t ptr;        

    DEVICE_HOST static constexpr int extent(int i) {
        return layout_t::extent(i);
    }    

    DEVICE_HOST static constexpr int num_elements() { return layout_t::size(); }

    DEVICE_HOST static constexpr size_t size() {
        return (num_elements() / num_packed_elements(T)) * sizeof(uint);
    }

    ptr_t data() const { return ptr; }    

    DEVICE_HOST explicit ParamViewImpl(ptr_t src) {
        ptr       = src;
        offsets   = {};
    }    

    DEVICE_HOST static constexpr auto tensor_to_storage_layout() noexcept {
        auto tiled = tile_mma_aligned_view<T, L, layout_t>();
        auto storage_layout = tiled.template flatten<0, -3>();
        static_assert(storage_layout.rank() == 3);
        return storage_layout;
    }

    DEVICE_HOST static constexpr auto storage_to_orig_layout() noexcept {
        return tensor_to_storage_layout().invert();
    }

    DEVICE_HOST int tile_dword(const coord_t& tensor_coord) const noexcept {
        constexpr auto storage_to_orig = storage_to_orig_layout();
        constexpr int kMatrixU32 = MMAType::dwords();

        const auto orig_coord = offsets + tensor_coord;
        const auto root_coords = storage_to_orig.root_coords(orig_coord);
        return root_coords[0] * kMatrixU32;
    }

    template <CacheRd Policy = CacheRd::CA, SharedRd S = SharedRd::Ordered>
    DEVICE_HOST MMAType load_from(const coord_t& tensor_coord) const noexcept
        requires(A == Access::READ) {
        const int index = tile_dword(tensor_coord);

        MMAType out;
        if constexpr (SharedMem) {
            out.template load_from_shared<S>(&ptr[index]);
        } else {
            out.template load_from<Policy>(&ptr[index]);
        }
        return out;
    }

    // load at the caller's lane index (no %laneid read): shared views a SharedRd::Relaxed load (MMAMatrix::load_from_shared_at),
    // global views a read-only-path load (MMAMatrix::load_from_global_nc_at: parameters no kernel writes while the reader runs)
    DEVICE_HOST MMAType load_from_lane(const coord_t& tensor_coord, int lane) const noexcept
        requires(A == Access::READ) {
        MMAType out;
        if constexpr (SharedMem) {
            out.load_from_shared_at(&ptr[tile_dword(tensor_coord)], lane);
        } else {
            out.load_from_global_nc_at(&ptr[tile_dword(tensor_coord)], lane);
        }
        return out;
    }

    DEVICE_HOST int matrix_word_offset(const coord_t& tensor_coord) const noexcept {
        constexpr auto storage_to_orig = storage_to_orig_layout();
        constexpr int kMatrixU32 = MMAType::dwords();

        const auto orig_coord = offsets + tensor_coord;
        static_for<rank()>([&]<int i>() {
            assert(orig_coord[i] >= 0 && orig_coord[i] < extent(i) &&
                   "ParamViewImpl::matrix_word_offset requires in-bounds coordinates");
        });

        const auto root_coords = storage_to_orig.root_coords(orig_coord);
        assert(root_coords[1] == 0 && root_coords[2] == 0 &&
               "ParamViewImpl::matrix_word_offset requires an MMA tile origin");
        return root_coords[0] * kMatrixU32;
    }

    DEVICE_HOST ptr_t matrix_data(const coord_t& tensor_coord) const noexcept {
        return &ptr[matrix_word_offset(tensor_coord)];
    }

    DEVICE_HOST bool resolve_matrix_data(const coord_t& tensor_coord, ptr_t& out) const noexcept {
        out = matrix_data(tensor_coord);
        return true;
    }

    DEVICE_HOST bool resolve_matrix_word_offset(const coord_t& tensor_coord, int& out) const noexcept {
        out = matrix_word_offset(tensor_coord);
        return true;
    }

    HOST float get_elem(const coord_t& tensor_coord) const noexcept
        requires(A == Access::READ) {
        constexpr auto storage_to_orig = storage_to_orig_layout();
        constexpr int kMatrixU32 = MMAType::dwords();

        const auto orig_coord = offsets + tensor_coord;
        const auto root_coords = storage_to_orig.root_coords(orig_coord);
        const int index = root_coords[0] * kMatrixU32;

        MMAType out;
        if constexpr (SharedMem) {
            out.load_from_shared(&ptr[index]);
        } else {
            out.load_from(&ptr[index]);
        }
        return out.get_elem(root_coords[1], root_coords[2]);
    }

    template <CacheWr Policy = CacheWr::WB>
    DEVICE_HOST void store_to(const coord_t& tensor_coord, const MMAType& value) const noexcept
        requires(A == Access::WRITE) {
        const int index = tile_dword(tensor_coord);

        if constexpr (SharedMem) {
            value.store_to_shared(&ptr[index]);
        } else {
            value.template store_to<Policy>(&ptr[index]);
        }
    }

    HOST void set_elem(const coord_t& tensor_coord, float elem_value) const noexcept
        requires(A == Access::WRITE) {
        constexpr auto storage_to_orig = storage_to_orig_layout();
        constexpr int kMatrixU32 = MMAType::dwords();

        const auto orig_coord = offsets + tensor_coord;
        const auto root_coords = storage_to_orig.root_coords(orig_coord);
        const int index = root_coords[0] * kMatrixU32;

        MMAType value;
        if constexpr (SharedMem) {
            value.load_from_shared(&ptr[index]);
        } else {
            value.load_from(&ptr[index]);
        }
        value.set_elem(root_coords[1], root_coords[2], elem_value);
        if constexpr (SharedMem) {
            value.store_to_shared(&ptr[index]);
        } else {
            value.store_to(&ptr[index]);
        }
    }


    template <int... SliceExtents>
    DEVICE_HOST auto slice(const coord_t& offsets_in = {}) const
        requires(sizeof...(SliceExtents) == rank()) {
        self_t out = *this;
        out.offsets = offsets_in;
        using sliced_layout_t = mlbased_core::Layout<SliceExtents...>;
        return NativeViewImpl<T, L, sliced_layout_t, self_t>{out};
    }
};

template <DType T, MatrixLayout L, Access A, int... Extents>
using ParamView = ParamViewImpl<T, L, A, false, Extents...>;

// Row swizzles of RowMappedView: 16 B chunk k of stored row r at chunk k ^ f(r) (bank-conflict-free row-major rows without
// padding): Xor16B f = (r >> 1) & 3 (64 B rows), Xor16BRow4 f = (r >> 2) & 3 (64 B rows), Xor16BRow8 f = r & 7 (rows of 8+ chunks).
enum class RowSwizzle { None, Xor16B, Xor16BRow8, Xor16BRow4 };

// Row maps of RowMappedView: logical row (sample-local / tap-shifted) -> stored row, applied per lane before the address.
// Plain functors, evaluated with int arithmetic so the compiler folds them into the callers' hoisted address math.
struct RowIdentity {
    DEVICE_HOST constexpr int operator()(int r) const noexcept { return r; }
};
// edge replicate / halo / band clamp: rows outside [lo, hi] read the edge row
struct RowClamp {
    int lo, hi;
    DEVICE_HOST constexpr int operator()(int r) const noexcept { const int m = r > lo ? r : lo; return m < hi ? m : hi; }   // min(max(r, lo), hi)
};
// replicate the last row (fragment tails past the valid rows)
struct RowClampHi {
    int hi;
    DEVICE_HOST constexpr int operator()(int r) const noexcept { return r < hi ? r : hi; }
};
// reflect pad over [0, n): -r below, 2 (n - 1) - r above (Swin reflect windows)
struct RowReflect {
    int n;
    DEVICE_HOST constexpr int operator()(int r) const noexcept { return r < 0 ? -r : (r >= n ? 2 * (n - 1) - r : r); }
};
// segment-local clamp: rows of a segment (sample) [base, base + len) replicate the segment's edge rows (sample-local halo)
struct RowSegClamp {
    int base, len;
    DEVICE_HOST constexpr int operator()(int r) const noexcept { return base + RowClamp{0, len - 1}(r - base); }
};

// Row-major tensor rows in shared memory: element (row, col) of T in stored row map(row) at byte offset
// row * pitch + col * sizeof(T), 16 B chunks swizzled by Swz.  Producers write whole rows (epilogues, staging, halo / tap row
// windows); the rows are read back as MMA A operands with ldmatrix.  Coordinates are logical rows and element columns; the row
// map (identity, clamp / halo, reflect, sample-segment clamp, window maps) applies to the logical-row accessors, the
// stored-row accessors take stored rows.  Pitch in bytes: compile time (PitchBytes > 0) or run time (PitchBytes = 0).
//   MMA A operand: load_from(row0, col0, lane) = the A fragment of logical rows row0 .. row0 + 15, columns col0 .. (16 x 16 fp16 /
//     16 x 32 e4m3) with ldmatrix.x4.b16: lane l addresses row lane_row(l), column col0 + lane_col(l) (lanes 0-7 / 8-15 rows
//     0-7 / 8-15, lanes 16-31 the same rows 16 B further; matrices 0..3 = registers 0..3 of MMAMatrixA).  load_lane_row /
//     load_row / load_stored_row / lane_offset + load_at: the same with the lane's own row (tap shifts, K folded over rows,
//     hoisted per-lane bases).  store_to: stmatrix.x4 of an fp16 fragment (same lane addresses).
//   Accumulator fragment (MMAAlignedView's cursor): the 16 x 16 fp16 accumulator (MMAMatrix<F16, A>) or fp32 accumulator
//     (MMAAccF32::pair) of the warp at stored rows row0 .., columns col0 .. has lane L's register-i element pair at
//     frag_offset(row0, col0, L, i); unswizzled rows: frag_c_base(row0, col0, L) once per lane + the constant frag_c_byte(i).
//   Elements: load_elems<U> / store_elems<U>(srow, col[, v]) = sizeof(U) bytes of consecutive elements (inside one 16 B chunk
//     of a swizzled row); at_byte accessors for hoisted offsets.  The element / cursor accessors use generic addresses: the same
//     layout describes row-major global tensors (e.g. an epilogue writing fragments to global rows); ldmatrix / stmatrix need
//     shared memory.
template <DType T, class Map = RowIdentity, RowSwizzle Swz = RowSwizzle::None, int PitchBytes = 0>
struct RowMappedView {
    using MMAType = MMAMatrix<T, MatrixLayout::A>;
    using FragC = MMAMatrix<DType::F16, MatrixLayout::A>;   // accumulator layout (fp16 C = A layout)
    static constexpr int kPitchBytes = PitchBytes;          // compile-time row pitch (0: run-time)
    static constexpr int kElemBytes = 4 / num_packed_elements(T);
    static constexpr int kChunkElems = 16 / kElemBytes;

    unsigned char* rows;   // generic pointer to stored row 0 (shared memory)
    int pitch_rt;          // run-time row pitch in bytes (PitchBytes == 0)
    Map map;

    DEVICE_HOST RowMappedView(const void* rows_in, int row_pitch_bytes, Map m = Map{})
        : rows(static_cast<unsigned char*>(const_cast<void*>(rows_in))), pitch_rt(row_pitch_bytes), map(m) {}
    DEVICE_HOST explicit RowMappedView(const void* rows_in, Map m = Map{}) requires(PitchBytes > 0)
        : rows(static_cast<unsigned char*>(const_cast<void*>(rows_in))), pitch_rt(PitchBytes), map(m) {}

    DEVICE_HOST constexpr int pitch() const noexcept { return PitchBytes > 0 ? PitchBytes : pitch_rt; }
    // ldmatrix / stmatrix lane address inside a 16-row fragment: row and element column
    DEVICE_HOST static constexpr int lane_row(int lane) noexcept { return (lane & 7) + ((lane >> 3) & 1) * 8; }
    DEVICE_HOST static constexpr int lane_col(int lane) noexcept { return (lane >> 4) * kChunkElems; }
    // byte offset of element column col of stored row row (int arithmetic: the same expression as a hand-written address, so
    // the compiler folds it into the callers' address math); offset_b: the same at byte column b
    DEVICE_HOST int offset(int row, int col) const noexcept { return offset_b(row, col * kElemBytes); }
    DEVICE_HOST int offset_b(int row, int b) const noexcept {
        if constexpr (Swz == RowSwizzle::Xor16B) {
            return row * pitch() + ((((b >> 4) ^ (row >> 1)) & 3) << 4) + (b & 15);   // 64 B rows: chunk (b >> 4) < 4
        } else if constexpr (Swz == RowSwizzle::Xor16BRow4) {
            return row * pitch() + ((((b >> 4) ^ (row >> 2)) & 3) << 4) + (b & 15);
        } else if constexpr (Swz == RowSwizzle::Xor16BRow8) {
            return row * pitch() + (((b >> 4) ^ (row & 7)) << 4) + (b & 15);
        } else {
            return row * pitch() + b;
        }
    }

    // ---- MMA A operand (ldmatrix.x4)
    // A fragment of logical rows row0 .. row0 + 15 at column col0
    __device__ __forceinline__ MMAType load_from(int row0, int col0, int lane) const noexcept {
        return load_lane_row(row0 + lane_row(lane), col0, lane);
    }
    // the same with the lane's own logical row (already including lane_row(lane), e.g. a tap shift per k half)
    __device__ __forceinline__ MMAType load_lane_row(int row, int col0, int lane) const noexcept {
        return load_at(offset_b(map(row), col0 * kElemBytes + (lane >> 4) * 16));
    }
    // the lane's logical row at column col (no lane column offset): K folded over rows, e.g. dilated taps where lanes 16..31
    // read the next tap's row at the same 16 B column
    __device__ __forceinline__ MMAType load_row(int row, int col) const noexcept { return load_stored_row(map(row), col); }
    // ldmatrix at a stored row and column of this lane (no map): for callers that hoist the mapped row
    __device__ __forceinline__ MMAType load_stored_row(int srow, int col) const noexcept { return load_at(offset(srow, col)); }
    // the lane's byte offset of logical row row, column col (map applied): hoisted per-lane bases, then load_at(base + k step)
    DEVICE_HOST int lane_offset(int row, int col) const noexcept { return offset(map(row), col); }
    // 32-bit shared-window address of stored row 0 (ldmatrix / stmatrix: the base once, + 32-bit byte offsets)
    __device__ __forceinline__ unsigned sbase() const noexcept {
#if defined(__CUDA_ARCH__)
        return unsigned(__cvta_generic_to_shared(rows));
#else
        return 0;
#endif
    }
    __device__ __forceinline__ MMAType load_at(int byte_off) const noexcept {
        MMAType a;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a.reg[0][0]), "=r"(a.reg[0][1]), "=r"(a.reg[0][2]), "=r"(a.reg[0][3])
                     : "r"(sbase() + unsigned(byte_off)));
        return a;
    }
    // stmatrix.x4: the fp16 fragment (A / accumulator layout) to stored rows row0 .. row0 + 15, columns col0 ..
    __device__ __forceinline__ void store_to(int row0, int col0, int lane, const MMAType& m) const noexcept
        requires(T == DType::F16) {
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
                     :: "r"(sbase() + unsigned(offset_b(row0 + lane_row(lane), col0 * kElemBytes + (lane >> 4) * 16))),
                        "r"(m.reg[0][0]), "r"(m.reg[0][1]), "r"(m.reg[0][2]), "r"(m.reg[0][3])
                     : "memory");
    }

    // ---- accumulator-fragment cursor
    DEVICE_HOST int frag_offset(int row0, int col0, int lane, int i) const noexcept {
        return offset_b(row0 + FragC::lane_row(lane, i), col0 * kElemBytes + FragC::lane_col(lane, i) * kElemBytes);
    }
    DEVICE_HOST int frag_c_base(int row0, int col0, int lane) const noexcept
        requires(Swz == RowSwizzle::None) {
        return frag_offset(row0, col0, lane, 0);
    }
    DEVICE_HOST constexpr int frag_c_byte(int i) const noexcept
        requires(Swz == RowSwizzle::None) {
        return FragC::lane_row(0, i) * pitch() + FragC::lane_col(0, i) * kElemBytes;
    }

    // ---- elements
    template <typename U>
    DEVICE_HOST U load_at_byte(int byte_off) const noexcept { return *reinterpret_cast<const U*>(rows + byte_off); }
    template <typename U>
    DEVICE_HOST void store_at_byte(int byte_off, U value) const noexcept { *reinterpret_cast<U*>(rows + byte_off) = value; }
    template <typename U>
    DEVICE_HOST U load_elems(int srow, int col) const noexcept { return load_at_byte<U>(offset(srow, col)); }
    template <typename U>
    DEVICE_HOST void store_elems(int srow, int col, U value) const noexcept { store_at_byte<U>(offset(srow, col), value); }
    // generic address of the start of stored row srow (bulk / DSMEM copies of whole rows)
    DEVICE_HOST unsigned char* data(int srow = 0) const noexcept { return rows + srow * pitch(); }
    // the same rows from stored row srow on (a sub-tensor of whole rows: per-warp tiles, a sample's rows; 64-bit row offset, so
    // that a view of a large global tensor rebases at a row and keeps int offsets inside it)
    DEVICE_HOST RowMappedView from_row(int srow) const noexcept { RowMappedView v = *this; v.rows += size_t(srow) * pitch(); return v; }
    // plane p of a stack of planes of `rows` stored rows each (int offset: shared-memory views)
    DEVICE_HOST RowMappedView plane(int p, int rows_per_plane) const noexcept { RowMappedView v = *this; v.rows += p * rows_per_plane * pitch(); return v; }
    // the same rows read through another row map (tap shifts, edge replicate, sample segments)
    template <class Map2>
    DEVICE_HOST RowMappedView<T, Map2, Swz, PitchBytes> with_map(Map2 m) const noexcept {
        return RowMappedView<T, Map2, Swz, PitchBytes>(rows, pitch(), m);
    }
    // stored row of this lane in a fragment whose K is folded over rows (lanes 16-31 read the next stored row at the same
    // column): logical rows row0 .. row0 + 15 through the map, + 1 for the upper half-warp
    DEVICE_HOST int kfold_row(int row0, int lane) const noexcept { return map(row0 + lane_row(lane)) + (lane >> 4); }
    // the A fragment of a K-over-rows step: stored row srow of this lane (from kfold_row + the step's row offset), column col
    __device__ __forceinline__ MMAType load_kfold(int srow, int col) const noexcept { return load_stored_row(srow, col); }
};
// identity row map (the ldmatrix view of plain row-major rows)
template <DType T, RowSwizzle Swz = RowSwizzle::None, int PitchBytes = 0>
using RowLdsmViewA = RowMappedView<T, RowIdentity, Swz, PitchBytes>;


template <MatrixLayout L, Access A, int... Extents>
using HParamView = ParamView<DType::F16, L, A, Extents...>;
template <MatrixLayout L, int... Extents>
using HParamViewRd = HParamView<L, Access::READ, Extents...>;
template <MatrixLayout L, int... Extents>
using HParamViewWr = HParamView<L, Access::WRITE, Extents...>;
template <int... Extents>
using HParamViewARd = HParamViewRd<MatrixLayout::A, Extents...>;
template <int... Extents>
using HParamViewAWr = HParamViewWr<MatrixLayout::A, Extents...>;
template <int... Extents>
using HParamViewBRd = HParamViewRd<MatrixLayout::B, Extents...>;
template <int... Extents>
using HParamViewBWr = HParamViewWr<MatrixLayout::B, Extents...>;

template <MatrixLayout L, Access A, int... Extents>
using QParamView = ParamView<DType::F8, L, A, Extents...>;
template <MatrixLayout L, int... Extents>
using QParamViewRd = QParamView<L, Access::READ, Extents...>;
template <MatrixLayout L, int... Extents>
using QParamViewWr = QParamView<L, Access::WRITE, Extents...>;
template <int... Extents>
using QParamViewARd = QParamViewRd<MatrixLayout::A, Extents...>;
template <int... Extents>
using QParamViewAWr = QParamViewWr<MatrixLayout::A, Extents...>;
template <int... Extents>
using QParamViewBRd = QParamViewRd<MatrixLayout::B, Extents...>;
template <int... Extents>
using QParamViewBWr = QParamViewWr<MatrixLayout::B, Extents...>;

template <MatrixLayout L, Access A, int... Extents>
using HSharedParamView = ParamViewImpl<DType::F16, L, A, true, Extents...>;
template <MatrixLayout L, int... Extents>
using HSharedParamViewRd = HSharedParamView<L, Access::READ, Extents...>;
template <MatrixLayout L, int... Extents>
using HSharedParamViewWr = HSharedParamView<L, Access::WRITE, Extents...>;
template <int... Extents>
using HSharedParamViewARd = HSharedParamViewRd<MatrixLayout::A, Extents...>;
template <int... Extents>
using HSharedParamViewAWr = HSharedParamViewWr<MatrixLayout::A, Extents...>;
template <int... Extents>
using HSharedParamViewBRd = HSharedParamViewRd<MatrixLayout::B, Extents...>;
template <int... Extents>
using HSharedParamViewBWr = HSharedParamViewWr<MatrixLayout::B, Extents...>;

template <DType T, MatrixLayout L, int... Extents>
using ParamSharedView = ParamViewImpl<T, L, Access::READ, true, Extents...>;
template <MatrixLayout L, int... Extents>
using HParamSharedView = ParamSharedView<DType::F16, L, Extents...>;
template <int... Extents>
using HParamSharedViewA = HParamSharedView<MatrixLayout::A, Extents...>;
template <int... Extents>
using HParamSharedViewB = HParamSharedView<MatrixLayout::B, Extents...>;
template <MatrixLayout L, int... Extents>
using QParamSharedView = ParamSharedView<DType::F8, L, Extents...>;
template <int... Extents>
using QParamSharedViewA = QParamSharedView<MatrixLayout::A, Extents...>;
template <int... Extents>
using QParamSharedViewB = QParamSharedView<MatrixLayout::B, Extents...>;


// Dynamic MMA-aligned native view. For rank >= 4, the storage shape exposes one
// in-tile axis explicitly in the tensor domain. The exposed axis is determined
// by the interleave policy rather than the operand layout alone.
template <DType T,
          MatrixLayout L,
          int Rank,
          Access A,
          typename OOBPolicies,
          InterleaveAxis IA = default_interleave_axis_v<L>,
          bool SharedMem = false>
struct MMAAlignedView {
    static constexpr DType Type = T;
    static constexpr MatrixLayout Layout = L;
    static constexpr InterleaveAxis Interleave = IA;
    static constexpr bool UsesSharedMem = SharedMem;
    using MMAType = MMAMatrix<T, Layout>;
    using oob_policies_t = OOBPolicies;
    using oob_policy_t = decltype(oob_policies_t::get(0));
    using self_t = MMAAlignedView<T, L, Rank, A, OOBPolicies, IA, SharedMem>;
    static constexpr bool HasOOBPolicy = []() constexpr {
        bool has_oob = false;
        if constexpr (A == Access::READ) {
            for (int i = 0; i < static_cast<int>(Rank); ++i) {
                if (oob_policies_t::get(i) != OutOfBoundsPolicyRd::None) {
                    has_oob = true;
                }
            }
        } else {
            for (int i = 0; i < static_cast<int>(Rank); ++i) {
                if (oob_policies_t::get(i) != OutOfBoundsPolicyWr::None) {
                    has_oob = true;
                }
            }
        }
        return has_oob;
    }();

    static_assert(Rank >= 2, "Rank must be at least 2");

    using ptr_t = std::conditional_t<A == Access::READ, const uint *, uint *>;
    using coord_t = IVec<Rank>;

    ptr_t ptr = nullptr;
    coord_t dims{};
    coord_t offsets{};

    DEVICE_HOST static constexpr int rank() { return Rank; }
    DEVICE_HOST static constexpr Access access() { return A; }
    DEVICE_HOST static constexpr int oob_rank() { return oob_policies_t::rank(); }
    DEVICE_HOST int extent(int i) const { return dims[i]; }

    static_assert(oob_rank() == rank(),
                  "Out-of-bounds policy count must match MMAAlignedView rank");
    static_assert((A == Access::READ && std::is_same_v<oob_policy_t, OutOfBoundsPolicyRd>) ||
                  (A == Access::WRITE && std::is_same_v<oob_policy_t, OutOfBoundsPolicyWr>),
                  "Out-of-bounds policy type must match MMAAlignedView access type");
    static_assert([]() constexpr {
        if constexpr (A == Access::READ) {
            for (int i = 0; i < Rank - 2; ++i) {
                const auto policy = oob_policies_t::get(i);
                if (policy != OutOfBoundsPolicyRd::None && policy != OutOfBoundsPolicyRd::Zero) {
                    return false;
                }
            }
            return oob_policies_t::get(Rank - 2) == OutOfBoundsPolicyRd::None &&
                   oob_policies_t::get(Rank - 1) == OutOfBoundsPolicyRd::None;
        } else {
            return oob_policies_t::get(Rank - 2) == OutOfBoundsPolicyWr::None &&
                   oob_policies_t::get(Rank - 1) == OutOfBoundsPolicyWr::None;
        }
    }(), "MMAAlignedView read access only supports Zero/None OOB on prefix dims, and no OOB policy on the last two dims");

    ptr_t data() const { return ptr; }

    DEVICE_HOST int num_elements() const {
        int result = 1;
        static_for<rank()>([&]<int i>() {
            result *= dims[i];
        });
        return result;
    }

    DEVICE_HOST size_t size() const {
        return (num_elements() / num_packed_elements(T)) * sizeof(uint);
    }

    DEVICE_HOST explicit MMAAlignedView(ptr_t ptr_in, const coord_t& dims_in)
        : ptr(ptr_in), dims(dims_in), offsets{} {
        assert(dims[-1] > 0);
        assert(dims[-2] > 0);
        if constexpr (Rank >= 4) {
            if constexpr (Interleave == InterleaveAxis::Rows) {
                assert(dims[-2] == MMAType::ROWS &&
                       "row-interleaved MMA-aligned views require dim -2 == MMAType::ROWS");
                assert(dims[-1] % MMAType::COLS == 0 &&
                       "row-interleaved MMA-aligned views require dim -1 divisible by MMAType::COLS");
            } else {
                assert(dims[-2] % MMAType::ROWS == 0 &&
                       "col-interleaved MMA-aligned views require dim -2 divisible by MMAType::ROWS");
                assert(dims[-1] == MMAType::COLS &&
                       "col-interleaved MMA-aligned views require dim -1 == MMAType::COLS");
            }
        } else {
            assert(dims[-1] % MMAType::COLS == 0 && "last dimension must be divisible by MMAType::COLS");
            assert(dims[-2] % MMAType::ROWS == 0 && "dimension -2 must be divisible by MMAType::ROWS");
        }
    }

    DEVICE_HOST int matrix_index(const coord_t& coord) const {
        int result = 0;
        if constexpr (Rank > 2) {
            static_for<Rank - 2>([&]<int i>() {
                result = result * dims[i] + coord[i];
            });
        }
        result = result * (dims[-2] / MMAType::ROWS) + (coord[-2] / MMAType::ROWS);
        result = result * (dims[-1] / MMAType::COLS) + (coord[-1] / MMAType::COLS);
        return result;
    }

    DEVICE_HOST int index(const coord_t& coord) const {
        return matrix_index(coord) * MMAType::dwords();
    }

    DEVICE_HOST int matrix_word_offset(const coord_t& coord) const noexcept {
        const auto logical_coord = offsets + coord;
        static_for<rank()>([&]<int i>() {
            assert(logical_coord[i] >= 0 && logical_coord[i] < extent(i) &&
                   "MMAAlignedView::matrix_word_offset requires in-bounds coordinates");
        });
        assert((logical_coord[-2] % MMAType::ROWS) == 0 &&
               "MMAAlignedView::matrix_word_offset requires an MMA row origin");
        assert((logical_coord[-1] % MMAType::COLS) == 0 &&
               "MMAAlignedView::matrix_word_offset requires an MMA col origin");
        assert(logical_coord[-2] + MMAType::ROWS <= extent(-2) &&
               "MMAAlignedView::matrix_word_offset row tile exceeds view bounds");
        assert(logical_coord[-1] + MMAType::COLS <= extent(-1) &&
               "MMAAlignedView::matrix_word_offset col tile exceeds view bounds");
        return index(logical_coord);
    }

    DEVICE_HOST ptr_t matrix_data(const coord_t& coord) const noexcept {
        return &ptr[matrix_word_offset(coord)];
    }

private:
    DEVICE_HOST static coord_t matrix_origin_coord(const coord_t& coord) noexcept {
        auto matrix_coord = coord;
        matrix_coord[-2] -= matrix_coord[-2] % MMAType::ROWS;
        matrix_coord[-1] -= matrix_coord[-1] % MMAType::COLS;
        return matrix_coord;
    }

    DEVICE_HOST bool resolve_read_oob(coord_t& coord) const noexcept
        requires(A == Access::READ) {
        bool return_zero = false;
        if constexpr (Rank > 2) {
            static_for<Rank - 2>([&]<int j>() {
                if (return_zero) {
                    return;
                }

                const int len = extent(j);
                if (len == 1) {
                    coord[j] = 0;
                    return;
                }

                constexpr auto policy = oob_policies_t::get(j);
                if constexpr (policy == OutOfBoundsPolicyRd::Zero) {
                    if (coord[j] < 0 || coord[j] >= len) {
                        return_zero = true;
                    }
                }
            });
        }
        return return_zero;
    }

    DEVICE_HOST bool mask_write_oob(const coord_t& coord) const noexcept
        requires(A == Access::WRITE) {
        bool mask_write = false;
        if constexpr (Rank > 2) {
            static_for<Rank - 2>([&]<int j>() {
                if (mask_write) {
                    return;
                }

                constexpr auto policy = oob_policies_t::get(j);
                if constexpr (policy == OutOfBoundsPolicyWr::Mask) {
                    const int len = extent(j);
                    if (coord[j] < 0 || coord[j] >= len) {
                        mask_write = true;
                    }
                }
            });
        }
        return mask_write;
    }

public:

    DEVICE_HOST bool resolve_matrix_word_offset(const coord_t& coord, int& out) const noexcept {
        if constexpr (!HasOOBPolicy) {
            out = matrix_word_offset(coord);
            return true;
        }

        auto logical_coord = offsets + coord;
        if constexpr (A == Access::READ) {
            if (resolve_read_oob(logical_coord)) {
                out = 0;
                return false;
            }
        } else {
            if (mask_write_oob(logical_coord)) {
                out = 0;
                return false;
            }
        }
        static_for<rank()>([&]<int i>() {
            assert(logical_coord[i] >= 0 && logical_coord[i] < extent(i) &&
                   "MMAAlignedView::resolve_matrix_word_offset requires in-bounds coordinates");
        });
        assert((logical_coord[-2] % MMAType::ROWS) == 0 &&
               "MMAAlignedView::resolve_matrix_word_offset requires an MMA row origin");
        assert((logical_coord[-1] % MMAType::COLS) == 0 &&
               "MMAAlignedView::resolve_matrix_word_offset requires an MMA col origin");
        assert(logical_coord[-2] + MMAType::ROWS <= extent(-2) &&
               "MMAAlignedView::resolve_matrix_word_offset row tile exceeds view bounds");
        assert(logical_coord[-1] + MMAType::COLS <= extent(-1) &&
               "MMAAlignedView::resolve_matrix_word_offset col tile exceeds view bounds");
        out = index(logical_coord);
        return true;
    }

    DEVICE_HOST bool resolve_matrix_data(const coord_t& coord, ptr_t& out) const noexcept {
        int word_offset = 0;
        if (!resolve_matrix_word_offset(coord, word_offset)) {
            out = nullptr;
            return false;
        }
        out = &ptr[word_offset];
        return true;
    }

    template <CacheRd Policy = CacheRd::CA, SharedRd S = SharedRd::Ordered>
    DEVICE_HOST inline MMAType load_from(const coord_t& coord) const noexcept
        requires(A == Access::READ) {
        auto logical_coord = offsets + coord;
        if (resolve_read_oob(logical_coord)) {
            MMAType out;
            out.clear();
            return out;
        }
        assert((logical_coord[-2] % MMAType::ROWS) == 0 && "MMAAlignedView::load_from requires an MMA row origin");
        assert((logical_coord[-1] % MMAType::COLS) == 0 && "MMAAlignedView::load_from requires an MMA col origin");
        const int word_index = index(logical_coord);
        MMAType out;
        if constexpr (SharedMem) {
            out.template load_from_shared<S>(&ptr[word_index]);
        } else {
            out.template load_from<Policy>(&ptr[word_index]);
        }
        return out;
    }

    // shared views without OOB policy: SharedRd::Relaxed load at the caller's lane index (MMAMatrix::load_from_shared_at)
    DEVICE_HOST inline MMAType load_from_lane(const coord_t& coord, int lane) const noexcept
        requires(A == Access::READ && SharedMem && !HasOOBPolicy) {
        MMAType out;
        out.load_from_shared_at(&ptr[index(offsets + coord)], lane);
        return out;
    }

    HOST inline float get_elem(const coord_t& coord) const noexcept
        requires(A == Access::READ) {
        auto logical_coord = offsets + coord;
        if (resolve_read_oob(logical_coord)) {
            return 0.0f;
        }
        const auto matrix_coord = matrix_origin_coord(logical_coord);
        const int word_index = index(matrix_coord);

        MMAType out;
        if constexpr (SharedMem) {
            out.load_from_shared(&ptr[word_index]);
        } else {
            out.load_from(&ptr[word_index]);
        }
        return out.get_elem(logical_coord[-2] % MMAType::ROWS, logical_coord[-1] % MMAType::COLS);
    }

    template <CacheWr Policy = CacheWr::WB>
    DEVICE_HOST inline void store_to(const coord_t& coord, const MMAType& value) const noexcept
        requires(A == Access::WRITE) {
        const auto logical_coord = offsets + coord;
        if (mask_write_oob(logical_coord)) {
            return;
        }
        assert((logical_coord[-2] % MMAType::ROWS) == 0 && "MMAAlignedView::store_to requires an MMA row origin");
        assert((logical_coord[-1] % MMAType::COLS) == 0 && "MMAAlignedView::store_to requires an MMA col origin");
        const int word_index = index(logical_coord);
        if constexpr (SharedMem) {
            value.store_to_shared(&ptr[word_index]);
        } else {
            value.template store_to<Policy>(&ptr[word_index]);
        }
    }

    DEVICE_HOST inline void accumulate_to(const coord_t& coord, const MMAType& value) const noexcept
        requires(A == Access::WRITE && !SharedMem) {
        static_assert(T == DType::F16,
                      "MMAAlignedView::accumulate_to is only implemented for FP16 MMA matrices");
        const auto logical_coord = offsets + coord;
        if (mask_write_oob(logical_coord)) {
            return;
        }
        assert((logical_coord[-2] % MMAType::ROWS) == 0 && "MMAAlignedView::accumulate_to requires an MMA row origin");
        assert((logical_coord[-1] % MMAType::COLS) == 0 && "MMAAlignedView::accumulate_to requires an MMA col origin");
        const int word_index = index(logical_coord);
        value.accumulate_to(&ptr[word_index]);
    }

    HOST inline void set_elem(const coord_t& coord, float elem_value) const noexcept
        requires(A == Access::WRITE) {
        const auto logical_coord = offsets + coord;
        if (mask_write_oob(logical_coord)) {
            return;
        }
        const auto matrix_coord = matrix_origin_coord(logical_coord);
        const int word_index = index(matrix_coord);

        MMAType value;
        if constexpr (SharedMem) {
            value.load_from_shared(&ptr[word_index]);
        } else {
            value.load_from(&ptr[word_index]);
        }
        value.set_elem(logical_coord[-2] % MMAType::ROWS, logical_coord[-1] % MMAType::COLS, elem_value);
        if constexpr (SharedMem) {
            value.store_to_shared(&ptr[word_index]);
        } else {
            value.store_to(&ptr[word_index]);
        }
    }

    // Tile index (tile-row-major over the leading dims and the tile grid) of an in-bounds logical coordinate. The accessors
    // require non-negative coordinates; stating that (assume) lets the compiler use shifts / masks for the tile div / mod and
    // keep exact folds such as (16 m) / 16 = m (signed arithmetic, no unsigned wrap-around).
    DEVICE_HOST static void assume_nonneg(const coord_t& c) noexcept {
#if defined(__CUDA_ARCH__)
        static_for<Rank>([&]<int i>() { __builtin_assume(c[i] >= 0); });
#else
        (void)c;
#endif
    }
    DEVICE_HOST int tile_index_nn(const coord_t& lc) const noexcept {
        assume_nonneg(lc);
        int result = 0;
        if constexpr (Rank > 2) {
            static_for<Rank - 2>([&]<int i>() {
                result = result * dims[i] + lc[i];
            });
        }
        result = result * (dims[-2] / MMAType::ROWS) + lc[-2] / MMAType::ROWS;
        result = result * (dims[-1] / MMAType::COLS) + lc[-1] / MMAType::COLS;
        return result;
    }

    // Word of the packed element group at the (in-bounds) logical coordinate: tile * dwords + MMAMatrix::packed_word.
    DEVICE_HOST int packed_word_index(const coord_t& lc) const noexcept {
        assume_nonneg(lc);
        return tile_index_nn(lc) * MMAType::dwords() +
               int(MMAType::packed_word(unsigned(lc[-2] % MMAType::ROWS), unsigned(lc[-1] % MMAType::COLS)));
    }

    // Byte offset of the element at the (in-bounds) coordinate (relative to data()).
    DEVICE_HOST int elem_byte_offset(const coord_t& coord) const noexcept {
        const auto lc = offsets + coord;
        assume_nonneg(lc);
        return tile_index_nn(lc) * MMAType::size() +
               int(MMAType::elem_byte(unsigned(lc[-2] % MMAType::ROWS), unsigned(lc[-1] % MMAType::COLS)));
    }

    DEVICE_HOST inline uint load_packed_from(const coord_t& coord) const noexcept
        requires(A == Access::READ) {
        auto logical_coord = offsets + coord;
        if (resolve_read_oob(logical_coord)) {
            return 0u;
        }
        assert(((Layout == MatrixLayout::A ? logical_coord[-1] : logical_coord[-2]) % num_packed_elements(T)) == 0 &&
               "MMAAlignedView::load_packed_from requires a packed-aligned coordinate");
        return ptr[packed_word_index(logical_coord)];
    }

    DEVICE_HOST inline void store_packed_to(const coord_t& coord, uint value) const noexcept
        requires(A == Access::WRITE) {
        const auto logical_coord = offsets + coord;
        if (mask_write_oob(logical_coord)) {
            return;
        }
        assert(((Layout == MatrixLayout::A ? logical_coord[-1] : logical_coord[-2]) % num_packed_elements(T)) == 0 &&
               "MMAAlignedView::store_packed_to requires a packed-aligned coordinate");
        ptr[packed_word_index(logical_coord)] = value;
    }

    // Sub-word store: sizeof(U) bytes = the consecutive elements of one packed group starting at coord (e.g. two e4m3 codes
    // as a uint16_t at an even column of an F8 A view).
    template <typename U>
    DEVICE_HOST inline void store_elems_to(const coord_t& coord, U value) const noexcept
        requires(A == Access::WRITE && sizeof(U) < sizeof(uint)) {
        const auto logical_coord = offsets + coord;
        if (mask_write_oob(logical_coord)) {
            return;
        }
        store_at_byte(elem_byte_offset(coord), value);
    }

    // Accumulator-fragment cursor (A-layout views): the m16n16 fp16 accumulator held by a warp at the tile-aligned origin
    // (coord[-2] % 16 == 0, coord[-1] % 16 == 0) has lane L's register i at element (row + L/4 + 8 (i & 1),
    // col + 2 (L % 4) + 8 (i >> 1)). frag_c_base(origin, lane) is the byte offset of its register 0 element (computed once per
    // lane); frag_c_byte(i) is the compile-time byte distance of register i from it; store_at_byte writes there. An epilogue
    // that converts the fragment to this view's element type stores every register with one add of a constant.
    DEVICE_HOST int frag_c_base(const coord_t& origin, int lane) const noexcept
        requires(Layout == MatrixLayout::A && MMAType::ROWS == 16) {
        const auto lc = offsets + origin;
        assume_nonneg(lc);
        assert(lc[-2] % 16 == 0 && lc[-1] % 16 == 0 && "frag_c_base requires a 16 x 16 aligned origin");
#if defined(__CUDA_ARCH__)
        __builtin_assume(lc[-2] % 16 == 0);
        __builtin_assume(lc[-1] % 16 == 0);
#endif
        return tile_index_nn(lc) * MMAType::size() +
               int(MMAType::elem_byte(unsigned(lane) / 4u, unsigned(lc[-1] % MMAType::COLS) + 2u * (unsigned(lane) % 4u)));
    }
    DEVICE_HOST static constexpr int frag_c_byte(int i) noexcept
        requires(Layout == MatrixLayout::A && MMAType::ROWS == 16) {
        return int(MMAType::elem_byte(8u * unsigned(i & 1), 8u * unsigned(i >> 1)) - MMAType::elem_byte(0u, 0u));
    }
    template <typename U>
    DEVICE_HOST inline void store_at_byte(int byte_offset, U value) const noexcept
        requires(A == Access::WRITE) {
        *reinterpret_cast<U*>(reinterpret_cast<unsigned char*>(ptr) + byte_offset) = value;
    }

    template <int... Extents>
    DEVICE_HOST auto slice(const coord_t& offsets_in = {}) const
        requires(sizeof...(Extents) == rank()) {
        assert(offsets_in[-1] % MMAType::COLS == 0 && "last dimension must be divisible by MMAType::COLS");
        assert(offsets_in[-2] % MMAType::ROWS == 0 && "dimension -2 must be divisible by MMAType::ROWS");

        self_t out = *this;
        out.offsets = offsets_in;
        using sliced_layout_t = mlbased_core::Layout<Extents...>;
        return NativeViewImpl<T, Layout, sliced_layout_t, self_t>{out};
    }
};

template <DType T,
          MatrixLayout L,
          Access A,
          int Rank,
          typename OOBPolicies,
          InterleaveAxis IA = default_interleave_axis_v<L>,
          bool SharedMem = false>
using MMAAlignedViewL = MMAAlignedView<T, L, Rank, A, OOBPolicies, IA, SharedMem>;

template <DType T,
          int Rank,
          Access A,
          typename OOBPolicies,
          InterleaveAxis IA = default_interleave_axis_v<MatrixLayout::A>,
          bool SharedMem = false>
using MMAAlignedViewA = MMAAlignedView<T, MatrixLayout::A, Rank, A, OOBPolicies, IA, SharedMem>;

template <DType T,
          int Rank,
          Access A,
          typename OOBPolicies,
          InterleaveAxis IA = default_interleave_axis_v<MatrixLayout::B>,
          bool SharedMem = false>
using MMAAlignedViewB = MMAAlignedView<T, MatrixLayout::B, Rank, A, OOBPolicies, IA, SharedMem>;

template <int Rank,
          Access A,
          typename OOBPolicies,
          InterleaveAxis IA = default_interleave_axis_v<MatrixLayout::A>,
          bool SharedMem = false>
using HMMAAlignedViewA = MMAAlignedViewA<DType::F16, Rank, A, OOBPolicies, IA, SharedMem>;

template <int Rank,
          Access A,
          typename OOBPolicies,
          InterleaveAxis IA = default_interleave_axis_v<MatrixLayout::B>,
          bool SharedMem = false>
using HMMAAlignedViewB = MMAAlignedViewB<DType::F16, Rank, A, OOBPolicies, IA, SharedMem>;

template <DType T,
          MatrixLayout L,
          int Rank,
          typename OOB = typename DefaultOutOfBoundsPoliciesRd<Rank>::type,
          InterleaveAxis IA = default_interleave_axis_v<L>,
          bool SharedMem = false>
using MMAAlignedViewRd = MMAAlignedView<T, L, Rank, Access::READ, OOB, IA, SharedMem>;

template <DType T,
          MatrixLayout L,
          int Rank,
          typename OOB = typename DefaultOutOfBoundsPoliciesWr<Rank>::type,
          InterleaveAxis IA = default_interleave_axis_v<L>,
          bool SharedMem = false>
using MMAAlignedViewWr = MMAAlignedView<T, L, Rank, Access::WRITE, OOB, IA, SharedMem>;

template <MatrixLayout L,
          int Rank,
          typename OOB = typename DefaultOutOfBoundsPoliciesRd<Rank>::type,
          InterleaveAxis IA = default_interleave_axis_v<L>,
          bool SharedMem = false>
using HMMAAlignedViewRd = MMAAlignedViewRd<DType::F16, L, Rank, OOB, IA, SharedMem>;

template <MatrixLayout L,
          int Rank,
          typename OOB = typename DefaultOutOfBoundsPoliciesWr<Rank>::type,
          InterleaveAxis IA = default_interleave_axis_v<L>,
          bool SharedMem = false>
using HMMAAlignedViewWr = MMAAlignedViewWr<DType::F16, L, Rank, OOB, IA, SharedMem>;

template <DType T,
          int Rank,
          typename OOB = typename DefaultOutOfBoundsPoliciesRd<Rank>::type,
          InterleaveAxis IA = default_interleave_axis_v<MatrixLayout::A>,
          bool SharedMem = false>
using MMAAlignedViewARd = MMAAlignedViewRd<T, MatrixLayout::A, Rank, OOB, IA, SharedMem>;

template <DType T,
          int Rank,
          typename OOB = typename DefaultOutOfBoundsPoliciesWr<Rank>::type,
          InterleaveAxis IA = default_interleave_axis_v<MatrixLayout::A>,
          bool SharedMem = false>
using MMAAlignedViewAWr = MMAAlignedViewWr<T, MatrixLayout::A, Rank, OOB, IA, SharedMem>;

template <DType T,
          int Rank,
          typename OOB = typename DefaultOutOfBoundsPoliciesRd<Rank>::type,
          InterleaveAxis IA = default_interleave_axis_v<MatrixLayout::B>,
          bool SharedMem = false>
using MMAAlignedViewBRd = MMAAlignedViewRd<T, MatrixLayout::B, Rank, OOB, IA, SharedMem>;

template <DType T,
          int Rank,
          typename OOB = typename DefaultOutOfBoundsPoliciesWr<Rank>::type,
          InterleaveAxis IA = default_interleave_axis_v<MatrixLayout::B>,
          bool SharedMem = false>
using MMAAlignedViewBWr = MMAAlignedViewWr<T, MatrixLayout::B, Rank, OOB, IA, SharedMem>;

template <int Rank,
          typename OOB = typename DefaultOutOfBoundsPoliciesRd<Rank>::type,
          InterleaveAxis IA = default_interleave_axis_v<MatrixLayout::A>,
          bool SharedMem = false>
using HMMAAlignedViewARd = HMMAAlignedViewRd<MatrixLayout::A, Rank, OOB, IA, SharedMem>;

template <int Rank,
          typename OOB = typename DefaultOutOfBoundsPoliciesWr<Rank>::type,
          InterleaveAxis IA = default_interleave_axis_v<MatrixLayout::A>,
          bool SharedMem = false>
using HMMAAlignedViewAWr = HMMAAlignedViewWr<MatrixLayout::A, Rank, OOB, IA, SharedMem>;

template <int Rank,
          typename OOB = typename DefaultOutOfBoundsPoliciesRd<Rank>::type,
          InterleaveAxis IA = default_interleave_axis_v<MatrixLayout::B>,
          bool SharedMem = false>
using HMMAAlignedViewBRd = HMMAAlignedViewRd<MatrixLayout::B, Rank, OOB, IA, SharedMem>;

template <int Rank,
          typename OOB = typename DefaultOutOfBoundsPoliciesWr<Rank>::type,
          InterleaveAxis IA = default_interleave_axis_v<MatrixLayout::B>,
          bool SharedMem = false>
using HMMAAlignedViewBWr = HMMAAlignedViewWr<MatrixLayout::B, Rank, OOB, IA, SharedMem>;

template <MatrixLayout L,
          InterleaveAxis IA,
          int Rank,
          typename OOB = typename DefaultOutOfBoundsPoliciesRd<Rank>::type,
          bool SharedMem = false>
using HMMAAlignedViewTiledRd = HMMAAlignedViewRd<L, Rank, OOB, IA, SharedMem>;

template <MatrixLayout L,
          InterleaveAxis IA,
          int Rank,
          typename OOB = typename DefaultOutOfBoundsPoliciesWr<Rank>::type,
          bool SharedMem = false>
using HMMAAlignedViewTiledWr = HMMAAlignedViewWr<L, Rank, OOB, IA, SharedMem>;

template <int Rank,
          Access A,
          typename OOBPolicies,
          InterleaveAxis IA = default_interleave_axis_v<MatrixLayout::A>>
using HSharedMMAAlignedViewA = HMMAAlignedViewA<Rank, A, OOBPolicies, IA, true>;

template <int Rank,
          Access A,
          typename OOBPolicies,
          InterleaveAxis IA = default_interleave_axis_v<MatrixLayout::B>>
using HSharedMMAAlignedViewB = HMMAAlignedViewB<Rank, A, OOBPolicies, IA, true>;

template <MatrixLayout L,
          int Rank,
          typename OOB = typename DefaultOutOfBoundsPoliciesRd<Rank>::type,
          InterleaveAxis IA = default_interleave_axis_v<L>>
using HSharedMMAAlignedViewRd = HMMAAlignedViewRd<L, Rank, OOB, IA, true>;

template <MatrixLayout L,
          int Rank,
          typename OOB = typename DefaultOutOfBoundsPoliciesWr<Rank>::type,
          InterleaveAxis IA = default_interleave_axis_v<L>>
using HSharedMMAAlignedViewWr = HMMAAlignedViewWr<L, Rank, OOB, IA, true>;

template <int Rank,
          typename OOB = typename DefaultOutOfBoundsPoliciesRd<Rank>::type,
          InterleaveAxis IA = default_interleave_axis_v<MatrixLayout::A>>
using HSharedMMAAlignedViewARd = HSharedMMAAlignedViewRd<MatrixLayout::A, Rank, OOB, IA>;

template <int Rank,
          typename OOB = typename DefaultOutOfBoundsPoliciesWr<Rank>::type,
          InterleaveAxis IA = default_interleave_axis_v<MatrixLayout::A>>
using HSharedMMAAlignedViewAWr = HSharedMMAAlignedViewWr<MatrixLayout::A, Rank, OOB, IA>;

template <int Rank,
          typename OOB = typename DefaultOutOfBoundsPoliciesRd<Rank>::type,
          InterleaveAxis IA = default_interleave_axis_v<MatrixLayout::B>>
using HSharedMMAAlignedViewBRd = HSharedMMAAlignedViewRd<MatrixLayout::B, Rank, OOB, IA>;

template <int Rank,
          typename OOB = typename DefaultOutOfBoundsPoliciesWr<Rank>::type,
          InterleaveAxis IA = default_interleave_axis_v<MatrixLayout::B>>
using HSharedMMAAlignedViewBWr = HSharedMMAAlignedViewWr<MatrixLayout::B, Rank, OOB, IA>;

template <MatrixLayout L,
          InterleaveAxis IA,
          int Rank,
          typename OOB = typename DefaultOutOfBoundsPoliciesRd<Rank>::type>
using HSharedMMAAlignedViewTiledRd = HSharedMMAAlignedViewRd<L, Rank, OOB, IA>;

template <MatrixLayout L,
          InterleaveAxis IA,
          int Rank,
          typename OOB = typename DefaultOutOfBoundsPoliciesWr<Rank>::type>
using HSharedMMAAlignedViewTiledWr = HSharedMMAAlignedViewWr<L, Rank, OOB, IA>;


#if defined(__CUDACC__)
namespace detail {

template <typename T>
struct is_native_view_impl : std::false_type {};

template <DType T, MatrixLayout L, typename ViewLayout, typename RootView>
struct is_native_view_impl<NativeViewImpl<T, L, ViewLayout, RootView>> : std::true_type {};

template <typename T>
inline constexpr bool is_native_view_impl_v = is_native_view_impl<std::decay_t<T>>::value;

template <typename LayoutT, int... Is>
DEVICE_HOST constexpr auto canonical_layout_impl(std::integer_sequence<int, Is...>) noexcept {
    return mlbased_core::Layout<LayoutT::extent(Is)...>{};
}

template <typename LayoutT>
DEVICE_HOST constexpr auto canonical_layout() noexcept {
    return canonical_layout_impl<LayoutT>(std::make_integer_sequence<int, LayoutT::rank()>{});
}

template <typename A, typename B>
constexpr bool same_static_extents() noexcept {
    if constexpr (A::rank() != B::rank()) {
        return false;
    } else {
        bool same = true;
        static_for<A::rank()>([&]<int i>() {
            if constexpr (A::extent(i) != B::extent(i)) {
                same = false;
            }
        });
        return same;
    }
}

template <DType T, MatrixLayout L, typename LayoutT>
DEVICE_HOST constexpr auto native_copy_matrix_layout() noexcept {
    using CanonicalLayout = decltype(canonical_layout<LayoutT>());
    auto tiled = tile_mma_aligned_view<T, L, CanonicalLayout>();
    auto matrix_layout = tiled.template flatten<0, -3>();
    static_assert(matrix_layout.rank() == 3);
    return matrix_layout;
}

template <typename DstView, typename SrcView>
constexpr bool native_view_async_copy_compatible() noexcept {
    using Dst = std::decay_t<DstView>;
    using Src = std::decay_t<SrcView>;
    if constexpr (!is_native_view_impl_v<Dst> || !is_native_view_impl_v<Src>) {
        return false;
    } else {
        return Dst::Type == Src::Type &&
               Dst::Layout == Src::Layout &&
               same_static_extents<typename Dst::layout_t, typename Src::layout_t>();
    }
}

template <typename RootView>
DEVICE inline bool resolve_async_matrix_data(const RootView& view,
                                             const typename RootView::coord_t& coord,
                                             typename RootView::ptr_t& ptr) {
    using Root = std::decay_t<RootView>;
    if constexpr (Root::HasOOBPolicy) {
        return view.resolve_matrix_data(coord, ptr);
    } else {
        ptr = view.matrix_data(coord);
        return true;
    }
}

template <typename RootView>
DEVICE inline bool resolve_async_matrix_word_offset(const RootView& view,
                                                    const typename RootView::coord_t& coord,
                                                    int& word_offset) {
    using Root = std::decay_t<RootView>;
    if constexpr (Root::HasOOBPolicy) {
        return view.resolve_matrix_word_offset(coord, word_offset);
    } else {
        word_offset = view.matrix_word_offset(coord);
        return true;
    }
}

template <uint WarpCount, typename DstView, typename SrcView, typename Sync>
DEVICE inline void copy_native_view_async(const DstView& dst, const SrcView& src, Sync& sync) {
    using Dst = std::decay_t<DstView>;
    using Src = std::decay_t<SrcView>;
    using MMAType = typename Dst::MMAType;
    constexpr int kCopyBytes = 512;
    constexpr auto matrix_layout = native_copy_matrix_layout<Dst::Type, Dst::Layout, typename Dst::layout_t>();
    constexpr int kMatrixCount = matrix_layout.extent(0);
    constexpr int kWarpCount = static_cast<int>(WarpCount);

    static_assert(kWarpCount > 0, "Native async copies require a positive warp count");
    static_assert((kMatrixCount % kWarpCount) == 0,
                  "Native async copies expect the MMAMatrix count to be divisible by the warp count");
    static_assert(MMAType::size() == kCopyBytes,
                  "Native async copies expect one 512-byte MMAMatrix per tile");
    assert(blockDim.x == WARP_SIZE && "Native async copies require 32 threads per warp group");
    assert(blockDim.y == kWarpCount && "Native async copies require the declared warp count to match blockDim.y");

    auto warp = cooperative_groups::tiled_partition<WARP_SIZE>(cooperative_groups::this_thread_block());
    const int warp_id = static_cast<int>(threadIdx.y);

    static_for<kMatrixCount / kWarpCount>([&]<int matrix_group>() {
        constexpr int kMatrixBase = matrix_group * kWarpCount;
        const int matrix_idx = kMatrixBase + warp_id;
        const auto logical_coord = matrix_layout.root_coords({matrix_idx, 0, 0});
        typename Dst::root_view_t::ptr_t dst_ptr = nullptr;
        if (!resolve_async_matrix_data(dst.root_view, Dst::root_coords(logical_coord), dst_ptr)) {
            return;
        }

        typename Src::root_view_t::ptr_t src_ptr = nullptr;
        if (resolve_async_matrix_data(src.root_view, Src::root_coords(logical_coord), src_ptr)) {
            cuda::memcpy_async(
                warp,
                dst_ptr,
                src_ptr,
                // ParamBuffer bases guarantee 16-byte alignment, not the 512-byte tile size.
                cuda::aligned_size_t<16>(kCopyBytes),
                sync);
        } else {
            MMAType zero{};
            zero.clear();
            if constexpr (Dst::root_view_t::UsesSharedMem) {
                zero.store_to_shared(dst_ptr);
            } else {
                zero.store_to(dst_ptr);
            }
        }
    });
}

template <uint WarpCount, int RunMatrices, typename DstView, typename SrcView, typename Sync>
DEVICE inline void copy_native_view_async_bundled(const DstView& dst, const SrcView& src, Sync& sync) {
    using Dst = std::decay_t<DstView>;
    using Src = std::decay_t<SrcView>;
    using MMAType = typename Dst::MMAType;
    constexpr int kCopyBytes = 512;
    constexpr auto matrix_layout = native_copy_matrix_layout<Dst::Type, Dst::Layout, typename Dst::layout_t>();
    constexpr int kMatrixCount = matrix_layout.extent(0);
    constexpr int kWarpCount = static_cast<int>(WarpCount);
    constexpr int kMatrixDwords = MMAType::dwords();
    constexpr int kRunCount = kMatrixCount / RunMatrices;

    static_assert(kWarpCount > 0, "Native async copies require a positive warp count");
    static_assert(RunMatrices > 1, "Bundled native async copies require at least two matrices per run");
    static_assert((kMatrixCount % RunMatrices) == 0,
                  "Bundled native async copies expect an integral number of matrix runs");
    static_assert((kRunCount % kWarpCount) == 0,
                  "Bundled native async copies expect run count to be divisible by warp count");
    static_assert(MMAType::size() == kCopyBytes,
                  "Native async copies expect one 512-byte MMAMatrix per tile");
    assert(blockDim.x == WARP_SIZE && "Native async copies require 32 threads per warp group");
    assert(blockDim.y == kWarpCount && "Native async copies require the declared warp count to match blockDim.y");

    auto warp = cooperative_groups::tiled_partition<WARP_SIZE>(cooperative_groups::this_thread_block());
    const int warp_id = static_cast<int>(threadIdx.y);

    auto copy_one_matrix = [&](int matrix_idx) {
        const auto logical_coord = matrix_layout.root_coords({matrix_idx, 0, 0});
        typename Dst::root_view_t::ptr_t dst_ptr = nullptr;
        if (!resolve_async_matrix_data(dst.root_view, Dst::root_coords(logical_coord), dst_ptr)) {
            return;
        }

        typename Src::root_view_t::ptr_t src_ptr = nullptr;
        if (resolve_async_matrix_data(src.root_view, Src::root_coords(logical_coord), src_ptr)) {
            cuda::memcpy_async(
                warp,
                dst_ptr,
                src_ptr,
                cuda::aligned_size_t<16>(kCopyBytes),
                sync);
        } else {
            MMAType zero{};
            zero.clear();
            if constexpr (Dst::root_view_t::UsesSharedMem) {
                zero.store_to_shared(dst_ptr);
            } else {
                zero.store_to(dst_ptr);
            }
        }
    };

    static_for<kRunCount / kWarpCount>([&]<int run_group>() {
        constexpr int kRunBase = run_group * kWarpCount;
        const int run_idx = kRunBase + warp_id;
        const int matrix_base = run_idx * RunMatrices;

        typename Dst::root_view_t::ptr_t dst_base = nullptr;
        typename Src::root_view_t::ptr_t src_base = nullptr;
        int prev_dst_word = 0;
        int prev_src_word = 0;
        bool valid_contiguous_run = true;

        static_for<RunMatrices>([&]<int run_offset>() {
            if (!valid_contiguous_run) {
                return;
            }

            const int matrix_idx = matrix_base + run_offset;
            const auto logical_coord = matrix_layout.root_coords({matrix_idx, 0, 0});
            int dst_word = 0;
            int src_word = 0;
            if (!resolve_async_matrix_word_offset(dst.root_view, Dst::root_coords(logical_coord), dst_word) ||
                !resolve_async_matrix_word_offset(src.root_view, Src::root_coords(logical_coord), src_word)) {
                valid_contiguous_run = false;
                return;
            }

            if constexpr (run_offset == 0) {
                dst_base = dst.root_view.ptr + dst_word;
                src_base = src.root_view.ptr + src_word;
            } else if (dst_word != prev_dst_word + kMatrixDwords ||
                       src_word != prev_src_word + kMatrixDwords) {
                valid_contiguous_run = false;
                return;
            }

            prev_dst_word = dst_word;
            prev_src_word = src_word;
        });

        if (valid_contiguous_run) {
            cuda::memcpy_async(
                warp,
                dst_base,
                src_base,
                cuda::aligned_size_t<16>(RunMatrices * kCopyBytes),
                sync);
        } else {
            static_for<RunMatrices>([&]<int run_offset>() {
                copy_one_matrix(matrix_base + run_offset);
            });
        }
    });
}

template <typename TensorViewT>
DEVICE inline bool resolve_tensor_view_word_data(const TensorViewT& view,
                                                 IVec<std::decay_t<TensorViewT>::rank()> coord,
                                                 typename std::decay_t<TensorViewT>::ptr_t& ptr)
    requires(std::decay_t<TensorViewT>::access() == Access::READ) {
    using View = std::decay_t<TensorViewT>;
    bool valid = true;
    static_for<View::rank()>([&]<int j>() {
        if (!valid) {
            return;
        }

        const int len = view.extent(j);
        if (len == 1) {
            coord[j] = 0;
            return;
        }

        if (coord[j] >= 0 && coord[j] < len) {
            return;
        }

        constexpr auto policy = View::oob_policies_t::get(j);
        if constexpr (policy == OutOfBoundsPolicyRd::Clamp) {
            coord[j] = coord[j] < 0 ? 0 : (len - 1);
        } else if constexpr (policy == OutOfBoundsPolicyRd::Mirror) {
            coord[j] = View::mirror_index(coord[j], len);
        } else {
            valid = false;
        }
    });

    if (!valid) {
        ptr = nullptr;
        return false;
    }

    ptr = &view.ptr[view.index(coord)];
    return true;
}

template <uint WarpCount, typename DstView, typename SrcView>
DEVICE inline void copy_tensor_view_to_native_words_async(const DstView& dst, const SrcView& src) {
    using Dst = std::decay_t<DstView>;
    using Src = std::decay_t<SrcView>;
    using SrcTensorView = typename Src::tensor_view_t;
    using SrcLayout = typename Src::layout_t;
    using DstLayout = typename Dst::layout_t;
    using MMAType = typename Dst::MMAType;

    constexpr int kWarpCount = static_cast<int>(WarpCount);
    constexpr auto matrix_layout = native_copy_matrix_layout<Dst::Type, Dst::Layout, DstLayout>();
    constexpr auto word_layout = decltype(MMAType::template tile_layout<>().template split<-1, WARP_SIZE>()){};
    constexpr int kMatrixCount = matrix_layout.extent(0);
    constexpr int kWordCount = kMatrixCount * MMAType::dwords();
    constexpr int kThreadCount = kWarpCount * WARP_SIZE;
    constexpr int kMaxCopiesPerThread = (kWordCount + kThreadCount - 1) / kThreadCount;

    static_assert(kWarpCount > 0, "Tensor-view async copies require a positive warp count");
    static_assert(is_native_view_impl_v<Dst>, "Tensor-view async copy destination must be a native view");
    static_assert(Dst::Layout == MatrixLayout::A,
                  "Tensor-view async copy currently supports only A-layout destinations");
    static_assert(Dst::access() == Access::WRITE,
                  "Tensor-view async copy destination must be writable");
    static_assert(Dst::root_view_t::UsesSharedMem,
                  "Tensor-view async copy destination must be shared memory");
    static_assert(SrcTensorView::access() == Access::READ,
                  "Tensor-view async copy source must be readable");
    static_assert(SrcTensorView::Type == Dst::Type,
                  "Tensor-view async copy source and destination types must match");
    static_assert(same_static_extents<SrcLayout, DstLayout>(),
                  "Tensor-view async copy source and destination extents must match");
    static_assert(kMaxCopiesPerThread <= 16,
                  "Tensor-view async copy currently expects at most 16 cp.async operations per thread");
    assert(blockDim.x == WARP_SIZE && "Tensor-view async copies require 32 threads per warp group");
    assert(blockDim.y == kWarpCount && "Tensor-view async copies require blockDim.y to match WarpCount");

    const int linear_thread = static_cast<int>(threadIdx.y) * WARP_SIZE + static_cast<int>(threadIdx.x);
    static_for<kMaxCopiesPerThread>([&]<int copy_iter>() {
        constexpr int kBase = copy_iter * kThreadCount;
        const int word_idx = kBase + linear_thread;
        if (word_idx >= kWordCount) {
            return;
        }

        const int matrix_idx = word_idx / MMAType::dwords();
        const int matrix_word = word_idx - matrix_idx * MMAType::dwords();
        const int lane = matrix_word / MMAType::NUM_REGS;
        const int reg = matrix_word - lane * MMAType::NUM_REGS;

        auto logical_coord = matrix_layout.root_coords({matrix_idx, 0, 0});
        const auto word_coord = word_layout.root_coords({reg, lane, 0});
        logical_coord[-2] += word_coord[0];
        logical_coord[-1] += word_coord[1];

        typename Dst::root_view_t::ptr_t dst_matrix_ptr = nullptr;
        if (!resolve_async_matrix_data(dst.root_view,
                                       Dst::root_coords(matrix_layout.root_coords({matrix_idx, 0, 0})),
                                       dst_matrix_ptr)) {
            return;
        }
        uint32_t* dst_word_ptr = reinterpret_cast<uint32_t*>(dst_matrix_ptr + matrix_word);

        auto src_coord = Src::root_coords(logical_coord);
        src_coord += src.offsets;

        typename SrcTensorView::ptr_t src_word_ptr = nullptr;
        if (resolve_tensor_view_word_data(src.parent, src_coord, src_word_ptr)) {
            _cp_async_ca_shared_global_4(dst_word_ptr, reinterpret_cast<const uint32_t*>(src_word_ptr));
        } else {
            _store_zero_shared_u32(dst_word_ptr);
        }
    });

    _cp_async_commit_group();
}

DEVICE inline void wait_tensor_view_async_copy() {
    _cp_async_wait_group_0();
}

} // namespace detail

/**
 * @brief Enqueue a cooperative global-to-shared native-layout copy.
 * @param[out] dst Writable shared-memory view.
 * @param[in] src Readable global-memory view with matching type and extents.
 * @param[in,out] sync Barrier or pipeline tracking copy completion; the caller waits before consuming dst.
 * @pre All WarpCount warps participate with blockDim == (32, WarpCount, 1).
 */
template <uint WarpCount, typename DstView, typename SrcView, typename Sync>
DEVICE inline void copy_gtos(const DstView& dst, const SrcView& src, Sync& sync)
    requires(detail::native_view_async_copy_compatible<DstView, SrcView>() &&
             std::decay_t<DstView>::access() == Access::WRITE &&
             std::decay_t<SrcView>::access() == Access::READ &&
             std::decay_t<DstView>::UsesSharedMem &&
             !std::decay_t<SrcView>::UsesSharedMem) {
    detail::copy_native_view_async<WarpCount>(dst, src, sync);
}

/**
 * @brief Enqueue a global-to-shared native copy, bundling contiguous runs of RunMatrices tiles.
 * @param[out] dst Writable shared-memory view.
 * @param[in] src Readable global-memory view with matching type and extents.
 * @param[in,out] sync Barrier or pipeline tracking copy completion; the caller waits before consuming dst.
 * @pre All WarpCount warps participate with blockDim == (32, WarpCount, 1).
 */
template <uint WarpCount, int RunMatrices, typename DstView, typename SrcView, typename Sync>
DEVICE inline void copy_gtos_bundled(const DstView& dst, const SrcView& src, Sync& sync)
    requires(detail::native_view_async_copy_compatible<DstView, SrcView>() &&
             std::decay_t<DstView>::access() == Access::WRITE &&
             std::decay_t<SrcView>::access() == Access::READ &&
             std::decay_t<DstView>::UsesSharedMem &&
             !std::decay_t<SrcView>::UsesSharedMem) {
    detail::copy_native_view_async_bundled<WarpCount, RunMatrices>(dst, src, sync);
}

/**
 * @brief Enqueue global tensor words into an interleaved shared native layout.
 * @param[out] dst Writable A-layout shared-memory native view.
 * @param[in] src Readable global tensor slice with matching type and extents.
 * @pre All WarpCount warps participate; wait_gtos_tensor_view_interleave precedes consumption.
 */
template <uint WarpCount, typename DstView, typename SrcView>
DEVICE inline void copy_gtos_tensor_view_interleave(const DstView& dst, const SrcView& src)
    requires(detail::is_native_view_impl_v<DstView> &&
             requires { typename std::decay_t<SrcView>::tensor_view_t; }) {
    detail::copy_tensor_view_to_native_words_async<WarpCount>(dst, src);
}

/**
 * @brief Wait for this thread's interleaved global-to-shared copies.
 * @pre Every producer calls this before a CTA barrier publishes data to other threads.
 */
DEVICE inline void wait_gtos_tensor_view_interleave() {
    detail::wait_tensor_view_async_copy();
}

/**
 * @brief Copy a shared native layout to global memory using the cooperative copy path.
 * @param[out] dst Writable global-memory view.
 * @param[in] src Readable shared-memory view with matching type and extents.
 * @param[in,out] sync Barrier or pipeline tracking copy completion.
 * @pre All WarpCount warps participate after shared-memory producers have synchronized.
 */
template <uint WarpCount, typename DstView, typename SrcView, typename Sync>
DEVICE inline void copy_stog(const DstView& dst, const SrcView& src, Sync& sync)
    requires(detail::native_view_async_copy_compatible<DstView, SrcView>() &&
             std::decay_t<DstView>::access() == Access::WRITE &&
             std::decay_t<SrcView>::access() == Access::READ &&
             !std::decay_t<DstView>::UsesSharedMem &&
             std::decay_t<SrcView>::UsesSharedMem) {
    detail::copy_native_view_async<WarpCount>(dst, src, sync);
}
#endif

} // namespace mlbased_core

#endif // CUPHY_ML_CHEST_MODEL_CORE_NATIVE_VIEW_HPP
