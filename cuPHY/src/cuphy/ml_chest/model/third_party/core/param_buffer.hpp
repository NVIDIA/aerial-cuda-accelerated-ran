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

#ifndef CUPHY_ML_CHEST_MODEL_CORE_PARAM_BUFFER_HPP
#define CUPHY_ML_CHEST_MODEL_CORE_PARAM_BUFFER_HPP

#include "native_view.hpp"
#include "tensor_view.hpp"
#include <array>


namespace mlbased_core {

// ML ChEst extension: a ParamView read at the caller's warp lane (no %laneid read): a shared-memory view loads each tile with the
// relaxed 16 B ld.shared of MMAMatrix::load_from_shared_at, a global view with the read-only path (load_from_global_nc_at; data
// no kernel writes while the reader runs).  The root view of a native view: slice / split / permute / unsqueeze / flatten / squeeze
// transform it, Tensor::load_from loads the whole (transformed) view, load_from(coord) one tile (the per-fragment form).
template <class PV>
struct ParamLaneView {
    static constexpr DType Type = PV::Type;
    static constexpr MatrixLayout Layout = PV::Layout;
    static constexpr bool UsesSharedMem = PV::UsesSharedMem;
    static constexpr bool HasOOBPolicy = false;
    using MMAType = typename PV::MMAType;
    using layout_t = typename PV::layout_t;
    using coord_t = typename PV::coord_t;
    using self_t = ParamLaneView<PV>;

    PV view;
    int lane;

    DEVICE_HOST ParamLaneView(const PV& v, int lane_id) : view(v), lane(lane_id) {}

    DEVICE_HOST static constexpr int rank() { return PV::rank(); }
    DEVICE_HOST static constexpr Access access() { return Access::READ; }
    DEVICE_HOST static constexpr int extent(int i) { return PV::extent(i); }
    DEVICE_HOST static constexpr int num_elements() { return PV::num_elements(); }
    DEVICE_HOST static constexpr size_t size() { return PV::size(); }

    template <CacheRd Policy = CacheRd::CA, SharedRd S = SharedRd::Relaxed>
    DEVICE_HOST MMAType load_from(const coord_t& tensor_coord) const noexcept {
        return view.load_from_lane(tensor_coord, lane);
    }

    // the whole view as a native view (identity layout): the base of the transformations
    DEVICE_HOST auto native() const noexcept { return NativeViewImpl<Type, Layout, layout_t, self_t>(*this); }

    template <int... SliceExtents>
    DEVICE_HOST auto slice(const coord_t& offsets_in = {}) const
        requires(sizeof...(SliceExtents) == rank()) {
        self_t out = *this;
        out.view.offsets = offsets_in;
        return NativeViewImpl<Type, Layout, mlbased_core::Layout<SliceExtents...>, self_t>(out);
    }
    template <int Dim>
    DEVICE_HOST auto unsqueeze() const noexcept { return native().template unsqueeze<Dim>(); }
    template <int Dim>
    DEVICE_HOST auto squeeze() const noexcept { return native().template squeeze<Dim>(); }
    template <int... PermOrder>
    DEVICE_HOST auto permute() const noexcept { return native().template permute<PermOrder...>(); }
    template <int Dim>
    DEVICE_HOST auto flatten() const noexcept { return native().template flatten<Dim>(); }
    template <int Start, int End>
    DEVICE_HOST auto flatten() const noexcept { return native().template flatten<Start, End>(); }
    template <int Dim, int SplitSize>
    DEVICE_HOST auto split() const noexcept { return native().template split<Dim, SplitSize>(); }
};

template <DType T, MatrixLayout L, int... SIZE> struct alignas(16) ParamBuffer {
    static constexpr DType        Type   = T;
    static constexpr MatrixLayout Layout = L;

    DEVICE_HOST static constexpr int rank() { return sizeof...(SIZE); }

    DEVICE_HOST static constexpr int num_elements() { return (SIZE * ...); }

    DEVICE_HOST static constexpr int extent(int i) {
        constexpr IVec<rank()> extents = {SIZE...};
        return extents[i];
    }

    DEVICE_HOST static constexpr bool tensor_compatible() {
        if constexpr (rank() <= 1) {
            return false;
        } else {
            constexpr IVec<rank()> extents = {SIZE...};
            return (extents[rank() - 2] % MMAMatrix<T, L>::ROWS == 0) &&
                   (extents[rank() - 1] % MMAMatrix<T, L>::COLS == 0);
        }
    }

	std::array<uint, num_elements() / num_packed_elements(T)> storage;

    DEVICE_HOST static constexpr size_t size() {
        return (num_elements() / num_packed_elements(T)) * sizeof(uint);
    }

    DEVICE_HOST inline auto get_view_rd() const {
        if constexpr (tensor_compatible()) {
            return ParamView<T, L, Access::READ, SIZE...>(storage.data());
        } else {
            constexpr IVec<rank()> dims = {SIZE...};
            return TensorViewRd<T, rank()>(storage.data(), dims);
        }
    }

    DEVICE_HOST inline auto get_view_wr() {
        if constexpr (tensor_compatible()) {
            return ParamView<T, L, Access::WRITE, SIZE...>(storage.data());
        } else {
            constexpr IVec<rank()> dims = {SIZE...};
            return TensorViewWr<T, rank()>(storage.data(), dims);
        }
    }

    // ML ChEst extension: the view of a buffer that lives in shared memory (a parameter block staged into smem as a whole: the
    // members' tiles are read with shared loads)
    DEVICE_HOST inline auto get_view_rd_shared() const requires(tensor_compatible()) {
        return ParamSharedView<T, L, SIZE...>(storage.data());
    }

    // the native read view of the buffer (tinlayout ParamBuffer::get_view_rd): slice / split / permute / unsqueeze it, load whole
    // tensors from it (Tensor::load_from)
    DEVICE_HOST inline auto get_view() const { return get_view_rd(); }

    // ML ChEst extension: the native read view at the caller's warp lane (ParamLaneView: per-tile 16 B loads at that lane, no
    // %laneid read) of a buffer in global memory (read-only path) / of a buffer staged into shared memory (relaxed shared loads:
    // the staging is ordered by the caller's barrier).  E.g. W.load_from(p.w.get_view_shared(lane).template slice<...>(...)
    // .template permute<...>()); get_view_shared(lane).load_from(coord) is one tile (the former load_from_lane(coord, lane)).
    DEVICE_HOST inline auto get_view(int lane) const requires(tensor_compatible()) {
        return ParamLaneView<ParamView<T, L, Access::READ, SIZE...>>(get_view_rd(), lane);
    }

    DEVICE_HOST inline auto get_view_shared(int lane) const requires(tensor_compatible()) {
        return ParamLaneView<ParamSharedView<T, L, SIZE...>>(get_view_rd_shared(), lane);
    }

    DEVICE_HOST inline const uint *data() const { return storage.data(); }

    DEVICE_HOST inline uint *data() { return storage.data(); }

#if defined(__CUDA_ARCH__)
    DEVICE int &operator*() = delete;
#endif
};

template <MatrixLayout L, int... SIZE> using HParamBuffer = ParamBuffer<DType::F16, L, SIZE...>;
template <int... SIZE> using HParamBufferA = HParamBuffer<MatrixLayout::A, SIZE...>;
template <int... SIZE> using HParamBufferB = HParamBuffer<MatrixLayout::B, SIZE...>;

template <DType T, int... SIZE> using ParamBufferA = ParamBuffer<T, MatrixLayout::A, SIZE...>;
template <DType T, int... SIZE> using ParamBufferB = ParamBuffer<T, MatrixLayout::B, SIZE...>;

template <MatrixLayout L, int... SIZE> using QParamBuffer = ParamBuffer<DType::F8, L, SIZE...>;
template <int... SIZE> using QParamBufferA = QParamBuffer<MatrixLayout::A, SIZE...>;
template <int... SIZE> using QParamBufferB = QParamBuffer<MatrixLayout::B, SIZE...>;

template <DType TargetType>
HOST inline int bmma_weight_input_source_index(int logical_k) {
    if constexpr (TargetType == DType::F8) {
        return inverse_mixed_fp8_a_k_source_index(logical_k);
    } else {
        return logical_k;
    }
}

HOST inline float load_row_major_weight_elem(const uint* src_row_major,
                                             int row,
                                             int col,
                                             int cols,
                                             WeightSourceFormat source_format) {
    if (source_format == WeightSourceFormat::F8) {
        const size_t flat_index = static_cast<size_t>(row) * static_cast<size_t>(cols) +
                                  static_cast<size_t>(col);
        const uint packed = src_row_major[flat_index / num_packed_elements(DType::F8)];
        const uint8_t fp8 =
            static_cast<uint8_t>((packed >> (8 * (flat_index % num_packed_elements(DType::F8)))) & 0xFFu);
        return detail::fp8_e4m3_to_float(fp8);
    }

    const size_t flat_index = static_cast<size_t>(row) * static_cast<size_t>(cols) +
                              static_cast<size_t>(col);
    const half2 packed = bitcast<half2>(
        src_row_major[flat_index / num_packed_elements(DType::F16)]);
    return __half2float((flat_index & 1u) == 0u ? packed.x : packed.y);
}

HOST inline float load_row_major_f16_vector_elem(const uint* src_row_major, int index) {
    const half2 packed = bitcast<half2>(src_row_major[index / num_packed_elements(DType::F16)]);
    return __half2float((index & 1) == 0 ? packed.x : packed.y);
}

HOST inline float load_row_major_weight_elem_mixed_fp8_a(const uint* src_row_major,
                                                         int row,
                                                         int packed_col,
                                                         int cols,
                                                         WeightSourceFormat source_format) {
    return load_row_major_weight_elem(src_row_major,
                                      row,
                                      mixed_fp8_a_k_source_index(packed_col),
                                      cols,
                                      source_format);
}

template <DType TargetType, int K, int N, typename StoreTile, typename LoadElem>
HOST inline void copy_param_b_tiles_from_logical_loader(StoreTile store_tile, LoadElem load_elem) {
    static_assert(TargetType == DType::F16 || TargetType == DType::F8,
                  "copy_param_b_tiles_from_logical_loader supports F16 and F8 B matrices");

    if constexpr (TargetType == DType::F8) {
        using QWeightMMA = MMAMatrixB<DType::F8>;
        using HWeightMMA = MMAMatrixB<DType::F16>;
        static_assert(QWeightMMA::ROWS == 2 * HWeightMMA::ROWS,
                      "FP8 B tile must cover two FP16 B tiles along K");
        static_assert(QWeightMMA::COLS == HWeightMMA::COLS,
                      "FP8 and FP16 B tiles must have matching N width");
        static_assert((K % QWeightMMA::ROWS) == 0, "K must be FP8 B-tile aligned");
        static_assert((N % QWeightMMA::COLS) == 0, "N must be B-tile aligned");

        for (int k0 = 0; k0 < K; k0 += QWeightMMA::ROWS) {
            for (int n0 = 0; n0 < N; n0 += QWeightMMA::COLS) {
                HWeightMMA lo{};
                HWeightMMA hi{};
                for (int k = 0; k < HWeightMMA::ROWS; ++k) {
                    for (int n = 0; n < HWeightMMA::COLS; ++n) {
                        lo.set_elem(k, n, load_elem(k0 + k, n0 + n));
                        hi.set_elem(k, n, load_elem(k0 + HWeightMMA::ROWS + k, n0 + n));
                    }
                }
                store_tile(k0, n0, h2q(lo, hi));
            }
        }
    } else {
        using WeightMMA = MMAMatrixB<DType::F16>;
        static_assert((K % WeightMMA::ROWS) == 0, "K must be F16 B-tile aligned");
        static_assert((N % WeightMMA::COLS) == 0, "N must be B-tile aligned");

        for (int k0 = 0; k0 < K; k0 += WeightMMA::ROWS) {
            for (int n0 = 0; n0 < N; n0 += WeightMMA::COLS) {
                WeightMMA tile{};
                for (int k = 0; k < WeightMMA::ROWS; ++k) {
                    for (int n = 0; n < WeightMMA::COLS; ++n) {
                        tile.set_elem(k, n, load_elem(k0 + k, n0 + n));
                    }
                }
                store_tile(k0, n0, tile);
            }
        }
    }
}

// Native e4m3/e4m3 mma.sync B packing.  Unlike the legacy helper above,
// this accepts an already-quantized QTensorA operand and therefore must not
// apply h2q's mixed-A K-lane permutation to the static B matrix.
template <int K, int N, typename StoreTile, typename LoadElem>
HOST inline void copy_param_b_tiles_true_fp8_from_logical_loader(StoreTile store_tile,
                                                                 LoadElem load_elem) {
    using QWeightMMA = MMAMatrixB<DType::F8>;
    static_assert((K % QWeightMMA::ROWS) == 0, "K must be FP8 B-tile aligned");
    static_assert((N % QWeightMMA::COLS) == 0, "N must be B-tile aligned");

    for (int k0 = 0; k0 < K; k0 += QWeightMMA::ROWS) {
        for (int n0 = 0; n0 < N; n0 += QWeightMMA::COLS) {
            QWeightMMA tile{};
            for (int k = 0; k < QWeightMMA::ROWS; ++k) {
                for (int n = 0; n < QWeightMMA::COLS; ++n) {
                    tile.set_elem(k, n, load_elem(k0 + k, n0 + n));
                }
            }
            store_tile(k0, n0, tile);
        }
    }
}

template <int K, int N>
HOST inline void copy_param_b_from_row_major_transposed_mixed_fp8_a(
    ParamBuffer<DType::F8, MatrixLayout::B, K, N>& dst,
    const uint* src_row_major,
    WeightSourceFormat source_format = WeightSourceFormat::F16) {
    static_assert(K % 32 == 0,
                  "copy_param_b_from_row_major_transposed_mixed_fp8_a requires K divisible by 32");

    using View = ParamView<DType::F8, MatrixLayout::B, Access::WRITE, K, N>;
    using MMA = typename View::MMAType;

    auto dst_view = dst.get_view_wr();

    auto load_elem = [&](int k, int n) {
        return load_row_major_weight_elem_mixed_fp8_a(src_row_major, n, k, K, source_format);
    };

    for (int k0 = 0; k0 < K; k0 += MMA::ROWS) {
        for (int n0 = 0; n0 < N; n0 += MMA::COLS) {
            MMA tile{};
            for (int k = 0; k < MMA::ROWS; ++k) {
                for (int n = 0; n < MMA::COLS; ++n) {
                    tile.set_elem(k, n, load_elem(k0 + k, n0 + n));
                }
            }
            dst_view.store_to({k0, n0}, tile);
        }
    }
}

template <int K, int N>
HOST inline void copy_param_b_from_row_major_transposed_fp8(
    ParamBuffer<DType::F8, MatrixLayout::B, K, N>& dst,
    const uint* src_row_major,
    WeightSourceFormat source_format = WeightSourceFormat::F16) {
    auto dst_view = dst.get_view_wr();

    auto load_elem = [&](int k, int n) {
        return load_row_major_weight_elem(src_row_major, n, k, K, source_format);
    };
    copy_param_b_tiles_true_fp8_from_logical_loader<K, N>(
        [&](int k0, int n0, const auto& tile) {
            dst_view.store_to({k0, n0}, tile);
        },
        load_elem);
}

} // namespace mlbased_core

#endif // CUPHY_ML_CHEST_MODEL_CORE_PARAM_BUFFER_HPP
