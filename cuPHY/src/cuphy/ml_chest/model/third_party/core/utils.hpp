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

#ifndef CUPHY_ML_CHEST_MODEL_CORE_UTILS_HPP
#define CUPHY_ML_CHEST_MODEL_CORE_UTILS_HPP

#include "oob.h"
#include "tensor.hpp"
#include <cassert>

namespace mlbased_core {

template <int Rank>
inline constexpr uint mma_aligned_rank_v = (Rank >= 3 ? Rank + 1 : Rank);

template <int Rank>
using mma_aligned_coord_t = IVec<mma_aligned_rank_v<Rank>>;

template <DType T,
          MatrixLayout L = MatrixLayout::A,
          InterleaveAxis IA = default_interleave_axis_v<L>,
          int Rank>
DEVICE_HOST constexpr mma_aligned_coord_t<Rank> mma_aligned_dims(const IVec<Rank>& dims) noexcept {
    using MMAType = MMAMatrix<T, L>;
    mma_aligned_coord_t<Rank> out{};
    if constexpr (Rank >= 3) {
        static_for<Rank - 3>([&]<int i>() {
            out[i] = dims[i];
        });
        if constexpr (IA == InterleaveAxis::Rows) {
            out[-4] = dims[-3] / MMAType::SQRT_ROWS;
            out[-3] = dims[-2] / MMAType::SQRT_ROWS;
            out[-2] = MMAType::ROWS;
            out[-1] = dims[-1];
        } else {
            out[-4] = dims[-3] / MMAType::SQRT_COLS;
            out[-3] = dims[-2] / MMAType::SQRT_COLS;
            out[-2] = dims[-1];
            out[-1] = MMAType::COLS;
        }
    } else {
        static_for<Rank>([&]<int i>() {
            out[i] = dims[i];
        });
    }
    return out;
}

DEVICE_HOST constexpr int ceil_div(int value, int divisor) noexcept {
    assert(value >= 0 && "ceil_div requires a non-negative value");
    assert(divisor > 0 && "ceil_div requires a positive divisor");
    return (value == 0) ? 0 : (1 + ((value - 1) / divisor));
}

template <DType T>
DEVICE_HOST constexpr int row_interleaved_b_spatial_h() noexcept {
    using MMAType = MMAMatrix<T, MatrixLayout::B>;
    return MMAType::SQRT_ROWS;
}

template <DType T>
DEVICE_HOST constexpr int row_interleaved_b_spatial_w() noexcept {
    using MMAType = MMAMatrix<T, MatrixLayout::B>;
    static_assert((MMAType::ROWS % MMAType::SQRT_ROWS) == 0,
                  "row-interleaved B layout requires an integral spatial width");
    return MMAType::ROWS / MMAType::SQRT_ROWS;
}

template <DType T>
DEVICE_HOST inline IVec<4> row_interleaved_b_mma_aligned_dims(int height, int width, int channels) noexcept {
    using MMAType = MMAMatrix<T, MatrixLayout::B>;
    constexpr int kSpatialH = row_interleaved_b_spatial_h<T>();
    constexpr int kSpatialW = row_interleaved_b_spatial_w<T>();
    assert(height > 0 && width > 0 && channels > 0);
    assert((height % kSpatialH) == 0 && "row-interleaved B layout requires height aligned to spatial rows");
    assert((channels % MMAType::COLS) == 0 && "row-interleaved B layout requires channel alignment");
    return {height / kSpatialH, ceil_div(width, kSpatialW), MMAType::ROWS, channels};
}

template <DType T>
DEVICE_HOST inline IVec<4> logical_to_row_interleaved_b_mma_aligned_coord(const IVec<3>& coord) noexcept {
    constexpr int kSpatialH = row_interleaved_b_spatial_h<T>();
    constexpr int kSpatialW = row_interleaved_b_spatial_w<T>();
    return {coord[0] / kSpatialH,
            coord[1] / kSpatialW,
            (coord[0] % kSpatialH) * kSpatialW + (coord[1] % kSpatialW),
            coord[2]};
}

template <typename InputOOB>
DEVICE_HOST constexpr bool input_spatial_padding_enabled() noexcept {
    return InputOOB::get(0) == OutOfBoundsPolicyRd::Zero &&
           InputOOB::get(1) == OutOfBoundsPolicyRd::Zero;
}

template <typename OutputOOB>
DEVICE_HOST constexpr bool output_spatial_padding_enabled() noexcept {
    return OutputOOB::ReadPolicy::get(0) == OutOfBoundsPolicyRd::Zero &&
           OutputOOB::ReadPolicy::get(1) == OutOfBoundsPolicyRd::Zero &&
           OutputOOB::WritePolicy::get(0) == OutOfBoundsPolicyWr::Mask &&
           OutputOOB::WritePolicy::get(1) == OutOfBoundsPolicyWr::Mask;
}

template <typename InputOOB, typename OutputOOB>
DEVICE_HOST constexpr bool spatial_grid_padding_enabled() noexcept {
    return input_spatial_padding_enabled<InputOOB>() &&
           output_spatial_padding_enabled<OutputOOB>();
}

template <typename InputOOB, typename OutputOOB>
DEVICE_HOST inline int spatial_tile_count_or_assert(int size, int tile) noexcept {
    assert(size > 0 && "spatial tile count requires a positive runtime size");
    assert(tile > 0 && "spatial tile count requires a positive tile size");
    if constexpr (spatial_grid_padding_enabled<InputOOB, OutputOOB>()) {
        return ceil_div(size, tile);
    } else {
        assert((size % tile) == 0 && "height/width must be divisible by the tile size when padding is disabled");
        return size / tile;
    }
}

template <typename InputOOB, typename OutputOOB>
DEVICE_HOST inline bool spatial_dim_valid_for_grid(int size, int tile) noexcept {
    return size > 0 && tile > 0 &&
           (spatial_grid_padding_enabled<InputOOB, OutputOOB>() || ((size % tile) == 0));
}

namespace detail {

template <typename T>
struct is_mma_aligned_view : std::false_type {};

template <DType T, MatrixLayout L, int Rank, Access A, typename OOBPolicies, InterleaveAxis IA, bool SharedMem>
struct is_mma_aligned_view<MMAAlignedView<T, L, Rank, A, OOBPolicies, IA, SharedMem>> : std::true_type {};

template <typename T>
inline constexpr bool is_mma_aligned_view_v = is_mma_aligned_view<std::decay_t<T>>::value;

template <DType T,
          MatrixLayout L = MatrixLayout::A,
          InterleaveAxis IA = default_interleave_axis_v<L>,
          int Rank>
HOST inline bool can_tile_tensor_dims_to_mma_aligned_view(const IVec<Rank>& dims) {
    using MMAType = MMAMatrix<T, L>;
    static_assert(Rank >= 2, "tiled MMA-aligned copies require Rank >= 2");

    for (int i = 0; i < Rank; ++i) {
        if (dims[i] <= 0) {
            return false;
        }
    }

    if constexpr (Rank >= 3) {
        if constexpr (IA == InterleaveAxis::Rows) {
            return (dims[-3] % MMAType::SQRT_ROWS) == 0 &&
                   (dims[-2] % MMAType::SQRT_ROWS) == 0 &&
                   (dims[-1] % MMAType::COLS) == 0;
        } else {
            return (dims[-3] % MMAType::SQRT_COLS) == 0 &&
                   (dims[-2] % MMAType::SQRT_COLS) == 0 &&
                   (dims[-1] % MMAType::ROWS) == 0;
        }
    } else {
        return (dims[-2] % MMAType::ROWS) == 0 &&
               (dims[-1] % MMAType::COLS) == 0;
    }
}

template <DType T, typename NativeView, int Rank>
HOST inline bool dims_match_tiled_mma_aligned_view(const NativeView& native_view, const IVec<Rank>& expected_dims) {
    using ViewType = std::decay_t<NativeView>;
    constexpr int kAlignedRank = mma_aligned_rank_v<Rank>;
    constexpr MatrixLayout kLayout = ViewType::Layout;
    constexpr InterleaveAxis kInterleave = ViewType::Interleave;
    static_assert(is_mma_aligned_view_v<ViewType>, "NativeView must be an MMAAlignedView");
    static_assert(ViewType::rank() == kAlignedRank,
                  "MMAAlignedView rank must match the aligned tensor rank");
    if (!can_tile_tensor_dims_to_mma_aligned_view<T, kLayout, kInterleave>(expected_dims)) {
        return false;
    }
    const auto aligned_dims = mma_aligned_dims<T, kLayout, kInterleave>(expected_dims);
    for (int i = 0; i < kAlignedRank; ++i) {
        if (native_view.extent(i) != aligned_dims[i]) {
            return false;
        }
    }
    return true;
}

template <int Rank, typename Fn>
HOST inline void for_each_elem_coord(const IVec<Rank>& dims, Fn&& fn) {
    IVec<Rank> coord{};
    if constexpr (Rank == 0) {
        fn(coord);
    } else {
        while (true) {
            fn(coord);
            int d = Rank - 1;
            for (; d >= 0; --d) {
                ++coord[d];
                if (coord[d] < dims[d]) {
                    break;
                }
                coord[d] = 0;
            }
            if (d < 0) {
                break;
            }
        }
    }
}

template <int Rank, typename View>
HOST inline IVec<Rank> runtime_dims(const View& view) {
    IVec<Rank> dims{};
    static_for<Rank>([&]<int i>() {
        dims[i] = view.extent(i);
    });
    return dims;
}

template <typename DstView, typename SrcView, int Rank, typename CoordMap>
HOST inline void copy_view_elements(const DstView& dst,
                                    const SrcView& src,
                                    const IVec<Rank>& dims,
                                    CoordMap&& map_dst_coord) {
    static_assert(std::decay_t<DstView>::access() == Access::WRITE,
                  "copy_view_elements requires a writable destination");
    static_assert(std::decay_t<SrcView>::access() == Access::READ,
                  "copy_view_elements requires a readable source");

    for_each_elem_coord<Rank>(dims, [&](const IVec<Rank>& coord) {
        dst.set_elem(map_dst_coord(coord), src.get_elem(coord));
    });
}

template <DType T,
          MatrixLayout L = MatrixLayout::A,
          InterleaveAxis IA = default_interleave_axis_v<L>,
          int Rank>
HOST inline mma_aligned_coord_t<Rank> logical_to_tiled_mma_aligned_coord(const IVec<Rank>& coord) {
    mma_aligned_coord_t<Rank> out{};
    if constexpr (Rank >= 3) {
        using MMAType = MMAMatrix<T, L>;
        static_for<Rank - 3>([&]<int i>() {
            out[i] = coord[i];
        });
        if constexpr (IA == InterleaveAxis::Rows) {
            out[-4] = coord[-3] / MMAType::SQRT_ROWS;
            out[-3] = coord[-2] / MMAType::SQRT_ROWS;
            out[-2] = (coord[-3] % MMAType::SQRT_ROWS) * MMAType::SQRT_ROWS +
                      (coord[-2] % MMAType::SQRT_ROWS);
            out[-1] = coord[-1];
        } else {
            out[-4] = coord[-3] / MMAType::SQRT_COLS;
            out[-3] = coord[-2] / MMAType::SQRT_COLS;
            out[-2] = coord[-1];
            out[-1] = (coord[-3] % MMAType::SQRT_COLS) * MMAType::SQRT_COLS +
                      (coord[-2] % MMAType::SQRT_COLS);
        }
    } else {
        static_for<Rank>([&]<int i>() {
            out[i] = coord[i];
        });
    }
    return out;
}

} // namespace detail

template <typename DstView, typename SrcView>
HOST inline void copy_view(const DstView& dst, const SrcView& src)
    requires(std::decay_t<DstView>::rank() == std::decay_t<SrcView>::rank() &&
             std::decay_t<DstView>::access() == Access::WRITE &&
             std::decay_t<SrcView>::access() == Access::READ &&
             !detail::is_mma_aligned_view_v<DstView> &&
             !detail::is_mma_aligned_view_v<SrcView> &&
             requires(const std::decay_t<SrcView>& src_view,
                      const IVec<std::decay_t<SrcView>::rank()>& coord) {
                 src_view.get_elem(coord);
             } &&
             requires(const std::decay_t<DstView>& dst_view,
                      const IVec<std::decay_t<DstView>::rank()>& coord,
                      float value) {
                 dst_view.set_elem(coord, value);
             }) {
    constexpr int kRank = std::decay_t<SrcView>::rank();
    const auto dims = detail::runtime_dims<kRank>(src);
    static_for<kRank>([&]<int i>() {
        assert(dims[i] == dst.extent(i) && "copy_view requires matching extents");
    });

    detail::copy_view_elements(dst, src, dims, [](const IVec<kRank>& coord) {
        return coord;
    });
}

template <DType T, MatrixLayout L, int MmaRank, typename DstOOB, InterleaveAxis IA, bool DstSharedMem, typename SrcView>
HOST inline void copy_to_tiled_mma_aligned_view(
    const MMAAlignedViewWr<T, L, MmaRank, DstOOB, IA, DstSharedMem>& dst,
    const SrcView& src)
    requires(std::decay_t<SrcView>::access() == Access::READ &&
             requires(const std::decay_t<SrcView>& src_view,
                      const IVec<std::decay_t<SrcView>::rank()>& coord) {
                 src_view.get_elem(coord);
             }) {
    constexpr int Rank = std::decay_t<SrcView>::rank();
    static_assert(MmaRank == mma_aligned_rank_v<Rank>,
                  "copy_to_tiled_mma_aligned_view requires a tiled MMA view rank matching the source rank");
    const auto logical_dims = detail::runtime_dims<Rank>(src);
    assert((detail::can_tile_tensor_dims_to_mma_aligned_view<T, L, IA>(logical_dims)) &&
           "copy_to_tiled_mma_aligned_view requires tensor dimensions compatible with tiled MMA alignment");
    assert(detail::dims_match_tiled_mma_aligned_view<T>(dst, logical_dims) &&
           "copy_to_tiled_mma_aligned_view requires MMAAlignedView dimensions to match the tiled tensor dimensions");

    detail::copy_view_elements(dst, src, logical_dims, [](const IVec<Rank>& coord) {
        return detail::logical_to_tiled_mma_aligned_coord<T, L, IA>(coord);
    });
}

template <typename DstView, DType T, MatrixLayout L, int MmaRank, typename SrcOOB, InterleaveAxis IA, bool SrcSharedMem>
HOST inline void copy_from_tiled_mma_aligned_view(
    const DstView& dst,
    const MMAAlignedViewRd<T, L, MmaRank, SrcOOB, IA, SrcSharedMem>& src)
    requires(std::decay_t<DstView>::access() == Access::WRITE &&
             requires(const std::decay_t<DstView>& dst_view,
                      const IVec<std::decay_t<DstView>::rank()>& coord,
                      float value) {
                 dst_view.set_elem(coord, value);
             }) {
    constexpr int Rank = std::decay_t<DstView>::rank();
    static_assert(MmaRank == mma_aligned_rank_v<Rank>,
                  "copy_from_tiled_mma_aligned_view requires a tiled MMA view rank matching the destination rank");
    const auto logical_dims = detail::runtime_dims<Rank>(dst);
    assert((detail::can_tile_tensor_dims_to_mma_aligned_view<T, L, IA>(logical_dims)) &&
           "copy_from_tiled_mma_aligned_view requires tensor dimensions compatible with tiled MMA alignment");
    assert(detail::dims_match_tiled_mma_aligned_view<T>(src, logical_dims) &&
           "copy_from_tiled_mma_aligned_view requires MMAAlignedView dimensions to match the tiled tensor dimensions");

    detail::for_each_elem_coord<Rank>(logical_dims, [&](const IVec<Rank>& coord) {
        dst.set_elem(coord, src.get_elem(detail::logical_to_tiled_mma_aligned_coord<T, L, IA>(coord)));
    });
}

} // namespace mlbased_core

#endif // CUPHY_ML_CHEST_MODEL_CORE_UTILS_HPP
