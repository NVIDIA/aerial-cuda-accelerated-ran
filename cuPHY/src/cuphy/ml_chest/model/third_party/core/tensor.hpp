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

#ifndef CUPHY_ML_CHEST_MODEL_CORE_TENSOR_HPP
#define CUPHY_ML_CHEST_MODEL_CORE_TENSOR_HPP

#include "layout.hpp"
#include "param_buffer.hpp"
#include "tensor_view.hpp"
#include "mma.hpp"
#include <cmath>

namespace mlbased_core {

/// Concept to check if a type is a Tensor
template <typename T> concept IsTensor = requires { typename std::decay_t<T>::IsTensor; }
&&std::decay_t<T>::IsTensor::value;

template <typename T> concept IsF16Tensor = IsTensor<T> && (std::decay_t<T>::Type == DType::F16);
template <typename... Ts> concept AreTensorTypes = (IsTensor<Ts> && ...);
template <typename T>
concept IsTensorSliceView = requires {
    typename std::decay_t<T>::layout_t;
    typename std::decay_t<T>::tensor_view_t;
} && requires(const std::decay_t<T>& view,
              const IVec<std::decay_t<T>::tensor_view_t::rank()>& coord,
              uint value) {
    { view.load_from(coord) } -> std::same_as<uint>;
    { view.store_to(coord, value) } -> std::same_as<void>;
};
template <typename T>
concept IsTensorSliceAccumulateView = requires {
    typename std::decay_t<T>::layout_t;
    typename std::decay_t<T>::tensor_view_t;
} && requires(const std::decay_t<T>& view,
              const IVec<std::decay_t<T>::tensor_view_t::rank()>& coord,
              uint value) {
    { view.accumulate_to(coord, value) } -> std::same_as<void>;
};
template <typename T, typename MMA>
concept IsMMALoadView = requires {
    typename std::decay_t<T>::layout_t;
} && requires(const std::decay_t<T>& view,
              const std::decay_t<T>::coord_t& coord) {
    { view.load_from(coord) } -> std::same_as<MMA>;
};

template <typename T, typename MMA>
concept IsMMAStoreView = requires {
    typename std::decay_t<T>::layout_t;
} && requires(const std::decay_t<T>& view,
              const std::decay_t<T>::coord_t& coord,
              const MMA& value) {
    { view.store_to(coord, value) } -> std::same_as<void>;
};

template <typename T, typename MMA>
concept IsMMAAccumulateView = requires {
    typename std::decay_t<T>::layout_t;
} && requires(const std::decay_t<T>& view,
              const std::decay_t<T>::coord_t& coord,
              const MMA& value) {
    { view.accumulate_to(coord, value) } -> std::same_as<void>;
};

template <uint NumWarps>
struct Kernel;

namespace detail {
template <typename A, typename B>
DEVICE_HOST static constexpr bool same_extents() noexcept {
    if constexpr (A::rank() != B::rank()) {
        return false;
    } else {
        bool same = true;
        static_for<A::rank()>([&]<int d>() {
            if constexpr (A::extent(d) != B::extent(d)) {
                same = false;
            }
        });
        return same;
    }
}

template <typename... Ts>
struct always_false : std::false_type {};

template <typename Seq>
struct SwapLastTwoSequence;

template <int... Values>
struct SwapLastTwoSequence<std::integer_sequence<int, Values...>> {
    static_assert(sizeof...(Values) >= 2,
                  "SwapLastTwoSequence requires at least two elements");

    template <int I>
    static constexpr int value_at() noexcept {
        constexpr int kSize = sizeof...(Values);
        constexpr int values[] = {Values...};
        if constexpr (I == kSize - 2) {
            return values[kSize - 1];
        } else if constexpr (I == kSize - 1) {
            return values[kSize - 2];
        } else {
            return values[I];
        }
    }

    template <int... Is>
    static auto make(std::integer_sequence<int, Is...>)
        -> std::integer_sequence<int, value_at<Is>()...>;

    using type = decltype(make(std::make_integer_sequence<int, static_cast<int>(sizeof...(Values))>{}));
};

template <typename Seq, int Index, int NewValue>
struct ReplaceSequenceValue;

template <int... Values, int Index, int NewValue>
struct ReplaceSequenceValue<std::integer_sequence<int, Values...>, Index, NewValue> {
    static_assert(Index >= 0 && Index < static_cast<int>(sizeof...(Values)),
                  "ReplaceSequenceValue index out of bounds");

    template <int I>
    static constexpr int value_at() noexcept {
        constexpr int values[] = {Values...};
        if constexpr (I == Index) {
            return NewValue;
        } else {
            return values[I];
        }
    }

    template <int... Is>
    static auto make(std::integer_sequence<int, Is...>)
        -> std::integer_sequence<int, value_at<Is>()...>;

    using type = decltype(make(std::make_integer_sequence<int, static_cast<int>(sizeof...(Values))>{}));
};

template <DType T, MatrixLayout L, typename ExtSeq, typename SplitSeq>
struct TensorFromSeq;

template <DType T, MatrixLayout L, int E0, int... ERest, int S0, int... SRest>
struct TensorFromSeq<T, L,
                     std::integer_sequence<int, E0, ERest...>,
                     std::integer_sequence<int, S0, SRest...>> {
    static constexpr int NumWarps = (S0 * ... * SRest);
    using type =
        typename Kernel<NumWarps>::template WarpSplit<S0, SRest...>::template Tensor<T, L, E0, ERest...>;
};

template <DType T, MatrixLayout L, typename SplitSeq, typename SliceExtentsSeq>
struct SliceTensorFromSeq;

template <DType T, MatrixLayout L, int... S, int... E>
struct SliceTensorFromSeq<T, L,
                          std::integer_sequence<int, S...>,
                          std::integer_sequence<int, E...>> {
    using type = typename TensorFromSeq<T,
                                        L,
                                        std::integer_sequence<int, E...>,
                                        std::integer_sequence<int, S...>>::type;
};

template <typename LayoutT, typename TensorLayout, int TensorNegDim = -1, bool Expand = true>
DEVICE_HOST static constexpr auto right_align_layout_recurse() noexcept {
    if constexpr (TensorNegDim < -TensorLayout::rank()) {
        return LayoutT{};
    } else if constexpr (TensorNegDim < -LayoutT::rank()) {
        auto unsqueezed = LayoutT::template unsqueeze<0>();
        return right_align_layout_recurse<decltype(unsqueezed), TensorLayout, TensorNegDim, Expand>();
    } else {
        constexpr int tensor_extent = TensorLayout::extent(TensorNegDim);
        constexpr int view_extent = LayoutT::extent(TensorNegDim);

        if constexpr (view_extent == tensor_extent || !Expand) {
            return right_align_layout_recurse<LayoutT, TensorLayout, TensorNegDim - 1, Expand>();
        } else if constexpr (view_extent == 1 && tensor_extent > 1) {
            auto expanded = LayoutT::template expand<TensorNegDim, tensor_extent>();
            return right_align_layout_recurse<decltype(expanded), TensorLayout, TensorNegDim - 1, Expand>();
        } else {
            static_assert(always_false<LayoutT, TensorLayout>::value,
                          "right_align_layout mismatch: aligned view extent must be 1 or equal tensor extent");
            return LayoutT{};
        }
    }
}

template <typename LayoutT, typename TensorLayout, bool Expand = true>
DEVICE_HOST static constexpr auto right_align_layout() noexcept {
    return right_align_layout_recurse<LayoutT, TensorLayout, -1, Expand>();
}

DEVICE_HOST inline uint pack_halves(half x, half y) noexcept {
    return bitcast<uint>(::make_half2(x, y));
}

DEVICE_HOST inline half select_half(uint packed, int half_idx) noexcept {
    const half2 hv = bitcast<half2>(packed);
    return half_idx == 0 ? hv.x : hv.y;
}

DEVICE_HOST inline uint splat_half(half value) noexcept {
    return pack_halves(value, value);
}

template <typename F>
DEVICE_HOST inline uint reduce_word_pair(F fn, uint lhs, uint rhs) noexcept {
    return bitcast<uint>(fn(bitcast<half2>(lhs), bitcast<half2>(rhs)));
}

template <typename F>
DEVICE_HOST inline half reduce_word_halves(F fn, uint packed) noexcept {
    const half2 hv = bitcast<half2>(packed);
    const half2 reduced = fn(::make_half2(hv.x, hv.x), ::make_half2(hv.y, hv.y));
    return reduced.x;
}

#if defined(__CUDA_ARCH__)
DEVICE inline void conditional_swap(uint& a, uint& b, bool pred) noexcept {
    const uint old_a = a;
    const uint old_b = b;
    a = pred ? old_b : old_a;
    b = pred ? old_a : old_b;
}

DEVICE inline int native_to_row_major_lane(int lane_id, int reg_idx) noexcept {
    return (((lane_id & 7) << 2) + (lane_id >> 3)) ^ reg_idx;
}

DEVICE inline int row_major_to_native_lane(int lane_id, int reg_idx) noexcept {
    return (((lane_id & 3) ^ reg_idx) << 3) + (lane_id >> 2);
}

template <int WordCount>
DEVICE inline void native_to_row_major_regs(uint (&regs)[WordCount], int lane_id) noexcept {
    static_assert(WordCount == 4,
                  "native_to_row_major_regs expects one 4-register 8x32 group");

    conditional_swap(regs[0], regs[1], (lane_id & 1) != 0);
    conditional_swap(regs[2], regs[3], (lane_id & 1) != 0);

    conditional_swap(regs[0], regs[2], (lane_id & 2) != 0);
    conditional_swap(regs[1], regs[3], (lane_id & 2) != 0);

    constexpr unsigned kMask = 0xffffffffu;
    ML_UNROLL
    for (int reg = 0; reg < WordCount; ++reg) {
        regs[reg] = __shfl_sync(kMask, regs[reg], native_to_row_major_lane(lane_id, reg));
    }

    conditional_swap(regs[0], regs[1], (lane_id & 8) != 0);
    conditional_swap(regs[2], regs[3], (lane_id & 8) != 0);

    conditional_swap(regs[0], regs[2], (lane_id & 16) != 0);
    conditional_swap(regs[1], regs[3], (lane_id & 16) != 0);
}

template <int WordCount>
DEVICE inline void row_major_to_native_regs(uint (&regs)[WordCount], int lane_id) noexcept {
    static_assert(WordCount == 4,
                  "row_major_to_native_regs expects one 4-register 8x32 group");

    conditional_swap(regs[0], regs[2], (lane_id & 16) != 0);
    conditional_swap(regs[1], regs[3], (lane_id & 16) != 0);

    conditional_swap(regs[0], regs[1], (lane_id & 8) != 0);
    conditional_swap(regs[2], regs[3], (lane_id & 8) != 0);

    constexpr unsigned kMask = 0xffffffffu;
    ML_UNROLL
    for (int reg = 0; reg < WordCount; ++reg) {
        regs[reg] = __shfl_sync(kMask, regs[reg], row_major_to_native_lane(lane_id, reg));
    }

    conditional_swap(regs[0], regs[2], (lane_id & 2) != 0);
    conditional_swap(regs[1], regs[3], (lane_id & 2) != 0);

    conditional_swap(regs[0], regs[1], (lane_id & 1) != 0);
    conditional_swap(regs[2], regs[3], (lane_id & 1) != 0);
}
#endif
} // namespace detail

template <uint NumWarps> struct Kernel {
    DEVICE_HOST static constexpr int num_warps() noexcept { return NumWarps; }

    template <int... Splits> struct WarpSplit {

        DEVICE_HOST static constexpr int rank() noexcept { return sizeof...(Splits); }

        DEVICE_HOST static constexpr int splits(int idx) noexcept {
            constexpr IVec<rank()> splits_vec = {Splits...};
            return splits_vec[idx];
        }

        template <DType T, MatrixLayout L, int... Extents> struct Tensor;

        template <DType T, MatrixLayout L, int... Extents>
            requires (L == MatrixLayout::A || L == MatrixLayout::B)
        struct Tensor<T, L, Extents...> {
            using IsTensor = std::true_type;
            using SelfType = Tensor<T, L, Extents...>;
            using MMAType  = MMAMatrix<T, L>;

            static constexpr DType Type = T;
            static constexpr MatrixLayout Layout = L;

            static_assert((Splits * ...) == NumWarps, "Product of splits must equal number of kernel warps");
            static_assert(((Extents % Splits) * ...) == 0, "Extents must be divisible by splits");

            static constexpr int rank() noexcept { return sizeof...(Extents); }

            static constexpr size_t size() noexcept {
                constexpr size_t elem_count = (static_cast<size_t>(Extents) * ...);
                static_assert(elem_count % num_packed_elements(T) == 0,
                              "Tensor element count must align with packed storage");
                return elem_count * sizeof(uint) / num_packed_elements(T);
            }

            static constexpr int extent(int i) noexcept {
                constexpr IVec<rank()> extents = {Extents...};
                return extents[i];
            }

            static constexpr int splits(int i) noexcept {
                constexpr IVec<rank()> splits_vec = {Splits...};
                return splits_vec[i];
            }

            DEVICE_HOST static constexpr int per_warp_extent(int d) noexcept {
                return extent(d) / splits(d);
            }

            static_assert(per_warp_extent(-2) % MMAType::ROWS == 0, "Dim -2 must be divisible by MMAMatrix::ROWS");
            static_assert(per_warp_extent(-1) % MMAType::COLS == 0, "Dim -1 must be divisible by MMAMatrix::COLS");

            using TensorLayout = mlbased_core::Layout<Extents...>;

            DEVICE_HOST Tensor() noexcept {}

            DEVICE_HOST Tensor(float value) noexcept {
                fill(value);
            }

            // =========================================================================
            // Layout Transformations
            // =========================================================================

            // Splits each dimension of the tensor and returns a 
            // NumWarps x TensorDims... layout.

            // For example consider a WarpSplit<2, 2>::HTensorA<64, 64>
            // First we split the corresponding dimensions by the number of warps
            //     Layout<2,32,2,32>
            // Then we permute the order to bring the splits to the front
            //     Layout<2,2,32,32>
            // Then we flatten the dimensions to the front
            //     Layout<4,32,32>

            template <typename LT, int... I>
            DEVICE_HOST static constexpr auto permute_split_prefix(
                const LT& lt,
                std::integer_sequence<int, I...>) noexcept {
                return lt.template permute<(2 * I)..., (2 * I + 1)...>();
            }

            template <int Dim, typename LT>
            DEVICE_HOST static constexpr auto warp_split_recurse(const LT& lt) noexcept {
                if constexpr (Dim == 2 * rank()) {
                    constexpr int R = rank();
                    auto permuted = permute_split_prefix(
                        lt,
                        std::make_integer_sequence<int, R>{});
                    return permuted.template flatten<0, R - 1>();
                } else {
                    auto split = lt.template split<Dim, splits(Dim / 2)>();
                    return warp_split_recurse<Dim + 2>(split);
                }
            }

            template<typename LL>
            constexpr static auto tile_last_two_dims() {                
                // Tile the last two dimensions of the layout into MMA matrices
                // D0,D1,D2 -> D0, (D1/MMAType::ROWS, D2/MMAType::COLS), (MMAType::ROWS, MMAType::COLS)
                auto l = LL{}.template split<-2, LL::extent(-2) / MMAType::ROWS>()
                             .template split<-1, LL::extent(-1) / MMAType::COLS>()
                             .template transpose<-2, -3>();
                static_assert(l.rank() == LL::rank() + 2);
                return l;
            }

            // returns a NUM_WARPS x OUTER_ROWS x OUTER_COLS x MATRIX_ROWS x MATRIX_COLS layout
            template<typename LL = TensorLayout>
            DEVICE_HOST static constexpr auto per_warp_matrix_layout() noexcept {
                
                auto wsl = warp_split_recurse<0>(LL{});
                auto l = tile_last_two_dims<decltype(wsl)>();
                auto layout = l.template flatten<1, -4>();
                static_assert(layout.rank() == 5);
                return layout;
            }                      

            template<typename LL=TensorLayout>
            constexpr static auto tensor_layout_to_tile_layout() {                
                static_assert(detail::same_extents<LL, SelfType>(),
                              "Layout extents must match tensor extents");

                auto l = per_warp_matrix_layout<LL>();
                auto x = l.template flatten<1, -3>();
                static_assert(x.rank() == 4);

                return x;
            }
           
            using TileLayout    = decltype(tensor_layout_to_tile_layout());
            using InvTileLayout = decltype(TileLayout::invert());
            using PerWarpMatrixLayout = decltype(per_warp_matrix_layout());

            static constexpr int TILE_ROWS = PerWarpMatrixLayout::extent(1);
            static constexpr int TILE_COLS = PerWarpMatrixLayout::extent(2);

            static constexpr int NUM_MATRICES = TileLayout::extent(1);
            static constexpr int NUM_WARPS = NumWarps;

#if defined(__CUDA_ARCH__)
            static constexpr int WARP_ARRAY_SIZE = 1;
#else
            static constexpr int WARP_ARRAY_SIZE = NumWarps;
#endif

            // =========================================================================
            // Element Access (Host only)
            // =========================================================================
            HOST float get_elem(const IVec<rank()> &coords) const noexcept {
                const auto rc = InvTileLayout::root_coords(coords);
                return mma[rc[0]][rc[1]].get_elem(rc[2], rc[3]);
            }

            HOST void set_elem(const IVec<rank()> &coords, float value) noexcept {
                const auto rc = InvTileLayout::root_coords(coords);
                mma[rc[0]][rc[1]].set_elem(rc[2], rc[3], value);
            }

            template <typename Fn>
            DEVICE_HOST inline static void for_each_mma_matrix(Fn fn) {
                ML_UNROLL
                for (int matrix_idx = 0; matrix_idx < NUM_MATRICES; ++matrix_idx) {
                    ML_UNROLL
                    for (int wid = 0; wid < WARP_ARRAY_SIZE; ++wid) {
#if !defined(__CUDA_ARCH__)
                        int warp = wid;
#else
                        int warp = get_warp_id();
#endif
                        const IVec<4> coords = {warp, matrix_idx, 0, 0};
                        fn(wid, matrix_idx, coords);
                    }
                }
            }

            DEVICE_HOST SelfType& clear() noexcept {
                for_each_mma_matrix([&](int wid, int matrix_idx, const IVec<4>&) {
                    mma[wid][matrix_idx].clear();
                });
                return *this;
            }

            DEVICE_HOST SelfType& fill(float value) noexcept {
                for_each_mma_matrix([&](int wid, int matrix_idx, const IVec<4>&) {
                    mma[wid][matrix_idx].fill(value);
                });
                return *this;
            }
            // =============================================================================
            // Tensor Mapping
            // =============================================================================
            template <typename F, typename Layout = TensorLayout, typename... Mat>
                requires ((sizeof...(Mat) == 0 ||
                           (std::same_as<std::decay_t<Mat>, SelfType> && ...)) &&
                          (!::mlbased_core::IsTensor<std::decay_t<F>>) &&
                          IsLayoutLike<Layout>) DEVICE_HOST SelfType&
            map_tensor_inplace(F fn, const Layout &lt = {}, const Mat &...mats) noexcept {
                using LayoutType = std::decay_t<decltype(lt)>;
                const auto l_tile = tensor_layout_to_tile_layout<LayoutType>();

                for_each_mma_matrix([&](int wid, int matrix_idx, const IVec<4> &coords) {
                    mma[wid][matrix_idx] =
                        mma[wid][matrix_idx].map_tensor(fn, l_tile, coords, mats.mma[wid][matrix_idx]...);
                });
                return *this;
            }

            template <typename F, typename Layout = TensorLayout, typename... Mat>
                requires ((sizeof...(Mat) == 0 ||
                           (std::same_as<std::decay_t<Mat>, SelfType> && ...)) &&
                          (!::mlbased_core::IsTensor<std::decay_t<F>>) &&
                          IsLayoutLike<Layout>) DEVICE_HOST SelfType
            map_tensor(F fn, const Layout &lt = {}, const Mat &...mats) const noexcept {
                SelfType out = *this;
                out.map_tensor_inplace(fn, lt, mats...);
                return out;
            }

            // Layout: Tensor layout -> Array of MMA matrices (storage layout)
            template <typename LayoutType = TensorLayout>
                requires IsLayoutLike<LayoutType>
            DEVICE_HOST static constexpr auto tensor_to_storage_layout() noexcept {
                auto l = tile_last_two_dims<LayoutType>();
                auto l_store = l.template flatten<0, -3>();  // Tensor layout -> Array of MMA matrices
                static_assert(l_store.rank() == 3);
                return l_store;
            }

            // S = SharedRd::Relaxed forwards the relaxed shared-load form to views that take it (ParamSharedView, MMAAlignedView,
            // their NativeViewImpl transforms); the default keeps the plain load_from<Policy>() call of any view
            template <CacheRd Policy = CacheRd::CA, SharedRd S = SharedRd::Ordered, typename ViewType>
                requires IsMMALoadView<ViewType, MMAType>
            DEVICE_HOST void load_from(const ViewType &pv) {
                using PV = std::decay_t<decltype(pv)>;

                //  Transformed param view layout
                using PVLayout = typename PV::layout_t;
                static_assert(PVLayout::rank() <= rank(),
                              "Tensor::load_from requires view rank <= tensor rank");
                constexpr auto aligned_view_layout = detail::right_align_layout<PVLayout, TensorLayout>();

                const auto view_to_tiled = tensor_layout_to_tile_layout<decltype(aligned_view_layout)>();

                for_each_mma_matrix([&](int wid, int matrix_idx, const IVec<4> &coords) {
                    auto tensor_coord = view_to_tiled.root_coords(coords);
                    static_assert(decltype(tensor_coord)::rank() == PV::coord_t::rank(),
                                  "tensor_coord rank must match view rank");

                    if constexpr (S == SharedRd::Ordered) {
                        mma[wid][matrix_idx] = pv.template load_from<Policy>(tensor_coord);
                    } else {
                        mma[wid][matrix_idx] = pv.template load_from<Policy, S>(tensor_coord);
                    }
                });
            }

            // ML ChEst extension: load_from at the caller's lane index: each fragment through the view root's load_from_lane
            // (ParamSharedView: relaxed 16 B shared load, ParamView: ld.global.nc, MMAAlignedView: its lane load; no %laneid read)
            template <typename ViewType>
                requires requires(const std::decay_t<ViewType>& v, const typename std::decay_t<ViewType>::coord_t& c, int l) {
                    typename std::decay_t<ViewType>::layout_t;
                    { v.load_from_lane(c, l) } -> std::same_as<MMAType>;
                }
            DEVICE_HOST void load_from_lane(const ViewType &pv, int lane) {
                using PV = std::decay_t<decltype(pv)>;
                using PVLayout = typename PV::layout_t;
                static_assert(PVLayout::rank() <= rank(),
                              "Tensor::load_from_lane requires view rank <= tensor rank");
                constexpr auto aligned_view_layout = detail::right_align_layout<PVLayout, TensorLayout>();
                const auto view_to_tiled = tensor_layout_to_tile_layout<decltype(aligned_view_layout)>();
                for_each_mma_matrix([&](int wid, int matrix_idx, const IVec<4> &coords) {
                    auto tensor_coord = view_to_tiled.root_coords(coords);
                    static_assert(decltype(tensor_coord)::rank() == PV::coord_t::rank(),
                                  "tensor_coord rank must match view rank");
                    mma[wid][matrix_idx] = pv.load_from_lane(tensor_coord, lane);
                });
            }

            // ML ChEst extension: the tensor from an on-demand tile source (TileFn: tile(r, c) = the MMA tile at tile row r,
            // tile column c of a rank-2 tensor of one warp)
            template <typename TF>
                requires requires(const TF& v) { { v.tile(0, 0) } -> std::convertible_to<MMAType>; }
            DEVICE_HOST void load_from(const TF &v) {
                static_assert(rank() == 2 && NUM_WARPS == 1, "Tensor::load_from(tiles) requires a rank-2 tensor of one warp");
                static_assert(TF::extent(0) == extent(0) && TF::extent(1) == extent(1), "Tensor::load_from(tiles): extents must match");
                ML_UNROLL
                for (int r = 0; r < extent(0) / MMAType::ROWS; ++r) {
                    ML_UNROLL
                    for (int c = 0; c < extent(1) / MMAType::COLS; ++c) {
                        mma[0][InvTileLayout::root_coords({r * MMAType::ROWS, c * MMAType::COLS})[1]] = v.tile(r, c);
                    }
                }
            }

            // ML ChEst extension: the rank-2 tensor at logical rows [row0, row0 + extent(-2)) of a row view (RowMappedView: one
            // ldmatrix / 16 B load per fragment through the view's row map, at the caller's lane)
            template <typename RowView>
                requires requires(const RowView& v, int r, int c, int l) {
                    { v.load_from(r, c, l) } -> std::same_as<MMAType>;
                }
            DEVICE_HOST void load_from(const RowView &rv, int row0, int lane) {
                static_assert(rank() == 2, "Tensor::load_from(row view) requires a rank-2 tensor");
#if defined(__CUDA_ARCH__)   // (row views load on the device only)
                for_each_mma_matrix([&](int wid, int matrix_idx, const IVec<4> &coords) {
                    const auto tensor_coord = TileLayout::root_coords(coords);
                    mma[wid][matrix_idx] = rv.load_from(row0 + tensor_coord[0], tensor_coord[1], lane);
                });
#else
                static_cast<void>(rv); static_cast<void>(row0); static_cast<void>(lane);
#endif
            }

            template <CacheWr Policy = CacheWr::WB, typename ViewType>
                requires IsMMAStoreView<ViewType, MMAType>
            DEVICE_HOST void store_to(const ViewType &pv) const {
                using PV = std::decay_t<decltype(pv)>;

                //  Transformed param view layout
                using PVLayout = typename PV::layout_t;
                static_assert(PVLayout::rank() == rank(),
                              "Tensor::store_to requires view rank == tensor rank");
                constexpr auto aligned_view_layout = detail::right_align_layout<PVLayout, TensorLayout, false>();

                const auto view_to_tiled = tensor_layout_to_tile_layout<decltype(aligned_view_layout)>();

                for_each_mma_matrix([&](int wid, int matrix_idx, const IVec<4> &coords) {
                    auto tensor_coord = view_to_tiled.root_coords(coords);
                    pv.template store_to<Policy>(tensor_coord, mma[wid][matrix_idx]);
                });
            }

            template <typename ViewType>
                requires IsMMAAccumulateView<ViewType, MMAType>
            DEVICE_HOST void accumulate_to(const ViewType &pv) const {
                using PV = std::decay_t<decltype(pv)>;

                using PVLayout = typename PV::layout_t;
                static_assert(PVLayout::rank() == rank(),
                              "Tensor::accumulate_to requires view rank == tensor rank");
                constexpr auto aligned_view_layout = detail::right_align_layout<PVLayout, TensorLayout, false>();

                const auto view_to_tiled = tensor_layout_to_tile_layout<decltype(aligned_view_layout)>();

                for_each_mma_matrix([&](int wid, int matrix_idx, const IVec<4> &coords) {
                    auto tensor_coord = view_to_tiled.root_coords(coords);
                    pv.accumulate_to(tensor_coord, mma[wid][matrix_idx]);
                });
            }

            // =============================================================================
            // Efficient load store with arbitrary tensor views
            // =============================================================================            
            template <typename VS>
                requires IsTensorSliceView<VS>
            DEVICE_HOST void load_from(const VS &vs) {
                using ViewLayout = typename VS::layout_t;
                constexpr auto aligned_layout = detail::right_align_layout<ViewLayout, TensorLayout>();

                map_tensor_inplace([&](auto &reg, auto &tensor_coord) {
                    (void)reg;
                    return vs.load_from(tensor_coord);
                }, aligned_layout);
            }

            template <typename VS>
                requires IsTensorSliceView<VS>
            DEVICE_HOST void store_to(const VS &vs) const {
                using TV = typename VS::tensor_view_t;
                using ViewLayout = typename VS::layout_t;
                static_assert(TV::access() == Access::WRITE);
                constexpr auto aligned_layout = detail::right_align_layout<ViewLayout, TensorLayout>();
                const auto l_tile = tensor_layout_to_tile_layout<decltype(aligned_layout)>();
                for_each_mma_matrix([&](int wid, int matrix_idx, const IVec<4> &coords) {
                    (void)mma[wid][matrix_idx].map_tensor(
                        [&](auto &reg, auto &slice_coord) {
                            vs.store_to(slice_coord, reg);
                            return reg;
                        },
                        l_tile,
                        coords);
                });
            }

            template <typename VS>
                requires IsTensorSliceAccumulateView<VS>
            DEVICE void accumulate_to(const VS &vs) const {
                using TV = typename VS::tensor_view_t;
                using ViewLayout = typename VS::layout_t;
                static_assert(TV::access() == Access::WRITE);
                constexpr auto aligned_layout = detail::right_align_layout<ViewLayout, TensorLayout>();
                const auto l_tile = tensor_layout_to_tile_layout<decltype(aligned_layout)>();
                for_each_mma_matrix([&](int wid, int matrix_idx, const IVec<4> &coords) {
                    (void)mma[wid][matrix_idx].map_tensor(
                        [&](auto &reg, auto &slice_coord) {
                            vs.accumulate_to(slice_coord, reg);
                            return reg;
                        },
                        l_tile,
                        coords);
                });
            }

            DEVICE_HOST inline auto toggle_layout() const {
                using ToggledType = typename detail::TensorFromSeq<
                    T,
                    ::mlbased_core::toggle_layout(Layout),
                    std::integer_sequence<int, Extents...>,
                    std::integer_sequence<int, Splits...>>::type;
                static_assert(ToggledType::NUM_MATRICES == NUM_MATRICES,
                              "Tensor::toggle_layout must preserve the per-warp MMA matrix count");

                ToggledType out;
                for_each_mma_matrix([&](int wid, int matrix_idx, const IVec<4>&) {
                    out.mma[wid][matrix_idx] = mma[wid][matrix_idx].toggle_layout();
                });
                return out;
            }

            DEVICE_HOST inline auto transpose() const {
                static_assert(rank() >= 2, "Tensor::transpose requires rank >= 2");
                static_assert(splits(-2) == 1 && splits(-1) == 1,
                              "Tensor::transpose currently requires the last two dimensions to be unsplit across warps");

                using TransposedType = typename detail::TensorFromSeq<
                    T,
                    ::mlbased_core::toggle_layout(Layout),
                    typename detail::SwapLastTwoSequence<std::integer_sequence<int, Extents...>>::type,
                    typename detail::SwapLastTwoSequence<std::integer_sequence<int, Splits...>>::type>::type;
                using TransposedInvTileLayout = typename TransposedType::InvTileLayout;
                static_assert(TransposedType::NUM_MATRICES == NUM_MATRICES,
                              "Tensor::transpose must preserve the per-warp MMA matrix count");

                constexpr int kRowDim = rank() - 2;
                constexpr int kColDim = rank() - 1;

                TransposedType out;
                for_each_mma_matrix([&](int wid, int matrix_idx, const IVec<4> &coords) {
                    auto dst_tensor_coord = TileLayout::root_coords(coords);
                    const int row = dst_tensor_coord[kRowDim];
                    dst_tensor_coord[kRowDim] = dst_tensor_coord[kColDim];
                    dst_tensor_coord[kColDim] = row;

                    const auto dst_tile_coord = TransposedInvTileLayout::root_coords(dst_tensor_coord);
                    out.mma[wid][dst_tile_coord[1]] = mma[wid][matrix_idx].transpose();
                });
                return out;
            }

            template <int... SliceExtents>
            DEVICE_HOST inline auto slice(const IVec<rank()>& offsets = {}) const {
                static_assert(sizeof...(SliceExtents) == rank(),
                              "Tensor::slice requires slice extents to match tensor rank");
                constexpr int kSliceExtents[] = {SliceExtents...};
                static_assert([]() constexpr {
                    constexpr int kLocalSliceExtents[] = {SliceExtents...};
                    for (int d = 0; d < rank(); ++d) {
                        if (kLocalSliceExtents[d] <= 0) {
                            return false;
                        }
                    }
                    return true;
                }(), "Tensor::slice requires positive slice extents");
                static_assert(kSliceExtents[rank() - 2] % MMAType::ROWS == 0,
                              "Tensor::slice requires extent(-2) on an MMAMatrix row boundary");
                static_assert(kSliceExtents[rank() - 1] % MMAType::COLS == 0,
                              "Tensor::slice requires extent(-1) on an MMAMatrix col boundary");
                static_assert([]() constexpr {
                    constexpr int kLocalSliceExtents[] = {SliceExtents...};
                    constexpr int kLocalTensorExtents[] = {Extents...};
                    constexpr int kLocalSplits[] = {Splits...};
                    for (int d = 0; d < rank(); ++d) {
                        if (kLocalSplits[d] > 1 && kLocalSliceExtents[d] != kLocalTensorExtents[d]) {
                            return false;
                        }
                    }
                    return true;
                }(), "Tensor::slice requires warp-split dimensions to keep their full extent");

                using SlicedType = typename detail::SliceTensorFromSeq<
                    T,
                    Layout,
                    std::integer_sequence<int, Splits...>,
                    std::integer_sequence<int, SliceExtents...>>::type;

                static_for<rank()>([&]<int d>() {
                    assert(offsets[d] >= 0 && "Tensor::slice offsets must be non-negative");
                    assert(offsets[d] + kSliceExtents[d] <= extent(d) &&
                           "Tensor::slice offsets must remain in bounds");
                    if constexpr (splits(d) > 1) {
                        assert(offsets[d] == 0 &&
                               "Tensor::slice offsets must be zero on warp-split dimensions");
                    }
                });
                assert(offsets[-2] % MMAType::ROWS == 0 &&
                       "Tensor::slice requires offset(-2) on an MMAMatrix row boundary");
                assert(offsets[-1] % MMAType::COLS == 0 &&
                       "Tensor::slice requires offset(-1) on an MMAMatrix col boundary");

                SlicedType out;
                SlicedType::for_each_mma_matrix([&](int wid, int matrix_idx, const IVec<4>& coords) {
                    (void)matrix_idx;
                    auto src_tensor_coord = SlicedType::TileLayout::root_coords(coords) + offsets;
                    const auto src_tile_coord = InvTileLayout::root_coords(src_tensor_coord);
                    assert(src_tile_coord[0] == coords[0] &&
                           "Tensor::slice must stay within the current warp partition");
                    assert(src_tile_coord[2] == 0 && src_tile_coord[3] == 0 &&
                           "Tensor::slice must copy whole MMA matrices");
                    out.mma[wid][matrix_idx] = mma[wid][src_tile_coord[1]];
                });
                return out;
            }

            // =============================================================================
            // Reduction Operations
            // =============================================================================     
            using ReduceAxis = typename MMAType::ReduceAxis;

            template <typename F>
            DEVICE_HOST static uint reduce_uint_pair(F fn, uint lhs, uint rhs) noexcept {
                return bitcast<uint>(fn(bitcast<half2>(lhs), bitcast<half2>(rhs)));
            }

            template <typename F>
            DEVICE_HOST static MMAType reduce_mma_pair(F fn, const MMAType &dst, const MMAType &src) noexcept {
                return dst.map_tensor(
                    [&](uint d, uint s, [[maybe_unused]] const auto &root_coords) {
                        return reduce_uint_pair(fn, d, s);
                    },
                    typename MMAType::LayoutType{},
                    {},
                    src);
            }

            DEVICE_HOST static constexpr IVec<rank()> warp_id_to_split_coords(int warp_id) noexcept {
                IVec<rank()> coords = {};
                int rem = warp_id;
                static_for<rank() - 1, -1, -1>([&]<int d>() {
                    coords[d] = rem % splits(d);
                    rem /= splits(d);
                });
                return coords;
            }

            DEVICE_HOST static constexpr int split_coords_to_warp_id(const IVec<rank()> &coords) noexcept {
                int warp_id = 0;
                static_for<rank()>([&]<int d>() {
                    warp_id = warp_id * splits(d) + coords[d];
                });
                return warp_id;
            }

            template <int Dim>
            DEVICE_HOST static constexpr int normalized_dim() noexcept {
                constexpr int dim = (Dim < 0) ? (rank() + Dim) : Dim;
                static_assert(dim >= 0 && dim < rank(), "Tensor dimension out of bounds");
                return dim;
            }

            template <int Axis>
            DEVICE_HOST static constexpr int warp_reduce_group_index(int warp_id) noexcept {
                constexpr int kAxis = normalized_dim<Axis>();
                const auto coords = warp_id_to_split_coords(warp_id);
                int group_idx = 0;
                int stride = 1;
                static_for<rank() - 1, -1, -1>([&]<int d>() {
                    if constexpr (d != kAxis) {
                        group_idx += coords[d] * stride;
                        stride *= splits(d);
                    }
                });
                return group_idx;
            }

            DEVICE_HOST static constexpr int runtime_warp_id(int wid) noexcept {
#if !defined(__CUDA_ARCH__)
                return wid;
#else
                (void)wid;
                return get_warp_id();
#endif
            }

            DEVICE_HOST static constexpr IVec<rank()> matrix_root_tensor_coords(int warp_id,
                                                                                int matrix_idx) noexcept {
                return TileLayout::root_coords({warp_id, matrix_idx, 0, 0});
            }

            template <int Axis>
            DEVICE_HOST static constexpr int matrix_local_axis_coord(int warp_id, int matrix_idx) noexcept {
                constexpr int kAxis = normalized_dim<Axis>();
                const auto tensor_coord = matrix_root_tensor_coords(warp_id, matrix_idx);
                return tensor_coord[kAxis] % per_warp_extent(kAxis);
            }

            template <int Axis>
            DEVICE_HOST static constexpr int matrix_index_for_local_axis_coord(int warp_id,
                                                                               int matrix_idx,
                                                                               int local_axis_coord) noexcept {
                constexpr int kAxis = normalized_dim<Axis>();
                auto tensor_coord = matrix_root_tensor_coords(warp_id, matrix_idx);
                const int axis_base = tensor_coord[kAxis] - matrix_local_axis_coord<Axis>(warp_id, matrix_idx);
                tensor_coord[kAxis] = axis_base + local_axis_coord;
                const auto tile_coord = InvTileLayout::root_coords(tensor_coord);
                return tile_coord[1];
            }

            template <int Len, typename Fn>
            DEVICE_HOST static constexpr void hierarchical_reduce(Fn &&fn) noexcept {
                for (int j = 2; j < 2 * Len; j <<= 1) {
                    for (int k = 0; k < Len; k += j) {
                        if (k + j / 2 < Len) {
                            fn(k, k + j / 2);
                        }
                    }
                }
            }

            template <int Axis, int BroadcastDim = extent((Axis < 0) ? (rank() + Axis) : Axis)>
            DEVICE_HOST auto broadcast_axis() const noexcept {
                constexpr int kAxis = normalized_dim<Axis>();
                static_assert(BroadcastDim >= extent(kAxis),
                              "Tensor::broadcast_axis requires BroadcastDim to be at least the source extent");
                static_assert((BroadcastDim % extent(kAxis)) == 0,
                              "Tensor::broadcast_axis requires BroadcastDim to be a multiple of the source extent");
                static_assert((BroadcastDim % splits(kAxis)) == 0,
                              "Tensor::broadcast_axis requires BroadcastDim to be divisible by the axis split count");

                using BroadcastType = typename detail::TensorFromSeq<
                    T,
                    L,
                    typename detail::ReplaceSequenceValue<std::integer_sequence<int, Extents...>, kAxis, BroadcastDim>::type,
                    std::integer_sequence<int, Splits...>>::type;

                BroadcastType out;
                BroadcastType::for_each_mma_matrix([&](int wid, int matrix_idx, const IVec<4>& coords) {
                    const int warp = BroadcastType::runtime_warp_id(wid);
                    auto src_tensor_coord = BroadcastType::TileLayout::root_coords(coords);
                    const auto split_coords = BroadcastType::warp_id_to_split_coords(warp);
                    src_tensor_coord[kAxis] = split_coords[kAxis] * per_warp_extent(kAxis);
                    const auto src_tile_coord = InvTileLayout::root_coords(src_tensor_coord);
                    assert(src_tile_coord[0] == coords[0] &&
                           "Tensor::broadcast_axis must stay within the current warp partition");
                    assert(src_tile_coord[2] == 0 && src_tile_coord[3] == 0 &&
                           "Tensor::broadcast_axis must source whole MMA matrices");
                    out.mma[wid][matrix_idx] = mma[wid][src_tile_coord[1]];
                });

                return out;
            }

            template <int Axis, typename Other>
            DEVICE_HOST auto concatenate(const Other& rhs) const noexcept {
                using OT = std::remove_cvref_t<Other>;
                constexpr int kAxis = normalized_dim<Axis>();
                constexpr int kConcatExtent = extent(kAxis) + OT::extent(kAxis);

                static_assert(::mlbased_core::IsTensor<OT>, "Tensor::concatenate requires another tensor");
                static_assert(OT::Type == Type,
                              "Tensor::concatenate requires matching tensor dtypes");
                static_assert(OT::Layout == Layout,
                              "Tensor::concatenate requires matching tensor layouts");
                static_assert(OT::rank() == rank(),
                              "Tensor::concatenate requires matching tensor rank");
                static_assert(OT::NUM_WARPS == NUM_WARPS,
                              "Tensor::concatenate requires matching warp counts");
                static_assert(splits(kAxis) == 1,
                              "Tensor::concatenate currently requires the concatenated axis to remain within a warp");
                static_assert([]() constexpr {
                    for (int d = 0; d < rank(); ++d) {
                        if (splits(d) != OT::splits(d)) {
                            return false;
                        }
                        if (d != kAxis && extent(d) != OT::extent(d)) {
                            return false;
                        }
                    }
                    return true;
                }(), "Tensor::concatenate requires matching extents and splits on every non-concatenated axis");
                static_assert((kConcatExtent % splits(kAxis)) == 0,
                              "Tensor::concatenate requires the concatenated extent to be divisible by the axis split count");
                static_assert((kAxis != rank() - 2) || ((kConcatExtent % MMAType::ROWS) == 0),
                              "Tensor::concatenate requires the concatenated row extent to align with MMAMatrix::ROWS");
                static_assert((kAxis != rank() - 1) || ((kConcatExtent % MMAType::COLS) == 0),
                              "Tensor::concatenate requires the concatenated col extent to align with MMAMatrix::COLS");

                using ConcatType = typename detail::TensorFromSeq<
                    T,
                    L,
                    typename detail::ReplaceSequenceValue<std::integer_sequence<int, Extents...>,
                                                          kAxis,
                                                          kConcatExtent>::type,
                    std::integer_sequence<int, Splits...>>::type;

                ConcatType out{};
                ConcatType::for_each_mma_matrix([&](int wid, int matrix_idx, const IVec<4>& coords) {
                    auto src_tensor_coord = ConcatType::TileLayout::root_coords(coords);
                    if (src_tensor_coord[kAxis] < extent(kAxis)) {
                        const auto src_tile_coord = InvTileLayout::root_coords(src_tensor_coord);
                        assert(src_tile_coord[0] == coords[0] &&
                               "Tensor::concatenate must source whole matrices from the current warp");
                        assert(src_tile_coord[2] == 0 && src_tile_coord[3] == 0 &&
                               "Tensor::concatenate must source whole MMA matrices");
                        out.mma[wid][matrix_idx] = mma[wid][src_tile_coord[1]];
                    } else {
                        src_tensor_coord[kAxis] -= extent(kAxis);
                        const auto src_tile_coord = OT::InvTileLayout::root_coords(src_tensor_coord);
                        assert(src_tile_coord[0] == coords[0] &&
                               "Tensor::concatenate must source whole matrices from the current warp");
                        assert(src_tile_coord[2] == 0 && src_tile_coord[3] == 0 &&
                               "Tensor::concatenate must source whole MMA matrices");
                        out.mma[wid][matrix_idx] = rhs.mma[wid][src_tile_coord[1]];
                    }
                });

                return out;
            }

            template <int Axis, bool ReducePacked = true, bool broadcast = true, typename F>
            DEVICE_HOST auto reduce_axis_impl(F fn) const noexcept {
                static_assert(T == DType::F16,
                              "Tensor::reduce_axis is only implemented for DType::F16");
                static_assert(rank() >= 2,
                              "Tensor::reduce_axis requires rank >= 2");
                static_assert(extent(rank() - 2) % MMAType::ROWS == 0,
                              "reduce on last two dims requires extent(-2) divisible by MMAMatrix::ROWS");
                static_assert(extent(rank() - 1) % MMAType::COLS == 0,
                              "reduce on last two dims requires extent(-1) divisible by MMAMatrix::COLS");

                using TileGrid = mlbased_core::Layout<TILE_ROWS, TILE_COLS>;
                constexpr int kRowTiles = TileGrid::extent(0);
                constexpr int kColTiles = TileGrid::extent(1);
                constexpr int kReduceDim = normalized_dim<Axis>();
                constexpr int kReduceWarpSplits = splits(kReduceDim);
                constexpr bool kAxisSplitAcrossWarps = (kReduceWarpSplits > 1);
                constexpr int kLocalAxisExtent = extent(kReduceDim) / kReduceWarpSplits;
                constexpr bool kReduceInsideMMARows = (kReduceDim == rank() - 2);
                constexpr bool kReduceInsideMMACols = (kReduceDim == rank() - 1);
                constexpr int kReduceWarpGroups = NumWarps / kReduceWarpSplits;
                constexpr int kReduceStageSlots = kReduceWarpSplits / 2;
                static_assert(broadcast || kReduceWarpSplits == 1,
                              "Tensor::reduce_axis without broadcast requires the reduced axis to be unsplit");

                SelfType out;
                auto matrix_is_root_block = [&](int warp_id, int matrix_idx) {
                    return matrix_local_axis_coord<Axis>(warp_id, matrix_idx) == 0;
                };

                // 1) Reduce across MMA tiles per warp first.
                ML_UNROLL
                for (int wid = 0; wid < WARP_ARRAY_SIZE; ++wid) {
                    const int warp = runtime_warp_id(wid);
                    ML_UNROLL
                    for (int matrix_idx = 0; matrix_idx < NUM_MATRICES; ++matrix_idx) {
                        out.mma[wid][matrix_idx] = mma[wid][matrix_idx];
                    }

                    if constexpr (kReduceInsideMMARows) {
                        ML_UNROLL
                        for (int ctile = 0; ctile < kColTiles; ++ctile) {
                            hierarchical_reduce<kRowTiles>([&](int base, int src_row) {
                                const int dst_idx = TileGrid::index({base, ctile});
                                const int src_idx = TileGrid::index({src_row, ctile});
                                out.mma[wid][dst_idx] =
                                    reduce_mma_pair(fn, out.mma[wid][dst_idx], out.mma[wid][src_idx]);
                            });
                        }
                    } else if constexpr (kReduceInsideMMACols) {
                        ML_UNROLL
                        for (int rtile = 0; rtile < kRowTiles; ++rtile) {
                            hierarchical_reduce<kColTiles>([&](int base, int src_col) {
                                const int dst_idx = TileGrid::index({rtile, base});
                                const int src_idx = TileGrid::index({rtile, src_col});
                                out.mma[wid][dst_idx] =
                                    reduce_mma_pair(fn, out.mma[wid][dst_idx], out.mma[wid][src_idx]);
                            });
                        }
                    } else {
                        hierarchical_reduce<kLocalAxisExtent>([&](int id1, int id2) {
                            ML_UNROLL
                            for (int matrix_idx = 0; matrix_idx < NUM_MATRICES; ++matrix_idx) {
                                if (matrix_local_axis_coord<Axis>(warp, matrix_idx) == id1) {
                                    const int src_idx =
                                        matrix_index_for_local_axis_coord<Axis>(warp, matrix_idx, id2);
                                    out.mma[wid][matrix_idx] =
                                        reduce_mma_pair(fn, out.mma[wid][matrix_idx], out.mma[wid][src_idx]);
                                }
                            }
                        });
                    }
                }

                // 2) If reduction axis is split across warps, reduce and broadcast across warps.
                if constexpr (kAxisSplitAcrossWarps) {
#if defined(__CUDA_ARCH__)
                    const int warp_id = get_warp_id();
                    const auto warp_coords = warp_id_to_split_coords(warp_id);
                    const int reduce_coord = warp_coords[kReduceDim];
                    const int reduce_group = warp_reduce_group_index<Axis>(warp_id);

                    auto block_participates = [&](int m) { return matrix_is_root_block(warp_id, m); };

                    __shared__ MMAType
                        warp_reduce_smem[kReduceWarpGroups][kReduceStageSlots][WARP_SIZE][NUM_MATRICES];

                    const int lane_id = static_cast<int>(_lane_id());
                    auto& warp_mats = out.mma[0];

                    hierarchical_reduce<kReduceWarpSplits>([&](int base, int src_off) {
                        const int stage_slot = base / (2 * (src_off - base));

                        if (reduce_coord == src_off) {
                            ML_UNROLL
                            for (int m = 0; m < NUM_MATRICES; ++m) {
                                if (!block_participates(m)) {
                                    continue;
                                }
                                warp_reduce_smem[reduce_group][stage_slot][lane_id][m] = warp_mats[m];
                            }
                        }
                        __syncthreads();

                        if (reduce_coord == base) {
                            ML_UNROLL
                            for (int m = 0; m < NUM_MATRICES; ++m) {
                                if (!block_participates(m)) {
                                    continue;
                                }
                                warp_mats[m] = reduce_mma_pair(
                                    fn, warp_mats[m], warp_reduce_smem[reduce_group][stage_slot][lane_id][m]);
                            }
                        }
                        __syncthreads();
                    });

                    if (reduce_coord == 0) {
                        ML_UNROLL
                        for (int m = 0; m < NUM_MATRICES; ++m) {
                            if (!block_participates(m)) {
                                continue;
                            }
                            warp_reduce_smem[reduce_group][0][lane_id][m] = warp_mats[m];
                        }
                    }
                    __syncthreads();
                    ML_UNROLL
                    for (int m = 0; m < NUM_MATRICES; ++m) {
                        if (!block_participates(m)) {
                            continue;
                        }
                        warp_mats[m] = warp_reduce_smem[reduce_group][0][lane_id][m];
                    }
                    __syncthreads();
#else
                    hierarchical_reduce<kReduceWarpSplits>([&](int base, int src_off) {
                        ML_UNROLL
                        for (int wid = 0; wid < WARP_ARRAY_SIZE; ++wid) {
                            const auto warp_coords = warp_id_to_split_coords(wid);
                            if (warp_coords[kReduceDim] == base) {
                                auto src_coords = warp_coords;
                                src_coords[kReduceDim] = src_off;
                                const int src_wid = split_coords_to_warp_id(src_coords);
                                ML_UNROLL
                                for (int m = 0; m < NUM_MATRICES; ++m) {
                                    if (!matrix_is_root_block(wid, m)) {
                                        continue;
                                    }
                                    out.mma[wid][m] = reduce_mma_pair(fn, out.mma[wid][m], out.mma[src_wid][m]);
                                }
                            }
                        }
                    });

                    ML_UNROLL
                    for (int wid = 0; wid < WARP_ARRAY_SIZE; ++wid) {
                        auto warp_coords = warp_id_to_split_coords(wid);
                        warp_coords[kReduceDim] = 0;
                        const int root_wid = split_coords_to_warp_id(warp_coords);
                        ML_UNROLL
                        for (int m = 0; m < NUM_MATRICES; ++m) {
                            if (!matrix_is_root_block(wid, m)) {
                                continue;
                            }
                            out.mma[wid][m] = out.mma[root_wid][m];
                        }
                    }
#endif
                }

                // 3) Final in-MMA reduction on root tile blocks.
                if constexpr (kReduceInsideMMARows || kReduceInsideMMACols) {
                    ML_UNROLL
                    for (int wid = 0; wid < WARP_ARRAY_SIZE; ++wid) {
                        const int warp = runtime_warp_id(wid);
                        ML_UNROLL
                        for (int matrix_idx = 0; matrix_idx < NUM_MATRICES; ++matrix_idx) {
                            if (!matrix_is_root_block(warp, matrix_idx)) {
                                continue;
                            }
                            if constexpr (kReduceInsideMMARows) {
                                out.mma[wid][matrix_idx] =
                                    out.mma[wid][matrix_idx].template reduce_rows_broadcast<ReducePacked>(fn);
                            } else {
                                out.mma[wid][matrix_idx] =
                                    out.mma[wid][matrix_idx].template reduce_cols_broadcast<ReducePacked>(fn);
                            }
                        }
                    }
                }

                if constexpr (broadcast) {
                    return out.template broadcast_axis<Axis>();
                } else if constexpr (!kReduceInsideMMARows && !kReduceInsideMMACols) {
                    using ShrunkType = typename detail::TensorFromSeq<
                        T,
                        L,
                        typename detail::ReplaceSequenceValue<std::integer_sequence<int, Extents...>, kReduceDim, 1>::type,
                        std::integer_sequence<int, Splits...>>::type;

                    ShrunkType shrunk;
                    ShrunkType::for_each_mma_matrix([&](int wid, int matrix_idx, const IVec<4>& coords) {
                        auto src_tensor_coord = ShrunkType::TileLayout::root_coords(coords);
                        src_tensor_coord[kReduceDim] = 0;
                        const auto src_tile_coord = InvTileLayout::root_coords(src_tensor_coord);
                        assert(src_tile_coord[0] == coords[0] &&
                               "Tensor::reduce_axis shrunk result must stay within the current warp partition");
                        assert(src_tile_coord[2] == 0 && src_tile_coord[3] == 0 &&
                               "Tensor::reduce_axis shrunk result must copy whole MMA matrices");
                        shrunk.mma[wid][matrix_idx] = out.mma[wid][src_tile_coord[1]];
                    });
                    return shrunk;
                } else {
                    return out;
                }
            }

            template <int Axis, bool ReducePacked = true, bool broadcast = true, typename F>
            DEVICE_HOST auto reduce_axis_broadcast(F fn) const noexcept {
                return reduce_axis_impl<Axis, ReducePacked, broadcast>(fn);
            }

            template <int Axis, bool ReducePacked = true>
            DEVICE_HOST SelfType sum_axis_broadcast() const noexcept {
                return reduce_axis_broadcast<Axis, ReducePacked>(hadd2);
            }

            template <int Axis, bool ReducePacked = true, typename F>
            DEVICE_HOST auto reduce_axis(F fn) const noexcept {
                return reduce_axis_impl<Axis, ReducePacked, false>(fn);
            }

            template <int NativeW>
            DEVICE_HOST auto avg_pool_interleaved_layout() const noexcept {
                static_assert(T == DType::F16,
                              "Tensor::avg_pool_interleaved_layout is only implemented for DType::F16");
                static_assert(L == MatrixLayout::A,
                              "Tensor::avg_pool_interleaved_layout is only implemented for A-layout tensors");
                static_assert(rank() >= 2,
                              "Tensor::avg_pool_interleaved_layout requires rank >= 2");
                static_assert(splits(-2) == 1,
                              "Tensor::avg_pool_interleaved_layout requires dim -2 to be unsplit");
                static_assert(NativeW > 0 && (NativeW % 2) == 0,
                              "Tensor::avg_pool_interleaved_layout requires an even native width");
                static_assert((extent(-2) % (NativeW * MMAType::ROWS)) == 0,
                              "Tensor::avg_pool_interleaved_layout requires dim -2 to contain whole native rows");
                static_assert(((extent(-2) / (NativeW * MMAType::ROWS)) % 2) == 0,
                              "Tensor::avg_pool_interleaved_layout requires an even native height");

                constexpr int kRowDim = rank() - 2;
                constexpr int kOutNativeW = NativeW / 2;
                using PooledExtents = typename detail::ReplaceSequenceValue<
                    std::integer_sequence<int, Extents...>,
                    kRowDim,
                    extent(kRowDim) / 4>::type;
                using SplitSeq = std::integer_sequence<int, Splits...>;
                using Out = typename detail::TensorFromSeq<T, L, PooledExtents, SplitSeq>::type;

                Out out{};

                auto avg_word = [](uint a, uint b, uint c, uint d) noexcept {
                    const uint sum01 = detail::reduce_word_pair(hadd2, a, b);
                    const uint sum23 = detail::reduce_word_pair(hadd2, c, d);
                    const uint sum = detail::reduce_word_pair(hadd2, sum01, sum23);
                    const half scale = __float2half_rn(0.25f);
                    return bitcast<uint>(hmul2(bitcast<half2>(sum), ::make_half2(scale, scale)));
                };

                Out::for_each_mma_matrix([&](int wid, int matrix_idx, const IVec<4>& coords) {
                    const int warp = Out::runtime_warp_id(wid);
                    auto out_root = Out::matrix_root_tensor_coords(warp, matrix_idx);
                    const int out_native = out_root[kRowDim] / MMAType::ROWS;
                    const int out_native_h = out_native / kOutNativeW;
                    const int out_native_w = out_native % kOutNativeW;

                    static_for<MMAType::NUM_REGS>([&]<int reg>() {
                        constexpr int dst_reg_row = reg & 1;
                        constexpr int dst_reg_col = reg >> 1;
                        constexpr int src_reg0 = dst_reg_col * MMAType::NUM_REG_ROWS;
                        constexpr int src_reg1 = src_reg0 + 1;

                        const int src_native_h = (2 * out_native_h) + dst_reg_row;
                        const int src_native_w = 2 * out_native_w;
                        auto left_root = out_root;
                        auto right_root = out_root;
                        left_root[kRowDim] = ((src_native_h * NativeW) + src_native_w) * MMAType::ROWS;
                        right_root[kRowDim] = left_root[kRowDim] + MMAType::ROWS;

                        const auto left_tile = InvTileLayout::root_coords(left_root);
                        const auto right_tile = InvTileLayout::root_coords(right_root);
                        assert(left_tile[0] == coords[0] &&
                               right_tile[0] == coords[0] &&
                               "Tensor::avg_pool_interleaved_layout must stay within the current warp partition");
                        assert(left_tile[2] == 0 && left_tile[3] == 0 &&
                               right_tile[2] == 0 && right_tile[3] == 0 &&
                               "Tensor::avg_pool_interleaved_layout must source whole MMA matrices");

#if defined(__CUDA_ARCH__)
                        const int lane_id = static_cast<int>(_lane_id());
                        const int sel = ((lane_id & 8) >> 2) | ((lane_id & 16) >> 4);
                        const int base = ((lane_id & 4) << 1) | (lane_id & 3);
                        const uint src0 = mma[0][left_tile[1]].reg[0][src_reg0];
                        const uint src1 = mma[0][left_tile[1]].reg[0][src_reg1];
                        const uint src2 = mma[0][right_tile[1]].reg[0][src_reg0];
                        const uint src3 = mma[0][right_tile[1]].reg[0][src_reg1];
                        constexpr unsigned kMask = 0xffffffffu;
                        auto pick = [&](int src_lane) {
                            const uint v0 = __shfl_sync(kMask, src0, src_lane);
                            const uint v1 = __shfl_sync(kMask, src1, src_lane);
                            const uint v2 = __shfl_sync(kMask, src2, src_lane);
                            const uint v3 = __shfl_sync(kMask, src3, src_lane);
                            return sel == 0 ? v0 : (sel == 1 ? v1 : (sel == 2 ? v2 : v3));
                        };
                        out.mma[0][matrix_idx].reg[0][reg] =
                            avg_word(pick(base), pick(base | 4), pick(base | 16), pick(base | 20));
#else
                        ML_UNROLL
                        for (int lane = 0; lane < WARP_SIZE; ++lane) {
                            const int sel = ((lane & 8) >> 2) | ((lane & 16) >> 4);
                            const int base = ((lane & 4) << 1) | (lane & 3);
                            auto pick = [&](int src_lane) {
                                const uint values[4] = {
                                    mma[wid][left_tile[1]].reg[src_lane][src_reg0],
                                    mma[wid][left_tile[1]].reg[src_lane][src_reg1],
                                    mma[wid][right_tile[1]].reg[src_lane][src_reg0],
                                    mma[wid][right_tile[1]].reg[src_lane][src_reg1],
                                };
                                return values[sel];
                            };
                            out.mma[wid][matrix_idx].reg[lane][reg] =
                                avg_word(pick(base), pick(base | 4), pick(base | 16), pick(base | 20));
                        }
#endif
                    });
                });

                return out;
            }

            template <int Width>
            DEVICE_HOST auto average_pool() const noexcept {
                static_assert(T == DType::F16,
                              "Tensor::average_pool is only implemented for DType::F16");
                static_assert(L == MatrixLayout::A,
                              "Tensor::average_pool is only implemented for A-layout tensors");
                static_assert(rank() >= 2,
                              "Tensor::average_pool requires rank >= 2");
                static_assert(splits(-2) == 1,
                              "Tensor::average_pool requires dim -2 to be unsplit");
                static_assert(MMAType::ROWS == 16 && MMAType::ROWS_PER_REG == 8 &&
                                  MMAType::NUM_REGS == 4 && MMAType::SQRT_ROWS == 4,
                              "Tensor::average_pool currently expects the FP16 A-layout MMA register geometry");
                static_assert(Width > 0 && (Width % MMAType::SQRT_ROWS) == 0,
                              "Tensor::average_pool requires logical width to be divisible by MMAType::SQRT_ROWS");
                static_assert((extent(-2) % Width) == 0,
                              "Tensor::average_pool requires dim -2 to contain whole logical rows");
                static_assert(((extent(-2) / Width) % 2) == 0,
                              "Tensor::average_pool requires an even logical height");
                static_assert(((extent(-2) / 4) % MMAType::ROWS) == 0,
                              "Tensor::average_pool requires the pooled row extent to be MMA-row aligned");

                constexpr int kRowDim = rank() - 2;
                constexpr int kOutputWidth = Width / 2;
                constexpr int kInputNativeW = Width / MMAType::SQRT_ROWS;
                using PooledExtents = typename detail::ReplaceSequenceValue<
                    std::integer_sequence<int, Extents...>,
                    kRowDim,
                    extent(kRowDim) / 4>::type;
                using SplitSeq = std::integer_sequence<int, Splits...>;
                using Out = typename detail::TensorFromSeq<T, L, PooledExtents, SplitSeq>::type;

                Out out{};

                auto avg_word = [](uint a, uint b, uint c, uint d) noexcept {
                    const uint sum01 = detail::reduce_word_pair(hadd2, a, b);
                    const uint sum23 = detail::reduce_word_pair(hadd2, c, d);
                    const uint sum = detail::reduce_word_pair(hadd2, sum01, sum23);
                    const half scale = __float2half_rn(0.25f);
                    return bitcast<uint>(hmul2(bitcast<half2>(sum), ::make_half2(scale, scale)));
                };

                Out::for_each_mma_matrix([&](int wid, int matrix_idx, const IVec<4>& coords) {
                    const int warp = Out::runtime_warp_id(wid);
                    auto out_root = Out::matrix_root_tensor_coords(warp, matrix_idx);

                    static_for<MMAType::NUM_REGS>([&]<int reg>() {
                        constexpr int dst_reg_row = reg & 1;
                        constexpr int dst_reg_col = reg >> 1;
                        const int out_flat_base = out_root[kRowDim] + dst_reg_row * MMAType::ROWS_PER_REG;

                        int src_matrix_idx[4]{};
                        int src_reg_idx[4]{};
                        ML_UNROLL
                        for (int group = 0; group < 4; ++group) {
                            const int out_group_flat = out_flat_base + 2 * group;
                            const int out_h = out_group_flat / kOutputWidth;
                            const int out_w = out_group_flat % kOutputWidth;
                            const int src_h = 2 * out_h;
                            const int src_w = 2 * out_w;
                            const int src_native_h = src_h / MMAType::SQRT_ROWS;
                            const int src_native_w = src_w / MMAType::SQRT_ROWS;
                            const int src_reg_row = (src_h % MMAType::SQRT_ROWS) / 2;

                            auto src_root = out_root;
                            src_root[kRowDim] =
                                ((src_native_h * kInputNativeW) + src_native_w) * MMAType::ROWS;
                            const auto src_tile = InvTileLayout::root_coords(src_root);
                            assert(src_tile[0] == coords[0] &&
                                   "Tensor::average_pool must stay within the current warp partition");
                            assert(src_tile[2] == 0 && src_tile[3] == 0 &&
                                   "Tensor::average_pool must source whole MMA matrices");

                            src_matrix_idx[group] = src_tile[1];
                            src_reg_idx[group] = MMAType::to_reg_idx(src_reg_row, dst_reg_col);
                        }

#if defined(__CUDA_ARCH__)
                        const int lane_id = static_cast<int>(_lane_id());
                        const uint reg0 = mma[0][src_matrix_idx[0]].reg[0][src_reg_idx[0]];
                        const uint reg1 = mma[0][src_matrix_idx[1]].reg[0][src_reg_idx[1]];
                        const uint reg2 = mma[0][src_matrix_idx[2]].reg[0][src_reg_idx[2]];
                        const uint reg3 = mma[0][src_matrix_idx[3]].reg[0][src_reg_idx[3]];

                        const uint reg0_step0 = (lane_id & 4) ? reg1 : reg0;
                        const uint reg1_step0 = (lane_id & 4) ? reg0 : reg1;
                        const uint reg2_step0 = (lane_id & 4) ? reg3 : reg2;
                        const uint reg3_step0 = (lane_id & 4) ? reg2 : reg3;

                        const uint reg0_step1 = (lane_id & 16) ? reg2_step0 : reg0_step0;
                        const uint reg1_step1 = (lane_id & 16) ? reg3_step0 : reg1_step0;
                        const uint reg2_step1 = (lane_id & 16) ? reg0_step0 : reg2_step0;
                        const uint reg3_step1 = (lane_id & 16) ? reg1_step0 : reg3_step0;

                        const int lane0 = (lane_id & 16) | ((lane_id & 4) << 1) |
                                          ((lane_id & 8) >> 1) | (lane_id & 3);
                        const int lane1 = (lane_id & 16) | ((lane_id & 4) << 1) |
                                          (((~lane_id) & 8) >> 1) | (lane_id & 3);
                        const int lane2 = ((~lane_id) & 16) | ((lane_id & 4) << 1) |
                                          ((lane_id & 8) >> 1) | (lane_id & 3);
                        const int lane3 = ((~lane_id) & 16) | ((lane_id & 4) << 1) |
                                          (((~lane_id) & 8) >> 1) | (lane_id & 3);

                        constexpr unsigned kMask = 0xffffffffu;
                        out.mma[0][matrix_idx].reg[0][reg] =
                            avg_word(__shfl_sync(kMask, reg0_step1, lane0),
                                     __shfl_sync(kMask, reg1_step1, lane1),
                                     __shfl_sync(kMask, reg2_step1, lane2),
                                     __shfl_sync(kMask, reg3_step1, lane3));
#else
                        auto step1_value = [&](int lane, int group) {
                            const uint regs[4] = {
                                mma[wid][src_matrix_idx[0]].reg[lane][src_reg_idx[0]],
                                mma[wid][src_matrix_idx[1]].reg[lane][src_reg_idx[1]],
                                mma[wid][src_matrix_idx[2]].reg[lane][src_reg_idx[2]],
                                mma[wid][src_matrix_idx[3]].reg[lane][src_reg_idx[3]],
                            };

                            const uint reg0_step0 = (lane & 4) ? regs[1] : regs[0];
                            const uint reg1_step0 = (lane & 4) ? regs[0] : regs[1];
                            const uint reg2_step0 = (lane & 4) ? regs[3] : regs[2];
                            const uint reg3_step0 = (lane & 4) ? regs[2] : regs[3];

                            const uint values[4] = {
                                (lane & 16) ? reg2_step0 : reg0_step0,
                                (lane & 16) ? reg3_step0 : reg1_step0,
                                (lane & 16) ? reg0_step0 : reg2_step0,
                                (lane & 16) ? reg1_step0 : reg3_step0,
                            };
                            return values[group];
                        };

                        ML_UNROLL
                        for (int lane = 0; lane < WARP_SIZE; ++lane) {
                            const int lane0 = (lane & 16) | ((lane & 4) << 1) |
                                              ((lane & 8) >> 1) | (lane & 3);
                            const int lane1 = (lane & 16) | ((lane & 4) << 1) |
                                              (((~lane) & 8) >> 1) | (lane & 3);
                            const int lane2 = ((~lane) & 16) | ((lane & 4) << 1) |
                                              ((lane & 8) >> 1) | (lane & 3);
                            const int lane3 = ((~lane) & 16) | ((lane & 4) << 1) |
                                              (((~lane) & 8) >> 1) | (lane & 3);

                            out.mma[wid][matrix_idx].reg[lane][reg] =
                                avg_word(step1_value(lane0, 0),
                                         step1_value(lane1, 1),
                                         step1_value(lane2, 2),
                                         step1_value(lane3, 3));
                        }
#endif
                    });
                });

                return out;
            }

            template <int NativeW>
            DEVICE_HOST auto nearest_upsample_interleaved_layout() const noexcept {
                static_assert(T == DType::F16,
                              "Tensor::nearest_upsample_interleaved_layout is only implemented for DType::F16");
                static_assert(L == MatrixLayout::A,
                              "Tensor::nearest_upsample_interleaved_layout is only implemented for A-layout tensors");
                static_assert(rank() >= 2,
                              "Tensor::nearest_upsample_interleaved_layout requires rank >= 2");
                static_assert(splits(-2) == 1,
                              "Tensor::nearest_upsample_interleaved_layout requires dim -2 to be unsplit");
                static_assert(NativeW > 0,
                              "Tensor::nearest_upsample_interleaved_layout requires a positive native width");
                static_assert((extent(-2) % (NativeW * MMAType::ROWS)) == 0,
                              "Tensor::nearest_upsample_interleaved_layout requires dim -2 to contain whole native rows");

                constexpr int kRowDim = rank() - 2;
                constexpr int kOutNativeW = 2 * NativeW;
                using UpsampledExtents = typename detail::ReplaceSequenceValue<
                    std::integer_sequence<int, Extents...>,
                    kRowDim,
                    extent(kRowDim) * 4>::type;
                using SplitSeq = std::integer_sequence<int, Splits...>;
                using Out = typename detail::TensorFromSeq<T, L, UpsampledExtents, SplitSeq>::type;

                Out out{};

                Out::for_each_mma_matrix([&](int wid, int matrix_idx, const IVec<4>& coords) {
                    const int warp = Out::runtime_warp_id(wid);
                    auto out_root = Out::matrix_root_tensor_coords(warp, matrix_idx);
                    const int out_native = out_root[kRowDim] / MMAType::ROWS;
                    const int out_native_h = out_native / kOutNativeW;
                    const int out_native_w = out_native % kOutNativeW;
                    const int phase_h = out_native_h & 1;
                    const int phase_w_lane = (out_native_w & 1) << 3;

                    auto src_root = out_root;
                    src_root[kRowDim] = (((out_native_h >> 1) * NativeW) + (out_native_w >> 1)) * MMAType::ROWS;
                    const auto src_tile = InvTileLayout::root_coords(src_root);
                    assert(src_tile[0] == coords[0] &&
                           "Tensor::nearest_upsample_interleaved_layout must stay within the current warp partition");
                    assert(src_tile[2] == 0 && src_tile[3] == 0 &&
                           "Tensor::nearest_upsample_interleaved_layout must source whole MMA matrices");

#if defined(__CUDA_ARCH__)
                    const int lane_id = static_cast<int>(_lane_id());
                    const int src_lane_base = ((lane_id & 8) >> 1) | (lane_id & 3) | phase_w_lane;
                    constexpr unsigned kMask = 0xffffffffu;
                    static_for<MMAType::NUM_REGS>([&]<int reg>() {
                        constexpr int src_reg_base = reg & 2;
                        constexpr int src_lane_reg = (reg & 1) << 4;
                        const int src_lane = src_lane_base | src_lane_reg;
                        const uint src_even = mma[0][src_tile[1]].reg[0][src_reg_base];
                        const uint src_odd = mma[0][src_tile[1]].reg[0][src_reg_base + 1];
                        const uint src = (phase_h == 0) ? src_even : src_odd;
                        out.mma[0][matrix_idx].reg[0][reg] = __shfl_sync(kMask, src, src_lane);
                    });
#else
                    ML_UNROLL
                    for (int lane = 0; lane < WARP_SIZE; ++lane) {
                        const int src_lane_base = ((lane & 8) >> 1) | (lane & 3) | phase_w_lane;
                        static_for<MMAType::NUM_REGS>([&]<int reg>() {
                            constexpr int src_reg_base = reg & 2;
                            constexpr int src_lane_reg = (reg & 1) << 4;
                            const int src_lane = src_lane_base | src_lane_reg;
                            out.mma[wid][matrix_idx].reg[lane][reg] =
                                mma[wid][src_tile[1]].reg[src_lane][src_reg_base + phase_h];
                        });
                    }
#endif
                });

                return out;
            }

            template <int Width>
            DEVICE_HOST auto nearest_upsample() const noexcept {
                static_assert(T == DType::F16,
                              "Tensor::nearest_upsample is only implemented for DType::F16");
                static_assert(L == MatrixLayout::A,
                              "Tensor::nearest_upsample is only implemented for A-layout tensors");
                static_assert(rank() >= 2,
                              "Tensor::nearest_upsample requires rank >= 2");
                static_assert(splits(-2) == 1,
                              "Tensor::nearest_upsample requires dim -2 to be unsplit");
                static_assert(MMAType::ROWS == 16 && MMAType::ROWS_PER_REG == 8 &&
                                  MMAType::NUM_REGS == 4 && MMAType::SQRT_ROWS == 4,
                              "Tensor::nearest_upsample currently expects the FP16 A-layout MMA register geometry");
                static_assert(Width > 0 && ((2 * Width) % MMAType::SQRT_ROWS) == 0,
                              "Tensor::nearest_upsample requires 2*logical width to be divisible by MMAType::SQRT_ROWS");
                static_assert((extent(-2) % Width) == 0,
                              "Tensor::nearest_upsample requires dim -2 to contain whole logical rows");
                static_assert(((extent(-2) / Width) % 2) == 0,
                              "Tensor::nearest_upsample requires an even logical height");

                constexpr int kRowDim = rank() - 2;
                constexpr int kOutputNativeW = (2 * Width) / MMAType::SQRT_ROWS;
                using UpsampledExtents = typename detail::ReplaceSequenceValue<
                    std::integer_sequence<int, Extents...>,
                    kRowDim,
                    extent(kRowDim) * 4>::type;
                using SplitSeq = std::integer_sequence<int, Splits...>;
                using Out = typename detail::TensorFromSeq<T, L, UpsampledExtents, SplitSeq>::type;

                Out out{};

                SelfType::for_each_mma_matrix([&](int wid, int matrix_idx, const IVec<4>& coords) {
                    const int warp = SelfType::runtime_warp_id(wid);
                    auto src_root = SelfType::matrix_root_tensor_coords(warp, matrix_idx);

                    static_for<MMAType::NUM_REGS>([&]<int reg>() {
                        constexpr int src_reg_row = reg & 1;
                        constexpr int src_reg_col = reg >> 1;
                        const int src_flat_base = src_root[kRowDim] + src_reg_row * MMAType::ROWS_PER_REG;

                        int dst_matrix_idx[4]{};
                        int dst_reg_idx[4]{};
                        ML_UNROLL
                        for (int group = 0; group < 4; ++group) {
                            const int src_group_flat = src_flat_base + 2 * group;
                            const int src_h = src_group_flat / Width;
                            const int src_w = src_group_flat % Width;
                            const int out_h = 2 * src_h;
                            const int out_w = 2 * src_w;
                            const int out_native_h = out_h / MMAType::SQRT_ROWS;
                            const int out_native_w = out_w / MMAType::SQRT_ROWS;
                            const int out_reg_row = (out_h % MMAType::SQRT_ROWS) / 2;

                            auto dst_root = src_root;
                            dst_root[kRowDim] =
                                ((out_native_h * kOutputNativeW) + out_native_w) * MMAType::ROWS;
                            const auto dst_tile = Out::InvTileLayout::root_coords(dst_root);
                            assert(dst_tile[0] == coords[0] &&
                                   "Tensor::nearest_upsample must stay within the current warp partition");
                            assert(dst_tile[2] == 0 && dst_tile[3] == 0 &&
                                   "Tensor::nearest_upsample must write whole MMA matrices");

                            dst_matrix_idx[group] = dst_tile[1];
                            dst_reg_idx[group] = MMAType::to_reg_idx(out_reg_row, src_reg_col);
                        }

#if defined(__CUDA_ARCH__)
                        const int lane_id = static_cast<int>(_lane_id());
                        const uint src = mma[0][matrix_idx].reg[0][reg];

                        const int lane0 = (lane_id & 16) | ((lane_id & 4) << 1) |
                                          ((lane_id & 8) >> 1) | (lane_id & 3);
                        const int lane1 = (lane_id & 16) | ((lane_id & 8) >> 1) |
                                          (((~lane_id) & 4) << 1) | (lane_id & 3);
                        const int lane2 = ((~lane_id) & 16) | ((lane_id & 4) << 1) |
                                          ((lane_id & 8) >> 1) | (lane_id & 3);
                        const int lane3 = ((~lane_id) & 16) | ((lane_id & 8) >> 1) |
                                          (((~lane_id) & 4) << 1) | (lane_id & 3);

                        constexpr unsigned kMask = 0xffffffffu;
                        const uint reg0_step1 = __shfl_sync(kMask, src, lane0);
                        const uint reg1_step1 = __shfl_sync(kMask, src, lane1);
                        const uint reg2_step1 = __shfl_sync(kMask, src, lane2);
                        const uint reg3_step1 = __shfl_sync(kMask, src, lane3);

                        const uint reg0_step0 = (lane_id & 16) ? reg2_step1 : reg0_step1;
                        const uint reg1_step0 = (lane_id & 16) ? reg3_step1 : reg1_step1;
                        const uint reg2_step0 = (lane_id & 16) ? reg0_step1 : reg2_step1;
                        const uint reg3_step0 = (lane_id & 16) ? reg1_step1 : reg3_step1;

                        out.mma[0][dst_matrix_idx[0]].reg[0][dst_reg_idx[0]] =
                            (lane_id & 4) ? reg1_step0 : reg0_step0;
                        out.mma[0][dst_matrix_idx[1]].reg[0][dst_reg_idx[1]] =
                            (lane_id & 4) ? reg0_step0 : reg1_step0;
                        out.mma[0][dst_matrix_idx[2]].reg[0][dst_reg_idx[2]] =
                            (lane_id & 4) ? reg3_step0 : reg2_step0;
                        out.mma[0][dst_matrix_idx[3]].reg[0][dst_reg_idx[3]] =
                            (lane_id & 4) ? reg2_step0 : reg3_step0;
#else
                        auto inverse_shuffle_value = [&](int lane, int group) {
                            const int lane0 = (lane & 16) | ((lane & 4) << 1) |
                                              ((lane & 8) >> 1) | (lane & 3);
                            const int lane1 = (lane & 16) | ((lane & 8) >> 1) |
                                              (((~lane) & 4) << 1) | (lane & 3);
                            const int lane2 = ((~lane) & 16) | ((lane & 4) << 1) |
                                              ((lane & 8) >> 1) | (lane & 3);
                            const int lane3 = ((~lane) & 16) | ((lane & 8) >> 1) |
                                              (((~lane) & 4) << 1) | (lane & 3);

                            const uint values[4] = {
                                mma[wid][matrix_idx].reg[lane0][reg],
                                mma[wid][matrix_idx].reg[lane1][reg],
                                mma[wid][matrix_idx].reg[lane2][reg],
                                mma[wid][matrix_idx].reg[lane3][reg],
                            };
                            return values[group];
                        };

                        ML_UNROLL
                        for (int lane = 0; lane < WARP_SIZE; ++lane) {
                            const uint reg0_step1 = inverse_shuffle_value(lane, 0);
                            const uint reg1_step1 = inverse_shuffle_value(lane, 1);
                            const uint reg2_step1 = inverse_shuffle_value(lane, 2);
                            const uint reg3_step1 = inverse_shuffle_value(lane, 3);

                            const uint reg0_step0 = (lane & 16) ? reg2_step1 : reg0_step1;
                            const uint reg1_step0 = (lane & 16) ? reg3_step1 : reg1_step1;
                            const uint reg2_step0 = (lane & 16) ? reg0_step1 : reg2_step1;
                            const uint reg3_step0 = (lane & 16) ? reg1_step1 : reg3_step1;

                            out.mma[wid][dst_matrix_idx[0]].reg[lane][dst_reg_idx[0]] =
                                (lane & 4) ? reg1_step0 : reg0_step0;
                            out.mma[wid][dst_matrix_idx[1]].reg[lane][dst_reg_idx[1]] =
                                (lane & 4) ? reg0_step0 : reg1_step0;
                            out.mma[wid][dst_matrix_idx[2]].reg[lane][dst_reg_idx[2]] =
                                (lane & 4) ? reg3_step0 : reg2_step0;
                            out.mma[wid][dst_matrix_idx[3]].reg[lane][dst_reg_idx[3]] =
                                (lane & 4) ? reg2_step0 : reg3_step0;
                        }
#endif
                    });
                });

                return out;
            }

            template <typename F>
            DEVICE_HOST auto reduce_to_row_major_m16(F fn) const noexcept {
                // Keep an M16 row reduction broadcast in the native A fragment.
                static_assert(T == DType::F16,
                              "Tensor::reduce_to_row_major_m16 is FP16-only");
                static_assert(L == MatrixLayout::A,
                              "Tensor::reduce_to_row_major_m16 requires A-layout");
                static_assert(rank() >= 2,
                              "Tensor::reduce_to_row_major_m16 requires rank >= 2");
                static_assert(splits(-1) == 1,
                              "Tensor::reduce_to_row_major_m16 requires an unsplit reduce axis");
                static_assert(per_warp_extent(-2) == MMAType::ROWS,
                              "Tensor::reduce_to_row_major_m16 expects one M16 row tile per warp");
                static_assert(per_warp_extent(-1) % MMAType::COLS == 0,
                              "Tensor::reduce_to_row_major_m16 requires native N alignment");
                return reduce_axis_broadcast<-1>(fn);
            }
            MMAType mma[WARP_ARRAY_SIZE][NUM_MATRICES];
        };

        //WarpSplit::Tensor aliases
        template <DType T, int... Extents> using TensorA = Tensor<T, MatrixLayout::A, Extents...>;
        template <DType T, int... Extents> using TensorB = Tensor<T, MatrixLayout::B, Extents...>;
        template <int... Extents> using HTensorA = TensorA<DType::F16, Extents...>;
        template <int... Extents> using HTensorB = TensorB<DType::F16, Extents...>;
        template <int... Extents> using QTensorA = TensorA<DType::F8, Extents...>;
        template <int... Extents> using QTensorB = TensorB<DType::F8, Extents...>;

        // Free function wrapper for TensorA::map_tensor.
        // Enables ADL and provides a familiar functional interface.
        template <typename F, typename T, typename... Tensors>
            requires IsTensor<T> &&
            (sizeof...(Tensors) == 0 || (std::same_as<Tensors, T> && ...)) DEVICE_HOST
        auto map_tensor(F fn, const T &m0, const Tensors &...tensors) noexcept -> T {
            return m0.map_tensor(fn, typename T::TensorLayout{}, tensors...);
        }
    };
     
};

// Global aliases for the common single-warp, no-split case.
// Extents determine the WarpSplit arity and each split is fixed to 1.
template <DType T, MatrixLayout L, int D0, int... Dims>
using Tensor = typename Kernel<1>::template WarpSplit<1, ((void)Dims, 1)...>::template Tensor<T, L, D0, Dims...>;

template <DType T, int D0, int... Dims>
using TensorA = Tensor<T, MatrixLayout::A, D0, Dims...>;

template <DType T, int D0, int... Dims>
using TensorB = Tensor<T, MatrixLayout::B, D0, Dims...>;

template <int D0, int... Dims>
using HTensorA = TensorA<DType::F16, D0, Dims...>;

template <int D0, int... Dims>
using HTensorB = TensorB<DType::F16, D0, Dims...>;

template <int D0, int... Dims>
using QTensorA = TensorA<DType::F8, D0, Dims...>;

template <int D0, int... Dims>
using QTensorB = TensorB<DType::F8, D0, Dims...>;


namespace detail {

template <typename TensorT, typename Seq>
struct TensorDimSequences;

template <typename TensorT, int... I>
struct TensorDimSequences<TensorT, std::integer_sequence<int, I...>> {
    using Extents = std::integer_sequence<int, std::remove_cvref_t<TensorT>::extent(I)...>;
    using Splits = std::integer_sequence<int, std::remove_cvref_t<TensorT>::splits(I)...>;
};

template <typename TensorT, DType T>
struct RebindTensorType {
    using Tensor = std::remove_cvref_t<TensorT>;
    using Seq = std::make_integer_sequence<int, Tensor::rank()>;
    using Dims = TensorDimSequences<Tensor, Seq>;
    using type = typename TensorFromSeq<T,
                                        Tensor::Layout,
                                        typename Dims::Extents,
                                        typename Dims::Splits>::type;
};

} // namespace detail

template <typename TensorT>
    requires AreTensorTypes<TensorT> && (std::remove_cvref_t<TensorT>::Type == DType::F16)
DEVICE_HOST inline auto h2q(const TensorT &h) {
    using HTensor = std::remove_cvref_t<TensorT>;
    using QTensor = typename detail::RebindTensorType<HTensor, DType::F8>::type;
    static_assert(HTensor::Layout == MatrixLayout::A || HTensor::Layout == MatrixLayout::B,
                  "h2q(tensor): unsupported layout");

    QTensor out{};
    QTensor::for_each_mma_matrix([&](int wid, int q_matrix_idx, const IVec<4>&) {
        const int warp = QTensor::runtime_warp_id(wid);
        const auto q_root = QTensor::matrix_root_tensor_coords(warp, q_matrix_idx);
        auto h_root0 = q_root;
        auto h_root1 = q_root;
        if constexpr (HTensor::Layout == MatrixLayout::A) {
            h_root1[HTensor::rank() - 1] += HTensor::MMAType::COLS;
            const int h_matrix_idx0 = HTensor::InvTileLayout::root_coords(h_root0)[1];
            const int h_matrix_idx1 = HTensor::InvTileLayout::root_coords(h_root1)[1];
            out.mma[wid][q_matrix_idx] = mlbased_core::h2q(h.mma[wid][h_matrix_idx0], h.mma[wid][h_matrix_idx1]);
        } else {
            h_root1[HTensor::rank() - 2] += HTensor::MMAType::ROWS;
            const int h_matrix_idx0 = HTensor::InvTileLayout::root_coords(h_root0)[1];
            const int h_matrix_idx1 = HTensor::InvTileLayout::root_coords(h_root1)[1];
            out.mma[wid][q_matrix_idx] = mlbased_core::h2q(h.mma[wid][h_matrix_idx0], h.mma[wid][h_matrix_idx1]);
        }
    });
    return out;
}

template <typename TensorT>
    requires AreTensorTypes<TensorT> && (std::remove_cvref_t<TensorT>::Type == DType::F8)
DEVICE_HOST inline auto q2h(const TensorT &q) {
    using QTensor = std::remove_cvref_t<TensorT>;
    using HTensor = typename detail::RebindTensorType<QTensor, DType::F16>::type;
    static_assert(QTensor::Layout == MatrixLayout::A || QTensor::Layout == MatrixLayout::B,
                  "q2h(tensor): unsupported layout");

    HTensor out{};
    QTensor::for_each_mma_matrix([&](int wid, int q_matrix_idx, const IVec<4>&) {
        const int warp = QTensor::runtime_warp_id(wid);
        const auto q_root = QTensor::matrix_root_tensor_coords(warp, q_matrix_idx);
        auto h_root0 = q_root;
        auto h_root1 = q_root;
        const auto h = mlbased_core::q2h(q.mma[wid][q_matrix_idx]);
        if constexpr (QTensor::Layout == MatrixLayout::A) {
            h_root1[QTensor::rank() - 1] += HTensor::MMAType::COLS;
            const int h_matrix_idx0 = HTensor::InvTileLayout::root_coords(h_root0)[1];
            const int h_matrix_idx1 = HTensor::InvTileLayout::root_coords(h_root1)[1];
            out.mma[wid][h_matrix_idx0] = h.lo;
            out.mma[wid][h_matrix_idx1] = h.hi;
        } else {
            h_root1[QTensor::rank() - 2] += HTensor::MMAType::ROWS;
            const int h_matrix_idx0 = HTensor::InvTileLayout::root_coords(h_root0)[1];
            const int h_matrix_idx1 = HTensor::InvTileLayout::root_coords(h_root1)[1];
            out.mma[wid][h_matrix_idx0] = h.lo;
            out.mma[wid][h_matrix_idx1] = h.hi;
        }
    });
    return out;
}

// BMMA implementation with pre-materialized tensor types.

namespace detail {

template <typename TensorD, typename TensorB, typename TensorC>
DEVICE_HOST inline constexpr void check_bmma_shape_compatible(const TensorD &,
                                                              const TensorB &,
                                                              const TensorC &) {
    static_assert(TensorC::Type == DType::F16,
                  "bmma: accumulator/output tensor must be F16");

    static_assert(TensorD::Layout == MatrixLayout::A, "bmma: A must have A layout");
    static_assert(TensorC::Layout == MatrixLayout::A, "bmma: C must have A layout");
    static_assert(TensorB::Layout == MatrixLayout::B, "bmma: B must have B layout");

    static_assert(TensorD::rank() == TensorB::rank() && TensorD::rank() == TensorC::rank(),
                  "bmma: The rank of A, B, and C must match");
    static_assert(TensorD::extent(-1) == TensorB::extent(-2),
                  "bmma: dimension -1 of a must match dimension -2 of b");
    static_assert(TensorD::extent(-2) == TensorC::extent(-2),
                  "bmma: dimension -2 of a must match dimension -2 of c");
    static_assert(TensorB::extent(-1) == TensorC::extent(-1),
                  "bmma: dimension -1 of b must match dimension -1 of c");

    static_assert(
        []() constexpr {
            ML_UNROLL
            for (int d = 0; d < TensorD::rank() - 2; ++d) {
                if (TensorD::extent(d) != TensorB::extent(d) ||
                    TensorD::extent(d) != TensorC::extent(d)) {
                    return false;
                }
            }
            return true;
        }(),
        "bmma: batch extents must match for all dimensions except the last two");

    static_assert(
        []() constexpr {
            // Restrict BMM to no splitting along matrix dimensions for A/B.
            if (TensorD::splits(-2) != 1 || TensorD::splits(-1) != 1 ||
                TensorB::splits(-2) != 1 || TensorB::splits(-1) != 1) {
                return false;
            }
            if (TensorC::splits(-2) != TensorD::splits(-2) ||
                TensorC::splits(-1) != TensorB::splits(-1)) {
                return false;
            }
            ML_UNROLL
            for (int d = 0; d < TensorD::rank() - 2; ++d) {
                if (TensorD::splits(d) != TensorC::splits(d)) {
                    return false;
                }
            }
            ML_UNROLL
            for (int d = 0; d < TensorD::rank() - 3; ++d) {
                if (TensorD::splits(d) != TensorB::splits(d)) {
                    return false;
                }
            }
            return true;
        }(),
        "bmma: invalid split compatibility across A/B/C");

    static_assert(TensorD::NUM_WARPS == TensorB::NUM_WARPS &&
                      TensorD::NUM_WARPS == TensorC::NUM_WARPS,
                  "bmma: logical warp counts must match");
}

template <typename TensorD, typename TensorB, typename TensorC>
DEVICE_HOST inline constexpr void check_bmma_same_type_compatible(const TensorD &a,
                                                                  const TensorB &b,
                                                                  const TensorC &c) {
    check_bmma_shape_compatible(a, b, c);
    static_assert(TensorD::Type == TensorB::Type,
                  "bmma: A and B tensor types must match");
    static_assert(TensorD::Type == DType::F16 || TensorD::Type == DType::F8,
                  "bmma: only F16 and F8 inputs are supported");
}

template <typename TensorD, typename TensorB, typename TensorC>
DEVICE_HOST inline constexpr void check_bmma_mixed_fp8_compatible(const TensorD &a,
                                                                  const TensorB &b,
                                                                  const TensorC &c) {
    check_bmma_shape_compatible(a, b, c);
    static_assert(TensorD::Type == DType::F16,
                  "bmma mixed fp8: A tensor must be F16");
    static_assert(TensorB::Type == DType::F8,
                  "bmma mixed fp8: B tensor must be F8");
    static_assert(TensorD::extent(-1) % MMAMatrixA<DType::F8>::COLS == 0,
                  "bmma mixed fp8: K dimension must be divisible by 32");
}
}

template <typename TensorD, typename TensorB, typename TensorC>
    requires AreTensorTypes<TensorD, TensorB, TensorC> &&
             (std::decay_t<TensorD>::Type == std::decay_t<TensorB>::Type)
DEVICE_HOST inline TensorC bmma(const TensorD &a, const TensorB &b, const TensorC &c) {
    detail::check_bmma_same_type_compatible(a, b, c);

    using ALinear = decltype(Layout<TensorD::NUM_WARPS, TensorD::TILE_ROWS, TensorD::TILE_COLS>{}
                                 .template flatten<1>());
    using BLinear = decltype(Layout<TensorB::NUM_WARPS, TensorB::TILE_ROWS, TensorB::TILE_COLS>{}
                                 .template flatten<1>());
    using CLinear = decltype(Layout<TensorC::NUM_WARPS, TensorC::TILE_ROWS, TensorC::TILE_COLS>{}
                                 .template flatten<1>());

    using ALinearInv = decltype(ALinear::invert());
    using BLinearInv = decltype(BLinear::invert());
    using CLinearInv = decltype(CLinear::invert());

    constexpr int kOuterRowsC = TensorC::TILE_ROWS;
    constexpr int kOuterColsC = TensorC::TILE_COLS;
    constexpr int kKTiles = TensorD::TILE_COLS;
    constexpr int kMTiles = TensorD::per_warp_extent(-2) / TensorD::MMAType::ROWS;
    static_assert(kMTiles > 0, "bmma: invalid M tile count");
    static_assert(kOuterRowsC % kMTiles == 0,
                  "bmma: C tile rows must be divisible by per-batch M tiles");

    TensorC out = c;

    ML_UNROLL
    for (int wid = 0; wid < TensorC::WARP_ARRAY_SIZE; ++wid) {
#if !defined(__CUDA_ARCH__)
        const int warp = wid;
#else
        const int warp = get_warp_id();
#endif
        ML_UNROLL
        for (int outer_row = 0; outer_row < kOuterRowsC; ++outer_row) {
            ML_UNROLL
            for (int outer_col = 0; outer_col < kOuterColsC; ++outer_col) {
                const int c_matrix_idx = CLinearInv::root_coords({warp, outer_row, outer_col})[1];
                auto acc = out.mma[wid][c_matrix_idx];

                ML_UNROLL
                for (int k_tile = 0; k_tile < kKTiles; ++k_tile) {
                    const int a_matrix_idx = ALinearInv::root_coords({warp, outer_row, k_tile})[1];
                    const int batch_idx = outer_row / kMTiles;
                    const int b_outer_row = batch_idx * kKTiles + k_tile;
                    const int b_matrix_idx = BLinearInv::root_coords({warp, b_outer_row, outer_col})[1];
                    acc = mma(a.mma[wid][a_matrix_idx], b.mma[wid][b_matrix_idx], acc);
                }
                out.mma[wid][c_matrix_idx] = acc;
            }
        }
    }

    return out;
}

template <typename TensorD, typename TensorB, typename TensorC>
    requires AreTensorTypes<TensorD, TensorB, TensorC> &&
             (std::decay_t<TensorD>::Type == DType::F16) &&
             (std::decay_t<TensorB>::Type == DType::F8) &&
             (std::decay_t<TensorC>::Type == DType::F16)
DEVICE_HOST inline TensorC bmma(const TensorD &a, const TensorB &b, const TensorC &c) {
    detail::check_bmma_mixed_fp8_compatible(a, b, c);
    return bmma(h2q(a), b, c);
}


// ML ChEst extension: fp32-accumulating tensor of one warp.  M x N fp32 accumulators as MMAAccF32 tiles, tile (row r, column c) =
// acc[r][c]: m16n16 tiles (MMAAccF32<2>, two m16n8 HMMA column blocks) for N % 16 == 0, one m16n8 tile (MMAAccF32<1>) for N == 8.
// bmma(HTensorA<M, K>, HTensorB<K, N>, TensorAccF32<M, N>) issues the m16n8k16 HMMA.F32 steps in the order of the fp16 bmma (row
// tile, column tile, k tile; column block 0 then 1); the ordered bmma<BmmaLoads> takes it as C as well, and bmma<BmmaLoads>(a,
// n8_pairs(b), TensorAccF32<M, 8>) runs the m16n8 product over B fragments packed in pairs.  Element pairs: MMAAccF32::pair (the
// positions of the fp16 accumulator's registers).
template <int M, int N>
struct TensorAccF32 {
    static_assert(M > 0 && N > 0 && M % 16 == 0 && (N % 16 == 0 || N == 8), "TensorAccF32: m16n16 tiles, or one m16n8 column block");
    static constexpr int TILE_ROWS = M / 16;
    static constexpr int TILE_COLS = N == 8 ? 1 : N / 16;
    static constexpr int rank() noexcept { return 2; }
    static constexpr int extent(int i) noexcept { return (i == 0 || i == -2) ? M : N; }
    using AccType = MMAAccF32<N == 8 ? 1 : 2>;

    AccType acc[TILE_ROWS][TILE_COLS];

    DEVICE_HOST TensorAccF32& fill(float value) noexcept {
        ML_UNROLL
        for (int r = 0; r < TILE_ROWS; ++r) {
            ML_UNROLL
            for (int c = 0; c < TILE_COLS; ++c) acc[r][c].fill(value);
        }
        return *this;
    }
    DEVICE_HOST TensorAccF32& clear() noexcept { return fill(0.0f); }
    // per-column initial value (bias) of column tile c, every row tile: v[h] = the values of the lane's column pair of block h
    DEVICE_HOST TensorAccF32& fill_cols(int c, const float2 (&v)[AccType::NUM_PAIRS / 2]) noexcept {
        ML_UNROLL
        for (int r = 0; r < TILE_ROWS; ++r) acc[r][c].fill_cols(v);
        return *this;
    }
};
template <typename T> struct IsTensorAccF32T : std::false_type {};
template <int M, int N> struct IsTensorAccF32T<TensorAccF32<M, N>> : std::true_type {};
template <typename T> concept IsTensorAccF32 = IsTensorAccF32T<std::decay_t<T>>::value;

// ML ChEst extension: m16n8k16 B fragments packed in pairs into 16 x 16 B tiles (fragment 2 k + f = column block f of tile k): the
// [2K][8] B operand of an m16n8 product over a [K][16] B operand (tensor, 2D view or TileFn).  bmma<BmmaLoads>(a, n8_pairs(b),
// TensorAccF32<M, 8>) reads each 16 x 16 tile once for its two fragments (k steps 2 k, 2 k + 1).
template <class BOp>
struct N8Pairs {
    static_assert(BOp::rank() == 2 && BOp::extent(1) == 16, "n8_pairs: a [K][16] B operand");
    BOp b;
    DEVICE_HOST static constexpr int rank() noexcept { return 2; }
    DEVICE_HOST static constexpr int extent(int i) noexcept { return (i == 0 || i == -2) ? 2 * BOp::extent(0) : 8; }
};
template <class BOp>
DEVICE_HOST inline N8Pairs<BOp> n8_pairs(const BOp& b) { return N8Pairs<BOp>{b}; }

#if defined(__CUDACC__)
template <typename TensorD, typename TensorB, int M, int N>
    requires AreTensorTypes<TensorD, TensorB> &&
             (std::decay_t<TensorD>::Type == DType::F16) && (std::decay_t<TensorB>::Type == DType::F16) &&
             (std::decay_t<TensorD>::Layout == MatrixLayout::A) && (std::decay_t<TensorB>::Layout == MatrixLayout::B)
DEVICE inline TensorAccF32<M, N> bmma(const TensorD &a, const TensorB &b, const TensorAccF32<M, N> &c) {
    static_assert(TensorD::rank() == 2 && TensorB::rank() == 2 && TensorD::NUM_WARPS == 1 && TensorB::NUM_WARPS == 1,
                  "bmma(TensorAccF32): rank-2 tensors of one warp");
    static_assert(TensorD::extent(0) == M && TensorB::extent(1) == N && TensorD::extent(1) == TensorB::extent(0),
                  "bmma(TensorAccF32): shapes must match (M x K) (K x N) -> (M x N)");
    static_assert(N % 16 == 0, "bmma(TensorAccF32): m16n16 tiles (N 8: bmma<BmmaLoads>(a, n8_pairs(b), c))");
    constexpr int kKTiles = TensorD::extent(1) / 16;
    TensorAccF32<M, N> out = c;
    ML_UNROLL
    for (int r = 0; r < M / 16; ++r) {
        ML_UNROLL
        for (int n = 0; n < N / 16; ++n) {
            ML_UNROLL
            for (int k = 0; k < kKTiles; ++k) {
                const int ia = TensorD::InvTileLayout::root_coords({16 * r, 16 * k})[1];
                const int ib = TensorB::InvTileLayout::root_coords({16 * k, 16 * n})[1];
                out.acc[r][n] = mma(a.mma[0][ia], b.mma[0][ib], out.acc[r][n]);
            }
        }
    }
    return out;
}
#endif

// BMM with view arguments. Check the view dimensions and infer the tensor shape. Supports broadcasted dimensions.
namespace detail {

template <typename T>
concept HasExtent = requires {
    { std::decay_t<T>::rank() } -> std::convertible_to<int>;
    { std::decay_t<T>::extent(0) } -> std::convertible_to<int>;
};

template <typename TA, typename TB, typename TC>
struct BMMAShape {
    using AOp = std::decay_t<TA>;
    using BOp = std::decay_t<TB>;
    using COp = std::decay_t<TC>;

    static_assert(HasExtent<TA> && HasExtent<TB> && HasExtent<TC>,
                  "bmma(view): operands must expose static rank/extent metadata");
    static constexpr bool is_tensor_a = IsTensor<AOp>;
    static constexpr bool is_tensor_b = IsTensor<BOp>;
    static constexpr bool is_tensor_c = IsTensor<COp>;
    static_assert(is_tensor_a || is_tensor_b || is_tensor_c,
                  "bmma(view): at least one operand must be a tensor to infer warp splits");

    // Maximum rank must be >= 2
    static constexpr int rank_a = AOp::rank();
    static constexpr int rank_b = BOp::rank();
    static constexpr int rank_c = COp::rank();
    static constexpr int rank_v = (rank_a > rank_b ? (rank_a > rank_c ? rank_a : rank_c)
                                                    : (rank_b > rank_c ? rank_b : rank_c));

    static_assert(rank_v >= 2, "bmma(view): rank must be >= 2");
    static constexpr int rank() { return rank_v; }

    template <typename T, int NegDim>
    DEVICE_HOST static consteval bool has_dim() {
        return NegDim >= -std::decay_t<T>::rank() && NegDim <= -1;
    }

    template <typename T, int NegDim>
    DEVICE_HOST static consteval int extent_or_zero() {
        if constexpr (has_dim<T, NegDim>()) {
            return std::decay_t<T>::extent(NegDim);
        } else {
            return 0;
        }
    }

    template <typename T, int NegDim>
    DEVICE_HOST static consteval int split_or_one() {
        if constexpr (IsTensor<std::decay_t<T>> && has_dim<T, NegDim>()) {
            return std::decay_t<T>::splits(NegDim);
        } else {
            return 1;
        }
    }

    template <int NegDim>
    DEVICE_HOST static consteval int max_extent_all() {
        int max_extent = 0;
        if constexpr (has_dim<AOp, NegDim>()) {
            max_extent = std::max(max_extent, AOp::extent(NegDim));
        }
        if constexpr (has_dim<BOp, NegDim>()) {
            max_extent = std::max(max_extent, BOp::extent(NegDim));
        }
        if constexpr (has_dim<COp, NegDim>()) {
            max_extent = std::max(max_extent, COp::extent(NegDim));
        }
        return max_extent;
    }

    template <int NegDim>
    DEVICE_HOST static consteval int max_split_from_tensors() {
        int split = 1;
        if constexpr (is_tensor_a && has_dim<AOp, NegDim>()) {
            split = AOp::splits(NegDim);
        }
        if constexpr (is_tensor_b && has_dim<BOp, NegDim>()) {
            split = BOp::splits(NegDim);
        }
        if constexpr (is_tensor_c && has_dim<COp, NegDim>()) {
            split = COp::splits(NegDim);
        }
        return split;
    }

    template <int NegDim>
    DEVICE_HOST static consteval int a_extent_neg() {
        if constexpr (is_tensor_a) {
            return extent_or_zero<AOp, NegDim>();
        } else if constexpr (NegDim == -1) {
            return std::max(extent_or_zero<AOp, -1>(), extent_or_zero<BOp, -2>());
        } else if constexpr (NegDim == -2) {
            static_assert(is_tensor_c, "bmma(view): A view inference for dim -2 requires tensor C");
            return std::max(COp::extent(-2), extent_or_zero<AOp, -2>());
        } else {
            return max_extent_all<NegDim>();
        }
    }

    template <int NegDim>
    DEVICE_HOST static consteval int b_extent_neg() {
        if constexpr (is_tensor_b) {
            return extent_or_zero<BOp, NegDim>();
        } else if constexpr (NegDim == -1) {
            static_assert(is_tensor_c, "bmma(view): B view inference for dim -1 requires tensor C");
            return std::max(COp::extent(-1), extent_or_zero<BOp, -1>());
        } else if constexpr (NegDim == -2) {
            if constexpr (extent_or_zero<BOp, -2>() != 0) {
                return extent_or_zero<BOp, -2>();
            } else {
                static_assert(is_tensor_a, "bmma(view): B view inference for dim -2 requires tensor A");
                return AOp::extent(-1);
            }
        } else {
            return max_extent_all<NegDim>();
        }
    }

    template <int NegDim>
    DEVICE_HOST static consteval int c_extent_neg() {
        if constexpr (is_tensor_c) {
            return extent_or_zero<COp, NegDim>();
        } else if constexpr (NegDim == -1) {
            static_assert(is_tensor_b, "bmma(view): C view inference for dim -1 requires tensor B");
            return std::max(BOp::extent(-1), extent_or_zero<COp, -1>());
        } else if constexpr (NegDim == -2) {
            static_assert(is_tensor_a, "bmma(view): C view inference for dim -2 requires tensor A");
            return std::max(extent_or_zero<COp, -2>(), AOp::extent(-2));
        } else {
            return max_extent_all<NegDim>();
        }
    }

    template <int NegDim>
    DEVICE_HOST static consteval int a_split_neg() {
        if constexpr (is_tensor_a) {
            return split_or_one<AOp, NegDim>();
        } else if constexpr (NegDim == -1) {
            return 1;
        } else if constexpr (NegDim == -2) {
            return 1;
        } else {
            return max_split_from_tensors<NegDim>();
        }
    }

    template <int NegDim>
    DEVICE_HOST static consteval int b_split_neg() {
        if constexpr (is_tensor_b) {
            return split_or_one<BOp, NegDim>();
        } else if constexpr (NegDim == -1) {
            return 1;
        } else if constexpr (NegDim == -2) {
            return 1;
        } else {
            return max_split_from_tensors<NegDim>();
        }
    }

    template <int NegDim>
    DEVICE_HOST static consteval int c_split_neg() {
        if constexpr (is_tensor_c) {
            return split_or_one<COp, NegDim>();
        } else if constexpr (NegDim == -1) {
            static_assert(is_tensor_b, "bmma(view): C view split inference for dim -1 requires tensor B");
            return BOp::splits(-1);
        } else if constexpr (NegDim == -2) {
            static_assert(is_tensor_a, "bmma(view): C view split inference for dim -2 requires tensor A");
            return AOp::splits(-2);
        } else {
            return max_split_from_tensors<NegDim>();
        }
    }

    static_assert(b_extent_neg<-1>() != 1, "bmma(view): dimension -1 of B must not be 1");
    static_assert(b_extent_neg<-1>() == c_extent_neg<-1>(),
                  "bmma(view): dimension -1 of B must align with dimension -1 of C");
    static_assert(a_split_neg<-2>() == 1 && a_split_neg<-1>() == 1,
                  "bmma(view): A dimensions -2 and -1 must not be split");
    static_assert(b_split_neg<-2>() == 1 && b_split_neg<-1>() == 1,
                  "bmma(view): B dimensions -2 and -1 must not be split");
};

template <typename Shape, typename Seq>
struct BMMADimSequences;

template <typename Shape, int... I>
struct BMMADimSequences<Shape, std::integer_sequence<int, I...>> {
    using AExtents = std::integer_sequence<int, Shape::template a_extent_neg<(I - Shape::rank())>()...>;
    using BExtents = std::integer_sequence<int, Shape::template b_extent_neg<(I - Shape::rank())>()...>;
    using CExtents = std::integer_sequence<int, Shape::template c_extent_neg<(I - Shape::rank())>()...>;
    using ASplits = std::integer_sequence<int, Shape::template a_split_neg<(I - Shape::rank())>()...>;
    using BSplits = std::integer_sequence<int, Shape::template b_split_neg<(I - Shape::rank())>()...>;
    using CSplits = std::integer_sequence<int, Shape::template c_split_neg<(I - Shape::rank())>()...>;
};

// If tensor type preserve type otherwise create a new tensor type from the sequences.
template <DType T, MatrixLayout L, typename ExtSeq, typename SplitSeq>
struct BMMATensorFromSeq;

template <DType T, MatrixLayout L, int E0, int... ERest, int S0, int... SRest>
struct BMMATensorFromSeq<T, L, std::integer_sequence<int, E0, ERest...>, std::integer_sequence<int, S0, SRest...>> {
    static constexpr int NumWarps = (S0 * ... * SRest);
    using type = typename Kernel<NumWarps>::template WarpSplit<S0, SRest...>::template Tensor<T, L, E0, ERest...>;
};

template <bool HasTensor, typename Existing, MatrixLayout L, typename ExtSeq, typename SplitSeq>
struct BMMASelectTensorType;

template <typename Existing, MatrixLayout L, typename ExtSeq, typename SplitSeq>
struct BMMASelectTensorType<true, Existing, L, ExtSeq, SplitSeq> {
    using type = std::decay_t<Existing>;
};

template <typename Existing, MatrixLayout L, typename ExtSeq, typename SplitSeq>
struct BMMASelectTensorType<false, Existing, L, ExtSeq, SplitSeq> {
    using ExistingT = std::remove_cvref_t<Existing>;
    static constexpr DType ExistingType = []() constexpr {
        if constexpr (requires { ExistingT::Type; }) {
            return ExistingT::Type;
        } else {
            return ExistingT::tensor_view_t::Type;
        }
    }();
    using type = typename BMMATensorFromSeq<ExistingType, L, ExtSeq, SplitSeq>::type;
};

template <typename Shape, typename Seq>
struct BMMATensorTypes {
    using Seqs = BMMADimSequences<Shape, Seq>;
    using A = typename BMMASelectTensorType<
        Shape::is_tensor_a, typename Shape::AOp, MatrixLayout::A,
        typename Seqs::AExtents, typename Seqs::ASplits>::type;
    using B = typename BMMASelectTensorType<
        Shape::is_tensor_b, typename Shape::BOp, MatrixLayout::B,
        typename Seqs::BExtents, typename Seqs::BSplits>::type;
    using C = typename BMMASelectTensorType<
        Shape::is_tensor_c, typename Shape::COp, MatrixLayout::A,
        typename Seqs::CExtents, typename Seqs::CSplits>::type;
};

// Load the created tensor from the source.
template <typename TargetTensor, typename Src>
DEVICE_HOST inline TargetTensor bmma_materialize_tensor(const Src &src) {
    if constexpr (IsTensor<Src>) {
        static_assert(std::is_same_v<std::decay_t<Src>, TargetTensor>,
                      "bmma(view): tensor operand must match inferred tensor type");
        return src;
    } else {
        TargetTensor out{};
        out.load_from(src);
        return out;
    }
}
}

template <typename AOp, typename BOp, typename COp>
    requires detail::HasExtent<AOp> &&
             detail::HasExtent<BOp> &&
             detail::HasExtent<COp> &&
             (!AreTensorTypes<AOp, BOp, COp>) &&
             IsTensor<COp>
DEVICE_HOST inline auto bmma(const AOp &a, const BOp &b, const COp &c) {
    using Shape = detail::BMMAShape<std::decay_t<AOp>, std::decay_t<BOp>, std::decay_t<COp>>;
    using TensorTypes = detail::BMMATensorTypes<Shape, std::make_integer_sequence<int, Shape::rank()>>;
    return bmma(detail::bmma_materialize_tensor<typename TensorTypes::A>(a),
                detail::bmma_materialize_tensor<typename TensorTypes::B>(b),
                c);
}

// ML ChEst extension: operand tiles computed on demand, an R x C bmma operand / Tensor::load_from source of R / ROWS x C / COLS MMA
// tiles: tile(r, c) = f(r, c) (e.g. A tiles of a row view: tiles<16, 64>([&](int, int kc) { return rows.load_from(16 * mt, 32 * kc,
// lane); }))
template <int R, int C, class F>
struct TileFn {
    F f;
    DEVICE_HOST static constexpr int rank() noexcept { return 2; }
    DEVICE_HOST static constexpr int extent(int i) noexcept { return (i == 0 || i == -2) ? R : C; }
    DEVICE_HOST ML_FORCEINLINE auto tile(int r, int c) const { return f(r, c); }
};
template <int R, int C, class F>
DEVICE_HOST ML_FORCEINLINE TileFn<R, C, F> tiles(F f) { return TileFn<R, C, F>{f}; }

// ML ChEst extension: bmma with a fixed fragment-load order, for rank-2 operands of one warp (tensors, 2D views - tiles loaded on
// demand through the view's load_from - or TileFn).  The materialising bmma(view) loads every operand tile ahead of the whole MMA
// sequence; these issue the loads where a hand-written fragment loop has them, per output tile (m, n):
//   BmmaLoads::KFirst  all K tiles of the output tile first (last k first: the nested mma(.., mma(..)) form), then the K MMAs
//   BmmaLoads::PerK    each k step's A / B tiles right before its MMA (the accumulate loop)
//   BmmaLoads::KOuter  per row tile m: k outer, n inner (one A tile per k step shared by the N output tiles, e.g. GEGLU value / gate
//                      columns from the same A load); the B tiles of step k right before its MMAs
// The C tile is read when its output tile starts; C may be a tensor, a TensorAccF32 (fp16 A / B tiles, m16n8k16 HMMA.F32 steps) or a
// view of [M][N] or [1][N] (a row broadcast, e.g. a bias view).  Returns C's tensor type, or the fp16 [M][N] tensor when C is a view.
// a whole tensor from a load source (Tensor::load_from: a view, a row-view TileFn, ...) as an expression
template <class TT, class Src>
DEVICE_HOST inline TT load_tensor(const Src& src) {
    TT t;
    t.load_from(src);
    return t;
}

enum class BmmaLoads { KFirst, PerK, KOuter };
namespace detail {
template <class X>
DEVICE_HOST inline auto bmma_tile(const X& x, int r, int c) {
    if constexpr (IsTensorAccF32<X>) {   // (C: the fp32 accumulator tile)
        return x.acc[r][c];
    } else if constexpr (IsTensor<X>) {
        static_assert(X::rank() == 2 && X::NUM_WARPS == 1, "bmma<BmmaLoads>: rank-2 tensors of one warp");
        using MT = typename X::MMAType;
        return x.mma[0][X::InvTileLayout::root_coords({r * MT::ROWS, c * MT::COLS})[1]];
    } else if constexpr (requires { x.tile(r, c); }) {
        return x.tile(r, c);
    } else if constexpr (requires { X::root_coords({0, 0}); }) {   // (a transformed native view: view coordinates -> its root's)
        using MT = typename X::MMAType;
        return x.load_from(X::root_coords({r * MT::ROWS, c * MT::COLS}));
    } else {   // (a root view; [1][N]: the row broadcast)
        using MT = typename X::MMAType;
        return x.load_from({X::extent(0) < MT::ROWS ? 0 : r * MT::ROWS, c * MT::COLS});
    }
}
template <class TA, class TC>
struct BmmaOut { using type = HTensorA<TA::extent(0), TC::extent(1)>; };
template <class TA, class TC> requires(IsTensor<TC> || IsTensorAccF32<TC>)
struct BmmaOut<TA, TC> { using type = TC; };
// output tile (m, n) of the ordered bmma (the MMA tile rows / columns of the operands: a fp16 tensor's tile, a TensorAccF32's acc)
template <class Out, class Acc>
DEVICE_HOST inline void bmma_put(Out& out, int m, int n, int rows, int cols, const Acc& acc) {
    if constexpr (IsTensorAccF32<Out>) out.acc[m][n] = acc;
    else out.mma[0][Out::InvTileLayout::root_coords({m * rows, n * cols})[1]] = acc;
}
} // namespace detail

template <BmmaLoads Order, typename AOp, typename BOp, typename COp>
DEVICE_HOST inline auto bmma(const AOp &a, const BOp &b, const COp &c) -> typename detail::BmmaOut<AOp, COp>::type {
    using AT = decltype(detail::bmma_tile(a, 0, 0));
    using BT = decltype(detail::bmma_tile(b, 0, 0));
    using Out = typename detail::BmmaOut<AOp, COp>::type;
    static_assert(AOp::rank() == 2 && BOp::rank() == 2 && COp::rank() == 2 && AOp::extent(1) == BOp::extent(0) &&
                  (AOp::extent(0) == COp::extent(0) || COp::extent(0) == 1) && BOp::extent(1) == COp::extent(1),
                  "bmma<BmmaLoads>: [M][K] . [K][N] + [M | 1][N] -> [M][N]");
    constexpr int kM = AOp::extent(0) / AT::ROWS, kN = BOp::extent(1) / BT::COLS, kK = AOp::extent(1) / AT::COLS;
    Out out;
    if constexpr (Order == BmmaLoads::KOuter) {
        ML_UNROLL
        for (int m = 0; m < kM; ++m) {
            decltype(detail::bmma_tile(c, 0, 0)) acc[kN];
            ML_UNROLL
            for (int n = 0; n < kN; ++n) acc[n] = detail::bmma_tile(c, m, n);
            ML_UNROLL
            for (int k = 0; k < kK; ++k) {
                const AT at = detail::bmma_tile(a, m, k);
                ML_UNROLL
                for (int n = 0; n < kN; ++n) acc[n] = mma(at, detail::bmma_tile(b, k, n), acc[n]);
            }
            ML_UNROLL
            for (int n = 0; n < kN; ++n) detail::bmma_put(out, m, n, AT::ROWS, BT::COLS, acc[n]);
        }
        return out;
    }
    ML_UNROLL
    for (int m = 0; m < kM; ++m) {
        ML_UNROLL
        for (int n = 0; n < kN; ++n) {
            AT at[kK];
            BT bt[kK];
            if constexpr (Order == BmmaLoads::KFirst) {
                ML_UNROLL
                for (int k = kK - 1; k >= 0; --k) {
                    at[k] = detail::bmma_tile(a, m, k);
                    bt[k] = detail::bmma_tile(b, k, n);
                }
            }
            auto acc = detail::bmma_tile(c, m, n);
            ML_UNROLL
            for (int k = 0; k < kK; ++k) {
                if constexpr (Order == BmmaLoads::PerK) {
                    at[k] = detail::bmma_tile(a, m, k);
                    bt[k] = detail::bmma_tile(b, k, n);
                }
                acc = mma(at[k], bt[k], acc);
            }
            detail::bmma_put(out, m, n, AT::ROWS, BT::COLS, acc);
        }
    }
    return out;
}

#if defined(__CUDACC__)
// the m16n8 product over B fragments packed in pairs (n8_pairs): per row tile m and tile pair k, B tile k (both fragments), then
// for f = 0, 1 A tile 2 k + f and its HMMA on column block f; KFirst loads every A / B tile of the row tile first (last first),
// PerK / KOuter each pair's tiles right before its MMAs
template <BmmaLoads Order, typename AOp, typename BOp, int M>
DEVICE inline TensorAccF32<M, 8> bmma(const AOp &a, const N8Pairs<BOp> &b, const TensorAccF32<M, 8> &c) {
    using AT = decltype(detail::bmma_tile(a, 0, 0));
    using BT = decltype(detail::bmma_tile(b.b, 0, 0));
    static_assert(std::is_same_v<AT, MMAMatrixA<DType::F16>> && std::is_same_v<BT, MMAMatrixB<DType::F16>>,
                  "bmma(n8_pairs): fp16 A / B tiles");
    static_assert(AOp::rank() == 2 && AOp::extent(0) == M && AOp::extent(1) == N8Pairs<BOp>::extent(0),
                  "bmma(n8_pairs): [M][2K] . [2K][8] + [M][8]");
    constexpr int kM = M / 16, kP = BOp::extent(0) / 16;
    TensorAccF32<M, 8> out = c;
    ML_UNROLL
    for (int m = 0; m < kM; ++m) {
        AT at[2 * kP];
        BT bt[kP];
        if constexpr (Order == BmmaLoads::KFirst) {
            ML_UNROLL
            for (int k = kP - 1; k >= 0; --k) {
                bt[k] = detail::bmma_tile(b.b, k, 0);
                at[2 * k + 1] = detail::bmma_tile(a, m, 2 * k + 1);
                at[2 * k] = detail::bmma_tile(a, m, 2 * k);
            }
        }
        MMAAccF32<1> acc = out.acc[m][0];
        ML_UNROLL
        for (int k = 0; k < kP; ++k) {
            if constexpr (Order != BmmaLoads::KFirst) bt[k] = detail::bmma_tile(b.b, k, 0);
            ML_UNROLL
            for (int f = 0; f < 2; ++f) {
                if constexpr (Order != BmmaLoads::KFirst) at[2 * k + f] = detail::bmma_tile(a, m, 2 * k + f);
                acc = f ? mma_half<1>(at[2 * k + f], bt[k], acc) : mma_half<0>(at[2 * k + f], bt[k], acc);
            }
        }
        out.acc[m][0] = acc;
    }
    return out;
}
#endif

// =============================================================================
// Tensor FP16 Operators + Math Functions
// =============================================================================
namespace detail {

template <IsF16Tensor T, typename Op>
DEVICE_HOST inline T tensor_map_unary(const T &a, Op op) noexcept {
    return a.map_tensor([&](uint av, [[maybe_unused]] const auto &root_coords) {
        half2 ha = bitcast<half2>(av);
        half2 hc = op(ha);
        return bitcast<uint>(hc);
    });
}
template <IsF16Tensor T, typename Op>
DEVICE_HOST inline T tensor_map_binary(const T &a, const T &b, Op op) noexcept {
    return a.map_tensor([&](uint av, uint bv, [[maybe_unused]] const auto &root_coords) {
        half2 ha = bitcast<half2>(av);
        half2 hb = bitcast<half2>(bv);
        half2 hc = op(ha, hb);
        return bitcast<uint>(hc);
    }, typename T::TensorLayout{}, b);
}

} // namespace detail

#define ML_TENSOR_F16_BINARY_OP(OP, EXPR)                                                        \
    template <IsF16Tensor T> DEVICE_HOST inline T operator OP(const T &a, const T &b) noexcept {   \
        return detail::tensor_map_binary(a, b, [](half2 x, half2 y) { return (EXPR); });           \
    }

#define ML_TENSOR_F16_BINARY_OP_SCALAR(OP)                                                       \
    template <IsF16Tensor T> DEVICE_HOST inline T operator OP(const T &a, float b) noexcept {      \
        return a OP T{b};                                                                          \
    }                                                                                              \
    template <IsF16Tensor T> DEVICE_HOST inline T operator OP(float a, const T &b) noexcept {      \
        return T{a} OP b;                                                                          \
    }

#define ML_TENSOR_F16_UNARY_OP(OP, EXPR)                                                         \
    template <IsF16Tensor T> DEVICE_HOST inline T operator OP(const T &a) noexcept {               \
        return detail::tensor_map_unary(a, [](half2 x) { return (EXPR); });                        \
    }

#define ML_TENSOR_F16_MATH_FN(NAME, EXPR)                                                        \
    template <IsF16Tensor T> DEVICE_HOST inline T NAME(const T &a) noexcept {                      \
        return detail::tensor_map_unary(a, [](half2 x) { return (EXPR); });                        \
    }

#define ML_TENSOR_F16_BINARY_FN(NAME, EXPR)                                                      \
    template <IsF16Tensor T> DEVICE_HOST inline T NAME(const T &a, const T &b) noexcept {          \
        return detail::tensor_map_binary(a, b, [](half2 x, half2 y) { return (EXPR); });           \
    }

ML_TENSOR_F16_BINARY_OP(+, hadd2(x, y))
ML_TENSOR_F16_BINARY_OP(-, hsub2(x, y))
ML_TENSOR_F16_BINARY_OP(*, hmul2(x, y))
ML_TENSOR_F16_BINARY_OP(/, h2div(x, y))
ML_TENSOR_F16_BINARY_OP_SCALAR(+)
ML_TENSOR_F16_BINARY_OP_SCALAR(-)
ML_TENSOR_F16_BINARY_OP_SCALAR(*)
ML_TENSOR_F16_BINARY_OP_SCALAR(/)

ML_TENSOR_F16_UNARY_OP(-, hneg2(x))

ML_TENSOR_F16_MATH_FN(abs, habs2(x))
ML_TENSOR_F16_MATH_FN(exp, ml_h2exp(x))
ML_TENSOR_F16_MATH_FN(log, ml_h2log(x))
ML_TENSOR_F16_MATH_FN(rcp, ml_h2rcp(x))
ML_TENSOR_F16_MATH_FN(rsqrt, ml_h2rsqrt(x))
ML_TENSOR_F16_MATH_FN(sqrt, ml_h2sqrt(x))
ML_TENSOR_F16_MATH_FN(sin, ml_h2sin(x))
ML_TENSOR_F16_MATH_FN(cos, ml_h2cos(x))
ML_TENSOR_F16_MATH_FN(tanh, ml_h2tanh(x))

ML_TENSOR_F16_BINARY_FN(min, hmin2(x, y))
ML_TENSOR_F16_BINARY_FN(max, hmax2(x, y))

template <IsF16Tensor T> DEVICE_HOST inline T min(const T &a, float b) noexcept { return min(a, T{b}); }
template <IsF16Tensor T> DEVICE_HOST inline T min(float a, const T &b) noexcept { return min(T{a}, b); }
template <IsF16Tensor T> DEVICE_HOST inline T max(const T &a, float b) noexcept { return max(a, T{b}); }
template <IsF16Tensor T> DEVICE_HOST inline T max(float a, const T &b) noexcept { return max(T{a}, b); }

#undef ML_TENSOR_F16_BINARY_OP
#undef ML_TENSOR_F16_BINARY_OP_SCALAR
#undef ML_TENSOR_F16_UNARY_OP
#undef ML_TENSOR_F16_MATH_FN
#undef ML_TENSOR_F16_BINARY_FN

// ML ChEst extension: element-wise map / zip of fp16 A-layout tensors of one warp at register granularity, with each register's
// position: FragPos {MMA tile row tr, tile column tc (the tensor's tile coordinates), register reg of the fragment}; the register
// holds the packed pair of row lane / 4 + 8 row_half(), columns 2 (lane % 4) + 8 col_half() + {0, 1} of the tile.  The positions are
// compile-time after unrolling, so per-tile / per-half operands (scales, biases, masks, guard constants) fold to register selects.
// out = map_frags(f, x, ys...): out(pos) = f(x(pos), ys(pos)..., pos) (32-bit words: bitcast to half2 for the fp16 math).  (Device
// code: the host simulation's fragments hold every lane, f sees the same position for each.)
struct FragPos {
    int tr, tc, reg;
    DEVICE_HOST constexpr int row_half() const noexcept { return reg & 1; }
    DEVICE_HOST constexpr int col_half() const noexcept { return reg >> 1; }
};
template <class F, IsF16Tensor T, class... Ts>
    requires(std::is_same_v<T, Ts> && ...)
DEVICE_HOST inline T map_frags(F&& f, const T& x, const Ts&... ys) {
    static_assert(T::rank() == 2 && T::NUM_WARPS == 1 && T::Layout == MatrixLayout::A, "map_frags: rank-2 A-layout tensors of one warp");
    using MT = typename T::MMAType;
    T out;
    ML_UNROLL
    for (int tr = 0; tr < T::extent(0) / MT::ROWS; ++tr) {
        ML_UNROLL
        for (int tc = 0; tc < T::extent(1) / MT::COLS; ++tc) {
            const int idx = T::InvTileLayout::root_coords({tr * MT::ROWS, tc * MT::COLS})[1];
            ML_UNROLL
            for (int lane = 0; lane < MT::NUM_LANES; ++lane) {
                ML_UNROLL
                for (int i = 0; i < MT::NUM_REGS; ++i)
                    out.mma[0][idx].reg[lane][i] = f(x.mma[0][idx].reg[lane][i], ys.mma[0][idx].reg[lane][i]..., FragPos{tr, tc, i});
            }
        }
    }
    return out;
}

#if defined(__CUDACC__)
// ML ChEst extension: fp32 row sums of an fp16 A-layout [16][N] tensor of one warp: {row lane / 4, row lane / 4 + 8}.  Each lane adds
// its elements of the row left to right in column order (tile, column half, pair element; the first element starts the sum), then
// the quad butterfly (lane ^ 1, lane ^ 2): every lane of the quad holds the row sum.
template <IsF16Tensor T>
DEVICE inline float2 row_sums_f32(const T& x) {
    static_assert(T::rank() == 2 && T::NUM_WARPS == 1 && T::Layout == MatrixLayout::A && T::extent(0) == 16,
                  "row_sums_f32: a [16][N] A-layout tensor of one warp");
    using MT = typename T::MMAType;
    float s[2];
    ML_UNROLL
    for (int rh = 0; rh < 2; ++rh) {
        ML_UNROLL
        for (int tc = 0; tc < T::extent(1) / MT::COLS; ++tc) {
            const int idx = T::InvTileLayout::root_coords({0, tc * MT::COLS})[1];
            ML_UNROLL
            for (int ch = 0; ch < 2; ++ch) {
                const float2 v = __half22float2(bitcast<half2>(x.mma[0][idx].reg[0][2 * ch + rh]));
                s[rh] = (tc == 0 && ch == 0) ? v.x + v.y : s[rh] + v.x + v.y;
            }
        }
    }
    ML_UNROLL
    for (int rh = 0; rh < 2; ++rh) {
        s[rh] += __shfl_xor_sync(0xffffffffu, s[rh], 1);
        s[rh] += __shfl_xor_sync(0xffffffffu, s[rh], 2);
    }
    return make_float2(s[0], s[1]);
}
#endif

} // namespace mlbased_core

#endif // CUPHY_ML_CHEST_MODEL_CORE_TENSOR_HPP
