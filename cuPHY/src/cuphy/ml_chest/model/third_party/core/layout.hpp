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

#ifndef CUPHY_ML_CHEST_MODEL_CORE_LAYOUT_HPP
#define CUPHY_ML_CHEST_MODEL_CORE_LAYOUT_HPP

// Layout
// ------------
// A small, constexpr-friendly set of utilities to describe multi-dimensional layouts,
// support dimension permutation, flattening (merge adjacent dimensions), splitting
// (introduce a new dimension), compute root/parent coordinates and flat indices.
//
// The API is intentionally header-only and relies on template metaprogramming so that
// most computations are resolved at compile time.
//
// Layout graph overview
// ---------------------
// The layout is modeled as 4 level directed graph with a single root node at the top.
// Split nodes expand root dimensions into logical dimensions, permute nodes reorder
// them, and merge nodes collapse adjacent dimensions. merge nodes are leaves, 
// they produce the final flattened view used for indexing.
//
// Example (split, permute, then merge):
//
//   Root Node     P   Q
//                /|\  |
//               v v v v
//   Split Node  A B C Q
//                X   x 
//               v v v v
//   Perm Node   B A Q C 
//                \|/  |
//                 v   v
//   Merge Node   BAQ  C

// All split permute and merge operations are performance on the merge node. 
// - Splits are propogated up the graph to the split nodes. 
//    Splits at merge boundaries just undo the merge. 
// - Merge operations update the merge node. Merge operations on adjacent root dimensions
//    are propogated up the graph to the split nodes. 

#include "common.hpp"

#include <array>
#include <iostream>
#include <ostream>
#include <type_traits>
#include <utility>

namespace mlbased_core {

// =============================================================================
// Forward Declarations
// =============================================================================

namespace detail {

template <int Extent, int SrcIdx, bool Expanded = false, int ShrunkExtent = 1>
struct SplitInfo;

template <int Extent, int NumMerged>
struct MergeInfo;

template <int RootRank, typename... SplitInfos>
struct SplitNode;

template <typename ParentType, int... PermIdx>
struct PermNode;

template <typename ParentType, typename... MergeInfos>
struct MergeNode;

// =============================================================================
// Helper Utilities
// =============================================================================

/// Bounds-check helper for dimension indices, supporting negative indexing.
template <int Dim, int Rank>
constexpr int normalize_dim() {
    constexpr int normalized = Dim < 0 ? Rank + Dim : Dim;
    static_assert(normalized >= 0 && normalized < Rank, "Dimension index out of bounds");
    return normalized;
}

template <int Index, int First, int... Rest>
struct IntPackAt {
    static constexpr int value = IntPackAt<Index - 1, Rest...>::value;
};

template <int First, int... Rest>
struct IntPackAt<0, First, Rest...> {
    static constexpr int value = First;
};

template <typename NodeT, int Start, int Count>
struct ShrinkParentRange {
    using Next = decltype(NodeT::template shrink<Start>());
    using type = typename ShrinkParentRange<Next, Start + 1, Count - 1>::type;
};

template <typename NodeT, int Start>
struct ShrinkParentRange<NodeT, Start, 0> {
    using type = NodeT;
};

// =============================================================================
// SplitInfo: Compile-time description of a root dimension
// =============================================================================
// - extent:  logical size of the dimension
// - src_idx: which root group this logical dim contributes to

template <int Extent, int SrcIdx, bool Expanded, int ShrunkExtent>
struct SplitInfo {
    static constexpr int extent        = Extent;
    static constexpr int src_idx       = SrcIdx;
    static constexpr bool expanded     = Expanded;
    static constexpr int shrunk_extent = ShrunkExtent;
};

// =============================================================================
// MergeInfo: Compile-time description of a node dimension
// =============================================================================
// - extent:     logical size of the (possibly merged) dimension
// - num_merged: how many parent dimensions were merged to form this dim

template <int Extent, int NumMerged>
struct MergeInfo {
    static constexpr int extent     = Extent;
    static constexpr int num_merged = NumMerged;

    DEVICE_HOST static constexpr bool is_flattened() noexcept {
        return num_merged > 1;
    }
};

// =============================================================================
// SplitNode: Root of a layout tree
// =============================================================================
// `SplitNode<RootRank, SplitInfos...>` describes the base layout, including
// grouping into root indices (`src_idx`).

template <int RootRank, typename... SplitInfos>
struct SplitNode {
    using SelfType = SplitNode<RootRank, SplitInfos...>;

    SplitNode() = default;

    // -------------------------------------------------------------------------
    // Basic Queries
    // -------------------------------------------------------------------------

    DEVICE_HOST static constexpr int rank() noexcept {
        return sizeof...(SplitInfos);
    }

    DEVICE_HOST static constexpr int root_rank() noexcept {
        return RootRank;
    }

    DEVICE_HOST static constexpr int size() noexcept {
        return (1 * ... * SplitInfos::extent);
    }

    DEVICE_HOST static constexpr int extent(int i) noexcept {
        constexpr IVec<rank()> extents = {SplitInfos::extent...};
        return extents[i];
    }

    DEVICE_HOST static constexpr int root_idx(int i) noexcept {
        constexpr IVec<rank()> root_idxs = {SplitInfos::src_idx...};
        return root_idxs[i];
    }

    DEVICE_HOST static constexpr bool expanded(int i) noexcept {
        constexpr std::array<bool, rank()> expanded_flags = {SplitInfos::expanded...};
        return expanded_flags[i];
    }

    DEVICE_HOST static constexpr int shrunk_extent(int i) noexcept {
        constexpr IVec<rank()> shrunk_extents = {SplitInfos::shrunk_extent...};
        return shrunk_extents[i];
    }

    // shrunk_extent(i) is the stride factor a dimension keeps after shrink (a slice at index 0 of an extent-s dimension, or a
    // squeezed shrunk dimension folded into the previous dimension of its root group): root_coords multiplies the root group's
    // running coordinate by it after the dimension's own term.  shrunk(i) = an extent-1 dimension with such a factor.
    DEVICE_HOST static constexpr bool shrunk(int i) noexcept {
        return extent(i) == 1 && shrunk_extent(i) > 1;
    }

    // -------------------------------------------------------------------------
    // Stride Computation
    // -------------------------------------------------------------------------

    DEVICE_HOST static constexpr auto make_strides() noexcept {
        IVec<rank()> strides = {};
        int stride = 1;

        static_for<rank() - 1, -1, -1>([&]<int j>() {
            strides[j] = stride;
            if constexpr (!expanded(j)) {
                stride *= extent(j);
            }
        });
        return strides;
    }

    DEVICE_HOST static constexpr int stride(int i) noexcept {
        return make_strides()[i];
    }
    
    // -------------------------------------------------------------------------
    // Index & Coordinate Mapping
    // -------------------------------------------------------------------------

    DEVICE_HOST static constexpr int index(const IVec<rank()>& coords) noexcept {
        const auto strides = make_strides();
        int result = 0;

        static_for<rank()>([&]<int j>() {
            if constexpr (extent(j) > 1 && !expanded(j)) {
                result += strides[j] * coords[j];
            }
        });
        return result;
    }

    DEVICE_HOST static constexpr IVec<RootRank> root_coords(const IVec<rank()>& coords) noexcept {
        IVec<RootRank> coords_root = {};
        static_for<rank()>([&]<int j>() {
            if constexpr (extent(j) > 1 && !expanded(j)) {
                coords_root[root_idx(j)] = coords_root[root_idx(j)] * extent(j) + coords[j];
            }
            if constexpr (shrunk_extent(j) > 1 && !expanded(j)) {
                coords_root[root_idx(j)] *= shrunk_extent(j);
            }
        });
        return coords_root;
    }

    // -------------------------------------------------------------------------
    // Transformation Helpers (used by child nodes)
    // -------------------------------------------------------------------------

    template <int MergeDim>
    DEVICE_HOST static constexpr int flatten_extent(int j) noexcept {
        if (j < MergeDim)     return extent(j);
        if (j == MergeDim)    return extent(MergeDim) * extent(MergeDim + 1);
        return extent(j + 1);
    }

    template <int MergeDim>
    DEVICE_HOST static constexpr int flatten_root_idx(int j) noexcept {
        if (j <= MergeDim)    return root_idx(j);
        return root_idx(j + 1);
    }

    template <int MergeDim>
    DEVICE_HOST static constexpr bool flatten_expanded(int j) noexcept {
        if (j < MergeDim)  return expanded(j);
        if (j == MergeDim) return false;
        return expanded(j + 1);
    }

    template <int MergeDim>
    DEVICE_HOST static constexpr int flatten_shrunk_extent(int j) noexcept {
        if (j < MergeDim)  return shrunk_extent(j);
        if (j == MergeDim) return shrunk_extent(MergeDim + 1);   // (the inner dimension's factor applies after the merged term)
        return shrunk_extent(j + 1);
    }

    template <int SplitDim, int SplitSize>
    DEVICE_HOST static constexpr int split_extent(int j) noexcept {
        if (j < SplitDim)     return extent(j);
        if (j == SplitDim)    return SplitSize;
        if (j == SplitDim + 1) return extent(SplitDim) / SplitSize;
        return extent(j - 1);
    }

    template <int SplitDim>
    DEVICE_HOST static constexpr int split_root_idx(int j) noexcept {
        if (j <= SplitDim + 1) return root_idx(j <= SplitDim ? j : SplitDim);
        return root_idx(j - 1);
    }

    template <int SplitDim>
    DEVICE_HOST static constexpr bool split_expanded(int j) noexcept {
        if (j < SplitDim) return expanded(j);
        if (j == SplitDim || j == SplitDim + 1) return expanded(SplitDim);
        return expanded(j - 1);
    }

    template <int SplitDim>
    DEVICE_HOST static constexpr int split_shrunk_extent(int j) noexcept {
        if (j < SplitDim) return shrunk_extent(j);
        if (j == SplitDim) return 1;
        if (j == SplitDim + 1) return shrunk_extent(SplitDim);
        return shrunk_extent(j - 1);
    }

    // -------------------------------------------------------------------------
    // Transformations
    // -------------------------------------------------------------------------

    template <int MergeDim>
    DEVICE_HOST static constexpr auto flatten_parent() noexcept {
        static_assert(MergeDim >= 0 && MergeDim < rank() - 1,
                      "MergeDim out of bounds for flatten_parent");

        return []<int... Js>(std::integer_sequence<int, Js...>) {
            return SplitNode<RootRank,
                             SplitInfo<flatten_extent<MergeDim>(Js),
                                       flatten_root_idx<MergeDim>(Js),
                                       flatten_expanded<MergeDim>(Js),
                                       flatten_shrunk_extent<MergeDim>(Js)>...>{};
        }(std::make_integer_sequence<int, rank() - 1>{});
    }

    template <int Dim, int SplitSize>
    DEVICE_HOST static constexpr auto split() noexcept {
        constexpr int split_dim = normalize_dim<Dim, rank()>();
        static_assert(SplitSize > 0, "SplitSize must be > 0");
        static_assert(SplitSize <= 0 || extent(split_dim) % SplitSize == 0,
                      "SplitSize must divide extent(Dim) evenly");
        return []<int... Js>(std::integer_sequence<int, Js...>) {
            return SplitNode<RootRank,
                             SplitInfo<split_extent<split_dim, SplitSize>(Js),
                                       split_root_idx<split_dim>(Js),
                                       split_expanded<split_dim>(Js),
                                       split_shrunk_extent<split_dim>(Js)>...>{};
        }(std::make_integer_sequence<int, rank() + 1>{});
    }

    template <int Dim, int NewExtent>
    DEVICE_HOST static constexpr auto expand() noexcept {
        constexpr int dim = normalize_dim<Dim, rank()>();
        static_assert(extent(dim) == 1, "expand requires extent(Dim) == 1");
        static_assert(NewExtent > 0, "NewExtent must be > 0");

        return []<int... Js>(std::integer_sequence<int, Js...>) {
            constexpr auto compute_extent = [](int i) constexpr {
                return (i == dim) ? NewExtent : extent(i);
            };
            constexpr auto compute_expanded = [](int i) constexpr {
                return (i == dim) ? true : expanded(i);
            };
            constexpr auto compute_shrunk_extent = [](int i) constexpr {
                return (i == dim) ? 1 : shrunk_extent(i);
            };

            return SplitNode<RootRank,
                             SplitInfo<compute_extent(Js),
                                       root_idx(Js),
                                       compute_expanded(Js),
                                       compute_shrunk_extent(Js)>...>{};
        }(std::make_integer_sequence<int, rank()>{});
    }

    template <int Dim>
    DEVICE_HOST static constexpr auto squeeze() noexcept {
        constexpr int dim = normalize_dim<Dim, rank()>();
        static_assert(extent(dim) == 1, "squeeze requires extent(Dim) == 1");

        return []<int... Js>(std::integer_sequence<int, Js...>) {
            constexpr auto old_idx = [](int i) constexpr {
                return (i < dim) ? i : (i + 1);
            };
            // the dropped dimension's stride factor moves to the previous non-expanded dimension of its root group (none: the
            // group's running coordinate is 0 there, the factor is dropped exactly)
            constexpr int fold_into = []() constexpr {
                int f = -1;
                if (!expanded(dim) && shrunk_extent(dim) > 1) {
                    for (int i = 0; i < dim; ++i) {
                        if (root_idx(i) == root_idx(dim) && !expanded(i)) f = i;
                    }
                }
                return f;
            }();
            constexpr auto new_shrunk_extent = [](int i) constexpr {
                return shrunk_extent(old_idx(i)) * (old_idx(i) == fold_into ? shrunk_extent(dim) : 1);
            };

            return SplitNode<RootRank,
                             SplitInfo<extent(old_idx(Js)),
                                       root_idx(old_idx(Js)),
                                       expanded(old_idx(Js)),
                                       new_shrunk_extent(Js)>...>{};
        }(std::make_integer_sequence<int, rank() - 1>{});
    }

    template <int Dim>
    DEVICE_HOST static constexpr auto shrink() noexcept {
        constexpr int dim = normalize_dim<Dim, rank()>();
        if constexpr (extent(dim) == 1) {
            return SelfType{};
        } else {
            return []<int... Js>(std::integer_sequence<int, Js...>) {
                constexpr auto compute_extent = [](int i) constexpr {
                    return (i == dim) ? 1 : extent(i);
                };
                constexpr auto compute_expanded = [](int i) constexpr {
                    return (i == dim) ? false : expanded(i);
                };
                constexpr auto compute_shrunk_extent = [](int i) constexpr {
                    return (i == dim) ? extent(i) * shrunk_extent(i) : shrunk_extent(i);
                };

                return SplitNode<RootRank,
                                 SplitInfo<compute_extent(Js),
                                           root_idx(Js),
                                           compute_expanded(Js),
                                           compute_shrunk_extent(Js)>...>{};
            }(std::make_integer_sequence<int, rank()>{});
        }
    }

};

// =============================================================================
// PermNode: Permutation layer in the layout tree
// =============================================================================
// `PermNode<ParentType, PermIdx...>` represents a permuted view of the parent.

template <typename ParentType, int... PermIdx>
struct PermNode {
    using ParentT  = ParentType;
    using SelfType = PermNode<ParentType, PermIdx...>;

    PermNode() = default;

    // -------------------------------------------------------------------------
    // Basic Queries
    // -------------------------------------------------------------------------

    DEVICE_HOST static constexpr int rank() noexcept {
        return sizeof...(PermIdx);
    }

    DEVICE_HOST static constexpr int root_rank() noexcept {
        return ParentType::root_rank();
    }

    DEVICE_HOST static constexpr int perm_idx(int i) noexcept {
        constexpr IVec<rank()> perm_idxs = {PermIdx...};
        return perm_idxs[i];
    }

    DEVICE_HOST static constexpr auto inv_perm_indices() noexcept {
        IVec<rank()> inv = {};
        static_for<rank()>([&]<int j>() {
            inv[perm_idx(j)] = j;
        });
        return inv;
    }

    DEVICE_HOST static constexpr int inv_perm_idx(int i) noexcept {
        return inv_perm_indices()[i];
    }

    DEVICE_HOST static constexpr int extent(int i) noexcept {
        return ParentType::extent(perm_idx(i));
    }

    DEVICE_HOST static constexpr int extent_unpermuted(int i) noexcept {
        return ParentType::extent(i);
    }

    // number of elements (a permutation keeps the parent's size)
    DEVICE_HOST static constexpr int size() noexcept {
        return ParentType::size();
    }

    DEVICE_HOST static constexpr int root_idx(int i) noexcept {
        return ParentType::root_idx(perm_idx(i));
    }

    DEVICE_HOST static constexpr bool expanded(int i) noexcept {
        return ParentType::expanded(perm_idx(i));
    }

    DEVICE_HOST static constexpr int shrunk_extent(int i) noexcept {
        return ParentType::shrunk_extent(perm_idx(i));
    }

    DEVICE_HOST static constexpr bool shrunk(int i) noexcept {
        return ParentType::shrunk(perm_idx(i));
    }

    // -------------------------------------------------------------------------
    // Coordinate Mapping
    // -------------------------------------------------------------------------

    DEVICE_HOST static constexpr auto parent_coords(const IVec<rank()>& coords) noexcept {
        IVec<rank()> p_coords = {};
        static_for<rank()>([&]<int j>() {
            p_coords[perm_idx(j)] = coords[j];
        });
        return p_coords;
    }

    DEVICE_HOST static constexpr int index(const IVec<rank()>& coords) noexcept {
        return ParentType::index(parent_coords(coords));
    }

    DEVICE_HOST static constexpr auto root_coords(const IVec<rank()>& coords) noexcept {
        return ParentType::root_coords(parent_coords(coords));
    }

    // -------------------------------------------------------------------------
    // Transformation Helpers
    // -------------------------------------------------------------------------
    template <int Dim, int NDims>
    DEVICE_HOST static constexpr int last_unperm_dim() noexcept {

        constexpr int last_dim = []<int... Js>(std::integer_sequence<int, Js...>) {
            int result = -1;
            ((result = (perm_idx(Dim + Js) > result) ? perm_idx(Dim + Js) : result), ...);
            return result;
        }(std::make_integer_sequence<int, NDims>{});

        return inv_perm_idx(last_dim);
    }


    template <int Dim>
    DEVICE_HOST static constexpr bool can_flatten_parent() noexcept {
        constexpr int perm_idx0 = perm_idx(Dim);
        constexpr int perm_idx1 = perm_idx(Dim + 1);
        constexpr int root_idx0 = ParentT::root_idx(perm_idx0);
        constexpr int root_idx1 = ParentT::root_idx(perm_idx1);
        // (a stride factor on the outer dimension does not survive a merge: such a flatten goes through a MergeNode)
        return (perm_idx1 == perm_idx0 + 1) && (root_idx1 == root_idx0) && (ParentT::shrunk_extent(perm_idx0) == 1);
    }

    template <int UnpermSplitDim, int SplitDim>
    DEVICE_HOST static constexpr int compute_split_perm_idx(int j) noexcept {
        if (j <= SplitDim) {
            return perm_idx(j) + (perm_idx(j) > UnpermSplitDim ? 1 : 0);
        }
        return perm_idx(j - 1) + (perm_idx(j - 1) >= UnpermSplitDim ? 1 : 0);
    }

    template <int MergeDim>
    DEVICE_HOST static constexpr int compute_flatten_perm_idx(int j) noexcept {
        constexpr int p0 = perm_idx(MergeDim);
        constexpr int p1 = perm_idx(MergeDim + 1);

        if (j < MergeDim) {
            const int old = perm_idx(j);
            return old > p1 ? old - 1 : old;
        }
        if (j == MergeDim) {
            return p0 < p1 ? p0 : p1;
        }
        const int old = perm_idx(j + 1);
        return old > p1 ? old - 1 : old;
    }

    template <int UnpermSqueezeDim, int SqueezeDim>
    DEVICE_HOST static constexpr int compute_squeeze_perm_idx(int j) noexcept {
        const int old = (j < SqueezeDim) ? perm_idx(j) : perm_idx(j + 1);
        return old > UnpermSqueezeDim ? old - 1 : old;
    }

    // -------------------------------------------------------------------------
    // Transformations
    // -------------------------------------------------------------------------

    template <int... PermOrder>
    DEVICE_HOST static constexpr auto permute() noexcept {
        static_assert(sizeof...(PermOrder) == rank(), "PermOrder must match rank");
        return PermNode<ParentType, perm_idx(PermOrder)...>{};
    }

    template <int MergeDim>
    DEVICE_HOST static constexpr auto flatten_parent() noexcept {
        constexpr int perm_merge_dim = perm_idx(MergeDim);
        static_assert(perm_merge_dim >= 0 && perm_merge_dim < rank() - 1,
                      "MergeDim out of bounds for flatten_parent");

        using NewParentType = decltype(ParentType::template flatten_parent<perm_merge_dim>());

        return []<int... Js>(std::integer_sequence<int, Js...>) {
            return PermNode<NewParentType, compute_flatten_perm_idx<MergeDim>(Js)...>{};
        }(std::make_integer_sequence<int, rank() - 1>{});
    }

    template <int Dim, int SplitSize>
    DEVICE_HOST static constexpr auto split() noexcept {
        constexpr int UnpermSplitDim = perm_idx(Dim);
        static_assert(UnpermSplitDim >= 0 && UnpermSplitDim < rank(),
                      "Dim out of bounds for split");

        using NewParentType = decltype(ParentType::template split<UnpermSplitDim, SplitSize>());

        return []<int... Js>(std::integer_sequence<int, Js...>) {
            return PermNode<NewParentType, compute_split_perm_idx<UnpermSplitDim, Dim>(Js)...>{};
        }(std::make_integer_sequence<int, rank() + 1>{});
    }

    template <int Dim, int NewExtent>
    DEVICE_HOST static constexpr auto expand() noexcept {
        constexpr int dim = normalize_dim<Dim, rank()>();
        constexpr int unperm_dim = perm_idx(dim);
        using NewParentType = decltype(ParentType::template expand<unperm_dim, NewExtent>());
        return PermNode<NewParentType, PermIdx...>{};
    }

    template <int Dim>
    DEVICE_HOST static constexpr auto shrink() noexcept {
        constexpr int dim = normalize_dim<Dim, rank()>();
        constexpr int unperm_dim = perm_idx(dim);
        using NewParentType = decltype(ParentType::template shrink<unperm_dim>());
        return PermNode<NewParentType, PermIdx...>{};
    }

    template <int Dim>
    DEVICE_HOST static constexpr auto squeeze() noexcept {
        constexpr int dim = normalize_dim<Dim, rank()>();
        constexpr int unperm_dim = perm_idx(dim);
        static_assert(extent(dim) == 1, "squeeze requires extent(Dim) == 1");

        using NewParentType = decltype(ParentType::template squeeze<unperm_dim>());

        return []<int... Js>(std::integer_sequence<int, Js...>) {
            return PermNode<NewParentType, compute_squeeze_perm_idx<unperm_dim, dim>(Js)...>{};
        }(std::make_integer_sequence<int, rank() - 1>{});
    }

};

// =============================================================================
// MergeNode: Child node representing merged dimensions
// =============================================================================
// `MergeNode<ParentType, MergeInfos...>` represents a layout derived from a
// parent by flattening, splitting, and/or permuting dimensions.

template <typename ParentType, typename... MergeInfos>
struct MergeNode {
    using ParentT  = ParentType;
    using SelfType = MergeNode<ParentType, MergeInfos...>;

private:
    template <typename NewParentType, int FlattenDim, bool FlattenParent, int MergedExtent, int... Is>
    DEVICE_HOST static constexpr auto flatten_impl(std::integer_sequence<int, Is...>) noexcept {
        return MergeNode<NewParentType,
                         MergeInfo<
                           (Is < FlattenDim ? extent(Is) :
                            (Is == FlattenDim ? MergedExtent : extent(Is + 1))),
                           (Is < FlattenDim ? num_merged(Is) :
                            (Is == FlattenDim
                                ? num_merged(Is) + num_merged(Is + 1) - (FlattenParent ? 1 : 0)
                                : num_merged(Is + 1)))
                         >...>{};
    }

    template <typename NewParentType, int SplitDim, int SplitSizeV, int NumMergedLeft, int NumMergedRight, int... Is>
    DEVICE_HOST static constexpr auto split_impl(std::integer_sequence<int, Is...>) noexcept {
        return MergeNode<NewParentType,
                         MergeInfo<
                           (Is < SplitDim ? extent(Is) :
                            (Is == SplitDim ? SplitSizeV :
                             (Is == SplitDim + 1 ? extent(SplitDim) / SplitSizeV : extent(Is - 1)))),
                           (Is < SplitDim ? num_merged(Is) :
                            (Is == SplitDim ? NumMergedLeft :
                             (Is == SplitDim + 1 ? NumMergedRight : num_merged(Is - 1))))
                         >...>{};
    }

public:

    MergeNode() = default;

    // -------------------------------------------------------------------------
    // Basic Queries
    // -------------------------------------------------------------------------
    DEVICE_HOST static constexpr int rank() noexcept {
        return sizeof...(MergeInfos);
    }

    DEVICE_HOST static constexpr int root_rank() noexcept {
        return ParentT::root_rank();
    }

    DEVICE_HOST static constexpr int extent(int i) noexcept {
        constexpr IVec<rank()> extents = {MergeInfos::extent...};
        return extents[i];
    }

    // number of elements (product of the merged extents)
    DEVICE_HOST static constexpr int size() noexcept {
        return (1 * ... * MergeInfos::extent);
    }

    DEVICE_HOST static constexpr int num_merged(int i) noexcept {
        constexpr IVec<rank()> num_mergeds = {MergeInfos::num_merged...};
        return num_mergeds[i];
    }

    DEVICE_HOST static constexpr int parent_dim(int i) noexcept {
        i = i < 0 ? rank() + i : i;
        int curr_dim = 0;
        ML_UNROLL
        for (int j = 0; j < i; ++j) {
            curr_dim += num_merged(j);
        }
        return curr_dim;
    }

    // -------------------------------------------------------------------------
    // Coordinate Mapping
    // -------------------------------------------------------------------------
    DEVICE_HOST static constexpr auto parent_coords(const IVec<rank()>& coords) noexcept {
        IVec<ParentType::rank()> p_coords = {};
        static_for<rank() - 1, -1, -1>([&]<int j>() {
            int curr_coord = coords[j];

            if constexpr (num_merged(j) > 1) {
                static_for<num_merged(j) - 1, 0, -1>([&]<int k>() {
                    constexpr int parent_idx = parent_dim(j) + k;
                    if constexpr (ParentType::extent(parent_idx) == 1) {
                        p_coords[parent_idx] = 0;
                    } else if constexpr (ParentType::extent(parent_idx) == extent(j)) {
                        // If a dimension of size S is split into 1,S
                        // then the split is redundant.
                        p_coords[parent_idx] = curr_coord;
                    } else {
                        p_coords[parent_idx] = curr_coord % ParentType::extent(parent_idx);
                        curr_coord /= ParentType::extent(parent_idx);
                    }
                });
            }

            p_coords[parent_dim(j)] = curr_coord;
        });
        return p_coords;
    }

    DEVICE_HOST static constexpr auto root_coords(const IVec<rank()>& coords) noexcept {
        return ParentType::root_coords(parent_coords(coords));
    }

    DEVICE_HOST static constexpr int index(const IVec<rank()>& coords) noexcept {
        return ParentType::index(parent_coords(coords));
    }

    // -------------------------------------------------------------------------
    // Transformations
    // -------------------------------------------------------------------------
    template <int Dim0, int Dim1>
    DEVICE_HOST static constexpr auto transpose() noexcept {
        constexpr int R = rank();
        constexpr int dim0 = normalize_dim<Dim0, R>();
        constexpr int dim1 = normalize_dim<Dim1, R>();

        return []<int... Is>(std::integer_sequence<int, Is...>) {
            return permute<(Is == dim0 ? dim1 : (Is == dim1 ? dim0 : Is))...>();
        }(std::make_integer_sequence<int, R>{});
    }

    template <int... PermOrder>
    DEVICE_HOST static constexpr auto permute() noexcept {
        static_assert(sizeof...(PermOrder) == rank(), "PermOrder must match rank");

        // Build expanded parent indices.
        constexpr auto parent_indices = [=]() constexpr {
            IVec<ParentType::rank()> idx = {};
            int write = 0;
            static_for<rank()>([&]<int j>() {
                static_for<num_merged(IntPackAt<j, PermOrder...>::value)>([&]<int k>() {
                    idx[write++] = parent_dim(IntPackAt<j, PermOrder...>::value) + k;
                });
            });
            return idx;
        }();

        // Permute parent according to expanded indices.
        auto new_parent = [=]<int... Is>(std::integer_sequence<int, Is...>) {
            return ParentType::template permute<parent_indices[Is]...>();
        }(std::make_integer_sequence<int, ParentType::rank()>{});

        using NewParentType = decltype(new_parent);

        // Build the new node in the new order.
        return []<int... Is>(std::integer_sequence<int, Is...>) {
            constexpr IVec<rank()> po = {PermOrder...};
            return MergeNode<NewParentType,
                             MergeInfo<
                               extent(po[Is]),
                               num_merged(po[Is])
                            >...>{};
        }(std::make_integer_sequence<int, rank()>{});
    }

    /// Flatten dimensions Dim and Dim+1 into a single dimension.
    template <int Dim>
    DEVICE_HOST static constexpr auto flatten() noexcept {
        constexpr int R = rank();
        constexpr int flatten_dim = Dim < 0 ? R + Dim : Dim;
        static_assert(flatten_dim >= 0 && flatten_dim < R - 1, "Dim out of bounds for flatten");

        constexpr int merged_extent   = extent(flatten_dim) * extent(flatten_dim + 1);
        constexpr int merge_dim       = parent_dim(flatten_dim) + num_merged(flatten_dim) - 1;
        constexpr bool flatten_parent = ParentType::template can_flatten_parent<merge_dim>();

        auto new_parent = []() constexpr {
            if constexpr (flatten_parent) {
                return ParentType::template flatten_parent<merge_dim>();
            } else {
                return ParentType{};
            }
        }();

        using NewParentType = decltype(new_parent);

        return flatten_impl<NewParentType, flatten_dim, flatten_parent, merged_extent>(
            std::make_integer_sequence<int, R - 1>{});
    }

    /// Flatten multiple dimensions in the inclusive range [Start, End].
    template <int Start, int End>
    DEVICE_HOST static constexpr auto flatten() noexcept {
        constexpr int R = rank();
        constexpr int start_dim = Start < 0 ? R + Start : Start;
        constexpr int end_dim   = End < 0 ? R + End : End;

        static_assert(start_dim >= 0 && start_dim < R, "Start out of bounds for flatten");
        static_assert(end_dim >= 0 && end_dim < R, "End out of bounds for flatten");
        static_assert(start_dim <= end_dim, "Start must be <= End for flatten");

        if constexpr (start_dim == end_dim) {
            return SelfType{};
        } else {
            auto once = SelfType::template flatten<start_dim>();
            return decltype(once)::template flatten<start_dim, end_dim - 1>();
        }
    }

    /// Insert a singleton dimension at Dim.
    /// Implemented in terms of split:
    /// - middle/front insertion: split<Dim, 1>()
    /// - append: split<rank()-1, extent(rank()-1)>() to produce (..., old, 1)
    template <int Dim>
    DEVICE_HOST static constexpr auto unsqueeze() noexcept {
        constexpr int R = rank();
        constexpr int dim = (Dim < 0) ? (R + 1 + Dim) : Dim;
        static_assert(dim >= 0 && dim <= R, "Dim out of bounds for unsqueeze");
        static_assert(R > 0, "unsqueeze requires rank() > 0");

        if constexpr (dim == R) {
            return SelfType::template split<R - 1, extent(R - 1)>();
        } else {
            return SelfType::template split<dim, 1>();
        }
    }

    /// Remove a singleton dimension at Dim.
    /// Implemented in terms of flatten with an adjacent dimension.
    template <int Dim>
    DEVICE_HOST static constexpr auto squeeze() noexcept {
        constexpr int R = rank();
        constexpr int dim = normalize_dim<Dim, R>();
        static_assert(R > 1, "squeeze requires rank() > 1");
        static_assert(extent(dim) == 1, "squeeze requires extent(Dim) == 1");

        if constexpr (dim == R - 1) {
            return SelfType::template flatten<R - 2>();
        } else {
            return SelfType::template flatten<dim>();
        }
    }

    template <int Dim, int NewExtent>
    DEVICE_HOST static constexpr auto expand() noexcept {
        constexpr int expand_dim = normalize_dim<Dim, rank()>();
        static_assert(extent(expand_dim) == 1, "expand requires extent(Dim) == 1");
        static_assert(NewExtent > 0, "NewExtent must be > 0");

        constexpr int parent_expand_dim = parent_dim(expand_dim);
        using NewParentType = decltype(ParentType::template expand<parent_expand_dim, NewExtent>());

        return []<int... Is>(std::integer_sequence<int, Is...>) {
            constexpr auto compute_extent = [](int i) constexpr {
                return (i == expand_dim) ? NewExtent : extent(i);
            };

            return MergeNode<NewParentType,
                             MergeInfo<
                               compute_extent(Is),
                               num_merged(Is)
                            >...>{};
        }(std::make_integer_sequence<int, rank()>{});
    }

    template <int Dim>
    DEVICE_HOST static constexpr auto shrink() noexcept {
        constexpr int shrink_dim = normalize_dim<Dim, rank()>();
        if constexpr (extent(shrink_dim) == 1) {
            return SelfType{};
        } else {
            constexpr int parent_start = parent_dim(shrink_dim);
            constexpr int parent_count = num_merged(shrink_dim);
            using NewParentType =
                typename ShrinkParentRange<ParentType, parent_start, parent_count>::type;

            return []<int... Is>(std::integer_sequence<int, Is...>) {
                constexpr auto compute_extent = [](int i) constexpr {
                    return (i == shrink_dim) ? 1 : extent(i);
                };

                return MergeNode<NewParentType,
                                 MergeInfo<
                                   compute_extent(Is),
                                   num_merged(Is)
                                >...>{};
            }(std::make_integer_sequence<int, rank()>{});
        }
    }

    /// Split dimension Dim into two dimensions of sizes SplitSize and extent(Dim)/SplitSize.
    template <int Dim, int SplitSize>
    DEVICE_HOST static constexpr auto split() noexcept {
        constexpr int split_dim = normalize_dim<Dim, rank()>();

        static_assert(extent(split_dim) % SplitSize == 0,
                      "SplitSize must divide extent evenly");

        // Find which parent dimension to split and at what size.
        constexpr auto split_params = []() constexpr {
            int base = parent_dim(split_dim);
            int span = 1;
            ML_UNROLL
            for (int k = 0; k < num_merged(split_dim); ++k) {
                const int extent_curr = ParentType::extent(base + k);
                const int prev_span   = span;
                span *= extent_curr;
                // Keep existing interior-boundary behavior (span > SplitSize),
                // but also allow exact split only at the right boundary:
                // e.g. splitting extent 4 by 4 -> (4, 1).
                if (span > SplitSize ||
                    (span == SplitSize && k == num_merged(split_dim) - 1)) {
                    return IVec<2>{base + k, SplitSize / prev_span};
                }
            }
            return IVec<2>{-1, -1};
        }();

        constexpr int parent_split_idx  = split_params[0];
        constexpr int parent_split_size = split_params[1];
        static_assert(parent_split_idx >= 0 && parent_split_size > 0,
                      "Invalid split parameters for given Dim/SplitSize");

        constexpr int offset_in_parent = parent_split_idx - parent_dim(split_dim);
        // For boundary splits, only keep parent unchanged when the split point is
        // strictly inside the merged group. A start-boundary split (offset==0)
        // would otherwise create num_merged==0 in the left child.
        constexpr bool split_on_boundary =
            parent_split_size == 1 && num_merged(split_dim) > 1 && offset_in_parent > 0;

        // Split parent only if not on an interior boundary.
        using NewParentType = std::conditional_t<
            split_on_boundary,
            ParentType,
            decltype(ParentType::template split<parent_split_idx, parent_split_size>())>;

        constexpr int num_merged_left  = offset_in_parent + (split_on_boundary ? 0 : 1);
        constexpr int num_merged_right = num_merged(split_dim) - offset_in_parent;

        return split_impl<NewParentType, split_dim, SplitSize, num_merged_left, num_merged_right>(
            std::make_integer_sequence<int, rank() + 1>{});
    }

    // Return an inverted layout where root_coords maps in the reverse direction.
    // If L.root_coords(coords) = root, then L.invert().root_coords(root) = coords.
    DEVICE_HOST static constexpr auto invert() noexcept {
        using OldNode = SelfType;
        using OldPerm = ParentType;
        using OldRoot = typename OldPerm::ParentT;

        constexpr int P = OldPerm::rank();
        constexpr int N = OldNode::rank();

        // Map each parent dimension index -> which node dimension it belongs to.
        constexpr auto parent_to_node = []() constexpr {
            IVec<P> map = {};
            int write = 0;
            static_for<N>([&]<int i>() {
                static_for<OldNode::num_merged(i)>([&]<int>() {
                    map[write++] = i;
                });
            });
            return map;
        }();

        // Validate invertibility.
        static_assert([]() constexpr {
            int sum = 0;
            static_for<N>([&]<int i>() {
                sum += OldNode::num_merged(i);
            });
            return sum == P;
        }(), "invert(): node dimensions must partition parent dimensions");

        static_assert([]() constexpr {
            int prev = -1;
            bool ordered = true;
            for (int i = 0; i < P; ++i) {
                const int curr = OldRoot::root_idx(i);
                if (curr < prev) {
                    ordered = false;
                }
                prev = curr;
            }
            return ordered;
        }(), "invert(): root_idx must be non-decreasing for invertible root grouping");

        static_assert([]() constexpr {
            for (int i = 0; i < P; ++i) {
                if (OldPerm::extent(i) > 1 && OldPerm::shrunk_extent(i) > 1) return false;
            }
            return true;
        }(), "invert(): a folded stride factor (squeeze of a shrunk dimension) is not invertible");

        constexpr int G = OldPerm::root_rank();

        // Compute per-root-group extent and merge count.
        constexpr auto group_info = []() constexpr {
            IVec<G> merged = {};
            IVec<G> ext    = {};
            static_for<G>([&]<int g>() {
                ext[g] = 1;
            });
            static_for<P>([&]<int i>() {
                constexpr int g = OldRoot::root_idx(i);
                ++merged[g];
                ext[g] *= OldRoot::extent(i);
            });
            return std::pair{merged, ext};
        }();

        constexpr auto group_merged = group_info.first;
        constexpr auto group_extent = group_info.second;

        // Build new layout tree: NewRoot -> NewPerm -> NewNode
        auto new_root = [&]<int... Is>(std::integer_sequence<int, Is...>) {
            constexpr auto inv_extent = [](int i) constexpr {
                if (OldPerm::expanded(i)) return 1;
                if (OldPerm::shrunk(i)) return OldPerm::shrunk_extent(i);
                return OldPerm::extent(i);
            };
            constexpr auto inv_expanded = [](int i) constexpr {
                return OldPerm::shrunk(i);
            };
            constexpr auto inv_shrunk_extent = [](int i) constexpr {
                return OldPerm::expanded(i) ? OldPerm::extent(i) : 1;
            };

            return SplitNode<N,
                             SplitInfo<inv_extent(Is),
                                       parent_to_node[Is],
                                       inv_expanded(Is),
                                       inv_shrunk_extent(Is)>...>{};
        }(std::make_integer_sequence<int, P>{});

        using NewRootT = decltype(new_root);

        auto new_perm = [&]<int... Is>(std::integer_sequence<int, Is...>) {
            return PermNode<NewRootT, OldPerm::inv_perm_idx(Is)...>{};
        }(std::make_integer_sequence<int, P>{});

        using NewPermT = decltype(new_perm);

        return [&]<int... Is>(std::integer_sequence<int, Is...>) {
            return MergeNode<NewPermT, MergeInfo<group_extent[Is], group_merged[Is]>...>{};
        }(std::make_integer_sequence<int, G>{});
    }

    // -------------------------------------------------------------------------
    // Host Utilities
    // -------------------------------------------------------------------------
    HOST void print(std::ostream& os = std::cout) const {
        using PermT  = ParentType;
        using SplitT = typename PermT::ParentT;

        constexpr int split_rank = SplitT::rank();
        constexpr int perm_rank  = PermT::rank();
        static_assert(split_rank == perm_rank, "Split and perm ranks must match");

        constexpr int root_rank  = SplitT::root_rank();
        constexpr int merge_rank = rank();
        constexpr int base_sep   = 2; // length of ", "

        std::array<int, split_rank> split_extents{};
        std::array<int, perm_rank> perm_indices{};
        std::array<int, merge_rank> merge_extents{};
        std::array<int, root_rank> root_extents{};
        std::array<int, root_rank> root_counts{};

        for (int g = 0; g < root_rank; ++g) {
            root_extents[g] = 1;
        }

        for (int i = 0; i < split_rank; ++i) {
            split_extents[i] = SplitT::extent(i);
            perm_indices[i]  = PermT::perm_idx(i);
            const int g      = SplitT::root_idx(i);
            root_extents[g] *= split_extents[i];
            ++root_counts[g];
        }

        for (int i = 0; i < merge_rank; ++i) {
            merge_extents[i] = extent(i);
        }

        auto num_digits = [](int v) {
            int n = v;
            int digits = (n <= 0) ? 1 : 0;
            while (n != 0) {
                n /= 10;
                ++digits;
            }
            return digits;
        };

        std::array<int, perm_rank> col_widths{};
        for (int i = 0; i < perm_rank; ++i) {
            const int a = num_digits(split_extents[i]);
            const int b = num_digits(perm_indices[i]);
            col_widths[i] = a > b ? a : b;
        }

        std::array<int, root_rank> root_span_widths{};
        std::array<int, root_rank> root_col_starts{};
        {
            int col = 0;
            for (int g = 0; g < root_rank; ++g) {
                root_col_starts[g] = col;
                int span = 0;
                for (int k = 0; k < root_counts[g]; ++k) {
                    span += col_widths[col];
                    if (k + 1 < root_counts[g]) {
                        span += base_sep;
                    }
                    ++col;
                }
                root_span_widths[g] = span;
            }
        }

        std::array<int, merge_rank> merge_span_widths{};
        std::array<int, merge_rank> merge_col_starts{};
        {
            int col = 0;
            for (int i = 0; i < merge_rank; ++i) {
                const int count = num_merged(i);
                merge_col_starts[i] = col;
                int span = 0;
                for (int k = 0; k < count; ++k) {
                    span += col_widths[col];
                    if (k + 1 < count) {
                        span += base_sep;
                    }
                    ++col;
                }
                merge_span_widths[i] = span;
            }
        }

        auto print_value_padded = [&](int value, int width) {
            for (int pad = width - num_digits(value); pad > 0; --pad) {
                os << ' ';
            }
            os << value;
        };

        auto print_columns = [&](const auto& values, const char* label) {
            for (int i = 0; i < perm_rank; ++i) {
                print_value_padded(values[i], col_widths[i]);
                if (i + 1 < perm_rank) {
                    os << ", ";
                }
            }
            os << "  // " << label << "\n";
        };

        auto print_grouped = [&](const auto& values,
                                 const auto& span_widths,
                                 const auto& col_starts,
                                 const auto& counts,
                                 int group_rank,
                                 const char* label) {
            for (int g = 0; g < group_rank; ++g) {
                const int value = values[g];
                const int count = counts[g];
                const int span  = span_widths[g];
                if (count == 1) {
                    print_value_padded(value, col_widths[col_starts[g]]);
                } else {
                    // Right-align within the full merged span.
                    for (int pad = span - num_digits(value); pad > 0; --pad) {
                        os << ' ';
                    }
                    os << value;
                }

                if (g + 1 < group_rank) {
                    os << ", ";
                }
            }
            os << "  // " << label << "\n";
        };

        os << "Node Graph\n";
        os << "--------------\n";
        print_grouped(root_extents, root_span_widths, root_col_starts, root_counts,
                      root_rank, "Root Node");
        print_columns(split_extents, "Split");
        print_columns(perm_indices, "Perm Node");

        std::array<int, merge_rank> merge_counts{};
        for (int i = 0; i < merge_rank; ++i) {
            merge_counts[i] = num_merged(i);
        }
        print_grouped(merge_extents, merge_span_widths, merge_col_starts, merge_counts,
                      merge_rank, "Merge Node");
    }

};

// =============================================================================
// MakeNode: Helper to create a layout from extents
// =============================================================================

template <int... Extents>
struct MakeNode {
    static constexpr int Rank = sizeof...(Extents);

    template <int... Is>
    DEVICE_HOST static constexpr auto impl(std::integer_sequence<int, Is...>) noexcept {
        using RootType = SplitNode<Rank, SplitInfo<Extents, Is>...>;
        using PermType = PermNode<RootType, Is...>;
        return MergeNode<PermType, MergeInfo<Extents, 1>...>{};
    }

    using type = decltype(impl(std::make_integer_sequence<int, Rank>{}));
};

} // namespace detail

// =============================================================================
// Public API
// =============================================================================

/// User-facing alias for constructing a root-backed layout from extents.
template <int... Extents>
using Layout = typename detail::MakeNode<Extents...>::type;

// Re-export node types for access via ParentT
using detail::MergeNode;
using detail::PermNode;
using detail::SplitNode;

} // namespace mlbased_core

#endif // CUPHY_ML_CHEST_MODEL_CORE_LAYOUT_HPP
