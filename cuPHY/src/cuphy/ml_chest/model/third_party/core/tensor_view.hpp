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

#ifndef CUPHY_ML_CHEST_MODEL_CORE_TENSOR_VIEW_HPP
#define CUPHY_ML_CHEST_MODEL_CORE_TENSOR_VIEW_HPP

#include "common.hpp"
#include "layout.hpp"
#include "mma.hpp"
#include "oob.h"
#include "ml_ptx.h"

#include <cassert>
#include <limits>
#include <stdexcept>

namespace mlbased_core {

namespace detail {
template <int Rank>
DEVICE_HOST inline void validate_tensor_shape(const IVec<Rank>& dims, int packing) {
    static_assert(Rank > 0, "Tensor views require a positive rank");
#if !defined(__CUDA_ARCH__)
    int elements = 1;
    for (int j = 0; j < Rank; ++j) {
        if (dims[j] <= 0) {
            throw std::invalid_argument("tensor dimensions must be positive");
        }
        if (dims[j] > std::numeric_limits<int>::max() / elements) {
            throw std::invalid_argument("tensor element count exceeds signed indexing range");
        }
        elements *= dims[j];
    }
    if (dims[-1] % packing != 0) {
        throw std::invalid_argument("tensor final dimension must align with packed storage");
    }
#else
    // Device views use shapes validated by the host before launch.
    (void)dims;
    (void)packing;
#endif
}
} // namespace detail

template <DType T, int Rank, Access A, typename OOBPolicies>
struct TensorView;

template <typename L, typename TV>
struct ViewSlice {
    using tensor_view_t = TV;
    using layout_t = L;
    static constexpr int coord_rank = L::rank();
    static constexpr int parent_rank = TV::rank();
    static_assert(L::root_rank() == parent_rank,
                  "ViewSlice layout root rank must match parent tensor view rank");

    IVec<parent_rank> offsets;
    TV parent;

    DEVICE_HOST void set_offset(const IVec<parent_rank>& offs) { ; 
        this->offsets = offs;
    }

    DEVICE_HOST ViewSlice(TV& parent, const IVec<parent_rank>& offsets) : parent{parent}, offsets{offsets} {
    };

    static constexpr int rank() { return coord_rank; }

    DEVICE_HOST static constexpr int extent(int i) {
        return L::extent(i);
    }

    template <int Dim, int SplitSize>
    DEVICE_HOST auto split() {
        using NewL = decltype(L::template split<Dim, SplitSize>());
        return ViewSlice<NewL, TV>{parent, offsets};
    }

    template <int... PermOrder>
    DEVICE_HOST auto permute() {
        using NewL = decltype(L::template permute<PermOrder...>());
        return ViewSlice<NewL, TV>{parent, offsets};
    }

    template <int Dim>
    DEVICE_HOST auto flatten() {
        using NewL = decltype(L::template flatten<Dim>());
        return ViewSlice<NewL, TV>{parent, offsets};
    }

    template <int Start, int End>
    DEVICE_HOST auto flatten() {
        using NewL = decltype(L::template flatten<Start, End>());
        return ViewSlice<NewL, TV>{parent, offsets};
    }

    template <int Dim>
    DEVICE_HOST auto unsqueeze() {
        using NewL = decltype(L::template unsqueeze<Dim>());
        return ViewSlice<NewL, TV>{parent, offsets};
    }

    template <int Dim>
    DEVICE_HOST auto squeeze() {
        using NewL = decltype(L::template squeeze<Dim>());
        return ViewSlice<NewL, TV>{parent, offsets};
    }

    // Broadcast an extent-one logical axis through the existing core layout.
    // This is a view-only transform: it keeps the parent, offsets, packing
    // and bounds policy intact and does not expose raw pointer addressing.
    template <int Dim, int NewExtent>
    DEVICE_HOST auto expand() {
        using NewL = decltype(L::template expand<Dim, NewExtent>());
        return ViewSlice<NewL, TV>{parent, offsets};
    }

    DEVICE_HOST static auto root_coords(const IVec<coord_rank>& coord) {
        return L::root_coords(coord);
    }

    DEVICE_HOST uint load_from(const IVec<parent_rank>& coord) const {
        static_assert(TV::access() == Access::READ,
                      "ViewSlice::load_from requires a read-only TensorView parent");
        return parent.load_from(coord + offsets);
    }

    DEVICE_HOST uint load_packed_from(const IVec<parent_rank>& coord) const {
        return load_from(coord);
    }

    DEVICE_HOST void store_to(const IVec<parent_rank>& coord, uint value) const {
        static_assert(TV::access() == Access::WRITE,
                      "ViewSlice::store_to requires a write-only TensorView parent");
        parent.store_to(coord + offsets, value);
    }

    DEVICE void accumulate_to(const IVec<parent_rank>& coord, uint value) const {
        static_assert(TV::access() == Access::WRITE,
                      "ViewSlice::accumulate_to requires a write-only TensorView parent");
        parent.accumulate_to(coord + offsets, value);
    }

    DEVICE_HOST void store_packed_to(const IVec<parent_rank>& coord, uint value) const {
        store_to(coord, value);
    }
};

// Templated TensorView for N dimensions
template <DType T, int Rank, Access A, typename OOBPolicies>
struct TensorView {
    static constexpr DType Type = T;

    using ptr_t = std::conditional_t<A == Access::READ, const uint *, uint *>;
    using oob_policies_t = OOBPolicies;
    using oob_policy_t = decltype(oob_policies_t::get(0));
    using self_t = TensorView<T, Rank, A, OOBPolicies>;

    IVec<Rank> dims;       // Dimensions sizes
    ptr_t ptr = nullptr;    

    static constexpr int rank() { return Rank; }
    static constexpr Access access() { return A; }
    static constexpr int oob_rank() { return oob_policies_t::rank(); }
    static_assert(oob_rank() == rank(),
                  "Out-of-bounds policy count must match tensor rank");
    static_assert((A == Access::READ && std::is_same_v<oob_policy_t, OutOfBoundsPolicyRd>) ||
                  (A == Access::WRITE && std::is_same_v<oob_policy_t, OutOfBoundsPolicyWr>),
                  "Out-of-bounds policy type must match TensorView access type");

    DEVICE_HOST int extent(int i) const { return dims[i]; }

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

    DEVICE_HOST static constexpr auto oob_policy(int dim) {
        return oob_policies_t::get(dim);
    }

    DEVICE_HOST static float unpack_elem(uint packed_value, int packed_offset) {
        if constexpr (T == DType::F32) {
            return bitcast<float>(packed_value);
        } else if constexpr (T == DType::F16) {
            half2 hv = bitcast<half2>(packed_value);
            return (packed_offset == 0) ? __half2float(hv.x) : __half2float(hv.y);
        } else if constexpr (T == DType::F8) {
            const uint8_t fp8 = static_cast<uint8_t>((packed_value >> (8 * packed_offset)) & 0xFFu);
            return detail::fp8_e4m3_to_float(fp8);
        } else {
            static_assert(T == DType::F32 || T == DType::F16 || T == DType::F8,
                          "TensorView::get_elem not implemented for this DType");
        }
    }

    DEVICE_HOST static uint pack_elem(uint packed_value, int packed_offset, float value) {
        if constexpr (T == DType::F32) {
            return bitcast<uint>(value);
        } else if constexpr (T == DType::F16) {
            half2 hv = bitcast<half2>(packed_value);
            if (packed_offset == 0) {
                hv.x = __float2half_rn(value);
            } else {
                hv.y = __float2half_rn(value);
            }
            return bitcast<uint>(hv);
        } else if constexpr (T == DType::F8) {
            const uint8_t fp8 = detail::float_to_fp8_e4m3(value);
            const uint shift = static_cast<uint>(8 * packed_offset);
            const uint clear_mask = ~(0xFFu << shift);
            return (packed_value & clear_mask) | (static_cast<uint>(fp8) << shift);
        } else {
            static_assert(T == DType::F32 || T == DType::F16 || T == DType::F8,
                          "TensorView::set_elem not implemented for this DType");
        }
    }

    DEVICE_HOST uint load_from(const IVec<rank()>& coord) const {
        static_assert(A == Access::READ,
                      "TensorView::load_from is only valid for read-only TensorView");
#if defined(__CUDA_ARCH__)   // (device: the per-dimension policy walk of the kernels' code generation; host: resolve)
        IVec<rank()> oob_coord = coord;
        bool return_zero = false;
        static_for<rank()>([&]<int j>() {
            if (return_zero) return;
            const int len = extent(j);
            if (len == 1) { oob_coord[j] = 0; return; }   // extent-1 dimensions are always broadcast
            constexpr auto policy = oob_policies_t::get(j);
            if constexpr (policy == OutOfBoundsPolicyRd::Clamp) {
                if (oob_coord[j] < 0 || oob_coord[j] >= len) oob_coord[j] = std::max(0, std::min(oob_coord[j], len - 1));
            } else if constexpr (policy == OutOfBoundsPolicyRd::Mirror) {
                if (oob_coord[j] < 0 || oob_coord[j] >= len) oob_coord[j] = mirror_index(oob_coord[j], len);
            } else if constexpr (policy == OutOfBoundsPolicyRd::Zero) {
                if (oob_coord[j] < 0 || oob_coord[j] >= len) return_zero = true;
            }
        });
        return return_zero ? 0u : ptr[index(oob_coord)];
#else
        const ptr_t p = resolve(coord);
        return p ? *p : 0u;
#endif
    }

    DEVICE_HOST void store_to(const IVec<rank()>& coord, uint value) const {
        static_assert(A == Access::WRITE,
                      "TensorView::store_to is only valid for write-only TensorView");
        IVec<rank()> oob_coord = coord;
        bool in_bounds = true;
        static_for<rank()>([&]<int j>() {
            if (!in_bounds) {
                return;
            }

            constexpr auto policy = oob_policies_t::get(j);
            if constexpr (policy != OutOfBoundsPolicyWr::None) {
                const int len = extent(j);
                if (oob_coord[j] < 0 || oob_coord[j] >= len) {
                    in_bounds = false;
                }
            }
        });
        if (!in_bounds) {
            return;
        }
        ptr[index(oob_coord)] = value;
    }

    DEVICE void accumulate_to(const IVec<rank()>& coord, uint value) const {
        static_assert(A == Access::WRITE,
                      "TensorView::accumulate_to is only valid for write-only TensorView");
        static_assert(T == DType::F16,
                      "TensorView::accumulate_to is only implemented for FP16 TensorView");
        IVec<rank()> oob_coord = coord;
        bool in_bounds = true;
        static_for<rank()>([&]<int j>() {
            if (!in_bounds) {
                return;
            }

            constexpr auto policy = oob_policies_t::get(j);
            if constexpr (policy != OutOfBoundsPolicyWr::None) {
                const int len = extent(j);
                if (oob_coord[j] < 0 || oob_coord[j] >= len) {
                    in_bounds = false;
                }
            }
        });
        if (!in_bounds) {
            return;
        }

        const int elem_index = index(oob_coord);
#if defined(__CUDA_ARCH__)
        _atomic_addh2(reinterpret_cast<half2*>(&ptr[elem_index]), bitcast<half2>(value));
#else
        ptr[elem_index] = bitcast<uint>(hadd2(bitcast<half2>(ptr[elem_index]), bitcast<half2>(value)));
#endif
    }

    DEVICE_HOST float get_elem(const IVec<rank()>& coord) const {
        static_assert(A == Access::READ,
                      "TensorView::get_elem is only valid for read-only TensorView");
        constexpr int kPacked = num_packed_elements(T);
        auto resolved = coord;
        if (!resolve_elem_coord(resolved)) {
            return 0.0F;
        }
        const uint packed_value = ptr[index(resolved)];
        return unpack_elem(packed_value, resolved[-1] % kPacked);
    }

    DEVICE_HOST void set_elem(const IVec<rank()>& coord, float value) const {
        static_assert(A == Access::WRITE,
                      "TensorView::set_elem is only valid for write-only TensorView");
        constexpr int kPacked = num_packed_elements(T);
        auto resolved = coord;
        if (!resolve_elem_coord(resolved)) {
            return;
        }
        const int elem_index = index(resolved);
        const uint prior = ptr[elem_index];
        ptr[elem_index] = pack_elem(prior, resolved[-1] % kPacked, value);
    }

private:
    /**
     * Check whether the final-dimension policy permits a vector transfer.
     * @param[in] coord Origin of the vector transfer.
     * @return True when a vector instruction preserves the selected access policy.
     */
    template <class U>
    DEVICE_HOST bool vector_span_in_bounds(const IVec<rank()>& coord) const {
        static_assert(detail::is_bitcopyable_v<U> && sizeof(U) % sizeof(uint) == 0);
        constexpr int kPacked = num_packed_elements(T);
        constexpr int kElements = static_cast<int>(sizeof(U) / sizeof(uint)) * kPacked;
        if constexpr (oob_policies_t::get(Rank - 1) == oob_policy_t::None) {
            if constexpr (A == Access::WRITE) return true;
#if defined(__CUDA_ARCH__)
            // Keep unchecked device loads; host emulation checks the span to handle singleton broadcasts.
            if (extent(-1) != 1) return true;
#endif
        }
        return extent(-1) >= kElements && coord[-1] >= 0
            && coord[-1] / kPacked <= (extent(-1) - kElements) / kPacked;
    }

    /**
     * Apply a vector-lane offset and resolve its element under the view's policies.
     * @param[in,out] coord Element coordinate, replaced with its resolved coordinate when valid.
     * @param[in] offset Nonnegative element offset in the final dimension.
     * @return True when the resolved element can be read; false for masked or unrepresentable coordinates.
     */
    DEVICE_HOST bool resolve_vector_coord(IVec<rank()>& coord, int offset) const {
        const int64_t last = int64_t{coord[-1]} + offset;
        if (last > std::numeric_limits<int>::max()) {
            constexpr auto policy = oob_policies_t::get(Rank - 1);
            if (extent(-1) == 1) coord[-1] = 0;
            else if constexpr (policy == OutOfBoundsPolicyRd::Clamp) coord[-1] = extent(-1) - 1;
            else if constexpr (policy == OutOfBoundsPolicyRd::Mirror) coord[-1] = mirror_index_periodic(last, extent(-1));
            else return false;
        } else {
            coord[-1] = static_cast<int>(last);
        }
        return resolve_elem_coord(coord);
    }

    DEVICE_HOST bool resolve_elem_coord(IVec<rank()>& coord) const {
        bool valid = true;
        static_for<rank()>([&]<int j>() {
            const int len = extent(j);
            constexpr auto policy = oob_policies_t::get(j);
            if constexpr (A == Access::READ) {
                if (len == 1) {
                    coord[j] = 0;
                } else if constexpr (policy == OutOfBoundsPolicyRd::Clamp) {
                    coord[j] = std::max(0, std::min(coord[j], len - 1));
                } else if constexpr (policy == OutOfBoundsPolicyRd::Mirror) {
                    if (coord[j] < 0 || coord[j] >= len) {
                        coord[j] = mirror_index_periodic(coord[j], len);
                    }
                } else if constexpr (policy == OutOfBoundsPolicyRd::Zero) {
                    valid = valid && coord[j] >= 0 && coord[j] < len;
                }
            } else if constexpr (policy == OutOfBoundsPolicyWr::Mask) {
                valid = valid && coord[j] >= 0 && coord[j] < len;
            }
        });
        return valid;
    }

public:

    // Address of the packed word at an (in-bounds) coordinate, the counterpart of TensorViewPacked::word_data: for callers that
    // issue their own access instruction (cache policy, vector width, async copy) at a view coordinate.
    DEVICE_HOST ptr_t word_data(const IVec<rank()>& coord) const { return ptr + index(coord); }

    // ---- ML ChEst extension: dim-0 window and vector access under the view's out-of-bounds policies (access instruction chosen
    // by the caller).  window(start, len): rows [start, start + len) of dim 0 as a view of their own (a sample's rows of a batch
    // tensor): the out-of-bounds policies then act at the window's edges (Clamp = replicate the sample's edge rows)
    /**
     * Select a dimension-zero window with bounds policies applied at its edges.
     * @param[in] start First element for rank one, otherwise first row.
     * @param[in] len Number of elements for rank one, otherwise number of rows.
     * @return A view into the selected window with the same bounds policies.
     * @pre For rank one, len is positive and start and len are multiples of num_packed_elements(T).
     * @throws std::invalid_argument On the CPU, when a rank-one precondition is violated.
     */
    DEVICE_HOST self_t window(size_t start, int len) const {
        self_t v = *this;
        if constexpr (Rank == 1) {
            constexpr int kPacked = num_packed_elements(T);
#if !defined(__CUDA_ARCH__)
            if (start % kPacked != 0 || len <= 0 || len % kPacked != 0) {
                throw std::invalid_argument("rank-one tensor windows require positive length and packed-aligned start/length");
            }
#elif defined(DEBUG)
            assert(start % kPacked == 0 && len > 0 && len % kPacked == 0 &&
                   "rank-one tensor windows require positive length and packed-aligned start/length");
#endif
            v.ptr = ptr + start / kPacked;
        } else {
            size_t stride = size_t(extent(-1) / num_packed_elements(T));
            static_for<1, rank() - 1>([&]<int j>() { stride *= size_t(extent(j)); });
            v.ptr = ptr + start * stride;
        }
        v.dims[0] = len;
        return v;
    }
    // packed-word address of coord after the read policies (Clamp: the clamped coordinate, Mirror: the reflected one, Zero:
    // nullptr), extent-1 dimensions broadcast as in load_from
    DEVICE_HOST ptr_t resolve(const IVec<rank()>& coord) const {
        static_assert(A == Access::READ, "TensorView::resolve is only valid for a read view");
        IVec<rank()> c = coord;
#if defined(__CUDA_ARCH__)   // (device: the same policies as resolve_elem_coord; Clamp as two min / max, which broadcasts extent 1 too)
        bool zero = false;
        static_for<rank()>([&]<int j>() {
            const int len = extent(j);
            constexpr auto policy = oob_policies_t::get(j);
            if (len == 1) { c[j] = 0; return; }   // extent-1 dimensions are always broadcast
            if constexpr (policy == OutOfBoundsPolicyRd::Clamp) {
                c[j] = std::max(std::min(c[j], len - 1), 0);
            } else if constexpr (policy == OutOfBoundsPolicyRd::Mirror) {
                if (c[j] < 0 || c[j] >= len) c[j] = len == 1 ? 0 : mirror_index(c[j], len);
            } else if constexpr (policy == OutOfBoundsPolicyRd::Zero) {
                if (len == 1) c[j] = 0;
                else zero = zero || c[j] < 0 || c[j] >= len;
            }
        });
        return zero ? nullptr : ptr + index(c);
#else
        return resolve_elem_coord(c) ? ptr + index(c) : nullptr;
#endif
    }
    // ld(address) of coord's packed words (sizeof of ld's result: the vector width; ld: plain, read-only path, coherent, async copy);
    // a Zero-policy coordinate outside the view reads a zero value
    template <class Ld>
    DEVICE_HOST auto load_with(const IVec<rank()>& coord, Ld&& ld) const {
        using U = decltype(ld(ptr));
        if (!vector_span_in_bounds<U>(coord)) {
            constexpr int kWords = static_cast<int>(sizeof(U) / sizeof(uint));
            constexpr int kPacked = num_packed_elements(T);
            uint words[kWords]{};
            // Resolve each element, not just the origin: a partial word can straddle a padding edge.
            auto start = coord;
            if constexpr (oob_policies_t::get(Rank - 1) == oob_policy_t::None) {
                start[-1] -= start[-1] % kPacked;
            } else if (start[-1] >= 0 && start[-1] < extent(-1)) {
                start[-1] -= start[-1] % kPacked;
            }
            const bool broadcast_last = extent(-1) == 1;
            if (broadcast_last) start[-1] = 0;
            if constexpr (oob_policies_t::get(Rank - 1) == oob_policy_t::None) {
                static_for<kWords>([&]<int i>() {
                    auto c = start;
                    if (resolve_vector_coord(c, broadcast_last ? 0 : i * kPacked)) words[i] = ptr[index(c)];
                });
            } else {
                constexpr int kBits = 32 / kPacked;
                constexpr uint kMask = 0xFFFFFFFFU >> (32 - kBits);
                static_for<kWords * kPacked>([&]<int i>() {
                    auto c = start;
                    if (resolve_vector_coord(c, broadcast_last ? 0 : i)) {
                        const uint bits = (ptr[index(c)] >> ((c[-1] % kPacked) * kBits)) & kMask;
                        words[i / kPacked] |= bits << ((i % kPacked) * kBits);
                    }
                });
            }
            U value;
            ::memcpy(&value, words, sizeof(U));
            return value;
        }
        constexpr bool kAnyZero = [] {
            bool z = false;
            for (int j = 0; j < Rank; ++j) z = z || oob_policies_t::get(j) == OutOfBoundsPolicyRd::Zero;
            return z;
        }();
        if constexpr (kAnyZero) {
            const ptr_t p = resolve(coord);
            return p ? ld(p) : U{};
        } else {
            return ld(resolve(coord));
        }
    }
    // U at coord's packed words through a plain load / store; the store applies the write policies (Mask: skipped outside).
    // Vector instructions require U-aligned addresses. Stores require exclusive ownership of each packed word
    // and a packed-word-aligned origin whenever the final coordinate is out of bounds; boundary stores never split word ownership.
    template <class U>
    DEVICE_HOST U load_vec(const IVec<rank()>& coord) const {
        return load_with(coord, [](ptr_t p) {
            static_assert(detail::is_bitcopyable_v<U>);
#if defined(__CUDA_ARCH__)   // (device: one vector load; the view's packed words are aligned for U)
            return *static_cast<const U*>(static_cast<const void*>(p));
#else
            U value;
            ::memcpy(&value, p, sizeof(U));
            return value;
#endif
        });
    }
    template <class U>
    DEVICE_HOST void store_vec(const IVec<rank()>& coord, U value) const {
        static_assert(A == Access::WRITE, "TensorView::store_vec is only valid for a write view");
        static_assert(detail::is_bitcopyable_v<U>);
        if (!vector_span_in_bounds<U>(coord)) {
            constexpr int kWords = static_cast<int>(sizeof(U) / sizeof(uint));
            constexpr int kPacked = num_packed_elements(T);
            uint words[kWords];
            ::memcpy(words, &value, sizeof(U));
            auto start = coord;
            if (start[-1] >= 0 && start[-1] < extent(-1)) start[-1] -= start[-1] % kPacked;
            // Validated extents contain whole words: mask and store each owned word once, without read/modify/write.
            static_for<kWords>([&]<int i>() {
                auto c = start;
                const int64_t last = int64_t{start[-1]} + i * kPacked;
                if (last <= std::numeric_limits<int>::max()) {
                    c[-1] = static_cast<int>(last);
                    store_to(c, words[i]);
                }
            });
            return;
        }
#if defined(__CUDA_ARCH__)   // (device: one vector store; the view's packed words are aligned for U)
        bool in_bounds = true;
        static_for<rank()>([&]<int j>() {
            constexpr auto policy = oob_policies_t::get(j);
            if constexpr (policy != OutOfBoundsPolicyWr::None) in_bounds = in_bounds && coord[j] >= 0 && coord[j] < extent(j);
        });
        if (in_bounds) *static_cast<U*>(static_cast<void*>(ptr + index(coord))) = value;
#else
        auto resolved = coord;
        if (resolve_elem_coord(resolved)) ::memcpy(ptr + index(resolved), &value, sizeof(U));
#endif
    }

    // todo: handle out of bounds access
    DEVICE_HOST int index(const IVec<rank()>& coord) const {
        int result = coord[-1] / num_packed_elements(T);
        int stride = extent(-1) / num_packed_elements(T);
        static_for<rank() - 2, -1, -1>([&]<int j>() {
            result += stride * coord[j];
            stride *= extent(j);
        });
        return result;
    }

    // Constructor accepting exactly N dimensions
    DEVICE_HOST inline TensorView(ptr_t ptr, const IVec<Rank>& dims) : dims{dims} {
        detail::validate_tensor_shape(dims, num_packed_elements(T));
        this->ptr = ptr;
    }

    // Default constructor (for internal use)
    inline TensorView() = default;

    template <int... Extents>
    DEVICE_HOST auto slice(const IVec<Rank>& offsets = {}) {
        static_assert(sizeof...(Extents) == Rank,
                      "Extents must match tensor rank");
        return ViewSlice<Layout<Extents...>, self_t>{*this, offsets};
    }

    // Mirror padding helper: reflect index into [0, len-1], any idx (device: the single reflection, |idx| or 2 len - 2 - idx,
    // within one extent of the edges, the kernels' padding; the periodic form beyond)
    DEVICE_HOST static inline int mirror_index(int idx, int len) {
#if defined(__CUDA_ARCH__)
        if (idx >= 1 - len && idx <= 2 * len - 2) return std::min(std::abs(idx), int(2 * len) - idx - 2);
        return mirror_index_periodic(idx, len);
#else
        return mirror_index_periodic(idx, len);
#endif
    }
    DEVICE_HOST static inline int mirror_index_periodic(int64_t idx, int len) {
        if (len == 1) return 0;
        const int64_t period = 2 * (int64_t{len} - 1);
        int64_t reflected = int64_t{idx} % period;
        if (reflected < 0) reflected += period;
        return static_cast<int>(reflected < len ? reflected : period - reflected);
    }
};

// ML ChEst extension: load forms for TensorView::load_with (U = the vector type read at the packed-word address)
namespace view_ld {
template <class U>
struct Plain {
    DEVICE_HOST U operator()(const uint* p) const {
        static_assert(detail::is_bitcopyable_v<U>);
#if defined(__CUDA_ARCH__)   // (device: one vector load; the view's packed words are aligned for U)
        return *static_cast<const U*>(static_cast<const void*>(p));
#else
        U value;
        ::memcpy(&value, p, sizeof(U));
        return value;
#endif
    }
};
template <class U>
struct ReadOnly {   // ld.global.nc: data no kernel writes while the reader runs (parameters, inputs two launches old)
    DEVICE_HOST U operator()(const uint* p) const {
#if defined(__CUDA_ARCH__)   // (one vector ld.global.nc; the view's packed words are aligned for U)
        return __ldg(static_cast<const U*>(static_cast<const void*>(p)));
#else
        return Plain<U>{}(p);
#endif
    }
};
}  // namespace view_ld

template <typename PTR_T, int Rank>
using DefaultOOBFromPtr = std::conditional_t<std::is_const_v<PTR_T>,
                          typename DefaultOutOfBoundsPoliciesRd<Rank>::type,
                          typename DefaultOutOfBoundsPoliciesWr<Rank>::type>;

template <typename PTR_T, int Rank, typename OOB = DefaultOOBFromPtr<PTR_T, Rank>>
DEVICE_HOST auto make_tensor_view(PTR_T *ptr, const IVec<Rank>& dims) requires 
requires(PTR_T* p) {std::remove_cv_t<PTR_T>::dtype;}
{
    using data_ptr_t = std::conditional_t<std::is_const_v<PTR_T>, const uint *, uint *>;
    constexpr auto access = std::is_const_v<PTR_T> ? Access::READ : Access::WRITE;
    constexpr auto dtype  = std::remove_cv_t<PTR_T>::dtype;
    return TensorView<dtype, Rank, access, OOB>(static_cast<data_ptr_t>(&ptr->data), dims);
}


template <DType T, int Rank, typename OOB = typename DefaultOutOfBoundsPoliciesRd<Rank>::type>
using TensorViewRd = TensorView<T, Rank, Access::READ, OOB>;

template <int Rank, typename OOB = typename DefaultOutOfBoundsPoliciesRd<Rank>::type>
using HTensorViewRd = TensorViewRd<DType::F16, Rank, OOB>;

template <DType T, int Rank, typename OOB = typename DefaultOutOfBoundsPoliciesWr<Rank>::type>
using TensorViewWr = TensorView<T, Rank, Access::WRITE, OOB>;

template <int Rank, typename OOB = typename DefaultOutOfBoundsPoliciesWr<Rank>::type>
using HTensorViewWr = TensorViewWr<DType::F16, Rank, OOB>;



// Templated TensorView for N dimensions with a configurable native packed-byte width.
template <DType T, uint PackedBytes, int Rank, Access A, typename OOBPolicies>
struct TensorViewPacked {
    static_assert(Rank > 0, "Rank must be at least 1");
    static_assert(PackedBytes > 0,
                  "TensorViewPacked packed byte count must be positive");
    static_assert(PackedBytes % sizeof(uint) == 0,
                  "TensorViewPacked packed byte count must be divisible by word size");
    static constexpr int kNativeStride = num_packed_elements(T) * static_cast<int>(PackedBytes / sizeof(uint));
    static_assert(OOBPolicies::rank() == Rank - 1,
                  "TensorViewPacked OOB policies must be specified for leading Rank-1 dimensions");

    using ptr_t = std::conditional_t<A == Access::READ, const uint *, uint *>;

    ptr_t ptr = nullptr;
    IVec<Rank> dims{};

private:
    template <int... Extents, int... Is>
    DEVICE_HOST auto slice_impl(const IVec<Rank>& offsets, std::integer_sequence<int, Is...>) {
        constexpr IVec<Rank> all_extents = {Extents...};
        constexpr auto layout = Layout<all_extents[Rank - 1] / kNativeStride, all_extents[Is]..., kNativeStride>()
                                .template permute<(Is + 1)..., 0, Rank>()
                                .template flatten<-2>();

        const auto native_view = make_native_view(std::integer_sequence<int, Is...>{});
        const auto native_offsets = native_coord_impl(offsets, std::integer_sequence<int, Is...>{});
        return ViewSlice<decltype(layout), decltype(native_view)>{native_view, native_offsets};
    }

    template <int... Is>
    DEVICE_HOST static IVec<Rank + 1> native_extents_impl(
        const IVec<Rank>& dims, std::integer_sequence<int, Is...>) {
        return {dims[Rank - 1] / kNativeStride, dims[Is]..., kNativeStride};
    }

    template <int... Is>
    DEVICE_HOST static IVec<Rank + 1> native_coord_impl(
        const IVec<Rank>& coord, std::integer_sequence<int, Is...>) {
        return {coord[Rank - 1] / kNativeStride, coord[Is]..., coord[Rank - 1] % kNativeStride};
    }

    template <int... Is>
    DEVICE_HOST auto make_native_view(std::integer_sequence<int, Is...>) const {
        const IVec<Rank + 1> native_extents = native_extents_impl(dims, std::integer_sequence<int, Is...>{});
        if constexpr (A == Access::READ) {
            using NativeOOB = OOBRd<OutOfBoundsPolicyRd::None, OOBPolicies::get(Is)..., OutOfBoundsPolicyRd::None>;
            return TensorView<T, Rank + 1, A, NativeOOB>{ptr, native_extents};
        } else {
            using NativeOOB = OOBWr<OutOfBoundsPolicyWr::None, OOBPolicies::get(Is)..., OutOfBoundsPolicyWr::None>;
            return TensorView<T, Rank + 1, A, NativeOOB>{ptr, native_extents};
        }
    }

public:

    static constexpr int rank() { return Rank; }
    static constexpr Access access() { return A; }
    DEVICE_HOST int extent(int i) const { return dims[i]; }
    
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


    DEVICE_HOST inline TensorViewPacked(ptr_t ptr, const IVec<Rank>& dims) : ptr{ptr}, dims{dims} {
        detail::validate_tensor_shape(dims, kNativeStride);
    }

    DEVICE_HOST float get_elem(const IVec<Rank>& coord) const {
        static_assert(A == Access::READ,
                      "TensorViewPacked::get_elem is only valid for read-only TensorViewPacked");
        if (coord[Rank - 1] < 0 || coord[Rank - 1] >= dims[Rank - 1]) {
            return 0.0F;
        }
        constexpr auto kLeadingDims = std::make_integer_sequence<int, Rank - 1>{};
        const auto native_view = make_native_view(kLeadingDims);
        const auto native_coord = native_coord_impl(coord, kLeadingDims);
        return native_view.get_elem(native_coord);
    }

    // Native packed-word access for packed public activation ABI.  This is a
    // core view transform, not a raw-pointer escape hatch: the native view
    // retains the layout, alignment and OOB policy of this TensorViewPacked.
    // FP16 callers provide an even final coordinate and receive/store half2.
    DEVICE_HOST uint load_from(const IVec<Rank>& coord) const {
        static_assert(A == Access::READ,
                      "TensorViewPacked::load_from requires a read view");
        constexpr auto kLeadingDims = std::make_integer_sequence<int, Rank - 1>{};
        const auto native_view = make_native_view(kLeadingDims);
        const auto native_coord = native_coord_impl(coord, kLeadingDims);
        return native_view.load_from(native_coord);
    }

    // Resolve an aligned logical coordinate to the native packed word while
    // retaining this view's layout and out-of-bounds policy.  It is the
    // public counterpart needed by the core's cooperative async-copy primitive.
    DEVICE_HOST ptr_t word_data(const IVec<Rank>& coord) const {
        constexpr auto kLeadingDims = std::make_integer_sequence<int, Rank - 1>{};
        const auto native_view = make_native_view(kLeadingDims);
        const auto native_coord = native_coord_impl(coord, kLeadingDims);
        return native_view.ptr + native_view.index(native_coord);
    }

    DEVICE_HOST void set_elem(const IVec<Rank>& coord, float value) const {
        static_assert(A == Access::WRITE,
                      "TensorViewPacked::set_elem is only valid for write-only TensorViewPacked");
        if (coord[Rank - 1] < 0 || coord[Rank - 1] >= dims[Rank - 1]) {
            return;
        }
        constexpr auto kLeadingDims = std::make_integer_sequence<int, Rank - 1>{};
        const auto native_view = make_native_view(kLeadingDims);
        const auto native_coord = native_coord_impl(coord, kLeadingDims);
        native_view.set_elem(native_coord, value);
    }

    DEVICE_HOST void store_to(const IVec<Rank>& coord, uint value) const {
        static_assert(A == Access::WRITE,
                      "TensorViewPacked::store_to requires a write view");
        constexpr auto kLeadingDims = std::make_integer_sequence<int, Rank - 1>{};
        const auto native_view = make_native_view(kLeadingDims);
        const auto native_coord = native_coord_impl(coord, kLeadingDims);
        native_view.store_to(native_coord, value);
    }

    template <int... Extents>
    DEVICE_HOST auto slice(const IVec<Rank>& offsets) {
        static_assert(sizeof...(Extents) == Rank,
                      "Extents must match leading tensor dimensions (Rank)");
        constexpr IVec<Rank> all_extents = {Extents...};
        static_assert(all_extents[Rank - 1] % kNativeStride == 0,
                      "TensorViewPacked slice channel extent must be divisible by native packing stride");
        return slice_impl<Extents...>(offsets, std::make_integer_sequence<int, Rank - 1>{});
    }
};

template <DType T, int Rank, Access A, typename OOBPolicies>
using TensorViewPacked16B = TensorViewPacked<T, 16, Rank, A, OOBPolicies>;

template <DType T, int Rank, Access A, typename OOBPolicies>
using TensorViewPacked32B = TensorViewPacked<T, 32, Rank, A, OOBPolicies>;

template <DType T, int Rank,
          typename OOB = typename DefaultOutOfBoundsPoliciesRd<Rank - 1>::type>
using TensorViewPacked16BRd = TensorViewPacked16B<T, Rank, Access::READ, OOB>;

template <DType T, int Rank,
          typename OOB = typename DefaultOutOfBoundsPoliciesWr<Rank - 1>::type>
using TensorViewPacked16BWr = TensorViewPacked16B<T, Rank, Access::WRITE, OOB>;

template <int Rank,
          typename OOB = typename DefaultOutOfBoundsPoliciesRd<Rank - 1>::type>
using HTensorViewPacked16BRd = TensorViewPacked16BRd<DType::F16, Rank, OOB>;

template <int Rank,
          typename OOB = typename DefaultOutOfBoundsPoliciesWr<Rank - 1>::type>
using HTensorViewPacked16BWr = TensorViewPacked16BWr<DType::F16, Rank, OOB>;

} // namespace mlbased_core

#endif // CUPHY_ML_CHEST_MODEL_CORE_TENSOR_VIEW_HPP
