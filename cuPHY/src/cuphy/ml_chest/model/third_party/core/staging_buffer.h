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

#ifndef CUPHY_ML_CHEST_MODEL_CORE_STAGING_BUFFER_H
#define CUPHY_ML_CHEST_MODEL_CORE_STAGING_BUFFER_H

#include "native_view.hpp"
#include "tensor_view.hpp"
#include "cuda_driver.hpp"

#include <cassert>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace mlbased_core {

namespace detail {

template <typename T>
inline std::shared_ptr<T> make_shared_host_values(size_t count) {
    return {count > 0 ? new T[count]() : nullptr, std::default_delete<T[]>{}};
}

struct CudaRawDeleter {
    template <typename T>
    void operator()(T* ptr) const noexcept {
        if (ptr != nullptr) {
            (void)mlc::device_free(ptr);
        }
    }
};

// Init-only transfers remain synchronous to callers, on an explicit nonblocking stream.
template <typename Transfer>
inline cudaError_t staging_transfer(Transfer&& transfer) {
    CUstream stream{};
    CUresult result = cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING);
    if (result != CUDA_SUCCESS) return mlc::to_runtime(result);
    CUstreamAttrValue attributes{};
    attributes.syncPolicy = CU_SYNC_POLICY_SPIN;
    result = cuStreamSetAttribute(stream, CU_STREAM_ATTRIBUTE_SYNCHRONIZATION_POLICY, &attributes);
    if (result == CUDA_SUCCESS) result = transfer(stream);
    if (result == CUDA_SUCCESS) result = cuStreamSynchronize(stream);
    const CUresult destroy_result = cuStreamDestroy(stream);
    return mlc::to_runtime(result == CUDA_SUCCESS ? destroy_result : result);
}

template <int Rank>
inline size_t num_elements(const IVec<Rank>& dims) {
    size_t total = 1;
    for (int i = 0; i < Rank; ++i) {
        assert(dims[i] > 0 && "staging buffer dimensions must be positive");
        total *= static_cast<size_t>(dims[i]);
    }
    return total;
}

inline size_t num_elements(const std::vector<int>& dims) {
    size_t total = 1;
    for (int dim : dims) {
        assert(dim > 0 && "staging buffer dimensions must be positive");
        total *= static_cast<size_t>(dim);
    }
    return total;
}

inline size_t packed_word_count(DType type, size_t elements) {
    const size_t packed = static_cast<size_t>(num_packed_elements(type));
    assert((elements % packed) == 0 && "staging buffer element count must align with packed storage");
    return elements / packed;
}

template <int Rank>
inline size_t packed_word_count(DType type, const IVec<Rank>& dims) {
    validate_tensor_shape(dims, num_packed_elements(type));
    return packed_word_count(type, num_elements(dims));
}

template <int Rank>
inline IVec<Rank> to_ivec(const std::vector<int>& dims) {
    if (!std::cmp_equal(dims.size(), Rank)) {
        throw std::invalid_argument("staging buffer rank mismatch");
    }
    IVec<Rank> out{};
    for (int i = 0; i < Rank; ++i) {
        out[i] = dims[i];
    }
    return out;
}

template <int Rank>
inline void assert_same_num_elements(const std::vector<int>& dims, const IVec<Rank>& view_dims) {
    assert(num_elements(dims) == num_elements(view_dims) &&
           "staging buffer alternate view dims must preserve the number of elements");
}

} // namespace detail

template <typename T>
class StagingBuffer final {
    static_assert(std::is_trivially_copyable_v<T>,
                  "StagingBuffer<T> requires trivially copyable T for raw CUDA memcpy semantics");

public:
    using value_type = T;

    explicit StagingBuffer(size_t count_in)
        : host_storage_(detail::make_shared_host_values<value_type>(count_in)), count_(count_in) {}

    [[nodiscard]] size_t size() const noexcept { return count_; }

    [[nodiscard]] size_t size_bytes() const noexcept { return count_ * sizeof(value_type); }

    [[nodiscard]] const value_type* data_host() const noexcept { return host_storage_.get(); }

    [[nodiscard]] value_type* data_host() noexcept { return host_storage_.get(); }

    [[nodiscard]] const value_type* data_device() const noexcept { return device_storage_.get(); }

    [[nodiscard]] value_type* data_device() noexcept { return device_storage_.get(); }

    /**
     * @brief Drop this buffer's ownership and leave it empty without allocating.
     * @note Copies retain shared ownership of the original storage. Views require
     * a surviving owner; finish pending transfers and GPU work before resetting
     * the last owner. Call without concurrent access to this buffer.
     */
    void reset() noexcept {
        host_storage_.reset();
        device_storage_.reset();
        count_ = 0;
    }

    cudaError_t allocate_device() {
        if (device_storage_) {
            return cudaSuccess;
        }

        value_type* raw = nullptr;
        if (size_bytes() > 0) {
            const CUresult err = mlc::device_alloc(&raw, size_bytes());
            if (err != CUDA_SUCCESS) {
                return mlc::to_runtime(err);
            }
        }

        device_storage_ = std::shared_ptr<value_type>(raw, detail::CudaRawDeleter{});
        return cudaSuccess;
    }

    cudaError_t copy_host_to_device() {
        const cudaError_t alloc_err = allocate_device();
        if (alloc_err != cudaSuccess || size_bytes() == 0) {
            return alloc_err;
        }
        return detail::staging_transfer([&](CUstream stream) {
            return cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(data_device()), data_host(), size_bytes(), stream);
        });
    }

    /**
     * @brief Upload host values and wait for completion on the caller's stream.
     * @param[in] stream Explicit caller-owned CUDA stream; default streams are rejected.
     * @return CUDA status from allocation, transfer, or stream synchronization.
     */
    cudaError_t copy_host_to_device(CUstream stream) {
        if (!mlc::explicit_stream(stream)) return cudaErrorInvalidValue;
        const cudaError_t alloc_err = allocate_device();
        if (alloc_err != cudaSuccess || size_bytes() == 0) return alloc_err;
        const CUresult result = cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(data_device()),
                                                 data_host(), size_bytes(), stream);
        return mlc::to_runtime(result == CUDA_SUCCESS ? cuStreamSynchronize(stream) : result);
    }

    cudaError_t copy_device_to_host() {
        if (size_bytes() == 0) {
            return cudaSuccess;
        }
        if (!device_storage_) {
            return cudaErrorInvalidDevicePointer;
        }
        return detail::staging_transfer([&](CUstream stream) {
            return cuMemcpyDtoHAsync(data_host(), reinterpret_cast<CUdeviceptr>(data_device()), size_bytes(), stream);
        });
    }

    cudaError_t memset_device(int byte_value) {
        const cudaError_t alloc_err = allocate_device();
        if (alloc_err != cudaSuccess || size_bytes() == 0) {
            return alloc_err;
        }
        return detail::staging_transfer([&](CUstream stream) {
            return cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(data_device()),
                                  static_cast<unsigned char>(byte_value), size_bytes(), stream);
        });
    }

private:
    std::shared_ptr<value_type> host_storage_{};
    std::shared_ptr<value_type> device_storage_{};
    size_t count_{};
};

template <DType T, auto... Params>
struct TensorStagingBuffer;

template <DType T>
struct TensorStagingBuffer<T> {
    static constexpr DType Type = T;
    using word_type = uint;

    std::vector<int> dims{};
    StagingBuffer<word_type> storage;

    template <typename... Dims>
        requires(sizeof...(Dims) > 0 && (std::is_convertible_v<Dims, int> && ...))
    explicit TensorStagingBuffer(Dims... dims_in)
        : TensorStagingBuffer(IVec<sizeof...(Dims)>{static_cast<int>(dims_in)...}) {}

    template <int Rank>
    explicit TensorStagingBuffer(const IVec<Rank>& dims_in)
        : dims(Rank),
          storage(detail::packed_word_count(T, dims_in)) {
        for (int i = 0; i < Rank; ++i) {
            dims[i] = dims_in[i];
        }
    }

    size_t size_words() const { return storage.size(); }

    size_t size_bytes() const { return storage.size_bytes(); }

    int rank() const { return static_cast<int>(dims.size()); }

    const word_type* data_host() const { return storage.data_host(); }

    word_type* data_host() { return storage.data_host(); }

    const word_type* data_device() const { return storage.data_device(); }

    word_type* data_device() { return storage.data_device(); }

    cudaError_t allocate_device() { return storage.allocate_device(); }

    cudaError_t copy_host_to_device() { return storage.copy_host_to_device(); }

    cudaError_t copy_host_to_device(CUstream stream) { return storage.copy_host_to_device(stream); }

    cudaError_t copy_device_to_host() { return storage.copy_device_to_host(); }

    cudaError_t memset_device(int byte_value) { return storage.memset_device(byte_value); }

    template <int Rank, typename OOB = typename DefaultOutOfBoundsPoliciesRd<Rank>::type>
    auto get_tensor_view_rd() const {
        return get_tensor_view_rd<Rank, OOB>(detail::to_ivec<Rank>(dims));
    }

    template <int Rank, typename OOB = typename DefaultOutOfBoundsPoliciesRd<Rank>::type>
    auto get_tensor_view_rd(const IVec<Rank>& view_dims) const {
        detail::assert_same_num_elements(dims, view_dims);
        return TensorViewRd<T, Rank, OOB>(data_host(), view_dims);
    }

    template <int Rank, typename OOB = typename DefaultOutOfBoundsPoliciesWr<Rank>::type>
    auto get_tensor_view_wr() {
        return get_tensor_view_wr<Rank, OOB>(detail::to_ivec<Rank>(dims));
    }

    template <int Rank, typename OOB = typename DefaultOutOfBoundsPoliciesWr<Rank>::type>
    auto get_tensor_view_wr(const IVec<Rank>& view_dims) {
        detail::assert_same_num_elements(dims, view_dims);
        return TensorViewWr<T, Rank, OOB>(data_host(), view_dims);
    }

    template <int Rank,
              MatrixLayout L = MatrixLayout::A,
              InterleaveAxis IA = default_interleave_axis_v<L>,
              typename OOB = typename DefaultOutOfBoundsPoliciesRd<Rank>::type>
    auto get_mma_aligned_view_rd() const {
        return get_mma_aligned_view_rd<Rank, L, IA, OOB>(detail::to_ivec<Rank>(dims));
    }

    template <int Rank,
              MatrixLayout L = MatrixLayout::A,
              InterleaveAxis IA = default_interleave_axis_v<L>,
              typename OOB = typename DefaultOutOfBoundsPoliciesRd<Rank>::type>
    auto get_mma_aligned_view_rd(const IVec<Rank>& view_dims) const {
        detail::assert_same_num_elements(dims, view_dims);
        return MMAAlignedViewRd<T, L, Rank, OOB, IA>(data_host(), view_dims);
    }

    template <int Rank,
              MatrixLayout L = MatrixLayout::A,
              InterleaveAxis IA = default_interleave_axis_v<L>,
              typename OOB = typename DefaultOutOfBoundsPoliciesWr<Rank>::type>
    auto get_mma_aligned_view_wr() {
        return get_mma_aligned_view_wr<Rank, L, IA, OOB>(detail::to_ivec<Rank>(dims));
    }

    template <int Rank,
              MatrixLayout L = MatrixLayout::A,
              InterleaveAxis IA = default_interleave_axis_v<L>,
              typename OOB = typename DefaultOutOfBoundsPoliciesWr<Rank>::type>
    auto get_mma_aligned_view_wr(const IVec<Rank>& view_dims) {
        detail::assert_same_num_elements(dims, view_dims);
        return MMAAlignedViewWr<T, L, Rank, OOB, IA>(data_host(), view_dims);
    }
};

template <DType T, MatrixLayout L, int... Extents>
struct TensorStagingBuffer<T, L, Extents...> {
    static constexpr DType Type = T;
    using word_type = uint;
    using param_view_rd_t = ParamView<T, L, Access::READ, Extents...>;
    using param_view_wr_t = ParamView<T, L, Access::WRITE, Extents...>;

    StagingBuffer<word_type> storage;

    TensorStagingBuffer() : storage(size_words()) {}

    static constexpr int rank() { return sizeof...(Extents); }

    static constexpr size_t size_bytes() { return param_view_rd_t::size(); }

    static constexpr size_t size_words() { return size_bytes() / sizeof(word_type); }

    const word_type* data_host() const { return storage.data_host(); }

    word_type* data_host() { return storage.data_host(); }

    const word_type* data_device() const { return storage.data_device(); }

    word_type* data_device() { return storage.data_device(); }

    cudaError_t allocate_device() { return storage.allocate_device(); }

    cudaError_t copy_host_to_device() { return storage.copy_host_to_device(); }

    cudaError_t copy_host_to_device(CUstream stream) { return storage.copy_host_to_device(stream); }

    cudaError_t copy_device_to_host() { return storage.copy_device_to_host(); }

    cudaError_t memset_device(int byte_value) { return storage.memset_device(byte_value); }

    auto get_param_view_rd() const { return param_view_rd_t(data_host()); }

    auto get_param_view_wr() { return param_view_wr_t(data_host()); }
};

} // namespace mlbased_core

#endif // CUPHY_ML_CHEST_MODEL_CORE_STAGING_BUFFER_H
