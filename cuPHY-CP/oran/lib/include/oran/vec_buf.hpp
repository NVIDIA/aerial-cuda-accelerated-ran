/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#ifndef AERIAL_ORAN_VEC_BUF_HPP
#define AERIAL_ORAN_VEC_BUF_HPP

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <system_error>
#include <vector>

#include "oran/oran_export.hpp"

namespace aerial::oran {

/**
 * Simple memory buffer implementation using std::vector
 */
class ORAN_EXPORT VecBuf final {
private:
    std::vector<std::uint8_t> buffer_;
    std::size_t data_size_{};
    bool timestamp_flag_{};
    std::uint64_t timestamp_{};

public:
    /**
     * Construct buffer with specified capacity
     * @param[in] capacity Buffer capacity in bytes
     */
    explicit VecBuf(std::size_t capacity) : buffer_(capacity) {}

    /// @return Pointer to buffer data
    [[nodiscard]] std::uint8_t *data() { return buffer_.data(); }

    /// @return Pointer to buffer data (const)
    [[nodiscard]] const std::uint8_t *data() const { return buffer_.data(); }

    /// @return Buffer capacity in bytes
    [[nodiscard]] std::size_t capacity() const { return buffer_.size(); }

    /// @return Current data size in bytes
    [[nodiscard]] std::size_t size() const { return data_size_; }

    /// @param[in] new_size New data size in bytes (clamped to capacity)
    void set_size(std::size_t new_size) {
        if (new_size <= capacity()) {
            data_size_ = new_size;
        }
    }

    /// VecBuf copies chained segments inline via attach_external/attach_padding,
    /// so the total size is the single source of truth. The head/total split
    /// exists only to match the CPlaneBuffer concept's MBuf semantics.
    /// @param[in] head_size  Inline bytes in the head segment (ignored — VecBuf
    ///                       doesn't distinguish head from chain)
    /// @param[in] total_size Total data size in bytes (clamped to capacity)
    void set_chained_size([[maybe_unused]] std::size_t head_size, std::size_t total_size) {
        set_size(total_size);
    }

    /// @param[in] timestamp Timestamp value to store
    void set_timestamp(const std::uint64_t timestamp) {
        timestamp_ = timestamp;
        timestamp_flag_ = true;
    }

    /// Clear all dynamic flags
    void clear_flags() { timestamp_flag_ = false; }

    /**
     * Get timestamp flag (for testing)
     * @return True if timestamp flag is set
     */
    [[nodiscard]] bool has_timestamp() const { return timestamp_flag_; }

    /**
     * Get timestamp value (for testing)
     * @return Timestamp value
     */
    [[nodiscard]] std::uint64_t get_timestamp() const { return timestamp_; }

    /// Attach external data region (test shim: copies data inline, no zero-copy).
    /// @param[in] ptr Pointer to external data
    /// @param[in] len Length of external data in bytes
    /// @return Success, or std::errc::no_buffer_space if the data would overflow.
    [[nodiscard]] std::error_code attach_external(const void *ptr, std::size_t len) {
        if (len == 0 || ptr == nullptr) {
            return {};
        }
        if (data_size_ + len > buffer_.size()) {
            return std::make_error_code(std::errc::no_buffer_space);
        }
        auto dst = std::span{buffer_}.subspan(data_size_, len);
        std::memcpy(dst.data(), ptr, len);
        data_size_ += len;
        return {};
    }

    /// Attach external data with a caller-provided IOVA. VecBuf is a test
    /// buffer and copies data inline, so the IOVA is intentionally ignored.
    /// @param[in] ptr Pointer to external data
    /// @param[in] len Length of external data in bytes
    /// @param[in] iova Caller-provided IOVA, ignored by VecBuf
    /// @return Success, or std::errc::no_buffer_space if the data would overflow.
    [[nodiscard]] std::error_code
    attach_external_iova(const void *ptr, std::size_t len, [[maybe_unused]] std::uint64_t iova) {
        return attach_external(ptr, len);
    }

    /// Attach zero-filled padding.
    /// @param[in] len Number of padding bytes to append
    /// @return Success, or std::errc::no_buffer_space if the padding would overflow.
    [[nodiscard]] std::error_code attach_padding(std::size_t len) {
        if (len == 0) {
            return {};
        }
        if (data_size_ + len > buffer_.size()) {
            return std::make_error_code(std::errc::no_buffer_space);
        }
        auto dst = std::span{buffer_}.subspan(data_size_, len);
        std::memset(dst.data(), 0, len);
        data_size_ += len;
        return {};
    }
};

} // namespace aerial::oran

#endif // AERIAL_ORAN_VEC_BUF_HPP
