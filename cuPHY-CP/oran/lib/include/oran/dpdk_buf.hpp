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

#ifndef AERIAL_ORAN_DPDK_BUF_HPP
#define AERIAL_ORAN_DPDK_BUF_HPP

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <system_error>

#include <fmt/format.h>
#include <gsl-lite/gsl-lite.hpp>

#include "oran/oran_export.hpp"

// Forward declaration
struct rte_mbuf;

namespace aerial::oran {

/// Worst-case chain mbufs per C-plane packet for the current ext11 serializer.
///
/// Today the DL chaining path emits at most one chained ext11 fragment per
/// packet, and that fragment consumes:
/// - one chained mbuf for the attached bundle/exponent bytes
/// - one additional chained mbuf only if 4-byte tail padding is needed
///
/// That gives a current upper bound of 2. If the serializer ever allows more
/// than one chained ext11 fragment per packet, or adds another chained payload
/// type, this constant must be revisited.
inline constexpr std::size_t MAX_CHAIN_MBUFS_PER_PACKET = 2;

/**
 * DPDK mbuf buffer implementation
 *
 * Wraps an rte_mbuf for use with ORAN packet preparation functions.
 * All methods are non-virtual to enable inlining and avoid vtable dispatch.
 */
class ORAN_EXPORT MBuf final {
private:
    rte_mbuf *mbuf_{};

    rte_mbuf **chain_pool_{};              //!< Pre-allocated chain mbufs for ext11 BFW chaining
    std::size_t chain_pool_idx_{};         //!< Next available chain mbuf index
    std::size_t chain_pool_size_{};        //!< Total chain pool size
    std::size_t *shared_chain_pool_idx_{}; //!< Optional non-owning shared pool cursor

    // Static DPDK timestamp configuration (initialized once, shared by all
    // instances)
    inline static std::optional<std::int32_t> timestamp_offset;
    inline static std::uint64_t timestamp_mask;

    /**
     * Check if index is within bounds
     * @param[in] index Element index
     * @throws std::out_of_range if index >= size()
     */
    void check_bounds(const std::size_t index) const {
        const std::size_t buffer_size = size();
        if (index >= buffer_size) {
            throw std::out_of_range(
                    fmt::format("MBuf::at: index {} out of range (size: {})", index, buffer_size));
        }
    }

public:
    /**
     * Register DPDK TX timestamp dynfield/dynflag and cache offset/mask.
     *
     * Call once after EAL (and typically after FH NIC setup) on the control
     * thread, before any worker constructs `MBuf`. Idempotent. The constructor
     * also calls this as a safety net for tests that wrap an mbuf with no
     * explicit init.
     */
    static void initialize_timestamp_offsets();

    /**
     * Construct buffer wrapping an rte_mbuf
     * @param[in] mbuf DPDK mbuf pointer
     */
    explicit MBuf(rte_mbuf *mbuf);

    /// @return Pointer to buffer data
    [[nodiscard]] std::uint8_t *data() noexcept;
    /// @return Pointer to buffer data (const)
    [[nodiscard]] const std::uint8_t *data() const noexcept;
    /// @return Buffer capacity in bytes
    [[nodiscard]] std::size_t capacity() const noexcept;
    /// @return Current data size in bytes
    [[nodiscard]] std::size_t size() const noexcept;

    /**
     * Set buffer size for an unchained (single-segment) packet.
     *
     * Sets both `data_len` and `pkt_len` on the head mbuf to `new_size`. If
     * this mbuf has chained tail segments, use `set_chained_size` instead —
     * otherwise the head's `data_len` is inflated by the chain bytes and
     * TX may emit uninitialized head tailroom.
     *
     * @param[in] new_size New data size in bytes (head segment only)
     * @pre new_size <= capacity()
     * @pre new_size <= 65535
     */
    void set_size(std::size_t new_size);

    /**
     * Set head and total size for a chained packet.
     *
     * `data_len` is the byte count of the head segment only; `pkt_len` is the
     * sum across all chained segments. Single-segment callers should use
     * `set_size` instead.
     *
     * @param[in] head_size  Inline bytes in the head segment (head data_len)
     * @param[in] total_size Total bytes across head + chained tails (pkt_len)
     * @pre head_size <= capacity()
     * @pre total_size >= head_size
     * @pre total_size <= UINT32_MAX
     */
    void set_chained_size(std::size_t head_size, std::size_t total_size);
    /// @param[in] timestamp Timestamp value to set on the mbuf
    void set_timestamp(std::uint64_t timestamp) noexcept;
    /// Clear dynamic flags on the mbuf
    void clear_flags() noexcept;

    /**
     * Get underlying mbuf pointer
     * @return DPDK mbuf pointer
     */
    [[nodiscard]] rte_mbuf *get_mbuf() const { return mbuf_; }

    /**
     * Access element with bounds checking
     * @param[in] index Element index
     * @return Reference to element at specified index
     * @throws std::out_of_range if index >= size()
     */
    [[nodiscard]] std::uint8_t &at(const std::size_t index) {
        check_bounds(index);
        // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
        return data()[index];
    }

    /**
     * Access element with bounds checking (const version)
     * @param[in] index Element index
     * @return Const reference to element at specified index
     * @throws std::out_of_range if index >= size()
     */
    [[nodiscard]] const std::uint8_t &at(const std::size_t index) const {
        check_bounds(index);
        // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
        return data()[index];
    }

    /// Initialize chain mbuf pool for ext11 BFW chaining.
    /// Must be called before attach_external/attach_padding.
    /// @param[in] pool Array of pre-allocated chain mbufs
    /// @param[in] count Number of mbufs in pool
    void init_chain_pool(rte_mbuf **pool, std::size_t count) {
        gsl_Expects(pool != nullptr);
        gsl_Expects(count > 0);
        chain_pool_ = pool;
        chain_pool_size_ = count;
        chain_pool_idx_ = 0;
        shared_chain_pool_idx_ = nullptr;
    }

    /// Initialize a shared chain mbuf pool for ext11 BFW chaining.
    /// Each head still enforces MAX_CHAIN_MBUFS_PER_PACKET locally, while
    /// the shared cursor lets callers allocate only the slot-level upper
    /// bound instead of a private worst-case slice for every packet.
    /// The cursor is caller-owned shared mutable state; callers must serialize
    /// all attach operations that use the same cursor. Copies of an MBuf with
    /// a shared pool keep pointing at the same cursor, so the cursor must
    /// outlive every copied head that can attach chained data.
    /// @param[in] pool Array of pre-allocated chain mbufs
    /// @param[in] count Number of mbufs in pool
    /// @param[in,out] cursor Shared index of the next available mbuf
    void init_shared_chain_pool(rte_mbuf **pool, const std::size_t count, std::size_t &cursor) {
        gsl_Expects(pool != nullptr);
        gsl_Expects(count > 0);
        chain_pool_ = pool;
        chain_pool_size_ = count;
        chain_pool_idx_ = 0;
        shared_chain_pool_idx_ = &cursor;
    }

    /// Attach external data region as a chained mbuf (zero-copy).
    /// @param[in] ptr Pointer to external data
    /// @param[in] len Length of external data in bytes
    /// @return Success, or error code on nullptr, length overflow, pool
    ///         exhaustion, or DPDK-layer failure.
    [[nodiscard]] std::error_code attach_external(const void *ptr, std::size_t len);

    /// Attach external data region with a caller-provided IOVA.
    /// @param[in] ptr Pointer to external data
    /// @param[in] len Length of external data in bytes
    /// @param[in] iova_value I/O virtual address for ptr
    /// @return Success, or error code on nullptr, length overflow, pool
    ///         exhaustion, bad IOVA, or DPDK-layer failure.
    [[nodiscard]] std::error_code
    attach_external_iova(const void *ptr, std::size_t len, std::uint64_t iova_value);

    /// Attach zero-filled padding as a chained mbuf.
    /// @param[in] padding_bytes Number of padding bytes to append
    /// @return Success, or error code on length overflow, pool exhaustion, or
    ///         DPDK chain failure.
    [[nodiscard]] std::error_code attach_padding(std::size_t padding_bytes);
};

/// Partition a chain mbuf pool across head MBufs, giving each head a
/// `MAX_CHAIN_MBUFS_PER_PACKET`-sized slice for ext11 BFW chaining. Unused
/// slots on non-chained packets are ignored by the generator.
/// @pre `pool.size() >= heads.size() * MAX_CHAIN_MBUFS_PER_PACKET`.
/// @throws std::out_of_range if the precondition is violated.
inline void assign_chain_pools(std::span<MBuf> heads, std::span<rte_mbuf *> pool) {
    const std::size_t required = heads.size() * MAX_CHAIN_MBUFS_PER_PACKET;
    if (pool.size() < required) {
        throw std::out_of_range(fmt::format(
                "assign_chain_pools: pool size {} < required {}", pool.size(), required));
    }
    for (std::size_t i = 0; i < heads.size(); ++i) {
        // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
        heads[i].init_chain_pool(
                pool.data() + (i * MAX_CHAIN_MBUFS_PER_PACKET), MAX_CHAIN_MBUFS_PER_PACKET);
    }
}

/// Assign all heads to one shared chain-pool cursor. This is for serializers
/// that already counted the slot-level chain mbuf upper bound and want to
/// avoid allocating a private worst-case slice for non-chained packets.
/// @pre `pool` is non-empty and `cursor` remains alive while packets serialize.
/// @throws std::invalid_argument if `pool` is empty.
inline void
assign_shared_chain_pool(std::span<MBuf> heads, std::span<rte_mbuf *> pool, std::size_t &cursor) {
    if (pool.empty()) {
        throw std::invalid_argument("assign_shared_chain_pool: pool is empty");
    }
    cursor = 0;
    for (auto &head : heads) {
        head.init_shared_chain_pool(pool.data(), pool.size(), cursor);
    }
}

} // namespace aerial::oran

#endif // AERIAL_ORAN_DPDK_BUF_HPP
