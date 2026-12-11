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

#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <system_error>

#include <rte_common.h>
#include <rte_errno.h>
#include <rte_mbuf.h>
#include <rte_mbuf_core.h>
#include <rte_mbuf_dyn.h>
#include <rte_memory.h>

#include <fmt/format.h>
#include <gsl-lite/gsl-lite.hpp>

#include "oran/dpdk_buf.hpp"
#include "oran_log.hpp"

namespace aerial::oran {

void MBuf::initialize_timestamp_offsets() {
    // Publish initialization via release/acquire on `initialized` so the
    // fast-path (skipping call_once) still synchronises with the writes to
    // timestamp_offset / timestamp_mask. Readers on other threads (e.g.
    // set_timestamp) rely on those writes being visible once they observe
    // initialized == true.
    static std::atomic<bool> initialized{false};
    // ACQ: pairs with REL store inside the call_once lambda below; when this
    //      load observes true, the writes to timestamp_offset / timestamp_mask
    //      are visible on this thread.
    if (initialized.load(std::memory_order_acquire)) [[likely]] {
        return;
    }
    static std::once_flag init_flag;
    std::call_once(init_flag, [] {
        const rte_mbuf_dynfield dynfield_desc{
                .name = RTE_MBUF_DYNFIELD_TIMESTAMP_NAME,
                .size = sizeof(std::uint64_t),
                .align = __alignof__(std::uint64_t),
                .flags = 0};

        const rte_mbuf_dynflag dynflag_desc{.name = RTE_MBUF_DYNFLAG_TX_TIMESTAMP_NAME, .flags = 0};

        const int offset = rte_mbuf_dynfield_register(&dynfield_desc);
        if (offset < 0) {
            throw std::runtime_error(fmt::format(
                    "Failed to register DPDK timestamp dynfield: {}", rte_strerror(rte_errno)));
        }

        const int bitnum = rte_mbuf_dynflag_register(&dynflag_desc);
        if (bitnum < 0) {
            throw std::runtime_error(fmt::format(
                    "Failed to register DPDK timestamp dynflag: {}", rte_strerror(rte_errno)));
        }

        timestamp_offset = offset;
        timestamp_mask = 1ULL << static_cast<std::uint8_t>(bitnum);

        NVLOGI_FMT(
                log_tag::BUFFER,
                "DPDK timestamp offsets initialized: offset={}, mask={:#x}",
                offset,
                timestamp_mask);

        // REL: pairs with ACQ load above; publishes timestamp_offset /
        //      timestamp_mask to threads that take the fast path.
        initialized.store(true, std::memory_order_release);
    });
}

MBuf::MBuf(rte_mbuf *const mbuf) : mbuf_(mbuf) { initialize_timestamp_offsets(); }

std::uint8_t *MBuf::data() noexcept {
    // rte_pktmbuf_mtod is a DPDK macro that uses C-style casts for compatibility
    // across different DPDK versions and platforms
    return rte_pktmbuf_mtod(mbuf_, std::uint8_t *); // cppcheck-suppress cstyleCast
}

const std::uint8_t *MBuf::data() const noexcept {
    // rte_pktmbuf_mtod is a DPDK macro that uses C-style casts for compatibility
    // across different DPDK versions and platforms
    return rte_pktmbuf_mtod(mbuf_, const std::uint8_t *); // cppcheck-suppress cstyleCast
}

// rte_mbuf nests data_len/pkt_len in anonymous unions (newer DPDK). They are the public API.
// NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
std::size_t MBuf::capacity() const noexcept {
    return rte_pktmbuf_tailroom(mbuf_) + mbuf_->data_len;
}

std::size_t MBuf::size() const noexcept { return mbuf_->data_len; }

void MBuf::set_size(const std::size_t new_size) {
    gsl_Expects(new_size <= capacity());
    gsl_Expects(new_size <= std::numeric_limits<std::uint16_t>::max());
    mbuf_->data_len = static_cast<std::uint16_t>(new_size);
    mbuf_->pkt_len = static_cast<std::uint32_t>(new_size);
}

void MBuf::set_chained_size(const std::size_t head_size, const std::size_t total_size) {
    gsl_Expects(head_size <= capacity());
    gsl_Expects(head_size <= std::numeric_limits<std::uint16_t>::max());
    gsl_Expects(total_size >= head_size);
    gsl_Expects(total_size <= std::numeric_limits<std::uint32_t>::max());
    mbuf_->data_len = static_cast<std::uint16_t>(head_size);
    mbuf_->pkt_len = static_cast<std::uint32_t>(total_size);
}
// NOLINTEND(cppcoreguidelines-pro-type-union-access)

void MBuf::set_timestamp(const std::uint64_t timestamp) noexcept {
    // If timestamp_offset is empty, timestamps are disabled
    if (!timestamp_offset.has_value()) {
        return;
    }

    // Automatically set the timestamp flag when setting a timestamp
    if (timestamp_mask != 0) {
        mbuf_->ol_flags |= timestamp_mask;
    }

    // Manually expand macro since C-style casts don't work with strict C++20
    // warnings RTE_MBUF_DYNFIELD(m, offset, type) expands to:
    // ((type)((uintptr_t)(m) + (offset)))
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast, performance-no-int-to-ptr)
    auto *timestamp_ptr = reinterpret_cast<std::uint64_t *>(
            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
            reinterpret_cast<std::uintptr_t>(mbuf_) + static_cast<std::size_t>(*timestamp_offset));
    *timestamp_ptr = timestamp;
}

void MBuf::clear_flags() noexcept { mbuf_->ol_flags = 0; }

std::error_code MBuf::attach_external(const void *ptr, const std::size_t len) {
    if (len == 0) {
        return {};
    }
    if (ptr == nullptr) {
        NVLOGE_FMT(
                log_tag::BUFFER,
                AERIAL_DPDK_API_EVENT,
                "attach_external: null pointer with length {}",
                len);
        return std::make_error_code(std::errc::bad_address);
    }
    const rte_iova_t iova = rte_mem_virt2iova(ptr);
    return attach_external_iova(ptr, len, static_cast<std::uint64_t>(iova));
}

std::error_code
MBuf::attach_external_iova(const void *ptr, const std::size_t len, const std::uint64_t iova_value) {
    if (len == 0) {
        return {};
    }
    if (ptr == nullptr) {
        NVLOGE_FMT(
                log_tag::BUFFER,
                AERIAL_DPDK_API_EVENT,
                "attach_external: null pointer with length {}",
                len);
        return std::make_error_code(std::errc::bad_address);
    }
    if (len > std::numeric_limits<std::uint16_t>::max()) {
        NVLOGE_FMT(
                log_tag::BUFFER,
                AERIAL_DPDK_API_EVENT,
                "attach_external: length {} exceeds mbuf segment limit",
                len);
        return std::make_error_code(std::errc::value_too_large);
    }
    if (chain_pool_idx_ >= MAX_CHAIN_MBUFS_PER_PACKET) {
        NVLOGE_FMT(
                log_tag::BUFFER,
                AERIAL_DPDK_API_EVENT,
                "attach_external: per-packet chain pool exhausted");
        return std::make_error_code(std::errc::no_buffer_space);
    }
    std::size_t pool_idx = chain_pool_idx_;
    if (shared_chain_pool_idx_ != nullptr) {
        pool_idx = *shared_chain_pool_idx_;
    }
    if (pool_idx >= chain_pool_size_) {
        NVLOGE_FMT(log_tag::BUFFER, AERIAL_DPDK_API_EVENT, "attach_external: chain pool exhausted");
        return std::make_error_code(std::errc::no_buffer_space);
    }

    const auto iova = static_cast<rte_iova_t>(iova_value);
    if (iova == RTE_BAD_IOVA) {
        NVLOGE_FMT(
                log_tag::BUFFER,
                AERIAL_DPDK_API_EVENT,
                "attach_external: invalid IOVA for external buffer");
        return std::make_error_code(std::errc::bad_address);
    }

    auto pool = std::span{chain_pool_, chain_pool_size_};
    auto *ext_mbuf = pool[pool_idx];
    ++chain_pool_idx_;
    if (shared_chain_pool_idx_ != nullptr) {
        ++(*shared_chain_pool_idx_);
    }
    const auto release_claim = [this]() noexcept {
        --chain_pool_idx_;
        if (shared_chain_pool_idx_ != nullptr) {
            --(*shared_chain_pool_idx_);
        }
    };

    // Initialize shared info in the mbuf private area.
    // rte_mbuf_to_priv returns the private area after the mbuf struct.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
    auto *shinfo = reinterpret_cast<rte_mbuf_ext_shared_info *>(rte_mbuf_to_priv(ext_mbuf));
    // No-op free callback: the external buffer is caller-managed (host/device
    // memory not owned by this mbuf). DPDK requires a non-null free_cb
    // (asserted in debug builds); a non-capturing lambda decays to a plain C
    // function pointer.
    shinfo->free_cb = [](void * /*addr*/, void * /*opaque*/) {};
    shinfo->fcb_opaque = nullptr;
    rte_mbuf_ext_refcnt_set(shinfo, 1);

    // DPDK API takes void* but the buffer is read-only (TX-only external memory).
    // NOLINTBEGIN(cppcoreguidelines-pro-type-const-cast)
    rte_pktmbuf_attach_extbuf(
            ext_mbuf, const_cast<void *>(ptr), iova, static_cast<uint16_t>(len), shinfo);
    // NOLINTEND(cppcoreguidelines-pro-type-const-cast)
    // External BFW payloads are already tightly packed from byte 0. Newly
    // allocated mbufs keep the default headroom offset, so reset the chained
    // segment to mirror the legacy attach_extbuf() path.
    // rte_mbuf nests these fields in anonymous unions (newer DPDK). They are the public API.
    // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
    ext_mbuf->data_off = 0;
    ext_mbuf->data_len = static_cast<uint16_t>(len);
    ext_mbuf->pkt_len = ext_mbuf->data_len;
    // NOLINTEND(cppcoreguidelines-pro-type-union-access)

    if (const int rc = rte_pktmbuf_chain(mbuf_, ext_mbuf); rc != 0) {
        NVLOGE_FMT(
                log_tag::BUFFER,
                AERIAL_DPDK_API_EVENT,
                "attach_external: rte_pktmbuf_chain failed: {}",
                rc);
        // Restore the pool slot for reuse: detach so the ext_mbuf goes back to
        // its pristine pre-attach state, then release our bump claim.
        rte_pktmbuf_detach_extbuf(ext_mbuf);
        release_claim();
        return std::make_error_code(std::errc::io_error);
    }
    return {};
}

std::error_code MBuf::attach_padding(const std::size_t padding_bytes) {
    if (padding_bytes == 0) {
        return {};
    }
    if (padding_bytes > std::numeric_limits<std::uint16_t>::max()) {
        NVLOGE_FMT(
                log_tag::BUFFER,
                AERIAL_DPDK_API_EVENT,
                "attach_padding: length {} exceeds mbuf segment limit",
                padding_bytes);
        return std::make_error_code(std::errc::value_too_large);
    }
    if (chain_pool_idx_ >= MAX_CHAIN_MBUFS_PER_PACKET) {
        NVLOGE_FMT(
                log_tag::BUFFER,
                AERIAL_DPDK_API_EVENT,
                "attach_padding: per-packet chain pool exhausted");
        return std::make_error_code(std::errc::no_buffer_space);
    }
    std::size_t pool_idx = chain_pool_idx_;
    if (shared_chain_pool_idx_ != nullptr) {
        pool_idx = *shared_chain_pool_idx_;
    }
    if (pool_idx >= chain_pool_size_) {
        NVLOGE_FMT(log_tag::BUFFER, AERIAL_DPDK_API_EVENT, "attach_padding: chain pool exhausted");
        return std::make_error_code(std::errc::no_buffer_space);
    }
    auto pool = std::span{chain_pool_, chain_pool_size_};
    auto *pad_mbuf = pool[pool_idx];
    ++chain_pool_idx_;
    if (shared_chain_pool_idx_ != nullptr) {
        ++(*shared_chain_pool_idx_);
    }
    const auto release_claim = [this]() noexcept {
        --chain_pool_idx_;
        if (shared_chain_pool_idx_ != nullptr) {
            --(*shared_chain_pool_idx_);
        }
    };
    if (padding_bytes > rte_pktmbuf_tailroom(pad_mbuf)) {
        NVLOGE_FMT(
                log_tag::BUFFER,
                AERIAL_DPDK_API_EVENT,
                "attach_padding: {} bytes exceeds mbuf tailroom {}",
                padding_bytes,
                rte_pktmbuf_tailroom(pad_mbuf));
        release_claim();
        return std::make_error_code(std::errc::no_buffer_space);
    }
    // rte_mbuf nests these fields in anonymous unions (newer DPDK). They are the public API.
    // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
    pad_mbuf->data_len = static_cast<uint16_t>(padding_bytes);
    pad_mbuf->pkt_len = pad_mbuf->data_len;
    // NOLINTEND(cppcoreguidelines-pro-type-union-access)
    // cppcheck-suppress cstyleCast
    std::memset(rte_pktmbuf_mtod(pad_mbuf, uint8_t *), 0, padding_bytes);
    if (const int rc = rte_pktmbuf_chain(mbuf_, pad_mbuf); rc != 0) {
        NVLOGE_FMT(
                log_tag::BUFFER,
                AERIAL_DPDK_API_EVENT,
                "attach_padding: rte_pktmbuf_chain failed: {}",
                rc);
        // Pad_mbuf carries no external attachment; clearing the bump claim
        // returns the slot to the pool for the next attach call.
        release_claim();
        return std::make_error_code(std::errc::io_error);
    }
    return {};
}

} // namespace aerial::oran
