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

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <rte_common.h>
#include <rte_mbuf.h>
#include <rte_mbuf_core.h>
#include <rte_memory.h>
#include <rte_mempool.h>

#include <gsl-lite/gsl-lite.hpp>
#include <gtest/gtest.h>

#include "aerial/casts/casts.hpp"
#include "oran/dpdk_buf.hpp"

namespace {

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

// Test fixture for MBuf tests
class MBufTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Create a mempool for testing.
        // priv_size must hold rte_mbuf_ext_shared_info for attach_external chaining.
        mempool_ = rte_pktmbuf_pool_create(
                "test_pool",                      // name
                256,                              // n (number of elements)
                0,                                // cache_size
                sizeof(rte_mbuf_ext_shared_info), // priv_size
                2048,                             // data_room_size
                SOCKET_ID_ANY                     // socket_id
        );
        ASSERT_NE(mempool_, nullptr) << "Failed to create mempool";

        // Allocate a test mbuf
        test_mbuf_ = rte_pktmbuf_alloc(mempool_);
        ASSERT_NE(test_mbuf_, nullptr) << "Failed to allocate mbuf";
    }

    void TearDown() override {
        if (test_mbuf_ != nullptr) {
            rte_pktmbuf_free(test_mbuf_);
            test_mbuf_ = nullptr;
        }
        for (auto *m : extra_mbufs_) {
            if (m != nullptr) {
                rte_pktmbuf_free(m);
            }
        }
        if (mempool_ != nullptr) {
            rte_mempool_free(mempool_);
            mempool_ = nullptr;
        }
    }

    /// Allocate `count` extra mbufs from the same mempool.
    /// @param track_for_cleanup When true, the fixture's teardown frees each
    ///        mbuf. Pass false for tails that will be attached to heads by
    ///        the test body: rte_pktmbuf_free(head) walks ->next and frees
    ///        the tails, so double-tracking would cause a double-free.
    void
    alloc_mbufs(std::size_t count, std::vector<rte_mbuf *> &out, bool track_for_cleanup = true) {
        out.reserve(out.size() + count);
        for (std::size_t i = 0; i < count; ++i) {
            auto *m = rte_pktmbuf_alloc(mempool_);
            ASSERT_NE(m, nullptr) << "Failed to allocate mbuf";
            out.push_back(m);
            if (track_for_cleanup) {
                extra_mbufs_.push_back(m);
            }
        }
    }

    rte_mempool *mempool_{nullptr};
    rte_mbuf *test_mbuf_{nullptr};
    std::vector<rte_mbuf *> extra_mbufs_;
};

// Test construction and basic accessors
TEST_F(MBufTest, ConstructionAndBasicAccessors) {
    aerial::oran::MBuf buffer(test_mbuf_);

    // Check that data pointer is valid
    EXPECT_NE(buffer.data(), nullptr);

    // Check const data accessor
    const auto &const_buffer = buffer;
    EXPECT_NE(const_buffer.data(), nullptr);
    EXPECT_EQ(const_buffer.data(), buffer.data());

    // Check initial size and capacity
    EXPECT_EQ(buffer.size(), 0U);
    EXPECT_GT(buffer.capacity(), 0U);

    // Verify get_mbuf returns the same mbuf
    EXPECT_EQ(buffer.get_mbuf(), test_mbuf_);
}

// Test set_size functionality
TEST_F(MBufTest, SetSize) {
    aerial::oran::MBuf buffer(test_mbuf_);

    // Set a valid size
    const std::size_t new_size = 100;
    buffer.set_size(new_size);
    EXPECT_EQ(buffer.size(), new_size);

    // Set size to zero
    buffer.set_size(0);
    EXPECT_EQ(buffer.size(), 0U);

    // Set size to capacity
    const std::size_t capacity = buffer.capacity();
    buffer.set_size(capacity);
    EXPECT_EQ(buffer.size(), capacity);

    // Try to set size beyond capacity (should throw)
    const std::size_t oversized = capacity + 100;
    EXPECT_THROW(buffer.set_size(oversized), gsl_lite::fail_fast);
}

// Test data writing and reading
TEST_F(MBufTest, DataWriteAndRead) {
    aerial::oran::MBuf buffer(test_mbuf_);

    // Write some data
    const std::array<std::uint8_t, 5> test_data = {0x01, 0x02, 0x03, 0x04, 0x05};
    const std::size_t test_size = test_data.size();

    buffer.set_size(test_size);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    std::memcpy(buffer.data(), test_data.data(), test_size);

    // Verify data can be read back
    for (std::size_t i = 0; i < test_size; ++i) {
        EXPECT_EQ(buffer.at(i), test_data.at(i));
    }

    // Verify const accessor works
    const auto &const_buffer = buffer;
    for (std::size_t i = 0; i < test_size; ++i) {
        EXPECT_EQ(const_buffer.at(i), test_data.at(i));
    }
}

// Test clear_flags functionality
TEST_F(MBufTest, ClearFlags) {
    aerial::oran::MBuf buffer(test_mbuf_);

    // Set some flags
    test_mbuf_->ol_flags = 0xFFFFFFFFFFFFFFFFULL;

    // Clear all flags
    buffer.clear_flags();
    EXPECT_EQ(test_mbuf_->ol_flags, 0U);
}

// Test set_timestamp functionality (automatically sets flag)
TEST_F(MBufTest, SetTimestamp) {
    aerial::oran::MBuf buffer(test_mbuf_);

    // Set timestamp (this automatically sets the timestamp flag)
    constexpr std::uint64_t TEST_TIMESTAMP = 123456789ULL;
    buffer.set_timestamp(TEST_TIMESTAMP);

    // Set another timestamp
    buffer.set_timestamp(0xDEADBEEFULL);

    // The timestamp flag is automatically set by set_timestamp()
}

// Test MBuf timestamp for accurate send scheduling
TEST_F(MBufTest, AccurateSendScheduling) {
    using namespace std::chrono;

    // example-begin mbuf-timestamp-1
    // Wrap DPDK mbuf for ORAN packet transmission
    aerial::oran::MBuf buffer(test_mbuf_);

    // Get current time in nanoseconds since epoch
    const auto now = system_clock::now().time_since_epoch();
    const auto ns = duration_cast<nanoseconds>(now).count();
    const auto current_time_ns = static_cast<std::uint64_t>(ns);

    // Set timestamp for hardware-assisted send scheduling
    // Timestamp specifies when NIC should transmit the packet
    buffer.set_timestamp(current_time_ns);
    // example-end mbuf-timestamp-1

    // Verify the timestamp flag was set in the mbuf
    EXPECT_NE(test_mbuf_->ol_flags, 0U);
}

// Test multiple operations in sequence
TEST_F(MBufTest, SequentialOperations) {
    aerial::oran::MBuf buffer(test_mbuf_);

    // Set size
    buffer.set_size(64);
    EXPECT_EQ(buffer.size(), 64U);

    // Write data
    std::memset(buffer.data(), 0xAB, 64);

    // Set timestamp (automatically sets flag)
    buffer.set_timestamp(987654321ULL);

    // Verify data still intact
    for (std::size_t i = 0; i < 64; ++i) {
        EXPECT_EQ(buffer.at(i), 0xAB);
    }

    // Clear flags
    buffer.clear_flags();
    EXPECT_EQ(test_mbuf_->ol_flags, 0U);

    // Verify data still intact after clearing flags
    for (std::size_t i = 0; i < 64; ++i) {
        EXPECT_EQ(buffer.at(i), 0xAB);
    }

    // Change size
    buffer.set_size(32);
    EXPECT_EQ(buffer.size(), 32U);
}

// Test zero-size buffer
TEST_F(MBufTest, ZeroSizeBuffer) {
    aerial::oran::MBuf buffer(test_mbuf_);

    // Initially zero size
    EXPECT_EQ(buffer.size(), 0U);

    // Can still access data pointer
    EXPECT_NE(buffer.data(), nullptr);

    // Setting zero size should work
    buffer.set_size(0);
    EXPECT_EQ(buffer.size(), 0U);
}

// Test attach_padding updates pkt_len correctly via rte_pktmbuf_chain
TEST_F(MBufTest, AttachPaddingPktLen) {
    aerial::oran::MBuf buffer(test_mbuf_);

    // Write some initial data so the head mbuf has a non-zero pkt_len
    constexpr std::size_t HEAD_SIZE = 64;
    buffer.set_size(HEAD_SIZE);
    std::memset(buffer.data(), 0xAA, HEAD_SIZE);

    // Allocate chain mbufs from the same pool
    constexpr std::size_t CHAIN_COUNT = 2;
    std::array<rte_mbuf *, CHAIN_COUNT> chain_mbufs{};
    for (auto &m : chain_mbufs) {
        m = rte_pktmbuf_alloc(mempool_);
        ASSERT_NE(m, nullptr);
    }

    buffer.init_chain_pool(chain_mbufs.data(), chain_mbufs.size());

    // Attach padding — rte_pktmbuf_chain adds tail->pkt_len to head->pkt_len
    constexpr std::size_t PAD_SIZE = 16;
    EXPECT_FALSE(buffer.attach_padding(PAD_SIZE));
    // rte_mbuf nests this field in an anonymous union (newer DPDK).
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access)
    EXPECT_EQ(test_mbuf_->pkt_len, HEAD_SIZE + PAD_SIZE);

    // Second padding
    constexpr std::size_t PAD_SIZE_2 = 8;
    EXPECT_FALSE(buffer.attach_padding(PAD_SIZE_2));
    // rte_mbuf nests this field in an anonymous union (newer DPDK).
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access)
    EXPECT_EQ(test_mbuf_->pkt_len, HEAD_SIZE + PAD_SIZE + PAD_SIZE_2);
}

// Verifies each head sees its own disjoint slice of the chain pool: the k-th
// `attach_padding` on head i consumes `pool[i * MAX + k]`.
TEST_F(MBufTest, AssignChainPoolsPartitionsPoolTableDriven) {
    constexpr std::size_t MAX_SLOTS = aerial::oran::MAX_CHAIN_MBUFS_PER_PACKET;
    struct Case final {
        std::string_view name;
        std::size_t num_heads{};
        std::size_t calls_per_head{};
    };
    static constexpr std::array CASES = {
            Case{"OneHead_OneCall", 1, 1},
            Case{"OneHead_TwoCalls", 1, MAX_SLOTS},
            Case{"ThreeHeads_OneCall", 3, 1},
            Case{"TwoHeads_TwoCalls", 2, MAX_SLOTS},
    };
    constexpr std::size_t PAD = 16;

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.name);
        std::vector<rte_mbuf *> head_mbufs;
        std::vector<rte_mbuf *> chain_mbufs;
        alloc_mbufs(tc.num_heads, head_mbufs);
        // Chain mbufs get attached to heads below; teardown frees heads,
        // which walks ->next and frees the tails. Tracking them here too
        // would double-free on teardown.
        alloc_mbufs(tc.num_heads * MAX_SLOTS, chain_mbufs, /*track_for_cleanup=*/false);

        std::vector<aerial::oran::MBuf> heads;
        heads.reserve(tc.num_heads);
        for (auto *m : head_mbufs) {
            heads.emplace_back(m);
        }

        aerial::oran::assign_chain_pools(std::span{heads}, std::span{chain_mbufs});

        // Heads (and their attached tails at slots [0, calls_per_head)) are
        // released by the fixture teardown. Slots [calls_per_head, MAX_SLOTS)
        // never get attached, so we must free them explicitly — and on every
        // exit path, since ASSERT_* below returns from this function on
        // failure.
        const std::size_t num_heads_local = tc.num_heads;
        const std::size_t calls_per_head_local = tc.calls_per_head;
        auto unused_chain_cleanup =
                gsl_lite::finally([&chain_mbufs, num_heads_local, calls_per_head_local] {
                    for (std::size_t i = 0; i < num_heads_local; ++i) {
                        for (std::size_t k = calls_per_head_local; k < MAX_SLOTS; ++k) {
                            rte_pktmbuf_free(chain_mbufs[(i * MAX_SLOTS) + k]);
                        }
                    }
                });

        for (std::size_t i = 0; i < tc.num_heads; ++i) {
            rte_mbuf *cur = head_mbufs[i];
            for (std::size_t k = 0; k < tc.calls_per_head; ++k) {
                EXPECT_FALSE(heads[i].attach_padding(PAD));
                cur = cur->next;
                ASSERT_NE(cur, nullptr) << "head " << i << " call " << k;
                EXPECT_EQ(cur, chain_mbufs[(i * MAX_SLOTS) + k])
                        << "head " << i << " call " << k << " chained wrong slot";
            }
        }
    }
}

// Preconditions: empty heads is a no-op; pool smaller than
// `heads.size() * MAX_CHAIN_MBUFS_PER_PACKET` throws.
TEST_F(MBufTest, AssignChainPoolsPreconditionsTableDriven) {
    constexpr std::size_t MAX_SLOTS = aerial::oran::MAX_CHAIN_MBUFS_PER_PACKET;
    struct Case final {
        std::string_view name;
        std::size_t num_heads{};
        std::size_t pool_size{};
        bool expect_throw{};
    };
    static constexpr std::array CASES = {
            Case{"EmptyHeads_EmptyPool_NoOp", 0, 0, false},
            Case{"ExactPool_Ok", 2, 2 * MAX_SLOTS, false},
            Case{"UndersizedPool_Throws", 2, (2 * MAX_SLOTS) - 1, true},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.name);
        std::vector<rte_mbuf *> head_mbufs;
        std::vector<rte_mbuf *> chain_mbufs;
        alloc_mbufs(tc.num_heads, head_mbufs);
        alloc_mbufs(tc.pool_size, chain_mbufs);

        std::vector<aerial::oran::MBuf> heads;
        heads.reserve(tc.num_heads);
        for (auto *m : head_mbufs) {
            heads.emplace_back(m);
        }

        if (tc.expect_throw) {
            EXPECT_THROW(
                    aerial::oran::assign_chain_pools(std::span{heads}, std::span{chain_mbufs}),
                    std::out_of_range);
        } else {
            EXPECT_NO_THROW(
                    aerial::oran::assign_chain_pools(std::span{heads}, std::span{chain_mbufs}));
        }
    }
}

void free_shared_pool_test_mbufs(
        const std::vector<rte_mbuf *> &heads, const std::vector<rte_mbuf *> &pool) {
    std::vector<rte_mbuf *> attached;
    for (const auto *head : heads) {
        for (auto *cur = head != nullptr ? head->next : nullptr; cur != nullptr; cur = cur->next) {
            attached.push_back(cur);
        }
    }
    for (auto *tail : pool) {
        if (std::find(attached.begin(), attached.end(), tail) == attached.end()) {
            rte_pktmbuf_free(tail);
        }
    }
}

TEST_F(MBufTest, AssignSharedChainPoolConsumesOneGlobalCursorTableDriven) {
    struct Case final {
        std::string_view name;
        std::size_t num_heads{};
        std::size_t pool_size{};
        std::vector<std::size_t> attach_order;
        bool expect_throw{};
        bool expect_exhaustion{};
    };
    const std::vector<Case> cases = {
            Case{"EmptyPoolThrows", 1, 0, {}, true, false},
            Case{"TwoHeadsShareExactPool", 2, 3, {0, 1, 0}, false, false},
            Case{"SharedPoolExhaustsGlobally", 2, 1, {0, 1}, false, true},
    };

    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.name);
        std::vector<rte_mbuf *> head_mbufs;
        std::vector<rte_mbuf *> chain_mbufs;
        alloc_mbufs(tc.num_heads, head_mbufs);
        alloc_mbufs(tc.pool_size, chain_mbufs, /*track_for_cleanup=*/false);

        std::vector<aerial::oran::MBuf> heads;
        heads.reserve(tc.num_heads);
        for (auto *m : head_mbufs) {
            heads.emplace_back(m);
        }

        std::size_t cursor = 0;
        if (tc.expect_throw) {
            EXPECT_THROW(
                    aerial::oran::assign_shared_chain_pool(
                            std::span{heads}, std::span{chain_mbufs}, cursor),
                    std::invalid_argument);
            free_shared_pool_test_mbufs(head_mbufs, chain_mbufs);
            continue;
        }

        aerial::oran::assign_shared_chain_pool(std::span{heads}, std::span{chain_mbufs}, cursor);

        std::size_t successful_attaches = 0;
        for (const auto head_idx : tc.attach_order) {
            const auto ec = heads.at(head_idx).attach_padding(16);
            if (ec) {
                EXPECT_TRUE(tc.expect_exhaustion);
                EXPECT_EQ(ec, std::make_error_code(std::errc::no_buffer_space));
                break;
            }
            ++successful_attaches;
            EXPECT_EQ(cursor, successful_attaches);
        }

        free_shared_pool_test_mbufs(head_mbufs, chain_mbufs);
    }
}

TEST_F(MBufTest, AttachExternalIovaUsesProvidedAddress) {
    std::vector<rte_mbuf *> chain_mbufs;
    alloc_mbufs(1, chain_mbufs, /*track_for_cleanup=*/false);

    aerial::oran::MBuf head(test_mbuf_);
    head.init_chain_pool(chain_mbufs.data(), chain_mbufs.size());
    head.set_size(64);

    auto *source = rte_pktmbuf_alloc(mempool_);
    ASSERT_NE(source, nullptr);
    auto source_cleanup = gsl_lite::finally([source] { rte_pktmbuf_free(source); });

    constexpr std::size_t EXT_LEN = 32;
    auto *raw = aerial::casts::assume_cast<std::uint8_t>(
            rte_pktmbuf_append(source, static_cast<std::uint16_t>(EXT_LEN)));
    ASSERT_NE(raw, nullptr);
    const std::span raw_bytes{raw, EXT_LEN};
    std::iota(raw_bytes.begin(), raw_bytes.end(), std::uint8_t{0x30});

    const auto iova = rte_pktmbuf_iova(source);
    ASSERT_FALSE(head.attach_external_iova(raw, EXT_LEN, iova));

    ASSERT_NE(test_mbuf_->next, nullptr);
    EXPECT_EQ(test_mbuf_->next, chain_mbufs.front());
    // rte_mbuf nests this field in an anonymous union (newer DPDK).
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access)
    EXPECT_EQ(test_mbuf_->next->data_off, 0U);
    EXPECT_EQ(test_mbuf_->next->buf_iova, iova);
    // rte_mbuf nests this field in an anonymous union (newer DPDK).
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access)
    EXPECT_EQ(test_mbuf_->pkt_len, 64U + EXT_LEN);
}

TEST_F(MBufTest, AttachExternalIovaRejectsBadIovaWithoutConsumingPool) {
    std::vector<rte_mbuf *> chain_mbufs;
    alloc_mbufs(1, chain_mbufs, /*track_for_cleanup=*/false);

    aerial::oran::MBuf head(test_mbuf_);
    head.init_chain_pool(chain_mbufs.data(), chain_mbufs.size());
    head.set_size(64);

    auto *source = rte_pktmbuf_alloc(mempool_);
    ASSERT_NE(source, nullptr);
    auto source_cleanup = gsl_lite::finally([source] { rte_pktmbuf_free(source); });

    constexpr std::size_t EXT_LEN = 32;
    auto *raw = aerial::casts::assume_cast<std::uint8_t>(
            rte_pktmbuf_append(source, static_cast<std::uint16_t>(EXT_LEN)));
    ASSERT_NE(raw, nullptr);

    EXPECT_EQ(
            head.attach_external_iova(raw, EXT_LEN, RTE_BAD_IOVA),
            std::make_error_code(std::errc::bad_address));
    EXPECT_EQ(test_mbuf_->next, nullptr);

    const auto iova = rte_pktmbuf_iova(source);
    ASSERT_FALSE(head.attach_external_iova(raw, EXT_LEN, iova));
    ASSERT_NE(test_mbuf_->next, nullptr);
    EXPECT_EQ(test_mbuf_->next->buf_iova, iova);
}

TEST_F(MBufTest, AttachExternalRejectsNullPointerWithLengthWithoutConsumingPool) {
    std::vector<rte_mbuf *> chain_mbufs;
    alloc_mbufs(1, chain_mbufs, /*track_for_cleanup=*/false);

    aerial::oran::MBuf head(test_mbuf_);
    head.init_chain_pool(chain_mbufs.data(), chain_mbufs.size());
    head.set_size(64);

    constexpr std::size_t EXT_LEN = 32;
    EXPECT_EQ(head.attach_external(nullptr, EXT_LEN), std::make_error_code(std::errc::bad_address));
    EXPECT_EQ(test_mbuf_->next, nullptr);

    auto *source = rte_pktmbuf_alloc(mempool_);
    ASSERT_NE(source, nullptr);
    auto source_cleanup = gsl_lite::finally([source] { rte_pktmbuf_free(source); });

    auto *raw = aerial::casts::assume_cast<std::uint8_t>(
            rte_pktmbuf_append(source, static_cast<std::uint16_t>(EXT_LEN)));
    ASSERT_NE(raw, nullptr);
    const auto iova = rte_pktmbuf_iova(source);
    ASSERT_FALSE(head.attach_external_iova(raw, EXT_LEN, iova));
    ASSERT_NE(test_mbuf_->next, nullptr);
    EXPECT_EQ(test_mbuf_->next->buf_iova, iova);
}

TEST_F(MBufTest, AttachExternalIovaRejectsNullPointerWithLengthWithoutConsumingPool) {
    std::vector<rte_mbuf *> chain_mbufs;
    alloc_mbufs(1, chain_mbufs);

    aerial::oran::MBuf head(test_mbuf_);
    head.init_chain_pool(chain_mbufs.data(), chain_mbufs.size());
    head.set_size(64);

    constexpr std::size_t EXT_LEN = 32;
    EXPECT_EQ(
            head.attach_external_iova(nullptr, EXT_LEN, 0x1234),
            std::make_error_code(std::errc::bad_address));
    EXPECT_EQ(test_mbuf_->next, nullptr);
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

} // namespace
