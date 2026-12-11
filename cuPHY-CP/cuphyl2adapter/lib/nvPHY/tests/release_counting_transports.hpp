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

#ifndef RELEASE_COUNTING_TRANSPORTS_HPP
#define RELEASE_COUNTING_TRANSPORTS_HPP

#include <atomic>

#include "nv_phy_mac_transport.hpp"

namespace nv::test
{

/** @brief Test transport that counts rx_release invocations (TSan-safe). */
struct CountingReleaseTransport final
{
    std::atomic_int release_count{0};

    /**
     * @brief Record one release (increments release_count).
     * @param[in] msg  Released descriptor; unused (the mock only counts).
     */
    void rx_release([[maybe_unused]] nv::phy_mac_msg_desc& msg) noexcept
    {
        release_count.fetch_add(1, std::memory_order_relaxed);
    }
};

/** @brief Test transport that counts releases and nulls message buffers (ASan helper). */
struct DeletingReleaseTransport final
{
    std::atomic_int delete_count{0};

    /**
     * @brief Record one release and null the descriptor's buffers.
     * @param[in,out] msg  Descriptor whose msg_buf/data_buf are cleared to catch
     *                     use-after-release under ASan.
     */
    void rx_release(nv::phy_mac_msg_desc& msg) noexcept
    {
        delete_count.fetch_add(1, std::memory_order_relaxed);
        msg.msg_buf  = nullptr;
        msg.data_buf = nullptr;
    }
};

} // namespace nv::test

#endif // RELEASE_COUNTING_TRANSPORTS_HPP
