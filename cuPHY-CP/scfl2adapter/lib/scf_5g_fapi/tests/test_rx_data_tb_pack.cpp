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

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>

#include "scf_5g_fapi_rx_data_tb_pack.hpp"

namespace {

constexpr uint32_t k_ue0_bytes = 3; // TBS 24 bits: not a multiple of 4
constexpr uint32_t k_ue1_bytes = 8;
constexpr std::array<uint8_t, k_ue0_bytes> k_ue0{0xA0, 0xA1, 0xA2};
constexpr std::array<uint8_t, k_ue1_bytes> k_ue1{0xB0, 0xB1, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7};

[[nodiscard]] std::array<uint8_t, k_ue0_bytes + k_ue1_bytes> packed_payloads()
{
    std::array<uint8_t, k_ue0_bytes + k_ue1_bytes> buf{};
    std::memcpy(buf.data(), k_ue0.data(), k_ue0.size());
    std::memcpy(buf.data() + k_ue0_bytes, k_ue1.data(), k_ue1.size());
    return buf;
}

TEST(RxDataTbPack, CrcFailCompactsAndAllPassIsInPlace)
{
    using scf_5g_fapi::rx_data_tb::PackCursor;
    using scf_5g_fapi::rx_data_tb::place_crc_pass;
    using scf_5g_fapi::rx_data_tb::take_src;

    auto const packed = packed_payloads();

    {
        auto buf = packed;
        PackCursor cursor{};
        uint8_t* const src0 = take_src(buf.data(), cursor, k_ue0_bytes);
        place_crc_pass(buf.data(), cursor, src0, k_ue0_bytes);
        uint8_t* const src1 = take_src(buf.data(), cursor, k_ue1_bytes);
        place_crc_pass(buf.data(), cursor, src1, k_ue1_bytes);
        EXPECT_EQ(cursor.dst_off, k_ue0_bytes + k_ue1_bytes);
        EXPECT_EQ(buf, packed);
    }

    {
        auto buf = packed;
        PackCursor cursor{};
        static_cast<void>(take_src(buf.data(), cursor, k_ue0_bytes));
        uint8_t* const src1 = take_src(buf.data(), cursor, k_ue1_bytes);
        place_crc_pass(buf.data(), cursor, src1, k_ue1_bytes);
        EXPECT_EQ(cursor.dst_off, k_ue1_bytes);
        EXPECT_EQ(cursor.src_off, k_ue0_bytes + k_ue1_bytes);
        EXPECT_TRUE(std::equal(k_ue1.begin(), k_ue1.end(), buf.begin()));
    }
}

}  // namespace
