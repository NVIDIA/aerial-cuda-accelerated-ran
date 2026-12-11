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
#include <vector>

#include <cuda.h>

#include "pusch_tb_fapi_pack.hpp"

namespace {

struct CuMem
{
    CUdeviceptr ptr{0};
    ~CuMem()
    {
        if (ptr != 0)
        {
            static_cast<void>(cuMemFree(ptr));
        }
    }
};

struct CuStream
{
    CUstream stream{nullptr};
    ~CuStream()
    {
        if (stream != nullptr)
        {
            static_cast<void>(cuStreamDestroy(stream));
        }
    }
};

struct PrimaryCtx
{
    CUdevice device{};
    bool     retained{false};
    ~PrimaryCtx()
    {
        if (retained)
        {
            static_cast<void>(cuCtxSetCurrent(nullptr));
            static_cast<void>(cuDevicePrimaryCtxRelease(device));
        }
    }
};

#define ASSERT_CU(expr)                                                                        \
    do                                                                                         \
    {                                                                                          \
        CUresult const aerial_cu_st = (expr);                                                  \
        const char*    aerial_cu_err = nullptr;                                                \
        static_cast<void>(cuGetErrorString(aerial_cu_st, &aerial_cu_err));                     \
        ASSERT_EQ(aerial_cu_st, CUDA_SUCCESS)                                                  \
            << (aerial_cu_err != nullptr ? aerial_cu_err : "CUDA driver error");               \
    } while (0)

TEST(PuschTbFapiPack, PayloadOnlyD2hSkipsCrcAndPad)
{
    if (cuInit(0) != CUDA_SUCCESS)
    {
        GTEST_SKIP() << "CUDA driver init failed";
    }
    int device_count = 0;
    ASSERT_CU(cuDeviceGetCount(&device_count));
    if (device_count <= 0)
    {
        GTEST_SKIP() << "no CUDA device";
    }
    PrimaryCtx ctx{};
    ASSERT_CU(cuDeviceGet(&ctx.device, 0));
    CUcontext primary = nullptr;
    ASSERT_CU(cuDevicePrimaryCtxRetain(&primary, ctx.device));
    ctx.retained = true;
    ASSERT_CU(cuCtxSetCurrent(primary));

    // UE0: TBS 24 bits = 3 bytes (not a multiple of 4). UE1: TBS 64 bits = 8 bytes.
    constexpr uint32_t k_ue0_bits = 24;
    constexpr uint32_t k_ue1_bits = 64;
    constexpr uint32_t k_ue0_payload = pusch_tb_fapi_pack::payload_bytes(k_ue0_bits);
    constexpr uint32_t k_ue1_payload = pusch_tb_fapi_pack::payload_bytes(k_ue1_bits);
    constexpr uint32_t k_ue0_stride  = pusch_tb_fapi_pack::device_stride_bytes(k_ue0_bits);
    constexpr uint32_t k_ue1_stride  = pusch_tb_fapi_pack::device_stride_bytes(k_ue1_bits);
    static_assert(k_ue0_payload == 3);
    static_assert(k_ue0_payload % 4U != 0U);
    static_assert(k_ue0_stride == 8);
    static_assert(k_ue1_payload == 8);
    static_assert(k_ue1_stride == 12);

    constexpr uint8_t k_crc_fill = 0xCC;
    constexpr uint8_t k_pad_fill = 0xDD;
    constexpr std::array<uint8_t, k_ue0_payload> k_ue0_payload_bytes{0xA0, 0xA1, 0xA2};
    constexpr std::array<uint8_t, k_ue1_payload> k_ue1_payload_bytes{
        0xB0, 0xB1, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7};

    std::vector<uint8_t> device_layout(k_ue0_stride + k_ue1_stride, k_pad_fill);
    std::memcpy(device_layout.data(), k_ue0_payload_bytes.data(), k_ue0_payload);
    std::memset(device_layout.data() + k_ue0_payload,
                k_crc_fill,
                pusch_tb_fapi_pack::crc_size_bytes(k_ue0_bits));
    std::memcpy(device_layout.data() + k_ue0_stride, k_ue1_payload_bytes.data(), k_ue1_payload);
    std::memset(device_layout.data() + k_ue0_stride + k_ue1_payload,
                k_crc_fill,
                pusch_tb_fapi_pack::crc_size_bytes(k_ue1_bits));

    CuMem dev{};
    ASSERT_CU(cuMemAlloc(&dev.ptr, device_layout.size()));
    ASSERT_CU(cuMemcpyHtoD(dev.ptr, device_layout.data(), device_layout.size()));

    std::vector<uint8_t> host(k_ue0_payload + k_ue1_payload, uint8_t{0xEE});
    CuStream strm{};
    ASSERT_CU(cuStreamCreate(&strm.stream, CU_STREAM_NON_BLOCKING));

    uint32_t tight_off = 0;
    uint32_t const src_off[2] = {0, k_ue0_stride};
    uint32_t const payload[2] = {k_ue0_payload, k_ue1_payload};
    for (uint32_t u = 0; u < 2; ++u)
    {
        auto const copy = pusch_tb_fapi_pack::take_copy(tight_off, src_off[u], payload[u]);
        ASSERT_CU(cuMemcpyDtoHAsync(host.data() + copy.dst_off,
                                    dev.ptr + copy.src_off,
                                    copy.nbytes,
                                    strm.stream));
    }
    ASSERT_CU(cuStreamSynchronize(strm.stream));

    ASSERT_EQ(tight_off, k_ue0_payload + k_ue1_payload);
    EXPECT_TRUE(std::equal(k_ue0_payload_bytes.begin(), k_ue0_payload_bytes.end(), host.begin()));
    EXPECT_TRUE(std::equal(k_ue1_payload_bytes.begin(),
                           k_ue1_payload_bytes.end(),
                           host.begin() + k_ue0_payload));
    EXPECT_EQ(std::find(host.begin(), host.end(), k_crc_fill), host.end());
    EXPECT_EQ(std::find(host.begin(), host.end(), k_pad_fill), host.end());
}

// SCH-only dest bump (the previous packed D2H loop): skip non-ULSCH UEs
// before advancing dest. A hole cell then steals the next SCH UE's dest.
void map_sch_only_dests(uint16_t       n_ues,
                        int const*     cell_dyn_idx,
                        uint8_t const* pdu_bitmap,
                        uint32_t       n_dests,
                        uint32_t*      dest_by_ue)
{
    int      prev_cell_dyn_idx = -1;
    uint32_t cell_idx          = 0;
    for(uint16_t u = 0; u < n_ues; ++u)
    {
        dest_by_ue[u] = pusch_tb_fapi_pack::NO_PACK_D2H_DEST;
        if((pdu_bitmap[u] & 1U) == 0U)
        {
            continue;
        }
        auto const step = pusch_tb_fapi_pack::step_pack_cell_dest(
            cell_dyn_idx[u], prev_cell_dyn_idx, cell_idx, n_dests);
        dest_by_ue[u] = step.ok ? step.dest_idx : pusch_tb_fapi_pack::NO_PACK_D2H_DEST;
    }
}

TEST(PuschTbFapiPack, PackLoopAllCellsHaveUlsch)
{
    constexpr uint16_t k_n_ues   = 3;
    constexpr uint32_t k_n_dests = 3;
    int const     cell_dyn_idx[k_n_ues] = {0, 1, 2};
    uint8_t const pdu_bitmap[k_n_ues]   = {1, 1, 1};
    uint32_t      dest_by_ue[k_n_ues]{};

    ASSERT_TRUE(pusch_tb_fapi_pack::map_pack_d2h_dests(
        k_n_ues, cell_dyn_idx, pdu_bitmap, true, k_n_dests, dest_by_ue));
    EXPECT_EQ(dest_by_ue[0], 0U);
    EXPECT_EQ(dest_by_ue[1], 1U);
    EXPECT_EQ(dest_by_ue[2], 2U);
}

TEST(PuschTbFapiPack, PackLoopMiddleCellWithoutUlschKeepsDestAligned)
{
    // Cell 1 has UCI-only UEs (no ULSCH). Dest 1 is still that cell's slot;
    // cell 2's ULSCH must land in dest 2, not dest 1.
    constexpr uint16_t k_n_ues   = 4;
    constexpr uint32_t k_n_dests = 3;
    int const     cell_dyn_idx[k_n_ues] = {0, 1, 2, 2};
    uint8_t const pdu_bitmap[k_n_ues]   = {1, 0, 1, 1};
    uint32_t      dest_by_ue[k_n_ues]{};
    uint32_t      sch_only[k_n_ues]{};

    ASSERT_TRUE(pusch_tb_fapi_pack::map_pack_d2h_dests(
        k_n_ues, cell_dyn_idx, pdu_bitmap, true, k_n_dests, dest_by_ue));
    EXPECT_EQ(dest_by_ue[0], 0U);
    EXPECT_EQ(dest_by_ue[1], pusch_tb_fapi_pack::NO_PACK_D2H_DEST);
    EXPECT_EQ(dest_by_ue[2], 2U);
    EXPECT_EQ(dest_by_ue[3], 2U);

    map_sch_only_dests(k_n_ues, cell_dyn_idx, pdu_bitmap, k_n_dests, sch_only);
    EXPECT_EQ(sch_only[2], 1U);
    EXPECT_NE(dest_by_ue[2], sch_only[2]);
}

TEST(PuschTbFapiPack, PackLoopDestOverflowIsError)
{
    constexpr uint16_t k_n_ues   = 3;
    constexpr uint32_t k_n_dests = 2;
    int const     cell_dyn_idx[k_n_ues] = {0, 1, 2};
    uint8_t const pdu_bitmap[k_n_ues]   = {1, 1, 1};
    uint32_t      dest_by_ue[k_n_ues]{};

    EXPECT_FALSE(pusch_tb_fapi_pack::map_pack_d2h_dests(
        k_n_ues, cell_dyn_idx, pdu_bitmap, true, k_n_dests, dest_by_ue));
}

TEST(PuschTbFapiPack, PackLoopSingleBufferIgnoresCellIndex)
{
    constexpr uint16_t k_n_ues = 3;
    int const     cell_dyn_idx[k_n_ues] = {0, 1, 2};
    uint8_t const pdu_bitmap[k_n_ues]   = {1, 0, 1};
    uint32_t      dest_by_ue[k_n_ues]{};

    ASSERT_TRUE(pusch_tb_fapi_pack::map_pack_d2h_dests(
        k_n_ues, cell_dyn_idx, pdu_bitmap, false, 0, dest_by_ue));
    EXPECT_EQ(dest_by_ue[0], 0U);
    EXPECT_EQ(dest_by_ue[1], pusch_tb_fapi_pack::NO_PACK_D2H_DEST);
    EXPECT_EQ(dest_by_ue[2], 0U);
}

}  // namespace
