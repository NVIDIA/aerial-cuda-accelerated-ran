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

// nv_ipc_get_sfn_slot() must report SFN_SLOT_INVALID for the vendor CV_MEM_BANK_CONFIG.req/.resp
// messages: they sit above SCF_FAPI_RESV_1_END but their body does not start with an SFN/slot, so
// reading one returns payload bytes (e.g. numUes/RNTI/reportType decoded as SFN 258.512).

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>

#include "nv_ipc.h"
#include "nv_ipc_utils.h"

namespace
{

// Message IDs from scf_5g_fapi.h (kept numeric so this test does not pull in the FAPI headers).
constexpr int32_t kParamRequest        = 0x00;
constexpr int32_t kConfigRequest       = 0x02;
constexpr int32_t kErrorIndication     = 0x07;
constexpr int32_t kDlTtiRequest        = 0x80;
constexpr int32_t kSlotResponse        = 0x8F;
constexpr int32_t kUlBfwCviRequest     = 0x91;
constexpr int32_t kCvMemBankConfigReq  = 0x92;
constexpr int32_t kCvMemBankConfigResp = 0x93;

// scf_fapi_header_t (2B) + scf_fapi_body_header_t (type_id 2B + length 4B): the SFN/slot, when the
// message has one, starts at this offset.
constexpr std::size_t kSfnSlotOffset = 8;

struct TestMsg
{
    std::array<uint8_t, 64> buf{};
    nv_ipc_msg_t            msg{};

    explicit TestMsg(const int32_t msg_id)
    {
        msg.msg_id  = msg_id;
        msg.cell_id = 0;
        msg.msg_buf = buf.data();
        msg.msg_len = static_cast<int32_t>(buf.size());
    }

    void set_u16(const std::size_t offset, const uint16_t value)
    {
        std::memcpy(buf.data() + offset, &value, sizeof(value));
    }
};

} // namespace

TEST(NvIpcGetSfnSlot, SlotMessageReturnsSfnSlotFromBody)
{
    TestMsg m(kDlTtiRequest);
    m.set_u16(kSfnSlotOffset, 123);
    m.set_u16(kSfnSlotOffset + 2, 17);

    const sfn_slot_t ss = nv_ipc_get_sfn_slot(&m.msg);
    EXPECT_EQ(ss.u16.sfn, 123);
    EXPECT_EQ(ss.u16.slot, 17);
}

TEST(NvIpcGetSfnSlot, ReservedRange2SlotMessagesStillCarrySfnSlot)
{
    for (const int32_t msg_id : {kSlotResponse, kUlBfwCviRequest})
    {
        TestMsg m(msg_id);
        m.set_u16(kSfnSlotOffset, 40);
        m.set_u16(kSfnSlotOffset + 2, 9);

        const sfn_slot_t ss = nv_ipc_get_sfn_slot(&m.msg);
        EXPECT_EQ(ss.u16.sfn, 40) << "msg_id=0x" << std::hex << msg_id;
        EXPECT_EQ(ss.u16.slot, 9) << "msg_id=0x" << std::hex << msg_id;
    }
}

TEST(NvIpcGetSfnSlot, ErrorIndicationReturnsSfnSlotFromBody)
{
    TestMsg m(kErrorIndication);
    m.set_u16(kSfnSlotOffset, 5);
    m.set_u16(kSfnSlotOffset + 2, 6);

    const sfn_slot_t ss = nv_ipc_get_sfn_slot(&m.msg);
    EXPECT_EQ(ss.u16.sfn, 5);
    EXPECT_EQ(ss.u16.slot, 6);
}

TEST(NvIpcGetSfnSlot, NonSlotConfigMessagesAreInvalid)
{
    for (const int32_t msg_id : {kParamRequest, kConfigRequest})
    {
        TestMsg m(msg_id);
        EXPECT_EQ(nv_ipc_get_sfn_slot(&m.msg).u32, SFN_SLOT_INVALID) << "msg_id=0x" << std::hex << msg_id;
    }
}

// Reproduces the bug: CV_MEM_BANK_CONFIG.req payload = numUes=2, then ue_cv_info{rnti=1, reportType=2}.
// The old code read those bytes as SFN 258 / slot 512.
TEST(NvIpcGetSfnSlot, CvMemBankConfigRequestIsInvalidNotPayloadBytes)
{
    TestMsg m(kCvMemBankConfigReq);
    m.buf[kSfnSlotOffset]     = 2;    // numUes
    m.buf[kSfnSlotOffset + 1] = 1;    // rnti (low byte)
    m.buf[kSfnSlotOffset + 2] = 0;    // rnti (high byte)
    m.buf[kSfnSlotOffset + 3] = 2;    // reportType

    EXPECT_EQ(nv_ipc_get_sfn_slot(&m.msg).u32, SFN_SLOT_INVALID);
}

TEST(NvIpcGetSfnSlot, CvMemBankConfigResponseIsInvalid)
{
    TestMsg m(kCvMemBankConfigResp);
    m.buf[kSfnSlotOffset] = 0; // error_code; the following bytes are not part of the message

    EXPECT_EQ(nv_ipc_get_sfn_slot(&m.msg).u32, SFN_SLOT_INVALID);
}
