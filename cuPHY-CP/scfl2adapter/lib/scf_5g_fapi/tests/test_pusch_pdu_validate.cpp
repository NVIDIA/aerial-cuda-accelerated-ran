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

/**
 * @file test_pusch_pdu_validate.cpp
 * @brief Host tests for the PUSCH field and size checks and the UL_TTI.request PDU walk.
 */

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "aerial/casts/casts.hpp"
#include "scf_5g_fapi.h"
#include "scf_5g_fapi_ul_validate.hpp"

namespace {

/**
 * Build a PUSCH PDU that passes validate_pusch_pdu.
 *
 * @return A PDU whose fields the checker accepts.
 */
[[nodiscard]] scf_fapi_pusch_pdu_t valid_pusch_pdu()
{
    scf_fapi_pusch_pdu_t pdu{};
    pdu.rnti = 0;
    pdu.bwp.bwp_size = 273;
    pdu.bwp.bwp_start = 0;
    pdu.bwp.scs = 1;
    pdu.mcs_index = 5;
    pdu.mcs_table = 0;
    pdu.transform_precoding = 1;
    pdu.num_of_layers = 1;
    pdu.ul_dmrs_sym_pos = 0x0004;
    pdu.ul_dmrs_scrambling_id = 100;
    pdu.dmrs_config_type = 0;
    pdu.pusch_identity = 7;
    pdu.scid = 0;
    pdu.num_dmrs_cdm_groups_no_data = 1;
    pdu.dmrs_ports = 1;
    pdu.resource_alloc = 1;
    pdu.rb_start = 0;
    pdu.rb_size = 50;
    pdu.start_symbol_index = 2;
    pdu.num_of_symbols = 12;
    return pdu;
}

} // namespace

TEST(ValidatePuschPdu, RntiZero_Accepted)
{
    const auto pdu = valid_pusch_pdu();
    EXPECT_EQ(validate_pusch_pdu(pdu), VALID_FAPI_PDU);
}

TEST(ValidatePuschPdu, RntiNonZero_Rejected)
{
    auto pdu = valid_pusch_pdu();
    pdu.rnti = 80;
    EXPECT_EQ(validate_pusch_pdu(pdu), INVALID_FAPI_PDU);
}

TEST(ValidatePuschPdu, BwpSizeOutOfRange_Rejected)
{
    for (const uint16_t bwp_size : {uint16_t{0}, uint16_t{276}})
    {
        auto pdu = valid_pusch_pdu();
        pdu.bwp.bwp_size = bwp_size;
        EXPECT_EQ(validate_pusch_pdu(pdu), INVALID_FAPI_PDU) << bwp_size;
    }
}

TEST(ValidatePuschPdu, BwpStartOutOfRange_Rejected)
{
    auto pdu = valid_pusch_pdu();
    pdu.bwp.bwp_start = 275;
    EXPECT_EQ(validate_pusch_pdu(pdu), INVALID_FAPI_PDU);
}

TEST(ValidatePuschPdu, ScsOutOfRange_Rejected)
{
    auto pdu = valid_pusch_pdu();
    pdu.bwp.scs = 4;
    EXPECT_EQ(validate_pusch_pdu(pdu), INVALID_FAPI_PDU);
}

TEST(ValidatePuschPdu, McsIndexOutOfRange_Rejected)
{
    auto pdu = valid_pusch_pdu();
    pdu.mcs_index = 32;
    EXPECT_EQ(validate_pusch_pdu(pdu), INVALID_FAPI_PDU);
}

TEST(ValidatePuschPdu, McsTableOutOfRange_Rejected)
{
    for (const uint8_t mcs_table : {uint8_t{3}, uint8_t{6}})
    {
        auto pdu = valid_pusch_pdu();
        pdu.mcs_table = mcs_table;
        EXPECT_EQ(validate_pusch_pdu(pdu), INVALID_FAPI_PDU) << static_cast<int>(mcs_table);
    }
}

TEST(ValidatePuschPdu, TransformPrecodingOutOfRange_Rejected)
{
    auto pdu = valid_pusch_pdu();
    pdu.transform_precoding = 2;
    EXPECT_EQ(validate_pusch_pdu(pdu), INVALID_FAPI_PDU);
}

TEST(ValidatePuschPdu, LayersOutOfRange_Rejected)
{
    for (const uint8_t layers : {uint8_t{0}, uint8_t{5}})
    {
        auto pdu = valid_pusch_pdu();
        pdu.num_of_layers = layers;
        EXPECT_EQ(validate_pusch_pdu(pdu), INVALID_FAPI_PDU) << static_cast<int>(layers);
    }
}

TEST(ValidatePuschPdu, DmrsSymPosZero_Rejected)
{
    auto pdu = valid_pusch_pdu();
    pdu.ul_dmrs_sym_pos = 0;
    EXPECT_EQ(validate_pusch_pdu(pdu), INVALID_FAPI_PDU);
}

TEST(ValidatePuschPdu, ResourceAllocUnsupported_Rejected)
{
    auto pdu = valid_pusch_pdu();
    pdu.resource_alloc = 2;
    EXPECT_EQ(validate_pusch_pdu(pdu), INVALID_FAPI_PDU);
}

TEST(ValidatePuschPdu, ResourceAllocType1ExceedsBwp_Rejected)
{
    auto pdu = valid_pusch_pdu();
    pdu.bwp.bwp_size = 50;
    pdu.rb_start = 25;
    pdu.rb_size = 50;
    EXPECT_EQ(validate_pusch_pdu(pdu), INVALID_FAPI_PDU);
}

namespace {

/**
 * Set rb_bitmap to exactly the RBs [first, first + count).
 *
 * @param[in,out] pdu   PUSCH PDU whose bitmap is rewritten.
 * @param[in]     first First RB of the BWP to set.
 * @param[in]     count Number of RBs to set.
 */
void set_rb_bitmap(scf_fapi_pusch_pdu_t& pdu, const uint32_t first, const uint32_t count)
{
    std::memset(pdu.rb_bitmap, 0, sizeof(pdu.rb_bitmap));
    for (uint32_t rb = first; rb < first + count; ++rb)
    {
        pdu.rb_bitmap[rb / 8u] = static_cast<uint8_t>(pdu.rb_bitmap[rb / 8u] | (1u << (rb % 8u)));
    }
}

} // namespace

TEST(ValidatePuschPdu, ResourceAllocType0InRange_Accepted)
{
    auto pdu = valid_pusch_pdu();
    pdu.resource_alloc = 0;
    set_rb_bitmap(pdu, pdu.rb_start, pdu.rb_size);
    EXPECT_EQ(validate_pusch_pdu(pdu), VALID_FAPI_PDU);
}

TEST(ValidatePuschPdu, ResourceAllocType0BitmapMismatch_Rejected)
{
    auto pdu = valid_pusch_pdu();
    pdu.resource_alloc = 0;
    pdu.rb_start = 10;
    pdu.rb_size = 20;

    set_rb_bitmap(pdu, 0u, 0u);      // empty bitmap
    EXPECT_EQ(validate_pusch_pdu(pdu), INVALID_FAPI_PDU);

    set_rb_bitmap(pdu, 10u, 19u);    // one RB short
    EXPECT_EQ(validate_pusch_pdu(pdu), INVALID_FAPI_PDU);

    set_rb_bitmap(pdu, 10u, 20u);    // non-contiguous: extra RB outside the range
    pdu.rb_bitmap[5] = static_cast<uint8_t>(pdu.rb_bitmap[5] | 0x01u);
    EXPECT_EQ(validate_pusch_pdu(pdu), INVALID_FAPI_PDU);
}

TEST(ValidatePuschPdu, ResourceAllocType1IgnoresBitmap)
{
    auto pdu = valid_pusch_pdu();
    set_rb_bitmap(pdu, 0u, 0u);
    EXPECT_EQ(validate_pusch_pdu(pdu), VALID_FAPI_PDU);
}

TEST(ValidatePuschPdu, ResourceAllocType0ExceedsBwp_Rejected)
{
    auto pdu = valid_pusch_pdu();
    pdu.resource_alloc = 0;
    pdu.bwp.bwp_size = 50;
    pdu.rb_start = 25;
    pdu.rb_size = 50;
    EXPECT_EQ(validate_pusch_pdu(pdu), INVALID_FAPI_PDU);
}

TEST(ValidatePuschPdu, BwpStartPlusSizeExceedsCarrier_Rejected)
{
    auto pdu = valid_pusch_pdu();
    pdu.bwp.bwp_start = 100;
    pdu.bwp.bwp_size = 200;
    EXPECT_EQ(validate_pusch_pdu(pdu), INVALID_FAPI_PDU);
}

TEST(ValidatePuschPdu, StartSymbolOutOfRange_Rejected)
{
    auto pdu = valid_pusch_pdu();
    pdu.start_symbol_index = 14;
    EXPECT_EQ(validate_pusch_pdu(pdu), INVALID_FAPI_PDU);
}

TEST(ValidatePuschPdu, NumSymbolsOutOfRange_Rejected)
{
    auto pdu = valid_pusch_pdu();
    pdu.num_of_symbols = 0;
    EXPECT_EQ(validate_pusch_pdu(pdu), INVALID_FAPI_PDU);

    // valid_pusch_pdu starts at symbol 2, so 14 symbols runs past the slot.
    pdu = valid_pusch_pdu();
    pdu.num_of_symbols = 14;
    EXPECT_EQ(validate_pusch_pdu(pdu), INVALID_FAPI_PDU);
}

TEST(ValidatePuschPdu, FullSlotAllocation_Accepted)
{
    auto pdu = valid_pusch_pdu();
    pdu.start_symbol_index = 0;
    pdu.num_of_symbols = OFDM_SYMBOLS_PER_SLOT;
    EXPECT_EQ(validate_pusch_pdu(pdu), VALID_FAPI_PDU);
}

TEST(ValidatePuschPdu, PuschDataRvIndexOutOfRange_Rejected)
{
    std::vector<uint8_t> buf(sizeof(scf_fapi_pusch_pdu_t) + sizeof(scf_fapi_pusch_data_t));
    auto* pdu = reinterpret_cast<scf_fapi_pusch_pdu_t*>(buf.data());
    *pdu = valid_pusch_pdu();
    pdu->pdu_bitmap = 0x01;
    auto* data = reinterpret_cast<scf_fapi_pusch_data_t*>(pdu->payload);
    std::memset(data, 0, sizeof(scf_fapi_pusch_data_t));
    data->rv_index = 4;
    EXPECT_EQ(validate_pusch_pdu(*pdu), INVALID_FAPI_PDU);
}

TEST(ValidatePuschPdu, ReturnsOnFirstFailure)
{
    auto pdu = valid_pusch_pdu();
    pdu.rnti = 80;
    pdu.bwp.bwp_size = 0;
    EXPECT_EQ(validate_pusch_pdu(pdu), INVALID_FAPI_PDU);
}

TEST(ValidatePuschPdu, CsiPart2Encoding_Accepted)
{
    std::vector<uint8_t> buf(sizeof(scf_fapi_pusch_pdu_t) + sizeof(scf_fapi_pusch_uci_t));
    auto* pdu = reinterpret_cast<scf_fapi_pusch_pdu_t*>(buf.data());
    *pdu = valid_pusch_pdu();
    pdu->pdu_bitmap = 0x02;
    auto* uci = reinterpret_cast<scf_fapi_pusch_uci_t*>(pdu->payload);
    std::memset(uci, 0, sizeof(*uci));
#ifdef SCF_FAPI_10_04
    uci->flag_csi_part2 = std::numeric_limits<uint16_t>::max();
    EXPECT_EQ(validate_pusch_pdu(*pdu), VALID_FAPI_PDU);
#else
    // 255 is the 10.02 rank-decode-off sentinel. 0x0104 packs offset 4, size 1.
    for (const uint16_t csi2 : {uint16_t{0}, uint16_t{255}, uint16_t{0x0104}})
    {
        uci->csi_part_2_bit_length = csi2;
        EXPECT_EQ(validate_pusch_pdu(*pdu), VALID_FAPI_PDU) << csi2;
    }
    uci->csi_part_2_bit_length = 1707;
    EXPECT_EQ(validate_pusch_pdu(*pdu), INVALID_FAPI_PDU);
#endif
}

TEST(ValidatePuschPdu, UciBitLengthsUpToFapiLimit)
{
    std::vector<uint8_t> buf(sizeof(scf_fapi_pusch_pdu_t) + sizeof(scf_fapi_pusch_uci_t));
    auto* pdu = aerial::casts::assume_cast<scf_fapi_pusch_pdu_t>(buf.data());
    *pdu = valid_pusch_pdu();
    pdu->pdu_bitmap = 0x02;
    auto* uci = aerial::casts::assume_cast<scf_fapi_pusch_uci_t>(buf.data() + sizeof(scf_fapi_pusch_pdu_t));
    constexpr auto LAST_VALID = static_cast<uint16_t>(scf_5g_fapi::UCI_BIT_LEN_LIMIT - 1u);

    uci->harq_ack_bit_length = LAST_VALID;
    uci->csi_part_1_bit_length = LAST_VALID;
    EXPECT_EQ(validate_pusch_pdu(*pdu), VALID_FAPI_PDU);

    uci->harq_ack_bit_length = scf_5g_fapi::UCI_BIT_LEN_LIMIT;
    EXPECT_EQ(validate_pusch_pdu(*pdu), INVALID_FAPI_PDU);

    uci->harq_ack_bit_length = 0;
    uci->csi_part_1_bit_length = scf_5g_fapi::UCI_BIT_LEN_LIMIT;
    EXPECT_EQ(validate_pusch_pdu(*pdu), INVALID_FAPI_PDU);
}

// ---------------------------------------------------------------------------
// Bounds checks on the PUSCH PDU body and on the UL_TTI.request PDU walk
// ---------------------------------------------------------------------------

namespace {

/// Mask bit that enables the PUSCH checks in validate_ul_tti_req.
constexpr uint64_t PUSCH_CHECK_MASK = 1ULL << slot_command_api::channel_type::PUSCH;

/// pdu_size of one PUSCH PDU with no optional sections, generic header included.
constexpr uint16_t PUSCH_PDU_SIZE =
    static_cast<uint16_t>(sizeof(scf_fapi_generic_pdu_info_t) + sizeof(scf_fapi_pusch_pdu_t));

/**
 * Build a UL_TTI.request holding one valid PUSCH PDU with no optional sections.
 *
 * @param[in] pdu_size Value written to the generic header's pdu_size field.
 * @return Message bytes. The PDU array starts at sizeof(scf_fapi_ul_tti_req_t)
 *         and holds exactly PUSCH_PDU_SIZE bytes.
 */
[[nodiscard]] std::vector<uint8_t> ul_tti_with_one_pusch(const uint16_t pdu_size)
{
    std::vector<uint8_t> buf(sizeof(scf_fapi_ul_tti_req_t) + PUSCH_PDU_SIZE);
    auto* req = aerial::casts::assume_cast<scf_fapi_ul_tti_req_t>(buf.data());
    req->num_pdus = 1;
    auto* hdr = aerial::casts::assume_cast<scf_fapi_generic_pdu_info_t>(
        buf.data() + sizeof(scf_fapi_ul_tti_req_t));
    hdr->pdu_type = UL_TTI_PDU_TYPE_PUSCH;
    hdr->pdu_size = pdu_size;
    const auto pdu = valid_pusch_pdu();
    std::memcpy(buf.data() + sizeof(scf_fapi_ul_tti_req_t) + sizeof(scf_fapi_generic_pdu_info_t),
                &pdu, sizeof(pdu));
    return buf;
}

/**
 * Bytes after the UL_TTI.request header in @p buf.
 *
 * @param[in] buf Message built by ul_tti_with_one_pusch.
 * @return Payload length passed to validate_ul_tti_req.
 */
[[nodiscard]] std::size_t payload_bytes(const std::vector<uint8_t>& buf)
{
    return buf.size() - sizeof(scf_fapi_ul_tti_req_t);
}

/// One optional PUSCH section and the pdu_bitmap bit that advertises it.
struct PuschSectionCase
{
    uint16_t    pdu_bitmap;          //!< Bit that advertises the section.
    uint8_t     transform_precoding; //!< 0 enables transform precoding (dftsOfdm).
    std::size_t section_bytes;       //!< Size of the advertised section.
};

} // namespace

TEST(ValidatePuschPduSize, FixedFieldsMustFit)
{
    auto pdu = valid_pusch_pdu();
    pdu.pdu_bitmap = 0;
    EXPECT_EQ(validate_pusch_pdu_size(pdu, sizeof(pdu)), VALID_FAPI_PDU);
    EXPECT_EQ(validate_pusch_pdu_size(pdu, sizeof(pdu) - 1u), INVALID_FAPI_PDU);
    EXPECT_EQ(validate_pusch_pdu_size(pdu, 0u), INVALID_FAPI_PDU);
}

TEST(ValidatePuschPduSize, EachAdvertisedSectionMustFit)
{
    const std::array cases{
        PuschSectionCase{0x01, 1, sizeof(scf_fapi_pusch_data_t)},
        PuschSectionCase{0x02, 1, sizeof(scf_fapi_pusch_uci_t)},
        PuschSectionCase{0x08, 0, sizeof(scf_fapi_pusch_dftsofdm_t)},
    };
    for (const auto& c : cases)
    {
        auto pdu = valid_pusch_pdu();
        pdu.pdu_bitmap = c.pdu_bitmap;
        pdu.transform_precoding = c.transform_precoding;
        const std::size_t full = sizeof(pdu) + c.section_bytes;
        EXPECT_EQ(validate_pusch_pdu_size(pdu, full), VALID_FAPI_PDU) << c.pdu_bitmap;
        EXPECT_EQ(validate_pusch_pdu_size(pdu, full - 1u), INVALID_FAPI_PDU) << c.pdu_bitmap;
    }
}

TEST(ValidatePuschPduSize, DftsOfdmNotNeededWithoutTransformPrecoding)
{
    auto pdu = valid_pusch_pdu();
    pdu.pdu_bitmap = 0x08;
    pdu.transform_precoding = 1;
    EXPECT_EQ(validate_pusch_pdu_size(pdu, sizeof(pdu)), VALID_FAPI_PDU);
}

TEST(ValidateUlTtiReq, OnePuschPdu_Accepted)
{
    auto buf = ul_tti_with_one_pusch(PUSCH_PDU_SIZE);
    auto& req = *aerial::casts::assume_cast<scf_fapi_ul_tti_req_t>(buf.data());
    EXPECT_EQ(validate_ul_tti_req(req, PUSCH_CHECK_MASK, payload_bytes(buf)), VALID_FAPI_PDU);
}

TEST(ValidateUlTtiReq, PduSizeOutsidePayload_Rejected)
{
    // Zero (would never advance), below the generic header, and past the payload end.
    for (const uint16_t pdu_size : {uint16_t{0}, uint16_t{3}, static_cast<uint16_t>(PUSCH_PDU_SIZE + 1u)})
    {
        auto buf = ul_tti_with_one_pusch(pdu_size);
        auto& req = *aerial::casts::assume_cast<scf_fapi_ul_tti_req_t>(buf.data());
        EXPECT_EQ(validate_ul_tti_req(req, PUSCH_CHECK_MASK, payload_bytes(buf)), INVALID_FAPI_PDU)
            << pdu_size;
    }
}

TEST(ValidateUlTtiReq, TruncatedPduHeader_Rejected)
{
    auto buf = ul_tti_with_one_pusch(PUSCH_PDU_SIZE);
    auto& req = *aerial::casts::assume_cast<scf_fapi_ul_tti_req_t>(buf.data());
    EXPECT_EQ(validate_ul_tti_req(req, PUSCH_CHECK_MASK, sizeof(scf_fapi_generic_pdu_info_t) - 1u),
              INVALID_FAPI_PDU);
}

TEST(ValidateUlTtiReq, PuschBodyShorterThanFixedFields_Rejected)
{
    const auto short_size = static_cast<uint16_t>(PUSCH_PDU_SIZE - 1u);
    auto buf = ul_tti_with_one_pusch(short_size);
    auto& req = *aerial::casts::assume_cast<scf_fapi_ul_tti_req_t>(buf.data());
    EXPECT_EQ(validate_ul_tti_req(req, PUSCH_CHECK_MASK, payload_bytes(buf)), INVALID_FAPI_PDU);
}
