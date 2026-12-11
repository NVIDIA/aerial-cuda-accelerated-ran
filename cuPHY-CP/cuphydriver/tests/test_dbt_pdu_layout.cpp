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

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

#include <gtest/gtest.h>

#include "dbt_pdu_layout.hpp"

namespace {

// Static beam ID range used by the cuphycontroller configs: IDs 1..1024.
constexpr std::uint16_t BEAM_ID_FIRST = 1;
constexpr std::uint16_t BEAM_ID_LAST = 1024;
constexpr nv::StaticBeamIdRange STATIC_BEAM_IDS{.first = BEAM_ID_FIRST, .last = BEAM_ID_LAST};

// Weights per beam the static SE11 sender reads (NUM_GNB_TX_RX_ANT_PORTS).
constexpr std::size_t STATIC_BFW_PORTS = 64;

/// One DBT beam entry: beamIdx followed by num_txrus (re, im) pairs.
struct Beam {
    std::uint16_t id{};
    std::int16_t re{};
    std::int16_t im{};
};

/// Append @p value to @p out in host byte order, as L2 packs DBT fields.
void append_u16(std::vector<std::uint8_t>& out, const std::uint16_t value)
{
    std::uint8_t bytes[sizeof(value)]{};
    std::memcpy(bytes, &value, sizeof(value));
    out.insert(out.end(), bytes, bytes + sizeof(value));
}

/// DBT PDU with every TXRU of a beam carrying the same (re, im) weight.
[[nodiscard]] std::vector<std::uint8_t> make_dbt_pdu(const std::uint16_t num_txrus, const std::vector<Beam>& beams)
{
    std::vector<std::uint8_t> pdu;
    append_u16(pdu, static_cast<std::uint16_t>(beams.size()));
    append_u16(pdu, num_txrus);
    for (const Beam& beam : beams)
    {
        append_u16(pdu, beam.id);
        for (std::uint16_t txru = 0; txru < num_txrus; ++txru)
        {
            append_u16(pdu, static_cast<std::uint16_t>(beam.re));
            append_u16(pdu, static_cast<std::uint16_t>(beam.im));
        }
    }
    return pdu;
}

/// DBT header only: numDigBeams and numTXRUs with no beam entries behind them.
[[nodiscard]] std::vector<std::uint8_t> make_dbt_header(const std::uint16_t num_beams, const std::uint16_t num_txrus)
{
    std::vector<std::uint8_t> pdu;
    append_u16(pdu, num_beams);
    append_u16(pdu, num_txrus);
    return pdu;
}

TEST(DbtPduLayout, AcceptsWellFormedPduAndReportsShape)
{
    // 2 beams x 4 TXRUs: 4 header + 2 x (2 beamIdx + 4 x 4 weight) = 40 bytes.
    const auto pdu = make_dbt_pdu(4, {{1, 100, -100}, {2, 200, -200}});
    ASSERT_EQ(pdu.size(), 40u);

    const auto layout = nv::validate_dbt_pdu(pdu, STATIC_BEAM_IDS);
    ASSERT_TRUE(layout.has_value());
    EXPECT_EQ(layout->num_beams, 2u);
    EXPECT_EQ(layout->num_txrus, 4u);
    EXPECT_EQ(layout->beam_stride_bytes(), 18u);
    EXPECT_EQ(layout->beam_offset(0), 4u);
    EXPECT_EQ(layout->beam_offset(1), 22u);
    EXPECT_EQ(layout->weights_offset(1), 24u);
    EXPECT_EQ(nv::read_dbt_u16(pdu, layout->beam_offset(1)), 2u);
}

TEST(DbtPduLayout, AcceptsHeaderWithNoBeams)
{
    const auto pdu = make_dbt_header(0, 64);

    const auto layout = nv::validate_dbt_pdu(pdu, STATIC_BEAM_IDS);
    ASSERT_TRUE(layout.has_value());
    EXPECT_EQ(layout->num_beams, 0u);
}

class DbtPduTooShort : public ::testing::TestWithParam<std::size_t> {};

TEST_P(DbtPduTooShort, RejectsBufferShorterThanHeader)
{
    const auto full = make_dbt_header(0, 64);
    const std::span<const std::uint8_t> pdu{full.data(), GetParam()};

    const auto layout = nv::validate_dbt_pdu(pdu, STATIC_BEAM_IDS);
    ASSERT_FALSE(layout.has_value());
    EXPECT_EQ(layout.error().error, nv::DbtPduError::TooShort);
    EXPECT_EQ(layout.error().value, 4u);
}

// The header is numDigBeams + numTXRUs: 4 bytes.
INSTANTIATE_TEST_SUITE_P(HeaderLengths, DbtPduTooShort, ::testing::Values(0u, 1u, 3u));

TEST(DbtPduLayout, RejectsPduOneByteShortOfItsBeams)
{
    const auto full = make_dbt_pdu(4, {{1, 1, 1}, {2, 2, 2}});
    const std::span<const std::uint8_t> pdu{full.data(), full.size() - 1};

    const auto layout = nv::validate_dbt_pdu(pdu, STATIC_BEAM_IDS);
    ASSERT_FALSE(layout.has_value());
    EXPECT_EQ(layout.error().error, nv::DbtPduError::Truncated);
    EXPECT_EQ(layout.error().value, 40u);
}

TEST(DbtPduLayout, RejectsHeaderClaimingMoreThanTheBufferWithoutWrapping)
{
    // numDigBeams = numTXRUs = 65535: 4 + 65535 x (2 + 65535 x 4) = 17'179'475'974 bytes,
    // more than 32 bits can hold.
    const auto pdu = make_dbt_header(65535, 65535);

    const auto layout = nv::validate_dbt_pdu(pdu, STATIC_BEAM_IDS);
    ASSERT_FALSE(layout.has_value());
    EXPECT_EQ(layout.error().error, nv::DbtPduError::Truncated);
    EXPECT_EQ(layout.error().value, 17'179'475'974u);
}

struct BeamIdCase {
    std::uint16_t beam_id;
    bool accepted;
};

class DbtPduBeamId : public ::testing::TestWithParam<BeamIdCase> {};

TEST_P(DbtPduBeamId, AcceptsOnlyIdsInsideTheStaticRange)
{
    const auto [beam_id, accepted] = GetParam();
    const auto pdu = make_dbt_pdu(4, {{beam_id, 1, 1}});

    const auto layout = nv::validate_dbt_pdu(pdu, STATIC_BEAM_IDS);
    EXPECT_EQ(layout.has_value(), accepted);
    if (!accepted)
    {
        ASSERT_FALSE(layout.has_value());
        EXPECT_EQ(layout.error().error, nv::DbtPduError::BeamIdOutOfRange);
        EXPECT_EQ(layout.error().value, beam_id);
    }
}

INSTANTIATE_TEST_SUITE_P(RangeEdges, DbtPduBeamId,
                         ::testing::Values(BeamIdCase{0, false},
                                           BeamIdCase{BEAM_ID_FIRST, true},
                                           BeamIdCase{BEAM_ID_LAST, true},
                                           BeamIdCase{BEAM_ID_LAST + 1, false}));

TEST(DbtPduLayout, RejectsWholePduWhenALaterBeamIdIsOutOfRange)
{
    // The first beam is valid; validation must still reject the PDU so nothing gets stored.
    const auto pdu = make_dbt_pdu(4, {{1, 1, 1}, {2, 2, 2}, {BEAM_ID_LAST + 1, 3, 3}});

    const auto layout = nv::validate_dbt_pdu(pdu, STATIC_BEAM_IDS);
    ASSERT_FALSE(layout.has_value());
    EXPECT_EQ(layout.error().error, nv::DbtPduError::BeamIdOutOfRange);
    EXPECT_EQ(layout.error().value, BEAM_ID_LAST + 1u);
}

struct WeightBytesCase {
    std::uint16_t num_txrus;
    std::size_t bytes;
};

class StaticBeamWeightBytes : public ::testing::TestWithParam<WeightBytesCase> {};

TEST_P(StaticBeamWeightBytes, PadsToTheStaticSe11PortCount)
{
    const auto [num_txrus, bytes] = GetParam();
    EXPECT_EQ(nv::static_beam_weight_bytes(num_txrus, STATIC_BFW_PORTS), bytes);
}

// 4 bytes per (re, im) weight: fewer than 64 TXRUs pad to 64 x 4 = 256 bytes; more keep all.
INSTANTIATE_TEST_SUITE_P(TxruCounts, StaticBeamWeightBytes,
                         ::testing::Values(WeightBytesCase{0, 256u},
                                           WeightBytesCase{4, 256u},
                                           WeightBytesCase{64, 256u},
                                           WeightBytesCase{128, 512u}));

} // namespace
