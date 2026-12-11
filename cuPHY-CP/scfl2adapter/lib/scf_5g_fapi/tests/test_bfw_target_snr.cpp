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

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>

#include "scf_5g_fapi_bfw_snr_mapping.hpp"

namespace {

namespace target_snr = scf_5g_fapi::bfw_target_snr;

TEST(BfwTargetSnrCodec, EncodesSpecifiedMappingAndClamps)
{
    EXPECT_EQ(target_snr::encode(-64.0F), 0U);
    EXPECT_EQ(target_snr::encode(-63.5F), 1U);
    EXPECT_EQ(target_snr::encode(-0.5F), 127U);
    EXPECT_EQ(target_snr::encode(0.0F), 128U);
    EXPECT_EQ(target_snr::encode(20.0F), 168U);
    EXPECT_EQ(target_snr::encode(20.24F), 168U);
    EXPECT_EQ(target_snr::encode(20.25F), 169U);
    EXPECT_EQ(target_snr::encode(63.0F), 254U);
    EXPECT_EQ(target_snr::encode(-100.0F), 0U);
    EXPECT_EQ(target_snr::encode(100.0F), 254U);
}

TEST(BfwTargetSnrCodec, Uses255OnlyForUnavailableValues)
{
    EXPECT_EQ(target_snr::encode(std::nullopt), target_snr::kNotProvidedCode);
    EXPECT_EQ(target_snr::encode(std::numeric_limits<float>::quiet_NaN()),
              target_snr::kNotProvidedCode);
    EXPECT_EQ(target_snr::encode(std::numeric_limits<float>::infinity()),
              target_snr::kNotProvidedCode);
    EXPECT_FALSE(target_snr::decode(target_snr::kNotProvidedCode).has_value());
}

TEST(BfwTargetSnrCodec, RoundTripsEveryProvidedWireCode)
{
    for(uint16_t code = 0; code < target_snr::kNotProvidedCode; ++code)
    {
        const auto decoded = target_snr::decode(static_cast<uint8_t>(code));
        ASSERT_TRUE(decoded.has_value());
        EXPECT_EQ(target_snr::encode(decoded), code);
    }
}

TEST(BfwTargetSnrCodec, UpdatingSnrPreservesUnrelatedHandleBits)
{
    constexpr uint32_t originalHandle{0xAB123456U};
    constexpr uint32_t unrelatedMask{~(target_snr::kHandleMask | target_snr::kPresenceMask)};
    const uint32_t encoded = target_snr::setInHandle(originalHandle, 20.0F);

    EXPECT_EQ(encoded & unrelatedMask, originalHandle & unrelatedMask);
    EXPECT_TRUE(target_snr::isPresentInHandle(encoded));
    EXPECT_EQ(target_snr::codeFromHandle(encoded), 168U);
    const auto decoded = target_snr::decodeFromHandle(encoded);
    ASSERT_TRUE(decoded.has_value());
    EXPECT_FLOAT_EQ(*decoded, 20.0F);
}

TEST(BfwTargetSnrCodec, LegacyZeroInitializedHandleHasNoTarget)
{
    constexpr uint32_t legacyHandle{0x00123400U};

    EXPECT_EQ(target_snr::codeFromHandle(legacyHandle), 0U);
    EXPECT_FALSE(target_snr::isPresentInHandle(legacyHandle));
    EXPECT_FALSE(target_snr::decodeFromHandle(legacyHandle).has_value());
}

TEST(BfwTargetSnrCodec, PresenceFlagDisambiguatesMinus64Db)
{
    constexpr uint32_t originalHandle{0x00123400U};
    const uint32_t encoded = target_snr::setInHandle(originalHandle, -64.0F);

    EXPECT_EQ(target_snr::codeFromHandle(encoded), 0U);
    EXPECT_TRUE(target_snr::isPresentInHandle(encoded));
    ASSERT_TRUE(target_snr::decodeFromHandle(encoded).has_value());
    EXPECT_FLOAT_EQ(*target_snr::decodeFromHandle(encoded), -64.0F);
}

TEST(BfwTargetSnrCodec, UnavailableValueClearsPresenceFlag)
{
    constexpr uint32_t originalHandle{0xAB123457U};
    constexpr uint32_t unrelatedMask{~(target_snr::kHandleMask | target_snr::kPresenceMask)};
    const uint32_t encoded = target_snr::setInHandle(originalHandle, std::nullopt);

    EXPECT_EQ(encoded & unrelatedMask, originalHandle & unrelatedMask);
    EXPECT_EQ(target_snr::codeFromHandle(encoded), target_snr::kNotProvidedCode);
    EXPECT_FALSE(target_snr::isPresentInHandle(encoded));
    EXPECT_FALSE(target_snr::decodeFromHandle(encoded).has_value());
}

TEST(BfwTargetSnrMapping, CompactsAcceptedDlUesAndPreservesOrder)
{
    std::array<float, 8> storage{};
    scf_5g_fapi::DenseBfwSnrWriter writer{storage, 2U};

    const auto first = writer.append(
        target_snr::setInHandle(0x00010000U, 5.0F),
        scf_5g_fapi::BfwSnrDirection::downlink);
    // A dropped middle UE never reaches append().
    const auto third = writer.append(
        target_snr::setInHandle(0x00030000U, 25.0F),
        scf_5g_fapi::BfwSnrDirection::downlink);

    ASSERT_TRUE(first.has_value());
    ASSERT_TRUE(third.has_value());
    EXPECT_EQ(first->index, 2U);
    EXPECT_EQ(third->index, 3U);
    EXPECT_EQ(writer.size(), 2U);
    EXPECT_EQ(writer.data(), &storage[2]);
    EXPECT_FLOAT_EQ(writer.data()[0], 5.0F);
    EXPECT_FLOAT_EQ(writer.data()[1], 25.0F);
}

TEST(BfwTargetSnrMapping, MapsAbsentDlAndAllUlTargetsToNan)
{
    std::array<float, 4> storage{};
    scf_5g_fapi::DenseBfwSnrWriter writer{storage, 0U};

    const auto absentDl = writer.append(
        0x00010000U, scf_5g_fapi::BfwSnrDirection::downlink);
    const auto presentUl = writer.append(
        target_snr::setInHandle(0x00020000U, 15.0F),
        scf_5g_fapi::BfwSnrDirection::uplink);

    ASSERT_TRUE(absentDl.has_value());
    ASSERT_TRUE(presentUl.has_value());
    EXPECT_TRUE(std::isnan(absentDl->value));
    EXPECT_TRUE(std::isnan(presentUl->value));
    EXPECT_TRUE(std::isnan(storage[0]));
    EXPECT_TRUE(std::isnan(storage[1]));
}

TEST(BfwTargetSnrMapping, SupportsMultipleGroupsAndSlotOwnedLifetime)
{
    std::array<float, 6> slotStorage{};
    float* firstGroupView = nullptr;
    {
        scf_5g_fapi::DenseBfwSnrWriter firstGroup{slotStorage, 0U};
        ASSERT_TRUE(firstGroup.append(
            target_snr::setInHandle(0x00010000U, 10.0F),
            scf_5g_fapi::BfwSnrDirection::downlink));
        ASSERT_TRUE(firstGroup.append(
            target_snr::setInHandle(0x00020000U, 20.0F),
            scf_5g_fapi::BfwSnrDirection::downlink));
        firstGroupView = firstGroup.data();
    }

    scf_5g_fapi::DenseBfwSnrWriter secondGroup{slotStorage, 2U};
    ASSERT_TRUE(secondGroup.append(
        target_snr::setInHandle(0x00030000U, 30.0F),
        scf_5g_fapi::BfwSnrDirection::downlink));

    ASSERT_NE(firstGroupView, nullptr);
    EXPECT_FLOAT_EQ(firstGroupView[0], 10.0F);
    EXPECT_FLOAT_EQ(firstGroupView[1], 20.0F);
    EXPECT_EQ(secondGroup.data(), &slotStorage[2]);
    EXPECT_FLOAT_EQ(secondGroup.data()[0], 30.0F);
}

TEST(BfwTargetSnrMapping, ReportsBackingStorageExhaustion)
{
    std::array<float, 1> storage{};
    scf_5g_fapi::DenseBfwSnrWriter writer{storage, 1U};

    EXPECT_FALSE(writer.append(
        target_snr::setInHandle(0x00010000U, 10.0F),
        scf_5g_fapi::BfwSnrDirection::downlink));
    EXPECT_EQ(writer.size(), 0U);
}

TEST(BfwTargetSnrMapping, CommitsBindingAndBaseTogetherOnce)
{
    std::array<float, 6> storage{};
    uint16_t nextBase{2U};
    uint8_t ueCount{};
    const float* groupSnr{};
    scf_5g_fapi::DenseBfwSnrWriter writer{storage, nextBase};

    const auto first = writer.append(target_snr::setInHandle(0U, 5.0F),
                                    scf_5g_fapi::BfwSnrDirection::downlink);
    const auto second = writer.append(target_snr::setInHandle(0U, 25.0F),
                                     scf_5g_fapi::BfwSnrDirection::downlink);
    ASSERT_TRUE(first.has_value());
    ASSERT_TRUE(second.has_value());
    ASSERT_TRUE(writer.commitGroup(ueCount, groupSnr, nextBase));
    EXPECT_EQ(ueCount, 2U);
    EXPECT_EQ(nextBase, 4U);
    ASSERT_EQ(groupSnr, &storage[2]);
    EXPECT_FLOAT_EQ(groupSnr[0], 5.0F);
    EXPECT_FLOAT_EQ(groupSnr[1], 25.0F);
    EXPECT_EQ(first->index, 2U);
    EXPECT_EQ(second->index, 3U);

    EXPECT_FALSE(writer.commitGroup(ueCount, groupSnr, nextBase));
    EXPECT_FALSE(writer.append(target_snr::setInHandle(0U, 30.0F),
                              scf_5g_fapi::BfwSnrDirection::downlink));
    EXPECT_EQ(ueCount, 2U);
    EXPECT_EQ(nextBase, 4U);
    EXPECT_EQ(groupSnr, &storage[2]);
    EXPECT_EQ(writer.size(), 2U);
}

TEST(BfwTargetSnrMapping, FailedCommitLeavesBindingAndBaseUnchanged)
{
    std::array<float, 3> storage{};
    uint8_t ueCount{7U}; // Sentinel binding must survive a rejected commit.
    const float* groupSnr{&storage[2]};
    uint16_t nextBase{1U};
    scf_5g_fapi::DenseBfwSnrWriter writer{storage, nextBase};

    EXPECT_FALSE(writer.commitGroup(ueCount, groupSnr, nextBase)); // Empty group.
    ASSERT_TRUE(writer.append(target_snr::setInHandle(0U, 15.0F),
                              scf_5g_fapi::BfwSnrDirection::downlink));
    nextBase = 2U; // Simulate a mismatched shared base.
    EXPECT_FALSE(writer.commitGroup(ueCount, groupSnr, nextBase));
    EXPECT_EQ(ueCount, 7U);
    EXPECT_EQ(groupSnr, &storage[2]);
    EXPECT_EQ(nextBase, 2U);

    nextBase = 1U;
    EXPECT_TRUE(writer.commitGroup(ueCount, groupSnr, nextBase));
    EXPECT_EQ(ueCount, 1U);
    EXPECT_EQ(groupSnr, &storage[1]);
    EXPECT_EQ(nextBase, 2U);
}

TEST(BfwTargetSnrMapping, BoundsPublishedUeCountAndSharedIndex)
{
    constexpr std::size_t maxUes{std::numeric_limits<uint8_t>::max()};
    std::array<float, maxUes + 1> storage{};
    scf_5g_fapi::DenseBfwSnrWriter writer{storage, 0U};
    for(std::size_t index = 0; index < maxUes; ++index)
    {
        ASSERT_TRUE(writer.append(0U, scf_5g_fapi::BfwSnrDirection::uplink));
    }
    EXPECT_FALSE(writer.append(0U, scf_5g_fapi::BfwSnrDirection::uplink));
    EXPECT_EQ(writer.size(), maxUes);
    EXPECT_FLOAT_EQ(storage.back(), 0.0F);

    // Leave room for a representable next base, not just the current UE index.
    constexpr auto maxIndex{std::numeric_limits<uint16_t>::max()};
    std::array<float, static_cast<std::size_t>(maxIndex) + 1> largeStorage{};
    scf_5g_fapi::DenseBfwSnrWriter lastIndex{largeStorage, maxIndex};
    EXPECT_FALSE(lastIndex.append(0U, scf_5g_fapi::BfwSnrDirection::uplink));
    EXPECT_EQ(lastIndex.size(), 0U);

    scf_5g_fapi::DenseBfwSnrWriter invalidBase{std::span<float>{}, 1U};
    EXPECT_EQ(invalidBase.data(), nullptr);
    EXPECT_FALSE(invalidBase.append(0U, scf_5g_fapi::BfwSnrDirection::downlink));
}

} // namespace
