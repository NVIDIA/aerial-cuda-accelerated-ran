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

#include "ch_est/ml_chest/ml_chest_batch_assembler.hpp"

#include <array>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <tuple>
#include <thread>
#include <type_traits>

#include "gtest/gtest.h"
#include "nvlog.hpp"

namespace {

using Group = cuphyPuschRxUeGrpPrms_t;
using ScratchBytes = std::array<std::byte, 16>;

TEST(MlBasedEarlyHarqSelection, CompactsOnlyFirstOccasionWithoutChangingFullslotIndices)
{
    ch_est::MlBasedSlotStaging staging{};
    // Interleaved (layer, occasion) entries in each plan, with one or two layers.
    uint32_t offset{};
    for (uint32_t plan = 0; plan < ch_est::kMlBasedPlanCount; ++plan) {
        const uint32_t layers = plan % 2 + 1;
        staging.planOffset[plan] = offset;
        staging.planCount[plan] = 2 * layers;
        staging.firstOccasionCount[plan] = layers;
        for (uint32_t entry = 0; entry < layers; ++entry) {
            staging.firstOccasionIndices[offset + entry] = offset + 2 * entry;
        }
        ch_est::MlBasedWrapperArgs args{};
        args.staging = &staging;
        args.planIndex = plan;
        EXPECT_EQ(args.activeCount(), 2 * layers);
        for (uint32_t entry = 0; entry < args.activeCount(); ++entry) {
            EXPECT_EQ(args.descriptorIndex(entry), offset + entry);
        }
        args.phase = ch_est::MlBasedSamplePhase::firstOccasion;
        EXPECT_EQ(args.activeCount(), layers);
        for (uint32_t entry = 0; entry < args.activeCount(); ++entry) {
            EXPECT_EQ(args.descriptorIndex(entry), offset + 2 * entry);
        }
        offset += 2 * layers;
    }
    // Empty and all-MMSE slots cannot reuse the previous slot's ready entries.
    staging = {};
    ch_est::MlBasedWrapperArgs empty{};
    empty.staging = &staging;
    empty.phase = ch_est::MlBasedSamplePhase::firstOccasion;
    EXPECT_EQ(empty.activeCount(), 0U);
}

// validateGroups only inspects address values; these are not tensor backing stores.
// Never construct the assembler or call setup(): those paths require device storage.
struct HostScratch final {
    alignas(16) ScratchBytes ls{};
    alignas(16) ScratchBytes h{};
};

void setDenseLayout(cuphyTensorInfo4_t& tensor, const std::array<uint32_t, 4>& dims)
{
    int32_t stride = 1;
    for (std::size_t axis = 0; axis < dims.size(); ++axis) {
        tensor.strides[axis] = stride;
        stride *= static_cast<int32_t>(dims[axis]);
    }
}

void setTensorLayouts(Group& group)
{
    const uint32_t occasions = static_cast<uint32_t>(group.dmrsAddlnPos) + 1U;
    setDenseLayout(group.tInfoDmrsLSEst,
                   {group.nPrb * 6U, group.nLayers, group.nRxAnt, occasions});
    setDenseLayout(group.tInfoHEst,
                   {group.nRxAnt, group.nLayers, group.nPrb * 12U, occasions});
}

void setDmrs(Group& group, const uint8_t maxLen, const uint8_t occasions)
{
    group.dmrsMaxLen = maxLen;
    group.dmrsAddlnPos = static_cast<uint8_t>(occasions - 1U);
    group.nDmrsSyms = static_cast<uint16_t>(static_cast<uint32_t>(maxLen) * occasions);
    group.dmrsCnt = static_cast<uint8_t>(group.nDmrsSyms);
    group.dmrsSymLocBmsk = 0;
    // Double-symbol pairs are (2,3), (5,6); single symbols are 2,5,8,11.
    for (uint32_t symbol = 0; symbol < group.dmrsCnt; ++symbol) {
        const uint8_t location = static_cast<uint8_t>(2U + (symbol / maxLen) * 3U + symbol % maxLen);
        group.dmrsSymLoc[symbol] = location;
        group.dmrsSymLocBmsk = static_cast<uint16_t>(group.dmrsSymLocBmsk | (1U << location));
    }
    setTensorLayouts(group);
}

void setLayers(Group& group, const uint16_t layers)
{
    group.nLayers = layers;
    group.nRxAnt = layers > 4 ? layers : uint16_t{4};
    group.activeDMRSGridBmsk = layers > 2 ? 0x3 : 0x1;
    for (uint16_t layer = 0; layer < layers; ++layer) {
        group.dmrsPortIdxs[layer] = static_cast<uint8_t>(layer);
    }
    setTensorLayouts(group);
}

[[nodiscard]] Group validMlGroup(HostScratch& scratch)
{
    Group group{};
    group.nPrb = 32;
    group.nDmrsGridsPerPrb = 2; // Type-1 DMRS has two frequency combs.
    group.tInfoDmrsLSEst.pAddr = scratch.ls.data();
    group.tInfoDmrsLSEst.elemType = CUPHY_C_32F;
    group.tInfoHEst.pAddr = scratch.h.data();
    group.tInfoHEst.elemType = CUPHY_C_32F;
    setLayers(group, 2);
    setDmrs(group, 1, 2);
    return group;
}

struct MetadataCase final {
    std::string_view name;
    std::add_pointer_t<void(Group&)> mutate;
    cuphyStatus_t expected;
};

constexpr std::array<MetadataCase, 66> METADATA_CASES{{
    {"ValidMlCdm", [](Group&) {}, CUPHY_STATUS_SUCCESS},
    {"ValidMlFdm", [](Group& g) { g.dmrsPortIdxs[1] = 2; g.activeDMRSGridBmsk = 3; }, CUPHY_STATUS_SUCCESS},
    {"ValidMlSingleLayer", [](Group& g) { setLayers(g, 1); }, CUPHY_STATUS_SUCCESS},
    {"ValidMlSingleOccasion", [](Group& g) { setDmrs(g, 1, 1); }, CUPHY_STATUS_SUCCESS},
    {"ValidFallbackFourLayers", [](Group& g) { setLayers(g, 4); }, CUPHY_STATUS_SUCCESS},
    {"ValidFallbackEightLayersDoubleSymbol", [](Group& g) { setLayers(g, 8); setDmrs(g, 2, 1); }, CUPHY_STATUS_SUCCESS},
    {"ValidFallbackDoubleSymbolTwoOccasions", [](Group& g) { setDmrs(g, 2, 2); }, CUPHY_STATUS_SUCCESS},
    {"ValidFallbackThreeOccasions", [](Group& g) { setDmrs(g, 1, 3); }, CUPHY_STATUS_SUCCESS},
    {"ValidFallbackFourOccasions", [](Group& g) { setDmrs(g, 1, 4); }, CUPHY_STATUS_SUCCESS},
    {"ValidFallbackOneRx", [](Group& g) { setLayers(g, 1); g.nRxAnt = 1; setTensorLayouts(g); }, CUPHY_STATUS_SUCCESS},
    {"ValidFallbackMaxRx", [](Group& g) { g.nRxAnt = MAX_N_ANTENNAS_SUPPORTED; setTensorLayouts(g); }, CUPHY_STATUS_SUCCESS},
    {"ValidFallbackDftSOfdm", [](Group& g) { setLayers(g, 1); g.enableDftSOfdm = 1; g.enableTfPrcd = 1; }, CUPHY_STATUS_SUCCESS},
    {"ValidFullBand", [](Group& g) { g.nPrb = 273; setTensorLayouts(g); }, CUPHY_STATUS_SUCCESS},
    {"ValidLastPrb", [](Group& g) { g.startPrb = 272; g.nPrb = 1; setTensorLayouts(g); }, CUPHY_STATUS_SUCCESS},
    {"ValidLastSingleSymbolPort", [](Group& g) { g.dmrsPortIdxs[1] = 3; g.activeDMRSGridBmsk = 3; }, CUPHY_STATUS_SUCCESS},
    {"ValidLastDoubleSymbolPort", [](Group& g) { setDmrs(g, 2, 1); g.dmrsPortIdxs[1] = 7; g.activeDMRSGridBmsk = 3; }, CUPHY_STATUS_SUCCESS},
    {"ValidLastSlotSymbol", [](Group& g) { g.dmrsSymLoc[1] = 13; g.dmrsSymLocBmsk = (1U << 2) | (1U << 13); }, CUPHY_STATUS_SUCCESS},
    {"ZeroLayers", [](Group& g) { g.nLayers = 0; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"TooManyLayers", [](Group& g) { g.nLayers = MAX_N_LAYERS_PUSCH + 1; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"ZeroRx", [](Group& g) { g.nRxAnt = 0; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"RxBelowLayers", [](Group& g) { g.nRxAnt = 1; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"TooManyRx", [](Group& g) { g.nRxAnt = MAX_N_ANTENNAS_SUPPORTED + 1; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"ZeroPrbs", [](Group& g) { g.nPrb = 0; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"TooManyPrbs", [](Group& g) { g.nPrb = 274; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"StartOutsideBand", [](Group& g) { g.startPrb = 273; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"AllocationCrossesBand", [](Group& g) { g.startPrb = 242; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"ZeroDmrsMaxLen", [](Group& g) { g.dmrsMaxLen = 0; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"InvalidDmrsMaxLen", [](Group& g) { g.dmrsMaxLen = 3; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"TooManyOccasions", [](Group& g) { g.dmrsAddlnPos = CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"TooManyDoubleSymbols", [](Group& g) { setDmrs(g, 2, 2); g.dmrsAddlnPos = 2; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"ZeroDmrsSymbols", [](Group& g) { g.nDmrsSyms = 0; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"DmrsSymbolCountMismatch", [](Group& g) { g.nDmrsSyms = 1; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"DmrsLocationCountMismatch", [](Group& g) { g.dmrsCnt = 1; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"ZeroDmrsBitmap", [](Group& g) { g.dmrsSymLocBmsk = 0; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"DmrsBitmapCountMismatch", [](Group& g) { g.dmrsSymLocBmsk |= 1U << 8; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"DmrsBitmapOutsideSlot", [](Group& g) { g.dmrsSymLocBmsk = (1U << 2) | (1U << OFDM_SYMBOLS_PER_SLOT); }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"DmrsLocationOutsideSlot", [](Group& g) { g.dmrsSymLoc[1] = OFDM_SYMBOLS_PER_SLOT; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"DmrsLocationAbsentFromBitmap", [](Group& g) { g.dmrsSymLoc[1] = 8; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"DuplicateDmrsLocations", [](Group& g) { g.dmrsSymLoc[1] = g.dmrsSymLoc[0]; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"DescendingDmrsLocations", [](Group& g) { g.dmrsSymLoc[0] = 5; g.dmrsSymLoc[1] = 2; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"NonconsecutiveDoubleSymbols", [](Group& g) { setDmrs(g, 2, 1); g.dmrsSymLoc[1] = 4; g.dmrsSymLocBmsk = (1U << 2) | (1U << 4); }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"NonconsecutiveSecondDoubleSymbolPair", [](Group& g) { setDmrs(g, 2, 2); g.dmrsSymLoc[3] = 7; g.dmrsSymLocBmsk = (1U << 2) | (1U << 3) | (1U << 5) | (1U << 7); }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"UnsupportedType2", [](Group& g) { g.nDmrsGridsPerPrb = 3; }, CUPHY_STATUS_NOT_SUPPORTED},
    {"UnsupportedFiveLayersSingleSymbol", [](Group& g) { setLayers(g, 5); }, CUPHY_STATUS_NOT_SUPPORTED},
    {"UnsupportedEightLayersSingleSymbol", [](Group& g) { setLayers(g, 8); }, CUPHY_STATUS_NOT_SUPPORTED},
    {"ZeroDmrsGrids", [](Group& g) { g.nDmrsGridsPerPrb = 0; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"NegativeDmrsGrids", [](Group& g) { g.nDmrsGridsPerPrb = -1; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"InvalidDmrsGrids", [](Group& g) { g.nDmrsGridsPerPrb = 4; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"DuplicateSingleSymbolPorts", [](Group& g) { g.dmrsPortIdxs[1] = 0; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"DuplicateDoubleSymbolPorts", [](Group& g) { setDmrs(g, 2, 1); g.dmrsPortIdxs[1] = 0; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"DuplicateLastLayerPort", [](Group& g) { setLayers(g, 8); setDmrs(g, 2, 1); g.dmrsPortIdxs[7] = 6; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"SingleSymbolPortOutOfRange", [](Group& g) { g.dmrsPortIdxs[1] = 4; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"DoubleSymbolPortOutOfRange", [](Group& g) { setDmrs(g, 2, 1); g.dmrsPortIdxs[1] = 8; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"PortAboveBitmaskWidth", [](Group& g) { g.dmrsPortIdxs[1] = 255; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"ZeroGridMask", [](Group& g) { g.activeDMRSGridBmsk = 0; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"WrongGridMask", [](Group& g) { g.activeDMRSGridBmsk = 2; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"ExtraGridMaskBit", [](Group& g) { g.activeDMRSGridBmsk = 5; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"MissingOccupiedComb", [](Group& g) { g.dmrsPortIdxs[1] = 2; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"UnusedOccupiedComb", [](Group& g) { g.activeDMRSGridBmsk = 3; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"PerPrgZeroSize", [](Group& g) { g.enablePerPrgChEst = 1; g.prgSize = 0; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"PerPrgOversize", [](Group& g) { g.enablePerPrgChEst = 1; g.prgSize = 5; }, CUPHY_STATUS_INVALID_ARGUMENT},
    {"ValidFallbackPrgSizeOne", [](Group& g) { g.enablePerPrgChEst = 1; g.prgSize = 1; }, CUPHY_STATUS_SUCCESS},
    {"ValidFallbackPrgSizeTwo", [](Group& g) { g.enablePerPrgChEst = 1; g.prgSize = 2; }, CUPHY_STATUS_SUCCESS},
    {"ValidFallbackPrgSizeThree", [](Group& g) { g.enablePerPrgChEst = 1; g.prgSize = 3; }, CUPHY_STATUS_SUCCESS},
    {"ValidFallbackPrgSizeFour", [](Group& g) { g.enablePerPrgChEst = 1; g.prgSize = 4; }, CUPHY_STATUS_SUCCESS},
    {"DisabledPerPrgIgnoresSize", [](Group& g) { g.prgSize = 5; }, CUPHY_STATUS_SUCCESS},
}};

class MlBasedGroupMetadataValidation : public ::testing::TestWithParam<MetadataCase> {};

TEST_P(MlBasedGroupMetadataValidation, ReturnsExactStatus)
{
    HostScratch scratch{};
    auto group = validMlGroup(scratch);
    const auto& testCase = GetParam();
    testCase.mutate(group);
    EXPECT_EQ(testCase.expected, ch_est::MlBasedBatchAssembler::validateGroups({&group, 1}, 1));
}

INSTANTIATE_TEST_SUITE_P(SyntheticDescriptors, MlBasedGroupMetadataValidation,
    ::testing::ValuesIn(METADATA_CASES),
    [](const ::testing::TestParamInfo<MetadataCase>& paramInfo) { return std::string{paramInfo.param.name}; });

struct TensorCase final {
    std::string_view name;
    std::add_pointer_t<void(cuphyTensorInfo4_t&)> mutate;
    cuphyStatus_t expectedLs;
    cuphyStatus_t expectedH;
    bool singleOccasion{};
};

constexpr std::array<TensorCase, 22> TENSOR_CASES{{
    {"ValidFp32", [](auto&) {}, CUPHY_STATUS_SUCCESS, CUPHY_STATUS_SUCCESS},
    {"NullAddress", [](auto& t) { t.pAddr = nullptr; }, CUPHY_STATUS_INVALID_ARGUMENT, CUPHY_STATUS_INVALID_ARGUMENT},
    {"MisalignedFp32", [](auto& t) { t.pAddr = static_cast<std::byte*>(t.pAddr) + 1; }, CUPHY_STATUS_INVALID_ARGUMENT, CUPHY_STATUS_INVALID_ARGUMENT},
    {"UnsupportedRealType", [](auto& t) { t.elemType = CUPHY_R_32F; }, CUPHY_STATUS_INVALID_ARGUMENT, CUPHY_STATUS_INVALID_ARGUMENT},
    {"UnsupportedComplexIntegerType", [](auto& t) { t.elemType = CUPHY_C_16I; }, CUPHY_STATUS_INVALID_ARGUMENT, CUPHY_STATUS_INVALID_ARGUMENT},
    {"Fp16", [](auto& t) { t.elemType = CUPHY_C_16F; }, CUPHY_STATUS_INVALID_ARGUMENT, CUPHY_STATUS_SUCCESS},
    {"Fp16FourByteAligned", [](auto& t) { t.elemType = CUPHY_C_16F; t.pAddr = static_cast<std::byte*>(t.pAddr) + 4; }, CUPHY_STATUS_INVALID_ARGUMENT, CUPHY_STATUS_SUCCESS},
    {"MisalignedFp16", [](auto& t) { t.elemType = CUPHY_C_16F; t.pAddr = static_cast<std::byte*>(t.pAddr) + 2; }, CUPHY_STATUS_INVALID_ARGUMENT, CUPHY_STATUS_INVALID_ARGUMENT},
    {"ZeroStrideAxis0", [](auto& t) { t.strides[0] = 0; }, CUPHY_STATUS_INVALID_ARGUMENT, CUPHY_STATUS_INVALID_ARGUMENT},
    {"ZeroStrideAxis1", [](auto& t) { t.strides[1] = 0; }, CUPHY_STATUS_INVALID_ARGUMENT, CUPHY_STATUS_INVALID_ARGUMENT},
    {"ZeroStrideAxis2", [](auto& t) { t.strides[2] = 0; }, CUPHY_STATUS_INVALID_ARGUMENT, CUPHY_STATUS_INVALID_ARGUMENT},
    {"ZeroStrideAxis3", [](auto& t) { t.strides[3] = 0; }, CUPHY_STATUS_INVALID_ARGUMENT, CUPHY_STATUS_INVALID_ARGUMENT},
    {"NegativeStrideAxis0", [](auto& t) { t.strides[0] = -1; }, CUPHY_STATUS_INVALID_ARGUMENT, CUPHY_STATUS_INVALID_ARGUMENT},
    {"NegativeStrideAxis1", [](auto& t) { t.strides[1] = -1; }, CUPHY_STATUS_INVALID_ARGUMENT, CUPHY_STATUS_INVALID_ARGUMENT},
    {"NegativeStrideAxis2", [](auto& t) { t.strides[2] = -1; }, CUPHY_STATUS_INVALID_ARGUMENT, CUPHY_STATUS_INVALID_ARGUMENT},
    {"NegativeStrideAxis3", [](auto& t) { t.strides[3] = -1; }, CUPHY_STATUS_INVALID_ARGUMENT, CUPHY_STATUS_INVALID_ARGUMENT},
    {"OverlappingAxes", [](auto& t) { t.strides[1] = t.strides[0]; }, CUPHY_STATUS_INVALID_ARGUMENT, CUPHY_STATUS_INVALID_ARGUMENT},
    {"PartiallyOverlappingPlanes", [](auto& t) { --t.strides[2]; }, CUPHY_STATUS_INVALID_ARGUMENT, CUPHY_STATUS_INVALID_ARGUMENT},
    {"ElementSpanOverflow", [](auto& t) { t.strides[3] = std::numeric_limits<int32_t>::max(); }, CUPHY_STATUS_INVALID_ARGUMENT, CUPHY_STATUS_INVALID_ARGUMENT},
    {"ValidPaddedStrides", [](auto& t) { for (auto& stride : t.strides) { stride *= 2; } }, CUPHY_STATUS_SUCCESS, CUPHY_STATUS_SUCCESS},
    {"ValidSingletonZeroStride", [](auto& t) { t.strides[3] = 0; }, CUPHY_STATUS_SUCCESS, CUPHY_STATUS_SUCCESS, true},
    {"NegativeSingletonStride", [](auto& t) { t.strides[3] = -1; }, CUPHY_STATUS_INVALID_ARGUMENT, CUPHY_STATUS_INVALID_ARGUMENT, true},
}};

enum class TensorRole { ls, h };
using TensorParam = std::tuple<TensorRole, TensorCase>;
class MlBasedGroupTensorValidation : public ::testing::TestWithParam<TensorParam> {};

TEST_P(MlBasedGroupTensorValidation, ReturnsExactStatus)
{
    HostScratch scratch{};
    auto group = validMlGroup(scratch);
    const auto& [role, testCase] = GetParam();
    if (testCase.singleOccasion) {
        setDmrs(group, 1, 1);
    }
    const bool isLs = role == TensorRole::ls;
    testCase.mutate(isLs ? group.tInfoDmrsLSEst : group.tInfoHEst);
    EXPECT_EQ(isLs ? testCase.expectedLs : testCase.expectedH,
              ch_est::MlBasedBatchAssembler::validateGroups({&group, 1}, 1));
}

INSTANTIATE_TEST_SUITE_P(BothTensors, MlBasedGroupTensorValidation,
    ::testing::Combine(::testing::Values(TensorRole::ls, TensorRole::h), ::testing::ValuesIn(TENSOR_CASES)),
    [](const ::testing::TestParamInfo<TensorParam>& paramInfo) {
        return std::string{std::get<0>(paramInfo.param) == TensorRole::ls ? "Ls" : "HEst"}
            + std::string{std::get<1>(paramInfo.param).name};
    });

struct CountCase final {
    std::string_view name;
    std::size_t spanSize;
    std::size_t count;
    cuphyStatus_t expected;
};

constexpr std::size_t GROUP_CAPACITY = MAX_N_USER_GROUPS_SUPPORTED;
constexpr std::array<CountCase, 8> COUNT_CASES{{
    {"EmptySpanEmptyPrefix", 0, 0, CUPHY_STATUS_SUCCESS},
    {"EmptySpanNonemptyPrefix", 0, 1, CUPHY_STATUS_INVALID_ARGUMENT},
    {"NonemptySpanEmptyPrefix", 1, 0, CUPHY_STATUS_SUCCESS},
    {"CountExceedsSpan", 1, 2, CUPHY_STATUS_INVALID_ARGUMENT},
    {"MaximumGroupCount", GROUP_CAPACITY, GROUP_CAPACITY, CUPHY_STATUS_SUCCESS},
    {"CountExceedsPhysicalCapacity", GROUP_CAPACITY + 1, GROUP_CAPACITY + 1, CUPHY_STATUS_INVALID_ARGUMENT},
    {"LargerSpanValidPrefix", GROUP_CAPACITY + 1, GROUP_CAPACITY, CUPHY_STATUS_SUCCESS},
    {"MaximumSizeCount", 1, std::numeric_limits<std::size_t>::max(), CUPHY_STATUS_INVALID_ARGUMENT},
}};

class MlBasedGroupCountValidation : public ::testing::TestWithParam<CountCase> {};

TEST_P(MlBasedGroupCountValidation, ReturnsExactStatus)
{
    HostScratch scratch{};
    std::array<Group, GROUP_CAPACITY + 1> groups{};
    groups.fill(validMlGroup(scratch));
    const auto& testCase = GetParam();
    EXPECT_EQ(testCase.expected,
              ch_est::MlBasedBatchAssembler::validateGroups({groups.data(), testCase.spanSize}, testCase.count));
}

INSTANTIATE_TEST_SUITE_P(ActivePrefix, MlBasedGroupCountValidation,
    ::testing::ValuesIn(COUNT_CASES),
    [](const ::testing::TestParamInfo<CountCase>& paramInfo) { return std::string{paramInfo.param.name}; });

TEST(MlBasedGroupValidation, OnlyValidatesActivePrefix)
{
    HostScratch scratch{};
    const std::array<Group, 2> groups{validMlGroup(scratch), Group{}};
    EXPECT_EQ(CUPHY_STATUS_SUCCESS, ch_est::MlBasedBatchAssembler::validateGroups(groups, 0));
    EXPECT_EQ(CUPHY_STATUS_SUCCESS, ch_est::MlBasedBatchAssembler::validateGroups(groups, 1));
    EXPECT_EQ(CUPHY_STATUS_INVALID_ARGUMENT, ch_est::MlBasedBatchAssembler::validateGroups(groups, 2));
}

TEST(MlBasedGroupValidation, RejectsUnsupportedConfigurationInLaterActiveGroup)
{
    HostScratch scratch{};
    std::array<Group, 2> groups{validMlGroup(scratch), validMlGroup(scratch)};
    groups[1].nDmrsGridsPerPrb = 3;
    EXPECT_EQ(CUPHY_STATUS_SUCCESS, ch_est::MlBasedBatchAssembler::validateGroups(groups, 1));
    EXPECT_EQ(CUPHY_STATUS_NOT_SUPPORTED, ch_est::MlBasedBatchAssembler::validateGroups(groups, 2));
}

TEST(MlBasedGroupValidation, ConcurrentFirstUseRejectionWithoutAssembler)
{
#ifdef NVIPC_FMTLOG_ENABLE
    const auto previousLevel{fmtlog::getLogLevel()};
    const auto restoreLevel = gsl_lite::finally([previousLevel] { fmtlog::setLogLevel(previousLevel); });
    fmtlog::setLogLevel(fmtlog::ERR);
    constexpr std::size_t THREAD_COUNT{2};
    std::barrier start{static_cast<std::ptrdiff_t>(THREAD_COUNT)};
    std::array<std::array<cuphyStatus_t, 2>, THREAD_COUNT> statuses{};
    const auto validate = [&](const std::size_t thread) {
        nvlog_fmtlog_thread_init();
        HostScratch scratch{};
        auto group = validMlGroup(scratch);
        group.nLayers = 0;
        start.arrive_and_wait();
        statuses[thread][0] = ch_est::MlBasedBatchAssembler::validateGroups({}, 1);
        start.arrive_and_wait();
        statuses[thread][1] = ch_est::MlBasedBatchAssembler::validateGroups({&group, 1}, 1);
    };
    std::array<std::jthread, THREAD_COUNT> threads{
        std::jthread{validate, 0U}, std::jthread{validate, 1U}};
    for (auto& thread : threads) {
        thread.join();
    }
    for (const auto& results : statuses) {
        EXPECT_EQ(CUPHY_STATUS_INVALID_ARGUMENT, results[0]);
        EXPECT_EQ(CUPHY_STATUS_INVALID_ARGUMENT, results[1]);
    }
#else
    GTEST_SKIP() << "concurrent diagnostic registration requires fmtlog";
#endif
}

} // namespace
