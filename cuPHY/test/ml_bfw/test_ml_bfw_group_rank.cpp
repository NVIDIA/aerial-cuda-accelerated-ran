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
 * cuphy::mlbf::deriveGroupRanks and the missing-SNR rZF policy, on their own.
 *
 * This function decides two things worth testing: whether a UE group is offered
 * to the ML-based beamformer at all, and what shape the library is told the
 * group has. It gets both from a field -- cuphyBfwLayerPrm_t::ueLayerIndex --
 * that no caller was previously required to fill in a particular way, so the
 * case that matters most is the one where the field does NOT mean what the
 * derivation hopes: the answer then has to be the uniform rule that was the only
 * rule before, not a plausible-looking wrong rank.
 *
 * Host-only and dependency-free, which is why the function lives in a header. It
 * used to be a private static of ml_based_bfw_module.cpp, whose include chain
 * reaches nvlog and fmt and therefore only builds inside the Aerial container.
 *
 * No CUDA, no device, no model: this is arithmetic over descriptors.
 */

#include "bfw_fallback_policy.h"
#include "ml_bfw_group_rank.h"

#include <array>
#include <cstdint>
#include <fmt/core.h>
#include <initializer_list>
#include <limits>
#include <string>
#include <vector>

namespace {

constexpr std::size_t CAPACITY = 16;

int& failureCount()
{
    static int count = 0;
    return count;
}

std::string show(const std::vector<uint8_t>& values, const std::size_t count)
{
    std::string text;
    for(std::size_t i = 0; i < count; ++i)
    {
        if(i != 0)
        {
            text += ",";
        }
        text += std::to_string(values[i]);
    }
    return text.empty() ? "-" : text;
}

/**
 * One case: the per-layer ueLayerIndex values a caller supplied, the UE count it
 * declared, and what the derivation must return.
 *
 * `expectRanks` empty means the call must refuse, in which case the widest rank
 * is 0 and ML setup reports the invalid topology.
 */
void check(const char* what,
           std::initializer_list<uint8_t> layerIndices,
           const uint8_t nBfUes,
           const int expectWidest,
           std::initializer_list<uint8_t> expectRanks)
{
    std::vector<cuphyBfwLayerPrm_t> layers;
    for(uint8_t within : layerIndices)
    {
        cuphyBfwLayerPrm_t layer{};
        layer.chEstInfoBufIdx = 0;
        layer.ueLayerIndex = within;
        layers.push_back(layer);
    }

    cuphyBfwUeGrpPrm_t group{};
    group.nBfLayers = static_cast<uint8_t>(layers.size());
    group.nBfUes = nBfUes;
    group.pBfLayerPrm = layers.empty() ? nullptr : layers.data();

    std::array<uint8_t, CAPACITY> ranks{};
    const int widest = cuphy::mlbf::deriveGroupRanks(group, ranks);

    const std::vector<uint8_t> got(ranks.begin(), ranks.end());
    const std::vector<uint8_t> want(expectRanks.begin(), expectRanks.end());
    bool ok = widest == expectWidest;
    // Beyond the declared UE count every slot must be zero, so a stale entry
    // from the derivation's first attempt cannot be read as a rank.
    for(std::size_t ue = 0; ue < CAPACITY && ok; ++ue)
    {
        ok = got[ue] == (ue < want.size() ? want[ue] : uint8_t{0});
    }

    fmt::print("  {:<52} widest={} ranks=[{}]{}\n", what, widest,
               show(got, want.empty() ? 0 : want.size()), ok ? "" : "   <-- FAIL");
    if(!ok)
    {
        fmt::print("      expected widest={} ranks=[{}]\n", expectWidest,
                   show(want, want.size()));
        ++failureCount();
    }
}

void checkWholeInvocationFallback()
{
    std::array<cuphyBfwLayerPrm_t, 4> rankTwoLayers{};
    rankTwoLayers[0].ueLayerIndex = 0;
    rankTwoLayers[1].ueLayerIndex = 1;
    rankTwoLayers[2].ueLayerIndex = 0;
    rankTwoLayers[3].ueLayerIndex = 1;

    std::array<cuphyBfwLayerPrm_t, 3> rankThreeLayers{};
    rankThreeLayers[0].ueLayerIndex = 0;
    rankThreeLayers[1].ueLayerIndex = 1;
    rankThreeLayers[2].ueLayerIndex = 2;

    std::array<cuphyBfwUeGrpPrm_t, 2> groups{};
    std::array<float, 2> groupZeroSnr{20.0F, 20.0F};
    std::array<float, 1> groupOneSnr{20.0F};
    groups[0].nBfUes = 2;
    groups[0].bfwPrbGrpSize = 2;
    groups[0].nBfLayers = 4;
    groups[0].pBfLayerPrm = rankTwoLayers.data();
    groups[0].pUeSnrDb = groupZeroSnr.data();
    groups[1].nBfUes = 1;
    groups[1].bfwPrbGrpSize = 2;
    groups[1].nBfLayers = 3;
    groups[1].pBfLayerPrm = rankThreeLayers.data();
    groups[1].pUeSnrDb = groupOneSnr.data();

    const cuphy::bfw::RzfFallbackDecision decision =
        cuphy::bfw::decideWholeInvocationRzfFallback(
            static_cast<uint16_t>(groups.size()), groups.data());
    const bool ok = !decision.useRzf
                 && decision.reason == cuphy::bfw::RzfFallbackReason::none;
    fmt::print("  {:<52} selected={} group={} rank={}{}\n",
               "one MU group is selected alongside an SU group",
               decision.useRzf ? "rZF" : "MLBF", static_cast<unsigned>(decision.groupIndex),
               static_cast<unsigned>(decision.rank), ok ? "" : "   <-- FAIL");
    if(!ok)
    {
        ++failureCount();
    }
}

void checkMissingSnrFallback()
{
    std::array<cuphyBfwLayerPrm_t, 2> layers{};
    layers[0].ueLayerIndex = 0;
    layers[1].ueLayerIndex = 0;

    std::array<float, 2> firstSnr{20.0F, 20.0F};
    std::array<float, 2> secondSnr{20.0F, 20.0F};
    std::array<cuphyBfwUeGrpPrm_t, 2> groups{};
    for(std::size_t index = 0; index < groups.size(); ++index)
    {
        groups[index].nBfUes = 2;
        groups[index].bfwPrbGrpSize = 2;
        groups[index].nBfLayers = 2;
        groups[index].pBfLayerPrm = layers.data();
    }
    groups[0].pUeSnrDb = firstSnr.data();
    groups[1].pUeSnrDb = secondSnr.data();
    groups[0].nBfUes = 1;

    auto decision = cuphy::bfw::decideWholeInvocationRzfFallback(
        static_cast<uint16_t>(groups.size()), groups.data());
    bool ok = !decision.useRzf;
    fmt::print("  {:<52} selected={}{}\n", "finite SNR arrays stay on MLBF",
               decision.useRzf ? "rZF" : "MLBF", ok ? "" : "   <-- FAIL");
    if(!ok)
    {
        ++failureCount();
    }

    secondSnr[1] = std::numeric_limits<float>::quiet_NaN();
    decision = cuphy::bfw::decideWholeInvocationRzfFallback(
        static_cast<uint16_t>(groups.size()), groups.data());
    ok = decision.useRzf
           && decision.reason == cuphy::bfw::RzfFallbackReason::targetSnrNotProvided
           && decision.groupIndex == 1 && decision.ueIndex == 1;
    fmt::print("  {:<52} selected={} group={} UE={}{}\n",
               "one non-finite SNR routes the complete invocation",
               decision.useRzf ? "rZF" : "MLBF",
               static_cast<unsigned>(decision.groupIndex),
               static_cast<unsigned>(decision.ueIndex), ok ? "" : "   <-- FAIL");
    if(!ok)
    {
        ++failureCount();
    }

    // Missing SU SNR must not alter qualification of the sole MU group.
    groups[0].pUeSnrDb = nullptr;
    decision = cuphy::bfw::decideWholeInvocationRzfFallback(
        static_cast<uint16_t>(groups.size()), groups.data());
    ok = decision.useRzf
      && decision.reason == cuphy::bfw::RzfFallbackReason::targetSnrNotProvided
      && decision.groupIndex == 1 && decision.ueIndex == 1;
    fmt::print("  {:<52} selected={} group={} UE={}{}\n",
               "missing MU SNR applies across mixed group topologies",
               decision.useRzf ? "rZF" : "MLBF",
               static_cast<unsigned>(decision.groupIndex),
               static_cast<unsigned>(decision.ueIndex), ok ? "" : "   <-- FAIL");
    if(!ok)
    {
        ++failureCount();
    }

    secondSnr[1] = 20.0F;
    groups[1].pUeSnrDb = nullptr;
    decision = cuphy::bfw::decideWholeInvocationRzfFallback(
        static_cast<uint16_t>(groups.size()), groups.data());
    ok = decision.useRzf
      && decision.reason == cuphy::bfw::RzfFallbackReason::targetSnrNotProvided
      && decision.groupIndex == 1 && decision.ueIndex == 0;
    fmt::print("  {:<52} selected={} group={} UE={}{}\n",
               "a null SNR array routes the complete invocation",
               decision.useRzf ? "rZF" : "MLBF",
               static_cast<unsigned>(decision.groupIndex),
               static_cast<unsigned>(decision.ueIndex), ok ? "" : "   <-- FAIL");
    if(!ok)
    {
        ++failureCount();
    }
}

void checkPrgFallback()
{
    std::array<float, 2> snr{15.0F, 30.0F};
    std::array<cuphyBfwUeGrpPrm_t, 2> groups{};
    for(auto& group : groups)
    {
        group.nBfUes = 1;
        group.pUeSnrDb = snr.data();
        group.bfwPrbGrpSize = 2;
        group.nPrbGrp = 1;
    }
    groups[1].nBfUes = 2;
    for(const uint16_t size : {uint16_t{1}, uint16_t{2}, uint16_t{4},
                              uint16_t{253}, uint16_t{265}, uint16_t{270}, uint16_t{273}})
    {
        groups[1].bfwPrbGrpSize = size;
        const auto decision = cuphy::bfw::decideWholeInvocationRzfFallback(
            static_cast<uint16_t>(groups.size()), groups.data());
        if(decision.useRzf || decision.reason != cuphy::bfw::RzfFallbackReason::none)
            ++failureCount();
    }
    {
        groups[1].bfwPrbGrpSize = 0;
        const auto decision = cuphy::bfw::decideWholeInvocationRzfFallback(
            static_cast<uint16_t>(groups.size()), groups.data());
        if(!decision.useRzf
           || decision.reason != cuphy::bfw::RzfFallbackReason::prgSizeNotQualified
           || decision.groupIndex != 1)
            ++failureCount();
    }
}

void checkMuGroupCounts()
{
    using Reason = cuphy::bfw::RzfFallbackReason;
    std::array<cuphyBfwUeGrpPrm_t, 3> groups{};
    std::array<float, 2> snr{-10.0F, 40.0F};
    for(auto& group : groups)
    {
        group.nBfUes = 1;
        group.bfwPrbGrpSize = 2;
    }
    auto decide = [&groups]() {
        return cuphy::bfw::decideWholeInvocationRzfFallback(
            static_cast<uint16_t>(groups.size()), groups.data());
    };
    auto decision{decide()};
    if(!decision.useRzf || decision.reason != Reason::noMuGroup
       || decision.muGroupCount != 0 || decision.suGroupCount != 3)
    {
        ++failureCount();
    }
    for(std::size_t mu = 0; mu < groups.size(); ++mu)
    {
        groups[mu].nBfUes = 2;
        groups[mu].pUeSnrDb = snr.data();
        decision = decide();
        if(decision.useRzf || decision.groupIndex != mu
           || decision.muGroupCount != 1 || decision.suGroupCount != 2)
        {
            ++failureCount();
        }
        groups[mu].nBfUes = 1;
        groups[mu].pUeSnrDb = nullptr;
    }
    groups[0].nBfUes = 2;
    groups[2].nBfUes = 2;
    decision = decide();
    if(!decision.useRzf || decision.reason != Reason::multipleMuGroups
       || decision.muGroupCount != 2 || decision.suGroupCount != 1)
    {
        ++failureCount();
    }
    groups[2].nBfUes = 0;
    decision = decide();
    if(!decision.useRzf || decision.reason != Reason::missingUeCount
       || decision.groupIndex != 2)
    {
        ++failureCount();
    }
}

} // namespace

int main()
{
    fmt::print("[the uniform shapes, which must read exactly as they always did]\n");
    // Every one of these is a topology the shipped registry serves, and each has
    // to come out of the derivation unchanged from the nBfLayers / nBfUes rule.
    check("8 UEs x rank 1, per-UE indices", {0, 0, 0, 0, 0, 0, 0, 0}, 8, 1,
          {1, 1, 1, 1, 1, 1, 1, 1});
    check("8 UEs x rank 2, per-UE indices", {0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1}, 8,
          2, {2, 2, 2, 2, 2, 2, 2, 2});
    check("4 UEs x rank 3, per-UE indices", {0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2}, 4, 3,
          {3, 3, 3, 3});
    check("2 UEs x rank 4, per-UE indices", {0, 1, 2, 3, 0, 1, 2, 3}, 2, 4, {4, 4});
    check("1 UE x rank 2", {0, 1}, 1, 2, {2});

    fmt::print("\n[non-uniform, which is what the derivation exists for]\n");
    check("4 UEs at 2,2,1,1", {0, 1, 0, 1, 0, 0}, 4, 2, {2, 2, 1, 1});
    check("4 UEs at 1,1,2,2 -- the narrow ones first", {0, 0, 0, 1, 0, 1}, 4, 2, {1, 1, 2, 2});
    check("4 UEs at 3,3,2,1", {0, 1, 2, 0, 1, 2, 0, 1, 0}, 4, 3, {3, 3, 2, 1});
    check("5 UEs at 4,3,2,1,1", {0, 1, 2, 3, 0, 1, 2, 0, 1, 0, 0}, 5, 4, {4, 3, 2, 1, 1});
    check("2 UEs at 1,2 -- the smallest non-uniform group", {0, 0, 1}, 2, 2, {1, 2});

    fmt::print("\n[the field does not mean what the derivation hopes: fall back]\n");
    // A caller that numbers its layers across the whole group rather than within
    // each UE. The restarts then say ONE UE of rank 4, which contradicts the
    // declared 2, so the uniform rule has to win and give 2x2.
    check("global layer numbering on a 2x2 group", {0, 1, 2, 3}, 2, 2, {2, 2});
    // The same caller on a group whose uniform rule does NOT divide. Nothing is
    // derivable and nothing is assumable, so the group is declined.
    check("global numbering where the uniform rule cannot divide", {0, 1, 2, 3, 4}, 2, 0, {});
    // Left zeroed entirely on a rank-2 group: every layer looks like a UE, so the
    // restarts say 4 UEs against the declared 2. Uniform rule, 2x2.
    check("ueLayerIndex left zeroed on a 2x2 group", {0, 0, 0, 0}, 2, 2, {2, 2});
    // A repeat inside one UE. Not a per-UE index either way, so: uniform rule.
    check("a repeated index inside a UE", {0, 1, 1, 0, 1, 2}, 2, 3, {3, 3});
    // A gap inside one UE, which would silently lose a layer if believed.
    check("a gap inside a UE", {0, 2, 0, 1}, 2, 2, {2, 2});
    // More restarts than the declared UE count, and the uniform rule divides.
    check("6 restarts against a declared 3 UEs", {0, 0, 0, 0, 0, 0}, 3, 2, {2, 2, 2});

    fmt::print("\n[refusals, where rZF takes the group]\n");
    check("no UEs declared", {0, 0}, 0, 0, {});
    check("no layers", {}, 2, 0, {});
    check("more UEs than the array holds", {0, 0}, 17, 0, {});
    // 5 is above the widest block the layout can express, so even though the
    // uniform rule divides, the shape cannot be served.
    check("5 UEs x rank 5, above the layout's widest block",
          {0, 1, 2, 3, 4, 0, 1, 2, 3, 4}, 2, 0, {});
    // The same rank 5 reached through the per-UE indices rather than the division.
    check("rank 5 through the per-UE indices", {0, 1, 2, 3, 4, 0, 1, 2}, 2, 0, {});

    fmt::print("\n[block width, since there is no 3-wide per-UE block]\n");
    const std::array<int, 5> widths{cuphy::mlbf::blockWidth(0), cuphy::mlbf::blockWidth(1),
                                    cuphy::mlbf::blockWidth(2), cuphy::mlbf::blockWidth(3),
                                    cuphy::mlbf::blockWidth(4)};
    constexpr std::array<int, 5> EXPECTED{1, 1, 2, 4, 4};
    for(std::size_t rank = 0; rank < widths.size(); ++rank)
    {
        const bool ok = widths[rank] == EXPECTED[rank];
        fmt::print("  rank {} -> {}-wide block{}\n", rank, widths[rank],
                   ok ? "" : "   <-- FAIL");
        if(!ok)
        {
            ++failureCount();
        }
    }

    fmt::print("\n[whole-invocation rZF fallback policy]\n");
    checkWholeInvocationFallback();
    checkMissingSnrFallback();
    checkPrgFallback();
    checkMuGroupCounts();

    if(failureCount() != 0)
    {
        fmt::print("\nGROUP-RANK FAIL ({})\n", failureCount());
        return 1;
    }
    fmt::print("\nGROUP-RANK PASS\n");
    return 0;
}
