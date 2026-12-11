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

#ifndef BFW_FALLBACK_POLICY_H_INCLUDED_
#define BFW_FALLBACK_POLICY_H_INCLUDED_

#include "cuphy_api.h"

#include <cmath>
#include <cstdint>
#include <optional>

namespace cuphy::bfw {

enum class RzfFallbackReason : uint8_t
{
    none,
    targetSnrNotProvided,
    prgSizeNotQualified,
    srsPrgMappingNotQualified,
    tooManyUes,
    topologyNotSupported,
    batchCapacityExceeded,
    noMuGroup,
    multipleMuGroups,
    missingUeCount,
    invalidInput,
    count
};

struct RzfFallbackDecision final
{
    bool useRzf{}; //!< Whether the complete invocation must use rZF.
    RzfFallbackReason reason{RzfFallbackReason::none}; //!< Reason for the decision.
    uint16_t groupIndex{}; //!< Original index of the selected MU or rejected group.
    uint8_t ueIndex{}; //!< First UE in that group that requires fallback.
    uint8_t rank{}; //!< Reserved rank detail for topology-related decisions.
    uint16_t muGroupCount{}; //!< Groups with more than one UE.
    uint16_t suGroupCount{}; //!< Groups with exactly one UE.
};

/**
 * Return a stable diagnostic name for a whole-invocation routing decision.
 *
 * @param[in] reason Routing reason to name.
 * @return Non-null, null-terminated string with static lifetime; "UNKNOWN" for
 *         the count sentinel or any unrecognized reason value.
 */
[[nodiscard]] inline const char* fallbackReasonName(const RzfFallbackReason reason) noexcept
{
    switch(reason)
    {
    case RzfFallbackReason::none: return "NONE";
    case RzfFallbackReason::targetSnrNotProvided: return "MLBF_TARGET_SNR_NOT_PROVIDED";
    case RzfFallbackReason::prgSizeNotQualified: return "MLBF_PRG_SIZE_NOT_QUALIFIED";
    case RzfFallbackReason::srsPrgMappingNotQualified: return "MLBF_SRS_PRG_MAPPING_NOT_QUALIFIED";
    case RzfFallbackReason::tooManyUes: return "MLBF_TOO_MANY_UES";
    case RzfFallbackReason::topologyNotSupported: return "MLBF_TOPOLOGY_NOT_SUPPORTED";
    case RzfFallbackReason::batchCapacityExceeded: return "MLBF_BATCH_CAPACITY_EXCEEDED";
    case RzfFallbackReason::noMuGroup: return "MLBF_NO_MU_GROUP";
    case RzfFallbackReason::multipleMuGroups: return "MLBF_MULTIPLE_MU_GROUPS";
    case RzfFallbackReason::missingUeCount: return "MLBF_UE_COUNT_NOT_PROVIDED";
    case RzfFallbackReason::invalidInput: return "INVALID_BFW_INPUT";
    case RzfFallbackReason::count: break;
    }
    return "UNKNOWN";
}

/**
 * Classify SRS-to-BFW PRG mapping before selecting the ML module.
 * Invalid origins (and zero SRS PRG sizes in flexible mode) are shared input errors.
 * BFW widths smaller than the SRS width would produce an unsupported zero stride.
 * Otherwise use integer division and gather-range clamping, as legacy rZF does;
 * an exact multiple of the SRS width is not required.
 *
 * @param[in] group BFW group whose layer references the SRS channel.
 * @param[in] channel Referenced SRS channel metadata.
 * @return none, invalidInput, or srsPrgMappingNotQualified.
 */
[[nodiscard]] inline RzfFallbackReason classifySrsPrgMapping(
    const cuphyBfwUeGrpPrm_t& group,
    const cuphySrsChEstBuffInfo_t& channel) noexcept
{
#ifdef CUPHY_ENABLE_FLEXIBLE_BFW_PRB_GRPS
    if(channel.srsPrbGrpSize == 0
       || static_cast<uint32_t>(channel.startPrbGrp) * channel.srsPrbGrpSize > group.startPrb)
    {
        return RzfFallbackReason::invalidInput;
    }
    if(group.bfwPrbGrpSize < channel.srsPrbGrpSize)
    {
        return RzfFallbackReason::srsPrgMappingNotQualified;
    }
#else
    if(channel.startPrbGrp > group.startPrbGrp)
    {
        return RzfFallbackReason::invalidInput;
    }
#endif
    return RzfFallbackReason::none;
}

/**
 * Select the sole MU group for ML qualification; all other groups must be SU.
 * Missing SNR and zero PRG width are checked only for that MU group. SU groups
 * use rZF and do not consume model entries or require ML-only metadata.
 * State-dependent ML limits are checked separately on the selected MU subset.
 * Invalid inputs and runtime failures are never retried after setup or launch.
 *
 * @param[in] groupCount Number of UE groups in the invocation.
 * @param[in] groups Group descriptor array containing groupCount entries.
 * @return Whole-invocation fallback, or the original index of the sole MU group.
 */
[[nodiscard]] inline RzfFallbackDecision decideWholeInvocationRzfFallback(
    uint16_t groupCount,
    const cuphyBfwUeGrpPrm_t* groups) noexcept
{
    using Reason = RzfFallbackReason;
    RzfFallbackDecision decision{};
    if(groupCount != 0 && groups == nullptr)
    {
        return {.useRzf = true, .reason = Reason::invalidInput};
    }

    std::optional<uint16_t> missingUeGroup;
    for(uint16_t groupIndex = 0; groupIndex < groupCount; ++groupIndex)
    {
        const cuphyBfwUeGrpPrm_t& group = groups[groupIndex];
        if(group.nBfUes == 0)
        {
            if(!missingUeGroup)
            {
                missingUeGroup = groupIndex;
            }
        }
        else if(group.nBfUes == 1)
        {
            ++decision.suGroupCount;
        }
        else
        {
            if(decision.muGroupCount == 0)
            {
                decision.groupIndex = groupIndex;
            }
            ++decision.muGroupCount;
        }
    }
    if(missingUeGroup)
    {
        decision.reason = Reason::missingUeCount;
        decision.groupIndex = *missingUeGroup;
    }
    else if(decision.muGroupCount != 1)
    {
        decision.reason = decision.muGroupCount == 0 ? Reason::noMuGroup : Reason::multipleMuGroups;
    }
    else
    {
        const auto& group = groups[decision.groupIndex];
        if(group.bfwPrbGrpSize == 0)
        {
            decision.reason = Reason::prgSizeNotQualified;
        }
        else if(group.pUeSnrDb == nullptr)
        {
            decision.reason = Reason::targetSnrNotProvided;
        }
        else
        {
            for(uint8_t ueIndex = 0; ueIndex < group.nBfUes; ++ueIndex)
            {
                if(!std::isfinite(group.pUeSnrDb[ueIndex]))
                {
                    decision.reason = Reason::targetSnrNotProvided;
                    decision.ueIndex = ueIndex;
                    break;
                }
            }
        }
    }
    decision.useRzf = decision.reason != Reason::none;
    return decision;
}

} // namespace cuphy::bfw

#endif // BFW_FALLBACK_POLICY_H_INCLUDED_
