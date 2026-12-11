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

#include "bfw_module.hpp"
#include "bfw_fallback_policy.h"

#include "cuphy.hpp"
#include "tensor_desc.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {

/** Reject missing shared descriptors before considering either module. */
[[nodiscard]] bool has_required_bfw_inputs(const BfwModuleSetup& parameters,
                                        const BfwInputLimits limits) noexcept
{
    if(parameters.group_count > limits.max_groups
       || (parameters.group_count != 0 && parameters.groups == nullptr)
       || parameters.channel_estimates == nullptr || parameters.channel_estimate_count == 0
       || parameters.output_buffers == nullptr)
    {
        NVLOGE_NO_FMT(NVLOG_BFW, AERIAL_CUPHY_EVENT,
                   "Invalid shared BFW inputs: groups={} max_groups={} groups_present={} "
                   "channel_estimates_present={} channel_count={} outputs_present={}",
                   parameters.group_count, limits.max_groups, parameters.groups != nullptr,
                   parameters.channel_estimates != nullptr, parameters.channel_estimate_count,
                   parameters.output_buffers != nullptr);
        return false;
    }

    // Check metadata only first. No layer or output pointer may be indexed until
    // every group fits the storage bounds shared by ML-based BFW and rZF.
    uint32_t total_layers{};
    for(const auto& group : std::span{parameters.groups, parameters.group_count})
    {
        if(group.nBfLayers > limits.max_total_layers - total_layers)
        {
            NVLOGE_NO_FMT(NVLOG_BFW, AERIAL_CUPHY_EVENT,
                       "BFW layer capacity exceeded: group={} requested_layers={} capacity={}",
                       &group - parameters.groups, total_layers + group.nBfLayers, limits.max_total_layers);
            return false;
        }
        total_layers += group.nBfLayers;
    }
    for(uint16_t index = 0; index < parameters.group_count; ++index)
    {
        const auto& group = parameters.groups[index];
        if(group.pBfLayerPrm == nullptr || group.nBfLayers == 0 || group.nPrbGrp == 0
           || group.coefBufIdx >= parameters.group_count
           || parameters.output_buffers[group.coefBufIdx] == nullptr)
        {
            NVLOGE_NO_FMT(NVLOG_BFW, AERIAL_CUPHY_EVENT,
                       "Invalid BFW group descriptors: group={} layers={} prgs={} layers_present={} "
                       "coef_buffer_index={} output_count={} coef_buffer_present={}",
                       index, static_cast<unsigned>(group.nBfLayers), static_cast<unsigned>(group.nPrbGrp),
                       group.pBfLayerPrm != nullptr, static_cast<unsigned>(group.coefBufIdx), parameters.group_count,
                       group.coefBufIdx < parameters.group_count && parameters.output_buffers[group.coefBufIdx] != nullptr);
            return false;
        }
        for(uint32_t layer = 0; layer < group.nBfLayers; ++layer)
        {
            const auto channelIndex = group.pBfLayerPrm[layer].chEstInfoBufIdx;
            if(channelIndex >= parameters.channel_estimate_count)
            {
                NVLOGE_NO_FMT(NVLOG_BFW, AERIAL_CUPHY_EVENT,
                           "BFW channel-estimate index out of range: group={} layer={} index={} count={}",
                           index, layer, channelIndex, parameters.channel_estimate_count);
                return false;
            }
            const auto& channel = parameters.channel_estimates[channelIndex];
            if(channel.tChEstBuffer.desc == nullptr || channel.tChEstBuffer.pAddr == nullptr)
            {
                NVLOGE_NO_FMT(NVLOG_BFW, AERIAL_CUPHY_EVENT,
                           "Invalid BFW SRS tensor: group={} layer={} channel_index={} descriptor_present={} data_present={}",
                           index, layer, channelIndex, channel.tChEstBuffer.desc != nullptr, channel.tChEstBuffer.pAddr != nullptr);
                return false;
            }
#ifdef CUPHY_ENABLE_FLEXIBLE_BFW_PRB_GRPS
            // Both modules divide by this size when remapping SRS PRGs.
            if(channel.srsPrbGrpSize == 0)
            {
                NVLOGE_NO_FMT(NVLOG_BFW, AERIAL_CUPHY_EVENT,
                           "Invalid BFW SRS PRG size: group={} layer={} channel_index={} actual=0 expected_min=1",
                           index, layer, channelIndex);
                return false;
            }
#endif
            const auto& descriptor = static_cast<const tensor_desc&>(*channel.tChEstBuffer.desc);
            if(descriptor.type() != CUPHY_C_16F
               || cuphy::bfw::classifySrsPrgMapping(group, channel) == cuphy::bfw::RzfFallbackReason::invalidInput)
            {
                NVLOGE_NO_FMT(NVLOG_BFW, AERIAL_CUPHY_EVENT,
                           "Invalid shared BFW SRS input: group={} layer={} channel_index={} datatype={} expected_datatype={} "
                           "bfw_start_prb={} bfw_start_prg={} srs_start_prg={} srs_prg_size={}",
                           index, layer, channelIndex, static_cast<int>(descriptor.type()),
                           static_cast<int>(CUPHY_C_16F), static_cast<unsigned>(group.startPrb),
                           static_cast<unsigned>(group.startPrbGrp), static_cast<unsigned>(channel.startPrbGrp),
                           static_cast<unsigned>(channel.srsPrbGrpSize));
                return false;
            }
        }
    }
    return true;
}

/** Guard fallback geometry only; legacy setup validates the remaining inputs. */
[[nodiscard]] bool hasSupportedRzfGeometry(const BfwModuleSetup& parameters) noexcept
{
    if(parameters.groups == nullptr)
    {
        return false;
    }
    for(uint16_t index = 0; index < parameters.group_count; ++index)
    {
        const auto& group = parameters.groups[index];
        // Match the legacy BFC kernel selector, without changing the rZF module.
        const uint32_t maxLayers = group.nRxAnt == 64 ? 32 : group.nRxAnt == 32 ? 8 : 0;
        if(group.nBfLayers == 0 || group.nBfLayers > maxLayers)
        {
            NVLOGE_NO_FMT(NVLOG_BFW, AERIAL_CUPHY_EVENT,
                       "BFW invocation cannot fall back to rZF: group={} antennas={} layers={} max_layers={}",
                       index, static_cast<unsigned>(group.nRxAnt), static_cast<unsigned>(group.nBfLayers), maxLayers);
            return false;
        }
    }
    return true;
}

/**
 * Creation-time ML selection with a narrowly scoped, per-invocation rZF route.
 *
 * Both children are constructed before the critical phase. The sole qualified
 * MU group uses MLBF and SU groups use rZF; otherwise all groups use rZF.
 * Setup and execution errors are never retried through another backend.
 */
class MlBasedBfwWithRzfFallback final : public IBfwModule
{
public:
    MlBasedBfwWithRzfFallback(std::unique_ptr<IMlBfwModule> mlBased,
                              std::unique_ptr<IBfwModule> rzf,
                              const BfwInputLimits limits)
        : ml_based_(std::move(mlBased)), rzf_(std::move(rzf)), limits_(limits),
          su_groups_(limits.max_groups), su_outputs_(limits.max_groups)
    {
        if(ml_based_ == nullptr || rzf_ == nullptr)
        {
            throw std::invalid_argument("ML-based BFW fallback requires both modules");
        }
    }

    [[nodiscard]] cuphyStatus_t setup(const BfwModuleSetup& parameters) noexcept override
    {
        route_ = Route::none;
        selected_ = nullptr;
        error_[0] = '\0';

        // This check must precede the SNR/PRG policy, which may select rZF
        // without querying ML capability. Neither module can use missing data.
        if(!has_required_bfw_inputs(parameters, limits_))
        {
            std::snprintf(error_.data(), error_.size(), "%s", "invalid shared BFW input descriptors");
            return CUPHY_STATUS_INVALID_ARGUMENT;
        }

        using Reason = cuphy::bfw::RzfFallbackReason;
        cuphy::bfw::RzfFallbackDecision fallback =
            cuphy::bfw::decideWholeInvocationRzfFallback(parameters.group_count,
                                                         parameters.groups);
        BfwModuleSetup mlSetup{parameters};
        if(!fallback.useRzf)
        {
            // Only the copied descriptor uses the subset-local output index.
            mu_group_ = parameters.groups[fallback.groupIndex];
            mu_output_[0] = parameters.output_buffers[mu_group_.coefBufIdx];
            mu_group_.coefBufIdx = 0;
            mlSetup.group_count = 1;
            mlSetup.groups = &mu_group_;
            mlSetup.output_buffers = mu_output_.data();
            const Reason capability = ml_based_->canServe(mlSetup);
            if(capability == Reason::invalidInput)
            {
                std::snprintf(error_.data(), error_.size(), "%s",
                              "invalid ML-based BFW input descriptors or static limits");
                return CUPHY_STATUS_INVALID_ARGUMENT;
            }
            fallback.reason = capability;
            fallback.useRzf = fallback.reason != Reason::none;
        }
        if(fallback.useRzf)
        {
            const bool rzfSupported = hasSupportedRzfGeometry(parameters);
            logRouting(parameters, fallback, rzfSupported ? "rZF" : "rejected", 0);
            if(!rzfSupported)
            {
                selected_ = nullptr;
                std::snprintf(error_.data(), error_.size(),
                              "neither ML-based BFW nor rZF can serve invocation (%s)",
                              cuphy::bfw::fallbackReasonName(fallback.reason));
                return CUPHY_STATUS_INVALID_ARGUMENT;
            }
            selected_ = rzf_.get();
            const auto status{selected_->setup(parameters)};
            if(status == CUPHY_STATUS_SUCCESS)
            {
                route_ = Route::rzf;
            }
            return status;
        }

        uint16_t suCount{};
        for(uint16_t index = 0; index < parameters.group_count; ++index)
        {
            if(index == fallback.groupIndex)
            {
                continue;
            }
            su_groups_[suCount] = parameters.groups[index];
            su_outputs_[suCount] = parameters.output_buffers[su_groups_[suCount].coefBufIdx];
            su_groups_[suCount].coefBufIdx = suCount;
            ++suCount;
        }
        BfwModuleSetup suSetup{parameters};
        suSetup.group_count = suCount;
        suSetup.groups = su_groups_.data();
        suSetup.output_buffers = su_outputs_.data();
        if(suCount != 0 && !hasSupportedRzfGeometry(suSetup))
        {
            std::snprintf(error_.data(), error_.size(), "%s", "unsupported SU geometry for rZF");
            return CUPHY_STATUS_INVALID_ARGUMENT;
        }

        selected_ = ml_based_.get();
        auto status{selected_->setup(mlSetup)};
        if(status != CUPHY_STATUS_SUCCESS)
        {
            return status;
        }
        if(suCount != 0)
        {
            selected_ = rzf_.get();
            status = selected_->setup(suSetup);
            if(status != CUPHY_STATUS_SUCCESS)
            {
                return status;
            }
        }
        route_ = suCount == 0 ? Route::mlbf : Route::mixed;
        return CUPHY_STATUS_SUCCESS;
    }

    [[nodiscard]] cuphyStatus_t enqueue(CUstream stream) noexcept override
    {
        if(route_ == Route::none)
        {
            std::snprintf(error_.data(), error_.size(), "%s",
                          "BFW enqueue called before setup");
            return CUPHY_STATUS_INVALID_ARGUMENT;
        }
        const bool runSu{route_ == Route::mixed};
        selected_ = route_ == Route::rzf ? rzf_.get() : ml_based_.get();
        auto status{selected_->enqueue(stream)};
        if(status == CUPHY_STATUS_SUCCESS && runSu)
        {
            selected_ = rzf_.get();
            status = selected_->enqueue(stream);
        }
        if(status != CUPHY_STATUS_SUCCESS)
        {
            route_ = Route::none;
        }
        return status;
    }

    [[nodiscard]] uint32_t activeEntries() const noexcept override
    {
        return route_ == Route::mlbf || route_ == Route::mixed ? ml_based_->activeEntries() : 0;
    }

    [[nodiscard]] const char* name() const noexcept override
    {
        if(route_ == Route::mixed)
        {
            return "ML-based+rZF";
        }
        if(route_ == Route::mlbf)
        {
            return ml_based_->name();
        }
        if(route_ == Route::rzf)
        {
            return rzf_->name();
        }
        return selected_ != nullptr ? selected_->name() : "ML-based/rZF";
    }

    [[nodiscard]] const char* lastError() const noexcept override
    {
        return error_[0] != '\0' || selected_ == nullptr
                   ? error_.data() : selected_->lastError();
    }

private:
    enum class Route : uint8_t { none, rzf, mlbf, mixed };

    /** Log each routing reason once per instance; retain its occurrence count. */
    void logRouting(const BfwModuleSetup& parameters,
                    const cuphy::bfw::RzfFallbackDecision& decision,
                    const std::string_view module,
                    const uint32_t entries) noexcept
    {
        auto& occurrences = fallbackCounts_[static_cast<std::size_t>(decision.reason)];
        if(occurrences != std::numeric_limits<uint64_t>::max())
        {
            ++occurrences;
        }
        if(occurrences != 1)
        {
            return;
        }
        if(decision.reason == cuphy::bfw::RzfFallbackReason::multipleMuGroups && module == "rZF")
        {
            NVLOGW_FMT(NVLOG_BFW,
                       "BFW routing: module={}, reason={}, groups={}, mu_groups={}, su_groups={}, "
                       "group={}, active_entries={}, reason_count={} | ML-BFW unsupported: {} MU groups "
                       "in one BFW invocation; using rZF for all groups. Current L1 MLBF routing supports "
                       "one MU group per invocation; L2 is expected to schedule at most one MU group.",
                       module, cuphy::bfw::fallbackReasonName(decision.reason), parameters.group_count,
                       decision.muGroupCount, decision.suGroupCount, decision.groupIndex, entries, occurrences,
                       decision.muGroupCount);
        }
        else
        {
            NVLOGC_FMT(NVLOG_BFW,
                       "BFW routing: module={}, reason={}, groups={}, mu_groups={}, su_groups={}, "
                       "group={}, active_entries={}, reason_count={}",
                       module, cuphy::bfw::fallbackReasonName(decision.reason), parameters.group_count,
                       decision.muGroupCount, decision.suGroupCount, decision.groupIndex, entries, occurrences);
        }
        if(decision.reason == cuphy::bfw::RzfFallbackReason::targetSnrNotProvided
           || decision.reason == cuphy::bfw::RzfFallbackReason::prgSizeNotQualified)
        {
            const auto& group = parameters.groups[decision.groupIndex];
            const bool snrBufferPresent{group.pUeSnrDb != nullptr};
            const float snrDb{snrBufferPresent ? group.pUeSnrDb[decision.ueIndex]
                                               : std::numeric_limits<float>::quiet_NaN()};
            NVLOGC_FMT(NVLOG_BFW,
                       "BFW MU qualification: group={} ue={} ues={} layers={} prgs={} prg_size={} "
                       "snr_buffer_present={} snr_present={} snr_db={}",
                       decision.groupIndex, decision.ueIndex, static_cast<unsigned>(group.nBfUes),
                       static_cast<unsigned>(group.nBfLayers), static_cast<unsigned>(group.nPrbGrp),
                       static_cast<unsigned>(group.bfwPrbGrpSize), snrBufferPresent, std::isfinite(snrDb), snrDb);
        }
    }

    static constexpr std::size_t ERROR_BUFFER_SIZE{128U};

    std::unique_ptr<IMlBfwModule> ml_based_{};
    std::unique_ptr<IBfwModule> rzf_{};
    const BfwInputLimits limits_{};
    // Sized once at creation; subset descriptors remain stable through enqueue.
    std::vector<cuphyBfwUeGrpPrm_t> su_groups_;
    std::vector<uint8_t*> su_outputs_;
    cuphyBfwUeGrpPrm_t mu_group_{};
    std::array<uint8_t*, 1> mu_output_{};
    Route route_{};
    IBfwModule* selected_{};
    std::array<uint64_t, static_cast<std::size_t>(cuphy::bfw::RzfFallbackReason::count)>
        fallbackCounts_{};
    std::array<char, ERROR_BUFFER_SIZE> error_{};
};

} // namespace

std::unique_ptr<IBfwModule>
createMlBasedBfwWithRzfFallback(std::unique_ptr<IMlBfwModule> mlBased,
                                std::unique_ptr<IBfwModule> rzf,
                                const BfwInputLimits limits)
{
    return std::make_unique<MlBasedBfwWithRzfFallback>(std::move(mlBased),
                                                       std::move(rzf), limits);
}
