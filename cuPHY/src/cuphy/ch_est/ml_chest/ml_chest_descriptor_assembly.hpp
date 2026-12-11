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

#ifndef CH_EST_ML_CHEST_DESCRIPTOR_ASSEMBLY_HPP
#define CH_EST_ML_CHEST_DESCRIPTOR_ASSEMBLY_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

#include "cuphy.h"
#include "ml_chest_routing.hpp"
#include "ml_chest_slot_staging.hpp"

namespace ch_est {

/**
 * @brief Pilot-padding mode of one layer of an admitted group.
 * @param[in] group Conventionally validated host metadata.
 * @param[in] layer Layer index in [0, group.nLayers).
 * @return MLBASED_MUX_CDM when the group also schedules the layer's frequency-domain
 * OCC partner (port ^ 1), else MLBASED_MUX_FDM. Matches the LLS bundle's
 * cdm_selection for any port set, independent of the routing layer limit.
 */
[[nodiscard]] inline mlbasedMultiplexingMode_t mlBasedLayerMultiplexing(
    const cuphyPuschRxUeGrpPrms_t& group, const uint16_t layer) noexcept
{
    const uint32_t partner = static_cast<uint32_t>(group.dmrsPortIdxs[layer]) ^ 1U;
    for (uint16_t other = 0; other < group.nLayers; ++other) {
        if (group.dmrsPortIdxs[other] == partner) {
            return MLBASED_MUX_CDM;
        }
    }
    return MLBASED_MUX_FDM;
}

/**
 * @brief Expand admitted groups into bounded plan/group/layer/occasion order.
 * @param[in] groups Conventionally validated host metadata; tensor pointers are opaque.
 * @param[in] routes Whole-group admission decisions for the same active group prefix.
 * @param[out] staging Packed descriptors and first-occasion indices; unchanged on failure.
 * @return CUPHY_STATUS_SUCCESS, or CUPHY_STATUS_INVALID_ARGUMENT for mismatched
 * spans, invalid admitted-group dimensions/plan, or an expansion beyond capacity.
 * @note No allocation, logging, CUDA calls or tensor access. No assembler or CUDA
 * context is needed. Independent input/output spans may be used concurrently.
 */
[[nodiscard]] inline cuphyStatus_t expandMlBasedDescriptors(
    const std::span<const cuphyPuschRxUeGrpPrms_t> groups,
    const std::span<const MlBasedGroupRoute> routes,
    MlBasedSlotStaging& staging) noexcept
{
    if (groups.size() > MAX_N_USER_GROUPS_SUPPORTED || routes.size() < groups.size()) {
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }
    std::array<uint32_t, kMlBasedPlanCount> counts{};
    uint32_t samples{};
    // Prove all bounds before touching the caller's staging window.
    for (std::size_t groupIndex = 0; groupIndex < groups.size(); ++groupIndex) {
        const auto& route = routes[groupIndex];
        if (!route.usesMl()) {
            continue;
        }
        const auto& group = groups[groupIndex];
        const uint32_t occasions = static_cast<uint32_t>(group.dmrsAddlnPos) + 1U;
        if (!route.plan || *route.plan >= kMlBasedPlanCount
            || group.nLayers == 0 || group.nLayers > kMlBasedRoutingMaxLayers
            || occasions > kMlBasedRoutingMaxDmrsOccasions
            || group.nPrb == 0 || group.nPrb > MAX_N_PRBS_SUPPORTED) {
            return CUPHY_STATUS_INVALID_ARGUMENT;
        }
        const uint32_t groupSamples = group.nLayers * occasions;
        if (groupSamples > kMlBasedStagingCapacity - samples) {
            return CUPHY_STATUS_INVALID_ARGUMENT;
        }
        counts[*route.plan] += groupSamples;
        samples += groupSamples;
    }

    staging = MlBasedSlotStaging{};
    staging.activeLen = samples;
    staging.planCount = counts;
    uint32_t cursor{};
    for (uint32_t plan = 0; plan < kMlBasedPlanCount; ++plan) {
        staging.planOffset[plan] = cursor;
        if (counts[plan] != 0) {
            staging.activePlanMask |= 1U << plan;
        }
        cursor += counts[plan];
    }

    auto writeCursor = staging.planOffset;
    for (std::size_t groupIndex = 0; groupIndex < groups.size(); ++groupIndex) {
        if (!routes[groupIndex].usesMl()) {
            continue;
        }
        const auto& group = groups[groupIndex];
        const uint32_t plan = *routes[groupIndex].plan;
        const uint16_t occasions = group.dmrsAddlnPos + 1;
        for (uint16_t layer = 0; layer < group.nLayers; ++layer) {
            const auto mux = mlBasedLayerMultiplexing(group, layer);
            for (uint16_t occasion = 0; occasion < occasions; ++occasion) {
                const uint32_t index = writeCursor[plan]++;
                auto& desc = staging.descs[index];
                desc.ls_addr = group.tInfoDmrsLSEst.pAddr;
                desc.h_est_addr = group.tInfoHEst.pAddr;
                for (std::size_t axis = 0; axis < desc.ls_strides.size(); ++axis) {
                    desc.ls_strides[axis] = group.tInfoDmrsLSEst.strides[axis];
                    desc.h_strides[axis] = group.tInfoHEst.strides[axis];
                }
                desc.n_pilot_sc = static_cast<int32_t>(group.nPrb * kMlBasedRoutingPilotsPerPrb);
                desc.layer_idx = layer;
                desc.n_dmrs_syms = 1;
                desc.dmrs_sym_first = static_cast<int16_t>(occasion);
                desc.multiplexing_mode = static_cast<int16_t>(mux);
                desc.port_parity = static_cast<int16_t>((group.dmrsPortIdxs[layer] >> 1) & 0x1);
                if (occasion == 0) {
                    const uint32_t entry = staging.firstOccasionCount[plan]++;
                    staging.firstOccasionIndices[staging.planOffset[plan] + entry] = index;
                }
            }
        }
    }
    return CUPHY_STATUS_SUCCESS;
}

} // namespace ch_est

#endif // CH_EST_ML_CHEST_DESCRIPTOR_ASSEMBLY_HPP
