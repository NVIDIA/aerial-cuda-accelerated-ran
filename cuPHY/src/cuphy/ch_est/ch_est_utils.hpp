/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#ifndef CUPHY_CH_EST_UTILS_HPP
#define CUPHY_CH_EST_UTILS_HPP

#include <cstdint>

#include "cuphy.h"

// Currently serving channel estimate purpose.
// When this is extended to the rest of the kernels node manipulations, it can
// be moved to cuphy or any generic namespace.
namespace ch_est {

    inline constexpr uint32_t CH_EST_PRE_INVALID_LAUNCH_IDX = CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST;
    // LS-only selects one pre-kernel specialization for each supported combination of DMRS maximum
    // length and received-data element type. The standard PUSCH path fixes channel-estimate storage
    // to FP32 but accepts FP16 or FP32 received-data tensors, requiring up to four configurations.
    // Antenna count, layer count, PRB geometry, and per-PRG mode do not specialize this kernel.
    static constexpr uint32_t CH_EST_LS_ONLY_N_MAX_HET_CFGS = 4u;
    static_assert(CH_EST_LS_ONLY_N_MAX_HET_CFGS <=
                      CUPHY_PUSCH_RX_CH_EST_MULTISTAGE_MMSE_N_MAX_HET_CFGS,
                  "LS-only heterogeneous-config bound exceeds the dedicated Pre storage");

    /**
     * Maximum number of heterogeneous channel-estimation configurations for an algorithm.
     *
     * @param chEstAlgo Channel-estimation algorithm.
     * @return Maximum number of configuration records and corresponding graph nodes required.
     */
    [[nodiscard]] constexpr uint32_t chEstMaxHetCfgs(const cuphyPuschChEstAlgoType_t chEstAlgo) noexcept
    {
        switch(chEstAlgo)
        {
            case PUSCH_CH_EST_ALGO_TYPE_MULTISTAGE_MMSE_WITH_DELAY_EST:
                return CUPHY_PUSCH_RX_CH_EST_MULTISTAGE_MMSE_N_MAX_HET_CFGS;
            case PUSCH_CH_EST_ALGO_TYPE_LS_ONLY:
                return CH_EST_LS_ONLY_N_MAX_HET_CFGS;
            default:
                return CUPHY_PUSCH_RX_CH_EST_LEGACY_MMSE_N_MAX_HET_CFGS;
        }
    }

    /**
     * Whether the selected channel-estimation algorithm uses the fused pre-kernel work list.
     *
     * @param chEstAlgo Channel-estimation algorithm.
     * @return true when ChEst pre uses the fused work-list launch path.
     */
    [[nodiscard]] constexpr bool chEstPreUsesFusedWorkList(const cuphyPuschChEstAlgoType_t chEstAlgo) noexcept
    {
        return (chEstAlgo == PUSCH_CH_EST_ALGO_TYPE_MULTISTAGE_MMSE_WITH_DELAY_EST) ||
               (chEstAlgo == PUSCH_CH_EST_ALGO_TYPE_LS_ONLY);
    }

    /**
     * Select the fused pre-kernel launch used by the full-slot graph.
     *
     * @param hasSubSlotPreLaunch Whether launch index zero runs in a preceding sub-slot graph.
     * @return Launch index zero for an ordinary full-slot launch, or index one for the full-slot
     *         remainder after a sub-slot launch.
     */
    [[nodiscard]] constexpr uint32_t chEstPreFullSlotLaunchIdx(const bool hasSubSlotPreLaunch) noexcept
    {
        return hasSubSlotPreLaunch ? 1u : 0u;
    }

    [[nodiscard]] constexpr bool chEstPreFullSlotLaunchIdxIsValid(const uint32_t launchIdx) noexcept
    {
        return launchIdx <= chEstPreFullSlotLaunchIdx(true);
    }

    /**
     * @struct ChestCudaUtils is a simple utility wrapper needed by CUDA Chest Graph Manager.
     * It takes bool and convert it to @enum DisableAllNodes
     */
    struct ChestCudaUtils final {
        enum class DisableAllNodes : std::uint8_t {
            TRUE,
            FALSE,
        };
        /**
         * Given a boolean, translate it to one of the above strong enums values
         * @param disableAllNodes boolean to translate
         * @return Enum type see @enum DisableAllNodes
         */
        [[nodiscard]] static DisableAllNodes toDisableAllNodes(const bool disableAllNodes){
            return disableAllNodes ? DisableAllNodes::TRUE : DisableAllNodes::FALSE;
        }
    };

} // namespace ch_est

#endif //CUPHY_CH_EST_UTILS_HPP
