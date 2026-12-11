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
#include "cuphy.hpp"

#include <memory>
#include <utility>

namespace {

constexpr bool selectsMlBasedBfw(uint32_t module) noexcept
{
    return module == static_cast<uint32_t>(CUPHY_DL_BFW_MODULE_MLBF);
}

static_assert(!selectsMlBasedBfw(CUPHY_DL_BFW_MODULE_RZF));
static_assert(selectsMlBasedBfw(CUPHY_DL_BFW_MODULE_MLBF));
static_assert(!selectsMlBasedBfw(2U));

} // namespace

std::unique_ptr<IBfwModule>
createRzfBfwModule(const cuphyBfwStatPrms_t& parameters,
                      cuphyMemoryFootprint* memoryFootprint,
                      CUstream creationStream,
                      bool enableBatchedMemcpy);

std::unique_ptr<IMlBfwModule>
createMlBasedBfwModule(const cuphyBfwStatPrms_t& parameters,
                          const cuphyMlBfwConfig_t& config,
                          CUstream creationStream);

std::unique_ptr<IBfwModule>
createBfwModule(const cuphyBfwStatPrms_t& parameters,
                cuphyMemoryFootprint* memoryFootprint,
                CUstream creationStream,
                bool enableLegacyBatchedMemcpy)
{
    // Match the PUSCH ChEst creation pattern: the public create API delegates
    // implementation selection to the internal module factory.
    if(selectsMlBasedBfw(static_cast<uint32_t>(parameters.dlBfwModule)))
    {
        auto mlBased = createMlBasedBfwModule(parameters, parameters.mlBfw, creationStream);
        auto rzf = createRzfBfwModule(parameters, memoryFootprint, creationStream,
                                      enableLegacyBatchedMemcpy);
        return createMlBasedBfwWithRzfFallback(
            std::move(mlBased), std::move(rzf),
            BfwInputLimits{.max_groups = parameters.nMaxUeGrps,
                           .max_total_layers = parameters.nMaxTotalLayers});
    }

    return createRzfBfwModule(parameters, memoryFootprint, creationStream,
                                 enableLegacyBatchedMemcpy);
}
