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

#ifndef CUPHY_CHANNELS_CSIRS_UTILS_HPP_INCLUDED_
#define CUPHY_CHANNELS_CSIRS_UTILS_HPP_INCLUDED_

#include <array>
#include <bit>
#include <cstddef>
#include <span>
#include <tl/expected.hpp>
#include "utils.cuh"

namespace cuphy
{

/**
 * Obtain a cell's source RRC span after checking its bounds.
 * @param[in] params Source array with the length declared by the API's summed cell counts.
 * @param[in] start First source parameter for the cell.
 * @param[in] count Number of source parameters for the cell.
 * @return Validated source span or CUPHY_STATUS_INVALID_ARGUMENT.
 */
[[nodiscard]] inline tl::expected<std::span<const cuphyCsirsRrcDynPrm_t>, cuphyStatus_t>
validatedCsirsRrcSpan(std::span<const cuphyCsirsRrcDynPrm_t> params, std::size_t start, std::size_t count)
{
    if(start > params.size() || count > params.size() - start)
    {
        return tl::make_unexpected(CUPHY_STATUS_INVALID_ARGUMENT);
    }
    return params.subspan(start, count);
}

struct CsirsRrcDerivedParams
{
    uint8_t seqIndexCount{};
    uint8_t genEvenRB{};
    float rho{};
    float alpha{};
    float beta{};
    std::array<uint8_t, CUPHY_CSIRS_MAX_KI_INDEX_LENGTH> ki{};
};

/**
 * Validate an RRC record and derive the fields shared by CSI-RS TX and RX.
 * @param[in] rrc CSI-RS resource configuration.
 * @return Derived parameters or a diagnostic describing the invalid field.
 */
[[nodiscard]] inline tl::expected<CsirsRrcDerivedParams, const char*>
deriveCsirsRrcParams(const cuphyCsirsRrcDynPrm_t& rrc)
{
    const auto row = rrc.row;
    if(row == 0 || row > CUPHY_CSIRS_SYMBOL_LOCATION_TABLE_LENGTH)
    {
        return tl::make_unexpected("row outside the supported range");
    }
    if(rrc.csiType == cuphyCsiType_t::TRS && (row != 1 || rrc.freqDensity != 3))
    {
        return tl::make_unexpected("TRS requires row 1 and frequency density 3");
    }

    CsirsRrcDerivedParams params{};
    switch(rrc.cdmType)
    {
        case cuphyCdmType_t::NO_CDM:       params.seqIndexCount = 1; break;
        case cuphyCdmType_t::CDM2_FD:     params.seqIndexCount = 2; break;
        case cuphyCdmType_t::CDM4_FD2_TD2: params.seqIndexCount = 4; break;
        case cuphyCdmType_t::CDM8_FD2_TD4: params.seqIndexCount = 8; break;
        default: return tl::make_unexpected("unknown CDM type");
    }

    switch(rrc.freqDensity)
    {
        case 0:
            params.genEvenRB = 1;
            [[fallthrough]];
        case 1:
            params.rho = 0.5f;
            break;
        case 2:
            params.rho = 1.0f;
            break;
        case 3:
            params.rho = 3.0f;
            break;
        default: return tl::make_unexpected("unknown frequency density");
    }

    params.alpha = csirsRowDataNumPorts[row - 1] == 1 ? params.rho : 2.0f * params.rho;
    params.beta = rrc.csiType == cuphyCsiType_t::ZP_CSI_RS ? 0.0f : rrc.beta;

    const int kScale = row <= 2 ? 1 : (row == 4 ? 4 : 2);
    auto bitmap = rrc.freqDomain;
    for(auto& k : params.ki)
    {
        if(bitmap == 0)
        {
            break;
        }
        k = static_cast<uint8_t>(kScale * std::countr_zero(bitmap));
        bitmap &= bitmap - 1;
    }

    return params;
}

} // namespace cuphy

#endif // CUPHY_CHANNELS_CSIRS_UTILS_HPP_INCLUDED_
