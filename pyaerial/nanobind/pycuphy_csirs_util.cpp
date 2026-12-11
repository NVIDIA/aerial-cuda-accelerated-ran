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

#include <iostream>

#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/complex.h>
#include <nanobind/ndarray.h>

#include "cuphy_api.h"
#include "pycuphy_csirs_util.hpp"


namespace nb = nanobind;

namespace pycuphy {

void readCsiRsRrcDynPrms(const nb::object& pyCsiRsRrcDynPrms,
                         cuphyCsirsRrcDynPrm_t& csiRsRrcDynPrms) {
    csiRsRrcDynPrms.startRb = nb::cast<uint16_t>(pyCsiRsRrcDynPrms.attr("start_prb"));
    csiRsRrcDynPrms.nRb = nb::cast<uint16_t>(pyCsiRsRrcDynPrms.attr("num_prb"));
    const nb::list freqAlloc = pyCsiRsRrcDynPrms.attr("freq_alloc");
    uint16_t freqDomain = 0;
    for(int i = 0; i < 16; i++) {
        const auto bit = nb::cast<uint16_t>(freqAlloc[freqAlloc.size() - i - 1]);
        freqDomain |= ((bit & 0x001) << i);
    }
    csiRsRrcDynPrms.freqDomain = freqDomain;
    csiRsRrcDynPrms.row = nb::cast<uint8_t>(pyCsiRsRrcDynPrms.attr("row"));
    csiRsRrcDynPrms.symbL0 = nb::cast<uint8_t>(pyCsiRsRrcDynPrms.attr("symb_L0"));
    csiRsRrcDynPrms.symbL1 = nb::cast<uint8_t>(pyCsiRsRrcDynPrms.attr("symb_L1"));
    csiRsRrcDynPrms.freqDensity = nb::cast<uint8_t>(pyCsiRsRrcDynPrms.attr("freq_density"));
    csiRsRrcDynPrms.scrambId = nb::cast<uint16_t>(pyCsiRsRrcDynPrms.attr("scramb_id"));
    csiRsRrcDynPrms.idxSlotInFrame = nb::cast<uint8_t>(pyCsiRsRrcDynPrms.attr("idx_slot_in_frame"));
    csiRsRrcDynPrms.csiType = NZP_CSI_RS;
    csiRsRrcDynPrms.cdmType = static_cast<cuphyCdmType_t>(nb::cast<uint8_t>(pyCsiRsRrcDynPrms.attr("cdm_type")));
    csiRsRrcDynPrms.beta = nb::cast<float>(pyCsiRsRrcDynPrms.attr("beta"));
    csiRsRrcDynPrms.enablePrcdBf = nb::cast<uint8_t>(pyCsiRsRrcDynPrms.attr("enable_precoding"));
    if(csiRsRrcDynPrms.enablePrcdBf) {
        csiRsRrcDynPrms.pmwPrmIdx = nb::cast<uint16_t>(pyCsiRsRrcDynPrms.attr("precoding_matrix_index"));
    }
    else {
        csiRsRrcDynPrms.pmwPrmIdx = 0;
    }

}

}  // namespace pycuphy