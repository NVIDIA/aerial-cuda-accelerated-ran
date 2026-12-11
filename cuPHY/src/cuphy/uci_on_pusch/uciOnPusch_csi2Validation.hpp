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

#ifndef CUPHY_UCI_ON_PUSCH_CSI2_VALIDATION_HPP_INCLUDED_
#define CUPHY_UCI_ON_PUSCH_CSI2_VALIDATION_HPP_INCLUDED_

#include "cuphy.h"

namespace cuphy
{
/**
 * Check metadata before CSI-P2 computation reads payload bits or builds a map index.
 * @param[in] report Report metadata in host memory.
 * @param[in] payloadBits Number of decoded CSI-P1 payload bits belonging to this UE.
 * @param[in] mapCount Number of maps available to the caller.
 * @return True when the fixed arrays, payload reads and aggregate shifts are safe.
 */
[[nodiscard]] inline bool validCsi2Report(const cuphyCalcCsi2SizePrm_t& report,
                                        uint32_t payloadBits, uint16_t mapCount)
{
    if(report.nPart1Prms > CUPHY_MAX_N_CSI1_PRMS || report.csi2sizeMapIdx >= mapCount) return false;
    uint32_t aggregateBits = 0;
    for(uint8_t i = 0; i < report.nPart1Prms; ++i)
    {
        const uint32_t size = report.prmSizes[i];
        if(uint32_t{report.prmOffsets[i]} + size > payloadBits) return false;
        aggregateBits += size;
    }
    return aggregateBits <= CUPHY_CSI2_MAP_INDEX_BITS;
}
} // namespace cuphy

#endif // CUPHY_UCI_ON_PUSCH_CSI2_VALIDATION_HPP_INCLUDED_
