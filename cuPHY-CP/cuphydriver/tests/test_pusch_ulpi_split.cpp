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

#include <array>

#include <gtest/gtest.h>

#include "pusch_ulpi_split.hpp"

namespace {

TEST(PuschUlpiaIqGeom, FullBandEightLayers)
{
    // 273 PRB × 12 tones, 14 OFDM symbols, MAX_ULPI_LAYERS
    nv::PuschUlpiaIqGeom const g = nv::pusch_ulpia_iq_geom(273, 8);
    EXPECT_EQ(g.n_freq, 3276);
    EXPECT_EQ(g.n_sym, 14);
    EXPECT_EQ(g.n_layers, 8);
}

TEST(PuschUlpiaIqBufBytes, FullBandEightLayers)
{
    EXPECT_EQ(nv::pusch_ulpia_iq_buf_bytes(273, 8), 3276U * 14U * 8U * sizeof(uint32_t));
}

TEST(PuschUlpiaReeInvGeom, FullBandEightLayersFourNh)
{
    // N_SC=12, MAX_ULPI_LAYERS, 273 PRB, kMaxDmrsSymbols
    nv::PuschUlpiaReeInvGeom const g =
        nv::pusch_ulpia_reeinv_geom(273, 8, nv::kMaxDmrsSymbols);
    EXPECT_EQ(g.n_sc, 12);
    EXPECT_EQ(g.n_layers, 8);
    EXPECT_EQ(g.n_prb, 273);
    EXPECT_EQ(g.n_h, 4);
    EXPECT_EQ(nv::kMaxDmrsSymbols, 4);
}

TEST(PuschUlpiaReeInvBufBytes, FullBandEightLayersFourNh)
{
    EXPECT_EQ(nv::pusch_ulpia_reeinv_buf_bytes(273, 8, nv::kMaxDmrsSymbols),
              12U * 8U * 273U * 4U * sizeof(float));
}

TEST(PuschUlpiaExpectedUplanePrbs, SdmaGroupCountsEveryUeLayer)
{
    // Pattern 79: one UE group of 8 UEs x 1 layer on PRBs 26-272, 14 symbols.
    const std::array<nv::PuschUlpiaUplaneGroup, 1> groups{{{.n_prb = 247, .n_sym = 14, .n_layers = 8}}};
    EXPECT_EQ(nv::pusch_ulpia_expected_uplane_prbs(groups), 247U * 14U * 8U);
}

TEST(PuschUlpiaExpectedUplanePrbs, GroupsWithDifferentLayersSumSeparately)
{
    // A 4-layer group and a 1-layer group on other PRBs: neither takes the other's layer count.
    const std::array<nv::PuschUlpiaUplaneGroup, 2> groups{{
        {.n_prb = 100, .n_sym = 12, .n_layers = 4},
        {.n_prb = 20, .n_sym = 14, .n_layers = 1},
    }};
    EXPECT_EQ(nv::pusch_ulpia_expected_uplane_prbs(groups), 100U * 12U * 4U + 20U * 14U * 1U);
}

TEST(PuschUlpiaExpectedUplanePrbs, NoGroupsIsZero)
{
    EXPECT_EQ(nv::pusch_ulpia_expected_uplane_prbs({}), 0U);
}

}  // namespace
