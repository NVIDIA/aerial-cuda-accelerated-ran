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

#if !defined(TDL_PDP_TABLE_H_INCLUDED_)
#define TDL_PDP_TABLE_H_INCLUDED_

// TDL power-delay profiles and fixed LOS phase tables.

// TS 38.101-4 V18.13.0 Annex B.1, referenced by TS 38.141-2 Annex J.2.
// Entries are phase in turns, indexed by [rx][tx]; antenna-specific selection
// and special cases are handled by simplifiedTdlLosPhase in tdl_chan.cu.
inline constexpr float simplifiedTdlLosPhases4[8][4] = {
    {0, 0, .25f, .25f}, {0, 0, .75f, .75f},
    {0, 0, .25f, .75f}, {0, 0, .75f, .25f},
    {0, .5f, .25f, .25f}, {0, .5f, .75f, .75f},
    {0, .5f, .25f, .75f}, {0, .5f, .75f, .25f}
};
inline constexpr float simplifiedTdlLosPhases8[8][8] = {
    {0, 0, 0, 0, .25f, .25f, .25f, .25f},
    {0, 0, 0, 0, .75f, .75f, .75f, .75f},
    {0, 0, .5f, .5f, .25f, .25f, .75f, .75f},
    {0, 0, .5f, .5f, .75f, .75f, .25f, .25f},
    {0, .5f, 0, .5f, .25f, .75f, .25f, .75f},
    {0, .5f, 0, .5f, .75f, .25f, .75f, .25f},
    {0, .5f, .5f, 0, .25f, .75f, .75f, .25f},
    {0, .5f, .5f, 0, .75f, .25f, .25f, .75f}
};


// TS 38.141-1 Annex G.2.1.1 / TS 38.141-2 Annex J.2.1.1.
// TDL-A, B, C [0,12], [13,24], [25,36]
float pdp_38141_const[99*2] = {
// TDL-A
    0 /30.0f, -15.5,
    10/30.0f, 0,
    15/30.0f, -5.1,
    20/30.0f, -5.1,
    25/30.0f, -9.6,
    50/30.0f, -8.2,
    65/30.0f, -13.1,
    75/30.0f, -11.5,
    105/30.0f, -11.0, 
    135/30.0f, -16.2, 
    150/30.0f, -16.6, 
    290/30.0f, -26.2, 
// TDL-B
    0, 0, 
    10/100.0f, -2.2, 
    20/100.0f, -0.6, 
    30/100.0f, -0.6, 
    35/100.0f, -0.3, 
    45/100.0f, -1.2, 
    55/100.0f, -5.9, 
    120/100.0f, -2.2, 
    170/100.0f, -0.8, 
    245/100.0f, -6.3, 
    330/100.0f, -7.5, 
    480/100.0f, -7.1, 
// TDL-C
    0, -6.9,
    65/300.0f, 0, 
    70/300.0f, -7.7, 
    190/300.0f, -2.5, 
    195/300.0f, -2.4, 
    200/300.0f, -9.9, 
    240/300.0f, -8.0, 
    325/300.0f, -6.6, 
    520/300.0f, -7.1, 
    1045/300.0f, -13.0, 
    1510/300.0f, -14.2, 
    2595/300.0f, -16.0
};

// TS 38.141-2 V18.13.0, Tables J.2.1.2-2a, -2b and -3.
// Delays are normalized by the fixed table delay spread (ns).
inline constexpr float pdp_tdla10[] = {
    0, -16.1, 4/10.0f, 0, 6/10.0f, -4, 8/10.0f, -10.2,
    16/10.0f, -18.6, 18/10.0f, -9.3, 22/10.0f, -13.7, 24/10.0f, -17.9,
    26/10.0f, -13.5, 30/10.0f, -14, 40/10.0f, -15.4, 44/10.0f, -18.9,
    46/10.0f, -21.0, 48/10.0f, -21.6, 50/10.0f, -19.3, 96/10.0f, -25.9
};
// Ten delay taps; the first has separate specular and diffuse rows.
inline constexpr float pdp_tdld10[] = {
    0, -0.2, 0, -12.4, 6/10.0f, -21.1, 14/10.0f, -16.7,
    18/10.0f, -18.3, 26/10.0f, -22, 40/10.0f, -27.9,
    80/10.0f, -23.7, 94/10.0f, -24.9, 98/10.0f, -30.0, 126/10.0f, -27.7
};
inline constexpr float pdp_tdld30[] = {
    0, -0.2, 0, -12.4, 20/30.0f, -21, 40/30.0f, -16.7,
    55/30.0f, -18.3, 80/30.0f, -21.9, 120/30.0f, -27.8,
    240/30.0f, -23.6, 285/30.0f, -24.8, 290/30.0f, -30.0, 375/30.0f, -27.6
};

// pdp table for TDL, TR 38.901 Section 7.7.2
// TDL-A, B, C, D, E [0,22], [23,45], [46,69], [70,83], [84,98]
float pdp_38901_const[99*2] = {
// TDL-A
    0.0000, -13.4,
    0.3819, 0,
    0.4025, -2.2,
    0.5868, -4,
    0.4610, -6,
    0.5375, -8.2,
    0.6708, -9.9,
    0.5750, -10.5,
    0.7618, -7.5,
    1.5375, -15.9,
    1.8978, -6.6,
    2.2242, -16.7,
    2.1718, -12.4,
    2.4942, -15.2,
    2.5119, -10.8,
    3.0582, -11.3,
    4.0810, -12.7,
    4.4579, -16.2,
    4.5695, -18.3,
    4.7966, -18.9,
    5.0066, -16.6,
    5.3043, -19.9,
    9.6586, -29.7,
// TDL-B
    0.0000, 0,
    0.1072, -2.2,
    0.2155, -4,
    0.2095, -3.2,
    0.2870, -9.8,
    0.2986, -1.2,
    0.3752, -3.4,
    0.5055, -5.2,
    0.3681, -7.6,
    0.3697, -3,
    0.5700, -8.9,
    0.5283, -9,
    1.1021, -4.8,
    1.2756, -5.7,
    1.5474, -7.5,
    1.7842, -1.9,
    2.0169, -7.6,
    2.8294, -12.2,
    3.0219, -9.8,
    3.6187, -11.4,
    4.1067, -14.9,
    4.2790, -9.2,
    4.7834, -11.3,
// TDL-C
    0, -4.4,
    0.2099, -1.2,
    0.2219, -3.5,
    0.2329, -5.2,
    0.2176, -2.5,
    0.6366, 0,
    0.6448, -2.2,
    0.6560, -3.9,
    0.6584, -7.4,
    0.7935, -7.1,
    0.8213, -10.7,
    0.9336, -11.1,
    1.2285, -5.1,
    1.3083, -6.8,
    2.1704, -8.7,
    2.7105, -13.2,
    4.2589, -13.9,
    4.6003, -13.9,
    5.4902, -15.8,
    5.6077, -17.1,
    6.3065, -16,
    6.6374, -15.7,
    7.0427, -21.6,
    8.6523, -22.8,
// TDL-D
    0, -0.2, // LOS path
    0, -13.5,
    0.035, -18.8,
    0.612, -21,
    1.363, -22.8,
    1.405, -17.9,
    1.804, -20.1,
    2.596, -21.9,
    1.775, -22.9,
    4.042, -27.8,
    7.937, -23.6,
    9.424, -24.8,
    9.708, -30.0,
    12.525, -27.7,
// TDL-E
    0, -0.03, // LOS path
    0, -22.03,
    0.5133, -15.8,
    0.5440, -18.1,
    0.5630, -19.8,
    0.5440, -22.9,
    0.7112, -22.4,
    1.9092, -18.6,
    1.9293, -20.8,
    1.9589, -22.6,
    2.6426, -22.3,
    3.7136, -25.6,
    5.4524, -20.2,
    12.0034, -29.8,
    20.6519, -29.2
};

#endif // !defined(TDL_PDP_TABLE_H_INCLUDED_)
