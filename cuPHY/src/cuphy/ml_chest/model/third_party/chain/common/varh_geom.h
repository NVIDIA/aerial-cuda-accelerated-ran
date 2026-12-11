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

#ifndef CUPHY_ML_CHEST_MODEL_CHAIN_COMMON_VARH_GEOM_H
#define CUPHY_ML_CHEST_MODEL_CHAIN_COMMON_VARH_GEOM_H

// Runtime geometry for variable frequency length H (CONTRACT_VARH.md section 2/4). Shared by every v6 kernel / test.
// H % 64 == 0, 64 <= H <= 1664 (k = H/64 in 1..26). One launch = one H for all B samples.
#include <cuda_runtime.h>

namespace mlchest {

constexpr int kVarHMaxK = 26;  // H = 1664: smem / register budgets are sized for this

struct VarHGeom {
    int H, k;
    int L0, L1, L2, Lb;        // 32k, 8k, 2k, k   (E/D/S0/PS2, S1/PS1, S2/PS0/U0, bn)
    int enc2_nw, enc2_pb;      // K3 enc2  win 16 shift 0 : ceil(k/8),        16*nw - 2k
    int dec0_nw, dec0_pb;      // K6 dec0  win 32 shift 16: ceil((k+8)/16),   32*nw - 2k - 16  (pad_top 16)
    int dec2_nw;               // K10 dec2 win 16 shift 8 : 2k + 1                             (pad 8 / 8)
};

__host__ __device__ inline bool varh_valid(int H) { return H >= 64 && H <= 64 * kVarHMaxK && (H % 64) == 0; }

__host__ __device__ inline VarHGeom varh_geom(int H) {
    VarHGeom g;
    g.H = H;
    g.k = H / 64;
    g.L0 = 32 * g.k;
    g.L1 = 8 * g.k;
    g.L2 = 2 * g.k;
    g.Lb = g.k;
    g.enc2_nw = (g.k + 7) / 8;
    g.enc2_pb = 16 * g.enc2_nw - 2 * g.k;
    g.dec0_nw = (g.k + 8 + 15) / 16;
    g.dec0_pb = 32 * g.dec0_nw - 2 * g.k - 16;
    g.dec2_nw = 2 * g.k + 1;
    return g;
}

}  // namespace mlchest

#endif // CUPHY_ML_CHEST_MODEL_CHAIN_COMMON_VARH_GEOM_H
