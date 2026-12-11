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

// The G4 kernel (B <= short_max_b; the wide launch is in ml_chest_model_wide.cu) of the plan chain: the entry point mlc_fam_g4 the
// host chain (ml_chest_model.cu) calls. Included by ml_chest_model.cu (one CUDA module), or with ACAR_ML_CHEST_SPLIT_UNITS a translation
// unit and CUDA module of its own (MLC_FAMILY, chain_common.cuh). Built by the ml_chest_runtime target.

#if defined(MLC_SPLIT_UNITS)   // (else included by ml_chest_model.cu: one unit, one CUDA module)
#define MLC_FAMILY MLC_FAM_G4
#endif
#define G4_WIDE_EXTERN 1
#include "harness.h"
#include "varh_geom.h"
#include "chain_common.cuh"
#include "kernels/g4.cuh"

cudaError_t mlc_fam_g4(const mlchest::G4Host* p, const mlchest::G4Bufs& b, int B, int H, cudaStream_t s, bool pdl, unsigned modes)
{
    return mlchest::g4_launch(p, b, B, H, s, pdl, modes);
}
