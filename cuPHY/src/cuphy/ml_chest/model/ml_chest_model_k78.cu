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

// The K78 kernel of the plan chain: the entry point mlc_fam_k78 the host chain (ml_chest_model.cu) calls. Included by ml_chest_model.cu
// (one CUDA module), or with ACAR_ML_CHEST_SPLIT_UNITS a translation unit and CUDA module of its own (MLC_FAMILY, chain_common.cuh). Built
// by the ml_chest_runtime target.

#if defined(MLC_SPLIT_UNITS)   // (else included by ml_chest_model.cu: one unit, one CUDA module)
#define MLC_FAMILY MLC_FAM_K78
#endif
#include "harness.h"
#include "varh_geom.h"
#include "chain_common.cuh"
#include "kernels/k78.cuh"

cudaError_t mlc_fam_k78(const mlchest::K78Dev& p, const mlchest::K78Bufs& b, int B, int H, cudaStream_t s, bool pdl, const mlchest::K78Opt* o)
{
    return mlchest::k78_launch(p, b, B, H, s, pdl, o);
}
