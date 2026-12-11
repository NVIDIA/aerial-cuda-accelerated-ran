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

// Build-time embedding of the chain weight pack via .incbin: no weight file is needed at runtime.
// Build with -DML_CHEST_WEIGHTS_DIR=\"<dir holding params.bin, params.idx, hc_numerics.json>\"
// (weights/qat_bucket by default).

#include "ml_chest_embedded_weights.h"

#ifndef ML_CHEST_WEIGHTS_DIR
#error "define ML_CHEST_WEIGHTS_DIR to the directory with params.bin, params.idx and hc_numerics.json"
#endif

#define MLBASED_INCBIN(sym, file)                                                              \
    __asm__(".section .rodata\n"                                                                    \
            ".balign 64\n"                                                                          \
            ".global mlbased_" #sym "_start\n"                                                  \
            "mlbased_" #sym "_start:\n"                                                         \
            ".incbin \"" ML_CHEST_WEIGHTS_DIR "/" file "\"\n"                                  \
            ".global mlbased_" #sym "_end\n"                                                    \
            "mlbased_" #sym "_end:\n"                                                           \
            ".byte 0\n"                                                                             \
            ".previous\n")

MLBASED_INCBIN(params_bin, "params.bin");
MLBASED_INCBIN(params_idx, "params.idx");
MLBASED_INCBIN(hc_numerics, "hc_numerics.json");

extern "C" {
extern const unsigned char mlbased_params_bin_start[], mlbased_params_bin_end[];
extern const unsigned char mlbased_params_idx_start[], mlbased_params_idx_end[];
extern const unsigned char mlbased_hc_numerics_start[], mlbased_hc_numerics_end[];
}

namespace mlbased {

EmbeddedBlob embeddedParamsBin()
{
    return {mlbased_params_bin_start, static_cast<size_t>(mlbased_params_bin_end - mlbased_params_bin_start)};
}
EmbeddedBlob embeddedParamsIdx()
{
    return {mlbased_params_idx_start, static_cast<size_t>(mlbased_params_idx_end - mlbased_params_idx_start)};
}
EmbeddedBlob embeddedHcNumerics()
{
    return {mlbased_hc_numerics_start, static_cast<size_t>(mlbased_hc_numerics_end - mlbased_hc_numerics_start)};
}

} // namespace mlbased
