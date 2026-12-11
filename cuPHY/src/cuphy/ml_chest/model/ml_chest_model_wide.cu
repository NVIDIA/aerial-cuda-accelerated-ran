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

// The G4 launch of batches above g4::short_max_b(k) entries (g4::launch_wide: the wide multi-item G4 kernel over the wide-encoded
// work list of G2's planner warp, see kernels/g4.cuh), compiled in its own translation unit so these kernels form a separate CUDA
// module: the module of the other chain kernels (ml_chest_model.cu, G4_WIDE_EXTERN) keeps its code and layout.  G4_WIDE_IMPL also
// skips the other host launchers of the included headers, so this module holds the wide kernels only.
// Built by the ml_chest_runtime target.

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cooperative_groups.h>
#include <cuda.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_pipeline.h>
#include <cuda_runtime.h>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>
// system headers of the vendored core views (native_view.hpp): included at global scope so that their include guards keep them out
// of the anonymous namespace below
#include <cassert>
#include <cooperative_groups.h>
#include <cuda/barrier>
#include <cuda/pipeline>

// The vendored headers may define non-template kernels or functions that ml_chest_model.cu defines
// too: in this translation unit everything vendored has internal linkage (anonymous namespace); the only external symbol is the
// type-erased entry point below, whose argument layouts are those of ml_chest_model.cu (same headers).
namespace {
#define G4_WIDE_IMPL 1
#include "harness.h"
#include "varh_geom.h"
#include "chain_common.cuh"
#include "kernels/g4.cuh"
}  // namespace

cudaError_t mlc_g4_launch_wide(int k, const void* dev, const void* bf, int B, int grid, cudaStream_t stream, bool pdl)
{
    return mlchest::g4::launch_wide(k, static_cast<const mlchest::g4::Params*>(dev), *static_cast<const mlchest::G4Bufs*>(bf), B,
                                     grid, stream, pdl);
}
