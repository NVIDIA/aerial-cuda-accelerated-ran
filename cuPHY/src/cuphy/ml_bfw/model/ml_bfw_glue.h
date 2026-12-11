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

#ifndef ML_BFW_GLUE_H
#define ML_BFW_GLUE_H

/*
 * Inactive-entry handling.
 *
 * The Aerial batch window is a fixed capacity that a slot only partly fills, so
 * the solve always runs over entries that carry no UE. The checkpoint's pipeline
 * has no notion of this -- every sample there is real -- which is why these two
 * kernels are cuPHY's rather than part of the imported model.
 */

#include <cuda.h>
#include <cuda_runtime.h>
#include <vector_types.h>

#include <cstdint>

namespace ml_bfw::glue {

/**
 * Give every entry flagged ML_BFW_ENTRY_INACTIVE a unit-diagonal channel and
 * a nominal SNR. Call before the solve.
 *
 * Zero-filling is not sufficient. k_frob's epsilon does survive an all-zero
 * channel, but the Woodbury solve then factors a singular Gram and divides by a
 * zero pivot, and a NaN there is not confined to its own entry once it reaches a
 * shared reduction. A unit-diagonal channel gives H^H H = I, which is well
 * conditioned at every step, for one write per element.
 *
 * @param[in,out] channel Model channel buffer to sanitize in place.
 * @param[in,out] snr Model SNR buffer to sanitize in place.
 * @param[in] flags Per-entry active/inactive flags.
 * @param[in] batch Number of entries in the fixed batch window.
 * @param[in] nAnt Antenna count.
 * @param[in] nStreams Stream-bucket width.
 * @param[in] nUe UE-slot count.
 * @param[in] nominalSnr SNR value assigned to inactive entries.
 * @param[in] stream Caller-owned CUDA stream.
 */
[[nodiscard]] CUresult sanitizeInactive(float2* channel,
                      float* snr,
                      const uint32_t* flags,
                      int batch,
                      int nAnt,
                      int nStreams,
                      int nUe,
                      float nominalSnr,
                      cudaStream_t stream);

/**
 * Zero the solved weights of every inactive entry, so the meaningless solve
 * those stand-in channels produce can never reach a coefficient bundle. Call
 * after the solve.
 *
 * @param[in,out] weights Model weight buffer to mask in place.
 * @param[in] flags Per-entry active/inactive flags.
 * @param[in] batch Number of entries in the fixed batch window.
 * @param[in] nAnt Antenna count.
 * @param[in] nStreams Stream-bucket width.
 * @param[in] stream Caller-owned CUDA stream.
 */
[[nodiscard]] CUresult maskInactiveWeights(float2* weights,
                         const uint32_t* flags,
                         int batch,
                         int nAnt,
                         int nStreams,
                         cudaStream_t stream);

} // namespace ml_bfw::glue

#endif // ML_BFW_GLUE_H
