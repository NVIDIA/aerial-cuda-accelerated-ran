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

#ifndef MLBASED_EMBEDDED_WEIGHTS_H
#define MLBASED_EMBEDDED_WEIGHTS_H

#include <stddef.h>

#ifdef __cplusplus
namespace mlbased {

/** A read-only blob linked into the runtime library (.incbin, see ml_chest_embedded_weights.cpp). */
struct EmbeddedBlob {
    const unsigned char* data;
    size_t size;
};

/** The three files of the parameter directory, embedded at build time. */
EmbeddedBlob embeddedParamsBin();    ///< params.bin  (flat tensor blob)
EmbeddedBlob embeddedParamsIdx();    ///< params.idx  (tensor index)
EmbeddedBlob embeddedHcNumerics();   ///< hc_numerics.json (clamp-site modes read by the G4 packer)

} // namespace mlbased
#endif

#endif // MLBASED_EMBEDDED_WEIGHTS_H
