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

#ifndef ML_BFW_EMBEDDED_WEIGHTS_H
#define ML_BFW_EMBEDDED_WEIGHTS_H

#include <stddef.h>
#include <stdint.h>

/*
 * Build-time weight embedding for lib_ml_bfw_runtime.so: checked-in weight blobs
 * (ml_bfw/weights/) are linked into the shared library, and model
 * implementations retrieve them here instead of performing runtime file I/O.
 * This is model plumbing, deliberately separate from the model contract
 * (ml_bfw_model.h).
 */

#ifdef __cplusplus

namespace ml_bfw {

/** Immutable view of one weight file embedded in lib_ml_bfw_runtime.so. */
struct EmbeddedWeight {
    const uint8_t* data{}; //!< First byte of the embedded weight.
    size_t size{};         //!< Weight size in bytes.

    /**
     * @return true when the requested weight was found.
     * @return false when the requested weight was not found.
     */
    [[nodiscard]] explicit operator bool() const noexcept { return data != nullptr; }
};

/**
 * Find a build-time weight embedded in lib_ml_bfw_runtime.so.
 * @param[in] relativePath path relative to the ml_bfw/weights directory
 * @return Immutable byte view, or an empty view when the path is unknown
 */
[[nodiscard]] EmbeddedWeight findEmbeddedWeight(const char* relativePath) noexcept;

} // namespace ml_bfw

#endif

#endif // ML_BFW_EMBEDDED_WEIGHTS_H
