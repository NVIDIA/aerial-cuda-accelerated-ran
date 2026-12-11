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

#ifndef CUPHY_ML_BFW_BODY_ARITHMETIC_POLICY_H_INCLUDED_
#define CUPHY_ML_BFW_BODY_ARITHMETIC_POLICY_H_INCLUDED_

namespace ml_bfw::body
{

struct ArithmeticPolicyRequest final
{
    int referenceBatch{};        //!< Zero resets; otherwise the whole-window reference extent.
    int modelCapacity{};         //!< Declared immutable owner capacity.
    int allocated{};             //!< Allocated subset extent.
    int canvasUes{};             //!< Compiled UE extent.
    int featurePacking{};        //!< Compiled per-UE packing width.
    bool masked{};               //!< Whether the Body uses the masked canvas.
    bool referenceExposed{true}; //!< Reference tail exposure; ignored on reset.
};

/// Own the numerical reference policy; rejected requests never change its state.
/// The caller must keep the owning Body inactive while applying a policy.
class ArithmeticPolicy final
{
  public:
    /**
     * Apply a reset or a qualified masked-canvas reference.
     * @param[in] request Reference extent and the Body's immutable allocation facts.
     * @return True on success; false preserves both policy values.
     */
    [[nodiscard]] bool set(const ArithmeticPolicyRequest& request) noexcept
    {
        if (request.referenceBatch == 0)
        {
            referenceBatch_ = 0;
            exposedTail_ = true;
            return true;
        }
        const bool supported{(request.canvasUes == 16 && request.featurePacking == 2) ||
                             ((request.canvasUes == 4 || request.canvasUes == 8) && request.featurePacking == 4)};
        if (!supported || !request.masked || request.referenceBatch != request.modelCapacity ||
            (request.referenceBatch != 137 && request.referenceBatch != 411 && request.referenceBatch != 822) ||
            request.allocated > request.referenceBatch)
        {
            return false;
        }
        referenceBatch_ = request.referenceBatch;
        exposedTail_ = request.referenceExposed;
        return true;
    }

    /// @return Zero for execution-B arithmetic, otherwise the pinned reference extent.
    [[nodiscard]] int referenceBatch() const noexcept { return referenceBatch_; }
    /// @return Tail exposure used when the reference extent is pinned.
    [[nodiscard]] bool exposedTail() const noexcept { return exposedTail_; }

  private:
    int referenceBatch_{};
    bool exposedTail_{true};
};

} // namespace ml_bfw::body
#endif // CUPHY_ML_BFW_BODY_ARITHMETIC_POLICY_H_INCLUDED_
