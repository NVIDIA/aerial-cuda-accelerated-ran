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

#ifndef BFW_MODULE_HPP_INCLUDED_
#define BFW_MODULE_HPP_INCLUDED_

#include "cuphy_api.h"
#include "bfw_fallback_policy.h"

#include <cuda.h>

#include <cstdint>
#include <memory>

class cuphyMemoryFootprint;

/** Per-slot inputs shared by all DL beamforming-weight modules. */
struct BfwModuleSetup final
{
    uint16_t group_count{}; //!< Number of UE groups in this invocation.
    const cuphyBfwUeGrpPrm_t* groups{}; //!< UE-group descriptors.
    cuphySrsChEstBuffInfo_t* channel_estimates{}; //!< SRS-derived channel estimates.
    uint32_t channel_estimate_count{}; //!< Number of entries in channel_estimates.
    // Keep the legacy BFC API type. cuphySetupBfwCoefComp() accepts uint8_t**
    // even though it does not replace entries in the pointer array.
    uint8_t** output_buffers{}; //!< Legacy BFC output-buffer pointer array.
    uint64_t proc_mode_bmsk{}; //!< Per-invocation processing-mode mask.
    CUstream stream{}; //!< Caller-owned explicit CUDA stream.
};

/** Shared descriptor bounds fixed at BFW creation, independent of model capacity. */
struct BfwInputLimits final
{
    uint16_t max_groups{}; //!< Maximum number of group descriptors in one invocation.
    uint16_t max_total_layers{}; //!< Maximum aggregate number of layer descriptors.
};

/** Creation-selected DL beamforming-weight module. */
class IBfwModule
{
public:
    virtual ~IBfwModule() = default;
    IBfwModule(const IBfwModule&) = delete;
    IBfwModule& operator=(const IBfwModule&) = delete;
    IBfwModule(IBfwModule&&) = delete;
    IBfwModule& operator=(IBfwModule&&) = delete;

    /**
     * Prepare one slot for execution.
     *
     * @param[in] parameters Per-slot groups, channel estimates, outputs, and stream.
     * @return CUPHY_STATUS_SUCCESS on success, CUPHY_STATUS_INVALID_ARGUMENT for
     * invalid inputs, or CUPHY_STATUS_INTERNAL_ERROR for a backend failure.
     */
    [[nodiscard]] virtual cuphyStatus_t setup(const BfwModuleSetup& parameters) noexcept = 0;

    /**
     * Enqueue the prepared slot.
     *
     * @param[in] stream Caller-owned CUDA stream.
     * @return CUPHY_STATUS_SUCCESS on success, CUPHY_STATUS_INVALID_ARGUMENT when
     * setup has not produced runnable work, or CUPHY_STATUS_INTERNAL_ERROR when
     * execution fails.
     */
    [[nodiscard]] virtual cuphyStatus_t enqueue(CUstream stream) noexcept = 0;

    /**
     * Return the number of model entries selected by the latest setup.
     *
     * @return Active entry count; zero when no ML work is selected.
     */
    [[nodiscard]] virtual uint32_t activeEntries() const noexcept = 0;

    /**
     * Return the stable module name used in diagnostics.
     *
     * @return Null-terminated module name with module-lifetime storage.
     */
    [[nodiscard]] virtual const char* name() const noexcept = 0;

    /**
     * Return the latest module-specific error description.
     *
     * @return Null-terminated error text with module-lifetime storage.
     */
    [[nodiscard]] virtual const char* lastError() const noexcept = 0;

protected:
    IBfwModule() = default;
};

/** ML-specific qualification checked on the selected MU subset. */
class IMlBfwModule : public IBfwModule
{
public:
    /**
     * Check the complete invocation without binding, copying, or launching work.
     *
     * @param[in] parameters Per-slot input descriptors.
     * @return none when supported, an ML qualification reason when rZF may be
     * used instead, or invalidInput for malformed shared descriptors. Missing
     * ML-only UE metadata and model batch/topology limits must return a fallback
     * reason; shared static descriptor limits remain invalidInput.
     */
    [[nodiscard]] virtual cuphy::bfw::RzfFallbackReason
    canServe(const BfwModuleSetup& parameters) const noexcept = 0;

protected:
    IMlBfwModule() = default;
};

/**
 * Route the sole qualified MU group to ML-based BFW and SU groups to rZF.
 * Zero or multiple MU groups, or an unqualified MU group, select rZF for all.
 *
 * This seam keeps the selection and no-retry contract directly testable without
 * loading a model library or constructing CUDA resources.
 *
 * @param[in] mlBased Pre-created ML-based module implementation.
 * @param[in] rzf Pre-created rZF module implementation.
 * @param[in] limits Shared static bounds checked before indexing per-slot descriptors.
 * @return Combined module owning persistent partition storage and both backends.
 * @throws std::invalid_argument If either child module is missing.
 */
[[nodiscard]] std::unique_ptr<IBfwModule>
createMlBasedBfwWithRzfFallback(std::unique_ptr<IMlBfwModule> mlBased,
                                std::unique_ptr<IBfwModule> rzf,
                                BfwInputLimits limits);

/**
 * Create the configured DL beamforming-weight module and persistent resources.
 *
 * @param[in] parameters Static BFW creation parameters and module selector.
 * @param[in] memoryFootprint Optional GPU-memory accounting object.
 * @param[in] creationStream Stream used for startup initialization and capture.
 * @param[in] enableLegacyBatchedMemcpy Whether legacy rZF batched copies are enabled.
 * @return Owning pointer to the selected module.
 * @throws std::exception If the selected module cannot be created.
 */
[[nodiscard]] std::unique_ptr<IBfwModule>
createBfwModule(const cuphyBfwStatPrms_t& parameters,
                cuphyMemoryFootprint* memoryFootprint,
                CUstream creationStream,
                bool enableLegacyBatchedMemcpy);

#endif
