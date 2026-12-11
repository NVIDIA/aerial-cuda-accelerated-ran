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

#ifndef CUPHYDRIVER_DOWNLINK_ML_BFW_CONFIG_LOADER_HPP_
#define CUPHYDRIVER_DOWNLINK_ML_BFW_CONFIG_LOADER_HPP_

#include "cuphy_api.h"
#include "bfw_config_modes.hpp"

#include <concepts>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <tl/expected.hpp>

namespace nv {

/**
 * Deployment settings for ML-based DL BFW (ML-BFW)
 *
 * Loaded from the YAML file referenced by the cuphycontroller_*.yaml
 * `ml_bfw_config_filename` key only when `ml_bfw_enable` is 1.
 * Disabled ML-BFW ignores that file and selects rZF.
 * Uses the same schema as cuPHY/config/ml_bfw_config.yaml
 * (bfw_module/model_lib_path/batch_capacity), but is parsed independently here
 * rather than by including that example header: cuPHY/examples/ is reference/test
 * code, not production runtime code (see cuPHY/AGENTS.md), so cuphydriver owns
 * its own copy of this parsing logic - the same relationship the ML-based ChEst adapter has
 * with ch_est_yaml_loader.cpp inside libcuphy.
 */
struct MlBfwConfig final
{
    cuphyDlBfwModule_t module{CUPHY_DL_BFW_MODULE_RZF};
    std::string        model_library{};
    uint32_t           batch_capacity{0};

    /**
     * Report whether this configuration selects ML-BFW.
     *
     * @return True when module is CUPHY_DL_BFW_MODULE_MLBF; false otherwise.
     */
    [[nodiscard]] bool usesMlbf() const noexcept
    {
        return module == CUPHY_DL_BFW_MODULE_MLBF;
    }
};

/** Stable classification for ML-BFW configuration failures. */
enum class MlBfwConfigErrorCode : uint8_t
{
    parseFailure,
    schemaViolation,
    runtimeUnavailable
};

/** Typed failure category plus the diagnostic detail emitted to the operator. */
struct MlBfwConfigError final
{
    MlBfwConfigErrorCode code{MlBfwConfigErrorCode::parseFailure};
    std::string detail{};
};

using MlBfwConfigResult = tl::expected<MlBfwConfig, MlBfwConfigError>;

/** Strongly typed replacement for a boolean graph-selection argument. */
enum class DlBfwGraphMode : uint8_t
{
    stream,
    graph
};

/**
 * Load and validate an ML-BFW settings file.
 *
 * An empty filename returns the default (rZF) configuration with no error,
 * matching the ChEst factory-file precedent ("Omit the factory filename for
 * classical cuPHY ChEst"). A non-empty filename that is missing, malformed,
 * names an unavailable ML-BFW runtime by an explicit filesystem path, or otherwise
 * fails validation returns `tl::unexpected`; the caller must fail creation rather
 * than silently selecting a different module. A bare library name is preserved for
 * `dlopen()` resolution through the configured dynamic-loader search paths.
 *
 * @param[in] filename Path to the ML-BFW settings YAML, or empty for rZF
 * @return Parsed configuration on success (including the empty-filename default);
 *         `tl::unexpected` with a typed category and human-readable detail on failure
 */
[[nodiscard]] MlBfwConfigResult loadMlBfwConfig(std::string_view filename);

/** Named, non-owning inputs for startup module selection.
 * @pre The filename and sdkRoot backing storage must remain valid until selectDlBfwConfig returns.
 */
struct DlBfwSelectionOptions final
{
    MlBfwMode mlbfwMode{MlBfwMode::disabled};
    MmimoMode mmimoMode{MmimoMode::disabled};
    std::string_view filename{};
    std::string_view sdkRoot{};
};

/** Select the driver's DL module using the master switch before opening any file.
 * Disabled ML-BFW ignores the filename and SDK root. Enabled ML-BFW requires
 * dynamic mMIMO and a settings file selecting mlbf, never rZF. Absolute filenames
 * are unchanged; relative filenames require an absolute cuBB_SDK root.
 * @param[in] options Master switch, mMIMO mode, deployment filename and cuBB_SDK root.
 * @return Effective configuration or a startup error; callers must check the result.
 */
[[nodiscard]] MlBfwConfigResult selectDlBfwConfig(const DlBfwSelectionOptions& options);

/**
 * Creation-time parameters cuPHY needs to instantiate the DL BFW pipeline
 *
 * Pure result of `planBfwCreation` - deliberately free of any CUDA/cuPHY handle,
 * stream, or context so the module-selection decision is unit-testable without
 * a GPU (Functional Core; `PhyDlBfwAggr::createPhyObj` is the Imperative Shell
 * that acts on this plan).
 */
struct BfwCreationPlan final
{
    cuphyDlBfwModule_t        module{CUPHY_DL_BFW_MODULE_RZF};
    cuphyMlBfwExecutionMode_t execution_mode{CUPHY_ML_BFW_EXECUTION_STREAM};
    std::string               model_library{};
    uint32_t                  batch_capacity{0};

    /**
     * Report whether this creation plan selects ML-BFW.
     *
     * @return True when module is CUPHY_DL_BFW_MODULE_MLBF; false otherwise.
     */
    [[nodiscard]] bool usesMlbf() const noexcept
    {
        return module == CUPHY_DL_BFW_MODULE_MLBF;
    }

    /**
     * Return a non-owning C-API view of this plan's model settings.
     *
     * @return Configuration value whose modelLibrary pointer is null for an empty
     *         library name, or points into this plan's string otherwise. The pointer
     *         remains valid while the plan is alive, unmoved, and its string is not
     *         modified. Topology and graph-point fields are zero or null.
     */
    [[nodiscard]] cuphyMlBfwConfig_t apiConfig() const noexcept
    {
        return cuphyMlBfwConfig_t{
            .executionMode = execution_mode,
            .modelLibrary = model_library.empty() ? nullptr : model_library.c_str(),
            .batchCapacity = batch_capacity,
            .nBfUes = 0,
            .rank = 0,
            .pGraphPoints = nullptr,
            .nGraphPoints = 0};
    }
};

/** Run cuPHY creation once and report ML-BFW recovery advice without hiding failures.
 * @param[in] plan Module and model library selected at startup.
 * @param[in] create Synchronous cuPHY creation operation returning cuphyStatus_t.
 * @param[in] reportFailure Synchronous diagnostic sink receiving library and advice views.
 *                         It must consume or copy the views before returning.
 * @return Original cuPHY status. The caller must fail startup on a non-success result.
 */
template<std::invocable Create, typename ReportFailure>
    requires std::same_as<std::invoke_result_t<Create>, cuphyStatus_t>
          && std::invocable<ReportFailure, std::string_view, std::string_view>
[[nodiscard]] cuphyStatus_t createDlBfwTx(const BfwCreationPlan& plan,
                                        Create&& create, ReportFailure&& reportFailure)
{
    const auto status{std::invoke(std::forward<Create>(create))};
    if(status != CUPHY_STATUS_SUCCESS && plan.usesMlbf())
    {
        static constexpr std::string_view REBUILD_ADVICE{
            "If the runtime cannot be loaded, rebuild with build_aerial_sdk.sh --preset perf_mlbfw "
            "and check LD_LIBRARY_PATH and runtime dependencies."};
        std::invoke(std::forward<ReportFailure>(reportFailure),
                    std::string_view{plan.model_library}, REBUILD_ADVICE);
    }
    return status;
}

/**
 * Turn a resolved ML-BFW config into BFW static creation parameters
 *
 * Pure function: no I/O, no CUDA, no driver-context lookups beyond the two inputs.
 *
 * @param[in] config           Successfully loaded ML-BFW settings; an omitted file is rZF
 * @param[in] graphMode        The driver's existing DL CUDA-graph setting; selects
 *                             CUPHY_ML_BFW_EXECUTION_GRAPH vs. _STREAM when MLBF is selected
 * @return Self-contained module selection and, when MLBF, its owned model settings
 */
[[nodiscard]] BfwCreationPlan planBfwCreation(const MlBfwConfig& config,
                                              DlBfwGraphMode graphMode);

} // namespace nv

#endif // CUPHYDRIVER_DOWNLINK_ML_BFW_CONFIG_LOADER_HPP_
