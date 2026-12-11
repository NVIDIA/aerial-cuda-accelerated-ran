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

#include "ml_bfw_config_loader.hpp"

#include <exception>
#include <filesystem>
#include <utility>
#include <yaml-cpp/yaml.h>

namespace nv {

MlBfwConfigResult loadMlBfwConfig(const std::string_view filename)
{
    MlBfwConfig config{};
    if(filename.empty())
    {
        return config;
    }

    try
    {
        const auto failure = [](const MlBfwConfigErrorCode code,
                                std::string detail) -> MlBfwConfigResult {
            return tl::unexpected(MlBfwConfigError{code, std::move(detail)});
        };
        const YAML::Node root = YAML::LoadFile(std::string{filename});
        if(!root.IsMap())
        {
            return failure(MlBfwConfigErrorCode::schemaViolation,
                           "ML-BFW configuration must be a YAML map");
        }

        const YAML::Node moduleNode = root["bfw_module"];
        if(!moduleNode || !moduleNode.IsScalar())
        {
            return failure(MlBfwConfigErrorCode::schemaViolation,
                           "bfw_module must be 'rzf' or 'mlbf'");
        }

        const auto module = moduleNode.as<std::string>();
        const YAML::Node modelLibraryNode = root["model_lib_path"];
        const YAML::Node batchCapacityNode = root["batch_capacity"];
        if(module == "rzf")
        {
            if(modelLibraryNode || batchCapacityNode)
            {
                return failure(MlBfwConfigErrorCode::schemaViolation,
                               "model_lib_path and batch_capacity are valid only for mlbf");
            }
            return config;
        }
        if(module != "mlbf")
        {
            return failure(MlBfwConfigErrorCode::schemaViolation,
                           "bfw_module must be 'rzf' or 'mlbf'");
        }

        if(!modelLibraryNode || !modelLibraryNode.IsScalar())
        {
            return failure(MlBfwConfigErrorCode::schemaViolation,
                           "model_lib_path must be one non-empty scalar path");
        }
        config.model_library = modelLibraryNode.as<std::string>();
        if(config.model_library.empty())
        {
            return failure(MlBfwConfigErrorCode::schemaViolation,
                           "model_lib_path must not be empty");
        }

        if(!batchCapacityNode || !batchCapacityNode.IsScalar())
        {
            return failure(MlBfwConfigErrorCode::schemaViolation,
                           "batch_capacity must be a positive integer");
        }
        config.batch_capacity = batchCapacityNode.as<uint32_t>();
        if(config.batch_capacity == 0)
        {
            return failure(MlBfwConfigErrorCode::schemaViolation,
                           "batch_capacity must be greater than zero");
        }

        const std::filesystem::path modelLibraryPath(config.model_library);
        // dlopen() treats names without a slash as lookup names and resolves them via
        // LD_LIBRARY_PATH and the system loader configuration. Only validate values
        // that explicitly name a filesystem location here; lookup names are validated
        // when the ML-BFW module loads the runtime.
        std::error_code filesystemError;
        if(modelLibraryPath.has_parent_path()
           && !std::filesystem::is_regular_file(modelLibraryPath, filesystemError))
        {
            return failure(
                MlBfwConfigErrorCode::runtimeUnavailable,
                "MLBF selected but model_lib_path '" + config.model_library
                + "' was not found; build the in-tree runtime with "
                  "build_aerial_sdk.sh --preset perf_mlbfw or correct the path");
        }

        config.module = CUPHY_DL_BFW_MODULE_MLBF;
        return config;
    }
    catch(const std::exception& e)
    {
        // filename is non-empty here (the empty case already returned above), so this is
        // always a "provided but failed" outcome, never the silent-default-rZF case - the
        // caller reports the configuration error and fails BFW creation.
        return tl::unexpected(MlBfwConfigError{
            MlBfwConfigErrorCode::parseFailure, std::string(e.what())});
    }
}

MlBfwConfigResult selectDlBfwConfig(const DlBfwSelectionOptions& options)
{
    if(options.mlbfwMode == MlBfwMode::disabled)
    {
        return loadMlBfwConfig("");
    }
    const auto failure = [](std::string detail) -> MlBfwConfigResult {
        return tl::unexpected(MlBfwConfigError{
            MlBfwConfigErrorCode::schemaViolation, std::move(detail)});
    };
    if(options.mmimoMode != MmimoMode::enabled)
    {
        return failure("ml_bfw_enable: 1 requires mMIMO_enable: 1");
    }
    if(options.filename.empty())
    {
        return failure("ml_bfw_enable: 1 requires a non-empty ml_bfw_config_filename");
    }
    std::filesystem::path path{options.filename};
    if(path.is_relative())
    {
        if(options.sdkRoot.empty() || !std::filesystem::path(options.sdkRoot).is_absolute())
        {
            return failure("Relative ml_bfw_config_filename requires cuBB_SDK to be set to an absolute SDK root");
        }
        path = std::filesystem::path(options.sdkRoot) / path;
    }
    auto result = loadMlBfwConfig(path.string());
    if(result && !result->usesMlbf())
    {
        return failure("ml_bfw_enable: 1 requires bfw_module: mlbf, not rzf");
    }
    return result;
}

BfwCreationPlan planBfwCreation(const MlBfwConfig& config,
                                const DlBfwGraphMode graphMode)
{
    BfwCreationPlan plan{};
    plan.module = config.module;
    if(config.usesMlbf())
    {
        plan.execution_mode = graphMode == DlBfwGraphMode::graph
            ? CUPHY_ML_BFW_EXECUTION_GRAPH : CUPHY_ML_BFW_EXECUTION_STREAM;
        plan.model_library = config.model_library;
        plan.batch_capacity = config.batch_capacity;
    }
    return plan;
}

} // namespace nv
