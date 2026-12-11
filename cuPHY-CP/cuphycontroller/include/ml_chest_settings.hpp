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

#ifndef CUPHYCONTROLLER_ML_CHEST_SETTINGS_HPP_INCLUDED_
#define CUPHYCONTROLLER_ML_CHEST_SETTINGS_HPP_INCLUDED_

#include "yaml.hpp"

#include <exception>
#include <string>
#include <tl/expected.hpp>

struct MlChestSettings final
{
    bool enabled{false};     //!< True enables ML ChEst; false permits TensorRT or conventional ChEst.
    std::string filename{};  //!< Selected ML ChEst or TensorRT factory YAML; empty for conventional ChEst.
};

using MlChestSettingsResult = tl::expected<MlChestSettings, std::string>;

/**
 * Read the controller's ML ChEst switch and validate the selected factory.
 *
 * @param[in] root cuphydriver_config mapping. A missing or zero ml_chest_enabled
 *                 permits a TensorRT factory but never enables ML ChEst.
 * @return Settings for the existing driver factory-file interface, or a startup
 *         diagnostic that the caller must report. Runtime/contract validation
 *         remains in cuPHY initialization.
 */
[[nodiscard]] inline MlChestSettingsResult parse_ml_chest_settings(yaml::node root)
{
    try
    {
        MlChestSettings settings{};
        if(root.has_key("ml_chest_enabled"))
        {
            const auto enabled{static_cast<std::string>(root["ml_chest_enabled"])};
            if(enabled != "0" && enabled != "1")
            {
                return tl::unexpected(std::string{"ml_chest_enabled must be 0 or 1"});
            }
            settings.enabled = enabled == "1";
        }
        if(!settings.enabled)
        {
            if(!root.has_key("puschrx_chest_factory_settings_filename"))
            {
                return settings;
            }
            try
            {
                auto filename{root["puschrx_chest_factory_settings_filename"]};
                if(filename.type() != YAML_SCALAR_NODE)
                {
                    return settings;
                }
                const auto path{static_cast<std::string>(filename)};
                if(path.find_first_not_of(" \t\r\n") == std::string::npos)
                {
                    return settings;
                }
                yaml::file_parser parser(path.c_str());
                auto document{parser.next_document()};
                if(document.is_valid() && document.root().type() == YAML_MAPPING_NODE &&
                   (!document.root().has_key("chest_factory") ||
                    static_cast<std::string>(document.root()["chest_factory"]) == "trtengine"))
                {
                    // Match cuPHY's legacy TensorRT default when the key is absent.
                    settings.filename = path;
                }
            }
            catch(const std::exception&)
            {
                // An unusable optional factory must not break conventional runs.
            }
            return settings;
        }
        if(!root.has_key("puschrx_chest_factory_settings_filename"))
        {
            return tl::unexpected(std::string{
                "ml_chest_enabled: 1 requires puschrx_chest_factory_settings_filename"});
        }
        auto filename{root["puschrx_chest_factory_settings_filename"]};
        if(filename.type() != YAML_SCALAR_NODE)
        {
            return tl::unexpected(std::string{
                "puschrx_chest_factory_settings_filename must be a scalar filename"});
        }
        settings.filename = static_cast<std::string>(filename);
        if(settings.filename.empty() || settings.filename.find_first_not_of(" \t\r\n") == std::string::npos)
        {
            return tl::unexpected(std::string{
                "ml_chest_enabled: 1 requires a non-empty puschrx_chest_factory_settings_filename"});
        }

        // Match cuPHY's working-directory-relative filename semantics. Do not
        // accept a TensorRT factory under an explicitly enabled ML ChEst switch.
        yaml::file_parser parser(settings.filename.c_str());
        auto document{parser.next_document()};
        if(!document.is_valid() || !document.root().has_key("chest_factory") ||
           static_cast<std::string>(document.root()["chest_factory"]) != "ml_chest")
        {
            return tl::unexpected(std::string{
                "ml_chest_enabled: 1 requires chest_factory: ml_chest in "} + settings.filename);
        }
        return settings;
    }
    catch(const std::exception& error)
    {
        return tl::unexpected(std::string{error.what()});
    }
}

#endif // CUPHYCONTROLLER_ML_CHEST_SETTINGS_HPP_INCLUDED_
