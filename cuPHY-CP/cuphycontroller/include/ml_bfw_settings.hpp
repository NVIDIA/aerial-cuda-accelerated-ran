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

#ifndef CUPHYCONTROLLER_ML_BFW_SETTINGS_HPP_INCLUDED_
#define CUPHYCONTROLLER_ML_BFW_SETTINGS_HPP_INCLUDED_

#include "yaml.hpp"
#include "bfw_config_modes.hpp"

#include <exception>
#include <string>
#include <tl/expected.hpp>

struct MlBfwSettings final
{
    bool enabled{false};
    std::string filename{};
};

using MlBfwSettingsResult = tl::expected<MlBfwSettings, std::string>;

/** Read the controller's ML-BFW switch; disabled configurations ignore the filename.
 * @param[in] root cuphydriver_config mapping.
 * @param[in] mmimoMode Dynamic mMIMO selection.
 * @return Settings to pass to the driver, or an error diagnostic that the caller must report.
 */
[[nodiscard]] inline MlBfwSettingsResult parse_ml_bfw_settings(yaml::node root, const nv::MmimoMode mmimoMode)
{
    try
    {
        MlBfwSettings settings{};
        if(!root.has_key("ml_bfw_enable"))
        {
            return settings;
        }
        const auto enabled{static_cast<std::string>(root["ml_bfw_enable"])};
        if(enabled != "0" && enabled != "1")
        {
            return tl::unexpected(std::string{"ml_bfw_enable must be 0 or 1"});
        }
        settings.enabled = enabled == "1";
        if(!settings.enabled)
        {
            return settings;
        }
        if(mmimoMode != nv::MmimoMode::enabled)
        {
            return tl::unexpected(std::string{"ml_bfw_enable: 1 requires mMIMO_enable: 1"});
        }
        if(!root.has_key("ml_bfw_config_filename"))
        {
            return tl::unexpected(std::string{"ml_bfw_enable: 1 requires ml_bfw_config_filename"});
        }
        settings.filename = static_cast<std::string>(root["ml_bfw_config_filename"]);
        if(settings.filename.empty())
        {
            return tl::unexpected(std::string{"ml_bfw_enable: 1 requires a non-empty ml_bfw_config_filename"});
        }
        return settings;
    }
    catch(const std::exception& error)
    {
        // Convert third-party YAML conversion failures at the parsing boundary.
        return tl::unexpected(std::string{error.what()});
    }
}

#endif // CUPHYCONTROLLER_ML_BFW_SETTINGS_HPP_INCLUDED_
