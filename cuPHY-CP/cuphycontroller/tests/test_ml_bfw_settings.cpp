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

#include "ml_bfw_settings.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <string>
#include <string_view>

namespace {

class StringParser final : public yaml::parser
{
public:
    explicit StringParser(const std::string_view text)
    {
        yaml_parser_set_input_string(parser_addr(),
            reinterpret_cast<const unsigned char*>(text.data()), text.size());
    }
};

/**
 * Parse ML-BFW controller settings from an in-memory YAML document.
 * @param[in] text YAML text containing the cuphydriver_config settings mapping.
 * @param[in] mmimoMode Dynamic mMIMO selection.
 * @return Parsed settings on success, or a validation diagnostic on failure.
 */
MlBfwSettingsResult parseSettings(const std::string_view text,
                                  const nv::MmimoMode mmimoMode = nv::MmimoMode::enabled)
{
    StringParser parser{text};
    auto document{parser.next_document()};
    return parse_ml_bfw_settings(document.root(), mmimoMode);
}

TEST(MlBfwSettings, MissingOrDisabledSwitchIgnoresFilename)
{
    for(const auto* const text : {"{}", "ml_bfw_config_filename: [invalid]",
                                 "ml_bfw_config_filename: missing.yaml",
                                 "ml_bfw_enable: 0",
                                 "ml_bfw_enable: 0\nml_bfw_config_filename: [invalid]",
                                 "ml_bfw_enable: 0\nml_bfw_config_filename: missing.yaml"})
    {
        SCOPED_TRACE(text);
        const auto settings{parseSettings(text, nv::MmimoMode::disabled)};
        ASSERT_TRUE(settings) << settings.error();
        EXPECT_FALSE(settings->enabled);
        EXPECT_TRUE(settings->filename.empty());
    }
}

TEST(MlBfwSettings, EnabledSwitchAcceptsAbsoluteAndSdkRelativeFilename)
{
    const auto absolute{std::filesystem::path{ML_BFW_TEST_SDK_ROOT} / "cuPHY/config/ml_bfw_config.yaml"};
    ASSERT_TRUE(std::filesystem::is_regular_file(absolute));
    for(const auto& filename : {absolute.string(), std::string{"cuPHY/config/ml_bfw_config.yaml"}})
    {
        SCOPED_TRACE(filename);
        const auto settings{parseSettings(
            std::string{"ml_bfw_enable: 1\nml_bfw_config_filename: "} + filename)};
        ASSERT_TRUE(settings) << settings.error();
        EXPECT_TRUE(settings->enabled);
        EXPECT_EQ(settings->filename, filename);
    }
}

TEST(MlBfwSettings, RejectsInvalidSwitch)
{
    for(const auto* const value : {"2", "-1", "256", "65536", "true", "false", "1.0", "01", "[]", "{}", "null", "''"})
    {
        SCOPED_TRACE(value);
        const auto settings{parseSettings(std::string{"ml_bfw_enable: "} + value)};
        ASSERT_FALSE(settings);
        EXPECT_FALSE(settings.error().empty());
    }
}

TEST(MlBfwSettings, EnabledSwitchRequiresFilename)
{
    for(const auto* const text : {"ml_bfw_enable: 1",
                                 "ml_bfw_enable: 1\nml_bfw_config_filename: ''",
                                 "ml_bfw_enable: 1\nml_bfw_config_filename: []",
                                 "ml_bfw_enable: 1\nml_bfw_config_filename: {}"})
    {
        SCOPED_TRACE(text);
        const auto settings{parseSettings(text)};
        ASSERT_FALSE(settings);
        EXPECT_FALSE(settings.error().empty());
    }
}

TEST(MlBfwSettings, EnabledSwitchRequiresMmimo)
{
    const auto settings{parseSettings("ml_bfw_enable: 1\nml_bfw_config_filename: config.yaml",
                                      nv::MmimoMode::disabled)};
    ASSERT_FALSE(settings);
    EXPECT_NE(settings.error().find("mMIMO_enable: 1"), std::string::npos);
}

TEST(MlBfwSettings, AllControllersHaveMlDefaults)
{
    const auto directory{std::filesystem::path{ML_BFW_TEST_SDK_ROOT} / "cuPHY-CP/cuphycontroller/config"};
    unsigned count{};
    for(const auto& entry : std::filesystem::directory_iterator(directory))
    {
        const auto filename{entry.path().filename().string()};
        if(!filename.starts_with("cuphycontroller_") || entry.path().extension() != ".yaml")
        {
            continue;
        }
        SCOPED_TRACE(entry.path().string());
        yaml::file_parser parser(entry.path().c_str());
        auto document{parser.next_document()};
        auto config{document.root()["cuphydriver_config"]};
        ASSERT_TRUE(config.has_key("ml_bfw_enable"));
        ASSERT_TRUE(config.has_key("ml_bfw_config_filename"));
        EXPECT_EQ(static_cast<std::string>(config["ml_bfw_enable"]), "0");
        EXPECT_EQ(static_cast<std::string>(config["ml_bfw_config_filename"]), "cuPHY/config/ml_bfw_config.yaml");
        const auto mmimoMode{config.has_key("mMIMO_enable")
                            && static_cast<std::string>(config["mMIMO_enable"]) == "1"
            ? nv::MmimoMode::enabled : nv::MmimoMode::disabled};
        const auto settings{parse_ml_bfw_settings(config, mmimoMode)};
        ASSERT_TRUE(settings) << settings.error();
        EXPECT_FALSE(settings->enabled);
        EXPECT_TRUE(settings->filename.empty());
        ++count;
    }
    EXPECT_GT(count, 0U);
}

} // namespace
