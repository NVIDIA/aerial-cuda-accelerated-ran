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

#include "ml_chest_settings.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unistd.h>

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
 * Parse ML ChEst controller settings from an in-memory YAML document.
 * @param[in] text YAML text containing the cuphydriver_config settings mapping.
 * @return Parsed settings on success, or a validation diagnostic on failure.
 */
MlChestSettingsResult parseSettings(const std::string_view text)
{
    StringParser parser{text};
    auto document{parser.next_document()};
    return parse_ml_chest_settings(document.root());
}

class FactoryFile final
{
public:
    explicit FactoryFile(const std::string_view text)
    {
        filename = (std::filesystem::temp_directory_path() / "ml-chest-settings-XXXXXX").string();
        const auto fd{mkstemp(filename.data())};
        if(fd < 0)
        {
            throw std::runtime_error("Cannot create ML ChEst test fixture");
        }
        close(fd);
        std::ofstream output{filename};
        output << text;
    }

    ~FactoryFile()
    {
        std::error_code error;
        std::filesystem::remove(filename, error);
    }

    FactoryFile(const FactoryFile&) = delete;
    FactoryFile& operator=(const FactoryFile&) = delete;

    std::string filename;
};

/**
 * Build controller YAML that enables ML ChEst with the given factory file.
 * @param[in] filename Factory YAML filename to include in the configuration.
 * @return YAML text with ml_chest_enabled set to 1 and the supplied factory filename.
 */
std::string enabledConfig(const std::string& filename)
{
    return "ml_chest_enabled: 1\npuschrx_chest_factory_settings_filename: '" + filename + "'\n";
}

TEST(MlChestSettings, MissingOrDisabledSwitchIgnoresInvalidFilename)
{
    for(const auto* const text : {"{}", "puschrx_chest_factory_settings_filename: [invalid]",
            "puschrx_chest_factory_settings_filename: missing.yaml",
            "ml_chest_enabled: 0",
            "ml_chest_enabled: 0\npuschrx_chest_factory_settings_filename: [invalid]",
            "ml_chest_enabled: 0\npuschrx_chest_factory_settings_filename: missing.yaml"})
    {
        SCOPED_TRACE(text);
        const auto settings{parseSettings(text)};
        ASSERT_TRUE(settings) << settings.error();
        EXPECT_FALSE(settings->enabled);
        EXPECT_TRUE(settings->filename.empty());
    }
}

TEST(MlChestSettings, EnabledSwitchAcceptsAbsoluteAndRelativeFilename)
{
    const auto absolute{std::filesystem::path{ML_CHEST_TEST_SDK_ROOT} / "cuPHY/config/ml_chest_config.yaml"};
    for(const auto& filename : {absolute.string(), std::filesystem::relative(absolute).string()})
    {
        SCOPED_TRACE(filename);
        const auto settings{parseSettings(enabledConfig(filename))};
        ASSERT_TRUE(settings) << settings.error();
        EXPECT_TRUE(settings->enabled);
        EXPECT_EQ(settings->filename, filename);
    }
}

TEST(MlChestSettings, RejectsInvalidSwitch)
{
    for(const auto* const value : {"2", "-1", "256", "65536", "true", "false", "1.0", "01", "[]", "{}", "null", "''"})
    {
        SCOPED_TRACE(value);
        const auto settings{parseSettings(std::string{"ml_chest_enabled: "} + value)};
        ASSERT_FALSE(settings);
        EXPECT_FALSE(settings.error().empty());
    }
}

TEST(MlChestSettings, EnabledSwitchRequiresFilename)
{
    for(const auto* const text : {"ml_chest_enabled: 1",
            "ml_chest_enabled: 1\npuschrx_chest_factory_settings_filename: ''",
            "ml_chest_enabled: 1\npuschrx_chest_factory_settings_filename: '   '",
            "ml_chest_enabled: 1\npuschrx_chest_factory_settings_filename: []",
            "ml_chest_enabled: 1\npuschrx_chest_factory_settings_filename: {}"})
    {
        SCOPED_TRACE(text);
        const auto settings{parseSettings(text)};
        ASSERT_FALSE(settings);
        EXPECT_NE(settings.error().find("puschrx_chest_factory_settings_filename"), std::string::npos);
    }
}

TEST(MlChestSettings, EnabledSwitchRejectsMissingFile)
{
    FactoryFile factory{"chest_factory: ml_chest\n"};
    ASSERT_TRUE(std::filesystem::remove(factory.filename));
    const auto settings{parseSettings(enabledConfig(factory.filename))};
    ASSERT_FALSE(settings);
    EXPECT_NE(settings.error().find(factory.filename), std::string::npos);
}

TEST(MlChestSettings, EnabledSwitchRejectsEmptyMalformedOrWrongFactory)
{
    for(const auto* const text : {"", "---\n", "{}", "[]", "null", "chest_factory: [",
            "chest_factory: trtengine", "chest_factory: unknown", "chest_factory: ''",
            "chest_factory: []", "chest_factory: {}"})
    {
        SCOPED_TRACE(text);
        const FactoryFile factory{text};
        const auto settings{parseSettings(enabledConfig(factory.filename))};
        ASSERT_FALSE(settings);
        EXPECT_FALSE(settings.error().empty());
    }
}

TEST(MlChestSettings, MissingOrDisabledSwitchSelectsTensorRtFactory)
{
    for(const auto* const text : {"chest_factory: trtengine\n", "model_path: model.engine\n"})
    {
        SCOPED_TRACE(text);
        const FactoryFile factory{text};
        for(const auto* const flag : {"", "ml_chest_enabled: 0\n"})
        {
            SCOPED_TRACE(flag);
            for(const auto& filename : {factory.filename, std::filesystem::relative(factory.filename).string()})
            {
                SCOPED_TRACE(filename);
                const auto settings{parseSettings(std::string{flag} +
                    "puschrx_chest_factory_settings_filename: '" + filename + "'\n")};
                ASSERT_TRUE(settings) << settings.error();
                EXPECT_FALSE(settings->enabled);
                EXPECT_EQ(settings->filename, filename);
            }
        }
    }
}

TEST(MlChestSettings, MissingOrDisabledSwitchDoesNotSelectMlOrInvalidFactory)
{
    for(const auto* const text : {"chest_factory: ml_chest\n", "chest_factory: unknown\n",
            "chest_factory: [", "chest_factory: []", "chest_factory: {}",
            "", "---\n", "[]", "null"})
    {
        SCOPED_TRACE(text);
        const FactoryFile factory{text};
        for(const auto* const flag : {"", "ml_chest_enabled: 0\n"})
        {
            SCOPED_TRACE(flag);
            const auto settings{parseSettings(std::string{flag} +
                "puschrx_chest_factory_settings_filename: '" + factory.filename + "'\n")};
            ASSERT_TRUE(settings) << settings.error();
            EXPECT_FALSE(settings->enabled);
            EXPECT_TRUE(settings->filename.empty());
        }
    }
}

TEST(MlChestSettings, OnlySupportedControllersHaveMlDefaults)
{
    const auto directory{std::filesystem::path{ML_CHEST_TEST_SDK_ROOT} / "cuPHY-CP/cuphycontroller/config"};
    unsigned count{};
    unsigned supportedCount{};
    for(const auto& entry : std::filesystem::directory_iterator(directory))
    {
        if(!entry.path().filename().string().starts_with("cuphycontroller_") || entry.path().extension() != ".yaml")
        {
            continue;
        }
        SCOPED_TRACE(entry.path().string());
        yaml::file_parser parser(entry.path().c_str());
        auto document{parser.next_document()};
        auto config{document.root()["cuphydriver_config"]};
        const auto filename{entry.path().filename().string()};
        const bool supported{filename == "cuphycontroller_F08_MGX1.yaml" ||
                             filename == "cuphycontroller_F08_SPRK.yaml" ||
                             filename == "cuphycontroller_P5G_MGX.yaml" ||
                             filename == "cuphycontroller_P5G_FXN_MGX.yaml" ||
                             filename == "cuphycontroller_nrSim_SCF_MGX1.yaml" ||
                             filename == "cuphycontroller_nrSim_SCF_SPRK.yaml"};
        if(supported)
        {
            ASSERT_TRUE(config.has_key("ml_chest_enabled"));
            ASSERT_TRUE(config.has_key("puschrx_chest_factory_settings_filename"));
            EXPECT_EQ(static_cast<std::string>(config["ml_chest_enabled"]), "0");
            EXPECT_EQ(static_cast<std::string>(config["puschrx_chest_factory_settings_filename"]), "cuPHY/config/ml_chest_config.yaml");
            ++supportedCount;
        }
        else
        {
            EXPECT_FALSE(config.has_key("ml_chest_enabled"));
            EXPECT_FALSE(config.has_key("puschrx_chest_factory_settings_filename"));
        }
        const auto settings{parse_ml_chest_settings(config)};
        ASSERT_TRUE(settings) << settings.error();
        EXPECT_FALSE(settings->enabled);
        EXPECT_TRUE(settings->filename.empty());
        ++count;
    }
    EXPECT_GT(count, 0U);
    EXPECT_EQ(supportedCount, 6U);
}

} // namespace
