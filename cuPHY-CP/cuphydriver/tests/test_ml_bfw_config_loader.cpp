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

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>

#include <gtest/gtest.h>
#include <unistd.h>

namespace {

class TemporaryYaml final
{
public:
    explicit TemporaryYaml(const std::string_view contents)
    {
        static std::atomic<std::uint32_t> sequence{0};
        const std::uint32_t fileSequence = sequence.fetch_add(1, std::memory_order_relaxed);
        path_ = std::filesystem::path(testing::TempDir())
              / ("ml_bfw_config_loader_" + std::to_string(::getpid()) + "_"
                 + std::to_string(fileSequence) + ".yaml");
        std::ofstream output(path_);
        output << contents;
        if(!output)
        {
            throw std::runtime_error("failed to create temporary ML-BFW configuration");
        }
    }

    ~TemporaryYaml() noexcept
    {
        std::error_code error;
        std::filesystem::remove(path_, error);
    }

    TemporaryYaml(const TemporaryYaml&) = delete;
    TemporaryYaml& operator=(const TemporaryYaml&) = delete;
    TemporaryYaml(TemporaryYaml&&) = delete;
    TemporaryYaml& operator=(TemporaryYaml&&) = delete;

    [[nodiscard]] std::string string() const { return path_.string(); }

private:
    std::filesystem::path path_{};
};

class TemporaryModelLibrary final
{
public:
    TemporaryModelLibrary()
    {
        static std::atomic<std::uint32_t> sequence{0};
        const std::uint32_t fileSequence = sequence.fetch_add(1, std::memory_order_relaxed);
        path_ = std::filesystem::path(testing::TempDir())
              / ("lib_ml_bfw_runtime_" + std::to_string(::getpid()) + "_"
                 + std::to_string(fileSequence) + ".so");
        std::ofstream output(path_, std::ios::binary);
        if(!output)
        {
            throw std::runtime_error("failed to create temporary ML-BFW runtime");
        }
    }

    ~TemporaryModelLibrary() noexcept
    {
        std::error_code error;
        std::filesystem::remove(path_, error);
    }

    TemporaryModelLibrary(const TemporaryModelLibrary&) = delete;
    TemporaryModelLibrary& operator=(const TemporaryModelLibrary&) = delete;
    TemporaryModelLibrary(TemporaryModelLibrary&&) = delete;
    TemporaryModelLibrary& operator=(TemporaryModelLibrary&&) = delete;

    [[nodiscard]] std::string string() const { return path_.string(); }

private:
    std::filesystem::path path_{};
};

TEST(MlBfwConfigLoader, EmptyFilenameSelectsRzf)
{
    const auto result = nv::loadMlBfwConfig("");
    ASSERT_TRUE(result);
    EXPECT_FALSE(result->usesMlbf());
    EXPECT_TRUE(result->model_library.empty());
    EXPECT_EQ(result->batch_capacity, 0U);
}

TEST(MlBfwConfigLoader, LoadsExplicitRzf)
{
    const TemporaryYaml file("bfw_module: rzf\n");
    const auto result = nv::loadMlBfwConfig(file.string());
    ASSERT_TRUE(result);
    EXPECT_FALSE(result->usesMlbf());
}

TEST(MlBfwConfigLoader, LoadsMlbf)
{
    const TemporaryModelLibrary modelLibrary;
    const TemporaryYaml file(
        "bfw_module: mlbf\nmodel_lib_path: '" + modelLibrary.string()
        + "'\nbatch_capacity: 816\n");
    const auto result = nv::loadMlBfwConfig(file.string());
    ASSERT_TRUE(result);
    EXPECT_TRUE(result->usesMlbf());
    EXPECT_EQ(result->model_library, modelLibrary.string());
    EXPECT_EQ(result->batch_capacity, 816U);
}

TEST(MlBfwConfigLoader, RejectsMissingMlbfRuntime)
{
    const std::filesystem::path missingLibrary =
        std::filesystem::path(testing::TempDir()) / "missing_ml_bfw_runtime.so";
    std::error_code error;
    std::filesystem::remove(missingLibrary, error);
    const TemporaryYaml file(
        "bfw_module: mlbf\nmodel_lib_path: '" + missingLibrary.string()
        + "'\nbatch_capacity: 137\n");

    const auto result = nv::loadMlBfwConfig(file.string());
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error().code, nv::MlBfwConfigErrorCode::runtimeUnavailable);
    EXPECT_NE(result.error().detail.find("MLBF selected but model_lib_path"), std::string::npos);
    EXPECT_EQ(result.error().detail.find("ACAR_ENABLE_ML_BFW"), std::string::npos);
    EXPECT_NE(result.error().detail.find("build_aerial_sdk.sh --preset perf_mlbfw"), std::string::npos);
}

TEST(MlBfwConfigLoader, AcceptsDynamicLoaderSearchName)
{
    const TemporaryYaml file(
        "bfw_module: mlbf\n"
        "model_lib_path: lib_ml_bfw_runtime.so\n"
        "batch_capacity: 137\n");

    const auto result = nv::loadMlBfwConfig(file.string());
    ASSERT_TRUE(result);
    EXPECT_TRUE(result->usesMlbf());
    EXPECT_EQ(result->model_library, "lib_ml_bfw_runtime.so");
    EXPECT_EQ(result->batch_capacity, 137U);
}

TEST(MlBfwConfigLoader, RejectsMissingOrMalformedFile)
{
    const auto missing = nv::loadMlBfwConfig(
        (std::filesystem::path(testing::TempDir()) / "missing_ml_bfw_config.yaml").string());
    ASSERT_FALSE(missing);
    EXPECT_EQ(missing.error().code, nv::MlBfwConfigErrorCode::parseFailure);

    const TemporaryYaml malformed("bfw_module: [\n");
    const auto malformedResult = nv::loadMlBfwConfig(malformed.string());
    ASSERT_FALSE(malformedResult);
    EXPECT_EQ(malformedResult.error().code, nv::MlBfwConfigErrorCode::parseFailure);
}

struct InvalidConfigCase final
{
    std::string_view name{};
    std::string_view yaml{};
    nv::MlBfwConfigErrorCode error{};
    std::string_view diagnostic{};
};

class InvalidMlBfwConfig : public testing::TestWithParam<InvalidConfigCase> {};

TEST_P(InvalidMlBfwConfig, ReportsActualErrorCategory)
{
    const auto& testCase{GetParam()};
    const TemporaryYaml file{testCase.yaml};
    const auto result{nv::loadMlBfwConfig(file.string())};
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error().code, testCase.error);
    EXPECT_NE(result.error().detail.find(testCase.diagnostic), std::string::npos);
}

INSTANTIATE_TEST_SUITE_P(MalformedSchema, InvalidMlBfwConfig, testing::Values(
    InvalidConfigCase{.name = "NonMapRoot", .yaml = "[rzf]\n", .error = nv::MlBfwConfigErrorCode::schemaViolation, .diagnostic = "must be a YAML map"},
    InvalidConfigCase{.name = "MissingModule", .yaml = "{}\n", .error = nv::MlBfwConfigErrorCode::schemaViolation, .diagnostic = "bfw_module"},
    InvalidConfigCase{.name = "NonScalarModule", .yaml = "bfw_module: [mlbf]\n", .error = nv::MlBfwConfigErrorCode::schemaViolation, .diagnostic = "bfw_module"},
    InvalidConfigCase{.name = "UnknownModule", .yaml = "bfw_module: unsupported\n", .error = nv::MlBfwConfigErrorCode::schemaViolation, .diagnostic = "bfw_module"},
    InvalidConfigCase{.name = "RzfWithLibrary", .yaml = "bfw_module: rzf\nmodel_lib_path: lib_ml_bfw_runtime.so\n", .error = nv::MlBfwConfigErrorCode::schemaViolation, .diagnostic = "valid only for mlbf"},
    InvalidConfigCase{.name = "RzfWithCapacity", .yaml = "bfw_module: rzf\nbatch_capacity: 137\n", .error = nv::MlBfwConfigErrorCode::schemaViolation, .diagnostic = "valid only for mlbf"},
    InvalidConfigCase{.name = "MissingLibrary", .yaml = "bfw_module: mlbf\nbatch_capacity: 137\n", .error = nv::MlBfwConfigErrorCode::schemaViolation, .diagnostic = "model_lib_path"},
    InvalidConfigCase{.name = "NonScalarLibrary", .yaml = "bfw_module: mlbf\nmodel_lib_path: [library]\nbatch_capacity: 137\n", .error = nv::MlBfwConfigErrorCode::schemaViolation, .diagnostic = "model_lib_path"},
    InvalidConfigCase{.name = "EmptyLibrary", .yaml = "bfw_module: mlbf\nmodel_lib_path: ''\nbatch_capacity: 137\n", .error = nv::MlBfwConfigErrorCode::schemaViolation, .diagnostic = "must not be empty"},
    InvalidConfigCase{.name = "MissingCapacity", .yaml = "bfw_module: mlbf\nmodel_lib_path: lib_ml_bfw_runtime.so\n", .error = nv::MlBfwConfigErrorCode::schemaViolation, .diagnostic = "batch_capacity"},
    InvalidConfigCase{.name = "NonScalarCapacity", .yaml = "bfw_module: mlbf\nmodel_lib_path: lib_ml_bfw_runtime.so\nbatch_capacity: [137]\n", .error = nv::MlBfwConfigErrorCode::schemaViolation, .diagnostic = "batch_capacity"},
    InvalidConfigCase{.name = "ZeroCapacity", .yaml = "bfw_module: mlbf\nmodel_lib_path: lib_ml_bfw_runtime.so\nbatch_capacity: 0\n", .error = nv::MlBfwConfigErrorCode::schemaViolation, .diagnostic = "greater than zero"},
    // yaml-cpp scalar conversion failures are caught as parseFailure by the loader.
    InvalidConfigCase{.name = "NonNumericCapacity", .yaml = "bfw_module: mlbf\nmodel_lib_path: lib_ml_bfw_runtime.so\nbatch_capacity: not_a_number\n", .error = nv::MlBfwConfigErrorCode::parseFailure, .diagnostic = "bad conversion"},
    InvalidConfigCase{.name = "NegativeCapacity", .yaml = "bfw_module: mlbf\nmodel_lib_path: lib_ml_bfw_runtime.so\nbatch_capacity: -1\n", .error = nv::MlBfwConfigErrorCode::parseFailure, .diagnostic = "bad conversion"},
    InvalidConfigCase{.name = "OverflowCapacity", .yaml = "bfw_module: mlbf\nmodel_lib_path: lib_ml_bfw_runtime.so\nbatch_capacity: 4294967296\n", .error = nv::MlBfwConfigErrorCode::parseFailure, .diagnostic = "bad conversion"},
    InvalidConfigCase{.name = "FractionalCapacity", .yaml = "bfw_module: mlbf\nmodel_lib_path: lib_ml_bfw_runtime.so\nbatch_capacity: 1.5\n", .error = nv::MlBfwConfigErrorCode::parseFailure, .diagnostic = "bad conversion"}),
    [](const testing::TestParamInfo<InvalidConfigCase>& param_info) { return std::string{param_info.param.name}; });

TEST(DlBfwSelection, DisabledIgnoresMissingAndMalformedDeploymentFiles)
{
    const TemporaryYaml malformed("bfw_module: [\n");
    for(const auto& filename : {std::string("/missing/config.yaml"), malformed.string()})
    {
        const auto result{nv::selectDlBfwConfig(nv::DlBfwSelectionOptions{
            .filename = filename})};
        ASSERT_TRUE(result);
        EXPECT_FALSE(result->usesMlbf());
        EXPECT_FALSE(nv::planBfwCreation(*result, nv::DlBfwGraphMode::graph).usesMlbf());
    }
}

TEST(DlBfwSelection, EnabledRequiresMmimoAndFilename)
{
    const auto noMmimo{nv::selectDlBfwConfig(nv::DlBfwSelectionOptions{
        .mlbfwMode = nv::MlBfwMode::enabled,
        .filename = "/missing/config.yaml"})};
    ASSERT_FALSE(noMmimo);
    EXPECT_NE(noMmimo.error().detail.find("mMIMO_enable: 1"), std::string::npos);
    const auto noFilename{nv::selectDlBfwConfig(nv::DlBfwSelectionOptions{
        .mlbfwMode = nv::MlBfwMode::enabled,
        .mmimoMode = nv::MmimoMode::enabled})};
    ASSERT_FALSE(noFilename);
    EXPECT_NE(noFilename.error().detail.find("non-empty ml_bfw_config_filename"), std::string::npos);
}

TEST(DlBfwSelection, EnabledRejectsRzfAndUnreadableDeployment)
{
    const TemporaryYaml rzf("bfw_module: rzf\n");
    const auto result{nv::selectDlBfwConfig(nv::DlBfwSelectionOptions{
        .mlbfwMode = nv::MlBfwMode::enabled,
        .mmimoMode = nv::MmimoMode::enabled,
        .filename = rzf.string()})};
    ASSERT_FALSE(result);
    EXPECT_NE(result.error().detail.find("bfw_module: mlbf"), std::string::npos);
    EXPECT_FALSE(nv::selectDlBfwConfig(nv::DlBfwSelectionOptions{
        .mlbfwMode = nv::MlBfwMode::enabled,
        .mmimoMode = nv::MmimoMode::enabled,
        .filename = "/missing/config.yaml"}));
    const TemporaryYaml malformed("bfw_module: [\n");
    EXPECT_FALSE(nv::selectDlBfwConfig(nv::DlBfwSelectionOptions{
        .mlbfwMode = nv::MlBfwMode::enabled,
        .mmimoMode = nv::MmimoMode::enabled,
        .filename = malformed.string()}));
}

TEST(DlBfwSelection, AbsoluteAndSdkRelativePathsSelectMlbf)
{
    const TemporaryYaml file(
        "bfw_module: mlbf\nmodel_lib_path: lib_ml_bfw_runtime.so\nbatch_capacity: 137\n");
    const std::filesystem::path path(file.string());
    const auto absolute{nv::selectDlBfwConfig(nv::DlBfwSelectionOptions{
        .mlbfwMode = nv::MlBfwMode::enabled,
        .mmimoMode = nv::MmimoMode::enabled,
        .filename = path.string()})};
    ASSERT_TRUE(absolute);
    EXPECT_TRUE(nv::planBfwCreation(*absolute, nv::DlBfwGraphMode::graph).usesMlbf());
    const auto relative{nv::selectDlBfwConfig(nv::DlBfwSelectionOptions{
        .mlbfwMode = nv::MlBfwMode::enabled,
        .mmimoMode = nv::MmimoMode::enabled,
        .filename = path.filename().string(),
        .sdkRoot = path.parent_path().string()})};
    ASSERT_TRUE(relative);
    EXPECT_TRUE(relative->usesMlbf());
    EXPECT_EQ(relative->model_library, absolute->model_library);
    EXPECT_EQ(relative->batch_capacity, absolute->batch_capacity);
}

TEST(DlBfwSelection, RelativeFilenameRequiresAbsoluteSdkRoot)
{
    for(const auto* const sdkRoot : {"", "relative/root"})
    {
        const auto result{nv::selectDlBfwConfig(nv::DlBfwSelectionOptions{
            .mlbfwMode = nv::MlBfwMode::enabled,
            .mmimoMode = nv::MmimoMode::enabled,
            .filename = "config.yaml",
            .sdkRoot = sdkRoot})};
        ASSERT_FALSE(result);
        EXPECT_NE(result.error().detail.find("cuBB_SDK"), std::string::npos);
    }
}

TEST(DlBfwSelection, ConsumesNonNullTerminatedPathViews)
{
    const TemporaryYaml file(
        "bfw_module: mlbf\nmodel_lib_path: lib_ml_bfw_runtime.so\nbatch_capacity: 137\n");
    const std::string filename{file.string()};
    const std::string padded{filename + ".ignored"};
    const auto result{nv::selectDlBfwConfig(nv::DlBfwSelectionOptions{
        .mlbfwMode = nv::MlBfwMode::enabled,
        .mmimoMode = nv::MmimoMode::enabled,
        .filename = std::string_view{padded}.substr(0, filename.size())})};
    ASSERT_TRUE(result);
    EXPECT_TRUE(result->usesMlbf());
}

struct BfwCreationCase final
{
    std::string_view name{};
    cuphyDlBfwModule_t module{CUPHY_DL_BFW_MODULE_MLBF};
    cuphyStatus_t status{CUPHY_STATUS_SUCCESS};
    std::size_t reports{0};
};

class BfwTxCreation : public testing::TestWithParam<BfwCreationCase> {};

TEST_P(BfwTxCreation, PreservesStatusAndReportsMlFailure)
{
    const auto& testCase{GetParam()};
    const nv::BfwCreationPlan plan{
        .module = testCase.module,
        .model_library = "lib_ml_bfw_runtime.so",
        .batch_capacity = 137};
    std::size_t creationCalls{0};
    std::size_t reports{0};
    std::string reportedLibrary{};
    std::string reportedAdvice{};
    const auto status{nv::createDlBfwTx(plan,
        [&] {
            ++creationCalls;
            return testCase.status;
        },
        [&](const std::string_view library, const std::string_view advice) {
            ++reports;
            reportedLibrary = library;
            reportedAdvice = advice;
        })};

    EXPECT_EQ(creationCalls, 1U);
    EXPECT_EQ(status, testCase.status);
    EXPECT_EQ(reports, testCase.reports);
    if(testCase.reports != 0)
    {
        EXPECT_EQ(reportedLibrary, "lib_ml_bfw_runtime.so");
        EXPECT_NE(reportedAdvice.find("build_aerial_sdk.sh --preset perf_mlbfw"), std::string::npos);
        EXPECT_EQ(reportedAdvice.find("ACAR_ENABLE_ML_BFW"), std::string::npos);
        EXPECT_NE(reportedAdvice.find("LD_LIBRARY_PATH"), std::string::npos);
    }
    else
    {
        EXPECT_TRUE(reportedLibrary.empty());
        EXPECT_TRUE(reportedAdvice.empty());
    }
}

INSTANTIATE_TEST_SUITE_P(InjectedCreationResult, BfwTxCreation, testing::Values(
    BfwCreationCase{.name = "MissingBasenameRuntime", .status = CUPHY_STATUS_INTERNAL_ERROR, .reports = 1},
    BfwCreationCase{.name = "InvalidMlConfig", .status = CUPHY_STATUS_INVALID_ARGUMENT, .reports = 1},
    BfwCreationCase{.name = "MlSuccess"},
    BfwCreationCase{.name = "RzfSuccess", .module = CUPHY_DL_BFW_MODULE_RZF},
    BfwCreationCase{.name = "RzfFailure", .module = CUPHY_DL_BFW_MODULE_RZF,
                    .status = CUPHY_STATUS_INTERNAL_ERROR}),
    [](const testing::TestParamInfo<BfwCreationCase>& paramInfo) { return std::string{paramInfo.param.name}; });

TEST(BfwCreationPlan, OwnsModelPathAndSelectsExecutionMode)
{
    nv::BfwCreationPlan graphPlan;
    {
        nv::MlBfwConfig config{
            .module = CUPHY_DL_BFW_MODULE_MLBF,
            .model_library = "/models/lib_ml_bfw_runtime.so",
            .batch_capacity = 816};
        graphPlan = nv::planBfwCreation(config, nv::DlBfwGraphMode::graph);
    }

    ASSERT_TRUE(graphPlan.usesMlbf());
    const cuphyMlBfwConfig_t graphConfig = graphPlan.apiConfig();
    ASSERT_NE(graphConfig.modelLibrary, nullptr);
    EXPECT_EQ(std::strcmp(graphConfig.modelLibrary, "/models/lib_ml_bfw_runtime.so"), 0);
    EXPECT_EQ(graphConfig.batchCapacity, 816U);
    EXPECT_EQ(graphConfig.executionMode, CUPHY_ML_BFW_EXECUTION_GRAPH);

    const nv::MlBfwConfig config{
        .module = CUPHY_DL_BFW_MODULE_MLBF,
        .model_library = "/models/lib_ml_bfw_runtime.so",
        .batch_capacity = 137};
    const nv::BfwCreationPlan streamPlan =
        nv::planBfwCreation(config, nv::DlBfwGraphMode::stream);
    EXPECT_EQ(streamPlan.execution_mode, CUPHY_ML_BFW_EXECUTION_STREAM);
}

TEST(BfwCreationPlan, RzfHasEmptyApiConfiguration)
{
    const nv::BfwCreationPlan plan =
        nv::planBfwCreation(nv::MlBfwConfig{}, nv::DlBfwGraphMode::graph);
    ASSERT_FALSE(plan.usesMlbf());
    const cuphyMlBfwConfig_t config = plan.apiConfig();
    EXPECT_EQ(config.modelLibrary, nullptr);
    EXPECT_EQ(config.batchCapacity, 0U);
}

} // namespace
