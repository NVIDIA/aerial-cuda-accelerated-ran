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

#include "dl_bfw_config.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace
{

using cuphy::examples::loadDlBfwConfig;

class TemporaryYaml
{
public:
    TemporaryYaml(const std::filesystem::path& directory,
                  const std::string& name,
                  const std::string& contents)
        : path_(directory / name)
    {
        std::ofstream output(path_);
        output << contents;
        if(output.fail())
        {
            throw std::runtime_error("failed to create temporary YAML");
        }
    }

    ~TemporaryYaml() { std::error_code error; std::filesystem::remove(path_, error); }
    [[nodiscard]] std::string string() const { return path_.string(); }

private:
    std::filesystem::path path_;
};

template <typename Function>
void expectThrows(const char* name, Function&& function, int& failures)
{
    try
    {
        function();
        std::cerr << "FAIL: " << name << " did not throw\n";
        ++failures;
    }
    catch(const std::exception&)
    {
    }
}

} // namespace

int main()
{
    int failures = 0;
    const auto directory = std::filesystem::temp_directory_path();

    // Deliberately omit braces: production cuPHY-CP objects historically
    // default-initialize this member and populate only the legacy fields.
    cuphyBfwStatPrms_t legacyParameters;
    if(legacyParameters.dlBfwModule != CUPHY_DL_BFW_MODULE_RZF
       || legacyParameters.mlBfw.modelLibrary != nullptr
       || legacyParameters.mlBfw.batchCapacity != 0)
    {
        std::cerr << "FAIL: default-initialized BFW parameters did not select rZF\n";
        ++failures;
    }

    // Legacy callers populated only the original channel-info pointer.
    cuphyBfwDataIn_t legacyInput;
    legacyInput.pChEstInfo = nullptr;
    if(legacyInput.nChEstInfo != 0)
    {
        std::cerr << "FAIL: default-initialized BFW input did not initialize the optional count\n";
        ++failures;
    }

    const auto defaultConfig = loadDlBfwConfig("");
    if(defaultConfig.module != CUPHY_DL_BFW_MODULE_RZF)
    {
        std::cerr << "FAIL: omitted YAML did not select rZF\n";
        ++failures;
    }

    TemporaryYaml rzf(directory, "dl_bfw_rzf_config_test.yaml",
                      "bfw_module: rzf\n");
    if(loadDlBfwConfig(rzf.string()).module != CUPHY_DL_BFW_MODULE_RZF)
    {
        std::cerr << "FAIL: explicit rZF YAML was not accepted\n";
        ++failures;
    }

    TemporaryYaml mlbf(directory, "dl_bfw_mlbf_config_test.yaml",
                       "bfw_module: mlbf\n"
                       "model_lib_path: /models/lib_ml_bfw_runtime.so\n"
                       "batch_capacity: 816\n");
    const auto mlbfConfig = loadDlBfwConfig(mlbf.string());
    if(!mlbfConfig.usesMlbf() || mlbfConfig.modelLibrary.empty()
       || mlbfConfig.batchCapacity != 816)
    {
        std::cerr << "FAIL: flat MLBF YAML was not loaded\n";
        ++failures;
    }

    for(const std::string library : {"lib_ml_bfw_runtime.so", "./lib_ml_bfw_runtime.so"})
    {
        TemporaryYaml lookup{directory, "dl_bfw_lookup_config_test.yaml",
                             "bfw_module: mlbf\nmodel_lib_path: " + library
                             + "\nbatch_capacity: 137\n"};
        const auto lookupConfig{loadDlBfwConfig(lookup.string())};
        if(!lookupConfig.usesMlbf() || lookupConfig.modelLibrary != library
           || lookupConfig.batchCapacity != 137)
        {
            std::cerr << "FAIL: runtime lookup name or relative path was rewritten\n";
            ++failures;
        }
    }

    TemporaryYaml topology(directory, "dl_bfw_topology_config_test.yaml",
                           "bfw_module: mlbf\n"
                           "model_lib_path: /models/lib_ml_bfw_runtime.so\n"
                           "batch_capacity: 137\n"
                           "n_bf_ues: 8\n"
                           "rank: 2\n"
                           "graph_points: [8x2, 16x1, 1x4]\n");
    const auto topologyConfig = loadDlBfwConfig(topology.string());
    cuphyBfwStatPrms_t topologyParameters{};
    topologyConfig.apply(topologyParameters, BFW_PROC_MODE_WITH_GRAPH);
    if(topologyConfig.nBfUes != 8 || topologyConfig.rank != 2
       || topologyParameters.mlBfw.nBfUes != 8 || topologyParameters.mlBfw.rank != 2
       || topologyParameters.mlBfw.nGraphPoints != 3
       || topologyParameters.mlBfw.pGraphPoints == nullptr
       || topologyParameters.mlBfw.pGraphPoints[0].nBfUes != 8
       || topologyParameters.mlBfw.pGraphPoints[0].rank != 2
       || topologyParameters.mlBfw.pGraphPoints[1].nBfUes != 16
       || topologyParameters.mlBfw.pGraphPoints[1].rank != 1
       || topologyParameters.mlBfw.pGraphPoints[2].nBfUes != 1
       || topologyParameters.mlBfw.pGraphPoints[2].rank != 4)
    {
        std::cerr << "FAIL: topology or graph-point configuration was not applied\n";
        ++failures;
    }

    TemporaryYaml onlyUes(directory, "dl_bfw_only_ues_config_test.yaml",
                          "bfw_module: mlbf\nmodel_lib_path: /model.so\n"
                          "batch_capacity: 1\nn_bf_ues: 8\n");
    expectThrows("n_bf_ues without rank", [&] { loadDlBfwConfig(onlyUes.string()); }, failures);

    TemporaryYaml onlyRank(directory, "dl_bfw_only_rank_config_test.yaml",
                           "bfw_module: mlbf\nmodel_lib_path: /model.so\n"
                           "batch_capacity: 1\nrank: 2\n");
    expectThrows("rank without n_bf_ues", [&] { loadDlBfwConfig(onlyRank.string()); }, failures);

    TemporaryYaml zeroUes(directory, "dl_bfw_zero_ues_config_test.yaml",
                          "bfw_module: mlbf\nmodel_lib_path: /model.so\n"
                          "batch_capacity: 1\nn_bf_ues: 0\nrank: 2\n");
    expectThrows("zero n_bf_ues", [&] { loadDlBfwConfig(zeroUes.string()); }, failures);

    TemporaryYaml graphPointsMap(directory, "dl_bfw_graph_map_config_test.yaml",
                                 "bfw_module: mlbf\nmodel_lib_path: /model.so\n"
                                 "batch_capacity: 1\ngraph_points: {ues: 8, rank: 2}\n");
    expectThrows("graph_points map", [&] { loadDlBfwConfig(graphPointsMap.string()); }, failures);

    TemporaryYaml malformedGraphPoint(directory, "dl_bfw_bad_graph_point_config_test.yaml",
                                      "bfw_module: mlbf\nmodel_lib_path: /model.so\n"
                                      "batch_capacity: 1\ngraph_points: [8x2junk]\n");
    expectThrows("trailing graph-point text",
                 [&] { loadDlBfwConfig(malformedGraphPoint.string()); }, failures);

    TemporaryYaml outOfRangeGraphPoint(directory, "dl_bfw_range_graph_point_config_test.yaml",
                                       "bfw_module: mlbf\nmodel_lib_path: /model.so\n"
                                       "batch_capacity: 1\ngraph_points: [1x5]\n");
    expectThrows("out-of-range graph-point rank",
                 [&] { loadDlBfwConfig(outOfRangeGraphPoint.string()); }, failures);

    mlbfConfig.apply(legacyParameters, BFW_PROC_MODE_WITH_GRAPH);
    if(legacyParameters.dlBfwModule != CUPHY_DL_BFW_MODULE_MLBF
       || legacyParameters.mlBfw.executionMode != CUPHY_ML_BFW_EXECUTION_GRAPH
       || legacyParameters.mlBfw.modelLibrary == nullptr
       || legacyParameters.mlBfw.batchCapacity != 816)
    {
        std::cerr << "FAIL: explicit MLBF configuration was not applied\n";
        ++failures;
    }

    TemporaryYaml mlbfWithExtraKeys(directory, "dl_bfw_extra_keys_config_test.yaml",
                                    "bfw_module: mlbf\n"
                                    "model_lib_path: /models/lib_ml_bfw_runtime.so\n"
                                    "batch_capacity: 816\n"
                                    "implementation: ml_bfw\n"
                                    "model_libraries: [/models/old.so]\n"
                                    "mlbf: {batch_capacity: 1}\n");
    const auto extraKeysConfig = loadDlBfwConfig(mlbfWithExtraKeys.string());
    if(!extraKeysConfig.usesMlbf() || extraKeysConfig.batchCapacity != 816)
    {
        std::cerr << "FAIL: additional YAML properties changed flat MLBF parsing\n";
        ++failures;
    }

    expectThrows("explicit missing YAML", [&] {
        loadDlBfwConfig((directory / "missing_dl_bfw_config_test.yaml").string());
    }, failures);

    TemporaryYaml malformed(directory, "malformed_dl_bfw_config_test.yaml", "[invalid\n");
    expectThrows("malformed YAML", [&] { loadDlBfwConfig(malformed.string()); }, failures);

    TemporaryYaml rzfWithMl(directory, "rzf_ml_keys_config_test.yaml",
                            "bfw_module: rzf\nmodel_lib_path: /model.so\n");
    expectThrows("rZF with ML-only keys", [&] { loadDlBfwConfig(rzfWithMl.string()); }, failures);

    TemporaryYaml zeroCapacity(directory, "zero_capacity_config_test.yaml",
                               "bfw_module: mlbf\n"
                               "model_lib_path: /model.so\nbatch_capacity: 0\n");
    expectThrows("zero capacity", [&] { loadDlBfwConfig(zeroCapacity.string()); }, failures);

    return failures == 0 ? 0 : 1;
}
