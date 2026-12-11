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

#ifndef CUPHY_EXAMPLES_COMMON_DL_BFW_CONFIG_HPP_
#define CUPHY_EXAMPLES_COMMON_DL_BFW_CONFIG_HPP_

#include "cuphy_api.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include <yaml-cpp/yaml.h>

namespace cuphy::examples {

struct DlBfwConfig final
{
    cuphyDlBfwModule_t module{CUPHY_DL_BFW_MODULE_RZF}; //!< Selected BFW module.
    std::string modelLibrary; //!< ML-BFW runtime-library path.
    uint32_t batchCapacity{}; //!< Maximum ML-BFW batch-entry capacity.
    // The (UEs, rank) point to ask the model library for. Both left at 0 means
    // "the library's own default", which is what every configuration written
    // before MLBF contract v4 says and what keeps those configurations working.
    uint32_t nBfUes{}; //!< Configured UE count, or zero for the model default.
    uint32_t rank{}; //!< Configured per-UE rank, or zero for the model default.
    // GRAPH MODE ONLY: the extra topologies to capture a graph for. Empty means
    // the configured point alone has one, which is what every configuration
    // written before this field says. Owned here because cuphyMlBfwConfig_t only
    // borrows the array, exactly as it only borrows modelLibrary's characters.
    std::vector<cuphyMlBfwPoint_t> graphPoints; //!< Additional graph topologies.

    /** Return whether this configuration selects ML-based BFW. */
    [[nodiscard]] bool usesMlbf() const noexcept
    {
        return module == CUPHY_DL_BFW_MODULE_MLBF;
    }

    /**
     * Apply this configuration to the public static BFW parameters.
     *
     * @param[in,out] parameters Static BFW parameters to update.
     * @param[in] procModeBmsk BFW processing-mode mask.
     */
    void apply(cuphyBfwStatPrms_t& parameters, uint64_t procModeBmsk) const
    {
        parameters.dlBfwModule = module;
        parameters.mlBfw = cuphyMlBfwConfig_t{};
        if(usesMlbf())
        {
            parameters.mlBfw.executionMode = (procModeBmsk & BFW_PROC_MODE_WITH_GRAPH)
                ? CUPHY_ML_BFW_EXECUTION_GRAPH : CUPHY_ML_BFW_EXECUTION_STREAM;
            parameters.mlBfw.modelLibrary = modelLibrary.c_str();
            parameters.mlBfw.batchCapacity = batchCapacity;
            parameters.mlBfw.nBfUes = nBfUes;
            parameters.mlBfw.rank = rank;
            parameters.mlBfw.pGraphPoints = graphPoints.empty() ? nullptr : graphPoints.data();
            parameters.mlBfw.nGraphPoints = static_cast<uint32_t>(graphPoints.size());
        }
    }
};

/**
 * Load one DL BFW configuration file.
 *
 * @param[in] filename YAML path; an empty path selects rZF defaults.
 * @return Parsed and validated configuration.
 * @throws std::runtime_error when a supplied file is malformed or inconsistent.
 */
inline DlBfwConfig loadDlBfwConfig(const std::string& filename)
{
    DlBfwConfig config{};
    if(filename.empty())
    {
        return config;
    }

    const YAML::Node root = YAML::LoadFile(filename);
    if(!root.IsMap())
    {
        throw std::runtime_error("DL BFW configuration must be a YAML map");
    }

    const YAML::Node moduleNode = root["bfw_module"];
    if(!moduleNode || !moduleNode.IsScalar())
    {
        throw std::runtime_error("bfw_module must be 'rzf' or 'mlbf'");
    }

    const std::string module = moduleNode.as<std::string>();
    const YAML::Node modelLibrary = root["model_lib_path"];
    const YAML::Node batchCapacity = root["batch_capacity"];
    const YAML::Node nBfUes = root["n_bf_ues"];
    const YAML::Node rank = root["rank"];
    const YAML::Node graphPoints = root["graph_points"];
    if(module == "rzf")
    {
        if(modelLibrary || batchCapacity || nBfUes || rank || graphPoints)
        {
            throw std::runtime_error(
                "model_lib_path, batch_capacity, n_bf_ues, rank and graph_points are valid "
                "only for MLBF");
        }
        return config;
    }
    if(module != "mlbf")
    {
        throw std::runtime_error("bfw_module must be 'rzf' or 'mlbf'");
    }

    if(!modelLibrary || !modelLibrary.IsScalar())
    {
        throw std::runtime_error("model_lib_path must be one non-empty scalar path");
    }
    config.modelLibrary = modelLibrary.as<std::string>();
    if(config.modelLibrary.empty())
    {
        throw std::runtime_error("model_lib_path must not be empty");
    }

    if(!batchCapacity || !batchCapacity.IsScalar())
    {
        throw std::runtime_error("batch_capacity must be a positive integer");
    }
    config.batchCapacity = batchCapacity.as<uint32_t>();
    if(config.batchCapacity == 0)
    {
        throw std::runtime_error("batch_capacity must be greater than zero");
    }

    // Optional, and only meaningful together: the model derives the stream count
    // as n_bf_ues * rank, so naming one without the other would leave it to pair
    // a stated value with a default and land on a point nobody asked for.
    if(static_cast<bool>(nBfUes) != static_cast<bool>(rank))
    {
        throw std::runtime_error("n_bf_ues and rank must be given together, or not at all");
    }
    if(nBfUes)
    {
        if(!nBfUes.IsScalar() || !rank.IsScalar())
        {
            throw std::runtime_error("n_bf_ues and rank must be positive integers");
        }
        config.nBfUes = nBfUes.as<uint32_t>();
        config.rank = rank.as<uint32_t>();
        if(config.nBfUes == 0 || config.rank == 0)
        {
            throw std::runtime_error("n_bf_ues and rank must be positive integers");
        }
    }

    // Optional, and graph-mode only in effect: the topologies to hold a captured
    // graph for besides the configured one. Each entry is a `UExRANK` scalar, the
    // same notation the routing tests use, because a two-field map per point
    // reads worse for no gain:
    //
    //   graph_points: [8x2, 16x2, 16x1]
    //
    // Stated in the configuration rather than discovered from traffic because a
    // capture is a startup cost -- one instantiated graph per point -- and a
    // deployment that meets a shape it did not list should fall back to rZF
    // rather than stall a slot capturing a graph for it.
    if(graphPoints)
    {
        if(!graphPoints.IsSequence())
        {
            throw std::runtime_error("graph_points must be a sequence of UExRANK entries");
        }
        for(const YAML::Node& entry : graphPoints)
        {
            if(!entry.IsScalar())
            {
                throw std::runtime_error("each graph_points entry must be a UExRANK scalar");
            }
            const std::string text = entry.as<std::string>();
            const std::size_t cross = text.find('x');
            if(cross == std::string::npos || cross == 0 || cross + 1 == text.size())
            {
                throw std::runtime_error("graph_points entry '" + text
                                         + "' is not of the form UExRANK");
            }
            unsigned long ues = 0;
            unsigned long entryRank = 0;
            try
            {
                const std::string uesText = text.substr(0, cross);
                const std::string rankText = text.substr(cross + 1);
                std::size_t uesEnd = 0;
                std::size_t rankEnd = 0;
                ues = std::stoul(uesText, &uesEnd);
                entryRank = std::stoul(rankText, &rankEnd);
                if(uesEnd != uesText.size() || rankEnd != rankText.size())
                {
                    throw std::invalid_argument("trailing characters");
                }
            }
            catch(const std::exception&)
            {
                throw std::runtime_error("graph_points entry '" + text
                                         + "' is not of the form UExRANK");
            }
            if(ues == 0 || ues > 0xFFFFUL || entryRank == 0 || entryRank > 4)
            {
                throw std::runtime_error("graph_points entry '" + text
                                         + "' is outside 1..65535 UEs by rank 1..4");
            }
            config.graphPoints.push_back(
                cuphyMlBfwPoint_t{static_cast<uint16_t>(ues),
                                  static_cast<uint16_t>(entryRank)});
        }
    }

    config.module = CUPHY_DL_BFW_MODULE_MLBF;
    return config;
}

} // namespace cuphy::examples

#endif // CUPHY_EXAMPLES_COMMON_DL_BFW_CONFIG_HPP_
