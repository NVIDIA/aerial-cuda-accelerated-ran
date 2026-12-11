/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#ifndef CONFIG_READER_HPP
#define CONFIG_READER_HPP

#include "gpu3gppchanApi.hpp"
#include <yaml-cpp/yaml.h>
#include <string>
#include <vector>
#include <stdexcept>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <iterator>
#include <limits>
#include <unordered_set>

class ConfigReader {
public:
    // read full yaml config file
    static void readConfig(const std::string& config_file,
                          SystemLevelConfig& system_config,
                          LinkLevelConfig& link_config,
                          SimConfig& sim_config,
                          ExternalConfig& external_config) {
        try {
            YAML::Node config = YAML::LoadFile(config_file);
            readConfigFromYamlNode(config, system_config, link_config, sim_config, external_config);
        } catch (const std::exception& e) {
            throw std::runtime_error("Error parsing YAML file: " + std::string(e.what()));
        }
    }

    // easy to embed channel model config in a long yaml file
    static void readConfigFromYamlNode(const YAML::Node& config,
                                  SystemLevelConfig& system_config,
                                  LinkLevelConfig& link_config,
                                  SimConfig& sim_config,
                                  ExternalConfig& external_config) {
        try {
            const auto readUint16 = [](const YAML::Node& value, const std::string& fieldName) {
                const uint64_t parsed = value.as<uint64_t>();
                if (parsed > std::numeric_limits<uint16_t>::max()) {
                    throw std::runtime_error(fieldName + " exceeds uint16 range");
                }
                return static_cast<uint16_t>(parsed);
            };
            const auto parsePanelOptions = [&readUint16](const YAML::Node& panelNode,
                                                                   AntPanelConfig& panel,
                                                                   const char* panelName) {
                const YAML::Node mechanicalTilt = panelNode["mechanical_downtilt_deg"];
                if (mechanicalTilt && !mechanicalTilt.IsNull()) {
                    panel.mechanicalDowntiltDeg = mechanicalTilt.as<float>();
                    if (!std::isfinite(panel.mechanicalDowntiltDeg)) {
                        throw std::runtime_error(std::string(panelName) +
                            ".mechanical_downtilt_deg must be finite or null");
                    }
                }
                std::copy(std::begin(panel.antSize), std::end(panel.antSize),
                          std::begin(panel.antennaVirtualSize));
                panel.nAntPort = panel.nAnt;

                if (!panelNode["antenna_virtual_enable"] ||
                    !panelNode["antenna_virtual_enable"].as<bool>()) {
                    return;
                }

                panel.antennaVirtualEnable = 1;
                const YAML::Node virtualSize = panelNode["antenna_virtual_size"];
                if (!virtualSize || !virtualSize.IsSequence() || virtualSize.size() != 5) {
                    throw std::runtime_error(std::string(panelName) +
                                             ".antenna_virtual_size must contain five entries");
                }
                for (size_t i = 0; i < 5; ++i) {
                    panel.antennaVirtualSize[i] = readUint16(
                        virtualSize[i], std::string(panelName) + ".antenna_virtual_size[" +
                                            std::to_string(i) + "]");
                }
                if (panel.antennaVirtualSize[0] != panel.antSize[0] ||
                    panel.antennaVirtualSize[1] != panel.antSize[1] ||
                    panel.antennaVirtualSize[4] != panel.antSize[4] ||
                    panel.antennaVirtualSize[2] == 0 || panel.antennaVirtualSize[3] == 0 ||
                    panel.antSize[2] % panel.antennaVirtualSize[2] != 0 ||
                    panel.antSize[3] % panel.antennaVirtualSize[3] != 0) {
                    throw std::runtime_error(std::string(panelName) +
                        ".antenna_virtual_size must preserve M_g, N_g and P, and m/n must divide M/N");
                }
                if (panel.antSize[0] != 1 || panel.antSize[1] != 1) {
                    throw std::runtime_error(std::string(panelName) +
                        " antenna virtualization currently supports only M_g=N_g=1");
                }

                try {
                    panel.nAntPort = checkedAntennaElementCount(panel.antennaVirtualSize);
                } catch (const std::invalid_argument& error) {
                    throw std::runtime_error(std::string(panelName) + ".antenna_virtual_size: " +
                                             error.what());
                }

                const YAML::Node steering = panelNode["antenna_virtual_steering_deg"];
                if (steering && !steering.IsNull()) {
                    if (steering.IsScalar()) {
                        const float steeringValue = steering.as<float>();
                        if (!std::isfinite(steeringValue) || steeringValue != -1.0f) {
                            throw std::runtime_error(std::string(panelName) +
                                                     ".antenna_virtual_steering_deg scalar must be -1");
                        }
                    } else if (steering.IsSequence() && steering.size() == 2) {
                        const float elevationDownDeg = steering[0].as<float>();
                        const float azimuthDeg = steering[1].as<float>();
                        if (!std::isfinite(elevationDownDeg) || !std::isfinite(azimuthDeg)) {
                            throw std::runtime_error(std::string(panelName) +
                                ".antenna_virtual_steering_deg values must be finite");
                        }
                        if (elevationDownDeg == -1.0f && azimuthDeg == -1.0f) {
                            panel.antennaVirtualSteeringDeg[0] = 0.0f;
                            panel.antennaVirtualSteeringDeg[1] = 0.0f;
                        } else {
                            panel.antennaVirtualSteeringDeg[0] = elevationDownDeg;
                            panel.antennaVirtualSteeringDeg[1] = azimuthDeg;
                        }
                    } else {
                        throw std::runtime_error(std::string(panelName) +
                            ".antenna_virtual_steering_deg must be -1 or [elevation_down_deg, azimuth_deg]");
                    }
                }

                const uint32_t groupM = panel.antSize[2] / panel.antennaVirtualSize[2];
                const uint32_t groupN = panel.antSize[3] / panel.antennaVirtualSize[3];
                const uint32_t groupSize = groupM * groupN;
                if (groupSize > AntPanelConfig::MAX_ANTENNA_VIRTUAL_COE) {
                    throw std::runtime_error(std::string(panelName) +
                        ".antenna_virtual_coe exceeds supported group size");
                }

                const YAML::Node coefficients = panelNode["antenna_virtual_coe"];
                const bool generateDefault = !coefficients || coefficients.IsNull() ||
                    (coefficients.IsScalar() && coefficients.as<float>() == -1.0f) ||
                    (coefficients.IsSequence() && coefficients.size() == 0);
                if (generateDefault) {
                    // Keep the count at zero to select the normalized default
                    // weights in CIR generation. Mechanical orientation is
                    // already handled by the GCS-to-LCS ray transformation;
                    // this field supplies only additional electrical steering.
                    panel.antennaVirtualCoeCount = 0;
                } else {
                    if (!coefficients.IsSequence() || coefficients.size() != groupSize) {
                        throw std::runtime_error(std::string(panelName) +
                            ".antenna_virtual_coe must contain (M/m)*(N/n) flat row-major entries");
                    }
                    float normSquared = 0.0f;
                    for (uint32_t i = 0; i < groupSize; ++i) {
                        const YAML::Node coefficient = coefficients[i];
                        float real = 0.0f;
                        float imag = 0.0f;
                        if (coefficient.IsScalar()) {
                            real = coefficient.as<float>();
                        } else if (coefficient.IsSequence() && coefficient.size() == 2) {
                            real = coefficient[0].as<float>();
                            imag = coefficient[1].as<float>();
                        } else {
                            throw std::runtime_error(std::string(panelName) +
                                ".antenna_virtual_coe entries must be real scalars or [real, imag]");
                        }
                        if (!std::isfinite(real) || !std::isfinite(imag)) {
                            throw std::runtime_error(std::string(panelName) +
                                                     ".antenna_virtual_coe entries must be finite");
                        }
                        panel.antennaVirtualCoe[i] = make_float2(real, imag);
                        normSquared += real * real + imag * imag;
                    }
                    if (!(normSquared > 0.0f)) {
                        throw std::runtime_error(std::string(panelName) +
                                                 ".antenna_virtual_coe must not have zero norm");
                    }
                    const float inverseNorm = 1.0f / std::sqrt(normSquared);
                    for (uint32_t i = 0; i < groupSize; ++i) {
                        panel.antennaVirtualCoe[i].x *= inverseNorm;
                        panel.antennaVirtualCoe[i].y *= inverseNorm;
                    }
                    const double coefficientNorm =
                        std::sqrt(static_cast<double>(normSquared));
                    std::printf("%s antenna virtualization coefficient norm %.7g normalized to 1\n",
                                panelName, coefficientNorm);
                    panel.antennaVirtualCoeCount = static_cast<uint16_t>(groupSize);
                }
            };
            // Read System Level Configuration
            if (config["system_level"]) {
                const YAML::Node& sl = config["system_level"];
                // Convert string to Scenario enum
                std::string scenario_str = sl["scenario"].as<std::string>();
                if (scenario_str == "UMa") {
                    system_config.scenario = Scenario::UMa;
                } else if (scenario_str == "UMi") {
                    system_config.scenario = Scenario::UMi;
                } else if (scenario_str == "RMa") {
                    system_config.scenario = Scenario::RMa;
                } else if (scenario_str == "Indoor") {
                    system_config.scenario = Scenario::Indoor;
                } else if (scenario_str == "InF") {
                    system_config.scenario = Scenario::InF;
                } else if (scenario_str == "SMa") {
                    system_config.scenario = Scenario::SMa;
                } else {
                    throw std::runtime_error("Invalid scenario: " + scenario_str);
                }
                system_config.isd = sl["isd"] ? sl["isd"].as<float>() : -1.0f;
                system_config.n_site = sl["n_site"].as<std::uint32_t>();
                system_config.n_sector_per_site = sl["n_sector_per_site"].as<std::uint8_t>();
                system_config.n_ut = sl["n_ut"].as<std::uint32_t>();
                if (sl["ut_drop_option"]) {
                    system_config.ut_drop_option = sl["ut_drop_option"].as<std::uint8_t>();
                }
                if (sl["ut_cell_2d_dist"] && sl["ut_cell_2d_dist"].IsSequence()) {
                    if (sl["ut_cell_2d_dist"].size() != 2) {
                        throw std::runtime_error("ut_cell_2d_dist must contain exactly 2 values: [min, max]");
                    }
                    system_config.ut_cell_2d_dist[0] = sl["ut_cell_2d_dist"][0].as<float>();
                    system_config.ut_cell_2d_dist[1] = sl["ut_cell_2d_dist"][1].as<float>();
                }
                system_config.n_ut_drop_cells = 0;
                const YAML::Node utDropCells = sl["ut_drop_cells"];
                if (utDropCells) {
                    const uint32_t maxDropCells = static_cast<uint32_t>(sizeof(system_config.ut_drop_cells) / sizeof(system_config.ut_drop_cells[0]));
                    const uint32_t nSector = system_config.n_site * system_config.n_sector_per_site;
                    std::unordered_set<uint32_t> seenCell;
                    auto appendCid = [&](uint32_t cid) {
                        if (cid >= nSector) {
                            throw std::runtime_error("ut_drop_cells contains invalid cell id " + std::to_string(cid) +
                                                     " (must be < n_site * n_sector_per_site = " + std::to_string(nSector) + ")");
                        }
                        if (!seenCell.insert(cid).second) {
                            return;  // duplicate, skip
                        }
                        if (system_config.n_ut_drop_cells >= maxDropCells) {
                            throw std::runtime_error("ut_drop_cells exceeds max supported entries (" + std::to_string(maxDropCells) + ")");
                        }
                        system_config.ut_drop_cells[system_config.n_ut_drop_cells++] = cid;
                    };

                    if (utDropCells.IsNull()) {
                        // Treat null as empty list: allow all cells.
                    } else if (utDropCells.IsScalar()) {
                        // Single number is treated as one-element list.
                        appendCid(utDropCells.as<std::uint32_t>());
                    } else if (utDropCells.IsSequence()) {
                        if (utDropCells.size() > nSector) {
                            throw std::runtime_error("ut_drop_cells contains more entries (" + std::to_string(utDropCells.size()) +
                                                     ") than total cells (" + std::to_string(nSector) + ")");
                        }
                        for (std::size_t i = 0; i < utDropCells.size(); ++i) {
                            appendCid(utDropCells[i].as<std::uint32_t>());
                        }
                    } else {
                        throw std::runtime_error("ut_drop_cells must be null, a single number, or a sequence");
                    }
                }
                system_config.optional_pl_ind = sl["optional_pl_ind"].as<std::uint8_t>();
                system_config.o2i_building_penetr_loss_ind = sl["o2i_building_penetr_loss_ind"].as<std::uint8_t>();
                if (sl["o2i_car_penetr_loss_ind"]) {
                    system_config.o2i_car_penetr_loss_ind = sl["o2i_car_penetr_loss_ind"].as<std::uint8_t>();
                }
                if (sl["allow_model_extrapolation"]) {
                    system_config.allow_model_extrapolation = sl["allow_model_extrapolation"].as<std::uint8_t>();
                }
                system_config.enable_near_field_effect = sl["enable_near_field_effect"].as<std::uint8_t>();
                system_config.enable_non_stationarity = sl["enable_non_stationarity"].as<std::uint8_t>();
                system_config.force_los_prob[0] = sl["force_los_prob"][0].as<float>();
                system_config.force_los_prob[1] = sl["force_los_prob"][1].as<float>();
                system_config.force_indoor_ratio = sl["force_indoor_ratio"].as<float>();
                system_config.force_ut_speed[0] = sl["force_ut_speed"][0].as<float>();
                system_config.force_ut_speed[1] = sl["force_ut_speed"][1].as<float>();
                system_config.disable_pl_shadowing = sl["disable_pl_shadowing"].as<std::uint8_t>();
                system_config.disable_small_scale_fading = sl["disable_small_scale_fading"].as<std::uint8_t>();
                system_config.enable_per_tti_lsp = sl["enable_per_tti_lsp"].as<std::uint8_t>();
                system_config.enable_propagation_delay = sl["enable_propagation_delay"].as<uint8_t>();
                const auto spatialConsistencyLevel = sl["spatial_consistency_level"]
                    ? sl["spatial_consistency_level"].as<int>() : 2;
                if (spatialConsistencyLevel < 0 || spatialConsistencyLevel > 2) {
                    throw std::runtime_error("spatial_consistency_level must be 0, 1, or 2");
                }
                system_config.spatial_consistency_level = static_cast<uint8_t>(spatialConsistencyLevel);
                const auto fftMemoryBudget = sl["crn_fft_memory_budget_gib"]
                    ? sl["crn_fft_memory_budget_gib"].as<int>() : 32;
                if (fftMemoryBudget < 1 || fftMemoryBudget > 65535) {
                    throw std::runtime_error("crn_fft_memory_budget_gib must be in [1, 65535]");
                }
                system_config.crn_fft_memory_budget_gib = static_cast<uint16_t>(fftMemoryBudget);
                const auto read_wraparound_flag = [&sl](const char* key) -> uint8_t {
                    if (!sl[key]) {
                        return 0;
                    }
                    const auto value{sl[key].as<uint32_t>()};
                    if (value > 1) {
                        throw std::runtime_error(
                            std::string(key) + " must be 0 (disabled) or 1 (enabled)");
                    }
                    return static_cast<uint8_t>(value);
                };
                system_config.enable_ue_mobility_wraparound =
                    read_wraparound_flag("enable_ue_mobility_wraparound");

                // ISAC Configuration (optional, defaults to communication-only mode)
                if (sl["isac_type"]) {
                    system_config.isac_type = sl["isac_type"].as<std::uint8_t>();
                }
                const int isacAllocationMode = sl["isac_allocation_mode"] ? sl["isac_allocation_mode"].as<int>() : 0;
                if (isacAllocationMode < 0 || isacAllocationMode > 1) {
                    throw std::runtime_error("isac_allocation_mode must be 0 (adaptive) or 1 (preallocated)");
                }
                system_config.isac_allocation_mode = static_cast<uint8_t>(isacAllocationMode);
                if (sl["n_st"]) {
                    system_config.n_st = sl["n_st"].as<std::uint32_t>();
                }
                system_config.enable_st_mobility_wraparound =
                    read_wraparound_flag("enable_st_mobility_wraparound");
                if (sl["st_target_type"]) {
                    const std::uint8_t target_type_raw = sl["st_target_type"].as<std::uint8_t>();
                    constexpr std::uint8_t max_target_type =
                        static_cast<std::uint8_t>(SensingTargetType::HAZARD);
                    if (target_type_raw > max_target_type) {
                        throw std::runtime_error(
                            "Invalid st_target_type value " + std::to_string(target_type_raw) +
                            ". Valid range is [0, " + std::to_string(max_target_type) + "].");
                    }
                    system_config.st_target_type = static_cast<SensingTargetType>(target_type_raw);
                }
                if (sl["st_rcs_model"]) {
                    system_config.st_rcs_model = sl["st_rcs_model"].as<std::uint8_t>();
                }
                if (sl["st_horizontal_speed"]) {
                    const YAML::Node& speedNode = sl["st_horizontal_speed"];
                    if (speedNode.IsSequence()) {
                        if (speedNode.size() != 2) {
                            throw std::runtime_error("st_horizontal_speed must have exactly 2 elements: [min, max]");
                        }
                        system_config.st_horizontal_speed[0] = speedNode[0].as<float>();
                        system_config.st_horizontal_speed[1] = speedNode[1].as<float>();
                    } else {
                        // Backward compatible: scalar means fixed speed
                        const float v = speedNode.as<float>();
                        system_config.st_horizontal_speed[0] = v;
                        system_config.st_horizontal_speed[1] = v;
                    }
                }
                if (sl["st_vertical_velocity"]) {
                    system_config.st_vertical_velocity = sl["st_vertical_velocity"].as<float>();
                }
                if (sl["st_min_dist_from_tx_rx"]) {
                    system_config.st_min_dist_from_tx_rx = sl["st_min_dist_from_tx_rx"].as<float>();
                }
                if (sl["st_minimum_distance"]) {
                    system_config.st_minimum_distance = sl["st_minimum_distance"].as<float>();
                }
                if (sl["st_size_ind"]) {
                    system_config.st_size_ind = sl["st_size_ind"].as<std::uint8_t>();
                }
                if (sl["st_distribution_option"]) {
                    auto dist_opt = sl["st_distribution_option"].as<std::vector<int>>();
                    if (dist_opt.size() < 2) {
                        throw std::runtime_error(
                            "st_distribution_option must contain at least 2 elements, but got " +
                            std::to_string(dist_opt.size()));
                    }
                    system_config.st_distribution_option[0] = static_cast<std::uint8_t>(dist_opt[0]);
                    system_config.st_distribution_option[1] = static_cast<std::uint8_t>(dist_opt[1]);
                }
                // ST height range for vertical Option B
                // New key: st_height: [min, max] (or scalar for fixed height)
                // Legacy key supported: st_fixed_height
                auto parse_height_range = [&](const YAML::Node& heightNode) {
                    if (heightNode.IsSequence()) {
                        if (heightNode.size() != 2) {
                            throw std::runtime_error("st_height must have exactly 2 elements: [min, max]");
                        }
                        system_config.st_height[0] = heightNode[0].as<float>();
                        system_config.st_height[1] = heightNode[1].as<float>();
                    } else {
                        const float h = heightNode.as<float>();
                        system_config.st_height[0] = h;
                        system_config.st_height[1] = h;
                    }
                };
                if (sl["st_height"]) {
                    parse_height_range(sl["st_height"]);
                } else if (sl["st_fixed_height"]) {
                    // Backward compatible: old name
                    parse_height_range(sl["st_fixed_height"]);
                }
                if (sl["st_drop_radius"]) {
                    system_config.st_drop_radius = sl["st_drop_radius"].as<float>();
                }
                if (sl["st_override_k_db"]) {
                    const auto& node = sl["st_override_k_db"];
                    if (node.IsNull()) {
                        system_config.st_override_k_db = std::numeric_limits<float>::quiet_NaN();
                    } else {
                        system_config.st_override_k_db = node.as<float>();
                    }
                }
                if (sl["path_drop_threshold_db"]) {
                    system_config.path_drop_threshold_db = sl["path_drop_threshold_db"].as<float>();
                }
                if (sl["isac_disable_background"]) {
                    system_config.isac_disable_background = sl["isac_disable_background"].as<std::uint8_t>();
                }
                if (sl["isac_disable_target"]) {
                    system_config.isac_disable_target = sl["isac_disable_target"].as<std::uint8_t>();
                }
                
                // Aerial UE Configuration (optional)
                if (sl["aerial_ue_fast_fading_alt"]) {
                    system_config.aerial_ue_fast_fading_alt = sl["aerial_ue_fast_fading_alt"].as<std::uint8_t>();
                }
                if (sl["aerial_ue_height_min"]) {
                    system_config.aerial_ue_height_min = sl["aerial_ue_height_min"].as<float>();
                }
                if (sl["aerial_ue_height_max"]) {
                    system_config.aerial_ue_height_max = sl["aerial_ue_height_max"].as<float>();
                }
            }

            // Read Link Level Configuration
            if (config["link_level"]) {
                const YAML::Node& ll = config["link_level"];
                link_config.fast_fading_type = ll["fast_fading_type"].as<int>();
                std::string delay_str = ll["delay_profile"].as<std::string>();
                link_config.delay_profile = delay_str.empty() ? 'A' : delay_str[0];
                link_config.delay_spread = ll["delay_spread"].as<float>();
                link_config.velocity[0] = ll["velocity"][0].as<float>();
                link_config.velocity[1] = ll["velocity"][1].as<float>();
                link_config.velocity[2] = ll["velocity"][2].as<float>();
                link_config.num_ray = ll["num_ray"].as<int>();
                if (ll["use_simplified_pdp"]) {
                    link_config.use_simplified_pdp = ll["use_simplified_pdp"].as<bool>();
                }
                if (ll["k_factor_db"] && !ll["k_factor_db"].IsNull()) {
                    link_config.k_factor_db = ll["k_factor_db"].as<float>();
                } else {
                    // Missing/null selects table powers, including when reusing a config.
                    link_config.k_factor_db.reset();
                }
                if (ll["fractional_delays"]) {
                    link_config.fractional_delays = ll["fractional_delays"].as<bool>();
                }
                link_config.cfo_hz = ll["cfo_hz"].as<float>();
                link_config.delay = ll["delay"].as<float>();
            }

            // Read Simulation Configuration
            if (config["simulation"]) {
                const YAML::Node& tc = config["simulation"];
                sim_config.link_sim_ind = tc["link_sim_ind"].as<int>();
                sim_config.center_freq_hz = tc["center_freq_hz"].as<float>();
                sim_config.bandwidth_hz = tc["bandwidth_hz"].as<float>();
                sim_config.sc_spacing_hz = tc["sc_spacing_hz"].as<float>();
                sim_config.fft_size = tc["fft_size"].as<int>();
                sim_config.n_prb = tc["n_prb"].as<int>();
                sim_config.n_prbg = tc["n_prbg"].as<int>();
                sim_config.n_snapshot_per_slot = tc["n_snapshot_per_slot"].as<int>();
                sim_config.run_mode = tc["run_mode"].as<int>();
                sim_config.internal_memory_mode = tc["internal_memory_mode"].as<int>();
                sim_config.freq_convert_type = tc["freq_convert_type"].as<int>();
                sim_config.sc_sampling = tc["sc_sampling"].as<int>();
                sim_config.proc_sig_freq = tc["proc_sig_freq"].as<int>();
                sim_config.optional_cfr_dim = tc["optional_cfr_dim"].as<int>();
                sim_config.cpu_only_mode = tc["cpu_only_mode"].as<int>();
                if (tc["h5_dump_level"]) {
                    sim_config.h5_dump_level = tc["h5_dump_level"].as<int>();
                }
            }

            // Read Antenna Panel Configurations
            if (config["antenna_panels"]) {
                const YAML::Node& ap = config["antenna_panels"];
                external_config.ant_panel_config.clear();

                // Read panel_0 (BS panel)
                if (ap["panel_0"]) {
                    AntPanelConfig panel_0;
                    const YAML::Node& p0 = ap["panel_0"];
                    panel_0.nAnt = readUint16(p0["n_ant"], "panel_0.n_ant");
                    panel_0.antModel = p0["ant_model"].as<int>();
                    
                    // Read ant_size array
                    const YAML::Node& ant_size = p0["ant_size"];
                    if (ant_size.size() != 5) {
                        throw std::runtime_error("ant_size must have exactly 5 elements");
                    }
                    for (int i = 0; i < 5; ++i) {
                        panel_0.antSize[i] = readUint16(
                            ant_size[i], "panel_0.ant_size[" + std::to_string(i) + "]");
                    }
                    
                    // Sanity check: verify nAnt equals product of antSize elements
                    const uint16_t antSizeProduct = checkedAntennaElementCount(panel_0.antSize);
                    if (panel_0.nAnt != antSizeProduct) {
                        throw std::runtime_error("panel_0.nAnt (" + std::to_string(panel_0.nAnt) + 
                                                ") does not match product of antSize elements (" + 
                                                std::to_string(antSizeProduct) + ")");
                    }
                    
                    // Read ant_spacing array
                    const YAML::Node& ant_spacing = p0["ant_spacing"];
                    if (ant_spacing.size() != 4) {
                        throw std::runtime_error("ant_spacing must have exactly 4 elements");
                    }
                    for (int i = 0; i < 4; ++i) {
                        panel_0.antSpacing[i] = ant_spacing[i].as<float>();
                    }

                    // Read ant_theta array
                    const YAML::Node& ant_theta = p0["ant_theta"];
                    if (panel_0.antModel == 2) {
                        if (ant_theta.size() != 181) {
                            throw std::runtime_error("ant_theta must have exactly 181 elements when ant_model=2");
                        }
                        for (int i = 0; i < 181; ++i) {
                            panel_0.antTheta[i] = ant_theta[i].as<float>();
                        }
                    }

                    // Read ant_phi array
                    const YAML::Node& ant_phi = p0["ant_phi"];
                    if (panel_0.antModel == 2) {
                        if (ant_phi.size() != 360) {
                            throw std::runtime_error("ant_phi must have exactly 360 elements when ant_model=2");
                        }
                        for (int i = 0; i < 360; ++i) {
                            panel_0.antPhi[i] = ant_phi[i].as<float>();
                        }
                    }
                    
                    // Read ant_polar_angles array
                    const YAML::Node& ant_polar_angles = p0["ant_polar_angles"];
                    if (ant_polar_angles.size() != 2) {
                        throw std::runtime_error("ant_polar_angles must have exactly 2 elements");
                    }
                    for (int i = 0; i < 2; ++i) {
                        panel_0.antPolarAngles[i] = ant_polar_angles[i].as<float>();
                    }

                    parsePanelOptions(p0, panel_0, "panel_0");
                    
                    external_config.ant_panel_config.push_back(panel_0);
                }

                // Read panel_1 (UE panel)
                if (ap["panel_1"]) {
                    AntPanelConfig panel_1;
                    const YAML::Node& p1 = ap["panel_1"];
                    panel_1.nAnt = readUint16(p1["n_ant"], "panel_1.n_ant");
                    panel_1.antModel = p1["ant_model"].as<int>();
                    
                    // Read ant_size array
                    const YAML::Node& ant_size = p1["ant_size"];
                    if (ant_size.size() != 5) {
                        throw std::runtime_error("ant_size must have exactly 5 elements");
                    }
                    for (int i = 0; i < 5; ++i) {
                        panel_1.antSize[i] = readUint16(
                            ant_size[i], "panel_1.ant_size[" + std::to_string(i) + "]");
                    }
                    
                    // Sanity check: verify nAnt equals product of antSize elements
                    const uint16_t antSizeProduct = checkedAntennaElementCount(panel_1.antSize);
                    if (panel_1.nAnt != antSizeProduct) {
                        throw std::runtime_error("panel_1.nAnt (" + std::to_string(panel_1.nAnt) + 
                                                ") does not match product of antSize elements (" + 
                                                std::to_string(antSizeProduct) + ")");
                    }
                    
                    // Read ant_spacing array
                    const YAML::Node& ant_spacing = p1["ant_spacing"];
                    if (ant_spacing.size() != 4) {
                        throw std::runtime_error("ant_spacing must have exactly 4 elements");
                    }
                    for (int i = 0; i < 4; ++i) {
                        panel_1.antSpacing[i] = ant_spacing[i].as<float>();
                    }

                    // Read ant_theta array
                    const YAML::Node& ant_theta = p1["ant_theta"];
                    if (panel_1.antModel == 2) {
                        if (ant_theta.size() != 180) {
                            throw std::runtime_error("ant_theta must have exactly 180 elements when ant_model=2");
                        }
                        for (int i = 0; i < 180; ++i) {
                            panel_1.antTheta[i] = ant_theta[i].as<float>();
                        }
                    }

                    // Read ant_phi array
                    const YAML::Node& ant_phi = p1["ant_phi"];
                    if (panel_1.antModel == 2) {
                        if (ant_phi.size() != 360) {
                            throw std::runtime_error("ant_phi must have exactly 360 elements when ant_model=2");
                        }
                        for (int i = 0; i < 360; ++i) {
                            panel_1.antPhi[i] = ant_phi[i].as<float>();
                        }
                    }
                    
                    // Read ant_polar_angles array
                    const YAML::Node& ant_polar_angles = p1["ant_polar_angles"];
                    if (ant_polar_angles.size() != 2) {
                        throw std::runtime_error("ant_polar_angles must have exactly 2 elements");
                    }
                    for (int i = 0; i < 2; ++i) {
                        panel_1.antPolarAngles[i] = ant_polar_angles[i].as<float>();
                    }

                    parsePanelOptions(p1, panel_1, "panel_1");
                    
                    external_config.ant_panel_config.push_back(panel_1);
                }
            }

            // Read UT Configurations (optional)
            if (config["external_config"] && config["external_config"]["ut_config"]) {
                const YAML::Node& ut_configs = config["external_config"]["ut_config"];
                external_config.ut_config.clear();
                
                // Support both array format and individual UT format
                if (ut_configs.IsSequence()) {
                    // Array format: ut_config: [ut1, ut2, ...]
                    for (const auto& ut_node : ut_configs) {
                        UtParamCfg ut_param;
                        
                        if (ut_node["uid"]) ut_param.uid = ut_node["uid"].as<uint32_t>();
                        if (ut_node["outdoor_ind"]) ut_param.outdoor_ind = ut_node["outdoor_ind"].as<uint8_t>();
                        if (ut_node["ant_panel_idx"]) ut_param.antPanelIdx = ut_node["ant_panel_idx"].as<uint32_t>();
                        
                        // Read location
                        if (ut_node["loc"]) {
                            const YAML::Node& loc = ut_node["loc"];
                            if (loc.size() >= 3) {
                                ut_param.loc.x = loc[0].as<float>();
                                ut_param.loc.y = loc[1].as<float>();
                                ut_param.loc.z = loc[2].as<float>();
                            }
                        }
                        
                        // Read antenna panel orientation
                        if (ut_node["ant_panel_orientation"]) {
                            const YAML::Node& orientation = ut_node["ant_panel_orientation"];
                            if (orientation.size() >= 3) {
                                ut_param.antPanelOrientation[0] = orientation[0].as<float>();
                                ut_param.antPanelOrientation[1] = orientation[1].as<float>();
                                ut_param.antPanelOrientation[2] = orientation[2].as<float>();
                            }
                        }
                        
                        // Read velocity
                        if (ut_node["velocity"]) {
                            const YAML::Node& velocity = ut_node["velocity"];
                            if (velocity.size() >= 3) {
                                ut_param.velocity[0] = velocity[0].as<float>();
                                ut_param.velocity[1] = velocity[1].as<float>();
                                ut_param.velocity[2] = velocity[2].as<float>();
                            }
                        }
                        
                        external_config.ut_config.push_back(ut_param);
                    }
                } else {
                    // Individual UT format: ut_config: { ut_1: {...}, ut_2: {...} }
                    for (const auto& ut_pair : ut_configs) {
                        const YAML::Node& ut_node = ut_pair.second;
                        UtParamCfg ut_param;
                        
                        if (ut_node["uid"]) ut_param.uid = ut_node["uid"].as<uint32_t>();
                        if (ut_node["outdoor_ind"]) ut_param.outdoor_ind = ut_node["outdoor_ind"].as<uint8_t>();
                        if (ut_node["ant_panel_idx"]) ut_param.antPanelIdx = ut_node["ant_panel_idx"].as<uint32_t>();
                        
                        // Read location
                        if (ut_node["loc"]) {
                            const YAML::Node& loc = ut_node["loc"];
                            if (loc.size() >= 3) {
                                ut_param.loc.x = loc[0].as<float>();
                                ut_param.loc.y = loc[1].as<float>();
                                ut_param.loc.z = loc[2].as<float>();
                            }
                        }
                        
                        // Read antenna panel orientation
                        if (ut_node["ant_panel_orientation"]) {
                            const YAML::Node& orientation = ut_node["ant_panel_orientation"];
                            if (orientation.size() >= 3) {
                                ut_param.antPanelOrientation[0] = orientation[0].as<float>();
                                ut_param.antPanelOrientation[1] = orientation[1].as<float>();
                                ut_param.antPanelOrientation[2] = orientation[2].as<float>();
                            }
                        }
                        
                        // Read velocity
                        if (ut_node["velocity"]) {
                            const YAML::Node& velocity = ut_node["velocity"];
                            if (velocity.size() >= 3) {
                                ut_param.velocity[0] = velocity[0].as<float>();
                                ut_param.velocity[1] = velocity[1].as<float>();
                                ut_param.velocity[2] = velocity[2].as<float>();
                            }
                        }
                        
                        external_config.ut_config.push_back(ut_param);
                    }
                }
            }

            // Read Cell Configurations (optional)
            if (config["external_config"] && config["external_config"]["cell_config"]) {
                const YAML::Node& cell_configs = config["external_config"]["cell_config"];
                external_config.cell_config.clear();
                
                // Support both array format and individual cell format
                if (cell_configs.IsSequence()) {
                    // Array format: cell_config: [cell1, cell2, ...]
                    for (const auto& cell_node : cell_configs) {
                        CellParam cell_param;
                        
                        if (cell_node["cid"]) cell_param.cid = cell_node["cid"].as<uint32_t>();
                        if (cell_node["site_id"]) cell_param.siteId = cell_node["site_id"].as<uint32_t>();
                        if (cell_node["ant_panel_idx"]) cell_param.antPanelIdx = cell_node["ant_panel_idx"].as<uint32_t>();
                        
                        // Read location
                        if (cell_node["loc"]) {
                            const YAML::Node& loc = cell_node["loc"];
                            if (loc.size() >= 3) {
                                cell_param.loc.x = loc[0].as<float>();
                                cell_param.loc.y = loc[1].as<float>();
                                cell_param.loc.z = loc[2].as<float>();
                            }
                        }
                        
                        // Read antenna panel orientation
                        if (cell_node["ant_panel_orientation"]) {
                            const YAML::Node& orientation = cell_node["ant_panel_orientation"];
                            if (orientation.size() >= 3) {
                                cell_param.antPanelOrientation[0] = orientation[0].as<float>();
                                cell_param.antPanelOrientation[1] = orientation[1].as<float>();
                                cell_param.antPanelOrientation[2] = orientation[2].as<float>();
                            }
                        }
                        
                        external_config.cell_config.push_back(cell_param);
                    }
                } else {
                    // Individual cell format: cell_config: { cell_1: {...}, cell_2: {...} }
                    for (const auto& cell_pair : cell_configs) {
                        const YAML::Node& cell_node = cell_pair.second;
                        CellParam cell_param;
                        
                        if (cell_node["cid"]) cell_param.cid = cell_node["cid"].as<uint32_t>();
                        if (cell_node["site_id"]) cell_param.siteId = cell_node["site_id"].as<uint32_t>();
                        if (cell_node["ant_panel_idx"]) cell_param.antPanelIdx = cell_node["ant_panel_idx"].as<uint32_t>();
                        
                        // Read location
                        if (cell_node["loc"]) {
                            const YAML::Node& loc = cell_node["loc"];
                            if (loc.size() >= 3) {
                                cell_param.loc.x = loc[0].as<float>();
                                cell_param.loc.y = loc[1].as<float>();
                                cell_param.loc.z = loc[2].as<float>();
                            }
                        }
                        
                        // Read antenna panel orientation
                        if (cell_node["ant_panel_orientation"]) {
                            const YAML::Node& orientation = cell_node["ant_panel_orientation"];
                            if (orientation.size() >= 3) {
                                cell_param.antPanelOrientation[0] = orientation[0].as<float>();
                                cell_param.antPanelOrientation[1] = orientation[1].as<float>();
                                cell_param.antPanelOrientation[2] = orientation[2].as<float>();
                            }
                        }
                        
                        external_config.cell_config.push_back(cell_param);
                    }
                }
            }
        }
        catch (const YAML::Exception& e) {
            throw std::runtime_error("Error parsing YAML file: " + std::string(e.what()));
        }
    }
};

#endif // CONFIG_READER_HPP
