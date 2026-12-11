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

/**
 * @file ulpi_profile_parse.hpp
 * Reader for the ULPI-A profiles file, and per-cell name resolution onto ulpi_cell_state.
 *
 * Profiles are declared once in the file named by cuphycontroller's ulpi_profiles_filename key.
 * A cell enables ULPI-A by naming one of those profiles in ulpi_profile; omit the key or set
 * ulpi_disabled for legacy PUSCH. Cells carry no overrides: a cell needing different values names
 * a different profile.
 *
 * The reader is a free function in its own translation unit rather than a YamlParser member so that
 * the shipped profile file can be unit tested against gtest and yaml alone. YamlParser::parse_file
 * is not usable from a test: it probes for the configured GPUs and NICs and fails on a machine that
 * does not have them. This is the same split scf_5g_fapi_slot_config_tlv_parser.cpp uses to keep
 * test_scfl2adapter off the heavyweight scf_5g_fapi target.
 */

#ifndef ULPI_PROFILE_PARSE_H
#define ULPI_PROFILE_PARSE_H

#include "ulpi_profile.hpp"

#include <vector>

/**
 * @brief Reads every profile in a ULPI-A profiles file and validates it.
 *
 * Rejection is at startup rather than per slot: a misconfigured group is not detectable on the DU
 * side once traffic is running, because the DU would emit a well-formed ST5 and only the RU's port
 * resolution would be wrong. Every rejection is logged with the profile name and the YAML key at
 * fault before this returns.
 *
 * @param[in]  filename Full path to the profiles file.
 * @param[out] profiles Cleared, then filled with the parsed profiles in file order. Left empty on
 *                      failure.
 * @return Must be checked. 0 when every profile parsed and validated, -1 otherwise.
 */
[[nodiscard]] int parse_ulpi_profiles_file(const char* filename, std::vector<ulpi_profile_config>& profiles);

/**
 * @brief Maps a cell's ulpi_profile YAML value to ulpi_flags and a resolved profile.
 *
 * nullptr or "ulpi_disabled" disables ULPI-A (flags 0, no profile), including when no profiles
 * are loaded. Any other name must match a loaded profile and sets flags 1 with a copy of that
 * profile. Empty string and unknown names fail rather than falling back to the legacy ST1 path.
 *
 * @param[in]  profile_name nullptr if the cell omitted ulpi_profile; otherwise the key's value.
 * @param[in]  profiles     Loaded profiles; unused when the cell is disabled.
 * @param[out] out          Reset, then filled on success. Left disabled on failure.
 * @return Must be checked. 0 on success, -1 otherwise.
 */
[[nodiscard]] int resolve_ulpi_cell_profile(const char* profile_name,
                                            const std::vector<ulpi_profile_config>& profiles,
                                            ulpi_cell_state& out);

#endif // ULPI_PROFILE_PARSE_H
