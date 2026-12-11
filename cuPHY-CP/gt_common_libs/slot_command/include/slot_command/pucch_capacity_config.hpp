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

#ifndef PUCCH_CAPACITY_CONFIG_HPP_INCLUDED_
#define PUCCH_CAPACITY_CONFIG_HPP_INCLUDED_

#include "slot_command/slot_command.hpp"
#include "yaml.hpp"
#include <algorithm>
#include <array>
#include <optional>
#include <string>
#include <utility>
#include <tl/expected.hpp>

namespace slot_command_api
{
// Default aggregate budgets scale with cell count; F0/F3 also cover single-cell peaks.
inline constexpr uint16_t PUCCH_F0_UCI_GRPS_PER_CELL = 10;
inline constexpr uint16_t PUCCH_F1_UCI_GRPS_PER_CELL = 24;
inline constexpr uint16_t PUCCH_F2_UCIS_PER_CELL = 48;
inline constexpr uint16_t PUCCH_F3_UCIS_PER_CELL = 24;
inline constexpr uint16_t PUCCH_F4_UCIS_PER_CELL = 48;
inline constexpr uint16_t PUCCH_F0_MIN_UCI_GRPS = 30;
inline constexpr uint16_t PUCCH_F3_MIN_UCIS = 42;

/**
 * Derive aggregate PUCCH budgets, preserving single-cell TV peaks for F0/F3.
 * Workloads above these budgets require explicit overrides.
 * @param[in] cells Configured processing cell count.
 * @return Capacities clamped to the supported interface limit.
 */
[[nodiscard]] inline pucch_capacity default_pucch_capacity(uint32_t cells) noexcept
{
    const auto scaled = [cells](uint16_t per_cell, uint16_t minimum = 0) {
        const auto total = std::max(uint64_t{per_cell} * cells, uint64_t{minimum});
        return static_cast<uint16_t>(std::min(total, uint64_t{MAX_PUCCH_CONFIGURED_CAPACITY}));
    };
    return {scaled(PUCCH_F0_UCI_GRPS_PER_CELL, PUCCH_F0_MIN_UCI_GRPS),
            scaled(PUCCH_F1_UCI_GRPS_PER_CELL),
            scaled(PUCCH_F2_UCIS_PER_CELL),
            scaled(PUCCH_F3_UCIS_PER_CELL, PUCCH_F3_MIN_UCIS),
            scaled(PUCCH_F4_UCIS_PER_CELL)};
}

// Each present field is an aggregate override; zero explicitly disables a format.
struct pucch_capacity_overrides final
{
    std::optional<uint16_t> f0_uci_grps;
    std::optional<uint16_t> f1_uci_grps;
    std::optional<uint16_t> f2_ucis;
    std::optional<uint16_t> f3_ucis;
    std::optional<uint16_t> f4_ucis;

    [[nodiscard]] pucch_capacity resolve(uint32_t cells) const noexcept
    {
        const auto defaults = default_pucch_capacity(cells);
        return {f0_uci_grps.value_or(defaults.nMaxF0UciGrps),
                f1_uci_grps.value_or(defaults.nMaxF1UciGrps),
                f2_ucis.value_or(defaults.nMaxF2Ucis),
                f3_ucis.value_or(defaults.nMaxF3Ucis),
                f4_ucis.value_or(defaults.nMaxF4Ucis)};
    }
};

/**
 * Read optional aggregate PUCCH capacities without requiring any YAML keys.
 * @param[in] cfg Mapping containing capacity overrides.
 * @return Overrides, or an error identifying an invalid field.
 */
[[nodiscard]] inline tl::expected<pucch_capacity_overrides, std::string>
read_pucch_capacity_overrides(const yaml::node& cfg)
{
    pucch_capacity_overrides overrides;
    using field = std::pair<const char*, std::optional<uint16_t> pucch_capacity_overrides::*>;
    constexpr std::array<field, 5> fields{{
        {"pucch_max_f0_uci_grps", &pucch_capacity_overrides::f0_uci_grps},
        {"pucch_max_f1_uci_grps", &pucch_capacity_overrides::f1_uci_grps},
        {"pucch_max_f2_ucis", &pucch_capacity_overrides::f2_ucis},
        {"pucch_max_f3_ucis", &pucch_capacity_overrides::f3_ucis},
        {"pucch_max_f4_ucis", &pucch_capacity_overrides::f4_ucis},
    }};
    for (const auto& [key, member] : fields)
    {
        try
        {
            if (!cfg.has_key(key)) continue;
            const auto value = cfg[key].as_uint64_checked();
            if (value > MAX_PUCCH_CONFIGURED_CAPACITY)
            {
                return tl::unexpected(std::string(key) + " is outside the PUCCH capacity range or is not an integer");
            }
            overrides.*member = static_cast<uint16_t>(value);
        }
        catch (const std::exception& e)
        {
            return tl::unexpected(std::string(key) + ": " + e.what());
        }
    }
    return overrides;
}
}
#endif
