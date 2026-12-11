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

#ifndef TESTBENCH_PREPARATION_HPP_INCLUDED
#define TESTBENCH_PREPARATION_HPP_INCLUDED

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

/** Shared preparation intent and observations, independent of CUDA and worker transport. */
namespace setup_replay {
/** Public setup levels normalized once before preparation. */
enum class SetupPolicy { Reuse = 0, Restore = 1, Full = 2 };

[[nodiscard]] inline SetupPolicy normalize_setup_policy(int level) {
    switch (level) {
    case 0: return SetupPolicy::Reuse;
    case 1: return SetupPolicy::Restore;
    case 2: return SetupPolicy::Full;
    default: throw std::invalid_argument("Setup level must be 0, 1, or 2");
    }
}
[[nodiscard]] inline SetupPolicy normalize_setup_policy(std::optional<int> explicit_level, bool setup_once) {
    return explicit_level ? normalize_setup_policy(*explicit_level)
                          : (setup_once ? SetupPolicy::Reuse : SetupPolicy::Restore);
}

/** Select input files and policy. Owners copy optional per-slot run flags. */
struct PreparationRequest final {
    std::vector<std::string> files;
    SetupPolicy policy = SetupPolicy::Full;
    std::vector<uint8_t> slot_run_flags;
};

/** Logical preparation observations; these are not allocator or API call counters. */
struct PreparationResult final {
    bool resources_changed = false;
    bool bindings_changed = false;
    bool reusable = false;
    uint64_t dataset_loads{};
    uint64_t pipeline_setups{};
    uint64_t buffer_restores{};
    [[nodiscard]] bool warmup_required() const {
        return resources_changed || bindings_changed || !reusable;
    }
};
} // namespace setup_replay

#endif
