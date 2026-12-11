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

#pragma once

#include <vector>
#include <memory>

#include "trafficGenerator.hpp"

class TrafficService
{
public:
    TrafficService(TrafficConfig& config, cumac::cumacCellGrpUeStatus* ue_status)
    {
        generator = std::make_unique<TrafficGenerator>(config);
        radio_rsrc.push_back(std::make_unique<RadioResource>(ue_status));
        generator->Attach(radio_rsrc.back().get());
    }
    // gpu_buffer_size: host buffer of the GPU scheduler path; it receives the same traffic as ue_status but is drained separately
    TrafficService(TrafficConfig& config, cumac::cumacCellGrpUeStatus* ue_status, uint32_t* gpu_buffer_size)
    {
        generator = std::make_unique<TrafficGenerator>(config);
        radio_rsrc.push_back(std::make_unique<RadioResource>(ue_status));
        radio_rsrc.push_back(std::make_unique<RadioResource>(gpu_buffer_size));
        for (auto& rsrc : radio_rsrc) {
            generator->Attach(rsrc.get());
        }
    }
    void Update(int step=1)
    {
        generator->Generate(step);
        generator->Send();
    }
    void Seed(int seed)
    {
        generator->Seed(seed);
    }
private:
    std::unique_ptr<TrafficGenerator> generator;
    std::vector<std::unique_ptr<RadioResource>> radio_rsrc;
};
