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

#ifndef CUPHY_ML_CHEST_MODEL_CHAIN_COMMON_HARNESS_H
#define CUPHY_ML_CHEST_MODEL_CHAIN_COMMON_HARNESS_H

// Shared production parameter and error boundary for the chain kernel families.
#include "params_io.h"
#include "entry_activity.h"
#include "cuda_driver.hpp"

#define MLCHEST_CHECK(x) do { ::mlc::check((x), #x); } while (0)

#endif // CUPHY_ML_CHEST_MODEL_CHAIN_COMMON_HARNESS_H
