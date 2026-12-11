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

#ifndef AERIAL_FH_DOCA_FLOW_ECPRI_FLEX_HPP__
#define AERIAL_FH_DOCA_FLOW_ECPRI_FLEX_HPP__

struct doca_dev;
struct doca_flow_definitions;

namespace aerial_fh {

// Returns true when DOCA Custom Header + definitions were created successfully
// during doca_flow_obj_init_once(). Per-device parse-graph binding may still fail
// (e.g. PROG_PARSE_GRAPH not enabled); see doca_flow_ecpri_flex_bind_device().
bool doca_flow_ecpri_flex_is_configured();

// Returns true when the parse graph is bound on this doca_dev and per-eAxC match
// fields can be programmed in flow rules.
bool doca_flow_ecpri_flex_is_active_on_device(struct doca_dev *ddev);

// Build the global eCPRI custom header + register match-field definitions.
// Must be called before doca_flow_init(); returns nullptr on failure.
struct doca_flow_definitions *doca_flow_ecpri_flex_create_definitions();

// Bind the eCPRI parse graph to a doca_dev. Idempotent per device.
void doca_flow_ecpri_flex_bind_device(struct doca_dev *ddev);

// Tear down global custom-header / definitions objects (process exit).
void doca_flow_ecpri_flex_destroy();

} // namespace aerial_fh

#endif // AERIAL_FH_DOCA_FLOW_ECPRI_FLEX_HPP__
