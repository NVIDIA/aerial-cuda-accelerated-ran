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

#ifndef AERIAL_FH_DOCA_RX_FLOW_RULE_HPP__
#define AERIAL_FH_DOCA_RX_FLOW_RULE_HPP__

#include "dpdk.hpp"             // IRxFlowRule base
#include "doca_flow_obj.hpp"    // DocaFlowRule

namespace aerial_fh {

// DOCA Flow analogue of RxFlowRule. Holds a DocaFlowRule which owns its
// pipe+entry and tears them down on destruction. Stored in the same
// rx_flow_rules_ container as legacy rte_flow rules via IRxFlowRule.
class DocaRxFlowRule : public IRxFlowRule {
public:
    /**
     * Construct a DOCA-flow-backed RX rule owner.
     * `@param`[in] rule Ownership of the DOCA Flow rule handle.
     */
     explicit DocaRxFlowRule(DocaFlowRuleUnique rule) : rule_{std::move(rule)} {}
    /**
     * Destroy the wrapped DOCA Flow rule handle.
     */
    ~DocaRxFlowRule() override = default;

private:
    DocaFlowRuleUnique rule_;
};

} // namespace aerial_fh

#endif // AERIAL_FH_DOCA_RX_FLOW_RULE_HPP__
