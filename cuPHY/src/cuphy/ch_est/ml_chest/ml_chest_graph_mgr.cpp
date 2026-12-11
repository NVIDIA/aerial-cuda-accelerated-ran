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

#include "ml_chest_graph_mgr.hpp"

#include <limits>
#include <stdexcept>
#include <tuple>

#include "cuphy.hpp"
#include "cuphy_utils.hpp"

namespace ch_est {

namespace {

// Initialization only: reject node types whose enablement cannot be toggled
// by cuGraphNodeSetEnabled, recursing into nested child graphs.
void validatePlanGraph(const CUgraph graph)
{
    std::size_t nodeCount{};
    CU_CHECK_EXCEPTION(cuGraphGetNodes(graph, nullptr, &nodeCount));
    std::vector<CUgraphNode> nodes(nodeCount);
    CU_CHECK_EXCEPTION(cuGraphGetNodes(graph, nodes.data(), &nodeCount));
    for (const CUgraphNode node : nodes) {
        CUgraphNodeType type{};
        CU_CHECK_EXCEPTION(cuGraphNodeGetType(node, &type));
        switch (type) {
        case CU_GRAPH_NODE_TYPE_KERNEL:
        case CU_GRAPH_NODE_TYPE_EMPTY:
            break;
        case CU_GRAPH_NODE_TYPE_GRAPH: {
            CUgraph childGraph{};
            CU_CHECK_EXCEPTION(cuGraphChildGraphNodeGetGraph(node, &childGraph));
            validatePlanGraph(childGraph);
            break;
        }
        default:
            throw std::invalid_argument(
                "ML-based ChEst plan graphs support only kernel, child graph, and empty nodes");
        }
    }
}

// Initialization only: collect the kernel nodes of a child graph node's
// embedded copy, recursively. cuGraphNodeSetEnabled accepts these handles for
// an executable instantiated from the parent; empty nodes need no toggle.
void collectKernelNodes(const CUgraph graph, std::vector<CUgraphNode>& kernels)
{
    std::size_t nodeCount{};
    CU_CHECK_EXCEPTION(cuGraphGetNodes(graph, nullptr, &nodeCount));
    std::vector<CUgraphNode> nodes(nodeCount);
    CU_CHECK_EXCEPTION(cuGraphGetNodes(graph, nodes.data(), &nodeCount));
    for (const CUgraphNode node : nodes) {
        CUgraphNodeType type{};
        CU_CHECK_EXCEPTION(cuGraphNodeGetType(node, &type));
        if (type == CU_GRAPH_NODE_TYPE_KERNEL) {
            kernels.push_back(node);
        } else if (type == CU_GRAPH_NODE_TYPE_GRAPH) {
            CUgraph childGraph{};
            CU_CHECK_EXCEPTION(cuGraphChildGraphNodeGetGraph(node, &childGraph));
            collectKernelNodes(childGraph, kernels);
        }
    }
}

} // namespace

MlBasedChestGraphNodes::MlBasedChestGraphNodes(
    const gsl_lite::span<cuphyPuschRxChEstLaunchCfgs_t> chEstLaunchCfgs,
    const std::size_t nMaxChEstHetCfgs,
    const std::array<CUgraph, MLBASED_MODEL_PLAN_COUNT>& planGraphs) :
    m_chEstLaunchCfgs(chEstLaunchCfgs),
    m_nMaxChEstHetCfgs(nMaxChEstHetCfgs),
    m_chEstNodesEnabled(CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST,
                        std::vector<uint8_t>(nMaxChEstHetCfgs,
                                             std::numeric_limits<uint8_t>::max())),
    m_mmseNodesEnabled(CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST,
                       std::vector<uint8_t>(nMaxChEstHetCfgs,
                                            std::numeric_limits<uint8_t>::max())),
    m_planGraphs(planGraphs)
{
    if (nMaxChEstHetCfgs == 0 || nMaxChEstHetCfgs > CUPHY_PUSCH_RX_CH_EST_ALL_ALGS_N_MAX_HET_CFGS
        || (chEstLaunchCfgs.size() != CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST && chEstLaunchCfgs.size() != 1)) {
        throw std::invalid_argument("ML-based ChEst graph manager requires launch capacity");
    }
    if (chEstLaunchCfgs.size() == 1) {
        m_fullSlotPreLaunchIdx = 0; // Early HARQ always uses the first-occasion pre-kernel.
    }
    for (const CUgraph graph : m_planGraphs) {
        if (graph == nullptr) {
            throw std::invalid_argument("ML-based ChEst graph manager requires four captured plan graphs");
        }
        validatePlanGraph(graph);
    }
    m_secondaryNodesEnabled.fill(std::numeric_limits<uint8_t>::max());
}

void MlBasedChestGraphNodes::init()
{
    m_fullSlotRoute = MlBasedFullSlotRoute::mlOnly;
    for (auto& launchCfg : m_chEstLaunchCfgs) {
        launchCfg.nCfgs = 0;
    }
}

void MlBasedChestGraphNodes::addKernelNodeToGraph(
    const CUgraph graph,
    std::vector<CUgraphNode>& currNodeDeps,
    std::vector<CUgraphNode>& nextNodeDeps,
    CUDA_KERNEL_NODE_PARAMS& nodeParams)
{
    // One node bank runs either the full-slot fused pre-kernel or the remainder
    // after sub-slot processing, as selected by the kernel builder during setup.
    addKernelImpl(
        m_chEstNodes[0], m_nMaxChEstHetCfgs, graph, currNodeDeps, nextNodeDeps, nodeParams);

    currNodeDeps = nextNodeDeps;
    nextNodeDeps.clear();
    addSecondaryKernelNodeToGraph(graph, currNodeDeps, nextNodeDeps, nodeParams);
}

void MlBasedChestGraphNodes::addSecondaryKernelNodeToGraph(
    const CUgraph graph,
    std::vector<CUgraphNode>& currNodeDeps,
    std::vector<CUgraphNode>& nextNodeDeps,
    CUDA_KERNEL_NODE_PARAMS& nodeParams)
{
    // MMSE writes all groups on fallback slots. Join every MMSE configuration
    // before any ML branch so the ML-admitted groups' final estimates win.
    if (m_chEstLaunchCfgs.size() == 1) {
        // Later LS planes are not ready during Early HARQ.
        addKernelImpl(m_mmseNodes[0], m_nMaxChEstHetCfgs, graph, currNodeDeps, nextNodeDeps, nodeParams);
    } else {
        addChestKernelImpl(m_mmseNodes, m_nMaxChEstHetCfgs, graph, currNodeDeps, nextNodeDeps, nodeParams);
    }
    currNodeDeps = nextNodeDeps;
    nextNodeDeps.clear();
    // Fork after MMSE. Each child owns non-overlapping mutable model
    // state, so CUDA may schedule the four branches concurrently.
    for (std::size_t plan = 0; plan < m_planGraphs.size(); ++plan) {
        CU_CHECK_EXCEPTION(cuGraphAddChildGraphNode(&m_secondaryNodes[plan],
                                                    graph,
                                                    currNodeDeps.data(),
                                                    currNodeDeps.size(),
                                                    m_planGraphs[plan]));
        // Per-slot enablement toggles the embedded copy's kernel nodes in place.
        CUgraph embedded{};
        CU_CHECK_EXCEPTION(cuGraphChildGraphNodeGetGraph(m_secondaryNodes[plan], &embedded));
        m_planKernelNodes[plan].clear();
        collectKernelNodes(embedded, m_planKernelNodes[plan]);
        m_secondaryNodesEnabled[plan] = std::numeric_limits<uint8_t>::max();
    }
    // Downstream channel processing joins all four plan branches.
    nextNodeDeps.assign(m_secondaryNodes.begin(), m_secondaryNodes.end());
}

void MlBasedChestGraphNodes::setNodeStatus(const ChestCudaUtils::DisableAllNodes disableAllNodes,
                                        const CUgraphExec graphExec)
{
    const bool disableNodes = disableAllNodes == ChestCudaUtils::DisableAllNodes::TRUE;
    gsl_Expects(disableNodes || chEstPreFullSlotLaunchIdxIsValid(m_fullSlotPreLaunchIdx));
    const uint32_t preLaunchIdx = disableNodes ? 0u : m_fullSlotPreLaunchIdx;
    const auto nCfgs = disableNodes ? 0U : m_chEstLaunchCfgs[preLaunchIdx].nCfgs;
    cuphy_utils::setHetCfgNodeStatus(gsl_lite::narrow<int>(nCfgs),
                                     gsl_lite::narrow<int>(m_nMaxChEstHetCfgs),
                                     m_chEstLaunchCfgs[preLaunchIdx].cfgs,
                                     m_chEstNodesEnabled[0],
                                     m_chEstNodes[0],
                                     graphExec);
    setSecondaryNodeStatus(disableAllNodes, graphExec);
}

void MlBasedChestGraphNodes::setSecondaryNodeStatus(
    const ChestCudaUtils::DisableAllNodes disableAllNodes,
    const CUgraphExec graphExec)
{
    const uint8_t enabled = disableAllNodes == ChestCudaUtils::DisableAllNodes::FALSE ? 1U : 0U;
    for (std::size_t instance = 0; instance < m_chEstLaunchCfgs.size(); ++instance) {
        const auto nCfgs = enabled != 0U && m_fullSlotRoute != MlBasedFullSlotRoute::mlOnly
                             ? m_chEstLaunchCfgs[instance].nCfgs : 0U;
        cuphy_utils::setHetCfgNodeStatusSecond(gsl_lite::narrow<int>(nCfgs),
                                               gsl_lite::narrow<int>(m_nMaxChEstHetCfgs),
                                               m_chEstLaunchCfgs[instance].cfgs,
                                               m_mmseNodesEnabled[instance], m_mmseNodes[instance], graphExec);
    }
    // All-MMSE slots bypass the model entirely, just as stream mode skips every
    // empty plan. Disabled kernel nodes keep the fork/join topology and their
    // dependencies; the outer PUSCH device launch stays unchanged. Staging is
    // read through a slot-invariant device pointer, so an unchanged plan state
    // needs no call: per slot at most one cuGraphNodeSetEnabled per plan kernel.
    const uint8_t mlEnabled = enabled != 0U && m_fullSlotRoute != MlBasedFullSlotRoute::mmseOnly ? 1U : 0U;
    for (std::size_t plan = 0; plan < m_secondaryNodes.size(); ++plan) {
        // A plan with no sample this slot is disabled: a captured plan graph costs ~4-16 us of CTA churn
        // even when every entry is inactive.
        const uint8_t planEnabled = mlEnabled != 0U && ((m_activePlanMask >> plan) & 1U) != 0U ? 1U : 0U;
        if (m_secondaryNodesEnabled[plan] != planEnabled) {
            for (const CUgraphNode node : m_planKernelNodes[plan]) {
                CU_CHECK_EXCEPTION(cuGraphNodeSetEnabled(graphExec, node, planEnabled));
            }
            m_secondaryNodesEnabled[plan] = planEnabled;
        }
    }
}

MlBasedChestGraphMgr::MlBasedChestGraphMgr(
    const std::size_t nMaxChEstHetCfgs,
    const std::array<CUgraph, MLBASED_MODEL_PLAN_COUNT>& planGraphs) :
    m_chestNodes({m_chEstLaunchCfgs.data(), m_chEstLaunchCfgs.size()},
                 nMaxChEstHetCfgs,
                 planGraphs)
{
}

} // namespace ch_est
