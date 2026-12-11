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

#ifndef CUPHY_MLBASED_CHEST_GRAPH_MGR_HPP
#define CUPHY_MLBASED_CHEST_GRAPH_MGR_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <cuda.h>
#include <gsl-lite/gsl-lite.hpp>

#include "ch_est/IGraph_mgr.hpp"
#include "ml_chest/ml_chest_model.h"

namespace ch_est {

enum class MlBasedFullSlotRoute { mlOnly, mmseThenMl, mmseOnly };

/** LS, optional MMSE fallback, and ML branches for a full slot or its first occasion. */
class MlBasedChestGraphNodes final : public IChestGraphNodes {
public:
    /** Construct the LS and ML inference graph node state.
     * @param chEstLaunchCfgs All occasion configurations for a full slot, or only
     * configuration zero for Early HARQ. A single configuration fixes the pre index at zero.
     * @param nMaxChEstHetCfgs Maximum number of heterogeneous LS configurations.
     * @param planGraphs Captured ML inference plan graphs; must outlive this object.
     */
    MlBasedChestGraphNodes(gsl_lite::span<cuphyPuschRxChEstLaunchCfgs_t> chEstLaunchCfgs,
                        std::size_t nMaxChEstHetCfgs,
                        const std::array<CUgraph, MLBASED_MODEL_PLAN_COUNT>& planGraphs);

    /** @brief Borrowed graph handles only; nothing to release. */
    ~MlBasedChestGraphNodes() final = default;

    /** @brief Disable copying of borrowed node handles and node-state caches. */
    MlBasedChestGraphNodes(const MlBasedChestGraphNodes&) = delete;
    /** @brief Disable copy assignment of borrowed node handles and node-state caches. */
    MlBasedChestGraphNodes& operator=(const MlBasedChestGraphNodes&) = delete;
    /** @brief Keep borrowed configuration references at a stable address. */
    MlBasedChestGraphNodes(MlBasedChestGraphNodes&&) = delete;
    /** @brief Disable move assignment of borrowed references. */
    MlBasedChestGraphNodes& operator=(MlBasedChestGraphNodes&&) = delete;

    /** Reset the configuration count of each LS launch configuration. */
    void init() final;

    /** Access the active full-slot pre-kernel launch index.
     * @return Mutable reference to the full-slot pre-kernel launch index.
     */
    [[nodiscard]] uint32_t& fullSlotPreLaunchIdx() noexcept { return m_fullSlotPreLaunchIdx; }

    /** Add LS kernel nodes followed by the ML inference plan branches.
     * @param graph Graph receiving the nodes.
     * @param currNodeDeps Input dependencies, updated to the LS kernel nodes.
     * @param nextNodeDeps Output dependencies containing the ML plan branch nodes.
     * @param nodeParams Kernel parameters used to create the LS nodes.
     */
    void addKernelNodeToGraph(CUgraph graph,
                              std::vector<CUgraphNode>& currNodeDeps,
                              std::vector<CUgraphNode>& nextNodeDeps,
                              CUDA_KERNEL_NODE_PARAMS& nodeParams) final;
    /** Add the captured ML inference plans as child graph nodes.
     * @param graph Graph receiving the child nodes.
     * @param currNodeDeps Input dependencies for each ML plan branch.
     * @param nextNodeDeps Output dependencies containing all ML plan branch nodes.
     * @param nodeParams Kernel parameters (unused for child graph nodes).
     */
    void addSecondaryKernelNodeToGraph(CUgraph graph,
                                       std::vector<CUgraphNode>& currNodeDeps,
                                       std::vector<CUgraphNode>& nextNodeDeps,
                                       CUDA_KERNEL_NODE_PARAMS& nodeParams) final;
    /** Update LS node enablement and ML plan parameters for the active launch.
     * @param disableAllNodes Whether to disable all LS nodes and skip ML plan updates.
     * @param graphExec Executable graph to update.
     */
    void setNodeStatus(ChestCudaUtils::DisableAllNodes disableAllNodes,
                       CUgraphExec graphExec) final;
    /** Enable or disable each plan branch's kernel nodes when its state changes.
     * @param disableAllNodes Whether to disable every ML plan branch.
     * @param graphExec Executable graph instantiated from the graph that received the branches.
     * @note Uses only cuGraphNodeSetEnabled; plan graphs and parent topology are unchanged.
     */
    void setSecondaryNodeStatus(ChestCudaUtils::DisableAllNodes disableAllNodes,
                                CUgraphExec graphExec) final;
    /**
     * @brief Select the stored routing policy for the next full-slot node-status update.
     * @param[in] route mlOnly skips conventional full-slot CE2; mmseThenMl enables
     * CE2 before the ML branches; mmseOnly runs CE2 with disabled ML branch kernels.
     * The same policy applies to a first-occasion instance.
     * @note Updates host state only. Takes effect when setNodeStatus() and
     * setSecondaryNodeStatus() subsequently apply status to an instantiated graph;
     * this call does not create, update, or launch CUDA graph nodes itself.
     * Call on the owning slot thread with no concurrent route/status updates or
     * graph execution; graph construction and instantiation must precede status application.
     */
    void setFullSlotRoute(MlBasedFullSlotRoute route) noexcept { m_fullSlotRoute = route; }
    /**
     * @brief Select the plan branches that have samples in the next slot; the other branches' kernels are disabled.
     * @param[in] activePlanMask bit p set when plan p holds at least one sample (MlBasedSlotStaging::activePlanMask)
     * @note Host-state update only, with the same threading rules as setFullSlotRoute(). The default (all plans) runs
     * every branch. The early-HARQ instance uses the same mask: its plans are a subset of the slot's.
     */
    void setActivePlanMask(uint32_t activePlanMask) noexcept { m_activePlanMask = activePlanMask; }

private:
    static constexpr std::size_t kSecondaryNodeCount = MLBASED_MODEL_PLAN_COUNT;

    gsl_lite::span<cuphyPuschRxChEstLaunchCfgs_t> m_chEstLaunchCfgs;
    std::size_t m_nMaxChEstHetCfgs{};
    MlBasedFullSlotRoute m_fullSlotRoute{MlBasedFullSlotRoute::mlOnly};
    uint32_t m_activePlanMask{(1U << MLBASED_MODEL_PLAN_COUNT) - 1U};
    uint32_t m_fullSlotPreLaunchIdx{CH_EST_PRE_INVALID_LAUNCH_IDX};
    CUgraphNode m_chEstNodes[CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST]
                              [CUPHY_PUSCH_RX_CH_EST_ALL_ALGS_N_MAX_HET_CFGS]{};
    CUgraphNode m_mmseNodes[CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST]
                          [CUPHY_PUSCH_RX_CH_EST_ALL_ALGS_N_MAX_HET_CFGS]{};
    std::array<CUgraphNode, kSecondaryNodeCount> m_secondaryNodes{};
    /// Kernel nodes of each branch's embedded child-graph copy (recursive), toggled per slot.
    std::array<std::vector<CUgraphNode>, kSecondaryNodeCount> m_planKernelNodes{};
    std::vector<std::vector<uint8_t>> m_chEstNodesEnabled;
    std::vector<std::vector<uint8_t>> m_mmseNodesEnabled;
    std::array<uint8_t, kSecondaryNodeCount> m_secondaryNodesEnabled{};
    const std::array<CUgraph, MLBASED_MODEL_PLAN_COUNT>& m_planGraphs;
};

/** Adapt the shared ML fork/join implementation to the Early-HARQ interface. */
class MlBasedEarlyHarqGraphNodes final : public IChestSubSlotNodes {
public:
    /**
     * @brief Borrow the first-occasion configuration and captured plan graphs.
     * @param[in] firstOccasionCfg Configuration zero, retained by reference.
     * @param[in] nMaxChEstHetCfgs Maximum heterogeneous configurations.
     * @param[in] planGraphs Adapter-owned early plan graphs; must outlive this object.
     * @throws std::invalid_argument For invalid launch capacity or missing graphs.
     * @note Construct during initialization. Route/status changes belong to the
     * owning slot thread and must not overlap execution or destruction.
     */
    MlBasedEarlyHarqGraphNodes(cuphyPuschRxChEstLaunchCfgs_t& firstOccasionCfg,
                              std::size_t nMaxChEstHetCfgs,
                              const std::array<CUgraph, MLBASED_MODEL_PLAN_COUNT>& planGraphs) :
        m_nodes({&firstOccasionCfg, 1}, nMaxChEstHetCfgs, planGraphs)
    {
    }

    /** @copydoc IChestSubSlotNodes::addKernelNodeToGraph */
    void addKernelNodeToGraph(CUgraph graph, std::vector<CUgraphNode>& curr,
                              std::vector<CUgraphNode>& next, CUDA_KERNEL_NODE_PARAMS& params) final
    {
        m_nodes.addKernelNodeToGraph(graph, curr, next, params);
    }
    /** @copydoc IChestSubSlotNodes::addSecondaryKernelNodeToGraph */
    void addSecondaryKernelNodeToGraph(CUgraph graph, std::vector<CUgraphNode>& curr,
                                       std::vector<CUgraphNode>& next, CUDA_KERNEL_NODE_PARAMS& params) final
    {
        m_nodes.addSecondaryKernelNodeToGraph(graph, curr, next, params);
    }
    /** @copydoc IChestSubSlotNodes::setNodeStatus */
    void setNodeStatus(ChestCudaUtils::DisableAllNodes disabled, CUgraphExec graphExec) final
    {
        m_nodes.setNodeStatus(disabled, graphExec);
    }
    /** @copydoc IChestSubSlotNodes::setSecondaryNodeStatus */
    void setSecondaryNodeStatus(ChestCudaUtils::DisableAllNodes disabled, CUgraphExec graphExec) final
    {
        m_nodes.setSecondaryNodeStatus(disabled, graphExec);
    }
    /**
     * @brief Store routing for the next node-status update without CUDA submission.
     * @param[in] route Same fallback policy as full-slot processing.
     */
    void setRoute(MlBasedFullSlotRoute route) noexcept { m_nodes.setFullSlotRoute(route); }
    void setActivePlanMask(uint32_t activePlanMask) noexcept { m_nodes.setActivePlanMask(activePlanMask); }

private:
    MlBasedChestGraphNodes m_nodes;
};

/** Owns the full-slot ML-based ChEst graph nodes and their LS launch configurations. */
class MlBasedChestGraphMgr final {
public:
    MlBasedChestGraphMgr(std::size_t nMaxChEstHetCfgs,
                      const std::array<CUgraph, MLBASED_MODEL_PLAN_COUNT>& planGraphs);

    [[nodiscard]] IChestGraphNodes& asChest() noexcept { return m_chestNodes; }
    /**
     * @brief Forward the next full-slot routing policy to the managed graph nodes.
     * @param[in] route mlOnly for ML without full-slot CE2; mmseThenMl for CE2 followed by ML;
     * mmseOnly for CE2 followed by disabled ML branch kernels.
     * @note Host-state update only; the policy takes effect at the subsequent node-status
     * application through asChest(), after graph construction and instantiation.
     * Early-HARQ processing is unchanged. Call on the owning slot thread without
     * concurrent route/status updates, destruction, or execution of the managed graph.
     */
    void setFullSlotRoute(MlBasedFullSlotRoute route) noexcept { m_chestNodes.setFullSlotRoute(route); }
    /** @brief Forward the slot's non-empty plan mask (see MlBasedChestGraphNodes::setActivePlanMask()). */
    void setActivePlanMask(uint32_t activePlanMask) noexcept { m_chestNodes.setActivePlanMask(activePlanMask); }
    [[nodiscard]] uint32_t& fullSlotPreLaunchIdx() noexcept
    {
        return m_chestNodes.fullSlotPreLaunchIdx();
    }
    [[nodiscard]] gsl_lite::span<cuphyPuschRxChEstLaunchCfgs_t> getLaunchCfgs() noexcept
    {
        return {m_chEstLaunchCfgs.data(), m_chEstLaunchCfgs.size()};
    }

private:
    std::array<cuphyPuschRxChEstLaunchCfgs_t, CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST>
        m_chEstLaunchCfgs{};
    MlBasedChestGraphNodes m_chestNodes;
};

} // namespace ch_est

#endif // CUPHY_MLBASED_CHEST_GRAPH_MGR_HPP
