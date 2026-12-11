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

#include "ch_est_graph_mgr.hpp"
#include "cuphy.hpp"
#include "cuphy_utils.hpp"
#include "cuphy_err.hpp"

#include <array>

namespace ch_est {

template <std::size_t N_PTR_ARGS>
CUDA_KERNEL_NODE_PARAMS emptyKernelNodeParams()
{
    static_assert(N_PTR_ARGS >= 1, "Use cuphySetEmptyKernelNodeParams for kernels without arguments");
    static std::array<void*, N_PTR_ARGS> nullArgs{};
    static std::array<void*, N_PTR_ARGS> kernelParams = [] {
        std::array<void*, N_PTR_ARGS> ptrs{};
        for(std::size_t i = 0; i < N_PTR_ARGS; ++i)
        {
            ptrs[i] = &nullArgs[i];
        }
        return ptrs;
    }();
    CUDA_KERNEL_NODE_PARAMS nodeParams{};
    CUPHY_CHECK(cuphySetGenericEmptyKernelNodeParams(&nodeParams,
                                                    static_cast<int>(N_PTR_ARGS),
                                                    kernelParams.data()));
    return nodeParams;
}

template CUDA_KERNEL_NODE_PARAMS emptyKernelNodeParams<1>();
template CUDA_KERNEL_NODE_PARAMS emptyKernelNodeParams<2>();

void addKernelImpl(CUgraphNode                     nodes[],
                   const std::size_t               nMaxChEstHetCfgs,
                   const CUgraph                   graph,
                   const std::vector<CUgraphNode>& currNodeDeps,
                   std::vector<CUgraphNode>&       nextNodeDeps,
                   const CUDA_KERNEL_NODE_PARAMS&  nodeParams)
{
    for(std::size_t hetCfgIdx = 0; hetCfgIdx < nMaxChEstHetCfgs; ++hetCfgIdx)
    {
        CU_CHECK_EXCEPTION(cuGraphAddKernelNode(&nodes[hetCfgIdx], graph,
            currNodeDeps.data(), currNodeDeps.size(),
            &nodeParams));
        nextNodeDeps.push_back(nodes[hetCfgIdx]);
    }
}

void addChestKernelImpl(CUgraphNode                     nodes[][CUPHY_PUSCH_RX_CH_EST_ALL_ALGS_N_MAX_HET_CFGS],
                        const std::size_t               nMaxChEstHetCfgs,
                        const CUgraph                   graph,
                        const std::vector<CUgraphNode>& currNodeDeps,
                        std::vector<CUgraphNode>&       nextNodeDeps,
                        const CUDA_KERNEL_NODE_PARAMS&  nodeParams)
{
    for(std::size_t chEstTimeInstIdx = 0; chEstTimeInstIdx < CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST; ++chEstTimeInstIdx)
    {
        addKernelImpl(nodes[chEstTimeInstIdx],
                      nMaxChEstHetCfgs,
                      graph,
                      currNodeDeps,
                      nextNodeDeps,
                      nodeParams);
    }
}

    void ChestSubSlotNodes::addKernelNodeToGraph(CUgraph graph,
                                                 std::vector<CUgraphNode> &currNodeDeps,
                                                 std::vector<CUgraphNode> &nextNodeDeps,
                                                 CUDA_KERNEL_NODE_PARAMS &nodeParams) {
        addKernelImpl(m_nodes,
                      m_nMaxChEstHetCfgs,
                      graph,
                      currNodeDeps,
                      nextNodeDeps,
                      nodeParams);

        if(m_chEstAlgo == PUSCH_CH_EST_ALGO_TYPE_MULTISTAGE_MMSE_WITH_DELAY_EST)
        {
            currNodeDeps = nextNodeDeps;
            nextNodeDeps.clear();

            // The Filter kernels take (StatDescr*, DynDescr*).
            CUDA_KERNEL_NODE_PARAMS filterNodeParams = emptyKernelNodeParams<2>();
            addSecondaryKernelNodeToGraph(graph,
                                          currNodeDeps,
                                          nextNodeDeps,
                                          filterNodeParams);
        }
    }

    void ChestSubSlotNodes::addSecondaryKernelNodeToGraph(CUgraph graph,
                                                          std::vector<CUgraphNode> &currNodeDeps,
                                                          std::vector<CUgraphNode> &nextNodeDeps,
                                                          CUDA_KERNEL_NODE_PARAMS &nodeParams) {
        addKernelImpl(m_secondNodes,
                      m_nMaxChEstHetCfgs,
                      graph,
                      currNodeDeps,
                      nextNodeDeps,
                      nodeParams);
    }

    void ChestSubSlotNodes::setNodeStatus(ChestCudaUtils::DisableAllNodes disableAllNodes,
                                          CUgraphExec graphExec) {
        const auto nCfgs = disableAllNodes == ChestCudaUtils::DisableAllNodes::TRUE ? 0U : m_cfgs0Slot.nCfgs;
        cuphy_utils::setHetCfgNodeStatus(gsl_lite::narrow<int>(nCfgs),
                                         gsl_lite::narrow<int>(m_nMaxChEstHetCfgs), m_cfgs0Slot.cfgs,
                                         m_nodesEnabled, m_nodes, graphExec);

        if(m_chEstAlgo == PUSCH_CH_EST_ALGO_TYPE_MULTISTAGE_MMSE_WITH_DELAY_EST)
        {
            setSecondaryNodeStatus(
                disableAllNodes,
                graphExec);
        }
    }

    void ChestSubSlotNodes::setSecondaryNodeStatus(ChestCudaUtils::DisableAllNodes disableAllNodes,
                                                   CUgraphExec graphExec) {
        const auto nCfgs = disableAllNodes == ChestCudaUtils::DisableAllNodes::TRUE ? 0U : m_cfgs0Slot.nCfgs;
        cuphy_utils::setHetCfgNodeStatusSecond(gsl_lite::narrow<int>(nCfgs),
                                               gsl_lite::narrow<int>(m_nMaxChEstHetCfgs), m_cfgs0Slot.cfgs,
                                               m_secondNodesEnabled, m_secondNodes, graphExec);
    }

    void ChestNodes::addKernelNodeToGraph(CUgraph graph,
                                          std::vector<CUgraphNode> &currNodeDeps,
                                          std::vector<CUgraphNode> &nextNodeDeps,
                                          CUDA_KERNEL_NODE_PARAMS &nodeParams) {
        if(chEstPreUsesFusedWorkList(m_chEstAlgo))
        {
            // The main graph executes either the ordinary full-slot launch (region zero) or the
            // post-sub-slot remainder launch (region one), never both. One physical node bank can
            // therefore be updated from the selected launch region at setup time.
            addKernelImpl(m_chEstNodes[0], m_nMaxChEstHetCfgs, graph,
                          currNodeDeps, nextNodeDeps, nodeParams);
        }
        else
        {
            addChestKernelImpl(m_chEstNodes, m_nMaxChEstHetCfgs, graph,
                               currNodeDeps, nextNodeDeps, nodeParams);
        }

        if(m_chEstAlgo == PUSCH_CH_EST_ALGO_TYPE_MULTISTAGE_MMSE_WITH_DELAY_EST)
        {
            currNodeDeps = nextNodeDeps;
            nextNodeDeps.clear();
            // The Filter kernels take (StatDescr*, DynDescr*).
            CUDA_KERNEL_NODE_PARAMS filterNodeParams = emptyKernelNodeParams<2>();
            addSecondaryKernelNodeToGraph(graph,
                                          currNodeDeps,
                                          nextNodeDeps,
                                          filterNodeParams);
        }
    }

    void ChestNodes::addSecondaryKernelNodeToGraph(CUgraph graph,
                                                   std::vector<CUgraphNode> &currNodeDeps,
                                                   std::vector<CUgraphNode> &nextNodeDeps,
                                                   CUDA_KERNEL_NODE_PARAMS &nodeParams) {
        addChestKernelImpl(m_chEstSecondNodes,
                           m_nMaxChEstHetCfgs,
                           graph,
                           currNodeDeps,
                           nextNodeDeps,
                           nodeParams);
    }

    void ChestNodes::setNodeStatus(ChestCudaUtils::DisableAllNodes disableAllNodes,
                                   CUgraphExec graphExec) {
        if(chEstPreUsesFusedWorkList(m_chEstAlgo))
        {
            const bool disableNodes =
                disableAllNodes == ChestCudaUtils::DisableAllNodes::TRUE;
            gsl_Expects(disableNodes || chEstPreFullSlotLaunchIdxIsValid(m_fullSlotPreLaunchIdx));
            const uint32_t preLaunchIdx = disableNodes ? 0u : m_fullSlotPreLaunchIdx;
            const auto nCfgs = disableNodes ? 0U : m_chEstLaunchCfgs[preLaunchIdx].nCfgs;
            cuphy_utils::setHetCfgNodeStatus(gsl_lite::narrow<int>(nCfgs),
                                             gsl_lite::narrow<int>(m_nMaxChEstHetCfgs),
                                             m_chEstLaunchCfgs[preLaunchIdx].cfgs,
                                             m_chEstNodesEnabled[0], m_chEstNodes[0], graphExec);
        }
        else
        {
            for(uint32_t chEstTimeInstIdx = 0;
                chEstTimeInstIdx < CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST; ++chEstTimeInstIdx)
            {
                const auto nCfgs = disableAllNodes == ChestCudaUtils::DisableAllNodes::TRUE ?
                                      0U : m_chEstLaunchCfgs[chEstTimeInstIdx].nCfgs;
                cuphy_utils::setHetCfgNodeStatus(gsl_lite::narrow<int>(nCfgs),
                                                 gsl_lite::narrow<int>(m_nMaxChEstHetCfgs),
                                                 m_chEstLaunchCfgs[chEstTimeInstIdx].cfgs,
                                                 m_chEstNodesEnabled[chEstTimeInstIdx],
                                                 m_chEstNodes[chEstTimeInstIdx], graphExec);
            }
        }

        if(m_chEstAlgo == PUSCH_CH_EST_ALGO_TYPE_MULTISTAGE_MMSE_WITH_DELAY_EST)
        {
            setSecondaryNodeStatus(
                disableAllNodes,
                graphExec);
        }
    }

    void ChestNodes::setSecondaryNodeStatus(ChestCudaUtils::DisableAllNodes disableAllNodes,
                                            CUgraphExec graphExec) {
        for (std::size_t chEstTimeInstIdx = 0; chEstTimeInstIdx < CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST; ++chEstTimeInstIdx) {
            const auto nCfgs = disableAllNodes == ChestCudaUtils::DisableAllNodes::TRUE ? 0U : m_chEstLaunchCfgs[chEstTimeInstIdx].nCfgs;
            cuphy_utils::setHetCfgNodeStatusSecond(gsl_lite::narrow<int>(nCfgs),
                                                   gsl_lite::narrow<int>(m_nMaxChEstHetCfgs), m_chEstLaunchCfgs[chEstTimeInstIdx].cfgs,
                                                   m_chEstSecondNodesEnabled[chEstTimeInstIdx],
                                                   m_chEstSecondNodes[chEstTimeInstIdx], graphExec);
        }
    }

}
