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

#include "bfw_module.hpp"

#include "cuphy.hpp"
#include "cuphy_internal.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <exception>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace
{

class RzfBfwModule final : public IBfwModule
{
public:
    enum DescriptorTypes
    {
        BFW_COEF_COMP = 0,
        BFW_COEF_COMP_HET_CFG_UE_GRP_MAP = BFW_COEF_COMP + 1,
        BFW_COEF_COMP_UE_GRP_PRMS = BFW_COEF_COMP_HET_CFG_UE_GRP_MAP + 1,
        BFW_COEF_COMP_LAYER_PRMS = BFW_COEF_COMP_UE_GRP_PRMS + 1,
        N_BFW_TX_DESCR_TYPES = BFW_COEF_COMP_LAYER_PRMS + 1
    };

    RzfBfwModule(const cuphyBfwStatPrms_t& parameters,
                    cuphyMemoryFootprint* memoryFootprint,
                    CUstream creationStream,
                    bool enableBatchedMemcpy)
        : kernelStatDescr_("BfwTxStatDescr"), kernelDynDescr_("BfwTxDynDescr")
    {
        try
        {
            // cuphyCreateBfwTx() retains the legacy creation-stream validation.
            // Do not impose additional stream restrictions inside the rZF path.
            if(memoryFootprint == nullptr)
                throw std::invalid_argument("invalid rZF BFW creation configuration");

            std::memset(&launchConfigurations_, 0, sizeof(launchConfigurations_));
            allocateDescriptors(parameters, memoryFootprint);
            createComponent(parameters, creationStream, enableBatchedMemcpy);
            createGraph();
        }
        catch(...)
        {
            cleanup();
            throw;
        }
    }

    ~RzfBfwModule() override { cleanup(); }

    cuphyStatus_t setup(const BfwModuleSetup& parameters) noexcept override
    {
        error_[0] = '\0';
        try
        {
            const cuphyStatus_t status = cuphySetupBfwCoefComp(
                handle_, parameters.group_count, parameters.groups, 0,
                parameters.channel_estimates, parameters.output_buffers,
                &launchConfigurations_, parameters.stream);
            if(status != CUPHY_STATUS_SUCCESS)
                return fail("cuphySetupBfwCoefComp() failed", CUPHY_STATUS_INTERNAL_ERROR);

            graphEnabled_ = (parameters.proc_mode_bmsk & BFW_PROC_MODE_WITH_GRAPH) != 0;
            if(graphEnabled_) updateGraph();
            kernelDynDescr_.asyncCpuToGpuCpy(parameters.stream);
            return CUPHY_STATUS_SUCCESS;
        }
        catch(const std::exception& exception)
        {
            return fail(exception.what(), CUPHY_STATUS_INTERNAL_ERROR);
        }
        catch(...)
        {
            return fail("unexpected rZF BFW setup failure", CUPHY_STATUS_INTERNAL_ERROR);
        }
    }

    cuphyStatus_t enqueue(CUstream stream) noexcept override
    {
        try
        {
            if(graphEnabled_)
            {
                MemtraceDisableScope disableMemtrace;
                CUDA_CHECK_EXCEPTION(cudaGraphLaunch(graphExec_, stream));
            }
            else
            {
                std::span<cuphyBfwCoefCompLaunchCfg_t> configurations{
                    launchConfigurations_.cfgs, launchConfigurations_.nCfgs};
                for(const auto& configuration : configurations)
                    CU_CHECK_EXCEPTION(launch_kernel_ex(
                        configuration.kernelNodeParamsDriver, stream, true));
            }
            return CUPHY_STATUS_SUCCESS;
        }
        catch(const std::exception& exception)
        {
            return fail(exception.what(), CUPHY_STATUS_INTERNAL_ERROR);
        }
        catch(...)
        {
            return fail("unexpected rZF BFW execution failure", CUPHY_STATUS_INTERNAL_ERROR);
        }
    }

    uint32_t activeEntries() const noexcept override { return 0; }
    const char* name() const noexcept override { return "rZF"; }
    const char* lastError() const noexcept override { return error_.data(); }

private:
    void cleanup() noexcept
    {
        if(graphExec_ != nullptr)
            CUDA_CHECK_NO_THROW(cudaGraphExecDestroy(std::exchange(graphExec_, nullptr)));
        if(graph_ != nullptr)
            CUDA_CHECK_NO_THROW(cudaGraphDestroy(std::exchange(graph_, nullptr)));
        if(handle_ != nullptr)
        {
            const cuphyStatus_t status = cuphyDestroyBfwCoefComp(handle_);
            handle_ = nullptr;
            if(status != CUPHY_STATUS_SUCCESS)
                NVLOGE_FMT(NVLOG_BFW, AERIAL_CUPHY_EVENT,
                           "cuphyDestroyBfwCoefComp() error {}", status);
        }
    }

    void allocateDescriptors(const cuphyBfwStatPrms_t& parameters,
                             cuphyMemoryFootprint* memoryFootprint)
    {
        std::array<size_t, N_BFW_TX_DESCR_TYPES> staticSizes{};
        std::array<size_t, N_BFW_TX_DESCR_TYPES> staticAlignments{};
        std::array<size_t, N_BFW_TX_DESCR_TYPES> dynamicSizes{};
        std::array<size_t, N_BFW_TX_DESCR_TYPES> dynamicAlignments{};

        CUPHY_CHECK(cuphyGetDescrInfoBfwCoefComp(
            parameters.nMaxUeGrps, parameters.nMaxTotalLayers,
            &staticSizes[BFW_COEF_COMP], &staticAlignments[BFW_COEF_COMP],
            &dynamicSizes[BFW_COEF_COMP], &dynamicAlignments[BFW_COEF_COMP],
            &dynamicSizes[BFW_COEF_COMP_HET_CFG_UE_GRP_MAP],
            &dynamicAlignments[BFW_COEF_COMP_HET_CFG_UE_GRP_MAP],
            &dynamicSizes[BFW_COEF_COMP_UE_GRP_PRMS],
            &dynamicAlignments[BFW_COEF_COMP_UE_GRP_PRMS],
            &dynamicSizes[BFW_COEF_COMP_LAYER_PRMS],
            &dynamicAlignments[BFW_COEF_COMP_LAYER_PRMS]));

        kernelStatDescr_.alloc(staticSizes, staticAlignments, memoryFootprint);
        kernelDynDescr_.alloc(dynamicSizes, dynamicAlignments, memoryFootprint);
    }

    void createComponent(const cuphyBfwStatPrms_t& parameters,
                         CUstream creationStream,
                         bool enableBatchedMemcpy)
    {
        auto staticCpu = kernelStatDescr_.getCpuStartAddrs();
        auto staticGpu = kernelStatDescr_.getGpuStartAddrs();
        auto dynamicCpu = kernelDynDescr_.getCpuStartAddrs();
        auto dynamicGpu = kernelDynDescr_.getGpuStartAddrs();

        CUPHY_CHECK(cuphyCreateBfwCoefComp(
            &handle_, 1, parameters.compressBitwidth, parameters.nMaxUeGrps,
            parameters.nMaxTotalLayers, parameters.beta, parameters.lambda,
            parameters.bfwPowerNormAlg_selector,
            enableBatchedMemcpy,
            staticCpu[BFW_COEF_COMP], staticGpu[BFW_COEF_COMP],
            dynamicCpu[BFW_COEF_COMP], dynamicGpu[BFW_COEF_COMP],
            dynamicCpu[BFW_COEF_COMP_HET_CFG_UE_GRP_MAP],
            dynamicGpu[BFW_COEF_COMP_HET_CFG_UE_GRP_MAP],
            dynamicCpu[BFW_COEF_COMP_UE_GRP_PRMS],
            dynamicGpu[BFW_COEF_COMP_UE_GRP_PRMS],
            dynamicCpu[BFW_COEF_COMP_LAYER_PRMS],
            dynamicGpu[BFW_COEF_COMP_LAYER_PRMS], creationStream));
    }

    void createGraph()
    {
        CUDA_CHECK_EXCEPTION(cudaGraphCreate(&graph_, 0));
        std::vector<CUgraphNode> dependencies{};
        void* argument{};
        cuphyBfwCoefCompLaunchCfg_t temporary{};
        constexpr int argumentCount = sizeof(temporary.kernelArgs) / sizeof(temporary.kernelArgs[0]);
        std::fill_n(&temporary.kernelArgs[0], argumentCount, &argument);
        CUPHY_CHECK(cuphySetGenericEmptyKernelNodeParams(
            &emptyNodeParameters_, argumentCount, &temporary.kernelArgs[0]));
        CU_CHECK_EXCEPTION(cuGraphAddKernelNode(
            &emptyRootNode_, graph_, dependencies.data(), dependencies.size(),
            &emptyNodeParameters_));
        dependencies.push_back(emptyRootNode_);

        for(auto& node : graphNodes_)
        {
            CU_CHECK_EXCEPTION(cuGraphAddKernelNode(
                &node, graph_, dependencies.data(), dependencies.size(), &emptyNodeParameters_));
#if CUDA_VERSION >= 13020
            CU_CHECK_EXCEPTION(cuGraphKernelNodeSetAttribute(
                node, CU_LAUNCH_ATTRIBUTE_SHARED_MEMORY_MODE, &kernelNodeAttribute_));
#endif
        }
        CUDA_CHECK_EXCEPTION(cudaGraphInstantiate(&graphExec_, graph_, nullptr, nullptr, 0));
        for(const auto node : graphNodes_)
        {
#if CUDART_VERSION >= 11060
            CU_CHECK_EXCEPTION(cuGraphNodeSetEnabled(graphExec_, node, 0));
#else
            CU_CHECK_EXCEPTION(cuGraphExecKernelNodeSetParams(
                graphExec_, node, &emptyNodeParameters_));
#endif
        }
    }

    void updateGraph()
    {
        for(int32_t index = 0; index < launchConfigurations_.nCfgs; ++index)
        {
#if CUDART_VERSION >= 11060
            if(index >= previousGraphConfigurationCount_)
                CU_CHECK_EXCEPTION(cuGraphNodeSetEnabled(graphExec_, graphNodes_[index], 1));
#endif
            CU_CHECK_EXCEPTION(cuGraphExecKernelNodeSetParams(
                graphExec_, graphNodes_[index],
                &launchConfigurations_.cfgs[index].kernelNodeParamsDriver));
        }
        for(int32_t index = launchConfigurations_.nCfgs;
            index < CUPHY_BFW_COEF_COMP_N_MAX_HET_CFGS; ++index)
        {
#if CUDART_VERSION >= 11060
            if(index < previousGraphConfigurationCount_)
                CU_CHECK_EXCEPTION(cuGraphNodeSetEnabled(graphExec_, graphNodes_[index], 0));
#else
            CU_CHECK_EXCEPTION(cuGraphExecKernelNodeSetParams(
                graphExec_, graphNodes_[index], &emptyNodeParameters_));
#endif
        }
        previousGraphConfigurationCount_ = launchConfigurations_.nCfgs;
    }

    cuphyStatus_t fail(const char* message, cuphyStatus_t status) noexcept
    {
        std::snprintf(error_.data(), error_.size(), "%s", message ? message : "unknown error");
        return status;
    }

    cuphy::kernelDescrs<N_BFW_TX_DESCR_TYPES> kernelStatDescr_;
    cuphy::kernelDescrs<N_BFW_TX_DESCR_TYPES> kernelDynDescr_;
    cuphyBfwCoefCompHndl_t handle_{};
    cuphyBfwCoefCompLaunchCfgs_t launchConfigurations_{};
    CUgraphNode emptyRootNode_{};
    CUDA_KERNEL_NODE_PARAMS emptyNodeParameters_{};
    cudaGraph_t graph_{};
    cudaGraphExec_t graphExec_{};
    std::array<CUgraphNode, CUPHY_BFW_COEF_COMP_N_MAX_HET_CFGS> graphNodes_{};
#if CUDA_VERSION >= 13020
    CUkernelNodeAttrValue kernelNodeAttribute_{.sharedMemoryMode = CU_SHARED_MEMORY_MODE_ALLOW_NON_PORTABLE};
#endif
    int32_t previousGraphConfigurationCount_{};
    bool graphEnabled_{};
    std::array<char, 512> error_{};
};

} // namespace

std::unique_ptr<IBfwModule>
createRzfBfwModule(const cuphyBfwStatPrms_t& parameters,
                      cuphyMemoryFootprint* memoryFootprint,
                      CUstream creationStream,
                      bool enableBatchedMemcpy)
{
    return std::make_unique<RzfBfwModule>(parameters, memoryFootprint, creationStream,
                                             enableBatchedMemcpy);
}
