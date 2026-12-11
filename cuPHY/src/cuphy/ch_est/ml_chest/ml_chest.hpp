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

#ifndef CUPHY_MLBASED_CHEST_HPP
#define CUPHY_MLBASED_CHEST_HPP

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include <gsl-lite/gsl-lite.hpp>

#include "IModule.hpp"
#include "ch_est_graph_mgr.hpp"
#include "ch_est_settings.hpp"
#include "pusch_start_kernels.hpp"
#include "ml_chest_adapter.hpp"
#include "ml_chest_graph_mgr.hpp"

namespace ch_est {

/**
 * Stream-mode launcher for conventional PUSCH kernels plus ML-based ChEst inference.
 *
 * Primary channel-estimation kernels produce the least-squares estimates. For
 * full-slot multistage MMSE processing, the secondary phase converts those
 * estimates, invokes ML-based ChEst, and writes the model result back to cuPHY buffers.
 * Early HARQ uses only the first occasion. Front-loaded-DMRS processing retains
 * the MMSE secondary kernel.
 */
class MlBasedChestStream final : public IChestStream {
public:
    /**
     * Construct a non-owning stream launcher for an initialized ML-based ChEst runtime.
     * @param[in] chEstLaunchCfgs channel-estimation CUDA kernel configurations
     * @param[in] earlyHarqModeEnabled whether early-HARQ stream behavior is active
     * @param[in] chEstAlgo configured PUSCH channel-estimation algorithm
     * @param[in] adapter initialized ML-based ChEst channel-estimation adapter; it must outlive this object
     * @param[in] fullSlotPreLaunchIdx full-slot fused pre launch index, owned by the graph manager and
     *            selected during setup; it must outlive this object
     */
    MlBasedChestStream(gsl_lite::span<const cuphyPuschRxChEstLaunchCfgs_t> chEstLaunchCfgs,
                    bool earlyHarqModeEnabled,
                    cuphyPuschChEstAlgoType_t chEstAlgo,
                    MlBasedChestAdapter& adapter,
                    const uint32_t& fullSlotPreLaunchIdx) :
        m_chEstLaunchCfgs(chEstLaunchCfgs),
        m_earlyHarqModeEnabled(earlyHarqModeEnabled),
        m_chEstAlgo(chEstAlgo),
        m_adapter(adapter),
        m_fullSlotPreLaunchIdx(fullSlotPreLaunchIdx)
    {
    }

    /** @copydoc IChestStream::launchKernels */
    void launchKernels(cudaStream_t stream) final;
    /** @copydoc IChestStream::launchKernels0Slot */
    void launchKernels0Slot(cudaStream_t stream) final;
    /** @copydoc IChestStream::launchSecondaryKernels */
    void launchSecondaryKernels(cudaStream_t stream) final;
    /** @copydoc IChestStream::launchSecondaryKernels0Slot */
    void launchSecondaryKernels0Slot(cudaStream_t stream) final;

    /**
     * Enable or disable early-HARQ stream behavior.
     * @param[in] earlyHarqModeEnabled new early-HARQ state
     */
    void setEarlyHarqModeEnabled(bool earlyHarqModeEnabled) { m_earlyHarqModeEnabled = earlyHarqModeEnabled; }

private:
    gsl_lite::span<const cuphyPuschRxChEstLaunchCfgs_t> m_chEstLaunchCfgs;
    bool m_earlyHarqModeEnabled{};
    cuphyPuschChEstAlgoType_t m_chEstAlgo{};
    MlBasedChestAdapter& m_adapter;
    const uint32_t& m_fullSlotPreLaunchIdx;
};

/**
 * PUSCH channel-estimation module backed by the compiled ML-based ChEst runtime.
 *
 * This implementation follows the TensorRT channel-estimation graph structure,
 * but invokes a CUDA model library and uses ML-based ChEst-specific tensor conversion.
 */
class MlBasedPuschRxChEst final : public IModule
{
public:
    /**
     * Construct an uninitialized ML-based ChEst channel-estimation module.
     * @param[in] chEstSettings channel-estimation settings retained by reference
     * @param[in] earlyHarqModeEnabled early-HARQ state used when the stream object is created
     */
    MlBasedPuschRxChEst(const cuphyChEstSettings& chEstSettings,
                     bool earlyHarqModeEnabled);
    /** @brief Release the fallback preload graph before owned estimator resources are destroyed. */
    ~MlBasedPuschRxChEst() final;
    /** @brief Disable copying of owned graph and runtime resources. */
    MlBasedPuschRxChEst(MlBasedPuschRxChEst const&) = delete;
    /** @brief Disable copy assignment of owned graph and runtime resources. */
    MlBasedPuschRxChEst& operator=(MlBasedPuschRxChEst const&) = delete;
    /** @brief Keep internal references bound to their original owning estimator. */
    MlBasedPuschRxChEst(MlBasedPuschRxChEst&&) = delete;
    /** @brief Disable move assignment of an estimator with bound internal references. */
    MlBasedPuschRxChEst& operator=(MlBasedPuschRxChEst&&) = delete;

    /** @copydoc IModule::init */
    void init(IKernelBuilder*     pKernelBuilder,
              bool                enableCpuToGpuDescrAsyncCpy,
              gsl_lite::span<uint8_t*> ppStatDescrsCpu,
              gsl_lite::span<uint8_t*> ppStatDescrsGpu,
              cudaStream_t        strm) final;

    /** @copydoc IModule::setup */
    [[nodiscard]]
    cuphyStatus_t setup(IKernelBuilder*                       pKernelBuilder,
                        gsl_lite::span<cuphyPuschRxUeGrpPrms_t>    pDrvdUeGrpPrmsCpu,
                        gsl_lite::span<cuphyPuschRxUeGrpPrms_t>    pDrvdUeGrpPrmsGpu,
                        uint16_t                              nUeGrps,
                        uint8_t                               maxDmrsMaxLen,
                        uint8_t*                              pPreEarlyHarqWaitKernelStatusGpu,
                        uint8_t*                              pPostEarlyHarqWaitKernelStatusGpu,
                        uint16_t                              waitTimeOutPreEarlyHarqUs,
                        uint16_t                              waitTimeOutPostEarlyHarqUs,
                        bool                                  enableCpuToGpuDescrAsyncCpy,
                        gsl_lite::span<uint8_t*>                   ppDynDescrsCpu,
                        gsl_lite::span<uint8_t*>                   ppDynDescrsGpu,
                        uint8_t                               enableEarlyHarqProc,
                        uint8_t                               enableFrontLoadedDmrsProc,
                        uint8_t                               enableDeviceGraphLaunch,
                        CUgraphExec*                          pSubSlotDeviceGraphExec,
                        CUgraphExec*                          pFullSlotDeviceGraphExec,
                        cuphyPuschRxWaitLaunchCfg_t*          pWaitKernelLaunchCfgsPreSubSlot,
                        cuphyPuschRxWaitLaunchCfg_t*          pWaitKernelLaunchCfgsPostSubSlot,
                        cuphyPuschRxDglLaunchCfg_t*           pDglKernelLaunchCfgsPreSubSlot,
                        cuphyPuschRxDglLaunchCfg_t*           pDglKernelLaunchCfgsPostSubSlot,
                        cudaStream_t                          strm) final;

    /** @copydoc IModule::setEarlyHarqModeEnabled */
    void setEarlyHarqModeEnabled(bool earlyHarqModeEnabled) final;
    /** @copydoc IModule::chestGraph */
    IChestGraphNodes& chestGraph() final;
    /** @copydoc IModule::chestStream */
    IChestStream& chestStream() final;
    /** @copydoc IModule::earlyHarqGraph */
    IChestSubSlotNodes& earlyHarqGraph() final;
    /** @copydoc IModule::frontDmrsGraph */
    IChestSubSlotNodes& frontDmrsGraph() final;
    /** @copydoc IModule::startKernels */
    pusch::IStartKernels& startKernels() final;

private:
    class MlBasedYamlLoader final {
    public:
        [[nodiscard]] cuphyStatus_t load(const std::string& filename);

        [[nodiscard]] std::string_view getModelFilename() const noexcept { return m_modelFilename; }

        [[nodiscard]] std::size_t getMaxBatchSize() const noexcept { return m_maxBatchSize; }

    private:
        std::string m_modelFilename;
        std::size_t m_maxBatchSize{};
    };

    MlBasedYamlLoader m_yamlLoader;
    const cuphyChEstSettings& m_chEstSettings;
    std::optional<bool> m_earlyHarqModeEnabled;
    std::unique_ptr<MlBasedChestAdapter> m_adapter;
    std::unique_ptr<MlBasedChestGraphMgr> m_chestGraphMgr;
    std::unique_ptr<MlBasedEarlyHarqGraphNodes> m_earlyHarqGraph;
    std::unique_ptr<ChestSubSlotNodes> m_frontDmrsGraph;
    std::unique_ptr<MlBasedChestStream> m_chestStream;
    CUgraphExec m_mmsePreloadGraph{}; //!< Never launched; retains initialization-time fallback resources.
    pusch::StartKernels m_startKernels;
};

} // namespace ch_est

#endif // CUPHY_MLBASED_CHEST_HPP
