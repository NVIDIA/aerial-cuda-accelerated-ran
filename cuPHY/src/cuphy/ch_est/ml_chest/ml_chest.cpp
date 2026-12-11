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

#include "ml_chest.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <tuple>

#include "yaml-cpp/yaml.h"

#include "ch_est.hpp"
#include "ch_est_types.hpp"
#include "cuphy.hpp"
#include "ml_chest_logging.hpp"

namespace {

#ifdef NVIPC_FMTLOG_ENABLE
enum class EstimatorLogSite { setupFailure, runFailure };

/**
 * Register or emit the estimator setup-rejection diagnostic.
 * @param[in] initializeOnly Register without emitting when true; emit when false.
 * @param[in] reason Rejection reason; borrowed text is copied when emitted.
 * @param[in] status Setup result included in the diagnostic.
 * @param[in] groupIndex Rejected group index, or the caller's sentinel for a slot-wide failure.
 * @param[in] group Group metadata, or an empty descriptor for a slot-wide failure.
 * @param[in] settings Configured pipeline features used to explain the rejection.
 * @param[in] count Requested active UE-group count.
 * @param[in] hostCapacity Number of host group descriptors available.
 * @param[in] deviceCapacity Number of device group descriptors available.
 * @param[in] maxDmrsMaxLen Configured maximum DMRS symbol length.
 * @param[in] stream Setup stream handle included in the diagnostic; no work is submitted.
 * @note Register during initialization. Emission uses the producer's preallocated log queue.
 */
void logSetupFailure(const bool initializeOnly, const std::string_view reason,
                     const cuphyStatus_t status, const std::size_t groupIndex,
                     const cuphyPuschRxUeGrpPrms_t& group,
                     const cuphyChEstSettings& settings,
                     const std::size_t count, const std::size_t hostCapacity,
                     const std::size_t deviceCapacity, const uint32_t maxDmrsMaxLen,
                     const cudaStream_t stream)
{
    const uint32_t cell = group.statCellIdx, slot = group.slotNum, layers = group.nLayers;
    const uint32_t rx = group.nRxAnt, prbs = group.nPrb, dmrsLen = group.dmrsMaxLen;
    const uint32_t dft = group.enableTfPrcd, perPrg = group.enablePerPrgChEst;
    ch_est::detail::mlBasedLog<EstimatorLogSite::setupFailure>(initializeOnly, fmtlog::ERR,
        "[{}] [{}] ML-based ChEst setup rejected: reason={} status={} group={} cell={} slot={} "
        "groups={} host_capacity={} device_capacity={} stream={:#x} layers={} rx={} prbs={} "
        "configured_max_dmrs_len={} group_dmrs_len={} dft_s_ofdm={} pipeline_dft={} "
        "per_prg={} pipeline_per_prg={} rx_addr={} rx_strides=[{},{},{}] "
        "rx_type={} ls_type={} hest_type={}; no MMSE fallback",
        "AERIAL_CUPHY_EVENT", nvlog_get_component_name(NVLOG_PUSCH), reason,
        static_cast<int>(status), groupIndex, cell, slot, count, hostCapacity, deviceCapacity,
        reinterpret_cast<std::uintptr_t>(stream), layers, rx, prbs, maxDmrsMaxLen, dmrsLen,
        dft, settings.enableDftSOfdm, perPrg, settings.enablePerPrgChEst,
        group.tInfoDataRx.pAddr, group.tInfoDataRx.strides[0], group.tInfoDataRx.strides[1],
        group.tInfoDataRx.strides[2], static_cast<int>(group.tInfoDataRx.elemType),
        static_cast<int>(group.tInfoDmrsLSEst.elemType), static_cast<int>(group.tInfoHEst.elemType));
}

/**
 * Register or emit the stream-execution rejection diagnostic.
 * @param[in] initializeOnly Register without emitting when true; emit when false.
 * @param[in] status Execution result included in the diagnostic.
 * @note Register during initialization. Emission uses the producer's preallocated log queue.
 */
void logRunFailure(const bool initializeOnly, const cuphyStatus_t status)
{
    ch_est::detail::mlBasedLog<EstimatorLogSite::runFailure>(initializeOnly, fmtlog::ERR,
        "[{}] [{}] ML-based ChEst stream execution rejected: status={}",
        "AERIAL_CUPHY_EVENT", nvlog_get_component_name(NVLOG_PUSCH), static_cast<int>(status));
}
#endif

/**
 * Propagate an unsuccessful stream-execution result as a cuPHY exception.
 * @param[in] status Result to check; success returns without logging or throwing.
 * @throws cuphy::cuphy_exception If status is not CUPHY_STATUS_SUCCESS.
 * @note The failure diagnostic is emitted when fmtlog is enabled and permits its severity.
 */
void checkRunStatus(const cuphyStatus_t status)
{
    if (status != CUPHY_STATUS_SUCCESS) {
#ifdef NVIPC_FMTLOG_ENABLE
        logRunFailure(false, status);
#endif
        throw cuphy::cuphy_exception{status};
    }
}

void throwOnMlBasedInitializationFailure(const cuphyStatus_t status)
{
    if (status != CUPHY_STATUS_SUCCESS) {
        throw ch_est::ModuleInitializationError{status};
    }
}

} // namespace

namespace ch_est {

cuphyStatus_t MlBasedPuschRxChEst::MlBasedYamlLoader::load(const std::string& filename)
{
    m_modelFilename.clear();
    m_maxBatchSize = 0;

    YAML::Node config;
    try {
        config = YAML::LoadFile(filename);
    } catch (const YAML::Exception& error) {
        NVLOGE_FMT(NVLOG_PUSCH,
                   AERIAL_CUPHY_EVENT,
                   "Cannot parse ML-based ChEst configuration {}: {}",
                   filename,
                   error.what());
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }

    try {
        if (!config["chest_factory"] || config["chest_factory"].as<std::string>() != "ml_chest") {
            NVLOGE_FMT(NVLOG_PUSCH,
                       AERIAL_CUPHY_EVENT,
                       "ML-based ChEst configuration {} must set chest_factory: ml_chest",
                       filename);
            return CUPHY_STATUS_INVALID_ARGUMENT;
        }

        for (const char* section : {"inputs", "outputs"}) {
            const YAML::Node tensors = config[section];
            if (tensors && (!tensors.IsSequence() || tensors.size() != 0)) {
                NVLOGE_FMT(NVLOG_PUSCH,
                           AERIAL_CUPHY_EVENT,
                           "ML-based ChEst configuration {} requires an empty '{}' list",
                           filename,
                           section);
                return CUPHY_STATUS_INVALID_ARGUMENT;
            }
        }

        if (config["file"]) {
            m_modelFilename = config["file"].as<std::string>();
        }
        if (m_modelFilename.empty()) {
            NVLOGE_FMT(NVLOG_PUSCH,
                       AERIAL_CUPHY_EVENT,
                       "ML-based ChEst configuration {} requires a non-empty 'file' entry",
                       filename);
            return CUPHY_STATUS_INVALID_ARGUMENT;
        }

        m_maxBatchSize = config["max_batch_size"].as<std::size_t>();
        if (m_maxBatchSize == 0) {
            NVLOGE_FMT(NVLOG_PUSCH,
                       AERIAL_CUPHY_EVENT,
                       "ML-based ChEst configuration {} requires max_batch_size greater than zero",
                       filename);
            return CUPHY_STATUS_INVALID_ARGUMENT;
        }
    } catch (const YAML::Exception& error) {
        NVLOGE_FMT(NVLOG_PUSCH,
                   AERIAL_CUPHY_EVENT,
                   "Failed to parse ML-based ChEst configuration {}: {}",
                   filename,
                   error.what());
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }

    return CUPHY_STATUS_SUCCESS;
}

void MlBasedChestStream::launchKernels(const cudaStream_t stream)
{
    checkRunStatus(m_adapter.validateRunStream(stream));
    launchFullSlotKernelsImpl(stream, m_chEstLaunchCfgs, m_chEstAlgo, m_fullSlotPreLaunchIdx);
    if (m_chEstAlgo == PUSCH_CH_EST_ALGO_TYPE_MULTISTAGE_MMSE_WITH_DELAY_EST) {
        launchSecondaryKernels(stream);
    }
}

void MlBasedChestStream::launchKernels0Slot(const cudaStream_t stream)
{
    checkRunStatus(m_adapter.validateRunStream(stream));
    launchKernels0SlotImpl(stream, m_chEstLaunchCfgs);
    if (m_chEstAlgo == PUSCH_CH_EST_ALGO_TYPE_MULTISTAGE_MMSE_WITH_DELAY_EST) {
        launchSecondaryKernels0Slot(stream);
    }
}

void MlBasedChestStream::launchSecondaryKernels(const cudaStream_t stream)
{
    checkRunStatus(m_adapter.validateRunStream(stream));
    if (m_adapter.needsMmseFallback()) {
        // Re-run every secondary time instance, including instance 0 after EH:
        // the full-slot delay estimate now includes all DMRS occasions.
        launchKernelsImpl(stream, m_chEstLaunchCfgs, 0,
                          &cuphyPuschRxChEstLaunchCfg_t::kernelNodeParamsDriverSecond);
    }
    checkRunStatus(m_adapter.run(stream));
}

void MlBasedChestStream::launchSecondaryKernels0Slot(const cudaStream_t stream)
{
    checkRunStatus(m_adapter.validateRunStream(stream));
    if (m_earlyHarqModeEnabled) {
        if (m_adapter.needsMmseFallback()) {
            launchKernels0SlotImpl(stream, m_chEstLaunchCfgs,
                &cuphyPuschRxChEstLaunchCfg_t::kernelNodeParamsDriverSecond);
        }
        checkRunStatus(m_adapter.run(stream, MlBasedSamplePhase::firstOccasion));
        return;
    }
    launchKernels0SlotImpl(stream,
                           m_chEstLaunchCfgs,
                           &cuphyPuschRxChEstLaunchCfg_t::kernelNodeParamsDriverSecond);
}

MlBasedPuschRxChEst::MlBasedPuschRxChEst(const cuphyChEstSettings& chEstSettings,
                                   const bool earlyHarqModeEnabled) :
    m_chEstSettings(chEstSettings),
    m_earlyHarqModeEnabled(earlyHarqModeEnabled)
{
}

MlBasedPuschRxChEst::~MlBasedPuschRxChEst()
{
    if (m_mmsePreloadGraph != nullptr) {
        std::ignore = cuGraphExecDestroy(m_mmsePreloadGraph);
    }
}

void MlBasedPuschRxChEst::init(IKernelBuilder*             pKernelBuilder,
                            const bool                  enableCpuToGpuDescrAsyncCpy,
                            gsl_lite::span<uint8_t*>    ppStatDescrsCpu,
                            gsl_lite::span<uint8_t*>    ppStatDescrsGpu,
                            cudaStream_t                strm)
{
    if (pKernelBuilder == nullptr) {
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "ML-based ChEst init received a null kernel builder");
        throw ModuleInitializationError{CUPHY_STATUS_INVALID_ARGUMENT};
    }
    if (m_chEstSettings.chEstAlgo != PUSCH_CH_EST_ALGO_TYPE_MULTISTAGE_MMSE_WITH_DELAY_EST) {
        NVLOGE_FMT(NVLOG_PUSCH,
                   AERIAL_CUPHY_EVENT,
                   "ML-based ChEst supports only multistage MMSE with delay estimation (got algorithm {})",
                   static_cast<int>(m_chEstSettings.chEstAlgo));
        throw ModuleInitializationError{CUPHY_STATUS_NOT_SUPPORTED};
    }

#ifdef NVIPC_FMTLOG_ENABLE
    const cuphyPuschRxUeGrpPrms_t emptyGroup{};
    logSetupFailure(true, {}, CUPHY_STATUS_SUCCESS, 0, emptyGroup, m_chEstSettings,
                    0, 0, 0, 0, nullptr);
    logRunFailure(true, CUPHY_STATUS_SUCCESS);
#endif

    throwOnMlBasedInitializationFailure(
        m_yamlLoader.load(m_chEstSettings.puschrxChestFactorySettingsFilename.value_or("")));
    m_adapter = std::make_unique<MlBasedChestAdapter>();
    throwOnMlBasedInitializationFailure(m_adapter->init(m_yamlLoader.getModelFilename(),
                                                     m_yamlLoader.getMaxBatchSize(),
                                                     {},
                                                     {},
                                                     strm));
    throwOnMlBasedInitializationFailure(m_adapter->captureGraph(strm));

    // Populate MMSE interpolation/shift tensors for fallback and front-loaded processing.
    populatePuschRxChEstMmseStatDescrs(m_chEstSettings, ppStatDescrsCpu);
    pKernelBuilder->init(ppStatDescrsCpu, ppStatDescrsGpu, enableCpuToGpuDescrAsyncCpy, strm);
    m_mmsePreloadGraph = preloadPuschRxChEstMmseKernels(m_chEstSettings);

    m_chestGraphMgr = std::make_unique<MlBasedChestGraphMgr>(m_chEstSettings.nMaxChEstHetCfgs,
                                                          m_adapter->planGraphs());
    auto chEstLaunchCfgs = m_chestGraphMgr->getLaunchCfgs();
    m_earlyHarqGraph = std::make_unique<MlBasedEarlyHarqGraphNodes>(chEstLaunchCfgs[0],
        m_chEstSettings.nMaxChEstHetCfgs, m_adapter->planGraphs(MlBasedSamplePhase::firstOccasion));
    m_frontDmrsGraph = std::make_unique<ChestSubSlotNodes>(m_chEstSettings.nMaxChEstHetCfgs,
                                                           chEstLaunchCfgs[0],
                                                           m_chEstSettings.chEstAlgo);
    m_chestStream = std::make_unique<MlBasedChestStream>(chEstLaunchCfgs,
                                                      *m_earlyHarqModeEnabled,
                                                      m_chEstSettings.chEstAlgo,
                                                      *m_adapter,
                                                      m_chestGraphMgr->fullSlotPreLaunchIdx());
    m_earlyHarqModeEnabled.reset();
    NVLOGC_FMT(NVLOG_PUSCH,
               "ML-based ChEst initialized: configured_runtime={} loaded_runtime={} capacity={} "
               "abi={} early_harq=ml_first_occasion fallback=automatic_multistage_mmse",
               m_yamlLoader.getModelFilename(), m_adapter->runtimeFilename(),
               m_yamlLoader.getMaxBatchSize(), MLBASED_MODEL_CONTRACT_VERSION);
}

cuphyStatus_t MlBasedPuschRxChEst::setup(IKernelBuilder*                       pKernelBuilder,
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
                                      cudaStream_t                          strm)
{
    m_adapter->invalidateSlot();
    m_chestGraphMgr->setFullSlotRoute(MlBasedFullSlotRoute::mlOnly);
    const auto reject = [&]([[maybe_unused]] const std::string_view reason,
                            const cuphyStatus_t status,
                            [[maybe_unused]] const std::size_t groupIndex = MAX_N_USER_GROUPS_SUPPORTED) {
#ifdef NVIPC_FMTLOG_ENABLE
        const cuphyPuschRxUeGrpPrms_t emptyGroup{};
        const auto& group = groupIndex < nUeGrps && groupIndex < pDrvdUeGrpPrmsCpu.size()
            ? pDrvdUeGrpPrmsCpu[groupIndex] : emptyGroup;
        logSetupFailure(false, reason, status, groupIndex, group, m_chEstSettings, nUeGrps,
                        pDrvdUeGrpPrmsCpu.size(), pDrvdUeGrpPrmsGpu.size(), maxDmrsMaxLen, strm);
#endif
        return status;
    };
    if (!pKernelBuilder) {
        return reject("null_kernel_builder", CUPHY_STATUS_INVALID_ARGUMENT);
    }
    if (strm == nullptr || strm == cudaStreamLegacy || strm == cudaStreamPerThread) {
        return reject("default_cuda_stream", CUPHY_STATUS_INVALID_ARGUMENT);
    }

    // PUSCH group capacity is independent of ML's layer-sample capacity.
    if (nUeGrps == 0
        || pDrvdUeGrpPrmsCpu.size() < nUeGrps
        || pDrvdUeGrpPrmsGpu.size() < nUeGrps) {
        return reject("invalid_group_count", CUPHY_STATUS_INVALID_ARGUMENT);
    }
    const auto validation = MlBasedBatchAssembler::validateGroups(pDrvdUeGrpPrmsCpu, nUeGrps);
    if (validation != CUPHY_STATUS_SUCCESS) {
        return validation;
    }
    for (std::size_t groupIndex = 0; groupIndex < nUeGrps; ++groupIndex) {
        const auto& group = pDrvdUeGrpPrmsCpu[groupIndex];
        if ((group.enableTfPrcd != 0 && m_chEstSettings.enableDftSOfdm == 0)
            || (group.enablePerPrgChEst != 0 && m_chEstSettings.enablePerPrgChEst == 0)) {
            return reject("pipeline_feature_mismatch", CUPHY_STATUS_INVALID_ARGUMENT, groupIndex);
        }
        const auto& rx = group.tInfoDataRx;
        if (rx.pAddr == nullptr || !validMlBasedTensorStrides(
                std::array<int32_t, 3>{rx.strides[0], rx.strides[1], rx.strides[2]},
                std::array<uint32_t, 3>{(static_cast<uint32_t>(group.startPrb) + group.nPrb) * 12U,
                                       OFDM_SYMBOLS_PER_SLOT, group.nRxAnt})
            || maxDmrsMaxLen < group.dmrsMaxLen || maxDmrsMaxLen > 2) {
            return reject("invalid_datarx_or_max_dmrs", CUPHY_STATUS_INVALID_ARGUMENT, groupIndex);
        }
        const auto rxType = group.tInfoDataRx.elemType, hType = group.tInfoHEst.elemType;
        if (rxType != pDrvdUeGrpPrmsCpu[0].tInfoDataRx.elemType
            || hType != pDrvdUeGrpPrmsCpu[0].tInfoHEst.elemType) {
            return reject("mixed_tensor_types", CUPHY_STATUS_NOT_SUPPORTED, groupIndex);
        }
        if ((rxType != CUPHY_C_16F && rxType != CUPHY_C_32F)
            || (hType == CUPHY_C_16F && rxType != CUPHY_C_16F)) {
            return reject("no_conventional_tensor_specialization", CUPHY_STATUS_NOT_SUPPORTED, groupIndex);
        }
    }

    auto ret = pKernelBuilder->build(pDrvdUeGrpPrmsCpu,
                                     pDrvdUeGrpPrmsGpu,
                                     nUeGrps,
                                     maxDmrsMaxLen,
                                     m_chEstSettings.enableDftSOfdm,
                                     m_chEstSettings.chEstAlgo,
                                     m_chEstSettings.enableMassiveMIMO,
                                     m_chEstSettings.enablePerPrgChEst,
                                     pPreEarlyHarqWaitKernelStatusGpu,
                                     pPostEarlyHarqWaitKernelStatusGpu,
                                     waitTimeOutPreEarlyHarqUs,
                                     waitTimeOutPostEarlyHarqUs,
                                     enableCpuToGpuDescrAsyncCpy,
                                     ppDynDescrsCpu,
                                     ppDynDescrsGpu,
                                     &m_startKernels,
                                     m_chestGraphMgr->getLaunchCfgs(),
                                     m_chestGraphMgr->fullSlotPreLaunchIdx(),
                                     enableEarlyHarqProc,
                                     enableFrontLoadedDmrsProc,
                                     enableDeviceGraphLaunch,
                                     pSubSlotDeviceGraphExec,
                                     pFullSlotDeviceGraphExec,
                                     pWaitKernelLaunchCfgsPreSubSlot,
                                     pWaitKernelLaunchCfgsPostSubSlot,
                                     pDglKernelLaunchCfgsPreSubSlot,
                                     pDglKernelLaunchCfgsPostSubSlot,
                                     strm);
    if (ret != CUPHY_STATUS_SUCCESS) {
        return reject("kernel_builder_failed", ret);
    }

    ret = m_adapter->setup(pDrvdUeGrpPrmsCpu, pDrvdUeGrpPrmsGpu, nUeGrps, strm);
    if (ret == CUPHY_STATUS_SUCCESS) {
        const auto route = !m_adapter->hasMlSamples() ? MlBasedFullSlotRoute::mmseOnly
                           : m_adapter->needsMmseFallback() ? MlBasedFullSlotRoute::mmseThenMl
                                                          : MlBasedFullSlotRoute::mlOnly;
        m_chestGraphMgr->setFullSlotRoute(route);
        m_earlyHarqGraph->setRoute(route);
        m_chestGraphMgr->setActivePlanMask(m_adapter->activePlanMask());
        m_earlyHarqGraph->setActivePlanMask(m_adapter->activePlanMask());
    }
    return ret;
}

void MlBasedPuschRxChEst::setEarlyHarqModeEnabled(const bool earlyHarqModeEnabled) {
    m_chestStream->setEarlyHarqModeEnabled(earlyHarqModeEnabled);
}

IChestGraphNodes& MlBasedPuschRxChEst::chestGraph() { return m_chestGraphMgr->asChest(); }
IChestStream& MlBasedPuschRxChEst::chestStream() { return *m_chestStream; }
IChestSubSlotNodes& MlBasedPuschRxChEst::earlyHarqGraph()
{
    return *m_earlyHarqGraph;
}
IChestSubSlotNodes& MlBasedPuschRxChEst::frontDmrsGraph() { return *m_frontDmrsGraph; }
pusch::IStartKernels& MlBasedPuschRxChEst::startKernels() { return m_startKernels; }

} // namespace ch_est
