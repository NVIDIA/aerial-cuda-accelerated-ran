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

#if !defined(CH_EST_HPP_INCLUDED_)
#define CH_EST_HPP_INCLUDED_

#include "tensor_desc.hpp"
#include "cuphy.hpp"
#include <array>
#include <unordered_map>

#include "IModule.hpp"
#include "pusch_start_kernels.hpp"
#include "ch_est_graph_mgr.hpp"
#include "ch_est_types.hpp"
#include "ch_est_settings.hpp"
#include "ch_est_stream.hpp"

namespace ch_est
{
/**
 * Populate static tensors used by the conventional multistage-MMSE kernels.
 *
 * Alternate full-slot estimators still require these tensors when Early-HARQ
 * or front-loaded-DMRS sub-slot processing uses the conventional secondary
 * kernel.
 * @param[in] settings Input channel-estimator configuration.
 * @param[out] ppStatDescrsCpu Target CPU tensor descriptor span to populate.
 */
void populatePuschRxChEstMmseStatDescrs(
    const cuphyChEstSettings& settings,
    gsl_lite::span<uint8_t*> ppStatDescrsCpu);

/**
 * @brief Preload supported conventional fallback kernels and prepare their launch stack.
 * @param[in] settings Pipeline configuration selecting supported conventional MMSE variants.
 * @return Owned, never-launched executable graph containing deduplicated supported
 * primary and secondary kernels. The caller must retain it for the estimator's
 * lifetime and destroy it with cuGraphExecDestroy() while its CUDA context is alive.
 * @throws ModuleInitializationError If a required conventional specialization is unavailable.
 * @throws cuphy::cuda_driver_exception If kernel resolution, loading, or graph creation/
 * instantiation fails.
 * @note Initialization-only: requires the estimator's CUDA context to be current
 * on the owning initialization thread, before slot processing begins. Does not
 * launch kernels or initialize slot descriptors. Do not call during graph capture
 * or concurrently with slot processing on the same estimator.
 */
[[nodiscard]] CUgraphExec preloadPuschRxChEstMmseKernels(const cuphyChEstSettings& settings);

/**
 * @brief concreate implementation of IKernelBuilder
 * @see IKernelBuilder for API declaration.
 */
class puschRxChEstKernelBuilder final : public IKernelBuilder {
public:
    explicit puschRxChEstKernelBuilder(cuphyPuschChEstAlgoType_t chEstAlgo,
                                       cuphyMemoryFootprint*     pMemoryFootprint,
                                       gsl_lite::span<uint16_t>  preWorkEntriesCpu = {},
                                       gsl_lite::span<uint16_t>  preWorkEntriesGpu = {}) {
        // reserve in unordered map only works for hash buckets, not nodes (key/values pairs)
        m_ChEstHashTable.reserve(MAX_N_USER_GROUPS_SUPPORTED);
        if(chEstPreUsesFusedWorkList(chEstAlgo))
        {
            const bool usesOwnerStorage = !preWorkEntriesCpu.empty() && !preWorkEntriesGpu.empty();
            if(usesOwnerStorage)
            {
                gsl_Expects(preWorkEntriesCpu.size() >= CH_EST_PRE_MAX_WORK_ENTRIES);
                gsl_Expects(preWorkEntriesGpu.size() >= CH_EST_PRE_MAX_WORK_ENTRIES);
                m_pChEstPreWorkEntriesCpu = preWorkEntriesCpu.data();
                m_pChEstPreWorkEntriesGpu = preWorkEntriesGpu.data();
                m_preWorkListIncludedInOwnerCopy = true;
            }
            else
            {
                m_chEstPreWorkEntriesCpu =
                    cuphy::buffer<uint16_t, cuphy::pinned_alloc>{CH_EST_PRE_MAX_WORK_ENTRIES};
                m_chEstPreWorkEntriesGpu =
                    cuphy::buffer<uint16_t, cuphy::device_alloc>{
                        CH_EST_PRE_MAX_WORK_ENTRIES, pMemoryFootprint};
                m_pChEstPreWorkEntriesCpu = m_chEstPreWorkEntriesCpu.addr();
                m_pChEstPreWorkEntriesGpu = m_chEstPreWorkEntriesGpu.addr();
            }
        }
    }

    /**
     * Cache the device SM count for the launch-geometry heuristics.
     * @param[in] nSm SM count (<= 0 is treated as "unknown")
     */
    void setDeviceSmCount(int nSm) final { m_deviceSmCount = (nSm > 0) ? nSm : 0; }

    void init(gsl_lite::span<uint8_t*> ppStatDescrsCpu,
              gsl_lite::span<uint8_t*> ppStatDescrsGpu,
              bool enableCpuToGpuDescrAsyncCpy,
              cudaStream_t strm) final;

    // IKernelBuilder interface
    [[nodiscard]] cuphyStatus_t
    build(gsl_lite::span<cuphyPuschRxUeGrpPrms_t>         pDrvdUeGrpPrmsCpu,
          gsl_lite::span<cuphyPuschRxUeGrpPrms_t>         pDrvdUeGrpPrmsGpu,
          uint16_t                                   nUeGrps,
          uint8_t                                    maxDmrsMaxLen,
          uint8_t                                    enableDftSOfdm,
          uint8_t                                    chEstAlgo,
          uint8_t                                    enableUlRxBf,
          uint8_t                                    enablePerPrgChEst,
          uint8_t*                                   pPreEarlyHarqWaitKernelStatusGpu,
          uint8_t*                                   pPostEarlyHarqWaitKernelStatusGpu,
          uint16_t                                   waitTimeOutPreEarlyHarqUs,
          uint16_t                                   waitTimeOutPostEarlyHarqUs,
          bool                                       enableCpuToGpuDescrAsyncCpy,
          gsl_lite::span<uint8_t*>                        ppDynDescrsCpu,
          gsl_lite::span<uint8_t*>                        ppDynDescrsGpu,
          pusch::IStartKernels*                      pStartKernels,
          gsl_lite::span<cuphyPuschRxChEstLaunchCfgs_t>   launchCfgs,
          uint32_t&                              fullSlotPreLaunchIdx,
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

private:
    friend CUgraphExec preloadPuschRxChEstMmseKernels(const cuphyChEstSettings& settings);

    // kernelSelectL0 -  5 templates (PRB cluster sizes)
    // kernelSelectL1 - 11 templates (Layers, DMRS symbols, DMRS grids)
    // Max # of heterogenous configs needed = 11 * 5 = 55 but capping CUPHY_PUSCH_RX_CH_EST_N_MAX_HET_CFGS to 16
    // @todo: reduce the number of nRxAnt x nLayer and time-domain templates

    template <typename TCompute>
    cuphyStatus_t batch(uint32_t                                 chEstInstIdx,
                        gsl_lite::span<cuphyPuschRxUeGrpPrms_t>       pDrvdUeGrpPrms,
                        uint16_t                       nUeGrps,
                        uint8_t                        enableDftSOfdm,
                        uint8_t                        chEstAlgo,
                        uint8_t                        enablePerPrgChEst,
                        uint32_t&                      nHetCfgs,
                        puschRxChEstDynDescrVec_t&     dynDescrVecCpu);

    template <typename TCompute>
    void kernelSelectL2(uint16_t                        nBSAnts,
                        uint8_t                         nLayers,
                        uint8_t                         nDmrsSyms,
                        uint8_t                         nDmrsGridsPerPrb,
                        uint8_t                         enablePerPrgChEstPerUeg,
                        uint16_t                        nTotalDataPrb,
                        uint8_t                         Nh,
                        uint16_t                        nUeGrps,
                        uint8_t                         enableDftSOfdm,
                        uint8_t                         chEstAlgo,
                        uint8_t                         enablePerPrgChEst,
                        cuphyDataType_t                 dataRxType,
                        cuphyDataType_t                 hEstType,
                        cuphyPuschRxChEstLaunchCfg_t&   launchCfg);

    template <typename TStorage, typename TDataRx, typename TCompute>
    void kernelSelectL1(uint16_t                        nBSAnts,
                        uint8_t                         nLayers,
                        uint8_t                         nDmrsSyms,
                        uint8_t                         nDmrsGridsPerPrb,
                        uint8_t                         enablePerPrgChEstPerUeg,
                        uint16_t                        nTotalDataPrb,
                        uint8_t                         Nh,
                        uint16_t                        nUeGrps,
                        uint8_t                         enableDftSOfdm,
                        uint8_t                         chEstAlgo,
                        uint8_t                         enablePerPrgChEst,
                        cuphyPuschRxChEstLaunchCfg_t&   launchCfg);

    void rkhsKernelSelectL1(uint16_t nTotalDataPrb, cuphyPuschRxChEstLaunchCfg_t&  launchCfg);

    template <typename TStorage,
              typename TDataRx,
              typename TCompute,
              uint32_t N_LAYERS,
              uint32_t N_DMRS_GRIDS_PER_PRB,
              uint32_t N_DMRS_SYMS>
    void kernelSelectL0(uint8_t                         enablePerPrgChEstPerUeg,
                        uint16_t                        nTotalDataPrb,
                        uint16_t                        nUeGrps,
                        uint32_t                        nRxAnt,
                        uint8_t                         enableDftSOfdm,
                        uint8_t                         chEstAlgo,
                        uint8_t                         enablePerPrgChEst,
                        cuphyPuschRxChEstLaunchCfg_t&   launchCfg);


    template <typename TStorage,
              typename TDataRx,
              typename TCompute,
              uint32_t N_LAYERS,
              uint32_t N_DMRS_GRIDS_PER_PRB,
              uint32_t N_DMRS_PRB_IN_PER_CLUSTER,
              uint32_t N_DMRS_INTERP_PRB_OUT_PER_CLUSTER,
              uint32_t N_DMRS_SYMS>
    void windowedChEst(uint16_t                        nTotalDataPrb,
                       uint16_t                        nUeGrps,
                       uint32_t                        nRxAnt,
                       uint8_t                         enabelDftSOfdm,
                       cuphyPuschRxChEstLaunchCfg_t&   launchCfg);


    template <typename TStorage,
              typename TDataRx,
              typename TCompute,
              uint32_t N_LAYERS,
              uint32_t N_PRBS,
              uint32_t N_DMRS_GRIDS_PER_PRB,
              uint32_t N_DMRS_SYMS>
    void smallChEst(uint16_t                        nUeGrps,
                    uint32_t                        nRxAnt,
                    uint8_t                         enabelDftSOfdm,
                    cuphyPuschRxChEstLaunchCfg_t&   launchCfg);

    template <uint32_t N_DMRS_GRIDS_PER_PRB,
              uint32_t N_DMRS_PRB_IN_PER_CLUSTER,
              uint32_t N_DMRS_INTERP_PRB_OUT_PER_CLUSTER>
    void
    computeKernelLaunchGeo(uint16_t nTotalDataPrb,
                           uint16_t nUeGrps,
                           uint32_t nRxAnt,
                           dim3&    gridDim,
                           dim3&    blockDim);

    template <typename TStorage,
              typename TDataRx,
              typename TCompute,
              uint32_t N_LAYERS,
              uint32_t N_DMRS_GRIDS_PER_PRB,
              uint32_t N_DMRS_PRB_IN_PER_CLUSTER,
              uint32_t N_DMRS_INTERP_PRB_OUT_PER_CLUSTER,
              uint32_t N_DMRS_SYMS>
    void multiStageChEst(uint8_t                         enablePerPrgChEstPerUeg,
                         uint16_t                        nTotalDataPrb,
                         uint16_t                        nUeGrps,
                         uint32_t                        nRxAnt,
                         uint8_t                         enableDftSOfdm,
                         uint8_t                         enablePerPrgChEst,
                         cuphyPuschRxChEstLaunchCfg_t&   launchCfg);

    template <typename TStorage,
              typename TDataRx,
              typename TCompute,
              uint32_t N_LAYERS,
              uint32_t N_DMRS_GRIDS_PER_PRB,
              uint32_t N_DMRS_PRB_IN_PER_CLUSTER,
              uint32_t N_DMRS_INTERP_PRB_OUT_PER_CLUSTER,
              uint32_t N_DMRS_SYMS>
    void lsChEst(uint16_t                        nTotalDataPrb,
                 uint16_t                        nUeGrps,
                 uint32_t                        nRxAnt,
                 uint8_t                         enableDftSOfdm,
                 cuphyPuschRxChEstLaunchCfg_t&   launchCfg);

    // class state modified by setup saved in data member
    puschRxChEstKernelArgsArr_t m_kernelArgsArr[CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST]{};

    // Pre has only two physical launch indices: time zero and, for sub-slot modes, the full-slot
    // remainder. Each index points into one region of the dedicated scheduling storage.
    puschRxChEstPreKernelArgsArr_t m_chEstPreKernelArgs[CH_EST_PRE_MAX_N_FUSED_LAUNCHES]{};
    void* m_chEstPreKernelArgPtrs[CH_EST_PRE_MAX_N_FUSED_LAUNCHES]
                                  [CH_EST_PRE_N_MAX_HET_CFGS]{};
    // Time-zero and remainder launches share one packed spatial work list. PUSCH supplies storage
    // inside its dynamic-descriptor bundle; standalone ChEst owns these fallback buffers instead.
    cuphy::buffer<uint16_t, cuphy::pinned_alloc> m_chEstPreWorkEntriesCpu{};
    cuphy::buffer<uint16_t, cuphy::device_alloc> m_chEstPreWorkEntriesGpu{};
    uint16_t* m_pChEstPreWorkEntriesCpu{};
    uint16_t* m_pChEstPreWorkEntriesGpu{};
    bool m_preWorkListIncludedInOwnerCopy{};

    typedef struct _puschRxChEstHetCfg
    {
        CUfunction func{};
        uint16_t   nMaxPrb{}; // Maximum number of PRBs across all UE groups
        uint16_t   nMaxRxAnt{}; // Maximum number of Rx Antenna across all UE groups
        uint16_t   nUeGrps{};
    } puschRxChEstHetCfg_t;
    using puschRxChEstHetCfgArr_t = std::array<puschRxChEstHetCfg_t, CUPHY_PUSCH_RX_CH_EST_ALL_ALGS_N_MAX_HET_CFGS>;
    puschRxChEstHetCfgArr_t m_hetCfgsArr[CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST]{};

    using puschRxChEstHashKey_t = std::tuple<int, int, int, int, int, int, int, int>;

    struct puschRxChEstHash_t
    {
        std::size_t operator()(const puschRxChEstHashKey_t& comb) const
        {
            return std::get<0>(comb) ^ (std::get<1>(comb) * 7) ^
                   (std::get<2>(comb) * 13) ^ (std::get<3>(comb) * 17) ^
                   (std::get<4>(comb) * 31) ^ (std::get<5>(comb) * 63) ^
                   (std::get<6>(comb) * 127) ^ (std::get<7>(comb) * 251);
        }
    };

    struct chEstHashVal
    {
        CUfunction func{};
        int32_t    hetCfgIdx{};

        chEstHashVal() = default;
        chEstHashVal(CUfunction f, int32_t idx)
                : func(f), hetCfgIdx(idx) {};
    };

    using chEstHashMap_t = std::unordered_map<puschRxChEstHashKey_t, chEstHashVal, puschRxChEstHash_t>;

    // used in setup function for channel estimation to check if a het config has been used previously
    chEstHashMap_t m_ChEstHashTable;

    // Device SM count, provided once at component creation (0 = unset -> the per-slot
    // build() falls back to a nominal count).
    int m_deviceSmCount{};
};

/**
 * @brief Class implementation of the channel estimation component
 */
class puschRxChEst final : public IModule
{
public:
    puschRxChEst(const cuphyChEstSettings& chEstSettings,
                 bool earlyHarqModeEnabled);
    puschRxChEst(puschRxChEst const&) = delete;
    puschRxChEst& operator=(puschRxChEst const&) = delete;

    // initialize channel estimator object and static component descriptor
    void init(IKernelBuilder*     pKernelBuilder,
              bool                enableCpuToGpuDescrAsyncCpy,
              gsl_lite::span<uint8_t*> ppStatDescrsCpu,
              gsl_lite::span<uint8_t*> ppStatDescrsGpu,
              cudaStream_t        strm) final;

    // setup object state and dynamic component descriptor in prepration towards execution
    // @todo: replace with new API structures once integrated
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

    static void getDescrInfo(size_t& statDescrSizeBytes, size_t& statDescrAlignBytes, size_t& dynDescrSizeBytes, size_t& dynDescrAlignBytes);

    void setEarlyHarqModeEnabled(bool earlyHarqModeEnabled) final;

    // Set of functions related to the graph management API/abstract interface
    IChestGraphNodes& chestGraph() final;
    IChestStream&     chestStream() final;
    IChestSubSlotNodes& earlyHarqGraph() final;
    IChestSubSlotNodes& frontDmrsGraph() final;
    pusch::IStartKernels& startKernels() final;
private:
    const cuphyChEstSettings&      m_chEstSettings;
    ChannelEstimateGraphMgr        m_chestGraphMgr;
    pusch::StartKernels            m_startKernels;
    ChestStream                    m_chestStream; // Stream CUDA operations
};

} // namespace ch_est

#endif // !defined(CH_EST_HPP_INCLUDED_)
