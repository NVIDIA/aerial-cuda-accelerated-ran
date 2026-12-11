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

#if !defined(PRACH_RECEIVER_HPP_INCLUDED_)
#define PRACH_RECEIVER_HPP_INCLUDED_

// Supported IFFT sizes for PRACH. These must be powers of 2 for the cuFFTDx implementation. The
// fused front-end is instantiated once per size and launched once per size that is actually present
// in the batch, because a cell's preamble format (and hence Nfft) is fixed by its broadcast
// prach-ConfigurationIndex and different cells in one slot may differ. Adding a size means adding an
// instantiation in launch_fused_frontend_size().
constexpr static uint32_t PRACH_SUPPORTED_FFT_SIZES[] = { 256u, 1024u };
constexpr static uint32_t PRACH_NUM_SUPPORTED_FFT_SIZES =
    sizeof(PRACH_SUPPORTED_FFT_SIZES) / sizeof(PRACH_SUPPORTED_FFT_SIZES[0]);

constexpr static uint32_t PRACH_NUM_NON_COHERENT_COMBINING_GROUPS = 1;

constexpr static uint32_t PRACH_MAX_NUM_PREAMBLES = 64;

// enum used as index into graph node container
enum GraphNodeType
{
    SearchPDPNode = 0,          // also finalises RSSI (stage 2) and publishes it to pinned memory
    RssiPerAntennaNode,         // stage 1: one CTA per (antenna, occasion) power sum
    FusedFrontendNode           // fused front-end: correlation + IFFT + magnitude + PDP reduction.
                                // FusedFrontendNode + i is the node for PRACH_SUPPORTED_FFT_SIZES[i],
                                // so this must stay last in the enum.
};

constexpr static uint32_t PRACH_NUM_GRAPH_NODES =
    GraphNodeType::FusedFrontendNode + PRACH_NUM_SUPPORTED_FFT_SIZES;

template<typename Tscalar>
struct prach_pdp_t 
{
    Tscalar power;   // averaged power
    Tscalar max;     // peak power 
    int loc;        // peak location
};

template<typename Tscalar>
struct prach_det_t 
{
    Tscalar power[CUPHY_PRACH_RX_NUM_PREAMBLE];     // array for detected peak power 
    int prmbIdx[CUPHY_PRACH_RX_NUM_PREAMBLE];      // array for detected preamble index
    int loc[CUPHY_PRACH_RX_NUM_PREAMBLE];          // array for detected peak location
    int Ndet;                       // number of detected preambles
};

#if defined(__cplusplus)
extern "C" {
#endif /* defined(__cplusplus) */

/**
 * @brief Intermediate structure generated from cuphyPrachCellStatPrms_t needed for for PRACH receiver processing.
 */
struct PrachParams
{
    uint32_t N_CS;       /*!< Cyclic shift step */
    uint32_t uCount;     /*!< number of u for preamble search */
    uint32_t L_RA;       /*!< length of preamble sequence */
    uint32_t N_rep;      /*!< number of preamble repetition */
    uint32_t delta_f_RA; /*!< subcarrier spacing (Hz) for PRACH */
    uint32_t N_ant;      /*!< number of antennas */
    uint32_t mu;         /*!< numerology */
    uint32_t Nfft;       /*!< FFT size */
    uint32_t N_nc;       /*!< number of non-coherent combining for repetitve preamble */
    uint32_t kBar;       /*!< number of guard subcarriers */
};

/**
 * @brief Per occasion Intermediate structure generated from cuphyPrachOccaStatPrms_t needed for for PRACH receiver processing.
 */
struct PrachInternalStaticParamPerOcca
{
    PrachParams prach_params;
    cuphy::buffer<float, cuphy::device_alloc> prach_workspace_buffer;
    cuphy::buffer<__half2, cuphy::device_alloc> d_y_u_ref;
    uint8_t  enableUlRxBf;
};

/**
 * @brief Per occasion Intermediate structure on device generated from cuphyPrachOccaStatPrms_t needed for for PRACH receiver processing.
 */
struct PrachDeviceInternalStaticParamPerOcca
{
    PrachParams prach_params;
    float* prach_workspace_buffer;
    __half2* d_y_u_ref;
    uint8_t  enableUlRxBf;
};

/**
 * @brief Per cell Intermediate structure on device generated from cuphyPrachDynPrms_t needed for for PRACH receiver processing.
 */
struct PrachInternalDynParamPerOcca
{
    __half2* dataRx;
    uint16_t occaPrmStatIdx; /*!< Index to occasion-static parameter information */
    uint16_t occaPrmDynIdx;  /*!< Index to occasion-dynamic parameter information */
    float thr0;
    uint16_t nUplinkStreams;
};

/** @brief: Create initial CUDA graph with some default values as parameters which can be changed later
 *  @return cuphy status
 */
cuphyStatus_t cuphyPrachCreateGraph(cudaGraph_t* graph, cudaGraphExec_t* graphInstance, std::vector<cudaGraphNode_t>& nodes,  cudaStream_t strm,
                                    const PrachInternalDynParamPerOcca* d_dynParam,
                                    const PrachDeviceInternalStaticParamPerOcca* d_staticParam,
                                    const PrachInternalStaticParamPerOcca* h_staticParam,
                                    uint32_t* num_detectedPrmb_addr,
                                    uint32_t* prmbIndex_estimates_addr,
                                    float* prmbDelay_estimates_addr,
                                    float* prmbPower_estimates_addr,
                                    float* ant_rssi_addr,
                                    float* rssi_addr,
                                    float* interference_addr,
                                    uint16_t nTotCellOcca,
                                    uint16_t nMaxOccasions,
                                    uint16_t maxAntenna,
                                    int max_zoneSizeExt,
                                    std::vector<char>& activeOccasions,
                                    uint cudaDeviceArch);

/** @brief: Update CUDA graph in case any of dynamic parameters changed
 *  @return cuphy status
 */
cuphyStatus_t cuphyPrachUpdateGraph(cudaGraphExec_t graphInstance, std::vector<cudaGraphNode_t>& nodes,
                                    const PrachInternalDynParamPerOcca* d_dynParam,
                                    const PrachDeviceInternalStaticParamPerOcca* d_staticParam,
                                    const PrachInternalDynParamPerOcca* h_dynParam,
                                    const PrachInternalStaticParamPerOcca* h_staticParam,
                                    uint32_t* num_detectedPrmb_addr,
                                    uint32_t* prmbIndex_estimates_addr,
                                    float* prmbDelay_estimates_addr,
                                    float* prmbPower_estimates_addr,
                                    float* ant_rssi_addr,
                                    float* rssi_addr,
                                    float* interference_addr,
                                    uint32_t*& prev_num_detectedPrmb_addr,
                                    uint32_t*& prev_prmbIndex_estimates_addr,
                                    float*& prev_prmbDelay_estimates_addr,
                                    float*& prev_prmbPower_estimates_addr,
                                    float*& prev_ant_rssi_addr,
                                    float*& prev_rssi_addr,
                                    float*& prev_interference_addr,
                                    uint16_t nTotCellOcca,
                                    uint16_t& nPrevOccaProc,
                                    uint16_t nOccaProc,
                                    uint16_t maxAntenna,
                                    int max_zoneSizeExt,
                                    std::vector<char>& activeOccasions,
                                    std::vector<char>& prevActiveOccasions,
                                    uint cudaDeviceArch);

/** @brief: Launch CUDA graph with all PRACH receiver kernels that do processing at receive end of PRACH.
 *  @return cuphy status
 */
cuphyStatus_t cuphyPrachLaunchGraph(cudaGraphExec_t graphInstance, cudaStream_t strm);

/** @brief: Launch PRACH receiver kernels that do processing at receive end of PRACH.
 *  @return cuphy status
 */
cuphyStatus_t cuphyPrachReceiver(const PrachInternalDynParamPerOcca* d_dynParam,
                                const PrachDeviceInternalStaticParamPerOcca* d_staticParam,
                                const PrachInternalDynParamPerOcca* h_dynParam,
                                const PrachInternalStaticParamPerOcca* h_staticParam,
                                uint32_t* num_detectedPrmb_addr,
                                uint32_t* prmbIndex_estimates_addr,
                                float* prmbDelay_estimates_addr,
                                float* prmbPower_estimates_addr,
                                float* ant_rssi_addr,
                                float* rssi_addr,
                                float* interference_addr,
                                uint16_t nOccaProc,
                                uint16_t maxAntenna,
                                int max_zoneSizeExt,
                                uint cudaDeviceArch,
                                cudaStream_t strm);

#if defined(__cplusplus)
} /* extern "C" */

/** @brief: bytes of prach_workspace_buffer required for one occasion.
 *
 *  The single definition of the workspace layout, shared by the allocation in prach_rx.cpp and by
 *  the unit tests. Keeping the two in one place matters: the layout has changed twice (the FFT
 *  region went away with the fused front-end, and the RSSI partials region came and went), and each
 *  time a duplicated copy in the tests had to be found and updated separately.
 *
 *  In-memory order is d_pdp, d_det, d_ant_rssi, d_rssiLin (see prach_search_pdp); the terms below
 *  are a total, so they are not listed in that order. All of it is fp32: the detection math is
 *  always carried out in fp32, and the fused front-end keeps the transform in registers and shared
 *  memory, so no FFT region is allocated at all.
 */
inline size_t prachWorkspaceBytes(const PrachParams& prm)
{
    const size_t pdp_buffer_elements = static_cast<size_t>(CUPHY_PRACH_RX_NUM_PREAMBLE) * prm.N_ant;
    return (sizeof(float)                                      // d_rssiLin  : linear RSSI, one per occasion
            + sizeof(float) * prm.N_ant                        // d_ant_rssi : per-antenna RSSI (linear from
                                                               //              stage 1, dB after stage 2)
            + pdp_buffer_elements * sizeof(prach_pdp_t<float>) // d_pdp      : PDP, N_ant x CUPHY_PRACH_RX_NUM_PREAMBLE
            + sizeof(prach_det_t<float>));                     // d_det      : detection results
}

/** @brief: the same size as the float count prach_workspace_buffer is allocated in. */
inline size_t prachWorkspaceFloats(const PrachParams& prm)
{
    return (prachWorkspaceBytes(prm) + sizeof(float) - 1) / sizeof(float);
}
#endif /* defined(__cplusplus) */
#endif // PRACH_RECEIVER_HPP_INCLUDED_
