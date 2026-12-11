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

#pragma once
#if !defined(SLOT_COMMAND_API_HPP_INCLUDED_)
#define SLOT_COMMAND_API_HPP_INCLUDED_

#include <gsl-lite/gsl-lite.hpp>
#include <array>
#include <chrono>
#include <vector>
#include <cstdint>
#include <memory>
#include <functional>
#include <algorithm>
#include <utility>
#include <cstring>
#include <atomic>
#include <stdio.h>

#include "nv_ipc.h"

#include "cuphy_api.h"
#include "cuphy.h"
#include "memtrace.h"

#include "aerial-fh-driver/oran.hpp"

/// Maximum DL eAxC IDs including mMIMO
#define MAX_DL_EAXCIDS 32 //TODO: Investigate why reducing to 16 causes more sendCplane timing check errors

/// Packed attribute for structure alignment
#define __sc_packed __attribute__((__packed__))
#define PRB_INFO_ARRAY
/// Number of TX ports
#define NUM_TX_PORT 16
/// Number of RX ports
#define NUM_RX_PORT 16
/**
 * @brief Slot command API namespace
 *
 * Contains data structures and constants for managing PHY slot commands,
 * including PDSCH, PUSCH, PDCCH, PUCCH, PRACH, SRS, CSI-RS, and SSB.
 */
struct ReleasedHarqBufferInfo;
namespace slot_command_api
{

using namespace std::chrono;

/// Maximum cells per cell group
inline constexpr int MAX_CELLS_PER_CELL_GROUP = 48;

/// Maximum PDCCH PDUs per cell (needed for per-PDU management vectors)
inline constexpr int MAX_PDCCH_PDUS_PER_CELL = 20;

#ifdef ENABLE_64C
inline constexpr int MAX_PUSCH_UE_GROUPS = MAX_N_USER_GROUPS_SUPPORTED;              ///< Maximum PUSCH UE groups
inline constexpr int MAX_PUSCH_UE_PER_TTI = MAX_N_TBS_PER_CELL_GROUP_SUPPORTED;     ///< Maximum PUSCH UEs per TTI
#elif defined(ENABLE_20C)
/// ENABLE_20C carries MAX_CELLS_PER_SLOT = 32 (see cuphy.h), so the old 160 (20 cells x 8
/// UEs) no longer covers the cell ceiling: a 32-cell slot scheduling 8 PUSCH UEs per cell
/// needs 256, and PuschPduParser drops every PDU past the cap. Must stay equal to cuPHY's
/// MAX_N_USER_GROUPS_SUPPORTED / MAX_N_TBS_PER_CELL_GROUP_SUPPORTED, or a slot that clears
/// this cap is simply rejected further down in cuPHY.
inline constexpr int MAX_PUSCH_UE_GROUPS = 256;   ///< Maximum PUSCH UE groups (32-cell config)
inline constexpr int MAX_PUSCH_UE_PER_TTI = 256;  ///< Maximum PUSCH UE per TTI (32-cell config)
#else
/// 20 cells x 8 PUSCH UEs = 160; sized for the 20-cell fallback tier.
inline constexpr int MAX_PUSCH_UE_GROUPS = 160;   ///< Maximum PUSCH UE groups (20-cell config)
inline constexpr int MAX_PUSCH_UE_PER_TTI = 160;  ///< Maximum PUSCH UE per TTI (20-cell config)
#endif
inline constexpr int MAX_PUSCH_UES_PER_GROUP = CUPHY_PUSCH_RX_MAX_N_UE_PER_UE_GROUP;
static_assert(MAX_PUSCH_UE_GROUPS <= MAX_N_USER_GROUPS_SUPPORTED);
static_assert(MAX_PUSCH_UE_PER_TTI <= MAX_N_TBS_PER_CELL_GROUP_SUPPORTED);
static_assert(MAX_PUSCH_UE_GROUPS >= MAX_PUSCH_UE_PER_TTI);
inline constexpr int MAX_NUM_PRGS_DBF=273;  ///< Maximum number of PRGs for dynamic beamforming
inline constexpr int MAX_NUM_PRGS=10;       ///< Maximum number of PRGs

/// Keeping it separate constant in case there is asymmetry between DL and UL
#ifdef ENABLE_64C
inline constexpr int MAX_PDSCH_UE_GROUPS = PDSCH_MAX_UE_GROUPS_PER_CELL_GROUP;  ///< Maximum PDSCH UE groups
inline constexpr int MAX_PDSCH_UE_PER_TTI = PDSCH_MAX_UES_PER_CELL_GROUP;      ///< Maximum PDSCH UEs per TTI
#else
inline constexpr int MAX_PDSCH_UE_GROUPS = 192;   ///< Maximum PDSCH UE groups (default config)
inline constexpr int MAX_PDSCH_UE_PER_TTI = 192;  ///< Maximum PDSCH UE per TTI (default config)
#endif
inline constexpr int MAX_PDSCH_UES_PER_GROUP = MAX_DL_LAYERS;
static_assert(MAX_PDSCH_UE_PER_TTI <= PDSCH_MAX_UES_PER_CELL_GROUP);
/// Maximum PDSCH UE codewords per TTI (TODO: For SU-MIMO or MU-MIMO with > 4 layers per UE, 2 CW is needed)
inline constexpr int MAX_PDSCH_UE_CW_PER_TTI = MAX_PDSCH_UE_PER_TTI;
inline constexpr uint MAX_DCI_PAYLOAD_LENGTH_BITS = 45;  ///< Maximum DCI payload length in bits

inline constexpr int MAX_PUCCH_UE_PER_TTI = 64;         ///< Maximum PUCCH UE per TTI
inline constexpr int MAX_SSB_BLOCKS_PER_SLOT = 3;       ///< Maximum SSB blocks per slot
inline constexpr int MAX_PRACH_MAX_OCCASIONS_PER_CELL = 4;  ///< Maximum PRACH occasions per cell
inline constexpr int MAX_PRACH_OCCASIONS_PER_SLOT = (MAX_PRACH_MAX_OCCASIONS_PER_CELL * MAX_CELLS_PER_SLOT);  ///< Maximum PRACH occasions per slot
inline constexpr int MAX_CSIRS_OCCASIONS_PER_SLOT = 64; ///< Maximum CSI-RS occasions per slot
inline constexpr int MAX_SRS_UE_PER_TTI = 16;           ///< Maximum SRS UE per TTI
/// Maximum resource blocks for SRS transmission (Table 6.4.1.4.3-1: Csrs index = 61/62/63 & Bsrs = 0)
inline constexpr int MAX_RB_FOR_SRS_TRANS = 272;
inline constexpr int MIN_PRG_SIZE = 1;                   ///< Minimum PRG size
inline constexpr int NUM_GNB_TX_RX_ANT_PORTS = 64;      ///< Number of gNB TX/RX antenna ports

inline constexpr int MAX_NUM_DIGBFI = 32;  ///< Maximum number of digital beamforming interfaces

inline constexpr int IQ_REPR_FP32_COMPLEX = 2;  ///< IQ representation FP32 complex
/**
 * Maximum MU-MIMO layers
 * Up to 8 DL layers (16 layers not supported)
 * Up to 4 UL layers (8 layers not supported)
 * Up to 4 layers/UE DL (or UL) SU-MIMO
 */
// Compile-time worst-case; dynamic sizing uses max_dl_antenna_ports at use sites.
inline constexpr int MAX_MU_MIMO_LAYERS = 32;
/** Compile-time maximum BFW coefficient layers per UE group. Runtime sizing uses PhyDriverCtx::getMaxDlAntennaPorts() / getMaxUlAntennaPorts(). */
inline constexpr int BFW_COEF_COMP_N_MAX_LAYERS_PER_USER_GRP = 32;
inline constexpr int MAX_PORTS_FOR_STATIC_BF = 32;   ///< Maximum ports for static beamforming
inline constexpr int MAX_DL_UL_BF_UE_PER_TTI = 8;    ///< Maximum DL/UL beamforming UE per TTI
/// Maximum pduIndex identities stored per BFW UE group.
inline constexpr int MAX_BFW_PDU_IDENTITY_PER_GROUP = 16;
inline constexpr int MAX_DL_UL_BF_UE_GROUPS = CUPHY_BFW_COEF_COMP_N_MAX_USER_GRPS;  ///< Maximum DL/UL BF UE groups
inline constexpr int MAX_B_SRS_INDEX = 4;             ///< Maximum B SRS index
inline constexpr int MAX_SRS_SYM = 4;                 ///< Maximum SRS symbols
inline constexpr int MAX_BFW_COFF_STORE_INDEX = 4;   ///< Maximum beamforming coefficient store index
inline constexpr int MAX_STATIC_BFW_COFF_STORE_INDEX = 32;  ///< Maximum static BFW coefficient store index
inline constexpr int MAX_N_BUNDLE = 276;              ///< Maximum N bundles
inline constexpr int MAX_PUCCH_FORMAT = 5;            ///< Maximum PUCCH format
/// Maximum SRS indications per slot (for 16 SRS PDUs in UL_TTI_REQ and nvIPC bufflen as 576000)
inline constexpr int MAX_SRS_IND_PER_SLOT = 24;

inline constexpr int  MAX_SRS_CHEST_BUFFERS_PER_CELL = 1024;
inline constexpr int  MAX_SRS_CHEST_BUFFERS_PER_4T4R_CELL = 256;
// TBD: Change to max cells once we support mutiple Cells with MU-MIMO
inline constexpr uint32_t MAX_CELLS_MU_MIMO_ENABLE = 9;
inline constexpr uint32_t MAX_SRS_PDU_PER_SLOT = 128;
inline constexpr uint32_t MAX_SRS_CHEST_BUFFERS = MAX_CELLS_MU_MIMO_ENABLE * MAX_SRS_CHEST_BUFFERS_PER_CELL;
inline constexpr int MAX_CPLANE_SPLIT = 4;
inline constexpr int MAX_AP_PER_SLOT_SRS = 64;
inline constexpr int MAX_STATIC_BFW_BEAM_ID = 1024;
inline constexpr int L2A_PROCESSING_DELTA = 2;
inline constexpr int MIN_SRS_PROCESSING_TIME_SLOTS = 1;
inline constexpr int MAX_SRS_PROCESSING_TIME_SLOTS = 11;
#ifdef ENABLE_64C
inline constexpr uint32_t MAX_ALLOWED_PDSCH_PDUS_PER_SLOT = 320;
#else
inline constexpr uint32_t MAX_ALLOWED_PDSCH_PDUS_PER_SLOT = 256;
#endif

/**
 * @brief O-RAN slot indication structure
 *
 * Represents slot timing in O-RAN format with frame ID, subframe ID, and slot ID.
 */
struct oran_slot_ind final
{
    uint8_t oslotid_;    ///< O-RAN slot ID (0-1)
    uint8_t osfid_;      ///< O-RAN subframe ID (0-9)
    uint8_t oframe_id_;  ///< O-RAN frame ID (0-255)
    uint8_t padding;     ///< Padding for alignment
};

/**
 * @brief 3GPP slot indication structure
 *
 * Represents slot timing with SFN, slot number, and optional timing tick information.
 */
struct slot_indication final
{
    uint64_t tick_;      ///< Timing tick in nanoseconds
    uint64_t t0_;        ///< Reference time T0
    uint16_t sfn_;       ///< System Frame Number (0-1023)
    uint16_t slot_;      ///< Slot number within frame
    bool t0_valid_;      ///< Flag indicating if T0 is valid

    /// Default constructor
    slot_indication(): sfn_(0), slot_(0),tick_(0),t0_(0),t0_valid_(false) { }

    /**
     * @brief Constructor with SFN, slot, and tick
     * @param sfn System Frame Number
     * @param slot Slot number
     * @param tick Timing tick
     */
    explicit slot_indication(const uint16_t sfn, const uint16_t slot, const uint64_t tick):
        sfn_(sfn), slot_(slot), tick_(tick), t0_(0), t0_valid_(false) {
    }
};

/**
 * @brief Convert 3GPP slot indication to O-RAN format
 * @param slot_ind 3GPP slot indication
 * @return O-RAN slot indication
 */
[[nodiscard]] inline oran_slot_ind to_oran_slot_format(const slot_indication & slot_ind)
{
    oran_slot_ind ind;
    ind.oframe_id_ = slot_ind.sfn_ % 256;
    ind.osfid_ = slot_ind.slot_/ 2;
    ind.oslotid_ = slot_ind.slot_ % 2;

    return ind;
}

/**
 * @brief Slot type enumeration for TDD configuration
 */
enum slot_type {
    SLOT_NONE = 0,      ///< No transmission
    SLOT_UPLINK = 1,    ///< Uplink slot
    SLOT_DOWNLINK = 2,  ///< Downlink slot
    SLOT_SPECIAL = 3    ///< Special slot (mixed UL/DL)
};

/**
 * @brief Physical channel type enumeration
 *
 * Ordered with downlink channels first, followed by uplink channels.
 */
enum channel_type {
    NONE = UINT32_MAX,  ///< No channel
    PDSCH_CSIRS = 0,    ///< PDSCH with CSI-RS
    PDSCH = 1,          ///< Physical Downlink Shared Channel
    CSI_RS = 2,         ///< Channel State Information Reference Signal
    PDSCH_DMRS = 3,     ///< PDSCH Demodulation Reference Signal
    PBCH = 4,           ///< Physical Broadcast Channel
    SSB_PBCH_DMRS = 5,  ///< SSB PBCH DMRS
    PDCCH_DL = 6,       ///< Physical Downlink Control Channel (DL)
    PDCCH_UL = 7,       ///< Physical Downlink Control Channel (UL grant)
    PDCCH_DMRS = 8,     ///< PDCCH DMRS
    PUSCH = 9,          ///< Physical Uplink Shared Channel
    PUCCH = 10,         ///< Physical Uplink Control Channel
    PRACH = 11,         ///< Physical Random Access Channel
    SRS = 12,           ///< Sounding Reference Signal
    BFW = 13,           ///< Beamforming Weights
    PUSCH_ULPI = 14,    ///< ULPI-A equalized PUSCH (DMRS-BF-EQ split, separate Ta4 window)
    CHANNEL_MAX = 15    ///< Maximum channel type value
};

/**
 * @brief SSB PBCH component enumeration
 */
enum class ssb_pbch: uint8_t {
    PSS = 0,        ///< Primary Synchronization Signal
    SSS = 1 ,       ///< Secondary Synchronization Signal
    DMRS_DATA = 2   ///< DMRS and PBCH data
};

/**
 * @brief Beamforming weight type
 */
enum bfw_type {
    DL_BFW = 0,     ///< Downlink beamforming weights
    UL_BFW = 1,     ///< Uplink beamforming weights
    BFW_NONE        ///< No beamforming weights
};

/**
 * @brief CSI report type enumeration
 */
enum report_type{
    REPORT_TYPE_CODEBOOK = 0,       ///< Codebook-based report
    REPORT_TYPE_NON_CODEBOOK = 1,   ///< Non-codebook based report
    REPORT_MAX                      ///< Maximum report type value
};

/**
 * @brief Beamforming coefficient memory state flags
 */
enum bfw_coeff_flag_info_t
{
    BFW_COFF_MEM_FREE = 0,              ///< Memory is free
    BFW_COFF_MEM_BUSY = 1,             ///< Memory is busy
    BFW_COFF_MEM_BUSY_TO_BE_USED = 2    ///< Memory is busy but will be used
};

/**
 * @brief Boolean flag enumeration
 */
enum bool_flag_info_t
{
    NV_FALSE = 0,   ///< False value
    NV_TRUE = 1     ///< True value
};

/**
 * @brief SRS channel estimation buffer state
 */
enum srsChestBuffState {
    SRS_CHEST_BUFF_INIT = 0,        ///< Buffer initialized
    SRS_CHEST_BUFF_REQUESTED = 1,   ///< Buffer requested
    SRS_CHEST_BUFF_READY = 2,       ///< Buffer ready for use
    SRS_CHEST_BUFF_NONE = 3         ///< No buffer state
};

/**
 * @brief PDU index and RNTI list information
 *
 * Associates a PDU index with its corresponding Radio Network Temporary Identifier.
 */
struct pdu_idx_rnti_list_info_t
{
    uint16_t pdu_idx;   ///< PDU index
    uint16_t rnti;      ///< Radio Network Temporary Identifier
};


/**
 * @brief Beamforming coefficient memory information
 *
 * Manages memory buffers for beamforming coefficients, including
 * host and device buffer pointers organized by UE groups.
 */
struct bfw_coeff_mem_info_t
{
    uint8_t slotIndex;      ///< Slot index for buffer rotation
    uint16_t sfn;           ///< System Frame Number
    uint16_t slot;          ///< Slot number
    uint16_t nGnbAnt;       ///< Number of gNB antennas
    uint8_t header_size;    ///< Size of header in bytes
    uint8_t* header;        ///< Pointer to header buffer
    uint32_t buff_size;     ///< Total buffer size
    uint32_t buff_chunk_size;  ///< Size of each buffer chunk
    uint8_t num_buff_chunk_busy;  ///< Number of busy buffer chunks
    /// PDU index and RNTI list for each UE group (indexed by FAPI pduIndex)
    pdu_idx_rnti_list_info_t pdu_idx_rnti_list[MAX_DL_UL_BF_UE_GROUPS][MAX_BFW_PDU_IDENTITY_PER_GROUP];
    /// Host buffer pointers for each UE group
    uint8_t* buff_addr_chunk_h[MAX_DL_UL_BF_UE_GROUPS];
    /// Device (GPU) buffer pointers for each UE group
    uint8_t* buff_addr_chunk_d[MAX_DL_UL_BF_UE_GROUPS];
};

/**
 * @brief Slot information structure
 *
 * Combines slot type (UL/DL/special) with 3GPP timing information.
 */
struct slot_info
{
    slot_type type;             ///< Slot type (UL/DL/special)
    slot_indication slot_3gpp;  ///< 3GPP slot timing information

    void set_downlink(const slot_indication& si) { type = SLOT_DOWNLINK; slot_3gpp = si; }
    void set_uplink(const slot_indication& si)   { type = SLOT_UPLINK;   slot_3gpp = si; }
};

/**
 * @brief Base channel parameters structure
 *
 * Contains cell index mappings used by all channel types.
 */
struct ch_params
{
    std::vector<int32_t> cell_index_list;      ///< Logical cell indices
    std::vector<int32_t> phy_cell_index_list;  ///< Physical cell indices
};

struct pusch_params : public ch_params
{
    uint32_t ue_tb_size[MAX_PUSCH_UE_PER_TTI];
    uint16_t forcedNumCsi2Bits;
    cuphyPuschCellGrpDynPrm_t cell_grp_info;
    cuphyPuschCellDynPrm_t cell_dyn_info[MAX_CELLS_PER_CELL_GROUP];
    cuphyPuschUeGrpPrm_t ue_grp_info[MAX_PUSCH_UE_GROUPS];
    cuphyPuschDmrsPrm_t ue_dmrs_info[MAX_PUSCH_UE_GROUPS];
    cuphyPuschUePrm_t ue_info[MAX_PUSCH_UE_PER_TTI];
    uint16_t ue_index_info[MAX_PUSCH_UE_GROUPS * MAX_PUSCH_UES_PER_GROUP];
    cuphyUciOnPuschPrm_t uci_info[MAX_PUSCH_UE_PER_TTI];
    uint16_t cell_ue_group_idx_start[MAX_CELLS_PER_CELL_GROUP];
    cuphyCalcCsi2SizePrm_t csip2_v3_params[CUPHY_MAX_N_CSI2_REPORTS_PER_UE * MAX_PUSCH_UE_PER_TTI];
    std::vector<uint32_t> scf_ul_tti_handle_list;
    uint32_t nue_grps_per_cell[MAX_CELLS_PER_CELL_GROUP];
    explicit pusch_params():
    ue_tb_size{0},
    cell_grp_info(),
    cell_dyn_info{0},
    ue_grp_info{0},
    ue_dmrs_info{0},
    ue_info{0},
    ue_index_info{0},
    uci_info{0},
    cell_ue_group_idx_start{0},
    nue_grps_per_cell{0},
    csip2_v3_params{0}
    {
        /// Setup cell group of 1 per cell
        // cell_grp_info.nCells = 1;
        cell_grp_info.pCellPrms = cell_dyn_info;

        cell_grp_info.nUeGrps = 0;
        cell_grp_info.pUeGrpPrms = ue_grp_info;

        cell_grp_info.nUes = 0;
        cell_grp_info.pUePrms = ue_info;

        cell_dyn_info[0].cellPrmStatIdx = 0;
        cell_dyn_info[0].cellPrmDynIdx = 0;

        for (uint32_t i = 0; i < MAX_PUSCH_UE_GROUPS; i++)
        {
            ue_grp_info[i].nUes = 0;
            ue_grp_info[i].pUePrmIdxs = &ue_index_info[i * MAX_PUSCH_UES_PER_GROUP];
            ue_grp_info[i].pDmrsDynPrm = &ue_dmrs_info[i];
        }

        for (auto& ue_grp: ue_grp_info)
        {
            ue_grp.pCellPrm = cell_dyn_info;
            // ue_grp.nUes = 0;
            // ue_grp.pUePrmIdxs = ue_index_info;
            // ue_grp.pDmrsDynPrm = ue_dmrs_info;
        }
        cell_index_list.reserve(MAX_CELLS_PER_CELL_GROUP);
        phy_cell_index_list.reserve(MAX_CELLS_PER_CELL_GROUP);
        scf_ul_tti_handle_list.reserve(MAX_PUSCH_UE_PER_TTI);
    }

    void reset() noexcept
    {
        cell_grp_info.nUeGrps = 0;
        cell_grp_info.nCells = 0;
        cell_grp_info.nUes = 0;

        cell_dyn_info[0].cellPrmStatIdx = 0;
        cell_dyn_info[0].cellPrmDynIdx = 0;

        std::memset(cell_ue_group_idx_start, 0, sizeof(cell_ue_group_idx_start));
        std::memset(nue_grps_per_cell, 0, sizeof(nue_grps_per_cell));
        std::memset(ue_grp_info, 0, sizeof(ue_grp_info));

        for (uint32_t i = 0; i < MAX_PUSCH_UE_GROUPS; i++)
        {
            ue_grp_info[i].nUes = 0;
            ue_grp_info[i].pUePrmIdxs = &ue_index_info[i * MAX_PUSCH_UES_PER_GROUP];
            ue_grp_info[i].pDmrsDynPrm = &ue_dmrs_info[i];
            ue_grp_info[i].pCellPrm = cell_dyn_info;
        }

        scf_ul_tti_handle_list.clear(); // will not purge memory
        cell_index_list.clear();
        phy_cell_index_list.clear();
    }
};

struct digBeamWeight_t
{
    int16_t digBeamWeightRe;
    int16_t digBeamWeightIm;
};

struct digBeam_t
{
    uint8_t beamIdxIQSentInCplane;
    std::vector<digBeamWeight_t> digBeam;
};

struct pm_weights_t {
    uint16_t layers;
    uint16_t ports;
    cuphyPmW_t weights;
};

using prc_weights_list_t = std::vector<cuphyPmW_t>;
using prc_weights_idx_list_t = std::vector<uint32_t>;

struct ra_type0_info_t_
{
    uint32_t start_prb{};
    uint32_t num_prb{};
};

struct pdsch_params : public ch_params
{
    /// Parallel DL aggregation (EOM): @c process_aggr_pdsch_channel should own PDSCH PDU
    /// fields (UE/group/codeword params, RB maps, PM caches tied to PDSCH PDUs only).
    /// @c process_aggr_csirs_channel owns CSI-RS side effects: @c cell_grp_info.nCsiRsPrms,
    /// @c pCsiRsPrms, @c num_csirs_info when CSI-RS mirrors into PDSCH, and the
    /// @c csirs_params channel object. Do not split writes to those CSI-RS-related fields
    /// across both tasks; one writer per field family to avoid races on @c cell_group_command.
    cuphyPdschCellGrpDynPrm_t cell_grp_info;
    cuphyPdschCellAerialMetrics_t cell_metrics_info[MAX_CELLS_PER_CELL_GROUP];
    cuphyPdschCellDynPrm_t cell_dyn_info[MAX_PDSCH_UE_PER_TTI];
    cuphyPdschUeGrpPrm_t ue_grp_info[MAX_PDSCH_UE_GROUPS];
    cuphyPdschDmrsPrm_t ue_dmrs_info[MAX_PDSCH_UE_GROUPS];
    cuphyPdschUePrm_t ue_info[MAX_PDSCH_UE_PER_TTI];
    cuphyPdschCwPrm_t ue_cw_info[MAX_PDSCH_UE_CW_PER_TTI];
    cuphyCsirsRrcDynPrm_t csirs_info[MAX_PDSCH_UE_PER_TTI];
    cuphyPdschDataIn_t tb_data;
    uint16_t ue_index_info[MAX_PDSCH_UE_GROUPS * MAX_PDSCH_UES_PER_GROUP]{0};
    uint16_t ue_cw_index_info[MAX_PDSCH_UE_CW_PER_TTI]{0};
    uint8_t* ue_tb_ptr[MAX_PDSCH_UE_PER_TTI]{0};
    uint16_t cell_ue_group_idx_start{0};
    typedef uint8_t rb_bitmap[MAX_RBMASK_BYTE_SIZE];
    rb_bitmap ue_rb_bitmap[MAX_PDSCH_UE_GROUPS]{0};
    ra_type0_info_t_ ra_type0_info[MAX_RBMASK_BYTE_SIZE/2+1][MAX_PDSCH_UE_GROUPS];
    //ra_type0_info_t is an array of 19. How many elements in that array
    //are valid - that number is stored in num_ra_type0_info for each UE grp
    uint32_t num_ra_type0_info[MAX_PDSCH_UE_GROUPS]{0};
    prc_weights_list_t pm_info;
    prc_weights_idx_list_t pmw_idx_cache;
    uint32_t num_csirs_info{0};
    uint32_t nue_grps_per_cell[MAX_CELLS_PER_CELL_GROUP]{0};
    uint32_t ue_grp_idx_bfw_id_map[MAX_PDSCH_UE_GROUPS]{0};

    explicit pdsch_params():
    cell_grp_info{0},
    cell_dyn_info{0},
    cell_metrics_info{0},
    ue_info{0},
    ue_grp_info{0},
    ue_dmrs_info{0},
    ue_index_info{0},
    ue_cw_info{0},
    ue_cw_index_info{0},
    ue_rb_bitmap{0},
    num_csirs_info{0},
    cell_ue_group_idx_start{0}
    {
        /// Setup cell group of 1 per cell
        // cell_grp_info.nCells = 1;
        cell_grp_info.pCellPrms = cell_dyn_info;
        cell_grp_info.nCells = 0;

        cell_grp_info.pCellMetrics = cell_metrics_info;

        cell_grp_info.nUeGrps = 0;
        cell_grp_info.pUeGrpPrms = ue_grp_info;

        cell_grp_info.nUes = 0;
        cell_grp_info.pUePrms = ue_info;
        cell_grp_info.nCsiRsPrms = 0;
        cell_grp_info.pCsiRsPrms = csirs_info;

        cell_grp_info.nPrecodingMatrices = 0;
        cell_grp_info.pPmwPrms = nullptr;

        cell_grp_info.nCws = 0;
        cell_grp_info.pCwPrms = ue_cw_info;

        for (uint32_t i = 0; i < MAX_PDSCH_UE_GROUPS; i++)
        {
            ue_grp_info[i].nUes = 0;
            ue_grp_info[i].pUePrmIdxs = &ue_index_info[i * MAX_PDSCH_UES_PER_GROUP];
            ue_grp_info[i].pDmrsDynPrm = &ue_dmrs_info[i];
            ue_grp_info[i].rbBitmap = &(ue_rb_bitmap[i][0]);
            ue_grp_idx_bfw_id_map[i] = 0;
            num_ra_type0_info[i] = 0;
        }

        for(uint8_t cellIdx=0; cellIdx < MAX_CELLS_PER_CELL_GROUP; cellIdx++)
        {
            nue_grps_per_cell[cellIdx] = 0;
        }

        cell_dyn_info[0].cellPrmStatIdx = 0;
        cell_dyn_info[0].cellPrmDynIdx = 0;
        cell_dyn_info[0].nCsiRsPrms = 0;
        cell_dyn_info[0].csiRsPrmsOffset = 0;

        for (auto & ue_grp: ue_grp_info)
        {
            ue_grp.pCellPrm = &cell_dyn_info[0];
        //     ue_grp.nUes = 0;
        //     ue_grp.pUePrmIdxs = ue_index_info;
        //     ue_grp.pDmrsDynPrm = ue_dmrs_info;
        }
        std::memset(ue_tb_ptr, 0, MAX_PDSCH_UE_PER_TTI*sizeof(uint8_t *));
        tb_data.pTbInput = &ue_tb_ptr[0];
        pmw_idx_cache.reserve(PDSCH_MAX_UES_PER_CELL_GROUP);
        pm_info.reserve(PDSCH_MAX_UES_PER_CELL_GROUP);
        pm_info.resize(PDSCH_MAX_UES_PER_CELL_GROUP);
        cell_index_list.reserve(MAX_CELLS_PER_CELL_GROUP);
        phy_cell_index_list.reserve(MAX_CELLS_PER_CELL_GROUP);
    }

    void reset() noexcept
    {
        cell_ue_group_idx_start = 0;
        cell_grp_info.nCells = 0;
        cell_grp_info.nUes = 0;
        cell_grp_info.nCsiRsPrms = 0;
        cell_grp_info.nCws = 0;
        cell_grp_info.nUeGrps = 0;

        std::memset(ue_cw_index_info, 0 , sizeof(ue_cw_index_info));
        std::memset(cell_dyn_info, 0 , sizeof(cell_dyn_info));
        std::memset(cell_metrics_info, 0, sizeof(cell_metrics_info));
        std::memset(ue_grp_info, 0, sizeof(ue_grp_info));

        for (uint32_t i = 0; i < MAX_PDSCH_UE_GROUPS; i++)
        {
            ue_grp_info[i].nUes = 0;
            ue_grp_info[i].pUePrmIdxs = &ue_index_info[i * MAX_PDSCH_UES_PER_GROUP];
            ue_grp_info[i].pDmrsDynPrm = &ue_dmrs_info[i];
            ue_grp_info[i].rbBitmap = &(ue_rb_bitmap[i][0]);
            ue_grp_idx_bfw_id_map[i] = 0;
        }

        for(uint8_t cellIdx=0; cellIdx < MAX_CELLS_PER_CELL_GROUP; cellIdx++)
        {
            nue_grps_per_cell[cellIdx] = 0;
        }

        cell_dyn_info[0].cellPrmStatIdx = 0;
        cell_dyn_info[0].cellPrmDynIdx = 0;
        cell_dyn_info[0].nCsiRsPrms = 0;
        cell_dyn_info[0].csiRsPrmsOffset = 0;
        std::memset(ue_tb_ptr, 0, MAX_PDSCH_UE_PER_TTI*sizeof(uint8_t *));

        cell_index_list.clear();
        phy_cell_index_list.clear();

        if(cell_grp_info.nPrecodingMatrices > 0)
        {
            cell_grp_info.nPrecodingMatrices = 0;
            cell_grp_info.pPmwPrms = nullptr;
            pmw_idx_cache.clear();
        }
        num_csirs_info = 0;
    }

    /**
     * Register a new UE-group on @p local_cell_idx and return the BFW slot it is
     * assigned, maintaining the ue_grp_idx_bfw_id_map / nue_grps_per_cell /
     * nUeGrps invariant so callers no longer read-then-write the raw arrays:
     *   - the assigned BFW slot is the pre-increment nue_grps_per_cell[cell];
     *   - ue_grp_idx_bfw_id_map[grp_idx] records that slot;
     *   - both cell_grp_info.nUeGrps and nue_grps_per_cell[cell] are bumped.
     *
     * @param[in] local_cell_idx  Cell ordinal within this cell group.
     * @param[in] grp_idx         UE-group index being created (== current nUeGrps).
     * @return  BFW slot assigned to the new group. Return value must be checked.
     * @throws  gsl::fail_fast when a @c gsl_Expects contract fails.
     *          `sdk_options` sets @c gsl_CONFIG_CONTRACT_VIOLATION_THROWS
     *          (see cmake/CompileOptions.cmake), so these checks throw rather
     *          than abort in-place. This method is therefore not @c noexcept.
     *          A @c noexcept caller (including PdschPduParser::setup_ue_group)
     *          will @c std::terminate on that throw — intended: a corrupt
     *          group/cell index must not continue on the slot path.
     */
    [[nodiscard]] uint32_t register_new_ue_group(uint32_t local_cell_idx,
                                                 uint32_t grp_idx)
    {
        gsl_Expects(local_cell_idx < MAX_CELLS_PER_CELL_GROUP);
        gsl_Expects(grp_idx < MAX_PDSCH_UE_GROUPS);
        // The new group is appended at the current count, so grp_idx must equal
        // nUeGrps; otherwise the map/count would drift and index the wrong entry.
        gsl_Expects(grp_idx == cell_grp_info.nUeGrps);
        const uint32_t bfw_slot          = nue_grps_per_cell[local_cell_idx];
        ue_grp_idx_bfw_id_map[grp_idx]   = bfw_slot;
        ++cell_grp_info.nUeGrps;
        ++nue_grps_per_cell[local_cell_idx];
        return bfw_slot;
    }

    /**
     * BFW slot previously assigned to an existing UE-group.
     *
     * @param[in] grp_idx  UE-group index to look up.
     * @pre  @p grp_idx is a live group: @c grp_idx < cell_grp_info.nUeGrps
     *       (and therefore @c grp_idx < MAX_PDSCH_UE_GROUPS).
     * @return  BFW slot from ue_grp_idx_bfw_id_map. Return value must be checked.
     * @throws  gsl::fail_fast when a @c gsl_Expects contract fails.
     *          See @ref register_new_ue_group for the throw / @c noexcept-caller
     *          terminate policy.
     */
    [[nodiscard]] uint32_t bfw_slot_for_group(uint32_t grp_idx) const
    {
        gsl_Expects(grp_idx < MAX_PDSCH_UE_GROUPS);
        gsl_Expects(grp_idx < cell_grp_info.nUeGrps);
        return ue_grp_idx_bfw_id_map[grp_idx];
    }

    /**
     * Register the codeword currently being populated and advance the counter.
     *
     * Records the codeword's self-index in @c ue_cw_index_info[nCws] and
     * increments @c cell_grp_info.nCws, so callers populate @c ue_cw_info at the
     * current @c nCws and then hand the index-table / counter invariant to its
     * owner instead of writing @c ue_cw_index_info and bumping @c nCws by hand.
     *
     * @pre @c ue_cw_info at the current @c nCws has already been populated.
     * @throws gsl::fail_fast when a @c gsl_Expects contract fails.
     *         See @ref register_new_ue_group for the throw / @c noexcept-caller
     *         terminate policy.
     */
    void register_codeword()
    {
        const auto cw_idx = static_cast<uint16_t>(cell_grp_info.nCws);
        gsl_Expects(cw_idx < static_cast<uint16_t>(MAX_PDSCH_UE_CW_PER_TTI));
        ue_cw_index_info[cw_idx] = cw_idx;
        ++cell_grp_info.nCws;
    }

    /**
     * Unregister the most recently registered codeword and roll back the counter.
     *
     * Mirrors @c register_codeword(): decrements @c cell_grp_info.nCws and
     * subtracts the rolled-back codeword's @c tbSize from @p cw_byte_offset, so
     * callers hand the whole roll-back invariant to its owner instead of
     * decrementing @c nCws and adjusting the byte offset by hand.
     *
     * @param[in,out] cw_byte_offset Caller's running TB byte offset to roll back.
     * @pre @c cell_grp_info.nCws > 0.
     * @throws gsl::fail_fast when a @c gsl_Expects contract fails.
     *         See @ref register_new_ue_group for the throw / @c noexcept-caller
     *         terminate policy.
     */
    void unregister_codeword(uint32_t& cw_byte_offset)
    {
        gsl_Expects(cell_grp_info.nCws > 0u);
        --cell_grp_info.nCws;
        // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-constant-array-index)
        cw_byte_offset -= ue_cw_info[cell_grp_info.nCws].tbSize;
    }
};

struct _coreset_t;
struct _coreset_group_t;
using coreset_t = _coreset_t;
using coreset_group_t = _coreset_group_t;
using coreset_list_t = std::array<cuphyPdcchCoresetDynPrm_t, CUPHY_PDCCH_N_MAX_CORESETS_PER_CELL>;
#if ENABLE_CELL_GROUP
using coreset_group_list_t = std::array<cuphyPdcchCoresetDynPrm_t, CUPHY_PDCCH_N_MAX_CORESETS_PER_CELL * MAX_CELLS_PER_CELL_GROUP>;
using dci_param_list = std::array<cuphyPdcchDciPrm_t, CUPHY_PDCCH_MAX_DCIS_PER_CORESET * MAX_CELLS_PER_CELL_GROUP>;
using dci_payload_t = std::array<uint8_t, CUPHY_PDCCH_MAX_DCI_PAYLOAD_BYTES>;
using dci_payload_list_t = std::array<dci_payload_t, CUPHY_PDCCH_MAX_DCIS_PER_CORESET * MAX_CELLS_PER_CELL_GROUP>;
#else
using coreset_group_list_t = std::array<cuphyPdcchCoresetDynPrm_t, CUPHY_PDCCH_N_MAX_CORESETS_PER_CELL>;
using dci_param_list = std::array<cuphyPdcchDciPrm_t, CUPHY_PDCCH_MAX_DCIS_PER_CORESET>;
using dci_payload_t = std::array<uint8_t, CUPHY_PDCCH_MAX_DCI_PAYLOAD_BYTES>;
using dci_payload_list_t = std::array<dci_payload_t, CUPHY_PDCCH_MAX_DCIS_PER_CORESET>;
#endif

struct _coreset_t
{
    cuphyPdcchCoresetDynPrm_t info;
    dci_param_list dci_params;
    dci_payload_list_t dci_payload;
    explicit _coreset_t()
    {
        // dci_params.reserve(1);
        // dci_payload.reserve(1);
    }
};

struct _coreset_group_t {
    uint16_t nCoresets;
    coreset_group_list_t csets;
    uint32_t nDcis;
    dci_param_list dcis;
    dci_payload_list_t payloads;
    explicit _coreset_group_t():
        nCoresets(0),
        nDcis(0) {
    }
};

struct pdcch_params : public ch_params
{
    coreset_list_t cs_list;
    uint16_t nCoresets;
    uint16_t nDcis;
    explicit pdcch_params():
        nCoresets(0),
        nDcis(0){
        cell_index_list.reserve(1);
        phy_cell_index_list.reserve(1);
    }
};

struct pdcch_group_params: public ch_params {
    coreset_group_t csets_group;
    bool had_ul_dci{false};   //!< Slot carried a UL_DCI.req; selects the FAPI message id in error reports

    explicit pdcch_group_params() {
        //Note - all other channels manage these lists on per-cell basis
        // However PDCCH manages this per PDU.  It also assumes one to one mapping between PDU and coreset
        cell_index_list.reserve(MAX_PDCCH_PDUS_PER_CELL * MAX_CELLS_PER_CELL_GROUP);
        phy_cell_index_list.reserve(MAX_PDCCH_PDUS_PER_CELL * MAX_CELLS_PER_CELL_GROUP);
    }

    void reset() noexcept
    {
        csets_group.nCoresets = 0;
        csets_group.nDcis = 0;
        had_ul_dci = false;
        cell_index_list.clear();
        phy_cell_index_list.clear();
    }
};

//Need information from cuPHY
struct SSTxParams
{
    float    beta_pss;   /*!< scaling factor for PSS (primary synchronization signal) */
    float    beta_sss;   /*!< scaling factor for SSS (secondary synchronization signal), PBCH data and DMRS */
    uint16_t NID;        /*!< Physical cell id */
    uint16_t nHF;        /*!< Half frame index (0 or 1) */
    uint16_t Lmax;       /*!< Max number of ss blocks in pbch period (4,8,or 64) */
    uint16_t blockIndex; /*!< SS block index (0 - L_max) */
    uint16_t f0;         /*!< Index of initial ss subcarrier */
    uint16_t t0;         /*!< Index of initial ss ofdm symbol */
    uint16_t SFN;        /*!< frame index */
    uint16_t k_SSB;      /*!< SSB subcarrier offset */
    uint16_t nF;         /*!< number of subcarriers for one slot */
    uint16_t nT;         /*!< number of symbols for one slot */
};
struct pbch_params : public ch_params
{
    //SSTxParams ssb;
    SSTxParams ssb[3];
    uint8_t pdu_bitmap;
    uint32_t mib; //In a slot, it will not change so keeping single instance for now
    explicit pbch_params():
    ssb{0},
    pdu_bitmap(0),
    mib(0)
    {}
};
struct pbch_group_data
{
    //SSTxParams ssb;
    SSTxParams ssb;   //Creating seperate Pbch data for each SSB so no need for multi indices of ssb
    uint32_t mib; //In a slot, it will not change so keeping single instance for now
    uint16_t cell_idx;
    explicit pbch_group_data():
    ssb{0},
    mib(0),
    cell_idx{0xFFFF}
    {}
};

struct pbch_group_params : public ch_params
{
    std::array<cuphyPerCellSsbDynPrms_t, MAX_CELLS_PER_CELL_GROUP> pbch_dyn_cell_params;
    std::array<cuphyPerSsBlockDynPrms_t, MAX_CELLS_PER_CELL_GROUP * MAX_SSB_BLOCKS_PER_SLOT> pbch_dyn_block_params;
    std::array<uint32_t, MAX_CELLS_PER_CELL_GROUP * MAX_SSB_BLOCKS_PER_SLOT> pbch_dyn_mib_data;

    uint8_t nSsbBlocks;
    uint8_t ncells;

    explicit pbch_group_params():
        nSsbBlocks(0),
        ncells(0) {
        cell_index_list.reserve(MAX_CELLS_PER_CELL_GROUP * MAX_SSB_BLOCKS_PER_SLOT);
        phy_cell_index_list.reserve(MAX_CELLS_PER_CELL_GROUP * MAX_SSB_BLOCKS_PER_SLOT);
    }

    void reset() noexcept
    {
        nSsbBlocks = 0;
        ncells = 0;
        cell_index_list.clear();
        phy_cell_index_list.clear();
    }
};
using uci_params_t = std::vector<cuphyPucchUciPrm_t>;
using uci_params_fmt_t = std::array<uci_params_t, MAX_PUCCH_FORMAT>;
using ul_tti_handle_list_t = std::vector<uint32_t>;

/// \brief Runtime PUCCH per-slot capacity helpers.
/// Internal carrier for the four configured aggregate PUCCH UCI capacities.
/// This is a CP/slot-command convenience constructed explicitly from config
/// (and from the matching flat fields of cuphyPucchStatPrms_t); it is NOT a
/// public cuPHY type. Per-slot, shared across all cells of the group; 0
/// disables that format.
struct pucch_capacity final
{
    uint16_t nMaxF0UciGrps{0};
    uint16_t nMaxF1UciGrps{0};
    uint16_t nMaxF2Ucis{0};
    uint16_t nMaxF3Ucis{0};
    uint16_t nMaxF4Ucis{0};
};

/// Largest supported configured PUCCH capacity. This uniform bound uses the
/// F1 group size, the largest UCI-per-group factor, so every derived count
/// remains representable by the cuPHY uint16_t interfaces.
inline constexpr uint16_t MAX_PUCCH_CONFIGURED_CAPACITY =
    static_cast<uint16_t>(UINT16_MAX / CUPHY_PUCCH_F1_MAX_UCI_PER_GRP);

/// Returns whether every configured PUCCH format capacity is safe for the
/// uint16_t cuPHY interface. A common bound deliberately simplifies the
/// configuration contract across formats.
inline constexpr bool is_valid_pucch_capacity(pucch_capacity capacity) noexcept
{
    return capacity.nMaxF0UciGrps <= MAX_PUCCH_CONFIGURED_CAPACITY
        && capacity.nMaxF1UciGrps <= MAX_PUCCH_CONFIGURED_CAPACITY
        && capacity.nMaxF2Ucis <= MAX_PUCCH_CONFIGURED_CAPACITY
        && capacity.nMaxF3Ucis <= MAX_PUCCH_CONFIGURED_CAPACITY
        && capacity.nMaxF4Ucis <= MAX_PUCCH_CONFIGURED_CAPACITY;
}

/// Per-channel layout for PUCCH slot-command storage (the first channel whose
/// storage is sized from runtime configuration).
struct pucch_layout
{
    pucch_capacity capacity{};
};

// Extension points for future runtime-sized channels: each gets a nested
// layout in slot_command_layout below so adding runtime sizing to a channel
// never changes slot_command's/cell_group_command's construction signature.
struct pusch_layout {};
struct pdsch_layout {};
struct pdcch_layout {};
struct prach_layout {};
struct srs_layout {};

/// One extensible, validated slot-command layout. Constructed ONCE at the
/// configuration boundary (where the PHY module obtains runtime sizing) and
/// reused for every entry of the slot-command ring, so all storage is
/// allocated during initialization -- never in the real-time slot path.
/// Use named nested fields, not positional aggregate initialization.
struct slot_command_layout
{
    uint32_t max_cells{};

    pusch_layout  pusch{};
    pdsch_layout  pdsch{};
    pucch_layout  pucch{};
    pdcch_layout  pdcch{};
    prach_layout  prach{};
    srs_layout    srs{};
};

///
/// Persistent (constructor-time) PUCCH UCI capacities are the explicitly
/// configured aggregate totals carried by ::pucch_capacity (per-slot, shared
/// across all cells of the group). Per-run validation counts parsed PDUs
/// against these same configured totals -- there is no per-cell heuristic
/// and no derivation from the active cell count. The single capacity function
/// is kept here so the slot-command side and the FAPI validator cannot
/// diverge.
///
/// Results are computed in `size_t` so intermediate products cannot overflow
/// before vector sizing. The per-format configured maxima are `uint16_t`; the
/// derived UCI totals (F0/F1 groups * per-group limit) and combined sums
/// (F2+F3) are computed in `size_t` and validated against the actual
/// destination type at each use site -- do NOT assume they fit `uint16_t`.
///
/// F0/F1 capacity is a group count; the per-group UCI limit
/// (CUPHY_PUCCH_F{0,1}_MAX_UCI_PER_GRP) is a real per-group membership
/// constraint and necessarily multiplies the group count for worst-case
/// descriptor/output and slot-command UCI storage. It is NOT a per-cell
/// heuristic. F2/F3/F4 capacity is a flat UCI count; F4 has its own aggregate
/// total (cuPHY has no F4 decoder, so this only sizes slot-command storage
/// and validation, not decode buffers).
namespace detail {

/// PUCCH per-format UCI capacity for the configured aggregate totals
/// `cap`, dispatched on `format_type`. The format indices match the
/// ::UL_TTI_PUCCH_FORMAT_* enumeration values (0..4) but are taken as plain
/// integers here to avoid pulling the FAPI header into the generic
/// slot-command interface. Returns `size_t` so the F0/F1 group*per-group
/// product cannot overflow before vector sizing.
inline constexpr std::size_t pucch_uci_capacity(uint8_t format_type, pucch_capacity cap) noexcept
{
    switch (format_type)
    {
        case 0: // UL_TTI_PUCCH_FORMAT_0
            return static_cast<std::size_t>(cap.nMaxF0UciGrps) * CUPHY_PUCCH_F0_MAX_UCI_PER_GRP;
        case 1: // UL_TTI_PUCCH_FORMAT_1
            return static_cast<std::size_t>(cap.nMaxF1UciGrps) * CUPHY_PUCCH_F1_MAX_UCI_PER_GRP;
        case 2: // UL_TTI_PUCCH_FORMAT_2
            return static_cast<std::size_t>(cap.nMaxF2Ucis);
        case 3: // UL_TTI_PUCCH_FORMAT_3
            return static_cast<std::size_t>(cap.nMaxF3Ucis);
        case 4: // UL_TTI_PUCCH_FORMAT_4 (own aggregate total; cuPHY has no F4 decoder)
            return static_cast<std::size_t>(cap.nMaxF4Ucis);
        default:
            return 0U;
    }
}

/// Largest PUCCH per-format UCI capacity for the configured totals `cap`.
inline constexpr std::size_t pucch_max_uci_capacity(pucch_capacity cap) noexcept
{
    return std::max({pucch_uci_capacity(0, cap),
                     pucch_uci_capacity(1, cap),
                     pucch_uci_capacity(2, cap),
                     pucch_uci_capacity(3, cap),
                     pucch_uci_capacity(4, cap)});
}

} // namespace detail

struct pucch_params : public ch_params
{
    uci_params_fmt_t params;
    cuphyPucchCellGrpDynPrm_t grp_dyn_pars;
    std::vector<cuphyPucchCellDynPrm_t> dyn_pars;
    std::array <ul_tti_handle_list_t, MAX_PUCCH_FORMAT> scf_ul_tti_handle_list;

    pucch_capacity capacity{};

    explicit pucch_params(uint32_t nMaxCells, const pucch_layout& layout)
        : capacity(layout.capacity)
        , params{uci_params_t(detail::pucch_uci_capacity(0, layout.capacity)),
                 uci_params_t(detail::pucch_uci_capacity(1, layout.capacity)),
                 uci_params_t(detail::pucch_uci_capacity(2, layout.capacity)),
                 uci_params_t(detail::pucch_uci_capacity(3, layout.capacity)),
                 uci_params_t(detail::pucch_uci_capacity(4, layout.capacity))}
        , dyn_pars(nMaxCells)
    {
        // No blanket init-time capacity guard: real destination-type
        // constraints are validated at each buffer/vector sizing site. 0 is
        // valid and means that format is disabled.
        grp_dyn_pars.nCells = 0;
        grp_dyn_pars.pCellPrms = dyn_pars.data();

        grp_dyn_pars.nF0Ucis = 0;
        grp_dyn_pars.pF0UciPrms = nullptr;

        grp_dyn_pars.nF1Ucis = 0;
        grp_dyn_pars.pF1UciPrms = nullptr;

        grp_dyn_pars.nF2Ucis = 0;
        grp_dyn_pars.pF2UciPrms = nullptr;

        grp_dyn_pars.nF3Ucis = 0;
        grp_dyn_pars.pF3UciPrms = nullptr;

        grp_dyn_pars.nF4Ucis = 0;
        grp_dyn_pars.pF4UciPrms = nullptr;

        scf_ul_tti_handle_list[0].reserve(detail::pucch_uci_capacity(0, layout.capacity));
        scf_ul_tti_handle_list[1].reserve(detail::pucch_uci_capacity(1, layout.capacity));
        scf_ul_tti_handle_list[2].reserve(detail::pucch_uci_capacity(2, layout.capacity));
        scf_ul_tti_handle_list[3].reserve(detail::pucch_uci_capacity(3, layout.capacity));
        scf_ul_tti_handle_list[4].reserve(detail::pucch_uci_capacity(4, layout.capacity));
        cell_index_list.reserve(nMaxCells);
        phy_cell_index_list.reserve(nMaxCells);
    }

    void reset() noexcept
    {
        grp_dyn_pars.nCells = 0;
        grp_dyn_pars.nF0Ucis = 0;
        grp_dyn_pars.nF1Ucis = 0;
        grp_dyn_pars.nF2Ucis = 0;
        grp_dyn_pars.nF3Ucis = 0;
        grp_dyn_pars.nF4Ucis = 0;
        for(ul_tti_handle_list_t & handle_list : scf_ul_tti_handle_list)
        {
            handle_list.clear();
        }
        cell_index_list.clear();
        phy_cell_index_list.clear();
    }

};

struct prach_params : public ch_params
{
    std::array<::cuphyPrachOccaDynPrms_t, MAX_PRACH_OCCASIONS_PER_SLOT> rach;
    std::array<uint8_t, MAX_PRACH_OCCASIONS_PER_SLOT> freqIndex;
    std::array<uint8_t, MAX_PRACH_OCCASIONS_PER_SLOT> startSymbols;
    uint32_t nfft;
    uint8_t mu;

    uint8_t nOccasion;

    explicit prach_params():
	nOccasion(0)
 	{
	  	cell_index_list.reserve(MAX_PRACH_OCCASIONS_PER_SLOT);
	       	phy_cell_index_list.reserve(MAX_PRACH_OCCASIONS_PER_SLOT);
        }
    void reset() noexcept
    {
        cell_index_list.clear();
        phy_cell_index_list.clear();
        nOccasion = 0;
    }
};

// Place holder for slot_command
using  srs_rb_info_per_sym_t = std::vector<std::pair<uint16_t,uint16_t>>;


struct srs_ue_per_cell_info
{
    uint8_t cell_idx;
    uint8_t num_srs_ues;
};

struct srs_params : public ch_params
{
    cuphySrsCellGrpDynPrm_t cell_grp_info;
    cuphySrsCellDynPrm_t    cell_dyn_info[MAX_CELLS_PER_CELL_GROUP];
    cuphyUeSrsPrm_t         ue_info[MAX_SRS_UE_PER_TTI * MAX_CELLS_PER_CELL_GROUP];
    uint8_t*                srs_chest_buffer[MAX_SRS_UE_PER_TTI * MAX_CELLS_PER_CELL_GROUP];
    /* Keeps tracks of the number of valid max SRS.IND index in the slot per cell*/
    int                     num_srs_ind_indexes[MAX_CELLS_PER_CELL_GROUP]{};
    nv_ipc_msg_t            srs_indications[MAX_CELLS_PER_CELL_GROUP][MAX_SRS_IND_PER_SLOT]{};
    /* To keep track of number of SRS PDUs per SRS-ind per slot per cell */
    int                     num_srs_pdus_per_srs_ind[MAX_CELLS_PER_CELL_GROUP][MAX_SRS_IND_PER_SLOT];

    uint16_t dl_ul_bwp_max_prg[MAX_CELLS_PER_CELL_GROUP];
    uint16_t nGnbAnt;
    srs_ue_per_cell_info  srs_ue_per_cell[MAX_CELLS_PER_CELL_GROUP];

    std::vector<uint32_t> scf_ul_tti_handle_list;
    std::array < std::array <srs_rb_info_per_sym_t, OFDM_SYMBOLS_PER_SLOT>, MAX_CELLS_PER_CELL_GROUP> rb_info_per_sym;
    std::array < std::array <srs_rb_info_per_sym_t, OFDM_SYMBOLS_PER_SLOT>, MAX_CELLS_PER_CELL_GROUP> final_rb_info_per_sym;
    explicit srs_params():
    cell_grp_info(),
    cell_dyn_info{0},
    nGnbAnt(0),
    ue_info{0}
    {
        cell_grp_info.pCellPrms = cell_dyn_info;
        cell_grp_info.nSrsUes = 0;
        cell_grp_info.pUeSrsPrms = ue_info;

        cell_dyn_info[0].cellPrmStatIdx = 0;
        cell_dyn_info[0].cellPrmDynIdx = 0;

        cell_index_list.reserve(MAX_CELLS_PER_CELL_GROUP);
        phy_cell_index_list.reserve(MAX_CELLS_PER_CELL_GROUP);
        scf_ul_tti_handle_list.reserve( MAX_CELLS_MU_MIMO_ENABLE * MAX_SRS_PDU_PER_SLOT);
        for(uint8_t cellIdx=0; cellIdx < MAX_CELLS_PER_CELL_GROUP; cellIdx++)
        {
            dl_ul_bwp_max_prg[cellIdx] = 0;
            srs_ue_per_cell[cellIdx].cell_idx = 0;
            srs_ue_per_cell[cellIdx].num_srs_ues = 0;
            for(uint8_t slotIdx=0; slotIdx < OFDM_SYMBOLS_PER_SLOT; slotIdx++)
            {
                rb_info_per_sym[cellIdx][slotIdx].reserve(MAX_SRS_UE_PER_TTI * OFDM_SYMBOLS_PER_SLOT);
                final_rb_info_per_sym[cellIdx][slotIdx].reserve(MAX_SRS_UE_PER_TTI * OFDM_SYMBOLS_PER_SLOT);
            }
        }
    }
    // Consumed descriptors have already been cleared. Take each unsent descriptor
    // before returning it, so a partial transport release is never retried.
    template <typename Release>
    void release_unsent_indications(Release release)
    {
        for(std::size_t cell = 0; cell < cell_grp_info.nCells && cell < cell_index_list.size(); ++cell)
        {
            const int last = num_srs_ind_indexes[cell];
            for(int index = 0; index <= last && index < MAX_SRS_IND_PER_SLOT; ++index)
            {
                auto& desc = srs_indications[cell][index];
                if(desc.msg_buf != nullptr)
                    release(cell_index_list[cell], std::exchange(desc, {}));
            }
        }
    }

    void reset() noexcept
    {
        cell_grp_info.nCells = 0;
        cell_grp_info.nSrsUes = 0;

        cell_dyn_info[0].cellPrmStatIdx = 0;
        cell_dyn_info[0].cellPrmDynIdx = 0;

        nGnbAnt = 0;

        scf_ul_tti_handle_list.clear(); // will not purge memory
        for(uint8_t cellIdx=0; cellIdx < MAX_CELLS_PER_CELL_GROUP; cellIdx++)
        {
            dl_ul_bwp_max_prg[cellIdx] = 0;
            srs_ue_per_cell[cellIdx].cell_idx = 0;
            srs_ue_per_cell[cellIdx].num_srs_ues = 0;
            for(uint8_t slotIdx=0; slotIdx < OFDM_SYMBOLS_PER_SLOT; slotIdx++)
            {
                rb_info_per_sym[cellIdx][slotIdx].clear();
                final_rb_info_per_sym[cellIdx][slotIdx].clear();
            }
        }
        cell_index_list.clear();
        phy_cell_index_list.clear();
    }
};

struct bfw_params : public ch_params
{
    cuphyBfwDynPrm_t bfw_dyn_info;
    cuphyBfwDataIn_t dataIn;
    cuphyBfwDataOut_t dataOutH;
    cuphyBfwDataOut_t dataOutD;
    cuphySrsChEstBuffInfo_t chEstInfo[MAX_CELLS_MU_MIMO_ENABLE * MAX_DL_UL_BF_UE_PER_TTI * MAX_DL_UL_BF_UE_GROUPS];
    std::array<float, MAX_CELLS_MU_MIMO_ENABLE * MAX_DL_UL_BF_UE_PER_TTI * MAX_DL_UL_BF_UE_GROUPS> ue_snr_db{}; //!< Per-UE ML-BFW target SNR in dB.
                                                                                                             /*!< Densely indexed by prevUeGrpChEstInfoBufIdx + aggr_ue_cnt because pUeSnrDb is positional. */
                                                                                                             /*!< A non-finite value means FAPI omitted SNR and routes the complete invocation to rZF; otherwise ignored by rZF. */
    uint8_t* pBfwCoefH[MAX_CELLS_MU_MIMO_ENABLE * MAX_DL_UL_BF_UE_GROUPS];
    uint8_t* pBfwCoefD[MAX_CELLS_MU_MIMO_ENABLE * MAX_DL_UL_BF_UE_GROUPS];
    cuphyBfwUeGrpPrm_t ue_grp_info[MAX_CELLS_MU_MIMO_ENABLE * MAX_DL_UL_BF_UE_GROUPS];
    cuphyBfwLayerPrm_t pBfLayerPrm[MAX_CELLS_MU_MIMO_ENABLE * MAX_DL_UL_BF_UE_GROUPS * BFW_COEF_COMP_N_MAX_LAYERS_PER_USER_GRP];
    uint16_t prevUeGrpChEstInfoBufIdx;
    uint16_t prevUeGrpPerLayerInfoBufIdx;
    bfw_type bfw_cvi_type;
    uint16_t dl_ul_bwp_max_prg[MAX_CELLS_MU_MIMO_ENABLE];
    uint16_t nGnbAnt;
    uint16_t nue_grps_per_cell[MAX_CELLS_MU_MIMO_ENABLE];

    explicit bfw_params():
    bfw_dyn_info(),
    dataIn(),
    dataOutH(),
    dataOutD(),
    chEstInfo{0},
    pBfwCoefH{0},
    pBfwCoefD{0},
    ue_grp_info{0},
    pBfLayerPrm{0},
    prevUeGrpChEstInfoBufIdx(0),
    prevUeGrpPerLayerInfoBufIdx(0),
    nGnbAnt(0),
    bfw_cvi_type(BFW_NONE)
    {
        bfw_dyn_info.nUeGrps = 0;
        for(uint32_t i=0; i < (MAX_CELLS_MU_MIMO_ENABLE * MAX_DL_UL_BF_UE_GROUPS); i++)
            ue_grp_info[i].pBfLayerPrm = &pBfLayerPrm[i*BFW_COEF_COMP_N_MAX_LAYERS_PER_USER_GRP];
        bfw_dyn_info.pUeGrpPrms = ue_grp_info;
        dataIn.pChEstInfo = chEstInfo;
        dataIn.nChEstInfo = static_cast<uint32_t>(sizeof(chEstInfo) / sizeof(chEstInfo[0]));
        dataOutH.pBfwCoef = pBfwCoefH;
        dataOutD.pBfwCoef = pBfwCoefD;
        for(uint8_t cellIdx=0; cellIdx < MAX_CELLS_MU_MIMO_ENABLE; cellIdx++)
        {
            nue_grps_per_cell[cellIdx] = 0;
            dl_ul_bwp_max_prg[cellIdx] = 0;
        }
    }
    void reset() noexcept
    {
        bfw_dyn_info.nUeGrps = 0;
        prevUeGrpChEstInfoBufIdx = 0;
        prevUeGrpPerLayerInfoBufIdx = 0;
        bfw_cvi_type = BFW_NONE;
        nGnbAnt = 0;
        for(uint32_t i=0; i < (MAX_CELLS_MU_MIMO_ENABLE * MAX_DL_UL_BF_UE_GROUPS); i++)
            ue_grp_info[i].nBfLayers = 0;
        for(uint8_t cellIdx=0; cellIdx < MAX_CELLS_MU_MIMO_ENABLE; cellIdx++)
        {
            nue_grps_per_cell[cellIdx] = 0;
            dl_ul_bwp_max_prg[cellIdx] = 0;
        }
    }
};

inline constexpr int CSIRS_SYMBOL_LOCATION_TABLE_LENGTH = 18;
struct CsirsTables
{
    CsirsSymbLocRow rowData[CSIRS_SYMBOL_LOCATION_TABLE_LENGTH];             /*!< resource mapping table */
    //int8_t          seqTable[MAX_CDM_TYPE][CUPHY_CSIRS_MAX_SEQ_INDEX_COUNT][2][4]; /*!< wf/wt seq table layout: 2- Wf,Wt; 4 max(maxkprimelen, maxlprimelen) */
};

struct bsrs_info_t
{
    uint16_t mSRS;
    uint8_t nb;
};

struct SrsBwConfigTable
{
    bsrs_info_t bsrs_info[MAX_B_SRS_INDEX];
};

#include "slot_command_tables.hpp"

[[nodiscard]] inline __half reinterpret_uint16_as_half(uint16_t value) {
    static_assert(sizeof(__half) == sizeof(uint16_t), "Size mismatch");
    __half result;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}

[[nodiscard]] inline uint16_t reinterpret_half_as_uint16(__half value) {
    static_assert(sizeof(__half) == sizeof(uint16_t), "Size mismatch");
    uint16_t result;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}

struct __attribute__ ((__packed__)) tx_precoding_beamforming_t
{
    uint16_t num_prgs;
    uint16_t prg_size;
    uint8_t  dig_bf_interfaces;
    uint16_t pm_idx_and_beam_idx[MAX_NUM_PRGS + MAX_NUM_DIGBFI*MAX_NUM_PRGS];
};

struct csirs_params_: public ch_params
{
    //reMap represents the reMap of the entire bandwidth grid - hence it's is an array of num_dl_prbs * num_OFDM_symbols
    //where each array element represents 12 subcarriers in the lower 12 bits of uint16_t
    //need to move this array to heap
    uint16_t reMap[MAX_CELLS_PER_CELL_GROUP][MAX_N_PRBS_SUPPORTED*OFDM_SYMBOLS_PER_SLOT];
    //uint16_t * pReMap[MAX_CELLS_PER_CELL_GROUP];
    //14 lower bits of symbolMapArray represent the symbols in which CSI-RS is present across all the UEs
    uint16_t symbolMapArray[MAX_CELLS_PER_CELL_GROUP];
    cuphyCsirsRrcDynPrm_t csirsList[MAX_PDSCH_UE_PER_TTI ];
    uint16_t nCsirsRrcDynPrm;
    uint16_t numPcBf;
    tx_precoding_beamforming_t pcAndBf[MAX_PDSCH_UE_PER_TTI];
    bfw_coeff_mem_info_t *static_bfwCoeff_mem_info[MAX_PDSCH_UE_PER_TTI];
    uint16_t nCells;
    uint16_t lastCell;
    cuphyCsirsCellDynPrm_t cellInfo[MAX_CELLS_PER_CELL_GROUP];
    cuphyCsirsDynPrms_t csirsDynPrms;
    explicit csirs_params_():
    reMap{0},
    csirsList{0},
    nCells(0),
    lastCell(0),
    nCsirsRrcDynPrm(0),
    numPcBf(0),
    cellInfo{0},
    pcAndBf{0},
    static_bfwCoeff_mem_info{NULL},
    csirsDynPrms{0}
    {
        cell_index_list.reserve(MAX_CELLS_PER_CELL_GROUP);
        phy_cell_index_list.reserve(MAX_CELLS_PER_CELL_GROUP);
        csirsDynPrms.pRrcDynPrm = csirsList;
        csirsDynPrms.pCellParam = cellInfo;
    }
    void reset() noexcept
    {
        std::memset(pcAndBf, 0, numPcBf*sizeof(tx_precoding_beamforming_t));
        for(int i=0 ; i < numPcBf; i++)
        {
            static_bfwCoeff_mem_info[i] = NULL;
        }
        numPcBf = 0;
        for(int i= 0 ; i < lastCell; i++)
        {
            std::memset(reMap[i], 0, MAX_N_PRBS_SUPPORTED*OFDM_SYMBOLS_PER_SLOT*sizeof(uint16_t));
        }

        std::memset(cellInfo, 0, nCells * sizeof(cuphyCsirsCellDynPrm_t));
        nCells = 0;
        lastCell = 0;
        cell_index_list.clear();
        phy_cell_index_list.clear();
        std::memset(csirsList, 0, nCsirsRrcDynPrm * sizeof(cuphyCsirsRrcDynPrm_t));
        nCsirsRrcDynPrm = 0;
        csirsDynPrms.nCells = 0;
        csirsDynPrms.nPrecodingMatrices = 0;
        std::memset(symbolMapArray, 0, sizeof(uint16_t) * MAX_CELLS_PER_CELL_GROUP);
    }
};
using csirs_params = csirs_params_;


struct uci_output_params
{
    // Format 0 or 1;
    uint8_t numHarq;
    uint8_t harqConfidenceLevel;
    uint8_t harq_pdu[1];
    uint8_t srIndication;
    uint8_t srConfidenceLevel;
};

template <channel_type chType> struct type_traits;
template <> struct type_traits <channel_type::PUSCH> {using type = pusch_params; };
template <> struct type_traits <channel_type::PDSCH> {using type = pdsch_params; };
template <> struct type_traits <channel_type::PDCCH_DL> {using type = pdcch_params; };
template <> struct type_traits <channel_type::PDCCH_UL> {using type = pdcch_params; };
template <> struct type_traits <channel_type::PBCH> {using type =  pbch_params; };
template <> struct type_traits <channel_type::PUCCH> {using type =  pucch_params; };
template <> struct type_traits <channel_type::PRACH> {using type = prach_params; };
template <> struct type_traits <channel_type::SRS> {using type = srs_params; };
template <> struct type_traits <channel_type::CSI_RS> {using type = csirs_params; };
template <> struct type_traits <channel_type::BFW> {using type = bfw_params; };
// PUSCH_ULPI reuses pusch_params; it has no dedicated params struct of its own.
template <> struct type_traits <channel_type::PUSCH_ULPI> {using type = pusch_params; };

// ru_type::MULTI_SECT_MODE 23-2 max beams for 192 max UCI groups https://nvbugs/4158154 BFW uses 1096
inline constexpr size_t MAX_BEAMS = 64;

using beamid_array_t = std::array<uint16_t, MAX_BEAMS>;

enum fh_dir_t : uint8_t {
    FH_DIR_UL = 0x00,
    FH_DIR_DL = 0x01
};

struct __sc_packed prb_info_common_t_
{
    uint16_t startPrbc;
    uint16_t numPrbc;
    uint16_t reMask;
    uint8_t extType;
    uint16_t numApIndices;
    int32_t freqOffset;
    uint8_t numSymbols;
    fh_dir_t direction;
    uint8_t filterIndex;
    uint64_t portMask;
    uint32_t ap_index;
    int      active_eaxc_ids[MAX_DL_EAXCIDS];
    uint64_t pdschPortMask;
    uint8_t useAltPrb;
    uint8_t isStaticBfwEncoded;
    uint8_t isPdschSplitAcrossPrbInfo;
    explicit prb_info_common_t_(uint16_t startPrb, uint16_t numPrb,
        uint16_t re_mask=0xFFFF, uint8_t ext_type=0x00, [[maybe_unused]] uint8_t start_ap_index = 0x00,
        uint8_t num_ap_indices = 0x01, int32_t freq_offset=0x0000, uint8_t num_symbols = 1,
        fh_dir_t dir = fh_dir_t::FH_DIR_DL, uint8_t filter_index = 0, uint64_t port_mask = 0ULL, uint8_t useAltPrb = 0, uint8_t isStaticBfwEncoded = 0, uint8_t isPdschSplitAcrossPrbInfo = 0, uint64_t pdsch_port_mask = 0ULL):
            startPrbc(startPrb),
            numPrbc(numPrb),
            reMask(re_mask),
            extType(ext_type),
            numApIndices(num_ap_indices),
            freqOffset(freq_offset),
            numSymbols(num_symbols),
            direction(dir),
            filterIndex(filter_index),
            portMask(port_mask),
            ap_index(0),
            pdschPortMask(pdsch_port_mask),
            useAltPrb(useAltPrb),
            isStaticBfwEncoded(isStaticBfwEncoded),
            isPdschSplitAcrossPrbInfo(isPdschSplitAcrossPrbInfo)
    {}

    bool operator==(const prb_info_common_t_& other) const {
        return std::tie(startPrbc, numPrbc, reMask, extType, numApIndices, freqOffset, numSymbols, direction, filterIndex, portMask, pdschPortMask, useAltPrb, isStaticBfwEncoded, isPdschSplitAcrossPrbInfo)
            == std::tie(other.startPrbc, other.numPrbc, other.reMask, other.extType, other.numApIndices, other.freqOffset, other.numSymbols, other.direction, other.filterIndex, other.portMask, other.pdschPortMask, other.useAltPrb, other.isStaticBfwEncoded, other.isPdschSplitAcrossPrbInfo);
    }
};
using prb_info_common_t = prb_info_common_t_;

inline constexpr uint16_t MAX_SE5_MASKS = 2;
struct mod_comp_info_common_t {
    uint8_t    ef;
    uint8_t    extType;
    uint8_t    nSections;
    uint8_t    udIqWidth;
};

struct mod_comp_info_section_t {
    uint16_t    mcScaleReMask;
    uint16_t    mcScaleOffset;
    uint8_t     csf;
};

using se5_array_t = std::array<mod_comp_info_section_t, MAX_SE5_MASKS>;
struct mod_comp_info_t {
    mod_comp_info_common_t common;
    se5_array_t sections;
    float bwScaler;
    std::array<float, MAX_SE5_MASKS> modCompScalingValue;
};
struct bfw_coeff_buf_info_t
{
    uint16_t num_prgs;
    uint16_t prg_size;
    uint16_t nGnbAnt;
    uint8_t  dig_bf_interfaces;
    uint8_t *header;
    uint8_t *p_buf_bfwCoef_h;
    uint8_t *p_buf_bfwCoef_d;
};

struct static_bfw_coeff_buf_info_t
{
    uint16_t num_prgs;
    uint16_t prg_size;
    uint16_t nGnbAnt;
    uint8_t  dig_bf_interfaces;
};

struct srs_rb_info_t
{
    uint16_t srs_start_prbs;
    uint16_t num_srs_prbs;
};

struct cplane_sections_info_t
{
    uint16_t startPrbc[MAX_AP_PER_SLOT_SRS][MAX_CPLANE_SPLIT];
    uint16_t numPrbc[MAX_AP_PER_SLOT_SRS][MAX_CPLANE_SPLIT];
    uint16_t section_id[MAX_AP_PER_SLOT_SRS][MAX_CPLANE_SPLIT];
    uint16_t cplane_sections_count[MAX_AP_PER_SLOT_SRS];
     //!< Combined resource element mask for all sections in the antenna port group
     //!< This is used for CSI-RS compact signaling where multiple logica antenna ports
     //!< share the same flow id.
    uint16_t combined_reMask[MAX_AP_PER_SLOT_SRS];
};

struct prb_info_t_
{
    prb_info_common_t common;
    mod_comp_info_t comp_info;
    std::array<cplane_sections_info_t*, OFDM_SYMBOLS_PER_SLOT> cplane_sections_info; // C-Plane split due to MTU
    uint16_t cplane_sections_info_sym_map; // C-Plane split due to MTU
    //cplane_sections_info_t* cplane_sections_info; // C-Plane split due to MTU
    beamid_array_t beams_array; // NOTE unused in cuphydriver
    size_t beams_array_size;    // NOTE unused in cuphydriver
    beamid_array_t beams_array2; // Used for SE5
    size_t beams_array_size2;    //  Used for SE5
    bfw_coeff_buf_info_t bfwCoeff_buf_info;
    static_bfw_coeff_buf_info_t static_bfwCoeff_buf_info;

    explicit prb_info_t_(uint16_t startPrb, uint16_t numPrb):
    common(startPrb, numPrb)
    {
        beams_array_size = 0;
        beams_array_size2 = 0;
        cplane_sections_info_sym_map = 0;
        bfwCoeff_buf_info.num_prgs = 0;
        bfwCoeff_buf_info.prg_size = 0;
        bfwCoeff_buf_info.nGnbAnt = 0;
        bfwCoeff_buf_info.dig_bf_interfaces = 0;
        bfwCoeff_buf_info.header = nullptr;
        bfwCoeff_buf_info.p_buf_bfwCoef_h = nullptr;
        bfwCoeff_buf_info.p_buf_bfwCoef_d = nullptr;
        static_bfwCoeff_buf_info.num_prgs = 0;
        static_bfwCoeff_buf_info.prg_size = 0;
        static_bfwCoeff_buf_info.nGnbAnt = NUM_GNB_TX_RX_ANT_PORTS;
        static_bfwCoeff_buf_info.dig_bf_interfaces = 0;
    }

    explicit prb_info_t_():
    common(0, 0) {
        beams_array_size = 0;
        beams_array_size2 = 0;
        comp_info.common.ef = 0;
        comp_info.common.extType = 0;
        comp_info.common.nSections = 0;
        comp_info.common.udIqWidth = 0;
        cplane_sections_info_sym_map = 0;
        bfwCoeff_buf_info.num_prgs = 0;
        bfwCoeff_buf_info.prg_size = 0;
        bfwCoeff_buf_info.nGnbAnt = 0;
        bfwCoeff_buf_info.dig_bf_interfaces = 0;
        bfwCoeff_buf_info.header = nullptr;
        bfwCoeff_buf_info.p_buf_bfwCoef_h = nullptr;
        bfwCoeff_buf_info.p_buf_bfwCoef_d = nullptr;
        static_bfwCoeff_buf_info.num_prgs = 0;
        static_bfwCoeff_buf_info.prg_size = 0;
        static_bfwCoeff_buf_info.nGnbAnt = NUM_GNB_TX_RX_ANT_PORTS;
        static_bfwCoeff_buf_info.dig_bf_interfaces = 0;
    }
};
using prb_info_t = prb_info_t_;


#define MAX_PRB_INFO 512
#define MAX_CSIRS_PORTS_MAPPED_TO_SINGLE_FLOW 16
struct overlap_csirs_port_info_t {
    uint8_t num_ports;
    uint8_t num_overlap_ports;
    // Index into slot_info.prbs for the overlapping CSI-RS prb_info (static ext11 metadata).
    // Invalid when no CSI-RS overlaps this PDSCH prb_info.
    uint16_t csirs_prb_idx;
    std::array<std::pair<uint16_t, uint8_t>, MAX_CSIRS_PORTS_MAPPED_TO_SINGLE_FLOW> reMask_ap_idx_pairs;
    overlap_csirs_port_info_t() {
        num_ports = 0;
        num_overlap_ports = 0;
        csirs_prb_idx = MAX_PRB_INFO;
        reMask_ap_idx_pairs.fill(std::make_pair(0, 0));
    }
};

using prb_info_list_t = prb_info_t*;
using alt_csirs_prb_info_list_t = prb_info_list_t;
using prb_info_idx_list_t = std::vector<std::size_t>;
using channel_info_list_t = std::array<prb_info_idx_list_t, channel_type::CHANNEL_MAX>;
using sym_info_list_t = std::array<channel_info_list_t, OFDM_SYMBOLS_PER_SLOT>;
using alt_csirs_prb_info_idx_list_t = std::array<prb_info_idx_list_t,OFDM_SYMBOLS_PER_SLOT>;
struct slot_info_
{
    sym_info_list_t symbols;
    alt_csirs_prb_info_idx_list_t alt_csirs_prb_info_idx_list;
    size_t prbs_size;
    size_t alt_csirs_prb_info_list_size;
    prb_info_t prbs[MAX_PRB_INFO];
    std::atomic<bool>  section_id_ready;
    prb_info_t alt_csirs_prb_info_list[MAX_PRB_INFO];
    overlap_csirs_port_info_t overlap_csirs_port_info[MAX_PRB_INFO];
    size_t start_symbol_dl;
    size_t start_symbol_ul;
    explicit slot_info_()
    {
        for(auto& channel_info_list : symbols)
        {
            for (auto& prb_info_idx_list : channel_info_list)
            {
                prb_info_idx_list.reserve(MAX_PDSCH_UE_PER_TTI);
            }
        }
        for(auto& prb_info_idx_list_t: alt_csirs_prb_info_idx_list)
        {
            prb_info_idx_list_t.reserve(MAX_PDSCH_UE_PER_TTI);
        }
        prbs_size = 0;
        alt_csirs_prb_info_list_size = 0;
        section_id_ready.store(false);
    }

    /**
     * Reset reusable UL ordering scratch without touching DL CSI-RS overlap data.
     * Only use directly for the per-ring/channel/cell UL scratch owned by
     * PHY_module. Its parsers and merge consume PRBs and symbol indices, not
     * overlap_csirs_port_info. Real slot-command buffers must use reset().
     * Preserve vector capacity and the existing count/readiness reset semantics.
     */
    void reset_ul_order_scratch() noexcept
    {
        for(int i = 0; i < OFDM_SYMBOLS_PER_SLOT; ++i)
        {
            for(int j = 0; j < channel_type::CHANNEL_MAX; ++j)
            {
                if(symbols[i][j].size())
                    symbols[i][j].clear();
            }
            alt_csirs_prb_info_idx_list[i].clear();

        }
        prbs_size = 0;
        alt_csirs_prb_info_list_size = 0;
        section_id_ready.store(false);
    }

    void reset() noexcept
    {
        reset_ul_order_scratch();

        // Clean overlap_csirs_port_info array
        for(std::size_t i = 0; i < MAX_PRB_INFO; ++i)
        {
            overlap_csirs_port_info[i].num_ports = 0;
            overlap_csirs_port_info[i].num_overlap_ports = 0;
            overlap_csirs_port_info[i].csirs_prb_idx = MAX_PRB_INFO;
        }
    }
};
using slot_info_t = slot_info_;

struct phy_slot_params
{
    std::unique_ptr<pusch_params> pusch;
    std::unique_ptr<pdsch_params> pdsch;
    std::unique_ptr<pdcch_params> pdcch_ul;
    std::unique_ptr<pdcch_params> pdcch_dl;
    std::unique_ptr<pbch_params> pbch;
    std::unique_ptr<prach_params> prach;
    std::unique_ptr<csirs_params> csi_rs;
    std::unique_ptr<srs_params> srs;

    std::unique_ptr<slot_info_t> sym_prb_info;
    std::unique_ptr<bfw_params> bfw;


    phy_slot_params()
    {
        sym_prb_info = std::make_unique<slot_info_t>();
        reset();
    }

    void reset() noexcept
    {
        // pusch.reset();
        // pdsch.reset();
        // pdcch_dl.reset();
        // pdcch_ul.reset();
        // pbch.reset();
        // pucch.reset();
        // prach.reset();
        // csi_rs.reset();
        sym_prb_info->reset();
    }

    phy_slot_params(phy_slot_params&&) = default;
    phy_slot_params& operator=(phy_slot_params&&) = default;

    phy_slot_params(const phy_slot_params&) = delete;
    phy_slot_params& operator=(const phy_slot_params&) = delete;
};

/**
 Each channel is represented by a channel type and phy params required for the channel type
 to be executed .
 */
struct channel {
    channel_type type;
    phy_slot_params params;
    explicit channel(channel_type chType):
        type(chType),
        params()
    {

    }
};

using channel_vec = std::array<channel_type, channel_type::CHANNEL_MAX>;
/**
 A cell subcommand ia list of channels to be executed for the cell.
 cell --> cell indec of the cell

 */
// per cell command
struct cell_sub_command
{
    uint16_t cell; // TODO: this should be a UUID
    slot_info slot;
    std::array<uint32_t, channel_type::CHANNEL_MAX> channel_idx;
    channel_vec channels;
    uint8_t channel_array_size;
    phy_slot_params params;

    [[nodiscard]] pusch_params* get_pusch_params()
    {
        create_if(channel_type::PUSCH);
        return params.pusch.get();
    }

    [[nodiscard]] pdsch_params* get_pdsch_params()
    {
        create_if(channel_type::PDSCH);
        return params.pdsch.get();
    }

    [[nodiscard]] pdcch_params* get_pdcch_dl_params()
    {
        create_if(channel_type::PDCCH_DL);
        return params.pdcch_dl.get();
    }

    [[nodiscard]] pdcch_params* get_pdcch_ul_params()
    {
        create_if(channel_type::PDCCH_UL);
        return params.pdcch_ul.get();
    }

    [[nodiscard]] pbch_params* get_pbch_params()
    {
        create_if(channel_type::PBCH);
        return params.pbch.get();
    }

    [[nodiscard]] prach_params* get_prach_params()
    {
        create_if(channel_type::PRACH);
        return params.prach.get();
    }

    [[nodiscard]] csirs_params* get_csi_rs()
    {
        create_if(channel_type::CSI_RS);
        return params.csi_rs.get();
    }

    [[nodiscard]] auto sym_prb_info()
    {
        return params.sym_prb_info.get();
    }

    [[nodiscard]] srs_params* get_srs_params()
    {
        create_if(channel_type::SRS);
        return params.srs.get();
    }

    [[nodiscard]] bfw_params* get_bfw_params()
    {
        create_if(channel_type::BFW);
        return params.bfw.get();
    }

    void create_if(const channel_type chType)
    {
        auto index = channel_idx[chType];
        if (index == channel_type::NONE)
        {
            channel_array_size++;
            channels[channel_array_size - 1] = chType;
            index = channel_array_size - 1;
            channel_idx[chType] = index;

            switch(chType)
            {
                case channel_type::PUSCH:
                {
                    params.pusch = std::make_unique<pusch_params>();
                }
                break;
                case channel_type::PDSCH:
                {
                    params.pdsch = std::make_unique<pdsch_params>();
                }
                break;
                case channel_type::PDCCH_DL:
                {
                    params.pdcch_dl = std::make_unique<pdcch_params>();
                }
                break;
                case channel_type::PDCCH_UL:
                {
                    params.pdcch_ul = std::make_unique<pdcch_params>();
                }
                break;
                case channel_type::PBCH:
                {
                    params.pbch = std::make_unique<pbch_params>();
                }
                break;
                case channel_type::PRACH:
                {
                    params.prach = std::make_unique<prach_params>();
                }
                break;
                case channel_type::CSI_RS:
                {
                    params.csi_rs = std::make_unique<csirs_params>();
                }
                break;
                case channel_type::SRS:
                {
                    params.srs = std::make_unique<srs_params>();
                }
                break;
                case channel_type::BFW:
                {
                    params.bfw = std::make_unique<bfw_params>();
                }
                break;
                // PUSCH_ULPI does not have a separate params struct; handled by the PUSCH aggregator path.
                case channel_type::PUSCH_ULPI:
                default:
                break;
            }
        }
    }

    cell_sub_command()
    {
        reset();
    }

    cell_sub_command(const cell_sub_command&) = delete;
    cell_sub_command& operator=(const cell_sub_command&) = delete;

    cell_sub_command(cell_sub_command&&) = default;
    cell_sub_command& operator=(cell_sub_command&&) = default;

    void reset() noexcept
    {
        for (auto& idx: channel_idx)
        {
            idx = channel_type::NONE;
        }
        channel_array_size = 0;
        params.reset();
        slot.type = SLOT_NONE;
    }
};

struct pdsch_fh_prepare_params
{
    // Holds all of the inputs to update_prc_fh_params_pdsch
    // and update_prc_fh_params_pdsch_csirs
    cuphyPdschUeGrpPrm_t* grp;
    cuphyPdschUePrm_t* ue;
    cell_sub_command* cell_cmd;
    bfw_coeff_mem_info_t *bfwCoeff_mem_info;
    tx_precoding_beamforming_t *pc_bf;
    // TODO: both the below varibles can be combined.
    // Used to access BFW bfwCoeff_mem_info buffer for each UEG
    uint32_t ue_grp_bfw_index_per_cell;
    // Used for PDSCH
    uint16_t ue_grp_index;
    uint16_t num_dl_prb;
    uint16_t cell_index;
    bool is_new_grp;
    bool bf_enabled;
    bool pm_enabled;
    bool mmimo_enabled;
    bool csirs_compact_mode;
};

struct csirs_fh_prepare_params
{
    // Holds all of the inputs to update_fh_params_csirs_remap
    cell_sub_command* cell_cmd;
    uint32_t cell_idx;
    // same cell index of cuphy cellPrmDynIdx
    int32_t cuphy_params_cell_idx;
    uint16_t num_dl_prb;
    bool bf_enabled;
    bool mmimo_enabled;
};


struct fh_prepare_callback_params
{
    //Linear array to store pdsch_fh_params across all Cells
    // Size has been limited to MAX_PDSCH_UE_PER_TTI to avoid performance issues in FH_CALLBACK
    std::array<pdsch_fh_prepare_params, MAX_ALLOWED_PDSCH_PDUS_PER_SLOT> pdsch_fh_params = {};
    //Linear array to store TX Precoding beamforming info across all Cells
    std::array<tx_precoding_beamforming_t, MAX_ALLOWED_PDSCH_PDUS_PER_SLOT> pc_bf_arr = {};
    //Maintains a record of the start index of pdsch_fh_params per Cell
    std::array<uint16_t, DL_MAX_CELLS_PER_SLOT> start_index_pdsch_fh_params = {};
    //Number of PDSCH PDU's per Cell
    std::array<uint8_t, DL_MAX_CELLS_PER_SLOT> num_pdsch_fh_params = {};
    //Total Number of PDSCH PDUs across all the Cells
    uint32_t total_num_pdsch_pdus = {};

    std::array<csirs_fh_prepare_params, DL_MAX_CELLS_PER_SLOT> csirs_fh_params = {};
    std::array<uint8_t, DL_MAX_CELLS_PER_SLOT> is_csirs_cell = {};

    uint32_t num_csirs_cell = {};
    void reset() noexcept
    {
        gsl_Expects(total_num_pdsch_pdus <= pc_bf_arr.size());
        for (uint32_t idx = 0; idx < total_num_pdsch_pdus; ++idx) {
            auto &params = pc_bf_arr[idx];
            params.num_prgs = 0;
            params.dig_bf_interfaces = 0;
        }
        for (int cell = 0; cell < DL_MAX_CELLS_PER_SLOT; ++cell) {
            is_csirs_cell[cell] = 0;
            start_index_pdsch_fh_params[cell] = 0;
            num_pdsch_fh_params[cell] = 0;
        }
        total_num_pdsch_pdus = 0;
        num_csirs_cell = 0;
    }
};

struct pm_group {

    struct CacheEntry {
        uint32_t pmwIdx;
        uint32_t nIndex;
    };
    std::array<cuphyPmWOneLayer_t,  MAX_SSB_BLOCKS_PER_SLOT * MAX_CELLS_PER_CELL_GROUP> ssb_list;
    std::array<CacheEntry,  MAX_SSB_BLOCKS_PER_SLOT * MAX_CELLS_PER_CELL_GROUP> ssb_pmw_idx_cache;

    std::array<cuphyPmWOneLayer_t,  MAX_PDSCH_UE_PER_TTI * MAX_CELLS_PER_CELL_GROUP> pdcch_list;
    std::array<CacheEntry,  MAX_PDSCH_UE_PER_TTI * MAX_CELLS_PER_CELL_GROUP> pdcch_pmw_idx_cache;

    std::array<cuphyPmWOneLayer_t, MAX_CSIRS_OCCASIONS_PER_SLOT  * MAX_CELLS_PER_CELL_GROUP> csirs_list;
    std::array<CacheEntry, MAX_CSIRS_OCCASIONS_PER_SLOT * MAX_CELLS_PER_CELL_GROUP> csirs_pmw_idx_cache;

    uint16_t nPmPdcch;
    uint16_t nPmPbch;
    uint16_t nPmCsirs;
    /// DEPRECATED -- do not add new users.
    ///
    /// A single counter cannot correctly index the three *_pmw_idx_cache arrays above:
    /// they have three different capacities (MAX_SSB_BLOCKS_PER_SLOT, MAX_PDSCH_UE_PER_TTI,
    /// MAX_CSIRS_OCCASIONS_PER_SLOT, each x MAX_CELLS_PER_CELL_GROUP), and the channel
    /// aggregation tasks that fill them run in parallel against the same pm_group instance.
    /// Each cache must be indexed by its own per-channel counter above.
    ///
    /// Converted: SSB -> nPmPbch (GT-12948); CSI-RS helper path -> nPmCsirs.
    /// Remaining writers, both reachable only from the legacy scf_5g_fapi_phy.cpp handlers:
    ///   - scf_5g_slot_commands_pdcch.cpp      (update_new_dci_pm)      -> nPmPdcch
    ///   - scf_5g_slot_commands_pdsch_csirs.cpp (update_cell_command)   -> nPmCsirs
    /// Convert each in the MR that migrates its channel to the parser path -- that migration
    /// is what puts a second live writer on this counter and makes it actively harmful --
    /// then delete this field.
    uint16_t nCacheEntries;
    bool precoding_enabled;

    explicit pm_group(bool enablePc, [[maybe_unused]] uint16_t max_cells = 1):
    nPmPdcch(0),
    nPmPbch(0),
    nPmCsirs(0),
    nCacheEntries(0),
    precoding_enabled(enablePc) {
        ssb_pmw_idx_cache.fill({.pmwIdx = UINT32_MAX, .nIndex = UINT32_MAX});
        pdcch_pmw_idx_cache.fill({.pmwIdx = UINT32_MAX, .nIndex = UINT32_MAX});
        csirs_pmw_idx_cache.fill({.pmwIdx = UINT32_MAX, .nIndex = UINT32_MAX});
    }


    void reset() noexcept
    {
        if (precoding_enabled) {
            nPmPdcch = 0;
            nPmPbch = 0;
            nPmCsirs = 0;
            nCacheEntries = 0;
            ssb_pmw_idx_cache.fill({.pmwIdx = UINT32_MAX, .nIndex = UINT32_MAX});
            pdcch_pmw_idx_cache.fill({.pmwIdx = UINT32_MAX, .nIndex = UINT32_MAX});
            csirs_pmw_idx_cache.fill({.pmwIdx = UINT32_MAX, .nIndex = UINT32_MAX});
        }
    }

};

struct cell_group_command
{
    std::unique_ptr<pusch_params> pusch;
    std::unique_ptr<pdsch_params> pdsch;
    std::unique_ptr<pucch_params> pucch;
    std::unique_ptr<csirs_params> csirs;
    std::unique_ptr<pdcch_group_params> pdcch;
    std::unique_ptr<prach_params> prach;
    std::unique_ptr<pbch_group_params> pbch;
    std::unique_ptr<pm_group> pmWeights;
    std::unique_ptr<srs_params> srs;
    std::unique_ptr<bfw_params> bfw;
    slot_info slot;
    std::array<uint32_t, channel_type::CHANNEL_MAX> channel_idx;
    channel_vec channels;
    uint8_t channel_array_size;
    fh_prepare_callback_params fh_params;

    /** Constructs a command with full per-cell storage and disabled dynamic channel capacities. */
    cell_group_command():
    cell_group_command([] {
        slot_command_layout layout{};
        layout.max_cells = MAX_CELLS_PER_CELL_GROUP;
        return layout;
    }())
    {
    }

    explicit cell_group_command(const slot_command_layout& layout):
    pusch(std::make_unique<pusch_params>()),
    pdsch(std::make_unique<pdsch_params>()),
    pdcch(std::make_unique<pdcch_group_params>()),
    pbch(std::make_unique<pbch_group_params>()),
    pucch(std::make_unique<pucch_params>(layout.max_cells, layout.pucch)),
    prach(std::make_unique<prach_params>()),
    csirs(std::make_unique<csirs_params>()),
    srs(std::make_unique<srs_params>()),
    bfw(std::make_unique<bfw_params>()),
    pmWeights(nullptr),
    channel_array_size(0)
    {
        reset();
    }

    cell_group_command(const cell_group_command&) = delete;
    cell_group_command& operator=(const cell_group_command&) = delete;

    cell_group_command(cell_group_command&&) = default;
    cell_group_command& operator=(cell_group_command&&) = default;

    /**
     * @brief Registers @c channel_type::PUSCH and returns the @c pusch_params.
     *
     * @return Non-null non-owning pointer to the @c pusch_params for this slot
     *         command; @c [[nodiscard]] — return value must not be discarded.
     * @note Invokes @c create_if(channel_type::PUSCH) to populate
     *       @c channel_idx[PUSCH] if not already set.
     */
    [[nodiscard]] pusch_params* get_pusch_params() noexcept
    {
        create_if(channel_type::PUSCH);
        return pusch.get();
    }

    /**
     * @brief Registers @c channel_type::PDSCH and returns the @c pdsch_params.
     *
     * @return Non-null non-owning pointer to the @c pdsch_params for this slot
     *         command; @c [[nodiscard]] — return value must not be discarded.
     * @note Invokes @c create_if(channel_type::PDSCH) to populate
     *       @c channel_idx[PDSCH] if not already set.
     */
    [[nodiscard]] pdsch_params* get_pdsch_params() noexcept
    {
        create_if(channel_type::PDSCH);
        return pdsch.get();
    }

    /**
     * @brief Registers @c channel_type::PUCCH and returns the @c pucch_params.
     *
     * @return Non-null non-owning pointer to the @c pucch_params for this slot
     *         command; @c [[nodiscard]] — return value must not be discarded.
     * @note Invokes @c create_if(channel_type::PUCCH) to populate
     *       @c channel_idx[PUCCH] if not already set.
     */
    [[nodiscard]] pucch_params* get_pucch_params() noexcept
    {
        create_if(channel_type::PUCCH);
        return pucch.get();
    }

    /**
     * @brief Registers @c channel_type::CSI_RS and returns the @c csirs_params.
     *
     * @return Non-null non-owning pointer to the @c csirs_params for this slot
     *         command; @c [[nodiscard]] — return value must not be discarded.
     * @note Invokes @c create_if(channel_type::CSI_RS) to populate
     *       @c channel_idx[CSI_RS] if not already set.
     */
    [[nodiscard]] csirs_params* get_csirs_params() noexcept
    {
        create_if(channel_type::CSI_RS);
        return csirs.get();
    }

    /**
     * @brief Registers @c channel_type::PDCCH_DL and returns the shared
     *        @c pdcch_group_params.
     *
     * Convenience overload; equivalent to
     * @c get_pdcch_params(channel_type::PDCCH_DL).
     *
     * @return Non-null pointer to the @c pdcch_group_params shared by both
     *         PDCCH_DL and PDCCH_UL; @c channel_idx[PDCCH_DL] is populated
     *         as a side effect.
     */
    [[nodiscard]] pdcch_group_params* get_pdcch_params() noexcept
    {
        return get_pdcch_params(channel_type::PDCCH_DL);
    }

    /**
     * @brief Registers @p ch in @c channel_idx[] and returns the shared
     *        @c pdcch_group_params.
     *
     * PDCCH_DL and PDCCH_UL share one @c pdcch_group_params object; separate
     * @c channel_idx entries let task dispatch distinguish them.  To register
     * both variants, call this function once per @c channel_type value.
     *
     * @note Invokes @c create_if(ch) to populate @c channel_idx[ch] if not
     *       already set.
     *
     * @param[in] ch  Must be @c channel_type::PDCCH_DL or
     *                @c channel_type::PDCCH_UL; any other value is a precondition
     *                violation.
     * @return Non-null pointer to the @c pdcch_group_params instance.
     */
    [[nodiscard]] pdcch_group_params* get_pdcch_params(channel_type ch) noexcept
    {
        ensure_pdcch_params(ch);
        return pdcch.get();
    }

    /**
     * Registers @p ch in @c channel_idx[] without returning the params.
     *
     * Command form of @c get_pdcch_params(ch) for callers that need only the
     * registration / pre-allocation side effect — e.g. priming slot-command
     * storage on the message thread before a worker writes to it. Avoids
     * discarding the @c [[nodiscard]] pointer at such call sites.
     *
     * @param[in] ch  Must be @c channel_type::PDCCH_DL or @c channel_type::PDCCH_UL;
     *                any other value is a precondition violation.
     */
    void ensure_pdcch_params(channel_type ch) noexcept
    {
        gsl_Expects(ch == channel_type::PDCCH_DL || ch == channel_type::PDCCH_UL);
        create_if(ch);
    }

    /**
     * @brief Registers @c channel_type::PRACH and returns the @c prach_params.
     *
     * @return Non-null non-owning pointer to the @c prach_params for this slot
     *         command; @c [[nodiscard]] — return value must not be discarded.
     * @note Invokes @c create_if(channel_type::PRACH) to populate
     *       @c channel_idx[PRACH] if not already set.
     */
    [[nodiscard]] prach_params* get_prach_params() noexcept {
        create_if(channel_type::PRACH);
        return prach.get();
    }

    /**
     * @brief Registers @c channel_type::PBCH and returns the @c pbch_group_params.
     *
     * @return Non-null non-owning pointer to the @c pbch_group_params for this
     *         slot command; @c [[nodiscard]] — return value must not be discarded.
     * @note Invokes @c create_if(channel_type::PBCH) to populate
     *       @c channel_idx[PBCH] if not already set.
     */
    [[nodiscard]] pbch_group_params* get_pbch_params() noexcept {
        create_if(channel_type::PBCH);
        return pbch.get();
    }

    /**
     * @brief Registers @c channel_type::SRS and returns the @c srs_params.
     *
     * @return Non-null non-owning pointer to the @c srs_params for this slot
     *         command; @c [[nodiscard]] — return value must not be discarded.
     * @note Invokes @c create_if(channel_type::SRS) to populate
     *       @c channel_idx[SRS] if not already set.
     */
    [[nodiscard]] srs_params* get_srs_params() noexcept
    {
        create_if(channel_type::SRS);
        return srs.get();
    }

    /**
     * @brief Registers @c channel_type::BFW and returns the @c bfw_params.
     *
     * @return Non-null non-owning pointer to the @c bfw_params for this slot
     *         command; @c [[nodiscard]] — return value must not be discarded.
     * @note Invokes @c create_if(channel_type::BFW) to populate
     *       @c channel_idx[BFW] if not already set.
     */
    [[nodiscard]] bfw_params* get_bfw_params() noexcept
    {
        create_if(channel_type::BFW);
        return bfw.get();
    }

    void create_if(channel_type chType) noexcept
    {
        auto index = channel_idx[chType];
        if (index == channel_type::NONE)
        {
            channel_array_size++;
            channels[channel_array_size - 1] = chType;
            index = channel_array_size - 1;
            channel_idx[chType] = index;

            // All channel params are eagerly allocated in constructor; create_if only registers the channel, no lazy allocation needed.
        }
    }

    /**
     * @brief Inverse of @c create_if: removes @p ch from @c channels[] and @c channel_idx[].
     *
     * Later channels shift down one slot, so @c channels[] stays dense and in
     * registration order, and @c channel_array_size drops by one. The channel's
     * params are left untouched.
     *
     * @param[in] ch  Channel to remove.
     * @return true when @p ch was registered and is now removed; false when it
     *         was not registered or its index was out of range. Return value
     *         must be checked.
     */
    [[nodiscard]] bool unregister_if(const channel_type ch) noexcept
    {
        if (ch >= channel_type::CHANNEL_MAX)
        {
            return false;
        }
        const uint32_t idx = channel_idx[ch];
        if (idx == channel_type::NONE || idx >= channel_array_size)
        {
            return false;
        }
        for (uint32_t i = idx; i + 1u < channel_array_size; ++i)
        {
            channels[i] = channels[i + 1u];
            channel_idx[channels[i]] = i;
        }
        channels[channel_array_size - 1u] = channel_type::NONE;
        --channel_array_size;
        channel_idx[ch] = channel_type::NONE;
        return true;
    }

    void reset() noexcept
    {
        channel_array_size = 0;
        channels.fill(channel_type::NONE);
        channel_idx[channel_type::PUSCH] = channel_type::NONE;
        channel_idx[channel_type::PDSCH] = channel_type::NONE;
        channel_idx[channel_type::PUCCH] = channel_type::NONE;
        channel_idx[channel_type::CSI_RS] = channel_type::NONE;
        channel_idx[channel_type::PDCCH_DL] = channel_type::NONE;
        channel_idx[channel_type::PDCCH_UL] = channel_type::NONE;
        channel_idx[channel_type::PRACH] = channel_type::NONE;
        channel_idx[channel_type::PBCH] = channel_type::NONE;
        channel_idx[channel_type::SRS] = channel_type::NONE;
        channel_idx[channel_type::BFW] = channel_type::NONE;
        pdsch->reset();
        pucch->reset();
        pdcch->reset();
        prach->reset();
        csirs->reset();
        pbch->reset();
        pusch->reset();
        srs->reset();
        bfw->reset();
        fh_params.reset();
        slot.type = SLOT_NONE;
        if (pmWeights) {
            pmWeights->reset();
        }
    }

    void create_pm_group(bool enablePc, uint16_t max_cells_pm) {
        if (!pmWeights && enablePc) {
            pmWeights = std::make_unique<pm_group>(enablePc, max_cells_pm);
        }
    }

    [[nodiscard]] pm_group* get_pm_group() {
        return pmWeights.get();
    }
};

using cell_commands = std::vector<cell_sub_command>;
/**
 A slot command consists of slot (3GPP , SFN, SLOT) and list of
 cell sub commands . Each sub command again contains a list of
 channels which contain the phy parameter to run a single pipeline.
 This structure needs to be revisted when cuPHY publishes new API
 for each pipeline
 */
struct slot_command
{
    // Array of per cell commands
    cell_commands cells;
    cell_group_command cell_groups;
    nanoseconds tick_original;

    explicit slot_command(const slot_command_layout& layout)
        : cells(layout.max_cells)          // slot_command sizes its own cells vector
        , cell_groups(layout)
    {}

    /// Reset all sub-commands and tick_original so this slot_command entry can be reused.
    ///
    /// Release fence: all reset writes above are ordered before any subsequent
    /// load that a future message-processing thread performs on this
    /// slot_command_array entry when the ring slot is reused, ensuring a clean
    /// slate on weakly-ordered aarch64/Grace CPUs.
    ///
    /// The acquire side is the tasks_in_flight.fetch_sub(1, memory_order_acq_rel)
    /// in PHY_module::on_slot_channel_task_complete()
    /// (cuphyl2adapter/lib/nvPHY/nv_phy_slot_dispatch.cpp) that gates this call.
    void reset() noexcept
    {
        cell_groups.reset();
        for (auto& cell : cells)
        {
            cell.reset();
        }
        tick_original = nanoseconds{};
        std::atomic_thread_fence(std::memory_order_release);
    }
};

struct ul_output_msg_buffer
{
    // need buffer type
    void* cookie; //used internally
    nv_ipc_msg_t ipc_msg;
    // CPU or GPU Buffer
    uint8_t* data_buf;
    // Intially
    std::size_t total_bytes;
    /// number of TB
    uint32_t numTB;
    // array of offset
    std::vector<uint32_t> tb_offset;

    uint32_t num_cells{}; //!< Number of cells with pre-allocated nvIPC messages (GT-11677 Phase 2)
    std::array<nv_ipc_msg_t, UL_MAX_CELLS_PER_SLOT> cell_ipc_msgs{}; /*!< Per-cell nvIPC message handles.
                                                                           cell_ipc_msgs[0] mirrors ipc_msg/data_buf for cell 0;
                                                                           cell_ipc_msgs[1..num_cells-1] hold pre-allocated messages for other cells. */
    bool zero_copy{}; //!< True when L1 D2H wrote directly into the nvIPC data buffer(s)
    std::array<int32_t, UL_MAX_CELLS_PER_SLOT> cell_index_list{}; /*!< Cell index of the messages of cell c, recorded
                                                                    when they are allocated. A release uses it to pick
                                                                    the nvIPC transport, so a buffer left over from an
                                                                    earlier slot goes back to the transport it came
                                                                    from even if the current slot has other cells. */
    std::array<uint32_t, UL_MAX_CELLS_PER_SLOT> transport_generation{}; /*!< nvIPC reset generation of the transport of
                                                                           cell c when its messages were allocated. After
                                                                           an nvIPC reset the handles are stale: they are
                                                                           dropped, not released or sent. */

    // Per-cell CRC, UCI and RX_PE_NOISE_VARIANCE indication messages allocated in PUSCH setup, so
    // the UL callback does not allocate them. A sender clears msg_buf when it takes one;
    // release_ul_ind_msgs() returns the rest.
    uint32_t num_ind_cells{}; //!< Number of cells with pre-allocated indication messages
    std::array<nv_ipc_msg_t, UL_MAX_CELLS_PER_SLOT> crc_ipc_msgs{}; //!< Pre-allocated CRC.indication message of each cell position
    std::array<nv_ipc_msg_t, UL_MAX_CELLS_PER_SLOT> uci_ipc_msgs{}; //!< Pre-allocated UCI.indication message of each cell position
    std::array<nv_ipc_msg_t, UL_MAX_CELLS_PER_SLOT> pn_ipc_msgs{};  //!< Pre-allocated RX_PE_NOISE_VARIANCE.indication message of each cell position

    void reset()
    {
        cookie      = nullptr;
        ipc_msg     = {};
        data_buf    = nullptr;
        total_bytes = 0;
        numTB       = 0;
        tb_offset.clear();
        num_cells   = 0;
        cell_ipc_msgs.fill({});
        zero_copy   = false;
        cell_index_list.fill(0);
        transport_generation.fill(0);
        num_ind_cells = 0;
        crc_ipc_msgs.fill({});
        uci_ipc_msgs.fill({});
        pn_ipc_msgs.fill({});
    }
};

using ul_alloc_buffer = void (*)(void* context, ul_output_msg_buffer&, const pusch_params&);
// need more info for RNTIS for which TB are generated and TB offsets if multiple TB are generated
using ul_slot_callback = void (*)(void* context,
                                   uint32_t nCrc,
                                   ul_output_msg_buffer&,
                                   const slot_indication&,
                                   const pusch_params&,
                                   ::cuphyPuschDataOut_t const*,
                                   ::cuphyPuschStatPrms_t const*);

/*using ul_prach_callback = std::function<void ( slot_command_api::slot_indication&,
                                               const prach_params& params,
                                            const uint32_t* num_detectedPrmb,
                                            const void** prmbIndex_estimates,
                                            const void** prmbDelay_estimates,
                                            const void** prmbPower_estimates,
                                            const void* ant_rssi,
                                            const void* rssi)>; */

//Change
using ul_prach_callback = void (*)(void* context,
                                   slot_command_api::slot_indication&,
                                   const prach_params& params,
                                   const uint32_t* num_detectedPrmb,
                                   const void* prmbIndex_estimates,
                                   const void* prmbDelay_estimates,
                                   const void* prmbPower_estimates,
                                   const void* ant_rssi,
                                   const void* rssi,
                                   const void* interference);

using ul_uci_callback = void (*)(void* context,
                                 slot_indication&,
                                 const pucch_params&,
                                 const uci_output_params&);

using ul_uci_callback2 = void (*)(void* context,
                                  slot_indication&,
                                  const pucch_params&,
                                  const cuphyPucchDataOut_t&);
using ul_uci_early_callback = void (*)(void* context,
                                       const slot_indication&,
                                       const pusch_params&,
                                       ::cuphyPuschDataOut_t const*,
                                       ::cuphyPuschStatPrms_t const*,
                                       nanoseconds t0_original);
using ul_srs_callback = void (*)(void* context,
                                 ul_output_msg_buffer&,
                                 const slot_indication&,
                                 srs_params&, // Callback consumes the reserved SRS.IND descriptors.
                                 ::cuphySrsDataOut_t const*,
                                 ::cuphySrsStatPrms_t const*,
                                 const std::array<bool,UL_MAX_CELLS_PER_SLOT>&);
using ul_free_harq_buffer = void (*)(void* context,
                                     const ReleasedHarqBufferInfo& freed_harq_buffer_data,
                                     slot_command_api::pusch_params* params,
                                     uint16_t sfn,
                                     uint16_t slot);

using fh_done_using_bfw_coeff_buffer = void (*)(void* context, uint8_t*);

using fh_done_using_static_bfw_coeff_buffer = void (*)(void* context, uint8_t*);

using ul_tx_error = void (*)(void* context,
                             const slot_command_api::slot_indication&,
                             uint16_t,
                             uint16_t,
                             std::array<uint32_t,UL_MAX_CELLS_PER_SLOT>&,
                             uint8_t,
                             bool);

struct ul_slot_callbacks
{
    /// Unused
    ul_alloc_buffer alloc_fn;
    void* alloc_fn_context{};  //!< Context pointer for alloc_fn
    ul_slot_callback callback_fn;
    void* callback_fn_context{};  //!< Context pointer for callback_fn
    ul_prach_callback prach_cb_fn;
    void* prach_cb_context{};  //!< Context pointer for prach_cb_fn
    /// Used only for gNB - Harq indication
    // No support for SR and CSI
    ul_uci_callback uci_cb_fn;
    void* uci_cb_context{};  //!< Context pointer for uci_cb_fn
    ul_uci_callback2 uci_cb_fn2;
    void* uci_cb_fn2_context{};  //!< Context pointer for uci_cb_fn2
    ul_uci_early_callback callback_fn_early_uci;
    void* callback_fn_early_uci_context{};  //!< Context pointer for callback_fn_early_uci
    ul_srs_callback srs_cb_fn;
    void* srs_cb_context{};  //!< Context pointer for srs_cb_fn
    fh_done_using_bfw_coeff_buffer fh_bfw_coeff_usage_done_fn;
    void* fh_bfw_coeff_usage_done_fn_context{};  //!< Context pointer for fh_bfw_coeff_usage_done_fn
    ul_tx_error ul_tx_error_fn;
    void* ul_tx_error_fn_context{};  //!< Context pointer for ul_tx_error_fn
    ul_free_harq_buffer ul_free_harq_buffer_fn;
    void* ul_free_harq_buffer_fn_context{};  //!< Context pointer for ul_free_harq_buffer_fn
};

// may need more changes
using dl_slot_callback = void (*)(void* context, const slot_command_api::pdsch_params*);


using fh_prepare_callback = void (*)(void* context,
                                     slot_command_api::cell_group_command*,
                                     uint8_t /* cell_id */);

using dl_tx_error = void (*)(void* context,
                             const slot_command_api::slot_indication&,
                             uint16_t,
                             uint16_t,
                             std::array<uint32_t,DL_MAX_CELLS_PER_SLOT>&,
                             uint8_t);

using l1_exit_error = std::function<void(uint16_t,uint16_t,std::array<uint32_t,DL_MAX_CELLS_PER_SLOT>&,uint8_t)>;

struct dl_slot_callbacks
{
    dl_slot_callback callback_fn;
    void* callback_fn_context{};  //!< Context pointer for callback_fn

    fh_prepare_callback fh_prepare_callback_fn;
    void* fh_prepare_callback_fn_context{};  //!< Context pointer for fh_prepare_callback_fn
    fh_prepare_callback_params fh_prepare_cb_prms;
    fh_done_using_bfw_coeff_buffer fh_bfw_coeff_usage_done_fn;
    void* fh_bfw_coeff_usage_done_fn_context{};  //!< Context pointer for fh_bfw_coeff_usage_done_fn
    dl_tx_error dl_tx_error_fn;
    void* dl_tx_error_fn_context{};  //!< Context pointer for dl_tx_error_fn
    l1_exit_error l1_exit_error_fn;
};

struct callbacks {
    ul_slot_callbacks ul_cb;
    dl_slot_callbacks dl_cb;
};

}
#endif /* SLOT_COMMAND_API_HPP_INCLUDED_ */
