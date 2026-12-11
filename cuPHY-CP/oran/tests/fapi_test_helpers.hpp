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

#ifndef AERIAL_ORAN_TESTS_FAPI_TEST_HELPERS_HPP
#define AERIAL_ORAN_TESTS_FAPI_TEST_HELPERS_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <span>
#include <system_error>
#include <vector>

#include <scf_5g_fapi.h>

#include "oran/bfw_store.hpp"
#include "oran/bfw_utils.hpp"
#include "oran/cplane_generator.hpp"
#include "oran/cplane_types.hpp"
#include "oran/csi_rs_utils.hpp"
#include "oran/fapi_to_cplane.hpp"
#include "oran/numerology.hpp"
#include "oran/pmi_beam_utils.hpp"
#include "oran/prach_utils.hpp"
#include "oran/ssb_utils.hpp"

namespace aerial::oran::test {

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

/// Build a BeamMapping with sequential IDs on the first 16 ports (e.g. 100..115).
[[nodiscard]] inline BeamMapping make_sequential_beam_mapping(std::uint16_t base) {
    BeamMapping m{};
    constexpr std::size_t FILLED_PORTS = 16;
    std::iota(m.begin(), m.begin() + FILLED_PORTS, base);
    return m;
}

[[nodiscard]] inline DynamicBfwCompletionRecord make_identity_completion_record_from_source(
        const DynamicBfwSource &src,
        std::uint16_t target_pdu_index,
        std::uint16_t rnti,
        std::uint8_t num_layers) {
    DynamicBfwCompletionRecord record{
            .target_pdu_index = target_pdu_index,
            .rnti = rnti,
            .rb_start = src.start_prb,
            .rb_size = src.num_prbs,
            .num_prgs = src.num_prgs,
            .prg_size = src.prg_size,
            .ue_layer_indices = {},
            .layer_base = 0,
            .num_layers = num_layers,
            .group_num_layers = num_layers,
            .host_bfws = src.host_bfws,
            .device_bfws = src.device_bfws,
            .host_bfws_iova = src.host_bfws_iova,
            .device_bfws_iova = src.device_bfws_iova,
            .num_antenna_ports = src.num_antenna_ports,
            .bfw_iq_bitwidth = src.bfw_iq_bitwidth,
    };
    std::iota(record.ue_layer_indices.begin(), record.ue_layer_indices.end(), std::uint8_t{0});
    return record;
}

// ============================================================================
// Common Test Data Structures
// ============================================================================

/// Basic PDU allocation configuration for test cases
struct PduConfig {
    std::uint16_t rb_start{};          //!< Starting resource block (BWP-relative)
    std::uint16_t rb_size{};           //!< Number of resource blocks
    std::uint8_t start_symbol_index{}; //!< Starting symbol index
    std::uint8_t num_of_symbols{};     //!< Number of symbols
    std::uint16_t bwp_start{};         //!< BWP start offset
};

/// PRB range (start, size) for expected allocation results
struct PrbRange {
    std::uint16_t rb_start{}; //!< Starting resource block
    std::uint16_t rb_size{};  //!< Number of resource blocks
};

// ============================================================================
// Common Test Constants
// ============================================================================

/// Default slot timing for test cases
inline constexpr OranSlotTiming DEFAULT_TEST_SLOT_TIMING{
        .frame_id = 100, .subframe_id = 5, .slot_id = 3};

/// Symbol duration for 30 kHz SCS in nanoseconds
inline constexpr std::uint64_t SYMBOL_DURATION_30_KHZ_NS = 35714;

/// Default base time for TX windows
inline constexpr std::uint64_t DEFAULT_TX_WINDOW_BASE_TIME = 1000000000ULL;

/// Pre-reserve CPlaneSlotData pools so fail-closed appends succeed in tests.
/// Production reserves FH caps in CPlaneGenerator; tests use modest sizes.
inline void reserve_test_slot_data(CPlaneSlotData &slot_data) { slot_data.reserve(64, 256, 256); }

/// Fill UL_TTI.request PDU-count fields for FAPI 10.02 and 10.04 layouts.
/// Adjacent uint16_t counts map 1:1 onto FAPI UL_TTI fields; a param struct
/// would churn every test call site without changing behavior.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
inline void set_ul_tti_pdu_counts(
        scf_fapi_ul_tti_req_t &req,
        const std::uint16_t num_pdus,
        const std::uint16_t num_prach,
        const std::uint16_t num_pusch,
        const std::uint16_t num_pucch,
        const std::uint16_t num_srs = 0) {
#ifdef SCF_FAPI_10_04
    req.num_pdus = num_pdus;
    req.nPDUsOfEachType[UL_TTI_NPDUS_IDX_PRACH] = num_prach;
    req.nPDUsOfEachType[UL_TTI_NPDUS_IDX_PUSCH] = num_pusch;
    req.nPDUsOfEachType[UL_TTI_NPDUS_IDX_PUCCH_F01] = num_pucch;
    req.nPDUsOfEachType[UL_TTI_NPDUS_IDX_SRS] = num_srs;
#else
    req.num_pdus = static_cast<std::uint8_t>(num_pdus);
    req.rach_present = num_prach > 0 ? 1 : 0;
    req.num_ulsch = static_cast<std::uint8_t>(num_pusch);
    req.num_ulcch = static_cast<std::uint8_t>(num_pucch);
    static_cast<void>(num_srs);
#endif
}
// NOLINTEND(bugprone-easily-swappable-parameters)

/// Write the PDCCH SS power-control byte. Same offset in both FAPI layouts;
/// 10.04 names the member `power_control_offset_ss_profile_nr`.
inline void
set_pdcch_power_control_offset_ss(scf_fapi_pdcch_tx_power_info_t &pwr, const std::uint8_t value) {
#ifdef SCF_FAPI_10_04
    pwr.power_control_offset_ss_profile_nr = static_cast<std::int8_t>(value);
#else
    pwr.power_control_offset_ss = value;
#endif
}

/// Pre-reserve a standalone chunk vector used with find_contiguous_* / extract_*.
inline void reserve_test_chunks(std::vector<PrbChunk> &chunks, const std::size_t n = 256) {
    chunks.reserve(n);
}

// ============================================================================
// UL PDU Parameter Structs
// ============================================================================

/// PUCCH PDU configuration for tests
struct PucchPduConfig {
    std::uint16_t bwp_start{};            //!< BWP start RB
    std::uint16_t prb_start{};            //!< PRB start
    std::uint16_t prb_size{1};            //!< PRB size
    std::uint8_t start_symbol{};          //!< Start symbol index
    std::uint8_t num_symbols{14};         //!< Number of symbols
    std::uint8_t freq_hop_flag{};         //!< Frequency hopping flag
    std::uint16_t second_hop_prb{};       //!< Second hop PRB
    std::uint16_t rnti{0x1234};           //!< UE RNTI
    std::uint8_t format_type{};           //!< PUCCH format type
    std::uint16_t initial_cyclic_shift{}; //!< Initial cyclic shift
    std::uint8_t time_domain_occ_idx{};   //!< Time-domain OCC index
    std::uint8_t dig_bf_interfaces{};     //!< UL BF interfaces (0 = no BF)
    BeamMapping beam_ids{};               //!< Per-port beam IDs for UL BF struct
};

/// SRS PDU configuration for tests
struct SrsPduConfig {
    std::uint16_t bwp_start{};            //!< BWP start RB
    std::uint8_t config_index{};          //!< SRS config index
    std::uint8_t bandwidth_index{};       //!< Bandwidth index
    std::uint8_t frequency_position{};    //!< Frequency position
    std::uint16_t frequency_shift{};      //!< Frequency shift
    std::uint8_t time_start_position{13}; //!< Time start position
    std::uint8_t num_symbols_idx{};       //!< FAPI num_symbols index (0→1, 1→2, 2→4, 3→8)
    std::uint8_t num_repetitions_idx{};   //!< FAPI num_repetitions index (0→1, 1→2, 2→4)
    std::uint8_t frequency_hopping{};     //!< Frequency hopping flag
    std::uint8_t resource_type{};         //!< 0=aperiodic, 1=semi-persistent, 2=periodic
    std::uint16_t t_srs{1};               //!< T_SRS periodicity
    std::uint16_t t_offset{};             //!< T_offset
};

/// PRACH PDU configuration for tests
struct PrachPduConfig {
    std::uint8_t prach_format{};       //!< PRACH format
    std::uint8_t num_ra{};             //!< Number of RA occasions
    std::uint8_t prach_start_symbol{}; //!< PRACH start symbol
    std::uint8_t num_prach_ocas{1};    //!< Number of PRACH occasions
    std::uint8_t dig_bf_interfaces{};  //!< UL BF interfaces (0 = no BF)
    BeamMapping beam_ids{};            //!< Per-port beam IDs for UL BF struct
};

/// Configuration parameters for PRACH test config creation
struct PrachConfigParams {
    std::uint8_t mu{1};               //!< Numerology (0=15kHz, 1=30kHz, etc.)
    std::uint8_t num_fd_occasions{4}; //!< Number of FD occasions
    std::array<std::int32_t, MAX_PRACH_FD_OCCASIONS> freq_offsets{
            //!< Frequency offsets per occasion
            100,
            200,
            300,
            400};
    std::uint16_t time_offset{484}; //!< Time offset
    std::uint32_t fft_size{4096};   //!< FFT size
    std::uint16_t cp_length{0};     //!< CP length
};

/// PUSCH PDU configuration for tests (includes optional payload section control)
struct PuschPduConfig {
    std::uint16_t rnti{0x1234};                  //!< UE RNTI
    std::uint8_t num_of_layers{1};               //!< Number of MIMO layers
    std::uint16_t rb_start{};                    //!< Starting resource block
    std::uint16_t rb_size{50};                   //!< Number of resource blocks
    std::uint8_t start_symbol_index{};           //!< Starting symbol index
    std::uint8_t num_of_symbols{14};             //!< Number of symbols
    std::uint16_t dmrs_ports{0x0001};            //!< DMRS port bitmap
    std::uint8_t scid{};                         //!< Scrambling ID (0 or 1)
    std::uint16_t pdu_bitmap{};                  //!< Bits 0,1,2,3 gate optional sections
    std::uint8_t transform_precoding{1};         //!< 0 = DFT-s-OFDM enabled
    std::uint8_t dmrs_config_type{};             //!< 0 = Type 1, 1 = Type 2
    std::uint8_t num_dmrs_cdm_groups_no_data{2}; //!< SE24 cdmWithoutData; Phase-1 ULPI-A requires 2
    std::uint8_t num_ptrs_ports{};               //!< PTRS port count (when bitmap bit 2 set)
    std::uint8_t dig_bf_interfaces{};            //!< UL BF interfaces (0 = no BF)
    BeamMapping beam_ids{};                      //!< Per-port beam IDs for UL BF struct
};

/// Compute PUSCH PDU wire size for variable-length PTRS section.
[[nodiscard]] constexpr std::size_t get_pusch_ptrs_size(const std::uint8_t num_ptrs_ports) {
    return sizeof(scf_fapi_pusch_ptrs_t) +
           static_cast<std::size_t>(num_ptrs_ports) * sizeof(scf_fapi_pusch_ptrs_port_info_t) +
           sizeof(scf_fapi_pusch_ptrs_end_t);
}

/// Compute total PUSCH PDU wire size (header + fixed struct + optional sections).
/// Does NOT include BF struct — that is appended separately.
[[nodiscard]] constexpr std::size_t get_pusch_pdu_total_size(
        const std::uint16_t pdu_bitmap,
        const std::uint8_t transform_precoding,
        const std::uint8_t num_ptrs_ports = 0) {
    constexpr std::size_t PDU_HEADER_SIZE = 2 * sizeof(std::uint16_t);
    std::size_t size = PDU_HEADER_SIZE + sizeof(scf_fapi_pusch_pdu_t);
    if ((pdu_bitmap & 0x1U) != 0U) {
        size += sizeof(scf_fapi_pusch_data_t);
    }
    if ((pdu_bitmap & 0x2U) != 0U) {
        size += sizeof(scf_fapi_pusch_uci_t);
    }
    if ((pdu_bitmap & 0x4U) != 0U) {
        size += get_pusch_ptrs_size(num_ptrs_ports);
    }
    if (transform_precoding == 0 && (pdu_bitmap & 0x8U) != 0U) {
        size += sizeof(scf_fapi_pusch_dftsofdm_t);
    }
    return size;
}

/// Configuration for building mixed PDU UL_TTI request
struct MixedPduRequestConfig {
    std::vector<scf_fapi_pusch_pdu_t> pusch_pdus; //!< PUSCH PDUs
    std::vector<scf_fapi_pucch_pdu_t> pucch_pdus; //!< PUCCH PDUs
    std::vector<scf_fapi_srs_pdu_t> srs_pdus;     //!< SRS PDUs
    std::vector<scf_fapi_prach_pdu_t> prach_pdus; //!< PRACH PDUs
    std::uint16_t sfn{200};                       //!< UL_TTI SFN (SRS hopping)
    std::uint16_t slot{23};                       //!< UL_TTI slot (SRS hopping)
};

// ============================================================================
// DL PDU Parameter Structs
// ============================================================================

/// Per-PRG beamforming configuration for multi-PRG BF structs
struct PrgBeamConfig {
    std::uint16_t pmi_idx{}; //!< PMI index for this PRG
    BeamMapping beam_ids{};  //!< Beam IDs (dig_bf_interfaces entries used)
};

/// PDSCH PDU creation parameters
struct PdschPduParams {
    std::uint16_t bwp_start{};      //!< BWP start RB
    std::uint16_t rb_start{};       //!< Start RB
    std::uint16_t rb_size{};        //!< RB size
    std::uint8_t start_sym_index{}; //!< Start symbol index
    std::uint8_t num_symbols{};     //!< Number of symbols
    std::uint8_t num_codewords{1};  //!< Number of codewords
    // Port-mask-relevant fields
    std::uint16_t rnti{0x1234};       //!< UE RNTI
    std::uint16_t dmrs_ports{0x0001}; //!< Default: single DMRS port
    std::uint8_t scid{};              //!< Scrambling ID (0 or 1)
    std::uint8_t num_layers{1};       //!< Number of MIMO layers
    std::uint16_t pdu_bitmap{};       //!< Bit 0 = PTRS present (adds 5-byte skip)
    std::uint8_t resource_alloc{1};   //!< 0 = RA Type 0 (bitmap), 1 = RA Type 1 (contiguous)
    std::array<std::uint8_t, 36> rb_bitmap{}; //!< RA Type 0 bitmap (only when resource_alloc==0)
    // Beamforming / precoding
    std::uint8_t dig_bf_interfaces{}; //!< 0 = no beamforming streams
    std::uint16_t pmi_idx{};          //!< First PRG's PMI index
    BeamMapping beam_ids{};           //!< Per-port beam IDs for BF struct (single-PRG)
    // Multi-PRG support (num_prgs > 1 uses prgs[] instead of pmi_idx/beam_ids)
    std::uint8_t num_prgs{1};            //!< Number of PRGs
    std::array<PrgBeamConfig, 4> prgs{}; //!< Per-PRG config (PMI + beam IDs)
    // Modulation compression fields
    std::uint8_t qam_mod_order{
            6}; //!< Codeword QAM mod order (FAPI: 2=QPSK,4=16QAM,6=64QAM,8=256QAM)
    std::uint8_t num_dmrs_cdm_grps_no_data{2}; //!< 1=muxed, 2/3=non-muxed
    std::uint16_t dl_dmrs_sym_pos{0x0004};     //!< 14-bit DMRS symbol bitmap
    std::uint8_t power_control_offset{8};      //!< FAPI power_control_offset (0dB = 8)
    std::uint8_t power_control_offset_ss{1};   //!< FAPI power_control_offset_ss (0dB = 1)
};

/// SSB PDU creation parameters
struct SsbPduParams {
    std::uint8_t ssb_block_index{};       //!< SSB block index
    std::uint16_t ssb_offset_point_a{};   //!< SSB offset from point A
    std::uint8_t ssb_subcarrier_offset{}; //!< SSB subcarrier offset (kSSB)
    std::uint8_t dig_bf_interfaces{};     //!< 0 = no beamforming streams
    std::uint16_t pmi_idx{};              //!< First PRG's PMI index
    BeamMapping beam_ids{};               //!< Per-port beam IDs for BF struct
    std::uint8_t beta_pss{};              //!< SSB beta_pss (0=0dB, 1=3dB)
};

/// CSI-RS PDU creation parameters
struct CsiRsPduParams {
    std::uint8_t row{};                                     //!< Row index
    std::uint16_t freq_domain{};                            //!< Frequency domain config
    std::uint8_t sym_l0{};                                  //!< Symbol index L0
    std::uint8_t sym_l1{};                                  //!< Symbol index L1
    std::uint16_t start_rb{};                               //!< Start RB
    std::uint16_t num_of_rbs{};                             //!< Number of RBs
    CsiRsFreqDensity csi_rs_density{CsiRsFreqDensity::One}; //!< CSI-RS density
    std::uint8_t dig_bf_interfaces{};                       //!< 0 = no beamforming streams
    std::uint16_t pmi_idx{};                                //!< First PRG's PMI index
    BeamMapping beam_ids{};                                 //!< Per-port beam IDs for BF struct
    std::uint8_t power_control_offset_ss{1}; //!< FAPI power_control_offset_ss (0dB = 1)
    std::uint8_t csi_type{};                 //!< 0=TRS, 1=NZP, 2=ZP
};

/// PDCCH PDU creation parameters
struct PdcchPduParams {
    std::array<std::uint8_t, 6> freq_domain_resource{}; //!< Frequency domain resource
    std::uint8_t start_sym_index{};                     //!< Start symbol index
    std::uint8_t duration_sym{};                        //!< Duration in symbols
    std::uint16_t bwp_start{};                          //!< BWP start RB
    std::uint8_t dig_bf_interfaces{};                   //!< 0 = no beamforming streams
    std::uint16_t pmi_idx{};                            //!< First PRG's PMI index
    BeamMapping beam_ids{};                             //!< Per-port beam IDs for BF struct
    std::uint8_t power_control_offset_ss{1};            //!< FAPI power_control_offset_ss (0dB = 1)
    std::uint8_t num_dl_dci{}; //!< 0 = no DCI/BF/power, 1 = writes DCI+BF+power
};

// ============================================================================
// Common Helper Function Declarations
// ============================================================================

/// Create test TX windows with optional base time
OranTxWindows create_test_tx_windows(std::uint64_t base_time = DEFAULT_TX_WINDOW_BASE_TIME);

/// Create 30 kHz numerology for tests
OranNumerology create_30khz_numerology();

/// Create numerology from mu value (0=15kHz, 1=30kHz, 2=60kHz, 3=120kHz)
OranNumerology create_numerology(std::uint8_t mu);

// ============================================================================
// UL Helper Function Declarations
// ============================================================================

/// Create a basic PUSCH PDU with default values
scf_fapi_pusch_pdu_t create_basic_pusch_pdu();

/// Create PUSCH PDU matching test vector
scf_fapi_pusch_pdu_t create_pusch_test_vector_pdu();

/// Create PUSCH PDU from allocation config
scf_fapi_pusch_pdu_t create_pusch_pdu_from_config(const PduConfig &config);

/// Convert a single PUSCH PDU to C-plane (convenience wrapper)
std::error_code convert_single_pusch_pdu_to_cplane(
        const scf_fapi_pusch_pdu_t &pdu,
        const OranSlotTiming &slot_timing,
        std::uint16_t num_antenna_ports,
        const OranTxWindows &tx_windows,
        const OranNumerology &numerology,
        CPlaneSlotData &slot_data);

/// Create UL_TTI request with multiple PUSCH PDUs
std::vector<std::uint8_t>
create_ul_tti_request_with_multiple_pusch(const std::vector<scf_fapi_pusch_pdu_t> &pusch_pdus);

/// Create UL_TTI request with a single PUSCH PDU (test vector)
std::vector<std::uint8_t> create_ul_tti_request_with_pusch();

/// Create PUCCH PDU from config
scf_fapi_pucch_pdu_t create_pucch_pdu(const PucchPduConfig &cfg);

/// Create SRS PDU from config
scf_fapi_srs_pdu_t create_srs_pdu(const SrsPduConfig &cfg);

/// Create PRACH PDU from config
scf_fapi_prach_pdu_t create_prach_pdu(const PrachPduConfig &cfg);

/// Create PRACH config from params
PrachConfig create_test_prach_config(const PrachConfigParams &params = {});

/// Create PRACH config with just mu value (convenience overload)
PrachConfig create_test_prach_config(std::uint8_t mu);

/// Create UL_TTI request with mixed PDU types
std::vector<std::uint8_t> create_ul_tti_request_mixed(const MixedPduRequestConfig &cfg);

/// Create UL_TTI request with a single PUSCH PDU including optional payload sections.
/// Optional sections are zero-filled but correctly sized per pdu_bitmap.
std::vector<std::uint8_t> create_ul_tti_request_with_pusch_payload(const PuschPduConfig &cfg);

/// Create UL_TTI request with one or more PUCCH PDUs, each with a UL BF struct
std::vector<std::uint8_t> create_ul_tti_request_with_pucch(std::span<const PucchPduConfig> configs);

/// Create UL_TTI request with a single PUCCH PDU (+ optional UL BF struct)
std::vector<std::uint8_t> create_ul_tti_request_with_pucch(const PucchPduConfig &cfg);

/// Create UL_TTI request with a single PRACH PDU (beam_index field populated)
std::vector<std::uint8_t> create_ul_tti_request_with_prach(
        const PrachPduConfig &cfg, const PrachConfigParams &prach_params = {});

// ============================================================================
// Beamforming Struct Helpers
// ============================================================================

/// Minimum beamforming struct size: header (5 bytes) + 1 PRG of (1 + dig_bf_interfaces) uint16s
constexpr std::size_t get_min_bf_size(const std::uint8_t dig_bf_interfaces) {
    const auto header = sizeof(scf_fapi_tx_precoding_beamforming_t);
    if (dig_bf_interfaces == 0) {
        return header;
    }
    return header + (1 + dig_bf_interfaces) * sizeof(std::uint16_t);
}

/// BF struct size for arbitrary PRG count.
/// When dig_bf_interfaces == 0, L2 encodes only the fixed header (no per-PRG PMI/beam data).
constexpr std::size_t
get_bf_size(const std::uint8_t num_prgs, const std::uint8_t dig_bf_interfaces) {
    const auto header = sizeof(scf_fapi_tx_precoding_beamforming_t);
    if (dig_bf_interfaces == 0) {
        return header;
    }
    return header +
           static_cast<std::size_t>(num_prgs) * (1 + dig_bf_interfaces) * sizeof(std::uint16_t);
}

/// Write a minimal 1-PRG beamforming struct at the given buffer offset
void write_beamforming_struct(
        std::span<std::uint8_t> buf, std::uint8_t dig_bf_interfaces, std::uint16_t pmi_idx);

/// Write DL BF struct with explicit per-port beam IDs
void write_dl_beamforming_struct(
        std::span<std::uint8_t> buf,
        std::uint8_t dig_bf_interfaces,
        std::uint16_t pmi_idx,
        std::span<const std::uint16_t> beam_ids);

/// Write DL BF struct with multiple PRGs, each carrying its own PMI and beam IDs.
void write_dl_beamforming_struct_multi_prg(
        std::span<std::uint8_t> buf,
        std::uint8_t dig_bf_interfaces,
        std::span<const PrgBeamConfig> prgs);

/// Minimum buffer size for UL RX beamforming struct
constexpr std::size_t get_min_ul_bf_size(const std::uint8_t dig_bf_interfaces) {
    return sizeof(scf_fapi_rx_beamforming_t) +
           static_cast<std::size_t>(dig_bf_interfaces) * sizeof(std::uint16_t);
}

/// Write UL RX beamforming struct with explicit beam IDs
void write_ul_beamforming_struct(
        std::span<std::uint8_t> buf,
        std::uint8_t dig_bf_interfaces,
        std::span<const std::uint16_t> beam_ids);

// ============================================================================
// Config Factory Helpers
// ============================================================================

/// Default config: all flags false, no precoding
aerial::oran::OranCPlaneConfig make_dl_test_config(std::uint16_t num_ap);

/// BF-enabled config
aerial::oran::OranCPlaneConfig make_dl_bf_config(std::uint16_t num_ap);

/// Precoding-enabled config
aerial::oran::OranCPlaneConfig
make_dl_precoding_config(std::uint16_t num_ap, const aerial::oran::PmiConfig *pmi);

/// UL default config: all flags false
aerial::oran::OranCPlaneConfig make_ul_test_config(std::uint16_t num_ap);

/// UL BF-enabled config
aerial::oran::OranCPlaneConfig make_ul_bf_config(std::uint16_t num_ap);

/// ULPI-A enabled, empty rx-eaxc-id-group pool. Static; outlives any OranCPlaneConfig.
const aerial::oran::UlpiCPlaneConfig &ulpi_enabled_no_groups_config();

/// ULPI-A enabled UL config. Default pool is `ulpi_default` (4 groups × 8 ports).
/// The ULPI config it points at is kept alive for the test process.
aerial::oran::OranCPlaneConfig make_ulpi_ul_test_config(
        std::uint16_t num_ap, std::size_t n_groups = 4, std::size_t ports_per_group = 8);

// ============================================================================
// DL Helper Function Declarations
// ============================================================================

/// Get total size of PDSCH PDU including variable-length structures
std::size_t get_pdsch_pdu_total_size(
        std::uint8_t num_codewords = 1,
        std::uint8_t dig_bf_interfaces = 0,
        std::uint16_t pdu_bitmap = 0,
        std::uint8_t num_prgs = 1);

/// Create a basic PDSCH PDU with allocation fields (writes to buffer)
void create_basic_pdsch_pdu(std::span<std::uint8_t> buffer, const PdschPduParams &params);

/// Create a basic SSB PDU
scf_fapi_ssb_pdu_t create_basic_ssb_pdu(const SsbPduParams &params);

/// Create a basic CSI-RS PDU
scf_fapi_csi_rsi_pdu_t create_basic_csirs_pdu(const CsiRsPduParams &params);

/// Create a basic PDCCH PDU
scf_fapi_pdcch_pdu_t create_basic_pdcch_pdu(const PdcchPduParams &params);

/// Create DL_TTI request with a single PDSCH PDU
std::vector<std::uint8_t> create_dl_tti_request_with_pdsch(const PdschPduParams &params);

/// Create DL_TTI request with a single SSB PDU
std::vector<std::uint8_t> create_dl_tti_request_with_ssb(const SsbPduParams &params);

/// Create DL_TTI request with a single PDCCH PDU
std::vector<std::uint8_t> create_dl_tti_request_with_pdcch(const PdcchPduParams &params);

/// Create DL_TTI request with a single CSI-RS PDU
std::vector<std::uint8_t> create_dl_tti_request_with_csirs(const CsiRsPduParams &params);

/// Create empty DL_TTI request with specified timing
std::vector<std::uint8_t>
create_empty_dl_tti_request(std::uint16_t sfn = 100, std::uint16_t slot = 5);

/// Create empty UL_DCI request with specified timing
std::vector<std::uint8_t>
create_empty_ul_dci_request(std::uint16_t sfn = 100, std::uint16_t slot = 5);

/// Create UL_DCI request with a single PDCCH PDU
std::vector<std::uint8_t> create_ul_dci_request_with_pdcch(
        const PdcchPduParams &params, std::uint16_t sfn = 100, std::uint16_t slot = 5);

/// Build a DL_TTI request containing any combination of channels
struct MultiChannelDlRequest {
    std::optional<PdschPduParams> pdsch; //!< PDSCH (nullopt = omit)
    std::optional<PdcchPduParams> pdcch; //!< PDCCH (nullopt = omit)
    std::optional<SsbPduParams> ssb;     //!< SSB (nullopt = omit)
    std::optional<CsiRsPduParams> csirs; //!< CSI-RS (nullopt = omit)
};

/// Create DL_TTI request with multiple channel types
std::vector<std::uint8_t> create_dl_tti_request_multi_channel(const MultiChannelDlRequest &req);

/// Create DL_TTI request with multiple PDSCH PDUs
std::vector<std::uint8_t>
create_dl_tti_request_with_multiple_pdsch(const std::vector<PdschPduParams> &pdsch_pdus);

/// Get total size of PDCCH PDU including optional DCI+BF+power trail
constexpr std::size_t get_pdcch_pdu_total_size(const std::uint8_t num_dl_dci) {
    std::size_t size = sizeof(scf_fapi_pdcch_pdu_t);
    if (num_dl_dci > 0) {
        size += sizeof(scf_fapi_dl_dci_t) + sizeof(scf_fapi_tx_precoding_beamforming_t) +
                sizeof(scf_fapi_pdcch_tx_power_info_t);
    }
    return size;
}

/// Create OranCPlaneConfig with modulation compression enabled
aerial::oran::OranCPlaneConfig make_dl_modcomp_config(std::uint16_t num_ap);

/// Helper struct providing empty UL_DCI request for tests not focused on UL_DCI
struct EmptyUlDci {
    std::vector<std::uint8_t> buffer;          //!< Serialized request buffer
    const scf_fapi_ul_dci_t *request{nullptr}; //!< Pointer to request view
    std::size_t body_len{};                    //!< Body length in bytes

    EmptyUlDci();
};

/// Minimal DBT PDU builder for static BFW tests.
/// Builds a scf_fapi_dbt_pdu_t with `num_beams` beams starting at `beam_id_start`,
/// each with `num_ports` TXRUs of deterministic IQ data.
class DbtPduBuilder {
public:
    /// Construct a DBT PDU with deterministic IQ data.
    /// @param[in] num_beams Number of digital beams
    /// @param[in] num_ports Number of TXRUs per beam
    /// @param[in] beam_id_start First beam ID
    // NOLINTBEGIN(bugprone-easily-swappable-parameters)
    DbtPduBuilder(std::uint16_t num_beams, std::uint16_t num_ports, std::uint16_t beam_id_start);
    // NOLINTEND(bugprone-easily-swappable-parameters)

    /// @return Reference to the constructed DBT PDU
    [[nodiscard]] const scf_fapi_dbt_pdu_t &pdu() const;

private:
    std::vector<std::byte> buffer_;
};

/// Build an owned BfwDbtConfig wrapping a single DBT PDU with deterministic
/// IQ data. Convenient for tests that load DBT data through
/// `BfwStore::store_dbt_config` or `CPlaneGeneratorCellConfig::bfw_dbt_config`
/// without having to manually serialize PDU bytes.
/// @param[in] num_beams     Number of digital beams in the PDU.
/// @param[in] num_ports     Number of TXRUs per beam.
/// @param[in] beam_id_start First beam ID.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
[[nodiscard]] aerial::oran::BfwDbtConfig
make_test_dbt_config(std::uint16_t num_beams, std::uint16_t num_ports, std::uint16_t beam_id_start);

/// Per-cell defaults shared by all `CPlaneGeneratorConfig` test builders.
/// Each cell gets a unique synthetic MAC/VLAN and a contiguous block of
/// `num_antenna_ports` eAxC IDs spaced by `eaxc_base_stride`. The stride
/// must be >= num_antenna_ports to avoid collisions across cells.
struct GeneratorTestConfigParams final {
    std::uint16_t num_antenna_ports{4};                                      //!< eAxC IDs per cell
    std::uint16_t eaxc_base_stride{10};                                      //!< eAxC base spacing
    std::uint16_t mtu{aerial::oran::CPlaneGeneratorCellConfig::DEFAULT_MTU}; //!< Per-cell MTU
    aerial::oran::SsbCase ssb_case{aerial::oran::SsbCase::CaseC};            //!< SSB pattern case
    aerial::oran::SubcarrierSpacing ssb_subcarrier_spacing{
            aerial::oran::SubcarrierSpacing::Scs30Khz}; //!< SSB/common SCS
    std::uint8_t ssb_l_max{aerial::oran::CPlaneGeneratorCellConfig::DEFAULT_SSB_L_MAX}; //!< L_max
    std::uint16_t bandwidth_prbs{aerial::oran::MAX_PRBS_FR1_100MHZ}; //!< Cell bandwidth (PRBs)
};

/// Build a `CPlaneGeneratorConfig` populated with per-cell test defaults
/// (synthetic MAC/VLAN/eAxC, 30 kHz numerology, uniform port mask).
/// PRACH/PMI/PortMask/DBT remain at their default-constructed values; callers
/// (e.g. replay-driven tests) overlay them after this call.
[[nodiscard]] aerial::oran::CPlaneGeneratorConfig
make_test_generator_config(std::size_t num_cells, const GeneratorTestConfigParams &params = {});

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

} // namespace aerial::oran::test

#endif // AERIAL_ORAN_TESTS_FAPI_TEST_HELPERS_HPP
