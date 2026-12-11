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

#ifndef __SCF_5G_FAPI_DL_VALIDATE__
#define __SCF_5G_FAPI_DL_VALIDATE__

#include "nvlog.hpp"
#include "scf_5g_fapi.h"
#include "cuphy.h"
#include "slot_command/slot_command.hpp"
#include "nv_phy_limit_errors.hpp"
using namespace slot_command_api;

int validate_dl_tti_req(scf_fapi_dl_tti_req_t& msg, uint64_t validate_mask, bool& pdsch_pdu_check);
int validate_pdcch_pdu(scf_fapi_pdcch_pdu_t& pdcch_pdu);
/**
 * Check that a DL_TTI PDU's pdu_size covers the fixed fields of its PDU type.
 *
 * Runs regardless of fapi_config_check_mask, before any PDU body is read. For PDSCH this
 * includes num_codewords codewords and the PDU tail. Unknown PDU types only need the
 * generic PDU header.
 *
 * @param[in] pdu DL_TTI PDU, already bounded to the received message
 * @return VALID_FAPI_PDU when pdu_size covers the fixed fields, INVALID_FAPI_PDU otherwise
 */
int validate_dl_tti_pdu_size(const scf_fapi_generic_pdu_info_t& pdu);

/**
 * Check a PDSCH PDU's codeword count and PRB allocation against the DL grid.
 *
 * Runs regardless of fapi_config_check_mask. RA type 0 spans from bwp_start to the highest
 * set rbBitmap bit; any other resource_alloc is RA type 1 (bwp_start + rb_start, rb_size).
 *
 * @param[in] pdu_info   PDSCH PDU
 * @param[in] pdu_size   PDU size from the generic PDU header, including that header
 * @param[in] num_dl_prb DL carrier width in PRBs, capped at MAX_N_PRBS_SUPPORTED
 * @return VALID_FAPI_PDU when num_codewords is 1 or 2, pdu_size covers the codewords and the
 *         PDU tail, and the allocation fits the grid; INVALID_FAPI_PDU otherwise
 */
int validate_pdsch_pdu_prb_range(const scf_fapi_pdsch_pdu_t& pdu_info, std::uint16_t pdu_size, std::uint16_t num_dl_prb);

/**
 * Check a CSI-RS PDU's PRB range against the DL grid.
 *
 * Runs regardless of fapi_config_check_mask.
 *
 * @param[in] csi_rs_pdu CSI-RS PDU
 * @param[in] num_dl_prb DL carrier width in PRBs, capped at MAX_N_PRBS_SUPPORTED
 * @return VALID_FAPI_PDU when start_rb + num_of_rbs fits the grid and at least one RB remains
 *         after the density 0.5 start-RB adjustment, INVALID_FAPI_PDU otherwise
 */
int validate_csirs_pdu_prb_range(const scf_fapi_csi_rsi_pdu_t& csi_rs_pdu, std::uint16_t num_dl_prb);
#ifdef ENABLE_L2_SLT_RSP
int validate_pdcch_pdu_l1_limits(const scf_fapi_pdcch_pdu_t& pdu, nv::pdcch_limit_error_t& error);
void update_pdcch_error_contexts(const scf_fapi_dl_dci_t& dci, nv::pdcch_limit_error_t& pdcch_error, const uint8_t& index);
int validate_ssb_pdu_l1_limits(const scf_fapi_ssb_pdu_t& pdu, nv::ssb_pbch_limit_error_t& error);
int validate_csirs_pdu_l1_limits(const scf_fapi_csi_rsi_pdu_t& pdu, nv::csirs_limit_error_t& error);
int validate_pdsch_pdu_l1_limits(const scf_fapi_pdsch_pdu_t& pdu, nv::pdsch_limit_error_t& error, nv::pdsch_pdu_error_ctxts_info_t& pdsch_pdu_error_contexts_info);
using error_pair = std::pair<uint16_t, uint8_t>;
error_pair check_dl_tti_l1_limit_errors(const nv::slot_limit_cell_error_t& cell_error, const nv::slot_limit_group_error_t& group_error);
error_pair check_ul_dci_l1_limit(const nv::slot_limit_cell_error_t& error); 
#endif //  End ENABLE_L2_SLT_RSP

#endif //  End _SCF_5G_FAPI_DL_VALIDATE__
