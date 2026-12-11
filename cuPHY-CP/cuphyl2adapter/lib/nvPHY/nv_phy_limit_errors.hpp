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
#include <cstddef>
#include <cstdint>
#include <limits>
#include <array>
#include <gsl-lite/gsl-lite.hpp>
namespace nv {

#ifdef ENABLE_L2_SLT_RSP

/**
 * @brief Structure to manage TX notification settings
 */
struct TxNotificationHelper {
    static bool enable_tx_notification;

    /**
     * @brief Get the current state of TX notification
     * @return Current state of TX notification (true if enabled, false if disabled)
     */
    [[nodiscard]] static bool getEnableTxNotification() noexcept {
        return enable_tx_notification;
    }

    /**
     * @brief Set the state of TX notification
     * @param[in] enabled New state for TX notification (true to enable, false to disable)
     */
    static void setEnableTxNotification(const bool enabled) noexcept {
        enable_tx_notification = enabled;
    }
};

static constexpr uint16_t MAX_PDSCH_GROUP_ERRORS = std::numeric_limits<uint8_t>::max() + 1;
static constexpr uint16_t MAX_PDCCH_GROUP_ERRORS = std::numeric_limits<uint8_t>::max() + 1;

/**
 * @brief Structure to hold SSB/PBCH related limit errors
 */
struct ssb_pbch_limit_error_t {
    uint8_t errors;  ///< Error code for SSB/PBCH limit violations
    uint8_t parsed;  ///< Parsed status for SSB/PBCH
};

/**
 * @brief Structure to hold PDCCH PDU error context information
 *
 * This structure contains context information for a PDCCH PDU error,
 * including the associated Radio Network Temporary Identifier (RNTI).
 */
struct pdcch_pdu_error_ctxt_t {
    uint16_t rnti;      ///< Radio Network Temporary Identifier
};

/**
 * @brief Structure to hold PDCCH related limit errors
 */
struct pdcch_limit_error_t {
    uint8_t coreset_errors;    ///< Error code for CORESET limit violations
    uint8_t dci_errors;        ///< Error code for DCI limit violations
    uint8_t coreset_parsed;    ///< Parsed status for CORESET
    uint8_t dci_parsed;        ///< Parsed status for DCI
    pdcch_pdu_error_ctxt_t pdu_error_contexts[MAX_PDCCH_GROUP_ERRORS];  ///< Array of PDCCH PDU error contexts
};

/**
 * @brief Structure to hold CSI-RS related limit errors
 */
struct csirs_limit_error_t {
    uint8_t errors;  ///< Error code for CSI-RS limit violations
    uint8_t parsed;  ///< Parsed status for CSI-RS
};

/**
 * @brief Structure to hold PDSCH PDU error context information
 * 
 */
struct pdsch_pdu_error_ctxt_t {
    uint16_t rnti;      ///< Radio Network Temporary Identifier
    uint16_t pduIndex;  ///< PDU index for error tracking
};

using pdsch_pdu_error_ctxts_t = std::array<pdsch_pdu_error_ctxt_t, MAX_PDSCH_GROUP_ERRORS>;

/**
 * @brief Structure to hold PDSCH PDU error contexts info per cell
 */
struct pdsch_pdu_error_ctxts_info_t {
    uint16_t pdsch_pdu_error_ctxt_num;          ///< Number of PDSCH PDU error contexts
    pdsch_pdu_error_ctxts_t pdsch_pdu_error_contexts;  ///< Array of PDSCH PDU error contexts
};

/**
 * @brief Counts of PDUs accepted or rejected by an L1 limit check
 */
struct pdu_limit_counts_t {
    uint16_t rejected_count;  ///< Count of rejected PDUs
    uint16_t accepted_count;  ///< Count of accepted PDUs
};

using pdsch_limit_error_t = pdu_limit_counts_t;
using pusch_limit_error_t = pdu_limit_counts_t;

/**
 * @brief Structure to hold PUCCH related limit errors
 */
struct pucch_limit_error_t {
    uint8_t pf0_errors{};  ///< Error code for PUCCH format 0 limit violations
    uint8_t pf1_errors{};  ///< Error code for PUCCH format 1 limit violations
    uint8_t pf2_errors{};  ///< Error code for PUCCH format 2 limit violations
    uint8_t pf3_errors{};  ///< Error code for PUCCH format 3 limit violations
    uint8_t pf4_errors{};  ///< Error code for PUCCH format 4 limit violations
    // Parsed counters must not wrap below the configured aggregate capacity
    // (F0 default 32 groups * 12 = 384 UCIs; F1 default 16 * 45 = 720). Use a wide
    // type shared with the bounded append logic and the size_t capacity
    // comparison in the validator.
    uint32_t pf0_parsed{}; ///< Parsed status for PUCCH format 0
    uint32_t pf1_parsed{}; ///< Parsed status for PUCCH format 1
    uint32_t pf2_parsed{}; ///< Parsed status for PUCCH format 2
    uint32_t pf3_parsed{}; ///< Parsed status for PUCCH format 3
    uint32_t pf4_parsed{}; ///< Parsed status for PUCCH format 4
};

/**
 * @brief Structure to hold SRS related limit errors
 */
struct srs_limit_error_t {
    uint8_t errors;  ///< Error code for SRS limit violations
    uint8_t parsed;  ///< Parsed status for SRS
};

/**
 * @brief Structure to hold PRACH related limit errors
 */
struct prach_limit_error_t {
    uint8_t errors;  ///< Error code for PRACH limit violations
    uint8_t parsed;  ///< Parsed status for PRACH
};

/**
 * @brief Structure to hold all cell-related limit errors
 */
struct slot_limit_cell_error_t {
    ssb_pbch_limit_error_t ssb_pbch_errors;  ///< SSB/PBCH related errors
    pdcch_limit_error_t pdcch_errors;        ///< PDCCH related errors
    csirs_limit_error_t csirs_errors;        ///< CSI-RS related errors
    srs_limit_error_t srs_errors;            ///< SRS related errors
    prach_limit_error_t prach_errors;        ///< PRACH related errors
    pdsch_pdu_error_ctxts_info_t pdsch_pdu_error_contexts_info;  ///< PDSCH PDU error contexts info
};

/**
 * @brief Structure to hold all cell group-related limit errors
 */
struct slot_limit_group_error_t {
    pdsch_limit_error_t pdsch_errors;  ///< PDSCH related errors
    pusch_limit_error_t pusch_errors;  ///< PUSCH related errors
    pucch_limit_error_t pucch_errors;  ///< PUCCH related errors
};

/**
 * @brief Per-cell L1 limit counters that store-replay channel parsers update.
 *
 * Only SSB/PBCH (SSB task) and SRS (SRS task) count per cell on that path; the
 * PDSCH/PDCCH error contexts in slot_limit_cell_error_t serve only phy::on_msg().
 */
struct task_cell_limit_error_t final {
    ssb_pbch_limit_error_t ssb_pbch_errors{};  ///< SSB/PBCH related errors
    srs_limit_error_t      srs_errors{};       ///< SRS related errors
};

/**
 * @brief L1 limit counters owned by one channel task for one slot.
 *
 * Each counter is written by exactly one channel task (SSB, SRS or PUCCH), which
 * runs once per slot and parses every cell. Create one zeroed instance per task
 * invocation: the counters start at zero for the slot, no other thread can reach
 * them, and nothing needs resetting.
 *
 * @tparam NumCells  Number of per-cell entries (MAX_CELLS_PER_SLOT in production).
 *
 * @thread_safety Not shared; owned by the task that created it.
 */
template<std::size_t NumCells>
class TaskLimitErrors final {
public:
    /**
     * @brief Return the mutable counters of one cell for this task's slot.
     *
     * @param[in] cell_id  Logical cell index in [0, NumCells); a violation terminates.
     * @return Counters of @p cell_id, valid while this object lives; return value must be checked.
     */
    [[nodiscard]] task_cell_limit_error_t& cell(const std::size_t cell_id) noexcept
    {
        gsl_Expects(cell_id < NumCells);
        return cells_[cell_id];
    }

    /**
     * @brief Return the mutable cell-group counters for this task's slot.
     *
     * @return Cell-group counters, valid while this object lives; return value must be checked.
     */
    [[nodiscard]] slot_limit_group_error_t& group() noexcept { return group_; }

private:
    std::array<task_cell_limit_error_t, NumCells> cells_{};
    slot_limit_group_error_t                      group_{};
};

#endif
} // namespace nvphy
