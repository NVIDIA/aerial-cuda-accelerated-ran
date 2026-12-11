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

#if !defined(SCF_5G_FAPI_MCS_ENUMS_HPP_INCLUDED_)
#define SCF_5G_FAPI_MCS_ENUMS_HPP_INCLUDED_

#include <cstdint>

#include <wise_enum/wise_enum.h>

namespace scf_5g_fapi
{

// ---------------------------------------------------------------------------
// Shared MCS-table enum
//
// The SCF FAPI wire structs carry mcs_table as a raw uint8_t on both the DL
// (scf_fapi_pdsch_codeword_t) and the UL (scf_fapi_pusch_pdu_t), and both
// parsers derive maxQm from it via the shared LBRM helpers — hence this enum
// lives in a channel-neutral header rather than a PDSCH-specific one.
// Enumerator values match the wire encoding, so a raw field can be cast
// directly to the enum; the WISE_ENUM_ADAPT declaration (at global scope,
// below) adds wise_enum::to_string / enumerators() for diagnostics.
// ---------------------------------------------------------------------------

/**
 * MCS table index (SCF FAPI mcs_table; TS 38.214 §5.1.3.1 for PDSCH and the
 * corresponding §6.1.4.1 tables for PUSCH).
 *
 * Selects the modulation-and-coding-scheme table, which in turn fixes the
 * maximum modulation order (maxQm). Indices 0–2 are the tables shared by both
 * channels; index 3 is PDSCH Table 5.1.3.1-4 (1024-QAM). Any other wire value
 * (e.g. the UL transform-precoding table indices 4 and 5) maps to no
 * enumerator and takes the conservative 64-QAM fallback in
 * lbrm::compute_max_qm(). On the DL, values > 3 are also rejected upstream by
 * dl_validate.
 */
enum class McsTable : std::uint8_t
{
    Qam64      = 0,  //!< Table 5.1.3.1-1: up to 64-QAM (maxQm 6).
    Qam256     = 1,  //!< Table 5.1.3.1-2: up to 256-QAM (maxQm 8).
    Qam64LowSe = 2,  //!< Table 5.1.3.1-3: low spectral efficiency, up to 64-QAM (maxQm 6).
    Qam1024    = 3,  //!< Table 5.1.3.1-4: up to 1024-QAM (maxQm 10).
};

} // namespace scf_5g_fapi

// WISE_ENUM_ADAPT must be called at global namespace scope for ADL to work.
WISE_ENUM_ADAPT(
        scf_5g_fapi::McsTable,
        Qam64,
        Qam256,
        Qam64LowSe,
        Qam1024)

#endif // SCF_5G_FAPI_MCS_ENUMS_HPP_INCLUDED_
