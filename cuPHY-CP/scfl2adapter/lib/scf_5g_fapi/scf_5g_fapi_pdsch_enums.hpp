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

#if !defined(SCF_5G_FAPI_PDSCH_ENUMS_HPP_INCLUDED_)
#define SCF_5G_FAPI_PDSCH_ENUMS_HPP_INCLUDED_

#include <cstdint>

#include <wise_enum/wise_enum.h>

namespace scf_5g_fapi
{

// ---------------------------------------------------------------------------
// PDSCH PDU domain enums
//
// The SCF FAPI wire struct scf_fapi_pdsch_pdu_end_t::resource_alloc carries
// this as a raw uint8_t. The enum class below gives the parser named
// enumerators; the WISE_ENUM_ADAPT declaration (at global scope, below) adds
// wise_enum::to_string / enumerators() for diagnostics and iteration.
// Enumerator values match the wire encoding, so a raw field can be cast
// directly to the enum; unknown wire values map to no enumerator and take the
// silent RA-Type 1 default at the use site (matches + init_new_group).
//
// The channel-neutral McsTable lives in scf_5g_fapi_mcs_enums.hpp because both
// the PDSCH and PUSCH parsers consume it through the shared LBRM helpers.
// ---------------------------------------------------------------------------

/**
 * Resource-allocation type (SCF FAPI resource_alloc; TS 38.214 §5.1.2.2).
 *
 * Discriminates how the PRB allocation is described in the PDU tail and drives
 * UE-group matching / new-group initialisation.
 */
enum class ResourceAllocType : std::uint8_t
{
    Type0 = 0,  //!< RA-Type 0: bitmap-described allocation (rb_bitmap).
    Type1 = 1,  //!< RA-Type 1: contiguous allocation (rb_start + rb_size).
};

} // namespace scf_5g_fapi

// WISE_ENUM_ADAPT must be called at global namespace scope for ADL to work.
WISE_ENUM_ADAPT(
        scf_5g_fapi::ResourceAllocType,
        Type0,
        Type1)

#endif // SCF_5G_FAPI_PDSCH_ENUMS_HPP_INCLUDED_
