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

#ifndef SCF_5G_FAPI_PDU_VALIDATE_STATE_HPP_INCLUDED_
#define SCF_5G_FAPI_PDU_VALIDATE_STATE_HPP_INCLUDED_

#include <cstdint>

namespace scf_5g_fapi
{

/** Whether the optional FAPI PDU field check runs for a message. */
enum class FapiFieldCheck : uint8_t
{
    Off,
    On,
};

/**
 * Per-UL_TTI gate for an optional FAPI PDU field check.
 *
 * Armed once per message. enabled() is the hot-path test. note_rejection_seen()
 * returns true only the first time a PDU in this message fails, so the caller sends
 * one ERROR.ind per cell per UL_TTI.
 *
 * The latch commits a prefix: PDUs accepted before the first rejection stay
 * committed, and every later PDU in the same message is dropped. The ERROR.ind
 * still reports the whole message.
 */
class FapiPduValidateState final
{
public:
    void reset(const FapiFieldCheck check, const uint32_t cell_id) noexcept
    {
        check_ = check;
        rejection_seen_ = false;
        cell_id_ = cell_id;
    }

    [[nodiscard]] bool enabled() const noexcept { return check_ == FapiFieldCheck::On; }

    [[nodiscard]] uint32_t cell_id() const noexcept { return cell_id_; }

    /// @return true after this message has rejected at least one PDU.
    [[nodiscard]] bool rejection_seen() const noexcept { return rejection_seen_; }

    /// Records a rejected PDU.
    /// @return true only for the first rejection in this message.
    [[nodiscard]] bool note_rejection_seen() noexcept
    {
        if (rejection_seen_)
        {
            return false;
        }
        rejection_seen_ = true;
        return true;
    }

private:
    FapiFieldCheck check_{FapiFieldCheck::Off}; //!< Validation gate for this UL_TTI.
    bool rejection_seen_{false};                //!< Set by the first rejected PDU.
    uint32_t cell_id_{};                        //!< Cell id carried on the ERROR.ind.
};

} // namespace scf_5g_fapi

#endif // SCF_5G_FAPI_PDU_VALIDATE_STATE_HPP_INCLUDED_
