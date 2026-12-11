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

#ifndef SCF_5G_FAPI_BFW_SNR_MAPPING_HPP_INCLUDED_
#define SCF_5G_FAPI_BFW_SNR_MAPPING_HPP_INCLUDED_

#include "scf_5g_fapi_bfw_target_snr.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>

namespace scf_5g_fapi {

enum class BfwSnrDirection : uint8_t
{
    downlink,
    uplink
};

struct MappedBfwSnr final
{
    uint16_t index{};
    float    value{};
};

/**
 * Append target SNR values densely for successfully accepted UEs in one BFW group.
 *
 * The caller invokes append only after deciding that a UE is not dropped. The
 * returned index is therefore shared by chEstInfo and the SNR array, while data()
 * remains backed by the slot-owned storage passed to the constructor.
 * commitGroup() publishes the accepted-UE count and SNR view together and
 * advances the shared ChEst/SNR base only after a group has been accepted.
 *
 * @thread_safety Confined to the slot-command producer; not safe for concurrent use.
 */
class DenseBfwSnrWriter final
{
public:
    /**
     * Borrow the slot's fixed SNR storage for one group.
     *
     * @param[in,out] storage Slot-owned storage; append() writes accepted-UE targets.
     * @param[in] baseIndex First available ChEst/SNR index for this group.
     * @pre Storage must remain stable and outlive this writer and every published
     * group view, including asynchronous BFW work using that view.
     */
    DenseBfwSnrWriter(const std::span<float> storage, const uint16_t baseIndex) noexcept :
        storage_(storage), baseIndex_(baseIndex)
    {
    }

    /**
     * Stage the target for an accepted UE at its shared ChEst/SNR index.
     *
     * @param[in] handle FAPI BFW handle containing optional target SNR.
     * @param[in] direction DL decodes the target; UL always stores NaN.
     * @return Accepted index and target (NaN when absent/UL), or std::nullopt if
     * backing/index/count capacity is exhausted or the group is already committed.
     * Failure leaves storage and the accepted count unchanged.
     */
    [[nodiscard]] std::optional<MappedBfwSnr> append(
        const uint32_t handle, const BfwSnrDirection direction) noexcept
    {
        const std::size_t index = static_cast<std::size_t>(baseIndex_) + count_;
        if(committed_ || index >= storage_.size()
           || index >= std::numeric_limits<uint16_t>::max()
           || count_ >= std::numeric_limits<uint8_t>::max())
        {
            return std::nullopt;
        }

        const float value = direction == BfwSnrDirection::downlink
            ? bfw_target_snr::decodeFromHandle(handle).value_or(
                  std::numeric_limits<float>::quiet_NaN())
            : std::numeric_limits<float>::quiet_NaN();
        storage_[index] = value;
        ++count_;
        return MappedBfwSnr{.index = static_cast<uint16_t>(index), .value = value};
    }

    /**
     * Publish the accepted group's UE/SNR binding and advance its shared base.
     *
     * @param[out] ueCount Destination group's nBfUes field.
     * @param[out] ueSnrDb Destination group's pUeSnrDb field, borrowing slot storage.
     * @param[in,out] nextBase Shared next ChEst/SNR index, initially baseIndex.
     * @return true on a single successful commit; false for an empty/already
     * committed group or a mismatched base. Failure changes none of the outputs.
     */
    [[nodiscard]] bool commitGroup(uint8_t& ueCount, const float*& ueSnrDb,
                                    uint16_t& nextBase) noexcept
    {
        if(committed_ || count_ == 0 || nextBase != baseIndex_)
        {
            return false;
        }
        ueCount = static_cast<uint8_t>(count_);
        ueSnrDb = data();
        nextBase = static_cast<uint16_t>(static_cast<std::size_t>(baseIndex_) + count_);
        committed_ = true;
        return true;
    }

    /** @return Number of accepted UEs staged for this group. */
    [[nodiscard]] uint16_t size() const noexcept
    {
        return count_;
    }

    /**
     * Return the borrowed SNR view for this group.
     *
     * @return Pointer into slot storage, valid for size() entries; nullptr if the
     * supplied base is at or beyond storage's end. The view has the constructor's
     * lifetime contract.
     */
    [[nodiscard]] float* data() const noexcept
    {
        return baseIndex_ < storage_.size() ? storage_.data() + baseIndex_ : nullptr;
    }

private:
    std::span<float> storage_{};
    uint16_t         baseIndex_{};
    uint16_t         count_{0};
    bool             committed_{};
};

} // namespace scf_5g_fapi

#endif // SCF_5G_FAPI_BFW_SNR_MAPPING_HPP_INCLUDED_
