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

#ifndef TESTMAC_BFW_TV_METADATA_HPP_INCLUDED_
#define TESTMAC_BFW_TV_METADATA_HPP_INCLUDED_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "hdf5hpp.hpp"

namespace testmac::bfw_tv {

/// Select the direction-specific BFW test-vector metadata contract.
enum class Direction { downlink, uplink };

/// Check whether an SRS buffer index fits the DL handle's 16-bit field.
/// @param[in] index Buffer index before shifting into bits 8 through 23.
/// @return True if the index cannot overwrite the target-SNR byte.
[[nodiscard]] inline bool is_valid_dl_buffer_index(const std::uint32_t index) noexcept
{
    return index <= std::numeric_limits<std::uint16_t>::max();
}

/// Check an SRS buffer index fits the DL handle's 16-bit field.
/// @param[in] index Buffer index before shifting into bits 8 through 23.
/// @return The validated index, without truncation.
/// @throws std::runtime_error If the index would overwrite target-SNR bits.
[[nodiscard]] inline std::uint32_t checked_dl_buffer_index(const std::uint32_t index)
{
    if (!is_valid_dl_buffer_index(index))
    {
        throw std::runtime_error("DL BFW srsChestBufferIndex must fit in 16 bits");
    }
    return index;
}

/// Validate the DL TV's per-UE SRS indexes before storing or encoding them.
/// @param[in] indexes TV indexes in RNTI order.
/// @param[in] ue_count Number of UEs declared by the TV PDU.
/// @throws std::runtime_error If the count or any index is invalid.
inline void validate_dl_buffer_indexes(const std::span<const std::uint32_t> indexes,
                                       const std::uint8_t ue_count)
{
    if (indexes.size() != ue_count)
    {
        throw std::runtime_error("DL BFW srsChestBufferIndex must contain one index per UE");
    }
    std::ranges::for_each(indexes, [](const std::uint32_t index) {
        [[maybe_unused]] const auto checked{checked_dl_buffer_index(index)};
    });
}

/// Load optional per-UE target SNR from compound HDF5 TV metadata.
/// @param[in] dataset BFW PDU metadata; element zero supplies the UE fields.
/// @param[in] name Dataset name used in validation diagnostics.
/// @param[in] ue_count Number of UEs declared by the TV PDU.
/// @param[in] direction Uplink ignores this downlink-only member completely.
/// @return SNR values in RNTI order, or an empty vector for legacy/UL TVs.
/// @throws std::runtime_error If DL metadata is unreadable or contains an invalid SNR.
[[nodiscard]] inline std::vector<float> load_target_snr(
    hdf5hpp::hdf5_dataset& dataset, const std::string_view name,
    const std::uint8_t ue_count, const Direction direction)
{
    if (direction == Direction::uplink)
    {
        return {};
    }
    const auto datatype{dataset.get_datatype()};
    const int member_count{H5Tget_nmembers(datatype.id())};
    if (member_count < 0)
    {
        throw std::runtime_error("Failed to inspect DL BFW FAPI TV parameters");
    }
    for (int member_index{}; member_index < member_count; ++member_index)
    {
        if (datatype.get_member_name(member_index) == "snrDb")
        {
            auto snr_db{dataset[0]["snrDb"].as<std::vector<float>>()};
            if (snr_db.size() != ue_count ||
                !std::ranges::all_of(snr_db, [](const float value) { return std::isfinite(value); }))
            {
                throw std::runtime_error("DL BFW FAPI TV '" + std::string{name} +
                                         "' snrDb must contain one finite value per UE");
            }
            return snr_db;
        }
    }
    return {};
}

} // namespace testmac::bfw_tv

#endif // TESTMAC_BFW_TV_METADATA_HPP_INCLUDED_
