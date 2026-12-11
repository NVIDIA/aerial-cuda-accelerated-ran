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

#ifndef SLS_CHAN_WRAPAROUND_CUH_INCLUDED_
#define SLS_CHAN_WRAPAROUND_CUH_INCLUDED_

// This internal header is included by sls_chan.cuh after Coordinate,
// CellParam, and UtParam have been defined.

// The seven images are the central site and the +/-A, +/-B and +/- (A+B)
// lattice translations. Their offsets match the 3GPP-oriented 19-site
// equations in the MathWorks example, adapted from ITU-R M.2101 Attachment 2.
// These helpers are shared between host and device large-scale paths so they
// select exactly the same virtual site for every link.
inline constexpr uint8_t SLS_WRAP_AROUND_IMAGE_COUNT{7};

/**
 * @brief Return one candidate virtual-site translation.
 *
 * Image zero is the physical site; images 1..6 are +/-A, +/-B and +/- (A+B),
 * respectively. The caller must supply a supported tier count (0, 1, or 2)
 * and a finite positive ISD.
 *
 * @param[in] num_tiers Number of hexagonal tiers: 0, 1, or 2.
 * @param[in] isd Inter-site distance in meters.
 * @param[in] image_index Image index in [0, SLS_WRAP_AROUND_IMAGE_COUNT).
 * @param[out] offset_x Selected image x translation in meters.
 * @param[out] offset_y Selected image y translation in meters.
 */
__host__ __device__ inline void getWrapAroundImageOffset(const uint32_t num_tiers,
                                                          const float isd,
                                                          const uint8_t image_index,
                                                          float& offset_x,
                                                          float& offset_y) {
    constexpr float half_sqrt3 = 0.86602540378443864676f;
    const float delta_x = isd * half_sqrt3;
    const float delta_y = isd * 0.5f;
    const float n = static_cast<float>(num_tiers);

    offset_x = 0.0f;
    offset_y = 0.0f;
    switch (image_index) {
        case 1:
            offset_x = n * delta_x;
            offset_y = (3.0f * n + 2.0f) * delta_y;
            break;
        case 2:
            offset_x = -n * delta_x;
            offset_y = -(3.0f * n + 2.0f) * delta_y;
            break;
        case 3:
            offset_x = (n + 1.0f) * delta_x;
            offset_y = -(3.0f * n + 1.0f) * delta_y;
            break;
        case 4:
            offset_x = -(n + 1.0f) * delta_x;
            offset_y = (3.0f * n + 1.0f) * delta_y;
            break;
        case 5:
            offset_x = (2.0f * n + 1.0f) * delta_x;
            offset_y = delta_y;
            break;
        case 6:
            offset_x = -(2.0f * n + 1.0f) * delta_x;
            offset_y = -delta_y;
            break;
        default:
            break;
    }
}

/**
 * @brief Choose the closest virtual image of a physical site for one UE-site link.
 *
 * The returned coordinate must be used consistently for distance, LOS angles,
 * antenna direction and path loss; reducing the result to only a distance is
 * not a valid wrap-around channel model. With @p enable false, returns
 * @p site_loc unchanged and writes zero to @p selected_image when provided.
 *
 * @param[in] site_loc Physical site location.
 * @param[in] ut_loc UE location to which the image is nearest.
 * @param[in] num_tiers Number of hexagonal tiers: 0, 1, or 2.
 * @param[in] isd Inter-site distance in meters.
 * @param[in] enable Whether virtual-site selection is enabled.
 * @param[out] selected_image Optional selected image index.
 * @return Location of the closest physical or virtual image of the site.
 */
__host__ __device__ inline Coordinate getWrapAroundVirtualSiteLocation(
    const Coordinate& site_loc,
    const Coordinate& ut_loc,
    const uint32_t num_tiers,
    const float isd,
    const bool enable,
    uint8_t* selected_image = nullptr) {
    Coordinate best_location = site_loc;
    uint8_t best_image = 0;
    float best_dx = site_loc.x - ut_loc.x;
    float best_dy = site_loc.y - ut_loc.y;
    float best_distance_squared = best_dx * best_dx + best_dy * best_dy;

    if (enable) {
        for (uint8_t image_index = 1; image_index < SLS_WRAP_AROUND_IMAGE_COUNT;
             ++image_index) {
            float offset_x{};
            float offset_y{};
            getWrapAroundImageOffset(num_tiers, isd, image_index, offset_x, offset_y);
            const float candidate_x = site_loc.x + offset_x;
            const float candidate_y = site_loc.y + offset_y;
            const float dx = candidate_x - ut_loc.x;
            const float dy = candidate_y - ut_loc.y;
            const float distance_squared = dx * dx + dy * dy;
            // Keep the central image on exact ties for deterministic CPU/GPU
            // image selection at a Voronoi boundary.
            if (distance_squared < best_distance_squared) {
                best_location.x = candidate_x;
                best_location.y = candidate_y;
                best_image = image_index;
                best_distance_squared = distance_squared;
            }
        }
    }

    if (selected_image != nullptr) {
        *selected_image = best_image;
    }
    return best_location;
}

/**
 * @brief Return a cell copy located at its closest virtual-site image.
 *
 * @param[in] cell Physical cell whose location may be translated.
 * @param[in] ut UE that selects the closest image.
 * @param[in] num_tiers Number of hexagonal tiers: 0, 1, or 2.
 * @param[in] isd Inter-site distance in meters.
 * @param[in] enable Whether virtual-site selection is enabled.
 * @param[out] selected_image Optional selected image index.
 * @return A cell copy whose location is the selected image.
 */
__host__ __device__ inline CellParam getWrapAroundVirtualCell(
    const CellParam& cell,
    const UtParam& ut,
    const uint32_t num_tiers,
    const float isd,
    const bool enable,
    uint8_t* selected_image = nullptr) {
    CellParam virtual_cell = cell;
    virtual_cell.loc = getWrapAroundVirtualSiteLocation(
        cell.loc, ut.loc, num_tiers, isd, enable, selected_image);
    return virtual_cell;
}

#endif  // SLS_CHAN_WRAPAROUND_CUH_INCLUDED_
