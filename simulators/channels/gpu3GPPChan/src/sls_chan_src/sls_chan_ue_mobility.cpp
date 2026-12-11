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

#include <cmath>
#include <ctime>
#include <limits>

#include "sls_chan.cuh"

namespace {

void move_stationary_ut(Coordinate& location, const float min_distance, std::mt19937& rng) {
    std::uniform_real_distribution<float> angle_dist(0.0F, 2.0F * static_cast<float>(M_PI));
    const float angle = angle_dist(rng);
    const float escape_distance = min_distance * 1.01F;
    location.x += std::cos(angle) * escape_distance;
    location.y += std::sin(angle) * escape_distance;
}

}  // namespace

// UE Mobility Helper Functions Implementation
// Note: calculateDistance3D and calculateDistance2D are now inline in sls_chan.cuh

/**
 * @brief Extract unique site locations from cell configuration.
 * @param[in] cells Cell list; uniqueness is determined by `CellParam::siteId`.
 * @return Unique site coordinates preserving first-seen order.
 */
std::vector<Coordinate> getUniqueSiteLocations(const std::vector<CellParam>& cells) {
    std::vector<Coordinate> site_locations{};
    std::vector<uint32_t> processed_sites{};
    
    for (const auto& cell : cells) {
        // Check if this site has already been processed
        if (std::find(processed_sites.begin(), processed_sites.end(), cell.siteId) == processed_sites.end()) {
            site_locations.push_back(cell.loc);
            processed_sites.push_back(cell.siteId);
        }
    }
    
    return site_locations;
}

/**
 * @brief Compute the scalar speed from a 3D velocity vector.
 * @param[in] velocity Velocity vector [vx, vy, vz].
 * @return Magnitude of the velocity vector.
 */
float calculateSpeed(const float velocity[3]) {
    return std::sqrt(velocity[0] * velocity[0] + velocity[1] * velocity[1] + velocity[2] * velocity[2]);
}

/**
 * @brief Randomize velocity direction while preserving speed magnitude.
 *
 * For near-2D motion (|vz| < 1e-6), samples angle uniformly in [0, 2pi).
 * For 3D motion, samples a uniform direction on the unit sphere.
 *
 * @param[in,out] velocity Velocity vector updated in-place.
 * @param[in,out] rng Pseudo-random generator used for sampling.
 */
void generateRandomDirection(float velocity[3], std::mt19937& rng) {
    const float current_speed = calculateSpeed(velocity);
    
    if (current_speed < 1e-6f) {
        // If speed is essentially zero, keep it zero
        return;
    }
    
    // Check if this is 2D movement (vz = 0)
    const bool is_2d_movement = (std::abs(velocity[2]) < 1e-6f);
    
    if (is_2d_movement) {
        // Generate random angle in [0, 2π) for 2D movement
        std::uniform_real_distribution<float> angle_dist(0.0f, 2.0f * M_PI);
        const float angle = angle_dist(rng);
        
        velocity[0] = current_speed * std::cos(angle);
        velocity[1] = current_speed * std::sin(angle);
        velocity[2] = 0.0f;
    } else {
        // Generate uniform random direction on sphere for 3D movement
        std::uniform_real_distribution<float> uniform_dist(-1.0f, 1.0f);
        std::uniform_real_distribution<float> angle_dist(0.0f, 2.0f * M_PI);
        
        // Use spherical coordinates with uniform distribution
        const float cos_theta = uniform_dist(rng);  // cos(theta) uniform in [-1, 1]
        const float sin_theta = std::sqrt(1.0f - cos_theta * cos_theta);
        const float phi = angle_dist(rng);
        
        velocity[0] = current_speed * sin_theta * std::cos(phi);
        velocity[1] = current_speed * sin_theta * std::sin(phi);
        velocity[2] = current_speed * cos_theta;
    }
}

/**
 * @brief Check whether a UE is within a minimum 2D distance of any site.
 * @param[in] ut_loc UE location.
 * @param[in] site_locations Candidate site locations.
 * @param[in] min_distance Minimum allowed horizontal distance.
 * @return True if any site is closer than `min_distance`.
 */
bool isUtTooCloseToSite(const Coordinate& ut_loc, const std::vector<Coordinate>& site_locations,
                        const float min_distance) {
    for (const auto& site_loc : site_locations) {
        // Use 2D distance per 3GPP spec (horizontal plane only)
        const float distance = calculateDistance2D(ut_loc, site_loc);
        if (distance < min_distance) {
            return true;
        }
    }
    return false;
}

/**
 * @brief Update one UE location from velocity and apply collision avoidance.
 * @details Integrates position using delta_t = current_time - ref_time and
 * retries random redirection when the UE violates minimum site distance.
 * @param[out] ut UE state updated in-place (location and possibly velocity).
 * @param[in] current_time Current simulation time.
 * @param[in] ref_time Reference time.
 * @param[in] site_locations Unique site locations used for distance checks.
 * @param[in] min_distance Minimum allowed horizontal distance to any site.
 * @param[in,out] rng Pseudo-random generator used for redirection sampling.
 * @throws std::invalid_argument If current_time < ref_time.
 * @note Time is expected in seconds; coordinates/velocity use consistent units.
 */
void updateUtLocationPrecise(UtParam& ut, const double current_time, const double ref_time,
                      const std::vector<Coordinate>& site_locations, const float min_distance,
                      std::mt19937& rng) {
    // Calculate time delta
    const double delta_t = current_time - ref_time;
    
    if (delta_t < 0.0f) {
        // Cannot go back in time
        throw std::invalid_argument("current_time must be >= ref_time");
    }
    
    // Update position based on velocity (straight-line movement)
    ut.loc.x += ut.velocity[0] * delta_t;
    ut.loc.y += ut.velocity[1] * delta_t;
    ut.loc.z += ut.velocity[2] * delta_t;
    
    // Check if UE is too close to any site
    static constexpr int MAX_REDIRECTION_ATTEMPTS = 100;
    int redirection_attempts{};
    
    while (isUtTooCloseToSite(ut.loc, site_locations, min_distance) && 
           redirection_attempts < MAX_REDIRECTION_ATTEMPTS) {
        const float speed = calculateSpeed(ut.velocity);
        if (speed > 1e-6f) {
            generateRandomDirection(ut.velocity, rng);
            const float escape_distance = min_distance * 0.1f;
            ut.loc.x += ut.velocity[0] / speed * escape_distance;
            ut.loc.y += ut.velocity[1] / speed * escape_distance;
            ut.loc.z += ut.velocity[2] / speed * escape_distance;
        } else {
            move_stationary_ut(ut.loc, min_distance, rng);
        }
        
        redirection_attempts++;
    }
    
    // If still too close after max attempts, reverse direction in horizontal plane to move away
    if (redirection_attempts >= MAX_REDIRECTION_ATTEMPTS && 
        isUtTooCloseToSite(ut.loc, site_locations, min_distance)) {
        ut.velocity[0] = -ut.velocity[0];
        ut.velocity[1] = -ut.velocity[1];
        ut.velocity[2] = ut.velocity[2];
    }
}

/**
 * @brief Batch-update all UE locations in-place.
 * @param[in,out] uts UE list to update.
 * @param[in] current_time Current simulation time.
 * @param[in] ref_time Reference time.
 * @param[in] cells Cell list used to derive unique site locations.
 * @param[in] min_distance Minimum allowed horizontal distance to sites.
 * @param[in] seed RNG seed; 0 uses current wall-clock time.
 * @note Calls updateUtLocationPrecise() once per UE using a shared std::mt19937.
 */
void updateAllUtLocationsPrecise(std::vector<UtParam>& uts, const double current_time, const double ref_time,
                          const std::vector<CellParam>& cells, const float min_distance,
                          const uint32_t seed) {
    // Get unique site locations
    const std::vector<Coordinate> site_locations = getUniqueSiteLocations(cells);
    
    // Initialize random number generator
    std::mt19937 rng(seed == 0 ? static_cast<uint32_t>(std::time(nullptr)) : seed);
    
    // Update each UE
    for (auto& ut : uts) {
        updateUtLocationPrecise(ut, current_time, ref_time, site_locations, min_distance, rng);
    }
}

// Wrap-Around Helper Functions Implementation (hexagonal cellular network)

namespace {

bool getWrapAroundLatticeBasis(const uint32_t num_tiers, const float isd,
                               float& ax, float& ay, float& bx, float& by) {
    if (num_tiers > 2 || !std::isfinite(isd) || isd <= 0.0f) {
        return false;
    }

    // A and B are the first and third non-central image offsets.  The other
    // four replicas are -A, -B and +/- (A+B), matching the seven-site image
    // set used for every physical BS/site.
    getWrapAroundImageOffset(num_tiers, isd, 1, ax, ay);
    getWrapAroundImageOffset(num_tiers, isd, 3, bx, by);
    const float determinant = ax * by - ay * bx;
    return std::isfinite(determinant) && std::abs(determinant) > 1e-6f;
}

uint32_t getExpectedSiteCount(const uint32_t num_tiers) {
    switch (num_tiers) {
        case 0:
            return 1;
        case 1:
            return 7;
        case 2:
            return 19;
        default:
            throw std::invalid_argument(
                "Wrap-around only supports 0, 1, or 2 tiers. Got " +
                std::to_string(num_tiers));
    }
}

Coordinate getWrapAroundOrigin(const std::vector<CellParam>& cells) {
    for (const auto& cell : cells) {
        if (cell.siteId == 0) {
            return cell.loc;
        }
    }
    throw std::invalid_argument("Wrap-around topology has no central site (siteId 0)");
}

Coordinate getExpectedSiteLocation(const Coordinate& origin, const uint32_t site_index,
                                   const float isd) {
    if (site_index == 0) {
        return origin;
    }

    Coordinate expected = origin;
    const float cell_radius = isd / std::sqrt(3.0f);
    if (site_index < 7) {
        const float angle = static_cast<float>(site_index - 1) * static_cast<float>(M_PI) / 3.0f +
                            static_cast<float>(M_PI) / 6.0f;
        expected.x += std::cos(angle) * isd;
        expected.y += std::sin(angle) * isd;
    } else if (site_index < 19) {
        const float angle = static_cast<float>(site_index - 7) * static_cast<float>(M_PI) / 6.0f;
        const float radius = (site_index % 2 == 1) ? 3.0f * cell_radius : 2.0f * isd;
        expected.x += std::cos(angle) * radius;
        expected.y += std::sin(angle) * radius;
    }
    return expected;
}

std::vector<Coordinate> getOriginCenteredServiceSiteLocations(const uint32_t num_tiers,
                                                               const float isd) {
    const uint32_t site_count = getExpectedSiteCount(num_tiers);
    const Coordinate origin{};
    std::vector<Coordinate> site_locations;
    site_locations.reserve(site_count);
    for (uint32_t site_index{}; site_index < site_count; ++site_index) {
        site_locations.push_back(getExpectedSiteLocation(origin, site_index, isd));
    }
    return site_locations;
}

bool isInsideSiteServiceHex(const Coordinate& location, const Coordinate& site_location,
                            const float isd) {
    // The built-in site lattice is generated from the three nearest-neighbour
    // directions below.  Intersecting their three symmetric Voronoi strips
    // gives the regular site-service hexagon used for UE drops.
    constexpr double half_sqrt3 = 0.86602540378443864676;
    const double dx = static_cast<double>(location.x) - static_cast<double>(site_location.x);
    const double dy = static_cast<double>(location.y) - static_cast<double>(site_location.y);
    const auto site_spacing{static_cast<double>(isd)};
    const double half_site_spacing_squared = 0.5 * site_spacing * site_spacing;
    const double boundary_tolerance =
        site_spacing * static_cast<double>(std::max(1.0e-3f, isd * 1.0e-4f));

    const double e1_projection =
        dx * (half_sqrt3 * site_spacing) + dy * (0.5 * site_spacing);
    const double e2_projection = dy * site_spacing;
    const double e3_projection =
        dx * (-half_sqrt3 * site_spacing) + dy * (0.5 * site_spacing);
    return std::abs(e1_projection) <= half_site_spacing_squared + boundary_tolerance &&
           std::abs(e2_projection) <= half_site_spacing_squared + boundary_tolerance &&
           std::abs(e3_projection) <= half_site_spacing_squared + boundary_tolerance;
}

bool isInsideOriginalServiceArea(const Coordinate& location,
                                 const std::vector<Coordinate>& service_site_locations,
                                 const float isd) {
    for (const Coordinate& site_location : service_site_locations) {
        if (isInsideSiteServiceHex(location, site_location, isd)) {
            return true;
        }
    }
    return false;
}

bool updateUtLocationWithWrapAroundImpl(
    UtParam& ut, const double current_time, const double ref_time,
    const std::vector<Coordinate>& site_locations, const Coordinate& origin,
    const float min_distance, const uint32_t num_tiers, const float isd,
    const bool enable, std::mt19937& rng, WrapAroundTransition* transition) {
    const double delta_t = current_time - ref_time;
    if (delta_t < 0.0f) {
        throw std::invalid_argument("current_time must be >= ref_time");
    }

    ut.loc.x += ut.velocity[0] * delta_t;
    ut.loc.y += ut.velocity[1] * delta_t;
    ut.loc.z += ut.velocity[2] * delta_t;

    bool did_wrap = applyWrapAroundToUe(
        ut.loc, site_locations, origin, num_tiers, isd, enable, transition);

    static constexpr int max_redirection_attempts = 100;
    int redirection_attempts{};
    while (isUtTooCloseToSiteWithWrapAround(
               ut.loc, site_locations, min_distance, num_tiers, isd, enable) &&
           redirection_attempts < max_redirection_attempts) {
        const float speed = calculateSpeed(ut.velocity);
        if (speed > 1e-6f) {
            generateRandomDirection(ut.velocity, rng);
            const float escape_distance = min_distance * 0.1f;
            ut.loc.x += ut.velocity[0] / speed * escape_distance;
            ut.loc.y += ut.velocity[1] / speed * escape_distance;
            ut.loc.z += ut.velocity[2] / speed * escape_distance;
        } else {
            move_stationary_ut(ut.loc, min_distance, rng);
        }

        did_wrap = applyWrapAroundToUe(
                       ut.loc, site_locations, origin, num_tiers, isd, enable, nullptr) ||
                   did_wrap;
        ++redirection_attempts;
    }

    if (redirection_attempts >= max_redirection_attempts &&
        isUtTooCloseToSiteWithWrapAround(
            ut.loc, site_locations, min_distance, num_tiers, isd, enable)) {
        ut.velocity[0] = -ut.velocity[0];
        ut.velocity[1] = -ut.velocity[1];
    }

    if (transition != nullptr) {
        transition->wrapped_location = ut.loc;
    }
    return did_wrap;
}

}  // namespace

float calculateMinDistance2DWithWrapAround(const Coordinate& ut_loc, const Coordinate& site_loc,
                                            const uint32_t num_tiers, const float isd,
                                            const bool enable) {
    const Coordinate virtual_site = getWrapAroundVirtualSiteLocation(
        site_loc, ut_loc, num_tiers, isd, enable);
    return calculateDistance2D(ut_loc, virtual_site);
}

bool isUtTooCloseToSiteWithWrapAround(const Coordinate& ut_loc,
                                       const std::vector<Coordinate>& site_locations,
                                       const float min_distance,
                                       const uint32_t num_tiers, const float isd,
                                       const bool enable) {
    for (const auto& site_loc : site_locations) {
        if (calculateMinDistance2DWithWrapAround(
                ut_loc, site_loc, num_tiers, isd, enable) < min_distance) {
            return true;
        }
    }
    return false;
}

void validateWrapAroundTopology(const std::vector<CellParam>& cells,
                                const uint32_t num_tiers, const float isd) {
    const uint32_t expected_site_count = getExpectedSiteCount(num_tiers);
    if (!std::isfinite(isd) || isd <= 0.0f) {
        throw std::invalid_argument("Wrap-around inter-site distance must be finite and positive");
    }

    std::vector<Coordinate> site_locations(expected_site_count);
    std::vector<bool> site_seen(expected_site_count, false);
    const float co_sited_tolerance = std::max(1e-3f, isd * 1e-5f);
    for (const auto& cell : cells) {
        if (cell.siteId >= expected_site_count) {
            throw std::invalid_argument(
                "Wrap-around topology has an out-of-range siteId " +
                std::to_string(cell.siteId));
        }
        Coordinate& site_location = site_locations[cell.siteId];
        if (!site_seen[cell.siteId]) {
            site_location = cell.loc;
            site_seen[cell.siteId] = true;
        } else if (std::abs(site_location.x - cell.loc.x) > co_sited_tolerance ||
                   std::abs(site_location.y - cell.loc.y) > co_sited_tolerance) {
            throw std::invalid_argument(
                "Wrap-around requires all sectors of a site to share one location");
        }
    }

    for (uint32_t site_index = 0; site_index < expected_site_count; ++site_index) {
        if (!site_seen[site_index]) {
            throw std::invalid_argument(
                "Wrap-around topology is missing siteId " + std::to_string(site_index));
        }
    }

    const Coordinate origin = site_locations[0];
    const float geometry_tolerance = std::max(1e-2f, isd * 1e-4f);
    for (uint32_t site_index = 0; site_index < expected_site_count; ++site_index) {
        const Coordinate expected = getExpectedSiteLocation(origin, site_index, isd);
        if (calculateDistance2D(site_locations[site_index], expected) > geometry_tolerance) {
            throw std::invalid_argument(
                "Wrap-around requires the built-in 3GPP hexagonal layout or a translated, "
                "unrotated equivalent");
        }
    }
}

bool applyWrapAroundToUe(Coordinate& ut_loc,
                         const std::vector<Coordinate>& service_site_locations,
                         const Coordinate& origin, const uint32_t num_tiers, const float isd,
                         const bool enable, WrapAroundTransition* transition) {
    if (transition != nullptr) {
        transition->unwrapped_location = ut_loc;
        transition->wrapped_location = ut_loc;
        transition->lattice_a = 0;
        transition->lattice_b = 0;
    }
    if (!enable) {
        return false;
    }

    if (service_site_locations.size() != getExpectedSiteCount(num_tiers)) {
        throw std::invalid_argument(
            "Wrap-around service map does not contain the expected number of sites");
    }

    float ax{};
    float ay{};
    float bx{};
    float by{};
    if (!getWrapAroundLatticeBasis(num_tiers, isd, ax, ay, bx, by)) {
        throw std::invalid_argument("Invalid hexagonal wrap-around lattice");
    }

    // The overwhelmingly common mobility update remains in the original
    // physical service map. Keep that representative without projecting it
    // onto a different (Wigner-Seitz) fundamental domain, and avoid the
    // candidate search in the per-TTI hot path.
    if (isInsideOriginalServiceArea(ut_loc, service_site_locations, isd)) {
        return false;
    }

    const float determinant = ax * by - ay * bx;
    const float relative_x = ut_loc.x - origin.x;
    const float relative_y = ut_loc.y - origin.y;
    const float lattice_u = (relative_x * by - relative_y * bx) / determinant;
    const float lattice_v = (ax * relative_y - ay * relative_x) / determinant;
    if (!std::isfinite(lattice_u) || !std::isfinite(lattice_v) ||
        std::abs(lattice_u) > 2147483000.0f || std::abs(lattice_v) > 2147483000.0f) {
        throw std::invalid_argument("UE location cannot be represented by the wrap-around lattice");
    }

    const auto rounded_u{static_cast<int32_t>(std::lround(lattice_u))};
    const auto rounded_v{static_cast<int32_t>(std::lround(lattice_v))};
    // The nearest lattice point only defines a regular Wigner-Seitz cell.
    // ITU-R M.2101 requires the UE representative to remain in the original
    // cluster, whose service map is the union of the physical site hexagons.
    // Search the surrounding lattice translations for a representative in
    // that map.  The first-ring search handles ordinary seam crossings; the
    // second-ring fallback covers distant externally supplied coordinates
    // while keeping the common re-entry work bounded.
    bool found_service_representative{};
    int32_t service_u{};
    int32_t service_v{};
    for (int32_t search_radius = 1;
         search_radius <= 2 && !found_service_representative;
         ++search_radius) {
        double best_translation_squared = std::numeric_limits<double>::infinity();
        for (int32_t delta_u = -search_radius; delta_u <= search_radius; ++delta_u) {
            for (int32_t delta_v = -search_radius; delta_v <= search_radius; ++delta_v) {
                const int32_t candidate_u = rounded_u + delta_u;
                const int32_t candidate_v = rounded_v + delta_v;
                Coordinate candidate_location = ut_loc;
                candidate_location.x -= static_cast<float>(candidate_u) * ax +
                                        static_cast<float>(candidate_v) * bx;
                candidate_location.y -= static_cast<float>(candidate_u) * ay +
                                        static_cast<float>(candidate_v) * by;
                if (!isInsideOriginalServiceArea(
                        candidate_location, service_site_locations, isd)) {
                    continue;
                }

                const double translation_x = static_cast<double>(candidate_u) * ax +
                                             static_cast<double>(candidate_v) * bx;
                const double translation_y = static_cast<double>(candidate_u) * ay +
                                             static_cast<double>(candidate_v) * by;
                const double translation_squared =
                    translation_x * translation_x + translation_y * translation_y;
                const bool lexicographically_earlier =
                    candidate_u < service_u ||
                    (candidate_u == service_u && candidate_v < service_v);
                if (!found_service_representative ||
                    translation_squared < best_translation_squared ||
                    (translation_squared == best_translation_squared &&
                     lexicographically_earlier)) {
                    service_u = candidate_u;
                    service_v = candidate_v;
                    best_translation_squared = translation_squared;
                    found_service_representative = true;
                }
            }
        }
    }

    if (!found_service_representative) {
        throw std::logic_error(
            "UE location could not be mapped into the original wrap-around service area");
    }

    ut_loc.x -= static_cast<float>(service_u) * ax + static_cast<float>(service_v) * bx;
    ut_loc.y -= static_cast<float>(service_u) * ay + static_cast<float>(service_v) * by;
    if (transition != nullptr) {
        transition->wrapped_location = ut_loc;
        transition->lattice_a = service_u;
        transition->lattice_b = service_v;
    }
    return service_u != 0 || service_v != 0;
}

// NOLINTBEGIN(readability-identifier-naming) -- matches this file's established
// camelCase free-function convention; see the declaration in sls_chan.cuh.
void applyWrapAroundToUe(Coordinate& ut_loc, const uint32_t num_tiers,
                         const float isd, const bool enable) {
    if (!enable) {
        return;
    }
    const Coordinate origin{};
    const std::vector<Coordinate> service_site_locations =
        getOriginCenteredServiceSiteLocations(num_tiers, isd);
    (void)applyWrapAroundToUe(
        ut_loc, service_site_locations, origin, num_tiers, isd, true, nullptr);
}

void applyWrapAroundToAllUes(std::vector<UtParam>& uts, const uint32_t num_tiers,
                             const float isd, const bool enable) {
    if (!enable) {
        return;
    }
    const Coordinate origin{};
    const std::vector<Coordinate> service_site_locations =
        getOriginCenteredServiceSiteLocations(num_tiers, isd);
    for (auto& ut : uts) {
        (void)applyWrapAroundToUe(
            ut.loc, service_site_locations, origin, num_tiers, isd, true, nullptr);
    }
}

/** @brief Update UE state over current_time - ref_time seconds with origin-centered wrap-around. */
void updateUtLocationWithWrapAroundPrecise(UtParam& ut, const double current_time,
                                    const double ref_time,
                                    const std::vector<Coordinate>& site_locations,
                                    const float min_distance, const uint32_t num_tiers,
                                    const float isd, const bool enable, std::mt19937& rng) {
    const Coordinate origin{};
    (void)updateUtLocationWithWrapAroundImpl(
        ut, current_time, ref_time, site_locations, origin, min_distance, num_tiers, isd,
        enable, rng, nullptr);
}

namespace {

void updateAllUtLocationsWithWrapAroundImpl(
    std::vector<UtParam>& uts, const double current_time, const double ref_time,
    const std::vector<Coordinate>& site_locations, const Coordinate& origin,
    const float min_distance, const uint32_t num_tiers, const float isd,
    const bool enable, const uint32_t seed, bool* wrap_occurred,
    std::vector<uint8_t>* wrapped_this_run) {
    if (wrapped_this_run != nullptr && wrapped_this_run->size() != uts.size()) {
        throw std::invalid_argument(
            "wrapped_this_run must contain exactly one entry per UE");
    }
    if (wrap_occurred != nullptr) {
        *wrap_occurred = false;
    }

    std::mt19937 rng(seed == 0 ? static_cast<uint32_t>(std::time(nullptr)) : seed);
    for (size_t ue_idx = 0; ue_idx < uts.size(); ++ue_idx) {
        UtParam& ut = uts[ue_idx];
        WrapAroundTransition transition{};
        const bool did_wrap = updateUtLocationWithWrapAroundImpl(
            ut, current_time, ref_time, site_locations, origin, min_distance, num_tiers, isd,
            enable, rng, &transition);
        if (wrapped_this_run != nullptr) {
            (*wrapped_this_run)[ue_idx] = did_wrap ? 1 : 0;
        }
        if (wrap_occurred != nullptr) {
            *wrap_occurred = *wrap_occurred || did_wrap;
        }
#ifdef SHOW_TRAJECTORY
        std::printf(
            "SHOW_TRAJECTORY: UE uid=%u unwrapped=(%.3f, %.3f, %.3f) "
            "wrapped=(%.3f, %.3f, %.3f) lattice=(%d, %d)\n",
            ut.uid,
            transition.unwrapped_location.x, transition.unwrapped_location.y,
            transition.unwrapped_location.z,
            transition.wrapped_location.x, transition.wrapped_location.y,
            transition.wrapped_location.z,
            transition.lattice_a, transition.lattice_b);
#endif
    }
}

}  // namespace

/** @brief Update UE states from double times in seconds and optionally report any wrap. */
void updateAllUtLocationsWithWrapAroundPrecise(std::vector<UtParam>& uts, const double current_time,
                                        const double ref_time,
                                        const std::vector<Coordinate>& site_locations,
                                        const Coordinate& origin,
                                        const float min_distance,
                                        const uint32_t num_tiers, const float isd,
                                        const bool enable, const uint32_t seed,
                                        bool* wrap_occurred) {
    updateAllUtLocationsWithWrapAroundImpl(
        uts, current_time, ref_time, site_locations, origin, min_distance, num_tiers, isd,
        enable, seed, wrap_occurred, nullptr);
}

/** @brief Update UE states from double times in seconds and write the pre-sized wrap sidecar. */
void updateAllUtLocationsWithWrapAroundPrecise(
    std::vector<UtParam>& uts, const double current_time, const double ref_time,
    const std::vector<Coordinate>& site_locations, const Coordinate& origin,
    const float min_distance, const uint32_t num_tiers, const float isd,
    const bool enable, const uint32_t seed, bool* wrap_occurred,
    std::vector<uint8_t>& wrapped_this_run) {
    updateAllUtLocationsWithWrapAroundImpl(
        uts, current_time, ref_time, site_locations, origin, min_distance, num_tiers, isd,
        enable, seed, wrap_occurred, &wrapped_this_run);
}

/** @brief Update UE states from double times in seconds using a cell-derived service map. */
void updateAllUtLocationsWithWrapAroundPrecise(std::vector<UtParam>& uts, const double current_time,
                                        const double ref_time,
                                        const std::vector<CellParam>& cells,
                                        const float min_distance,
                                        const uint32_t num_tiers, const float isd,
                                        const bool enable, const uint32_t seed,
                                        bool* wrap_occurred) {
    const std::vector<Coordinate> site_locations = getUniqueSiteLocations(cells);
    if (enable) {
        validateWrapAroundTopology(cells, num_tiers, isd);
    }
    const Coordinate origin = enable ? getWrapAroundOrigin(cells) : Coordinate{};
    updateAllUtLocationsWithWrapAroundPrecise(uts, current_time, ref_time, site_locations, origin,
                                        min_distance, num_tiers, isd, enable, seed,
                                        wrap_occurred);
}

/** @brief Forward double times in seconds to the cell-derived UE update without a wrap result. */
void updateAllUtLocationsWithWrapAroundPrecise(std::vector<UtParam>& uts, const double current_time,
                                        const double ref_time,
                                        const std::vector<CellParam>& cells,
                                        const float min_distance,
                                        const uint32_t num_tiers, const float isd,
                                        const bool enable, const uint32_t seed) {
    updateAllUtLocationsWithWrapAroundPrecise(
        uts, current_time, ref_time, cells, min_distance, num_tiers, isd, enable, seed,
        nullptr);
}

// Keep the published float helper ABI while the model uses precise time.
/** @brief Preserve the float-time ABI and forward the UE update to updateUtLocationPrecise(). */
void updateUtLocation(UtParam& ut, const float current_time, const float ref_time,
                      const std::vector<Coordinate>& site_locations, const float min_distance,
                      std::mt19937& rng)
{
    updateUtLocationPrecise(ut, static_cast<double>(current_time), static_cast<double>(ref_time),
        site_locations, min_distance, rng);
}

/** @brief Preserve the float-time ABI and forward UE updates to updateAllUtLocationsPrecise(). */
void updateAllUtLocations(std::vector<UtParam>& uts, const float current_time, const float ref_time,
                         const std::vector<CellParam>& cells, const float min_distance,
                         const uint32_t seed)
{
    updateAllUtLocationsPrecise(uts, static_cast<double>(current_time), static_cast<double>(ref_time),
        cells, min_distance, seed);
}

/** @brief Preserve the float-time ABI and forward the origin-centered UE wrap-around update. */
void updateUtLocationWithWrapAround(UtParam& ut, const float current_time, const float ref_time,
                                   const std::vector<Coordinate>& site_locations,
                                   const float min_distance, const uint32_t num_tiers,
                                   const float isd, const bool enable, std::mt19937& rng)
{
    updateUtLocationWithWrapAroundPrecise(ut, static_cast<double>(current_time),
        static_cast<double>(ref_time), site_locations, min_distance, num_tiers, isd, enable, rng);
}

/** @brief Forward float times in seconds, UE updates and the wrap result to the precise service-map API. */
void updateAllUtLocationsWithWrapAround(std::vector<UtParam>& uts, const float current_time,
                                      const float ref_time,
                                      const std::vector<Coordinate>& site_locations,
                                      const Coordinate& origin, const float min_distance,
                                      const uint32_t num_tiers, const float isd, const bool enable,
                                      const uint32_t seed, bool* wrap_occurred)
{
    updateAllUtLocationsWithWrapAroundPrecise(uts, static_cast<double>(current_time),
        static_cast<double>(ref_time), site_locations, origin, min_distance, num_tiers, isd,
        enable, seed, wrap_occurred);
}

/** @brief Forward float times in seconds, UE updates and wrap results to the precise sidecar API. */
void updateAllUtLocationsWithWrapAround(std::vector<UtParam>& uts, const float current_time,
                                      const float ref_time,
                                      const std::vector<Coordinate>& site_locations,
                                      const Coordinate& origin, const float min_distance,
                                      const uint32_t num_tiers, const float isd, const bool enable,
                                      const uint32_t seed, bool* wrap_occurred,
                                      std::vector<uint8_t>& wrapped_this_run)
{
    updateAllUtLocationsWithWrapAroundPrecise(uts, static_cast<double>(current_time),
        static_cast<double>(ref_time), site_locations, origin, min_distance, num_tiers, isd,
        enable, seed, wrap_occurred, wrapped_this_run);
}

/** @brief Forward float times in seconds, UE updates and the wrap result to the precise cell-topology API. */
void updateAllUtLocationsWithWrapAround(std::vector<UtParam>& uts, const float current_time,
                                      const float ref_time, const std::vector<CellParam>& cells,
                                      const float min_distance, const uint32_t num_tiers,
                                      const float isd, const bool enable, const uint32_t seed,
                                      bool* wrap_occurred)
{
    updateAllUtLocationsWithWrapAroundPrecise(uts, static_cast<double>(current_time),
        static_cast<double>(ref_time), cells, min_distance, num_tiers, isd, enable, seed,
        wrap_occurred);
}

/** @brief Forward the legacy float-time UE update without requesting a batch wrap result. */
void updateAllUtLocationsWithWrapAround(std::vector<UtParam>& uts, const float current_time,
                                      const float ref_time, const std::vector<CellParam>& cells,
                                      const float min_distance, const uint32_t num_tiers,
                                      const float isd, const bool enable, const uint32_t seed)
{
    updateAllUtLocationsWithWrapAroundPrecise(uts, static_cast<double>(current_time),
        static_cast<double>(ref_time), cells, min_distance, num_tiers, isd, enable, seed);
}
// NOLINTEND(readability-identifier-naming)
