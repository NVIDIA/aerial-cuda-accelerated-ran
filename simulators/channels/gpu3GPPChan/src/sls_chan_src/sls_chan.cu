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

#include "sls_chan.cuh"
#include "sls_chan_isac_selection.hpp"
#include <algorithm>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <curand.h>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <hdf5.h>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <stdexcept>
#include <type_traits>

namespace gpu3gppchan::detail {
void validateO2iBuildingPenetrationLoss(Scenario scenario,
    std::uint8_t o2iBuildingPenetrLossInd, float fc);
} // namespace gpu3gppchan::detail

// O2I penetration loss calculation defined in sls_chan_large_scale.cu.
float calPenetrLos(scenario_t scenario, bool outdoor_ind, float fc, float d_2d_in,
                   float d_2d_in_o2i,
                   std::uint8_t o2iBuildingPenetrLossInd,
                   std::uint8_t o2iCarPenetrLossInd, std::mt19937& gen,
                   std::uniform_real_distribution<float>& uniformDist,
                   std::normal_distribution<float>& normalDist);

// Kernel to initialize SlsCurandState array with unique seeds for each thread
__global__ void initCurandStatesKernel(SlsCurandState* states, const uint32_t numStates, const uint32_t baseSeed) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < numStates) {
        // Philox subsequences are disjoint from the spatial-field namespace.
        curand_init(baseSeed, gpu3gppchan::detail::linkNoiseSequence(tid), 0, &states[tid]);
    }
}

// Function to find BS boundaries
inline void findBsBoundary(const std::vector<CellParam>& cellParams, float ISD, float& maxX, float& minX, float& maxY, float& minY) {
    if (cellParams.empty()) {
        maxX = minX = maxY = minY = 0.0f;
        return;
    }
    maxX = cellParams[0].loc.x;
    minX = cellParams[0].loc.x;
    maxY = cellParams[0].loc.y;
    minY = cellParams[0].loc.y;
    for (const auto& cell : cellParams) {
        if (cell.loc.x > maxX) maxX = cell.loc.x;
        if (cell.loc.x < minX) minX = cell.loc.x;
        if (cell.loc.y > maxY) maxY = cell.loc.y;
        if (cell.loc.y < minY) minY = cell.loc.y;
    }
    float cellRadius = ISD / std::sqrt(3.0f);
    maxX += cellRadius;
    minX -= cellRadius;
    maxY += ISD / 2.0f;
    minY -= ISD / 2.0f;

    maxX = roundf(maxX);
    minX = roundf(minX);
    maxY = roundf(maxY);
    minY = roundf(minY);
}

template <typename Tscalar, typename Tcomplex>
gpu3gppchan::slsChan<Tscalar, Tcomplex>::slsChan(const SimConfig* simConfig, const SystemLevelConfig* sysConfig, const ExternalConfig* extConfig, uint32_t randSeed, cudaStream_t strm)
: m_simConfig(simConfig)
    , m_sysConfig(sysConfig)
    , m_extConfig(extConfig)
    , m_randSeed(randSeed)
    , m_strm(strm)
    , m_gen(randSeed)
    , m_uniformDist(0.0f, 1.0f)
    , m_normalDist(0.0f, 1.0f)
    , m_updatePerTTILinkParams(true)
    , m_updatePLAndPenetrationLoss(true)
    , m_updateAllLSPs(true)
    , m_updateLosState(true)
    , m_lastAllocatedLinks(0)
    , m_lastAllocatedActiveLinks(0)
    , m_cirCoe(nullptr)
    , m_cirNormDelay(nullptr)
    , m_cirNtaps(nullptr)
    , m_freqChanPrbg(nullptr)
    , m_freqChanSc(nullptr)
    , m_rxSigOut(nullptr)
    , m_d_curandStates(nullptr)
    , m_maxCurandStates(0)
    , m_d_stParams(nullptr)
    , m_d_spstParams(nullptr)
    , m_d_spstOffsets(nullptr)
    , m_d_sensingChannelRCS(nullptr)
    , m_totalSpstCount(0)
{
    if (!m_simConfig || !m_sysConfig) {
        throw std::invalid_argument("Simulation and system configurations are required");
    }
    gpu3gppchan::detail::validateO2iBuildingPenetrationLoss(
        m_sysConfig->scenario, m_sysConfig->o2i_building_penetr_loss_ind,
        m_simConfig->center_freq_hz);
    if (m_sysConfig->scenario != Scenario::UMa && m_sysConfig->scenario != Scenario::UMi &&
        m_sysConfig->scenario != Scenario::RMa) {
        throw std::invalid_argument("Only UMa, UMi and RMa scenarios are supported");
    }
    if (m_sysConfig->n_site == 0 || m_sysConfig->n_ut == 0 ||
        m_sysConfig->n_site > std::numeric_limits<uint16_t>::max() ||
        m_sysConfig->n_ut > std::numeric_limits<uint16_t>::max()) {
        throw std::invalid_argument("n_site and n_ut must be in [1, 65535]");
    }
    if (m_sysConfig->enable_near_field_effect || m_sysConfig->enable_non_stationarity) {
        throw std::invalid_argument("Near-field effects and spatial non-stationarity are not implemented");
    }
    if (m_sysConfig->aerial_ue_fast_fading_alt != 3) {
        throw std::invalid_argument("Only aerial fast-fading alternative 3 is implemented");
    }
    if (m_sysConfig->allow_model_extrapolation > 1 || m_sysConfig->enable_per_tti_lsp > 2 ||
        (m_simConfig->cpu_only_mode != 0 && m_simConfig->cpu_only_mode != 1) || m_sysConfig->o2i_car_penetr_loss_ind > 3) {
        throw std::invalid_argument("Invalid model selector or extrapolation policy");
    }
    if (m_simConfig->run_mode < 0 || m_simConfig->run_mode > 4 ||
        (m_simConfig->cpu_only_mode == 1 && m_simConfig->run_mode == 4)) {
        throw std::invalid_argument("run_mode must be 0..4; CPU mode does not support run_mode=4");
    }
    const float maxFrequency = m_sysConfig->scenario == Scenario::RMa ? 30e9f : 100e9f;
    if (!std::isfinite(m_simConfig->center_freq_hz) ||
        m_simConfig->center_freq_hz < 0.5e9f || m_simConfig->center_freq_hz > maxFrequency ||
        !std::isfinite(m_simConfig->sc_spacing_hz) || m_simConfig->sc_spacing_hz <= 0.0f ||
        m_simConfig->fft_size <= 0 || m_simConfig->n_snapshot_per_slot <= 0 ||
        m_simConfig->n_snapshot_per_slot > std::numeric_limits<uint16_t>::max()) {
        throw std::invalid_argument("Frequency, FFT size, SCS or snapshot count is outside the supported range");
    }
    if (!std::isfinite(m_sysConfig->aerial_ue_ratio) || m_sysConfig->aerial_ue_ratio < 0.0f ||
        !std::isfinite(m_sysConfig->aerial_ue_height_min) ||
        !std::isfinite(m_sysConfig->aerial_ue_height_max) ||
        m_sysConfig->aerial_ue_height_min < 1.5f || m_sysConfig->aerial_ue_height_max > 300.0f ||
        m_sysConfig->aerial_ue_height_min > m_sysConfig->aerial_ue_height_max ||
        m_sysConfig->aerial_ue_indoor_ratio != 0.0f) {
        throw std::invalid_argument("Aerial UEs must be outdoor with heights in [1.5, 300] m");
    }
    for (const auto speed : m_sysConfig->force_ut_speed) {
        if (!std::isfinite(speed) || (speed < 0.0f && speed != -1.0f)) {
            throw std::invalid_argument("Indoor/outdoor speed overrides must be -1 or nonnegative km/h");
        }
    }
    for (const auto probability : m_sysConfig->force_los_prob) {
        if (!std::isfinite(probability) ||
            (probability != -1.0f && (probability < 0.0f || probability > 1.0f))) {
            throw std::invalid_argument("LOS probability overrides must be -1 or in [0, 1]");
        }
    }
    if (m_sysConfig->spatial_consistency_level > 2) {
        throw std::invalid_argument("spatial_consistency_level must be 0, 1, or 2");
    }
    if (m_sysConfig->isac_allocation_mode > 1) {
        throw std::invalid_argument("isac_allocation_mode must be 0 (adaptive) or 1 (preallocated)");
    }
    if (m_sysConfig->crn_fft_memory_budget_gib == 0) {
        throw std::invalid_argument("crn_fft_memory_budget_gib must be in [1, 65535]");
    }
    // Perform BS and UE dropping
    bsUeDropping();
    
    // Perform sensing target dropping if ISAC is enabled
    if (m_sysConfig->isac_type == 1 || m_sysConfig->isac_type == 2) {
        stDropping();
    }
    
#ifdef SLS_DEBUG_
    dumpTopologyToYaml("network_topology.yaml");
#endif
    // Initialize antenna panel configuration
    initializeAntPanelConfig();

    // if extConfig is not nullptr, override cell and UT parameters
    if (m_extConfig != nullptr) {
        setup(m_extConfig);
    }

    if (m_antPanelConfig == nullptr || m_antPanelConfig->empty()) {
        throw std::invalid_argument("At least one antenna panel configuration is required");
    }
    const auto validate_panel_indices = [this](const auto& entities,
                                               const std::string_view entity_name) {
        for (const auto& entity : entities) {
            if (entity.antPanelIdx >= m_antPanelConfig->size()) {
                throw std::invalid_argument(
                    std::string(entity_name) + " antenna panel index is out of range");
            }
        }
    };
    validate_panel_indices(m_topology.cellParams, "Cell");
    validate_panel_indices(m_topology.utParams, "UT");
    if (m_sysConfig->isac_type == 1 && antennaVirtualizationEnabled()) {
        throw std::invalid_argument(
            "antenna virtualization is not supported with monostatic ISAC");
    }

    if (m_sysConfig->enable_ue_mobility_wraparound > 1 ||
        m_sysConfig->enable_st_mobility_wraparound > 1) {
        throw std::invalid_argument("Mobility wrap-around flags must be 0 or 1");
    }
    // The virtual-site translations are defined only for the regular 3GPP
    // 1/7/19-site lattice.  Validate and cache after setup(), so external
    // cell configuration cannot silently enable an incompatible torus, and
    // run() never re-validates or re-allocates this per-slot.
    refreshWrapAroundTopologyCache();

    // This implementation is calibrated only for the UAV target parameters
    // in TR 38.901 Section 7.9. Reject other enum values instead of silently
    // applying UAV XPR/RCS constants to unsupported target classes.
    if (m_sysConfig->isac_type > 0 &&
        std::any_of(
            m_topology.stParams.begin(), m_topology.stParams.end(),
            [](const StParam& target) {
                return target.target_type != SensingTargetType::UAV;
            })) {
        throw std::invalid_argument(
            "The ISAC channel model currently supports UAV sensing targets only");
    }
    if (m_sysConfig->isac_type > 0) {
        if (m_sysConfig->isac_type != 1) {
            throw std::invalid_argument(
                "The ISAC channel model currently supports TRP monostatic sensing only");
        }
        if (m_topology.cellParams.size() != 1) {
            throw std::invalid_argument(
                "The ISAC channel model currently supports one sensing cell only");
        }
        if (m_simConfig->cpu_only_mode != 1) {
            throw std::invalid_argument(
                "The ISAC channel model currently requires cpu_only_mode=1");
        }
    }

    m_dopplerDisplacement.resize(m_topology.nUT, double3{});
    m_losDopplerOrigin.resize(m_topology.nSite * m_topology.nUT, double3{});
    m_proposedUtParams.resize(m_topology.nUT);
    m_proposedUtWrappedThisRun.resize(m_topology.nUT);
    m_proposedDopplerDisplacement.resize(m_topology.nUT);
    m_previousLosDopplerOrigin.resize(m_losDopplerOrigin.size());
    m_previousLinkParams.resize(m_topology.nSite * m_topology.nUT);
    m_previousTargetLocations.resize(m_topology.stParams.size());
    validateModelApplicability();

    // Initialize link parameters - one per site-UT pair (co-sited sectors share link parameters)
    m_linkParams.resize(m_topology.nSite * m_topology.nUT);
    // Initialize cluster parameters vector with the correct size
    m_clusterParams.resize(m_topology.nSite * m_topology.nUT);
    
    // Initialize ISAC-specific reference points / links (monostatic or bistatic)
    initializeIsacParams();
    
    // Find BS boundaries first
    findBsBoundary(m_topology.cellParams, m_topology.ISD, m_maxX, m_minX, m_maxY, m_minY);
    
    // calculate common link parameters
    // this also sets the nUeAnt and nBsAnt that will be used in memory allocation
    calCmnLinkParams();
    for (std::size_t category = 0; category < 3; ++category) {
        if (m_cmnLinkParams.nCluster[category] == 0 ||
            m_cmnLinkParams.nCluster[category] > ClusterParams::MAX_CLUSTERS ||
            m_cmnLinkParams.nRayPerCluster[category] != ClusterParams::MAX_RAYS ||
            m_cmnLinkParams.nSubCluster != 3 ||
            m_cmnLinkParams.nCluster[category] + 4 > N_MAX_TAPS) {
            throw std::invalid_argument("Scenario cluster/ray tables exceed fixed CIR capacity");
        }
    }

    try {
        // allocate GPU memory for internal data structures
        allocateStaticGpuMem();
    
        // allocate GPU memory for dynamic data structures, use 1 link initially
        allocateDynamicGpuMem(1);
    
        // generate CRN and calculate link/cluster parameters
        if (m_simConfig->cpu_only_mode == 1) {
            generateCRN();
            // Generate RP clusters after CRN is ready (monostatic ISAC only)
            if (m_sysConfig->isac_type == 1) {
                generateRpClusters();
            }
            calLinkParam(false);
            if (m_sysConfig->isac_type > 0 && m_topology.nST > 0) {
                // Target/SPST and sensing-endpoint counts are fixed by this topology.
                size_t nSpst = 0;
                for (const auto& target : m_topology.stParams) {
                    nSpst += target.n_spst;
                }
                const size_t nSensingLinks = m_sysConfig->isac_type == 1
                    ? m_targetChannelParams.monostaticRefPoints.size()
                    : m_targetChannelParams.bistaticLinks.size();
                m_previousTargetLinks.resize(nSensingLinks * nSpst);
                calculateAllTargetLinkParams();
                // Seed the other cluster buffer before the first continuous update.
                m_previousTargetLinks = m_targetChannelParams.targetLinks;
                // Option-2 adds at most one LOS/LOS path, R LOS/diffuse paths
                // in each direction, and R paired diffuse paths. Preallocated mode
                // uses the validated table bounds for LOS changes and new drops.
                constexpr size_t maxRays =
                    size_t{ClusterParams::MAX_CLUSTERS} * ClusterParams::MAX_RAYS;
                constexpr size_t maxCoupledPaths = 1 + 3 * maxRays;
                for (auto* links : {&m_targetChannelParams.targetLinks, &m_previousTargetLinks}) {
                    for (auto& link : *links) {
                        if (m_sysConfig->isac_allocation_mode == 1) {
                            link.coupled_paths.reserve(maxCoupledPaths);
                            for (auto* clusters : {&link.incident.clusters, &link.scattered.clusters}) {
                                clusters->cluster_delays_ns.reserve(ClusterParams::MAX_CLUSTERS);
                                clusters->cluster_powers.reserve(ClusterParams::MAX_CLUSTERS);
                                clusters->nlos_ray_coupling.reserve(maxRays);
                            }
                        }
                    }
                }
            }
            // Initial realization has no continuous seam transition to preserve.
            calClusterRay(false);
        } else {
            initializeLargeScaleGpuKernels();
            initializeSmallScaleGpuKernels();
            generateCRNGPU();
            // Generate RP clusters after CRN is ready (monostatic ISAC only)
            if (m_sysConfig->isac_type == 1) {
                generateRpClusters();
            }
            calLinkParamGPU(false);
            // Initial realization has no continuous seam transition to preserve.
            calClusterRayGPU(false);
        }
    } catch (...) {
        releaseOwnedMemory();
        throw;
    }

    // Construction consumed the initial full-state request. Keep the first
    // run governed by enable_per_tti_lsp unless reset(), an explicit location,
    // or a LOS override requests another complete realization.
    m_updatePLAndPenetrationLoss = false;
    m_updateAllLSPs = false;
}

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::refreshWrapAroundTopologyCache() {
    // This sidecar deliberately lives outside UtParam so the exported legacy
    // type keeps its established ABI. setup() is not a per-slot path.
    m_utWrappedThisRun.assign(m_topology.utParams.size(), uint8_t{});

    const bool wrap_needed =
        m_sysConfig != nullptr &&
        (m_sysConfig->enable_ue_mobility_wraparound == 1 ||
         m_sysConfig->enable_st_mobility_wraparound == 1);
    if (!wrap_needed) {
        m_wrapAroundTopologyValid = false;
        m_wrapAroundOrigin = Coordinate{};
        m_wrapAroundSiteLocations.clear();
        return;
    }

    validateWrapAroundTopology(
        m_topology.cellParams, m_sysConfig->getNumTiers(), m_topology.ISD);

    const auto central_site = std::find_if(
        m_topology.cellParams.begin(), m_topology.cellParams.end(),
        [](const CellParam& cell) { return cell.siteId == 0; });
    if (central_site == m_topology.cellParams.end()) {
        throw std::invalid_argument("Wrap-around topology has no central site (siteId 0)");
    }

    m_wrapAroundOrigin = central_site->loc;
    m_wrapAroundSiteLocations = getUniqueSiteLocations(m_topology.cellParams);

    // The UE/ST representative is kept in the original cluster's physical
    // service map (the union of the nominal site hexagons).  Do this once for
    // externally supplied initial coordinates as well as for coordinates
    // advanced later by run(), so an enabled model never starts outside its
    // advertised canonical domain.  This only changes the representative;
    // CPU/GPU link geometry still selects the nearest virtual site image.
    const uint32_t num_tiers = m_sysConfig->getNumTiers();
    if (m_sysConfig->enable_ue_mobility_wraparound == 1) {
        for (auto& ut : m_topology.utParams) {
            applyWrapAroundToUe(
                ut.loc, m_wrapAroundSiteLocations, m_wrapAroundOrigin, num_tiers,
                m_topology.ISD, true, nullptr);
        }
    }
    if (m_sysConfig->enable_st_mobility_wraparound == 1) {
        for (auto& st : m_topology.stParams) {
            applyWrapAroundToUe(
                st.loc, m_wrapAroundSiteLocations, m_wrapAroundOrigin, num_tiers,
                m_topology.ISD, true, nullptr);
        }
    }
    m_wrapAroundTopologyValid = true;
}

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::validateModelApplicability() const
{
    validateModelApplicability(m_topology.utParams);
}

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::validateModelApplicability(
    const std::vector<UtParam>& uts) const
{
    const bool strict = m_sysConfig->allow_model_extrapolation == 0;
    for (const auto& cell : m_topology.cellParams) {
        if (!std::isfinite(cell.loc.x) || !std::isfinite(cell.loc.y) ||
            !std::isfinite(cell.loc.z) || cell.loc.z <= 1.0f) {
            throw std::invalid_argument("Cell coordinates must be finite and height greater than 1 m");
        }
        if (strict && ((m_sysConfig->scenario == Scenario::RMa &&
                       (cell.loc.z < 10.0f || cell.loc.z > 150.0f)) ||
                      (m_sysConfig->scenario == Scenario::UMa && cell.loc.z != 25.0f) ||
                      (m_sysConfig->scenario == Scenario::UMi && cell.loc.z != 10.0f))) {
            throw std::invalid_argument("BS height is outside scenario model applicability; set allow_model_extrapolation=1 for an extrapolated deployment");
        }
    }
    for (const auto& ut : uts) {
        const bool aerial = ut.ue_type == UeType::AERIAL;
        if (!std::isfinite(ut.loc.x) || !std::isfinite(ut.loc.y) ||
            !std::isfinite(ut.loc.z) || ut.loc.z < 1.0f ||
            (aerial && (ut.loc.z < 1.5f || ut.loc.z > 300.0f || ut.outdoor_ind == 0)) ||
            !std::isfinite(ut.velocity[0]) || !std::isfinite(ut.velocity[1]) ||
            !std::isfinite(ut.velocity[2])) {
            throw std::invalid_argument("Invalid UT coordinates, aerial height, indoor status or velocity");
        }
        // UT mobility is horizontal in the modeled scenarios; a vertical
        // component is an extrapolation (Doppler still integrates it).
        if (strict && std::abs(ut.velocity[2]) >= 1e-6f) {
            throw std::invalid_argument("UT velocity must be horizontal; set allow_model_extrapolation=1 to extrapolate");
        }
        // Table 7.4.1-1: RMa permits 1 m <= h_UT; UMa/UMi start at 1.5 m.
        const float minHeight = !aerial && m_sysConfig->scenario == Scenario::RMa ? 1.0f : 1.5f;
        const float maxHeight = aerial ? 300.0f :
            m_sysConfig->scenario == Scenario::RMa ? 10.0f : 22.5f;
        if (strict && (ut.loc.z < minHeight || ut.loc.z > maxHeight)) {
            throw std::invalid_argument("UT height is outside scenario model applicability; set allow_model_extrapolation=1 to extrapolate");
        }
        for (const auto& cell : m_topology.cellParams) {
            const bool wrap = m_sysConfig->enable_ue_mobility_wraparound == 1;
            const auto virtualCell = getWrapAroundVirtualCell(cell, ut,
                wrap ? m_sysConfig->getNumTiers() : 0, m_topology.ISD, wrap);
            const double dx = static_cast<double>(virtualCell.loc.x) - ut.loc.x;
            const double dy = static_cast<double>(virtualCell.loc.y) - ut.loc.y;
            const double dz = static_cast<double>(virtualCell.loc.z) - ut.loc.z;
            const double distance = std::hypot(dx, dy);
            const float maxDistance = m_sysConfig->scenario == Scenario::RMa ? 10000.0f : 5000.0f;
            if (!std::isfinite(distance) || distance * distance + dz * dz <= 0.0) {
                throw std::invalid_argument("Cell and UT must have a finite, nonzero separation");
            }
            if (strict && (distance < 10.0 || distance > maxDistance)) {
                throw std::invalid_argument("Link distance is outside scenario model applicability; set allow_model_extrapolation=1 for distant cross-links");
            }
        }
    }
}

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::validateGeneratedLinkParams() const
{
    for (const auto& link : m_linkParams) {
        if (!std::isfinite(link.pathloss) || !std::isfinite(link.SF) ||
            !std::isfinite(link.K) || !std::isfinite(link.DS) || link.DS < 0.0f ||
            !std::isfinite(link.ASA) || !std::isfinite(link.ASD) ||
            !std::isfinite(link.ZSA) || !std::isfinite(link.ZSD) ||
            !std::isfinite(link.delta_tau) || link.delta_tau < 0.0f ||
            !std::isfinite(link.phi_LOS_AOD) || !std::isfinite(link.phi_LOS_AOA) ||
            !std::isfinite(link.theta_LOS_ZOD) || !std::isfinite(link.theta_LOS_ZOA)) {
            throw std::runtime_error("Channel model generated nonfinite or invalid link parameters");
        }
        if (m_sysConfig->allow_model_extrapolation == 0 &&
            m_sysConfig->scenario == Scenario::RMa && !link.losInd && link.d2d > 5000.0f) {
            throw std::invalid_argument("RMa NLOS distance exceeds 5 km; set allow_model_extrapolation=1 for distant cross-links");
        }
    }
}

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::run(const double refTime,
                                    const uint8_t continuous_fading,
                                    const std::vector<uint16_t>& activeCell,
                                    const std::vector<std::vector<uint16_t>>& activeUt,
                                    const std::vector<Coordinate>& utNewLoc,
                                    const std::vector<float3>& utNewVelocity,
                                    const std::vector<Tcomplex*>& cirCoePerCell,
                                    const std::vector<uint16_t*>& cirNormDelayPerCell,
                                    const std::vector<uint16_t*>& cirNTapsPerCell,
                                    const std::vector<Tcomplex*>& cfrScPerCell,
                                    const std::vector<Tcomplex*>& cfrPrbgPerCell)
{
    if (!std::isfinite(refTime) || refTime < 0.0) {
        throw std::invalid_argument("refTime must be finite and nonnegative seconds");
    }
    if (utNewVelocity.size() > m_topology.nUT) {
        throw std::invalid_argument("utNewVelocity must contain at most one velocity per UT");
    }
    for (const auto& velocity : utNewVelocity) {
        if (!std::isfinite(velocity.x) || !std::isfinite(velocity.y) ||
            !std::isfinite(velocity.z)) {
            throw std::invalid_argument("UT velocity must be finite");
        }
        if (m_sysConfig->allow_model_extrapolation == 0 && std::abs(velocity.z) >= 1e-6f) {
            throw std::invalid_argument("UT velocity must be horizontal; set allow_model_extrapolation=1 to extrapolate");
        }
    }
    for (const auto& location : utNewLoc) {
        if (!std::isfinite(location.x) || !std::isfinite(location.y) ||
            !std::isfinite(location.z) || location.z < 1.0f) {
            throw std::invalid_argument("UT locations must be finite with height of at least 1 m");
        }
    }
    if (!activeCell.empty() && !activeUt.empty() && activeCell.size() != activeUt.size()) {
        throw std::invalid_argument("activeCell and activeUt must contain the same number of cell entries");
    }
    if (activeCell.empty() && !activeUt.empty() && activeUt.size() != m_topology.nSector) {
        throw std::invalid_argument(
            "activeUt must contain one entry per sector when activeCell is omitted");
    }
    for (const uint16_t cid : activeCell) {
        if (cid >= m_topology.nSector) {
            throw std::invalid_argument(
                "activeCell contains out-of-range cell ID " + std::to_string(cid));
        }
    }
    for (const auto& selectedUts : activeUt) {
        for (const uint16_t uid : selectedUts) {
            if (uid >= m_topology.nUT) {
                throw std::invalid_argument(
                    "activeUt contains out-of-range UT ID " + std::to_string(uid));
            }
        }
    }
    // Explicit locations redraw LOS and every dependent realization globally.
    // Reject incomplete updates before changing time, positions, or channel state.
    if (!utNewLoc.empty() && utNewLoc.size() != m_topology.nUT) {
        throw std::invalid_argument("utNewLoc must contain exactly one location per UT");
    }
    for (std::size_t uid = 0; uid < utNewLoc.size(); ++uid) {
        if (m_topology.utParams[uid].outdoor_ind == 0) {
            m_spatialCrn->validateFloor(utNewLoc[uid].z);
        }
    }
    if (m_sysConfig->isac_type == 1 && m_simConfig->internal_memory_mode == 0) {
        // External-memory sensing writes a complete CIR for each selected cell.
        // Validate before publishing clocks, trajectories, or calibration state.
        const size_t selectedCellCount = activeCell.empty() ? m_topology.nSector : activeCell.size();
        for (size_t cell = 0; cell < selectedCellCount; ++cell) {
            if ((activeUt.empty() && m_topology.nUT == 0) ||
                (!activeUt.empty() && activeUt[cell].empty())) {
                continue;
            }
            if (cell >= cirCoePerCell.size() || cirCoePerCell[cell] == nullptr ||
                cell >= cirNormDelayPerCell.size() || cirNormDelayPerCell[cell] == nullptr ||
                cell >= cirNTapsPerCell.size() || cirNTapsPerCell[cell] == nullptr) {
                throw std::invalid_argument(
                    "Monostatic ISAC external-memory mode requires CIR coefficients, delays, "
                    "and tap counts for every selected cell with active UTs");
            }
        }
    }
    bool generatedMonostaticBackground = false;
    // Use previous refTime to compute mobility delta_t.
    // This prevents integrating mobility from time 0 on every run().
    double mobilityRefTime = refTime;
    if (m_hasPrevRefTime) {
        mobilityRefTime = m_prevRefTime;
        // Guard against non-monotonic time to avoid negative delta_t in mobility helpers.
        if (refTime < mobilityRefTime) {
            mobilityRefTime = refTime;
        }
    }
    // Proposal storage is allocated during construction. Validation failures
    // leave published clocks, UE state, seam flags and Doppler state untouched.
    std::copy(m_topology.utParams.begin(), m_topology.utParams.end(), m_proposedUtParams.begin());
    bool proposedLinkUpdate = m_updatePerTTILinkParams;
    bool proposedLosUpdate = m_updateLosState;
    const double previousRefTime = m_refTime;
    const double previousMobilityRefTime = m_prevRefTime;
    const bool previousHasRefTime = m_hasPrevRefTime;
    const auto previousGenerator = m_gen;
    const auto previousUniformDistribution = m_uniformDist;
    const auto previousNormalDistribution = m_normalDist;
    std::copy(m_losDopplerOrigin.begin(), m_losDopplerOrigin.end(), m_previousLosDopplerOrigin.begin());
    std::copy(m_linkParams.begin(), m_linkParams.end(), m_previousLinkParams.begin());
    for (std::size_t target = 0; target < m_topology.stParams.size(); ++target) {
        m_previousTargetLocations[target] = m_topology.stParams[target].loc;
    }
    // Reset per-UE wrap tracking every run() so a stale flag from an earlier
    // TTI never leaks into this one for a UE whose position isn't touched
    // below (e.g. wrap-around disabled, or excluded from a partial utNewLoc).
    std::fill(m_proposedUtWrappedThisRun.begin(), m_proposedUtWrappedThisRun.end(), uint8_t{});

    const bool ue_wrap_enabled =
        m_sysConfig != nullptr && m_sysConfig->enable_ue_mobility_wraparound == 1;
    const bool st_wrap_enabled =
        m_sysConfig != nullptr && m_sysConfig->enable_st_mobility_wraparound == 1;
    uint32_t wrap_num_tiers{};
    Coordinate wrap_origin{};
    if (ue_wrap_enabled || st_wrap_enabled) {
        // The topology (and therefore this validation) is immutable after
        // construction/setup(); refreshWrapAroundTopologyCache() already
        // validated it and cached the origin, so this per-slot path neither
        // re-validates nor re-allocates the site-location list.
        if (!m_wrapAroundTopologyValid) {
            throw std::logic_error("Wrap-around topology cache was not initialized");
        }
        wrap_num_tiers = m_sysConfig->getNumTiers();
        wrap_origin = m_wrapAroundOrigin;
    }

    // Update UT locations if provided
    if (!utNewLoc.empty()) {
        for (uint16_t uid = 0; uid < m_topology.nUT; ++uid) {
            if (uid < utNewLoc.size()) {
                m_proposedUtParams[uid].loc.x = utNewLoc[uid].x;
                m_proposedUtParams[uid].loc.y = utNewLoc[uid].y;
                m_proposedUtParams[uid].loc.z = utNewLoc[uid].z;
                if (ue_wrap_enabled) {
                    WrapAroundTransition transition{};
                    // Canonicalize the supplied coordinate through the lattice for
                    // correct virtual-site geometry, but deliberately do NOT set
                    // the per-UE wrapped_this_run sidecar: that flag preserves the
                    // previous PL/LSP/cluster-ray realization, which is only valid
                    // for a continuous trajectory sample crossing a seam (the
                    // utNewLoc-empty branch below). An explicit teleport already
                    // gets an independent LOS redraw just below; preserving its
                    // stale LSPs would leave
                    // the link's LOS state and its K/DS/angular-spread/cluster-ray
                    // state describing two different conditions.
                    applyWrapAroundToUe(
                        m_proposedUtParams[uid].loc, m_wrapAroundSiteLocations,
                        wrap_origin, wrap_num_tiers, m_topology.ISD, true, &transition);
#ifdef SHOW_TRAJECTORY
                    printf(
                        "SHOW_TRAJECTORY: external UE uid=%u unwrapped=(%.3f, %.3f, %.3f) "
                        "wrapped=(%.3f, %.3f, %.3f) lattice=(%d, %d)\n",
                        m_proposedUtParams[uid].uid,
                        transition.unwrapped_location.x, transition.unwrapped_location.y,
                        transition.unwrapped_location.z,
                        transition.wrapped_location.x, transition.wrapped_location.y,
                        transition.wrapped_location.z,
                        transition.lattice_a, transition.lattice_b);
#endif
                }
            }
        }
        proposedLinkUpdate = true;
        // An explicit utNewLoc teleport (e.g. REM grid points) is an independent
        // location, so the LOS/NLOS condition must be recomputed here. Without this
        // the indicator stays frozen at the initial UT placement and every teleported
        // point inherits that first condition (observed: 100% LOS across a REM map).
        // This applies even with wrap-around enabled: run() has no way to tell an
        // arbitrary caller-supplied coordinate apart from a genuine continuous
        // trajectory sample, so it cannot safely assume the seam-preserving behavior
        // that built-in mobility (the utNewLoc-empty branch below) uses instead.
        proposedLosUpdate = true;
    }

    // Update UT velocities if provided
    if (!utNewVelocity.empty()) {
        for (uint16_t uid = 0; uid < m_topology.nUT; ++uid) {
            if (uid < utNewVelocity.size()) {
                m_proposedUtParams[uid].velocity[0] = utNewVelocity[uid].x;
                m_proposedUtParams[uid].velocity[1] = utNewVelocity[uid].y;
                m_proposedUtParams[uid].velocity[2] = utNewVelocity[uid].z;

                // Horizontal velocity was validated before staging the update.

                // update UT antenna orientation to the angle of (x, y) in degrees
                const float orientation_deg = std::atan2(utNewVelocity[uid].y, utNewVelocity[uid].x) * 180.0f / M_PI;
                m_proposedUtParams[uid].antPanelOrientation[1] = orientation_deg;
            }
        }
    }

    // A supplied location or velocity sample is authoritative at refTime.
    // Preserve the established API contract: a velocity-only call updates
    // velocity/orientation without retroactively moving the UE across the
    // preceding interval. Built-in motion resumes on the next call with no
    // external UE updates. Doppler phase still integrates the previous velocity
    // up to refTime; callers requiring position/phase trajectory agreement at
    // that boundary must also supply the location sample.
    if (utNewLoc.empty() && utNewVelocity.empty()) {
        if (ue_wrap_enabled) {
            // Wrap-around enabled (only valid for 1, 7, or 19 sites). Uses
            // the cached, already-validated site locations/origin so this
            // per-slot path allocates nothing.
            updateAllUtLocationsWithWrapAroundPrecise(
                m_proposedUtParams,
                refTime,
                mobilityRefTime,  // reference time (previous run)
                m_wrapAroundSiteLocations,
                m_wrapAroundOrigin,
                m_topology.minBsUeDist2d,
                wrap_num_tiers,
                m_topology.ISD,
                true,            // enable wrap-around
                m_randSeed,      // seed for direction changes
                nullptr,         // aggregate result is not needed here
                m_proposedUtWrappedThisRun
            );
        } else {
            // No wrap-around
            updateAllUtLocationsPrecise(
                m_proposedUtParams,
                refTime,
                mobilityRefTime,  // reference time (previous run)
                m_topology.cellParams,
                m_topology.minBsUeDist2d,
                m_randSeed
            );
        }

        // Mobility changed positions; recompute link params
        proposedLinkUpdate = true;

    }

#ifdef SHOW_TRAJECTORY
    // SHOW_TRAJECTORY: UE positions/velocities after applying mobility updates
    printf("SHOW_TRAJECTORY: t=%.6f dt=%.6f UE locations (nUT=%u)\n",
           refTime, (refTime - mobilityRefTime), m_topology.nUT);
    for (uint32_t i = 0; i < m_proposedUtParams.size(); ++i) {
        const auto& ut = m_proposedUtParams[i];
        printf("  UE uid=%u loc=(%.3f, %.3f, %.3f) vel=(%.3f, %.3f, %.3f)\n",
               ut.uid,
               ut.loc.x, ut.loc.y, ut.loc.z,
               ut.velocity[0], ut.velocity[1], ut.velocity[2]);
    }
#endif

    for (const auto& ut : m_proposedUtParams) {
        if (ut.outdoor_ind == 0) { m_spatialCrn->validateFloor(ut.loc.z); }
    }
    validateModelApplicability(m_proposedUtParams);
    // Validate the complete prospective phase state before publishing any UE.
    const bool rewinding = m_hasPrevRefTime && refTime < m_prevRefTime;
    const bool newEpoch = !m_hasPrevRefTime || rewinding;
    if (rewinding) {
        // The retained location starts a new epoch: redraw its LOS distance
        // baseline together with the reset displacement and LOS origins.
        proposedLinkUpdate = true;
        proposedLosUpdate = true;
    }
    const double phaseDt = newEpoch ? refTime : refTime - m_prevRefTime;
    for (std::size_t uid = 0; uid < m_topology.utParams.size(); ++uid) {
        const auto& velocity = m_topology.utParams[uid].velocity;
        const auto previous = newEpoch ? double3{} : m_dopplerDisplacement[uid];
        const double3 next{
            previous.x + static_cast<double>(velocity[0]) * phaseDt,
            previous.y + static_cast<double>(velocity[1]) * phaseDt,
            previous.z + static_cast<double>(velocity[2]) * phaseDt};
        if (!std::isfinite(next.x) || !std::isfinite(next.y) || !std::isfinite(next.z)) {
            throw std::invalid_argument("UT motion exceeds finite Doppler displacement range");
        }
        m_proposedDopplerDisplacement[uid] = next;
    }
    // Retain row storage for rollback and selection comparison without a second
    // copy in updateActiveLinkInd. Reuse its capacity on subsequent runs; releasing
    // it after success would reintroduce an allocation on every run. A snapshot
    // allocation failure leaves the current selection and clocks unchanged.
    m_previousActiveLinkParams = m_activeLinkParams;
    const uint32_t rollbackMaxTaps = getEffectiveMaxTaps();
    bool selectionSaved = false;
    bool targetLinksReplaced = false;
    const auto previousTargetLinkCount = m_targetChannelParams.nTargetLinks;
    const auto previousTargetDropIndex = m_targetLinkParamsDropIndex;
    bool deviceRngSaved = false;
    try {
        // Old-velocity integration applies up to the proposed boundary. The
        // proposal buffers retain the old values until large-scale validation passes.
        m_dopplerDisplacement.swap(m_proposedDopplerDisplacement);
        if (newEpoch) {
            std::fill(m_losDopplerOrigin.begin(), m_losDopplerOrigin.end(), double3{});
        }
        m_prevRefTime = refTime;
        m_hasPrevRefTime = true;
        m_refTime = refTime;

        m_topology.utParams.swap(m_proposedUtParams);
        m_utWrappedThisRun.swap(m_proposedUtWrappedThisRun);
        m_updatePerTTILinkParams = proposedLinkUpdate;
        m_updateLosState = proposedLosUpdate;
        if (m_simConfig->cpu_only_mode == 0) {
            CHECK_CURESULT(cuMemcpyHtoDAsync(
                reinterpret_cast<CUdeviceptr>(m_d_dopplerDisplacement),
                m_dopplerDisplacement.data(),
                m_dopplerDisplacement.size() * sizeof(double3), m_strm));
            if (newEpoch) {
                CHECK_CURESULT(cuMemcpyHtoDAsync(
                    reinterpret_cast<CUdeviceptr>(m_d_losDopplerOrigin),
                    m_losDopplerOrigin.data(),
                    m_losDopplerOrigin.size() * sizeof(double3), m_strm));
            }
            CHECK_CURESULT(cuMemcpyHtoDAsync(
                reinterpret_cast<CUdeviceptr>(m_d_utParams),
                m_topology.utParams.data(),
                m_topology.utParams.size() * sizeof(UtParam), m_strm));
            CHECK_CURESULT(cuMemcpyHtoDAsync(
                reinterpret_cast<CUdeviceptr>(m_d_utWrappedThisRun),
                m_utWrappedThisRun.data(),
                m_utWrappedThisRun.size() * sizeof(uint8_t), m_strm));
        }

        // calculate number of links
        uint32_t nActiveLinks = 0;
        if (activeUt.empty()) {
            const uint32_t nSelectedCells = activeCell.empty()
                                                ? m_topology.nSector
                                                : static_cast<uint32_t>(activeCell.size());
            nActiveLinks = nSelectedCells * m_topology.nUT;
        }
        else {
            for (const auto& uts : activeUt) {
                nActiveLinks += uts.size();
            }
        }

        // Allocate only public port dimensions.  In external-memory mode the
        // caller supplies buffers sized for nAntPort, just as for any other CIR/CFR
        // output; the raw-pointer API has no capacity metadata to validate here.

        // Keep the published selection and output views so a rejected run can
        // restore them. Every one is rewritten below or in updateActiveLinkInd(),
        // so swapping moves them aside without allocating on the slot path.
        m_previousActiveCell.swap(m_activeCell);
        m_previousActiveUt.swap(m_activeUt);
        m_previousCirCoePerCell.swap(m_cirCoePerCell);
        m_previousCirNormDelayPerCell.swap(m_cirNormDelayPerCell);
        m_previousCirNtapsPerCell.swap(m_cirNtapsPerCell);
        m_previousFreqChanPrbgPerCell.swap(m_freqChanPrbgPerCell);
        m_previousFreqChanScPerCell.swap(m_freqChanScPerCell);
        selectionSaved = true;
        allocateDynamicGpuMem(nActiveLinks);

        // Set per-cell pointers based on internal memory mode
        // Mode 0: External CIR/CFR, Mode 1: Internal CIR/External CFR, Mode 2: Internal CIR/CFR
        if (m_simConfig->internal_memory_mode == 0) {
            // Mode 0: Use external memory for both CIR and CFR
            m_cirCoePerCell = cirCoePerCell;
            m_cirNormDelayPerCell = cirNormDelayPerCell;
            m_cirNtapsPerCell = cirNTapsPerCell;
            m_freqChanScPerCell = cfrScPerCell;
            m_freqChanPrbgPerCell = cfrPrbgPerCell;
        } else if (m_simConfig->internal_memory_mode == 1) {
            // Mode 1: Use internal CIR, external CFR
            // CIR pointers already set by allocateDynamicGpuMem
            // Set CFR pointers to external memory
            m_freqChanScPerCell = cfrScPerCell;
            m_freqChanPrbgPerCell = cfrPrbgPerCell;
#ifdef SLS_DEBUG_
            printf("DEBUG: Mode 1 - Set external CFR pointers:\n");
            printf("  m_freqChanScPerCell.size() = %zu\n", m_freqChanScPerCell.size());
            printf("  m_freqChanPrbgPerCell.size() = %zu\n", m_freqChanPrbgPerCell.size());
            for (size_t i = 0; i < std::min(m_freqChanScPerCell.size(), (size_t)3); i++) {
                printf("  m_freqChanScPerCell[%zu] = %p\n", i, (void*)m_freqChanScPerCell[i]);
            }
#endif
        } else if (m_simConfig->internal_memory_mode == 2) {
            // Mode 2: Use internal memory for both CIR and CFR
            // All pointers already set by allocateDynamicGpuMem
        }

        // Update active link indices based on active cells and UTs
        updateActiveLinkInd(activeCell, activeUt, m_previousActiveLinkParams);

        // A LOS redraw changes the parameter family used by every dependent LSP
        // and by cluster/ray generation. Preserve explicit full-state requests
        // while layering the periodic enable_per_tti_lsp policy on top of them.
        // Including these requests in needLinkUpdate also makes a LOS override
        // authoritative when the same call supplies only a new velocity.
        const bool forceAllLspUpdate = m_updateAllLSPs || m_updateLosState;
        const bool forcePathlossUpdate =
            m_updatePLAndPenetrationLoss || m_updateLosState;
        const bool needLinkUpdate =
            (!continuous_fading) || m_updatePerTTILinkParams ||
            forcePathlossUpdate || forceAllLspUpdate;

        // Prepare ISAC CIR config (populated only if ISAC is enabled)
        IsacCirConfig isacConfig{};

        // ============================================================
        // ISAC: Generate Target Channel link parameters
        // ============================================================
        if (m_sysConfig->isac_type > 0) {
            // ISAC channel combination currently requires CPU mode
            // GPU implementation is TODO
            if (m_simConfig->cpu_only_mode != 1) {
                throw std::runtime_error("ISAC channel model requires cpu_only_mode=1. "
                                         "GPU mode not yet supported for ISAC.");
            }
#ifdef SLS_DEBUG_
            printf("DEBUG: ISAC enabled (type=%d), generating target channel for %u STs\n",
                   m_sysConfig->isac_type, m_topology.nST);
#endif
            // ISAC reference points/links are initialized in constructor

            const bool targetPositionChanged =
                m_refTime > mobilityRefTime &&
                std::any_of(
                    m_topology.stParams.begin(), m_topology.stParams.end(),
                    [](const StParam& target) {
                        return target.velocity[0] != 0.0f || target.velocity[1] != 0.0f ||
                               target.velocity[2] != 0.0f;
                    });

            // Update target locations based on mobility
            updateAllTargetLocations(m_topology.stParams, m_refTime, mobilityRefTime);

            // Optional wrap-around for sensing targets (STs)
            if (st_wrap_enabled) {
                for (auto& st : m_topology.stParams) {
                    applyWrapAroundToUe(
                        st.loc, m_wrapAroundSiteLocations, wrap_origin, wrap_num_tiers,
                        m_topology.ISD, true, nullptr);
                }
            }

#ifdef SHOW_TRAJECTORY
            // SHOW_TRAJECTORY: ST positions after applying mobility updates
            printf("SHOW_TRAJECTORY: t=%.6f dt=%.6f ST locations (nST=%u)\n",
                   m_refTime, (m_refTime - mobilityRefTime), m_topology.nST);
            for (uint32_t i = 0; i < m_topology.stParams.size(); ++i) {
                const auto& st = m_topology.stParams[i];
                printf("  ST sid=%u loc=(%.3f, %.3f, %.3f) vel=(%.3f, %.3f, %.3f) n_spst=%u\n",
                       st.sid,
                       st.loc.x, st.loc.y, st.loc.z,
                       st.velocity[0], st.velocity[1], st.velocity[2],
                       st.n_spst);
            }
#endif

            // TR 38.901 Section 7.9.5.1 requires the Option-2 random NLOS-ray
            // coupling to remain unchanged within a simulation drop, even when
            // positions change. Do not key sensing-link regeneration from the
            // communication-link flag: built-in UE mobility and active-link
            // changes set that flag every TTI and would redraw the target clusters,
            // coupling, RCS, XPR, and phases for a stationary target. Moving
            // targets rebuild their geometry while retaining the compatible
            // Option-2 permutation; reset() starts a new drop.
            const bool needTargetLinkUpdate =
                !continuous_fading || m_updateTargetLinkParams ||
                m_targetChannelParams.targetLinks.empty() || targetPositionChanged;
            if (needTargetLinkUpdate) {
                const bool preserveNlosCoupling =
                    continuous_fading &&
                    m_targetLinkParamsDropIndex == m_crnDropIndex &&
                    !m_targetChannelParams.targetLinks.empty();
                calculateAllTargetLinkParams(preserveNlosCoupling);
                targetLinksReplaced = true;
                m_targetChannelParams.nTargetLinks = static_cast<uint32_t>(m_targetChannelParams.targetLinks.size());
                m_updateTargetLinkParams = false;
            }

#ifdef SLS_DEBUG_
            printf("DEBUG: Calculated %u target links\n", m_targetChannelParams.nTargetLinks);
#endif

            // Build ISAC CIR config on the fly
            uint32_t total_spst = 0;
            for (const auto& st : m_topology.stParams) {
                total_spst += st.n_spst;
            }
            isacConfig.n_spst_total = total_spst;
            isacConfig.n_st = m_topology.nST;
            isacConfig.is_monostatic = (m_sysConfig->isac_type == 1);
            isacConfig.isac_enabled = true;
            isacConfig.disable_background = (m_sysConfig->isac_disable_background == 1);
            isacConfig.disable_target = (m_sysConfig->isac_disable_target == 1);
            // Store background CIR dimensions and tap count
            // Monostatic uses configured sensing panels and three RP channels.
            // Bistatic uses communication-link dimensions and one background channel.
            if (m_sysConfig->isac_type == 1 && !m_targetChannelParams.monostaticRefPoints.empty()) {
                const auto& ref = m_targetChannelParams.monostaticRefPoints.front();
                isacConfig.bg_n_rx_ant = (*m_antPanelConfig)[ref.srx_ant_panel_idx].nAnt;
                isacConfig.bg_n_tx_ant = (*m_antPanelConfig)[ref.stx_ant_panel_idx].nAnt;
                // Monostatic background: 3 RPs × 24 = 72 taps stride, but per-component stays 24
                isacConfig.bg_stride = ISAC_NUM_REFERENCE_POINTS * ISAC_BG_MAX_TAPS;  // 72 for buffer stride
            } else {
                isacConfig.bg_n_rx_ant = m_cmnLinkParams.nUeAnt;
                isacConfig.bg_n_tx_ant = m_cmnLinkParams.nBsAnt;
                // bg_max_taps defaults to ISAC_BG_MAX_TAPS (24)
            }
            isacConfig.updateTotalMaxTaps();
        }

#ifdef SLS_DEBUG_
        // Debug: Print m_activeLinkParams after updateActiveLinkInd
        printf("DEBUG: m_activeLinkParams after updateActiveLinkInd:\n");
        printf("  m_activeLinkParams.size(): %zu\n", m_activeLinkParams.size());
        for (size_t i = 0; i < m_activeLinkParams.size() && i < 10; i++) {
            printf("  Link %zu: cid=%d, uid=%d, linkIdx=%u, lspReadIdx=%u\n", i,
                   m_activeLinkParams[i].cid, m_activeLinkParams[i].uid,
                   m_activeLinkParams[i].linkIdx, m_activeLinkParams[i].lspReadIdx);
        }
        printf("  nActiveLinks (from input): %u\n", nActiveLinks);
        printf("  Expected: nActiveLinks should equal m_activeLinkParams.size()\n");
#endif

        if (m_activeLinkParams.size() != nActiveLinks) {
            throw std::logic_error("Active link count does not match selected cells and UTs");
        }
        // Synchronize stream for all processing (GPU mode only)
        if (m_simConfig->cpu_only_mode == 0) {
            CHECK_CURESULT(cuStreamSynchronize(m_strm));
        }

        // calLinkParam[GPU]() clears m_updateLosState after using it.  Capture
        // whether this run is a normal continuous update first: only those runs
        // may preserve a wrapped UE's old small-scale realization at the seam.
        // A reset or LOS override starts a new large-scale state, so preserving
        // cluster/ray parameters from the old LOS state would be inconsistent.
        const bool preserve_wrapped_seam_state =
            continuous_fading != 0 && !m_updateLosState;

        // Regenerate large scale parameters if not in continuous fading mode or location changed
        if (needLinkUpdate) {
            // Periodic updates follow enable_per_tti_lsp. A pending reset,
            // explicit-location LOS redraw, or LOS override is stronger and must
            // regenerate path loss, every dependent LSP, and cluster/ray state
            // even in mode 0 or 1. A toroidal re-entry still forces a path-loss/
            // LSP refresh; an ordinary continuous re-entry preserves its prior
            // cluster/ray realization at the seam. Both seam decisions are scoped
            // to exactly the UE(s) that wrapped this run
            // (the per-UE wrapped_this_run sidecar, checked per-link inside
            // calLinkParam[GPU]()/calClusterRay[GPU]()) instead of suppressing
            // mode-2 updates for every other UE in the batch.
            m_updatePLAndPenetrationLoss =
                forcePathlossUpdate || m_sysConfig->enable_per_tti_lsp >= 1;
            m_updateAllLSPs =
                forceAllLspUpdate || m_sysConfig->enable_per_tti_lsp == 2;
            if (m_simConfig->cpu_only_mode == 1) {
                calLinkParam(preserve_wrapped_seam_state);
            } else {
                // Snapshot only the RNG extent indexed by large-scale generation.
                // The same stream orders this copy before the advancing kernel.
                CHECK_CURESULT(cuMemcpyDtoDAsync(
                    reinterpret_cast<CUdeviceptr>(m_d_previousLinkCurandStates),
                    reinterpret_cast<CUdeviceptr>(m_d_curandStates),
                    m_linkParamCurandStateCount * sizeof(SlsCurandState), m_strm));
                deviceRngSaved = true;
                calLinkParamGPU(preserve_wrapped_seam_state);
            }

            // update cluster ray parameters, only for enable_per_tti_lsp mode 2
            if (m_updateAllLSPs) {
                if (m_simConfig->cpu_only_mode == 1) {
                    calClusterRay(preserve_wrapped_seam_state);
                } else {
                    calClusterRayGPU(preserve_wrapped_seam_state);
                }
            }
        }

        // reset update flags
        m_updatePerTTILinkParams = false;
        m_updatePLAndPenetrationLoss = false;
        m_updateAllLSPs = false;

        // synchronize stream for all processing (GPU mode only)
        if (m_simConfig->cpu_only_mode == 0) {
            CHECK_CURESULT(cuStreamSynchronize(m_strm));
        }

        // Generate Channel Impulse Response (CIR) - Background Channel
        if (m_sysConfig->isac_type != 1) {
            if (m_simConfig->cpu_only_mode == 1) {
                generateCIR();
            } else {
                generateCIRGPU();
            }
        }
        // Synchronize stream for all processing (GPU mode only)
        if (m_simConfig->cpu_only_mode == 0) {
            CHECK_CURESULT(cuStreamSynchronize(m_strm));
        }




        // ISAC channel combination currently requires CPU mode
        if (m_sysConfig->isac_type > 0) {
            if (m_simConfig->cpu_only_mode != 1) {
                throw std::runtime_error("ISAC channel generation currently requires cpu_only_mode=1");
            }
            // Preflight and allocation succeeded. Invalidate the previous power
            // metadata only when rendering can start changing the sensing CIR.
            m_hasMonostaticBackgroundCirPower = false;
            m_monostaticBackgroundCirPower.fill(0.0);
            m_monostaticBackgroundRayPower.fill(0.0);
            m_monostaticBackgroundScalarRayPower.fill(0.0);
            // Generate target CIR and combine with background for each active link
            const float lambda_0 = 3e8f / m_simConfig->center_freq_hz;
            const float sampleRate = m_simConfig->sc_spacing_hz * m_simConfig->fft_size;

            // Get ISAC antenna panel configs
            uint32_t txAntIdx = (m_topology.cellParams.empty() ? 0 : m_topology.cellParams[0].antPanelIdx);
            uint32_t rxAntIdx = (m_topology.utParams.empty() ? 0 : m_topology.utParams[0].antPanelIdx);
            if (m_sysConfig->isac_type == 1 && !m_targetChannelParams.monostaticRefPoints.empty()) {
                const auto& ref = m_targetChannelParams.monostaticRefPoints.front();
                txAntIdx = ref.stx_ant_panel_idx;
                rxAntIdx = ref.srx_ant_panel_idx;
            }
            const AntPanelConfig& txCfg = (*m_antPanelConfig)[txAntIdx];
            const AntPanelConfig& rxCfg = (*m_antPanelConfig)[rxAntIdx];
            const uint32_t combTxAnt = txCfg.nAnt;
            const uint32_t combRxAnt = rxCfg.nAnt;

            // Generate monostatic background CIR (BS -> RPs) if monostatic mode
            if (m_sysConfig->isac_type == 1 && !m_targetChannelParams.monostaticRefPoints.empty()) {
                const auto& ref = m_targetChannelParams.monostaticRefPoints.front();

                // Build background params from reference point
                MonostaticBackgroundParams bgParams;
                bgParams.bs_id = ref.bs_id;
                bgParams.stx_srx_loc = ref.stx_loc;  // Same as srx_loc for monostatic
                bgParams.stx_srx_height = ref.stx_loc.z;
                bgParams.scenario = static_cast<Scenario>(m_sysConfig->scenario);

                // Copy the 3 reference points (they were generated in initializeMonostaticRefPoints)
                for (int i = 0; i < 3; ++i) {
                    bgParams.rps[i] = ref.background_rps[i];
                }

                generateMonostaticBackgroundCIR(
                    bgParams,
                    txCfg,
                    rxCfg,
                    m_simConfig->center_freq_hz,
                    lambda_0,
                    m_simConfig->n_snapshot_per_slot,
                    m_refTime,
                    sampleRate,
                    m_monostaticBackgroundCIR
                );
                generatedMonostaticBackground = true;
            }

            // Generate target CIR (all STs combined)
            generateTargetCIR(
                m_targetChannelParams.targetLinks,
                txCfg,
                rxCfg,
                m_simConfig->n_snapshot_per_slot,
                m_refTime,
                lambda_0,
                sampleRate,
                isacConfig,
                m_targetCIR
            );

            // Combine background and target CIR
            // Every selected output row represents the same sensing pair in the
            // supported single-cell monostatic mode.
            // For bistatic: use communication link CIR
            if (m_sysConfig->isac_type == 1 && m_monostaticBackgroundCIR.cirCoe != nullptr) {
                for (auto& link : m_activeLinkParams) {
                    if (link.cirCoe == nullptr || link.cirNormDelay == nullptr || link.cirNtaps == nullptr) {
                        throw std::runtime_error("Monostatic ISAC active link has no allocated CIR buffers");
                    }
                    combineBackgroundAndTargetCIR(
                        m_monostaticBackgroundCIR.cirCoe, m_monostaticBackgroundCIR.cirNormDelay,
                        m_monostaticBackgroundCIR.cirNtaps,
                        m_targetCIR.cirCoe, m_targetCIR.cirNormDelay, m_targetCIR.cirNtaps,
                        link.cirCoe, link.cirNormDelay, link.cirNtaps,
                        combRxAnt, combTxAnt, m_simConfig->n_snapshot_per_slot, isacConfig);
                }
            } else {
                // Bistatic or non-ISAC: combine per active link
                for (size_t activeLinkIdx = 0; activeLinkIdx < m_activeLinkParams.size(); ++activeLinkIdx) {
                    auto& activeLink = m_activeLinkParams[activeLinkIdx];
                    const size_t combinedCoeSize = static_cast<size_t>(m_simConfig->n_snapshot_per_slot) *
                                                   combRxAnt * combTxAnt * isacConfig.total_max_taps;
                    std::vector<cuComplex> combinedCirCoe(combinedCoeSize);
                    std::vector<uint16_t> combinedCirNormDelay(isacConfig.total_max_taps, 0);
                    uint16_t combinedCirNtaps = 0;
                    combineBackgroundAndTargetCIR(
                        activeLink.cirCoe, activeLink.cirNormDelay, activeLink.cirNtaps,
                        m_targetCIR.cirCoe, m_targetCIR.cirNormDelay, m_targetCIR.cirNtaps,
                        combinedCirCoe.data(), combinedCirNormDelay.data(), &combinedCirNtaps,
                        combRxAnt, combTxAnt,
                        m_simConfig->n_snapshot_per_slot,
                        isacConfig
                    );
                    std::memcpy(activeLink.cirCoe, combinedCirCoe.data(), combinedCoeSize * sizeof(cuComplex));
                    std::memcpy(activeLink.cirNormDelay, combinedCirNormDelay.data(),
                                static_cast<size_t>(isacConfig.total_max_taps) * sizeof(uint16_t));
                    activeLink.cirNtaps[0] = combinedCirNtaps;
                }
            }

#ifdef SLS_DEBUG_
            printf("DEBUG: Target channel generation and combination completed\n");
#endif
        }

        // Generate Channel Frequency Response (CFR) if run_mode > 0
        if (m_simConfig->run_mode > 0) {
#ifdef SLS_DEBUG_
            printf("DEBUG: About to call CFR generation, run_mode=%d\n", m_simConfig->run_mode);
#endif
            if (m_simConfig->cpu_only_mode == 1) {
                generateCFR();
            } else {
                generateCFRGPU();
            }
#ifdef SLS_DEBUG_
            printf("DEBUG: CFR generation completed\n");
#endif
        }

        // Process transmitted samples if required
        if (m_simConfig->tx_sig_in != nullptr) {
            processTxSamples();
        }
        // Synchronize stream for all processing (GPU mode only)
        if (m_simConfig->cpu_only_mode == 0) {
            CHECK_CURESULT(cuStreamSynchronize(m_strm));
        }

        // Copy data from internal contiguous storage to external per-cell arrays if needed
        if (m_simConfig->internal_memory_mode >= 1) {
            // If external per-cell arrays are provided, copy from internal contiguous storage
            const auto hasBuffer = [](const auto& buffers) {
                return std::any_of(
                    buffers.begin(), buffers.end(),
                    [](const auto* buffer) { return buffer != nullptr; });
            };
            if (hasBuffer(cirCoePerCell) || hasBuffer(cirNormDelayPerCell) ||
                hasBuffer(cirNTapsPerCell) || hasBuffer(cfrScPerCell) ||
                hasBuffer(cfrPrbgPerCell)) {

                copyContiguousToPerCell(m_activeCell, m_activeUt,
                    cirCoePerCell, cirNormDelayPerCell, cirNTapsPerCell,
                    cfrPrbgPerCell, cfrScPerCell);
            }
        }

        // Launch wrappers check cuLaunchKernel status; synchronization checks execution errors.
        if (m_simConfig->cpu_only_mode == 0) {
            CHECK_CURESULT(cuStreamSynchronize(m_strm));
        }
    } catch (...) {
        // Restore clocks, trajectory, selection and RNG after a rejected update.
        // Cluster buffers are regenerated on the next attempt.
        // LOS-dependent applicability (RMa NLOS beyond 5 km) is known only
        // after large-scale generation.
        m_topology.utParams.swap(m_proposedUtParams);
        m_utWrappedThisRun.swap(m_proposedUtWrappedThisRun);
        m_dopplerDisplacement.swap(m_proposedDopplerDisplacement);
        m_losDopplerOrigin.swap(m_previousLosDopplerOrigin);
        m_linkParams.swap(m_previousLinkParams);
        m_refTime = previousRefTime;
        m_prevRefTime = previousMobilityRefTime;
        m_hasPrevRefTime = previousHasRefTime;
        if (targetLinksReplaced) {
            m_targetChannelParams.targetLinks.swap(m_previousTargetLinks);
            m_targetChannelParams.nTargetLinks = previousTargetLinkCount;
            m_targetLinkParamsDropIndex = previousTargetDropIndex;
        }
        m_gen = previousGenerator;
        m_uniformDist = previousUniformDistribution;
        m_normalDist = previousNormalDistribution;
        for (std::size_t target = 0; target < m_topology.stParams.size(); ++target) {
            m_topology.stParams[target].loc = m_previousTargetLocations[target];
        }
        // Restore the active-link selection. Rebuild its views against the
        // current buffers, which allocateDynamicGpuMem may have reallocated.
        // Allocation never shrinks, so the earlier selection still fits. A
        // reallocation zeroes the internal tap counts, so after a rejected
        // growth the internal CIR reads as empty until the next run.
        if (selectionSaved) {
            m_cirCoePerCell.swap(m_previousCirCoePerCell);
            m_cirNormDelayPerCell.swap(m_previousCirNormDelayPerCell);
            m_cirNtapsPerCell.swap(m_previousCirNtapsPerCell);
            m_freqChanPrbgPerCell.swap(m_previousFreqChanPrbgPerCell);
            m_freqChanScPerCell.swap(m_previousFreqChanScPerCell);
            if (!previousHasRefTime) {
                // No run has been published yet. Expanding the empty selectors
                // would select every link, which the buffers may not hold.
                m_activeCell.clear();
                m_activeUt.clear();
                m_activeLinkParams.clear();
            } else {
                m_activeCell.swap(m_previousActiveCell);
                m_activeUt.swap(m_previousActiveUt);
                m_activeLinkParams.swap(m_previousActiveLinkParams);
                restoreActiveLinkViews(rollbackMaxTaps);
            }
        }
        m_updatePerTTILinkParams = true;
        m_updatePLAndPenetrationLoss = true;
        m_updateAllLSPs = true;
        m_updateLosState = true;
        m_updateTargetLinkParams = true;
        if (m_simConfig->cpu_only_mode == 0) {
            if (deviceRngSaved) {
                CHECK_CURESULT_NOEXCEPT(cuMemcpyDtoDAsync(
                    reinterpret_cast<CUdeviceptr>(m_d_curandStates),
                    reinterpret_cast<CUdeviceptr>(m_d_previousLinkCurandStates),
                    m_linkParamCurandStateCount * sizeof(SlsCurandState), m_strm));
            }
            CHECK_CURESULT_NOEXCEPT(cuStreamSynchronize(m_strm));
        }
        throw;
    }
    m_hasMonostaticBackgroundCirPower = generatedMonostaticBackground;
}


template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::reset()
{
    m_hasMonostaticBackgroundCirPower = false;
    m_monostaticBackgroundCirPower.fill(0.0);
    m_monostaticBackgroundRayPower.fill(0.0);
    m_monostaticBackgroundScalarRayPower.fill(0.0);
    // calculate common link parameters
    calCmnLinkParams();
    if (m_crnDropIndex == std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("CRN drop index exhausted");
    }
    ++m_crnDropIndex;
    // generate CRN
    if (m_simConfig->cpu_only_mode == 1) {
        generateCRN();
    } else {
        generateCRNGPU();
    }
    if (m_sysConfig->isac_type == 1) {
        for (auto& reference : m_targetChannelParams.monostaticRefPoints) {
            for (auto& rp : reference.background_rps) {
                rp.h_e = 0.0f;
            }
        }
        generateRpClusters();
    }
    m_reportedTargetCapacityApproximation = false;
    // set per TTI flag to true
    m_updatePerTTILinkParams = true;
    m_updateTargetLinkParams = true;
    m_updatePLAndPenetrationLoss = true;
    m_updateAllLSPs = true;
    m_updateLosState = true;  // Reset LOS state so it will be regenerated
    // those flags will be reset in run()
}

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::saveSlsChanToH5File(std::string_view filenameEnding)
{
    // Create HDF5 file with optional filename ending
    // Include random seed in filename for multi-drop analysis (e.g., _seed42)
    std::string outFilename = "slsChanData_" + std::to_string(m_topology.nSite) + "sites_" + 
                             std::to_string(m_topology.nUT) + "uts" + std::string(filenameEnding) + 
                             "_seed" + std::to_string(m_randSeed) + ".h5";
    hid_t slsH5File = H5Fcreate(outFilename.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    if (slsH5File < 0) {
        throw std::runtime_error("Failed to create HDF5 file: " + outFilename);
    }
    bool hdf5ExportFailed = false;

    const auto saveCalibrationDataset = [&](hid_t group, const char* name,
        hid_t type, hid_t space, const void* data) {
        const hid_t dataset = group >= 0 && space >= 0
            ? H5Dcreate2(group, name, type, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT)
            : static_cast<hid_t>(-1);
        bool failed = dataset < 0;
        if (!failed) {
            failed = H5Dwrite(dataset, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, data) < 0;
            failed = (H5Dclose(dataset) < 0) || failed;
        }
        if (failed) {
            hdf5ExportFailed = true;
            fprintf(stderr, "Failed to export HDF5 calibration dataset '%s' to: %s\n",
                    name, outFilename.c_str());
        }
    };

    // Files without this attribute use the legacy implicit v1 schema. Version
    // 2 identifies active-UT-sized per-cell datasets and corrected native
    // field widths. Version 3 makes ISAC delay dataset units explicit.
    // Version 4 records the public virtual-port count alongside physical nAnt.
    constexpr std::uint32_t hdf5FormatVersion = 4;
    hid_t versionDataspace = H5Screate(H5S_SCALAR);
    hid_t versionAttribute = H5Acreate2(
        slsH5File, "gpu3gppchan_format_version", H5T_NATIVE_UINT32,
        versionDataspace, H5P_DEFAULT, H5P_DEFAULT);
    H5Awrite(versionAttribute, H5T_NATIVE_UINT32, &hdf5FormatVersion);
    H5Aclose(versionAttribute);
    H5Sclose(versionDataspace);

    // Calculate total number of links
    const uint32_t nTotalLinks = m_topology.nSite * m_topology.nUT;

    const std::uint8_t h5_dump_level = (m_simConfig != nullptr) ? m_simConfig->h5_dump_level : 1;

    // Dump Link Parameters
    if (h5_dump_level >= 1 && !m_linkParams.empty() && m_linkParams.size() >= nTotalLinks) {
        // Create compound datatype for LinkParams
        hid_t linkParamsType = H5Tcreate(H5T_COMPOUND, sizeof(LinkParams));
        H5Tinsert(linkParamsType, "d2d", HOFFSET(LinkParams, d2d), H5T_NATIVE_FLOAT);
        H5Tinsert(linkParamsType, "d2d_in", HOFFSET(LinkParams, d2d_in), H5T_NATIVE_FLOAT);
        H5Tinsert(linkParamsType, "d2d_out", HOFFSET(LinkParams, d2d_out), H5T_NATIVE_FLOAT);
        H5Tinsert(linkParamsType, "d3d", HOFFSET(LinkParams, d3d), H5T_NATIVE_FLOAT);
        H5Tinsert(linkParamsType, "d3d_in", HOFFSET(LinkParams, d3d_in), H5T_NATIVE_FLOAT);
        H5Tinsert(linkParamsType, "phi_LOS_AOD", HOFFSET(LinkParams, phi_LOS_AOD), H5T_NATIVE_FLOAT);
        H5Tinsert(linkParamsType, "theta_LOS_ZOD", HOFFSET(LinkParams, theta_LOS_ZOD), H5T_NATIVE_FLOAT);
        H5Tinsert(linkParamsType, "phi_LOS_AOA", HOFFSET(LinkParams, phi_LOS_AOA), H5T_NATIVE_FLOAT);
        H5Tinsert(linkParamsType, "theta_LOS_ZOA", HOFFSET(LinkParams, theta_LOS_ZOA), H5T_NATIVE_FLOAT);
        H5Tinsert(linkParamsType, "losInd", HOFFSET(LinkParams, losInd), H5T_NATIVE_UINT8);
        H5Tinsert(linkParamsType, "pathloss", HOFFSET(LinkParams, pathloss), H5T_NATIVE_FLOAT);
        H5Tinsert(linkParamsType, "SF", HOFFSET(LinkParams, SF), H5T_NATIVE_FLOAT);
        H5Tinsert(linkParamsType, "K", HOFFSET(LinkParams, K), H5T_NATIVE_FLOAT);
        H5Tinsert(linkParamsType, "DS", HOFFSET(LinkParams, DS), H5T_NATIVE_FLOAT);
        H5Tinsert(linkParamsType, "ASD", HOFFSET(LinkParams, ASD), H5T_NATIVE_FLOAT);
        H5Tinsert(linkParamsType, "ASA", HOFFSET(LinkParams, ASA), H5T_NATIVE_FLOAT);
        H5Tinsert(linkParamsType, "mu_lgZSD", HOFFSET(LinkParams, mu_lgZSD), H5T_NATIVE_FLOAT);
        H5Tinsert(linkParamsType, "sigma_lgZSD", HOFFSET(LinkParams, sigma_lgZSD), H5T_NATIVE_FLOAT);
        H5Tinsert(linkParamsType, "mu_offset_ZOD", HOFFSET(LinkParams, mu_offset_ZOD), H5T_NATIVE_FLOAT);
        H5Tinsert(linkParamsType, "ZSD", HOFFSET(LinkParams, ZSD), H5T_NATIVE_FLOAT);
        H5Tinsert(linkParamsType, "ZSA", HOFFSET(LinkParams, ZSA), H5T_NATIVE_FLOAT);

        // Create dataspace and dataset for link parameters
        hsize_t linkDims[1] = {nTotalLinks};
        hid_t linkDataspace = H5Screate_simple(1, linkDims, nullptr);
        hid_t linkDataset = H5Dcreate2(slsH5File, "linkParams", linkParamsType, linkDataspace,
                                      H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        
        // Write link parameters data
        H5Dwrite(linkDataset, linkParamsType, H5S_ALL, H5S_ALL, H5P_DEFAULT, m_linkParams.data());
        
        // Cleanup
        H5Dclose(linkDataset);
        H5Sclose(linkDataspace);
        H5Tclose(linkParamsType);
    }

    // Dump Cluster Parameters
    if (h5_dump_level >= 1 && !m_clusterParams.empty() && m_clusterParams.size() >= nTotalLinks) {
        // Create compound datatype for ClusterParams
        hid_t clusterParamsType = H5Tcreate(H5T_COMPOUND, sizeof(ClusterParams));
        H5Tinsert(clusterParamsType, "nCluster", HOFFSET(ClusterParams, nCluster), H5T_NATIVE_UINT16);
        H5Tinsert(clusterParamsType, "nRayPerCluster", HOFFSET(ClusterParams, nRayPerCluster), H5T_NATIVE_UINT16);
        
        // Add arrays - note: for arrays we need to create array types
        hsize_t maxClustersDim[1] = {ClusterParams::MAX_CLUSTERS};
        hsize_t strongest2ClustersDim[1] = {2};
        hsize_t maxRaysClustersDim[1] = {ClusterParams::MAX_CLUSTERS * ClusterParams::MAX_RAYS};
        hsize_t randomPhasesDim[1] = {ClusterParams::MAX_SECTORS * ClusterParams::MAX_CLUSTERS * ClusterParams::MAX_RAYS * 4};
        
        hid_t floatArrayType = H5Tarray_create2(H5T_NATIVE_FLOAT, 1, maxClustersDim);
        hid_t uint16ArrayType = H5Tarray_create2(H5T_NATIVE_UINT16, 1, strongest2ClustersDim);
        hid_t floatRaysArrayType = H5Tarray_create2(H5T_NATIVE_FLOAT, 1, maxRaysClustersDim);
        hid_t floatPhasesArrayType = H5Tarray_create2(H5T_NATIVE_FLOAT, 1, randomPhasesDim);
        
        H5Tinsert(clusterParamsType, "delays", HOFFSET(ClusterParams, delays), floatArrayType);
        H5Tinsert(clusterParamsType, "powers", HOFFSET(ClusterParams, powers), floatArrayType);
        H5Tinsert(clusterParamsType, "strongest2clustersIdx", HOFFSET(ClusterParams, strongest2clustersIdx), uint16ArrayType);
        H5Tinsert(clusterParamsType, "phi_n_AoA", HOFFSET(ClusterParams, phi_n_AoA), floatArrayType);
        H5Tinsert(clusterParamsType, "phi_n_AoD", HOFFSET(ClusterParams, phi_n_AoD), floatArrayType);
        H5Tinsert(clusterParamsType, "theta_n_ZOD", HOFFSET(ClusterParams, theta_n_ZOD), floatArrayType);
        H5Tinsert(clusterParamsType, "theta_n_ZOA", HOFFSET(ClusterParams, theta_n_ZOA), floatArrayType);
        H5Tinsert(clusterParamsType, "xpr", HOFFSET(ClusterParams, xpr), floatRaysArrayType);
        H5Tinsert(clusterParamsType, "randomPhases", HOFFSET(ClusterParams, randomPhases), floatPhasesArrayType);
        H5Tinsert(clusterParamsType, "phi_n_m_AoA", HOFFSET(ClusterParams, phi_n_m_AoA), floatRaysArrayType);
        H5Tinsert(clusterParamsType, "phi_n_m_AoD", HOFFSET(ClusterParams, phi_n_m_AoD), floatRaysArrayType);
        H5Tinsert(clusterParamsType, "theta_n_m_ZOD", HOFFSET(ClusterParams, theta_n_m_ZOD), floatRaysArrayType);
        H5Tinsert(clusterParamsType, "theta_n_m_ZOA", HOFFSET(ClusterParams, theta_n_m_ZOA), floatRaysArrayType);

        // Create dataspace and dataset for cluster parameters
        hsize_t clusterDims[1] = {nTotalLinks};
        hid_t clusterDataspace = H5Screate_simple(1, clusterDims, nullptr);
        hid_t clusterDataset = H5Dcreate2(slsH5File, "clusterParams", clusterParamsType, clusterDataspace,
                                         H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        
        // Write cluster parameters data
        H5Dwrite(clusterDataset, clusterParamsType, H5S_ALL, H5S_ALL, H5P_DEFAULT, m_clusterParams.data());
        
        // Cleanup array types
        H5Tclose(floatArrayType);
        H5Tclose(uint16ArrayType);
        H5Tclose(floatRaysArrayType);
        H5Tclose(floatPhasesArrayType);
        
        // Cleanup dataset
        H5Dclose(clusterDataset);
        H5Sclose(clusterDataspace);
        H5Tclose(clusterParamsType);
    }

    // dump active link parameters
#ifdef SLS_DEBUG_
    printf("DEBUG: m_activeLinkParams.size() = %zu\n", m_activeLinkParams.size());
#endif
    if (h5_dump_level >= 1 && !m_activeLinkParams.empty()) {
        // Create compound datatype for activeLink
        hid_t activeLinkType = H5Tcreate(H5T_COMPOUND, sizeof(activeLink<Tcomplex>));
        H5Tinsert(activeLinkType, "cid", HOFFSET(activeLink<Tcomplex>, cid), H5T_NATIVE_UINT16);
        H5Tinsert(activeLinkType, "uid", HOFFSET(activeLink<Tcomplex>, uid), H5T_NATIVE_UINT16);
        H5Tinsert(activeLinkType, "linkIdx", HOFFSET(activeLink<Tcomplex>, linkIdx), H5T_NATIVE_UINT32);
        H5Tinsert(activeLinkType, "lspReadIdx", HOFFSET(activeLink<Tcomplex>, lspReadIdx), H5T_NATIVE_UINT32);

        // Create dataspace and dataset for active link parameters
        hsize_t activeLinkDims[1] = {m_activeLinkParams.size()};
        hid_t activeLinkDataspace = H5Screate_simple(1, activeLinkDims, nullptr);
        hid_t activeLinkDataset = H5Dcreate2(slsH5File, "activeLinkParams", activeLinkType, activeLinkDataspace,
                                           H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        
        // Write active link parameters data
        H5Dwrite(activeLinkDataset, activeLinkType, H5S_ALL, H5S_ALL, H5P_DEFAULT, m_activeLinkParams.data());
        
        // Cleanup
        H5Dclose(activeLinkDataset);
        H5Sclose(activeLinkDataspace);
        H5Tclose(activeLinkType);
    }

    const auto selectedCellId = [this](size_t selectionIndex) -> uint32_t {
        return selectionIndex < m_activeCell.size()
                   ? static_cast<uint32_t>(m_activeCell[selectionIndex])
                   : static_cast<uint32_t>(selectionIndex);
    };
    const auto hasPopulatedBuffer = [](const auto& buffers) {
        return std::any_of(
            buffers.begin(), buffers.end(),
            [](const auto* buffer) { return buffer != nullptr; });
    };

    // dump CIR per cell
#ifdef SLS_DEBUG_
    printf("DEBUG: m_cirCoePerCell.size() = %zu\n", m_cirCoePerCell.size());
#endif
    if (hasPopulatedBuffer(m_cirCoePerCell)) {
        const uint32_t nCells = static_cast<uint32_t>(m_cirCoePerCell.size());
        const uint32_t nUtsPerCell = m_topology.nUT;
        const uint32_t nSnapshots = m_simConfig->n_snapshot_per_slot;

        // Virtualized channels expose port dimensions.  Otherwise preserve the
        // ISAC-effective physical dimensions used by legacy H5 dumps.
        uint32_t dumpTxAnt = antennaVirtualizationEnabled()
                                 ? getNBsAnt()
                                 : getEffectiveNBsAnt();
        uint32_t dumpRxAnt = antennaVirtualizationEnabled()
                                 ? getNUeAnt()
                                 : getEffectiveNUeAnt();
        const uint32_t dumpMaxTaps = (m_lastAllocatedMaxTaps > 0) ? m_lastAllocatedMaxTaps : static_cast<uint32_t>(N_MAX_TAPS);
        const uint32_t nCirCoeff = dumpRxAnt * dumpTxAnt * dumpMaxTaps;
        
        // Create groups for CIR data
        hid_t cirGroup = H5Gcreate2(slsH5File, "cirPerCell", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        
        // Dump CIR coefficients per cell
        for (uint32_t cellIdx = 0; cellIdx < nCells; ++cellIdx) {
            if (m_cirCoePerCell[cellIdx] != nullptr) {
                const uint32_t cellId = selectedCellId(cellIdx);
                const uint32_t nActiveUt = cellIdx < m_activeUt.size()
                                               ? static_cast<uint32_t>(m_activeUt[cellIdx].size())
                                               : nUtsPerCell;
                if (nActiveUt == 0) {
                    continue;
                }

                // Create dataset name
                std::string datasetName = "cirCoe_cell" + std::to_string(cellId);
                
                // Create dataspace as a 5D tensor to match Python API:
                // [nActiveUtForThisCell, n_snapshot_per_slot, nUtAnt, nBsAnt, nTaps]
                // Note: underlying memory layout is unchanged (still contiguous), only dataset shape differs.
                hsize_t cirDims[5] = {nActiveUt, nSnapshots, dumpRxAnt, dumpTxAnt, dumpMaxTaps};
                hid_t cirDataspace = H5Screate_simple(5, cirDims, nullptr);
                
                // Create complex datatype
                hid_t complexType = H5Tcreate(H5T_COMPOUND, sizeof(Tcomplex));
                H5Tinsert(complexType, "real", 0, H5T_NATIVE_FLOAT);
                H5Tinsert(complexType, "imag", sizeof(float), H5T_NATIVE_FLOAT);
                
                // Create dataset
                hid_t cirDataset = H5Dcreate2(cirGroup, datasetName.c_str(), complexType, cirDataspace,
                                            H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
                
                // Copy data from GPU to host if needed, or use CPU pointer directly
                Tcomplex* dataPtr = nullptr;
                std::vector<Tcomplex> hostData;
                
                    if (m_simConfig->cpu_only_mode == 0) {
                        // GPU memory - copy to host (include all snapshots)
                        hostData.resize(static_cast<size_t>(nActiveUt) * nSnapshots * nCirCoeff);
                        CHECK_CUDAERROR(cudaMemcpy(hostData.data(), m_cirCoePerCell[cellIdx], 
                                                   static_cast<size_t>(nActiveUt) * nSnapshots * nCirCoeff * sizeof(Tcomplex), 
                                                   cudaMemcpyDeviceToHost));
                        dataPtr = hostData.data();
                    } else {
                        // CPU memory - use pointer directly
                        dataPtr = m_cirCoePerCell[cellIdx];
                    }
                
                // Write data
                H5Dwrite(cirDataset, complexType, H5S_ALL, H5S_ALL, H5P_DEFAULT, dataPtr);
                
                // Cleanup
                H5Dclose(cirDataset);
                H5Sclose(cirDataspace);
                H5Tclose(complexType);
                
                // Write UE-to-row mapping for this cell
                // This allows the analysis script to know which row corresponds to which UE
                if (cellIdx < m_activeUt.size() && !m_activeUt[cellIdx].empty()) {
                    const std::string mappingName = "ue_mapping_cell" + std::to_string(cellId);
                    
                    // Create dataspace for UE mapping (1D array)
                    const hsize_t mappingDims[1] = {m_activeUt[cellIdx].size()};
                    const hid_t mappingDataspace = H5Screate_simple(1, mappingDims, nullptr);
                    
                    // Create dataset for UE mapping
                    const hid_t mappingDataset = H5Dcreate2(cirGroup, mappingName.c_str(), H5T_NATIVE_UINT16,
                                                            mappingDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
                    
                    // Write UE mapping
                    H5Dwrite(mappingDataset, H5T_NATIVE_UINT16, H5S_ALL, H5S_ALL, H5P_DEFAULT, m_activeUt[cellIdx].data());
                    
                    // Cleanup
                    H5Dclose(mappingDataset);
                    H5Sclose(mappingDataspace);
                }
            }
        }
        
        // Dump CIR normalized delays per cell
        if (hasPopulatedBuffer(m_cirNormDelayPerCell)) {
            for (uint32_t cellIdx = 0; cellIdx < nCells; ++cellIdx) {
                if (m_cirNormDelayPerCell[cellIdx] != nullptr) {
                    const uint32_t cellId = selectedCellId(cellIdx);
                    const uint32_t nActiveUt = cellIdx < m_activeUt.size()
                                                   ? static_cast<uint32_t>(m_activeUt[cellIdx].size())
                                                   : nUtsPerCell;
                    if (nActiveUt == 0) {
                        continue;
                    }
                    std::string datasetName = "cirNormDelay_cell" + std::to_string(cellId);
                    
                    hsize_t delayDims[2] = {nActiveUt, dumpMaxTaps};
                    hid_t delayDataspace = H5Screate_simple(2, delayDims, nullptr);
                    hid_t delayDataset = H5Dcreate2(cirGroup, datasetName.c_str(), H5T_NATIVE_UINT16, delayDataspace,
                                                  H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
                    
                    // Copy data from GPU to host if needed, or use CPU pointer directly
                    uint16_t* delayPtr = nullptr;
                    std::vector<uint16_t> hostDelayData;
                    
                    if (m_simConfig->cpu_only_mode == 0) {
                        // GPU memory - copy to host
                        hostDelayData.resize(static_cast<size_t>(nActiveUt) * dumpMaxTaps);
                        CHECK_CUDAERROR(cudaMemcpy(hostDelayData.data(), m_cirNormDelayPerCell[cellIdx], 
                                                   static_cast<size_t>(nActiveUt) * dumpMaxTaps * sizeof(uint16_t), 
                                                   cudaMemcpyDeviceToHost));
                        delayPtr = hostDelayData.data();
                    } else {
                        // CPU memory - use pointer directly
                        delayPtr = m_cirNormDelayPerCell[cellIdx];
                    }
                    
                    H5Dwrite(delayDataset, H5T_NATIVE_UINT16, H5S_ALL, H5S_ALL, H5P_DEFAULT, delayPtr);
                    
                    H5Dclose(delayDataset);
                    H5Sclose(delayDataspace);
                }
            }
        }
        
        // Dump CIR number of taps per cell
        if (hasPopulatedBuffer(m_cirNtapsPerCell)) {
            for (uint32_t cellIdx = 0; cellIdx < nCells; ++cellIdx) {
                if (m_cirNtapsPerCell[cellIdx] != nullptr) {
                    const uint32_t cellId = selectedCellId(cellIdx);
                    const uint32_t nActiveUt = cellIdx < m_activeUt.size()
                                                   ? static_cast<uint32_t>(m_activeUt[cellIdx].size())
                                                   : nUtsPerCell;
                    if (nActiveUt == 0) {
                        continue;
                    }
                    std::string datasetName = "cirNtaps_cell" + std::to_string(cellId);
                    
                    hsize_t ntapsDims[1] = {nActiveUt};
                    hid_t ntapsDataspace = H5Screate_simple(1, ntapsDims, nullptr);
                    hid_t ntapsDataset = H5Dcreate2(cirGroup, datasetName.c_str(), H5T_NATIVE_UINT16, ntapsDataspace,
                                                  H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
                    
                    // Copy data from GPU to host if needed, or use CPU pointer directly
                    uint16_t* ntapsPtr = nullptr;
                    std::vector<uint16_t> hostNtapsData;
                    
                    if (m_simConfig->cpu_only_mode == 0) {
                        // GPU memory - copy to host
                        hostNtapsData.resize(nActiveUt);
                        CHECK_CUDAERROR(cudaMemcpy(hostNtapsData.data(), m_cirNtapsPerCell[cellIdx], 
                                                   nActiveUt * sizeof(uint16_t), 
                                                   cudaMemcpyDeviceToHost));
                        ntapsPtr = hostNtapsData.data();
                    } else {
                        // CPU memory - use pointer directly
                        ntapsPtr = m_cirNtapsPerCell[cellIdx];
                    }
                    
                    H5Dwrite(ntapsDataset, H5T_NATIVE_UINT16, H5S_ALL, H5S_ALL, H5P_DEFAULT, ntapsPtr);
                    
                    H5Dclose(ntapsDataset);
                    H5Sclose(ntapsDataspace);
                }
            }
        }
        
        H5Gclose(cirGroup);
    }

    // dump CFR on PRBG per cell
#ifdef SLS_DEBUG_
    printf("DEBUG: m_freqChanPrbgPerCell.size() = %zu\n", m_freqChanPrbgPerCell.size());
#endif
    if (hasPopulatedBuffer(m_freqChanPrbgPerCell)) {
        const uint32_t nCells = static_cast<uint32_t>(m_freqChanPrbgPerCell.size());
        const uint32_t nUtsPerCell = m_topology.nUT;
        const uint32_t nSnapshots = m_simConfig->n_snapshot_per_slot;
        const uint32_t outputUeAnt = antennaVirtualizationEnabled()
                                         ? getNUeAnt()
                                         : getEffectiveNUeAnt();
        const uint32_t outputBsAnt = antennaVirtualizationEnabled()
                                         ? getNBsAnt()
                                         : getEffectiveNBsAnt();
        const uint32_t nPrbgCoeff = outputUeAnt * outputBsAnt * m_simConfig->n_prbg;
        
        // Create group for CFR PRBG data
        hid_t cfrPrbgGroup = H5Gcreate2(slsH5File, "cfrPrbgPerCell", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        
        for (uint32_t cellIdx = 0; cellIdx < nCells; ++cellIdx) {
            if (m_freqChanPrbgPerCell[cellIdx] != nullptr) {
                const uint32_t cellId = selectedCellId(cellIdx);
                const uint32_t nActiveUt = cellIdx < m_activeUt.size()
                                               ? static_cast<uint32_t>(m_activeUt[cellIdx].size())
                                               : nUtsPerCell;
                if (nActiveUt == 0) {
                    continue;
                }
                std::string datasetName = "cfrPrbg_cell" + std::to_string(cellId);
                
                hsize_t cfrDims[3] = {nActiveUt, nSnapshots, nPrbgCoeff};
                hid_t cfrDataspace = H5Screate_simple(3, cfrDims, nullptr);
                
                // Create complex datatype
                hid_t complexType = H5Tcreate(H5T_COMPOUND, sizeof(Tcomplex));
                H5Tinsert(complexType, "real", 0, H5T_NATIVE_FLOAT);
                H5Tinsert(complexType, "imag", sizeof(float), H5T_NATIVE_FLOAT);
                
                hid_t cfrDataset = H5Dcreate2(cfrPrbgGroup, datasetName.c_str(), complexType, cfrDataspace,
                                            H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
                
                // Copy data from GPU to host if needed, or use CPU pointer directly
                Tcomplex* cfrPtr = nullptr;
                std::vector<Tcomplex> hostCfrData;
                
                if (m_simConfig->cpu_only_mode == 0) {
                    // GPU memory - copy to host (include all snapshots)
                    hostCfrData.resize(static_cast<size_t>(nActiveUt) * nSnapshots * nPrbgCoeff);
                    CHECK_CUDAERROR(cudaMemcpy(hostCfrData.data(), m_freqChanPrbgPerCell[cellIdx], 
                                               static_cast<size_t>(nActiveUt) * nSnapshots * nPrbgCoeff * sizeof(Tcomplex),
                                               cudaMemcpyDeviceToHost));
                    cfrPtr = hostCfrData.data();
                } else {
                    // CPU memory - use pointer directly
                    cfrPtr = m_freqChanPrbgPerCell[cellIdx];
                }
                
                H5Dwrite(cfrDataset, complexType, H5S_ALL, H5S_ALL, H5P_DEFAULT, cfrPtr);
                
                H5Dclose(cfrDataset);
                H5Sclose(cfrDataspace);
                H5Tclose(complexType);
            }
        }
        
        H5Gclose(cfrPrbgGroup);
    }

    // dump CFR on SC per cell
#ifdef SLS_DEBUG_
    printf("DEBUG: m_freqChanScPerCell.size() = %zu\n", m_freqChanScPerCell.size());
#endif
    if (hasPopulatedBuffer(m_freqChanScPerCell)) {
        const uint32_t nCells = static_cast<uint32_t>(m_freqChanScPerCell.size());
        const uint32_t nUtsPerCell = m_topology.nUT;
        const uint32_t nSnapshots = m_simConfig->n_snapshot_per_slot;
        const uint32_t outputUeAnt = antennaVirtualizationEnabled()
                                         ? getNUeAnt()
                                         : getEffectiveNUeAnt();
        const uint32_t outputBsAnt = antennaVirtualizationEnabled()
                                         ? getNBsAnt()
                                         : getEffectiveNBsAnt();
        uint32_t nScCoeff{};
        
        // Determine number of subcarriers based on run mode
        switch (m_simConfig->run_mode) {
            case 2:
            case 3:
                nScCoeff = outputUeAnt * outputBsAnt * m_simConfig->n_prb * 12; // PRBs * 12 SCs
                break;
            case 4:
                nScCoeff = outputUeAnt * outputBsAnt * m_simConfig->fft_size; // FFT size
                break;
            default:
                nScCoeff = 0;
                break;
        }
        
        if (nScCoeff > 0) {
            // Create group for CFR SC data
            hid_t cfrScGroup = H5Gcreate2(slsH5File, "cfrScPerCell", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            
            for (uint32_t cellIdx = 0; cellIdx < nCells; ++cellIdx) {
                if (m_freqChanScPerCell[cellIdx] != nullptr) {
                    const uint32_t cellId = selectedCellId(cellIdx);
                    const uint32_t nActiveUt = cellIdx < m_activeUt.size()
                                                   ? static_cast<uint32_t>(m_activeUt[cellIdx].size())
                                                   : nUtsPerCell;
                    if (nActiveUt == 0) {
                        continue;
                    }
                    std::string datasetName = "cfrSc_cell" + std::to_string(cellId);
                    
                    hsize_t cfrDims[3] = {nActiveUt, nSnapshots, nScCoeff};
                    hid_t cfrDataspace = H5Screate_simple(3, cfrDims, nullptr);
                    
                    // Create complex datatype
                    hid_t complexType = H5Tcreate(H5T_COMPOUND, sizeof(Tcomplex));
                    H5Tinsert(complexType, "real", 0, H5T_NATIVE_FLOAT);
                    H5Tinsert(complexType, "imag", sizeof(float), H5T_NATIVE_FLOAT);
                    
                    hid_t cfrDataset = H5Dcreate2(cfrScGroup, datasetName.c_str(), complexType, cfrDataspace,
                                                H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
                    
                    // Copy data from GPU to host if needed, or use CPU pointer directly
                    Tcomplex* cfrScPtr = nullptr;
                    std::vector<Tcomplex> hostCfrData;
                    
                    if (m_simConfig->cpu_only_mode == 0) {
                        // GPU memory - copy to host (include all snapshots)
                        hostCfrData.resize(static_cast<size_t>(nActiveUt) * nSnapshots * nScCoeff);
                        CHECK_CUDAERROR(cudaMemcpy(hostCfrData.data(), m_freqChanScPerCell[cellIdx], 
                                                   static_cast<size_t>(nActiveUt) * nSnapshots * nScCoeff * sizeof(Tcomplex),
                                                   cudaMemcpyDeviceToHost));
                        cfrScPtr = hostCfrData.data();
                    } else {
                        // CPU memory - use pointer directly
                        cfrScPtr = m_freqChanScPerCell[cellIdx];
                    }
                    
                    H5Dwrite(cfrDataset, complexType, H5S_ALL, H5S_ALL, H5P_DEFAULT, cfrScPtr);
                    
                    H5Dclose(cfrDataset);
                    H5Sclose(cfrDataspace);
                    H5Tclose(complexType);
                }
            }
            
            H5Gclose(cfrScGroup);
        }
    }

    // dump basic configuration metadata (always available)
    {
        hid_t configGroup = H5Gcreate2(slsH5File, "configurationMetadata", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        hid_t scalarSpace = H5Screate(H5S_SCALAR);
        
        // Common link parameters (always available)
        hid_t linkGroup = H5Gcreate2(configGroup, "linkParams", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        
        hid_t nUeAntDataset = H5Dcreate2(linkGroup, "nUeAnt", H5T_NATIVE_UINT16, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(nUeAntDataset, H5T_NATIVE_UINT16, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_cmnLinkParams.nUeAnt);
        H5Dclose(nUeAntDataset);
        
        hid_t nBsAntDataset = H5Dcreate2(linkGroup, "nBsAnt", H5T_NATIVE_UINT16, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(nBsAntDataset, H5T_NATIVE_UINT16, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_cmnLinkParams.nBsAnt);
        H5Dclose(nBsAntDataset);
        
        H5Gclose(linkGroup);
        
        // Simulation configuration (if available)
        if (m_simConfig) {
            hid_t simGroup = H5Gcreate2(configGroup, "simulation", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            
            hid_t nPrbDataset = H5Dcreate2(simGroup, "n_prb", H5T_NATIVE_INT, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(nPrbDataset, H5T_NATIVE_INT, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_simConfig->n_prb);
            H5Dclose(nPrbDataset);
            
            hid_t fftSizeDataset = H5Dcreate2(simGroup, "fft_size", H5T_NATIVE_INT, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(fftSizeDataset, H5T_NATIVE_INT, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_simConfig->fft_size);
            H5Dclose(fftSizeDataset);
            
            hid_t centerFreqDataset = H5Dcreate2(simGroup, "center_freq_hz", H5T_NATIVE_FLOAT, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(centerFreqDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_simConfig->center_freq_hz);
            H5Dclose(centerFreqDataset);
            
            hid_t bandwidthDataset = H5Dcreate2(simGroup, "bandwidth_hz", H5T_NATIVE_FLOAT, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(bandwidthDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_simConfig->bandwidth_hz);
            H5Dclose(bandwidthDataset);
            
            hid_t runModeDataset = H5Dcreate2(simGroup, "run_mode", H5T_NATIVE_INT, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(runModeDataset, H5T_NATIVE_INT, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_simConfig->run_mode);
            H5Dclose(runModeDataset);
            
            H5Gclose(simGroup);
        }
        
        // System configuration (if available)
        if (m_sysConfig) {
            hid_t sysGroup = H5Gcreate2(configGroup, "system", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            
            hid_t isdDataset = H5Dcreate2(sysGroup, "isd", H5T_NATIVE_FLOAT, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(isdDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_sysConfig->isd);
            H5Dclose(isdDataset);
            
            hid_t nSiteDataset = H5Dcreate2(sysGroup, "n_site", H5T_NATIVE_UINT32, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(nSiteDataset, H5T_NATIVE_UINT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_sysConfig->n_site);
            H5Dclose(nSiteDataset);
            
            hid_t nUtDataset = H5Dcreate2(sysGroup, "n_ut", H5T_NATIVE_UINT32, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(nUtDataset, H5T_NATIVE_UINT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_sysConfig->n_ut);
            H5Dclose(nUtDataset);
            
            H5Gclose(sysGroup);
        }
        
        H5Sclose(scalarSpace);
        H5Gclose(configGroup);
    }

    // dump complete network topology structure
#ifdef SLS_DEBUG_
    printf("DEBUG: m_topology.cellParams.size() = %zu\n", m_topology.cellParams.size());
    printf("DEBUG: m_topology.utParams.size() = %zu\n", m_topology.utParams.size());
#endif
    
    {
        hid_t topologyGroup = H5Gcreate2(slsH5File, "topology", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        hid_t scalarSpace = H5Screate(H5S_SCALAR);
        
        // Save topology-level parameters
        hid_t nSiteDataset = H5Dcreate2(topologyGroup, "nSite", H5T_NATIVE_UINT32, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(nSiteDataset, H5T_NATIVE_UINT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_topology.nSite);
        H5Dclose(nSiteDataset);
        
        hid_t nSectorDataset = H5Dcreate2(topologyGroup, "nSector", H5T_NATIVE_UINT32, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(nSectorDataset, H5T_NATIVE_UINT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_topology.nSector);
        H5Dclose(nSectorDataset);
        
        hid_t nUTDataset = H5Dcreate2(topologyGroup, "nUT", H5T_NATIVE_UINT32, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(nUTDataset, H5T_NATIVE_UINT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_topology.nUT);
        H5Dclose(nUTDataset);
        
        hid_t isdDataset = H5Dcreate2(topologyGroup, "ISD", H5T_NATIVE_FLOAT, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(isdDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_topology.ISD);
        H5Dclose(isdDataset);
        
        hid_t bsHeightDataset = H5Dcreate2(topologyGroup, "bsHeight", H5T_NATIVE_FLOAT, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(bsHeightDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_topology.bsHeight);
        H5Dclose(bsHeightDataset);
        
        hid_t minDistDataset = H5Dcreate2(topologyGroup, "minBsUeDist2d", H5T_NATIVE_FLOAT, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(minDistDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_topology.minBsUeDist2d);
        H5Dclose(minDistDataset);
        
        hid_t maxDistIndoorDataset = H5Dcreate2(topologyGroup, "maxBsUeDist2dIndoor", H5T_NATIVE_FLOAT, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(maxDistIndoorDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_topology.maxBsUeDist2dIndoor);
        H5Dclose(maxDistIndoorDataset);
        
        hid_t indoorPercentDataset = H5Dcreate2(topologyGroup, "indoorUtPercent", H5T_NATIVE_FLOAT, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(indoorPercentDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_topology.indoorUtPercent);
        H5Dclose(indoorPercentDataset);
        
        // Add derived parameters
        const uint32_t nSectorPerSite = m_topology.nSector / m_topology.nSite;
        hid_t nSectorPerSiteDataset = H5Dcreate2(topologyGroup, "nSectorPerSite", H5T_NATIVE_UINT32, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(nSectorPerSiteDataset, H5T_NATIVE_UINT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, &nSectorPerSite);
        H5Dclose(nSectorPerSiteDataset);
        
        H5Sclose(scalarSpace);
        
        // Save cell parameters as part of topology
        if (!m_topology.cellParams.empty()) {
            // Create compound datatype for CellParam
            hid_t cellParamType = H5Tcreate(H5T_COMPOUND, sizeof(CellParam));
            H5Tinsert(cellParamType, "cid", HOFFSET(CellParam, cid), H5T_NATIVE_UINT32);
            H5Tinsert(cellParamType, "siteId", HOFFSET(CellParam, siteId), H5T_NATIVE_UINT32);
            
            // Coordinate struct
            hid_t locType = H5Tcreate(H5T_COMPOUND, sizeof(Coordinate));
            H5Tinsert(locType, "x", HOFFSET(Coordinate, x), H5T_NATIVE_FLOAT);
            H5Tinsert(locType, "y", HOFFSET(Coordinate, y), H5T_NATIVE_FLOAT);
            H5Tinsert(locType, "z", HOFFSET(Coordinate, z), H5T_NATIVE_FLOAT);
            H5Tinsert(cellParamType, "loc", HOFFSET(CellParam, loc), locType);
            
            H5Tinsert(cellParamType, "antPanelIdx", HOFFSET(CellParam, antPanelIdx), H5T_NATIVE_UINT32);
            const hsize_t orientationDims[1] = {3};
            hid_t orientationType = H5Tarray_create2(H5T_NATIVE_FLOAT, 1, orientationDims);
            H5Tinsert(cellParamType, "antPanelOrientation",
                      HOFFSET(CellParam, antPanelOrientation), orientationType);

            // Create dataspace and dataset for cell parameters
            hsize_t cellDims[1] = {m_topology.cellParams.size()};
            hid_t cellDataspace = H5Screate_simple(1, cellDims, nullptr);
            hid_t cellDataset = H5Dcreate2(topologyGroup, "cellParams", cellParamType, cellDataspace,
                                         H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            
            H5Dwrite(cellDataset, cellParamType, H5S_ALL, H5S_ALL, H5P_DEFAULT, m_topology.cellParams.data());
            
            H5Dclose(cellDataset);
            H5Sclose(cellDataspace);
            H5Tclose(orientationType);
            H5Tclose(locType);
            H5Tclose(cellParamType);
        }

        // Save per-site BS parameters (unique sites) for convenience
        if (!m_topology.cellParams.empty()) {
            // Collect unique site IDs and locations (cells are per-sector and may share a siteId)
            std::vector<uint32_t> siteIds;
            std::vector<float> site_loc_x, site_loc_y, site_loc_z;
            siteIds.reserve(m_topology.nSite);
            site_loc_x.reserve(m_topology.nSite);
            site_loc_y.reserve(m_topology.nSite);
            site_loc_z.reserve(m_topology.nSite);

            for (const auto& cell : m_topology.cellParams) {
                bool seen = false;
                for (const auto& sid : siteIds) {
                    if (sid == cell.siteId) {
                        seen = true;
                        break;
                    }
                }
                if (!seen) {
                    siteIds.push_back(cell.siteId);
                    site_loc_x.push_back(cell.loc.x);
                    site_loc_y.push_back(cell.loc.y);
                    site_loc_z.push_back(cell.loc.z);
                }
            }

            const hsize_t nSites = siteIds.size();
            hid_t siteGroup = H5Gcreate2(topologyGroup, "siteParams", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            hid_t siteDataspace = H5Screate_simple(1, &nSites, nullptr);

            // Velocity for BS/sites (stationary)
            std::vector<float> site_vel_x(nSites, 0.0f);
            std::vector<float> site_vel_y(nSites, 0.0f);
            std::vector<float> site_vel_z(nSites, 0.0f);

            hid_t siteIdDataset = H5Dcreate2(siteGroup, "siteId", H5T_NATIVE_UINT32, siteDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(siteIdDataset, H5T_NATIVE_UINT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, siteIds.data());
            H5Dclose(siteIdDataset);

            hid_t siteLocXDataset = H5Dcreate2(siteGroup, "loc_x", H5T_NATIVE_FLOAT, siteDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(siteLocXDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, site_loc_x.data());
            H5Dclose(siteLocXDataset);
            hid_t siteLocYDataset = H5Dcreate2(siteGroup, "loc_y", H5T_NATIVE_FLOAT, siteDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(siteLocYDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, site_loc_y.data());
            H5Dclose(siteLocYDataset);
            hid_t siteLocZDataset = H5Dcreate2(siteGroup, "loc_z", H5T_NATIVE_FLOAT, siteDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(siteLocZDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, site_loc_z.data());
            H5Dclose(siteLocZDataset);

            hid_t siteVelXDataset = H5Dcreate2(siteGroup, "velocity_x", H5T_NATIVE_FLOAT, siteDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(siteVelXDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, site_vel_x.data());
            H5Dclose(siteVelXDataset);
            hid_t siteVelYDataset = H5Dcreate2(siteGroup, "velocity_y", H5T_NATIVE_FLOAT, siteDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(siteVelYDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, site_vel_y.data());
            H5Dclose(siteVelYDataset);
            hid_t siteVelZDataset = H5Dcreate2(siteGroup, "velocity_z", H5T_NATIVE_FLOAT, siteDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(siteVelZDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, site_vel_z.data());
            H5Dclose(siteVelZDataset);

            H5Sclose(siteDataspace);
            H5Gclose(siteGroup);
        }

        // Save UT parameters as part of topology
        if (!m_topology.utParams.empty()) {
            // Create individual datasets for UT parameters to avoid offsetof issues with inheritance
            hid_t utGroup = H5Gcreate2(topologyGroup, "utParams", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        hsize_t utCount = m_topology.utParams.size();
        hid_t utDataspace = H5Screate_simple(1, &utCount, nullptr);
        
        // Extract and save individual parameter arrays
        std::vector<uint32_t> uids;
        std::vector<float> locs_x, locs_y, locs_z;
        std::vector<uint8_t> outdoor_inds;
        std::vector<uint32_t> antPanelIdxs;
        std::vector<float> velocities_x, velocities_y, velocities_z;
        std::vector<float> d_2d_ins;
        std::vector<float> d_2d_ins_o2i;
        
        uids.reserve(utCount);
        locs_x.reserve(utCount); locs_y.reserve(utCount); locs_z.reserve(utCount);
        outdoor_inds.reserve(utCount);
        antPanelIdxs.reserve(utCount);
        velocities_x.reserve(utCount); velocities_y.reserve(utCount); velocities_z.reserve(utCount);
        d_2d_ins.reserve(utCount);
        d_2d_ins_o2i.reserve(utCount);
        
        for (const auto& ut : m_topology.utParams) {
            uids.push_back(ut.uid);
            locs_x.push_back(ut.loc.x);
            locs_y.push_back(ut.loc.y);
            locs_z.push_back(ut.loc.z);
            outdoor_inds.push_back(ut.outdoor_ind);
            antPanelIdxs.push_back(ut.antPanelIdx);
            velocities_x.push_back(ut.velocity[0]);
            velocities_y.push_back(ut.velocity[1]);
            velocities_z.push_back(ut.velocity[2]);
            d_2d_ins.push_back(ut.d_2d_in);
            d_2d_ins_o2i.push_back(ut.d_2d_in_o2i);
        }
        
        // Create and write individual datasets
        hid_t uidDataset = H5Dcreate2(utGroup, "uid", H5T_NATIVE_UINT32, utDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(uidDataset, H5T_NATIVE_UINT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, uids.data());
        H5Dclose(uidDataset);
        
        hid_t locXDataset = H5Dcreate2(utGroup, "loc_x", H5T_NATIVE_FLOAT, utDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(locXDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, locs_x.data());
        H5Dclose(locXDataset);
        
        hid_t locYDataset = H5Dcreate2(utGroup, "loc_y", H5T_NATIVE_FLOAT, utDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(locYDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, locs_y.data());
        H5Dclose(locYDataset);
        
        hid_t locZDataset = H5Dcreate2(utGroup, "loc_z", H5T_NATIVE_FLOAT, utDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(locZDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, locs_z.data());
        H5Dclose(locZDataset);
        
        hid_t outdoorDataset = H5Dcreate2(utGroup, "outdoor_ind", H5T_NATIVE_UINT8, utDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(outdoorDataset, H5T_NATIVE_UINT8, H5S_ALL, H5S_ALL, H5P_DEFAULT, outdoor_inds.data());
        H5Dclose(outdoorDataset);
        
        hid_t antPanelDataset = H5Dcreate2(utGroup, "antPanelIdx", H5T_NATIVE_UINT32, utDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(antPanelDataset, H5T_NATIVE_UINT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, antPanelIdxs.data());
        H5Dclose(antPanelDataset);
        
        hid_t velXDataset = H5Dcreate2(utGroup, "velocity_x", H5T_NATIVE_FLOAT, utDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(velXDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, velocities_x.data());
        H5Dclose(velXDataset);
        
        hid_t velYDataset = H5Dcreate2(utGroup, "velocity_y", H5T_NATIVE_FLOAT, utDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(velYDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, velocities_y.data());
        H5Dclose(velYDataset);
        
        hid_t velZDataset = H5Dcreate2(utGroup, "velocity_z", H5T_NATIVE_FLOAT, utDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(velZDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, velocities_z.data());
        H5Dclose(velZDataset);
        
        hid_t d2dDataset = H5Dcreate2(utGroup, "d_2d_in", H5T_NATIVE_FLOAT, utDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(d2dDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, d_2d_ins.data());
        H5Dclose(d2dDataset);

        hid_t d2dO2iDataset = H5Dcreate2(utGroup, "d_2d_in_o2i", H5T_NATIVE_FLOAT, utDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(d2dO2iDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, d_2d_ins_o2i.data());
        H5Dclose(d2dO2iDataset);
        
            H5Sclose(utDataspace);
            H5Gclose(utGroup);
        }
        
        // Save ST (sensing target) parameters if ISAC is enabled
        if (m_sysConfig && m_sysConfig->isac_type > 0 && !m_topology.stParams.empty()) {
            hid_t stGroup = H5Gcreate2(topologyGroup, "stParams", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            hsize_t stCount = m_topology.stParams.size();
            hid_t stDataspace = H5Screate_simple(1, &stCount, nullptr);
            
            // Extract ST data arrays
            std::vector<uint32_t> sids;
            std::vector<int32_t> target_types;
            std::vector<float> loc_x, loc_y, loc_z;
            std::vector<float> vel_x, vel_y, vel_z;
            std::vector<uint8_t> outdoor_inds;
            std::vector<uint8_t> rcs_models;
            std::vector<uint32_t> n_spsts;
            
            for (const auto& st : m_topology.stParams) {
                sids.push_back(st.sid);
                target_types.push_back(static_cast<int32_t>(st.target_type));
                loc_x.push_back(st.loc.x);
                loc_y.push_back(st.loc.y);
                loc_z.push_back(st.loc.z);
                vel_x.push_back(st.velocity[0]);
                vel_y.push_back(st.velocity[1]);
                vel_z.push_back(st.velocity[2]);
                outdoor_inds.push_back(st.outdoor_ind);
                rcs_models.push_back(st.rcs_model);
                n_spsts.push_back(st.n_spst);
            }
            
            // Save ST arrays
            hid_t sidDataset = H5Dcreate2(stGroup, "sid", H5T_NATIVE_UINT32, stDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(sidDataset, H5T_NATIVE_UINT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, sids.data());
            H5Dclose(sidDataset);
            
            hid_t typeDataset = H5Dcreate2(stGroup, "target_type", H5T_NATIVE_INT32, stDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(typeDataset, H5T_NATIVE_INT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, target_types.data());
            H5Dclose(typeDataset);
            
            hid_t stLocXDataset = H5Dcreate2(stGroup, "loc_x", H5T_NATIVE_FLOAT, stDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(stLocXDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, loc_x.data());
            H5Dclose(stLocXDataset);
            
            hid_t stLocYDataset = H5Dcreate2(stGroup, "loc_y", H5T_NATIVE_FLOAT, stDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(stLocYDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, loc_y.data());
            H5Dclose(stLocYDataset);
            
            hid_t stLocZDataset = H5Dcreate2(stGroup, "loc_z", H5T_NATIVE_FLOAT, stDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(stLocZDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, loc_z.data());
            H5Dclose(stLocZDataset);

            hid_t stVelXDataset = H5Dcreate2(stGroup, "velocity_x", H5T_NATIVE_FLOAT, stDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(stVelXDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, vel_x.data());
            H5Dclose(stVelXDataset);
            hid_t stVelYDataset = H5Dcreate2(stGroup, "velocity_y", H5T_NATIVE_FLOAT, stDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(stVelYDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, vel_y.data());
            H5Dclose(stVelYDataset);
            hid_t stVelZDataset = H5Dcreate2(stGroup, "velocity_z", H5T_NATIVE_FLOAT, stDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(stVelZDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, vel_z.data());
            H5Dclose(stVelZDataset);
            
            hid_t stOutdoorDataset = H5Dcreate2(stGroup, "outdoor_ind", H5T_NATIVE_UINT8, stDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(stOutdoorDataset, H5T_NATIVE_UINT8, H5S_ALL, H5S_ALL, H5P_DEFAULT, outdoor_inds.data());
            H5Dclose(stOutdoorDataset);
            
            hid_t rcsModelDataset = H5Dcreate2(stGroup, "rcs_model", H5T_NATIVE_UINT8, stDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(rcsModelDataset, H5T_NATIVE_UINT8, H5S_ALL, H5S_ALL, H5P_DEFAULT, rcs_models.data());
            H5Dclose(rcsModelDataset);
            
            hid_t nSpstDataset = H5Dcreate2(stGroup, "n_spst", H5T_NATIVE_UINT32, stDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(nSpstDataset, H5T_NATIVE_UINT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, n_spsts.data());
            H5Dclose(nSpstDataset);
            
            H5Sclose(stDataspace);
            H5Gclose(stGroup);
        }
        
        // Save ISAC target link parameters if available
        // Contains all components for 3GPP TR 38.901 coupling loss formula:
        // L = PL(d1) + PL(d2) + 10*log10(c²/(4πf)²) - 10*log10(σ_RCS,A) + SF1 + SF2
        if (m_sysConfig && m_sysConfig->isac_type > 0 && !m_targetChannelParams.targetLinks.empty()) {
            hid_t isacGroup = H5Gcreate2(topologyGroup, "isacTargetLinks", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            hsize_t linkCount = m_targetChannelParams.targetLinks.size();
            hid_t linkDataspace = H5Screate_simple(1, &linkCount, nullptr);
            
            // Extract ISAC target link data - all components for coupling loss
            std::vector<uint32_t> st_ids, spst_ids, tx_ids, rx_ids;
            std::vector<float> total_pathloss, total_delay_ns;
            std::vector<float> rcs_dbsm, rcs_linear;
            std::vector<float> rcs_sigma_m_dbsm;  // σ_RCS,A (Component A only) for coupling loss calibration
            std::vector<float> target_loc_x, target_loc_y, target_loc_z;
            // Incident path (TX -> SPST): PL(d1), SF1, K1
            std::vector<float> incident_d3d, incident_d2d;
            std::vector<float> incident_pathloss, incident_sf;
            std::vector<uint8_t> incident_los;
            std::vector<float> incident_k;  // Ricean K-factor in dB
            // Scattered path (SPST -> RX): PL(d2), SF2, K2
            std::vector<float> scattered_d3d, scattered_d2d;
            std::vector<float> scattered_pathloss, scattered_sf;
            std::vector<uint8_t> scattered_los;
            std::vector<float> scattered_k;  // Ricean K-factor in dB
            // Pre-computed coupling loss using 3GPP formula
            std::vector<float> coupling_loss_db;
            std::vector<double> target_ray_powers;
            
            // Speed of light and carrier frequency for wavelength term
            const float c = 3.0e8f;
            const float freq_hz = m_simConfig ? m_simConfig->center_freq_hz : 6.0e9f;
            // Wavelength term: 10*log10(c² / 4πf²)
            const float wavelength_term_db = 10.0f * std::log10(c * c / (4.0f * M_PI * freq_hz * freq_hz));
            
            for (const auto& link : m_targetChannelParams.targetLinks) {
                target_ray_powers.push_back(link.calibration_ray_power_sum_antennas);
                st_ids.push_back(link.st_id);
                spst_ids.push_back(link.spst_id);
                tx_ids.push_back(link.tx_id);
                rx_ids.push_back(link.rx_id);
                total_pathloss.push_back(link.total_pathloss);
                total_delay_ns.push_back(link.total_delay_ns);
                rcs_dbsm.push_back(link.rcs_dbsm);
                rcs_linear.push_back(link.rcs_linear);
                target_loc_x.push_back(link.target_loc.x);
                target_loc_y.push_back(link.target_loc.y);
                target_loc_z.push_back(link.target_loc.z);
                
                // Get σ_M (Component A) from ST parameters for coupling loss calibration
                float sigma_m_dbsm = 0.0f;
                if (link.st_id < m_topology.stParams.size() && 
                    link.spst_id < m_topology.stParams[link.st_id].spst_configs.size()) {
                    sigma_m_dbsm = m_topology.stParams[link.st_id].spst_configs[link.spst_id].rcs_sigma_m_dbsm;
                }
                rcs_sigma_m_dbsm.push_back(sigma_m_dbsm);
                
                // Incident path components
                incident_d3d.push_back(link.incident.d3d);
                incident_d2d.push_back(link.incident.d2d);
                incident_pathloss.push_back(link.incident.pathloss);
                incident_sf.push_back(link.incident.shadow_fading);
                incident_los.push_back(link.incident.los_ind);
                incident_k.push_back(link.incident.ricean_k);  // Ricean K-factor in dB
                
                // Scattered path components
                scattered_d3d.push_back(link.scattered.d3d);
                scattered_d2d.push_back(link.scattered.d2d);
                scattered_pathloss.push_back(link.scattered.pathloss);
                scattered_sf.push_back(link.scattered.shadow_fading);
                scattered_los.push_back(link.scattered.los_ind);
                scattered_k.push_back(link.scattered.ricean_k);  // Ricean K-factor in dB
                
                // Compute coupling loss per 3GPP TR 38.901 Eq. 7.9.6.1-1:
                // L = PL(d1) + PL(d2) + wavelength_term - σ_RCS,A + SF1 + SF2
                // where σ_RCS,A = σ_M (Component A, deterministic mean RCS)
                // Note: total_pathloss = PL1 + PL2 + SF1 + SF2 (already computed)
                // Coupling loss is negative (power loss), so we negate
                float coupling = -(link.total_pathloss + wavelength_term_db - sigma_m_dbsm);
                coupling_loss_db.push_back(coupling);
            }
            
            // Save ISAC link data
            auto saveVec = [&](const char* name, const std::vector<float>& data) {
                hid_t ds = H5Dcreate2(isacGroup, name, H5T_NATIVE_FLOAT, linkDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
                H5Dwrite(ds, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, data.data());
                H5Dclose(ds);
            };
            auto saveVecU32 = [&](const char* name, const std::vector<uint32_t>& data) {
                hid_t ds = H5Dcreate2(isacGroup, name, H5T_NATIVE_UINT32, linkDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
                H5Dwrite(ds, H5T_NATIVE_UINT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, data.data());
                H5Dclose(ds);
            };
            auto saveVecU8 = [&](const char* name, const std::vector<uint8_t>& data) {
                hid_t ds = H5Dcreate2(isacGroup, name, H5T_NATIVE_UINT8, linkDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
                H5Dwrite(ds, H5T_NATIVE_UINT8, H5S_ALL, H5S_ALL, H5P_DEFAULT, data.data());
                H5Dclose(ds);
            };
            
            // Link identifiers
            saveVecU32("st_id", st_ids);
            saveVecU32("spst_id", spst_ids);
            saveVecU32("tx_id", tx_ids);
            saveVecU32("rx_id", rx_ids);
            
            // Target location
            saveVec("target_loc_x", target_loc_x);
            saveVec("target_loc_y", target_loc_y);
            saveVec("target_loc_z", target_loc_z);
            
            // RCS values
            saveVec("rcs_dbsm", rcs_dbsm);
            saveVec("rcs_linear", rcs_linear);
            saveVec("rcs_sigma_m_dbsm", rcs_sigma_m_dbsm);  // σ_RCS,A (Component A) for calibration
            
            // Incident path (TX -> SPST): for PL(d1), SF1, K1
            saveVec("incident_d3d", incident_d3d);
            saveVec("incident_d2d", incident_d2d);
            saveVec("incident_pathloss", incident_pathloss);
            saveVec("incident_sf", incident_sf);
            saveVecU8("incident_los", incident_los);
            saveVec("incident_k", incident_k);  // Ricean K-factor in dB
            
            // Scattered path (SPST -> RX): for PL(d2), SF2, K2
            saveVec("scattered_d3d", scattered_d3d);
            saveVec("scattered_d2d", scattered_d2d);
            saveVec("scattered_pathloss", scattered_pathloss);
            saveVec("scattered_sf", scattered_sf);
            saveVecU8("scattered_los", scattered_los);
            saveVec("scattered_k", scattered_k);  // Ricean K-factor in dB
            
            // Pre-computed values
            saveVec("total_pathloss", total_pathloss);
            saveVec("total_delay_ns", total_delay_ns);
            
            // Pre-computed coupling loss (3GPP formula)
            saveVec("coupling_loss_db", coupling_loss_db);

            // Native monostatic calibration powers exist only after a run()
            // generated the monostatic channels; the analyzer requires them.
            if (m_hasMonostaticBackgroundCirPower) {
                const auto saveRequiredTargetDataset = [&](
                    const char* name, hid_t type, hid_t space, const void* data) {
                    hid_t dataset = (isacGroup >= 0 && space >= 0)
                        ? H5Dcreate2(isacGroup, name, type, space,
                                     H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT)
                        : static_cast<hid_t>(-1);
                    bool failed = dataset < 0;
                    if (!failed) {
                        failed = H5Dwrite(dataset, type, H5S_ALL, H5S_ALL,
                                          H5P_DEFAULT, data) < 0;
                        failed = (H5Dclose(dataset) < 0) || failed;
                    }
                    if (failed) {
                        hdf5ExportFailed = true;
                        fprintf(stderr, "Failed to export required HDF5 target data '%s' to: %s\n",
                                name, outFilename.c_str());
                    }
                };
                saveRequiredTargetDataset("ray_power_sum_antennas", H5T_NATIVE_DOUBLE,
                                          linkDataspace, target_ray_powers.data());
                const uint32_t nTxAnt = m_targetCIR.nTxAnt;
                const uint32_t nRxAnt = m_targetCIR.nRxAnt;
                hid_t powerSpace = H5Screate(H5S_SCALAR);
                saveRequiredTargetDataset("cir_n_tx_ant", H5T_NATIVE_UINT32, powerSpace, &nTxAnt);
                saveRequiredTargetDataset("cir_n_rx_ant", H5T_NATIVE_UINT32, powerSpace, &nRxAnt);
                if (powerSpace < 0 || H5Sclose(powerSpace) < 0) {
                    hdf5ExportFailed = true;
                }
            }
            
            // Save wavelength term as scalar for reference
            hid_t scalarSpace = H5Screate(H5S_SCALAR);
            hid_t wlDataset = H5Dcreate2(isacGroup, "wavelength_term_db", H5T_NATIVE_FLOAT, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(wlDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, &wavelength_term_db);
            H5Dclose(wlDataset);
            H5Sclose(scalarSpace);

            // Persist model-pruned paths at their original delays. Calibration
            // must not inherit the packed CIR buffer's delay-bin capacity.
            std::vector<uint32_t> calibration_group_ids;
            std::vector<uint32_t> calibration_link_ids;
            std::vector<float> calibration_delays_ns;
            std::vector<float> calibration_powers;
            std::vector<float> calibration_aod;
            std::vector<float> calibration_zod;
            std::vector<float> calibration_aoa;
            std::vector<float> calibration_zoa;

            const bool smallScaleEnabled = m_sysConfig->disable_small_scale_fading != 1;
            const bool pathlossEnabled = m_sysConfig->disable_pl_shadowing != 1;
            const bool propagationDelayEnabled = m_sysConfig->enable_propagation_delay != 0;

            // Consume the same model set as the renderer, before sparse-CIR packing.
            using CoupledPath = TargetLinkParams::CoupledPath;
            const auto& targetLinks = m_targetChannelParams.targetLinks;
            std::vector<CoupledPath> candidates;
            for (const auto& link : targetLinks) {
                candidates.insert(candidates.end(), link.coupled_paths.begin(), link.coupled_paths.end());
            }
            const auto modelPaths = gpu3gppchan::detail::selectIsacTargetModelPaths(
                candidates, [&](const CoupledPath& path) {
                    return targetLinks[path.link_idx].st_id;
                }, m_sysConfig->path_drop_threshold_db);
            std::vector<std::vector<CoupledPath>> modelPathsByLink(targetLinks.size());
            for (const auto& path : modelPaths) {
                modelPathsByLink[path.link_idx].push_back(path);
            }
            for (std::size_t linkIndex = 0; linkIndex < targetLinks.size(); ++linkIndex) {
                const auto& link = targetLinks[linkIndex];
                if (m_sysConfig->isac_disable_target == 1) {
                    continue;
                }
                const float pathlossPower = pathlossEnabled ? std::pow(
                    10.0f, -link.total_pathloss / 10.0f) : 1.0f;
                if (!smallScaleEnabled) {
                    const float wavelength = c / freq_hz;
                    const float pathPower =
                        4.0f * static_cast<float>(M_PI) * link.rcs_linear /
                        (wavelength * wavelength);
                    const float delayNanoseconds =
                        propagationDelayEnabled ? link.total_delay_ns : 0.0f;
                    if (pathPower > 0.0f) {
                        calibration_group_ids.push_back(0u);
                        calibration_link_ids.push_back(static_cast<uint32_t>(linkIndex));
                        calibration_delays_ns.push_back(delayNanoseconds);
                        calibration_powers.push_back(pathPower * pathlossPower);
                        calibration_aod.push_back(link.incident.phi_AOD);
                        calibration_zod.push_back(link.incident.theta_ZOD);
                        calibration_aoa.push_back(link.scattered.phi_AOA);
                        calibration_zoa.push_back(link.scattered.theta_ZOA);
                    }
                    continue;
                }
                for (const auto& path : modelPathsByLink[linkIndex]) {
                    const float delayNanoseconds =
                        calculateTargetPathDelayNanoseconds(
                            link, path, propagationDelayEnabled);
                    const auto& incidentClusters = link.incident.clusters;
                    const auto& scatteredClusters = link.scattered.clusters;
                    calibration_group_ids.push_back(0u);
                    calibration_link_ids.push_back(static_cast<uint32_t>(linkIndex));
                    calibration_delays_ns.push_back(delayNanoseconds);
                    calibration_powers.push_back(path.path_power * pathlossPower);
                    calibration_aod.push_back(path.incident_specular
                        ? link.incident.phi_AOD
                        : incidentClusters.ray_phi_AOD[path.c_inc][path.r_inc]);
                    calibration_zod.push_back(path.incident_specular
                        ? link.incident.theta_ZOD
                        : incidentClusters.ray_theta_ZOD[path.c_inc][path.r_inc]);
                    calibration_aoa.push_back(path.scattered_specular
                        ? link.scattered.phi_AOA
                        : scatteredClusters.ray_phi_AOA[path.c_sca][path.r_sca]);
                    calibration_zoa.push_back(path.scattered_specular
                        ? link.scattered.theta_ZOA
                        : scatteredClusters.ray_theta_ZOA[path.c_sca][path.r_sca]);
                }
            }

            constexpr uint32_t calibrationPathsSchemaVersion = 2u;
            const hid_t calibrationSchemaSpace = H5Screate(H5S_SCALAR);
            saveCalibrationDataset(isacGroup, "calibration_paths_schema_version",
                H5T_NATIVE_UINT32, calibrationSchemaSpace, &calibrationPathsSchemaVersion);
            if (calibrationSchemaSpace >= 0 && H5Sclose(calibrationSchemaSpace) < 0) {
                hdf5ExportFailed = true;
            }

            if (!calibration_group_ids.empty()) {
                const hsize_t pathCount = calibration_group_ids.size();
                const hid_t pathDataspace = H5Screate_simple(1, &pathCount, nullptr);
                const hid_t pathGroup = isacGroup >= 0 ? H5Gcreate2(
                    isacGroup, "calibrationPaths", H5P_DEFAULT, H5P_DEFAULT,
                    H5P_DEFAULT) : static_cast<hid_t>(-1);
                const auto savePathFloat = [&](const char* name, const std::vector<float>& data) {
                    saveCalibrationDataset(pathGroup, name, H5T_NATIVE_FLOAT,
                        pathDataspace, data.data());
                };
                saveCalibrationDataset(pathGroup, "group_id", H5T_NATIVE_UINT32,
                    pathDataspace, calibration_group_ids.data());
                saveCalibrationDataset(pathGroup, "link_id", H5T_NATIVE_UINT32,
                    pathDataspace, calibration_link_ids.data());
                savePathFloat("delay_ns", calibration_delays_ns);
                savePathFloat("power", calibration_powers);
                savePathFloat("aod_deg", calibration_aod);
                savePathFloat("zod_deg", calibration_zod);
                savePathFloat("aoa_deg", calibration_aoa);
                savePathFloat("zoa_deg", calibration_zoa);
                if (pathGroup < 0 || H5Gclose(pathGroup) < 0) {
                    hdf5ExportFailed = true;
                }
                if (pathDataspace < 0 || H5Sclose(pathDataspace) < 0) {
                    hdf5ExportFailed = true;
                }
            }

            if (linkDataspace < 0 || H5Sclose(linkDataspace) < 0) {
                hdf5ExportFailed = true;
            }
            if (isacGroup < 0 || H5Gclose(isacGroup) < 0) {
                hdf5ExportFailed = true;
            }
        }
        
        // Save ISAC background reference point parameters (monostatic mode)
        // Contains one-way coupling loss for background channel calibration:
        // L_background = PL(d) + SF
        if (m_sysConfig && m_sysConfig->isac_type == 1 && !m_targetChannelParams.monostaticRefPoints.empty()) {
            hid_t bgGroup = H5Gcreate2(topologyGroup, "isacBackgroundLinks", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            
            // Count total RPs across all BS reference points
            const size_t n_bs = m_targetChannelParams.monostaticRefPoints.size();
            const size_t total_rps = n_bs * ISAC_NUM_REFERENCE_POINTS;  // 3 RPs per BS
            
            hsize_t rpCount = total_rps;
            hid_t rpDataspace = H5Screate_simple(1, &rpCount, nullptr);
            
            // Extract background RP data
            std::vector<uint32_t> bs_ids, rp_ids;
            std::vector<float> rp_loc_x, rp_loc_y, rp_loc_z;
            std::vector<float> d_2d_values, d_3d_values;
            std::vector<float> pathloss_values, sf_values;
            std::vector<float> coupling_loss_db;
            
            for (const auto& ref : m_targetChannelParams.monostaticRefPoints) {
                for (int i = 0; i < ISAC_NUM_REFERENCE_POINTS; ++i) {
                    const auto& rp = ref.background_rps[i];
                    
                    bs_ids.push_back(ref.bs_id);
                    rp_ids.push_back(rp.rp_id);
                    
                    rp_loc_x.push_back(rp.loc.x);
                    rp_loc_y.push_back(rp.loc.y);
                    rp_loc_z.push_back(rp.loc.z);
                    
                    d_2d_values.push_back(rp.d_2d);
                    d_3d_values.push_back(rp.d_3d);
                    
                    pathloss_values.push_back(rp.pathloss);
                    sf_values.push_back(rp.shadow_fading);
                    
                    // Background coupling loss (one-way TX → RP): L = -(PL + SF)
                    // Per 3GPP TR 38.901 Table 7.9.6.1-1: "coupling loss between Tx and one reference point"
                    float coupling = -(rp.pathloss + rp.shadow_fading);
                    coupling_loss_db.push_back(coupling);
                }
            }
            
            // Helper lambdas for saving
            auto saveBgVec = [&](const char* name, const std::vector<float>& data) {
                hid_t ds = H5Dcreate2(bgGroup, name, H5T_NATIVE_FLOAT, rpDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
                H5Dwrite(ds, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, data.data());
                H5Dclose(ds);
            };
            auto saveBgVecU32 = [&](const char* name, const std::vector<uint32_t>& data) {
                hid_t ds = H5Dcreate2(bgGroup, name, H5T_NATIVE_UINT32, rpDataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
                H5Dwrite(ds, H5T_NATIVE_UINT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, data.data());
                H5Dclose(ds);
            };
            
            // Save background RP data
            saveBgVecU32("bs_id", bs_ids);
            saveBgVecU32("rp_id", rp_ids);
            saveBgVec("rp_loc_x", rp_loc_x);
            saveBgVec("rp_loc_y", rp_loc_y);
            saveBgVec("rp_loc_z", rp_loc_z);
            saveBgVec("d_2d", d_2d_values);
            saveBgVec("d_3d", d_3d_values);
            saveBgVec("pathloss", pathloss_values);
            saveBgVec("shadow_fading", sf_values);
            saveBgVec("coupling_loss_db", coupling_loss_db);

            // Full-calibration background coupling is the linear sum of RP
            // powers (Table 7.9.6.2-1), rather than power of the merged CIR.
            // The constructor restricts ISAC to one sensing cell, so the stored
            // three RP powers belong to the only BS; never index past them.
            // Successful disabled-background runs retain zero linear powers.
            // Do not substitute zeros for a run that has not generated data.
            const bool exportBackgroundPowers = m_hasMonostaticBackgroundCirPower;
            if (exportBackgroundPowers && n_bs != 1) {
                hdf5ExportFailed = true;
                fprintf(stderr, "Monostatic background powers require exactly one BS, found %zu: %s\n",
                        n_bs, outFilename.c_str());
            } else if (exportBackgroundPowers) {
                const auto recordBackgroundExportFailure = [&](const char* name) {
                    hdf5ExportFailed = true;
                    fprintf(stderr, "Failed to export required HDF5 background data '%s' to: %s\n",
                            name, outFilename.c_str());
                };
                const auto saveRequiredBackgroundDataset = [&](
                    const char* name, hid_t type, hid_t space, const void* data) {
                    if (bgGroup < 0 || space < 0) {
                        recordBackgroundExportFailure(name);
                        return;
                    }
                    hid_t dataset = H5Dcreate2(
                        bgGroup, name, type, space,
                        H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
                    if (dataset < 0) {
                        recordBackgroundExportFailure(name);
                        return;
                    }
                    const bool writeFailed = H5Dwrite(
                        dataset, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, data) < 0;
                    const bool closeFailed = H5Dclose(dataset) < 0;
                    if (writeFailed || closeFailed) {
                        recordBackgroundExportFailure(name);
                    }
                };
                saveRequiredBackgroundDataset(
                    "cir_power_sum_antennas", H5T_NATIVE_DOUBLE, rpDataspace,
                    m_monostaticBackgroundCirPower.data());
                saveRequiredBackgroundDataset(
                    "ray_power_sum_antennas", H5T_NATIVE_DOUBLE, rpDataspace,
                    m_monostaticBackgroundRayPower.data());
                saveRequiredBackgroundDataset(
                    "scalar_ray_power_sum_antennas", H5T_NATIVE_DOUBLE, rpDataspace,
                    m_monostaticBackgroundScalarRayPower.data());

                hid_t powerScalarSpace = H5Screate(H5S_SCALAR);
                if (powerScalarSpace < 0) {
                    recordBackgroundExportFailure("antenna-count scalar dataspace");
                } else {
                    const uint32_t nTxAnt = m_monostaticBackgroundCIR.nTxAnt;
                    const uint32_t nRxAnt = m_monostaticBackgroundCIR.nRxAnt;
                    saveRequiredBackgroundDataset(
                        "cir_n_tx_ant", H5T_NATIVE_UINT32, powerScalarSpace, &nTxAnt);
                    saveRequiredBackgroundDataset(
                        "cir_n_rx_ant", H5T_NATIVE_UINT32, powerScalarSpace, &nRxAnt);
                    if (H5Sclose(powerScalarSpace) < 0) {
                        recordBackgroundExportFailure("antenna-count scalar dataspace");
                    }
                }
            }

            // Section 7.9.6.2 requires background spreads to be evaluated
            // separately for each reference point. Store the generated RP
            // rays with a stable group ID before sparse-CIR delay-bin packing.
            std::vector<uint32_t> calibration_group_ids;
            std::vector<float> calibration_delays_ns;
            std::vector<float> calibration_powers;
            std::vector<float> calibration_aod;
            std::vector<float> calibration_zod;
            std::vector<float> calibration_aoa;
            std::vector<float> calibration_zoa;

            const bool smallScaleEnabled = m_sysConfig->disable_small_scale_fading != 1;
            const bool pathlossEnabled = m_sysConfig->disable_pl_shadowing != 1;
            const bool propagationDelayEnabled = m_sysConfig->enable_propagation_delay != 0;

            float minimumArrivalZenith = -std::numeric_limits<float>::infinity();
            switch (static_cast<Scenario>(m_sysConfig->scenario)) {
                case Scenario::UMi: minimumArrivalZenith = 50.0f; break;
                case Scenario::UMa: minimumArrivalZenith = 80.0f; break;
                case Scenario::RMa: minimumArrivalZenith = 90.0f; break;
                default: break;
            }

            uint32_t calibrationGroupId = 0u;
            for (const auto& ref : m_targetChannelParams.monostaticRefPoints) {
                for (uint32_t rpIndex = 0; rpIndex < ISAC_NUM_REFERENCE_POINTS;
                     ++rpIndex, ++calibrationGroupId) {
                    if (m_sysConfig->isac_disable_background != 0) {
                        continue;
                    }
                    const auto& rp = ref.background_rps[rpIndex];
                    const auto& clusters = rp.clusters;
                    const float pathlossPower = pathlossEnabled ? std::pow(
                        10.0f, -(rp.pathloss + rp.shadow_fading) / 10.0f) : 1.0f;
                    if (!smallScaleEnabled) {
                        const float delayNanoseconds = propagationDelayEnabled
                            ? isacSecondsToNanoseconds(std::max(
                                (rp.d_3d - rp.absolute_delay_distance_offset) /
                                    3.0e8f, 0.0f))
                            : 0.0f;
                        calibration_group_ids.push_back(calibrationGroupId);
                        calibration_delays_ns.push_back(delayNanoseconds);
                        calibration_powers.push_back(pathlossPower);
                        calibration_aod.push_back(rp.los_aod);
                        calibration_zod.push_back(rp.los_zod);
                        calibration_aoa.push_back(rp.los_aod);
                        calibration_zoa.push_back(rp.los_zod);
                        continue;
                    }
                    const uint16_t raysPerCluster = clusters.n_rays_per_cluster;
                    if (raysPerCluster == 0) {
                        continue;
                    }
                    for (uint16_t cluster = 0; cluster < clusters.n_clusters;
                         ++cluster) {
                        const float rayPower = pathlossPower *
                            clusters.cluster_powers[cluster] /
                            static_cast<float>(raysPerCluster);
                        for (uint16_t ray = 0; ray < raysPerCluster; ++ray) {
                            const float arrivalZenith =
                                clusters.ray_theta_ZOD[cluster][ray];
                            if (arrivalZenith < minimumArrivalZenith) {
                                continue;
                            }
                            const float delayNanoseconds =
                                calculateBackgroundPathDelayNanoseconds(
                                    rp, cluster, ray,
                                    propagationDelayEnabled);
                            calibration_group_ids.push_back(calibrationGroupId);
                            calibration_delays_ns.push_back(delayNanoseconds);
                            calibration_powers.push_back(rayPower);
                            calibration_aod.push_back(
                                clusters.ray_phi_AOD[cluster][ray]);
                            calibration_zod.push_back(arrivalZenith);
                            calibration_aoa.push_back(
                                clusters.ray_phi_AOA[cluster][ray]);
                            calibration_zoa.push_back(
                                clusters.ray_theta_ZOA[cluster][ray]);
                        }
                    }
                }
            }

            constexpr uint32_t calibrationPathsSchemaVersion = 2u;
            const hid_t calibrationSchemaSpace = H5Screate(H5S_SCALAR);
            saveCalibrationDataset(bgGroup, "calibration_paths_schema_version",
                H5T_NATIVE_UINT32, calibrationSchemaSpace, &calibrationPathsSchemaVersion);
            if (calibrationSchemaSpace >= 0 && H5Sclose(calibrationSchemaSpace) < 0) {
                hdf5ExportFailed = true;
            }

            if (!calibration_group_ids.empty()) {
                const hsize_t pathCount = calibration_group_ids.size();
                const hid_t pathDataspace = H5Screate_simple(1, &pathCount, nullptr);
                const hid_t pathGroup = bgGroup >= 0 ? H5Gcreate2(
                    bgGroup, "calibrationPaths", H5P_DEFAULT, H5P_DEFAULT,
                    H5P_DEFAULT) : static_cast<hid_t>(-1);
                const auto savePathFloat = [&](const char* name, const std::vector<float>& data) {
                    saveCalibrationDataset(pathGroup, name, H5T_NATIVE_FLOAT,
                        pathDataspace, data.data());
                };
                saveCalibrationDataset(pathGroup, "group_id", H5T_NATIVE_UINT32,
                    pathDataspace, calibration_group_ids.data());
                savePathFloat("delay_ns", calibration_delays_ns);
                savePathFloat("power", calibration_powers);
                savePathFloat("aod_deg", calibration_aod);
                savePathFloat("zod_deg", calibration_zod);
                savePathFloat("aoa_deg", calibration_aoa);
                savePathFloat("zoa_deg", calibration_zoa);
                if (pathGroup < 0 || H5Gclose(pathGroup) < 0) {
                    hdf5ExportFailed = true;
                }
                if (pathDataspace < 0 || H5Sclose(pathDataspace) < 0) {
                    hdf5ExportFailed = true;
                }
            }

            if (rpDataspace < 0 || H5Sclose(rpDataspace) < 0) {
                hdf5ExportFailed = true;
            }
            if (bgGroup < 0 || H5Gclose(bgGroup) < 0) {
                hdf5ExportFailed = true;
            }
        }
        
        if (topologyGroup < 0 || H5Gclose(topologyGroup) < 0) {
            hdf5ExportFailed = true;
        }
    }

    // dump simulation and system configuration
    {
        hid_t configGroup = H5Gcreate2(slsH5File, "configuration", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        hid_t scalarSpace = H5Screate(H5S_SCALAR);
        
        // Simulation config
        if (m_simConfig) {
            hid_t simGroup = H5Gcreate2(configGroup, "simulation", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            
            hid_t nPrbDataset = H5Dcreate2(simGroup, "n_prb", H5T_NATIVE_INT, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(nPrbDataset, H5T_NATIVE_INT, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_simConfig->n_prb);
            H5Dclose(nPrbDataset);
            
            hid_t fftSizeDataset = H5Dcreate2(simGroup, "fft_size", H5T_NATIVE_INT, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(fftSizeDataset, H5T_NATIVE_INT, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_simConfig->fft_size);
            H5Dclose(fftSizeDataset);
            
            hid_t centerFreqDataset = H5Dcreate2(simGroup, "center_freq_hz", H5T_NATIVE_FLOAT, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(centerFreqDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_simConfig->center_freq_hz);
            H5Dclose(centerFreqDataset);
            
            hid_t bandwidthDataset = H5Dcreate2(simGroup, "bandwidth_hz", H5T_NATIVE_FLOAT, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(bandwidthDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_simConfig->bandwidth_hz);
            H5Dclose(bandwidthDataset);
            
            hid_t runModeDataset = H5Dcreate2(simGroup, "run_mode", H5T_NATIVE_INT, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(runModeDataset, H5T_NATIVE_INT, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_simConfig->run_mode);
            H5Dclose(runModeDataset);
            
            hid_t memModeDataset = H5Dcreate2(simGroup, "internal_memory_mode", H5T_NATIVE_INT, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(memModeDataset, H5T_NATIVE_INT, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_simConfig->internal_memory_mode);
            H5Dclose(memModeDataset);
            
            H5Gclose(simGroup);
        }
        
        // System config
        if (m_sysConfig) {
            hid_t sysGroup = H5Gcreate2(configGroup, "system", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            
            // Save system level config parameters
            hid_t isdDataset = H5Dcreate2(sysGroup, "isd", H5T_NATIVE_FLOAT, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(isdDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_sysConfig->isd);
            H5Dclose(isdDataset);
            
            hid_t nSiteDataset = H5Dcreate2(sysGroup, "n_site", H5T_NATIVE_UINT32, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(nSiteDataset, H5T_NATIVE_UINT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_sysConfig->n_site);
            H5Dclose(nSiteDataset);
            
            hid_t nUtDataset = H5Dcreate2(sysGroup, "n_ut", H5T_NATIVE_UINT32, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(nUtDataset, H5T_NATIVE_UINT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_sysConfig->n_ut);
            H5Dclose(nUtDataset);
            
            H5Gclose(sysGroup);
        }
        
        H5Sclose(scalarSpace);
        H5Gclose(configGroup);
    }

    // dump runtime metadata
    {
        hid_t runtimeGroup = H5Gcreate2(slsH5File, "runtimeMetadata", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        hid_t scalarSpace = H5Screate(H5S_SCALAR);
        
        hid_t refTimeDataset = H5Dcreate2(runtimeGroup, "refTime", H5T_NATIVE_DOUBLE, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(refTimeDataset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_refTime);
        H5Dclose(refTimeDataset);
        
        hid_t randSeedDataset = H5Dcreate2(runtimeGroup, "randSeed", H5T_NATIVE_UINT32, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(randSeedDataset, H5T_NATIVE_UINT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_randSeed);
        H5Dclose(randSeedDataset);
        
        hid_t allocLinksDataset = H5Dcreate2(runtimeGroup, "lastAllocatedLinks", H5T_NATIVE_UINT64, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        uint64_t allocLinks = static_cast<uint64_t>(m_lastAllocatedLinks);
        H5Dwrite(allocLinksDataset, H5T_NATIVE_UINT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, &allocLinks);
        H5Dclose(allocLinksDataset);
        
        hid_t allocActiveLinksDataset = H5Dcreate2(runtimeGroup, "lastAllocatedActiveLinks", H5T_NATIVE_UINT64, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        uint64_t allocActiveLinks = static_cast<uint64_t>(m_lastAllocatedActiveLinks);
        H5Dwrite(allocActiveLinksDataset, H5T_NATIVE_UINT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, &allocActiveLinks);
        H5Dclose(allocActiveLinksDataset);
        
        // Spatial bounds
        hid_t maxXDataset = H5Dcreate2(runtimeGroup, "maxX", H5T_NATIVE_FLOAT, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(maxXDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_maxX);
        H5Dclose(maxXDataset);
        
        hid_t minXDataset = H5Dcreate2(runtimeGroup, "minX", H5T_NATIVE_FLOAT, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(minXDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_minX);
        H5Dclose(minXDataset);
        
        hid_t maxYDataset = H5Dcreate2(runtimeGroup, "maxY", H5T_NATIVE_FLOAT, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(maxYDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_maxY);
        H5Dclose(maxYDataset);
        
        hid_t minYDataset = H5Dcreate2(runtimeGroup, "minY", H5T_NATIVE_FLOAT, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(minYDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_minY);
        H5Dclose(minYDataset);
        
        H5Sclose(scalarSpace);
        H5Gclose(runtimeGroup);
    }

    // dump common link parameters (critical for analysis)
    {
        hid_t cmnLinkGroup = H5Gcreate2(slsH5File, "commonLinkParams", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        hid_t scalarSpace = H5Screate(H5S_SCALAR);
        
        // Array dataspace for [3] arrays (NLOS, LOS, O2I)
        hsize_t arrayDims[1] = {3};
        hid_t arraySpace = H5Screate_simple(1, arrayDims, nullptr);
        
        // Large-scale parameters
        hid_t muLgDsDataset = H5Dcreate2(cmnLinkGroup, "mu_lgDS", H5T_NATIVE_FLOAT, arraySpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(muLgDsDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, m_cmnLinkParams.mu_lgDS);
        H5Dclose(muLgDsDataset);
        
        hid_t sigmaLgDsDataset = H5Dcreate2(cmnLinkGroup, "sigma_lgDS", H5T_NATIVE_FLOAT, arraySpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(sigmaLgDsDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, m_cmnLinkParams.sigma_lgDS);
        H5Dclose(sigmaLgDsDataset);
        
        hid_t muLgAsdDataset = H5Dcreate2(cmnLinkGroup, "mu_lgASD", H5T_NATIVE_FLOAT, arraySpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(muLgAsdDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, m_cmnLinkParams.mu_lgASD);
        H5Dclose(muLgAsdDataset);
        
        hid_t muLgAsaDataset = H5Dcreate2(cmnLinkGroup, "mu_lgASA", H5T_NATIVE_FLOAT, arraySpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(muLgAsaDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, m_cmnLinkParams.mu_lgASA);
        H5Dclose(muLgAsaDataset);
        
        hid_t muLgZsaDataset = H5Dcreate2(cmnLinkGroup, "mu_lgZSA", H5T_NATIVE_FLOAT, arraySpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(muLgZsaDataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, m_cmnLinkParams.mu_lgZSA);
        H5Dclose(muLgZsaDataset);
        
        // Key system parameters
        hid_t nLinkDataset = H5Dcreate2(cmnLinkGroup, "nLink", H5T_NATIVE_UINT32, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(nLinkDataset, H5T_NATIVE_UINT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_cmnLinkParams.nLink);
        H5Dclose(nLinkDataset);
        
        hid_t nUeAntDataset = H5Dcreate2(cmnLinkGroup, "nUeAnt", H5T_NATIVE_UINT16, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(nUeAntDataset, H5T_NATIVE_UINT16, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_cmnLinkParams.nUeAnt);
        H5Dclose(nUeAntDataset);
        
        hid_t nBsAntDataset = H5Dcreate2(cmnLinkGroup, "nBsAnt", H5T_NATIVE_UINT16, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(nBsAntDataset, H5T_NATIVE_UINT16, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_cmnLinkParams.nBsAnt);
        H5Dclose(nBsAntDataset);
        
        hid_t lambda0Dataset = H5Dcreate2(cmnLinkGroup, "lambda_0", H5T_NATIVE_FLOAT, scalarSpace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(lambda0Dataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_cmnLinkParams.lambda_0);
        H5Dclose(lambda0Dataset);
        
        H5Sclose(arraySpace);
        H5Sclose(scalarSpace);
        H5Gclose(cmnLinkGroup);
    }
    
    // Close HDF5 file
    // Dump SystemLevelConfig
    if (m_sysConfig != nullptr) {
        // Create compound datatype for SystemLevelConfig
        hid_t sysConfigType = H5Tcreate(H5T_COMPOUND, sizeof(SystemLevelConfig));
        
        // Add enum for Scenario
        hid_t scenarioEnumType = H5Tenum_create(H5T_NATIVE_INT);
        int scenarioVal;
        scenarioVal = static_cast<int>(Scenario::UMa);
        H5Tenum_insert(scenarioEnumType, "UMa", &scenarioVal);
        scenarioVal = static_cast<int>(Scenario::UMi);
        H5Tenum_insert(scenarioEnumType, "UMi", &scenarioVal);
        scenarioVal = static_cast<int>(Scenario::RMa);
        H5Tenum_insert(scenarioEnumType, "RMa", &scenarioVal);
        
        // Add array types
        hsize_t arrayDim2[1] = {2};
        hid_t floatArray2Type = H5Tarray_create2(H5T_NATIVE_FLOAT, 1, arrayDim2);
        hsize_t arrayDimDropCells[1] = {SystemLevelConfig::kMaxUtDropCells};
        hid_t uintArrayDropCellsType = H5Tarray_create2(H5T_NATIVE_UINT32, 1, arrayDimDropCells);

        // Insert SystemLevelConfig fields
        H5Tinsert(sysConfigType, "scenario", HOFFSET(SystemLevelConfig, scenario), scenarioEnumType);
        H5Tinsert(sysConfigType, "isd", HOFFSET(SystemLevelConfig, isd), H5T_NATIVE_FLOAT);
        H5Tinsert(sysConfigType, "n_site", HOFFSET(SystemLevelConfig, n_site), H5T_NATIVE_UINT32);
        H5Tinsert(sysConfigType, "n_sector_per_site", HOFFSET(SystemLevelConfig, n_sector_per_site), H5T_NATIVE_UINT8);
        H5Tinsert(sysConfigType, "n_ut", HOFFSET(SystemLevelConfig, n_ut), H5T_NATIVE_UINT32);
        H5Tinsert(sysConfigType, "n_ut_drop_cells", HOFFSET(SystemLevelConfig, n_ut_drop_cells), H5T_NATIVE_UINT32);
        H5Tinsert(sysConfigType, "ut_drop_cells", HOFFSET(SystemLevelConfig, ut_drop_cells), uintArrayDropCellsType);
        H5Tinsert(sysConfigType, "ut_drop_option", HOFFSET(SystemLevelConfig, ut_drop_option), H5T_NATIVE_UINT8);
        H5Tinsert(sysConfigType, "ut_cell_2d_dist", HOFFSET(SystemLevelConfig, ut_cell_2d_dist), floatArray2Type);
        H5Tinsert(sysConfigType, "optional_pl_ind", HOFFSET(SystemLevelConfig, optional_pl_ind), H5T_NATIVE_UINT8);
        H5Tinsert(sysConfigType, "o2i_building_penetr_loss_ind", HOFFSET(SystemLevelConfig, o2i_building_penetr_loss_ind), H5T_NATIVE_UINT8);
        H5Tinsert(sysConfigType, "o2i_car_penetr_loss_ind", HOFFSET(SystemLevelConfig, o2i_car_penetr_loss_ind), H5T_NATIVE_UINT8);
        H5Tinsert(sysConfigType, "allow_model_extrapolation", HOFFSET(SystemLevelConfig, allow_model_extrapolation), H5T_NATIVE_UINT8);
        H5Tinsert(sysConfigType, "enable_near_field_effect", HOFFSET(SystemLevelConfig, enable_near_field_effect), H5T_NATIVE_UINT8);
        H5Tinsert(sysConfigType, "enable_non_stationarity", HOFFSET(SystemLevelConfig, enable_non_stationarity), H5T_NATIVE_UINT8);

        // Add array fields for force_los_prob and force_ut_speed
        H5Tinsert(sysConfigType, "force_los_prob", HOFFSET(SystemLevelConfig, force_los_prob), floatArray2Type);
        H5Tinsert(sysConfigType, "force_ut_speed", HOFFSET(SystemLevelConfig, force_ut_speed), floatArray2Type);

        // ST distribution option (needed to interpret ST dropping / per-sector behavior)
        hid_t uint8Array2Type = H5Tarray_create2(H5T_NATIVE_UINT8, 1, arrayDim2);
        H5Tinsert(sysConfigType, "st_distribution_option", HOFFSET(SystemLevelConfig, st_distribution_option), uint8Array2Type);
        
        H5Tinsert(sysConfigType, "force_indoor_ratio", HOFFSET(SystemLevelConfig, force_indoor_ratio), H5T_NATIVE_FLOAT);
        H5Tinsert(sysConfigType, "disable_pl_shadowing", HOFFSET(SystemLevelConfig, disable_pl_shadowing), H5T_NATIVE_UINT8);
        H5Tinsert(sysConfigType, "disable_small_scale_fading", HOFFSET(SystemLevelConfig, disable_small_scale_fading), H5T_NATIVE_UINT8);
        H5Tinsert(sysConfigType, "enable_per_tti_lsp", HOFFSET(SystemLevelConfig, enable_per_tti_lsp), H5T_NATIVE_UINT8);
        H5Tinsert(sysConfigType, "enable_propagation_delay", HOFFSET(SystemLevelConfig, enable_propagation_delay), H5T_NATIVE_UINT8);
        H5Tinsert(sysConfigType, "spatial_consistency_level", HOFFSET(SystemLevelConfig, spatial_consistency_level), H5T_NATIVE_UINT8);
        H5Tinsert(sysConfigType, "crn_fft_memory_budget_gib", HOFFSET(SystemLevelConfig, crn_fft_memory_budget_gib), H5T_NATIVE_UINT16);
        H5Tinsert(sysConfigType, "enable_ue_mobility_wraparound", HOFFSET(SystemLevelConfig, enable_ue_mobility_wraparound), H5T_NATIVE_UINT8);
        H5Tinsert(sysConfigType, "enable_st_mobility_wraparound", HOFFSET(SystemLevelConfig, enable_st_mobility_wraparound), H5T_NATIVE_UINT8);
        
        // ISAC configuration fields
        H5Tinsert(sysConfigType, "isac_type", HOFFSET(SystemLevelConfig, isac_type), H5T_NATIVE_UINT8);
        H5Tinsert(sysConfigType, "n_st", HOFFSET(SystemLevelConfig, n_st), H5T_NATIVE_UINT32);
        H5Tinsert(sysConfigType, "st_target_type", HOFFSET(SystemLevelConfig, st_target_type), H5T_NATIVE_INT);
        H5Tinsert(sysConfigType, "st_rcs_model", HOFFSET(SystemLevelConfig, st_rcs_model), H5T_NATIVE_UINT8);
        H5Tinsert(sysConfigType, "isac_disable_background", HOFFSET(SystemLevelConfig, isac_disable_background), H5T_NATIVE_UINT8);
        H5Tinsert(sysConfigType, "isac_disable_target", HOFFSET(SystemLevelConfig, isac_disable_target), H5T_NATIVE_UINT8);
        H5Tinsert(sysConfigType, "isac_allocation_mode", HOFFSET(SystemLevelConfig, isac_allocation_mode), H5T_NATIVE_UINT8);
        H5Tinsert(sysConfigType, "st_size_ind", HOFFSET(SystemLevelConfig, st_size_ind), H5T_NATIVE_UINT8);

        // Create dataspace and dataset for SystemLevelConfig (single instance)
        hsize_t sysConfigDims[1] = {1};
        hid_t sysConfigDataspace = H5Screate_simple(1, sysConfigDims, nullptr);
        hid_t sysConfigDataset = H5Dcreate2(slsH5File, "systemLevelConfig", sysConfigType, sysConfigDataspace,
                                          H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        
        // Write SystemLevelConfig data
        H5Dwrite(sysConfigDataset, sysConfigType, H5S_ALL, H5S_ALL, H5P_DEFAULT, m_sysConfig);
        
        // Cleanup
        H5Dclose(sysConfigDataset);
        H5Sclose(sysConfigDataspace);
        H5Tclose(floatArray2Type);
        H5Tclose(uintArrayDropCellsType);
        H5Tclose(uint8Array2Type);
        H5Tclose(scenarioEnumType);
        H5Tclose(sysConfigType);
    }

    // Dump SimConfig
    if (m_simConfig != nullptr) {
        // Create compound datatype for SimConfig
        hid_t simConfigType = H5Tcreate(H5T_COMPOUND, sizeof(SimConfig));
        
        // Insert SimConfig fields (note: skipping tx_sig_in pointer as it's not serializable)
        H5Tinsert(simConfigType, "link_sim_ind", HOFFSET(SimConfig, link_sim_ind), H5T_NATIVE_INT);
        H5Tinsert(simConfigType, "center_freq_hz", HOFFSET(SimConfig, center_freq_hz), H5T_NATIVE_FLOAT);
        H5Tinsert(simConfigType, "bandwidth_hz", HOFFSET(SimConfig, bandwidth_hz), H5T_NATIVE_FLOAT);
        H5Tinsert(simConfigType, "sc_spacing_hz", HOFFSET(SimConfig, sc_spacing_hz), H5T_NATIVE_FLOAT);
        H5Tinsert(simConfigType, "fft_size", HOFFSET(SimConfig, fft_size), H5T_NATIVE_INT);
        H5Tinsert(simConfigType, "n_prb", HOFFSET(SimConfig, n_prb), H5T_NATIVE_INT);
        H5Tinsert(simConfigType, "n_prbg", HOFFSET(SimConfig, n_prbg), H5T_NATIVE_INT);
        H5Tinsert(simConfigType, "n_snapshot_per_slot", HOFFSET(SimConfig, n_snapshot_per_slot), H5T_NATIVE_INT);
        H5Tinsert(simConfigType, "run_mode", HOFFSET(SimConfig, run_mode), H5T_NATIVE_INT);
        H5Tinsert(simConfigType, "internal_memory_mode", HOFFSET(SimConfig, internal_memory_mode), H5T_NATIVE_INT);
        H5Tinsert(simConfigType, "freq_convert_type", HOFFSET(SimConfig, freq_convert_type), H5T_NATIVE_INT);
        H5Tinsert(simConfigType, "sc_sampling", HOFFSET(SimConfig, sc_sampling), H5T_NATIVE_INT);
        H5Tinsert(simConfigType, "proc_sig_freq", HOFFSET(SimConfig, proc_sig_freq), H5T_NATIVE_INT);
        H5Tinsert(simConfigType, "h5_dump_level", HOFFSET(SimConfig, h5_dump_level), H5T_NATIVE_UINT8);

        // Create dataspace and dataset for SimConfig (single instance)
        hsize_t simConfigDims[1] = {1};
        hid_t simConfigDataspace = H5Screate_simple(1, simConfigDims, nullptr);
        hid_t simConfigDataset = H5Dcreate2(slsH5File, "simConfig", simConfigType, simConfigDataspace,
                                          H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        
        // Write SimConfig data
        H5Dwrite(simConfigDataset, simConfigType, H5S_ALL, H5S_ALL, H5P_DEFAULT, m_simConfig);
        
        // Cleanup
        H5Dclose(simConfigDataset);
        H5Sclose(simConfigDataspace);
        H5Tclose(simConfigType);
    }

    // dump antenna panel configurations
    if (m_antPanelConfig && !m_antPanelConfig->empty()) {
        // Create compound datatype for AntPanelConfig
        hid_t antPanelType = H5Tcreate(H5T_COMPOUND, sizeof(AntPanelConfig));
        
        // Basic fields
        H5Tinsert(antPanelType, "nAnt", HOFFSET(AntPanelConfig, nAnt), H5T_NATIVE_UINT16);
        H5Tinsert(antPanelType, "nAntPort", HOFFSET(AntPanelConfig, nAntPort), H5T_NATIVE_UINT16);
        H5Tinsert(antPanelType, "antModel", HOFFSET(AntPanelConfig, antModel), H5T_NATIVE_UINT8);
        H5Tinsert(antPanelType, "antennaVirtualEnable",
                  HOFFSET(AntPanelConfig, antennaVirtualEnable), H5T_NATIVE_UINT8);
        H5Tinsert(antPanelType, "antennaVirtualCoeCount",
                  HOFFSET(AntPanelConfig, antennaVirtualCoeCount), H5T_NATIVE_UINT16);
        H5Tinsert(antPanelType, "mechanicalDowntiltDeg",
                  HOFFSET(AntPanelConfig, mechanicalDowntiltDeg), H5T_NATIVE_FLOAT);
        
        // Array types for antenna configuration
        hsize_t antSizeDims[1] = {5};
        hid_t antSizeArrayType = H5Tarray_create2(H5T_NATIVE_UINT16, 1, antSizeDims);
        H5Tinsert(antPanelType, "antSize", HOFFSET(AntPanelConfig, antSize), antSizeArrayType);
        H5Tinsert(antPanelType, "antennaVirtualSize",
                  HOFFSET(AntPanelConfig, antennaVirtualSize), antSizeArrayType);
        
        hsize_t antSpacingDims[1] = {4};
        hid_t antSpacingArrayType = H5Tarray_create2(H5T_NATIVE_FLOAT, 1, antSpacingDims);
        H5Tinsert(antPanelType, "antSpacing", HOFFSET(AntPanelConfig, antSpacing), antSpacingArrayType);
        
        hsize_t antPolarAnglesDims[1] = {2};
        hid_t antPolarAnglesArrayType = H5Tarray_create2(H5T_NATIVE_FLOAT, 1, antPolarAnglesDims);
        H5Tinsert(antPanelType, "antPolarAngles", HOFFSET(AntPanelConfig, antPolarAngles), antPolarAnglesArrayType);
        H5Tinsert(antPanelType, "antennaVirtualSteeringDeg",
                  HOFFSET(AntPanelConfig, antennaVirtualSteeringDeg), antPolarAnglesArrayType);

        hsize_t antennaVirtualCoeDims[2] = {
            AntPanelConfig::MAX_ANTENNA_VIRTUAL_COE, 2};
        hid_t antennaVirtualCoeArrayType = H5Tarray_create2(
            H5T_NATIVE_FLOAT, 2, antennaVirtualCoeDims);
        H5Tinsert(antPanelType, "antennaVirtualCoe",
                  HOFFSET(AntPanelConfig, antennaVirtualCoe), antennaVirtualCoeArrayType);
        
        // Antenna pattern arrays
        hsize_t antThetaDims[1] = {181};
        hid_t antThetaArrayType = H5Tarray_create2(H5T_NATIVE_FLOAT, 1, antThetaDims);
        H5Tinsert(antPanelType, "antTheta", HOFFSET(AntPanelConfig, antTheta), antThetaArrayType);
        
        hsize_t antPhiDims[1] = {360};
        hid_t antPhiArrayType = H5Tarray_create2(H5T_NATIVE_FLOAT, 1, antPhiDims);
        H5Tinsert(antPanelType, "antPhi", HOFFSET(AntPanelConfig, antPhi), antPhiArrayType);
        
        // Create dataspace and dataset for antenna panels
        hsize_t antPanelDims[1] = {m_antPanelConfig->size()};
        hid_t antPanelDataspace = H5Screate_simple(1, antPanelDims, nullptr);
        hid_t antPanelDataset = H5Dcreate2(slsH5File, "antennaPanels", antPanelType, antPanelDataspace,
                                         H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        
        // Write antenna panel data
        H5Dwrite(antPanelDataset, antPanelType, H5S_ALL, H5S_ALL, H5P_DEFAULT, m_antPanelConfig->data());
        
        // Close resources
        H5Dclose(antPanelDataset);
        H5Sclose(antPanelDataspace);
        H5Tclose(antPhiArrayType);
        H5Tclose(antThetaArrayType);
        H5Tclose(antennaVirtualCoeArrayType);
        H5Tclose(antPolarAnglesArrayType);
        H5Tclose(antSpacingArrayType);
        H5Tclose(antSizeArrayType);
        H5Tclose(antPanelType);
    }

    if (H5Fclose(slsH5File) < 0) {
        hdf5ExportFailed = true;
    }
    if (hdf5ExportFailed) {
        throw std::runtime_error("Failed to save HDF5 file: " + outFilename);
    }
    printf("SLS channel data saved to: %s\n", outFilename.c_str());
}



template <typename Tscalar, typename Tcomplex>
gpu3gppchan::slsChan<Tscalar, Tcomplex>::~slsChan() noexcept
{
    releaseOwnedMemory();
}

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::releaseOwnedMemory() noexcept
{
    const bool cpuOnly = (m_simConfig && m_simConfig->cpu_only_mode == 1);
    if (!cpuOnly && !detail::isImplicitCrnStreamHandle(
            reinterpret_cast<std::uintptr_t>(m_strm))) {
        // Finish queued consumers before releasing channel or CRN storage.
        CHECK_CURESULT_NOEXCEPT(cuStreamSynchronize(m_strm));
    }
    m_spatialCrn.reset();
    const auto releaseDevice = [](auto*& pointer) noexcept {
        if (pointer) {
            CHECK_CURESULT_NOEXCEPT(cuMemFree(reinterpret_cast<CUdeviceptr>(pointer)));
            pointer = nullptr;
        }
    };
    const auto releaseHost = [](auto*& pointer) noexcept {
        std::free(pointer);
        pointer = nullptr;
    };
    if (!cpuOnly) {
        releaseDevice(m_d_cellParams);
        releaseDevice(m_d_utParams);
        releaseDevice(m_d_dopplerDisplacement);
        releaseDevice(m_d_losDopplerOrigin);
        releaseDevice(m_d_utWrappedThisRun);
        releaseDevice(m_d_sysConfig);
        releaseDevice(m_d_simConfig);
        releaseDevice(m_d_cmnLinkParams);
        releaseDevice(m_d_linkParams);
        releaseDevice(m_d_clusterParams);
        releaseDevice(m_d_losOverride);
        releaseDevice(m_d_antPanelConfigs);
        releaseDevice(m_d_activeLinkParams);
        releaseDevice(m_d_curandStates);
        releaseDevice(m_d_previousLinkCurandStates);
        releaseDevice(m_d_stParams);
        releaseDevice(m_d_spstParams);
        releaseDevice(m_d_spstOffsets);
        releaseDevice(m_d_sensingChannelRCS);
    }
    if (m_simConfig) {
        if (m_simConfig->internal_memory_mode >= 1) {
            if (cpuOnly) {
                releaseHost(m_cirCoe);
                releaseHost(m_cirNormDelay);
                releaseHost(m_cirNtaps);
            } else {
                releaseDevice(m_cirCoe);
                releaseDevice(m_cirNormDelay);
                releaseDevice(m_cirNtaps);
            }
        }
        if (m_simConfig->internal_memory_mode == 2) {
            if (cpuOnly) {
                releaseHost(m_freqChanPrbg);
                releaseHost(m_freqChanSc);
            } else {
                releaseDevice(m_freqChanPrbg);
                releaseDevice(m_freqChanSc);
            }
        }
        if (cpuOnly) { releaseHost(m_rxSigOut); }
        else { releaseDevice(m_rxSigOut); }
    }
}

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::allocateStaticGpuMem()
{
    if (m_simConfig && m_simConfig->cpu_only_mode == 1) {
        // Initialize additional GPU pointers to nullptr for CPU-only mode
        m_d_cellParams = nullptr;
        m_d_utParams = nullptr;
        m_d_utWrappedThisRun = nullptr;
        m_d_sysConfig = nullptr;
        m_d_simConfig = nullptr;
        m_d_cmnLinkParams = nullptr;
        m_d_linkParams = nullptr;
        m_d_clusterParams = nullptr;
        m_d_losOverride = nullptr;
        m_d_antPanelConfigs = nullptr;
        m_d_activeLinkParams = nullptr;
        m_d_curandStates = nullptr;
        m_d_stParams = nullptr;
        m_d_spstParams = nullptr;
        m_d_spstOffsets = nullptr;
        m_d_sensingChannelRCS = nullptr;
        m_maxCurandStates = 0;
        return;
    }
    // Allocate additional GPU memory for static allocations used in calLinkParamGPU
    CHECK_CUDAERROR(cudaMalloc((void**)&m_d_cellParams, m_topology.cellParams.size() * sizeof(CellParam)));
    CHECK_CUDAERROR(cudaMalloc((void**)&m_d_utParams, m_topology.utParams.size() * sizeof(UtParam)));
    CUdeviceptr displacementAllocation{};
    CHECK_CURESULT(cuMemAlloc(&displacementAllocation,
        m_dopplerDisplacement.size() * sizeof(double3)));
    m_d_dopplerDisplacement = reinterpret_cast<double3*>(displacementAllocation);
    CUdeviceptr losOriginAllocation{};
    CHECK_CURESULT(cuMemAlloc(&losOriginAllocation,
        m_losDopplerOrigin.size() * sizeof(double3)));
    m_d_losDopplerOrigin = reinterpret_cast<double3*>(losOriginAllocation);
    CHECK_CURESULT(cuMemcpyHtoDAsync(
        reinterpret_cast<CUdeviceptr>(m_d_dopplerDisplacement),
        m_dopplerDisplacement.data(), m_dopplerDisplacement.size() * sizeof(double3), m_strm));
    CHECK_CURESULT(cuMemcpyHtoDAsync(
        reinterpret_cast<CUdeviceptr>(m_d_losDopplerOrigin),
        m_losDopplerOrigin.data(), m_losDopplerOrigin.size() * sizeof(double3), m_strm));
    CUdeviceptr utWrappedThisRunAllocation{};
    CHECK_CURESULT(cuMemAlloc(
        &utWrappedThisRunAllocation,
        m_utWrappedThisRun.size() * sizeof(uint8_t)));
    m_d_utWrappedThisRun = reinterpret_cast<uint8_t*>(utWrappedThisRunAllocation);
    CHECK_CUDAERROR(cudaMalloc((void**)&m_d_sysConfig, sizeof(SystemLevelConfig)));
    CHECK_CUDAERROR(cudaMalloc((void**)&m_d_simConfig, sizeof(SimConfig)));
    CHECK_CUDAERROR(cudaMalloc((void**)&m_d_cmnLinkParams, sizeof(CmnLinkParams)));
    // Allocate for site-UT pairs (co-sited sectors share link parameters)
    CHECK_CUDAERROR(cudaMalloc((void**)&m_d_linkParams, m_topology.nSite * m_sysConfig->n_ut * sizeof(LinkParams)));
    // Allocate cluster parameters for site-UT pairs (co-sited sectors share cluster parameters)
    CHECK_CUDAERROR(cudaMalloc((void**)&m_d_clusterParams, m_topology.nSite * m_sysConfig->n_ut * sizeof(ClusterParams)));
    // Copy static data to GPU
    CHECK_CUDAERROR(cudaMemcpyAsync(m_d_cellParams, m_topology.cellParams.data(), m_topology.cellParams.size() * sizeof(CellParam), cudaMemcpyHostToDevice, m_strm));
    CHECK_CUDAERROR(cudaMemcpyAsync(m_d_utParams, m_topology.utParams.data(), m_topology.utParams.size() * sizeof(UtParam), cudaMemcpyHostToDevice, m_strm));
    CHECK_CURESULT(cuMemcpyHtoDAsync(
        reinterpret_cast<CUdeviceptr>(m_d_utWrappedThisRun),
        m_utWrappedThisRun.data(),
        m_utWrappedThisRun.size() * sizeof(uint8_t),
        m_strm));
    CHECK_CUDAERROR(cudaMemcpyAsync(m_d_sysConfig, m_sysConfig, sizeof(SystemLevelConfig), cudaMemcpyHostToDevice, m_strm));
    CHECK_CUDAERROR(cudaMemcpyAsync(m_d_simConfig, m_simConfig, sizeof(SimConfig), cudaMemcpyHostToDevice, m_strm));

    // Allocate additional memory for small-scale functions
    CHECK_CUDAERROR(cudaMalloc((void**)&m_d_antPanelConfigs, m_antPanelConfig->size() * sizeof(AntPanelConfig)));
    CHECK_CURESULT(cuMemcpyHtoDAsync(
        reinterpret_cast<CUdeviceptr>(m_d_antPanelConfigs), m_antPanelConfig->data(),
        m_antPanelConfig->size() * sizeof(AntPanelConfig), m_strm));
    // Note: m_d_activeLinkParams will be allocated dynamically as its size depends on active links
    m_d_activeLinkParams = nullptr;
    
    // Link kernels retain advancing Philox states. Spatial fields use separate
    // counter-based draws and do not contribute to this allocation.
    constexpr std::uint32_t maxThreadsPerKernel = 1024;
    constexpr std::uint32_t threadsPerBlock = 256;
    const std::uint64_t sites = m_topology.nSite;
    const std::uint64_t uts = m_topology.nUT;
    const auto maxBlocks = std::max({sites * ((uts + 511) / 512), sites * uts,
        static_cast<std::uint64_t>(m_simConfig->n_snapshot_per_slot)});
    const auto stateCount = maxBlocks * maxThreadsPerKernel;
    if (stateCount == 0 || stateCount > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("Link RNG state count is outside the supported range");
    }
    m_maxCurandStates = static_cast<std::uint32_t>(stateCount);

    // Allocate SlsCurandState array
    CUdeviceptr curandStatesAllocation{};
    CHECK_CURESULT(cuMemAlloc(
        &curandStatesAllocation, static_cast<std::size_t>(m_maxCurandStates) * sizeof(SlsCurandState)));
    m_d_curandStates = reinterpret_cast<SlsCurandState*>(curandStatesAllocation);
    // Both link and cluster kernels index site * paddedUts + uid and return
    // before accessing the RNG for uid >= nUT. Cover both launch shapes.
    const auto linkThreadsPerBlock = std::min<std::uint64_t>(maxLinkParamThreadsPerBlock, uts);
    const auto clusterThreadsPerBlock = std::min<std::uint64_t>(maxClusterRayThreadsPerBlock, uts);
    const auto linkPaddedUts = ((uts + linkThreadsPerBlock - 1) / linkThreadsPerBlock) * linkThreadsPerBlock;
    const auto clusterPaddedUts = ((uts + clusterThreadsPerBlock - 1) / clusterThreadsPerBlock) * clusterThreadsPerBlock;
    const auto paddedUts = std::max(linkPaddedUts, clusterPaddedUts);
    m_linkParamCurandStateCount = static_cast<std::size_t>((sites - 1) * paddedUts + uts);
    CUdeviceptr previousLinkCurandStatesAllocation{};
    CHECK_CURESULT(cuMemAlloc(
        &previousLinkCurandStatesAllocation, m_linkParamCurandStateCount * sizeof(SlsCurandState)));
    m_d_previousLinkCurandStates = reinterpret_cast<SlsCurandState*>(previousLinkCurandStatesAllocation);
    
    // Initialize SlsCurandState array with unique seeds
    const uint32_t numBlocks = static_cast<std::uint32_t>((stateCount + threadsPerBlock - 1) / threadsPerBlock);
    CUfunction initializeRandom{};
    CHECK_CUDAERROR(cudaGetFuncBySymbol(
        &initializeRandom, reinterpret_cast<const void*>(initCurandStatesKernel)));
    void* randomArgs[] = {&m_d_curandStates, &m_maxCurandStates, &m_randSeed};
    CHECK_CURESULT(cuLaunchKernel(initializeRandom, numBlocks, 1, 1,
        threadsPerBlock, 1, 1, 0, m_strm, randomArgs, nullptr));
    
    std::printf("Link RNG: %u Philox states, %zu bytes\n",
        m_maxCurandStates, static_cast<std::size_t>(m_maxCurandStates) * sizeof(SlsCurandState));
}

template <typename Tscalar, typename Tcomplex>
uint32_t gpu3gppchan::slsChan<Tscalar, Tcomplex>::getEffectiveMaxTaps() const
{
    uint32_t taps = N_MAX_TAPS;
    if (m_sysConfig && m_sysConfig->isac_type > 0) {
        IsacCirConfig isacCfg{};
        uint32_t totalSpst = 0;
        for (const auto& st : m_topology.stParams) {
            totalSpst += st.n_spst;
        }
        isacCfg.n_spst_total = totalSpst;
        isacCfg.n_st = m_topology.nST;
        isacCfg.is_monostatic = (m_sysConfig->isac_type == 1);
        isacCfg.isac_enabled = true;
        // bg_max_taps stays at 24 for per-component tap count calculation
        isacCfg.updateTotalMaxTaps();
        taps = isacCfg.getEffectiveMaxTaps();
    }
    return taps;
}

template <typename Tscalar, typename Tcomplex>
bool gpu3gppchan::slsChan<Tscalar, Tcomplex>::antennaVirtualizationEnabled() const
{
    if (m_antPanelConfig == nullptr) {
        return false;
    }
    return std::any_of(m_antPanelConfig->begin(), m_antPanelConfig->end(),
                       [](const AntPanelConfig& panel) {
                           return panel.antennaVirtualEnable != 0;
                       });
}

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::allocateDynamicGpuMem(uint32_t nLinks)
{

    // Determine effective taps for allocation (ISAC can require more than N_MAX_TAPS)
    const uint32_t maxTaps = getEffectiveMaxTaps();

    // Determine effective antenna dims (ISAC monostatic may need larger arrays)
    uint32_t effTxAnt = m_cmnLinkParams.nBsAnt;
    uint32_t effRxAnt = m_cmnLinkParams.nUeAnt;
    if (m_sysConfig && m_sysConfig->isac_type == 1 && !m_targetChannelParams.monostaticRefPoints.empty()) {
        const auto& ref = m_targetChannelParams.monostaticRefPoints.front();
        effTxAnt = (*m_antPanelConfig)[ref.stx_ant_panel_idx].nAnt;
        effRxAnt = (*m_antPanelConfig)[ref.srx_ant_panel_idx].nAnt;
    }

    // Only allocate if link count grows or tap budget grows (antenna growth just increases stride)
    if (nLinks <= m_lastAllocatedLinks && maxTaps <= m_lastAllocatedMaxTaps && effTxAnt == m_effectiveBsAnt && effRxAnt == m_effectiveUeAnt) {
        return;
    }
    const size_t allocationLinks = std::max<size_t>(m_lastAllocatedLinks, nLinks);

    if (m_simConfig && m_simConfig->cpu_only_mode == 1) {
        // Separate owners keep every old buffer valid if any later allocation
        // fails. A failed growth must throw before run() publishes new views.
        using HostAllocation = std::unique_ptr<void, decltype(&std::free)>;
        const auto allocate = [](size_t bytes) {
            HostAllocation pointer{std::malloc(bytes), &std::free};
            if (!pointer) { throw std::bad_alloc{}; }
            return pointer;
        };
        HostAllocation nextCirCoe{nullptr, &std::free};
        HostAllocation nextCirNormDelay{nullptr, &std::free};
        HostAllocation nextCirNtaps{nullptr, &std::free};
        HostAllocation nextFreqChanPrbg{nullptr, &std::free};
        HostAllocation nextFreqChanSc{nullptr, &std::free};
        const size_t antennaSnapshots = allocationLinks * m_simConfig->n_snapshot_per_slot *
            effRxAnt * effTxAnt;
        if (m_simConfig->internal_memory_mode >= 1) {
            nextCirCoe = allocate(antennaSnapshots * maxTaps * sizeof(Tcomplex));
            nextCirNormDelay = allocate(allocationLinks * maxTaps * sizeof(uint16_t));
            nextCirNtaps = allocate(allocationLinks * sizeof(uint16_t));
        }
        if (m_simConfig->internal_memory_mode == 2) {
            const int runMode = m_simConfig->run_mode;
            if (runMode == 1 || runMode == 3) {
                nextFreqChanPrbg = allocate(antennaSnapshots * m_simConfig->n_prbg * sizeof(Tcomplex));
            }
            if (runMode == 2 || runMode == 3 || runMode == 4) {
                const size_t subcarriers = runMode == 4 ? m_simConfig->fft_size : m_simConfig->n_prb * 12;
                nextFreqChanSc = allocate(antennaSnapshots * subcarriers * sizeof(Tcomplex));
            }
        }
        if (nextCirNtaps) {
            std::memset(nextCirNtaps.get(), 0, allocationLinks * sizeof(uint16_t));
        }
        const auto publish = [](auto*& current, auto& pending) noexcept {
            auto* previous = current;
            current = static_cast<std::remove_reference_t<decltype(current)>>(pending.release());
            pending.reset(previous);
        };
        if (m_simConfig->internal_memory_mode >= 1) {
            publish(m_cirCoe, nextCirCoe);
            publish(m_cirNormDelay, nextCirNormDelay);
            publish(m_cirNtaps, nextCirNtaps);
        }
        if (m_simConfig->internal_memory_mode == 2) {
            publish(m_freqChanPrbg, nextFreqChanPrbg);
            publish(m_freqChanSc, nextFreqChanSc);
        }
        m_lastAllocatedLinks = allocationLinks;
        m_lastAllocatedMaxTaps = maxTaps;
        m_effectiveBsAnt = effTxAnt;
        m_effectiveUeAnt = effRxAnt;
        return;
    }

    // Keep the published buffers and allocation cache intact until every
    // replacement allocation and its initialization have succeeded. Temporary
    // owners release partial replacements when an allocation throws.
    struct DeviceRelease final {
        void operator()(void* pointer) const noexcept
        {
            if (pointer != nullptr) {
                CHECK_CURESULT_NOEXCEPT(cuMemFree(reinterpret_cast<CUdeviceptr>(pointer)));
            }
        }
    };
    using DeviceAllocation = std::unique_ptr<void, DeviceRelease>;
    const auto allocate = [](size_t bytes) {
        CUdeviceptr pointer{};
        CHECK_CURESULT(cuMemAlloc(&pointer, bytes));
        return DeviceAllocation{reinterpret_cast<void*>(pointer)};
    };
    auto nextActiveLinks = allocate(allocationLinks * sizeof(activeLink<Tcomplex>));
    DeviceAllocation nextCirCoe;
    DeviceAllocation nextCirNormDelay;
    DeviceAllocation nextCirNtaps;
    DeviceAllocation nextFreqChanPrbg;
    DeviceAllocation nextFreqChanSc;
    const size_t antennaSnapshots = allocationLinks * m_simConfig->n_snapshot_per_slot *
        effRxAnt * effTxAnt;
    if (m_simConfig->internal_memory_mode >= 1) {
        nextCirCoe = allocate(antennaSnapshots * maxTaps * sizeof(Tcomplex));
        nextCirNormDelay = allocate(allocationLinks * maxTaps * sizeof(uint16_t));
        nextCirNtaps = allocate(allocationLinks * sizeof(uint16_t));
    }
    if (m_simConfig->internal_memory_mode == 2) {
        const int runMode = m_simConfig->run_mode;
        if (runMode == 1 || runMode == 3) {
            nextFreqChanPrbg = allocate(antennaSnapshots * m_simConfig->n_prbg * sizeof(Tcomplex));
        }
        if (runMode == 2 || runMode == 3 || runMode == 4) {
            const size_t subcarriers = runMode == 4 ? m_simConfig->fft_size : m_simConfig->n_prb * 12;
            nextFreqChanSc = allocate(antennaSnapshots * subcarriers * sizeof(Tcomplex));
        }
    }
    if (nextCirNtaps) {
        CHECK_CURESULT(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(nextCirNtaps.get()),
            0, allocationLinks * sizeof(uint16_t), m_strm));
    }
    // Complete initialization and any earlier consumers before replacing storage.
    CHECK_CURESULT(cuStreamSynchronize(m_strm));
    const auto publish = [](auto*& current, auto& pending) noexcept {
        auto* previous = current;
        current = static_cast<std::remove_reference_t<decltype(current)>>(pending.release());
        pending.reset(previous);
    };
    publish(m_d_activeLinkParams, nextActiveLinks);
    if (m_simConfig->internal_memory_mode >= 1) {
        publish(m_cirCoe, nextCirCoe);
        publish(m_cirNormDelay, nextCirNormDelay);
        publish(m_cirNtaps, nextCirNtaps);
    }
    if (m_simConfig->internal_memory_mode == 2) {
        publish(m_freqChanPrbg, nextFreqChanPrbg);
        publish(m_freqChanSc, nextFreqChanSc);
    }
    m_lastAllocatedLinks = allocationLinks;
    m_lastAllocatedMaxTaps = maxTaps;
    m_effectiveBsAnt = effTxAnt;
    m_effectiveUeAnt = effRxAnt;

}

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::restoreActiveLinkViews(
    const uint32_t maxTaps) noexcept
{
    if (m_simConfig->internal_memory_mode == 0) { return; }
    const uint32_t effRxAnt = m_effectiveUeAnt > 0 ? m_effectiveUeAnt : m_cmnLinkParams.nUeAnt;
    const uint32_t effTxAnt = m_effectiveBsAnt > 0 ? m_effectiveBsAnt : m_cmnLinkParams.nBsAnt;
    const size_t antennaSamples = static_cast<size_t>(m_simConfig->n_snapshot_per_slot) *
        effRxAnt * effTxAnt;
    const size_t scPerLink = m_simConfig->run_mode == 4 ?
        m_simConfig->fft_size : m_simConfig->n_prb * 12;
    for (auto& link : m_activeLinkParams) {
        const size_t row = link.linkIdx;
        link.cirCoe = m_cirCoe ? m_cirCoe + row * antennaSamples * maxTaps : nullptr;
        link.cirNormDelay = m_cirNormDelay ? m_cirNormDelay + row * maxTaps : nullptr;
        link.cirNtaps = m_cirNtaps ? m_cirNtaps + row : nullptr;
        if (m_simConfig->internal_memory_mode == 2) {
            link.freqChanPrbg = m_freqChanPrbg ?
                m_freqChanPrbg + row * antennaSamples * m_simConfig->n_prbg : nullptr;
            link.freqChanSc = m_freqChanSc ?
                m_freqChanSc + row * antennaSamples * scPerLink : nullptr;
        }
    }
    size_t firstRow = 0;
    for (size_t cell = 0; cell < m_activeUt.size(); ++cell) {
        if (m_activeUt[cell].empty()) { continue; }
        const auto& link = m_activeLinkParams[firstRow];
        m_cirCoePerCell[cell] = link.cirCoe;
        m_cirNormDelayPerCell[cell] = link.cirNormDelay;
        m_cirNtapsPerCell[cell] = link.cirNtaps;
        if (m_simConfig->internal_memory_mode == 2) {
            m_freqChanPrbgPerCell[cell] = link.freqChanPrbg;
            m_freqChanScPerCell[cell] = link.freqChanSc;
        }
        firstRow += m_activeUt[cell].size();
    }
}

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::updateActiveLinkInd(
    const std::vector<uint16_t>& activeCell,
    const std::vector<std::vector<uint16_t>>& activeUt,
    const std::vector<activeLink<Tcomplex>>& previousLinks, const bool uploadGpu) {
    
#ifdef SLS_DEBUG_
    // Debug: Print input parameters
    printf("DEBUG: updateActiveLinkInd called with:\n");
    printf("  activeCell.size(): %zu\n", activeCell.size());
    printf("  activeUt.size(): %zu\n", activeUt.size());
    for (size_t i = 0; i < activeCell.size() && i < 10; i++) {
        printf("  activeCell[%zu]: %u\n", i, activeCell[i]);
    }
#endif
    
    // Use effective taps (ISAC may require more than N_MAX_TAPS)
    const uint32_t maxTaps = getEffectiveMaxTaps();
    
    // Clear the existing active link parameters
    m_activeLinkParams.clear();
    
    // Expand omitted selectors so the cell and UT lists are always aligned.
    m_activeCell = activeCell;
    m_activeUt = activeUt;

    if (m_activeCell.empty()) {
#ifdef SLS_DEBUG_
        printf("DEBUG: activeCell is empty, selecting all %u sectors\n", m_topology.nSector);
#endif
        m_activeCell.reserve(m_topology.nSector);
        for (uint16_t cid = 0; cid < m_topology.nSector; ++cid) {
            m_activeCell.push_back(cid);
        }
    }

    if (m_activeUt.empty()) {
        std::vector<uint16_t> allUts(m_topology.nUT);
        std::iota(allUts.begin(), allUts.end(), uint16_t{0});
        m_activeUt.assign(m_activeCell.size(), allUts);
    }

    if (m_activeCell.size() != m_activeUt.size()) {
        throw std::invalid_argument("Expanded active cell and UT selectors are not aligned");
    }

#ifdef SLS_DEBUG_
    printf("DEBUG: Active cells: [");
    for (size_t i = 0; i < m_activeCell.size(); ++i) {
        printf("%u", m_activeCell[i]);
        if (i + 1 < m_activeCell.size()) printf(", ");
    }
    printf("]\n");
    printf("DEBUG: Active UTs: [");
    for (size_t i = 0; i < m_activeUt.size(); ++i) {
        printf("{");
        for (size_t j = 0; j < m_activeUt[i].size(); ++j) {
            printf("%u", m_activeUt[i][j]);
            if (j + 1 < m_activeUt[i].size()) printf(", ");
        }
        printf("}");
        if (i + 1 < m_activeUt.size()) printf(", ");
    }
    printf("]\n");
#endif
    
    // Initialize per-cell pointer vectors for internal memory mode
    if (m_simConfig->internal_memory_mode >= 1) {
        m_cirCoePerCell.clear();
        m_cirNormDelayPerCell.clear();
        m_cirNtapsPerCell.clear();
        
        m_cirCoePerCell.resize(m_activeCell.size(), nullptr);
        m_cirNormDelayPerCell.resize(m_activeCell.size(), nullptr);
        m_cirNtapsPerCell.resize(m_activeCell.size(), nullptr);
        
        // Only clear CFR vectors for mode 2 (internal CFR)
        // For mode 1, CFR vectors contain external pointers set in run() - don't clear them!
        if (m_simConfig->internal_memory_mode == 2) {
            m_freqChanPrbgPerCell.clear();
            m_freqChanScPerCell.clear();
            
            m_freqChanPrbgPerCell.resize(m_activeCell.size(), nullptr);
            m_freqChanScPerCell.resize(m_activeCell.size(), nullptr);
        }
        
#ifdef SLS_DEBUG_
        printf("DEBUG: Initialized per-cell pointer vectors for %zu cells (mode %d)\n", 
               m_activeCell.size(), m_simConfig->internal_memory_mode);
        printf("  CIR vectors cleared and resized\n");
        if (m_simConfig->internal_memory_mode == 2) {
            printf("  CFR vectors cleared and resized (mode 2)\n");
        } else {
            printf("  CFR vectors preserved from external setup (mode 1)\n");
        }
#endif
    }
    
    // Otherwise, create links between active cells and their corresponding active UTs
#ifdef SLS_DEBUG_
    printf("DEBUG: Processing active cells and UTs\n");
#endif
    uint32_t linkIdx = 0;
    for (size_t i = 0; i < m_activeCell.size(); ++i) {
        uint16_t cid = m_activeCell[i];
#ifdef SLS_DEBUG_
        printf("DEBUG: Processing cell %zu (cid=%u)\n", i, cid);
#endif
        
        // Check if we have active UTs for this cell
        if (i < m_activeUt.size() && !m_activeUt[i].empty()) {
#ifdef SLS_DEBUG_
            printf("DEBUG: Cell %u has %zu active UTs, starting at linkIdx=%u\n", cid, m_activeUt[i].size(), linkIdx);
#endif
            
            // Set per-cell pointers for internal memory mode
            if (m_simConfig->internal_memory_mode >= 1) {
                // Set CIR pointers to the appropriate positions in contiguous buffers
                // Use configured monostatic sensing antenna counts when available.
                const uint32_t effRxAnt = (m_effectiveUeAnt > 0) ? m_effectiveUeAnt : m_cmnLinkParams.nUeAnt;
                const uint32_t effTxAnt = (m_effectiveBsAnt > 0) ? m_effectiveBsAnt : m_cmnLinkParams.nBsAnt;
                if (m_cirCoe) {
                    const size_t cirCoeOffset = linkIdx * m_simConfig->n_snapshot_per_slot * 
                                              effRxAnt * effTxAnt * maxTaps;
                    m_cirCoePerCell[i] = m_cirCoe + cirCoeOffset;
                }
                
                if (m_cirNormDelay) {
                    const size_t cirNormDelayOffset = linkIdx * maxTaps;
                    m_cirNormDelayPerCell[i] = m_cirNormDelay + cirNormDelayOffset;
                }
                
                if (m_cirNtaps) {
                    const size_t cirNtapsOffset = linkIdx;
                    m_cirNtapsPerCell[i] = m_cirNtaps + cirNtapsOffset;
                }
                
                // Handle CFR buffers for mode 2
                if (m_simConfig->internal_memory_mode >= 2) {
                    if (m_freqChanPrbg) {
                        const size_t freqChanPrbgOffset = linkIdx * m_simConfig->n_snapshot_per_slot * 
                                                         effRxAnt * effTxAnt * m_simConfig->n_prbg;
                        m_freqChanPrbgPerCell[i] = m_freqChanPrbg + freqChanPrbgOffset;
                    }
                    
                    if (m_freqChanSc) {
                        uint32_t scPerLink = (m_simConfig->run_mode == 4) ? m_simConfig->fft_size : (m_simConfig->n_prb * 12);
                        const size_t freqChanScOffset = linkIdx * m_simConfig->n_snapshot_per_slot * 
                                                       effRxAnt * effTxAnt * scPerLink;
                        m_freqChanScPerCell[i] = m_freqChanSc + freqChanScOffset;
                    }
                }
                
#ifdef SLS_DEBUG_
                printf("DEBUG: Set per-cell pointers for cell %u (array idx %zu):\n", cid, i);
                printf("  m_cirCoePerCell[%zu] = %p (offset: %zu links)\n", i, (void*)m_cirCoePerCell[i], linkIdx);
                printf("  m_cirNormDelayPerCell[%zu] = %p\n", i, (void*)m_cirNormDelayPerCell[i]);
                printf("  m_cirNtapsPerCell[%zu] = %p\n", i, (void*)m_cirNtapsPerCell[i]);
#endif
            }
            
            // Add links for each active UT in this cell
            uint32_t utIdxInCell = 0;  // Track UT index within this cell
            for (uint16_t uid : m_activeUt[i]) {
                uint32_t lspReadIdx = m_topology.cellParams[cid].siteId*m_sysConfig->n_ut + uid;
                
                // Choose memory layout based on internal memory mode
                Tcomplex* cirCoePtr = nullptr;
                uint16_t* cirNormDelayPtr = nullptr;
                uint16_t* cirNtapsPtr = nullptr;
                Tcomplex* freqChanPrbgPtr = nullptr;
                Tcomplex* freqChanScPtr = nullptr;
                const uint32_t effRxAnt = (m_effectiveUeAnt > 0)
                                              ? m_effectiveUeAnt
                                              : m_cmnLinkParams.nUeAnt;
                const uint32_t effTxAnt = (m_effectiveBsAnt > 0)
                                              ? m_effectiveBsAnt
                                              : m_cmnLinkParams.nBsAnt;
                
                if (m_simConfig->internal_memory_mode >= 1) {
                    // Internal modes: Use contiguous storage with global linkIdx offset
                    // Use configured monostatic sensing antenna counts when available.
                    const size_t cirCoeOffset = linkIdx * m_simConfig->n_snapshot_per_slot * effRxAnt * effTxAnt * maxTaps;
                    const size_t cirNormDelayOffset = linkIdx * maxTaps;
                    const size_t cirNtapsOffset = linkIdx;
                    
                    // Bounds checking for internal memory access
                    if (linkIdx >= m_lastAllocatedLinks) {
                        printf("ERROR: linkIdx %u >= m_lastAllocatedLinks %zu for cell %u, UT %u\n", 
                               linkIdx, m_lastAllocatedLinks, cid, uid);
                        throw std::runtime_error("Link index out of bounds");
                    }
                    
                    cirCoePtr = m_cirCoe ? m_cirCoe + cirCoeOffset : nullptr;
                    cirNormDelayPtr = m_cirNormDelay ? m_cirNormDelay + cirNormDelayOffset : nullptr;
                    cirNtapsPtr = m_cirNtaps ? m_cirNtaps + cirNtapsOffset : nullptr;
                    
                    if (m_simConfig->internal_memory_mode == 2) {
                        // Mode 2: Internal CFR as well
                        size_t freqChanPrbgOffset = 0, freqChanScOffset = 0;
                        if (m_freqChanPrbg) {
                            freqChanPrbgOffset = linkIdx * m_simConfig->n_snapshot_per_slot * effRxAnt * effTxAnt * m_simConfig->n_prbg;
                            freqChanPrbgPtr = m_freqChanPrbg + freqChanPrbgOffset;
                        }
                        if (m_freqChanSc) {
                            // Calculate offset based on run mode: mode 2/3 uses n_prb*12, mode 4 uses fft_size
                            uint32_t scPerLink = (m_simConfig->run_mode == 4) ? m_simConfig->fft_size : (m_simConfig->n_prb * 12);
                            freqChanScOffset = linkIdx * m_simConfig->n_snapshot_per_slot * effRxAnt * effTxAnt * scPerLink;
                            freqChanScPtr = m_freqChanSc + freqChanScOffset;
                        }
                    } else {
                        // Mode 1: External CFR (use per-cell if provided)
                        if (i < m_freqChanPrbgPerCell.size() && m_freqChanPrbgPerCell[i] != nullptr) {
                            size_t freqChanPrbgOffset = utIdxInCell * m_simConfig->n_snapshot_per_slot * effRxAnt * effTxAnt * m_simConfig->n_prbg;
                            freqChanPrbgPtr = m_freqChanPrbgPerCell[i] + freqChanPrbgOffset;
                        }
                        if (i < m_freqChanScPerCell.size() && m_freqChanScPerCell[i] != nullptr) {
                            uint32_t scPerLink = (m_simConfig->run_mode == 4) ? m_simConfig->fft_size : (m_simConfig->n_prb * 12);
                            size_t freqChanScOffset = utIdxInCell * m_simConfig->n_snapshot_per_slot * effRxAnt * effTxAnt * scPerLink;
                            freqChanScPtr = m_freqChanScPerCell[i] + freqChanScOffset;
#ifdef SLS_DEBUG_
                            printf("DEBUG: Mode 1 CFR SC pointer assignment: cell=%u, utIdxInCell=%u, linkIdx=%u\n", cid, utIdxInCell, linkIdx);
                            printf("  m_freqChanScPerCell[%zu] = %p, offset = %zu, final ptr = %p\n", 
                                   i, (void*)m_freqChanScPerCell[i], freqChanScOffset, (void*)freqChanScPtr);
#endif
                        }
                    }
                } else {
                    // External mode (0): Use per-cell storage with cell-specific offsets
                    const size_t cirCoeOffset = utIdxInCell * m_simConfig->n_snapshot_per_slot * effRxAnt * effTxAnt * maxTaps;
                    const size_t cirNormDelayOffset = utIdxInCell * maxTaps;
                    const size_t cirNtapsOffset = utIdxInCell;
                    
                    cirCoePtr = (i < m_cirCoePerCell.size() && m_cirCoePerCell[i] != nullptr) ? m_cirCoePerCell[i] + cirCoeOffset : nullptr;
                    cirNormDelayPtr = (i < m_cirNormDelayPerCell.size() && m_cirNormDelayPerCell[i] != nullptr) ? m_cirNormDelayPerCell[i] + cirNormDelayOffset : nullptr;
                    cirNtapsPtr = (i < m_cirNtapsPerCell.size() && m_cirNtapsPerCell[i] != nullptr) ? m_cirNtapsPerCell[i] + cirNtapsOffset : nullptr;
                    
                    if (i < m_freqChanPrbgPerCell.size() && m_freqChanPrbgPerCell[i] != nullptr) {
                        size_t freqChanPrbgOffset = utIdxInCell * m_simConfig->n_snapshot_per_slot * effRxAnt * effTxAnt * m_simConfig->n_prbg;
                        freqChanPrbgPtr = m_freqChanPrbgPerCell[i] + freqChanPrbgOffset;
                    }
                    if (i < m_freqChanScPerCell.size() && m_freqChanScPerCell[i] != nullptr) {
                        uint32_t scPerLink = (m_simConfig->run_mode == 4) ? m_simConfig->fft_size : (m_simConfig->n_prb * 12);
                        size_t freqChanScOffset = utIdxInCell * m_simConfig->n_snapshot_per_slot * effRxAnt * effTxAnt * scPerLink;
                        freqChanScPtr = m_freqChanScPerCell[i] + freqChanScOffset;
                    }
                }
                
#ifdef SLS_DEBUG_
                printf("DEBUG: Creating link %u: Cell %u -> UT %u (lspReadIdx=%u, mode=%u)\n", 
                       linkIdx, cid, uid, lspReadIdx, m_simConfig->internal_memory_mode);
#endif

                m_activeLinkParams.push_back(activeLink<Tcomplex>{
                    cid,
                    uid,
                    linkIdx,
                    lspReadIdx,
                    cirCoePtr,
                    cirNormDelayPtr,
                    cirNtapsPtr,
                    freqChanPrbgPtr,
                    freqChanScPtr
                });
                linkIdx++;
                utIdxInCell++;
            }
        } else {
#ifdef SLS_DEBUG_
            printf("DEBUG: Cell %u has no active UTs (i=%zu, m_activeUt.size()=%zu, m_activeUt[i].empty()=%s)\n", 
                   cid, i, m_activeUt.size(), (i < m_activeUt.size()) ? (m_activeUt[i].empty() ? "true" : "false") : "N/A");
#endif
        }
    }

    // copy active link parameters to GPU (GPU mode only)
    if (uploadGpu && m_simConfig->cpu_only_mode == 0) {
        CHECK_CUDAERROR(cudaMemcpyAsync(m_d_activeLinkParams, m_activeLinkParams.data(), m_activeLinkParams.size() * sizeof(activeLink<Tcomplex>), cudaMemcpyHostToDevice, m_strm));
    }
    
    // check if active link parameters are changed (only check cid and uid, not memory)
    if (m_activeLinkParams.size() != previousLinks.size()) {
        m_updatePerTTILinkParams = true;
    } else {
        for (size_t i = 0; i < m_activeLinkParams.size(); i++) {
            if (m_activeLinkParams[i].cid != previousLinks[i].cid ||
                m_activeLinkParams[i].uid != previousLinks[i].uid) {
                m_updatePerTTILinkParams = true;
                break;
            }
        }
    }
    
#ifdef SLS_DEBUG_
    printf("DEBUG: Total links created: %u\n", linkIdx);
    printf("DEBUG: Expected links: %u\n", 
           static_cast<uint32_t>(activeCell.empty() && activeUt.empty() ? 
                                 m_topology.nSector * m_topology.nUT : 
                                 [&]() { uint32_t total = 0; for (const auto& uts : m_activeUt) total += uts.size(); return total; }()));
    
    // Verify per-cell pointers are within bounds
    if (m_simConfig->internal_memory_mode >= 1) {
        printf("DEBUG: Per-cell pointer verification:\n");
        printf("  Total allocated links: %zu\n", m_lastAllocatedLinks);
        printf("  Per-cell arrays size: %zu\n", m_cirCoePerCell.size());
        
        for (size_t i = 0; i < m_cirCoePerCell.size(); i++) {
            if (m_cirCoePerCell[i] != nullptr) {
                // Calculate offset from base pointer
                size_t offset = (m_cirCoePerCell[i] - m_cirCoe) / 
                              (m_simConfig->n_snapshot_per_slot * m_effectiveUeAnt * m_effectiveBsAnt * maxTaps);
                printf("  Cell array[%zu]: ptr offset = %zu links", i, offset);
                if (offset >= m_lastAllocatedLinks) {
                    printf(" **ERROR: OFFSET OUT OF BOUNDS!**");
                }
                printf("\n");
            }
        }
    }
#endif
}

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::copyContiguousToPerCell(
    const std::vector<uint16_t>& activeCell,
    const std::vector<std::vector<uint16_t>>& activeUt,
    const std::vector<Tcomplex*>& cirCoePerCell,
    const std::vector<uint16_t*>& cirNormDelayPerCell,
    const std::vector<uint16_t*>& cirNtapsPerCell,
    const std::vector<Tcomplex*>& freqChanPrbgPerCell,
    const std::vector<Tcomplex*>& freqChanScPerCell) {
    
    if (m_simConfig->internal_memory_mode == 0) {
        return; // No internal storage to copy from
    }

    // Use effective taps (ISAC may require more than N_MAX_TAPS)
    const uint32_t maxTaps = getEffectiveMaxTaps();
    const uint32_t effRxAnt = (m_effectiveUeAnt > 0) ? m_effectiveUeAnt : m_cmnLinkParams.nUeAnt;
    const uint32_t effTxAnt = (m_effectiveBsAnt > 0) ? m_effectiveBsAnt : m_cmnLinkParams.nBsAnt;
    
#ifdef SLS_DEBUG_
    printf("DEBUG: Copying from contiguous internal storage to per-cell external arrays\n");
#endif
    
    uint32_t linkIdx = 0;
    for (size_t i = 0; i < activeCell.size(); ++i) {
        if (i < activeUt.size() && !activeUt[i].empty()) {
            uint32_t utIdxInCell = 0;
            for (uint16_t uid : activeUt[i]) {
                // Copy CIR data if external per-cell arrays are provided
                if (m_simConfig->internal_memory_mode >= 1) {
                    if (i < cirCoePerCell.size() && cirCoePerCell[i] != nullptr && m_cirCoe != nullptr) {
                        const size_t contiguousOffset = linkIdx * m_simConfig->n_snapshot_per_slot * effRxAnt * effTxAnt * maxTaps;
                        const size_t perCellOffset = utIdxInCell * m_simConfig->n_snapshot_per_slot * effRxAnt * effTxAnt * maxTaps;
                        const size_t copySize = m_simConfig->n_snapshot_per_slot * effRxAnt * effTxAnt * maxTaps;
                        
                        if (m_simConfig->cpu_only_mode == 1) {
                            memcpy(cirCoePerCell[i] + perCellOffset, m_cirCoe + contiguousOffset, copySize * sizeof(Tcomplex));
                        } else {
                            CHECK_CURESULT(cuMemcpyDtoDAsync(
                                reinterpret_cast<CUdeviceptr>(cirCoePerCell[i] + perCellOffset),
                                reinterpret_cast<CUdeviceptr>(m_cirCoe + contiguousOffset),
                                copySize * sizeof(Tcomplex), m_strm));
                        }
                    }
                    
                    if (i < cirNormDelayPerCell.size() && cirNormDelayPerCell[i] != nullptr && m_cirNormDelay != nullptr) {
                        const size_t contiguousOffset = linkIdx * maxTaps;
                        const size_t perCellOffset = utIdxInCell * maxTaps;
                        
                        if (m_simConfig->cpu_only_mode == 1) {
                            memcpy(cirNormDelayPerCell[i] + perCellOffset, m_cirNormDelay + contiguousOffset, maxTaps * sizeof(uint16_t));
                        } else {
                            CHECK_CURESULT(cuMemcpyDtoDAsync(
                                reinterpret_cast<CUdeviceptr>(cirNormDelayPerCell[i] + perCellOffset),
                                reinterpret_cast<CUdeviceptr>(m_cirNormDelay + contiguousOffset),
                                maxTaps * sizeof(uint16_t), m_strm));
                        }
                    }
                    
                    if (i < cirNtapsPerCell.size() && cirNtapsPerCell[i] != nullptr && m_cirNtaps != nullptr) {
                        const size_t contiguousOffset = linkIdx;
                        const size_t perCellOffset = utIdxInCell;
                        
                        if (m_simConfig->cpu_only_mode == 1) {
                            memcpy(cirNtapsPerCell[i] + perCellOffset, m_cirNtaps + contiguousOffset, sizeof(uint16_t));
                        } else {
                            CHECK_CURESULT(cuMemcpyDtoDAsync(
                                reinterpret_cast<CUdeviceptr>(cirNtapsPerCell[i] + perCellOffset),
                                reinterpret_cast<CUdeviceptr>(m_cirNtaps + contiguousOffset),
                                sizeof(uint16_t), m_strm));
                        }
                    }
                }
                
                // Copy CFR data if mode 2 and external per-cell arrays are provided
                if (m_simConfig->internal_memory_mode == 2) {
                    if (i < freqChanPrbgPerCell.size() && freqChanPrbgPerCell[i] != nullptr && m_freqChanPrbg != nullptr) {
                        const size_t contiguousOffset = linkIdx * m_simConfig->n_snapshot_per_slot * effRxAnt * effTxAnt * m_simConfig->n_prbg;
                        const size_t perCellOffset = utIdxInCell * m_simConfig->n_snapshot_per_slot * effRxAnt * effTxAnt * m_simConfig->n_prbg;
                        const size_t copySize = m_simConfig->n_snapshot_per_slot * effRxAnt * effTxAnt * m_simConfig->n_prbg;
                        
                        if (m_simConfig->cpu_only_mode == 1) {
                            memcpy(freqChanPrbgPerCell[i] + perCellOffset, m_freqChanPrbg + contiguousOffset, copySize * sizeof(Tcomplex));
                        } else {
                            CHECK_CURESULT(cuMemcpyDtoDAsync(
                                reinterpret_cast<CUdeviceptr>(freqChanPrbgPerCell[i] + perCellOffset),
                                reinterpret_cast<CUdeviceptr>(m_freqChanPrbg + contiguousOffset),
                                copySize * sizeof(Tcomplex), m_strm));
                        }
                    }
                    
                    if (i < freqChanScPerCell.size() && freqChanScPerCell[i] != nullptr && m_freqChanSc != nullptr) {
                        uint32_t scPerLink = (m_simConfig->run_mode == 4) ? m_simConfig->fft_size : (m_simConfig->n_prb * 12);
                        const size_t contiguousOffset = linkIdx * m_simConfig->n_snapshot_per_slot * effRxAnt * effTxAnt * scPerLink;
                        const size_t perCellOffset = utIdxInCell * m_simConfig->n_snapshot_per_slot * effRxAnt * effTxAnt * scPerLink;
                        const size_t copySize = m_simConfig->n_snapshot_per_slot * effRxAnt * effTxAnt * scPerLink;
                        
                        if (m_simConfig->cpu_only_mode == 1) {
                            memcpy(freqChanScPerCell[i] + perCellOffset, m_freqChanSc + contiguousOffset, copySize * sizeof(Tcomplex));
                        } else {
                            CHECK_CURESULT(cuMemcpyDtoDAsync(
                                reinterpret_cast<CUdeviceptr>(freqChanScPerCell[i] + perCellOffset),
                                reinterpret_cast<CUdeviceptr>(m_freqChanSc + contiguousOffset),
                                copySize * sizeof(Tcomplex), m_strm));
                        }
                    }
                }
                
                linkIdx++;
                utIdxInCell++;
            }
        }
    }
}

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::copyPerCellToContiguous(
    const std::vector<uint16_t>& activeCell,
    const std::vector<std::vector<uint16_t>>& activeUt) {
    
    if (m_simConfig->internal_memory_mode == 0) {
        return; // No internal storage to copy to
    }

    // Use effective taps (ISAC may require more than N_MAX_TAPS)
    const uint32_t maxTaps = getEffectiveMaxTaps();
    const uint32_t effRxAnt = (m_effectiveUeAnt > 0) ? m_effectiveUeAnt : m_cmnLinkParams.nUeAnt;
    const uint32_t effTxAnt = (m_effectiveBsAnt > 0) ? m_effectiveBsAnt : m_cmnLinkParams.nBsAnt;
    
#ifdef SLS_DEBUG_
    printf("DEBUG: Copying from per-cell external arrays to contiguous internal storage\n");
#endif
    
    uint32_t linkIdx = 0;
    for (size_t i = 0; i < activeCell.size(); ++i) {
        if (i < activeUt.size() && !activeUt[i].empty()) {
            uint32_t utIdxInCell = 0;
            for (uint16_t uid : activeUt[i]) {
                // Copy CIR data from external per-cell arrays if available
                if (m_simConfig->internal_memory_mode >= 1) {
                    if (i < m_cirCoePerCell.size() && m_cirCoePerCell[i] != nullptr && m_cirCoe != nullptr) {
                        const size_t contiguousOffset = linkIdx * m_simConfig->n_snapshot_per_slot * effRxAnt * effTxAnt * maxTaps;
                        const size_t perCellOffset = utIdxInCell * m_simConfig->n_snapshot_per_slot * effRxAnt * effTxAnt * maxTaps;
                        const size_t copySize = m_simConfig->n_snapshot_per_slot * effRxAnt * effTxAnt * maxTaps;
                        
                        if (m_simConfig->cpu_only_mode == 1) {
                            memcpy(m_cirCoe + contiguousOffset, m_cirCoePerCell[i] + perCellOffset, copySize * sizeof(Tcomplex));
                        } else {
                            CHECK_CUDAERROR(cudaMemcpyAsync(m_cirCoe + contiguousOffset, m_cirCoePerCell[i] + perCellOffset, copySize * sizeof(Tcomplex), cudaMemcpyDeviceToDevice, m_strm));
                        }
                    }
                    
                    if (i < m_cirNormDelayPerCell.size() && m_cirNormDelayPerCell[i] != nullptr && m_cirNormDelay != nullptr) {
                        const size_t contiguousOffset = linkIdx * maxTaps;
                        const size_t perCellOffset = utIdxInCell * maxTaps;
                        
                        if (m_simConfig->cpu_only_mode == 1) {
                            memcpy(m_cirNormDelay + contiguousOffset, m_cirNormDelayPerCell[i] + perCellOffset, maxTaps * sizeof(uint16_t));
                        } else {
                            CHECK_CUDAERROR(cudaMemcpyAsync(m_cirNormDelay + contiguousOffset, m_cirNormDelayPerCell[i] + perCellOffset, maxTaps * sizeof(uint16_t), cudaMemcpyDeviceToDevice, m_strm));
                        }
                    }
                    
                    if (i < m_cirNtapsPerCell.size() && m_cirNtapsPerCell[i] != nullptr && m_cirNtaps != nullptr) {
                        const size_t contiguousOffset = linkIdx;
                        const size_t perCellOffset = utIdxInCell;
                        
                        if (m_simConfig->cpu_only_mode == 1) {
                            memcpy(m_cirNtaps + contiguousOffset, m_cirNtapsPerCell[i] + perCellOffset, sizeof(uint16_t));
                        } else {
                            CHECK_CUDAERROR(cudaMemcpyAsync(m_cirNtaps + contiguousOffset, m_cirNtapsPerCell[i] + perCellOffset, sizeof(uint16_t), cudaMemcpyDeviceToDevice, m_strm));
                        }
                    }
                }
                
                linkIdx++;
                utIdxInCell++;
            }
        }
    }
    
    // Ensure all copies are complete (GPU mode only)
    if (m_simConfig->cpu_only_mode == 0) {
        CHECK_CUDAERROR(cudaStreamSynchronize(m_strm));
    }
}

// Constants for antenna pattern calculation
constexpr float theta_3dB = 65.0f;  // 3dB beamwidth in theta direction (degrees)
constexpr float phi_3dB = 65.0f;    // 3dB beamwidth in phi direction (degrees)
constexpr float A_m = 30.0f;        // Maximum attenuation (dB)
constexpr float SLA_v = 30.0f;      // Side lobe attenuation in vertical direction (dB)

// Antenna pattern calculation functions
inline void calc_AntPattern(int antModel, float* antTheta, float* antPhi) {
    if (antModel == 0) {  // Isotropic pattern
        // Set all gains to 0 dB (1 in linear scale)
        for (int i = 0; i <= 180; i++) {
            antTheta[i] = 0.0f;
        }
        for (int i = 0; i < 360; i++) {
            antPhi[i] = 0.0f;
        }
    }
    else if (antModel == 1) {  // Directional pattern (3GPP)
        // Calculate theta pattern (0 to 180 degrees)
        for (int i = 0; i <= 180; i++) {
            float theta = static_cast<float>(i);  // theta from 0 to 179
            
            // Calculate vertical pattern
            float A_v = -std::min(12.0f * powf((theta - 90.0f) / theta_3dB, 2), SLA_v);
            antTheta[i] = A_v;
        }

        // Calculate phi pattern (0 to 359 degrees)
        for (int i = 0; i < 360; i++) {
            float phi = static_cast<float>(i);  // phi from 0 to 359
            
            // Calculate horizontal pattern
            float phi_wrap = phi >= 180.0f ? phi - 360.0f : phi;  // wrap phi from [0, 359] to [-180, 179]
            float A_h = -std::min(12.0f * powf(phi_wrap / phi_3dB, 2), A_m);
            antPhi[i] = A_h;
        }
    }
}

template<typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::initializeAntPanelConfig() {
    try {
        if (!m_ownAntPanelConfig.empty()) {
            // setup() owns a copy of the configuration it was passed. Preserve
            // that copy rather than reloading the constructor's config pointer.
            m_antPanelConfig = &m_ownAntPanelConfig;
        } else if (m_extConfig != nullptr && !m_extConfig->ant_panel_config.empty()) {
            // Own a normalized copy: callers may construct ExternalConfig directly
            // (rather than through ConfigReader), so defaults and validation must
            // still be applied inside the channel model.
            m_ownAntPanelConfig = m_extConfig->ant_panel_config;
            for (AntPanelConfig& panel : m_ownAntPanelConfig) {
                if (panel.antModel == 0 || panel.antModel == 1) {
                    calc_AntPattern(panel.antModel, panel.antTheta, panel.antPhi);
                }
            }
            m_antPanelConfig = &m_ownAntPanelConfig;
        } else {
            m_ownAntPanelConfig.resize(2);  // BS and UE panels
            // BS antenna panel configuration (index 0)
            // Initialize antSize array [M_g, N_g, M, N, P]
            m_ownAntPanelConfig[0].antSize[0] = 1;  // M_g
            m_ownAntPanelConfig[0].antSize[1] = 1;  // N_g
            m_ownAntPanelConfig[0].antSize[2] = 1;  // M
            m_ownAntPanelConfig[0].antSize[3] = 2;  // N
            m_ownAntPanelConfig[0].antSize[4] = 2;  // P
            // calculate nAnt based on antSize
            m_ownAntPanelConfig[0].nAnt = m_ownAntPanelConfig[0].antSize[0] * m_ownAntPanelConfig[0].antSize[1] * m_ownAntPanelConfig[0].antSize[2] * m_ownAntPanelConfig[0].antSize[3] * m_ownAntPanelConfig[0].antSize[4];
            // Initialize antSpacing array [d_g_h, d_g_v, d_h, d_v]
            m_ownAntPanelConfig[0].antSpacing[0] = 0.0f;   // d_g_h
            m_ownAntPanelConfig[0].antSpacing[1] = 0.0f;   // d_g_v
            m_ownAntPanelConfig[0].antSpacing[2] = 0.5f;   // d_h
            m_ownAntPanelConfig[0].antSpacing[3] = 0.5f;   // d_v
            // Initialize antPolarAngles array [roll_angle_first_polz, roll_angle_second_polz]
            m_ownAntPanelConfig[0].antPolarAngles[0] = 45.0f;   // roll_angle_first_polz
            m_ownAntPanelConfig[0].antPolarAngles[1] = -45.0f;  // roll_angle_second_polz
            m_ownAntPanelConfig[0].antModel = 1;  // 0: isotropic, 1: directional, 2: direct pattern
            // UE antenna panel configuration (index 1)
            // Initialize antSize array [M_g, N_g, M, N, P]
            m_ownAntPanelConfig[1].antSize[0] = 1;  // M_g
            m_ownAntPanelConfig[1].antSize[1] = 1;  // N_g
            m_ownAntPanelConfig[1].antSize[2] = 2;  // M
            m_ownAntPanelConfig[1].antSize[3] = 2;  // N
            m_ownAntPanelConfig[1].antSize[4] = 1;  // P
            // calculate nAnt based on antSize
            m_ownAntPanelConfig[1].nAnt = m_ownAntPanelConfig[1].antSize[0] * m_ownAntPanelConfig[1].antSize[1] * m_ownAntPanelConfig[1].antSize[2] * m_ownAntPanelConfig[1].antSize[3] * m_ownAntPanelConfig[1].antSize[4];
            // Initialize antSpacing array [d_g_h, d_g_v, d_h, d_v]
            m_ownAntPanelConfig[1].antSpacing[0] = 0.0f;   // d_g_h
            m_ownAntPanelConfig[1].antSpacing[1] = 0.0f;   // d_g_v
            m_ownAntPanelConfig[1].antSpacing[2] = 0.5f;   // d_h
            m_ownAntPanelConfig[1].antSpacing[3] = 0.5f;   // d_v
            // Initialize antPolarAngles array [roll_angle_first_polz, roll_angle_second_polz]
            m_ownAntPanelConfig[1].antPolarAngles[0] = 0.0f;   // roll_angle_first_polz
            m_ownAntPanelConfig[1].antPolarAngles[1] = 0.0f;   // roll_angle_second_polz
            m_ownAntPanelConfig[1].antModel = 0;  // 0: isotropic, 1: directional, 2: direct pattern
            
            // Calculate antenna patterns for owned config before making it const
            for (int i = 0; i < m_ownAntPanelConfig.size(); i++) {
                calc_AntPattern(m_ownAntPanelConfig[i].antModel, m_ownAntPanelConfig[i].antTheta, m_ownAntPanelConfig[i].antPhi);
            }
            
            m_antPanelConfig = static_cast<const std::vector<AntPanelConfig>*>(&m_ownAntPanelConfig);
        }

        for (AntPanelConfig& panel : m_ownAntPanelConfig) {
            if (!std::isfinite(panel.mechanicalDowntiltDeg) && !std::isnan(panel.mechanicalDowntiltDeg)) {
                throw std::invalid_argument("mechanical_downtilt_deg must be finite or unset");
            }
            const uint16_t physicalElementCount = checkedAntennaElementCount(panel.antSize);
            if (panel.nAnt != physicalElementCount) {
                throw std::invalid_argument(
                    "n_ant must equal M_g*N_g*M*N*P in ant_size");
            }
            if (panel.antennaVirtualEnable == 0) {
                std::copy(std::begin(panel.antSize), std::end(panel.antSize),
                          std::begin(panel.antennaVirtualSize));
                panel.nAntPort = panel.nAnt;
                continue;
            }
            if (panel.antennaVirtualSize[0] != panel.antSize[0] ||
                panel.antennaVirtualSize[1] != panel.antSize[1] ||
                panel.antennaVirtualSize[4] != panel.antSize[4] ||
                panel.antennaVirtualSize[2] == 0 || panel.antennaVirtualSize[3] == 0 ||
                panel.antSize[2] % panel.antennaVirtualSize[2] != 0 ||
                panel.antSize[3] % panel.antennaVirtualSize[3] != 0) {
                throw std::invalid_argument(
                    "antenna_virtual_size must preserve M_g, N_g and P, and m/n must divide M/N");
            }
            if (panel.antSize[0] != 1 || panel.antSize[1] != 1) {
                throw std::invalid_argument(
                    "antenna virtualization currently supports only M_g=N_g=1");
            }
            panel.nAntPort = checkedAntennaElementCount(panel.antennaVirtualSize);
            if (!std::isfinite(panel.antennaVirtualSteeringDeg[0]) ||
                !std::isfinite(panel.antennaVirtualSteeringDeg[1])) {
                throw std::invalid_argument(
                    "antenna_virtual_steering_deg values must be finite");
            }
            const uint32_t groupM = panel.antSize[2] / panel.antennaVirtualSize[2];
            const uint32_t groupN = panel.antSize[3] / panel.antennaVirtualSize[3];
            const uint32_t groupSize = groupM * groupN;
            if (groupSize > AntPanelConfig::MAX_ANTENNA_VIRTUAL_COE) {
                throw std::invalid_argument("antenna virtualization group is too large");
            }
            if (panel.antennaVirtualCoeCount == 0) {
                // Default coefficients are generated during fused CIR
                // accumulation. Mechanical orientation is already reflected in
                // the GCS-to-LCS ray angles, so only electrical steering is used.
            } else if (panel.antennaVirtualCoeCount != groupSize) {
                throw std::invalid_argument("antenna_virtual_coe size must equal (M/m)*(N/n)");
            } else {
                float norm2 = 0.0f;
                for (uint32_t i = 0; i < groupSize; ++i) {
                    norm2 += panel.antennaVirtualCoe[i].x * panel.antennaVirtualCoe[i].x +
                             panel.antennaVirtualCoe[i].y * panel.antennaVirtualCoe[i].y;
                }
                const float norm = std::sqrt(norm2);
                if (!std::isfinite(norm) || norm == 0.0f) {
                    throw std::invalid_argument("antenna_virtual_coe must have a nonzero finite norm");
                }
                for (uint32_t i = 0; i < groupSize; ++i) {
                    panel.antennaVirtualCoe[i].x /= norm;
                    panel.antennaVirtualCoe[i].y /= norm;
                }
                printf("antenna virtualization coefficient norm %.7g normalized to 1\n", norm);
            }
        }
    }
    catch (const std::exception& e) {
        printf("Error in initializeAntPanelConfig: %s\n", e.what());
        throw;
    }
    // Note: For external configs, assume antenna patterns are already calculated
}

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::reconcileExternalUtO2iState(
    UtParam& ut, const bool outdoorIndChanged)
{
    gpu3gppchan::detail::validateO2iBuildingPenetrationLoss(
        m_sysConfig->scenario, m_sysConfig->o2i_building_penetr_loss_ind,
        m_simConfig->center_freq_hz);

    if (ut.outdoor_ind > 1) {
        throw std::invalid_argument(
            "External UT outdoor_ind must be 0 (indoor) or 1 (outdoor)");
    }

    if (ut.outdoor_ind == 1) {
        ut.d_2d_in = 0.0f;
        ut.d_2d_in_o2i = -1.0f;
        if (ut.ue_type == UeType::AERIAL || m_sysConfig->scenario != scenario_t::RMa || m_sysConfig->o2i_car_penetr_loss_ind == 0) {
            ut.o2i_penetration_loss = 0.0f;
        } else if (outdoorIndChanged || !std::isfinite(ut.o2i_penetration_loss) || ut.o2i_penetration_loss == 0.0f) {
            ut.o2i_penetration_loss = calPenetrLos(m_sysConfig->scenario, true,
                m_simConfig->center_freq_hz, 0.0f, -1.0f,
                m_sysConfig->o2i_building_penetr_loss_ind, m_sysConfig->o2i_car_penetr_loss_ind,
                m_gen, m_uniformDist, m_normalDist);
        }
        return;
    }

    if (m_topology.cellParams.empty()) {
        throw std::runtime_error(
            "Cannot derive indoor UT state without a configured cell");
    }

    float closestCellDistance = std::numeric_limits<float>::max();
    for (const auto& cell : m_topology.cellParams) {
        closestCellDistance = std::min(
            closestCellDistance, calculateDistance2D(cell.loc, ut.loc));
    }

    const bool invalidIndoorDistance =
        !std::isfinite(ut.d_2d_in) || ut.d_2d_in < 0.0f ||
        ut.d_2d_in > closestCellDistance;
    const bool legacyO2iDistanceRequired =
        m_sysConfig->o2i_building_penetr_loss_ind == LEGACY_O2I_BUILDING_PENETR_LOSS_IND &&
        m_simConfig->center_freq_hz < LEGACY_O2I_MAX_FREQUENCY_HZ &&
        (m_sysConfig->scenario == scenario_t::UMa || m_sysConfig->scenario == scenario_t::UMi);
    const bool invalidLegacyO2iDistance =
        legacyO2iDistanceRequired &&
        (!std::isfinite(ut.d_2d_in_o2i) || ut.d_2d_in_o2i < 0.0f ||
         ut.d_2d_in_o2i > LEGACY_O2I_MAX_INDOOR_DISTANCE_M);
    const bool regenerateIndoorDistance = outdoorIndChanged || invalidIndoorDistance;
    const bool regenerateLegacyO2iDistance = outdoorIndChanged || invalidLegacyO2iDistance;

    if (regenerateIndoorDistance) {
        constexpr int maxIterations = 1000;
        bool distanceGenerated = false;
        for (int iteration = 0; iteration < maxIterations; ++iteration) {
#ifdef CALIBRATION_CFG_
            const float candidate =
                m_uniformDist(m_gen) * m_topology.maxBsUeDist2dIndoor;
#else
            const float candidate =
                std::min(m_uniformDist(m_gen), m_uniformDist(m_gen)) *
                m_topology.maxBsUeDist2dIndoor;
#endif
            if (candidate <= closestCellDistance) {
                ut.d_2d_in = candidate;
                distanceGenerated = true;
                break;
            }
        }
        if (!distanceGenerated) {
            const float maximumIndoorDistance = std::min(
                closestCellDistance, m_topology.maxBsUeDist2dIndoor);
            ut.d_2d_in = m_uniformDist(m_gen) * maximumIndoorDistance;
        }
    }

    if (regenerateLegacyO2iDistance) {
        if (legacyO2iDistanceRequired) {
            ut.d_2d_in_o2i = LEGACY_O2I_MAX_INDOOR_DISTANCE_M * m_uniformDist(m_gen);
        } else {
            ut.d_2d_in_o2i = -1.0f;
        }
    }

    if (regenerateIndoorDistance || regenerateLegacyO2iDistance) {
        ut.o2i_penetration_loss = calPenetrLos(
            m_sysConfig->scenario,
            ut.outdoor_ind,
            m_simConfig->center_freq_hz,
            ut.d_2d_in,
            ut.d_2d_in_o2i,
            m_sysConfig->o2i_building_penetr_loss_ind,
            m_sysConfig->o2i_car_penetr_loss_ind,
            m_gen,
            m_uniformDist,
            m_normalDist);
    }
}

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::setup(const ExternalConfig* extConfig) {
    const bool refreshMonostaticBackground =
        m_sysConfig->isac_type == 1 &&
        !m_targetChannelParams.monostaticRefPoints.empty();
    m_hasMonostaticBackgroundCirPower = false;
    m_monostaticBackgroundCirPower.fill(0.0);
    m_monostaticBackgroundRayPower.fill(0.0);
    m_monostaticBackgroundScalarRayPower.fill(0.0);
    // Override cell parameters if provided
    if (!extConfig->cell_config.empty()) {
        for (const auto& ext_cell : extConfig->cell_config) {
            // Find matching cell by cid
            for (auto& cell : m_topology.cellParams) {
                if (cell.cid == ext_cell.cid) {
                    // Always override with external config values (they can legitimately be 0)
                    cell.siteId = ext_cell.siteId;
                    cell.loc = ext_cell.loc;
                    cell.antPanelIdx = ext_cell.antPanelIdx;
                    std::memcpy(cell.antPanelOrientation, ext_cell.antPanelOrientation, 
                              sizeof(float) * 3);
                    break;
                }
            }
        }
    }

    // Override UT parameters if provided
    if (!extConfig->ut_config.empty()) {
        for (const auto& ext_ut : extConfig->ut_config) {
            // Find matching UT by uid
            for (auto& ut : m_topology.utParams) {
                if (ut.uid == ext_ut.uid) {
                    const bool outdoorIndChanged =
                        ut.outdoor_ind != ext_ut.outdoor_ind;
                    // Always override with external config values (they can legitimately be 0)
                    ut.loc = ext_ut.loc;
                    ut.outdoor_ind = ext_ut.outdoor_ind;
                    ut.antPanelIdx = ext_ut.antPanelIdx;
                    std::memcpy(ut.antPanelOrientation, ext_ut.antPanelOrientation, 
                              sizeof(float) * 3);
                    std::memcpy(ut.velocity, ext_ut.velocity, sizeof(float) * 3);
                    reconcileExternalUtO2iState(ut, outdoorIndChanged);
                    break;
                }
            }
        }
    }

    // override antenna panel configuration if provided
    if (!extConfig->ant_panel_config.empty()) {
        // Create a deep copy of external config to ensure data persistence
        m_ownAntPanelConfig.clear();
        m_ownAntPanelConfig.reserve(extConfig->ant_panel_config.size());
        
        for (const auto& ext_panel : extConfig->ant_panel_config) {
            AntPanelConfig local_panel{};
            
            // Copy all fields
            local_panel.nAnt = ext_panel.nAnt;
            local_panel.nAntPort = ext_panel.nAntPort;
            std::memcpy(local_panel.antSize, ext_panel.antSize, sizeof(local_panel.antSize));
            std::memcpy(local_panel.antSpacing, ext_panel.antSpacing, sizeof(local_panel.antSpacing));
            std::memcpy(local_panel.antPolarAngles, ext_panel.antPolarAngles, sizeof(local_panel.antPolarAngles));
            local_panel.antModel = ext_panel.antModel;
            local_panel.antennaVirtualEnable = ext_panel.antennaVirtualEnable;
            std::memcpy(local_panel.antennaVirtualSize, ext_panel.antennaVirtualSize,
                        sizeof(local_panel.antennaVirtualSize));
            std::memcpy(local_panel.antennaVirtualSteeringDeg, ext_panel.antennaVirtualSteeringDeg,
                        sizeof(local_panel.antennaVirtualSteeringDeg));
            local_panel.antennaVirtualCoeCount = ext_panel.antennaVirtualCoeCount;
            local_panel.mechanicalDowntiltDeg = ext_panel.mechanicalDowntiltDeg;
            std::memcpy(local_panel.antennaVirtualCoe, ext_panel.antennaVirtualCoe,
                        sizeof(local_panel.antennaVirtualCoe));
            
            // Copy antenna patterns (deep copy of arrays)
            std::memcpy(local_panel.antTheta, ext_panel.antTheta, sizeof(local_panel.antTheta));
            std::memcpy(local_panel.antPhi, ext_panel.antPhi, sizeof(local_panel.antPhi));
            
            m_ownAntPanelConfig.push_back(local_panel);
        }
        
        // Calculate antenna patterns for panels with antModel 0 or 1
        for (auto& ant_panel : m_ownAntPanelConfig) {
            if (ant_panel.antModel == 0 || ant_panel.antModel == 1) {
                calc_AntPattern(ant_panel.antModel, ant_panel.antTheta, ant_panel.antPhi);
            }
        }
        
        // Update the pointer to use our owned configuration
        m_antPanelConfig = static_cast<const std::vector<AntPanelConfig>*>(&m_ownAntPanelConfig);
        // Re-apply channel-owned validation/defaults after the external copy.
        initializeAntPanelConfig();
    }

    // setup() can replace cell locations/siteIds; keep the wrap-around cache
    // in sync so a caller invoking setup() again after construction cannot
    // silently run wrap-around against stale topology data. A no-op when
    // called from the constructor before the wrap-around flags are read,
    // since the constructor refreshes the cache itself right afterward.
    refreshWrapAroundTopologyCache();
    if (refreshMonostaticBackground) {
        initializeMonostaticRefPoints();
        findBsBoundary(m_topology.cellParams, m_topology.ISD,
                       m_maxX, m_minX, m_maxY, m_minY);
        m_spatialCrn.reset();
        reset();
        allocateDynamicGpuMem(static_cast<uint32_t>(m_lastAllocatedLinks));
        // Rebind existing rows immediately, without copying/resizing vectors
        // after their old backing allocation has been released. setup() can
        // also replace site IDs, so refresh each row's large-scale lookup.
        for (auto& link : m_activeLinkParams) {
            link.lspReadIdx = m_topology.cellParams[link.cid].siteId * m_topology.nUT + link.uid;
        }
        restoreActiveLinkViews(m_lastAllocatedMaxTaps);
        if (m_simConfig->cpu_only_mode == 0 && !m_activeLinkParams.empty()) {
            CHECK_CURESULT(cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(m_d_activeLinkParams),
                m_activeLinkParams.data(), m_activeLinkParams.size() * sizeof(activeLink<Tcomplex>), m_strm));
        }
    }
}

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::dump_los_nlos_stats(float* lost_nlos_stats) {
    if (lost_nlos_stats == nullptr) {
        return;
    }
    
    // Initialize array to 0 (NLOS)
    const uint32_t total_elements = m_sysConfig->n_sector_per_site * m_sysConfig->n_site * m_sysConfig->n_ut;
    std::memset(lost_nlos_stats, 0, total_elements * sizeof(float));
    
    // Fill the array with LOS/NLOS stats from link parameters
    // Array is organized as [n_sector, n_ut]
    for (uint32_t outputIdx = 0; outputIdx < total_elements; ++outputIdx) {
        // Calculate sector and UT indices from output index
        uint32_t sectorIdx = outputIdx / m_sysConfig->n_ut;
        uint32_t utIdx = outputIdx % m_sysConfig->n_ut;
        
        // Bounds checking
        if (sectorIdx < m_topology.cellParams.size() &&
            utIdx < m_sysConfig->n_ut) {
            uint32_t linkIdx = m_topology.cellParams[sectorIdx].siteId * m_sysConfig->n_ut + utIdx;
            if (linkIdx >= m_linkParams.size()) {
                continue;
            }
            
            // Store LOS indicator: 1.0f for LOS, 0.0f for NLOS
            uint32_t arrayIdx = sectorIdx * m_sysConfig->n_ut + utIdx;
            lost_nlos_stats[arrayIdx] = static_cast<float>(m_linkParams[linkIdx].losInd);
        }
    }
}

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::dump_pl_sf_stats(float* pl_sf,
                                                  const std::vector<uint16_t>& activeCell,
                                                  const std::vector<uint16_t>& activeUt) {
    if (pl_sf == nullptr) {
        return;
    }
    
    // Step 1: Determine what to dump and prepare dimensions
    const bool dump_all_cells = activeCell.empty();
    const bool dump_all_uts = activeUt.empty();
    
    // Calculate dimensions and total elements based on mode
    uint32_t num_cells, num_uts, total_elements;
    const uint32_t total_sectors = m_sysConfig->n_sector_per_site * m_sysConfig->n_site;
    
    if (dump_all_cells && dump_all_uts) {
        // Case 1: Both empty - dump all links
        num_cells = total_sectors;
        num_uts = m_sysConfig->n_ut;
        total_elements = num_cells * num_uts;
    } else if (dump_all_cells && !dump_all_uts) {
        // Case 2: activeCell empty, activeUt has values - dump all cells for specified UTs
        num_cells = total_sectors;
        num_uts = activeUt.size();
        total_elements = num_cells * num_uts;
    } else if (!dump_all_cells && dump_all_uts) {
        // Case 3: activeUt empty, activeCell has values - dump all UTs for specified cells
        num_cells = activeCell.size();
        num_uts = m_sysConfig->n_ut;
        total_elements = num_cells * num_uts;
    } else {
        // Case 4: Both have values - dump only specified combinations
        num_cells = activeCell.size();
        num_uts = activeUt.size();
        total_elements = num_cells * num_uts;
    }
    
    // Step 2: Initialize output array
    std::memset(pl_sf, 0, total_elements * sizeof(float));
    
    // Step 3: Fill the array with pathloss + shadowing data
    for (uint32_t cell_idx = 0; cell_idx < num_cells; ++cell_idx) {
        // Get actual cell ID based on mode
        uint16_t cid;
        if (dump_all_cells) {
            cid = cell_idx;  // Use cell_idx directly as cell ID
        } else {
            cid = activeCell[cell_idx];  // Use specified cell ID
        }
        
        if (cid >= m_topology.cellParams.size()) continue;
        
        const uint16_t site_id = m_topology.cellParams[cid].siteId;
        
        for (uint32_t ue_idx = 0; ue_idx < num_uts; ++ue_idx) {
            // Get actual UE ID based on mode
            uint16_t uid;
            if (dump_all_uts) {
                uid = ue_idx;  // Use ue_idx directly as UE ID
            } else {
                uid = activeUt[ue_idx];  // Use specified UE ID
            }
            
            // Calculate global link index from cell and UT IDs
            const uint32_t linkIdx = site_id * m_sysConfig->n_ut + uid;
            
            // Bounds checking for link parameters
            if (linkIdx < m_linkParams.size() && 
                cid < total_sectors && 
                uid < m_sysConfig->n_ut) {
                
                // Calculate array index in the output
                const uint32_t arrayIdx = cell_idx * num_uts + ue_idx;
                
                // Store total loss = - (pathloss - shadow fading) (both in dB)
                // The sign of the shadow fading is defined so that positive SF means more received power at UT than predicted by the path loss model
                pl_sf[arrayIdx] = - (m_linkParams[linkIdx].pathloss - m_linkParams[linkIdx].SF);
            }
        }
    }
}

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::dump_pl_sf_ant_gain_stats(float* pl_sf_ant_gain,
                                                                       const std::vector<uint16_t>& activeCell,
                                                                       const std::vector<uint16_t>& activeUt) {
    if (pl_sf_ant_gain == nullptr) {
        return;
    }

    // Step 1: Same dimension logic as dump_pl_sf_stats
    const bool dump_all_cells = activeCell.empty();
    const bool dump_all_uts = activeUt.empty();

    uint32_t num_cells, num_uts, total_elements;
    const uint32_t total_sectors = m_sysConfig->n_sector_per_site * m_sysConfig->n_site;

    if (dump_all_cells && dump_all_uts) {
        num_cells = total_sectors;
        num_uts = m_sysConfig->n_ut;
        total_elements = num_cells * num_uts;
    } else if (dump_all_cells && !dump_all_uts) {
        num_cells = total_sectors;
        num_uts = activeUt.size();
        total_elements = num_cells * num_uts;
    } else if (!dump_all_cells && dump_all_uts) {
        num_cells = activeCell.size();
        num_uts = m_sysConfig->n_ut;
        total_elements = num_cells * num_uts;
    } else {
        num_cells = activeCell.size();
        num_uts = activeUt.size();
        total_elements = num_cells * num_uts;
    }

    std::memset(pl_sf_ant_gain, 0, total_elements * sizeof(float));

    // Antenna gain: read from panel antTheta/antPhi when available (antModel 0 = isotropic, 1 = directional)
    for (uint32_t cell_idx = 0; cell_idx < num_cells; ++cell_idx) {
        uint16_t cid = dump_all_cells ? static_cast<uint16_t>(cell_idx) : activeCell[cell_idx];

        if (cid >= m_topology.cellParams.size()) continue;

        const uint16_t site_id = m_topology.cellParams[cid].siteId;
        const float sector_orient_deg = m_topology.cellParams[cid].antPanelOrientation[1];

        // Resolve BS antenna panel and G_max (element gain); antenna panel config is required
        if (m_antPanelConfig == nullptr) {
            throw std::runtime_error("pl_sf_ant_gain: antenna panel config is required (m_antPanelConfig is null)");
        }
        uint32_t ant_panel_idx = m_topology.cellParams[cid].antPanelIdx;
        if (ant_panel_idx >= m_antPanelConfig->size()) {
            throw std::runtime_error(
                "pl_sf_ant_gain: cell " + std::to_string(cid) + " antPanelIdx " + std::to_string(ant_panel_idx)
                + " is out of range (config size " + std::to_string(m_antPanelConfig->size()) + ")");
        }
        const AntPanelConfig* bs_panel = &(*m_antPanelConfig)[ant_panel_idx];
        // Per antenna element gain only (no array gain 10*log10(nAnt)); downstream may apply array/beamforming gain separately
        float G_max = SLS_ANTENNA_GAIN_MAX_DBI;

        for (uint32_t ue_idx = 0; ue_idx < num_uts; ++ue_idx) {
            uint16_t uid = dump_all_uts ? static_cast<uint16_t>(ue_idx) : activeUt[ue_idx];

            const uint32_t linkIdx = site_id * m_sysConfig->n_ut + uid;

            if (linkIdx >= m_linkParams.size() || cid >= total_sectors || uid >= m_sysConfig->n_ut) {
                continue;
            }

            const uint32_t arrayIdx = cell_idx * num_uts + ue_idx;

            float pathloss = m_linkParams[linkIdx].pathloss;
            float SF = m_linkParams[linkIdx].SF;

            // BS-side antenna gain: eq 7.1-7/-8 GCS->LCS mapping (same transform as the
            // coefficient path; psi is irrelevant for the scalar pattern gain)
            float bs_theta_deg, bs_phi_deg, bs_psi_unused;
            gcsToLcs(sector_orient_deg, m_topology.cellParams[cid].antPanelOrientation[0],
                     m_topology.cellParams[cid].antPanelOrientation[2],
                     m_linkParams[linkIdx].theta_LOS_ZOD, m_linkParams[linkIdx].phi_LOS_AOD,
                     bs_theta_deg, bs_phi_deg, bs_psi_unused);

            int bs_theta_idx = static_cast<int>(std::round(bs_theta_deg));
            if (bs_theta_idx < 0 || bs_theta_idx >= 360) {
                bs_theta_idx = bs_theta_idx % 360;
                if (bs_theta_idx < 0) bs_theta_idx += 360;
            }
            bs_theta_idx = (bs_theta_idx > 180) ? 360 - bs_theta_idx : bs_theta_idx;

            int bs_phi_idx = static_cast<int>(std::round(bs_phi_deg));
            if (bs_phi_idx < 0 || bs_phi_idx > 359) {
                bs_phi_idx = bs_phi_idx % 360;
                if (bs_phi_idx < 0) bs_phi_idx += 360;
            }
            bs_phi_idx = std::max(0, std::min(359, bs_phi_idx));

            // Table 7.3-1: clamp the COMBINED attenuation to A_max before adding the gain
            float bs_ant_att = bs_panel->antTheta[bs_theta_idx] + bs_panel->antPhi[bs_phi_idx];
            if (bs_panel->antModel == 1) {
                bs_ant_att = std::max(bs_ant_att, -SLS_ANTENNA_PATTERN_A_MAX_DB);
            }
            float bs_ant_gain = bs_ant_att + (bs_panel->antModel == 1 ? G_max : 0.0f);

            // UE-side antenna gain (ZOA / AOA, subtract UE downtilt)
            uint32_t ue_panel_idx = m_topology.utParams[uid].antPanelIdx;
            const AntPanelConfig* ue_panel = (ue_panel_idx < m_antPanelConfig->size())
                                             ? &(*m_antPanelConfig)[ue_panel_idx] : bs_panel;

            // UE-side: same eq 7.1-7/-8 mapping with the UT panel orientation.
            // UT orientation[0] stores the boresight zenith angle (90 = horizontal),
            // so spec downtilt beta = orientation[0] - 90 (BS stores the downtilt directly).
            float ue_theta_deg, ue_phi_deg, ue_psi_unused;
            gcsToLcs(m_topology.utParams[uid].antPanelOrientation[1],
                     m_topology.utParams[uid].antPanelOrientation[0] - 90.0f,
                     m_topology.utParams[uid].antPanelOrientation[2],
                     m_linkParams[linkIdx].theta_LOS_ZOA, m_linkParams[linkIdx].phi_LOS_AOA,
                     ue_theta_deg, ue_phi_deg, ue_psi_unused);

            int ue_theta_idx = static_cast<int>(std::round(ue_theta_deg));
            if (ue_theta_idx < 0 || ue_theta_idx >= 360) {
                ue_theta_idx = ue_theta_idx % 360;
                if (ue_theta_idx < 0) ue_theta_idx += 360;
            }
            ue_theta_idx = (ue_theta_idx > 180) ? 360 - ue_theta_idx : ue_theta_idx;

            int ue_phi_idx = static_cast<int>(std::round(ue_phi_deg));
            if (ue_phi_idx < 0 || ue_phi_idx > 359) {
                ue_phi_idx = ue_phi_idx % 360;
                if (ue_phi_idx < 0) ue_phi_idx += 360;
            }
            ue_phi_idx = std::max(0, std::min(359, ue_phi_idx));

            float ue_ant_att = ue_panel->antTheta[ue_theta_idx] + ue_panel->antPhi[ue_phi_idx];
            if (ue_panel->antModel == 1) {
                ue_ant_att = std::max(ue_ant_att, -SLS_ANTENNA_PATTERN_A_MAX_DB);
            }
            float ue_ant_gain = ue_ant_att + (ue_panel->antModel == 1 ? G_max : 0.0f);

            // Total: BS gain + UE gain - pathloss + SF (all dB, per element, no array gain)
            pl_sf_ant_gain[arrayIdx] = bs_ant_gain + ue_ant_gain - pathloss + SF;
        }
    }
}

// Explicit template instantiation for the supported scalar/complex types.
template class gpu3gppchan::slsChan<float, float2>;
