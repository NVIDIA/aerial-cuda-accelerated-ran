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

/**
 * @file sls_chan_isac.cpp
 * @brief ISAC (Integrated Sensing and Communication) channel implementation
 * 
 * Implements target channel model per 3GPP TR 38.901 Section 7.9.
 */

#include "sls_chan_isac.hpp"
#include "sls_chan_isac_selection.hpp"
#include "sls_chan.cuh"
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <random>
#include <fstream>
#include <chrono>
#include <cstdint>
#include <array>
#include <limits>

// Shared communication/ISAC element pattern (Table 7.3-1).
void calculateFieldComponents(const AntPanelConfig& antConfig, float theta, float phi,
                              float zeta, float& F_theta, float& F_phi);

namespace {
/** Field components and array phase of one antenna element toward one direction. */
struct IsacAntennaResponse final {
    float theta{};          //!< GCS theta field component after the LCS-to-GCS polarization rotation.
    float phi{};            //!< GCS phi field component after the LCS-to-GCS polarization rotation.
    cuComplex arrayPhase{}; //!< Element position phase term exp(j*2*pi*r_hat.d/lambda).
};

/**
 * Evaluate one ISAC antenna element toward a GCS direction (TR 38.901 7.1, 7.3).
 * @param[in] config Antenna panel configuration (element pattern, layout, polarization).
 * @param[in] orientation Panel orientation [downtilt or UT zenith, bearing, slant] in degrees.
 * @param[in] isCell True for a cell (STX/SRX) panel, false for a UT panel.
 * @param[in] antennaIndex Element index within the panel.
 * @param[in] thetaGcs GCS zenith angle in degrees.
 * @param[in] phiGcs GCS azimuth angle in degrees.
 * @return The rotated field components and the element's array phase.
 */
[[nodiscard]] IsacAntennaResponse calculateIsacAntennaResponse(
    const AntPanelConfig& config, const float* orientation, bool isCell,
    uint32_t antennaIndex, float thetaGcs, float phiGcs)
{
    float thetaLcs{}, phiLcs{}, psi{};
    // BS storage is [beta, alpha, gamma]; UT storage uses zenith in slot 0.
    const float alpha = orientation[1];
    const float beta = orientation[0] - (isCell ? 0.0f : 90.0f);
    const float gamma = orientation[2];
    gcsToLcs(alpha, beta, gamma, thetaGcs, phiGcs, thetaLcs, phiLcs, psi);
    float thetaField{}, phiField{};
    calculateFieldComponents(config, thetaLcs, phiLcs,
                             config.antPolarAngles[antennaIndex % config.antSize[4]],
                             thetaField, phiField);
    const float cosPsi = std::cos(psi);
    const float sinPsi = std::sin(psi);
    const auto position = gpu3gppchan::detail::antennaElementPosition(config, antennaIndex);
    const float theta = thetaLcs * static_cast<float>(M_PI) / 180.0f;
    const float phi = phiLcs * static_cast<float>(M_PI) / 180.0f;
    // Element coordinates are in wavelengths in the panel's local yz plane.
    const float phase = 2.0f * static_cast<float>(M_PI) *
        (std::sin(theta) * std::sin(phi) * position.y + std::cos(theta) * position.z);
    return {cosPsi * thetaField - sinPsi * phiField,
            sinPsi * thetaField + cosPsi * phiField,
            make_cuComplex(std::cos(phase), std::sin(phase))};
}
} // namespace

/**
 * Generate calibrated cluster delays and powers for one ISAC leg.
 * @param[in] delaySpreadNs RMS delay spread in nanoseconds.
 * @param[in] r_tao Cluster-delay distribution scaling factor.
 * @param[in] losInd LOS indicator for the link.
 * @param[in,out] nCluster Available cluster count on entry and retained count on return.
 * @param[in] K Ricean K-factor in dB.
 * @param[in] xi Per-cluster shadowing standard deviation in dB.
 * @param[in] outdoor_ind Outdoor-link indicator used by LOS scaling.
 * @param[out] delaysNs Retained cluster delays in nanoseconds.
 * @param[out] powers Retained normalized cluster powers in linear scale.
 * @param[out] strongest2clustersIdx Indices of the two strongest retained clusters.
 * @param[in,out] gen Random-number generator whose state is advanced.
 * @param[in,out] uniformDist Uniform distribution used for random draws.
 * @param[in,out] normalDist Normal distribution used for random draws.
 */
void genClusterDelayAndPower(float delaySpreadNs, float r_tao, uint8_t losInd,
                             uint16_t& nCluster, float K, float xi, uint8_t outdoor_ind,
                             float* delaysNs, float* powers, uint16_t* strongest2clustersIdx,
                             std::mt19937& gen,
                             std::uniform_real_distribution<float>& uniformDist,
                             std::normal_distribution<float>& normalDist);


// Forward declaration for shared path loss helper implemented in sls_chan_large_scale.cu
// h_e_state: persistent per-link UMa effective environment height (Table 7.4.1-1 NOTE 1);
// pass a fresh 0-initialized float to draw h_E anew for a standalone evaluation
float calPL(scenario_t scenario, bool isLos, float d_2d, float d_3d, float h_bs, float h_ut, float fc,
            bool optionalPlInd, std::mt19937& gen, std::uniform_real_distribution<float>& uniformDist,
            float& h_e_state, bool is_aerial);
float calLosProb(scenario_t scenario, float d_2d_out, float h_ut, const float force_los_prob[2],
                 uint8_t outdoor_ind, bool is_aerial);

std::uint32_t gpu3gppchan::detail::isacCrnSiteIndex(
    const std::vector<CellParam>& cells, std::uint32_t endpointIndex, bool isCell)
{
    if (!isCell) {
        throw std::invalid_argument("UE sensing endpoints do not have a CRN site field bank");
    }
    return cells.at(endpointIndex).siteId;
}

// ============================================================================
// Target CIR Memory Management
// ============================================================================

// ============================================================================
// ISAC wrappers (member definitions)
// ============================================================================

// Initialize ISAC (monostatic RPs or bistatic links)
template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::initializeIsacParams() {
    if (!m_sysConfig || m_sysConfig->isac_type == 0) {
        return;
    }
    m_targetChannelParams.isac_type = m_sysConfig->isac_type;
    
    if (m_sysConfig->isac_type == 1) {
        initializeMonostaticRefPoints();
    } else if (m_sysConfig->isac_type == 2) {
        initializeBistaticLinks();
    }
}

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::initializeMonostaticRefPoints() {
    m_hasMonostaticBackgroundCirPower = false;
    m_monostaticBackgroundCirPower.fill(0.0);
    m_monostaticBackgroundRayPower.fill(0.0);
    m_monostaticBackgroundScalarRayPower.fill(0.0);
    auto& cellParams = m_topology.cellParams;
    const auto& antPanelConfigs = *m_antPanelConfig;
    const auto& sysConfig = *m_sysConfig;
    auto& refPoints = m_targetChannelParams.monostaticRefPoints;

    refPoints.clear();
    refPoints.reserve(cellParams.size());

    // Get Gamma distribution parameters for TRP monostatic background channel per 3GPP TR 38.901 Table 7.9.4.2-1
    const MonostaticRpGammaParams gammaParams = getTrpMonostaticGammaParams(sysConfig.scenario);

    // STX/SRX velocity for TRP monostatic (TRP is stationary)
    const float stx_srx_velocity[3] = {0.0f, 0.0f, 0.0f};

    // Track last generated site's RPs (cells are ordered by siteId)
    uint32_t lastSiteId = std::numeric_limits<uint32_t>::max();  // Invalid initial value
    MonostaticReferencePoint currentSiteRps[3];

    // For each cell, create monostatic reference points
    for (size_t bs_idx = 0; bs_idx < cellParams.size(); ++bs_idx) {
        const auto& cell = cellParams[bs_idx];

        // Generate new RPs only if this is a new site
        // TODO: check whether RP locations should be regenerated per panel (not shared across co-sited cells)
        if (cell.siteId != lastSiteId) {
            generateMonostaticReferencePoints(
                cell.loc,                      // Site location
                gammaParams,
                cell.antPanelOrientation,      // RP inherits orientation
                stx_srx_velocity,              // TRP is stationary
                currentSiteRps);
            lastSiteId = cell.siteId;
        }

        MonostaticReferencePoints ref;
        ref.bs_id = static_cast<uint32_t>(bs_idx);

        // STX reference point (TX antenna panel)
        ref.stx_loc = cell.loc;
        ref.stx_ant_panel_idx = cell.antPanelIdx;
        ref.stx_orientation[0] = cell.antPanelOrientation[0];  // Downtilt
        ref.stx_orientation[1] = cell.antPanelOrientation[1];  // Bearing
        ref.stx_orientation[2] = cell.antPanelOrientation[2];  // Slant

        // SRX reference point (same or different antenna panel)
        // Per 3GPP TR 38.901, monostatic sensing can use same panel (full duplex) or different panel on same BS
        ref.same_antenna_panel = 1;  // Default: same panel
        ref.srx_loc = cell.loc;
        ref.srx_ant_panel_idx = cell.antPanelIdx;
        ref.srx_orientation[0] = cell.antPanelOrientation[0];
        ref.srx_orientation[1] = cell.antPanelOrientation[1];
        ref.srx_orientation[2] = cell.antPanelOrientation[2];

        // Distance between STX and SRX (0 if same panel)
        ref.stx_srx_distance = 0.0f;

        // Use the generated RPs for this site and align orientation to this cell
        // Note: LSP and clusters are generated later by generateRpClusters() after CRN is ready
        for (int i = 0; i < 3; ++i) {
            ref.background_rps[i] = currentSiteRps[i];
            ref.background_rps[i].orientation[0] = cell.antPanelOrientation[0];
            ref.background_rps[i].orientation[1] = cell.antPanelOrientation[1];
            ref.background_rps[i].orientation[2] = cell.antPanelOrientation[2];
            
            auto& rp = ref.background_rps[i];
            
            // Calculate distances
            rp.d_2d = calculateDistance2DTarget(cell.loc, rp.loc);
            rp.d_3d = calculateDistance3DTarget(cell.loc, rp.loc);
            
            // Calculate angles (Step 4: AOA = AOD for monostatic)
            calculateAngles3D(cell.loc, rp.loc, rp.los_zod, rp.los_aod);
            rp.los_zoa = rp.los_zod;  // Monostatic: arrival = departure
            rp.los_aoa = rp.los_aod;
        }

        refPoints.push_back(ref);
    }
}

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::generateRpClusters() {
    // Generate LSP and clusters for monostatic reference points
    // This must be called AFTER generateCRN() since calIsacLsp requires CRN tables
    
    if (m_sysConfig->isac_type != 1) {
        return;  // Only for monostatic
    }
    
    auto& refPoints = m_targetChannelParams.monostaticRefPoints;
    const auto& cellParams = m_topology.cellParams;
    const float fc = m_simConfig->center_freq_hz;
    const Scenario scenario = m_sysConfig->scenario;
    const bool optionalPlInd = (m_sysConfig->optional_pl_ind != 0);
    
    for (size_t bs_idx = 0; bs_idx < refPoints.size(); ++bs_idx) {
        auto& ref = refPoints[bs_idx];
        const auto& cell = cellParams[bs_idx];
        
        for (int i = 0; i < 3; ++i) {
            auto& rp = ref.background_rps[i];
            
            // Step 3: NLOS propagation condition for all RP channels
            const bool isLos = false;  // NLOS per spec
            const bool isIndoor = false;
            
            // Background RPs are independent links even when communication and
            // target LSPs use spatial fields (7.9.5.1). Cache one realization per
            // RP/drop without advancing the target/communication random stream.
            std::seed_seq rpSeed{m_randSeed, m_crnDropIndex, cell.siteId,
                                 static_cast<uint32_t>(i), 0x49534143U};
            std::mt19937 rpGenerator(rpSeed);
            std::normal_distribution<float> rpNormal(0.0f, 1.0f);
            std::array<float, 8> independentInputs{};
            for (float& input : independentInputs) {
                input = rpNormal(rpGenerator);
            }
            const IsacLsp lsp = calIsacLsp(
                static_cast<scenario_t>(scenario), isLos, isIndoor, fc,
                rp.d_2d, rp.d_3d, cell.loc.z, rp.loc.z, rp.loc.x, rp.loc.y,
                cell.siteId, false, m_topology.nUT + static_cast<uint32_t>(i),
                &independentInputs);
            rp.delay_spread_ns = lsp.delay_spread_ns;
            rp.asd = lsp.asd;
            rp.asa = lsp.asa;
            rp.shadow_fading = lsp.shadow_fading;
            rp.ricean_k = lsp.ricean_k;
            rp.zsd = lsp.zsd;
            rp.zsa = lsp.zsa;
            rp.delta_tau_ns = lsp.delta_tau_ns;
            // 38.901 7.9.4.2 Step 4 monostatic reciprocity: the RP arrival
            // angular spreads equal the corresponding departure spreads.
            rp.asa = rp.asd;
            rp.zsa = rp.zsd;
            // The zero-ZOD-offset exception in 7.9.4.2 applies to UT
            // monostatic sensing, not this TRP-to-terrestrial-RP link.
            float zodOffset = 0.0f;
            if (scenario == scenario_t::UMa) {
                const float lgfc = m_cmnLinkParams.lgfc;
                zodOffset = 7.66f * lgfc - 5.96f - std::pow(
                    10.0f, (0.208f * lgfc - 0.782f) *
                        std::log10(std::max(25.0f, rp.d_2d)) +
                        (2.03f - 0.13f * lgfc) - 0.07f * (rp.loc.z - 1.5f));
            } else if (scenario == scenario_t::UMi) {
                zodOffset = -std::pow(10.0f,
                    -1.5f * std::log10(std::max(10.0f, rp.d_2d)) + 3.3f);
            } else if (scenario == scenario_t::RMa) {
                zodOffset = detail::rmaZodOffsetDegrees(std::max(rp.d_2d, 1.0f));
            }
            // Generate clusters/rays for this RP
            genTargetClustersFromLsp(
                rp.delay_spread_ns, rp.asd, rp.asa, rp.zsd, rp.zsa,
                lsp.mu_lgZSD, zodOffset, rp.ricean_k,
                rp.los_aoa, rp.los_aod, rp.los_zoa, rp.los_zod,
                isLos,
                rp.clusters);
            // The same monostatic reciprocity applies to the individual RP
            // arrival and departure ray angles.
            rp.clusters.ray_phi_AOA = rp.clusters.ray_phi_AOD;
            rp.clusters.ray_theta_ZOA = rp.clusters.ray_theta_ZOD;
            
            // Calculate pathloss (convert Hz to GHz for calPL); rp.h_e keeps the per-RP
            // h_E draw (Table 7.4.1-1 NOTE 1) so re-evaluations reuse the same value
            rp.pathloss = calPL(
                static_cast<scenario_t>(scenario), isLos,
                rp.d_2d, rp.d_3d, cell.loc.z, rp.loc.z,
                fc / 1e9f, optionalPlInd, m_gen, m_uniformDist, rp.h_e, false);
        }
    }
}

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::initializeBistaticLinks() {
    auto& cellParams = m_topology.cellParams;
    auto& utParams = m_topology.utParams;
    const auto& antPanelConfigs = *m_antPanelConfig;
    const auto& sysConfig = *m_sysConfig;
    auto& refPoints = m_targetChannelParams.bistaticLinks;

    refPoints.clear();

    // Option 1: BS-to-BS bistatic (different BS as RX)
    for (size_t tx_idx = 0; tx_idx < cellParams.size(); ++tx_idx) {
        for (size_t rx_idx = 0; rx_idx < cellParams.size(); ++rx_idx) {
            if (tx_idx == rx_idx) {
                continue;  // Skip same BS
            }

            const auto& tx_cell = cellParams[tx_idx];
            const auto& rx_cell = cellParams[rx_idx];

            BistaticLinkEndpoints ref;

            // STX (transmitter BS)
            ref.stx_id = static_cast<uint32_t>(tx_idx);
            ref.stx_is_cell = 1;
            ref.stx_loc = tx_cell.loc;
            ref.stx_ant_panel_idx = tx_cell.antPanelIdx;
            ref.stx_orientation[0] = tx_cell.antPanelOrientation[0];
            ref.stx_orientation[1] = tx_cell.antPanelOrientation[1];
            ref.stx_orientation[2] = tx_cell.antPanelOrientation[2];

            // SRX (receiver BS)
            ref.srx_id = static_cast<uint32_t>(rx_idx);
            ref.srx_is_cell = 1;
            ref.srx_loc = rx_cell.loc;
            ref.srx_ant_panel_idx = rx_cell.antPanelIdx;
            ref.srx_orientation[0] = rx_cell.antPanelOrientation[0];
            ref.srx_orientation[1] = rx_cell.antPanelOrientation[1];
            ref.srx_orientation[2] = rx_cell.antPanelOrientation[2];

            // Baseline distance
            ref.baseline_distance = calculateDistance3DTarget(ref.stx_loc, ref.srx_loc);

            refPoints.push_back(ref);
        }
    }

    // Option 2: BS-to-UE bistatic (UE as sensing receiver)
    for (size_t tx_idx = 0; tx_idx < cellParams.size(); ++tx_idx) {
        for (size_t rx_idx = 0; rx_idx < utParams.size(); ++rx_idx) {
            const auto& tx_cell = cellParams[tx_idx];
            const auto& rx_ut = utParams[rx_idx];

            BistaticLinkEndpoints ref;

            // STX (transmitter BS)
            ref.stx_id = static_cast<uint32_t>(tx_idx);
            ref.stx_is_cell = 1;
            ref.stx_loc = tx_cell.loc;
            ref.stx_ant_panel_idx = tx_cell.antPanelIdx;
            ref.stx_orientation[0] = tx_cell.antPanelOrientation[0];
            ref.stx_orientation[1] = tx_cell.antPanelOrientation[1];
            ref.stx_orientation[2] = tx_cell.antPanelOrientation[2];

            // SRX (receiver UE)
            ref.srx_id = static_cast<uint32_t>(rx_idx);
            ref.srx_is_cell = 0;
            ref.srx_loc = rx_ut.loc;
            ref.srx_ant_panel_idx = rx_ut.antPanelIdx;
            ref.srx_orientation[0] = rx_ut.antPanelOrientation[0];
            ref.srx_orientation[1] = rx_ut.antPanelOrientation[1];
            ref.srx_orientation[2] = rx_ut.antPanelOrientation[2];

            // Baseline distance
            ref.baseline_distance = calculateDistance3DTarget(ref.stx_loc, ref.srx_loc);

            refPoints.push_back(ref);
        }
    }
}

void TargetCIR::allocate(uint32_t nTxAnt_, uint32_t nRxAnt_, uint32_t nSnapshots_, uint16_t nMaxTaps) {
    if (ownsMemory) {
        deallocate();
    }
    
    nTxAnt = nTxAnt_;
    nRxAnt = nRxAnt_;
    nSnapshots = nSnapshots_;
    max_taps = nMaxTaps;
    
    const size_t cirSize = static_cast<size_t>(nSnapshots) * nRxAnt * nTxAnt * nMaxTaps;
    cirCoe = new cuComplex[cirSize];
    ownsMemory = true;
    cirNormDelay = new uint16_t[nMaxTaps];
    cirNtaps = new uint16_t[1];
    
    std::fill(cirCoe, cirCoe + cirSize, make_cuComplex(0.0f, 0.0f));
    std::fill(cirNormDelay, cirNormDelay + nMaxTaps, 0);
    cirNtaps[0] = 0;
}

void TargetCIR::deallocate() {
    if (ownsMemory) {
        delete[] cirCoe;
        delete[] cirNormDelay;
        delete[] cirNtaps;
        cirCoe = nullptr;
        cirNormDelay = nullptr;
        cirNtaps = nullptr;
        nTxAnt = 0;
        nRxAnt = 0;
        nSnapshots = 0;
        max_taps = 0;
        ownsMemory = false;
    }
}

// ============================================================================
// Geometric Calculations
// ============================================================================

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::calculateAngles3D(const Coordinate& loc1, const Coordinate& loc2,
                       float& theta_ZOD, float& phi_AOD) {
    // Vector from loc1 to loc2
    const float dx = loc2.x - loc1.x;
    const float dy = loc2.y - loc1.y;
    const float dz = loc2.z - loc1.z;
    
    // 3D distance
    const float d3d = std::sqrt(dx * dx + dy * dy + dz * dz);
    
    if (d3d < 1e-6f) {
        // Points are essentially the same
        theta_ZOD = 90.0f;
        phi_AOD = 0.0f;
        return;
    }
    
    // Azimuth angle (in horizontal plane)
    phi_AOD = std::atan2(dy, dx) * 180.0f / M_PI;
    
    // Zenith angle (from vertical axis)
    // theta = acos(dz / d3d), where 0° is zenith (up), 90° is horizontal, 180° is nadir (down)
    theta_ZOD = std::acos(std::clamp(dz / d3d, -1.0f, 1.0f)) * 180.0f / M_PI;
}

template <typename Tscalar, typename Tcomplex>
float gpu3gppchan::slsChan<Tscalar, Tcomplex>::calculateBistaticAngle(float theta_incident, float phi_incident,
                             float theta_scattered, float phi_scattered) {
    // Convert angles to radians
    const float theta_i_rad = theta_incident * M_PI / 180.0f;
    const float phi_i_rad = phi_incident * M_PI / 180.0f;
    const float theta_s_rad = theta_scattered * M_PI / 180.0f;
    const float phi_s_rad = phi_scattered * M_PI / 180.0f;
    
    // Convert to unit direction vectors
    // k_i: incident-ray direction at the SPST (SPST -> STX)
    const float k_i_x = std::sin(theta_i_rad) * std::cos(phi_i_rad);
    const float k_i_y = std::sin(theta_i_rad) * std::sin(phi_i_rad);
    const float k_i_z = std::cos(theta_i_rad);
    
    // k_s: scattered-ray direction at the SPST (SPST -> SRX)
    const float k_s_x = std::sin(theta_s_rad) * std::cos(phi_s_rad);
    const float k_s_y = std::sin(theta_s_rad) * std::sin(phi_s_rad);
    const float k_s_z = std::cos(theta_s_rad);
    
    // Dot product: k_i · k_s
    const float dot_product = k_i_x * k_s_x + k_i_y * k_s_y + k_i_z * k_s_z;
    
    // Bistatic angle: β = acos(k_i · k_s)
    // Co-located monostatic endpoints produce beta = 0 degrees.
    const float bistatic_angle_rad = std::acos(std::clamp(dot_product, -1.0f, 1.0f));
    
    return bistatic_angle_rad * 180.0f / M_PI;
}

// RCS Constants for UAV per 3GPP TR 38.901 Table 7.9.2.1-1 and 7.9.2.2-1
// ============================================================================

// RCS Model 1: UAV with small size (Table 7.9.2.1-1)
constexpr float UAV_SMALL_SIGMA_M_DBSM = -12.81f;   // 10*log10(σ_M) in dBsm
constexpr float UAV_SMALL_SIGMA_S_DB = 3.74f;       // σ_σS_dB in dB

// XPR parameters for UAV (Table 7.9.2.2-1)
constexpr float UAV_XPR_MU_DB = 13.75f;             // μ_XPR in dB
constexpr float UAV_XPR_SIGMA_DB = 7.07f;           // σ_XPR in dB

// ============================================================================
// RCS Calculation (3GPP TR 38.901 Section 7.9.2.1)
// ============================================================================

/**
 * Calculate the stochastic component σ_S of RCS per 3GPP TR 38.901 Eq. 7.9.2-1
 * 
 * σ_S follows log-normal distribution where:
 * μ_σS_dB = -ln(10)/20 * σ_σS_dB²
 * 
 * @param sigma_sigma_s_db Standard deviation σ_σS_dB in dB
 * @return float Stochastic RCS component σ_S in linear scale
 */
template <typename Tscalar, typename Tcomplex>
float gpu3gppchan::slsChan<Tscalar, Tcomplex>::calculateRcsSigmaS(float sigma_sigma_s_db) {
    // Per Eq. 7.9.2-1: μ_σS_dB = -ln(10)/20 * σ_σS_dB²
    const float mu_sigma_s_db = -std::log(10.0f) / 20.0f * sigma_sigma_s_db * sigma_sigma_s_db;
    
    // Generate 10*log10(σ_S) ~ N(μ_σS_dB, σ_σS_dB²)
    std::normal_distribution<float> normal_dist(mu_sigma_s_db, sigma_sigma_s_db);
    // Section 7.9.4.1 Step 10 caps each stochastic RCS realization at
    // mu + 3*sigma before it is converted to linear power.
    const float sigma_s_db = std::min(
        normal_dist(m_gen), mu_sigma_s_db + 3.0f * sigma_sigma_s_db);
    
    // Convert to linear scale
    return std::pow(10.0f, sigma_s_db / 10.0f);
}

/**
 * Calculate XPR (Cross Polarization Ratio) for UAV per Table 7.9.2.2-1
 * 
 * @return float XPR κ in linear scale
 */
template <typename Tscalar, typename Tcomplex>
float gpu3gppchan::slsChan<Tscalar, Tcomplex>::calculateUavXpr() {
    // XPR is log-Normal distributed: κ = 10^(X/10) where X ~ N(μ_XPR, σ_XPR²)
    std::normal_distribution<float> normal_dist(UAV_XPR_MU_DB, UAV_XPR_SIGMA_DB);
    const float xpr_db = normal_dist(m_gen);
    
    return std::pow(10.0f, xpr_db / 10.0f);
}

template <typename Tscalar, typename Tcomplex>
float gpu3gppchan::slsChan<Tscalar, Tcomplex>::calculateRCS(const StParam& st, uint32_t spst_idx,
                   float theta_incident, float phi_incident,
                   float theta_scattered, float phi_scattered,
                   float bistatic_angle, float stochasticScale) {
    if (spst_idx >= st.n_spst || spst_idx >= st.spst_configs.size()) {
        throw std::out_of_range("SPST index out of range");
    }
    
    const SpstParam& spst = st.spst_configs[spst_idx];
    
    float sigma_RCS_linear;
    
    if (st.rcs_model == 1) {
        // ============================================================
        // RCS Model 1: UAV with small size / Human (Table 7.9.2.1-1)
        // ============================================================
        // Per 3GPP TR 38.901 Eq. 7.9.2-2:
        // σ_MD_dB(θ_i, φ_i, θ_s, φ_s) = max(10*lg(σ_M) - 3*sin(β/2), σ_FS)
        // where:
        //   β ∈ [0°, 180°] is the bistatic angle
        //   σ_FS is for forward scattering effect (set to -∞, i.e., not applicable)
        //
        // Total RCS: σ_RCS = σ_M * σ_D * σ_S
        // where σ_D = 1 for Model 1 (angular independent)
        
        const float sigma_M_dbsm = spst.rcs_sigma_m_dbsm;  // 10*lg(σ_M)
        
        // Bistatic attenuation: -3*sin(β/2) dB
        const float bistatic_angle_rad = bistatic_angle * M_PI / 180.0f;
        const float bistatic_attenuation_db = 3.0f * std::sin(bistatic_angle_rad / 2.0f);
        
        // σ_MD_dB = 10*lg(σ_M) - 3*sin(β/2)
        // Note: σ_FS = -∞ means we don't apply forward scattering floor
        const float sigma_MD_dbsm = sigma_M_dbsm - bistatic_attenuation_db;
        
        // σ_D = 1 for Model 1 (angular independent), so σ_MD = σ_M in linear
        // But we apply the bistatic attenuation to σ_M directly
        const float sigma_MD_linear = std::pow(10.0f, sigma_MD_dbsm / 10.0f);
        
        // Apply the retained stochastic component with the current angular response.
        const float sigma_S = stochasticScale;
        
        // Total RCS: σ_RCS = σ_MD * σ_S
        sigma_RCS_linear = sigma_MD_linear * sigma_S;
        
    } else if (st.rcs_model == 2) {
        // ============================================================
        // RCS Model 2: UAV with large size / Vehicle / AGV (Eq. 7.9.2-3)
        // ============================================================
        // Per 3GPP TR 38.901 Eq. 7.9.2-3:
        // σ_MD_dB(θ_i, φ_i, θ_s, φ_s) = max(G_max - min{-(σ^V_dB(θ) + σ^H_dB(φ)), σ_max}
        //                                    - k1*sin(k2*β/2) + 5*log10(cos(β/2)),
        //                                    G_max - σ_max,
        //                                    σ_FS)
        //
        // For UAV with large size: k1 = 6.05, k2 = 1.33
        // (θ, φ) are zenith/azimuth of the bisector of incident and scattered rays
        
        const float bistatic_angle_rad = bistatic_angle * M_PI / 180.0f;

        // Clause 7.9.2.1 defines the angular RCS pattern in the sensing
        // target's local coordinate system. Convert both ray directions from
        // GCS before selecting the roof/front/side pattern. This is the inverse
        // of transformSpstToGCS(): undo target azimuth, then target elevation.
        const auto angleToTargetLcs = [&st](float theta_deg, float phi_deg) {
            const float theta = theta_deg * static_cast<float>(M_PI) / 180.0f;
            const float phi = phi_deg * static_cast<float>(M_PI) / 180.0f;
            const float x_gcs = std::sin(theta) * std::cos(phi);
            const float y_gcs = std::sin(theta) * std::sin(phi);
            const float z_gcs = std::cos(theta);

            const float azimuth = st.orientation[0] * static_cast<float>(M_PI) / 180.0f;
            const float elevation = st.orientation[1] * static_cast<float>(M_PI) / 180.0f;
            const float x_pitched = std::cos(azimuth) * x_gcs + std::sin(azimuth) * y_gcs;
            const float y_lcs = -std::sin(azimuth) * x_gcs + std::cos(azimuth) * y_gcs;
            const float x_lcs = std::cos(elevation) * x_pitched + std::sin(elevation) * z_gcs;
            const float z_lcs = -std::sin(elevation) * x_pitched + std::cos(elevation) * z_gcs;

            const float theta_lcs = std::acos(std::clamp(z_lcs, -1.0f, 1.0f));
            float phi_lcs = std::atan2(y_lcs, x_lcs);
            if (phi_lcs < 0.0f) {
                phi_lcs += 2.0f * static_cast<float>(M_PI);
            }
            return std::array<float, 2>{
                theta_lcs * 180.0f / static_cast<float>(M_PI),
                phi_lcs * 180.0f / static_cast<float>(M_PI)};
        };
        const auto incident_lcs = angleToTargetLcs(theta_incident, phi_incident);
        const auto scattered_lcs = angleToTargetLcs(theta_scattered, phi_scattered);

        const auto unitVector = [](const std::array<float, 2>& angles) {
            const float theta = angles[0] * static_cast<float>(M_PI) / 180.0f;
            const float phi = angles[1] * static_cast<float>(M_PI) / 180.0f;
            return std::array<float, 3>{
                std::sin(theta) * std::cos(phi),
                std::sin(theta) * std::sin(phi),
                std::cos(theta)};
        };
        const auto incidentVector = unitVector(incident_lcs);
        const auto scatteredVector = unitVector(scattered_lcs);
        const std::array<float, 3> bisectorVector{
            incidentVector[0] + scatteredVector[0],
            incidentVector[1] + scatteredVector[1],
            incidentVector[2] + scatteredVector[2]};
        const float bisectorNorm = std::sqrt(
            bisectorVector[0] * bisectorVector[0] +
            bisectorVector[1] * bisectorVector[1] +
            bisectorVector[2] * bisectorVector[2]);
        // The bisector is undefined for exactly antipodal rays. Use the
        // incident direction as a deterministic limiting convention.
        const auto& normalizedBisector =
            bisectorNorm > 1e-6f ? bisectorVector : incidentVector;
        const float normalization = bisectorNorm > 1e-6f ? bisectorNorm : 1.0f;
        const float theta_bisector = std::acos(std::clamp(
            normalizedBisector[2] / normalization, -1.0f, 1.0f)) *
            180.0f / static_cast<float>(M_PI);
        float phi_bisector = std::atan2(
            normalizedBisector[1], normalizedBisector[0]) *
            180.0f / static_cast<float>(M_PI);
        
        // Normalize phi_bisector to [0, 360)
        while (phi_bisector < 0.0f) phi_bisector += 360.0f;
        while (phi_bisector >= 360.0f) phi_bisector -= 360.0f;
        
        // RCS pattern parameters for UAV with large size (Table 7.9.2.1-2)
        // Select parameters based on angular region
        float G_max, sigma_max, phi_center, phi_3dB, theta_center, theta_3dB;
        bool disable_sigma_H = false;  // Per NOTE: σ^H_dB(φ) = 0 for roof/bottom
        
        if (theta_bisector >= 0.0f && theta_bisector < 45.0f) {
            // Roof region: θ ∈ [0, 45)
            G_max = 13.55f; sigma_max = 20.42f;
            theta_center = 0.0f; theta_3dB = 4.93f;
            phi_center = 0.0f; phi_3dB = 1.0f;  // Not used (σ^H_dB = 0)
            disable_sigma_H = true;
        } else if (theta_bisector >= 135.0f && theta_bisector <= 180.0f) {
            // Bottom region: θ ∈ [135, 180]
            G_max = 13.55f; sigma_max = 20.42f;
            theta_center = 180.0f; theta_3dB = 4.93f;
            phi_center = 0.0f; phi_3dB = 1.0f;  // Not used (σ^H_dB = 0)
            disable_sigma_H = true;
        } else if (phi_bisector >= 45.0f && phi_bisector < 135.0f) {
            // Left region: θ ∈ [45, 135), φ ∈ [45, 135)
            G_max = 7.43f; sigma_max = 14.30f;
            phi_center = 90.0f; phi_3dB = 7.13f;
            theta_center = 90.0f; theta_3dB = 8.68f;
        } else if (phi_bisector >= 135.0f && phi_bisector < 225.0f) {
            // Back region: θ ∈ [45, 135), φ ∈ [135, 225)
            G_max = 3.99f; sigma_max = 10.86f;
            phi_center = 180.0f; phi_3dB = 10.09f;
            theta_center = 90.0f; theta_3dB = 11.43f;
        } else if (phi_bisector >= 225.0f && phi_bisector < 315.0f) {
            // Right region: θ ∈ [45, 135), φ ∈ [225, 315)
            G_max = 7.43f; sigma_max = 14.30f;
            phi_center = 270.0f; phi_3dB = 7.13f;
            theta_center = 90.0f; theta_3dB = 8.68f;
        } else {
            // Front region: θ ∈ [45, 135), φ ∈ [-45, 45) = [315, 360) ∪ [0, 45)
            G_max = 1.02f; sigma_max = 7.89f;
            phi_center = 0.0f; phi_3dB = 14.19f;
            theta_center = 90.0f; theta_3dB = 16.53f;
        }
        
        // k1, k2 parameters (per target type)
        const float k1 = 6.05f;   // UAV with large size
        const float k2 = 1.33f;   // UAV with large size
        
        // Calculate angular pattern attenuation
        // σ^V_dB(θ) = -min{12*((θ - θ_center)/θ_3dB)², σ_max}
        const float theta_term = std::pow((theta_bisector - theta_center) / theta_3dB, 2.0f);
        const float sigma_V_db = -std::min(12.0f * theta_term, sigma_max);
        
        // σ^H_dB(φ) = -min{12*((φ - φ_center)/φ_3dB)², σ_max}
        // Per NOTE: When θ ∈ [0,45] or [135,180], σ^H_dB(φ) = 0
        float sigma_H_db = 0.0f;
        if (!disable_sigma_H) {
            float phi_diff = phi_bisector - phi_center;
            // Normalize to [-180, 180]
            while (phi_diff > 180.0f) phi_diff -= 360.0f;
            while (phi_diff < -180.0f) phi_diff += 360.0f;
            const float phi_term = std::pow(phi_diff / phi_3dB, 2.0f);
            sigma_H_db = -std::min(12.0f * phi_term, sigma_max);
        }
        
        // Bistatic components
        const float bistatic_sin_term = k1 * std::sin(k2 * bistatic_angle_rad / 2.0f);
        const float cos_half_beta = std::cos(bistatic_angle_rad / 2.0f);
        const float bistatic_cos_term = (std::abs(cos_half_beta) > 1e-6f) ? 
                                        5.0f * std::log10(std::abs(cos_half_beta)) : -50.0f;
        
        // Combined σ_MD_dB per Eq. 7.9.2-3
        const float angular_pattern = G_max - std::min(-(sigma_V_db + sigma_H_db), sigma_max);
        const float sigma_MD_dbsm = std::max({
            angular_pattern - bistatic_sin_term + bistatic_cos_term,
            G_max - sigma_max,
            -100.0f  // σ_FS = -∞ (use -100 dBsm as floor)
        });
        
        const float sigma_MD_linear = std::pow(10.0f, sigma_MD_dbsm / 10.0f);
        
        // Apply the retained stochastic component with the current angular response.
        const float sigma_S = stochasticScale;
        
        // Total RCS: σ_RCS = σ_MD * σ_S
        sigma_RCS_linear = sigma_MD_linear * sigma_S;
        
    } else {
        throw std::invalid_argument("Invalid RCS model: must be 1 or 2");
    }
    
    return sigma_RCS_linear;
}

// ============================================================================
// Target Doppler Calculation
// ============================================================================

template <typename Tscalar, typename Tcomplex>
float gpu3gppchan::slsChan<Tscalar, Tcomplex>::calculateTargetDoppler(const float target_velocity[3],
                             float theta_incident, float phi_incident,
                             float theta_scattered, float phi_scattered,
    float lambda_0) {
    // Convert angles to radians
    const float theta_i_rad = theta_incident * M_PI / 180.0f;
    const float phi_i_rad = phi_incident * M_PI / 180.0f;
    const float theta_s_rad = theta_scattered * M_PI / 180.0f;
    const float phi_s_rad = phi_scattered * M_PI / 180.0f;
    
    // Unit vectors in incident and scattered directions
    // k_i: TX → Target
    const float k_i_x = std::sin(theta_i_rad) * std::cos(phi_i_rad);
    const float k_i_y = std::sin(theta_i_rad) * std::sin(phi_i_rad);
    const float k_i_z = std::cos(theta_i_rad);
    
    // k_s: Target → RX
    const float k_s_x = std::sin(theta_s_rad) * std::cos(phi_s_rad);
    const float k_s_y = std::sin(theta_s_rad) * std::sin(phi_s_rad);
    const float k_s_z = std::cos(theta_s_rad);
    
    // Target velocity vector
    const float vx = target_velocity[0];
    const float vy = target_velocity[1];
    const float vz = target_velocity[2];
    
    // Equation 7.9.4-5 uses both unit vectors at the SPST. k_i is supplied
    // in the STX-to-SPST direction, so its SPST-side vector is -k_i; k_s is
    // already SPST-to-SRX. Thus a monostatic target receding along k_i has
    // the expected negative two-way Doppler.
    const float doppler_component = (vx * (k_s_x - k_i_x) +
                                     vy * (k_s_y - k_i_y) +
                                     vz * (k_s_z - k_i_z)) / lambda_0;
    
    return doppler_component;
}

// ============================================================================
// Path Parameter Calculation
// ============================================================================

/**
 * Calculate the per-drop ISAC LOS probability using the scenario model
 * Uses same LOS probability models as communication channels
 * 
 * @param d_2d 2D distance in meters
 * @param h_target Target height in meters
 * @param scenario Network scenario
 * @return float LOS probability [0, 1]
 */
template <typename Tscalar, typename Tcomplex>
float gpu3gppchan::slsChan<Tscalar, Tcomplex>::calculateIsacLosProb(float d_2d, float h_target,
                                                       const StParam& target, Scenario scenario) {
    // Derive LOS probability parameters from target attributes and system config.
    const float* force_los_prob = m_sysConfig->force_los_prob;  // system-level overrides (-1 uses model)
    const uint8_t outdoor_ind = target.outdoor_ind;             // 0: indoor, 1: outdoor
    const bool is_aerial = (target.target_type == SensingTargetType::UAV);
    const float losProb = calLosProb(static_cast<scenario_t>(scenario), d_2d, h_target,
                                     force_los_prob, outdoor_ind, is_aerial);
    return std::clamp(losProb, 0.0f, 1.0f);
}

// Member wrapper
template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::calculateIncidentPath(
    const Coordinate& tx_loc,
    const Coordinate& target_loc,
    const StParam& target,
    float fc, Scenario scenario,
    TargetIncidentPath& incident,
    uint32_t crnSiteIdx, uint32_t crnPointIdx) {
    // Calculate distances
    incident.d3d = calculateDistance3DTarget(tx_loc, target_loc);
    incident.d2d = calculateDistance2DTarget(tx_loc, target_loc);
    
    // Calculate departure angles (from TX perspective)
    calculateAngles3D(tx_loc, target_loc, incident.theta_ZOD, incident.phi_AOD);
    
    // Calculate arrival angles at target (incident direction)
    // These are opposite to departure angles from TX
    calculateAngles3D(target_loc, tx_loc, incident.theta_ZOA_i, incident.phi_AOA_i);
    
    // Step 2: Determine LOS/NLOS for STX-SPST link
    const float los_prob = calculateIsacLosProb(incident.d2d, target_loc.z, target, scenario);
    const bool need_new_los = m_updateLosState || !incident.los_initialized;
    if (need_new_los) {
        std::uniform_real_distribution<float> uniform_dist(0.0f, 1.0f);
        const uint8_t los = (uniform_dist(m_gen) < los_prob) ? 1 : 0;
        if (!incident.los_initialized || los != incident.los_ind) {
            incident.h_e = 0.0f;
        }
        incident.los_ind = los;
        incident.los_initialized = true;
    }

    // Step 3: Calculate path loss (convert Hz to GHz for calPL); incident.h_e keeps the
    // per-link h_E draw (Table 7.4.1-1 NOTE 1) so re-evaluations reuse the same value
    const bool is_aerial_target = (target.target_type == SensingTargetType::UAV);
    const bool optionalPlInd = (m_sysConfig->optional_pl_ind != 0);
    const float fc_ghz = fc / 1e9f;
    incident.pathloss = calPL(
        static_cast<scenario_t>(scenario),
        incident.los_ind != 0,
        incident.d2d, incident.d3d,
        tx_loc.z, target_loc.z,
        fc_ghz,
        optionalPlInd,
        m_gen, m_uniformDist,
        incident.h_e,
        is_aerial_target);
    
    // Step 4: Generate full LSP set (SF/DS/ASD/ASA/ZSD/ZSA/K/DT) using shared model
    const IsacLsp lsp = calIsacLsp(
        static_cast<scenario_t>(scenario), incident.los_ind != 0,
        target.outdoor_ind == 0,  // indoor_ind: true if indoor
        fc, incident.d2d, incident.d3d, tx_loc.z, target_loc.z,
        target_loc.x, target_loc.y, crnSiteIdx, is_aerial_target, crnPointIdx);
    incident.shadow_fading = lsp.shadow_fading;
    incident.delay_spread_ns = lsp.delay_spread_ns;
    incident.asd = lsp.asd;
    incident.asa = lsp.asa;
    incident.zsd = lsp.zsd;
    incident.zsa = lsp.zsa;
    incident.mu_lgZSD = lsp.mu_lgZSD;
    incident.ricean_k = lsp.ricean_k;
    incident.delta_tau_ns = lsp.delta_tau_ns;
}

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::calculateScatteredPath(
    const Coordinate& target_loc,
    const Coordinate& rx_loc,
    const StParam& target,
    float fc, Scenario scenario,
    TargetScatteredPath& scattered,
    bool is_monostatic,
    const TargetIncidentPath* incident_path,
    uint32_t crnSiteIdx, uint32_t crnPointIdx) {
    const bool is_aerial_target = (target.target_type == SensingTargetType::UAV);
    // Calculate distances
    scattered.d3d = calculateDistance3DTarget(target_loc, rx_loc);
    scattered.d2d = calculateDistance2DTarget(target_loc, rx_loc);
    
    // Calculate departure angles from target (scattered direction)
    calculateAngles3D(target_loc, rx_loc, scattered.theta_ZOD_s, scattered.phi_AOD_s);
    
    // Calculate arrival angles at RX
    calculateAngles3D(rx_loc, target_loc, scattered.theta_ZOA, scattered.phi_AOA);
    
    if (is_monostatic && incident_path != nullptr) {
        scattered.los_ind = incident_path->los_ind;
        scattered.pathloss = incident_path->pathloss;
        scattered.h_e = incident_path->h_e;
        scattered.shadow_fading = incident_path->shadow_fading;
        scattered.delay_spread_ns = incident_path->delay_spread_ns;
        scattered.asd = incident_path->asa;
        scattered.asa = incident_path->asd;
        scattered.zsd = incident_path->zsa;
        scattered.zsa = incident_path->zsd;
        scattered.mu_lgZSD =
            m_cmnLinkParams.mu_lgZSA[incident_path->los_ind ? 1 : 0];
        scattered.ricean_k = incident_path->ricean_k;
        scattered.los_initialized = incident_path->los_initialized;
    } else {
        const float los_prob = calculateIsacLosProb(scattered.d2d, target_loc.z, target, scenario);
        const bool need_new_los = m_updateLosState || !scattered.los_initialized;
        if (need_new_los) {
            std::uniform_real_distribution<float> uniform_dist(0.0f, 1.0f);
            const uint8_t los = (uniform_dist(m_gen) < los_prob) ? 1 : 0;
            if (!scattered.los_initialized || los != scattered.los_ind) {
                scattered.h_e = 0.0f;
            }
            scattered.los_ind = los;
            scattered.los_initialized = true;
        }

        // Convert Hz to GHz for calPL; scattered.h_e keeps the per-link h_E draw
        // (Table 7.4.1-1 NOTE 1) so re-evaluations reuse the same value
        const bool optionalPlInd = (m_sysConfig->optional_pl_ind != 0);
        const float fc_ghz = fc / 1e9f;
        scattered.pathloss = calPL(
            static_cast<scenario_t>(scenario),
            scattered.los_ind != 0,
            scattered.d2d, scattered.d3d,
            target_loc.z, rx_loc.z,
            fc_ghz,
            optionalPlInd,
            m_gen, m_uniformDist,
            scattered.h_e,
            is_aerial_target);
        
        const IsacLsp lsp = calIsacLsp(
            static_cast<scenario_t>(scenario), scattered.los_ind != 0,
            target.outdoor_ind == 0,  // indoor_ind: true if indoor
            fc, scattered.d2d, scattered.d3d, target_loc.z, rx_loc.z,
            target_loc.x, target_loc.y, crnSiteIdx, is_aerial_target, crnPointIdx);
        scattered.shadow_fading = lsp.shadow_fading;
        scattered.delay_spread_ns = lsp.delay_spread_ns;
        scattered.asd = lsp.asd;
        scattered.asa = lsp.asa;
        scattered.zsd = lsp.zsd;
        scattered.zsa = lsp.zsa;
        scattered.mu_lgZSD = lsp.mu_lgZSD;
        scattered.ricean_k = lsp.ricean_k;
        scattered.delta_tau_ns = lsp.delta_tau_ns;
    }
}

// ============================================================================
// Target Reflection Coefficient
// ============================================================================

template <typename Tscalar, typename Tcomplex>
cuComplex gpu3gppchan::slsChan<Tscalar, Tcomplex>::calculateTargetReflectionCoefficient(
    const AntPanelConfig& txAntConfig, uint32_t txAntIdx,
    const AntPanelConfig& rxAntConfig, uint32_t rxAntIdx,
    const TargetLinkParams& targetLink,
    double currentTime, float lambda_0) {
    
    // Per 3GPP TR 38.901 Eq. 7.9.4-14:
    // H_u,s^(k)(τ,t) = Σ_p (10^{-(PL_tx + PL_rx + SF_tx + SF_rx)/20} * √(4π*σ_M/λ_0²) * H_u,s^{(k,p)}(τ,t))
    //
    // Where:
    // - PL_tx, PL_rx: Path loss for STX-SPST and SPST-SRX links
    // - SF_tx, SF_rx: Shadow fading for both links
    // - σ_M: First component of RCS (deterministic mean)
    // - λ_0: Wavelength
    // - H_u,s^{(k,p)}: Channel impulse response including σ_D, σ_S effects
    
    // TODO: Implement full antenna pattern and array response
    // This is a simplified placeholder implementation
    
    // 1. TX antenna pattern (incident direction)
    // F_tx(θ_i, φ_i) - would use calculateFieldComponents()
    
    // 2. RX antenna pattern (scattered direction)
    // F_rx(θ_s, φ_s) - would use calculateFieldComponents()
    
    // 3. RCS scaling factor per Eq. 7.9.4-14: √(4π*σ_M/λ_0²)
    // Note: targetLink.rcs_linear includes σ_M * σ_D * σ_S
    // For Step 15, we use √(4π*σ_RCS/λ_0²) as the full RCS scaling
    const float rcs_scale = std::sqrt(4.0f * M_PI * targetLink.rcs_linear / (lambda_0 * lambda_0));
    
    // 4. Path loss scaling
    // Combined incident + scattered path loss: 10^{-(PL_tx + PL_rx)/20}
    const float total_pathloss_linear = std::pow(10.0f, -targetLink.total_pathloss / 20.0f);
    
    // 5. Bistatic path phase
    // φ_path = -2π * (d_incident + d_scattered) / λ
    const float total_distance = targetLink.incident.d3d + targetLink.scattered.d3d;
    const float path_phase = -2.0f * M_PI * total_distance / lambda_0;
    
    // 6. Target Doppler phase per Eq. 7.9.4-5
    // f_D = (r_rx^T * v_rx + r_k,p^T * v_k,p) / λ + (r_tx^T * v_tx + r_k,p^T * v_k,p) / λ
    // φ_doppler = 2π * ∫f_D dt ≈ 2π * f_d * t (for constant Doppler)
    const double doppler_phase = 2.0 * M_PI * std::remainder(
        static_cast<double>(targetLink.doppler_shift_hz) * currentTime, 1.0);
    
    // Combine phases
    const double total_phase = path_phase + doppler_phase;
    
    // Complex coefficient (simplified without full antenna patterns)
    const float magnitude = rcs_scale * total_pathloss_linear;
    
    return make_cuComplex(static_cast<float>(magnitude * std::cos(total_phase)),
                         static_cast<float>(magnitude * std::sin(total_phase)));
}

// ============================================================================
// Target Location Update
// ============================================================================

template <typename Tscalar, typename Tcomplex>
Coordinate gpu3gppchan::slsChan<Tscalar, Tcomplex>::transformSpstToGCS(const Coordinate& spst_loc_lcs,
                              const Coordinate& target_loc_gcs,
                              const float target_orientation[2]) {
    // Transform from target local coordinate system (LCS) to global coordinate system (GCS)
    // Using target orientation [azimuth, elevation]
    
    const float azimuth_rad = target_orientation[0] * M_PI / 180.0f;
    const float elevation_rad = target_orientation[1] * M_PI / 180.0f;
    
    // Positive elevation pitches the local +x axis toward global +z, then
    // azimuth rotates the pitched coordinates around global +z.
    const float cos_az = std::cos(azimuth_rad);
    const float sin_az = std::sin(azimuth_rad);
    const float cos_el = std::cos(elevation_rad);
    const float sin_el = std::sin(elevation_rad);

    const float pitched_x = spst_loc_lcs.x * cos_el - spst_loc_lcs.z * sin_el;
    const float pitched_z = spst_loc_lcs.x * sin_el + spst_loc_lcs.z * cos_el;
    
    // Rotate SPST location
    Coordinate spst_gcs;
    spst_gcs.x = target_loc_gcs.x + (pitched_x * cos_az - spst_loc_lcs.y * sin_az);
    spst_gcs.y = target_loc_gcs.y + (pitched_x * sin_az + spst_loc_lcs.y * cos_az);
    spst_gcs.z = target_loc_gcs.z + pitched_z;
    
    return spst_gcs;
}

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::updateAllTargetLocations(std::vector<StParam>& targets,
                             double current_time, double ref_time) {
    const double delta_t = current_time - ref_time;
    
    if (delta_t < 0.0) {
        throw std::invalid_argument("current_time must be >= ref_time");
    }
    
    // Update each target's location
    for (auto& target : targets) {
        // Update target center position (straight-line movement)
        target.loc.x = static_cast<float>(
            target.loc.x + target.velocity[0] * delta_t);
        target.loc.y = static_cast<float>(
            target.loc.y + target.velocity[1] * delta_t);
        target.loc.z = static_cast<float>(
            target.loc.z + target.velocity[2] * delta_t);
        
        // Note: SPST locations in LCS remain constant relative to target center
        // They are transformed to GCS when needed using transformSpstToGCS()
    }
}

// ============================================================================
// Channel Combination
// ============================================================================

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::combineBackgroundAndTargetCIR(
    const cuComplex* cirCoe_bg, const uint16_t* cirNormDelay_bg, const uint16_t* cirNtaps_bg,
    const cuComplex* cirCoe_tgt, const uint16_t* cirNormDelay_tgt, const uint16_t* cirNtaps_tgt,
    cuComplex* cirCoe_combined, uint16_t* cirNormDelay_combined, uint16_t* cirNtaps_combined,
    uint32_t nRxAnt, uint32_t nTxAnt, uint32_t nSnapshots,
    const IsacCirConfig& isacConfig) {
    
    // Get tap counts from config
    const uint16_t bg_stride = isacConfig.bg_stride;              // Background buffer stride (24 bistatic, 72 monostatic)
    const uint32_t total_max_taps = isacConfig.total_max_taps;    // Output buffer tap count
    
    // Get background dimensions from config
    // Use the configured sensing-panel dimensions for monostatic operation.
    const uint32_t bg_nRxAnt = isacConfig.bg_n_rx_ant;
    const uint32_t bg_nTxAnt = isacConfig.bg_n_tx_ant;
    
    cirNtaps_combined[0] = 0;
    if (total_max_taps == 0 || total_max_taps > std::numeric_limits<uint16_t>::max()) {
        throw std::invalid_argument("ISAC tap capacity must be in [1, 65535]");
    }
    if (!isacConfig.disable_target && cirNtaps_tgt[0] > total_max_taps) {
        throw std::overflow_error("ISAC target tap count exceeds its buffer capacity");
    }
    if (!isacConfig.disable_background &&
        (cirNtaps_bg[0] > bg_stride || cirNtaps_bg[0] > total_max_taps)) {
        throw std::overflow_error("ISAC background tap count exceeds its buffer capacity");
    }

    if (isacConfig.disable_background && isacConfig.disable_target) {
        std::fill_n(cirNormDelay_combined, total_max_taps, uint16_t{0});
        std::fill_n(cirCoe_combined,
                    static_cast<size_t>(nSnapshots) * nRxAnt * nTxAnt * total_max_taps,
                    make_cuComplex(0.0f, 0.0f));
        return;
    }

    // If background is disabled (calibration mode), just copy target CIR directly
    if (isacConfig.disable_background) {
        const uint16_t nTaps_tgt = cirNtaps_tgt[0];
        const uint16_t nTapsCopy = nTaps_tgt;
        
        // Copy target delays and zero remaining
        for (uint32_t i = 0; i < total_max_taps; ++i) {
            cirNormDelay_combined[i] = (i < nTapsCopy) ? cirNormDelay_tgt[i] : 0;
        }
        cirNtaps_combined[0] = nTapsCopy;
        
        // Copy target coefficients
        const size_t total_size = static_cast<size_t>(nSnapshots) * nRxAnt * nTxAnt * total_max_taps;
        std::memcpy(cirCoe_combined, cirCoe_tgt, total_size * sizeof(cuComplex));
        return;
    }
    
    // If target is disabled (background-only calibration mode), just copy background CIR
    if (isacConfig.disable_target) {
        const uint16_t nTaps_bg = cirNtaps_bg[0];
        const uint16_t nTapsCopy = nTaps_bg;
        
        // Copy background delays (may need to handle stride difference)
        for (uint32_t i = 0; i < total_max_taps; ++i) {
            cirNormDelay_combined[i] = (i < nTapsCopy) ? cirNormDelay_bg[i] : 0;
        }
        cirNtaps_combined[0] = nTapsCopy;
        
        // Copy between the background and combined layouts, zeroing all
        // destination antenna/tap slots that do not have background data.
        const size_t total_size =
            static_cast<size_t>(nSnapshots) * nRxAnt * nTxAnt * total_max_taps;
        std::fill(
            cirCoe_combined,
            cirCoe_combined + total_size,
            make_cuComplex(0.0f, 0.0f));
        const uint32_t ant_loop_rx = std::min(bg_nRxAnt, nRxAnt);
        const uint32_t ant_loop_tx = std::min(bg_nTxAnt, nTxAnt);
        for (uint32_t snapshot = 0; snapshot < nSnapshots; ++snapshot) {
            for (uint32_t rx_ant = 0; rx_ant < ant_loop_rx; ++rx_ant) {
                for (uint32_t tx_ant = 0; tx_ant < ant_loop_tx; ++tx_ant) {
                    const size_t src_offset =
                        snapshot * (bg_nRxAnt * bg_nTxAnt * bg_stride)
                        + (rx_ant * bg_nTxAnt + tx_ant) * bg_stride;
                    const size_t dst_offset =
                        snapshot * (nRxAnt * nTxAnt * total_max_taps)
                        + (rx_ant * nTxAnt + tx_ant) * total_max_taps;
                    std::copy_n(
                        cirCoe_bg + src_offset,
                        nTapsCopy,
                        cirCoe_combined + dst_offset);
                }
            }
        }
        return;
    }
    
    // Strategy: Merge tap delay indices and add corresponding coefficients
    
    // 1. Create merged delay vector (sorted, unique)
    std::vector<uint16_t> merged_delays;
    merged_delays.reserve(total_max_taps);  // Reserve space for efficiency
    
    const uint16_t nTaps_bg = cirNtaps_bg[0];
    const uint16_t nTaps_tgt = cirNtaps_tgt[0];
    
    // Add background delays (input uses bg_stride)
    for (uint16_t i = 0; i < nTaps_bg && i < bg_stride; ++i) {
        merged_delays.push_back(cirNormDelay_bg[i]);
    }
    
    // Add target delays (all target taps are valid within total_max_taps stride)
    for (uint16_t i = 0; i < nTaps_tgt; ++i) {
        const uint16_t delay = cirNormDelay_tgt[i];
        if (std::find(merged_delays.begin(), merged_delays.end(), delay) == merged_delays.end()) {
            merged_delays.push_back(delay);
        }
    }
    
    // Sort merged delays
    std::sort(merged_delays.begin(), merged_delays.end());
    
    if (merged_delays.size() > total_max_taps) {
        throw std::overflow_error("Combined ISAC CIR exceeds the configured tap capacity");
    }
    
    // Store merged delays and zero-initialize remaining slots
    for (size_t i = 0; i < total_max_taps; ++i) {
        cirNormDelay_combined[i] = (i < merged_delays.size()) ? merged_delays[i] : 0;
    }
    cirNtaps_combined[0] = static_cast<uint16_t>(merged_delays.size());
    
    // 2. Initialize combined coefficients to zero (output uses total_max_taps)
    const size_t total_size = static_cast<size_t>(nSnapshots) * nRxAnt * nTxAnt * total_max_taps;
    std::fill(cirCoe_combined, cirCoe_combined + total_size, make_cuComplex(0.0f, 0.0f));
    
    // 3. Add background coefficients
    // Input buffer: uses bg_nRxAnt × bg_nTxAnt × bg_stride
    // Output buffer: uses nRxAnt × nTxAnt × total_max_taps
    // Monostatic background and combined CIR use the same sensing-panel dimensions.
    // For bistatic: dimensions may differ
    const uint32_t antLoopRx = std::min(bg_nRxAnt, nRxAnt);
    const uint32_t antLoopTx = std::min(bg_nTxAnt, nTxAnt);
    
    for (uint32_t snapshot = 0; snapshot < nSnapshots; ++snapshot) {
        for (uint32_t rxAnt = 0; rxAnt < antLoopRx; ++rxAnt) {
            for (uint32_t txAnt = 0; txAnt < antLoopTx; ++txAnt) {
                for (uint16_t tap_bg = 0; tap_bg < nTaps_bg && tap_bg < bg_stride; ++tap_bg) {
                    // Find corresponding tap in merged delays
                    const uint16_t delay = cirNormDelay_bg[tap_bg];
                    auto it = std::find(merged_delays.begin(), merged_delays.end(), delay);
                    if (it != merged_delays.end()) {
                        const uint16_t tap_merged = static_cast<uint16_t>(std::distance(merged_delays.begin(), it));
                        
                        // Input uses bg dimensions and bg_stride stride
                        const size_t idx_bg = snapshot * (bg_nRxAnt * bg_nTxAnt * bg_stride) + 
                                             (rxAnt * bg_nTxAnt + txAnt) * bg_stride + tap_bg;
                        // Output uses target dimensions and total_max_taps stride
                        const size_t idx_merged = snapshot * (nRxAnt * nTxAnt * total_max_taps) + 
                                                 (rxAnt * nTxAnt + txAnt) * total_max_taps + tap_merged;
                        
                        cirCoe_combined[idx_merged] = cuCaddf(cirCoe_combined[idx_merged], cirCoe_bg[idx_bg]);
                    }
                }
            }
        }
    }
    
    // 4. Add target coefficients (use target stride = total_max_taps)
    for (uint32_t snapshot = 0; snapshot < nSnapshots; ++snapshot) {
        for (uint32_t rxAnt = 0; rxAnt < nRxAnt; ++rxAnt) {
            for (uint32_t txAnt = 0; txAnt < nTxAnt; ++txAnt) {
                for (uint16_t tap_tgt = 0; tap_tgt < nTaps_tgt; ++tap_tgt) {
                    // Find corresponding tap in merged delays
                    const uint16_t delay = cirNormDelay_tgt[tap_tgt];
                    auto it = std::find(merged_delays.begin(), merged_delays.end(), delay);
                    if (it != merged_delays.end()) {
                        const uint16_t tap_merged = static_cast<uint16_t>(std::distance(merged_delays.begin(), it));
                        
                        // Target buffer uses total_max_taps stride
                        const size_t idx_tgt = snapshot * (nRxAnt * nTxAnt * total_max_taps) + 
                                              (rxAnt * nTxAnt + txAnt) * total_max_taps + tap_tgt;
                        // Output uses total_max_taps stride
                        const size_t idx_merged = snapshot * (nRxAnt * nTxAnt * total_max_taps) + 
                                                 (rxAnt * nTxAnt + txAnt) * total_max_taps + tap_merged;
                        
                        cirCoe_combined[idx_merged] = cuCaddf(cirCoe_combined[idx_merged], cirCoe_tgt[idx_tgt]);
                    }
                }
            }
        }
    }
}


// Explicit instantiation for current precision (float/FP32)
template void gpu3gppchan::slsChan<float, cuComplex>::initializeIsacParams();
template void gpu3gppchan::slsChan<float, cuComplex>::initializeMonostaticRefPoints();
template void gpu3gppchan::slsChan<float, cuComplex>::initializeBistaticLinks();
template void gpu3gppchan::slsChan<float, cuComplex>::generateMonostaticReferencePoints(
    const Coordinate& stx_srx_loc,
    const MonostaticRpGammaParams& params,
    const float stx_srx_orientation[3],
    const float stx_srx_velocity[3],
    MonostaticReferencePoint rps[3]);
template void gpu3gppchan::slsChan<float, cuComplex>::generateMonostaticBackgroundCIR(
    const MonostaticBackgroundParams& bgParams,
    const AntPanelConfig& txAntConfig,
    const AntPanelConfig& rxAntConfig,
    float fc, float lambda_0,
    uint32_t nSnapshots,
    double currentTime,
    float sampleRate,
    TargetCIR& backgroundCIR);
template void gpu3gppchan::slsChan<float, cuComplex>::calculateIncidentPath(
    const Coordinate& tx_loc,
    const Coordinate& target_loc,
    const StParam& target,
    float fc, Scenario scenario,
    TargetIncidentPath& incident,
    uint32_t crnSiteIdx, uint32_t crnPointIdx);
template void gpu3gppchan::slsChan<float, cuComplex>::calculateScatteredPath(
    const Coordinate& target_loc,
    const Coordinate& rx_loc,
    const StParam& target,
    float fc, Scenario scenario,
    TargetScatteredPath& scattered,
    bool is_monostatic,
    const TargetIncidentPath* incident_path,
    uint32_t crnSiteIdx, uint32_t crnPointIdx);
template void gpu3gppchan::slsChan<float, cuComplex>::calculateAllTargetLinkParams(bool);
template void gpu3gppchan::slsChan<float, cuComplex>::calculateAngles3D(
    const Coordinate& loc1, const Coordinate& loc2,
    float& theta_ZOD, float& phi_AOD);
template float gpu3gppchan::slsChan<float, cuComplex>::calculateBistaticAngle(
    float theta_incident, float phi_incident,
    float theta_scattered, float phi_scattered);
template float gpu3gppchan::slsChan<float, cuComplex>::calculateTargetDoppler(
    const float target_velocity[3],
    float theta_incident, float phi_incident,
    float theta_scattered, float phi_scattered,
    float lambda_0);
template float gpu3gppchan::slsChan<float, cuComplex>::calculateIsacLosProb(
    float d_2d, float h_target, const StParam& target, Scenario scenario);
template void gpu3gppchan::slsChan<float, cuComplex>::generateTargetCIR(
    std::vector<TargetLinkParams>& targetLinks,
    const AntPanelConfig& txAntConfig,
    const AntPanelConfig& rxAntConfig,
    uint32_t nSnapshots,
    double currentTime,
    float lambda_0,
    float sampleRate,
    const IsacCirConfig& isacConfig,
    TargetCIR& targetCIR);

// ============================================================================
// ISAC LSP generation (mirrors comm LSP flow)
// ============================================================================
template <typename Tscalar, typename Tcomplex>
IsacLsp gpu3gppchan::slsChan<Tscalar, Tcomplex>::calIsacLsp(
    scenario_t scenario, bool isLos, bool isIndoor, float fc, float d_2d,
    float d_3d, float h_bs, float h_ut, float utX, float utY,
    uint32_t crnSiteIdx, bool is_aerial, uint32_t crnPointIdx,
    const std::array<float, 8>* independentInputs) {
    IsacLsp lsp{};
    float& ds_ns = lsp.delay_spread_ns;
    float& asd = lsp.asd;
    float& asa = lsp.asa;
    float& sf = lsp.shadow_fading;
    float& k = lsp.ricean_k;
    float& zsd = lsp.zsd;
    float& zsa = lsp.zsa;
    float& delta_tau_ns = lsp.delta_tau_ns;
    if (isIndoor) { m_spatialCrn->validateFloor(h_ut); }
    const auto category = isIndoor ? detail::CrnCategory::indoor :
        isLos ? detail::CrnCategory::los : detail::CrnCategory::nlos;
    const auto raw = independentInputs != nullptr ? *independentInputs :
        m_spatialCrn->sample(crnSiteIdx, category, h_ut, utX, utY, crnPointIdx);
    const auto shift = category == detail::CrnCategory::los ? 1U : 0U;
    const float r_DT = m_sysConfig->enable_propagation_delay != 0 ? raw[6 + shift] : 0.0f;
    float uncorrVars[LOS_MATRIX_SIZE] = {raw[0], shift ? raw[1] : 0.0f,
        raw[1 + shift], raw[2 + shift], raw[3 + shift], raw[4 + shift], raw[5 + shift]};
    float corrVars[LOS_MATRIX_SIZE] = {0.0f};

    if (isIndoor) {
        for (int i = 0; i < O2I_MATRIX_SIZE; ++i) {
            for (int j = 0; j <= i; ++j) {
                const int src_i = (i >= K_IDX) ? i + 1 : i;
                const int src_j = (j >= K_IDX) ? j + 1 : j;
                corrVars[src_i] += m_cmnLinkParams.sqrtCorrMatO2i[i * O2I_MATRIX_SIZE + j] * uncorrVars[src_j];
            }
        }
        corrVars[K_IDX] = 0.0f;
    } else if (isLos) {
        for (int i = 0; i < LOS_MATRIX_SIZE; ++i) {
            for (int j = 0; j <= i; ++j) {
                corrVars[i] += m_cmnLinkParams.sqrtCorrMatLos[i * LOS_MATRIX_SIZE + j] * uncorrVars[j];
            }
        }
    } else {
        for (int i = 0; i < NLOS_MATRIX_SIZE; ++i) {
            for (int j = 0; j <= i; ++j) {
                const int src_i = (i >= K_IDX) ? i + 1 : i;
                const int src_j = (j >= K_IDX) ? j + 1 : j;
                corrVars[src_i] += m_cmnLinkParams.sqrtCorrMatNlos[i * NLOS_MATRIX_SIZE + j] * uncorrVars[src_j];
            }
        }
        corrVars[K_IDX] = 0.0f;
    }

    const uint8_t lspIdx = isIndoor ? 2 : (isLos ? 1 : 0);

    const bool optionalPlInd = (m_sysConfig->optional_pl_ind != 0);
    // For aerial targets (UAV), use 3GPP TR 36.777 Table B-3 height-dependent SF std
    sf = corrVars[SF_IDX] * slsChan::calSfStd(static_cast<scenario_t>(scenario), isLos, fc, optionalPlInd, d_2d, h_bs, h_ut, is_aerial, isIndoor);

    const float muK = m_cmnLinkParams.mu_K[lspIdx];
    const float sigmaK = m_cmnLinkParams.sigma_K[lspIdx];
    k = (lspIdx == 1) ? corrVars[K_IDX] * sigmaK + muK : 0.0f;
    
    // Override K-factor for aerial targets if specified (e.g., Phase 2 UAV calibration uses K=15dB per TR 36.777 B.1.3)
    if (is_aerial && isLos && !std::isnan(m_sysConfig->st_override_k_db)) {
        k = m_sysConfig->st_override_k_db;
    }

    const float muDS = m_cmnLinkParams.mu_lgDS[lspIdx];
    const float sigmaDS = m_cmnLinkParams.sigma_lgDS[lspIdx];
    // TR 38.901 defines lgDS relative to one second. Convert once at the LSP
    // seam so every stored ISAC delay uses nanoseconds thereafter.
    ds_ns = isacSecondsToNanoseconds(
        std::pow(10.0f, corrVars[DS_IDX] * sigmaDS + muDS));

    const float muASD = m_cmnLinkParams.mu_lgASD[lspIdx];
    const float sigmaASD = m_cmnLinkParams.sigma_lgASD[lspIdx];
    const float muASA = m_cmnLinkParams.mu_lgASA[lspIdx];
    const float sigmaASA = m_cmnLinkParams.sigma_lgASA[lspIdx];
    asd = std::min(std::pow(10.0f, corrVars[ASD_IDX] * sigmaASD + muASD), 104.0f);
    asa = std::min(std::pow(10.0f, corrVars[ASA_IDX] * sigmaASA + muASA), 104.0f);

    float muZSD{};
    float sigmaZSD{};
    const float d2d_km = std::max(d_2d, 1.0f) / 1000.0f;
    switch (scenario) {
        case scenario_t::UMa:
            if (isLos) {
                muZSD = std::max(-0.5f, -2.1f * d2d_km - 0.01f * (h_ut - 1.5f) + 0.75f);
                sigmaZSD = 0.4f;
            } else {
                muZSD = std::max(-0.5f, -2.1f * d2d_km - 0.01f * (h_ut - 1.5f) + 0.9f);
                sigmaZSD = 0.49f;
            }
            break;
        case scenario_t::UMi:
            if (isLos) {
                muZSD = gpu3gppchan::detail::umiLosMeanLgZsd(std::max(d_2d, 1.0f), h_ut, h_bs);
                sigmaZSD = 0.35f;
            } else {
                muZSD = std::max(-0.5f, -3.1f * d2d_km + 0.01f * std::max(h_ut - h_bs, 0.0f) + 0.2f);
                sigmaZSD = 0.35f;
            }
            break;
        case scenario_t::RMa: {
            const auto zenith = detail::rmaZenithParameters(std::max(d_2d, 1.0f), h_ut, isLos, isIndoor);
            muZSD = zenith.meanLgZsd;
            sigmaZSD = zenith.sigmaLgZsd;
            break;
        }
        default:
            muZSD = -0.5f;
            sigmaZSD = 0.35f;
            break;
    }
    const float muZSA = m_cmnLinkParams.mu_lgZSA[lspIdx];
    const float sigmaZSA = m_cmnLinkParams.sigma_lgZSA[lspIdx];
    lsp.mu_lgZSD = muZSD;
    zsd = std::min(std::pow(10.0f, corrVars[ZSD_IDX] * sigmaZSD + muZSD), 52.0f);
    zsa = std::min(std::pow(10.0f, corrVars[ZSA_IDX] * sigmaZSA + muZSA), 52.0f);
    
    // Generate excess delay Δτ per 3GPP TR 38.901 Table 7.6.9-1
    // Only compute if enable_propagation_delay is enabled (saves computation)
    // LOS: Δτ = 0 (per Eq. 7.6-44)
    // NLOS: lg(Δτ) = log10(Δτ/1s) ~ N(mu_lg_DT, sigma_lg_DT)
    // Note: mu and sigma are time-invariant, so compute once using spatially correlated CRN
    if (m_sysConfig->enable_propagation_delay != 0) {
        if (isLos) {
            // LOS: Delta Tau = 0
            delta_tau_ns = 0.0f;
        } else {
            // NLOS: Generate from lognormal distribution per Table 7.6.9-1
            float mu_lg_dt{}, sigma_lg_dt{};
            switch (scenario) {
                case scenario_t::UMi:
                    mu_lg_dt = -7.5f;
                    sigma_lg_dt = 0.5f;
                    break;
                case scenario_t::UMa:
                    mu_lg_dt = -7.4f;
                    sigma_lg_dt = 0.2f;
                    break;
                case scenario_t::RMa:
                    mu_lg_dt = -8.33f;
                    sigma_lg_dt = 0.26f;
                    break;
                default:
                    // Default to UMi
                    mu_lg_dt = -7.5f;
                    sigma_lg_dt = 0.5f;
                    break;
            }
            // lg(Delta Tau) = mu + sigma * r_DT (where r_DT is spatially correlated)
            const float lg_delta_tau = mu_lg_dt + sigma_lg_dt * r_DT;
            delta_tau_ns = isacSecondsToNanoseconds(
                std::pow(10.0f, lg_delta_tau));
        }
    } else {
        // enable_propagation_delay disabled: skip delta_tau computation
        delta_tau_ns = 0.0f;
    }
    return lsp;
}
template cuComplex gpu3gppchan::slsChan<float, cuComplex>::calculateTargetReflectionCoefficient(
    const AntPanelConfig& txAntConfig, uint32_t txAntIdx,
    const AntPanelConfig& rxAntConfig, uint32_t rxAntIdx,
    const TargetLinkParams& targetLink,
    double currentTime, float lambda_0);
template Coordinate gpu3gppchan::slsChan<float, cuComplex>::transformSpstToGCS(
    const Coordinate& spst_loc_lcs,
    const Coordinate& target_loc_gcs,
    const float target_orientation[2]);
template void gpu3gppchan::slsChan<float, cuComplex>::updateAllTargetLocations(
    std::vector<StParam>& targets,
    double current_time, double ref_time);
template void gpu3gppchan::slsChan<float, cuComplex>::combineBackgroundAndTargetCIR(
    const cuComplex* cirCoe_bg, const uint16_t* cirNormDelay_bg, const uint16_t* cirNtaps_bg,
    const cuComplex* cirCoe_tgt, const uint16_t* cirNormDelay_tgt, const uint16_t* cirNtaps_tgt,
    cuComplex* cirCoe_combined, uint16_t* cirNormDelay_combined, uint16_t* cirNtaps_combined,
    uint32_t nRxAnt, uint32_t nTxAnt, uint32_t nSnapshots,
    const IsacCirConfig& isacConfig);
template MonostaticRpGammaParams gpu3gppchan::slsChan<float, cuComplex>::getTrpMonostaticGammaParams(Scenario scenario);
template MonostaticRpGammaParams gpu3gppchan::slsChan<float, cuComplex>::getUtMonostaticGammaParams(Scenario scenario, float h_ut, bool is_aerial);

// ============================================================================
// Target Link Parameter Calculation
// ============================================================================

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::genTargetClustersFromLsp(
    float delay_spread_ns,
    float asd, float asa,
    float zsd, float zsa,
    float mu_lgZSD, float zod_offset,
    float ricean_k,
    float phi_AOA, float phi_AOD,
    float theta_ZOA, float theta_ZOD,
    bool los,
    TargetClusterParams& out) {

    const uint8_t lspIdx = los ? 1 : 0;             // reuse LOS/NLOS bins (ignore O2I for targets)
    uint16_t nCluster = m_cmnLinkParams.nCluster[lspIdx];
    const uint16_t nRayPerCluster = m_cmnLinkParams.nRayPerCluster[lspIdx];

    out.n_rays_per_cluster = nRayPerCluster;
    out.cluster_delays_ns.assign(nCluster, 0.0f);
    out.cluster_powers.assign(nCluster, 0.0f);
    // Keep row objects alive so copy-back cannot free their retained ray capacity.
    // Adaptive mode allocates ray values only for the requested cluster rows.
    const size_t allocatedRows = m_sysConfig->isac_allocation_mode == 1
        ? ClusterParams::MAX_CLUSTERS : nCluster;
    for (auto* rays : {&out.ray_phi_AOA, &out.ray_phi_AOD,
                      &out.ray_theta_ZOA, &out.ray_theta_ZOD, &out.ray_xpr,
                      &out.ray_phase_theta_theta, &out.ray_phase_theta_phi,
                      &out.ray_phase_phi_theta, &out.ray_phase_phi_phi,
                      &out.ray_subcluster_delay_ns}) {
        rays->resize(ClusterParams::MAX_CLUSTERS);
        for (size_t cluster = 0; cluster < allocatedRows; ++cluster) {
            (*rays)[cluster].assign(nRayPerCluster, 0.0f);
        }
    }
    // Working arrays sized like comm cluster generation
    std::vector<float> delaysNs(nCluster, 0.0f);
    std::vector<float> powers(nCluster, 0.0f);
    std::vector<uint16_t> strongest2(2, 0);
    std::vector<float> phi_n_AoA(nCluster, 0.0f);
    std::vector<float> phi_n_AoD(nCluster, 0.0f);
    std::vector<float> theta_n_ZOD(nCluster, 0.0f);
    std::vector<float> theta_n_ZOA(nCluster, 0.0f);
    std::vector<float> phi_n_m_AoA(nCluster * nRayPerCluster, 0.0f);
    std::vector<float> phi_n_m_AoD(nCluster * nRayPerCluster, 0.0f);
    std::vector<float> theta_n_m_ZOD(nCluster * nRayPerCluster, 0.0f);
    std::vector<float> theta_n_m_ZOA(nCluster * nRayPerCluster, 0.0f);

    // calIsacLsp() and the communication-channel helpers use K in dB.
    // Passing the dB value through another 10*log10 conversion corrupts both
    // the LOS delay scaling and the cluster-angle correction.
    const float k_db = ricean_k;
    out.generation_k_linear = std::pow(10.0f, k_db / 10.0f);

    genClusterDelayAndPower(delay_spread_ns,
                            m_cmnLinkParams.r_tao[lspIdx],
                            static_cast<uint8_t>(los),
                            nCluster,
                            k_db,
                            m_cmnLinkParams.xi[lspIdx],
                            /*outdoor_ind=*/1,
                            delaysNs.data(),
                            powers.data(),
                            strongest2.data(),
                            m_gen, m_uniformDist, m_normalDist);
    out.n_clusters = nCluster;

    slsChan::genClusterAngle(nCluster,
                             m_cmnLinkParams.C_ASA[lspIdx],
                             m_cmnLinkParams.C_ASD[lspIdx],
                             m_cmnLinkParams.C_phi_NLOS,
                             m_cmnLinkParams.C_phi_LOS,
                             m_cmnLinkParams.C_phi_O2I,
                             m_cmnLinkParams.C_theta_LOS,   // signature order is (C_theta_LOS, C_theta_NLOS, C_theta_O2I)
                             m_cmnLinkParams.C_theta_NLOS,
                             m_cmnLinkParams.C_theta_O2I,
                             asa,
                             asd,
                             zsa,
                             zsd,
                             phi_AOA,
                             phi_AOD,
                             theta_ZOA,
                             theta_ZOD,
                             zod_offset,
                             static_cast<uint8_t>(los),
                             /*outdoor_ind=*/1,
                             k_db,
                             powers.data(),
                             phi_n_AoA.data(),
                             phi_n_AoD.data(),
                             theta_n_ZOD.data(),
                             theta_n_ZOA.data(),
                             m_gen,
                             m_uniformDist,
                             m_normalDist);

    const float C_ASA = m_cmnLinkParams.C_ASA[lspIdx];
    const float C_ASD = m_cmnLinkParams.C_ASD[lspIdx];
    const float C_ZSA = m_cmnLinkParams.C_ZSA[lspIdx];
    // Eq. 7.5-20 uses the distribution mean, not the realized link ZSD.
    const float C_ZSD = (3.0f / 8.0f) * std::pow(10.0f, mu_lgZSD);

    slsChan::genRayAngle(nCluster,
                         nRayPerCluster,
                         phi_n_AoA.data(),
                         phi_n_AoD.data(),
                         theta_n_ZOD.data(),
                         theta_n_ZOA.data(),
                         phi_n_m_AoA.data(),
                         phi_n_m_AoD.data(),
                         theta_n_m_ZOD.data(),
                         theta_n_m_ZOA.data(),
                         C_ASA,
                         C_ASD,
                         C_ZSA,
                         C_ZSD,
                         strongest2.data(),
                         m_gen,
                         m_uniformDist);

    for (uint16_t c = 0; c < nCluster; ++c) {
        out.cluster_delays_ns[c] = delaysNs[c];
        out.cluster_powers[c] = powers[c];
        for (uint16_t r = 0; r < nRayPerCluster; ++r) {
            const uint32_t idx = c * nRayPerCluster + r;
            out.ray_phi_AOA[c][r] = phi_n_m_AoA[idx];
            out.ray_phi_AOD[c][r] = phi_n_m_AoD[idx];
            out.ray_theta_ZOD[c][r] = theta_n_m_ZOD[idx];
            out.ray_theta_ZOA[c][r] = theta_n_m_ZOA[idx];

            // XPR (log-normal)
            out.ray_xpr[c][r] = std::pow(10.0f,
                (m_cmnLinkParams.mu_XPR[lspIdx] +
                 m_cmnLinkParams.sigma_XPR[lspIdx] * m_normalDist(m_gen)) / 10.0f);

            // Random initial phase for CPM_tx/CPM_rx (Eq. 7.9.4-7/8)
            out.ray_phase_theta_theta[c][r] = (m_uniformDist(m_gen) - 0.5f) * 2.0f * M_PI;
            out.ray_phase_theta_phi[c][r]   = (m_uniformDist(m_gen) - 0.5f) * 2.0f * M_PI;
            out.ray_phase_phi_theta[c][r]   = (m_uniformDist(m_gen) - 0.5f) * 2.0f * M_PI;
            out.ray_phase_phi_phi[c][r]     = (m_uniformDist(m_gen) - 0.5f) * 2.0f * M_PI;
            
            // SPST polarization is sampled after the two legs are coupled so
            // that every coupled path gets an independent UAV realization.
        }
    }
    
    // Pre-compute the Option-2 NLOS coupling once and reuse it across TTIs.
    // Step 9 couples rays from the two complete links; constraining the shuffle
    // to equal cluster indices incorrectly pairs every strong cluster with the
    // corresponding strong cluster and biases the target power upward.
    out.nlos_ray_coupling.clear();
    out.nlos_ray_coupling.reserve(static_cast<size_t>(nCluster) * nRayPerCluster);
    for (uint16_t c = 0; c < nCluster; ++c) {
        for (uint16_t r = 0; r < nRayPerCluster; ++r) {
            out.nlos_ray_coupling.push_back(
                static_cast<uint32_t>(c) * nRayPerCluster + r);
        }
    }
    std::shuffle(out.nlos_ray_coupling.begin(), out.nlos_ray_coupling.end(), m_gen);
    
    // Split the two strongest clusters per Eq. 7.5-26 and Table 7.5-5.
    // Ray sets below are 1-based; the shared communication arrays are 0-based:
    // R1: {1-8,19,20}  -> 0 ns
    // R2: {9-12,17,18} -> 1.28*c_DS
    // R3: {13-16}      -> 2.56*c_DS
    out.strongest_clusters[0] = strongest2[0];
    out.strongest_clusters[1] = strongest2[1];
    
    const float clusterDelaySpreadNs = m_cmnLinkParams.C_DS[lspIdx];
    const float subclusterOffsetsNs[CmnLinkParams::nSubCluster] = {
        0.0f, 1.28f * clusterDelaySpreadNs, 2.56f * clusterDelaySpreadNs
    };
    const uint16_t* subclusterRays[CmnLinkParams::nSubCluster] = {
        m_cmnLinkParams.raysInSubCluster0,
        m_cmnLinkParams.raysInSubCluster1,
        m_cmnLinkParams.raysInSubCluster2
    };
    
    // Apply sub-cluster delays only to the 2 strongest clusters
    for (int sc = 0; sc < 2; ++sc) {
        const uint16_t c = strongest2[sc];
        if (c < nCluster && nRayPerCluster == 20) {
            for (int subcluster = 0; subcluster < CmnLinkParams::nSubCluster;
                 ++subcluster) {
                for (int ray = 0;
                     ray < m_cmnLinkParams.raysInSubClusterSizes[subcluster]; ++ray) {
                    out.ray_subcluster_delay_ns[c][subclusterRays[subcluster][ray]] =
                        subclusterOffsetsNs[subcluster];
                }
            }
        }
    }
}

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::calculateAllTargetLinkParams(
    const bool preserveNlosCoupling) {
    // Keep the published realization intact if geometry/LSP generation throws.
    const auto& previousTargetLinks = m_targetChannelParams.targetLinks;
    // Recycle the previous slot's rollback buffers for the next proposal.
    auto& targetLinks = m_previousTargetLinks;
    size_t nextLinkIndex = 0;

    const auto hasSameIdentity = [](
        const TargetLinkParams& lhs, const TargetLinkParams& rhs) {
        return lhs.tx_id == rhs.tx_id && lhs.rx_id == rhs.rx_id &&
               lhs.st_id == rhs.st_id && lhs.spst_id == rhs.spst_id &&
               lhs.tx_is_cell == rhs.tx_is_cell && lhs.rx_is_cell == rhs.rx_is_cell;
    };
    const auto nextLink = [&targetLinks, &nextLinkIndex]() -> TargetLinkParams& {
        auto& link = targetLinks.at(nextLinkIndex);
        TargetLinkParams fresh;
        std::swap(fresh.incident.clusters, link.incident.clusters);
        std::swap(fresh.scattered.clusters, link.scattered.clusters);
        fresh.coupled_paths.swap(link.coupled_paths);
        fresh.coupled_paths.clear();
        link = std::move(fresh);
        // Keep storage in the proposal even if geometry/LSP generation throws.
        return link;
    };
    const auto restorePreviousLinkState =
        [&previousTargetLinks, &hasSameIdentity,
         &nextLinkIndex, preserveNlosCoupling](TargetLinkParams& link) {
            const size_t linkIdx = nextLinkIndex;
            if (!preserveNlosCoupling || linkIdx >= previousTargetLinks.size()) {
                return;
            }
            const auto& previous = previousTargetLinks[linkIdx];
            if (hasSameIdentity(previous, link)) {
                // Preserve the propagation state while recalculating geometry
                // and spatially correlated LSPs at the new position.
                link.incident = previous.incident;
                link.scattered = previous.scattered;
            }
        };

    // Reuse clusters and path state within a continuous-fading drop. Geometry
    // and LSP updates, including same-state LOS checks, do not redraw clusters.
    const auto reuseTargetRealization = [&](TargetLinkParams& link) {
        const size_t index = nextLinkIndex;
        if (!preserveNlosCoupling || index >= previousTargetLinks.size()) {
            return false;
        }
        const auto& previous = previousTargetLinks[index];
        if (!hasSameIdentity(previous, link) ||
            previous.incident.los_ind != link.incident.los_ind ||
            previous.scattered.los_ind != link.scattered.los_ind ||
            previous.incident.clusters.n_clusters == 0 ||
            previous.scattered.clusters.n_clusters == 0) {
            return false;
        }
        link.coupled_paths = previous.coupled_paths;
        link.coupled_paths_initialized = previous.coupled_paths_initialized;
        link.rcs_sigma_s = previous.rcs_sigma_s;
        return true;
    };
    
    const float c0 = 3e8f;  // Speed of light
    if (m_simConfig->center_freq_hz <= 0.0f) {
        throw std::invalid_argument("center_freq_hz must be positive for ISAC channel model");
    }
    const float lambda_0 = c0 / m_simConfig->center_freq_hz;
    const bool st_wrap_enabled =
        m_sysConfig->enable_st_mobility_wraparound == 1;
    const uint32_t wrap_tiers = st_wrap_enabled ? m_sysConfig->getNumTiers() : 0;
    const float wrap_isd = m_topology.ISD;
    
    if (m_targetChannelParams.isac_type == 1) {
        // Monostatic: BS -> Target -> same BS
        // Per 3GPP TR 38.901 Section 7.9.4.1 Step 4:
        // "For monostatic sensing mode, the large scale parameters generated in
        // step 2 to Step 4 are identical for a STX-SPST link and the corresponding
        // SPST-SRX link of the same SPST."
        constexpr bool is_monostatic = true;
        
        for (const auto& refPoint : m_targetChannelParams.monostaticRefPoints) {
            const Coordinate& tx_loc = refPoint.stx_loc;
            const Coordinate& rx_loc = refPoint.srx_loc;
            const auto crnSiteIdx = detail::isacCrnSiteIndex(m_topology.cellParams, refPoint.bs_id, true);
            
            uint32_t crnPointIdx = m_topology.nUT + 3;
            for (const auto& st : m_topology.stParams) {
                for (uint32_t spst_idx = 0; spst_idx < st.n_spst; ++spst_idx, ++crnPointIdx) {
                    // Transform SPST location to GCS
                    Coordinate spst_gcs = transformSpstToGCS(
                        st.spst_configs[spst_idx].loc_in_st_lcs,
                        st.loc,
                        st.orientation
                    );
                    const Coordinate virtual_tx_loc = getWrapAroundVirtualSiteLocation(
                        tx_loc, spst_gcs, wrap_tiers, wrap_isd, st_wrap_enabled);
                    const Coordinate virtual_rx_loc = getWrapAroundVirtualSiteLocation(
                        rx_loc, spst_gcs, wrap_tiers, wrap_isd, st_wrap_enabled);
                    
                    auto& link = nextLink();
                    link.tx_id = refPoint.bs_id;
                    link.rx_id = refPoint.bs_id;
                    link.tx_is_cell = 1;
                    link.rx_is_cell = 1;
                    link.st_id = st.sid;
                    link.spst_id = spst_idx;
                    restorePreviousLinkState(link);
                    link.target_loc = spst_gcs;
                    link.target_velocity[0] = st.velocity[0];
                    link.target_velocity[1] = st.velocity[1];
                    link.target_velocity[2] = st.velocity[2];
                    
                    // Calculate incident path (TX -> Target)
                    // This determines LOS/NLOS and LSPs for STX-SPST link
                    calculateIncidentPath(virtual_tx_loc, spst_gcs, st, m_simConfig->center_freq_hz, m_sysConfig->scenario, link.incident, crnSiteIdx, crnPointIdx);
                    
                    // Calculate scattered path (Target -> RX)
                    // For monostatic: LSPs copied from incident path
                    calculateScatteredPath(spst_gcs, virtual_rx_loc, st, m_simConfig->center_freq_hz, m_sysConfig->scenario, link.scattered,
                                          is_monostatic, &link.incident, crnSiteIdx, crnPointIdx);
                    
                    const bool reuseRealization = reuseTargetRealization(link);

                    // Calculate bistatic angle and RCS
                    // For monostatic: bistatic angle β = 0° (TX and RX are co-located)
                    link.bistatic_angle = calculateBistaticAngle(
                        link.incident.theta_ZOA_i, link.incident.phi_AOA_i,
                        link.scattered.theta_ZOD_s, link.scattered.phi_AOD_s
                    );
                    
                    // Calculate RCS (Radar Cross Section)
                    // This is critical for target channel power scaling per Eq. 7.9.4-14
                    if (!reuseRealization) {
                        link.rcs_sigma_s = calculateRcsSigmaS(
                            st.spst_configs[spst_idx].rcs_sigma_s_db);
                    }
                    link.rcs_linear = calculateRCS(
                        st, spst_idx,
                        link.incident.theta_ZOA_i, link.incident.phi_AOA_i,
                        link.scattered.theta_ZOD_s, link.scattered.phi_AOD_s,
                        link.bistatic_angle, link.rcs_sigma_s);
                    link.rcs_dbsm = link.rcs_linear > 0.0f
                        ? 10.0f * std::log10(link.rcs_linear) : -200.0f;
                    
                    // Calculate target Doppler shift
                    link.doppler_shift_hz = calculateTargetDoppler(
                        link.target_velocity,
                        link.incident.theta_ZOD, link.incident.phi_AOD,
                        link.scattered.theta_ZOD_s, link.scattered.phi_AOD_s,
                        lambda_0
                    );
                    
                    // Total delay and path loss (include shadow fading per Eq. 7.9.4-14)
                    link.total_delay_ns = isacSecondsToNanoseconds(
                        (link.incident.d3d + link.scattered.d3d) / c0);
                    link.total_pathloss = link.incident.pathloss + link.scattered.pathloss
                                        + link.incident.shadow_fading + link.scattered.shadow_fading;

                    // Use spatially correlated excess delay Δτ from LSP generation (calIsacLsp)
                    // For monostatic: Δτ_rx = Δτ_tx per Eq. 7.9.4-2 note
                    // Both use the same spatially correlated value from incident link
                    link.delta_tau_tx_ns = link.incident.delta_tau_ns;
                    link.delta_tau_rx_ns = link.incident.delta_tau_ns;

                    // Continuous fading retains cluster delays, angles and reference
                    // powers. Rendering reweights those powers with the current K.
                    if (!reuseRealization) {
                        // Precompute clusters/rays and store on link
                        genTargetClustersFromLsp(link.incident.delay_spread_ns,
                                                 link.incident.asd, link.incident.asa,
                                                 link.incident.zsd, link.incident.zsa,
                                                 link.incident.mu_lgZSD, 0.0f,
                                                 link.incident.ricean_k,
                                                 link.incident.phi_AOA_i, link.incident.phi_AOD,
                                                 link.incident.theta_ZOA_i, link.incident.theta_ZOD,
                                                 link.incident.los_ind != 0,
                                                 link.incident.clusters);
                        // Monostatic per 7.9.4.1 Step 4: reuse the incident cluster
                        // realization for the reciprocal leg. Departure at the
                        // BS becomes arrival at the same BS, so the angle arrays
                        // exchange roles on the return path.
                        link.scattered.clusters = link.incident.clusters;
                        std::swap(link.scattered.clusters.ray_phi_AOD,
                                  link.scattered.clusters.ray_phi_AOA);
                        std::swap(link.scattered.clusters.ray_theta_ZOD,
                                  link.scattered.clusters.ray_theta_ZOA);
                    }

                    ++nextLinkIndex;
                }
            }
        }
    } else if (m_targetChannelParams.isac_type == 2) {
        // Bistatic: TX -> Target -> different RX
        // For bistatic mode, STX-SPST and SPST-SRX links have independent LOS/LSPs
        constexpr bool is_monostatic = false;
        
        for (const auto& refPoint : m_targetChannelParams.bistaticLinks) {
            Coordinate tx_loc = refPoint.stx_loc;
            Coordinate rx_loc = refPoint.srx_loc;
            const auto txCrnSiteIdx = detail::isacCrnSiteIndex(
                m_topology.cellParams, refPoint.stx_id, refPoint.stx_is_cell != 0);
            const auto rxCrnSiteIdx = detail::isacCrnSiteIndex(
                m_topology.cellParams, refPoint.srx_id, refPoint.srx_is_cell != 0);
            
            uint32_t crnPointIdx = m_topology.nUT + 3;
            for (const auto& st : m_topology.stParams) {
                for (uint32_t spst_idx = 0; spst_idx < st.n_spst; ++spst_idx, ++crnPointIdx) {
                    // Transform SPST location to GCS
                    Coordinate spst_gcs = transformSpstToGCS(
                        st.spst_configs[spst_idx].loc_in_st_lcs,
                        st.loc,
                        st.orientation
                    );
                    const Coordinate virtual_tx_loc =
                        (st_wrap_enabled && refPoint.stx_is_cell != 0)
                            ? getWrapAroundVirtualSiteLocation(
                                  tx_loc, spst_gcs, wrap_tiers, wrap_isd, true)
                            : tx_loc;
                    const Coordinate virtual_rx_loc =
                        (st_wrap_enabled && refPoint.srx_is_cell != 0)
                            ? getWrapAroundVirtualSiteLocation(
                                  rx_loc, spst_gcs, wrap_tiers, wrap_isd, true)
                            : rx_loc;
                    
                    auto& link = nextLink();
                    link.tx_id = refPoint.stx_id;
                    link.rx_id = refPoint.srx_id;
                    link.tx_is_cell = refPoint.stx_is_cell;
                    link.rx_is_cell = refPoint.srx_is_cell;
                    link.st_id = st.sid;
                    link.spst_id = spst_idx;
                    restorePreviousLinkState(link);
                    link.target_loc = spst_gcs;
                    link.target_velocity[0] = st.velocity[0];
                    link.target_velocity[1] = st.velocity[1];
                    link.target_velocity[2] = st.velocity[2];
                    
                    // Calculate incident path (TX -> Target)
                    // This determines LOS/NLOS and LSPs for STX-SPST link
                    calculateIncidentPath(virtual_tx_loc, spst_gcs, st, m_simConfig->center_freq_hz, m_sysConfig->scenario, link.incident, txCrnSiteIdx, crnPointIdx);
                    
                    // Calculate scattered path (Target -> RX)
                    // For bistatic: LSPs are independent (not copied from incident)
                    calculateScatteredPath(spst_gcs, virtual_rx_loc, st, m_simConfig->center_freq_hz, m_sysConfig->scenario, link.scattered,
                                          is_monostatic, nullptr, rxCrnSiteIdx, crnPointIdx);
                    
                    // Calculate Doppler shift
                    link.doppler_shift_hz = calculateTargetDoppler(
                        link.target_velocity,
                        link.incident.theta_ZOD, link.incident.phi_AOD,
                        link.scattered.theta_ZOD_s, link.scattered.phi_AOD_s,
                        lambda_0
                    );
                    
                    // Total delay and path loss (include shadow fading per Eq. 7.9.4-14)
                    link.total_delay_ns = isacSecondsToNanoseconds(
                        (link.incident.d3d + link.scattered.d3d) / c0);
                    link.total_pathloss = link.incident.pathloss + link.scattered.pathloss
                                        + link.incident.shadow_fading + link.scattered.shadow_fading;

                    // Use spatially correlated excess delay Δτ from LSP generation (calIsacLsp)
                    // For bistatic: Δτ_tx and Δτ_rx are independent (from incident and scattered links)
                    link.delta_tau_tx_ns = link.incident.delta_tau_ns;
                    link.delta_tau_rx_ns = link.scattered.delta_tau_ns;

                    const bool reuseRealization = reuseTargetRealization(link);
                    // Continuous fading retains cluster delays, angles and reference
                    // powers. Rendering reweights those powers with the current K.
                    if (!reuseRealization) {
                        // Precompute clusters/rays and store on link
                        genTargetClustersFromLsp(link.incident.delay_spread_ns,
                                                 link.incident.asd, link.incident.asa,
                                                 link.incident.zsd, link.incident.zsa,
                                                 link.incident.mu_lgZSD, 0.0f,
                                                 link.incident.ricean_k,
                                                 link.incident.phi_AOA_i, link.incident.phi_AOD,
                                                 link.incident.theta_ZOA_i, link.incident.theta_ZOD,
                                                 link.incident.los_ind != 0,
                                                 link.incident.clusters);
                        genTargetClustersFromLsp(link.scattered.delay_spread_ns,
                                                 link.scattered.asd, link.scattered.asa,
                                                 link.scattered.zsd, link.scattered.zsa,
                                                 link.scattered.mu_lgZSD, 0.0f,
                                                 link.scattered.ricean_k,
                                                 link.scattered.phi_AOA, link.scattered.phi_AOD_s,
                                                 link.scattered.theta_ZOA, link.scattered.theta_ZOD_s,
                                                 link.scattered.los_ind != 0,
                                                 link.scattered.clusters);
                    }

                    ++nextLinkIndex;
                }
            }
        }
    }

    if (nextLinkIndex != targetLinks.size()) {
        throw std::logic_error("ISAC target topology differs from the initialized link storage");
    }

    // 38.901 7.9.5.1 requires Option-2 NLOS coupling to remain unchanged
    // while positions evolve within a drop. A LOS/NLOS transition can change
    // the number of clusters; that is a different link type and is explicitly
    // outside the spatial-consistency requirement, so keep the new coupling.
    if (preserveNlosCoupling &&
        previousTargetLinks.size() == targetLinks.size()) {
        for (size_t linkIdx = 0; linkIdx < previousTargetLinks.size(); ++linkIdx) {
            const auto& previousLink = previousTargetLinks[linkIdx];
            auto& currentLink = targetLinks[linkIdx];
            // A transition redraws both legs even if pruning leaves the same topology.
            if (!hasSameIdentity(previousLink, currentLink) ||
                currentLink.incident.los_ind != previousLink.incident.los_ind ||
                currentLink.scattered.los_ind != previousLink.scattered.los_ind) {
                continue;
            }
            // Do not index cached paths after a change in the pruned ray topology.
            if (currentLink.incident.clusters.n_clusters != previousLink.incident.clusters.n_clusters ||
                currentLink.scattered.clusters.n_clusters != previousLink.scattered.clusters.n_clusters ||
                currentLink.incident.clusters.n_rays_per_cluster != previousLink.incident.clusters.n_rays_per_cluster ||
                currentLink.scattered.clusters.n_rays_per_cluster != previousLink.scattered.clusters.n_rays_per_cluster) {
                currentLink.coupled_paths.clear();
                currentLink.coupled_paths_initialized = false;
            }
            const auto preserveCoupling = [](
                TargetClusterParams& clusters,
                const TargetClusterParams& previousClusters) {
                const auto& previous = previousClusters.nlos_ray_coupling;
                const size_t nNlosRays =
                    static_cast<size_t>(clusters.n_clusters) *
                    clusters.n_rays_per_cluster;
                if (previous.size() == nNlosRays &&
                    std::all_of(
                        previous.begin(), previous.end(),
                        [nNlosRays](uint32_t encoded) {
                            return encoded < nNlosRays;
                        })) {
                    clusters.nlos_ray_coupling = previous;
                }
            };
            preserveCoupling(
                currentLink.incident.clusters,
                previousLink.incident.clusters);
            preserveCoupling(
                currentLink.scattered.clusters,
                previousLink.scattered.clusters);
        }
    }
    m_targetChannelParams.targetLinks.swap(targetLinks);
    m_targetLinkParamsDropIndex = m_crnDropIndex;
}

// ============================================================================
// Target CIR Generation
// ============================================================================

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::generateTargetCIR(
    std::vector<TargetLinkParams>& targetLinks,
    const AntPanelConfig& txAntConfig,
    const AntPanelConfig& rxAntConfig,
    uint32_t nSnapshots,
    double currentTime,
    float lambda_0,
    float sampleRate,
    const IsacCirConfig& isacConfig,
    TargetCIR& targetCIR) {
    
    const uint32_t nTxAnt = txAntConfig.nAnt;
    const uint32_t nRxAnt = rxAntConfig.nAnt;

    if (isacConfig.total_max_taps == 0 ||
        isacConfig.total_max_taps > std::numeric_limits<uint16_t>::max()) {
        throw std::invalid_argument("ISAC tap capacity must be in [1, 65535]");
    }
    const auto nMaxTaps = static_cast<uint16_t>(isacConfig.total_max_taps);

    // (Re)allocate target CIR if shape changed
    if (!targetCIR.ownsMemory || targetCIR.nTxAnt != nTxAnt ||
        targetCIR.nRxAnt != nRxAnt || targetCIR.nSnapshots != nSnapshots ||
        targetCIR.max_taps < nMaxTaps) {
        targetCIR.allocate(nTxAnt, nRxAnt, nSnapshots, nMaxTaps);
    }
    
    // Clear buffers
    const size_t totalSize = static_cast<size_t>(nSnapshots) * nRxAnt * nTxAnt * nMaxTaps;
    std::fill(targetCIR.cirCoe, targetCIR.cirCoe + totalSize, make_cuComplex(0.0f, 0.0f));
    std::fill(targetCIR.cirNormDelay, targetCIR.cirNormDelay + nMaxTaps, 0);
    targetCIR.cirNtaps[0] = 0;
    for (auto& link : targetLinks) {
        link.calibration_ray_power_sum_antennas = 0.0;
    }
    if (isacConfig.disable_target) {
        return;
    }
    const bool smallScaleEnabled = m_sysConfig->disable_small_scale_fading != 1;
    const bool pathlossEnabled = m_sysConfig->disable_pl_shadowing != 1;
    const bool propagationDelayEnabled = m_sysConfig->enable_propagation_delay != 0;
    
    using PathCandidate = TargetLinkParams::CoupledPath;

    auto computeRayPower = [](bool linkLos, bool firstCluster, bool specular,
                              float clusterPower, float generationKLinear, float kLinear,
                              uint16_t nRays) -> float {
        // genClusterDelayAndPower() has already scaled every diffuse cluster
        // by 1/(K0+1) and added K0/(K0+1) to cluster zero. Remove the original
        // specular contribution before scaling every diffuse ray to the current K.
        // Always start from the generation-time powers to avoid cumulative drift.
        if (!linkLos) {
            return clusterPower / static_cast<float>(nRays);
        }
        if (specular) {
            return kLinear / (kLinear + 1.0f);
        }
        const float diffusePower = firstCluster
            ? std::max(clusterPower - generationKLinear / (generationKLinear + 1.0f), 0.0f)
            : clusterPower;
        const float diffuseScale = (generationKLinear + 1.0f) / (kLinear + 1.0f);
        return diffusePower / static_cast<float>(nRays) * diffuseScale;
    };

    // Match the previous batch's piecewise-constant Doppler through this boundary,
    // then use the new Doppler for snapshots in the current batch.
    const auto advancePhase = [currentTime](PathCandidate& path, float dopplerHz) {
        if (path.phase_initialized && currentTime >= path.phase_ref_time) {
            path.doppler_cycles = std::remainder(
                path.doppler_cycles + static_cast<double>(path.previous_doppler_hz) *
                    (currentTime - path.phase_ref_time), 1.0);
        } else {
            path.doppler_cycles = std::remainder(
                static_cast<double>(dopplerHz) * currentTime, 1.0);
        }
        path.phase_ref_time = currentTime;
        path.previous_doppler_hz = dopplerHz;
        path.phase_initialized = true;
    };
    const auto refreshPath = [&](const TargetLinkParams& link, PathCandidate& path) {
        const auto& incident = link.incident.clusters;
        const auto& scattered = link.scattered.clusters;
        const float thetaIn = path.incident_specular ? link.incident.theta_ZOA_i
            : incident.ray_theta_ZOA[path.c_inc][path.r_inc];
        const float phiIn = path.incident_specular ? link.incident.phi_AOA_i
            : incident.ray_phi_AOA[path.c_inc][path.r_inc];
        const float thetaOut = path.scattered_specular ? link.scattered.theta_ZOD_s
            : scattered.ray_theta_ZOD[path.c_sca][path.r_sca];
        const float phiOut = path.scattered_specular ? link.scattered.phi_AOD_s
            : scattered.ray_phi_AOD[path.c_sca][path.r_sca];
        path.rcs = calculateRCS(m_topology.stParams[link.st_id], link.spst_id,
            thetaIn, phiIn, thetaOut, phiOut,
            calculateBistaticAngle(thetaIn, phiIn, thetaOut, phiOut), path.rcs_sigma_s);
        const float txPower = computeRayPower(link.incident.los_ind != 0,
            path.c_inc == 0, path.incident_specular, incident.cluster_powers[path.c_inc],
            incident.generation_k_linear, std::pow(10.0f, link.incident.ricean_k / 10.0f),
            incident.n_rays_per_cluster);
        const float rxPower = computeRayPower(link.scattered.los_ind != 0,
            path.c_sca == 0, path.scattered_specular, scattered.cluster_powers[path.c_sca],
            scattered.generation_k_linear, std::pow(10.0f, link.scattered.ricean_k / 10.0f),
            scattered.n_rays_per_cluster);
        path.path_power = 4.0f * static_cast<float>(M_PI) * path.rcs /
                          (lambda_0 * lambda_0) * txPower * rxPower;
        path.delay_tx_ns = incident.cluster_delays_ns[path.c_inc];
        path.delay_rx_ns = scattered.cluster_delays_ns[path.c_sca];
        advancePhase(path, calculateTargetDoppler(link.target_velocity,
            180.0f - thetaIn, phiIn + 180.0f, thetaOut, phiOut, lambda_0));
    };

    // ========================================================================
    // PHASE 1: Build coupled paths with path-specific RCS (time-continuous)
    // Ray coupling is done ONCE per link to ensure time continuity across snapshots
    // ========================================================================
    const float dropThreshDb = m_sysConfig->path_drop_threshold_db;
    std::vector<PathCandidate> allCandidates;
    
    for (size_t linkIdx = 0; linkIdx < targetLinks.size(); ++linkIdx) {
        auto& link = targetLinks[linkIdx];
        if (!smallScaleEnabled) {
            // A large-scale-only link has one deterministic geometry path,
            // without diffuse powers, XPR or random polarization phases.
            PathCandidate path = link.coupled_paths_initialized && !link.coupled_paths.empty()
                ? link.coupled_paths.front() : PathCandidate{};
            path.path_power = 4.0f * static_cast<float>(M_PI) * link.rcs_linear /
                              (lambda_0 * lambda_0);
            path.rcs = link.rcs_linear;
            path.link_idx = linkIdx;
            path.incident_specular = true;
            path.scattered_specular = true;
            advancePhase(path, link.doppler_shift_hz);
            link.coupled_paths.assign(1, path);
            link.coupled_paths_initialized = true;
            if (path.path_power > 0.0f) {
                allCandidates.push_back(path);
            }
            continue;
        }
        if (link.coupled_paths_initialized) {
            for (auto& path : link.coupled_paths) {
                refreshPath(link, path);
            }
            allCandidates.insert(
                allCandidates.end(), link.coupled_paths.begin(), link.coupled_paths.end());
            continue;
        }
        link.coupled_paths.clear();
        const auto& incClusters = link.incident.clusters;
        const auto& scaClusters = link.scattered.clusters;

        struct RayIndex {
            uint16_t cluster{};
            uint16_t ray{};
            bool specular{};
        };

        auto decodeRay = [](uint32_t encoded, uint16_t raysPerCluster) {
            return RayIndex{static_cast<uint16_t>(encoded / raysPerCluster),
                            static_cast<uint16_t>(encoded % raysPerCluster), false};
        };
        auto collectNlosRays = [](const TargetClusterParams& clusters) {
            std::vector<RayIndex> rays;
            rays.reserve(static_cast<size_t>(clusters.n_clusters) * clusters.n_rays_per_cluster);
            for (uint16_t c = 0; c < clusters.n_clusters; ++c) {
                for (uint16_t r = 0; r < clusters.n_rays_per_cluster; ++r) {
                    rays.push_back(RayIndex{c, r, false});
                }
            }
            return rays;
        };

        const bool incidentLos = link.incident.los_ind != 0;
        const bool scatteredLos = link.scattered.los_ind != 0;
        std::vector<RayIndex> incidentNlos = collectNlosRays(incClusters);
        std::vector<RayIndex> scatteredNlos;
        scatteredNlos.reserve(scaClusters.nlos_ray_coupling.size());
        for (const uint32_t encoded : scaClusters.nlos_ray_coupling) {
            const RayIndex ray = decodeRay(encoded, scaClusters.n_rays_per_cluster);
            if (ray.cluster < scaClusters.n_clusters) {
                scatteredNlos.push_back(ray);
            }
        }
        if (scatteredNlos.empty()) {
            scatteredNlos = collectNlosRays(scaClusters);
        }
        if (incidentNlos.size() > scatteredNlos.size() &&
            !incClusters.nlos_ray_coupling.empty()) {
            std::vector<RayIndex> shuffledIncident;
            shuffledIncident.reserve(incClusters.nlos_ray_coupling.size());
            for (const uint32_t encoded : incClusters.nlos_ray_coupling) {
                const RayIndex ray = decodeRay(
                    encoded, incClusters.n_rays_per_cluster);
                if (ray.cluster < incClusters.n_clusters) {
                    shuffledIncident.push_back(ray);
                }
            }
            if (shuffledIncident.size() == incidentNlos.size()) {
                incidentNlos = std::move(shuffledIncident);
            }
        }

        if (m_sysConfig->isac_allocation_mode == 0) {
            const size_t pathCount = (incidentLos && scatteredLos ? 1 : 0) +
                (incidentLos ? scatteredNlos.size() : 0) +
                (scatteredLos ? incidentNlos.size() : 0) +
                std::min(incidentNlos.size(), scatteredNlos.size());
            link.coupled_paths.reserve(pathCount);
        }

        // Add a coupled path with its path-specific RCS realization.
        auto addPath = [&](RayIndex incidentRay, RayIndex scatteredRay) {
            PathCandidate path{};
            path.c_inc = incidentRay.cluster;
            path.r_inc = incidentRay.ray;
            path.c_sca = scatteredRay.cluster;
            path.r_sca = scatteredRay.ray;
            path.link_idx = linkIdx;
            path.incident_specular = incidentRay.specular;
            path.scattered_specular = scatteredRay.specular;
            // Distinguish specular/diffuse paths even when their ray indices match.
            const auto& target = m_topology.stParams[link.st_id];
            path.rcs_sigma_s = calculateRcsSigmaS(
                target.spst_configs[link.spst_id].rcs_sigma_s_db);
            refreshPath(link, path);
            if (path.path_power <= 0.0f) {
                return;
            }
            const auto randomPhase = [this]() {
                return (m_uniformDist(m_gen) - 0.5f) * 2.0f * static_cast<float>(M_PI);
            };
            path.spst_xpr = calculateUavXpr();
            path.spst_phase_theta_theta = randomPhase();
            path.spst_phase_theta_phi = randomPhase();
            path.spst_phase_phi_theta = randomPhase();
            path.spst_phase_phi_phi = randomPhase();
            if (link.coupled_paths.size() == link.coupled_paths.capacity()) {
                throw std::logic_error("ISAC coupled paths exceed the initialized capacity");
            }
            link.coupled_paths.push_back(path);
        };

        const RayIndex losRay{0, 0, true};
        if (incidentLos && scatteredLos) {
            addPath(losRay, losRay);
        }
        if (incidentLos) {
            for (const RayIndex scatteredRay : scatteredNlos) {
                addPath(losRay, scatteredRay);
            }
        }
        if (scatteredLos) {
            for (const RayIndex incidentRay : incidentNlos) {
                addPath(incidentRay, losRay);
            }
        }
        const size_t pairCount = std::min(incidentNlos.size(), scatteredNlos.size());
        for (size_t idx = 0; idx < pairCount; ++idx) {
            addPath(incidentNlos[idx], scatteredNlos[idx]);
        }
        link.coupled_paths_initialized = true;
        allCandidates.insert(
            allCandidates.end(), link.coupled_paths.begin(), link.coupled_paths.end());
    }

    // Renderer and calibration share the model set before sparse-CIR packing.
    const auto survivingPaths = gpu3gppchan::detail::selectIsacTargetModelPaths(
        allCandidates, [&](const PathCandidate& path) {
            return targetLinks[path.link_idx].st_id;
        }, dropThreshDb);

#ifdef SLS_DEBUG_
    printf("DEBUG: Pre-built %zu candidates, %zu survive after %.1f dB per-target threshold\n",
           allCandidates.size(), survivingPaths.size(), dropThreshDb);
#endif

    const auto quantizeTargetDelay = [&](const PathCandidate& path) {
        const auto& link = targetLinks[path.link_idx];
        const float delayNs = smallScaleEnabled
            ? calculateTargetPathDelayNanoseconds(link, path, propagationDelayEnabled)
            : (propagationDelayEnabled ? link.total_delay_ns : 0.0f);
        const float samples = std::round(isacDelaySamples(delayNs, sampleRate));
        if (!std::isfinite(samples) || samples < 0.0f ||
            samples > static_cast<float>(std::numeric_limits<uint16_t>::max())) {
            throw std::overflow_error("ISAC target delay exceeds the uint16 sample-index range");
        }
        return static_cast<uint16_t>(samples);
    };
    std::vector<gpu3gppchan::detail::IsacTargetDelayPath> delayPaths;
    delayPaths.reserve(survivingPaths.size());
    for (const auto& path : survivingPaths) {
        const uint16_t delay = quantizeTargetDelay(path);
        const double pathlossScale = pathlossEnabled
            ? std::pow(10.0,
                -static_cast<double>(targetLinks[path.link_idx].total_pathloss) / 10.0)
            : 1.0;
        delayPaths.push_back({delay,
            static_cast<double>(path.path_power),
            path.incident_specular && path.scattered_specular, pathlossScale});
    }

    // Keep the public sparse-CIR capacity. Target delays shared with the already
    // generated monostatic background cost no additional combined output bins.
    std::vector<uint16_t> backgroundDelays;
    uint32_t backgroundReserve = 0;
    if (!isacConfig.disable_background && !isacConfig.disable_target) {
        if (isacConfig.is_monostatic && m_monostaticBackgroundCIR.cirNtaps != nullptr) {
            const uint16_t count = m_monostaticBackgroundCIR.cirNtaps[0];
            backgroundDelays.assign(m_monostaticBackgroundCIR.cirNormDelay,
                                    m_monostaticBackgroundCIR.cirNormDelay + count);
            std::sort(backgroundDelays.begin(), backgroundDelays.end());
            backgroundDelays.erase(std::unique(backgroundDelays.begin(), backgroundDelays.end()),
                                   backgroundDelays.end());
            backgroundReserve = static_cast<uint32_t>(backgroundDelays.size());
        } else {
            backgroundReserve = isacConfig.bg_stride;
        }
    }
    const auto selection = gpu3gppchan::detail::selectIsacTargetDelayBins(
        delayPaths, nMaxTaps, backgroundReserve, std::move(backgroundDelays));
    const auto& retainedDelays = selection.delays;
    if (retainedDelays.size() < selection.candidateBinCount &&
        !m_reportedTargetCapacityApproximation) {
        const double discardedPercent = selection.totalExpectedPower > 0.0
            ? 100.0 * selection.discardedExpectedPower / selection.totalExpectedPower : 0.0;
        std::fprintf(stderr,
            "ISAC target CIR capacity approximation: retained %zu/%zu delay bins, "
            "omitted %zu; discarded expected power %.6e (%.3f%%), without renormalization.\n",
            retainedDelays.size(), selection.candidateBinCount,
            selection.candidateBinCount - retainedDelays.size(),
            selection.discardedExpectedPower, discardedPercent);
        m_reportedTargetCapacityApproximation = true;
    }
    std::copy(retainedDelays.begin(), retainedDelays.end(), targetCIR.cirNormDelay);
    targetCIR.cirNtaps[0] = static_cast<uint16_t>(retainedDelays.size());

    // ========================================================================
    // PHASE 2: Generate CIR coefficients per snapshot using pre-built paths
    // ========================================================================
    std::vector<IsacAntennaResponse> txResponses(nTxAnt);
    // Same snapshot spacing as the communication CIR (generateCIR).
    const double snapshotSpacing = 1e-3 * 15e3 /
        (static_cast<double>(m_simConfig->sc_spacing_hz) * nSnapshots);
    for (uint32_t snapshot = 0; snapshot < nSnapshots; ++snapshot) {
        const double snapshotTime = currentTime + static_cast<double>(snapshot) * snapshotSpacing;
        uint16_t tapCount = targetCIR.cirNtaps[0];
        
#ifdef SLS_DEBUG_
        int keptPaths = 0;
        constexpr int kLogPaths = 5;
        int logged = 0;
        float loggedPower[kLogPaths]{};
        uint16_t loggedDelay[kLogPaths]{};
        uint16_t loggedCinc[kLogPaths]{};
        uint16_t loggedRinc[kLogPaths]{};
        uint16_t loggedCsca[kLogPaths]{};
        uint16_t loggedRsca[kLogPaths]{};
#endif

        for (const auto& path : survivingPaths) {
            auto& link = targetLinks[path.link_idx];
            const auto& incClusters = link.incident.clusters;
            const auto& scaClusters = link.scattered.clusters;

                const uint16_t delaySamples = quantizeTargetDelay(path);
                const auto retained = std::lower_bound(
                    retainedDelays.begin(), retainedDelays.end(), delaySamples);
                const bool retainInCir =
                    retained != retainedDelays.end() && *retained == delaySamples;
                const size_t tapPos = static_cast<size_t>(retained - retainedDelays.begin());

#ifdef SLS_DEBUG_
                const float absDelayNs = smallScaleEnabled
                    ? calculateTargetPathDelayNanoseconds(link, path, propagationDelayEnabled)
                    : (propagationDelayEnabled ? link.total_delay_ns : 0.0f);
                const float delta_tx_ns =
                    path.incident_specular ? 0.0f : link.delta_tau_tx_ns;
                const float delta_rx_ns =
                    path.scattered_specular ? 0.0f : link.delta_tau_rx_ns;
                const float subcluster_tx_ns =
                    smallScaleEnabled
                        ? incClusters.ray_subcluster_delay_ns[path.c_inc][path.r_inc] : 0.0f;
                const float subcluster_rx_ns =
                    smallScaleEnabled
                        ? scaClusters.ray_subcluster_delay_ns[path.c_sca][path.r_sca] : 0.0f;
                static int delayPrintCount = 0;
                if (snapshot == 0 && delayPrintCount < 60) {
                    printf("DEBUG delay: link=%zu c=%u r=%u/%u prop=%.3fus tau=%.3f/%.3fns delta=%.3f/%.3fus sub=%.1f/%.1fns abs=%.3fus samp=%u\n",
                           path.link_idx, path.c_inc, path.r_inc, path.r_sca,
                           link.total_delay_ns * 1e-3f,
                           path.delay_tx_ns, path.delay_rx_ns,
                           delta_tx_ns * 1e-3f, delta_rx_ns * 1e-3f,
                           subcluster_tx_ns, subcluster_rx_ns,
                           absDelayNs * 1e-3f, delaySamples);
                    ++delayPrintCount;
                }
#endif

#ifdef SLS_DEBUG_
                    ++keptPaths;
                    if (logged < kLogPaths) {
                        loggedPower[logged] = path.path_power;
                        loggedDelay[logged] = delaySamples;
                        loggedCinc[logged] = path.c_inc;
                        loggedRinc[logged] = path.r_inc;
                        loggedCsca[logged] = path.c_sca;
                        loggedRsca[logged] = path.r_sca;
                        ++logged;
                    }
#endif

                // Specular (LOS) legs use the exact LOS geometry, not the
                // intra-cluster offsets of ray (0,0); diffuse legs use their rays.
                const bool losIncident = !smallScaleEnabled || path.incident_specular;
                const bool losScattered = !smallScaleEnabled || path.scattered_specular;
                const float thetaTx = losIncident ? link.incident.theta_ZOD
                    : incClusters.ray_theta_ZOD[path.c_inc][path.r_inc];
                const float phiTx = losIncident ? link.incident.phi_AOD
                    : incClusters.ray_phi_AOD[path.c_inc][path.r_inc];
                const float thetaRx = losScattered ? link.scattered.theta_ZOA
                    : scaClusters.ray_theta_ZOA[path.c_sca][path.r_sca];
                const float phiRx = losScattered ? link.scattered.phi_AOA
                    : scaClusters.ray_phi_AOA[path.c_sca][path.r_sca];
                // Initial polarization phases are retained separately from this
                // accumulated Doppler phase and the current array response.
                const double dopplerPhase = 2.0 * M_PI * std::remainder(
                    path.doppler_cycles + static_cast<double>(path.previous_doppler_hz) *
                        (snapshotTime - path.phase_ref_time), 1.0);

                // Per 3GPP TR 38.901 Eq. 7.9.4-14: apply pathloss + shadow fading scaling
                // total_pathloss = PL_tx + PL_rx + SF_tx + SF_rx (all in dB)
                // Amplitude scaling: 10^(-total_pathloss/20)
                const float pathloss_linear = pathlossEnabled
                    ? std::pow(10.0f, -link.total_pathloss / 20.0f) : 1.0f;
                const float amp = std::sqrt(path.path_power) * pathloss_linear;
                const cuComplex baseCoef = make_cuComplex(
                    static_cast<float>(amp * std::cos(dopplerPhase)),
                    static_cast<float>(amp * std::sin(dopplerPhase)));

                const float* txOrientation = link.tx_is_cell
                    ? m_topology.cellParams.at(link.tx_id).antPanelOrientation
                    : m_topology.utParams.at(link.tx_id).antPanelOrientation;
                const float* rxOrientation = link.rx_is_cell
                    ? m_topology.cellParams.at(link.rx_id).antPanelOrientation
                    : m_topology.utParams.at(link.rx_id).antPanelOrientation;
                for (uint32_t txAnt = 0; txAnt < nTxAnt; ++txAnt) {
                    txResponses[txAnt] = calculateIsacAntennaResponse(
                        txAntConfig, txOrientation, link.tx_is_cell != 0, txAnt,
                        thetaTx, phiTx);
                }
                for (uint32_t rxAnt = 0; rxAnt < nRxAnt; ++rxAnt) {
                    const auto rx = calculateIsacAntennaResponse(
                        rxAntConfig, rxOrientation, link.rx_is_cell != 0, rxAnt,
                        thetaRx, phiRx);
                    const float F_rx_theta = rx.theta;
                    const float F_rx_phi = rx.phi;
                    for (uint32_t txAnt = 0; txAnt < nTxAnt; ++txAnt) {
                        const auto& tx = txResponses[txAnt];
                        const float F_tx_theta = tx.theta;
                        const float F_tx_phi = tx.phi;

                        const float xpr_tx = smallScaleEnabled
                            ? incClusters.ray_xpr[path.c_inc][path.r_inc] : 1.0f;
                        const float xpr_rx = smallScaleEnabled
                            ? scaClusters.ray_xpr[path.c_sca][path.r_sca] : 1.0f;
                        const float kappa_tx = std::max(xpr_tx, 1e-6f);
                        const float kappa_rx = std::max(xpr_rx, 1e-6f);
                        
                        // The target CPM uses an independent UAV XPR and four
                        // phases for every coupled path (Table 7.9.2.2-1).
                        const float kappa_spst = std::max(path.spst_xpr, 1e-6f);

                        const bool isLosTxRay = path.incident_specular;
                        const bool isLosRxRay = path.scattered_specular;

                        auto makePhase = [](float phase) {
                            return make_cuComplex(std::cos(phase), std::sin(phase));
                        };

                        // CPM_tx (Eq. 7.9.4-7): STX-SPST link polarization
                        cuComplex cpm_tx[2][2];
                        if (isLosTxRay) {
                            cpm_tx[0][0] = make_cuComplex(1.0f, 0.0f);
                            cpm_tx[0][1] = make_cuComplex(0.0f, 0.0f);
                            cpm_tx[1][0] = make_cuComplex(0.0f, 0.0f);
                            cpm_tx[1][1] = make_cuComplex(-1.0f, 0.0f);
                        } else {
                            const float sqrtKappaTx = std::sqrt(kappa_tx);
                            cpm_tx[0][0] = makePhase(incClusters.ray_phase_theta_theta[path.c_inc][path.r_inc]);
                            cpm_tx[0][1] = makePhase(incClusters.ray_phase_theta_phi[path.c_inc][path.r_inc]);
                            cpm_tx[0][1].x /= sqrtKappaTx; cpm_tx[0][1].y /= sqrtKappaTx;
                            cpm_tx[1][0] = makePhase(incClusters.ray_phase_phi_theta[path.c_inc][path.r_inc]);
                            cpm_tx[1][0].x /= sqrtKappaTx; cpm_tx[1][0].y /= sqrtKappaTx;
                            cpm_tx[1][1] = makePhase(incClusters.ray_phase_phi_phi[path.c_inc][path.r_inc]);
                        }

                        // CPM_spst (Eq. 7.9.4-6): SPST scattering polarization
                        cuComplex cpm_spst[2][2];
                        if (smallScaleEnabled) {
                            const float sqrtKappaSpst = std::sqrt(kappa_spst);
                            cpm_spst[0][0] = makePhase(path.spst_phase_theta_theta);
                            cpm_spst[0][1] = makePhase(path.spst_phase_theta_phi);
                            cpm_spst[0][1].x /= sqrtKappaSpst; cpm_spst[0][1].y /= sqrtKappaSpst;
                            cpm_spst[1][0] = makePhase(path.spst_phase_phi_theta);
                            cpm_spst[1][0].x /= sqrtKappaSpst; cpm_spst[1][0].y /= sqrtKappaSpst;
                            cpm_spst[1][1] = makePhase(path.spst_phase_phi_phi);
                        } else {
                            cpm_spst[0][0] = make_cuComplex(1.0f, 0.0f);
                            cpm_spst[0][1] = make_cuComplex(0.0f, 0.0f);
                            cpm_spst[1][0] = make_cuComplex(0.0f, 0.0f);
                            cpm_spst[1][1] = make_cuComplex(1.0f, 0.0f);
                        }

                        // CPM_rx (Eq. 7.9.4-8): SPST-SRX link polarization
                        cuComplex cpm_rx[2][2];
                        if (isLosRxRay) {
                            cpm_rx[0][0] = make_cuComplex(1.0f, 0.0f);
                            cpm_rx[0][1] = make_cuComplex(0.0f, 0.0f);
                            cpm_rx[1][0] = make_cuComplex(0.0f, 0.0f);
                            cpm_rx[1][1] = make_cuComplex(-1.0f, 0.0f);
                        } else {
                            const float sqrtKappaRx = std::sqrt(kappa_rx);
                            cpm_rx[0][0] = makePhase(scaClusters.ray_phase_theta_theta[path.c_sca][path.r_sca]);
                            cpm_rx[0][1] = makePhase(scaClusters.ray_phase_theta_phi[path.c_sca][path.r_sca]);
                            cpm_rx[0][1].x /= sqrtKappaRx; cpm_rx[0][1].y /= sqrtKappaRx;
                            cpm_rx[1][0] = makePhase(scaClusters.ray_phase_phi_theta[path.c_sca][path.r_sca]);
                            cpm_rx[1][0].x /= sqrtKappaRx; cpm_rx[1][0].y /= sqrtKappaRx;
                            cpm_rx[1][1] = makePhase(scaClusters.ray_phase_phi_phi[path.c_sca][path.r_sca]);
                        }

                        cuComplex term_rx[2] = { make_cuComplex(F_rx_theta, 0.0f), make_cuComplex(F_rx_phi, 0.0f) };
                        cuComplex term_tx[2] = { make_cuComplex(F_tx_theta, 0.0f), make_cuComplex(F_tx_phi, 0.0f) };

                        auto mulAdd = [](const cuComplex a, const cuComplex b, const cuComplex acc) {
                            return cuCaddf(acc, cuCmulf(a, b));
                        };

                        // Matrix multiplication: CPM_rx × CPM_spst × CPM_tx (Eq. 7.9.4-4)
                        // Step 1: temp = CPM_spst × CPM_tx
                        cuComplex temp[2][2];
                        for (int i = 0; i < 2; ++i) {
                            for (int j = 0; j < 2; ++j) {
                                temp[i][j] = make_cuComplex(0.0f, 0.0f);
                                temp[i][j] = mulAdd(cpm_spst[i][0], cpm_tx[0][j], temp[i][j]);
                                temp[i][j] = mulAdd(cpm_spst[i][1], cpm_tx[1][j], temp[i][j]);
                            }
                        }
                        
                        // Step 2: combined = CPM_rx × temp
                        cuComplex combined[2][2];
                        for (int i = 0; i < 2; ++i) {
                            for (int j = 0; j < 2; ++j) {
                                combined[i][j] = make_cuComplex(0.0f, 0.0f);
                                combined[i][j] = mulAdd(cpm_rx[i][0], temp[0][j], combined[i][j]);
                                combined[i][j] = mulAdd(cpm_rx[i][1], temp[1][j], combined[i][j]);
                            }
                        }
                        
                        // Normalization factor: 1/sqrt((|d^θθ|² + |d^φφ|²)/2) per Eq. 7.9.4-4
                        const float d_theta_theta_sq = combined[0][0].x * combined[0][0].x + 
                                                       combined[0][0].y * combined[0][0].y;
                        const float d_phi_phi_sq = combined[1][1].x * combined[1][1].x + 
                                                   combined[1][1].y * combined[1][1].y;
                        const float norm_factor = 1.0f / std::sqrt(std::max((d_theta_theta_sq + d_phi_phi_sq) * 0.5f, 1e-12f));
                        
                        // Apply normalization to combined matrix
                        for (int i = 0; i < 2; ++i) {
                            for (int j = 0; j < 2; ++j) {
                                combined[i][j].x *= norm_factor;
                                combined[i][j].y *= norm_factor;
                            }
                        }

                        // v1 = F_rx^T × combined
                        cuComplex v1[2] = { make_cuComplex(0.0f, 0.0f), make_cuComplex(0.0f, 0.0f) };
                        v1[0] = mulAdd(term_rx[0], combined[0][0], v1[0]);
                        v1[0] = mulAdd(term_rx[1], combined[1][0], v1[0]);
                        v1[1] = mulAdd(term_rx[0], combined[0][1], v1[1]);
                        v1[1] = mulAdd(term_rx[1], combined[1][1], v1[1]);

                        // pol = v1 × F_tx
                        cuComplex pol = make_cuComplex(0.0f, 0.0f);
                        pol = mulAdd(v1[0], term_tx[0], pol);
                        pol = mulAdd(v1[1], term_tx[1], pol);

                        const cuComplex coef = cuCmulf(cuCmulf(baseCoef, rx.arrayPhase), cuCmulf(tx.arrayPhase, pol));

                        // Full calibration sums individual modeled path powers.
                        // Keep this independent of rounded-delay collisions and
                        // the sparse output buffer's capacity selection.
                        const double real = coef.x;
                        const double imag = coef.y;
                        link.calibration_ray_power_sum_antennas +=
                            (real * real + imag * imag) / nSnapshots;

                        if (retainInCir) {
                            const size_t idx = static_cast<size_t>(snapshot) * nRxAnt * nTxAnt * nMaxTaps +
                                               (rxAnt * nTxAnt + txAnt) * nMaxTaps + tapPos;
                            targetCIR.cirCoe[idx] = cuCaddf(targetCIR.cirCoe[idx], coef);
                        }
                    }  // txAnt loop
                }  // rxAnt loop
        }  // path loop
        
#ifdef SLS_DEBUG_
        printf("DEBUG ISAC snapshot=%u dropThreshDb=%.1f kept=%zu tapCount=%u\n",
               snapshot, dropThreshDb, survivingPaths.size(), tapCount);
#endif

        targetCIR.cirNtaps[0] = tapCount;
    }  // snapshot loop
}

// ============================================================================
// Monostatic Background Channel (3GPP TR 38.901 Section 7.9.4.2)
// ============================================================================

template <typename Tscalar, typename Tcomplex>
MonostaticRpGammaParams gpu3gppchan::slsChan<Tscalar, Tcomplex>::getTrpMonostaticGammaParams(Scenario scenario) {
    // Per 3GPP TR 38.901 Table 7.9.4.2-1: Parameters for TRP monostatic sensing
    MonostaticRpGammaParams params;
    
    switch (scenario) {
        case Scenario::UMi:
            // UMi scenario
            params.alpha_d = 6.1996f;
            params.beta_d = 0.1558f;
            params.c_d = 15.2697f;
            params.alpha_h = 12.0487f;
            params.beta_h = 2.3261f;
            params.c_h = 0.0157f;
            break;
            
        case Scenario::UMa:
            // UMa / Urban grid / Highway(FR2) / HST(FR2)
            params.alpha_d = 10.3370f;
            params.beta_d = 0.1317f;
            params.c_d = 68.7778f;
            params.alpha_h = 16.2253f;
            params.beta_h = 1.9218f;
            params.c_h = 2.6142f;
            break;
            
        case Scenario::RMa:
            // RMa / Highway(FR1) / HST(FR1)
            params.alpha_d = 6.2025f;
            params.beta_d = 0.0391f;
            params.c_d = 1.2940f;
            params.alpha_h = 0.0007f;
            params.beta_h = 5.0146f;
            params.c_h = 0.0522f;
            break;
            
        case Scenario::Indoor:
            // Indoor office
            params.alpha_d = 4.236f;
            params.beta_d = 0.19255f;
            params.c_d = 4.99f;
            params.alpha_h = 1.3293f;
            params.beta_h = 0.1442f;
            params.c_h = -13.19f;
            break;
            
        case Scenario::InF:
            // Indoor Factory
            params.alpha_d = 0.039836f;
            params.beta_d = 0.179783f;
            params.c_d = 1.130020f;
            params.alpha_h = 0.283447f;
            params.beta_h = 0.435965f;
            params.c_h = -17.043530f;
            break;
            
        default:
            // Default to UMi parameters
            params.alpha_d = 6.1996f;
            params.beta_d = 0.1558f;
            params.c_d = 15.2697f;
            params.alpha_h = 12.0487f;
            params.beta_h = 2.3261f;
            params.c_h = 0.0157f;
            break;
    }
    
    return params;
}

template <typename Tscalar, typename Tcomplex>
MonostaticRpGammaParams gpu3gppchan::slsChan<Tscalar, Tcomplex>::getUtMonostaticGammaParams(Scenario scenario, float h_ut, bool is_aerial) {
    // Per 3GPP TR 38.901 Table 7.9.4.2-2: Parameters for UT monostatic sensing
    MonostaticRpGammaParams params;
    constexpr float kBetaDenEps = 1e-3f;
    const auto safeDiv = [&](float num, float den) {
        if (std::abs(den) < kBetaDenEps) {
            den = (den >= 0.0f) ? kBetaDenEps : -kBetaDenEps;
        }
        return num / den;
    };
    
    if (is_aerial) {
        // Aerial UE parameters (Table 7.9.4.2-2 Part-2)
        // Parameters are height-dependent: f(h) where h is the aerial UE height
        switch (scenario) {
            case Scenario::UMi:
                // UMi-AV
                params.alpha_d = 0.0156f * h_ut + 5.5399f;
                params.beta_d = 40.4517f / (h_ut + 254.6318f);
                params.c_d = 0.0140f * h_ut + 15.1184f;
                params.alpha_h = 0.0123f * h_ut + 11.9569f;
                params.beta_h = safeDiv(17.8047f, h_ut - 0.2202f);
                params.c_h = 0.0532f * h_ut - 0.0120f;
                break;
                
            case Scenario::UMa:
                // UMa-AV
                params.alpha_d = 0.83f + 0.00015f * h_ut;
                params.beta_d = 1.0f / (536.305f + 1.0279f * h_ut);
                params.c_d = 13.824f + 0.03085f * h_ut;
                params.alpha_h = 0.9054f - 0.0001117f * h_ut;
                params.beta_h = safeDiv(1.0f, 38.672f - 0.04658f * h_ut);
                params.c_h = 25.4898f - 0.02398f * h_ut;
                break;
                
            case Scenario::RMa:
                // RMa-AV
                params.alpha_d = 4.423f + 0.001926f * h_ut;
                params.beta_d = 1.0f / (3.8467f + 0.6547f * h_ut);
                params.c_d = 3.864f + 0.1538f * h_ut;
                params.alpha_h = 1.4231f + 0.00192f * h_ut;
                params.beta_h = safeDiv(1.0f, 1.7157f - 0.00538f * h_ut);
                params.c_h = 2.6541f - 0.003851f * h_ut;
                break;
                
            default:
                // Default to UMi-AV
                params.alpha_d = 0.0156f * h_ut + 5.5399f;
                params.beta_d = 40.4517f / (h_ut + 254.6318f);
                params.c_d = 0.0140f * h_ut + 15.1184f;
                params.alpha_h = 0.0123f * h_ut + 11.9569f;
                params.beta_h = safeDiv(17.8047f, h_ut - 0.2202f);
                params.c_h = 0.0532f * h_ut - 0.0120f;
                break;
        }
    } else {
        // Terrestrial UT parameters (Table 7.9.4.2-2 Part-1)
        switch (scenario) {
            case Scenario::UMi:
                params.alpha_d = 10.0220f;
                params.beta_d = 1.2522f;
                params.c_d = 11.0040f;
                params.alpha_h = 3.0487f;
                params.beta_h = 1.9128f;
                params.c_h = 0.1785f;
                break;
                
            case Scenario::UMa:
                params.alpha_d = 2.9072f;
                params.beta_d = 0.1031f;
                params.c_d = 3.8471f;
                params.alpha_h = 1.6640f;
                params.beta_h = 1.6215f;
                params.c_h = -1.4205f;
                break;
                
            case Scenario::RMa:
                params.alpha_d = 10.2421f;
                params.beta_d = 0.0526f;
                params.c_d = 3.3131f;
                params.alpha_h = 0.3175f;
                params.beta_h = 1.4150f;
                params.c_h = 1.5906f;
                break;
                
            case Scenario::Indoor:
                params.alpha_d = 4.3733f;
                params.beta_d = 0.4457f;
                params.c_d = 4.6302f;
                params.alpha_h = 0.2974f;
                params.beta_h = 0.4103f;
                params.c_h = 2.9711f;
                break;
                
            case Scenario::InF:
                params.alpha_d = 0.231418f;
                params.beta_d = 0.128133f;
                params.c_d = 2.004903f;
                params.alpha_h = 0.462968f;
                params.beta_h = 0.281526f;
                params.c_h = -16.921515f;
                break;
                
            default:
                params.alpha_d = 10.0220f;
                params.beta_d = 1.2522f;
                params.c_d = 11.0040f;
                params.alpha_h = 3.0487f;
                params.beta_h = 1.9128f;
                params.c_h = 0.1785f;
                break;
        }
    }
    
    return params;
}

namespace {
template <typename TRng>
inline float sampleGammaDistribution(TRng& gen, const float alpha, const float beta, const float offset) {
    std::gamma_distribution<float> gamma_dist(alpha, 1.0f / beta);  // use 1.0f / beta for C++ gamma distribution definition
    return gamma_dist(gen) + offset;
}
}  // namespace

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::generateMonostaticReferencePoints(
    const Coordinate& stx_srx_loc,
    const MonostaticRpGammaParams& params,
    const float stx_srx_orientation[3],
    const float stx_srx_velocity[3],
    MonostaticReferencePoint rps[3]) {
    
    std::uniform_real_distribution<float> uniform_dist(-180.0f, 180.0f);
    
    // Step 2a: Draw LOS AOD for first RP uniformly from [-180deg, 180deg]
    const float los_aod_0_deg = uniform_dist(m_gen);
    
    // Generate 3 Reference Points
    for (uint32_t r = 0; r < 3; ++r) {
        rps[r].rp_id = r;
        
        // Step 2b: Draw 2D distance from Γ(α_d, β_d) + c_d
        rps[r].d_2d = sampleGammaDistribution(m_gen, params.alpha_d, params.beta_d, params.c_d);
        
        // Step 2c: Virtual RP heights follow the shifted Gamma distribution
        // without deployment terrain limits (7.9.4.2 Step 2).
        rps[r].height = sampleGammaDistribution(m_gen, params.alpha_h, params.beta_h, params.c_h);

        // 38.901 7.9.4.2 Step 4 uses this offset when applying the absolute
        // time of arrival to the channel associated with this reference point.
        rps[r].absolute_delay_distance_offset = std::sqrt(
            params.c_d * params.c_d + std::pow(params.c_h - stx_srx_loc.z, 2.0f));

        // Step 2d: LOS AOD for each RP (rotate by 2π/3 for 2nd and 4π/3 for 3rd)
        const float los_aod_deg = los_aod_0_deg + r * (120.0f);
        rps[r].los_aod = los_aod_deg;
        
        // Normalize to [-180, 180]
        while (rps[r].los_aod > 180.0f) rps[r].los_aod -= 360.0f;
        while (rps[r].los_aod < -180.0f) rps[r].los_aod += 360.0f;

        // Step 2e: Calculate 3D location of RP
        rps[r].loc.x = stx_srx_loc.x + rps[r].d_2d * std::cos(los_aod_deg * M_PI / 180.0f);
        rps[r].loc.y = stx_srx_loc.y + rps[r].d_2d * std::sin(los_aod_deg * M_PI / 180.0f);
        rps[r].loc.z = rps[r].height;  // Height above ground
        
        // Calculate LOS ZOD (zenith angle)
        const float d_3d = std::sqrt(rps[r].d_2d * rps[r].d_2d + 
                                    std::pow(rps[r].loc.z - stx_srx_loc.z, 2.0f));
        if (d_3d > 1e-6f) {
            rps[r].los_zod = std::acos(std::clamp((rps[r].loc.z - stx_srx_loc.z) / d_3d, 
                                                   -1.0f, 1.0f)) * 180.0f / M_PI;
        } else {
            rps[r].los_zod = 90.0f;
        }
        
        // Step 2f: Copy inherited properties from STX/SRX
        // Per 3GPP TR 38.901 Section 7.9.4.2 Step 2:
        // "Set each RP the same array orientations... as the STX/SRX"
        // "Set each RP the same velocity as the STX/SRX"
        rps[r].orientation[0] = stx_srx_orientation[0];  // Downtilt
        rps[r].orientation[1] = stx_srx_orientation[1];  // Bearing
        rps[r].orientation[2] = stx_srx_orientation[2];  // Slant
        
        rps[r].velocity[0] = stx_srx_velocity[0];
        rps[r].velocity[1] = stx_srx_velocity[1];
        rps[r].velocity[2] = stx_srx_velocity[2];
    }
}

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::generateMonostaticBackgroundCIR(
    const MonostaticBackgroundParams& bgParams,
    const AntPanelConfig& txAntConfig,
    const AntPanelConfig& rxAntConfig,
    float fc, float lambda_0,
    uint32_t nSnapshots,
    double currentTime,
    float sampleRate,
    TargetCIR& backgroundCIR) {
    
    const uint32_t nTxAnt = txAntConfig.nAnt;
    const uint32_t nRxAnt = rxAntConfig.nAnt;
    // Each of the strongest two clusters replaces one bin by three sub-clusters.
    static_assert(ISAC_BG_MAX_TAPS >=
        SLS_UMA_NLOS_CLUSTER_COUNT + 2 * (CmnLinkParams::nSubCluster - 1),
        "ISAC background capacity must hold the largest supported cluster profile");
    // 3 RPs × 24 taps per RP = 72 taps for monostatic background
    const uint16_t nMaxTaps = ISAC_NUM_REFERENCE_POINTS * ISAC_BG_MAX_TAPS;  // 3 × 24 = 72
    m_monostaticBackgroundCirPower.fill(0.0);
    m_monostaticBackgroundRayPower.fill(0.0);
    m_monostaticBackgroundScalarRayPower.fill(0.0);
    if (nTxAnt == 0 || nRxAnt == 0 || nSnapshots == 0) {
        throw std::invalid_argument("ISAC background requires positive antenna and snapshot counts");
    }
    
    // Allocate if needed
    if (!backgroundCIR.ownsMemory || backgroundCIR.nTxAnt != nTxAnt ||
        backgroundCIR.nRxAnt != nRxAnt || backgroundCIR.nSnapshots != nSnapshots ||
        backgroundCIR.max_taps < nMaxTaps) {
        backgroundCIR.allocate(nTxAnt, nRxAnt, nSnapshots, nMaxTaps);
    }
    
    // Initialize to zero
    const size_t totalSize = static_cast<size_t>(nSnapshots) * nRxAnt * nTxAnt * nMaxTaps;
    std::fill(backgroundCIR.cirCoe, backgroundCIR.cirCoe + totalSize, make_cuComplex(0.0f, 0.0f));
    std::fill(backgroundCIR.cirNormDelay, backgroundCIR.cirNormDelay + nMaxTaps, 0);
    backgroundCIR.cirNtaps[0] = 0;
    if (m_sysConfig->isac_disable_background != 0) {
        return;
    }
    const bool smallScaleEnabled = m_sysConfig->disable_small_scale_fading != 1;
    const bool pathlossEnabled = m_sysConfig->disable_pl_shadowing != 1;
    const bool propagationDelayEnabled = m_sysConfig->enable_propagation_delay != 0;
    
    // Collect all path candidates from all 3 RPs
    struct PathCandidate {
        uint32_t rp_idx{};
        uint16_t cluster{};
        uint16_t ray{};
        float total_delay_ns{};
        float power{};
        float theta_tx{}, phi_tx{};
        float theta_rx{}, phi_rx{};
    };
    std::vector<PathCandidate> allCandidates;

    const auto quantizeDelay = [sampleRate](float delayNs, uint16_t& samples) {
        const float rounded =
            std::round(isacDelaySamples(delayNs, sampleRate));
        if (!std::isfinite(rounded) || rounded < 0.0f ||
            rounded > static_cast<float>(std::numeric_limits<uint16_t>::max())) {
            throw std::overflow_error("ISAC background delay exceeds the uint16 sample-index range");
        }
        samples = static_cast<uint16_t>(rounded);
    };

    // 38.901 7.9.4.2 Step 4 drops RP rays below the scenario-specific
    // arrival-zenith limit. Other sensing scenarios do not apply the drop.
    float minArrivalZenith = -std::numeric_limits<float>::infinity();
    switch (bgParams.scenario) {
        case Scenario::UMi: minArrivalZenith = 50.0f; break;
        case Scenario::UMa: minArrivalZenith = 80.0f; break;
        case Scenario::RMa: minArrivalZenith = 90.0f; break;
        default: break;
    }
    
    // Per Eq. 7.9.4-15: H_u,s^bk(τ,t) = Σ_{r=0}^{2} 10^{-(PL+SF)/20} * H_u,s^{bk,r}(τ,t)
    // Per 3GPP TR 38.901 Table 7.9.6.1-1: coupling loss is one-way (TX → RP)
    for (uint32_t r = 0; r < 3; ++r) {
        const auto& rp = bgParams.rps[r];
        const auto& clusters = rp.clusters;

        // Power scale: 10^{-(PL+SF)/20} per Eq. 7.9.4-15 (one-way amplitude)
        const float power_scale = pathlossEnabled
            ? std::pow(10.0f, -(rp.pathloss + rp.shadow_fading) / 20.0f) : 1.0f;
        if (!smallScaleEnabled) {
            PathCandidate cand{};
            cand.rp_idx = r;
            cand.total_delay_ns = propagationDelayEnabled
                ? isacSecondsToNanoseconds(std::max(
                    (rp.d_3d - rp.absolute_delay_distance_offset) / 3.0e8f, 0.0f))
                : 0.0f;
            cand.power = power_scale;
            cand.theta_tx = rp.los_zod;
            cand.phi_tx = rp.los_aod;
            cand.theta_rx = cand.theta_tx;
            cand.phi_rx = cand.phi_tx;
            allCandidates.push_back(cand);
            continue;
        }

        if (clusters.n_clusters == 0) continue;
        
        const uint16_t nCluster = clusters.n_clusters;
        const uint16_t nRayPerCluster = clusters.n_rays_per_cluster;
        
        for (uint16_t c = 0; c < nCluster; ++c) {
            const float cluster_power = clusters.cluster_powers[c];
            
            for (uint16_t ray = 0; ray < nRayPerCluster; ++ray) {
                const float arrivalZenith = clusters.ray_theta_ZOD[c][ray];
                if (arrivalZenith < minArrivalZenith) {
                    continue;
                }

                PathCandidate cand;
                cand.rp_idx = r;
                cand.cluster = c;
                cand.ray = ray;
                
                cand.total_delay_ns =
                    calculateBackgroundPathDelayNanoseconds(
                        rp, c, ray, propagationDelayEnabled);
                
                // Power includes path loss, cluster power, and ray distribution
                cand.power = power_scale * std::sqrt(cluster_power / static_cast<float>(nRayPerCluster));
                
                // For a monostatic RP channel, AOA/ZOA equal AOD/ZOD.
                cand.theta_tx = arrivalZenith;
                cand.phi_tx = clusters.ray_phi_AOD[c][ray];
                cand.theta_rx = cand.theta_tx;
                cand.phi_rx = cand.phi_tx;
                
                allCandidates.push_back(cand);
            }
        }
    }
    
    if (allCandidates.empty()) {
        return;
    }
    
    // Sort by delay and build tap indices
    std::sort(allCandidates.begin(), allCandidates.end(),
              [](const PathCandidate& a, const PathCandidate& b) {
                  return a.total_delay_ns < b.total_delay_ns;
              });
    
    std::vector<uint16_t> tapDelays;
    for (const auto& cand : allCandidates) {
        uint16_t delaySamples{};
        quantizeDelay(cand.total_delay_ns, delaySamples);
        if (std::find(tapDelays.begin(), tapDelays.end(), delaySamples) == tapDelays.end()) {
            if (tapDelays.size() >= nMaxTaps) {
                throw std::overflow_error("ISAC background CIR exceeds its tap capacity");
            }
            tapDelays.push_back(delaySamples);
        }
    }
    
    // Store tap delays
    for (size_t i = 0; i < tapDelays.size(); ++i) {
        backgroundCIR.cirNormDelay[i] = tapDelays[i];
    }
    backgroundCIR.cirNtaps[0] = static_cast<uint16_t>(tapDelays.size());

    // Generate CIR coefficients
    std::vector<IsacAntennaResponse> txResponses(nTxAnt);
    const size_t rpCoefficientCount = static_cast<size_t>(nRxAnt) * nTxAnt * nMaxTaps;
    auto& rpCoefficients = m_monostaticBackgroundRpCoefficients;
    rpCoefficients.resize(ISAC_NUM_REFERENCE_POINTS * rpCoefficientCount);
    for (uint32_t snapshot = 0; snapshot < nSnapshots; ++snapshot) {
        std::fill(rpCoefficients.begin(), rpCoefficients.end(), make_cuComplex(0.0f, 0.0f));
        for (const auto& cand : allCandidates) {
            uint16_t delaySamples{};
            quantizeDelay(cand.total_delay_ns, delaySamples);
            
            // Find tap index
            auto it = std::find(tapDelays.begin(), tapDelays.end(), delaySamples);
            if (it == tapDelays.end()) continue;
            const uint16_t tapIdx = static_cast<uint16_t>(std::distance(tapDelays.begin(), it));
            
            const auto& rp = bgParams.rps[cand.rp_idx];
            const auto& clusters = rp.clusters;
            const uint16_t cluster = cand.cluster;
            const uint16_t ray = cand.ray;
            const auto phaseTerm = [](float phase) {
                return make_cuComplex(std::cos(phase), std::sin(phase));
            };
            cuComplex cpm[2][2] = {
                {make_cuComplex(1.0f, 0.0f), make_cuComplex(0.0f, 0.0f)},
                {make_cuComplex(0.0f, 0.0f), make_cuComplex(-1.0f, 0.0f)}};
            if (smallScaleEnabled) {
                const float crossPolarScale =
                    1.0f / std::sqrt(std::max(clusters.ray_xpr[cluster][ray], 1e-6f));
                cpm[0][0] = phaseTerm(clusters.ray_phase_theta_theta[cluster][ray]);
                cpm[0][1] = phaseTerm(clusters.ray_phase_theta_phi[cluster][ray]);
                cpm[1][0] = phaseTerm(clusters.ray_phase_phi_theta[cluster][ray]);
                cpm[1][1] = phaseTerm(clusters.ray_phase_phi_phi[cluster][ray]);
                cpm[0][1].x *= crossPolarScale;
                cpm[0][1].y *= crossPolarScale;
                cpm[1][0].x *= crossPolarScale;
                cpm[1][0].y *= crossPolarScale;
            }

            for (uint32_t txAnt = 0; txAnt < nTxAnt; ++txAnt) {
                txResponses[txAnt] = calculateIsacAntennaResponse(
                    txAntConfig, rp.orientation, true, txAnt, cand.theta_tx, cand.phi_tx);
            }
            for (uint32_t rxAnt = 0; rxAnt < nRxAnt; ++rxAnt) {
                const auto rx = calculateIsacAntennaResponse(
                    rxAntConfig, rp.orientation, true, rxAnt, cand.theta_rx, cand.phi_rx);
                const float F_rx_theta = rx.theta;
                const float F_rx_phi = rx.phi;
                for (uint32_t txAnt = 0; txAnt < nTxAnt; ++txAnt) {
                    const auto& tx = txResponses[txAnt];
                    const float F_tx_theta = tx.theta;
                    const float F_tx_phi = tx.phi;
                    // Clause 7.5: F_rx^T * CPM * F_tx, with fields in the GCS basis.
                    const cuComplex polarization = make_cuComplex(
                        F_rx_theta * (cpm[0][0].x * F_tx_theta + cpm[0][1].x * F_tx_phi) +
                        F_rx_phi * (cpm[1][0].x * F_tx_theta + cpm[1][1].x * F_tx_phi),
                        F_rx_theta * (cpm[0][0].y * F_tx_theta + cpm[0][1].y * F_tx_phi) +
                        F_rx_phi * (cpm[1][0].y * F_tx_theta + cpm[1][1].y * F_tx_phi));

                    // Path coefficient
                    // Nanosecond storage avoids tiny delay operands, while
                    // double-precision reduction preserves fractional carrier
                    // cycles before the trigonometric evaluation.
                    const double carrier_cycles =
                        static_cast<double>(cand.total_delay_ns) *
                        static_cast<double>(fc) /
                        static_cast<double>(ISAC_NANOSECONDS_PER_SECOND);
                    const double reduced_carrier_cycles =
                        std::remainder(carrier_cycles, 1.0);
                    const double path_phase = -2.0 * M_PI * reduced_carrier_cycles;
                    const double path_amplitude = static_cast<double>(cand.power);
                    const cuComplex path_coef = make_cuComplex(
                        static_cast<float>(path_amplitude * std::cos(path_phase)),
                        static_cast<float>(path_amplitude * std::sin(path_phase))
                    );
                    
                    // Apply array response
                    cuComplex coef = cuCmulf(path_coef, polarization);
                    coef = cuCmulf(coef, tx.arrayPhase);
                    coef = cuCmulf(coef, rx.arrayPhase);

                    // Average each ray's full field/CPM power before coherent
                    // CIR accumulation, following the calibration path-power
                    // convention of TR 37.910 Eq. (B.1-2).
                    const double real = coef.x;
                    const double imag = coef.y;
                    m_monostaticBackgroundRayPower[cand.rp_idx] +=
                        (real * real + imag * imag) / nSnapshots;
                    // Polarization not considered (TR 38.901 Eq. 7.5-22 NOTE):
                    // the CPM becomes a unit-modulus scalar and only the
                    // element field-pattern gain |F|^2 remains at each end.
                    // Table 7.9.6.2-1 lists antenna fields and CPMs only for
                    // the target coupling loss; the background coupling loss
                    // is the linear sum of STX/SRX-to-RP coupling losses.
                    const double txFieldGain =
                        static_cast<double>(F_tx_theta) * F_tx_theta +
                        static_cast<double>(F_tx_phi) * F_tx_phi;
                    const double rxFieldGain =
                        static_cast<double>(F_rx_theta) * F_rx_theta +
                        static_cast<double>(F_rx_phi) * F_rx_phi;
                    m_monostaticBackgroundScalarRayPower[cand.rp_idx] +=
                        path_amplitude * path_amplitude * txFieldGain * rxFieldGain /
                        nSnapshots;

                    // Add to CIR
                    const size_t idx = snapshot * (nRxAnt * nTxAnt * nMaxTaps) +
                                      (rxAnt * nTxAnt + txAnt) * nMaxTaps + tapIdx;
                    backgroundCIR.cirCoe[idx] = cuCaddf(backgroundCIR.cirCoe[idx], coef);
                    const size_t rpIdx = cand.rp_idx * rpCoefficientCount +
                        (static_cast<size_t>(rxAnt) * nTxAnt + txAnt) * nMaxTaps + tapIdx;
                    rpCoefficients[rpIdx] = cuCaddf(rpCoefficients[rpIdx], coef);
                }
            }
        }
        for (size_t rp = 0; rp < ISAC_NUM_REFERENCE_POINTS; ++rp) {
            double power = 0.0;
            for (size_t coefficient = 0; coefficient < rpCoefficientCount; ++coefficient) {
                const auto value = rpCoefficients[rp * rpCoefficientCount + coefficient];
                const double real = value.x;
                const double imag = value.y;
                power += real * real + imag * imag;
            }
            m_monostaticBackgroundCirPower[rp] += power / nSnapshots;
        }
    }
}

// Explicit template instantiation for the types used
template class gpu3gppchan::slsChan<float, float2>;
