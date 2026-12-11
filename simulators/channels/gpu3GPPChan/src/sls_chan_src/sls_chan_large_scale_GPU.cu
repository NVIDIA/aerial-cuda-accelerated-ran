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
#include "sls_table.h"
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <curand.h>
#include <cassert>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
#include <random>

// Forward declarations of device functions
__device__ void calDistGPU(const CellParam& cellParam, const UtParam& utParam,
                          float& d_2d, float& d_3d, float& d_2d_in, float& d_2d_out,
                          float& d_3d_in, float& d_3d_out);

__device__ void calLosAngleGPU(const CellParam& cellParam, const UtParam& utParam,
                              float d_3d, float& phi_los_aod, float& phi_los_aoa,
                              float& theta_los_zod, float& theta_los_zoa);

__device__ float calLosProbGPU(Scenario scenario, float d_2d_out, float h_ut, const float force_los_prob[2], uint8_t outdoor_ind, bool is_aerial = false);

__device__ float calPLGPU(const CellParam& cellParam, const UtParam& utParam, Scenario scenario,
                         float fc, bool isLos, bool optionalPlInd, SlsCurandState* state,
                         float* h_e_state, bool is_aerial = false);

__device__ float calSfStdGPU(Scenario scenario, bool isLos, bool isIndoor, float fc, float d_3d, float d_2d, float h_bs, float h_ut, bool optionalPlInd, bool is_aerial = false);

// GPU kernel to calculate link parameters
__global__ void calLinkParamKernel(
    const CellParam* cellParams,
    const UtParam* utParams,
    const double3* dopplerDisplacement,
    double3* losDopplerOrigin,
    const uint8_t* utWrappedThisRun,
    const SystemLevelConfig* sysConfig,
    const SimConfig* simConfig,
    const CmnLinkParams* cmnLinkParams,
    gpu3gppchan::detail::CrnView crn,
    uint32_t randomSeed, uint32_t dropIndex,
    uint32_t nSite, uint32_t nUT, uint8_t nSectorPerSite,
    uint32_t wrapAroundTiers, float wrapAroundIsd, bool wrapAroundEnabled,
    LinkParams* linkParams,
    bool updatePLAndPenetrationLoss,
    bool updateAllLSPs,
    bool updateLosState,
    bool preserveWrappedSeamState,
    SlsCurandState* curandStates,
    const uint8_t* losOverride
)
{
    // Calculate thread index for site-UT pairs (co-sited sectors share link parameters)
    uint32_t siteIdx = blockIdx.x;
    uint32_t ueIdx = blockIdx.y * blockDim.x + threadIdx.x;
    uint32_t linkIdx = siteIdx * nUT + ueIdx;

    if (ueIdx >= nUT) return;

    // A toroidal re-entry must refresh this specific UE's geometry-dependent
    // large-scale quantities even when per-TTI LSP updates are otherwise
    // disabled, while preserving the existing cluster/ray realization for it
    // at the seam (the requested periodic small-scale approximation). Scoped
    // per-UE so one UE wrapping does not affect every other UE's links.
    const bool ueWrappedThisRun = utWrappedThisRun[ueIdx] != 0;
    // A reset or explicit LOS override replaces the link's LOS state.  In
    // that case the dependent LSPs and cluster/ray state must be regenerated
    // as well; seam preservation is only valid for a continuous update that
    // retains the prior LOS state.
    const bool preserve_seam_state = ueWrappedThisRun && preserveWrappedSeamState;
    const bool updateThisLinkPL = updatePLAndPenetrationLoss || ueWrappedThisRun;
    const bool updateThisLinkAllLSPs = updateAllLSPs && !preserve_seam_state;

    const CellParam virtualCell = getWrapAroundVirtualCell(
        cellParams[siteIdx * nSectorPerSite], utParams[ueIdx], wrapAroundTiers,
        wrapAroundIsd, wrapAroundEnabled);

    // Calculate distances using the site's first sector (sector 0) for co-sited calculation
    float d_2d, d_3d, d_2d_in, d_2d_out, d_3d_in, d_3d_out;
    calDistGPU(virtualCell, utParams[ueIdx],
               d_2d, d_3d, d_2d_in, d_2d_out, d_3d_in, d_3d_out);

    // Store distances in link parameters
    linkParams[linkIdx].d2d = d_2d;
    linkParams[linkIdx].d2d_in = d_2d_in;
    linkParams[linkIdx].d2d_out = d_2d_out;
    linkParams[linkIdx].d3d = d_3d;
    linkParams[linkIdx].d3d_in = d_3d_in;
    linkParams[linkIdx].d3d_out = d_3d_out;

    // Calculate LOS angles
    float phi_los_aod, phi_los_aoa, theta_los_zod, theta_los_zoa;
    calLosAngleGPU(virtualCell, utParams[ueIdx], d_3d,
                   phi_los_aod, phi_los_aoa, theta_los_zod, theta_los_zoa);

    // Store LOS angles in link parameters
    linkParams[linkIdx].phi_LOS_AOD = phi_los_aod;
    linkParams[linkIdx].phi_LOS_AOA = phi_los_aoa;
    linkParams[linkIdx].theta_LOS_ZOD = theta_los_zod;
    linkParams[linkIdx].theta_LOS_ZOA = theta_los_zoa;

    // Load SlsCurandState for this thread once at the beginning
    const uint32_t globalThreadId = blockIdx.x * gridDim.y * blockDim.x + 
                                   blockIdx.y * blockDim.x + 
                                   threadIdx.x;
    SlsCurandState localState = curandStates[globalThreadId];
    
    // Check if this is an aerial UE (used for LOS probability and path loss)
    bool is_aerial = (utParams[ueIdx].ue_type == UeType::AERIAL);
    
    // Calculate LOS probability and determine LOS/NLOS
    // Only regenerate LOS indicator when updateLosState is true (at start or after reset)
    // According to 3GPP TR 38.901, LOS/NLOS state should remain constant during a drop
    // For aerial UEs, use 3GPP TR 36.777 Table B-1 LOS probability
    if (updateLosState) {
        float losProb = calLosProbGPU(sysConfig->scenario, d_2d_out, utParams[ueIdx].loc.z, sysConfig->force_los_prob, utParams[ueIdx].outdoor_ind, is_aerial);
        // Preserve the random stream even when a caller overrides LOS.
        const uint8_t losDrawn = (curand_uniform(&localState) <= losProb) ? 1 : 0;
        const bool hasLosOverride =
            losOverride != nullptr && losOverride[linkIdx] != SLS_LOS_OVERRIDE_NONE;
        linkParams[linkIdx].losInd = hasLosOverride
            ? static_cast<uint8_t>(losOverride[linkIdx] != 0)
            : losDrawn;
        linkParams[linkIdx].h_e = 0.0f;  // re-arm the once-per-drop h_E draw with the LOS state
        linkParams[linkIdx].d3d_los_phase = d_3d;  // held until the next LOS draw
        losDopplerOrigin[linkIdx] = dopplerDisplacement[ueIdx];
    }

    // Calculate path loss (always needed for mode 1 and 2)
    // For aerial UEs, use 3GPP TR 36.777 Table B-2 path loss models
    if (updateThisLinkPL || updateThisLinkAllLSPs) {
        float pl = calPLGPU(virtualCell, utParams[ueIdx], sysConfig->scenario,
                            simConfig->center_freq_hz / 1e9, linkParams[linkIdx].losInd,
                            sysConfig->optional_pl_ind != 0, &localState,
                            &linkParams[linkIdx].h_e, is_aerial);
        
        // Use pre-calculated O2I penetration loss from UE parameters
        // Table 7.4.3-2/car loss is UT-specific; legacy Table 7.4.3-3 is link-specific
        const bool legacyO2i = utParams[ueIdx].outdoor_ind == 0 &&
            sysConfig->o2i_building_penetr_loss_ind == LEGACY_O2I_BUILDING_PENETR_LOSS_IND;
        const float pl_pen = legacyO2i ? gpu3gppchan::detail::legacyO2iLinkLoss(
            randomSeed, dropIndex, siteIdx, utParams[ueIdx].uid) : utParams[ueIdx].o2i_penetration_loss;
        
        // Add penetration loss to path loss
        pl += pl_pen;
#ifdef SLS_DEBUG_
        printf("linkIdx: %d, outdoor_ind: %d, fc: %f, d_2d_in: %f, o2i_building: %d, o2i_car: %d, pl: %f, pl_pen: %f\n", 
               linkIdx, utParams[ueIdx].outdoor_ind, simConfig->center_freq_hz / 1e9, d_2d_in,
               sysConfig->o2i_building_penetr_loss_ind, sysConfig->o2i_car_penetr_loss_ind, pl, pl_pen);
#endif
        linkParams[linkIdx].pathloss = pl;
    }

    // Generate LSPs (DS, ASD, ASA, SF, K, ZSD, ZSA)            
    const auto& ut = utParams[ueIdx];
    const uint8_t isLos = linkParams[linkIdx].losInd;
    const bool isIndoor = ut.outdoor_ind == 0;
    const uint8_t lspIdx = isIndoor ? 2 : isLos;
    const bool includeDeltaTau = sysConfig->enable_propagation_delay != 0;
    const auto category = isIndoor ? gpu3gppchan::detail::CrnCategory::indoor :
        isLos ? gpu3gppchan::detail::CrnCategory::los : gpu3gppchan::detail::CrnCategory::nlos;
    const uint32_t shift = category == gpu3gppchan::detail::CrnCategory::los ? 1U : 0U;
    float uncorrVars[LOS_MATRIX_SIZE]{};
    uncorrVars[SF_IDX] = crn.sample(siteIdx, category, ut.loc.z, 0, ut.loc.x, ut.loc.y, ueIdx);
    uncorrVars[K_IDX] = shift ? crn.sample(siteIdx, category, ut.loc.z, 1, ut.loc.x, ut.loc.y, ueIdx) : 0.0f;
    for (uint32_t i = DS_IDX; i < LOS_MATRIX_SIZE; ++i) {
        uncorrVars[i] = crn.sample(siteIdx, category, ut.loc.z, i - 1 + shift, ut.loc.x, ut.loc.y, ueIdx);
    }
    const float rDt = includeDeltaTau ? crn.sample(siteIdx, category, ut.loc.z, 6 + shift, ut.loc.x, ut.loc.y, ueIdx) : 0.0f;

    // Perform matrix-vector multiplication to get correlated variables
    float corrVars[LOS_MATRIX_SIZE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    
    if (isIndoor) {
        // For indoor UEs, use O2I correlation matrix (6x6, no K-factor correlation)
        for (int i = 0; i < O2I_MATRIX_SIZE; i++) {
            for (int j = 0; j <= i; j++) {  // sqrtCorrMatrix is lower triangular matrix
                // Map indices to skip K-factor (O2I matrix is 6x6, LOS is 7x7)
                // O2I order: SF, DS, ASD, ASA, ZSD, ZSA (no K)
                // LOS order: SF, K,  DS, ASD, ASA, ZSD, ZSA
                const int src_i = (i >= K_IDX) ? i + 1 : i;  // Skip K index (1) in LOS array
                const int src_j = (j >= K_IDX) ? j + 1 : j;  // Skip K index (1) in LOS array
                corrVars[src_i] += cmnLinkParams->sqrtCorrMatO2i[i * O2I_MATRIX_SIZE + j] * uncorrVars[src_j];
            }
        }
    } else if (isLos) {
        // For outdoor LOS case, use all 7 variables
        for (int i = 0; i < LOS_MATRIX_SIZE; i++) {
            for (int j = 0; j <= i; j++) {  // sqrtCorrMatrix is lower triangular matrix
                corrVars[i] += cmnLinkParams->sqrtCorrMatLos[i * LOS_MATRIX_SIZE + j] * uncorrVars[j];
            }
        }
    } else {
        // For outdoor NLOS case, skip the K-factor (index 1)
        for (int i = 0; i < NLOS_MATRIX_SIZE; i++) {
            for (int j = 0; j <= i; j++) {  // sqrtCorrMatrix is lower triangular matrix
                // Map indices to skip K-factor (NLOS matrix is 6x6, LOS is 7x7)
                // NLOS order: SF, DS, ASD, ASA, ZSD, ZSA (no K)
                // LOS order:  SF, K,  DS, ASD, ASA, ZSD, ZSA
                const int src_i = (i >= K_IDX) ? i + 1 : i;  // Skip K index (1) in LOS array
                const int src_j = (j >= K_IDX) ? j + 1 : j;  // Skip K index (1) in LOS array
                corrVars[src_i] += cmnLinkParams->sqrtCorrMatNlos[i * NLOS_MATRIX_SIZE + j] * uncorrVars[src_j];
            }
        }
        // Set K-factor to 0 for NLOS
        corrVars[K_IDX] = 0.0f;
    }
    
    float mu, sigma;
    
    // 1. Shadow Fading (SF)
#ifdef SLS_DEBUG_
    printf("linkIdx: %d, center freq: %f, SF: %f, d_3d: %f, d_2d: %f\n", linkIdx, simConfig->center_freq_hz / 1e9, corrVars[SF_IDX], d_3d, d_2d);
    printf("uncorrVars: %f, %f, %f, %f, %f, %f, %f\n", uncorrVars[SF_IDX], uncorrVars[K_IDX], uncorrVars[DS_IDX], uncorrVars[ASD_IDX], uncorrVars[ASA_IDX], uncorrVars[ZSD_IDX], uncorrVars[ZSA_IDX]);
    printf("corrVars: %f, %f, %f, %f, %f, %f, %f\n", corrVars[SF_IDX], corrVars[K_IDX], corrVars[DS_IDX], corrVars[ASD_IDX], corrVars[ASA_IDX], corrVars[ZSD_IDX], corrVars[ZSA_IDX]);
#endif
    if (updateThisLinkPL || updateThisLinkAllLSPs) {
        linkParams[linkIdx].SF = corrVars[SF_IDX] * calSfStdGPU(sysConfig->scenario, isLos, isIndoor, simConfig->center_freq_hz, d_3d, d_2d,
                                                                cellParams[siteIdx * nSectorPerSite].loc.z, utParams[ueIdx].loc.z, sysConfig->optional_pl_ind != 0, is_aerial);
    }

    if (updateThisLinkAllLSPs) {
        // 2. Ricean K-factor (K)
        mu = cmnLinkParams->mu_K[lspIdx];
        sigma = cmnLinkParams->sigma_K[lspIdx];
        linkParams[linkIdx].K = lspIdx == 1 ? corrVars[K_IDX] * sigma + mu : 0.0f;  // Only apply K-factor for LOS
        // TR 36.777 Table B-4 / B.1.3: terrestrial parameters below the
        // scenario height threshold; constant LOS K=15 dB above it.
        const float aerialThreshold = gpu3gppchan::detail::aerialFastFadingHeightMeters(sysConfig->scenario);
        if (is_aerial && utParams[ueIdx].loc.z > aerialThreshold && lspIdx == 1) {
            linkParams[linkIdx].K = gpu3gppchan::detail::aerialAlternative3LosKDb;
        }
        
        // 3. Delay Spread (DS)
        mu = cmnLinkParams->mu_lgDS[lspIdx];
        sigma = cmnLinkParams->sigma_lgDS[lspIdx];
        linkParams[linkIdx].DS = powf(10.0f, corrVars[DS_IDX] * sigma + mu + 9.0f);  // add 9.0f to convert from s to ns
    
#ifdef SLS_DEBUG_
        // Debug print CRN for DS
        printf("linkIdx: %d, DS CRN - uncorr: %f, corr: %f, mu: %f, sigma: %f, DS: %e\n", 
            linkIdx, uncorrVars[DS_IDX], corrVars[DS_IDX], mu, sigma, linkParams[linkIdx].DS);
#endif
    
        // 4. Azimuth Spread of Departure (ASD)
        mu = cmnLinkParams->mu_lgASD[lspIdx];
        sigma = cmnLinkParams->sigma_lgASD[lspIdx];
        float asd_temp = powf(10.0f, corrVars[ASD_IDX] * sigma + mu);
        linkParams[linkIdx].ASD = fminf(asd_temp, 104.0f);  // Limit to 104 degrees
        
        // 5. Azimuth Spread of Arrival (ASA)
        mu = cmnLinkParams->mu_lgASA[lspIdx];
        sigma = cmnLinkParams->sigma_lgASA[lspIdx];
        float asa_temp = powf(10.0f, corrVars[ASA_IDX] * sigma + mu);
        linkParams[linkIdx].ASA = fminf(asa_temp, 104.0f);  // Limit to 104 degrees
        
        // 6. Zenith Spread of Departure (ZSD)
        // Map to actual LSP values based on scenario and LOS/NLOS
        float h_ut = utParams[ueIdx].loc.z;
        float h_bs = cellParams[siteIdx * nSectorPerSite].loc.z;
        float lgfc = cmnLinkParams->lgfc;

        switch (sysConfig->scenario) {
            case Scenario::UMa:
                if (isLos) {  // LOS
                    linkParams[linkIdx].mu_lgZSD = fmaxf(-0.5f, -2.1f * (d_2d/1000.0f) - 0.01f * (h_ut - 1.5f) + 0.75f);
                    linkParams[linkIdx].sigma_lgZSD = 0.4f;
                    linkParams[linkIdx].mu_offset_ZOD = 0.0f;
                } else {  // NLOS
                    linkParams[linkIdx].mu_lgZSD = fmaxf(-0.5f, -2.1f * (d_2d/1000.0f) - 0.01f * (h_ut - 1.5f) + 0.9f);
                    linkParams[linkIdx].sigma_lgZSD = 0.49f;
                    linkParams[linkIdx].mu_offset_ZOD = 7.66f * lgfc - 5.96f - 
                        powf(10.0f, (0.208f * lgfc - 0.782f) * log10f(fmaxf(25.0f, d_2d)) + 
                        (2.03f - 0.13f * lgfc) - 0.07f * (h_ut - 1.5f));
                }
                break;
            case Scenario::UMi:
                if (isLos) {  // LOS
                    linkParams[linkIdx].mu_lgZSD = gpu3gppchan::detail::umiLosMeanLgZsd(d_2d, h_ut, h_bs);
                    linkParams[linkIdx].sigma_lgZSD = 0.35f;
                    linkParams[linkIdx].mu_offset_ZOD = 0.0f;
                } else {  // NLOS
                    linkParams[linkIdx].mu_lgZSD = fmaxf(-0.5f, -3.1f * (d_2d/1000.0f) + 0.01f * fmaxf(h_ut - h_bs, 0.0f) + 0.2f);
                    linkParams[linkIdx].sigma_lgZSD = 0.35f;
                    linkParams[linkIdx].mu_offset_ZOD = -powf(10.0f, -1.5f * log10f(fmaxf(10.0f, d_2d)) + 3.3f);
                }
                break;
            case Scenario::RMa: {
                const auto zenith = gpu3gppchan::detail::rmaZenithParameters(d_2d, h_ut, isLos, isIndoor);
                linkParams[linkIdx].mu_lgZSD = zenith.meanLgZsd;
                linkParams[linkIdx].sigma_lgZSD = zenith.sigmaLgZsd;
                linkParams[linkIdx].mu_offset_ZOD = zenith.offsetZodDegrees;
                break;
            }
            default:
                assert(false && "Unknown scenario");
        }
        mu = linkParams[linkIdx].mu_lgZSD;
        sigma = linkParams[linkIdx].sigma_lgZSD;
        float zsd_temp = powf(10.0f, corrVars[ZSD_IDX] * sigma + mu);
        linkParams[linkIdx].ZSD = fminf(zsd_temp, 52.0f);  // Limit to 52 degrees
        
        // 7. Zenith Spread of Arrival (ZSA)
        mu = cmnLinkParams->mu_lgZSA[lspIdx];
        sigma = cmnLinkParams->sigma_lgZSA[lspIdx];
        float zsa_temp = powf(10.0f, corrVars[ZSA_IDX] * sigma + mu);
        linkParams[linkIdx].ZSA = fminf(zsa_temp, 52.0f);  // Limit to 52 degrees

        // 8. Delta Tau (Excess Delay) per 3GPP TR 38.901 Table 7.6.9-1
        if (sysConfig->enable_propagation_delay != 0) {
            if (isLos) {
                linkParams[linkIdx].delta_tau = 0.0f;
            } else {
                float mu_lg_dt, sigma_lg_dt;
                switch (sysConfig->scenario) {
                    case Scenario::UMi:  mu_lg_dt = -7.5f;  sigma_lg_dt = 0.5f;  break;
                    case Scenario::UMa:  mu_lg_dt = -7.4f;  sigma_lg_dt = 0.2f;  break;
                    case Scenario::RMa:  mu_lg_dt = -8.33f; sigma_lg_dt = 0.26f; break;
                    default:             mu_lg_dt = -7.5f;  sigma_lg_dt = 0.5f;  break;
                }
                float lg_delta_tau = mu_lg_dt + sigma_lg_dt * rDt;
                linkParams[linkIdx].delta_tau = powf(10.0f, lg_delta_tau);
            }
        } else {
            linkParams[linkIdx].delta_tau = 0.0f;
        }
    }
    
    // Store updated SlsCurandState back to global memory
    curandStates[globalThreadId] = localState;
}

__device__ void calDistGPU(const CellParam& cellParam, const UtParam& utParam,
                          float& d_2d, float& d_3d, float& d_2d_in, float& d_2d_out,
                          float& d_3d_in, float& d_3d_out) {
    // Calculate total 2D distance
    d_2d = sqrtf(powf(cellParam.loc.x - utParam.loc.x, 2) + powf(cellParam.loc.y - utParam.loc.y, 2));
    
    // Use the pre-calculated indoor distance from UT parameters
    d_2d_in = utParam.d_2d_in;
    
    // Calculate outdoor 2D distance
    d_2d_out = d_2d - d_2d_in;
    
    // Calculate vertical distance
    float vertical_dist = cellParam.loc.z - utParam.loc.z;
    
    // Calculate all 3D distances
    d_3d = sqrtf(d_2d * d_2d + vertical_dist * vertical_dist);
    d_3d_in = (d_2d > 0.0f) ? d_3d * d_2d_in / d_2d : 0.0f;
    d_3d_out = d_3d - d_3d_in;
}

__device__ void calLosAngleGPU(const CellParam& cellParam, const UtParam& utParam,
                              float d_3d, float& phi_los_aod, float& phi_los_aoa,
                              float& theta_los_zod, float& theta_los_zoa) {
    float site2ut_x = utParam.loc.x - cellParam.loc.x;
    float site2ut_y = utParam.loc.y - cellParam.loc.y;
    
    // Calculate LOS AOD and AOA (azimuth angles)
    phi_los_aod = atan2f(site2ut_y, site2ut_x) * 180.0f / M_PI;  // Convert to degrees
    phi_los_aoa = phi_los_aod + 180.0f;  // AOA is opposite to AOD
    
    // Normalize angles to [-180, 180] range
    if (phi_los_aoa > 180.0f) {
        phi_los_aoa -= 360.0f;
    }
    
    // Calculate LOS ZOD and ZOA (zenith angles)
    float h_diff = cellParam.loc.z - utParam.loc.z;
    theta_los_zod = (M_PI - acosf(h_diff / d_3d)) * 180.0f / M_PI;  // Convert to degrees
    theta_los_zoa = 180.0f - theta_los_zod;  // ZOA is complementary to ZOD
}

__device__ float calLosProbGPU(Scenario scenario, float d_2d_out, float h_ut, const float force_los_prob[2], uint8_t outdoor_ind, bool is_aerial) {
    // Check if force_los_prob should be used instead of 3GPP calculations
    // force_los_prob[0] for indoor UTs, force_los_prob[1] for outdoor UEs
    float forced_prob = outdoor_ind ? force_los_prob[1] : force_los_prob[0];
    if (forced_prob >= 0.0f && forced_prob <= 1.0f) {
        return forced_prob;  // Use forced value instead of 3GPP calculation
    }
    
    // Use 3GPP LOS probability calculations
    // For aerial UEs: 3GPP TR 36.777 Table B-1
    // For terrestrial UEs: 3GPP TR 38.901 Table 7.4.2-1
    float losProb = 0.0f;
    
    if (is_aerial) {
        // Aerial UE LOS probability per 3GPP TR 36.777 Table B-1
        // P_LOS = 1 if d_2D <= d_1
        // P_LOS = d_1/d_2D + exp(-d_2D/p_1) * (1 - d_1/d_2D) if d_2D > d_1
        float d1 = 18.0f;
        float p1 = 1000.0f;
        
        switch (scenario) {
            case Scenario::RMa:
                if (h_ut <= 10.0f) {
                    // h_UT ≤ 10m: Use TR 38.901 RMa P_LOS (terrestrial formula)
                    if (d_2d_out <= 10.0f) {
                        losProb = 1.0f;
                    } else {
                        losProb = expf(-(d_2d_out - 10.0f) / 1000.0f);
                    }
                } else if (h_ut <= 40.0f) {
                    // 10m < h_UT ≤ 40m: Use aerial formula
                    d1 = fmaxf(1350.8f * log10f(h_ut) - 1602.0f, 18.0f);
                    p1 = fmaxf(15021.0f * log10f(h_ut) - 16053.0f, 1000.0f);
                    if (d_2d_out <= d1) {
                        losProb = 1.0f;
                    } else {
                        losProb = (d1 / d_2d_out) + expf(-d_2d_out / p1) * (1.0f - d1 / d_2d_out);
                    }
                } else {
                    // h_UT > 40m: 100% LOS
                    losProb = 1.0f;
                }
                break;
            case Scenario::UMa:
                if (h_ut <= 22.5f) {
                    // h_UT ≤ 22.5m: Use TR 38.901 UMa P_LOS (terrestrial formula)
                    if (d_2d_out <= 18.0f) {
                        losProb = 1.0f;
                    } else {
                        float c_prime = h_ut <= 13.0f ? 0.0f : powf((h_ut - 13.0f) / 10.0f, 1.5f);
                        losProb = ((18.0f / d_2d_out) + expf(-d_2d_out / 63.0f) * (1.0f - 18.0f / d_2d_out)) *
                                 (1.0f + c_prime * 5.0f / 4.0f * powf(d_2d_out / 100.0f, 3.0f) * expf(-d_2d_out / 150.0f));
                    }
                } else if (h_ut <= 100.0f) {
                    // 22.5m < h_UT ≤ 100m: Use aerial formula
                    d1 = fmaxf(460.0f * log10f(h_ut) - 700.0f, 18.0f);
                    p1 = 4300.0f * log10f(h_ut) - 3800.0f;
                    if (d_2d_out <= d1) {
                        losProb = 1.0f;
                    } else {
                        losProb = (d1 / d_2d_out) + expf(-d_2d_out / p1) * (1.0f - d1 / d_2d_out);
                    }
                } else {
                    // h_UT > 100m: 100% LOS
                    losProb = 1.0f;
                }
                break;
            case Scenario::UMi:
                if (h_ut <= 22.5f) {
                    // h_UT ≤ 22.5m: Use TR 38.901 UMi P_LOS (terrestrial formula)
                    if (d_2d_out <= 18.0f) {
                        losProb = 1.0f;
                    } else {
                        losProb = (18.0f / d_2d_out) + expf(-d_2d_out / 36.0f) * (1.0f - 18.0f / d_2d_out);
                    }
                } else {
                    // 22.5m < h_UT ≤ 300m: Use aerial formula
                    d1 = fmaxf(294.05f * log10f(h_ut) - 432.94f, 18.0f);
                    p1 = 233.98f * log10f(h_ut) - 0.95f;
                    if (d_2d_out <= d1) {
                        losProb = 1.0f;
                    } else {
                        losProb = (d1 / d_2d_out) + expf(-d_2d_out / p1) * (1.0f - d1 / d_2d_out);
                    }
                }
                break;
            default:
                assert(false && "Unknown scenario");
                break;
        }
    } else {
        // Terrestrial UE LOS probability per 3GPP TR 38.901 Table 7.4.2-1
        switch (scenario) {
            case Scenario::UMa:

                if (d_2d_out <= 18.0f) {
                    losProb = 1.0f;
                } else {
                    float c_prime = h_ut <= 13.0f ? 0.0f : powf((h_ut - 13.0f) / 10.0f, 1.5f);
                    losProb = ((18.0f / d_2d_out) + expf(-d_2d_out / 63.0f) * (1.0f - 18.0f / d_2d_out)) *
                             (1.0f + c_prime * 5.0f / 4.0f * powf(d_2d_out / 100.0f, 3.0f) * expf(-d_2d_out / 150.0f));
                }
                break;
            case Scenario::UMi:
                if (d_2d_out <= 18.0f) {
                    losProb = 1.0f;
                } else {
                    losProb = (18.0f / d_2d_out) + expf(-d_2d_out / 36.0f) * (1.0f - 18.0f / d_2d_out);
                }
                break;
            case Scenario::RMa:
                if (d_2d_out <= 10.0f) {
                    losProb = 1.0f;
                } else {
                    losProb = expf(-(d_2d_out - 10.0f) / 1000.0f);
                }
                break;
            default:
                assert(false && "Unknown scenario");
                break;
        }
    }
    return losProb;
}

// GPU version of UMa LOS path loss calculation (matches CPU implementation)
// h_e_state: persistent per-link effective environment height (Table 7.4.1-1 NOTE 1); the
// probabilistic h_E is drawn once per link and reused on every later PL evaluation
// (*h_e_state < 1 means "not drawn yet")
__device__ float calculateUMaLosPathlossGPU(float d_2d, float d_3d, float h_bs, float h_ut, float fc, SlsCurandState* state, float* h_e_state) {
    float d_2d_valid = fmaxf(d_2d, 10.0f);
    float g_d2d = d_2d_valid <= 18.0f ? 0.0f : 5.0f/4.0f * powf(d_2d_valid / 100.0f, 3.0f) * expf(-d_2d_valid / 150.0f);
    float c_d2d_hut = h_ut < 13.0f ? 0.0f : powf((h_ut - 13.0f) / 10.0f, 1.5f) * g_d2d;
    float prob_h_e = 1.0f / (1.0f + c_d2d_hut);
    
    float h_e;
    if (*h_e_state >= 1.0f) {
        h_e = *h_e_state;  // reuse the per-link draw (NOTE 1: h_E is drawn once per link)
    } else if (curand_uniform(state) <= prob_h_e) {
        h_e = 1.0f;  // With probability 1/(1+C(d2D, hUT))
        *h_e_state = h_e;
    } else {
        // Use random number for discrete uniform distribution. curand_uniform() returns
        // (0, 1] (unlike std::uniform_real_distribution's [0, 1)), so clamp the bucket
        // index: a draw of exactly 1.0 must not push h_e past max_h_e.
        float max_h_e = h_ut - 1.5f;
        int n_steps = (int)((max_h_e - 12.0f) / 3.0f) + 1;
        int step = (int)(curand_uniform(state) * n_steps);
        if (step >= n_steps) step = n_steps - 1;
        h_e = 12.0f + step * 3.0f;
        *h_e_state = h_e;
    }
    
    float d_bp_prime = 4.0f * (h_bs - h_e) * (h_ut - h_e) * fc * 10.0f/ 3.0f;  // fc is in GHz, fc*1e9/3e8 
    float pl1 = 28.0f + 22.0f * log10f(d_3d) + 20.0f * log10f(fc);
    float pl2 = 28.0f + 40.0f * log10f(d_3d) + 20.0f * log10f(fc) - 9.0f * log10f(d_bp_prime * d_bp_prime + powf(h_bs - h_ut, 2));
    
    return (d_2d_valid <= d_bp_prime) ? pl1 : pl2;
}

// GPU version of UMi LOS path loss calculation (matches CPU implementation)
__device__ float calculateUMiLosPathlossGPU(float d_2d, float d_3d, float h_bs, float h_ut, float fc) {
    // 3GPP TR 38.901 Table 7.4.1-1 fixes the UMi environment height h_E at 1 m.
    constexpr float h_e = 1.0f;
    const auto d_bp_prime{
        4.0f * (h_bs - h_e) * (h_ut - h_e) * fc * 10.0f / 3.0f};
    float pl1 = 32.4f + 21.0f * log10f(d_3d) + 20.0f * log10f(fc);
    float pl2 = 32.4f + 40.0f * log10f(d_3d) + 20.0f * log10f(fc) - 9.5f * log10f(d_bp_prime * d_bp_prime + powf(h_bs - h_ut, 2));
    
    return (d_2d <= d_bp_prime) ? pl1 : pl2;
}

// GPU version of RMa LOS path loss calculation (matches CPU implementation)
__device__ float calculateRMaLosPathlossGPU(float d_2d, float d_3d, float h_bs, float h_ut, float fc) {
    const float pl = gpu3gppchan::detail::rmaLosPathloss(d_2d, d_3d, h_bs, h_ut, fc);

    return pl;
}

// ============================================================================
// Aerial UE Path Loss Functions (3GPP TR 36.777 Table B-2) - GPU versions
// Height-dependent formulas with applicability ranges
// ============================================================================

// Common term: 20*log10(40*π*fc/3) where fc is in GHz
// = 20*log10(40*π/3) + 20*log10(fc) ≈ 32.44 + 20*log10(fc)
__device__ float calcFreqTermGPU(float fc) {
    const float CONST_TERM = 32.44f;  // 20*log10(40*π/3)
    return CONST_TERM + 20.0f * log10f(fc);
}

// RMa-AV LOS path loss per 3GPP TR 36.777 Table B-2
// h_UT ∈ (10m, 300m], d_2D ≤ 10km:
// PL = max(23.9 - 1.8*log10(h_UT), 20) * log10(d_3D) + 20*log10(40πfc/3)
__device__ float calculateRMaAvLosPathlossGPU(float d_3d, float h_ut, float fc) {
    h_ut = fminf(fmaxf(h_ut, 10.001f), 300.0f);  // Clamp to valid range (10m, 300m]
    float n = fmaxf(23.9f - 1.8f * log10f(h_ut), 20.0f);
    return n * log10f(d_3d) + calcFreqTermGPU(fc);
}

// RMa-AV NLOS path loss per 3GPP TR 36.777 Table B-2
// h_UT ∈ (10m, 300m], d_2D ≤ 10km:
// PL = max(PL_RMa-AV-LOS, -12 + (35 - 5.3*log10(h_UT))*log10(d_3D) + 20*log10(40πfc/3))
__device__ float calculateRMaAvNlosPathlossGPU(float d_3d, float h_ut, float fc) {
    h_ut = fminf(fmaxf(h_ut, 10.001f), 300.0f);  // Clamp to valid range (10m, 300m]
    float pl_los = calculateRMaAvLosPathlossGPU(d_3d, h_ut, fc);
    float n = 35.0f - 5.3f * log10f(h_ut);
    float pl_nlos = -12.0f + n * log10f(d_3d) + calcFreqTermGPU(fc);
    return fmaxf(pl_los, pl_nlos);
}

// UMa-AV LOS path loss per 3GPP TR 36.777 Table B-2
// h_UT ∈ (22.5m, 300m], d_2D ≤ 4km:
// PL = 28.0 + 22*log10(d_3D) + 20*log10(fc)
__device__ float calculateUMaAvLosPathlossGPU(float d_3d, float fc) {
    return 28.0f + 22.0f * log10f(d_3d) + 20.0f * log10f(fc);
}

// UMa-AV NLOS path loss per 3GPP TR 36.777 Table B-2
// h_UT ∈ (10m, 100m], d_2D ≤ 4km:
// PL = -17.5 + (46 - 7*log10(h_UT))*log10(d_3D) + 20*log10(40πfc/3)
__device__ float calculateUMaAvNlosPathlossGPU(float d_3d, float h_ut, float fc) {
    h_ut = fminf(fmaxf(h_ut, 10.001f), 100.0f);  // Clamp to valid range (10m, 100m], matching the CPU path
    float n = 46.0f - 7.0f * log10f(h_ut);
    return -17.5f + n * log10f(d_3d) + calcFreqTermGPU(fc);
}

// UMi-AV LOS path loss per 3GPP TR 36.777 Table B-2
// h_UT ∈ (22.5m, 300m], d_2D ≤ 4km:
// PL = max{PL', 30.9 + (22.25 - 0.5*log10(h_UT))*log10(d_3D) + 20*log10(fc)}
// where PL' is free space path loss
__device__ float calculateUMiAvLosPathlossGPU(float d_3d, float h_ut, float fc) {
    h_ut = fminf(fmaxf(h_ut, 10.001f), 300.0f);  // Clamp to valid range to avoid -inf/NaN from log10f(h_ut)
    // Free space path loss: PL' = 32.4 + 20*log10(d_3D) + 20*log10(fc)
    float pl_fspl = 32.4f + 20.0f * log10f(d_3d) + 20.0f * log10f(fc);
    float n = 22.25f - 0.5f * log10f(h_ut);
    float pl_av = 30.9f + n * log10f(d_3d) + 20.0f * log10f(fc);
    return fmaxf(pl_fspl, pl_av);
}

// UMi-AV NLOS path loss per 3GPP TR 36.777 Table B-2
// h_UT ∈ (22.5m, 300m], d_2D ≤ 4km:
// PL = max{PL_UMi-AV-LOS, 32.4 + (43.2 - 7.6*log10(h_UT))*log10(d_3D) + 20*log10(fc)}
__device__ float calculateUMiAvNlosPathlossGPU(float d_3d, float h_ut, float fc) {
    h_ut = fminf(fmaxf(h_ut, 10.001f), 300.0f);  // Clamp to valid range to avoid -inf/NaN from log10f(h_ut)
    float pl_los = calculateUMiAvLosPathlossGPU(d_3d, h_ut, fc);
    float n = 43.2f - 7.6f * log10f(h_ut);
    float pl_nlos = 32.4f + n * log10f(d_3d) + 20.0f * log10f(fc);
    return fmaxf(pl_los, pl_nlos);
}

__device__ float calPLGPU(const CellParam& cellParam, const UtParam& utParam, Scenario scenario,
                         float fc, bool isLos, bool optionalPlInd, SlsCurandState* state,
                         float* h_e_state, bool is_aerial) {
    float d_3d = sqrtf((cellParam.loc.x - utParam.loc.x)*(cellParam.loc.x - utParam.loc.x) +
                       (cellParam.loc.y - utParam.loc.y)*(cellParam.loc.y - utParam.loc.y) +
                       (cellParam.loc.z - utParam.loc.z)*(cellParam.loc.z - utParam.loc.z));
    
    float d_2d = sqrtf((cellParam.loc.x - utParam.loc.x)*(cellParam.loc.x - utParam.loc.x) +
                       (cellParam.loc.y - utParam.loc.y)*(cellParam.loc.y - utParam.loc.y));
    
    float h_bs = cellParam.loc.z;
    float h_ut = utParam.loc.z;
    
    float pl = 0.0f;
    
    // ========================================================================
    // 3GPP TR 36.777 Table B-2: Height-dependent path loss for aerial UEs
    // Falls back to TR 38.901 for low heights (terrestrial-like behavior)
    // ========================================================================
    
    if (isLos) {
        switch (scenario) {
            case Scenario::RMa:
                // RMa-AV LOS: h_UT ≤ 10m → terrestrial; h_UT > 10m → aerial
                if (is_aerial && h_ut > 10.0f) {
                    pl = calculateRMaAvLosPathlossGPU(d_3d, h_ut, fc);
                } else {
                    pl = calculateRMaLosPathlossGPU(d_2d, d_3d, h_bs, h_ut, fc);
                }
                break;
            case Scenario::UMa:
                // UMa-AV LOS: h_UT ≤ 22.5m → terrestrial; h_UT > 22.5m → aerial
                if (is_aerial && h_ut > 22.5f) {
                    pl = calculateUMaAvLosPathlossGPU(d_3d, fc);
                } else {
                    pl = calculateUMaLosPathlossGPU(d_2d, d_3d, h_bs, h_ut, fc, state, h_e_state);
                }
                break;
            case Scenario::UMi:
                // UMi-AV LOS: h_UT ≤ 22.5m → terrestrial; h_UT > 22.5m → aerial
                if (is_aerial && h_ut > 22.5f) {
                    pl = calculateUMiAvLosPathlossGPU(d_3d, h_ut, fc);
                } else {
                    pl = calculateUMiLosPathlossGPU(d_2d, d_3d, h_bs, h_ut, fc);
                }
                break;
            default:
                break;
        }
    } else {
        // Table 7.4.1-1 defines the Optional NLOS model only for UMa/UMi/InH; RMa always
        // uses the standard max(PL_LOS, PL'_NLOS) even when optional_pl_ind is set
        if (optionalPlInd && scenario != Scenario::RMa) {
            // Optional NLOS formulas (simplified, not height-dependent)
            switch (scenario) {
                case Scenario::UMa:
                    pl = 32.4f + 20.0f * log10f(fc) + 30.0f * log10f(d_3d);
                    break;
                case Scenario::UMi:
                    pl = 32.4f + 20.0f * log10f(fc) + 31.9f * log10f(d_3d);
                    break;
                default:
                    break;
            }
        } else {
            // NLOS path loss per TR 36.777 Table B-2 (aerial) or TR 38.901 (terrestrial)
            switch (scenario) {
                case Scenario::RMa: {
                    // RMa-AV NLOS: h_UT ≤ 10m → terrestrial; h_UT > 10m → aerial
                    if (is_aerial && h_ut > 10.0f) {
                        pl = calculateRMaAvNlosPathlossGPU(d_3d, h_ut, fc);
                    } else {
                        float los_pl = calculateRMaLosPathlossGPU(d_2d, d_3d, h_bs, h_ut, fc);
                        const float W = 20.0f;
                        const float h = 5.0f;
                        float nlos_pl = 161.04f - 7.1f * log10f(W) + 7.5f * log10f(h) - 
                                      (24.37f - 3.7f * powf(h/h_bs, 2)) * log10f(h_bs) + 
                                      (43.42f - 3.1f * log10f(h_bs)) * (log10f(d_3d) - 3.0f) + 
                                      20.0f * log10f(fc) - (3.2f * powf(log10f(11.75f * h_ut), 2) - 4.97f);
                        pl = fmaxf(los_pl, nlos_pl);
                    }
                    break;
                }
                case Scenario::UMa: {
                    // UMa-AV NLOS: h_UT <= 22.5m -> terrestrial; h_UT > 22.5m -> aerial (clamped to 100m)
                    if (is_aerial && h_ut > 22.5f) {
                        pl = calculateUMaAvNlosPathlossGPU(d_3d, fminf(h_ut, 100.0f), fc);
                    } else {
                        float los_pl = calculateUMaLosPathlossGPU(d_2d, d_3d, h_bs, h_ut, fc, state, h_e_state);
                        pl = fmaxf(los_pl, 13.54f + 39.08f * log10f(d_3d) + 20.0f * log10f(fc) - 0.6f * (h_ut - 1.5f));
                    }
                    break;
                }
                case Scenario::UMi: {
                    // UMi-AV NLOS: h_UT ≤ 22.5m → terrestrial; h_UT > 22.5m → aerial
                    if (is_aerial && h_ut > 22.5f) {
                        pl = calculateUMiAvNlosPathlossGPU(d_3d, h_ut, fc);
                    } else {
                        float los_pl = calculateUMiLosPathlossGPU(d_2d, d_3d, h_bs, h_ut, fc);
                        pl = fmaxf(los_pl, 35.3f * log10f(d_3d) + 22.4f + 21.3f * log10f(fc) - 0.3f * (h_ut - 1.5f));
                    }
                    break;
                }
                default:
                    break;
            }
        }
    }
    return pl;
}

__device__ float calSfStdGPU(Scenario scenario, bool isLos, bool isIndoor, float fc, float d_3d, float d_2d,
                             float h_bs, float h_ut, bool optionalPlInd, bool is_aerial) {
    // O2I links use the sigma_SF of the O2I column (Table 7.5-6 / Table 7.4.3-2,-3): 7 dB for
    // UMa/UMi regardless of the outdoor-segment LOS state (RMa keeps 8 dB). O2I takes
    // precedence over the aerial branch below; the two cannot co-occur (aerial UTs are
    // outdoor by construction).
    assert(!(isIndoor && is_aerial));
    if (isIndoor && (scenario == Scenario::UMa || scenario == Scenario::UMi)) {
        return 7.0f;
    }
    if (isIndoor && scenario == Scenario::RMa) {
        return 8.0f;
    }
    float sf_std = 0.0f;
    if (isLos) {
        switch (scenario) {
            case Scenario::UMa:
                // 3GPP TR 36.777 Table B-3: UMa-AV LOS for h_UT > 22.5m,
                // else Table 7.4.1-1 of TR 38.901 (matches CPU calSfStd)
                if (is_aerial && h_ut > 22.5f) {
                    sf_std = 4.64f * expf(-0.0066f * h_ut);
                } else {
                    sf_std = 4.0f;  // Table 7.4.1-1 UMa LOS
                }
                break;
            case Scenario::UMi:
                // 3GPP TR 36.777 Table B-3: UMi-AV LOS for h_UT > 22.5m
                if (is_aerial && h_ut > 22.5f) {
                    sf_std = fmaxf(5.0f * expf(-0.01f * h_ut), 2.0f);
                } else {
                    sf_std = 4.0f;  // Table 7.4.1-1 UMi LOS
                }
                break;
            case Scenario::RMa: {
                // 3GPP TR 36.777 Table B-3: RMa-AV LOS for h_UT > 10m
                if (is_aerial && h_ut > 10.0f) {
                    sf_std = 4.2f * expf(-0.0046f * h_ut);
                } else {
                    float d_bp = 2 * M_PI * h_bs * h_ut * fc / 3.0e8f;  // fc in Hz, matches CPU calSfStd
                    sf_std = d_2d <= d_bp ? 4.0f : 6.0f;
                }
                break;
            }
            default:
                assert(false && "Unknown scenario");
                break;
        }
    } else {
        switch (scenario) {
            case Scenario::UMa:
                // 3GPP TR 36.777 Table B-3: UMa-AV NLOS for h_UT > 22.5m
                if (is_aerial && h_ut > 22.5f) {
                    sf_std = 6.0f;
                } else {
                    sf_std = optionalPlInd ? 7.8f : 6.0f;  // Table 7.4.1-1 UMa NLOS
                }
                break;
            case Scenario::UMi:
                // 3GPP TR 36.777 Table B-3: UMi-AV NLOS for h_UT > 22.5m
                if (is_aerial && h_ut > 22.5f) {
                    sf_std = 8.0f;
                } else {
                    sf_std = optionalPlInd ? 8.2f : 7.82f;  // Table 7.4.1-1 UMi NLOS
                }
                break;
            case Scenario::RMa:
                // 3GPP TR 36.777 Table B-3: RMa-AV NLOS for h_UT > 10m
                if (is_aerial && h_ut > 10.0f) {
                    sf_std = 6.0f;
                } else {
                    sf_std = 8.0f;
                }
                break;
            default:
                assert(false && "Unknown scenario");
                break;
        }
    }
    return sf_std;
}

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::initializeLargeScaleGpuKernels()
{
    CHECK_CUDAERROR(cudaGetFuncBySymbol(
        &m_calLinkParamFunction, reinterpret_cast<const void*>(calLinkParamKernel)));
}

// Host function to launch the GPU kernel
template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::calLinkParamGPU(bool preserve_wrapped_seam_state)
{
    if (!m_spatialCrn) { throw std::runtime_error("CRN fields must be initialized before link parameters"); }
    validateCrnFloors();
    auto crnView = m_spatialCrn->deviceView();

    // Update data on pre-allocated GPU memory
    CHECK_CURESULT(cuMemcpyHtoDAsync(
        reinterpret_cast<CUdeviceptr>(m_d_cmnLinkParams), &m_cmnLinkParams,
        sizeof(CmnLinkParams), m_strm));
    CHECK_CURESULT(cuStreamSynchronize(m_strm));

    // Launch kernel
    const uint32_t threadsPerBlock = std::min(maxLinkParamThreadsPerBlock, m_topology.nUT);
    const uint32_t numBlocks = (m_topology.nUT + threadsPerBlock - 1) / threadsPerBlock;
    
    dim3 blockDim(threadsPerBlock);
    // Use nSite for link parameter calculation (co-sited sectors share link parameters)
    dim3 gridDim(m_topology.nSite, numBlocks);
    
#ifdef SLS_DEBUG_
    // Debug print kernel launch parameters
    printf("DEBUG: Launching calLinkParamKernel with:\n");
    printf("  Grid: (%d, %d, %d)\n", gridDim.x, gridDim.y, gridDim.z);
    printf("  Block: (%d, %d, %d)\n", blockDim.x, blockDim.y, blockDim.z);
    printf("  nLinks: %u, seed: %u\n", m_topology.nSite * m_topology.nUT, m_randSeed);
#endif

    // Driver launches copy each argument using the kernel parameter's size;
    // keep the host object type identical to calLinkParamKernel's uint8_t.
    if (m_topology.n_sector_per_site > std::numeric_limits<uint8_t>::max()) {
        throw std::overflow_error("n_sector_per_site does not fit the kernel uint8_t parameter");
    }
    uint8_t nSectorPerSite = static_cast<uint8_t>(m_topology.n_sector_per_site);
    bool wrapAroundEnabled =
        m_sysConfig->enable_ue_mobility_wraparound == 1;
    uint32_t wrapAroundTiers =
        wrapAroundEnabled ? m_sysConfig->getNumTiers() : 0;
    float wrapAroundIsd = m_topology.ISD;

    // A topology change invalidates an override indexed by the old link list.
    if (!m_losOverride.empty() && m_losOverride.size() != m_linkParams.size()) {
        std::fprintf(
            stderr,
            "LOS override has %zu entries but the active link list has %zu; disabling it\n",
            m_losOverride.size(), m_linkParams.size());
        clearLosOverride();
    }

    // Upload only when the host override changes. Allocation and copies happen
    // before the kernel launch and use the caller-owned stream.
    if (m_losOverrideDirty) {
        if (!m_losOverride.empty()) {
            if (m_d_losOverride == nullptr ||
                m_losOverrideCapacity != m_linkParams.size()) {
                if (m_d_losOverride != nullptr) {
                    CHECK_CURESULT(cuMemFree(
                        reinterpret_cast<CUdeviceptr>(m_d_losOverride)));
                    m_d_losOverride = nullptr;
                    m_losOverrideCapacity = 0;
                }
                CUdeviceptr losOverrideAllocation{};
                CHECK_CURESULT(cuMemAlloc(
                    &losOverrideAllocation,
                    m_linkParams.size() * sizeof(uint8_t)));
                m_d_losOverride = reinterpret_cast<uint8_t*>(losOverrideAllocation);
                m_losOverrideCapacity = m_linkParams.size();
            }
            CHECK_CURESULT(cuMemcpyHtoDAsync(
                reinterpret_cast<CUdeviceptr>(m_d_losOverride),
                m_losOverride.data(),
                m_linkParams.size() * sizeof(uint8_t),
                m_strm));
        }
        m_losOverrideDirty = false;
    }
    const uint8_t* deviceLosOverride =
        m_losOverride.empty() ? nullptr : m_d_losOverride;

    void* kernelArgs[] = {
        &m_d_cellParams, &m_d_utParams, &m_d_dopplerDisplacement,
        &m_d_losDopplerOrigin, &m_d_utWrappedThisRun,
        &m_d_sysConfig, &m_d_simConfig,
        &m_d_cmnLinkParams, &crnView, &m_randSeed, &m_crnDropIndex,
        &m_topology.nSite, &m_topology.nUT, &nSectorPerSite,
        &wrapAroundTiers, &wrapAroundIsd, &wrapAroundEnabled,
        &m_d_linkParams, &m_updatePLAndPenetrationLoss, &m_updateAllLSPs,
        &m_updateLosState, &preserve_wrapped_seam_state, &m_d_curandStates,
        &deviceLosOverride};
    CHECK_CURESULT(cuLaunchKernel(
        m_calLinkParamFunction,
        gridDim.x, gridDim.y, gridDim.z,
        blockDim.x, blockDim.y, blockDim.z,
        0, m_strm, kernelArgs, nullptr));
    CHECK_CURESULT(cuStreamSynchronize(m_strm));
    
    // Copy results back to host
    CHECK_CURESULT(cuMemcpyDtoHAsync(
        m_linkParams.data(), reinterpret_cast<CUdeviceptr>(m_d_linkParams),
        m_linkParams.size() * sizeof(LinkParams), m_strm));
    CHECK_CURESULT(cuStreamSynchronize(m_strm));
    validateGeneratedLinkParams();
    // Failed validation must retain the pending redraw request.
    m_updateLosState = false;
}

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::generateCRNGPU()
{
    generateCRN();
}

// Explicit template instantiations
template class gpu3gppchan::slsChan<float, float2>;
