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
#include <cmath>
#include <cassert>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm> // For std::min
#include "antenna_config_reader.hpp"

// Path loss calculations
// h_e_state: persistent per-link effective environment height (Table 7.4.1-1 NOTE 1); the
// probabilistic h_E is drawn once per link and reused on every later PL evaluation
// (h_e_state < 1 means "not drawn yet")
inline float calculateUMaLosPathloss(float d_2d, float d_3d, float h_bs, float h_ut, float fc,
                                   std::mt19937& gen, std::uniform_real_distribution<float>& uniformDist,
                                   float& h_e_state) {
    float d_2d_valid = std::max(d_2d, 10.0f);
    float g_d2d = d_2d_valid <= 18.0f ? 0.0f : 5.0f/4.0f * powf(d_2d_valid / 100.0f, 3.0f) * expf(-d_2d_valid / 150.0f);
    float c_d2d_hut = h_ut < 13.0f ? 0.0f : powf((h_ut - 13.0f) / 10.0f, 1.5f) * g_d2d;
    float prob_h_e = 1.0f / (1.0f + c_d2d_hut);
    
    float h_e;
    if (h_e_state >= 1.0f) {
        h_e = h_e_state;  // reuse the per-link draw (NOTE 1: h_E is drawn once per link)
    } else if (uniformDist(gen) <= prob_h_e) {
        h_e = 1.0f;  // With probability 1/(1+C(d2D, hUT))
        h_e_state = h_e;
    } else {
        // Generate from discrete uniform distribution uniform(12,15,...,(hUT-1.5))
        float max_h_e = h_ut - 1.5f;
        int n_steps = static_cast<int>((max_h_e - 12.0f) / 3.0f) + 1;
        int step = static_cast<int>(uniformDist(gen) * n_steps);
        h_e = 12.0f + step * 3.0f;
        h_e_state = h_e;
    }
    
    float d_bp_prime = 4.0f * (h_bs - h_e) * (h_ut - h_e) * fc * 10.0f/ 3.0f;  // fc is in GHz, fc*1e9/3e8 = d_bp_prime
    float pl1 = 28.0f + 22.0f * log10f(d_3d) + 20.0f * log10f(fc);
    float pl2 = 28.0f + 40.0f * log10f(d_3d) + 20.0f * log10f(fc) - 9.0f * log10f(d_bp_prime * d_bp_prime + powf(h_bs - h_ut, 2));
    return (d_2d <= d_bp_prime) ? pl1 : pl2;
}

inline float calculateUMiLosPathloss(float d_2d, float d_3d, float h_bs, float h_ut, float fc) {
    // 3GPP TR 38.901 Table 7.4.1-1 fixes the UMi environment height h_E at 1 m.
    constexpr float h_e = 1.0f;
    const auto d_bp_prime{
        4.0f * (h_bs - h_e) * (h_ut - h_e) * fc * 10.0f / 3.0f};
    float pl1 = 32.4f + 21.0f * log10f(d_3d) + 20.0f * log10f(fc);
    float pl2 = 32.4f + 40.0f * log10f(d_3d) + 20.0f * log10f(fc) - 9.5f * log10f(d_bp_prime * d_bp_prime + powf(h_bs - h_ut, 2));
    return (d_2d <= d_bp_prime) ? pl1 : pl2;
}

inline float calculateRMaLosPathloss(float d_2d, float d_3d, float h_bs, float h_ut, float fc) {
    const float pl = gpu3gppchan::detail::rmaLosPathloss(d_2d, d_3d, h_bs, h_ut, fc);

    return pl;
}

// ============================================================================
// Aerial UE Path Loss Functions (3GPP TR 36.777 Table B-2)
// Height-dependent formulas with applicability ranges
// ============================================================================

// Common term: 20*log10(40*π*fc/3) where fc is in GHz
// = 20*log10(40*π/3) + 20*log10(fc) ≈ 32.44 + 20*log10(fc)
inline float calcFreqTerm(float fc) {
    constexpr float CONST_TERM = 32.44f;  // 20*log10(40*π/3)
    return CONST_TERM + 20.0f * std::log10(fc);
}

// RMa-AV LOS path loss per 3GPP TR 36.777 Table B-2
// h_UT ∈ (10m, 300m], d_2D ≤ 10km:
// PL = max(23.9 - 1.8*log10(h_UT), 20) * log10(d_3D) + 20*log10(40πfc/3)
inline float calculateRMaAvLosPathloss(float d_3d, float h_ut, float fc) {
    // Clamp to TR 36.777 Table B-2 range; replace NaN/non-positive so log10(h_ut) is safe
    h_ut = std::min(std::max((std::isnan(h_ut) || h_ut <= 0.0f) ? 10.001f : h_ut, 10.001f), 300.0f);
    float n = std::max(23.9f - 1.8f * std::log10(h_ut), 20.0f);
    return n * std::log10(d_3d) + calcFreqTerm(fc);
}

// RMa-AV NLOS path loss per 3GPP TR 36.777 Table B-2
// h_UT ∈ (10m, 300m], d_2D ≤ 10km:
// PL = max(PL_RMa-AV-LOS, -12 + (35 - 5.3*log10(h_UT))*log10(d_3D) + 20*log10(40πfc/3))
inline float calculateRMaAvNlosPathloss(float d_3d, float h_ut, float fc) {
    h_ut = std::min(std::max((std::isnan(h_ut) || h_ut <= 0.0f) ? 10.001f : h_ut, 10.001f), 300.0f);
    float pl_los = calculateRMaAvLosPathloss(d_3d, h_ut, fc);
    float n = 35.0f - 5.3f * std::log10(h_ut);
    float pl_nlos = -12.0f + n * std::log10(d_3d) + calcFreqTerm(fc);
    return std::max(pl_los, pl_nlos);
}

// UMa-AV LOS path loss per 3GPP TR 36.777 Table B-2
// h_UT ∈ (22.5m, 300m], d_2D ≤ 4km:
// PL = 28.0 + 22*log10(d_3D) + 20*log10(fc)
inline float calculateUMaAvLosPathloss(float d_3d, float fc) {
    return 28.0f + 22.0f * std::log10(d_3d) + 20.0f * std::log10(fc);
}

// UMa-AV NLOS path loss per 3GPP TR 36.777 Table B-2
// h_UT ∈ (10m, 100m], d_2D ≤ 4km:
// PL = -17.5 + (46 - 7*log10(h_UT))*log10(d_3D) + 20*log10(40πfc/3)
inline float calculateUMaAvNlosPathloss(float d_3d, float h_ut, float fc) {
    h_ut = std::min(std::max((std::isnan(h_ut) || h_ut <= 0.0f) ? 10.001f : h_ut, 10.001f), 100.0f);
    float n = 46.0f - 7.0f * std::log10(h_ut);
    return -17.5f + n * std::log10(d_3d) + calcFreqTerm(fc);
}

// UMi-AV LOS path loss per 3GPP TR 36.777 Table B-2
// h_UT ∈ (22.5m, 300m], d_2D ≤ 4km:
// PL = max{PL', 30.9 + (22.25 - 0.5*log10(h_UT))*log10(d_3D) + 20*log10(fc)}
// where PL' is free space path loss
inline float calculateUMiAvLosPathloss(float d_3d, float h_ut, float fc) {
    h_ut = std::min(std::max((std::isnan(h_ut) || h_ut <= 0.0f) ? 10.001f : h_ut, 10.001f), 300.0f);
    // Free space path loss: PL' = 32.4 + 20*log10(d_3D) + 20*log10(fc)
    float pl_fspl = 32.4f + 20.0f * std::log10(d_3d) + 20.0f * std::log10(fc);
    float n = 22.25f - 0.5f * std::log10(h_ut);
    float pl_av = 30.9f + n * std::log10(d_3d) + 20.0f * std::log10(fc);
    return std::max(pl_fspl, pl_av);
}

// UMi-AV NLOS path loss per 3GPP TR 36.777 Table B-2
// h_UT ∈ (22.5m, 300m], d_2D ≤ 4km:
// PL = max{PL_UMi-AV-LOS, 32.4 + (43.2 - 7.6*log10(h_UT))*log10(d_3D) + 20*log10(fc)}
inline float calculateUMiAvNlosPathloss(float d_3d, float h_ut, float fc) {
    h_ut = std::min(std::max((std::isnan(h_ut) || h_ut <= 0.0f) ? 10.001f : h_ut, 10.001f), 300.0f);
    float pl_los = calculateUMiAvLosPathloss(d_3d, h_ut, fc);
    float n = 43.2f - 7.6f * std::log10(h_ut);
    float pl_nlos = 32.4f + n * std::log10(d_3d) + 20.0f * std::log10(fc);
    return std::max(pl_los, pl_nlos);
}

// Helper functions for LSP calculation
inline void calDist(const CellParam& bs, const UtParam& ut, float& d_2d, float& d_3d, float& d_2d_in, float& d_2d_out, float& d_3d_in, float& d_3d_out) {
    // Calculate total 2D distance
    d_2d = sqrtf(powf(bs.loc.x - ut.loc.x, 2) + powf(bs.loc.y - ut.loc.y, 2));
    
    // Use the pre-calculated indoor distance from UT parameters
    d_2d_in = ut.d_2d_in;
    
    // Calculate outdoor 2D distance
    d_2d_out = d_2d - d_2d_in;
    
    // Calculate vertical distance
    float vertical_dist = bs.loc.z - ut.loc.z;
    
    // Calculate all 3D distances
    d_3d = sqrtf(d_2d * d_2d + vertical_dist * vertical_dist);
    
    // Guard against division by zero when calculating d_3d_in
    if (d_2d > 0.0f) {
        d_3d_in = d_3d * d_2d_in / d_2d;
    } else {
        // When BS and UT are at same (x,y) coordinates, no horizontal indoor distance
        d_3d_in = 0.0f;
    }
    d_3d_out = d_3d - d_3d_in;
}

inline float calLosProb(scenario_t scenario, float d_2d_out, float h_ut, const float force_los_prob[2], uint8_t outdoor_ind, bool is_aerial = false) {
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
            case scenario_t::RMa:
                if (h_ut <= 10.0f) {
                    // h_UT ≤ 10m: Use TR 38.901 RMa P_LOS (terrestrial formula)
                    if (d_2d_out <= 10.0f) {
                        losProb = 1.0f;
                    } else {
                        losProb = std::exp(-(d_2d_out - 10.0f) / 1000.0f);
                    }
                } else if (h_ut <= 40.0f) {
                    // 10m < h_UT ≤ 40m: Use aerial formula
                    d1 = std::max(1350.8f * std::log10(h_ut) - 1602.0f, 18.0f);
                    p1 = std::max(15021.0f * std::log10(h_ut) - 16053.0f, 1000.0f);
                    if (d_2d_out <= d1) {
                        losProb = 1.0f;
                    } else {
                        losProb = (d1 / d_2d_out) + std::exp(-d_2d_out / p1) * (1.0f - d1 / d_2d_out);
                    }
                } else {
                    // h_UT > 40m: 100% LOS
                    losProb = 1.0f;
                }
                break;
            case scenario_t::UMa:
                if (h_ut <= 22.5f) {
                    // h_UT ≤ 22.5m: Use TR 38.901 UMa P_LOS (terrestrial formula)
                    if (d_2d_out <= 18.0f) {
                        losProb = 1.0f;
                    } else {
                        float c_prime = h_ut <= 13.0f ? 0.0f : std::pow((h_ut - 13.0f) / 10.0f, 1.5f);
                        losProb = ((18.0f / d_2d_out) + std::exp(-d_2d_out / 63.0f) * (1.0f - 18.0f / d_2d_out)) *
                                 (1.0f + c_prime * 5.0f / 4.0f * std::pow(d_2d_out / 100.0f, 3.0f) * std::exp(-d_2d_out / 150.0f));
                    }
                } else if (h_ut <= 100.0f) {
                    // 22.5m < h_UT ≤ 100m: Use aerial formula
                    d1 = std::max(460.0f * std::log10(h_ut) - 700.0f, 18.0f);
                    p1 = 4300.0f * std::log10(h_ut) - 3800.0f;
                    if (d_2d_out <= d1) {
                        losProb = 1.0f;
                    } else {
                        losProb = (d1 / d_2d_out) + std::exp(-d_2d_out / p1) * (1.0f - d1 / d_2d_out);
                    }
                } else {
                    // h_UT > 100m: 100% LOS
                    losProb = 1.0f;
                }
                break;
            case scenario_t::UMi:
                if (h_ut <= 22.5f) {
                    // h_UT ≤ 22.5m: Use TR 38.901 UMi P_LOS (terrestrial formula)
                    if (d_2d_out <= 18.0f) {
                        losProb = 1.0f;
                    } else {
                        losProb = (18.0f / d_2d_out) + std::exp(-d_2d_out / 36.0f) * (1.0f - 18.0f / d_2d_out);
                    }
                } else {
                    // 22.5m < h_UT ≤ 300m: Use aerial formula
                    d1 = std::max(294.05f * std::log10(h_ut) - 432.94f, 18.0f);
                    p1 = 233.98f * std::log10(h_ut) - 0.95f;
                    if (d_2d_out <= d1) {
                        losProb = 1.0f;
                    } else {
                        losProb = (d1 / d_2d_out) + std::exp(-d_2d_out / p1) * (1.0f - d1 / d_2d_out);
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
            case scenario_t::UMa:

                if (d_2d_out <= 18.0f) {
                    losProb = 1.0f;
                } else {
                    float c_prime = h_ut <= 13.0f ? 0.0f : std::pow((h_ut - 13.0f) / 10.0f, 1.5f);
                    losProb = ((18.0f / d_2d_out) + std::exp(-d_2d_out / 63.0f) * (1.0f - 18.0f / d_2d_out)) *
                             (1.0f + c_prime * 5.0f / 4.0f * std::pow(d_2d_out / 100.0f, 3.0f) * std::exp(-d_2d_out / 150.0f));
                }
                break;
            case scenario_t::UMi:
                if (d_2d_out <= 18.0f) {
                    losProb = 1.0f;
                } else {
                    losProb = (18.0f / d_2d_out) + std::exp(-d_2d_out / 36.0f) * (1.0f - 18.0f / d_2d_out);
                }
                break;
            case scenario_t::RMa:
                if (d_2d_out <= 10.0f) {
                    losProb = 1.0f;
                } else {
                    losProb = std::exp(-(d_2d_out - 10.0f) / 1000.0f);
                }
                break;
            default:
                assert(false && "Unknown scenario");
                break;
        }
    }
    return losProb;
}


// NOTE: sigma_SF now follows Table 7.4.1-1 exactly. Earlier builds used 7 dB for every
// sub-6 GHz UMa/UMi link (LOS and NLOS), so SF statistics change when re-running
// existing sub-6 GHz configs.
template <typename Tscalar, typename Tcomplex>
float gpu3gppchan::slsChan<Tscalar, Tcomplex>::calSfStd(scenario_t scenario, bool isLos, float fc, bool optionalPlInd, float d_2d, float h_bs, float h_ut,
                        bool is_aerial, bool isIndoor) {
    // O2I links use the sigma_SF of the O2I column (Table 7.5-6 / Table 7.4.3-2,-3): 7 dB for
    // UMa/UMi regardless of the outdoor-segment LOS state (RMa keeps 8 dB). O2I takes
    // precedence over the aerial branch below; the two cannot co-occur (aerial UTs are
    // outdoor by construction).
    assert(!(isIndoor && is_aerial));
    if (isIndoor && (scenario == scenario_t::UMa || scenario == scenario_t::UMi)) {
        return 7.0f;
    }
    if (isIndoor && scenario == scenario_t::RMa) {
        return 8.0f;
    }
    float sf_std = 0.0f;
    if (isLos) {
        switch (scenario) {
            case scenario_t::RMa: {
                // 3GPP TR 36.777 Table B-3: RMa-AV LOS
                // h_UT > 10m: σ_SF = 4.2 * exp(-0.0046 * h_UT)
                // h_UT ≤ 10m: According to Table 7.4.1-1 of TR 38.901
                if (is_aerial && h_ut > 10.0f) {
                    sf_std = 4.2f * expf(-0.0046f * h_ut);
                } else {
                    float d_bp = 2 * M_PI * h_bs * h_ut * fc / 3.0e8f;
                    sf_std = d_2d <= d_bp ? 4.0f : 6.0f;
                }
                break;
            }
            case scenario_t::UMa:
                // 3GPP TR 36.777 Table B-3: UMa-AV LOS
                // h_UT > 22.5m: σ_SF = 4.64 * exp(-0.0066 * h_UT)
                // h_UT ≤ 22.5m: According to Table 7.4.1-1 of TR 38.901
                if (is_aerial && h_ut > 22.5f) {
                    sf_std = 4.64f * expf(-0.0066f * h_ut);
                } else {
                    sf_std = 4.0f;  // Table 7.4.1-1 UMa LOS
                }
                break;
            case scenario_t::UMi:
                // 3GPP TR 36.777 Table B-3: UMi-AV LOS
                // h_UT > 22.5m: σ_SF = max(5 * exp(-0.01 * h_UT), 2)
                // h_UT ≤ 22.5m: According to Table 7.4.1-1 of TR 38.901
                if (is_aerial && h_ut > 22.5f) {
                    sf_std = fmaxf(5.0f * expf(-0.01f * h_ut), 2.0f);
                } else {
                    sf_std = 4.0f;  // Table 7.4.1-1 UMi LOS
                }
                break;
            default:
                assert(false && "Unknown scenario");
                break;
        }
    } else {
        switch (scenario) {
            case scenario_t::RMa:
                // 3GPP TR 36.777 Table B-3: RMa-AV NLOS
                // h_UT > 10m: σ_SF = 6
                // h_UT ≤ 10m: According to Table 7.4.1-1 of TR 38.901 (σ_SF = 8)
                if (is_aerial && h_ut > 10.0f) {
                    sf_std = 6.0f;
                } else {
                    sf_std = 8.0f;
                }
                break;
            case scenario_t::UMa:
                // 3GPP TR 36.777 Table B-3: UMa-AV NLOS
                // h_UT > 22.5m: σ_SF = 6
                // h_UT ≤ 22.5m: According to Table 7.4.1-1 of TR 38.901
                if (is_aerial && h_ut > 22.5f) {
                    sf_std = 6.0f;
                } else {
                    sf_std = optionalPlInd ? 7.8f : 6.0f;  // Table 7.4.1-1 UMa NLOS
                }
                break;
            case scenario_t::UMi:
                // 3GPP TR 36.777 Table B-3: UMi-AV NLOS
                // h_UT > 22.5m: σ_SF = 8
                // h_UT ≤ 22.5m: According to Table 7.4.1-1 of TR 38.901
                if (is_aerial && h_ut > 22.5f) {
                    sf_std = 8.0f;
                } else {
                    sf_std = optionalPlInd ? 8.2f : 7.82f;  // Table 7.4.1-1 UMi NLOS
                }
                break;
            default:
                assert(false && "Unknown scenario");
                break;
        }
    }
    return sf_std;
}

namespace gpu3gppchan::detail {

// TR 38.901 clause 7.4.3.1, below Table 7.4.3-2: RMa uses only low-loss
// buildings. Reject mixed/high-loss settings even when every UT is outdoors.
void validateO2iBuildingPenetrationLoss(Scenario scenario,
    std::uint8_t o2iBuildingPenetrLossInd, float fc)
{
    if (o2iBuildingPenetrLossInd > LEGACY_O2I_BUILDING_PENETR_LOSS_IND) {
        throw std::invalid_argument(
            "o2i_building_penetr_loss_ind must be in the range [0, 4]");
    }

    if (o2iBuildingPenetrLossInd == LEGACY_O2I_BUILDING_PENETR_LOSS_IND &&
        (fc >= LEGACY_O2I_MAX_FREQUENCY_HZ ||
         (scenario != scenario_t::UMa && scenario != scenario_t::UMi))) {
        throw std::invalid_argument(
            "o2i_building_penetr_loss_ind=4 (legacy Table 7.4.3-3) is valid only for UMa/UMi below 6 GHz");
    }

    if (scenario == Scenario::RMa &&
        (o2iBuildingPenetrLossInd == 2 || o2iBuildingPenetrLossInd == 3)) {
        throw std::invalid_argument(
            "o2i_building_penetr_loss_ind=" + std::to_string(o2iBuildingPenetrLossInd) +
            " is not supported for RMa: 2 (mixed low/high-loss) and 3 (high-loss) are rejected; "
            "use 0 (disabled) or 1 (low-loss) per TR 38.901 clause 7.4.3.1");
    }
}

} // namespace gpu3gppchan::detail

float calPenetrLos(scenario_t scenario, bool outdoor_ind, float fc, float d_2d_in,
                   float d_2d_in_o2i,
                   std::uint8_t o2iBuildingPenetrLossInd, std::uint8_t o2iCarPenetrLossInd,
                   std::mt19937& gen,
                   std::uniform_real_distribution<float>& uniformDist,
                   std::normal_distribution<float>& normalDist) {
    float pl_pen = 0.0f;
    float L_glass, L_concreate, L_IRRglass;
    float pl_tw;

    gpu3gppchan::detail::validateO2iBuildingPenetrationLoss(
        scenario, o2iBuildingPenetrLossInd, fc);

    // building penetration loss
    if (!outdoor_ind) {
        switch (scenario) {
            case scenario_t::UMa:
            case scenario_t::UMi: {
                // Building penetration loss according to 7.4.3.1
                if (o2iBuildingPenetrLossInd == LEGACY_O2I_BUILDING_PENETR_LOSS_IND) {
                    if (!std::isfinite(d_2d_in_o2i) || d_2d_in_o2i < 0.0f ||
                        d_2d_in_o2i > LEGACY_O2I_MAX_INDOOR_DISTANCE_M) {
                        throw std::invalid_argument(
                            "d_2d_in_o2i must be in [0, 25] m for legacy O2I penetration loss");
                    }
                    // Backward-compatible TR 36.873 model (Table 7.4.3-3).
                    {
                        float pl_tw = 20.0f;
                        float pl_in = 0.5f * d_2d_in_o2i;
                        pl_pen = pl_tw + pl_in;  // sigma_p = 0, no need to generate additional random variable
                    }
                } else {
                    // Use Table 7.4.3-2 for indicators 0-3 at every supported frequency.
                    switch (o2iBuildingPenetrLossInd) {
                        case 0:  // No penetration loss
                            pl_pen = 0.0f;
                            break;
                        case 1:  // Low-loss building
                            L_glass = 2.0f + 0.2f * fc / 1e9f;
                            L_concreate = 5.0f + 4.0f * fc / 1e9f;
                            pl_tw = 5.0f - 10.0f * std::log10(0.3f * std::pow(10.0f, -0.1f * L_glass) + 0.7f * std::pow(10.0f, -0.1f * L_concreate));
                            pl_pen = pl_tw + 0.5f * d_2d_in + normalDist(gen) * 4.4f;
                            break;
                        case 2:  // 50% low-loss, 50% high-loss building
                            if (uniformDist(gen) < 0.5f) {
                                // Low-loss building
                                L_glass = 2.0f + 0.2f * fc / 1e9f;
                                L_concreate = 5.0f + 4.0f * fc / 1e9f;
                                pl_tw = 5.0f - 10.0f * std::log10(0.3f * std::pow(10.0f, -0.1f * L_glass) + 0.7f * std::pow(10.0f, -0.1f * L_concreate));
                                pl_pen = pl_tw + 0.5f * d_2d_in + normalDist(gen) * 4.4f;
                            } else {
                                // High-loss building
#ifdef SLS_38901_REL18_PARAM
                                L_IRRglass = 23.0f + 0.3f * fc / 1e9f;   // Table 7.4.3-1 (Rel-18)
#else
                                L_IRRglass = 25.4f + 0.11f * fc / 1e9f;  // Table 7.4.3-1 (Rel-19, NOTE 2)
#endif
                                L_concreate = 5.0f + 4.0f * fc / 1e9f;    
                                pl_tw = 5.0f - 10.0f * std::log10(0.7f * std::pow(10.0f, -0.1f * L_IRRglass) + 0.3f * std::pow(10.0f, -0.1f * L_concreate));
                                pl_pen = pl_tw + 0.5f * d_2d_in + normalDist(gen) * 6.5f;
                            }
                            break;
                        case 3:  // 100% high-loss building
#ifdef SLS_38901_REL18_PARAM
                            L_IRRglass = 23.0f + 0.3f * fc / 1e9f;   // Table 7.4.3-1 (Rel-18)
#else
                            L_IRRglass = 25.4f + 0.11f * fc / 1e9f;  // Table 7.4.3-1 (Rel-19, NOTE 2)
#endif
                            L_concreate = 5.0f + 4.0f * fc / 1e9f;    
                            pl_tw = 5.0f - 10.0f * std::log10(0.7f * std::pow(10.0f, -0.1f * L_IRRglass) + 0.3f * std::pow(10.0f, -0.1f * L_concreate));
                            pl_pen = pl_tw + 0.5f * d_2d_in + normalDist(gen) * 6.5f;
                            break;
                        default:
                            assert(false && "Unknown penetration loss index for UMa/UMi");
                            break;
                    }
                }
                break;
            }
            case scenario_t::RMa: {
                // RMa buildings use only Table 7.4.3-2 low-loss penetration.
                switch (o2iBuildingPenetrLossInd) {
                    case 0:  // No penetration loss
                        pl_pen = 0.0f;
                        break;
                    case 1:  // Low-loss building
                        L_glass = 2.0f + 0.2f * fc / 1e9f;
                        L_concreate = 5.0f + 4.0f * fc / 1e9f;
                        pl_tw = 5.0f - 10.0f * std::log10(0.3f * std::pow(10.0f, -0.1f * L_glass) + 0.7f * std::pow(10.0f, -0.1f * L_concreate));
                        pl_pen = pl_tw + 0.5f * d_2d_in + normalDist(gen) * 4.4f;
                        break;
                    default:
                        throw std::invalid_argument("RMa building penetration setting must be 0 or 1");
                }
                break;
            }
            default:
                assert(false && "Unknown scenario");
                break;
        }
    }
    else if (scenario == scenario_t::RMa) {
        switch (o2iCarPenetrLossInd) {
            case 0:
                pl_pen = 0.0f;
                break;
            case 1:  // basic car penetration loss
                pl_pen = normalDist(gen) * 5.0f + 9.0f;

                break;
            case 2:  // 50% basic, 50% metallized car penetration loss
                if (uniformDist(gen) < 0.5f) {
                    // Basic car penetration loss
                    pl_pen = normalDist(gen) * 5.0f + 9.0f;
                } else {
                    // Metallized car window penetration loss
                    pl_pen = normalDist(gen) * 5.0f + 20.0f;
                }

                break;
            case 3:  // 100% metallized car window penetration loss
                pl_pen = normalDist(gen) * 5.0f + 20.0f;

                break;
            default:
                assert(false && "Unknown penetration loss index for RMa");
                break;
        }
    }
    
    return pl_pen;
}

// Also called from sls_chan_isac.cpp via a forward declaration -- needs external
// linkage, so must NOT be inline
float calPL(scenario_t scenario, bool isLos, float d_2d, float d_3d, float h_bs, float h_ut, float fc, 
                  bool optionalPlInd, std::mt19937& gen, std::uniform_real_distribution<float>& uniformDist,
                  float& h_e_state, bool is_aerial = false) {
    float pl = 0.0f;
    
    // ========================================================================
    // 3GPP TR 36.777 Table B-2: Height-dependent path loss for aerial UEs
    // Falls back to TR 38.901 for low heights (terrestrial-like behavior)
    // ========================================================================
    
    if (isLos) {
        switch (scenario) {
            case scenario_t::RMa:
                // RMa-AV LOS: h_UT ≤ 10m → terrestrial; h_UT > 10m → aerial
                if (is_aerial && h_ut > 10.0f) {
                    pl = calculateRMaAvLosPathloss(d_3d, h_ut, fc);
                } else {
                    pl = calculateRMaLosPathloss(d_2d, d_3d, h_bs, h_ut, fc);
                }
                break;
            case scenario_t::UMa:
                // UMa-AV LOS: h_UT ≤ 22.5m → terrestrial; h_UT > 22.5m → aerial
                if (is_aerial && h_ut > 22.5f) {
                    pl = calculateUMaAvLosPathloss(d_3d, fc);
                } else {
                    pl = calculateUMaLosPathloss(d_2d, d_3d, h_bs, h_ut, fc, gen, uniformDist, h_e_state);
                }
                break;
            case scenario_t::UMi:
                // UMi-AV LOS: h_UT ≤ 22.5m → terrestrial; h_UT > 22.5m → aerial
                if (is_aerial && h_ut > 22.5f) {
                    pl = calculateUMiAvLosPathloss(d_3d, h_ut, fc);
                } else {
                    pl = calculateUMiLosPathloss(d_2d, d_3d, h_bs, h_ut, fc);
                }
                break;
            default:
                assert(false && "Unknown scenario");
                break;
        }
    } else {
        // Table 7.4.1-1 defines the Optional NLOS model only for UMa/UMi/InH; RMa always
        // uses the standard max(PL_LOS, PL'_NLOS) even when optional_pl_ind is set
        if (optionalPlInd && scenario != scenario_t::RMa) {
            // Optional NLOS formulas (simplified, not height-dependent)
            switch (scenario) {
                case scenario_t::UMa:
                    pl = 32.4f + 20.0f * std::log10(fc) + 30.0f * std::log10(d_3d);
                    break;
                case scenario_t::UMi:
                    pl = 32.4f + 20.0f * std::log10(fc) + 31.9f * std::log10(d_3d);
                    break;
                default:
                    assert(false && "Unknown scenario");
                    break;
            }
        } else {
            // NLOS path loss per TR 36.777 Table B-2 (aerial) or TR 38.901 (terrestrial)
            switch (scenario) {
                case scenario_t::RMa: {
                    // RMa-AV NLOS: h_UT ≤ 10m → terrestrial; h_UT > 10m → aerial
                    if (is_aerial && h_ut > 10.0f) {
                        pl = calculateRMaAvNlosPathloss(d_3d, h_ut, fc);
                    } else {
                        float los_pl = calculateRMaLosPathloss(d_2d, d_3d, h_bs, h_ut, fc);
                        constexpr float W = 20.0f;
                        constexpr float h = 5.0f;
                        float nlos_pl = 161.04f - 7.1f * std::log10(W) + 7.5f * std::log10(h) - 
                                      (24.37f - 3.7f * std::pow(h/h_bs, 2)) * std::log10(h_bs) + 
                                      (43.42f - 3.1f * std::log10(h_bs)) * (std::log10(d_3d) - 3.0f) + 
                                      20.0f * std::log10(fc) - (3.2f * std::pow(std::log10(11.75f * h_ut), 2) - 4.97f);
                        pl = std::max(los_pl, nlos_pl);
                    }
                    break;
                }
                case scenario_t::UMa: {
                    // UMa-AV NLOS: h_UT <= 22.5m -> terrestrial; h_UT > 22.5m -> aerial (clamped to 100m)
                    if (is_aerial && h_ut > 22.5f) {
                        pl = calculateUMaAvNlosPathloss(d_3d, std::min(h_ut, 100.0f), fc);
                    } else {
                        float los_pl = calculateUMaLosPathloss(d_2d, d_3d, h_bs, h_ut, fc, gen, uniformDist, h_e_state);
                        pl = std::max(los_pl, 13.54f + 39.08f * std::log10(d_3d) + 20.0f * std::log10(fc) - 0.6f * (h_ut - 1.5f));
                    }
                    break;
                }
                case scenario_t::UMi: {
                    // UMi-AV NLOS: h_UT ≤ 22.5m → terrestrial; h_UT > 22.5m → aerial
                    if (is_aerial && h_ut > 22.5f) {
                        pl = calculateUMiAvNlosPathloss(d_3d, h_ut, fc);
                    } else {
                        float los_pl = calculateUMiLosPathloss(d_2d, d_3d, h_bs, h_ut, fc);
                        pl = std::max(los_pl, 35.3f * std::log10(d_3d) + 22.4f + 21.3f * std::log10(fc) - 0.3f * (h_ut - 1.5f));
                    }
                    break;
                }
                default:
                    assert(false && "Unknown scenario");
                    break;
            }
        }
    }
    return pl;
}

inline void calLosAngle(const CellParam& bs, const UtParam& ut, float d_3d, 
                       float& phi_los_aod, float& phi_los_aoa, 
                       float& theta_los_zod, float& theta_los_zoa) {
    // Calculate the vector from BS to UT in the horizontal plane
    float site2ut_x = ut.loc.x - bs.loc.x;
    float site2ut_y = ut.loc.y - bs.loc.y;
    
    // Calculate LOS AOD and AOA (azimuth angles)
    phi_los_aod = atan2(site2ut_y, site2ut_x) * 180.0f / M_PI;  // Convert to degrees
    phi_los_aoa = phi_los_aod + 180.0f;  // AOA is opposite to AOD
    
    // Normalize angles to [-180, 180] range
    if (phi_los_aoa > 180.0f) {
        phi_los_aoa -= 360.0f;
    }
    
    // Calculate LOS ZOD and ZOA (zenith angles)
    float h_diff = bs.loc.z - ut.loc.z;
    theta_los_zod = (M_PI - acos(h_diff / d_3d)) * 180.0f / M_PI;  // Convert to degrees
    theta_los_zoa = 180.0f - theta_los_zod;  // ZOA is complementary to ZOD
}

/**
 * Get scaling factor for AOA/AOD generation based on number of clusters (Table 7.5-2)
 * 
 * @param[in] nCluster Number of clusters
 * @return Scaling factor C_phi^NLOS, or 1.0f if cluster count not in table
 */
inline float getScalingFactorAoaAod(const uint16_t nCluster) {
    for (int i = 0; i < N_SCALING_FACTORS_AOA_AOD; i++) {
        if (CLUSTER_COUNTS_AOA_AOD[i] == nCluster) {
            return SCALING_FACTORS_AOA_AOD[i];
        }
    }
    // If not found in table, throw an error
    throw std::runtime_error("Cluster count not found in table for AOA/AOD scaling");
}

/**
 * Get scaling factor for ZOA/ZOD generation based on number of clusters (Table 7.5-4)
 * 
 * @param[in] nCluster Number of clusters
 * @return Scaling factor C_theta^NLOS, or 1.0f if cluster count not in table
 */
inline float getScalingFactorZoaZod(const uint16_t nCluster) {
    for (int i = 0; i < N_SCALING_FACTORS_ZOA_ZOD; i++) {
        if (CLUSTER_COUNTS_ZOA_ZOD[i] == nCluster) {
            return SCALING_FACTORS_ZOA_ZOD[i];
        }
    }
    // If not found in table, throw an error
    throw std::runtime_error("Cluster count not found in table for ZOA/ZOD scaling");
}

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::calCmnLinkParams()
{
    // Initialize common link parameters based on scenario
    if (m_simConfig->center_freq_hz <= 0.0f) {
        throw std::invalid_argument("center_freq_hz must be positive");
    }
    float fc = m_simConfig->center_freq_hz;
    float lgfc = std::log10(fc / 1e9);
    float lg1fc = std::log10(1.0f + fc / 1e9);

    switch (m_sysConfig->scenario) {
        case scenario_t::UMa:
            // Note 6: fc < 6 GHz, fc = 6 GHz
            if (fc < 6e9) {
                fc = 6e9;
            }
            lgfc = std::log10(fc / 1e9);
            lg1fc = std::log10(1.0f + fc / 1e9);
            // Table 7.5-6 parameters
            // The DS/ASD/ASA/ZSA marginals and c_ASD below were updated by the Rel-19 study
            // on channel modelling enhancements for 7-24 GHz (Table 7.5-6 NOTE 8). Default is
            // TR 38.901 V19; define SLS_38901_REL18_PARAM to reproduce the Rel-18
            // values used by pre-Rel-19 calibration references.
            m_cmnLinkParams.mu_lgDS[2] = -6.62f; // O2I
            m_cmnLinkParams.sigma_lgDS[2] = 0.32f;
            m_cmnLinkParams.sigma_lgDS[0] = 0.39f;
#ifdef SLS_38901_REL18_PARAM
            m_cmnLinkParams.mu_lgDS[1] = -6.955f - 0.0963f * lgfc;  // LOS
            m_cmnLinkParams.mu_lgDS[0] = -6.28f - 0.204f * lgfc;    // NLOS
            m_cmnLinkParams.sigma_lgDS[1] = 0.66f;
#else
            m_cmnLinkParams.mu_lgDS[1] = -7.067f - 0.0794f * lgfc;  // LOS
            m_cmnLinkParams.mu_lgDS[0] = -6.47f - 0.134f * lgfc;    // NLOS
            m_cmnLinkParams.sigma_lgDS[1] = 0.57f + 0.026f * lgfc;
#endif

#ifdef SLS_38901_REL18_PARAM
            m_cmnLinkParams.mu_lgASD[2] = 1.25f;
            m_cmnLinkParams.mu_lgASD[1] = 1.06f + 0.1114f * lgfc;
            m_cmnLinkParams.mu_lgASD[0] = 1.5f - 0.1144f * lgfc;
            m_cmnLinkParams.sigma_lgASD[2] = 0.42f;
            m_cmnLinkParams.sigma_lgASD[1] = 0.28f;
            m_cmnLinkParams.sigma_lgASD[0] = 0.28f;
#else
            m_cmnLinkParams.mu_lgASD[2] = 0.58f;
            m_cmnLinkParams.mu_lgASD[1] = 0.92f;
            m_cmnLinkParams.mu_lgASD[0] = 1.09f;
            m_cmnLinkParams.sigma_lgASD[2] = 0.7f;
            m_cmnLinkParams.sigma_lgASD[1] = 0.31f;
            m_cmnLinkParams.sigma_lgASD[0] = 0.44f;
#endif

            m_cmnLinkParams.mu_lgASA[2] = 1.76f;
            m_cmnLinkParams.sigma_lgASA[2] = 0.16f;
#ifdef SLS_38901_REL18_PARAM
            m_cmnLinkParams.mu_lgASA[1] = 1.81f;
            m_cmnLinkParams.mu_lgASA[0] = 2.08f - 0.27f * lgfc;
            m_cmnLinkParams.sigma_lgASA[1] = 0.2f;
            m_cmnLinkParams.sigma_lgASA[0] = 0.11f;
#else
            m_cmnLinkParams.mu_lgASA[1] = 1.76f;
            m_cmnLinkParams.mu_lgASA[0] = 2.04f - 0.25f * lgfc;
            m_cmnLinkParams.sigma_lgASA[1] = 0.19f;
            m_cmnLinkParams.sigma_lgASA[0] = 0.17f - 0.03f * lgfc;
#endif

            m_cmnLinkParams.mu_lgZSA[2] = 1.01f;
            m_cmnLinkParams.sigma_lgZSA[2] = 0.43f;
#ifdef SLS_38901_REL18_PARAM
            m_cmnLinkParams.mu_lgZSA[1] = 0.95f;
            m_cmnLinkParams.mu_lgZSA[0] = 1.512f - 0.3236f * lgfc;
            m_cmnLinkParams.sigma_lgZSA[1] = 0.16f;
            m_cmnLinkParams.sigma_lgZSA[0] = 0.16f;
#else
            m_cmnLinkParams.mu_lgZSA[1] = 0.96f;
            m_cmnLinkParams.mu_lgZSA[0] = 1.445f - 0.2856f * lgfc;
            m_cmnLinkParams.sigma_lgZSA[1] = 0.15f;
            m_cmnLinkParams.sigma_lgZSA[0] = 0.17f;
#endif
            
            m_cmnLinkParams.mu_K[2] = 0.0f;
            m_cmnLinkParams.mu_K[1] = 9.0f;
            m_cmnLinkParams.mu_K[0] = 0.0f;
            m_cmnLinkParams.sigma_K[2] = 0.0f;
            m_cmnLinkParams.sigma_K[1] = 3.5f;
            m_cmnLinkParams.sigma_K[0] = 0.0f;
            
            m_cmnLinkParams.r_tao[2] = 2.2f;
            m_cmnLinkParams.r_tao[1] = 2.5f;
            m_cmnLinkParams.r_tao[0] = 2.3f;
            
            m_cmnLinkParams.mu_XPR[2] = 9.0f;
            m_cmnLinkParams.mu_XPR[1] = 8.0f;
            m_cmnLinkParams.mu_XPR[0] = 7.0f;
            m_cmnLinkParams.sigma_XPR[2] = 5.0f;
            m_cmnLinkParams.sigma_XPR[1] = 4.0f;
            m_cmnLinkParams.sigma_XPR[0] = 3.0f;
            
            m_cmnLinkParams.nCluster[2] = 12;
            m_cmnLinkParams.nCluster[1] = 12;
            m_cmnLinkParams.nCluster[0] = SLS_UMA_NLOS_CLUSTER_COUNT;
            m_cmnLinkParams.nRayPerCluster[2] = 20;
            m_cmnLinkParams.nRayPerCluster[1] = 20;
            m_cmnLinkParams.nRayPerCluster[0] = 20;
            
            m_cmnLinkParams.C_DS[2] = 11.0f;
            m_cmnLinkParams.C_DS[1] = std::max(0.25f, 6.5622f - 3.4084f * lgfc);
            m_cmnLinkParams.C_DS[0] = std::max(0.25f, 6.5622f - 3.4084f * lgfc);
#ifdef SLS_38901_REL18_PARAM
            m_cmnLinkParams.C_ASD[2] = 5.0f;
            m_cmnLinkParams.C_ASD[1] = 5.0f;
            m_cmnLinkParams.C_ASD[0] = 2.0f;
#else
            m_cmnLinkParams.C_ASD[2] = 1.8f;
            m_cmnLinkParams.C_ASD[1] = 3.58f;
            m_cmnLinkParams.C_ASD[0] = 1.8f;
#endif
            m_cmnLinkParams.C_ASA[2] = 8.0f;
            m_cmnLinkParams.C_ASA[1] = 11.0f;
            m_cmnLinkParams.C_ASA[0] = 15.0f;
            m_cmnLinkParams.C_ZSA[2] = 3.0f;
            m_cmnLinkParams.C_ZSA[1] = 7.0f;
            m_cmnLinkParams.C_ZSA[0] = 7.0f;
            m_cmnLinkParams.xi[2] = 4.0f;
            m_cmnLinkParams.xi[1] = 3.0f;
            m_cmnLinkParams.xi[0] = 3.0f;

            break;
            
        case scenario_t::UMi:
            // Note 7: fc < 2 GHz, fc = 2 GHz
            if (fc < 2e9) {
                fc = 2e9;
            }
            lgfc = std::log10(fc / 1e9);
            lg1fc = std::log10(1.0f + fc / 1e9);
            // Table 7.5-6 parameters for UMi
            // DS/ASD/ASA/ZSA marginals below were updated by the Rel-19 7-24 GHz study
            // (Table 7.5-6 NOTE 8). Default is TR 38.901 V19; define
            // SLS_38901_REL18_PARAM for the Rel-18 calibration values.
            m_cmnLinkParams.mu_lgDS[2] = -6.62f; // O2I
            m_cmnLinkParams.sigma_lgDS[2] = 0.32f;
#ifdef SLS_38901_REL18_PARAM
            m_cmnLinkParams.mu_lgDS[1] = -7.14f - 0.24f * lg1fc;  // LOS
            m_cmnLinkParams.mu_lgDS[0] = -6.83f - 0.24f * lg1fc;  // NLOS
            m_cmnLinkParams.sigma_lgDS[1] = 0.38f;
            m_cmnLinkParams.sigma_lgDS[0] = 0.28f + 0.16f * lg1fc;
#else
            m_cmnLinkParams.mu_lgDS[1] = -7.28f - 0.18f * lg1fc;  // LOS
            m_cmnLinkParams.mu_lgDS[0] = -6.87f - 0.22f * lg1fc;  // NLOS
            m_cmnLinkParams.sigma_lgDS[1] = 0.39f;
            m_cmnLinkParams.sigma_lgDS[0] = 0.22f + 0.19f * lg1fc;
#endif

            m_cmnLinkParams.mu_lgASD[2] = 1.25f;
            m_cmnLinkParams.mu_lgASD[1] = 1.21f - 0.05f * lg1fc;  // unchanged in Rel-19 (NOTE 9)
            m_cmnLinkParams.sigma_lgASD[2] = 0.42f;
#ifdef SLS_38901_REL18_PARAM
            m_cmnLinkParams.mu_lgASD[0] = 1.53f - 0.23f * lg1fc;
            m_cmnLinkParams.sigma_lgASD[1] = 0.41f;
            m_cmnLinkParams.sigma_lgASD[0] = 0.33f + 0.11f * lg1fc;
#else
            m_cmnLinkParams.mu_lgASD[0] = 1.54f - 0.24f * lg1fc;
            m_cmnLinkParams.sigma_lgASD[1] = 0.29f + 0.08f * lg1fc;
            m_cmnLinkParams.sigma_lgASD[0] = 0.33f + 0.10f * lg1fc;
#endif

            m_cmnLinkParams.mu_lgASA[2] = 1.76f;
            m_cmnLinkParams.sigma_lgASA[2] = 0.16f;
#ifdef SLS_38901_REL18_PARAM
            m_cmnLinkParams.mu_lgASA[1] = 1.73f - 0.08f * lg1fc;
            m_cmnLinkParams.mu_lgASA[0] = 1.81f - 0.08f * lg1fc;
            m_cmnLinkParams.sigma_lgASA[1] = 0.28f + 0.014f * lg1fc;
            m_cmnLinkParams.sigma_lgASA[0] = 0.3f + 0.05f * lg1fc;
#else
            m_cmnLinkParams.mu_lgASA[1] = 1.66f - 0.07f * lg1fc;
            m_cmnLinkParams.mu_lgASA[0] = 1.76f - 0.07f * lg1fc;
            m_cmnLinkParams.sigma_lgASA[1] = 0.26f + 0.021f * lg1fc;
            m_cmnLinkParams.sigma_lgASA[0] = 0.27f + 0.05f * lg1fc;
#endif

            m_cmnLinkParams.mu_lgZSA[2] = 1.01f;
            m_cmnLinkParams.sigma_lgZSA[2] = 0.43f;
#ifdef SLS_38901_REL18_PARAM
            m_cmnLinkParams.mu_lgZSA[1] = 0.73f - 0.1f * lg1fc;
            m_cmnLinkParams.mu_lgZSA[0] = 0.92f - 0.04f * lg1fc;
            m_cmnLinkParams.sigma_lgZSA[1] = 0.34f - 0.04f * lg1fc;
            m_cmnLinkParams.sigma_lgZSA[0] = 0.41f - 0.07f * lg1fc;
#else
            m_cmnLinkParams.mu_lgZSA[1] = 0.81f - 0.11f * lg1fc;
            m_cmnLinkParams.mu_lgZSA[0] = 0.92f - 0.03f * lg1fc;
            m_cmnLinkParams.sigma_lgZSA[1] = 0.29f - 0.03f * lg1fc;
            m_cmnLinkParams.sigma_lgZSA[0] = 0.35f - 0.05f * lg1fc;
#endif
            
            m_cmnLinkParams.mu_K[2] = 0.0f;
            m_cmnLinkParams.mu_K[1] = 9.0f;
            m_cmnLinkParams.mu_K[0] = 0.0f;
            m_cmnLinkParams.sigma_K[2] = 0.0f;
            m_cmnLinkParams.sigma_K[1] = 5.0f;
            m_cmnLinkParams.sigma_K[0] = 0.0f;
            
            m_cmnLinkParams.r_tao[2] = 2.2f;
            m_cmnLinkParams.r_tao[1] = 3.0f;
            m_cmnLinkParams.r_tao[0] = 2.1f;
            
            m_cmnLinkParams.mu_XPR[2] = 9.0f;
            m_cmnLinkParams.mu_XPR[1] = 9.0f;
            m_cmnLinkParams.mu_XPR[0] = 8.0f;
            m_cmnLinkParams.sigma_XPR[2] = 5.0f;
            m_cmnLinkParams.sigma_XPR[1] = 3.0f;
            m_cmnLinkParams.sigma_XPR[0] = 3.0f;
            
            m_cmnLinkParams.nCluster[2] = 12;
            m_cmnLinkParams.nCluster[1] = 12;
            m_cmnLinkParams.nCluster[0] = 19;
            m_cmnLinkParams.nRayPerCluster[2] = 20;
            m_cmnLinkParams.nRayPerCluster[1] = 20;
            m_cmnLinkParams.nRayPerCluster[0] = 20;
            
            m_cmnLinkParams.C_DS[2] = 11.0f;
            m_cmnLinkParams.C_DS[1] = 5.0f;
            m_cmnLinkParams.C_DS[0] = 11.0f;
            m_cmnLinkParams.C_ASD[2] = 5.0f;
            m_cmnLinkParams.C_ASD[1] = 3.0f;
            m_cmnLinkParams.C_ASD[0] = 10.0f;
            m_cmnLinkParams.C_ASA[2] = 8.0f;
            m_cmnLinkParams.C_ASA[1] = 17.0f;
            m_cmnLinkParams.C_ASA[0] = 22.0f;
            m_cmnLinkParams.C_ZSA[2] = 3.0f;
            m_cmnLinkParams.C_ZSA[1] = 7.0f;
            m_cmnLinkParams.C_ZSA[0] = 7.0f;
            m_cmnLinkParams.xi[2] = 4.0f;
            m_cmnLinkParams.xi[1] = 3.0f;
            m_cmnLinkParams.xi[0] = 3.0f;

            break;
            
        case scenario_t::RMa:
            // Table 7.5-6 Part 2 parameters for RMa, including O2I
            m_cmnLinkParams.mu_lgDS[2] = -7.47f;
            m_cmnLinkParams.mu_lgDS[1] = -7.49f;
            m_cmnLinkParams.mu_lgDS[0] = -7.43f;
            m_cmnLinkParams.sigma_lgDS[2] = 0.24f;
            m_cmnLinkParams.sigma_lgDS[1] = 0.55f;
            m_cmnLinkParams.sigma_lgDS[0] = 0.48f;
            
            m_cmnLinkParams.mu_lgASD[2] = 0.67f;
            m_cmnLinkParams.mu_lgASD[1] = 0.9f;
            m_cmnLinkParams.mu_lgASD[0] = 0.95f;
            m_cmnLinkParams.sigma_lgASD[2] = 0.18f;
            m_cmnLinkParams.sigma_lgASD[1] = 0.38f;
            m_cmnLinkParams.sigma_lgASD[0] = 0.45f;
            
            m_cmnLinkParams.mu_lgASA[2] = 1.66f;
            m_cmnLinkParams.mu_lgASA[1] = 1.52f;
            m_cmnLinkParams.mu_lgASA[0] = 1.52f;
            m_cmnLinkParams.sigma_lgASA[2] = 0.21f;
            m_cmnLinkParams.sigma_lgASA[1] = 0.24f;
            m_cmnLinkParams.sigma_lgASA[0] = 0.13f;
            
            m_cmnLinkParams.mu_lgZSA[2] = 0.93f;
            m_cmnLinkParams.mu_lgZSA[1] = 0.47f;
            m_cmnLinkParams.mu_lgZSA[0] = 0.58f;
            m_cmnLinkParams.sigma_lgZSA[2] = 0.22f;
            m_cmnLinkParams.sigma_lgZSA[1] = 0.4f;
            m_cmnLinkParams.sigma_lgZSA[0] = 0.37f;
            
            m_cmnLinkParams.mu_K[2] = 0.0f;
            m_cmnLinkParams.mu_K[1] = 7.0f;
            m_cmnLinkParams.mu_K[0] = 0.0f;
            m_cmnLinkParams.sigma_K[2] = 0.0f;
            m_cmnLinkParams.sigma_K[1] = 4.0f;
            m_cmnLinkParams.sigma_K[0] = 0.0f;
            
            m_cmnLinkParams.r_tao[2] = 1.7f;
            m_cmnLinkParams.r_tao[1] = 3.8f;
            m_cmnLinkParams.r_tao[0] = 1.7f;
            
            m_cmnLinkParams.mu_XPR[2] = 7.0f;
            m_cmnLinkParams.mu_XPR[1] = 12.0f;
            m_cmnLinkParams.mu_XPR[0] = 7.0f;
            m_cmnLinkParams.sigma_XPR[2] = 3.0f;
            m_cmnLinkParams.sigma_XPR[1] = 4.0f;
            m_cmnLinkParams.sigma_XPR[0] = 3.0f;
            
            m_cmnLinkParams.nCluster[2] = 10;
            m_cmnLinkParams.nCluster[1] = 11;
            m_cmnLinkParams.nCluster[0] = 10;
            m_cmnLinkParams.nRayPerCluster[2] = 20;
            m_cmnLinkParams.nRayPerCluster[1] = 20;
            m_cmnLinkParams.nRayPerCluster[0] = 20;
            
            m_cmnLinkParams.C_DS[2] = detail::RMA_CLUSTER_DELAY_SPREAD_NS;
            m_cmnLinkParams.C_DS[1] = detail::RMA_CLUSTER_DELAY_SPREAD_NS;
            m_cmnLinkParams.C_DS[0] = detail::RMA_CLUSTER_DELAY_SPREAD_NS;
            m_cmnLinkParams.C_ASD[2] = 2.0f;
            m_cmnLinkParams.C_ASD[1] = 2.0f;
            m_cmnLinkParams.C_ASD[0] = 2.0f;
            m_cmnLinkParams.C_ASA[2] = 3.0f;
            m_cmnLinkParams.C_ASA[1] = 3.0f;
            m_cmnLinkParams.C_ASA[0] = 3.0f;
            m_cmnLinkParams.C_ZSA[2] = 3.0f;
            m_cmnLinkParams.C_ZSA[1] = 3.0f;
            m_cmnLinkParams.C_ZSA[0] = 3.0f;
            m_cmnLinkParams.xi[2] = 3.0f;
            m_cmnLinkParams.xi[1] = 3.0f;
            m_cmnLinkParams.xi[0] = 3.0f;

            break;
            
        default:
            assert(false && "Unknown scenario");
            break;
    }

    
    // get scaling factors for AOA/AOD and ZOA/ZOD
    m_cmnLinkParams.C_phi_NLOS = getScalingFactorAoaAod(m_cmnLinkParams.nCluster[0]);
    m_cmnLinkParams.C_phi_LOS = getScalingFactorAoaAod(m_cmnLinkParams.nCluster[1]);
    m_cmnLinkParams.C_phi_O2I = getScalingFactorAoaAod(m_cmnLinkParams.nCluster[2]);

    m_cmnLinkParams.C_theta_NLOS = getScalingFactorZoaZod(m_cmnLinkParams.nCluster[0]);
    m_cmnLinkParams.C_theta_LOS = getScalingFactorZoaZod(m_cmnLinkParams.nCluster[1]);
    m_cmnLinkParams.C_theta_O2I = getScalingFactorZoaZod(m_cmnLinkParams.nCluster[2]);

    // save fc, lgfc, lg1fc
    m_cmnLinkParams.lgfc = lgfc;  // after fc is updated in the switch statement

    // no need to set ray offset angles, they are constant for all scenarios
    // m_cmnLinkParams.RayOffsetAngles[0] = 0.0447f;
    // m_cmnLinkParams.RayOffsetAngles[1] = -0.0447f;
    // m_cmnLinkParams.RayOffsetAngles[2] = 0.1413f;
    // m_cmnLinkParams.RayOffsetAngles[3] = -0.1413f;
    // m_cmnLinkParams.RayOffsetAngles[4] = 0.2492f;
    // m_cmnLinkParams.RayOffsetAngles[5] = -0.2492f;
    // m_cmnLinkParams.RayOffsetAngles[6] = 0.3715f;
    // m_cmnLinkParams.RayOffsetAngles[7] = -0.3715f;
    // m_cmnLinkParams.RayOffsetAngles[8] = 0.5129f;
    // m_cmnLinkParams.RayOffsetAngles[9] = -0.5129f;
    // m_cmnLinkParams.RayOffsetAngles[10] = 0.6797f;
    // m_cmnLinkParams.RayOffsetAngles[11] = -0.6797f;
    // m_cmnLinkParams.RayOffsetAngles[12] = 0.8844f;
    // m_cmnLinkParams.RayOffsetAngles[13] = -0.8844f;
    // m_cmnLinkParams.RayOffsetAngles[14] = 1.1481f;
    // m_cmnLinkParams.RayOffsetAngles[15] = -1.1481f;
    // m_cmnLinkParams.RayOffsetAngles[16] = 1.5195f;
    // m_cmnLinkParams.RayOffsetAngles[17] = -1.5195f;
    // m_cmnLinkParams.RayOffsetAngles[18] = 2.1551f;
    // m_cmnLinkParams.RayOffsetAngles[19] = -2.1551f;
    
    // Get the appropriate correlation matrix based on scenario and LOS/NLOS
    switch (m_sysConfig->scenario) {
        case scenario_t::UMa:
            for (int i = 0; i < LOS_MATRIX_SIZE; i++) {
                for (int j = 0; j < LOS_MATRIX_SIZE; j++) {
                    m_cmnLinkParams.sqrtCorrMatLos[i * LOS_MATRIX_SIZE + j] = SQRT_CORR_MAT_UMA_LOS[i][j];
                }
            }
            for (int i = 0; i < NLOS_MATRIX_SIZE; i++) {
                for (int j = 0; j < NLOS_MATRIX_SIZE; j++) {
                    m_cmnLinkParams.sqrtCorrMatNlos[i * NLOS_MATRIX_SIZE + j] = SQRT_CORR_MAT_UMA_NLOS[i][j];
                }
            }
            for (int i = 0; i < O2I_MATRIX_SIZE; i++) {
                for (int j = 0; j < O2I_MATRIX_SIZE; j++) {
                    m_cmnLinkParams.sqrtCorrMatO2i[i * O2I_MATRIX_SIZE + j] = SQRT_CORR_MAT_UMA_O2I[i][j];
                }
            }
            break;
        case scenario_t::UMi:
            for (int i = 0; i < LOS_MATRIX_SIZE; i++) {
                for (int j = 0; j < LOS_MATRIX_SIZE; j++) {
                    m_cmnLinkParams.sqrtCorrMatLos[i * LOS_MATRIX_SIZE + j] = SQRT_CORR_MAT_UMI_LOS[i][j];
                }
            }
            for (int i = 0; i < NLOS_MATRIX_SIZE; i++) {
                for (int j = 0; j < NLOS_MATRIX_SIZE; j++) {
                    m_cmnLinkParams.sqrtCorrMatNlos[i * NLOS_MATRIX_SIZE + j] = SQRT_CORR_MAT_UMI_NLOS[i][j];
                }
            }
            for (int i = 0; i < O2I_MATRIX_SIZE; i++) {
                for (int j = 0; j < O2I_MATRIX_SIZE; j++) {
                    m_cmnLinkParams.sqrtCorrMatO2i[i * O2I_MATRIX_SIZE + j] = SQRT_CORR_MAT_UMI_O2I[i][j];
                }
            }
            break;
        case scenario_t::RMa:
            for (int i = 0; i < LOS_MATRIX_SIZE; i++) {
                for (int j = 0; j < LOS_MATRIX_SIZE; j++) {
                    m_cmnLinkParams.sqrtCorrMatLos[i * LOS_MATRIX_SIZE + j] = SQRT_CORR_MAT_RMA_LOS[i][j];
                }
            }
            for (int i = 0; i < NLOS_MATRIX_SIZE; i++) {
                for (int j = 0; j < NLOS_MATRIX_SIZE; j++) {
                    m_cmnLinkParams.sqrtCorrMatNlos[i * NLOS_MATRIX_SIZE + j] = SQRT_CORR_MAT_RMA_NLOS[i][j];
                }
            }
            for (int i = 0; i < O2I_MATRIX_SIZE; i++) {
                for (int j = 0; j < O2I_MATRIX_SIZE; j++) {
                    m_cmnLinkParams.sqrtCorrMatO2i[i * O2I_MATRIX_SIZE + j] = SQRT_CORR_MAT_RMA_O2I[i][j];
                }
            }
            break;
        default:
            throw std::runtime_error("Unknown scenario");
    }

    m_cmnLinkParams.nLink = m_topology.nSite * m_topology.nUT;
    // Get max number of UE antennas
    uint16_t nUeAnt = 0;
    for (uint32_t ueIdx = 0; ueIdx < m_topology.nUT; ueIdx++) {
        nUeAnt = std::max(nUeAnt, m_antPanelConfig->at(m_topology.utParams[ueIdx].antPanelIdx).nAnt);
    }
    m_physicalUeAnt = nUeAnt;

    uint16_t nUeAntPort = 0;
    for (uint32_t ueIdx = 0; ueIdx < m_topology.nUT; ++ueIdx) {
        const auto& panel = m_antPanelConfig->at(m_topology.utParams[ueIdx].antPanelIdx);
        nUeAntPort = std::max(nUeAntPort,
                               panel.antennaVirtualEnable ? panel.nAntPort : panel.nAnt);
    }
    m_virtualUeAnt = nUeAntPort;
    m_cmnLinkParams.nUeAnt = nUeAntPort;

    // Get max number of BS antennas
    uint16_t nBsAnt = 0;
    for (const auto& cell : m_topology.cellParams) {
        nBsAnt = std::max(nBsAnt, m_antPanelConfig->at(cell.antPanelIdx).nAnt);
    }
    m_physicalBsAnt = nBsAnt;

    uint16_t nBsAntPort = 0;
    for (const auto& cell : m_topology.cellParams) {
        const auto& panel = m_antPanelConfig->at(cell.antPanelIdx);
        nBsAntPort = std::max(nBsAntPort,
                               panel.antennaVirtualEnable ? panel.nAntPort : panel.nAnt);
    }
    m_virtualBsAnt = nBsAntPort;
    m_cmnLinkParams.nBsAnt = nBsAntPort;

    // wavelength in meters
    m_cmnLinkParams.lambda_0 = 3.0e8f / m_simConfig->center_freq_hz;
    
    // Initialize subcluster ray arrays (3GPP Table 7.5-5)
    m_cmnLinkParams.raysInSubClusterSizes[0] = 10;
    m_cmnLinkParams.raysInSubClusterSizes[1] = 6;
    m_cmnLinkParams.raysInSubClusterSizes[2] = 4;
    
    // SubCluster 0: {0, 1, 2, 3, 4, 5, 6, 7, 18, 19}
    m_cmnLinkParams.raysInSubCluster0[0] = 0;  m_cmnLinkParams.raysInSubCluster0[1] = 1;
    m_cmnLinkParams.raysInSubCluster0[2] = 2;  m_cmnLinkParams.raysInSubCluster0[3] = 3;
    m_cmnLinkParams.raysInSubCluster0[4] = 4;  m_cmnLinkParams.raysInSubCluster0[5] = 5;
    m_cmnLinkParams.raysInSubCluster0[6] = 6;  m_cmnLinkParams.raysInSubCluster0[7] = 7;
    m_cmnLinkParams.raysInSubCluster0[8] = 18; m_cmnLinkParams.raysInSubCluster0[9] = 19;
    
    // SubCluster 1: {8, 9, 10, 11, 16, 17}  
    m_cmnLinkParams.raysInSubCluster1[0] = 8;  m_cmnLinkParams.raysInSubCluster1[1] = 9;
    m_cmnLinkParams.raysInSubCluster1[2] = 10; m_cmnLinkParams.raysInSubCluster1[3] = 11;
    m_cmnLinkParams.raysInSubCluster1[4] = 16; m_cmnLinkParams.raysInSubCluster1[5] = 17;
    
    // SubCluster 2: {12, 13, 14, 15}
    m_cmnLinkParams.raysInSubCluster2[0] = 12; m_cmnLinkParams.raysInSubCluster2[1] = 13;
    m_cmnLinkParams.raysInSubCluster2[2] = 14; m_cmnLinkParams.raysInSubCluster2[3] = 15;
}

// Each site owns a bank for every UE, three background reference points,
// and every sensing-target SPST. Co-sited sectors reuse the same bank.
template <typename Tscalar, typename Tcomplex>
uint32_t gpu3gppchan::slsChan<Tscalar, Tcomplex>::crnLinkPointCount() const
{
    std::uint64_t count = m_topology.nUT;
    if (m_sysConfig->isac_type != 0) {
        count += 3;
        for (const auto& st : m_topology.stParams) { count += st.n_spst; }
    }
    if (count > std::numeric_limits<uint32_t>::max()) {
        throw std::overflow_error("CRN link cache exceeds the point ID range");
    }
    return static_cast<uint32_t>(std::max<std::uint64_t>(1, count));
}

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::generateCRN()
{
    if (!m_spatialCrn) {
        const auto scenario = m_sysConfig->scenario;
        const CorrDist& los = scenario == scenario_t::UMa ? CORR_DIST_UMA_LOS :
            scenario == scenario_t::UMi ? CORR_DIST_UMI_LOS : CORR_DIST_RMA_LOS;
        const CorrDist& nlos = scenario == scenario_t::UMa ? CORR_DIST_UMA_NLOS :
            scenario == scenario_t::UMi ? CORR_DIST_UMI_NLOS : CORR_DIST_RMA_NLOS;
        const CorrDist& indoor = scenario == scenario_t::UMa ? CORR_DIST_UMA_O2I :
            scenario == scenario_t::UMi ? CORR_DIST_UMI_O2I : CORR_DIST_RMA_O2I;
        std::array<std::vector<float>, 3> distances{{
            {nlos.sf, nlos.ds, nlos.asd, nlos.asa, nlos.zsd, nlos.zsa},
            {los.sf, los.k, los.ds, los.asd, los.asa, los.zsd, los.zsa},
            {indoor.sf, indoor.ds, indoor.asd, indoor.asa, indoor.zsd, indoor.zsa}}};
        if (m_sysConfig->enable_propagation_delay != 0) {
            distances[0].push_back(nlos.dt);
            distances[1].push_back(los.dt);
            distances[2].push_back(indoor.dt);
        }
        detail::CrnConfig config{};
        config.minX = m_minX;
        config.maxX = m_maxX;
        config.minY = m_minY;
        config.maxY = m_maxY;
        config.sites = m_topology.nSite;
        config.distances = std::move(distances);
        config.seed = m_randSeed;
        config.cpuOnly = m_simConfig->cpu_only_mode == 1;
        config.stream = m_strm;
        config.consistency = static_cast<detail::CrnSpatialConsistency>(m_sysConfig->spatial_consistency_level);
        config.linkPointCount = crnLinkPointCount();
        config.gpuFftMemoryBudgetBytes = static_cast<std::uint64_t>(m_sysConfig->crn_fft_memory_budget_gib) *
            1024 * 1024 * 1024;
        m_spatialCrn = std::make_unique<detail::SpatialCrnFields>(std::move(config));
    }
    std::vector<int> floors;
    if (m_sysConfig->spatial_consistency_level == 2) {
        const auto addFloor = [&floors](float height) {
            if (!std::isfinite(height) || height < 0.0f || height >= 6144.0f) {
                throw std::invalid_argument("Invalid indoor height for CRN floor selection");
            }
            floors.push_back(detail::indoorFloor(height));
        };
        for (const auto& ut : m_topology.utParams) {
            if (ut.outdoor_ind == 0) { addFloor(ut.loc.z); }
        }
        if (m_sysConfig->isac_type != 0) {
            for (const auto& target : m_topology.stParams) {
                if (target.outdoor_ind != 0) { continue; }
                for (std::uint32_t point = 0; point < target.n_spst; ++point) {
                    const auto location = transformSpstToGCS(
                        target.spst_configs[point].loc_in_st_lcs, target.loc, target.orientation);
                    addFloor(location.z);
                }
            }
        }
    }
    m_spatialCrn->regenerate(m_crnDropIndex, floors);
}

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::validateCrnFloors() const
{
    for (const auto& ut : m_topology.utParams) {
        if (ut.outdoor_ind == 0) { m_spatialCrn->validateFloor(ut.loc.z); }
    }
}

template <typename Tscalar, typename Tcomplex>
void gpu3gppchan::slsChan<Tscalar, Tcomplex>::calLinkParam(const bool preserve_wrapped_seam_state)
{
    validateCrnFloors();
    // Check if delta_tau computation is enabled (saves memory and computation when disabled)
    const bool includeDeltaTau = (m_sysConfig->enable_propagation_delay != 0);

    // Calculate link parameters for site-UT pairs (co-sited sectors share link parameters)
    uint32_t nSiteUeLink = m_topology.nSite * m_topology.nUT;  // not including sectors
    m_linkParams.resize(nSiteUeLink);

    // A topology change invalidates an override indexed by the old link list.
    if (!m_losOverride.empty() && m_losOverride.size() != m_linkParams.size()) {
        std::fprintf(
            stderr,
            "LOS override has %zu entries but the active link list has %zu; disabling it\n",
            m_losOverride.size(), m_linkParams.size());
        clearLosOverride();
    }

    const bool wrap_around_enabled =
        m_sysConfig->enable_ue_mobility_wraparound == 1;
    const uint32_t wrap_around_tiers =
        wrap_around_enabled ? m_sysConfig->getNumTiers() : 0;

    // Calculate link parameters for each site-UT combination  
    for(uint16_t siteIdx = 0; siteIdx < m_topology.nSite; siteIdx++) {
        for(uint16_t ueIdx = 0; ueIdx < m_topology.nUT; ueIdx++) {
            uint32_t linkIdx = siteIdx * m_topology.nUT + ueIdx;

            const CellParam virtual_cell = getWrapAroundVirtualCell(
                m_topology.cellParams[siteIdx * m_topology.n_sector_per_site],
                m_topology.utParams[ueIdx], wrap_around_tiers, m_topology.ISD,
                wrap_around_enabled);

            // Calculate distances using the site's first sector (sector 0) for co-sited calculation
            float d_2d, d_3d, d_2d_in, d_2d_out, d_3d_in, d_3d_out;
            calDist(virtual_cell, m_topology.utParams[ueIdx],
                   d_2d, d_3d, d_2d_in, d_2d_out, d_3d_in, d_3d_out);

            // Store distances in link parameters
            m_linkParams[linkIdx].d2d = d_2d;
            m_linkParams[linkIdx].d2d_in = d_2d_in;
            m_linkParams[linkIdx].d2d_out = d_2d_out;
            m_linkParams[linkIdx].d3d = d_3d;
            m_linkParams[linkIdx].d3d_in = d_3d_in;
            m_linkParams[linkIdx].d3d_out = d_3d_out;

            // Calculate LOS angles
            float phi_los_aod, phi_los_aoa, theta_los_zod, theta_los_zoa;
            calLosAngle(virtual_cell, m_topology.utParams[ueIdx], d_3d,
                       phi_los_aod, phi_los_aoa, theta_los_zod, theta_los_zoa);

            // Store LOS angles in link parameters
            m_linkParams[linkIdx].phi_LOS_AOD = phi_los_aod;
            m_linkParams[linkIdx].phi_LOS_AOA = phi_los_aoa;
            m_linkParams[linkIdx].theta_LOS_ZOD = theta_los_zod;
            m_linkParams[linkIdx].theta_LOS_ZOA = theta_los_zoa;

            // Check if this is an aerial UE (used for LOS probability and path loss)
            bool is_aerial = (m_topology.utParams[ueIdx].ue_type == UeType::AERIAL);
            
            // Calculate LOS probability and determine LOS/NLOS
            // Only regenerate LOS indicator when m_updateLosState is true (at start or after reset)
            // According to 3GPP TR 38.901, LOS/NLOS state should remain constant during a drop
            // For aerial UEs, use 3GPP TR 36.777 Table B-1 LOS probability
            if (m_updateLosState) {
                float losProb = calLosProb(m_sysConfig->scenario, d_2d_out, m_topology.utParams[ueIdx].loc.z, m_sysConfig->force_los_prob, m_topology.utParams[ueIdx].outdoor_ind, is_aerial);
                // Preserve the random stream even when a caller overrides LOS.
                const uint8_t losDrawn = (m_uniformDist(m_gen) <= losProb) ? 1 : 0;
                const bool hasLosOverride =
                    linkIdx < m_losOverride.size() &&
                    m_losOverride[linkIdx] != SLS_LOS_OVERRIDE_NONE;
                m_linkParams[linkIdx].losInd = hasLosOverride
                    ? static_cast<uint8_t>(m_losOverride[linkIdx] != 0)
                    : losDrawn;
                m_linkParams[linkIdx].h_e = 0.0f;  // re-arm the once-per-drop h_E draw with the LOS state
                m_linkParams[linkIdx].d3d_los_phase = d_3d;  // held until the next LOS draw
                m_losDopplerOrigin[linkIdx] = m_dopplerDisplacement[ueIdx];
            }

            // A toroidal re-entry must refresh this specific UE's geometry-dependent
            // large-scale quantities even when per-TTI LSP updates are otherwise
            // disabled, while preserving the existing cluster/ray realization for it
            // at the seam (the requested periodic small-scale approximation). Scoped
            // per-UE so one UE wrapping does not affect every other UE's links.
            const bool ueWrappedThisRun = m_utWrappedThisRun[ueIdx] != 0;
            // A reset or explicit LOS override replaces the link's LOS state.
            // In that case the dependent LSPs and cluster/ray state must be
            // regenerated as well; seam preservation is only valid for a
            // continuous update that retains the prior LOS state.
            const bool preserve_seam_state =
                ueWrappedThisRun && preserve_wrapped_seam_state;
            const bool updateThisLinkPL = m_updatePLAndPenetrationLoss || ueWrappedThisRun;
            const bool updateThisLinkAllLSPs = m_updateAllLSPs && !preserve_seam_state;

            // Calculate path loss (always needed for mode 1 and 2)
            // For aerial UEs, use 3GPP TR 36.777 Table B-2 path loss models
            if (updateThisLinkPL) {
                float pl = calPL(m_sysConfig->scenario, m_linkParams[linkIdx].losInd, d_2d, d_3d,
                            virtual_cell.loc.z, m_topology.utParams[ueIdx].loc.z,
                            m_simConfig->center_freq_hz / 1e9, m_sysConfig->optional_pl_ind, m_gen, m_uniformDist,
                            m_linkParams[linkIdx].h_e, is_aerial);

                // Use pre-calculated O2I penetration loss from UE parameters
                // Table 7.4.3-2/car loss is UT-specific; legacy Table 7.4.3-3 is link-specific
                const bool legacyO2i = m_topology.utParams[ueIdx].outdoor_ind == 0 &&
                    m_sysConfig->o2i_building_penetr_loss_ind == LEGACY_O2I_BUILDING_PENETR_LOSS_IND;
                const float pl_pen = legacyO2i ? detail::legacyO2iLinkLoss(
                    m_randSeed, m_crnDropIndex, siteIdx, m_topology.utParams[ueIdx].uid) :
                    m_topology.utParams[ueIdx].o2i_penetration_loss;
                
                // Add penetration loss to path loss
                pl += pl_pen;
                m_linkParams[linkIdx].pathloss = pl;
            }

            // Generate LSPs (DS, ASD, ASA, SF, K, ZSD, ZSA)            
            const auto& ut = m_topology.utParams[ueIdx];
            const auto isLos = m_linkParams[linkIdx].losInd;
            const bool isIndoor = ut.outdoor_ind == 0;
            const auto category = isIndoor ? detail::CrnCategory::indoor :
                isLos ? detail::CrnCategory::los : detail::CrnCategory::nlos;
            const auto raw = m_spatialCrn->sample(siteIdx, category, ut.loc.z, ut.loc.x, ut.loc.y, ueIdx);
            const auto shift = category == detail::CrnCategory::los ? 1U : 0U;
            const float r_DT = includeDeltaTau ? raw[6 + shift] : 0.0f;
            float uncorrVars[LOS_MATRIX_SIZE] = {
                raw[0], shift ? raw[1] : 0.0f, raw[1 + shift], raw[2 + shift],
                raw[3 + shift], raw[4 + shift], raw[5 + shift]};

            // Perform matrix-vector multiplication to get correlated variables
            float corrVars[LOS_MATRIX_SIZE] = {0};
            if (isIndoor) {
                // For indoor UEs, use O2I correlation matrix (6x6, no K-factor correlation)
                for (int i = 0; i < O2I_MATRIX_SIZE; i++) {
                    for (int j = 0; j <= i; j++) {  // sqrtCorrMatrix is lower triangular matrix
                        // Map indices to skip K-factor
                        const int src_i = (i >= K_IDX) ? i + 1 : i;
                        const int src_j = (j >= K_IDX) ? j + 1 : j;
                        corrVars[src_i] += m_cmnLinkParams.sqrtCorrMatO2i[i * O2I_MATRIX_SIZE + j] * uncorrVars[src_j];
                    }
                }
            } else if (isLos) {
                // For outdoor LOS case, use all 7 variables
                for (int i = 0; i < LOS_MATRIX_SIZE; i++) {
                    for (int j = 0; j <= i; j++) {  // sqrtCorrMatrix is lower triangular matrix
                        corrVars[i] += m_cmnLinkParams.sqrtCorrMatLos[i * LOS_MATRIX_SIZE + j] * uncorrVars[j];
                    }
                }
            } else {
                // For outdoor NLOS case, skip the K-factor (index 1)
                for (int i = 0; i < NLOS_MATRIX_SIZE; i++) {
                    for (int j = 0; j <= i; j++) {  // sqrtCorrMatrix is lower triangular matrix
                        // Map indices to skip K-factor
                        const int src_i = (i >= K_IDX) ? i + 1 : i;
                        const int src_j = (j >= K_IDX) ? j + 1 : j;
                        corrVars[src_i] += m_cmnLinkParams.sqrtCorrMatNlos[i * NLOS_MATRIX_SIZE + j] * uncorrVars[src_j];
                    }
                }
                // Set K-factor to 0 for NLOS
                corrVars[K_IDX] = 0.0f;
            }
            
            // Map to actual LSP values based on scenario and LOS/NLOS
            
            // Set ZSD parameters based on scenario and LOS/NLOS condition
            float & h_ut = m_topology.utParams[ueIdx].loc.z;
            float & h_bs = m_topology.cellParams[siteIdx * m_topology.n_sector_per_site].loc.z;
            uint8_t & losInd = m_linkParams[linkIdx].losInd;
            uint8_t lspIdx = isIndoor ? 2 : losInd;
            float lgfc = m_cmnLinkParams.lgfc;
            float mu, sigma;
            
            if (updateThisLinkPL) {
                // 1. Shadow Fading (SF) - update for mode 1 and 2
                // For aerial UEs, use 3GPP TR 36.777 Table B-3 height-dependent SF std
                m_linkParams[linkIdx].SF = corrVars[SF_IDX] * calSfStd(m_sysConfig->scenario, losInd, m_simConfig->center_freq_hz, m_sysConfig->optional_pl_ind, d_2d, h_bs, h_ut, is_aerial, m_topology.utParams[ueIdx].outdoor_ind == 0);
            }

            if (updateThisLinkAllLSPs) {
                // 2. Ricean K-factor (K) - update only for mode 2 (update everything)
                mu = m_cmnLinkParams.mu_K[lspIdx];
                sigma = m_cmnLinkParams.sigma_K[lspIdx];
                m_linkParams[linkIdx].K = lspIdx == 1 ? corrVars[K_IDX] * sigma + mu : 0.0f;
                const float aerialThreshold = detail::aerialFastFadingHeightMeters(m_sysConfig->scenario);
                if (is_aerial && h_ut > aerialThreshold && lspIdx == 1) {
                    m_linkParams[linkIdx].K = detail::aerialAlternative3LosKDb;
                }
            
                // 3. Delay Spread (DS) - update only for mode 2 (update everything)
                mu = m_cmnLinkParams.mu_lgDS[lspIdx];
                sigma = m_cmnLinkParams.sigma_lgDS[lspIdx];
                m_linkParams[linkIdx].DS = std::pow(10.0f, corrVars[DS_IDX] * sigma + mu + 9.0f);  // add 9.0f to convert from s to ns
            
                // 4. Azimuth Spread of Departure (ASD) - update only for mode 2 (update everything)
                mu = m_cmnLinkParams.mu_lgASD[lspIdx];
                sigma = m_cmnLinkParams.sigma_lgASD[lspIdx];
                float asd_temp = std::pow(10.0f, corrVars[ASD_IDX] * sigma + mu);
                m_linkParams[linkIdx].ASD = std::min(asd_temp, 104.0f);  // Limit to 104 degrees
            
                // 5. Azimuth Spread of Arrival (ASA) - update only for mode 2 (update everything)
                mu = m_cmnLinkParams.mu_lgASA[lspIdx];
                sigma = m_cmnLinkParams.sigma_lgASA[lspIdx];
                float asa_temp = std::pow(10.0f, corrVars[ASA_IDX] * sigma + mu);
                m_linkParams[linkIdx].ASA = std::min(asa_temp, 104.0f);  // Limit to 104 degrees
            
                // 6. Zenith Spread of Departure (ZSD) - update only for mode 2 (update everything)
                switch (m_sysConfig->scenario) {
                    case scenario_t::UMa:
                        if (losInd) {  // LOS
                            m_linkParams[linkIdx].mu_lgZSD = std::max(-0.5f, -2.1f * (d_2d/1000.0f) - 0.01f * (h_ut - 1.5f) + 0.75f);
                            m_linkParams[linkIdx].sigma_lgZSD = 0.4f;
                            m_linkParams[linkIdx].mu_offset_ZOD = 0.0f;
                        } else {  // NLOS
                            m_linkParams[linkIdx].mu_lgZSD = std::max(-0.5f, -2.1f * (d_2d/1000.0f) - 0.01f * (h_ut - 1.5f) + 0.9f);
                            m_linkParams[linkIdx].sigma_lgZSD = 0.49f;
                            m_linkParams[linkIdx].mu_offset_ZOD = 7.66f * lgfc - 5.96f - 
                                std::pow(10.0f, (0.208f * lgfc - 0.782f) * std::log10(std::max(25.0f, d_2d)) + 
                                (2.03f - 0.13f * lgfc) - 0.07f * (h_ut - 1.5f));
                        }
                        break;
                    case scenario_t::UMi:
                        if (losInd) {  // LOS
                            m_linkParams[linkIdx].mu_lgZSD = gpu3gppchan::detail::umiLosMeanLgZsd(d_2d, h_ut, h_bs);
                            m_linkParams[linkIdx].sigma_lgZSD = 0.35f;
                            m_linkParams[linkIdx].mu_offset_ZOD = 0.0f;
                        } else {  // NLOS
                            m_linkParams[linkIdx].mu_lgZSD = std::max(-0.5f, -3.1f * (d_2d/1000.0f) + 0.01f * std::max(h_ut - h_bs, 0.0f) + 0.2f);
                            m_linkParams[linkIdx].sigma_lgZSD = 0.35f;
                            m_linkParams[linkIdx].mu_offset_ZOD = -std::pow(10.0f, -1.5f * std::log10(std::max(10.0f, d_2d)) + 3.3f);
                        }
                        break;
                    case scenario_t::RMa: {
                        const auto zenith = detail::rmaZenithParameters(d_2d, h_ut, losInd, isIndoor);
                        m_linkParams[linkIdx].mu_lgZSD = zenith.meanLgZsd;
                        m_linkParams[linkIdx].sigma_lgZSD = zenith.sigmaLgZsd;
                        m_linkParams[linkIdx].mu_offset_ZOD = zenith.offsetZodDegrees;
                        break;
                    }
                    default:
                        assert(false && "Unknown scenario");
                }
                mu = m_linkParams[linkIdx].mu_lgZSD;
                sigma = m_linkParams[linkIdx].sigma_lgZSD;
                float zsd_temp = std::pow(10.0f, corrVars[ZSD_IDX] * sigma + mu);
                m_linkParams[linkIdx].ZSD = std::min(zsd_temp, 52.0f);  // Limit to 52 degrees
            
                // 7. Zenith Spread of Arrival (ZSA) - update only for mode 2 (update everything)
                mu = m_cmnLinkParams.mu_lgZSA[lspIdx];
                sigma = m_cmnLinkParams.sigma_lgZSA[lspIdx];
                float zsa_temp = std::pow(10.0f, corrVars[ZSA_IDX] * sigma + mu);
                m_linkParams[linkIdx].ZSA = std::min(zsa_temp, 52.0f);  // Limit to 52 degrees
                
                // 8. Delta Tau (Excess Delay) per 3GPP TR 38.901 Table 7.6.9-1
                // Only compute if enable_propagation_delay is enabled (saves memory and computation)
                // LOS: Delta Tau = 0 (per Eq. 7.6-44)
                // NLOS: lg(Delta Tau) = log10(Delta Tau/1s) ~ N(mu_lg_DT, sigma_lg_DT)
                // Note: mu and sigma are time-invariant (only scenario-dependent), so compute once and save
                if (includeDeltaTau) {
                    if (losInd) {
                        // LOS: Delta Tau = 0
                        m_linkParams[linkIdx].delta_tau = 0.0f;
                    } else {
                        // NLOS: Generate from lognormal distribution per Table 7.6.9-1
                        float mu_lg_dt{}, sigma_lg_dt{};
                        switch (m_sysConfig->scenario) {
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
                        // Delta Tau in seconds = 10^(lg(Delta Tau))
                        m_linkParams[linkIdx].delta_tau = std::pow(10.0f, lg_delta_tau);
                    }
                } else {
                    // enable_propagation_delay disabled: skip delta_tau computation
                    m_linkParams[linkIdx].delta_tau = 0.0f;
                }
            }
        }
    }
    
    validateGeneratedLinkParams();
    // After first call with LOS state generation, set flag to false
    // This ensures LOS state remains constant during the simulation run
    m_updateLosState = false;
}

// Explicit template instantiations
template class gpu3gppchan::slsChan<float, float2>;
