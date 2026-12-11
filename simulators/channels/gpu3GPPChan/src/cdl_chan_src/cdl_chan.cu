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

#include "cdl_chan.cuh"
#include "../los_profile.hpp"
#include "cdl_dpa_table.h"
#include <cmath>
#include <limits>
#include <numeric>    // For std::accumulate
#include <stdexcept>
#include <string>

namespace {

constexpr uint8_t kAoa = 0;
constexpr uint8_t kAod = 1;
constexpr uint8_t kZoa = 2;
constexpr uint8_t kZod = 3;
constexpr double kRadiansPerDegree = static_cast<double>(PI) / 180.0;
constexpr double kMaxAngleScale = 64.0;
constexpr uint32_t kScaleSearchSteps = 4096;
constexpr uint32_t kScaleBisectionIterations = 32;

[[nodiscard]] double wrapTo180(const double angleDeg)
{
    double wrapped = std::fmod(angleDeg + 180.0, 360.0);
    if (wrapped <= 0.0) {
        wrapped += 360.0;
    }
    return wrapped - 180.0;
}

[[nodiscard]] double clusterMean(const float* dpa, const uint8_t nTaps,
                                  const uint8_t dpaColumn)
{
    double sinSum = 0.0;
    double cosSum = 0.0;
    for (uint8_t tapIdx = 0; tapIdx < nTaps; ++tapIdx) {
        const double power = std::pow(10.0, static_cast<double>(dpa[tapIdx * 6 + 1]) * 0.1);
        const double radians = dpa[tapIdx * 6 + dpaColumn] * kRadiansPerDegree;
        sinSum += power * std::sin(radians);
        cosSum += power * std::cos(radians);
    }
    return std::atan2(sinSum, cosSum) / kRadiansPerDegree;
}

[[nodiscard]] double clusterAngularSpread(const float* dpa, const uint8_t nTaps,
                                          const uint8_t dpaColumn, const double modelMean,
                                          const double scale)
{
    double totalPower = 0.0;
    double sinSum = 0.0;
    double cosSum = 0.0;
    for (uint8_t tapIdx = 0; tapIdx < nTaps; ++tapIdx) {
        const double power = std::pow(10.0, static_cast<double>(dpa[tapIdx * 6 + 1]) * 0.1);
        const double modelAngle = dpa[tapIdx * 6 + dpaColumn];
        const double scaledAngle = scale * wrapTo180(modelAngle - modelMean) + modelMean;
        const double radians = scaledAngle * kRadiansPerDegree;
        totalPower += power;
        sinSum += power * std::sin(radians);
        cosSum += power * std::cos(radians);
    }
    const double resultantLength = std::hypot(sinSum, cosSum) / totalPower;
    if (resultantLength <= std::numeric_limits<double>::min()) {
        return std::numeric_limits<double>::infinity();
    }
    return std::sqrt(-2.0 * std::log(std::min(1.0, resultantLength))) / kRadiansPerDegree;
}

[[nodiscard]] double scaledClusterMean(const float* dpa, const uint8_t nTaps,
                                        const uint8_t dpaColumn, const double modelMean,
                                        const double scale)
{
    double sinSum = 0.0;
    double cosSum = 0.0;
    for (uint8_t tapIdx = 0; tapIdx < nTaps; ++tapIdx) {
        const double power = std::pow(10.0, static_cast<double>(dpa[tapIdx * 6 + 1]) * 0.1);
        const double modelAngle = dpa[tapIdx * 6 + dpaColumn];
        const double scaledAngle = scale * wrapTo180(modelAngle - modelMean) + modelMean;
        const double radians = scaledAngle * kRadiansPerDegree;
        sinSum += power * std::sin(radians);
        cosSum += power * std::cos(radians);
    }
    return std::atan2(sinSum, cosSum) / kRadiansPerDegree;
}

[[nodiscard]] double scaleForDesiredClusterSpread(const float* dpa, const uint8_t nTaps,
                                                   const uint8_t dpaColumn,
                                                   const float desiredSpread)
{
    if (desiredSpread < 0.0f) {
        throw std::invalid_argument("Desired CDL RMS cluster angular spread must be non-negative");
    }
    if (desiredSpread == 0.0f) {
        return 0.0;
    }

    const double target = desiredSpread;
    const double modelMean = clusterMean(dpa, nTaps, dpaColumn);
    double lowerScale = 0.0;
    for (uint32_t stepIdx = 1; stepIdx <= kScaleSearchSteps; ++stepIdx) {
        double upperScale = kMaxAngleScale * stepIdx / kScaleSearchSteps;
        const double upperSpread = clusterAngularSpread(
            dpa, nTaps, dpaColumn, modelMean, upperScale);
        if (upperSpread >= target) {
            for (uint32_t iteration = 0; iteration < kScaleBisectionIterations; ++iteration) {
                const double middleScale = (lowerScale + upperScale) * 0.5;
                if (clusterAngularSpread(dpa, nTaps, dpaColumn, modelMean, middleScale) < target) {
                    lowerScale = middleScale;
                } else {
                    upperScale = middleScale;
                }
            }
            return upperScale;
        }
        lowerScale = upperScale;
    }
    throw std::invalid_argument(
        "Desired CDL RMS cluster angular spread is not reachable with a scale factor up to 64");
}

void validatePerLinkVector(const std::vector<float>& values, const uint32_t nLink,
                           const char* name)
{
    if (!values.empty() && values.size() != nLink) {
        throw std::invalid_argument(std::string(name) + " must be empty or contain one value per link");
    }
    for (const float value : values) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument(std::string(name) + " must contain finite values");
        }
    }
}

void validateZenithMean(const std::vector<float>& values, const char* name)
{
    for (const float value : values) {
        if (value < 0.0f || value > 180.0f) {
            throw std::invalid_argument(std::string(name) + " must be within [0, 180] degrees");
        }
    }
}

void validateNonNegative(const std::vector<float>& values, const char* name)
{
    for (const float value : values) {
        if (value < 0.0f) {
            throw std::invalid_argument(std::string(name) + " must be non-negative");
        }
    }
}

/**
 * Validate one antenna-array description.
 *
 * @param[in] dimensions Array size [Mg, Ng, M, N, P]; must hold five elements
 *                       (the caller checks the size). No entry may be zero, the
 *                       product must fit in uint16_t, and P is 1 or 2.
 * @param[in] spacings [d_g_h, d_g_v, d_h, d_v]; each may be zero only when its
 *                     dimension (Ng, Mg, N, M) is 1
 * @param[in] polarization Polarization slant angles in degrees; must be finite
 * @param[in] pattern Antenna element pattern, 0 or 1
 * @throws std::invalid_argument if any input is out of range
 */
void validateAntenna(const std::vector<uint16_t>& dimensions,
                     const std::vector<float>& spacings,
                     const std::vector<float>& polarization, const uint8_t pattern)
{
    uint64_t total = 1;
    for (const auto dimension : dimensions) {
        if (dimension == 0 || total > std::numeric_limits<uint16_t>::max() / dimension) {
            throw std::invalid_argument("Antenna dimensions and their product must be in [1, 65535]");
        }
        total *= dimension;
    }
    if (dimensions[4] > 2 || pattern > 1) {
        throw std::invalid_argument("CDL supports one/two polarizations and antenna patterns 0/1");
    }
    // spacings = [d_g_h, d_g_v, d_h, d_v] pair with dimensions [Ng, Mg, N, M].
    // A spacing only matters when its dimension has more than one entry, so
    // single-panel/single-element axes may keep the conventional 0.
    if (spacings.size() != 4) {
        throw std::invalid_argument("Antenna spacings must contain [d_g_h, d_g_v, d_h, d_v]");
    }
    const uint16_t spacedDimensions[4] = {dimensions[1], dimensions[0], dimensions[3], dimensions[2]};
    for (size_t i = 0; i < 4; ++i) {
        const float spacing = spacings[i];
        if (!std::isfinite(spacing) || spacing < 0.0f ||
            (spacedDimensions[i] > 1 && spacing <= 0.0f)) {
            throw std::invalid_argument(
                "Antenna spacings must be finite, non-negative, and positive for dimensions larger than one");
        }
    }
    for (const float angle : polarization) {
        if (!std::isfinite(angle)) {
            throw std::invalid_argument("Polarization angles must be finite");
        }
    }
}

} // namespace


template <typename Tscalar, typename Tcomplex> 
cdlChan<Tscalar, Tcomplex>::cdlChan(cdlConfig_t * cdlCfg, uint16_t randSeed, cudaStream_t strm)
{
    try
    {
        initialize(cdlCfg, randSeed, strm);
    }
    catch (...)
    {
        releaseOwnedResources();
        throw;
    }
}

template <typename Tscalar, typename Tcomplex>
void cdlChan<Tscalar, Tcomplex>::initialize(cdlConfig_t* cdlCfg, uint16_t randSeed, cudaStream_t strm)
{
    if (cdlCfg == nullptr) {
        throw std::invalid_argument("cdlCfg must not be null");
    }
    // Keep an owned snapshot so later H5 exports use the initialization settings,
    // even if the caller modifies or destroys its configuration.
    m_config = *cdlCfg;
    cdlCfg = &m_config;
    if (cdlCfg->bsAntSize.size() != 5 || cdlCfg->ueAntSize.size() != 5 ||
        cdlCfg->bsAntSpacing.size() != 4 || cdlCfg->ueAntSpacing.size() != 4 ||
        cdlCfg->bsAntPolarAngles.size() != 2 || cdlCfg->ueAntPolarAngles.size() != 2 ||
        cdlCfg->vDirection.size() < 2) {
        throw std::invalid_argument(
            "CDL antenna sizes, spacings, polarization angles, and velocity direction "
            "must contain 5, 4, 2, and at least 2 entries, respectively");
    }
    validateAntenna(cdlCfg->bsAntSize, cdlCfg->bsAntSpacing, cdlCfg->bsAntPolarAngles, cdlCfg->bsAntPattern);
    validateAntenna(cdlCfg->ueAntSize, cdlCfg->ueAntSpacing, cdlCfg->ueAntPolarAngles, cdlCfg->ueAntPattern);
    if (!std::isfinite(cdlCfg->vDirection[0]) || !std::isfinite(cdlCfg->vDirection[1]) ||
        cdlCfg->vDirection[0] < 0.0f || cdlCfg->vDirection[0] > 180.0f ||
        !std::isfinite(cdlCfg->delaySpread) || cdlCfg->delaySpread < 0.0f ||
        cdlCfg->nCell == 0 || cdlCfg->nUe == 0) {
        throw std::invalid_argument("CDL requires valid zenith/azimuth, non-negative delay spread and nonzero links");
    }
    if (cdlCfg->kFactorDb &&
        (!std::isfinite(*cdlCfg->kFactorDb) ||
         (cdlCfg->delayProfile != 'D' && cdlCfg->delayProfile != 'E'))) {
        throw std::invalid_argument("Custom K-factor requires a finite value and a full D/E profile");
    }
    if (cdlCfg->delayProfile < 'A'  || cdlCfg->delayProfile > 'E') {
        throw std::invalid_argument("CDL delay profile must be A, B, C, D, or E");
    }

    if (cdlCfg->nCell == 0 || cdlCfg->nUe == 0) {
        throw std::invalid_argument("CDL requires nonzero nCell and nUe");
    }
    const uint32_t nLink = static_cast<uint32_t>(cdlCfg->nCell) * cdlCfg->nUe;
    validatePerLinkVector(cdlCfg->desiredAodDeg, nLink, "desiredAodDeg");
    validatePerLinkVector(cdlCfg->desiredAoaDeg, nLink, "desiredAoaDeg");
    validatePerLinkVector(cdlCfg->desiredZodDeg, nLink, "desiredZodDeg");
    validatePerLinkVector(cdlCfg->desiredZoaDeg, nLink, "desiredZoaDeg");
    validatePerLinkVector(cdlCfg->desiredAsdDeg, nLink, "desiredAsdDeg");
    validatePerLinkVector(cdlCfg->desiredAsaDeg, nLink, "desiredAsaDeg");
    validatePerLinkVector(cdlCfg->desiredZsdDeg, nLink, "desiredZsdDeg");
    validatePerLinkVector(cdlCfg->desiredZsaDeg, nLink, "desiredZsaDeg");
    validatePerLinkVector(cdlCfg->externalPathlossDb, nLink, "externalPathlossDb");
    validateNonNegative(cdlCfg->desiredAsdDeg, "desiredAsdDeg");
    validateNonNegative(cdlCfg->desiredAsaDeg, "desiredAsaDeg");
    validateNonNegative(cdlCfg->desiredZsdDeg, "desiredZsdDeg");
    validateNonNegative(cdlCfg->desiredZsaDeg, "desiredZsaDeg");
    validateNonNegative(cdlCfg->externalPathlossDb, "externalPathlossDb");
    validateZenithMean(cdlCfg->desiredZodDeg, "desiredZodDeg");
    validateZenithMean(cdlCfg->desiredZoaDeg, "desiredZoaDeg");
    const bool hasAngleControls = !cdlCfg->desiredAodDeg.empty() || !cdlCfg->desiredAoaDeg.empty() ||
                                  !cdlCfg->desiredZodDeg.empty() || !cdlCfg->desiredZoaDeg.empty() ||
                                  !cdlCfg->desiredAsdDeg.empty() || !cdlCfg->desiredAsaDeg.empty() ||
                                  !cdlCfg->desiredZsdDeg.empty() || !cdlCfg->desiredZsaDeg.empty();
    if (cdlCfg->numRay != rayOffsetAngles.size()) {
        throw std::invalid_argument(
            "3GPP CDL uses the 20 ray offsets in Table 7.5-3; numRay must be 20");
    }

    // Assignments without "this->" (directly accessible or local variables)
    m_cdlCfg                 = cdlCfg;
    m_nRay                   = cdlCfg->numRay;
    m_delayProfile           = cdlCfg->delayProfile;
    float tSample =  1.0f / (cdlCfg -> f_samp);
    ASSERT(cdlCfg -> scSampling > 0, "scSampling must be a positive integer");
    ASSERT(cdlCfg -> f_samp == 4096 * cdlCfg -> scSpacingHz, "mismated sampling frequency and SC spacing, f_samp must be equal to 4096 * scSpacingHz");
    ASSERT(cdlCfg -> procSigFreq == 0 || cdlCfg -> runMode == 2, "processing tx samples in frequency domain requires runMode 2");

    // Assignments with "this->" (explicitly referencing base class members)
    this->m_batchTimes = cdlCfg->batchTimes;
    this->m_fractionalDelays = cdlCfg->fractionalDelays;
    this->m_strm              = strm;
    this->m_nCell             = cdlCfg->nCell;
    this->m_nUe               = cdlCfg->nUe;
    this->m_nLink             = uint32_t{this->m_nCell} * this->m_nUe;
    this->m_nBsAnt            = std::accumulate(cdlCfg->bsAntSize.begin(), cdlCfg->bsAntSize.end(), 1U, std::multiplies<uint16_t>());
    this->m_nUeAnt            = std::accumulate(cdlCfg->ueAntSize.begin(), cdlCfg->ueAntSize.end(), 1U, std::multiplies<uint16_t>());
    if (this->m_nBsAnt == 0 || this->m_nUeAnt == 0) {
        throw std::invalid_argument("BS and UE antenna counts must be greater than zero");
    }
    this->m_runMode           = cdlCfg->runMode;
    this->m_maxDopplerShift   = cdlCfg->maxDopplerShift;
    this->m_sigLenPerAnt      = cdlCfg->sigLenPerAnt;
    this->m_delay             = cdlCfg->delay;
    this->m_cfoHz             = cdlCfg->cfoHz;
    this->m_f_samp            = cdlCfg->f_samp;
    this->m_fBatch            = cdlCfg->fBatch;
    this->m_batchLen          = cdlCfg->batchLen;
    this->m_txSigIn           = cdlCfg->txSigIn;
    this->m_mimoCorrMat       = nullptr;                  // TODO: 'Low' correlation for now
    this->m_N_sc              = cdlCfg->N_sc;
    this->m_N_sc_Prbg         = cdlCfg->N_sc_Prbg;
    this->m_scSpacingHz       = cdlCfg->scSpacingHz;
    this->m_freqConvertType   = cdlCfg->freqConvertType;
    this->m_scSampling        = cdlCfg->scSampling;    
    this->m_procSigFreq       = cdlCfg -> procSigFreq;
    this->m_sigLenPerAnt      = cdlCfg -> sigLenPerAnt;
    this->m_saveAntPairSample = cdlCfg -> saveAntPairSample;
    this->m_txSigIn           = reinterpret_cast<Tcomplex*>(cdlCfg -> txSigIn);

    /*-------------------   read dpa and pcp from tables in cdl_dpa_table.h   -------------------*/
    m_delaySpread = cdlCfg -> delaySpread; // customize delay spread
    switch(m_delayProfile)  // read from TS 38.901 Table 7.7.1-1 ~ Table 7.7.1-5
    {
        case 'A':
            m_dpa = DPA_A.data();
            m_pcp = PCP_A.data();
            m_numTaps = DPA_A.size()/6;
            m_LosTap = false;
        break;

        case 'B':
            m_dpa = DPA_B.data();
            m_pcp = PCP_B.data();
            m_numTaps = DPA_B.size()/6;
            m_LosTap = false;
        break;

        case 'C':
            m_dpa = DPA_C.data();
            m_pcp = PCP_C.data();
            m_numTaps = DPA_C.size()/6;
            m_LosTap = false;
        break;

        case 'D':
            m_dpa = DPA_D.data();
            m_pcp = PCP_D.data();
            m_numTaps = DPA_D.size()/6;
            m_LosTap = true;
        break;

        case 'E':
            m_dpa = DPA_E.data();
            m_pcp = PCP_E.data();
            m_numTaps = DPA_E.size()/6;
            m_LosTap = true;
        break;

        default:
            m_dpa = DPA_A.data();
            m_pcp = PCP_A.data();
            m_numTaps = DPA_A.size()/6;
            m_LosTap = false;
        break;
    }

    if (cdlCfg->kFactorDb) {
        m_scaledLosProfile = gpu3gppchan::detail::scaleLosProfile(
            std::vector<float>(m_dpa, m_dpa + m_numTaps * 6), 6, *cdlCfg->kFactorDb);
        m_dpa = m_scaledLosProfile.data();
    }
    const uint8_t dpaColumns[] = {2, 3, 4, 5};
    const std::vector<float>* desiredMeans[] = {
        &cdlCfg->desiredAoaDeg, &cdlCfg->desiredAodDeg,
        &cdlCfg->desiredZoaDeg, &cdlCfg->desiredZodDeg};
    const std::vector<float>* desiredSpreads[] = {
        &cdlCfg->desiredAsaDeg, &cdlCfg->desiredAsdDeg,
        &cdlCfg->desiredZsaDeg, &cdlCfg->desiredZsdDeg};

    // Validate and calculate every requested Annex A.5 scale before any
    // descriptor or device allocation. A constructor that throws later would
    // not run ~cdlChan(), so invalid spreads must fail while this object owns
    // no resources.
    std::vector<float> rayAngleScales(this->m_nLink * 4, 1.0f);
    std::vector<float> pcpVec(5);
    std::vector<float> scaledClusterAngles(this->m_nLink * m_numTaps * 4);
    std::vector<float> linkGain(this->m_nLink, 1.0f);
    // Complete accepted uploads before any local source is destroyed on error.
    gpu3gppchan::detail::ScopedStreamCompletion completeLocalUploads{this->m_strm};
    for (uint32_t linkIdx = 0; linkIdx < this->m_nLink; ++linkIdx) {
        for (uint8_t angleIdx = 0; angleIdx < 4; ++angleIdx) {
            if (!desiredSpreads[angleIdx]->empty()) {
                rayAngleScales[linkIdx * 4 + angleIdx] = static_cast<float>(
                    scaleForDesiredClusterSpread(
                        m_dpa, m_numTaps, dpaColumns[angleIdx],
                        (*desiredSpreads[angleIdx])[linkIdx]));
            }
        }
    }

    /*-------------------   calculate FIR based on cdl config   -------------------*/
    // buffer for FIR filter 
    // Example:
    // Assume:
    //   m_numTaps = 4
    //   m_dpa = {
    //       0.1, -10, 0, 0, 0, 0,  // Delay (us), Power (dB), and unused values for tap 1
    //       0.3, -20, 0, 0, 0, 0,  // Delay (us), Power (dB), and unused values for tap 2
    //       0.31, -15, 0, 0, 0, 0, // Delay (us), Power (dB), and unused values for tap 3
    //       1.0, -25, 0, 0, 0, 0   // Delay (us), Power (dB), and unused values for tap 4
    //   };
    //
    //   m_f_samp = 1e6             // Sampling frequency in Hz
    //   m_delaySpread = 1.0        // Scaling factor for delay spread
    //
    // Output:
    //   m_firNzIdx = {1, 3, 10}    // Unique FIR indices corresponding to delays
    //   m_firNzPw = {10^-1, 10^-2, 10^-1.5, 10^-2.5} // individual power for each tap
    //   m_firNzTapMap = {0, 1, 1, 2}
    //     - Maps each original tap to its corresponding FIR index
    //     - Tap indices `1` and `2` will be combined into the same FIR index
    //   m_firNzLen = 3             // Total number of unique non-zero taps in the final CIR
    //
    // Notes:
    //   - The second and third taps are combined into one tap because their delays map to the same FIR index (`3`).
    //   - The final FIR will have **3 unique taps**.

    std::vector<double> pathDelays;
    pathDelays.reserve(m_numTaps);
    for (uint8_t tapIdx = 0; tapIdx < m_numTaps; ++tapIdx) {
        this->m_firNzPw.push_back(std::pow(10.0, m_dpa[tapIdx * 6 + 1] * 0.1f));
        pathDelays.push_back(m_dpa[tapIdx * 6] * 1.0e-9 * this->m_f_samp * m_delaySpread);
    }
    this->configurePathDelays(pathDelays, m_firNzTapMap);

    if (cdlCfg->kFactorDb) {
        // Take the square root before per-ray scaling so small powers do not
        // underflow during division. Keep the original arithmetic when K is absent.
        const float diffuseAmplitudeScale{1.0f / std::sqrt(static_cast<float>(m_nRay))};
        for (std::size_t row{}; row < this->m_firNzPw.size(); ++row) {
            this->m_firNzPw[row] = std::pow(10.0f, m_dpa[row * 6 + 1] * 0.05f) *
                (row == 0 ? 1.0f : diffuseAmplitudeScale);
        }
        gpu3gppchan::detail::validateLosAmplitudes(this->m_firNzPw, m_nRay, *cdlCfg->kFactorDb);
    } else {
        // normalize firPW
        float sum_firNzPw = 0.0f;
        for(auto x : this -> m_firNzPw)
        {
            sum_firNzPw += x;
        }
        // normalization targe: 1/sqrt(nRay)
        sum_firNzPw = 1.0f/sum_firNzPw;
        for(int firNzIdx = 0; firNzIdx < m_numTaps; firNzIdx ++)
        {
            // take sqrt to be multiplied for chan coe
            this -> m_firNzPw[firNzIdx] = sqrt((this -> m_firNzPw[firNzIdx] / m_nRay * sum_firNzPw));
        }
        if (m_LosTap) {
            // D/E tables already split LOS and diffuse power in the first cluster.
            this->m_firNzPw[0] *= std::sqrt(static_cast<float>(m_nRay));
        }

    }
    // setup CDL dynamic descriptor
    m_cdlDynDescrCpu = std::make_unique<cdlDynDescr_t<Tscalar, Tcomplex>>();
    m_cdlDynDescrCpu -> LosTap = m_LosTap;
    m_cdlDynDescrCpu -> angleControlsEnabled = hasAngleControls;
    m_cdlDynDescrCpu -> nTaps = m_numTaps;
    m_cdlDynDescrCpu -> nRay = m_nRay;
    // copy antenna seetings from cdlCfg
    for (int i = 0; i < 5; ++i) {
        m_cdlDynDescrCpu -> bsAntSize[i] = cdlCfg -> bsAntSize[i];
        m_cdlDynDescrCpu -> ueAntSize[i] = cdlCfg -> ueAntSize[i];
    }
    for (int i = 0; i < 4; ++i) {
        m_cdlDynDescrCpu -> bsAntSpacing[i] = cdlCfg -> bsAntSpacing[i];
        m_cdlDynDescrCpu -> ueAntSpacing[i] = cdlCfg -> ueAntSpacing[i];
    }
    for (int i = 0; i < 2; ++i) {
        m_cdlDynDescrCpu -> bsAntPolarAngles[i] = cdlCfg -> bsAntPolarAngles[i];
        m_cdlDynDescrCpu -> ueAntPolarAngles[i] = cdlCfg -> ueAntPolarAngles[i];
    }
    m_cdlDynDescrCpu -> bsAntPattern = cdlCfg -> bsAntPattern;
    m_cdlDynDescrCpu -> ueAntPattern = cdlCfg -> ueAntPattern;
    // copy moving direction
    m_cdlDynDescrCpu -> vDirection[0] = cdlCfg -> vDirection[0] * D2PI;
    m_cdlDynDescrCpu -> vDirection[1] = cdlCfg -> vDirection[1] * D2PI;

    // allocate and copy dpa
    CHECK_CUDAERROR(cudaMalloc((void**) &(m_cdlDynDescrCpu -> dpa), m_numTaps * 6 * sizeof(float)));
    CHECK_CUDAERROR(cudaMemcpyAsync(m_cdlDynDescrCpu -> dpa, m_dpa, m_numTaps * 6 * sizeof(float), cudaMemcpyHostToDevice, this -> m_strm));

    // allocate and copy pcp
    pcpVec[0] = m_pcp[0];
    pcpVec[1] = m_pcp[1];
    pcpVec[2] = m_pcp[2];
    pcpVec[3] = m_pcp[3];
    pcpVec[4] = 1 / sqrt(pow(10, m_pcp[4] * 0.1f));  // pre calculate 1/sqrt(XPR in linear scale) 
    CHECK_CUDAERROR(cudaMalloc((void**) &(m_cdlDynDescrCpu -> pcp), 5 * sizeof(float)));
    CHECK_CUDAERROR(cudaMemcpyAsync(m_cdlDynDescrCpu->pcp, pcpVec.data(),
        pcpVec.size() * sizeof(float), cudaMemcpyHostToDevice, this->m_strm));
    
    // allocate and copy rayOffsetAngles
    CHECK_CUDAERROR(cudaMalloc((void**) &(m_cdlDynDescrCpu -> rayOffsetAngles), 20 * sizeof(float)));
    CHECK_CUDAERROR(cudaMemcpyAsync(m_cdlDynDescrCpu -> rayOffsetAngles, rayOffsetAngles.data(), 20 * sizeof(float), cudaMemcpyHostToDevice, this -> m_strm));

    // Precompute 3GPP TR 38.901 Clause 7.7.5.1 translations and scale factors
    // on the host. The resulting immutable per-link data is uploaded once during
    // construction and consumed directly by the CUDA kernels.
    for (uint32_t linkIdx = 0; linkIdx < this->m_nLink; ++linkIdx) {
        for (uint8_t angleIdx = 0; angleIdx < 4; ++angleIdx) {
            if (!hasAngleControls) {
                for (uint8_t tapIdx = 0; tapIdx < m_numTaps; ++tapIdx) {
                    scaledClusterAngles[(linkIdx * m_numTaps + tapIdx) * 4 + angleIdx] =
                        m_dpa[tapIdx * 6 + dpaColumns[angleIdx]];
                }
                continue;
            }
            // Equations (7.7-5b) through (7.7-5d) use the circular cluster
            // mean from Annex A.4 for all four angle types. Annex A.5 defines
            // the smallest scale yielding the requested Annex A.3 RMS cluster
            // angular spread; it is not restricted to the table examples.
            const double modelMean = clusterMean(m_dpa, m_numTaps, dpaColumns[angleIdx]);
            const double scale = rayAngleScales[linkIdx * 4 + angleIdx];
            const double intermediateMean = scaledClusterMean(
                m_dpa, m_numTaps, dpaColumns[angleIdx], modelMean, scale);
            const double desiredMean = desiredMeans[angleIdx]->empty()
                ? modelMean
                : (*desiredMeans[angleIdx])[linkIdx];
            for (uint8_t tapIdx = 0; tapIdx < m_numTaps; ++tapIdx) {
                const double modelAngle = m_dpa[tapIdx * 6 + dpaColumns[angleIdx]];
                const double intermediateAngle =
                    scale * wrapTo180(modelAngle - modelMean) + modelMean;
                scaledClusterAngles[(linkIdx * m_numTaps + tapIdx) * 4 + angleIdx] =
                    static_cast<float>(intermediateAngle - intermediateMean + desiredMean);
            }
        }
    }
    for (uint32_t linkIdx = 0; linkIdx < this->m_nLink; ++linkIdx) {
        if (!cdlCfg->externalPathlossDb.empty()) {
            linkGain[linkIdx] = powf(10.0f, -cdlCfg->externalPathlossDb[linkIdx] / 20.0f);
        }
    }
    CUdeviceptr scaledClusterAnglesGpu{};
    CUdeviceptr rayAngleScalesGpu{};
    CUdeviceptr linkGainGpu{};
    CHECK_CURESULT(cuMemAlloc(&scaledClusterAnglesGpu, scaledClusterAngles.size() * sizeof(float)));
    m_cdlDynDescrCpu->scaledClusterAngles = reinterpret_cast<float*>(scaledClusterAnglesGpu);
    CHECK_CURESULT(cuMemcpyHtoDAsync(
        scaledClusterAnglesGpu, scaledClusterAngles.data(),
        scaledClusterAngles.size() * sizeof(float), reinterpret_cast<CUstream>(this->m_strm)));
    CHECK_CURESULT(cuMemAlloc(&rayAngleScalesGpu, rayAngleScales.size() * sizeof(float)));
    m_cdlDynDescrCpu->rayAngleScales = reinterpret_cast<float*>(rayAngleScalesGpu);
    CHECK_CURESULT(cuMemcpyHtoDAsync(
        rayAngleScalesGpu, rayAngleScales.data(), rayAngleScales.size() * sizeof(float), reinterpret_cast<CUstream>(this->m_strm)));
    CHECK_CURESULT(cuMemAlloc(&linkGainGpu, linkGain.size() * sizeof(float)));
    m_cdlDynDescrCpu->linkGain = reinterpret_cast<float*>(linkGainGpu);
    CHECK_CURESULT(cuMemcpyHtoDAsync(
        linkGainGpu, linkGain.data(), linkGain.size() * sizeof(float), reinterpret_cast<CUstream>(this->m_strm)));
    // pcpVec and the vectors above are locals; finish their uploads before
    // they can go out of scope.
    completeLocalUploads.complete();

    // allocate and copy index map
    CHECK_CUDAERROR(cudaMalloc((void**) &(m_cdlDynDescrCpu -> firNzTapMap), m_numTaps * sizeof(uint16_t)));
    CHECK_CUDAERROR(cudaMemcpyAsync(m_cdlDynDescrCpu -> firNzTapMap, m_firNzTapMap.data(), m_numTaps * sizeof(uint16_t), cudaMemcpyHostToDevice, this -> m_strm));

    // for curand states
    CHECK_CURANDERROR(curandCreateGeneratorHost(&m_Rng, CURAND_RNG_PSEUDO_DEFAULT));
    CHECK_CURANDERROR(curandSetPseudoRandomGeneratorSeed(m_Rng, randSeed)); //random seed applied here
    // allocate memory for random phi
    m_randPhiSizePerLink = 4 * m_numTaps * m_nRay;
    CHECK_CUDAERROR(cudaMalloc((void**) &(m_cdlDynDescrCpu -> phiRand), this -> m_nLink * sizeof(Tscalar*)));
    this -> m_gpuDataUsageByte += this -> m_nLink * sizeof(Tscalar*);
    m_h_devicePhiRandPerLinkPtr = std::make_unique<Tscalar*[]>(this->m_nLink);
    for(uint32_t linkIdx = 0; linkIdx < this -> m_nLink; linkIdx ++)
    {
        CHECK_CUDAERROR(cudaMalloc((void**) &(m_h_devicePhiRandPerLinkPtr[linkIdx]), m_randPhiSizePerLink * sizeof(Tscalar)));
        this -> m_gpuDataUsageByte += m_randPhiSizePerLink * sizeof(Tscalar);
    }
    CHECK_CUDAERROR(cudaMemcpyAsync(m_cdlDynDescrCpu -> phiRand, m_h_devicePhiRandPerLinkPtr.get(), this -> m_nLink * sizeof(Tscalar*), cudaMemcpyHostToDevice, this -> m_strm));

    // allocate memory for ray coupling
    m_randRayCouplingSizePerLink = m_numTaps * m_nRay * 4;
    CHECK_CUDAERROR(cudaMalloc((void**) &(m_cdlDynDescrCpu -> rayCouplingRand), this -> m_nLink * sizeof(uint16_t*)));
    this -> m_gpuDataUsageByte += this -> m_nLink * sizeof(uint16_t*);
    m_h_deviceRayCouplingRandPerLinkPtr = std::make_unique<uint16_t*[]>(this->m_nLink);
    for(uint32_t linkIdx = 0; linkIdx < this -> m_nLink; linkIdx ++)
    {
        CHECK_CUDAERROR(cudaMalloc((void**) &(m_h_deviceRayCouplingRandPerLinkPtr[linkIdx]), m_randRayCouplingSizePerLink * sizeof(uint16_t)));
        this -> m_gpuDataUsageByte += m_randRayCouplingSizePerLink * sizeof(uint16_t);
    }
    CHECK_CUDAERROR(cudaMemcpyAsync(m_cdlDynDescrCpu -> rayCouplingRand, m_h_deviceRayCouplingRandPerLinkPtr.get(), this -> m_nLink * sizeof(uint16_t*), cudaMemcpyHostToDevice, this -> m_strm));

    // allocate long term parameters
    const auto multi5Elements = gpu3gppchan::detail::checkedElementCount(
        {this->m_nLink, this->m_nUeAnt, this->m_nBsAnt, m_numTaps, m_nRay}, sizeof(Tcomplex));
    const auto directionElements = gpu3gppchan::detail::checkedElementCount(
        {this->m_nLink, this->m_nUeAnt, m_numTaps, m_nRay}, sizeof(Tscalar));
    CHECK_CUDAERROR(cudaMalloc((void**) &(m_cdlDynDescrCpu -> multi5Term), size_t{multi5Elements} * sizeof(Tcomplex)));
    CHECK_CUDAERROR(cudaMalloc((void**) &(m_cdlDynDescrCpu -> rheadVbar), size_t{directionElements} * sizeof(Tscalar)));

    this -> setup();  // call setup in base class

    // copy dyndescriptor to GPU
    CHECK_CUDAERROR(cudaMalloc((void**)&(m_cdlDynDescrGpu), sizeof(cdlDynDescr_t<Tscalar, Tcomplex>)));
    this -> m_gpuDataUsageByte += sizeof(cdlDynDescr_t<Tscalar, Tcomplex>);
    CHECK_CUDAERROR(cudaMemcpyAsync(m_cdlDynDescrGpu, m_cdlDynDescrCpu.get(),
        sizeof(cdlDynDescr_t<Tscalar, Tcomplex>), cudaMemcpyHostToDevice, this->m_strm));

    // initialization
    reset();

    CHECK_CURESULT(cuStreamSynchronize(this -> m_strm)); // finish constructor
    // check if any errors in creating CDL channel class
    cudaError_t cuda_error = cudaGetLastError();
    if(cuda_error != cudaSuccess) 
    {
        CHECK_CUDAERROR(cuda_error);
    }
}

template <typename Tscalar, typename Tcomplex> 
cdlChan<Tscalar, Tcomplex>::~cdlChan() noexcept
{
    releaseOwnedResources();
}

template <typename Tscalar, typename Tcomplex>
void cdlChan<Tscalar, Tcomplex>::releaseOwnedResources() noexcept
{
    if (m_cdlDynDescrCpu != nullptr)
    {
        CHECK_CURESULT_NOEXCEPT(cuStreamSynchronize(this->m_strm));
    }
    if (m_h_devicePhiRandPerLinkPtr != nullptr)
    {
        for (uint32_t linkIdx = 0; linkIdx < this->m_nLink; ++linkIdx)
        {
            gpu3gppchan::detail::releaseDevice(m_h_devicePhiRandPerLinkPtr[linkIdx]);
        }
        m_h_devicePhiRandPerLinkPtr.reset();
    }
    if (m_h_deviceRayCouplingRandPerLinkPtr != nullptr)
    {
        for (uint32_t linkIdx = 0; linkIdx < this->m_nLink; ++linkIdx)
        {
            gpu3gppchan::detail::releaseDevice(m_h_deviceRayCouplingRandPerLinkPtr[linkIdx]);
        }
        m_h_deviceRayCouplingRandPerLinkPtr.reset();
    }
    if (m_cdlDynDescrCpu != nullptr)
    {
        gpu3gppchan::detail::releaseDevice(m_cdlDynDescrCpu->phiRand);
        gpu3gppchan::detail::releaseDevice(m_cdlDynDescrCpu->rayCouplingRand);
        gpu3gppchan::detail::releaseDevice(m_cdlDynDescrCpu->dpa);
        gpu3gppchan::detail::releaseDevice(m_cdlDynDescrCpu->pcp);
        gpu3gppchan::detail::releaseDevice(m_cdlDynDescrCpu->firNzTapMap);
        gpu3gppchan::detail::releaseDevice(m_cdlDynDescrCpu->rayOffsetAngles);
        gpu3gppchan::detail::releaseDriverDevice(m_cdlDynDescrCpu->scaledClusterAngles);
        gpu3gppchan::detail::releaseDriverDevice(m_cdlDynDescrCpu->rayAngleScales);
        gpu3gppchan::detail::releaseDriverDevice(m_cdlDynDescrCpu->linkGain);
        gpu3gppchan::detail::releaseDevice(m_cdlDynDescrCpu->multi5Term);
        gpu3gppchan::detail::releaseDevice(m_cdlDynDescrCpu->rheadVbar);
        m_cdlDynDescrCpu.reset();
    }
    if (m_Rng != nullptr)
    {
        const auto status = curandDestroyGenerator(m_Rng);
        if (status != CURAND_STATUS_SUCCESS)
        {
            fprintf(stderr, "cuRAND cleanup error: %d\n", static_cast<int>(status));
        }
        m_Rng = nullptr;
    }
    gpu3gppchan::detail::releaseDevice(m_cdlDynDescrGpu);
}

template <typename Tscalar, typename Tcomplex> 
void cdlChan<Tscalar, Tcomplex>::updateTapPathRand() // curand does not support half precision yet
{
    const uint32_t stagingLinks = std::min(
        this->m_nLink, gpu3gppchan::detail::randomStagingLinkCapacity);
    const auto totalElements = gpu3gppchan::detail::checkedElementCount(
        {stagingLinks, m_randPhiSizePerLink}, std::max(sizeof(float), sizeof(Tscalar)));
    std::vector<float> hostRandomPhiFloat(totalElements);
    std::vector<Tscalar> hostRandomNumbersHalf;
    const bool halfPrecision = typeid(Tcomplex) == typeid(__half2);
    if (halfPrecision)
    {
        hostRandomNumbersHalf.resize(totalElements);
    }
    else if (typeid(Tcomplex) != typeid(cuComplex))
    {
        throw std::invalid_argument("Unsupported channel sample data type");
    }
    // Reuse bounded staging only after its previous uploads have completed.
    for (uint32_t first = 0; first < this->m_nLink; first += stagingLinks)
    {
        const uint32_t last = first + std::min(stagingLinks, this->m_nLink - first);
        gpu3gppchan::detail::ScopedStreamCompletion uploads{this->m_strm};
        for (uint32_t linkIdx = first; linkIdx < last; ++linkIdx)
        {
            const size_t offset = size_t{linkIdx - first} * m_randPhiSizePerLink;
            float* random = hostRandomPhiFloat.data() + offset;
            CHECK_CURANDERROR(curandGenerateUniform(m_Rng, random, m_randPhiSizePerLink));
            for (uint32_t i = 0; i < m_randPhiSizePerLink; ++i)
            {
                random[i] = 2 * M_PI * (random[i] - 0.5);  // random between [-pi, pi)
                if (halfPrecision)
                {
                    hostRandomNumbersHalf[offset + i] = __float2half(random[i]);
                }
            }
            const void* source = halfPrecision
                ? static_cast<const void*>(hostRandomNumbersHalf.data() + offset)
                : static_cast<const void*>(random);
            CHECK_CURESULT(cuMemcpyHtoDAsync(
                reinterpret_cast<CUdeviceptr>(m_h_devicePhiRandPerLinkPtr[linkIdx]), source,
                size_t{m_randPhiSizePerLink} * sizeof(Tscalar), this->m_strm));
        }
        uploads.complete();
    }
}

template <typename Tscalar, typename Tcomplex> 
void cdlChan<Tscalar, Tcomplex>::updateRayCouplingRand() // curand does not support half precision yet
{
    std::vector<float> hostRandFloat(m_randRayCouplingSizePerLink);
    const uint32_t stagingLinks = std::min(
        this->m_nLink, gpu3gppchan::detail::randomStagingLinkCapacity);
    const auto totalElements = gpu3gppchan::detail::checkedElementCount(
        {stagingLinks, m_randRayCouplingSizePerLink}, sizeof(uint16_t));
    std::vector<uint16_t> sequence(totalElements);
    for (uint32_t first = 0; first < this->m_nLink; first += stagingLinks)
    {
        const uint32_t last = first + std::min(stagingLinks, this->m_nLink - first);
        gpu3gppchan::detail::ScopedStreamCompletion uploads{this->m_strm};
        for (uint32_t linkIdx = first; linkIdx < last; ++linkIdx)
        {
            CHECK_CURANDERROR(curandGenerateUniform(m_Rng, hostRandFloat.data(), m_randRayCouplingSizePerLink));
            const size_t offset = size_t{linkIdx - first} * m_randRayCouplingSizePerLink;
            for (uint32_t tapIdx = 0; tapIdx < m_numTaps * 4; ++tapIdx)
            {
                uint16_t* currentSeq = sequence.data() + offset + tapIdx * m_nRay;
                for (uint16_t j = 0; j < m_nRay; ++j)
                {
                    currentSeq[j] = j;
                }
                for (int j = m_nRay - 1; j > 0; --j)
                {
                    // cuRAND includes 1.0f; the shuffle index must remain in [0, j].
                    const auto k = std::min<uint16_t>(static_cast<uint16_t>(j),
                        static_cast<uint16_t>(hostRandFloat[j + tapIdx * m_nRay] * (j + 1)));
                    std::swap(currentSeq[j], currentSeq[k]);
                }
            }
            CHECK_CURESULT(cuMemcpyHtoDAsync(
                reinterpret_cast<CUdeviceptr>(m_h_deviceRayCouplingRandPerLinkPtr[linkIdx]), sequence.data() + offset,
                size_t{m_randRayCouplingSizePerLink} * sizeof(uint16_t), this->m_strm));
        }
        uploads.complete();
    }
}

template <typename Tscalar, typename Tcomplex> 
void cdlChan<Tscalar, Tcomplex>::genTimeChan()
{
    // generate time domain channel
    this -> m_args[2] = &m_cdlDynDescrGpu;
    this -> m_gridDim = {this -> m_nLink, this -> m_fastFadingDynDescrCpu->nBatch, 1};
    this -> m_blockDim = {this -> m_firNzLen, static_cast<uint32_t>(this -> m_nBsAnt / this -> m_scaleBsAntTimeChan), static_cast<uint32_t>(this -> m_nUeAnt / this -> m_scaleUeAntTimeChan)};
    CHECK_CUDAERROR(cudaGetFuncBySymbol(&(this -> m_functionPtr), reinterpret_cast<void*>(genCdlTimeChanCoeKernel<Tscalar, Tcomplex>)));

    CUresult status = cuLaunchKernel(
        this->m_functionPtr,          // Kernel function pointer
        this->m_gridDim.x,            // Grid dimension (x)
        this->m_gridDim.y,            // Grid dimension (y)
        this->m_gridDim.z,            // Grid dimension (z)
        this->m_blockDim.x,           // Block dimension (x)
        this->m_blockDim.y,           // Block dimension (y)
        this->m_blockDim.z,           // Block dimension (z)
        0,                            // Shared memory size
        this->m_strm,                 // CUDA stream
        this->m_args,                 // Kernel arguments
        nullptr                       // Extra arguments
    );
    CHECK_CURESULT(status);
    this -> m_args[2] = &(this -> m_enableSwapTxRx);

    // normalize the cdl time channel per TTI if macro ENABLE_NORMALIZATION_ is defined, not used by default
    #ifdef ENABLE_NORMALIZATION_
    this -> m_gridDim = {1,1,1};
    this -> m_blockDim = {THREADS_PER_BLOCK_NORMALIZATION_, 1, 1};
    CHECK_CUDAERROR(cudaGetFuncBySymbol(&(this -> m_functionPtr), reinterpret_cast<void*>(normalizeTimeChan<Tscalar, Tcomplex>)));
    
    status = cuLaunchKernel(
        this->m_functionPtr,          // Kernel function pointer
        this->m_gridDim.x,            // Grid dimension (x)
        this->m_gridDim.y,            // Grid dimension (y)
        this->m_gridDim.z,            // Grid dimension (z)
        this->m_blockDim.x,           // Block dimension (x)
        this->m_blockDim.y,           // Block dimension (y)
        this->m_blockDim.z,           // Block dimension (z)
        0,                            // Shared memory size
        this->m_strm,                 // CUDA stream
        this->m_args,                 // Kernel arguments
        nullptr                       // Extra arguments
    );
    CHECK_CURESULT(status);
    #endif
}

template <typename Tscalar, typename Tcomplex> 
void cdlChan<Tscalar, Tcomplex>::run(double refTime0, uint8_t enableSwapTxRx, uint8_t txColumnMajorInd)
{
    this -> genChanProcSig(refTime0, enableSwapTxRx, txColumnMajorInd);  // cuda stream synchornize within
}

template <typename Tscalar, typename Tcomplex> 
void cdlChan<Tscalar, Tcomplex>::reset()
{
    this -> m_chanValid = false; // new random realization, cached channel no longer valid
    this -> m_args[2] = &m_cdlDynDescrGpu;
    updateTapPathRand(); // cuda stream synchornize within
    updateRayCouplingRand(); // cuda stream synchornize within
    this -> m_gridDim = {this -> m_nLink, 1, 1};
    // reduce number of threads per thread block due to high register usage in genCdlMulti5TermsKernel
    const uint32_t bs_ant_threads = this -> m_nBsAnt / this -> m_scaleBsAntTimeChan;
    const uint32_t ue_ant_threads = this -> m_nUeAnt / this -> m_scaleUeAntTimeChan;
    this -> m_blockDim = {m_numTaps, bs_ant_threads, ue_ant_threads};
    if (bs_ant_threads > 1)
    {
        this -> m_blockDim.y = bs_ant_threads / 2;
    }
    else if (ue_ant_threads > 1)
    {
        this -> m_blockDim.z = ue_ant_threads / 2;
    }
    CHECK_CUDAERROR(cudaGetFuncBySymbol(&(this -> m_functionPtr), reinterpret_cast<void*>(genCdlMulti5TermsKernel<Tscalar, Tcomplex>)));

    CUresult status = cuLaunchKernel(
        this->m_functionPtr,          // Kernel function pointer
        this->m_gridDim.x,            // Grid dimension (x)
        this->m_gridDim.y,            // Grid dimension (y)
        this->m_gridDim.z,            // Grid dimension (z)
        this->m_blockDim.x,           // Block dimension (x)
        this->m_blockDim.y,           // Block dimension (y)
        this->m_blockDim.z,           // Block dimension (z)
        0,                            // Shared memory size
        this->m_strm,                 // CUDA stream
        this->m_args,                 // Kernel arguments
        nullptr                       // Extra arguments
    );
    CHECK_CURESULT(status);
    this -> m_args[2] = &(this -> m_enableSwapTxRx);
}

template <typename Tscalar, typename Tcomplex> 
void cdlChan<Tscalar, Tcomplex>::saveCdlChanToH5File(const std::string & padFileNameEnding)
{
    if (!this->m_chanValid) {
        throw std::logic_error("Channel coefficients are invalid; call run() successfully before saving");
    }
    CHECK_CURESULT(cuStreamSynchronize(this -> m_strm));
    std::string profileSuffix;
    if (m_cdlCfg->kFactorDb) {
        profileSuffix += gpu3gppchan::detail::kFactorDumpSuffix(*m_cdlCfg->kFactorDb);
    }
    std::string outFilename = "cdlChan_" + std::to_string(this -> m_nCell) + "cell" + std::to_string(this -> m_nUe)+ "Ue_" + std::to_string(this -> m_nBsAnt) + "x" + std::to_string(this -> m_nUeAnt) + "_" + m_delayProfile + gpu3gppchan::detail::delaySpreadDumpString(m_delaySpread) + "_dopp" + std::to_string(int(this -> m_maxDopplerShift)) + "_cfo" + std::to_string(int(this -> m_cfoHz)) + "_runMode" + std::to_string(this -> m_runMode) + "_freqConvert" + std::to_string(this -> m_freqConvertType) + "_scSampling" + std::to_string(this -> m_scSampling) + (typeid(Tcomplex) == typeid(__half2) ? "_FP16" : "_FP32") + "_swap" + std::to_string(this -> m_enableSwapTxRx) + profileSuffix + padFileNameEnding + ".h5";
    // Initialize HDF5
    hid_t cdlH5File = H5Fcreate(outFilename.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT); // non empty existing file will be overwritten
    if (cdlH5File < 0)
    {
        throw std::runtime_error("Failed to create HDF5 output file");
    }
    const gpu3gppchan::detail::ScopedHdf5Handle fileGuard{cdlH5File, H5Fclose};
    
    // Create a compound datatype based on Tcomplex datatype
    hid_t complexDataType = H5Tcreate(H5T_COMPOUND, sizeof(Tcomplex));
    const gpu3gppchan::detail::ScopedHdf5Handle complexDataTypeGuard{complexDataType, H5Tclose};
    hid_t fp16Type        = generate_native_HDF5_fp16_type();
    const gpu3gppchan::detail::ScopedHdf5Handle fp16TypeGuard{fp16Type, H5Tclose};
    if(typeid(Tcomplex) == typeid(__half2))
    {
        CHECK_HDF5(H5Tinsert(complexDataType, "re", HOFFSET(__half2, x), fp16Type));
        CHECK_HDF5(H5Tinsert(complexDataType, "im", HOFFSET(__half2, y), fp16Type));
    }
    else if(typeid(Tcomplex) == typeid(cuComplex))
    {
        CHECK_HDF5(H5Tinsert(complexDataType, "re", HOFFSET(cuComplex, x), H5T_NATIVE_FLOAT));
        CHECK_HDF5(H5Tinsert(complexDataType, "im", HOFFSET(cuComplex, y), H5T_NATIVE_FLOAT));
    }
    else
    {
        throw std::invalid_argument("Unsupported channel sample data type");
    }
    
    // Create a dataset in the HDF5 file to store the data. TOOD: currently all 1D array
    uint8_t rank = 1;
    hsize_t dims[1] = {0};

    CHECK_CURESULT(cuStreamSynchronize(this -> m_strm)); // sync stream to ensure processing done
    
    // save common dataset for fast fading
    this -> saveChanToH5File(cdlH5File, complexDataType);
    // save random numbers used to generate cdl channel, each link saved as a dataset
    dims[0] = m_randPhiSizePerLink;
    for(uint32_t linkIdx = 0; linkIdx < this -> m_nLink; linkIdx ++)
    {
        std::string phiRandLinkIdxStr = "phiRandLink" + std::to_string(linkIdx);
        writeHdf5DatasetFromGpu<Tscalar>(cdlH5File, phiRandLinkIdxStr.c_str(), typeid(Tcomplex) == typeid(__half2) ? fp16Type : H5T_IEEE_F32LE, m_h_devicePhiRandPerLinkPtr[linkIdx], dims, rank);
    }
    // save random ray coupling used to generate cdl channel, each link saved as a dataset
    dims[0] = m_randRayCouplingSizePerLink;
    for(uint32_t linkIdx = 0; linkIdx < this -> m_nLink; linkIdx ++)
    {
        std::string rayCouplingRandLinkIdxStr = "rayCouplingRandLink" + std::to_string(linkIdx);
        writeHdf5DatasetFromGpu<uint16_t>(cdlH5File, rayCouplingRandLinkIdxStr.c_str(), H5T_STD_U16LE, m_h_deviceRayCouplingRandPerLinkPtr[linkIdx], dims, rank);
    }

    dims[0] = m_firNzTapMap.size();
    writeHdf5DatasetFromGpu<uint16_t>(cdlH5File, "firNzTapMap", H5T_STD_U16LE, m_cdlDynDescrCpu -> firNzTapMap, dims, rank);

    // Save the complete angle realization used by the CUDA kernel.  The host-side
    // copies are intentionally made only in this explicit debug-dump path, after
    // the channel stream has been synchronized above.
    constexpr uint8_t nAngleComponents = 4;
    const uint8_t dpaColumns[nAngleComponents] = {2, 3, 4, 5};
    const std::vector<float>* requestedMeans[nAngleComponents] = {
        &m_cdlCfg->desiredAoaDeg, &m_cdlCfg->desiredAodDeg,
        &m_cdlCfg->desiredZoaDeg, &m_cdlCfg->desiredZodDeg};
    const std::vector<float>* requestedSpreads[nAngleComponents] = {
        &m_cdlCfg->desiredAsaDeg, &m_cdlCfg->desiredAsdDeg,
        &m_cdlCfg->desiredZsaDeg, &m_cdlCfg->desiredZsdDeg};
    const std::vector<float> raySpreadFactors = {
        m_pcp[0], m_pcp[1], m_pcp[2], m_pcp[3]};
    const float notRequested = std::numeric_limits<float>::quiet_NaN();

    std::vector<float> modelClusterAngles(m_numTaps * nAngleComponents);
    std::vector<float> clusterPowers(m_numTaps);
    for (uint8_t tapIdx = 0; tapIdx < m_numTaps; ++tapIdx) {
        clusterPowers[tapIdx] = powf(10.0f, m_dpa[tapIdx * 6 + 1] * 0.1f);
        for (uint8_t angleIdx = 0; angleIdx < nAngleComponents; ++angleIdx) {
            modelClusterAngles[tapIdx * nAngleComponents + angleIdx] =
                m_dpa[tapIdx * 6 + dpaColumns[angleIdx]];
        }
    }

    std::vector<float> requestedClusterMeans(this->m_nLink * nAngleComponents, notRequested);
    std::vector<float> requestedClusterSpreads(this->m_nLink * nAngleComponents, notRequested);
    for (uint32_t linkIdx = 0; linkIdx < this->m_nLink; ++linkIdx) {
        for (uint8_t angleIdx = 0; angleIdx < nAngleComponents; ++angleIdx) {
            if (!requestedMeans[angleIdx]->empty()) {
                requestedClusterMeans[linkIdx * nAngleComponents + angleIdx] =
                    (*requestedMeans[angleIdx])[linkIdx];
            }
            if (!requestedSpreads[angleIdx]->empty()) {
                requestedClusterSpreads[linkIdx * nAngleComponents + angleIdx] =
                    (*requestedSpreads[angleIdx])[linkIdx];
            }
        }
    }

    std::vector<float> scaledClusterAngles(this->m_nLink * m_numTaps * nAngleComponents);
    std::vector<float> rayAngleScales(this->m_nLink * nAngleComponents);
    CHECK_CURESULT(cuMemcpyDtoH(
        scaledClusterAngles.data(),
        reinterpret_cast<CUdeviceptr>(m_cdlDynDescrCpu->scaledClusterAngles),
        scaledClusterAngles.size() * sizeof(float)));
    CHECK_CURESULT(cuMemcpyDtoH(
        rayAngleScales.data(),
        reinterpret_cast<CUdeviceptr>(m_cdlDynDescrCpu->rayAngleScales),
        rayAngleScales.size() * sizeof(float)));

    std::vector<float> rayAngles(
        this->m_nLink * m_numTaps * m_nRay * nAngleComponents);
    const auto wrapTo180Float = [](const float angleDeg) {
        float wrapped = fmodf(angleDeg + 180.0f, 360.0f);
        if (wrapped <= 0.0f) {
            wrapped += 360.0f;
        }
        return wrapped - 180.0f;
    };
    const auto clipZenithFloat = [](const float angleDeg) {
        return fminf(180.0f, fmaxf(0.0f, angleDeg));
    };
    for (uint32_t linkIdx = 0; linkIdx < this->m_nLink; ++linkIdx) {
        std::vector<uint16_t> rayCoupling(m_randRayCouplingSizePerLink);
        CHECK_CURESULT(cuMemcpyDtoH(
            rayCoupling.data(),
            reinterpret_cast<CUdeviceptr>(m_h_deviceRayCouplingRandPerLinkPtr[linkIdx]),
            rayCoupling.size() * sizeof(uint16_t)));
        for (uint8_t tapIdx = 0; tapIdx < m_numTaps; ++tapIdx) {
            for (uint16_t rayIdx = 0; rayIdx < m_nRay; ++rayIdx) {
                const uint32_t couplingOffset = tapIdx * nAngleComponents * m_nRay + rayIdx;
                const uint32_t outputOffset =
                    ((linkIdx * m_numTaps + tapIdx) * m_nRay + rayIdx) * nAngleComponents;
                const uint32_t clusterOffset =
                    (linkIdx * m_numTaps + tapIdx) * nAngleComponents;
                const uint16_t couplingOffsets[nAngleComponents] = {
                    static_cast<uint16_t>(m_nRay), 0,
                    static_cast<uint16_t>(3 * m_nRay), static_cast<uint16_t>(2 * m_nRay)};
                for (uint8_t angleIdx = 0; angleIdx < nAngleComponents; ++angleIdx) {
                    float angleDeg = scaledClusterAngles[clusterOffset + angleIdx] +
                        ((m_LosTap && tapIdx == 0) ? 0.0f : raySpreadFactors[angleIdx]) *
                        rayOffsetAngles[rayCoupling[couplingOffset + couplingOffsets[angleIdx]]];
                    if (m_cdlDynDescrCpu->angleControlsEnabled) {
                        angleDeg = angleIdx < kZoa ? wrapTo180Float(angleDeg)
                                                   : clipZenithFloat(angleDeg);
                    }
                    rayAngles[outputOffset + angleIdx] = angleDeg;
                }
            }
        }
    }

    // save cdlCfg, data saved on CPU; create a compound data type for cdlConfig_t
    if (m_cdlCfg->kFactorDb) {
        const float requestedK{*m_cdlCfg->kFactorDb};
        const hsize_t scalarDims[] = {1};
        gpu3gppchan::detail::writeHdf5DatasetFromHost(
            cdlH5File, "kFactorDb", H5T_IEEE_F32LE, &requestedK, scalarDims, 1);
    }
    hid_t compType = H5Tcreate(H5T_COMPOUND, sizeof(cdlConfig_t));
    const gpu3gppchan::detail::ScopedHdf5Handle compTypeGuard{compType, H5Tclose};
    CHECK_HDF5(H5Tinsert(compType, "delayProfile", HOFFSET(cdlConfig_t, delayProfile), H5T_NATIVE_CHAR));
    CHECK_HDF5(H5Tinsert(compType, "delaySpread", HOFFSET(cdlConfig_t, delaySpread), H5T_IEEE_F32LE));
    CHECK_HDF5(H5Tinsert(compType, "maxDopplerShift", HOFFSET(cdlConfig_t, maxDopplerShift), H5T_IEEE_F32LE));
    CHECK_HDF5(H5Tinsert(compType, "f_samp", HOFFSET(cdlConfig_t, f_samp), H5T_IEEE_F32LE));
    CHECK_HDF5(H5Tinsert(compType, "nCell", HOFFSET(cdlConfig_t, nCell), H5T_STD_U16LE));
    CHECK_HDF5(H5Tinsert(compType, "nUe", HOFFSET(cdlConfig_t, nUe), H5T_STD_U16LE));
    CHECK_HDF5(H5Tinsert(compType, "bsAntPattern", HOFFSET(cdlConfig_t, bsAntPattern), H5T_NATIVE_UCHAR));
    CHECK_HDF5(H5Tinsert(compType, "ueAntPattern", HOFFSET(cdlConfig_t, ueAntPattern), H5T_NATIVE_UCHAR));
    CHECK_HDF5(H5Tinsert(compType, "fBatch", HOFFSET(cdlConfig_t, fBatch), H5T_STD_U32LE));
    CHECK_HDF5(H5Tinsert(compType, "numRay", HOFFSET(cdlConfig_t, numRay), H5T_STD_U16LE));
    CHECK_HDF5(H5Tinsert(compType, "cfoHz", HOFFSET(cdlConfig_t, cfoHz), H5T_IEEE_F32LE));
    CHECK_HDF5(H5Tinsert(compType, "delay", HOFFSET(cdlConfig_t, delay), H5T_IEEE_F32LE));
    CHECK_HDF5(H5Tinsert(compType, "sigLenPerAnt", HOFFSET(cdlConfig_t, sigLenPerAnt), H5T_STD_U32LE));
    CHECK_HDF5(H5Tinsert(compType, "N_sc", HOFFSET(cdlConfig_t, N_sc), H5T_STD_U16LE));
    CHECK_HDF5(H5Tinsert(compType, "N_sc_Prbg", HOFFSET(cdlConfig_t, N_sc_Prbg), H5T_STD_U16LE));
    CHECK_HDF5(H5Tinsert(compType, "scSpacingHz", HOFFSET(cdlConfig_t, scSpacingHz), H5T_IEEE_F32LE));
    CHECK_HDF5(H5Tinsert(compType, "freqConvertType", HOFFSET(cdlConfig_t, freqConvertType), H5T_NATIVE_CHAR));
    CHECK_HDF5(H5Tinsert(compType, "scSampling", HOFFSET(cdlConfig_t, scSampling), H5T_NATIVE_CHAR));
    CHECK_HDF5(H5Tinsert(compType, "runMode", HOFFSET(cdlConfig_t, runMode), H5T_NATIVE_CHAR));
    CHECK_HDF5(H5Tinsert(compType, "procSigFreq", HOFFSET(cdlConfig_t, procSigFreq), H5T_NATIVE_CHAR));
    // H5Tinsert(compType, "batchLen", HOFFSET(cdlConfig_t, batchLen), H5T_STD_U32LE); skip the vector
    // H5Tinsert(compType, "txSigIn", HOFFSET(cdlConfig_t, txSigIn), H5T_STD_U32LE); skip the pointer

    // save cdl config 
    dims[0] = 1;
    gpu3gppchan::detail::writeHdf5DatasetFromHost(
        cdlH5File, "cdlCfg", compType, m_cdlCfg, dims, rank);

    // Lambda to write a vector as a dataset into an HDF5 file
    auto writeVectorDataset = [&](const std::string& name,
        const auto& vec,
        hid_t file,
        hid_t type) {
        const hsize_t vectorDims[] = {vec.size()};
        gpu3gppchan::detail::writeHdf5DatasetFromHost(
            file, name.c_str(), type, vec.data(), vectorDims, 1);
    };

    auto writeArrayDataset = [&](const std::string& name,
        const auto& values,
        const std::vector<hsize_t>& arrayDims,
        hid_t type) {
        gpu3gppchan::detail::writeHdf5DatasetFromHost(
            cdlH5File, name.c_str(), type, values.data(), arrayDims.data(),
            static_cast<uint8_t>(arrayDims.size()));
    };

    // cdl*Angle datasets use the component order [AOA, AOD, ZOA, ZOD], in degrees.
    // cdlRayAnglesDeg is the final per-ray value after ray coupling and, when
    // controls are enabled, the Clause 7.7.5.1 wrap/clip operation.
    writeArrayDataset("cdlAngleSchemaVersion", std::vector<uint32_t>{1}, {1}, H5T_STD_U32LE);
    writeArrayDataset("cdlAngleControlsEnabled",
        std::vector<uint8_t>{static_cast<uint8_t>(m_cdlDynDescrCpu->angleControlsEnabled)},
        {1}, H5T_STD_U8LE);
    writeArrayDataset("cdlModelClusterAnglesDeg", modelClusterAngles,
        {m_numTaps, nAngleComponents}, H5T_IEEE_F32LE);
    writeArrayDataset("cdlClusterPowersLinear", clusterPowers, {m_numTaps}, H5T_IEEE_F32LE);
    writeArrayDataset("cdlRayOffsetAnglesDeg", rayOffsetAngles, {m_nRay}, H5T_IEEE_F32LE);
    writeArrayDataset("cdlRaySpreadFactorsDeg", raySpreadFactors,
        {nAngleComponents}, H5T_IEEE_F32LE);
    writeArrayDataset("cdlRequestedClusterMeansDeg", requestedClusterMeans,
        {this->m_nLink, nAngleComponents}, H5T_IEEE_F32LE);
    writeArrayDataset("cdlRequestedClusterSpreadsDeg", requestedClusterSpreads,
        {this->m_nLink, nAngleComponents}, H5T_IEEE_F32LE);
    writeArrayDataset("cdlScaledClusterAnglesDeg", scaledClusterAngles,
        {this->m_nLink, m_numTaps, nAngleComponents}, H5T_IEEE_F32LE);
    writeArrayDataset("cdlRayAngleScales", rayAngleScales,
        {this->m_nLink, nAngleComponents}, H5T_IEEE_F32LE);
    writeArrayDataset("cdlRayAnglesDeg", rayAngles,
        {this->m_nLink, m_numTaps, m_nRay, nAngleComponents}, H5T_IEEE_F32LE);
    std::vector<float> requestedExternalPathlossDb(this->m_nLink, notRequested);
    if (!m_cdlCfg->externalPathlossDb.empty()) {
        requestedExternalPathlossDb = m_cdlCfg->externalPathlossDb;
    }
    writeArrayDataset("cdlRequestedExternalPathlossDb", requestedExternalPathlossDb,
        {this->m_nLink}, H5T_IEEE_F32LE);

    writeVectorDataset("vDirection", m_cdlCfg->vDirection, cdlH5File, H5T_IEEE_F32LE);

    // Write TX antenna vectors
    writeVectorDataset("bsAntSize", m_cdlCfg->bsAntSize, cdlH5File, H5T_STD_U16LE); // uint16_t vector
    writeVectorDataset("bsAntSpacing", m_cdlCfg->bsAntSpacing, cdlH5File, H5T_IEEE_F32LE); // float vector
    writeVectorDataset("bsAntPolarAngles", m_cdlCfg->bsAntPolarAngles, cdlH5File, H5T_IEEE_F32LE); // float vector

    // Write RX antenna vectors
    writeVectorDataset("ueAntSize", m_cdlCfg->ueAntSize, cdlH5File, H5T_STD_U16LE); // uint16_t vector
    writeVectorDataset("ueAntSpacing", m_cdlCfg->ueAntSpacing, cdlH5File, H5T_IEEE_F32LE); // float vector
    writeVectorDataset("ueAntPolarAngles", m_cdlCfg->ueAntPolarAngles, cdlH5File, H5T_IEEE_F32LE); // float vector

}

template <typename Tscalar, typename Tcomplex> 
void cdlChan<Tscalar, Tcomplex>::printGpuMemUseMB()
{
    float gpuMemUseMB = this -> m_gpuDataUsageByte / 1024.0f / 1024.0f;
    printf("CDL channel class uses %.2f MB GPU memory. \n", gpuMemUseMB);
}

/*----------------------      begin CUDA kernels        -----------------------------*/
// Device function to calculate mAnt, nAnt, pAnt, and d_bar_rx_u
__device__ inline void findAntLocAndDBar(const uint16_t & u, const uint16_t* __restrict__ AntSize, 
    const float* __restrict__ AntSpacing, 
    const float* __restrict__ antPolarAngles, 
    float* __restrict__ d_bar_u, 
    float& zetaAnt) 
{
    // AntSize order: {M_g, N_g, M, N, P}
    // AntSpacing order: {d_g_h, d_g_v, d_h, d_v}
    const uint16_t m = AntSize[2];
    const uint16_t n = AntSize[3];
    const uint16_t p = AntSize[4];
    uint16_t temp = u / p;

    // Calculate d_bar_rx_u (3D vector)
    d_bar_u[0] = 0.0f;
    const uint32_t panel = temp / (static_cast<uint32_t>(m) * n);
    d_bar_u[1] = (temp % n) * AntSpacing[2] + (panel % AntSize[1]) * AntSpacing[0];
    d_bar_u[2] = (temp / n) % m * AntSpacing[3] + (panel / AntSize[1]) * AntSpacing[1];

    zetaAnt = antPolarAngles[u % p] * D2PI;
}

// Device function to calculate A_dB_3D
__device__ inline float calc_A_dB_3D(float & theta, float & phi) 
{
    // Precomputed constants
    constexpr float inv_theta_3dB2 = 1.0f / (65.0f * D2PI * 65.0f * D2PI); // 1 / (theta_3dB^2)
    constexpr float inv_phi_3dB2 = 1.0f / (65.0f * D2PI * 65.0f * D2PI);   // 1 / (phi_3dB^2)
    constexpr float SLA_v = 30.0f;
    constexpr float A_max = 30.0f;

    // Calculate A_dB_theta
    float theta_offset = theta - 90.0f * D2PI;
    float A_dB_theta = -fminf(12.0f * theta_offset * theta_offset * inv_theta_3dB2, SLA_v);

    // Calculate A_dB_phi
    float A_dB_phi = -fminf(12.0f * phi * phi * inv_phi_3dB2, A_max);

    // Combine to calculate A_dB_3D
    return -fminf(-(A_dB_theta + A_dB_phi), A_max);
}

__device__ inline void calc_Field(uint8_t & antPattern, float & theta, float & phi, float & zeta, 
    float & F_theta, float & F_phi) 
{
    float sqrtA = 0.0f;
    float A_dB_3D = 0.0f;

    switch (antPattern) {
        case 0:
            sqrtA = 1.0f;
            break;
        case 1:
            A_dB_3D = 8.0f + calc_A_dB_3D(theta, phi);
            sqrtA = powf(10.0f, A_dB_3D * 0.05f);
            break;
        default:
            return; // silently ignore unsupported patterns
    }

    // Calculate field components
    F_theta = sqrtA * cosf(zeta);
    F_phi = sqrtA * sinf(zeta);
}

[[nodiscard]] static __device__ float wrapTo180Device(const float angleDeg)
{
    float wrapped = fmodf(angleDeg + 180.0f, 360.0f);
    if (wrapped <= 0.0f) {
        wrapped += 360.0f;
    }
    return wrapped - 180.0f;
}

[[nodiscard]] static __device__ float clipZenithDevice(const float angleDeg)
{
    return fminf(180.0f, fmaxf(0.0f, angleDeg));
}

template <typename Tscalar, typename Tcomplex> 
static __global__ void genCdlMulti5TermsKernel(fastFadingDynDescr_t<Tscalar, Tcomplex> * fastFadingDynDescr, double refTime0, cdlDynDescr_t<Tscalar, Tcomplex> * cdlDynDescr)
{
    // GRID(nLink, 1, 1);
    // BLOCK(numTaps, nBsAnt/scaleBsAntTimeChan, nUeAnt/scaleUeAntTimeChan);

    const uint32_t cidUidOffset = blockIdx.x; // linkIdx
    uint16_t tapIdx = threadIdx.x;
    const bool specular = cdlDynDescr->LosTap && tapIdx == 0;

    uint16_t nBsAnt   = fastFadingDynDescr -> nBsAnt;
    uint16_t nUeAnt   = fastFadingDynDescr -> nUeAnt;
    float maxDopplerShift = fastFadingDynDescr -> maxDopplerShift;

    uint16_t nTaps = cdlDynDescr -> nTaps;
    uint16_t nRay = cdlDynDescr -> nRay;
    const bool angleControlsEnabled = cdlDynDescr->angleControlsEnabled;
    float * dpa = cdlDynDescr -> dpa;
    float * pcp = cdlDynDescr -> pcp;
    float * rayOffsetAngles = cdlDynDescr -> rayOffsetAngles;
    float * scaledClusterAngles = cdlDynDescr -> scaledClusterAngles;
    uint16_t * rayCouplingRand = cdlDynDescr -> rayCouplingRand[cidUidOffset];
    Tscalar * phiRand = cdlDynDescr -> phiRand[cidUidOffset]; // phiRand in [-pi, pi]

    Tcomplex * multi5Term = cdlDynDescr -> multi5Term;   // GPU address to save muti of first five terms
    Tscalar * rheadVbar  = cdlDynDescr -> rheadVbar;  // GPU address to save 2*pi*(r_head_rx_n_m'*v_head*dopplerHz)

    // Declare shared memory for tx and rx parameters (shared across threads in a block)
    __shared__ float c_ASD;
    __shared__ float c_ASA;
    __shared__ float c_ZSD;
    __shared__ float c_ZSA;
    __shared__ float sqrtInvXPR;
    __shared__ uint16_t bsAntSize[5];
    __shared__ float bsAntSpacing[4];
    __shared__ float bsAntPolarAngles[2];
    __shared__ uint8_t bsAntPattern;

    __shared__ uint16_t ueAntSize[5];
    __shared__ float ueAntSpacing[4];
    __shared__ float ueAntPolarAngles[2];
    __shared__ uint8_t ueAntPattern;

    __shared__ float vDirection[2];

    // Load tx and rx antenna parameters into shared memory
    if (threadIdx.y == 0 && threadIdx.z == 0) {
        // Load bsAntSize and ueAntSize
        if (tapIdx < 5) {
            bsAntSize[tapIdx] = cdlDynDescr->bsAntSize[tapIdx];
            ueAntSize[tapIdx] = cdlDynDescr->ueAntSize[tapIdx];
        }

        // Load bsAntSpacing and ueAntSpacing
        if (tapIdx < 4) {
            bsAntSpacing[tapIdx] = cdlDynDescr->bsAntSpacing[tapIdx];
            ueAntSpacing[tapIdx] = cdlDynDescr->ueAntSpacing[tapIdx];
        }

        // Load bsAntPolarAngles, ueAntPolarAngles, and vDirection
        if (tapIdx < 2) {
            bsAntPolarAngles[tapIdx] = cdlDynDescr->bsAntPolarAngles[tapIdx];
            ueAntPolarAngles[tapIdx] = cdlDynDescr->ueAntPolarAngles[tapIdx];
            vDirection[tapIdx] = cdlDynDescr->vDirection[tapIdx];
        }

        // Load bsAntPattern, ueAntPattern, pcp
        if (tapIdx == 0) {
            bsAntPattern = cdlDynDescr->bsAntPattern;
            ueAntPattern = cdlDynDescr->ueAntPattern;

            c_ASD = pcp[1];
            c_ASA = pcp[0];
            c_ZSD = pcp[3];
            c_ZSA = pcp[2];
            sqrtInvXPR = pcp[4];
        }

        // load pcp
        if (tapIdx < 5) {
            bsAntSize[tapIdx] = cdlDynDescr->bsAntSize[tapIdx];
            ueAntSize[tapIdx] = cdlDynDescr->ueAntSize[tapIdx];
        }
    }

    // Synchronize threads to ensure all shared memory is loaded before use
    __syncthreads();

    // Calculate field components
    cuComplex tmpMulti[3];
    for(uint32_t ueAntIdx = threadIdx.z; ueAntIdx < nUeAnt; ueAntIdx += blockDim.z)
    {
        float d_bar_rx_u[3], zetaUeAnt;
        // Call the device function to compute d_bar_rx_u and zetaUeAnt
        findAntLocAndDBar(static_cast<uint16_t>(ueAntIdx), ueAntSize, ueAntSpacing, ueAntPolarAngles, d_bar_rx_u, zetaUeAnt);
        for(uint32_t bsAntIdx = threadIdx.y; bsAntIdx < nBsAnt; bsAntIdx += blockDim.y)
        {
            float d_bar_tx_u[3], zetaBsAnt;
            // Call the device function to compute d_bar_rx_u and zetaUeAnt
            findAntLocAndDBar(static_cast<uint16_t>(bsAntIdx), bsAntSize, bsAntSpacing, bsAntPolarAngles, d_bar_tx_u, zetaBsAnt);
            const uint16_t activeRays = specular ? 1 : nRay;
            for(uint16_t rayIdx = 0; rayIdx < activeRays; rayIdx++)
            {
                // Load ray coupling indices only once
                uint32_t rayOffset = tapIdx * 4 * nRay + rayIdx;
                float phi_n_m_AOD;
                float phi_n_m_AOA;
                float theta_n_m_ZOD;
                float theta_n_m_ZOA;
                if (specular) {
                    // A single ray at the cluster center; no coupling or angular spread.
                    const uint32_t angleOffset = (cidUidOffset * nTaps + tapIdx) * 4;
                    phi_n_m_AOD = (angleControlsEnabled ? wrapTo180Device(scaledClusterAngles[angleOffset + kAod]) : dpa[3]) * D2PI;
                    phi_n_m_AOA = (angleControlsEnabled ? wrapTo180Device(scaledClusterAngles[angleOffset + kAoa]) : dpa[2]) * D2PI;
                    theta_n_m_ZOD = (angleControlsEnabled ? clipZenithDevice(scaledClusterAngles[angleOffset + kZod]) : dpa[5]) * D2PI;
                    theta_n_m_ZOA = (angleControlsEnabled ? clipZenithDevice(scaledClusterAngles[angleOffset + kZoa]) : dpa[4]) * D2PI;
                } else if (angleControlsEnabled) {
                    const uint32_t angleOffset = (cidUidOffset * nTaps + tapIdx) * 4;
                    const float aodDeg = scaledClusterAngles[angleOffset + kAod] +
                        c_ASD * rayOffsetAngles[rayCouplingRand[rayOffset]];
                    const float aoaDeg = scaledClusterAngles[angleOffset + kAoa] +
                        c_ASA * rayOffsetAngles[rayCouplingRand[rayOffset + nRay]];
                    const float zodDeg = scaledClusterAngles[angleOffset + kZod] +
                        c_ZSD * rayOffsetAngles[rayCouplingRand[rayOffset + 2 * nRay]];
                    const float zoaDeg = scaledClusterAngles[angleOffset + kZoa] +
                        c_ZSA * rayOffsetAngles[rayCouplingRand[rayOffset + 3 * nRay]];
                    // Clause 7.7.5.1 permits azimuth wrapping and zenith clipping
                    // after translation and scaling. Do this only for the new path
                    // so the legacy configuration remains bit-for-bit unchanged.
                    phi_n_m_AOD = wrapTo180Device(aodDeg) * D2PI;
                    phi_n_m_AOA = wrapTo180Device(aoaDeg) * D2PI;
                    theta_n_m_ZOD = clipZenithDevice(zodDeg) * D2PI;
                    theta_n_m_ZOA = clipZenithDevice(zoaDeg) * D2PI;
                } else {
                    phi_n_m_AOD = (dpa[tapIdx * 6 + 3] + c_ASD * rayOffsetAngles[rayCouplingRand[rayOffset]]) * D2PI;
                    phi_n_m_AOA = (dpa[tapIdx * 6 + 2] + c_ASA * rayOffsetAngles[rayCouplingRand[rayOffset + nRay]]) * D2PI;
                    theta_n_m_ZOD = (dpa[tapIdx * 6 + 5] + c_ZSD * rayOffsetAngles[rayCouplingRand[rayOffset + 2 * nRay]]) * D2PI;
                    theta_n_m_ZOA = (dpa[tapIdx * 6 + 4] + c_ZSA * rayOffsetAngles[rayCouplingRand[rayOffset + 3 * nRay]]) * D2PI;
                }

                // Compute Rx field components, term1
                float F_rx_u_theta, F_rx_u_phi;
                calc_Field(ueAntPattern, theta_n_m_ZOA, phi_n_m_AOA, zetaUeAnt, F_rx_u_theta, F_rx_u_phi);

                // term1 * term2, stored as a row vector [tmpMulti[0] tmpMulti[1]]
                if (specular) {
                    // TR 38.901 (7.5-29): LOS polarization matrix diag(1, -1).
                    // Relative-delay CDL uses zero initial propagation phase.
                    tmpMulti[0] = {F_rx_u_theta, 0.0f};
                    tmpMulti[1] = {-F_rx_u_phi, 0.0f};
                } else {
                    const uint32_t phiRandBase = (tapIdx * nRay + rayIdx) * 4;
                    tmpMulti[0].x = F_rx_u_theta * cosf(phiRand[phiRandBase]) + F_rx_u_phi * sqrtInvXPR * cosf(phiRand[phiRandBase + 2]);
                    tmpMulti[0].y = F_rx_u_theta * sinf(phiRand[phiRandBase]) + F_rx_u_phi * sqrtInvXPR * sinf(phiRand[phiRandBase + 2]);
                    tmpMulti[1].x = F_rx_u_theta * sqrtInvXPR * cosf(phiRand[phiRandBase + 1]) + F_rx_u_phi * cosf(phiRand[phiRandBase + 3]);
                    tmpMulti[1].y = F_rx_u_theta * sqrtInvXPR * sinf(phiRand[phiRandBase + 1]) + F_rx_u_phi * sinf(phiRand[phiRandBase + 3]);
                }

                // Compute Tx field components, term3
                // reuse to reduce registers per thread
                float & F_tx_s_theta = F_rx_u_theta;
                float & F_tx_s_phi = F_rx_u_phi;
                calc_Field(bsAntPattern, theta_n_m_ZOD, phi_n_m_AOD, zetaBsAnt, F_tx_s_theta, F_tx_s_phi);
                // term1 * term2 * term3, store in tmpMulti[2]
                tmpMulti[2].x = tmpMulti[0].x * F_tx_s_theta + tmpMulti[1].x * F_tx_s_phi;
                tmpMulti[2].y = tmpMulti[0].y * F_tx_s_theta + tmpMulti[1].y * F_tx_s_phi;

                // term4 and term5, reuse tmpMulti[0] and tmpMulti[1]
                float r_head_rx_n_m[3];
                r_head_rx_n_m[0] = sinf(theta_n_m_ZOA) * cosf(phi_n_m_AOA);
                r_head_rx_n_m[1] = sinf(theta_n_m_ZOA) * sinf(phi_n_m_AOA);
                r_head_rx_n_m[2] = cosf(theta_n_m_ZOA);

                tmpMulti[0].x = 
                    r_head_rx_n_m[0] * d_bar_rx_u[0] + 
                    r_head_rx_n_m[1] * d_bar_rx_u[1] + 
                    r_head_rx_n_m[2] * d_bar_rx_u[2];
                tmpMulti[0].y = 
                    sinf(theta_n_m_ZOD) * cosf(phi_n_m_AOD) /* r_head_tx_n_m[0] */  * d_bar_tx_u[0] + 
                    sinf(theta_n_m_ZOD) * sinf(phi_n_m_AOD) /* r_head_tx_n_m[1] */ * d_bar_tx_u[1] + 
                    cosf(theta_n_m_ZOD) /* r_head_tx_n_m[2] */ * d_bar_tx_u[2];
                tmpMulti[0].x = (tmpMulti[0].x + tmpMulti[0].y) * 2 * M_PI;  // no need to divide by \lambda_0
                // mutiply term4*term5, store in tmpMulti[1]
                tmpMulti[1].x = cosf(tmpMulti[0].x);
                tmpMulti[1].y = sinf(tmpMulti[0].x);

                // mutiply "term1*term2*term3 (tmpMulti[2])"" * "term4*term5 (tmpMulti[1])", store in tmpMulti[0]
                tmpMulti[0].x = tmpMulti[1].x * tmpMulti[2].x - tmpMulti[1].y * tmpMulti[2].y;
                tmpMulti[0].y = tmpMulti[1].x * tmpMulti[2].y + tmpMulti[1].y * tmpMulti[2].x;
                uint32_t globalSaveIdx = (((cidUidOffset * nUeAnt + ueAntIdx) * nBsAnt + bsAntIdx) * nTaps + tapIdx) * nRay + rayIdx; 
                multi5Term[globalSaveIdx].x = tmpMulti[0].x;
                multi5Term[globalSaveIdx].y = tmpMulti[0].y;

                // reuse tmpMulti[0].x for tmpRheadVbar;
                tmpMulti[0].x = 2 * M_PI * maxDopplerShift * (
                    sinf(vDirection[0]) * cosf(vDirection[1]) * r_head_rx_n_m[0] +
                    sinf(vDirection[0]) * sinf(vDirection[1]) * r_head_rx_n_m[1] +
                    cosf(vDirection[0]) * r_head_rx_n_m[2]
                );
                
                globalSaveIdx = ((cidUidOffset * nUeAnt + ueAntIdx) * nTaps + tapIdx) * nRay + rayIdx;
                rheadVbar[globalSaveIdx] = tmpMulti[0].x;
            }
        }
    }
}

template <typename Tscalar, typename Tcomplex>
__global__ void genCdlTimeChanCoeKernel(
    fastFadingDynDescr_t<Tscalar, Tcomplex> *fastFadingDynDescr,
    double refTime0,
    cdlDynDescr_t<Tscalar, Tcomplex> *cdlDynDescr
) 
{
    // GRID(nLink, nBatch, 1);
    // BLOCK(firNzLen, nBsAnt/scaleBsAntTimeChan, nUeAnt/scaleUeAntTimeChan);

    const uint32_t cidUidOffset = blockIdx.x; // linkIdx
    uint16_t batchIdx = blockIdx.y;
    uint16_t firNzIdx = threadIdx.x;

    uint16_t nBsAnt = fastFadingDynDescr->nBsAnt;
    uint16_t nUeAnt = fastFadingDynDescr->nUeAnt;
    uint16_t firNzLen = fastFadingDynDescr->firNzLen;
    float *firNzPw = fastFadingDynDescr->firNzPw;
    Tcomplex *timeChan = fastFadingDynDescr->timeChan;
    const double timeStamp = fastFadingDynDescr->tBatch[batchIdx] + refTime0;

    uint16_t nTaps = cdlDynDescr->nTaps;
    uint16_t nRay = cdlDynDescr->nRay;
    uint16_t *firNzTapMap = cdlDynDescr->firNzTapMap;
    Tcomplex *multi5Term = cdlDynDescr->multi5Term; // GPU address to save muti of first five terms
    Tscalar *rheadVbar = cdlDynDescr->rheadVbar; // GPU address to save 2*pi*(r_head_rx_n_m'*v_head*dopplerHz)
    const float linkGain = cdlDynDescr->linkGain[cidUidOffset];

    // Each thread exclusively owns one output FIR coefficient. Source taps
    // that quantize to the same coefficient are accumulated in ascending tap
    // order, avoiding nondeterministic floating-point atomic reductions.
    for (uint32_t ueAntIdx = threadIdx.z; ueAntIdx < nUeAnt; ueAntIdx += blockDim.z) {
        for (uint32_t bsAntIdx = threadIdx.y; bsAntIdx < nBsAnt; bsAntIdx += blockDim.y) {
            cuComplex outputChanCoe = {0.0f, 0.0f};
            for (uint16_t tapIdx = 0; tapIdx < nTaps; tapIdx++) {
                if (firNzTapMap[tapIdx] != firNzIdx) {
                    continue;
                }
                cuComplex tapChanCoe = {0.0f, 0.0f};
                const uint16_t activeRays = (cdlDynDescr->LosTap && tapIdx == 0) ? 1 : nRay;
                for (uint16_t rayIdx = 0; rayIdx < activeRays; rayIdx++) {
                    const uint32_t globalMulti5TermIdx = (((cidUidOffset * nUeAnt + ueAntIdx) * nBsAnt + bsAntIdx) * nTaps + tapIdx) * nRay + rayIdx;
                    const cuComplex multi5TermRead = {
                        static_cast<float>(multi5Term[globalMulti5TermIdx].x),
                        static_cast<float>(multi5Term[globalMulti5TermIdx].y)};

                    const uint32_t globalRheadVbarIdx = ((cidUidOffset * nUeAnt + ueAntIdx) * nTaps + tapIdx) * nRay + rayIdx;
                    const double tmpPhase = static_cast<double>(rheadVbar[globalRheadVbarIdx]) * timeStamp;
                    const cuComplex rheadVbarExp = {static_cast<float>(cos(tmpPhase)), static_cast<float>(sin(tmpPhase))};

                    tapChanCoe.x += multi5TermRead.x * rheadVbarExp.x - multi5TermRead.y * rheadVbarExp.y;
                    tapChanCoe.y += multi5TermRead.x * rheadVbarExp.y + multi5TermRead.y * rheadVbarExp.x;
                }
                outputChanCoe.x += tapChanCoe.x * firNzPw[tapIdx] * linkGain;
                outputChanCoe.y += tapChanCoe.y * firNzPw[tapIdx] * linkGain;
            }
            const uint32_t globalChanIdx = (((cidUidOffset * gridDim.y + batchIdx) * nUeAnt + ueAntIdx) * nBsAnt + bsAntIdx) * firNzLen + firNzIdx;
            timeChan[globalChanIdx].x = outputChanCoe.x;
            timeChan[globalChanIdx].y = outputChanCoe.y;
        }
    }
}

// Explicit instantiations are defined once in this translation unit.
template class cdlChan<__half, __half2>;
template class cdlChan<float, cuComplex>;
