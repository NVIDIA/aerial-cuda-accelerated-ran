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

#ifndef CUPHY_ML_CHEST_PADDING_HPP
#define CUPHY_ML_CHEST_PADDING_HPP

#include "ml_chest/ml_chest_plan_config.hpp"

#ifdef __CUDACC__
#define CH_EST_ML_CHEST_PADDING_HD __host__ __device__ __forceinline__
#else
#define CH_EST_ML_CHEST_PADDING_HD inline
#endif

namespace ch_est {

/**
 * Center a band at a whole-PRB pilot-row boundary, preserving CDM phase.
 *
 * @param[in] frequencyExtent Native model row count, at least pilotRows.
 * @param[in] pilotRows Positive number of real pilot rows, six per PRB.
 * @return The centered left offset rounded down to a multiple of six rows.
 * @note Pure geometry shared by wrapper-in and wrapper-out; no CUDA state is accessed.
 */
[[nodiscard]]
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr int mlBasedPrbAlignedSampleStart(const int frequencyExtent, const int pilotRows) noexcept
{
    constexpr int pilotRowsPerPrb = static_cast<int>(mlbased::kPilotPositionsPerPrb);
    constexpr int centeringIntervalRows = 2 * pilotRowsPerPrb;
    return ((frequencyExtent - pilotRows) / centeringIntervalRows) * pilotRowsPerPrb;
}

/** CDM preserves the edge pair; FDM and single-layer samples repeat one edge row. */
enum class MlBasedPaddingMode { edgeReplicate, edgePairReplicate };

/**
 * Source selection and normalization multiplicity for one PRB-aligned band.
 * @pre pilotRows is positive and divisible by six; leftRows/rightRows are nonnegative and even.
 * Pure arithmetic shared by host tests and wrapper-in; no CUDA state is accessed.
 */
struct MlBasedPilotPadding final {
    int pilotRows{};  //!< Number of valid pilot rows.
    int leftRows{};   //!< Padding before the band.
    int rightRows{};  //!< Padding after the band.
    MlBasedPaddingMode mode{MlBasedPaddingMode::edgeReplicate};

    /**
     * Map a window coordinate relative to the band's start to a valid source row.
     * @param[in] relativeRow Window row minus the PRB-aligned sample start.
     * @return Source row in [0, pilotRows); CDM padding retains relative-row parity.
     */
    [[nodiscard]] CH_EST_ML_CHEST_PADDING_HD constexpr int sourceIndex(const int relativeRow) const noexcept
    {
        if (relativeRow < 0) {
            // C++ remainder may be negative; only its nonzero parity is needed.
            return mode == MlBasedPaddingMode::edgePairReplicate && relativeRow % 2 != 0 ? 1 : 0;
        }
        if (relativeRow >= pilotRows) {
            return mode == MlBasedPaddingMode::edgePairReplicate
                ? pilotRows - 2 + relativeRow % 2 : pilotRows - 1;
        }
        return relativeRow;
    }

    /**
     * Count a valid row's occurrences in the full padded window, including itself.
     * @param[in] pilotRow Source row in [0, pilotRows).
     * @return Multiplicity used by padded-window RMS normalization.
     */
    [[nodiscard]] CH_EST_ML_CHEST_PADDING_HD constexpr float multiplicity(const int pilotRow) const noexcept
    {
        if (mode == MlBasedPaddingMode::edgePairReplicate) {
            return 1.f + (pilotRow < 2 ? static_cast<float>(leftRows / 2) : 0.f)
                       + (pilotRow >= pilotRows - 2 ? static_cast<float>(rightRows / 2) : 0.f);
        }
        return 1.f + (pilotRow == 0 ? static_cast<float>(leftRows) : 0.f)
                   + (pilotRow == pilotRows - 1 ? static_cast<float>(rightRows) : 0.f);
    }
};

// Endpoint-excluding reflection preserves alternating CDM pilots across any
// padding width. Coordinates are bounded by the model's frequency extent.
[[nodiscard]]
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr int reflectPilotIndex(int index, const int extent) noexcept
{
    if (extent <= 1) return 0;
    if (index < 0) index = -index;
    if (index < extent) return index;

    const int period = 2 * (extent - 1);
    // Keep the existing single-reflection path for ordinary allocations.
    if (index <= period) return period - index;

    index %= period;
    return index < extent ? index : period - index;
}

} // namespace ch_est

#undef CH_EST_ML_CHEST_PADDING_HD

#endif // CUPHY_ML_CHEST_PADDING_HPP
