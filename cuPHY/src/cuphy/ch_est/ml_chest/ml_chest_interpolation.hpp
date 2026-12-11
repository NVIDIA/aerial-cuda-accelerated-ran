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

#ifndef CH_EST_ML_CHEST_INTERPOLATION_HPP
#define CH_EST_ML_CHEST_INTERPOLATION_HPP

#include <cstdint>

#ifdef __CUDACC__
#define CH_EST_ML_CHEST_INTERPOLATION_HD __host__ __device__ __forceinline__
#else
#define CH_EST_ML_CHEST_INTERPOLATION_HD inline
#endif

namespace ch_est {

/** Native FP16 [8] output tokens are read with aligned 16-byte vector loads. */
inline constexpr std::uintptr_t kMlBasedInterpolationOutputAlignment = 16;

/**
 * Check the output alignment required by wrapper-out before CUDA work.
 * @param[in] output Opaque runtime output address; storage is never accessed.
 * @return True for a non-null address aligned to a native output token.
 * @note Pure host address inspection; no CUDA initialization. Thread-safe.
 */
[[nodiscard]] inline bool mlBasedInterpolationOutputAligned(const void* const output) noexcept
{
    return output != nullptr
        && reinterpret_cast<std::uintptr_t>(output) % kMlBasedInterpolationOutputAlignment == 0;
}

/** Sample geometry with an explicit start offset; left/right padding may differ. */
struct MlBasedInterpolationBand final {
    int start{};              //!< First real pilot row in the model window.
    int pilots{};             //!< Number of real pilot rows in the sample.
    int frequencyExtent{};    //!< Native frequency-row count of the plan.
    bool bandOnlyOutput{};    //!< True when only the real sample band is initialized.
};

/** Absolute model rows for one original and its Catmull-Rom midpoint. */
struct MlBasedInterpolationStencil final {
    int p0{};        //!< Absolute model row of the first midpoint tap.
    int p1{};        //!< Absolute model row of the second midpoint tap.
    int p2{};        //!< Absolute model row of the third midpoint tap.
    int p3{};        //!< Absolute model row of the fourth midpoint tap.
    int original{};  //!< Absolute model row of the original pilot.
};

/** Half-open initialized output interval: the whole plan or only its sample band. */
struct MlBasedInterpolationWindow final {
    int first{};  //!< First initialized model row, inclusive.
    int end{};    //!< One past the last initialized model row.

    /**
     * Select the initialized interval described by the runtime.
     * @param[in] band Valid sample geometry and output policy; padding need not be symmetric.
     * @return The band interval or the full plan interval. Pure and thread-safe.
     */
    [[nodiscard]] CH_EST_ML_CHEST_INTERPOLATION_HD static constexpr
    MlBasedInterpolationWindow forBand(const MlBasedInterpolationBand& band) noexcept
    {
        return {band.bandOnlyOutput ? band.start : 0,
                band.bandOnlyOutput ? band.start + band.pilots : band.frequencyExtent};
    }

    /**
     * Select clamped taps without reading unspecified output rows.
     * @param[in] original Absolute pilot row inside [first, end).
     * @param[in] parity Frequency-comb parity, zero or one.
     * @return Original row and four midpoint taps. At the lower window edge,
     * odd parity repeats the first midpoint rather than extrapolating.
     * @pre first < end. Pure arithmetic; independent calls are thread-safe.
     */
    [[nodiscard]] CH_EST_ML_CHEST_INTERPOLATION_HD constexpr
    MlBasedInterpolationStencil stencil(const int original, const int parity) const noexcept
    {
        int midpoint = original - (parity != 0 ? 1 : 0);
        midpoint = midpoint < first ? first : midpoint;
        return {clamp(midpoint - 1), clamp(midpoint), clamp(midpoint + 1), clamp(midpoint + 2), original};
    }

private:
    [[nodiscard]] CH_EST_ML_CHEST_INTERPOLATION_HD constexpr int clamp(const int row) const noexcept
    {
        return row < first ? first : (row >= end ? end - 1 : row);
    }
};

/** Element-stride offsets within each pair of output subcarriers. */
struct MlBasedInterpolationOffsets final {
    long original{};  //!< Complex-element offset of the original subcarrier in its pair.
    long midpoint{};  //!< Complex-element offset of the interpolated subcarrier in its pair.
};

/**
 * Place the original on its comb and the midpoint on the other comb.
 * @param[in] parity Frequency-comb parity, zero or one.
 * @param[in] stride Output subcarrier stride in complex elements.
 * @return Offsets from the pair's even output subcarrier. Pure and thread-safe.
 */
[[nodiscard]] CH_EST_ML_CHEST_INTERPOLATION_HD constexpr
MlBasedInterpolationOffsets mlBasedInterpolationOffsets(const int parity, const long stride) noexcept
{
    return {parity == 0 ? 0 : stride, parity == 0 ? stride : 0};
}

/**
 * Evaluate the established Catmull-Rom midpoint arithmetic.
 * @param[in] p0 First stencil value.
 * @param[in] p1 Second stencil value.
 * @param[in] p2 Third stencil value.
 * @param[in] p3 Fourth stencil value.
 * @param[in] scale Normalization factor multiplied by 1/16.
 * @return De-normalized midpoint component. Pure and thread-safe.
 */
[[nodiscard]] CH_EST_ML_CHEST_INTERPOLATION_HD constexpr
float mlBasedInterpolationMidpoint(const float p0, const float p1, const float p2,
                                   const float p3, const float scale) noexcept
{
    return (9.0f * (p1 + p2) - (p0 + p3)) * scale;
}

} // namespace ch_est

#undef CH_EST_ML_CHEST_INTERPOLATION_HD

#endif // CH_EST_ML_CHEST_INTERPOLATION_HPP
