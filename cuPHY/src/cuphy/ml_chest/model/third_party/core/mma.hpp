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

#ifndef CUPHY_ML_CHEST_MODEL_CORE_MMA_HPP
#define CUPHY_ML_CHEST_MODEL_CORE_MMA_HPP

#include <cuda_fp16.h>
#include <cmath>
#if !defined(__CUDACC_RTC__)
#include <iomanip>
#include <iostream>
#endif
#include "layout.hpp"
#include "ml_ptx.h"

namespace mlbased_core {

template <typename T>
concept IsLayoutLike = requires(const std::decay_t<T>& l) {
    std::decay_t<T>::rank();
    l.template split<0, 1>();
};

// =============================================================================
// Compile-time Configuration
// =============================================================================

namespace detail {

/// Returns the lane count: 1 on device (single thread operates on its lane),
/// WARP_SIZE on host (simulation iterates all lanes).
inline constexpr int lane_count() noexcept {
#if defined(__CUDA_ARCH__)
    return 1;
#else
    return WARP_SIZE;
#endif
}

/// Returns the current lane ID on device, or the simulated lane index on host.
DEVICE_HOST inline int get_lane_id([[maybe_unused]] int simulated_lane = 0) noexcept {
#if defined(__CUDA_ARCH__)
    return _lane_id();
#else
    return simulated_lane;
#endif
}

DEVICE_HOST inline float fp8_e4m3_to_float(uint8_t fp8) noexcept {
    const uint8_t sign = static_cast<uint8_t>((fp8 >> 7) & 1);
    const uint8_t exp8 = static_cast<uint8_t>((fp8 >> 3) & 0xF);
    const uint8_t mant = static_cast<uint8_t>(fp8 & 0x7);
    float result;
    if (exp8 == 0 && mant == 0) {
        result = 0.0f;
    } else if (exp8 == 0) {
        result = (static_cast<float>(mant) / 8.0f) * (1.0f / 64.0f);
    } else if (exp8 == 15 && mant == 7) {
        result = bitcast<float>(0x7FC00000u);
    } else {
        result = ldexpf(1.0f + static_cast<float>(mant) / 8.0f, static_cast<int>(exp8) - 7);
    }
    return sign ? -result : result;
}

DEVICE_HOST inline uint8_t float_to_fp8_e4m3(float value) noexcept {
    if (value != value) return 0x7Fu;
    float clamped = value;
    if (clamped > 448.0f) clamped = 448.0f;
    if (clamped < -448.0f) clamped = -448.0f;
#if defined(__CUDA_ARCH__)
    const uint8_t sign = signbit(clamped) ? 1 : 0;
#else
    const uint8_t sign = std::signbit(clamped) ? 1 : 0;
#endif
    const float absval = sign ? -clamped : clamped;
    uint8_t fp8byte;
    if (absval == 0.0f) {
        fp8byte = 0;
    } else {
        int exp_val;
        const float frac = frexpf(absval, &exp_val);
        exp_val -= 1;
        const float mantf = 2.0f * frac;
        int biased = exp_val + 7;
        if (biased <= 0) {
            const float sub_mantf = absval / ((1.0f / 8.0f) * (1.0f / 64.0f));
            uint8_t mant = static_cast<uint8_t>(nearbyintf(sub_mantf));
            if (mant >= 8) {
                fp8byte = 0x08;
            } else {
                fp8byte = mant;
            }
        } else {
            uint8_t mant = static_cast<uint8_t>(nearbyintf((mantf - 1.0f) * 8.0f));
            if (mant > 7) {
                mant = 0;
                biased += 1;
            }
            if (biased > 15 || (biased == 15 && mant > 6)) {
                fp8byte = 0x7E;
            } else {
                fp8byte = static_cast<uint8_t>((biased << 3) | mant);
            }
        }
    }
    return static_cast<uint8_t>(fp8byte | (sign << 7));
}

HOST inline uint float_h2x4_to_fp8x4(uint h2_lo, uint h2_hi) noexcept {
    const half2 hv0 = bitcast<half2>(h2_lo);
    const half2 hv1 = bitcast<half2>(h2_hi);
    const uint8_t b0 = float_to_fp8_e4m3(__half2float(hv0.x));
    const uint8_t b1 = float_to_fp8_e4m3(__half2float(hv0.y));
    const uint8_t b2 = float_to_fp8_e4m3(__half2float(hv1.x));
    const uint8_t b3 = float_to_fp8_e4m3(__half2float(hv1.y));
    return static_cast<uint>(b0) |
           (static_cast<uint>(b1) << 8) |
           (static_cast<uint>(b2) << 16) |
           (static_cast<uint>(b3) << 24);
}

} // namespace detail

// =============================================================================
// MMAMatrix: GPU device-side implementation of MMA register file
// =============================================================================

template <DType T, MatrixLayout L>
struct MMAMatrix {
    static_assert(L == MatrixLayout::A || L == MatrixLayout::B,
                  "MMAMatrix only supports native A/B matrix layouts");

    // -------------------------------------------------------------------------
    // Type Aliases and Constants
    // -------------------------------------------------------------------------
    using SelfType = MMAMatrix<T, L>;
    static constexpr DType        Type   = T;
    static constexpr MatrixLayout Layout = L;
    static constexpr int NUM_LANES = detail::lane_count();

    // Packing configuration based on layout orientation
    static constexpr int NUM_COL_PACKED = (Layout == MatrixLayout::A) ? num_packed_elements(T) : 1;
    static constexpr int NUM_ROW_PACKED = (Layout == MatrixLayout::A) ? 1 : num_packed_elements(T);

    // Register dimensions (packed)
    static constexpr int ROWS_PER_REG_PACKED = (Layout == MatrixLayout::A) ? 8 : WARP_SIZE / 8;
    static constexpr int COLS_PER_REG_PACKED = (Layout == MatrixLayout::A) ? WARP_SIZE / 8 : 8;

    // Register dimensions (unpacked)
    static constexpr int ROWS_PER_REG = ROWS_PER_REG_PACKED * NUM_ROW_PACKED;
    static constexpr int COLS_PER_REG = COLS_PER_REG_PACKED * NUM_COL_PACKED;

    // Register grid configuration
    static constexpr int NUM_REG_ROWS = 2;
    static constexpr int NUM_REG_COLS = 2;
    static constexpr int NUM_REGS     = NUM_REG_ROWS * NUM_REG_COLS;

    // Total dimensions (packed and unpacked)
    static constexpr int ROWS_PACKED = ROWS_PER_REG_PACKED * NUM_REG_ROWS;
    static constexpr int COLS_PACKED = COLS_PER_REG_PACKED * NUM_REG_COLS;
    static constexpr int ROWS = ROWS_PACKED * NUM_ROW_PACKED;
    static constexpr int COLS = COLS_PACKED * NUM_COL_PACKED;
    static constexpr int SQRT_ROWS = 4;
    static constexpr int SQRT_COLS = 4;
    static_assert(Layout == MatrixLayout::B || ROWS == SQRT_ROWS * SQRT_ROWS,
                  "MMAMatrix::ROWS must be a perfect square for A-layout native tiling");
    static_assert(Layout == MatrixLayout::A || COLS == SQRT_COLS * SQRT_COLS,
                  "MMAMatrix::COLS must be a perfect square for B-layout native tiling");

    using LayoutType = mlbased_core::Layout<ROWS, COLS>;

    static constexpr int dwords() noexcept {
        return WARP_SIZE * NUM_REGS;
    }

    static constexpr int size() noexcept {
        return sizeof(uint) * dwords();
    }

    // -------------------------------------------------------------------------
    // Layout Transformation Helpers
    // -------------------------------------------------------------------------

    template <typename LT = LayoutType>
    DEVICE_HOST static constexpr auto tile_layout(const LT& = LT{}) noexcept {
        auto l0 = LT{}
            .template split<-2, NUM_REG_ROWS>()
            .template split<-1, NUM_REG_COLS>()
            .template transpose<-2, -3>()
            .template transpose<-3, -4>();

        if constexpr (Layout == MatrixLayout::B) {
            // B matrix has transposed subreg layout
            return l0.template transpose<-1, -2>()
                     .template flatten<-4>()
                     .template flatten<-2>();
        } else {
            return l0.template flatten<-4>()
                     .template flatten<-2>();
        }
    }

    DEVICE_HOST static constexpr auto inv_tile_layout() noexcept {
        return tile_layout().invert();
    }

    /**
     * Locate a packed element group's word within the tile using unsigned arithmetic.
     * This is the closed form of inv_tile_layout(), without signed division fixes or generic layout evaluation.
     * @param[in] row Tile-local row of the packed group (a multiple of num_packed_elements(T) for layout B).
     * @param[in] col Tile-local column of the packed group (a multiple of num_packed_elements(T) for layout A).
     * @return Packed word index, lane * NUM_REGS + register index.
     */
    DEVICE_HOST static constexpr unsigned packed_word(unsigned row, unsigned col) noexcept {
        constexpr unsigned P = unsigned(num_packed_elements(T));
        unsigned lane, reg;
        if constexpr (Layout == MatrixLayout::A) {
            const unsigned cp = col / P;
            lane = (row % ROWS_PER_REG_PACKED) * COLS_PER_REG_PACKED + cp % COLS_PER_REG_PACKED;
            reg = (row / ROWS_PER_REG_PACKED) % NUM_REG_ROWS + ((cp / COLS_PER_REG_PACKED) % NUM_REG_COLS) * NUM_REG_ROWS;
        } else {
            const unsigned rp = row / P;
            lane = (col % COLS_PER_REG_PACKED) * ROWS_PER_REG_PACKED + rp % ROWS_PER_REG_PACKED;
            reg = (rp / ROWS_PER_REG_PACKED) % NUM_REG_ROWS + ((col / COLS_PER_REG_PACKED) % NUM_REG_COLS) * NUM_REG_ROWS;
        }
        return lane * NUM_REGS + reg;
    }

    // In-tile byte of element (row, col): its packed word, plus its position inside the word.
    DEVICE_HOST static constexpr unsigned elem_byte(unsigned row, unsigned col) noexcept {
        constexpr unsigned P = unsigned(num_packed_elements(T)), kElemBytes = 4u / P;
        if constexpr (Layout == MatrixLayout::A) {
            return packed_word(row, col) * 4u + (col % P) * kElemBytes;
        } else {
            return packed_word(row, col) * 4u + (row % P) * kElemBytes;
        }
    }

    // Tile position of register reg of lane: the row / column of the first element of its packed group (the inverse of
    // packed_word).  A (and the fp16 accumulator, which has the A layout): row lane / 4 + 8 (reg & 1), col P (lane % 4 + 4 (reg >> 1));
    // B: row P (lane % 4 + 4 (reg & 1)), col lane / 4 + 8 (reg >> 1)  (P = num_packed_elements(T)).  Unsigned in-tile math.
    DEVICE_HOST static constexpr int lane_row(int lane, int reg) noexcept {
        constexpr unsigned P = unsigned(num_packed_elements(T));
        const unsigned l = unsigned(lane), r = unsigned(reg);
        if constexpr (Layout == MatrixLayout::A) {
            return int(l / COLS_PER_REG_PACKED % ROWS_PER_REG_PACKED + ROWS_PER_REG_PACKED * (r % NUM_REG_ROWS));
        } else {
            return int(P * (l % ROWS_PER_REG_PACKED + ROWS_PER_REG_PACKED * (r % NUM_REG_ROWS)));
        }
    }
    DEVICE_HOST static constexpr int lane_col(int lane, int reg) noexcept {
        constexpr unsigned P = unsigned(num_packed_elements(T));
        const unsigned l = unsigned(lane), r = unsigned(reg);
        if constexpr (Layout == MatrixLayout::A) {
            return int(P * (l % COLS_PER_REG_PACKED + COLS_PER_REG_PACKED * (r / NUM_REG_ROWS % NUM_REG_COLS)));
        } else {
            return int(l / ROWS_PER_REG_PACKED % COLS_PER_REG_PACKED + COLS_PER_REG_PACKED * (r / NUM_REG_ROWS % NUM_REG_COLS));
        }
    }

    DEVICE_HOST static constexpr auto reg_layout() noexcept {
        return mlbased_core::Layout<NUM_REGS>{}
            .template split<0, NUM_REG_ROWS>()
            .template transpose<0, 1>();
    }

    DEVICE_HOST static int to_reg_idx(int row, int col) noexcept {
        return reg_layout().root_coords({row, col})[0];
    }

    DEVICE_HOST static int2 to_reg_rc(int index) noexcept {
        auto rc = reg_layout().invert().root_coords({index});
        return {rc[0], rc[1]};
    }

    DEVICE_HOST static constexpr int num_elements() noexcept {
        return LayoutType::size();
    }

    // -------------------------------------------------------------------------
    // Initialization
    // -------------------------------------------------------------------------

    DEVICE_HOST void clear() noexcept { fill(0.0f); }

    DEVICE_HOST void fill(float value) noexcept {
        const uint fill_value = [&]() {
            if constexpr (T == DType::F32) {
                return bitcast<uint>(value);
            } else if constexpr (T == DType::F16) {
                return bitcast<uint>(__float2half2_rn(value));
            } else if constexpr (T == DType::F8) {
#if defined(__CUDA_ARCH__)
                const half h = __float2half_rn(value);
                const uint hbits = bitcast<uint>(make_half2(h, h));
                return _cvt_hx4_e4m3x4(hbits, hbits);
#else
                const uint8_t fp8 = detail::float_to_fp8_e4m3(value);
                return static_cast<uint>(fp8) |
                       (static_cast<uint>(fp8) << 8) |
                       (static_cast<uint>(fp8) << 16) |
                       (static_cast<uint>(fp8) << 24);
#endif
            } else {
                static_assert(T == DType::F32 || T == DType::F16 || T == DType::F8,
                              "fill not implemented for this DType");
                return uint{0};
            }
        }();

        static_for<NUM_REGS>([&]<int i>() {
            ML_UNROLL
            for (int lane = 0; lane < NUM_LANES; ++lane) {
                reg[lane][i] = fill_value;
            }
        });
    }

    // -------------------------------------------------------------------------
    // Load/Store Operations
    // -------------------------------------------------------------------------

    template <CacheWr Policy = CacheWr::WB>
    DEVICE_HOST void store_to(uint* ptr) const noexcept {
#if defined(__CUDA_ARCH__)
        auto* tile_ptr = reinterpret_cast<uint4*>(ptr);
#endif
        ML_UNROLL
        for (int lane = 0; lane < NUM_LANES; ++lane) {
            const int lane_id = detail::get_lane_id(lane);
            const uint4 packed = make_uint4(reg[lane][0], reg[lane][1], reg[lane][2], reg[lane][3]);
#if defined(__CUDA_ARCH__)
            _store_128<Policy>(&tile_ptr[lane_id], packed);
#else
            ::memcpy(ptr + lane_id * NUM_REGS, &packed, sizeof(packed));
#endif
        }
    }

    DEVICE_HOST void accumulate_to(uint* ptr) const noexcept {
        static_assert(T == DType::F16,
                      "MMAMatrix::accumulate_to is only implemented for FP16 MMA matrices");
        static_assert(NUM_REGS == 4,
                      "MMAMatrix::accumulate_to expects a 128-bit MMA fragment layout");

        ML_UNROLL
        for (int lane = 0; lane < NUM_LANES; ++lane) {
            const int lane_id = detail::get_lane_id(lane);
            auto* lane_ptr = &ptr[lane_id * NUM_REGS];
#if defined(__CUDA_ARCH__)
            atomic_add_f16x8_noret(lane_ptr, reg[lane][0], reg[lane][1], reg[lane][2], reg[lane][3]);
#else
            ML_UNROLL
            for (int i = 0; i < NUM_REGS; ++i) {
                lane_ptr[i] = bitcast<uint>(hadd2(bitcast<half2>(lane_ptr[i]), bitcast<half2>(reg[lane][i])));
            }
#endif
        }
    }

    DEVICE_HOST void store_to_shared(uint* ptr) const noexcept {
#if defined(__CUDA_ARCH__)
        auto* tile_ptr = reinterpret_cast<uint4*>(ptr);
#endif
        ML_UNROLL
        for (int lane = 0; lane < NUM_LANES; ++lane) {
            const int lane_id = detail::get_lane_id(lane);
            const uint4 packed = make_uint4(reg[lane][0], reg[lane][1], reg[lane][2], reg[lane][3]);
#if defined(__CUDA_ARCH__)
            _store_128_shared(&tile_ptr[lane_id], packed);
#else
            ::memcpy(ptr + lane_id * NUM_REGS, &packed, sizeof(packed));
#endif
        }
    }

    template <CacheRd Policy = CacheRd::CA>
    DEVICE_HOST void load_from(const uint* ptr) noexcept {
#if defined(__CUDA_ARCH__)
        const auto* tile_ptr = reinterpret_cast<const uint4*>(ptr);
#endif
        ML_UNROLL
        for (int lane = 0; lane < NUM_LANES; ++lane) {
            const int lane_id = detail::get_lane_id(lane);
#if defined(__CUDA_ARCH__)
            const uint4 packed = _load_128<Policy>(&tile_ptr[lane_id]);
#else
            uint4 packed;
            ::memcpy(&packed, ptr + lane_id * NUM_REGS, sizeof(packed));
#endif
            set_lane_regs(lane, packed);
        }
    }

    template <SharedRd S = SharedRd::Ordered>
    DEVICE_HOST void load_from_shared(const uint* ptr) noexcept {
#if defined(__CUDA_ARCH__)
        const auto* tile_ptr = reinterpret_cast<const uint4*>(ptr);
#endif
        ML_UNROLL
        for (int lane = 0; lane < NUM_LANES; ++lane) {
#if defined(__CUDA_ARCH__)
            if constexpr (S == SharedRd::Relaxed) {   // (one 16 B load: the fragment rows are 16 B aligned; reg is alignas(16))
                *reinterpret_cast<uint4*>(&reg[lane][0]) = tile_ptr[_lane_id_pure()];
                continue;
            }
#endif
            const int lane_id = detail::get_lane_id(lane);
#if defined(__CUDA_ARCH__)
            const uint4 packed = _load_128_shared(&tile_ptr[lane_id]);
#else
            uint4 packed;
            ::memcpy(&packed, ptr + lane_id * NUM_REGS, sizeof(packed));
#endif
            set_lane_regs(lane, packed);
        }
    }

    // SharedRd::Relaxed load with the caller's lane index (lane_id = %laneid of the calling thread, e.g. threadIdx.x & 31 of a 1-D
    // CTA): plain 16 B load, no %laneid read; for register-capped kernels that keep their own lane value live anyway.
    DEVICE_HOST void load_from_shared_at(const uint* ptr, [[maybe_unused]] int lane_id) noexcept {
        ML_UNROLL
        for (int lane = 0; lane < NUM_LANES; ++lane) {
#if defined(__CUDA_ARCH__)   // (one 16 B load: the caller's fragment rows are 16 B aligned, as in load_from_shared; reg is alignas(16))
            *reinterpret_cast<uint4*>(&reg[lane][0]) = reinterpret_cast<const uint4*>(ptr)[lane_id];
#else
            uint4 packed;
            ::memcpy(&packed, ptr + lane * NUM_REGS, sizeof(packed));
            set_lane_regs(lane, packed);
#endif
        }
    }

    // global load through the read-only (non-coherent) path at the caller's lane index (no %laneid read): ld.global.nc, scheduled
    // freely; only for data that no kernel writes while the reader runs (weights, launch-constant parameters)
    DEVICE_HOST void load_from_global_nc_at(const uint* ptr, [[maybe_unused]] int lane_id) noexcept {
        ML_UNROLL
        for (int lane = 0; lane < NUM_LANES; ++lane) {
#if defined(__CUDA_ARCH__)   // (one 16 B ld.global.nc: the caller's fragment rows are 16 B aligned; reg is alignas(16))
            *reinterpret_cast<uint4*>(&reg[lane][0]) = __ldg(reinterpret_cast<const uint4*>(ptr) + lane_id);
#else
            uint4 packed;
            ::memcpy(&packed, ptr + lane * NUM_REGS, sizeof(packed));
            set_lane_regs(lane, packed);
#endif
        }
    }

private:
    DEVICE_HOST void set_lane_regs(int lane, const uint4& packed) noexcept {
#if defined(__CUDA_ARCH__)   // (device: one 16 B register-group write; reg is alignas(16) and a lane's row is 16 B)
        *reinterpret_cast<uint4*>(&reg[lane][0]) = packed;
#else
        reg[lane][0] = packed.x;
        reg[lane][1] = packed.y;
        reg[lane][2] = packed.z;
        reg[lane][3] = packed.w;
#endif
    }

public:
    // -------------------------------------------------------------------------
    // Reduction Operations
    // -------------------------------------------------------------------------

    enum class ReduceAxis { Rows, Cols };

    template <ReduceAxis Axis>
    struct AxisTraits {
        static constexpr int kReduceDim = (Axis == ReduceAxis::Rows) ? NUM_REG_ROWS : NUM_REG_COLS;
        static constexpr int kOtherDim  = (Axis == ReduceAxis::Rows) ? NUM_REG_COLS : NUM_REG_ROWS;

        static constexpr int kPackedReduce = (Axis == ReduceAxis::Rows) ? ROWS_PER_REG_PACKED : COLS_PER_REG_PACKED;
        static constexpr int kShflStride   = (Axis == ReduceAxis::Rows) ? COLS_PER_REG_PACKED : 1;

        static constexpr bool kReduceHalf2 =
            (Axis == ReduceAxis::Rows) ? (Layout != MatrixLayout::A) : (Layout == MatrixLayout::A);

        DEVICE_HOST static int reg_idx(int reduce_coord, int other_coord) noexcept {
            if constexpr (Axis == ReduceAxis::Rows) {
                return to_reg_idx(reduce_coord, other_coord);
            } else {
                return to_reg_idx(other_coord, reduce_coord);
            }
        }
    };

    template <ReduceAxis Axis, bool ReducePacked = true, typename F>
    DEVICE_HOST MMAMatrix reduce_axis_broadcast(F fn) const noexcept {
        static_assert(T == DType::F16, "reduce_*_broadcast is only implemented for DType::F16");

        using AT = AxisTraits<Axis>;
        MMAMatrix out;
        half2 regs_r[NUM_LANES][NUM_REGS];

        // Initialize working registers
        ML_UNROLL
        for (int lane = 0; lane < NUM_LANES; ++lane) {
            static_for<NUM_REGS>([&]<int i>() {
                regs_r[lane][i] = bitcast<half2>(reg[lane][i]);
            });
        }

        // Reduce across the register grid (binary tree reduction)
        ML_UNROLL
        for (int lane = 0; lane < NUM_LANES; ++lane) {
            ML_UNROLL
            for (int other = 0; other < AT::kOtherDim; ++other) {
                ML_UNROLL
                for (int j = 2; j < 2 * AT::kReduceDim; j <<= 1) {
                    ML_UNROLL
                    for (int k = 0; k < AT::kReduceDim; k += j) {
                        const int src_idx = AT::reg_idx(k + j / 2, other);
                        const int dst_idx = AT::reg_idx(k, other);
                        regs_r[lane][dst_idx] = fn(regs_r[lane][src_idx], regs_r[lane][dst_idx]);
                    }
                }
            }
        }

        // Cross-lane reduction and broadcast
        ML_UNROLL
        for (int other = 0; other < AT::kOtherDim; ++other) {
            half2 v[NUM_LANES];
            const int base_reg_idx = AT::reg_idx(0, other);

#if defined(__CUDA_ARCH__)
            // GPU: Butterfly shuffle reduction
            v[0] = regs_r[0][base_reg_idx];
            constexpr unsigned mask = 0xffffffff;
            ML_UNROLL
            for (int offset = AT::kPackedReduce >> 1; offset > 0; offset >>= 1) {
                half2 shuffled = __shfl_xor_sync(mask, v[0], offset * AT::kShflStride);
                v[0] = fn(v[0], shuffled);
            }
#else
            // CPU: Cross-lane reduction simulation
            ML_UNROLL
            for (int j = AT::kPackedReduce >> 1; j > 0; j >>= 1) {
                ML_UNROLL
                for (int k = 0; k < WARP_SIZE; ++k) {
                    v[k] = fn(regs_r[k][base_reg_idx], regs_r[k ^ (j * AT::kShflStride)][base_reg_idx]);
                }
                ML_UNROLL
                for (int k = 0; k < WARP_SIZE; ++k) {
                    regs_r[k][base_reg_idx] = v[k];
                }
            }
#endif

            // Broadcast along reduced dimension
            ML_UNROLL
            for (int lane = 0; lane < NUM_LANES; ++lane) {
                // reduce packed elements if the axis is along packed dimension
                half2 result = v[lane];
                if constexpr (ReducePacked && AT::kReduceHalf2) {
                    half2 swapped = {result.y, result.x};
                    result = fn(result, swapped);
                }
                ML_UNROLL
                for (int reduce = 0; reduce < AT::kReduceDim; ++reduce) {
                    out.reg[lane][AT::reg_idx(reduce, other)] = bitcast<uint>(result);
                }
            }
        }

        return out;
    }

    template <bool ReducePacked = true, typename F>
    DEVICE_HOST MMAMatrix reduce_rows_broadcast(F fn) const noexcept {
        return reduce_axis_broadcast<ReduceAxis::Rows, ReducePacked>(fn);
    }

    template <bool ReducePacked = true, typename F>
    DEVICE_HOST MMAMatrix reduce_cols_broadcast(F fn) const noexcept {
        return reduce_axis_broadcast<ReduceAxis::Cols, ReducePacked>(fn);
    }

    template <bool ReducePacked = true>
    DEVICE_HOST MMAMatrix sum_rows_broadcast() const noexcept {
        return reduce_rows_broadcast<ReducePacked>(hadd2);
    }

    template <bool ReducePacked = true>
    DEVICE_HOST MMAMatrix sum_cols_broadcast() const noexcept {
        return reduce_cols_broadcast<ReducePacked>(hadd2);
    }

    // -------------------------------------------------------------------------
    // Transpose
    // -------------------------------------------------------------------------

    DEVICE_HOST auto toggle_layout() const noexcept -> MMAMatrix<T, ::mlbased_core::toggle_layout(Layout)> {
        MMAMatrix<T, ::mlbased_core::toggle_layout(Layout)> out;
#if defined(__CUDA_ARCH__)
        static_for<NUM_REGS>([&]<int i>() {
            ML_UNROLL
            for (int lane = 0; lane < NUM_LANES; ++lane) {
                out.reg[lane][i] = _transpose(reg[lane][i]);
            }
        });
#else
        for (int row = 0; row < ROWS; ++row) {
            for (int col = 0; col < COLS; ++col) {
                out.set_elem(row, col, get_elem(row, col));
            }
        }
#endif
        return out;
    }

    DEVICE_HOST auto transpose() const noexcept {
        MMAMatrix<T, ::mlbased_core::toggle_layout(Layout)> out;
        static_for<NUM_REGS>([&]<int i>() {
            const int2 rc = to_reg_rc(i);
            const int dst_idx = to_reg_idx(rc.y, rc.x);
            ML_UNROLL
            for (int lane = 0; lane < NUM_LANES; ++lane) {
                out.reg[lane][dst_idx] = reg[lane][i];
            }
        });
        return out;
    }

    // -------------------------------------------------------------------------
    // Element Access (Host only)
    // -------------------------------------------------------------------------

    [[nodiscard]] HOST float get_elem(int row, int col) const noexcept {
        const auto layout = inv_tile_layout();

        if constexpr (T == DType::F32) {
            auto root_coord = layout.root_coords({row, col});
            return bitcast<float>(reg[root_coord[1]][root_coord[0]]);
        } else if constexpr (T == DType::F16) {
            constexpr int N_PACKED = num_packed_elements(T);
            auto root_coord = layout.root_coords({row, col});
            half2 hv = bitcast<half2>(reg[root_coord[1] / N_PACKED][root_coord[0]]);
            half h = (root_coord[1] % N_PACKED == 0) ? hv.x : hv.y;
            return __half2float(h);
        } else if constexpr (T == DType::F8) {
            constexpr int N_PACKED = num_packed_elements(T);
            auto root_coord = layout.root_coords({row, col});
            const uint bits = reg[root_coord[1] / N_PACKED][root_coord[0]];
            const int comp = root_coord[1] % N_PACKED;
            const uint8_t fp8byte = static_cast<uint8_t>((bits >> (comp * 8)) & 0xFFu);
            return detail::fp8_e4m3_to_float(fp8byte);
        } else {
            static_assert(T == DType::F32 || T == DType::F16 || T == DType::F8,
                          "get_elem not implemented for this DType");
        }
    }

    HOST void set_elem(int row, int col, float value) noexcept {
        const auto layout = inv_tile_layout();

        if constexpr (T == DType::F32) {
            auto root_coord = layout.root_coords({row, col});
            reg[root_coord[1]][root_coord[0]] = bitcast<uint>(value);
        } else if constexpr (T == DType::F16) {
            constexpr int N_PACKED = num_packed_elements(T);
            auto root_coord = layout.root_coords({row, col});
            half2 hv = bitcast<half2>(reg[root_coord[1] / N_PACKED][root_coord[0]]);
            const bool is_first = (root_coord[1] % N_PACKED == 0);
            hv.x = is_first ? __float2half_rn(value) : hv.x;
            hv.y = is_first ? hv.y : __float2half_rn(value);
            reg[root_coord[1] / N_PACKED][root_coord[0]] = bitcast<uint>(hv);
        } else if constexpr (T == DType::F8) {
            constexpr int N_PACKED = num_packed_elements(T);
            auto root_coord = layout.root_coords({row, col});
            uint bits = reg[root_coord[1] / N_PACKED][root_coord[0]];
            const int comp = root_coord[1] % N_PACKED;
            const uint8_t fp8byte = detail::float_to_fp8_e4m3(value);
            const uint mask = ~(0xFFu << (comp * 8));
            bits = (bits & mask) | (static_cast<uint>(fp8byte) << (comp * 8));
            reg[root_coord[1] / N_PACKED][root_coord[0]] = bits;
        } else {
            static_assert(T == DType::F32 || T == DType::F16 || T == DType::F8,
                          "set_elem not implemented for this DType");
        }
    }

    // -------------------------------------------------------------------------
    // Debug Output (Host only, non-RTC)
    // -------------------------------------------------------------------------

#if !defined(__CUDACC_RTC__)
    HOST void print(std::ostream& os = std::cout,
                    const char* label = nullptr,
                    int precision = 3,
                    int width = 10) const {
        if (label) os << label << " ";

        os << "MMAMatrix<";
        if constexpr (T == DType::F32) os << "F32";
        else if constexpr (T == DType::F16) os << "F16";
        else if constexpr (T == DType::F8) os << "F8";
        else os << "Other";
        os << "," << (Layout == MatrixLayout::A ? "A" : "B") << ">";
        os << " [" << ROWS << " x " << COLS << "]\n";

        const auto old_flags = os.flags();
        const auto old_prec  = os.precision();
        os << std::fixed << std::setprecision(precision);

        os << "     ";
        for (int c = 0; c < COLS; ++c) {
            os << std::setw(width) << c;
        }
        os << "\n";

        for (int r = 0; r < ROWS; ++r) {
            os << std::setw(4) << r << " ";
            for (int c = 0; c < COLS; ++c) {
                os << std::setw(width) << get_elem(r, c);
            }
            os << "\n";
        }

        os.flags(old_flags);
        os.precision(old_prec);
    }
#endif

    // -------------------------------------------------------------------------
    // Tensor Mapping
    // -------------------------------------------------------------------------

    // Applies a function element-wise across this matrix and optional additional matrices,
    // computing root coordinates from the given layout. Returns a new matrix with results.
    template <typename F, typename LT = LayoutType, typename... Mat>
        requires (Layout == MatrixLayout::A &&
                  (sizeof...(Mat) == 0 || (std::same_as<Mat, SelfType> && ...)) &&
                  IsLayoutLike<LT>)
    DEVICE_HOST auto map_tensor(
            F fn,
            const LT& layout = LayoutType(),
            const IVec<LT::rank()>& coord = {},
            const Mat&... mats) const noexcept -> SelfType {

        SelfType out;

        // Split last dimension into WARP_SIZE x num_packed_elements(T)
        // Coordinate for last dimension is always 0 since we map at 
        // 32-bit granularity.        
        const auto lt_tile = tile_layout(layout).template split<-1, WARP_SIZE>();

        IVec<LT::rank() + 1> coord_mma;
        static_for<LT::rank()>([&]<int r>() {
            coord_mma[r] = coord[r];
        });
        coord_mma[-1] = 0;

        static_for<NUM_REGS>([&]<int r>() {
            ML_UNROLL
            for (int lane = 0; lane < NUM_LANES; ++lane) {
                const auto lane_id = detail::get_lane_id(lane);
                coord_mma[-3] = r;
                coord_mma[-2] = lane_id;
                auto root_coords = lt_tile.root_coords(coord_mma);

                out.reg[lane][r] = fn(reg[lane][r], mats.reg[lane][r]..., root_coords);
            }
        });
        return out;
    }

    // -------------------------------------------------------------------------
    // Data
    // -------------------------------------------------------------------------
    alignas(16) uint reg[NUM_LANES][NUM_REGS];
};

// =============================================================================
// Type Aliases
// =============================================================================

template <DType T> using MMAMatrixA = MMAMatrix<T, MatrixLayout::A>;
template <DType T> using MMAMatrixB = MMAMatrix<T, MatrixLayout::B>;
template <MatrixLayout L> using HMMAMatrix = MMAMatrix<DType::F16, L>;
using HMMAMatrixA = HMMAMatrix<MatrixLayout::A>;
using HMMAMatrixB = HMMAMatrix<MatrixLayout::B>;

template <MatrixLayout L>
struct Q2HResult {
    MMAMatrix<DType::F16, L> lo;
    MMAMatrix<DType::F16, L> hi;
};

DEVICE_HOST inline MMAMatrixA<DType::F8> h2q(const MMAMatrixA<DType::F16>& h0,
                                             const MMAMatrixA<DType::F16>& h1) noexcept {
    MMAMatrixA<DType::F8> q;
    ML_UNROLL
    for (int lane = 0; lane < MMAMatrixA<DType::F16>::NUM_LANES; ++lane) {
        ML_UNROLL
        for (int i = 0; i < MMAMatrixA<DType::F16>::NUM_REGS; ++i) {
#if defined(__CUDA_ARCH__)
            uint h0_reg = 0;
            uint h1_reg = 0;
            if (i < 2) {
                h0_reg = h0.reg[lane][i];
                h1_reg = h0.reg[lane][i + 2];
            } else {
                h0_reg = h1.reg[lane][i - 2];
                h1_reg = h1.reg[lane][i];
            }
            q.reg[lane][i] = _cvt_hx4_e4m3x4(h0_reg, h1_reg);
#else
            uint h0_reg = 0;
            uint h1_reg = 0;
            if (i < 2) {
                h0_reg = h0.reg[lane][i];
                h1_reg = h0.reg[lane][i + 2];
            } else {
                h0_reg = h1.reg[lane][i - 2];
                h1_reg = h1.reg[lane][i];
            }
            q.reg[lane][i] = detail::float_h2x4_to_fp8x4(h0_reg, h1_reg);
#endif
        }
    }
    return q;
}

DEVICE_HOST inline MMAMatrixB<DType::F8> h2q(const MMAMatrixB<DType::F16>& h0,
                                             const MMAMatrixB<DType::F16>& h1) noexcept {
    MMAMatrixB<DType::F8> q;
    ML_UNROLL
    for (int lane = 0; lane < MMAMatrixB<DType::F16>::NUM_LANES; ++lane) {
        ML_UNROLL
        for (int i = 0; i < MMAMatrixB<DType::F16>::NUM_REGS; ++i) {
            const int2 q_rc = MMAMatrixB<DType::F8>::to_reg_rc(i);
            const auto& h = (q_rc.x == 0) ? h0 : h1;
            const int h_reg0 = MMAMatrixB<DType::F16>::to_reg_idx(0, q_rc.y);
            const int h_reg1 = MMAMatrixB<DType::F16>::to_reg_idx(1, q_rc.y);
#if defined(__CUDA_ARCH__)
            q.reg[lane][i] = _cvt_hx4_e4m3x4(h.reg[lane][h_reg0], h.reg[lane][h_reg1]);
#else
            q.reg[lane][i] = detail::float_h2x4_to_fp8x4(h.reg[lane][h_reg0], h.reg[lane][h_reg1]);
#endif
        }
    }
    return q;
}

DEVICE_HOST inline Q2HResult<MatrixLayout::A> q2h(const MMAMatrixA<DType::F8>& q) noexcept {
    Q2HResult<MatrixLayout::A> out{};
    ML_UNROLL
    for (int lane = 0; lane < MMAMatrixA<DType::F8>::NUM_LANES; ++lane) {
        ML_UNROLL
        for (int i = 0; i < MMAMatrixA<DType::F8>::NUM_REGS; ++i) {
#if defined(__CUDA_ARCH__)
            const uint2 h = _cvt_e4m3x4_hx4(q.reg[lane][i]);
#else
            const uint8_t b0 = static_cast<uint8_t>((q.reg[lane][i] >> 0) & 0xFF);
            const uint8_t b1 = static_cast<uint8_t>((q.reg[lane][i] >> 8) & 0xFF);
            const uint8_t b2 = static_cast<uint8_t>((q.reg[lane][i] >> 16) & 0xFF);
            const uint8_t b3 = static_cast<uint8_t>((q.reg[lane][i] >> 24) & 0xFF);
            const half2 h0 = __halves2half2(__float2half_rn(detail::fp8_e4m3_to_float(b0)),
                                            __float2half_rn(detail::fp8_e4m3_to_float(b1)));
            const half2 h1 = __halves2half2(__float2half_rn(detail::fp8_e4m3_to_float(b2)),
                                            __float2half_rn(detail::fp8_e4m3_to_float(b3)));
            const uint2 h = make_uint2(bitcast<uint>(h0), bitcast<uint>(h1));
#endif
            if (i < 2) {
                out.lo.reg[lane][i] = h.x;
                out.lo.reg[lane][i + 2] = h.y;
            } else {
                out.hi.reg[lane][i - 2] = h.x;
                out.hi.reg[lane][i] = h.y;
            }
        }
    }
    return out;
}

DEVICE_HOST inline Q2HResult<MatrixLayout::B> q2h(const MMAMatrixB<DType::F8>& q) noexcept {
    Q2HResult<MatrixLayout::B> out{};
    ML_UNROLL
    for (int lane = 0; lane < MMAMatrixB<DType::F8>::NUM_LANES; ++lane) {
        ML_UNROLL
        for (int i = 0; i < MMAMatrixB<DType::F8>::NUM_REGS; ++i) {
#if defined(__CUDA_ARCH__)
            const uint2 h = _cvt_e4m3x4_hx4(q.reg[lane][i]);
#else
            const uint8_t b0 = static_cast<uint8_t>((q.reg[lane][i] >> 0) & 0xFF);
            const uint8_t b1 = static_cast<uint8_t>((q.reg[lane][i] >> 8) & 0xFF);
            const uint8_t b2 = static_cast<uint8_t>((q.reg[lane][i] >> 16) & 0xFF);
            const uint8_t b3 = static_cast<uint8_t>((q.reg[lane][i] >> 24) & 0xFF);
            const half2 h0 = __halves2half2(__float2half_rn(detail::fp8_e4m3_to_float(b0)),
                                            __float2half_rn(detail::fp8_e4m3_to_float(b1)));
            const half2 h1 = __halves2half2(__float2half_rn(detail::fp8_e4m3_to_float(b2)),
                                            __float2half_rn(detail::fp8_e4m3_to_float(b3)));
            const uint2 h = make_uint2(bitcast<uint>(h0), bitcast<uint>(h1));
#endif
            out.lo.reg[lane][i] = h.x;
            out.hi.reg[lane][i] = h.y;
        }
    }
    return out;
}

// =============================================================================
// Free Function: Tensor Mapping
// =============================================================================

/// Free function wrapper for MMAMatrixA::map_tensor.
/// Enables ADL and provides a familiar functional interface.
template <typename F, DType T, typename LT = typename MMAMatrixA<T>::LayoutType, typename... Mat>
    requires ((sizeof...(Mat) == 0 || (std::same_as<Mat, MMAMatrixA<T>> && ...)) &&
              IsLayoutLike<LT>)
DEVICE_HOST auto map_tensor(
        F fn,
        const MMAMatrixA<T>& m0,
        const LT& layout = MMAMatrixA<T>::LayoutType(),
        const IVec<LT::rank()>& coord = {},
        const Mat&... mats) noexcept -> MMAMatrixA<T> {

    return m0.map_tensor(fn, layout, coord, mats...);
}

// =============================================================================
// Matrix Multiply-Accumulate
// =============================================================================

DEVICE_HOST inline MMAMatrixA<DType::F16> mma(const MMAMatrixA<DType::F16>& a,
                                              const MMAMatrixB<DType::F16>& b,
                                              const MMAMatrixA<DType::F16>& c) noexcept {
    MMAMatrixA<DType::F16> result;

#if defined(__CUDA_ARCH__)
    // GPU: Use tensor core MMA instructions
    uint4 a_regs = {a.reg[0][0], a.reg[0][1], a.reg[0][2], a.reg[0][3]};
    uint2 b_regs0 = {b.reg[0][0], b.reg[0][1]};
    uint2 b_regs1 = {b.reg[0][2], b.reg[0][3]};
    uint2 c_regs0 = {c.reg[0][0], c.reg[0][1]};
    uint2 c_regs1 = {c.reg[0][2], c.reg[0][3]};

    uint2 d0 = _hmma(a_regs, b_regs0, c_regs0);
    uint2 d1 = _hmma(a_regs, b_regs1, c_regs1);

    result.reg[0][0] = d0.x;
    result.reg[0][1] = d0.y;
    result.reg[0][2] = d1.x;
    result.reg[0][3] = d1.y;
#else
    // CPU: Reference implementation
    constexpr int M = MMAMatrixA<DType::F16>::ROWS;
    constexpr int N = MMAMatrixA<DType::F16>::COLS;

    ML_UNROLL
    for (int row = 0; row < M; ++row) {
        ML_UNROLL
        for (int col = 0; col < N; ++col) {
            half acc = __float2half_rn(c.get_elem(row, col));
            ML_UNROLL
            for (int k = 0; k < N; ++k) {
                acc = hfma1(__float2half_rn(a.get_elem(row, k)),
                            __float2half_rn(b.get_elem(k, col)),
                            acc);
            }
            result.set_elem(row, col, __half2float(acc));
        }
    }
#endif

    return result;
}

DEVICE_HOST inline MMAMatrixA<DType::F16> mma(const MMAMatrixA<DType::F8>& a,
                                              const MMAMatrixB<DType::F8>& b,
                                              const MMAMatrixA<DType::F16>& c) noexcept {
    MMAMatrixA<DType::F16> result;

#if defined(__CUDA_ARCH__)
    uint4 a_regs = {a.reg[0][0], a.reg[0][1], a.reg[0][2], a.reg[0][3]};
    uint2 b_regs0 = {b.reg[0][0], b.reg[0][1]};
    uint2 b_regs1 = {b.reg[0][2], b.reg[0][3]};
    uint2 c_regs0 = {c.reg[0][0], c.reg[0][1]};
    uint2 c_regs1 = {c.reg[0][2], c.reg[0][3]};

    uint2 d0 = _qmma(a_regs, b_regs0, c_regs0);
    uint2 d1 = _qmma(a_regs, b_regs1, c_regs1);

    result.reg[0][0] = d0.x;
    result.reg[0][1] = d0.y;
    result.reg[0][2] = d1.x;
    result.reg[0][3] = d1.y;
#else
    constexpr int M = MMAMatrixA<DType::F16>::ROWS;
    constexpr int N = MMAMatrixA<DType::F16>::COLS;
    constexpr int K = MMAMatrixA<DType::F8>::COLS;

    ML_UNROLL
    for (int row = 0; row < M; ++row) {
        ML_UNROLL
        for (int col = 0; col < N; ++col) {
            float acc = c.get_elem(row, col);
            ML_UNROLL
            for (int k = 0; k < K; ++k) {
                acc += a.get_elem(row, k) * b.get_elem(k, col);
            }
            result.set_elem(row, col, acc);
        }
    }
#endif

    return result;
}

// =============================================================================
// FP32 accumulation: m16n8k16 fp16 HMMA with fp32 C / D
// =============================================================================
// Accumulator of an M16 x (8 Halves) tile: c[h] = the PTX m16n8 fp32 C / D fragment of column block h (c[h][j] at row
// lane / 4 + 8 (j >> 1), col 8 h + 2 (lane % 4) + (j & 1)).  The element pair (c[h][2 r], c[h][2 r + 1]) sits where register
// r + 2 h of MMAMatrix<F16, A> (the fp16 accumulator) holds its half2: pair(i) / MMAMatrix::lane_row / lane_col / the fragment
// cursors of the views serve both accumulators.
template <int Halves = 2>
struct MMAAccF32 {
    static_assert(Halves == 1 || Halves == 2, "MMAAccF32 covers one or two m16n8 column blocks");
    static constexpr int NUM_PAIRS = 2 * Halves;
    float c[Halves][4]; //!< FP32 accumulator fragments per column block, with four values per lane.

    DEVICE_HOST void fill(float value) noexcept {
        ML_UNROLL
        for (int h = 0; h < Halves; ++h) {
            ML_UNROLL
            for (int j = 0; j < 4; ++j) c[h][j] = value;
        }
    }
    // per-column initial value (bias): v[h] = the values of the lane's column pair of block h
    DEVICE_HOST void fill_cols(const float2 (&v)[Halves]) noexcept {
        ML_UNROLL
        for (int h = 0; h < Halves; ++h) {
            c[h][0] = v[h].x; c[h][1] = v[h].y; c[h][2] = v[h].x; c[h][3] = v[h].y;
        }
    }
    // element pair of the fp16-accumulator register i (MMAMatrix<F16, A> position)
    DEVICE_HOST float2 pair(int i) const noexcept { return make_float2(c[i >> 1][2 * (i & 1)], c[i >> 1][2 * (i & 1) + 1]); }
};

#if defined(__CUDACC__)
// (device only: the fp32-accumulating MMAs have no host simulation)
namespace detail {
/** Accumulate one m16n8k16 FP16 matrix product into an FP32 fragment.
 * The instruction is non-volatile so it can be scheduled with surrounding arithmetic;
 * input fragment loads are ordered by their own barriers.
 * @param[in,out] d Four lane-local accumulator values, updated with the matrix product.
 * @param[in] a Left FP16 input fragment.
 * @param[in] b0 First packed register of the right FP16 input fragment.
 * @param[in] b1 Second packed register of the right FP16 input fragment.
 */
DEVICE inline void hmma_f32(float (&d)[4], const MMAMatrixA<DType::F16>& a, uint b0, uint b1) noexcept {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.reg[0][0]), "r"(a.reg[0][1]), "r"(a.reg[0][2]), "r"(a.reg[0][3]), "r"(b0), "r"(b1));
}
} // namespace detail

/** Add an FP16 matrix product covering both column blocks to an FP32 accumulator.
 * @param[in] a Left FP16 input fragment.
 * @param[in] b Right FP16 input fragment representing a 16-by-16 tile.
 * @param[in] c Initial FP32 accumulator fragments for both column blocks.
 * @return FP32 accumulator containing c + a * b.
 */
DEVICE inline MMAAccF32<2> mma(const MMAMatrixA<DType::F16>& a,
                                    const MMAMatrixB<DType::F16>& b,
                                    const MMAAccF32<2>& c) noexcept {
    MMAAccF32<2> d = c;
    detail::hmma_f32(d.c[0], a, b.reg[0][0], b.reg[0][1]);
    detail::hmma_f32(d.c[1], a, b.reg[0][2], b.reg[0][3]);
    return d;
}

/** Add one eight-column block of an FP16 matrix product to an FP32 accumulator.
 * @tparam H Column block of the 16-by-16 right tile: zero or one.
 * @param[in] a Left FP16 input fragment.
 * @param[in] b Right FP16 input fragment, with m16n8 operands packed in pairs.
 * @param[in] c Initial FP32 accumulator fragment for the selected column block.
 * @return FP32 accumulator containing c + a * b[:, 8 * H .. 8 * H + 7].
 */
template <int H>
DEVICE inline MMAAccF32<1> mma_half(const MMAMatrixA<DType::F16>& a,
                                         const MMAMatrixB<DType::F16>& b,
                                         const MMAAccF32<1>& c) noexcept {
    static_assert(H == 0 || H == 1, "mma_half: column block 0 or 1");
    MMAAccF32<1> d = c;
    detail::hmma_f32(d.c[0], a, b.reg[0][2 * H], b.reg[0][2 * H + 1]);
    return d;
}
#endif

// Per-column vector (bias, scale, clamp bound) at the columns of a 16 x 16 accumulator fragment: the lane's two column pairs
// (cols col0 + MMAMatrix<F16, A>::lane_col(lane, 0) and + 8) loaded once; pair(i) = the values of the columns of register i.
template <typename E2>
struct FragColPairs {
    E2 v[2]; //!< Lane-local value pairs for the two eight-column blocks.
    template <typename E>
    DEVICE_HOST FragColPairs(const E* vec, int col0, int lane) noexcept {
        const int col = col0 + MMAMatrixA<DType::F16>::lane_col(lane, 0);
        static_assert(detail::is_bitcopyable_v<E2> && detail::is_bitcopyable_v<E>);
#if defined(__CUDA_ARCH__)   // (device: one pair load each; col is even, so vec + col is aligned for E2)
        v[0] = *reinterpret_cast<const E2*>(vec + col);
        v[1] = *reinterpret_cast<const E2*>(vec + col + 8);
#else
        ::memcpy(&v[0], vec + col, sizeof(E2));
        ::memcpy(&v[1], vec + col + 8, sizeof(E2));
#endif
    }
    FragColPairs() noexcept = default;
    DEVICE_HOST E2 pair(int i) const noexcept { return v[i >> 1]; }
    // the value pair of register i only (one load)
    template <typename E>
    DEVICE_HOST static E2 at(const E* vec, int col0, int lane, int i) noexcept {
        static_assert(detail::is_bitcopyable_v<E2> && detail::is_bitcopyable_v<E>);
#if defined(__CUDA_ARCH__)   // (one pair load; the pair's column is even, so aligned for E2)
        return *reinterpret_cast<const E2*>(vec + col0 + MMAMatrixA<DType::F16>::lane_col(lane, i));
#else
        E2 value;
        ::memcpy(&value, vec + col0 + MMAMatrixA<DType::F16>::lane_col(lane, i), sizeof(E2));
        return value;
#endif
    }
};

} // namespace mlbased_core

#endif // CUPHY_ML_CHEST_MODEL_CORE_MMA_HPP
