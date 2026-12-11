# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""LLS production fronthaul compression projections."""

from __future__ import annotations

from typing import Any

import numpy as np


def _matlab_round(value: Any) -> np.ndarray:
    values = np.asarray(value, dtype=np.float64)
    return np.sign(values) * np.floor(np.abs(values) + 0.5)


def fp16nv(value: Any, algorithm: int = 2) -> np.ndarray:
    """Project real values through LLS's NVIDIA FP16 compatibility model."""

    values = np.asarray(value, dtype=np.float64)
    shape = values.shape
    if algorithm in (0, 1):
        return values.astype(np.float16).astype(np.float32).reshape(shape)
    if algorithm != 2:
        raise ValueError("fp16 algorithm is not supported")
    flattened = values.reshape(-1)
    smallest_subnormal = 2 ** (-14 - 10)
    largest_subnormal = 2**-14 * (1 - 2**-10)
    largest_normal = (2 - 2**-10) * 2**15
    result = flattened.copy()
    result[flattened > largest_normal] = np.inf
    result[flattened < -largest_normal] = -np.inf
    zero = (flattened > -smallest_subnormal) & (flattened < smallest_subnormal)
    result[zero] = 0
    positive_subnormal = (flattened >= smallest_subnormal) & (
        flattened <= largest_subnormal
    )
    result[positive_subnormal] = _matlab_round(
        flattened[positive_subnormal] * 2 ** (14 + 10)
    ) / 2 ** (14 + 10)
    negative_subnormal = (flattened <= -smallest_subnormal) & (
        flattened >= -largest_subnormal
    )
    step = 2 ** (-14 - 10)
    result[negative_subnormal] = (
        _matlab_round(flattened[negative_subnormal] / step) * step
    )
    positive_normal = (flattened <= largest_normal) & (flattened > largest_subnormal)
    positive_values = flattened[positive_normal]
    if positive_values.size:
        steps = 2.0 ** (np.floor(np.log2(positive_values)) - 10)
        result[positive_normal] = _matlab_round(positive_values / steps) * steps
    negative_normal = (flattened >= -largest_normal) & (flattened < -largest_subnormal)
    negative_values = flattened[negative_normal]
    if negative_values.size:
        steps = 2.0 ** (np.floor(np.log2(-negative_values)) - 10)
        result[negative_normal] = _matlab_round(negative_values / steps) * steps
    return result.reshape(shape).astype(np.float32)


def _oran_beta(
    is_uplink: int,
    width: int,
    full_scale_offset: int = 0,
    reference_level: int = 0,
    maximum_resource_elements: int = 273 * 12,
    maximum_ul_amplitude: float = 65504.0,
) -> float:
    exponent_bits = 4
    full_scale_zero = (2 ** (width - 1) * 2 ** (2**exponent_bits - 1)) ** 2
    full_scale = full_scale_zero * 2.0 ** (-full_scale_offset)
    if is_uplink:
        beta = maximum_ul_amplitude / np.sqrt(full_scale)
    else:
        beta = np.sqrt(
            full_scale * 10 ** (reference_level / 10) / maximum_resource_elements
        )
    return float(np.float32(beta))


def _pack_prb_bytes(
    exponents: np.ndarray, samples: np.ndarray, width: int
) -> np.ndarray:
    values = np.asarray(samples, dtype=np.uint64)
    if values.ndim != 2 or values.shape[0] != 24:
        raise ValueError("BFP samples must have shape (24, nPRB)")
    resource_blocks = values.shape[1]
    record_bits = 8 + 24 * width
    packed = np.zeros((resource_blocks, record_bits // 8), dtype=np.uint8)
    packed[:, 0] = np.asarray(exponents, dtype=np.uint8).reshape(-1)
    bit_offset = 8
    for field in range(24):
        byte_offset = bit_offset // 8
        leading = bit_offset % 8
        field_bytes = (leading + width + 7) // 8
        trailing = field_bytes * 8 - leading - width
        shifted = values[field] << np.uint64(trailing)
        for byte in range(field_bytes):
            shift = np.uint64(8 * (field_bytes - 1 - byte))
            packed[:, byte_offset + byte] |= (
                (shifted >> shift) & np.uint64(0xFF)
            ).astype(np.uint8)
        bit_offset += width
    return packed.reshape(1, -1)


def _fh_bfp_compress(samples: Any, width: int) -> np.ndarray:
    values = np.asarray(samples, dtype=np.complex128).reshape(-1, order="F")
    resource_blocks = len(values) // 12
    iq_samples = np.vstack((np.floor(values.real), np.floor(values.imag)))
    prbs = iq_samples.reshape(24, resource_blocks, order="F")
    maxima = np.maximum(np.max(prbs, axis=0), np.abs(np.min(prbs, axis=0)) - 1)
    maxima[maxima < 1] = 1
    raw_exponent = np.floor(np.log2(maxima) + 1)
    exponents = np.maximum(raw_exponent - width + 1, np.zeros(resource_blocks)).astype(
        np.uint64
    )
    scaled = prbs * (2.0 ** (-exponents.astype(np.float64))).reshape(1, -1)
    unsigned = (scaled + (scaled < 0) * 2**width).astype(np.uint64)
    return _pack_prb_bytes(exponents, unsigned, width)


def oran_compress(
    grid: Any,
    is_uplink: int,
    *,
    maximum_resource_elements: int = 273 * 12,
    maximum_uplink_amplitude: float = 65504.0,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Apply LLS's default O-RAN FP16 and BFP projection."""

    values = np.asarray(grid, dtype=np.complex128)
    original_shape = values.shape
    if values.ndim == 1:
        values = values[:, None, None]
    elif values.ndim == 2:
        values = values[:, :, None]
    elif values.ndim != 3:
        raise ValueError("grid must have one, two, or three dimensions")
    projected = np.asarray(
        fp16nv(values.real) + 1j * fp16nv(values.imag), dtype=np.complex64
    )
    samples = projected.reshape(-1, 1, order="F").astype(np.complex128)
    compressed: list[np.ndarray] = []
    for width in (14, 9):
        beta = _oran_beta(
            is_uplink,
            width,
            maximum_resource_elements=maximum_resource_elements,
            maximum_ul_amplitude=maximum_uplink_amplitude,
        )
        if is_uplink:
            beta = 1 / beta
        compressed.append(_fh_bfp_compress(samples * beta, width))
    return compressed, projected.reshape(original_shape, order="F")


def oran_fixed_point(grid: Any, width: int = 16, beta: float = 2**11) -> np.ndarray:
    """Apply the ``oranFL2FX`` packed fixed-point projection."""

    values = np.asarray(grid, dtype=np.complex128)
    scaled = values * beta
    real = _matlab_round(scaled.real)
    imag = _matlab_round(scaled.imag)
    limit = 2 ** (width - 1)
    real = np.clip(real, -limit, limit - 1)
    imag = np.clip(imag, -limit, limit - 1)
    real += (2**width) * (real < 0)
    imag += (2**width) * (imag < 0)
    interleaved = np.empty(real.size * 2, dtype=np.uint64)
    interleaved[0::2] = real.reshape(-1, order="F").astype(np.uint64)
    interleaved[1::2] = imag.reshape(-1, order="F").astype(np.uint64)
    if width in (8, 16, 32, 64):
        packed = interleaved.astype(np.dtype(f">u{width // 8}"), copy=False).view(
            np.uint8
        )
    else:
        shifts = np.arange(width - 1, -1, -1, dtype=np.uint64)
        bits = ((interleaved[:, None] >> shifts) & 1).astype(np.uint8).reshape(-1)
        packed = np.packbits(bits, bitorder="big")
    return packed.reshape(1, -1)


def bfw_bfp_compress(
    beam_weights: Any,
    width: int,
    beta: float,
    receive_antennas: int,
    layers: int,
    prg_count: int,
) -> np.ndarray:
    ordered = np.transpose(np.asarray(beam_weights), (0, 2, 1))
    samples = (beta * ordered).reshape(-1, order="F")
    values = np.floor(
        np.vstack((np.real(samples), np.imag(samples))).T.reshape(-1)
    ).astype(np.int64)
    batches = values.reshape((2 * receive_antennas, prg_count * layers), order="F")
    maxima = np.maximum(np.max(batches, axis=0), np.abs(np.min(batches, axis=0)) - 1)
    maxima = np.maximum(maxima, 1)
    exponents = np.maximum(np.floor(np.log2(maxima) + 1).astype(int) - width + 1, 0)
    shifted = batches * np.power(2.0, -exponents)
    unsigned = np.floor(shifted + (shifted < 0) * 2**width).astype(np.int64)
    output: list[int] = []
    for batch in range(prg_count * layers):
        bits = f"{int(exponents[batch]):08b}" + "".join(
            f"{int(value):0{width}b}" for value in unsigned[:, batch]
        )
        output.extend(
            int(bits[index : index + 8], 2) for index in range(0, len(bits), 8)
        )
    packed = np.asarray(output, dtype=np.uint8)
    size = width * 2 * receive_antennas // 8 + 1
    return packed.reshape((size, prg_count, layers), order="F")
