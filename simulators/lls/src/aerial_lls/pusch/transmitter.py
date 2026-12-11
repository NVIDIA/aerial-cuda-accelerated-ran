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

"""Eager LLS PUSCH transmit vertical slice."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np
import torch
from numpy.typing import NDArray

from aerial_lls.common import (
    generate_dmrs,
    generate_transform_precoding_dmrs,
    layer_map,
    map_resources,
    modulate,
    ofdm_modulate,
    scramble,
)
from aerial_lls.fec.crc import add_crc
from aerial_lls.fec.ldpc import encode_ldpc, rate_match, segment_code_blocks
from aerial_lls.runtime.device_constants import device_resource

from .config import CodingConfig as _CodingConfig
from .config import PuschCaseConfig
from .uci import (
    PuschUciRoute,
    encode_uci,
    multiplex_uci_ulsch,
    scramble_uci,
)

TRACE_ORDER = (
    "transport_block_crc",
    "code_block_segments",
    "ldpc_encoded_blocks",
    "rate_matched_bits",
    "scrambled_bits",
    "layer_mapped_bits",
    "modulated_symbols",
    "precoded_symbols",
    "data_resource_indices",
    "data_mapped_grid",
    "transform_precoding_enabled",
    "dmrs_sequence",
    "dmrs_mapped_indices",
    "resource_grid",
    "ofdm_frequency_input",
    "ofdm_time_waveform",
)


@dataclass(frozen=True, slots=True)
class PuschTxResult:
    resource_grid: torch.Tensor
    time_waveform: torch.Tensor
    trace: Mapping[str, torch.Tensor]


@dataclass(frozen=True, slots=True)
class TraceDivergence:
    name: str
    reason: str
    actual_shape: tuple[int, ...]
    expected_shape: tuple[int, ...]


# Frozen from LLS ``shared/loadPrecodingMatrix.py``.  Values already carry
# LLS's FP16 table quantization, so constructing the matrix on the active GPU
# does not introduce a host numerical dependency.
_PRECODING_MATRICES = (
    ((1, 2), (0.70703125 + 0j, 0 + 0.70703125j)),
    ((1, 2), (0.70703125 + 0j, 0 - 0.70703125j)),
    ((1, 4), (0.5 + 0j, 0 + 0.5j, -0.5 + 0j, 0 - 0.5j)),
    ((1, 4), (0.5 + 0j, 0 + 0.5j, 0 + 0.5j, -0.5 + 0j)),
    ((2, 2), (0.5 + 0j, 0.5 + 0j, 0.5 + 0j, -0.5 + 0j)),
    ((2, 2), (0.5 + 0j, 0 + 0.5j, 0.5 + 0j, 0 - 0.5j)),
    (
        (2, 4),
        (
            0.353515625 + 0j,
            0 - 0.353515625j,
            0.353515625 + 0j,
            0 - 0.353515625j,
            0.353515625 + 0j,
            0 - 0.353515625j,
            -0.353515625 + 0j,
            0 + 0.353515625j,
        ),
    ),
    (
        (2, 4),
        (
            0.353515625 + 0j,
            0 - 0.353515625j,
            0 + 0.353515625j,
            0.353515625 + 0j,
            0.353515625 + 0j,
            0 - 0.353515625j,
            0 - 0.353515625j,
            -0.353515625 + 0j,
        ),
    ),
    (
        (3, 4),
        (
            0.28857421875 + 0j,
            -0.28857421875 + 0j,
            0.28857421875 + 0j,
            -0.28857421875 + 0j,
            0.28857421875 + 0j,
            0.28857421875 + 0j,
            0.28857421875 + 0j,
            0.28857421875 + 0j,
            0.28857421875 + 0j,
            -0.28857421875 + 0j,
            -0.28857421875 + 0j,
            0.28857421875 + 0j,
        ),
    ),
    (
        (3, 4),
        (
            0.28857421875 + 0j,
            -0.28857421875 + 0j,
            0 + 0.28857421875j,
            0 - 0.28857421875j,
            0.28857421875 + 0j,
            0.28857421875 + 0j,
            0 + 0.28857421875j,
            0 + 0.28857421875j,
            0.28857421875 + 0j,
            -0.28857421875 + 0j,
            0 - 0.28857421875j,
            0 + 0.28857421875j,
        ),
    ),
    (
        (4, 4),
        (
            0.25 + 0j,
            0.25 + 0j,
            0.25 + 0j,
            0.25 + 0j,
            0.25 + 0j,
            -0.25 + 0j,
            0.25 + 0j,
            -0.25 + 0j,
            0.25 + 0j,
            0.25 + 0j,
            -0.25 + 0j,
            -0.25 + 0j,
            0.25 + 0j,
            -0.25 + 0j,
            -0.25 + 0j,
            0.25 + 0j,
        ),
    ),
    (
        (4, 4),
        (
            0.25 + 0j,
            0.25 + 0j,
            0 + 0.25j,
            0 + 0.25j,
            0.25 + 0j,
            -0.25 + 0j,
            0 + 0.25j,
            0 - 0.25j,
            0.25 + 0j,
            0.25 + 0j,
            0 - 0.25j,
            0 - 0.25j,
            0.25 + 0j,
            -0.25 + 0j,
            0 - 0.25j,
            0 + 0.25j,
        ),
    ),
    ((1, 2), (1 + 0j, 1 + 0j)),
    (
        (4, 4),
        (
            1 + 0j,
            0 + 0j,
            0 + 0j,
            0 + 0j,
            0 + 0j,
            1 + 0j,
            0 + 0j,
            0 + 0j,
            0 + 0j,
            0 + 0j,
            1 + 0j,
            0 + 0j,
            0 + 0j,
            0 + 0j,
            0 + 0j,
            1 + 0j,
        ),
    ),
    ((1, 4), (1 + 0j, 0 + 0j, 1 + 0j, 0 + 0j)),
)


def _device_precoding_matrix(
    matrix_index: int,
    layers: int,
    ports: int,
    device: str,
    dtype: torch.dtype,
) -> torch.Tensor:
    key = (matrix_index, layers, ports, device, dtype)
    return device_resource(
        "pusch:precoding-matrix",
        key,
        lambda: _build_device_precoding_matrix(*key),
        family="pusch",
        kind="device-table",
        estimated_peak_bytes=layers
        * ports
        * torch.empty((), dtype=dtype).element_size(),
    )


def _build_device_precoding_matrix(
    matrix_index: int,
    layers: int,
    ports: int,
    device: str,
    dtype: torch.dtype,
) -> torch.Tensor:
    try:
        dimensions, values = _PRECODING_MATRICES[matrix_index - 1]
    except IndexError as error:
        raise NotImplementedError(
            f"PUSCH precoding matrix {matrix_index} is not migrated"
        ) from error
    if dimensions != (layers, ports):
        raise ValueError(
            "PUSCH precoding matrix does not match the configured dimensions"
        )
    # LLS reshapes its flat table in Fortran order to (ports, layers).
    return (
        torch.as_tensor(values, dtype=dtype, device=torch.device(device))
        .reshape(layers, ports)
        .transpose(0, 1)
        .contiguous()
    )


def precoding_matrix(
    config: PuschCaseConfig,
    device: torch.device,
    *,
    dtype: torch.dtype = torch.complex128,
) -> torch.Tensor | None:
    if not config.precoding_enabled:
        return None
    return _device_precoding_matrix(
        matrix_index=config.precoding_matrix_index,
        layers=config.allocation.layers,
        ports=config.carrier.tx_antennas,
        device=str(device),
        dtype=dtype,
    )


def _multiplex_pusch_uci_payloads(
    config: PuschCaseConfig,
    target: torch.device,
    harq_payload: torch.Tensor | None,
    csi1_payload: torch.Tensor | None,
    csi2_payload: torch.Tensor | None,
    prepared_uci_route: PuschUciRoute,
    coding: _CodingConfig,
    matched: torch.Tensor,
) -> torch.Tensor:
    """Encode configured UCI payloads and multiplex them with the existing rate-matched ULSCH bits."""
    empty_payload = torch.empty(0, dtype=torch.uint8, device=target)
    if config.harq_ack_bit_length and harq_payload is None:
        raise ValueError("UCI-on-PUSCH requires the configured HARQ payload")
    if config.csi_part1_bit_length and csi1_payload is None:
        raise ValueError("UCI-on-PUSCH requires the configured CSI-Part-1 payload")
    if config.csi_part2_bit_length and csi2_payload is None:
        raise ValueError("UCI-on-PUSCH requires the configured CSI-Part-2 payload")
    encoded_harq = encode_uci(
        empty_payload if harq_payload is None else harq_payload,
        prepared_uci_route.harq_rate_matched_bits,
        coding.modulation_order,
    )
    encoded_csi1 = encode_uci(
        empty_payload if csi1_payload is None else csi1_payload,
        prepared_uci_route.csi1_rate_matched_bits,
        coding.modulation_order,
    )
    encoded_csi2 = encode_uci(
        empty_payload if csi2_payload is None else csi2_payload,
        prepared_uci_route.csi2_rate_matched_bits,
        coding.modulation_order,
    )
    matched = multiplex_uci_ulsch(
        harq=encoded_harq,
        csi1=encoded_csi1,
        csi2=encoded_csi2,
        ulsch=matched,
        route=prepared_uci_route,
    )
    return matched


def _generate_pusch_dmrs(
    config: PuschCaseConfig, device: torch.device, complex_dtype: torch.dtype
) -> torch.Tensor:
    """Generate the configured slot's ordinary or transform-precoded DMRS."""
    carrier = config.carrier
    slot_number = (
        carrier.slot_index
        if carrier.frame_slot_index is None
        else carrier.frame_slot_index
    )
    if config.transform_precoding:
        dmrs, _groups, _sequences = generate_transform_precoding_dmrs(
            slot_number=slot_number,
            frame_slots=10 * 2**carrier.numerology,
            symbols_per_slot=carrier.symbols_per_slot,
            rb_size=config.allocation.rb_size,
            symbols=config.dmrs.symbols,
            pusch_identity=config.pusch_identity,
            group_or_sequence_hopping=config.group_or_sequence_hopping,
            device=device,
            dtype=complex_dtype,
        )
        return dmrs
    return generate_dmrs(
        slot_number=slot_number,
        symbols_per_slot=carrier.symbols_per_slot,
        subcarriers=carrier.subcarriers,
        symbols=config.dmrs.symbols,
        scrambling_identity=config.dmrs.scrambling_identity,
        scid=config.dmrs.scid,
        device=device,
        dtype=complex_dtype,
    )


def transmit_eager(
    config: PuschCaseConfig,
    payload: torch.Tensor,
    *,
    device: torch.device | str | None = None,
    prepared_dmrs: torch.Tensor | None = None,
    prepared_uci_route: PuschUciRoute | None = None,
    harq_payload: torch.Tensor | None = None,
    csi1_payload: torch.Tensor | None = None,
    csi2_payload: torch.Tensor | None = None,
    complex_dtype: torch.dtype = torch.complex128,
) -> PuschTxResult:
    """Run the GPU-native PUSCH eager path without oracle delegation."""

    target = torch.device(device) if device is not None else payload.device
    bits = torch.as_tensor(payload, dtype=torch.uint8, device=target).reshape(-1)
    coding = config.coding
    if bits.numel() != coding.transport_block_size:
        raise ValueError(
            f"payload has {bits.numel()} bits; expected {coding.transport_block_size}"
        )

    trace: dict[str, torch.Tensor] = {}
    transport_crc, _crc = add_crc(bits, coding.transport_crc)
    trace["transport_block_crc"] = transport_crc
    segments = segment_code_blocks(
        transport_with_crc=transport_crc,
        blocks=coding.code_blocks,
        block_size=coding.code_block_size,
        filler_bits=coding.filler_bits,
        block_payload_size=coding.code_block_payload_size,
    )
    trace["code_block_segments"] = segments
    encoded = encode_ldpc(
        segments,
        blocks=coding.code_blocks,
        block_size=coding.code_block_size,
        filler_bits=coding.filler_bits,
        base_graph=coding.base_graph,
        lifting_set_index=coding.lifting_set_index,
        lifting_size=coding.lifting_size,
    )
    trace["ldpc_encoded_blocks"] = encoded
    filler_start = max(
        0,
        coding.code_block_size - coding.filler_bits - 2 * coding.lifting_size,
    )
    filler_stop = max(0, coding.code_block_size - 2 * coding.lifting_size)
    matched = rate_match(
        encoded,
        blocks=coding.code_blocks,
        modulation_order=coding.modulation_order,
        layers=config.allocation.layers,
        redundancy_version=coding.redundancy_version,
        base_graph=coding.base_graph,
        lifting_size=coding.lifting_size,
        nref=coding.nref,
        output_length=(
            coding.rate_matched_bits
            if prepared_uci_route is None
            else prepared_uci_route.ulsch_rate_matched_bits
        ),
        filler_range=(filler_start, filler_stop),
    )
    if prepared_uci_route is not None:
        matched = _multiplex_pusch_uci_payloads(
            config=config,
            target=target,
            harq_payload=harq_payload,
            csi1_payload=csi1_payload,
            csi2_payload=csi2_payload,
            prepared_uci_route=prepared_uci_route,
            coding=coding,
            matched=matched,
        )
    trace["rate_matched_bits"] = matched
    if prepared_uci_route is None:
        _sequence, scrambled = scramble(
            matched, config.data_scrambling_identity, config.rnti
        )
    else:
        scrambled = scramble_uci(matched, config.data_scrambling_identity, config.rnti)
    trace["scrambled_bits"] = scrambled
    mapped_bits = layer_map(
        scrambled, config.allocation.layers, coding.modulation_order
    )
    trace["layer_mapped_bits"] = mapped_bits
    if complex_dtype not in (torch.complex64, torch.complex128):
        raise ValueError("PUSCH transmit dtype must be complex64 or complex128")
    symbols = modulate(mapped_bits, coding.modulation, complex_dtype=complex_dtype)
    symbols = symbols.reshape(config.allocation.layers, -1).transpose(0, 1).contiguous()
    trace["modulated_symbols"] = symbols

    dmrs = prepared_dmrs
    if dmrs is None:
        dmrs = _generate_pusch_dmrs(config, target, complex_dtype)
    elif dmrs.device != target or dmrs.dtype != complex_dtype:
        raise ValueError("prepared DMRS must match the execution device and dtype")
    resources = map_resources(
        symbols,
        subcarriers=config.carrier.subcarriers,
        symbols_per_slot=config.carrier.symbols_per_slot,
        antennas=config.carrier.tx_antennas,
        layers=config.allocation.layers,
        start_prb_one_based=config.allocation.start_prb_one_based,
        frequency_elements=config.allocation.frequency_elements,
        data_symbols=config.allocation.data_symbols,
        dmrs_symbols=config.dmrs.symbols,
        cdm_groups_without_data=config.dmrs.cdm_groups_without_data,
        dmrs_sequence=dmrs,
        dmrs_port_indices=config.dmrs.port_indices,
        dmrs_energy=config.dmrs.energy,
        normalize_power_over_layers=config.normalize_power_over_layers,
        transform_precoding=config.transform_precoding,
        precoding_matrix=precoding_matrix(config, target, dtype=complex_dtype),
    )
    trace.update(resources)
    trace["transform_precoding_enabled"] = torch.full(
        (1,), int(config.transform_precoding), dtype=torch.uint8, device=target
    )
    trace["dmrs_sequence"] = dmrs
    grid = resources["resource_grid"]
    trace["ofdm_frequency_input"] = grid
    waveform = ofdm_modulate(
        grid,
        fft_size=config.carrier.fft_size,
        cp_long=config.carrier.cp_long,
        cp_short=config.carrier.cp_short,
        numerology=config.carrier.numerology,
        slot_index=config.carrier.slot_index,
        samples_per_slot=config.carrier.samples_per_slot,
    )
    trace["ofdm_time_waveform"] = waveform
    return PuschTxResult(
        resource_grid=grid,
        time_waveform=waveform,
        trace=MappingProxyType({name: trace[name] for name in TRACE_ORDER}),
    )


def first_trace_divergence(
    actual: Mapping[str, torch.Tensor],
    expected: Mapping[str, NDArray[np.generic]],
    *,
    trace_order: tuple[str, ...] = TRACE_ORDER,
) -> TraceDivergence | None:
    for name in trace_order:
        if name not in actual or name not in expected:
            return TraceDivergence(
                name=name,
                reason="missing trace point",
                actual_shape=tuple(actual[name].shape) if name in actual else (),
                expected_shape=tuple(expected[name].shape) if name in expected else (),
            )
        actual_value = actual[name].detach().cpu().contiguous().numpy()
        expected_value = np.ascontiguousarray(expected[name])
        if actual_value.shape != expected_value.shape:
            return TraceDivergence(
                name=name,
                reason="shape mismatch",
                actual_shape=actual_value.shape,
                expected_shape=expected_value.shape,
            )
        if actual_value.dtype != expected_value.dtype:
            return TraceDivergence(
                name=name,
                reason=f"dtype mismatch: {actual_value.dtype} != {expected_value.dtype}",
                actual_shape=actual_value.shape,
                expected_shape=expected_value.shape,
            )
        if not np.array_equal(actual_value, expected_value, equal_nan=True):
            return TraceDivergence(
                name=name,
                reason="exact value mismatch",
                actual_shape=actual_value.shape,
                expected_shape=expected_value.shape,
            )
    return None
