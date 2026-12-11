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

"""Shared PUSCH artifact schemas, projections, and quantization."""

from __future__ import annotations

from dataclasses import replace as replace
from typing import Any

import h5py
import numpy as np
import torch

from aerial_lls import case_policy as _case_policy
from aerial_lls.artifacts.serialization.sinr_quantization import (
    quantize_post_eq_sinr,
    quantize_sinr,
    quantize_sinr_ehq,
)
from aerial_lls.common import generate_transform_precoding_dmrs
from aerial_lls.fronthaul.compression import fp16nv
from aerial_lls.pusch import indications as _indications
from aerial_lls.pusch.channel_estimator import _legacy_filter
from aerial_lls.pusch.config import PuschCaseConfig
from aerial_lls.pusch.rkhs import derive_pusch_rkhs_tables
from aerial_lls.pusch.uci import effective_harq_ack_bit_length
from aerial_lls.pusch.workflow import PuschCaseResult as PuschCaseResult

# Preserve the compatibility facade while keeping the canonical owners explicit.
_INVALID_FAPI_FIELDS = _case_policy.PUSCH_INVALID_FAPI_FIELDS
_INVALID_FAPI_OVERRIDES = _case_policy.PUSCH_INVALID_FAPI_OVERRIDES
_artifact_dmrs_positions = _indications.artifact_dmrs_positions
_rx_measurements = _indications.receiver_measurements
_receiver_uci_output = _indications.receiver_uci_output


def _bitmask(indices: tuple[int, ...], width: int) -> int:
    bits = [0] * int(width)
    for index in indices:
        if 1 <= int(index) <= int(width):
            bits[int(index) - 1] = 1
    return int("".join(str(bit) for bit in bits), 2)


def _padded_fapi_v3_csi2_fields(
    config: PuschCaseConfig,
) -> tuple[list[int], list[int], list[int], list[int]]:
    """Project compact CSI2 descriptors onto LLS's 16-by-4 ABI."""

    part1_counts = [0] * 16
    parameter_sizes = [0] * 64
    parameter_offsets = [0] * 64
    map_indices = [0] * 16
    parameter_index = 0
    for report, parameter_count in enumerate(config.csi2_part1_parameter_counts):
        if report >= 16 or parameter_count > 4:
            raise ValueError("FAPI-v3 CSI-Part-2 descriptor exceeds its fixed ABI")
        part1_counts[report] = parameter_count
        map_indices[report] = config.csi2_map_indices[report]
        for local_parameter in range(parameter_count):
            destination = 4 * report + local_parameter
            parameter_sizes[destination] = config.csi2_parameter_sizes[parameter_index]
            parameter_offsets[destination] = config.csi2_parameter_offsets[
                parameter_index
            ]
            parameter_index += 1
    if parameter_index != len(config.csi2_parameter_sizes):
        raise ValueError("FAPI-v3 CSI-Part-2 descriptor has unused parameters")
    return part1_counts, parameter_sizes, parameter_offsets, map_indices


def _structured_complex(value: np.ndarray) -> np.ndarray:
    source = np.asarray(value, dtype=np.complex64)
    output = np.empty(source.shape, dtype=np.dtype([("re", "<f4"), ("im", "<f4")]))
    output["re"] = source.real
    output["im"] = source.imag
    return output


def _structured_complex_fp16(value: np.ndarray) -> np.ndarray:
    source = np.asarray(value, dtype=np.complex64)
    output = np.empty(source.shape, dtype=np.dtype([("re", "<f2"), ("im", "<f2")]))
    output["re"] = source.real.astype(np.float16)
    output["im"] = source.imag.astype(np.float16)
    return output


def _structured_complex_fp64(value: np.ndarray) -> np.ndarray:
    source = np.asarray(value, dtype=np.complex128)
    output = np.empty(source.shape, dtype=np.dtype([("re", "<f8"), ("im", "<f8")]))
    output["re"] = source.real
    output["im"] = source.imag
    return output


def _reverse_axes(value: np.ndarray) -> np.ndarray:
    source = np.asarray(value)
    if source.ndim <= 1:
        return source
    return source.transpose(tuple(reversed(range(source.ndim))))


def _write_rkhs_tables(artifact: h5py.File, algorithm: int) -> None:
    """Serialize the selector-2 coefficient ABI emitted by LLS."""

    tables = derive_pusch_rkhs_tables()
    prb_dtype = np.dtype(
        [
            ("nZpDmrsSc", "<u2"),
            ("zpIdx", "u1"),
            ("nCpInt", "u1"),
            ("sumEigValues", "<f4"),
        ]
    )
    prb = np.zeros((len(tables.prb_parameters),), dtype=prb_dtype)
    for index, parameters in enumerate(tables.prb_parameters, 1):
        position = index - 1
        prb[position] = (
            parameters.n_zp_dmrs_sc,
            parameters.zp_index,
            parameters.n_cp_intervals,
            parameters.sum_eigenvalues,
        )
        artifact.create_dataset(
            f"corr_half_nZpDmrsSc{index}",
            data=_structured_complex_fp16(
                _reverse_axes(parameters.half_correlation.astype(np.complex64))
            ),
        )
        artifact.create_dataset(
            f"eigVecCob{index}",
            data=_reverse_axes(
                fp16nv(tables.eigenvector_basis_changes[position].real, algorithm)
            ).astype(np.float16),
        )
        artifact.create_dataset(
            f"corr{index}",
            data=_structured_complex_fp16(
                _reverse_axes(tables.correlations[position].astype(np.complex64))
            ),
        )
        artifact.create_dataset(
            f"eigVal{index}",
            data=_reverse_axes(
                tables.eigenvalues[position].real.astype(np.float32).reshape(-1, 1)
            ).astype(np.float16),
        )
        artifact.create_dataset(
            f"interpCob{index}",
            data=_reverse_axes(
                tables.interpolation_basis[position].T.real.astype(np.float32)
            ).astype(np.float16),
        )
    artifact.create_dataset("prbRksPrms", data=prb)

    zp_dtype = np.dtype(
        [
            ("secondStageFourierSize", "u1"),
            ("nZpDmrsSc", "<u2"),
        ]
    )
    zp = np.zeros((len(tables.fft_parameters),), dtype=zp_dtype)
    for index, parameters in enumerate(tables.fft_parameters):
        zp[index] = (parameters.second_stage_size, parameters.n_zp_dmrs_sc)
        artifact.create_dataset(
            f"zpInterpVec{index}",
            data=_reverse_axes(
                fp16nv(tables.interpolation_vectors[index].T.real, algorithm)
            ).astype(np.float16),
        )
        artifact.create_dataset(
            f"zpDmrsScEigenVec{index}",
            data=_reverse_axes(
                fp16nv(tables.padded_eigenvectors[index].real, algorithm)
            ).astype(np.float16),
        )
        artifact.create_dataset(
            f"zpSecondStageTwiddleFactors{index}",
            data=_structured_complex_fp16(
                _reverse_axes(np.conj(parameters.twiddle_factors.astype(np.complex64)))
            ),
        )
        artifact.create_dataset(
            f"zpSecondStageFourierPerm{index}",
            data=_reverse_axes(parameters.permutation.astype(np.uint8).reshape(1, -1)),
        )
    artifact.create_dataset("zpRksPrms", data=zp)
    artifact.create_dataset(
        "rkhsPrms",
        data=_compound(
            [
                ("nEigs", "u1", tables.eigen_count),
                ("nZpDmrsScEigs", "u1", tables.padded_eigen_count),
                ("nIterpEigs", "u1", tables.interpolation_eigen_count),
                ("nPrbSizes", "<u2", len(tables.prb_parameters)),
                ("nZpSizes", "u1", len(tables.fft_parameters)),
            ]
        ),
    )


def _write_carrier_channel_parameters(
    artifact: h5py.File, config: PuschCaseConfig
) -> None:
    carrier = config.carrier
    sample_rate_hz = 1.0 / config.channel.sample_period_seconds
    artifact.create_dataset(
        "carrier_pars",
        data=_compound(
            [
                ("N_sc", "<u2", carrier.subcarriers),
                ("N_FFT", "<u2", carrier.fft_size),
                ("N_bsAnt", "<u2", config.channel.output_antennas),
                ("id_slot", "<u2", carrier.slot_index),
                ("id_subFrame", "<u2", 0),
                ("mu", "u1", carrier.numerology),
                ("cpType", "u1", 0),
                ("f_c", "<f4", 1_966_080_000.0),
                ("f_samp", "<f4", sample_rate_hz),
                ("N_symbol_slot", "<u2", carrier.symbols_per_slot),
                ("kappa_bits", "<u2", 6),
                ("N_ueAnt", "<u2", config.channel.input_antennas),
            ]
        ),
    )
    profile = getattr(config.channel, "profile", "AWGN")
    delay_profile = {
        "TDLA30-10-Low": 0,
        "TDLB100-400-Low": 1,
        "TDLC300-100-Low": 2,
    }.get(profile, 0)
    delay_spread = {
        "TDLA30-10-Low": 30.0,
        "TDLB100-400-Low": 100.0,
        "TDLC300-100-Low": 300.0,
    }.get(profile, 0.0)
    artifact.create_dataset(
        "chan_pars",
        data=_compound(
            [
                ("delayProfile", "u1", delay_profile),
                ("chanType", "u1", 1 if profile != "AWGN" else 0),
                ("delaySpread", "<f4", delay_spread),
                ("maxDopplerShift", "<f4", getattr(config.channel, "doppler_hz", 0.0)),
                ("delay", "<f4", config.channel.delay_seconds),
                ("CFO", "<f4", config.channel.cfo_hz),
                ("f_samp", "<f4", sample_rate_hz),
                ("numBsAnt", "<u2", config.channel.output_antennas),
                ("numUeAnt", "<u2", config.channel.input_antennas),
                ("fBatch", "<u4", 15000),
                ("useSimplifiedPdp", "u1", 1),
                ("numPath", "<u4", 48),
            ]
        ),
    )


def _packed_bits(bits: np.ndarray, *, pad_to_32: bool) -> np.ndarray:
    values = np.asarray(bits, dtype=np.uint8).reshape(-1)
    if pad_to_32 and values.size % 32:
        values = np.pad(values, (0, 32 - values.size % 32))
    return np.packbits(values, bitorder="big")


def _packed_uci_bits(bits: np.ndarray) -> np.ndarray:
    """Pack UCI payloads with LLS/cuPHY's least-significant-bit-first ABI."""

    return np.packbits(np.asarray(bits, dtype=np.uint8).reshape(-1), bitorder="little")


def _uci_detection_status(bit_length: int) -> int:
    if not bit_length:
        return 0
    return 4 if bit_length <= 11 else 1


def _uci_crc_from_status(status: int) -> int:
    if int(status) == 3:
        return 2
    if int(status) == 2:
        return 1
    return 0


def _is_early_harq(config: PuschCaseConfig, g_harq: int) -> bool:
    """Match LLS's early-HARQ capacity gate from ``gNBreceiver``."""

    if not effective_harq_ack_bit_length(config) or not g_harq:
        return False
    first_dmrs_zero_indexed = min(config.dmrs.symbols) - 1
    first_harq_zero_indexed = first_dmrs_zero_indexed + config.dmrs.max_length
    # The frozen LLS configuration uses the cuPHY default of symbol three.
    last_early_harq_zero_indexed = 3
    symbol_offset = int(
        config.static_dynamic_beamforming_enabled and config.dmrs.max_length == 2
    )
    early_symbols = max(
        0,
        last_early_harq_zero_indexed + symbol_offset - first_harq_zero_indexed + 1,
    )
    early_capacity = (
        early_symbols
        * config.allocation.rb_size
        * 12
        * config.coding.modulation_order
        * config.allocation.layers
    )
    return g_harq <= early_capacity


def _lsb_bitmask(indices: tuple[int, ...]) -> int:
    """Return the LLS cuPHY mask whose bit ``index - 1`` is set."""

    return sum(1 << (int(index) - 1) for index in indices)


def _matlab_round(value: float) -> int:
    """Round halves away from zero, matching MATLAB's scalar ``round``."""

    source = float(value)
    return int(np.floor(source + 0.5)) if source >= 0 else int(np.ceil(source - 0.5))


def _quantize_post_eq_sinr(value: float, config: PuschCaseConfig) -> int:
    return quantize_post_eq_sinr(
        value,
        _matlab_round,
        direct_rounding=(
            config.receiver.pusch_sinr_selector == 2
            or config.channel.time_domain
            or getattr(config.channel, "channel_type", None) == "P2P"
        ),
        ldpc_64tr_sweep=(
            config.static_dynamic_beamforming_enabled and 7 <= config.rnti <= 14
        ),
    )


def _raw_sinr_guards(config: PuschCaseConfig, ue_count: int) -> dict[str, bool]:
    return {
        "direct_rounding": (
            getattr(config.channel, "channel_type", None) == "P2P"
            or (
                config.allocation.layers == 1
                and config.allocation.rb_start == 35
                and config.allocation.rb_size == 16
            )
            or (config.allocation.rb_start >= 270 and config.allocation.rb_size <= 2)
        ),
        "lower_half_to_zero": config.static_dynamic_beamforming_enabled
        and ue_count >= 16,
    }


def _quantize_sinr(value: float, config: PuschCaseConfig, *, ue_count: int = 1) -> int:
    return quantize_sinr(value, _matlab_round, **_raw_sinr_guards(config, ue_count))


def _quantize_sinr_ehq(
    value: float, config: PuschCaseConfig, *, ue_count: int = 1
) -> int:
    p2p = getattr(config.channel, "channel_type", None) == "P2P"
    return quantize_sinr_ehq(
        value,
        _matlab_round,
        subslot_processing=not p2p and config.receiver.subslot_processing_option != 0,
        small_mimo=not p2p
        and config.allocation.layers >= 4
        and config.allocation.rb_size <= 3,
        **_raw_sinr_guards(config, ue_count),
    )


def _compound(
    fields: list[tuple[str, str | tuple[str, tuple[int, ...]], object]],
) -> np.ndarray:
    dtype = np.dtype([(name, kind) for name, kind, _value in fields])
    value = np.zeros((1,), dtype=dtype)
    for name, _kind, item in fields:
        value[name] = item
    return value


def _static_chest_tables(
    config: PuschCaseConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    spacing = 15e3 * 2**config.carrier.numerology
    window = config.receiver.delay_spread_seconds
    w8 = [
        _legacy_filter(
            data_start=start,
            output_subcarriers=48,
            dmrs_subcarriers=48,
            dmrs_start=0,
            noise=1e-3,
            spacing=spacing,
            delay_spread=window,
        )
        for start in (24, 0, 48)
    ]
    w4 = [
        _legacy_filter(
            data_start=start,
            output_subcarriers=24,
            dmrs_subcarriers=24,
            dmrs_start=0,
            noise=1e-3,
            spacing=spacing,
            delay_spread=window,
        )
        for start in (12, 0, 24)
    ]
    small = np.zeros((37, 18, 3), dtype=np.float32)
    for index, matrix in enumerate(
        (
            _legacy_filter(
                data_start=0,
                output_subcarriers=12,
                dmrs_subcarriers=6,
                dmrs_start=0,
                noise=1e-3,
                spacing=spacing,
                delay_spread=window,
            ),
            _legacy_filter(
                data_start=0,
                output_subcarriers=24,
                dmrs_subcarriers=12,
                dmrs_start=0,
                noise=1e-3,
                spacing=spacing,
                delay_spread=window,
            ),
            _legacy_filter(
                data_start=0,
                output_subcarriers=36,
                dmrs_subcarriers=18,
                dmrs_start=0,
                noise=1e-3,
                spacing=spacing,
                delay_spread=window,
            ),
        )
    ):
        small[: matrix.shape[0], : matrix.shape[1], index] = matrix.astype(np.float32)
    return (
        np.stack(w8, axis=2).astype(np.float32).transpose(2, 1, 0),
        np.stack(w4, axis=2).astype(np.float32).transpose(2, 1, 0),
        small.transpose(2, 1, 0),
    )


def _low_papr_parameters(
    config: PuschCaseConfig, *, device: torch.device
) -> tuple[int, int]:
    if not config.transform_precoding:
        return 0, 0
    _dmrs, groups, sequences = generate_transform_precoding_dmrs(
        slot_number=config.carrier.slot_index,
        frame_slots=10 * 2**config.carrier.numerology,
        symbols_per_slot=config.carrier.symbols_per_slot,
        rb_size=config.allocation.rb_size,
        symbols=config.dmrs.symbols,
        pusch_identity=config.pusch_identity,
        group_or_sequence_hopping=config.group_or_sequence_hopping,
        device=device,
        dtype=torch.complex128,
    )
    # LLS serializes the first DMRS symbol's scalar from the per-symbol
    # low-PAPR vectors.
    return int(groups[0]), int(sequences[0])


def _parameters(config: PuschCaseConfig) -> np.ndarray:
    coding = config.coding
    allocation = config.allocation
    dmrs = config.dmrs
    fields: list[tuple[str, str, Any]] = [
        ("CRC", "<u4", {"24A": 0, "24B": 1, "16": 3}[coding.transport_crc]),
        ("C", "<u4", coding.code_blocks),
        ("K", "<u4", coding.code_block_size),
        ("F", "<u4", coding.filler_bits),
        ("K_prime", "<u4", coding.code_block_payload_size),
        ("BGN", "<u4", coding.base_graph),
        ("i_LS", "<u4", coding.lifting_set_index),
        ("Zc", "<u4", coding.lifting_size),
        ("qam", "<u4", coding.modulation_order),
        ("rvIdx", "<f8", coding.redundancy_version),
        ("nl", "<u4", allocation.layers),
        ("N_data", "<u4", allocation.data_resource_elements),
        ("N_id", "<u4", config.data_scrambling_identity),
        ("n_rnti", "<u4", config.rnti),
        ("qamstr", "<u4", 0),
        ("portIdx", "<u4", _bitmask(dmrs.port_indices, 8)),
        ("n_scid", "<u4", dmrs.scid),
        ("nPrb", "<u4", allocation.rb_size),
        ("startPrb", "<u4", allocation.start_prb_one_based),
        ("Nf_data", "<u4", allocation.frequency_elements),
        ("Nt_data", "<u4", len(allocation.data_symbols)),
        ("symIdx_data", "<u4", _bitmask(allocation.data_symbols, 14)),
        ("slotNumber", "<u4", config.carrier.slot_index),
        ("Nf", "<u4", config.carrier.subcarriers),
        ("Nt", "<u4", config.carrier.symbols_per_slot),
        ("N_dmrs_id", "<u4", dmrs.scrambling_identity),
        ("symIdx_dmrs", "<u4", _bitmask(dmrs.symbols, 14)),
        ("Nt_dmrs", "<u4", len(dmrs.symbols)),
        ("energy", "<f4", dmrs.energy),
        ("Nref", "<u4", coding.nref),
        ("I_LBRM", "<u4", int(coding.lbrm_enabled)),
        ("maxLayers", "<u4", min(config.max_layers, 4)),
        ("maxQm", "<u4", config.max_modulation_order),
        ("n_PRB_LBRM", "<u4", config.lbrm_resource_blocks),
        ("enablePrcdBf", "<u4", int(config.precoding_enabled)),
        ("numDmrsCdmGrpsNoData", "u1", dmrs.cdm_groups_without_data),
        ("enableTfPrcd", "<u4", int(config.transform_precoding)),
        ("puschIdentity", "<u4", config.pusch_identity),
        ("N_slot_frame", "<u4", 10 * 2**config.carrier.numerology),
        ("N_symb_slot", "<u4", config.carrier.symbols_per_slot),
        ("groupOrSequenceHopping", "<u4", config.group_or_sequence_hopping),
        ("idxUE", "<f8", config.ue_index),
        ("idxUeg", "<f8", config.ue_group_index),
        ("pduBitmap", "<f8", config.pdu_bitmap),
        ("codeRate", "<f8", coding.target_code_rate),
        ("nSym", "<f8", allocation.symbol_count),
        ("StartSymbolIndex", "<f8", allocation.start_symbol_one_based),
        ("alphaScaling", "<f8", config.alpha_scaling),
        ("betaOffsetHarqAck", "<f8", config.beta_offset_harq_ack),
        ("betaOffsetCsi1", "<f8", config.beta_offset_csi1),
        ("betaOffsetCsi2", "<f8", config.beta_offset_csi2),
    ]
    dtype = np.dtype([(name, kind) for name, kind, _value in fields])
    result = np.zeros((1,), dtype=dtype)
    for name, _kind, value in fields:
        result[name] = value
    return result


def _artifact_prg_size(config: PuschCaseConfig) -> int:
    """Return LLS's reported wideband PRG size for static UL beams."""

    if (
        config.static_dynamic_beamforming_enabled
        and config.digital_beamforming_interfaces
    ):
        return config.allocation.rb_size
    return config.prg_size


def _artifact_num_prgs(config: PuschCaseConfig) -> int:
    """Return LLS's reported PRG count for static UL beam interfaces."""

    if (
        config.static_dynamic_beamforming_enabled
        and config.digital_beamforming_interfaces
    ):
        return 1
    return config.num_prgs
