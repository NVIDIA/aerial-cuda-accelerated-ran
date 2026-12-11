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

"""PUSCH SCF FAPI artifact serialization."""

from __future__ import annotations

from dataclasses import dataclass as _dataclass
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import torch
from numpy.typing import NDArray

from aerial_lls.artifacts.serialization.hdf5_write_nv import (
    create_h5_file,
    prepare_artifact_path,
)
from aerial_lls.channel.awgn import reshape_fortran
from aerial_lls.fronthaul.compression import fp16nv, oran_compress, oran_fixed_point
from aerial_lls.pusch.artifact_projection import project_pusch_receiver_artifacts
from aerial_lls.pusch.config import PuschCaseConfig
from aerial_lls.pusch.uci import (
    calculate_uci_segment_lengths,
    effective_harq_ack_bit_length,
)
from aerial_lls.pusch.workflow import PuschCaseResult
from aerial_lls.runtime import ThreefryStream

from .pusch_host import (
    ArtifactCache as _ArtifactCache,
)
from .pusch_host import (
    host_snapshot as _host_snapshot,
)
from .pusch_host import (
    oran_projection as _oran_projection,
)
from .pusch_schema import (
    _artifact_num_prgs,
    _artifact_prg_size,
    _compound,
    _is_early_harq,
    _low_papr_parameters,
    _lsb_bitmask,
    _matlab_round,
    _packed_bits,
    _packed_uci_bits,
    _padded_fapi_v3_csi2_fields,
    _quantize_post_eq_sinr,
    _quantize_sinr,
    _quantize_sinr_ehq,
    _receiver_uci_output,
    _rx_measurements,
    _structured_complex_fp16,
    _uci_crc_from_status,
)
from .pusch_schema import (
    _structured_complex as _structured_complex,
)


@_dataclass(frozen=True, slots=True, eq=False)
class _PuschFapiUciProjection:
    """Host UCI state; statuses are ordered HARQ, CSI-Part1, CSI-Part2."""

    present: bool
    effective_harq_bit_length: int
    statuses: tuple[int, int, int]
    early_harq: bool
    early_harq_status: int
    packed_csi1: NDArray[np.generic]
    packed_csi2: NDArray[np.generic]
    packed_harq: NDArray[np.generic]


def _project_pusch_fapi_uci(
    config: PuschCaseConfig,
    result: PuschCaseResult,
    early_harq_enabled: bool,
    uci_present: bool,
) -> _PuschFapiUciProjection:
    """Resolve UCI statuses and pack its host payloads in their original order."""
    effective_harq_bits = effective_harq_ack_bit_length(config)
    uci_output = _receiver_uci_output(config, result)
    decoded_payloads = uci_output["payloads"]
    uci_statuses = uci_output["statuses"]
    assert isinstance(decoded_payloads, tuple)
    assert isinstance(uci_statuses, tuple)
    decoded_harq, decoded_csi1, decoded_csi2 = decoded_payloads
    g_harq, _g_harq_reserved, _g_csi1, _g_csi2, _g_ulsch = (
        calculate_uci_segment_lengths(config)
    )
    early_harq = early_harq_enabled and _is_early_harq(config, g_harq)
    early_harq_status = uci_statuses[0] if early_harq else 0
    packed_csi1 = (
        _packed_uci_bits(decoded_csi1).reshape(1, -1)
        if config.csi_part1_bit_length
        else np.zeros((1, 0), dtype="u1")
    )
    packed_csi2 = (
        _packed_uci_bits(decoded_csi2).reshape(1, -1)
        if config.csi_part2_bit_length
        else np.zeros((1, 0), dtype="u1")
    )
    packed_harq = (
        _packed_uci_bits(decoded_harq).reshape(1, -1)
        if effective_harq_bits
        else np.zeros((1, 0), dtype="u1")
    )
    return _PuschFapiUciProjection(
        present=uci_present,
        effective_harq_bit_length=effective_harq_bits,
        statuses=uci_statuses,
        early_harq=early_harq,
        early_harq_status=early_harq_status,
        packed_csi1=packed_csi1,
        packed_csi2=packed_csi2,
        packed_harq=packed_harq,
    )


def _quantize_pusch_fapi_indication_fields(
    config: PuschCaseConfig,
    measurements: dict[str, NDArray[np.generic]],
    timing_microseconds: float,
    ue_count: int,
) -> dict[str, int]:
    """Select final tracking measurements and encode their FAPI indication fields."""
    regular_sinr = measurements["sinr"][-1, 0]
    regular_rsrp = measurements["rsrp"][-1, 0]
    regular_noise = measurements["noise"][0, -1]
    # Preserve LLS/saveTV_FAPI's PUSCH indication ABI. PUSCH test cases
    # currently use mu=1, which the reference writer intentionally hard-codes.
    timing_advance = _matlab_round(
        timing_microseconds * 1e-6 / (16 * 64 * (1 / (480e3 * 4096)) / (2**1))
    )
    timing_advance_nano = min(
        16800, max(-16800, _matlab_round(1000 * timing_microseconds))
    )
    indication_values = {
        "ul_cqi": (
            0 if np.isneginf(regular_sinr) else 2 * _matlab_round(regular_sinr + 64)
        ),
        "ul_cqi_post": 2 * _matlab_round(measurements["post_sinr"][-1, 0] + 64),
        "timing_advance": (timing_advance + 31) & 0xFFFFFFFF,
        "timing_nano": timing_advance_nano,
        "rssi": 10
        * _matlab_round(
            min(
                0.0,
                max(
                    -128.0,
                    measurements["rssi"][0, 0] - config.ul_gain_calibration,
                ),
            )
            + 128
        ),
        "rssi_ehq": 10
        * _matlab_round(
            min(
                0.0,
                max(
                    -128.0,
                    measurements["rssi_ehq"][0, 0] - config.ul_gain_calibration,
                ),
            )
            + 128
        ),
        "rsrp": (
            0
            if np.isneginf(regular_rsrp)
            else 10 * _matlab_round(regular_rsrp - config.ul_gain_calibration + 140)
        ),
        "rsrp_ehq": (
            0
            if np.isneginf(measurements["rsrp_ehq"][0, 0])
            else 10
            * _matlab_round(
                measurements["rsrp_ehq"][0, 0] - config.ul_gain_calibration + 140
            )
        ),
        "sinr": _quantize_sinr(regular_sinr, config, ue_count=ue_count),
        "sinr_ehq": _quantize_sinr_ehq(
            measurements["sinr_ehq"][0, 0], config, ue_count=ue_count
        ),
        "post_sinr": _quantize_post_eq_sinr(measurements["post_sinr"][-1, 0], config),
        "noise": min(
            1520,
            max(
                0,
                _matlab_round((regular_noise + 152 - config.ul_gain_calibration) * 10),
            ),
        ),
        "post_noise": min(
            1520,
            max(
                0,
                _matlab_round(
                    (
                        measurements["post_noise"][-1, 0]
                        + 152
                        - config.ul_gain_calibration
                    )
                    * 10
                ),
            ),
        ),
    }
    return indication_values


def _pusch_fapi_csi2_parameters(
    config: PuschCaseConfig,
):
    """Project the complete CSI2 FAPI fields in their authored order."""
    legacy_csi2 = bool(config.pdu_bitmap & (1 << 5) and config.csi_part2_flag)
    csi2_part1_counts = [0] * 16
    csi2_parameter_sizes = [0] * 64
    csi2_parameter_offsets = [0] * 64
    csi2_map_indices = [0] * 16
    if config.csi2_fapi_v3_enabled:
        (
            csi2_part1_counts,
            csi2_parameter_sizes,
            csi2_parameter_offsets,
            csi2_map_indices,
        ) = _padded_fapi_v3_csi2_fields(config)
    elif legacy_csi2:
        csi2_part1_counts[0] = 1
        csi2_parameter_sizes[0] = config.rank_bit_size
        csi2_parameter_offsets[0] = config.rank_bit_offset
    return [
        (
            "nCsi2Reports",
            "<u4",
            (
                config.csi2_report_count
                if config.csi2_fapi_v3_enabled
                else 1
                if legacy_csi2
                else 0
            ),
        ),
        ("calcCsi2Size_csi2MapIdx", ("<u4", (16,)), csi2_map_indices),
        ("calcCsi2Size_nPart1Prms", ("<u4", (16,)), csi2_part1_counts),
        ("calcCsi2Size_prmOffsets", ("<u4", (64,)), csi2_parameter_offsets),
        ("calcCsi2Size_prmSizes", ("<u4", (64,)), csi2_parameter_sizes),
        ("flagCsiPart2", "<u4", config.csi_part2_flag),
        ("rankBitOffset", "<u4", config.rank_bit_offset),
        ("rankBitSize", "<u4", config.rank_bit_size),
    ]


def _override_pusch_fapi_pdu_fields(
    config: PuschCaseConfig,
    pdu_fields: list[tuple[str, str | tuple[str, tuple[int, ...]], object]],
) -> list[tuple[str, str | tuple[str, tuple[int, ...]], object]]:
    """Copy and apply CSI2-length/negative-PDU overrides in field order."""
    pdu_fields = list(pdu_fields)
    invalid_overrides = dict(config.artifact_profile.pusch_invalid_fapi_overrides)
    if config.csi_part2_bit_length or "csiPart2BitLength" in invalid_overrides:
        pdu_fields.insert(
            next(
                index
                for index, field in enumerate(pdu_fields)
                if field[0] == "DTXthreshold"
            ),
            (
                "csiPart2BitLength",
                "<u4",
                (
                    config.forced_csi2_bit_length
                    if config.forced_csi2_bit_length
                    else 256 * config.rank_bit_size + config.rank_bit_offset
                ),
            ),
        )
    # MATLAB applies negative-TV PDU overrides after formatU32Struct, so the
    # overwritten members keep MATLAB's default double class.
    if invalid_overrides:
        pdu_fields = [
            (name, "<f8", invalid_overrides[name])
            if name in invalid_overrides
            else (name, dtype, value)
            for name, dtype, value in pdu_fields
        ]
    return pdu_fields


def _write_pusch_fapi_precoding_matrices(
    artifact: h5py.File,
) -> None:
    """Write the 15 MATLAB-aligned precoding matrices in their original order."""
    pm_dimensions = [
        (1, 2),
        (1, 2),
        (1, 4),
        (1, 4),
        (2, 2),
        (2, 2),
        (2, 4),
        (2, 4),
        (3, 4),
        (3, 4),
        (4, 4),
        (4, 4),
        (1, 2),
        (4, 4),
        (1, 4),
    ]
    pm_real = [
        [0.70703125, 0],
        [0.70703125, 0],
        [0.5, 0, -0.5, 0],
        [0.5, 0, 0, -0.5],
        [0.5, 0.5, 0.5, -0.5],
        [0.5, 0, 0.5, 0],
        [0.353515625, 0, 0.353515625, 0, 0.353515625, 0, -0.353515625, 0],
        [0.353515625, 0, 0, 0.353515625, 0.353515625, 0, 0, -0.353515625],
        [
            0.28857421875,
            -0.28857421875,
            0.28857421875,
            -0.28857421875,
            0.28857421875,
            0.28857421875,
            0.28857421875,
            0.28857421875,
            0.28857421875,
            -0.28857421875,
            -0.28857421875,
            0.28857421875,
        ],
        [
            0.28857421875,
            -0.28857421875,
            0,
            0,
            0.28857421875,
            0.28857421875,
            0,
            0,
            0.28857421875,
            -0.28857421875,
            0,
            0,
        ],
        [
            0.25,
            0.25,
            0.25,
            0.25,
            0.25,
            -0.25,
            0.25,
            -0.25,
            0.25,
            0.25,
            -0.25,
            -0.25,
            0.25,
            -0.25,
            -0.25,
            0.25,
        ],
        [0.25, 0.25, 0, 0, 0.25, -0.25, 0, 0, 0.25, 0.25, 0, 0, 0.25, -0.25, 0, 0],
        [1, 1],
        [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
        [1, 0, 1, 0],
    ]
    pm_imag = [
        [0, 0.70703125],
        [0, -0.70703125],
        [0, 0.5, 0, -0.5],
        [0, 0.5, 0.5, 0],
        [0, 0, 0, 0],
        [0, 0.5, 0, -0.5],
        [0, -0.353515625, 0, -0.353515625, 0, -0.353515625, 0, 0.353515625],
        [0, -0.353515625, 0.353515625, 0, 0, -0.353515625, -0.353515625, 0],
        [0] * 12,
        [
            0,
            0,
            0.28857421875,
            -0.28857421875,
            0,
            0,
            0.28857421875,
            0.28857421875,
            0,
            0,
            -0.28857421875,
            0.28857421875,
        ],
        [0] * 16,
        [0, 0, 0.25, 0.25, 0, 0, 0.25, -0.25, 0, 0, -0.25, -0.25, 0, 0, -0.25, 0.25],
        [0, 0],
        [0] * 16,
        [0] * 4,
    ]
    for index, ((layers, ports), real, imag) in enumerate(
        zip(pm_dimensions, pm_real, pm_imag, strict=True), start=1
    ):
        artifact.create_dataset(
            f"PM{index}_dim",
            data=_compound([("nLayers", "<u4", layers), ("nPorts", "<u4", ports)]),
        )
        artifact.create_dataset(
            f"PM{index}_coef_real", data=np.asarray([real], dtype="<f2")
        )
        artifact.create_dataset(
            f"PM{index}_coef_imag", data=np.asarray([imag], dtype="<f2")
        )


def _write_pusch_fapi_csi2_maps(
    artifact: h5py.File,
) -> None:
    """Write the four variable-length CSI-Part2 parameter maps."""
    vlen_u1 = h5py.vlen_dtype(np.dtype("u1"))
    vlen_u2 = h5py.vlen_dtype(np.dtype("<u2"))
    csi_dtype = np.dtype(
        [
            ("numPart1Params", "u1"),
            ("sizesPart1Params", vlen_u1),
            ("mapBitWidth", "u1"),
            ("map", vlen_u2),
        ]
    )
    csi_maps = np.empty((4,), dtype=csi_dtype)
    csi_values = [
        (1, [2], 2, [5, 5, 4, 4]),
        (2, [1, 2], 3, [4, 8, 10, 5, 2, 11, 20, 8]),
        (1, [2], 2, [8, 8, 3, 3]),
        (1, [2], 2, [5, 7, 8, 11]),
    ]
    for index, (count, sizes_value, width, map_value) in enumerate(csi_values):
        csi_maps[index] = (
            count,
            np.asarray(sizes_value, dtype="u1"),
            width,
            np.asarray(map_value, dtype="<u2"),
        )
    artifact.create_dataset("csi2MapPrms", data=csi_maps)


def _write_pusch_fapi_indications(
    artifact: h5py.File,
    config: PuschCaseConfig,
    data_present: bool,
    tb_error: int,
    indication_values: dict[str, int],
    uci: _PuschFapiUciProjection,
) -> None:
    """Write CRC/UCI indications, packed payloads and the early-HARQ timeline."""
    indication_fields: list[tuple[str, str | tuple[str, tuple[int, ...]], object]] = [
        ("idxPdu", "<u4", 1),
        ("type", "<u4", 18 if data_present else 15),
    ]
    if data_present:
        indication_fields.extend(
            [
                ("TbCrcStatus", "<u4", tb_error),
                ("NumCb", "<u4", config.coding.code_blocks),
            ]
        )
    indication_fields.extend(
        [
            ("UL_CQI", "<u4", indication_values["ul_cqi"]),
            ("UL_CQI_POSTEQ", "<u4", indication_values["ul_cqi_post"]),
            ("TimingAdvance", "<u4", indication_values["timing_advance"]),
            ("TimingAdvanceNano", "<i2", indication_values["timing_nano"]),
            ("RSSI", "<u4", indication_values["rssi"]),
            ("RSSI_ehq", "<u4", indication_values["rssi_ehq"]),
            ("RSRP", "<u4", indication_values["rsrp"]),
            ("RSRP_ehq", "<u4", indication_values["rsrp_ehq"]),
            ("sinrdB", "<i2", indication_values["sinr"]),
            ("sinrdB_ehq", "<i2", indication_values["sinr_ehq"]),
            ("postEqSinrdB", "<i2", indication_values["post_sinr"]),
            ("noiseVardB", "<i2", indication_values["noise"]),
            ("postEqNoiseVardB", "<i2", indication_values["post_noise"]),
        ]
    )
    if not data_present:
        indication_fields.extend(
            [
                ("HarqBitLen", "<u4", uci.effective_harq_bit_length),
                ("CsiPart1BitLen", "<u4", config.csi_part1_bit_length),
                ("CsiPart2BitLen", "<u4", config.csi_part2_bit_length),
                ("HarqCrc", "<u4", _uci_crc_from_status(uci.statuses[0])),
                (
                    "HarqCrc_earlyHarq",
                    "<u4",
                    _uci_crc_from_status(uci.early_harq_status),
                ),
                ("CsiPart1Crc", "<u4", _uci_crc_from_status(uci.statuses[1])),
                ("CsiPart2Crc", "<u4", _uci_crc_from_status(uci.statuses[2])),
                ("harqDetStatus", "<u4", uci.statuses[0]),
                ("harqDetStatus_earlyHarq", "<u4", uci.early_harq_status),
                ("csi1DetStatus", "<u4", uci.statuses[1]),
                ("csi2DetStatus", "<u4", uci.statuses[2]),
                ("isEarlyHarq", "<u4", int(uci.early_harq)),
            ]
        )
    artifact.create_dataset("IND1", data=_compound(indication_fields))
    artifact.create_dataset("PDU1_csi1Uci", data=uci.packed_csi1)
    artifact.create_dataset("PDU1_csi2Uci", data=uci.packed_csi2)
    artifact.create_dataset("PDU1_harqUci", data=uci.packed_harq)
    artifact.create_dataset(
        "PDU1_harqUci_earlyHarq",
        data=uci.packed_harq if uci.early_harq else np.zeros((1, 0), dtype="u1"),
    )
    if uci.early_harq:
        artifact.create_dataset(
            "Timeline_1",
            data=_compound(
                [
                    ("pduType", "<f8", 8),
                    ("Tchan_start_offset", "<f8", 1000),
                    ("Tchan_duration", "<f8", 2000),
                ]
            ),
        )
    if uci.present and not data_present:
        artifact.create_dataset("IND1_CsiPart1Payload", data=uci.packed_csi1)
        artifact.create_dataset("IND1_CsiPart2Payload", data=uci.packed_csi2)
        artifact.create_dataset("IND1_HarqPayload", data=uci.packed_harq)
        if uci.early_harq:
            artifact.create_dataset("IND1_HarqPayload_earlyHarq", data=uci.packed_harq)
    if uci.present and data_present:
        artifact.create_dataset(
            "IND2",
            data=_compound(
                [
                    ("idxPdu", "<u4", 1),
                    ("type", "<u4", 15),
                    ("UL_CQI", "<u4", indication_values["ul_cqi"]),
                    ("UL_CQI_POSTEQ", "<u4", indication_values["ul_cqi_post"]),
                    ("TimingAdvance", "<u4", indication_values["timing_advance"]),
                    ("TimingAdvanceNano", "<i2", indication_values["timing_nano"]),
                    ("RSSI", "<u4", indication_values["rssi"]),
                    ("RSSI_ehq", "<u4", indication_values["rssi_ehq"]),
                    ("RSRP", "<u4", indication_values["rsrp"]),
                    ("RSRP_ehq", "<u4", indication_values["rsrp_ehq"]),
                    ("sinrdB", "<i2", indication_values["sinr"]),
                    ("sinrdB_ehq", "<i2", indication_values["sinr_ehq"]),
                    ("postEqSinrdB", "<i2", indication_values["post_sinr"]),
                    ("noiseVardB", "<i2", indication_values["noise"]),
                    ("postEqNoiseVardB", "<i2", indication_values["post_noise"]),
                    ("HarqBitLen", "<u4", config.harq_ack_bit_length),
                    ("CsiPart1BitLen", "<u4", config.csi_part1_bit_length),
                    ("CsiPart2BitLen", "<u4", config.csi_part2_bit_length),
                    ("HarqCrc", "<u4", _uci_crc_from_status(uci.statuses[0])),
                    (
                        "HarqCrc_earlyHarq",
                        "<u4",
                        _uci_crc_from_status(uci.early_harq_status),
                    ),
                    ("CsiPart1Crc", "<u4", _uci_crc_from_status(uci.statuses[1])),
                    ("CsiPart2Crc", "<u4", _uci_crc_from_status(uci.statuses[2])),
                    ("harqDetStatus", "<u4", uci.statuses[0]),
                    ("harqDetStatus_earlyHarq", "<u4", uci.early_harq_status),
                    ("csi1DetStatus", "<u4", uci.statuses[1]),
                    ("csi2DetStatus", "<u4", uci.statuses[2]),
                    ("isEarlyHarq", "<u4", int(uci.early_harq)),
                ]
            ),
        )
        artifact.create_dataset("IND2_CsiPart1Payload", data=uci.packed_csi1)
        artifact.create_dataset("IND2_CsiPart2Payload", data=uci.packed_csi2)
        artifact.create_dataset("IND2_HarqPayload", data=uci.packed_harq)
        if uci.early_harq:
            artifact.create_dataset("IND2_HarqPayload_earlyHarq", data=uci.packed_harq)


def _write_pusch_fapi_prach_grids(
    artifact: h5py.File,
    config: PuschCaseConfig,
    include_prach: bool,
    prach_h5: NDArray[np.generic],
    prach_compressed: list[NDArray[np.generic]],
    prach: NDArray[np.generic],
) -> None:
    """Write requested PRACH grids with the original half/BFP/fixed-point layouts."""
    if include_prach:
        prach_fp16 = fp16nv(prach_h5.real, config.channel.fp16_algorithm) + 1j * fp16nv(
            prach_h5.imag, config.channel.fp16_algorithm
        )
        artifact.create_dataset(
            "X_tf_prach_1_fp16",
            data=_structured_complex_fp16(prach_fp16),
        )
        artifact.create_dataset(
            "X_tf_prach_1_cSamples_bfp14",
            data=prach_compressed[0].T,
        )
        artifact.create_dataset(
            "X_tf_prach_1_cSamples_bfp9",
            data=prach_compressed[1].T,
        )
        artifact.create_dataset("X_tf_prach_1_fx", data=oran_fixed_point(prach))


def _pusch_fapi_transmission_fields(
    config: PuschCaseConfig,
    data_present: bool,
) -> list[tuple[str, str, object]]:
    """Build ordered PDU identity, coding, DMRS and resource-allocation fields."""
    return [
        ("type", "<u4", 8),
        (
            "pduBitmap",
            "<u4"
            if config.artifact_profile.pusch_pdu_bitmap_override is None
            else "<f8",
            (
                config.artifact_profile.pusch_pdu_bitmap_override
                if config.artifact_profile.pusch_pdu_bitmap_override is not None
                else config.pdu_bitmap
            ),
        ),
        ("RNTI", "<u4", config.rnti),
        ("pduIndex", "<u4", 0),
        ("BWPSize", "<u4", config.allocation.bwp_size),
        ("BWPStart", "<u4", config.allocation.bwp_start),
        ("SubcarrierSpacing", "<u4", config.carrier.numerology),
        ("CyclicPrefix", "<u4", 0),
        ("NrOfCodewords", "<u4", 1),
        ("targetCodeRate", "<u4", int(config.coding.target_code_rate * 10)),
        ("qamModOrder", "<u4", config.coding.modulation_order),
        ("mcsIndex", "<u4", config.coding.mcs_index),
        ("mcsTable", "<u4", config.coding.mcs_table),
        ("TransformPrecoding", "<u4", int(not config.transform_precoding)),
        (
            "TBSize",
            "<u4",
            config.coding.transport_block_size // 8 if data_present else 0,
        ),
        ("dataScramblingId", "<u4", config.data_scrambling_identity),
        ("nrOfLayers", "<u4", config.allocation.layers),
        ("DmrsSymbPos", "<u4", _lsb_bitmask(config.dmrs.symbols)),
        ("DmrsMappingType", "<u4", config.dmrs.mapping_type),
        ("dmrsConfigType", "<u4", config.dmrs.configuration_type),
        ("DmrsScramblingId", "<u4", config.dmrs.scrambling_identity),
        ("puschIdentity", "<u4", config.pusch_identity),
        ("groupOrSequenceHopping", "<u4", config.group_or_sequence_hopping),
        ("SCID", "<u4", config.dmrs.scid),
        ("numDmrsCdmGrpsNoData", "<u4", config.dmrs.cdm_groups_without_data),
        (
            "dmrsPorts",
            "<u4",
            sum(1 << (int(port) - 1) for port in config.dmrs.port_indices),
        ),
        ("resourceAlloc", "<u4", 1),
        ("rbStart", "<u4", config.allocation.rb_start),
        ("rbSize", "<u4", config.allocation.rb_size),
        ("VRBtoPRBMapping", "<u4", 0),
        ("FrequencyHopping", "<u4", 0),
        ("txDirectCurrentLocation", "<u4", 0),
        ("uplinkFrequencyShift7p5khz", "<u4", 0),
        ("StartSymbolIndex", "<u4", config.allocation.start_symbol_one_based - 1),
        ("NrOfSymbols", "<u4", config.allocation.symbol_count),
        # FAPI carries the dynamic-beamforming selector, while the UE
        # cuPHY PM_W table above owns classic codebook precoding.
        ("prcdBf", "<u4", 0),
        ("rvIndex", "<u4", config.coding.redundancy_version),
    ]


def _write_pusch_fapi_static_beam_table(
    artifact: h5py.File,
    config: PuschCaseConfig,
    result: PuschCaseResult,
) -> None:
    """Write the static beam table using the original local Threefry draw sequence."""
    if config.static_dynamic_beamforming_enabled:
        n_beams = 1024
        n_interfaces = config.carrier.srs_receive_antennas
        stream = ThreefryStream(
            config.channel.rng_seed, device=result.raw_receive_grid.device
        )
        stream.offset.copy_(result.rng_final_offset)
        count = n_beams * n_interfaces
        real = reshape_fortran(stream.randn(count), (n_beams, n_interfaces))
        imag = reshape_fortran(stream.randn(count), (n_beams, n_interfaces))
        coefficients = (2.0**-0.5) * torch.complex(real, imag)
        coefficients_h5 = coefficients.detach().cpu().numpy().T
        artifact.create_dataset(
            "num_static_beamIdx",
            data=np.asarray([[n_beams]], dtype="<f8"),
        )
        artifact.create_dataset(
            "num_TRX_beamforming",
            data=np.asarray([[n_interfaces]], dtype="<f8"),
        )
        artifact.create_dataset("DBT_real", data=coefficients_h5.real.astype("<f2"))
        artifact.create_dataset("DBT_imag", data=coefficients_h5.imag.astype("<f2"))


def write_pusch_fapi_core(
    destination: Path | str,
    config: PuschCaseConfig,
    result: PuschCaseResult,
    *,
    new_data_indicator: int = 1,
    harq_process_id: int = 0,
    include_prach: bool = True,
    ue_count: int = 1,
    _artifact_cache: _ArtifactCache | None = None,
    _include_slot_shared: bool = True,
    early_harq_enabled: bool = True,
) -> Path:
    """Write PUSCH FAPI data in saveTV_FAPI.m section order."""

    path = prepare_artifact_path(destination)
    config = replace(
        config,
        csi_part2_bit_length=(result.receiver.effective_csi_part2_bit_length),
    )
    # gNBreceiver replaces each FAPI PDU payload with the detected transport
    # block before saveTV_FAPI. Failed CRC cases must therefore expose the
    # actual decoder output rather than the transmitted payload.
    payload = result.receiver.decoded_transport_block.detach().cpu().numpy()
    artifact_grid = (
        result.physical_receive_grid
        if result.physical_receive_grid is not None
        else result.receiver.receive_grid
    )
    artifact_grid_host = _host_snapshot(artifact_grid, _artifact_cache)
    receive = artifact_grid_host.transpose(2, 1, 0)
    if receive.shape[0] == 1:
        receive = receive.squeeze(0)
    receive_internal = artifact_grid_host
    # MATLAB applies the terminal fp16nv projection to the post-BFP grid in
    # gNBreceiver before handing X_tf to saveTV_FAPI.  X_tf_fx is therefore
    # fixed-point encoded from that FP16 grid, not directly from the higher
    # precision BFP decompression result.
    receive_fixed_internal = fp16nv(
        receive_internal.real, config.channel.fp16_algorithm
    ) + 1j * fp16nv(receive_internal.imag, config.channel.fp16_algorithm)
    compression_grid = (
        artifact_grid if config.force_receive_zero else result.raw_receive_grid
    )
    compressed, _ = _oran_projection(compression_grid, config, _artifact_cache)
    prach = _host_snapshot(result.raw_prach_grid, _artifact_cache)
    prach_h5 = prach.T
    prach_compressed, _ = _oran_projection(
        result.raw_prach_grid, config, _artifact_cache
    )
    measurements = _rx_measurements(config, result)
    if not early_harq_enabled:
        measurements = dict(measurements)
        measurements["rsrp_ehq"] = np.zeros_like(measurements["rsrp_ehq"])
        measurements["sinr_ehq"] = np.zeros_like(measurements["sinr_ehq"])
    low_papr_group, low_papr_sequence = _low_papr_parameters(
        config, device=result.transmit.resource_grid.device
    )
    receiver_projection = project_pusch_receiver_artifacts(config, result)
    x72_h5 = receiver_projection.x72_input_h5
    ree_inverse = receiver_projection.ree_inverse_input
    x72_internal = x72_h5.T if x72_h5.ndim == 2 else x72_h5.transpose(2, 1, 0)
    x72_compressed, _ = oran_compress(
        x72_internal,
        1,
        maximum_resource_elements=config.carrier.subcarriers,
        maximum_uplink_amplitude=config.maximum_uplink_amplitude,
    )
    # gNBreceiver attaches the last available tracking/measurement result to
    # the FAPI PDU.  Full-slot values are repeated, while sub-slot values are
    # cumulative and therefore must not use the first position.
    timing_microseconds = float(
        result.receiver.equalizer.timing_microseconds[-1, 0].detach().cpu()
    )
    cfo_hz = float(result.receiver.equalizer.cfo_hz[-1, 0].detach().cpu())
    regular_rsrp = measurements["rsrp"][-1, 0]
    regular_noise = measurements["noise"][0, -1]
    regular_sinr = measurements["sinr"][-1, 0]
    uci_present = bool(
        config.harq_ack_bit_length
        or config.csi_part1_bit_length
        or config.csi_part2_bit_length
    )
    data_present = bool(int(config.pdu_bitmap) & 1)
    uci = _project_pusch_fapi_uci(
        config=config,
        result=result,
        early_harq_enabled=early_harq_enabled,
        uci_present=uci_present,
    )
    indication_values = _quantize_pusch_fapi_indication_fields(
        config, measurements, timing_microseconds, ue_count
    )
    with create_h5_file(path) as artifact:
        # Global counts, controls, compression policy, and timeline count.
        artifact.attrs["lls_scope"] = "tc7201_complete"
        artifact.attrs["full_lls_schema_complete"] = np.uint8(1)
        artifact.create_dataset("SFN", data=np.zeros((1, 1), dtype="<u4"))
        artifact.create_dataset("nPdu", data=np.ones((1, 1), dtype="<u4"))
        artifact.create_dataset("nMsg", data=np.zeros((1, 1), dtype="<u4"))
        artifact.create_dataset("nMsg_new", data=np.zeros((1, 1), dtype="<u4"))
        artifact.create_dataset("nPM", data=np.asarray([[15.0]], dtype="<f8"))
        artifact.create_dataset("nCsi2Maps", data=np.asarray([[4.0]], dtype="<f8"))
        if include_prach:
            artifact.create_dataset("nPrach", data=np.ones((1, 1), dtype="<u4"))
        artifact.create_dataset(
            "nTimelines",
            data=np.asarray([[2 if uci.early_harq else 1]], dtype="<u4"),
        )
        artifact.create_dataset("n_RO_Config", data=np.ones((1, 1), dtype="<u4"))
        artifact.create_dataset("fhMsgMode", data=np.zeros((1, 1), dtype="<u4"))
        artifact.create_dataset(
            "BFPforCuphy",
            data=np.asarray([[config.bfp_for_cuphy]], dtype="<u4"),
        )
        artifact.create_dataset(
            "FixedPointforCuphy",
            data=np.asarray([[config.fixed_point_for_cuphy]], dtype="<u4"),
        )
        artifact.create_dataset(
            "enable_static_dynamic_beamforming",
            data=np.asarray(
                [[int(config.static_dynamic_beamforming_enabled)]], dtype="<f8"
            ),
        )
        # Optional static/dynamic digital-beamforming table.
        _write_pusch_fapi_static_beam_table(artifact, config, result)
        # Decoded PDU payload and code-block CRC status.
        forced_tb_error = config.artifact_profile.pusch_forced_transport_block_error
        tb_error = (
            forced_tb_error
            if forced_tb_error is not None
            else int(result.receiver.transport_block_error)
        )
        packed_cb_errors = (
            _packed_bits(
                np.full(config.coding.code_blocks, tb_error, dtype="u1"),
                pad_to_32=False,
            ).reshape(1, -1)
            if data_present
            else np.zeros((1, 0), dtype="u1")
        )
        if data_present:
            artifact.create_dataset("IND1_CbCrcStatus", data=packed_cb_errors)
        artifact.create_dataset("PDU1_cbErr", data=packed_cb_errors)
        artifact.create_dataset(
            "PDU1_payload",
            data=_packed_bits(payload, pad_to_32=False).reshape(1, -1),
        )
        artifact.create_dataset(
            "X_ULPIA_input_fp16", data=_structured_complex_fp16(x72_h5)
        )
        artifact.create_dataset("Ree_inv_ULPIA_input", data=ree_inverse)
        artifact.create_dataset(
            "X_ULPIA_input_cSamples_bfp14", data=x72_compressed[0].T
        )
        artifact.create_dataset("X_ULPIA_input_cSamples_bfp9", data=x72_compressed[1].T)
        # Main UL and optional PRACH grids with FP16/BFP/fixed-point variants.
        if _include_slot_shared:
            artifact.create_dataset("X_tf_fp16", data=_structured_complex_fp16(receive))
            artifact.create_dataset("X_tf_cSamples_bfp14", data=compressed[0].T)
            artifact.create_dataset("X_tf_cSamples_bfp9", data=compressed[1].T)
            artifact.create_dataset(
                "X_tf_fx", data=oran_fixed_point(receive_fixed_internal)
            )
            _write_pusch_fapi_prach_grids(
                artifact=artifact,
                config=config,
                include_prach=include_prach,
                prach_h5=prach_h5,
                prach_compressed=prach_compressed,
                prach=prach,
            )
        # Precoding matrices translated from savePrecodingMatrix.m.
        _write_pusch_fapi_precoding_matrices(artifact)
        # Algorithm configuration translated from saveAlgConfig.m.
        artifact.create_dataset(
            "Alg_Config",
            data=_compound(
                [
                    ("enableRssiMeas", "<u4", 1),
                    ("enableSinrMeas", "<u4", 1),
                    ("enableIrc", "<u4", int(config.receiver.irc_enabled)),
                    ("Rww_regularizer_val", "<u4", 0),
                    (
                        "enable_nCov_shrinkage",
                        "<u4",
                        int(config.receiver.covariance_shrinkage_enabled),
                    ),
                    (
                        "nCov_shrinkage_method",
                        "<u4",
                        config.receiver.covariance_shrinkage_method,
                    ),
                    ("pusch_sinr_selector", "<u4", config.receiver.pusch_sinr_selector),
                    ("LDPC_maxItr", "<u4", config.receiver.ldpc_max_iterations),
                    (
                        "LDPC_enableEarlyTerm",
                        "<u4",
                        int(config.receiver.ldpc_early_termination_enabled),
                    ),
                    (
                        "LDPC_earlyTermAlg",
                        (
                            "<u4",
                            (len(config.receiver.ldpc_early_termination_algorithm),),
                        ),
                        list(
                            map(ord, config.receiver.ldpc_early_termination_algorithm)
                        ),
                    ),
                    (
                        "LDPC_earlyTerm_NBF_num_consecutive_itr",
                        "<u4",
                        config.receiver.ldpc_early_termination_consecutive_iterations,
                    ),
                    (
                        "LDPC_earlyTerm_SAFEET_badItrThres",
                        "<u4",
                        config.receiver.ldpc_early_termination_bad_iteration_threshold,
                    ),
                    ("LDPC_flags", "<u4", 2),
                    ("LDPC_DMI_method", "<u4", config.receiver.ldpc_dmi_method),
                    ("LDPC_DMI_ML_confidence_thres", "<u4", 0),
                    ("LDPC_DMI_LUT_SNRmargin_dB", "<u4", 0),
                    ("LDPC_DMI_LUT_numItr_vec", ("<u4", (2,)), [10, 7]),
                    ("LDPC_use_5Gtoolbox_flag", "<u4", 0),
                    ("tdi1_alg", ("<u4", (9,)), list(map(ord, "linInterp"))),
                    ("ChEst_use_vPRBs", "<u4", 0),
                    ("enableEarlyHarq", "<u4", int(early_harq_enabled)),
                    ("lastEarlyHarqSymZeroIndexed", "<u4", 3),
                    ("dft_s_ofdm_enable_bluestein_fft", "<u4", 1),
                    (
                        "dft_s_ofdm_bluestein_fft_size_lut_row1",
                        ("<u4", (7,)),
                        [5, 10, 21, 42, 85, 170, 270],
                    ),
                    (
                        "dft_s_ofdm_bluestein_fft_size_lut_row2",
                        ("<u4", (7,)),
                        [128, 256, 512, 1024, 2048, 4096, 8192],
                    ),
                    ("ChEst_alg_selector", "<u4", config.receiver.channel_estimator),
                    ("ChEst_MMSE_w_delay_and_spread_est_opt", "<u4", 2),
                    ("ChEst_enable_update_W", "<u4", 0),
                    ("ChEst_enable_quantize_delay_spread_est", "<u4", 1),
                    (
                        "ChEst_quantize_levels_delay_spread_est",
                        ("<u4", (4,)),
                        [0, 0, 0, 0],
                    ),
                    ("pusch_equalizer_bias_corr_limit", "<u4", 10),
                    ("srs_chEst_alg_selector", "<u4", 0),
                    ("srs_chEst_toL2_normalization_algo_selector", "<u4", 1),
                    ("srs_chEst_toL2_constant_scaler", "<u4", 32768),
                    ("fakeSNRdBForZf", "<u4", 36),
                    (
                        "enableCfoEstimation",
                        "<u4",
                        int(config.receiver.cfo_estimation_enabled),
                    ),
                    (
                        "enableCfoCorrection",
                        "<u4",
                        int(config.receiver.cfo_correction_enabled),
                    ),
                    (
                        "enableWeightedAverageCfo",
                        "<u4",
                        int(config.receiver.weighted_average_cfo_enabled),
                    ),
                    (
                        "enableToEstimation",
                        "<u4",
                        int(config.receiver.timing_estimation_enabled),
                    ),
                    (
                        "enableToCorrection",
                        "<u4",
                        int(config.receiver.timing_correction_enabled),
                    ),
                    ("enableDftSOfdm", "<u4", int(config.transform_precoding)),
                    ("TdiMode", "<u4", config.receiver.tdi_mode),
                    ("TdiModePf3", "<u4", 1),
                    ("dtxModePf2", "<u4", 1),
                    ("dtxModePf3", "<u4", 1),
                    ("dtxModeUciOnPusch", "<u4", int(config.receiver.uci_dtx_enabled)),
                    ("listLength", "<u4", config.receiver.uci_list_length),
                    ("enablePrcdBf", "<u4", 0),
                    ("enable_get_genie_meas", "<u4", 0),
                    ("enable_use_genie_nCov", "<u4", 0),
                    (
                        "genie_nCov_method",
                        ("<u4", (23,)),
                        list(map(ord, "genie_interfNoise_based")),
                    ),
                    ("enable_sphere_decoder", "<u4", 0),
                    ("enable_use_genie_channel_for_equalizer", "<u4", 0),
                    (
                        "enable_avg_nCov_prbs_fd",
                        "<u4",
                        int(config.receiver.covariance_frequency_average_enabled),
                    ),
                    (
                        "win_size_avg_nCov_prbs_fd",
                        "<u4",
                        config.receiver.covariance_frequency_window,
                    ),
                    (
                        "threshold_avg_nCov_prbs_fd_dB",
                        "<u4",
                        config.receiver.covariance_frequency_threshold_db,
                    ),
                    ("enable_instant_equ_coef_cfo_corr", "<u4", 1),
                    ("bfwPowerNormAlg_selector", "<u4", 1),
                    *(
                        [("staticPuschSlotNum", "<u4", config.carrier.slot_index)]
                        if config.artifact_profile.pusch_include_static_slot
                        else []
                    ),
                    (
                        "enablePerPrgChEst",
                        "<u4",
                        int(config.per_prg_channel_estimation_enabled),
                    ),
                ]
            ),
        )
        # Cell and PRACH configuration.
        subcarrier_spacing_khz = 15 * 2**config.carrier.numerology
        bandwidth_mhz = (
            (config.carrier.grid_resource_blocks * 12 * subcarrier_spacing_khz + 4999)
            // 5000
        ) * 5
        artifact.create_dataset(
            "Cell_Config",
            data=_compound(
                [
                    ("dlGridSize", "<u4", config.carrier.grid_resource_blocks),
                    ("ulGridSize", "<u4", config.carrier.grid_resource_blocks),
                    ("dlBandwidth", "<u4", bandwidth_mhz),
                    ("ulBandwidth", "<u4", bandwidth_mhz),
                    (
                        "numTxAnt",
                        "<u4",
                        (
                            config.carrier.srs_receive_antennas
                            if config.dynamic_beamforming_enabled
                            or config.static_dynamic_beamforming_enabled
                            else config.channel.output_antennas
                        ),
                    ),
                    (
                        "numRxAnt",
                        "<u4",
                        (
                            config.carrier.srs_receive_antennas
                            if config.dynamic_beamforming_enabled
                            or config.static_dynamic_beamforming_enabled
                            else config.channel.output_antennas
                        ),
                    ),
                    ("numRxAntSrs", "<u4", config.carrier.srs_receive_antennas),
                    (
                        "numTxPort",
                        "<u4",
                        (
                            config.carrier.fronthaul_downlink_ports
                            if config.dynamic_beamforming_enabled
                            or config.static_dynamic_beamforming_enabled
                            else config.carrier.fronthaul_uplink_ports
                        ),
                    ),
                    ("numRxPort", "<u4", config.carrier.fronthaul_uplink_ports),
                    ("mu", "<u4", config.carrier.numerology),
                    ("phyCellId", "<u4", config.carrier.cell_identity),
                    (
                        "dmrsTypeAPos",
                        "<u4",
                        config.carrier.dmrs_type_a_position,
                    ),
                    ("FrameDuplexType", "<u4", config.carrier.duplex),
                    ("enable_fapiv3_csi2_api", "<u4", int(config.csi2_fapi_v3_enabled)),
                    (
                        "ul_gain_calibration",
                        "<f8",
                        config.ul_gain_calibration,
                    ),
                    ("enable_codebook_BF", "<u4", 1),
                    (
                        "max_amp_ul",
                        "<f8",
                        config.maximum_uplink_amplitude,
                    ),
                    (
                        "enable_dynamic_BF",
                        "<u4",
                        int(config.dynamic_beamforming_enabled),
                    ),
                    (
                        "enable_static_dynamic_beamforming",
                        "<u4",
                        int(config.static_dynamic_beamforming_enabled),
                    ),
                    (
                        "negTV_enable",
                        "<u4",
                        config.artifact_profile.pusch_negative_tv_mode,
                    ),
                    ("pusch_seg0_Tchan_start_offset", "<f8", 1000),
                    ("pusch_seg0_Tchan_duration", "<f8", 4500),
                    ("pusch_seg1_Tchan_start_offset", "<f8", 1000),
                    ("pusch_seg1_Tchan_duration", "<f8", 2000),
                ]
            ),
        )
        artifact.create_dataset(
            "Prach_Config",
            data=_compound(
                [
                    ("prachSequenceLength", "<u4", 1),
                    ("prachSubCSpacing", "<u4", config.carrier.numerology),
                    ("restrictedSetConfig", "<u4", 0),
                    ("numPrachFdOccasions", "<u4", 1),
                    ("prachConfigIndex", "<u4", 158),
                    ("SsbPerRach", "<u4", 0),
                    ("prachMultipleCarriersInABand", "<u4", 0),
                ]
            ),
        )
        artifact.create_dataset(
            "RO_Config_1",
            data=_compound(
                [
                    ("prachRootSequenceIndex", "<u4", 0),
                    ("numRootSequences", "<u4", 64),
                    ("k1", "<u4", 0),
                    ("prachZeroCorrConf", "<u4", 10),
                    ("numUnusedRootSequences", "<u4", 0),
                ]
            ),
        )
        artifact.create_dataset(
            "Timeline_0",
            data=_compound(
                [
                    ("pduType", "<f8", 8),
                    ("Tchan_start_offset", "<f8", 1000),
                    ("Tchan_duration", "<f8", 4500),
                ]
            ),
        )
        # PUSCH PDU configuration, including CSI-Part2 and beamforming fields.
        beam_indices = config.beam_indices or tuple(
            range(1, config.channel.output_antennas + 1)
        )
        pdu_fields: list[tuple[str, str | tuple[str, tuple[int, ...]], object]] = [
            *_pusch_fapi_transmission_fields(config, data_present),
            ("harqProcessID", "<u4", harq_process_id),
            ("newDataIndicator", "<u4", new_data_indicator),
            ("numCb", "<u4", 0),
            ("cbPresentAndPosition", "<u4", 0),
            ("I_LBRM", "<u4", int(config.coding.lbrm_enabled)),
            ("maxLayers", "<u4", config.max_layers),
            ("maxQm", "<u4", config.max_modulation_order),
            ("n_PRB_LBRM", "<u4", config.lbrm_resource_blocks),
            ("idxUeg", "<u4", 0),
            ("idxUE", "<u4", 0),
            ("alphaScaling", "<u4", int(config.alpha_scaling)),
            ("betaOffsetHarqAck", "<u4", int(config.beta_offset_harq_ack)),
            ("betaOffsetCsi1", "<u4", int(config.beta_offset_csi1)),
            ("betaOffsetCsi2", "<u4", int(config.beta_offset_csi2)),
            ("harqAckBitLength", "<u4", config.harq_ack_bit_length),
            ("csiPart1BitLength", "<u4", config.csi_part1_bit_length),
            *_pusch_fapi_csi2_parameters(config),
            ("DTXthreshold", "<u4", config.receiver.uci_dtx_threshold),
            ("numPRGs", "<u4", _artifact_num_prgs(config)),
            ("prgSize", "<u4", _artifact_prg_size(config)),
            ("enable_prg_chest", "<u4", int(config.per_prg_channel_estimation_enabled)),
            ("digBFInterfaces", "<u4", (config.digital_beamforming_interfaces)),
            (
                "beamIdx",
                ("<u4" if len(beam_indices) == 1 else ("<u4", (len(beam_indices),))),
                (beam_indices[0] if len(beam_indices) == 1 else beam_indices),
            ),
            ("foForgetCoeff", "<f4", config.fo_forget_coefficient),
            (
                "ldpcEarlyTerminationPerUe",
                "<f4",
                int(config.receiver.ldpc_early_termination_per_ue_enabled),
            ),
            (
                "ldpcMaxNumItrPerUe",
                "<f4",
                config.receiver.ldpc_max_iterations_per_ue,
            ),
            ("puschPduIdx", "<u4", 1),
            ("lastPuschPdu", "<u4", 1),
            ("tbErr", "<u4", tb_error if data_present else 0),
            ("toEstMicroSec", "<f4", timing_microseconds),
            ("cfoEstHz", "<f4", cfo_hz),
            ("dmrsRssiReportedDb", "<f4", measurements["rssi"][0, 0]),
            ("dmrsRssiReportedDb_ehq", "<f4", measurements["rssi_ehq"][0, 0]),
            ("postEqNoiseVardB", "<f4", measurements["post_noise"][-1, 0]),
            ("noiseVardB", "<f4", regular_noise),
            ("rsrpdB", "<f4", regular_rsrp),
            ("rsrpdB_ehq", "<f4", measurements["rsrp_ehq"][0, 0]),
            ("sinrdB", "<f4", regular_sinr),
            ("sinrdB_ehq", "<f4", measurements["sinr_ehq"][0, 0]),
            ("postEqSinrdB", "<f4", measurements["post_sinr"][-1, 0]),
            ("isEarlyHarq", "<u4", int(uci.early_harq)),
            (
                "harqDetStatus",
                "<u4",
                uci.statuses[0],
            ),
            ("harqDetStatus_earlyHarq", "<u4", uci.early_harq_status),
            ("csi1DetStatus", "<u4", uci.statuses[1]),
            ("csi2DetStatus", "<u4", uci.statuses[2]),
            ("lowPaprGroupNumber", "<u4", low_papr_group),
            ("lowPaprSequenceNumber", "<u4", low_papr_sequence),
            ("idxInd", "<u4", 1),
            ("nInd", "<u4", (1 + int(uci.present)) if data_present else 1),
        ]
        pdu_fields = _override_pusch_fapi_pdu_fields(config, pdu_fields)
        artifact.create_dataset("PDU1", data=_compound(pdu_fields))

        # CRC/UCI indications and their payload buffers.
        _write_pusch_fapi_indications(
            artifact=artifact,
            config=config,
            data_present=data_present,
            tb_error=tb_error,
            indication_values=indication_values,
            uci=uci,
        )
        # CSI-Part2 map parameters.
        _write_pusch_fapi_csi2_maps(artifact)
    return path
