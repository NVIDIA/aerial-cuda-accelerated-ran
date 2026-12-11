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

"""LLS BFW cuPHY and FAPI artifact writers."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import h5py as h5py
import numpy as np
import torch

from aerial_lls.artifacts.serialization.hdf5_write_nv import complex16 as _complex16
from aerial_lls.artifacts.serialization.hdf5_write_nv import complex32 as _complex32
from aerial_lls.artifacts.serialization.hdf5_write_nv import (
    compound_record as _compound,
)
from aerial_lls.artifacts.serialization.hdf5_write_nv import (
    create_h5_file,
    hdf5_write_nv,
    prepare_artifact_path,
)
from aerial_lls.bfw import BfwCaseConfig as BfwCaseConfig
from aerial_lls.bfw import BfwCaseResult
from aerial_lls.fronthaul.compression import bfw_bfp_compress, oran_compress
from aerial_lls.fronthaul.compression import oran_fixed_point as oran_fixed_point
from aerial_lls.runtime.host_snapshot import tensor_to_numpy_snapshot

from .policy import artifact_h5_path
from .prach import _write_alg_config, _write_csi_maps, _write_precoding_matrices
from .simulation import register_artifact_renderer


def _compressed(result: BfwCaseResult, index: int) -> np.ndarray:
    group = result.groups[index]
    return bfw_bfp_compress(
        beam_weights=group.weights.detach().cpu().numpy(),
        width=group.config.compress_bit_width,
        beta=group.config.beta,
        receive_antennas=group.config.receive_antennas,
        layers=group.config.layer_count,
        prg_count=group.config.prb_group_count,
    )


def _compressed_hdf(result: BfwCaseResult, index: int) -> np.ndarray:
    packed = _compressed(result, index)
    if packed.ndim == 3 and packed.shape[-1] == 1:
        packed = packed[:, :, 0]
    return packed.transpose(tuple(reversed(range(packed.ndim))))


def _weights_hdf(result: BfwCaseResult, index: int) -> np.ndarray:
    values = result.groups[index].weights.detach().cpu().numpy()
    if values.ndim == 3 and values.shape[-1] == 1:
        values = values[:, :, 0]
    return values.transpose(tuple(reversed(range(values.ndim))))


def _write_bfw_group_summaries(
    artifact: Any,
    summaries: list[np.ndarray],
    targets: list[tuple[float, ...] | np.ndarray | None],
) -> None:
    if not any(value is not None for value in targets):
        artifact.create_dataset("cuphyBfwUeGrpPrm", data=np.concatenate(summaries))
        return
    rows = []
    for summary, target in zip(summaries, targets, strict=True):
        row = {name: summary[name][0] for name in summary.dtype.names}
        row["snrDb"] = np.asarray(() if target is None else target, dtype="<f4")
        rows.append(row)
    # MATLAB uses a variable-length compound member when UE counts differ.
    hdf5_write_nv(artifact, "cuphyBfwUeGrpPrm", rows)


def _bfw_header(
    layers: list[tuple[int, int]],
    sizes: tuple[int, int, int, int],
    static: tuple[float, int, float],
) -> dict[str, np.ndarray]:
    """Build the common BFW header without selecting a writer or numeric path."""
    return {
        "cuphyBfwLayerPrm": np.asarray(
            layers, dtype=[("chEstInfoBufIdx", "<u2"), ("ueLayerIndex", "u1")]
        )
        if layers
        else np.empty(0),
        "sizes": np.asarray(
            [sizes],
            dtype=[
                ("nLayersTot", "<u2"),
                ("nUeGrps", "<u2"),
                ("nSrsUes", "<u2"),
                ("srsPrbGrpSize", "<u2"),
            ],
        ),
        "bfwStatParms": np.asarray(
            [static],
            dtype=[
                ("lambda", "<f4"),
                ("bfwPowerNormAlg_selector", "u1"),
                ("beta", "<f4"),
            ],
        ),
    }


def _bfw_group_summary(values: tuple[int | np.integer, ...]) -> np.ndarray:
    return np.asarray(
        [values],
        dtype=[
            ("startPrbGrp", "<u2"),
            ("nPrbGrp", "<u2"),
            ("startPrb", "<u2"),
            ("nPrb", "<u2"),
            ("nRxAnt", "<u2"),
            ("nBfLayers", "u1"),
            ("bfLayerPrmStartIdx", "<u2"),
            ("coefBufIdx", "<u2"),
            ("bfwPrbGrpSize", "<u2"),
        ],
    )


def write_bfw_gnb_cuphy(path: Path | str, result: BfwCaseResult) -> Path:
    """Write BFW cuPHY data in genBfw.m saveTV_bfw order."""

    output = prepare_artifact_path(path)
    config = result.config
    layers = [
        (ue, layer)
        for group in config.groups
        for ue, layer in zip(group.ue_indices, group.ue_layer_indices, strict=True)
    ]
    with create_h5_file(output) as artifact:
        # Layer mapping, artifact sizes, and static BFW algorithm parameters.
        header = _bfw_header(
            layers,
            (
                len(layers),
                len(config.groups),
                len(config.estimate_buffers),
                config.estimate_buffers[0].prg_size,
            ),
            (
                config.groups[0].regularization,
                config.power_normalization_algorithm,
                config.groups[0].beta,
            ),
        )
        for name, data in header.items():
            artifact.create_dataset(name, data=data)

        # Per-UE-group PRB allocation and layer-buffer mapping.
        summaries = []
        start = 0
        for group in config.groups:
            summaries.append(
                _bfw_group_summary(
                    (
                        math.floor(group.start_prb / group.prg_size + 0.5),
                        group.prb_group_count,
                        group.start_prb,
                        group.prb_count,
                        group.receive_antennas,
                        group.layer_count,
                        start,
                        group.coefficient_buffer_index,
                        group.prg_size,
                    )
                )
            )
            start += group.layer_count
        _write_bfw_group_summaries(
            artifact, summaries, [group.target_snr_db for group in config.groups]
        )

        # Captured SRS channel-estimate buffers and their validity windows.
        for index, value in enumerate(result.estimate_buffers):
            host = value.detach().cpu().numpy().transpose(2, 1, 0)
            artifact.create_dataset(f"chEstBufHalf{index}", data=_complex16(host))
        for name, values in (
            (
                "chEstBuf_startPrbGrps",
                [v.start_prb_group for v in config.estimate_buffers],
            ),
            ("startValidPrg", [v.start_valid_prg for v in config.estimate_buffers]),
            ("nValidPrg", [v.valid_prg_count for v in config.estimate_buffers]),
        ):
            artifact.create_dataset(
                name, data=np.asarray(values, dtype="<u2").reshape(-1, 1)
            )

        # Uncompressed and compressed beamforming coefficients.
        for index, group in enumerate(result.groups):
            artifact.create_dataset(
                f"bfwBuf{index}", data=_complex32(_weights_hdf(result, index))
            )
            artifact.create_dataset(
                f"bfwCompBuf{index}", data=_compressed_hdf(result, index)
            )

        # Source SRS TV records the captured-state dependency.
        if config.groups[0].source_srs_tv is not None:
            artifact.create_dataset(
                "srsTv",
                data=np.asarray(config.groups[0].source_srs_tv, dtype="<u2").reshape(
                    -1, 1
                ),
            )
    return output


def write_bfw_ml_reference(path: Path | str, result: BfwCaseResult) -> Path:
    """Append uncompressed learned DL MU references without changing existing datasets.

    Args:
        path: Existing HDF5 artifact to update.
        result: Beamforming case result containing the learned DL MU coefficients.

    Returns:
        The path of the updated artifact.
    """
    output = Path(path)
    with h5py.File(output, "r+") as artifact:
        for index, group in enumerate(result.groups):
            config = group.config
            if (
                config.placement != "dl"
                or len(set(config.ue_indices[: config.layer_count])) <= 1
            ):
                continue
            artifact.create_dataset(
                f"bfwMlUeGrp{index}", data=_complex32(_weights_hdf(result, index))
            )
    return output


def _bfw_pdu(group: Any, index: int, count: int) -> np.ndarray:
    unique = list(dict.fromkeys(group.ue_indices))
    inverse = [unique.index(v) for v in group.ue_indices]
    antenna = np.zeros((4, len(unique)), dtype=np.uint32)
    counts = np.zeros(len(unique), dtype=np.uint32)
    for layer, ue in enumerate(inverse):
        antenna[counts[ue], ue] = group.ue_layer_indices[layer]
        counts[ue] += 1
    rntis = (
        np.asarray([group.rnti_by_ue_index[ue] for ue in unique])
        if group.rnti_by_ue_index is not None
        else np.asarray(unique) + 1
    )
    width = len(unique)
    # MATLAB stores uniform singleton struct fields as atomic HDF5 members.
    vector = ("<u4", (width,)) if width > 1 else "<u4"
    scalar = lambda v: v if width > 1 else int(np.asarray(v).reshape(-1)[0])
    return _compound(
        [
            ("type", "<u4", 10),
            ("bfwUL", "<u4", int(group.placement == "ul")),
            ("RNTI", vector, scalar(rntis)),
            ("srsChestBufferIndex", vector, scalar(unique)),
            ("nUes", "<u4", width),
            ("pduIndex", vector, scalar(np.arange(width))),
            ("gnbAntIdxStart", vector, scalar(np.zeros(width))),
            (
                "gnbAntIdxEnd",
                vector,
                scalar(np.full(width, group.receive_antennas - 1)),
            ),
            ("numOfUeAnt", vector, scalar(counts)),
            ("ueAntIdx0", vector, scalar(antenna[0])),
            ("ueAntIdx1", vector, scalar(antenna[1])),
            ("ueAntIdx2", vector, scalar(antenna[2])),
            ("ueAntIdx3", vector, scalar(antenna[3])),
            ("prgSize", "<u4", group.pdu_prg_size),
            ("bfwPrbGrpSize", "<u4", group.prg_size),
            ("rbStart", "<u4", group.start_prb),
            ("rbSize", "<u4", group.prb_count),
            ("numPRGs", "<u4", group.prb_group_count),
            ("startPrb", "<u4", group.start_prb),
            ("compressBitWidth", "<u4", group.compress_bit_width),
            ("beta", "<u4", int(group.beta)),
            ("bfwPduIdx", "<u4", index),
            ("lastBfwPdu", "<u4", int(index == count)),
            *(
                [
                    (
                        "snrDb",
                        ("<f4", (width,)) if width > 1 else "<f4",
                        group.target_snr_db if width > 1 else group.target_snr_db[0],
                    )
                ]
                if group.target_snr_db is not None
                else []
            ),
        ]
    )


def write_bfw_fapi(path: Path | str, result: BfwCaseResult) -> Path:
    """Write BFW and common FAPI sections in saveTV_FAPI.m order."""

    output = prepare_artifact_path(path)
    config = result.config
    ports = config.downlink_fronthaul_ports
    grid = np.zeros(
        (ports, 14, 12 * config.carrier_resource_blocks), dtype=np.complex64
    )
    source = grid.transpose(2, 1, 0)
    compressed, _ = oran_compress(
        source,
        0,
        maximum_resource_elements=12 * config.carrier_resource_blocks,
    )

    with create_h5_file(output) as artifact:
        # Global and cell configuration.
        artifact.create_dataset("SFN", data=np.zeros((1, 1), dtype="<u4"))
        artifact.create_dataset(
            "BFPforCuphy",
            data=np.asarray([[config.bfp_for_cuphy]], dtype="<u4"),
        )
        artifact.create_dataset(
            "FixedPointforCuphy", data=np.zeros((1, 1), dtype="<u4")
        )
        artifact.create_dataset("fhMsgMode", data=np.zeros((1, 1), dtype="<u4"))
        bandwidth = int(
            math.ceil(config.carrier_resource_blocks * 12 * 30e3 / 1e6 / 5) * 5
        )
        artifact.create_dataset(
            "Cell_Config",
            data=_compound(
                [
                    ("dlGridSize", "<u4", config.carrier_resource_blocks),
                    ("ulGridSize", "<u4", config.carrier_resource_blocks),
                    ("dlBandwidth", "<u4", bandwidth),
                    ("ulBandwidth", "<u4", bandwidth),
                    ("numTxAnt", "<u4", config.gnb_srs_antennas),
                    ("numRxAnt", "<u4", config.gnb_srs_antennas),
                    ("numRxAntSrs", "<u4", config.gnb_srs_antennas),
                    ("numTxPort", "<u4", config.downlink_fronthaul_ports),
                    ("numRxPort", "<u4", config.uplink_fronthaul_ports),
                    ("mu", "<u4", 1),
                    ("phyCellId", "<u4", config.physical_cell_id),
                    ("dmrsTypeAPos", "<u4", 2),
                    ("FrameDuplexType", "<u4", 1),
                    ("enable_fapiv3_csi2_api", "<u4", 0),
                    ("ul_gain_calibration", "<f8", 48.68),
                    ("enable_codebook_BF", "<u4", 1),
                    ("max_amp_ul", "<f8", 65504.0),
                    ("enable_dynamic_BF", "<u4", 1),
                    ("enable_static_dynamic_beamforming", "<u4", 0),
                    ("negTV_enable", "<u4", 0),
                    ("pusch_seg0_Tchan_start_offset", "<f8", 1000.0),
                    ("pusch_seg0_Tchan_duration", "<f8", 4500.0),
                    ("pusch_seg1_Tchan_start_offset", "<f8", 1000.0),
                    ("pusch_seg1_Tchan_duration", "<f8", 2000.0),
                ]
            ),
        )
        # PRACH defaults and common precoding/algorithm/CSI-map tables.
        artifact.create_dataset(
            "Prach_Config",
            data=_compound(
                [
                    ("prachSequenceLength", "<u4", 1),
                    ("prachSubCSpacing", "<u4", 1),
                    ("restrictedSetConfig", "<u4", 0),
                    ("numPrachFdOccasions", "<u4", 1),
                    ("prachConfigIndex", "<u4", 158),
                    ("SsbPerRach", "<u4", 0),
                    ("prachMultipleCarriersInABand", "<u4", 0),
                ]
            ),
        )
        artifact.create_dataset("n_RO_Config", data=np.ones((1, 1), dtype="<u4"))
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
        _write_precoding_matrices(artifact)
        _write_alg_config(artifact)
        _write_csi_maps(artifact)
        artifact.create_dataset(
            "enable_static_dynamic_beamforming", data=np.zeros((1, 1), dtype="<f8")
        )
        artifact.create_dataset(
            "nPdu", data=np.asarray([[len(config.groups)]], dtype="<u4")
        )

        # Per-group BFW PDUs.
        for index, group in enumerate(config.groups, 1):
            artifact.create_dataset(
                f"PDU{index}", data=_bfw_pdu(group, index, len(config.groups))
            )

        # Captured SRS channel-estimate state.
        for index, value in enumerate(result.estimate_buffers):
            host = value.detach().cpu().numpy().transpose(2, 1, 0)
            estimate = config.estimate_buffers[index]
            artifact.create_dataset(f"srsChEstHalf{index}", data=_complex16(host))
            artifact.create_dataset(
                f"srsChEstInfo{index}",
                data=_compound(
                    [
                        ("nGnbAnt", "<u4", estimate.gnb_antennas),
                        ("nPrbGrps", "<u4", estimate.prb_group_count),
                        ("nUeAnt", "<u4", estimate.ue_antennas),
                        ("startPrbGrp", "<u4", estimate.start_prb_group),
                        ("srsPrbGrpSize", "<u4", estimate.prg_size),
                    ]
                ),
            )

        # Uncompressed and compressed BFW state.
        for index, group in enumerate(result.groups):
            artifact.create_dataset(
                f"bfwUeGrp{index}", data=_complex32(_weights_hdf(result, index))
            )
            artifact.create_dataset(
                f"bfwCompUeGrp{index}", data=_compressed_hdf(result, index)
            )

        # BFW-only FAPI TVs do not carry a slot IQ grid.
        artifact.create_dataset("nMsg", data=np.zeros((1, 1), dtype="<u4"))
        artifact.create_dataset("nMsg_new", data=np.zeros((1, 1), dtype="<u4"))
    return output


def write_legacy_bfw_gnb_cuphy(
    tvDirName, TVname, params, database, bfwBuf, bfwCompBuf, control
) -> None:
    """Render the RUNSIM-shaped BFW snapshot after numerical acceptance."""

    layers = [
        (ue, layer) for prm in params for ue, layer in zip(prm.ueIdxs, prm.ueLayersIdxs)
    ]
    with create_h5_file(artifact_h5_path(tvDirName, TVname)) as h5:
        header = _bfw_header(
            layers,
            (len(layers), len(params), len(database.srsChEstBuff), database.prbGrpSize),
            (params[0]["lambda"], control.alg.bfwPowerNormAlg_selector, params[0].beta),
        )
        for name, data in header.items():
            hdf5_write_nv(h5, name, data)
        summaries = []
        start = 0
        for prm in params:
            start_group = np.uint16(np.floor(prm.startPrb / prm.bfwPrbGrpSize + 0.5))
            summaries.append(
                _bfw_group_summary(
                    (
                        start_group,
                        prm.nPrbGrp,
                        prm.startPrb,
                        prm.nPrb,
                        prm.nRxAnt,
                        prm.nBfLayers,
                        start,
                        prm.coefBufIdx,
                        prm.bfwPrbGrpSize,
                    )
                )
            )
            start += prm.nBfLayers
        _write_bfw_group_summaries(
            h5, summaries, [getattr(prm, "snrDb", None) for prm in params]
        )
        for i, value in enumerate(database.srsChEstBuff):
            value = _legacy_host(value)
            hdf5_write_nv(
                h5, f"chEstBufHalf{i}", np.asarray(value, dtype=np.complex64), "fp16"
            )
        for name, values in (
            ("chEstBuf_startPrbGrps", database.startPrbGrps),
            ("startValidPrg", database.startValidPrg),
            ("nValidPrg", database.nValidPrg),
        ):
            hdf5_write_nv(h5, name, np.asarray(values, dtype=np.uint16).reshape(1, -1))
        for i, value in enumerate(bfwBuf):
            hdf5_write_nv(
                h5, f"bfwBuf{i}", np.asarray(_legacy_host(value), dtype=np.complex64)
            )
        for i, value in enumerate(bfwCompBuf):
            packed = np.asarray(value, dtype=np.uint8)
            packed = (
                packed[:, :, 0]
                if packed.ndim == 3 and packed.shape[-1] == 1
                else packed
            )
            hdf5_write_nv(h5, f"bfwCompBuf{i}", packed)
        if hasattr(control.genTV, "srsTv"):
            hdf5_write_nv(
                h5,
                "srsTv",
                np.asarray(control.genTV.srsTv, dtype=np.uint16).reshape(1, -1),
            )


def _legacy_host(value):
    return tensor_to_numpy_snapshot(value) if isinstance(value, torch.Tensor) else value


register_artifact_renderer("bfw.gnb", write_legacy_bfw_gnb_cuphy)


__all__ = [
    "write_bfw_fapi",
    "write_bfw_gnb_cuphy",
    "write_bfw_ml_reference",
    "write_legacy_bfw_gnb_cuphy",
]
