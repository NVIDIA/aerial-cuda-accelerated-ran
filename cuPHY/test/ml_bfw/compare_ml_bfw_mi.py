#!/usr/bin/env python3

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

"""Compare aerial_lls PyTorch TV references with captured CUDA BFP9 output."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np

NOISE_VARIANCE = 1.0
MAX_MI_LOSS_PERCENT = 1.0


def read_complex(dataset: h5py.Dataset) -> np.ndarray:
    """Read cuPHY compound complex tensors without changing their axis order."""
    data = dataset[...]
    if data.dtype.names == ("re", "im"):
        data = data["re"].astype(np.float64) + 1j * data["im"].astype(np.float64)
    elif data.dtype.kind != "c":
        raise ValueError(f"{dataset.name}: expected complex or re/im compound data")
    if not np.isfinite(data).all():
        raise ValueError(f"{dataset.name}: non-finite complex data")
    return np.asarray(data, dtype=np.complex128)


def decompress_bfp9(packed: np.ndarray, antennas: int, beta: float) -> np.ndarray:
    """Decode [layer, PRG, byte] into [PRG, antenna, layer], including sign bits."""
    if antennas <= 0 or antennas % 4 or not np.isfinite(beta) or beta <= 0:
        raise ValueError(
            "BFP9 requires positive beta and an antenna count divisible by four"
        )
    if packed.dtype != np.uint8 or packed.ndim != 3:
        raise ValueError("BFP9 output must be a rank-three uint8 tensor")
    payload_bytes = antennas * 18 // 8
    header = packed.shape[-1] - payload_bytes
    if header not in (1, 3):
        raise ValueError("BFP9 record has an invalid byte count")
    exponents = packed[..., 0].astype(np.int32)
    if np.any(exponents > 31):
        raise ValueError("BFP9 exponent exceeds the native 32-bit reconstruction range")
    bits = np.unpackbits(packed[..., header:], axis=-1, bitorder="big")
    fields = bits.reshape(*packed.shape[:2], antennas, 2, 9)
    values = np.sum(fields * (1 << np.arange(8, -1, -1)), axis=-1).astype(np.int32)
    values = np.where(values >= 256, values - 512, values)
    scaled = np.ldexp(values.astype(np.float64), exponents[..., None, None]) / beta
    return (scaled[..., 0] + 1j * scaled[..., 1]).transpose(1, 2, 0)


def mimo_mi(
    channel: np.ndarray, weights: np.ndarray, ue_indices: np.ndarray
) -> np.ndarray:
    """Return [PRG, UE] joint-decoding MI, using literal H.T and unit total power."""
    if channel.ndim != 3 or channel.shape != weights.shape or min(channel.shape) == 0:
        raise ValueError(
            "channel and weights must have the same nonempty [PRG, antenna, layer] shape"
        )
    if ue_indices.shape != (channel.shape[-1],):
        raise ValueError("one UE index is required for every layer")
    if not np.isfinite(channel).all() or not np.isfinite(weights).all():
        raise ValueError("MI inputs must be finite")
    power = np.sum(np.abs(weights) ** 2, axis=(1, 2), keepdims=True)
    if not np.isfinite(power).all() or np.any(power <= 0):
        raise ValueError("every PRG must have finite positive precoder power")
    normalized = weights / np.sqrt(power + 1e-10)
    effective = channel.transpose(0, 2, 1) @ normalized
    users = list(dict.fromkeys(ue_indices.tolist()))
    rates = []
    for ue in users:
        selected = ue_indices == ue
        rank = int(selected.sum())
        if not 1 <= rank <= 4:
            raise ValueError("MI supports UE ranks from one through four")
        received = effective[:, selected, :]
        desired = received[:, :, selected]
        interference = received[:, :, ~selected]
        covariance = NOISE_VARIANCE * np.eye(
            rank
        ) + interference @ interference.conj().transpose(0, 2, 1)
        total = covariance + desired @ desired.conj().transpose(0, 2, 1)
        # Log determinants avoid overflow/underflow in an explicit determinant ratio.
        log_r = 2 * np.log(
            np.diagonal(np.linalg.cholesky(covariance), axis1=1, axis2=2).real
        ).sum(axis=1)
        log_total = 2 * np.log(
            np.diagonal(np.linalg.cholesky(total), axis1=1, axis2=2).real
        ).sum(axis=1)
        rates.append((log_total - log_r) / np.log(2.0))
    result = np.stack(rates, axis=1)
    if not np.isfinite(result).all() or np.any(result < -1e-12):
        raise ValueError("MI calculation produced invalid UE rates")
    return np.maximum(result, 0.0)


def _vector(file: h5py.File, name: str) -> np.ndarray:
    return file[name][...].reshape(-1)


def read_bfp9(
    file: h5py.File, name: str, layers: int, prgs: int, antennas: int, beta: float
) -> np.ndarray:
    """Read a complete compressed group, restoring a squeezed single-layer axis."""
    packed = file[name][...]
    if layers == 1 and packed.ndim == 2:
        packed = packed[None, ...]
    if packed.ndim != 3 or packed.shape[:2] != (layers, prgs):
        raise ValueError(f"{name}: compressed weights do not cover every layer and PRG")
    return decompress_bfp9(packed, antennas, beta)


def relative_mi_loss(reference: float, candidate: float) -> float:
    """Signed percentage loss: CUDA gains remain negative and pass the gate."""
    if (
        not np.isfinite(reference)
        or reference <= 0
        or not np.isfinite(candidate)
        or candidate < 0
    ):
        raise ValueError(
            "MI gate requires positive finite reference MI and nonnegative finite CUDA MI"
        )
    return 100 * (reference - candidate) / reference


def _check_equal(actual: np.ndarray, expected: np.ndarray, name: str) -> None:
    if actual.shape != expected.shape or not np.array_equal(actual, expected):
        raise ValueError(f"CUDA input metadata differs from reference TV: {name}")


def group_channel(
    tv: h5py.File,
    native: h5py.File,
    group: np.void,
    layers: np.ndarray,
    srs_prg_size: int,
) -> np.ndarray:
    """Gather the stored FP16 solver input; verify native input buffers are identical."""
    count, antennas = int(group["nPrbGrp"]), int(group["nRxAnt"])
    size = int(group["bfwPrbGrpSize"])
    if srs_prg_size <= 0 or size < srs_prg_size or size % srs_prg_size:
        raise ValueError("MI requires an integral BFW-to-SRS PRG ratio")
    if int(group["startPrb"]) % srs_prg_size:
        raise ValueError("BFW start PRB must align with the SRS PRG size")
    stride = size // srs_prg_size
    starts = _vector(tv, "chEstBuf_startPrbGrps")
    valid_starts, valid_counts = _vector(tv, "startValidPrg"), _vector(tv, "nValidPrg")
    channel = np.empty((count, antennas, len(layers)), dtype=np.complex128)
    for column, layer in enumerate(layers):
        buffer, ue_layer = int(layer["chEstInfoBufIdx"]), int(layer["ueLayerIndex"])
        source = read_complex(tv[f"chEstBufHalf{buffer}"])
        captured = read_complex(native[f"chEstBuff{buffer}"])
        _check_equal(captured, source, f"chEstBuff{buffer}")
        if int(_vector(native, "chEstBuffsStartPrbGrps")[buffer]) != int(
            starts[buffer]
        ):
            raise ValueError("CUDA channel buffer start differs from reference TV")
        if (
            source.ndim != 3
            or ue_layer >= source.shape[0]
            or antennas > source.shape[1]
        ):
            raise ValueError(
                "channel buffer does not cover the requested layers/antennas"
            )
        if int(valid_counts[buffer]) <= 0:
            raise ValueError("channel buffer has no valid PRGs")
        absolute = (
            int(group["startPrb"]) // srs_prg_size
            + stride * np.arange(count)
            + stride // 2
        )
        absolute = np.clip(
            absolute,
            int(valid_starts[buffer]),
            int(valid_starts[buffer]) + int(valid_counts[buffer]) - 1,
        )
        local = absolute - int(starts[buffer])
        if np.any(local < 0) or np.any(local >= source.shape[2]):
            raise ValueError("channel buffer does not cover the requested PRGs")
        channel[:, :, column] = captured[ue_layer, :antennas, :][:, local].T
    return channel


def compare(reference_tv: Path, cuda_output: Path) -> list[dict]:
    """Score every group and every PRG; numerical failures do not stop later groups."""
    results = []
    with h5py.File(reference_tv, "r") as tv, h5py.File(cuda_output, "r") as native:
        sizes = tv["sizes"][...].reshape(-1)[0]
        groups = tv["cuphyBfwUeGrpPrm"][...].reshape(-1)
        layer_table = tv["cuphyBfwLayerPrm"][...].reshape(-1)
        if len(groups) == 0 or len(groups) != int(sizes["nUeGrps"]):
            raise ValueError("TV group count is missing or inconsistent")
        for name in ("startPrb", "nPrbGrp", "nRxAnt", "nBfLayers", "coefBufIdx"):
            _check_equal(_vector(native, name), groups[name], name)
        expected_outputs = {f"bfwComp{index}" for index in range(len(groups))}
        actual_outputs = {
            name for name in native if name.startswith("bfwComp") and name[7:].isdigit()
        }
        if actual_outputs != expected_outputs:
            raise ValueError("native output group coverage is incomplete or unexpected")
        beta = float(tv["bfwStatParms"][...].reshape(-1)[0]["beta"])
        for index, group in enumerate(groups):
            count, rank, antennas = (
                int(group[name]) for name in ("nPrbGrp", "nBfLayers", "nRxAnt")
            )
            if min(count, rank, antennas) <= 0:
                raise ValueError("group dimensions must be positive")
            start = int(group["bfLayerPrmStartIdx"])
            layers = layer_table[start : start + rank]
            if len(layers) != rank:
                raise ValueError("TV layer table is incomplete")
            for field, prefix in (
                ("chEstInfoBufIdx", "ueGrpChEstInfoBufIdx"),
                ("ueLayerIndex", "ueGrpChEstUeLayerIdx"),
            ):
                name = f"{prefix}{index}"
                if name in native:
                    actual = _vector(native, name)
                else:
                    # Older captures expose one column per layer; require every column.
                    actual = np.array(
                        [
                            _vector(native, f"{field}{column}")[index]
                            for column in range(rank)
                        ]
                    )
                _check_equal(actual, layers[field], f"layer mapping {name}")
            channel = group_channel(
                tv, native, group, layers, int(sizes["srsPrbGrpSize"])
            )
            users = layers["chEstInfoBufIdx"]
            is_mu = len(set(users.tolist())) > 1
            reference_name = f"bfwMlUeGrp{index}" if is_mu else f"bfwBuf{index}"
            if reference_name not in tv:
                raise ValueError(
                    f"missing reference dataset {reference_name}; regenerate the TV"
                )
            reference = read_complex(tv[reference_name])
            if count == 1 and reference.ndim == 2:
                reference = reference[None, ...]
            if reference.shape != (count, rank, antennas):
                raise ValueError(
                    f"{reference_name}: reference does not cover every PRG, layer and antenna"
                )
            reference = reference.transpose(0, 2, 1)
            candidate = read_bfp9(
                native, f"bfwComp{index}", rank, count, antennas, beta
            )
            reference_mi, cuda_mi = (
                mimo_mi(channel, reference, users),
                mimo_mi(channel, candidate, users),
            )
            mean_reference, mean_cuda = (
                float(reference_mi.sum(1).mean()),
                float(cuda_mi.sum(1).mean()),
            )
            loss = relative_mi_loss(mean_reference, mean_cuda)
            results.append(
                {
                    "group": index,
                    "prgs": count,
                    "antennas": antennas,
                    "reference_dataset": reference_name,
                    "reference_kind": "PyTorch MLBF" if is_mu else "classical BFW",
                    "ue_indices": list(dict.fromkeys(users.tolist())),
                    "ranks": [
                        int(np.count_nonzero(users == ue))
                        for ue in dict.fromkeys(users.tolist())
                    ],
                    "reference_mean_mi": mean_reference,
                    "cuda_mean_mi": mean_cuda,
                    "mi_loss_percent": loss,
                    "passed": bool(loss <= MAX_MI_LOSS_PERCENT),
                    "reference_mi_per_prg_ue": reference_mi.tolist(),
                    "cuda_mi_per_prg_ue": cuda_mi.tolist(),
                    "coefficient_relative_l2_error": float(
                        np.linalg.norm(candidate - reference)
                        / np.linalg.norm(reference)
                    ),
                }
            )
    return results


def _identity(path: Path) -> dict:
    return {
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def main(argv: list[str] | None = None) -> int:
    """Compare captured BFW output with a TV and write the MI report.

    Args:
        argv: CLI arguments, or None to read the process arguments.

    Returns:
        0 when every group passes, 1 for numerical MI failures, or 2 for
        comparison/input errors recorded in the report.

    Raises:
        SystemExit: For help or invalid command-line arguments.
        OSError: If the report directory or file cannot be written.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-tv", type=Path, required=True)
    parser.add_argument("--cuda-output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=("stream", "graph"),
        required=True,
        help="Processing mode used to capture the native output",
    )
    args = parser.parse_args(argv)
    inputs = [
        args.reference_tv,
        args.cuda_output,
        args.reference_tv.parent.parent / "generation.json",
    ]
    if args.report.resolve() in {path.resolve() for path in inputs}:
        parser.error("report must not overwrite an input")
    report = {
        "schema_version": 1,
        "mode": args.mode,
        "noise_variance": NOISE_VARIANCE,
        "max_mi_loss_percent": MAX_MI_LOSS_PERCENT,
        "units": "bits/channel use",
        "reference": "uncompressed bfwMlUeGrp for MU; classical bfwBuf for SU",
        "candidate": "decompressed CUDA BFP9",
        "channel_convention": "literal H.T; no extra SNR scaling",
        "normalization": "unit total power per PRG, epsilon 1e-10",
        "coefficient_error_is_diagnostic_only": True,
        "groups": [],
        "passed": False,
    }
    status = 2
    try:
        report.update(
            reference_tv=_identity(inputs[0]),
            cuda_output=_identity(inputs[1]),
        )
        if inputs[2].is_file():
            generation = json.loads(inputs[2].read_text())
            if (
                not isinstance(generation, dict)
                or not isinstance(generation.get("beamformer"), str)
                or not generation["beamformer"]
            ):
                raise ValueError("generation.json must identify the reference callable")
            if (
                args.reference_tv.name
                != f"TVnr_{generation['base_case_id']}_BFW_gNB_CUPHY_s0.h5"
            ):
                raise ValueError(
                    "generation.json case does not match the reference TV filename"
                )
            report.update(generation_record=_identity(inputs[2]), generation=generation)
        report["groups"] = compare(args.reference_tv, args.cuda_output)
        report["passed"] = all(group["passed"] for group in report["groups"])
        status = 0 if report["passed"] else 1
    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        np.linalg.LinAlgError,
    ) as error:
        report["error"] = str(error)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for group in report["groups"]:
        print(
            f"MLBF_MI group={group['group']} prgs={group['prgs']} "
            f"reference={group['reference_mean_mi']:.9f} cuda={group['cuda_mean_mi']:.9f} "
            f"loss_percent={group['mi_loss_percent']:.6f} "
            f"result={'PASS' if group['passed'] else 'FAIL'}"
        )
    if "error" in report:
        print(f"MLBF_MI ERROR: {report['error']}", file=sys.stderr)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
