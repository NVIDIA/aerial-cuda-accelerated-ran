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

"""Explicit host-artifact boundary for combined SRS-to-BFW test vectors."""

from __future__ import annotations

import re
from pathlib import Path

import h5py
import numpy as np
import torch

from aerial_lls.runtime import ExecutionPolicy
from aerial_lls.srs.tables import SRS_BANDWIDTH_TABLE

from .config import BfwCaseConfig
from .workflow import BfwEstimateInput, build_synthetic_estimates

_HEST_NAME = re.compile(r"IND(\d+)_Hest")


def dependency_tv_ids(config: BfwCaseConfig) -> tuple[int, ...]:
    """Return the unique prerequisite SRS/ULMIX TV IDs for a BFW case."""

    values: set[int] = set()
    for group in config.groups:
        source = group.source_srs_tv
        if isinstance(source, tuple):
            values.update(source)
        elif source is not None:
            values.add(source)
    return tuple(sorted(values))


def requires_dependency_estimates(config: BfwCaseConfig) -> bool:
    return bool(dependency_tv_ids(config))


def _artifact_directory(root: Path | str) -> Path:
    selected = Path(root)
    nested = selected / "GPU_test_input"
    return nested if nested.is_dir() else selected


def _pdu_field(pdu: np.ndarray, name: str) -> int:
    if pdu.dtype.fields is None or name not in pdu.dtype.fields:
        raise ValueError(f"SRS dependency PDU is missing {name}")
    return int(np.asarray(pdu[name]).reshape(-1)[0])


def _complex_hdf_value(raw: np.ndarray) -> np.ndarray:
    fields = raw.dtype.fields
    if fields is not None and "re" in fields and "im" in fields:
        value = raw["re"] + 1j * raw["im"]
    else:
        value = raw
    if value.ndim > 1:
        value = np.transpose(value, tuple(reversed(range(value.ndim))))
    return np.asarray(value)


def _extend_srs_dependency_estimate_edges(
    pdu: np.ndarray | np.void,
    estimate_buffer: torch.Tensor,
    copied_prb_group_count: int,
    artifact: h5py.File,
    indication: int,
) -> None:
    """Extend copied SRS estimates across the authored valid PRB-group edges."""
    configuration_index = _pdu_field(pdu, "configIndex")
    bandwidth_index = _pdu_field(pdu, "bandwidthIndex")
    frequency_position = _pdu_field(pdu, "frequencyPosition")
    frequency_shift = _pdu_field(pdu, "frequencyShift")
    # Read for LLS schema parity; slot-zero placement is identical
    # for both sides of the authored hopping branch.
    _pdu_field(pdu, "frequencyHopping")
    l2_prg_size = _pdu_field(pdu, "prgSize")
    estimate_prg_size = 2 if l2_prg_size > 4 else l2_prg_size
    bandwidth_table = SRS_BANDWIDTH_TABLE[configuration_index]
    starting_resource_block = frequency_shift
    for bandwidth_level in range(bandwidth_index + 1):
        srs_bandwidth_prbs = bandwidth_table[2 * bandwidth_level]
        frequency_position_count = bandwidth_table[2 * bandwidth_level + 1]
        starting_resource_block += srs_bandwidth_prbs * (
            4 * frequency_position // srs_bandwidth_prbs % frequency_position_count
        )
    first_valid_prb_group = starting_resource_block // estimate_prg_size
    l2_estimate_name = f"IND{indication}_HestToL2"
    if l2_estimate_name in artifact and l2_prg_size <= 4:
        valid_prb_group_count = int(artifact[l2_estimate_name].shape[-1])
    else:
        valid_prb_group_count = (
            bandwidth_table[2 * bandwidth_index] // estimate_prg_size
        )
    if valid_prb_group_count > 0 and copied_prb_group_count:
        last_valid_prb_group = first_valid_prb_group + valid_prb_group_count - 1
        if first_valid_prb_group > 0:
            estimate_buffer[:first_valid_prb_group].copy_(
                estimate_buffer[first_valid_prb_group]
            )
        if last_valid_prb_group < copied_prb_group_count - 1:
            estimate_buffer[last_valid_prb_group + 1 : copied_prb_group_count].copy_(
                estimate_buffer[last_valid_prb_group]
            )
    if copied_prb_group_count and copied_prb_group_count < estimate_buffer.shape[0]:
        estimate_buffer[copied_prb_group_count:].copy_(
            estimate_buffer[copied_prb_group_count - 1]
        )


def _copy_artifact_estimate(
    path: Path, name: str, buffer_index: int, truth: list[torch.Tensor]
) -> None:
    if buffer_index < 0 or buffer_index >= len(truth):
        return
    indication = int(_HEST_NAME.fullmatch(name).group(1))
    with h5py.File(path, "r") as artifact:
        pdu = artifact[f"PDU{indication}"][()]
        estimate = _complex_hdf_value(artifact[name][()])
        target = truth[buffer_index]
        count = min(target.shape[0], estimate.shape[0])
        if estimate.shape[1] > target.shape[1] or estimate.shape[2] > target.shape[2]:
            raise ValueError(
                f"{path.name}:{name} shape {estimate.shape} exceeds BFW buffer "
                f"{tuple(target.shape)}"
            )
        converted = torch.as_tensor(
            estimate[:count], dtype=target.dtype, device=target.device
        )
        target[:count, : estimate.shape[1], : estimate.shape[2]].copy_(converted)
        _extend_srs_dependency_estimate_edges(
            pdu=pdu,
            estimate_buffer=target,
            copied_prb_group_count=count,
            artifact=artifact,
            indication=indication,
        )


def _load_artifact(
    path: Path,
    truth: list[torch.Tensor],
    filled: set[int],
    deferred: list[tuple[Path, str, int, int]],
) -> None:
    with h5py.File(path, "r") as artifact:
        names = sorted(
            (name for name in artifact if _HEST_NAME.fullmatch(name)),
            key=lambda name: int(_HEST_NAME.fullmatch(name).group(1)),
        )
        for name in names:
            indication = int(_HEST_NAME.fullmatch(name).group(1))
            pdu_name = f"PDU{indication}"
            if pdu_name not in artifact:
                continue
            pdu = artifact[pdu_name][()]
            rnti_index = _pdu_field(pdu, "RNTI") - 1
            chest_index = (
                _pdu_field(pdu, "srsChestBufferIndex")
                if pdu.dtype.fields and "srsChestBufferIndex" in pdu.dtype.fields
                else rnti_index
            )
            if rnti_index != chest_index:
                deferred.append((path, name, rnti_index, chest_index))
                continue
            _copy_artifact_estimate(path, name, rnti_index, truth)
            if 0 <= rnti_index < len(truth):
                filled.add(rnti_index)


def load_dependency_estimates(
    config: BfwCaseConfig,
    dependency_root: Path | str,
    policy: ExecutionPolicy,
) -> BfwEstimateInput:
    """Load accepted SRS/ULMIX estimates and transfer them to the BFW GPU.

    HDF5 is intentionally confined to this test-vector/oracle boundary.  The
    production entity path supplies the same ``BfwEstimateInput`` directly
    from committed shared GPU state and performs no file transfer.
    """

    tv_ids = dependency_tv_ids(config)
    if not tv_ids:
        return build_synthetic_estimates(config, policy)
    directory = _artifact_directory(dependency_root)
    base = build_synthetic_estimates(config, policy)
    if base.channel_truth is None:
        raise RuntimeError("synthetic BFW source did not provide channel truth")
    truth = [value.clone() for value in base.channel_truth]
    filled: set[int] = set()
    deferred: list[tuple[Path, str, int, int]] = []
    for tv_id in tv_ids:
        prefix = "TVnr_ULMIX_" if tv_id > 21000 else "TVnr_"
        matches = sorted(directory.glob(f"{prefix}{tv_id:04d}_gNB_FAPI_s*.h5"))
        if not matches:
            raise FileNotFoundError(
                f"SRS TV for BFW {tv_id} was not found in {directory}"
            )
        _load_artifact(matches[0], truth, filled, deferred)
    # Unshifted sources claim their buffers first, regardless of TV order.
    # A shifted source uses its chest buffer only while that buffer is free;
    # otherwise MATLAB retains the estimate at its original RNTI position.
    for path, name, rnti_index, chest_index in deferred:
        selected = (
            chest_index
            if 0 <= chest_index < len(truth) and chest_index not in filled
            else rnti_index
        )
        _copy_artifact_estimate(path, name, selected, truth)
        if 0 <= selected < len(truth):
            filled.add(selected)
    buffers = tuple(
        value[
            estimate.start_prb_group : estimate.start_prb_group
            + estimate.prb_group_count
        ]
        for value, estimate in zip(truth, config.estimate_buffers, strict=True)
    )
    return BfwEstimateInput(buffers, tuple(truth))


__all__ = [
    "dependency_tv_ids",
    "load_dependency_estimates",
    "requires_dependency_estimates",
]
