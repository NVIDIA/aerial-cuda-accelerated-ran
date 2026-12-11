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

"""Multi-PDU PUSCH artifact composition."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Iterator, Literal

import h5py
import numpy as np

from aerial_lls.artifacts.h5_projection import (
    MemoryH5Document,
    capture_h5_documents,
)
from aerial_lls.artifacts.serialization.hdf5_write_nv import (
    prepare_artifact_path,
)
from aerial_lls.fronthaul.compression import oran_compress
from aerial_lls.pusch.artifact_projection import project_pusch_receiver_artifacts
from aerial_lls.pusch.config import PuschCaseConfig
from aerial_lls.pusch.workflow import PuschMultiUeResult

from .pusch_fapi import write_pusch_fapi_core
from .pusch_gnb import write_pusch_gnb_core
from .pusch_host import (
    ArtifactCache as _ArtifactCache,
)
from .pusch_host import (
    alias_equal_tensors as _alias_equal_tensors,
)
from .pusch_multi_projection import (
    merge_ree_inverse_workspaces,
    merge_x72_workspaces,
)
from .pusch_schema import (
    _artifact_dmrs_positions,
    _structured_complex,
    _structured_complex_fp16,
)


def _replace_h5_dataset(artifact: Any, name: str, value: np.ndarray) -> None:
    if name in artifact:
        del artifact[name]
    artifact.create_dataset(name, data=value)


def _copy_h5_dataset(
    destination: Any,
    source: Any,
    source_name: str,
    destination_name: str,
) -> None:
    if destination_name in destination:
        del destination[destination_name]
    destination.create_dataset(destination_name, data=source[source_name][()])


def _without_structured_fields(
    value: np.ndarray, omitted: frozenset[str]
) -> np.ndarray:
    assert value.dtype.names is not None
    names = tuple(name for name in value.dtype.names if name not in omitted)
    dtype = np.dtype([(name, value.dtype.fields[name][0]) for name in names])
    result = np.zeros(value.shape, dtype=dtype)
    for name in names:
        result[name] = value[name]
    return result


def _complex_structured_sum(values: list[np.ndarray]) -> np.ndarray:
    all_two_dimensional = all(value.ndim == 2 for value in values)
    complex_values = []
    for value in values:
        current = value["re"].astype(np.float32) + 1j * value["im"].astype(np.float32)
        complex_values.append(current[None] if current.ndim == 2 else current)
    shape = tuple(
        max(value.shape[axis] for value in complex_values) for axis in range(3)
    )
    result = np.zeros(shape, dtype=np.complex64)
    for current in complex_values:
        slices = tuple(slice(0, size) for size in current.shape)
        result[slices] += current
    if all_two_dimensional and result.shape[0] == 1:
        result = result.squeeze(0)
    return _structured_complex(result)


def _complex_values(value: np.ndarray) -> np.ndarray:
    if value.dtype.fields:
        return value["re"].astype(np.float32) + 1j * value["im"].astype(np.float32)
    return np.asarray(value)


def _x72_dataset(handle: h5py.File) -> np.ndarray:
    """Read the compact post-equalizer grid retained by current MATLAB TVs."""

    return handle["X_ULPIA_input_fp16"][()]


def _concatenate_with_zero_padding(values: list[np.ndarray], axis: int) -> np.ndarray:
    """Concatenate MATLAB matrices after zero-padding their DMRS axes."""

    rank = values[0].ndim
    if any(value.ndim != rank for value in values):
        raise ValueError("artifact values must have the same rank")
    target = [max(value.shape[index] for value in values) for index in range(rank)]
    padded: list[np.ndarray] = []
    for value in values:
        widths = [(0, 0)] * rank
        for index, size in enumerate(target):
            if index == axis or value.shape[index] == size:
                continue
            widths[index] = (0, size - value.shape[index])
        padded.append(np.pad(value, widths))
    return np.concatenate(padded, axis=axis)


def _merge_single_pusch_group_ULPIA_workspaces(
    artifact: h5py.File,
    handles: list[h5py.File],
    layers: list[int],
) -> None:
    """Merge the single-group ULPIA grids and inverse-Ree layer slices."""
    x72_parts = [_complex_values(_x72_dataset(handle)) for handle in handles]
    x72 = np.zeros_like(x72_parts[0])
    ree_parts = [handle["Ree_inv_ULPIA_input"][()] for handle in handles]
    ree_inverse = np.zeros_like(ree_parts[0])
    offset = 0
    for count, x72_part, ree_part in zip(layers, x72_parts, ree_parts, strict=True):
        x72[offset : offset + count] = x72_part[:count]
        if ree_inverse.ndim == 4:
            ree_inverse[:, :, offset : offset + count] = ree_part[:, :, :count]
        else:
            ree_inverse[:, offset : offset + count] = ree_part[:, :count]
        offset += count
    _replace_h5_dataset(artifact, "X_ULPIA_input_fp16", _structured_complex_fp16(x72))
    _replace_h5_dataset(artifact, "Ree_inv_ULPIA_input", ree_inverse)


def _remove_collapsed_pusch_group_references(
    artifact: h5py.File,
    configs: tuple[PuschCaseConfig, ...],
) -> None:
    """Remove group-reference suffixes 1..N-1 after collapsing to one group."""
    group_bases = (
        "reference_ChEst_w_delay_est_H_LS_est_save",
        "reference_ChEst_w_delay_est_R1",
        "reference_ChEst_w_delay_est_delay_mean",
        "reference_ChEst_w_delay_est_shiftSeq",
        "reference_ChEst_w_delay_est_shiftSeq4",
        "reference_ChEst_w_delay_est_unShiftSeq",
        "reference_ChEst_w_delay_est_unShiftSeq4",
        "reference_Eq_coef",
        "reference_H_est",
        "reference_Ree",
        "reference_X_est",
        "reference_eqOutLLRs",
        "reference_nCov",
        "reference_rssi",
        "reference_rssiFull",
        "reference_rssi_ehq",
        "reference_cfoAngle",
        "reference_cfoEst",
        "reference_cfoEstHz",
        "reference_taEst",
        "reference_taEstMicroSec",
        "reference_taEstSec",
    )
    for index in range(1, len(configs)):
        for base in group_bases:
            name = f"{base}{index}"
            if name in artifact:
                del artifact[name]


def _write_multiple_pusch_group_parameters(
    artifact: h5py.File,
    handles: list[h5py.File],
    configs: tuple[PuschCaseConfig, ...],
    grouped: dict[int, list[int]],
) -> None:
    """Write ordered group rows and retain the last-group BBU-layer count."""
    group_lengths = [len(indices) for indices in grouped.values()]
    max_group_size = max(group_lengths)
    final_group_layers = sum(
        configs[index].allocation.layers for index in tuple(grouped.values())[-1]
    )
    gnb = artifact["gnb_pars"][()]
    gnb["nUserGroups"] = len(grouped)
    gnb["numTb"] = len(configs)
    gnb["numBbuLayers"] = final_group_layers
    _replace_h5_dataset(artifact, "gnb_pars", gnb)

    if max_group_size <= 1:
        ue_indices_dtype: object = "<u2"
    elif len(set(group_lengths)) > 1:
        ue_indices_dtype = h5py.vlen_dtype(np.dtype("<u2"))
    else:
        ue_indices_dtype = ("<u2", (max_group_size,))
    group_dtype = np.dtype(
        [
            ("nUes", "<u2"),
            ("UePrmIdxs", ue_indices_dtype),
            ("startPrb", "<u2"),
            ("nPrb", "<u2"),
            ("StartSymbolIndex", "u1"),
            ("NrOfSymbols", "u1"),
            ("prgSize", "<u2"),
            ("enablePerPrgChEst", "<u2"),
            ("dmrsSymLocBmsk", "<u2"),
            ("rssiSymLocBmsk", "<u2"),
            ("nUplinkStreams", "<f8"),
        ]
    )
    group_values = np.zeros((len(grouped),), dtype=group_dtype)
    for group_position, indices in enumerate(grouped.values()):
        source = handles[indices[0]]["ueGrp_pars"][0]
        group_values[group_position]["nUes"] = len(indices)
        if max_group_size <= 1:
            group_values[group_position]["UePrmIdxs"] = indices[0]
        elif len(set(group_lengths)) > 1:
            group_values[group_position]["UePrmIdxs"] = np.asarray(indices, dtype="<u2")
        else:
            group_values[group_position]["UePrmIdxs"][: len(indices)] = indices
        for name in group_dtype.names[2:-1]:
            group_values[group_position][name] = source[name]
        group_values[group_position]["nUplinkStreams"] = source["nUplinkStreams"]
    _replace_h5_dataset(artifact, "ueGrp_pars", group_values)


def _allocate_pusch_group_x72_workspace(
    handles: list[h5py.File],
    configs: tuple[PuschCaseConfig, ...],
    grouped: dict[int, list[int]],
) -> np.ndarray:
    """Allocate the shared ULPIA workspace with the original beam/antenna extent."""
    first_x72 = _complex_values(_x72_dataset(handles[0]))
    if first_x72.ndim == 2:
        first_x72 = first_x72[None]
    if configs[0].static_dynamic_beamforming_enabled:
        output_streams = max(
            first_x72.shape[0],
            max(
                configs[indices[0]].digital_beamforming_interfaces
                or sum(configs[index].allocation.layers for index in indices)
                for indices in grouped.values()
            ),
        )
    else:
        # Without static/dynamic beamforming LLS exposes the physical gNB
        # receive-antennas in X_ULPIA_input.  ``digBFInterfaces`` still carries
        # its template default (usually four) and must not truncate that
        # workspace for high-layer UEG cases such as U14.
        output_streams = first_x72.shape[0]
    x72 = np.zeros((output_streams, *first_x72.shape[1:]), dtype=np.complex64)
    return x72


def _merge_pusch_group_residual_errors(
    artifact: h5py.File,
    handles: list[h5py.File],
    configs: tuple[PuschCaseConfig, ...],
    indices: list[int],
    suffix: str,
) -> None:
    """Merge reported group residual errors without changing real/complex layout."""
    ree_values = [
        _reported_group_artifact_value(
            "reference_Ree0",
            handles[index]["reference_Ree0"][()],
            configs[index],
        )
        for index in indices
    ]
    ree = np.concatenate(
        [_complex_values(value) for value in ree_values],
        axis=2 if ree_values[0].ndim == 3 else 1,
    )
    _replace_h5_dataset(
        artifact,
        f"reference_Ree{suffix}",
        _structured_complex(ree)
        if any(value.dtype.fields for value in ree_values)
        else ree.astype("<f4"),
    )


def _merge_pusch_group_equalized_references(
    artifact: h5py.File,
    handles: list[h5py.File],
    indices: list[int],
    layers: list[int],
    suffix: str,
) -> None:
    """Merge equalized symbols and LLR references with singleton-layer handling."""
    x_est_values = []
    for index, count in zip(indices, layers, strict=True):
        value = handles[index]["reference_X_est0"][()]
        if count == 1:
            value = value[None]
        x_est_values.append(_complex_values(value))
    x_est = np.concatenate(x_est_values, axis=0)
    if x_est.shape[0] == 1:
        x_est = x_est.squeeze(0)
    _replace_h5_dataset(
        artifact,
        f"reference_X_est{suffix}",
        _structured_complex(x_est),
    )
    _replace_h5_dataset(
        artifact,
        f"reference_eqOutLLRs{suffix}",
        np.concatenate(
            [handles[index]["reference_eqOutLLRs0"][()] for index in indices],
            axis=2,
        ),
    )


def _copy_pusch_group_references(
    artifact: h5py.File,
    source: h5py.File,
    config: PuschCaseConfig,
    group_position: int,
    copied_group_names: tuple[str, ...],
    copied_destinations: dict[str, str],
) -> None:
    """Copy present reported group references with the original suffix mapping."""
    for source_name in copied_group_names:
        if source_name not in source:
            continue
        destination = copied_destinations.get(
            source_name, source_name[:-1] + "{group}"
        ).format(group=group_position)
        _replace_h5_dataset(
            artifact,
            destination,
            _reported_group_artifact_value(
                source_name,
                source[source_name][()],
                config,
            ),
        )


def _collapse_single_shared_group(
    artifact: h5py.File,
    handles: list[h5py.File],
    configs: tuple[PuschCaseConfig, ...],
) -> None:
    """Collapse per-UE writer parts into LLS's one-group MU-MIMO ABI."""

    layers = [config.allocation.layers for config in configs]
    total_layers = sum(layers)
    gnb = artifact["gnb_pars"][()]
    gnb["nUserGroups"] = 1
    gnb["numTb"] = len(configs)
    gnb["numBbuLayers"] = total_layers
    _replace_h5_dataset(artifact, "gnb_pars", gnb)

    first_group = handles[0]["ueGrp_pars"][()]
    group_dtype = np.dtype(
        [
            ("nUes", "<u2"),
            ("UePrmIdxs", "<u2", (len(configs),)),
            ("startPrb", "<u2"),
            ("nPrb", "<u2"),
            ("StartSymbolIndex", "u1"),
            ("NrOfSymbols", "u1"),
            ("prgSize", "<u2"),
            ("enablePerPrgChEst", "<u2"),
            ("dmrsSymLocBmsk", "<u2"),
            ("rssiSymLocBmsk", "<u2"),
            ("nUplinkStreams", "<f8"),
        ]
    )
    group = np.zeros((1,), dtype=group_dtype)
    group["nUes"] = len(configs)
    group["UePrmIdxs"] = np.arange(len(configs), dtype="<u2")
    for name in group_dtype.names[2:-1]:
        group[name] = first_group[name]
    group["nUplinkStreams"] = first_group[0]["nUplinkStreams"]
    _replace_h5_dataset(artifact, "ueGrp_pars", group)

    def structured_concat(name: str, axis: int) -> np.ndarray:
        values = [_complex_values(handle[name][()]) for handle in handles]
        return _structured_complex(np.concatenate(values, axis=axis))

    h_est_rank = handles[0]["reference_H_est0"].ndim
    h_est = structured_concat("reference_H_est0", 2 if h_est_rank == 4 else 1)
    _replace_h5_dataset(artifact, "reference_H_est0", h_est)
    _replace_h5_dataset(
        artifact,
        "reference_ChEst_w_delay_est_H_LS_est_save0",
        structured_concat(
            "reference_ChEst_w_delay_est_H_LS_est_save0",
            2
            if handles[0]["reference_ChEst_w_delay_est_H_LS_est_save0"].ndim == 4
            else 1,
        ),
    )
    _replace_h5_dataset(
        artifact,
        "reference_Eq_coef0",
        structured_concat("reference_Eq_coef0", 2),
    )
    ree_values = [handle["reference_Ree0"][()] for handle in handles]
    ree_complex = any(value.dtype.fields for value in ree_values)
    ree_axis = 2 if ree_values[0].ndim == 3 else 1
    ree = np.concatenate(
        [_complex_values(value) for value in ree_values], axis=ree_axis
    )
    _replace_h5_dataset(
        artifact,
        "reference_Ree0",
        _structured_complex(ree) if ree_complex else ree.astype("<f4"),
    )
    x_est_values = []
    for handle, count in zip(handles, layers, strict=True):
        value = handle["reference_X_est0"][()]
        if count == 1:
            value = value[None]
        x_est_values.append(_complex_values(value))
    _replace_h5_dataset(
        artifact,
        "reference_X_est0",
        _structured_complex(np.concatenate(x_est_values, axis=0)),
    )
    _replace_h5_dataset(
        artifact,
        "reference_eqOutLLRs0",
        np.concatenate(
            [handle["reference_eqOutLLRs0"][()] for handle in handles],
            axis=2,
        ),
    )

    _merge_single_pusch_group_ULPIA_workspaces(artifact, handles, layers)
    _copy_h5_dataset(
        destination=artifact,
        source=handles[0],
        source_name="reference_noiseVardB",
        destination_name="reference_noiseVardB",
    )

    _remove_collapsed_pusch_group_references(artifact, configs)


def _collapse_multiple_shared_groups(
    artifact: h5py.File,
    handles: list[h5py.File],
    configs: tuple[PuschCaseConfig, ...],
) -> None:
    """Assemble LLS's multi-UE references for several scheduled groups."""

    grouped = _pusch_group_layout(configs)
    if len(grouped) <= 1 or not any(len(indices) > 1 for indices in grouped.values()):
        raise ValueError("multiple shared PUSCH groups are required")

    _write_multiple_pusch_group_parameters(
        artifact=artifact, handles=handles, configs=configs, grouped=grouped
    )

    x72 = _allocate_pusch_group_x72_workspace(handles, configs, grouped)

    def structured_concat(indices: list[int], name: str, axis: int) -> np.ndarray:
        return _structured_complex(
            np.concatenate(
                [
                    _complex_values(
                        _reported_group_artifact_value(
                            name, handles[index][name][()], configs[index]
                        )
                    )
                    for index in indices
                ],
                axis=axis,
            )
        )

    copied_group_names = (
        "reference_nCov0",
        "reference_rssi0",
        "reference_rssiFull0",
        "reference_rssi_ehq0",
        "reference_ChEst_w_delay_est_R10",
        "reference_ChEst_w_delay_est_delay_mean0",
        "reference_ChEst_w_delay_est_shiftSeq0",
        "reference_ChEst_w_delay_est_shiftSeq40",
        "reference_ChEst_w_delay_est_unShiftSeq0",
        "reference_ChEst_w_delay_est_unShiftSeq40",
        "reference_cfoAngle0",
        "reference_cfoEst0",
        "reference_cfoEstHz0",
        "reference_taEst0",
        "reference_taEstMicroSec0",
        "reference_taEstSec0",
    )
    copied_destinations = {
        "reference_ChEst_w_delay_est_R10": "reference_ChEst_w_delay_est_R1{group}",
        "reference_ChEst_w_delay_est_shiftSeq40": "reference_ChEst_w_delay_est_shiftSeq4{group}",
        "reference_ChEst_w_delay_est_unShiftSeq40": "reference_ChEst_w_delay_est_unShiftSeq4{group}",
    }

    for group_position, indices in enumerate(grouped.values()):
        layers = [configs[index].allocation.layers for index in indices]
        first = indices[0]
        config = configs[first]
        suffix = str(group_position)
        h_rank = handles[first]["reference_H_est0"].ndim
        h_est = structured_concat(indices, "reference_H_est0", 2 if h_rank == 4 else 1)
        _replace_h5_dataset(artifact, f"reference_H_est{suffix}", h_est)
        ls_name = "reference_ChEst_w_delay_est_H_LS_est_save0"
        ls_rank = handles[first][ls_name].ndim
        _replace_h5_dataset(
            artifact,
            f"reference_ChEst_w_delay_est_H_LS_est_save{suffix}",
            structured_concat(indices, ls_name, 2 if ls_rank == 4 else 1),
        )
        _replace_h5_dataset(
            artifact,
            f"reference_Eq_coef{suffix}",
            structured_concat(indices, "reference_Eq_coef0", 2),
        )
        _merge_pusch_group_residual_errors(
            artifact=artifact,
            handles=handles,
            configs=configs,
            indices=indices,
            suffix=suffix,
        )
        _merge_pusch_group_equalized_references(
            artifact=artifact,
            handles=handles,
            indices=indices,
            layers=layers,
            suffix=suffix,
        )
        _copy_pusch_group_references(
            artifact,
            handles[first],
            configs[first],
            group_position,
            copied_group_names,
            copied_destinations,
        )

        start_prb = config.allocation.bwp_start + config.allocation.rb_start
        stop_prb = start_prb + config.allocation.rb_size
        start_sc, stop_sc = 12 * start_prb, 12 * stop_prb
        layer_offset = 0
        for index, count in zip(indices, layers, strict=True):
            x72_part = _complex_values(_x72_dataset(handles[index]))
            if x72_part.ndim == 2:
                x72_part = x72_part[None]
            x72[layer_offset : layer_offset + count, :, start_sc:stop_sc] = x72_part[
                :count, :, start_sc:stop_sc
            ]
            layer_offset += count

    _replace_h5_dataset(artifact, "X_ULPIA_input_fp16", _structured_complex_fp16(x72))
    _replace_h5_dataset(
        artifact,
        "reference_noiseVardB",
        _concatenate_with_zero_padding(
            [
                handles[indices[0]]["reference_noiseVardB"][()]
                for indices in grouped.values()
            ],
            0,
        ),
    )


def _reported_group_artifact_value(
    name: str, value: np.ndarray, config: PuschCaseConfig
) -> np.ndarray:
    """Project internal multi-DMRS state onto LLS's reported group ABI."""

    positions = _artifact_dmrs_positions(config)
    if name == "reference_Eq_coef0" and value.ndim == 4:
        return value[..., :positions]
    if name == "reference_Ree0" and value.ndim == 3:
        selected = value[:positions]
        return selected[0] if positions == 1 else selected
    if (
        name
        in {
            "reference_taEst0",
            "reference_taEstMicroSec0",
            "reference_taEstSec0",
        }
        and value.ndim == 2
    ):
        return value[:, :positions]
    return value


@contextmanager
def _pusch_parts(
    path: Path,
    configs: tuple[PuschCaseConfig, ...],
    result: PuschMultiUeResult,
    ndis: tuple[int, ...],
    *,
    kind: Literal["gnb", "fapi"],
    artifact_cache: _ArtifactCache | None = None,
    early_harq_enabled: bool = True,
) -> Iterator[tuple[list[MemoryH5Document], MemoryH5Document]]:
    """Build cached per-PDU inputs for the established aggregate merger."""

    artifact_cache = {} if artifact_cache is None else artifact_cache
    if kind == "gnb":
        _alias_equal_tensors(
            tuple(
                user.physical_receive_grid
                if user.physical_receive_grid is not None
                else user.receiver.receive_grid
                for user in result.users
            ),
            artifact_cache,
        )
    part_paths = tuple(
        Path(f"aerial_lls-pusch-{kind}-pdu{index}.h5") for index in range(len(configs))
    )
    with capture_h5_documents() as captured_parts:
        for index, (part, config, user, ndi) in enumerate(
            zip(part_paths, configs, result.users, ndis, strict=True)
        ):
            if kind == "gnb":
                write_pusch_gnb_core(
                    part,
                    config,
                    user,
                    new_data_indicator=ndi,
                    _artifact_cache=artifact_cache,
                    _include_slot_shared=index == len(configs) - 1,
                    early_harq_enabled=early_harq_enabled,
                )
            else:
                write_pusch_fapi_core(
                    part,
                    config,
                    user,
                    new_data_indicator=ndi,
                    harq_process_id=config.harq_process_id,
                    include_prach=not config.channel.time_domain,
                    ue_count=len(configs),
                    _artifact_cache=artifact_cache,
                    _include_slot_shared=index == 0,
                    early_harq_enabled=early_harq_enabled,
                )
    if len(captured_parts) != len(part_paths):
        raise RuntimeError("PUSCH component projection is incomplete")
    handles = list(captured_parts)
    template_index = -1 if kind == "gnb" else 0
    output = captured_parts[template_index].clone(path)
    try:
        yield handles, output
    except BaseException:
        output.close()
        for handle in handles:
            handle.close()
        raise
    else:
        output.write_to(path)
        output.close()
        for handle in handles:
            handle.close()


def _pusch_group_layout(configs):
    """Resolve ordered UE groups before any multi-PDU serialization."""
    grouped: dict[int, list[int]] = {}
    for index, config in enumerate(configs):
        grouped.setdefault(config.ue_group_index, []).append(index)
    return grouped


def _write_pusch_multi_slot_parameters(
    artifact: h5py.File,
    handles: list[h5py.File],
    configs: tuple[PuschCaseConfig, ...],
    grouped: dict[int, list[int]],
) -> None:
    """Write slot, group and transport-block rows in original PDU order."""
    gnb = artifact["gnb_pars"][()]
    gnb["nUserGroups"] = len(grouped)
    gnb["numTb"] = len(configs)
    gnb["enableDftSOfdm"] = int(any(config.transform_precoding for config in configs))
    _replace_h5_dataset(artifact, "gnb_pars", gnb)

    group_values = []
    tb_values = []
    for index, handle in enumerate(handles):
        group = handle["ueGrp_pars"][()]
        group["UePrmIdxs"] = index
        group_values.append(group)
        tb_values.append(handle["tb_pars"][()])
    _replace_h5_dataset(artifact, "ueGrp_pars", np.concatenate(group_values))
    _replace_h5_dataset(artifact, "tb_pars", np.concatenate(tb_values))


def _merge_pusch_multi_shared_workspaces(
    artifact: h5py.File,
    handles: list[h5py.File],
    configs: tuple[PuschCaseConfig, ...],
) -> None:
    """Merge shared grids and retain the final PDU inverse-noise value."""
    final_noise = handles[-1]["Noise_pwr"][()]
    max_noise_prbs = max(config.allocation.rb_size for config in configs)
    if final_noise.ndim == 3:
        final_noise = np.repeat(final_noise[:1], max_noise_prbs, axis=0)
    _replace_h5_dataset(artifact, "Noise_pwr", final_noise)

    x72 = _complex_structured_sum([_x72_dataset(handle) for handle in handles])
    x72_fp16 = np.empty(
        x72.shape,
        dtype=np.dtype([("re", "<f2"), ("im", "<f2")]),
    )
    x72_fp16["re"] = x72["re"].astype(np.float16)
    x72_fp16["im"] = x72["im"].astype(np.float16)
    _replace_h5_dataset(artifact, "X_ULPIA_input_fp16", x72_fp16)
    _replace_h5_dataset(
        artifact,
        "Ree_inv_ULPIA_input",
        merge_ree_inverse_workspaces(handles, configs),
    )


def _copy_pusch_multi_receiver_references(
    artifact: h5py.File,
    handles: list[h5py.File],
    configs: tuple[PuschCaseConfig, ...],
    multiple_shared_groups: bool,
) -> None:
    """Copy PDU references and preserve separate/shared group naming."""
    per_pdu = {
        "cbErr0": "cbErr{index}",
        "reference_TbCbs_est0": "reference_TbCbs_est{index}",
        "reference_foCompensationBuffer0": "reference_foCompensationBuffer{index}",
        "reference_foCompensationBufferOutput0": "reference_foCompensationBufferOutput{index}",
    }
    per_group = {
        "reference_H_est0": "reference_H_est{index}",
        "reference_Eq_coef0": "reference_Eq_coef{index}",
        "reference_X_est0": "reference_X_est{index}",
        "reference_Ree0": "reference_Ree{index}",
        "reference_eqOutLLRs0": "reference_eqOutLLRs{index}",
        "reference_nCov0": "reference_nCov{index}",
        "reference_rssi0": "reference_rssi{index}",
        "reference_rssiFull0": "reference_rssiFull{index}",
        "reference_rssi_ehq0": "reference_rssi_ehq{index}",
        "reference_cfoAngle0": "reference_cfoAngle{index}",
        "reference_cfoEstHz0": "reference_cfoEstHz{index}",
        "reference_taEst0": "reference_taEst{index}",
        "reference_taEstMicroSec0": "reference_taEstMicroSec{index}",
        "reference_taEstSec0": "reference_taEstSec{index}",
        "reference_cfoEst0": "reference_cfoEst{index}",
        "reference_ChEst_w_delay_est_H_LS_est_save0": "reference_ChEst_w_delay_est_H_LS_est_save{index}",
        "reference_ChEst_w_delay_est_R10": "reference_ChEst_w_delay_est_R1{index}",
        "reference_ChEst_w_delay_est_delay_mean0": "reference_ChEst_w_delay_est_delay_mean{index}",
        "reference_ChEst_w_delay_est_shiftSeq0": "reference_ChEst_w_delay_est_shiftSeq{index}",
        "reference_ChEst_w_delay_est_shiftSeq40": "reference_ChEst_w_delay_est_shiftSeq4{index}",
        "reference_ChEst_w_delay_est_unShiftSeq0": "reference_ChEst_w_delay_est_unShiftSeq{index}",
        "reference_ChEst_w_delay_est_unShiftSeq40": "reference_ChEst_w_delay_est_unShiftSeq4{index}",
    }
    for index, handle in enumerate(handles):
        selected = (
            per_pdu
            if multiple_shared_groups
            else {
                **per_pdu,
                **per_group,
            }
        )
        for source_name, destination_pattern in selected.items():
            if source_name in handle:
                destination_name = destination_pattern.format(index=index)
                value = _reported_group_artifact_value(
                    source_name, handle[source_name][()], configs[index]
                )
                _replace_h5_dataset(artifact, destination_name, value)


def _merge_pusch_multi_rate_recovery(
    artifact: h5py.File,
    handles: list[h5py.File],
) -> None:
    """Carry the last data PDU rate-recovery buffer through UCI-only PDUs."""
    prior_rm_output: np.ndarray | None = None
    for index, handle in enumerate(handles):
        value = handle["reference_rmOutLLRs0"][()]
        if value.size:
            prior_rm_output = value
        elif prior_rm_output is not None:
            value = prior_rm_output
        _replace_h5_dataset(artifact, f"reference_rmOutLLRs{index}", value)


def _merge_pusch_multi_uci_llr_workspaces(
    artifact: h5py.File,
    handles: list[h5py.File],
) -> None:
    """Rebuild independent dense UCI/SCH LLR namespaces and first HARQ block."""
    uci_workspace_bases = (
        "reference_harqLLRs0",
        "reference_csi1LLRs0",
        "reference_csi2LLRs0",
        "reference_schLLRs0",
    )
    for name in tuple(artifact):
        if any(
            name.startswith(base[:-1]) and name[len(base) - 1 :].isdigit()
            for base in uci_workspace_bases
        ):
            del artifact[name]
    uci_indices = {name: 0 for name in uci_workspace_bases}
    first_harq_source: h5py.File | None = None
    for handle in handles:
        for source_name in uci_workspace_bases:
            if source_name in handle:
                uci_index = uci_indices[source_name]
                destination_name = source_name[:-1] + str(uci_index)
                _copy_h5_dataset(
                    destination=artifact,
                    source=handle,
                    source_name=source_name,
                    destination_name=destination_name,
                )
                uci_indices[source_name] += 1
        if first_harq_source is None and "reference_firstHarqUciCb" in handle:
            first_harq_source = handle
    if first_harq_source is not None:
        _copy_h5_dataset(
            destination=artifact,
            source=first_harq_source,
            source_name="reference_firstHarqUciCb",
            destination_name="reference_firstHarqUciCb",
        )


def _merge_pusch_multi_uci_payloads(
    artifact: h5py.File,
    handles: list[h5py.File],
) -> None:
    """Concatenate UCI payload/DTX arrays with original absent-PDU padding."""
    for name, empty_width in (
        ("reference_uciPayloads", 0),
        ("reference_uciDTXs", 3),
    ):
        if not any(name in handle for handle in handles):
            continue
        values = []
        for handle in handles:
            if name in handle:
                values.append(handle[name][()])
            elif empty_width:
                values.append(np.zeros((1, empty_width), dtype="u1"))
        if values:
            _replace_h5_dataset(artifact, name, np.concatenate(values, axis=1))


def _merge_pusch_multi_uci_crc_flags(
    artifact: h5py.File,
    handles: list[h5py.File],
    configs: tuple[PuschCaseConfig, ...],
) -> None:
    """Reserve CRC flags for every scheduled UCI payload longer than 11 bits."""
    crc_flags = []
    for config, handle in zip(configs, handles, strict=True):
        count = sum(
            (
                config.harq_ack_bit_length > 11,
                config.csi_part1_bit_length > 11,
                config.csi_part2_bit_length > 11,
            )
        )
        if count:
            # LLS reserves one CRC flag for every UCI payload
            # longer than 11 bits, even when the translated
            # per-PDU decoder result omitted its local flag array.
            value = np.zeros(count, dtype="u1")
            if "reference_uciCrcFlags" in handle:
                source = handle["reference_uciCrcFlags"][()].reshape(-1)[:count]
                value[: source.size] = source
            crc_flags.append(value)
    if any(
        config.harq_ack_bit_length
        or config.csi_part1_bit_length
        or config.csi_part2_bit_length
        for config in configs
    ):
        value = np.concatenate(crc_flags) if crc_flags else np.asarray([0], dtype="u1")
        _replace_h5_dataset(artifact, "reference_uciCrcFlags", value.reshape(1, -1))


def _merge_pusch_multi_uci_buffer_offsets(
    artifact: h5py.File,
    handles: list[h5py.File],
    configs: tuple[PuschCaseConfig, ...],
) -> None:
    """Offset each PDU UCI payload and CRC references within the slot buffers."""
    payload_byte_offset = 0
    crc_flag_offset = 0
    offset_rows = []
    for config, handle in zip(configs, handles, strict=True):
        value = handle["ue_refBufferOffsets"][()].copy()
        row = value[0]
        if row["nHarqBytes"]:
            row["harqPayloadByteOffset"] += payload_byte_offset
            if config.harq_ack_bit_length > 11:
                row["harqCrcFlagOffset"] += crc_flag_offset
        if row["nCsi1Bytes"]:
            row["csi1PayloadByteOffset"] += payload_byte_offset
            if config.csi_part1_bit_length > 11:
                row["csi1CrcFlagOffset"] += crc_flag_offset
        if row["nCsi2Bytes"]:
            row["csi2PayloadByteOffset"] += payload_byte_offset
            if config.csi_part2_bit_length > 11:
                row["csi2CrcFlagOffset"] += crc_flag_offset
        payload_byte_offset += int(
            row["nHarqBytes"] + row["nCsi1Bytes"] + row["nCsi2Bytes"]
        )
        crc_flag_offset += sum(
            (
                config.harq_ack_bit_length > 11,
                config.csi_part1_bit_length > 11,
                config.csi_part2_bit_length > 11,
            )
        )
        offset_rows.append(value)
    _replace_h5_dataset(
        artifact,
        "ue_refBufferOffsets",
        np.concatenate(offset_rows),
    )


def _merge_pusch_multi_receiver_measurements(
    artifact: h5py.File,
    handles: list[h5py.File],
) -> None:
    """Merge receiver measurements and retain MATLAB real-valued CFO semantics."""
    last_cfo = handles[-1]["reference_cfoEst"][()]
    if (
        last_cfo.dtype.fields is not None
        and {"re", "im"}.issubset(last_cfo.dtype.fields)
        and np.all(last_cfo["im"] == 0)
    ):
        # LLS's final unsuffixed multi-PDU CFO reference follows
        # MATLAB ``isreal`` semantics: exp(-1i*0) is serialized as
        # a real single even though per-PDU references are complex.
        last_cfo = last_cfo["re"].astype("<f4")
    _replace_h5_dataset(
        artifact,
        "reference_cfoEst",
        last_cfo,
    )

    concatenate_axis = {
        "tb_data": 0,
        "tb_payload": 0,
        "reference_derateCbsIndices": 1,
        "reference_derateCbsIndicesSizes": 1,
        "tbErr": 0,
        "reference_uci_pars": 0,
        "StartPrb": 1,
        "reference_rsrpdB": 1,
        "reference_rsrpdB_ehq": 1,
        "reference_noiseVardB": 0,
        "reference_noiseVardBPerUe": 1,
        "reference_sinrdB": 1,
        "reference_sinrdB_ehq": 1,
        "reference_postEqNoiseVardB": 1,
        "reference_postEqNoiseVardBvec": 1,
        "reference_postEqSinrdB": 1,
        "reference_postEqSinrdBVec": 1,
        "reference_cfoEstHzPerUe": 1,
        "reference_taEstMicroSecPerUe": 1,
        "reference_uciHarqDetStatus": 1,
        "reference_uciCsi1DetStatus": 1,
        "reference_uciCsi2DetStatus": 1,
    }
    for name, axis in concatenate_axis.items():
        if all(name in handle for handle in handles):
            _replace_h5_dataset(
                artifact,
                name,
                _concatenate_with_zero_padding(
                    [handle[name][()] for handle in handles], axis
                ),
            )
    if all("reference_ldpcNumItr" in handle for handle in handles):
        iterations = [handle["reference_ldpcNumItr"][()] for handle in handles]
        max_code_blocks = max(value.shape[0] for value in iterations)
        padded = [
            np.pad(
                value,
                ((0, max_code_blocks - value.shape[0]), (0, 0)),
            )
            for value in iterations
        ]
        _replace_h5_dataset(
            artifact,
            "reference_ldpcNumItr",
            np.concatenate(padded, axis=1),
        )


def _remove_pusch_fapi_pdu_records(
    artifact: h5py.File,
) -> None:
    """Remove numbered PDU and indication records from the aggregate template."""
    for name in tuple(artifact):
        if name.startswith(("PDU", "IND")):
            prefix = "PDU" if name.startswith("PDU") else "IND"
            suffix = name[len(prefix) :]
            if suffix and suffix.split("_", 1)[0].isdigit():
                del artifact[name]


def _copy_pusch_fapi_pdu(
    artifact: h5py.File,
    handle: h5py.File,
    configs: tuple[PuschCaseConfig, ...],
    index: int,
    number: int,
    indication_number: int,
) -> None:
    """Copy one PDU with aggregate UE, indication and final-PDU field values."""
    pdu_prefix = "PDU1"
    for source_name in tuple(handle):
        if not (source_name == pdu_prefix or source_name.startswith(pdu_prefix + "_")):
            continue
        target = source_name.replace(pdu_prefix, f"PDU{number}", 1)
        if source_name == "PDU1":
            value = handle[source_name][()]
            # FAPI pduIndex is the scheduler-provided value;
            # LLS leaves it at zero for this case family.
            value["pduIndex"] = 0
            value["idxUeg"] = configs[index].ue_group_index
            value["idxUE"] = configs[index].ue_index
            value["puschPduIdx"] = number
            value["lastPuschPdu"] = int(number == len(configs))
            value["idxInd"] = indication_number
            if number != len(configs):
                value = _without_structured_fields(
                    value,
                    frozenset(
                        {
                            "lowPaprGroupNumber",
                            "lowPaprSequenceNumber",
                        }
                    ),
                )
            _replace_h5_dataset(artifact, target, value)
        else:
            _copy_h5_dataset(
                destination=artifact,
                source=handle,
                source_name=source_name,
                destination_name=target,
            )


def _copy_pusch_fapi_indications(
    artifact: h5py.File,
    handle: h5py.File,
    number: int,
    indication_number: int,
) -> int:
    """Copy numerically ordered local indications and return the next slot index."""
    local_indications = sorted(
        int(name[3:])
        for name in handle
        if name.startswith("IND")
        and name[3:].isdigit()
        and handle[name].dtype.names is not None
    )
    for local_number in local_indications:
        source_prefix = f"IND{local_number}"
        target_prefix = f"IND{indication_number}"
        for source_name in tuple(handle):
            if not (
                source_name == source_prefix
                or source_name.startswith(source_prefix + "_")
            ):
                continue
            target = source_name.replace(source_prefix, target_prefix, 1)
            if source_name == source_prefix:
                value = handle[source_name][()]
                value["idxPdu"] = number
                _replace_h5_dataset(artifact, target, value)
            else:
                _copy_h5_dataset(
                    destination=artifact,
                    source=handle,
                    source_name=source_name,
                    destination_name=target,
                )
        indication_number += 1
    return indication_number


def _merge_pusch_fapi_timelines(
    artifact: h5py.File,
    handles: list[h5py.File],
) -> None:
    """Retain the first early-HARQ timeline and remove an unused second timeline."""
    early_handle = next(
        (
            handle
            for handle in handles
            if "PDU1" in handle and int(handle["PDU1"]["isEarlyHarq"][0])
        ),
        None,
    )
    _replace_h5_dataset(
        artifact,
        "nTimelines",
        np.asarray([[2 if early_handle is not None else 1]], dtype="<u4"),
    )
    if early_handle is not None and "Timeline_1" in early_handle:
        _copy_h5_dataset(
            destination=artifact,
            source=early_handle,
            source_name="Timeline_1",
            destination_name="Timeline_1",
        )
    elif "Timeline_1" in artifact:
        del artifact["Timeline_1"]


def write_pusch_gnb_core_multi(
    destination: Path | str,
    configs: tuple[PuschCaseConfig, ...],
    result: PuschMultiUeResult,
    *,
    new_data_indicators: tuple[int, ...] | None = None,
    _artifact_cache: _ArtifactCache | None = None,
    early_harq_enabled: bool = True,
) -> Path:
    """Assemble the LLS multi-PDU gNB ABI from exact per-PDU results."""

    if len(configs) != len(result.users) or not configs:
        raise ValueError("multi-UE PUSCH artifact inputs do not align")
    ndis = new_data_indicators or (1,) * len(configs)
    if len(ndis) != len(configs):
        raise ValueError("multi-UE PUSCH NDI count does not align")
    grouped = _pusch_group_layout(configs)
    multiple_shared_groups = len(grouped) > 1 and any(
        len(indices) > 1 for indices in grouped.values()
    )
    path = prepare_artifact_path(destination)
    # Legacy unsuffixed references and shared scalar workspaces retain the
    # values from the final PDU processed by detPusch.
    with _pusch_parts(
        path,
        configs,
        result,
        ndis,
        kind="gnb",
        artifact_cache=_artifact_cache,
        early_harq_enabled=early_harq_enabled,
    ) as (handles, output):
        try:
            with nullcontext(output) as artifact:
                _write_pusch_multi_slot_parameters(artifact, handles, configs, grouped)
                # LLS sizes the unsuffixed workspace to the widest scheduled
                # PDU, but its scalar inverse-noise value is left from the
                # final PDU processed by detPusch.
                _merge_pusch_multi_shared_workspaces(artifact, handles, configs)

                _copy_pusch_multi_receiver_references(
                    artifact=artifact,
                    handles=handles,
                    configs=configs,
                    multiple_shared_groups=multiple_shared_groups,
                )

                # detPusch reuses one rate-recovery workspace across PDUs.
                # A UCI-only PDU leaves the prior data PDU's buffer intact.
                _merge_pusch_multi_rate_recovery(artifact, handles)

                # LLS numbers HARQ, CSI1, CSI2, and SCH LLR workspaces with
                # independent dense counters.  The initial artifact belongs
                # to the final PDU, so remove its local ``...0`` workspaces
                # before reconstructing the slot-wide namespace.
                _merge_pusch_multi_uci_llr_workspaces(artifact, handles)

                _merge_pusch_multi_uci_payloads(artifact, handles)

                _merge_pusch_multi_uci_crc_flags(artifact, handles, configs)

                _merge_pusch_multi_uci_buffer_offsets(artifact, handles, configs)

                _merge_pusch_multi_receiver_measurements(artifact, handles)
                if len(grouped) == 1:
                    _collapse_single_shared_group(artifact, handles, configs)
                elif multiple_shared_groups:
                    _collapse_multiple_shared_groups(artifact, handles, configs)
        finally:
            for handle in handles:
                handle.close()
    return path


def write_pusch_fapi_core_multi(
    destination: Path | str,
    configs: tuple[PuschCaseConfig, ...],
    result: PuschMultiUeResult,
    *,
    new_data_indicators: tuple[int, ...] | None = None,
    _artifact_cache: _ArtifactCache | None = None,
    early_harq_enabled: bool = True,
) -> Path:
    """Assemble LLS's multi-PDU FAPI TV from the shared GPU result."""

    if len(configs) != len(result.users) or not configs:
        raise ValueError("multi-UE PUSCH artifact inputs do not align")
    ndis = new_data_indicators or (1,) * len(configs)
    if len(ndis) != len(configs):
        raise ValueError("multi-UE PUSCH NDI count does not align")
    path = prepare_artifact_path(destination)
    with _pusch_parts(
        path,
        configs,
        result,
        ndis,
        kind="fapi",
        artifact_cache=_artifact_cache,
        early_harq_enabled=early_harq_enabled,
    ) as (handles, output):
        try:
            with nullcontext(output) as artifact:
                _replace_h5_dataset(
                    artifact,
                    "nPdu",
                    np.asarray([[len(configs)]], dtype="<u4"),
                )
                _remove_pusch_fapi_pdu_records(artifact)
                indication_number = 1
                for index, handle in enumerate(handles):
                    number = index + 1
                    _copy_pusch_fapi_pdu(
                        artifact=artifact,
                        handle=handle,
                        configs=configs,
                        index=index,
                        number=number,
                        indication_number=indication_number,
                    )
                    indication_number = _copy_pusch_fapi_indications(
                        artifact=artifact,
                        handle=handle,
                        number=number,
                        indication_number=indication_number,
                    )
                _merge_pusch_fapi_timelines(artifact, handles)
                if configs[0].static_dynamic_beamforming_enabled:
                    # LLS creates the shared dynamic-beamforming table after
                    # configuring every UE, so its Threefry stream belongs to
                    # the final UE rather than PDU1.
                    _copy_h5_dataset(
                        destination=artifact,
                        source=handles[-1],
                        source_name="DBT_real",
                        destination_name="DBT_real",
                    )
                    _copy_h5_dataset(
                        destination=artifact,
                        source=handles[-1],
                        source_name="DBT_imag",
                        destination_name="DBT_imag",
                    )
                x72 = merge_x72_workspaces(
                    handles,
                    configs,
                    projected_values=tuple(
                        project_pusch_receiver_artifacts(config, user).x72_input_h5
                        for config, user in zip(configs, result.users, strict=True)
                    ),
                )
                _replace_h5_dataset(
                    artifact,
                    "X_ULPIA_input_fp16",
                    _structured_complex_fp16(x72),
                )
                _replace_h5_dataset(
                    artifact,
                    "Ree_inv_ULPIA_input",
                    merge_ree_inverse_workspaces(handles, configs),
                )
                x72_internal = x72.T if x72.ndim == 2 else x72.transpose(2, 1, 0)
                compressed, _ = oran_compress(
                    x72_internal,
                    1,
                    maximum_resource_elements=configs[0].carrier.subcarriers,
                )
                _replace_h5_dataset(
                    artifact, "X_ULPIA_input_cSamples_bfp14", compressed[0].T
                )
                _replace_h5_dataset(
                    artifact, "X_ULPIA_input_cSamples_bfp9", compressed[1].T
                )
        finally:
            for handle in handles:
                handle.close()
    return path
