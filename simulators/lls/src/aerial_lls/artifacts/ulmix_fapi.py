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

"""Mixed-slot FAPI metadata normalization after channel serialization."""

from __future__ import annotations

import re

import h5py
import numpy as np

from aerial_lls.sim.slots.ulmix_config import UlMixCaseConfig as _UlMixCaseConfig
from aerial_lls.sim.slots.uplink import UlMixCaseResult


def _post_update_carrier_ports(scenario: object) -> tuple[int, int]:
    """Resolve LLS's second ``updateCarrier`` pass for FAPI metadata."""

    antennas = int(scenario.physical_gnb_antennas)  # type: ignore[attr-defined]
    if not scenario.enable_dynamic_beamforming:  # type: ignore[attr-defined]
        ports = scenario.cell_config_ports  # type: ignore[attr-defined]
        resolved = antennas if ports is None else int(ports)
        return resolved, resolved
    tx = scenario.num_tx_ports  # type: ignore[attr-defined]
    rx = scenario.num_rx_ports  # type: ignore[attr-defined]
    return (
        antennas if tx is None else int(tx),
        antennas if rx is None else int(rx),
    )


def _static_fronthaul_ports(
    scenario: object, *, post_update_carrier_ports: bool
) -> tuple[int, int]:
    """Resolve the MATLAB path-specific carrier state for static-BF FAPI.

    Direct static-BF ULMIX cases retain the authored 16-port fronthaul state.
    BFW-dependency rows run the later carrier update and expose its physical
    port count.  Dynamic beamforming also exposes its asymmetric live port
    counts regardless of which catalog selected the case.
    """

    if (
        scenario.enable_dynamic_beamforming  # type: ignore[attr-defined]
        or post_update_carrier_ports
    ):
        return _post_update_carrier_ports(scenario)
    return 16, 16


def _without_structured_field(
    value: np.ndarray,
    field: str,
) -> np.ndarray:
    names = value.dtype.names or ()
    if field not in names:
        return value
    fields = [(name, value.dtype.fields[name][0]) for name in names if name != field]
    reduced = np.empty(value.shape, dtype=np.dtype(fields))
    for name in reduced.dtype.names or ():
        reduced[name] = value[name]
    return reduced


def _trim_main_fapi_grid(handle: h5py.File, port_count: int) -> None:
    """Match LLS's dynamic-BF projection of only the main UL FAPI grid.

    The SRS and PRACH side grids intentionally retain all physical antennas.
    ``saveTV_FAPI`` receives the dynamically beamformed main grid, so its
    floating, compressed, and fixed-point datasets are simple prefixes of the
    pre-projection serialization.
    """

    if "X_tf" not in handle or handle["X_tf"].shape[0] <= port_count:
        return
    physical_ports = int(handle["X_tf"].shape[0])
    if physical_ports % port_count:
        raise ValueError(
            f"main FAPI grid ports {physical_ports} are not divisible by "
            f"authored ports {port_count}"
        )
    ratio = physical_ports // port_count
    for name in (
        "X_tf",
        "X_tf_fp16",
        "X_tf_cSamples_bfp14",
        "X_tf_cSamples_bfp9",
        "X_tf_fx",
    ):
        if name not in handle:
            continue
        dataset = handle[name]
        value = dataset[()]
        axis = value.ndim - 1 if name == "X_tf_fx" else 0
        length = value.shape[axis]
        if length % ratio:
            raise ValueError(
                f"{name} length {length} is not divisible by port ratio {ratio}"
            )
        slices = [slice(None)] * value.ndim
        slices[axis] = slice(0, length // ratio)
        trimmed = value[tuple(slices)]
        del handle[name]
        handle.create_dataset(name, data=trimmed)


def _apply_ulmix_fapi_cell_config(
    handle: h5py.File, result: UlMixCaseResult, scenario: _UlMixCaseConfig
) -> None:
    """Apply negative-mode, carrier-port, antenna and DMRS cell metadata."""
    cell = handle["Cell_Config"][()]
    cell["negTV_enable"] = (
        scenario.negative_mode
        if scenario.negative_mode
        else int(bool(scenario.negative_pdu_fields or scenario.negative_ro_fields))
    )
    if scenario.n_antennas_srs is not None:
        cell["numRxAntSrs"] = scenario.n_antennas_srs
    if scenario.cell_config_ports is not None:
        cell["numTxPort"] = scenario.cell_config_ports
        cell["numRxPort"] = scenario.cell_config_ports
    if scenario.enable_dynamic_beamforming and scenario.num_tx_ports is not None:
        cell["numTxPort"] = scenario.num_tx_ports
    if scenario.enable_dynamic_beamforming and scenario.num_rx_ports is not None:
        cell["numRxPort"] = scenario.num_rx_ports
    if scenario.enable_dynamic_beamforming:
        cell["enable_dynamic_BF"] = 1
        if result.pusch is not None:
            antennas = scenario.physical_gnb_antennas
            cell["numTxAnt"] = antennas
            cell["numRxAnt"] = antennas
    if scenario.dmrs_type_a_position is not None:
        cell["dmrsTypeAPos"] = scenario.dmrs_type_a_position
    handle["Cell_Config"][...] = cell


def _apply_ulmix_fapi_slot_metadata(
    handle: h5py.File, result: UlMixCaseResult, scenario: _UlMixCaseConfig
) -> None:
    """Apply slot/frame indices, dynamic PDU interfaces and compression width."""
    slot_in_frame = scenario.slot_index
    carriers = (
        result.pucch.config.carrier
        if result.pucch is not None
        else result.srs.config.carrier
        if result.srs is not None
        else None
    )
    if carriers is not None:
        slot_in_frame %= int(carriers.slots_per_frame)
    if result.srs is not None and "SFN" in handle:
        handle["SFN"][...] = np.asarray(
            [[result.srs.config.carrier.sfn_start]], dtype=np.uint32
        )
    for name in tuple(handle):
        if scenario.enable_dynamic_beamforming and re.fullmatch(r"PDU\d+", name):
            row = handle[name][()]
            if "prcdBf" in (row.dtype.names or ()):
                row["digBFInterfaces"] = 0
                handle[name][...] = row
            continue
        if not re.fullmatch(r"IND\d+", name):
            continue
        row = handle[name][()]
        if "SlotIndex" in (row.dtype.names or ()):
            row["SlotIndex"] = slot_in_frame
            handle[name][...] = row
    if "BFPforCuphy" in handle:
        handle["BFPforCuphy"][...] = np.asarray(
            [[scenario.bfp_for_cuphy]], dtype=np.uint32
        )


def _apply_ulmix_fapi_static_beamforming(
    handle: h5py.File, result: UlMixCaseResult, scenario: _UlMixCaseConfig
) -> None:
    """Project static-beamforming carrier metadata, main grid and beam tables."""
    if scenario.enable_static_dynamic_beamforming:
        cell = handle["Cell_Config"][()]
        cell["numTxAnt"] = 64
        cell["numRxAnt"] = 64
        cell["numRxAntSrs"] = 64
        tx_ports, rx_ports = _static_fronthaul_ports(
            scenario,
            post_update_carrier_ports=result.post_update_carrier_ports,
        )
        cell["numTxPort"] = tx_ports
        cell["numRxPort"] = rx_ports
        cell["enable_static_dynamic_beamforming"] = 1
        handle["Cell_Config"][...] = cell
        if scenario.enable_dynamic_beamforming:
            _trim_main_fapi_grid(handle, rx_ports)
        for name, value in (
            (
                "enable_static_dynamic_beamforming",
                np.asarray([[1]], np.float64),
            ),
            (
                "num_static_beamIdx",
                np.asarray([[scenario.num_static_beam_idx]], np.float64),
            ),
            (
                "num_TRX_beamforming",
                np.asarray([[scenario.num_trx_beamforming]], np.float64),
            ),
        ):
            if name in handle:
                del handle[name]
            handle.create_dataset(name, data=value)
        assert scenario.receive_rng_seed is not None
        assert scenario.receive_rng_offset is not None
        assert result.static_beam_table is not None
        table = result.static_beam_table.detach().cpu().numpy()
        for name, value in (
            ("DBT_real", np.real(table).astype(np.float16)),
            ("DBT_imag", np.imag(table).astype(np.float16)),
        ):
            if name in handle:
                del handle[name]
            handle.create_dataset(name, data=value)


def _apply_ulmix_fapi_algorithm_overrides(
    handle: h5py.File, scenario: _UlMixCaseConfig
) -> None:
    """Apply authored algorithm fields and retain their conversion behavior."""
    alg = handle["Alg_Config"][()]
    authored_alg_fields = {name for name, _value in scenario.alg_overrides}
    if "staticPuschSlotNum" not in authored_alg_fields:
        reduced = _without_structured_field(alg, "staticPuschSlotNum")
        if reduced.dtype != alg.dtype:
            del handle["Alg_Config"]
            handle.create_dataset("Alg_Config", data=reduced)
            alg = reduced
    for name, value in scenario.alg_overrides:
        if name in (alg.dtype.names or ()):
            try:
                alg[name] = value
            except (TypeError, ValueError):
                pass
    handle["Alg_Config"][...] = alg


def _apply_ulmix_fapi_negative_ro_fields(
    handle: h5py.File, scenario: _UlMixCaseConfig
) -> None:
    """Overwrite configured negative receive-occasion fields that already exist."""
    for name in tuple(handle):
        if not name.startswith("RO_Config_"):
            continue
        row = handle[name][()]
        names = set(row.dtype.names or ())
        overrides = [
            (field, value)
            for field, value in scenario.negative_ro_fields
            if field in names
        ]
        if not overrides:
            continue
        output = _with_matlab_double_fields(row, [field for field, _ in overrides])
        for field, value in overrides:
            output[field] = value
        del handle[name]
        handle.create_dataset(name, data=output)


def _with_matlab_double_fields(row: np.ndarray, doubles: list[str]) -> np.ndarray:
    """Copy ``row`` with ``doubles`` stored as float64, appending missing ones.

    MATLAB applies negative-TV overrides after its uint32 casts, so the
    overwritten members keep MATLAB's default double class. Missing members
    are appended in override order, as MATLAB creates struct fields.
    """
    names = row.dtype.names or ()
    appended = list(dict.fromkeys(name for name in doubles if name not in names))
    dtype = np.dtype(
        [
            (name, "<f8" if name in doubles else row.dtype.fields[name][0])
            for name in names
        ]
        + [(name, "<f8") for name in appended]
    )
    output = np.zeros(row.shape, dtype=dtype)
    for name in names:
        output[name] = row[name]
    return output


def _apply_ulmix_fapi_negative_pdu_fields(
    handle: h5py.File, scenario: _UlMixCaseConfig
) -> None:
    """Apply negative PDU fields, extending their structured dtype when needed."""
    for name in tuple(handle):
        if not name.startswith("PDU") or "_" in name:
            continue
        row = handle[name][()]
        original_dtype = row.dtype
        row = _overlay_ulmix_fapi_pdu_fields(row, scenario)
        if row.dtype != original_dtype:
            del handle[name]
            handle.create_dataset(name, data=row)
        else:
            handle[name][...] = row


def _overlay_ulmix_fapi_pdu_fields(
    row: np.ndarray, scenario: _UlMixCaseConfig
) -> np.ndarray:
    """Copy the complete output dtype, then apply ordered negative-field patches."""
    if not scenario.negative_pdu_fields:
        return row
    output = _with_matlab_double_fields(
        row, [name for name, _value in scenario.negative_pdu_fields]
    )
    for name, value in scenario.negative_pdu_fields:
        output[name] = value
    return output


def apply_ulmix_fapi_context_document(
    handle: h5py.File,
    result: UlMixCaseResult,
) -> None:
    """Apply mixed-slot metadata before the final FAPI serialization."""

    scenario = result.scenario
    _apply_ulmix_fapi_cell_config(handle, result, scenario)

    _apply_ulmix_fapi_slot_metadata(handle, result, scenario)

    _apply_ulmix_fapi_static_beamforming(handle, result, scenario)

    _apply_ulmix_fapi_algorithm_overrides(handle, scenario)
    _apply_ulmix_fapi_negative_ro_fields(handle, scenario)
    _apply_ulmix_fapi_negative_pdu_fields(handle, scenario)


__all__ = ["apply_ulmix_fapi_context_document"]
