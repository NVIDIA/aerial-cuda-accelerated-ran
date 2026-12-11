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

"""LLS PUSCH ``Cfg_<case>.yaml`` artifact generation."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

from aerial_lls.artifacts.serialization.hdf5_write_nv import write_artifact_text
from aerial_lls.case_policy import resolve_pusch_artifact_profile
from aerial_lls.interop.matlab.structure import to_plain
from aerial_lls.interop.matlab.yaml_io import format_matlab_yaml
from aerial_lls.sim.configuration.initSysPar import initSysPar
from aerial_lls.sim.configuration.syspar_yaml_view import syspar_yaml_view

_COLUMN_VECTOR_FIELDS = frozenset(
    {
        "calcCsi2Size_csi2MapIdx",
        "calcCsi2Size_nPart1Prms",
        "calcCsi2Size_prmOffsets",
        "calcCsi2Size_prmSizes",
        "calcCsi2Size_prmValues",
    }
)


def runtime_config_template(*, rng_seed: int = 0) -> dict[str, Any]:
    """Build MATLAB ``initSysPar``'s YAML-visible defaults at runtime."""

    return to_plain(syspar_yaml_view(initSysPar(rng_seed=int(rng_seed))))


def _template(manifest: Mapping[str, Any]) -> dict[str, Any]:
    configuration = manifest.get("configuration", {})
    if isinstance(configuration, Mapping):
        document = configuration.get("_yaml_document")
        if isinstance(document, Mapping):
            return deepcopy(dict(document))
        row = configuration.get("case_table_row", {})
        if isinstance(row, Mapping) and "caseNum" in row:
            from aerial_lls.pusch.config_catalog import gentv_manifest

            live = gentv_manifest(int(row["caseNum"]))["configuration"]
            if isinstance(live, Mapping):
                document = live.get("_yaml_document")
                if isinstance(document, Mapping):
                    return deepcopy(dict(document))
    return runtime_config_template()


def _overlay(target: dict[str, Any], values: Mapping[str, Any]) -> None:
    """Update a frozen donor struct while retaining its field order/defaults."""

    for key, value in values.items():
        target[str(key)] = deepcopy(value)


def _yaml_pusch(base: Mapping[str, Any], values: Mapping[str, Any]) -> dict[str, Any]:
    output = deepcopy(dict(base))
    _overlay(output, values)
    yaml_port_idx_scalar = output.pop("_yaml_portIdx_scalar", None)
    runtime_ports = output.pop("_yaml_portIdx", output.get("portIdx", 0))
    ports = runtime_ports if yaml_port_idx_scalar is None else yaml_port_idx_scalar
    output["portIdx"] = deepcopy(ports)
    output.pop("rbBitmap", None)
    for key in _COLUMN_VECTOR_FIELDS:
        if key in output:
            output[key] = [[item] for item in output[key]]
    for key in ("portIdx", "beamIdx"):
        value = output.get(key)
        if isinstance(value, list) and len(value) == 1:
            output[key] = value[0]
    return output


def _apply_pusch_yaml_dynamic_payloads(
    document: dict[str, Any], configuration: Mapping[str, Any]
) -> None:
    """Apply optional SSB MIB and PDCCH payload snapshots to their YAML fields."""
    dynamic = configuration.get("yaml_dynamic", {})
    if not isinstance(dynamic, Mapping):
        raise TypeError("PUSCH dynamic YAML state must be a mapping")
    if "ssb_mib" in dynamic:
        document["ssb"]["mib"] = deepcopy(dynamic["ssb_mib"])
    if "pdcch_payload" in dynamic:
        document["pdcch"][0]["DCI"][0]["Payload"] = deepcopy(dynamic["pdcch_payload"])


def _apply_pusch_yaml_channel_lists(
    document: dict[str, Any], configuration: Mapping[str, Any]
) -> None:
    """Overlay channel lists, preserving absent and empty-list semantics."""
    channels = configuration.get("channel_all", [])
    if not isinstance(channels, list):
        raise TypeError("PUSCH channel list must be a list")
    if channels:
        base_channel = document["Chan"][0]
        document["Chan"] = []
        for channel in channels:
            if not isinstance(channel, Mapping):
                raise TypeError("PUSCH channel list must contain mappings")
            resolved = deepcopy(base_channel)
            _overlay(resolved, channel)
            document["Chan"].append(resolved)

    interference = configuration.get("interference_all")
    if interference is not None:
        if not isinstance(interference, list):
            raise TypeError("PUSCH interference list must be a list")
        base_interference = document["Interf_Chan"][0]
        document["Interf_Chan"] = []
        for channel in interference:
            if not isinstance(channel, Mapping):
                raise TypeError("PUSCH interference list must contain mappings")
            resolved = deepcopy(base_interference)
            _overlay(resolved, channel)
            document["Interf_Chan"].append(resolved)


def _apply_pusch_yaml_simulation_fields(
    document: dict[str, Any], configuration: Mapping[str, Any]
) -> None:
    """Overlay scalar and nested simulation fields with their original validation."""
    simulation = configuration.get("simulation", {})
    if not isinstance(simulation, Mapping):
        raise TypeError("PUSCH simulation configuration must be a mapping")
    nested = frozenset({"alg", "puschHARQ", "genTV", "negTV", "bfw", "oranComp"})
    for key, value in simulation.items():
        if key not in nested:
            document["SimCtrl"][str(key)] = deepcopy(value)
    for key in nested:
        values = simulation.get(key)
        if values is None:
            continue
        if not isinstance(values, Mapping):
            raise TypeError(f"PUSCH SimCtrl.{key} must be a mapping")
        _overlay(document["SimCtrl"][key], values)


def _normalize_pusch_yaml_scalar_fields(document: dict[str, Any]) -> None:
    """Normalize negative-case scalar spellings and singleton slot indices."""
    negative = document["SimCtrl"]["negTV"]
    for key in ("pduFieldName", "pduFieldValue"):
        if key in negative and not negative[key]:
            negative.pop(key)
    if "pduFieldValue" in negative:
        matlab_scalars = {
            2**24: "1.6777216E7",
            2**32 - 1: "4.294967295E9",
        }
        negative["pduFieldValue"] = [
            matlab_scalars.get(item, item) for item in negative["pduFieldValue"]
        ]
    slot_indices = document["SimCtrl"]["genTV"].get("slotIdx")
    if isinstance(slot_indices, list) and len(slot_indices) == 1:
        document["SimCtrl"]["genTV"]["slotIdx"] = slot_indices[0]


def pusch_config_document(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve one frozen PUSCH manifest into LLS's YAML-visible SysPar."""

    configuration = manifest["configuration"]
    if not isinstance(configuration, Mapping):
        raise TypeError("PUSCH manifest configuration must be a mapping")
    pdus = configuration.get("pusch_all")
    if not isinstance(pdus, list) or not pdus:
        raise ValueError("PUSCH manifest must contain at least one PDU")

    document = _template(manifest)
    document["testAlloc"]["pusch"] = len(pdus)

    carrier = configuration.get("carrier", {})
    if not isinstance(carrier, Mapping):
        raise TypeError("PUSCH carrier configuration must be a mapping")
    for key, value in carrier.items():
        if key in document["carrier"]:
            document["carrier"][key] = deepcopy(value)

    _apply_pusch_yaml_dynamic_payloads(document, configuration)

    base_pusch = document["pusch"][0]
    document["pusch"] = [
        _yaml_pusch(base_pusch, pdu) for pdu in pdus if isinstance(pdu, Mapping)
    ]
    if len(document["pusch"]) != len(pdus):
        raise TypeError("PUSCH manifest PDU list must contain mappings")

    _apply_pusch_yaml_channel_lists(document, configuration)

    _apply_pusch_yaml_simulation_fields(document, configuration)

    case_row = configuration.get("case_table_row", {})
    if not isinstance(case_row, Mapping):
        raise TypeError("PUSCH case table row must be a mapping")
    case_id = int(case_row.get("caseNum", 0))
    artifact_profile = resolve_pusch_artifact_profile(case_id)
    if artifact_profile.pusch_enable_carrier_channel_logging:
        # These logging controls are applied by LLS after the original
        # semantic-catalog capture. They are nevertheless part of the
        # resolved SysPar YAML contract for the RKHS/MMSE comparison family.
        document["SimCtrl"]["genTV"]["enable_logging_tx_Xtf"] = 1
        document["SimCtrl"]["genTV"]["enable_logging_carrier_and_channel_info"] = 1
        document["SimCtrl"]["enable_snapshot_gNB_UE_into_SimCtrl"] = 1
        if artifact_profile.pusch_disable_debug_chest_logging:
            document["SimCtrl"]["genTV"]["enable_logging_dbg_pusch_chest"] = 0
    if (
        artifact_profile.pusch_disable_debug_chest_logging
        and not artifact_profile.pusch_enable_carrier_channel_logging
    ):
        # The legacy-channel-estimator family disables this logger after the
        # original semantic-catalog capture in LLS.
        document["SimCtrl"]["genTV"]["enable_logging_dbg_pusch_chest"] = 0

    _normalize_pusch_yaml_scalar_fields(document)
    return document


def write_pusch_config_yaml(path: str | Path, manifest: Mapping[str, Any]) -> Path:
    """Write one LLS PUSCH resolved configuration artifact."""

    return write_config_document(Path(path), pusch_config_document(manifest))


def write_config_document(path: str | Path, document: Mapping[str, Any]) -> Path:
    """Serialize an already-resolved SysPar document in MATLAB YAML style."""

    output = Path(path)
    payload = format_matlab_yaml(document, numpy_arrays=False)
    return write_artifact_text(
        output, payload, media_type="application/yaml; charset=utf-8"
    )


__all__ = [
    "pusch_config_document",
    "runtime_config_template",
    "write_config_document",
    "write_pusch_config_yaml",
]
