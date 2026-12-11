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

"""Build the YAML-visible ``SysPar`` view emitted by the MATLAB model."""

from __future__ import annotations

from copy import deepcopy
from typing import Any


def _normalize_pusch_yaml_fields(pusch: Any) -> None:
    """Normalize cloned PUSCH vectors and indices, including the final port override."""
    pusch.pop("rbBitmap", None)
    for key in (
        "calcCsi2Size_csi2MapIdx",
        "calcCsi2Size_nPart1Prms",
        "calcCsi2Size_prmOffsets",
        "calcCsi2Size_prmSizes",
        "calcCsi2Size_prmValues",
    ):
        if key in pusch:
            pusch[key] = yaml_column_vector(pusch[key])
    _normalize_yaml_port_beam_indices(pusch)
    yaml_port_idx_scalar = pusch.pop("_yaml_portIdx_scalar", None)
    if yaml_port_idx_scalar is not None:
        pusch.portIdx = yaml_port_idx_scalar


def _normalize_pdcch_yaml_fields(pdcch: Any) -> None:
    """Normalize cloned PDCCH coreset maps and each DCI beam index."""
    if isinstance(pdcch.get("coresetMap"), list) and len(pdcch.coresetMap) == 1:
        pdcch.coresetMap = pdcch.coresetMap[0]
    for dci in pdcch.DCI:
        if isinstance(dci.get("beamIdx"), list) and len(dci.beamIdx) == 1:
            dci.beamIdx = dci.beamIdx[0]


def _normalize_yaml_port_beam_indices(pdu: Any) -> None:
    """Collapse singleton port and beam lists in the cloned PDU."""
    for key in ("portIdx", "beamIdx"):
        if key in pdu and isinstance(pdu[key], list) and (len(pdu[key]) == 1):
            pdu[key] = pdu[key][0]


def syspar_yaml_view(syspar: Any) -> Any:
    """Remove LLS runtime state and preserve MATLAB vector orientation."""
    view = deepcopy(syspar)
    view.pop("table", None)
    for key in ("UE", "enableDftSOfdm", "enableGnbRx", "matlabRngStream"):
        view.SimCtrl.pop(key, None)
    for key in (
        "N_sc",
        "Nfft",
        "delta_f",
        "f_samp",
        "T_samp",
        "N_symb_slot",
        "N_slot_frame_mu",
        "idxSlotInFrame",
        "idxSlot",
        "idxSubframe",
        "idxFrame",
        "numRxPort",
        "numTxPort",
    ):
        view.carrier.pop(key, None)
    # MATLAB creates these selectors only for invalid-parameter test cases.
    # LLS initializes them eagerly, so omit empty defaults while preserving
    # the populated final values written immediately before nrSimulator.
    for key in ("pduFieldName", "pduFieldValue"):
        if not view.SimCtrl.negTV.get(key):
            view.SimCtrl.negTV.pop(key, None)
    if "pduFieldValue" in view.SimCtrl.negTV:
        # yamlmatlab/R2024a emits these large negative-TV selector values as
        # quoted scientific-notation scalars. Preserve that YAML representation
        # without changing the numeric values used to build the FAPI TV.
        matlab_scientific_scalars = {2**24: "1.6777216E7", 2**32 - 1: "4.294967295E9"}
        view.SimCtrl.negTV.pduFieldValue = [
            matlab_scientific_scalars.get(value, value)
            for value in view.SimCtrl.negTV.pduFieldValue
        ]
    for key in (
        "csi2Maps_nPart1Prms",
        "csi2Maps_part1PrmSizes",
        "csi2Maps_sumOfPrmSizes",
        "csi2Maps_bufferStartIdxs",
    ):
        if key in view.SimCtrl:
            view.SimCtrl[key] = yaml_column_vector(view.SimCtrl[key])
    for pusch in view.pusch:
        _normalize_pusch_yaml_fields(pusch)
    for pdsch in view.pdsch:
        _normalize_yaml_port_beam_indices(pdsch)
    for pdcch in view.pdcch:
        _normalize_pdcch_yaml_fields(pdcch)
    slot_idx = view.SimCtrl.genTV.get("slotIdx")
    if isinstance(slot_idx, list) and len(slot_idx) == 1:
        view.SimCtrl.genTV.slotIdx = slot_idx[0]
    return view


def yaml_column_vector(values: Any) -> list[list[Any]]:
    """Represent a MATLAB N-by-1 vector for yamlmatlab/PyYAML parity."""

    return [[value] for value in values]
