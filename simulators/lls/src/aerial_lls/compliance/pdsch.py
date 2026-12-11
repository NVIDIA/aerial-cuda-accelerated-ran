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

"""Live MATLAB R2026a PDSCH waveform compliance."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from aerial_lls.case_policy import AcceptancePolicy
from aerial_lls.compliance.matlab_session import (
    MatlabComplianceError,
    shared_matlab_session,
)
from aerial_lls.compliance.pusch import WaveformComplianceResult
from aerial_lls.pdsch import PdschCaseResult

TOLERANCE = 1e-4
_PDU_FIELDS = (
    "BWPSize",
    "BWPStart",
    "DmrsMappingType",
    "DmrsScramblingId",
    "DmrsSymbPos",
    "I_LBRM",
    "NrOfSymbols",
    "RNTI",
    "SCID",
    "StartSymbolIndex",
    "TBSize",
    "VRBtoPRBMapping",
    "dataScramblingId",
    "dmrsConfigType",
    "dmrsPorts",
    "maxLayers",
    "maxQm",
    "mcsIndex",
    "mcsTable",
    "n_PRB_LBRM",
    "nlAbove16",
    "nrOfLayers",
    "numDmrsCdmGrpsNoData",
    "payload",
    "pduBitmap",
    "powerControlOffset",
    "powerControlOffsetSS",
    "qamModOrder",
    "rbBitmap",
    "rbSize",
    "rbStart",
    "refPoint",
    "resourceAlloc",
    "rvIndex",
    "targetCodeRate",
    "type",
)
_CARRIER_FIELDS = (
    "N_ID_CELL",
    "N_grid_size_mu",
    "N_grid_start_mu",
    "idxSlot",
    "idxSubframe",
    "N_slot_subframe_mu",
    "N_slot_frame_mu",
    "mu",
    "dmrsTypeAPos",
    "N_sc",
    "N_symb_slot",
    "numTxPort",
)
_TABLE_FIELDS = (
    "McsTable1",
    "McsTable2",
    "McsTable3",
    "McsTable4",
    "McsTable5",
    "McsTable6",
    "TBS_table",
    "fOCC_table",
    "grid_table",
    "tOCC_table",
)


def compliance_bypassed(policy: AcceptancePolicy, result: PdschCaseResult) -> bool:
    """Return LLS's PDSCH compliance bypass decision."""

    sim_ctrl = result.simulator_result.SysPar.SimCtrl
    return policy.compliance_bypass or bool(sim_ctrl.enableDlTxBf)


def _json_plain(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return _json_plain(value.detach().cpu().numpy())
    if isinstance(value, np.ndarray):
        return _json_plain(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_plain(item) for item in value]
    return value


def _fields(value: Any, names: tuple[str, ...]) -> dict[str, Any]:
    return {name: _json_plain(value[name]) for name in names}


def _table_state(table: Any) -> dict[str, Any]:
    state = _fields(table, _TABLE_FIELDS)
    for name in (
        "McsTable1",
        "McsTable2",
        "McsTable3",
        "McsTable4",
        "McsTable5",
        "McsTable6",
    ):
        rows = table[name]
        if isinstance(rows, dict):
            state[name] = [
                [int(index), *_json_plain(rows[index])] for index in sorted(rows)
            ]
    return state


def _pdsch_state(result: PdschCaseResult) -> dict[str, object]:
    simulator = result.simulator_result
    state = simulator.gNB.Phy.pdsch
    control = simulator.SysPar.SimCtrl
    return {
        "pdsch": {
            "pduList": [_fields(pdu, _PDU_FIELDS) for pdu in state.pduList],
            "Xtf_remap": _json_plain(state.Xtf_remap),
        },
        "carrier": _fields(state.carrier, _CARRIER_FIELDS),
        "table": _table_state(state.table),
        "SimCtrl": {
            "genTV": {
                "forceSlotIdxFlag": _json_plain(control.genTV.forceSlotIdxFlag),
                "slotIdx": _json_plain(control.genTV.slotIdx),
            }
        },
    }


def check_pdsch(
    result: PdschCaseResult,
    *,
    tolerance: float = TOLERANCE,
) -> WaveformComplianceResult:
    """Compare aerial_lls's GPU TX grid with the live 5G Toolbox waveform."""

    if tolerance <= 0:
        raise ValueError("tolerance must be positive")
    reference = shared_matlab_session().run_pdsch(_pdsch_state(result))
    candidate = result.resource_grid.detach().cpu().numpy()
    if (
        candidate.ndim == reference.ndim + 1
        and candidate.shape[-1] == 1
        and candidate.shape[:-1] == reference.shape
    ):
        candidate = candidate[..., 0]
    if candidate.shape != reference.shape:
        raise MatlabComplianceError(
            "PDSCH waveform shape mismatch: "
            f"aerial_lls {candidate.shape}, 5G Toolbox {reference.shape}"
        )
    magnitude = np.abs(candidate - reference)
    sum_abs_error = float(np.sum(magnitude))
    max_abs_error = float(np.max(magnitude, initial=0.0))
    rms_abs_error = float(np.sqrt(np.mean(magnitude**2))) if magnitude.size else 0.0
    reference_rms = (
        float(np.sqrt(np.mean(np.abs(reference) ** 2))) if reference.size else 0.0
    )
    relative_rms_error = (
        rms_abs_error / reference_rms
        if reference_rms
        else (0.0 if rms_abs_error == 0.0 else float("inf"))
    )
    return WaveformComplianceResult(
        passed=sum_abs_error < tolerance,
        tolerance=float(tolerance),
        sum_abs_error=sum_abs_error,
        max_abs_error=max_abs_error,
        rms_abs_error=rms_abs_error,
        relative_rms_error=relative_rms_error,
        shape=tuple(int(value) for value in candidate.shape),
        matlab_release="2026a",
    )


__all__ = ["check_pdsch", "compliance_bypassed"]
