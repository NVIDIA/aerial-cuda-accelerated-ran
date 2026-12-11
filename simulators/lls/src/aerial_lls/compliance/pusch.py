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

"""Live MATLAB R2026a PUSCH waveform compliance for migrated cases.

The state mapping, acceptance rule, and bundled MATLAB generator are derived
from LLS's ``compliance.channel_oracles.check_pusch`` path.  MATLAB remains
an external oracle and is never part of the GPU numerical hot path.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray

from aerial_lls.compliance.matlab_session import (
    MATLAB_REFGEN_ROOT as MATLAB_REFGEN_ROOT,
)
from aerial_lls.compliance.matlab_session import (
    MatlabComplianceError,
    shared_matlab_session,
)
from aerial_lls.pusch import PuschCaseConfig, PuschCaseResult, PuschMultiUeResult
from aerial_lls.pusch.config import (
    _MCS_TABLE_1,
    _MCS_TABLE_2,
    _MCS_TABLE_3,
    _MCS_TABLE_4,
    _MCS_TABLE_5,
    _MCS_TABLE_6,
    _TBS_TABLE,
)
from aerial_lls.pusch.transmitter import precoding_matrix
from aerial_lls.pusch.uci import effective_harq_ack_bit_length

TOLERANCE = 1e-4


@dataclass(frozen=True, slots=True)
class WaveformComplianceResult:
    """Numerical comparison between aerial_lls and the live 5G Toolbox oracle."""

    passed: bool
    tolerance: float
    sum_abs_error: float
    max_abs_error: float
    rms_abs_error: float
    relative_rms_error: float
    shape: tuple[int, ...]
    matlab_release: str


def _dmrs_mask(config: PuschCaseConfig) -> list[int]:
    symbols = set(config.dmrs.symbols)
    return [
        int(symbol in symbols)
        for symbol in range(1, config.carrier.symbols_per_slot + 1)
    ]


def _dmrs_ports(config: PuschCaseConfig) -> list[int]:
    # LLS stores the SCF DMRS bitmask MSB first and MATLAB's refGen flips it
    # before finding the one-based port indices.
    ports = [0] * 16
    for port in config.dmrs.port_indices:
        ports[-int(port)] = 1
    return ports


def _pusch_state(
    config: PuschCaseConfig,
    payload: torch.Tensor,
    harq_payload: torch.Tensor | None = None,
    csi1_payload: torch.Tensor | None = None,
    csi2_payload: torch.Tensor | None = None,
) -> dict[str, object]:
    coding = config.coding
    allocation = config.allocation
    matrix = precoding_matrix(config, torch.device("cpu"))
    pdu = {
        "BWPSize": allocation.bwp_size,
        "BWPStart": allocation.bwp_start,
        "DmrsMappingType": config.dmrs.mapping_type,
        "DmrsScramblingId": config.dmrs.scrambling_identity,
        "DmrsSymbPos": _dmrs_mask(config),
        "FrequencyHopping": 0,
        "I_LBRM": int(coding.nref != 0),
        "NrOfSymbols": allocation.symbol_count,
        "RNTI": config.rnti,
        "SCID": config.dmrs.scid,
        "StartSymbolIndex": allocation.start_symbol_one_based - 1,
        "TBSize": coding.transport_block_size // 8 if int(config.pdu_bitmap) & 1 else 0,
        "TransformPrecoding": int(not config.transform_precoding),
        "alphaScaling": config.alpha_scaling,
        "betaOffsetCsi1": config.beta_offset_csi1,
        "betaOffsetCsi2": config.beta_offset_csi2,
        "betaOffsetHarqAck": config.beta_offset_harq_ack,
        "csiPart1BitLength": config.csi_part1_bit_length,
        "csiPart1Payload": (
            []
            if csi1_payload is None
            else csi1_payload.detach().cpu().to(torch.uint8).reshape(-1).tolist()
        ),
        "csiPart2BitLength": config.csi_part2_bit_length,
        "csiPart2Payload": (
            []
            if csi2_payload is None
            else csi2_payload.detach().cpu().to(torch.uint8).reshape(-1).tolist()
        ),
        "dataScramblingId": config.data_scrambling_identity,
        "dmrsConfigType": config.dmrs.configuration_type,
        "dmrsPorts": _dmrs_ports(config),
        "groupOrSequenceHopping": config.group_or_sequence_hopping,
        "harqAckBitLength": config.harq_ack_bit_length,
        "harqPayload": (
            (
                [0] * effective_harq_ack_bit_length(config)
                if effective_harq_ack_bit_length(config)
                else []
            )
            if harq_payload is None
            else harq_payload.detach().cpu().to(torch.uint8).reshape(-1).tolist()
        ),
        "maxLayers": config.max_layers,
        "maxQm": config.max_modulation_order,
        "mcsIndex": coding.mcs_index,
        "mcsTable": coding.mcs_table,
        "n_PRB_LBRM": config.lbrm_resource_blocks,
        "nrOfLayers": allocation.layers,
        "numDmrsCdmGrpsNoData": config.dmrs.cdm_groups_without_data,
        "payload": payload.detach().cpu().to(torch.uint8).reshape(-1).tolist(),
        "pduBitmap": config.pdu_bitmap,
        "puschIdentity": config.pusch_identity,
        "qamModOrder": coding.modulation_order,
        "rbSize": allocation.rb_size,
        "rbStart": allocation.rb_start,
        "resourceAlloc": 1,
        "rvIndex": coding.redundancy_version,
        # SCF FAPI represents the target code rate in units of 1/10240.
        "targetCodeRate": coding.target_code_rate * 10,
        "type": "pusch",
        "enablePrcdBf": int(matrix is not None),
        "PM_W_real": [] if matrix is None else matrix.real.tolist(),
        "PM_W_imag": [] if matrix is None else matrix.imag.tolist(),
    }
    carrier = config.carrier
    return {
        "pusch": {"pduList": [pdu]},
        "carrier": {
            "N_ID_CELL": carrier.cell_identity,
            "N_grid_size_mu": carrier.grid_resource_blocks,
            "N_grid_start_mu": 0,
            "N_sc": carrier.subcarriers,
            "N_slot_frame_mu": 10 * 2**carrier.numerology,
            "N_slot_subframe_mu": 2**carrier.numerology,
            "N_symb_slot": carrier.symbols_per_slot,
            "idxSlot": carrier.slot_index + 1,
            "idxSubframe": 0,
            "mu": carrier.numerology,
            "numTxAnt": carrier.tx_antennas,
        },
        "table": {
            "McsTable1": [
                [index, qam, rate] for index, (qam, rate) in enumerate(_MCS_TABLE_1)
            ],
            "McsTable2": [
                [index, qam, rate] for index, (qam, rate) in enumerate(_MCS_TABLE_2)
            ],
            "McsTable3": [
                [index, qam, rate] for index, (qam, rate) in enumerate(_MCS_TABLE_3)
            ],
            "McsTable4": [
                [index, qam, rate] for index, (qam, rate) in enumerate(_MCS_TABLE_4)
            ],
            "McsTable5": [
                [index, qam, rate] for index, (qam, rate) in enumerate(_MCS_TABLE_5)
            ],
            "McsTable6": [
                [index, qam, rate] for index, (qam, rate) in enumerate(_MCS_TABLE_6)
            ],
            "TBS_table": list(_TBS_TABLE),
            "fOCC_table": [0, 1, 0, 1, 0, 1, 0, 1],
            "grid_table": [0, 0, 1, 1, 0, 0, 1, 1],
            "tOCC_table": [0, 0, 0, 0, 1, 1, 1, 1],
        },
        "SimCtrl": {
            "genTV": {
                "forceSlotIdxFlag": 0,
                "slotIdx": [carrier.slot_index],
            }
        },
    }


def _normalize_matlab_trailing_singleton(
    candidate: NDArray[np.complex64 | np.complex128],
    reference: NDArray[np.complex64 | np.complex128],
) -> tuple[
    NDArray[np.complex64 | np.complex128], NDArray[np.complex64 | np.complex128]
]:
    """Account for MATLAB Engine dropping a trailing singleton dimension."""

    candidate_array = np.asarray(candidate)
    reference_array = np.asarray(reference)
    if (
        candidate_array.ndim == reference_array.ndim + 1
        and candidate_array.shape[-1] == 1
        and candidate_array.shape[:-1] == reference_array.shape
    ):
        candidate_array = candidate_array[..., 0]
    return candidate_array, reference_array


def check_pusch(
    config: PuschCaseConfig,
    result: PuschCaseResult,
    *,
    tolerance: float = TOLERANCE,
) -> WaveformComplianceResult:
    """Compare aerial_lls's GPU TX grid with the live MATLAB 5G Toolbox waveform."""

    if tolerance <= 0:
        raise ValueError("tolerance must be positive")
    state = _pusch_state(
        config=config,
        payload=result.payload,
        harq_payload=result.harq_payload,
        csi1_payload=result.csi1_payload,
        csi2_payload=result.csi2_payload,
    )
    reference = shared_matlab_session().run_pusch(state)
    candidate = result.transmit.resource_grid.detach().cpu().numpy()
    candidate, reference = _normalize_matlab_trailing_singleton(candidate, reference)
    if candidate.shape != reference.shape:
        raise MatlabComplianceError(
            "PUSCH waveform shape mismatch: "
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


def check_pusch_tc7201(
    config: PuschCaseConfig,
    result: PuschCaseResult,
    *,
    tolerance: float = TOLERANCE,
) -> WaveformComplianceResult:
    """Backward-compatible name for the first migrated PUSCH slice."""

    return check_pusch(config, result, tolerance=tolerance)


def check_pusch_multi(
    configs: tuple[PuschCaseConfig, ...],
    result: PuschMultiUeResult,
    *,
    tolerance: float = TOLERANCE,
) -> WaveformComplianceResult:
    """Apply LLS's compliance rule to the sum of all UE TX grids."""

    if tolerance <= 0:
        raise ValueError("tolerance must be positive")
    if len(configs) != len(result.users) or not configs:
        raise ValueError("multi-UE PUSCH compliance inputs do not align")
    reference_sum: NDArray[np.complex64 | np.complex128] | None = None
    candidate_sum: NDArray[np.complex64 | np.complex128] | None = None
    for config, user in zip(configs, result.users, strict=True):
        state = _pusch_state(
            config=config,
            payload=user.payload,
            harq_payload=user.harq_payload,
            csi1_payload=user.csi1_payload,
            csi2_payload=user.csi2_payload,
        )
        reference = shared_matlab_session().run_pusch(state)
        candidate = user.transmit.resource_grid.detach().cpu().numpy()
        candidate, reference = _normalize_matlab_trailing_singleton(
            candidate, reference
        )
        reference_sum = (
            reference if reference_sum is None else reference_sum + reference
        )
        candidate_sum = (
            candidate if candidate_sum is None else candidate_sum + candidate
        )
    assert reference_sum is not None and candidate_sum is not None
    if candidate_sum.shape != reference_sum.shape:
        raise MatlabComplianceError(
            "PUSCH waveform shape mismatch: "
            f"aerial_lls {candidate_sum.shape}, 5G Toolbox {reference_sum.shape}"
        )
    magnitude = np.abs(candidate_sum - reference_sum)
    sum_abs_error = float(np.sum(magnitude))
    max_abs_error = float(np.max(magnitude, initial=0.0))
    rms_abs_error = float(np.sqrt(np.mean(magnitude**2))) if magnitude.size else 0.0
    reference_rms = (
        float(np.sqrt(np.mean(np.abs(reference_sum) ** 2)))
        if reference_sum.size
        else 0.0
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
        shape=tuple(int(value) for value in candidate_sum.shape),
        matlab_release="2026a",
    )


_tc7201_state = _pusch_state
