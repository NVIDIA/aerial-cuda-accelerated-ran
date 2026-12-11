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

"""Live MATLAB R2026a PUCCH data/DMRS compliance."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aerial_lls.pucch import PucchCaseConfig, PucchCaseResult

from .matlab_session import MatlabComplianceError, shared_matlab_session


@dataclass(frozen=True, slots=True)
class PucchComplianceResult:
    passed: bool
    tolerance: float
    data_sum_abs_error: float
    dmrs_sum_abs_error: float
    max_abs_error: float
    matlab_release: str


def _state(
    config: PucchCaseConfig, index: int, result: PucchCaseResult
) -> dict[str, object]:
    pdu = config.pdus[index]
    payload = result.transmitters[index].payload
    p = {
        "RNTI": pdu.rnti,
        "BWPSize": pdu.bwp_size,
        "BWPStart": pdu.bwp_start,
        "FormatType": pdu.format_type,
        "pi2Bpsk": pdu.pi2_bpsk,
        "maxCodeRate": pdu.max_code_rate,
        "prbStart": pdu.prb_start,
        "prbSize": pdu.prb_size,
        "StartSymbolIndex": pdu.start_symbol,
        "NrOfSymbols": pdu.symbol_count,
        "freqHopFlag": pdu.frequency_hopping,
        "secondHopPRB": pdu.second_hop_prb,
        "groupHopFlag": pdu.group_hopping,
        "sequenceHopFlag": pdu.sequence_hopping,
        "hoppingId": pdu.hopping_id,
        "InitialCyclicShift": pdu.initial_cyclic_shift,
        "dataScramblingId": pdu.data_scrambling_id,
        "TimeDomainOccIdx": pdu.time_domain_occ_index,
        "AddDmrsFlag": pdu.additional_dmrs,
        "DmrsScramblingId": pdu.dmrs_scrambling_id,
        "SRFlag": pdu.sr_flag,
        "positiveSR": pdu.positive_sr,
        "BitLenHarq": pdu.harq_bits,
        "BitLenSr": pdu.sr_bits,
        "BitLenCsiPart1": pdu.csi_part1_bits,
        "BitLenCsiPart2": 0,
        "payload": payload.sequence1.detach().cpu().tolist()
        if pdu.format_type in (0, 1)
        else [],
        "payloadSeq1": payload.sequence1.detach().cpu().tolist()
        if pdu.format_type in (2, 3)
        else [],
        "payloadSeq2": payload.sequence2.detach().cpu().tolist(),
    }
    carrier = config.carrier
    return {
        "pucch": {"pdu": p},
        "carrier": {
            "idxSlotInFrame": config.slot_index,
            "N_slot_frame_mu": carrier.slots_per_frame,
            "idxFrame": 0,
            "mu": carrier.numerology,
            "N_ID_CELL": carrier.cell_identity,
            "N_grid_size_mu": carrier.grid_resource_blocks,
            "N_grid_start_mu": carrier.grid_start,
        },
        "SimCtrl": {"genTV": {"forceSlotIdxFlag": 1}},
    }


def check_pucch(
    config: PucchCaseConfig, result: PucchCaseResult, *, tolerance: float = 1e-4
) -> PucchComplianceResult:
    data_error = dmrs_error = maximum = 0.0
    for index, (pdu, tx) in enumerate(
        zip(config.pdus, result.transmitters, strict=True)
    ):
        if pdu.dtx:
            reference_data = reference_dmrs = np.empty(0, dtype=complex)
        else:
            reference_data, reference_dmrs = shared_matlab_session().run_pucch(
                _state(config, index, result)
            )
        candidate_data = tx.data_symbols.detach().cpu().numpy().reshape(-1)
        candidate_dmrs = (
            tx.dmrs_symbols.detach().cpu().numpy().reshape(-1)
            if pdu.format_type == 2
            else np.empty(0, dtype=complex)
        )
        reference_data = np.asarray(reference_data).reshape(-1, order="F")
        reference_dmrs = np.asarray(reference_dmrs).reshape(-1, order="F")
        if (
            candidate_data.shape != reference_data.shape
            or candidate_dmrs.shape != reference_dmrs.shape
        ):
            raise MatlabComplianceError(f"PUCCH waveform shape mismatch for UE {index}")
        de = np.abs(candidate_data - reference_data)
        me = np.abs(candidate_dmrs - reference_dmrs)
        data_error += float(np.sum(de))
        dmrs_error += float(np.sum(me))
        maximum = max(
            maximum, float(np.max(de, initial=0)), float(np.max(me, initial=0))
        )
    return PucchComplianceResult(
        passed=data_error < tolerance and dmrs_error < tolerance,
        tolerance=float(tolerance),
        data_sum_abs_error=data_error,
        dmrs_sum_abs_error=dmrs_error,
        max_abs_error=maximum,
        matlab_release="2026a",
    )


__all__ = ["PucchComplianceResult", "check_pucch"]
