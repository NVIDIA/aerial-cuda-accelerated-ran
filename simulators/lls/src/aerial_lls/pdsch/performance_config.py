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

"""Human-readable PDSCH performance table and ordered configuration.

The table and customization follow ``nr_matlab/test/testPerformance_pdsch.m``.
Numerical sweep execution is intentionally kept in ``performance.py``.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any as _Any

from aerial_lls.channel.cdl_parameters import CDL_PARAM
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.pdsch.loadFRC import loadFRC
from aerial_lls.sim.configuration.initSysPar import initSysPar

# TC, FRC, channel, UE RX antennas, required SNR, CFO (Hz), delay (s)
PDSCH_PERFORMANCE_CFG = (
    # TS 38.104 V16.4 Table 8.2.1.2-7: 100 MHz, 30 kHz SCS.
    (3001, "G-FR1-A3-14", "TDLB100-400-Low", 2, -2.8, 200, 0),
    # Self-defined mMIMO SRS/BFW/PDSCH cases.
    # SU-MIMO, one layer x two UEs; SRS update every 20 slots.
    (3701, "G-FR1-A4-28", "AWGN", 4, -7.6, 0, 0),
    (3702, "G-FR1-A4-28", "AWGN", 4, -4.4, 0, 0),
    (3703, "G-FR1-A4-28", "CDLA30-10", 4, -7.35, 0, 0),
    (3704, "G-FR1-A4-28", "CDLA30-10", 4, -6.5, 0, 0),
    (3705, "G-FR1-A4-28", "CDLB100-400", 4, 0.4, 0, 0),
    (3706, "G-FR1-A4-28", "CDLB100-400", 4, 1, 0, 0),
    (3707, "G-FR1-A4-28", "CDLC300-100", 4, -1.8, 0, 0),
    (3708, "G-FR1-A4-28", "CDLC300-100", 4, -0.6, 0, 0),
    # SU-MIMO, one layer x two UEs; SRS update every slot.
    (3709, "G-FR1-A4-28", "AWGN", 4, -7.6, 0, 0),
    (3710, "G-FR1-A4-28", "AWGN", 4, -4.4, 0, 0),
    (3711, "G-FR1-A4-28", "CDLA30-10", 4, -7.6, 0, 0),
    (3712, "G-FR1-A4-28", "CDLA30-10", 4, -6.6, 0, 0),
    (3713, "G-FR1-A4-28", "CDLB100-400", 4, -7.2, 0, 0),
    (3714, "G-FR1-A4-28", "CDLB100-400", 4, -5, 0, 0),
    (3715, "G-FR1-A4-28", "CDLC300-100", 4, -7.4, 0, 0),
    (3716, "G-FR1-A4-28", "CDLC300-100", 4, -4.8, 0, 0),
    # MU-MIMO, two layers x one UE; SRS update every 20 slots.
    (3717, "G-FR1-A4-14", "AWGN", 4, -8.2, 0, 0),
    (3718, "G-FR1-A4-14", "AWGN", 4, -4.8, 0, 0),
    (3719, "G-FR1-A4-14", "CDLA30-10", 4, -8.2, 0, 0),
    (3720, "G-FR1-A4-14", "CDLA30-10", 4, -4.4, 0, 0),
    (3721, "G-FR1-A4-14", "CDLB100-400", 4, 40, 0, 0),
    (3722, "G-FR1-A4-14", "CDLB100-400", 4, 40, 0, 0),
    (3723, "G-FR1-A4-14", "CDLC300-100", 4, 40, 0, 0),
    (3724, "G-FR1-A4-14", "CDLC300-100", 4, 40, 0, 0),
    # MU-MIMO, two layers x one UE; SRS update every slot.
    (3725, "G-FR1-A4-14", "AWGN", 4, -8.2, 0, 0),
    (3726, "G-FR1-A4-14", "AWGN", 4, -4.8, 0, 0),
    (3727, "G-FR1-A4-14", "CDLA30-10", 4, -8.2, 0, 0),
    (3728, "G-FR1-A4-14", "CDLA30-10", 4, -4.4, 0, 0),
    (3729, "G-FR1-A4-14", "CDLB100-400", 4, -7.8, 0, 0),
    (3730, "G-FR1-A4-14", "CDLB100-400", 4, -5, 0, 0),
    (3731, "G-FR1-A4-14", "CDLC300-100", 4, -8, 0, 0),
    (3732, "G-FR1-A4-14", "CDLC300-100", 4, -4.8, 0, 0),
    # MU-MIMO, eight layers x one UE; SRS update every 20 slots.
    (3733, "G-FR1-B4-14", "AWGN", 4, -8.6, 0, 0),
    (3734, "G-FR1-B4-14", "AWGN", 4, -3.6, 0, 0),
    (3735, "G-FR1-B4-14", "CDLA30-10", 4, -7.7, 0, 0),
    (3736, "G-FR1-B4-14", "CDLA30-10", 4, -2.45, 0, 0),
    (3737, "G-FR1-B4-14", "CDLB100-400", 4, 40, 0, 0),
    (3738, "G-FR1-B4-14", "CDLB100-400", 4, 40, 0, 0),
    (3739, "G-FR1-B4-14", "CDLC300-100", 4, 40, 0, 0),
    (3740, "G-FR1-B4-14", "CDLC300-100", 4, 40, 0, 0),
    # MU-MIMO, eight layers x one UE; SRS update every slot.
    (3741, "G-FR1-B4-14", "AWGN", 4, -8.6, 0, 0),
    (3742, "G-FR1-B4-14", "AWGN", 4, -3.6, 0, 0),
    (3743, "G-FR1-B4-14", "CDLA30-10", 4, -8.6, 0, 0),
    (3744, "G-FR1-B4-14", "CDLA30-10", 4, -2.65, 0, 0),
    (3745, "G-FR1-B4-14", "CDLB100-400", 4, 40, 0, 0),
    (3746, "G-FR1-B4-14", "CDLB100-400", 4, 40, 0, 0),
    (3747, "G-FR1-B4-14", "CDLC300-100", 4, -6.4, 0, 0),
    (3748, "G-FR1-B4-14", "CDLC300-100", 4, -1.6, 0, 0),
    # MU-MIMO, sixteen layers x one UE; SRS update every 20 slots.
    (3749, "G-FR1-B4-14", "AWGN", 4, -8.6, 0, 0),
    (3750, "G-FR1-B4-14", "AWGN", 4, -2, 0, 0),
    (3751, "G-FR1-B4-14", "CDLA30-10", 4, -3.45, 0, 0),
    (3752, "G-FR1-B4-14", "CDLA30-10", 4, 4.2, 0, 0),
    (3753, "G-FR1-B4-14", "CDLB100-400", 4, 40, 0, 0),
    (3754, "G-FR1-B4-14", "CDLB100-400", 4, 40, 0, 0),
    (3755, "G-FR1-B4-14", "CDLC300-100", 4, 40, 0, 0),
    (3756, "G-FR1-B4-14", "CDLC300-100", 4, 40, 0, 0),
    # MU-MIMO, sixteen layers x one UE; SRS update every slot.
    (3757, "G-FR1-B4-14", "AWGN", 4, -8.6, 0, 0),
    (3758, "G-FR1-B4-14", "AWGN", 4, -2, 0, 0),
    (3759, "G-FR1-B4-14", "CDLA30-10", 4, -8.35, 0, 0),
    (3760, "G-FR1-B4-14", "CDLA30-10", 4, 2.55, 0, 0),
    (3761, "G-FR1-B4-14", "CDLB100-400", 4, 40, 0, 0),
    (3762, "G-FR1-B4-14", "CDLB100-400", 4, 40, 0, 0),
    (3763, "G-FR1-B4-14", "CDLC300-100", 4, 40, 0, 0),
    (3764, "G-FR1-B4-14", "CDLC300-100", 4, 40, 0, 0),
)


@dataclass(frozen=True, slots=True)
class PdschPerformanceRow:
    """One authored row from ``testPerformance_pdsch.m``."""

    case_id: int
    frc: str
    channel: str
    receive_antennas: int
    required_snr_db: float
    cfo_hz: float
    delay_seconds: float

    @classmethod
    def from_sequence(cls, row: object) -> "PdschPerformanceRow":
        values = tuple(row)
        if len(values) != 7:
            raise ValueError(
                f"PDSCH performance row has {len(values)} fields; expected 7"
            )
        return cls(
            int(values[0]),
            str(values[1]),
            str(values[2]),
            int(values[3]),
            float(values[4]),
            float(values[5]),
            float(values[6]),
        )

    def as_sequence(self) -> tuple[object, ...]:
        return (
            self.case_id,
            self.frc,
            self.channel,
            self.receive_antennas,
            self.required_snr_db,
            self.cfo_hz,
            self.delay_seconds,
        )


_PDSCH_PERFORMANCE_ROWS = tuple(
    PdschPerformanceRow.from_sequence(row) for row in PDSCH_PERFORMANCE_CFG
)
_PDSCH_PERFORMANCE_INDEX = {row.case_id: row for row in _PDSCH_PERFORMANCE_ROWS}


def performance_rows() -> tuple[PdschPerformanceRow, ...]:
    return _PDSCH_PERFORMANCE_ROWS


def performance_case_ids() -> tuple[int, ...]:
    return tuple(row.case_id for row in _PDSCH_PERFORMANCE_ROWS)


def performance_row(case_id: int) -> PdschPerformanceRow:
    try:
        return _PDSCH_PERFORMANCE_INDEX[int(case_id)]
    except KeyError as error:
        raise ValueError(f"unknown PDSCH performance case {case_id}") from error


def configure_performance_cdl(
    channel: object, customized: bool, users: int | None = None
) -> None:
    """Apply the authored CDL profile to one PDSCH performance channel."""

    profiles = {
        "CDLA30-10": ("A", 30e-9, 10),
        "CDLB100-400": ("B", 100e-9, 400),
        "CDLC300-100": ("C", 300e-9, 100),
    }
    if channel.type == "AWGN":
        return
    suffix, spread, doppler = profiles[channel.type]
    channel.DelayProfile = "CDL_customized" if customized else f"CDL-{suffix}"
    if customized:
        channel.CDL_DPA = deepcopy(CDL_PARAM[f"DPA_{suffix}"])
        channel.CDL_PCP = deepcopy(CDL_PARAM[f"PCP_{suffix}"])
    channel.DelaySpread = spread
    channel.MaximumDopplerShift = doppler
    channel.type = "CDL"
    channel.gNB_AntArraySize = [4, 8, 2]
    single_user = users == 1 if users is not None else not customized
    channel.UE_AntArraySize = [1, 1, 2 if single_user else 1]


def performance_srs_pdu(prototype: object, ue: int, users: int) -> object:
    """Build the SRS sounding PDU used by an mMIMO PDSCH case."""

    pdu = deepcopy(prototype)
    pdu.RNTI = ue
    pdu.numAntPorts = 2 if users == 1 else 1
    pdu.numSymbols = 1
    pdu.numRepetitions = 1
    pdu.numTotalUeAntennas = pdu.numAntPorts
    pdu.ueAntennasInThisSrsResourceSet = sum(
        2**antenna for antenna in range(pdu.numAntPorts)
    )
    pdu.sampledUeAntennas = pdu.ueAntennasInThisSrsResourceSet
    if users > 8:
        pdu.timeStartPosition = 10 + min(ue // 4, 3)
    elif users > 4:
        pdu.timeStartPosition = 12 + min(ue // 4, 1)
    else:
        pdu.timeStartPosition = 13
    pdu.configIndex = 63
    pdu.sequenceId = 3
    pdu.bandwidthIndex = 0
    pdu.combSize = 4
    pdu.combOffset = (1 + ue) % 4
    pdu.cyclicShift = 3
    pdu.frequencyPosition = 2
    pdu.frequencyShift = 1
    pdu.frequencyHopping = 3
    pdu.groupOrSequenceHopping = 1
    pdu.resourceType = 0
    pdu.Tsrs = 1
    pdu.Toffset = 0
    pdu.idxUE = ue
    return pdu


def _assign_mmimo_cdl_user_azimuths(ue_count: int, performance_system: _Any) -> None:
    """Spread customized mMIMO CDL path arrival azimuths over the existing UE sector."""
    if (
        ue_count > 2
        and getattr(performance_system.Chan[0], "DelayProfile", "") == "CDL_customized"
    ):
        for ue_index, user_channel in enumerate(performance_system.Chan):
            arrival_azimuth_degrees = (ue_index + 0.5) * 120 / ue_count - 60
            for cluster_path in user_channel.CDL_DPA:
                cluster_path[3] = arrival_azimuth_degrees


def build_performance_system(
    row: object,
    offset: float = 0,
    frames: int = 1,
    mode: int = 0,
    rel_num: int = 10000,
) -> object:
    """Construct one PDSCH performance system without CLI concerns."""

    case = int(row[0])
    mmimo = 3701 <= case <= 3799
    allocation = struct(
        dl=1,
        ul=int(mmimo),
        ssb=0,
        pdcch=0,
        pdsch=1,
        csirs=0,
        prach=0,
        pucch=0,
        pusch=0,
        srs=0,
        bfw=0,
    )
    system = initSysPar(
        allocation,
        rng_seed=3701 if mmimo else case,
        rng_generator="threefry",
    )
    # mMIMO uses a live per-symbol CDL realization shared by SRS and PDSCH.
    if 3701 <= case <= 3764:
        system.Chan[0].CDL_updateRateType = "perSymbol"
    control = system.SimCtrl
    control.relNum = rel_num
    control.N_frame = frames
    control.N_slot_run = 0
    control.puschHARQ.EnableAutoHARQ = 1
    control.puschHARQ.MaxTransmissions = 4
    control.timeDomainSim = 1
    control.normalize_pusch_tx_power_over_layers = 1
    control.alg.enableCfoEstimation = 1
    control.alg.enableCfoCorrection = 1
    control.alg.enableToEstimation = 1
    control.alg.enableToCorrection = 0
    control.alg.TdiMode = 1
    control.alg.enableIrc = 1
    control.alg.enableNoiseEstForZf = 0
    control.alg.listLength = 8
    control.enableUeRx = 1
    control.usePuschRxForPdsch = 1
    control.alg.enableWeightedAverageCfo = 0
    control.fp_flag_pusch_equalizer = 0
    control.compactPuschPerformanceResults = 1
    control.skipPuschEarlyHarqMeasurement = 1
    system.pdsch[0] = loadFRC(system.pdsch[0], row[1])
    system.Chan[0].type = row[2]
    system.carrier.Nant_gNB = system.pdsch[0].nrOfLayers
    system.carrier.Nant_UE = int(row[3])
    system.Chan[0].SNR = (
        float(offset) if float(offset) == 1000 else float(row[4]) + float(offset)
    )
    system.Chan[0].CFO = float(row[5])
    system.Chan[0].delay = float(row[6])
    if not mmimo:
        return system

    # MATLAB case ranges select 1, 2, 8, or 16 physical UEs.
    if case <= 3716:
        users = 1
    elif case <= 3732:
        users = 2
    elif case <= 3748:
        users = 8
    else:
        users = 16
    control.N_UE = users
    system.Chan[0].model_source = "custom"
    control.enableUlDlCoSim = 1
    control.enableDlTxBf = 1
    control.enableSrsState = 1
    control.bfw.enable_prg_chest = 1
    control.BfKnownChannel = int(case % 2 == 1)
    configure_performance_cdl(system.Chan[0], users > 2, users)
    system.Chan = [deepcopy(system.Chan[0]) for _ in range(users)]
    _assign_mmimo_cdl_user_azimuths(users, system)
    # The first half of each UE-count family updates SRS every 20 slots; the
    # second half updates every slot.
    frequently_updated = (
        set(range(3701, 3709))
        | set(range(3717, 3725))
        | set(range(3733, 3741))
        | set(range(3749, 3757))
    )
    control.nSlotSrsUpdate = 20 if case in frequently_updated else 1
    system.carrier.Nant_gNB = 64
    system.carrier.Nant_UE = 2 if users == 1 else 1
    control.CellConfigPorts = 2 if users == 1 else users
    control.checkSrsHestErr = 1
    system.testAlloc.srs = users
    system.testAlloc.pdsch = users
    # Build one SRS/PDSCH pair per UE and keep their RNTIs aligned so the
    # captured SRS channel state drives the corresponding downlink beamformer.
    system.srs = [performance_srs_pdu(system.srs[0], ue, users) for ue in range(users)]
    system.pdsch = [deepcopy(system.pdsch[0]) for _ in range(users)]
    for ue, pdu in enumerate(system.pdsch):
        pdu.RNTI = system.srs[ue].RNTI
        pdu.portIdx = ue % 8
        pdu.SCID = ue // 8
        pdu.NrOfSymbols = 14
        pdu.rbSize = 272
        pdu.prgSize = 2
        pdu.idxUE = ue
    return system


__all__ = [
    "PDSCH_PERFORMANCE_CFG",
    "PdschPerformanceRow",
    "build_performance_system",
    "configure_performance_cdl",
    "performance_case_ids",
    "performance_row",
    "performance_rows",
    "performance_srs_pdu",
]
