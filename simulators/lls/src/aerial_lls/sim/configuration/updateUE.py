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

"""Complete translation of ``config/updateUE.m`` and local subfunctions."""

from __future__ import annotations

import importlib
from copy import deepcopy
from typing import Any, Sequence

from aerial_lls.common.table_loader import loadTable
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.sim.configuration.updateCarrier import updateCarrier


def updateUE(SysPar, UE, idxUE):
    UE.Mac = UeMacUpdateConfig(SysPar, UE.Mac, idxUE)
    UE.FAPIconfig = UeMacUpdateConfigToPhy(UE.Mac, UE.FAPIconfig)
    UE.Phy = UePhyUpdateConfig(UE.FAPIconfig, UE.Phy)
    return UE


def _collect_ue_mac_transmit_configurations(
    SysPar: Any, Mac: Any, idxUE: int, tx_alloc: Sequence[Any]
) -> tuple[list[Any], int, list[Any], list[Any], list[Any]]:
    """Collect scheduled uplink configurations while preserving PRACH fallback replacement."""
    prach = []
    prach_count = 0
    pucch = []
    pusch = []
    srs = []
    if "prach" in SysPar and SysPar.prach:
        prach = [
            _find_preamble(
                deepcopy(SysPar.prach[0]), Mac.Config.carrier, Mac.Config.table
            )
        ]
    for allocation in tx_alloc:
        channel = allocation.type
        index = int(allocation.idx)
        if channel == "prach":
            item = _find_preamble(
                deepcopy(SysPar.prach[index]), Mac.Config.carrier, Mac.Config.table
            )
            item.prmbIdx = (item.prmbIdx + idxUE * 3) % 64
            # MATLAB initializes ``prach{1}`` as a fallback and then assigns
            # the first scheduled PRACH to that same cell.  Appending here
            # leaves the fallback at index zero, so UEtransmitter sends the
            # wrong PRACH in a multi-slot schedule.
            if prach_count < len(prach):
                prach[prach_count] = item
            else:
                prach.append(item)
            prach_count += 1
        elif channel == "pucch":
            pucch.append(deepcopy(SysPar.pucch[index]))
        elif channel == "pusch":
            item = deepcopy(SysPar.pusch[index])
            item.gNB_idxPusch = index
            pusch.append(item)
        elif channel == "srs":
            srs.append(deepcopy(SysPar.srs[index]))
        else:
            raise ValueError("allocType is not supported...")
    return (prach, prach_count, pucch, pusch, srs)


def _update_ue_mac_ssb_configuration(SysPar: Any, Mac: Any) -> None:
    """Refresh the SSB symbol count and existing forced-slot bitmap selection."""
    if "ssb" in SysPar:
        ssb = deepcopy(SysPar.ssb)
        symbols = _find_ssb_symbols(
            fc=Mac.Config.carrier.carrierFreq,
            duplex=Mac.Config.carrier.duplex,
            case_type=ssb.caseType,
            ssb=ssb,
        )
        ssb.L_max = len(symbols)
        ssb.block_idx = 0
        if SysPar.SimCtrl.genTV.forceSlotIdxFlag:
            first = next(
                (index for (index, enabled) in enumerate(ssb.ssbBitMap) if enabled),
                None,
            )
            ssb.block_idx = [] if first is None else first // 2 * 2
        Mac.Config.ssb = ssb


def _collect_ue_mac_receive_configurations(
    SysPar: Any, rx_alloc: Sequence[Any], pusch: list[Any]
) -> tuple[list[Any], list[Any], list[Any]]:
    """Collect downlink configurations with the existing translated PDSCH/PUSCH indexing."""
    pdcch = []
    pdsch = []
    csirs = []
    for allocation in rx_alloc:
        channel = allocation.type
        index = int(allocation.idx)
        if channel == "ssb":
            continue
        if channel == "pdcch":
            pdcch.append(deepcopy(SysPar.pdcch[index]))
        elif channel == "pdsch":
            # Preserve the source's idxPusch/``pusch{idxPusch}`` behavior.
            # MATLAB cell assignment grows both local cells dynamically even
            # when this DL configuration has no PUSCH TX allocation.
            matlab_idx_pusch = len(pusch)
            while len(pdsch) <= matlab_idx_pusch:
                pdsch.append(struct())
            while len(pusch) <= matlab_idx_pusch:
                pusch.append(struct())
            pdsch[matlab_idx_pusch] = deepcopy(SysPar.pdsch[index])
            pusch[matlab_idx_pusch].UE_idxPdsch = index
        elif channel == "csirs":
            csirs.append(deepcopy(SysPar.csirs[index]))
        else:
            raise ValueError("allocType is not supported...")
    return (pdcch, pdsch, csirs)


def UeMacUpdateConfig(SysPar, Mac, idxUE):
    tx_alloc = SysPar.SimCtrl.UE[idxUE].tx.alloc
    Mac.tx.alloc = deepcopy(tx_alloc)
    prach, prach_count, pucch, pusch, srs = _collect_ue_mac_transmit_configurations(
        SysPar=SysPar, Mac=Mac, idxUE=idxUE, tx_alloc=tx_alloc
    )

    # Match ``if idxPrach > 1``: a slot without a PRACH allocation retains
    # the UE's existing PRACH configuration.
    if prach_count:
        Mac.Config.prach = prach
    if pucch:
        Mac.Config.pucch = pucch
    if pusch:
        previous = getattr(Mac.Config, "pusch", [])
        for index, item in enumerate(pusch):
            item.harqState = (
                previous[index].harqState
                if index < len(previous) and "harqState" in previous[index]
                else struct()
            )
        Mac.Config.pusch = pusch
    if srs:
        Mac.Config.srs = srs

    rx_alloc = SysPar.SimCtrl.UE[idxUE].rx.alloc
    Mac.rx.alloc = deepcopy(rx_alloc)
    _update_ue_mac_ssb_configuration(SysPar, Mac)

    pdcch, pdsch, csirs = _collect_ue_mac_receive_configurations(
        SysPar, rx_alloc, pusch
    )
    if pdcch:
        Mac.Config.pdcch = pdcch
    if pdsch:
        Mac.Config.pdsch = pdsch
    if csirs:
        Mac.Config.csirs = csirs
    return Mac


def UeMacUpdateConfigToPhy(Mac, FAPIconfig):
    FAPIconfig.PrachConfig = UeGenMac2PhyConfig(Mac.Config, "prach")
    return FAPIconfig


def UeGenMac2PhyConfig(MacConfig, configType):
    carrier = MacConfig.carrier
    if configType == "carrier":
        return struct(
            dlBandwidth=carrier.BW,
            dlFrequency=carrier.carrierFreq * 1e6,
            dlk0=carrier.k0_mu,
            dlGridSize=carrier.N_grid_size_mu,
            numTxAnt=carrier.Nant_UE,
            uplinkBandwidth=carrier.BW,
            uplinkFrequency=carrier.carrierFreq * 1e6,
            ulk0=carrier.k0_mu,
            ulGridSize=carrier.N_grid_size_mu,
            numRxAnt=carrier.Nant_UE,
            FrequencyShift7p5KHz=carrier.freqShift7p5KHz,
            mu=carrier.mu,
            dmrsTypeAPos=carrier.dmrsTypeAPos,
        )
    if configType == "cell":
        return struct(
            phyCellId=carrier.N_ID_CELL,
            FrameDuplexType=carrier.duplex,
            SFN_start=carrier.SFN_start,
        )
    if configType == "tdd":
        periods = [0.5, 0.625, 1, 1.25, 2, 2.5, 5, 10]
        if carrier.TddPeriod not in periods:
            raise ValueError("TddPeriod is not supported...")
        return struct(
            TddPeriod=periods.index(carrier.TddPeriod), SlotConfig=carrier.SlotConfig
        )
    if configType == "ssb":
        ssb = MacConfig.ssb
        periods = [5, 10, 20, 40, 80, 160]
        period = ssb.periodFrame * 10
        if period not in periods:
            raise ValueError("SsbPeriod is not supported...")
        return struct(
            betaPss=ssb.betaPss,
            BchPayload=1,
            ScsCommon=carrier.mu,
            SsbOffsetPointA=ssb.SsbOffsetPointA,
            SsbPeriod=periods.index(period),
            ssbSubcarrierOffset=ssb.ssbSubcarrierOffset,
            MIB=0,
            SsbMask=[0, 0],
            ssPbchMultipleCarriersInABand=0,
            multipleCellsSsPbchInACarrier=0,
            L_max=ssb.L_max,
            n_hf=ssb.n_hf,
        )
    if configType in ("pdcch", "pdsch", "csirs", "pucch", "pusch", "srs"):
        return []
    if configType == "prach":
        prach = MacConfig.prach[0]
        return struct(
            prachSequenceLength=0
            if str(prach.preambleFormat) in ("0", "1", "2", "3")
            else 1,
            prachSubCSpacing=carrier.mu,
            restrictedSetConfig=prach.restrictedSet,
            numPrachFdOccasions=prach.msg1_FDM,
            prachConfigIndex=prach.configurationIndex,
            prachRootSequenceIndex=prach.rootSequenceIndex,
            numRootSequences=0,
            k1=prach.k1,
            prachZeroCorrConf=prach.zeroCorrelationZone,
            numUnusedRootSequences=0,
            SsbPerRach=0,
            prachMultipleCarriersInABand=0,
            n_RA_start=prach.n_RA_start,
            ssbIdx=prach.ssbIdx,
        )
    return struct()


def UePhyUpdateConfig(FAPIconfig, Phy):
    Phy.Config.table = loadTable()
    # MATLAB's detector reads the process-global ``SimCtrl``.  The Python
    # translation carries that global through the lookup table instead; keep
    # it attached when a multi-slot configuration reloads the table.
    Phy.Config.table.SimCtrl = FAPIconfig.get("SimCtrl", Phy.Config.get("SimCtrl"))
    carrier_config = FAPIconfig.CarrierConfig
    cell_config = FAPIconfig.CellConfig
    tdd_config = FAPIconfig.TddConfig
    _unused_ssb_config = FAPIconfig.SsbConfig
    prach_config = FAPIconfig.PrachConfig

    carrier = struct(
        T_c=1 / (480e3 * 4096),
        T_s=1 / (15e3 * 2048),
        k_const=64,
        N_sc_RB=12,
        N_subframe=10,
        T_subframe=1e-3,
        carrierFreq=carrier_config.dlFrequency / 1e6,
        duplex=cell_config.FrameDuplexType,
        CpType=0,
        mu=carrier_config.mu,
        N_grid_start_mu=0,
        N_grid_size_mu=carrier_config.dlGridSize,
        BW=carrier_config.dlBandwidth,
        N_BWP_start=0,
        N_ID_CELL=cell_config.phyCellId,
        SFN_start=cell_config.SFN_start,
        numTxAnt=carrier_config.numTxAnt,
        numRxAnt=carrier_config.numRxAnt,
        dmrsTypeAPos=carrier_config.dmrsTypeAPos,
        carrierFreqSource="FAPI",
    )
    periods = [0.5, 0.625, 1, 1.25, 2, 2.5, 5, 10]
    carrier.TddPeriod = periods[int(tdd_config.TddPeriod)]
    carrier.SlotConfig = tdd_config.SlotConfig
    carrier = updateCarrier(carrier)

    prach = struct(
        configurationIndex=prach_config.prachConfigIndex,
        msg1_FDM=prach_config.numPrachFdOccasions,
        n_RA_start=prach_config.n_RA_start,
        ssbIdx=prach_config.ssbIdx,
        zeroCorrelationZone=prach_config.prachZeroCorrConf,
        restrictedSet=prach_config.restrictedSetConfig,
    )
    prach = _find_preamble(prach, carrier, Phy.Config.table)
    prach.prachRootSequenceIndex = prach_config.prachRootSequenceIndex
    Phy.Config.prach = prach
    return Phy


def _find_preamble(prach, carrier, table):
    function = _required("aerial_lls.prach.findPreambleTfLoc", "findPreambleTfLoc")
    return function(prach, carrier, table)


def _find_ssb_symbols(fc, duplex, case_type, ssb):
    function = _required("aerial_lls.ssb.findSsbSymIdx", "findSsbSymIdx")
    return function(fc, duplex, case_type, ssb)


def _required(module_name: str, symbol: str):
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"Required conversion dependency {module_name}.{symbol} is missing"
        ) from exc
    return getattr(module, symbol)
