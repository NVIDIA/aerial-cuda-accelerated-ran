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

"""Complete structural translation of ``nr_matlab/config/initUE.m``."""

from __future__ import annotations

from copy import deepcopy

from aerial_lls.common.table_loader import loadTable
from aerial_lls.interop.matlab.structure import MatlabStruct as _MatlabStruct
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.prach.findPreambleTfLoc import findPreambleTfLoc
from aerial_lls.sim.configuration.updateCarrier import updateCarrier
from aerial_lls.ssb.findSsbSymIdx import findSsbSymIdx


def initUE(SysPar, idxUE):
    """Initialize one UE; ``idxUE`` is the Python zero-based UE index."""
    Mac = UeMacInitConfig(SysPar, idxUE)
    FAPIconfig = UeMacSendConfigToPhy(Mac)
    Phy = UePhyInitConfig(FAPIconfig)
    return struct(idxUE=idxUE, Mac=Mac, FAPIconfig=FAPIconfig, Phy=Phy)


def _project_ue_downlink_allocations(
    system_parameters: _MatlabStruct, receive_allocations: list[_MatlabStruct]
) -> tuple[list[_MatlabStruct], list[_MatlabStruct], list[_MatlabStruct]]:
    """Copy the UE's selected downlink PDUs and retain their original allocation indices."""
    pdcch, pdsch, csirs = ([], [], [])
    for allocation in receive_allocations:
        allocation_index = int(allocation.idx)
        if allocation.type == "ssb":
            continue
        if allocation.type == "pdcch":
            pdcch.append(deepcopy(system_parameters.pdcch[allocation_index]))
        elif allocation.type == "pdsch":
            # MAT-007: the MATLAB source uses idxPusch/pusch here. Apply the
            # intended idxPdsch/pdsch mapping so a DL-only UE can initialize.
            pdsch_configuration = deepcopy(system_parameters.pdsch[allocation_index])
            pdsch_configuration.UE_idxPdsch = allocation_index
            pdsch.append(pdsch_configuration)
        elif allocation.type == "csirs":
            csirs.append(deepcopy(system_parameters.csirs[allocation_index]))
        else:
            raise ValueError("allocType is not supported")
    return (pdcch, pdsch, csirs)


def UeMacInitConfig(SysPar, idxUE):
    config = struct(
        carrier=deepcopy(SysPar.carrier), table=loadTable(), SimCtrl=SysPar.SimCtrl
    )
    tx_alloc = deepcopy(SysPar.SimCtrl.UE[idxUE].tx.alloc)
    prach = [findPreambleTfLoc(deepcopy(SysPar.prach[0]), config.carrier, config.table)]
    pucch, pusch, srs = [], [], []
    idxPrach = 0
    for allocation in tx_alloc:
        index = int(allocation.idx)
        if allocation.type == "prach":
            item = findPreambleTfLoc(
                deepcopy(SysPar.prach[index]), config.carrier, config.table
            )
            item.prmbIdx = (item.prmbIdx + idxUE * 3) % 64
            # MATLAB writes prach{idxPrach}, replacing the unconditional first entry.
            _set_cell(prach, idxPrach, item)
            idxPrach += 1
        elif allocation.type == "pucch":
            pucch.append(deepcopy(SysPar.pucch[index]))
        elif allocation.type == "pusch":
            item = deepcopy(SysPar.pusch[index])
            item.gNB_idxPusch = index
            item.harqState = struct()
            pusch.append(item)
        elif allocation.type == "srs":
            srs.append(deepcopy(SysPar.srs[index]))
        else:
            raise ValueError("allocType is not supported")
    config.prach, config.pucch, config.pusch, config.srs = prach, pucch, pusch, srs

    rx_alloc = deepcopy(SysPar.SimCtrl.UE[idxUE].rx.alloc)
    config.ssb = deepcopy(SysPar.ssb)
    pdcch, pdsch, csirs = _project_ue_downlink_allocations(SysPar, rx_alloc)
    config.pdcch, config.pdsch, config.csirs = pdcch, pdsch, csirs

    config.carrier.idxFrame = config.carrier.SFN_start
    config.carrier.idxSubframe = 0
    config.carrier.idxSlot = 0
    config.carrier.idxSlotInFrame = 0
    symbols = findSsbSymIdx(
        fc=config.carrier.carrierFreq,
        duplex=config.carrier.duplex,
        caseType=config.ssb.caseType,
        ssb=config.ssb,
    )
    config.ssb.L_max = len(symbols)
    config.ssb.block_idx = 0
    if SysPar.SimCtrl.genTV.forceSlotIdxFlag:
        first = next(
            (i for i, enabled in enumerate(config.ssb.ssbBitMap) if enabled),
            None,
        )
        # MATLAB: find(ssbBitMap, 1)-1 is empty for an all-zero bitmap, and
        # floor(empty/2)*2 remains empty.  Negative/bug configurations rely
        # on that propagation rather than raising during UE initialization.
        config.ssb.block_idx = [] if first is None else (first // 2) * 2
    return struct(Config=config, tx=struct(alloc=tx_alloc), rx=struct(alloc=rx_alloc))


def UeMacSendConfigToPhy(Mac):
    config = Mac.Config
    return struct(
        SimCtrl=config.SimCtrl,
        CarrierConfig=UeGenMac2PhyConfig(config, "carrier"),
        CellConfig=UeGenMac2PhyConfig(config, "cell"),
        TddConfig=UeGenMac2PhyConfig(config, "tdd"),
        SsbConfig=UeGenMac2PhyConfig(config, "ssb"),
        PdcchConfig=UeGenMac2PhyConfig(config, "pdcch"),
        PdschConfig=UeGenMac2PhyConfig(config, "pdsch"),
        CsirsConfig=UeGenMac2PhyConfig(config, "csirs"),
        PrachConfig=UeGenMac2PhyConfig(config, "prach"),
        PucchConfig=UeGenMac2PhyConfig(config, "pucch"),
        PuschConfig=UeGenMac2PhyConfig(config, "pusch"),
        SrsConfig=UeGenMac2PhyConfig(config, "srs"),
    )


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
            raise ValueError("TddPeriod is not supported")
        return struct(
            TddPeriod=periods.index(carrier.TddPeriod), SlotConfig=carrier.SlotConfig
        )
    if configType == "ssb":
        ssb = MacConfig.ssb
        periods = [5, 10, 20, 40, 80, 160]
        period = ssb.periodFrame * 10
        if period not in periods:
            raise ValueError("SsbPeriod is not supported")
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


def UePhyInitConfig(FAPIconfig):
    table = loadTable()
    table.SimCtrl = FAPIconfig.get("SimCtrl")
    cc, cell, tdd, ssbc, prachc = (
        FAPIconfig.CarrierConfig,
        FAPIconfig.CellConfig,
        FAPIconfig.TddConfig,
        FAPIconfig.SsbConfig,
        FAPIconfig.PrachConfig,
    )
    carrier = struct(
        carrierFreq=cc.dlFrequency / 1e6,
        duplex=cell.FrameDuplexType,
        CpType=0,
        mu=cc.mu,
        N_grid_start_mu=0,
        N_grid_size_mu=cc.dlGridSize,
        BW=cc.dlBandwidth,
        N_BWP_start=0,
        N_ID_CELL=cell.phyCellId,
        SFN_start=cell.SFN_start,
        numTxAnt=cc.numTxAnt,
        numRxAnt=cc.numRxAnt,
        Nant_UE=cc.numTxAnt,
        dmrsTypeAPos=cc.dmrsTypeAPos,
    )
    carrier.TddPeriod = [0.5, 0.625, 1, 1.25, 2, 2.5, 5, 10][int(tdd.TddPeriod)]
    carrier.SlotConfig = tdd.SlotConfig
    updateCarrier(carrier)
    prach = struct(
        configurationIndex=prachc.prachConfigIndex,
        msg1_FDM=prachc.numPrachFdOccasions,
        n_RA_start=prachc.n_RA_start,
        ssbIdx=prachc.ssbIdx,
        zeroCorrelationZone=prachc.prachZeroCorrConf,
        restrictedSet=prachc.restrictedSetConfig,
    )
    prach = findPreambleTfLoc(prach, carrier, table)
    prach.prachRootSequenceIndex = prachc.prachRootSequenceIndex
    carrier.idxFrame = carrier.SFN_start
    carrier.idxSubframe = carrier.idxSlot = carrier.idxSlotInFrame = 0
    ssb = struct(
        periodFrame=[5, 10, 20, 40, 80, 160][int(ssbc.SsbPeriod)],
        betaPss=ssbc.betaPss,
        ssbSubcarrierOffset=ssbc.ssbSubcarrierOffset,
        SsbOffsetPointA=ssbc.SsbOffsetPointA,
        L_max=ssbc.L_max,
        n_hf=ssbc.n_hf,
    )
    pusch = struct(harqProcess=[None] * 16, pduList=[])
    config = struct(
        table=table,
        carrier=carrier,
        ssb=ssb,
        pdcch=[],
        pdsch=[],
        csirs=[],
        prach=prach,
        pucch=struct(),
        pusch=pusch,
        srs=[],
        preambleBufferValid=0,
        SimCtrl=FAPIconfig.get("SimCtrl"),
    )
    return struct(
        Config=config, tx=struct(Xtf_frame=[], Xtf_prach_frame=[]), Gtruth=struct()
    )


def _set_cell(values, index, item) -> None:
    while len(values) <= index:
        values.append(None)
    values[index] = item
