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

"""Complete structural translation of ``config/initgNB.m``."""

from __future__ import annotations

import importlib
from copy import deepcopy
from functools import lru_cache

import numpy as np

from aerial_lls.common.table_loader import loadTable
from aerial_lls.fronthaul.fp16 import fp16nv
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.sim.configuration.derive_pusch_rkhs_objects import (
    derive_pusch_rkhs_objects,
)
from aerial_lls.sim.configuration.derive_srs_rkhs_objects import derive_srs_rkhs_objects
from aerial_lls.sim.configuration.initSrsBuff import initSrsBuff
from aerial_lls.sim.configuration.updateCarrier import updateCarrier


def initgNB(SysPar):
    Mac = gNbMacInitConfig(SysPar)
    FAPIconfig = gNbMacSendConfigToPhy(Mac)
    Phy = gNbPhyInitConfig(FAPIconfig, SysPar)
    Phy.Chan_DL = SysPar.Chan_DL
    Phy.Chan_UL = SysPar.Chan_UL
    return struct(
        Mac=Mac,
        FAPIconfig=FAPIconfig,
        Phy=Phy,
    )


def gNbMacInitConfig(SysPar):
    config = struct(
        SimCtrl=SysPar.SimCtrl,
        carrier=deepcopy(SysPar.carrier),
        table=loadTable(),
        ssb=deepcopy(SysPar.ssb),
        pdcch=deepcopy(SysPar.pdcch),
        pdsch=deepcopy(SysPar.pdsch),
        csirs=deepcopy(SysPar.csirs),
        srs=deepcopy(SysPar.srs),
        bfw=deepcopy(SysPar.bfw),
        pucch=deepcopy(SysPar.pucch),
        pusch=deepcopy(SysPar.pusch),
    )
    config.prach = [
        _find_preamble(deepcopy(item), config.carrier, config.table)
        for item in SysPar.prach
    ]
    config.carrier.idxFrame = config.carrier.SFN_start
    config.carrier.idxSubframe = 0
    config.carrier.idxSlot = 0
    config.carrier.idxSlotInFrame = 0
    symbols = _find_ssb_symbols(
        fc=config.carrier.carrierFreq,
        duplex=config.carrier.duplex,
        case_type=config.ssb.caseType,
        ssb=config.ssb,
    )
    config.ssb.L_max = len(symbols)
    config.ssb.block_idx = 0
    if SysPar.SimCtrl.genTV.forceSlotIdxFlag:
        first = next(
            (index for index, enabled in enumerate(config.ssb.ssbBitMap) if enabled),
            None,
        )
        config.ssb.block_idx = [] if first is None else (first // 2) * 2
    return struct(
        Config=config,
        tx=struct(alloc=deepcopy(SysPar.SimCtrl.gNB.tx.alloc)),
        rx=struct(alloc=deepcopy(SysPar.SimCtrl.gNB.rx.alloc)),
    )


def gNbMacSendConfigToPhy(Mac):
    config = Mac.Config
    return struct(
        CarrierConfig=genMac2PhyConfig(config, "carrier"),
        CellConfig=genMac2PhyConfig(config, "cell"),
        TddConfig=genMac2PhyConfig(config, "tdd"),
        SsbConfig=genMac2PhyConfig(config, "ssb"),
        PdcchConfig=genMac2PhyConfig(config, "pdcch"),
        PdschConfig=genMac2PhyConfig(config, "pdsch"),
        CsirsConfig=genMac2PhyConfig(config, "csirs"),
        PrachConfig=genMac2PhyConfig(config, "prach"),
        PucchConfig=genMac2PhyConfig(config, "pucch"),
        PuschConfig=genMac2PhyConfig(config, "pusch"),
        SrsConfig=genMac2PhyConfig(config, "srs"),
    )


def genMac2PhyConfig(MacConfig, configType):
    carrier = MacConfig.carrier
    if configType == "carrier":
        return struct(
            dlBandwidth=carrier.BW,
            dlFrequency=carrier.carrierFreq * 1e6,
            dlk0=carrier.k0_mu,
            dlGridSize=carrier.N_grid_size_mu,
            numTxAnt=carrier.Nant_gNB,
            numRxAntSrs=carrier.Nant_gNB_srs,
            uplinkBandwidth=carrier.BW,
            uplinkFrequency=carrier.carrierFreq * 1e6,
            ulk0=carrier.k0_mu,
            ulGridSize=carrier.N_grid_size_mu,
            numRxAnt=carrier.Nant_gNB,
            FrequencyShift7p5KHz=carrier.freqShift7p5KHz,
            dmrsTypeAPos=carrier.dmrsTypeAPos,
            numTxPort=carrier.N_FhPort_DL,
            numRxPort=carrier.N_FhPort_UL,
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
    if configType in ("pdcch", "pdsch", "csirs", "pucch", "pusch", "srs", "bfw"):
        return []
    if configType == "prach":
        output = []
        for prach in MacConfig.prach:
            output.append(
                struct(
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
                    force_thr0=prach.force_thr0,
                )
            )
        return output
    return struct()


def gNbPhyInitConfig(FAPIconfig, SysPar):
    table = loadTable()
    cc = FAPIconfig.CarrierConfig
    cell = FAPIconfig.CellConfig
    tdd = FAPIconfig.TddConfig
    ssb_config = FAPIconfig.SsbConfig
    carrier = struct(
        carrierFreq=cc.dlFrequency / 1e6,
        duplex=cell.FrameDuplexType,
        CpType=0,
        mu=ssb_config.ScsCommon,
        N_grid_start_mu=0,
        N_grid_size_mu=cc.dlGridSize,
        BW=cc.dlBandwidth,
        N_BWP_start=0,
        N_ID_CELL=cell.phyCellId,
        SFN_start=cell.SFN_start,
        numTxAnt=cc.numTxAnt,
        numRxAnt=cc.numRxAnt,
        Nant_gNB=cc.numRxAnt,
        Nant_gNB_srs=cc.numRxAntSrs,
        numTxPort=cc.numTxPort,
        numRxPort=cc.numRxPort,
        N_FhPort_DL=cc.numTxPort,
        N_FhPort_UL=cc.numRxPort,
        dmrsTypeAPos=cc.dmrsTypeAPos,
        carrierFreqSource="FAPI",
    )
    carrier.TddPeriod = [0.5, 0.625, 1, 1.25, 2, 2.5, 5, 10][int(tdd.TddPeriod)]
    carrier.SlotConfig = tdd.SlotConfig
    carrier = updateCarrier(carrier, SysPar.SimCtrl)
    carrier.idxFrame = carrier.SFN_start
    carrier.idxSubframe = 0
    carrier.idxSlot = 0
    carrier.idxSlotInFrame = 0

    ssb = struct(
        periodFrame=[5, 10, 20, 40, 80, 160][int(ssb_config.SsbPeriod)],
        betaPss=ssb_config.betaPss,
        ssbSubcarrierOffset=ssb_config.ssbSubcarrierOffset,
        SsbOffsetPointA=ssb_config.SsbOffsetPointA,
        L_max=ssb_config.L_max,
        n_hf=ssb_config.n_hf,
    )
    prach = []
    for config in FAPIconfig.PrachConfig:
        item = struct(
            configurationIndex=config.prachConfigIndex,
            msg1_FDM=config.numPrachFdOccasions,
            n_RA_start=config.n_RA_start,
            ssbIdx=config.ssbIdx,
            zeroCorrelationZone=config.prachZeroCorrConf,
            restrictedSet=config.restrictedSetConfig,
        )
        item = _find_preamble(item, carrier, table)
        item.prachRootSequenceIndex = config.prachRootSequenceIndex
        item.force_thr0 = config.force_thr0
        prach.append(item)

    _derive_channel_estimation_tables(table, carrier, SysPar.SimCtrl)
    # MATLAB creates a scalar struct; translated receiver storage uses a
    # one-element cell/list to preserve its allocation indexing.
    pusch = [struct(harqState=struct())]
    phy = struct(
        Config=struct(
            SimCtrl=SysPar.SimCtrl,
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
            bfw=[],
            preambleBufferValid=np.zeros(len(prach)),
        )
    )
    buffers = []
    starts = []
    valid_starts = []
    valid_counts = []
    for index in range(int(SysPar.SimCtrl.bf.N_SRS_CHEST_BUFF)):
        parameters = SysPar.srsChEstBuff[index]
        buffers.append(initSrsBuff(SysPar.chan_BF[index], parameters))
        starts.append(parameters.startPrbGrp)
        valid_starts.append(parameters.startValidPrg)
        valid_counts.append(parameters.nValidPrg)
    database = struct(
        srsChEstBuff=buffers,
        startPrbGrps=starts,
        startValidPrg=valid_starts,
        nValidPrg=valid_counts,
    )
    if buffers:
        database.prbGrpSize = SysPar.srsChEstBuff[0].prbGrpSize
    phy.srsChEstDatabase = database
    phy.srsState = []
    return phy


def _derive_channel_estimation_tables(table, carrier, SimCtrl) -> None:
    table.update(
        _channel_estimation_tables(
            int(carrier.mu),
            float(SimCtrl.delaySpread),
            int(SimCtrl.fp16AlgoSel),
        )
    )


@lru_cache(maxsize=None)
def _channel_estimation_tables(mu, delay_spread, fp16_algo_sel):
    """Build deterministic estimator assets once per process/configuration."""

    table = struct()
    spacing = 15e3 * 2**mu
    for field, module, symbol, arguments in (
        (
            "W_lower",
            "aerial_lls.pdsch.derive_legacy_lower",
            "derive_legacy_lower",
            (1e-3, spacing),
        ),
        (
            "W_middle",
            "aerial_lls.pdsch.derive_legacy_middle",
            "derive_legacy_middle",
            (1e-3, spacing),
        ),
        (
            "W_upper",
            "aerial_lls.pdsch.derive_legacy_upper",
            "derive_legacy_upper",
            (1e-3, spacing),
        ),
        (
            "W4_upper",
            "aerial_lls.pdsch.derive_upper_filter",
            "derive_upper_filter",
            (1e-3, spacing),
        ),
        (
            "W4_middle",
            "aerial_lls.pdsch.derive_middle_filter",
            "derive_middle_filter",
            (1e-3, spacing),
        ),
        (
            "W4_lower",
            "aerial_lls.pdsch.derive_lower_filter",
            "derive_lower_filter",
            (1e-3, spacing),
        ),
        (
            "W3",
            "aerial_lls.pdsch.derive_small_filter",
            "derive_small_filter",
            (3, 1e-3, spacing),
        ),
        (
            "W2",
            "aerial_lls.pdsch.derive_small_filter",
            "derive_small_filter",
            (2, 1e-3, spacing),
        ),
        (
            "W1",
            "aerial_lls.pdsch.derive_small_filter",
            "derive_small_filter",
            (1, 1e-3, spacing),
        ),
        (
            "W53",
            "aerial_lls.pdsch.derive_small_filter_with_vPRBs",
            "derive_small_filter_with_vPRBs",
            (5, 3, -1, 1e-3, spacing),
        ),
    ):
        table[field] = _required(module, symbol)(*arguments)
    table.push_rkhs_tables = derive_pusch_rkhs_objects()
    table.srs_rkhs_tables = derive_srs_rkhs_objects()

    build_srs = _required("aerial_lls.srs.build_SRS_filter", "build_SRS_filter")
    wide = (
        (2, 1, 2e-6),
        (2, 2, 2e-6),
        (2, 4, 2e-6),
        (2, 8, 1.5e-6),
        (4, 1, 2e-6),
        (4, 2, 2e-6),
        (4, 4, 1.5e-6),
        (4, 6, 0.2e-6),
        (4, 12, 0.01e-6),
    )
    for comb, ports, spread in wide:
        table[f"W_comb{comb}_nPorts{ports}_wide"] = build_srs(comb, ports, spread, 0.4)
    narrow = (
        (2, 1, 1e-6),
        (2, 2, 1e-6),
        (2, 4, 1e-6),
        (2, 8, 0.25e-6),
        (4, 1, 1e-6),
        (4, 2, 1e-6),
        (4, 4, 0.25e-6),
        (4, 6, 0.01e-6),
        (4, 12, 0.01e-6),
    )
    for comb, ports, spread in narrow:
        weights, debias = build_srs(comb, ports, spread, 0, return_debias=True)
        table[f"W_comb{comb}_nPorts{ports}_narrow"] = weights
        table[f"noisEstDebias_comb{comb}_nPorts{ports}"] = debias

    tau = (
        (delay_spread - delay_spread / 8) / 2 if delay_spread > 0 else (2e-6 - 2e-7) / 2
    )
    f_dmrs = spacing * np.arange(0, 8 * 12, 2)
    f_data = spacing * np.arange(-1, 8 * 12)
    shift = np.exp(2j * np.pi * tau * f_dmrs)
    unshift = np.exp(-2j * np.pi * tau * f_data)
    shift = fp16nv(shift.real, fp16_algo_sel) + 1j * fp16nv(shift.imag, fp16_algo_sel)
    unshift = fp16nv(unshift.real, fp16_algo_sel) + 1j * fp16nv(
        unshift.imag, fp16_algo_sel
    )
    table.shiftSeq = shift
    table.shiftSeq4 = shift[:24]
    table.unShiftSeq = unshift
    table.unShiftSeq4 = unshift[:49]
    return table


def _find_preamble(prach, carrier, table):
    return _required("aerial_lls.prach.findPreambleTfLoc", "findPreambleTfLoc")(
        prach, carrier, table
    )


def _find_ssb_symbols(fc, duplex, case_type, ssb):
    return _required("aerial_lls.ssb.findSsbSymIdx", "findSsbSymIdx")(
        fc, duplex, case_type, ssb
    )


def _required(module_name, symbol):
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"Required conversion dependency {module_name}.{symbol} is missing"
        ) from exc
    return getattr(module, symbol)
