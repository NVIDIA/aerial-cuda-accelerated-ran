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

"""Compose the PUSCH detector algorithm for PDSCH performance receive.

This is a distinct, authored PDSCH performance algorithm selected by
``SimCtrl.usePuschRxForPdsch``. Its cross-channel composition belongs in the
slot layer; the typed request and result contracts remain owned by PDSCH.
"""

from __future__ import annotations

import math
from dataclasses import dataclass as _dataclass
from dataclasses import field as _field
from dataclasses import replace as _replace
from functools import lru_cache
from types import ModuleType as _ModuleType
from typing import Any as _Any

import torch

from aerial_lls.common.pxsch.allocation import derive_alloc_main
from aerial_lls.common.pxsch.coding import derive_coding_main
from aerial_lls.common.pxsch.descrambling import descramble_bits
from aerial_lls.common.pxsch.dmrs import derive_dmrs_main
from aerial_lls.common.pxsch.dmrs_sequence import (
    cached_gen_dmrs_sym_torch,
    gen_dmrs_sym,
)
from aerial_lls.common.pxsch.soft_demapper import softDemapper, softDemapper_torch
from aerial_lls.common.varray.Varray import Varray
from aerial_lls.fec.crc import CRC_decode, CRC_decode_torch
from aerial_lls.fec.ldpc.decoder import (
    LDPC_decode,
    LDPC_decode_torch,
    prepare_ldpc_state,
)
from aerial_lls.fec.ldpc.desegmentation import block_desegment, block_desegment_torch
from aerial_lls.fec.ldpc.rate_recovery import (
    derate_match,
    derate_match_prepared_torch,
    prepare_derate_match_state,
)
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.pdsch.receiver import PdschPuschStyleRequest, PdschRxResult
from aerial_lls.pusch.apply_equalizer_tdi import apply_equalizer_tdi
from aerial_lls.pusch.apply_interpolation import apply_interpolation
from aerial_lls.pusch.chan_estimation import chan_estimation
from aerial_lls.pusch.compute_uciOnPuschMux_descriptor import (
    compute_uciOnPuschMux_descriptor,
)
from aerial_lls.pusch.derive_equalizer import derive_equalizer
from aerial_lls.pusch.derive_equalizer_mmse_irc import derive_equalizer_mmse_irc
from aerial_lls.pusch.embed_dmrs_UL import embed_dmrs_UL
from aerial_lls.pusch.gen_dmrs_dftsofdm import (
    cached_gen_dmrs_dftsofdm_torch,
    gen_dmrs_dftsofdm,
)
from aerial_lls.pusch.legacy_harq import combine_harq_llrs_torch
from aerial_lls.pusch.pusch_ChEst_LS_delayEst_MMSE import (
    _apply_ChEst_LS_main,
    _apply_ChEst_MMSE_filter_main,
    pusch_ChEst_LS_delayEst_MMSE,
)
from aerial_lls.pusch.pusch_ChEst_LS_delayEst_MMSE import (
    derive_chest_mmse_coeff as derive_chest_mmse_coeff,
)
from aerial_lls.pusch.pusch_frontend_torch import (
    apply_equalizer_tdi_torch,
    derive_equalizer_mmse_irc_torch,
    derive_equalizer_torch,
    estimate_cfo_to_torch,
    estimate_noise_covariance_torch,
    interpolate_torch,
    pusch_chest_torch,
    pusch_ls_mmse_torch,
)
from aerial_lls.pusch.pusch_rkhs_chEst import pusch_rkhs_chEst
from aerial_lls.pusch.rateMatchSeqLenTx import rateMatchSeqLen, rateMatchSeqLenTx
from aerial_lls.pusch.uci_rmsimplex_decode import (
    prepare_uci_decoder_state,
    uci_rmsimplex_decode,
    uci_rmsimplex_decode_torch,
)
from aerial_lls.pusch.uciUlschDemuxDescram_part0 import (
    prepare_uci_demux_part0_state,
    uciUlschDemuxDescram_part0,
    uciUlschDemuxDescram_part0_torch,
)
from aerial_lls.pusch.uciUlschDemuxDescram_part2 import (
    prepare_uci_demux_part2_state,
    uciUlschDemuxDescram_part2,
    uciUlschDemuxDescram_part2_torch,
)
from aerial_lls.rf.measurements import measureRssi
from aerial_lls.runtime.artifact_request import request_artifact
from aerial_lls.runtime.host_snapshot import tensor_to_numpy_snapshot
from aerial_lls.runtime.numerical_policy import (
    active_dtype_policy,
    active_execution_lane,
    resolve_device,
)
from aerial_lls.runtime.profiling import profile_start, record_profile_event
from aerial_lls.sim.runsim.uplink_transmitter import csiP2PayloadSizeCalc
from aerial_lls.sim.slots._pusch_receiver_products import (
    _PuschArray,
    _PuschArraySeries,
    _PuschChannelProducts,
    _PuschEqualizationProducts,
    _PuschEqualizerOptions,
    _PuschEqualizerTraces,
    _PuschGridLayout,
    _PuschNoiseProducts,
    _PuschSynchronizationProducts,
)

from ._pusch_decode_results import (
    _PuschCompactTracking,
    _PuschUciAllocation,
    _PuschUciDecodeResult,
    _PuschUlschDecodeResult,
)


def _as_torch_pusch_rx_grid(values, device):
    """Materialize a PUSCH RX grid using the active fidelity dtype."""

    return torch.as_tensor(values, dtype=active_dtype_policy().complex, device=device)


def receive_pdsch_with_pusch_detector(
    request: PdschPuschStyleRequest,
) -> PdschRxResult:
    """Run the PUSCH-style detector for one typed PDSCH receive request."""

    options = (
        {"data_reference_symbols": request.data_reference_symbols}
        if request.data_reference_symbols
        else {}
    )
    outputs, *_ = _det_pusch(
        list(request.pdu_list),
        request.tables,
        request.carrier,
        request.resource_grid,
        struct(),
        [],
        [],
        [],
        request.noiseless_resource_grid,
        **options,
    )
    return PdschRxResult(
        outputs=tuple(outputs),
        remapped_grid=(),
        pdu_list=request.pdu_list,
    )


@_dataclass(frozen=True, slots=True, eq=False)
class _PuschDetectorPduResult:
    params: object
    payload: object
    rx_data: object
    cb_error: object
    tb_error: object
    uci_lengths: object


@_dataclass(frozen=True, slots=True, eq=False)
class _PuschDetectorGroupResult:
    """The ordered outputs of one detector call, before per-PDU publication."""

    payloads: object
    tb_errors: object
    cb_errors: object
    rx_data: object
    harq_state: object
    uci_lengths: object
    n_polar_segments: int
    polar_buffers: object

    def pdu_result(self, index, params, use_pdsch):
        payload = _pusch_detector_payload_for_pdsch(
            pusch_payload_ueg=self.payloads,
            idxUeInUeg=index,
            use_pdsch=use_pdsch,
            tbErrUeg=self.tb_errors,
            cbErrUeg=self.cb_errors,
            rxDataUeg=self.rx_data,
        )
        return _PuschDetectorPduResult(
            params,
            payload,
            self.rx_data[index],
            self.cb_errors[index],
            self.tb_errors[index],
            self.uci_lengths[index],
        )


@_dataclass(slots=True)
class _PuschDetectorResults:
    """Own PDU alignment and sparse growth before publishing compatibility lists."""

    pdus: list[_PuschDetectorPduResult | None] = _field(default_factory=list)

    def store_group(self, indices, params, group, use_pdsch):
        for group_index, pdu_index in enumerate(indices):
            while len(self.pdus) <= pdu_index:
                self.pdus.append(None)
            self.pdus[pdu_index] = group.pdu_result(
                group_index, params[group_index], use_pdsch
            )

    def compatibility_lists(self):
        return (
            [row.params if row is not None else None for row in self.pdus],
            [row.payload if row is not None else None for row in self.pdus],
            [row.rx_data if row is not None else None for row in self.pdus],
            [row.cb_error if row is not None else None for row in self.pdus],
            [row.tb_error if row is not None else None for row in self.pdus],
            [row.uci_lengths if row is not None else None for row in self.pdus],
        )


def _pusch_detector_ue_groups(pduList, nPdu):
    """Accumulate PDU indices and layer counts in the existing UE-group order."""
    lastPdu = pduList[nPdu - 1]
    nUeg = lastPdu.idxUeg + 1
    currentUeg = 0
    UegList = [struct(idxPdu=[], nlUeg=0) for _ in range(nUeg)]
    for idxPdu, pdu in enumerate(pduList):
        if pdu.idxUeg == currentUeg:
            ueg = UegList[currentUeg]
        else:
            currentUeg = currentUeg + 1
            ueg = UegList[currentUeg]
        ueg.idxPdu.append(idxPdu)
        ueg.nlUeg = ueg.nlUeg + pdu.nrOfLayers
    return (nUeg, UegList)


def _derive_pusch_detector_group_params(
    pduList, carrier, nUeInUeg, UegList, idxUeg, puschTable
):
    """Derive DMRS, allocation, coding, and receiver parameters for one UE group."""
    PuschParamsUeg = struct(PuschParams=[])
    for idxUeInUeg in range(nUeInUeg):
        idxPdu = UegList[idxUeg].idxPdu[idxUeInUeg]
        pdu = pduList[idxPdu]
        dmrs = derive_dmrs_main(pdu, puschTable)
        alloc = derive_alloc_main(pdu, dmrs)
        coding = derive_coding_main(pdu, alloc, puschTable)
        PuschParams = _build_pusch_params(
            pdu=pdu,
            dmrs=dmrs,
            alloc=alloc,
            coding=coding,
            carrier=carrier,
            UegList=UegList[idxUeg],
            idxUeg=idxUeg,
            puschTable=puschTable,
        )
        PuschParamsUeg.PuschParams.append(PuschParams)
    return PuschParamsUeg


def _det_pusch(
    pduList,
    table,
    carrier,
    Xtf,
    harqState,
    srsState,
    Chan_UL,
    interfChan_UL,
    Xtf_noNoise,
    *,
    data_reference_symbols=(),
):
    """Derive PUSCH RX parameters before the cuPHY detector slice."""

    puschTable = table
    SimCtrl = getattr(puschTable, "SimCtrl", struct())
    tv_name = getattr(getattr(SimCtrl, "genTV", struct()), "TVname", "<unknown>")
    use_pdsch = bool(int(getattr(SimCtrl, "usePuschRxForPdsch", 0)))
    # MATLAB permits ``harqState = []; harqState.field = value`` and promotes
    # the empty value to a struct.  The PDSCH-via-PUSCH receiver relies on that
    # behavior for its per-call HARQ state.
    if harqState is None or (isinstance(harqState, (list, tuple)) and not harqState):
        harqState = struct()
    nPdu = len(pduList)

    detector_results = _PuschDetectorResults()

    nUeg, UegList = _pusch_detector_ue_groups(pduList, nPdu)

    PuschParamsUegList = []
    for idxUeg in range(nUeg):
        nUeInUeg = len(UegList[idxUeg].idxPdu)
        if nUeInUeg == 0:
            continue
        params_started = profile_start(synchronize_device=True)
        PuschParamsUeg = _derive_pusch_detector_group_params(
            pduList=pduList,
            carrier=carrier,
            nUeInUeg=nUeInUeg,
            UegList=UegList,
            idxUeg=idxUeg,
            puschTable=puschTable,
        )
        record_profile_event(
            "pusch.gnb_rx.parameter_derivation",
            params_started,
            synchronize_device=True,
            tv_name=tv_name,
            ueg=idxUeg,
            ue_count=nUeInUeg,
        )
        PuschParamsUegList.append(PuschParamsUeg)
        detector_started = profile_start(synchronize_device=True)
        group_result = _PuschDetectorGroupResult(
            *detPusch_cuphy(
                Xtf=Xtf,
                PuschParamsUeg=PuschParamsUeg,
                puschTable=puschTable,
                harqState=harqState,
                srsState=srsState,
                Chan_UL=Chan_UL,
                interfChan_UL=interfChan_UL,
                Xtf_noNoise=Xtf_noNoise,
                carrier=carrier,
                data_reference_symbols=tuple(
                    data_reference_symbols[index]
                    if index < len(data_reference_symbols)
                    else None
                    for index in UegList[idxUeg].idxPdu
                ),
            )
        )
        harqState = group_result.harq_state
        record_profile_event(
            "pusch.gnb_rx.detector",
            detector_started,
            synchronize_device=True,
            tv_name=tv_name,
            ueg=idxUeg,
            ue_count=nUeInUeg,
        )
        if getattr(getattr(SimCtrl, "alg", struct()), "enableEarlyHarq", 0) and not (
            int(getattr(SimCtrl, "skipPuschEarlyHarqMeasurement", 0))
            and active_execution_lane() == "performance"
            and not int(getattr(getattr(SimCtrl, "genTV", struct()), "enable", 0))
        ):
            measured_rx_data = detPusch_cuphy_early_harq_measurement(
                Xtf=Xtf,
                PuschParamsUeg=PuschParamsUeg,
                puschTable=puschTable,
                harqState=harqState,
                srsState=srsState,
                Chan_UL=Chan_UL,
                interfChan_UL=interfChan_UL,
                Xtf_noNoise=Xtf_noNoise,
                carrier=carrier,
                rxDataUeg=group_result.rx_data,
            )
            group_result = _replace(group_result, rx_data=measured_rx_data)
        detector_results.store_group(
            UegList[idxUeg].idxPdu, PuschParamsUeg.PuschParams, group_result, use_pdsch
        )

    (
        PuschParamsList,
        pusch_payload_list,
        rxDataList,
        cbErrList,
        tbErrList,
        UciRmSeqLenList,
    ) = detector_results.compatibility_lists()
    idxSlot = carrier.idxSlotInFrame
    pdu = pduList[-1]
    idxPdu = pdu.pdschPduIdx - 1 if use_pdsch else pdu.puschPduIdx - 1
    if (
        SimCtrl.genTV.enable
        and SimCtrl.genTV.cuPHY
        and idxSlot in SimCtrl.genTV.slotIdx
    ):
        TVname = _request_pusch_detector_receiver_artifact(
            Xtf=Xtf,
            carrier=carrier,
            SimCtrl=SimCtrl,
            idxSlot=idxSlot,
            idxPdu=idxPdu,
            UegList=UegList,
            pusch_payload_list=pusch_payload_list,
            PuschParamsList=PuschParamsList,
            rxDataList=rxDataList,
            cbErrList=cbErrList,
            tbErrList=tbErrList,
            puschTable=puschTable,
            UciRmSeqLenList=UciRmSeqLenList,
        )
        if getattr(SimCtrl.genTV, "polDbg", 0) and group_result.n_polar_segments > 0:
            if not request_artifact(
                "pusch.polar_debug",
                group_result.n_polar_segments,
                group_result.polar_buffers,
                TVname,
                SimCtrl,
            ):
                raise RuntimeError(
                    "PUSCH polar debug requires a post-commit artifact collector"
                )
        SimCtrl.genTV.idx = SimCtrl.genTV.idx + 1

    return pusch_payload_list, tbErrList, cbErrList, harqState, rxDataList


def detPusch_cuphy_early_harq_measurement(
    Xtf,
    PuschParamsUeg,
    puschTable,
    harqState,
    srsState,
    Chan_UL,
    interfChan_UL,
    Xtf_noNoise,
    carrier,
    rxDataUeg,
):
    """Execute MATLAB's first-DMRS early-HARQ measurement-only pass."""
    np = _import_numpy()

    # These inputs are part of the MATLAB subfunction signature but its
    # measurement-only implementation does not consume them.
    del harqState, srsState, Chan_UL, interfChan_UL, Xtf_noNoise

    params_first = PuschParamsUeg.PuschParams[0]
    torch_device = resolve_device()
    Xtf = _as_torch_pusch_rx_grid(Xtf, torch_device)
    nl = 0
    port_idx = []
    vec_scid = []
    layer_offsets = []
    for params in PuschParamsUeg.PuschParams:
        layer_offsets.append(nl)
        ue_nl = int(params.nl)
        port_idx.extend(
            [int(value) for value in np.asarray(params.portIdx).reshape(-1, order="F")]
        )
        vec_scid.extend([int(params.n_scid)] * ue_nl)
        nl += ue_nl

    sim_ctrl = getattr(puschTable, "SimCtrl", struct())
    if int(getattr(sim_ctrl, "enable_static_dynamic_beamforming", 0)):
        n_streams = (
            nl
            if int(params_first.digBFInterfaces) == 0
            else int(params_first.digBFInterfaces)
        )
        Xtf = Xtf[:, :, :n_streams]
    for params in PuschParamsUeg.PuschParams:
        params.nRx = Xtf.shape[2]

    n_f = int(params_first.Nf)
    n_t = int(params_first.Nt)
    n_prb = int(params_first.nPrb)
    start_prb = int(params_first.startPrb)
    sym_idx_dmrs = [
        int(value) for value in np.asarray(params_first.symIdx_dmrs).reshape(-1)
    ]
    max_length = int(params_first.maxLength)
    nt_dmrs = 1 if max_length == 1 else 2
    # MATLAB forces AdditionalPosition to zero, so channel estimation uses
    # only the first DMRS position. Noise estimation still sees the complete
    # DMRS-symbol list, as it does in the MATLAB subfunction.
    dmrs_idx = [sym_idx_dmrs[:nt_dmrs]]

    if int(params_first.enableTfPrcd):
        r_dmrs, _low_papr_group, _low_papr_sequence = cached_gen_dmrs_dftsofdm_torch(
            Nf=n_f,
            startPrb=start_prb,
            nPrb=n_prb,
            N_slot_frame=params_first.N_slot_frame,
            N_symb_slot=params_first.N_symb_slot,
            idxSym_dmrs=sym_idx_dmrs,
            idxSlotInFrame=params_first.slotNumber,
            puschIdentity=params_first.puschIdentity,
            groupOrSequenceHopping=params_first.groupOrSequenceHopping,
            device=torch_device,
        )
    else:
        r_dmrs, _scr_seq = cached_gen_dmrs_sym_torch(
            slotNumber=params_first.slotNumber,
            Nf=n_f,
            Nt=n_t,
            N_dmrs_id=params_first.N_dmrs_id,
            device=torch_device,
        )

    selector = int(getattr(getattr(sim_ctrl, "alg", struct()), "ChEst_alg_selector", 1))
    if selector == 0:
        if (n_prb % 4 == 0) and (n_prb >= 8):
            h_est = [
                chan_estimation(
                    Y=Xtf,
                    table=puschTable,
                    slotNumber=params_first.slotNumber,
                    Nf=n_f,
                    Nt=n_t,
                    N_dmrs_id=params_first.N_dmrs_id,
                    nl=nl,
                    portIdx=port_idx,
                    n_scid=vec_scid,
                    symIdx_dmrs=dmrs_idx[0],
                    Nt_dmrs=nt_dmrs,
                    nPrb=n_prb,
                    startPrb=start_prb,
                    delta_f=params_first.delta_f,
                    numDmrsCdmGrpsNoData=params_first.numDmrsCdmGrpsNoData,
                    enableTfPrcd=params_first.enableTfPrcd,
                    N_slot_frame=params_first.N_slot_frame,
                    N_symb_slot=params_first.N_symb_slot,
                    puschIdentity=params_first.puschIdentity,
                    groupOrSequenceHopping=params_first.groupOrSequenceHopping,
                )
            ]
        else:
            h_est = [
                pusch_ls_mmse_torch(
                    Xtf=Xtf,
                    table=puschTable,
                    nl=nl,
                    port_idx=port_idx,
                    vec_scid=vec_scid,
                    dmrs_symbols=dmrs_idx[0],
                    n_prb=n_prb,
                    start_prb=start_prb,
                    max_length=max_length,
                    r_dmrs=r_dmrs,
                    cdm_groups=params_first.numDmrsCdmGrpsNoData,
                )
            ]
    elif selector == 2:
        h_est = [
            pusch_rkhs_chEst(
                Y=Xtf,
                table=puschTable,
                slotNumber=params_first.slotNumber,
                Nf=n_f,
                Nt=n_t,
                N_dmrs_id=params_first.N_dmrs_id,
                nl=nl,
                portIdx=port_idx,
                n_scid=vec_scid,
                symIdx_dmrs=dmrs_idx[0],
                Nt_dmrs=nt_dmrs,
                nPrb=n_prb,
                startPrb=start_prb,
                df=params_first.delta_f,
                maxLength=max_length,
                numDmrsCdmGrpsNoData=params_first.numDmrsCdmGrpsNoData,
                enableTfPrcd=params_first.enableTfPrcd,
                N_slot_frame=params_first.N_slot_frame,
                N_symb_slot=params_first.N_symb_slot,
                puschIdentity=params_first.puschIdentity,
                groupOrSequenceHopping=params_first.groupOrSequenceHopping,
                PuschParamsUeg=PuschParamsUeg,
                nUe=len(PuschParamsUeg.PuschParams),
            )
        ]
    else:
        h_est, _delay_mean, _delay_spread, _dbg_chest = pusch_chest_torch(
            Xtf=Xtf,
            pusch_table=puschTable,
            nl=nl,
            port_idx=port_idx,
            vec_scid=vec_scid,
            dmrs_idx=dmrs_idx,
            n_prb=n_prb,
            start_prb=start_prb,
            delta_f=params_first.delta_f,
            max_length=max_length,
            num_dmrs_cdm_groups_no_data=params_first.numDmrsCdmGrpsNoData,
            additional_position=0,
            carrier=carrier,
            prg_size=params_first.prgSize,
            enable_prg_chest=_bfw_enable_prg_chest(puschTable, params_first),
            r_dmrs=r_dmrs,
        )

    _n_cov, noise_var, noise_var_per_dmrs = estimate_noise_covariance_torch(
        Xtf=Xtf,
        r_dmrs=r_dmrs,
        h_est=h_est,
        params=params_first,
        pusch_table=puschTable,
        dmrs_idx=dmrs_idx,
        sym_idx_dmrs=sym_idx_dmrs,
        nl=nl,
        port_idx=port_idx,
        additional_position=0,
    )
    for regular, params, layer_offset in zip(
        rxDataUeg, PuschParamsUeg.PuschParams, layer_offsets, strict=True
    ):
        layer_slice = slice(layer_offset, layer_offset + int(params.nl))
        h_est_ue = [h_est[0][:, layer_slice, :]]
        (
            _early_rsrp,
            early_rsrp_ehq,
            _early_sinr,
            early_sinr_ehq,
            _early_noise_db,
        ) = _measurement_vectors_for_rxdata_torch(
            H_est=h_est_ue,
            noiseVar=noise_var,
            noiseVar_perDmrs=noise_var_per_dmrs,
            PuschParams=params,
            AdditionalPosition=0,
            nPrb=n_prb,
            nAnt=params.nRx,
            nl=params.nl,
        )
        # Only the final one-element FAPI measurements cross to host state.
        regular.rsrpdB_ehq = _tensor_to_numpy(early_rsrp_ehq)
        regular.sinrdB_ehq = _tensor_to_numpy(early_sinr_ehq)
    return rxDataUeg


def _build_pusch_params(pdu, dmrs, alloc, coding, carrier, UegList, idxUeg, puschTable):
    SimCtrl = getattr(puschTable, "SimCtrl", struct())
    alg = getattr(SimCtrl, "alg", struct())
    use_pdsch = int(getattr(SimCtrl, "usePuschRxForPdsch", 0))
    PuschParams = struct()
    PuschParams.CRC = coding.CRC
    PuschParams.C = coding.C
    PuschParams.K = coding.K
    PuschParams.F = coding.F
    PuschParams.K_prime = coding.K_prime
    PuschParams.BGN = coding.BGN
    PuschParams.i_LS = coding.i_LS
    PuschParams.Zc = coding.Zc
    PuschParams.qam = coding.qam
    PuschParams.codeRate = coding.codeRate
    PuschParams.rvIdx = coding.rvIdx
    PuschParams.nl = alloc.nl
    PuschParams.N_data = alloc.N_data
    PuschParams.N_id = alloc.dataScramblingId
    PuschParams.n_rnti = alloc.RNTI
    PuschParams.qamstr = coding.qamstr
    PuschParams.portIdx = alloc.portIdx
    PuschParams.n_scid = alloc.SCID
    PuschParams.nPrb = alloc.nPrb
    PuschParams.startPrb = alloc.startPrb
    PuschParams.prgSize = pdu.prgSize
    PuschParams.enable_prg_chest = pdu.enable_prg_chest
    PuschParams.Nf_data = alloc.Nf_data
    PuschParams.Nt_data = alloc.Nt_data
    PuschParams.symIdx_data = alloc.symIdx_data
    PuschParams.slotNumber = carrier.idxSlotInFrame % carrier.N_slot_frame_mu
    if "genTV" in SimCtrl and "fakeSlotNumber" in SimCtrl.genTV:
        PuschParams.slotNumber = SimCtrl.genTV.fakeSlotNumber
        SimCtrl.alg.staticPuschSlotNum = SimCtrl.genTV.fakeSlotNumber
    PuschParams.Nf = carrier.N_sc
    PuschParams.Nt = carrier.N_symb_slot
    PuschParams.N_dmrs_id = dmrs.DmrsScramblingId
    PuschParams.symIdx_dmrs = dmrs.symIdx_dmrs
    PuschParams.Nt_dmrs = dmrs.Nt_dmrs
    PuschParams.energy = dmrs.energy
    PuschParams.Nref = coding.Nref
    PuschParams.I_LBRM = coding.I_LBRM
    PuschParams.maxLayers = coding.maxLayers
    PuschParams.maxQm = coding.maxQm
    PuschParams.n_PRB_LBRM = coding.n_PRB_LBRM
    PuschParams.enableCfoEstimation = getattr(alg, "enableCfoEstimation", 0)
    PuschParams.enableCfoCorrection = getattr(alg, "enableCfoCorrection", 0)
    PuschParams.enableWeightedAverageCfo = getattr(alg, "enableWeightedAverageCfo", 0)
    PuschParams.enableToEstimation = getattr(alg, "enableToEstimation", 0)
    PuschParams.enableToCorrection = getattr(alg, "enableToCorrection", 0)
    PuschParams.enableSinrMeas = getattr(alg, "enableSinrMeas", 1)
    PuschParams.enableIrc = getattr(alg, "enableIrc", 1)
    PuschParams.Rww_regularizer_val = getattr(alg, "Rww_regularizer_val", 0)
    PuschParams.enable_nCov_shrinkage = getattr(alg, "enable_nCov_shrinkage", 0)
    PuschParams.nCov_shrinkage_method = getattr(alg, "nCov_shrinkage_method", 0)
    PuschParams.enable_avg_nCov_prbs_fd = getattr(alg, "enable_avg_nCov_prbs_fd", 0)
    PuschParams.win_size_avg_nCov_prbs_fd = getattr(alg, "win_size_avg_nCov_prbs_fd", 3)
    PuschParams.threshold_avg_nCov_prbs_fd_dB = getattr(
        alg, "threshold_avg_nCov_prbs_fd_dB", 3
    )
    PuschParams.fp16AlgoSel = getattr(SimCtrl, "fp16AlgoSel", 2)
    PuschParams.enable_use_genie_nCov = getattr(alg, "enable_use_genie_nCov", 0)
    PuschParams.genie_nCov_method = getattr(alg, "genie_nCov_method", 0)
    PuschParams.enableNoiseEstForZf = getattr(alg, "enableNoiseEstForZf", 0)
    PuschParams.enable_sphere_decoder = getattr(alg, "enable_sphere_decoder", 0)
    PuschParams.sphere_decoder = []
    PuschParams.TdiMode = getattr(alg, "TdiMode", 0)
    PuschParams.subslot_proc_option = getattr(SimCtrl, "subslot_proc_option", 0)
    PuschParams.enable_instant_equ_coef_cfo_corr = getattr(
        alg, "enable_instant_equ_coef_cfo_corr", 1
    )
    PuschParams.DTXthreshold = 1 if use_pdsch else pdu.DTXthreshold
    PuschParams.idxUeg = idxUeg
    PuschParams.idxUE = pdu.idxUE
    PuschParams.nlUeg = UegList.nlUeg
    PuschParams.numDmrsCdmGrpsNoData = pdu.numDmrsCdmGrpsNoData
    if use_pdsch:
        PuschParams.enableTfPrcd = 0
        PuschParams.prcdBf = 0
        PuschParams.digBFInterfaces = alloc.nl
        PuschParams.puschIdentity = 0
    else:
        PuschParams.enableTfPrcd = pdu.TransformPrecoding == 0
        PuschParams.prcdBf = pdu.prcdBf
        PuschParams.digBFInterfaces = pdu.digBFInterfaces
        PuschParams.puschIdentity = pdu.puschIdentity
    PuschParams.N_slot_frame = carrier.N_slot_frame_mu
    PuschParams.N_symb_slot = carrier.N_symb_slot
    PuschParams.mu = carrier.mu
    if use_pdsch:
        PuschParams.groupOrSequenceHopping = 0
        PuschParams.pduBitmap = 1
        PuschParams.alphaScaling = 3
        PuschParams.betaOffsetHarqAck = 0
        PuschParams.betaOffsetCsi1 = 0
        PuschParams.betaOffsetCsi2 = 0
        PuschParams.harqAckBitLength = 0
        PuschParams.csiPart1BitLength = 0
        PuschParams.csiPart2BitLength = 0
        PuschParams.flagCsiPart2 = 0
        PuschParams.nCsi2Reports = 0
        PuschParams.calcCsi2Size_csi2MapIdx = 0
        PuschParams.calcCsi2Size_nPart1Prms = 0
        PuschParams.calcCsi2Size_prmOffsets = 0
        PuschParams.calcCsi2Size_prmSizes = 0
        PuschParams.rankBitOffset = 0
        PuschParams.rankBitSize = 2
    else:
        PuschParams.groupOrSequenceHopping = pdu.groupOrSequenceHopping
        PuschParams.pduBitmap = pdu.pduBitmap
        PuschParams.alphaScaling = pdu.alphaScaling
        PuschParams.betaOffsetHarqAck = pdu.betaOffsetHarqAck
        PuschParams.betaOffsetCsi1 = pdu.betaOffsetCsi1
        PuschParams.betaOffsetCsi2 = pdu.betaOffsetCsi2
        PuschParams.harqAckBitLength = pdu.harqAckBitLength
        PuschParams.csiPart1BitLength = pdu.csiPart1BitLength
        PuschParams.csiPart2BitLength = getattr(pdu, "csiPart2BitLength", 0)
        PuschParams.flagCsiPart2 = pdu.flagCsiPart2
        PuschParams.nCsi2Reports = pdu.nCsi2Reports
        PuschParams.calcCsi2Size_csi2MapIdx = pdu.calcCsi2Size_csi2MapIdx
        PuschParams.calcCsi2Size_nPart1Prms = pdu.calcCsi2Size_nPart1Prms
        PuschParams.calcCsi2Size_prmOffsets = pdu.calcCsi2Size_prmOffsets
        PuschParams.calcCsi2Size_prmSizes = pdu.calcCsi2Size_prmSizes
        PuschParams.rankBitOffset = pdu.rankBitOffset
        PuschParams.rankBitSize = pdu.rankBitSize
    PuschParams.StartSymbolIndex = pdu.StartSymbolIndex
    PuschParams.NrOfSymbols = pdu.NrOfSymbols
    PuschParams.mcsTable = pdu.mcsTable
    PuschParams.mcsIndex = pdu.mcsIndex
    PuschParams.TBS = coding.TBS
    PuschParams.dmrsConfigType = pdu.dmrsConfigType
    PuschParams.AdditionalPosition = dmrs.AdditionalPosition
    PuschParams.maxLength = dmrs.maxLength
    PuschParams.delta_f = carrier.delta_f
    PuschParams.newDataIndicator = 1 if use_pdsch else pdu.newDataIndicator
    PuschParams.harqProcessID = 0 if use_pdsch else pdu.harqProcessID
    PuschParams.foForgetCoeff = (
        pdu.foForgetCoeff if PuschParams.enableWeightedAverageCfo else 0.0
    )
    PuschParams.foCompensationBuffer = (
        pdu.foCompensationBuffer if PuschParams.enableWeightedAverageCfo else 1.0
    )
    if getattr(alg, "LDPC_DMI_method", "LUT_spef") == "per_UE":
        PuschParams.ldpcEarlyTerminationPerUe = pdu.ldpcEarlyTerminationPerUe
        PuschParams.ldpcMaxNumItrPerUe = pdu.ldpcMaxNumItrPerUe
    else:
        PuschParams.ldpcEarlyTerminationPerUe = 0
        PuschParams.ldpcMaxNumItrPerUe = 10
    return PuschParams


def _data_post_eq_evm_energies_torch(
    x_est,
    params_per_user,
    layer_offsets,
    reference_symbols,
):
    """Return known-data EVM energy for every UE in one detector group."""

    if not isinstance(x_est, torch.Tensor):
        raise RuntimeError("data EVM collection requires the Torch receiver frontend")
    results = []
    for params, layer_offset, reference in zip(
        params_per_user, layer_offsets, reference_symbols, strict=True
    ):
        if reference is None:
            results.append(None)
            continue
        first = 12 * (int(params.startPrb) - 1)
        count = 12 * int(params.nPrb)
        frequency = torch.arange(
            first, first + count, dtype=torch.int64, device=x_est.device
        )
        layers = slice(int(layer_offset), int(layer_offset) + int(params.nl))
        dmrs_symbols = {int(value) for value in params.symIdx_dmrs}
        data_symbols = [int(value) for value in params.symIdx_data]
        symbol_span = (
            list(
                range(
                    min(data_symbols[0], min(dmrs_symbols)),
                    max(data_symbols[-1], max(dmrs_symbols)) + 1,
                )
            )
            if int(params.numDmrsCdmGrpsNoData) == 1
            else data_symbols
        )
        occupied = []
        for position, symbol in enumerate(symbol_span):
            values = x_est[:, position, layers]
            if symbol in dmrs_symbols:
                occupied.append(values.index_select(0, frequency[1::2]))
            else:
                occupied.append(values.index_select(0, frequency))
        estimates = torch.cat(occupied, dim=0)
        references = torch.as_tensor(
            reference, dtype=estimates.dtype, device=estimates.device
        )
        if references.numel() != estimates.numel():
            raise ValueError(
                "PDSCH data-EVM reference does not match occupied data REs"
            )
        references = references.reshape(int(params.nl), estimates.shape[0]).transpose(
            0, 1
        )
        results.append(
            (
                torch.sum(torch.abs(references) ** 2).real,
                torch.sum(torch.abs(estimates - references) ** 2).real,
            )
        )
    return tuple(results)


def detPusch_cuphy(
    Xtf,
    PuschParamsUeg,
    puschTable,
    harqState,
    srsState,
    Chan_UL,
    interfChan_UL,
    Xtf_noNoise,
    carrier,
    *,
    data_reference_symbols=(),
):
    np = _import_numpy()

    PuschParams = PuschParamsUeg.PuschParams[0]
    tv_name = getattr(
        getattr(getattr(puschTable, "SimCtrl", struct()), "genTV", struct()),
        "TVname",
        "<unknown>",
    )
    torch_device = resolve_device()
    use_torch_frontend = isinstance(Xtf, torch.Tensor)
    if use_torch_frontend:
        Xtf = _as_torch_pusch_rx_grid(Xtf, torch_device)
    else:
        Xtf = np.asarray(Xtf, dtype=np.complex128)
    nl, portIdx, vec_scid, layer_offsets = _pusch_detector_layer_layout(
        PuschParamsUeg, np
    )
    Xtf = _select_pusch_detector_receive_streams(
        puschTable=puschTable,
        Xtf=Xtf,
        PuschParamsUeg=PuschParamsUeg,
        PuschParams=PuschParams,
        nl=nl,
    )
    Nf = PuschParams.Nf
    Nt = PuschParams.Nt
    nPrb = PuschParams.nPrb
    startPrb = PuschParams.startPrb
    symIdx_dmrs = PuschParams.symIdx_dmrs
    maxLength = PuschParams.maxLength
    AdditionalPosition = int(PuschParams.AdditionalPosition)
    (Nt_dmrs, dmrsIdx) = _pusch_detector_dmrs_groups(
        maxLength, AdditionalPosition, symIdx_dmrs
    )

    grid_layout = _PuschGridLayout(
        subcarrier_count=Nf,
        prb_count=nPrb,
        start_prb_one_based=startPrb,
        aggregate_layer_count=nl,
        dmrs_symbols=symIdx_dmrs,
        dmrs_groups=dmrsIdx,
    )

    dmrs_started = profile_start(synchronize_device=True)
    r_dmrs = _generate_pusch_detector_dmrs(
        PuschParams=PuschParams,
        use_torch_frontend=use_torch_frontend,
        torch_device=torch_device,
        Nf=Nf,
        startPrb=startPrb,
        nPrb=nPrb,
        symIdx_dmrs=symIdx_dmrs,
        Nt=Nt,
    )
    record_profile_event(
        "pusch.gnb_rx.dmrs_generation",
        dmrs_started,
        synchronize_device=True,
        tv_name=tv_name,
        ue_count=len(PuschParamsUeg.PuschParams),
    )
    chest_started = profile_start(synchronize_device=True)
    selector = int(
        getattr(getattr(puschTable, "SimCtrl", struct()).alg, "ChEst_alg_selector", 1)
    )
    H_est, delay_mean_microsec, delay_spread_microsec, dbg_chest = (
        _estimate_pusch_detector_channel(
            Xtf=Xtf,
            puschTable=puschTable,
            carrier=carrier,
            selector=selector,
            PuschParams=PuschParams,
            Nt=Nt,
            portIdx=portIdx,
            vec_scid=vec_scid,
            Nt_dmrs=Nt_dmrs,
            use_torch_frontend=use_torch_frontend,
            maxLength=maxLength,
            r_dmrs=r_dmrs,
            np=np,
            AdditionalPosition=AdditionalPosition,
            PuschParamsUeg=PuschParamsUeg,
            layout=grid_layout,
        )
    )
    record_profile_event(
        "pusch.gnb_rx.channel_estimation",
        chest_started,
        synchronize_device=True,
        tv_name=tv_name,
        selector=selector,
        ue_count=len(PuschParamsUeg.PuschParams),
    )

    genie_dmrs = None
    genie_all_symbols = None
    ch_est_metrics = None
    if int(getattr(puschTable.SimCtrl, "enable_get_genie_channel_matrix", 0)) or int(
        getattr(puschTable.SimCtrl.alg, "enable_get_genie_meas", 0)
    ):
        H_est, genie_dmrs, genie_all_symbols, ch_est_metrics = (
            _resolve_pusch_detector_genie_channel(
                Chan_UL=Chan_UL,
                PuschParamsUeg=PuschParamsUeg,
                carrier=carrier,
                puschTable=puschTable,
                dmrsIdx=dmrsIdx,
                use_torch_frontend=use_torch_frontend,
                layer_offsets=layer_offsets,
                PuschParams=PuschParams,
                Xtf=Xtf,
                H_est=H_est,
            )
        )

    covariance_started = profile_start(synchronize_device=True)
    nCov, noiseVar, noiseVar_perDmrs, H_est_save = _estimate_pusch_detector_noise(
        Xtf=Xtf,
        puschTable=puschTable,
        use_torch_frontend=use_torch_frontend,
        r_dmrs=r_dmrs,
        H_est=H_est,
        PuschParams=PuschParams,
        dmrsIdx=dmrsIdx,
        symIdx_dmrs=symIdx_dmrs,
        nl=nl,
        portIdx=portIdx,
        AdditionalPosition=AdditionalPosition,
        np=np,
    )
    record_profile_event(
        "pusch.gnb_rx.noise_covariance",
        covariance_started,
        synchronize_device=True,
        tv_name=tv_name,
        ue_count=len(PuschParamsUeg.PuschParams),
    )
    channel_products = _PuschChannelProducts(
        estimates=H_est,
        saved_estimates=H_est_save,
        delay_mean_microseconds=delay_mean_microsec,
        delay_spread_microseconds=delay_spread_microsec,
        debug=dbg_chest,
    )
    noise_products = _PuschNoiseProducts(
        covariance=nCov,
        variance=noiseVar,
        variance_per_dmrs=noiseVar_perDmrs,
    )
    layer_slices = [
        slice(offset, offset + int(params.nl))
        for offset, params in zip(
            layer_offsets, PuschParamsUeg.PuschParams, strict=False
        )
    ]
    tracking_started = profile_start(synchronize_device=True)
    if use_torch_frontend:
        cfoEstHz, cfoAngle, cfoRot, toEst, toEstMicroSec, foCompensationBufferOutput = (
            estimate_cfo_to_torch(
                h_est=H_est,
                params=PuschParams,
                additional_position=AdditionalPosition,
                nl=nl,
                n_prb=nPrb,
                start_prb=startPrb,
                dmrs_idx=dmrsIdx,
                ue_layer_slices=layer_slices,
                ue_params=PuschParamsUeg.PuschParams,
                noise_var=noiseVar,
            )
        )
    else:
        cfoEstHz, cfoAngle, cfoRot, toEst, toEstMicroSec, foCompensationBufferOutput = (
            _estimate_cfo_to(
                H_est=H_est,
                PuschParams=PuschParams,
                AdditionalPosition=AdditionalPosition,
                nl=nl,
                Nf=Nf,
                nPrb=nPrb,
                startPrb=startPrb,
                symIdx_dmrs=symIdx_dmrs,
                dmrsIdx=dmrsIdx,
                noiseVar=noiseVar,
                ue_layer_slices=layer_slices,
                ue_params=PuschParamsUeg.PuschParams,
            )
        )
    record_profile_event(
        "pusch.gnb_rx.cfo_to_estimation",
        tracking_started,
        synchronize_device=True,
        tv_name=tv_name,
        ue_count=len(PuschParamsUeg.PuschParams),
    )

    symIdx_dmrs_vec = [int(v) for v in np.asarray(symIdx_dmrs).reshape(-1)]
    dmrs_first_symbols = [
        int(np.asarray(indices).reshape(-1)[0]) for indices in dmrsIdx
    ]
    dmrs_last_symbols = [
        int(np.asarray(indices).reshape(-1)[-1]) for indices in dmrsIdx
    ]
    _correct_pusch_detector_channel_cfo(
        AdditionalPosition=AdditionalPosition,
        PuschParams=PuschParams,
        cfoAngle=cfoAngle,
        use_torch_frontend=use_torch_frontend,
        H_est=H_est,
        dmrs_first_symbols=dmrs_first_symbols,
        np=np,
    )

    _correct_pusch_detector_channel_timing(
        Xtf=Xtf,
        H_est=H_est,
        toEst=toEst,
        use_torch_frontend=use_torch_frontend,
        np=np,
        AdditionalPosition=AdditionalPosition,
        nl=nl,
        PuschParams=PuschParams,
    )

    cfo_est_symbols_layers = _pusch_detector_cfo_trajectory(
        use_torch_frontend=use_torch_frontend,
        cfoAngle=cfoAngle,
        np=np,
        PuschParams=PuschParams,
        AdditionalPosition=AdditionalPosition,
        dmrs_last_symbols=dmrs_last_symbols,
    )

    synchronization = _PuschSynchronizationProducts(
        cfo_hz=cfoEstHz,
        cfo_phase=cfoAngle,
        cfo_rotation=cfoRot,
        timing=toEst,
        timing_microseconds=toEstMicroSec,
        symbol_cfo_trajectory=cfo_est_symbols_layers,
    )

    equalization_started = profile_start(synchronize_device=True)
    enableIrc = int(getattr(PuschParams, "enableIrc", 1))
    subslot_option = int(getattr(PuschParams, "subslot_proc_option", 0))
    TdiMode = int(PuschParams.TdiMode)
    eqCoef_for_tv = []
    Ree_for_tv = []
    dmrs_equalizer_weights = []
    equalizer_options = _PuschEqualizerOptions(
        tdi_mode=TdiMode,
        additional_dmrs_position=AdditionalPosition,
        irc_enabled=bool(enableIrc),
        torch_frontend=use_torch_frontend,
        subslot_option=subslot_option,
    )
    equalizer_traces = _PuschEqualizerTraces(
        coefficients=eqCoef_for_tv,
        residuals=Ree_for_tv,
        dmrs_weights=dmrs_equalizer_weights,
    )
    equalization = _equalize_pusch_detector(
        received_grid=Xtf,
        table=puschTable,
        parameters=PuschParams,
        layout=grid_layout,
        options=equalizer_options,
        channel=channel_products,
        noise=noise_products,
        synchronization=synchronization,
        traces=equalizer_traces,
        genie_symbols=genie_all_symbols,
        numpy_module=np,
    )
    Ree = equalization.residual_error
    X_est = equalization.symbols
    dmrs_equalizer_weights = equalization.dmrs_weights

    ree_ndim = Ree.ndim if isinstance(Ree, torch.Tensor) else np.asarray(Ree).ndim
    if subslot_option != 0 and ree_ndim == 3:
        Ree, Ree_for_tv = _average_pusch_detector_subslot_covariance(np, Ree)
        equalization = _replace(equalization, residual_error=Ree)
        equalizer_traces = _replace(equalizer_traces, residuals=Ree_for_tv)
    record_profile_event(
        "pusch.gnb_rx.equalization",
        equalization_started,
        synchronize_device=True,
        tv_name=tv_name,
        tdi_mode=TdiMode,
        ue_count=len(PuschParamsUeg.PuschParams),
    )

    dmrs_evm_energy_host = None
    data_evm_energy_host = None
    equation_post_eq_snr_host = None
    if int(getattr(puschTable.SimCtrl, "collectDmrsEvm", 0)):
        dmrs_evm_energy_host, equation_post_eq_snr_host = (
            _collect_pusch_detector_dmrs_evm(
                Xtf=Xtf,
                puschTable=puschTable,
                PuschParamsUeg=PuschParamsUeg,
                use_torch_frontend=use_torch_frontend,
                r_dmrs=r_dmrs,
                dmrs_equalizer_weights=dmrs_equalizer_weights,
                PuschParams=PuschParams,
                dmrsIdx=dmrsIdx,
                symIdx_dmrs_vec=symIdx_dmrs_vec,
                nl=nl,
                Nf=Nf,
                cfo_est_symbols_layers=cfo_est_symbols_layers,
                toEst=toEst,
                layer_offsets=layer_offsets,
                Ree=Ree,
            )
        )
    if any(value is not None for value in data_reference_symbols):
        data_evm_energy_host = _collect_pusch_detector_data_evm(
            PuschParamsUeg=PuschParamsUeg,
            data_reference_symbols=data_reference_symbols,
            X_est=X_est,
            layer_offsets=layer_offsets,
        )

    payloads = []
    tb_errs = []
    cb_errs = []
    rx_data = []
    uci_lengths = []
    for idx_ue, (params, nl_offset) in enumerate(
        zip(PuschParamsUeg.PuschParams, layer_offsets, strict=False)
    ):
        layer_slice = slice(nl_offset, nl_offset + int(params.nl))
        backend_started = profile_start(synchronize_device=True)
        payload, tb_err, cb_err, rx_data_one, harqState, uci_length = (
            _detPusch_cuphy_backend(
                Xtf=Xtf,
                X_est=equalization.symbols,
                Ree=equalization.residual_error,
                W=equalization.weights,
                eqCoef_for_tv=equalizer_traces.coefficients,
                Ree_for_tv=equalizer_traces.residuals,
                H_est=channel_products.estimates,
                H_est_save=channel_products.saved_estimates,
                delay_mean_microsec=channel_products.delay_mean_microseconds,
                delay_spread_microsec=channel_products.delay_spread_microseconds,
                dbg_chest=channel_products.debug,
                cfoEstHz=synchronization.cfo_hz,
                cfoAngle=synchronization.cfo_phase,
                cfoRot=synchronization.cfo_rotation,
                toEst=synchronization.timing,
                toEstMicroSec=synchronization.timing_microseconds,
                foCompensationBufferOutput=foCompensationBufferOutput[idx_ue],
                nCov=noise_products.covariance,
                noiseVar=noise_products.variance,
                noiseVar_perDmrs=noise_products.variance_per_dmrs,
                PuschParams=params,
                puschTable=puschTable,
                harqState=harqState,
                Nf=grid_layout.subcarrier_count,
                nPrb=grid_layout.prb_count,
                startPrb=grid_layout.start_prb_one_based,
                symIdx_dmrs=grid_layout.dmrs_symbols,
                dmrsIdx=grid_layout.dmrs_groups,
                AdditionalPosition=equalizer_options.additional_dmrs_position,
                TdiMode=equalizer_options.tdi_mode,
                nl_offset=nl_offset,
            )
        )
        record_profile_event(
            "pusch.gnb_rx.ue_backend",
            backend_started,
            synchronize_device=True,
            tv_name=tv_name,
            ue=idx_ue,
        )
        if genie_dmrs is not None and int(
            getattr(puschTable.SimCtrl.alg, "enable_get_genie_meas", 0)
        ):
            _attach_pusch_detector_genie_measurements(
                genie_dmrs=genie_dmrs,
                noiseVar=noiseVar,
                noiseVar_perDmrs=noiseVar_perDmrs,
                params=params,
                AdditionalPosition=AdditionalPosition,
                nPrb=nPrb,
                nCov=nCov,
                nl=nl,
                Nf=Nf,
                startPrb=startPrb,
                subslot_option=subslot_option,
                np=np,
                layer_slice=layer_slice,
                rx_data_one=rx_data_one,
            )
        _attach_pusch_detector_optional_measurements(
            ch_est_metrics=ch_est_metrics,
            idx_ue=idx_ue,
            rx_data_one=rx_data_one,
            dmrs_evm_energy_host=dmrs_evm_energy_host,
            layer_slice=layer_slice,
            equation_post_eq_snr_host=equation_post_eq_snr_host,
            data_evm_energy_host=data_evm_energy_host,
        )
        payloads.append(payload)
        tb_errs.append(tb_err)
        cb_errs.append(cb_err)
        rx_data.append(rx_data_one)
        uci_lengths.append(uci_length)
    return payloads, tb_errs, cb_errs, rx_data, harqState, uci_lengths, 0, []


def _append_pusch_genie_channel_matrix(
    SimCtrl, channel, params, matrices, np, tensor_result
):
    """Arrange one UE genie CFR and retain whether any channel uses tensors."""
    if not hasattr(channel, "chanMatrix_FD_oneSlot"):
        raise ValueError("Genie channel matrix is not available")
    layer_count = int(params.nl)
    matrix = channel.chanMatrix_FD_oneSlot[..., :layer_count]
    if isinstance(matrix, torch.Tensor):
        tensor_result = True
        if int(getattr(SimCtrl, "normalize_pusch_tx_power_over_layers", 0)):
            matrix = matrix / math.sqrt(layer_count)
        matrices.append(matrix.permute(2, 3, 0, 1))
    else:
        matrix = np.asarray(matrix)
        if int(getattr(SimCtrl, "normalize_pusch_tx_power_over_layers", 0)):
            matrix = matrix / np.sqrt(layer_count)
        matrices.append(np.transpose(matrix, (2, 3, 0, 1)))
    return tensor_result


def _pusch_cfo_dmrs_correlations(
    AdditionalPosition, PuschParams, H_est, np, nLayer, nAnt
):
    """Accumulate inter-occasion DMRS correlations in original antenna/subcarrier/layer order."""
    accum = np.zeros((int(AdditionalPosition), nLayer), dtype=np.complex128)
    scIdxs = _allocated_sc_indices(PuschParams)
    for posDmrs in range(int(AdditionalPosition)):
        for ii in range(nAnt):
            for jj in scIdxs:
                for ll in range(nLayer):
                    accum[posDmrs, ll] = accum[posDmrs, ll] + H_est[posDmrs + 1][
                        ii, ll, jj
                    ] * np.conj(H_est[posDmrs][ii, ll, jj])
    return accum


def _average_pusch_cfo_snapshots(PuschParams, AdditionalPosition, np, cfo_est):
    """Apply full-slot or cumulative subslot averaging to CFO estimates."""
    if int(getattr(PuschParams, "subslot_proc_option", 0)) == 0:
        cfo_est = np.repeat(
            np.mean(cfo_est, axis=0, keepdims=True), int(AdditionalPosition), axis=0
        )
    elif int(getattr(PuschParams, "enable_instant_equ_coef_cfo_corr", 1)):
        tmp_cfo_est = cfo_est.copy()
        for ii_dmrs in range(int(AdditionalPosition)):
            cfo_est[ii_dmrs, :] = np.mean(tmp_cfo_est[: ii_dmrs + 1, :], axis=0)
    else:
        cfo_est = np.repeat(
            np.mean(cfo_est, axis=0, keepdims=True), int(AdditionalPosition), axis=0
        )
    return cfo_est


def _update_pusch_weighted_cfo_state(
    PuschParams,
    noiseVar,
    AdditionalPosition,
    ue_layer_slices,
    H_est,
    nPrb,
    ue_params,
    np,
    nAnt,
    fo_buffers,
    cfo_est,
):
    """Update per-UE weighted CFO compensation with MATLAB linear SINR indexing."""
    scIdxs = _allocated_sc_indices(PuschParams)
    noiseVar_arr = np.asarray(noiseVar, dtype=np.float64).reshape(-1)
    noiseVardB = 10 * np.log10(np.maximum(np.mean(noiseVar_arr), 1e-20)) + 0.5
    rsrp_by_ue = np.zeros(
        (int(AdditionalPosition) + 1, len(ue_layer_slices)), dtype=np.float64
    )
    for idx_ue, layer_slice in enumerate(ue_layer_slices):
        rsrp = np.zeros((int(AdditionalPosition) + 1,), dtype=np.float64)
        for pos_dmrs in range(int(AdditionalPosition) + 1):
            h_pos = np.asarray(H_est[pos_dmrs])
            rsrp[pos_dmrs] = np.sum(
                np.abs(h_pos[:, layer_slice, :][:, :, scIdxs]) ** 2
            ) / (int(nPrb) * 12 * nAnt)
        if int(getattr(PuschParams, "subslot_proc_option", 0)) == 0:
            rsrp[:] = np.mean(rsrp)
        else:
            rsrp = np.cumsum(rsrp) / np.arange(1, rsrp.size + 1)
        rsrp_by_ue[:, idx_ue] = rsrp
    sinr_db_linear = (
        10 * np.log10(np.maximum(rsrp_by_ue, 1e-20)) - noiseVardB
    ).reshape(-1, order="F")
    for idx_ue, (layer_slice, params) in enumerate(
        zip(ue_layer_slices, ue_params, strict=True)
    ):
        # MATLAB indexes the two-dimensional SINR array linearly here:
        # sinrdB(idxUe), rather than sinrdB(1, idxUe).
        sinr_db = float(sinr_db_linear[idx_ue])
        fo_forget = float(getattr(params, "foForgetCoeff", 0.0))
        fo_buffer = complex(getattr(params, "foCompensationBuffer", 1.0))
        fo_buffers[idx_ue] = fo_forget * fo_buffer + (1 - fo_forget) * int(
            nPrb
        ) * 10 ** (sinr_db / 10.0) * np.exp(
            1j * 2 * np.pi * cfo_est[0, layer_slice.start]
        )
        cfo_est[:, layer_slice] = 1 / 2 / np.pi * np.angle(fo_buffers[idx_ue])
    cfo_est_Hz = cfo_est * (float(PuschParams.delta_f) / 15000.0) / 7.135e-05
    return cfo_est_Hz


def _pusch_timing_dmrs_correlations(
    AdditionalPosition, nPrb, startPrb, H_est, np, nLayer, nAnt
):
    """Accumulate adjacent-subcarrier timing correlations without changing reduction order."""
    accum = np.zeros((int(AdditionalPosition) + 1, nLayer), dtype=np.complex128)
    for ii in range(nAnt):
        for idxPrb in range(int(nPrb)):
            scIdxs1 = np.arange(
                (int(startPrb) + idxPrb - 1) * 12, (int(startPrb) + idxPrb) * 12 - 1
            )
            for ll in range(nLayer):
                for posDmrs in range(int(AdditionalPosition) + 1):
                    for jj in range(11):
                        accum[posDmrs, ll] = accum[posDmrs, ll] + H_est[posDmrs][
                            ii, ll, scIdxs1[jj] + 1
                        ] * np.conj(H_est[posDmrs][ii, ll, scIdxs1[jj]])
    return accum


def _subtract_pusch_dmrs_channel_prediction(
    Xtf,
    symIdx_dmrs,
    nl,
    AdditionalPosition,
    r_tilde,
    iant,
    np,
    idx_re,
    numDmrsSym,
    denormalization_factor,
    XtfDmrs,
    H_est_save,
) -> None:
    """Subtract the predicted DMRS channel contribution for one receive antenna."""
    r_tilde[:, :, iant] = Xtf[np.ix_(idx_re, [sym - 1 for sym in symIdx_dmrs], [iant])][
        :, :, 0
    ]
    for il in range(nl):
        for idmrs, sym in enumerate(symIdx_dmrs):
            pos_idx = (
                int(np.ceil((idmrs + 1) * (1 + AdditionalPosition) / numDmrsSym)) - 1
            )
            r_tilde[:, idmrs, iant] = (
                r_tilde[:, idmrs, iant]
                - denormalization_factor
                * XtfDmrs[idx_re, sym - 1, il]
                * H_est_save[iant, il, idx_re, pos_idx]
            )


def _estimate_pusch_prb_noise_covariance(
    AdditionalPosition,
    PuschParams,
    dmrsIdx,
    np,
    nRxAnt,
    r_tilde,
    prb,
    num_samples_nCov,
    nCov,
    tmp_noiseVar,
) -> None:
    """Accumulate and regularize one PRB covariance and its sample/noise counts."""
    tmp_nCov = np.zeros((nRxAnt, nRxAnt, AdditionalPosition + 1), dtype=np.complex128)
    for posDmrs in range(AdditionalPosition + 1):
        tmp_nCov[:, :, posDmrs] = 1e-10 * np.eye(nRxAnt, dtype=np.complex128)
    for jj in range(12):
        isDataRe = PuschParams.numDmrsCdmGrpsNoData == 1 and (jj + 1) % 2 == 0
        if isDataRe:
            continue
        idx_dmrs_in_slot = 0
        for posDmrs in range(AdditionalPosition + 1):
            for _kk in range(len(dmrsIdx[posDmrs])):
                vec = r_tilde[prb * 12 + jj, idx_dmrs_in_slot, :].reshape(-1, 1)
                tmp_nCov[:, :, posDmrs] = tmp_nCov[:, :, posDmrs] + vec @ vec.conj().T
                num_samples_nCov[prb, posDmrs] += 1
                idx_dmrs_in_slot += 1
    denom = 6 if PuschParams.numDmrsCdmGrpsNoData == 1 else 12
    for posDmrs in range(AdditionalPosition + 1):
        nCov[:, :, prb, posDmrs] = tmp_nCov[:, :, posDmrs] / (
            denom * len(dmrsIdx[posDmrs])
        ) + float(getattr(PuschParams, "Rww_regularizer_val", 0.0)) * np.eye(
            nRxAnt, dtype=np.complex128
        )
        tmp_noiseVar[prb, posDmrs] += (
            np.sum(np.abs(np.diag(nCov[:, :, prb, posDmrs]))) / nRxAnt
        )


def _average_pusch_noise_covariance_prbs(
    PuschParams,
    AdditionalPosition,
    np,
    tmp_noiseVar,
    subslot_option,
    nCov,
    nPrb,
    num_samples_nCov,
) -> None:
    """Apply the authored frequency window and noise-power inclusion threshold."""
    win_size = int(PuschParams.win_size_avg_nCov_prbs_fd)
    one_side = (win_size - 1) // 2
    with np.errstate(divide="ignore"):
        tmp_noiseVar_dB = 10 * np.log10(tmp_noiseVar)
    max_pos_dmrs = AdditionalPosition + 1 if subslot_option == 0 else AdditionalPosition
    source_nCov = nCov.copy()
    for prb in range(nPrb):
        ii = prb + 1
        for posDmrs in range(max_pos_dmrs):
            tmp_start = max(1, ii - one_side)
            tmp_end = min(nPrb, ii + one_side)
            ii_start = min(max(tmp_end - win_size + 1, 1), tmp_start)
            ii_end = max(min(tmp_start + win_size - 1, nPrb), tmp_end)
            window_db = tmp_noiseVar_dB[ii_start - 1 : ii_end, posDmrs]
            include = np.abs(window_db - tmp_noiseVar_dB[prb, posDmrs]) <= float(
                PuschParams.threshold_avg_nCov_prbs_fd_dB
            )
            nCov[:, :, prb, posDmrs] = np.mean(
                source_nCov[:, :, ii_start - 1 : ii_end, posDmrs][:, :, include], axis=2
            )
            num_samples_nCov[prb, posDmrs] *= np.sum(include)


def _apply_pusch_noise_covariance_shrinkage(
    PuschParams, AdditionalPosition, nPrb, subslot_option, np, nCov, num_samples_nCov
) -> None:
    """Apply covariance shrinkage or the original full-slot averaging rule."""
    if getattr(PuschParams, "enable_nCov_shrinkage", 0):
        method = int(getattr(PuschParams, "nCov_shrinkage_method", 0))
        for prb in range(nPrb):
            _shrink_pusch_prb_noise_covariance(
                subslot_option=subslot_option,
                np=np,
                nCov=nCov,
                num_samples_nCov=num_samples_nCov,
                AdditionalPosition=AdditionalPosition,
                prb=prb,
                method=method,
            )
    elif subslot_option == 0:
        for prb in range(nPrb):
            Rtmp = np.mean(nCov[:, :, prb, :], axis=2)
            for posDmrs in range(AdditionalPosition + 1):
                nCov[:, :, prb, posDmrs] = Rtmp


def _estimate_pusch_cfo_state(
    AdditionalPosition,
    PuschParams,
    H_est,
    dmrsIdx,
    ue_layer_slices,
    noiseVar,
    nPrb,
    ue_params,
    np,
    nLayer,
    nAnt,
    cfo_est,
    fo_buffers,
):
    """Resolve CFO snapshots, UE averaging and optional weighted compensation state."""
    accum = _pusch_cfo_dmrs_correlations(
        AdditionalPosition=AdditionalPosition,
        PuschParams=PuschParams,
        H_est=H_est,
        np=np,
        nLayer=nLayer,
        nAnt=nAnt,
    )
    dmrs_first_symbols = [
        int(np.asarray(indices).reshape(-1)[0]) for indices in dmrsIdx
    ]
    for posDmrs in range(int(AdditionalPosition)):
        dist_dmrs = dmrs_first_symbols[posDmrs + 1] - dmrs_first_symbols[posDmrs]
        cfo_est[posDmrs, :] = 1 / 2 / np.pi * np.angle(accum[posDmrs, :]) / dist_dmrs
    cfo_est = _average_pusch_cfo_snapshots(
        PuschParams=PuschParams,
        AdditionalPosition=AdditionalPosition,
        np=np,
        cfo_est=cfo_est,
    )
    cfo_est_Hz = cfo_est * (float(PuschParams.delta_f) / 15000.0) / 7.135e-05
    for layer_slice in ue_layer_slices:
        cfo_mean = np.mean(cfo_est[:, layer_slice], axis=1, keepdims=True)
        cfo_est[:, layer_slice] = cfo_mean
        cfo_est_Hz[:, layer_slice] = (
            cfo_mean * (float(PuschParams.delta_f) / 15000.0) / 7.135e-05
        )
    if int(getattr(PuschParams, "enableWeightedAverageCfo", 0)) == 1:
        cfo_est_Hz = _update_pusch_weighted_cfo_state(
            PuschParams=PuschParams,
            noiseVar=noiseVar,
            AdditionalPosition=AdditionalPosition,
            ue_layer_slices=ue_layer_slices,
            H_est=H_est,
            nPrb=nPrb,
            ue_params=ue_params,
            np=np,
            nAnt=nAnt,
            fo_buffers=fo_buffers,
            cfo_est=cfo_est,
        )
    else:
        fo_buffers = np.asarray(
            [
                complex(getattr(params, "foCompensationBuffer", 1.0))
                for params in ue_params
            ],
            dtype=np.complex128,
        )
    return (cfo_est, cfo_est_Hz, fo_buffers)


def _shrink_pusch_prb_noise_covariance(
    subslot_option, np, nCov, num_samples_nCov, AdditionalPosition, prb, method
) -> None:
    """Apply one PRB covariance shrinkage with its full-slot or per-DMRS sample count."""
    if subslot_option == 0:
        Rtmp = np.mean(nCov[:, :, prb, :], axis=2)
        T = np.sum(num_samples_nCov[prb, :])
        Rtmp_shrinked = _nCov_shrinkage(Rtmp, T, method)
        for posDmrs in range(AdditionalPosition + 1):
            nCov[:, :, prb, posDmrs] = Rtmp_shrinked
    elif subslot_option in [1, 2, 3]:
        for posDmrs in range(AdditionalPosition + 1):
            nCov[:, :, prb, posDmrs] = _nCov_shrinkage(
                nCov[:, :, prb, posDmrs], num_samples_nCov[prb, posDmrs], method
            )


def _pusch_detector_layer_layout(PuschParamsUeg, np):
    """Resolve ordered UE layer offsets, DMRS ports and scrambling identities."""
    nl = 0
    portIdx = []
    vec_scid = []
    layer_offsets = []
    for params in PuschParamsUeg.PuschParams:
        layer_offsets.append(nl)
        ue_nl = int(params.nl)
        portIdx.extend(
            [int(v) for v in np.asarray(params.portIdx).reshape(-1, order="F")]
        )
        vec_scid.extend([int(params.n_scid)] * ue_nl)
        nl += ue_nl
    return (nl, portIdx, vec_scid, layer_offsets)


def _generate_pusch_detector_dmrs(
    PuschParams, use_torch_frontend, torch_device, Nf, startPrb, nPrb, symIdx_dmrs, Nt
):
    """Generate transform-precoded or ordinary detector DMRS and retain low-PAPR metadata."""
    if PuschParams.enableTfPrcd:
        generator = (
            cached_gen_dmrs_dftsofdm_torch if use_torch_frontend else gen_dmrs_dftsofdm
        )
        generator_options = {"device": torch_device} if use_torch_frontend else {}
        (r_dmrs, lowPaprGroupNumber, lowPaprSequenceNumber) = generator(
            Nf,
            startPrb,
            nPrb,
            PuschParams.N_slot_frame,
            PuschParams.N_symb_slot,
            symIdx_dmrs,
            PuschParams.slotNumber,
            PuschParams.puschIdentity,
            PuschParams.groupOrSequenceHopping,
            **generator_options,
        )
        PuschParams.lowPaprGroupNumber = lowPaprGroupNumber
        PuschParams.lowPaprSequenceNumber = lowPaprSequenceNumber
    elif use_torch_frontend:
        (r_dmrs, _scrSeq) = cached_gen_dmrs_sym_torch(
            slotNumber=PuschParams.slotNumber,
            Nf=Nf,
            Nt=Nt,
            N_dmrs_id=PuschParams.N_dmrs_id,
            device=torch_device,
        )
    else:
        (r_dmrs, _scrSeq) = gen_dmrs_sym(
            slotNumber=PuschParams.slotNumber,
            Nf=Nf,
            Nt=Nt,
            N_dmrs_id=PuschParams.N_dmrs_id,
        )
    return r_dmrs


def _estimate_pusch_detector_channel(
    Xtf,
    puschTable,
    carrier,
    selector,
    PuschParams,
    Nt,
    portIdx,
    vec_scid,
    Nt_dmrs,
    use_torch_frontend,
    maxLength,
    r_dmrs,
    np,
    AdditionalPosition,
    PuschParamsUeg,
    layout: _PuschGridLayout,
):
    """Estimate channel snapshots with the selected LS/MMSE, RKHS or delay-estimation algorithm."""
    if selector == 0:
        H_est = []
        for indices in layout.dmrs_groups:
            if layout.prb_count % 4 == 0 and layout.prb_count >= 8:
                H_est.append(
                    chan_estimation(
                        Y=Xtf,
                        table=puschTable,
                        slotNumber=PuschParams.slotNumber,
                        Nf=layout.subcarrier_count,
                        Nt=Nt,
                        N_dmrs_id=PuschParams.N_dmrs_id,
                        nl=layout.aggregate_layer_count,
                        portIdx=portIdx,
                        n_scid=vec_scid,
                        symIdx_dmrs=indices,
                        Nt_dmrs=Nt_dmrs,
                        nPrb=layout.prb_count,
                        startPrb=layout.start_prb_one_based,
                        delta_f=PuschParams.delta_f,
                        numDmrsCdmGrpsNoData=PuschParams.numDmrsCdmGrpsNoData,
                        enableTfPrcd=PuschParams.enableTfPrcd,
                        N_slot_frame=PuschParams.N_slot_frame,
                        N_symb_slot=PuschParams.N_symb_slot,
                        puschIdentity=PuschParams.puschIdentity,
                        groupOrSequenceHopping=PuschParams.groupOrSequenceHopping,
                    )
                )
            elif use_torch_frontend:
                H_est.append(
                    pusch_ls_mmse_torch(
                        Xtf=Xtf,
                        table=puschTable,
                        nl=layout.aggregate_layer_count,
                        port_idx=portIdx,
                        vec_scid=vec_scid,
                        dmrs_symbols=indices,
                        n_prb=layout.prb_count,
                        start_prb=layout.start_prb_one_based,
                        max_length=maxLength,
                        r_dmrs=r_dmrs,
                        cdm_groups=PuschParams.numDmrsCdmGrpsNoData,
                    )
                )
            else:
                (H_LS_est, _R0, _R1) = _apply_ChEst_LS_main(
                    Y=Xtf,
                    nl=layout.aggregate_layer_count,
                    portIdx=portIdx,
                    n_scid=vec_scid,
                    symIdx_dmrs=indices,
                    nPrb=layout.prb_count,
                    startPrb=layout.start_prb_one_based,
                    maxLength=maxLength,
                    r_dmrs=r_dmrs,
                )
                H_est.append(
                    _apply_ChEst_MMSE_filter_main(
                        H_LS_est=H_LS_est,
                        table=puschTable,
                        nl=layout.aggregate_layer_count,
                        portIdx=portIdx,
                        n_scid=vec_scid,
                        symIdx_dmrs=indices,
                        nPrb=layout.prb_count,
                        startPrb=layout.start_prb_one_based,
                        maxLength=maxLength,
                        numDmrsCdmGrpsNoData=PuschParams.numDmrsCdmGrpsNoData,
                    )
                )
        delay_mean_microsec = np.zeros((AdditionalPosition + 1,), dtype=np.float64)
        delay_spread_microsec = np.zeros((AdditionalPosition + 1,), dtype=np.float64)
        dbg_chest = []
    elif selector == 2:
        H_est = [
            pusch_rkhs_chEst(
                Y=Xtf,
                table=puschTable,
                slotNumber=PuschParams.slotNumber,
                Nf=layout.subcarrier_count,
                Nt=Nt,
                N_dmrs_id=PuschParams.N_dmrs_id,
                nl=layout.aggregate_layer_count,
                portIdx=portIdx,
                n_scid=vec_scid,
                symIdx_dmrs=indices,
                Nt_dmrs=Nt_dmrs,
                nPrb=layout.prb_count,
                startPrb=layout.start_prb_one_based,
                df=PuschParams.delta_f,
                maxLength=maxLength,
                numDmrsCdmGrpsNoData=PuschParams.numDmrsCdmGrpsNoData,
                enableTfPrcd=PuschParams.enableTfPrcd,
                N_slot_frame=PuschParams.N_slot_frame,
                N_symb_slot=PuschParams.N_symb_slot,
                puschIdentity=PuschParams.puschIdentity,
                groupOrSequenceHopping=PuschParams.groupOrSequenceHopping,
                PuschParamsUeg=PuschParamsUeg,
                nUe=len(PuschParamsUeg.PuschParams),
            )
            for indices in layout.dmrs_groups
        ]
        delay_mean_microsec = np.zeros((AdditionalPosition + 1,), dtype=np.float64)
        delay_spread_microsec = np.zeros((AdditionalPosition + 1,), dtype=np.float64)
        dbg_chest = []
    elif use_torch_frontend:
        (H_est, delay_mean_microsec, delay_spread_microsec, dbg_chest) = (
            pusch_chest_torch(
                Xtf=Xtf,
                pusch_table=puschTable,
                nl=layout.aggregate_layer_count,
                port_idx=portIdx,
                vec_scid=vec_scid,
                dmrs_idx=layout.dmrs_groups,
                n_prb=layout.prb_count,
                start_prb=layout.start_prb_one_based,
                delta_f=PuschParams.delta_f,
                max_length=maxLength,
                num_dmrs_cdm_groups_no_data=PuschParams.numDmrsCdmGrpsNoData,
                additional_position=AdditionalPosition,
                carrier=carrier,
                prg_size=PuschParams.prgSize,
                enable_prg_chest=_bfw_enable_prg_chest(puschTable, PuschParams),
                r_dmrs=r_dmrs,
            )
        )
    else:
        (H_est, delay_mean_microsec, delay_spread_microsec, dbg_chest) = (
            pusch_ChEst_LS_delayEst_MMSE(
                Xtf=Xtf,
                puschTable=puschTable,
                slotNumber=PuschParams.slotNumber,
                Nf=layout.subcarrier_count,
                Nt=Nt,
                N_dmrs_id=PuschParams.N_dmrs_id,
                nl=layout.aggregate_layer_count,
                portIdx=portIdx,
                vec_scid=vec_scid,
                dmrsIdx=layout.dmrs_groups,
                Nt_dmrs=Nt_dmrs,
                nPrb=layout.prb_count,
                startPrb=layout.start_prb_one_based,
                delta_f=PuschParams.delta_f,
                maxLength=maxLength,
                numDmrsCdmGrpsNoData=PuschParams.numDmrsCdmGrpsNoData,
                enableTfPrcd=PuschParams.enableTfPrcd,
                N_slot_frame=PuschParams.N_slot_frame,
                N_symb_slot=PuschParams.N_symb_slot,
                puschIdentity=PuschParams.puschIdentity,
                groupOrSequenceHopping=PuschParams.groupOrSequenceHopping,
                AdditionalPosition=AdditionalPosition,
                carrier=carrier,
                prgSize=PuschParams.prgSize,
                enable_prg_chest=_bfw_enable_prg_chest(puschTable, PuschParams),
                r_dmrs=r_dmrs,
            )
        )
    return (H_est, delay_mean_microsec, delay_spread_microsec, dbg_chest)


def _resolve_pusch_detector_genie_channel(
    Chan_UL,
    PuschParamsUeg,
    carrier,
    puschTable,
    dmrsIdx,
    use_torch_frontend,
    layer_offsets,
    PuschParams,
    Xtf,
    H_est,
):
    """Resolve optional genie references and preserve authored channel-replacement and metric controls."""
    ch_est_metrics = None
    (genie_dmrs, genie_all_symbols) = _genie_channel_estimates(
        Chan_UL=Chan_UL,
        PuschParamsUeg=PuschParamsUeg,
        dmrs_idx=dmrsIdx,
        carrier=carrier,
        SimCtrl=puschTable.SimCtrl,
    )
    if use_torch_frontend and (not isinstance(genie_dmrs[0], torch.Tensor)):
        genie_dmrs = [
            torch.as_tensor(value, dtype=Xtf.dtype, device=Xtf.device)
            for value in genie_dmrs
        ]
        genie_all_symbols = [
            torch.as_tensor(value, dtype=Xtf.dtype, device=Xtf.device)
            for value in genie_all_symbols
        ]
    if int(getattr(puschTable.SimCtrl, "enable_get_genie_channel_matrix", 0)):
        ch_est_metrics = _channel_estimation_metrics(
            estimated_channels=H_est,
            genie_channels=genie_dmrs,
            layer_offsets=layer_offsets,
            parameters=PuschParamsUeg.PuschParams,
            sc_indices=_allocated_sc_indices(PuschParams),
        )
    if int(
        getattr(puschTable.SimCtrl.alg, "enable_use_genie_channel_for_equalizer", 0)
    ):
        H_est = genie_dmrs
    return (H_est, genie_dmrs, genie_all_symbols, ch_est_metrics)


def _correct_pusch_detector_channel_cfo(
    AdditionalPosition,
    PuschParams,
    cfoAngle,
    use_torch_frontend,
    H_est,
    dmrs_first_symbols,
    np,
) -> None:
    """Apply inter-DMRS CFO phase correction to channel snapshots in original order."""
    if int(PuschParams.enableCfoCorrection) and AdditionalPosition > 0:
        for posDmrs in range(1, AdditionalPosition + 1):
            if int(getattr(PuschParams, "enable_instant_equ_coef_cfo_corr", 1)):
                ue_cfo = cfoAngle[posDmrs - 1, :]
            else:
                ue_cfo = cfoAngle[-1, :]
            if use_torch_frontend:
                ue_cfo = ue_cfo.reshape(1, -1, 1)
                H_est[posDmrs] = H_est[posDmrs] * torch.exp(
                    -1j
                    * 2
                    * torch.pi
                    * ue_cfo
                    * (dmrs_first_symbols[posDmrs] - dmrs_first_symbols[0])
                )
            else:
                ue_cfo = np.asarray(ue_cfo).reshape(1, -1, 1)
                H_est[posDmrs] = H_est[posDmrs] * np.exp(
                    -1j
                    * 2
                    * np.pi
                    * ue_cfo
                    * (dmrs_first_symbols[posDmrs] - dmrs_first_symbols[0])
                )


def _correct_pusch_detector_channel_timing(
    Xtf, H_est, toEst, use_torch_frontend, np, AdditionalPosition, nl, PuschParams
) -> None:
    """Apply per-layer timing phase correction to each channel snapshot."""
    if int(PuschParams.enableToCorrection):
        nSc = H_est[0].shape[2]
        to_vec = toEst.reshape(-1)
        to_grid = (
            torch.cat(
                (
                    torch.arange(-nSc / 2, 0, device=Xtf.device),
                    torch.arange(1, nSc / 2 + 1, device=Xtf.device),
                )
            )
            if use_torch_frontend
            else np.r_[np.arange(-nSc / 2, 0), np.arange(1, nSc / 2 + 1)]
        )
        for posDmrs in range(AdditionalPosition + 1):
            for ll in range(nl):
                rotation = (
                    torch.exp(-1j * 2 * torch.pi * to_vec[ll] * to_grid)
                    if use_torch_frontend
                    else np.exp(-1j * 2 * np.pi * to_vec[ll] * to_grid)
                )
                H_est[posDmrs][:, ll, :] *= rotation.reshape(1, -1)


def _pusch_detector_cfo_trajectory(
    use_torch_frontend, cfoAngle, np, PuschParams, AdditionalPosition, dmrs_last_symbols
):
    """Construct per-symbol layer CFO values with optional cumulative DMRS intervals."""
    cfo_est_symbols_layers = (
        cfoAngle[-1, :].reshape(1, -1).repeat(14, 1)
        if use_torch_frontend
        else np.repeat(cfoAngle[-1, :].reshape(1, -1), 14, axis=0)
    )
    if (
        int(getattr(PuschParams, "enable_instant_equ_coef_cfo_corr", 1))
        and AdditionalPosition > 0
    ):
        start_sym_idx = 1
        for posDmrs in range(1, AdditionalPosition + 1):
            end_dmrs_sym_idx = dmrs_last_symbols[posDmrs]
            cfo_est_symbols_layers[start_sym_idx - 1 : end_dmrs_sym_idx, :] = (
                cfoAngle[posDmrs - 1, :]
                .reshape(1, -1)
                .repeat(end_dmrs_sym_idx - start_sym_idx + 1, 1)
                if use_torch_frontend
                else np.repeat(
                    cfoAngle[posDmrs - 1, :].reshape(1, -1),
                    end_dmrs_sym_idx - start_sym_idx + 1,
                    axis=0,
                )
            )
            start_sym_idx = end_dmrs_sym_idx + 1
    return cfo_est_symbols_layers


def _equalize_pusch_detector_tdi0(
    *,
    received_grid: _PuschArray,
    parameters: _Any,
    layout: _PuschGridLayout,
    options: _PuschEqualizerOptions,
    channel: _PuschChannelProducts,
    noise: _PuschNoiseProducts,
    synchronization: _PuschSynchronizationProducts,
    traces: _PuschEqualizerTraces,
) -> _PuschEqualizationProducts:
    """Apply the authored detector time-domain interpolation mode 0 and retain equalizer traces."""
    posDmrs = 1
    if options.irc_enabled:
        W, Ree = (
            derive_equalizer_mmse_irc_torch(
                h_est=channel.estimates[0],
                covariance=noise.covariance,
                nl=layout.aggregate_layer_count,
                n_f=layout.subcarrier_count,
                position=posDmrs,
                start_prb=layout.start_prb_one_based,
                n_prb=layout.prb_count,
                subslot=options.subslot_option,
            )
            if options.torch_frontend
            else derive_equalizer_mmse_irc(
                H_est=channel.estimates[0],
                nCov=noise.covariance,
                nl=layout.aggregate_layer_count,
                Nf=layout.subcarrier_count,
                posDmrs=posDmrs,
                startPrb=layout.start_prb_one_based,
                nPrb=layout.prb_count,
                subslot_processing_option=options.subslot_option,
            )
        )
    else:
        W, Ree = (
            derive_equalizer_torch(
                h_est=channel.estimates[0],
                noise=noise.variance.reshape(-1, 1),
                nl=layout.aggregate_layer_count,
                n_f=layout.subcarrier_count,
                position=posDmrs,
                subslot=options.subslot_option,
            )
            if options.torch_frontend
            else derive_equalizer(
                H_est=channel.estimates[0],
                N0_ref=noise.variance.reshape(-1, 1),
                nl=layout.aggregate_layer_count,
                Nf=layout.subcarrier_count,
                posDmrs=posDmrs,
                subslot_processing_option=options.subslot_option,
            )
        )
    traces.coefficients.append(W)
    traces.residuals.append(Ree)
    dmrs_equalizer_weights = [W] * len(layout.dmrs_groups)
    X_est = (
        apply_equalizer_tdi_torch if options.torch_frontend else apply_equalizer_tdi
    )(
        received_grid,
        W,
        parameters.symIdx_data,
        layout.dmrs_symbols,
        layout.aggregate_layer_count,
        layout.subcarrier_count,
        synchronization.symbol_cfo_trajectory,
        synchronization.timing,
        parameters.enableCfoCorrection,
        parameters.enableToCorrection,
        0,
        parameters.numDmrsCdmGrpsNoData,
    )
    return _PuschEqualizationProducts(
        weights=W,
        residual_error=Ree,
        symbols=X_est,
        dmrs_weights=dmrs_equalizer_weights,
    )


def _equalize_pusch_detector_tdi1(
    *,
    received_grid: _PuschArray,
    parameters: _Any,
    layout: _PuschGridLayout,
    options: _PuschEqualizerOptions,
    channel: _PuschChannelProducts,
    noise: _PuschNoiseProducts,
    synchronization: _PuschSynchronizationProducts,
    traces: _PuschEqualizerTraces,
    table: _Any,
    numpy_module: _ModuleType,
) -> _PuschEqualizationProducts:
    """Apply the authored detector time-domain interpolation mode 1 and retain equalizer traces."""
    for posDmrs in range(options.additional_dmrs_position + 1):
        if options.irc_enabled:
            W_pos, Ree_pos = (
                derive_equalizer_mmse_irc_torch(
                    h_est=channel.estimates[posDmrs],
                    covariance=noise.covariance,
                    nl=layout.aggregate_layer_count,
                    n_f=layout.subcarrier_count,
                    position=posDmrs + 1,
                    start_prb=layout.start_prb_one_based,
                    n_prb=layout.prb_count,
                    subslot=options.subslot_option,
                )
                if options.torch_frontend
                else derive_equalizer_mmse_irc(
                    H_est=channel.estimates[posDmrs],
                    nCov=noise.covariance,
                    nl=layout.aggregate_layer_count,
                    Nf=layout.subcarrier_count,
                    posDmrs=posDmrs + 1,
                    startPrb=layout.start_prb_one_based,
                    nPrb=layout.prb_count,
                    subslot_processing_option=options.subslot_option,
                )
            )
        else:
            W_pos, Ree_pos = (
                derive_equalizer_torch(
                    h_est=channel.estimates[posDmrs],
                    noise=noise.variance.reshape(-1, 1),
                    nl=layout.aggregate_layer_count,
                    n_f=layout.subcarrier_count,
                    position=posDmrs + 1,
                    subslot=options.subslot_option,
                )
                if options.torch_frontend
                else derive_equalizer(
                    H_est=channel.estimates[posDmrs],
                    N0_ref=noise.variance.reshape(-1, 1),
                    nl=layout.aggregate_layer_count,
                    Nf=layout.subcarrier_count,
                    posDmrs=posDmrs + 1,
                    subslot_processing_option=options.subslot_option,
                )
            )
        traces.coefficients.append(W_pos)
        traces.residuals.append(Ree_pos)
    dmrs_equalizer_weights = list(traces.coefficients)
    W_int = (interpolate_torch if options.torch_frontend else apply_interpolation)(
        traces.coefficients,
        parameters.symIdx_data,
        layout.dmrs_symbols,
        parameters.numDmrsCdmGrpsNoData,
        table.SimCtrl,
    )
    W = W_int
    Ree = (
        torch.stack(traces.residuals, dim=-1)
        if options.torch_frontend
        else numpy_module.stack(traces.residuals, axis=-1)
    )
    X_est = (
        apply_equalizer_tdi_torch if options.torch_frontend else apply_equalizer_tdi
    )(
        received_grid,
        W_int,
        parameters.symIdx_data,
        layout.dmrs_symbols,
        layout.aggregate_layer_count,
        layout.subcarrier_count,
        synchronization.symbol_cfo_trajectory,
        synchronization.timing,
        parameters.enableCfoCorrection,
        parameters.enableToCorrection,
        options.tdi_mode,
        parameters.numDmrsCdmGrpsNoData,
    )
    return _PuschEqualizationProducts(
        weights=W,
        residual_error=Ree,
        symbols=X_est,
        dmrs_weights=dmrs_equalizer_weights,
    )


def _equalize_pusch_detector_tdi2(
    *,
    received_grid: _PuschArray,
    parameters: _Any,
    layout: _PuschGridLayout,
    options: _PuschEqualizerOptions,
    channel: _PuschChannelProducts,
    noise: _PuschNoiseProducts,
    synchronization: _PuschSynchronizationProducts,
    traces: _PuschEqualizerTraces,
    table: _Any,
    numpy_module: _ModuleType,
    genie_symbols: _PuschArraySeries | None,
) -> _PuschEqualizationProducts:
    """Apply the authored detector time-domain interpolation mode 2 and retain equalizer traces."""
    if genie_symbols is not None and int(
        getattr(table.SimCtrl.alg, "enable_use_genie_channel_for_equalizer", 0)
    ):
        H_int = [genie_symbols[int(symbol) - 1] for symbol in parameters.symIdx_data]
    else:
        H_int = (interpolate_torch if options.torch_frontend else apply_interpolation)(
            channel.estimates,
            parameters.symIdx_data,
            layout.dmrs_symbols,
            parameters.numDmrsCdmGrpsNoData,
            table.SimCtrl,
        )
    for posSym, H_pos in enumerate(H_int):
        if options.irc_enabled:
            W_pos, Ree_pos = (
                derive_equalizer_mmse_irc_torch(
                    h_est=H_pos,
                    covariance=noise.covariance,
                    nl=layout.aggregate_layer_count,
                    n_f=layout.subcarrier_count,
                    position=1,
                    start_prb=layout.start_prb_one_based,
                    n_prb=layout.prb_count,
                    subslot=options.subslot_option,
                )
                if options.torch_frontend
                else derive_equalizer_mmse_irc(
                    H_est=H_pos,
                    nCov=noise.covariance,
                    nl=layout.aggregate_layer_count,
                    Nf=layout.subcarrier_count,
                    posDmrs=1,
                    startPrb=layout.start_prb_one_based,
                    nPrb=layout.prb_count,
                    subslot_processing_option=options.subslot_option,
                )
            )
        else:
            W_pos, Ree_pos = (
                derive_equalizer_torch(
                    h_est=H_pos,
                    noise=noise.variance.reshape(-1, 1),
                    nl=layout.aggregate_layer_count,
                    n_f=layout.subcarrier_count,
                    position=1,
                    subslot=options.subslot_option,
                )
                if options.torch_frontend
                else derive_equalizer(
                    H_est=H_pos,
                    N0_ref=noise.variance.reshape(-1, 1),
                    nl=layout.aggregate_layer_count,
                    Nf=layout.subcarrier_count,
                    posDmrs=1,
                    subslot_processing_option=options.subslot_option,
                )
            )
        traces.coefficients.append(W_pos)
        traces.residuals.append(Ree_pos)
    W = traces.coefficients
    Ree = (
        torch.stack(traces.residuals, dim=-1)
        if options.torch_frontend
        else numpy_module.stack(traces.residuals, axis=-1)
    )
    X_est = (
        apply_equalizer_tdi_torch if options.torch_frontend else apply_equalizer_tdi
    )(
        received_grid,
        W,
        parameters.symIdx_data,
        layout.dmrs_symbols,
        layout.aggregate_layer_count,
        layout.subcarrier_count,
        synchronization.symbol_cfo_trajectory,
        synchronization.timing,
        parameters.enableCfoCorrection,
        parameters.enableToCorrection,
        options.tdi_mode,
        parameters.numDmrsCdmGrpsNoData,
    )
    if int(getattr(table.SimCtrl, "collectDmrsEvm", 0)):
        _collect_pusch_detector_tdi2_dmrs_weights(
            layout=layout,
            options=options,
            channel=channel,
            noise=noise,
            traces=traces,
        )
    return _PuschEqualizationProducts(
        weights=W, residual_error=Ree, symbols=X_est, dmrs_weights=traces.dmrs_weights
    )


def _collect_pusch_detector_tdi2_dmrs_weights(
    layout: _PuschGridLayout,
    options: _PuschEqualizerOptions,
    channel: _PuschChannelProducts,
    noise: _PuschNoiseProducts,
    traces: _PuschEqualizerTraces,
) -> None:
    """Retain per-DMRS equalizer weights for optional mode-2 EVM measurements."""
    for pos_dmrs, h_position in enumerate(channel.estimates):
        if options.irc_enabled:
            (weight, _) = (
                derive_equalizer_mmse_irc_torch(
                    h_est=h_position,
                    covariance=noise.covariance,
                    nl=layout.aggregate_layer_count,
                    n_f=layout.subcarrier_count,
                    position=pos_dmrs + 1,
                    start_prb=layout.start_prb_one_based,
                    n_prb=layout.prb_count,
                    subslot=options.subslot_option,
                )
                if options.torch_frontend
                else derive_equalizer_mmse_irc(
                    H_est=h_position,
                    nCov=noise.covariance,
                    nl=layout.aggregate_layer_count,
                    Nf=layout.subcarrier_count,
                    posDmrs=pos_dmrs + 1,
                    startPrb=layout.start_prb_one_based,
                    nPrb=layout.prb_count,
                    subslot_processing_option=options.subslot_option,
                )
            )
        else:
            (weight, _) = (
                derive_equalizer_torch(
                    h_est=h_position,
                    noise=noise.variance.reshape(-1, 1),
                    nl=layout.aggregate_layer_count,
                    n_f=layout.subcarrier_count,
                    position=pos_dmrs + 1,
                    subslot=options.subslot_option,
                )
                if options.torch_frontend
                else derive_equalizer(
                    H_est=h_position,
                    N0_ref=noise.variance.reshape(-1, 1),
                    nl=layout.aggregate_layer_count,
                    Nf=layout.subcarrier_count,
                    posDmrs=pos_dmrs + 1,
                    subslot_processing_option=options.subslot_option,
                )
            )
        traces.dmrs_weights.append(weight)


def _collect_pusch_detector_dmrs_evm(
    Xtf,
    puschTable,
    PuschParamsUeg,
    use_torch_frontend,
    r_dmrs,
    dmrs_equalizer_weights,
    PuschParams,
    dmrsIdx,
    symIdx_dmrs_vec,
    nl,
    Nf,
    cfo_est_symbols_layers,
    toEst,
    layer_offsets,
    Ree,
):
    """Collect layer DMRS EVM energies and per-UE equation post-equalization SINR."""
    if not use_torch_frontend:
        raise RuntimeError("DMRS EVM collection requires the Torch receiver frontend")
    (signal_energy, error_energy) = _dmrs_post_eq_evm_energies_torch(
        Xtf=Xtf,
        r_dmrs=r_dmrs,
        weights=dmrs_equalizer_weights,
        params=PuschParams,
        pusch_table=puschTable,
        dmrs_idx=dmrsIdx,
        sym_idx_dmrs=symIdx_dmrs_vec,
        nl=nl,
        n_f=Nf,
        cfo_est_symbols_layers=cfo_est_symbols_layers,
        to_est=toEst,
    )
    dmrs_evm_energy_host = _tensor_to_numpy(torch.stack((signal_energy, error_energy)))
    equation_post_eq_snr_host = []
    for params, layer_offset in zip(
        PuschParamsUeg.PuschParams, layer_offsets, strict=True
    ):
        layer_slice = slice(layer_offset, layer_offset + int(params.nl))
        ree_ue = Ree[layer_slice, :, :] if Ree.ndim == 3 else Ree[layer_slice, :]
        (_, equation_snr) = _post_eq_measurements_torch(ree_ue, params)
        equation_post_eq_snr_host.append(_tensor_to_numpy(equation_snr))
    return (dmrs_evm_energy_host, equation_post_eq_snr_host)


def _collect_pusch_detector_data_evm(
    PuschParamsUeg, data_reference_symbols, X_est, layer_offsets
):
    """Validate UE reference alignment and collect optional post-equalization data EVM energies."""
    references = tuple(data_reference_symbols)
    if len(references) != len(PuschParamsUeg.PuschParams):
        raise ValueError("PDSCH data-EVM references must match the UE group")
    data_evm_energy_host = tuple(
        (
            None
            if energy is None
            else tuple(
                (float(value) for value in _tensor_to_numpy(torch.stack(energy)))
            )
            for energy in _data_post_eq_evm_energies_torch(
                x_est=X_est,
                params_per_user=PuschParamsUeg.PuschParams,
                layer_offsets=layer_offsets,
                reference_symbols=references,
            )
        )
    )
    return data_evm_energy_host


def _average_pusch_detector_subslot_covariance(np, Ree):
    """Apply the authored cumulative covariance trace for subslot processing."""
    if isinstance(Ree, torch.Tensor):
        Ree = torch.cumsum(Ree, dim=2) / torch.arange(
            1, Ree.shape[2] + 1, dtype=Ree.real.dtype, device=Ree.device
        ).reshape(1, 1, -1)
    else:
        source_ree = np.asarray(Ree).copy()
        Ree = np.cumsum(source_ree, axis=2) / np.arange(
            1, source_ree.shape[2] + 1
        ).reshape(1, 1, -1)
    Ree_for_tv = [Ree[:, :, idx] for idx in range(Ree.shape[2])]
    return (Ree, Ree_for_tv)


def _attach_pusch_detector_genie_measurements(
    genie_dmrs,
    noiseVar,
    noiseVar_perDmrs,
    params,
    AdditionalPosition,
    nPrb,
    nCov,
    nl,
    Nf,
    startPrb,
    subslot_option,
    np,
    layer_slice,
    rx_data_one,
) -> None:
    """Attach per-UE genie SINR measurements using the original host projection and equalizer."""
    genie_np = [_tensor_to_numpy(value) for value in genie_dmrs]
    genie_ue = [value[:, layer_slice, :] for value in genie_np]
    (_, _, genie_sinr, _, _) = _measurement_vectors_for_rxdata(
        H_est=genie_ue,
        noiseVar=_tensor_to_numpy(noiseVar),
        noiseVar_perDmrs=_tensor_to_numpy(noiseVar_perDmrs),
        PuschParams=params,
        AdditionalPosition=AdditionalPosition,
        nPrb=nPrb,
        nAnt=params.nRx,
        nl=int(params.nl),
    )
    (_, genie_ree) = derive_equalizer_mmse_irc(
        H_est=genie_np[0],
        nCov=_tensor_to_numpy(nCov),
        nl=nl,
        Nf=Nf,
        posDmrs=1,
        startPrb=startPrb,
        nPrb=nPrb,
        subslot_processing_option=subslot_option,
    )
    (_, genie_post_sinr) = _post_eq_measurements(
        np.asarray(genie_ree)[layer_slice, ...], params
    )
    rx_data_one.genie_sinrdB = genie_sinr
    rx_data_one.genie_postEqSinrdB = genie_post_sinr


def _select_pusch_detector_receive_streams(
    puschTable, Xtf, PuschParamsUeg, PuschParams, nl
):
    """Apply static/dynamic stream selection and publish each UE receive antenna count."""
    if int(getattr(puschTable.SimCtrl, "enable_static_dynamic_beamforming", 0)):
        n_streams = (
            nl
            if int(PuschParams.digBFInterfaces) == 0
            else int(PuschParams.digBFInterfaces)
        )
        Xtf = Xtf[:, :, :n_streams]
    for params in PuschParamsUeg.PuschParams:
        params.nRx = Xtf.shape[2]
    return Xtf


def _pusch_detector_dmrs_groups(maxLength, AdditionalPosition, symIdx_dmrs):
    """Group authored DMRS symbols into single- or double-symbol occasions."""
    Nt_dmrs = 1 if maxLength == 1 else 2
    if maxLength == 1:
        dmrsIdx = [[symIdx_dmrs[posDmrs]] for posDmrs in range(AdditionalPosition + 1)]
    else:
        dmrsIdx = [
            symIdx_dmrs[2 * posDmrs : 2 * posDmrs + 2]
            for posDmrs in range(AdditionalPosition + 1)
        ]
    return (Nt_dmrs, dmrsIdx)


def _estimate_pusch_detector_noise(
    Xtf,
    puschTable,
    use_torch_frontend,
    r_dmrs,
    H_est,
    PuschParams,
    dmrsIdx,
    symIdx_dmrs,
    nl,
    portIdx,
    AdditionalPosition,
    np,
):
    """Estimate noise/covariance and retain the original pre-correction channel snapshot."""
    if use_torch_frontend:
        (nCov, noiseVar, noiseVar_perDmrs) = estimate_noise_covariance_torch(
            Xtf=Xtf,
            r_dmrs=r_dmrs,
            h_est=H_est,
            params=PuschParams,
            pusch_table=puschTable,
            dmrs_idx=dmrsIdx,
            sym_idx_dmrs=symIdx_dmrs,
            nl=nl,
            port_idx=portIdx,
            additional_position=AdditionalPosition,
        )
        H_est_save = [h_pos.clone() for h_pos in H_est]
    else:
        (nCov, noiseVar, noiseVar_perDmrs) = _estimate_noise_covariance(
            Xtf=Xtf,
            r_dmrs=r_dmrs,
            H_est=H_est,
            PuschParams=PuschParams,
            puschTable=puschTable,
            dmrsIdx=dmrsIdx,
            symIdx_dmrs=symIdx_dmrs,
            nl=nl,
            portIdx=portIdx,
            AdditionalPosition=AdditionalPosition,
        )
        H_est_save = [np.asarray(h_pos).copy() for h_pos in H_est]
    return (nCov, noiseVar, noiseVar_perDmrs, H_est_save)


def _equalize_pusch_detector(
    *,
    received_grid: _PuschArray,
    table: _Any,
    parameters: _Any,
    layout: _PuschGridLayout,
    options: _PuschEqualizerOptions,
    channel: _PuschChannelProducts,
    noise: _PuschNoiseProducts,
    synchronization: _PuschSynchronizationProducts,
    traces: _PuschEqualizerTraces,
    genie_symbols: _PuschArraySeries | None,
    numpy_module: _ModuleType,
) -> _PuschEqualizationProducts:
    """Select the authored equalizer while retaining borrowed stage products."""
    if options.tdi_mode == 0 or options.additional_dmrs_position == 0:
        return _equalize_pusch_detector_tdi0(
            received_grid=received_grid,
            parameters=parameters,
            layout=layout,
            options=options,
            channel=channel,
            noise=noise,
            synchronization=synchronization,
            traces=traces,
        )
    if options.tdi_mode == 1:
        return _equalize_pusch_detector_tdi1(
            received_grid=received_grid,
            parameters=parameters,
            layout=layout,
            options=options,
            channel=channel,
            noise=noise,
            synchronization=synchronization,
            traces=traces,
            table=table,
            numpy_module=numpy_module,
        )
    if options.tdi_mode == 2:
        return _equalize_pusch_detector_tdi2(
            received_grid=received_grid,
            parameters=parameters,
            layout=layout,
            options=options,
            channel=channel,
            noise=noise,
            synchronization=synchronization,
            traces=traces,
            table=table,
            numpy_module=numpy_module,
            genie_symbols=genie_symbols,
        )
    raise ValueError("TdiMode is not supported")


def _attach_pusch_detector_optional_measurements(
    ch_est_metrics,
    idx_ue,
    rx_data_one,
    dmrs_evm_energy_host,
    layer_slice,
    equation_post_eq_snr_host,
    data_evm_energy_host,
) -> None:
    """Attach optional channel-estimation, DMRS-EVM and data-EVM measurements for one UE."""
    if ch_est_metrics is not None:
        (error_power, reference_power, nmse_db) = ch_est_metrics[idx_ue]
        rx_data_one.chEstErrorPower = error_power
        rx_data_one.chEstReferencePower = reference_power
        rx_data_one.chEstNmseDb = nmse_db
        rx_data_one.NMSE_ChestError_dB = nmse_db
    if dmrs_evm_energy_host is not None:
        signal_energy = float(dmrs_evm_energy_host[0, layer_slice].sum())
        error_energy = float(dmrs_evm_energy_host[1, layer_slice].sum())
        rx_data_one.dmrsEvmSignalEnergy = signal_energy
        rx_data_one.dmrsEvmErrorEnergy = error_energy
        rx_data_one.dmrsEvmPostEqSnrDb = (
            math.inf
            if error_energy == 0.0
            else 10.0 * math.log10(signal_energy / error_energy)
        )
        rx_data_one.equationPostEqSinrDb = equation_post_eq_snr_host[idx_ue]
    if data_evm_energy_host is not None:
        energies = data_evm_energy_host[idx_ue]
        if energies is not None:
            (signal_energy, error_energy) = energies
            rx_data_one.dataEvmSignalEnergy = signal_energy
            rx_data_one.dataEvmErrorEnergy = error_energy
            rx_data_one.dataEvmPostEqSnrDb = (
                math.inf
                if error_energy == 0.0
                else 10.0 * math.log10(signal_energy / error_energy)
            )


def _genie_channel_estimates(Chan_UL, PuschParamsUeg, dmrs_idx, carrier, SimCtrl):
    """Arrange per-symbol genie CFRs for PUSCH channel estimation."""

    np = _import_numpy()
    matrices = []
    tensor_result = False
    for channel, params in zip(Chan_UL, PuschParamsUeg.PuschParams, strict=False):
        tensor_result = _append_pusch_genie_channel_matrix(
            SimCtrl=SimCtrl,
            channel=channel,
            params=params,
            matrices=matrices,
            np=np,
            tensor_result=tensor_result,
        )
    if tensor_result:
        reference = next(value for value in matrices if isinstance(value, torch.Tensor))
        matrices = [
            value
            if isinstance(value, torch.Tensor)
            else torch.as_tensor(value, dtype=reference.dtype, device=reference.device)
            for value in matrices
        ]
        combined = torch.cat(matrices, dim=1)
    else:
        combined = np.concatenate(matrices, axis=1)
    all_symbols = [combined[..., symbol] for symbol in range(int(carrier.N_symb_slot))]
    dmrs = []
    for indices in dmrs_idx:
        first_symbol = int(np.asarray(indices).reshape(-1)[0]) - 1
        value = all_symbols[first_symbol]
        dmrs.append(value.clone() if tensor_result else value.copy())
    return dmrs, all_symbols


def _channel_estimation_metrics(
    estimated_channels, genie_channels, layer_offsets, parameters, sc_indices
):
    """Return conventional per-UE NMSE and its aggregation powers."""

    np = _import_numpy()
    metrics = []
    for offset, params in zip(layer_offsets, parameters, strict=False):
        layer_slice = slice(int(offset), int(offset) + int(params.nl))
        error_power = 0.0
        reference_power = 0.0
        for estimated, genie in zip(estimated_channels, genie_channels, strict=True):
            estimated_ue = estimated[:, layer_slice, sc_indices]
            genie_ue = genie[:, layer_slice, sc_indices]
            if isinstance(estimated_ue, torch.Tensor):
                error_power += float(
                    torch.sum(torch.abs(estimated_ue - genie_ue) ** 2).item()
                )
                reference_power += float(torch.sum(torch.abs(genie_ue) ** 2).item())
            else:
                estimated_ue = np.asarray(estimated_ue)
                genie_ue = np.asarray(genie_ue)
                error_power += float(np.sum(np.abs(estimated_ue - genie_ue) ** 2))
                reference_power += float(np.sum(np.abs(genie_ue) ** 2))
        nmse_db = 10.0 * np.log10(
            error_power / max(reference_power, np.finfo(np.float64).tiny)
        )
        metrics.append((error_power, reference_power, float(nmse_db)))
    return metrics


def _demap_pusch_detector_symbols(
    X_est,
    Ree,
    puschTable,
    PuschParams,
    Nf,
    nPrb,
    startPrb,
    nl_offset,
    TdiMode,
    symIdx_dmrs,
    dmrsIdx,
    nl,
    np,
):
    """Demap equalized symbols and gather data-bearing DMRS resource elements."""
    if isinstance(X_est, torch.Tensor):
        (LLRseq, LLR_demap) = softDemapper_torch(
            X_est=X_est,
            Ree=Ree,
            table=puschTable,
            nl=nl,
            Nt_data=PuschParams.Nt_data,
            Nf=Nf,
            nPrb=nPrb,
            startPrb=startPrb,
            nl_offset=nl_offset,
            qam=PuschParams.qam,
            n_scid=PuschParams.n_scid,
            TdiMode=TdiMode,
            symIdx_data=PuschParams.symIdx_data,
            symIdx_dmrs=symIdx_dmrs,
            dmrsIdx=dmrsIdx,
            numDmrsCdmGrpsNoData=PuschParams.numDmrsCdmGrpsNoData,
            isDataPresent=1,
        )
    else:
        (LLRseq, LLR_demap) = softDemapper(
            X_est=X_est,
            Ree=Ree,
            table=puschTable,
            nl=nl,
            Nt_data=PuschParams.Nt_data,
            Nf=Nf,
            nPrb=nPrb,
            startPrb=startPrb,
            nl_offset=nl_offset,
            qam=PuschParams.qam,
            n_scid=PuschParams.n_scid,
            TdiMode=TdiMode,
            symIdx_data=PuschParams.symIdx_data,
            symIdx_dmrs=symIdx_dmrs,
            dmrsIdx=dmrsIdx,
            numDmrsCdmGrpsNoData=PuschParams.numDmrsCdmGrpsNoData,
            isDataPresent=1,
        )
    if int(PuschParams.numDmrsCdmGrpsNoData) == 1 and (
        not int(PuschParams.pduBitmap) & 2
    ):
        LLRseq_parts = []
        symAll = list(
            range(
                min(PuschParams.symIdx_data[0], symIdx_dmrs[0]),
                max(PuschParams.symIdx_data[-1], symIdx_dmrs[-1]) + 1,
            )
        )
        symIdx_first = symAll[0]
        for symIdx in symAll:
            sym_pos = symIdx - symIdx_first
            if symIdx in symIdx_dmrs:
                LLR_demap_sym = LLR_demap[:, :, 1::2, sym_pos]
            else:
                LLR_demap_sym = LLR_demap[:, :, :, sym_pos]
            if isinstance(LLR_demap_sym, torch.Tensor):
                LLRseq_parts.append(
                    LLR_demap_sym.permute(*reversed(range(LLR_demap_sym.ndim))).reshape(
                        -1, 1
                    )
                )
            else:
                LLRseq_parts.append(LLR_demap_sym.reshape(-1, 1, order="F"))
        LLRseq = (
            torch.cat(LLRseq_parts)
            if LLRseq_parts and isinstance(LLRseq_parts[0], torch.Tensor)
            else np.vstack(LLRseq_parts)
        )
    return (LLRseq, LLR_demap)


def _demultiplex_pusch_detector_uci(
    PuschParams,
    G_harq,
    G_csi1,
    G_csi2,
    G_harq_rvd,
    G_uci,
    nBitsHarq,
    isDataPresent,
    LLRseq,
    np,
    enable_multi_csi2,
    nBitsCsi2,
):
    """Descramble and separate HARQ, CSI part 1, and shared-channel LLRs."""
    if G_harq or G_csi1 or G_csi2:
        uciOnPuschDeMuxDescr = compute_uciOnPuschMux_descriptor(
            nPrb=PuschParams.nPrb,
            nDataSym=PuschParams.Nt_data,
            symIdx_data=PuschParams.symIdx_data,
            symIdx_dmrs=PuschParams.symIdx_dmrs,
            nl=PuschParams.nl,
            Qm=PuschParams.qam,
            G_harq=G_harq,
            G_harq_rvd=G_harq_rvd,
            G_csi1=G_csi1,
            G_csi2=G_csi2,
            G_sch=G_uci,
            nHarqBits=nBitsHarq,
            N_id=PuschParams.N_id,
            n_rnti=PuschParams.n_rnti,
            numDmrsCdmGrpsNoData=PuschParams.numDmrsCdmGrpsNoData,
            isDataPresent=isDataPresent,
        )
        if isinstance(LLRseq, torch.Tensor):
            demux_state = prepare_uci_demux_part0_state(
                input_length=LLRseq.numel(),
                nBitsHarq=nBitsHarq,
                nBitsCsi1=PuschParams.csiPart1BitLength,
                uciOnPuschDeMuxDescr=uciOnPuschDeMuxDescr,
                numDmrsCdmGrpsNoData=PuschParams.numDmrsCdmGrpsNoData,
                harq_length=G_harq,
                csi1_length=G_csi1,
                ulsch_length=G_uci,
                device=LLRseq.device,
            )
            (harq_LLR_descr, csi1_LLR_descr, LLR_descr) = (
                uciUlschDemuxDescram_part0_torch(LLRseq, demux_state)
            )
            csi2_LLR_descr = torch.zeros(
                (0, 1), dtype=LLRseq.dtype, device=LLRseq.device
            )
        else:
            harq_LLR_descr = np.zeros((G_harq, 1), dtype=np.float64)
            csi1_LLR_descr = np.zeros((G_csi1, 1), dtype=np.float64)
            LLR_descr = np.zeros((G_uci, 1), dtype=np.float64)
            (harq_LLR_descr, csi1_LLR_descr, LLR_descr) = uciUlschDemuxDescram_part0(
                harq_LLR_descr=harq_LLR_descr,
                csi1_LLR_descr=csi1_LLR_descr,
                ulsch_LLR_descr=LLR_descr,
                eqOutLLRs=LLRseq,
                nBitsHarq=nBitsHarq,
                nBitsCsi1=PuschParams.csiPart1BitLength,
                uciOnPuschDeMuxDescr=uciOnPuschDeMuxDescr,
                numDmrsCdmGrpsNoData=PuschParams.numDmrsCdmGrpsNoData,
                isDataPresent=isDataPresent,
            )
            csi2_LLR_descr = np.zeros((0, 1), dtype=np.float64)
        if G_csi2 and (not enable_multi_csi2):
            if isinstance(LLRseq, torch.Tensor):
                state2 = prepare_uci_demux_part2_state(
                    input_length=LLRseq.numel(),
                    nBitsCsi2=nBitsCsi2,
                    uciOnPuschDeMuxDescr=uciOnPuschDeMuxDescr,
                    numDmrsCdmGrpsNoData=PuschParams.numDmrsCdmGrpsNoData,
                    csi2_length=G_csi2,
                    ulsch_length=G_uci,
                    device=LLRseq.device,
                )
                (csi2_LLR_descr, LLR_descr) = uciUlschDemuxDescram_part2_torch(
                    LLRseq, state2
                )
            else:
                csi2_LLR_descr = np.zeros((G_csi2, 1), dtype=np.float64)
                (csi2_LLR_descr, LLR_descr) = uciUlschDemuxDescram_part2(
                    csi2_LLR_descr=csi2_LLR_descr,
                    ulsch_LLR_descr=LLR_descr,
                    eqOutLLRs=LLRseq,
                    uciOnPuschDeMuxDescr=uciOnPuschDeMuxDescr,
                    nBitsCsi2=nBitsCsi2,
                    numDmrsCdmGrpsNoData=PuschParams.numDmrsCdmGrpsNoData,
                    isDataPresent=int(PuschParams.pduBitmap) & 1,
                )
    else:
        harq_LLR_descr = np.zeros((0, 1), dtype=np.float64)
        csi1_LLR_descr = np.zeros((0, 1), dtype=np.float64)
        csi2_LLR_descr = np.zeros((0, 1), dtype=np.float64)
        (_scrseq, LLR_descr) = descramble_bits(
            LLRseq, PuschParams.N_id, PuschParams.n_rnti
        )
    return (harq_LLR_descr, csi1_LLR_descr, csi2_LLR_descr, LLR_descr)


def _demultiplex_pusch_detector_csi2(
    PuschParams,
    enable_multi_csi2,
    csi1Bits_est,
    SimCtrl,
    np,
    nBitsHarq,
    G_harq,
    G_harq_rvd,
    G_csi1,
    isDataPresent,
    LLRseq,
):
    """Resolve CSI part 2 length and separate its LLRs from shared data."""
    if enable_multi_csi2:
        nBitsCsi2 = _multi_csi2_length_from_csi1(PuschParams, csi1Bits_est, SimCtrl)
    elif int(getattr(SimCtrl, "forceCsiPart2Length", 0)):
        nBitsCsi2 = int(SimCtrl.forceCsiPart2Length)
    else:
        rank_bit_offset = int(getattr(PuschParams, "rankBitOffset", 0))
        rank_bit_size = int(getattr(PuschParams, "rankBitSize", 0))
        if isinstance(csi1Bits_est, torch.Tensor):
            rank_bits = csi1Bits_est.reshape(-1)[
                rank_bit_offset : rank_bit_offset + rank_bit_size
            ]
            weights = 2 ** torch.arange(
                rank_bit_size - 1, -1, -1, dtype=torch.int64, device=rank_bits.device
            )
            rank = int((rank_bits.to(torch.int64) * weights).sum().item()) + 1
        else:
            rank_bits = np.asarray(csi1Bits_est).reshape(-1)[
                rank_bit_offset : rank_bit_offset + rank_bit_size
            ]
            rank = int("".join((str(int(bit)) for bit in rank_bits)), 2) + 1
        nBitsCsi2 = csiP2PayloadSizeCalc(rank)
    (_G_harq, _G_harq_rvd, _G_csi1, G_csi2, G_uci) = rateMatchSeqLenTx(
        nBitsHarq=nBitsHarq,
        nBitsCsi1=PuschParams.csiPart1BitLength,
        nBitsCsi2=nBitsCsi2,
        pduBitmap=PuschParams.pduBitmap,
        alphaScaling=PuschParams.alphaScaling,
        betaOffsetHarqAck=PuschParams.betaOffsetHarqAck,
        betaOffsetCsi1=PuschParams.betaOffsetCsi1,
        betaOffsetCsi2=PuschParams.betaOffsetCsi2,
        nPuschSym=PuschParams.NrOfSymbols,
        dataSymLoc_array=PuschParams.symIdx_data,
        dmrsSymLoc_array=PuschParams.symIdx_dmrs,
        nPrb=PuschParams.nPrb,
        Nl=PuschParams.nl,
        Qm=PuschParams.qam,
        C=PuschParams.C,
        K=PuschParams.K,
        codeRate=PuschParams.codeRate / 1024,
        startSym=PuschParams.StartSymbolIndex + 1,
        numDmrsCdmGrpsNoData=PuschParams.numDmrsCdmGrpsNoData,
    )
    uciOnPuschDeMuxDescr = compute_uciOnPuschMux_descriptor(
        nPrb=PuschParams.nPrb,
        nDataSym=PuschParams.Nt_data,
        symIdx_data=PuschParams.symIdx_data,
        symIdx_dmrs=PuschParams.symIdx_dmrs,
        nl=PuschParams.nl,
        Qm=PuschParams.qam,
        G_harq=G_harq,
        G_harq_rvd=G_harq_rvd,
        G_csi1=G_csi1,
        G_csi2=G_csi2,
        G_sch=G_uci,
        nHarqBits=nBitsHarq,
        N_id=PuschParams.N_id,
        n_rnti=PuschParams.n_rnti,
        numDmrsCdmGrpsNoData=PuschParams.numDmrsCdmGrpsNoData,
        isDataPresent=isDataPresent,
    )
    if isinstance(LLRseq, torch.Tensor):
        state2 = prepare_uci_demux_part2_state(
            input_length=LLRseq.numel(),
            nBitsCsi2=nBitsCsi2,
            uciOnPuschDeMuxDescr=uciOnPuschDeMuxDescr,
            numDmrsCdmGrpsNoData=PuschParams.numDmrsCdmGrpsNoData,
            csi2_length=G_csi2,
            ulsch_length=G_uci,
            device=LLRseq.device,
        )
        (csi2_LLR_descr, LLR_descr) = uciUlschDemuxDescram_part2_torch(LLRseq, state2)
    else:
        csi2_LLR_descr = np.zeros((G_csi2, 1), dtype=np.float64)
        LLR_descr = np.zeros((G_uci, 1), dtype=np.float64)
        (csi2_LLR_descr, LLR_descr) = uciUlschDemuxDescram_part2(
            csi2_LLR_descr=csi2_LLR_descr,
            ulsch_LLR_descr=LLR_descr,
            eqOutLLRs=LLRseq,
            uciOnPuschDeMuxDescr=uciOnPuschDeMuxDescr,
            nBitsCsi2=nBitsCsi2,
            numDmrsCdmGrpsNoData=PuschParams.numDmrsCdmGrpsNoData,
            isDataPresent=isDataPresent,
        )
    return (nBitsCsi2, G_csi2, G_uci, csi2_LLR_descr, LLR_descr)


def _pusch_detector_uci_lengths(PuschParams, SimCtrl) -> _PuschUciAllocation:
    """Resolve initial UCI presence flags and rate-matched sequence lengths."""
    nBitsHarq = int(PuschParams.harqAckBitLength)
    isDataPresent = int(PuschParams.pduBitmap) & 1
    enable_multi_csi2 = bool(getattr(SimCtrl, "enable_multi_csiP2_fapiv3", 0))
    isCsi2Present = (
        int(getattr(PuschParams, "flagCsiPart2", 0)) > 0
        if enable_multi_csi2
        else bool(int(PuschParams.pduBitmap) & 1 << 5)
    )
    if int(getattr(SimCtrl, "usePuschRxForPdsch", 0)):
        isCsi2Present = False
    if (
        not isDataPresent
        and int(PuschParams.csiPart1BitLength)
        and (not isCsi2Present)
        and (nBitsHarq <= 1)
    ):
        # 38.212 section 6.3.2.1.1: MATLAB promotes absent/one-bit
        # HARQ to the two-bit placeholder for a CSI-only PUSCH.
        nBitsHarq = 2
    (G_harq, G_harq_rvd, G_csi1, G_uci) = rateMatchSeqLen(
        nBitsHarq=nBitsHarq,
        nBitsCsi1=PuschParams.csiPart1BitLength,
        pduBitmap=PuschParams.pduBitmap,
        alphaScaling=PuschParams.alphaScaling,
        betaOffsetHarqAck=PuschParams.betaOffsetHarqAck,
        betaOffsetCsi1=PuschParams.betaOffsetCsi1,
        nPuschSym=PuschParams.NrOfSymbols,
        dataSymLoc_array=PuschParams.symIdx_data,
        dmrsSymLoc_array=PuschParams.symIdx_dmrs,
        nPrb=PuschParams.nPrb,
        Nl=PuschParams.nl,
        Qm=PuschParams.qam,
        C=PuschParams.C,
        K=PuschParams.K,
        codeRate=PuschParams.codeRate / 1024,
        startSym=PuschParams.StartSymbolIndex + 1,
        numDmrsCdmGrpsNoData=PuschParams.numDmrsCdmGrpsNoData,
    )
    G_csi2 = 0
    nBitsCsi2 = 0
    return _PuschUciAllocation(
        harq_payload_bits=nBitsHarq,
        data_present=isDataPresent,
        multi_csi2_enabled=enable_multi_csi2,
        csi2_present=isCsi2Present,
        harq_encoded_bits=G_harq,
        harq_reserved_bits=G_harq_rvd,
        csi1_encoded_bits=G_csi1,
        ulsch_encoded_bits=G_uci,
        csi2_encoded_bits=G_csi2,
        csi2_payload_bits=nBitsCsi2,
    )


@_dataclass(frozen=True, slots=True, eq=False)
class _PuschUciPayloadResult:
    bits: object
    crc_flag: int = 0
    detection_status: int = 0
    dtx: int = 0

    def with_dtx_if_present(self, rate_matched_length):
        if rate_matched_length:
            return _replace(self, dtx=1, detection_status=3)
        return self


def _decode_pusch_detector_uci(qam, length, llrs, bit_count, list_length):
    """Own absent/short/polar UCI bits and their CRC and detection statuses."""
    np = _import_numpy()
    if not length:
        return _PuschUciPayloadResult(np.zeros((0, 1), dtype=np.uint8))
    bits, confidence = _decode_uci_payload(
        llrs=llrs,
        payload_size=bit_count,
        encoded_size=length,
        qam=qam,
        list_length=list_length,
    )
    if int(bit_count) > 11:
        crc_flag = 0 if confidence else 1
        return _PuschUciPayloadResult(bits, crc_flag, 1 if not crc_flag else 2)
    return _PuschUciPayloadResult(bits, detection_status=4)


def _materialize_pusch_detector_equalizer_traces(W, eqCoef_for_tv, Ree_for_tv):
    """Convert equalizer weights and test-vector covariance traces to NumPy."""
    W = (
        [_tensor_to_numpy(value) for value in W]
        if isinstance(W, list)
        else _tensor_to_numpy(W)
    )
    eqCoef_for_tv = [_tensor_to_numpy(value) for value in eqCoef_for_tv]
    Ree_for_tv = [_tensor_to_numpy(value) for value in Ree_for_tv]
    return (W, eqCoef_for_tv, Ree_for_tv)


def _pusch_detector_payload_for_pdsch(
    pusch_payload_ueg, idxUeInUeg, use_pdsch, tbErrUeg, cbErrUeg, rxDataUeg
):
    """Wrap the decoded payload and available EVM measurements for PDSCH callers."""
    payload = pusch_payload_ueg[idxUeInUeg]
    if use_pdsch:
        # MATLAB replaces the raw PUSCH payload with the PDSCH RX
        # output structure consumed by UEreceiver/collectData.
        payload = struct(
            Tb=payload, tbErr=tbErrUeg[idxUeInUeg], cbErr=cbErrUeg[idxUeInUeg]
        )
        rx_data = rxDataUeg[idxUeInUeg]
        if hasattr(rx_data, "dmrsEvmSignalEnergy"):
            payload.dmrsEvmSignalEnergy = float(rx_data.dmrsEvmSignalEnergy)
            payload.dmrsEvmErrorEnergy = float(rx_data.dmrsEvmErrorEnergy)
            payload.dmrsEvmPostEqSnrDb = float(rx_data.dmrsEvmPostEqSnrDb)
            payload.equationPostEqSinrDb = rx_data.equationPostEqSinrDb
        if hasattr(rx_data, "dataEvmSignalEnergy"):
            payload.dataEvmSignalEnergy = float(rx_data.dataEvmSignalEnergy)
            payload.dataEvmErrorEnergy = float(rx_data.dataEvmErrorEnergy)
            payload.dataEvmPostEqSnrDb = float(rx_data.dataEvmPostEqSnrDb)
    return payload


def _request_pusch_detector_receiver_artifact(
    Xtf,
    carrier,
    SimCtrl,
    idxSlot,
    idxPdu,
    UegList,
    pusch_payload_list,
    PuschParamsList,
    rxDataList,
    cbErrList,
    tbErrList,
    puschTable,
    UciRmSeqLenList,
):
    """Resolve the receiver test-vector name and request its post-commit artifact."""
    if "TV_cuphy_" in SimCtrl.genTV.TVname:
        TVname = SimCtrl.genTV.TVname
    else:
        TVname = f"{SimCtrl.genTV.TVname}_PUSCH_gNB_CUPHY_s{idxSlot}p{idxPdu}"
    if not request_artifact(
        "pusch.receiver",
        SimCtrl.genTV.tvDirName,
        TVname,
        UegList,
        pusch_payload_list,
        PuschParamsList,
        Xtf,
        carrier,
        rxDataList,
        cbErrList,
        tbErrList,
        puschTable,
        UciRmSeqLenList,
    ):
        raise RuntimeError(
            "PUSCH receiver GenTV requires a post-commit artifact collector"
        )
    return TVname


def _detPusch_cuphy_backend(
    Xtf,
    X_est,
    Ree,
    W,
    eqCoef_for_tv,
    Ree_for_tv,
    H_est,
    H_est_save,
    delay_mean_microsec,
    delay_spread_microsec,
    dbg_chest,
    cfoEstHz,
    cfoAngle,
    cfoRot,
    toEst,
    toEstMicroSec,
    foCompensationBufferOutput,
    nCov,
    noiseVar,
    noiseVar_perDmrs,
    PuschParams,
    puschTable,
    harqState,
    Nf,
    nPrb,
    startPrb,
    symIdx_dmrs,
    dmrsIdx,
    AdditionalPosition,
    TdiMode,
    nl_offset,
):
    np = _import_numpy()
    SimCtrl = getattr(puschTable, "SimCtrl", struct())
    nl = int(PuschParams.nl)
    layer_slice = slice(int(nl_offset), int(nl_offset) + nl)
    X_est_dft_s_ofdm = (
        X_est.clone() if isinstance(X_est, torch.Tensor) else np.asarray(X_est).copy()
    )
    if int(getattr(PuschParams, "enableTfPrcd", 0)) == 1:
        if isinstance(X_est, torch.Tensor):
            X_est = _undo_dft_s_ofdm_for_demapper_torch(
                X_est=X_est, PuschParams=PuschParams, nPrb=nPrb, startPrb=startPrb
            )
        else:
            X_est = _undo_dft_s_ofdm_for_demapper(
                X_est=X_est,
                PuschParams=PuschParams,
                nPrb=nPrb,
                startPrb=startPrb,
                np=np,
            )

    _unused_torch_device = resolve_device()
    demapper_started = profile_start(synchronize_device=True)
    LLRseq, LLR_demap = _demap_pusch_detector_symbols(
        X_est=X_est,
        Ree=Ree,
        puschTable=puschTable,
        PuschParams=PuschParams,
        Nf=Nf,
        nPrb=nPrb,
        startPrb=startPrb,
        nl_offset=nl_offset,
        TdiMode=TdiMode,
        symIdx_dmrs=symIdx_dmrs,
        dmrsIdx=dmrsIdx,
        nl=nl,
        np=np,
    )

    record_profile_event(
        "pusch.gnb_rx.soft_demapper",
        demapper_started,
        synchronize_device=True,
        tv_name=getattr(getattr(SimCtrl, "genTV", struct()), "TVname", "<unknown>"),
    )
    uci_started = profile_start(synchronize_device=True)
    allocation = _pusch_detector_uci_lengths(PuschParams, SimCtrl)

    harq_LLR_descr, csi1_LLR_descr, csi2_LLR_descr, LLR_descr = (
        _demultiplex_pusch_detector_uci(
            PuschParams=PuschParams,
            G_harq=allocation.harq_encoded_bits,
            G_csi1=allocation.csi1_encoded_bits,
            G_csi2=allocation.csi2_encoded_bits,
            G_harq_rvd=allocation.harq_reserved_bits,
            G_uci=allocation.ulsch_encoded_bits,
            nBitsHarq=allocation.harq_payload_bits,
            isDataPresent=allocation.data_present,
            LLRseq=LLRseq,
            np=np,
            enable_multi_csi2=allocation.multi_csi2_enabled,
            nBitsCsi2=allocation.csi2_payload_bits,
        )
    )

    listLength = int(getattr(getattr(SimCtrl, "alg", struct()), "listLength", 8))
    harq_result = _decode_pusch_detector_uci(
        qam=PuschParams.qam,
        length=allocation.harq_encoded_bits,
        llrs=harq_LLR_descr,
        bit_count=allocation.harq_payload_bits,
        list_length=listLength,
    )
    csi1_result = _decode_pusch_detector_uci(
        qam=PuschParams.qam,
        length=allocation.csi1_encoded_bits,
        llrs=csi1_LLR_descr,
        bit_count=PuschParams.csiPart1BitLength,
        list_length=listLength,
    )
    if allocation.csi2_present:
        nBitsCsi2, G_csi2, G_uci, csi2_LLR_descr, LLR_descr = (
            _demultiplex_pusch_detector_csi2(
                PuschParams=PuschParams,
                enable_multi_csi2=allocation.multi_csi2_enabled,
                csi1Bits_est=csi1_result.bits,
                SimCtrl=SimCtrl,
                np=np,
                nBitsHarq=allocation.harq_payload_bits,
                G_harq=allocation.harq_encoded_bits,
                G_harq_rvd=allocation.harq_reserved_bits,
                G_csi1=allocation.csi1_encoded_bits,
                isDataPresent=allocation.data_present,
                LLRseq=LLRseq,
            )
        )
        allocation = _replace(
            allocation,
            csi2_payload_bits=nBitsCsi2,
            csi2_encoded_bits=G_csi2,
            ulsch_encoded_bits=G_uci,
        )
    csi2_result = _decode_pusch_detector_uci(
        qam=PuschParams.qam,
        length=allocation.csi2_encoded_bits,
        llrs=csi2_LLR_descr,
        bit_count=allocation.csi2_payload_bits,
        list_length=listLength,
    )
    if int(getattr(SimCtrl, "forceRxZero", 0)):
        harq_result = harq_result.with_dtx_if_present(allocation.harq_encoded_bits)
        csi1_result = csi1_result.with_dtx_if_present(allocation.csi1_encoded_bits)
        csi2_result = csi2_result.with_dtx_if_present(allocation.csi2_encoded_bits)

    # Publish the single-payload products at the legacy result boundary.
    harqBits_est, harqCrcFlag = harq_result.bits, harq_result.crc_flag
    csi1Bits_est, csi1CrcFlag = csi1_result.bits, csi1_result.crc_flag
    csi2Bits_est, csi2CrcFlag = csi2_result.bits, csi2_result.crc_flag
    harqDTX, harqDetStatus = harq_result.dtx, harq_result.detection_status
    csi1DTX, csi1DetStatus = csi1_result.dtx, csi1_result.detection_status
    csi2DTX, csi2DetStatus = csi2_result.dtx, csi2_result.detection_status

    record_profile_event(
        "pusch.gnb_rx.uci_processing",
        uci_started,
        synchronize_device=True,
        tv_name=getattr(getattr(SimCtrl, "genTV", struct()), "TVname", "<unknown>"),
    )
    ulsch_started = profile_start(synchronize_device=True)
    decode, harqState = _decode_pusch_ulsch_result(
        is_data_present=bool(allocation.data_present),
        llr_descr=LLR_descr,
        params=PuschParams,
        pusch_table=puschTable,
        sim_ctrl=SimCtrl,
        harq_state=harqState,
        nl=nl,
    )
    tbErr = decode.transport_error
    record_profile_event(
        "pusch.gnb_rx.ulsch_derate_ldpc_crc",
        ulsch_started,
        synchronize_device=True,
        tv_name=getattr(getattr(SimCtrl, "genTV", struct()), "TVname", "<unknown>"),
    )

    materialization_started = profile_start(synchronize_device=True)
    if _compact_performance_results_enabled(SimCtrl, LLRseq):
        if int(getattr(SimCtrl, "usePuschRxForPdsch", 0)):
            rxData, payload, tbErr, cbErr = _compact_pdsch_performance_result(
                decode.transport_bits, tbErr, decode.block_errors
            )
            record_profile_event(
                "pusch.gnb_rx.result_materialization",
                materialization_started,
                synchronize_device=True,
                tv_name=getattr(
                    getattr(SimCtrl, "genTV", struct()), "TVname", "<unknown>"
                ),
                result_policy="compact_pdsch",
            )
            uci_length = struct(
                G=allocation.ulsch_encoded_bits,
                G_harq=allocation.harq_encoded_bits,
                G_harq_rvd=allocation.harq_reserved_bits,
                G_csi1=allocation.csi1_encoded_bits,
                G_csi2=allocation.csi2_encoded_bits,
                nBitsCsi2=allocation.csi2_payload_bits,
            )
            return payload, tbErr, cbErr, rxData, harqState, uci_length
        channel = _PuschChannelProducts(
            estimates=H_est,
            saved_estimates=H_est_save,
            delay_mean_microseconds=delay_mean_microsec,
            delay_spread_microseconds=delay_spread_microsec,
            debug=dbg_chest,
        )
        noise = _PuschNoiseProducts(
            covariance=nCov,
            variance=noiseVar,
            variance_per_dmrs=noiseVar_perDmrs,
        )
        tracking = _PuschCompactTracking(
            cfo_hz=cfoEstHz,
            timing_microseconds=toEstMicroSec,
            fo_compensation=foCompensationBufferOutput,
        )
        uci = _PuschUciDecodeResult(
            harq_bits=harqBits_est,
            csi1_bits=csi1Bits_est,
            csi2_bits=csi2Bits_est,
            harq_dtx=harqDTX,
            csi1_dtx=csi1DTX,
            csi2_dtx=csi2DTX,
            harq_crc_flag=harqCrcFlag,
            csi1_crc_flag=csi1CrcFlag,
            csi2_crc_flag=csi2CrcFlag,
            harq_detection_status=harqDetStatus,
            csi1_detection_status=csi1DetStatus,
            csi2_detection_status=csi2DetStatus,
        )
        rxData, payload, cbErr = _materialize_pusch_compact_result(
            channel=channel,
            noise=noise,
            tracking=tracking,
            decode=decode,
            uci=uci,
            allocation=allocation,
            residual_error=Ree,
            parameters=PuschParams,
            additional_dmrs_position=AdditionalPosition,
            prb_count=nPrb,
            layer_slice=layer_slice,
        )
        record_profile_event(
            "pusch.gnb_rx.result_materialization",
            materialization_started,
            synchronize_device=True,
            tv_name=getattr(getattr(SimCtrl, "genTV", struct()), "TVname", "<unknown>"),
            result_policy="compact",
        )
        uci_length = struct(
            G=allocation.ulsch_encoded_bits,
            G_harq=allocation.harq_encoded_bits,
            G_harq_rvd=allocation.harq_reserved_bits,
            G_csi1=allocation.csi1_encoded_bits,
            G_csi2=allocation.csi2_encoded_bits,
            nBitsCsi2=allocation.csi2_payload_bits,
        )
        return payload, tbErr, cbErr, rxData, harqState, uci_length

    derateCbs = decode.derate_blocks
    derateCbsIndices = decode.derate_indices
    derateCbsIndicesSizes = decode.derate_index_sizes
    TbCbs_est = decode.decoded_blocks
    TbCrc_est = decode.transport_crc_bits
    Tb_est = decode.transport_bits
    cbErr = decode.block_errors
    numItr = decode.iteration_limits
    badItrCnt = decode.bad_iteration_counts

    if isinstance(LLRseq, torch.Tensor):
        (
            LLRseq,
            LLR_demap,
            LLR_descr,
            derateCbs,
            derateCbsIndices,
            derateCbsIndicesSizes,
            TbCbs_est,
            TbCrc_est,
            Tb_est,
            cbErr,
            numItr,
            badItrCnt,
            harq_LLR_descr,
            csi1_LLR_descr,
            csi2_LLR_descr,
            harqBits_est,
            csi1Bits_est,
            csi2Bits_est,
        ) = _torch_rx_outputs_to_numpy(
            LLRseq,
            LLR_demap,
            LLR_descr,
            derateCbs,
            derateCbsIndices,
            derateCbsIndicesSizes,
            TbCbs_est,
            TbCrc_est,
            Tb_est,
            cbErr,
            numItr,
            badItrCnt,
            harq_LLR_descr,
            csi1_LLR_descr,
            csi2_LLR_descr,
            harqBits_est,
            csi1Bits_est,
            csi2Bits_est,
        )

    H_est_save = [_tensor_to_numpy(h_pos) for h_pos in H_est_save]
    Xtf = _tensor_to_numpy(Xtf)
    X_est = _tensor_to_numpy(X_est)
    X_est_dft_s_ofdm = _tensor_to_numpy(X_est_dft_s_ofdm)
    Ree = _tensor_to_numpy(Ree)
    W, eqCoef_for_tv, Ree_for_tv = _materialize_pusch_detector_equalizer_traces(
        W, eqCoef_for_tv, Ree_for_tv
    )
    nCov = _tensor_to_numpy(nCov)
    noiseVar = _tensor_to_numpy(noiseVar)
    noiseVar_perDmrs = _tensor_to_numpy(noiseVar_perDmrs)
    delay_mean_microsec = _tensor_to_numpy(delay_mean_microsec)
    delay_spread_microsec = _tensor_to_numpy(delay_spread_microsec)
    cfoEstHz = _tensor_to_numpy(cfoEstHz)
    cfoAngle = _tensor_to_numpy(cfoAngle)
    cfoRot = _tensor_to_numpy(cfoRot)
    toEst = _tensor_to_numpy(toEst)
    toEstMicroSec = _tensor_to_numpy(toEstMicroSec)
    foCompensationBufferOutput = _tensor_to_numpy(foCompensationBufferOutput)
    if isinstance(dbg_chest, dict):
        dbg_chest = struct(
            **{
                key: [_tensor_to_numpy(item) for item in value]
                if isinstance(value, list)
                else _tensor_to_numpy(value)
                for key, value in dbg_chest.items()
            }
        )

    H_est_ue = [h_pos[:, layer_slice, :] for h_pos in H_est_save]
    X_est_ue = X_est[:, :, layer_slice]
    X_est_dft_s_ofdm_ue = X_est_dft_s_ofdm[:, :, layer_slice]
    ree = np.asarray(Ree)
    Ree_ue = ree[layer_slice, :, :] if ree.ndim == 3 else ree[layer_slice, :]
    eqCoef_ue = _slice_eq_coef_for_ue(W, eqCoef_for_tv, layer_slice)
    Ree_tv_ue = _slice_ree_tv_for_ue(Ree, Ree_for_tv, layer_slice)
    meas_rsrpdB, meas_rsrpdB_ehq, meas_sinrdB, meas_sinrdB_ehq, meas_noiseVardB = (
        _measurement_vectors_for_rxdata(
            H_est=H_est_ue,
            noiseVar=noiseVar,
            noiseVar_perDmrs=noiseVar_perDmrs,
            PuschParams=PuschParams,
            AdditionalPosition=AdditionalPosition,
            nPrb=nPrb,
            nAnt=PuschParams.nRx,
            nl=nl,
        )
    )
    if not int(getattr(getattr(SimCtrl, "alg", struct()), "enableEarlyHarq", 1)):
        # MATLAB only runs detPusch_cuphy_early_harq_measurement when the
        # feature is enabled.  Its preallocated early-HARQ measurements
        # therefore remain zero when the feature is disabled.
        meas_rsrpdB_ehq = np.zeros_like(meas_rsrpdB_ehq)
        meas_sinrdB_ehq = np.zeros_like(meas_sinrdB_ehq)
    postEqNoiseVardB, postEqSinrdB = _post_eq_measurements(Ree_ue, PuschParams)
    (
        dmrsRssiReportedDb,
        dmrsRssiReportedDb_ehq,
        dmrsRssiDb,
    ) = measureRssi(
        Xtf=Xtf,
        measStartPrb=PuschParams.startPrb,
        nMeasPrb=PuschParams.nPrb,
        measSymIdxs=PuschParams.symIdx_dmrs,
        maxLength=PuschParams.maxLength,
    )

    cfoEstHz_ue = np.asarray(cfoEstHz)[:, layer_slice][:, :1]
    cfoAngle_ue = np.asarray(cfoAngle)[:, layer_slice][:, :1]
    cfoRot_ue = np.asarray(cfoRot)[:, :, int(nl_offset)]
    toEst_ue = np.asarray(toEst)[:, layer_slice][:, :1]
    toEstMicroSec_ue = np.asarray(toEstMicroSec)[:, layer_slice][:, :1]

    rxData = struct(
        H_est=H_est_ue,
        H_est_save=np.stack(H_est_ue, axis=-1),
        delay_mean_microsec=delay_mean_microsec,
        delay_spread_microsec=delay_spread_microsec,
        dbg_chest=_slice_dbg_chest_for_ue(dbg_chest, layer_slice),
        cfoEstHz=cfoEstHz_ue,
        cfoAngle=cfoAngle_ue,
        cfoRot=cfoRot_ue,
        toEst=toEst_ue,
        toEstMicroSec=toEstMicroSec_ue,
        foCompensationBufferOutput=foCompensationBufferOutput,
        nCov=nCov,
        noiseVar=noiseVar,
        noiseVar_perDmrs=noiseVar_perDmrs,
        noiseVardB=meas_noiseVardB,
        postEqNoiseVardB=postEqNoiseVardB,
        postEqSinrdB=postEqSinrdB,
        dmrsRssiDb=dmrsRssiDb,
        dmrsRssiReportedDb=dmrsRssiReportedDb,
        dmrsRssiReportedDb_ehq=dmrsRssiReportedDb_ehq,
        rsrpdB=meas_rsrpdB,
        rsrpdB_ehq=meas_rsrpdB_ehq,
        sinrdB=meas_sinrdB,
        sinrdB_ehq=meas_sinrdB_ehq,
        N0_ref=noiseVar,
        eqCoef=eqCoef_ue,
        Ree_tv=Ree_tv_ue,
        Ree=Ree_ue,
        X_est=X_est_ue,
        X_est_DFT_s_OFDM=X_est_dft_s_ofdm_ue,
        lowPaprGroupNumber=np.asarray(
            _tensor_to_numpy(getattr(PuschParams, "lowPaprGroupNumber", [0]))
        ).reshape(-1),
        lowPaprSequenceNumber=np.asarray(
            _tensor_to_numpy(getattr(PuschParams, "lowPaprSequenceNumber", [0]))
        ).reshape(-1),
        LLR_demap=LLR_demap,
        LLRseq=LLRseq,
        LLR_descr=LLR_descr,
        derateCbs=derateCbs,
        derateCbsIndices=derateCbsIndices,
        derateCbsIndicesSizes=derateCbsIndicesSizes,
        TbCbs_est=TbCbs_est,
        TbCrc_est=TbCrc_est,
        TbPayload=Tb_est,
        numItr=numItr,
        badItrCnt=badItrCnt,
        harq_LLR_descr=harq_LLR_descr,
        csi1_LLR_descr=csi1_LLR_descr,
        csi2_LLR_descr=csi2_LLR_descr,
        sch_LLR_descr=LLR_descr,
        harq_uci_est=harqBits_est,
        csi1_uci_est=csi1Bits_est,
        csi2_uci_est=csi2Bits_est,
        harqDTX=harqDTX,
        csi1DTX=csi1DTX,
        csi2DTX=csi2DTX,
        harqCrcFlag=harqCrcFlag,
        csi1CrcFlag=csi1CrcFlag,
        csi2CrcFlag=csi2CrcFlag,
        harqDetStatus=harqDetStatus,
        csi1DetStatus=csi1DetStatus,
        csi2DetStatus=csi2DetStatus,
        nBitsCsi2=allocation.csi2_payload_bits,
    )
    record_profile_event(
        "pusch.gnb_rx.result_materialization",
        materialization_started,
        synchronize_device=True,
        tv_name=getattr(getattr(SimCtrl, "genTV", struct()), "TVname", "<unknown>"),
        result_policy="full",
        compact_requested=int(getattr(SimCtrl, "compactPuschPerformanceResults", 0)),
        execution_lane=active_execution_lane(),
        tensor_backend=isinstance(LLRseq, torch.Tensor),
        gentv_enabled=int(getattr(getattr(SimCtrl, "genTV", struct()), "enable", 0)),
    )
    uci_length = struct(
        G=allocation.ulsch_encoded_bits,
        G_harq=allocation.harq_encoded_bits,
        G_harq_rvd=allocation.harq_reserved_bits,
        G_csi1=allocation.csi1_encoded_bits,
        G_csi2=allocation.csi2_encoded_bits,
        nBitsCsi2=allocation.csi2_payload_bits,
    )
    return Tb_est.T, tbErr, cbErr, rxData, harqState, uci_length


def _decode_uci_payload(llrs, payload_size, encoded_size, qam, list_length):
    if isinstance(llrs, torch.Tensor):
        prepared = prepare_uci_decoder_state(
            K=payload_size,
            E=encoded_size,
            Qm=qam,
            listLength=list_length,
            device=llrs.device,
        )
        return uci_rmsimplex_decode_torch(
            inLLRs=llrs,
            K=payload_size,
            E=encoded_size,
            Qm=qam,
            listLength=list_length,
            prepared=prepared,
        )
    return uci_rmsimplex_decode(
        inLLRs=llrs, K=payload_size, E=encoded_size, Qm=qam, listLength=list_length
    )


def _multi_csi2_length_from_csi1(PuschParams, csi1_bits, SimCtrl):
    """Translate MATLAB's FAPI-v3 CSI-P2 map lookup after CSI-P1 decode."""
    np = _import_numpy()
    forced = int(getattr(SimCtrl, "forceCsiPart2Length", 0))
    if forced:
        return forced
    tensor_bits = csi1_bits if isinstance(csi1_bits, torch.Tensor) else None
    bits = (
        tensor_bits.reshape(-1)
        if tensor_bits is not None
        else np.asarray(csi1_bits, dtype=np.uint8).reshape(-1, order="F")
    )
    width = int(SimCtrl.MAX_NUM_CSI1_PRM)
    report_count = int(PuschParams.nCsi2Reports)
    counts = np.asarray(PuschParams.calcCsi2Size_nPart1Prms).reshape(-1, order="F")
    sizes = np.asarray(PuschParams.calcCsi2Size_prmSizes).reshape(-1, order="F")
    offsets = np.asarray(PuschParams.calcCsi2Size_prmOffsets).reshape(-1, order="F")
    map_indices = np.asarray(PuschParams.calcCsi2Size_csi2MapIdx).reshape(-1, order="F")
    starts = np.asarray(SimCtrl.csi2Maps_bufferStartIdxs).reshape(-1, order="F")
    buffer = np.asarray(SimCtrl.csi2Maps_buffer).reshape(-1, order="F")
    total = 0
    for report_idx in range(report_count):
        aggregated = []
        tensor_segments = []
        for prm_idx in range(int(counts[report_idx])):
            linear_idx = prm_idx + width * report_idx
            size = int(sizes[linear_idx])
            offset = int(offsets[linear_idx])
            if tensor_bits is not None:
                tensor_segments.append(bits[offset : offset + size])
            else:
                aggregated.extend(int(bit) for bit in bits[offset : offset + size])
        if tensor_bits is not None:
            combined = torch.cat(tensor_segments).to(torch.int64)
            weights = 2 ** torch.arange(
                combined.numel() - 1,
                -1,
                -1,
                dtype=torch.int64,
                device=combined.device,
            )
            value = int((combined * weights).sum().item())
        else:
            value = 0
            for bit in aggregated:
                value = (value << 1) | bit
        map_idx = int(map_indices[report_idx])
        total += int(buffer[int(starts[map_idx]) + value])
    return total


def _decode_pusch_ulsch_result(
    *,
    is_data_present,
    llr_descr,
    params,
    pusch_table,
    sim_ctrl,
    harq_state,
    nl,
) -> tuple[_PuschUlschDecodeResult, object]:
    """Keep the legacy tuple conversion at one boundary; HARQ remains separately owned."""
    (
        derateCbs,
        derateCbsIndices,
        derateCbsIndicesSizes,
        TbCbs_est,
        TbCrc_est,
        Tb_est,
        tbErr,
        cbErr,
        numItr,
        badItrCnt,
        harq_state,
    ) = _decode_ulsch_if_present(
        is_data_present=is_data_present,
        llr_descr=llr_descr,
        params=params,
        pusch_table=pusch_table,
        sim_ctrl=sim_ctrl,
        harq_state=harq_state,
        nl=nl,
    )
    return _PuschUlschDecodeResult(
        derate_blocks=derateCbs,
        derate_indices=derateCbsIndices,
        derate_index_sizes=derateCbsIndicesSizes,
        decoded_blocks=TbCbs_est,
        transport_crc_bits=TbCrc_est,
        transport_bits=Tb_est,
        transport_error=tbErr,
        block_errors=cbErr,
        iteration_limits=numItr,
        bad_iteration_counts=badItrCnt,
    ), harq_state


def _decode_ulsch_if_present(
    is_data_present, llr_descr, params, pusch_table, sim_ctrl, harq_state, nl
):
    """Translate MATLAB's ``if isDataPresent`` LDPC/HARQ branch."""
    if isinstance(llr_descr, torch.Tensor):
        return _decode_ulsch_if_present_torch(
            is_data_present=is_data_present,
            llr_descr=llr_descr,
            params=params,
            pusch_table=pusch_table,
            sim_ctrl=sim_ctrl,
            harq_state=harq_state,
            nl=nl,
        )
    np = _import_numpy()
    if not is_data_present:
        empty_float = np.zeros((0, 0), dtype=np.float64)
        empty_int = np.zeros((0, 0), dtype=np.int64)
        empty_bits = np.zeros((0, 0), dtype=np.uint8)
        return (
            empty_float,
            empty_int,
            empty_int.copy(),
            empty_bits,
            empty_bits.copy(),
            empty_bits.copy(),
            0,
            np.zeros((0, 0), dtype=np.uint8),
            empty_float.copy(),
            empty_float.copy(),
            harq_state,
        )

    G = int(np.asarray(llr_descr).size)
    derate_cbs, nV_parity, indices, index_sizes = derate_match(
        LLR_demap=llr_descr,
        BGN=params.BGN,
        C=params.C,
        qam=params.qam,
        K=params.K,
        F=params.F,
        K_prime=params.K_prime,
        Zc=params.Zc,
        nl=nl,
        N_data=params.N_data,
        rvIdx=params.rvIdx,
        Nref=params.Nref,
        G=G,
    )
    harq_key = f"hpid_{params.harqProcessID}_rnti_{params.n_rnti}"
    derate_cbs = _combine_harq_llrs(
        harq_state=harq_state,
        harq_key=harq_key,
        derate_cbs=derate_cbs,
        fp_flag=int(getattr(sim_ctrl, "fp_flag_pusch_demapper_out_llr", 0)),
    )
    dmi_method = getattr(
        getattr(sim_ctrl, "alg", struct()), "LDPC_DMI_method", "LUT_spef"
    )
    if dmi_method == "fixed":
        max_iterations = np.full(params.C, int(sim_ctrl.alg.LDPC_maxItr))
    elif dmi_method == "per_UE":
        max_iterations = np.full(params.C, int(params.ldpcMaxNumItrPerUe))
    else:
        spef = params.qam * (params.codeRate / 1024)
        if spef > 7.2:
            max_iterations = np.full(params.C, 7)
        elif spef < 0.4:
            max_iterations = np.full(params.C, 20)
        else:
            max_iterations = np.full(params.C, 10)
    tb_cbs, _num_iterations, bad_iteration_count = LDPC_decode(
        LLR=derate_cbs,
        nV_parity=nV_parity,
        puschTable=pusch_table,
        Zc=params.Zc,
        C=params.C,
        BGN=params.BGN,
        i_LS=params.i_LS,
        K_prime=params.K_prime,
        CRCstr=params.CRC,
        maxNumItr_CBs=max_iterations,
    )
    num_iterations = np.asarray(max_iterations, dtype=np.float64).reshape(-1, 1)
    tb_crc, cb_err = block_desegment(
        TbCbs_est=tb_cbs, C=params.C, K_prime=params.K_prime, table=pusch_table
    )
    tb_est, tb_err = CRC_decode(tb_crc, params.CRC, pusch_table)
    if np.asarray(cb_err).size == 1:
        cb_err = tb_err

    harq_config = getattr(sim_ctrl, "puschHARQ", struct())
    attempt_count = int(harq_state[harq_key].rxAttemptCount)
    if (
        (
            int(tb_err) == 0
            and attempt_count >= int(getattr(harq_config, "MinTransmissions", 1))
        )
        or attempt_count >= int(getattr(harq_config, "MaxTransmissions", 1))
        or int(getattr(harq_config, "EnableAutoHARQ", 0)) == 0
    ):
        harq_state.pop(harq_key, None)
    return (
        derate_cbs,
        indices,
        index_sizes,
        tb_cbs,
        tb_crc,
        tb_est,
        tb_err,
        cb_err,
        num_iterations,
        bad_iteration_count,
        harq_state,
    )


def _decode_ulsch_if_present_torch(
    is_data_present, llr_descr, params, pusch_table, sim_ctrl, harq_state, nl
):
    """Continuous data-only PUSCH de-rate/HARQ/LDPC/CRC tensor boundary."""

    if not is_data_present:
        target = llr_descr.device
        empty_float = torch.zeros((0, 0), dtype=llr_descr.dtype, device=target)
        empty_int = torch.zeros((0, 0), dtype=torch.int64, device=target)
        empty_bits = torch.zeros((0, 0), dtype=torch.uint8, device=target)
        return (
            empty_float,
            empty_int,
            empty_int.clone(),
            empty_bits,
            empty_bits.clone(),
            empty_bits.clone(),
            0,
            torch.zeros((0, 0), dtype=torch.uint8, device=target),
            empty_float.clone(),
            empty_float.clone(),
            harq_state,
        )

    target = llr_descr.device
    G = llr_descr.numel()
    tv_name = getattr(getattr(sim_ctrl, "genTV", struct()), "TVname", "<unknown>")
    state_started = profile_start(synchronize_device=True)
    derate_state, ldpc_state = _prepared_pusch_rx_states(
        int(params.BGN),
        int(params.C),
        int(params.qam),
        int(params.K),
        int(params.F),
        int(params.K_prime),
        int(params.Zc),
        int(nl),
        int(params.N_data),
        int(params.rvIdx),
        int(params.Nref),
        int(G),
        int(params.i_LS),
        str(target),
    )
    record_profile_event(
        "pusch.gnb_rx.ulsch.state_preparation",
        state_started,
        synchronize_device=True,
        tv_name=tv_name,
        code_blocks=int(params.C),
    )
    derate_started = profile_start(synchronize_device=True)
    derate_cbs, n_v_parity, indices, index_sizes = derate_match_prepared_torch(
        llr_descr, derate_state
    )
    record_profile_event(
        "pusch.gnb_rx.ulsch.derate_match",
        derate_started,
        synchronize_device=True,
        tv_name=tv_name,
        code_blocks=int(params.C),
    )
    harq_key = f"hpid_{params.harqProcessID}_rnti_{params.n_rnti}"
    harq_started = profile_start(synchronize_device=True)
    derate_cbs = combine_harq_llrs_torch(
        harq_state=harq_state,
        harq_key=harq_key,
        derate_cbs=derate_cbs,
        fp_flag=int(getattr(sim_ctrl, "fp_flag_pusch_demapper_out_llr", 0)),
    )
    record_profile_event(
        "pusch.gnb_rx.ulsch.harq_combine",
        harq_started,
        synchronize_device=True,
        tv_name=tv_name,
        code_blocks=int(params.C),
    )
    max_iterations = _ldpc_iteration_limits(params, sim_ctrl)
    ldpc_started = profile_start(synchronize_device=True)
    tb_cbs, _actual_iterations, bad_iteration_count = LDPC_decode_torch(
        LLR=derate_cbs,
        nV_parity=n_v_parity,
        puschTable=pusch_table,
        Zc=params.Zc,
        C=params.C,
        BGN=params.BGN,
        i_LS=params.i_LS,
        K_prime=params.K_prime,
        CRCstr=params.CRC,
        maxNumItr_CBs=max_iterations,
        prepared=ldpc_state,
    )
    record_profile_event(
        "pusch.gnb_rx.ulsch.ldpc_decode",
        ldpc_started,
        synchronize_device=True,
        tv_name=tv_name,
        code_blocks=int(params.C),
        max_iterations=int(max_iterations[0]),
    )
    # Preserve MATLAB/LLS reporting: numItr records configured limits rather
    # than the decoder's early-termination count.
    num_iterations = torch.as_tensor(
        max_iterations, dtype=torch.float64, device=target
    ).reshape(-1, 1)
    desegment_started = profile_start(synchronize_device=True)
    tb_crc, cb_err = block_desegment_torch(
        tb_cbs, params.C, params.K_prime, device=target
    )
    record_profile_event(
        "pusch.gnb_rx.ulsch.block_desegment",
        desegment_started,
        synchronize_device=True,
        tv_name=tv_name,
        code_blocks=int(params.C),
    )
    crc_started = profile_start(synchronize_device=True)
    tb_est, tb_err = CRC_decode_torch(tb_crc, params.CRC, device=target)
    record_profile_event(
        "pusch.gnb_rx.ulsch.crc_decode",
        crc_started,
        synchronize_device=True,
        tv_name=tv_name,
        code_blocks=int(params.C),
    )
    if cb_err.numel() == 1:
        cb_err = tb_err

    harq_config = getattr(sim_ctrl, "puschHARQ", struct())
    attempt_count = int(harq_state[harq_key].rxAttemptCount)
    if (
        (
            int(tb_err) == 0
            and attempt_count >= int(getattr(harq_config, "MinTransmissions", 1))
        )
        or attempt_count >= int(getattr(harq_config, "MaxTransmissions", 1))
        or int(getattr(harq_config, "EnableAutoHARQ", 0)) == 0
    ):
        harq_state.pop(harq_key, None)
    return (
        derate_cbs,
        indices,
        index_sizes,
        tb_cbs,
        tb_crc,
        tb_est,
        tb_err,
        cb_err,
        num_iterations,
        bad_iteration_count,
        harq_state,
    )


def _ldpc_iteration_limits(params, sim_ctrl):
    np = _import_numpy()
    method = getattr(getattr(sim_ctrl, "alg", struct()), "LDPC_DMI_method", "LUT_spef")
    if method == "fixed":
        return np.full(params.C, int(sim_ctrl.alg.LDPC_maxItr))
    if method == "per_UE":
        return np.full(params.C, int(params.ldpcMaxNumItrPerUe))
    spef = params.qam * (params.codeRate / 1024)
    return np.full(params.C, 7 if spef > 7.2 else 20 if spef < 0.4 else 10)


@lru_cache(maxsize=128)
def _prepared_pusch_rx_states(
    bgn,
    blocks,
    qam,
    k,
    filler,
    k_prime,
    zc,
    nl,
    n_data,
    rv,
    nref,
    G,
    i_ls,
    device_key,
):
    derate = prepare_derate_match_state(
        BGN=bgn,
        C=blocks,
        qam=qam,
        K=k,
        F=filler,
        K_prime=k_prime,
        Zc=zc,
        nl=nl,
        N_data=n_data,
        rvIdx=rv,
        Nref=nref,
        G=G,
        device=device_key,
    )
    ldpc = prepare_ldpc_state(bgn, i_ls, zc, device=device_key)
    return derate, ldpc


def _tensor_to_numpy(value):
    if not isinstance(value, torch.Tensor):
        return value
    return tensor_to_numpy_snapshot(value)


def _dmrs_post_eq_evm_energies_torch(
    *,
    Xtf,
    r_dmrs,
    weights,
    params,
    pusch_table,
    dmrs_idx,
    sym_idx_dmrs,
    nl,
    n_f,
    cfo_est_symbols_layers,
    to_est,
):
    """Return per-layer reference/error energy on occupied DMRS REs only."""

    if len(weights) != len(dmrs_idx):
        raise ValueError("one DMRS equalizer is required for each DMRS position")
    reference_grid = embed_dmrs_UL(
        Xtf=torch.zeros(
            (int(n_f), int(Xtf.shape[1]), int(nl)),
            dtype=Xtf.dtype,
            device=Xtf.device,
        ),
        r_dmrs=r_dmrs,
        nl=int(nl),
        portIdx=params.portIdx,
        n_scid=params.n_scid,
        symIdx_dmrs=sym_idx_dmrs,
        Nt_dmrs=params.Nt_dmrs,
        # Multi-layer OCC despreading retains one extra DMRS CDM gain in the
        # equalized pilot. ``embed_dmrs_UL`` accepts energy (and applies its
        # square root), so include that extra factor only for multi-layer
        # detector groups. One-layer MU receivers retain the authored boost.
        energy=float(params.energy) ** (2 if int(nl) > 1 else 1),
        nPrb=params.nPrb,
        startPrb=params.startPrb,
        pdschTable=pusch_table,
        enableTfPrcd=params.enableTfPrcd,
        enablePrcdBf=0,
        PM_W=[],
        scrSeq=[],
    )
    signal_energy = torch.zeros(
        (int(nl),), dtype=active_dtype_policy().real, device=Xtf.device
    )
    error_energy = torch.zeros_like(signal_energy)
    first_dmrs_symbol = int(sym_idx_dmrs[0])
    timing = torch.as_tensor(
        to_est, dtype=active_dtype_policy().real, device=Xtf.device
    ).reshape(-1)
    frequency = torch.arange(
        -int(n_f) / 2 + 1,
        int(n_f) / 2 + 1,
        dtype=active_dtype_policy().real,
        device=Xtf.device,
    )

    for position, symbols in enumerate(dmrs_idx):
        weight = weights[position]
        for symbol_value in symbols:
            symbol = int(symbol_value)
            received = Xtf[:, symbol - 1, :].to(dtype=weight.dtype)
            estimate = torch.einsum("fla,fa->fl", weight.permute(2, 0, 1), received)
            if int(params.enableCfoCorrection):
                cfo = cfo_est_symbols_layers[symbol - 1, :]
                estimate = (
                    estimate
                    * torch.exp(
                        -1j * 2 * torch.pi * cfo * (symbol - first_dmrs_symbol)
                    )[None, :]
                )
            if int(params.enableToCorrection):
                estimate = estimate * torch.exp(
                    -1j * 2 * torch.pi * frequency[:, None] * timing[None, :]
                )
            reference = reference_grid[:, symbol - 1, :]
            occupied = torch.abs(reference) > 0
            signal_energy = (
                signal_energy
                + torch.sum(
                    torch.where(occupied, torch.abs(reference) ** 2, 0.0), dim=0
                ).real
            )
            error_energy = (
                error_energy
                + torch.sum(
                    torch.where(
                        occupied,
                        torch.abs(estimate - reference) ** 2,
                        0.0,
                    ),
                    dim=0,
                ).real
            )
    return signal_energy, error_energy


def _torch_rx_outputs_to_numpy(*values):
    return tuple(_tensor_to_numpy(value) for value in values)


def _compact_performance_results_enabled(sim_ctrl, value) -> bool:
    """Select the small host result contract used by PUSCH/PDSCH performance."""

    return bool(
        isinstance(value, torch.Tensor)
        and active_execution_lane() == "performance"
        and int(getattr(sim_ctrl, "compactPuschPerformanceResults", 0))
        and not int(getattr(getattr(sim_ctrl, "genTV", struct()), "enable", 0))
    )


def _compact_pdsch_performance_result(tb_est, tb_err, cb_err):
    """Transfer only error flags consumed by PDSCH performance collection."""

    np = _import_numpy()
    device = tb_est.device
    tb_tensor = torch.as_tensor(tb_err, dtype=torch.int16, device=device).reshape(-1)
    cb_tensor = torch.as_tensor(cb_err, dtype=torch.int16, device=device).reshape(-1)
    error_host = _tensor_to_numpy(torch.cat((tb_tensor, cb_tensor)))
    tb_count = tb_tensor.numel()
    rx_data = struct(compactPerformanceResult=1)
    payload = np.empty((0,), dtype=np.uint8)
    return rx_data, payload, error_host[:tb_count], error_host[tb_count:]


def _materialize_pusch_compact_result(
    *,
    channel: _PuschChannelProducts,
    noise: _PuschNoiseProducts,
    tracking: _PuschCompactTracking,
    decode: _PuschUlschDecodeResult,
    uci: _PuschUciDecodeResult,
    allocation: _PuschUciAllocation,
    residual_error: _PuschArray,
    parameters,
    additional_dmrs_position,
    prb_count,
    layer_slice,
):
    """Project borrowed named results through the unchanged legacy compact contract."""
    return _compact_performance_rx_data(
        H_est_save=channel.saved_estimates,
        Ree=residual_error,
        noiseVar=noise.variance,
        noiseVar_perDmrs=noise.variance_per_dmrs,
        cfoEstHz=tracking.cfo_hz,
        toEstMicroSec=tracking.timing_microseconds,
        foCompensationBufferOutput=tracking.fo_compensation,
        Tb_est=decode.transport_bits,
        cbErr=decode.block_errors,
        harqBits_est=uci.harq_bits,
        csi1Bits_est=uci.csi1_bits,
        csi2Bits_est=uci.csi2_bits,
        harqDTX=uci.harq_dtx,
        csi1DTX=uci.csi1_dtx,
        csi2DTX=uci.csi2_dtx,
        harqCrcFlag=uci.harq_crc_flag,
        csi1CrcFlag=uci.csi1_crc_flag,
        csi2CrcFlag=uci.csi2_crc_flag,
        harqDetStatus=uci.harq_detection_status,
        csi1DetStatus=uci.csi1_detection_status,
        csi2DetStatus=uci.csi2_detection_status,
        nBitsCsi2=allocation.csi2_payload_bits,
        G_harq=allocation.harq_encoded_bits,
        PuschParams=parameters,
        AdditionalPosition=additional_dmrs_position,
        nPrb=prb_count,
        layer_slice=layer_slice,
    )


def _compact_performance_rx_data(
    *,
    H_est_save,
    Ree,
    noiseVar,
    noiseVar_perDmrs,
    cfoEstHz,
    toEstMicroSec,
    foCompensationBufferOutput,
    Tb_est,
    cbErr,
    harqBits_est,
    csi1Bits_est,
    csi2Bits_est,
    harqDTX,
    csi1DTX,
    csi2DTX,
    harqCrcFlag,
    csi1CrcFlag,
    csi2CrcFlag,
    harqDetStatus,
    csi1DetStatus,
    csi2DetStatus,
    nBitsCsi2,
    G_harq,
    PuschParams,
    AdditionalPosition,
    nPrb,
    layer_slice,
):
    """Materialize only fields consumed by performance collection and RX state."""

    nl = int(PuschParams.nl)
    H_est_ue = [value[:, layer_slice, :] for value in H_est_save]
    ree_ue = Ree[layer_slice, :, :] if Ree.ndim == 3 else Ree[layer_slice, :]
    rsrp_db, rsrp_db_ehq, sinr_db, sinr_db_ehq, noise_db = (
        _measurement_vectors_for_rxdata_torch(
            H_est=H_est_ue,
            noiseVar=noiseVar,
            noiseVar_perDmrs=noiseVar_perDmrs,
            PuschParams=PuschParams,
            AdditionalPosition=AdditionalPosition,
            nPrb=nPrb,
            nAnt=PuschParams.nRx,
            nl=nl,
        )
    )
    post_eq_noise_db, post_eq_sinr_db = _post_eq_measurements_torch(ree_ue, PuschParams)
    cfo_est = cfoEstHz[:, layer_slice][:, :1]
    timing_est = toEstMicroSec[:, layer_slice][:, :1]

    metric_tensors = (
        cfo_est,
        timing_est,
        noise_db,
        post_eq_noise_db,
        post_eq_sinr_db,
        rsrp_db,
        rsrp_db_ehq,
        sinr_db,
        sinr_db_ehq,
    )
    metric_shapes = [tuple(value.shape) for value in metric_tensors]
    metric_sizes = [value.numel() for value in metric_tensors]
    metric_dtype = cfo_est.dtype
    metric_host = _tensor_to_numpy(
        torch.cat([value.reshape(-1).to(metric_dtype) for value in metric_tensors])
    )
    metric_values = []
    offset = 0
    for shape, size in zip(metric_shapes, metric_sizes, strict=True):
        metric_values.append(metric_host[offset : offset + size].reshape(shape))
        offset += size
    (
        cfo_est_host,
        timing_est_host,
        noise_db_host,
        post_eq_noise_db_host,
        post_eq_sinr_db_host,
        rsrp_db_host,
        rsrp_db_ehq_host,
        sinr_db_host,
        sinr_db_ehq_host,
    ) = metric_values

    bit_values = (Tb_est, cbErr, harqBits_est, csi1Bits_est, csi2Bits_est)
    bit_tensors = [
        torch.as_tensor(value, dtype=torch.uint8, device=Tb_est.device)
        for value in bit_values
    ]
    bit_shapes = [tuple(value.shape) for value in bit_tensors]
    bit_sizes = [value.numel() for value in bit_tensors]
    bit_host = _tensor_to_numpy(torch.cat([value.reshape(-1) for value in bit_tensors]))
    unpacked_bits = []
    offset = 0
    for shape, size in zip(bit_shapes, bit_sizes, strict=True):
        unpacked_bits.append(bit_host[offset : offset + size].reshape(shape))
        offset += size
    payload_host, cb_err_host, harq_host, csi1_host, csi2_host = unpacked_bits
    fo_buffer_host = _tensor_to_numpy(foCompensationBufferOutput)

    rx_data = struct(
        compactPerformanceResult=1,
        cfoEstHz=cfo_est_host,
        toEstMicroSec=timing_est_host,
        foCompensationBufferOutput=fo_buffer_host,
        noiseVardB=noise_db_host,
        postEqNoiseVardB=post_eq_noise_db_host,
        postEqSinrdB=post_eq_sinr_db_host,
        rsrpdB=rsrp_db_host,
        rsrpdB_ehq=rsrp_db_ehq_host,
        sinrdB=sinr_db_host,
        sinrdB_ehq=sinr_db_ehq_host,
        TbPayload=payload_host,
        cbErr=cb_err_host,
        harq_LLR_descr=[],
        harqLlrDescrSize=int(G_harq),
        harq_uci_est=harq_host,
        csi1_uci_est=csi1_host,
        csi2_uci_est=csi2_host,
        harqDTX=harqDTX,
        csi1DTX=csi1DTX,
        csi2DTX=csi2DTX,
        harqCrcFlag=harqCrcFlag,
        csi1CrcFlag=csi1CrcFlag,
        csi2CrcFlag=csi2CrcFlag,
        harqDetStatus=harqDetStatus,
        csi1DetStatus=csi1DetStatus,
        csi2DetStatus=csi2DetStatus,
        nBitsCsi2=nBitsCsi2,
        lowPaprGroupNumber=_tensor_to_numpy(
            getattr(PuschParams, "lowPaprGroupNumber", [0])
        ),
        lowPaprSequenceNumber=_tensor_to_numpy(
            getattr(PuschParams, "lowPaprSequenceNumber", [0])
        ),
    )
    return rx_data, payload_host.T, cb_err_host


def _combine_harq_llrs(harq_state, harq_key, derate_cbs, fp_flag):
    """Apply MATLAB's receive-attempt accounting and quantized HARQ combining."""
    np = _import_numpy()
    current = np.asarray(derate_cbs, dtype=np.float64)
    if harq_key not in harq_state:
        harq_state[harq_key] = struct(rxAttemptCount=1, llrBuffer=current)
        return current

    state = harq_state[harq_key]
    state.rxAttemptCount = int(state.rxAttemptCount) + 1
    state.llrBuffer = (
        Varray(state.llrBuffer, fp_flag) + Varray(current, fp_flag)
    ).value
    harq_state[harq_key] = state
    return np.clip(np.asarray(state.llrBuffer, dtype=np.float64), -10000.0, 10000.0)


def _undo_dft_s_ofdm_for_demapper(X_est, PuschParams, nPrb, startPrb, np):
    out = np.asarray(X_est, dtype=np.complex128).copy()
    idx_freq = (int(startPrb) - 1) * 12 + np.arange(int(nPrb) * 12)
    n_fft = int(nPrb) * 12
    n_sym = len(getattr(PuschParams, "symIdx_data", []))
    for idx_sym in range(n_sym):
        out[idx_freq, idx_sym, :] = np.sqrt(n_fft) * np.fft.ifft(
            out[idx_freq, idx_sym, :], axis=0
        )
    return out


def _undo_dft_s_ofdm_for_demapper_torch(X_est, PuschParams, nPrb, startPrb):
    out = X_est.clone()
    first = (int(startPrb) - 1) * 12
    count = int(nPrb) * 12
    frequency = torch.arange(first, first + count, device=X_est.device)
    n_sym = len(getattr(PuschParams, "symIdx_data", []))
    out[frequency, :n_sym, :] = math.sqrt(count) * torch.fft.ifft(
        out[frequency, :n_sym, :], dim=0
    )
    return out


def _bfw_enable_prg_chest(puschTable, PuschParams) -> int:
    """Mirror MATLAB's SimCtrl.bfw selector for the channel estimator."""
    sim_ctrl = getattr(puschTable, "SimCtrl", struct())
    bfw = getattr(sim_ctrl, "bfw", struct())
    return int(
        getattr(
            bfw,
            "enable_prg_chest",
            getattr(PuschParams, "enable_prg_chest", 0),
        )
    )


def _slice_eq_coef_for_ue(W, eqCoef_for_tv, layer_slice):
    np = _import_numpy()
    if len(eqCoef_for_tv) > 1:
        return np.stack(eqCoef_for_tv, axis=0)[:, layer_slice, :, :]
    return np.asarray(W)[layer_slice, :, :]


def _slice_ree_tv_for_ue(Ree, Ree_for_tv, layer_slice):
    np = _import_numpy()
    if len(Ree_for_tv) > 1:
        return np.stack(Ree_for_tv, axis=-1)[layer_slice, :, :]
    ree = np.asarray(Ree)
    return ree[layer_slice, :, :] if ree.ndim == 3 else ree[layer_slice, :]


def _slice_dbg_chest_for_ue(dbg_chest, layer_slice):
    np = _import_numpy()
    if not dbg_chest or not hasattr(dbg_chest, "H_LS_est"):
        return dbg_chest
    dbg = struct(**dbg_chest)
    dbg.H_LS_est = [np.asarray(h_ls)[:, layer_slice, :] for h_ls in dbg_chest.H_LS_est]
    return dbg


def _estimate_cfo_to(
    H_est,
    PuschParams,
    AdditionalPosition,
    nl,
    Nf,
    nPrb,
    startPrb,
    symIdx_dmrs,
    dmrsIdx,
    noiseVar,
    ue_layer_slices,
    ue_params=None,
):
    del Nf
    np = _import_numpy()
    nAnt = np.asarray(H_est[0]).shape[0]
    nLayer = int(nl)
    cfo_est = np.zeros((max(int(AdditionalPosition), 1), nLayer), dtype=np.float64)
    to_est = np.zeros((1, nLayer), dtype=np.float64)
    cfo_est_Hz = np.zeros((max(int(AdditionalPosition), 1), nLayer), dtype=np.float64)
    to_est_microsec = np.zeros((1, nLayer), dtype=np.float64)
    if ue_params is None:
        ue_params = [PuschParams for _ in ue_layer_slices]
    fo_buffers = np.ones((len(ue_layer_slices),), dtype=np.complex128)

    if (
        int(getattr(PuschParams, "enableCfoEstimation", 0))
        and int(AdditionalPosition) > 0
    ):
        cfo_est, cfo_est_Hz, fo_buffers = _estimate_pusch_cfo_state(
            AdditionalPosition=AdditionalPosition,
            PuschParams=PuschParams,
            H_est=H_est,
            dmrsIdx=dmrsIdx,
            ue_layer_slices=ue_layer_slices,
            noiseVar=noiseVar,
            nPrb=nPrb,
            ue_params=ue_params,
            np=np,
            nLayer=nLayer,
            nAnt=nAnt,
            cfo_est=cfo_est,
            fo_buffers=fo_buffers,
        )
    else:
        fo_buffers = np.asarray(
            [
                complex(getattr(params, "foCompensationBuffer", 1.0))
                for params in ue_params
            ],
            dtype=np.complex128,
        )

    if int(getattr(PuschParams, "enableToEstimation", 0)):
        accum = _pusch_timing_dmrs_correlations(
            AdditionalPosition=AdditionalPosition,
            nPrb=nPrb,
            startPrb=startPrb,
            H_est=H_est,
            np=np,
            nLayer=nLayer,
            nAnt=nAnt,
        )
        to_est = -1 / 2 / np.pi * np.angle(accum)
        if int(getattr(PuschParams, "subslot_proc_option", 0)) == 0:
            to_est = np.repeat(
                np.mean(to_est, axis=0, keepdims=True),
                int(AdditionalPosition) + 1,
                axis=0,
            )
        else:
            tmp_to_est = to_est.copy()
            for ii_dmrs in range(int(AdditionalPosition) + 1):
                to_est[ii_dmrs, :] = np.mean(tmp_to_est[: ii_dmrs + 1, :], axis=0)
        to_est_microsec = to_est / float(PuschParams.delta_f) * 1e6

    for layer_slice in ue_layer_slices:
        cfo_mean = np.mean(cfo_est[:, layer_slice], axis=1, keepdims=True)
        cfo_est[:, layer_slice] = cfo_mean
        cfo_est_Hz[:, layer_slice] = (
            cfo_mean * (float(PuschParams.delta_f) / 15e3) / (71.35e-6)
        )
        to_mean = np.mean(to_est[:, layer_slice], axis=1, keepdims=True)
        to_est[:, layer_slice] = to_mean
        to_est_microsec[:, layer_slice] = to_mean / float(PuschParams.delta_f) * 1e6

    dmrs0 = int(np.asarray(symIdx_dmrs).reshape(-1)[0])
    cfo_rot = np.exp(
        -1j
        * 2
        * np.pi
        * cfo_est[:, :, None]
        * (np.arange(1, 15, dtype=np.float64) - dmrs0).reshape(1, 1, -1)
    ).transpose(2, 0, 1)
    return (
        cfo_est_Hz.astype(np.float32),
        cfo_est.astype(np.float32),
        cfo_rot.astype(np.complex64),
        to_est.astype(np.float32),
        to_est_microsec.astype(np.float32),
        fo_buffers,
    )


def _allocated_sc_indices(PuschParams):
    """Return zero-based subcarrier indices for a one-based PUSCH PRB start."""

    np = _import_numpy()
    start_sc = (int(PuschParams.startPrb) - 1) * 12
    n_sc = int(PuschParams.nPrb) * 12
    return np.arange(start_sc, start_sc + n_sc)


def _measurement_vectors_for_rxdata(
    H_est, noiseVar, noiseVar_perDmrs, PuschParams, AdditionalPosition, nPrb, nAnt, nl
):
    np = _import_numpy()
    layerIdx = np.arange(int(nl))
    scIdxs = _allocated_sc_indices(PuschParams)
    rsrp = np.zeros((int(AdditionalPosition) + 1, 1), dtype=np.float64)
    for posDmrs in range(int(AdditionalPosition) + 1):
        tmp_rsrp = 0.0
        H_pos = np.asarray(H_est[posDmrs])
        for ii in range(int(nAnt)):
            for jj in scIdxs:
                for ll in layerIdx:
                    tmp_rsrp = tmp_rsrp + np.abs(H_pos[ii, ll, jj]) ** 2
        rsrp[posDmrs, 0] = tmp_rsrp / (int(nPrb) * 12 * int(nAnt))

    noise_var = np.asarray(noiseVar, dtype=np.float64)
    del noiseVar_perDmrs
    with np.errstate(divide="ignore"):
        noiseVardB = 10 * np.log10(np.mean(noise_var, axis=1)) + 0.5

    if int(getattr(PuschParams, "subslot_proc_option", 0)) == 0:
        rsrp = np.repeat(
            np.mean(rsrp, axis=0, keepdims=True), int(AdditionalPosition) + 1, axis=0
        )
    else:
        tmp_rsrp = rsrp.copy()
        for idx_dmrsAddPos in range(int(AdditionalPosition) + 1):
            rsrp[idx_dmrsAddPos, :] = np.mean(tmp_rsrp[: idx_dmrsAddPos + 1, :], axis=0)

    with np.errstate(divide="ignore"):
        rsrpdB = 10 * np.log10(rsrp)
    sinrdB = rsrpdB - noiseVardB.reshape(-1, 1)
    # MATLAB retains these measurements as doubles until the TV writer casts
    # the stored PDU fields to single.  FAPI integer quantization therefore
    # must consume the double values, especially near a half-step boundary.
    rsrpdB_ehq = np.asarray([rsrpdB.reshape(-1, order="F")[0]], dtype=np.float64)
    sinrdB_ehq = np.asarray([sinrdB.reshape(-1, order="F")[0]], dtype=np.float64)
    return (
        rsrpdB.reshape(-1),
        rsrpdB_ehq,
        sinrdB.reshape(-1),
        sinrdB_ehq,
        noiseVardB.reshape(-1),
    )


def _measurement_vectors_for_rxdata_torch(
    H_est, noiseVar, noiseVar_perDmrs, PuschParams, AdditionalPosition, nPrb, nAnt, nl
):
    """Tensor-resident early-HARQ RSRP/SINR measurements."""
    del noiseVar_perDmrs
    device = H_est[0].device
    real_dtype = H_est[0].real.dtype
    sc_indices = torch.as_tensor(
        _allocated_sc_indices(PuschParams), dtype=torch.long, device=device
    )
    values = []
    for pos_dmrs in range(int(AdditionalPosition) + 1):
        channel = H_est[pos_dmrs][: int(nAnt), : int(nl), :]
        values.append(
            torch.sum(torch.abs(channel.index_select(2, sc_indices)) ** 2)
            / (int(nPrb) * 12 * int(nAnt))
        )
    rsrp = torch.stack(values).reshape(-1, 1)
    noise = torch.as_tensor(noiseVar, dtype=real_dtype, device=device)
    noise_db = 10 * torch.log10(torch.mean(noise, dim=1)) + 0.5
    count = int(AdditionalPosition) + 1
    if int(getattr(PuschParams, "subslot_proc_option", 0)) == 0:
        rsrp = torch.mean(rsrp, dim=0, keepdim=True).repeat(count, 1)
    else:
        rsrp = torch.cumsum(rsrp, dim=0) / torch.arange(
            1, count + 1, dtype=real_dtype, device=device
        ).reshape(-1, 1)
    rsrp_db = 10 * torch.log10(rsrp)
    sinr_db = rsrp_db - noise_db.reshape(-1, 1)
    return (
        rsrp_db.reshape(-1),
        rsrp_db.reshape(-1)[:1].to(torch.float64),
        sinr_db.reshape(-1),
        sinr_db.reshape(-1)[:1].to(torch.float64),
        noise_db.reshape(-1),
    )


def _post_eq_measurements(Ree, PuschParams):
    np = _import_numpy()
    idx_re = _allocated_sc_indices(PuschParams)
    ree = np.asarray(Ree)
    if ree.ndim == 2:
        alloc_ree = ree[:, idx_re].reshape(ree.shape[0], len(idx_re), 1)
    elif ree.ndim == 3:
        alloc_ree = ree[:, idx_re, :]
    else:
        alloc_ree = ree.reshape(ree.shape[0], -1, 1)
    inv_ree_mean = np.real(np.mean(1 / alloc_ree, axis=(0, 1)))
    inv_ree_mean = np.maximum(inv_ree_mean, 1e-20)
    post_eq_noise = -10 * np.log10(inv_ree_mean)
    post_eq_sinr = -post_eq_noise
    return post_eq_noise.astype(np.float32).reshape(-1), post_eq_sinr.astype(
        np.float32
    ).reshape(-1)


def _post_eq_measurements_torch(Ree, PuschParams):
    """Tensor-resident post-equalization measurements for compact results."""

    indices = torch.as_tensor(
        _allocated_sc_indices(PuschParams), dtype=torch.long, device=Ree.device
    )
    if Ree.ndim == 2:
        allocated = Ree.index_select(1, indices).reshape(Ree.shape[0], -1, 1)
    elif Ree.ndim == 3:
        allocated = Ree.index_select(1, indices)
    else:
        allocated = Ree.reshape(Ree.shape[0], -1, 1)
    inverse_mean = torch.real(torch.mean(1 / allocated, dim=(0, 1)))
    inverse_mean = torch.clamp(inverse_mean, min=1e-20)
    post_eq_noise = -10 * torch.log10(inverse_mean)
    return post_eq_noise.to(torch.float32).reshape(-1), (-post_eq_noise).to(
        torch.float32
    ).reshape(-1)


def _estimate_noise_covariance(
    Xtf,
    r_dmrs,
    H_est,
    PuschParams,
    puschTable,
    dmrsIdx,
    symIdx_dmrs,
    nl,
    portIdx,
    AdditionalPosition,
):
    np = _import_numpy()
    nRxAnt = Xtf.shape[2]
    nPrb = int(PuschParams.nPrb)
    startPrb = int(PuschParams.startPrb)
    numDmrsSym = len(symIdx_dmrs)
    XtfDmrs = embed_dmrs_UL(
        Xtf=np.zeros_like(Xtf),
        r_dmrs=r_dmrs,
        nl=nl,
        portIdx=portIdx,
        n_scid=PuschParams.n_scid,
        symIdx_dmrs=symIdx_dmrs,
        Nt_dmrs=PuschParams.Nt_dmrs,
        energy=PuschParams.energy,
        nPrb=nPrb,
        startPrb=startPrb,
        pdschTable=puschTable,
        enableTfPrcd=PuschParams.enableTfPrcd,
        enablePrcdBf=0,
        PM_W=[],
        scrSeq=[],
    )
    H_est_save = np.stack(H_est, axis=-1)
    idx_re = np.arange((startPrb - 1) * 12, (startPrb + nPrb - 1) * 12)
    r_tilde = np.zeros((nPrb * 12, numDmrsSym, nRxAnt), dtype=np.complex128)
    denormalization_factor = (
        np.sqrt(nl)
        if getattr(puschTable.SimCtrl, "normalize_pusch_tx_power_over_layers", 0)
        else 1.0
    )
    for iant in range(nRxAnt):
        _subtract_pusch_dmrs_channel_prediction(
            Xtf=Xtf,
            symIdx_dmrs=symIdx_dmrs,
            nl=nl,
            AdditionalPosition=AdditionalPosition,
            r_tilde=r_tilde,
            iant=iant,
            np=np,
            idx_re=idx_re,
            numDmrsSym=numDmrsSym,
            denormalization_factor=denormalization_factor,
            XtfDmrs=XtfDmrs,
            H_est_save=H_est_save,
        )

    nCov = np.zeros((nRxAnt, nRxAnt, nPrb, AdditionalPosition + 1), dtype=np.complex128)
    tmp_noiseVar = np.zeros((nPrb, AdditionalPosition + 1), dtype=np.float64)
    num_samples_nCov = np.zeros((nPrb, AdditionalPosition + 1), dtype=np.float64)
    for prb in range(nPrb):
        _estimate_pusch_prb_noise_covariance(
            AdditionalPosition=AdditionalPosition,
            PuschParams=PuschParams,
            dmrsIdx=dmrsIdx,
            np=np,
            nRxAnt=nRxAnt,
            r_tilde=r_tilde,
            prb=prb,
            num_samples_nCov=num_samples_nCov,
            nCov=nCov,
            tmp_noiseVar=tmp_noiseVar,
        )
    subslot_option = int(getattr(puschTable.SimCtrl, "subslot_proc_option", 0))
    noiseVar_perDmrs = np.mean(tmp_noiseVar, axis=0, keepdims=False).reshape(
        AdditionalPosition + 1, 1
    )
    noiseVar_fullSlotAvg = np.full(
        (AdditionalPosition + 1, 1), np.mean(tmp_noiseVar), dtype=np.float64
    )
    noiseVar_subSlot = np.cumsum(noiseVar_perDmrs, axis=0) / np.arange(
        1, AdditionalPosition + 2
    ).reshape(-1, 1)
    noiseVar = noiseVar_fullSlotAvg if subslot_option == 0 else noiseVar_subSlot

    if int(getattr(PuschParams, "enable_avg_nCov_prbs_fd", 0)):
        _average_pusch_noise_covariance_prbs(
            PuschParams=PuschParams,
            AdditionalPosition=AdditionalPosition,
            np=np,
            tmp_noiseVar=tmp_noiseVar,
            subslot_option=subslot_option,
            nCov=nCov,
            nPrb=nPrb,
            num_samples_nCov=num_samples_nCov,
        )

    _apply_pusch_noise_covariance_shrinkage(
        PuschParams=PuschParams,
        AdditionalPosition=AdditionalPosition,
        nPrb=nPrb,
        subslot_option=subslot_option,
        np=np,
        nCov=nCov,
        num_samples_nCov=num_samples_nCov,
    )
    return nCov, noiseVar, noiseVar_perDmrs


def _nCov_shrinkage(Rtmp, T, nCov_shrinkage_method):
    np = _import_numpy()
    nAnt = Rtmp.shape[0]
    tr_r2 = np.trace(Rtmp @ Rtmp)
    tr_r = np.trace(Rtmp)
    denom = tr_r2 - (tr_r**2) / nAnt
    if np.abs(denom) == 0 or T <= 0:
        rho_adaptive = 1.0
    elif nCov_shrinkage_method == 0:
        rho_adaptive = np.real((((T - 2) / T) * tr_r2 + tr_r**2) / ((T + 2) * denom))
    else:
        rho_adaptive = np.real(
            ((1 - 2 / nAnt) * tr_r2 + tr_r**2) / ((T + 1 - 2 / nAnt) * denom)
        )
    rho_adaptive = min(float(rho_adaptive), 1.0)
    return (1 - rho_adaptive) * Rtmp + rho_adaptive * np.real(tr_r) / nAnt * np.eye(
        nAnt, dtype=np.complex128
    )


def _import_numpy():
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run native PUSCH detection") from exc
    return np
