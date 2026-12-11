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

"""Line-by-line translation seed for ``nr_matlab/pxsch/pusch_ChEst_LS_delayEst_MMSE.m``."""

from __future__ import annotations

from copy import copy
from typing import Any

from aerial_lls.interop.matlab.structure import MatlabStruct as _MatlabStruct
from aerial_lls.interop.matlab.structure import struct


def _filter_mmse_receive_antennas(
    estimate: Any,
    ls_estimate: Any,
    shift_sequence: Any,
    unshift_sequence: Any,
    parameters: _MatlabStruct,
    receive_antennas: int,
) -> None:
    """Apply the selected MMSE window to each receive antenna in order."""
    for antenna_index in range(receive_antennas):
        estimate[:, :, antenna_index] = _apply_ChEst_MMSE_filter_kernel(
            H_est=estimate[:, :, antenna_index],
            H_LS_est=ls_estimate[:, :, antenna_index],
            shiftSeq=shift_sequence,
            unShiftSeq=unshift_sequence,
            ChEst_par=parameters,
        )


def _derive_normalized_pusch_delay_statistics(
    numpy: Any,
    zero_lag_moment: Any,
    one_lag_moment: Any,
    layers: int,
    additional_positions: int,
) -> tuple[Any, Any]:
    """Derive normalized delay mean and spread from the LS channel moments."""
    delay_mean = numpy.zeros((additional_positions + 1,), dtype=numpy.float64)
    delay_spread = numpy.zeros((additional_positions + 1,), dtype=numpy.float64)
    dmrs_sample_spacing = 2 if layers == 1 else 4
    for dmrs_index in range(additional_positions + 1):
        delay_mean[dmrs_index] = (
            -numpy.angle(one_lag_moment[dmrs_index])
            / 2
            / numpy.pi
            / dmrs_sample_spacing
        )
        delay_spread[dmrs_index] = (
            numpy.sqrt(
                max(
                    0.0,
                    2
                    * (
                        1
                        - numpy.abs(one_lag_moment[dmrs_index])
                        / numpy.real(zero_lag_moment[dmrs_index])
                    ),
                )
            )
            / 2
            / numpy.pi
            / dmrs_sample_spacing
        )
    return (delay_mean, delay_spread)


def _quantize_pusch_delay_spread(
    numpy: Any,
    algorithm: Any,
    additional_positions: int,
    delay_spread_microseconds: Any,
) -> None:
    """Quantize delay spread with the authored level order and upper bound."""
    if getattr(algorithm, "ChEst_enable_quantize_delay_spread_est", 0):
        quantization_levels_microseconds = (
            numpy.asarray(
                getattr(algorithm, "ChEst_quantize_levels_delay_spread_est"),
                dtype=float,
            )
            * 1000000.0
        )
        for dmrs_index in range(additional_positions + 1):
            upper_levels = quantization_levels_microseconds[
                quantization_levels_microseconds
                >= delay_spread_microseconds[dmrs_index]
            ]
            if upper_levels.size:
                delay_spread_microseconds[dmrs_index] = upper_levels[0]
            elif quantization_levels_microseconds.size:
                delay_spread_microseconds[dmrs_index] = numpy.max(
                    quantization_levels_microseconds
                )


def _accumulate_pusch_ls_channel_moments(
    numpy: Any, layers: int, dmrs_subcarrier_count: int, ls_samples: Any
) -> tuple[Any, Any]:
    """Accumulate LS channel moments in their original scalar iteration order."""
    zero_lag_moment = 0
    one_lag_moment = 0
    if layers == 1:
        valid_sample_count = dmrs_subcarrier_count
        moment_samples = ls_samples
    else:
        valid_sample_count = dmrs_subcarrier_count // 2
        moment_samples = 0.5 * (ls_samples[0::2, :] + ls_samples[1::2, :])
    for layer_index in range(layers):
        for sample_index in range(valid_sample_count):
            zero_lag_moment = (
                zero_lag_moment
                + numpy.conj(moment_samples[sample_index, layer_index])
                * moment_samples[sample_index, layer_index]
            )
            if sample_index < valid_sample_count - 1:
                one_lag_moment = (
                    one_lag_moment
                    + numpy.conj(moment_samples[sample_index, layer_index])
                    * moment_samples[sample_index + 1, layer_index]
                )
    return (zero_lag_moment, one_lag_moment)


def pusch_ChEst_LS_delayEst_MMSE(
    Xtf: Any,
    puschTable: Any,
    slotNumber: int,
    Nf: int,
    Nt: int,
    N_dmrs_id: int,
    nl: int,
    portIdx: Any,
    vec_scid: Any,
    dmrsIdx: Any,
    Nt_dmrs: int,
    nPrb: int,
    startPrb: int,
    delta_f: float,
    maxLength: int,
    numDmrsCdmGrpsNoData: int,
    enableTfPrcd: bool,
    N_slot_frame: int,
    N_symb_slot: int,
    puschIdentity: int,
    groupOrSequenceHopping: int,
    AdditionalPosition: int,
    carrier: Any,
    prgSize: int,
    enable_prg_chest: int,
    r_dmrs: Any,
):
    np = _import_numpy()
    # MATLAB passes structs by value: per-DMRS filter updates are local to
    # this estimator and must not overwrite the gNB's serialized base table.
    puschTable = copy(puschTable)
    del (
        slotNumber,
        Nt,
        N_dmrs_id,
        Nt_dmrs,
        N_slot_frame,
        N_symb_slot,
        puschIdentity,
        groupOrSequenceHopping,
    )
    del enableTfPrcd
    if enable_prg_chest == 1 and prgSize > 4:
        raise NotImplementedError(
            "Per-PRG channel estimation supports PRG size 1, 2, 3, or 4 only"
        )

    Xtf = np.asarray(Xtf, dtype=np.complex128)
    r_dmrs = np.asarray(r_dmrs, dtype=np.complex128)
    nRxAnt = Xtf.shape[2]

    H_LS_est = [
        np.zeros((Xtf.shape[0], nl, nRxAnt), dtype=np.complex128)
        for _ in range(AdditionalPosition + 1)
    ]
    H_est = [
        np.zeros((nRxAnt, nl, Xtf.shape[0]), dtype=np.complex128)
        for _ in range(AdditionalPosition + 1)
    ]
    tmp_R0 = np.zeros((AdditionalPosition + 1,), dtype=np.complex128)
    tmp_R1 = np.zeros((AdditionalPosition + 1,), dtype=np.complex128)

    if enable_prg_chest == 1:
        numPRGs_this_ueg = int(np.ceil(nPrb / prgSize))
        numResidual_RPBs = nPrb % prgSize
        numPRBs_per_PRG = [prgSize] * (nPrb // prgSize)
        if numResidual_RPBs:
            numPRBs_per_PRG.append(numResidual_RPBs)
    else:
        numPRGs_this_ueg = 1
        numPRBs_per_PRG = [nPrb]

    for posDmrs in range(AdditionalPosition + 1):
        for idx_PRG in range(numPRGs_this_ueg):
            nPrb_this_PRG = numPRBs_per_PRG[idx_PRG]
            startPrb_this_PRG = startPrb + sum(numPRBs_per_PRG[:idx_PRG])
            idx_REs_this_PRG = _prg_re_indices(startPrb, numPRBs_per_PRG, idx_PRG)
            tmp_H_LS_est, tmp_tmp_R0, tmp_tmp_R1 = _apply_ChEst_LS_main(
                Y=Xtf,
                nl=nl,
                portIdx=portIdx,
                n_scid=vec_scid,
                symIdx_dmrs=dmrsIdx[posDmrs],
                nPrb=nPrb_this_PRG,
                startPrb=startPrb_this_PRG,
                maxLength=maxLength,
                r_dmrs=r_dmrs,
            )
            H_LS_est[posDmrs][idx_REs_this_PRG, :, :] = tmp_H_LS_est[
                idx_REs_this_PRG, :, :
            ]
            tmp_R0[posDmrs] = tmp_R0[posDmrs] + tmp_tmp_R0
            tmp_R1[posDmrs] = tmp_R1[posDmrs] + tmp_tmp_R1

    tmp_R0 = tmp_R0 / numPRGs_this_ueg
    tmp_R1 = tmp_R1 / numPRGs_this_ueg

    R0 = np.mean(tmp_R0) * np.ones((AdditionalPosition + 1,), dtype=np.complex128)
    R1 = np.mean(tmp_R1) * np.ones((AdditionalPosition + 1,), dtype=np.complex128)

    delay_mean, delay_spread = _derive_normalized_pusch_delay_statistics(
        numpy=np,
        zero_lag_moment=R0,
        one_lag_moment=R1,
        layers=nl,
        additional_positions=AdditionalPosition,
    )

    delay_mean_microsec = delay_mean / delta_f * 1e6
    delay_spread_microsec = delay_spread / delta_f * 1e6

    SimCtrl = getattr(puschTable, "SimCtrl", struct())
    alg = getattr(SimCtrl, "alg", struct())
    _quantize_pusch_delay_spread(
        numpy=np,
        algorithm=alg,
        additional_positions=AdditionalPosition,
        delay_spread_microseconds=delay_spread_microsec,
    )

    for posDmrs in range(AdditionalPosition + 1):
        delay_mean_microsec_this_dmrs = delay_mean_microsec[posDmrs]
        if getattr(alg, "ChEst_enable_update_W", 0):
            delay_spread_microsec_this_dmrs = delay_spread_microsec[posDmrs]
            mmse_rect_pdp_len_microsec = np.sqrt(12) * delay_spread_microsec_this_dmrs
        else:
            mmse_rect_pdp_len_microsec = getattr(SimCtrl, "delaySpread", 2e-6) * 1e6
        tmp_table = derive_chest_mmse_coeff(
            carrier.mu,
            delay_mean_microsec_this_dmrs * 1e-6,
            mmse_rect_pdp_len_microsec * 1e-6,
        )
        _update_puschTable_ChEst(puschTable, tmp_table)
        for idx_PRG in range(numPRGs_this_ueg):
            nPrb_this_PRG = numPRBs_per_PRG[idx_PRG]
            startPrb_this_PRG = startPrb + sum(numPRBs_per_PRG[:idx_PRG])
            idx_REs_this_PRG = _prg_re_indices(startPrb, numPRBs_per_PRG, idx_PRG)
            tmp_H_est = _apply_ChEst_MMSE_filter_main(
                H_LS_est=H_LS_est[posDmrs],
                table=puschTable,
                nl=nl,
                portIdx=portIdx,
                n_scid=vec_scid,
                symIdx_dmrs=dmrsIdx[posDmrs],
                nPrb=nPrb_this_PRG,
                startPrb=startPrb_this_PRG,
                maxLength=maxLength,
                numDmrsCdmGrpsNoData=numDmrsCdmGrpsNoData,
            )
            H_est[posDmrs][:, :, idx_REs_this_PRG] = tmp_H_est[:, :, idx_REs_this_PRG]

    genTV = getattr(SimCtrl, "genTV", struct())
    if getattr(genTV, "enable_logging_dbg_pusch_chest", 0) == 1:
        dbg_chest = struct(
            H_LS_est=H_LS_est,
            R1=R1,
            delay_mean=delay_mean,
            shiftSeq=tmp_table.shiftSeq,
            shiftSeq4=tmp_table.shiftSeq4,
            unShiftSeq=tmp_table.unShiftSeq,
            unShiftSeq4=tmp_table.unShiftSeq4,
        )
    else:
        dbg_chest = []

    return H_est, delay_mean_microsec, delay_spread_microsec, dbg_chest


def derive_chest_mmse_coeff(mu: int, delay_mean: float, win_size: float = 1e-6):
    np = _import_numpy()
    df = 15e3 * 2**mu
    table = struct()
    # Attribute, data start, output subcarriers, DMRS subcarriers.
    geometries = (
        ("W_lower", 0, 48, 48),
        ("W_middle", 24, 48, 48),
        ("W_upper", 48, 48, 48),
        ("W4_lower", 0, 24, 24),
        ("W4_middle", 12, 24, 24),
        ("W4_upper", 24, 24, 24),
        ("W3", 0, 36, 18),
        ("W2", 0, 24, 12),
        ("W1", 0, 12, 6),
    )
    for name, data_start, nfc, nfc_dmrs in geometries:
        setattr(
            table,
            name,
            _derive_legacy_filter(
                data_start=data_start,
                Nfc=nfc,
                Nfc_dmrs=nfc_dmrs,
                dmrs_start=0,
                N0=1e-3,
                df=df,
                delaySpread=win_size,
            ),
        )

    f_dmrs = df * np.arange(0, 8 * 12, 2, dtype=np.float64)
    f_data = df * np.arange(-1, 8 * 12, dtype=np.float64)
    shiftSeq = np.exp(2 * np.pi * 1j * delay_mean * f_dmrs).astype(np.complex64)
    unShiftSeq = np.exp(-2 * np.pi * 1j * delay_mean * f_data).astype(np.complex64)
    table.shiftSeq = shiftSeq
    table.shiftSeq4 = shiftSeq[: 4 * 6]
    table.unShiftSeq = unShiftSeq
    table.unShiftSeq4 = unShiftSeq[: 12 * 4 + 1]
    return table


def _apply_ChEst_LS_main(
    Y, nl, portIdx, n_scid, symIdx_dmrs, nPrb, startPrb, maxLength, r_dmrs
):
    np = _import_numpy()
    portIdx = np.asarray(portIdx, dtype=np.uint8).reshape(-1) - 1
    L_BS = Y.shape[2]
    H_est = np.zeros((Y.shape[0], nl, L_BS), dtype=np.complex128)
    ChEstPar = _chest_par(
        nl=nl,
        portIdx=portIdx,
        n_scid=n_scid,
        symIdx_dmrs=symIdx_dmrs,
        maxLength=maxLength,
    )

    if nPrb <= 3:
        ChEstPar.nPrb_dmrs = nPrb
        ChEstPar.startPrb_dmrs = startPrb
        ChEstPar.nPrb_est = nPrb
        ChEstPar.startPrb_est = 1
        R0_acc = 0
        R1_acc = 0
        for bs in range(L_BS):
            H_est[:, :, bs], tmp_R0_acc, tmp_R1_acc = _apply_ChEst_LS_kernel(
                H_est=H_est[:, :, bs], Y=Y[:, :, bs], r_dmrs=r_dmrs, ChEst_par=ChEstPar
            )
            R0_acc = R0_acc + tmp_R0_acc
            R1_acc = R1_acc + tmp_R1_acc
        R0_avg = R0_acc / (6 * ChEstPar.nPrb_dmrs) / ChEstPar.nl / L_BS
        R1_avg = R1_acc / (6 * ChEstPar.nPrb_dmrs - 1) / ChEstPar.nl / L_BS
    else:
        num_std_cluster = nPrb // 4
        num_remaining_Prbs = nPrb % 4
        num_remaining_cluster = 1 if num_remaining_Prbs > 0 else 0
        R0_acc = 0
        R1_acc = 0
        for j in range(1, num_std_cluster + 1):
            ChEstPar.startPrb_dmrs = 4 * (j - 1) + startPrb
            ChEstPar.nPrb_dmrs = 4
            ChEstPar.startPrb_est = 1
            ChEstPar.nPrb_est = 4
            for bs in range(L_BS):
                H_est[:, :, bs], tmp_R0_acc, tmp_R1_acc = _apply_ChEst_LS_kernel(
                    H_est=H_est[:, :, bs],
                    Y=Y[:, :, bs],
                    r_dmrs=r_dmrs,
                    ChEst_par=ChEstPar,
                )
                R0_acc = R0_acc + tmp_R0_acc
                R1_acc = R1_acc + tmp_R1_acc
        if num_remaining_cluster:
            ChEstPar.startPrb_dmrs = 4 * num_std_cluster + startPrb
            ChEstPar.nPrb_dmrs = num_remaining_Prbs
            ChEstPar.startPrb_est = 1
            ChEstPar.nPrb_est = num_remaining_Prbs
            for bs in range(L_BS):
                H_est[:, :, bs], tmp_R0_acc, tmp_R1_acc = _apply_ChEst_LS_kernel(
                    H_est=H_est[:, :, bs],
                    Y=Y[:, :, bs],
                    r_dmrs=r_dmrs,
                    ChEst_par=ChEstPar,
                )
                R0_acc = R0_acc + tmp_R0_acc
                R1_acc = R1_acc + tmp_R1_acc
        num_LS_REs_per_PRB = 6 if ChEstPar.nl == 1 else 3
        R0_den = (
            num_LS_REs_per_PRB * 4 * num_std_cluster
            + num_LS_REs_per_PRB * num_remaining_Prbs * num_remaining_cluster
        )
        R1_den = (num_LS_REs_per_PRB * 4 - 1) * num_std_cluster + (
            num_LS_REs_per_PRB * num_remaining_Prbs - 1
        ) * num_remaining_cluster
        R0_avg = R0_acc / R0_den / ChEstPar.nl / L_BS
        R1_avg = R1_acc / R1_den / ChEstPar.nl / L_BS
    return H_est, R0_avg, R1_avg


def _apply_ChEst_MMSE_filter_main(
    H_LS_est,
    table,
    nl,
    portIdx,
    n_scid,
    symIdx_dmrs,
    nPrb,
    startPrb,
    maxLength,
    numDmrsCdmGrpsNoData,
):
    np = _import_numpy()
    del n_scid, symIdx_dmrs, maxLength
    portIdx = np.asarray(portIdx, dtype=np.uint8).reshape(-1) - 1
    L_BS = H_LS_est.shape[2]
    H_est = np.zeros((H_LS_est.shape[0], nl, L_BS), dtype=np.complex128)

    if (nPrb % 4 == 0) and (nPrb >= 8):
        W_lower = table.W_lower
        W_middle = table.W_middle
        W_upper = table.W_upper
        shiftSeq = table.shiftSeq
        unShiftSeq = table.unShiftSeq
    else:
        W_lower = table.W4_lower
        W_middle = table.W4_middle
        W_upper = table.W4_upper
        shiftSeq = table.shiftSeq4
        unShiftSeq = table.unShiftSeq4
    W3 = table.W3
    W2 = table.W2
    W1 = table.W1
    ChEstPar = _chest_par(
        nl=nl, portIdx=portIdx, n_scid=0, symIdx_dmrs=[1], maxLength=1
    )

    if nPrb <= 3:
        ChEstPar.W = [None, W1, W2, W3][nPrb]
        ChEstPar.nPrb_dmrs = nPrb
        ChEstPar.startPrb_dmrs = startPrb
        ChEstPar.nPrb_est = nPrb
        ChEstPar.startPrb_est = 1
        _filter_mmse_receive_antennas(
            estimate=H_est,
            ls_estimate=H_LS_est,
            shift_sequence=shiftSeq,
            unshift_sequence=unShiftSeq,
            parameters=ChEstPar,
            receive_antennas=L_BS,
        )
    elif (nPrb % 4 == 0) and (nPrb >= 8):
        ChEstPar.W = W_lower
        ChEstPar.nPrb_dmrs = 8
        ChEstPar.startPrb_dmrs = startPrb
        ChEstPar.nPrb_est = 4
        ChEstPar.startPrb_est = 1
        _filter_mmse_receive_antennas(
            estimate=H_est,
            ls_estimate=H_LS_est,
            shift_sequence=shiftSeq,
            unshift_sequence=unShiftSeq,
            parameters=ChEstPar,
            receive_antennas=L_BS,
        )
        num_middle_cluster = (nPrb - 8) // 4
        for i in range(1, num_middle_cluster + 1):
            ChEstPar.W = W_middle
            ChEstPar.nPrb_dmrs = 8
            ChEstPar.startPrb_dmrs = startPrb + i * 4 - 2
            ChEstPar.nPrb_est = 4
            ChEstPar.startPrb_est = 3
            _filter_mmse_receive_antennas(
                estimate=H_est,
                ls_estimate=H_LS_est,
                shift_sequence=shiftSeq,
                unshift_sequence=unShiftSeq,
                parameters=ChEstPar,
                receive_antennas=L_BS,
            )
        ChEstPar.W = W_upper
        ChEstPar.nPrb_dmrs = 8
        ChEstPar.startPrb_dmrs = startPrb + nPrb - 8
        ChEstPar.nPrb_est = 4
        ChEstPar.startPrb_est = 5
        _filter_mmse_receive_antennas(
            estimate=H_est,
            ls_estimate=H_LS_est,
            shift_sequence=shiftSeq,
            unshift_sequence=unShiftSeq,
            parameters=ChEstPar,
            receive_antennas=L_BS,
        )
    else:
        remainder_flag = 1 if (nPrb - 4) % 2 == 1 else 0
        num_std_cluster = (nPrb - 3) // 2 if remainder_flag else (nPrb - 4) // 2

        ChEstPar.W = W_lower
        ChEstPar.startPrb_dmrs = startPrb
        ChEstPar.nPrb_dmrs = 4
        ChEstPar.startPrb_est = 1
        ChEstPar.nPrb_est = 2
        ChEstPar.remainderFlag = 0
        _filter_mmse_receive_antennas(
            estimate=H_est,
            ls_estimate=H_LS_est,
            shift_sequence=shiftSeq,
            unshift_sequence=unShiftSeq,
            parameters=ChEstPar,
            receive_antennas=L_BS,
        )

        for j in range(1, num_std_cluster + 1):
            ChEstPar.W = W_middle
            ChEstPar.startPrb_dmrs = 2 * (j - 1) + 1 + startPrb
            ChEstPar.nPrb_dmrs = 4
            ChEstPar.startPrb_est = 2
            ChEstPar.nPrb_est = 2
            ChEstPar.remainderFlag = 0
            _filter_mmse_receive_antennas(
                estimate=H_est,
                ls_estimate=H_LS_est,
                shift_sequence=shiftSeq,
                unshift_sequence=unShiftSeq,
                parameters=ChEstPar,
                receive_antennas=L_BS,
            )

        ChEstPar.W = W_upper
        ChEstPar.startPrb_dmrs = startPrb + nPrb - 4
        ChEstPar.nPrb_dmrs = 4
        if remainder_flag == 0:
            ChEstPar.startPrb_est = 3
            ChEstPar.nPrb_est = 2
            ChEstPar.remainderFlag = 0
        else:
            ChEstPar.startPrb_est = 4
            ChEstPar.nPrb_est = 1
            ChEstPar.remainderFlag = 1
        _filter_mmse_receive_antennas(
            estimate=H_est,
            ls_estimate=H_LS_est,
            shift_sequence=shiftSeq,
            unshift_sequence=unShiftSeq,
            parameters=ChEstPar,
            receive_antennas=L_BS,
        )

    H_est = np.transpose(H_est, (2, 1, 0))
    if numDmrsCdmGrpsNoData == 1:
        H_est = H_est * np.sqrt(2)
    return H_est


def _apply_ChEst_LS_kernel(H_est, Y, r_dmrs, ChEst_par):
    np = _import_numpy()
    nl = ChEst_par.nl
    fOCC_cfg = ChEst_par.fOCC_cfg
    tOCC_cfg = ChEst_par.tOCC_cfg
    grid_cfg = ChEst_par.grid_cfg
    maxLength = ChEst_par.maxLength
    symIdx_dmrs = ChEst_par.symIdx_dmrs
    nGrids = ChEst_par.nGrids
    gridIdx = ChEst_par.gridIdx
    n_scid = ChEst_par.n_scid
    startPrb_dmrs = ChEst_par.startPrb_dmrs
    nPrb_dmrs = ChEst_par.nPrb_dmrs

    Nf_dmrs = nPrb_dmrs * 6
    global_dmrs_idx = 12 * (startPrb_dmrs - 1) + 2 * np.arange(Nf_dmrs)
    global_est_idx = global_dmrs_idx
    global_scram_idx = 6 * (startPrb_dmrs - 1) + np.arange(Nf_dmrs)
    fOCC = np.ones((Nf_dmrs,), dtype=np.float64)
    fOCC[1::2] = -1

    sym0 = [int(sym) - 1 for sym in symIdx_dmrs[:maxLength]]
    Y_local = np.zeros((Nf_dmrs, maxLength, nGrids), dtype=np.complex128)
    for i in range(nGrids):
        Y_local[:, :, i] = Y[np.ix_(global_dmrs_idx + gridIdx[i], sym0)]

    for i in range(nGrids):
        scid = int(n_scid[min(i, len(n_scid) - 1)])
        if r_dmrs.ndim == 2:
            dmrs_seq = r_dmrs[np.ix_(global_scram_idx, sym0)]
        else:
            dmrs_seq = r_dmrs[np.ix_(global_scram_idx, sym0, [scid])][:, :, 0]
        Y_local[:, :, i] = np.conj(dmrs_seq) * Y_local[:, :, i]

    Y_local2 = np.zeros((Nf_dmrs, nl), dtype=np.complex128)
    for i in range(nl):
        grid = grid_cfg[i] % nGrids
        if maxLength == 1:
            Y_local2[:, i] = Y_local[:, 0, grid]
        elif tOCC_cfg[i] == 0:
            Y_local2[:, i] = (Y_local[:, 0, grid] + Y_local[:, 1, grid]) / 2
        else:
            Y_local2[:, i] = (Y_local[:, 0, grid] - Y_local[:, 1, grid]) / 2
        if fOCC_cfg[i] == 1:
            Y_local2[:, i] = fOCC * Y_local2[:, i]

    for i in range(nl):
        H_est[global_est_idx, i] = Y_local2[:, i]

    R0_acc, R1_acc = _accumulate_pusch_ls_channel_moments(
        numpy=np, layers=nl, dmrs_subcarrier_count=Nf_dmrs, ls_samples=Y_local2
    )
    return H_est, R0_acc, R1_acc


def _apply_ChEst_MMSE_filter_kernel(H_est, H_LS_est, shiftSeq, unShiftSeq, ChEst_par):
    np = _import_numpy()
    nl = ChEst_par.nl
    grid_cfg = ChEst_par.grid_cfg
    W = ChEst_par.W
    remainderFlag = ChEst_par.remainderFlag
    startPrb_dmrs = ChEst_par.startPrb_dmrs
    nPrb_dmrs = ChEst_par.nPrb_dmrs
    startPrb_est = ChEst_par.startPrb_est
    nPrb_est = ChEst_par.nPrb_est

    Nf_dmrs = nPrb_dmrs * 6
    global_dmrs_idx = 12 * (startPrb_dmrs - 1) + 2 * np.arange(Nf_dmrs)
    global_est_idx = np.arange(
        12 * (startPrb_dmrs + startPrb_est - 2),
        12 * (startPrb_dmrs + startPrb_est + nPrb_est - 2),
    )
    local_data_idx = np.arange(
        12 * (startPrb_est - 1), 12 * (startPrb_est + nPrb_est - 1) + 1
    )

    for idx_layer in range(nl):
        tmp_H_LS_rot = H_LS_est[global_dmrs_idx, idx_layer] * shiftSeq[:Nf_dmrs]
        H_est_local = W @ tmp_H_LS_rot
        if remainderFlag == 1:
            H_est_local = H_est_local[12:]
        H_est_local = H_est_local * unShiftSeq[local_data_idx]
        if grid_cfg[idx_layer] == 0:
            H_est[global_est_idx, idx_layer] = H_est_local[1:]
        else:
            H_est[global_est_idx, idx_layer] = H_est_local[:-1]
    return H_est


def _derive_legacy_filter(data_start, Nfc, Nfc_dmrs, dmrs_start, N0, df, delaySpread):
    np = _import_numpy()
    channelEnergy = 1
    dmrsEnergy = 2
    f = df * np.arange(data_start, data_start + Nfc + 1, dtype=np.float64)
    f_dmrs = df * (
        2 * np.arange(dmrs_start, dmrs_start + Nfc_dmrs, dtype=np.float64) + 1
    )
    fOCC = np.ones((Nfc_dmrs, 1), dtype=np.float64)
    fOCC[1::2, 0] = -1
    F1, F2 = np.meshgrid(f_dmrs, f_dmrs)
    RYY = _sinc_tbf(delaySpread * (F1 - F2))
    RYY = (fOCC @ fOCC.T + np.ones((Nfc_dmrs, Nfc_dmrs))) * RYY
    RYY = dmrsEnergy * channelEnergy * RYY
    RYY = RYY + N0 * np.eye(Nfc_dmrs)
    F1, F2 = np.meshgrid(f_dmrs, f)
    RXY = _sinc_tbf(delaySpread * (F1 - F2))
    RXY = np.sqrt(dmrsEnergy) * channelEnergy * RXY
    return RXY @ np.linalg.pinv(RYY)


def _chest_par(nl, portIdx, n_scid, symIdx_dmrs, maxLength):
    np = _import_numpy()
    ChEstPar = struct()
    ChEstPar.fOCC_cfg = np.zeros((nl,), dtype=np.uint8)
    ChEstPar.tOCC_cfg = np.zeros((nl,), dtype=np.uint8)
    ChEstPar.grid_cfg = np.zeros((nl,), dtype=np.uint8)
    for layerIdx in range(nl):
        ChEstPar.fOCC_cfg[layerIdx] = portIdx[layerIdx] & 1
        ChEstPar.grid_cfg[layerIdx] = (portIdx[layerIdx] & 2) >> 1
        ChEstPar.tOCC_cfg[layerIdx] = (portIdx[layerIdx] & 4) >> 2
    ChEstPar.gridIdx = np.unique(ChEstPar.grid_cfg)
    ChEstPar.nGrids = len(ChEstPar.gridIdx)
    ChEstPar.maxLength = maxLength
    ChEstPar.symIdx_dmrs = list(symIdx_dmrs)
    ChEstPar.nl = nl
    ChEstPar.portIdx = portIdx
    ChEstPar.n_scid = _as_list(n_scid)
    ChEstPar.remainderFlag = 0
    return ChEstPar


def _update_puschTable_ChEst(puschTable, table) -> None:
    for name in (
        "W_lower",
        "W_middle",
        "W_upper",
        "W4_upper",
        "W4_middle",
        "W4_lower",
        "W3",
        "W2",
        "W1",
        "shiftSeq",
        "shiftSeq4",
        "unShiftSeq",
        "unShiftSeq4",
    ):
        setattr(puschTable, name, getattr(table, name))


def _prg_re_indices(startPrb, numPRBs_per_PRG, idx_PRG):
    np = _import_numpy()
    first = 12 * (startPrb - 1) + 12 * sum(numPRBs_per_PRG[:idx_PRG])
    last = 12 * (startPrb - 1) + 12 * sum(numPRBs_per_PRG[: idx_PRG + 1])
    return np.arange(first, last)


def _sinc_tbf(X):
    np = _import_numpy()
    X = np.asarray(X)
    Y = np.zeros(X.shape, dtype=np.float64)
    I1 = X != 0
    Y[I1] = np.sin(np.pi * X[I1]) / (np.pi * X[I1])
    Y[~I1] = 1
    return Y


def _as_list(value):
    np = _import_numpy()
    if np.isscalar(value):
        return [int(value)]
    arr = np.asarray(value).reshape(-1)
    return [int(item) for item in arr]


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Install numpy to run native PUSCH channel estimation"
        ) from exc
    return np
