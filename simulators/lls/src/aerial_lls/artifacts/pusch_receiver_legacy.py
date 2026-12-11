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

"""Post-commit renderer for the RUNSIM/PDSCH-PUSCH receiver schema."""

from __future__ import annotations

import math as math
from dataclasses import dataclass as _dataclass
from pathlib import Path as Path

import numpy as np
import torch

from aerial_lls.artifacts.channel_estimation_coefficients import _write_pusch_rkhs
from aerial_lls.artifacts.serialization.hdf5_write_nv import (
    compound_scalar,
    create_h5_file,
    hdf5_write_nv,
    uint8_convert,
)
from aerial_lls.artifacts.serialization.save_carrier_chan_pars import (
    saveCarrierChanPars,
)
from aerial_lls.common.varray.Varray import Varray as Varray
from aerial_lls.fronthaul.fp16 import fp16nv
from aerial_lls.fronthaul.oranCompress import oranCompress as oranCompress
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.pusch.pusch_ChEst_LS_delayEst_MMSE import derive_chest_mmse_coeff
from aerial_lls.rf.measurements import measureRssi


def _tensor_to_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def saveTV_polar_debug(nPolUciSegs, polarBuffers, TVname, SimCtrl) -> None:
    """Write the MATLAB polar-debug HDF5 schema."""
    from pathlib import Path

    np = _import_numpy()
    target = Path("GPU_test_input") / f"{TVname}_uciPolarDebug.h5"
    parameters = []
    for buffer in polarBuffers[: int(nPolUciSegs)]:
        source = buffer.polarUciSegPrms
        parameters.append(
            struct(
                nCbs=np.uint8(source.nCbs),
                K_cw=np.uint16(source.K_cw),
                E_cw=np.uint32(source.E_cw),
                zeroInsertFlag=np.uint8(source.zeroInsertFlag),
                n_cw=np.uint8(source.n_cw),
                N_cw=np.uint16(source.N_cw),
                E_seg=np.uint32(source.E_seg),
                nCrcBits=np.uint8(source.nCrcBits),
            )
        )
    crc_flags, codeword_count = [], 0
    with create_h5_file(target) as handle:
        hdf5_write_nv(handle, "polarUciSegPrms", parameters)
        for segment, buffer in enumerate(polarBuffers[: int(nPolUciSegs)]):
            hdf5_write_nv(
                handle,
                f"cwTreeTypes{segment}",
                np.asarray(buffer.cwTreeTypes, dtype=np.uint8),
            )
            hdf5_write_nv(
                handle,
                f"uciSegLLRs{segment}",
                np.asarray(
                    fp16nv(buffer.uciSegLLRs, SimCtrl.fp16AlgoSel), dtype=np.float32
                ),
            )
            for cb in range(int(parameters[segment].nCbs)):
                hdf5_write_nv(
                    handle,
                    f"cwLLRs{codeword_count}",
                    np.asarray(
                        fp16nv(np.asarray(buffer.cwLLRs)[:, cb], SimCtrl.fp16AlgoSel),
                        dtype=np.float32,
                    ),
                )
                bits = np.asarray(buffer.cbEsts)[:, cb].astype(np.uint32)
                words = np.zeros((int(np.ceil(bits.size / 32)),), dtype=np.uint32)
                for bit_index, bit in enumerate(bits):
                    words[bit_index // 32] |= bit << np.uint32(bit_index % 32)
                hdf5_write_nv(handle, f"cbEst{codeword_count}", words)
                crc_flags.append(np.asarray(buffer.cbCrcErrorFlags).reshape(-1)[cb])
                codeword_count += 1
        hdf5_write_nv(handle, "crcErrorFlags", np.asarray(crc_flags, dtype=np.uint8))
        hdf5_write_nv(
            handle,
            "sizes",
            struct(
                nPolCws=np.uint16(codeword_count), nPolUciSegs=np.uint16(nPolUciSegs)
            ),
        )


def _static_beamforming_output_layers(PuschParamsList, UegList):
    """Choose the widest group digital-beamforming interface or fallback layer count."""
    group_streams = []
    if UegList:
        for ueg in UegList:
            idx = int(getattr(ueg, "idxPdu", [0])[0])
            dig_bf_interfaces = int(PuschParamsList[idx].digBFInterfaces)
            group_streams.append(dig_bf_interfaces or int(getattr(ueg, "nlUeg", 1)))
    else:
        dig_bf_interfaces = int(PuschParamsList[0].digBFInterfaces)
        group_streams.append(
            dig_bf_interfaces or sum(int(params.nl) for params in PuschParamsList)
        )
    nLayerOut = max(group_streams)
    return nLayerOut


def _merge_grouped_ree_inverse_layers(
    out, parts, PuschParamsList, UegList, nRx
) -> None:
    """Place each group PDU inverse-Ree PRBs at its accumulated layer offset."""
    np = _import_numpy()
    for ueg in UegList:
        layer_offset = 0
        for idx in getattr(ueg, "idxPdu", []):
            idx = int(idx)
            PuschParams = PuschParamsList[idx]
            part = parts[idx]
            if out.ndim == 4 and part.ndim == 3:
                promoted = np.zeros_like(out)
                promoted[:, :, :, 0] = part
                part = promoted
            nLayer = min(int(getattr(PuschParams, "nl", 1)), nRx - layer_offset)
            start = int(PuschParams.startPrb) - 1
            stop = start + int(PuschParams.nPrb)
            if part.ndim == 3:
                out[:, layer_offset : layer_offset + nLayer, start:stop] = part[
                    :, :nLayer, start:stop
                ]
            else:
                n_dmrs_pos = part.shape[3]
                out[
                    :, layer_offset : layer_offset + nLayer, start:stop, :n_dmrs_pos
                ] = part[:, :nLayer, start:stop, :]
            layer_offset += nLayer


def _write_shared_transport_block_refs(
    h5_file, PuschParamsList, rxDataList, tbErrList, UciRmSeqLenList
) -> None:
    """Write slot-wide transport-block data, derate indices and decoder metadata."""
    np = _import_numpy()
    tb_bits = []
    tb_payload_bits = []
    derate_indices = []
    derate_sizes = []
    max_ncb = max((int(getattr(p, "C", 0)) for p in PuschParamsList), default=0)
    ldpc_num_itr = np.zeros((len(PuschParamsList), max_ncb), dtype=np.float64)

    for idx, (PuschParams, rxData, uci) in enumerate(
        zip(PuschParamsList, rxDataList, UciRmSeqLenList)
    ):
        if int(getattr(uci, "G", 0)) > 0:
            tb_bits.append(_padded_bit_vector(rxData.TbCrc_est))
            tb_payload_bits.append(_padded_bit_vector(rxData.TbPayload))
            _unused_exp_derate = _expanded_derate_cbs(rxData.derateCbs, PuschParams)
            derate_indices.append(
                _derate_indices_for_h5(
                    rxData.derateCbsIndices, rxData.derateCbsIndicesSizes
                )
            )
            derate_sizes.append(
                np.asarray(rxData.derateCbsIndicesSizes, dtype=np.uint32).reshape(-1, 1)
            )
            num_itr = np.asarray(rxData.numItr, dtype=np.float64).reshape(-1)
            ldpc_num_itr[idx, : num_itr.size] = num_itr

    if tb_bits:
        hdf5_write_nv(h5_file, "tb_data", uint8_convert(np.concatenate(tb_bits), 0).T)
    if tb_payload_bits:
        hdf5_write_nv(
            h5_file, "tb_payload", uint8_convert(np.concatenate(tb_payload_bits), 0).T
        )
    if derate_indices:
        hdf5_write_nv(
            h5_file,
            "reference_derateCbsIndices",
            np.concatenate(derate_indices, axis=0).astype(np.uint32),
        )
    if derate_sizes:
        hdf5_write_nv(
            h5_file,
            "reference_derateCbsIndicesSizes",
            np.concatenate(derate_sizes, axis=0).astype(np.uint32),
        )
    if max_ncb > 0:
        hdf5_write_nv(h5_file, "reference_ldpcNumItr", ldpc_num_itr)
    hdf5_write_nv(
        h5_file, "tbErr", np.asarray(tbErrList, dtype=np.uint32).reshape(1, -1)
    )
    hdf5_write_nv(
        h5_file,
        "reference_uci_pars",
        _compound_array(_uci_pars_scalar(uci) for uci in UciRmSeqLenList),
    )


def _offset_uci_payload_references(
    offsets, PuschParams, uci, payload_byte_offset, crc_flag_offset
) -> None:
    """Add prior-PDU payload and CRC-buffer offsets to each present UCI field."""
    for name, n_bits in (
        ("harq", getattr(PuschParams, "harqAckBitLength", 0)),
        ("csi1", getattr(PuschParams, "csiPart1BitLength", 0)),
        ("csi2", getattr(uci, "nBitsCsi2", 0)),
    ):
        if int(n_bits) > 0:
            offsets[f"{name}PayloadByteOffset"] += payload_byte_offset
        if int(n_bits) > 11:
            offsets[f"{name}CrcFlagOffset"] += crc_flag_offset


def _shared_measurement_dmrs_extent(pusch_by_ue, rx_by_ue):
    """Determine the common measurement extent from noise vectors and DMRS positions."""
    np = _import_numpy()
    max_n_dmrs = max(
        (
            max(
                len(np.asarray(getattr(rx, "noiseVardB", [0])).reshape(-1, order="F")),
                int(getattr(pusch, "AdditionalPosition", 0)) + 1,
            )
            for pusch, rx in zip(pusch_by_ue, rx_by_ue)
        ),
        default=1,
    )
    return max_n_dmrs


def _write_pusch_pdu_receiver_refs(
    h5_file,
    PuschParamsList,
    rxDataList,
    cbErrList,
    tbErrList,
    UciRmSeqLenList,
    puschTable,
    ueg_idx_by_first_pdu,
    Xtf,
) -> None:
    """Write PDU receiver references while retaining shared decoder workspaces."""
    np = _import_numpy()
    last_exp_derate_cbs = np.zeros((0, 0), dtype=np.float32)
    uci_llrs = _PuschUciLlrWriter(h5_file, puschTable.SimCtrl)
    for idx, PuschParams in enumerate(PuschParamsList):
        rxData = rxDataList[idx]
        uci = UciRmSeqLenList[idx]
        _unused_suffix = "" if idx == 0 else str(idx)
        if idx == 0:
            hdf5_write_nv(h5_file, "tb_data", _packed_padded_bits(rxData.TbCrc_est))
            hdf5_write_nv(h5_file, "tb_payload", _packed_padded_bits(rxData.TbPayload))
            hdf5_write_nv(
                h5_file, "tbErr", np.asarray([[tbErrList[idx]]], dtype=np.uint32)
            )
        cb_err = np.asarray(cbErrList[idx], dtype=np.uint32)
        hdf5_write_nv(
            h5_file,
            f"cbErr{idx}",
            cb_err.reshape(-1, 1) if cb_err.size else np.zeros((0, 0), dtype=np.uint32),
        )
        ueg_idx = ueg_idx_by_first_pdu.get(idx)
        if ueg_idx is not None:
            hdf5_write_nv(
                h5_file,
                f"reference_H_est{ueg_idx}",
                _h_est_for_h5(rxData.H_est, PuschParams),
            )
            hdf5_write_nv(
                h5_file,
                f"reference_Eq_coef{ueg_idx}",
                _eq_coef_for_h5(rxData.eqCoef, PuschParams),
            )
            hdf5_write_nv(
                h5_file,
                f"reference_X_est{ueg_idx}",
                _x_est_for_h5(rxData.X_est, PuschParams),
            )
            hdf5_write_nv(
                h5_file,
                f"reference_Ree{ueg_idx}",
                _ree_for_h5(getattr(rxData, "Ree_tv", rxData.Ree), PuschParams),
            )
            hdf5_write_nv(
                h5_file,
                f"reference_eqOutLLRs{ueg_idx}",
                _eq_output_llrs_for_h5(rxData.LLR_demap, PuschParams),
                "fp16",
            )
        if int(getattr(uci, "G", 0)) > 0:
            last_exp_derate_cbs = _expanded_derate_cbs(rxData.derateCbs, PuschParams)
        expDerateCbs = last_exp_derate_cbs
        hdf5_write_nv(
            h5_file,
            f"reference_rmOutLLRs{idx}",
            expDerateCbs.astype(np.float16)
            .astype(np.float32)
            .reshape(-1, 1, order="F"),
            "fp16",
        )
        if idx == 0:
            hdf5_write_nv(
                h5_file,
                "reference_derateCbsIndices",
                _derate_indices_for_h5(
                    rxData.derateCbsIndices, rxData.derateCbsIndicesSizes
                ),
            )
        uci_llrs.write_pdu(uci, rxData)
        if idx == 0:
            hdf5_write_nv(
                h5_file,
                "reference_derateCbsIndicesSizes",
                np.asarray(rxData.derateCbsIndicesSizes, dtype=np.uint32),
            )
        hdf5_write_nv(
            h5_file,
            f"reference_TbCbs_est{idx}",
            np.asarray(rxData.TbCbs_est, dtype=np.uint8),
        )
        if idx == 0:
            hdf5_write_nv(
                h5_file,
                "reference_ldpcNumItr",
                np.asarray(rxData.numItr, dtype=np.float64).reshape(1, -1),
            )
            hdf5_write_nv(h5_file, "reference_uci_pars", _uci_pars_scalar(uci))
        _write_cfo_buffer_refs(
            h5_file=h5_file, suffix=idx, PuschParams=PuschParams, rxData=rxData
        )
        nCov_for_h5 = _n_cov_for_h5(rxData.nCov)
        if ueg_idx is not None:
            hdf5_write_nv(h5_file, f"reference_nCov{ueg_idx}", nCov_for_h5)
            _write_measurements(
                h5_file=h5_file,
                idx=ueg_idx,
                Xtf=Xtf,
                rxData=rxData,
                PuschParams=PuschParams,
            )
        hdf5_write_nv(
            h5_file,
            "StartPrb",
            np.asarray([[PuschParams.startPrb - 1]], dtype=np.uint16),
        )
        hdf5_write_nv(
            h5_file,
            "Data_sym_loc",
            np.asarray(PuschParams.symIdx_data, dtype=np.uint8).reshape(-1, 1),
        )
        hdf5_write_nv(
            h5_file, "Noise_pwr", _noise_pwr_for_h5(rxData, Xtf, PuschParamsList)
        )


@_dataclass(slots=True)
class _PuschUciLlrWriter:
    """Own the slot's independent dense UCI and UCI-bearing SCH dataset indices."""

    h5_file: object
    sim_ctrl: object
    harq_index: int = 0
    csi1_index: int = 0
    csi2_index: int = 0
    sch_index: int = 0

    def write_pdu(self, uci, rx_data):
        """Write only present fields, retaining HARQ/CSI1/CSI2/SCH dataset order."""
        if int(getattr(uci, "G_harq", 0)) > 0:
            self._write("harq", self.harq_index, rx_data)
            self.harq_index += 1
        if int(getattr(uci, "G_csi1", 0)) > 0:
            self._write("csi1", self.csi1_index, rx_data)
            self.csi1_index += 1
        if int(getattr(uci, "G_csi2", 0)) > 0:
            self._write("csi2", self.csi2_index, rx_data)
            self.csi2_index += 1
        if int(getattr(uci, "G_harq", 0)) > 0 or int(getattr(uci, "G_csi1", 0)) > 0:
            self._write("sch", self.sch_index, rx_data)
            self.sch_index += 1

    def _write(self, channel, index, rx_data):
        np = _import_numpy()
        hdf5_write_nv(
            self.h5_file,
            f"reference_{channel}LLRs{index}",
            fp16nv(
                np.asarray(
                    getattr(rx_data, f"{channel}_LLR_descr", []), dtype=np.float64
                ),
                getattr(self.sim_ctrl, "fp16AlgoSel", 2),
            ).astype(np.float32),
            "fp16",
        )


def _shared_measurement_rows(pusch_by_ue, rx_by_ue, name, fallback_name, max_n_dmrs):
    """Build per-UE measurement rows with scalar fallback and valid-DMRS padding."""
    np = _import_numpy()
    rows = []
    for PuschParams, rxData in zip(pusch_by_ue, rx_by_ue):
        fallback = getattr(rxData, fallback_name, 0.0) if fallback_name else 0.0
        if np.asarray(fallback).size != 1:
            fallback = np.asarray(fallback).reshape(-1, order="F")[0]
        rows.append(
            _measurement_vector(
                rxData=rxData,
                name=name,
                n_values=max_n_dmrs,
                fallback=float(fallback),
                n_valid=len(getattr(PuschParams, "symIdx_dmrs", [])) or 1,
            )
        )
    return rows


def saveTV_pusch_cuphy(
    folderName,
    fileName,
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
) -> None:
    np = _import_numpy()
    path = f"{folderName}/{fileName}.h5"
    with create_h5_file(path) as h5_file:
        # HDF5/ORAN serialization is the intentional terminal device-to-host
        # boundary for the tensor-first gNB receive pipeline.
        Xtf = np.asarray(_tensor_to_numpy(Xtf), dtype=np.complex128)
        Xtf_for_h5 = _complex_fp16nv_for_h5(
            Xtf, getattr(puschTable.SimCtrl, "fp16AlgoSel", 2)
        )
        _unused_Xtf_fp16_for_h5 = (
            np.real(Xtf_for_h5) if not np.any(np.imag(Xtf_for_h5)) else Xtf_for_h5
        )
        static_dynamic_bf = int(
            getattr(puschTable.SimCtrl, "enable_static_dynamic_beamforming", 0)
        )
        X_ULPIA_input = _x_ULPIA_input_for_h5(
            PuschParamsList=PuschParamsList,
            rxDataList=rxDataList,
            Xtf=Xtf,
            UegList=UegList,
            enable_static_dynamic_beamforming=static_dynamic_bf,
        )
        hdf5_write_nv(h5_file, "X_ULPIA_input_fp16", X_ULPIA_input, "fp16")
        hdf5_write_nv(h5_file, "DataRx", Xtf_for_h5, "fp16")
        _write_transmitted_ue_xtf_debug(h5_file, puschTable)
        if getattr(
            getattr(puschTable.SimCtrl, "genTV", struct()),
            "enable_logging_carrier_and_channel_info",
            0,
        ):
            saveCarrierChanPars(h5_file, puschTable.SimCtrl, carrier)
        ch_est_alg_selector = int(
            getattr(
                getattr(puschTable.SimCtrl, "alg", struct()), "ChEst_alg_selector", 1
            )
        )
        hdf5_write_nv(
            h5_file,
            "gnb_pars",
            _gnb_pars_scalar(
                PuschParamsList=PuschParamsList,
                carrier=carrier,
                Xtf=Xtf,
                UegList=UegList,
                ch_est_alg_selector=ch_est_alg_selector,
                list_length=int(
                    getattr(
                        getattr(puschTable.SimCtrl, "alg", struct()), "listLength", 8
                    )
                ),
                enable_csi_p2_fapi_v3=int(
                    getattr(puschTable.SimCtrl, "enable_multi_csiP2_fapiv3", 0)
                ),
                enable_static_dynamic_beamforming=static_dynamic_bf,
                enable_rssi_measurement=int(
                    getattr(
                        getattr(puschTable.SimCtrl, "alg", struct()),
                        "enableRssiMeas",
                        1,
                    )
                ),
                enable_early_harq=int(
                    getattr(
                        getattr(puschTable.SimCtrl, "alg", struct()),
                        "enableEarlyHarq",
                        1,
                    )
                ),
                ldpc_max_num_itr=int(
                    getattr(
                        getattr(puschTable.SimCtrl, "alg", struct()), "LDPC_maxItr", 10
                    )
                ),
                ldpc_dmi_method=getattr(
                    getattr(puschTable.SimCtrl, "alg", struct()),
                    "LDPC_DMI_method",
                    "LUT_spef",
                ),
                n_csi2_maps=int(getattr(puschTable.SimCtrl, "nCsi2Maps", 4)),
                csi2_map_sizes=getattr(
                    puschTable.SimCtrl, "csi2Maps_sumOfPrmSizes", [2, 3, 2, 2]
                ),
                csi2_map_starts=getattr(
                    puschTable.SimCtrl, "csi2Maps_bufferStartIdxs", [0, 4, 12, 16]
                ),
                csi2_map_buffer=getattr(
                    puschTable.SimCtrl,
                    "csi2Maps_buffer",
                    [5, 5, 4, 4, 4, 8, 10, 5, 2, 11, 20, 8, 8, 8, 3, 3, 5, 7, 8, 11],
                ),
            ),
        )
        hdf5_write_nv(
            h5_file, "ueGrp_pars", _uegrp_pars_array(UegList, PuschParamsList)
        )
        hdf5_write_nv(
            h5_file,
            "tb_pars",
            _compound_array(
                _tb_pars_scalar(PuschParams) for PuschParams in PuschParamsList
            ),
        )
        forced_csi2_bits = int(getattr(puschTable.SimCtrl, "forceCsiPart2Length", 0))
        hdf5_write_nv(
            h5_file,
            "debug_pars",
            compound_scalar(
                [
                    ("forceNumCsi2BitsFlag", "u1", int(forced_csi2_bits > 0)),
                    ("forcedNumCsi2Bits", "<u2", forced_csi2_bits),
                ]
            ),
        )
        _write_static_schema_placeholders(
            h5_file=h5_file,
            PuschParams=PuschParamsList[0],
            Xtf=Xtf_for_h5,
            rxData=rxDataList[0],
            puschTable=puschTable,
        )
        ueg_idx_by_first_pdu = {}
        for idxUeg, ueg in enumerate(UegList):
            if getattr(ueg, "idxPdu", []):
                ueg_idx_by_first_pdu[int(ueg.idxPdu[0])] = idxUeg
        log_chest_debug = int(
            getattr(puschTable.SimCtrl.genTV, "enable_logging_dbg_pusch_chest", 0)
        )
        if ch_est_alg_selector == 1 and log_chest_debug:
            for idxUeg, ueg in enumerate(UegList[1:], start=1):
                if not getattr(ueg, "idxPdu", []):
                    continue
                idxPdu = ueg.idxPdu[0]
                _write_chest_delay_refs(
                    h5_file=h5_file,
                    suffix=idxUeg,
                    PuschParams=PuschParamsList[idxPdu],
                    Xtf=Xtf_for_h5,
                    rxData=rxDataList[idxPdu],
                )

        # MATLAB leaves ``expDerateCbs`` unchanged when a later PDU has no
        # scheduled UL-SCH bits, then writes that retained value to the
        # per-PDU TV dataset.  Preserve that workspace-style behavior for
        # mixed data/UCI-only multi-PDU vectors.
        _write_pusch_pdu_receiver_refs(
            h5_file=h5_file,
            PuschParamsList=PuschParamsList,
            rxDataList=rxDataList,
            cbErrList=cbErrList,
            tbErrList=tbErrList,
            UciRmSeqLenList=UciRmSeqLenList,
            puschTable=puschTable,
            ueg_idx_by_first_pdu=ueg_idx_by_first_pdu,
            Xtf=Xtf,
        )
        hdf5_write_nv(
            h5_file,
            "Ree_inv_ULPIA_input",
            _ree_inv_ULPIA_input_all(PuschParamsList, rxDataList, UegList),
        )
        _write_ueg_reference_refs(
            h5_file=h5_file,
            UegList=UegList,
            PuschParamsList=PuschParamsList,
            rxDataList=rxDataList,
            Xtf=Xtf_for_h5,
            log_chest_debug=bool(log_chest_debug),
        )
        _write_last_ueg_unsuffixed_refs(
            h5_file=h5_file,
            UegList=UegList,
            PuschParamsList=PuschParamsList,
            rxDataList=rxDataList,
        )
        _write_shared_pdu_refs(
            h5_file=h5_file,
            PuschParamsList=PuschParamsList,
            rxDataList=rxDataList,
            tbErrList=tbErrList,
            UciRmSeqLenList=UciRmSeqLenList,
        )
        _write_shared_measurement_refs(
            h5_file=h5_file,
            UegList=UegList,
            PuschParamsList=PuschParamsList,
            rxDataList=rxDataList,
        )


def _noise_pwr_for_h5(rxData, Xtf, PuschParamsList):
    np = _import_numpy()
    nAnt = np.asarray(Xtf).shape[2]
    nMaxNoiseEstPrb = max(int(params.nPrb) for params in PuschParamsList)
    n0_ref = np.asarray(
        getattr(rxData, "N0_ref", rxData.noiseVar), dtype=np.float64
    ).reshape(-1)
    rww_inv = (1.0 / float(n0_ref[-1])) * np.eye(nAnt, dtype=np.complex128)
    return np.repeat(rww_inv[:, :, None], nMaxNoiseEstPrb, axis=2).astype(np.complex64)


def _x_ULPIA_input_for_h5(
    PuschParamsList, rxDataList, Xtf, UegList=None, enable_static_dynamic_beamforming=0
):
    np = _import_numpy()
    Xtf = np.asarray(Xtf)
    if enable_static_dynamic_beamforming:
        nLayerOut = _static_beamforming_output_layers(PuschParamsList, UegList)
    else:
        nLayerOut = Xtf.shape[2]
    nFreqOut = max(Xtf.shape[0], 3276)
    out = np.zeros((nFreqOut, Xtf.shape[1], nLayerOut), dtype=np.complex64)
    if not UegList:
        groups = [range(len(PuschParamsList))]
    else:
        groups = [[int(idx) for idx in getattr(ueg, "idxPdu", [])] for ueg in UegList]
    for idx_pdus in groups:
        layer_offset = 0
        for idx in idx_pdus:
            PuschParams = PuschParamsList[idx]
            rxData = rxDataList[idx]
            x_est = np.asarray(
                getattr(rxData, "X_est_DFT_s_OFDM", rxData.X_est), dtype=np.complex64
            )
            start_sc = (int(PuschParams.startPrb) - 1) * 12
            nSc_alloc = int(PuschParams.nPrb) * 12
            if x_est.shape[0] == Xtf.shape[0]:
                x_est = x_est[start_sc : start_sc + nSc_alloc, :, :]
            nSc, nDataSymb, nLayer = x_est.shape
            out[
                start_sc : start_sc + nSc,
                :nDataSymb,
                layer_offset : layer_offset + nLayer,
            ] = x_est
            layer_offset += nLayer
    return out


def _ree_inv_ULPIA_input(Ree, PuschParams, nRx):
    np = _import_numpy()
    nDmrsPos = int(getattr(PuschParams, "AdditionalPosition", 0)) + 1
    base_shape = (12, int(nRx), 273)
    out = np.zeros(
        base_shape if nDmrsPos == 1 else (*base_shape, nDmrsPos), dtype=np.float32
    )
    ree = np.asarray(np.real(Ree), dtype=np.float64)
    if nDmrsPos > 1 and ree.ndim == 2:
        ree = ree[:, :, np.newaxis]
    nPrb = int(PuschParams.nPrb)
    start = int(PuschParams.startPrb) - 1
    nLayer = min(int(PuschParams.nl), int(nRx))
    if nDmrsPos == 1:
        ree_alloc = ree[:nLayer, start * 12 : (start + nPrb) * 12]
        ree_grid = ree_alloc.reshape(nLayer, nPrb, 12)
        ree_inv = 1.0 / np.maximum(ree_grid, 1e-10)
        ree_out = np.transpose(ree_inv, (2, 0, 1))
        out[:, :nLayer, start : start + nPrb] = ree_out
    else:
        for posDmrs in range(min(nDmrsPos, ree.shape[2])):
            ree_alloc = ree[:nLayer, start * 12 : (start + nPrb) * 12, posDmrs]
            ree_grid = ree_alloc.reshape(nLayer, nPrb, 12)
            ree_inv = 1.0 / np.maximum(ree_grid, 1e-10)
            ree_out = np.transpose(ree_inv, (2, 0, 1))
            out[:, :nLayer, start : start + nPrb, posDmrs] = ree_out
    return out


def _eq_coeff_algo_idx(PuschParams):
    if int(getattr(PuschParams, "enableIrc", 0)):
        if int(getattr(PuschParams, "enable_nCov_shrinkage", 0)):
            return (
                3 if int(getattr(PuschParams, "nCov_shrinkage_method", 0)) == 0 else 4
            )
        return 2
    return 1 if int(getattr(PuschParams, "enableNoiseEstForZf", 0)) else 0


def _n_cov_for_h5(nCov):
    np = _import_numpy()
    n_cov = np.asarray(nCov)
    if np.iscomplexobj(n_cov) and np.all(np.abs(np.imag(n_cov)) == 0):
        n_cov = np.real(n_cov).astype(np.float32)
    else:
        n_cov = (
            n_cov.astype(np.complex64)
            if np.iscomplexobj(n_cov)
            else n_cov.astype(np.float32)
        )
    # MATLAB arrays have at least two dimensions and omit trailing singleton
    # dimensions. Match that rule before hdf5_write_nv reverses the axes.
    while n_cov.ndim > 2 and n_cov.shape[-1] == 1:
        n_cov = n_cov[..., 0]
    return n_cov


def _ree_inv_ULPIA_input_all(PuschParamsList, rxDataList, UegList=None):
    np = _import_numpy()
    if not PuschParamsList:
        return np.zeros((12, 1, 273), dtype=np.float32)
    nRx = max(int(np.asarray(rxData.nCov).shape[0]) for rxData in rxDataList)
    parts = [
        _ree_inv_ULPIA_input(rxData.Ree, PuschParams, nRx)
        for PuschParams, rxData in zip(PuschParamsList, rxDataList)
    ]
    max_ndim = max(part.ndim for part in parts)
    if max_ndim == 4:
        nDmrsPos = max(part.shape[3] if part.ndim == 4 else 1 for part in parts)
        out = np.zeros((*parts[0].shape[:3], nDmrsPos), dtype=np.float32)
    else:
        out = np.zeros_like(parts[0])
    if not UegList:
        for part in parts:
            if out.ndim == 4 and part.ndim == 3:
                promoted = np.zeros_like(out)
                promoted[:, :, :, 0] = part
                part = promoted
            out = np.where(part != 0, part, out)
        return out
    _merge_grouped_ree_inverse_layers(
        out=out, parts=parts, PuschParamsList=PuschParamsList, UegList=UegList, nRx=nRx
    )
    return out


def _uci_pars_scalar(uci):
    return compound_scalar(
        [
            ("G_harq", "<u4", int(uci.G_harq)),
            ("G_harq_rvd", "<u4", int(uci.G_harq_rvd)),
            ("G_csi1", "<u4", int(uci.G_csi1)),
            ("G_csi2", "<u4", int(uci.G_csi2)),
            ("nBitsCsi2", "<u2", int(getattr(uci, "nBitsCsi2", 0))),
            ("G", "<u4", int(uci.G)),
            ("harqRvdFlag", "u1", 1),
        ]
    )


def _write_measurements(h5_file, idx, Xtf, rxData, PuschParams) -> None:
    np = _import_numpy()
    Xtf = np.asarray(Xtf)
    idx_re = np.arange(
        (PuschParams.startPrb - 1) * 12,
        (PuschParams.startPrb + PuschParams.nPrb - 1) * 12,
    )
    fallback_rssi, fallback_rssi_ehq, fallback_rssi_full = measureRssi(
        Xtf=Xtf,
        measStartPrb=PuschParams.startPrb,
        nMeasPrb=PuschParams.nPrb,
        measSymIdxs=PuschParams.symIdx_dmrs,
        maxLength=PuschParams.maxLength,
    )
    rssi_val = getattr(rxData, "dmrsRssiReportedDb", fallback_rssi)
    rssi_val_ehq = getattr(rxData, "dmrsRssiReportedDb_ehq", fallback_rssi_ehq)
    rssi_full = np.asarray(getattr(rxData, "dmrsRssiDb", fallback_rssi_full))
    nRx = rssi_full.shape[-1] if rssi_full.ndim > 1 else rssi_full.size
    h_alloc = np.asarray(rxData.H_est[0])[:, :, idx_re]
    with np.errstate(divide="ignore"):
        rsrp = 10 * np.log10(np.mean(np.abs(h_alloc) ** 2)) + 10 * np.log10(
            max(int(PuschParams.nl), 1)
        )
    noise_var = np.mean(np.asarray(rxData.noiseVar, dtype=np.float64))
    noise_db = 10 * np.log10(np.maximum(noise_var, 1e-20)) + 0.5
    sinr_db = rsrp - noise_db
    post_eq_noise_db = -10 * np.log10(
        np.mean(1 / np.maximum(np.real(rxData.Ree), 1e-10))
    )
    post_eq_sinr_db = -post_eq_noise_db
    nDmrsPos = int(getattr(PuschParams, "AdditionalPosition", 0)) + 1

    zero11 = np.zeros((1, 1), dtype=np.float32)
    _unused_zero1x14 = np.zeros((14, 1), dtype=np.float32)
    one1x14 = np.ones((14, 1), dtype=np.float32)
    row_by_pos = np.zeros((nDmrsPos, 1), dtype=np.float32)
    cfo_angle = np.asarray(getattr(rxData, "cfoAngle", zero11), dtype=np.float32)
    cfo_hz = np.asarray(getattr(rxData, "cfoEstHz", zero11), dtype=np.float32)
    to_est = np.asarray(getattr(rxData, "toEst", row_by_pos), dtype=np.float32)
    to_est_microsec = np.asarray(
        getattr(rxData, "toEstMicroSec", row_by_pos), dtype=np.float32
    )
    hdf5_write_nv(
        h5_file, "reference_cfoAngle", cfo_angle if cfo_angle.size else zero11
    )
    hdf5_write_nv(
        h5_file, f"reference_cfoAngle{idx}", cfo_angle if cfo_angle.size else zero11
    )
    hdf5_write_nv(h5_file, "reference_cfoEstHzPerUe", cfo_hz if cfo_hz.size else zero11)
    hdf5_write_nv(
        h5_file, f"reference_cfoEstHz{idx}", cfo_hz if cfo_hz.size else zero11
    )
    hdf5_write_nv(h5_file, f"reference_taEst{idx}", to_est if to_est.size else zero11)
    hdf5_write_nv(
        h5_file,
        f"reference_taEstMicroSec{idx}",
        to_est_microsec if to_est_microsec.size else zero11,
    )
    hdf5_write_nv(
        h5_file,
        "reference_taEstMicroSecPerUe",
        to_est_microsec.T if to_est_microsec.size else zero11,
    )
    hdf5_write_nv(
        h5_file,
        f"reference_taEstSec{idx}",
        to_est_microsec * 1e-6 if to_est_microsec.size else zero11,
    )
    cfo_est = (
        np.asarray(
            getattr(rxData, "cfoRot", one1x14.astype(np.complex64)), dtype=np.complex64
        )
        if int(getattr(PuschParams, "enableCfoEstimation", 0))
        else one1x14
    )
    hdf5_write_nv(h5_file, "reference_cfoEst", cfo_est)
    hdf5_write_nv(h5_file, f"reference_cfoEst{idx}", cfo_est.astype(np.complex64))
    for name in ["reference_rssi", f"reference_rssi{idx}"]:
        hdf5_write_nv(h5_file, name, np.asarray([[rssi_val]], dtype=np.float32))
    for name in ["reference_rssi_ehq", f"reference_rssi_ehq{idx}"]:
        hdf5_write_nv(h5_file, name, np.asarray([[rssi_val_ehq]], dtype=np.float32))
    rssi_full = np.asarray(rssi_full, dtype=np.float32).reshape(-1, nRx)
    hdf5_write_nv(h5_file, "reference_rssiFull", rssi_full)
    hdf5_write_nv(h5_file, f"reference_rssiFull{idx}", rssi_full)
    rsrp_vec = _measurement_vector(
        rxData=rxData, name="rsrpdB", n_values=nDmrsPos, fallback=rsrp
    )
    rsrp_ehq = _measurement_vector(
        rxData=rxData, name="rsrpdB_ehq", n_values=1, fallback=rsrp_vec[0]
    )
    noise_vec = _measurement_vector(
        rxData=rxData, name="noiseVardB", n_values=nDmrsPos, fallback=noise_db
    )
    sinr_vec = _measurement_vector(
        rxData=rxData, name="sinrdB", n_values=nDmrsPos, fallback=sinr_db
    )
    sinr_ehq = _measurement_vector(
        rxData=rxData, name="sinrdB_ehq", n_values=1, fallback=sinr_vec[0]
    )
    hdf5_write_nv(h5_file, "reference_rsrpdB", rsrp_vec.reshape(1, -1))
    hdf5_write_nv(h5_file, "reference_rsrpdB_ehq", rsrp_ehq.reshape(1, -1))
    hdf5_write_nv(h5_file, "reference_noiseVardB", noise_vec.reshape(-1, 1))
    hdf5_write_nv(h5_file, "reference_noiseVardBPerUe", noise_vec.reshape(1, -1))
    hdf5_write_nv(h5_file, "reference_sinrdB", sinr_vec.reshape(1, -1))
    hdf5_write_nv(h5_file, "reference_sinrdB_ehq", sinr_ehq.reshape(1, -1))
    hdf5_write_nv(
        h5_file,
        "reference_postEqNoiseVardB",
        np.asarray([[post_eq_noise_db]], dtype=np.float32),
    )
    hdf5_write_nv(
        h5_file,
        "reference_postEqNoiseVardBvec",
        np.full((1, nDmrsPos), post_eq_noise_db, dtype=np.float32)
        if nDmrsPos > 1
        else np.asarray([[post_eq_noise_db]], dtype=np.float32),
    )
    hdf5_write_nv(
        h5_file,
        "reference_postEqSinrdB",
        np.asarray([[post_eq_sinr_db]], dtype=np.float32),
    )
    hdf5_write_nv(
        h5_file,
        "reference_postEqSinrdBVec",
        np.full((1, nDmrsPos), post_eq_sinr_db, dtype=np.float32)
        if nDmrsPos > 1
        else np.asarray([[post_eq_sinr_db]], dtype=np.float32),
    )


def _measurement_vector(
    rxData, name: str, n_values: int, fallback: float, n_valid: int | None = None
):
    np = _import_numpy()
    if hasattr(rxData, name):
        values = np.asarray(getattr(rxData, name), dtype=np.float32).reshape(
            -1, order="F"
        )
    else:
        values = np.asarray([], dtype=np.float32)
    if values.size == 0:
        values = np.asarray([fallback], dtype=np.float32)
    n_valid = n_values if n_valid is None else min(max(int(n_valid), 1), n_values)
    if values.size < n_valid:
        values = np.pad(values, (0, n_valid - values.size), mode="edge")
    if values.size < n_values:
        values = np.pad(values, (0, n_values - values.size), mode="constant")
    return values[:n_values].astype(np.float32)


def _write_shared_pdu_refs(
    h5_file, PuschParamsList, rxDataList, tbErrList, UciRmSeqLenList
) -> None:
    np = _import_numpy()
    _write_shared_transport_block_refs(
        h5_file=h5_file,
        PuschParamsList=PuschParamsList,
        rxDataList=rxDataList,
        tbErrList=tbErrList,
        UciRmSeqLenList=UciRmSeqLenList,
    )
    uci_payloads = []
    uci_dtxs = []
    uci_crc_flags = []
    ref_offsets = []
    payload_byte_offset = 0
    crc_flag_offset = 0
    any_uci = False
    for PuschParams, rxData, uci in zip(PuschParamsList, rxDataList, UciRmSeqLenList):
        payloads, dtxs, crc_flags, offsets = _uci_payload_buffers(PuschParams, rxData)
        offsets = dict(offsets)
        n_crc_flags = sum(
            int(n_bits) > 11
            for n_bits in (
                getattr(PuschParams, "harqAckBitLength", 0),
                getattr(PuschParams, "csiPart1BitLength", 0),
                getattr(uci, "nBitsCsi2", 0),
            )
        )
        _offset_uci_payload_references(
            offsets=offsets,
            PuschParams=PuschParams,
            uci=uci,
            payload_byte_offset=payload_byte_offset,
            crc_flag_offset=crc_flag_offset,
        )
        ref_offsets.append(offsets)
        if payloads.size:
            uci_payloads.append(payloads)
        uci_dtxs.append(dtxs)
        if n_crc_flags:
            uci_crc_flags.append(crc_flags[:n_crc_flags])
        payload_byte_offset += int(payloads.size)
        crc_flag_offset += n_crc_flags
        any_uci |= any(
            int(getattr(uci, name, 0)) > 0 for name in ("G_harq", "G_csi1", "G_csi2")
        )

    hdf5_write_nv(
        h5_file,
        "ue_refBufferOffsets",
        _compound_array(
            _ue_ref_buffer_offsets_scalar(offset) for offset in ref_offsets
        ),
    )
    if any_uci:
        payload_buffer = (
            np.concatenate(uci_payloads)
            if uci_payloads
            else np.zeros(0, dtype=np.uint8)
        )
        dtx_buffer = (
            np.concatenate(uci_dtxs) if uci_dtxs else np.zeros(0, dtype=np.uint8)
        )
        crc_buffer = (
            np.concatenate(uci_crc_flags)
            if uci_crc_flags
            else np.asarray([0], dtype=np.uint8)
        )
        hdf5_write_nv(h5_file, "reference_uciPayloads", payload_buffer.reshape(-1, 1))
        hdf5_write_nv(h5_file, "reference_uciDTXs", dtx_buffer.reshape(-1, 1))
        hdf5_write_nv(h5_file, "reference_uciCrcFlags", crc_buffer.reshape(-1, 1))


def _write_shared_measurement_refs(
    h5_file, UegList, PuschParamsList, rxDataList
) -> None:
    np = _import_numpy()
    if not rxDataList:
        return
    ueg_first_indices = (
        [int(getattr(ueg, "idxPdu", [idx])[0]) for idx, ueg in enumerate(UegList)]
        if UegList
        else list(range(len(rxDataList)))
    )
    rx_by_ueg = [rxDataList[idx] for idx in ueg_first_indices]
    pusch_by_ueg = [PuschParamsList[idx] for idx in ueg_first_indices]
    rx_by_ue = list(rxDataList)
    pusch_by_ue = list(PuschParamsList)
    max_n_dmrs = _shared_measurement_dmrs_extent(pusch_by_ue, rx_by_ue)

    def row_values(name, fallback_name=None):
        rows = _shared_measurement_rows(
            pusch_by_ue=pusch_by_ue,
            rx_by_ue=rx_by_ue,
            name=name,
            fallback_name=fallback_name,
            max_n_dmrs=max_n_dmrs,
        )
        return np.vstack(rows).astype(np.float32)

    rsrp = row_values("rsrpdB")
    rsrp_ehq = np.vstack(
        [
            _measurement_vector(
                rxData=rx, name="rsrpdB_ehq", n_values=1, fallback=rsrp[idx, 0]
            )
            for idx, rx in enumerate(rx_by_ue)
        ]
    ).astype(np.float32)
    noise = row_values("noiseVardB")
    noise_ueg = np.vstack(
        [
            _measurement_vector(
                rxData=rxData,
                name="noiseVardB",
                n_values=max_n_dmrs,
                fallback=0.0,
                n_valid=len(getattr(PuschParams, "symIdx_dmrs", [])) or 1,
            )
            for PuschParams, rxData in zip(pusch_by_ueg, rx_by_ueg)
        ]
    ).astype(np.float32)
    sinr = row_values("sinrdB")
    sinr_ehq = np.vstack(
        [
            _measurement_vector(
                rxData=rx, name="sinrdB_ehq", n_values=1, fallback=sinr[idx, 0]
            )
            for idx, rx in enumerate(rx_by_ue)
        ]
    ).astype(np.float32)
    valid_dmrs_counts = [
        min(max(len(getattr(pusch, "symIdx_dmrs", [])) or 1, 1), max_n_dmrs)
        for pusch in pusch_by_ue
    ]
    post_eq_noise_vec = np.vstack(
        [
            _measurement_vector(
                rxData=rx,
                name="postEqNoiseVardB",
                n_values=max_n_dmrs,
                fallback=0.0,
                n_valid=valid_count,
            )
            for rx, valid_count in zip(rx_by_ue, valid_dmrs_counts)
        ]
    ).astype(np.float32)
    post_eq_sinr_vec = np.vstack(
        [
            _measurement_vector(
                rxData=rx,
                name="postEqSinrdB",
                n_values=max_n_dmrs,
                fallback=0.0,
                n_valid=valid_count,
            )
            for rx, valid_count in zip(rx_by_ue, valid_dmrs_counts)
        ]
    ).astype(np.float32)
    post_eq_noise = np.asarray(
        [
            post_eq_noise_vec[idx, valid_count - 1]
            for idx, valid_count in enumerate(valid_dmrs_counts)
        ],
        dtype=np.float32,
    ).reshape(-1, 1)
    post_eq_sinr = np.asarray(
        [
            post_eq_sinr_vec[idx, valid_count - 1]
            for idx, valid_count in enumerate(valid_dmrs_counts)
        ],
        dtype=np.float32,
    ).reshape(-1, 1)
    n_cfo_values = max(max_n_dmrs - 1, 1)
    cfo_hz = np.vstack(
        [
            _measurement_vector(
                rxData=rx,
                name="cfoEstHz",
                n_values=n_cfo_values,
                fallback=0.0,
                n_valid=max(np.asarray(getattr(rx, "cfoEstHz", [])).size, 1),
            )
            for rx in rx_by_ue
        ]
    ).astype(np.float32)
    to_micro = np.vstack(
        [
            _measurement_vector(
                rxData=rx,
                name="toEstMicroSec",
                n_values=max_n_dmrs,
                fallback=0.0,
                n_valid=valid_count,
            )
            for rx, valid_count in zip(rx_by_ue, valid_dmrs_counts)
        ]
    ).astype(np.float32)

    per_ue_matrix = lambda values: (
        values if max_n_dmrs > 1 else values[:, 0].reshape(-1, 1)
    )
    hdf5_write_nv(h5_file, "reference_rsrpdB", per_ue_matrix(rsrp))
    hdf5_write_nv(h5_file, "reference_rsrpdB_ehq", rsrp_ehq.reshape(-1, 1))
    hdf5_write_nv(h5_file, "reference_noiseVardB", noise_ueg.T)
    hdf5_write_nv(h5_file, "reference_noiseVardBPerUe", per_ue_matrix(noise))
    hdf5_write_nv(h5_file, "reference_sinrdB", per_ue_matrix(sinr))
    hdf5_write_nv(h5_file, "reference_sinrdB_ehq", sinr_ehq.reshape(-1, 1))
    hdf5_write_nv(h5_file, "reference_postEqNoiseVardB", post_eq_noise)
    hdf5_write_nv(
        h5_file,
        "reference_postEqNoiseVardBvec",
        post_eq_noise_vec if max_n_dmrs > 1 else post_eq_noise,
    )
    hdf5_write_nv(h5_file, "reference_postEqSinrdB", post_eq_sinr)
    hdf5_write_nv(
        h5_file,
        "reference_postEqSinrdBVec",
        post_eq_sinr_vec if max_n_dmrs > 1 else post_eq_sinr,
    )
    hdf5_write_nv(h5_file, "reference_cfoEstHzPerUe", cfo_hz)
    hdf5_write_nv(h5_file, "reference_taEstMicroSecPerUe", to_micro)
    hdf5_write_nv(
        h5_file,
        "StartPrb",
        np.asarray(
            [getattr(p, "startPrb", 1) - 1 for p in PuschParamsList], dtype=np.uint16
        ).reshape(-1, 1),
    )
    hdf5_write_nv(
        h5_file,
        "reference_uciHarqDetStatus",
        np.asarray(
            [getattr(rx, "harqDetStatus", 0) for rx in rxDataList], dtype=np.uint8
        ).reshape(-1, 1),
    )
    hdf5_write_nv(
        h5_file,
        "reference_uciCsi1DetStatus",
        np.asarray(
            [getattr(rx, "csi1DetStatus", 0) for rx in rxDataList], dtype=np.uint8
        ).reshape(-1, 1),
    )
    hdf5_write_nv(
        h5_file,
        "reference_uciCsi2DetStatus",
        np.asarray(
            [getattr(rx, "csi2DetStatus", 0) for rx in rxDataList], dtype=np.uint8
        ).reshape(-1, 1),
    )


def _write_ueg_reference_refs(
    h5_file,
    UegList,
    PuschParamsList,
    rxDataList,
    Xtf,
    *,
    log_chest_debug=True,
) -> None:
    for idxUeg, ueg in enumerate(UegList):
        idx_pdus = [int(idx) for idx in getattr(ueg, "idxPdu", [idxUeg])]
        if len(idx_pdus) <= 1:
            continue
        hdf5_write_nv(
            h5_file,
            f"reference_H_est{idxUeg}",
            _concat_ueg_h_est(PuschParamsList, rxDataList, idx_pdus),
        )

        hdf5_write_nv(
            h5_file,
            f"reference_Eq_coef{idxUeg}",
            _concat_ueg_eq_coef(PuschParamsList, rxDataList, idx_pdus),
        )
        hdf5_write_nv(
            h5_file,
            f"reference_X_est{idxUeg}",
            _concat_ueg_x_est(PuschParamsList, rxDataList, idx_pdus),
        )
        hdf5_write_nv(
            h5_file,
            f"reference_Ree{idxUeg}",
            _concat_ueg_ree(PuschParamsList, rxDataList, idx_pdus),
        )
        hdf5_write_nv(
            h5_file,
            f"reference_eqOutLLRs{idxUeg}",
            _concat_ueg_eq_llrs(PuschParamsList, rxDataList, idx_pdus),
            "fp16",
        )
        if log_chest_debug:
            _write_chest_delay_refs_for_ueg(
                h5_file=h5_file,
                suffix=idxUeg,
                PuschParamsList=PuschParamsList,
                Xtf=Xtf,
                rxDataList=rxDataList,
                idx_pdus=idx_pdus,
            )


def _write_last_ueg_unsuffixed_refs(
    h5_file, UegList, PuschParamsList, rxDataList
) -> None:
    np = _import_numpy()
    if len(PuschParamsList) > 1 and len(UegList) > 1:
        idx_pdus = [
            int(idx)
            for idx in getattr(UegList[-1], "idxPdu", [len(PuschParamsList) - 1])
        ]
        hdf5_write_nv(
            h5_file,
            "dmrsSymbIdxs",
            np.asarray(
                PuschParamsList[idx_pdus[-1]].symIdx_dmrs, dtype=np.float64
            ).reshape(1, -1),
        )
    # MATLAB's legacy unsuffixed CFO references are written after the per-UEG
    # loop from the ``rxData`` variable left by the preceding per-PDU loop.
    # Consequently they describe the final PDU even when several PDUs share
    # one UE group; the group result is already stored in suffixed datasets.
    last_rx_data = rxDataList[-1]
    cfo_rotation = np.asarray(last_rx_data.cfoRot)
    # MATLAB's ``exp(-1i*0)`` is reported as real by ``isreal`` even though
    # the expression contains a complex literal.  Preserve a compound type
    # only when the estimated rotation has a non-zero imaginary component.
    if np.all(np.imag(cfo_rotation) == 0):
        cfo_rotation = np.real(cfo_rotation).astype(np.float32)
    else:
        cfo_rotation = cfo_rotation.astype(np.complex64)
    hdf5_write_nv(h5_file, "reference_cfoEst", cfo_rotation)
    hdf5_write_nv(
        h5_file,
        "reference_cfoAngle",
        np.asarray(last_rx_data.cfoAngle, dtype=np.float32),
    )


def _concat_ueg_h_est(PuschParamsList, rxDataList, idx_pdus):
    np = _import_numpy()
    return np.concatenate(
        [
            _h_est_for_h5(rxDataList[idx].H_est, PuschParamsList[idx])
            for idx in idx_pdus
        ],
        axis=1,
    )


def _concat_ueg_eq_coef(PuschParamsList, rxDataList, idx_pdus):
    np = _import_numpy()
    return np.concatenate(
        [
            _eq_coef_for_h5(rxDataList[idx].eqCoef, PuschParamsList[idx])
            for idx in idx_pdus
        ],
        axis=1,
    )


def _concat_ueg_x_est(PuschParamsList, rxDataList, idx_pdus):
    np = _import_numpy()
    return np.concatenate(
        [
            _x_est_for_h5(rxDataList[idx].X_est, PuschParamsList[idx])
            for idx in idx_pdus
        ],
        axis=2,
    )


def _concat_ueg_ree(PuschParamsList, rxDataList, idx_pdus):
    np = _import_numpy()
    parts = []
    preserve_complex_class = False
    for idx in idx_pdus:
        raw_ree = np.asarray(getattr(rxDataList[idx], "Ree_tv", rxDataList[idx].Ree))
        idx_re = _allocated_sc_indices(PuschParamsList[idx])
        raw_slice = raw_ree[:, idx_re, :] if raw_ree.ndim == 3 else raw_ree[:, idx_re]
        preserve_complex_class |= bool(
            np.iscomplexobj(raw_slice) and np.any(np.imag(raw_slice) != 0)
        )
        parts.append(_ree_for_h5(raw_ree, PuschParamsList[idx]))
    ree = np.concatenate(parts, axis=0)
    # MATLAB concatenates the original Varray values before converting to
    # single, so any pre-cast imaginary residual keeps the group's complex
    # class even when that residual rounds to zero in float32.  A group whose
    # original slices are all exactly real retains the real schema.
    return ree.astype(np.complex64) if preserve_complex_class else ree


def _concat_ueg_eq_llrs(PuschParamsList, rxDataList, idx_pdus):
    np = _import_numpy()
    return np.concatenate(
        [
            _eq_output_llrs_for_h5(rxDataList[idx].LLR_demap, PuschParamsList[idx])
            for idx in idx_pdus
        ],
        axis=1,
    )


def _write_chest_delay_refs_for_ueg(
    h5_file, suffix, PuschParamsList, Xtf, rxDataList, idx_pdus
) -> None:
    if len(idx_pdus) == 1:
        _write_chest_delay_refs(
            h5_file=h5_file,
            suffix=suffix,
            PuschParams=PuschParamsList[idx_pdus[0]],
            Xtf=Xtf,
            rxData=rxDataList[idx_pdus[0]],
        )
        return
    first = idx_pdus[0]
    PuschParams = PuschParamsList[first]
    _write_chest_delay_refs(
        h5_file=h5_file,
        suffix=suffix,
        PuschParams=PuschParams,
        Xtf=Xtf,
        rxData=rxDataList[first],
    )
    hdf5_write_nv(
        h5_file,
        f"reference_ChEst_w_delay_est_H_LS_est_save{suffix}",
        _concat_ueg_h_ls(
            PuschParamsList=PuschParamsList,
            Xtf=Xtf,
            rxDataList=rxDataList,
            idx_pdus=idx_pdus,
        ),
    )


def _concat_ueg_h_ls(PuschParamsList, Xtf, rxDataList, idx_pdus):
    np = _import_numpy()
    first_params = PuschParamsList[idx_pdus[0]]
    dmrs_re = np.arange(
        (first_params.startPrb - 1) * 12,
        (first_params.startPrb + first_params.nPrb - 1) * 12,
        2,
    )
    h_ls_parts = []
    for idx in idx_pdus:
        params = PuschParamsList[idx]
        dbg = (
            rxDataList[idx].dbg_chest
            if hasattr(rxDataList[idx], "dbg_chest") and rxDataList[idx].dbg_chest
            else struct()
        )
        h_ls_list = getattr(
            dbg,
            "H_LS_est",
            [np.zeros((np.asarray(Xtf).shape[0], params.nl, np.asarray(Xtf).shape[2]))],
        )
        slices = [
            np.asarray(h_ls, dtype=np.complex64)[dmrs_re, :, :] for h_ls in h_ls_list
        ]
        h_ls_parts.append(slices[0] if len(slices) == 1 else np.stack(slices, axis=-1))
    return np.concatenate(h_ls_parts, axis=1)


def _padded_bit_vector(bits):
    np = _import_numpy()
    bit_vec = np.asarray(bits, dtype=np.uint8).reshape(-1)
    remainder = bit_vec.size % 32
    if remainder:
        bit_vec = np.pad(bit_vec, (0, 32 - remainder))
    return bit_vec


def _allocated_sc_indices(PuschParams):
    np = _import_numpy()
    start_sc = (int(PuschParams.startPrb) - 1) * 12
    nSc = int(PuschParams.nPrb) * 12
    return np.arange(start_sc, start_sc + nSc)


def _h_est_for_h5(H_est, PuschParams):
    np = _import_numpy()
    idx_re = _allocated_sc_indices(PuschParams)
    if len(H_est) > 1:
        return np.stack(
            [np.asarray(h_pos, dtype=np.complex64)[:, :, idx_re] for h_pos in H_est],
            axis=-1,
        )
    h_est = np.asarray(H_est[0], dtype=np.complex64)
    return h_est[:, :, idx_re]


def _x_est_for_h5(X_est, PuschParams):
    np = _import_numpy()
    idx_re = _allocated_sc_indices(PuschParams)
    x_est = np.asarray(X_est, dtype=np.complex64)
    return x_est[idx_re, :, :]


def _ree_for_h5(Ree, PuschParams):
    np = _import_numpy()
    idx_re = _allocated_sc_indices(PuschParams)
    ree = np.asarray(Ree)
    ree = ree.astype(np.complex64) if np.iscomplexobj(ree) else ree.astype(np.float32)
    if ree.ndim == 3:
        ree = ree[:, idx_re, :]
    else:
        ree = ree[:, idx_re]
    # MATLAB drops the complex class when this reference covariance is
    # exactly real.  Preserve that schema distinction instead of writing an
    # HDF5 ``re``/``im`` compound with an all-zero imaginary component.
    # MATLAB also writes multi-layer covariance as real when every imaginary
    # component is exactly zero.  Do not use a numerical tolerance here:
    # nonzero residuals preserve MATLAB's complex HDF5 schema.
    if not np.iscomplexobj(ree) or np.all(np.imag(ree) == 0):
        return np.real(ree).astype(np.float32)
    return ree


def _eq_coef_for_h5(eqCoef, PuschParams):
    np = _import_numpy()
    idx_re = _allocated_sc_indices(PuschParams)
    eq = np.asarray(eqCoef, dtype=np.complex64)
    if eq.ndim == 4:
        return eq[:, :, :, idx_re]
    if eq.ndim == 3:
        eq = eq[:, :, idx_re]
        return eq.reshape(1, eq.shape[0], eq.shape[1], eq.shape[2])
    return eq


def _eq_output_llrs_for_h5(LLR_demap, PuschParams):
    np = _import_numpy()
    qam = int(PuschParams.qam)
    llr = np.asarray(LLR_demap, dtype=np.float64)
    out = np.zeros((8, llr.shape[1], llr.shape[2], llr.shape[3]), dtype=np.float64)
    out[:qam, :, :, :] = llr
    return fp16nv(out, getattr(PuschParams, "fp16AlgoSel", 2)).astype(np.float32)


def _expanded_derate_cbs(derateCbs, PuschParams):
    np = _import_numpy()
    derate = np.asarray(derateCbs, dtype=np.float32)
    if derate.size == 0:
        return np.zeros((0, 0), dtype=np.float32)
    C = derate.shape[1]
    zc_prefix = np.zeros((2 * int(PuschParams.Zc), C), dtype=np.float32)
    tail_len = max(
        0, 3 * int(PuschParams.K) - 2 * int(PuschParams.Zc) - derate.shape[0]
    )
    zc_tail = np.zeros((tail_len, C), dtype=np.float32)
    return np.vstack((zc_prefix, derate, zc_tail))


def _derate_indices_for_h5(derateCbsIndices, derateCbsIndicesSizes):
    np = _import_numpy()
    indices = np.asarray(derateCbsIndices, dtype=np.uint32)
    sizes = np.asarray(derateCbsIndicesSizes, dtype=np.int64).reshape(-1)
    out = []
    for c, size in enumerate(sizes):
        out.append(indices[: int(size), c])
    if not out:
        return np.zeros((0, 0), dtype=np.uint32)
    return np.concatenate(out).astype(np.uint32).reshape(-1, 1)


def _packed_padded_bits(bits):
    np = _import_numpy()
    bit_vec = np.asarray(bits, dtype=np.uint8).reshape(-1)
    remainder = bit_vec.size % 32
    if remainder:
        bit_vec = np.pad(bit_vec, (0, 32 - remainder))
    return uint8_convert(bit_vec, 0).reshape(1, -1)


def _complex_fp16nv_for_h5(values, fp16AlgoSel):
    np = _import_numpy()
    arr = np.asarray(values)
    real_part = fp16nv(np.real(arr), fp16AlgoSel)
    imag_part = fp16nv(np.imag(arr), fp16AlgoSel)
    return (real_part + 1j * imag_part).astype(np.complex64)


def _write_transmitted_ue_xtf_debug(h5_file, puschTable) -> None:
    np = _import_numpy()
    SimCtrl = getattr(puschTable, "SimCtrl", struct())
    genTV = getattr(SimCtrl, "genTV", struct())
    if not (
        getattr(SimCtrl, "enable_snapshot_gNB_UE_into_SimCtrl", 0)
        and getattr(genTV, "enable_logging_tx_Xtf", 0)
    ):
        return
    snapshot = getattr(SimCtrl, "gNBUE_snapshot", struct())
    for idx_ue, ue in enumerate(getattr(snapshot, "UE", [])):
        X_tf_transmitted_from_UE = getattr(
            getattr(getattr(ue, "Phy", struct()), "tx", struct()), "Xtf", None
        )
        if X_tf_transmitted_from_UE is not None:
            hdf5_write_nv(
                h5_file,
                f"X_tf_transmitted_from_UE_{idx_ue}",
                np.asarray(_tensor_to_numpy(X_tf_transmitted_from_UE)).astype(
                    np.complex128, copy=False
                ),
            )


def _write_static_schema_placeholders(
    h5_file, PuschParams, Xtf, rxData, puschTable
) -> None:
    np = _import_numpy()
    hdf5_write_nv(
        h5_file,
        "Ree_inv_ULPIA_input",
        np.zeros((12, np.asarray(Xtf).shape[2], PuschParams.nPrb), dtype=np.float32),
    )
    hdf5_write_nv(h5_file, "RxxInv", np.ones((1, 1), dtype=np.float32))
    mu = int(getattr(PuschParams, "mu", 1))
    static_chest = derive_chest_mmse_coeff(mu, 0.4375e-6)
    hdf5_write_nv(
        h5_file,
        "ShiftSeq",
        np.asarray(
            getattr(puschTable, "shiftSeq", static_chest.shiftSeq), dtype=np.complex64
        ).reshape(-1, 1),
        "fp16",
    )
    hdf5_write_nv(
        h5_file,
        "ShiftSeq4",
        np.asarray(
            getattr(puschTable, "shiftSeq4", static_chest.shiftSeq4), dtype=np.complex64
        ).reshape(-1, 1),
        "fp16",
    )
    hdf5_write_nv(
        h5_file,
        "UnShiftSeq",
        np.asarray(
            getattr(puschTable, "unShiftSeq", static_chest.unShiftSeq),
            dtype=np.complex64,
        ).reshape(-1, 1),
        "fp16",
    )
    hdf5_write_nv(
        h5_file,
        "UnShiftSeq4",
        np.asarray(
            getattr(puschTable, "unShiftSeq4", static_chest.unShiftSeq4),
            dtype=np.complex64,
        ).reshape(-1, 1),
        "fp16",
    )
    hdf5_write_nv(
        h5_file,
        "WFreq",
        np.stack(
            (puschTable.W_middle, puschTable.W_lower, puschTable.W_upper), axis=2
        ).astype(np.float32),
    )
    hdf5_write_nv(
        h5_file,
        "WFreq4",
        np.stack(
            (puschTable.W4_middle, puschTable.W4_lower, puschTable.W4_upper), axis=2
        ).astype(np.float32),
    )
    wfreq_small = np.zeros((37, 18, 3), dtype=np.float32)
    for idx, mat in enumerate((puschTable.W1, puschTable.W2, puschTable.W3)):
        mat = np.asarray(mat, dtype=np.float32)
        wfreq_small[: mat.shape[0], : mat.shape[1], idx] = mat
    hdf5_write_nv(h5_file, "WFreqSmall", wfreq_small)
    if (
        int(
            getattr(
                getattr(puschTable, "SimCtrl", struct()).alg, "ChEst_alg_selector", 1
            )
        )
        == 2
    ):
        _write_pusch_rkhs(
            h5_file,
            puschTable.push_rkhs_tables,
            getattr(puschTable.SimCtrl, "fp16AlgoSel", 2),
        )
    hdf5_write_nv(
        h5_file,
        "dmrsSymbIdxs",
        np.asarray(PuschParams.symIdx_dmrs, dtype=np.float64).reshape(1, -1),
    )
    sim_ctrl = getattr(puschTable, "SimCtrl", struct())
    selector = int(getattr(getattr(sim_ctrl, "alg", struct()), "ChEst_alg_selector", 1))
    log_chest_debug = int(
        getattr(
            getattr(sim_ctrl, "genTV", struct()), "enable_logging_dbg_pusch_chest", 0
        )
    )
    if selector == 1 and log_chest_debug:
        _write_chest_delay_refs(
            h5_file=h5_file, suffix=0, PuschParams=PuschParams, Xtf=Xtf, rxData=rxData
        )
    _write_cfo_buffer_refs(
        h5_file=h5_file, suffix=0, PuschParams=PuschParams, rxData=rxData
    )
    uci_payloads, uci_dtxs, uci_crc_flags, ref_offsets = _uci_payload_buffers(
        PuschParams, rxData
    )
    first_harq_uci_cb = _first_harq_uci_cb(rxData)
    if first_harq_uci_cb >= 0:
        hdf5_write_nv(
            h5_file,
            "reference_firstHarqUciCb",
            np.asarray([[first_harq_uci_cb]], dtype=np.uint32),
        )
    if uci_payloads.size:
        hdf5_write_nv(
            h5_file,
            "reference_uciPayloads",
            uci_payloads.reshape(-1, 1).astype(np.uint8),
        )
        hdf5_write_nv(
            h5_file, "reference_uciDTXs", uci_dtxs.reshape(-1, 1).astype(np.uint8)
        )
        hdf5_write_nv(
            h5_file,
            "reference_uciCrcFlags",
            uci_crc_flags.reshape(-1, 1).astype(np.uint8),
        )
    hdf5_write_nv(
        h5_file,
        "reference_uciCsi1DetStatus",
        np.asarray([[getattr(rxData, "csi1DetStatus", 0)]], dtype=np.uint8),
    )
    hdf5_write_nv(
        h5_file,
        "reference_uciCsi2DetStatus",
        np.asarray([[getattr(rxData, "csi2DetStatus", 0)]], dtype=np.uint8),
    )
    hdf5_write_nv(
        h5_file,
        "reference_uciHarqDetStatus",
        np.asarray([[getattr(rxData, "harqDetStatus", 0)]], dtype=np.uint8),
    )
    hdf5_write_nv(
        h5_file, "ue_refBufferOffsets", _ue_ref_buffer_offsets_scalar(ref_offsets)
    )


def _write_chest_delay_refs(h5_file, suffix, PuschParams, Xtf, rxData) -> None:
    np = _import_numpy()
    dbg = (
        rxData.dbg_chest
        if hasattr(rxData, "dbg_chest") and rxData.dbg_chest
        else struct()
    )
    h_ls_list = getattr(
        dbg,
        "H_LS_est",
        [
            np.zeros(
                (np.asarray(Xtf).shape[0], PuschParams.nl, np.asarray(Xtf).shape[2])
            )
        ],
    )
    dmrs_re = np.arange(
        (PuschParams.startPrb - 1) * 12,
        (PuschParams.startPrb + PuschParams.nPrb - 1) * 12,
        2,
    )
    h_ls_slices = [
        np.asarray(h_ls, dtype=np.complex64)[dmrs_re, :, :] for h_ls in h_ls_list
    ]
    h_ls_save = (
        h_ls_slices[0] if len(h_ls_slices) == 1 else np.stack(h_ls_slices, axis=-1)
    )
    hdf5_write_nv(
        h5_file, f"reference_ChEst_w_delay_est_H_LS_est_save{suffix}", h_ls_save
    )
    hdf5_write_nv(
        h5_file,
        f"reference_ChEst_w_delay_est_R1{suffix}",
        np.asarray(getattr(dbg, "R1", np.asarray([0])), dtype=np.complex64).reshape(
            -1, 1
        ),
    )
    hdf5_write_nv(
        h5_file,
        f"reference_ChEst_w_delay_est_delay_mean{suffix}",
        np.asarray(
            getattr(dbg, "delay_mean", np.asarray([0])), dtype=np.float32
        ).reshape(-1, 1),
    )
    hdf5_write_nv(
        h5_file,
        f"reference_ChEst_w_delay_est_shiftSeq{suffix}",
        np.asarray(getattr(dbg, "shiftSeq", np.zeros(48)), dtype=np.complex64).reshape(
            -1, 1
        ),
    )
    hdf5_write_nv(
        h5_file,
        f"reference_ChEst_w_delay_est_shiftSeq4{suffix}",
        np.asarray(getattr(dbg, "shiftSeq4", np.zeros(24)), dtype=np.complex64).reshape(
            -1, 1
        ),
    )
    hdf5_write_nv(
        h5_file,
        f"reference_ChEst_w_delay_est_unShiftSeq{suffix}",
        np.asarray(
            getattr(dbg, "unShiftSeq", np.zeros(97)), dtype=np.complex64
        ).reshape(-1, 1),
    )
    hdf5_write_nv(
        h5_file,
        f"reference_ChEst_w_delay_est_unShiftSeq4{suffix}",
        np.asarray(
            getattr(dbg, "unShiftSeq4", np.zeros(49)), dtype=np.complex64
        ).reshape(-1, 1),
    )


def _write_cfo_buffer_refs(h5_file, suffix, PuschParams, rxData) -> None:
    np = _import_numpy()
    if int(getattr(PuschParams, "enableWeightedAverageCfo", 0)):
        # Fast-mode computation may keep this state in single precision, but
        # the public TV schema remains a MATLAB-fidelity boundary.  Preserve
        # MATLAB's real/complex class while promoting the serialized value to
        # double precision (the initial history is real; later state is complex).
        raw_buffer = np.asarray(getattr(PuschParams, "foCompensationBuffer", 1.0))
        raw_buffer_output = np.asarray(
            getattr(rxData, "foCompensationBufferOutput", [[1.0]])
        )
        fo_buffer = raw_buffer.astype(
            np.complex128 if np.iscomplexobj(raw_buffer) else np.float64
        ).reshape(1, 1)
        fo_buffer_output = raw_buffer_output.astype(
            np.complex128 if np.iscomplexobj(raw_buffer_output) else np.float64
        ).reshape(1, 1)
    else:
        fo_buffer = np.asarray(
            getattr(PuschParams, "foCompensationBuffer", 1.0), dtype=np.float64
        ).reshape(1, 1)
        fo_buffer_output = np.asarray([[1.0]], dtype=np.float64)
    hdf5_write_nv(h5_file, f"reference_foCompensationBuffer{suffix}", fo_buffer)
    hdf5_write_nv(
        h5_file, f"reference_foCompensationBufferOutput{suffix}", fo_buffer_output
    )


def _ue_ref_buffer_offsets_scalar(values=None):
    if values is None:
        values = {}
    return compound_scalar(
        [
            (
                "harqPayloadByteOffset",
                "<u4",
                int(values.get("harqPayloadByteOffset", 0)),
            ),
            ("nHarqBytes", "<u4", int(values.get("nHarqBytes", 0))),
            ("harqCrcFlagOffset", "<u4", int(values.get("harqCrcFlagOffset", 0))),
            (
                "csi1PayloadByteOffset",
                "<u4",
                int(values.get("csi1PayloadByteOffset", 0)),
            ),
            ("nCsi1Bytes", "<u4", int(values.get("nCsi1Bytes", 0))),
            ("csi1CrcFlagOffset", "<u4", int(values.get("csi1CrcFlagOffset", 0))),
            (
                "csi2PayloadByteOffset",
                "<u4",
                int(values.get("csi2PayloadByteOffset", 0)),
            ),
            ("nCsi2Bytes", "<u4", int(values.get("nCsi2Bytes", 0))),
            ("csi2CrcFlagOffset", "<u4", int(values.get("csi2CrcFlagOffset", 0))),
        ]
    )


def _uci_payload_buffers(PuschParams, rxData):
    np = _import_numpy()
    payload_bytes = []
    crc_flags = []
    offsets = {
        "harqPayloadByteOffset": 0,
        "nHarqBytes": 0,
        "harqCrcFlagOffset": 0,
        "csi1PayloadByteOffset": 0,
        "nCsi1Bytes": 0,
        "csi1CrcFlagOffset": 0,
        "csi2PayloadByteOffset": 0,
        "nCsi2Bytes": 0,
        "csi2CrcFlagOffset": 0,
    }
    n_uci_payload_bytes = 0
    n_pol_uci_segs = 0

    def append_payload(name, bits, n_bits, crc_flag) -> None:
        nonlocal n_uci_payload_bytes, n_pol_uci_segs
        n_bits = int(n_bits)
        if n_bits <= 0:
            return
        n_bytes = int(np.ceil(n_bits / 8))
        offsets[f"{name}PayloadByteOffset"] = n_uci_payload_bytes
        offsets[f"n{name[0].upper() + name[1:]}Bytes"] = n_bytes
        if n_bits > 11:
            offsets[f"{name}CrcFlagOffset"] = n_pol_uci_segs
            crc_flags.append(int(crc_flag))
            n_pol_uci_segs += 1
        bit_values = np.asarray(bits, dtype=np.uint8).reshape(-1)
        bit_values = np.concatenate(
            (bit_values[:n_bits], np.zeros(n_bytes * 8 - n_bits, dtype=np.uint8))
        )
        for byte_idx in range(n_bytes):
            byte = 0
            for bit_idx in range(8):
                byte += int(bit_values[byte_idx * 8 + bit_idx]) * (1 << bit_idx)
            payload_bytes.append(byte)
        n_uci_payload_bytes += n_bytes

    append_payload(
        name="harq",
        bits=getattr(rxData, "harq_uci_est", []),
        n_bits=getattr(PuschParams, "harqAckBitLength", 0),
        crc_flag=getattr(rxData, "harqCrcFlag", 0),
    )
    append_payload(
        name="csi1",
        bits=getattr(rxData, "csi1_uci_est", []),
        n_bits=getattr(PuschParams, "csiPart1BitLength", 0),
        crc_flag=getattr(rxData, "csi1CrcFlag", 0),
    )
    append_payload(
        name="csi2",
        bits=getattr(rxData, "csi2_uci_est", []),
        n_bits=getattr(
            rxData, "nBitsCsi2", np.sum(getattr(PuschParams, "csiPart2BitLength", 0))
        ),
        crc_flag=getattr(rxData, "csi2CrcFlag", 0),
    )
    if not crc_flags:
        crc_flags = [0]
    dtxs = [
        int(getattr(rxData, "harqDTX", 0)),
        int(getattr(rxData, "csi1DTX", 0)),
        int(getattr(rxData, "csi2DTX", 0)),
    ]
    return (
        np.asarray(payload_bytes, dtype=np.uint8),
        np.asarray(dtxs, dtype=np.uint8),
        np.asarray(crc_flags, dtype=np.uint8),
        offsets,
    )


def _first_harq_uci_cb(rxData):
    np = _import_numpy()
    harq_uci_est = np.asarray(
        getattr(rxData, "harq_uci_est", []), dtype=np.uint8
    ).reshape(-1)
    if harq_uci_est.size == 0:
        return -1
    return 0


def _gnb_pars_scalar(
    PuschParamsList,
    carrier,
    Xtf,
    UegList=None,
    ch_est_alg_selector=1,
    list_length=8,
    enable_csi_p2_fapi_v3=0,
    enable_static_dynamic_beamforming=0,
    enable_rssi_measurement=1,
    enable_early_harq=1,
    ldpc_max_num_itr=10,
    ldpc_dmi_method="LUT_spef",
    n_csi2_maps=4,
    csi2_map_sizes=(2, 3, 2, 2),
    csi2_map_starts=(0, 4, 12, 16),
    csi2_map_buffer=(5, 5, 4, 4, 4, 8, 10, 5, 2, 11, 20, 8, 8, 8, 3, 3, 5, 7, 8, 11),
):
    np = _import_numpy()
    PuschParams = PuschParamsList[0]
    if UegList is not None:
        num_bbu_layers = int(getattr(UegList[-1], "nlUeg", 1))
    else:
        num_bbu_layers = max(int(getattr(p, "nl", 1)) for p in PuschParamsList)
    return compound_scalar(
        [
            ("nUserGroups", "<f8", float(len(UegList) if UegList is not None else 1)),
            ("mu", "<u4", carrier.mu),
            ("nRx", "<u4", np.asarray(Xtf).shape[2]),
            ("nPrb", "<u4", carrier.N_grid_size_mu),
            ("cellId", "<u4", carrier.N_ID_CELL),
            ("slotNumber", "<u4", PuschParams.slotNumber),
            ("numTb", "<u4", len(PuschParamsList)),
            ("enableEarlyHarq", "u1", int(enable_early_harq)),
            ("enableCfoCorrection", "u1", int(PuschParams.enableCfoCorrection)),
            ("enableCfoEstimation", "u1", int(PuschParams.enableCfoEstimation)),
            (
                "enableWeightedAverageCfo",
                "u1",
                int(PuschParams.enableWeightedAverageCfo),
            ),
            ("enableToEstimation", "u1", int(PuschParams.enableToEstimation)),
            ("enableToCorrection", "u1", int(PuschParams.enableToCorrection)),
            ("TdiMode", "u1", int(PuschParams.TdiMode)),
            ("enableDftSOfdm", "u1", int(PuschParams.enableTfPrcd)),
            ("enableRssiMeasurement", "u1", int(enable_rssi_measurement)),
            ("enableSinrMeasurement", "u1", int(PuschParams.enableSinrMeas)),
            (
                "enable_static_dynamic_beamforming",
                "u1",
                int(enable_static_dynamic_beamforming),
            ),
            ("ldpcEarlyTermination", "<u4", 0),
            ("ldpcAlgoIndex", "<u4", 0),
            ("ldpcFlags", "<u4", 2),
            ("ldpcUseHalf", "<u4", 1),
            ("numBbuLayers", "<u4", num_bbu_layers),
            ("ldpcMaxNumItr", "u1", int(ldpc_max_num_itr)),
            (
                "ldpcMaxNumItrAlgIdx",
                "u1",
                {"fixed": 0, "LUT_spef": 1, "per_UE": 2, "ML": 3}[ldpc_dmi_method],
            ),
            ("dmrsChEstAlgIdx", "u1", int(ch_est_alg_selector)),
            ("enablePerPrgChEst", "u1", int(PuschParams.enable_prg_chest)),
            ("eqCoeffAlgoIdx", "u1", _eq_coeff_algo_idx(PuschParams)),
            ("listLength", "u1", int(list_length)),
            ("enableCsiP2Fapiv3", "u1", int(enable_csi_p2_fapi_v3)),
            ("nCsi2Maps", "<u2", n_csi2_maps),
            (
                "csi2Maps_sumOfPrmSizes",
                "u1",
                np.asarray(csi2_map_sizes).reshape(-1, order="F").tolist(),
            ),
            (
                "csi2Maps_bufferStartIdxs",
                "<u4",
                np.asarray(csi2_map_starts).reshape(-1, order="F").tolist(),
            ),
            (
                "csi2Maps_buffer",
                "<u2",
                np.asarray(csi2_map_buffer).reshape(-1, order="F").tolist(),
            ),
        ]
    )


def _uegrp_pars_scalar(PuschParams):
    dmrs_mask = sum(1 << (idx - 1) for idx in PuschParams.symIdx_dmrs)
    rssi_mask = dmrs_mask
    return compound_scalar(
        [
            ("nUes", "<u2", 1),
            ("UePrmIdxs", "<u2", 0),
            ("startPrb", "<u2", PuschParams.startPrb - 1),
            ("nPrb", "<u2", PuschParams.nPrb),
            ("StartSymbolIndex", "u1", PuschParams.StartSymbolIndex),
            ("NrOfSymbols", "u1", PuschParams.NrOfSymbols),
            ("prgSize", "<u2", PuschParams.prgSize),
            ("enablePerPrgChEst", "<u2", PuschParams.enable_prg_chest),
            ("dmrsSymLocBmsk", "<u2", dmrs_mask),
            ("rssiSymLocBmsk", "<u2", rssi_mask),
            (
                "nUplinkStreams",
                "<f8",
                float(getattr(PuschParams, "nRx", PuschParams.maxLayers)),
            ),
        ]
    )


def _uegrp_pars_array(UegList, PuschParamsList):
    np = _import_numpy()
    max_nues = max((len(getattr(ueg, "idxPdu", [])) for ueg in UegList), default=1)
    if max_nues <= 1:
        rows = []
        for idxUeg, ueg in enumerate(UegList):
            idx_pdus = list(getattr(ueg, "idxPdu", [idxUeg]))
            first_idx = int(idx_pdus[0])
            row = _uegrp_pars_scalar(PuschParamsList[first_idx]).copy()
            row["nUes"] = len(idx_pdus)
            row["UePrmIdxs"] = first_idx
            rows.append(row)
        return _compound_array(rows)

    ueg_lengths = [len(getattr(ueg, "idxPdu", [])) for ueg in UegList]
    if len(set(ueg_lengths)) > 1:
        import h5py  # type: ignore[import-not-found]

        ue_prm_idxs_dtype = h5py.vlen_dtype(np.dtype("<u2"))
    else:
        ue_prm_idxs_dtype = ("<u2", (max_nues,))
    dtype = np.dtype(
        [
            ("nUes", "<u2"),
            ("UePrmIdxs", *ue_prm_idxs_dtype)
            if isinstance(ue_prm_idxs_dtype, tuple)
            else ("UePrmIdxs", ue_prm_idxs_dtype),
            ("startPrb", "<u2"),
            ("nPrb", "<u2"),
            ("StartSymbolIndex", "u1"),
            ("NrOfSymbols", "u1"),
            ("prgSize", "<u2"),
            ("enablePerPrgChEst", "<u2"),
            ("dmrsSymLocBmsk", "<u2"),
            ("rssiSymLocBmsk", "<u2"),
            ("nUplinkStreams", "<f8"),
        ]
    )
    out = np.zeros((len(UegList),), dtype=dtype)
    for idxUeg, ueg in enumerate(UegList):
        idx_pdus = [int(idx) for idx in getattr(ueg, "idxPdu", [idxUeg])]
        first_idx = idx_pdus[0]
        PuschParams = PuschParamsList[first_idx]
        dmrs_mask = sum(1 << (idx - 1) for idx in PuschParams.symIdx_dmrs)
        out[idxUeg]["nUes"] = len(idx_pdus)
        if len(set(ueg_lengths)) > 1:
            out[idxUeg]["UePrmIdxs"] = np.asarray(idx_pdus, dtype=np.uint16)
        else:
            out[idxUeg]["UePrmIdxs"][: len(idx_pdus)] = idx_pdus
        out[idxUeg]["startPrb"] = PuschParams.startPrb - 1
        out[idxUeg]["nPrb"] = PuschParams.nPrb
        out[idxUeg]["StartSymbolIndex"] = PuschParams.StartSymbolIndex
        out[idxUeg]["NrOfSymbols"] = PuschParams.NrOfSymbols
        out[idxUeg]["prgSize"] = PuschParams.prgSize
        out[idxUeg]["enablePerPrgChEst"] = PuschParams.enable_prg_chest
        out[idxUeg]["dmrsSymLocBmsk"] = dmrs_mask
        out[idxUeg]["rssiSymLocBmsk"] = dmrs_mask
        out[idxUeg]["nUplinkStreams"] = float(
            getattr(PuschParams, "nRx", PuschParams.maxLayers)
        )
    return out


def _compound_array(rows):
    np = _import_numpy()
    arrays = [np.asarray(row).reshape(-1) for row in rows]
    if not arrays:
        return np.asarray([], dtype=[])
    return np.concatenate(arrays)


def _tb_pars_scalar(PuschParams):
    np = _import_numpy()
    dmrs_mask = sum(1 << (idx - 1) for idx in PuschParams.symIdx_dmrs)
    return compound_scalar(
        [
            ("nRnti", "<u4", PuschParams.n_rnti),
            ("numLayers", "<u4", PuschParams.nl),
            ("startSym", "<u4", PuschParams.StartSymbolIndex),
            ("numSym", "<u4", PuschParams.NrOfSymbols),
            ("userGroupIndex", "<u4", PuschParams.idxUeg),
            ("dataScramId", "<u4", PuschParams.N_id),
            ("mcsTableIndex", "<u4", PuschParams.mcsTable),
            ("mcsIndex", "<u4", PuschParams.mcsIndex),
            ("rv", "<u4", PuschParams.rvIdx),
            ("ndi", "<u4", int(PuschParams.newDataIndicator)),
            ("nTbByte", "<u4", int(np.ceil(PuschParams.TBS / 8))),
            ("nCb", "<u4", PuschParams.C),
            ("I_LBRM", "u1", PuschParams.I_LBRM),
            ("maxLayers", "u1", PuschParams.maxLayers),
            ("maxQm", "u1", PuschParams.maxQm),
            ("n_PRB_LBRM", "<u2", PuschParams.n_PRB_LBRM),
            ("qamModOrder", "u1", PuschParams.qam),
            ("targetCodeRate", "<u2", int(round(PuschParams.codeRate * 10))),
            ("nBitsHarq", "<u2", PuschParams.harqAckBitLength),
            ("nBitsCsi1", "<u2", PuschParams.csiPart1BitLength),
            ("pduBitmap", "<u2", PuschParams.pduBitmap),
            ("alphaScaling", "u1", PuschParams.alphaScaling),
            ("betaOffsetHarqAck", "u1", PuschParams.betaOffsetHarqAck),
            ("betaOffsetCsi1", "u1", PuschParams.betaOffsetCsi1),
            ("betaOffsetCsi2", "u1", PuschParams.betaOffsetCsi2),
            (
                "nPart1Prms",
                "u1",
                _pad_list(getattr(PuschParams, "calcCsi2Size_nPart1Prms", []), 16),
            ),
            (
                "prmSizes",
                "u1",
                _pad_list(getattr(PuschParams, "calcCsi2Size_prmSizes", []), 64),
            ),
            (
                "prmOffsets",
                "<u2",
                _pad_list(getattr(PuschParams, "calcCsi2Size_prmOffsets", []), 64),
            ),
            (
                "csi2sizeMapIdx",
                "<u2",
                _pad_list(getattr(PuschParams, "calcCsi2Size_csi2MapIdx", []), 16),
            ),
            ("nCsi2Reports", "<u2", PuschParams.nCsi2Reports),
            ("flagCsiPart2", "<u2", PuschParams.flagCsiPart2),
            ("rankBitOffset", "u1", PuschParams.rankBitOffset),
            ("rankBitSize", "u1", PuschParams.rankBitSize),
            ("dmrsAddlPosition", "<u4", PuschParams.AdditionalPosition),
            ("dmrsMaxLength", "<u4", PuschParams.maxLength),
            ("dmrsScramId", "<u4", PuschParams.N_dmrs_id),
            ("nSCID", "<u4", PuschParams.n_scid),
            ("dmrsPortBmsk", "<u4", sum(1 << (p - 1) for p in PuschParams.portIdx)),
            ("dmrsSymLocBmsk", "<u4", dmrs_mask),
            ("rssiSymLocBmsk", "<u4", dmrs_mask),
            ("numDmrsCdmGrpsNoData", "u1", PuschParams.numDmrsCdmGrpsNoData),
            ("DTXthreshold", "<f4", PuschParams.DTXthreshold),
            ("enableTfPrcd", "u1", int(PuschParams.enableTfPrcd)),
            ("puschIdentity", "u1", PuschParams.puschIdentity),
            ("N_slot_frame", "u1", PuschParams.N_slot_frame),
            ("N_symb_slot", "u1", PuschParams.N_symb_slot),
            ("groupOrSequenceHopping", "u1", PuschParams.groupOrSequenceHopping),
            (
                "lowPaprGroupNumber",
                "u1",
                int(
                    np.asarray(
                        _tensor_to_numpy(
                            getattr(PuschParams, "lowPaprGroupNumber", [0])
                        )
                    ).reshape(-1)[0]
                ),
            ),
            (
                "lowPaprSequenceNumber",
                "<u2",
                int(
                    np.asarray(
                        _tensor_to_numpy(
                            getattr(PuschParams, "lowPaprSequenceNumber", [0])
                        )
                    ).reshape(-1)[0]
                ),
            ),
            ("foForgetCoeff", "<f4", PuschParams.foForgetCoeff),
            ("ldpcEarlyTerminationPerUe", "<f4", PuschParams.ldpcEarlyTerminationPerUe),
            ("ldpcMaxNumItrPerUe", "<f4", PuschParams.ldpcMaxNumItrPerUe),
        ]
    )


def _pad_list(values, length):
    vals = list(values) if values is not None else []
    # yamlmatlab represents a MATLAB cell array of scalar parameters as
    # ``[[x], [y], ...]``.  The cuPHY compound field stores the scalar cell
    # contents, matching MATLAB's row-vector assignment.
    vals = [
        value[0] if isinstance(value, (list, tuple)) and len(value) == 1 else value
        for value in vals
    ]
    vals = vals[:length]
    return vals + [0] * (length - len(vals))


def _import_numpy():
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run native PUSCH detection") from exc
    return np


__all__ = ["saveTV_polar_debug", "saveTV_pusch_cuphy"]
