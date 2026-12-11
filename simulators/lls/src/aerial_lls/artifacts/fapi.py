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

"""Canonical aerial_lls translation of ``nr_matlab/test/saveTV_FAPI.m``.

Keep the main writer in the same section order as MATLAB so FAPI artifact
reviews can compare the two implementations directly.

This module owns FAPI serialization.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import torch

from aerial_lls.artifacts.policy import artifact_h5_path, fapi_artifact_stem
from aerial_lls.artifacts.serialization.force1d_array import force1dArray
from aerial_lls.artifacts.serialization.hdf5_write_nv import (
    compound_scalar,
    create_h5_file,
    hdf5_write_nv,
    uint8_convert,
)
from aerial_lls.artifacts.serialization.sinr_quantization import (
    quantize_post_eq_sinr,
    quantize_sinr,
    quantize_sinr_ehq,
)
from aerial_lls.fronthaul.fp16 import fp16nv
from aerial_lls.fronthaul.oranCompress import oranCompress
from aerial_lls.fronthaul.oranFL2FX import oranFL2FX
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.interop.matlab.yaml_io import WriteYaml
from aerial_lls.runtime.host_snapshot import tensor_to_numpy_snapshot


def _fapi_single_channel_flags(
    FAPIpdu: list[Any],
) -> tuple[bool, bool, bool]:
    """Determine whether the PDU list is exclusively BFW, SRS or PRACH."""
    pdu_types = [getattr(pdu, "type", None) for pdu in FAPIpdu]
    is_bfw_only_fapi = bool(pdu_types) and all(value == "bfw" for value in pdu_types)
    is_srs_only_fapi = bool(pdu_types) and all(value == "srs" for value in pdu_types)
    is_prach_only_fapi = bool(pdu_types) and all(
        value == "prach" for value in pdu_types
    )
    return is_bfw_only_fapi, is_srs_only_fapi, is_prach_only_fapi


def _write_fapi_downlink_remapping(
    h5File: Any,
    sim_is_uplink: int,
    Xtf_remap: Any,
    Xtf_remap_trsnzp: Any,
) -> None:
    """Write nonempty downlink remapping indices in their original order."""
    np = _import_numpy()
    if not sim_is_uplink:
        if np.asarray(Xtf_remap).size:
            hdf5_write_nv(h5File, "Xtf_remap", np.asarray(Xtf_remap, dtype=np.uint32))
        if np.asarray(Xtf_remap_trsnzp).size:
            hdf5_write_nv(
                h5File,
                "Xtf_remap_trsnzp",
                np.asarray(Xtf_remap_trsnzp, dtype=np.uint32),
            )


def _write_fapi_srs_channel_estimates(
    h5File: Any,
    srs_chest_database: Any,
) -> None:
    """Write captured SRS half-precision channel estimates and their metadata."""
    np = _import_numpy()
    if srs_chest_database is not None:
        for ue_index, temp in enumerate(srs_chest_database.srsChEstBuff):
            values = np.asarray(_terminal_host_tree(temp))
            estimate = fp16nv(values.real, 2) + 1j * fp16nv(values.imag, 2)
            hdf5_write_nv(
                h5File,
                f"srsChEstHalf{ue_index}",
                np.asarray(estimate, np.complex64),
                "fp16",
            )
            info = struct(
                nGnbAnt=np.uint32(values.shape[1]),
                nPrbGrps=np.uint32(values.shape[0]),
                nUeAnt=np.uint32(values.shape[2]),
                startPrbGrp=np.uint32(srs_chest_database.startPrbGrps[ue_index]),
                srsPrbGrpSize=np.uint32(srs_chest_database.prbGrpSize),
            )
            hdf5_write_nv(h5File, f"srsChEstInfo{ue_index}", info)


def _write_fapi_bfw_state(
    h5File: Any,
    Config: Any,
) -> None:
    """Write captured BFW weights and packed buffers with their original shapes."""
    np = _import_numpy()
    bfw_state = getattr(Config, "bfw", None)
    if isinstance(bfw_state, dict) and getattr(bfw_state, "bfwBuf", []):
        for group, weights in enumerate(bfw_state.bfwBuf):
            hdf5_write_nv(
                h5File,
                f"bfwUeGrp{group}",
                np.asarray(_terminal_host_tree(weights), np.complex64),
            )
            packed = np.asarray(
                _terminal_host_tree(bfw_state.bfwCompBuf[group]), np.uint8
            )
            packed = (
                packed[:, :, 0]
                if packed.ndim == 3 and packed.shape[-1] == 1
                else packed
            )
            hdf5_write_nv(h5File, f"bfwCompUeGrp{group}", packed)


def _write_fapi_pusch_ULPIA_inputs(
    h5File: Any,
    Config: Any,
    FAPIpdu: list[Any],
    genTV: Any,
    sim_is_uplink: int,
) -> None:
    """Write required PUSCH ULPIA inputs, then clear captured input buffers."""
    np = _import_numpy()
    has_pusch = any(pdu.type == "pusch" for pdu in FAPIpdu)
    if has_pusch:
        gen_tv_state = Config.SimCtrl.genTV
        x_ULPIA = getattr(gen_tv_state, "X_ULPIA_input", None)
        ree_inv_ULPIA = getattr(gen_tv_state, "Ree_inv_ULPIA_input", None)
        if (
            x_ULPIA is None
            or not np.asarray(_terminal_host_tree(x_ULPIA)).size
            or ree_inv_ULPIA is None
            or not np.asarray(_terminal_host_tree(ree_inv_ULPIA)).size
        ):
            raise RuntimeError(
                "PUSCH FAPI TV is missing ULPIA inputs; detPusch must pack "
                "them before saveTV_FAPI"
            )
        x_ULPIA_host = np.asarray(_terminal_host_tree(x_ULPIA), np.complex64)
        ree_inv_host = np.asarray(_terminal_host_tree(ree_inv_ULPIA), np.float32)
        x_ULPIA_fp16 = fp16nv(
            x_ULPIA_host.real, Config.SimCtrl.fp16AlgoSel
        ) + 1j * fp16nv(x_ULPIA_host.imag, Config.SimCtrl.fp16AlgoSel)
        hdf5_write_nv(
            h5File, "X_ULPIA_input_fp16", np.asarray(x_ULPIA_fp16, np.complex64), "fp16"
        )
        hdf5_write_nv(h5File, "Ree_inv_ULPIA_input", ree_inv_host)
        if not bool(getattr(genTV, "bypassComp", 0)):
            x_ULPIA_compressed, _ = oranCompress(
                x_ULPIA_host, sim_is_uplink, Config.SimCtrl
            )
            for iq_width, compressed in zip(
                np.atleast_1d(Config.SimCtrl.oranComp.iqWidth),
                x_ULPIA_compressed,
            ):
                hdf5_write_nv(
                    h5File,
                    f"X_ULPIA_input_cSamples_bfp{int(iq_width)}",
                    compressed.astype(np.uint8),
                )
    Config.SimCtrl.genTV.X_ULPIA_input = None
    Config.SimCtrl.genTV.Ree_inv_ULPIA_input = None


def _write_fapi_fronthaul_messages(
    h5File: Any,
    fhMsg: Any,
    fhMsg_new: Any,
) -> None:
    """Serialize normalized legacy and SE4/SE5 fronthaul message lists."""
    np = _import_numpy()
    hdf5_write_nv(h5File, "nMsg", np.array([[len(fhMsg)]], dtype=np.uint32))
    for idxMsg, msg in enumerate(fhMsg, start=1):
        saveMsg(h5File, msg, idxMsg, is_new=False)
    hdf5_write_nv(h5File, "nMsg_new", np.array([[len(fhMsg_new)]], dtype=np.uint32))
    for idxMsg, msg in enumerate(fhMsg_new, start=1):
        saveMsg(h5File, msg, idxMsg, is_new=True)


def _write_fapi_pdu_records(
    h5File: Any,
    FAPIpdu: list[Any],
    Config: Any,
    carrier: Any,
) -> None:
    """Write PDU count, numbered records and indication links in list order."""
    np = _import_numpy()
    hdf5_write_nv(h5File, "nPdu", np.array([[len(FAPIpdu)]], dtype=np.uint32))
    idxIndication = 1
    for idxPdu, pdu in enumerate(FAPIpdu, start=1):
        idxIndication = savePdu(
            h5File, pdu, idxPdu, Config.SimCtrl, idxIndication, carrier
        )


def _write_fapi_prach_preamble_indications(
    h5File: Any,
    payload: Any,
    count: int,
    indication_index: int,
    carrier: Any,
    control: Any,
) -> None:
    """Write detected preamble indices, timing advances and powers."""
    np = _import_numpy()
    if count:
        delays = np.asarray(payload.delay_time_det[:count])
        tc = 1 / (480e3 * 4096)
        mu = int(carrier.mu)
        hdf5_write_nv(
            h5File,
            f"IND{indication_index}_preambleIndex",
            _matrix(payload.prmbIdx_det[:count], np.uint32),
        )
        timing_advance = np.asarray(
            [_matlab_round(value) for value in delays / (16 * 64 * tc / 2**mu)]
        )
        hdf5_write_nv(
            h5File,
            f"IND{indication_index}_TimingAdvance",
            _matrix(timing_advance, np.uint32),
        )
        timing_advance_ns = np.asarray(
            [min(2005000, _matlab_round(value * 1e9)) for value in delays]
        )
        hdf5_write_nv(
            h5File,
            f"IND{indication_index}_TimingAdvanceNano",
            _matrix(timing_advance_ns, np.uint32),
        )
        preamble_power = (
            10 * np.log10(np.asarray(payload.peak_det[:count]))
            + 140
            - control.ul_gain_calibration
        ) * 1000
        preamble_power = np.asarray([_matlab_round(value) for value in preamble_power])
        hdf5_write_nv(
            h5File,
            f"IND{indication_index}_PreamblePwr",
            _matrix(preamble_power, np.uint32),
        )


def _apply_fapi_pucch_timing_advance(
    indication: Any,
    item: Any,
    fmt: int,
    payload: Any,
    dtx: int,
    carrier: Any,
) -> None:
    """Set timing advance when the format and payload make the estimate valid."""
    np = _import_numpy()
    payload_values = np.asarray(payload).reshape(-1)
    timing_valid = (fmt == 1 and payload_values.size and payload_values[0] != 2) or (
        fmt in (2, 3) and not dtx
    )
    if timing_valid:
        tc = 1 / (480e3 * 4096)
        timing = float(item.taEstMicroSec)
        indication.TimingAdvance = np.uint16(
            min(
                63,
                max(
                    0,
                    _matlab_round(timing * 1e-6 / (16 * 64 * tc / 2 ** int(carrier.mu)))
                    + 31,
                ),
            )
        )
        indication.TimingAdvanceNano = np.int16(
            min(16800, max(-16800, _matlab_round(1000 * timing)))
        )


def _apply_fapi_pucch_csi_fields(
    indication: Any,
    csi1: Any,
    csi2: Any,
    dtx: int,
) -> None:
    """Append present CSI CRC-status and bit-length fields in their original order."""
    np = _import_numpy()
    if csi1 is not None:
        indication.CsiPart1Crc = np.uint32(2 if dtx else 0)
        indication.CsiPart1BitLen = np.uint32(len(csi1))
    if csi2 is not None:
        indication.CsiPart2Crc = np.uint32(2 if dtx else 0)
        indication.CsiPart2BitLen = np.uint32(len(csi2))


def _write_fapi_pucch_uci_payloads(
    h5File: Any,
    indication_index: int,
    sr: Any,
    harq: Any,
    csi1: Any,
    csi2: Any,
) -> None:
    """Write present SR, HARQ and CSI payloads, preserving empty-array layout."""
    np = _import_numpy()
    for suffix, value in (
        ("SrPayload", sr),
        ("HarqPayload", harq),
        ("CsiPart1Payload", csi1),
        ("CsiPart2Payload", csi2),
    ):
        if value is not None:
            bits = np.asarray(value, np.uint32)
            bits = (
                np.zeros((0, 0), dtype=np.uint32)
                if bits.size == 0
                else bits.reshape(-1, 1)
            )
            hdf5_write_nv(h5File, f"IND{indication_index}_{suffix}", bits)


def saveTV_FAPI(
    genTV: Any,
    FAPIpdu: list[Any],
    Config: Any,
    X_tf_uncomp: Any,
    X_tf: Any,
    Xtf_remap: Any,
    Xtf_remap_trsnzp: Any,
    fhMsg: list[Any],
    fhMsg_new: list[Any],
    idxSlotInFrame: int,
    node: str,
    table: Any,
    sim_is_uplink: int,
    X_tf_prach_uncomp: Any = None,
    X_tf_prach: Any = None,
    X_tf_srs_uncomp: Any = None,
    X_tf_srs: Any = None,
    srs_chest_database: Any = None,
) -> None:
    if not FAPIpdu:
        return
    np = _import_numpy()
    # FAPI/HDF5 is an intentional terminal host boundary.  Numerical callers
    # keep tensors resident until this writer is entered.
    host_memo: dict[int, Any] = {}
    FAPIpdu = _terminal_host_tree(FAPIpdu, host_memo)
    X_tf_uncomp = _terminal_host_tree(X_tf_uncomp, host_memo)
    X_tf = _terminal_host_tree(X_tf, host_memo)
    Xtf_remap = _terminal_host_tree(Xtf_remap, host_memo)
    Xtf_remap_trsnzp = _terminal_host_tree(Xtf_remap_trsnzp, host_memo)
    X_tf_prach_uncomp = _terminal_host_tree(X_tf_prach_uncomp, host_memo)
    X_tf_prach = _terminal_host_tree(X_tf_prach, host_memo)
    X_tf_srs_uncomp = _terminal_host_tree(X_tf_srs_uncomp, host_memo)
    X_tf_srs = _terminal_host_tree(X_tf_srs, host_memo)
    fhMsg = _terminal_host_tree(fhMsg, host_memo)
    fhMsg_new = _terminal_host_tree(fhMsg_new, host_memo)
    tvDirName = Path(genTV.tvDirName)
    TVname = fapi_artifact_stem(genTV.TVname, node, idxSlotInFrame)

    if getattr(genTV, "FAPIyaml", 0):
        WriteYaml(
            tvDirName / f"{TVname}.yaml",
            _matlab_fapi_yaml_values(FAPIpdu),
        )

    h5File = create_h5_file(artifact_h5_path(tvDirName, TVname))
    try:
        # Global controls and cell configuration.
        carrier = Config.carrier
        hdf5_write_nv(h5File, "SFN", np.array([[carrier.idxFrame]], dtype=np.uint32))
        hdf5_write_nv(
            h5File,
            "BFPforCuphy",
            np.array([[Config.SimCtrl.BFPforCuphy]], dtype=np.uint32),
        )
        hdf5_write_nv(
            h5File,
            "FixedPointforCuphy",
            np.array([[Config.SimCtrl.FixedPointforCuphy]], dtype=np.uint32),
        )
        hdf5_write_nv(
            h5File, "fhMsgMode", np.array([[genTV.fhMsgMode]], dtype=np.uint32)
        )
        hdf5_write_nv(
            h5File, "Cell_Config", setCellConfig(carrier, Config.SimCtrl, sim_is_uplink)
        )
        # PRACH, precoding, digital-BF, algorithm, and CSI-map configuration.
        savePrachConfig(
            h5File=h5File,
            prach=getattr(Config, "prach", []),
            carrier=carrier,
            negTV=getattr(Config.SimCtrl, "negTV", struct(enable=0)),
        )
        savePrecodingMatrix(h5File, table, Config.SimCtrl)
        saveDigitalBeamformingTable(h5File, Config.SimCtrl)
        saveAlgConfig(h5File, Config.SimCtrl, FAPIpdu)
        saveCsi2MapPrms(h5File, Config.SimCtrl)
        # Per-PDU configuration, payloads, indications, and UL timelines.
        _write_fapi_pdu_records(
            h5File=h5File, FAPIpdu=FAPIpdu, Config=Config, carrier=carrier
        )
        if sim_is_uplink:
            _save_uplink_timeline_and_prach(
                h5File=h5File,
                SimCtrl=Config.SimCtrl,
                FAPIpdu=FAPIpdu,
                X_tf_prach_uncomp=X_tf_prach_uncomp,
                X_tf_prach=X_tf_prach,
            )

        is_bfw_only_fapi, is_srs_only_fapi, is_prach_only_fapi = (
            _fapi_single_channel_flags(FAPIpdu)
        )
        # Downlink remapping indices.
        _write_fapi_downlink_remapping(
            h5File=h5File,
            sim_is_uplink=sim_is_uplink,
            Xtf_remap=Xtf_remap,
            Xtf_remap_trsnzp=Xtf_remap_trsnzp,
        )
        # Captured SRS channel-estimate state.
        _write_fapi_srs_channel_estimates(h5File, srs_chest_database)

        # Captured BFW state.
        _write_fapi_bfw_state(h5File, Config)

        _write_fapi_pusch_ULPIA_inputs(
            h5File=h5File,
            Config=Config,
            FAPIpdu=FAPIpdu,
            genTV=genTV,
            sim_is_uplink=sim_is_uplink,
        )

        # Legacy and SE4/SE5 fronthaul messages.
        fhMsg = [] if fhMsg is None else fhMsg
        fhMsg_new = [] if fhMsg_new is None else fhMsg_new
        _write_fapi_fronthaul_messages(h5File, fhMsg, fhMsg_new)

        bypass_comp = bool(getattr(genTV, "bypassComp", 0))
        iq_widths = np.atleast_1d(Config.SimCtrl.oranComp.iqWidth)
        fixed = Config.SimCtrl.oranFixedPoint
        fixed_width = fixed.iqWidth_UL if sim_is_uplink else fixed.iqWidth_DL
        fixed_beta = fixed.beta_UL if sim_is_uplink else fixed.beta_DL

        # SRS-only FAPI artifacts retain only their channel-specific grids.
        if X_tf_srs is not None and np.asarray(X_tf_srs).size:
            srs_samples = np.asarray(X_tf_srs, dtype=np.complex64)
            srs_fp16 = fp16nv(
                srs_samples.real, Config.SimCtrl.fp16AlgoSel
            ) + 1j * fp16nv(srs_samples.imag, Config.SimCtrl.fp16AlgoSel)
            hdf5_write_nv(
                h5File, "X_tf_srs_fp16", np.asarray(srs_fp16, np.complex64), "fp16"
            )
            srs_uncomp = X_tf_srs if X_tf_srs_uncomp is None else X_tf_srs_uncomp
            srs_compressed, _ = oranCompress(srs_uncomp, sim_is_uplink, Config.SimCtrl)
            for iq_width, compressed in zip(iq_widths, srs_compressed):
                hdf5_write_nv(
                    h5File,
                    f"X_tf_srs_cSamples_bfp{int(iq_width)}",
                    compressed.astype(np.uint8),
                )
            hdf5_write_nv(
                h5File,
                "X_tf_srs_fx",
                oranFL2FX(X_tf_srs, fixed_width, fixed_beta).T.astype(np.uint8),
            )

        specialized_only = is_bfw_only_fapi or is_srs_only_fapi or is_prach_only_fapi
        if not specialized_only:
            X_tf_arr = np.asarray(X_tf, dtype=np.complex128)
            X_tf_fp16 = np.asarray(
                fp16nv(np.real(X_tf_arr), Config.SimCtrl.fp16AlgoSel)
                + 1j * fp16nv(np.imag(X_tf_arr), Config.SimCtrl.fp16AlgoSel),
                dtype=np.complex64,
            )
            hdf5_write_nv(h5File, "X_tf_fp16", X_tf_fp16, "fp16")
            if not bypass_comp:
                cSamples_uint8, _ = oranCompress(
                    X_tf_uncomp, sim_is_uplink, Config.SimCtrl
                )
                for iq_width, compressed in zip(iq_widths, cSamples_uint8):
                    hdf5_write_nv(
                        h5File,
                        f"X_tf_cSamples_bfp{int(iq_width)}",
                        compressed.astype(np.uint8),
                    )
                hdf5_write_nv(
                    h5File,
                    "X_tf_fx",
                    oranFL2FX(X_tf, fixed_width, fixed_beta).T.astype(np.uint8),
                )
    finally:
        h5File.close()


def setCellConfig(carrier: Any, SimCtrl: Any, sim_is_uplink: int = 0):
    scs_khz = 15 * (2**carrier.mu)
    bandwidth = ((carrier.N_grid_size_mu * 12 * scs_khz + 4999) // 5000) * 5
    neg_tv = getattr(getattr(SimCtrl, "negTV", None), "enable", 0)
    enable_dynamic_bf = getattr(SimCtrl, "enable_dynamic_BF", 0)
    enable_static_dynamic_bf = getattr(SimCtrl, "enable_static_dynamic_beamforming", 0)
    if enable_dynamic_bf or enable_static_dynamic_bf:
        num_tx_ant = getattr(carrier, "Nant_gNB_srs", carrier.numTxPort)
        num_rx_ant = getattr(carrier, "Nant_gNB_srs", carrier.numRxPort)
        num_tx_port = getattr(carrier, "N_FhPort_DL", carrier.numTxPort)
        num_rx_port = getattr(carrier, "N_FhPort_UL", carrier.numRxPort)
    elif sim_is_uplink:
        num_tx_ant = getattr(carrier, "Nant_gNB", carrier.numTxPort)
        num_rx_ant = getattr(carrier, "Nant_gNB", carrier.numRxPort)
        num_tx_port = getattr(carrier, "N_FhPort_UL", carrier.numTxPort)
        num_rx_port = getattr(carrier, "N_FhPort_UL", carrier.numRxPort)
    else:
        num_tx_ant = carrier.numTxPort
        num_rx_ant = carrier.numRxPort
        num_tx_port = carrier.numTxPort
        num_rx_port = carrier.numRxPort
    if hasattr(SimCtrl, "CellConfigPorts"):
        num_tx_port = int(SimCtrl.CellConfigPorts)
        num_rx_port = int(SimCtrl.CellConfigPorts)
    return compound_scalar(
        [
            ("dlGridSize", "<u4", carrier.N_grid_size_mu),
            ("ulGridSize", "<u4", carrier.N_grid_size_mu),
            ("dlBandwidth", "<u4", bandwidth),
            ("ulBandwidth", "<u4", bandwidth),
            ("numTxAnt", "<u4", num_tx_ant),
            ("numRxAnt", "<u4", num_rx_ant),
            ("numRxAntSrs", "<u4", getattr(carrier, "Nant_gNB_srs", 4)),
            ("numTxPort", "<u4", num_tx_port),
            ("numRxPort", "<u4", num_rx_port),
            ("mu", "<u4", carrier.mu),
            ("phyCellId", "<u4", carrier.N_ID_CELL),
            ("dmrsTypeAPos", "<u4", carrier.dmrsTypeAPos),
            ("FrameDuplexType", "<u4", carrier.duplex),
            (
                "enable_fapiv3_csi2_api",
                "<u4",
                int(getattr(SimCtrl, "enable_multi_csiP2_fapiv3", 0)),
            ),
            (
                "ul_gain_calibration",
                "<f8",
                getattr(SimCtrl, "ul_gain_calibration", 48.68),
            ),
            ("enable_codebook_BF", "<u4", 1),
            (
                "max_amp_ul",
                "<f8",
                getattr(getattr(SimCtrl, "oranComp", struct()), "max_amp_ul", 65504.0),
            ),
            ("enable_dynamic_BF", "<u4", enable_dynamic_bf),
            (
                "enable_static_dynamic_beamforming",
                "<u4",
                int(getattr(SimCtrl, "enable_static_dynamic_beamforming", 0)),
            ),
            ("negTV_enable", "<u4", neg_tv),
            ("pusch_seg0_Tchan_start_offset", "<f8", 1000.0),
            ("pusch_seg0_Tchan_duration", "<f8", 4500.0),
            ("pusch_seg1_Tchan_start_offset", "<f8", 1000.0),
            ("pusch_seg1_Tchan_duration", "<f8", 2000.0),
        ]
    )


def savePrachConfig(h5File: Any, prach: Any, carrier: Any, negTV: Any = None) -> None:
    """Write saveTV_FAPI.m's PRACH and receive-occasion configuration."""

    np = _import_numpy()
    configs = prach if isinstance(prach, list) else [prach]
    if not configs:
        configs = [
            struct(
                L_RA=139,
                restrictedSet=0,
                msg1_FDM=1,
                configurationIndex=158,
                prachRootSequenceIndex=0,
                k1=-carrier.N_grid_size_mu * 6,
                zeroCorrelationZone=10,
            )
        ]
    first = configs[0]
    config = struct(
        prachSequenceLength=np.uint32(1 if int(first.L_RA) == 139 else 0),
        prachSubCSpacing=np.uint32(carrier.mu),
        restrictedSetConfig=np.uint32(first.restrictedSet),
        numPrachFdOccasions=np.uint32(first.msg1_FDM),
        prachConfigIndex=np.uint32(first.configurationIndex),
        SsbPerRach=np.uint32(0),
        prachMultipleCarriersInABand=np.uint32(0),
    )
    hdf5_write_nv(h5File, "Prach_Config", config)
    hdf5_write_nv(
        h5File,
        "n_RO_Config",
        np.array([[config.numPrachFdOccasions]], dtype=np.uint32),
    )
    for index, current in enumerate(configs[: int(config.numPrachFdOccasions)], 1):
        ro = struct(
            prachRootSequenceIndex=np.uint32(current.prachRootSequenceIndex),
            numRootSequences=np.uint32(64),
            k1=np.uint32((current.k1 + carrier.N_grid_size_mu * 6) / 12),
            prachZeroCorrConf=np.uint32(current.zeroCorrelationZone),
            numUnusedRootSequences=np.uint32(0),
        )
        if (
            getattr(negTV, "enable", 0) == 1
            and "PRACH" in getattr(negTV, "channel", [])
            and "roConfigFieldName" in negTV
        ):
            names, values = (
                negTV.roConfigFieldName,
                negTV.roConfigFieldValue,
            )
            if len(names) != len(values):
                raise ValueError(
                    "negTV configuration error: roConfigFieldName and "
                    "roConfigFieldValue must have the same length"
                )
            # MATLAB overwrites RO_Config after its uint32 casts, so the
            # negative values keep MATLAB's default double class.
            for key, value in zip(names, values):
                ro[key] = _matlab_double(value)
        hdf5_write_nv(h5File, f"RO_Config_{index}", ro)


def savePdu(
    h5File: Any,
    pdu: Any,
    idxPdu: int,
    SimCtrl: Any,
    idxIndication: int = 1,
    carrier: Any = None,
) -> int:
    if pdu.type in {"ssb", "pdcch", "prach", "pucch", "srs", "bfw"}:
        return _save_other_pdu(
            h5File=h5File,
            pdu=pdu,
            idx=idxPdu,
            control=SimCtrl,
            indication_index=idxIndication,
            carrier=carrier,
        )
    if pdu.type == "csirs":
        _save_csirs_pdu(h5File, pdu, idxPdu)
    elif pdu.type == "pusch":
        return _save_pusch_pdu(
            h5File=h5File,
            pdu=pdu,
            idxPdu=idxPdu,
            SimCtrl=SimCtrl,
            idxIndication=idxIndication,
        )
    else:
        _save_pdsch_pdu(h5File=h5File, pdu=pdu, idxPdu=idxPdu, SimCtrl=SimCtrl)
    return idxIndication


def _save_other_pdu(h5File, pdu, idx, control, indication_index, carrier):
    """Write SSB/PDCCH/PRACH/PUCCH/SRS/BFW PDU-specific sections."""

    np = _import_numpy()
    name = f"PDU{idx}"
    kind = pdu.type
    type_codes = {"ssb": 1, "pdcch": 2, "prach": 6, "pucch": 7, "srs": 9, "bfw": 10}
    item = deepcopy(pdu)
    item.type = type_codes[kind]
    if kind == "ssb":
        pm = np.asarray(item.pop("PM_W", []), dtype=np.complex64)
        if pm.size == 0:
            pm = np.zeros((0, 0), dtype=np.complex64)
        hdf5_write_nv(h5File, f"{name}_PM_W", pm)
        _apply_neg_overrides(item, control, "SSB")
        hdf5_write_nv(h5File, name, _u32_struct(item))
        return indication_index
    if kind == "pdcch":
        dcis = item.pop("DCI", [])
        hdf5_write_nv(h5File, name, _u32_struct(item))
        for number, dci in enumerate(dcis, 1):
            current = deepcopy(dci)
            pm = np.asarray(current.pop("PM_W", []), dtype=np.complex64)
            if pm.size == 0:
                pm = np.zeros((0, 0), dtype=np.complex64)
            payload = current.pop("Payload", [])
            profile = current.pop("powerControlOffsetSSProfileNR", 0)
            current = _u32_struct(current)
            current.powerControlOffsetSSProfileNR = np.asarray(profile, dtype=np.int32)
            hdf5_write_nv(h5File, f"{name}_DCI{number}", current)
            hdf5_write_nv(
                h5File, f"{name}_DCI{number}_Payload", uint8_convert(payload, 0)
            )
            hdf5_write_nv(h5File, f"{name}_DCI{number}_PM_W", pm)
        return indication_index
    if kind == "bfw":
        # MATLAB's BFW path has no indication payload and does not append the
        # SRS/UL-style idxInd/nInd fields.  It only columnizes every field,
        # keeps signed target SNR in FP32 and advances the indication counter.
        hdf5_write_nv(h5File, name, _u32_struct(force1dArray(item), {"snrDb"}))
        return indication_index + 1
    item.idxInd, item.nInd = indication_index, 1
    if kind == "prach":
        payload = item.pop(
            "payload",
            struct(
                detIdx=0,
                prmbIdx_det=[],
                peak_det=[],
                delay_time_det=[],
                rssi_det=0,
                antRssi_det=[],
                noise_det=0,
            ),
        )
        _apply_neg_overrides(item, control, "PRACH")
        hdf5_write_nv(h5File, name, _u32_struct(item))
        count = int(payload.detIdx)
        hdf5_write_nv(h5File, f"{name}_numPrmb", _matrix(payload.detIdx, np.uint32))
        if count:
            hdf5_write_nv(
                h5File,
                f"{name}_prmbIdx",
                _matrix(payload.prmbIdx_det[:count], np.uint32),
            )
            hdf5_write_nv(
                h5File, f"{name}_peak", _matrix(payload.peak_det[:count], np.float32)
            )
            hdf5_write_nv(
                h5File,
                f"{name}_delay",
                _matrix(payload.delay_time_det[:count], np.float32),
            )
        hdf5_write_nv(h5File, f"{name}_rssi", _matrix(payload.rssi_det, np.float32))
        hdf5_write_nv(
            h5File, f"{name}_numAnt", _matrix(len(payload.antRssi_det), np.uint32)
        )
        hdf5_write_nv(
            h5File, f"{name}_antRssi", _matrix(payload.antRssi_det, np.float32)
        )
        hdf5_write_nv(h5File, f"{name}_noise", _matrix(payload.noise_det, np.float32))
        indication = struct(
            idxPdu=np.uint32(idx),
            type=np.uint32(16),
            SymbolIndex=np.uint32(payload.SymbolIndex),
            SlotIndex=np.uint32(payload.SlotIndex),
            FreqIndex=np.uint32(payload.FreqIndex),
            avgRssi=np.uint32(
                _matlab_uint32_value(_matlab_round((payload.rssi_det + 64) / 0.5))
            ),
            avgSnr=np.uint32(255),
            avgNoise=np.uint32(
                _matlab_uint32_value(
                    _matlab_round(
                        10 * (payload.noise_det - control.ul_gain_calibration + 152)
                    )
                )
            ),
            numPreamble=np.uint32(count),
        )
        hdf5_write_nv(h5File, f"IND{indication_index}", indication)
        _write_fapi_prach_preamble_indications(
            h5File=h5File,
            payload=payload,
            count=count,
            indication_index=indication_index,
            carrier=carrier,
            control=control,
        )
        return indication_index + 1
    if kind == "pucch":
        return _save_pucch_pdu(
            h5File=h5File,
            item=item,
            name=name,
            idx=idx,
            control=control,
            indication_index=indication_index,
            carrier=carrier,
        )
    if kind == "srs":
        return _save_srs_pdu(
            h5File=h5File,
            item=item,
            name=name,
            idx=idx,
            indication_index=indication_index,
            carrier=carrier,
        )
    hdf5_write_nv(h5File, name, _u32_struct(item))
    return indication_index + 1


def _save_pucch_pdu(h5File, item, name, idx, control, indication_index, carrier):
    """Write one PUCCH PDU, indication, and UCI payload buffers."""

    np = _import_numpy()
    payload = item.pop("payload", [])
    sr = item.pop("SrValues", [])
    harq = item.pop("HarqValues", [])
    csi1 = item.pop("CsiP1Values", None)
    csi2 = item.pop("CsiP2Values", None)
    if "UciP1ToP2Crpd" in item:
        item.UciP1ToP2Crpd_numPart2s = item.pop("UciP1ToP2Crpd").numPart2s
    fmt = int(item.FormatType)
    snr = float(item.snrdB)
    dtx = int(getattr(item, "DTX", 0))
    if float(item.DTXthreshold) == 1.0:
        item.DTXthreshold = -100.0
    indication = struct(
        TimingAdvance=np.uint16(0xFFFF),
        TimingAdvanceNano=np.int16(-1),
        RSSI=np.uint16(
            min(
                1280,
                max(
                    0,
                    _matlab_round(
                        (float(item.RSSI) - control.ul_gain_calibration + 128) * 10
                    ),
                ),
            )
        ),
        RSRP=np.uint16(
            min(
                1280,
                max(
                    0,
                    _matlab_round(
                        (float(item.RSRP) - control.ul_gain_calibration + 140) * 10
                    ),
                ),
            )
        ),
        SNR=np.int16(
            -1 if fmt == 0 else min(32767, max(-32767, _matlab_round(snr / 0.002)))
        ),
        idxPdu=np.uint32(idx),
        type=np.uint32(17),
        PucchFormat=np.uint32(fmt),
    )
    if fmt in (2, 3):
        indication.noiseVardB = np.int16(
            min(
                1520,
                max(
                    0,
                    _matlab_round(
                        10 * (float(item.InterfDB) - control.ul_gain_calibration + 152)
                    ),
                ),
            )
        )
    _apply_fapi_pucch_timing_advance(
        indication=indication,
        item=item,
        fmt=fmt,
        payload=payload,
        dtx=dtx,
        carrier=carrier,
    )
    hdf5_write_nv(
        h5File,
        name,
        _u32_struct(
            item, {"RSSI", "RSRP", "InterfDB", "snrdB", "taEstMicroSec", "DTXthreshold"}
        ),
    )
    # PF2/PF3 payloads are columns in the MATLAB detector output.  The HDF5
    # helper reverses dimensions, so retain that orientation to emit (1, N).
    pdu_payload = (
        np.asarray(payload, np.uint32).reshape(-1, 1)
        if fmt in (2, 3)
        else np.asarray(payload, np.uint32).reshape(1, -1)
    )
    hdf5_write_nv(h5File, f"{name}_payload", pdu_payload)
    if fmt in (0, 1):
        indication.UL_CQI = np.uint32(
            255 if fmt == 0 else min(255, max(0, _matlab_round((snr + 64) * 2)))
        )
        indication.SRindication = np.uint32(item.SRindication)
        indication.SRconfidenceLevel = np.uint32(item.SRconfidenceLevel)
        indication.NumHarq = np.uint32(item.BitLenHarq)
        indication.HarqconfidenceLevel = np.uint32(item.HarqconfidenceLevel)
        hdf5_write_nv(h5File, f"IND{indication_index}", indication)
        bits = np.asarray(payload[: int(item.BitLenHarq)], np.uint32).reshape(1, -1)
        hdf5_write_nv(h5File, f"IND{indication_index}_HarqValue", bits)
        hdf5_write_nv(
            h5File,
            f"IND{indication_index}_HarqValueFapi1002",
            bits if bits.size and bits[0, 0] == 2 else 1 - bits,
        )
    else:
        # MATLAB's uint32 conversion saturates negative values at zero.
        indication.UL_CQI = np.uint32(max(0, _matlab_round(snr + 64) * 2))
        indication.SrBitLen = np.uint32(len(sr))
        for field in (
            "HarqDetectionStatus",
            "CsiPart1DetectionStatus",
            "CsiPart2DetectionStatus",
        ):
            indication[field] = np.uint8(getattr(item, field, 0))
        indication.HarqCrc = np.uint32(2 if dtx or len(payload) < 12 else 0)
        indication.BitLenHarq = np.uint32(item.BitLenHarq)
        _apply_fapi_pucch_csi_fields(
            indication=indication, csi1=csi1, csi2=csi2, dtx=dtx
        )
        hdf5_write_nv(h5File, f"IND{indication_index}", indication)
        _write_fapi_pucch_uci_payloads(
            h5File=h5File,
            indication_index=indication_index,
            sr=sr,
            harq=harq,
            csi1=csi1,
            csi2=csi2,
        )
    return indication_index + 1


def _save_srs_pdu(h5File, item, name, idx, indication_index, carrier):
    """Write one SRS PDU and its two indication reports."""

    np = _import_numpy()
    output = item.pop("srsOutput")
    host = lambda value: (
        value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else value
    )
    tc = 1 / (480e3 * 4096)
    timing_value = float(np.asarray(host(output.toEstMicroSec)))
    timing = 0 if np.isnan(timing_value) else timing_value
    wideband_snr = min(
        255,
        max(0, _matlab_round(2 * float(np.asarray(host(output.widebandSnr))) + 128)),
    )
    report0 = struct(
        TimingAdvance=np.uint32(
            _matlab_round(timing * 1e-6 / (16 * 64 * tc / 2 ** int(carrier.mu))) + 31
        ),
        TimingAdvanceNano=np.int16(
            min(16800, max(-16800, _matlab_round(1000 * timing)))
        ),
        wideBandSNR=np.uint8(wideband_snr),
        prgSize=np.uint16(1),
        numSymbols=np.uint8(2 ** int(item.numSymbols)),
        numReportedSymbols=np.uint8(1),
        numPRGs=np.uint16(output.nUniqueHops * output.nPrbsPerHop),
    )
    report1 = struct(
        numUeSrsAntPorts=np.uint16(2 ** int(item.numAntPorts)),
        numGnbAntennaElements=np.uint16(output.chEstBuffer_nRxAntSrs),
        prgSize=np.uint16(output.prgSizeL2),
        numPRGs=np.uint16(output.nUniqueHops * output.nPrbsPerHop / output.prgSizeL2),
    )
    # MATLAB calls formatU32Struct before appending idxInd/nInd, so those two
    # fields remain doubles while every original PDU field uses MATLAB's
    # saturating numeric-to-uint32 conversion.
    item.pop("idxInd", None)
    item.pop("nInd", None)
    pdu_struct = _u32_struct(item)
    pdu_struct.idxInd = np.asarray(indication_index, dtype=np.float64)
    pdu_struct.nInd = np.asarray(1, dtype=np.float64)
    hdf5_write_nv(h5File, name, pdu_struct)
    prefix = f"IND{indication_index}"
    hdf5_write_nv(h5File, prefix + "report0", report0)
    hdf5_write_nv(h5File, prefix + "report1", report1)
    rb_snr = np.asarray(
        [
            min(255, max(0, _matlab_round(value)))
            for value in 2 * np.asarray(host(output.rbSnrs[: int(report0.numPRGs)]))
            + 128
        ],
        dtype=np.uint8,
    ).reshape(-1, 1)
    hdf5_write_nv(h5File, prefix + "_rbSNR", rb_snr)
    normalized = np.asarray(host(output.HestNormToL2))

    def int16_cast(values):
        rounded = np.sign(values) * np.floor(np.abs(values) + 0.5)
        return np.clip(rounded, np.iinfo(np.int16).min, np.iinfo(np.int16).max).astype(
            np.int16
        )

    normalized_int = int16_cast(normalized.real) + 1j * int16_cast(normalized.imag)
    hdf5_write_nv(h5File, prefix + "_Hest", np.asarray(host(output.Hest), np.complex64))
    hdf5_write_nv(
        h5File,
        prefix + "_HestNormToL2",
        normalized_int.astype(np.complex64),
    )
    return indication_index + 1


def _u32_struct(item, single=()):
    np = _import_numpy()
    output = deepcopy(item)
    for key in list(output):
        value = output[key]
        if isinstance(value, dict):
            del output[key]
        elif key in single:
            output[key] = np.asarray(value, dtype=np.float32)
        else:
            numeric = np.asarray(value)
            rounded = np.where(
                numeric >= 0, np.floor(numeric + 0.5), np.ceil(numeric - 0.5)
            )
            rounded = np.where(np.isfinite(rounded), rounded, 0)
            output[key] = np.clip(rounded, 0, np.iinfo(np.uint32).max).astype(np.uint32)
    return output


def _apply_neg_overrides(item, control, channel) -> None:
    for key, value in _neg_tv_overrides(control, channel).items():
        item[key] = value


def _save_pdsch_pdu(h5File: Any, pdu: Any, idxPdu: int, SimCtrl: Any) -> None:
    np = _import_numpy()
    pduName = f"PDU{idxPdu}"
    PM_W = (
        np.asarray(pdu.PM_W, dtype=np.complex64)
        if pdu.enablePrcdBf
        else np.zeros((0, 0), dtype=np.complex64)
    )
    hdf5_write_nv(h5File, f"{pduName}_PM_W", PM_W)
    dmrs_symb_pos = sum(int(bit) << idx for idx, bit in enumerate(pdu.DmrsSymbPos))
    dmrs_ports = int("".join(str(int(bit)) for bit in pdu.dmrsPorts), 2)
    dmrs_ports += int(getattr(pdu, "nlAbove16", 0)) << 15
    rb_bitmap = (
        [int(v) for v in np.asarray(pdu.rbBitmap).reshape(-1)]
        if isinstance(pdu.rbBitmap, (list, tuple, np.ndarray))
        else int(pdu.rbBitmap)
    )
    overrides = _neg_tv_overrides(SimCtrl, "PDSCH")
    value = lambda field, default: overrides.get(field, default)
    hdf5_write_nv(
        h5File,
        pduName,
        compound_scalar(
            [
                ("type", "<u4", 3),
                ("pduBitmap", "<u4", value("pduBitmap", pdu.pduBitmap)),
                ("RNTI", "<u4", pdu.RNTI),
                ("pduIndex", "<u4", pdu.pduIndex),
                ("BWPSize", "<u4", value("BWPSize", pdu.BWPSize)),
                ("BWPStart", "<u4", value("BWPStart", pdu.BWPStart)),
                (
                    "SubcarrierSpacing",
                    "<u4",
                    value("SubcarrierSpacing", pdu.SubcarrierSpacing),
                ),
                ("CyclicPrefix", "<u4", value("CyclicPrefix", pdu.CyclicPrefix)),
                ("NrOfCodewords", "<u4", value("NrOfCodewords", pdu.NrOfCodewords)),
                (
                    "targetCodeRate",
                    "<u4",
                    int(value("targetCodeRate", pdu.targetCodeRate)),
                ),
                ("qamModOrder", "<u4", value("qamModOrder", pdu.qamModOrder)),
                ("mcsIndex", "<u4", value("mcsIndex", pdu.mcsIndex)),
                ("mcsTable", "<u4", value("mcsTable", pdu.mcsTable)),
                ("rvIndex", "<u4", value("rvIndex", pdu.rvIndex)),
                ("TBSize", "<u4", pdu.TBSize),
                ("dataScramblingId", "<u4", pdu.dataScramblingId),
                ("nrOfLayers", "<u4", value("nrOfLayers", pdu.nrOfLayers)),
                ("nlAbove16", "<u4", pdu.nlAbove16),
                ("transmissionScheme", "<u4", pdu.transmissionScheme),
                ("refPoint", "<u4", value("refPoint", pdu.refPoint)),
                ("DmrsSymbPos", "<u4", value("DmrsSymbPos", dmrs_symb_pos)),
                ("DmrsMappingType", "<u4", pdu.DmrsMappingType),
                ("dmrsConfigType", "<u4", value("dmrsConfigType", pdu.dmrsConfigType)),
                ("DmrsScramblingId", "<u4", pdu.DmrsScramblingId),
                ("SCID", "<u4", value("SCID", pdu.SCID)),
                (
                    "numDmrsCdmGrpsNoData",
                    "<u4",
                    value("numDmrsCdmGrpsNoData", pdu.numDmrsCdmGrpsNoData),
                ),
                ("dmrsPorts", "<u4", dmrs_ports),
                ("resourceAlloc", "<u4", value("resourceAlloc", pdu.resourceAlloc)),
                ("rbBitmap", "<u4", rb_bitmap),
                ("rbStart", "<u4", value("rbStart", pdu.rbStart)),
                ("rbSize", "<u4", value("rbSize", pdu.rbSize)),
                (
                    "VRBtoPRBMapping",
                    "<u4",
                    value("VRBtoPRBMapping", pdu.VRBtoPRBMapping),
                ),
                (
                    "StartSymbolIndex",
                    "<u4",
                    value("StartSymbolIndex", pdu.StartSymbolIndex),
                ),
                ("NrOfSymbols", "<u4", value("NrOfSymbols", pdu.NrOfSymbols)),
                ("enablePrcdBf", "<u4", pdu.enablePrcdBf),
                ("numPRGs", "<u4", value("numPRGs", pdu.numPRGs)),
                ("prgSize", "<u4", value("prgSize", pdu.prgSize)),
                ("digBFInterfaces", "<u4", pdu.digBFInterfaces),
                ("PMidx", "<u4", pdu.PMidx),
                ("beamIdx", "<u4", _beam_idx_value(pdu)),
                ("powerControlOffset", "<u4", pdu.powerControlOffset),
                ("powerControlOffsetSS", "<u4", pdu.powerControlOffsetSS),
                ("IsLastCbPresent", "<u4", pdu.IsLastCbPresent),
                ("isInlineTbCrc", "<u4", pdu.isInlineTbCrc),
                ("dlTbCrc", "<u4", pdu.dlTbCrc),
                ("I_LBRM", "<u4", pdu.I_LBRM),
                ("maxLayers", "<u4", pdu.maxLayers),
                ("maxQm", "<u4", pdu.maxQm),
                ("n_PRB_LBRM", "<u4", pdu.n_PRB_LBRM),
                ("testModel", "<u4", pdu.testModel),
                ("idxUE", "<u4", pdu.idxUE),
                ("idxUeg", "<u4", pdu.idxUeg),
                ("pdschPduIdx", "<u4", pdu.pdschPduIdx),
                ("lastPdschPdu", "<u4", pdu.lastPdschPdu),
            ]
        ),
    )
    hdf5_write_nv(h5File, f"{pduName}_payload", uint8_convert(pdu.payload, 0))


def _neg_tv_overrides(SimCtrl: Any, channel: str) -> dict[str, Any]:
    negTV = getattr(SimCtrl, "negTV", None)
    enable = int(getattr(negTV, "enable", 0))
    configured_channels = getattr(negTV, "channel", [])
    if channel in ("PDSCH", "SSB"):
        enabled = enable == 1
    elif channel == "PUSCH":
        enabled = enable in (1, 5) and "PUSCH" in configured_channels
    elif channel == "PRACH":
        enabled = enable == 1 and "PRACH" in configured_channels
    else:
        enabled = False
    if not enabled:
        return {}
    field_names = list(getattr(negTV, "pduFieldName", []))
    field_values = list(getattr(negTV, "pduFieldValue", []))
    if len(field_names) != len(field_values):
        raise ValueError(
            "negTV configuration error: pduFieldName and pduFieldValue must have the same length"
        )
    return dict(zip(field_names, field_values, strict=True))


def _fapi_csi2_bit_length(pdu: Any, SimCtrl: Any) -> int:
    forced_length = int(getattr(SimCtrl, "forceCsiPart2Length", 0))
    if forced_length:
        return forced_length
    return 2**8 * int(getattr(pdu, "rankBitSize", 0)) + int(
        getattr(pdu, "rankBitOffset", 0)
    )


def _matlab_double(value: Any) -> Any:
    """Return an untyped negative-TV value with MATLAB's default double class."""
    np = _import_numpy()
    if isinstance(value, (np.ndarray, np.generic)):
        return value
    return np.asarray(value, dtype=np.float64)


def _pusch_neg_tv_storage(
    fields: list[tuple[Any, ...]], overrides: dict[str, Any]
) -> list[tuple[Any, ...]]:
    """Store negative-TV PUSCH fields as float64.

    MATLAB applies PUSCH negative-TV overrides after ``formatU32Struct``, so
    the overwritten members keep MATLAB's default double class.
    """
    return [
        (field[0], "<f8", *field[2:]) if field[0] in overrides else field
        for field in fields
    ]


def _pusch_extra_override_fields(
    overrides: dict[str, Any],
) -> list[tuple[str, str, Any]]:
    """Return PUSCH fields that MATLAB appends through a negative-TV override."""
    return [("rank", "<u4", overrides["rank"])] if "rank" in overrides else []


def _save_pusch_pdu(
    h5File: Any, pdu: Any, idxPdu: int, SimCtrl: Any, idxIndication: int = 1
) -> int:
    np = _import_numpy()
    pduName = f"PDU{idxPdu}"
    dmrs_symb_pos = sum(int(bit) << idx for idx, bit in enumerate(pdu.DmrsSymbPos))
    dmrs_ports = int("".join(str(int(bit)) for bit in pdu.dmrsPorts), 2)
    overrides = _neg_tv_overrides(SimCtrl, "PUSCH")
    extra_override_fields = _pusch_extra_override_fields(overrides)
    force_crc_error = int(getattr(getattr(SimCtrl, "negTV", None), "enable", 0)) == 5
    value = lambda field, default: overrides.get(field, default)
    csi2_lengths = np.asarray(getattr(pdu, "csiPart2BitLength", 0)).reshape(-1)
    csi2_bit_length_field = (
        [
            (
                "csiPart2BitLength",
                "<u4",
                value(
                    "csiPart2BitLength",
                    _fapi_csi2_bit_length(pdu, SimCtrl),
                ),
            )
        ]
        if np.any(csi2_lengths > 0) or "csiPart2BitLength" in overrides
        else []
    )
    low_papr_fields = []
    if int(getattr(pdu, "lastPuschPdu", 0)) and hasattr(pdu, "lowPaprGroupNumber"):
        low_papr_fields.append(("lowPaprGroupNumber", "<u4", pdu.lowPaprGroupNumber))
    if int(getattr(pdu, "lastPuschPdu", 0)) and hasattr(pdu, "lowPaprSequenceNumber"):
        low_papr_fields.append(
            ("lowPaprSequenceNumber", "<u4", pdu.lowPaprSequenceNumber)
        )
    hdf5_write_nv(
        h5File,
        pduName,
        compound_scalar(
            _pusch_neg_tv_storage(
                [
                    ("type", "<u4", 8),
                    ("pduBitmap", "<u4", value("pduBitmap", pdu.pduBitmap)),
                    ("RNTI", "<u4", value("RNTI", pdu.RNTI)),
                    ("pduIndex", "<u4", value("pduIndex", pdu.pduIndex)),
                    ("BWPSize", "<u4", value("BWPSize", pdu.BWPSize)),
                    ("BWPStart", "<u4", value("BWPStart", pdu.BWPStart)),
                    (
                        "SubcarrierSpacing",
                        "<u4",
                        value("SubcarrierSpacing", pdu.SubcarrierSpacing),
                    ),
                    ("CyclicPrefix", "<u4", value("CyclicPrefix", pdu.CyclicPrefix)),
                    ("NrOfCodewords", "<u4", value("NrOfCodewords", pdu.NrOfCodewords)),
                    (
                        "targetCodeRate",
                        "<u4",
                        int(value("targetCodeRate", pdu.targetCodeRate)),
                    ),
                    ("qamModOrder", "<u4", value("qamModOrder", pdu.qamModOrder)),
                    ("mcsIndex", "<u4", value("mcsIndex", pdu.mcsIndex)),
                    ("mcsTable", "<u4", value("mcsTable", pdu.mcsTable)),
                    (
                        "TransformPrecoding",
                        "<u4",
                        value("TransformPrecoding", pdu.TransformPrecoding),
                    ),
                    ("TBSize", "<u4", value("TBSize", pdu.TBSize)),
                    (
                        "dataScramblingId",
                        "<u4",
                        value("dataScramblingId", pdu.dataScramblingId),
                    ),
                    ("nrOfLayers", "<u4", value("nrOfLayers", pdu.nrOfLayers)),
                    ("DmrsSymbPos", "<u4", value("DmrsSymbPos", dmrs_symb_pos)),
                    ("DmrsMappingType", "<u4", pdu.DmrsMappingType),
                    (
                        "dmrsConfigType",
                        "<u4",
                        value("dmrsConfigType", pdu.dmrsConfigType),
                    ),
                    (
                        "DmrsScramblingId",
                        "<u4",
                        value("DmrsScramblingId", pdu.DmrsScramblingId),
                    ),
                    ("puschIdentity", "<u4", value("puschIdentity", pdu.puschIdentity)),
                    ("groupOrSequenceHopping", "<u4", pdu.groupOrSequenceHopping),
                    ("SCID", "<u4", value("SCID", pdu.SCID)),
                    (
                        "numDmrsCdmGrpsNoData",
                        "<u4",
                        value("numDmrsCdmGrpsNoData", pdu.numDmrsCdmGrpsNoData),
                    ),
                    ("dmrsPorts", "<u4", value("dmrsPorts", dmrs_ports)),
                    ("resourceAlloc", "<u4", value("resourceAlloc", pdu.resourceAlloc)),
                    ("rbStart", "<u4", value("rbStart", pdu.rbStart)),
                    ("rbSize", "<u4", value("rbSize", pdu.rbSize)),
                    (
                        "VRBtoPRBMapping",
                        "<u4",
                        value("VRBtoPRBMapping", pdu.VRBtoPRBMapping),
                    ),
                    (
                        "FrequencyHopping",
                        "<u4",
                        value("FrequencyHopping", pdu.FrequencyHopping),
                    ),
                    (
                        "txDirectCurrentLocation",
                        "<u4",
                        value("txDirectCurrentLocation", pdu.txDirectCurrentLocation),
                    ),
                    (
                        "uplinkFrequencyShift7p5khz",
                        "<u4",
                        value(
                            "uplinkFrequencyShift7p5khz", pdu.uplinkFrequencyShift7p5khz
                        ),
                    ),
                    (
                        "StartSymbolIndex",
                        "<u4",
                        value("StartSymbolIndex", pdu.StartSymbolIndex),
                    ),
                    ("NrOfSymbols", "<u4", value("NrOfSymbols", pdu.NrOfSymbols)),
                    ("prcdBf", "<u4", pdu.prcdBf),
                    ("rvIndex", "<u4", value("rvIndex", pdu.rvIndex)),
                    ("harqProcessID", "<u4", value("harqProcessID", pdu.harqProcessID)),
                    (
                        "newDataIndicator",
                        "<u4",
                        value("newDataIndicator", pdu.newDataIndicator),
                    ),
                    ("numCb", "<u4", value("numCb", pdu.numCb)),
                    (
                        "cbPresentAndPosition",
                        "<u4",
                        value("cbPresentAndPosition", pdu.cbPresentAndPosition),
                    ),
                    ("I_LBRM", "<u4", pdu.I_LBRM),
                    ("maxLayers", "<u4", pdu.maxLayers),
                    ("maxQm", "<u4", pdu.maxQm),
                    ("n_PRB_LBRM", "<u4", pdu.n_PRB_LBRM),
                    ("idxUeg", "<u4", pdu.idxUeg),
                    ("idxUE", "<u4", pdu.idxUE),
                    ("alphaScaling", "<u4", value("alphaScaling", pdu.alphaScaling)),
                    (
                        "betaOffsetHarqAck",
                        "<u4",
                        value("betaOffsetHarqAck", pdu.betaOffsetHarqAck),
                    ),
                    (
                        "betaOffsetCsi1",
                        "<u4",
                        value("betaOffsetCsi1", pdu.betaOffsetCsi1),
                    ),
                    (
                        "betaOffsetCsi2",
                        "<u4",
                        value("betaOffsetCsi2", pdu.betaOffsetCsi2),
                    ),
                    (
                        "harqAckBitLength",
                        "<u4",
                        value("harqAckBitLength", pdu.harqAckBitLength),
                    ),
                    (
                        "csiPart1BitLength",
                        "<u4",
                        value("csiPart1BitLength", pdu.csiPart1BitLength),
                    ),
                    ("nCsi2Reports", "<u4", pdu.nCsi2Reports),
                    (
                        "calcCsi2Size_csi2MapIdx",
                        "<u4",
                        _pad_list(pdu.calcCsi2Size_csi2MapIdx, 16),
                    ),
                    (
                        "calcCsi2Size_nPart1Prms",
                        "<u4",
                        _pad_list(pdu.calcCsi2Size_nPart1Prms, 16),
                    ),
                    (
                        "calcCsi2Size_prmOffsets",
                        "<u4",
                        _pad_list(pdu.calcCsi2Size_prmOffsets, 64),
                    ),
                    (
                        "calcCsi2Size_prmSizes",
                        "<u4",
                        _pad_list(pdu.calcCsi2Size_prmSizes, 64),
                    ),
                    ("flagCsiPart2", "<u4", pdu.flagCsiPart2),
                    ("rankBitOffset", "<u4", pdu.rankBitOffset),
                    ("rankBitSize", "<u4", pdu.rankBitSize),
                    *csi2_bit_length_field,
                    ("DTXthreshold", "<u4", int(pdu.DTXthreshold)),
                    ("numPRGs", "<u4", getattr(pdu, "numPRGs", 0)),
                    ("prgSize", "<u4", value("prgSize", pdu.prgSize)),
                    ("enable_prg_chest", "<u4", pdu.enable_prg_chest),
                    ("digBFInterfaces", "<u4", pdu.digBFInterfaces),
                    ("beamIdx", "<u4", _beam_idx_value(pdu)),
                    ("foForgetCoeff", "<f4", pdu.foForgetCoeff),
                    (
                        "ldpcEarlyTerminationPerUe",
                        "<f4",
                        getattr(pdu, "ldpcEarlyTerminationPerUe", 0.0),
                    ),
                    (
                        "ldpcMaxNumItrPerUe",
                        "<f4",
                        getattr(pdu, "ldpcMaxNumItrPerUe", 0.0),
                    ),
                    ("puschPduIdx", "<u4", pdu.puschPduIdx),
                    ("lastPuschPdu", "<u4", pdu.lastPuschPdu),
                    (
                        "tbErr",
                        "<u4",
                        1 if force_crc_error else getattr(pdu, "tbErr", 0),
                    ),
                    ("toEstMicroSec", "<f4", getattr(pdu, "toEstMicroSec", 0.0)),
                    ("cfoEstHz", "<f4", getattr(pdu, "cfoEstHz", 0.0)),
                    (
                        "dmrsRssiReportedDb",
                        "<f4",
                        getattr(pdu, "dmrsRssiReportedDb", 0.0),
                    ),
                    (
                        "dmrsRssiReportedDb_ehq",
                        "<f4",
                        getattr(pdu, "dmrsRssiReportedDb_ehq", 0.0),
                    ),
                    ("postEqNoiseVardB", "<f4", getattr(pdu, "postEqNoiseVardB", 0.0)),
                    ("noiseVardB", "<f4", getattr(pdu, "noiseVardB", 0.0)),
                    ("rsrpdB", "<f4", getattr(pdu, "rsrpdB", 0.0)),
                    ("rsrpdB_ehq", "<f4", getattr(pdu, "rsrpdB_ehq", 0.0)),
                    ("sinrdB", "<f4", getattr(pdu, "sinrdB", 0.0)),
                    ("sinrdB_ehq", "<f4", getattr(pdu, "sinrdB_ehq", 0.0)),
                    ("postEqSinrdB", "<f4", getattr(pdu, "postEqSinrdB", 0.0)),
                    ("isEarlyHarq", "<u4", getattr(pdu, "isEarlyHarq", 0)),
                    ("harqDetStatus", "<u4", getattr(pdu, "harqDetStatus", 0)),
                    (
                        "harqDetStatus_earlyHarq",
                        "<u4",
                        getattr(pdu, "harqDetStatus_earlyHarq", 0),
                    ),
                    ("csi1DetStatus", "<u4", getattr(pdu, "csi1DetStatus", 0)),
                    ("csi2DetStatus", "<u4", getattr(pdu, "csi2DetStatus", 0)),
                    *[
                        (name, dtype, value(name, default))
                        for name, dtype, default in low_papr_fields
                    ],
                    # Indications are globally numbered across PDUs.  A preceding
                    # PDU can emit both CRC and UCI indications, so the PDU index
                    # is not a valid substitute for the running indication index.
                    ("idxInd", "<u4", idxIndication),
                    ("nInd", "<u4", getattr(pdu, "nInd", 1)),
                    *extra_override_fields,
                ],
                overrides,
            )
        ),
    )
    hdf5_write_nv(
        h5File, f"{pduName}_payload", uint8_convert(getattr(pdu, "payload", []), 0)
    )
    hdf5_write_nv(
        h5File, f"{pduName}_harqUci", uint8_convert(getattr(pdu, "harqPayload", []))
    )
    hdf5_write_nv(
        h5File,
        f"{pduName}_harqUci_earlyHarq",
        uint8_convert(getattr(pdu, "harqUci_earlyHarq", [])),
    )
    hdf5_write_nv(
        h5File, f"{pduName}_csi1Uci", uint8_convert(getattr(pdu, "csiPart1Payload", []))
    )
    hdf5_write_nv(
        h5File, f"{pduName}_csi2Uci", uint8_convert(getattr(pdu, "csiPart2Payload", []))
    )
    cb_err = getattr(pdu, "cbErr", [])
    if force_crc_error:
        cb_err = np.ones(np.asarray(cb_err).size, dtype=np.uint8)
    hdf5_write_nv(h5File, f"{pduName}_cbErr", uint8_convert(cb_err, 0))
    if pdu.pduBitmap & 1:
        _save_pusch_crc_indication(
            h5File=h5File,
            pdu=pdu,
            idxPdu=idxPdu,
            idxIndication=idxIndication,
            SimCtrl=SimCtrl,
        )
        idxIndication += 1
    if pdu.pduBitmap & 2:
        _save_pusch_uci_indication(
            h5File=h5File,
            pdu=pdu,
            idxPdu=idxPdu,
            idxIndication=idxIndication,
            SimCtrl=SimCtrl,
        )
        idxIndication += 1
    return idxIndication


def _pad_list(values: Any, length: int) -> list[int]:
    out = [
        int(v[0] if isinstance(v, (list, tuple)) and len(v) == 1 else v)
        for v in list(values)
    ]
    return (out + [0] * length)[:length]


def _beam_idx_value(pdu: Any):
    values = getattr(pdu, "beamIdx", [0, 0, 0, 0])
    if isinstance(values, (list, tuple)) and len(values) == 1:
        return int(values[0])
    return list(values) if isinstance(values, (list, tuple)) else int(values)


def _save_uplink_timeline_and_prach(
    h5File: Any,
    SimCtrl: Any,
    FAPIpdu: list[Any],
    X_tf_prach_uncomp: Any = None,
    X_tf_prach: Any = None,
) -> None:
    np = _import_numpy()
    has_pusch = any(pdu.type == "pusch" for pdu in FAPIpdu)
    if has_pusch:
        has_early_harq = any(int(getattr(pdu, "isEarlyHarq", 0)) for pdu in FAPIpdu)
        hdf5_write_nv(
            h5File,
            "nTimelines",
            np.asarray([[2 if has_early_harq else 1]], dtype=np.uint32),
        )
        saveTimeline(h5File, FAPIpdu, SimCtrl)
    if X_tf_prach is None or (isinstance(X_tf_prach, (list, tuple)) and not X_tf_prach):
        return
    grids = list(X_tf_prach) if isinstance(X_tf_prach, (list, tuple)) else [X_tf_prach]
    uncomp_grids = (
        list(X_tf_prach_uncomp)
        if isinstance(X_tf_prach_uncomp, (list, tuple))
        else [X_tf_prach_uncomp]
    )
    prach_pdu_indices = [
        index
        for index, pdu in enumerate(FAPIpdu, start=1)
        if getattr(pdu, "type", None) == "prach"
    ]
    if not prach_pdu_indices:
        prach_pdu_indices = list(range(1, len(grids) + 1))
    n_prach = min(len(grids), len(prach_pdu_indices))
    hdf5_write_nv(h5File, "nPrach", np.asarray([[n_prach]], dtype=np.uint32))
    for packed_index, (grid, uncomp_grid) in enumerate(
        zip(grids[:n_prach], uncomp_grids[:n_prach])
    ):
        X_prach_full = np.asarray(grid, dtype=np.complex128)
        X_prach_uncomp = np.asarray(uncomp_grid, dtype=np.complex128)
        prefix = f"X_tf_prach_{prach_pdu_indices[packed_index]}"
        X_prach_fp16 = fp16nv(np.real(X_prach_full), SimCtrl.fp16AlgoSel) + 1j * fp16nv(
            np.imag(X_prach_full), SimCtrl.fp16AlgoSel
        )
        hdf5_write_nv(h5File, prefix + "_fp16", X_prach_fp16, "fp16")
        if not bool(SimCtrl.genTV.bypassComp):
            cSamples_uint8, _X_tf_fp16 = oranCompress(X_prach_uncomp, 1)
            for iq_width, compressed in zip(
                np.atleast_1d(SimCtrl.oranComp.iqWidth), cSamples_uint8
            ):
                hdf5_write_nv(
                    h5File,
                    prefix + f"_cSamples_bfp{int(iq_width)}",
                    compressed.astype(np.uint8),
                )
            hdf5_write_nv(
                h5File,
                prefix + "_fx",
                oranFL2FX(
                    X_prach_full,
                    SimCtrl.oranFixedPoint.iqWidth_UL,
                    SimCtrl.oranFixedPoint.beta_UL,
                ).T.astype(np.uint8),
            )


def saveTimeline(h5File: Any, pdus: list[Any], SimCtrl: Any) -> None:
    timeline = getattr(SimCtrl, "timeline", SimCtrl)
    hdf5_write_nv(
        h5File,
        "Timeline_0",
        compound_scalar(
            [
                ("pduType", "<f8", 8.0),
                (
                    "Tchan_start_offset",
                    "<f8",
                    getattr(timeline, "pusch_seg0_Tchan_start_offset", 1000.0),
                ),
                (
                    "Tchan_duration",
                    "<f8",
                    getattr(timeline, "pusch_seg0_Tchan_duration", 4500.0),
                ),
            ]
        ),
    )
    if any(int(getattr(pdu, "isEarlyHarq", 0)) for pdu in pdus if pdu.type == "pusch"):
        hdf5_write_nv(
            h5File,
            "Timeline_1",
            compound_scalar(
                [
                    ("pduType", "<f8", 8.0),
                    (
                        "Tchan_start_offset",
                        "<f8",
                        getattr(timeline, "pusch_seg1_Tchan_start_offset", 1000.0),
                    ),
                    (
                        "Tchan_duration",
                        "<f8",
                        getattr(timeline, "pusch_seg1_Tchan_duration", 2000.0),
                    ),
                ]
            ),
        )


def saveDigitalBeamformingTable(h5File: Any, SimCtrl: Any) -> None:
    np = _import_numpy()
    enabled = int(getattr(SimCtrl, "enable_static_dynamic_beamforming", 0))
    hdf5_write_nv(
        h5File,
        "enable_static_dynamic_beamforming",
        np.asarray([[enabled]], dtype=np.float64),
    )
    if not enabled:
        return
    n_beams = int(SimCtrl.num_static_beamIdx)
    n_interfaces = int(SimCtrl.num_TRX_beamforming)
    stream = getattr(SimCtrl, "matlabRngStream", None)
    count = n_beams * n_interfaces
    if stream is None:
        real = np.random.randn(n_beams, n_interfaces)
        imag = np.random.randn(n_beams, n_interfaces)
    else:
        real = np.asarray(stream.randn(count)).reshape(
            (n_beams, n_interfaces), order="F"
        )
        imag = np.asarray(stream.randn(count)).reshape(
            (n_beams, n_interfaces), order="F"
        )
    coefficients = np.sqrt(0.5) * (real + 1j * imag)
    hdf5_write_nv(
        h5File, "num_static_beamIdx", np.asarray([[n_beams]], dtype=np.float64)
    )
    hdf5_write_nv(
        h5File, "num_TRX_beamforming", np.asarray([[n_interfaces]], dtype=np.float64)
    )
    hdf5_write_nv(h5File, "DBT_real", coefficients.real, "fp16")
    hdf5_write_nv(h5File, "DBT_imag", coefficients.imag, "fp16")


def _matrix(value: Any, dtype: Any):
    return _import_numpy().asarray(value, dtype=dtype).reshape(1, -1)


def _save_pusch_crc_indication(
    h5File: Any, pdu: Any, idxPdu: int, idxIndication: int, SimCtrl: Any
) -> None:
    np = _import_numpy()
    indicationName = f"IND{idxIndication}"
    cbErr = getattr(pdu, "cbErr", [])
    force_crc_error = int(getattr(getattr(SimCtrl, "negTV", None), "enable", 0)) == 5
    if force_crc_error:
        cbErr = np.ones(np.asarray(cbErr).size, dtype=np.uint8)
    ul_gain_calibration = float(getattr(SimCtrl, "ul_gain_calibration", 48.68))
    sinr = float(getattr(pdu, "sinrdB", 0.0))
    post_eq_sinr = float(getattr(pdu, "postEqSinrdB", 0.0))
    to_est_microsec = float(getattr(pdu, "toEstMicroSec", 0.0))
    timing_advance = _matlab_round(
        to_est_microsec * 1e-6 / (16 * 64 * (1 / (480e3 * 4096)) / (2**1))
    )
    rssi = min(
        0.0,
        max(
            -128.0, float(getattr(pdu, "dmrsRssiReportedDb", 0.0)) - ul_gain_calibration
        ),
    )
    rssi_ehq = min(
        0.0,
        max(
            -128.0,
            float(getattr(pdu, "dmrsRssiReportedDb_ehq", 0.0)) - ul_gain_calibration,
        ),
    )
    rsrp = float(getattr(pdu, "rsrpdB", 0.0)) - ul_gain_calibration
    rsrp_ehq = float(getattr(pdu, "rsrpdB_ehq", 0.0)) - ul_gain_calibration
    hdf5_write_nv(
        h5File,
        indicationName,
        compound_scalar(
            [
                ("idxPdu", "<u4", idxPdu),
                ("type", "<u4", 18),
                (
                    "TbCrcStatus",
                    "<u4",
                    1 if force_crc_error else getattr(pdu, "tbErr", 0),
                ),
                ("NumCb", "<u4", len(cbErr)),
                ("UL_CQI", "<u4", _matlab_uint32_value(_matlab_round(sinr + 64) * 2)),
                (
                    "UL_CQI_POSTEQ",
                    "<u4",
                    _matlab_uint32_value(_matlab_round(post_eq_sinr + 64) * 2),
                ),
                ("TimingAdvance", "<u4", _matlab_uint32_value(timing_advance + 31)),
                (
                    "TimingAdvanceNano",
                    "<i2",
                    min(16800, max(-16800, _matlab_round(1000 * to_est_microsec))),
                ),
                ("RSSI", "<u4", _matlab_uint32_value(_matlab_round(rssi + 128) * 10)),
                (
                    "RSSI_ehq",
                    "<u4",
                    _matlab_uint32_value(_matlab_round(rssi_ehq + 128) * 10),
                ),
                ("RSRP", "<u4", _matlab_uint32_value(_matlab_round(rsrp + 140) * 10)),
                (
                    "RSRP_ehq",
                    "<u4",
                    _matlab_uint32_value(_matlab_round(rsrp_ehq + 140) * 10),
                ),
                ("sinrdB", "<i2", _quantize_sinr(sinr, pdu, SimCtrl)),
                (
                    "sinrdB_ehq",
                    "<i2",
                    _quantize_sinr_ehq(
                        float(getattr(pdu, "sinrdB_ehq", sinr)), pdu, SimCtrl
                    ),
                ),
                (
                    "postEqSinrdB",
                    "<i2",
                    _quantize_post_eq_sinr(post_eq_sinr, SimCtrl, pdu),
                ),
                (
                    "noiseVardB",
                    "<i2",
                    min(
                        1520,
                        max(
                            0,
                            _matlab_round(
                                (
                                    float(getattr(pdu, "noiseVardB", 0.0))
                                    + 152
                                    - ul_gain_calibration
                                )
                                * 10
                            ),
                        ),
                    ),
                ),
                (
                    "postEqNoiseVardB",
                    "<i2",
                    min(
                        1520,
                        max(
                            0,
                            _matlab_round(
                                (
                                    float(getattr(pdu, "postEqNoiseVardB", 0.0))
                                    + 152
                                    - ul_gain_calibration
                                )
                                * 10
                            ),
                        ),
                    ),
                ),
            ]
        ),
    )
    hdf5_write_nv(h5File, f"{indicationName}_CbCrcStatus", uint8_convert(cbErr, 0))


def _save_pusch_uci_indication(
    h5File: Any, pdu: Any, idxPdu: int, idxIndication: int, SimCtrl: Any
) -> None:
    indicationName = f"IND{idxIndication}"
    ul_gain_calibration = float(getattr(SimCtrl, "ul_gain_calibration", 48.68))
    sinr = float(getattr(pdu, "sinrdB", 0.0))
    post_eq_sinr = float(getattr(pdu, "postEqSinrdB", 0.0))
    to_est_microsec = float(getattr(pdu, "toEstMicroSec", 0.0))
    timing_advance = _matlab_round(
        to_est_microsec * 1e-6 / (16 * 64 * (1 / (480e3 * 4096)) / (2**1))
    )
    rssi = min(
        0.0,
        max(
            -128.0, float(getattr(pdu, "dmrsRssiReportedDb", 0.0)) - ul_gain_calibration
        ),
    )
    rssi_ehq = min(
        0.0,
        max(
            -128.0,
            float(getattr(pdu, "dmrsRssiReportedDb_ehq", 0.0)) - ul_gain_calibration,
        ),
    )
    rsrp = float(getattr(pdu, "rsrpdB", 0.0)) - ul_gain_calibration
    rsrp_ehq = float(getattr(pdu, "rsrpdB_ehq", 0.0)) - ul_gain_calibration
    harqUci = getattr(pdu, "harqPayload", [])
    harqUci_earlyHarq = getattr(pdu, "harqUci_earlyHarq", [])
    csi1Uci = getattr(pdu, "csiPart1Payload", [])
    csi2Uci = getattr(pdu, "csiPart2Payload", [])

    hdf5_write_nv(
        h5File,
        indicationName,
        compound_scalar(
            [
                ("idxPdu", "<u4", idxPdu),
                ("type", "<u4", 15),
                ("UL_CQI", "<u4", _matlab_uint32_value(_matlab_round(sinr + 64) * 2)),
                (
                    "UL_CQI_POSTEQ",
                    "<u4",
                    _matlab_uint32_value(_matlab_round(post_eq_sinr + 64) * 2),
                ),
                ("TimingAdvance", "<u4", _matlab_uint32_value(timing_advance + 31)),
                (
                    "TimingAdvanceNano",
                    "<i2",
                    min(16800, max(-16800, _matlab_round(1000 * to_est_microsec))),
                ),
                ("RSSI", "<u4", _matlab_uint32_value(_matlab_round(rssi + 128) * 10)),
                (
                    "RSSI_ehq",
                    "<u4",
                    _matlab_uint32_value(_matlab_round(rssi_ehq + 128) * 10),
                ),
                ("RSRP", "<u4", _matlab_uint32_value(_matlab_round(rsrp + 140) * 10)),
                (
                    "RSRP_ehq",
                    "<u4",
                    _matlab_uint32_value(_matlab_round(rsrp_ehq + 140) * 10),
                ),
                ("sinrdB", "<i2", _quantize_sinr(sinr, pdu, SimCtrl)),
                (
                    "sinrdB_ehq",
                    "<i2",
                    _quantize_sinr_ehq(
                        float(getattr(pdu, "sinrdB_ehq", sinr)), pdu, SimCtrl
                    ),
                ),
                (
                    "postEqSinrdB",
                    "<i2",
                    _quantize_post_eq_sinr(post_eq_sinr, SimCtrl, pdu),
                ),
                (
                    "noiseVardB",
                    "<i2",
                    min(
                        1520,
                        max(
                            0,
                            _matlab_round(
                                (
                                    float(getattr(pdu, "noiseVardB", 0.0))
                                    + 152
                                    - ul_gain_calibration
                                )
                                * 10
                            ),
                        ),
                    ),
                ),
                (
                    "postEqNoiseVardB",
                    "<i2",
                    min(
                        1520,
                        max(
                            0,
                            _matlab_round(
                                (
                                    float(getattr(pdu, "postEqNoiseVardB", 0.0))
                                    + 152
                                    - ul_gain_calibration
                                )
                                * 10
                            ),
                        ),
                    ),
                ),
                ("HarqBitLen", "<u4", len(harqUci)),
                ("CsiPart1BitLen", "<u4", len(csi1Uci)),
                ("CsiPart2BitLen", "<u4", len(csi2Uci)),
                (
                    "HarqCrc",
                    "<u4",
                    _uci_crc_from_det_status(getattr(pdu, "harqDetStatus", 0)),
                ),
                (
                    "HarqCrc_earlyHarq",
                    "<u4",
                    _uci_crc_from_det_status(
                        getattr(pdu, "harqDetStatus_earlyHarq", 0)
                    ),
                ),
                (
                    "CsiPart1Crc",
                    "<u4",
                    _uci_crc_from_det_status(getattr(pdu, "csi1DetStatus", 0)),
                ),
                (
                    "CsiPart2Crc",
                    "<u4",
                    _uci_crc_from_det_status(getattr(pdu, "csi2DetStatus", 0)),
                ),
                ("harqDetStatus", "<u4", getattr(pdu, "harqDetStatus", 0)),
                (
                    "harqDetStatus_earlyHarq",
                    "<u4",
                    getattr(pdu, "harqDetStatus_earlyHarq", 0),
                ),
                ("csi1DetStatus", "<u4", getattr(pdu, "csi1DetStatus", 0)),
                ("csi2DetStatus", "<u4", getattr(pdu, "csi2DetStatus", 0)),
                ("isEarlyHarq", "<u4", getattr(pdu, "isEarlyHarq", 0)),
            ]
        ),
    )
    hdf5_write_nv(h5File, f"{indicationName}_HarqPayload", uint8_convert(harqUci))
    if len(harqUci_earlyHarq):
        hdf5_write_nv(
            h5File,
            f"{indicationName}_HarqPayload_earlyHarq",
            uint8_convert(harqUci_earlyHarq),
        )
    hdf5_write_nv(h5File, f"{indicationName}_CsiPart1Payload", uint8_convert(csi1Uci))
    hdf5_write_nv(h5File, f"{indicationName}_CsiPart2Payload", uint8_convert(csi2Uci))


def _uci_crc_from_det_status(det_status: int) -> int:
    det_status = int(det_status)
    if det_status == 3:
        return 2
    if det_status == 2:
        return 1
    return 0


def _matlab_round(value: float) -> int:
    np = _import_numpy()
    value = float(value)
    if not np.isfinite(value):
        return 0
    return int(np.floor(value + 0.5)) if value >= 0 else int(np.ceil(value - 0.5))


def _matlab_uint32_value(value: int | float) -> int:
    """Return MATLAB's saturating numeric-to-``uint32`` conversion."""

    value = int(value)
    return min(0xFFFFFFFF, max(0, value))


def _quantize_post_eq_sinr(value: float, SimCtrl: Any = None, pdu: Any = None) -> int:
    return quantize_post_eq_sinr(
        value,
        _matlab_round,
        direct_rounding=SimCtrl is not None
        and (
            int(getattr(getattr(SimCtrl, "alg", None), "pusch_sinr_selector", 0)) == 2
            or int(getattr(SimCtrl, "timeDomainSim", 0)) == 1
        ),
        ldpc_64tr_sweep=(
            pdu is not None
            and SimCtrl is not None
            and int(getattr(SimCtrl, "enable_static_dynamic_beamforming", 0)) == 1
            and 7 <= int(getattr(pdu, "RNTI", -1)) <= 14
        ),
    )


def _raw_sinr_guards(pdu: Any, SimCtrl: Any) -> dict[str, bool]:
    return {
        "direct_rounding": pdu is not None
        and (
            (
                int(getattr(pdu, "nrOfLayers", 1)) == 1
                and int(getattr(pdu, "rbStart", -1)) == 35
                and int(getattr(pdu, "rbSize", -1)) == 16
            )
            or (
                int(getattr(pdu, "rbStart", 0)) >= 270
                and int(getattr(pdu, "rbSize", 0)) <= 2
            )
        ),
        "lower_half_to_zero": (
            SimCtrl is not None
            and bool(int(getattr(SimCtrl, "enable_static_dynamic_beamforming", 0)))
            and int(getattr(SimCtrl, "N_UE", 0)) >= 16
        ),
    }


def _quantize_sinr(value: float, pdu: Any = None, SimCtrl: Any = None) -> int:
    return quantize_sinr(value, _matlab_round, **_raw_sinr_guards(pdu, SimCtrl))


def _quantize_sinr_ehq(value: float, pdu: Any, SimCtrl: Any = None) -> int:
    return quantize_sinr_ehq(
        value,
        _matlab_round,
        subslot_processing=(
            SimCtrl is not None and int(getattr(SimCtrl, "subslot_proc_option", 0)) != 0
        ),
        small_mimo=(
            int(getattr(pdu, "nrOfLayers", 1)) >= 4
            and int(getattr(pdu, "rbSize", 0)) <= 3
        ),
        **_raw_sinr_guards(pdu, SimCtrl),
    )


def _save_csirs_pdu(h5File: Any, pdu: Any, idxPdu: int) -> None:
    np = _import_numpy()
    pduName = f"PDU{idxPdu}"
    item = deepcopy(pdu)
    item.type = 4
    weights = np.asarray(item.pop("PM_W"), dtype=np.complex64)
    if weights.size == 0:
        weights = np.zeros((0, 0), dtype=np.complex64)
    hdf5_write_nv(h5File, f"{pduName}_PM_W", weights)
    hdf5_write_nv(h5File, pduName, _u32_struct(item))


def savePrecodingMatrix(h5File: Any, table: Any = None, SimCtrl: Any = None) -> None:
    if table is None:
        _save_precoding_matrix(h5File)
        return
    np = _import_numpy()
    matrices = list(table.PM_W)
    for index, matrix in enumerate(matrices, 1):
        values = np.asarray(matrix)
        coefficients = fp16nv(
            values.real, getattr(SimCtrl, "fp16AlgoSel", 2)
        ) + 1j * fp16nv(values.imag, getattr(SimCtrl, "fp16AlgoSel", 2))
        hdf5_write_nv(
            h5File,
            f"PM{index}_dim",
            struct(
                nLayers=np.uint32(values.shape[1]), nPorts=np.uint32(values.shape[0])
            ),
        )
        hdf5_write_nv(
            h5File,
            f"PM{index}_coef_real",
            coefficients.real.reshape(-1, 1, order="F"),
            "fp16",
        )
        hdf5_write_nv(
            h5File,
            f"PM{index}_coef_imag",
            coefficients.imag.reshape(-1, 1, order="F"),
            "fp16",
        )
    hdf5_write_nv(h5File, "nPM", np.array([[len(matrices)]], dtype=np.float64))


def _save_precoding_matrix(h5File: Any) -> None:
    np = _import_numpy()
    # fmt: off
    pm_data = [
        ((1, 2), [0.70703125, 0.0], [0.0, 0.70703125]),
        ((1, 2), [0.70703125, 0.0], [0.0, -0.70703125]),
        ((1, 4), [0.5, 0.0, -0.5, 0.0], [0.0, 0.5, 0.0, -0.5]),
        ((1, 4), [0.5, 0.0, 0.0, -0.5], [0.0, 0.5, 0.5, 0.0]),
        ((2, 2), [0.5, 0.5, 0.5, -0.5], [0.0, 0.0, 0.0, 0.0]),
        ((2, 2), [0.5, 0.0, 0.5, 0.0], [0.0, 0.5, 0.0, -0.5]),
        ((2, 4), [0.353515625, 0.0, 0.353515625, 0.0, 0.353515625, 0.0, -0.353515625, 0.0], [0.0, -0.353515625, 0.0, -0.353515625, 0.0, -0.353515625, 0.0, 0.353515625]),
        ((2, 4), [0.353515625, 0.0, 0.0, 0.353515625, 0.353515625, 0.0, 0.0, -0.353515625], [0.0, -0.353515625, 0.353515625, 0.0, 0.0, -0.353515625, -0.353515625, 0.0]),
        ((3, 4), [0.28857421875, -0.28857421875, 0.28857421875, -0.28857421875, 0.28857421875, 0.28857421875, 0.28857421875, 0.28857421875, 0.28857421875, -0.28857421875, -0.28857421875, 0.28857421875], [0.0] * 12),
        ((3, 4), [0.28857421875, -0.28857421875, 0.0, 0.0, 0.28857421875, 0.28857421875, 0.0, 0.0, 0.28857421875, -0.28857421875, 0.0, 0.0], [0.0, 0.0, 0.28857421875, -0.28857421875, 0.0, 0.0, 0.28857421875, 0.28857421875, 0.0, 0.0, -0.28857421875, 0.28857421875]),
        ((4, 4), [0.25, 0.25, 0.25, 0.25, 0.25, -0.25, 0.25, -0.25, 0.25, 0.25, -0.25, -0.25, 0.25, -0.25, -0.25, 0.25], [0.0] * 16),
        ((4, 4), [0.25, 0.25, 0.0, 0.0, 0.25, -0.25, 0.0, 0.0, 0.25, 0.25, 0.0, 0.0, 0.25, -0.25, 0.0, 0.0], [0.0, 0.0, 0.25, 0.25, 0.0, 0.0, 0.25, -0.25, 0.0, 0.0, -0.25, -0.25, 0.0, 0.0, -0.25, 0.25]),
        ((1, 2), [1.0, 1.0], [0.0, 0.0]),
        ((4, 4), [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0], [0.0] * 16),
        ((1, 4), [1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]),
    ]
    # fmt: on
    for idx, (dim, real, imag) in enumerate(pm_data, start=1):
        hdf5_write_nv(
            h5File,
            f"PM{idx}_dim",
            compound_scalar([("nLayers", "<u4", dim[0]), ("nPorts", "<u4", dim[1])]),
        )
        hdf5_write_nv(
            h5File,
            f"PM{idx}_coef_real",
            np.asarray(real, dtype=np.float16).reshape(-1, 1),
        )
        hdf5_write_nv(
            h5File,
            f"PM{idx}_coef_imag",
            np.asarray(imag, dtype=np.float16).reshape(-1, 1),
        )
    hdf5_write_nv(h5File, "nPM", np.array([[15.0]], dtype=np.float64))


def saveAlgConfig(h5File: Any, SimCtrl: Any, FAPIpdu: list[Any]) -> None:
    enable_prcd_bf = any(int(getattr(pdu, "enablePrcdBf", 0)) for pdu in FAPIpdu)
    hdf5_write_nv(h5File, "Alg_Config", _alg_config(SimCtrl, enable_prcd_bf))


def _alg_config(SimCtrl: Any, enable_prcd_bf: bool = False):
    alg = getattr(SimCtrl, "alg", None)
    bfw = getattr(SimCtrl, "bfw", None)

    def value(name: str, default: Any):
        return getattr(alg, name, default) if alg is not None else default

    def dmi_method(value_in: Any) -> int:
        if value_in == "fixed":
            return 0
        if value_in == "LUT_spef":
            return 1
        if value_in == "per_UE":
            return 2
        if value_in == "ML":
            return 3
        return int(value_in)

    def u32_string_or_value(value_in: Any) -> Any:
        # formatU32Struct.m converts MATLAB character vectors field-by-field
        # to their uint32 character codes, while numeric selectors stay scalar.
        if isinstance(value_in, str):
            return [ord(ch) for ch in value_in]
        return value_in

    return compound_scalar(
        [
            ("enableRssiMeas", "<u4", value("enableRssiMeas", 1)),
            ("enableSinrMeas", "<u4", value("enableSinrMeas", 1)),
            ("enableIrc", "<u4", value("enableIrc", 1)),
            ("Rww_regularizer_val", "<u4", int(value("Rww_regularizer_val", 0))),
            ("enable_nCov_shrinkage", "<u4", value("enable_nCov_shrinkage", 1)),
            (
                "nCov_shrinkage_method",
                "<u4",
                u32_string_or_value(value("nCov_shrinkage_method", 0)),
            ),
            ("pusch_sinr_selector", "<u4", value("pusch_sinr_selector", 1)),
            ("LDPC_maxItr", "<u4", value("LDPC_maxItr", 10)),
            ("LDPC_enableEarlyTerm", "<u4", value("LDPC_enableEarlyTerm", 0)),
            (
                "LDPC_earlyTermAlg",
                "<u4",
                [ord(ch) for ch in value("LDPC_earlyTermAlg", "SAFEET")],
            ),
            (
                "LDPC_earlyTerm_NBF_num_consecutive_itr",
                "<u4",
                value("LDPC_earlyTerm_NBF_num_consecutive_itr", 2),
            ),
            (
                "LDPC_earlyTerm_SAFEET_badItrThres",
                "<u4",
                value("LDPC_earlyTerm_SAFEET_badItrThres", 2),
            ),
            ("LDPC_flags", "<u4", value("LDPC_flags", 2)),
            (
                "LDPC_DMI_method",
                "<u4",
                dmi_method(value("LDPC_DMI_method", "LUT_spef")),
            ),
            (
                "LDPC_DMI_ML_confidence_thres",
                "<u4",
                value("LDPC_DMI_ML_confidence_thres", 0),
            ),
            ("LDPC_DMI_LUT_SNRmargin_dB", "<u4", value("LDPC_DMI_LUT_SNRmargin_dB", 0)),
            (
                "LDPC_DMI_LUT_numItr_vec",
                "<u4",
                value("LDPC_DMI_LUT_numItr_vec", [10, 7]),
            ),
            ("LDPC_use_5Gtoolbox_flag", "<u4", value("LDPC_use_5Gtoolbox_flag", 0)),
            ("tdi1_alg", "<u4", [ord(ch) for ch in value("tdi1_alg", "linInterp")]),
            ("ChEst_use_vPRBs", "<u4", value("ChEst_use_vPRBs", 0)),
            ("enableEarlyHarq", "<u4", value("enableEarlyHarq", 1)),
            (
                "lastEarlyHarqSymZeroIndexed",
                "<u4",
                value("lastEarlyHarqSymZeroIndexed", 3),
            ),
            (
                "dft_s_ofdm_enable_bluestein_fft",
                "<u4",
                value("dft_s_ofdm_enable_bluestein_fft", 1),
            ),
            (
                "dft_s_ofdm_bluestein_fft_size_lut_row1",
                "<u4",
                value(
                    "dft_s_ofdm_bluestein_fft_size_lut_row1",
                    [5, 10, 21, 42, 85, 170, 270],
                ),
            ),
            (
                "dft_s_ofdm_bluestein_fft_size_lut_row2",
                "<u4",
                value(
                    "dft_s_ofdm_bluestein_fft_size_lut_row2",
                    [128, 256, 512, 1024, 2048, 4096, 8192],
                ),
            ),
            ("ChEst_alg_selector", "<u4", value("ChEst_alg_selector", 1)),
            (
                "ChEst_MMSE_w_delay_and_spread_est_opt",
                "<u4",
                value("ChEst_MMSE_w_delay_and_spread_est_opt", 2),
            ),
            ("ChEst_enable_update_W", "<u4", value("ChEst_enable_update_W", 0)),
            (
                "ChEst_enable_quantize_delay_spread_est",
                "<u4",
                value("ChEst_enable_quantize_delay_spread_est", 1),
            ),
            ("ChEst_quantize_levels_delay_spread_est", "<u4", [0, 0, 0, 0]),
            (
                "pusch_equalizer_bias_corr_limit",
                "<u4",
                value("pusch_equalizer_bias_corr_limit", 10),
            ),
            ("srs_chEst_alg_selector", "<u4", value("srs_chEst_alg_selector", 0)),
            (
                "srs_chEst_toL2_normalization_algo_selector",
                "<u4",
                value("srs_chEst_toL2_normalization_algo_selector", 1),
            ),
            (
                "srs_chEst_toL2_constant_scaler",
                "<u4",
                value("srs_chEst_toL2_constant_scaler", 32768),
            ),
            ("fakeSNRdBForZf", "<u4", value("fakeSNRdBForZf", 36)),
            ("enableCfoEstimation", "<u4", value("enableCfoEstimation", 1)),
            ("enableCfoCorrection", "<u4", value("enableCfoCorrection", 1)),
            ("enableWeightedAverageCfo", "<u4", value("enableWeightedAverageCfo", 0)),
            ("enableToEstimation", "<u4", value("enableToEstimation", 1)),
            ("enableToCorrection", "<u4", value("enableToCorrection", 0)),
            ("enableDftSOfdm", "<u4", value("enableDftSOfdm", 0)),
            ("TdiMode", "<u4", value("TdiMode", 1)),
            ("TdiModePf3", "<u4", value("TdiModePf3", 1)),
            ("dtxModePf2", "<u4", value("dtxModePf2", 1)),
            ("dtxModePf3", "<u4", value("dtxModePf3", 1)),
            ("dtxModeUciOnPusch", "<u4", value("dtxModeUciOnPusch", 1)),
            ("listLength", "<u4", value("listLength", 8)),
            ("enablePrcdBf", "<u4", int(value("enablePrcdBf", int(enable_prcd_bf)))),
            ("enable_get_genie_meas", "<u4", value("enable_get_genie_meas", 0)),
            ("enable_use_genie_nCov", "<u4", value("enable_use_genie_nCov", 0)),
            (
                "genie_nCov_method",
                "<u4",
                [
                    ord(ch)
                    for ch in value("genie_nCov_method", "genie_interfNoise_based")
                ],
            ),
            ("enable_sphere_decoder", "<u4", value("enable_sphere_decoder", 0)),
            (
                "enable_use_genie_channel_for_equalizer",
                "<u4",
                value("enable_use_genie_channel_for_equalizer", 0),
            ),
            ("enable_avg_nCov_prbs_fd", "<u4", value("enable_avg_nCov_prbs_fd", 0)),
            ("win_size_avg_nCov_prbs_fd", "<u4", value("win_size_avg_nCov_prbs_fd", 3)),
            (
                "threshold_avg_nCov_prbs_fd_dB",
                "<u4",
                value("threshold_avg_nCov_prbs_fd_dB", 3),
            ),
            (
                "enable_instant_equ_coef_cfo_corr",
                "<u4",
                value("enable_instant_equ_coef_cfo_corr", 1),
            ),
            ("bfwPowerNormAlg_selector", "<u4", value("bfwPowerNormAlg_selector", 1)),
            *(
                [("staticPuschSlotNum", "<u4", value("staticPuschSlotNum", 0))]
                if alg is not None and "staticPuschSlotNum" in alg
                else []
            ),
            ("enablePerPrgChEst", "<u4", getattr(bfw, "enable_prg_chest", 0)),
        ]
    )


def saveCsi2MapPrms(h5File: Any, SimCtrl: Any = None) -> None:
    if SimCtrl is None:
        _save_csi2_map_prms(h5File)
        return
    np = _import_numpy()
    count = int(getattr(SimCtrl, "nCsi2Maps", 0))
    current = 0
    rows = []
    sizes = np.asarray(getattr(SimCtrl, "csi2Maps_part1PrmSizes", [])).reshape(
        (
            int(getattr(SimCtrl, "MAX_NUM_CSI1_PRM", 1)),
            int(getattr(SimCtrl, "MAX_NUM_CSI2_MAPS", max(count, 1))),
        ),
        order="F",
    )
    counts = np.asarray(getattr(SimCtrl, "csi2Maps_nPart1Prms", [])).reshape(
        -1, order="F"
    )
    widths = np.asarray(getattr(SimCtrl, "csi2Maps_sumOfPrmSizes", [])).reshape(
        -1, order="F"
    )
    buffer = np.asarray(getattr(SimCtrl, "csi2Maps_buffer", [])).reshape(-1, order="F")
    for index in range(count):
        n = int(counts[index])
        field_sizes = sizes[:n, index].astype(np.uint8)
        width = int(widths[index])
        length = 2**width
        mapping = np.asarray(buffer[current : current + length], dtype=np.uint16)
        current += length
        rows.append(
            struct(
                numPart1Params=np.uint8(n),
                sizesPart1Params=field_sizes,
                mapBitWidth=np.uint8(width),
                map=mapping,
            )
        )
    hdf5_write_nv(h5File, "csi2MapPrms", rows)
    hdf5_write_nv(h5File, "nCsi2Maps", np.array([[count]], dtype=np.float64))


def _save_csi2_map_prms(h5File: Any) -> None:
    np = _import_numpy()
    import h5py  # type: ignore[import-not-found]

    dtype = np.dtype(
        {
            "names": ["numPart1Params", "sizesPart1Params", "mapBitWidth", "map"],
            "formats": [
                np.dtype("u1"),
                h5py.vlen_dtype(np.dtype("u1")),
                np.dtype("u1"),
                h5py.vlen_dtype(np.dtype("<u2")),
            ],
            "offsets": [0, 1, 17, 18],
            "itemsize": 34,
        }
    )
    data = np.empty(4, dtype=dtype)
    rows = [
        (1, [2], 2, [5, 5, 4, 4]),
        (2, [1, 2], 3, [4, 8, 10, 5, 2, 11, 20, 8]),
        (1, [2], 2, [8, 8, 3, 3]),
        (1, [2], 2, [5, 7, 8, 11]),
    ]
    for idx, (num, sizes, width, mapping) in enumerate(rows):
        data[idx] = (
            np.uint8(num),
            np.asarray(sizes, dtype=np.uint8),
            np.uint8(width),
            np.asarray(mapping, dtype=np.uint16),
        )
    h5File.create_dataset("csi2MapPrms", data=data, dtype=dtype)
    hdf5_write_nv(h5File, "nCsi2Maps", np.array([[4.0]], dtype=np.float64))


def saveMsg(h5File: Any, msg: dict[str, Any], idxMsg: int, is_new: bool) -> None:
    _save_fh_msg(h5File=h5File, msg=msg, idxMsg=idxMsg, is_new=is_new)


def _save_fh_msg(h5File: Any, msg: dict[str, Any], idxMsg: int, is_new: bool) -> None:
    np = _import_numpy()
    header = msg["header"]
    suffix = "_new" if is_new else ""
    header_name = f"MSG{idxMsg}_header{suffix}"
    payload_name = f"MSG{idxMsg}_payload{suffix}"
    reMask = _mask_to_uint(getattr(header, "reMask", [1] * 12))
    if int(header.extType) == 5:
        hdf5_write_nv(
            h5File,
            header_name,
            compound_scalar(
                [
                    ("startSymbolid", "<u4", header.startSymbolid),
                    ("sectionType", "<u4", header.sectionType),
                    ("rb", "<u4", header.rb),
                    ("symInc", "<u4", header.symInc),
                    ("startPrbc", "<u4", header.startPrbc),
                    ("numPrbc", "<u4", header.numPrbc),
                    ("reMask", "<u4", reMask),
                    ("udIqWidth", "<u4", header.udIqWidth),
                    ("udCompMeth", "<u4", header.udCompMeth),
                    ("extType", "<u4", header.extType),
                    (
                        "mcScaleReMask",
                        "<u4",
                        [
                            _mask_to_uint(row)
                            for row in np.asarray(header.mcScaleReMask)
                        ],
                    ),
                    (
                        "csf",
                        "<u4",
                        [int(v) for v in np.asarray(header.csf).reshape(-1)],
                    ),
                    (
                        "mcScaleOffset",
                        "<f8",
                        [
                            float(v)
                            for v in np.asarray(header.mcScaleOffset).reshape(-1)
                        ],
                    ),
                    ("csiRsCompression", "<u4", header.csiRsCompression),
                    ("portIdx", "<u4", header.portIdx),
                    ("nMask", "<u4", header.nMask),
                    (
                        "chanType",
                        "<u4",
                        [int(v) for v in np.asarray(header.chanType).reshape(-1)],
                    ),
                ]
            ),
        )
    else:
        fields = [
            ("startSymbolid", "<u4", header.startSymbolid),
            ("sectionType", "<u4", header.sectionType),
            ("rb", "<u4", header.rb),
            ("symInc", "<u4", header.symInc),
            ("startPrbc", "<u4", header.startPrbc),
            ("numPrbc", "<u4", header.numPrbc),
            ("reMask", "<u4", reMask),
            ("udIqWidth", "<u4", header.udIqWidth),
            ("udCompMeth", "<u4", header.udCompMeth),
            ("extType", "<u4", header.extType),
            ("csf", "<u4", header.csf),
            ("modCompScaler", "<f8", header.modCompScaler),
            ("csiRsCompression", "<u4", header.csiRsCompression),
            ("portIdx", "<u4", header.portIdx),
        ]
        if "chanType" in header:
            fields.append(("chanType", "<u4", header.chanType))
        hdf5_write_nv(h5File, header_name, compound_scalar(fields))
    hdf5_write_nv(
        h5File, payload_name, np.asarray(msg["payload"], dtype=np.uint8).reshape(-1, 1)
    )


def _mask_to_uint(mask: Any) -> int:
    return int("".join(str(1 if int(v) else 0) for v in list(mask)), 2)


def _matlab_fapi_yaml_values(value: Any, field_name: str = "") -> Any:
    """Return the YAML-visible copy produced by yamlmatlab/SnakeYAML.

    SnakeYAML renders large Java doubles such as 4278190080 as
    ``4.27819008E9``.  PyYAML 1.1 loads that spelling as a string because the
    exponent has no sign, so preserve the spelling for exact parsed-TV
    comparison without changing the numeric PDU used by the HDF5 path.
    """

    np = _import_numpy()
    if isinstance(value, dict):
        return type(value)(
            (key, _matlab_fapi_yaml_values(item, str(key)))
            for key, item in value.items()
        )
    if isinstance(value, list):
        return [_matlab_fapi_yaml_values(item, field_name) for item in value]
    if isinstance(value, tuple):
        return tuple(_matlab_fapi_yaml_values(item, field_name) for item in value)
    if field_name == "FreqDomainResource0" and isinstance(
        value, (int, float, np.generic)
    ):
        numeric = float(value)
        if abs(numeric) >= 1e9:
            mantissa, exponent = f"{numeric:.8E}".split("E")
            return f"{mantissa}E{int(exponent)}"
    return value


_HOST_SCALAR_TYPES = (type(None), bool, int, float, complex, str, bytes)


def _terminal_host_tree(
    value: Any,
    memo: dict[int, Any] | None = None,
) -> Any:
    # FAPI trees contain millions of ordinary Python scalar leaves.  Reject
    # those before the comparatively expensive Torch/container type checks.
    if type(value) in _HOST_SCALAR_TYPES:
        return value
    if memo is None:
        memo = {}
    identity = id(value)
    if identity in memo:
        return memo[identity]
    if isinstance(value, torch.Tensor):
        converted = value.detach().cpu().numpy().copy()
        memo[identity] = converted
        return converted
    if isinstance(value, dict):
        converted = type(value)()
        memo[identity] = converted
        converted.update(
            (key, _terminal_host_tree(item, memo)) for key, item in value.items()
        )
        return converted
    if isinstance(value, list):
        converted = []
        memo[identity] = converted
        converted.extend(_terminal_host_tree(item, memo) for item in value)
        return converted
    if isinstance(value, tuple):
        converted = tuple(_terminal_host_tree(item, memo) for item in value)
        memo[identity] = converted
        return converted
    return value


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to emit FAPI TVs") from exc
    return np


def write_fapi_artifact(document: Any):
    """Serialize one typed ``FapiArtifactSnapshot`` at the host boundary."""

    from aerial_lls.sim.control.fapi_artifact import FapiArtifactSnapshot

    if not isinstance(document, FapiArtifactSnapshot):
        raise TypeError("FAPI writer requires a FapiArtifactSnapshot")
    arguments, keywords = document.writer_arguments()
    # A mixed-slot grid can be retained by both cuPHY and FAPI artifacts.  Use
    # the tensor-version cache at this typed boundary so the second writer does
    # not repeat the device-to-host copy; nested metadata is still converted by
    # ``saveTV_FAPI`` with its case-local identity memo.
    host_arguments = tuple(
        tensor_to_numpy_snapshot(value) if isinstance(value, torch.Tensor) else value
        for value in arguments
    )
    return saveTV_FAPI(*host_arguments, **keywords)


__all__ = [
    "saveTV_FAPI",
    "setCellConfig",
    "savePrachConfig",
    "savePdu",
    "saveTimeline",
    "saveDigitalBeamformingTable",
    "savePrecodingMatrix",
    "saveAlgConfig",
    "saveCsi2MapPrms",
    "saveMsg",
    "write_fapi_artifact",
]
