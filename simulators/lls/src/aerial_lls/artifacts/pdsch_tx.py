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

"""Post-commit PDSCH gNB cuPHY artifact renderer."""

from __future__ import annotations

import torch

from aerial_lls.artifacts.csirs_parameters import csirs_pars_array
from aerial_lls.artifacts.policy import artifact_h5_path
from aerial_lls.artifacts.serialization.hdf5_write_nv import (
    compound_scalar,
    create_h5_file,
    hdf5_write_nv,
    uint8_convert,
)
from aerial_lls.artifacts.serialization.hdf5_write_nv import (
    ue_group_pars_array as _ue_grp_pars_array,
)
from aerial_lls.artifacts.simulation import register_artifact_renderer
from aerial_lls.fronthaul.oranCompress import oranCompress as oranCompress
from aerial_lls.runtime.host_snapshot import tensor_to_numpy_snapshot


def saveTV_pdsch_cuphy(
    tvDirName,
    TVname,
    UegList,
    pdsch_payload_list,
    PdschParamsList,
    Xtf,
    Xtf_remap,
    txDataList,
    csirsPduList,
    SimCtrl=None,
) -> None:
    np = _import_numpy()
    h5File = create_h5_file(artifact_h5_path(tvDirName, TVname))
    try:
        # Artifact sizes and shared workspaces (saveTV_pdsch_cuphy in
        # genPdsch.m).
        nPdu = len(PdschParamsList)
        nUeg = len(UegList)
        nCsirs = len(csirsPduList)
        InputData = []
        tbCrc_buffer = np.zeros((nPdu, 1), dtype=np.uint32)

        csirs_pars = csirs_pars_array(np, csirsPduList)
        dmrs_pars = []
        ueGrp_pars = []
        ue_grp_idx_lists = []
        ue_pars = []
        cw_pars = []
        offset = 0

        # UE-group allocation and DMRS parameters.
        for idxUeg in range(nUeg):
            idxPdu = UegList[idxUeg].idxPdu[0]
            PdschParams = PdschParamsList[idxPdu]
            rbBitmap_uint8 = [0] * 36
            if PdschParams.resourceAlloc == 0:
                rbBitmap_uint8 = _pack_rb_bitmap(PdschParams.rbBitmap)
            dmrs_sym_loc_bmsk = _symidx_bitmask(PdschParams.symIdx_dmrs)
            ue_prm_idxs = UegList[idxUeg].idxPdu
            ue_grp_idx_lists.append(ue_prm_idxs)
            ue_prm_idxs_value = ue_prm_idxs[0] if len(ue_prm_idxs) == 1 else ue_prm_idxs
            ueGrp_pars.append(
                compound_scalar(
                    [
                        ("cellIdx", "<u2", 0),
                        ("dmrsIdx", "<f8", float(idxUeg)),
                        ("resourceAlloc", "u1", PdschParams.resourceAlloc),
                        ("rbBitmap", "u1", rbBitmap_uint8),
                        ("startPrb", "<u2", PdschParams.startPrb - 1),
                        ("nPrb", "<u2", PdschParams.nPrb),
                        ("nUes", "<u2", len(UegList[idxUeg].idxPdu)),
                        ("UePrmIdxs", "<u2", ue_prm_idxs_value),
                        ("dmrsSymLocBmsk", "<u2", dmrs_sym_loc_bmsk),
                        ("pdschStartSym", "u1", PdschParams.startSym - 1),
                        ("nPdschSym", "u1", PdschParams.nSym),
                    ]
                )[0]
            )
            dmrs_fields = []
            if SimCtrl is not None and int(SimCtrl.relNum) == 2240:
                dmrs_fields.extend(
                    [
                        ("dmrsAddlnPos", "u1", PdschParams.AdditionalPosition),
                        ("dmrsMaxLen", "u1", PdschParams.maxLength),
                    ]
                )
            dmrs_fields.append(
                ("nDmrsCdmGrpsNoData", "u1", PdschParams.numDmrsCdmGrpsNoData)
            )
            dmrs_pars.append(compound_scalar(dmrs_fields)[0])

        # Per-PDU UE/codeword parameters and transmitter references.
        for idxPdu in range(nPdu):
            pdsch_payload = pdsch_payload_list[idxPdu]
            PdschParams = PdschParamsList[idxPdu]
            txData = txDataList[idxPdu]

            dmrs_port_bitmask = 0
            nPortIndex = 0
            for idx, port in enumerate(PdschParams.portIdx):
                port_zero_based = port - 1
                dmrs_port_bitmask |= 1 << port_zero_based
                nPortIndex |= port_zero_based << (28 - 4 * idx)

            ue_pars.append(
                compound_scalar(
                    [
                        ("ueGrpIdx", "<u2", PdschParams.idxUeg),
                        ("scid", "u1", PdschParams.n_scid),
                        ("dmrsScramId", "<u2", PdschParams.N_dmrs_id),
                        ("nlAbove16", "u1", PdschParams.nlAbove16),
                        ("nUeLayers", "u1", PdschParams.nl),
                        ("nPortIndex", "<u4", nPortIndex),
                        ("dmrsPortBmsk", "<u2", dmrs_port_bitmask),
                        ("rnti", "<u2", PdschParams.n_rnti),
                        ("dataScramId", "<u2", PdschParams.N_id),
                        ("nCw", "u1", 1),
                        ("CwIdxs", "<u2", idxPdu),
                        ("enablePrcdBf", "<u2", PdschParams.enablePrcdBf),
                        ("beta_qam", "<f4", PdschParams.beta_qam),
                        ("beta_dmrs", "<f4", PdschParams.beta_dmrs),
                        ("refPoint", "u1", PdschParams.refPoint),
                        ("BWPStart", "<u2", PdschParams.BWPStart),
                    ]
                )[0]
            )
            cw_pars.append(
                compound_scalar(
                    [
                        ("ueIdx", "<u2", idxPdu),
                        ("mcsTableIndex", "u1", PdschParams.mcsTable),
                        ("mcsIndex", "u1", PdschParams.mcsIndex),
                        ("qamModOrder", "u1", PdschParams.qam),
                        ("targetCodeRate", "<u2", PdschParams.codeRate * 10),
                        ("rv", "u1", PdschParams.rvIdx),
                        ("tbStartOffset", "<u4", offset),
                        ("tbSize", "<u4", _matlab_round(len(pdsch_payload) / 8)),
                        ("I_LBRM", "u1", PdschParams.I_LBRM),
                        ("maxLayers", "u1", PdschParams.maxLayers),
                        ("maxQm", "u1", PdschParams.maxQm),
                        ("n_PRB_LBRM", "<u2", PdschParams.n_PRB_LBRM),
                    ]
                )[0]
            )
            offset += _matlab_round(len(pdsch_payload) / 8)

            crc_bits = _to_numpy(txData.crc).astype(np.uint32, copy=False).reshape(-1)
            tbCrc_buffer[idxPdu, 0] = np.sum(
                crc_bits * (np.uint32(2) ** np.arange(crc_bits.size, dtype=np.uint32))
            )
            InputData.append(uint8_convert(_to_numpy(txData.Tb), 0))

            hdf5_write_nv(
                h5File,
                f"tb{idxPdu}_inputdata",
                _to_numpy(txData.Tb).astype(np.uint8, copy=False).reshape(-1, 1),
            )
            hdf5_write_nv(h5File, f"tb{idxPdu}_cbs", _uint8_matrix(np, txData.TbCbs))
            hdf5_write_nv(
                h5File, f"tb{idxPdu}_codedcbs", _uint8_matrix(np, txData.TbCodedCbs)
            )
            hdf5_write_nv(
                h5File, f"tb{idxPdu}_ratematcbs", _uint8_row(np, txData.TbRateMatCbs)
            )
            hdf5_write_nv(
                h5File,
                f"tb{idxPdu}_scramcbs",
                _to_numpy(txData.TbScramCbs).astype(np.uint8),
            )
            hdf5_write_nv(
                h5File,
                f"tb{idxPdu}_layer_mapped",
                _to_numpy(txData.TbLayerMapped).astype(np.uint8),
            )
            hdf5_write_nv(
                h5File,
                f"tb{idxPdu}_qams",
                _to_numpy(txData.Qams_scaled).astype(np.complex128, copy=False),
                "fp16",
            )
            PM_W = np.asarray(PdschParams.PM_W, dtype=np.complex64)
            if PM_W.size == 0:
                PM_W = np.zeros((0, 0), dtype=np.complex64)
            hdf5_write_nv(h5File, f"tb{idxPdu}_PM_W", PM_W, "fp16")

        # Cell-static, cell-dynamic, and slot aggregation parameters.
        PdschParams = PdschParamsList[-1]
        cellStat_pars = compound_scalar(
            [
                ("phyCellId", "<u2", PdschParams.N_ID_CELL),
                ("nRxAnt", "<u2", PdschParams.numRxAnt),
                ("nTxAnt", "<u2", PdschParams.numTxAnt),
                ("nPrbUlBwp", "<u2", PdschParams.N_grid_size_mu),
                ("nPrbDlBwp", "<u2", PdschParams.N_grid_size_mu),
                ("mu", "u1", PdschParams.mu),
            ]
        )
        cellDyn_pars = compound_scalar(
            [
                ("cellStatIdx", "<u2", 0),
                ("cellDynIdx", "<u2", 0),
                ("slotNum", "<u2", PdschParams.slotNumber),
                ("testModel", "u1", PdschParams.testModel),
                ("pdschStartSym", "u1", 0),
                ("nPdschSym", "u1", 0),
                ("dmrsSymLocBmsk", "<u2", 0),
                ("nCsirsPrms", "<u2", nCsirs),
                ("csirsPrmsOffset", "<u2", 0),
            ]
        )
        cellGrpDyn_pars = compound_scalar(
            [
                ("nCells", "<u2", 1),
                ("nUeGrps", "<u2", nUeg),
                ("nUes", "<u2", nPdu),
                ("nCws", "<u2", nPdu),
            ]
        )

        # Top-level cuPHY parameter arrays and frequency-domain inputs.
        hdf5_write_nv(h5File, "cellStat_pars", cellStat_pars)
        hdf5_write_nv(
            h5File, "dmrs_pars", np.asarray(dmrs_pars, dtype=dmrs_pars[0].dtype)
        )
        hdf5_write_nv(h5File, "cellDyn_pars", cellDyn_pars)
        hdf5_write_nv(
            h5File, "ueGrp_pars", _ue_grp_pars_array(np, ueGrp_pars, ue_grp_idx_lists)
        )
        hdf5_write_nv(h5File, "ue_pars", np.asarray(ue_pars, dtype=ue_pars[0].dtype))
        hdf5_write_nv(h5File, "cw_pars", np.asarray(cw_pars, dtype=cw_pars[0].dtype))
        hdf5_write_nv(h5File, "cellGrpDyn_pars", cellGrpDyn_pars)
        hdf5_write_nv(h5File, "csirs_pars", csirs_pars)
        hdf5_write_nv(
            h5File,
            "Xtf",
            _to_numpy(Xtf).astype(np.complex128, copy=False),
            "fp16",
        )
        hdf5_write_nv(h5File, "tbCrcBuffer", tbCrc_buffer)
        hdf5_write_nv(
            h5File,
            "InputData",
            np.vstack(InputData) if InputData else np.zeros((0, 1), dtype=np.uint8),
        )
    finally:
        h5File.close()


def _uint8_matrix(np, values):
    arr = _to_numpy(values)
    if arr.size == 0:
        return np.zeros((0, 0), dtype=np.uint8)
    return np.maximum(arr, 0).astype(np.uint8)


def _uint8_row(np, values):
    arr = _to_numpy(values).astype(np.uint8, copy=False)
    if arr.ndim == 1:
        return arr.reshape(-1, 1)
    return arr


def _symidx_bitmask(symIdx_dmrs):
    mask = 0
    for sym in symIdx_dmrs:
        mask |= 1 << (sym - 1)
    return mask


def _pack_rb_bitmap(bits):
    values = [int(value) for value in bits]
    values = (values + [0] * 288)[:288]
    return [
        sum(values[8 * byte + bit] << bit for bit in range(8)) for byte in range(36)
    ]


def _matlab_round(value):
    import math

    return math.floor(value + 0.5) if value >= 0 else math.ceil(value - 0.5)


def _import_numpy():
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Install numpy to run native PDSCH resource-grid embedding"
        ) from exc
    return np


def _to_numpy(value):
    if isinstance(value, torch.Tensor):
        return tensor_to_numpy_snapshot(value)
    return _import_numpy().asarray(value)


register_artifact_renderer("pdsch.gnb", saveTV_pdsch_cuphy)

__all__ = ["saveTV_pdsch_cuphy"]
