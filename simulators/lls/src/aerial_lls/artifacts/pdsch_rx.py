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

"""Post-commit PDSCH UE cuPHY artifact renderer."""

from __future__ import annotations

import numpy as np
import torch

from aerial_lls.artifacts.csirs_parameters import csirs_pars_array
from aerial_lls.artifacts.policy import artifact_h5_path
from aerial_lls.artifacts.serialization.hdf5_write_nv import (
    compound_scalar,
    create_h5_file,
    hdf5_write_nv,
    ue_group_pars_array,
    uint8_convert,
)
from aerial_lls.artifacts.simulation import register_artifact_renderer
from aerial_lls.fronthaul.oranCompress import oranCompress as oranCompress
from aerial_lls.runtime.host_snapshot import tensor_to_numpy_snapshot
from aerial_lls.runtime.profiling import profile_start, record_profile_event


def saveTV_pdsch_cuphy(
    tvDirName, TVname, UegList, payloads, params, Xtf, Xtf_remap, csirsPduList, SimCtrl
) -> None:
    with create_h5_file(artifact_h5_path(tvDirName, TVname)) as h5:
        # Artifact sizes and CSI-RS descriptors (saveTV_pdsch_cuphy in
        # detPdsch.m).
        n_pdu = len(params)
        n_ueg = len(UegList)
        n_csirs = len(csirsPduList)
        # UE-group allocation and DMRS parameters.
        dmrs_pars = []
        ue_grp_pars = []
        ue_grp_idx_lists = []
        for idx_ueg, ueg in enumerate(UegList):
            idx_pdu = int(ueg.idxPdu[0])
            p = params[idx_pdu]
            ue_prm_idxs = [int(value) for value in ueg.idxPdu]
            ue_grp_idx_lists.append(ue_prm_idxs)
            ue_prm_value = ue_prm_idxs[0] if len(ue_prm_idxs) == 1 else ue_prm_idxs
            ue_grp_pars.append(
                compound_scalar(
                    [
                        ("cellIdx", "<u2", 0),
                        ("dmrsIdx", "<f8", float(idx_ueg)),
                        ("startPrb", "<u2", p.startPrb - 1),
                        ("nPrb", "<u2", p.nPrb),
                        ("nUes", "<u2", len(ue_prm_idxs)),
                        ("UePrmIdxs", "<u2", ue_prm_value),
                        ("dmrsSymLocBmsk", "<u2", _symidx_bitmask(p.symIdx_dmrs)),
                        ("pdschStartSym", "u1", p.startSym - 1),
                        ("nPdschSym", "u1", p.nSym),
                    ]
                )[0]
            )
            dmrs_fields = []
            if int(SimCtrl.relNum) == 2240:
                dmrs_fields.extend(
                    [
                        ("dmrsAddlnPos", "u1", p.AdditionalPosition),
                        ("dmrsMaxLen", "u1", p.maxLength),
                    ]
                )
            dmrs_fields.extend(
                [
                    ("nDmrsCdmGrpsNoData", "u1", p.numDmrsCdmGrpsNoData),
                    ("dmrsScramId", "<u2", p.N_dmrs_id),
                ]
            )
            dmrs_pars.append(compound_scalar(dmrs_fields)[0])

        # Per-PDU UE/codeword parameters and decoded reference outputs.
        ue_pars = []
        cw_pars = []
        for idx, (payload, p) in enumerate(zip(payloads, params)):
            dmrs_port_bitmask, n_port_index = _port_masks(p.portIdx, p.nl)
            ue_pars.append(
                compound_scalar(
                    [
                        ("ueGrpIdx", "<u2", p.idxUeg),
                        ("scid", "u1", p.n_scid),
                        ("nUeLayers", "u1", p.nl),
                        ("nPortIndex", "<u4", n_port_index),
                        ("dmrsPortBmsk", "<u2", dmrs_port_bitmask),
                        ("rnti", "<u2", p.n_rnti),
                        ("dataScramId", "<u2", p.N_id),
                        ("nCw", "u1", 1),
                        ("CwIdxs", "<u2", idx),
                        ("enablePrcdBf", "<u2", p.enablePrcdBf),
                        ("beta_qam", "<f4", p.beta_qam),
                        ("beta_dmrs", "<f4", p.beta_dmrs),
                        ("refPoint", "u1", p.refPoint),
                        ("BWPStart", "<u2", p.BWPStart),
                    ]
                )[0]
            )
            # MATLAB applies length() to the scalar payload structure here,
            # so uint32(length(pdsch_payload)/8) is zero for every PDU.
            cw_pars.append(
                compound_scalar(
                    [
                        ("ueIdx", "<u2", idx),
                        ("mcsTableIndex", "u1", p.mcsTable),
                        ("mcsIndex", "u1", p.mcsIndex),
                        ("rv", "u1", p.rvIdx),
                        ("tbStartOffset", "<u4", 0),
                        ("tbSize", "<u4", 0),
                        ("I_LBRM", "u1", p.I_LBRM),
                        ("maxLayers", "u1", p.maxLayers),
                        ("maxQm", "u1", p.maxQm),
                        ("n_PRB_LBRM", "<u2", p.n_PRB_LBRM),
                    ]
                )[0]
            )
            hdf5_write_nv(
                h5, f"tb{idx}_payload", uint8_convert(_to_numpy(payload.Tb, TVname), 0)
            )
            hdf5_write_nv(
                h5, f"tb{idx}_tbErr", np.asarray([[_scalar(payload.tbErr)]], np.uint8)
            )
            hdf5_write_nv(
                h5,
                f"tb{idx}_cbErr",
                _to_numpy(payload.cbErr, TVname).astype(np.uint8).reshape(-1, 1),
            )
            pm_w = np.asarray(p.PM_W)
            pm_w = (
                pm_w.astype(np.complex64) if pm_w.size else np.zeros((0, 0), np.float32)
            )
            hdf5_write_nv(h5, f"tb{idx}_PM_W", pm_w, "fp16")

        # Cell-static, cell-dynamic, and slot aggregation parameters.
        p = params[-1]
        cell_stat_pars = compound_scalar(
            [
                ("phyCellId", "<u2", p.N_ID_CELL),
                ("nRxAnt", "<u2", p.numRxAnt),
                ("nTxAnt", "<u2", p.numTxAnt),
                ("nPrbUlBwp", "<u2", p.N_grid_size_mu),
                ("nPrbDlBwp", "<u2", p.N_grid_size_mu),
                ("mu", "u1", p.mu),
                ("beta_dmrs", "<f4", 1.0),
                ("beta_qam", "<f4", 1.0),
            ]
        )
        cell_dyn_pars = compound_scalar(
            [
                ("cellStatIdx", "<u2", 0),
                ("cellDynIdx", "<u2", 0),
                ("slotNum", "<u2", p.slotNumber),
                ("testModel", "u1", p.testModel),
                ("pdschStartSym", "u1", 0),
                ("nPdschSym", "u1", 0),
                ("dmrsSymLocBmsk", "<u2", 0),
                ("nCsirsPrms", "<u2", n_csirs),
                ("csirsPrmsOffset", "<u2", 0),
            ]
        )
        cell_grp_dyn_pars = compound_scalar(
            [
                ("nCells", "<u2", 1),
                ("nUeGrps", "<u2", n_ueg),
                ("nUes", "<u2", n_pdu),
                ("nCws", "<u2", n_pdu),
            ]
        )
        csirs_pars = csirs_pars_array(np, csirsPduList)
        # Top-level cuPHY parameter arrays and frequency-domain inputs.
        hdf5_write_nv(h5, "cellStat_pars", cell_stat_pars)
        hdf5_write_nv(h5, "dmrs_pars", np.asarray(dmrs_pars, dtype=dmrs_pars[0].dtype))
        hdf5_write_nv(h5, "cellDyn_pars", cell_dyn_pars)
        hdf5_write_nv(
            h5, "ueGrp_pars", _ue_grp_pars_array(ue_grp_pars, ue_grp_idx_lists)
        )
        hdf5_write_nv(h5, "ue_pars", np.asarray(ue_pars, dtype=ue_pars[0].dtype))
        hdf5_write_nv(h5, "cw_pars", np.asarray(cw_pars, dtype=cw_pars[0].dtype))
        hdf5_write_nv(h5, "cellGrpDyn_pars", cell_grp_dyn_pars)
        hdf5_write_nv(h5, "csirs_pars", csirs_pars)
        hdf5_write_nv(
            h5,
            "Xtf",
            _to_numpy(Xtf, TVname).astype(np.complex128, copy=False),
            "fp16",
        )


def _symidx_bitmask(sym_idx_dmrs):
    mask = 0
    for symbol in sym_idx_dmrs:
        mask |= 1 << (int(symbol) - 1)
    return mask


def _port_masks(port_idx, nl):
    dmrs_port_bitmask = 0
    n_port_index = 0
    for idx, port in enumerate(list(port_idx)[: int(nl)]):
        zero_based = int(port) - 1
        dmrs_port_bitmask |= 1 << zero_based
        n_port_index |= zero_based << (28 - 4 * idx)
    return dmrs_port_bitmask, n_port_index


def _ue_grp_pars_array(records, idx_lists):
    return ue_group_pars_array(np, records, idx_lists)


def _to_numpy(value, tv_name=None):
    if isinstance(value, torch.Tensor):
        started = profile_start(synchronize_device=True)
        result = tensor_to_numpy_snapshot(value)
        record_profile_event(
            "pdsch_rx.host_transfer",
            started,
            elements=int(value.numel()),
            source_dtype=str(value.dtype),
            tv_name=tv_name,
        )
        return result
    return np.asarray(value)


def _scalar(value):
    return value.item() if isinstance(value, torch.Tensor) else value


def write_pdsch_tv_snapshot(snapshot) -> bool:
    """Materialize one accepted deferred PDSCH UE snapshot."""

    if snapshot is None:
        return False
    started = profile_start(synchronize_device=True)
    saveTV_pdsch_cuphy(
        tvDirName=snapshot.tvDirName,
        TVname=snapshot.TVname,
        UegList=snapshot.UegList,
        payloads=snapshot.payloads,
        params=snapshot.params,
        Xtf=snapshot.Xtf,
        Xtf_remap=snapshot.Xtf_remap,
        csirsPduList=snapshot.csirsPduList,
        SimCtrl=snapshot.SimCtrl,
    )
    record_profile_event(
        "pdsch_rx.artifact_write",
        started,
        synchronize_device=True,
        tv_name=snapshot.TVname,
    )
    return True


register_artifact_renderer("pdsch.ue", write_pdsch_tv_snapshot)

__all__ = ["saveTV_pdsch_cuphy", "write_pdsch_tv_snapshot"]
