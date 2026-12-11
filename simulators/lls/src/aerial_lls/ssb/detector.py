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

"""Complete structural translation of ``ssb/detSsb.m``."""

from __future__ import annotations

import importlib
from copy import deepcopy

import numpy as np
import torch

from aerial_lls.interop.matlab.structure import struct
from aerial_lls.runtime import request_artifact
from aerial_lls.runtime.layout import reshape_fortran
from aerial_lls.runtime.small_channels import resolve_small_channel_backend
from aerial_lls.ssb.genSsbIdx import genSsbIdx
from aerial_lls.ssb.reference_cache import (
    dmrs_bank_numpy,
    dmrs_bank_torch,
    indices_torch,
    pss_bank_numpy,
    pss_bank_torch,
    sss_bank_numpy,
    sss_bank_torch,
)


def detSsb(pdu, ssb, carrier, Xtf):
    if pdu.betaPss not in (0, 1):
        raise ValueError("Unknown betaPss")
    prm = struct(
        NID=carrier.N_ID_CELL,
        SFN=carrier.idxFrame,
        nHF=ssb.n_hf,
        Lmax=ssb.L_max,
        beta_pss=1 if pdu.betaPss == 0 else 10 ** (3 / 20),
        beta_sss=1,
        k_SSB=pdu.ssbSubcarrierOffset,
        blockIndex=pdu.ssbBlockIndex,
        t0=pdu.nSSBStartSymbol,
        f0=(pdu.ssbSubcarrierOffset + pdu.SsbOffsetPointA * carrier.N_sc_RB)
        / 2**carrier.mu,
        enablePrcdBf=pdu.enablePrcdBf,
        PM_W=pdu.PM_W,
    )
    payload, error = detSsb_cuphy(prm, Xtf)
    SimCtrl = _sim_ctrl()
    if (
        SimCtrl.genTV.enableUE
        and SimCtrl.genTV.enable
        and SimCtrl.genTV.cuPHY
        and carrier.idxSlotInFrame in SimCtrl.genTV.slotIdx
    ):
        name = f"{SimCtrl.genTV.TVname}_SSB_UE_CUPHY_s{carrier.idxSlotInFrame}p{pdu.ssbPduIdx - 1}"
        if not request_artifact(
            "ssb.ue", SimCtrl.genTV.tvDirName, name, payload, prm, Xtf
        ):
            raise RuntimeError("SSB GenTV requires a post-commit artifact collector")
        SimCtrl.genTV.idx += 1
    return payload, error


def detSsb_cuphy(SSTxParams, Xtf):
    if (
        isinstance(Xtf, torch.Tensor)
        and resolve_small_channel_backend("ssb", Xtf) == "numpy"
    ):
        from aerial_lls.runtime.host_boundary import (
            enter_registered_host_numerical_boundary,
        )

        local = deepcopy(SSTxParams)
        f0, t0 = int(local.f0), int(local.t0)
        local.f0 = 0
        local.t0 = 0
        with enter_registered_host_numerical_boundary(
            "reference-control-channel-decode"
        ):
            block = Xtf[f0 : f0 + 240, t0 : t0 + 4, :].detach().cpu().numpy()
            return _detSsb_cuphy_impl(local, block)
    return _detSsb_cuphy_impl(SSTxParams, Xtf)


def _detSsb_cuphy_impl(SSTxParams, Xtf):
    tensor_path = isinstance(Xtf, torch.Tensor)
    grid = Xtf if tensor_path else np.asarray(Xtf)
    block = grid[
        int(SSTxParams.f0) : int(SSTxParams.f0) + 240,
        int(SSTxParams.t0) : int(SSTxParams.t0) + 4,
        :,
    ]
    pss_idx = np.arange(56, 183)
    sss_idx = pss_idx + 480
    flat = (
        reshape_fortran(block, (960, block.shape[2]))
        if tensor_path
        else block.reshape((960, block.shape[2]), order="F")
    )
    if tensor_path:
        pss_rx = flat[torch.as_tensor(pss_idx, dtype=torch.long, device=grid.device)]
        pss_refs = pss_bank_torch(grid.device, grid.dtype)
        pss_cor = torch.mean(torch.abs(torch.conj(pss_refs) @ pss_rx), dim=1)
        nid2 = int(torch.argmax(pss_cor).item())
        sss_rx = flat[torch.as_tensor(sss_idx, dtype=torch.long, device=grid.device)]
        sss_refs = sss_bank_torch(nid2, grid.device, grid.dtype)
        sss_cor = torch.mean(torch.abs(torch.conj(sss_refs) @ sss_rx), dim=1)
        nid = 3 * int(torch.argmax(sss_cor).item()) + nid2
    else:
        pss_rx = flat[pss_idx]
        pss_cor = np.mean(np.abs(np.conj(pss_bank_numpy()) @ pss_rx), axis=1)
        nid2 = int(np.argmax(pss_cor))
        sss_rx = flat[sss_idx]
        sss_cor = np.mean(np.abs(np.conj(sss_bank_numpy(nid2)) @ sss_rx), axis=1)
        nid = 3 * int(np.argmax(sss_cor)) + nid2
    if tensor_path:
        qam_idx, dmrs_idx, _pss_idx, _sss_idx = indices_torch(nid, grid.device)
        dmrs_bank = dmrs_bank_torch(nid, grid.device, grid.dtype)
        dmrs_rx = flat[dmrs_idx]
        correlations = torch.mean(torch.abs(torch.conj(dmrs_bank) @ dmrs_rx), dim=1)
        ibar = int(torch.argmax(correlations).item())
    else:
        indices = genSsbIdx(nid)
        qam_idx, dmrs_idx = indices.qam_idx, indices.dmrs_idx
        dmrs_bank = dmrs_bank_numpy(nid)
        dmrs_rx = flat[dmrs_idx]
        correlations = np.mean(np.abs(np.conj(dmrs_bank) @ dmrs_rx), axis=1)
        ibar = int(np.argmax(correlations))
    if SSTxParams.Lmax == 4:
        _unused_nhf, block_idx = ibar // 4, ibar % 4
    elif SSTxParams.Lmax in (8, 64):
        block_idx, _unused_nhf = ibar, 0
    else:
        raise ValueError("L_max is not supported")
    dmrs = dmrs_bank[ibar]
    estimate = dmrs_rx * (
        torch.conj(dmrs)[:, None] if tensor_path else np.conj(dmrs)[:, None]
    )
    qam = flat[qam_idx, :]
    n_rb = qam.shape[0] // 9
    if tensor_path:
        channel = torch.conj(estimate.reshape(n_rb, 3, -1).mean(dim=1))
        equal = (qam.reshape(n_rb, 9, -1) * channel[:, None, :]).reshape(
            -1, block.shape[2]
        )
        mean_soft = torch.view_as_real(equal).permute(0, 2, 1).mean(dim=2).reshape(-1)
    else:
        channel = np.conj(estimate.reshape(n_rb, 3, -1).mean(axis=1))
        equal = (qam.reshape(n_rb, 9, -1) * channel[:, None, :]).reshape(
            -1, block.shape[2]
        )
        mean_equal = equal.mean(axis=1)
        mean_soft = np.column_stack((mean_equal.real, mean_equal.imag)).reshape(-1)
    descrambled = _required("aerial_lls.ssb.pbch_descrambling", "pbch_descrambling")(
        mean_soft, 864, nid, SSTxParams.Lmax, block_idx
    )
    if tensor_path:
        from aerial_lls.runtime.host_boundary import (
            enter_registered_host_numerical_boundary,
        )

        with enter_registered_host_numerical_boundary(
            "reference-control-channel-decode"
        ):
            decode_input = descrambled.detach().cpu().numpy()
            result = _required("aerial_lls.ssb.bchDecoder", "bchDecoder")(
                decode_input, 8, SSTxParams.Lmax, nid
            )
    else:
        result = _required("aerial_lls.ssb.bchDecoder", "bchDecoder")(
            descrambled, 8, SSTxParams.Lmax, nid
        )
    payload = np.asarray(result[2], dtype=np.uint8).reshape(-1)
    return payload, result[1]


def _required(module, name):
    return getattr(importlib.import_module(module), name)


def _sim_ctrl():
    from aerial_lls.runtime.configuration_context import SimCtrl

    if SimCtrl is None:
        raise RuntimeError("Global SimCtrl has not been initialized")
    return SimCtrl
