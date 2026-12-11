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

"""Line-by-line translation of ``derive_DL_eq.m``."""

from __future__ import annotations

import numpy as np
import torch

from aerial_lls.runtime.device_constants import device_tuple


def derive_DL_eq(dmrs_ch, symIdx_data, symIdx_dmrs, numDmrsCdmGrpsNoData):
    if isinstance(dmrs_ch, torch.Tensor):
        return derive_DL_eq_torch(
            dmrs_ch=dmrs_ch,
            symIdx_data=symIdx_data,
            symIdx_dmrs=symIdx_dmrs,
            numDmrsCdmGrpsNoData=numDmrsCdmGrpsNoData,
        )
    dmrs_ch = np.asarray(dmrs_ch)
    data_sym = np.asarray(symIdx_data, dtype=int).reshape(-1)
    dmrs_sym = np.asarray(symIdx_dmrs, dtype=int).reshape(-1)
    add_pos = len(dmrs_sym) != 1
    if len(dmrs_sym) > 1 and dmrs_sym[1] - dmrs_sym[0] == 1:
        dmrs_sym = dmrs_sym[::2]
        if len(dmrs_sym) == 1:
            add_pos = False
    if int(numDmrsCdmGrpsNoData) == 1:
        data_sym = np.arange(
            min(data_sym[0], dmrs_sym[0]), max(data_sym[-1], dmrs_sym[-1]) + 1
        )
    data_ch = np.empty(
        (dmrs_ch.shape[0], len(data_sym), dmrs_ch.shape[2], dmrs_ch.shape[3]),
        dtype=np.result_type(dmrs_ch.dtype, np.float64),
    )
    for pos, symbol in enumerate(data_sym):
        if add_pos:
            upper = int(np.searchsorted(dmrs_sym, symbol, side="right"))
            upper = min(max(upper, 1), len(dmrs_sym) - 1)
            lower = upper - 1
            distance = dmrs_sym[upper] - dmrs_sym[lower]
            a1 = (dmrs_sym[upper] - symbol) / distance
            a2 = (symbol - dmrs_sym[lower]) / distance
            data_ch[:, pos] = a1 * dmrs_ch[:, lower] + a2 * dmrs_ch[:, upper]
        else:
            data_ch[:, pos] = dmrs_ch[:, 0]
    first_channel = _matlab_channel_matrix(data_ch[0, 0])
    eq_coef = np.empty(
        (
            dmrs_ch.shape[0],
            len(data_sym),
            first_channel.shape[1],
            first_channel.shape[0],
        ),
        dtype=np.result_type(data_ch.dtype, np.float64),
    )
    for pos_sym in range(len(data_sym)):
        for pos_re in range(dmrs_ch.shape[0]):
            H = _matlab_channel_matrix(data_ch[pos_re, pos_sym])
            eq_coef[pos_re, pos_sym] = H.conj().T @ np.linalg.inv(H @ H.conj().T)
    return eq_coef


def derive_DL_eq_torch(dmrs_ch, symIdx_data, symIdx_dmrs, numDmrsCdmGrpsNoData):
    """Torch PDSCH interpolation/ZF equalizer.

    The MATLAB translation originally issued one ``torch.linalg.inv`` kernel
    per RE and data symbol.  Full-band multi-UE PDSCH therefore launched tens
    of thousands of tiny kernels.  Preserve the same matrix orientation while
    evaluating all RE/symbol matrices as one batched inverse.
    """
    data_values = [int(value) for value in symIdx_data]
    dmrs_values = [int(value) for value in symIdx_dmrs]
    data_sym = device_tuple(
        tuple(data_values), torch.long, str(dmrs_ch.device)
    ).reshape(-1)
    dmrs_sym = device_tuple(
        tuple(dmrs_values), torch.long, str(dmrs_ch.device)
    ).reshape(-1)
    add_pos = dmrs_sym.numel() != 1
    if len(dmrs_values) > 1 and dmrs_values[1] - dmrs_values[0] == 1:
        # ``searchsorted`` requires a contiguous boundary tensor.  The stride-2
        # view also produced a runtime warning on every double-DMRS PDSCH.
        dmrs_sym = dmrs_sym[::2].contiguous()
        add_pos = dmrs_sym.numel() != 1
    if int(numDmrsCdmGrpsNoData) == 1:
        lower = min(data_values[0], dmrs_values[0])
        upper = max(data_values[-1], dmrs_values[-1])
        data_sym = torch.arange(
            lower, upper + 1, dtype=torch.long, device=dmrs_ch.device
        )
    if add_pos:
        upper = torch.searchsorted(dmrs_sym, data_sym.contiguous(), right=True)
        upper = upper.clamp(1, dmrs_sym.numel() - 1)
        lower = upper - 1
        distance = (dmrs_sym[upper] - dmrs_sym[lower]).to(dmrs_ch.real.dtype)
        upper_weight = (dmrs_sym[upper] - data_sym).to(dmrs_ch.real.dtype) / distance
        lower_weight = (data_sym - dmrs_sym[lower]).to(dmrs_ch.real.dtype) / distance
        data_ch = (
            upper_weight[None, :, None, None] * dmrs_ch[:, lower]
            + lower_weight[None, :, None, None] * dmrs_ch[:, upper]
        )
    else:
        data_ch = dmrs_ch[:, 0:1].expand(-1, data_sym.numel(), -1, -1)

    # ``data_ch`` is [RE, symbol, layer, antenna].  MATLAB squeeze plus the
    # single-column transpose maps [..., layer, 1] to [..., 1, layer]; all
    # other matrices already have the required [layer, antenna] orientation.
    H = data_ch.transpose(-2, -1) if data_ch.shape[-1] == 1 else data_ch
    hermitian = H.conj().transpose(-2, -1)
    gram = H @ hermitian
    # ``torch.linalg.inv`` performs a host-visible solver error check, which
    # invalidates CUDA stream capture.  ``inv_ex(check_errors=False)`` keeps
    # the same batched numerical operation without synchronizing the host.
    inverse, _info = torch.linalg.inv_ex(gram, check_errors=False)
    return hermitian @ inverse


__all__ = ["derive_DL_eq", "derive_DL_eq_torch"]


def _matlab_channel_matrix(channel):
    """Reproduce ``squeeze`` plus the source's single-column transpose."""
    H = np.squeeze(np.asarray(channel))
    if H.ndim == 0:
        H = H.reshape(1, 1)
    elif H.ndim == 1:
        # MATLAB squeeze keeps vector results as column vectors.
        H = H.reshape(-1, 1)
    if H.shape[1] == 1:
        H = H.T
    return H
