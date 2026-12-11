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

"""Line-by-line translation seed for ``nr_matlab/standalone/standalone_uci_polar/uciSegPolarEncode.m``."""

from __future__ import annotations

from aerial_lls.fec.polar.crc import add_CRC
from aerial_lls.fec.polar.uci_reference.compBitTypesKernel import compBitTypesKernel
from aerial_lls.fec.polar.uci_reference.derive_polarUciSegPrms import (
    derive_polarUciSegPrms,
)
from aerial_lls.fec.polar.uci_reference.polarCbSegment import polarCbSegment
from aerial_lls.fec.polar.uci_reference.uplinkPolarCbEncoder import uplinkPolarCbEncoder
from aerial_lls.fec.polar.uci_reference.uplinkPolarRmItl import uplinkPolarRmItl


def uciSegPolarEncode(A_seg, E_seg, uciSegPayload):
    if _is_tensor(uciSegPayload):
        return uciSegPolarEncode_torch(A_seg, E_seg, uciSegPayload)
    np = _import_numpy()
    polarUciSegPrms = derive_polarUciSegPrms(A_seg, E_seg)
    polCbs = polarCbSegment(polarUciSegPrms, uciSegPayload)
    crcStr = str(polarUciSegPrms.nCrcBits)

    polCbsCrcEncoded = np.zeros(
        (polarUciSegPrms.K_cw, polarUciSegPrms.nCbs), dtype=np.uint8
    )
    for cbIdx in range(polarUciSegPrms.nCbs):
        polCbsCrcEncoded[:, cbIdx] = add_CRC(polCbs[:, cbIdx], crcStr)[0].reshape(-1)

    cwBitTypes = compBitTypesKernel(polarUciSegPrms)
    polCws = np.zeros((polarUciSegPrms.N_cw, polarUciSegPrms.nCbs), dtype=np.uint8)
    for cbIdx in range(polarUciSegPrms.nCbs):
        polCws[:, cbIdx] = uplinkPolarCbEncoder(
            polarUciSegPrms, cwBitTypes, polCbsCrcEncoded[:, cbIdx]
        ).reshape(-1)

    polCwsRmItl = np.zeros((polarUciSegPrms.E_cw, polarUciSegPrms.nCbs), dtype=np.uint8)
    for cbIdx in range(polarUciSegPrms.nCbs):
        polCwsRmItl[:, cbIdx] = uplinkPolarRmItl(
            polarUciSegPrms, polCws[:, cbIdx]
        ).reshape(-1)

    uciSegEncoded = np.zeros(polarUciSegPrms.E_seg, dtype=np.uint8)
    if polarUciSegPrms.nCbs == 1:
        uciSegEncoded[:] = polCwsRmItl[:, 0]
    else:
        E_cw = polarUciSegPrms.E_cw
        uciSegEncoded[:E_cw] = polCwsRmItl[:, 0]
        uciSegEncoded[E_cw : 2 * E_cw] = polCwsRmItl[:, 1]
    return uciSegEncoded.reshape(-1, 1)


def uciSegPolarEncode_torch(A_seg, E_seg, uciSegPayload):
    """Tensor-resident UCI segmentation, CRC, polar encode, and rate matching."""

    import torch

    from aerial_lls.fec.crc import add_CRC_torch

    params = derive_polarUciSegPrms(A_seg, E_seg)
    payload = torch.as_tensor(
        uciSegPayload, dtype=torch.uint8, device=uciSegPayload.device
    ).reshape(-1)
    n_cbs = int(params.nCbs)
    n_info = int(params.K_cw) - int(params.nCrcBits)
    blocks = torch.zeros((n_info, n_cbs), dtype=torch.uint8, device=payload.device)
    if n_cbs == 1:
        blocks[:, 0] = payload
    else:
        zero_insert = int(params.zeroInsertFlag)
        split = n_info - zero_insert
        blocks[zero_insert:, 0] = payload[:split]
        blocks[:, 1] = payload[split:]

    bit_types = torch.as_tensor(
        compBitTypesKernel(params).reshape(-1),
        dtype=torch.uint8,
        device=payload.device,
    )
    encoded = []
    for cb_idx in range(n_cbs):
        crc_block, _ = add_CRC_torch(blocks[:, cb_idx], str(params.nCrcBits))
        codeword = _polar_cb_encode_torch(params, bit_types, crc_block)
        encoded.append(_polar_rate_match_torch(params, codeword))
    return torch.cat(encoded).reshape(-1, 1)


def _polar_cb_encode_torch(params, bit_types, crc_block):
    import torch

    n_codeword = int(params.N_cw)
    codeword = torch.zeros(n_codeword, dtype=torch.uint8, device=crc_block.device)
    input_index = 0
    parity_state = [0, 0, 0, 0, 0]
    # Bit-type construction is configuration control.  Payload assignment and
    # every polar butterfly remain on the selected Torch device.
    for codeword_index, bit_type in enumerate(bit_types.detach().cpu().tolist()):
        parity_state = parity_state[1:] + parity_state[:1]
        if bit_type == 1:
            value = crc_block[input_index]
            codeword[codeword_index] = value
            parity_state[0] = parity_state[0] ^ value
            input_index += 1
        elif bit_type == 2:
            codeword[codeword_index] = parity_state[0]

    for stage in range(int(params.n_cw)):
        stride = 1 << stage
        groups = codeword.reshape(-1, 2 * stride)
        groups[:, :stride] = torch.bitwise_xor(groups[:, :stride], groups[:, stride:])
    return codeword


def _polar_rate_match_torch(params, codeword):
    import torch

    from aerial_lls.fec.polar.constants import P

    k_codeword = int(params.K_cw)
    n_codeword = int(params.N_cw)
    e_codeword = int(params.E_cw)
    block_size = n_codeword // 32
    permutation = torch.as_tensor(P, dtype=torch.long, device=codeword.device)
    offsets = torch.arange(block_size, device=codeword.device)
    subblock_indices = (permutation[:, None] * block_size + offsets).reshape(-1)
    subblock = codeword[subblock_indices]

    if e_codeword >= n_codeword:
        rate_indices = torch.arange(e_codeword, device=codeword.device) % n_codeword
    elif k_codeword / e_codeword <= 7 / 16:
        rate_indices = torch.arange(
            n_codeword - e_codeword, n_codeword, device=codeword.device
        )
    else:
        rate_indices = torch.arange(e_codeword, device=codeword.device)
    rate_matched = subblock[rate_indices]
    channel_indices = torch.as_tensor(
        _channel_interleaver_indices(e_codeword),
        dtype=torch.long,
        device=codeword.device,
    )
    return rate_matched[channel_indices]


def _channel_interleaver_indices(length):
    import math

    triangle = math.ceil((-1 + math.sqrt(1 + 8 * length)) / 2)
    rows = [[] for _ in range(triangle)]
    input_index = 0
    for row in range(triangle):
        for _column in range(triangle - row):
            if input_index < length:
                rows[row].append(input_index)
                input_index += 1
    return [
        rows[row][column]
        for column in range(triangle)
        for row in range(triangle - column)
        if column < len(rows[row])
    ]


def _is_tensor(value):
    try:
        import torch
    except ModuleNotFoundError:
        return False
    return isinstance(value, torch.Tensor)


def _import_numpy():
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run native UCI polar encoding") from exc
    return np
