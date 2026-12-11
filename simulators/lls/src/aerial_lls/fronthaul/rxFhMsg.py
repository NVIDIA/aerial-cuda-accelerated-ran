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

"""Complete translation of ``fhComp/rxFhMsg.m``."""

from collections.abc import Iterable as _Iterable
from typing import Any as _Any

import numpy as np

from aerial_lls.fronthaul.modDecomp import modDecomp


def _resolve_fronthaul_receive_port_count(
    messages: _Iterable[_Any], port_count: int
) -> int:
    """Resolve receive-port capacity while retaining compressed CSI-RS port mapping."""
    for message in messages:
        port_index = int(message.header.portIdx)
        if getattr(message.header, "csiRsCompression", 0) > 0:
            port_index = port_count - 1
        port_count = max(port_count, port_index + 1)
    return port_count


def rxFhMsg(fhMsg, carrier):
    max_ports = int(carrier.numTxPort)
    max_ports = _resolve_fronthaul_receive_port_count(fhMsg, max_ports)
    output = np.zeros((12 * carrier.N_grid_size_mu, 14, max_ports), dtype=complex)
    bw_scale = np.sqrt(output.shape[0])
    for message in fhMsg:
        header = message.header
        start_symbol, start_prb, count = (
            int(header.startSymbolid),
            int(header.startPrbc),
            int(header.numPrbc),
        )
        port = int(header.portIdx) % max_ports
        if header.extType == 0:
            output[12 * start_prb : 12 * (start_prb + count), start_symbol, port] = (
                np.asarray(message.payload).reshape(-1)
            )
        elif header.extType in (4, 5):
            mask = np.asarray(
                header.reMask if header.extType == 4 else header.mcScaleReMask
            )
            scaler = (
                np.asarray(
                    header.modCompScaler
                    if header.extType == 4
                    else header.mcScaleOffset
                )
                * bw_scale
            )
            width = int(header.udIqWidth) * 2
            payload = np.asarray(message.payload, dtype=np.uint8).reshape(-1)
            bits = np.unpackbits(payload, bitorder="big")
            sample_count = count * 12
            bit_count = sample_count * width
            groups = (
                bits[:bit_count]
                .reshape(sample_count, width)
                .astype(np.uint64, copy=False)
            )
            weights = np.left_shift(
                np.uint64(1),
                np.arange(width - 1, -1, -1, dtype=np.uint64),
            )
            packed = groups @ weights
            iq = modDecomp(
                modCompSamp=packed.reshape((12 * count, 1, 1), order="F"),
                udIqWidth=header.udIqWidth,
                reMask=mask,
                scaler=scaler,
                csf=header.csf,
            )
            if header.rb == 0:
                output[
                    12 * start_prb : 12 * (start_prb + count),
                    start_symbol : start_symbol + 1,
                    port : port + 1,
                ] += iq
            else:
                for prb in range(count):
                    destination = 12 * (start_prb + 2 * prb)
                    output[
                        destination : destination + 12,
                        start_symbol : start_symbol + 1,
                        port : port + 1,
                    ] += iq[12 * prb : 12 * (prb + 1)]
    return output
