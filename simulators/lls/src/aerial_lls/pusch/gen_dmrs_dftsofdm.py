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

"""Line-by-line translation seed for ``nr_matlab/pxsch/gen_dmrs_dftsofdm.m``."""

from __future__ import annotations

from typing import Any

import torch

from aerial_lls.common.gold import build_Gold_sequence, build_Gold_sequence_torch
from aerial_lls.common.low_papr import LowPaprSeqGen
from aerial_lls.runtime.device_constants import device_resource
from aerial_lls.runtime.numerical_policy import active_dtype_policy


def gen_dmrs_dftsofdm(
    Nf,
    startPrb,
    nPrb,
    N_slot_frame,
    N_symb_slot,
    idxSym_dmrs,
    idxSlotInFrame,
    puschIdentity,
    groupOrSequenceHopping,
):
    np = _import_numpy()
    n_ID_RS = int(puschIdentity)
    groupOrSequenceHopping = int(groupOrSequenceHopping)

    if groupOrSequenceHopping == 1:
        c = np.asarray(
            build_Gold_sequence(
                n_ID_RS // 30, 10 * int(N_slot_frame) * int(N_symb_slot)
            )
        ).reshape(-1)
    elif groupOrSequenceHopping == 2:
        c = np.asarray(
            build_Gold_sequence(n_ID_RS, 10 * int(N_slot_frame) * int(N_symb_slot))
        ).reshape(-1)
    else:
        c = None

    M_zc = int(nPrb) * 6
    freqIdx = np.arange((int(startPrb) - 1) * 6, (int(startPrb) - 1 + int(nPrb)) * 6)

    r_dmrs = np.zeros((int(Nf) // 2, int(N_symb_slot)), dtype=np.complex128)
    lowPaprGroupNumber = np.zeros((len(idxSym_dmrs),), dtype=np.int64)
    lowPaprSequenceNumber = np.zeros((len(idxSym_dmrs),), dtype=np.int64)
    countSym = 0

    for idxSym in np.asarray(idxSym_dmrs, dtype=np.int64).reshape(-1) - 1:
        if groupOrSequenceHopping == 0:
            f_gh = 0
            v = 0
        elif groupOrSequenceHopping == 1:
            f_gh = 0
            for m in range(8):
                idxSeq = 8 * (int(idxSlotInFrame) * int(N_symb_slot) + int(idxSym)) + m
                f_gh = f_gh + int(c[idxSeq]) * 2**m
            f_gh = f_gh % 30
            v = 0
        elif groupOrSequenceHopping == 2:
            f_gh = 0
            if M_zc >= 6 * 12:
                idxSeq = int(idxSlotInFrame) * int(N_symb_slot) + int(idxSym)
                v = int(c[idxSeq])
            else:
                v = 0
        else:
            raise ValueError("groupOrSequenceHopping is not supported")

        u = (f_gh + n_ID_RS) % 30
        lowPaprGroupNumber[countSym] = u
        lowPaprSequenceNumber[countSym] = v
        r_dmrs[freqIdx, int(idxSym)] = LowPaprSeqGen(M_zc, u, v)
        countSym = countSym + 1
    return r_dmrs, lowPaprGroupNumber, lowPaprSequenceNumber


def gen_dmrs_dftsofdm_torch(
    Nf,
    startPrb,
    nPrb,
    N_slot_frame,
    N_symb_slot,
    idxSym_dmrs,
    idxSlotInFrame,
    puschIdentity,
    groupOrSequenceHopping,
    *,
    device=None,
):
    """Torch-native DFT-s-OFDM DMRS generation."""

    from aerial_lls.common.low_papr import LowPaprSeqGen_torch

    target = torch.device("cpu" if device is None else device)
    identity = int(puschIdentity)
    hopping = int(groupOrSequenceHopping)
    frame_slots, slot_symbols = int(N_slot_frame), int(N_symb_slot)
    if hopping == 1:
        gold = build_Gold_sequence_torch(
            identity // 30, 10 * frame_slots * slot_symbols, device=target
        ).reshape(-1)
    elif hopping == 2:
        gold = build_Gold_sequence_torch(
            identity, 10 * frame_slots * slot_symbols, device=target
        ).reshape(-1)
    elif hopping == 0:
        gold = None
    else:
        raise ValueError("groupOrSequenceHopping is not supported")

    m_zc = int(nPrb) * 6
    symbols = [int(value) - 1 for value in idxSym_dmrs]
    r_dmrs = torch.zeros(
        (int(Nf) // 2, slot_symbols),
        dtype=active_dtype_policy().complex,
        device=target,
    )
    group_numbers, sequence_numbers = [], []
    frequency = torch.arange(
        (int(startPrb) - 1) * 6,
        (int(startPrb) - 1 + int(nPrb)) * 6,
        device=target,
    )
    for symbol in symbols:
        if hopping == 0:
            f_gh, sequence = 0, 0
        elif hopping == 1:
            base = 8 * (int(idxSlotInFrame) * slot_symbols + symbol)
            weights = 1 << torch.arange(8, dtype=torch.int64, device=target)
            f_gh = (
                int(torch.sum(gold[base : base + 8].to(torch.int64) * weights).item())
                % 30
            )
            sequence = 0
        else:
            f_gh = 0
            sequence = (
                int(gold[int(idxSlotInFrame) * slot_symbols + symbol].item())
                if m_zc >= 72
                else 0
            )
        group = (f_gh + identity) % 30
        # Keep the phase calculation in double precision even in fast mode.
        # The completed DMRS grid is cast by assignment to the active output
        # dtype, avoiding complex64 phase drift without widening downstream RX.
        r_dmrs[frequency, symbol] = LowPaprSeqGen_torch(
            m_zc,
            group,
            sequence,
            device=target,
            real_dtype=torch.float64,
        ).to(r_dmrs.dtype)
        group_numbers.append(group)
        sequence_numbers.append(sequence)
    return (
        r_dmrs,
        torch.tensor(group_numbers, dtype=torch.int64, device=target),
        torch.tensor(sequence_numbers, dtype=torch.int64, device=target),
    )


def cached_gen_dmrs_dftsofdm_torch(
    Nf,
    startPrb,
    nPrb,
    N_slot_frame,
    N_symb_slot,
    idxSym_dmrs,
    idxSlotInFrame,
    puschIdentity,
    groupOrSequenceHopping,
    *,
    device=None,
):
    """Return a process-local read-only transform-precoding DMRS reference."""

    import torch

    target = torch.device("cpu" if device is None else device)
    symbols = tuple(int(value) for value in idxSym_dmrs)
    return _cached_gen_dmrs_dftsofdm_torch(
        n_frequency=int(Nf),
        start_prb=int(startPrb),
        n_prb=int(nPrb),
        frame_slots=int(N_slot_frame),
        slot_symbols=int(N_symb_slot),
        symbols=symbols,
        slot_in_frame=int(idxSlotInFrame),
        identity=int(puschIdentity),
        hopping=int(groupOrSequenceHopping),
        device_key=str(target),
        dtype_key=str(active_dtype_policy().complex),
    )


def _cached_gen_dmrs_dftsofdm_torch(
    n_frequency,
    start_prb,
    n_prb,
    frame_slots,
    slot_symbols,
    symbols,
    slot_in_frame,
    identity,
    hopping,
    device_key,
    dtype_key,
):
    key = (
        n_frequency,
        start_prb,
        n_prb,
        frame_slots,
        slot_symbols,
        symbols,
        slot_in_frame,
        identity,
        hopping,
        device_key,
        dtype_key,
    )
    return device_resource(
        "pusch:dftsofdm-dmrs",
        key,
        lambda: gen_dmrs_dftsofdm_torch(
            Nf=n_frequency,
            startPrb=start_prb,
            nPrb=n_prb,
            N_slot_frame=frame_slots,
            N_symb_slot=slot_symbols,
            idxSym_dmrs=symbols,
            idxSlotInFrame=slot_in_frame,
            puschIdentity=identity,
            groupOrSequenceHopping=hopping,
            device=device_key,
        ),
        family="pusch",
        kind="device-reference",
    )


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Install numpy to run native DFT-s-OFDM DMRS generation"
        ) from exc
    return np
