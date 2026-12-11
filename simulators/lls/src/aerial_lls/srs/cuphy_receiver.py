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

"""GPU-native cuPHY-oriented SRS receiver."""

from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from aerial_lls.common import build_gold_sequence
from aerial_lls.common.antenna_arrays import BS_PANEL_PORTS
from aerial_lls.fronthaul.compression import fp16nv
from aerial_lls.runtime.channel_graph_cache import execute_channel_graph
from aerial_lls.runtime.resources import active_runtime_resources
from aerial_lls.srs._measurements import _SrsBatchLayout, _SrsMeasurements

from .dft import estimate_dft_srs_group, prepare_dft_srs_group
from .rkhs import RkhsSrsScratch, estimate_rkhs_srs

_SRS_DEVICE_CACHE_LIMIT = 128


def struct(**values: Any) -> SimpleNamespace:
    return SimpleNamespace(**values)


def build_Gold_sequence(initialization: int, length: int) -> np.ndarray:
    return (
        build_gold_sequence(initialization, length, torch.device("cpu")).cpu().numpy()
    )


def init_srs_rx_dataBase(nSrsUes, SrsParamsList, cellParams, device=None, dtype=None):
    database = []
    for prm in SrsParamsList:
        groups = math.floor(273 / prm.prgSize)
        if device is None:
            rb_snrs = np.zeros(273)
            hest = np.zeros(
                (groups, int(cellParams.nRxAntSrs), int(prm.nAntPorts)), complex
            )
            empty = np.array([])
            scalar = lambda value: value
        else:
            complex_dtype = dtype or torch.complex64
            real_dtype = (
                torch.float64 if complex_dtype == torch.complex128 else torch.float32
            )
            rb_snrs = torch.zeros(273, dtype=real_dtype, device=device)
            hest = torch.zeros(
                (groups, int(cellParams.nRxAntSrs), int(prm.nAntPorts)),
                dtype=complex_dtype,
                device=device,
            )
            empty = torch.empty(0, dtype=complex_dtype, device=device)
            scalar = lambda value: torch.full(
                (), value, dtype=real_dtype, device=device
            )
        database.append(
            struct(
                rbSnrs=rb_snrs,
                Hest=hest,
                HestToL2Inner=empty,
                HestToL2=empty,
                HestNormToL2=empty,
                toEstMicroSec=scalar(0.0),
                widebandSignalEnergy=scalar(0.0),
                widebandNoiseEnergy=scalar(0.0),
                widebandSnr=scalar(0.0),
                widebandScCorr=scalar(0.0).to(hest.dtype) if device is not None else 0j,
                widebandCsCorrUse=scalar(0.0),
                widebandCsCorrNotUse=scalar(0.0),
                widebandCsCorrRatioDb=scalar(0.0),
                prgSizeL2=0,
                prgSize=0,
                nPrbGrpsL2=0,
                nPrbGrps=0,
                startValidPrg=0,
                chEstBuffer_nRxAntSrs=int(cellParams.nRxAntSrs),
                chEstBuffer_nPrbGrps=groups,
                chEstBuffer_nUeAnt=int(prm.nAntPorts),
                chEstBuffer_startPrbGrp=0,
            )
        )
    return database, SrsParamsList


def _srs_descriptor_bandwidth_and_comb(cellParams, bw, prm):
    """Resolve slot count, SRS bandwidth and the supported comb cyclic-shift limit."""
    n_slots = 10 * 2 ** int(cellParams.mu)
    n_prbs = int(bw[prm.configIdx, 2 * prm.bandwidthIdx])
    subcarriers = n_prbs * 12 // prm.combSize
    cs_max = 12 if prm.combSize == 4 else 8 if prm.combSize == 2 else 0
    if not cs_max:
        raise ValueError("combSize is not supported")
    return (n_slots, n_prbs, subcarriers, cs_max)


def _srs_descriptor_sequence_hopping(cellParams, prm, n_slots, subcarriers):
    """Resolve per-symbol SRS group and sequence hopping indices."""
    gold = np.asarray(build_Gold_sequence(prm.sequenceId, 10 * n_slots * 14)).reshape(
        -1
    )
    u = np.zeros(4, int)
    v = np.zeros(4, int)
    for symbol in range(prm.nSyms):
        if prm.groupOrSequenceHopping == 0:
            fgh = 0
        elif prm.groupOrSequenceHopping == 1:
            first = 8 * (cellParams.slotNum * 14 + prm.startSym + symbol)
            fgh = sum((int(gold[first + m]) * 2**m for m in range(8))) % 30
        elif prm.groupOrSequenceHopping == 2:
            fgh = 0
            v[symbol] = (
                int(gold[cellParams.slotNum * 14 + prm.startSym + symbol])
                if subcarriers >= 72
                else 0
            )
        else:
            raise ValueError("groupOrSequenceHopping is not supported")
        u[symbol] = (fgh + prm.sequenceId) % 30
    return (u, v)


def _srs_descriptor_port_maps(prm, cs_max):
    """Resolve comb offsets and port mappings for cyclic shifts, UE antennas and L2 output."""
    n_combs = 2 if prm.cyclicShift >= cs_max / 2 and prm.nAntPorts == 4 else 1
    ports_per = prm.nAntPorts // n_combs
    port_focc = np.zeros((4, 2), int)
    port_ue = np.zeros((4, 2), int)
    port_l2 = np.zeros((4, 2), int)
    for comb in range(n_combs):
        for port in range(ports_per):
            port_focc[port, comb] = int(
                (prm.cyclicShift + port * cs_max / ports_per + comb * cs_max / 4)
                % cs_max
            )
            port_ue[port, comb] = prm.srsAntPortToUeAntMap[port * n_combs + comb]
            port_l2[port, comb] = port * n_combs + comb
    offsets = np.zeros(2, int)
    for comb in range(n_combs):
        offsets[comb] = int((prm.combOffset + comb * prm.combSize / 2) % prm.combSize)
    return (n_combs, ports_per, port_focc, port_ue, port_l2, offsets)


def _srs_descriptor_frequency_hops(cellParams, prm, bw, n_slots):
    """Resolve the authored PRB start for every SRS frequency hop."""
    starts = np.ones(4, int) * prm.frequencyShift
    n_hops = prm.nSyms // prm.nRepetitions
    for hop in range(n_hops):
        for b in range(prm.bandwidthIdx + 1):
            nb_count = int(bw[prm.configIdx, 2 * b + 1])
            m_srs = int(bw[prm.configIdx, 2 * b])
            nb = _srs_descriptor_hopping_band_index(
                prm=prm,
                n_slots=n_slots,
                cellParams=cellParams,
                b=b,
                m_srs=m_srs,
                nb_count=nb_count,
                hop=hop,
                n_hops=n_hops,
                bw=bw,
            )
            starts[hop] += m_srs * nb
    return (starts, n_hops)


def _srs_descriptor_low_papr_indices(n_sub, primes, prm, u, v):
    """Select the short-sequence table or prime-length low-PAPR root indices."""
    table_index = 0 if n_sub == 12 else 1 if n_sub == 24 else 255
    prime = 0
    q = np.zeros(4, int)
    if table_index == 255:
        prime = int(primes[primes < n_sub][-1])
        for symbol in range(prm.nSyms):
            qbar = prime * (u[symbol] + 1) / 31
            q[symbol] = math.floor(qbar + 0.5) + v[symbol] * (-1) ** math.floor(
                2 * qbar
            )
    return (table_index, prime, q)


def _srs_descriptor_repetition_layout(cellParams, n_hops, starts, prm):
    """Coalesce repeated hop starts and retain their authored symbol indices."""
    unique = []
    repetitions = []
    symbol_indices = []
    for hop in range(n_hops):
        start = int(starts[hop])
        symbols = list(
            range(
                prm.startSym - cellParams.srsStartSym + hop * prm.nRepetitions,
                prm.startSym - cellParams.srsStartSym + (hop + 1) * prm.nRepetitions,
            )
        )
        if start in unique:
            symbol_indices[unique.index(start)].extend(symbols)
            repetitions[unique.index(start)] += prm.nRepetitions
        else:
            unique.append(start)
            symbol_indices.append(symbols)
            repetitions.append(prm.nRepetitions)
    rep = np.zeros((4, 4), int)
    for hop, indices in enumerate(symbol_indices):
        rep[: len(indices), hop] = indices
    return (unique, repetitions, rep)


def _allocate_srs_descriptor_output_buffers(db, prm, n_prbs, count, starts) -> None:
    """Allocate L2 estimate buffers and update descriptor dimensions in original order."""
    db.prgSize = prm.prgSize
    db.prgSizeL2 = prm.prgSizeL2
    inner_shape = (
        n_prbs // prm.prgSize * count,
        db.chEstBuffer_nRxAntSrs,
        prm.nAntPorts,
    )
    l2_shape = (
        n_prbs // prm.prgSizeL2 * count,
        db.chEstBuffer_nRxAntSrs,
        prm.nAntPorts,
    )
    if isinstance(db.Hest, torch.Tensor):
        db.HestToL2Inner = torch.zeros(
            inner_shape, dtype=db.Hest.dtype, device=db.Hest.device
        )
        db.HestToL2 = torch.zeros(l2_shape, dtype=db.Hest.dtype, device=db.Hest.device)
    else:
        db.HestToL2Inner = np.zeros(inner_shape, complex)
        db.HestToL2 = np.zeros(l2_shape, complex)
    db.nPrbGrps = n_prbs // prm.prgSize * count
    db.nPrbGrpsL2 = n_prbs // prm.prgSizeL2 * count
    db.startValidPrg = starts[0] // prm.prgSize


def _append_srs_rkhs_tasks(n_combs, ports_per, rkhs, ue_index) -> None:
    """Append the original per-comb, per-port and polarization task ordering."""
    for comb in range(n_combs):
        for port in range(ports_per):
            for polarization in range(2):
                rkhs.append(
                    struct(
                        ueIdx=ue_index, combIdx=comb, portIdx=port, polIdx=polarization
                    )
                )


def _append_srs_descriptor_group(groups, users, desc, hop, comb, ue_index) -> None:
    """Find the first compatible SRS group or append a new group without reordering users."""
    match = None
    for group in groups:
        first = users[group.ueIdxs[0]]
        fh = group.ueHopIdxs[0]
        fc = group.ueCombIdxs[0]
        checks = (
            desc.nPrbsPerHop == first.nPrbsPerHop,
            desc.repSymIdxs[0, 0] == first.repSymIdxs[0, 0],
            desc.hopStartPrbs[hop] == first.hopStartPrbs[fh],
            desc.nRepPerHop[hop] == first.nRepPerHop[fh],
            np.array_equal(desc.repSymIdxs[:, hop], first.repSymIdxs[:, fh]),
            group.nAntPorts + desc.nPortsPerComb <= desc.n_SRS_cs_max,
            np.array_equal(desc.u, first.u),
            np.array_equal(desc.q, first.q),
            desc.alphaCommon == first.alphaCommon,
            desc.n_SRS_cs_max == first.n_SRS_cs_max,
            desc.lowPaprTableIdx == first.lowPaprTableIdx,
            desc.lowPaprPrime == first.lowPaprPrime,
            desc.combSize == first.combSize,
            desc.combOffsets[comb] == first.combOffsets[fc],
            desc.prgSize == first.prgSize,
        )
        if all(checks):
            match = group
            break
    full_mask = (1 << int(desc.nRepPerHop[hop])) - 1
    if match is None:
        groups.append(
            struct(
                ueIdxs=[ue_index],
                ueCombIdxs=[comb],
                ueHopIdxs=[hop],
                ueRepMasks=[full_mask],
                nUes=1,
                nInterfUes=0,
                nAntPorts=desc.nPortsPerComb,
            )
        )
    else:
        match.ueIdxs.append(ue_index)
        match.ueCombIdxs.append(comb)
        match.ueHopIdxs.append(hop)
        match.ueRepMasks.append(full_mask)
        match.nUes += 1
        match.nAntPorts += desc.nPortsPerComb


def _srs_interf_rep_mask(
    first: SimpleNamespace,
    first_hop: int,
    first_comb: int,
    desc: SimpleNamespace,
    hop: int,
    comb: int,
) -> int:
    """Bit mask of the group's repetitions that ``desc`` (hop, comb) also transmits on.

    Zero when the UE cannot be estimated jointly with the group: different band,
    comb or base sequence, or no shared symbol.
    """
    if (
        desc.nPrbsPerHop != first.nPrbsPerHop
        or desc.hopStartPrbs[hop] != first.hopStartPrbs[first_hop]
        or desc.combSize != first.combSize
        or desc.combOffsets[comb] != first.combOffsets[first_comb]
        or desc.n_SRS_cs_max != first.n_SRS_cs_max
        or desc.lowPaprTableIdx != first.lowPaprTableIdx
        or desc.lowPaprPrime != first.lowPaprPrime
        or desc.alphaCommon != first.alphaCommon
    ):
        return 0
    ue_symbols = set(int(s) for s in desc.repSymIdxs[: int(desc.nRepPerHop[hop]), hop])
    mask = 0
    for rep in range(int(first.nRepPerHop[first_hop])):
        symbol = int(first.repSymIdxs[rep, first_hop])
        if symbol not in ue_symbols:
            continue
        # The block despreads every UE with the group's sequence on this symbol.
        group_seq = symbol - int(first.repSymIdxs[0, 0])
        ue_seq = symbol - int(desc.repSymIdxs[0, 0])
        if desc.u[ue_seq] != first.u[group_seq] or desc.q[ue_seq] != first.q[group_seq]:
            return 0
        mask |= 1 << rep
    return mask


def _append_srs_interfering_ues(
    groups: Sequence[SimpleNamespace], users: Sequence[SimpleNamespace]
) -> None:
    """Add UEs of other groups that share some of a group's symbols as interfering UEs.

    The group's blocks estimate and subtract their signal instead of counting it
    as noise. Each UE is still reported by its own group only.
    """
    for group_index, group in enumerate(groups):
        for ue, hop, comb in _srs_other_reported_ues(groups, group_index):
            desc = users[ue]
            mask = _srs_interferer_rep_mask(users, group, desc, hop, comb)
            if mask == 0:
                continue
            group.ueIdxs.append(ue)
            group.ueCombIdxs.append(comb)
            group.ueHopIdxs.append(hop)
            group.ueRepMasks.append(mask)
            group.nInterfUes += 1
            group.nAntPorts += desc.nPortsPerComb


def _srs_other_reported_ues(
    groups: Sequence[SimpleNamespace], group_index: int
) -> Iterator[tuple[int, int, int]]:
    """(UE, hop, comb) of the UEs reported by every group except ``group_index``."""
    for other_index, other in enumerate(groups):
        if other_index != group_index:
            yield from zip(
                other.ueIdxs[: other.nUes],
                other.ueHopIdxs[: other.nUes],
                other.ueCombIdxs[: other.nUes],
            )


def _srs_interferer_rep_mask(
    users: Sequence[SimpleNamespace],
    group: SimpleNamespace,
    desc: SimpleNamespace,
    hop: int,
    comb: int,
) -> int:
    """Repetition mask of ``desc`` (hop, comb) as an interfering UE of ``group``.

    Zero when it cannot join: no shared repetition, no free port, or a
    cyclic-shift collision that leaves the ports inseparable.
    """
    first = users[group.ueIdxs[0]]
    mask = _srs_interf_rep_mask(
        first, group.ueHopIdxs[0], group.ueCombIdxs[0], desc, hop, comb
    )
    if mask == 0 or group.nAntPorts + desc.nPortsPerComb > first.n_SRS_cs_max:
        return 0
    group_cs = {cs for *_rest, cs in _srs_group_port_order(users, group)}
    if any(
        int(desc.portToFoccMap[port, comb]) in group_cs
        for port in range(desc.nPortsPerComb)
    ):
        return 0
    return mask


def _srs_partial_interferers(
    group: SimpleNamespace, n_reps: int
) -> dict[int, tuple[list[int], float]]:
    """Interfering UEs missing from some repetitions: local index -> (repetitions, scale).

    The block estimate of a UE present on k of the n repetitions is k/n of its
    per-repetition signal, hence the scale n/k.
    """
    full = (1 << n_reps) - 1
    partial = {}
    for local in range(group.nUes, len(group.ueIdxs)):
        mask = group.ueRepMasks[local]
        if mask != full:
            reps = [rep for rep in range(n_reps) if (mask >> rep) & 1]
            partial[local] = (reps, n_reps / len(reps))
    return partial


def _srs_rep_spread_numpy(
    despread: np.ndarray,
    rx: np.ndarray,
    ports: Sequence[tuple[int, int, int, int, int, int]],
    port_terms: Sequence[np.ndarray],
    partial: dict[int, tuple[list[int], float]],
) -> float:
    """Spread of the despread repetitions [sc, rep, ant] around their mean ``rx``.

    Partially present UEs are removed from the repetitions they transmit on; the
    reported and the fully present UEs cancel in the spread. Zero for one
    repetition, where the noise estimate does not use it.
    """
    if despread.shape[1] < 2:
        return 0.0
    if not partial:
        return np.sum(np.abs(despread - rx[:, None, :]) ** 2)
    rep_interf = np.zeros_like(despread)
    for (local, *_rest), port_rx in zip(ports, port_terms, strict=True):
        if local in partial:
            reps, scale = partial[local]
            rep_interf[:, reps, :] += scale * port_rx[:, None, :]
    residual = despread - rep_interf
    return np.sum(np.abs(residual - np.mean(residual, axis=1, keepdims=True)) ** 2)


def _srs_rep_spread_batch(
    despread: torch.Tensor,
    rx: torch.Tensor,
    ports: Sequence[tuple[int, int, int, int, int, int]],
    port_rx: torch.Tensor,
    partial: dict[int, tuple[list[int], float]],
) -> torch.Tensor | None:
    """Batched ``_srs_rep_spread_numpy``: despread [block, sc, rep, ant], port_rx
    [block, port, sc, ant]. ``None`` for one repetition.
    """
    n_reps = despread.shape[2]
    if n_reps < 2:
        return None
    if not partial:
        return torch.sum(torch.abs(despread - rx[:, :, None, :]) ** 2, dim=(1, 2, 3))
    weights = torch.zeros(
        (len(ports), n_reps), dtype=despread.dtype, device=despread.device
    )
    for port_offset, (local, *_rest) in enumerate(ports):
        if local in partial:
            reps, scale = partial[local]
            weights[port_offset, reps] = scale
    residual = despread - torch.einsum("bpsa,pr->bsra", port_rx, weights)
    return torch.sum(
        torch.abs(residual - torch.mean(residual, dim=2, keepdim=True)) ** 2,
        dim=(1, 2, 3),
    )


def _append_srs_compute_blocks(cellParams, users, group, blocks, group_index) -> None:
    """Append frequency and antenna blocks with the original antenna splitting rule."""
    first = users[group.ueIdxs[0]]
    start = first.hopStartPrbs[group.ueHopIdxs[0]]
    n_rx = int(cellParams.nRxAntSrs)
    max_ant = 16 if n_rx > 16 and group.nAntPorts > 4 else n_rx
    ant_blocks = math.ceil(n_rx / max_ant)
    for frequency in range(first.nPrbsPerHop // 4):
        for antenna in range(ant_blocks):
            block_start = antenna * max_ant
            count = min(max_ant, n_rx - block_start)
            blocks.append(
                struct(
                    ueGroupIdx=group_index,
                    blockStartPrb=int(start + 4 * frequency),
                    nRxAnts=count,
                    blockStartAnt=block_start,
                )
            )


def _srs_descriptor_hopping_band_index(
    prm, n_slots, cellParams, b, m_srs, nb_count, hop, n_hops, bw
):
    """Resolve one bandwidth-layer hopping index with the authored resource periodicity."""
    if prm.frequencyHopping >= prm.bandwidthIdx or b <= prm.frequencyHopping:
        nb = math.floor(4 * prm.frequencyPosition / m_srs) % nb_count
    else:
        if prm.resourceType == 0:
            n_srs = hop
        else:
            slot = n_slots * cellParams.frameNum + cellParams.slotNum - prm.Toffset
            n_srs = slot // prm.Tsrs * n_hops + hop if slot % prm.Tsrs == 0 else 0
        product = math.prod(
            (
                int(bw[prm.configIdx, 2 * bp + 1])
                for bp in range(prm.frequencyHopping + 1, b)
            )
        )
        total = product * nb_count
        fb = (
            nb_count // 2 * math.floor(n_srs % total / product)
            + math.floor(n_srs % total / (2 * product))
            if nb_count % 2 == 0
            else math.floor(nb_count / 2) * math.floor(n_srs / product)
        )
        nb = (fb + math.floor(4 * prm.frequencyPosition / m_srs)) % nb_count
    return nb


def _srs_group_port_order(users, group):
    """Enumerate UE, comb, hop, port and cyclic-shift indices in original group order."""
    ports = []
    for local, (ue, comb_idx, hop) in enumerate(
        zip(group.ueIdxs, group.ueCombIdxs, group.ueHopIdxs)
    ):
        desc = users[ue]
        for port in range(desc.nPortsPerComb):
            ports.append(
                (
                    local,
                    ue,
                    comb_idx,
                    hop,
                    port,
                    int(desc.portToFoccMap[port, comb_idx]),
                )
            )
    return ports


def _srs_leakage_corrected(n_ant_ports: int, comb: int) -> bool:
    """Whether the residual noise estimate gets the inter-port leakage correction."""
    return (n_ant_ports != 1 and comb == 4) or (n_ant_ports == 4 and comb == 2)


def _srs_tensor_noise_energy(
    residual: torch.Tensor,
    rep_spread: torch.Tensor | None,
    unused: torch.Tensor,
    mean_signal: torch.Tensor,
    n_reps: int,
    group: object,
    comb: int,
    n_cs_max: int,
) -> torch.Tensor:
    """Select the block noise energy; arguments are already normalized per RE.

    ``rep_spread`` is only read, and only required, when ``n_reps > 1``.
    """
    if n_reps > 1:
        assert rep_spread is not None
        # Repetitions see the same channel, so their spread measures noise
        # without the channel-estimation bias of the residual. Channel change
        # between repetitions also adds to the spread; the residual does not
        # see it, so the smaller of the two caps the estimate under fast fading.
        return torch.clamp(torch.minimum(rep_spread, n_reps * residual), min=1e-6)
    if not _srs_leakage_corrected(group.nAntPorts, comb):
        return residual
    floor = torch.full_like(residual, 1e-6)
    if group.nAntPorts < n_cs_max:
        floor = torch.maximum(floor, torch.minimum(residual, unused))
    return torch.maximum(floor, residual - mean_signal * 1e-3)


def _srs_numpy_cyclic_shift_energy(block, users, n_sc, first, rx, sc_indices, group):
    """Accumulate used and unused cyclic-shift correlations with the original ownership rule."""
    norm = 1 / np.sqrt(n_sc * block.nRxAnts)
    cs_corr = np.zeros((block.nRxAnts, first.n_SRS_cs_max), complex)
    for cs in range(first.n_SRS_cs_max):
        cs_corr[:, cs] = norm * np.sum(
            rx
            * np.exp(-1j * 2 * np.pi * cs * sc_indices[:, None] / first.n_SRS_cs_max),
            axis=0,
        )
    unused = 0.0
    used = np.zeros(group.nUes)
    for cs in range(first.n_SRS_cs_max):
        owner = None
        normalizer = 1
        for local, (ue, comb_idx) in enumerate(zip(group.ueIdxs, group.ueCombIdxs)):
            desc = users[ue]
            if cs in desc.portToFoccMap[: desc.nPortsPerComb, comb_idx]:
                owner = local
                normalizer = 1 / desc.nPortsPerComb
                break
        energy = np.sum(np.abs(cs_corr[:, cs]) ** 2)
        if owner is None:
            unused += energy / (first.n_SRS_cs_max - group.nAntPorts)
        elif owner < group.nUes:  # interfering UEs: in use, reported by their own group
            used[owner] += normalizer * energy
    return (used, unused)


def _srs_tensor_cyclic_shift_energy(
    block, users, n_sc, first, complex_dtype, device, rx, sc_indices, real_dtype, group
):
    """Accumulate tensor cyclic-shift correlations and their UE ownership energies."""
    norm = 1 / math.sqrt(n_sc * block.nRxAnts)
    cs_corr = torch.zeros(
        (block.nRxAnts, first.n_SRS_cs_max), dtype=complex_dtype, device=device
    )
    for cs in range(first.n_SRS_cs_max):
        cs_corr[:, cs] = norm * torch.sum(
            rx
            * torch.exp(
                -1j * 2 * torch.pi * cs * sc_indices[:, None] / first.n_SRS_cs_max
            ),
            dim=0,
        )
    unused = torch.zeros((), dtype=real_dtype, device=device)
    used = torch.zeros(group.nUes, dtype=real_dtype, device=device)
    for cs in range(first.n_SRS_cs_max):
        owner = None
        normalizer = 1
        for local, (ue, comb_idx) in enumerate(zip(group.ueIdxs, group.ueCombIdxs)):
            desc = users[ue]
            if cs in desc.portToFoccMap[: desc.nPortsPerComb, comb_idx]:
                owner = local
                normalizer = 1 / desc.nPortsPerComb
                break
        energy = torch.sum(torch.abs(cs_corr[:, cs]) ** 2)
        if owner is None:
            unused += energy / (first.n_SRS_cs_max - group.nAntPorts)
        elif owner < group.nUes:  # interfering UEs: in use, reported by their own group
            used[owner] += normalizer * energy
    return (used, unused)


def _srs_batch_repetition_references(
    table,
    policy,
    reps,
    n_reps,
    first,
    device,
    real_dtype,
    z_indices,
    sc_indices,
    complex_dtype,
):
    """Construct repeated-symbol SRS references without changing phase precision."""
    references = []
    for symbol in reps[:n_reps]:
        relative = int(symbol - first.repSymIdxs[0, 0])
        if first.lowPaprTableIdx in (0, 1):
            source = np.asarray(
                table.srsLowPaprTable0
                if first.lowPaprTableIdx == 0
                else table.srsLowPaprTable1
            )
            rows = _cached_srs_tensor(
                table,
                f"lowpapr{first.lowPaprTableIdx}",
                source,
                device=device,
                dtype=real_dtype,
            )
            phase = (
                rows[int(first.u[relative])][z_indices] * torch.pi / 4
                + first.alphaCommon * sc_indices[None, :]
            )
        else:
            phase = _prime_reference_phase_torch(
                desc=first,
                symbol=relative,
                z_index=z_indices,
                sc_index=sc_indices[None, :],
                device=device,
                real_dtype=real_dtype,
                legacy=policy.legacy_performance_prime_phase,
            )
        references.append(torch.exp(-1j * phase))
    reference = torch.stack(references, dim=2).to(complex_dtype)
    return reference


def _srs_batch_cyclic_shift_energy(
    users, table, first, group, prefix, device, real_dtype, cs_energy
):
    """Resolve cyclic-shift ownership masks, preserve their cache identity and compute energies."""
    used_values = np.zeros((first.n_SRS_cs_max, group.nUes))
    unused_values = np.zeros(first.n_SRS_cs_max)
    for cs in range(first.n_SRS_cs_max):
        owner = None
        normalizer = 1.0
        for local, (ue, comb_idx) in enumerate(zip(group.ueIdxs, group.ueCombIdxs)):
            desc = users[ue]
            if cs in desc.portToFoccMap[: desc.nPortsPerComb, comb_idx]:
                owner = local
                normalizer = 1.0 / desc.nPortsPerComb
                break
        if owner is None:
            unused_values[cs] = 1.0 / (first.n_SRS_cs_max - group.nAntPorts)
        elif owner < group.nUes:  # interfering UEs: in use, reported by their own group
            used_values[cs, owner] = normalizer
    # UE/group indices are local to one case. The receiver table is shared
    # across cases, so the cache identity must also contain the actual masks.
    # Otherwise TC8051 (cyclic shift 1) can contaminate TC8201 (shift 0).
    weights_key = (
        prefix,
        "cs-weights",
        tuple(group.ueIdxs),
        tuple(group.ueCombIdxs),
        group.nUes,
        tuple((tuple((float(value) for value in row)) for row in used_values)),
        tuple((float(value) for value in unused_values)),
    )
    used_weights = _cached_srs_tensor(
        table, (weights_key, "used"), used_values, device=device, dtype=real_dtype
    )
    unused_weights = _cached_srs_tensor(
        table, (weights_key, "unused"), unused_values, device=device, dtype=real_dtype
    )
    used = cs_energy @ used_weights
    unused = cs_energy @ unused_weights
    return (used, unused)


@dataclass(frozen=True, slots=True)
class _SrsBatchPlacement:
    """Shared PRB, antenna, hop and port placement for a Torch block batch."""

    prb_starts: list[int]
    contiguous: bool
    antenna_start: int
    antenna_count: int
    prgs_per_block: int
    hop_start_prb: int
    ports: tuple[tuple[int, ...], ...]

    @property
    def batch_size(self) -> int:
        return len(self.prb_starts)

    @property
    def antenna_slice(self) -> slice:
        return slice(self.antenna_start, self.antenna_start + self.antenna_count)


def _write_srs_batch_placement(
    layout: _SrsBatchPlacement,
    average,
    users,
    database,
    physical_average: torch.Tensor | None = None,
):
    """Write batch estimates using the already resolved UE/L2 placement."""
    for port_offset, (_local, ue, comb_idx, hop, port, _focc_idx) in enumerate(
        layout.ports
    ):
        desc = users[ue]
        db = database[ue]
        buffer_offset = layout.prb_starts[0] // desc.prgSize - desc.chEstBuffStartPrbGrp
        l2_offset = (
            layout.prb_starts[0] - layout.hop_start_prb
        ) // desc.prgSize + desc.nPrbsPerHop // desc.prgSize * hop
        ue_port = desc.portToUeAntMap[port, comb_idx]
        l2_port = desc.portToL2OutUeAntMap[port, comb_idx]
        if layout.contiguous:
            values = average[:, port_offset].reshape(
                layout.batch_size * layout.prgs_per_block, layout.antenna_count
            )
            db.Hest[
                buffer_offset : buffer_offset
                + layout.batch_size * layout.prgs_per_block,
                layout.antenna_slice,
                ue_port,
            ] = values
            if physical_average is not None:
                db.HestPhysical[
                    buffer_offset : buffer_offset
                    + layout.batch_size * layout.prgs_per_block,
                    layout.antenna_slice,
                    ue_port,
                ] = physical_average[:, port_offset].reshape(
                    layout.batch_size * layout.prgs_per_block, layout.antenna_count
                )
            db.HestToL2Inner[
                l2_offset : l2_offset + layout.batch_size * layout.prgs_per_block,
                layout.antenna_slice,
                l2_port,
            ] = values
        else:
            for batch_index, start_prb in enumerate(layout.prb_starts):
                current_buffer = start_prb // desc.prgSize - desc.chEstBuffStartPrbGrp
                current_l2 = (
                    start_prb - layout.hop_start_prb
                ) // desc.prgSize + desc.nPrbsPerHop // desc.prgSize * hop
                db.Hest[
                    current_buffer : current_buffer + layout.prgs_per_block,
                    layout.antenna_slice,
                    ue_port,
                ] = average[batch_index, port_offset]
                if physical_average is not None:
                    db.HestPhysical[
                        current_buffer : current_buffer + layout.prgs_per_block,
                        layout.antenna_slice,
                        ue_port,
                    ] = physical_average[batch_index, port_offset]
                db.HestToL2Inner[
                    current_l2 : current_l2 + layout.prgs_per_block,
                    layout.antenna_slice,
                    l2_port,
                ] = average[batch_index, port_offset]


def _write_srs_batch_estimates(
    blocks,
    users,
    database,
    first_block,
    n_ant,
    batch_size,
    ports,
    hop_start,
    average,
    n_prg,
    physical_average: torch.Tensor | None = None,
):
    """Resolve placement once and retain the canonical borrowed measurement layout."""
    starts_host = [int(block.blockStartPrb) for block in blocks]
    contiguous = starts_host == list(
        range(starts_host[0], starts_host[0] + 4 * batch_size, 4)
    )
    placement = _SrsBatchPlacement(
        prb_starts=starts_host,
        contiguous=contiguous,
        antenna_start=first_block.blockStartAnt,
        antenna_count=n_ant,
        prgs_per_block=n_prg,
        hop_start_prb=hop_start,
        ports=tuple(ports),
    )
    _write_srs_batch_placement(
        layout=placement,
        average=average,
        users=users,
        database=database,
        physical_average=physical_average,
    )
    return _SrsBatchLayout(
        receive_antenna_count=n_ant,
        prb_starts=starts_host,
        hop_start_prb=hop_start,
        contiguous_prbs=contiguous,
        batch_size=batch_size,
    )


def _accumulate_srs_batch_measurements(
    users,
    database,
    group,
    comb_index,
    first_block,
    layout: _SrsBatchLayout,
    measurements: _SrsMeasurements,
) -> None:
    """Accumulate per-UE SNR and wideband measurements in authored block order."""
    reported = zip(group.ueIdxs[: group.nUes], group.ueHopIdxs[: group.nUes])
    for local, (ue, hop) in enumerate(reported):
        desc = users[ue]
        db = database[ue]
        normalizer = 1.0 / (
            layout.receive_antenna_count * desc.nCombScPerPrb * desc.nPortsPerComb
        )
        if comb_index == 0 and first_block.blockStartAnt == 0:
            rb_start = (
                desc.nPrbsPerHop * hop + layout.prb_starts[0] - layout.hop_start_prb
            )
            rb_values = (
                10
                * torch.log10(
                    measurements.per_prb_signal_energy[:, :, local] * normalizer
                )
                - 10 * torch.log10(measurements.noise_energy[:, None])
            ).reshape(-1)
            if layout.contiguous_prbs:
                db.rbSnrs[rb_start : rb_start + 4 * layout.batch_size] = rb_values
            else:
                for batch_index, start_prb in enumerate(layout.prb_starts):
                    current = desc.nPrbsPerHop * hop + start_prb - layout.hop_start_prb
                    db.rbSnrs[current : current + 4] = rb_values[
                        4 * batch_index : 4 * (batch_index + 1)
                    ]
        db.widebandNoiseEnergy += torch.sum(measurements.noise_energy)
        db.widebandSignalEnergy += torch.sum(measurements.signal_energy[:, local])
        db.widebandScCorr += torch.sum(measurements.subcarrier_correlation[:, local])
        db.widebandCsCorrUse += torch.sum(
            measurements.used_cyclic_shift_energy[:, local]
        )
        db.widebandCsCorrNotUse += torch.sum(measurements.unused_cyclic_shift_energy)


def _accumulate_srs_numpy_block_measurements(
    users,
    database,
    block,
    group,
    comb_index,
    hop_start,
    measurements: _SrsMeasurements,
) -> None:
    """Accumulate per-UE RB SNR and wideband energies in original block order."""
    reported = zip(group.ueIdxs[: group.nUes], group.ueHopIdxs[: group.nUes])
    for local, (ue, hop) in enumerate(reported):
        desc = users[ue]
        db = database[ue]
        normalizer = 1 / (block.nRxAnts * desc.nCombScPerPrb * desc.nPortsPerComb)
        if comb_index == 0 and block.blockStartAnt == 0:
            for prb in range(4):
                db.rbSnrs[
                    desc.nPrbsPerHop * hop + block.blockStartPrb - hop_start + prb
                ] = 10 * np.log10(
                    measurements.per_prb_signal_energy[prb, local] * normalizer
                ) - 10 * np.log10(measurements.noise_energy)
        db.widebandNoiseEnergy += measurements.noise_energy
        db.widebandSignalEnergy += measurements.signal_energy[local]
        db.widebandScCorr += measurements.subcarrier_correlation[local]
        db.widebandCsCorrUse += measurements.used_cyclic_shift_energy[local]
        db.widebandCsCorrNotUse += measurements.unused_cyclic_shift_energy


def _accumulate_srs_tensor_block_measurements(
    users,
    database,
    block,
    group,
    comb_index,
    hop_start,
    measurements: _SrsMeasurements,
) -> None:
    """Accumulate per-UE RB SNR and wideband energies in original block order."""
    reported = zip(group.ueIdxs[: group.nUes], group.ueHopIdxs[: group.nUes])
    for local, (ue, hop) in enumerate(reported):
        desc = users[ue]
        db = database[ue]
        normalizer = 1 / (block.nRxAnts * desc.nCombScPerPrb * desc.nPortsPerComb)
        if comb_index == 0 and block.blockStartAnt == 0:
            for prb in range(4):
                db.rbSnrs[
                    desc.nPrbsPerHop * hop + block.blockStartPrb - hop_start + prb
                ] = 10 * torch.log10(
                    measurements.per_prb_signal_energy[prb, local] * normalizer
                ) - 10 * torch.log10(measurements.noise_energy)
        db.widebandNoiseEnergy += measurements.noise_energy
        db.widebandSignalEnergy += measurements.signal_energy[local]
        db.widebandScCorr += measurements.subcarrier_correlation[local]
        db.widebandCsCorrUse += measurements.used_cyclic_shift_energy[local]
        db.widebandCsCorrNotUse += measurements.unused_cyclic_shift_energy


def computeSrsDescriptors(nSrsUes, SrsParamsList, cellParams, srsTable, srsRxDatabase):
    bw = np.asarray(srsTable.srs_BW_table)
    primes = np.asarray(srsTable.srsPrimes).reshape(-1)
    users = []
    rkhs = []
    for ue_index, prm in enumerate(SrsParamsList):
        n_slots, n_prbs, subcarriers, cs_max = _srs_descriptor_bandwidth_and_comb(
            cellParams, bw, prm
        )
        u, v = _srs_descriptor_sequence_hopping(
            cellParams=cellParams, prm=prm, n_slots=n_slots, subcarriers=subcarriers
        )
        n_combs, ports_per, port_focc, port_ue, port_l2, offsets = (
            _srs_descriptor_port_maps(prm, cs_max)
        )
        starts, n_hops = _srs_descriptor_frequency_hops(
            cellParams=cellParams, prm=prm, bw=bw, n_slots=n_slots
        )
        n_comb_sc = 12 // prm.combSize
        n_sub = int(bw[prm.configIdx, 2 * prm.bandwidthIdx]) * n_comb_sc
        table_index, prime, q = _srs_descriptor_low_papr_indices(
            n_sub=n_sub, primes=primes, prm=prm, u=u, v=v
        )
        unique, repetitions, rep = _srs_descriptor_repetition_layout(
            cellParams=cellParams, n_hops=n_hops, starts=starts, prm=prm
        )
        count = len(unique)
        db = srsRxDatabase[ue_index]
        _allocate_srs_descriptor_output_buffers(
            db=db, prm=prm, n_prbs=n_prbs, count=count, starts=starts
        )
        desc = struct(
            repSymIdxs=rep,
            hopStartPrbs=np.pad(np.asarray(unique), (0, 4 - count)),
            nRepPerHop=np.pad(np.asarray(repetitions), (0, 4 - count)),
            nPrbsPerHop=n_prbs,
            u=u,
            q=q,
            alphaCommon=0,
            n_SRS_cs_max=cs_max,
            lowPaprTableIdx=table_index,
            lowPaprPrime=prime,
            nPorts=prm.nAntPorts,
            nPortsPerComb=ports_per,
            portToFoccMap=port_focc,
            combSize=prm.combSize,
            combOffsets=offsets,
            nCombScPerPrb=n_comb_sc,
            chEstBuffStartPrbGrp=db.chEstBuffer_startPrbGrp,
            portToUeAntMap=port_ue,
            portToL2OutUeAntMap=port_l2,
            mu=cellParams.mu,
            nUniqueHops=count,
            prgSize=prm.prgSize,
            nHops_prime=count,
            nCombs=n_combs,
        )
        users.append(desc)
        _append_srs_rkhs_tasks(
            n_combs=n_combs, ports_per=ports_per, rkhs=rkhs, ue_index=ue_index
        )
    groups = []
    for ue_index, desc in enumerate(users):
        for hop in range(desc.nHops_prime):
            for comb in range(desc.nCombs):
                _append_srs_descriptor_group(
                    groups=groups,
                    users=users,
                    desc=desc,
                    hop=hop,
                    comb=comb,
                    ue_index=ue_index,
                )
    _append_srs_interfering_ues(groups, users)
    blocks = []
    for group_index, group in enumerate(groups):
        _append_srs_compute_blocks(
            cellParams=cellParams,
            users=users,
            group=group,
            blocks=blocks,
            group_index=group_index,
        )
    return users, groups, len(blocks), blocks, len(rkhs), rkhs, srsRxDatabase


def _filter_set(table, comb_size, n_ports):
    if comb_size == 2:
        if n_ports == 1:
            suffix = "1"
        elif n_ports == 2:
            suffix = "2"
        elif n_ports <= 4:
            suffix = "4"
        else:
            suffix = "8"
    elif n_ports == 1:
        suffix = "1"
    elif n_ports == 2:
        suffix = "2"
    elif n_ports <= 4:
        suffix = "4"
    elif n_ports <= 6:
        suffix = "6"
    else:
        suffix = "12"
    prefix = f"comb{comb_size}_nPorts{suffix}"
    debias = np.real_if_close(getattr(table, "noisEstDebias_" + prefix))
    return (
        np.asarray(getattr(table, "W_" + prefix + "_wide")),
        np.asarray(getattr(table, "W_" + prefix + "_narrow")),
        float(debias),
    )


def _reference_conjugate(desc, symbol, z_index, sc_index, table):
    if desc.lowPaprTableIdx == 0:
        return np.exp(
            -1j
            * (
                np.pi * np.asarray(table.srsLowPaprTable0)[desc.u[symbol], z_index] / 4
                + desc.alphaCommon * sc_index
            )
        )
    if desc.lowPaprTableIdx == 1:
        return np.exp(
            -1j
            * (
                np.pi * np.asarray(table.srsLowPaprTable1)[desc.u[symbol], z_index] / 4
                + desc.alphaCommon * sc_index
            )
        )
    m = z_index % desc.lowPaprPrime
    return np.exp(
        -1j
        * (
            -np.pi * desc.q[symbol] * m * (m + 1) / desc.lowPaprPrime
            + desc.alphaCommon * sc_index
        )
    )


def _write_srs_block_estimates(
    block: object,
    users: Sequence[object],
    database: Sequence[object],
    ports: Sequence[tuple[int, int, int, int, int, int]],
    average: np.ndarray | torch.Tensor,
    physical_average: np.ndarray | torch.Tensor | None,
    hop_start: int,
    n_prg: int,
) -> None:
    """Place one block's channel estimates in UE and L2 buffers."""
    antenna_slice = slice(block.blockStartAnt, block.blockStartAnt + block.nRxAnts)
    for port_offset, (_local, ue, comb_idx, hop, port, _focc_idx) in enumerate(ports):
        desc = users[ue]
        db = database[ue]
        buffer_offset = block.blockStartPrb // desc.prgSize - desc.chEstBuffStartPrbGrp
        l2_offset = (block.blockStartPrb - hop_start) // desc.prgSize + (
            desc.nPrbsPerHop // desc.prgSize
        ) * hop
        db.Hest[
            buffer_offset : buffer_offset + n_prg,
            antenna_slice,
            desc.portToUeAntMap[port, comb_idx],
        ] = average[port_offset]
        if physical_average is not None:
            db.HestPhysical[
                buffer_offset : buffer_offset + n_prg,
                antenna_slice,
                desc.portToUeAntMap[port, comb_idx],
            ] = physical_average[port_offset]
        db.HestToL2Inner[
            l2_offset : l2_offset + n_prg,
            antenna_slice,
            desc.portToL2OutUeAntMap[port, comb_idx],
        ] = average[port_offset]


def _srs_physical_average_numpy(
    hest: np.ndarray,
    phase: np.ndarray,
    sc_indices: np.ndarray,
    comb: int,
    prg_indices: np.ndarray,
    first: object,
    ports: Sequence[tuple[int, int, int, int, int, int]],
    n_ant: int,
) -> np.ndarray:
    """Restore the physical SRS phase before averaging sounding tones."""
    physical_average = np.zeros((len(ports), 4 // first.prgSize, n_ant), complex)
    for port_offset, (local, *_rest) in enumerate(ports):
        physical_tones = (
            hest[port_offset] * np.exp(1j * phase[local] * sc_indices * comb)[:, None]
        )
        np.add.at(physical_average[port_offset], prg_indices, physical_tones)
    return physical_average / (first.nCombScPerPrb * first.prgSize)


def srsComputeBlock(block, users, groups, database, Xtf_srs, table, policy):
    if isinstance(Xtf_srs, torch.Tensor):
        return _srs_compute_block_torch(
            block, users, groups, database, Xtf_srs, table, policy
        )
    control = policy
    group = groups[block.ueGroupIdx]
    first = users[group.ueIdxs[0]]
    hop_index = group.ueHopIdxs[0]
    comb_index = group.ueCombIdxs[0]
    reps = first.repSymIdxs[:, hop_index]
    n_reps = int(first.nRepPerHop[hop_index])
    hop_start = int(first.hopStartPrbs[hop_index])
    comb = first.combSize
    offset = int(first.combOffsets[comb_index])
    n_sc = 24 if comb == 2 else 12
    wide, narrow, debias = _filter_set(table, comb, group.nAntPorts)
    focc = np.asarray(table.srsFocc_comb2 if comb == 2 else table.srsFocc_comb4)
    focc_length = 8 if comb == 2 else 12
    sc_indices = np.arange(n_sc)
    antenna_indices = block.blockStartAnt + np.arange(block.nRxAnts)
    symbols = np.asarray(reps[:n_reps], dtype=int)
    z_indices = sc_indices + first.nCombScPerPrb * (block.blockStartPrb - hop_start)
    load_indices = 12 * block.blockStartPrb + sc_indices * comb + offset
    references = np.stack(
        [
            _reference_conjugate(
                desc=first,
                symbol=int(symbol - first.repSymIdxs[0, 0]),
                z_index=z_indices,
                sc_index=sc_indices,
                table=table,
            )
            for symbol in symbols
        ],
        axis=1,
    )
    samples = np.asarray(Xtf_srs)[
        load_indices[:, None, None],
        symbols[None, :, None],
        antenna_indices[None, None, :],
    ]
    despread = references[:, :, None] * samples
    rx = np.sum(despread, axis=1) / n_reps

    ports = _srs_group_port_order(users, group)
    hest = np.zeros((12, n_sc, block.nRxAnts), complex)
    for port_offset, (_local, _ue, _comb_idx, _hop, _port, focc_idx) in enumerate(
        ports
    ):
        cover = np.conj(focc[sc_indices % focc_length, focc_idx])
        hest[port_offset] = wide[:n_sc, :n_sc] @ (cover[:, None] * rx)
    phase = np.zeros(len(group.ueIdxs))
    sc_corr = np.zeros(len(group.ueIdxs), complex)
    port_offset = 0
    for local, ue in enumerate(group.ueIdxs):
        count = users[ue].nPortsPerComb
        values = hest[port_offset : port_offset + count]
        sc_corr[local] = np.sum(np.conj(values[:, :-1, :]) * values[:, 1:, :]) / (
            block.nRxAnts * (n_sc - 1) * count
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            phase[local] = np.arctan(sc_corr[local].imag / sc_corr[local].real) / comb
        port_offset += count
    for port_offset, (local, _ue, _comb_idx, _hop, _port, focc_idx) in enumerate(ports):
        cover = np.conj(focc[sc_indices % focc_length, focc_idx]) * np.exp(
            -1j * phase[local] * sc_indices * comb
        )
        hest[port_offset] = narrow[:n_sc, :n_sc] @ (cover[:, None] * rx)
    n_prg = 4 // first.prgSize
    average = np.zeros((12, n_prg, block.nRxAnts), complex)
    signal_prb = np.zeros((4, 12))
    signal = np.zeros(12)
    noise = 0.0
    reconstructed = np.zeros_like(rx)
    prg_indices = sc_indices // (first.prgSize * first.nCombScPerPrb)
    prb_indices = sc_indices // first.nCombScPerPrb
    port_terms = []
    for port_offset, (local, _ue, _comb_idx, _hop, _port, focc_idx) in enumerate(ports):
        port_rx = (
            focc[sc_indices % focc_length, focc_idx, None]
            * np.exp(1j * phase[local] * sc_indices[:, None] * comb)
            * hest[port_offset]
        )
        reconstructed += port_rx
        port_terms.append(port_rx)
        energy = np.abs(hest[port_offset]) ** 2
        signal[local] += np.sum(energy)
        for prb in range(4):
            signal_prb[prb, local] += np.sum(energy[prb_indices == prb])
    for sc in range(n_sc):
        average[: len(ports), prg_indices[sc], :] += hest[: len(ports), sc, :]
    physical_average = (
        _srs_physical_average_numpy(
            hest, phase, sc_indices, comb, prg_indices, first, ports, block.nRxAnts
        )
        if policy.report_physical_phase
        else None
    )
    noise = np.sum(np.abs(reconstructed - rx) ** 2)
    rep_spread = _srs_rep_spread_numpy(
        despread, rx, ports, port_terms, _srs_partial_interferers(group, n_reps)
    )
    for local, ue in enumerate(group.ueIdxs):
        signal[local] /= block.nRxAnts * users[ue].nPortsPerComb * n_sc
    used, unused = _srs_numpy_cyclic_shift_energy(
        block=block,
        users=users,
        n_sc=n_sc,
        first=first,
        rx=rx,
        sc_indices=sc_indices,
        group=group,
    )
    noise = debias * noise / (block.nRxAnts * n_sc)
    if n_reps > 1:
        rep_noise = rep_spread / ((n_reps - 1) * block.nRxAnts * n_sc)
        noise = max(1e-6, min(rep_noise, n_reps * noise))
    elif _srs_leakage_corrected(group.nAntPorts, comb):
        floor = 1e-6
        if group.nAntPorts < first.n_SRS_cs_max:
            floor = max(floor, min(noise, float(unused)))
        noise = max(floor, noise - np.mean(signal[: group.nUes]) * 1e-3)
    average = fp16nv(
        (average / (first.nCombScPerPrb * first.prgSize)).real, control.fp16AlgoSel
    ) + 1j * fp16nv(
        (average / (first.nCombScPerPrb * first.prgSize)).imag, control.fp16AlgoSel
    )
    _write_srs_block_estimates(
        block,
        users,
        database,
        [port for port in ports if port[0] < group.nUes],
        average,
        physical_average,
        hop_start,
        n_prg,
    )
    measurements = _SrsMeasurements(
        per_prb_signal_energy=signal_prb,
        noise_energy=noise,
        signal_energy=signal,
        subcarrier_correlation=sc_corr,
        used_cyclic_shift_energy=used,
        unused_cyclic_shift_energy=unused,
    )
    _accumulate_srs_numpy_block_measurements(
        users=users,
        database=database,
        block=block,
        group=group,
        comb_index=comb_index,
        hop_start=hop_start,
        measurements=measurements,
    )
    return database


def _prime_reference_phase_torch(
    desc,
    symbol,
    z_index,
    sc_index,
    device,
    real_dtype,
    *,
    legacy=False,
):
    """Build a prime-length SRS phase without default-dtype demotion."""

    if legacy:
        m = torch.remainder(z_index, desc.lowPaprPrime)
        return (
            -torch.pi * desc.q[symbol] * m * (m + 1) / desc.lowPaprPrime
            + desc.alphaCommon * sc_index
        )
    m = torch.remainder(z_index, desc.lowPaprPrime)
    if real_dtype == torch.float32:
        # exp is periodic in 2*pi. Reduce the integer numerator first so
        # large hopping roots do not lose phase bits in float32 arithmetic.
        numerator = torch.remainder(
            int(desc.q[symbol]) * m * (m + 1), 2 * desc.lowPaprPrime
        )
        root_phase = -torch.pi * numerator.to(real_dtype) / desc.lowPaprPrime
    else:
        q = torch.full((), float(desc.q[symbol]), dtype=real_dtype, device=device)
        root_phase = (
            -torch.pi
            * q
            * m.to(real_dtype)
            * (m.to(real_dtype) + 1)
            / desc.lowPaprPrime
        )
    return root_phase + desc.alphaCommon * sc_index.to(real_dtype)


def _reference_conjugate_torch(
    desc, symbol, z_index, sc_index, table, device, real_dtype, *, legacy=False
):
    if desc.lowPaprTableIdx == 0:
        rows = _cached_srs_tensor(
            table,
            "lowpapr0",
            np.asarray(table.srsLowPaprTable0),
            device=device,
            dtype=real_dtype,
        )
        row = rows[int(desc.u[symbol])]
        phase = (
            row.index_select(0, z_index) * torch.pi / 4 + desc.alphaCommon * sc_index
        )
        return torch.exp(-1j * phase)
    if desc.lowPaprTableIdx == 1:
        rows = _cached_srs_tensor(
            table,
            "lowpapr1",
            np.asarray(table.srsLowPaprTable1),
            device=device,
            dtype=real_dtype,
        )
        row = rows[int(desc.u[symbol])]
        phase = (
            row.index_select(0, z_index) * torch.pi / 4 + desc.alphaCommon * sc_index
        )
        return torch.exp(-1j * phase)
    # Keep the prime-length phase in the receiver's requested precision.
    # PyTorch otherwise combines a Python/NumPy scalar with the integer
    # modulo indices using the default floating dtype, silently reducing the
    # FP64 GenTV receiver to FP32 reference-sequence arithmetic.
    phase = _prime_reference_phase_torch(
        desc=desc,
        symbol=symbol,
        z_index=z_index,
        sc_index=sc_index,
        device=device,
        real_dtype=real_dtype,
        legacy=legacy,
    )
    return torch.exp(-1j * phase)


def _srs_physical_average_torch(
    hest: torch.Tensor,
    phase: torch.Tensor,
    sc_indices: torch.Tensor,
    comb: int,
    prg_indices: torch.Tensor,
    first: object,
    ports: Sequence[tuple[int, int, int, int, int, int]],
    n_ant: int,
) -> torch.Tensor:
    """Restore physical phase and accumulate each port into PRGs."""
    physical_average = torch.zeros(
        (len(ports), 4 // first.prgSize, n_ant),
        dtype=hest.dtype,
        device=hest.device,
    )
    for port_offset, (local, *_rest) in enumerate(ports):
        physical_tones = (
            hest[port_offset]
            * torch.exp(1j * phase[local] * sc_indices * comb)[:, None]
        )
        physical_average[port_offset].index_add_(0, prg_indices, physical_tones)
    return physical_average / (first.nCombScPerPrb * first.prgSize)


def _srs_compute_block_torch(block, users, groups, database, Xtf_srs, table, policy):
    """Original per-block arithmetic retained as the exact-fidelity lane."""
    control = policy
    device = Xtf_srs.device
    complex_dtype = Xtf_srs.dtype
    real_dtype = Xtf_srs.real.dtype
    group = groups[block.ueGroupIdx]
    first = users[group.ueIdxs[0]]
    hop_index = group.ueHopIdxs[0]
    comb_index = group.ueCombIdxs[0]
    reps = first.repSymIdxs[:, hop_index]
    n_reps = int(first.nRepPerHop[hop_index])
    hop_start = int(first.hopStartPrbs[hop_index])
    comb = first.combSize
    offset = int(first.combOffsets[comb_index])
    n_sc = 24 if comb == 2 else 12
    wide_np, narrow_np, debias = _filter_set(table, comb, group.nAntPorts)
    prefix = f"exact_comb{comb}_ports{group.nAntPorts}_nsc{n_sc}"
    wide = _cached_srs_tensor(
        table,
        prefix + "_wide",
        wide_np[:n_sc, :n_sc],
        device=device,
        dtype=complex_dtype,
    )
    narrow = _cached_srs_tensor(
        table,
        prefix + "_narrow",
        narrow_np[:n_sc, :n_sc],
        device=device,
        dtype=complex_dtype,
    )
    focc = _cached_srs_tensor(
        table,
        f"exact_comb{comb}_focc",
        np.asarray(table.srsFocc_comb2 if comb == 2 else table.srsFocc_comb4),
        device=device,
        dtype=complex_dtype,
    )
    focc_length = 8 if comb == 2 else 12
    sc_indices = torch.arange(n_sc, dtype=torch.long, device=device)
    antenna_indices = block.blockStartAnt + torch.arange(
        block.nRxAnts, dtype=torch.long, device=device
    )
    symbols = _cached_srs_tensor(
        table,
        (prefix, "symbols", tuple(int(v) for v in reps[:n_reps])),
        np.asarray(reps[:n_reps]),
        device=device,
        dtype=torch.long,
    )
    z_indices = sc_indices + first.nCombScPerPrb * (block.blockStartPrb - hop_start)
    load_indices = 12 * block.blockStartPrb + sc_indices * comb + offset
    references = torch.stack(
        [
            _reference_conjugate_torch(
                desc=first,
                symbol=int(symbol - first.repSymIdxs[0, 0]),
                z_index=z_indices,
                sc_index=sc_indices,
                table=table,
                device=device,
                real_dtype=real_dtype,
                legacy=policy.legacy_performance_prime_phase,
            )
            for symbol in reps[:n_reps]
        ],
        dim=1,
    ).to(complex_dtype)
    samples = Xtf_srs[
        load_indices[:, None, None],
        symbols[None, :, None],
        antenna_indices[None, None, :],
    ]
    despread = references[:, :, None] * samples
    rx = torch.sum(despread, dim=1) / n_reps
    rep_spread = (
        torch.sum(torch.abs(despread - rx[:, None, :]) ** 2) if n_reps > 1 else None
    )
    ports = _srs_group_port_order(users, group)
    hest = torch.zeros((12, n_sc, block.nRxAnts), dtype=complex_dtype, device=device)
    for port_offset, (_local, _ue, _comb_idx, _hop, _port, focc_idx) in enumerate(
        ports
    ):
        cover = torch.conj(focc[torch.remainder(sc_indices, focc_length), focc_idx])
        hest[port_offset] = wide @ (cover[:, None] * rx)
    phase = torch.zeros(len(group.ueIdxs), dtype=real_dtype, device=device)
    sc_corr = torch.zeros(len(group.ueIdxs), dtype=complex_dtype, device=device)
    port_offset = 0
    for local, ue in enumerate(group.ueIdxs):
        count = users[ue].nPortsPerComb
        values = hest[port_offset : port_offset + count]
        sc_corr[local] = torch.sum(torch.conj(values[:, :-1, :]) * values[:, 1:, :]) / (
            block.nRxAnts * (n_sc - 1) * count
        )
        phase[local] = torch.atan(sc_corr[local].imag / sc_corr[local].real) / comb
        port_offset += count
    for port_offset, (local, _ue, _comb_idx, _hop, _port, focc_idx) in enumerate(ports):
        cover = torch.conj(
            focc[torch.remainder(sc_indices, focc_length), focc_idx]
        ) * torch.exp(-1j * phase[local] * sc_indices * comb)
        hest[port_offset] = narrow @ (cover[:, None] * rx)
    n_prg = 4 // first.prgSize
    average = torch.zeros(
        (12, n_prg, block.nRxAnts), dtype=complex_dtype, device=device
    )
    signal_prb = torch.zeros((4, 12), dtype=real_dtype, device=device)
    signal = torch.zeros(12, dtype=real_dtype, device=device)
    reconstructed = torch.zeros_like(rx)
    prg_indices = torch.div(
        sc_indices, first.prgSize * first.nCombScPerPrb, rounding_mode="floor"
    )
    prb_indices = torch.div(sc_indices, first.nCombScPerPrb, rounding_mode="floor")
    partial = _srs_partial_interferers(group, n_reps)
    rep_interf = torch.zeros_like(despread)
    for port_offset, (local, _ue, _comb_idx, _hop, _port, focc_idx) in enumerate(ports):
        port_rx = (
            focc[torch.remainder(sc_indices, focc_length), focc_idx, None]
            * torch.exp(1j * phase[local] * sc_indices[:, None] * comb)
            * hest[port_offset]
        )
        reconstructed += port_rx
        if local in partial:
            rep_list, scale = partial[local]
            rep_interf[:, rep_list, :] += scale * port_rx[:, None, :]
        energy = torch.abs(hest[port_offset]) ** 2
        signal[local] += torch.sum(energy)
        for prb in range(4):
            signal_prb[prb, local] += torch.sum(energy[prb_indices == prb])
    for sc in range(n_sc):
        average[: len(ports), prg_indices[sc], :] += hest[: len(ports), sc, :]
    physical_average = (
        _srs_physical_average_torch(
            hest, phase, sc_indices, comb, prg_indices, first, ports, block.nRxAnts
        )
        if policy.report_physical_phase
        else None
    )
    noise = torch.sum(torch.abs(reconstructed - rx) ** 2)
    if partial:
        # Partially present UEs removed from the repetitions they transmit on; the
        # reported and the fully present UEs cancel in the spread.
        residual_reps = despread - rep_interf
        rep_spread = torch.sum(
            torch.abs(residual_reps - torch.mean(residual_reps, dim=1, keepdim=True))
            ** 2
        )
    for local, ue in enumerate(group.ueIdxs):
        signal[local] /= block.nRxAnts * users[ue].nPortsPerComb * n_sc
    used, unused = _srs_tensor_cyclic_shift_energy(
        block=block,
        users=users,
        n_sc=n_sc,
        first=first,
        complex_dtype=complex_dtype,
        device=device,
        rx=rx,
        sc_indices=sc_indices,
        real_dtype=real_dtype,
        group=group,
    )
    noise = _srs_tensor_noise_energy(
        residual=debias * noise / (block.nRxAnts * n_sc),
        rep_spread=(
            None
            if rep_spread is None
            else rep_spread / ((n_reps - 1) * block.nRxAnts * n_sc)
        ),
        unused=unused,
        mean_signal=torch.mean(signal[: group.nUes]),
        n_reps=n_reps,
        group=group,
        comb=comb,
        n_cs_max=first.n_SRS_cs_max,
    )
    average = average / (first.nCombScPerPrb * first.prgSize)
    average = torch.complex(
        _fp16nv_real_torch(average.real, control.fp16AlgoSel),
        _fp16nv_real_torch(average.imag, control.fp16AlgoSel),
    ).to(complex_dtype)
    _write_srs_block_estimates(
        block,
        users,
        database,
        [port for port in ports if port[0] < group.nUes],
        average,
        physical_average,
        hop_start,
        n_prg,
    )
    measurements = _SrsMeasurements(
        per_prb_signal_energy=signal_prb,
        noise_energy=noise,
        signal_energy=signal,
        subcarrier_correlation=sc_corr,
        used_cyclic_shift_energy=used,
        unused_cyclic_shift_energy=unused,
    )
    _accumulate_srs_tensor_block_measurements(
        users=users,
        database=database,
        block=block,
        group=group,
        comb_index=comb_index,
        hop_start=hop_start,
        measurements=measurements,
    )
    return database


def _cached_srs_tensor(table, name, values, *, device, dtype):
    signature_cache = getattr(table, "_lls_tensor_signatures", None)
    if signature_cache is None:
        signature_cache = OrderedDict()
        table._lls_tensor_signatures = signature_cache
    signature_key = repr(name)
    signature = signature_cache.get(signature_key)
    if signature is None:
        source = np.ascontiguousarray(values)
        digest = hashlib.sha256()
        digest.update(signature_key.encode("utf-8"))
        digest.update(str(source.shape).encode("utf-8"))
        digest.update(str(source.dtype).encode("utf-8"))
        digest.update(source.tobytes())
        signature = digest.hexdigest()
        signature_cache[signature_key] = signature
        while len(signature_cache) > _SRS_DEVICE_CACHE_LIMIT:
            signature_cache.popitem(last=False)
    else:
        signature_cache.move_to_end(signature_key)
    key = (signature, str(device), str(dtype))
    resources = active_runtime_resources()

    def build_tensor():
        return torch.as_tensor(values, dtype=dtype, device=device)

    if resources is not None:
        element_size = torch.empty((), dtype=dtype).element_size()
        return resources.get_or_create(
            f"srs:receiver-table:{signature}:{device}:{dtype}",
            build_tensor,
            kind="device-constant",
            family="srs",
            estimated_peak_bytes=int(np.asarray(values).size) * element_size,
        )
    cache = getattr(table, "_lls_tensor_cache", None)
    if cache is None:
        cache = OrderedDict()
        table._lls_tensor_cache = cache
    tensor = cache.get(key)
    if tensor is None:
        tensor = build_tensor()
        cache[key] = tensor
        while len(cache) > _SRS_DEVICE_CACHE_LIMIT:
            cache.popitem(last=False)
    else:
        cache.move_to_end(key)
    return tensor


def _srs_compute_blocks_torch(blocks, users, groups, database, Xtf_srs, table, policy):
    """Process one UE-group/antenna slice as LLS fast does."""
    if not blocks:
        return database
    first_block = blocks[0]
    if any(
        (b.ueGroupIdx, b.blockStartAnt, b.nRxAnts)
        != (first_block.ueGroupIdx, first_block.blockStartAnt, first_block.nRxAnts)
        for b in blocks
    ):
        raise ValueError("SRS Torch block batch must share group and antenna slice")
    control = policy
    device = Xtf_srs.device
    complex_dtype = Xtf_srs.dtype
    real_dtype = Xtf_srs.real.dtype
    group = groups[first_block.ueGroupIdx]
    first = users[group.ueIdxs[0]]
    hop_index = group.ueHopIdxs[0]
    comb_index = group.ueCombIdxs[0]
    reps = first.repSymIdxs[:, hop_index]
    n_reps = int(first.nRepPerHop[hop_index])
    hop_start = int(first.hopStartPrbs[hop_index])
    comb = first.combSize
    offset = int(first.combOffsets[comb_index])
    n_sc = 24 if comb == 2 else 12
    batch_size = len(blocks)
    n_ant = int(first_block.nRxAnts)
    wide_np, narrow_np, debias = _filter_set(table, comb, group.nAntPorts)
    prefix = f"comb{comb}_ports{group.nAntPorts}_nsc{n_sc}"
    wide = _cached_srs_tensor(
        table,
        prefix + "_wide",
        wide_np[:n_sc, :n_sc],
        device=device,
        dtype=complex_dtype,
    )
    narrow = _cached_srs_tensor(
        table,
        prefix + "_narrow",
        narrow_np[:n_sc, :n_sc],
        device=device,
        dtype=complex_dtype,
    )
    focc = _cached_srs_tensor(
        table,
        f"comb{comb}_focc",
        np.asarray(table.srsFocc_comb2 if comb == 2 else table.srsFocc_comb4),
        device=device,
        dtype=complex_dtype,
    )
    focc_length = 8 if comb == 2 else 12
    sc_indices = torch.arange(n_sc, dtype=torch.long, device=device)
    start_values = tuple(int(b.blockStartPrb) for b in blocks)
    starts = _cached_srs_tensor(
        table,
        (prefix, "starts", start_values),
        np.asarray(start_values),
        device=device,
        dtype=torch.long,
    )
    antenna_indices = first_block.blockStartAnt + torch.arange(
        n_ant, dtype=torch.long, device=device
    )
    symbols = _cached_srs_tensor(
        table,
        (prefix, "symbols", tuple(int(v) for v in reps[:n_reps])),
        np.asarray(reps[:n_reps]),
        device=device,
        dtype=torch.long,
    )
    z_indices = sc_indices[None, :] + first.nCombScPerPrb * (
        starts[:, None] - hop_start
    )
    load_indices = 12 * starts[:, None] + sc_indices[None, :] * comb + offset
    reference = _srs_batch_repetition_references(
        table=table,
        policy=policy,
        reps=reps,
        n_reps=n_reps,
        first=first,
        device=device,
        real_dtype=real_dtype,
        z_indices=z_indices,
        sc_indices=sc_indices,
        complex_dtype=complex_dtype,
    )
    samples = Xtf_srs[
        load_indices[:, :, None, None],
        symbols[None, None, :, None],
        antenna_indices[None, None, None, :],
    ]
    despread = reference[:, :, :, None] * samples
    rx = torch.sum(despread, dim=2) / n_reps
    ports = _srs_group_port_order(users, group)
    n_ports = len(ports)
    sc_mod = torch.remainder(sc_indices, focc_length)
    first_cover = torch.stack([torch.conj(focc[sc_mod, p[5]]) for p in ports], dim=0)
    hest = torch.einsum(
        "ij,bpja->bpia", wide, first_cover[None, :, :, None] * rx[:, None, :, :]
    )
    correlations = []
    port_offset = 0
    for ue in group.ueIdxs:
        count = users[ue].nPortsPerComb
        values = hest[:, port_offset : port_offset + count]
        correlations.append(
            torch.sum(
                torch.conj(values[:, :, :-1, :]) * values[:, :, 1:, :], dim=(1, 2, 3)
            )
            / (n_ant * (n_sc - 1) * count)
        )
        port_offset += count
    sc_corr = torch.stack(correlations, dim=1)
    phase = torch.atan(sc_corr.imag / sc_corr.real) / comb
    second_cover = torch.stack(
        [
            torch.conj(focc[sc_mod, focc_idx])[None, :]
            * torch.exp(-1j * phase[:, local, None] * sc_indices[None, :] * comb)
            for local, _ue, _comb_idx, _hop, _port, focc_idx in ports
        ],
        dim=1,
    )
    hest = torch.einsum(
        "ij,bpja->bpia", narrow, second_cover[:, :, :, None] * rx[:, None, :, :]
    )
    port_rx = torch.conj(second_cover)[:, :, :, None] * hest
    reconstructed = torch.sum(port_rx, dim=1)
    rep_spread = _srs_rep_spread_batch(
        despread, rx, ports, port_rx, _srs_partial_interferers(group, n_reps)
    )
    energy = torch.abs(hest) ** 2
    signal_values = []
    signal_prb_values = []
    port_offset = 0
    sc_per_prb = first.nCombScPerPrb
    for ue in group.ueIdxs:
        count = users[ue].nPortsPerComb
        ue_energy = energy[:, port_offset : port_offset + count]
        signal_values.append(
            torch.sum(ue_energy, dim=(1, 2, 3)) / (n_ant * count * n_sc)
        )
        signal_prb_values.append(
            ue_energy.reshape(batch_size, count, 4, sc_per_prb, n_ant).sum(
                dim=(1, 3, 4)
            )
        )
        port_offset += count
    signal = torch.stack(signal_values, dim=1)
    signal_prb = torch.stack(signal_prb_values, dim=2)
    residual = (
        float(debias)
        * torch.sum(torch.abs(reconstructed - rx) ** 2, dim=(1, 2))
        / (n_ant * n_sc)
    )
    cs_indices = torch.arange(first.n_SRS_cs_max, dtype=real_dtype, device=device)
    cs_basis = torch.exp(
        -1j
        * 2
        * torch.pi
        * cs_indices[:, None]
        * sc_indices[None, :]
        / first.n_SRS_cs_max
    ).to(complex_dtype)
    cs_corr = torch.einsum("cn,bna->bac", cs_basis, rx) / math.sqrt(n_sc * n_ant)
    cs_energy = torch.sum(torch.abs(cs_corr) ** 2, dim=1)
    used, unused = _srs_batch_cyclic_shift_energy(
        users=users,
        table=table,
        first=first,
        group=group,
        prefix=prefix,
        device=device,
        real_dtype=real_dtype,
        cs_energy=cs_energy,
    )
    noise = _srs_tensor_noise_energy(
        residual=residual,
        rep_spread=(
            None if rep_spread is None else rep_spread / ((n_reps - 1) * n_ant * n_sc)
        ),
        unused=unused,
        mean_signal=torch.mean(signal[:, : group.nUes], dim=1),
        n_reps=n_reps,
        group=group,
        comb=comb,
        n_cs_max=first.n_SRS_cs_max,
    )
    n_prg = 4 // first.prgSize
    physical_average = None
    if policy.report_physical_phase:
        # Restore the delay ramp per tone before PRG averaging. Hest remains
        # the original beamforming estimate.
        port_phases = torch.stack([phase[:, local] for local, *_rest in ports], dim=1)
        physical_tones = hest * torch.exp(
            1j * port_phases[:, :, None, None] * sc_indices[None, None, :, None] * comb
        )
        physical_average = physical_tones.reshape(
            batch_size, n_ports, n_prg, first.prgSize * first.nCombScPerPrb, n_ant
        ).mean(dim=3)
    average = hest.reshape(
        batch_size, n_ports, n_prg, first.prgSize * first.nCombScPerPrb, n_ant
    ).sum(dim=3) / (first.nCombScPerPrb * first.prgSize)
    average = torch.complex(
        _fp16nv_real_torch(average.real, control.fp16AlgoSel),
        _fp16nv_real_torch(average.imag, control.fp16AlgoSel),
    ).to(complex_dtype)
    layout = _write_srs_batch_estimates(
        blocks=blocks,
        users=users,
        database=database,
        first_block=first_block,
        n_ant=n_ant,
        batch_size=batch_size,
        ports=[port for port in ports if port[0] < group.nUes],
        hop_start=hop_start,
        average=average,
        n_prg=n_prg,
        physical_average=physical_average,
    )
    measurements = _SrsMeasurements(
        per_prb_signal_energy=signal_prb,
        noise_energy=noise,
        signal_energy=signal,
        subcarrier_correlation=sc_corr,
        used_cyclic_shift_energy=used,
        unused_cyclic_shift_energy=unused,
    )
    _accumulate_srs_batch_measurements(
        users=users,
        database=database,
        group=group,
        comb_index=comb_index,
        first_block=first_block,
        layout=layout,
        measurements=measurements,
    )
    return database


def _fp16nv_real_torch(values: torch.Tensor, selector: int) -> torch.Tensor:
    if int(selector) in (0, 1):
        return values.to(torch.float16).to(values.dtype)
    if int(selector) != 2:
        raise ValueError("fp16AlgoSel is not supported")
    smallest = 2.0**-24
    largest_subnormal = 2.0**-14 * (1 - 2.0**-10)
    largest = (2 - 2.0**-10) * 2.0**15
    magnitude = values.abs()
    result = values.clone()
    result = torch.where(values > largest, torch.full_like(result, torch.inf), result)
    result = torch.where(values < -largest, torch.full_like(result, -torch.inf), result)
    result = torch.where(magnitude < smallest, torch.zeros_like(result), result)
    subnormal = (magnitude >= smallest) & (magnitude <= largest_subnormal)
    result = torch.where(
        subnormal,
        torch.sign(values)
        * torch.floor(torch.abs(values / (2.0**-24)) + 0.5)
        * (2.0**-24),
        result,
    )
    normal = (magnitude > largest_subnormal) & (magnitude <= largest)
    safe = torch.where(normal, magnitude, torch.ones_like(magnitude))
    step = torch.pow(
        torch.full((), 2.0, dtype=values.dtype, device=values.device),
        torch.floor(torch.log2(safe)) - 10,
    )
    return torch.where(
        normal,
        torch.sign(values) * torch.floor(torch.abs(values / step) + 0.5) * step,
        result,
    )


@dataclass(frozen=True, slots=True)
class SrsReceiverPolicy:
    normalization: int
    constant_scaler: float
    fp16AlgoSel: int = 2
    legacy_performance_prime_phase: bool = False
    report_physical_phase: bool = False


def _finalize_srs_cyclic_shift_ratio(output, tensor_path: bool, rkhs: bool):
    """Apply the existing selector-dependent cyclic-shift ratio."""
    if rkhs:
        # Selector 1 does not calculate the MMSE cyclic-shift ratio.
        output.widebandCsCorrRatioDb = (
            torch.zeros_like(output.widebandCsCorrUse)
            if tensor_path
            else np.zeros_like(output.widebandCsCorrUse)
        )
    else:
        output.widebandCsCorrRatioDb = 10 * (
            torch.log10(output.widebandCsCorrUse / output.widebandCsCorrNotUse)
            if tensor_path
            else np.log10(output.widebandCsCorrUse / output.widebandCsCorrNotUse)
        )


def _finalize_outputs(
    database, users, policy: SrsReceiverPolicy, *, rkhs: bool = False
):
    for output, descriptor in zip(database, users, strict=True):
        spacing = 2**descriptor.mu * 15e3
        tensor_path = isinstance(output.Hest, torch.Tensor)
        if tensor_path:
            output.widebandSnr = 10 * torch.log10(
                output.widebandSignalEnergy
            ) - 10 * torch.log10(output.widebandNoiseEnergy)
            output.toEstMicroSec = (
                -1e6
                * torch.atan(output.widebandScCorr.imag / output.widebandScCorr.real)
                / (2 * torch.pi * spacing * descriptor.combSize)
            )
        else:
            output.widebandSnr = 10 * np.log10(
                output.widebandSignalEnergy
            ) - 10 * np.log10(output.widebandNoiseEnergy)
            with np.errstate(divide="ignore", invalid="ignore"):
                output.toEstMicroSec = (
                    -1e6
                    * np.arctan(output.widebandScCorr.imag / output.widebandScCorr.real)
                    / (2 * np.pi * spacing * descriptor.combSize)
                )
        output.nUniqueHops = descriptor.nUniqueHops
        output.nPrbsPerHop = descriptor.nPrbsPerHop
        output.hopStartPrbs = descriptor.hopStartPrbs
        _finalize_srs_cyclic_shift_ratio(output, tensor_path, rkhs)
        if output.prgSizeL2 > 4:
            ratio = output.prgSizeL2 // output.prgSize
            offset = ratio // 2
            output.HestToL2[:] = output.HestToL2Inner[offset - 1 :: ratio][
                : len(output.HestToL2)
            ]
        else:
            output.HestToL2 = (
                output.HestToL2Inner.clone()
                if tensor_path
                else output.HestToL2Inner.copy()
            )
        if policy.normalization == 0:
            output.HestNormToL2 = output.HestToL2 * policy.constant_scaler
        elif policy.normalization == 1:
            maximum = (
                torch.max(torch.abs(output.HestToL2))
                if tensor_path
                else np.max(np.abs(output.HestToL2))
            )
            output.HestNormToL2 = output.HestToL2 / maximum * 32768
        else:
            raise ValueError("SRS to-L2 normalization selector is not supported")
    return database


def _parameters(
    config, received_antennas: int
) -> tuple[list[SimpleNamespace], SimpleNamespace]:
    values = []
    start = 100
    end = 0
    for pdu in config.pdus[: config.ue_count]:
        internal_prg = 2 if pdu.prg_size > 4 else pdu.prg_size
        values.append(
            struct(
                nAntPorts=pdu.antenna_ports,
                nSyms=pdu.symbols,
                nRepetitions=pdu.repetitions,
                combSize=pdu.comb_size,
                startSym=pdu.start_symbol,
                sequenceId=pdu.sequence_id,
                configIdx=pdu.configuration_index,
                bandwidthIdx=pdu.bandwidth_index,
                combOffset=pdu.comb_offset,
                cyclicShift=pdu.cyclic_shift,
                frequencyPosition=pdu.frequency_position,
                frequencyShift=pdu.frequency_shift,
                frequencyHopping=pdu.frequency_hopping,
                resourceType=pdu.resource_type,
                Tsrs=pdu.periodicity,
                Toffset=pdu.offset,
                groupOrSequenceHopping=pdu.group_or_sequence_hopping,
                prgSizeL2=pdu.prg_size,
                prgSize=internal_prg,
                RNTI=pdu.rnti,
                srsAntPortToUeAntMap=np.arange(pdu.antenna_ports, dtype=np.int64),
            )
        )
        start = min(start, pdu.start_symbol)
        end = max(end, pdu.start_symbol + pdu.symbols - 1)
    cell = struct(
        slotNum=config.slot_index % config.carrier.slots_per_frame,
        frameNum=config.carrier.sfn_start,
        mu=config.carrier.numerology,
        nRxAntSrs=received_antennas,
        nSymPerSlot=14,
        srsStartSym=start,
        srsEndSym=end,
        nSrsSym=end - start + 1,
        nPrbs=config.carrier.grid_resource_blocks,
    )
    return values, cell


def _detect_dft_srs_outputs(
    sliced, config, table, users, groups, database, policy, rkhs_graph_owner
):
    """Run the existing DFT group and polarization blocks and finalize their outputs."""
    if sliced.shape[2] not in BS_PANEL_PORTS:
        raise ValueError("SRS DFT requires canonical 4..256-port receive panels")
    report_prg_mean = config.algorithm.report_prg_mean or policy.report_physical_phase
    for group_index, group in enumerate(groups):
        dft_plan = prepare_dft_srs_group(users, group, table, sliced)
        for polarization in range(2):
            if rkhs_graph_owner is None:
                result = estimate_dft_srs_group(
                    sliced,
                    dft_plan,
                    polarization,
                    report_prg_mean=report_prg_mean,
                )
            else:
                result = execute_channel_graph(
                    rkhs_graph_owner,
                    (
                        "srs.dft",
                        report_prg_mean,
                        config.case_id,
                        config.slot_index,
                        group_index,
                        polarization,
                        tuple(sliced.shape),
                        str(sliced.dtype),
                        str(sliced.device),
                        policy.report_physical_phase,
                    ),
                    lambda values, plan=dft_plan, pol=polarization: (
                        estimate_dft_srs_group(
                            values, plan, pol, report_prg_mean=report_prg_mean
                        )
                    ),
                    sliced,
                    accepted_auto=True,
                    minimum_warmup=1,
                )
            estimates, noise, powers = result[:3]
            # The simulation channel and beamformer use interleaved
            # polarizations; the standalone DFT report groups them.
            antenna_indices = (
                2 * torch.arange(sliced.shape[2] // 2, device=sliced.device)
                + polarization
            )
            for index, (ue, comb_index, hop, port, _shift) in enumerate(
                dft_plan.ue_ports
            ):
                descriptor = users[ue]
                database_entry = database[ue]
                count = dft_plan.n_prbs // dft_plan.prg
                buffer_offset = dft_plan.hop_start // dft_plan.prg - int(
                    descriptor.chEstBuffStartPrbGrp
                )
                antenna_port = int(descriptor.portToUeAntMap[port, comb_index])
                l2_port = int(descriptor.portToL2OutUeAntMap[port, comb_index])
                database_entry.Hest[
                    buffer_offset : buffer_offset + count, antenna_indices, antenna_port
                ] = estimates[index]
                if report_prg_mean:
                    database_entry.HestPhysical[
                        buffer_offset : buffer_offset + count,
                        antenna_indices,
                        antenna_port,
                    ] = result[3][index]
                database_entry.HestToL2Inner[
                    hop * count : (hop + 1) * count, antenna_indices, l2_port
                ] = estimates[index]
                database_entry.widebandNoiseEnergy.add_(noise)
                database_entry.widebandSignalEnergy.add_(powers[index])
    outputs = _finalize_outputs(database, users, policy, rkhs=True)
    for output in outputs:
        output.toEstMicroSec = torch.zeros_like(output.toEstMicroSec)
    return outputs


def _detect_rkhs_srs_outputs(
    sliced, config, table, users, blocks, database, policy, graph_owner, scratch
):
    """Run each RKHS block with the selected optional measurement payload."""
    report_prg_mean = config.algorithm.report_prg_mean or policy.report_physical_phase
    for block in blocks:
        db = database[block.ueIdx]
        if graph_owner is None:
            estimate_rkhs_srs(
                sliced,
                users[block.ueIdx],
                block,
                db,
                table,
                scratch=scratch,
            )
            continue

        def estimate_one(values, *, descriptor=users[block.ueIdx], current=block):
            scratch = struct(
                Hest=torch.zeros_like(db.Hest),
                widebandNoiseEnergy=torch.zeros_like(db.widebandNoiseEnergy),
                widebandSignalEnergy=torch.zeros_like(db.widebandSignalEnergy),
            )
            if report_prg_mean:
                scratch.HestPhysical = torch.zeros_like(scratch.Hest)
            estimate_rkhs_srs(values, descriptor, current, scratch, table)
            result = (
                scratch.Hest,
                scratch.widebandNoiseEnergy,
                scratch.widebandSignalEnergy,
            )
            return (*result, scratch.HestPhysical) if report_prg_mean else result

        result = execute_channel_graph(
            graph_owner,
            (
                "srs.rkhs",
                report_prg_mean,
                config.case_id,
                config.slot_index,
                block.ueIdx,
                block.combIdx,
                block.portIdx,
                block.polIdx,
                tuple(sliced.shape),
                str(sliced.dtype),
                str(sliced.device),
            ),
            estimate_one,
            sliced,
            accepted_auto=True,
            minimum_warmup=1,
        )
        estimate, noise, signal = result[:3]
        db.Hest.add_(estimate)
        db.widebandNoiseEnergy.add_(noise)
        db.widebandSignalEnergy.add_(signal)
        if report_prg_mean:
            db.HestPhysical.add_(result[3])
    outputs = _finalize_outputs(database, users, policy, rkhs=True)
    for output in outputs:
        output.toEstMicroSec = torch.zeros_like(output.toEstMicroSec)
    return outputs


def _initialize_srs_physical_report(config, database) -> None:
    """Allocate opt-in measurement storage without changing production channels."""
    if config.algorithm.report_physical_phase or (
        config.algorithm.report_prg_mean and config.algorithm.estimator in (1, 2)
    ):
        for entry in database:
            entry.HestPhysical = torch.zeros_like(entry.Hest)


def detect_srs_cuphy(
    received: torch.Tensor,
    config,
    table,
    *,
    rkhs_graph_owner: object | None = None,
    rkhs_scratch: RkhsSrsScratch | None = None,
):
    """Run MMSE, RKHS, or DFT SRS detection for one slot.

    Args:
        received: Complex received grid with subcarrier, symbol, and antenna axes.
        config: SRS case configuration, including estimator selection.
        table: SRS reference sequences and estimator tables.
        rkhs_graph_owner: Optional owner for caching RKHS or DFT CUDA graphs.
            ``None`` runs the eager RKHS path.
        rkhs_scratch: Optional reusable selector-1 eager buffers owned by the
            prepared case plan. Ignored when ``rkhs_graph_owner`` is supplied.

    Returns:
        Tuple of receiver outputs, SRS parameters, cell parameters, and the
        received grid sliced to the SRS symbols.

    Raises:
        ValueError: If the selected SRS estimator is unsupported.

    Examples:
        Detect a configured SRS slot without graph caching::

            outputs, parameters, cell, sliced = detect_srs_cuphy(
                received, config, table
            )
    """

    if config.algorithm.estimator not in (0, 1, 2):
        raise ValueError("unsupported SRS channel estimator")
    parameters, cell = _parameters(config, received.shape[2])
    sliced = received[:, cell.srsStartSym : cell.srsEndSym + 1, :]
    database, _ = init_srs_rx_dataBase(
        nSrsUes=config.ue_count,
        SrsParamsList=parameters,
        cellParams=cell,
        device=sliced.device,
        dtype=sliced.dtype,
    )
    users, groups, _count, blocks, _rkhs_count, _rkhs, database = computeSrsDescriptors(
        nSrsUes=config.ue_count,
        SrsParamsList=parameters,
        cellParams=cell,
        srsTable=table,
        srsRxDatabase=database,
    )
    policy = SrsReceiverPolicy(
        normalization=config.algorithm.normalization,
        constant_scaler=config.algorithm.constant_scaler,
        legacy_performance_prime_phase=(
            config.algorithm.legacy_performance_prime_phase
        ),
        report_physical_phase=config.algorithm.report_physical_phase,
    )
    _initialize_srs_physical_report(config, database)
    if config.algorithm.estimator == 2:
        outputs = _detect_dft_srs_outputs(
            sliced, config, table, users, groups, database, policy, rkhs_graph_owner
        )
    elif config.algorithm.estimator == 1:
        outputs = _detect_rkhs_srs_outputs(
            sliced,
            config,
            table,
            users,
            _rkhs,
            database,
            policy,
            rkhs_graph_owner,
            rkhs_scratch,
        )
    else:
        batches = {}
        for block in blocks:
            batches.setdefault(
                (block.ueGroupIdx, block.blockStartAnt, block.nRxAnts), []
            ).append(block)
        for batch in batches.values():
            database = _srs_compute_blocks_torch(
                blocks=batch,
                users=users,
                groups=groups,
                database=database,
                Xtf_srs=sliced,
                table=table,
                policy=policy,
            )
        outputs = _finalize_outputs(database, users, policy)
    return tuple(outputs), tuple(parameters), cell, sliced


def detect_srs_cuphy_reference(received: np.ndarray, config, table):
    """Run LLS's NumPy exact-TV island at the serialization boundary."""
    if config.algorithm.estimator != 0:
        raise NotImplementedError(
            "RKHS SRS receiver is outside the enabled Level-1 suite"
        )
    received = np.asarray(received)
    parameters, cell = _parameters(config, received.shape[2])
    sliced = received[:, cell.srsStartSym : cell.srsEndSym + 1, :]
    database, _ = init_srs_rx_dataBase(config.ue_count, parameters, cell)
    users, groups, _count, blocks, _rkhs_count, _rkhs, database = computeSrsDescriptors(
        nSrsUes=config.ue_count,
        SrsParamsList=parameters,
        cellParams=cell,
        srsTable=table,
        srsRxDatabase=database,
    )
    policy = SrsReceiverPolicy(
        config.algorithm.normalization,
        config.algorithm.constant_scaler,
        report_physical_phase=config.algorithm.report_physical_phase,
    )
    if policy.report_physical_phase:
        for entry in database:
            entry.HestPhysical = np.zeros_like(entry.Hest)
    for block in blocks:
        database = srsComputeBlock(
            block=block,
            users=users,
            groups=groups,
            database=database,
            Xtf_srs=sliced,
            table=table,
            policy=policy,
        )
    return tuple(_finalize_outputs(database, users, policy))


__all__ = ["SrsReceiverPolicy", "detect_srs_cuphy", "detect_srs_cuphy_reference"]
