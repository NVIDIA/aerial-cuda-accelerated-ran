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

"""Compiled CSI-RS RE mapping plans shared by generation and detection."""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from aerial_lls.common.gold import build_Gold_sequence_torch
from aerial_lls.runtime.resources import active_runtime_resources


@dataclass(frozen=True)
class CsirsPlan:
    remap_k: np.ndarray
    remap_l: np.ndarray
    k: np.ndarray
    symbol: np.ndarray
    m: np.ndarray
    port: np.ndarray
    target: np.ndarray
    coefficient: np.ndarray
    group: np.ndarray
    used_symbols: tuple[int, ...]
    group_count: int
    ports: int
    kp_count: int
    lp_count: int
    row: int


@dataclass(frozen=True)
class TorchCsirsPlan:
    remap_k: torch.Tensor
    remap_l: torch.Tensor
    k: torch.Tensor
    symbol: torch.Tensor
    m: torch.Tensor
    port: torch.Tensor
    target: torch.Tensor
    coefficient: torch.Tensor
    group: torch.Tensor
    source: CsirsPlan


_PLAN_CACHE: OrderedDict[tuple[Any, ...], CsirsPlan] = OrderedDict()
_DEVICE_PLAN_CACHE: OrderedDict[
    tuple[object, ...], tuple[CsirsPlan, TorchCsirsPlan]
] = OrderedDict()
_PLAN_SIGNATURE_CACHE: OrderedDict[int, tuple[CsirsPlan, tuple[object, ...]]] = (
    OrderedDict()
)
_GOLD_DEVICE_CACHE: OrderedDict[tuple[int, int, str], torch.Tensor] = OrderedDict()


def compile_csirs_plan(prm: Any, table: Any) -> CsirsPlan:
    location = table.csirsLocTable
    row = int(prm.Row)
    pairs = tuple(
        tuple(int(value) for value in np.asarray(pair).reshape(-1))
        for pair in location.KBarLBar[row - 1]
    )
    groups = tuple(
        int(value)
        for value in np.asarray(location.CDMGroupIndices[row - 1]).reshape(-1)
    )
    kp = tuple(int(value) for value in np.asarray(location.KPrime[row - 1]).reshape(-1))
    lp = tuple(int(value) for value in np.asarray(location.LPrime[row - 1]).reshape(-1))
    key = (
        int(prm.StartRB),
        int(prm.NrOfRBs),
        row,
        int(prm.FreqDomain),
        int(prm.SymbL0),
        int(prm.SymbL1),
        int(prm.CDMType),
        int(prm.FreqDensity),
        pairs,
        groups,
        kp,
        lp,
    )
    cached = _PLAN_CACHE.get(key)
    if cached is not None:
        _PLAN_CACHE.move_to_end(key)
        return cached
    plan = _build_plan(prm=prm, table=table, pairs=pairs, groups=groups, kp=kp, lp=lp)
    _PLAN_CACHE[key] = plan
    while len(_PLAN_CACHE) > 256:
        _PLAN_CACHE.popitem(last=False)
    return plan


def torch_csirs_plan(
    plan: CsirsPlan, device: torch.device, dtype: torch.dtype
) -> TorchCsirsPlan:
    key = (*_csirs_plan_structural_key(plan), str(device), dtype)
    resources = active_runtime_resources()
    if resources is not None:
        digest = hashlib.sha256(repr(key).encode("utf-8")).hexdigest()
        value = resources.get_or_create(
            f"csirs:plan:{digest}",
            lambda: (plan, _build_torch_csirs_plan(plan, device, dtype)),
            kind="device-plan",
            family="csirs",
        )
        return value[1]
    entry = _DEVICE_PLAN_CACHE.get(key)
    if entry is not None and entry[0] is plan:
        _DEVICE_PLAN_CACHE.move_to_end(key)
        return entry[1]
    cached = _build_torch_csirs_plan(plan, device, dtype)
    _DEVICE_PLAN_CACHE[key] = (plan, cached)
    while len(_DEVICE_PLAN_CACHE) > 32:
        _DEVICE_PLAN_CACHE.popitem(last=False)
    return cached


def _csirs_plan_structural_key(plan: CsirsPlan) -> tuple[object, ...]:
    identity = id(plan)
    cached = _PLAN_SIGNATURE_CACHE.get(identity)
    if cached is not None and cached[0] is plan:
        _PLAN_SIGNATURE_CACHE.move_to_end(identity)
        return cached[1]
    digest = hashlib.sha256()
    for values in (
        plan.remap_k,
        plan.remap_l,
        plan.k,
        plan.symbol,
        plan.m,
        plan.port,
        plan.target,
        plan.coefficient,
        plan.group,
    ):
        digest.update(str(values.shape).encode("utf-8"))
        digest.update(str(values.dtype).encode("utf-8"))
        digest.update(values.tobytes())
    key = (
        plan.used_symbols,
        plan.group_count,
        plan.ports,
        plan.kp_count,
        plan.lp_count,
        plan.row,
        digest.hexdigest(),
    )
    _PLAN_SIGNATURE_CACHE[identity] = (plan, key)
    while len(_PLAN_SIGNATURE_CACHE) > 256:
        _PLAN_SIGNATURE_CACHE.popitem(last=False)
    return key


def _build_torch_csirs_plan(
    plan: CsirsPlan, device: torch.device, dtype: torch.dtype
) -> TorchCsirsPlan:
    target = torch.device(device)
    return TorchCsirsPlan(
        remap_k=torch.as_tensor(plan.remap_k.copy(), dtype=torch.long, device=target),
        remap_l=torch.as_tensor(plan.remap_l.copy(), dtype=torch.long, device=target),
        k=torch.as_tensor(plan.k.copy(), dtype=torch.long, device=target),
        symbol=torch.as_tensor(plan.symbol.copy(), dtype=torch.long, device=target),
        m=torch.as_tensor(plan.m.copy(), dtype=torch.long, device=target),
        port=torch.as_tensor(plan.port.copy(), dtype=torch.long, device=target),
        target=torch.as_tensor(plan.target.copy(), dtype=torch.long, device=target),
        coefficient=torch.as_tensor(
            plan.coefficient.copy(), dtype=dtype, device=target
        ),
        group=torch.as_tensor(plan.group.copy(), dtype=torch.long, device=target),
        source=plan,
    )


def cached_gold_sequence(seed: int, length: int, device_key: str) -> torch.Tensor:
    key = (int(seed), int(length), str(device_key))
    resources = active_runtime_resources()
    if resources is not None:
        digest = hashlib.sha256(repr(key).encode("utf-8")).hexdigest()
        return resources.get_or_create(
            f"csirs:gold:{digest}",
            lambda: _build_gold_sequence(*key),
            kind="device-constant",
            family="csirs",
            estimated_peak_bytes=int(length),
        )
    cached = _GOLD_DEVICE_CACHE.get(key)
    if cached is None:
        cached = _build_gold_sequence(*key)
        _GOLD_DEVICE_CACHE[key] = cached
        while len(_GOLD_DEVICE_CACHE) > 256:
            _GOLD_DEVICE_CACHE.popitem(last=False)
    else:
        _GOLD_DEVICE_CACHE.move_to_end(key)
    return cached


def _build_gold_sequence(seed: int, length: int, device_key: str) -> torch.Tensor:
    return build_Gold_sequence_torch(
        seed, length, device=torch.device(device_key)
    ).reshape(-1)


def csirs_reference_values(
    prm: Any,
    plan: CsirsPlan,
    *,
    device: torch.device,
    real_dtype: torch.dtype,
) -> torch.Tensor:
    tensor_plan = torch_csirs_plan(
        plan,
        device,
        torch.complex128 if real_dtype == torch.float64 else torch.complex64,
    )
    output = torch.empty(
        tensor_plan.k.numel(),
        dtype=tensor_plan.coefficient.dtype,
        device=device,
    )
    length = 2 * 273 * 3
    for symbol in plan.used_symbols:
        mask = tensor_plan.symbol == int(symbol)
        indices = tensor_plan.m[mask]
        seed = int(
            (
                2**10
                * (int(prm.N_symb_slot) * int(prm.idxSlotInFrame) + symbol + 1)
                * (2 * int(prm.ScrambId) + 1)
                + int(prm.ScrambId)
            )
            % 2**31
        )
        bits = cached_gold_sequence(seed, length, str(device))
        real = 1 - 2 * bits[2 * indices].to(real_dtype)
        imag = 1 - 2 * bits[2 * indices + 1].to(real_dtype)
        output[mask] = torch.complex(real, imag) * (0.5**0.5)
    return output * tensor_plan.coefficient


def csirs_reference_values_numpy(prm: Any, plan: CsirsPlan) -> np.ndarray:
    from aerial_lls.common.gold import build_Gold_sequence

    output = np.empty(plan.k.size, dtype=np.complex128)
    length = 2 * 273 * 3
    for symbol in plan.used_symbols:
        mask = plan.symbol == int(symbol)
        indices = plan.m[mask]
        seed = int(
            (
                2**10
                * (int(prm.N_symb_slot) * int(prm.idxSlotInFrame) + symbol + 1)
                * (2 * int(prm.ScrambId) + 1)
                + int(prm.ScrambId)
            )
            % 2**31
        )
        bits = np.asarray(build_Gold_sequence(seed, length)).reshape(-1)
        output[mask] = (0.5**0.5) * (
            (1 - 2 * bits[2 * indices].astype(np.float64))
            + 1j * (1 - 2 * bits[2 * indices + 1].astype(np.float64))
        )
    return output * plan.coefficient


def _resolve_csirs_frequency_layout(
    prm: Any, x: int, row: int
) -> tuple[float, bool | None, float, np.ndarray]:
    """Resolve density, RB parity, sequence spacing, and selected frequency offsets."""
    density = int(prm.FreqDensity)
    if density == 0:
        (rho, even) = (0.5, True)
    elif density == 1:
        (rho, even) = (0.5, False)
    elif density == 2:
        (rho, even) = (1.0, None)
    elif density == 3:
        (rho, even) = (3.0, None)
    else:
        raise ValueError("FreqDensity is not supported")
    alpha = rho if x == 1 else 2 * rho
    bits = np.asarray([int(value) for value in f"{int(prm.FreqDomain):012b}"])[::-1]
    (limit, scale) = (
        (4, 1) if row == 1 else (12, 1) if row == 2 else (3, 4) if row == 4 else (6, 2)
    )
    ki = np.flatnonzero(bits[:limit]) * scale
    return (rho, even, alpha, ki)


def _resolve_csirs_cdm_resource_metadata(
    groups: tuple[int, ...],
    sequence: Any,
    s: int,
    kprime: int,
    lprime: int,
    pair_index: int,
    length: int,
    row: int,
) -> tuple[Any, Any, int, int]:
    """Read CDM weights and resolve the resource port and remapping target."""
    wf = np.asarray(sequence[s][0]).reshape(-1)[int(kprime)]
    wt = np.asarray(sequence[s][1]).reshape(-1)[int(lprime)]
    port = int(groups[pair_index] * length + s)
    target = pair_index if row == 1 else port
    return (wf, wt, port, target)


def _csirs_resource_block_is_excluded(rho: float, even: bool | None, rb: int) -> bool:
    """Test the original half-density even/odd RB exclusion rule."""
    if rho == 0.5 and (even and rb % 2 or (not even and (not rb % 2))):
        return True
    return False


def _build_plan(prm, table, pairs, groups, kp, lp) -> CsirsPlan:
    from aerial_lls.csirs.configuration_tables import getCsirsConfig

    row = int(prm.Row)
    x = int(np.asarray(table.csirsLocTable.Ports[row - 1]).reshape(-1)[0])
    ports = int(getCsirsConfig()[0][row - 1])
    length = (1, 2, 4, 8)[int(prm.CDMType)]
    sequence = (table.noCdmTable, table.fdCdm2Table, table.cdm4Table, table.cdm8Table)[
        int(prm.CDMType)
    ]
    (rho, even, alpha, ki) = _resolve_csirs_frequency_layout(prm, x, row)
    remap_k: list[int] = []
    remap_l: list[int] = []
    k_values: list[int] = []
    symbols: list[int] = []
    m_values: list[int] = []
    port_values: list[int] = []
    targets: list[int] = []
    coefficients: list[complex] = []
    groups_out: list[int] = []
    group_index = 0
    two_symbols = row in (13, 14, 16, 17)
    for rb in range(int(prm.StartRB), int(prm.StartRB) + int(prm.NrOfRBs)):
        if _csirs_resource_block_is_excluded(rho, even, rb):
            continue
        for pair_index, pair in enumerate(pairs):
            kbar = int(ki[0] + pair[0]) if row in (1, 4) else int(ki[pair[0]])
            lbar = int(
                (
                    prm.SymbL1
                    if two_symbols and pair_index >= len(pairs) / 2
                    else prm.SymbL0
                )
                + pair[1]
            )
            for li, lprime in enumerate(lp):
                for ki_index, kprime in enumerate(kp):
                    k = int(kbar + kprime + rb * 12)
                    symbol = int(lbar + lprime)
                    m = int(np.floor(rb * alpha) + kprime + np.floor(kbar * rho / 12))
                    remap_k.append(k)
                    remap_l.append(symbol)
                    for s in range(length):
                        (wf, wt, port, target) = _resolve_csirs_cdm_resource_metadata(
                            groups=groups,
                            sequence=sequence,
                            s=s,
                            kprime=kprime,
                            lprime=lprime,
                            pair_index=pair_index,
                            length=length,
                            row=row,
                        )
                        k_values.append(k)
                        symbols.append(symbol)
                        m_values.append(m)
                        port_values.append(port)
                        targets.append(target)
                        coefficients.append(complex(wf * wt))
                        groups_out.append(group_index)
        group_index += 1

    def frozen(values, dtype):
        result = np.asarray(values, dtype=dtype)
        result.setflags(write=False)
        return result

    return CsirsPlan(
        remap_k=frozen(remap_k, np.int64),
        remap_l=frozen(remap_l, np.int64),
        k=frozen(k_values, np.int64),
        symbol=frozen(symbols, np.int64),
        m=frozen(m_values, np.int64),
        port=frozen(port_values, np.int64),
        target=frozen(targets, np.int64),
        coefficient=frozen(coefficients, np.complex128),
        group=frozen(groups_out, np.int64),
        used_symbols=tuple(sorted(set(symbols))),
        group_count=group_index,
        ports=ports,
        kp_count=len(kp),
        lp_count=len(lp),
        row=row,
    )


__all__ = [
    "CsirsPlan",
    "TorchCsirsPlan",
    "cached_gold_sequence",
    "compile_csirs_plan",
    "csirs_reference_values",
    "csirs_reference_values_numpy",
    "torch_csirs_plan",
]
