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

"""Device-resident MATLAB-compatible Threefry stream.

Counter construction, Threefry4x64 rounds, uniform conversion, and AS241
normal conversion follow pinned LLS ``shared/matlab_payload.py`` behavior.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Callable, Iterator

import torch

_ROTATIONS = (
    (14, 16),
    (52, 57),
    (23, 40),
    (5, 37),
    (25, 33),
    (46, 12),
    (58, 22),
    (32, 32),
)
_SKEIN_PARITY_SIGNED = 2004413935125273122
_TWO53 = float(1 << 53)


@dataclass(frozen=True, slots=True)
class ThreefrySnapshot:
    """Cloneable MATLAB-visible stream state."""

    seed: torch.Tensor
    offset: torch.Tensor
    logical_seed: int
    logical_offset: int


@dataclass(frozen=True, slots=True)
class RngTraceEvent:
    """Host-side description of one MATLAB-visible RNG state transition."""

    stream_index: int
    operation: str
    site: str
    seed: int
    before_offset: int
    after_offset: int
    count: int


_ACTIVE_AUDIT: ContextVar["RngAudit | None"] = ContextVar(
    "lls_active_rng_audit", default=None
)
_ACTIVE_DRAW_SITE: ContextVar[str] = ContextVar(
    "lls_active_rng_draw_site", default="unspecified"
)
_ACTIVE_STREAM_AUTHORITY: ContextVar[Callable[["ThreefryStream"], None] | None] = (
    ContextVar("lls_active_rng_stream_authority", default=None)
)


class RngAudit:
    """Collect deterministic draw boundaries without synchronizing the GPU."""

    def __init__(self) -> None:
        self._streams: dict[ThreefryStream, int] = {}
        self._events: list[RngTraceEvent] = []

    @property
    def events(self) -> tuple[RngTraceEvent, ...]:
        return tuple(self._events)

    def record(
        self,
        stream: ThreefryStream,
        operation: str,
        *,
        seed: int,
        before_offset: int,
        after_offset: int,
        count: int = 0,
    ) -> None:
        stream_index = self._streams.setdefault(stream, len(self._streams))
        self._events.append(
            RngTraceEvent(
                stream_index=stream_index,
                operation=operation,
                site=_ACTIVE_DRAW_SITE.get(),
                seed=int(seed),
                before_offset=int(before_offset),
                after_offset=int(after_offset),
                count=int(count),
            )
        )

    @contextmanager
    def capture(self) -> Iterator[RngAudit]:
        token = _ACTIVE_AUDIT.set(self)
        try:
            yield self
        finally:
            _ACTIVE_AUDIT.reset(token)


@contextmanager
def rng_draw_site(name: str) -> Iterator[None]:
    """Name one reference-derived RNG draw boundary for shadow validation."""

    if not name:
        raise ValueError("RNG draw-site name must not be empty")
    token = _ACTIVE_DRAW_SITE.set(name)
    try:
        yield
    finally:
        _ACTIVE_DRAW_SITE.reset(token)


@contextmanager
def rng_stream_authority(
    claim: Callable[[ThreefryStream], None],
) -> Iterator[None]:
    """Install the session transaction that owns stream mutation."""

    token = _ACTIVE_STREAM_AUTHORITY.set(claim)
    try:
        yield
    finally:
        _ACTIVE_STREAM_AUTHORITY.reset(token)


def _rotl64(value: torch.Tensor, shift: int) -> torch.Tensor:
    return (value << shift) ^ ((value >> (64 - shift)) & ((1 << shift) - 1))


def _threefry4x64(counter: torch.Tensor) -> torch.Tensor:
    """Apply Random123 Threefry4x64-20 with an all-zero key."""

    if counter.dtype != torch.int64 or counter.shape[-1] != 4:
        raise ValueError("Threefry counters must have shape (..., 4) and int64 dtype")
    words = [counter[..., index] for index in range(4)]
    keys = [torch.zeros_like(words[0]) for _ in range(4)]
    keys.append(torch.full_like(words[0], _SKEIN_PARITY_SIGNED))
    for round_index in range(20):
        rotation_a, rotation_b = _ROTATIONS[round_index % 8]
        if round_index % 2 == 0:
            words[0] = words[0] + words[1]
            words[1] = _rotl64(words[1], rotation_a) ^ words[0]
            words[2] = words[2] + words[3]
            words[3] = _rotl64(words[3], rotation_b) ^ words[2]
        else:
            words[0] = words[0] + words[3]
            words[3] = _rotl64(words[3], rotation_a) ^ words[0]
            words[2] = words[2] + words[1]
            words[1] = _rotl64(words[1], rotation_b) ^ words[2]
        if round_index % 4 == 3:
            injection = (round_index + 1) // 4
            words[0] = words[0] + keys[injection % 5]
            words[1] = words[1] + keys[(injection + 1) % 5]
            words[2] = words[2] + keys[(injection + 2) % 5]
            words[3] = words[3] + keys[(injection + 3) % 5] + injection
    return torch.stack(words, dim=-1)


def _horner(argument: torch.Tensor, coefficients: tuple[float, ...]) -> torch.Tensor:
    value = torch.full_like(argument, coefficients[0])
    for coefficient in coefficients[1:]:
        value = value * argument + coefficient
    return value


def _normal_from_uniform(values: torch.Tensor) -> torch.Tensor:
    """LLS's vectorized Wichura AS241 inverse-normal transform."""

    if values.dtype != torch.float64:
        raise ValueError("AS241 requires float64 uniforms")
    q = values - 0.5
    central = torch.abs(q) <= 0.425
    result = torch.empty_like(values)
    q_central = q[central]
    r = 0.180625 - q_central * q_central
    numerator = (
        _horner(
            r,
            (
                2.5090809287301226727e3,
                3.3430575583588128105e4,
                6.7265770927008700853e4,
                4.5921953931549871457e4,
                1.3731693765509461125e4,
                1.9715909503065514427e3,
                1.3314166789178437745e2,
                3.3871328727963666080,
            ),
        )
        * q_central
    )
    denominator = _horner(
        r,
        (
            5.2264952788528545610e3,
            2.8729085735721942674e4,
            3.9307895800092710610e4,
            2.1213794301586595867e4,
            5.3941960214247511077e3,
            6.8718700749205790830e2,
            4.2313330701600911252e1,
            1.0,
        ),
    )
    result[central] = numerator / denominator
    tail = ~central
    q_tail = q[tail]
    p_tail = values[tail]
    r = torch.where(q_tail <= 0.0, p_tail, 1.0 - p_tail)
    r = torch.sqrt(-torch.log(r))
    near = r <= 5.0
    tail_result = torch.empty_like(r)
    r_near = r[near] - 1.6
    numerator = _horner(
        r_near,
        (
            7.74545014278341407640e-4,
            2.27238449892691845833e-2,
            2.41780725177450611770e-1,
            1.27045825245236838258,
            3.64784832476320460504,
            5.76949722146069140550,
            4.63033784615654529590,
            1.42343711074968357734,
        ),
    )
    denominator = _horner(
        r_near,
        (
            1.05075007164441684324e-9,
            5.47593808499534494600e-4,
            1.51986665636164571966e-2,
            1.48103976427480074590e-1,
            6.89767334985100004550e-1,
            1.67638483018380384940,
            2.05319162663775882187,
            1.0,
        ),
    )
    tail_result[near] = numerator / denominator
    r_far = r[~near] - 5.0
    numerator = _horner(
        r_far,
        (
            2.01033439929228813265e-7,
            2.71155556874348757815e-5,
            1.24266094738807843860e-3,
            2.65321895265761230930e-2,
            2.96560571828504891230e-1,
            1.78482653991729133580,
            5.46378491116411436990,
            6.65790464350110377720,
        ),
    )
    denominator = _horner(
        r_far,
        (
            2.04426310338993978564e-15,
            1.42151175831644588870e-7,
            1.84631831751005468180e-5,
            7.86869131145613259100e-4,
            1.48753612908506148525e-2,
            1.36929880922735805310e-1,
            5.99832206555887937690e-1,
            1.0,
        ),
    )
    tail_result[~near] = numerator / denominator
    tail_result = torch.where(q_tail < 0.0, -tail_result, tail_result)
    result[tail] = tail_result
    return result


class ThreefryStream:
    """Stateful device-local stream matching LLS's MATLAB Threefry lane."""

    def __init__(self, seed: int, *, device: torch.device | str) -> None:
        target = torch.device(device)
        self._initial_seed = int(seed)
        self.seed = torch.tensor(int(seed), dtype=torch.int64, device=target)
        self.offset = torch.zeros((), dtype=torch.int64, device=target)
        self._logical_seed = int(seed)
        self._logical_offset = 0

    @property
    def device(self) -> torch.device:
        return self.seed.device

    def snapshot(self) -> ThreefrySnapshot:
        return ThreefrySnapshot(
            seed=self.seed.clone(),
            offset=self.offset.clone(),
            logical_seed=self._logical_seed,
            logical_offset=self._logical_offset,
        )

    def _claim(self) -> None:
        authority = _ACTIVE_STREAM_AUTHORITY.get()
        if authority is not None:
            authority(self)

    def restore(self, snapshot: ThreefrySnapshot) -> None:
        if snapshot.seed.device != self.device or snapshot.offset.device != self.device:
            raise ValueError("RNG snapshot device does not match stream device")
        self._claim()
        self.seed.copy_(snapshot.seed)
        self.offset.copy_(snapshot.offset)
        before = self._logical_offset
        self._logical_seed = int(snapshot.logical_seed)
        self._logical_offset = int(snapshot.logical_offset)
        self._record("restore", before=before, after=self._logical_offset)

    def clone(self) -> ThreefryStream:
        cloned = ThreefryStream(self._initial_seed, device=self.device)
        cloned.seed.copy_(self.seed)
        cloned.offset.copy_(self.offset)
        cloned._logical_seed = self._logical_seed
        cloned._logical_offset = self._logical_offset
        return cloned

    def reset(self, seed: int | None = None) -> None:
        self._claim()
        selected = self._initial_seed if seed is None else int(seed)
        before = self._logical_offset
        self.seed.fill_(selected)
        self.offset.zero_()
        self._logical_seed = selected
        self._logical_offset = 0
        self._record("reset", before=before, after=0)

    def seek(self, offset: int) -> None:
        """Apply an explicit LLS/MATLAB stream offset rule."""

        self._claim()
        selected = int(offset)
        if selected < 0:
            raise ValueError("Threefry offset must be nonnegative")
        before = self._logical_offset
        self.offset.fill_(selected)
        self._logical_offset = selected
        self._record("seek", before=before, after=selected)

    def _record(
        self,
        operation: str,
        *,
        before: int,
        after: int,
        count: int = 0,
    ) -> None:
        audit = _ACTIVE_AUDIT.get()
        if audit is not None:
            audit.record(
                self,
                operation,
                seed=self._logical_seed,
                before_offset=before,
                after_offset=after,
                count=count,
            )

    def _raw(self, count: int, operation: str) -> torch.Tensor:
        self._claim()
        count = int(count)
        if count < 0:
            raise ValueError("count must be nonnegative")
        before = self._logical_offset
        if count == 0:
            self._record(operation, before=before, after=before, count=0)
            return torch.empty(0, dtype=torch.int64, device=self.device)
        positions = (
            torch.arange(count, dtype=torch.int64, device=self.device) + self.offset
        )
        blocks = torch.div(positions, 4, rounding_mode="floor")
        lanes = torch.remainder(positions, 4)
        seed = self.seed
        counters = torch.stack(
            (
                seed + ((seed + 1) << 32) + blocks,
                torch.ones_like(blocks) * (seed + 2 + ((seed + 3) << 32)),
                torch.ones_like(blocks) * (seed + 4 + ((seed + 5) << 32)),
                torch.ones_like(blocks) * (seed + 6 + ((seed + 7) << 32)),
            ),
            dim=-1,
        )
        encrypted = _threefry4x64(counters)
        result = torch.gather(encrypted, 1, lanes.reshape(-1, 1)).reshape(-1)
        self.offset.add_(count)
        self._logical_offset += count
        self._record(
            operation,
            before=before,
            after=self._logical_offset,
            count=count,
        )
        return result

    def raw(self, count: int) -> torch.Tensor:
        return self._raw(count, "raw")

    def rand(self, count: int) -> torch.Tensor:
        raw = self._raw(count, "uniform")
        mantissa = (raw >> 11) & ((1 << 53) - 1)
        return mantissa.to(torch.float64) / _TWO53

    def randn(self, count: int) -> torch.Tensor:
        raw = self._raw(count, "normal")
        mantissa = (raw >> 11) & ((1 << 53) - 1)
        return _normal_from_uniform(mantissa.to(torch.float64) / _TWO53)

    def payload_bits(self, count: int) -> torch.Tensor:
        raw = self._raw(count, "payload_bits")
        mantissa = (raw >> 11) & ((1 << 53) - 1)
        return (mantissa.to(torch.float64) / _TWO53 >= 0.5).to(torch.uint8)


__all__ = [
    "RngAudit",
    "RngTraceEvent",
    "ThreefrySnapshot",
    "ThreefryStream",
    "rng_draw_site",
    "rng_stream_authority",
]
