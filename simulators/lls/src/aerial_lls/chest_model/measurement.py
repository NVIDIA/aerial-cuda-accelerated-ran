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

"""Shared prepared lifetime and raw measurements for SRS, DMRS and CSI-RS."""

from __future__ import annotations

import hashlib
import importlib
import json
import math
from contextlib import ExitStack
from dataclasses import replace
from typing import Any, cast

import torch

from aerial_lls.runtime.channel_graph_cache import (
    bind_channel_graph_cache,
    execute_channel_graph,
    reset_channel_graph_cache,
)
from aerial_lls.runtime.cuda_graph import TensorTree
from aerial_lls.runtime.numerical_policy import RuntimeConfig

from .config import CampaignConfig, CampaignGroup, canonical


def _seed(master_seed: int, namespace: str, drop: int, *coordinates: int) -> int:
    value = json.dumps(
        ["initial-dmrs-csirs-v1", master_seed, namespace, drop, coordinates]
    )
    return int.from_bytes(
        hashlib.blake2b(value.encode(), digest_size=8).digest(), "little"
    ) & ((1 << 63) - 1)


def energies(error, reference):
    e = float(error.double().sum().item())
    r = float(reference.double().sum().item())
    if not (math.isfinite(e) and math.isfinite(r) and e >= 0 and r > 0):
        raise ValueError(f"invalid NMSE energies {e}, {r}")
    return e, r


def interpolate(samples, pilots):
    """[occasion,Rx,layer,tone] -> [Rx,layer,tone,14]; complex linear, edge hold."""
    if len(pilots) == 1:
        return samples[0, ..., None].expand(*samples.shape[1:], 14)
    knots = torch.tensor(pilots, device=samples.device)
    t = torch.arange(14, device=samples.device)
    right = torch.searchsorted(knots, t).clamp(1, len(pilots) - 1)
    left = right - 1
    alpha = ((t - knots[left]) / (knots[right] - knots[left])).clamp(0, 1)
    values = samples[left] + alpha[:, None, None, None] * (
        samples[right] - samples[left]
    )
    return values.permute(1, 2, 3, 0)


def data_energies(samples, pilots, truth, mask):
    reconstructed = interpolate(samples, pilots)
    error = (reconstructed - truth).abs().square()
    reference = truth.abs().square()
    return error[..., mask].sum(dtype=torch.float64), reference[..., mask].sum(
        dtype=torch.float64
    )


def curve_key(family: str, **fields: Any) -> str:
    return canonical(dict(family=family, **fields))


def gaussian(shape, config, drop, namespace, *coordinates):
    generator = torch.Generator(device=config.device).manual_seed(
        _seed(config.seed, namespace, drop, *coordinates)
    )
    return torch.randn(
        shape, dtype=config.complex_dtype, device=config.device, generator=generator
    )


class CampaignMeasurement:
    """One compatible group's native estimators and graphs, closed together."""

    def __init__(self, config: CampaignConfig, group: CampaignGroup, device: str):
        self.config, self.group, self.device = (
            replace(config, device=str(torch.device(device))),
            group,
            str(torch.device(device)),
        )
        self._stack = ExitStack()
        self._channel_graphs: dict[tuple[int, object], object] = {}
        self.cache: Any = None
        self._adapter = importlib.import_module("." + group.family, __package__)

    def __enter__(self):
        config = self.config
        if config.slots_per_drop != 1 and self.group.family != "srs":
            raise ValueError(
                "multiple-slot measurement is an SRS-only diagnostic; channel providers allow explicit longer queries"
            )
        if (
            config.estimator_backend == "graph"
            and torch.device(self.device).type != "cuda"
        ):
            raise ValueError("graph execution requires CUDA")
        try:
            policy = RuntimeConfig.create(
                device=self.device,
                fidelity="fast",
                precision=config.precision,
                backend="graph" if config.estimator_backend == "graph" else "prepared",
                graph_warmup=1,
                torch_threads=1,
            )
            self._stack.enter_context(policy.activated())
            self._stack.enter_context(bind_channel_graph_cache(self._channel_graphs))
            if torch.device(self.device).type == "cuda":
                self._stack.enter_context(torch.cuda.device(self.device))
                stream = torch.cuda.Stream(device=self.device)
                stream.wait_stream(torch.cuda.current_stream(self.device))
                self._stack.enter_context(torch.cuda.stream(stream))
            self.cache = self._adapter.prepare(config, self.group)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc):
        try:
            if torch.device(self.device).type == "cuda":
                torch.cuda.current_stream(self.device).synchronize()
            reset_channel_graph_cache(self._channel_graphs)
            self.cache = None
        finally:
            self._stack.close()

    def measure(self, case, grid, reference, truth, prepared):
        from .dmrs import measure_pusch_channel_estimation

        def evaluate(values: TensorTree):
            received, physical = cast(tuple[torch.Tensor, torch.Tensor], values)
            return measure_pusch_channel_estimation(
                case, received, reference, physical, channel_estimators=prepared
            )

        return execute_channel_graph(
            self,
            ("dmrs", id(case)),
            evaluate,
            (grid, truth),
            accepted_auto=False,
            minimum_warmup=2,
        )

    def evaluate(self, drop: int):
        if type(drop) is not int or not 0 <= drop < self.config.drops:
            raise ValueError("drop is outside the campaign")
        if self.cache is None:
            raise RuntimeError("measurement must be used as a context manager")
        return self._adapter.evaluate(self, self.cache, self.group, drop)

    def profiles(self):
        if self.cache is None:
            raise RuntimeError("measurement must be used as a context manager")
        return self._adapter.profiles(self.cache, self.group)
