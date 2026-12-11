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

"""Device-resident accepted numerical trace passed to GenTV observers."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from threading import Lock
from types import MappingProxyType
from typing import Mapping

import torch

from .artifact_request import DeferredArtifactRequest


def _collect_tensors(
    value: object, prefix: str, output: dict[str, torch.Tensor]
) -> None:
    if isinstance(value, torch.Tensor):
        output[prefix or "result"] = value
        return
    if is_dataclass(value) and not isinstance(value, type):
        for field in fields(value):
            _collect_tensors(
                getattr(value, field.name), f"{prefix}.{field.name}".strip("."), output
            )
    elif isinstance(value, dict):
        for name, child in value.items():
            _collect_tensors(child, f"{prefix}.{name}".strip("."), output)
    elif isinstance(value, (tuple, list)):
        for index, child in enumerate(value):
            _collect_tensors(child, f"{prefix}[{index}]", output)


@dataclass(frozen=True, slots=True)
class NumericalTracePack:
    case_id: int
    metadata_identifiers: tuple[tuple[str, str], ...]
    deferred_artifacts: tuple[DeferredArtifactRequest, ...] = ()
    state_generation: int | None = None
    schema: str = "lls.numerical-trace-pack.v1"
    _execution: object = field(default=None, repr=False, compare=False)
    _tensors: Mapping[str, torch.Tensor] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _materialization_lock: Lock = field(
        default_factory=Lock, init=False, repr=False, compare=False
    )

    @classmethod
    def from_execution(
        cls,
        case_id: int,
        execution: object,
        *,
        deferred_artifacts: tuple[DeferredArtifactRequest, ...] = (),
        state_generation: int | None = None,
    ) -> "NumericalTracePack":
        return cls(
            case_id=int(case_id),
            metadata_identifiers=(("execution_type", type(execution).__qualname__),),
            deferred_artifacts=deferred_artifacts,
            state_generation=state_generation,
            _execution=execution,
        )

    @property
    def is_materialized(self) -> bool:
        """Whether tensor discovery has been explicitly requested."""

        return self._tensors is not None

    @property
    def tensors(self) -> Mapping[str, torch.Tensor]:
        """Materialize the tensor index on first explicit access.

        Normal GenTV execution and artifact emission do not consume this
        diagnostic index.  Deferring the generic object-graph walk keeps that
        observer-only bookkeeping out of every numerical transaction.
        """

        tensors = self._tensors
        if tensors is not None:
            return tensors
        with self._materialization_lock:
            tensors = self._tensors
            if tensors is None:
                from .gentv_timing import gentv_timed_phase

                collected: dict[str, torch.Tensor] = {}
                with gentv_timed_phase(self.case_id, "trace_pack_materialization"):
                    _collect_tensors(self._execution, "execution", collected)
                tensors = MappingProxyType(collected)
                object.__setattr__(self, "_tensors", tensors)
        return tensors

    def host_snapshot(
        self, names: tuple[str, ...] | None = None
    ) -> Mapping[str, torch.Tensor]:
        selected = tuple(self.tensors) if names is None else names
        missing = tuple(name for name in selected if name not in self.tensors)
        if missing:
            raise KeyError(f"unknown numerical trace tensors: {missing}")
        return MappingProxyType(
            {name: self.tensors[name].detach().cpu() for name in selected}
        )


__all__ = ["NumericalTracePack"]
