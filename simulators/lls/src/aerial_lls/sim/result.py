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

"""Author-facing result views backed by GPU-resident aerial_lls tensors."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from aerial_lls.pusch import PuschCaseConfig, PuschCaseResult
from aerial_lls.runtime import CompletionToken, ResultStorageDescriptor


@dataclass(frozen=True, slots=True)
class PuschResult:
    """One decoded PUSCH allocation.

    ``block_error`` and ``bit_errors`` remain zero-dimensional device tensors so
    inspecting the result does not introduce an implicit host synchronization.
    """

    tb_bits: torch.Tensor
    block_error: torch.Tensor
    bit_errors: torch.Tensor
    _config: PuschCaseConfig = field(repr=False)
    _workflow: PuschCaseResult = field(repr=False)

    @property
    def tx_tb_bits(self) -> torch.Tensor:
        """Transmitted transport-block bits on the execution device."""

        return self._workflow.payload

    @property
    def analysis(self):
        """Return the synchronization-explicit common analysis view."""

        from .analysis import analyze_result

        return analyze_result(self, channel="pusch")


@dataclass(frozen=True, slots=True)
class SlotResult:
    """Author-facing results and directional grids for one slot."""

    pusch: PuschResult | None = None
    grid_tx_ul: torch.Tensor | None = None
    grid_rx_ul: torch.Tensor | None = None
    grid_tx_dl: torch.Tensor | None = None
    grid_rx_dl: torch.Tensor | None = None

    @property
    def grid_tx(self) -> torch.Tensor | None:
        """Compatibility grid, preferring downlink when present."""

        return self.grid_tx_dl if self.grid_tx_dl is not None else self.grid_tx_ul

    @property
    def grid_rx(self) -> torch.Tensor | None:
        """Compatibility grid, preferring downlink when present."""

        return self.grid_rx_dl if self.grid_rx_dl is not None else self.grid_rx_ul

    @property
    def analysis(self):
        from .analysis import analyze_result

        return analyze_result(self)


@dataclass(frozen=True, slots=True)
class RunResult:
    """Top-level result for one or more authored slots."""

    slots: tuple[AcceptedResult, ...]

    @property
    def execution_slots(self) -> tuple[AcceptedResult, ...]:
        """Return the general allocation-oriented slot results."""

        return self.slots

    @property
    def allocations(self) -> tuple[AllocationResult, ...]:
        return tuple(
            allocation
            for slot in self.execution_slots
            for allocation in slot.allocations
        )

    def _legacy_slot(self) -> SlotResult | None:
        if not self.slots:
            return None
        first = self.slots[0]
        if len(first.allocations) != 1:
            return None
        allocation = first.allocations[0]
        if allocation.channel != "pusch":
            return None
        execution = allocation.accepted
        accepted = getattr(execution, "accepted", execution)
        request = getattr(execution, "request", None)
        config = getattr(request, "config", None)
        if config is None:
            workflow = getattr(execution, "workflow", None)
            configs = getattr(workflow, "configs", ())
            config = configs[0] if configs else workflow
        if not isinstance(config, PuschCaseConfig) or not isinstance(
            accepted, PuschCaseResult
        ):
            return None
        return SlotResult(
            pusch=pusch_result_from_workflow(config, accepted),
            grid_tx_ul=accepted.transmit.resource_grid,
            grid_rx_ul=accepted.raw_receive_grid,
        )

    @property
    def pusch(self) -> PuschResult | None:
        slot = self._legacy_slot()
        return slot.pusch if slot is not None else None

    @property
    def grid_tx_ul(self) -> torch.Tensor | None:
        slot = self._legacy_slot()
        return slot.grid_tx_ul if slot is not None else None

    @property
    def grid_rx_ul(self) -> torch.Tensor | None:
        slot = self._legacy_slot()
        return slot.grid_rx_ul if slot is not None else None

    @property
    def grid_tx_dl(self) -> torch.Tensor | None:
        slot = self._legacy_slot()
        return slot.grid_tx_dl if slot is not None else None

    @property
    def grid_rx_dl(self) -> torch.Tensor | None:
        slot = self._legacy_slot()
        return slot.grid_rx_dl if slot is not None else None

    @property
    def grid_tx(self) -> torch.Tensor | None:
        slot = self._legacy_slot()
        return slot.grid_tx if slot is not None else None

    @property
    def grid_rx(self) -> torch.Tensor | None:
        slot = self._legacy_slot()
        return slot.grid_rx if slot is not None else None

    @property
    def analysis(self) -> tuple[object, ...]:
        values = []
        for slot in self.slots:
            analysis = slot.analysis
            if isinstance(analysis, tuple):
                values.extend(analysis)
            else:
                values.append(analysis)
        return tuple(values)


@dataclass(frozen=True, slots=True)
class AllocationResult:
    allocation_id: str
    channel: str
    ue_id: str
    radio_link_id: str
    accepted: object
    direction: str = "ul"
    stages: object | None = None

    @property
    def analysis(self):
        from .analysis import analyze_result

        return analyze_result(self.accepted, channel=self.channel)

    @property
    def completion(self) -> CompletionToken | None:
        return getattr(self.accepted, "completion", None)

    @property
    def storage(self) -> ResultStorageDescriptor | None:
        return getattr(self.accepted, "storage", None)


@dataclass(frozen=True, slots=True)
class AcceptedResult:
    """One committed Block-2 slot result accepted by Block 3."""

    slot_index: int
    start_absolute_slot: int
    end_absolute_slot: int
    allocations: tuple[AllocationResult, ...]

    def allocation(self, allocation_id: str) -> AllocationResult:
        try:
            return next(
                value
                for value in self.allocations
                if value.allocation_id == allocation_id
            )
        except StopIteration as error:
            raise KeyError(allocation_id) from error

    @property
    def completion_tokens(self) -> tuple[CompletionToken, ...]:
        """Unique completion boundaries for all accepted contributions."""

        values: list[CompletionToken] = []
        seen: set[int] = set()
        for allocation in self.allocations:
            token = allocation.completion
            if token is not None and id(token) not in seen:
                seen.add(id(token))
                values.append(token)
        return tuple(values)

    @property
    def storage_descriptors(self) -> tuple[ResultStorageDescriptor, ...]:
        return tuple(
            value
            for allocation in self.allocations
            if (value := allocation.storage) is not None
        )

    def wait(self) -> None:
        """Make device-backed results host-readable at an explicit boundary."""

        for token in self.completion_tokens:
            token.wait()

    @property
    def analysis(self) -> tuple[object, ...]:
        return tuple(value.analysis for value in self.allocations)


# Compatibility names retained for accepted UL/DL APIs.  They are aliases to
# one Block-2 result contract, not parallel result hierarchies.
SlotExecutionResult = AcceptedResult
UlAllocationResult = AllocationResult
DlAllocationResult = AllocationResult
UlSlotResult = AcceptedResult
DlSlotResult = AcceptedResult


def pusch_result_from_workflow(
    config: PuschCaseConfig,
    workflow: PuschCaseResult,
) -> PuschResult:
    decoded = workflow.receiver.decoded_transport_block
    bit_errors = torch.count_nonzero(decoded != workflow.payload)
    return PuschResult(
        tb_bits=decoded,
        block_error=workflow.receiver.transport_block_error,
        bit_errors=bit_errors,
        _config=config,
        _workflow=workflow,
    )


__all__ = [
    "PuschResult",
    "AcceptedResult",
    "RunResult",
    "SlotResult",
    "AllocationResult",
    "DlAllocationResult",
    "DlSlotResult",
    "SlotExecutionResult",
    "UlAllocationResult",
    "UlSlotResult",
]
