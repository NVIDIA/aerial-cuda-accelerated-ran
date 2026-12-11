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

"""Native RUNSIM schedule composition.

RUNSIM is a schedule consumer, not a second simulator.  The executor resolves
legacy-shaped authored input through the native simulation configuration
owner, then dispatches every slot stage through the permanent bidirectional
owners used by ``SimulationSession``.
"""

from __future__ import annotations

from collections.abc import Iterable as _Iterable
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, fields, is_dataclass
from types import MappingProxyType
from typing import Any

import torch

from aerial_lls.interop.matlab.payload import publish_matlab_global_rng
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.runtime import (
    CompletionToken,
    PreparedPlan,
    RunSimOwnerComponents,
    require_numerical_execution_scope,
)
from aerial_lls.sim.configuration.initBfChan import initBfChan
from aerial_lls.sim.configuration.initChan import initChan
from aerial_lls.sim.configuration.initgNB import initgNB
from aerial_lls.sim.configuration.initUE import initUE
from aerial_lls.sim.control.detection import checkDetError
from aerial_lls.sim.runsim.configuration import (
    ResolvedRunSimConfiguration,
    RunSimSlotSpec,
)
from aerial_lls.sim.runsim.contribution import (
    RunSimContributionRegistry,
    RunSimExecutionContext,
    RunSimSlotContributionRequest,
    default_runsim_contributions,
)

from .schedule_support import (
    apply_freeze_state,
    couple_reciprocal_channel,
    initialize_optional_python,
    initialize_rf,
    load_combined_srs_bfw,
    set_global_sim_ctrl,
)


@dataclass(slots=True)
class NativeRunSimExecution:
    """Prepared mutable campaign state advanced by one common transaction."""

    configuration: ResolvedRunSimConfiguration
    owners: RunSimOwnerComponents
    contributions: RunSimContributionRegistry
    context: RunSimExecutionContext
    base_tv_name: str
    next_ordinal: int = 0


@dataclass(frozen=True, slots=True)
class NativeRunSimSnapshot:
    """Rollback snapshot for the state owned by one RUNSIM prepared plan."""

    state: tuple[object, ...]
    plan_states: tuple[tuple[PreparedPlan[Any, Any], object], ...]
    preserved_values: tuple[object, ...]
    next_ordinal: int


def prepare_native_runsim(
    configuration: ResolvedRunSimConfiguration,
    owners: RunSimOwnerComponents,
    *,
    contributions: RunSimContributionRegistry | None = None,
) -> NativeRunSimExecution:
    """Materialize the mutable SysPar compatibility view exactly once.

    Slot scheduling deliberately does not occur here.  The resulting object is
    advanced only by :func:`execute_native_runsim_slot`, which is called from
    the common ``SlotExecutor`` transaction.
    """

    require_numerical_execution_scope("native-runsim.prepare")
    if not isinstance(configuration, ResolvedRunSimConfiguration):
        raise TypeError("native RUNSIM requires resolved configuration")
    runtime_state = configuration.materialize_runtime()
    resolved_system = configuration.components.system
    system = runtime_state.system
    set_global_sim_ctrl(system.SimCtrl)
    control = system.SimCtrl
    set_global_sim_ctrl(control)
    initialize_optional_python(control, system)

    users: list[Any] = []
    uplink_channels: list[Any] = []
    downlink_channels: list[Any] = []
    for index in range(resolved_system.ue_count):
        users.append(initUE(system, index))
        uplink_channels.append(initChan(system, index, "UL"))
        downlink_channels.append(initChan(system, index, "DL"))
    if control.enableUlDlCoSim:
        for uplink, downlink in zip(uplink_channels, downlink_channels, strict=True):
            couple_reciprocal_channel(uplink, downlink)
    system.Chan_UL = uplink_channels
    system.Chan_DL = downlink_channels
    initialize_rf(system)
    interferers = [
        initChan(system, index, "UL", 1)
        for index in range(resolved_system.interfering_ue_count)
    ]
    system.chan_BF = [
        initBfChan(item, getattr(control, "matlabRngStream", None))
        for item in getattr(system, "srsChEstBuff", [])
    ]
    load_combined_srs_bfw(system)
    gnb = initgNB(system)
    child_plans = contributions or default_runsim_contributions()
    context = RunSimExecutionContext(
        configuration=configuration,
        runtime_state=runtime_state,
        owners=owners,
        system=system,
        control=control,
        users=users,
        gnb=gnb,
        uplink_channels=uplink_channels,
        downlink_channels=downlink_channels,
        interferers=interferers,
    )
    return NativeRunSimExecution(
        configuration=configuration,
        owners=owners,
        contributions=child_plans,
        context=context,
        base_tv_name=str(control.genTV.TVname),
    )


def execute_native_runsim_slot(
    prepared: NativeRunSimExecution,
    slot: RunSimSlotSpec,
) -> object:
    """Execute exactly one resolved RUNSIM slot; never own a campaign loop."""

    require_numerical_execution_scope("native-runsim.execute-slot")
    if not isinstance(prepared, NativeRunSimExecution):
        raise TypeError("RUNSIM slot execution requires prepared native state")
    if not isinstance(slot, RunSimSlotSpec):
        raise TypeError("RUNSIM slot execution requires a RunSimSlotSpec")
    if slot.ordinal != prepared.next_ordinal:
        raise ValueError(
            "RUNSIM slots must execute in resolved order: "
            f"expected {prepared.next_ordinal}, received {slot.ordinal}"
        )

    execution = prepared.context
    runtime_state = execution.runtime_state
    systems = runtime_state.schedule
    system = execution.system
    control = execution.control
    control.idxFrame = slot.frame + 1
    control.idxSubframe = slot.subframe + 1
    control.idxSlot = slot.slot_in_subframe + 1
    control.global_idxSlot = (
        2 ** int(system.carrier.mu) * (slot.frame * 10 + slot.subframe)
        + slot.slot_in_subframe
        + 1
    )
    apply_freeze_state(
        control=control,
        frame=slot.frame,
        subframe=slot.subframe,
        slot=slot.slot_in_subframe,
    )
    uplink_system = system
    downlink_system = system
    allocation = system.testAlloc
    item = None
    if systems:
        if slot.ordinal >= len(systems):
            raise ValueError("RUNSIM slot ordinal exceeds the resolved schedule")
        item = systems[slot.ordinal]
        uplink_system = runtime_state.resolve_slot_system(
            item,
            "SysParUl",
            control,
            prepared.base_tv_name,
            "UL",
        )
        allocation = uplink_system.testAlloc

    prepared.contributions.execute(
        "ul",
        RunSimSlotContributionRequest(
            allocation=allocation,
            slot_system=uplink_system,
            slot_index=slot.slot_in_subframe,
            multi_slot=bool(systems),
        ),
        execution,
    )
    control = execution.control

    if systems:
        assert item is not None
        downlink_system = runtime_state.resolve_slot_system(
            item,
            "SysParDl",
            control,
            prepared.base_tv_name,
            "DL",
        )
        allocation = downlink_system.testAlloc
    prepared.contributions.execute(
        "dl",
        RunSimSlotContributionRequest(
            allocation=allocation,
            slot_system=downlink_system,
            slot_index=slot.slot_in_subframe,
            multi_slot=bool(systems),
        ),
        execution,
    )
    prepared.next_ordinal += 1
    return _assemble(
        system=execution.system,
        control=execution.control,
        users=execution.users,
        gnb=execution.gnb,
        uplink_channels=execution.uplink_channels,
        downlink_channels=execution.downlink_channels,
    )


def snapshot_native_runsim(
    prepared: NativeRunSimExecution,
) -> NativeRunSimSnapshot:
    """Clone only mutable campaign state for transaction rollback."""

    context = prepared.context
    roots = (
        context.runtime_state,
        context.system,
        context.control,
        context.users,
        context.gnb,
        context.uplink_channels,
        context.downlink_channels,
        context.interferers,
    )
    plans = _reachable_prepared_plans(roots)
    preserved = _reachable_immutable_runtime_values(roots)
    plan_states = tuple((plan, plan.snapshot_runtime_state()) for plan in plans)
    memo = {id(value): value for value in (*plans, *preserved)}
    state = deepcopy(roots, memo)
    return NativeRunSimSnapshot(
        state=state,
        plan_states=plan_states,
        preserved_values=preserved,
        next_ordinal=prepared.next_ordinal,
    )


def restore_native_runsim(
    prepared: NativeRunSimExecution,
    snapshot: NativeRunSimSnapshot,
) -> None:
    """Restore a candidate slot without replacing prepared owner components."""

    if not isinstance(snapshot, NativeRunSimSnapshot):
        raise TypeError("RUNSIM native snapshot has an invalid type")
    plans = tuple(plan for plan, _state in snapshot.plan_states)
    memo = {id(value): value for value in (*plans, *snapshot.preserved_values)}
    (
        runtime_state,
        system,
        control,
        users,
        gnb,
        uplink_channels,
        downlink_channels,
        interferers,
    ) = deepcopy(snapshot.state, memo)
    context = prepared.context
    context.runtime_state = runtime_state
    context.system = system
    context.control = control
    context.users = users
    context.gnb = gnb
    context.uplink_channels = uplink_channels
    context.downlink_channels = downlink_channels
    context.interferers = interferers
    # The translated numerical leaves still read the compatibility control and
    # MATLAB RNG from ContextVars.  Restoring only the plan-local object graph
    # would leave those readers bound to the state mutated by preflight or a
    # rejected transaction.
    set_global_sim_ctrl(control)
    if hasattr(control, "matlabRngStream"):
        publish_matlab_global_rng(control.matlabRngStream)
    for plan, state in snapshot.plan_states:
        plan.restore_runtime_state(state)
    prepared.next_ordinal = snapshot.next_ordinal


def _runtime_object_children(value: object) -> _Iterable[object]:
    """Select mapping, sequence, dataclass or attribute children in their existing order."""
    if isinstance(value, Mapping):
        return value.values()
    if isinstance(value, (tuple, list, set, frozenset)):
        return value
    if is_dataclass(value) and not isinstance(value, type):
        return (getattr(value, field.name) for field in fields(value))
    attributes = getattr(value, "__dict__", None)
    if isinstance(attributes, Mapping):
        return attributes.values()
    return ()


def _reachable_prepared_plans(roots: object) -> tuple[PreparedPlan[Any, Any], ...]:
    """Find prepared child plans while treating device values as leaves."""

    selected: list[PreparedPlan[Any, Any]] = []
    visited: set[int] = set()

    def visit(value: object) -> None:
        identity = id(value)
        if identity in visited:
            return
        visited.add(identity)
        if isinstance(value, PreparedPlan):
            selected.append(value)
            return
        if isinstance(value, torch.Tensor):
            return
        for child in _runtime_object_children(value):
            visit(child)

    visit(roots)
    return tuple(selected)


def _reachable_immutable_runtime_values(roots: object) -> tuple[object, ...]:
    """Preserve immutable output views that are not transaction state."""

    selected: list[object] = []
    visited: set[int] = set()

    def visit(value: object) -> None:
        identity = id(value)
        if identity in visited:
            return
        visited.add(identity)
        if isinstance(value, (MappingProxyType, CompletionToken)):
            selected.append(value)
            return
        if isinstance(value, (PreparedPlan, torch.Tensor)):
            return
        for child in _runtime_object_children(value):
            visit(child)

    visit(roots)
    return tuple(selected)


def execute_native_runsim(
    configuration: ResolvedRunSimConfiguration,
    owners: RunSimOwnerComponents,
    *,
    contributions: RunSimContributionRegistry | None = None,
) -> object:
    """Compatibility helper for a one-slot resolved RUNSIM workload."""

    if configuration.logical_slot_count != 1:
        raise ValueError(
            "multi-slot RUNSIM must execute through SimulationSession/SlotExecutor"
        )
    prepared = prepare_native_runsim(configuration, owners, contributions=contributions)
    return execute_native_runsim_slot(prepared, configuration.slots[0])


def _assemble(
    system: Any,
    control: Any,
    users: list[Any],
    gnb: Any,
    uplink_channels: list[Any],
    downlink_channels: list[Any],
) -> object:
    system.SimCtrl = control
    system.Chan_UL = uplink_channels
    system.Chan_DL = downlink_channels
    publish_matlab_global_rng(control.matlabRngStream)
    detection_errors = checkDetError(system.testAlloc, control, 0)
    return struct(
        passFlag=1,
        complianceStatus="SKIPPED_UNSUPPORTED",
        detErr=int(detection_errors == 0),
        detectionErrorCount=int(detection_errors),
        SysPar=system,
        UE=users,
        gNB=gnb,
    )


__all__ = [
    "NativeRunSimExecution",
    "NativeRunSimSnapshot",
    "execute_native_runsim",
    "execute_native_runsim_slot",
    "prepare_native_runsim",
    "restore_native_runsim",
    "snapshot_native_runsim",
]
