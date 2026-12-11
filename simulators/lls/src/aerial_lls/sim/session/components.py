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

"""Channel-neutral runtime owners for prepared numerical components.

Prepared plans remain the sole lifetime owners of numerical components.  The
runtime objects below retain typed, non-owning bindings and provide the entity
operation boundary used during slot execution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal
from weakref import ReferenceType, ref

RuntimeOwnerKind = Literal[
    "ue-high-phy",
    "ue-low-phy",
    "radio-link",
    "phy-ru",
    "ru-fronthaul-endpoint",
    "logical-fronthaul-transport",
    "du-fronthaul-endpoint",
    "phy-du",
]
RUNTIME_OWNER_KINDS = (
    "ue-high-phy",
    "ue-low-phy",
    "radio-link",
    "phy-ru",
    "ru-fronthaul-endpoint",
    "logical-fronthaul-transport",
    "du-fronthaul-endpoint",
    "phy-du",
)


@dataclass(frozen=True, slots=True)
class RuntimeOwnerRef:
    kind: RuntimeOwnerKind
    entity_id: str

    def __post_init__(self) -> None:
        if self.kind not in RUNTIME_OWNER_KINDS:
            raise ValueError(f"unknown runtime component owner {self.kind!r}")
        if not self.entity_id:
            raise ValueError("runtime component owner requires an entity ID")


@dataclass(frozen=True, slots=True)
class RuntimeComponentBinding:
    """A cache-owned component projected onto one runtime entity owner."""

    owner: RuntimeOwnerRef
    signature_key: str
    component: object

    def __post_init__(self) -> None:
        if not self.signature_key:
            raise ValueError("runtime component binding requires a signature")


class ComponentBindingRegistry:
    """Explicit prepared-component bindings, separate from committed state."""

    def __init__(self, role: str) -> None:
        self.role = role
        self._values: dict[str, ReferenceType[object]] = {}

    def bind(self, signature_key: str, component: object) -> None:
        if not signature_key:
            raise ValueError("component signature must not be empty")
        previous_ref = self._values.get(signature_key)
        previous = previous_ref() if previous_ref is not None else None
        if previous is not None and previous is not component:
            raise ValueError(
                f"{self.role} signature {signature_key!r} is already bound"
            )
        try:
            self._values[signature_key] = ref(component)
        except TypeError as error:
            raise TypeError(
                f"{self.role} prepared component must support weak references"
            ) from error

    def resolve(self, signature_key: str) -> object:
        try:
            component_ref = self._values[signature_key]
        except KeyError as error:
            raise KeyError(
                f"{self.role} has no component for signature {signature_key!r}"
            ) from error
        component = component_ref()
        if component is None:
            del self._values[signature_key]
            raise KeyError(
                f"{self.role} component for signature {signature_key!r} expired"
            )
        return component

    def clear(self) -> None:
        self._values.clear()

    @property
    def count(self) -> int:
        expired = tuple(key for key, value in self._values.items() if value() is None)
        for key in expired:
            del self._values[key]
        return len(self._values)


class ComponentStateBindings:
    """Explicit committed channel state owned by one runtime entity."""

    def __init__(self, role: str) -> None:
        self.role = role
        self._values: dict[str, object] = {}

    def commit(self, channel: str, state: object) -> None:
        if not channel:
            raise ValueError("component state channel must not be empty")
        self._values[channel] = state

    def resolve(self, channel: str) -> object:
        try:
            return self._values[channel]
        except KeyError as error:
            raise KeyError(f"{self.role} has no committed {channel!r} state") from error

    def clear(self) -> None:
        self._values.clear()

    def snapshot(self) -> tuple[tuple[str, object], ...]:
        return tuple(sorted(self._values.items()))

    def publish(self, values: tuple[tuple[str, object], ...]) -> None:
        self._values = dict(values)


Operation = Callable[..., object]


@dataclass(frozen=True, slots=True)
class _AttachedRuntimeOwner:
    runtime: "OwnedComponentRuntime"
    signature_key: str


class OwnedComponentRuntime:
    """Base for entity-owned operations over cache-owned components."""

    def __init__(self, role: str) -> None:
        self.role = role
        self._bindings = ComponentBindingRegistry(role)
        self._states = ComponentStateBindings(role)
        self._invocations: dict[str, int] = {}
        self._operation_hook: Callable[[str], None] | None = None

    def set_operation_hook(self, hook: Callable[[str], None] | None) -> None:
        self._operation_hook = hook

    def bind(self, signature_key: str, component: object) -> None:
        self._bindings.bind(signature_key, component)
        setattr(
            component,
            "_lls_runtime_owner",
            _AttachedRuntimeOwner(self, signature_key),
        )

    def resolve(self, signature_key: str) -> object:
        return self._bindings.resolve(signature_key)

    def invoke(
        self,
        signature_key: str,
        component: object,
        operation_name: str,
        operation: Operation,
        /,
        *args: object,
        **kwargs: object,
    ) -> object:
        if self.resolve(signature_key) is not component:
            raise RuntimeError(
                f"{self.role} invocation does not match its prepared binding"
            )
        self._invocations[operation_name] = self._invocations.get(operation_name, 0) + 1
        result = operation(*args, **kwargs)
        if self._operation_hook is not None:
            self._operation_hook(f"owner.{self.role}.{operation_name}")
        return result

    def execute(
        self,
        signature_key: str,
        component: object,
        operation: Operation,
        /,
        *args: object,
        **kwargs: object,
    ) -> object:
        return self.invoke(
            signature_key, component, "execute", operation, *args, **kwargs
        )

    def clear(self) -> None:
        self._bindings.clear()
        self._states.clear()
        self._invocations.clear()

    def commit_state(self, channel: str, state: object) -> None:
        self._states.commit(channel, state)

    def state(self, channel: str) -> object:
        return self._states.resolve(channel)

    def clear_state(self) -> None:
        self._states.clear()

    def snapshot_state(self) -> tuple[tuple[str, object], ...]:
        return self._states.snapshot()

    def publish_state(self, values: tuple[tuple[str, object], ...]) -> None:
        self._states.publish(values)

    def _publish_prepared_state(self, values: dict[str, object]) -> None:
        self._states._values = values

    def invocation_count(self, operation_name: str) -> int:
        return self._invocations.get(operation_name, 0)

    @property
    def binding_count(self) -> int:
        return self._bindings.count


class UeHighPhyRuntime(OwnedComponentRuntime):
    def __init__(self) -> None:
        super().__init__("ue-high-phy")

    def transmit(
        self,
        key: str,
        component: object,
        operation: Operation,
        /,
        *args: object,
        **kwargs: object,
    ) -> object:
        return self.invoke(key, component, "transmit", operation, *args, **kwargs)


class UeLowPhyRuntime(OwnedComponentRuntime):
    def __init__(self) -> None:
        super().__init__("ue-low-phy")

    def transmit(
        self,
        key: str,
        component: object,
        operation: Operation,
        /,
        *args: object,
        **kwargs: object,
    ) -> object:
        return self.invoke(key, component, "transmit", operation, *args, **kwargs)


class RadioLinkRuntime(OwnedComponentRuntime):
    def __init__(self) -> None:
        super().__init__("radio-link")

    def propagate(
        self,
        key: str,
        component: object,
        operation: Operation,
        /,
        *args: object,
        **kwargs: object,
    ) -> object:
        return self.invoke(key, component, "propagate", operation, *args, **kwargs)


class PhyRuRuntime(OwnedComponentRuntime):
    def __init__(self) -> None:
        super().__init__("phy-ru")

    def receive(
        self,
        key: str,
        component: object,
        operation: Operation,
        /,
        *args: object,
        **kwargs: object,
    ) -> object:
        return self.invoke(key, component, "receive", operation, *args, **kwargs)


class FronthaulEndpointRuntime(OwnedComponentRuntime):
    def project(
        self,
        key: str,
        component: object,
        operation: Operation,
        /,
        *args: object,
        **kwargs: object,
    ) -> object:
        return self.invoke(key, component, "project", operation, *args, **kwargs)


class RuFronthaulEndpointRuntime(FronthaulEndpointRuntime):
    def __init__(self) -> None:
        super().__init__("ru-fronthaul-endpoint")


class DuFronthaulEndpointRuntime(FronthaulEndpointRuntime):
    def __init__(self) -> None:
        super().__init__("du-fronthaul-endpoint")


class LogicalFronthaulTransportRuntime(OwnedComponentRuntime):
    def __init__(self) -> None:
        super().__init__("logical-fronthaul-transport")

    def transfer(
        self,
        key: str,
        component: object,
        operation: Operation,
        /,
        *args: object,
        **kwargs: object,
    ) -> object:
        return self.invoke(key, component, "transfer", operation, *args, **kwargs)


class PhyDuRuntime(OwnedComponentRuntime):
    def __init__(self) -> None:
        super().__init__("phy-du")
        # The import stays local to keep control contracts independent of
        # entity construction while making the adapter a real PHY-DU owner.
        from aerial_lls.sim.control.fapi import PhyFapiAdapter

        self.fapi = PhyFapiAdapter()

    def receive(
        self,
        key: str,
        component: object,
        operation: Operation,
        /,
        *args: object,
        **kwargs: object,
    ) -> object:
        return self.invoke(key, component, "receive", operation, *args, **kwargs)


__all__ = [
    "ComponentBindingRegistry",
    "ComponentStateBindings",
    "DuFronthaulEndpointRuntime",
    "FronthaulEndpointRuntime",
    "LogicalFronthaulTransportRuntime",
    "OwnedComponentRuntime",
    "PhyDuRuntime",
    "PhyRuRuntime",
    "RadioLinkRuntime",
    "RuFronthaulEndpointRuntime",
    "RuntimeComponentBinding",
    "RUNTIME_OWNER_KINDS",
    "RuntimeOwnerKind",
    "RuntimeOwnerRef",
    "UeHighPhyRuntime",
    "UeLowPhyRuntime",
]
