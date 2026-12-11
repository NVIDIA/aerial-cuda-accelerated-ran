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

"""Typed, channel-neutral scenario registration."""

from __future__ import annotations

from collections.abc import Callable, Hashable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ScenarioKey:
    namespace: str
    identity: Hashable
    version: int = 1

    def __post_init__(self) -> None:
        if not self.namespace:
            raise ValueError("scenario namespace must not be empty")
        if self.version < 1:
            raise ValueError("scenario version must be positive")


class ScenarioRegistry[T]:
    def __init__(self) -> None:
        self._factories: dict[ScenarioKey, Callable[[], T]] = {}

    def register(self, key: ScenarioKey, factory: Callable[[], T]) -> None:
        if key in self._factories:
            raise KeyError(f"scenario already registered: {key}")
        self._factories[key] = factory

    def resolve(self, key: ScenarioKey) -> T:
        try:
            factory = self._factories[key]
        except KeyError as error:
            raise KeyError(f"unknown scenario: {key}") from error
        return factory()

    @property
    def keys(self) -> tuple[ScenarioKey, ...]:
        return tuple(self._factories)
