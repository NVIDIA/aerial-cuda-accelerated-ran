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

"""Native owner of the resolved simulation control context.

The mutable binding exists only while adapting authored RUNSIM/configuration
inputs. Channel algorithms consume the resolved object through this module.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Iterator

if TYPE_CHECKING:
    # Runtime reads are resolved by __getattr__ from the active context.
    SimCtrl: object | None


_SIM_CTRL: ContextVar[object | None] = ContextVar("lls_sim_ctrl", default=None)


def getSimCtrl() -> object | None:
    """Return the simulation control owned by the current execution context."""

    return _SIM_CTRL.get()


def setSimCtrl(value: object) -> None:
    """Publish compatibility state without mutating a process-global value."""

    _SIM_CTRL.set(value)


@contextmanager
def simulation_control(value: object) -> Iterator[object]:
    """Temporarily bind simulation control and restore the prior binding."""

    token = _SIM_CTRL.set(value)
    try:
        yield value
    finally:
        _SIM_CTRL.reset(token)


def __getattr__(name: str) -> object:
    if name == "SimCtrl":
        return getSimCtrl()
    raise AttributeError(name)


__all__ = ["SimCtrl", "getSimCtrl", "setSimCtrl", "simulation_control"]
