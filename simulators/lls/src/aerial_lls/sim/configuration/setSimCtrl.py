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

"""Complete translation of ``config/setSimCtrl.m`` global assignment."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # Runtime reads are resolved by __getattr__ from the active context.
    SimCtrl: object | None


def setSimCtrl(SymCtrlIn) -> None:
    from aerial_lls.runtime.configuration_context import setSimCtrl as set_native

    set_native(SymCtrlIn)


def __getattr__(name: str):
    if name == "SimCtrl":
        from aerial_lls.runtime.configuration_context import getSimCtrl

        return getSimCtrl()
    raise AttributeError(name)


__all__ = ["SimCtrl", "setSimCtrl"]
