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

"""Lazy package-root API for common aerial_lls scenario authoring."""

__all__ = [
    "Carrier",
    "Grid",
    "Scenario",
    "Pusch",
    "Prach",
    "Pucch",
    "Srs",
    "Ssb",
    "Pdcch",
    "Pdsch",
    "Csirs",
    "Bfw",
    "AwgnRadioLink",
    "TdlRadioLink",
    "CdlRadioLink",
    "Cell",
    "Gnb",
    "Du",
    "RadioUnit",
    "Ue",
]
__version__ = "0.1.0"

from importlib import import_module as _import_module
from typing import TYPE_CHECKING as _TYPE_CHECKING

if _TYPE_CHECKING:
    from aerial_lls.sim.scenario import (
        Scenario as Scenario,
    )
    from aerial_lls.sim.topology.channels import (
        Bfw as Bfw,
    )
    from aerial_lls.sim.topology.channels import (
        Csirs as Csirs,
    )
    from aerial_lls.sim.topology.channels import (
        Pdcch as Pdcch,
    )
    from aerial_lls.sim.topology.channels import (
        Pdsch as Pdsch,
    )
    from aerial_lls.sim.topology.channels import (
        Prach as Prach,
    )
    from aerial_lls.sim.topology.channels import (
        Pucch as Pucch,
    )
    from aerial_lls.sim.topology.channels import (
        Pusch as Pusch,
    )
    from aerial_lls.sim.topology.channels import (
        Srs as Srs,
    )
    from aerial_lls.sim.topology.channels import (
        Ssb as Ssb,
    )
    from aerial_lls.sim.topology.config import (
        Carrier as Carrier,
    )
    from aerial_lls.sim.topology.config import (
        Grid as Grid,
    )
    from aerial_lls.sim.topology.entities import (
        AwgnRadioLink as AwgnRadioLink,
    )
    from aerial_lls.sim.topology.entities import (
        CdlRadioLink as CdlRadioLink,
    )
    from aerial_lls.sim.topology.entities import (
        Cell as Cell,
    )
    from aerial_lls.sim.topology.entities import (
        Du as Du,
    )
    from aerial_lls.sim.topology.entities import (
        Gnb as Gnb,
    )
    from aerial_lls.sim.topology.entities import (
        RadioUnit as RadioUnit,
    )
    from aerial_lls.sim.topology.entities import (
        TdlRadioLink as TdlRadioLink,
    )
    from aerial_lls.sim.topology.entities import (
        Ue as Ue,
    )

_EXPORTS: dict[str, tuple[str, str]] = {
    "Carrier": ("aerial_lls.sim.topology.config", "Carrier"),
    "Grid": ("aerial_lls.sim.topology.config", "Grid"),
    "Scenario": ("aerial_lls.sim.scenario", "Scenario"),
    "Pusch": ("aerial_lls.sim.topology.channels", "Pusch"),
    "Prach": ("aerial_lls.sim.topology.channels", "Prach"),
    "Pucch": ("aerial_lls.sim.topology.channels", "Pucch"),
    "Srs": ("aerial_lls.sim.topology.channels", "Srs"),
    "Ssb": ("aerial_lls.sim.topology.channels", "Ssb"),
    "Pdcch": ("aerial_lls.sim.topology.channels", "Pdcch"),
    "Pdsch": ("aerial_lls.sim.topology.channels", "Pdsch"),
    "Csirs": ("aerial_lls.sim.topology.channels", "Csirs"),
    "Bfw": ("aerial_lls.sim.topology.channels", "Bfw"),
    "AwgnRadioLink": ("aerial_lls.sim.topology.entities", "AwgnRadioLink"),
    "TdlRadioLink": ("aerial_lls.sim.topology.entities", "TdlRadioLink"),
    "CdlRadioLink": ("aerial_lls.sim.topology.entities", "CdlRadioLink"),
    "Cell": ("aerial_lls.sim.topology.entities", "Cell"),
    "Gnb": ("aerial_lls.sim.topology.entities", "Gnb"),
    "Du": ("aerial_lls.sim.topology.entities", "Du"),
    "RadioUnit": ("aerial_lls.sim.topology.entities", "RadioUnit"),
    "Ue": ("aerial_lls.sim.topology.entities", "Ue"),
}


def __getattr__(name: str) -> object:
    """Resolve one reviewed public authoring value from its canonical module."""

    try:
        module_name, attribute_name = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(_import_module(module_name), attribute_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """List public authoring values without resolving their modules."""

    internal_names = {name for name in globals() if name.startswith("_")}
    return sorted(internal_names | set(_EXPORTS))
