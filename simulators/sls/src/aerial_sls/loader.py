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

"""Load TOML sections into typed configuration blocks.

``[csi]`` may instead carry one subtable per feedback source (``[csi.srs]``),
which yields a tuple of blocks rather than one.
Scheduler subtables are resolved using the selected ``scheduler.algorithm``.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .api.csi import Csi
from .api.phy import Phy
from .api.scene import Scene
from .api.sim_config import SimConfig
from .channel import Channel
from .harq import Harq
from .runtime import RuntimeContext
from .scheduler import Scheduler
from .scheduler.config import resolve_scheduler
from .traffic import Traffic

__all__ = ["DTYPES", "ConfigError", "RuntimeConfig", "load_blocks"]

DTYPES: dict[str, tuple[torch.dtype, torch.dtype]] = {
    "float64": (torch.float64, torch.complex128),
    "float32": (torch.float32, torch.complex64),
}

_SECTION_BLOCKS = {
    "scene": Scene,
    "channel": Channel,
    "csi": Csi,
    "harq": Harq,
    "scheduler": Scheduler,
    "traffic": Traffic,
    "phy": Phy,
}

#: The one section that may name several instances, one subtable per CSI source.
#: Mixed feedback — CSI-RS for the CQI, SRS for the beams — needs two `Csi`
#: blocks, which a single flat ``[csi]`` table cannot express.
_SOURCE_KEYED_SECTION = "csi"


class ConfigError(ValueError):
    """An unknown section/key in a config file."""


def _csi_blocks(section: dict[str, Any]) -> Csi | tuple[Csi, ...]:
    """One `Csi`, or one per source when ``[csi]`` carries subtables.

    The source names the subtable instead of appearing as a ``type`` key, which
    is what the rest of the package already assumes: `normalize_csi_processes`
    admits one process per source, so a format able to name a source twice
    could only express a configuration that is rejected later.
    """
    by_source = {key: value for key, value in section.items() if isinstance(value, dict)}
    if not by_source:
        return Csi(**section)
    shared = sorted(set(section) - set(by_source))
    if shared:
        raise ConfigError(
            f"[csi] mixes per-source subtable(s) {sorted(by_source)} with top-level "
            f"key(s) {shared}; the two spellings are alternatives, so use one or the other"
        )
    for source, values in by_source.items():
        if "type" in values:
            raise ConfigError(f"[csi.{source}] must not set 'type'; the subtable names the source")
    return tuple(Csi(type=source, **values) for source, values in by_source.items())


def _build_block(name: str, cls: type, section: Any) -> Any:
    """One config block, or a tuple of them for the source-keyed section."""
    if not isinstance(section, dict):
        hint = (
            " Use one subtable per source, e.g. [csi.srs]." if name == _SOURCE_KEYED_SECTION else ""
        )
        raise ConfigError(f"[{name}] must be a table, not an array of tables ([[{name}]]).{hint}")
    if name == _SOURCE_KEYED_SECTION:
        return _csi_blocks(section)
    if name == "scheduler":
        return resolve_scheduler(section)
    return cls(**section)


def _apply_override(data: dict[str, Any], dotted: str, value: Any) -> None:
    """Assign a value at a dotted TOML path."""
    *path, key = dotted.split(".")
    if not key or not path or not all(path):
        raise ConfigError(f"override {dotted!r} must be a 'section.key' dotted path.")
    target = data
    for part in path:
        target = target.setdefault(part, {})
        if not isinstance(target, dict):
            raise ConfigError(f"cannot override {dotted!r}: {part!r} holds a value, not a table")
    target[key] = value


@dataclass(frozen=True)
class RuntimeConfig:
    """TOML device and precision selectors for a simulation-owned context.

    Args:
        device: CPU/CUDA selector; None uses automatic device selection.
        dtype: "float32" or "float64"; None selects float32.

    Raises:
        ConfigError: A selector is unsupported or unavailable.
    """

    device: str | None = None
    dtype: str | None = None

    def __post_init__(self) -> None:
        """Validate and normalize the execution settings."""
        self.to_context()

    def to_context(self) -> RuntimeContext:
        """Resolve TOML selectors without changing process-global settings.

        Returns:
            An immutable context with a concrete device and matched precision.

        Raises:
            ConfigError: A selector is unsupported or unavailable.
        """
        if self.dtype is not None and self.dtype not in DTYPES:
            raise ConfigError(f"runtime.dtype must be one of {sorted(DTYPES)}, got {self.dtype!r}")
        try:
            return RuntimeContext(device=self.device, dtype=DTYPES[self.dtype or "float32"][0])
        except ValueError as exc:
            raise ConfigError(f"invalid runtime.device {self.device!r}: {exc}") from exc


def load_blocks(
    path: str | Path | None = None, *, overrides: dict[str, Any] | None = None
) -> tuple[dict, SimConfig, RuntimeConfig]:
    """Load configuration blocks, ignoring the TOML TDD pattern under FDD.

    Args:
        path: TOML file path, or ``None`` to use Python defaults.
        overrides: Dotted configuration keys and values applied after the file.

    Returns:
        Tuple of component blocks, resolved simulation configuration, and runtime
        configuration. The simulation has an empty TDD pattern under FDD.

    Raises:
        ConfigError: A section, key, or active configuration value is invalid.
        OSError: The configuration file cannot be read.
        tomllib.TOMLDecodeError: The configuration file contains invalid TOML.
    """
    data: dict[str, Any] = {}
    if path is not None:
        with Path(path).open("rb") as f:
            data = tomllib.load(f)
    for dotted, value in (overrides or {}).items():
        _apply_override(data, dotted, value)
    known = set(_SECTION_BLOCKS) | {"simulation", "runtime"}
    unknown = set(data) - known
    if unknown:
        raise ConfigError(f"unknown TOML section(s): {sorted(unknown)}; valid: {sorted(known)}")
    # Sentinel: TOML cannot express None, so rbs_per_prbg=0 means "use default (None)".
    channel_data = data.get("channel", {})
    # isinstance guard so a non-table [channel] reaches _build_block's named error.
    if isinstance(channel_data, dict) and channel_data.get("rbs_per_prbg") == 0:
        channel_data = {**channel_data, "rbs_per_prbg": None}
        data = {**data, "channel": channel_data}
    try:
        blocks = {
            name: _build_block(name, cls, data.get(name, {}))
            for name, cls in _SECTION_BLOCKS.items()
        }
        simulation_data: dict[str, Any] = data.get("simulation", {})
        if (
            isinstance(simulation_data, dict)
            and simulation_data.get("duplex", SimConfig.duplex) == "FDD"
        ):
            simulation_data = {**simulation_data, "tdd_pattern": None}
        sim = SimConfig(**simulation_data)
        runtime = RuntimeConfig(**data.get("runtime", {}))
    except TypeError as exc:  # unknown key in a section -> dataclass rejects it
        raise ConfigError(str(exc)) from exc
    except ValueError as exc:
        if isinstance(exc, ConfigError):
            raise
        raise ConfigError(str(exc)) from exc
    return blocks, sim, runtime
