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

"""``Scene`` — pure geometry class for the aerial-sls simulator.

Wraps :func:`place_base_station_sites` and :func:`place_user_equipment` to
give a convenient, user-facing object for layout and UE dropping.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from ..channel import Channel
from ..geometry.sites import place_base_station_sites
from ..geometry.ue import UePlacement, place_user_equipment
from ..harq import Harq
from ..runtime import RuntimeContext
from ..scheduler import Scheduler
from ..shared._validation import require_int_at_least
from ..traffic import Traffic
from . import _viz
from ._errors import SimError
from ._params_builder import build_params
from .csi import Csi
from .phy import Phy

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ..sim_params import SimParams

__all__ = ["Scene"]

_BS_HEIGHT = 25.0  # metres, TR 38.901 UMa


def _as_shape(value: str | Sequence[int | str], name: str) -> tuple[int, int]:
    """Return ``value`` as a ``(rows, cols)`` tuple of positive ints.

    Accepts a pair (tuple/list, as TOML arrays arrive) or the ``"12,8"`` string a
    CLI ``--set scene.bs_ant=12,8`` produces.
    """
    if isinstance(value, str):
        value = value.split(",")
    try:
        rows, cols = value
        shape = (int(rows), int(cols))
    except (TypeError, ValueError) as exc:
        raise SimError(f"{name} must be a (rows, cols) pair, got {value!r}.") from exc
    if shape[0] < 1 or shape[1] < 1:
        raise SimError(f"{name} entries must be >= 1, got {shape}.")
    return shape


@dataclass
class Scene:
    """Pure geometry class wrapping BS placement and UE dropping.

    Args:
        num_tiers: Number of hexagonal tiers around the center site (`0` gives
            1 site / 3 cells; `1` gives 7 sites / 21 cells; `2` gives 19 sites /
            57 cells).
        num_ues_cell: Number of UEs per cell.
        isd: Inter-site distance in meters; defaults to the nominal UMa value
            of 500 m.
        carrier_frequency_ghz: Carrier frequency in GHz.
        ue_speed_kmh: UE mobility speed in km/h.
        bs_ant: BS UPA shape as `(rows, cols)`.
        wrap_around: Use wrap-around link geometry. Set `False` for a finite
            layout with plain Euclidean geometry.
        bs_subarray: BS elements combined into one TXRU as `(rows, cols)`.
            `(1, 1)` means every element is its own TXRU. Each entry must divide
            the matching `bs_ant` entry exactly.
        ue_ant: UE UPA shape as `(rows, cols)`.
    """

    num_tiers: int = 1
    wrap_around: bool = True
    num_ues_cell: int = 10
    isd: float = 500.0
    carrier_frequency_ghz: float = 3.5  # carrier frequency [GHz]
    ue_speed_kmh: float = 3.0  # UE mobility speed [km/h]
    bs_ant: tuple[int, int] = (12, 8)  # BS UPA (rows, cols)
    bs_subarray: tuple[int, int] = (3, 1)  # elements combined per TXRU (rows, cols)
    ue_ant: tuple[int, int] = (1, 2)  # UE UPA (rows, cols)

    # Private — not a constructor argument.
    _ues: UePlacement | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        """Normalize the antenna shapes to ``(rows, cols)`` int tuples.

        TOML has no tuple type, so ``bs_ant = [12, 8]`` arrives as a list.
        """
        self.bs_ant = _as_shape(self.bs_ant, "bs_ant")
        self.bs_subarray = _as_shape(self.bs_subarray, "bs_subarray")
        self.ue_ant = _as_shape(self.ue_ant, "ue_ant")
        require_int_at_least("num_tiers", self.num_tiers, 0)
        require_int_at_least("num_ues_cell", self.num_ues_cell, 1)
        for name, value in (
            ("isd", self.isd),
            ("carrier_frequency_ghz", self.carrier_frequency_ghz),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and > 0, got {value!r}")
        if not math.isfinite(self.ue_speed_kmh) or self.ue_speed_kmh < 0:
            raise ValueError(f"ue_speed_kmh must be finite and >= 0, got {self.ue_speed_kmh!r}")

    def __repr__(self) -> str:
        """Human-readable geometry + antenna summary (overrides dataclass repr)."""
        n_ues = self.num_ues_cell * self.num_cells
        lines = [
            (
                f"Scene: {self.num_tiers}-tier · {self.num_sites} sites · "
                f"{self.num_cells} cells · {n_ues} UEs ({self.num_ues_cell}/cell)"
            ),
            f"  ISD               : {self.isd:.0f} m",
            f"  carrier frequency : {self.carrier_frequency_ghz:.2f} GHz",
            f"  UE speed          : {self.ue_speed_kmh:.1f} km/h",
            (
                f"  BS antenna (UPA)  : {self.bs_ant[0]}×{self.bs_ant[1]} "
                f"= {self.bs_ant[0] * self.bs_ant[1]} elements"
            ),
            (
                f"  UE antenna (UPA)  : {self.ue_ant[0]}×{self.ue_ant[1]} "
                f"= {self.ue_ant[0] * self.ue_ant[1]} elements"
            ),
        ]
        if self._ues is None:
            lines.append("  UEs               : not dropped — call scene.drop_ues()")
        else:
            outdoor = self._ues.is_ue_outdoor.float().mean().item() * 100.0
            d = self._ues.dist_bs_ue
            lines.append(f"  UEs               : dropped, {outdoor:.0f}% outdoor")
            lines.append(f"  UE-site distance  : {d.min().item():.0f} - {d.max().item():.0f} m")
        return "\n".join(lines)

    # ---------------------------------------------------------------------- #
    # Properties                                                               #
    # ---------------------------------------------------------------------- #

    @property
    def bs_positions(self) -> torch.Tensor:
        """BS site positions as a real ``(numSites, 3)`` tensor [x, y, z]."""
        xy = place_base_station_sites(self.num_tiers, self.isd)  # (numSites, 2)
        z = torch.full((len(xy),), _BS_HEIGHT, dtype=xy.dtype, device=xy.device)
        return torch.cat([xy, z.unsqueeze(1)], dim=1)

    @property
    def ues(self) -> UePlacement | None:
        """The dropped UE placement, or ``None`` before :meth:`drop_ues`."""
        return self._ues

    @property
    def num_sites(self) -> int:
        """Number of BS sites: ``1 + num_tiers*(num_tiers+1)//2 * 6``."""
        t = self.num_tiers
        return 1 + t * (t + 1) // 2 * 6

    @property
    def num_cells(self) -> int:
        """Number of cells: ``num_sites * 3``."""
        return self.num_sites * 3

    # ---------------------------------------------------------------------- #
    # Public methods                                                           #
    # ---------------------------------------------------------------------- #

    def drop_ues(self, seed: int | None = None, *, runtime: RuntimeContext | None = None) -> None:
        """Drop UEs uniformly across all cells.

        Args:
            seed: Optional integer seed used to initialize a CPU `torch.Generator`.
            runtime: Placement precision; defaults to CPU float32.
        """
        generator = torch.Generator(device="cpu")
        if seed is None:
            generator.seed()
        else:
            generator.manual_seed(seed)

        runtime = runtime or RuntimeContext(device="cpu")
        p = self._build_params(runtime=runtime)
        bs_pos = place_base_station_sites(
            self.num_tiers, self.isd, runtime=runtime
        )  # (numSites, 2) real
        self._ues = place_user_equipment(p, bs_pos, generator=generator)

    def plot_layout(self, *, ax: Axes | None = None) -> Axes:
        """Draw the hexagonal BS layout with sector wedges.

        Returns:
            The matplotlib axes containing the layout.
        """
        return _viz.plot_layout(self, ax=ax)

    def plot_ues(
        self,
        *,
        orientations: bool = False,
        legend: bool = False,
        ax: Axes | None = None,
    ) -> Axes:
        """Scatter UE positions colored by cell.

        Args:
            orientations: Overlay serving-link azimuth arrows.
            legend: Add a legend mapping colors to sites and sectors.
            ax: Optional existing matplotlib `Axes`.

        Returns:
            The matplotlib axes containing the UEs.

        Raises:
            SimError: If `drop_ues()` has not been called yet.
        """
        self._require_ues()  # raises SimError early if needed
        return _viz.plot_ues_geometry(self, orientations=orientations, legend=legend, ax=ax)

    # ---------------------------------------------------------------------- #
    # Private helpers                                                          #
    # ---------------------------------------------------------------------- #

    def _build_params(
        self, channel: Channel | None = None, *, runtime: RuntimeContext | None = None
    ) -> SimParams:
        """Build a SimParams from the scene knobs (geometry only).

        ``channel`` (optional) overrides the default :class:`Channel` block,
        used to exercise channel-derived params (e.g. freq granularity).
        """
        return build_params(
            scene=self,
            runtime=runtime,
            channel=channel if channel is not None else Channel(),
            csi=Csi(),
            harq=Harq(),
            scheduler=Scheduler(),
            traffic=Traffic(),
            phy=Phy(),
        )

    def _require_ues(self) -> UePlacement:
        """Return the UE placement or raise `SimError`.

        Raises:
            SimError: If `drop_ues()` has not been called yet.
        """
        if self._ues is None:
            raise SimError("UEs not placed yet — call scene.drop_ues() before accessing UE data.")
        return self._ues
