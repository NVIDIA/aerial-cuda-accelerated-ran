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

"""PHY / link-budget configuration block (the 'advanced' knobs)."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Phy:
    """User-facing PHY config block (link budget + abstraction).

    Args:
        bandwidth_mhz: Channel bandwidth in MHz.
        subcarrier_spacing_khz: Subcarrier spacing in kHz.
        tx_power_dbm: Total conducted downlink cell power [dBm] across all ports and usable
            carrier subcarriers, before antenna gain; unused tones do not boost others.
        abstraction_method: PHY-abstraction selector used by the runtime parameter builder.
        ce_error_model: Whether channel-estimation error is included.
        sinr_gap_cqi_db: CQI calculation offset in dB.
        select_strong_interferers: Whether receiver interference is restricted to selected
            strong cells.
        receiver_num_threads: Receiver worker count; ``0`` selects the runtime default.
        downlink_fronthaul_ports: DL data-interface count for LLS export; None leaves the target
            unspecified.
        uplink_fronthaul_ports: UL data-interface count after RU projection; export metadata
            only. None leaves the export target unspecified.
        srs_fronthaul_ports: SRS receive-interface count before data projection; export metadata
            only. None leaves the export target unspecified.
    """

    bandwidth_mhz: int = 100
    """Channel bandwidth in MHz."""
    subcarrier_spacing_khz: int = 30
    """Subcarrier spacing in kHz."""
    tx_power_dbm: float = 44.0
    """Total conducted downlink cell power [dBm] across all ports and usable
    carrier subcarriers, before antenna gain; unused tones do not boost others."""
    abstraction_method: int = 2
    """PHY-abstraction selector used by the runtime parameter builder."""
    ce_error_model: bool = False
    """Whether channel-estimation error is included."""
    sinr_gap_cqi_db: float = 0.5
    """CQI calculation offset in dB."""
    select_strong_interferers: bool = False
    """Whether receiver interference is restricted to selected strong cells."""
    receiver_num_threads: int = 0
    """Receiver worker count; ``0`` selects the runtime default."""

    downlink_fronthaul_ports: int | None = None
    """DL data-interface count for LLS export; None leaves the target unspecified."""
    uplink_fronthaul_ports: int | None = None
    """UL data-interface count after RU projection; export metadata only."""
    srs_fronthaul_ports: int | None = None
    """SRS receive-interface count before data projection; export metadata only."""

    def __post_init__(self) -> None:
        """Validate link-budget values and receiver execution controls."""
        for name in ("downlink_fronthaul_ports", "uplink_fronthaul_ports", "srs_fronthaul_ports"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{name} must be a positive integer or None")
        for name, value in (
            ("tx_power_dbm", self.tx_power_dbm),
            ("sinr_gap_cqi_db", self.sinr_gap_cqi_db),
        ):
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value!r}")
        if self.receiver_num_threads < 0:
            raise ValueError(
                f"receiver_num_threads must be >= 0, got {self.receiver_num_threads!r}"
            )
