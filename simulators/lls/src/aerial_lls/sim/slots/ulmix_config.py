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

"""Immutable numerical configuration shared by ULMIX composition owners.

Catalog modules construct these values, while Block-2 drivers and slot plans
consume them.  Keeping the contract in the composition layer prevents the
runtime path from depending upward on a catalog implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from aerial_lls.case_policy import ArtifactCompatibilityProfile
from aerial_lls.prach.config import PrachCaseConfig
from aerial_lls.pucch.config import PucchCaseConfig
from aerial_lls.pusch.config import PuschCaseConfig
from aerial_lls.runtime import ConfigurationProvenance
from aerial_lls.srs.config import SrsCaseConfig


@dataclass(frozen=True, slots=True)
class UlMixRngEvent:
    ue_index: int
    channel: str
    draw_count: int
    reset_seed: int | None = None


@dataclass(frozen=True, slots=True)
class UlMixCaseConfig:
    """One donor-resolved slot expressed in current aerial_lls channel types."""

    case_id: int
    slot_index: int
    cell_config_index: int
    prach: PrachCaseConfig | None
    pucch: PucchCaseConfig | None
    pusch: tuple[PuschCaseConfig, ...]
    srs: SrsCaseConfig | None
    emit_cuphy: bool
    emit_fapi: bool
    negative_mode: int
    rng_seed: int
    physical_ue_count: int
    physical_gnb_antennas: int
    receive_rng_seed: int
    receive_rng_offset: int
    rng_events: tuple[UlMixRngEvent, ...]
    fast_noise_rng_seed: int | None = None
    persistent_pusch_performance: bool = False
    performance_initial_rng_offset: int = 0
    negative_pdu_fields: tuple[tuple[str, int], ...] = ()
    negative_ro_fields: tuple[tuple[str, int], ...] = ()
    alg_overrides: tuple[tuple[str, object], ...] = ()
    static_dynamic_beamforming: bool = False
    num_static_beam_idx: int = 1024
    num_trx_beamforming: int = 64
    srs_state_enabled: bool = False
    srs_known_channel: bool = False
    srs_update_slots: int = 1
    configuration_provenance: ConfigurationProvenance | None = None
    yaml_configuration: dict[str, Any] | None = None
    receiver_order: tuple[str, ...] = (
        "srs_preprocess",
        "beamforming",
        "pucch",
        "prach",
        "pusch",
        "results",
    )
    artifact_profile: ArtifactCompatibilityProfile = ArtifactCompatibilityProfile()

    @property
    def composite_channel(self) -> str:
        """Registered composite driver used by the Block-2 slot executor."""

        return "ulmix"

    @property
    def channels(self) -> tuple[str, ...]:
        return tuple(
            name
            for name, present in (
                ("prach", self.prach is not None),
                ("pucch", self.pucch is not None),
                ("pusch", bool(self.pusch)),
                ("srs", self.srs is not None),
            )
            if present
        )

    @property
    def numerology(self) -> int:
        if self.pusch:
            return self.pusch[0].carrier.numerology
        if self.pucch is not None:
            return self.pucch.carrier.numerology
        if self.srs is not None:
            return self.srs.carrier.numerology
        assert self.prach is not None
        return self.prach.carrier.numerology

    @property
    def allocation_bindings(self) -> tuple[tuple[str, str, int], ...]:
        """Return compositor allocation ID, channel, and UE index."""

        values: list[tuple[str, str, int]] = []
        if self.pucch is not None:
            values.extend(
                (f"pucch-{index}", "pucch", pdu.ue_index)
                for index, pdu in enumerate(self.pucch.pdus)
            )
        values.extend(
            (f"pusch-{index}", "pusch", config.ue_index)
            for index, config in enumerate(self.pusch)
        )
        if self.srs is not None:
            values.extend(
                (f"srs-{index}", "srs", pdu.ue_index)
                for index, pdu in enumerate(self.srs.pdus[: self.srs.ue_count])
            )
        if self.prach is not None:
            values.extend(
                (f"prach-{occasion_index}-{ue_index}", "prach", ue_index)
                for occasion_index, occasion in enumerate(
                    self.prach.scheduled_occasions
                )
                for ue_index in occasion.ue_indices
            )
        return tuple(values)

    @property
    def ue_count(self) -> int:
        counts = [0]
        if self.prach is not None:
            counts.append(self.prach.ue_count)
        if self.pucch is not None:
            counts.append(max(pdu.ue_index for pdu in self.pucch.pdus) + 1)
        if self.pusch:
            counts.append(max(config.ue_index for config in self.pusch) + 1)
        if self.srs is not None:
            counts.append(max(pdu.ue_index for pdu in self.srs.pdus) + 1)
        return max(counts)

    @property
    def bfp_for_cuphy(self) -> int:
        if self.pusch:
            return self.pusch[0].bfp_for_cuphy
        if self.pucch is not None:
            return self.pucch.bfp_width
        if self.srs is not None:
            return self.srs.bfp_width
        assert self.prach is not None
        return self.prach.bfp_width

    @property
    def enable_dynamic_beamforming(self) -> bool:
        return bool(
            (self.pusch and self.pusch[0].dynamic_beamforming_enabled)
            or (self.srs is not None and self.srs.dynamic_beamforming)
        )

    @property
    def enable_static_dynamic_beamforming(self) -> bool:
        return self.static_dynamic_beamforming

    @property
    def n_antennas_srs(self) -> int | None:
        if self.srs is not None:
            return self.srs.carrier.gnb_srs_antennas
        if self.pusch:
            return self.pusch[0].carrier.srs_receive_antennas
        return None

    @property
    def cell_config_ports(self) -> int | None:
        return self.pusch[0].cell_config_ports if self.pusch else None

    @property
    def num_tx_ports(self) -> int | None:
        if self.pusch:
            return self.pusch[0].carrier.fronthaul_downlink_ports
        if self.srs is not None:
            ports = self.srs.carrier.downlink_fronthaul_ports
            # MATLAB retains the authored 16-port carrier state for the
            # pattern-only 21423:21475 SRS/static-BF family.  The donor row's
            # zero is a PUSCH-derived placeholder, not a valid FAPI port count.
            if ports == 0 and self.artifact_profile.ulmix_high_case_carrier_ports:
                return 16
            return ports
        return None

    @property
    def num_rx_ports(self) -> int | None:
        if self.pusch:
            return self.pusch[0].carrier.fronthaul_uplink_ports
        if self.srs is not None:
            return self.srs.carrier.uplink_fronthaul_ports
        return None

    @property
    def dmrs_type_a_position(self) -> int | None:
        return self.pusch[0].carrier.dmrs_type_a_position if self.pusch else None


__all__ = ["UlMixCaseConfig", "UlMixRngEvent"]
